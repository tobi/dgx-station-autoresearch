//! Explicit lane-selection machine with elapsed-time decode-debt fairness for the
//! continuous-batching scheduler loop (`specs/SchedulerLane.tla`).
//!
//! Under simultaneous prefill and decode demand:
//! - A prefill chunk accrues wall-time decode debt proportional to its elapsed duration
//!   (`DECODE_DEBT_MULT = 2`, targeting a `2/3` decode / `1/3` prefill service share so a
//!   heavy `M = 8192` prefill chunk repays multiple interactive decode steps instead of
//!   stalling ITL 1:1).
//! - Each completed decode step repays its own elapsed duration against `decode_debt_us`.
//!   The next prefill chunk runs only once `decode_debt_us == 0` and `turn == Turn::PrefillNext`.
//! - When contention ends (only prefill, only decode, or idle), `decode_debt_us` resets to `0`
//!   so uncontended work runs at full speed with zero artificial throttling.

/// Target decode-to-prefill time ratio under contention (`2` => `2/3` decode, `1/3` prefill).
pub const DECODE_DEBT_MULT: u64 = 2;

/// Upper cap on accrued decode debt (`2.0 s`), preventing unbounded prefill starvation after
/// an unusually slow prefill chunk or host stall.
pub const MAX_DECODE_DEBT_US: u64 = 2_000_000;

/// The lane one scheduler iteration runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "`specs/SchedulerLane.tla` proves this machine over exactly these arms, so an unhandled future arm has to be a compile error rather than a silent default"
)]
pub enum Lane {
    /// One chunked prefill for the sequence furthest into its prompt.
    Prefill,
    /// One decode step (`DSpark`-5 fast path for 1..=4 streams, else batched decode).
    Decode,
    /// Neither lane has work: fall through to the batched mixed `forward_real_step`.
    Batched,
}

/// Which lane gets the tie when both lanes have work and decode debt is zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "`specs/SchedulerLane.tla` proves this machine over exactly these arms, so an unhandled future arm has to be a compile error rather than a silent default"
)]
pub enum Turn {
    /// The next iteration prefers the chunked prefill lane (once debt is zero).
    PrefillNext,
    /// The next iteration prefers the decode lane (a prefill chunk just ran or debt remains).
    DecodeNext,
}

/// Everything the machine remembers between iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    /// Which lane gets the tie on the next iteration.
    pub turn: Turn,
    /// The lane the machine chose for this iteration.
    pub chosen: Lane,
    /// Remaining decode time (microseconds) owed before the next contended prefill chunk.
    pub decode_debt_us: u64,
    /// Whether the last chosen iteration ran under prefill/decode contention.
    pub contended: bool,
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

impl State {
    /// Initial state of one engine loop: prefill first, zero debt, nothing chosen yet.
    #[inline]
    pub fn new() -> Self {
        Self {
            turn: Turn::PrefillNext,
            chosen: Lane::Batched,
            decode_debt_us: 0,
            contended: false,
        }
    }
}

/// What work exists this iteration. Passed in, never read inside `step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    /// Whether at least one sequence still has prompt tokens to prefill.
    pub has_prefill: bool,
    /// Whether at least one sequence is ready to decode.
    pub has_decode: bool,
}

/// The one atomic lane-selection transition: pure, deterministic, no I/O, no clock.
///
/// Ordering:
/// - Under contention (`has_prefill && has_decode`), `Prefill` runs only when
///   `state.turn == Turn::PrefillNext && state.decode_debt_us == 0`; otherwise `Decode` runs.
/// - Without contention, `decode_debt_us` resets to `0` and the eligible lane runs freely.
/// - An idle iteration (`!has_prefill && !has_decode`) keeps `turn` untouched so a late
///   arrival preserves fairness, and resets `decode_debt_us` to `0`.
pub fn step(state: State, event: Event) -> State {
    let contended = event.has_prefill && event.has_decode;
    if !contended {
        if event.has_prefill {
            return State {
                turn: Turn::DecodeNext,
                chosen: Lane::Prefill,
                decode_debt_us: 0,
                contended: false,
            };
        }
        if event.has_decode {
            return State {
                turn: Turn::PrefillNext,
                chosen: Lane::Decode,
                decode_debt_us: 0,
                contended: false,
            };
        }
        return State {
            turn: state.turn,
            chosen: Lane::Batched,
            decode_debt_us: 0,
            contended: false,
        };
    }

    if state.turn == Turn::PrefillNext && state.decode_debt_us == 0 {
        State {
            turn: Turn::DecodeNext,
            chosen: Lane::Prefill,
            decode_debt_us: 0,
            contended: true,
        }
    } else {
        State {
            turn: if state.decode_debt_us == 0 {
                Turn::PrefillNext
            } else {
                Turn::DecodeNext
            },
            chosen: Lane::Decode,
            decode_debt_us: state.decode_debt_us,
            contended: true,
        }
    }
}

/// Charge elapsed wall time (in microseconds) for the just-completed lane iteration.
///
/// - Uncontended iterations never carry debt (`decode_debt_us = 0`).
/// - A contended `Lane::Prefill` accrues `elapsed_us * DECODE_DEBT_MULT` (clamped to
///   `MAX_DECODE_DEBT_US`) and leaves `turn = Turn::DecodeNext`.
/// - A contended `Lane::Decode` subtracts `elapsed_us` from `decode_debt_us` and flips
///   `turn` back to `Turn::PrefillNext` once `decode_debt_us == 0`.
pub fn record_elapsed(state: State, elapsed_us: u64) -> State {
    if !state.contended {
        return State {
            decode_debt_us: 0,
            ..state
        };
    }
    match state.chosen {
        Lane::Prefill => {
            let owed = elapsed_us.saturating_mul(DECODE_DEBT_MULT);
            let next_debt = state
                .decode_debt_us
                .saturating_add(owed)
                .min(MAX_DECODE_DEBT_US);
            State {
                turn: Turn::DecodeNext,
                decode_debt_us: next_debt,
                ..state
            }
        }
        Lane::Decode => {
            let next_debt = state.decode_debt_us.saturating_sub(elapsed_us);
            State {
                turn: if next_debt == 0 {
                    Turn::PrefillNext
                } else {
                    Turn::DecodeNext
                },
                decode_debt_us: next_debt,
                ..state
            }
        }
        Lane::Batched => State {
            decode_debt_us: 0,
            ..state
        },
    }
}

/// Phase of one sequence, derived from the same two fields the loop already had.
///
/// This replaces scattered `prefill_idx < prompt_tokens.len()` comparisons so
/// "is this request still prefilling?" has one answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "`specs/SchedulerLane.tla` proves this machine over exactly these arms, so an unhandled future arm has to be a compile error rather than a silent default"
)]
pub enum SeqPhase {
    /// Prompt tokens are still being written into the KV window.
    Prefilling,
    /// Prompt is fully in KV; the sequence is generating.
    Decoding,
}

/// Reports whether a sequence is still writing its prompt into the KV window.
#[inline]
pub fn seq_phase(prefill_idx: usize, promt_tokens: usize) -> SeqPhase {
    if prefill_idx < promt_tokens {
        SeqPhase::Prefilling
    } else {
        SeqPhase::Decoding
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both lanes have work.
    fn both_lanes() -> Event {
        Event {
            has_prefill: true,
            has_decode: true,
        }
    }

    /// Only the prefill lane has work.
    fn prefill_only() -> Event {
        Event {
            has_prefill: true,
            has_decode: false,
        }
    }

    /// Only the decode lane has work.
    fn decode_only() -> Event {
        Event {
            has_prefill: false,
            has_decode: true,
        }
    }

    /// Neither lane has work.
    fn no_work() -> Event {
        Event {
            has_prefill: false,
            has_decode: false,
        }
    }

    #[test]
    fn new_state_prefills_first() {
        let state = State::new();
        assert_eq!(state.turn, Turn::PrefillNext);
        assert_eq!(state.chosen, Lane::Batched);
        assert_eq!(state.decode_debt_us, 0);
    }

    #[test]
    fn prefill_only_work_keeps_prefilling() {
        let mut state = State::new();
        for _ in 0..3 {
            state = step(state, prefill_only());
            state = record_elapsed(state, 50_000);
            assert_eq!(state.chosen, Lane::Prefill);
            assert_eq!(state.decode_debt_us, 0);
        }
        assert_eq!(state.turn, Turn::DecodeNext, "turn is set even with no decoder present");
    }

    #[test]
    fn decode_only_work_keeps_decoding() {
        let mut state = State::new();
        for _ in 0..3 {
            state = step(state, decode_only());
            state = record_elapsed(state, 10_000);
            assert_eq!(state.chosen, Lane::Decode);
            assert_eq!(state.decode_debt_us, 0);
        }
        assert_eq!(state.turn, Turn::PrefillNext);
    }

    #[test]
    fn both_lanes_alternate_one_prefill_then_one_decode_when_debt_repaid_in_one_step() {
        let mut state = State::new();
        let mut lanes = Vec::new();
        for _ in 0..6 {
            state = step(state, both_lanes());
            lanes.push(state.chosen);
            let dur = if state.chosen == Lane::Prefill { 5_000 } else { 10_000 };
            state = record_elapsed(state, dur);
        }
        assert_eq!(
            lanes,
            vec![
                Lane::Prefill,
                Lane::Decode,
                Lane::Prefill,
                Lane::Decode,
                Lane::Prefill,
                Lane::Decode
            ]
        );
    }

    #[test]
    fn heavy_prefill_chunk_repays_multiple_decode_steps_before_next_prefill() {
        let mut state = State::new();
        // Contended 30 ms prefill accrues 60 ms decode debt (2x).
        state = step(state, both_lanes());
        assert_eq!(state.chosen, Lane::Prefill);
        state = record_elapsed(state, 30_000);
        assert_eq!(state.decode_debt_us, 60_000);
        assert_eq!(state.turn, Turn::DecodeNext);

        // Five 10 ms decode steps leave 10 ms debt -> still DecodeNext!
        for step_idx in 0..5 {
            state = step(state, both_lanes());
            assert_eq!(state.chosen, Lane::Decode, "decode step {step_idx} must repay debt");
            state = record_elapsed(state, 10_000);
            assert_eq!(state.turn, Turn::DecodeNext);
        }
        assert_eq!(state.decode_debt_us, 10_000);

        // Sixth 10 ms decode step clears remaining debt -> flips to PrefillNext!
        state = step(state, both_lanes());
        assert_eq!(state.chosen, Lane::Decode);
        state = record_elapsed(state, 10_000);
        assert_eq!(state.decode_debt_us, 0);
        assert_eq!(state.turn, Turn::PrefillNext);

        // Now Prefill runs again.
        state = step(state, both_lanes());
        assert_eq!(state.chosen, Lane::Prefill);
    }

    #[test]
    fn decode_debt_clamps_and_resets_when_contention_ends() {
        let mut state = step(State::new(), both_lanes());
        state = record_elapsed(state, 5_000_000);
        assert_eq!(state.decode_debt_us, MAX_DECODE_DEBT_US);

        // When decoders finish, remaining prefill resets debt immediately.
        state = step(state, prefill_only());
        assert_eq!(state.chosen, Lane::Prefill);
        assert_eq!(state.decode_debt_us, 0);
    }

    #[test]
    fn no_work_falls_through_to_the_batched_step_and_keeps_turn() {
        let after_prefill = step(State::new(), prefill_only());
        let idled = step(after_prefill, no_work());
        assert_eq!(idled.chosen, Lane::Batched);
        assert_eq!(idled.turn, Turn::DecodeNext, "an idle iteration must not steal fairness");

        // A decoder arriving after the idle iteration is served immediately.
        let next = step(idled, both_lanes());
        assert_eq!(next.chosen, Lane::Decode);
    }

    #[test]
    fn seq_phase_maches_the_loops_previous_predicate() {
        assert_eq!(seq_phase(0, 5), SeqPhase::Prefilling);
        assert_eq!(seq_phase(4, 5), SeqPhase::Prefilling);
        assert_eq!(seq_phase(5, 5), SeqPhase::Decoding);
        assert_eq!(seq_phase(6, 5), SeqPhase::Decoding);
        assert_eq!(seq_phase(0, 0), SeqPhase::Decoding, "an empty prompt decodes immediately");
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "one sequential TLA+ conformance trace exercising admit, prefill debt accrual, two-step decode repayment, abort, and completion"
    )]
    fn everystate_conform_scheduler_lane_trace() {
        use std::io::Write as _;

        let turn_str = |t: Turn| match t {
            Turn::PrefillNext => "prefill",
            Turn::DecodeNext => "decode",
        };
        let lane_str = |l: Lane| match l {
            Lane::Prefill => "prefill",
            Lane::Decode => "decode",
            Lane::Batched => "batched",
        };
        // Quantize microseconds into 10 ms debt units matching `specs/SchedulerLane.tla`.
        let debt_units = |us: u64| us / 10_000;

        // Drive real `lane::step` + `lane::record_elapsed` across a 2-slot interleaved
        // heavy-prefill (2 debt units) + 2-step decode repayment + abort sequence and verify
        // every state transition conforms to `specs/SchedulerLane.tla`.
        let mut s = State::new();
        let mut lines = vec![format!(
            r#"{{"state":{{"laneTurn":"{}","lastLane":"{}","decodeDebt":{},"prefillStreak":0,"dsparkViolation":false,"debtViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
            debt_units(s.decode_debt_us),
        )];
        // Admit slot 1
        lines.push(format!(
            r#"{{"action":"Admit","params":[1],"state":{{"laneTurn":"{}","lastLane":"{}","decodeDebt":{}}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
            debt_units(s.decode_debt_us),
        ));
        // PrefillFinish slot 1 (synced=true, cost=1, uncontended -> debt=0)
        s = step(s, prefill_only());
        s = record_elapsed(s, 5_000);
        assert_eq!(s.chosen, Lane::Prefill);
        lines.push(format!(
            r#"{{"action":"PrefillFinish","params":[1,true,1],"state":{{"laneTurn":"{}","lastLane":"{}","decodeDebt":{},"prefillStreak":0,"debtViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
            debt_units(s.decode_debt_us),
        ));
        // DecodeDsparkB1 slot 1 (uncontended -> debt=0)
        s = step(s, decode_only());
        s = record_elapsed(s, 10_000);
        assert_eq!(s.chosen, Lane::Decode);
        lines.push(format!(
            r#"{{"action":"DecodeDsparkB1","params":[1],"state":{{"laneTurn":"{}","lastLane":"{}","decodeDebt":{},"prefillStreak":0,"dsparkViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
            debt_units(s.decode_debt_us),
        ));
        // Admit slot 2 while slot 1 is decoding
        lines.push(format!(
            r#"{{"action":"Admit","params":[2],"state":{{"laneTurn":"{}","lastLane":"{}","decodeDebt":{}}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
            debt_units(s.decode_debt_us),
        ));
        // Contended heavy PrefillChunk slot 2 (10 ms -> 20 ms = 2 debt units!)
        s = step(s, both_lanes());
        s = record_elapsed(s, 10_000);
        assert_eq!(s.chosen, Lane::Prefill);
        assert_eq!(debt_units(s.decode_debt_us), 2);
        lines.push(format!(
            r#"{{"action":"PrefillChunk","params":[2,2],"state":{{"laneTurn":"{}","lastLane":"{}","decodeDebt":{},"prefillStreak":1,"debtViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
            debt_units(s.decode_debt_us),
        ));
        // First DecodeBatched repays 1 unit -> debt=1, laneTurn stays "decode"!
        s = step(s, both_lanes());
        s = record_elapsed(s, 10_000);
        assert_eq!(s.chosen, Lane::Decode);
        assert_eq!(debt_units(s.decode_debt_us), 1);
        assert_eq!(s.turn, Turn::DecodeNext);
        lines.push(format!(
            r#"{{"action":"DecodeBatched","state":{{"laneTurn":"{}","lastLane":"{}","decodeDebt":{},"prefillStreak":0,"debtViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
            debt_units(s.decode_debt_us),
        ));
        // Second DecodeBatched clears debt -> debt=0, laneTurn flips to "prefill"!
        s = step(s, both_lanes());
        s = record_elapsed(s, 10_000);
        assert_eq!(s.chosen, Lane::Decode);
        assert_eq!(debt_units(s.decode_debt_us), 0);
        assert_eq!(s.turn, Turn::PrefillNext);
        lines.push(format!(
            r#"{{"action":"DecodeBatched","state":{{"laneTurn":"{}","lastLane":"{}","decodeDebt":{},"prefillStreak":0,"debtViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
            debt_units(s.decode_debt_us),
        ));
        // Abort slot 2 mid-prefill, then complete slot 1
        lines.push(r#"{"action":"AbortSlot","params":[2],"state":{"decodeDebt":0,"prefillStreak":0}}"#.into());
        lines.push(r#"{"action":"CompleteDecode","params":[1],"state":{"kvFree":6,"totalReserved":0,"decodeDebt":0}}"#.into());

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/SchedulerLane.tla");
        if spec_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-scheduler-lane-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for l in &lines {
                    writeln!(f, "{l}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-trace"])
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
