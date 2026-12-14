//! Signal-activated live request + engine-step trace recorder (`SIGUSR1` / `ds serve --trace`).
//!
//! Zero hot-path overhead when inactive (a single relaxed `AtomicBool::load`).
//! When toggled on via `SIGUSR1`, writes:
//!   - `requests.jsonl`: exact incoming HTTP API queries (`/v1/responses`, `/v1/chat/completions`)
//!     with relative arrival offsets, timings, and token counts for faithful replay (`scripts/replay_trace.py`).
//!   - `steps.jsonl`: per-step GPU scheduler trace (prefill/decode/DSpark timings, temperatures,
//!     active concurrency, `DSpark` skip reasons, and free `HBM3e`).
//!   - `summary.md`: human-readable latency & bottleneck summary written automatically on stop.
//!   - `/tmp/ds-trace-latest` symlink pointing to the active/most recent trace directory.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::nums::{signed_u64, total_u64, unix_i64, wide_f64};
const MAX_TRACE_STEPS: usize = 8_000;
const MAX_TRACE_REQUESTS: usize = 500;
const MAX_TRACE_SECS: u64 = 180;

static TRACE_ACTIVE: AtomicBool = AtomicBool::new(false);
static TRACE_STATE: OnceLock<Mutex<Option<ActiveTrace>>> = OnceLock::new();

fn state_lock() -> &'static Mutex<Option<ActiveTrace>> {
    TRACE_STATE.get_or_init(|| Mutex::new(None))
}

/// Reports whether live trace capture is current ly active.
#[inline]
pub fn is_trace_active() -> bool {
    TRACE_ACTIVE.load(Ordering::Relaxed)
}

/// Path of the active capture directory, or `None` when capture is off.
pub fn active_trace_dir() -> Option<String> {
    if !is_trace_active() {
        return None;
    }
    let guard = state_lock().lock().ok()?;
    guard.as_ref().map(|t| t.dir.display().to_string())
}

#[derive(Debug, Clone)]
/// Outcome of one `SIGUSR1` trace toggle.
pub struct TraceToggleResult {
    /// Whether capture is active after the toggle.
    pub active: bool,
    /// Directory the reciepts landed in (or would land in, when just stopped).
    pub dir: PathBuf,
    /// Engine steps captured by the capture that just ended.
    pub steps_captured: usize,
    /// HTTP requests captured by the capture that just ended.
    pub requests_captured: usize,
}

#[derive(Debug, Clone)]
/// One scheduler step as it is written into `steps.jsonl`.
pub struct StepTraceEvent {
    /// Wall-clock duration of the step in microseconds.
    pub dur_us: u64,
    /// Step kind the scheduler ran (`decode_dspark_b1`, `prefill_chunk`, ...).
    pub kind: &'static str,
    /// Sequences the scheduler considered active.
    pub active: usize,
    /// Sequences still waiting for admittance.
    pub waiting: usize,
    /// Sequences with decode work ready this step.
    pub decode_ready: usize,
    /// Sequences with prefill work ready this step.
    pub prefill_ready: usize,
    /// Rows the batched step packed.
    pub batch: usize,
    /// Highest position the step wrote.
    pub pos_max: usize,
    /// Prompt tokens the packed rows carried.
    pub prompt_tokens: usize,
    /// Prefix-cached tokens the packed rows reused.
    pub cached_tokens: usize,
    /// Sampling temperatures of the packed rows.
    pub temps: Vec<f32>,
    /// DSpark-5 drafts that passed the target verify unchanged.
    pub dspark_synced: usize,
    /// Draft tokens the verifier emitted for this step.
    pub dspark_emitted: usize,
    /// Draft tokens the verifier accepted for this step.
    pub dspark_accepted: usize,
    /// Why the step skipp ed DSpark-5, when it did.
    pub dspark_skip_reason: Option<&'static str>,
    /// Microseconds the draft stage took.
    pub draft_us: u64,
    /// Microseconds the verify stage took.
    pub verify_us: u64,
    /// Free HBM in MiB observed by the Step-0/Node-1 probe, when one ran.
    pub node1_hbm_free_mib: Option<f64>,
}

struct KindStats {
    count: usize,
    total_us: u64,
    durs_us: Vec<u64>,
}

struct ActiveTrace {
    dir: PathBuf,
    started_at: Instant,
    steps_file: BufWriter<File>,
    requests_file: BufWriter<File>,
    steps_captured: usize,
    requests_captured: usize,
    last_decode_ts_us: Option<u64>,
    max_decode_gap_us: u64,
    kind_stats: BTreeMap<&'static str, KindStats>,
    dspark_skip_counts: BTreeMap<&'static str, usize>,
    total_dspark_emitted: usize,
    total_dspark_accepted: usize,
}

impl ActiveTrace {
    fn open_new() -> std::io::Result<Self> {
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let stamp = format_utc_stamp(now_secs);
        let base_dir = PathBuf::from("results/traces");
        let dir = if fs::create_dir_all(&base_dir).is_ok() {
            base_dir.join(format!("trace-{stamp}"))
        } else {
            PathBuf::from(format!("/tmp/ds-trace-{stamp}"))
        };
        fs::create_dir_all(&dir)?;

        let steps_file = BufWriter::new(
            OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(dir.join("steps.jsonl"))?,
        );
        let requests_file = BufWriter::new(
            OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(dir.join("requests.jsonl"))?,
        );

        #[cfg(unix)]
        {
            let link = Path::new("/tmp/ds-trace-latest");
            let _ = fs::remove_file(link);
            let abs_dir = fs::canonicalize(&dir).unwrap_or_else(|_| dir.clone());
            let _ = std::os::unix::fs::symlink(&abs_dir, link);
        }

        Ok(Self {
            dir,
            started_at: Instant::now(),
            steps_file,
            requests_file,
            steps_captured: 0,
            requests_captured: 0,
            last_decode_ts_us: None,
            max_decode_gap_us: 0,
            kind_stats: BTreeMap::new(),
            dspark_skip_counts: BTreeMap::new(),
            total_dspark_emitted: 0,
            total_dspark_accepted: 0,
        })
    }

    fn finalize_and_write_summary(&mut self) {
        use std::fmt::Write as _;
        let _ = self.steps_file.flush();
        let _ = self.requests_file.flush();
        let wall_ms = self.started_at.elapsed().as_secs_f64() * 1000.0;

        let mut md = String::with_capacity(4096);
        let _ = writeln!(md, "# Live Trace Capture Summary\n");
        let _ = writeln!(md, "- **Directory**: `{}`", self.dir.display());
        let _ = writeln!(md, "- **Duration**: `{wall_ms:.1} ms`");
        let _ = writeln!(
            md,
            "- **Captured**: `{}` HTTP requests (`requests.jsonl`), `{}` engine steps (`steps.jsonl`)",
            self.requests_captured, self.steps_captured
        );
        let _ = writeln!(
            md,
            "- **Max decode-to-decode gap**: `{:.1} ms`",
            wide_f64(self.max_decode_gap_us) / 1000.0
        );
        if self.total_dspark_emitted > 0 {
            let steps_dspark: usize = self
                .kind_stats
                .iter()
                .filter(|(k, _)| k.starts_with("decode_dspark_b"))
                .map(|(_, s)| s.count)
                .sum();
            let _ = writeln!(
                md,
                "- **DSpark**: `{}` emitted tokens (`{}` accepted drafts across `{}` DSpark steps)",
                self.total_dspark_emitted, self.total_dspark_accepted, steps_dspark
            );
        }
        let _ = writeln!(md, "\n## Engine Step Breakdown\n");
        let _ = writeln!(
            md,
            "| Kind | Steps | Total ms | % Wall | p50 ms | p95 ms | Max ms |"
        );
        let _ = writeln!(md, "| --- | ---: | ---: | ---: | ---: | ---: | ---: |");
        for (kind, st) in &mut self.kind_stats {
            st.durs_us.sort_unstable();
            let n = st.durs_us.len();
            let p50 = if n > 0 { st.durs_us[n / 2] } else { 0 };
            let p95 = if n > 0 {
                st.durs_us[(n * 95 / 100).min(n - 1)]
            } else {
                0
            };
            let max_v = st.durs_us.last().copied().unwrap_or(0);
            let tot_ms = wide_f64(st.total_us) / 1000.0;
            let pct = if wall_ms > 0.0 {
                (tot_ms / wall_ms) * 100.0
            } else {
                0.0
            };
            let _ = writeln!(
                md,
                "| `{kind}` | {} | {:.1} | {:.1}% | {:.2} | {:.2} | {:.2} |",
                st.count,
                tot_ms,
                pct,
                wide_f64(p50) / 1000.0,
                wide_f64(p95) / 1000.0,
                wide_f64(max_v) / 1000.0
            );
        }
        if !self.dspark_skip_counts.is_empty() {
            let _ = writeln!(md, "\n## Why Decode Skipped DSpark-5\n");
            for (reason, cnt) in &self.dspark_skip_counts {
                let _ = writeln!(md, "- `{reason}`: `{cnt}` steps");
            }
        }
        let _ = writeln!(md, "\n## Replay Command\n");
        let _ = writeln!(
            md,
            "```bash\n./scripts/replay_trace.py {} --url http://127.0.0.1:8002\n```",
            self.dir.display()
        );
        let _ = fs::write(self.dir.join("summary.md"), md);
    }
}

/// Toggle live trace capture on/off (invoked from `SIGUSR1` handler).
///
/// # Errors
///
/// Propagates the I/O error of writing the capture's summary and closing its files.
pub fn toggle_trace_capture() -> std::io::Result<TraceToggleResult> {
    let mut guard = state_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(mut active) = guard.take() {
        TRACE_ACTIVE.store(false, Ordering::Release);
        active.finalize_and_write_summary();
        Ok(TraceToggleResult {
            active: false,
            dir: active.dir,
            steps_captured: active.steps_captured,
            requests_captured: active.requests_captured,
        })
    } else {
        let created = ActiveTrace::open_new()?;
        let dir = created.dir.clone();
        *guard = Some(created);
        TRACE_ACTIVE.store(true, Ordering::Release);
        Ok(TraceToggleResult {
            active: true,
            dir,
            steps_captured: 0,
            requests_captured: 0,
        })
    }
}

/// Current monotonic offset in milliseconds since trace capture began (returns `None` when inactive).
#[inline]
pub fn trace_elapsed_ms() -> Option<u64> {
    if !is_trace_active() {
        return None;
    }
    let guard = state_lock().lock().ok()?;
    guard
        .as_ref()
        .map(|t| total_u64(t.started_at.elapsed().as_millis()))
}

/// Record one completed HTTP API query for exact replay (`requests.jsonl`).
#[expect(
    clippy::too_many_arguments,
    reason = "the recorded fields are the HTTP reciept schema itself; a struct wrapper would rename them at both ends with no safer shape"
)]
pub fn record_http_request(
    endpoint: &str,
    arrival_ms: u64,
    body_json: &str,
    status: u16,
    ttft_ms: Option<f64>,
    e2e_ms: f64,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
) {
    if !is_trace_active() {
        return;
    }
    let mut guard = state_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ref mut tr) = *guard else {
        TRACE_ACTIVE.store(false, Ordering::Relaxed);
        return;
    };
    let ttft_str = match ttft_ms {
        Some(v) if v.is_finite() => format!("{v:.2}"),
        _ => "null".to_string(),
    };
    let _ = writeln!(
        tr.requests_file,
        "{{\"endpoint\":\"{endpoint}\",\"arrival_ms\":{arrival_ms},\"status\":{status},\"ttft_ms\":{ttft_str},\"e2e_ms\":{e2e_ms:.2},\"prompt_tokens\":{prompt_tokens},\"cached_tokens\":{cached_tokens},\"output_tokens\":{output_tokens},\"body\":{body_json}}}"
    );
    let _ = tr.requests_file.flush();
    tr.requests_captured += 1;

    if (tr.requests_captured >= MAX_TRACE_REQUESTS
        || tr.started_at.elapsed().as_secs() >= MAX_TRACE_SECS)
        && let Some(mut finished) = guard.take() {
            TRACE_ACTIVE.store(false, Ordering::Release);
            finished.finalize_and_write_summary();
            tracing::info!(
                dir = %finished.dir.display(),
                requests = finished.requests_captured,
                steps = finished.steps_captured,
                "Auto-stopped trace capture at safety cap"
            );
        }
}

/// Record one GPU engine scheduler step (`steps.jsonl`).
pub fn record_engine_step(ev: &StepTraceEvent) {
    if !is_trace_active() {
        return;
    }
    let mut guard = state_lock().lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(ref mut tr) = *guard else {
        TRACE_ACTIVE.store(false, Ordering::Relaxed);
        return;
    };

    let ts_us = total_u64(tr.started_at.elapsed().as_micros());
    if ev.kind.starts_with("decode_") {
        if let Some(prev) = tr.last_decode_ts_us {
            let gap = ts_us.saturating_sub(prev);
            if gap > tr.max_decode_gap_us {
                tr.max_decode_gap_us = gap;
            }
        }
        tr.last_decode_ts_us = Some(ts_us);
    }
    let st = tr.kind_stats.entry(ev.kind).or_insert_with(|| KindStats {
        count: 0,
        total_us: 0,
        durs_us: Vec::new(),
    });
    st.count += 1;
    st.total_us += ev.dur_us;
    st.durs_us.push(ev.dur_us);

    if let Some(reason) = ev.dspark_skip_reason {
        *tr.dspark_skip_counts.entry(reason).or_insert(0) += 1;
    }
    tr.total_dspark_emitted += ev.dspark_emitted;
    tr.total_dspark_accepted += ev.dspark_accepted;

    let temps_json: String = ev
        .temps
        .iter()
        .map(|t| format!("{t:.2}"))
        .collect::<Vec<_>>()
        .join(",");
    let skip_json = match ev.dspark_skip_reason {
        Some(r) => format!("\"{r}\""),
        None => "null".to_string(),
    };
    let hbm_json = match ev.node1_hbm_free_mib {
        Some(v) => format!("{v:.1}"),
        None => "null".to_string(),
    };
    let _ = writeln!(
        tr.steps_file,
        "{{\"ts_us\":{ts_us},\"dur_us\":{},\"kind\":\"{}\",\"active\":{},\"waiting\":{},\"decode_ready\":{},\"prefill_ready\":{},\"batch\":{},\"pos_max\":{},\"prompt_tokens\":{},\"cached_tokens\":{},\"temps\":[{temps_json}],\"dspark_synced\":{},\"dspark_emitted\":{},\"dspark_accepted\":{},\"dspark_skip\":{skip_json},\"draft_us\":{},\"verify_us\":{},\"hbm_free_mib\":{hbm_json}}}",
        ev.dur_us,
        ev.kind,
        ev.active,
        ev.waiting,
        ev.decode_ready,
        ev.prefill_ready,
        ev.batch,
        ev.pos_max,
        ev.prompt_tokens,
        ev.cached_tokens,
        ev.dspark_synced,
        ev.dspark_emitted,
        ev.dspark_accepted,
        ev.draft_us,
        ev.verify_us,
    );
    tr.steps_captured += 1;

    if (tr.steps_captured >= MAX_TRACE_STEPS
        || tr.started_at.elapsed().as_secs() >= MAX_TRACE_SECS)
        && let Some(mut finished) = guard.take() {
            TRACE_ACTIVE.store(false, Ordering::Release);
            finished.finalize_and_write_summary();
            tracing::info!(
                dir = %finished.dir.display(),
                requests = finished.requests_captured,
                steps = finished.steps_captured,
                "Auto-stopped trace capture at safety cap"
            );
        }
}

fn format_utc_stamp(unix_secs: u64) -> String {
    // Civil date from Unix epoch (Howard Hinnant algorithm, zero external deps).
    let days = unix_i64(unix_secs / 86_400);
    let rem = unix_secs % 86_400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = signed_u64(z - era * 146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = unix_i64(yoe) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let yr = if m <= 2 { y + 1 } else { y };
    format!("{yr:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}")
}
