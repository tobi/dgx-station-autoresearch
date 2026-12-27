//! Continuous-batching async inference scheduler with prefix-cached KV management
//! and arena-backed zero-churn decode steps.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{Result, ensure};
use ds_arena::BumpArena;
use ds_config::ds41;
use ds_engram::EngramHasher;
use ds_frontend::DeepSeekTokenizer;
use ds_weights::SafetensorsStore;
use tracing::{error, info};

/// Runtime-agnostic stats fanout built on `flume` (zero Tokio dependency).
#[derive(Clone, Default)]
struct StatsBus {
    subs: Arc<Mutex<Vec<flume::Sender<RequestStats>>>>,
}

impl StatsBus {
    fn subscribe(&self) -> flume::Receiver<RequestStats> {
        let (tx, rx) = flume::bounded(256);
        self.subs
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(tx);
        rx
    }

    fn send(&self, stats: &RequestStats) {
        let mut subs = self.subs.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        subs.retain(|tx| match tx.try_send(stats.clone()) {
            Ok(()) | Err(flume::TrySendError::Full(_)) => true,
            Err(flume::TrySendError::Disconnected(_)) => false,
        });
    }
}

use crate::dspark_control::DsparkAvailability;
use crate::image_prefix::{ImageInterner, ImageSpan};
use crate::kv_cache::{KV_BLOCK_TOKENS, PagedKvAllocator, block_keys};
use crate::lane::{self, Lane, SeqPhase, seq_phase};
use crate::metrics::{EngineMetrics, RequestCompletion};
use crate::nums::{count_i32, idx_usize, size_f64, total_u64, wide_f64};
use crate::prefix_policy::PrefixView;
use crate::model::{
    DsparkBatchItem, DsparkSlotWindowState, GB300_ACTUAL_MAX_CONTEXT_TOKENS, Gb300ModelRunner,
    MAX_RUNNER_TOKENS, init_rng_state, prefill_chunk_dspark_seeded_tail,
};
use crate::suffix_draft::SuffixDrafter;

/// Whether greedy draft verification halts on `ds41::EOS_TOKEN_ID`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EosPolicy {
    StopOnEos,
    IgnoreEos,
}

/// Exact greedy speculative verification over target argmax predictions `target_preds` (`len == 1 + k`)
/// and proposed `draft` tokens (`len == k`).
///
/// Always commits `target_preds[0]`, then accepts each `draft[i]` iff `target_preds[i] == draft[i]`
/// (continuing to `target_preds[i + 1]`), stopping immediately on EOS (unless `EosPolicy::IgnoreEos`),
/// `max_emit`, or the first mismatch. Because every committed token is an exact target argmax
/// conditioned on the exact committed prefix, output is 100% bit-identical to plain greedy decode.
#[must_use]
pub(crate) fn verify_greedy_draft_tokens(
    target_preds: &[u32],
    draft: &[u32],
    max_emit: usize,
    eos_policy: EosPolicy,
) -> (Vec<u32>, usize) {
    let k = draft.len();
    let vlen = target_preds.len().min(k + 1);
    let mut emitted = Vec::with_capacity(vlen);
    let mut n_accepted = 0usize;
    for (idx, &pred) in target_preds.iter().take(vlen).enumerate() {
        emitted.push(pred);
        let is_eos = eos_policy == EosPolicy::StopOnEos && pred == ds41::EOS_TOKEN_ID;
        if is_eos || emitted.len() >= max_emit {
            break;
        }
        if idx < k && pred == draft[idx] {
            n_accepted += 1;
        } else {
            break;
        }
    }
    (emitted, n_accepted)
}

static NEXT_UNSEEDED_RNG: AtomicU64 = AtomicU64::new(0xD1B5_4A32_D192_ED03u64);

#[inline]
fn seed_sequence_rng(seed: Option<u64>) -> u64 {
    let mut fallback = if seed.is_none() {
        NEXT_UNSEEDED_RNG.fetch_add(0x9E37_79B9_7F4A_7C15, AtomicOrdering::Relaxed)
    } else {
        0
    };
    init_rng_state(seed, &mut fallback)
}

/// Which engine a handle serves, and therefore how much GPU the request path touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new engine mode must be wired into admission, KV and startup here, not wildcarded"
)]
pub enum EngineMode {
    /// Full 40-layer DeepSeek-V4.1-Flash-1214 on GB300 `HBM3e` + Grace C2C UVA.
    Gb300Full,
    /// Real Layer-0 DeepSeek-V4.1 SM103 GPU execution (<1.2 GiB HBM, safe alongside vllm-current).
    Gb300Probe,
    /// Deterministic coding-agent mock stream (zero GPU memory; tests Responses API + concurrency).
    Mock,
}

/// One admission request: already-tokenized prompt plus its sampling and tool settings.
#[derive(Debug, Clone)]
pub struct GenerationRequest {
    /// Caller-supplied id, echoed in stats so a client can correlate a stream with its reciept.
    pub request_id: String,
    /// Formatted prompt tokens, including the native `DeepSeek` chat/tool prefix.
    pub prompt_tokens: Vec<u32>,
    /// Output budget; shares the native context window with `prompt_tokens`.
    pub max_output_tokens: usize,
    /// Sampling temperature; `0.0` selects greody decode.
    pub temperature: f32,
    /// Nucleus cut for non-greody sampling.
    pub top_p: f32,
    /// Explicit RNG seed, or `None` to draw one from the process counter.
    pub seed: Option<u64>,
    /// Whether EOS is ignored so a scripted completion runs to its budget.
    pub ignore_eos: bool,
    /// Whether the prompt carries tool definitions (drives DSML tool-call parsing).
    pub has_tools: bool,
    /// Whether the caller expects `think` reasoning before the answer.
    pub thinking_enabled: bool,
    /// Pre-encoded images whose aligner spans are spliced into the prompt.
    pub images: Vec<ds_frontend::PreparedImage>,
    /// Optional JSON / JSON-Schema structured-output constraint (`response_format` / `text.format` / `guided_json`).
    pub structured_output: Option<ds_frontend::StructuredOutputSpec>,
    /// Optional prefix-cache partition salt (`None` shares only with `None`).
    pub cache_salt: Option<String>,
    /// Optional sorted token IDs strictly suppressed via `logit_bias: -100`.
    pub suppressed_tokens: Vec<u32>,
}

/// Native checkpoint context window (`config.json` `max_position_embeddings`).
/// Reported for diagnostics only; the enforced bound is
/// `GB300_ACTUAL_MAX_CONTEXT_TOKENS`, which now equals it. The retired Stage 1 8K
/// admission bound no longer exists anywhere in this crate.
const NATIVE_CHECKPOINT_CONTEXT_TOKENS: usize = 1_048_576;

/// Returns the enforced per-request context bound (`prompt_tokens + max_output_tokens`)
/// for `mode`, or `None` for `EngineMode::Mock` which allocates no GPU KV buffers.
#[inline]
pub fn actual_max_context_tokens(mode: EngineMode) -> Option<usize> {
    match mode {
        EngineMode::Gb300Full | EngineMode::Gb300Probe => Some(GB300_ACTUAL_MAX_CONTEXT_TOKENS),
        EngineMode::Mock => None,
    }
}

/// Output budget a request can still decode inside its KV window after its prompt.
///
/// This is the *only* output-length limit the real engines impose: the native checkpoint
/// context (`1_048_576` tokens) shared between prompt and generation. There is no smaller
/// default cap, model output ceiling, or per-endpoint budget anywhere in the workspace —
/// an omitted `max_output_tokens` means "all remaining context". `Mock` allocates no KV
/// buffers and its scripted completion is already bounded by the script, so it reports
/// `usize::MAX` (bounded completion, unbounded budget).
#[inline]
pub fn available_output_tokens(mode: EngineMode, prompt_tokens: usize) -> usize {
    match actual_max_context_tokens(mode) {
        Some(max_ctx) => max_ctx.saturating_sub(prompt_tokens),
        None => usize::MAX,
    }
}

/// Overflow-safe admission check for `prompt_tokens + max_output_tokens` against the
/// GB300 real-engine context capacity (`1_048_576` tokens, full native checkpoint context).
/// Preserves `Mock` mode where no GPU KV buffers are allocated.
///
/// # Errors
///
/// Returns the admission message when the pair overflows `usize` or exceeds the real-engine
/// context bound; `Mock` mode always admits.
pub fn validate_admission_bounds(
    mode: EngineMode,
    prompt_tokens: usize,
    max_output_tokens: usize,
) -> std::result::Result<(), String> {
    let Some(max_ctx) = actual_max_context_tokens(mode) else {
        return Ok(());
    };
    match prompt_tokens.checked_add(max_output_tokens) {
        None => Err(format!(
            "context length overflow: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) overflows usize; real-engine limit is {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS})"
        )),
        Some(total) if total > max_ctx => Err(format!(
            "context length exceeded: prompt_tokens ({prompt_tokens}) + max_output_tokens ({max_output_tokens}) = {total} exceeds real-engine limit of {max_ctx} tokens (native checkpoint context is {NATIVE_CHECKPOINT_CONTEXT_TOKENS})"
        )),
        Some(_) => Ok(()),
    }
}

#[inline]
pub(crate) fn effective_cached_tokens(mode: EngineMode, matched_cached_tokens: usize) -> usize {
    match cached_token_reporting(mode) {
        CachedTokenReporting::Withold => 0,
        CachedTokenReporting::Report => matched_cached_tokens,
    }
}

/// Whether a cache hit that the allocator matched may be *reported* to the client.
///
/// This is an explicit policy, not an invariant. Two facts conflict today and the
/// code cannot decide them by itself:
///
/// - `Gb300Full` does not pass `kv_blocks` into `Gb300ModelRunner`, and the runner
///   starts each sequence at `pos = 0` / `prefill_idx = 0`, so prefill is recomputed
///   from the first token even when `match_prefix` matched blocks. Reporting the
///   matched count would then claim GPU prefix reuse that this path does not do.
/// - Measured against a live `Gb300Full` server (2026-11-29), an identical repeat of a
///   5,726-token prompt returned `cached_tokens = 5,725` with TTFT `5,844 ms -> 151 ms`
///   (`evals/cache_eval.py`, `exact_repeat_hit`), so *some* reuse demonstrably happens
///   in the served build. That eval is the gate that decides this: it fails
///   `exact_repeat_hit` if a hit is repported without a matching TTFT drop.
///
/// Until that contradiction is resolved, keep the conservative `Withold` for
/// `Gb300Full` (previous behavior unchanged) rather than inventing a policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new reporting policy must be decided here, not defaulted through a wildcard match"
)]
pub enum CachedTokenReporting {
    /// Report the matched cached token count in API `usage`.
    Report,
    /// Report zero; never claim GPU prefix reuse that the runner did not perform.
    Withold,
}

/// Answers whether `mode` may report matched prefix-cache tokens to the client.
#[inline]
pub fn cached_token_reporting(mode: EngineMode) -> CachedTokenReporting {
    match mode {
        EngineMode::Gb300Full => CachedTokenReporting::Withold,
        EngineMode::Gb300Probe | EngineMode::Mock => CachedTokenReporting::Report,
    }
}

/// One event of a request's stream: prompt stats, a token, completion, or an error.
#[derive(Debug, Clone)]
#[expect(
    clippy::exhaustive_enums,
    reason = "a new stream event must be rendered by the SSE layer here, not wildcarded"
)]
pub enum StreamEvent {
    /// Emitted before the first token when prompt cache hit stats are known early, so stop-sequence
    /// truncation still reports exact `prompt_tokens` and `cached_tokens` in API `usage`.
    PromptStats {
        /// Prompt tokens the request admitted.
        prompt_tokens: usize,
        /// Prompt tokens served from the prefix cache.
        cached_tokens: usize,
    },
    /// One generated token, optionally with the detokenized text already resolved.
    Token {
        /// Native `DeepSeek` token id.
        token_id: u32,
        /// Text the detokenizer produced, when the token completed a UTF-8 piece.
        text_override: Option<String>,
    },
    /// Terminal event carrying the request's final usage counters.
    Finished {
        /// Why decode stopped (`stop`, `length`, `canceled`, ...).
        finish_reason: &'static str,
        /// Prompt tokens the request admitted.
        prompt_tokens: usize,
        /// Prompt tokens served it a prefix cache.
        cached_tokens: usize,
        /// Tokens the verifier emitted.
        output_tokens: usize,
    },
    /// Terminal failure event; the scheduler drops the sequence after sending it.
    Error(String),
}

/// Per-request completion and DSpark-5 speculative decoding telemetry emitted by the engine.
#[derive(Debug, Clone)]
pub struct RequestStats {
    /// Caller-supplied id, so a client can correlate a stream with its reciept.
    pub request_id: String,
    /// Prompt tokens the request admitted.
    pub prompt_tokens: usize,
    /// Prompt tokens served from the prefix cache.
    pub cached_tokens: usize,
    /// Tokens the verifier emitted.
    pub output_tokens: usize,
    /// Why decode stopped (`stop`, `length`, `canceled`, ...).
    pub finish_reason: &'static str,
    /// Wall-clock time from admission to the terminal event.
    pub elapsed_ms: f64,
    /// DSpark-5 verification steps the request ran.
    pub dspark_steps: usize,
    /// Draft tokens the verifier accepted across those steps.
    pub dspark_accepted: usize,
    /// Accepted tokens per verification step.
    pub avg_tok_per_step: f64,
    /// Microseconds spent drafting (summed over the request's steps).
    pub draft_ms: f64,
    /// Microseconds spent verifying drafts.
    pub verify_ms: f64,
    /// Microseconds spent in the seed/RNG path.
    pub seed_ms: f64,
}

struct PendingJob {
    images: Vec<ImageSpan>,
    req: GenerationRequest,
    tx: flume::Sender<StreamEvent>,
    queued_at: Instant,
    pending_constraint: Option<crate::structured::PendingConstraint>,
}

/// Token delivery deferred by one step so CPU channel send + metrics overlap behind the next GPU forward!
struct DeferredTokenSend {
    tx: flume::Sender<StreamEvent>,
    token_id: u32,
    itl_s: Option<f64>,
}

fn flush_deferred_sends(pending: &mut Vec<DeferredTokenSend>, metrics: &EngineMetrics) {
    for d in pending.drain(..) {
        if let Some(itl) = d.itl_s {
            metrics.itl_seconds.observe(itl);
        }
        let _ = d.tx.send(StreamEvent::Token {
            token_id: d.token_id,
            text_override: None,
        });
    }
}

/// Whether a decoding sequence currently has an active/pending structured-output constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DecodeConstraintMode {
    /// No structured-output constraint; eligible for `DSpark` / PLD speculative decode.
    Unconstrained,
    /// Structured-output FSM attached; must run exact `llguidance`-masked decode.
    Constrained,
}

/// Greedy / prompt-lookup drafting state for a decoding sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PldDecodeState {
    /// Non-greedy sampling (`temperature > 1e-4`); PLD ineligible.
    NonGreedy,
    /// Greedy sampling without a suffix-automaton match on this step.
    GreedyNoMatch,
    /// Greedy sampling with a live suffix-automaton match on this step.
    GreedyMatch,
}

/// Per-sequence snapshot used to partition a decode batch into unconstrained speculative
/// (`DSpark`/`PLD`) and plain (`llguidance`-masked or fallback) sub-batches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DecodeCandidate {
    active_idx: usize,
    seq_slot: usize,
    constraint_mode: DecodeConstraintMode,
    bounds_ok: bool,
    dspark_sync: DsparkAvailability,
    pld_state: PldDecodeState,
}

/// Speculative-decode dispatch mode chosen for the unconstrained subset of a decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UnconstrainedSpecMode {
    /// Single-stream DSpark-5 / PLD speculative decode (`B = 1`).
    SingleStream,
    /// Batched multi-stream DSpark-5 / PLD speculative decode (`B in 2..=8`).
    Batched,
}

/// Partitioned decode-step execution plan enabling per-stream `llguidance` + DSpark/PLD coexistence.
///
/// When a decode step mixes constrained and unconstrained streams:
/// - If the unconstrained subset is eligible for DSpark/PLD (`B=1` or `B=2..=8`), unconstrained
///   peers run DSpark/PLD at full speed and constrained peer(s) run exact `llguidance`-masked
///   batched decode in the same scheduler turn (zero starvation).
/// - If the unconstrained subset is NOT eligible for DSpark/PLD, all streams remain in a single
///   combined masked/unmasked batched decode pass to avoid paying two weight reads for no gain.
#[derive(Debug, Clone, PartialEq, Eq)]
struct DecodeBatchPlan {
    /// Unconstrained active indices to run through DSpark/PLD first (empty if none eligible).
    speculative_indices: Vec<usize>,
    /// Speculative dispatch mode when `speculative_indices` is non-empty.
    speculative_mode: Option<UnconstrainedSpecMode>,
    /// Active `seq_slot`s to run through plain (optionally `llguidance`-masked) batched decode.
    /// Stored by `seq_slot` so retirements during the speculative sub-step never invalidate indices.
    plain_slots: Vec<usize>,
}

fn plan_decode_batch(
    candidates: &[DecodeCandidate],
    scratch_max_batch: usize,
    dspark_loaded: DsparkAvailability,
) -> DecodeBatchPlan {
    let mut unconstrained: Vec<&DecodeCandidate> = Vec::with_capacity(candidates.len());
    let mut constrained: Vec<&DecodeCandidate> = Vec::new();
    for c in candidates {
        match c.constraint_mode {
            DecodeConstraintMode::Constrained => constrained.push(c),
            DecodeConstraintMode::Unconstrained => unconstrained.push(c),
        }
    }
    let has_dspark = dspark_loaded == DsparkAvailability::Ready;

    let spec_mode = match unconstrained.len() {
        1 if scratch_max_batch >= 6 => {
            let u = unconstrained[0];
            let synced = has_dspark && u.dspark_sync == DsparkAvailability::Ready;
            let has_pld = u.pld_state == PldDecodeState::GreedyMatch;
            (u.bounds_ok && (synced || has_pld)).then_some(UnconstrainedSpecMode::SingleStream)
        }
        2..=8 if scratch_max_batch >= 16 => {
            let all_bounds_ok = unconstrained.iter().all(|u| u.bounds_ok);
            let all_dspark_synced = has_dspark
                && unconstrained
                    .iter()
                    .all(|u| u.dspark_sync == DsparkAvailability::Ready);
            let all_greedy = unconstrained
                .iter()
                .all(|u| u.pld_state != PldDecodeState::NonGreedy);
            let any_pld = all_greedy
                && unconstrained
                    .iter()
                    .any(|u| u.pld_state == PldDecodeState::GreedyMatch);
            (all_bounds_ok && (all_dspark_synced || any_pld))
                .then_some(UnconstrainedSpecMode::Batched)
        }
        _ => None,
    };

    if let Some(mode) = spec_mode {
        DecodeBatchPlan {
            speculative_indices: unconstrained.iter().map(|u| u.active_idx).collect(),
            speculative_mode: Some(mode),
            plain_slots: constrained.iter().map(|c| c.seq_slot).collect(),
        }
    } else {
        DecodeBatchPlan {
            speculative_indices: Vec::new(),
            speculative_mode: None,
            plain_slots: candidates.iter().map(|c| c.seq_slot).collect(),
        }
    }
}

struct ActiveSeq {
    images: Vec<ImageSpan>,
    req: GenerationRequest,
    tx: flume::Sender<StreamEvent>,
    kv_blocks: Vec<usize>,
    reserved_decode_blocks: usize,
    cached_tokens: usize,
    seq_slot: usize,
    prefill_idx: usize,
    engram_hist: [i64; 3],
    pos: usize,
    generated: usize,
    last_token: u32,
    rng_state: u64,
    queued_at: Instant,
    started_at: Instant,
    first_token_at: Option<Instant>,
    last_token_at: Option<Instant>,
    prompt_stats_sent: bool,
    scripted_chunks: Option<VecDeque<String>>,
    encoded_images: Vec<crate::vision::EncodedImage>,
    constraint: Option<crate::structured::StructuredConstraint>,
    pending_constraint: Option<crate::structured::PendingConstraint>,
    /// Static all-ones `[LOGIT_MASK_WORDS]` mask with `suppressed_tokens` cleared (built once per request).
    suppression_mask: Option<Vec<u32>>,
    /// Bounded 32k-token CPU suffix / prompt-lookup drafter (greedy `Gb300Full` streams only).
    suffix_drafter: Option<SuffixDrafter>,
}

/// Which preallocated buffer backs a sequence's per-step logit bitmask after pass 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepMaskSource {
    /// Active `llguidance` mask buffer (already bitwise-ANDed with any static suppression mask).
    GrammarMaskBuf,
    /// Static `logit_bias: -100` suppression mask alone (or `None` when unconstrained).
    StaticSuppressionOnly,
}

impl ActiveSeq {
    fn prefix(&self) -> PrefixView<'_> {
        PrefixView {
            tokens: &self.req.prompt_tokens,
            images: &self.images,
            salt: self.req.cache_salt.as_deref(),
        }
    }

    /// Returns `true` when this sequence carries any per-step logit constraint (`llguidance`
    /// structured output or strict `logit_bias: -100` token suppression).
    #[inline]
    fn has_logit_constraint(&self) -> bool {
        self.constraint.is_some()
            || self.pending_constraint.is_some()
            || self.suppression_mask.is_some()
    }

    /// Computes the composed per-step logit mask (`llguidance & suppression_mask`, or
    /// `suppression_mask` alone) with zero per-step heap allocation.
    fn compute_step_logit_mask(&mut self) -> Option<&[u32]> {
        let suppression = self.suppression_mask.as_deref();
        if let Some(ref mut c) = self.constraint {
            match c.compute_mask_with_suppression(suppression) {
                Ok(m) => m,
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "llguidance compute_mask failed; falling back to static suppression mask"
                    );
                    suppression
                }
            }
        } else {
            suppression
        }
    }

    /// Pass 1 of batched decode masking: updates `self.constraint.mask_buf` in place (with
    /// `suppression_mask` bitwise-ANDed) and returns which buffer holds the prepared step mask.
    fn prepare_step_logit_mask(&mut self) -> StepMaskSource {
        let suppression = self.suppression_mask.as_deref();
        if let Some(ref mut c) = self.constraint {
            match c.prepare_mask_with_suppression(suppression) {
                Ok(true) => StepMaskSource::GrammarMaskBuf,
                Ok(false) => StepMaskSource::StaticSuppressionOnly,
                Err(e) => {
                    tracing::warn!(
                        error = %e,
                        "llguidance prepare_mask failed; falling back to static suppression mask"
                    );
                    StepMaskSource::StaticSuppressionOnly
                }
            }
        } else {
            StepMaskSource::StaticSuppressionOnly
        }
    }

    /// Pass 2 of batched decode masking: immutably borrows the prepared mask slice (`llguidance &
    /// suppression_mask` when `GrammarMaskBuf`, else `suppression_mask` alone).
    #[inline]
    fn step_logit_mask(&self, source: StepMaskSource) -> Option<&[u32]> {
        match source {
            StepMaskSource::GrammarMaskBuf => self
                .constraint
                .as_ref()
                .map(crate::structured::StructuredConstraint::mask_buf),
            StepMaskSource::StaticSuppressionOnly => self.suppression_mask.as_deref(),
        }
    }

    /// Non-blocking poll for an off-thread compiled grammar constraint.
    fn poll_constraint_nonblocking(&mut self) {
        if self.constraint.is_some() {
            return;
        }
        if let Some(ref pc) = self.pending_constraint
            && let Some(res) = pc.try_take()
        {
            self.pending_constraint = None;
            match res {
                Ok(c) => self.constraint = Some(c),
                Err(e) => tracing::warn!(error = %e, "async structured output compile failed"),
            }
        }
    }

    /// Resolve an off-thread compiled grammar constraint (blocks only if still compiling when needed).
    fn resolve_constraint(&mut self) {
        self.poll_constraint_nonblocking();
        if self.constraint.is_none()
            && let Some(pc) = self.pending_constraint.take()
        {
            match pc.wait() {
                Ok(c) => self.constraint = Some(c),
                Err(e) => tracing::warn!(error = %e, "async structured output compile failed"),
            }
        }
    }
}

struct EngineCore {
    image_ids: parking_lot::Mutex<ImageInterner>,
    submit_tx: Option<flume::Sender<PendingJob>>,
    stats_tx: StatsBus,
    metrics: Arc<EngineMetrics>,
    grammar_compiler: Option<Arc<crate::structured::AsyncGrammarCompiler>>,
    join: Option<thread::JoinHandle<()>>,
}

impl Drop for EngineCore {
    fn drop(&mut self) {
        // Close the submission channel first so ds-engine-core exits its loop and drops
        // GPU/CUDA resources cleanly before process exit / libcudart atexit teardown.
        self.submit_tx.take();
        if let Some(handle) = self.join.take()
            && handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
    }
}

/// Clonable handle a server level holds to reach one running engine process.
#[derive(Clone)]
pub struct EngineHandle {
    core: Arc<EngineCore>,
    mode: EngineMode,
    /// Model id the engine reports on `/v1/models` (`current` and
    /// `deepseek-ai/DeepSeek-V4.1-Flash-1214` both resolve to the loaded checkpoint).
    pub model_name: String,
    /// Concurrent sequences the engine admits before further requests queue.
    pub max_num_seqs: usize,
}

impl std::fmt::Debug for EngineHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EngineHandle")
            .field("model_name", &self.model_name)
            .field("max_num_seqs", &self.max_num_seqs)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl EngineHandle {
    /// Reports the immutable admission mode the handle was spawned with.
    #[inline]
    pub fn mode(&self) -> EngineMode {
        self.mode
    }

    /// Subscribes to per-request completion telemetry; the server level fans it out to
    /// `/metrics` and to any admin watcher.
    pub fn subscribe_stats(&self) -> flume::Receiver<RequestStats> {
        self.core.stats_tx.subscribe()
    }

    /// Hands the server level a shared handle to the process-wide engine metrics.
    pub fn metrics(&self) -> Arc<EngineMetrics> {
        Arc::clone(&self.core.metrics)
    }

    /// Spawns a zero-GPU mock worker whose immutable admission mode is `admission_mode`.
    /// Intended strictly for CPU-only HTTP/admission tests in downstream crates.
    #[doc(hidden)]
    pub fn spawn_mock_for_admission_test(
        admission_mode: EngineMode,
        max_num_seqs: usize,
    ) -> Result<Self> {
        let mut handle = Self::spawn(EngineMode::Mock, &std::path::PathBuf::new(), max_num_seqs, None)?;
        handle.mode = admission_mode;
        Ok(handle)
    }
    /// Spawns the worker for `mode` over the model linked at `model_dir` and starts serving.
    ///
    /// # Errors
    ///
    /// Returns the model load, CUDA initialisation, or warmup error; the process must not serve
    /// after a failed spawn.
    pub fn spawn(
        mode: EngineMode,
        model_dir: &std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
    ) -> Result<Self> {
        Self::spawn_with_progress(mode, model_dir, max_num_seqs, tokenizer, |_| {})
    }

    /// Spawns the worker, reporting each load phase to `on_phase` so the CLI can stream progress.
    ///
    /// This owns the whole engine core: admission, prefill/decode interleaving, KV pooling and
    /// retirement are one scheduler state machine (`specs/SchedulerLane.tla`), and every stage
    /// shares the same `~20` borrowed residency structures. Splitting it would only trade one long
    /// body for a long parameter list, so the length is kept and reasoned about here.
    ///
    /// # Errors
    ///
    /// Returns the weight-load, CUDA-graph warmup, or worker-thread spawn error.
    ///
    /// # Panics
    ///
    /// Panics only on a `const` shape invariant violation (e.g. a batch bound wider than the SM103
    /// kernel ABI), which is a build-time contract rather than a runtame input.
    #[expect(
        clippy::too_many_lines,
        reason = "the engine core loop is one scheduler state machine driven by SchedulerLane.tla"
    )]
    pub fn spawn_with_progress<F: FnMut(&str)>(
        mode: EngineMode,
        model_dir: &std::path::PathBuf,
        max_num_seqs: usize,
        tokenizer: Option<DeepSeekTokenizer>,
        mut on_phase: F,
    ) -> Result<Self> {
        let (submit_tx, submit_rx) = flume::unbounded::<PendingJob>();
        let stats_tx = StatsBus::default();
        let stats_tx_thread = stats_tx.clone();
        let metrics = Arc::new(EngineMetrics::new());
        let metrics_thread = Arc::clone(&metrics);
        let max_batch = max_num_seqs.max(1);
        if matches!(mode, EngineMode::Gb300Full | EngineMode::Gb300Probe) {
            ensure!(
                max_batch <= MAX_RUNNER_TOKENS,
                "real-engine max_num_seqs ({max_batch}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
            );
        }

        // Initialize GPU model synchronously before serving requests so startup errors fail fast.
        let mut runner = match mode {
            EngineMode::Gb300Full => {
                on_phase("Opening 48 safetensors shards (475 GiB zero-copy mmap)");
                let store = Arc::new(SafetensorsStore::open(
                    model_dir,
                    ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER.saturating_sub(8),
                )?);
                let engram_hasher = if let Some(ref tok) = tokenizer {
                    on_phase("Building Engram 99K compressed-vocab hasher (Grace CPU, 0 HBM)");
                    Some(Arc::new(EngramHasher::from_tokenizer(tok.inner())))
                } else {
                    None
                };
                let mut r = Gb300ModelRunner::load_full_with_engram(
                    &store,
                    engram_hasher,
                    max_batch,
                    &mut on_phase,
                )?;
                on_phase("Warming SM103 B=1..16 real-KV + Engram CUDA Graphs");
                r.warmup_real_b1()?;
                Some(r)
            }
            EngineMode::Gb300Probe => {
                on_phase("Loading Layer-0 SM103 probe weights (<2 GiB HBM)");
                let store = SafetensorsStore::open(model_dir, 12)?;
                Some(Gb300ModelRunner::load_single_layer_probe(&store, max_batch)?)
            }
            EngineMode::Mock => {
                on_phase("Initializing mock streaming backend");
                None
            }
        };

        if let Some(ref mut r) = runner {
            r.set_metrics(Arc::clone(&metrics_thread));
        }

        // Background 5-second stall & low-HBM watchdog (zero CUDA calls; exits via Weak drop).
        if matches!(mode, EngineMode::Gb300Full | EngineMode::Gb300Probe) {
            let weak_metrics = Arc::downgrade(&metrics);
            let _ = thread::Builder::new()
                .name("ds-watchdog".to_string())
                .spawn(move || {
                    let mut last_alert_seq = 0u64;
                    let mut low_hbm_warned = false;
                    while let Some(m) = weak_metrics.upgrade() {
                        let snap = m.flight_snapshot();
                        let hbm_mib = snap.node1_hbm_free_bytes.map(|b| wide_f64(b) / (1024.0 * 1024.0));
                        let ram_gib = snap.node0_ram_free_bytes.map(|b| wide_f64(b) / (1024.0 * 1024.0 * 1024.0));
                        if let Some(mib) = hbm_mib {
                            if mib < 128.0 && !low_hbm_warned {
                                low_hbm_warned = true;
                                tracing::warn!(
                                    node1_hbm_free_mib = format_args!("{mib:.1}"),
                                    running = snap.running,
                                    phase = snap.phase.as_str(),
                                    "Low GB300 HBM3e free memory detected (<128 MiB)"
                                );
                            } else if mib >= 256.0 {
                                low_hbm_warned = false;
                            }
                        }
                        if snap.inflight_ms > 60_000 && snap.step_seq != last_alert_seq {
                            last_alert_seq = snap.step_seq;
                            m.watchdog_stalls_total
                                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            tracing::error!(
                                phase = snap.phase.as_str(),
                                layer = ?snap.layer,
                                subop = snap.subop.as_str(),
                                batch = snap.batch,
                                step_seq = snap.step_seq,
                                inflight_ms = snap.inflight_ms,
                                running = snap.running,
                                waiting = snap.waiting,
                                node1_hbm_free_mib = ?hbm_mib,
                                node0_ram_free_gib = ?ram_gib,
                                "WATCHDOG: ds-engine-core step stalled >60s"
                            );
                            if let Ok(mut f) = std::fs::OpenOptions::new()
                                .create(true)
                                .append(true)
                                .open("/tmp/ds-watchdog-stall.jsonl")
                            {
                                use std::io::Write as _;
                                let _ = writeln!(
                                    f,
                                    "{{\"phase\":\"{}\",\"layer\":{},\"subop\":\"{}\",\"batch\":{},\"step_seq\":{},\"inflight_ms\":{},\"running\":{},\"waiting\":{},\"node1_hbm_free_bytes\":{}}}",
                                    snap.phase.as_str(),
                                    snap.layer.map_or_else(|| "null".into(), |l| l.to_string()),
                                    snap.subop.as_str(),
                                    snap.batch,
                                    snap.step_seq,
                                    snap.inflight_ms,
                                    snap.running,
                                    snap.waiting,
                                    snap.node1_hbm_free_bytes.map_or_else(|| "null".into(), |b| b.to_string()),
                                );
                            }
                        }
                        drop(m);
                        thread::sleep(Duration::from_secs(5));
                    }
                });
        }

        let engram_hasher_for_thread = runner.as_ref().and_then(|r| r.engram_hasher.clone());
        let tok_for_thread = tokenizer.map(Arc::new);

        let think_close_id = tok_for_thread
            .as_ref()
            .and_then(|t| t.encode("</think>").ok())
            .and_then(|ids| ids.last().copied());
        let grammar_compiler = crate::structured::StructuredFactory::from_tokenizer_file(
            &model_dir.join("tokenizer.json"),
            think_close_id,
        )
        .ok()
        .map(|sf| Arc::new(crate::structured::AsyncGrammarCompiler::new(sf, 2)));
        let grammar_compiler_for_thread = grammar_compiler.clone();
        let mode_label = format!("{mode:?}");
        let mut boot_diag = if let Some(ref r) = runner {
            r.boot_diagnostics(&mode_label)
        } else {
            crate::metrics::BootDiagnostics {
                engine_mode: mode_label,
                ..Default::default()
            }
        };
        boot_diag.grammar_compiler_enabled = grammar_compiler.is_some();
        metrics.set_boot_diagnostics(boot_diag);

        let join = thread::Builder::new()
            .name("ds-engine-core".to_string())
            .spawn(move || {
                let kv_blocks = max_batch.max(1)
                    * (GB300_ACTUAL_MAX_CONTEXT_TOKENS / KV_BLOCK_TOKENS);
                let mut kv = PagedKvAllocator::new(kv_blocks);
                let mut waiting: VecDeque<PendingJob> = VecDeque::new();
                let mut active: Vec<ActiveSeq> = Vec::with_capacity(max_batch);
                let mut free_slots: VecDeque<usize> = (0..max_batch).collect();
                let mut reserved_decode_blocks: usize = 0;
                let mut step_arena = BumpArena::new(4 * 1024 * 1024);
                let mut slot_dspark_win = [DsparkSlotWindowState::new(); MAX_RUNNER_TOKENS];
                let mut slot_dspark_steps = [0usize; MAX_RUNNER_TOKENS];
                let mut slot_dspark_accepted = [0usize; MAX_RUNNER_TOKENS];
                let mut slot_dspark_us = [[0u64; 3]; MAX_RUNNER_TOKENS];
                let mut lane_state = lane::State::new();
                let mut deferred_sends: Vec<DeferredTokenSend> = Vec::with_capacity(max_batch);
                let _keep_gc = grammar_compiler_for_thread;
                let pad_cid = engram_hasher_for_thread
                    .as_ref()
                    .map_or(2, |h| h.pad_compressed_id());

                info!(?mode, max_batch, "ds-engine continuous-batching scheduler started");

                loop {
                    let snaps = runner.as_ref().map_or(0, super::model::Gb300ModelRunner::prefix_cache_len);
                    metrics_thread.update_scheduler_gauges(
                        active.len(),
                        waiting.len(),
                        kv.num_blocks().saturating_sub(kv.free_blocks()),
                        kv.num_blocks(),
                        snaps,
                    );
                    // Drain newly submitted requests without blocking if active work exists.
                    // When idle with deferred post-boot CUDA Graphs still queued, warm ONE graph
                    // per tick (immediately preempted if a request arrives in `submit_rx`!).
                    if active.is_empty() && waiting.is_empty() {
                        if !deferred_sends.is_empty() {
                            flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                        }
                        if let Ok(job) = submit_rx.try_recv() {
                            waiting.push_back(job);
                        } else if let Some(ref mut r) = runner {
                            if r.has_pending_idle_warmup() {
                                if let Err(e) = r.warmup_next_idle_task() {
                                    tracing::warn!(error = %e, "Post-boot idle warmup task failed");
                                }
                                continue;
                            }
                            match submit_rx.recv() {
                                Ok(job) => waiting.push_back(job),
                                Err(_) => break,
                            }
                        } else {
                            match submit_rx.recv() {
                                Ok(job) => waiting.push_back(job),
                                Err(_) => break, // channel closed -> clean shutdown
                            }
                        }
                    }
                    while let Ok(job) = submit_rx.try_recv() {
                        waiting.push_back(job);
                    }

                    // Drop disconnected queued requests even while active batch is full
                    prune_cancelled_waiting(&mut waiting);

                    // Admit waiting sequences up to max_batch with prefix-cache matching
                    // and pool-exhaustion safety (reject impossible requests, defer transient OOM).
                    let trace_admit_t0 = if crate::trace_dump::is_trace_active() && !waiting.is_empty() {
                        Some((Instant::now(), waiting.len()))
                    } else {
                        None
                    };
                    admit_waiting_sequences(
                        &mut waiting,
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                        max_batch,
                        mode,
                        pad_cid,
                    );
                    if let Some((t0, prev_wait)) = trace_admit_t0 {
                        crate::trace_dump::record_engine_step(&crate::trace_dump::StepTraceEvent {
                            dur_us: total_u64(t0.elapsed().as_micros()),
                            kind: "admit",
                            active: active.len(),
                            waiting: waiting.len(),
                            decode_ready: 0,
                            prefill_ready: prev_wait,
                            batch: prev_wait.saturating_sub(waiting.len()),
                            pos_max: active.iter().map(|s| s.req.prompt_tokens.len()).max().unwrap_or(0),
                            prompt_tokens: active.last().map_or(0, |s| s.req.prompt_tokens.len()),
                            cached_tokens: 0,
                            temps: Vec::new(),
                            dspark_synced: 0,
                            dspark_emitted: 0,
                            dspark_accepted: 0,
                            dspark_skip_reason: None,
                            draft_us: 0,
                            verify_us: 0,
                            node1_hbm_free_mib: None,
                        });
                    }

                    // Cancel any active sequences whose client disconnected (covers both prefill and decode)
                    prune_cancelled_active(
                        &mut active,
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                    );
                    if let Some(ref mut r) = runner {
                        for &slot in &free_slots {
                            r.release_idle_slot_kv_if_held(slot);
                        }
                    }

                    let snaps = runner.as_ref().map_or(0, super::model::Gb300ModelRunner::prefix_cache_len);
                    metrics_thread.update_scheduler_gauges(
                        active.len(),
                        waiting.len(),
                        kv.num_blocks().saturating_sub(kv.free_blocks()),
                        kv.num_blocks(),
                        snaps,
                    );

                    if active.is_empty() {
                        if let Some(ref mut r) = runner {
                            let _ = r.poll_pending_prefix_save();
                        }
                        continue;
                    }

                    // Full GB300 fast path: Grace-UVA prefix snapshot reuse + power-of-2 causal
                    // chunked prefill (<=16 tokens/step) + lossless greedy DSpark-5 speculative
                    // decode at B=1 + interleaved batched decode for continuous batching!
                    if mode == EngineMode::Gb300Full
                        && let Some(ref mut r) = runner {
                            // 1. Try restoring any newly admitted sequence (prefill_idx == 0) from Grace-UVA prefix cache
                            for seq in &mut active {
                                if seq.prefill_idx == 0 && seq.pos == 0 {
                                    slot_dspark_win[seq.seq_slot].reset();
                                    slot_dspark_steps[seq.seq_slot] = 0;
                                    slot_dspark_accepted[seq.seq_slot] = 0;
                                    slot_dspark_us[seq.seq_slot] = [0; 3];
                                    let trace_pr_t0 = if crate::trace_dump::is_trace_active() {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    if let Ok(Some((restored_len, hist, dspark_seeded_len))) =
                                        r.restore_prefix_snapshot(
                                            seq.seq_slot,
                                            seq.prefix(),
                                            0,
                                        )
                                    {
                                        seq.prefill_idx = restored_len;
                                        seq.pos = restored_len;
                                        seq.engram_hist = hist;
                                        seq.cached_tokens = restored_len;
                                        slot_dspark_win[seq.seq_slot]
                                            .on_prefix_restore(dspark_seeded_len);
                                        let dspark_restored = slot_dspark_win[seq.seq_slot]
                                            .is_decode_ready(restored_len);
                                        if let Some(t0) = trace_pr_t0 {
                                            crate::trace_dump::record_engine_step(&
                                                crate::trace_dump::StepTraceEvent {
                                                    dur_us: total_u64(t0.elapsed().as_micros()),
                                                    kind: "prefix_restore",
                                                    active: 0,
                                                    waiting: 0,
                                                    decode_ready: 0,
                                                    prefill_ready: 1,
                                                    batch: restored_len,
                                                    pos_max: restored_len,
                                                    prompt_tokens: seq.req.prompt_tokens.len(),
                                                    cached_tokens: restored_len,
                                                    temps: Vec::new(),
                                                    dspark_synced: usize::from(dspark_restored),
                                                    dspark_emitted: 0,
                                                    dspark_accepted: 0,
                                                    dspark_skip_reason: None,
                                                    draft_us: 0,
                                                    verify_us: 0,
                                                    node1_hbm_free_mib: None,
                                                },
                                            );
                                        }
                                    }
                                }
                            }

                            // One explicit lane transition (`crate::lane`) replaces the scattered
                            // `has_prefill` / `has_decode` / `prefill_turn` decision.
                            let has_prefill = active.iter().any(|s| {
                                seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                    == SeqPhase::Prefilling
                            });
                            let has_decode = active.iter().any(|s| {
                                seq_phase(s.prefill_idx, s.req.prompt_tokens.len()) == SeqPhase::Decoding
                            });
                            // Coalesce same-salt peers onto active in-flight producers so
                            // concurrent requests sharing a prefix never duplicate prefill
                            // (`specs/PrefixCoalesceEvict.tla`), and identify whether the next
                            // eligible prefill candidate is a short warm-hit tail (< 1,024 tokens).
                            let prefill_candidate = if has_prefill {
                                let peers: Vec<crate::prefix_policy::PrefillPeer<'_>> = active
                                    .iter()
                                    .map(|s| crate::prefix_policy::PrefillPeer {
                                        prefill_idx: s.prefill_idx,
                                        images: &s.images,
                                        prompt_tokens: &s.req.prompt_tokens,
                                        cache_salt: s.req.cache_salt.as_deref(),
                                    })
                                    .collect();
                                crate::prefix_policy::select_prefill_candidate(&peers)
                            } else {
                                None
                            };
                            let has_short_prefill = prefill_candidate.is_some_and(|idx| {
                                active[idx]
                                    .req
                                    .prompt_tokens
                                    .len()
                                    .saturating_sub(active[idx].prefill_idx)
                                    < lane::SHORT_PREFILL_TOKENS
                            });
                            lane_state = lane::step(
                                lane_state,
                                lane::Event {
                                    has_prefill,
                                    has_decode,
                                    has_short_prefill,
                                },
                            );

                            if lane_state.chosen == Lane::Prefill {
                                let lane_t0 = Instant::now();
                                // `Lane::Prefill` can only be chosen off a Prefilling sequence,
                                // and strict total order guarantees at least one non-waiting peer.
                                let p_idx = prefill_candidate.unwrap_or(0);
                                let target = compute_shared_prefix_target(p_idx, &active, &waiting);
                                if active[p_idx].encoded_images.is_empty()
                                    && !active[p_idx].req.images.is_empty()
                                {
                                    match r.encode_images(&active[p_idx].req.images) {
                                        Ok(enc) => active[p_idx].encoded_images = enc,
                                        Err(e) => {
                                            let msg = format!("{e:#}");
                                            let seq = active.remove(p_idx);
                                            error!(request_id = %seq.req.request_id, error = %msg, "image encoding failed");
                                            release_prefill_resources(&seq, &mut kv, &mut free_slots, &mut reserved_decode_blocks);
                                            let _ = seq.tx.send(StreamEvent::Error(msg));
                                            continue;
                                        }
                                    }
                                }
                                if !deferred_sends.is_empty() {
                                    flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                                }
                                active[p_idx].poll_constraint_nonblocking();
                                let plen = active[p_idx].req.prompt_tokens.len();
                                let cur = active[p_idx].prefill_idx;
                                let max_prefill_chunk = r.max_prefill_chunk();
                                let max_prefill_group = r.max_prefill_group();
                                let mut stop_at = target.unwrap_or(plen);
                                // When using the small-chunk (k<=16) path, stop on 128-token
                                // boundaries so `capture_prefill_window_block` snapshots cleanly.
                                // Large-chunk prefill (k>=64) captures all crossed 128-token
                                // WindowBlocks internally from its rolling per-layer ring.
                                if max_prefill_chunk <= 16 || stop_at.saturating_sub(cur) < 64 {
                                    let next_128 = ((cur / 128) + 1) * 128;
                                    if next_128 < plen && next_128 < stop_at {
                                        stop_at = next_128;
                                    }
                                }
                                let group_plan = crate::model::plan_prefill_group(
                                    cur,
                                    stop_at,
                                    plen,
                                    max_prefill_chunk,
                                    max_prefill_group,
                                    target,
                                    r.num_layers(),
                                    has_decode,
                                );
                                let k: usize = if group_plan.len() >= 2 {
                                    group_plan.iter().map(|c| c.len).sum()
                                } else {
                                    choose_prefill_chunk(stop_at - cur, max_prefill_chunk)
                                };
                                let is_final = cur + k >= plen;
                                let prefill_mask: Option<&[u32]> = if is_final {
                                    active[p_idx].resolve_constraint();
                                    active[p_idx].compute_step_logit_mask()
                                } else {
                                    None
                                };
                                r.set_batch_logit_masks(&[prefill_mask]);
                                let seq = &active[p_idx];
                                let next_tokens = if is_final {
                                    None
                                } else {
                                    let rem_after = stop_at.saturating_sub(cur + k);
                                    if rem_after >= 64 && max_prefill_chunk >= 64 {
                                        let next_k = choose_prefill_chunk(rem_after, max_prefill_chunk);
                                        Some(&seq.req.prompt_tokens[cur + k..cur + k + next_k])
                                    } else {
                                        None
                                    }
                                };
                                let temp = if is_final { seq.req.temperature } else { 0.0 };
                                let top_p = if is_final { seq.req.top_p } else { 1.0 };
                                let slot = count_i32(seq.seq_slot);
                                let hist = seq.engram_hist;
                                let trace_on = crate::trace_dump::is_trace_active();
                                let trace_t0 = if trace_on { Some(Instant::now()) } else { None };
                                let trace_cached = seq.cached_tokens;
                                let mut seq_rng = active[p_idx].rng_state;
                                let enc_imgs = if seq.encoded_images.is_empty() {
                                    None
                                } else {
                                    Some(seq.encoded_images.as_slice())
                                };
                                let is_group_dispatch = group_plan.len() >= 2;
                                let res = if is_group_dispatch {
                                    let chunk_lens: Vec<usize> =
                                        group_plan.iter().map(|c| c.len).collect();
                                    r.forward_real_prefill_group(
                                        slot,
                                        cur,
                                        &seq.req.prompt_tokens[cur..cur + k],
                                        &chunk_lens,
                                        next_tokens,
                                        hist,
                                        temp,
                                        top_p,
                                        is_final,
                                        plen,
                                        target,
                                        enc_imgs,
                                        &mut seq_rng,
                                    )
                                } else {
                                    r.forward_real_prefill_chunk(
                                        slot,
                                        cur,
                                        &seq.req.prompt_tokens[cur..cur + k],
                                        next_tokens,
                                        hist,
                                        temp,
                                        top_p,
                                        is_final,
                                        plen,
                                        target,
                                        enc_imgs,
                                        &mut seq_rng,
                                    )
                                };
                                active[p_idx].rng_state = seq_rng;
                                if let Some(t0) = trace_t0 {
                                    let prefill_cnt = active
                                        .iter()
                                        .filter(|s| {
                                            seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                                == SeqPhase::Prefilling
                                        })
                                        .count();
                                    let decode_cnt = active.len().saturating_sub(prefill_cnt);
                                    crate::trace_dump::record_engine_step(&
                                        crate::trace_dump::StepTraceEvent {
                                            dur_us: total_u64(t0.elapsed().as_micros()),
                                            kind: if is_group_dispatch {
                                                "prefill_group"
                                            } else if k > 16 {
                                                "prefill_large"
                                            } else {
                                                "prefill_small"
                                            },
                                            active: active.len(),
                                            waiting: waiting.len(),
                                            decode_ready: decode_cnt,
                                            prefill_ready: prefill_cnt,
                                            batch: k,
                                            pos_max: cur + k,
                                            prompt_tokens: plen,
                                            cached_tokens: trace_cached,
                                            temps: vec![temp],
                                            dspark_synced: 0,
                                            dspark_emitted: 0,
                                            dspark_accepted: 0,
                                            dspark_skip_reason: None,
                                            draft_us: 0,
                                            verify_us: 0,
                                            node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                        },
                                    );
                                }
                                match res {
                                    Ok((pred_tok_opt, new_hist)) => {
                                        let slot_u = active[p_idx].seq_slot;
                                        let new_pos = cur + k;
                                        active[p_idx].prefill_idx = new_pos;
                                        active[p_idx].pos = new_pos;
                                        active[p_idx].engram_hist = new_hist;
                                        // Update exact contiguous trailing DSpark KV window coverage
                                        // from the chunks actually executed by the runner.
                                        let has_ps = r.has_prefill_scratch();
                                        let strip_m = r.prefill_strip_m();
                                        let n_layers = r.num_layers();
                                        let has_dsp = r.has_dspark();
                                        let has_img = !active[p_idx].encoded_images.is_empty();
                                        if is_group_dispatch {
                                            let mut c_pos = cur;
                                            let g_len = group_plan.len();
                                            for (gi, cg) in group_plan.iter().enumerate() {
                                                let is_final_g = is_final && gi + 1 == g_len;
                                                let is_large = has_ps && (cg.len >= 64 || has_img);
                                                let seeded = prefill_chunk_dspark_seeded_tail(
                                                    c_pos,
                                                    cg.len,
                                                    plen,
                                                    is_final_g,
                                                    target,
                                                    n_layers,
                                                    has_dsp,
                                                    is_large,
                                                    strip_m,
                                                    false,
                                                );
                                                slot_dspark_win[slot_u]
                                                    .on_prefill_chunk(cg.len, seeded);
                                                c_pos += cg.len;
                                            }
                                        } else {
                                            let is_large = has_ps && (k >= 64 || has_img);
                                            let seeded = prefill_chunk_dspark_seeded_tail(
                                                cur,
                                                k,
                                                plen,
                                                is_final,
                                                target,
                                                n_layers,
                                                has_dsp,
                                                is_large,
                                                strip_m,
                                                false,
                                            );
                                            slot_dspark_win[slot_u].on_prefill_chunk(k, seeded);
                                        }
                                        if k <= 16 && new_pos.is_multiple_of(128) && new_pos < plen {
                                            let capture_mtp = slot_dspark_win[slot_u]
                                                .can_capture_window_block(new_pos);
                                            let _ = r.capture_prefill_window_block(
                                                slot_u,
                                                new_pos,
                                                capture_mtp,
                                            );
                                        }
                                        if target == Some(new_pos) && new_pos >= 64 {
                                            let snap_len = new_pos;
                                            let save_mtp = slot_dspark_win[slot_u]
                                                .can_save_tail_snapshot(snap_len);
                                            let trace_ps_t0 = if crate::trace_dump::is_trace_active() {
                                                Some(Instant::now())
                                            } else {
                                                None
                                            };
                                            let snap_kind = if snap_len < plen.saturating_sub(1)
                                                || (active[p_idx].req.has_tools
                                                    && active[p_idx].cached_tokens == 0)
                                            {
                                                crate::prefix_policy::PrefixSnapshotKind::UserBranch
                                            } else {
                                                crate::prefix_policy::PrefixSnapshotKind::TurnTail
                                            };
                                            let _ = r.save_prefix_snapshot(
                                                slot_u,
                                                active[p_idx].prefix().through(snap_len),
                                                new_hist,
                                                save_mtp,
                                                snap_kind,
                                            );
                                            if let Some(t0) = trace_ps_t0 {
                                                crate::trace_dump::record_engine_step(&
                                                    crate::trace_dump::StepTraceEvent {
                                                        dur_us: total_u64(t0.elapsed().as_micros()),
                                                        kind: "prefix_save",
                                                        active: active.len(),
                                                        waiting: waiting.len(),
                                                        decode_ready: 0,
                                                        prefill_ready: 1,
                                                        batch: snap_len,
                                                        pos_max: snap_len,
                                                        prompt_tokens: plen,
                                                        cached_tokens: active[p_idx].cached_tokens,
                                                        temps: Vec::new(),
                                                        dspark_synced: usize::from(save_mtp),
                                                        dspark_emitted: 0,
                                                        dspark_accepted: 0,
                                                        dspark_skip_reason: None,
                                                        draft_us: 0,
                                                        verify_us: 0,
                                                        node1_hbm_free_mib: None,
                                                    },
                                                );
                                            }
                                            for j in 0..active.len() {
                                                if j == p_idx {
                                                    continue;
                                                }
                                                let can_upgrade = active[j].prefill_idx < snap_len
                                                    && active[j].req.prompt_tokens.len() > snap_len
                                                    && active[j].prefix().through(snap_len)
                                                        == active[p_idx].prefix().through(snap_len);
                                                if can_upgrade {
                                                    let o_slot = active[j].seq_slot;
                                                    if let Ok(Some((rlen, rhist, dspark_seeded_len))) =
                                                        r.restore_prefix_snapshot(
                                                            o_slot,
                                                            active[j].prefix(),
                                                            active[j].prefill_idx,
                                                        )
                                                    {
                                                        active[j].prefill_idx = rlen;
                                                        active[j].pos = rlen;
                                                        active[j].engram_hist = rhist;
                                                        active[j].cached_tokens = rlen;
                                                        slot_dspark_win[o_slot]
                                                            .on_prefix_restore(dspark_seeded_len);
                                                    }
                                                }
                                            }
                                        }
                                        if is_final {
                                            let pred_tok = pred_tok_opt.expect(
                                                "final prefill chunk must return predicted token",
                                            );
                                            if let Some(ref mut c) = active[p_idx].constraint {
                                                let _ = c.on_token(pred_tok);
                                            }
                                            emit_gb300_tokens_and_retire(
                                                &mut active,
                                                p_idx,
                                                &[pred_tok],
                                                &mut kv,
                                                &mut free_slots,
                                                &mut reserved_decode_blocks,
                                                &slot_dspark_steps,
                                                &slot_dspark_accepted,
                                                &slot_dspark_us,
                                                &stats_tx_thread,
                                                &metrics_thread,
                                            );
                                            // Finalize any completed async prefix snapshot D2H
                                            // off the prefill -> token-1 critical path.
                                            let _ = r.poll_pending_prefix_save();
                                        }
                                    }
                                    Err(e) => {
                                        let msg = format!("{e:#}");
                                        error!(error = %msg, "GPU chunked prefill failed");
                                        for seq in active.drain(..) {
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.push_back(seq.seq_slot);
                                            let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                        }
                                    }
                                }
                                lane_state = lane::record_elapsed_with_tokens(
                                    lane_state,
                                    total_u64(lane_t0.elapsed().as_micros()),
                                    k,
                                );
                                continue;
                            }

                            if lane_state.chosen == Lane::Decode {
                                let lane_t0 = Instant::now();
                                let decode_indices: Vec<usize> = active
                                    .iter()
                                    .enumerate()
                                    .filter(|(_, s)| {
                                        seq_phase(s.prefill_idx, s.req.prompt_tokens.len())
                                            == SeqPhase::Decoding
                                    })
                                    .map(|(i, _)| i)
                                    .collect();

                                // Exact distribution-preserving DSpark-5 / PLD fast path with per-stream
                                // `llguidance` coexistence: unconstrained peers keep running DSpark / PLD
                                // at full speed while constrained streams run exact `llguidance` masks in
                                // the same decode turn (zero starvation).
                                // Resolve any off-thread compiled structured-output constraint first.
                                for &d_idx in &decode_indices {
                                    active[d_idx].resolve_constraint();
                                }
                                let pld_by_decode_pos: Vec<Option<crate::suffix_draft::SuffixMatch>> =
                                    decode_indices
                                        .iter()
                                        .map(|&idx| {
                                            let s = &active[idx];
                                            if !s.has_logit_constraint()
                                                && s.req.temperature <= 1e-4
                                            {
                                                s.suffix_drafter
                                                    .as_ref()
                                                    .and_then(|sd| sd.lookup(5))
                                            } else {
                                                None
                                            }
                                        })
                                        .collect();
                                let decode_candidates: Vec<DecodeCandidate> = decode_indices
                                    .iter()
                                    .enumerate()
                                    .map(|(di, &idx)| {
                                        let s = &active[idx];
                                        let max_emit =
                                            s.req.max_output_tokens.saturating_sub(s.generated);
                                        let constraint_mode = if s.has_logit_constraint() {
                                            DecodeConstraintMode::Constrained
                                        } else {
                                            DecodeConstraintMode::Unconstrained
                                        };
                                        let dspark_sync =
                                            if slot_dspark_win[s.seq_slot].is_decode_ready(s.pos) {
                                                DsparkAvailability::Ready
                                            } else {
                                                DsparkAvailability::Unavailable
                                            };
                                        let pld_state = if s.req.temperature > 1e-4 {
                                            PldDecodeState::NonGreedy
                                        } else if pld_by_decode_pos[di].is_some() {
                                            PldDecodeState::GreedyMatch
                                        } else {
                                            PldDecodeState::GreedyNoMatch
                                        };
                                        DecodeCandidate {
                                            active_idx: idx,
                                            seq_slot: s.seq_slot,
                                            constraint_mode,
                                            bounds_ok: max_emit >= 2
                                                && s.pos > 0
                                                && s.pos + 6 < GB300_ACTUAL_MAX_CONTEXT_TOKENS,
                                            dspark_sync,
                                            pld_state,
                                        }
                                    })
                                    .collect();
                                let dspark_avail = if r.has_dspark() {
                                    DsparkAvailability::Ready
                                } else {
                                    DsparkAvailability::Unavailable
                                };
                                let decode_plan = plan_decode_batch(
                                    &decode_candidates,
                                    r.scratch_max_batch(),
                                    dspark_avail,
                                );

                                if decode_plan.speculative_mode
                                    == Some(UnconstrainedSpecMode::SingleStream)
                                {
                                    if !deferred_sends.is_empty() {
                                        flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                                    }
                                    let d_idx = decode_plan.speculative_indices[0];
                                    let pld_match = decode_indices
                                        .iter()
                                        .position(|&i| i == d_idx)
                                        .and_then(|di| pld_by_decode_pos[di]);
                                    let seq = &active[d_idx];
                                    let max_emit =
                                        seq.req.max_output_tokens.saturating_sub(seq.generated);
                                    let slot_synced = r.has_dspark()
                                        && slot_dspark_win[seq.seq_slot].is_decode_ready(seq.pos);
                                    let slot_u = seq.seq_slot;
                                    let trace_t0 = if crate::trace_dump::is_trace_active() {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    let trace_pos = seq.pos;
                                    let trace_plen = seq.req.prompt_tokens.len();
                                    let trace_cached = seq.cached_tokens;
                                    let trace_temp = seq.req.temperature;
                                    let mut b1_item = DsparkBatchItem {
                                        seq_slot: count_i32(slot_u),
                                        pos: seq.pos,
                                        tok_cur: seq.last_token,
                                        init_hist: seq.engram_hist,
                                        max_emit,
                                        ignore_eos: seq.req.ignore_eos,
                                        temperature: seq.req.temperature,
                                        top_p: seq.req.top_p,
                                        rng_state: seq.rng_state,
                                        pld_match,
                                    };
                                    let slot_avail = if slot_synced {
                                        DsparkAvailability::Ready
                                    } else {
                                        DsparkAvailability::Unavailable
                                    };
                                    let res = r.forward_real_dspark_decode_b1(
                                        &mut b1_item,
                                        slot_avail,
                                    );
                                    active[d_idx].rng_state = b1_item.rng_state;
                                    let used_pld = r.last_step_used_pld();
                                    match res {
                                        Ok((emitted, new_hist, n_acc, step_us)) => {
                                            // B=1 verify (Plain k=0, PLD, or DSpark) uses vlen
                                            // in {1, 2, 3, 4, 6} <= 16, so Layer 39 overlaps
                                            // dspark_seed_kv on aux_stream and keeps sync!
                                            let new_pos = trace_pos + emitted.len();
                                            let dspark_loaded = if r.has_dspark() {
                                                DsparkAvailability::Ready
                                            } else {
                                                DsparkAvailability::Unavailable
                                            };
                                            slot_dspark_win[slot_u].on_decode_step(
                                                6,
                                                emitted.len(),
                                                dspark_loaded,
                                            );
                                            let post_synced = slot_dspark_win[slot_u]
                                                .is_decode_ready(new_pos);
                                            if let Some(t0) = trace_t0 {
                                                crate::trace_dump::record_engine_step(&
                                                    crate::trace_dump::StepTraceEvent {
                                                        dur_us: total_u64(t0.elapsed().as_micros()),
                                                        kind: if used_pld {
                                                            "decode_pld_b1"
                                                        } else {
                                                            "decode_dspark_b1"
                                                        },
                                                        active: active.len(),
                                                        waiting: waiting.len(),
                                                        decode_ready: 1,
                                                        prefill_ready: active.len().saturating_sub(1),
                                                        batch: 1,
                                                        pos_max: trace_pos,
                                                        prompt_tokens: trace_plen,
                                                        cached_tokens: trace_cached,
                                                        temps: vec![trace_temp],
                                                        dspark_synced: usize::from(post_synced),
                                                        dspark_emitted: emitted.len(),
                                                        dspark_accepted: n_acc,
                                                        dspark_skip_reason: None,
                                                        draft_us: step_us[0],
                                                        verify_us: step_us[1],
                                                        node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                            .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                                    },
                                                );
                                            }
                                            active[d_idx].pos += emitted.len();
                                            active[d_idx].engram_hist = new_hist;
                                            slot_dspark_steps[slot_u] += 1;
                                            slot_dspark_accepted[slot_u] += n_acc;
                                            slot_dspark_us[slot_u][0] += step_us[0];
                                            slot_dspark_us[slot_u][1] += step_us[1];
                                            slot_dspark_us[slot_u][2] += step_us[2];
                                            emit_gb300_tokens_and_retire(
                                                &mut active,
                                                d_idx,
                                                &emitted,
                                                &mut kv,
                                                &mut free_slots,
                                                &mut reserved_decode_blocks,
                                                &slot_dspark_steps,
                                                &slot_dspark_accepted,
                                                &slot_dspark_us,
                                                &stats_tx_thread,
                                                &metrics_thread,
                                            );
                                        }
                                        Err(e) => {
                                            let msg = format!("{e:#}");
                                            error!(error = %msg, "GPU DSpark-5 decode step failed");
                                            for seq in active.drain(..) {
                                                kv.release_blocks(&seq.kv_blocks);
                                                reserved_decode_blocks = reserved_decode_blocks
                                                    .saturating_sub(seq.reserved_decode_blocks);
                                                free_slots.push_back(seq.seq_slot);
                                                let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                            }
                                        }
                                    }
                                } else if decode_plan.speculative_mode
                                    == Some(UnconstrainedSpecMode::Batched)
                                {
                                    // Batched multi-stream speculative decode for `B in 2..=8` competing
                                    // zero-GPU-cost CPU PLD (greedy batches) against confidence-scheduled
                                    // dynamic varlen DSpark-5 (budget: B=2 -> 12, B=3 -> 15, B=4..=8 -> 16).
                                    if !deferred_sends.is_empty() {
                                        flush_deferred_sends(&mut deferred_sends, &metrics_thread);
                                    }
                                    let spec_indices = &decode_plan.speculative_indices;
                                    let nb = spec_indices.len();
                                    let all_dspark_synced = r.has_dspark()
                                        && spec_indices.iter().all(|&idx| {
                                            let s = &active[idx];
                                            slot_dspark_win[s.seq_slot].is_decode_ready(s.pos)
                                        });
                                    let all_greedy = spec_indices
                                        .iter()
                                        .all(|&idx| active[idx].req.temperature <= 1e-4);
                                    let mut batch_items: Vec<DsparkBatchItem> = spec_indices
                                        .iter()
                                        .map(|&idx| {
                                            let s = &active[idx];
                                            let pld_match = if all_greedy {
                                                decode_indices
                                                    .iter()
                                                    .position(|&di| di == idx)
                                                    .and_then(|di| pld_by_decode_pos[di])
                                            } else {
                                                None
                                            };
                                            DsparkBatchItem {
                                                seq_slot: count_i32(s.seq_slot),
                                                pos: s.pos,
                                                tok_cur: s.last_token,
                                                init_hist: s.engram_hist,
                                                max_emit: s
                                                    .req
                                                    .max_output_tokens
                                                    .saturating_sub(s.generated),
                                                ignore_eos: s.req.ignore_eos,
                                                temperature: s.req.temperature,
                                                top_p: s.req.top_p,
                                                rng_state: s.rng_state,
                                                pld_match,
                                            }
                                        })
                                        .collect();
                                    let trace_t0 = if crate::trace_dump::is_trace_active() {
                                        Some(Instant::now())
                                    } else {
                                        None
                                    };
                                    let trace_temps: Vec<f32> = if trace_t0.is_some() {
                                        batch_items.iter().map(|b| b.temperature).collect()
                                    } else {
                                        Vec::new()
                                    };
                                    let trace_pos_max =
                                        batch_items.iter().map(|b| b.pos).max().unwrap_or(0);
                                    let batch_avail = if all_dspark_synced {
                                        DsparkAvailability::Ready
                                    } else {
                                        DsparkAvailability::Unavailable
                                    };
                                    match r.forward_real_dspark_decode_batch(
                                        &mut batch_items,
                                        batch_avail,
                                    ) {
                                        Ok(batch_out) => {
                                            let used_pld = r.last_step_used_pld();
                                            let dspark_loaded = if r.has_dspark() {
                                                DsparkAvailability::Ready
                                            } else {
                                                DsparkAvailability::Unavailable
                                            };
                                            for (bi, &d_idx) in spec_indices.iter().enumerate() {
                                                active[d_idx].rng_state = batch_items[bi].rng_state;
                                                let su = active[d_idx].seq_slot;
                                                // Batch verify total tokens <= 16 (Plain k=0,
                                                // PLD, or DSpark), so Layer 39 overlaps
                                                // dspark_seed_kv on aux_stream and keeps sync!
                                                slot_dspark_win[su].on_decode_step(
                                                    16,
                                                    batch_out[bi].0.len(),
                                                    dspark_loaded,
                                                );
                                            }
                                            if let Some(t0) = trace_t0 {
                                                let tot_emit: usize =
                                                    batch_out.iter().map(|r| r.0.len()).sum();
                                                let tot_acc: usize =
                                                    batch_out.iter().map(|r| r.2).sum();
                                                let (d_us, v_us) = batch_out
                                                    .first()
                                                    .map_or((0, 0), |r| (r.3[0], r.3[1]));
                                                let synced_cnt = spec_indices
                                                    .iter()
                                                    .enumerate()
                                                    .filter(|&(bi, &i)| {
                                                        let s = &active[i];
                                                        slot_dspark_win[s.seq_slot]
                                                            .is_decode_ready(
                                                                s.pos + batch_out[bi].0.len(),
                                                            )
                                                    })
                                                    .count();
                                                crate::trace_dump::record_engine_step(&
                                                    crate::trace_dump::StepTraceEvent {
                                                        dur_us: total_u64(t0.elapsed().as_micros()),
                                                        kind: if used_pld {
                                                            match nb {
                                                                2 => "decode_pld_b2",
                                                                3 => "decode_pld_b3",
                                                                4 => "decode_pld_b4",
                                                                5 => "decode_pld_b5",
                                                                6 => "decode_pld_b6",
                                                                7 => "decode_pld_b7",
                                                                _ => "decode_pld_b8",
                                                            }
                                                        } else {
                                                            match nb {
                                                                2 => "decode_dspark_b2",
                                                                3 => "decode_dspark_b3",
                                                                4 => "decode_dspark_b4",
                                                                5 => "decode_dspark_b5",
                                                                6 => "decode_dspark_b6",
                                                                7 => "decode_dspark_b7",
                                                                _ => "decode_dspark_b8",
                                                            }
                                                        },
                                                        active: active.len(),
                                                        waiting: waiting.len(),
                                                        decode_ready: nb,
                                                        prefill_ready: active.len().saturating_sub(nb),
                                                        batch: nb,
                                                        pos_max: trace_pos_max,
                                                        prompt_tokens: 0,
                                                        cached_tokens: 0,
                                                        temps: trace_temps,
                                                        dspark_synced: synced_cnt,
                                                        dspark_emitted: tot_emit,
                                                        dspark_accepted: tot_acc,
                                                        dspark_skip_reason: None,
                                                        draft_us: d_us,
                                                        verify_us: v_us,
                                                        node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                            .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                                    },
                                                );
                                            }
                                            // Retire in descending index order so removals never shift lower indices!
                                            for bi in (0..nb).rev() {
                                                let d_idx = spec_indices[bi];
                                                let slot_u = active[d_idx].seq_slot;
                                                let (ref emitted, new_hist, n_acc, step_us) =
                                                    batch_out[bi];
                                                active[d_idx].pos += emitted.len();
                                                active[d_idx].engram_hist = new_hist;
                                                slot_dspark_steps[slot_u] += 1;
                                                slot_dspark_accepted[slot_u] += n_acc;
                                                slot_dspark_us[slot_u][0] += step_us[0];
                                                slot_dspark_us[slot_u][1] += step_us[1];
                                                slot_dspark_us[slot_u][2] += step_us[2];
                                                emit_gb300_tokens_and_retire(
                                                    &mut active,
                                                    d_idx,
                                                    emitted,
                                                    &mut kv,
                                                    &mut free_slots,
                                                    &mut reserved_decode_blocks,
                                                    &slot_dspark_steps,
                                                    &slot_dspark_accepted,
                                                    &slot_dspark_us,
                                                    &stats_tx_thread,
                                                    &metrics_thread,
                                                );
                                            }
                                        }
                                        Err(e) => {
                                            let msg = format!("{e:#}");
                                            error!(
                                                error = %msg,
                                                "GPU batched DSpark decode step failed"
                                            );
                                            for seq in active.drain(..) {
                                                kv.release_blocks(&seq.kv_blocks);
                                                reserved_decode_blocks = reserved_decode_blocks
                                                    .saturating_sub(seq.reserved_decode_blocks);
                                                free_slots.push_back(seq.seq_slot);
                                                let _ =
                                                    seq.tx.send(StreamEvent::Error(msg.clone()));
                                            }
                                        }
                                    }
                                }

                                // Re-resolve remaining plain/constrained sequences by stable `seq_slot`
                                // in strictly ascending `active` index order (safe for reverse `swap_remove`).
                                let plain_indices: Vec<usize> = if decode_plan.plain_slots.is_empty()
                                {
                                    Vec::new()
                                } else {
                                    active
                                        .iter()
                                        .enumerate()
                                        .filter(|(_, s)| {
                                            decode_plan.plain_slots.contains(&s.seq_slot)
                                        })
                                        .map(|(i, _)| i)
                                        .collect()
                                };
                                if plain_indices.is_empty() {
                                    let _ = r.poll_pending_prefix_save();
                                    lane_state = lane::record_elapsed(
                                        lane_state,
                                        total_u64(lane_t0.elapsed().as_micros()),
                                    );
                                    continue;
                                }

                                // Batched decode step for plain / llguidance / logit_bias-constrained sequences
                                let nb = plain_indices.len();
                                let plain_has_constrained = plain_indices
                                    .iter()
                                    .any(|&i| active[i].has_logit_constraint());
                                let trace_on = crate::trace_dump::is_trace_active();
                                let trace_t0 = if trace_on { Some(Instant::now()) } else { None };
                                let trace_dspark_synced = plain_indices
                                    .iter()
                                    .filter(|&&idx| {
                                        let s = &active[idx];
                                        slot_dspark_win[s.seq_slot].is_decode_ready(s.pos)
                                    })
                                    .count();
                                let trace_skip_reason: Option<&'static str> = if !trace_on {
                                    None
                                } else if plain_has_constrained {
                                    Some("constrained")
                                } else if !r.has_dspark() {
                                    Some("no_dspark")
                                } else if nb > 8 {
                                    Some("batch_gt_8")
                                } else if trace_dspark_synced < nb {
                                    Some("not_synced")
                                } else {
                                    Some("max_emit_or_ctx_guard")
                                };
                                let mut batch_tids = step_arena.new_vec_with_capacity::<u32>(nb);
                                let mut batch_pos = step_arena.new_vec_with_capacity::<i32>(nb);
                                let mut batch_slots = step_arena.new_vec_with_capacity::<i32>(nb);
                                let mut batch_hist =
                                    step_arena.new_vec_with_capacity::<[i64; 3]>(nb);
                                let mut batch_temps = step_arena.new_vec_with_capacity::<f32>(nb);
                                let mut batch_top_ps = step_arena.new_vec_with_capacity::<f32>(nb);
                                let mut batch_rngs = step_arena.new_vec_with_capacity::<u64>(nb);
                                for &idx in &plain_indices {
                                    let seq = &active[idx];
                                    batch_tids.push(seq.last_token);
                                    batch_pos.push(count_i32(seq.pos));
                                    batch_slots.push(count_i32(seq.seq_slot));
                                    batch_hist.push(seq.engram_hist);
                                    batch_temps.push(seq.req.temperature);
                                    batch_top_ps.push(seq.req.top_p);
                                    batch_rngs.push(seq.rng_state);
                                    // overlap_dspark_seed runs for b in 1..=16 behind LM head!
                                    let dspark_loaded = if r.has_dspark() {
                                        DsparkAvailability::Ready
                                    } else {
                                        DsparkAvailability::Unavailable
                                    };
                                    slot_dspark_win[seq.seq_slot].on_decode_step(
                                        nb,
                                        1,
                                        dspark_loaded,
                                    );
                                }
                                // Stage per-row composed allowed-token bitmasks (`llguidance` &
                                // `logit_bias` suppression) with zero per-step heap allocation.
                                {
                                    let mut mask_sources =
                                        step_arena.new_vec_with_capacity::<StepMaskSource>(nb);
                                    for &d_idx in &plain_indices {
                                        mask_sources
                                            .push(active[d_idx].prepare_step_logit_mask());
                                    }
                                    let mut mask_refs =
                                        step_arena.new_vec_with_capacity::<Option<&[u32]>>(nb);
                                    for (row, &d_idx) in plain_indices.iter().enumerate() {
                                        mask_refs.push(
                                            active[d_idx].step_logit_mask(mask_sources[row]),
                                        );
                                    }
                                    r.set_batch_logit_masks(&mask_refs);
                                }
                                let mut prev_deferred = std::mem::take(&mut deferred_sends);
                                let res = r.forward_real_step_with_overlap(
                                    &batch_tids,
                                    &batch_pos,
                                    &batch_slots,
                                    &batch_hist,
                                    &batch_temps,
                                    &batch_top_ps,
                                    &mut batch_rngs,
                                    || {
                                        if !prev_deferred.is_empty() {
                                            flush_deferred_sends(&mut prev_deferred, &metrics_thread);
                                        }
                                    },
                                );
                                if !prev_deferred.is_empty() {
                                    flush_deferred_sends(&mut prev_deferred, &metrics_thread);
                                }
                                if let Some(t0) = trace_t0 {
                                    crate::trace_dump::record_engine_step(&
                                        crate::trace_dump::StepTraceEvent {
                                            dur_us: total_u64(t0.elapsed().as_micros()),
                                            kind: "decode_batched",
                                            active: active.len(),
                                            waiting: waiting.len(),
                                            decode_ready: nb,
                                            prefill_ready: active.len().saturating_sub(nb),
                                            batch: nb,
                                            pos_max: idx_usize(batch_pos.iter().copied().max().unwrap_or(0)),
                                            prompt_tokens: 0,
                                            cached_tokens: 0,
                                            temps: batch_temps.to_vec(),
                                            dspark_synced: trace_dspark_synced,
                                            dspark_emitted: 0,
                                            dspark_accepted: 0,
                                            dspark_skip_reason: trace_skip_reason,
                                            draft_us: 0,
                                            verify_us: 0,
                                            node1_hbm_free_mib: crate::metrics::read_numa_node_memfree_bytes(1)
                                                .map(|b| wide_f64(b) / (1024.0 * 1024.0)),
                                        },
                                    );
                                }
                                match res {
                                    Ok(toks) => {
                                        for (bi, &idx) in plain_indices.iter().enumerate() {
                                            let consumed_tok = batch_tids[bi];
                                            let cid = engram_hasher_for_thread
                                                .as_deref()
                                                .map_or(pad_cid, |h| h.compress_id(consumed_tok));
                                            let seq = &mut active[idx];
                                            seq.engram_hist[0] = seq.engram_hist[1];
                                            seq.engram_hist[1] = seq.engram_hist[2];
                                            seq.engram_hist[2] = cid;
                                            seq.pos += 1;
                                            seq.rng_state = batch_rngs[bi];
                                        }
                                        drop(batch_tids);
                                        drop(batch_pos);
                                        drop(batch_slots);
                                        drop(batch_hist);
                                        drop(batch_temps);
                                        drop(batch_top_ps);
                                        drop(batch_rngs);
                                        step_arena.reset();
                                        // Zero-overhead async decode overlap: when all sequences continue
                                        // without retiring/constrained-EOS and no prefill is waiting, defer
                                        // channel sends + metrics into next step's GPU execution window!
                                        let can_defer_all = !plain_has_constrained
                                            && active.len() == plain_indices.len()
                                            && waiting.is_empty()
                                            && plain_indices.iter().enumerate().all(|(bi, &idx)| {
                                                let seq = &active[idx];
                                                let tok = toks[bi];
                                                let is_eos = !seq.req.ignore_eos && tok == ds41::EOS_TOKEN_ID;
                                                let next_gen = seq.generated + 1;
                                                let needs_new_block = next_gen.is_multiple_of(KV_BLOCK_TOKENS);
                                                !is_eos
                                                    && next_gen < seq.req.max_output_tokens
                                                    && !needs_new_block
                                                    && seq.prompt_stats_sent
                                                    && !seq.tx.is_disconnected()
                                            });
                                        if can_defer_all {
                                            let now = Instant::now();
                                            for (bi, &idx) in plain_indices.iter().enumerate() {
                                                let tok = toks[bi];
                                                let seq = &mut active[idx];
                                                if seq.first_token_at.is_none() {
                                                    seq.first_token_at = Some(now);
                                                }
                                                let itl_s = seq
                                                    .last_token_at
                                                    .map(|prev| now.duration_since(prev).as_secs_f64());
                                                seq.last_token_at = Some(now);
                                                seq.last_token = tok;
                                                if let Some(ref mut sd) = seq.suffix_drafter {
                                                    sd.push(tok);
                                                }
                                                seq.generated += 1;
                                                deferred_sends.push(DeferredTokenSend {
                                                    tx: seq.tx.clone(),
                                                    token_id: tok,
                                                    itl_s,
                                                });
                                            }
                                        } else {
                                            // Emit & retire in reverse active index order so swap_remove is safe!
                                            for (bi, &idx) in plain_indices.iter().enumerate().rev() {
                                                let tok = toks[bi];
                                                let mut forced_eos = false;
                                                if let Some(ref mut c) = active[idx].constraint {
                                                    let _ = c.on_token(tok);
                                                    if c.phase() == crate::structured::ConstraintPhase::Done
                                                        && tok != ds41::EOS_TOKEN_ID
                                                    {
                                                        forced_eos = true;
                                                    }
                                                }
                                                let emit_slice: &[u32] = if forced_eos {
                                                    &[tok, ds41::EOS_TOKEN_ID]
                                                } else {
                                                    &[tok]
                                                };
                                                emit_gb300_tokens_and_retire(
                                                    &mut active,
                                                    idx,
                                                    emit_slice,
                                                    &mut kv,
                                                    &mut free_slots,
                                                    &mut reserved_decode_blocks,
                                                    &slot_dspark_steps,
                                                    &slot_dspark_accepted,
                                                    &slot_dspark_us,
                                                    &stats_tx_thread,
                                                    &metrics_thread,
                                                );
                                            }
                                        }
                                    }
                                    Err(e) => {
                                        let msg = format!("{e:#}");
                                        error!(error = %msg, "GPU batched decode step failed");
                                        for seq in active.drain(..) {
                                            kv.release_blocks(&seq.kv_blocks);
                                            reserved_decode_blocks = reserved_decode_blocks
                                                .saturating_sub(seq.reserved_decode_blocks);
                                            free_slots.push_back(seq.seq_slot);
                                            let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                        }
                                        drop(batch_tids);
                                        drop(batch_pos);
                                        drop(batch_slots);
                                        drop(batch_hist);
                                        drop(batch_temps);
                                        drop(batch_top_ps);
                                        drop(batch_rngs);
                                        step_arena.reset();
                                    }
                                }
                                let _ = r.poll_pending_prefix_save();
                                lane_state = lane::record_elapsed(
                                    lane_state,
                                    total_u64(lane_t0.elapsed().as_micros()),
                                );
                                continue;
                            }
                        }

                    // Build batch arrays inside O(1)-reset StepArena (std::alloc::Allocator)
                    let mut batch_tids = step_arena.new_vec_with_capacity::<u32>(active.len());
                    let mut batch_pos = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_slots = step_arena.new_vec_with_capacity::<i32>(active.len());
                    let mut batch_hist = step_arena.new_vec_with_capacity::<[i64; 3]>(active.len());
                    let mut batch_temps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    let mut batch_top_ps = step_arena.new_vec_with_capacity::<f32>(active.len());
                    let mut batch_rngs = step_arena.new_vec_with_capacity::<u64>(active.len());
                    for seq in &active {
                        let tok = if mode == EngineMode::Gb300Full
                            && seq_phase(seq.prefill_idx, seq.req.prompt_tokens.len())
                                == SeqPhase::Prefilling
                        {
                            seq.req.prompt_tokens[seq.prefill_idx]
                        } else {
                            seq.last_token
                        };
                        batch_tids.push(tok);
                        batch_pos.push(count_i32(seq.pos));
                        batch_slots.push(count_i32(seq.seq_slot));
                        batch_hist.push(seq.engram_hist);
                        batch_rngs.push(seq.rng_state);
                        if seq.prefill_idx + 1 >= seq.req.prompt_tokens.len() {
                            batch_temps.push(seq.req.temperature);
                            batch_top_ps.push(seq.req.top_p);
                        } else {
                            batch_temps.push(0.0);
                            batch_top_ps.push(1.0);
                        }
                    }

                    // Run real SM103 GPU step when runner is loaded!
                    let gpu_tokens = if let Some(ref mut r) = runner {
                        let res = if mode == EngineMode::Gb300Full {
                            r.forward_real_step_per_seq_rng(
                                &batch_tids,
                                &batch_pos,
                                &batch_slots,
                                &batch_hist,
                                &batch_temps,
                                &batch_top_ps,
                                &mut batch_rngs,
                            )
                        } else {
                            r.forward_step(&batch_tids, &batch_pos)
                        };
                        match res {
                            Ok(toks) => Some(toks),
                            Err(e) => {
                                let msg = format!("{e:#}");
                                error!(error = %msg, "GPU forward step failed");
                                for seq in active.drain(..) {
                                    kv.release_blocks(&seq.kv_blocks);
                                    reserved_decode_blocks =
                                        reserved_decode_blocks.saturating_sub(seq.reserved_decode_blocks);
                                    free_slots.push_back(seq.seq_slot);
                                    let _ = seq.tx.send(StreamEvent::Error(msg.clone()));
                                }
                                drop(batch_tids);
                                drop(batch_pos);
                                drop(batch_slots);
                                drop(batch_hist);
                                drop(batch_temps);
                                drop(batch_top_ps);
                                drop(batch_rngs);
                                step_arena.reset();
                                continue;
                            }
                        }
                    } else {
                        None
                    };

                    // Update Engram compressed lookback histories + per-seq RNG states
                    for (idx, seq) in active.iter_mut().enumerate() {
                        if mode == EngineMode::Gb300Full {
                            let consumed_tok = batch_tids[idx];
                            let cid = engram_hasher_for_thread
                                .as_deref()
                                .map_or(pad_cid, |h| h.compress_id(consumed_tok));
                            seq.engram_hist[0] = seq.engram_hist[1];
                            seq.engram_hist[1] = seq.engram_hist[2];
                            seq.engram_hist[2] = cid;
                            seq.rng_state = batch_rngs[idx];
                        }
                    }

                    drop(batch_tids);
                    drop(batch_pos);
                    drop(batch_slots);
                    drop(batch_hist);
                    drop(batch_temps);
                    drop(batch_top_ps);
                    drop(batch_rngs);
                    step_arena.reset();

                    // Emit tokens and retire finished sequences in reverse index order so
                    // swap_remove never shifts an unprocessed sequence onto an earlier batch slot.
                    deliver_step_and_retire(
                        &mut active,
                        gpu_tokens.as_deref(),
                        tok_for_thread.as_deref(),
                        &mut kv,
                        &mut free_slots,
                        &mut reserved_decode_blocks,
                        Some(&stats_tx_thread),
                        Some(&metrics_thread),
                    );

                    // Yield briefly in pure mock mode so we don't spin CPU unnecessarily
                    if mode == EngineMode::Mock {
                        let _ = Instant::now();
                        thread::yield_now();
                    }
                }
            })?;

        Ok(Self {
            core: Arc::new(EngineCore {
                image_ids: parking_lot::Mutex::default(),
                submit_tx: Some(submit_tx),
                stats_tx,
                metrics,
                grammar_compiler,
                join: Some(join),
            }),
            mode,
            model_name: "deepseek-ai/DeepSeek-V4.1-Flash-1214".to_string(),
            max_num_seqs: max_batch,
        })
    }

    /// Answers whether `prompt_tokens + max_output_tokens` fits this handle's admission bound.
    ///
    /// # Errors
    ///
    /// Returns the admission message when the pair overflows or exceeds the real-engine context.
    pub fn validate_admission_bounds(
        &self,
        prompt_tokens: usize,
        max_output_tokens: usize,
    ) -> std::result::Result<(), String> {
        validate_admission_bounds(self.mode, prompt_tokens, max_output_tokens)
    }

    /// Returns the recorded boot-time placement & accelerator diagnostics snapshot.
    #[must_use]
    pub fn boot_diagnostics(&self) -> Option<crate::metrics::BootDiagnostics> {
        self.core.metrics.boot_diagnostics()
    }

    /// Evaluates all currently active boot-time and live NUMA/HBM degradations.
    #[must_use]
    pub fn degradations(&self) -> Vec<crate::metrics::Degradation> {
        self.core.metrics.evaluate_degradations()
    }

    /// Queues `req` for the engine worker and returns the stream of its events.
    ///
    /// # Errors
    ///
    /// Returns the admission rejection (context overflow or over-limit) without queueing, and the
    /// "engine closed" error once the worker thread is gone.
    pub fn submit(
        &self,
        req: GenerationRequest,
    ) -> Result<flume::Receiver<StreamEvent>> {
        if let Err(msg) =
            self.validate_admission_bounds(req.prompt_tokens.len(), req.max_output_tokens)
        {
            self.core.metrics.record_admission_rejection(&msg);
            anyhow::bail!(msg);
        }
        let images = if req.images.is_empty() {
            Vec::new()
        } else {
            self.core.image_ids.lock().identify(&req.images)?
        };
        let pending_constraint = req.structured_output.as_ref().and_then(|spec| {
            let gc = self.core.grammar_compiler.as_ref()?;
            let tmode = if req.thinking_enabled {
                crate::structured::ThinkingMode::Enabled
            } else {
                crate::structured::ThinkingMode::Disabled
            };
            Some(gc.compile_async(spec.clone(), tmode))
        });
        let (tx, rx) = flume::unbounded();
        self.core
            .submit_tx
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("engine scheduler shut down"))?
            .send(PendingJob {
                images,
                req,
                tx,
                queued_at: Instant::now(),
                pending_constraint,
            })
            .map_err(|_| anyhow::anyhow!("engine scheduler shut down"))?;
        Ok(rx)
    }
}

/// What the deterministic mock backend scripts for one request.
///
/// The two independent request flags (`has_tools`, `thinking_enabled`) collapse into this one
/// answer, so the script builder reads as "what does this request ask for" instead of two bools.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MockScript {
    /// Thinking steps, then a plain code answer.
    ThinkingAnswer,
    /// Thinking steps, then a DSML tool call round trip.
    ThinkingToolCall,
    /// A plain code answer without reasoning.
    Answer,
    /// A DSML tool call round trip without reasoning.
    ToolCall,
}

impl MockScript {
    /// Reads the two request flags into the script variant they select.
    #[inline]
    fn from_request(req: &GenerationRequest) -> Self {
        match (req.has_tools, req.thinking_enabled) {
            (false, false) => Self::Answer,
            (true, false) => Self::ToolCall,
            (false, true) => Self::ThinkingAnswer,
            (true, true) => Self::ThinkingToolCall,
        }
    }

    /// Reports whether the script opens with `think` reasoning steps.
    #[inline]
    fn thinks(self) -> bool {
        matches!(self, Self::ThinkingAnswer | Self::ThinkingToolCall)
    }

    /// Reports whether the script emits a DSML tool call instead of a plain answer.
    #[inline]
    fn calls_tool(self) -> bool {
        matches!(self, Self::ToolCall | Self::ThinkingToolCall)
    }
}

fn build_coding_agent_chunks(script: MockScript, max_output_tokens: usize) -> VecDeque<String> {
    let mut chunks = VecDeque::new();
    if script.thinks() {
        chunks.push_back("Analyzing the Rust workspace and GB300 SM103 kernel layout. ".into());
        chunks.push_back("Verifying arena allocator lifetimes and zero-copy UVA staging.\n".into());
        chunks.push_back("</think>".into());
    }
    if script.calls_tool() {
        chunks.push_back("I'll inspect the requested file first.".into());
        chunks.push_back("\n\n<｜DSML｜ calls>\n".into());
        chunks.push_back("<｜DSML｜ invoke name=\"read_file\">\n".into());
        chunks.push_back(
            "<｜DSML｜ parameter name=\"path\" string=\"true\">crates/ds-cuda/src/lib.rs</｜DSML｜ parameter>\n"
                .into(),
        );
        chunks.push_back("</｜DSML｜ invoke>\n</｜DSML｜ calls>".into());
    } else {
        let body = [
            "```python\n",
            "def fib(n: int) -> int:\n",
            "    a, b = 0, 1\n",
            "    for _ in range(n):\n",
            "        a, b = b, a + b\n",
            "    return a\n",
            "\n",
            "if __name__ == \"__main__\":\n",
            "    result = fib(10)\n",
            "    assert result == 55, f\"expected 55, got {result}\"\n",
            "    print(f\"COHERENT_PY_OK fib(10)={result}\")\n",
            "```\n",
        ];
        for piece in body {
            if chunks.len() >= max_output_tokens.min(64) {
                break;
            }
            chunks.push_back(piece.to_string());
        }
        while chunks.len() < max_output_tokens.min(64) {
            chunks.push_back("# verified\n".to_string());
        }
    }
    chunks
}

fn effective_output_budget(mode: EngineMode, req: &GenerationRequest) -> usize {
    match mode {
        EngineMode::Mock => {
            let scripted_len = build_coding_agent_chunks(
                MockScript::from_request(req),
                req.max_output_tokens,
            )
            .len();
            scripted_len.min(req.max_output_tokens)
        }
        EngineMode::Gb300Full | EngineMode::Gb300Probe => req.max_output_tokens,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "admission owns the waiting/active/KV/slot state machine together; spliting it would only pass the same 8 borrows on"
)]
#[expect(
    clippy::too_many_lines,
    reason = "two passes over the waiting deque (classify, then admit) stay one body so a reject cannot be split from its slot/KV reservation"
)]
fn admit_waiting_sequences(
    waiting: &mut VecDeque<PendingJob>,
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
    max_batch: usize,
    mode: EngineMode,
    pad_cid: i64,
) {
    // Pass 1: Classify waiting jobs independently of slot/block availability so impossible
    // requests reject immediately and zero-output requests complete without scheduling a
    // decode row (preventing e.g. probe pos=8192 from failing a batch or HOL blocking).
    let mut ready = VecDeque::with_capacity(waiting.len());
    while let Some(job) = waiting.pop_front() {
        if job.tx.is_disconnected() {
            continue;
        }
        if let Err(msg) = validate_admission_bounds(
            mode,
            job.req.prompt_tokens.len(),
            job.req.max_output_tokens,
        ) {
            let _ = job.tx.send(StreamEvent::Error(msg));
            continue;
        }
        if job.req.max_output_tokens == 0 {
            let _ = job.tx.send(StreamEvent::Finished {
                finish_reason: "length",
                prompt_tokens: job.req.prompt_tokens.len(),
                cached_tokens: 0,
                output_tokens: 0,
            });
            continue;
        }
        let eff_out = effective_output_budget(mode, &job.req);
        let Some(total_tokens) = job.req.prompt_tokens.len().checked_add(eff_out) else {
            let _ = job.tx.send(StreamEvent::Error(format!(
                "context length overflow: prompt_tokens ({}) + max_output_tokens ({}) overflows usize",
                job.req.prompt_tokens.len(),
                eff_out
            )));
            continue;
        };
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        if total_blocks > kv.num_blocks() {
            let _ = job.tx.send(StreamEvent::Error(format!(
                "KV cache capacity exceeded: request requires {total_blocks} blocks ({total_tokens} tokens) but pool has {} blocks ({} tokens)",
                kv.num_blocks(),
                kv.num_blocks().saturating_mul(KV_BLOCK_TOKENS)
            )));
            continue;
        }
        ready.push_back(job);
    }

    // Pass 2: Bounded admission pass over ready jobs; retain transiently deferred jobs
    // in FIFO order so smaller fitting requests behind a large deferred head can proceed.
    let mut deferred = VecDeque::new();
    while active.len() < max_batch {
        let Some(job) = ready.pop_front() else {
            break;
        };
        if job.tx.is_disconnected() {
            continue;
        }

        let eff_out = effective_output_budget(mode, &job.req);
        let total_tokens = job.req.prompt_tokens.len().saturating_add(eff_out);
        let total_prompt_blocks = job.req.prompt_tokens.len().div_ceil(KV_BLOCK_TOKENS);
        let total_blocks = total_tokens.div_ceil(KV_BLOCK_TOKENS);
        let decode_blocks_needed = total_blocks.saturating_sub(total_prompt_blocks);

        let prompt = PrefixView {
            tokens: &job.req.prompt_tokens,
            images: &job.images,
            salt: job.req.cache_salt.as_deref(),
        };
        let (mut blocks, matched_cached_tokens) = kv.match_prompt(prompt);
        let cached_tokens = effective_cached_tokens(mode, matched_cached_tokens);
        let prompt_new_blocks = total_prompt_blocks.saturating_sub(blocks.len());
        let total_new_blocks_needed = prompt_new_blocks.saturating_add(decode_blocks_needed);
        let available_free_blocks = kv.free_blocks().saturating_sub(*reserved_decode_blocks);

        if total_new_blocks_needed > available_free_blocks {
            kv.release_blocks(&blocks);
            if active.is_empty() {
                let _ = job.tx.send(StreamEvent::Error(format!(
                    "KV cache pool exhausted: request needs {total_new_blocks_needed} new blocks, only {available_free_blocks} available"
                )));
                continue;
            }
            deferred.push_back(job);
            continue;
        }

        // Allocate remaining prompt KV blocks; never silently drop alloc_block() == None.
        let mut alloc_failed = false;
        for (b_idx, key) in block_keys(prompt).enumerate() {
            if b_idx >= blocks.len() {
                if let Some(bid) = kv.alloc_prompt_block(key) {
                    blocks.push(bid);
                } else {
                    alloc_failed = true;
                    break;
                }
            }
        }
        if alloc_failed {
            kv.release_blocks(&blocks);
            if active.is_empty() {
                let _ = job
                    .tx
                    .send(StreamEvent::Error("KV cache pool exhausted during admission".to_string()));
                continue;
            }
            deferred.push_back(job);
            continue;
        }

        let Some(seq_slot) = free_slots.pop_front() else {
            kv.release_blocks(&blocks);
            deferred.push_back(job);
            break;
        };

        *reserved_decode_blocks += decode_blocks_needed;
        let last_tok = *job.req.prompt_tokens.first().unwrap_or(&ds41::BOS_TOKEN_ID);
        let scripted = if matches!(mode, EngineMode::Mock | EngineMode::Gb300Probe) {
            Some(build_coding_agent_chunks(
                MockScript::from_request(&job.req),
                job.req.max_output_tokens,
            ))
        } else {
            None
        };

        let init_pos = if mode == EngineMode::Gb300Full {
            0
        } else {
            job.req.prompt_tokens.len()
        };
        let seq_rng = seed_sequence_rng(job.req.seed);
        let suppression_mask =
            crate::structured::build_suppression_mask(&job.req.suppressed_tokens);
        let suffix_drafter = if mode == EngineMode::Gb300Full
            && job.req.temperature <= 1e-4
            && suppression_mask.is_none()
        {
            Some(SuffixDrafter::from_prompt(&job.req.prompt_tokens))
        } else {
            None
        };
        active.push(ActiveSeq {
            images: job.images,
            pos: init_pos,
            prefill_idx: 0,
            seq_slot,
            engram_hist: [pad_cid; 3],
            last_token: last_tok,
            rng_state: seq_rng,
            req: job.req,
            tx: job.tx,
            kv_blocks: blocks,
            reserved_decode_blocks: decode_blocks_needed,
            cached_tokens,
            generated: 0,
            queued_at: job.queued_at,
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: scripted,
            encoded_images: Vec::new(),
            constraint: None,
            pending_constraint: job.pending_constraint,
            suppression_mask,
            suffix_drafter,
        });
    }

    // Restore deferred jobs ahead of any unexamined ready jobs in FIFO order.
    while let Some(job) = ready.pop_front() {
        deferred.push_back(job);
    }
    *waiting = deferred;
}

fn prune_cancelled_waiting(waiting: &mut VecDeque<PendingJob>) {
    waiting.retain(|job| !job.tx.is_disconnected());
}

// A failed image encode owns the same reservations as a cancelled prefill.
fn release_prefill_resources(
    seq: &ActiveSeq,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
) {
    kv.release_blocks(&seq.kv_blocks);
    *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(seq.reserved_decode_blocks);
    free_slots.push_back(seq.seq_slot);
}

fn prune_cancelled_active(
    active: &mut Vec<ActiveSeq>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
) {
    let mut i = 0usize;
    while i < active.len() {
        if active[i].tx.is_disconnected() {
            let cancelled = active.swap_remove(i);
            release_prefill_resources(&cancelled, kv, free_slots, reserved_decode_blocks);
        } else {
            i += 1;
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "delivery mutates active rows, KV blocks, free slots, stats and metrics in one pass"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one reverse walk over the active rows retires finished sequences and delivers the rest in token order"
)]
fn deliver_step_and_retire(
    active: &mut Vec<ActiveSeq>,
    gpu_tokens: Option<&[u32]>,
    tokenizer: Option<&DeepSeekTokenizer>,
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
    stats_tx: Option<&StatsBus>,
    metrics: Option<&EngineMetrics>,
) {
    let now = Instant::now();
    for i in (0..active.len()).rev() {
        let seq = &mut active[i];
        let mut finished_reason: Option<&'static str> = None;
        let mut generated_token = false;

        if let Some(ref mut chunks) = seq.scripted_chunks {
            let next_chunk = loop {
                let Some(chunk) = chunks.pop_front() else {
                    break None;
                };
                let encoded = tokenizer.and_then(|t| t.encode(&chunk).ok());
                let tid = encoded
                    .as_ref()
                    .and_then(|v| v.first().copied())
                    .unwrap_or(100);
                if let Some(ref mask) = seq.suppression_mask {
                    let blocked = encoded.as_ref().map_or_else(
                        || !crate::structured::is_token_allowed(mask, tid),
                        |ids| {
                            ids.iter()
                                .any(|&id| !crate::structured::is_token_allowed(mask, id))
                        },
                    );
                    if blocked {
                        continue;
                    }
                }
                break Some((chunk, tid));
            };
            if let Some((chunk, tid)) = next_chunk {
                if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
                    seq.prompt_stats_sent = true;
                    let _ = seq.tx.send(StreamEvent::PromptStats {
                        prompt_tokens: seq.req.prompt_tokens.len(),
                        cached_tokens: seq.cached_tokens,
                    });
                }
                if let Some(prev) = seq.last_token_at {
                    if let Some(m) = metrics {
                        m.itl_seconds.observe(now.saturating_duration_since(prev).as_secs_f64());
                    }
                } else {
                    seq.first_token_at = Some(now);
                }
                seq.last_token_at = Some(now);
                seq.last_token = tid;
                seq.pos += 1;
                seq.generated += 1;
                generated_token = true;
                if seq
                    .tx
                    .send(StreamEvent::Token {
                        token_id: tid,
                        text_override: Some(chunk),
                    })
                    .is_err()
                {
                    finished_reason = Some("cancelled");
                }
                if seq.generated >= seq.req.max_output_tokens {
                    finished_reason = Some("length");
                }
            } else {
                finished_reason = Some("stop");
            }
        } else if let Some(toks) = gpu_tokens {
            seq.pos += 1;
            if seq.prefill_idx + 1 < seq.req.prompt_tokens.len() {
                // Still prefilling prompt tokens into KV cache
                seq.prefill_idx += 1;
            } else {
                if seq.prefill_idx < seq.req.prompt_tokens.len() {
                    seq.prefill_idx = seq.req.prompt_tokens.len();
                }
                if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
                    seq.prompt_stats_sent = true;
                    let _ = seq.tx.send(StreamEvent::PromptStats {
                        prompt_tokens: seq.req.prompt_tokens.len(),
                        cached_tokens: seq.cached_tokens,
                    });
                }
                if let Some(prev) = seq.last_token_at {
                    if let Some(m) = metrics {
                        m.itl_seconds.observe(now.saturating_duration_since(prev).as_secs_f64());
                    }
                } else {
                    seq.first_token_at = Some(now);
                }
                seq.last_token_at = Some(now);
                let next_tok = toks[i];
                seq.last_token = next_tok;
                seq.generated += 1;
                generated_token = true;

                let is_eos = !seq.req.ignore_eos && next_tok == ds41::EOS_TOKEN_ID;
                if is_eos {
                    finished_reason = Some("stop");
                } else {
                    if seq
                        .tx
                        .send(StreamEvent::Token {
                            token_id: next_tok,
                            text_override: None,
                        })
                        .is_err()
                    {
                        finished_reason = Some("cancelled");
                    }
                    if seq.generated >= seq.req.max_output_tokens {
                        finished_reason = Some("length");
                    }
                }
            }
        }

        // Decode-time KV block accounting: when a sequence will continue to a subsequent decode
        // step, ensure physical blocks cover `prompt_tokens.len() + generated`, drawing from
        // its admission reservation without silently dropping `alloc_block() == None`.
        let mut decode_oom = false;
        if generated_token && finished_reason.is_none() {
            let logical_tokens = seq.req.prompt_tokens.len().saturating_add(seq.generated);
            let needed_blocks = logical_tokens.div_ceil(KV_BLOCK_TOKENS);
            while seq.kv_blocks.len() < needed_blocks {
                if seq.reserved_decode_blocks > 0 {
                    seq.reserved_decode_blocks -= 1;
                    *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(1);
                }
                if let Some(bid) = kv.alloc_block(None) {
                    seq.kv_blocks.push(bid);
                } else {
                    decode_oom = true;
                    break;
                }
            }
        }

        if decode_oom {
            let failed = active.swap_remove(i);
            kv.release_blocks(&failed.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(failed.reserved_decode_blocks);
            free_slots.push_back(failed.seq_slot);
            let _ = failed
                .tx
                .send(StreamEvent::Error("KV cache pool exhausted during decode".to_string()));
        } else if let Some(reason) = finished_reason {
            let done = active.swap_remove(i);
            let fin_now = Instant::now();
            let e2e_secs = fin_now.saturating_duration_since(done.queued_at).as_secs_f64();
            let elapsed_ms = fin_now.saturating_duration_since(done.started_at).as_secs_f64() * 1000.0;
            let queue_secs = done
                .started_at
                .saturating_duration_since(done.queued_at)
                .as_secs_f64();
            let first_at = done.first_token_at.unwrap_or(fin_now);
            let prefill_secs = first_at
                .saturating_duration_since(done.started_at)
                .as_secs_f64();
            let ttft_secs = first_at
                .saturating_duration_since(done.queued_at)
                .as_secs_f64();
            let decode_secs = fin_now
                .saturating_duration_since(first_at)
                .as_secs_f64();
            if let Some(m) = metrics {
                m.record_request_finished(&RequestCompletion {
                    prompt_tokens: done.req.prompt_tokens.len(),
                    cached_tokens: done.cached_tokens,
                    output_tokens: done.generated,
                    finish_reason: reason,
                    queue_secs,
                    prefill_secs,
                    ttft_secs,
                    decode_secs,
                    e2e_secs,
                    dspark_steps: 0,
                    dspark_draft_tokens: 0,
                    dspark_accepted: 0,
                });
            }
            if let Some(tx) = stats_tx {
                tx.send(&RequestStats {
                    request_id: done.req.request_id.clone(),
                    prompt_tokens: done.req.prompt_tokens.len(),
                    cached_tokens: done.cached_tokens,
                    output_tokens: done.generated,
                    finish_reason: reason,
                    elapsed_ms,
                    dspark_steps: 0,
                    dspark_accepted: 0,
                    avg_tok_per_step: 1.0,
                    draft_ms: 0.0,
                    verify_ms: 0.0,
                    seed_ms: 0.0,
                });
            }
            kv.release_blocks(&done.kv_blocks);
            *reserved_decode_blocks =
                reserved_decode_blocks.saturating_sub(done.reserved_decode_blocks);
            free_slots.push_back(done.seq_slot);
            let _ = done.tx.send(StreamEvent::Finished {
                finish_reason: reason,
                prompt_tokens: done.req.prompt_tokens.len(),
                cached_tokens: done.cached_tokens,
                output_tokens: done.generated,
            });
        }
    }
}

fn highest_pow2_chunk(rem: usize, max_chunk: usize) -> usize {
    let cap = rem.min(max_chunk);
    if cap == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - cap.leading_zeros())
}

/// Select the next prefill chunk length:
/// - For `rem >= 64` when large-chunk prefill (`max_prefill_chunk >= 64`) is enabled, take the
///   largest multiple of 64 up to `max_prefill_chunk` (up to `2048`), minimizing cold Grace-C2C
///   expert sweeps while `forward_real_prefill_large` runs dense/attention ops in pre-warmed
///   power-of-2 strips `<= 512`.
/// - For `rem < 64` (short prompts / final tails), stay on the warm `B <= 16` CUDA-Graph path!
fn choose_prefill_chunk(rem: usize, max_prefill_chunk: usize) -> usize {
    if rem >= 64 && max_prefill_chunk >= 64 {
        rem.min(max_prefill_chunk)
    } else {
        highest_pow2_chunk(rem, max_prefill_chunk.min(16))
    }
}

fn compute_shared_prefix_target(
    seq_idx: usize,
    active: &[ActiveSeq],
    waiting: &VecDeque<PendingJob>,
) -> Option<usize> {
    let seq = &active[seq_idx];
    let cur = seq.prefill_idx;
    let plen = seq.req.prompt_tokens.len();
    if plen < 65 || cur >= plen - 1 {
        return None;
    }
    let mut best_shared: Option<usize> = None;
    for (j, other) in active.iter().enumerate() {
        if j == seq_idx || other.req.cache_salt != seq.req.cache_salt {
            continue;
        }
        let lcp = seq
            .prefix()
            .shared(other.prefix())
            .min(plen - 1)
            .min(other.req.prompt_tokens.len().saturating_sub(1));
        if lcp >= 64 && lcp > cur && other.prefill_idx < lcp {
            best_shared = Some(best_shared.map_or(lcp, |prev| prev.min(lcp)));
        }
    }
    for job in waiting {
        if job.req.cache_salt != seq.req.cache_salt {
            continue;
        }
        let lcp = seq
            .prefix()
            .shared(PrefixView {
                tokens: &job.req.prompt_tokens,
                images: &job.images,
                salt: job.req.cache_salt.as_deref(),
            })
            .min(plen - 1)
            .min(job.req.prompt_tokens.len().saturating_sub(1));
        if lcp >= 64 && lcp > cur {
            best_shared = Some(best_shared.map_or(lcp, |prev| prev.min(lcp)));
        }
    }
    best_shared.or(Some(plen - 1))
}

#[expect(
    clippy::too_many_arguments,
    reason = "retirement mutates active rows, KV blocks, free slots and stats in one pass by design"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one pass publishes the verified tokens and retires/finishes the rows they belong to"
)]
fn emit_gb300_tokens_and_retire(
    active: &mut Vec<ActiveSeq>,
    idx: usize,
    emitted_tokens: &[u32],
    kv: &mut PagedKvAllocator,
    free_slots: &mut VecDeque<usize>,
    reserved_decode_blocks: &mut usize,
    slot_dspark_steps: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_accepted: &[usize; MAX_RUNNER_TOKENS],
    slot_dspark_us: &[[u64; 3]; MAX_RUNNER_TOKENS],
    stats_tx: &StatsBus,
    metrics: &EngineMetrics,
) {
    let now = Instant::now();
    let seq = &mut active[idx];
    if seq.cached_tokens > 0 && !seq.prompt_stats_sent {
        seq.prompt_stats_sent = true;
        let _ = seq.tx.send(StreamEvent::PromptStats {
            prompt_tokens: seq.req.prompt_tokens.len(),
            cached_tokens: seq.cached_tokens,
        });
    }
    if !emitted_tokens.is_empty() {
        if let Some(prev) = seq.last_token_at {
            let step_dt = now.saturating_duration_since(prev).as_secs_f64();
            let per_tok_dt = step_dt / size_f64(emitted_tokens.len());
            for _ in 0..emitted_tokens.len() {
                metrics.itl_seconds.observe(per_tok_dt);
            }
        } else {
            seq.first_token_at = Some(now);
        }
        seq.last_token_at = Some(now);
    }
    let mut finished_reason: Option<&'static str> = None;
    let mut generated_any = false;
    for &next_tok in emitted_tokens {
        seq.last_token = next_tok;
        if let Some(ref mut sd) = seq.suffix_drafter {
            sd.push(next_tok);
        }
        seq.generated += 1;
        generated_any = true;
        let is_eos = !seq.req.ignore_eos && next_tok == ds41::EOS_TOKEN_ID;
        if is_eos {
            finished_reason = Some("stop");
            break;
        }
        if seq
            .tx
            .send(StreamEvent::Token {
                token_id: next_tok,
                text_override: None,
            })
            .is_err()
        {
            finished_reason = Some("cancelled");
            break;
        }
        if seq.generated >= seq.req.max_output_tokens {
            finished_reason = Some("length");
            break;
        }
    }

    let mut decode_oom = false;
    if generated_any && finished_reason.is_none() {
        let logical_tokens = seq.req.prompt_tokens.len().saturating_add(seq.generated);
        let needed_blocks = logical_tokens.div_ceil(KV_BLOCK_TOKENS);
        while seq.kv_blocks.len() < needed_blocks {
            if seq.reserved_decode_blocks > 0 {
                seq.reserved_decode_blocks -= 1;
                *reserved_decode_blocks = reserved_decode_blocks.saturating_sub(1);
            }
            if let Some(bid) = kv.alloc_block(None) {
                seq.kv_blocks.push(bid);
            } else {
                decode_oom = true;
                break;
            }
        }
    }

    if decode_oom {
        let failed = active.swap_remove(idx);
        kv.release_blocks(&failed.kv_blocks);
        *reserved_decode_blocks =
            reserved_decode_blocks.saturating_sub(failed.reserved_decode_blocks);
        free_slots.push_back(failed.seq_slot);
        let _ = failed
            .tx
            .send(StreamEvent::Error("KV cache pool exhausted during decode".to_string()));
    } else if let Some(reason) = finished_reason {
        let done = active.swap_remove(idx);
        let fin_now = Instant::now();
        let e2e_secs = fin_now.saturating_duration_since(done.queued_at).as_secs_f64();
        let elapsed_ms = fin_now.saturating_duration_since(done.started_at).as_secs_f64() * 1000.0;
        let queue_secs = done
            .started_at
            .saturating_duration_since(done.queued_at)
            .as_secs_f64();
        let first_at = done.first_token_at.unwrap_or(fin_now);
        let prefill_secs = first_at
            .saturating_duration_since(done.started_at)
            .as_secs_f64();
        let ttft_secs = first_at
            .saturating_duration_since(done.queued_at)
            .as_secs_f64();
        let decode_secs = fin_now
            .saturating_duration_since(first_at)
            .as_secs_f64();
        let ds_steps = slot_dspark_steps[done.seq_slot];
        let ds_acc = slot_dspark_accepted[done.seq_slot];
        let ds_draft_tokens = ds_steps * 5;
        metrics.record_request_finished(&RequestCompletion {
            prompt_tokens: done.req.prompt_tokens.len(),
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
            finish_reason: reason,
            queue_secs,
            prefill_secs,
            ttft_secs,
            decode_secs,
            e2e_secs,
            dspark_steps: ds_steps,
            dspark_draft_tokens: ds_draft_tokens,
            dspark_accepted: ds_acc,
        });
        let (avg_tok_per_step, draft_ms, verify_ms, seed_ms) = if ds_steps > 0 {
            let us = slot_dspark_us[done.seq_slot];
            let denom = size_f64(ds_steps) * 1000.0;
            (
                size_f64(ds_steps + ds_acc) / size_f64(ds_steps),
                wide_f64(us[0]) / denom,
                wide_f64(us[1]) / denom,
                wide_f64(us[2]) / denom,
            )
        } else {
            (1.0, 0.0, 0.0, 0.0)
        };
        if ds_steps > 0 {
            info!(
                request_id = %done.req.request_id,
                dspark_steps = ds_steps,
                dspark_accepted = ds_acc,
                avg_tok_per_step = format!("{avg_tok_per_step:.2}"),
                draft_ms = format!("{draft_ms:.2}"),
                verify_ms = format!("{verify_ms:.2}"),
                seed_ms = format!("{seed_ms:.2}"),
                cached_tokens = done.cached_tokens,
                "DSpark-5 speculative decode stats"
            );
        }
        stats_tx.send(&RequestStats {
            request_id: done.req.request_id.clone(),
            prompt_tokens: done.req.prompt_tokens.len(),
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
            finish_reason: reason,
            elapsed_ms,
            dspark_steps: ds_steps,
            dspark_accepted: ds_acc,
            avg_tok_per_step,
            draft_ms,
            verify_ms,
            seed_ms,
        });
        kv.release_blocks(&done.kv_blocks);
        *reserved_decode_blocks =
            reserved_decode_blocks.saturating_sub(done.reserved_decode_blocks);
        free_slots.push_back(done.seq_slot);
        let _ = done.tx.send(StreamEvent::Finished {
            finish_reason: reason,
            prompt_tokens: done.req.prompt_tokens.len(),
            cached_tokens: done.cached_tokens,
            output_tokens: done.generated,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn available_output_tokens_is_the_only_output_limit() {
        // The whole native window is available to a prompt-less request: no magic default cap.
        assert_eq!(
            available_output_tokens(EngineMode::Gb300Full, 0),
            GB300_ACTUAL_MAX_CONTEXT_TOKENS
        );
        assert_eq!(
            available_output_tokens(EngineMode::Gb300Probe, 1_048_576 - 131_072),
            131_072
        );
        // A prompt that fills (or somehow exceeds) the window leaves nothing and saturates to 0.
        assert_eq!(available_output_tokens(EngineMode::Gb300Full, 1_048_576), 0);
        assert_eq!(available_output_tokens(EngineMode::Gb300Full, 1_048_577), 0);
        // Mock allocates no KV buffers; its scripted completion is bounted by the script.
        assert_eq!(available_output_tokens(EngineMode::Mock, 999_999), usize::MAX);
    }

    #[test]
    fn effective_cached_tokens_is_zero_for_gb300_full_and_matches_in_mock() {
        assert_eq!(effective_cached_tokens(EngineMode::Gb300Full, 64), 0);
        assert_eq!(effective_cached_tokens(EngineMode::Mock, 64), 64);

        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let shared_prompt: Vec<u32> = (10..50).collect(); // 40 tokens -> 2 full blocks (32 tokens)

        let rx1 = engine
            .submit(GenerationRequest {
                request_id: "r1".into(),
                prompt_tokens: shared_prompt.clone(),
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
            })
            .unwrap();
        let mut cached1 = None;
        while let Ok(ev) = rx1.recv() {
            if let StreamEvent::Finished { cached_tokens, .. } = ev {
                cached1 = Some(cached_tokens);
            }
        }
        assert_eq!(cached1, Some(0));

        let rx2 = engine
            .submit(GenerationRequest {
                request_id: "r2".into(),
                prompt_tokens: shared_prompt,
                max_output_tokens: 2,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
            })
            .unwrap();
        let mut cached2 = None;
        while let Ok(ev) = rx2.recv() {
            if let StreamEvent::Finished { cached_tokens, .. } = ev {
                cached2 = Some(cached_tokens);
            }
        }
        assert_eq!(cached2, Some(32));
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "end-to-end cancellation and KV reclamation test constructs three GenerationRequest literals"
    )]
    fn scheduler_prunes_cancelled_waiting_and_active_reclaiming_slots_and_kv() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: VecDeque<usize> = VecDeque::new(); // saturated (0 free slots)
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut reserved_decode_blocks = 1usize;

        // Active sequence currently in prefill (prefill_idx=0 of 4 prompt tokens) holding slot 0 and 2 KV blocks.
        let b0 = kv.alloc_block(None).unwrap();
        let b1 = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 6);
        let (active_tx, active_rx) = flume::unbounded();
        let mut active = vec![ActiveSeq {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "active-prefill".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
            },
            tx: active_tx,
            kv_blocks: vec![b0, b1],
            reserved_decode_blocks: 1,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 0,
            engram_hist: [2; 3],
            pos: 0,
            generated: 0,
            last_token: 1,
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),

            constraint: None,
            pending_constraint: None,
            suppression_mask: None,
            suffix_drafter: None,
        }];

        // Queue two waiting requests while batch is saturated; drop the first waiting receiver.
        let (wait_drop_tx, wait_drop_rx) = flume::unbounded();
        let (wait_live_tx, _wait_live_rx) = flume::unbounded();
        waiting.push_back(PendingJob {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "wait-dropped".into(),
                prompt_tokens: vec![10; 32],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
            },
            tx: wait_drop_tx,
            queued_at: Instant::now(),
            pending_constraint: None,
        });
        waiting.push_back(PendingJob {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "wait-live".into(),
                prompt_tokens: vec![20; 16],
                max_output_tokens: 8,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
            },
            tx: wait_live_tx,
            queued_at: Instant::now(),
            pending_constraint: None,
        });

        drop(wait_drop_rx);
        prune_cancelled_waiting(&mut waiting);
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "wait-live");

        // Now drop the active prefilling request and verify slot + KV blocks + reservations are reclaimed immediately.
        drop(active_rx);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );
        assert!(active.is_empty());
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
        assert_eq!(kv.free_blocks(), 8);
        assert_eq!(reserved_decode_blocks, 0);
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "two-sequence retirement test builds both ActiveSeq fixtures inline"
    )]
    fn deliver_step_and_retire_preserves_token_index_when_first_row_finishes() {
        let mut kv = PagedKvAllocator::new(8);
        let mut free_slots: VecDeque<usize> = VecDeque::new();
        let mut reserved_decode_blocks = 0usize;
        let (tx_a, rx_a) = flume::unbounded();
        let (tx_b, rx_b) = flume::unbounded();
        let ba = kv.alloc_block(None).unwrap();
        let bb = kv.alloc_block(None).unwrap();

        let mut active = vec![
            ActiveSeq {
                images: Vec::new(),
                req: GenerationRequest {
                    request_id: "A".into(),
                    prompt_tokens: vec![10],
                    max_output_tokens: 1, // finishes on this step!
                    temperature: 0.0,
                    top_p: 1.0,
                seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                },
                tx: tx_a,
                kv_blocks: vec![ba],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 0,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                generated: 0,
                last_token: 10,
            rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: false,
                scripted_chunks: None,
            encoded_images: Vec::new(),

            constraint: None,
            pending_constraint: None,
            suppression_mask: None,
            suffix_drafter: None,
            },
            ActiveSeq {
                images: Vec::new(),
                req: GenerationRequest {
                    request_id: "B".into(),
                    prompt_tokens: vec![20],
                    max_output_tokens: 2, // continues after this step
                    temperature: 0.0,
                    top_p: 1.0,
                seed: None,
                    ignore_eos: false,
                    has_tools: false,
                    thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                },
                tx: tx_b,
                kv_blocks: vec![bb],
                reserved_decode_blocks: 0,
                cached_tokens: 0,
                seq_slot: 1,
                prefill_idx: 0,
                engram_hist: [2; 3],
                pos: 0,
                generated: 0,
                last_token: 20,
            rng_state: 0,
                queued_at: Instant::now(),
                started_at: Instant::now(),
                first_token_at: None,
                last_token_at: None,
                prompt_stats_sent: false,
                scripted_chunks: None,
            encoded_images: Vec::new(),

            constraint: None,
            pending_constraint: None,
            suppression_mask: None,
            suffix_drafter: None,
            },
        ];

        // Distinct sampled tokens: row 0 (A) -> 111, row 1 (B) -> 222.
        deliver_step_and_retire(
            &mut active,
            Some(&[111, 222]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );

        match rx_a.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => assert_eq!(token_id, 111),
            other => panic!("expected token 111 for A, got {other:?}"),
        }
        assert!(matches!(rx_a.try_recv().unwrap(), StreamEvent::Finished { .. }));

        match rx_b.try_recv().unwrap() {
            StreamEvent::Token { token_id, .. } => {
                assert_eq!(token_id, 222, "B must receive its own token 222, not A's token 111");
            }
            other => panic!("expected token 222 for B, got {other:?}"),
        }
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].last_token, 222);
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn admission_bounds_enforce_1m_and_overflow_for_real_engines_and_preserve_mock() {
        for mode in [EngineMode::Gb300Full, EngineMode::Gb300Probe] {
            assert_eq!(actual_max_context_tokens(mode), Some(1_048_576));
            // Real coding-agent workload (11,272 prompt + 131,072 output = 142,344) and 500k+/1M boundaries allowed
            assert!(validate_admission_bounds(mode, 11_272, 131_072).is_ok());
            assert!(validate_admission_bounds(mode, 500_000, 131_072).is_ok());
            assert!(validate_admission_bounds(mode, 1_048_575, 0).is_ok());
            assert!(validate_admission_bounds(mode, 1_048_576, 0).is_ok());
            assert!(validate_admission_bounds(mode, 524_288, 524_288).is_ok());

            let err_over = validate_admission_bounds(mode, 1_048_577, 0).unwrap_err();
            assert!(err_over.contains("1048576"));

            let err_gen = validate_admission_bounds(mode, 524_289, 524_288).unwrap_err();
            assert!(err_gen.contains("1048577"));

            let err_ovf = validate_admission_bounds(mode, 16, usize::MAX).unwrap_err();
            assert!(err_ovf.contains("overflow"));
        }

        // Mock mode preserves unconstrained admission bounds (no GPU KV buffers).
        assert_eq!(actual_max_context_tokens(EngineMode::Mock), None);
        assert!(validate_admission_bounds(EngineMode::Mock, 2_000_000, 4_096).is_ok());
        assert!(validate_admission_bounds(EngineMode::Mock, 16, usize::MAX).is_ok());
    }

    #[test]
    #[expect(
        clippy::too_many_lines,
        reason = "the test drives one whole allocator-exhaustion scenario in order, mirroring the SchedulerLane.tla transition seqence"
    )]
    fn allocator_exhaustion_defers_rejects_impossible_and_reclaims_decode_blocks() {
        // Pool with 4 blocks (64 tokens total), batch capacity 2.
        let mut kv = PagedKvAllocator::new(4);
        let mut free_slots: VecDeque<usize> = (0..2).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = flume::unbounded();
            (
                PendingJob {
                    images: Vec::new(),
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![7; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                seed: None,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                    },
                    tx,
                    queued_at: Instant::now(),
                    pending_constraint: None,
                },
                rx,
            )
        };

        // 1. Impossible request (needs 5 blocks > 4-block pool) must be rejected immediately
        // without deadlocking the queue.
        let (job_too_big, rx_too_big) = make_job("too-big", 65, 1);
        // 2. Request A: prompt=16 (1 block) + max_out=32 (2 decode blocks reserved) = 3 blocks total.
        let (job_a, rx_a) = make_job("A", 16, 32);
        // 3. Request B: prompt=16 (1 block) + max_out=16 (1 decode block reserved) = 2 blocks total.
        // Together A+B need 5 blocks > 4, so B must be deferred (not admitted with missing blocks!).
        let (job_b, rx_b) = make_job("B", 16, 16);

        waiting.push_back(job_too_big);
        waiting.push_back(job_a);
        waiting.push_back(job_b);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Full,
            2,
        );

        // too-big rejected immediately; A admitted (1 prompt block allocated, 2 reserved); B deferred.
        assert!(matches!(rx_too_big.try_recv().unwrap(), StreamEvent::Error(_)));
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "A");
        assert_eq!(active[0].kv_blocks.len(), 1);
        assert_eq!(active[0].reserved_decode_blocks, 2);
        assert_eq!(reserved_decode_blocks, 2);
        assert_eq!(kv.free_blocks(), 3); // 1 allocated to A, 3 still free (2 reserved for A)
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "B");
        assert!(rx_b.try_recv().is_err(), "B must remain deferred, not errored");

        // Advance A through its 16-token prefill into decode step 1 (prompt_len=16 + generated=1 = 17 tokens -> 2 blocks).
        active[0].prefill_idx = 15;
        deliver_step_and_retire(
            &mut active,
            Some(&[42]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );
        assert!(matches!(rx_a.try_recv().unwrap(), StreamEvent::Token { token_id: 42, .. }));
        assert_eq!(active[0].kv_blocks.len(), 2, "decode step crossing block boundary allocates 2nd block");
        assert_eq!(active[0].reserved_decode_blocks, 1);
        assert_eq!(reserved_decode_blocks, 1);
        assert_eq!(kv.free_blocks(), 2);

        // Cancel A mid-decode: verify all allocated blocks, unused reservations, and slot reclaim,
        // allowing deferred B to be admitted cleanly.
        drop(rx_a);
        prune_cancelled_active(
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
        );
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 4);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(free_slots.len(), 2);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Full,
            2,
        );
        assert!(waiting.is_empty());
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "B");
        assert_eq!(active[0].kv_blocks.len(), 1);
        assert_eq!(active[0].reserved_decode_blocks, 1);
        assert_eq!(reserved_decode_blocks, 1);

        // Finish B early (EOS) and verify full reclaim.
        active[0].req.ignore_eos = false;
        active[0].prefill_idx = 15;
        deliver_step_and_retire(
            &mut active,
            Some(&[ds41::EOS_TOKEN_ID]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );
        assert!(matches!(rx_b.try_recv().unwrap(), StreamEvent::Finished { finish_reason: "stop", .. }));
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 4);
        assert_eq!(reserved_decode_blocks, 0);
        assert_eq!(free_slots.len(), 2);
    }

    #[test]
    fn decode_pool_exhaustion_emits_error_and_reclaims_instead_of_skipping_block() {
        // Pool with 1 block total; active seq holds that 1 block without decode reservation.
        let mut kv = PagedKvAllocator::new(1);
        let mut free_slots: VecDeque<usize> = VecDeque::new();
        let mut reserved_decode_blocks = 0usize;
        let b0 = kv.alloc_block(None).unwrap();
        assert_eq!(kv.free_blocks(), 0);

        let (tx, rx) = flume::unbounded();
        let mut active = vec![ActiveSeq {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "oom-decode".into(),
                prompt_tokens: vec![5; 16],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: true,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
            },
            tx,
            kv_blocks: vec![b0],
            reserved_decode_blocks: 0,
            cached_tokens: 0,
            seq_slot: 0,
            prefill_idx: 15,
            engram_hist: [2; 3],
            pos: 15,
            generated: 0,
            last_token: 5,
            rng_state: 0,
            queued_at: Instant::now(),
            started_at: Instant::now(),
            first_token_at: None,
            last_token_at: None,
            prompt_stats_sent: false,
            scripted_chunks: None,
            encoded_images: Vec::new(),

            constraint: None,
            pending_constraint: None,
            suppression_mask: None,
            suffix_drafter: None,
        }];

        deliver_step_and_retire(
            &mut active,
            Some(&[99]),
            None,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            None,
            None,
        );

        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Token { token_id: 99, .. }));
        assert!(matches!(rx.try_recv().unwrap(), StreamEvent::Error(_)));
        assert!(active.is_empty());
        assert_eq!(kv.free_blocks(), 1);
        assert_eq!(free_slots.into_iter().collect::<Vec<_>>(), vec![0]);
    }

    #[test]
    fn zero_output_8192_probe_completes_without_scheduling_or_failing_live_peer() {
        let mut kv = PagedKvAllocator::new(600);
        let mut free_slots: VecDeque<usize> = (0..2).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let (tx_zero, rx_zero) = flume::unbounded();
        let (tx_peer, _rx_peer) = flume::unbounded();
        waiting.push_back(PendingJob {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "probe-8192-zero".into(),
                prompt_tokens: vec![3; 8_192],
                max_output_tokens: 0,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
            },
            tx: tx_zero,
            queued_at: Instant::now(),
            pending_constraint: None,
        });
        waiting.push_back(PendingJob {
            images: Vec::new(),
            req: GenerationRequest {
                request_id: "live-peer".into(),
                prompt_tokens: vec![4; 32],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
            },
            tx: tx_peer,
            queued_at: Instant::now(),
            pending_constraint: None,
        });

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            2,
            EngineMode::Gb300Probe,
            2,
        );

        assert!(matches!(
            rx_zero.try_recv().unwrap(),
            StreamEvent::Finished {
                finish_reason: "length",
                prompt_tokens: 8_192,
                output_tokens: 0,
                ..
            }
        ));
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].req.request_id, "live-peer");
        assert!(active[0].pos < GB300_ACTUAL_MAX_CONTEXT_TOKENS);
    }

    #[test]
    fn deferred_queue_head_does_not_block_impossible_rejection_or_smaller_fitting_job() {
        // Pool with 4 blocks (64 tokens), batch capacity 3.
        let mut kv = PagedKvAllocator::new(4);
        let mut free_slots: VecDeque<usize> = (0..3).collect();
        let mut waiting: VecDeque<PendingJob> = VecDeque::new();
        let mut active: Vec<ActiveSeq> = Vec::new();
        let mut reserved_decode_blocks = 0usize;

        let make_job = |id: &str, prompt_len: usize, max_out: usize| {
            let (tx, rx) = flume::unbounded();
            (
                PendingJob {
                    images: Vec::new(),
                    req: GenerationRequest {
                        request_id: id.to_string(),
                        prompt_tokens: vec![9; prompt_len],
                        max_output_tokens: max_out,
                        temperature: 0.0,
                        top_p: 1.0,
                seed: None,
                        ignore_eos: true,
                        has_tools: false,
                        thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
                    },
                    tx,
                    queued_at: Instant::now(),
                    pending_constraint: None,
                },
                rx,
            )
        };

        // A holds 2 blocks (1 prompt + 1 decode), leaving 2 blocks free.
        let (job_a, _rx_a) = make_job("A", 16, 16);
        // B needs 3 blocks -> must be deferred (2 free < 3).
        let (job_b, rx_b) = make_job("B-deferred", 16, 32);
        // C needs 5 blocks (> 4 pool total) -> must be rejected immediately despite B ahead of it.
        let (job_c, rx_c) = make_job("C-impossible", 65, 1);
        // D needs 2 blocks -> fits in remaining 2 free blocks despite B deferred ahead of it!
        let (job_d, _rx_d) = make_job("D-small", 16, 16);

        waiting.push_back(job_a);
        waiting.push_back(job_b);
        waiting.push_back(job_c);
        waiting.push_back(job_d);

        admit_waiting_sequences(
            &mut waiting,
            &mut active,
            &mut kv,
            &mut free_slots,
            &mut reserved_decode_blocks,
            3,
            EngineMode::Gb300Full,
            2,
        );

        assert!(matches!(rx_c.try_recv().unwrap(), StreamEvent::Error(_)));
        assert!(rx_b.try_recv().is_err(), "B must remain deferred");
        assert_eq!(waiting.len(), 1);
        assert_eq!(waiting[0].req.request_id, "B-deferred");
        let active_ids: Vec<&str> = active.iter().map(|s| s.req.request_id.as_str()).collect();
        assert_eq!(active_ids, vec!["A", "D-small"]);
    }

    #[test]
    fn mock_submit_completes_with_usize_max_output_budget() {
        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 1, None)
            .expect("spawn mock engine");
        let rx = engine
            .submit(GenerationRequest {
                request_id: "mock-max".into(),
                prompt_tokens: vec![1, 2, 3, 4],
                max_output_tokens: usize::MAX,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),

                structured_output: None,
                cache_salt: None,
                suppressed_tokens: Vec::new(),
            })
            .expect("mock submit must accept usize::MAX");

        let mut finished = false;
        while let Ok(ev) = rx.recv() {
            match ev {
                StreamEvent::Error(e) => panic!("mock must not error on usize::MAX: {e}"),
                StreamEvent::Finished { output_tokens, .. } => {
                    assert!(output_tokens > 0 && output_tokens <= 64);
                    finished = true;
                }
                StreamEvent::PromptStats { .. } | StreamEvent::Token { .. } => {}
            }
        }
        assert!(finished);
    }

    #[test]
    fn highest_pow2_chunk_supports_large_prefill_and_small_decode() {
        assert_eq!(highest_pow2_chunk(0, 512), 0);
        assert_eq!(highest_pow2_chunk(1, 512), 1);
        assert_eq!(highest_pow2_chunk(15, 512), 8);
        assert_eq!(highest_pow2_chunk(16, 512), 16);
        assert_eq!(highest_pow2_chunk(31, 512), 16);
        assert_eq!(highest_pow2_chunk(32, 512), 32);
        assert_eq!(highest_pow2_chunk(255, 512), 128);
        assert_eq!(highest_pow2_chunk(256, 512), 256);
        assert_eq!(highest_pow2_chunk(511, 512), 256);
        assert_eq!(highest_pow2_chunk(512, 512), 512);
        assert_eq!(highest_pow2_chunk(15667, 512), 512);
        assert_eq!(highest_pow2_chunk(15667, 16), 16);

        assert_eq!(choose_prefill_chunk(58, 2048), 16);
        assert_eq!(choose_prefill_chunk(63, 2048), 16);
        assert_eq!(choose_prefill_chunk(64, 2048), 64);
        assert_eq!(choose_prefill_chunk(1751, 2048), 1751);
        assert_eq!(choose_prefill_chunk(3799, 2048), 2048);
        assert_eq!(choose_prefill_chunk(63200, 2048), 2048);
        assert_eq!(choose_prefill_chunk(3799, 4096), 3799);
        assert_eq!(choose_prefill_chunk(63200, 4096), 4096);
        assert_eq!(choose_prefill_chunk(63200, 8192), 8192);
        assert_eq!(choose_prefill_chunk(15667, 8192), 8192);
        assert_eq!(choose_prefill_chunk(3799, 16), 16);
    }

    #[test]
    fn everystate_conform_expert_hot_swap_trace() {
        use std::io::Write as _;

        // Verify the exact pointer-patch-before-DMA + lazy spare UVA packing + commit protocol
        // against `specs/ExpertHotSwap.tla` via `everystate conform`.
        let trace = vec![
            r#"{"state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"ToggleWarmup","state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":true,"evictUnbackedBug":false}}"#,
            r#"{"action":"ToggleWarmup","state":{"hbmOwner":[1,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["hbm","hbm","uva","uva"],"gpuPtrSlot":[1,2,1,2],"hbmMask":[true,true,false,false],"uvaBacking":[0,0,1,2],"uvaNextSpare":3,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"StartAsyncSwap","state":{"hbmOwner":[1,2],"hbmSlotState":["dma_writing","clean"],"gpuPtrLoc":["uva","hbm","uva","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,false,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[3,1],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"CommitAsyncSwap","state":{"hbmOwner":[3,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["uva","hbm","hbm","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,true,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"StartAsyncSwap","state":{"hbmOwner":[3,2],"hbmSlotState":["dma_writing","clean"],"gpuPtrLoc":["uva","hbm","uva","uva"],"gpuPtrSlot":[3,2,1,2],"hbmMask":[false,true,false,false],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[4,1],"inWarmup":false,"evictUnbackedBug":false}}"#,
            r#"{"action":"CommitAsyncSwap","state":{"hbmOwner":[4,2],"hbmSlotState":["clean","clean"],"gpuPtrLoc":["uva","hbm","uva","hbm"],"gpuPtrSlot":[3,2,1,1],"hbmMask":[false,true,false,true],"uvaBacking":[3,0,1,2],"uvaNextSpare":4,"pendingSwap":[0,0],"inWarmup":false,"evictUnbackedBug":false}}"#,
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ExpertHotSwap.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ExpertHotSwap.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-expert-hot-swap-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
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

    #[test]
    fn everystate_conform_idle_warmup_trace() {
        use std::io::Write as _;

        // Verify post-boot deferred warmup + immediate incoming-request preemption + slot-0 reset
        // against `specs/IdleWarmup.tla` via `everystate conform`.
        let trace = vec![
            r#"{"state":{"warmupRemaining":3,"reqsSubmitted":0,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"StartWarmupTask","state":{"warmupRemaining":3,"reqsSubmitted":0,"waitingReqs":0,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"SubmitRequest","state":{"warmupRemaining":3,"reqsSubmitted":1,"waitingReqs":1,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"FinishWarmupTask","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":1,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"AdmitAndStepRequest","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":1,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"CompleteRequest","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"StartWarmupTask","state":{"warmupRemaining":2,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":true,"slot0Dirty":true,"preemptViolation":false,"dirtyServeViolation":false}}"#,
            r#"{"action":"FinishWarmupTask","state":{"warmupRemaining":1,"reqsSubmitted":1,"waitingReqs":0,"activeReqs":0,"inWarmup":false,"slot0Dirty":false,"preemptViolation":false,"dirtyServeViolation":false}}"#,
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/IdleWarmup.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/IdleWarmup.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-idle-warmup-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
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

    #[test]
    fn deferred_token_delivery_preserves_order_and_metrics() {
        let metrics = EngineMetrics::new();
        let (tx, rx) = flume::unbounded();
        let mut pending = vec![
            DeferredTokenSend {
                tx: tx.clone(),
                token_id: 101,
                itl_s: None,
            },
            DeferredTokenSend {
                tx,
                token_id: 202,
                itl_s: Some(0.002),
            },
        ];
        flush_deferred_sends(&mut pending, &metrics);
        assert_eq!(pending.len(), 0);
        match rx.try_recv().unwrap() {
            StreamEvent::Token { token_id: 101, .. } => {}
            other => panic!("expected token 101, got {other:?}"),
        }
        match rx.try_recv().unwrap() {
            StreamEvent::Token { token_id: 202, .. } => {}
            other => panic!("expected token 202, got {other:?}"),
        }
    }

    #[test]
    fn pld_greedy_verification_is_bit_exact_with_plain_greedy_decode() {
        // Deterministic oracle target model f(prefix) -> next greedy token.
        // Deliberately includes repeated code/JSON spans (high PLD acceptance),
        // partial-match edits (mid-draft rejection), and EOS termination.
        let target_stream: Vec<u32> = vec![
            10, 20, 30, 40, 50, 60, 70, 80, // initial span
            10, 20, 30, 40, 50, 60, 70, 80, // exact repeat (5/5 accept!)
            10, 20, 30, 40, 50, 99, 71, 81, // edited span (mismatch at 99!)
            20, 30, 40, 50, 60, ds41::EOS_TOKEN_ID, 999, // stops cleanly at EOS
        ];
        let prompt = vec![1, 2, 3, 4, 10, 20, 30, 40, 50, 60, 70, 80];
        let max_output = 64usize;

        // 1. Plain greedy decode reference.
        let mut plain_out = Vec::new();
        for &tok in &target_stream {
            plain_out.push(tok);
            if tok == ds41::EOS_TOKEN_ID || plain_out.len() >= max_output {
                break;
            }
        }

        // 2. PLD-accelerated greedy decode using SuffixDrafter + verify_greedy_draft_tokens.
        let mut sd = SuffixDrafter::from_prompt(&prompt);
        let mut pld_out = Vec::new();
        let mut cursor = 0usize;
        let mut pld_hits = 0usize;
        let mut pld_accepted_total = 0usize;
        while cursor < target_stream.len() && pld_out.len() < max_output {
            let max_emit = max_output - pld_out.len();
            let draft_match = sd.lookup(5);
            let (draft_slice, k) = match draft_match {
                Some(m) if max_emit >= 2 => {
                    pld_hits += 1;
                    let k = m.len.min(max_emit - 1);
                    (m.draft, k)
                }
                _ => ([0u32; 5], 0),
            };
            // Target model evaluates [tok_cur, draft[0..k]] and produces argmax at each position:
            // position 0 always matches `target_stream[cursor]`; position i+1 matches
            // `target_stream[cursor + i + 1]` iff all prior drafts `0..=i` matched!
            let mut target_preds = Vec::with_capacity(k + 1);
            target_preds.push(target_stream[cursor]);
            let mut prefix_ok = true;
            for i in 0..k {
                if prefix_ok && target_stream[cursor + i] == draft_slice[i] {
                    if cursor + i + 1 < target_stream.len() {
                        target_preds.push(target_stream[cursor + i + 1]);
                    } else {
                        target_preds.push(ds41::EOS_TOKEN_ID);
                    }
                } else {
                    prefix_ok = false;
                    // Divergent draft suffix can produce any garbage token; verifier MUST ignore it!
                    target_preds.push(777_777);
                }
            }
            let (emitted, n_acc) = verify_greedy_draft_tokens(
                &target_preds,
                &draft_slice[..k],
                max_emit,
                EosPolicy::StopOnEos,
            );
            pld_accepted_total += n_acc;
            let hit_eos = emitted.last() == Some(&ds41::EOS_TOKEN_ID);
            for &tok in &emitted {
                sd.push(tok);
                pld_out.push(tok);
            }
            cursor += emitted.len();
            if hit_eos {
                break;
            }
        }

        assert!(pld_hits > 0, "PLD must trigger on repeated spans");
        assert!(
            pld_accepted_total > 0,
            "PLD must accept repeated continuation tokens"
        );
        assert_eq!(
            pld_out, plain_out,
            "PLD greedy decode must be 100% bit-exact identical to plain greedy decode"
        );
    }

    #[test]
    fn dspark_sync_preserved_across_pld_to_dspark_transitions() {
        use crate::model::update_dspark_sync_after_step;

        // Synced slot stays synced across B=1 PLD (vlen=2,3,4,6), B=2..8 PLD (total_toks<=16),
        // and plain decode (b<=16), so switching back to DSpark never sees stale KV.
        let mut synced = true;
        for b in [1usize, 2, 3, 4, 6, 8, 12, 15, 16] {
            let prev = if synced {
                DsparkAvailability::Ready
            } else {
                DsparkAvailability::Unavailable
            };
            synced = update_dspark_sync_after_step(prev, b);
            assert!(
                synced,
                "synced slot must remain synced after overlapped seed at b={b}"
            );
        }

        // Batch > 16 (no overlapped Layer-39 seed) MUST clear sync so DSpark never reads stale KV.
        assert!(
            !update_dspark_sync_after_step(DsparkAvailability::Ready, 17),
            "batch > 16 without overlapped seed must invalidate slot_dspark_synced"
        );

        // Unsynced slot running PLD must NEVER falsely become synced.
        assert!(
            !update_dspark_sync_after_step(DsparkAvailability::Unavailable, 6),
            "unsynced slot must stay unsynced after a PLD step"
        );
    }

    #[test]
    fn dspark_k0_plain_fallback_priming_and_reengagement() {
        use crate::dspark_control::{B1DraftChoice, DsparkController, DsparkSamplingMode};

        let mut ctrl = DsparkController::new();
        let mut win = DsparkSlotWindowState::new();
        let mut pos = 512usize;
        // Cold prefill seeded the trailing 256-slot ring.
        win.on_prefill_chunk(512, 512);
        assert!(win.is_decode_ready(pos));
        assert_eq!(win.seeded_len(), crate::model::WINDOW_RING_CAP);

        // Drive acceptance to 0 with expensive speculative cost so controller picks Plain (k = 0).
        ctrl.observe_plain_step(2_000);
        for _ in 0..16 {
            ctrl.observe_dspark_step(5, 0, [0.05; 5], 5_000);
        }

        let mut saw_plain = false;
        let mut saw_reengaged_dspark = false;
        for _ in 0..200 {
            let avail = if win.is_decode_ready(pos) {
                DsparkAvailability::Ready
            } else {
                DsparkAvailability::Unavailable
            };
            assert_eq!(
                avail,
                DsparkAvailability::Ready,
                "k=0 plain fallback must preserve DSpark KV sync at pos={pos}"
            );
            match ctrl.choose_b1_strategy(DsparkSamplingMode::Greedy, 5, None, avail) {
                B1DraftChoice::Plain => {
                    saw_plain = true;
                    // Plain B=1 step still overlaps Layer-39 DSpark KV seeding on aux_stream.
                    win.on_decode_step(1, 1, DsparkAvailability::Ready);
                    pos += 1;
                    ctrl.observe_plain_step(2_000);
                }
                B1DraftChoice::Dspark { k } => {
                    if saw_plain {
                        saw_reengaged_dspark = true;
                        // High-acceptance regime resumes: verify full sync & ring coverage.
                        win.on_decode_step(k + 1, k + 1, DsparkAvailability::Ready);
                        pos += k + 1;
                        ctrl.observe_dspark_step(k, k, [0.95; 5], 3_000);
                        break;
                    }
                    win.on_decode_step(k + 1, 1, DsparkAvailability::Ready);
                    pos += 1;
                    ctrl.observe_dspark_step(k, 0, [0.05; 5], 5_000);
                }
                B1DraftChoice::Pld { .. } => unreachable!("no PLD hint passed"),
            }
        }
        assert!(saw_plain, "controller must fall back to k=0 Plain during 0-acceptance stretch");
        assert!(
            saw_reengaged_dspark,
            "controller must re-engage DSpark after k=0 plain fallback with unbroken KV sync"
        );
        assert!(win.is_decode_ready(pos));
        assert_eq!(win.seeded_len(), crate::model::WINDOW_RING_CAP);
    }

    #[test]
    fn dspark_window_flush_across_resumed_prefill_and_dynamic_prefix_save() {
        // 1. Dynamic shared_target arriving mid-prefill: [0..512) unseeded, then [512..600) seeded.
        //    Only 88 trailing tokens are valid in dsp.window_kv, so saving a 256-slot tail-ring
        //    mtp_window_kv snapshot at 600 MUST be refused!
        let mut win = DsparkSlotWindowState::new();
        let s0 = prefill_chunk_dspark_seeded_tail(0, 512, 2000, false, None, 40, true, true, 512, false);
        assert_eq!(s0, 0);
        win.on_prefill_chunk(512, s0);
        assert_eq!(win.seeded_len(), 0);
        let s1 = prefill_chunk_dspark_seeded_tail(
            512,
            88,
            2000,
            false,
            Some(600),
            40,
            true,
            true,
            512,
            false,
        );
        assert_eq!(s1, 88);
        win.on_prefill_chunk(88, s1);
        assert_eq!(win.seeded_len(), 88);
        assert!(
            !win.can_save_tail_snapshot(600),
            "must NOT save stale 256-slot mtp_window_kv when only 88 trailing tokens were seeded"
        );
        assert!(!win.can_capture_window_block(600));

        // 2. Partial-prefix WindowBlock restore (128 tokens valid) -> resumed prefill -> prefix save.
        win.reset();
        win.on_prefix_restore(128);
        assert!(win.is_decode_ready(1024));
        assert!(
            !win.can_save_tail_snapshot(1024),
            "128-token WindowBlock restore cannot immediately save a 256-slot tail snapshot"
        );
        // Resume prefill with 64 seeded tokens -> 192 contiguous (still < 256).
        win.on_prefill_chunk(64, 64);
        assert_eq!(win.seeded_len(), 192);
        assert!(win.can_capture_window_block(1088));
        assert!(!win.can_save_tail_snapshot(1088));
        // Resume prefill with 64 more seeded tokens -> 256 contiguous (full tail ring valid!).
        win.on_prefill_chunk(64, 64);
        assert_eq!(win.seeded_len(), 256);
        assert!(win.can_save_tail_snapshot(1152));

        // 3. Unseeded intermediate chunk after restore resets contiguous tail coverage to 0.
        win.on_prefill_chunk(512, 0);
        assert_eq!(win.seeded_len(), 0);
        assert!(!win.is_decode_ready(1664));
        assert!(!win.can_save_tail_snapshot(1664));

        // 4. Batch > 16 decode invalidates sync; batch <= 16 keeps sync.
        win.on_prefix_restore(256);
        win.on_decode_step(16, 1, DsparkAvailability::Ready);
        assert!(win.is_decode_ready(1665));
        win.on_decode_step(17, 1, DsparkAvailability::Ready);
        assert!(!win.is_decode_ready(1666));
    }

    #[test]
    fn mixed_constrained_and_unconstrained_decode_plan_partitioning() {
        use DecodeConstraintMode::{Constrained, Unconstrained};
        use DsparkAvailability::{Ready, Unavailable};
        use PldDecodeState::{GreedyMatch, GreedyNoMatch, NonGreedy};
        let mk = |active_idx, seq_slot, constraint_mode, dspark_sync, pld_state| DecodeCandidate {
            active_idx,
            seq_slot,
            constraint_mode,
            bounds_ok: true,
            dspark_sync,
            pld_state,
        };

        // 1. Mixed 1 unconstrained + 1 constrained with synced DSpark -> B=1 DSpark + same-turn mask.
        let plan = plan_decode_batch(
            &[
                mk(0, 10, Constrained, Ready, GreedyNoMatch),
                mk(1, 20, Unconstrained, Ready, NonGreedy),
            ],
            16,
            Ready,
        );
        assert_eq!(
            plan.speculative_mode,
            Some(UnconstrainedSpecMode::SingleStream),
            "unconstrained peer must dispatch to B=1 DSpark even with a constrained peer"
        );
        assert_eq!(plan.speculative_indices, vec![1], "only unconstrained idx runs DSpark");
        assert_eq!(plan.plain_slots, vec![10], "constrained slot runs in the same turn");

        // 2. Mixed 3 unconstrained + 2 constrained with PLD-only -> Batched PLD + masked decode.
        let plan_pld = plan_decode_batch(
            &[
                mk(0, 1, Unconstrained, Unavailable, GreedyMatch),
                mk(1, 2, Constrained, Unavailable, GreedyNoMatch),
                mk(2, 3, Unconstrained, Unavailable, GreedyNoMatch),
                mk(3, 4, Constrained, Unavailable, NonGreedy),
                mk(4, 5, Unconstrained, Unavailable, GreedyNoMatch),
            ],
            16,
            Unavailable,
        );
        assert_eq!(
            plan_pld.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "3 greedy unconstrained peers with a PLD hit must dispatch to Batched PLD"
        );
        assert_eq!(plan_pld.speculative_indices, vec![0, 2, 4]);
        assert_eq!(plan_pld.plain_slots, vec![2, 4]);

        // 3. Mixed batch where unconstrained peers are ineligible -> single coalesced plain pass.
        let plan_coal = plan_decode_batch(
            &[
                mk(0, 1, Constrained, Unavailable, GreedyNoMatch),
                mk(1, 2, Unconstrained, Unavailable, NonGreedy),
            ],
            16,
            Ready,
        );
        assert_eq!(plan_coal.speculative_mode, None, "ineligible peer must coalesce");
        assert!(plan_coal.speculative_indices.is_empty());
        assert_eq!(plan_coal.plain_slots, vec![1, 2]);
    }

    #[test]
    fn mixed_decode_coexistence_retire_and_zero_starvation() {
        struct SimStream {
            seq_slot: usize,
            constraint: Option<crate::structured::StructuredConstraint>,
            steps: usize,
            retire_after: usize,
        }
        let mut words: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        let eos_id = u32::try_from(words.len()).expect("synthetic vocab fits in u32");
        words.push(b"<|eos|>".to_vec());
        let vocab_size = u32::try_from(words.len()).expect("synthetic vocab fits in u32");
        let env: toktrie::TokEnv = Arc::new(toktrie::ApproximateTokEnv::new(toktrie::TokTrie::from(
            &toktrie::TokRxInfo::new(vocab_size, eos_id),
            &words,
        )));
        let factory = crate::structured::StructuredFactory::from_tok_env(&env, None)
            .expect("synthetic StructuredFactory");
        let schema = ds_frontend::StructuredOutputSpec::JsonSchema(serde_json::json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        }));
        let constrained_fsm = factory
            .build_constraint(&schema, crate::structured::ThinkingMode::Disabled)
            .expect("compile constraint");

        let mut sim_active = vec![
            SimStream { seq_slot: 100, constraint: None, steps: 0, retire_after: 1 },
            SimStream { seq_slot: 200, constraint: Some(constrained_fsm), steps: 0, retire_after: 4 },
            SimStream { seq_slot: 300, constraint: None, steps: 0, retire_after: 3 },
        ];
        let (mut constrained_masked_total, mut unconstrained_dspark_total) = (0usize, 0usize);

        for _turn in 0..3 {
            let cands: Vec<DecodeCandidate> = sim_active
                .iter()
                .enumerate()
                .map(|(i, s)| DecodeCandidate {
                    active_idx: i,
                    seq_slot: s.seq_slot,
                    constraint_mode: if s.constraint.is_some() {
                        DecodeConstraintMode::Constrained
                    } else {
                        DecodeConstraintMode::Unconstrained
                    },
                    bounds_ok: true,
                    dspark_sync: DsparkAvailability::Ready,
                    pld_state: PldDecodeState::GreedyNoMatch,
                })
                .collect();
            let p = plan_decode_batch(&cands, 16, DsparkAvailability::Ready);
            assert!(p.speculative_mode.is_some(), "unconstrained peers run DSpark");
            for &idx in p.speculative_indices.iter().rev() {
                sim_active[idx].steps += 1;
                unconstrained_dspark_total += 1;
                if sim_active[idx].steps >= sim_active[idx].retire_after {
                    sim_active.swap_remove(idx);
                }
            }
            let plain_idxs: Vec<usize> = sim_active
                .iter()
                .enumerate()
                .filter(|(_, s)| p.plain_slots.contains(&s.seq_slot))
                .map(|(i, _)| i)
                .collect();
            assert_eq!(plain_idxs.len(), 1, "constrained stream survives swap_remove");
            for idx in plain_idxs.into_iter().rev() {
                let c = sim_active[idx].constraint.as_mut().expect("constrained FSM");
                let mask = c.compute_mask().expect("mask").expect("active bitmask");
                let tok = mask
                    .iter()
                    .enumerate()
                    .find_map(|(wi, &w)| {
                        (w != 0).then(|| {
                            u32::try_from(wi * 32 + usize::try_from(w.trailing_zeros()).expect("tz"))
                                .expect("tok fits u32")
                        })
                    })
                    .expect("at least one allowed token");
                c.on_token(tok).expect("advance FSM");
                sim_active[idx].steps += 1;
                constrained_masked_total += 1;
            }
        }
        assert_eq!(constrained_masked_total, 3, "zero starvation on constrained stream");
        assert_eq!(unconstrained_dspark_total, 4, "unconstrained peers ran DSpark every turn");
    }

    #[test]
    fn suppression_only_stream_coexists_with_unconstrained_dspark_peers() {
        // A stream with `logit_bias: -100` suppression ONLY (no `llguidance`) must be classified
        // as `DecodeConstraintMode::Constrained` so it runs the exact masked decode path while
        // unconstrained batch peers continue running DSpark / PLD at full speed.
        let sup_mask = crate::structured::build_suppression_mask(&[42, 100]);
        let empty_mask = crate::structured::build_suppression_mask(&[]);
        assert!(sup_mask.is_some(), "non-empty suppression builds static mask");
        assert!(empty_mask.is_none(), "empty suppression builds no mask");

        let mk_cand = |active_idx, seq_slot, has_sup: bool| DecodeCandidate {
            active_idx,
            seq_slot,
            constraint_mode: if has_sup {
                DecodeConstraintMode::Constrained
            } else {
                DecodeConstraintMode::Unconstrained
            },
            bounds_ok: true,
            dspark_sync: DsparkAvailability::Ready,
            pld_state: PldDecodeState::GreedyNoMatch,
        };

        // Mixed B=3 batch: 2 unconstrained peers + 1 suppression-only stream.
        let plan = plan_decode_batch(
            &[
                mk_cand(0, 10, false),
                mk_cand(1, 20, true),
                mk_cand(2, 30, false),
            ],
            16,
            DsparkAvailability::Ready,
        );
        assert_eq!(
            plan.speculative_mode,
            Some(UnconstrainedSpecMode::Batched),
            "unconstrained peers must keep running batched DSpark"
        );
        assert_eq!(
            plan.speculative_indices,
            vec![0, 2],
            "only unconstrained peers enter DSpark speculative batch"
        );
        assert_eq!(
            plan.plain_slots,
            vec![20],
            "suppression-only stream routes to exact masked plain decode"
        );

        // Mixed B=2 batch: 1 unconstrained peer + 1 suppression-only stream -> SingleStream DSpark!
        let plan_b2 = plan_decode_batch(
            &[mk_cand(0, 10, true), mk_cand(1, 20, false)],
            16,
            DsparkAvailability::Ready,
        );
        assert_eq!(
            plan_b2.speculative_mode,
            Some(UnconstrainedSpecMode::SingleStream),
            "single unconstrained peer runs SingleStream DSpark alongside suppressed stream"
        );
        assert_eq!(plan_b2.speculative_indices, vec![1]);
        assert_eq!(plan_b2.plain_slots, vec![10]);
    }

    #[test]
    fn mock_engine_never_emits_suppressed_tokens() {
        let engine = EngineHandle::spawn(EngineMode::Mock, &PathBuf::new(), 2, None)
            .expect("spawn Mock engine");

        // Without a tokenizer, Mock assigns token_id = 100 to scripted chunks.
        // Suppressing 100 must guarantee token 100 is never emitted.
        let rx_blocked = engine
            .submit(GenerationRequest {
                request_id: "sup-blocked".to_string(),
                prompt_tokens: vec![1, 2, 3],
                max_output_tokens: 16,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),
                structured_output: None,
                cache_salt: None,
                suppressed_tokens: vec![100],
            })
            .expect("submit suppressed request");

        let mut emitted_blocked = Vec::new();
        while let Ok(ev) = rx_blocked.recv() {
            match ev {
                StreamEvent::Token { token_id, .. } => emitted_blocked.push(token_id),
                StreamEvent::Finished { .. } | StreamEvent::Error(_) => break,
                StreamEvent::PromptStats { .. } => {}
            }
        }
        assert!(
            !emitted_blocked.contains(&100),
            "suppressed token 100 must never be emitted (got {emitted_blocked:?})"
        );

        // Suppressing an unrelated token ID (999) allows Mock tokens (100) through normally.
        let rx_allowed = engine
            .submit(GenerationRequest {
                request_id: "sup-allowed".to_string(),
                prompt_tokens: vec![1, 2, 3],
                max_output_tokens: 4,
                temperature: 0.0,
                top_p: 1.0,
                seed: None,
                ignore_eos: false,
                has_tools: false,
                thinking_enabled: false,
                images: Vec::new(),
                structured_output: None,
                cache_salt: None,
                suppressed_tokens: vec![999],
            })
            .expect("submit unrelated suppression request");

        let mut emitted_allowed = Vec::new();
        while let Ok(ev) = rx_allowed.recv() {
            match ev {
                StreamEvent::Token { token_id, .. } => emitted_allowed.push(token_id),
                StreamEvent::Finished { .. } | StreamEvent::Error(_) => break,
                StreamEvent::PromptStats { .. } => {}
            }
        }
        assert!(
            !emitted_allowed.is_empty(),
            "unrelated suppression must not block allowed tokens"
        );
        assert!(
            !emitted_allowed.contains(&999),
            "suppressed token 999 must never be emitted"
        );
    }
}
