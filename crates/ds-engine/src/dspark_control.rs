//! Online calibrated, cost-aware adaptive `DSpark`-5 speculative decoding controller.
//!
//! Inspired by Magnitude's `draft_control.rs` and specialized for GB300 SM103 `DSpark`-5:
//! - **Monotonic confidence calibration (`ConfidenceCalibrator`)**: maps raw
//!   `mtp.2.confidence_head` probabilities through 8 equal bins per depth `0..5` using
//!   pool-adjacent-violators smoothing so noisy low-confidence bins never outrank higher ones.
//! - **Robust step-cost tracking (`CostWindow` + `DriftDetector`)**: 3-sample inline median
//!   protected by a Huber-clamped two-sided Page-Hinkley / Welford drift detector so a single
//!   OS/UVA stall never poisons the cost table while real regime shifts (warmup or context
//!   growth) re-adapt quickly.
//! - **Throughput-maximizing width selection (`DsparkController`)**: picks the legal draft
//!   width `k` maximizing `E[committed_tokens(k)] / cost_us(k)` with a 1% exploration budget
//!   (`LOOK_SHARE`) so the controller never gets stuck at plain decode (`k = 0`) when the model
//!   transitions from high-entropy `<think>` reasoning into high-acceptance code output.

use crate::nums::{size_f64, wide_f64};

/// Number of `DSpark`-5 draft depths (`0..5`).
pub const DSPARK_MAX_K: usize = 5;

/// Legal graphed `DSpark` widths for single-stream greedy decode (`0` = plain B=1 decode).
pub const GREEDY_WIDTHS: [usize; 5] = [0, 1, 2, 3, 5];

/// Legal graphed `DSpark` widths for single-stream stochastic decode (`0` = plain B=1,
/// `5` = fused `verify_prob_graph_b6`).
pub const STOCHASTIC_WIDTHS: [usize; 2] = [0, 5];

/// Equal confidence bins across `[0.0, 1.0]`.
const CONF_BINS: usize = 8;

/// Fast EMA weight for current-stretch per-depth conditional acceptance (tracks `<think>` -> code).
const FAST_ALPHA: f64 = 0.25;

/// Slow EMA weight for load-wide usual acceptance prior.
const USUAL_ALPHA: f64 = 1.0 / 32.0;

/// Calibration bin EMA weight (~256 samples full turnover across 8 bins).
const CALIB_ALPHA: f64 = 1.0 / 64.0;

/// Inline sample window for median step latency (immune to single-sample spikes).
const COST_SAMPLES: usize = 3;

/// Share of decode time dedicated to periodic wider-width / plain-reference looks (1%).
const LOOK_SHARE: f64 = 0.01;

/// Sampling regime for single-stream `DSpark` width selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "single-stream DSpark has exactly two execution graphs: greedy and stochastic"
)]
pub enum DsparkSamplingMode {
    /// Greedy decode (`temperature <= 1e-4`), supporting graphed `k in {0, 1, 2, 3, 5}`.
    Greedy,
    /// Probabilistic decode (`temperature > 1e-4`), supporting plain `k = 0` or fused `k = 5`.
    Stochastic,
}

/// Whether `DSpark`-5 GPU drafting is loaded and KV-synced for the current stream(s).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "DSpark GPU draft availability is a binary hardware/KV-sync state"
)]
pub enum DsparkAvailability {
    /// `DSpark`-5 is loaded and its sliding-window KV is synced.
    Ready,
    /// `DSpark`-5 is absent or its sliding-window KV is not synced.
    Unavailable,
}

/// Summary of an available CPU suffix / prompt-lookup match for controller competition.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PldMatchHint {
    /// Matched suffix n-gram length (`3` or `4`).
    pub ngram_len: usize,
    /// Number of continuation draft tokens available (`1..=DSPARK_MAX_K`).
    pub draft_len: usize,
}

/// Single-stream decode strategy chosen by [`DsparkController::choose_b1_strategy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "single-stream decode has exactly three execution paths: plain AR, DSpark GPU draft, or CPU PLD"
)]
pub enum B1DraftChoice {
    /// Plain `B = 1` autoregressive decode (`k = 0`).
    Plain,
    /// `DSpark`-5 GPU speculative draft + verify with width `k in {1, 2, 3, 5}`.
    Dspark {
        /// Number of GPU draft tokens to verify.
        k: usize,
    },
    /// Zero-GPU-cost CPU Prompt-Lookup / Suffix draft + verify with width `k in {1, 2, 3, 5}`.
    Pld {
        /// Number of CPU suffix draft tokens to verify.
        k: usize,
    },
}

/// Batched `B in 2..=8` decode strategy chosen by [`DsparkController::choose_batch_strategy`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "batched B=2..=8 decode has exactly three execution paths: plain AR, DSpark GPU draft, or CPU PLD"
)]
pub enum BatchDraftChoice {
    /// Plain batched autoregressive decode (`1` token per stream).
    Plain,
    /// Batched `DSpark`-5 GPU draft + confidence-scheduled varlen verify.
    Dspark,
    /// Zero-GPU-cost CPU PLD varlen verify (`verify_lens[s] = 1 + k_s`, `draft_us = 0`).
    Pld {
        /// Per-stream verify lengths (`1..=6`), summing to `<= total_budget`.
        verify_lens: Vec<usize>,
    },
}

/// Per-n-gram-length conditional acceptance tracker for CPU PLD (`3`-gram vs `4`-gram).
#[derive(Debug, Clone, Copy)]
struct PldBucket {
    fast_mean: [f64; DSPARK_MAX_K],
    fast_weight: [f64; DSPARK_MAX_K],
}

impl PldBucket {
    const fn new(priors: [f64; DSPARK_MAX_K]) -> Self {
        Self {
            fast_mean: priors,
            fast_weight: [0.0; DSPARK_MAX_K],
        }
    }

    fn observe(&mut self, verified_k: usize, n_accepted: usize) {
        let k = verified_k.min(DSPARK_MAX_K);
        let acc = n_accepted.min(k);
        let reached = (acc + 1).min(k);
        for d in 0..reached {
            let hit = if d < acc { 1.0 } else { 0.0 };
            let alpha = if self.fast_weight[d] < 4.0 {
                self.fast_weight[d] += 1.0;
                1.0 / self.fast_weight[d]
            } else {
                FAST_ALPHA
            };
            self.fast_mean[d] += alpha * (hit - self.fast_mean[d]);
        }
    }

    fn expected_committed_tokens(&self, k: usize) -> f64 {
        let mut expected = 1.0f64;
        let mut cum = 1.0f64;
        for &p in self.fast_mean.iter().take(k.min(DSPARK_MAX_K)) {
            cum *= p.clamp(0.0, 1.0);
            expected += cum;
        }
        expected
    }
}

/// Maximum batch size tracked by `DsparkController` for batched `B = 2..=8` competition.
const MAX_TRACKED_BATCH: usize = 8;

/// Whether a reached draft token at depth `d` was accepted or rejected by the target model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DraftOutcome {
    Rejected,
    Accepted,
}

impl DraftOutcome {
    #[inline]
    const fn as_f64(self) -> f64 {
        match self {
            Self::Accepted => 1.0,
            Self::Rejected => 0.0,
        }
    }
}

/// Narrow a calibrated `[0.0, 1.0]` probability from `f64` to `f32`.
#[inline]
#[expect(
    clippy::cast_possible_truncation,
    reason = "calibrated probability is clamped to [0.0, 1.0], where f64 -> f32 only rounds mantissa bits"
)]
#[expect(
    clippy::as_conversions,
    reason = "clamped [0.0, 1.0] probability narrowing has no safe From impl in std"
)]
fn prob_f32(p: f64) -> f32 {
    p.clamp(0.0, 1.0) as f32
}

/// Map a finite clamped `[0.0, 1.0]` confidence to one of `CONF_BINS` equal bins.
#[inline]
fn conf_bin_index(conf: f32) -> usize {
    if !conf.is_finite() {
        return 0;
    }
    let clamped = conf.clamp(0.0, 1.0);
    // Avoid float->int cast: compare against exact dyadic bin edges `k / 8.0`.
    let mut bin = 0usize;
    for edge in [0.125f32, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875] {
        if clamped >= edge {
            bin += 1;
        }
    }
    bin
}

/// Huber-clamped two-sided Page-Hinkley / Welford drift detector on step durations.
#[derive(Debug, Clone, Copy, Default)]
struct DriftDetector {
    count: u64,
    mean: f64,
    m2: f64,
    ph_pos: f64,
    ph_neg: f64,
}

impl DriftDetector {
    /// Feed a new duration sample (microseconds). Returns `true` if a statistically significant
    /// regime shift occurred and the caller should reset its median window to the new regime.
    fn observe(&mut self, value: f64) -> bool {
        if !value.is_finite() || value <= 0.0 {
            return false;
        }
        if self.count < 2 {
            self.push_welford(value);
            return false;
        }
        let prev_mean = self.mean;
        let variance = (self.m2 / wide_f64(self.count - 1)).max(1.0);
        let sigma = variance.sqrt().max(prev_mean * 0.05).max(1.0);
        let z_raw = (value - prev_mean) / sigma;

        // Immediate downward reset on a genuine >2.5x cold-to-warm cliff.
        if value < prev_mean * 0.4 && z_raw < -3.0 {
            self.reset_to(value);
            return true;
        }

        let z = z_raw.clamp(-3.0, 3.0);
        self.ph_pos = (self.ph_pos + z - 0.5).max(0.0);
        self.ph_neg = (self.ph_neg - z - 0.5).max(0.0);
        if self.ph_pos >= 4.0 || self.ph_neg >= 4.0 {
            self.reset_to(value);
            return true;
        }
        // Huber-clamp single-sample outliers before updating Welford statistics so one
        // OS/UVA stall cannot inflate `sigma` and blind subsequent regime-cliff detection.
        self.push_welford(prev_mean + z * sigma);
        false
    }

    fn push_welford(&mut self, value: f64) {
        self.count = self.count.saturating_add(1);
        let delta = value - self.mean;
        self.mean += delta / wide_f64(self.count);
        let delta2 = value - self.mean;
        self.m2 += delta * delta2;
    }

    fn reset_to(&mut self, value: f64) {
        self.count = 1;
        self.mean = value;
        self.m2 = 0.0;
        self.ph_pos = 0.0;
        self.ph_neg = 0.0;
    }
}

/// Inline 3-sample median duration tracker (zero heap allocations).
#[derive(Debug, Clone, Copy, Default)]
struct CostWindow {
    samples: [f64; COST_SAMPLES],
    len: usize,
    cursor: usize,
    drift: DriftDetector,
}

impl CostWindow {
    fn record(&mut self, us: f64) {
        if !us.is_finite() || us <= 0.0 {
            return;
        }
        if self.drift.observe(us) {
            self.samples[0] = us;
            self.len = 1;
            self.cursor = 1 % COST_SAMPLES;
            return;
        }
        if self.len < COST_SAMPLES {
            self.samples[self.len] = us;
            self.len += 1;
            self.cursor = self.len % COST_SAMPLES;
        } else {
            self.samples[self.cursor] = us;
            self.cursor = (self.cursor + 1) % COST_SAMPLES;
        }
    }

    #[must_use]
    fn median(&self) -> Option<f64> {
        match self.len {
            0 => None,
            1 => Some(self.samples[0]),
            2 => Some(self.samples[0].min(self.samples[1])),
            _ => {
                let mut v = self.samples;
                v.sort_by(f64::total_cmp);
                Some(v[1])
            }
        }
    }
}

/// Per-depth online monotonic confidence calibrator (`8` bins over `[0.0, 1.0]`).
#[derive(Debug, Clone, Copy)]
struct DepthCalibrator {
    bin_accepted: [f64; CONF_BINS],
    bin_reached: [f64; CONF_BINS],
    fast_mean: f64,
    usual_mean: f64,
    fast_weight: f64,
    usual_weight: f64,
}

impl DepthCalibrator {
    const fn new(prior: f64) -> Self {
        Self {
            bin_accepted: [0.0; CONF_BINS],
            bin_reached: [0.0; CONF_BINS],
            fast_mean: prior,
            usual_mean: prior,
            fast_weight: 0.0,
            usual_weight: 0.0,
        }
    }

    #[inline]
    fn bin_of(conf: f32) -> usize {
        conf_bin_index(conf)
    }

    fn observe(&mut self, raw_conf: f32, outcome: DraftOutcome) {
        let hit = outcome.as_f64();
        let b = Self::bin_of(raw_conf);
        self.bin_accepted[b] = self.bin_accepted[b] * (1.0 - CALIB_ALPHA) + hit * CALIB_ALPHA;
        self.bin_reached[b] = self.bin_reached[b] * (1.0 - CALIB_ALPHA) + CALIB_ALPHA;

        // Warm-up exact mean until EMA steady-state weight is reached.
        let alpha_fast = if self.fast_weight < 4.0 {
            self.fast_weight += 1.0;
            1.0 / self.fast_weight
        } else {
            FAST_ALPHA
        };
        self.fast_mean += alpha_fast * (hit - self.fast_mean);

        let alpha_usual = if self.usual_weight < 32.0 {
            self.usual_weight += 1.0;
            1.0 / self.usual_weight
        } else {
            USUAL_ALPHA
        };
        self.usual_mean += alpha_usual * (hit - self.usual_mean);
    }

    /// Pool-adjacent-violators monotonic probability table across all 8 bins.
    ///
    /// Prior weight `PRIOR_W` blends empirical bin hits smoothly from each bin's midpoint
    /// so step 1 preserves raw confidence with zero cold-start distortion.
    fn monotonic_bin_probs(&self) -> [f64; CONF_BINS] {
        const PRIOR_W: f64 = CALIB_ALPHA * 4.0;
        let mut block_num = [0.0f64; CONF_BINS];
        let mut block_den = [0.0f64; CONF_BINS];
        let mut block_end = [0usize; CONF_BINS];
        let mut n_blocks = 0usize;

        for b in 0..CONF_BINS {
            let midpoint = (size_f64(b) + 0.5) / size_f64(CONF_BINS);
            let num = self.bin_accepted[b] + PRIOR_W * midpoint;
            let den = self.bin_reached[b] + PRIOR_W;
            block_num[n_blocks] = num;
            block_den[n_blocks] = den;
            block_end[n_blocks] = b;
            n_blocks += 1;

            // Merge backward whenever monotonicity is violated.
            while n_blocks >= 2 {
                let prev = n_blocks - 2;
                let curr = n_blocks - 1;
                if block_num[prev] * block_den[curr] > block_num[curr] * block_den[prev] {
                    block_num[prev] += block_num[curr];
                    block_den[prev] += block_den[curr];
                    block_end[prev] = block_end[curr];
                    n_blocks -= 1;
                } else {
                    break;
                }
            }
        }

        let mut probs = [0.0f64; CONF_BINS];
        let mut start = 0usize;
        for blk in 0..n_blocks {
            let p = (block_num[blk] / block_den[blk].max(1e-9)).clamp(0.0, 1.0);
            for slot in &mut probs[start..=block_end[blk]] {
                *slot = p;
            }
            start = block_end[blk] + 1;
        }
        probs
    }

    #[must_use]
    fn calibrate(&self, raw_conf: f32) -> f32 {
        if !raw_conf.is_finite() {
            return 0.0;
        }
        let clamped = raw_conf.clamp(0.0, 1.0);
        let b = Self::bin_of(clamped);
        let empirical_w = self.bin_reached[b];
        if empirical_w < 1e-6 {
            return clamped;
        }
        let mono = self.monotonic_bin_probs()[b];
        // Blend smoothly between exact raw_conf and monotonic bin probability by observed weight.
        let blend = (empirical_w / (empirical_w + CALIB_ALPHA * 4.0)).clamp(0.0, 1.0);
        let out = (1.0 - blend) * f64::from(clamped) + blend * mono;
        prob_f32(out)
    }
}

/// Adaptive `DSpark`-5 width controller, CPU PLD competitor & online confidence calibrator.
#[derive(Debug, Clone)]
pub struct DsparkController {
    depths: [DepthCalibrator; DSPARK_MAX_K],
    /// Cost windows indexed by width `k in 0..=5` (`0` = plain B=1 decode, `1..=5` = `DSpark` total).
    costs_us: [CostWindow; DSPARK_MAX_K + 1],
    /// CPU PLD per-n-gram conditional acceptance buckets (`[0]` = 3-gram, `[1]` = 4-gram).
    pld_buckets: [PldBucket; 2],
    /// CPU PLD B=1 verify-only step costs (`draft_us = 0`), indexed by `k in 0..=5`.
    pld_costs_us: [CostWindow; DSPARK_MAX_K + 1],
    /// Batched `DSpark` total step costs (`draft_us + verify_us`), indexed by `nb in 0..=8`.
    batch_dspark_costs_us: [CostWindow; MAX_TRACKED_BATCH + 1],
    /// Batched CPU PLD verify-only step costs (`draft_us = 0`), indexed by `nb in 0..=8`.
    batch_pld_costs_us: [CostWindow; MAX_TRACKED_BATCH + 1],
    /// Accumulated look budget (microseconds) funded by `LOOK_SHARE` of decode time.
    look_budget_us: f64,
    /// Rounds elapsed since the last plain `k = 0` reference observation.
    rounds_since_plain: u64,
    /// Total observed decode rounds.
    total_rounds: u64,
    /// Total rounds where controller selected narrower than max width (`k < 5`).
    adapted_narrow_rounds: u64,
    /// Total B=1 rounds served by zero-GPU-cost CPU PLD.
    pld_rounds: u64,
    /// Total batched `B=2..=8` rounds served by zero-GPU-cost CPU PLD.
    pld_batch_rounds: u64,
}

impl Default for DsparkController {
    fn default() -> Self {
        Self::new()
    }
}

impl DsparkController {
    const EMPTY_COST: CostWindow = CostWindow {
        samples: [0.0; COST_SAMPLES],
        len: 0,
        cursor: 0,
        drift: DriftDetector {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            ph_pos: 0.0,
            ph_neg: 0.0,
        },
    };

    /// Create a fresh controller with optimistic GB300 `DSpark`-5 & PLD priors (so cold-start
    /// begins at full `k = 5`, lets 4-gram PLD compete immediately on repeated spans, and adapts
    /// rapidly once real measured acceptance + cost arrive).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            depths: [
                DepthCalibrator::new(0.85),
                DepthCalibrator::new(0.80),
                DepthCalibrator::new(0.75),
                DepthCalibrator::new(0.70),
                DepthCalibrator::new(0.65),
            ],
            costs_us: [Self::EMPTY_COST; DSPARK_MAX_K + 1],
            pld_buckets: [
                // 3-gram fallback prior (conservative until proven)
                PldBucket::new([0.65, 0.60, 0.55, 0.50, 0.45]),
                // 4-gram match prior (strong signal on repeated code/JSON/edit spans)
                PldBucket::new([0.82, 0.78, 0.74, 0.70, 0.65]),
            ],
            pld_costs_us: [Self::EMPTY_COST; DSPARK_MAX_K + 1],
            batch_dspark_costs_us: [Self::EMPTY_COST; MAX_TRACKED_BATCH + 1],
            batch_pld_costs_us: [Self::EMPTY_COST; MAX_TRACKED_BATCH + 1],
            look_budget_us: 0.0,
            rounds_since_plain: 0,
            total_rounds: 0,
            adapted_narrow_rounds: 0,
            pld_rounds: 0,
            pld_batch_rounds: 0,
        }
    }

    #[inline]
    const fn pld_bucket_idx(ngram_len: usize) -> usize {
        if ngram_len >= 4 { 1 } else { 0 }
    }

    /// Expected committed tokens (`1 + sum_{j=0..k-1} prod_{m=0..j} p_m`) for a CPU PLD match
    /// of n-gram length `ngram_len` (`3` or `4`) and verified draft width `k`.
    #[must_use]
    pub fn expected_pld_committed_tokens(&self, ngram_len: usize, k: usize) -> f64 {
        self.pld_buckets[Self::pld_bucket_idx(ngram_len)].expected_committed_tokens(k)
    }

    /// Estimated B=1 CPU PLD step duration in microseconds (`draft_us = 0`, verify-only).
    #[must_use]
    pub fn estimated_pld_cost_us(&self, k: usize) -> f64 {
        let k_clamped = k.min(DSPARK_MAX_K);
        if k_clamped == 0 {
            return self.estimated_cost_us(0);
        }
        if let Some(med) = self.pld_costs_us[k_clamped].median() {
            return med;
        }
        // Anchor relative to measured plain B=1 (verify B=2..6 is memory-BW bound, close to B=1).
        if let Some(c0) = self.costs_us[0].median() {
            let mult = match k_clamped {
                1 => 1.02,
                2 => 1.04,
                3 => 1.06,
                4 => 1.08,
                _ => 1.10,
            };
            return (c0 * mult).max(1.0);
        }
        // Or anchor relative to measured DSpark k=5 (subtracting ~1.8 ms GPU draft overhead).
        if let Some(c5) = self.costs_us[5].median() {
            let mult = match k_clamped {
                1 => 0.80,
                2 => 0.81,
                3 => 0.82,
                4 => 0.83,
                _ => 0.84,
            };
            return (c5 * mult).max(1.0);
        }
        match k_clamped {
            1 => 8_350.0,
            2 => 8_500.0,
            3 => 8_650.0,
            4 => 8_800.0,
            _ => 8_950.0,
        }
    }

    /// Estimated batched `B = 2..=8` `DSpark` step cost (`draft_us + verify_us`) in microseconds.
    #[must_use]
    pub fn estimated_batch_dspark_cost_us(&self, nb: usize) -> f64 {
        let b = nb.clamp(2, MAX_TRACKED_BATCH);
        if let Some(med) = self.batch_dspark_costs_us[b].median() {
            return med;
        }
        if let Some(pld_med) = self.batch_pld_costs_us[b].median() {
            return pld_med + 1_850.0;
        }
        // Conservative GB300 baseline: verify ~9.2 ms + 250 us/stream + ~1.85 ms batched draft.
        11_050.0 + 250.0 * size_f64(b)
    }

    /// Estimated batched `B = 2..=8` CPU PLD step cost (`draft_us = 0`, verify-only) in microseconds.
    #[must_use]
    pub fn estimated_batch_pld_cost_us(&self, nb: usize) -> f64 {
        let b = nb.clamp(2, MAX_TRACKED_BATCH);
        if let Some(med) = self.batch_pld_costs_us[b].median() {
            return med;
        }
        if let Some(dsp_med) = self.batch_dspark_costs_us[b].median() {
            return (dsp_med - 1_850.0).max(dsp_med * 0.78).max(1.0);
        }
        9_200.0 + 250.0 * size_f64(b)
    }

    /// Expected committed tokens (`1 + sum_{j=0..k-1} prod_{m=0..j} p_m`) at width `k`
    /// under the current stretch's fast conditional acceptance means.
    #[must_use]
    pub fn expected_committed_tokens(&self, k: usize) -> f64 {
        let mut expected = 1.0f64;
        let mut cum = 1.0f64;
        for depth in self.depths.iter().take(k.min(DSPARK_MAX_K)) {
            cum *= depth.fast_mean.clamp(0.0, 1.0);
            expected += cum;
        }
        expected
    }

    /// Estimated step duration (microseconds) for width `k` from measured medians, falling back
    /// to a conservative GB300 cost model (plain B=1 ≈ 8.2 ms, `DSpark` draft ≈ 1.8 ms + verify)
    /// when a width has not yet been directly measured.
    #[must_use]
    pub fn estimated_cost_us(&self, k: usize) -> f64 {
        let k_clamped = k.min(DSPARK_MAX_K);
        if let Some(med) = self.costs_us[k_clamped].median() {
            return med;
        }
        // Anchor fallback relative to measured k=5 or k=0 if available.
        if let Some(c5) = self.costs_us[5].median() {
            return match k_clamped {
                0 => (c5 * 0.78).max(1.0),
                1 => (c5 * 0.90).max(1.0),
                2 => (c5 * 0.93).max(1.0),
                3 => (c5 * 0.96).max(1.0),
                _ => c5,
            };
        }
        if let Some(c0) = self.costs_us[0].median() {
            return match k_clamped {
                0 => c0,
                1 => c0 * 1.15,
                2 => c0 * 1.19,
                3 => c0 * 1.23,
                _ => c0 * 1.28,
            };
        }
        match k_clamped {
            0 => 8_200.0,
            1 => 9_400.0,
            2 => 9_800.0,
            3 => 10_100.0,
            _ => 10_500.0,
        }
    }

    /// Choose the single-stream draft width `k` (`0` = plain B=1 decode, or `1/2/3/5` `DSpark`)
    /// maximizing committed tokens per second, subject to `max_extra` (remaining output/context
    /// budget) and the 1% wider-width / plain-reference exploration budget.
    #[must_use]
    pub fn choose_b1_width(&mut self, mode: DsparkSamplingMode, max_extra: usize) -> usize {
        if max_extra == 0 {
            return 0;
        }
        let candidates: &[usize] = match mode {
            DsparkSamplingMode::Greedy => &GREEDY_WIDTHS,
            DsparkSamplingMode::Stochastic => &STOCHASTIC_WIDTHS,
        };
        let mut best_k = 0usize;
        let mut best_tps = -1.0f64;
        for &k in candidates {
            if k > max_extra {
                continue;
            }
            let tps = self.expected_committed_tokens(k) / self.estimated_cost_us(k).max(1.0);
            if tps > best_tps || ((tps - best_tps).abs() <= 1e-12 && k > best_k) {
                best_tps = tps;
                best_k = k;
            }
        }

        // Exploration (1% look budget): if we narrowed below the widest legal candidate,
        // periodically probe the widest legal candidate so recovery from a low-acceptance
        // `<think>` stretch happens automatically without getting permanently stuck.
        let max_legal = candidates
            .iter()
            .copied()
            .filter(|&k| k <= max_extra)
            .max()
            .unwrap_or(0);
        if best_k < max_legal {
            let probe_overhead = (self.estimated_cost_us(max_legal) - self.estimated_cost_us(best_k))
                .abs()
                .max(1_000.0);
            if self.look_budget_us >= probe_overhead {
                self.look_budget_us -= probe_overhead;
                return max_legal;
            }
            self.adapted_narrow_rounds = self.adapted_narrow_rounds.saturating_add(1);
        }

        // Periodic plain-reference measurement when plain cost has never been measured yet
        // and we have accumulated enough look budget after steady-state warmup.
        if best_k > 0
            && self.costs_us[0].median().is_none()
            && self.rounds_since_plain >= 32
            && self.look_budget_us >= self.estimated_cost_us(0)
        {
            self.look_budget_us -= self.estimated_cost_us(0);
            return 0;
        }

        best_k
    }

    /// Choose the single-stream decode strategy (`Plain`, `Dspark { k }`, or zero-GPU-cost `Pld { k }`)
    /// maximizing `E[committed_tokens] / step_us`.
    ///
    /// **Exactness invariant**: `Pld` is strictly greedy-only (`mode == DsparkSamplingMode::Greedy`),
    /// so stochastic streams never distort their target sampling distribution.
    #[must_use]
    pub fn choose_b1_strategy(
        &mut self,
        mode: DsparkSamplingMode,
        max_extra: usize,
        pld_match: Option<PldMatchHint>,
        dspark: DsparkAvailability,
    ) -> B1DraftChoice {
        let dspark_available = dspark == DsparkAvailability::Ready;
        if max_extra == 0 {
            return B1DraftChoice::Plain;
        }
        // Compute best non-PLD throughput baseline (DSpark + Plain when available, else Plain).
        let mut best_non_pld_tps = 1.0 / self.estimated_cost_us(0).max(1.0);
        if dspark_available {
            let candidates: &[usize] = match mode {
                DsparkSamplingMode::Greedy => &GREEDY_WIDTHS,
                DsparkSamplingMode::Stochastic => &STOCHASTIC_WIDTHS,
            };
            for &k in candidates {
                if k > max_extra {
                    continue;
                }
                let tps = self.expected_committed_tokens(k) / self.estimated_cost_us(k).max(1.0);
                if tps > best_non_pld_tps {
                    best_non_pld_tps = tps;
                }
            }
        }

        // Compete CPU PLD on greedy streams when a suffix match is available.
        if mode == DsparkSamplingMode::Greedy
            && let Some(hint) = pld_match
            && hint.draft_len > 0
        {
            let pld_cap = max_extra.min(hint.draft_len);
            let mut best_pld_k = 0usize;
            let mut best_pld_tps = -1.0f64;
            for &k in &GREEDY_WIDTHS {
                if k == 0 || k > pld_cap {
                    continue;
                }
                let tps = self.expected_pld_committed_tokens(hint.ngram_len, k)
                    / self.estimated_pld_cost_us(k).max(1.0);
                if tps > best_pld_tps || ((tps - best_pld_tps).abs() <= 1e-12 && k > best_pld_k) {
                    best_pld_tps = tps;
                    best_pld_k = k;
                }
            }
            if best_pld_k > 0 {
                if best_pld_tps > best_non_pld_tps {
                    return B1DraftChoice::Pld { k: best_pld_k };
                }
                // Periodic 1% look-budget re-probe so PLD recovers after a transient bad match.
                if self.look_budget_us >= 2_000.0 {
                    self.look_budget_us -= 2_000.0;
                    return B1DraftChoice::Pld { k: best_pld_k };
                }
            }
        }

        if dspark_available {
            let k = self.choose_b1_width(mode, max_extra);
            if k == 0 {
                B1DraftChoice::Plain
            } else {
                B1DraftChoice::Dspark { k }
            }
        } else {
            B1DraftChoice::Plain
        }
    }

    /// Choose the batched `B = 2..=8` decode strategy (`Pld`, `Dspark`, or `Plain`) maximizing
    /// aggregate `E[batch_committed_tokens] / step_us`.
    ///
    /// **Exactness invariant**: `Pld` is selected only when `all_greedy` is `true`.
    #[must_use]
    pub fn choose_batch_strategy(
        &self,
        batch_mode: DsparkSamplingMode,
        dspark: DsparkAvailability,
        max_extra: &[usize],
        pld_matches: &[Option<PldMatchHint>],
        total_budget: usize,
    ) -> BatchDraftChoice {
        let all_greedy = batch_mode == DsparkSamplingMode::Greedy;
        let dspark_available = dspark == DsparkAvailability::Ready;
        let nb = max_extra.len();
        if nb < 2 || pld_matches.len() != nb || total_budget < nb {
            return if dspark_available {
                BatchDraftChoice::Dspark
            } else {
                BatchDraftChoice::Plain
            };
        }

        let any_pld = all_greedy
            && pld_matches
                .iter()
                .enumerate()
                .any(|(i, m)| max_extra[i] > 0 && m.is_some_and(|h| h.draft_len > 0));
        if !any_pld {
            return if dspark_available {
                BatchDraftChoice::Dspark
            } else {
                BatchDraftChoice::Plain
            };
        }

        // 1. Allocate verify_lens for PLD by marginal expected accepted tokens.
        let extra_budget = total_budget.saturating_sub(nb);
        let mut pld_lens = vec![1usize; nb];
        let mut pld_cands: Vec<(f64, usize)> = Vec::with_capacity(nb * DSPARK_MAX_K);
        for (s_idx, m_opt) in pld_matches.iter().enumerate() {
            if let Some(hint) = *m_opt {
                let cap = max_extra[s_idx].min(hint.draft_len).min(DSPARK_MAX_K);
                let bucket = &self.pld_buckets[Self::pld_bucket_idx(hint.ngram_len)];
                let mut cum = 1.0f64;
                for &p in bucket.fast_mean.iter().take(cap) {
                    cum *= p.clamp(0.0, 1.0);
                    pld_cands.push((cum, s_idx));
                }
            }
        }
        pld_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut pld_expected = size_f64(nb);
        for (gain, s_idx) in pld_cands.into_iter().take(extra_budget) {
            pld_lens[s_idx] += 1;
            pld_expected += gain;
        }
        let pld_tps = pld_expected / self.estimated_batch_pld_cost_us(nb).max(1.0);

        // 2. Compare against plain AR (`nb` tokens at ~verify cost).
        let plain_cost = self.estimated_batch_pld_cost_us(nb).max(1.0);
        let plain_tps = size_f64(nb) / plain_cost;

        // 3. Compare against batched DSpark (when available).
        let dspark_tps = if dspark_available {
            let mut dsp_cands: Vec<f64> = Vec::with_capacity(nb * DSPARK_MAX_K);
            for &cap_raw in max_extra {
                let cap = cap_raw.min(DSPARK_MAX_K);
                let mut cum = 1.0f64;
                for depth in self.depths.iter().take(cap) {
                    cum *= depth.fast_mean.clamp(0.0, 1.0);
                    dsp_cands.push(cum);
                }
            }
            dsp_cands.sort_by(|a, b| b.total_cmp(a));
            let dsp_expected = size_f64(nb) + dsp_cands.into_iter().take(extra_budget).sum::<f64>();
            dsp_expected / self.estimated_batch_dspark_cost_us(nb).max(1.0)
        } else {
            -1.0
        };

        if pld_tps > dspark_tps && pld_tps > plain_tps {
            BatchDraftChoice::Pld {
                verify_lens: pld_lens,
            }
        } else if dspark_available && dspark_tps >= plain_tps {
            BatchDraftChoice::Dspark
        } else {
            BatchDraftChoice::Plain
        }
    }

    /// Record a completed B=1 CPU PLD step (`draft_us = 0`, verify-only `verify_us`).
    pub fn observe_pld_step(
        &mut self,
        ngram_len: usize,
        verified_k: usize,
        n_accepted: usize,
        verify_us: u64,
    ) {
        let k = verified_k.min(DSPARK_MAX_K);
        if verify_us > 0 {
            let us = wide_f64(verify_us);
            self.pld_costs_us[k].record(us);
            self.look_budget_us = (self.look_budget_us + us * LOOK_SHARE).min(50_000.0);
        }
        self.total_rounds = self.total_rounds.saturating_add(1);
        self.rounds_since_plain = self.rounds_since_plain.saturating_add(1);
        self.pld_rounds = self.pld_rounds.saturating_add(1);
        if k > 0 {
            self.pld_buckets[Self::pld_bucket_idx(ngram_len)].observe(k, n_accepted);
        }
    }

    /// Record a completed batched `B = 2..=8` CPU PLD step (`draft_us = 0`, verify-only `verify_us`).
    ///
    /// Each entry in `outcomes` is `(ngram_len, verified_k, n_accepted)`.
    pub fn observe_pld_batch_step(
        &mut self,
        nb: usize,
        outcomes: &[(usize, usize, usize)],
        verify_us: u64,
    ) {
        if (2..=MAX_TRACKED_BATCH).contains(&nb) && verify_us > 0 {
            self.batch_pld_costs_us[nb].record(wide_f64(verify_us));
        }
        self.pld_batch_rounds = self.pld_batch_rounds.saturating_add(1);
        for &(ngram_len, verified_k, n_accepted) in outcomes {
            if verified_k > 0 {
                self.pld_buckets[Self::pld_bucket_idx(ngram_len)].observe(verified_k, n_accepted);
            }
        }
    }

    /// Record a completed batched `B = 2..=8` `DSpark` step total duration (`draft_us + verify_us`).
    pub fn observe_dspark_batch_cost(&mut self, nb: usize, total_us: u64) {
        if (2..=MAX_TRACKED_BATCH).contains(&nb) && total_us > 0 {
            self.batch_dspark_costs_us[nb].record(wide_f64(total_us));
        }
    }

    /// Total B=1 rounds served by CPU PLD.
    #[inline]
    #[must_use]
    pub const fn pld_rounds(&self) -> u64 {
        self.pld_rounds
    }

    /// Total batched `B = 2..=8` rounds served by CPU PLD.
    #[inline]
    #[must_use]
    pub const fn pld_batch_rounds(&self) -> u64 {
        self.pld_batch_rounds
    }

    /// Record a completed plain `k = 0` decode step duration (microseconds).
    pub fn observe_plain_step(&mut self, step_us: u64) {
        let us = wide_f64(step_us);
        self.costs_us[0].record(us);
        self.total_rounds = self.total_rounds.saturating_add(1);
        self.rounds_since_plain = 0;
        self.look_budget_us = (self.look_budget_us + us * LOOK_SHARE).min(50_000.0);
    }

    /// Record a completed `DSpark` step (`draft_k` in `1..=5`, `verified_k` in `1..=5`,
    /// `n_accepted` in `0..=verified_k`, raw confidence scores `[f32; 5]`, total step duration).
    pub fn observe_dspark_step(
        &mut self,
        verified_k: usize,
        n_accepted: usize,
        raw_confs: [f32; DSPARK_MAX_K],
        step_us: u64,
    ) {
        let k = verified_k.min(DSPARK_MAX_K);
        let acc = n_accepted.min(k);
        if step_us > 0 {
            let us = wide_f64(step_us);
            self.costs_us[k].record(us);
            self.look_budget_us = (self.look_budget_us + us * LOOK_SHARE).min(50_000.0);
        }
        self.total_rounds = self.total_rounds.saturating_add(1);
        self.rounds_since_plain = self.rounds_since_plain.saturating_add(1);

        // Update conditional depth acceptance & confidence calibration for every *reached* depth:
        // depth `d` was reached iff all prior drafts `0..d` were accepted (`d <= acc`).
        let reached = (acc + 1).min(k);
        for (d, &raw_c) in raw_confs.iter().enumerate().take(reached) {
            let outcome = if d < acc {
                DraftOutcome::Accepted
            } else {
                DraftOutcome::Rejected
            };
            self.depths[d].observe(raw_c, outcome);
        }
    }

    /// Record one stream's outcome from a batched multi-stream `DSpark` verify step (updates
    /// confidence calibration without overwriting B=1 single-stream cost windows).
    pub fn observe_batch_stream(
        &mut self,
        verified_k: usize,
        n_accepted: usize,
        raw_confs: [f32; DSPARK_MAX_K],
    ) {
        let k = verified_k.min(DSPARK_MAX_K);
        let acc = n_accepted.min(k);
        let reached = (acc + 1).min(k);
        for (d, &raw_c) in raw_confs.iter().enumerate().take(reached) {
            let outcome = if d < acc {
                DraftOutcome::Accepted
            } else {
                DraftOutcome::Rejected
            };
            self.depths[d].observe(raw_c, outcome);
        }
    }

    /// Calibrate a stream's 5 raw `DSpark` confidence probabilities using the learned monotonic
    /// per-depth calibration bins (ready to pass directly to `schedule_dspark_varlen_by_confidence`).
    #[must_use]
    pub fn calibrate_confidences(&self, raw_confs: [f32; DSPARK_MAX_K]) -> [f32; DSPARK_MAX_K] {
        let mut out = [0.0f32; DSPARK_MAX_K];
        for d in 0..DSPARK_MAX_K {
            out[d] = self.depths[d].calibrate(raw_confs[d]);
        }
        out
    }

    /// Choose the smallest graphed stochastic draft length (`1`, `2`, `3`, or `5`) for one stream
    /// inside a batched `DSpark` step given its remaining output cap `max_extra`.
    #[must_use]
    pub fn choose_batch_draft_k(&self, max_extra: usize) -> usize {
        match max_extra {
            0 | 1 => 1,
            2 => 2,
            3 => 3,
            _ => 5,
        }
    }

    /// Total rounds observed by the controller.
    #[inline]
    #[must_use]
    pub const fn total_rounds(&self) -> u64 {
        self.total_rounds
    }

    /// Total rounds where single-stream `DSpark` chose a width narrower than `5`.
    #[inline]
    #[must_use]
    pub const fn adapted_narrow_rounds(&self) -> u64 {
        self.adapted_narrow_rounds
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_start_calibration_preserves_raw_confidences() {
        let ctrl = DsparkController::new();
        let raw = [0.92, 0.81, 0.64, 0.45, 0.22];
        assert_eq!(ctrl.calibrate_confidences(raw), raw);
    }

    #[test]
    fn online_calibration_corrects_overconfidence_and_preserves_monotonicity() {
        let mut ctrl = DsparkController::new();
        // Feed 200 samples where depth 0 emits raw confidence 0.90 but only accepts 25% of the time,
        // while raw confidence 0.30 accepts 60% of the time (testing monotonicity repair!).
        for i in 0..200 {
            ctrl.observe_batch_stream(1, usize::from(i % 4 == 0), [0.90, 0.0, 0.0, 0.0, 0.0]);
            ctrl.observe_batch_stream(1, usize::from(i % 5 < 3), [0.30, 0.0, 0.0, 0.0, 0.0]);
        }
        let low = ctrl.calibrate_confidences([0.30, 0.0, 0.0, 0.0, 0.0])[0];
        let high = ctrl.calibrate_confidences([0.90, 0.0, 0.0, 0.0, 0.0])[0];
        // Overconfident 0.90 must calibrate well below 0.90, AND stay >= lower bin (monotonic!).
        assert!(high < 0.70, "expected calibrated high < 0.70, got {high}");
        assert!(
            high + 1e-5 >= low,
            "monotonicity violated: bin(0.30)={low} > bin(0.90)={high}"
        );
    }

    #[test]
    fn cost_window_ignores_single_spike_and_resets_on_regime_cliff() {
        let mut w = CostWindow::default();
        for _ in 0..6 {
            w.record(10_000.0);
        }
        assert_eq!(w.median(), Some(10_000.0));

        // Single huge OS stall must NOT move the 3-sample median!
        w.record(95_000.0);
        assert_eq!(w.median(), Some(10_000.0));

        // Genuine >2.5x downward cold-to-warm cliff resets immediately.
        w.record(3_000.0);
        assert_eq!(w.median(), Some(3_000.0));
    }

    #[test]
    fn adaptive_b1_drops_to_plain_on_zero_acceptance_and_rebounds_via_look_budget() {
        let mut ctrl = DsparkController::new();
        // Seed realistic GB300 costs: plain B=1 = 8.0 ms, DSpark k=5 = 10.5 ms.
        for _ in 0..3 {
            ctrl.observe_plain_step(8_000);
        }
        // Start with a hard high-entropy `<think>` stretch: 0 accepted drafts across 12 rounds.
        for _ in 0..12 {
            ctrl.observe_dspark_step(5, 0, [0.2, 0.1, 0.1, 0.1, 0.1], 10_500);
        }
        // Controller MUST drop to k = 0 (plain decode: 1/8ms > ~1.0/10.5ms)!
        assert_eq!(ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, 5), 0);
        assert_eq!(ctrl.choose_b1_width(DsparkSamplingMode::Greedy, 5), 0);

        // Run plain rounds until the 1% look budget funds a k = 5 probe!
        let mut probed_k5 = false;
        for _ in 0..60 {
            ctrl.observe_plain_step(8_000);
            if ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, 5) == 5 {
                probed_k5 = true;
                break;
            }
        }
        assert!(probed_k5, "1% look budget must eventually re-probe k=5");

        // Once code output resumes with 4-5 accepted drafts, controller locks back onto k = 5!
        for _ in 0..6 {
            ctrl.observe_dspark_step(5, 5, [0.95; 5], 10_500);
        }
        assert_eq!(ctrl.choose_b1_width(DsparkSamplingMode::Stochastic, 5), 5);
        assert_eq!(ctrl.choose_b1_width(DsparkSamplingMode::Greedy, 5), 5);
    }

    #[test]
    fn greedy_b1_can_choose_intermediate_width_when_tail_acceptance_collapses() {
        let mut ctrl = DsparkController::new();
        for _ in 0..3 {
            ctrl.observe_plain_step(8_000);
            ctrl.observe_dspark_step(1, 1, [0.95, 0.05, 0.05, 0.05, 0.05], 8_600);
            ctrl.observe_dspark_step(5, 1, [0.95, 0.05, 0.05, 0.05, 0.05], 11_000);
        }
        for _ in 0..12 {
            ctrl.observe_dspark_step(5, 1, [0.95, 0.05, 0.05, 0.05, 0.05], 11_000);
        }
        // Depth 0 accepts ~95%, depth 1 accepts ~0% -> k=1 (~1.95 tok / 8.6ms) beats k=5 (~1.95 tok / 11.0ms) and k=0 (1 tok / 8.0ms)!
        ctrl.look_budget_us = 0.0;
        let chosen = ctrl.choose_b1_width(DsparkSamplingMode::Greedy, 5);
        assert_eq!(chosen, 1);
    }

    #[test]
    fn pld_wins_b1_when_high_acceptance_and_falls_back_to_dspark_on_miss_or_drop() {
        let mut ctrl = DsparkController::new();
        for _ in 0..3 {
            ctrl.observe_plain_step(8_200);
            // DSpark k=5: ~3.5 tokens in 10.5 ms (~333 tok/s)
            ctrl.observe_dspark_step(5, 2, [0.8, 0.7, 0.6, 0.5, 0.4], 10_500);
            // PLD k=5 (4-gram): 5 accepted -> 6 tokens in 8.8 ms (~682 tok/s, draft_us = 0!)
            ctrl.observe_pld_step(4, 5, 5, 8_800);
        }
        ctrl.look_budget_us = 0.0;
        let hint4 = PldMatchHint {
            ngram_len: 4,
            draft_len: 5,
        };
        assert_eq!(
            ctrl.choose_b1_strategy(
                DsparkSamplingMode::Greedy,
                5,
                Some(hint4),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Pld { k: 5 },
            "high-acceptance 4-gram PLD must beat DSpark and Plain AR on E[tokens]/step_us"
        );

        // On a stochastic stream, PLD MUST NEVER be chosen (preserves exact target distribution!).
        assert_eq!(
            ctrl.choose_b1_strategy(
                DsparkSamplingMode::Stochastic,
                5,
                Some(hint4),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Dspark { k: 5 },
            "stochastic streams must never use PLD"
        );

        // When no suffix match exists, fall back cleanly to DSpark (choosing optimal k=2 for the
        // 2-accepted DSpark stretch above).
        assert_eq!(
            ctrl.choose_b1_strategy(
                DsparkSamplingMode::Greedy,
                5,
                None,
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Dspark { k: 2 },
            "missing suffix match must fall back to optimal DSpark width"
        );

        // When PLD acceptance collapses to 0 across several rounds, fall back to DSpark!
        for _ in 0..10 {
            ctrl.observe_pld_step(4, 5, 0, 8_800);
        }
        ctrl.look_budget_us = 0.0;
        assert_eq!(
            ctrl.choose_b1_strategy(
                DsparkSamplingMode::Greedy,
                5,
                Some(hint4),
                DsparkAvailability::Ready,
            ),
            B1DraftChoice::Dspark { k: 2 },
            "collapsed PLD acceptance must lose to DSpark"
        );
    }

    #[test]
    fn pld_competes_and_wins_in_batched_c4_and_c6_greedy_streams() {
        let mut ctrl = DsparkController::new();
        // Seed measured C=4 and C=6 batch costs: PLD skips ~1.85 ms GPU draft!
        for _ in 0..3 {
            ctrl.observe_dspark_batch_cost(4, 11_350);
            ctrl.observe_pld_batch_step(4, &[(4, 3, 3), (4, 3, 3), (4, 3, 3), (4, 3, 3)], 9_500);
            ctrl.observe_dspark_batch_cost(6, 12_200);
            ctrl.observe_pld_batch_step(6, &[(4, 2, 2), (4, 2, 2), (4, 2, 2)], 10_200);
        }
        let hint = Some(PldMatchHint {
            ngram_len: 4,
            draft_len: 5,
        });
        let c4 = ctrl.choose_batch_strategy(
            DsparkSamplingMode::Greedy,
            DsparkAvailability::Ready,
            &[5, 5, 5, 5],
            &[hint; 4],
            16,
        );
        match c4 {
            BatchDraftChoice::Pld { verify_lens } => {
                assert_eq!(verify_lens.len(), 4, "C=4 PLD must emit 4 verify lengths");
                assert_eq!(
                    verify_lens.iter().sum::<usize>(),
                    16,
                    "C=4 PLD should utilize full 16-token verify budget"
                );
            }
            other => panic!("expected C=4 greedy batch to choose PLD, got {other:?}"),
        }

        // C=6 (C=5..8 range) also skips GPU drafting cleanly!
        let c6 = ctrl.choose_batch_strategy(
            DsparkSamplingMode::Greedy,
            DsparkAvailability::Ready,
            &[5; 6],
            &[hint; 6],
            16,
        );
        match c6 {
            BatchDraftChoice::Pld { verify_lens } => {
                assert_eq!(verify_lens.len(), 6, "C=6 PLD must emit 6 verify lengths");
                assert_eq!(
                    verify_lens.iter().sum::<usize>(),
                    16,
                    "C=6 PLD should utilize full 16-token verify budget"
                );
            }
            other => panic!("expected C=6 greedy batch to choose PLD, got {other:?}"),
        }

        // Mixed/stochastic batch MUST choose DSpark, never PLD.
        assert_eq!(
            ctrl.choose_batch_strategy(
                DsparkSamplingMode::Stochastic,
                DsparkAvailability::Ready,
                &[5; 4],
                &[hint; 4],
                16,
            ),
            BatchDraftChoice::Dspark,
            "stochastic batch must never use PLD"
        );
    }
}
