//! Lightweight, deterministic cross-layer expert transition predictor (`P(e_{L+1} | e_L)`).
//!
//! Lives 100% in Grace CPU RAM (~500 KiB fixed footprint, 0 HBM, 0 extra GPU syncs).
//! Tracks observed `(layer L, expert e_L) -> (layer L+1, expert e_{L+1})` co-activation counts
//! directly from the GPU's existing 384-bit `d_layer_used_mask` (already read on every decode step
//! in `step_async_hot_swap`) and produces ranked next-layer cold-expert prefetch candidates.

use ds_config::ds41;

/// Fixed top-K successor slots stored per `(L, e_L)` source expert.
pub(crate) const TOP_TRANSITIONS_PER_EXPERT: usize = 8;
/// Maximum active experts sampled per layer per step to bound CPU update time (<10 us).
const MAX_ACTIVE_SAMPLE_PER_LAYER: usize = 16;
/// Decay threshold on per-source observation counts so the table adapts to topic/repo shifts.
const DECAY_THRESHOLD: u16 = 512;
/// Minimum source observations before a `(L, e_L)` row emits prefetch predictions.
pub(crate) const MIN_SOURCE_OBSERVATIONS: u16 = 4;
/// Minimum conditional probability in Q10 (`256 / 1024 = 25%`) for a single transition edge.
pub(crate) const MIN_EDGE_PROB_Q10: u32 = 256;

/// One sparse successor entry `(next_expert, coactivation_count)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct TransitionEntry {
    expert: u16,
    count: u16,
}

/// Ranked proactive prefetch candidate for Layer `next_layer`, expert `expert_id`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefetchCandidate {
    /// Target backbone layer `L + 1`.
    pub(crate) layer_id: usize,
    /// Predicted cold expert index at `layer_id`.
    pub(crate) expert_id: usize,
    /// Aggregated conditional probability score in Q10 (`1024 == 1.0`).
    pub(crate) score_q10: u32,
}

/// Bounded-memory, deterministic `P(e_{L+1} | e_L)` cross-layer expert transition predictor.
#[derive(Debug)]
pub(crate) struct CrossLayerExpertPredictor {
    n_layers: usize,
    n_experts: usize,
    /// Per-source total observation count, indexed `[lid * n_experts + e_src]`.
    src_total: Vec<u16>,
    /// Fixed top-K successor slots, indexed `[(lid * n_experts + e_src) * TOP_K + slot]`.
    edges: Vec<TransitionEntry>,
}

impl CrossLayerExpertPredictor {
    /// Allocates a zero-initialized predictor for `n_layers` backbone layers and `n_experts`
    /// routed experts per layer.
    #[must_use]
    pub(crate) fn new(n_layers: usize, n_experts: usize) -> Self {
        let n_trans = n_layers.saturating_sub(1);
        let rows = n_trans * n_experts;
        Self {
            n_layers,
            n_experts,
            src_total: vec![0u16; rows],
            edges: vec![TransitionEntry::default(); rows * TOP_TRANSITIONS_PER_EXPERT],
        }
    }

    /// Allocates a predictor sized for DeepSeek-V4.1-Flash-1214 (40 layers, 384 experts).
    #[must_use]
    pub(crate) fn for_ds41() -> Self {
        Self::new(ds41::NUM_HIDDEN_LAYERS, ds41::N_ROUTED_EXPERTS)
    }

    /// Exact Grace-RAM heap footprint in bytes (0 HBM).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn memory_bytes(&self) -> usize {
        self.src_total.len() * std::mem::size_of::<u16>()
            + self.edges.len() * std::mem::size_of::<TransitionEntry>()
    }

    /// Records one decode step's active expert lists `active_per_layer[lid]` for all `L -> L+1`.
    pub(crate) fn observe_step(&mut self, active_per_layer: &[Vec<usize>]) {
        let limit = self.n_layers.min(active_per_layer.len());
        if limit < 2 {
            return;
        }
        for lid in 0..(limit - 1) {
            let srcs = &active_per_layer[lid];
            let dsts = &active_per_layer[lid + 1];
            if srcs.is_empty() || dsts.is_empty() {
                continue;
            }
            let src_n = srcs.len().min(MAX_ACTIVE_SAMPLE_PER_LAYER);
            let dst_n = dsts.len().min(MAX_ACTIVE_SAMPLE_PER_LAYER);
            for &e_src in &srcs[..src_n] {
                if e_src >= self.n_experts {
                    continue;
                }
                self.observe_source_row(lid, e_src, &dsts[..dst_n]);
            }
        }
    }

    fn observe_source_row(&mut self, lid: usize, e_src: usize, dsts: &[usize]) {
        let row_idx = lid * self.n_experts + e_src;
        let new_total = self.src_total[row_idx].saturating_add(1);
        self.src_total[row_idx] = new_total;

        let base = row_idx * TOP_TRANSITIONS_PER_EXPERT;
        let slots = &mut self.edges[base..base + TOP_TRANSITIONS_PER_EXPERT];

        for &e_dst in dsts {
            if e_dst >= self.n_experts {
                continue;
            }
            let dst_u16 = u16::try_from(e_dst).unwrap_or(u16::MAX);
            // 1. Existing entry: increment co-activation count.
            if let Some(entry) = slots.iter_mut().find(|x| x.count > 0 && x.expert == dst_u16) {
                entry.count = entry.count.saturating_add(1);
                continue;
            }
            // 2. Empty slot: insert new transition.
            if let Some(empty) = slots.iter_mut().find(|x| x.count == 0) {
                *empty = TransitionEntry {
                    expert: dst_u16,
                    count: 1,
                };
                continue;
            }
            // 3. Full row: Space-Saving replacement of lowest-count slot (deterministic tie-break
            //    by largest expert ID) only when its count is <= 1, else decrement min slot so
            //    newly dominant transitions can displace stale ones over time.
            let mut min_idx = 0usize;
            for idx in 1..TOP_TRANSITIONS_PER_EXPERT {
                let cur = slots[idx];
                let best = slots[min_idx];
                if cur.count < best.count || (cur.count == best.count && cur.expert > best.expert) {
                    min_idx = idx;
                }
            }
            if slots[min_idx].count <= 1 {
                slots[min_idx] = TransitionEntry {
                    expert: dst_u16,
                    count: 1,
                };
            } else {
                slots[min_idx].count -= 1;
            }
        }

        // Halving decay prevents u16 saturation and keeps the predictor responsive to workload shifts.
        if new_total >= DECAY_THRESHOLD {
            self.src_total[row_idx] >>= 1;
            for entry in slots.iter_mut() {
                entry.count >>= 1;
            }
        }
    }

    /// Predicts up to `max_candidates` next-layer cold experts from the current step's active
    /// experts, filtering via `is_cold(next_layer, expert_id)`.
    ///
    /// Deterministic ordering: descending `score_q10`, then ascending `(layer_id, expert_id)`.
    #[must_use]
    pub(crate) fn predict_cold_candidates<F>(
        &self,
        active_per_layer: &[Vec<usize>],
        max_candidates: usize,
        mut is_cold: F,
    ) -> Vec<PrefetchCandidate>
    where
        F: FnMut(usize, usize) -> bool,
    {
        if max_candidates == 0 {
            return Vec::new();
        }
        let limit = self.n_layers.min(active_per_layer.len());
        if limit < 2 {
            return Vec::new();
        }

        let mut candidates: Vec<PrefetchCandidate> = Vec::new();
        for (lid, srcs) in active_per_layer.iter().enumerate().take(limit - 1) {
            if srcs.is_empty() {
                continue;
            }
            let next_lid = lid + 1;
            let src_n = srcs.len().min(MAX_ACTIVE_SAMPLE_PER_LAYER);
            // Small per-layer accumulator over predicted cold experts (at most src_n * 8 entries).
            let mut layer_scores: Vec<(usize, u32)> = Vec::new();
            for &e_src in &srcs[..src_n] {
                if e_src >= self.n_experts {
                    continue;
                }
                let row_idx = lid * self.n_experts + e_src;
                let total = self.src_total[row_idx];
                if total < MIN_SOURCE_OBSERVATIONS {
                    continue;
                }
                let total_u32 = u32::from(total);
                let base = row_idx * TOP_TRANSITIONS_PER_EXPERT;
                for entry in &self.edges[base..base + TOP_TRANSITIONS_PER_EXPERT] {
                    if entry.count == 0 {
                        continue;
                    }
                    let prob_q10 = (u32::from(entry.count) * 1024) / total_u32;
                    if prob_q10 < MIN_EDGE_PROB_Q10 {
                        continue;
                    }
                    let e_dst = usize::from(entry.expert);
                    if e_dst >= self.n_experts || !is_cold(next_lid, e_dst) {
                        continue;
                    }
                    if let Some((_, sc)) = layer_scores.iter_mut().find(|(e, _)| *e == e_dst) {
                        *sc = sc.saturating_add(prob_q10);
                    } else {
                        layer_scores.push((e_dst, prob_q10));
                    }
                }
            }
            for (e_dst, score_q10) in layer_scores {
                candidates.push(PrefetchCandidate {
                    layer_id: next_lid,
                    expert_id: e_dst,
                    score_q10,
                });
            }
        }

        candidates.sort_by(|a, b| {
            b.score_q10
                .cmp(&a.score_q10)
                .then_with(|| a.layer_id.cmp(&b.layer_id))
                .then_with(|| a.expert_id.cmp(&b.expert_id))
        });
        candidates.truncate(max_candidates);
        candidates
    }

    /// Maps a Q10 conditional score (`>= 256`) into an equivalent hit count (`1..=4`) for
    /// LFU hysteresis checks so proactive prefetches displace stale/idle slots without ever
    /// evicting hot coding experts.
    #[must_use]
    pub(crate) fn score_to_equiv_hits(score_q10: u32) -> u16 {
        let q = (score_q10 / 256).clamp(1, 4);
        u16::try_from(q).unwrap_or(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ds41_memory_footprint_is_bounded_and_tiny() {
        let pred = CrossLayerExpertPredictor::for_ds41();
        // ~509 KiB in Grace RAM, strictly < 1 MiB, 0 HBM!
        assert!(pred.memory_bytes() < 1024 * 1024);
        assert!(pred.memory_bytes() > 400 * 1024);
    }

    #[test]
    fn predicts_high_probability_cold_successor_deterministically() {
        let mut pred = CrossLayerExpertPredictor::new(4, 32);
        // Observe (L0, e=5) -> (L1, e=17) 8 times and (L0, e=5) -> (L1, e=18) 2 times.
        for step in 0..8 {
            let l1 = if step < 2 { vec![17, 18] } else { vec![17] };
            pred.observe_step(&[vec![5], l1, vec![3], vec![9]]);
        }
        // Query with e=17 and e=18 cold at L1, e=3 hot at L2.
        let cands = pred.predict_cold_candidates(&[vec![5], vec![17], vec![3], vec![9]], 4, |lid, e| {
            (lid == 1 && (e == 17 || e == 18)) || (lid == 3 && e == 9)
        });
        assert!(!cands.is_empty());
        // (L1, e=17) and (L3, e=9) both have P=1.0 (1024); tie-break favors lower layer_id=1.
        assert_eq!(cands[0].layer_id, 1);
        assert_eq!(cands[0].expert_id, 17);
        assert_eq!(cands[0].score_q10, 1024);
        // (L3, e=9) is second with 1024; (L1, e=18) has P=2/8=256 and is third.
        assert_eq!(cands[1].layer_id, 3);
        assert_eq!(cands[1].expert_id, 9);
        assert_eq!(cands[2].layer_id, 1);
        assert_eq!(cands[2].expert_id, 18);
        assert_eq!(cands[2].score_q10, 256);
    }

    #[test]
    fn ignores_under_observed_rows_and_hot_experts() {
        let mut pred = CrossLayerExpertPredictor::new(3, 16);
        for _ in 0..(MIN_SOURCE_OBSERVATIONS - 1) {
            pred.observe_step(&[vec![2], vec![7], vec![4]]);
        }
        // Below MIN_SOURCE_OBSERVATIONS -> no speculative prefetch yet.
        assert!(pred.predict_cold_candidates(&[vec![2], vec![7], vec![4]], 4, |_, _| true).is_empty());

        // One more observation crosses threshold.
        pred.observe_step(&[vec![2], vec![7], vec![4]]);
        // If all experts are hot (`is_cold == false`), nothing is returned.
        assert!(pred.predict_cold_candidates(&[vec![2], vec![7], vec![4]], 4, |_, _| false).is_empty());
    }

    #[test]
    fn decay_prevents_saturation_and_adapts_to_shift() {
        let mut pred = CrossLayerExpertPredictor::new(2, 16);
        // Saturate old transition (L0, e=1) -> (L1, e=2) past DECAY_THRESHOLD.
        for _ in 0..600 {
            pred.observe_step(&[vec![1], vec![2]]);
        }
        let total_after = pred.src_total[1];
        assert!(total_after < DECAY_THRESHOLD, "expected halving decay, got {total_after}");

        // Now shift workload to (L0, e=1) -> (L1, e=9).
        for _ in 0..400 {
            pred.observe_step(&[vec![1], vec![9]]);
        }
        let cands = pred.predict_cold_candidates(&[vec![1], vec![]], 2, |lid, e| lid == 1 && (e == 2 || e == 9));
        assert_eq!(cands[0].expert_id, 9, "new dominant successor must overtake decayed old one");
    }

    #[test]
    fn bounded_top_k_replaces_stale_low_count_entries() {
        let mut pred = CrossLayerExpertPredictor::new(2, 64);
        // Fill all 8 slots with distinct 1-off noise experts.
        for e in 0..TOP_TRANSITIONS_PER_EXPERT {
            pred.observe_step(&[vec![0], vec![e + 1]]);
        }
        // Now observe a strong real successor e=42 repeatedly.
        for _ in 0..20 {
            pred.observe_step(&[vec![0], vec![42]]);
        }
        let cands = pred.predict_cold_candidates(&[vec![0], vec![]], 2, |lid, e| lid == 1 && e == 42);
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].expert_id, 42);
        assert!(cands[0].score_q10 >= 700);
    }

    #[test]
    fn score_to_equiv_hits_is_clamped_for_eviction_safety() {
        assert_eq!(CrossLayerExpertPredictor::score_to_equiv_hits(256), 1);
        assert_eq!(CrossLayerExpertPredictor::score_to_equiv_hits(512), 2);
        assert_eq!(CrossLayerExpertPredictor::score_to_equiv_hits(1024), 4);
        assert_eq!(CrossLayerExpertPredictor::score_to_equiv_hits(9999), 4);
    }

    #[test]
    fn prefetch_selection_respects_hysteresis_and_never_evicts_hot_expert() {
        let mut pred = CrossLayerExpertPredictor::new(3, 16);
        // Strong transition (L0, e=3) -> (L1, e=11) with P=1.0 (1024).
        for _ in 0..10 {
            pred.observe_step(&[vec![3], vec![11], vec![4]]);
        }
        // Suppose L1 has e=0..8 in HBM and e=11 in UVA (cold).
        let cands = pred.predict_cold_candidates(&[vec![3], vec![], vec![]], 4, |lid, e| {
            lid == 1 && e >= 8
        });
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].layer_id, 1);
        assert_eq!(cands[0].expert_id, 11);

        let equiv_hits = CrossLayerExpertPredictor::score_to_equiv_hits(cands[0].score_q10);
        let hysteresis: u16 = 3;
        // Against a hot coding expert (activity=5): 4 < 5 * 3 -> MUST NOT evict!
        let hot_victim_act: u16 = 5;
        assert!(equiv_hits < hot_victim_act.saturating_mul(hysteresis));
        // Against a stale/idle slot (activity=0) or cold slot (activity=1): 4 >= 1 * 3 -> ALLOWED!
        let cold_victim_act: u16 = 1;
        assert!(equiv_hits >= cold_victim_act.saturating_mul(hysteresis));
    }
}
