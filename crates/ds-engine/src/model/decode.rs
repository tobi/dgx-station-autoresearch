
use crate::alined::alined_slice_mut;
use super::{ensure, Gb300ModelRunner, Result, ds41, save_hot_expert_cache, idx_usize, EXP_STRIDE, pack_expert_into_slot, ffi, EXP_W1_OFF, EXP_W1_SC_OFF, EXP_W2_OFF, EXP_W2_SC_OFF, EXP_W3_OFF, EXP_W3_SC_OFF, check_cuda, GB300_ACTUAL_MAX_CONTEXT_TOKENS, validate_forward_step_inputs, CudaGraphExec, init_rng_state, Context, validate_forward_real_step_inputs, FlightGuard, FlightPhase, FlightSubop, uva_store_release, EngramHasher, UvaPinnedBuf, bf16, EngramFlagGuard, next_uniform_f32, MAX_RUNNER_TOKENS, CudaStream, WINDOW_RING_CAP, LmHeadMode, PROGRESSIVE_LM_HEAD_MAX_M, is_progressive_lm_head_eligible};
use crate::nums::{addr_ptr, count_i32, dim_usize, dim_i16, id_usize};


/// Controls whether a decode step must populate full-vocab `scratch.logits`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogitRequirement {
    /// Allow progressive `lm_head` when otherwise eligible (greedy, unmasked, `b <= 16`).
    Auto,
    /// Always materialize full-vocab `scratch.logits` (e.g. batched `DSpark` rejection sampling).
    RequireFull,
}

/// Descriptor for one stochastic stream's on-GPU `DSpark` rejection-sampling kernel enqueued
/// directly behind `lm_head` on `self.stream` (eliminating a second CPU-GPU `stream.sync()`).
#[derive(Debug, Clone, Copy)]
pub(super) struct BatchRejectRow {
    pub(super) stream_idx: usize,
    pub(super) row_off: usize,
    pub(super) k_steps: usize,
}

impl Gb300ModelRunner {
    /// Zero-stall 2-phase async DMA hot-swap promotion (hardware Copy Engine, ZERO D2H, ZERO CPU memcpy,
    /// ZERO CUDA Graph recapture, ZERO H2D Copy-Engine head-of-line blocking, 100% bit-exact!).
    /// Phase 2 finalizes any remaining completed background H2D copies via per-swap `CudaEvent`.
    /// Phase 1 patches evicted victims on the Compute Engine FIRST (~1.5us), then queues `max_swaps`
    /// async H2D DMA copies on `swap_stream` so `draft_graph` starts IMMEDIATELY with 0us CE stall!
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn step_async_hot_swap(&mut self, max_swaps: usize, min_hits: u16) -> Result<()> {
        if self.is_probe_mode || self.in_warmup {
            return Ok(());
        }
        self.swap_step_clock = self.swap_step_clock.wrapping_add(1);
        let now_step = self.swap_step_clock;
        // Per J-M-Recipes gracetier Card A5 & v26 Card AR6: ~500-step EWMA memory + 3.0x hysteresis
        // eliminates swap-barrier ping-pong thrashing on mixed multi-stream traffic.
        let stale_age: u32 = 512;
        let swap_hysteresis_num: u16 = 3;
        self.commit_completed_hot_swaps()?;
        let n_layers = self.layers.len();
        let mut mask_dirty = [false; ds41::NUM_HIDDEN_LAYERS];

        // Update per-expert true activity counts from GPU 384-bit used_mask (1,920B total, ~2us on Grace!)
        // and collect active expert lists for P(e_{L+1} | e_L) cross-layer transition tracking.
        let mut active_per_layer: Vec<Vec<usize>> = (0..n_layers)
            .map(|_| Vec::with_capacity(ds41::NUM_EXPERTS_PER_TOK * 2))
            .collect();
        {
            let used_masks = self.scratch.d_layer_used_mask.as_mut_slice();
            for lid in 0..n_layers {
                let layer = &mut self.layers[lid];
                let mut need_decay = false;
                for w in 0..6 {
                    let mut bits = used_masks[lid * 6 + w];
                    used_masks[lid * 6 + w] = 0;
                    while bits != 0 {
                        let b_idx = id_usize(bits.trailing_zeros());
                        bits &= bits - 1;
                        let e = w * 64 + b_idx;
                        if e < layer.expert_activity.len() {
                            active_per_layer[lid].push(e);
                            let v = layer.expert_activity[e].saturating_add(1);
                            layer.expert_activity[e] = v;
                            layer.expert_last_seen[e] = now_step;
                            if lid < self.cumulative_expert_hits.len()
                                && e < self.cumulative_expert_hits[lid].len()
                            {
                                self.cumulative_expert_hits[lid][e] =
                                    self.cumulative_expert_hits[lid][e].saturating_add(1);
                            }
                            if v >= 256 {
                                need_decay = true;
                            }
                        }
                    }
                }
                if need_decay {
                    for a in &mut layer.expert_activity {
                        *a >>= 1;
                    }
                    for m in &mut layer.uva_miss_hits {
                        *m >>= 1;
                    }
                }
            }
        }
        self.expert_predictor.observe_step(&active_per_layer);

        if now_step.is_multiple_of(2048) && !self.cumulative_expert_hits.is_empty() {
            save_hot_expert_cache(&self.cumulative_expert_hits);
        }
        let max_sw = max_swaps.min(32usize.saturating_sub(self.pending_swaps.len()));
        let allow_new_swaps = self.pending_swaps.is_empty() && max_sw > 0;
        let misses = self.scratch.d_layer_uva_miss.as_mut_slice();
        let mut started = 0usize;
        let mut dma_jobs: [(*mut u8, *const u8, usize, usize, usize); 32] =
            [(std::ptr::null_mut(), std::ptr::null(), 0, 0, 0); 32];
        let start_lid = if n_layers > 0 { self.swap_layer_cursor % n_layers } else { 0 };
        for off in 0..n_layers {
            let lid = (start_lid + off) % n_layers;
            for slot_m in 0..8 {
                let e_i32 = misses[lid * 8 + slot_m];
                misses[lid * 8 + slot_m] = -1;
                if e_i32 < 0 {
                    continue;
                }
                let e_cold = idx_usize(e_i32);
                let layer = &mut self.layers[lid];
                if e_cold >= layer.uva_miss_hits.len() {
                    continue;
                }
                layer.uva_miss_hits[e_cold] = layer.uva_miss_hits[e_cold].saturating_add(1);
                if !allow_new_swaps || started >= max_sw || layer.uva_miss_hits[e_cold] < min_hits {
                    continue;
                }
                if layer.hbm_slot_of[e_cold] >= 0 || layer.uva_backing_slot[e_cold] < 0 {
                    continue;
                }
                if self.pending_swaps.iter().any(|&(pl, pe, _, _)| pl == lid && pe == e_cold) {
                    continue;
                }
                let hbm_len = layer.hbm_ids.len();
                let floor = layer.swap_floor_slot;
                if floor >= hbm_len {
                    continue;
                }

                // True LFU victim selection across all 96 swappable slots: never evict a hot coding expert!
                let span = hbm_len - floor;
                let cold_act = layer.expert_activity[e_cold].max(layer.uva_miss_hits[e_cold]);
                let mut best_slot = 0usize;
                let mut best_act = u16::MAX;
                let mut found = false;
                let mut scan_slot = layer.evict_cursor.clamp(floor, hbm_len - 1);
                let can_lazy_back =
                    layer.uva_next_spare_slot < layer.uva_total_slots && self.store.is_some();
                for _ in 0..span {
                    let cand_e = layer.hbm_ids[scan_slot];
                    let in_flight = self
                        .pending_swaps
                        .iter()
                        .any(|&(pl, _, ps, _)| pl == lid && ps == scan_slot)
                        || dma_jobs[..started]
                            .iter()
                            .any(|&(_, _, jl, _, js)| jl == lid && js == scan_slot);
                    if !in_flight && (layer.uva_backing_slot[cand_e] >= 0 || can_lazy_back) {
                        let age = now_step.wrapping_sub(layer.expert_last_seen[cand_e]);
                        let act = if age > stale_age { 0 } else { layer.expert_activity[cand_e] };
                        if act < best_act {
                            best_act = act;
                            best_slot = scan_slot;
                            found = true;
                            if act == 0 {
                                break;
                            }
                        }
                    }
                    scan_slot = if scan_slot > floor { scan_slot - 1 } else { hbm_len - 1 };
                }
                if !found || (best_act > 0 && cold_act < best_act.saturating_mul(swap_hysteresis_num)) {
                    continue;
                }
                let hbm_slot = best_slot;
                let e_evict = layer.hbm_ids[hbm_slot];
                layer.evict_cursor = if hbm_slot > floor { hbm_slot - 1 } else { hbm_len - 1 };

                // Lazy on-demand shadow packing: if `e_evict` has no UVA backing yet, pack it from
                // the immutable mmap store into the next spare UVA slot (~0.1 ms, zero boot cost!).
                if layer.uva_backing_slot[e_evict] < 0 {
                    let Some(ref store) = self.store else {
                        continue;
                    };
                    if layer.uva_next_spare_slot >= layer.uva_total_slots {
                        continue;
                    }
                    let spare_slot = layer.uva_next_spare_slot;
                    let Some(ref mut uva_slab_mut) = layer.uva_expert_slab else {
                        continue;
                    };
                    let dst_sl = &mut uva_slab_mut.as_mut_slice()
                        [spare_slot * EXP_STRIDE..(spare_slot + 1) * EXP_STRIDE];
                    let ep = format!("layers.{lid}.ffn.experts.{e_evict}");
                    if pack_expert_into_slot(store, &ep, dst_sl).is_err() {
                        continue;
                    }
                    layer.uva_backing_slot[e_evict] = dim_i16(spare_slot);
                    layer.uva_next_spare_slot += 1;
                }

                let (Some(hbm_slab), Some(uva_slab)) =
                    (&mut layer.hbm_expert_slab, &layer.uva_expert_slab)
                else {
                    continue;
                };
                let evict_uva_slot = dim_usize(layer.uva_backing_slot[e_evict]);
                let cold_uva_slot = dim_usize(layer.uva_backing_slot[e_cold]);

                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let evict_uva_base = unsafe { uva_slab.as_ptr().add(evict_uva_slot * EXP_STRIDE) };
                let ptr_uva = ffi::DsMxfp4ExpertPtrs {
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    w1: unsafe { evict_uva_base.add(EXP_W1_OFF) },
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    w1_scale: unsafe { evict_uva_base.add(EXP_W1_SC_OFF) },
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    w2: unsafe { evict_uva_base.add(EXP_W2_OFF) },
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    w2_scale: unsafe { evict_uva_base.add(EXP_W2_SC_OFF) },
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    w3: unsafe { evict_uva_base.add(EXP_W3_OFF) },
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    w3_scale: unsafe { evict_uva_base.add(EXP_W3_SC_OFF) },
                    is_hbm: 0,
                };
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the patch lands in one stagere slot through the slab offset it computes"
                )]
                // SAFETY: the staging slot was sized for this batch and layer count and the current index stays below it, so the write lands inside the stagere.
                unsafe {
                    self.evict_ptr_stage.as_mut_ptr().add(started).write(
                        ffi::DsExpertPtrPatch {
                            dst: layer.expert_ptr_table.as_mut_ptr().add(e_evict),
                            val: ptr_uva,
                        },
                    );
                }
                layer.hbm_slot_of[e_evict] = -1;
                layer.hbm_mask_host[e_evict >> 6] &= !(1u64 << (e_evict & 63));
                if lid < mask_dirty.len() {
                    mask_dirty[lid] = true;
                }

                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let dst_hbm_ptr = unsafe { hbm_slab.as_mut_ptr().add(hbm_slot * EXP_STRIDE) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let src_uva_ptr = unsafe { uva_slab.as_ptr().add(cold_uva_slot * EXP_STRIDE) };
                layer.uva_miss_hits[e_cold] = 0;
                dma_jobs[started] = (dst_hbm_ptr, src_uva_ptr, lid, e_cold, hbm_slot);
                started += 1;
            }
        }

        // Phase 1b: Proactive cross-layer P(e_{L+1} | e_L) cold-expert prefetch using remaining
        // `swap_stream` DMA budget. Preserves the exact same LFU victim selection, 3x hysteresis,
        // lazy UVA backing, and evict-before-DMA patch order required by `ExpertHotSwap.tla`.
        if allow_new_swaps && started < max_sw {
            let remaining = max_sw - started;
            let predicted = {
                let layers_ref = &self.layers;
                let pending_ref = &self.pending_swaps;
                let staged_ref = &dma_jobs[..started];
                self.expert_predictor
                    .predict_cold_candidates(&active_per_layer, remaining * 2, |nlid, e_cold| {
                        nlid < layers_ref.len()
                            && e_cold < layers_ref[nlid].hbm_slot_of.len()
                            && layers_ref[nlid].hbm_slot_of[e_cold] < 0
                            && layers_ref[nlid].uva_backing_slot[e_cold] >= 0
                            && !pending_ref
                                .iter()
                                .any(|&(pl, pe, _, _)| pl == nlid && pe == e_cold)
                            && !staged_ref
                                .iter()
                                .any(|&(_, _, jl, je, _)| jl == nlid && je == e_cold)
                    })
            };
            for cand in predicted {
                if started >= max_sw {
                    break;
                }
                let lid = cand.layer_id;
                let e_cold = cand.expert_id;
                if dma_jobs[..started]
                    .iter()
                    .any(|&(_, _, jl, je, _)| jl == lid && je == e_cold)
                {
                    continue;
                }
                let layer = &mut self.layers[lid];
                let hbm_len = layer.hbm_ids.len();
                let floor = layer.swap_floor_slot;
                if floor >= hbm_len {
                    continue;
                }
                let equiv_hits =
                    super::expert_interest::CrossLayerExpertPredictor::score_to_equiv_hits(
                        cand.score_q10,
                    );
                let cold_act = layer.expert_activity[e_cold]
                    .max(layer.uva_miss_hits[e_cold])
                    .max(equiv_hits);
                let span = hbm_len - floor;
                let mut best_slot = 0usize;
                let mut best_act = u16::MAX;
                let mut found = false;
                let mut scan_slot = layer.evict_cursor.clamp(floor, hbm_len - 1);
                let can_lazy_back =
                    layer.uva_next_spare_slot < layer.uva_total_slots && self.store.is_some();
                for _ in 0..span {
                    let cand_e = layer.hbm_ids[scan_slot];
                    let in_flight = self
                        .pending_swaps
                        .iter()
                        .any(|&(pl, _, ps, _)| pl == lid && ps == scan_slot)
                        || dma_jobs[..started]
                            .iter()
                            .any(|&(_, _, jl, _, js)| jl == lid && js == scan_slot);
                    if !in_flight && (layer.uva_backing_slot[cand_e] >= 0 || can_lazy_back) {
                        let age = now_step.wrapping_sub(layer.expert_last_seen[cand_e]);
                        let act = if age > stale_age { 0 } else { layer.expert_activity[cand_e] };
                        if act < best_act {
                            best_act = act;
                            best_slot = scan_slot;
                            found = true;
                            if act == 0 {
                                break;
                            }
                        }
                    }
                    scan_slot = if scan_slot > floor { scan_slot - 1 } else { hbm_len - 1 };
                }
                if !found || (best_act > 0 && cold_act < best_act.saturating_mul(swap_hysteresis_num)) {
                    continue;
                }
                let hbm_slot = best_slot;
                let e_evict = layer.hbm_ids[hbm_slot];
                layer.evict_cursor = if hbm_slot > floor { hbm_slot - 1 } else { hbm_len - 1 };

                if layer.uva_backing_slot[e_evict] < 0 {
                    let Some(ref store) = self.store else {
                        continue;
                    };
                    if layer.uva_next_spare_slot >= layer.uva_total_slots {
                        continue;
                    }
                    let spare_slot = layer.uva_next_spare_slot;
                    let Some(ref mut uva_slab_mut) = layer.uva_expert_slab else {
                        continue;
                    };
                    let dst_sl = &mut uva_slab_mut.as_mut_slice()
                        [spare_slot * EXP_STRIDE..(spare_slot + 1) * EXP_STRIDE];
                    let ep = format!("layers.{lid}.ffn.experts.{e_evict}");
                    if pack_expert_into_slot(store, &ep, dst_sl).is_err() {
                        continue;
                    }
                    layer.uva_backing_slot[e_evict] = dim_i16(spare_slot);
                    layer.uva_next_spare_slot += 1;
                }

                let (Some(hbm_slab), Some(uva_slab)) =
                    (&mut layer.hbm_expert_slab, &layer.uva_expert_slab)
                else {
                    continue;
                };
                let evict_uva_slot = dim_usize(layer.uva_backing_slot[e_evict]);
                let cold_uva_slot = dim_usize(layer.uva_backing_slot[e_cold]);

                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let evict_uva_base = unsafe { uva_slab.as_ptr().add(evict_uva_slot * EXP_STRIDE) };
                let ptr_uva = ffi::DsMxfp4ExpertPtrs {
                    // SAFETY: fixed offset `< EXP_STRIDE` stays inside this expert slot.
                    w1: unsafe { evict_uva_base.add(EXP_W1_OFF) },
                    // SAFETY: fixed offset `< EXP_STRIDE` stays inside this expert slot.
                    w1_scale: unsafe { evict_uva_base.add(EXP_W1_SC_OFF) },
                    // SAFETY: fixed offset `< EXP_STRIDE` stays inside this expert slot.
                    w2: unsafe { evict_uva_base.add(EXP_W2_OFF) },
                    // SAFETY: fixed offset `< EXP_STRIDE` stays inside this expert slot.
                    w2_scale: unsafe { evict_uva_base.add(EXP_W2_SC_OFF) },
                    // SAFETY: fixed offset `< EXP_STRIDE` stays inside this expert slot.
                    w3: unsafe { evict_uva_base.add(EXP_W3_OFF) },
                    // SAFETY: fixed offset `< EXP_STRIDE` stays inside this expert slot.
                    w3_scale: unsafe { evict_uva_base.add(EXP_W3_SC_OFF) },
                    is_hbm: 0,
                };
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the patch lands in one staging slot through the slab offset it computes"
                )]
                // SAFETY: `started < max_sw <= 32`, staying strictly inside `evict_ptr_stage`.
                unsafe {
                    self.evict_ptr_stage.as_mut_ptr().add(started).write(
                        ffi::DsExpertPtrPatch {
                            dst: layer.expert_ptr_table.as_mut_ptr().add(e_evict),
                            val: ptr_uva,
                        },
                    );
                }
                layer.hbm_slot_of[e_evict] = -1;
                layer.hbm_mask_host[e_evict >> 6] &= !(1u64 << (e_evict & 63));
                if lid < mask_dirty.len() {
                    mask_dirty[lid] = true;
                }

                // SAFETY: `hbm_slot < hbm_len` stays inside `hbm_slab`.
                let dst_hbm_ptr = unsafe { hbm_slab.as_mut_ptr().add(hbm_slot * EXP_STRIDE) };
                // SAFETY: `cold_uva_slot` stays inside `uva_slab`.
                let src_uva_ptr = unsafe { uva_slab.as_ptr().add(cold_uva_slot * EXP_STRIDE) };
                layer.uva_miss_hits[e_cold] = 0;
                dma_jobs[started] = (dst_hbm_ptr, src_uva_ptr, lid, e_cold, hbm_slot);
                started += 1;
            }
        }
        if started > 0 {
            if n_layers > 0 {
                self.swap_layer_cursor = (start_lid + 7) % n_layers;
            }
            let mut n_mask = 0usize;
            let mask_stage_ptr = self.evict_mask_stage.as_mut_ptr();
            for lid in 0..n_layers.min(mask_dirty.len()) {
                if mask_dirty[lid] {
                    let layer = &self.layers[lid];
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the patch lands in one stagere slot through the slab offset it computes"
                    )]
                    // SAFETY: the staging slot was sized for this batch and layer count and the current index stays below it, so the write lands inside the stagere.
                    unsafe {
                        mask_stage_ptr.add(n_mask).write(ffi::DsMaskPatch {
                            dst: layer.expert_hbm_mask.as_ptr().cast_mut(),
                            bits: layer.hbm_mask_host,
                        });
                    }
                    n_mask += 1;
                }
            }
            // 1. Patch evicted pointers & masks on Compute Engine FIRST (~1.5us, ZERO Copy-Engine traffic!)
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_patch_expert_tables(
                        self.evict_ptr_stage.as_ptr(),
                        count_i32(started),
                        self.evict_mask_stage.as_ptr(),
                        count_i32(n_mask),
                        self.stream.raw(),
                    )
                },
                "async_swap_evict_patch",
            )?;
            // 2. Now launch all 18.8MB H2D copies on swap_stream completely decoupled from self.stream!
            for &(dst_hbm_ptr, src_uva_ptr, lid, e_cold, hbm_slot) in &dma_jobs[..started] {
                check_cuda(
                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dst_hbm_ptr.cast(),
                            src_uva_ptr.cast(),
                            EXP_STRIDE,
                            self.swap_stream.raw(),
                        )
                    },
                    "async_swap_dma_h2d",
                )?;
                let ev_idx = self.swap_ev_cursor % self.swap_events.len();
                self.swap_ev_cursor = self.swap_ev_cursor.wrapping_add(1);
                self.swap_events[ev_idx].record(&self.swap_stream)?;
                self.pending_swaps.push_back((lid, e_cold, hbm_slot, ev_idx));
            }
        }
        Ok(())
    }

    /// Execute one real SM103 forward pass using ONE whole-step CUDA Graph (benchmark path).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn forward_step(&mut self, token_ids: &[u32], pos_ids: &[i32]) -> Result<Vec<u32>> {
        let max_pos_len = if self.is_probe_mode {
            GB300_ACTUAL_MAX_CONTEXT_TOKENS
        } else {
            self.scratch.max_seq_len
        };
        validate_forward_step_inputs(token_ids, pos_ids, self.scratch.max_batch, max_pos_len)?;
        let b = token_ids.len();
        let mut next_tokens = vec![0u32; b];

        // Write validated ATS-coherent UVA inputs BEFORE any cold-graph warm-up/capture
        // so RoPE/KV indexing never reads uninitialized pinned host memory.
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);

        if !self.graphs.contains_key(&b) {
            let n_layers = self.layers.len();
            let lm_head_mode = if self.progressive_lm_head.is_some()
                && b <= PROGRESSIVE_LM_HEAD_MAX_M
            {
                LmHeadMode::ProgressiveMxfp8Greedy
            } else {
                LmHeadMode::FullLogitsArgmax
            };
            for lid in 0..n_layers {
                self.record_layer_pre_moe(lid, b, false, &self.stream)?;
                self.record_layer_post_moe_opts(lid, b, false, lm_head_mode, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, false, st)?;
                    self.record_layer_post_moe_opts(lid, b, false, lm_head_mode, st)?;
                }
                Ok(())
            })?;
            self.graphs.insert(b, graph);
            self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        }

        {
            self.graphs[&b].launch(&self.stream)?;
            self.stream.sync()?;

            if self.head_weight.is_some() {
                next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
                self.validate_output_tokens("forward_step", &next_tokens)?;
            }
            if !self.pending_swaps.is_empty() || b <= 16 {
                self.step_async_hot_swap(if b <= 16 { 10 } else { 0 }, 2)?;
            }
        }

        self.step_arena.reset();
        Ok(next_tokens)
    }

    /// Execute ONE 100%-exact DeepSeek-V4.1-Flash-1214 inference step with:
    /// - Grace-CPU Engram n-gram lookup at layers 1 & 14 (189.1 GiB mmap, 0 HBM!)
    /// - Exact dual `RoPE` (10k SW for L0..1, 160k `YaRN` for L2..39)
    /// - Per-sequence sliding-window KV (`128`), 4-source Compressor, 8-source Lightning Indexer & dual-KV MLA
    /// - Whole-step CUDA Graph capture & replay per batch size!
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_arguments,
        reason = "the decode step needs the row shape, positions, KV table and stream in one call site, and a struct would add a hot-path allocation"
    )]    pub fn forward_real_step(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let mut per_row = vec![0u64; token_ids.len()];
        for r in &mut per_row {
            *r = init_rng_state(None, rng_state);
        }
        self.forward_real_step_per_seq_rng(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            &mut per_row,
        )
    }

    /// Variant of [`Self::forward_real_step`] that guarantees full-vocab `scratch.logits` are
    /// written (disabling progressive `lm_head` even when `temperatures` are all `0.0`), and
    /// optionally enqueues batched `DSpark` stochastic rejection-sampling kernels on `self.stream`
    /// BEFORE `self.stream.sync()` so `B=2..=8` stochastic verify completes in ONE host round-trip!
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors `forward_real_step` plus the per-stream rejection descriptors for single-sync batched verify"
    )]
    pub(super) fn forward_real_step_full_logits(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_state: &mut u64,
        batch_reject_rows: &[BatchRejectRow],
    ) -> Result<Vec<u32>> {
        let mut per_row = vec![0u64; token_ids.len()];
        for r in &mut per_row {
            *r = init_rng_state(None, rng_state);
        }
        self.forward_real_step_with_overlap_inner(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            &mut per_row,
            LogitRequirement::RequireFull,
            batch_reject_rows,
            || {},
        )
    }

    /// Stages optional per-row `llguidance` allowed-token bitmasks for the upcoming decode batch.
    pub fn set_batch_logit_masks(&mut self, masks: &[Option<&[u32]>]) {
        let any = masks.iter().any(Option::is_some);
        self.logit_mask_rows = if any { masks.len() } else { 0 };
        if !any {
            return;
        }
        let words = crate::structured::LOGIT_MASK_WORDS;
        let dst = self.scratch.d_logit_mask.as_mut_slice();
        for (row, mask_opt) in masks.iter().enumerate() {
            let base = row * words;
            if base + words > dst.len() {
                break;
            }
            if let Some(m) = mask_opt {
                let n = m.len().min(words);
                dst[base..base + n].copy_from_slice(&m[..n]);
                dst[base + n..base + words].fill(0);
            } else {
                dst[base..base + words].fill(u32::MAX);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
    }

    /// Per-sequence-RNG variant of [`Self::forward_real_step`] so concurrent requests with
    /// explicit `seed` values draw independent, deterministic RNG streams regardless of batching.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_arguments,
        reason = "the per-row decode step needs the row shape, positions, KV table and stream in one call site"
    )]
    pub fn forward_real_step_per_seq_rng(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
    ) -> Result<Vec<u32>> {
        self.forward_real_step_with_overlap(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            rng_states,
            || {},
        )
    }

    /// Zero-overhead async decode step: launches the warm CUDA Graph + Engram gathers +
    /// on-stream logit masking and top-p/argmax sampling (single `stream.sync()` per step!),
    /// and invokes `post_step_hook` on Grace CPU **while the GPU executes layers 14..39** to
    /// overlap previous-step token delivery, metrics, and host bookkeeping!
    ///
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_arguments,
        reason = "the per-row decode step needs the row shape, positions, KV table, overlap hook and stream in one call site"
    )]
    pub fn forward_real_step_with_overlap<F: FnOnce()>(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        post_step_hook: F,
    ) -> Result<Vec<u32>> {
        self.forward_real_step_with_overlap_inner(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            rng_states,
            LogitRequirement::Auto,
            &[],
            post_step_hook,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the per-row decode step needs the row shape, positions, KV table, overlap hook and stream in one call site"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    fn forward_real_step_with_overlap_inner<F: FnOnce()>(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
        temperatures: &[f32],
        top_ps: &[f32],
        rng_states: &mut [u64],
        logit_req: LogitRequirement,
        batch_reject_rows: &[BatchRejectRow],
        post_step_hook: F,
    ) -> Result<Vec<u32>> {
        ensure!(
            rng_states.len() == token_ids.len(),
            "rng_states len {} != token_ids len {}",
            rng_states.len(),
            token_ids.len()
        );
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            temperatures,
            top_ps,
            self.scratch.max_batch,
            self.scratch.max_seq_len,
        )?;
        let b = token_ids.len();
        self.flush_async_prefill()?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeBatched, b);
        flight.set_subop(FlightSubop::GpuExec);

        // 1. Ensure paged KV blocks are mapped & exclusively owned (CoW partial tail if shared),
        //    then write ATS-coherent UVA inputs & epoch BEFORE graph launch/capture!
        self.ensure_kv_pages_writable_batch(pos_ids, seq_slots)?;
        self.engram_epoch = self.engram_epoch.wrapping_add(1);
        if self.engram_epoch == 0 {
            self.engram_epoch = 1;
        }
        let epoch = self.engram_epoch;
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);
        // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
        unsafe {
            uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
        }

        let gather_engram = |eng_idx: usize,
                             ptrs: [(usize, usize, usize, usize); 2],
                             hasher: &EngramHasher,
                             engram_emb_uva: &mut [UvaPinnedBuf<u16>; 2]|
         -> Result<()> {
            let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: `self.store` owns the underlying immutable mmaps for the full lifetime of `self`.
            let (w_bytes, s_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                    std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                )
            };
            let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            let out_bf16: &mut [bf16] =
                alined_slice_mut(out_u16).context("engram bf16 gather destination")?;
            hasher.hash_and_gather_dequant_bf16(
                eng_idx,
                token_ids,
                engram_histories,
                w_bytes,
                s_bytes,
                out_bf16,
            )
        };

        let mask_rows = self.logit_mask_rows;
        self.logit_mask_rows = 0;
        let is_greedy = temperatures.iter().all(|&t| t <= 1e-4);
        let use_prog = logit_req == LogitRequirement::Auto
            && self.progressive_lm_head.is_some()
            && is_progressive_lm_head_eligible(b, is_greedy, mask_rows > 0);
        let lm_head_mode = if use_prog {
            LmHeadMode::ProgressiveMxfp8Greedy
        } else {
            LmHeadMode::FullLogitsArgmax
        };
        let graph_hit = if use_prog {
            self.real_graphs_prog.contains_key(&b)
        } else {
            self.real_graphs.contains_key(&b)
        };

        // 2. Lazily capture whole-step real-KV CUDA Graph per batch size, OR launch warm graph FIRST
        //    and overlap Grace-CPU Engram gathers + previous-step post-processing behind GPU L0..L39!
        if graph_hit {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            if use_prog {
                self.real_graphs_prog[&b].launch(&self.stream)?;
            } else {
                self.real_graphs[&b].launch(&self.stream)?;
            }
            // Flush graph pushbuffer doorbell immediately so GPU starts Layer 0 before CPU gathers Engram!
            let _ = self.stream.is_idle();
            flight.set_subop(FlightSubop::EngramGather);
            if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                let mut guard = EngramFlagGuard {
                    ready_ptr: rp,
                    epoch,
                    done0: false,
                    done1: false,
                };
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the two engram flag words are signalled together for one step, and the second store offset belongs to the same release"
                )]
                // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
                unsafe {
                    uva_store_release(rp.add(1), epoch);
                }
                guard.done1 = true;
            }
            // Queue optional logit mask + stochastic top-p sampling on `self.stream` BEFORE syncing
            // (eliminates the second CPU-GPU sync round-trip on T > 0 or constrained steps!).
            if self.head_weight.is_some() {
                let s = self.stream.raw();
                let vocab = ds41::VOCAB_SIZE;
                if mask_rows > 0 {
                    let (row_off, n_mask) = if mask_rows == 1 && b > 1 {
                        (b - 1, 1)
                    } else {
                        (0, b.min(mask_rows))
                    };
                    // SAFETY: `row_off * vocab` is within `[0, b * vocab)` of `scratch.logits`.
                    let logits_ptr = unsafe { self.scratch.logits.as_ptr().cast_mut().add(row_off * vocab) };
                    let mask_ptr = self.scratch.d_logit_mask.as_ptr();
                    // SAFETY: `logits_ptr` holds `[n_mask, vocab]` F32 on HBM and `mask_ptr` holds `[n_mask, LOGIT_MASK_WORDS]` U32 in Grace UVA.
                    let rc = unsafe {
                        ffi::ds_apply_logit_mask_f32(
                            logits_ptr,
                            mask_ptr,
                            crate::nums::count_i32(n_mask),
                            crate::nums::count_i32(vocab),
                            s,
                        )
                    };
                    check_cuda(rc, "apply_logit_mask_f32")?;
                    if is_greedy {
                        // SAFETY: `scratch.logits` and `scratch.out_ids` are valid for `b` rows on `s`.
                        let rc_am = unsafe {
                            ffi::ds_argmax_f32(
                                self.scratch.logits.as_ptr().cast_mut(),
                                self.scratch.out_ids.as_mut_ptr(),
                                crate::nums::count_i32(b),
                                crate::nums::count_i32(vocab),
                                s,
                            )
                        };
                        check_cuda(rc_am, "argmax_masked")?;
                    }
                }
                if !is_greedy {
                    let temps_uva = self.scratch.d_sample_temps.as_mut_slice();
                    let top_ps_uva = self.scratch.d_sample_top_ps.as_mut_slice();
                    let rng_u_uva = self.scratch.d_sample_rng_u.as_mut_slice();
                    for i in 0..b {
                        temps_uva[i] = temperatures[i];
                        top_ps_uva[i] = top_ps[i];
                        rng_u_uva[i] = next_uniform_f32(&mut rng_states[i]);
                    }
                    std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                    // SAFETY: all sampler slabs are live UVA/HBM buffers owned by this runner.
                    let rc_s = unsafe {
                        ffi::ds_sample_top_p_f32(
                            self.scratch.logits.as_ptr(),
                            self.scratch.d_sample_temps.as_ptr(),
                            self.scratch.d_sample_top_ps.as_ptr(),
                            self.scratch.d_sample_rng_u.as_ptr(),
                            self.scratch.out_ids.as_mut_ptr(),
                            crate::nums::count_i32(b),
                            crate::nums::count_i32(vocab),
                            s,
                        )
                    };
                    check_cuda(rc_s, "ds_sample_top_p_f32")?;
                }
                if !batch_reject_rows.is_empty() {
                    let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                    let k_prob_draft = ds41::DSPARK_BLOCK_SIZE;
                    for row in batch_reject_rows {
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "offset arithmetic and launcher are one stream-ordered step"
                            )]
                            // SAFETY: live HBM/UVA slabs owned by `self` and sized for `B <= 8, k <= 5`.
                            unsafe {
                                ffi::ds_dspark_reject_sample_k_reuse_f32(
                                    self.scratch.logits.as_ptr().add(row.row_off * vocab),
                                    dsp.draft_logits_batch
                                        .as_ptr()
                                        .add(row.stream_idx * k_prob_draft * vocab),
                                    dsp.d_batch_draft_ids
                                        .as_ptr()
                                        .add(row.stream_idx * k_prob_draft),
                                    dsp.d_reject_params.as_ptr().add(row.stream_idx * 8),
                                    dsp.d_reject_tokens
                                        .as_ptr()
                                        .cast_mut()
                                        .add(row.stream_idx * 6),
                                    dsp.d_reject_count
                                        .as_ptr()
                                        .cast_mut()
                                        .add(row.stream_idx),
                                    count_i32(row.k_steps),
                                    count_i32(12 + row.stream_idx * k_prob_draft),
                                    count_i32(vocab),
                                    s,
                                )
                            },
                            "ds_dspark_reject_sample_k_reuse_f32",
                        )?;
                    }
                }
                let _ = self.stream.is_idle();
            }
            // Overlap previous-step CPU post-processing (token channel delivery, metrics, stats)
            // directly behind GPU execution of layers 14..39 + sampling!
            post_step_hook();
            flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
        } else {
            post_step_hook();
            if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
            }
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the two engram flag words are signalled together for one step, and the second store offset belongs to the same release"
            )]
            // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
            unsafe {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                uva_store_release(rp, epoch);
                uva_store_release(rp.add(1), epoch);
            }
            let n_layers = self.layers.len();
            for lid in 0..n_layers {
                self.record_layer_pre_moe(lid, b, true, &self.stream)?;
                self.record_layer_post_moe_opts(lid, b, true, lm_head_mode, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, true, st)?;
                    self.record_layer_post_moe_opts(lid, b, true, lm_head_mode, st)?;
                }
                Ok(())
            })?;
            if use_prog {
                self.real_graphs_prog.insert(b, graph);
            } else {
                self.real_graphs.insert(b, graph);
            }
            if self.head_weight.is_some() {
                let s = self.stream.raw();
                let vocab = ds41::VOCAB_SIZE;
                if mask_rows > 0 {
                    let (row_off, n_mask) = if mask_rows == 1 && b > 1 {
                        (b - 1, 1)
                    } else {
                        (0, b.min(mask_rows))
                    };
                    // SAFETY: `row_off * vocab` is within `[0, b * vocab)` of `scratch.logits`.
                    let logits_ptr = unsafe { self.scratch.logits.as_ptr().cast_mut().add(row_off * vocab) };
                    // SAFETY: `logits_ptr` and `d_logit_mask` are live HBM/UVA slabs owned by this runner.
                    let rc = unsafe {
                        ffi::ds_apply_logit_mask_f32(
                            logits_ptr,
                            self.scratch.d_logit_mask.as_ptr(),
                            crate::nums::count_i32(n_mask),
                            crate::nums::count_i32(vocab),
                            s,
                        )
                    };
                    check_cuda(rc, "apply_logit_mask_f32")?;
                    if is_greedy {
                        // SAFETY: `scratch.logits` and `scratch.out_ids` are valid for `b` rows on `s`.
                        let rc_am = unsafe {
                            ffi::ds_argmax_f32(
                                self.scratch.logits.as_ptr().cast_mut(),
                                self.scratch.out_ids.as_mut_ptr(),
                                crate::nums::count_i32(b),
                                crate::nums::count_i32(vocab),
                                s,
                            )
                        };
                        check_cuda(rc_am, "argmax_masked")?;
                        self.stream.sync()?;
                    }
                }
                if !is_greedy {
                    let mut tmp = vec![0u32; b];
                    self.sample_logits_on_gpu(b, temperatures, top_ps, rng_states, &mut tmp)?;
                }
                if !batch_reject_rows.is_empty() {
                    let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                    let k_prob_draft = ds41::DSPARK_BLOCK_SIZE;
                    for row in batch_reject_rows {
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "offset arithmetic and launcher are one stream-ordered step"
                            )]
                            // SAFETY: live HBM/UVA slabs owned by `self` and sized for `B <= 8, k <= 5`.
                            unsafe {
                                ffi::ds_dspark_reject_sample_k_reuse_f32(
                                    self.scratch.logits.as_ptr().add(row.row_off * vocab),
                                    dsp.draft_logits_batch
                                        .as_ptr()
                                        .add(row.stream_idx * k_prob_draft * vocab),
                                    dsp.d_batch_draft_ids
                                        .as_ptr()
                                        .add(row.stream_idx * k_prob_draft),
                                    dsp.d_reject_params.as_ptr().add(row.stream_idx * 8),
                                    dsp.d_reject_tokens
                                        .as_ptr()
                                        .cast_mut()
                                        .add(row.stream_idx * 6),
                                    dsp.d_reject_count
                                        .as_ptr()
                                        .cast_mut()
                                        .add(row.stream_idx),
                                    count_i32(row.k_steps),
                                    count_i32(12 + row.stream_idx * k_prob_draft),
                                    count_i32(vocab),
                                    s,
                                )
                            },
                            "ds_dspark_reject_sample_k_reuse_f32",
                        )?;
                    }
                    self.stream.sync()?;
                }
            }
        }
        if !self.pending_swaps.is_empty() || b <= 16 {
            flight.set_subop(FlightSubop::HotSwap);
            let max_sw = if b == 6 {
                12
            } else if b <= 8 {
                4
            } else if b <= 16 {
                20
            } else {
                0
            };
            let min_h = if b <= 6 { 1 } else { 2 };
            self.step_async_hot_swap(max_sw, min_h)?;
        }

        let mut next_tokens = vec![0u32; b];
        if self.head_weight.is_some() {
            next_tokens.copy_from_slice(&self.scratch.out_ids.as_slice()[..b]);
            self.validate_output_tokens("forward_real_step", &next_tokens)?;
        }
        self.step_arena.reset();
        Ok(next_tokens)
    }

    /// Execute ONE fused B=6 stochastic verify + on-GPU exact DSpark-5 rejection-sampling step in
    /// ONE CUDA Graph launch (`verify_prob_graph_b6`):
    /// - Skips dead `argmax` on Layer 39
    /// - Overlaps `ds_dspark_reject_sample_f32` on `stream` with `dspark_seed_wkv_aux` on `aux_stream`
    /// - Eliminates 1 full CPU-GPU `stream.sync()` + 9 ungraphed kernel launches per decode step!
    #[expect(
        clippy::too_many_arguments,
        reason = "the B=6 verifi step needs the row shape, positions, KV table and stream in one call site"
    )]    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub(super) fn forward_real_verify_prob_b6(
        &mut self,
        token_ids: &[u32; 6],
        pos_ids: &[i32; 6],
        seq_slots: &[i32; 6],
        engram_histories: &[[i64; 3]; 6],
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> Result<(usize, [u32; 6])> {
        let b = 6usize;
        let dummy_temps = [0.0f32; 6];
        let dummy_top_ps = [1.0f32; 6];
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            &dummy_temps,
            &dummy_top_ps,
            self.scratch.max_batch,
            self.scratch.max_seq_len,
        )?;
        self.flush_async_prefill()?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, b);
        flight.set_subop(FlightSubop::GpuExec);

        // 1. Ensure paged KV blocks are mapped & exclusively owned (CoW partial tail if shared),
        //    then write ATS-coherent UVA inputs, epoch, AND rejection sampler params BEFORE graph launch!
        self.ensure_kv_pages_writable_batch(pos_ids, seq_slots)?;
        self.engram_epoch = self.engram_epoch.wrapping_add(1);
        if self.engram_epoch == 0 {
            self.engram_epoch = 1;
        }
        let epoch = self.engram_epoch;
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);
        {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let p = dsp.d_reject_params.as_mut_slice();
            p[0] = temperature;
            p[1] = top_p;
            for i in 0..5 {
                p[2 + i] = next_uniform_f32(rng_state);
            }
            p[7] = next_uniform_f32(rng_state);
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
        unsafe {
            uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
        }

        let gather_engram = |eng_idx: usize,
                             ptrs: [(usize, usize, usize, usize); 2],
                             hasher: &EngramHasher,
                             engram_emb_uva: &mut [UvaPinnedBuf<u16>; 2]|
         -> Result<()> {
            let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
            let (w_bytes, s_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                    std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                )
            };
            let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            let out_bf16: &mut [bf16] =
                alined_slice_mut(out_u16).context("engram bf16 gather destination")?;
            hasher.hash_and_gather_dequant_bf16(
                eng_idx,
                token_ids,
                engram_histories,
                w_bytes,
                s_bytes,
                out_bf16,
            )
        };

        let has_graph = self
            .dspark
            .as_ref()
            .is_some_and(|d| d.verify_prob_graph_b6.is_some());
        if has_graph {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.dspark
                .as_ref()
                .expect("dspark loaded for the B=6 verifi-graph path")
                .verify_prob_graph_b6
                .as_ref()
                .expect("the B=6 verifi-prob graph was captured at load")                .launch(&self.stream)?;
            let _ = self.stream.is_idle();
            flight.set_subop(FlightSubop::EngramGather);
            if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                let mut guard = EngramFlagGuard {
                    ready_ptr: rp,
                    epoch,
                    done0: false,
                    done1: false,
                };
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the two engram flag words are signalled together for one step, and the second store offset belongs to the same release"
                )]
                // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
                unsafe {
                    uva_store_release(rp.add(1), epoch);
                }
                guard.done1 = true;
            }
            flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
        } else {
            if let (Some(ptrs), Some(hasher)) = (self.engram_table_ptrs, self.engram_hasher.as_deref()) {
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
            }
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the two engram flag words are signalled together for one step, and the second store offset belongs to the same release"
            )]
            // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
            unsafe {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                uva_store_release(rp, epoch);
                uva_store_release(rp.add(1), epoch);
            }
            let n_layers = self.layers.len();
            for lid in 0..n_layers {
                self.record_layer_pre_moe(lid, b, true, &self.stream)?;
                self.record_layer_post_moe_opts(lid, b, true, LmHeadMode::DsparkRejectB6, &self.stream)?;
            }
            self.stream.sync()?;
            let graph = CudaGraphExec::capture(&self.stream, |st| {
                for lid in 0..n_layers {
                    self.record_layer_pre_moe(lid, b, true, st)?;
                    self.record_layer_post_moe_opts(lid, b, true, LmHeadMode::DsparkRejectB6, st)?;
                }
                Ok(())
            })?;
            self.dspark
                .as_mut()
                .expect("dspark loaded for the B=6 verifi-graph path")
                .verify_prob_graph_b6 = Some(graph);        }

        // Kick async hot-swaps AFTER sync so DMA overlaps behind next step's draft_prob_graph!
        flight.set_subop(FlightSubop::HotSwap);
        self.step_async_hot_swap(12, 1)?;

        let (cnt, toks) = {
            let dsp = self.dspark.as_ref().expect("dspark loaded for the rejet path");            let cnt = id_usize(dsp.d_reject_count.as_slice()[0]).clamp(1, 6);
            let mut toks = [0u32; 6];
            toks.copy_from_slice(&dsp.d_reject_tokens.as_slice()[..6]);
            (cnt, toks)
        };
        self.validate_output_tokens("dspark_verify_prob_b6", &toks[..cnt])?;
        self.step_arena.reset();
        Ok((cnt, toks))
    }

    /// Execute ONE intermediate prompt-prefill chunk (`!is_final`):
    /// - Replays `real_prefill_graphs[&b]` (skips dead Layer-39 attention/MoE, `final_norm`,
    ///   `[b, 129280]` LM head, and `argmax` while populating exact KV/compressor/indexer/DSpark-hidden state)
    /// - Overlaps Grace-CPU Engram gathers (L1 & L14) behind GPU L0..L13
    /// - Commits completed hot-swaps promptly and throttles new hot-swap scans to every 4th chunk
    ///   (`max_sw = 12, min_h = 2`) to eliminate per-chunk NVLink-C2C DMA thrashing & host scans
    /// - Skips `out_ids` / `logits` readback and sampling completely!
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub fn forward_real_prefill_step(
        &mut self,
        token_ids: &[u32],
        pos_ids: &[i32],
        seq_slots: &[i32],
        engram_histories: &[[i64; 3]],
    ) -> Result<()> {
        let b = token_ids.len();
        let dummy_temps = [0.0f32; MAX_RUNNER_TOKENS];
        let dummy_top_ps = [1.0f32; MAX_RUNNER_TOKENS];
        validate_forward_real_step_inputs(
            token_ids,
            pos_ids,
            seq_slots,
            engram_histories,
            &dummy_temps[..b.min(MAX_RUNNER_TOKENS)],
            &dummy_top_ps[..b.min(MAX_RUNNER_TOKENS)],
            self.scratch.max_batch,
            self.scratch.max_seq_len,
        )?;
        self.flush_async_prefill()?;
        self.ensure_kv_pages_writable_batch(pos_ids, seq_slots)?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillSmall, b);
        flight.set_subop(FlightSubop::GpuExec);

        self.engram_epoch = self.engram_epoch.wrapping_add(1);
        if self.engram_epoch == 0 {
            self.engram_epoch = 1;
        }
        let epoch = self.engram_epoch;
        self.scratch.d_token_ids.as_mut_slice()[..b].copy_from_slice(token_ids);
        self.scratch.d_pos_ids.as_mut_slice()[..b].copy_from_slice(pos_ids);
        self.scratch.d_seq_slots.as_mut_slice()[..b].copy_from_slice(seq_slots);
        // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
        unsafe {
            uva_store_release(self.scratch.d_engram_expected.as_mut_ptr(), epoch);
        }

        let gather_engram = |eng_idx: usize,
                             ptrs: [(usize, usize, usize, usize); 2],
                             hasher: &EngramHasher,
                             engram_emb_uva: &mut [UvaPinnedBuf<u16>; 2]|
         -> Result<()> {
            let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: `self.store` owns the underlying immutable mmaps for the full lifetime of `self`.
            let (w_bytes, s_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                    std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                )
            };
            let out_u16 = &mut engram_emb_uva[eng_idx].as_mut_slice()
                [..b * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM];
            let out_bf16: &mut [bf16] =
                alined_slice_mut(out_u16).context("engram bf16 gather destination")?;
            hasher.hash_and_gather_dequant_bf16(
                eng_idx,
                token_ids,
                engram_histories,
                w_bytes,
                s_bytes,
                out_bf16,
            )
        };

        if self.real_prefill_graphs.contains_key(&b) {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.real_prefill_graphs[&b].launch(&self.stream)?;
            let _ = self.stream.is_idle();
            if let (Some(ptrs), Some(hasher)) =
                (self.engram_table_ptrs, self.engram_hasher.as_deref())
            {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                let mut guard = EngramFlagGuard {
                    ready_ptr: rp,
                    epoch,
                    done0: false,
                    done1: false,
                };
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
                unsafe {
                    uva_store_release(rp, epoch);
                }
                guard.done0 = true;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the two engram flag words are signalled together for one step, and the second store offset belongs to the same release"
                )]
                // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
                unsafe {
                    uva_store_release(rp.add(1), epoch);
                }
                guard.done1 = true;
            }
            self.stream.sync()?;
        } else {
            if let (Some(ptrs), Some(hasher)) =
                (self.engram_table_ptrs, self.engram_hasher.as_deref())
            {
                gather_engram(0, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
                gather_engram(1, ptrs, hasher, &mut self.scratch.engram_emb_uva)?;
            }
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the two engram flag words are signalled together for one step, and the second store offset belongs to the same release"
            )]
            // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
            unsafe {
                let rp = self.scratch.d_engram_ready.as_mut_ptr();
                uva_store_release(rp, epoch);
                uva_store_release(rp.add(1), epoch);
            }
            self.record_real_prefill_step(b, &self.stream)?;
            self.stream.sync()?;
            let graph =
                CudaGraphExec::capture(&self.stream, |st| self.record_real_prefill_step(b, st))?;
            self.real_prefill_graphs.insert(b, graph);
        }

        if !self.is_probe_mode && !self.in_warmup {
            if !self.pending_swaps.is_empty() {
                self.commit_completed_hot_swaps()?;
            }
            self.prefill_swap_tick = self.prefill_swap_tick.wrapping_add(1);
            if b <= 16 && self.prefill_swap_tick.is_multiple_of(4) {
                self.step_async_hot_swap(12, 2)?;
            }
        }

        self.step_arena.reset();
        Ok(())
    }

    /// Record `DSpark` KV seeding (`main_proj + main_norm + 3x (wkv + kv_norm_rope_scatter)`).
    pub(super) fn record_dspark_seed(&self, n_tokens: usize, stream: &CudaStream) -> Result<()> {
        let Some(ref dsp) = self.dspark else {
            return Ok(());
        };
        let s = stream.raw();
        let d = count_i32(ds41::HIDDEN_SIZE);
        check_cuda(
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    dsp.main_hidden.as_ptr(),
                    dsp.main_proj.weight.as_ptr(),
                    dsp.main_proj.scale_swizzled.as_ptr(),
                    dsp.main_x_raw.as_ptr().cast_mut(),
                    count_i32(n_tokens),
                    count_i32(dsp.main_proj.n),
                    count_i32(dsp.main_proj.k),
                    s,
                )
            },
            "dspark_main_proj",
        )?;
        check_cuda(
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            unsafe {
                ffi::ds_rmsnorm_bf16(
                    dsp.main_x_raw.as_ptr(),
                    dsp.main_norm.as_ptr(),
                    dsp.main_x.as_ptr().cast_mut(),
                    count_i32(n_tokens),
                    d,
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "dspark_main_norm",
        )?;
        for (m_lid, layer) in dsp.layers.iter().enumerate() {
            let win_off = m_lid * self.scratch.max_batch * WINDOW_RING_CAP * super::WIN_KV_BYTES;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    if m_lid == 0 {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            dsp.main_x.as_ptr(),
                            layer.wkv.weight.as_ptr(),
                            layer.wkv.scale_swizzled.as_ptr(),
                            dsp.main_kv_raw.as_ptr().cast_mut(),
                            count_i32(n_tokens),
                            count_i32(layer.wkv.n),
                            count_i32(layer.wkv.k),
                            s,
                        )
                    } else {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wkv.weight.as_ptr(),
                            layer.wkv.scale_swizzled.as_ptr(),
                            dsp.main_kv_raw.as_ptr().cast_mut(),
                            count_i32(n_tokens),
                            count_i32(layer.wkv.n),
                            count_i32(layer.wkv.k),
                            s,
                        )
                    }
                },
                "dspark_seed_wkv",
            )?;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                        dsp.main_kv_raw.as_ptr(),
                        count_i32(ds41::HEAD_DIM),
                        layer.kv_norm.as_ptr(),
                        self.rope_cos_sin_sw.as_ptr(),
                        dsp.d_seed_pos.as_ptr(),
                        dsp.d_seed_slots.as_ptr(),
                        dsp.window_kv.as_ptr().cast_mut().add(win_off),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(n_tokens),
                        count_i32(ds41::HEAD_DIM),
                        count_i32(ds41::QK_ROPE_HEAD_DIM),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "dspark_seed_kv_scatter",
            )?;
        }
        Ok(())
    }

}
