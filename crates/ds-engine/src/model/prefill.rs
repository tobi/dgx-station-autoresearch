/// Return of one exact `DSpark-5` decode step: the emited tokens, the updated Engram history, the
/// number of accepted drafts, and `[draft_us, verify_us, 0]` for the trace.
pub(crate) type DsparkDecodeReturn = Result<(Vec<u32>, [i64; 3], usize, [u64; 3])>;

/// Batched twin of [`DsparkDecodeReturn`], one entry per decoded row.
pub(crate) type DsparkBatchDecodeReturn = Result<Vec<(Vec<u32>, [i64; 3], usize, [u64; 3])>>;

use crate::nums::{    addr_ptr, addr_ptr_mut, byte_u8, count_i32, dim_usize, id_usize, idx_usize, ptr_usize,
    ptr_usize_mut, total_u64,
};

use super::{ensure, Result, Gb300ModelRunner, Context, prefill_chunk_needs_dspark_seed, FlightGuard, FlightPhase, FlightSubop, PREFIX_WIN_BLOCK, ds41, PREFILL_DSPARK_TAIL_M, WINDOW_RING_CAP, CED_ENCODER_LAYERS, CedWindowShape, MAX_PREFIX_WIN_BLOCKS_PER_SNAP, MAX_WIN_BOUNCE_SLOTS, MAX_MTP_BOUNCE_SLOTS, hash_prefill_tokens, bf16, check_cuda, ffi, PREFILL_WIN_RING, prefill_indexer_compact_plan, size_f32, PREFILL_STAGE_MAX_PER_BANK, Ordering, EXP_STRIDE, PendingWinBlock, PrefetchedEngram, Instant, DsparkBatchItem, next_uniform_f32};

impl Gb300ModelRunner {
    /// Maximum prompt prefill chunk size supported by this runner (`512` with `PrefillScratch`, else `<= 16`).
    #[inline]
    pub fn max_prefill_chunk(&self) -> usize {
        self.prefill_scratch
            .as_ref()
            .map_or_else(|| self.scratch.max_batch.min(16), |p| p.max_m)
    }

    /// Causal multi-token prompt prefill chunk (`tokens.len() <= max_prefill_chunk()`) for one `seq_slot`.
    /// Dispatches `k <= 16` to the warm CUDA-Graph path (taking the intermediate-prefill fast path
    /// when `!is_final`) and `17..=512` to the dedicated large-chunk Tensor Core MXFP4 `MoE` + `FlashMLA`
    /// path (capturing crossed 128-token `WindowBlock`s internally, skipping intermediate LM head,
    /// and seeding `DSpark` KV when needed).
    /// Returns `(last_predicted_token_if_final, final_engram_hist)`.
    #[inline]
    pub fn has_vision(&self) -> bool {
        self.vision.is_some()
    }

    /// Encodes each prepared image into an `Arc`-shared `EncodedImage` span for the Layer-0 `h_hc`
    /// injection, reusing the LRU cache for a repited image.
    ///
    /// # Errors
    ///
    /// Fails when the vision encoder is not loaded in this engine, and propagates the devic error
    /// of the `ViT` + Aligner launchers.
    pub fn encode_images(
        &self,
        images: &[ds_frontend::PreparedImage],
    ) -> Result<Vec<crate::vision::EncodedImage>> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let vis = self
            .vision
            .as_ref()
            .context("vision encoder not loaded in this engine")?;
        let mut out = Vec::with_capacity(images.len());
        for img in images {
            out.push(vis.encode_image(img, &self.stream)?);
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "the prefill chunk needs the slot, the strip range, the tokens, the Engram history and the stream in one call site"
    )]    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    /// Causal multi-token prompt prefill chunk for one `seq_slot`, dispatching `k <= 16` to the warm
    /// CUDA-Graph path and `17..=512` to the large-chunk Tensor Core MXFP4 `MoE` + `FlashMLA` path.
    ///
    /// Returns `(last_predicted_token_if_final, final_engram_hist)`.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of any launcher on the prefill path, and fials when the runner is
    /// not sized for `start_pos + tokens.len()`.
    pub fn forward_real_prefill_chunk(
        &mut self,
        seq_slot: i32,
        start_pos: usize,
        tokens: &[u32],
        next_tokens: Option<&[u32]>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        encoded_images: Option<&[crate::vision::EncodedImage]>,
        rng_state: &mut u64,
    ) -> Result<(Option<u32>, [i64; 3])> {
        let k = tokens.len();
        let max_k = self.max_prefill_chunk();
        ensure!(k > 0 && k <= max_k, "prefill chunk {k} must be in 1..={max_k}");
        let has_img = encoded_images.is_some_and(|imgs| !imgs.is_empty());
        // Keep short prompts (k < 64) on the warm B<=16 CUDA-Graph path for lowest short-TTFT
        // and hot-swap warmup; dispatch large chunks (or any chunk with image spans) to PrefillScratch.
        if (k >= 64 || has_img) && self.prefill_scratch.is_some() {
            let (tok, final_hist) = self.forward_real_prefill_large(
                seq_slot,
                start_pos,
                tokens,
                next_tokens,
                init_hist,
                temperature,
                top_p,
                is_final,
                prompt_len,
                shared_target,
                encoded_images,
                rng_state,
            )?;
            return Ok((if is_final { Some(tok) } else { None }, final_hist));
        }
        let seed_dspark =
            is_final || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target);
        ensure!(k <= 16, "prefill chunk {k} > 16 without PrefillScratch");
        let mut pos_ids = [0i32; 16];
        let mut seq_slots = [seq_slot; 16];
        let mut hists = [[0i64; 3]; 16];
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut cur_h = init_hist;
        for i in 0..k {
            pos_ids[i] = count_i32(start_pos + i);
            seq_slots[i] = seq_slot;
            hists[i] = cur_h;
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |h| h.compress_id(tokens[i]));
            cur_h = [cur_h[1], cur_h[2], cid];
        }

        let pred_tok = if is_final {
            let mut temps = [0.0f32; 16];
            let mut top_ps = [1.0f32; 16];
            temps[k - 1] = temperature;
            top_ps[k - 1] = top_p;
            let preds = self.forward_real_step(
                tokens,
                &pos_ids[..k],
                &seq_slots[..k],
                &hists[..k],
                &temps[..k],
                &top_ps[..k],
                rng_state,
            )?;
            Some(preds[k - 1])
        } else {
            self.forward_real_prefill_step(
                tokens,
                &pos_ids[..k],
                &seq_slots[..k],
                &hists[..k],
            )?;
            None
        };

        if seed_dspark {
            self.dspark_seed_kv(seq_slot, count_i32(start_pos), k)?;
        }
        Ok((pred_tok, cur_h))
    }

    /// Dedicated large-chunk (`64 <= k <= PREFILL_MAX_M = 2048`) causal prefill path using
    /// `PrefillScratch` (512-token attention/Engram/shared strips + full-chunk 2048-token split
    /// HBM + 2-bank Copy-Engine-staged cold MXFP4 `MoE` with fused W13+SwiGLU), 2560-slot per-layer
    /// window ring staging, inline 128-token `WindowBlock` capture, L39 post-KV skip on `!is_final`,
    /// and last-token-only LM head on final chunks.
    #[expect(
        clippy::too_many_arguments,
        reason = "the large-chunk prefill needs the slot, the strip range, the tokens, the Engram history and the stream in one call site"
    )]    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    /// Large-chunk prompt prefill: `M = tokens.len() <= 8192` rows through the Tensor Core MXFP4
    /// `MoE`, fused `FlashMLA` prefill attention, and the `DSpark` KV seed at the chunk tail.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of any launcher on the strip path and of the Engram prefetch, and
    /// fials when the strip plan does not fit the allocator's `M <= max_m`.
    pub(super) fn forward_real_prefill_large(
        &mut self,
        seq_slot: i32,
        start_pos: usize,
        tokens: &[u32],
        next_tokens: Option<&[u32]>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        is_final: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        encoded_images: Option<&[crate::vision::EncodedImage]>,
        rng_state: &mut u64,
    ) -> Result<(u32, [i64; 3])> {
        let k = tokens.len();
        ensure!(
            seq_slot >= 0 && idx_usize(seq_slot) < self.scratch.max_batch,
            "prefill seq_slot ({seq_slot}) out of bounds [0, {})",
            self.scratch.max_batch
        );
        let seq_slot_u = idx_usize(seq_slot);
        ensure!(
            start_pos + k <= self.scratch.max_seq_len,
            "prefill range [{start_pos}..{}) exceeds max_seq_len ({})",
            start_pos + k,
            self.scratch.max_seq_len
        );

        // Commit any background hot-swaps completed before this chunk so expert tables stay consistent.
        if !self.pending_swaps.is_empty() {
            self.commit_completed_hot_swaps()?;
        }
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillLarge, k);
        flight.set_subop(FlightSubop::EngramGather);

        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut hists = Vec::with_capacity(k);
        let mut cur_h = init_hist;
        for &tid in tokens {
            hists.push(cur_h);
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |h| h.compress_id(tid));
            cur_h = [cur_h[1], cur_h[2], cid];
        }

        let n_layers = self.layers.len();
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let win_blk_elems = n_layers * blk_elems;
        let mtp_blk_elems = ds41::NUM_MTP_LAYERS * blk_elems;
        let strip_m = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some")
            .strip_m;
        let need_dspark_seed = self.dspark.is_some()
            && (self.in_warmup
                || is_final
                || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target));
        let dspark_tail_m = k.min(PREFILL_DSPARK_TAIL_M.min(strip_m));
        let dspark_tail_off = k - dspark_tail_m;

        // Lossless CED TerminalPrefill: only layers 2, 8, 14, 20 write compressed MLA KV;
        // layers 21..39 read layer-20 compressed KV and write only sliding-window-128 KV.
        // Skipping layers 21..39 is sound once `guard_tokens` = `(n_layers - 21) * 128 + 256 = 2,688`
        // tokens remain before `prompt_len` (covering the 19-layer causal cone + 256-slot tail ring).
        let ced_shape = CedWindowShape::for_model(n_layers);
        let encoder_only_chunk = ced_shape.is_encoder_only_chunk(
            start_pos,
            k,
            prompt_len,
            shared_target.is_some(),
            is_final || self.in_warmup,
        );
        if encoder_only_chunk {
            if let Some(flag) = self.slot_encoder_only_skipped.get_mut(seq_slot_u) {
                *flag = true;
            }
            if let Some(cov) = self.slot_ring_cov.get_mut(seq_slot_u) {
                cov.record_encoder_only_skip(start_pos.saturating_add(k), ced_shape);
            }
        }
        let slot_skipped_dec = self
            .slot_encoder_only_skipped
            .get(seq_slot_u)
            .copied()
            .unwrap_or(false);
        let existing_blocks = self.slot_total_win_blocks(seq_slot_u);
        let block_ids = if self.is_probe_mode || self.in_warmup {
            Vec::new()
        } else {
            ced_shape.completed_window_blocks(
                existing_blocks,
                start_pos,
                k,
                prompt_len,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
                encoder_only_chunk || slot_skipped_dec,
            )
        };
        debug_assert!(block_ids.len() <= MAX_WIN_BOUNCE_SLOTS, "the staging capacity must hold the request");
        let mut block_mtp_slots: Vec<Option<usize>> = Vec::with_capacity(block_ids.len());
        let mut next_mtp_slot = 0usize;
        for &b_idx in &block_ids {
            let blk_start = b_idx * PREFIX_WIN_BLOCK;
            if need_dspark_seed
                && blk_start >= start_pos + dspark_tail_off
                && next_mtp_slot < MAX_MTP_BOUNCE_SLOTS
            {
                block_mtp_slots.push(Some(next_mtp_slot));
                next_mtp_slot += 1;
            } else {
                block_mtp_slots.push(None);
            }
        }

        // Claim the next reusable pinned bounce bank and drain ONLY its older DMA (already finished
        // from 2 chunks ago -> plain Grace Vec<u16> copy, ZERO per-block cudaHostAlloc / stream.sync!).
        let wb_bank_idx = if block_ids.is_empty() {
            None
        } else if let Some(ref mut pool) = self.win_bounce {
            let b_idx = pool.next_bank;
            pool.drain_bank(b_idx, &mut self.slot_win_blocks)?;
            pool.next_bank = b_idx ^ 1;
            Some(b_idx)
        } else {
            None
        };

        // 1. Claim the ping-pong PrefillInputBank (reusing cross-chunk prefetched Engram if the
        //    previous chunk already gathered it into this bank behind 350ms of GPU compute!) and
        //    schedule next-chunk Engram prefetch into the alternate bank on the same worker thread.
        let cur_tokens_hash = hash_prefill_tokens(tokens);
        let engram_table_ptrs = self.engram_table_ptrs;
        let engram_hasher = self.engram_hasher.as_deref();
        let can_engram = engram_table_ptrs.is_some() && engram_hasher.is_some();
        let (in_bank_idx, engram_dst_ptrs, engram_prefetched, next_prefetch_plan) = {
            let prefill = self
                .prefill_scratch
                .as_mut()
                .expect("prefill_scratch checked Some");
            ensure!(
                k <= prefill.max_m,
                "prefill k={k} exceeds PrefillScratch max_m={}",
                prefill.max_m
            );
            let pref_opt = prefill.prefetched_engram.take();
            let (idx, hit) = match pref_opt {
                Some(pref)
                    if can_engram
                        && !self.in_warmup
                        && !self.is_probe_mode
                        && pref.seq_slot == seq_slot
                        && pref.start_pos == start_pos
                        && pref.len == k
                        && pref.init_hist == init_hist
                        && pref.tokens_hash == cur_tokens_hash =>
                {
                    prefill.input_bank_idx = pref.bank_idx ^ 1;
                    (pref.bank_idx, true)
                }
                _ => {
                    let i = prefill.input_bank_idx;
                    prefill.input_bank_idx = i ^ 1;
                    (i, false)
                }
            };
            {
                let bank = &mut prefill.input_banks[idx];
                if bank.in_flight {
                    bank.done_ev.sync()?;
                    bank.in_flight = false;
                }
                bank.d_token_ids.as_mut_slice()[..k].copy_from_slice(tokens);
                let pos_sl = bank.d_pos_ids.as_mut_slice();
                let slot_sl = bank.d_seq_slots.as_mut_slice();
                for i in 0..k {
                    pos_sl[i] = count_i32(start_pos + i);
                    slot_sl[i] = seq_slot;
                }
            }
            let ptrs = [
                prefill.input_banks[idx].engram_emb_uva[0].as_mut_slice().as_mut_ptr(),
                prefill.input_banks[idx].engram_emb_uva[1].as_mut_slice().as_mut_ptr(),
            ];
            let next_plan = if can_engram && !self.in_warmup && !self.is_probe_mode && !is_final {
                next_tokens.and_then(|nt| {
                    if nt.len() >= 64 && nt.len() <= prefill.max_m {
                        let nb_idx = idx ^ 1;
                        let nb = &mut prefill.input_banks[nb_idx];
                        let need_sync = nb.in_flight;
                        let n_ptrs = [
                            ptr_usize_mut(nb.engram_emb_uva[0].as_mut_slice().as_mut_ptr()),
                            ptr_usize_mut(nb.engram_emb_uva[1].as_mut_slice().as_mut_ptr()),
                        ];
                        Some((nb_idx, need_sync, n_ptrs, nt, hash_prefill_tokens(nt)))
                    } else {
                        None
                    }
                })
            } else {
                None
            };
            (idx, ptrs, hit, next_plan)
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        let engram_elems = k * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
        let engram_dst_addrs = [ptr_usize(engram_dst_ptrs[0]), ptr_usize(engram_dst_ptrs[1])];
        let cur_engram_done = !can_engram || engram_prefetched;
        let engram_ready = [
            std::sync::atomic::AtomicBool::new(cur_engram_done),
            std::sync::atomic::AtomicBool::new(cur_engram_done),
        ];
        let engram_err: parking_lot::Mutex<Option<anyhow::Error>> = parking_lot::Mutex::new(None);
        let next_prefetched_ok = std::sync::atomic::AtomicBool::new(false);
        let wait_engram = |eng_idx: usize| -> Result<()> {
            while !engram_ready[eng_idx].load(std::sync::atomic::Ordering::Acquire) {
                std::thread::yield_now();
            }
            if let Some(err) = engram_err.lock().take() {
                return Err(err);
            }
            Ok(())
        };

        // 2. Execute all 40 layers while a scoped background thread runs 72-core Grace NEON Engram
        //    gathers for Layer 1 (eng_idx=0) and Layer 14 (eng_idx=1) completely off the Layer 0/1
        //    GPU submission critical path!
        flight.set_subop(FlightSubop::GpuExec);
        let prefill = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some");
        let in_bank = &prefill.input_banks[in_bank_idx];
        let win_bounce_win_ptr: *mut u16 = wb_bank_idx
            .and_then(|bi| self.win_bounce.as_ref().map(|p| p.banks[bi].window_kv.as_ptr().cast_mut()))
            .unwrap_or(std::ptr::null_mut());
        let win_bounce_mtp_ptr: *mut u16 = wb_bank_idx
            .and_then(|bi| self.win_bounce.as_ref().map(|p| p.banks[bi].mtp_window_kv.as_ptr().cast_mut()))
            .unwrap_or(std::ptr::null_mut());
        let s = self.stream.raw();
        let aux = self.aux_stream.raw();
        let swap_s = self.swap_stream.raw();
        let d_u = ds41::HIDDEN_SIZE;
        let hc_u = ds41::HC_MULT;
        let d = count_i32(d_u);
        let hc = count_i32(hc_u);
        let m = count_i32(k);
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let h_a = prefill.h_hc.as_ptr().cast_mut();
        let h_b = prefill.h_hc_alt.as_ptr().cast_mut();
        let pm_a = prefill.pre_mix.as_ptr().cast_mut();
        let pm_b = prefill.next_pre_mix.as_ptr().cast_mut();
        let max_b = self.scratch.max_batch;
        let win_ring_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let topk_row = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
        let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
        let eng_row = ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;

        let hists_sl = &hists[..k];
        std::thread::scope(|scope| -> Result<()> {
            if let (Some(ptrs), Some(hasher)) = (engram_table_ptrs, engram_hasher)
                && (!cur_engram_done || next_prefetch_plan.is_some()) {
                    let ready_ref = &engram_ready;
                    let err_ref = &engram_err;
                    let next_ok_ref = &next_prefetched_ok;
                    let next_done_ev = next_prefetch_plan
                        .map(|(nb_idx, need_sync, _, _, _)| (need_sync, &prefill.input_banks[nb_idx].done_ev));
                    let next_job = next_prefetch_plan.map(|(_, _, n_ptrs, nt, _)| (n_ptrs, nt, cur_h));
                    scope.spawn(move || {
                        if !cur_engram_done {
                            for eng_idx in 0..2 {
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
                                // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
                                let out_bf16: &mut [bf16] = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        addr_ptr_mut::<u16>(engram_dst_addrs[eng_idx]).cast::<bf16>(),
                                        engram_elems,
                                    )
                                };
                                if let Err(e) = hasher.hash_and_gather_dequant_bf16(
                                    eng_idx,
                                    tokens,
                                    hists_sl,
                                    w_bytes,
                                    s_bytes,
                                    out_bf16,
                                ) {
                                    *err_ref.lock() = Some(e);
                                }
                                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                                ready_ref[eng_idx].store(true, std::sync::atomic::Ordering::Release);
                            }
                        }
                        if let Some((n_ptrs, nt, init_nh)) = next_job {
                            if let Some((true, ev)) = next_done_ev
                                && ev.sync().is_err() {
                                    return;
                                }
                            let nk = nt.len();
                            let mut nhists = Vec::with_capacity(nk);
                            let mut ch = init_nh;
                            for &tid in nt {
                                nhists.push(ch);
                                let cid = hasher.compress_id(tid);
                                ch = [ch[1], ch[2], cid];
                            }
                            let n_elems = nk * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                            let mut ok = true;
                            for eng_idx in 0..2 {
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
                                // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
                                let out_bf16: &mut [bf16] = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        addr_ptr_mut::<u16>(n_ptrs[eng_idx]).cast::<bf16>(),
                                        n_elems,
                                    )
                                };
                                if hasher
                                    .hash_and_gather_dequant_bf16(
                                        eng_idx,
                                        nt,
                                        &nhists,
                                        w_bytes,
                                        s_bytes,
                                        out_bf16,
                                    )
                                    .is_err()
                                {
                                    ok = false;
                                    break;
                                }
                            }
                            if ok {
                                std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                                next_ok_ref.store(true, std::sync::atomic::Ordering::Release);
                            }
                        }
                    });
                }

            let active_layers = if encoder_only_chunk { CED_ENCODER_LAYERS } else { n_layers };
            for lid in 0..active_layers {
            flight.set_layer(Some(byte_u8(lid)));
            flight.set_subop(FlightSubop::GpuExec);
            let layer = &self.layers[lid];
            let is_last = lid + 1 == n_layers;
            let rope_ptr = if layer.compress_ratio == 0 {
                self.rope_cos_sin_sw.as_ptr()
            } else {
                self.rope_cos_sin.as_ptr()
            };

            if lid == 0 {
                check_cuda(
                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2d(
                            pm_a.cast(),
                            prefill.d_init_pre.as_ptr().cast(),
                            k * hc_u * 4,
                            s,
                        )
                    },
                    "prefill_init_pre_mix",
                )?;
                if let Some(ref embed) = self.embed_weight {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_embed_expand_hc_bf16(
                                in_bank.d_token_ids.as_ptr(),
                                embed.as_ptr(),
                                h_a,
                                m,
                                d,
                                hc,
                                s,
                            )
                        },
                        "prefill_embed_expand_hc",
                    )?;
                }
                if let (Some(vis), Some(imgs)) = (self.vision.as_ref(), encoded_images) {
                    // SAFETY: `h_a` is this strip's GPU-first-touched `h_hc` HBM buffer, live for
                    // the whole strip and only read after the stream-ordered kernels finish.
                    unsafe { vis.inject_into_chunk(imgs, start_pos, k, h_a, &self.stream)? };
                }
            }

            // Engram at layers 1 & 14 in <=strip_m strips (reusing q_or_shared!).
            if let Some(ref eng) = layer.engram {
                wait_engram(eng.layer_hash_idx)?;
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                in_bank.engram_emb_uva[eng.layer_hash_idx]
                                    .as_ptr()
                                    .add(so * eng_row),
                                eng.wkv.weight.as_ptr(),
                                eng.wkv.scale_swizzled.as_ptr(),
                                prefill.q_or_shared.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(eng.wkv.n),
                                count_i32(eng.wkv.k),
                                s,
                            )
                        },
                        "prefill_engram_wkv",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_engram_gate_bf16(
                                h_a.add(so * hc_u * d_u),
                                prefill.q_or_shared.as_ptr(),
                                eng.q_weight.as_ptr(),
                                eng.k_weight.as_ptr(),
                                count_i32(sub_m),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_engram_gate",
                    )?;
                    so += sub_m;
                }
            }

            // Extract DSpark target hidden h.mean(dim=2) for trailing <=512 tokens at L37..L39.
            // `dspark_main_hidden_ptr()` aliases `cand_blocks` which is dead after L36!
            if need_dspark_seed && (37..=39).contains(&lid) {
                debug_assert!(layer.indexer.is_none(), "L37..L39 must not read cand_blocks");
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_extract_hc_mean_bf16(
                            h_a.add(dspark_tail_off * hc_u * d_u),
                            prefill.dspark_main_hidden_ptr(),
                            count_i32(lid - 37),
                            3,
                            count_i32(dspark_tail_m),
                            d,
                            hc,
                            s,
                        )
                    },
                    "prefill_dspark_extract_hc_mean",
                )?;
            }

            // Stage prior 128-token sliding window into 2560-slot per-layer prefill ring ONCE per layer.
            let win_slot_off = (lid * max_b + seq_slot_u) * win_ring_elems;
            let win_slot_ptr =
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                unsafe { self.scratch.window_kv.as_ptr().cast_mut().add(win_slot_off) };
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_prefill_window_kv_prepare_bf16(
                        win_slot_ptr,
                        prefill.prefill_win_kv.as_ptr().cast_mut(),
                        count_i32(start_pos),
                        count_i32(ds41::SLIDING_WINDOW),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(PREFILL_WIN_RING),
                        count_i32(ds41::HEAD_DIM),
                        s,
                    )
                },
                "prefill_win_kv_prepare",
            )?;

            // Fast path on Layer 39 when !is_final: write ONLY window_kv[39] + pending WindowBlocks,
            // skipping dead Layer-39 attention, shared expert, MoE (incl. 54 cold experts!), and norms.
            if is_last && !is_final && layer.compressor.is_none() {
                let mut so = 0usize;
                while so < k {
                    let sub_m = (k - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                h_a.add(so * hc_u * d_u),
                                pm_a.add(so * hc_u),
                                layer.attn_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                                count_i32(sub_m),
                                d,
                                hc,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_last_pre_attn_norm",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                layer.wq_a_kv.weight.as_ptr(),
                                layer.wq_a_kv.scale_swizzled.as_ptr(),
                                prefill.qr.as_ptr().cast_mut(),
                                count_i32(sub_m),
                                count_i32(layer.wq_a_kv.n),
                                count_i32(layer.wq_a_kv.k),
                                s,
                            )
                        },
                        "prefill_last_wq_a_kv",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                in_bank.d_pos_ids.as_ptr().add(so),
                                prefill.d_zero_slots.as_ptr(),
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(sub_m),
                                count_i32(ds41::HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_last_kv_scatter",
                    )?;
                    if !win_bounce_win_ptr.is_null() {
                        let strip_start = start_pos + so;
                        let strip_end = strip_start + sub_m;
                        for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                            let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                            if b_end > strip_start && b_end <= strip_end {
                                let ring_blk_off =
                                    ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * ds41::HEAD_DIM;
                                let dst_off = bounce_slot * win_blk_elems + lid * blk_elems;
                                check_cuda(
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                                    )]
                                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            win_bounce_win_ptr.add(dst_off).cast(),
                                            prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                            blk_elems * 2,
                                            s,
                                        )
                                    },
                                    "prefill_last_blk_save_win_kv",
                                )?;
                            }
                        }
                    }
                    so += sub_m;
                }
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_bf16(
                            prefill.prefill_win_kv.as_ptr(),
                            win_slot_ptr,
                            count_i32(start_pos),
                            m,
                            count_i32(PREFILL_WIN_RING),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(ds41::HEAD_DIM),
                            s,
                        )
                    },
                    "prefill_last_win_kv_commit",
                )?;
                break;
            }

            // STEP B: Causal <=512-token strips for Attention + Compressor/Indexer + MLA + wo + Shared Expert!
            let (comp_ptr, max_comp, topk) = if let Some(src) = layer.kv_src_idx {
                let clen = self.scratch.compress_max_lens[src];
                (
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    unsafe {
                        self.scratch.compress_kv[src]
                            .as_ptr()
                            .add(seq_slot_u * clen * ds41::HEAD_DIM)
                    },
                    count_i32(clen),
                    count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                )
            } else {
                (std::ptr::null(), 0, count_i32(ds41::SLIDING_WINDOW))
            };

            let mut aux_d2h_pending = false;
            let mut so = 0usize;
            while so < k {
                let sub_m = (k - so).min(strip_m);
                let sm = count_i32(sub_m);
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let h_a_s = unsafe { h_a.add(so * hc_u * d_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let h_b_strip = unsafe { h_b.add(so * hc_u * d_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let h_norm_s = unsafe { prefill.h_norm.as_ptr().cast_mut().add(so * d_u) };
                let sub_out_s = prefill.sub_out.as_ptr().cast_mut();
                if aux_d2h_pending {
                    self.ev_join_kv.wait_on(&self.stream)?;
                    aux_d2h_pending = false;
                }
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let pm_a_s = unsafe { pm_a.add(so * hc_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let pm_b_strip = unsafe { pm_b.add(so * hc_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let post_s = unsafe { prefill.post_mix.as_ptr().cast_mut().add(so * hc_u) };
                let comb_s =
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    unsafe { prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let pos_strip = unsafe { in_bank.d_pos_ids.as_ptr().add(so) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let slot_s = unsafe { in_bank.d_seq_slots.as_ptr().add(so) };
                let topk_s =
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    unsafe { prefill.d_active_topk_idxs.as_ptr().cast_mut().add(so * topk_row) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let cand_s = unsafe {
                    prefill.cand_blocks.as_ptr().cast_mut()
                        .add(so * ds41::CANDIDATE_TOPK_BLOCKS)
                };

                // 1. Pre-attention norm + MXFP8 quant for this strip
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                            h_a_s,
                            pm_a_s,
                            layer.attn_norm.as_ptr(),
                            h_norm_s,
                            sm,
                            d,
                            hc,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "prefill_hc_pre_attn_norm",
                )?;

                // 2. wq_a_kv + KV scatter + Compressor + Indexer K-append directly on main_stream
                //    (eliminates redundant cross-stream event syncs on SM-saturated 1024-tok strips!).
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                            layer.wq_a_kv.weight.as_ptr(),
                            layer.wq_a_kv.scale_swizzled.as_ptr(),
                            prefill.qr.as_ptr().cast_mut(),
                            sm,
                            count_i32(layer.wq_a_kv.n),
                            count_i32(layer.wq_a_kv.k),
                            s,
                        )
                    },
                    "prefill_wq_a_kv",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_kv_norm_rope_scatter_strided_bf16(
                            prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                            qr_kv_stride,
                            layer.kv_norm.as_ptr(),
                            rope_ptr,
                            pos_strip,
                            prefill.d_zero_slots.as_ptr(),
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(PREFILL_WIN_RING),
                            sm,
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "prefill_kv_norm_rope_scatter",
                )?;
                if let Some(ref idx) = layer.indexer {
                    if let Some(ref comp) = layer.compressor {
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    h_norm_s,
                                    comp.wkv.as_ptr(),
                                    prefill.comp_kv_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    d,
                                    s,
                                )
                            },
                            "prefill_comp_wkv",
                        )?;
                        let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                            check_cuda(
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_cublaslt_bf16_gemm_f32(
                                        h_norm_s,
                                        wg.as_ptr(),
                                        prefill.comp_sc_f32.as_ptr().cast_mut(),
                                        sm,
                                        count_i32(ds41::HEAD_DIM),
                                        d,
                                        s,
                                    )
                                },
                                "prefill_comp_wgate",
                            )?;
                            (
                                prefill.comp_sc_f32.as_ptr(),
                                self.scratch.comp_kv_state[comp.kv_src_idx].as_ptr().cast_mut(),
                                self.scratch.comp_sc_state[comp.kv_src_idx].as_ptr().cast_mut(),
                            )
                        } else {
                            (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                        };
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_compressor_pool_norm_bf16(
                                    prefill.comp_kv_f32.as_ptr(),
                                    sc_ptr,
                                    comp.norm.as_ptr(),
                                    kv_st_ptr,
                                    sc_st_ptr,
                                    pos_strip,
                                    slot_s,
                                    prefill.comp_latent.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(comp.ratio),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_compressor_pool_norm",
                        )?;
                        let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                        let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cublaslt_bf16_gemm_f32(
                                    prefill.comp_latent.as_ptr(),
                                    wk.as_ptr(),
                                    prefill.idx_k_raw_f32.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::HEAD_DIM),
                                    s,
                                )
                            },
                            "prefill_indexer_wk",
                        )?;
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_indexer_append_k_and_rope_latent_bf16(
                                    prefill.idx_k_raw_f32.as_ptr(),
                                    kn.as_ptr(),
                                    prefill.comp_latent.as_ptr(),
                                    rope_ptr,
                                    pos_strip,
                                    slot_s,
                                    self.scratch.index_k[comp.kv_src_idx].as_ptr().cast_mut(),
                                    self.scratch.compress_kv[comp.kv_src_idx].as_ptr().cast_mut(),
                                    count_i32(self.scratch.compress_max_lens[comp.kv_src_idx]),
                                    sm,
                                    count_i32(comp.ratio),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_indexer_append_k",
                        )?;
                    }
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_bf16_gemm_f32(
                                h_norm_s,
                                idx.weights_proj.as_ptr(),
                                prefill.idx_w_f32.as_ptr().cast_mut(),
                                sm,
                                count_i32(ds41::INDEX_N_HEADS),
                                d,
                                s,
                            )
                        },
                        "prefill_indexer_weights_proj",
                    )?;
                }

                // 3. Fused 1-pass q_norm + MXFP8 quant -> wq_b (+ prequant idx.wq_b on 8 indexer layers!)
                if let Some(ref idx) = layer.indexer {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                prefill.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                prefill.q_or_shared.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_q_norm_wq_b_idx_fused",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                                idx.wq_b.weight.as_ptr(),
                                idx.wq_b.scale_swizzled.as_ptr(),
                                prefill.idx_q_bf16.as_ptr().cast_mut(),
                                sm,
                                count_i32(idx.wq_b.n),
                                count_i32(idx.wq_b.k),
                                s,
                            )
                        },
                        "prefill_indexer_wq_b_prequant",
                    )?;
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_rope_bf16(
                                prefill.idx_q_bf16.as_ptr().cast_mut(),
                                rope_ptr,
                                pos_strip,
                                sm,
                                count_i32(ds41::INDEX_N_HEADS),
                                count_i32(ds41::INDEX_HEAD_DIM),
                                count_i32(ds41::QK_ROPE_HEAD_DIM),
                                0,
                                s,
                            )
                        },
                        "prefill_indexer_rope_q",
                    )?;
                    let cand_mode = match lid {
                        ds41::CANDIDATE_SOURCE_LAYER_ID => 1,
                        layer_id if layer_id > ds41::CANDIDATE_SOURCE_LAYER_ID => 2,
                        _ => 0,
                    };
                    let max_cand_blocks = self
                        .scratch
                        .max_seq_len
                        .div_ceil(ds41::CANDIDATE_BLOCK_SIZE);
                    let max_pos_in_strip = start_pos + so + sub_m.saturating_sub(1);
                    let (score_stride, cand_block_stride, idx_batch) =
                        prefill_indexer_compact_plan(
                            max_pos_in_strip,
                            sub_m,
                            idx.ratio,
                            self.scratch.compress_max_lens[idx.kv_src_idx],
                            cand_mode,
                            self.scratch.idx_score_scratch.len(),
                            self.scratch.cand_block_scores.len(),
                        );
                    let mut off = 0usize;
                    while off < sub_m {
                        let sub = (sub_m - off).min(idx_batch);
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_indexer_score_topk_candidates_ring_strided_bf16(
                                    prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                    prefill.idx_w_f32.as_ptr().add(off * ds41::INDEX_N_HEADS),
                                    self.scratch.index_k[idx.kv_src_idx].as_ptr(),
                                    pos_strip.add(off),
                                    slot_s.add(off),
                                    self.scratch.idx_score_scratch.as_ptr().cast_mut(),
                                    self.scratch.cand_block_scores.as_ptr().cast_mut(),
                                    cand_s.add(off * ds41::CANDIDATE_TOPK_BLOCKS),
                                    topk_s.add(off * topk_row),
                                    count_i32(sub),
                                    count_i32(ds41::SLIDING_WINDOW),
                                    count_i32(PREFILL_WIN_RING),
                                    count_i32(ds41::INDEX_TOPK),
                                    count_i32(idx.ratio),
                                    count_i32(self.scratch.compress_max_lens[idx.kv_src_idx]),
                                    count_i32(score_stride),
                                    count_i32(max_cand_blocks),
                                    count_i32(cand_block_stride),
                                    count_i32(ds41::CANDIDATE_TOPK_BLOCKS),
                                    count_i32(ds41::CANDIDATE_BLOCK_SIZE),
                                    cand_mode,
                                    count_i32(ds41::INDEX_N_HEADS),
                                    count_i32(ds41::INDEX_HEAD_DIM),
                                    s,
                                )
                            },
                            "prefill_indexer_score_topk_strip",
                        )?;
                        off += sub;
                    }
                } else {
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                prefill.qr.as_ptr(),
                                qr_kv_stride,
                                layer.q_norm.as_ptr(),
                                layer.wq_b.weight.as_ptr(),
                                layer.wq_b.scale_swizzled.as_ptr(),
                                prefill.q_or_shared.as_ptr().cast_mut(),
                                sm,
                                count_i32(layer.wq_b.n),
                                count_i32(layer.wq_b.k),
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_q_norm_wq_b",
                    )?;
                    if layer.compress_ratio == 0 {
                        check_cuda(
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_build_window_topk_idxs_ring(
                                    pos_strip,
                                    topk_s,
                                    sm,
                                    count_i32(ds41::SLIDING_WINDOW),
                                    count_i32(PREFILL_WIN_RING),
                                    s,
                                )
                            },
                            "prefill_build_window_topk_idxs",
                        )?;
                    }
                }

                // 4. Tensor Core Sparse MLA + grouped_wo_a + wo_b + hc_attn_mixes on main_stream
                //    (eliminates cross-stream sync overhead & L2 contention on 1024-tok strips!)
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_sparse_mla_attn_rope_dual_mxfp8(
                            prefill.q_or_shared.as_ptr(),
                            prefill.prefill_win_kv.as_ptr(),
                            comp_ptr,
                            prefill.d_zero_slots.as_ptr(),
                            layer.attn_sink.as_ptr(),
                            topk_s,
                            rope_ptr,
                            pos_strip,
                            sm,
                            count_i32(ds41::NUM_ATTENTION_HEADS),
                            count_i32(ds41::HEAD_DIM),
                            count_i32(ds41::QK_ROPE_HEAD_DIM),
                            count_i32(ds41::O_GROUPS),
                            count_i32(PREFILL_WIN_RING),
                            max_comp,
                            topk,
                            size_f32(ds41::HEAD_DIM).sqrt().recip(),
                            s,
                        )
                    },
                    "prefill_sparse_mla_attn_mxfp8",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                            layer.wo_a.weight.as_ptr(),
                            layer.wo_a.scale_swizzled.as_ptr(),
                            prefill.o_lora.as_ptr().cast_mut(),
                            sm,
                            count_i32(ds41::O_GROUPS),
                            count_i32(ds41::O_LORA_RANK),
                            count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                            s,
                        )
                    },
                    "prefill_grouped_wo_a",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16(
                            prefill.o_lora.as_ptr(),
                            layer.wo_b.weight.as_ptr(),
                            layer.wo_b.scale_swizzled.as_ptr(),
                            sub_out_s,
                            sm,
                            count_i32(layer.wo_b.n),
                            count_i32(layer.wo_b.k),
                            s,
                        )
                    },
                    "prefill_wo_b",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_a_s,
                            layer.hc_attn_fn.as_ptr(),
                            layer.hc_attn_scale.as_ptr(),
                            layer.hc_attn_base.as_ptr(),
                            pm_b_strip,
                            post_s,
                            comb_s,
                            sm,
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            s,
                        )
                    },
                    "prefill_hc_attn_mixes",
                )?;

                // 5. Fused hc_post_attn + hc_pre_ffn_norm + MXFP8 aux quant (out_extra=4)
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                            sub_out_s,
                            std::ptr::null_mut(),
                            h_a_s,
                            post_s,
                            comb_s,
                            h_b_strip,
                            pm_b_strip,
                            layer.ffn_norm.as_ptr(),
                            h_norm_s,
                            sm,
                            0,
                            0,
                            4,
                            ds41::RMS_NORM_EPS,
                            s,
                        )
                    },
                    "prefill_hc_post_attn_pre_ffn_norm",
                )?;

                // 6. Shared Expert (reading prequant act_fp8_aux) + hc_ffn_mixes directly on main_stream
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w13.weight.as_ptr(),
                            layer.shared_w13.scale_swizzled.as_ptr(),
                            prefill.ffn_gate.as_ptr().cast_mut(),
                            sm,
                            count_i32(layer.shared_w13.n),
                            count_i32(layer.shared_w13.k),
                            s,
                        )
                    },
                    "prefill_shared_w13",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_swiglu_stacked_mxfp8_aux(
                            prefill.ffn_gate.as_ptr(),
                            sm,
                            count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                            ds41::SWIGLU_LIMIT,
                            s,
                        )
                    },
                    "prefill_shared_swiglu",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                            layer.shared_w2.weight.as_ptr(),
                            layer.shared_w2.scale_swizzled.as_ptr(),
                            sub_out_s,
                            sm,
                            count_i32(layer.shared_w2.n),
                            count_i32(layer.shared_w2.k),
                            s,
                        )
                    },
                    "prefill_shared_w2",
                )?;
                // Convert shared-expert strip BF16 -> full-chunk sub_out_f32 directly on s (race-free,
                // saves 75 MiB sub_out HBM + eliminates 160 MiB memset/layer!).
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_bf16_to_f32(
                            sub_out_s,
                            prefill.sub_out_f32.as_ptr().cast_mut().add(so * d_u),
                            sm * d,
                            s,
                        )
                    },
                    "prefill_shared_to_f32",
                )?;
                // Capture any 128-token WindowBlocks completed during this strip from rolling 1536-slot ring
                // asynchronously on aux_stream so main_stream never drains compute for D2H copies!
                if !win_bounce_win_ptr.is_null() {
                    let strip_start = start_pos + so;
                    let strip_end = strip_start + sub_m;
                    let mut launched_any = false;
                    for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                        let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                        if b_end > strip_start && b_end <= strip_end {
                            if !launched_any {
                                self.ev_fork_attn.record(&self.stream)?;
                                self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                launched_any = true;
                            }
                            let ring_blk_off =
                                ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * ds41::HEAD_DIM;
                            let dst_off = bounce_slot * win_blk_elems + lid * blk_elems;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                                )]
                                // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        win_bounce_win_ptr.add(dst_off).cast(),
                                        prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                        blk_elems * 2,
                                        aux,
                                    )
                                },
                                "prefill_blk_save_win_kv_strip",
                            )?;
                        }
                    }
                    if launched_any {
                        self.ev_join_kv.record(&self.aux_stream)?;
                        aux_d2h_pending = true;
                    }
                }
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_mixes_sinkhorn_bf16(
                            h_b_strip,
                            layer.hc_ffn_fn.as_ptr(),
                            layer.hc_ffn_scale.as_ptr(),
                            layer.hc_ffn_base.as_ptr(),
                            pm_a_s,
                            post_s,
                            comb_s,
                            sm,
                            d,
                            hc,
                            count_i32(ds41::HC_SINKHORN_ITERS),
                            ds41::RMS_NORM_EPS,
                            ds41::HC_EPS,
                            s,
                        )
                    },
                    "prefill_hc_ffn_mixes",
                )?;

                so += sub_m;
            }

            // Overlap trailing 256-token window_kv commit on aux_stream behind full-chunk MoE!
            self.ev_fork_attn.record(&self.stream)?;
            self.ev_fork_attn.wait_on(&self.aux_stream)?;
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_prefill_window_kv_commit_bf16(
                        prefill.prefill_win_kv.as_ptr(),
                        win_slot_ptr,
                        count_i32(start_pos),
                        m,
                        count_i32(PREFILL_WIN_RING),
                        count_i32(WINDOW_RING_CAP),
                        count_i32(ds41::HEAD_DIM),
                        aux,
                    )
                },
                "prefill_win_kv_commit_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            // STEP C: FULL k-TOKEN ROUTED MXFP4 MoE (up to k=8192!)
            // Router gate GEMM + TopK run in <=strip_m strips reusing strip-sized gate_logits!
            let mut g_so = 0usize;
            while g_so < k {
                let sub_m = (k - g_so).min(strip_m);
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            prefill.h_norm.as_ptr().add(g_so * d_u),
                            layer.gate_weight.as_ptr(),
                            prefill.gate_logits.as_ptr().cast_mut(),
                            count_i32(sub_m),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            d,
                            s,
                        )
                    },
                    "prefill_moe_gate_proj",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the MoE launcher reads the expert slab through offsets computed in its argument list, so the arithmetic and the lauch are one devic step"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_moe_gate_topk(
                            prefill.gate_logits.as_ptr(),
                            layer.gate_bias.as_ptr(),
                            prefill.moe_weights.as_ptr().cast_mut()
                                .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                            prefill.moe_indices.as_ptr().cast_mut()
                                .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                            count_i32(sub_m),
                            count_i32(ds41::N_ROUTED_EXPERTS),
                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                            ds41::ROUTED_SCALING_FACTOR,
                            s,
                        )
                    },
                    "prefill_moe_gate_topk",
                )?;
                g_so += sub_m;
            }

            // Stage 1: Prepare a_f16 (aliased into dead h_hc), split HBM/Cold tiles, record ev_routes_ready,
            // and launch ALL HBM-resident experts accumulating directly onto shared-expert sub_out_f32!
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm(
                        prefill.h_norm.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        prefill.moe_indices.as_ptr(),
                        prefill.moe_weights.as_ptr(),
                        prefill.moe_a_f16_ptr(),
                        prefill.moe_act_f16_ptr(),
                        prefill.sub_out_f32.as_ptr().cast_mut(),
                        prefill.moe_group_ws.as_ptr().cast_mut(),
                        prefill.d_cold_meta_uva.as_ptr().cast_mut(),
                        prefill.ev_routes_ready.raw(),
                        0, // sub_out_f32 already holds shared_w2 output in FP32!
                        m,
                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                        count_i32(layer.n_routed_experts),
                        d,
                        count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "prefill_moe_prepare_and_hbm",
            )?;
            // Flush pushbuffer immediately so GPU executes HBM MoE while CPU wakes on ev_routes_ready!
            let _ = self.stream.is_idle();
            flight.set_subop(FlightSubop::RoutesSync);
            prefill.ev_routes_ready.sync()?;

            // Stage 2: Overlap Copy-Engine H2D DMA of active cold Grace-UVA experts into the
            // multi-bank HBM ring (`2..=12` banks x `4` experts) behind HBM MoE & prior cold batches!
            flight.set_subop(FlightSubop::ColdStage);
            let cold_meta = prefill.d_cold_meta_uva.as_slice();
            let n_uva = idx_usize(cold_meta[0].max(0)).min(ds41::N_ROUTED_EXPERTS);            if n_uva > 0 {
                if let (Some(stage_slab), Some(uva_slab)) =
                    (prefill.cold_stage_slab.as_ref(), layer.uva_expert_slab.as_ref())
                {
                    let num_banks = prefill.cold_stage_banks;
                    let per_bank = prefill.cold_stage_per_bank.min(PREFILL_STAGE_MAX_PER_BANK);
                    let mut u_idx = 0usize;
                    while u_idx < n_uva {
                        let b_end = (u_idx + per_bank).min(n_uva);
                        let b_len = b_end - u_idx;
                        let mut se = [-1i32; 16];
                        let mut uva_slots = [-1i16; 16];
                        let mut all_backed = true;
                        for j in 0..b_len {
                            let e_cold = cold_meta[1 + u_idx + j];
                            se[j] = e_cold;
                            if e_cold >= 0
                                && idx_usize(e_cold) < layer.uva_backing_slot.len()
                                && layer.uva_backing_slot[idx_usize(e_cold)] >= 0
                            {
                                uva_slots[j] = layer.uva_backing_slot[idx_usize(e_cold)];
                            } else {
                                all_backed = false;
                            }
                        }
                        let t_start = cold_meta[1 + ds41::N_ROUTED_EXPERTS + u_idx];
                        let t_end = cold_meta[1 + 2 * ds41::N_ROUTED_EXPERTS + (b_end - 1)];

                        if all_backed && per_bank > 0 && num_banks >= 2 {
                            let cursor = prefill.stage_bank_cursor.fetch_add(1, Ordering::Relaxed);
                            let bank = cursor % num_banks;
                            if prefill.stage_bank_used[bank].load(Ordering::Relaxed) {
                                prefill.ev_stage_comp_done[bank].wait_on(&self.swap_stream)?;
                            }
                            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                            let bank_base = unsafe {
                                stage_slab.as_ptr().add(bank * per_bank * EXP_STRIDE)
                            };
                            for (j, uva_slot) in uva_slots[..b_len].iter().enumerate() {                                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                                let dst_p = unsafe { bank_base.cast_mut().add(j * EXP_STRIDE) };
                                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                                let src_p = unsafe {
                                    uva_slab
                                        .as_ptr()
                                        .add(dim_usize(*uva_slot) * EXP_STRIDE)
                                };
                                check_cuda(
                                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_h2d(
                                            dst_p.cast(),
                                            src_p.cast(),
                                            EXP_STRIDE,
                                            swap_s,
                                        )
                                    },
                                    "prefill_cold_stage_h2d",
                                )?;
                            }
                            prefill.ev_stage_dma_done[bank].record(&self.swap_stream)?;
                            prefill.ev_stage_dma_done[bank].wait_on(&self.stream)?;
                            check_cuda(
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_moe_prefill_mxfp4_cold_range(
                                        prefill.moe_a_f16_ptr(),
                                        layer.expert_ptr_table.as_ptr(),
                                        bank_base,
                                        se.as_ptr(),
                                        count_i32(b_len),
                                        prefill.moe_weights.as_ptr(),
                                        prefill.moe_act_f16_ptr(),
                                        prefill.sub_out_f32.as_ptr().cast_mut(),
                                        prefill.moe_group_ws.as_ptr(),
                                        t_start,
                                        t_end,
                                        m,
                                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                        d,
                                        count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                                        ds41::SWIGLU_LIMIT,
                                        s,
                                    )
                                },
                                "prefill_moe_cold_staged",
                            )?;
                            prefill.ev_stage_comp_done[bank].record(&self.stream)?;
                            prefill.stage_bank_used[bank].store(true, Ordering::Relaxed);
                        } else {
                            check_cuda(
                                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                                unsafe {
                                    ffi::ds_moe_prefill_mxfp4_cold_range(
                                        prefill.moe_a_f16_ptr(),
                                        layer.expert_ptr_table.as_ptr(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        0,
                                        prefill.moe_weights.as_ptr(),
                                        prefill.moe_act_f16_ptr(),
                                        prefill.sub_out_f32.as_ptr().cast_mut(),
                                        prefill.moe_group_ws.as_ptr(),
                                        t_start,
                                        t_end,
                                        m,
                                        count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                        d,
                                        count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                                        ds41::SWIGLU_LIMIT,
                                        s,
                                    )
                                },
                                "prefill_moe_cold_direct_batch",
                            )?;
                        }
                        u_idx = b_end;
                    }
                } else {
                    let t_start = cold_meta[1 + ds41::N_ROUTED_EXPERTS];
                    let t_end = cold_meta[1 + 2 * ds41::N_ROUTED_EXPERTS + (n_uva - 1)];
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_moe_prefill_mxfp4_cold_range(
                                prefill.moe_a_f16_ptr(),
                                layer.expert_ptr_table.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                0,
                                prefill.moe_weights.as_ptr(),
                                prefill.moe_act_f16_ptr(),
                                prefill.sub_out_f32.as_ptr().cast_mut(),
                                prefill.moe_group_ws.as_ptr(),
                                t_start,
                                t_end,
                                m,
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                d,
                                count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "prefill_moe_cold_direct",
                    )?;
                }
            }

            // Ensure aux_stream win_kv_commit + WindowBlock D2H finished before next layer reuses prefill_win_kv!
            self.ev_join_kv.wait_on(&self.stream)?;

            // STEP D: Post-MoE HC (sub_out_f32 already holds shared_w2 + routed MoE in FP32, so sub_out=NULL;
            // on last layer when is_final, computes fused final_norm for ONLY the final token k-1!).
            if is_last {
                if is_final {
                    let last = k - 1;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                std::ptr::null(),
                                prefill.sub_out_f32.as_ptr().cast_mut().add(last * d_u),
                                h_b.add(last * hc_u * d_u),
                                prefill.post_mix.as_ptr().add(last * hc_u),
                                prefill.comb_mix.as_ptr().add(last * hc_u * hc_u),
                                h_a.add(last * hc_u * d_u),
                                pm_a.add(last * hc_u),
                                self.final_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut(),
                                1,
                                1,
                                0,
                                0,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_hc_post_ffn_final_norm_last",
                    )?;
                }
            } else {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_hc_post_add_f32_bf16(
                            std::ptr::null(),
                            prefill.sub_out_f32.as_ptr().cast_mut(),
                            h_b,
                            prefill.post_mix.as_ptr(),
                            prefill.comb_mix.as_ptr(),
                            h_a,
                            m,
                            d,
                            hc,
                            s,
                        )
                    },
                    "prefill_hc_post_ffn_add_f32",
                )?;
            }
            }
            Ok(())
        })?;

        // 3. Final-token-only LM head (skipped completely on intermediate chunks!)
        if is_final
            && let Some(ref head) = self.head_weight {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cublaslt_bf16_gemm_f32(
                            prefill.h_norm.as_ptr(),
                            head.as_ptr(),
                            self.scratch.logits.as_ptr().cast_mut(),
                            1,
                            count_i32(ds41::VOCAB_SIZE),
                            d,
                            s,
                        )
                    },
                    "prefill_lm_head_last_tok",
                )?;
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_argmax_f32(
                            self.scratch.logits.as_ptr(),
                            self.scratch.out_ids.as_ptr().cast_mut(),
                            1,
                            count_i32(ds41::VOCAB_SIZE),
                            s,
                        )
                    },
                    "prefill_argmax_last_tok",
                )?;
            }

        // 4. Tail-only DSpark KV seeding (<=512 trailing tokens from dspark_main_hidden,
        //    running in power-of-2 strips <= strip_m so cuBLASLt uses pre-warmed algos!).
        if need_dspark_seed
            && self.dspark.is_some()
            && let Some(cov) = self.slot_ring_cov.get_mut(seq_slot_u)
        {
            cov.record_dspark_seed(
                start_pos.saturating_add(dspark_tail_off),
                start_pos.saturating_add(k),
            );
        }
        if need_dspark_seed
            && let Some(ref dsp) = self.dspark {
                let mut so = 0usize;
                while so < dspark_tail_m {
                    let sub_m = (dspark_tail_m - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                prefill.dspark_main_hidden_ptr().add(so * 3 * d_u),
                                dsp.main_proj.weight.as_ptr(),
                                dsp.main_proj.scale_swizzled.as_ptr(),
                                prefill.sub_out.as_ptr().cast_mut().add(so * d_u),
                                count_i32(sub_m),
                                count_i32(dsp.main_proj.n),
                                count_i32(dsp.main_proj.k),
                                s,
                            )
                        },
                        "prefill_dspark_main_proj",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_rmsnorm_bf16(
                                prefill.sub_out.as_ptr().add(so * d_u),
                                dsp.main_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                                count_i32(sub_m),
                                d,
                                ds41::RMS_NORM_EPS,
                                s,
                            )
                        },
                        "prefill_dspark_main_norm",
                    )?;
                    so += sub_m;
                }
                for (m_lid, dlayer) in dsp.layers.iter().enumerate() {
                    let mtp_slot_off = (m_lid * max_b + seq_slot_u) * win_ring_elems;
                    let mtp_slot_ptr =
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        unsafe { dsp.window_kv.as_ptr().cast_mut().add(mtp_slot_off) };
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_prefill_window_kv_prepare_bf16(
                                mtp_slot_ptr,
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(start_pos + dspark_tail_off),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        },
                        "prefill_dspark_win_prepare",
                    )?;
                    let mut so = 0usize;
                    while so < dspark_tail_m {
                        let sub_m = (dspark_tail_m - so).min(strip_m);
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the GEMM launcher computes its slab offsets in the argument list, and those offsets and the lauch are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                    prefill.h_norm.as_ptr().add(so * d_u),
                                    dlayer.wkv.weight.as_ptr(),
                                    dlayer.wkv.scale_swizzled.as_ptr(),
                                    prefill.comp_latent.as_ptr().cast_mut(),
                                    count_i32(sub_m),
                                    count_i32(dlayer.wkv.n),
                                    count_i32(dlayer.wkv.k),
                                    s,
                                )
                            },
                            "prefill_dspark_seed_wkv",
                        )?;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_kv_norm_rope_scatter_strided_bf16(
                                    prefill.comp_latent.as_ptr(),
                                    count_i32(ds41::HEAD_DIM),
                                    dlayer.kv_norm.as_ptr(),
                                    self.rope_cos_sin_sw.as_ptr(),
                                    in_bank.d_pos_ids.as_ptr().add(dspark_tail_off + so),
                                    prefill.d_zero_slots.as_ptr(),
                                    prefill.prefill_win_kv.as_ptr().cast_mut(),
                                    count_i32(PREFILL_WIN_RING),
                                    count_i32(sub_m),
                                    count_i32(ds41::HEAD_DIM),
                                    count_i32(ds41::QK_ROPE_HEAD_DIM),
                                    ds41::RMS_NORM_EPS,
                                    s,
                                )
                            },
                            "prefill_dspark_kv_scatter",
                        )?;
                        so += sub_m;
                    }
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_prefill_window_kv_commit_bf16(
                                prefill.prefill_win_kv.as_ptr(),
                                mtp_slot_ptr,
                                count_i32(start_pos + dspark_tail_off),
                                count_i32(dspark_tail_m),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(ds41::HEAD_DIM),
                                s,
                            )
                        },
                        "prefill_dspark_win_commit",
                    )?;
                    if !win_bounce_mtp_ptr.is_null() {
                        for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                            if let Some(ms) = block_mtp_slots[bounce_slot] {
                                let ring_blk_off =
                                    ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * ds41::HEAD_DIM;
                                let dst_off = ms * mtp_blk_elems + m_lid * blk_elems;
                                check_cuda(
                                    #[expect(
                                        clippy::multiple_unsafe_ops_per_block,
                                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                                    )]
                                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                                    unsafe {
                                        ffi::ds_cuda_memcpy_d2h(
                                            win_bounce_mtp_ptr.add(dst_off).cast(),
                                            prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                            blk_elems * 2,
                                            s,
                                        )
                                    },
                                    "prefill_blk_save_mtp_win_kv",
                                )?;
                            }
                        }
                    }
                }
            }

        // Record completion events on main_stream (all aux_stream WindowBlock D2H copies already
        // joined via ev_join_kv, and DSpark MTP D2H copies ran on main_stream).
        in_bank.done_ev.record(&self.stream)?;
        if let (Some(bi), Some(pool)) = (wb_bank_idx, self.win_bounce.as_mut()) {
            let bank = &mut pool.banks[bi];
            bank.ready_ev.record(&self.stream)?;
            bank.dma_in_flight = true;
            for (bounce_slot, &block_idx) in block_ids.iter().enumerate() {
                bank.pending.push(PendingWinBlock {
                    seq_slot: seq_slot_u,
                    block_idx,
                    bounce_slot,
                    mtp_bounce_slot: block_mtp_slots[bounce_slot],
                });
            }
        }
        if let Some(ref mut ps) = self.prefill_scratch {
            ps.input_banks[in_bank_idx].in_flight = true;
            if let Some((nb_idx, _, _, nt, n_hash)) = next_prefetch_plan
                && next_prefetched_ok.load(std::sync::atomic::Ordering::Acquire) {
                    ps.input_banks[nb_idx].in_flight = false;
                    ps.prefetched_engram = Some(PrefetchedEngram {
                        bank_idx: nb_idx,
                        seq_slot,
                        start_pos: start_pos + k,
                        len: nt.len(),
                        init_hist: cur_h,
                        tokens_hash: n_hash,
                    });
                }
        }

        let mut pred_tok = 0u32;
        if is_final {
            flight.set_layer(None);
            flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
            if let Some(ref mut ps) = self.prefill_scratch {
                ps.input_banks[in_bank_idx].in_flight = false;
            }
            flight.set_subop(FlightSubop::WinBounceDrain);
            self.flush_pending_win_blocks()?;
            self.prefill_async_in_flight = false;
            let masked = self.logit_mask_rows > 0;
            self.logit_mask_rows = 0;
            if self.head_weight.is_some() {
                if masked {
                    let s = self.stream.raw();
                    let logits_ptr = self.scratch.logits.as_ptr().cast_mut();
                    let mask_ptr = self.scratch.d_logit_mask.as_ptr();
                    let vocab_i32 = crate::nums::count_i32(ds41::VOCAB_SIZE);
                    // SAFETY: `logits_ptr` holds `[1, VOCAB_SIZE]` F32 on HBM and `mask_ptr` holds `[1, LOGIT_MASK_WORDS]` U32 in Grace UVA.
                    let rc = unsafe { ffi::ds_apply_logit_mask_f32(logits_ptr, mask_ptr, 1, vocab_i32, s) };
                    check_cuda(rc, "prefill_apply_logit_mask_f32")?;
                    if temperature <= 1e-4 {
                        let out_ptr = self.scratch.out_ids.as_mut_ptr();
                        // SAFETY: `logits_ptr` and `out_ptr` are valid for 1 row on `s`.
                        let rc_am = unsafe { ffi::ds_argmax_f32(logits_ptr, out_ptr, 1, vocab_i32, s) };
                        check_cuda(rc_am, "prefill_argmax_masked")?;
                        self.stream.sync()?;
                    }
                }
                if temperature <= 1e-4 {
                    pred_tok = self.scratch.out_ids.as_slice()[0];
                    self.validate_output_tokens("forward_real_prefill_large", &[pred_tok])?;
                } else {
                    let mut sampled = [0u32; 1];
                    self.sample_logits_on_gpu(
                        1,
                        &[temperature],
                        &[top_p],
                        std::slice::from_mut(rng_state),
                        &mut sampled,
                    )?;
                    pred_tok = sampled[0];
                    self.validate_output_tokens("forward_real_prefill_large_sample", &[pred_tok])?;
                }
            }
        } else {
            // Non-blocking intermediate chunk: flush pushbuffer doorbell so GPU finishes Layer 38/39
            // while Grace CPU advances to drain older bounce bank & prepare the next chunk!
            self.prefill_async_in_flight = true;
            let _ = self.stream.is_idle();
        }

        self.step_arena.reset();
        Ok((pred_tok, cur_h))
    }

    /// Exact distribution-preserving DSpark-5 single-stream speculative decode step:
    /// - `temperature <= 1e-4`: greedy drafting + exact argmax verification (bit-identical).
    /// - `temperature > 1e-4`: probabilistic drafting (`J-M-Recipes` Card BR4) + on-GPU exact
    ///   FP64-guarded speculative rejection sampling (`vLLM #60945`/`#61161` guards).
    ///
    /// Returns `(emitted_tokens (1..=6), updated_engram_hist, n_accepted_drafts, [draft_us, verify_us, 0])`.    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_arguments,
        reason = "the B=1 decode needs the slot, the position, the current token, the Engram history and the sampling knobs in one call site"
    )]    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    /// Exact `B = 1` `DSpark-5` decode step with non-greedy probabilistic draft and FP64-guarded
    /// rejection sampling.
    ///
    /// # Errors
    ///
    /// Fails when `DSpark` is not loaded or the row exceeds the runner's token bounds, and
    /// propagates the devic error of the decode launchers.
    pub fn forward_real_dspark_decode_b1(
        &mut self,
        seq_slot: i32,
        pos: usize,
        tok_cur: u32,
        init_hist: [i64; 3],
        max_emit: usize,
        ignore_eos: bool,
        temperature: f32,
        top_p: f32,
        rng_state: &mut u64,
    ) -> DsparkDecodeReturn {
        ensure!(pos > 0 && pos + 6 < self.scratch.max_seq_len);        self.flush_async_prefill()?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, 6);
        flight.set_subop(FlightSubop::DsparkDraft);
        let t0 = Instant::now();
        let stochastic = temperature > 1e-4;
        let draft = if stochastic {
            self.dspark_draft_5_prob(seq_slot, count_i32(pos - 1), tok_cur, temperature, top_p, rng_state)?
        } else {
            self.dspark_draft_5(seq_slot, count_i32(pos - 1), tok_cur)?
        };
        flight.set_subop(FlightSubop::DsparkVerify);
        let draft_us = total_u64(t0.elapsed().as_micros());
        let t1 = Instant::now();
        let verify_tids = [tok_cur, draft[0], draft[1], draft[2], draft[3], draft[4]];
        let verify_pos = [
            count_i32(pos),
            count_i32(pos + 1),
            count_i32(pos + 2),
            count_i32(pos + 3),
            count_i32(pos + 4),
            count_i32(pos + 5),
        ];
        let verify_slots = [seq_slot; 6];
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut hists = [[0i64; 3]; 6];
        let mut after_hists = [[0i64; 3]; 6];
        let mut cur_h = init_hist;
        for i in 0..6 {
            hists[i] = cur_h;
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |h| h.compress_id(verify_tids[i]));
            cur_h = [cur_h[1], cur_h[2], cid];
            after_hists[i] = cur_h;
        }
        let mut emitted = Vec::with_capacity(6);
        let mut n_accepted = 0usize;
        if stochastic && self.head_weight.is_some() {
            let (raw_count, raw_tokens) = self.forward_real_verify_prob_b6(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                temperature,
                top_p,
                rng_state,
            )?;
            for (k, &tok) in raw_tokens[..raw_count].iter().enumerate() {                emitted.push(tok);
                let is_eos = !ignore_eos && tok == ds41::EOS_TOKEN_ID;
                if is_eos || emitted.len() >= max_emit {
                    break;
                }
                if k + 1 < raw_count {
                    n_accepted += 1;
                }
            }
        } else {
            // Run B=6 verify graph (populates exact [6, vocab] F32 target logits in `self.scratch.logits`
            // + seeds DSpark KV on aux_stream).
            let target_preds = self.forward_real_step(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                &[0.0; 6],
                &[1.0; 6],
                rng_state,
            )?;
            for k in 0..6 {
                let pred = target_preds[k];
                emitted.push(pred);
                let is_eos = !ignore_eos && pred == ds41::EOS_TOKEN_ID;
                if is_eos || emitted.len() >= max_emit {
                    break;
                }
                if k < 5 && pred == draft[k] {
                    n_accepted += 1;
                } else {
                    break;
                }
            }
        }
        let verify_us = total_u64(t1.elapsed().as_micros());
        let consumed = emitted.len();
        // DSpark KV for all accepted positions already seeded on aux_stream behind Layer 39 lm_head!
        Ok((emitted, after_hists[consumed - 1], n_accepted, [draft_us, verify_us, 0]))
    }

    /// Batched multi-stream exact `DSpark` speculative decode for `B in 2..=6`:
    ///   - `B = 2`: `k = 5` drafts/seq (`12` verify tokens in `real_graphs[&12]`)
    ///   - `B = 3`: `k = 4` drafts/seq (`15` verify tokens in `real_graphs[&15]`)
    ///   - `B = 4`: `k = 3` drafts/seq (`16` verify tokens in `real_graphs[&16]`)
    ///   - `B = 5`: `k = 2` drafts/seq (`15` verify tokens in `real_graphs[&15]`)
    ///   - `B = 6`: `k = 1` draft/seq  (`12` verify tokens in `real_graphs[&12]`)
    ///
    /// Preserves exact greedy (`T <= 1e-4`) and exact probabilistic rejection (`T > 1e-4`) per stream!
    ///
    /// # Errors
    ///    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub fn forward_real_dspark_decode_batch(
        &mut self,
        items: &mut [DsparkBatchItem],
    ) -> DsparkBatchDecodeReturn {
        let nb = items.len();
        ensure!((2..=6).contains(&nb), "dspark batch size {nb} must be in 2..=6");
        let k_drafts: usize = match nb {
            2 => 5,
            3 => 4,
            4 => 3,
            5 => 2,
            6 => 1,
            _ => unreachable!(),
        };
        let stride = k_drafts + 1;
        let total_toks = nb * stride;
        ensure!(total_toks <= self.scratch.max_batch);
        self.flush_async_prefill()?;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, total_toks);
        flight.set_subop(FlightSubop::DsparkDraft);

        let t0 = Instant::now();
        let mut all_drafts: Vec<[u32; 5]> = Vec::with_capacity(nb);
        let vocab = ds41::VOCAB_SIZE;
        for (s_idx, it) in items.iter_mut().enumerate() {
            ensure!(it.pos > 0 && it.pos + stride < self.scratch.max_seq_len);
            let draft = if it.temperature > 1e-4 {
                let d = self.dspark_draft_k_prob(
                    it.seq_slot,
                    count_i32(it.pos - 1),
                    it.tok_cur,
                    it.temperature,
                    it.top_p,
                    &mut it.rng_state,
                    k_drafts,
                    Some(s_idx),
                )?;
                let dsp = self.dspark.as_mut().context("dspark not loaded")?;
                let b_ids = dsp.d_batch_draft_ids.as_mut_slice();
                b_ids[s_idx * k_drafts..(s_idx + 1) * k_drafts].copy_from_slice(&d[..k_drafts]);
                d
            } else {
                self.dspark_draft_5(it.seq_slot, count_i32(it.pos - 1), it.tok_cur)?
            };
            all_drafts.push(draft);
        }
        let draft_us = total_u64(t0.elapsed().as_micros());

        flight.set_subop(FlightSubop::DsparkVerify);
        let t1 = Instant::now();
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut verify_tids = Vec::with_capacity(total_toks);
        let mut verify_pos = Vec::with_capacity(total_toks);
        let mut verify_slots = Vec::with_capacity(total_toks);
        let mut hists = Vec::with_capacity(total_toks);
        let mut after_hists: Vec<Vec<[i64; 3]>> = Vec::with_capacity(nb);
        for (s_idx, it) in items.iter().enumerate() {
            let mut cur_h = it.init_hist;
            let mut seq_after = Vec::with_capacity(stride);
            for j in 0..stride {
                let tid = if j == 0 {
                    it.tok_cur
                } else {
                    all_drafts[s_idx][j - 1]
                };
                verify_tids.push(tid);
                verify_pos.push(count_i32(it.pos + j));
                verify_slots.push(it.seq_slot);
                hists.push(cur_h);
                let cid = self
                    .engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |h| h.compress_id(tid));
                cur_h = [cur_h[1], cur_h[2], cid];
                seq_after.push(cur_h);
            }
            after_hists.push(seq_after);
        }
        let zero_temps = vec![0.0f32; total_toks];
        let one_top_ps = vec![1.0f32; total_toks];
        let mut dummy_rng = 0u64;
        let target_preds = self.forward_real_step(
            &verify_tids,
            &verify_pos,
            &verify_slots,
            &hists,
            &zero_temps,
            &one_top_ps,
            &mut dummy_rng,
        )?;

        // Batch all stochastic rejection-sampling launches with ONE single CPU-GPU sync (was nb syncs!).
        let any_stochastic = items.iter().any(|it| it.temperature > 1e-4);
        if any_stochastic {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let p = dsp.d_reject_params.as_mut_slice();
            for (s_idx, it) in items.iter_mut().enumerate() {
                if it.temperature > 1e-4 {
                    let base = s_idx * 8;
                    p[base] = it.temperature;
                    p[base + 1] = it.top_p;
                    for i in 0..5 {
                        p[base + 2 + i] = next_uniform_f32(&mut it.rng_state);
                    }
                    p[base + 7] = next_uniform_f32(&mut it.rng_state);
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
            for (s_idx, it) in items.iter().enumerate() {
                if it.temperature > 1e-4 {
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_dspark_reject_sample_k_reuse_f32(
                                self.scratch.logits.as_ptr().add(s_idx * stride * vocab),
                                dsp.draft_logits_batch.as_ptr().add(s_idx * k_drafts * vocab),
                                dsp.d_batch_draft_ids.as_ptr().add(s_idx * k_drafts),
                                dsp.d_reject_params.as_ptr().add(s_idx * 8),
                                dsp.d_reject_tokens.as_mut_ptr().add(s_idx * 6),
                                dsp.d_reject_count.as_mut_ptr().add(s_idx),
                                count_i32(k_drafts),
                                count_i32(12 + s_idx * k_drafts),
                                count_i32(vocab),
                                self.stream.raw(),
                            )
                        },
                        "ds_dspark_reject_sample_k_reuse_f32",
                    )?;
                }
            }
            self.stream.sync()?;
        }

        let mut results = Vec::with_capacity(nb);
        for (s_idx, it) in items.iter_mut().enumerate() {
            let mut emitted = Vec::with_capacity(stride);
            let mut n_accepted = 0usize;
            if it.temperature > 1e-4 {
                let (raw_count, raw_tokens) = {
                    let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                    let cnt = id_usize(dsp.d_reject_count.as_slice()[s_idx]).clamp(1, stride);
                    let mut toks = [0u32; 6];
                    toks.copy_from_slice(&dsp.d_reject_tokens.as_slice()[s_idx * 6..(s_idx + 1) * 6]);
                    (cnt, toks)
                };
                self.validate_output_tokens("dspark_batch_reject", &raw_tokens[..raw_count])?;
                for (k, &tok) in raw_tokens[..raw_count].iter().enumerate() {
                    emitted.push(tok);
                    let is_eos = !it.ignore_eos && tok == ds41::EOS_TOKEN_ID;
                    if is_eos || emitted.len() >= it.max_emit {
                        break;
                    }
                    if k + 1 < raw_count {
                        n_accepted += 1;
                    }
                }
            } else {
                let pred_slice = &target_preds[s_idx * stride..(s_idx + 1) * stride];
                let draft = &all_drafts[s_idx];
                for k in 0..stride {
                    let pred = pred_slice[k];
                    emitted.push(pred);
                    let is_eos = !it.ignore_eos && pred == ds41::EOS_TOKEN_ID;
                    if is_eos || emitted.len() >= it.max_emit {
                        break;
                    }
                    if k < k_drafts && pred == draft[k] {
                        n_accepted += 1;
                    } else {
                        break;
                    }
                }
            }
            let consumed = emitted.len();
            results.push((emitted, after_hists[s_idx][consumed - 1], n_accepted, [draft_us, 0, 0]));
        }
        let verify_us = total_u64(t1.elapsed().as_micros());
        for r in &mut results {
            r.3[1] = verify_us;
        }
        Ok(results)
    }

}
