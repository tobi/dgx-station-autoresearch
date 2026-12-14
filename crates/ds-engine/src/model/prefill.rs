/// Return of one exact `DSpark-5` decode step: the emited tokens, the updated Engram history, the
/// number of accepted drafts, and `[draft_us, verify_us, 0]` for the trace.
pub(crate) type DsparkDecodeReturn = Result<(Vec<u32>, [i64; 3], usize, [u64; 3])>;

/// Batched twin of [`DsparkDecodeReturn`], one entry per decoded row.
pub(crate) type DsparkBatchDecodeReturn = Result<Vec<(Vec<u32>, [i64; 3], usize, [u64; 3])>>;

use crate::nums::{    addr_ptr, addr_ptr_mut, byte_u8, count_i32, dim_usize, id_usize, idx_usize, ptr_usize,
    ptr_usize_mut, total_u64,
};

use super::{
    Context, DsparkBatchItem, ENC_SWA_LAYERS, EXP_STRIDE, FlightGuard, FlightPhase,
    FlightSubop, Gb300ModelRunner, Instant, MAX_MTP_BOUNCE_SLOTS, MAX_PREFILL_GROUP,
    MAX_PREFIX_WIN_BLOCKS_PER_SNAP, MAX_WIN_BOUNCE_SLOTS, Ordering, PREFILL_DSPARK_TAIL_M,
    PREFILL_STAGE_MAX_PER_BANK, PREFILL_WIN_RING, PREFIX_WIN_BLOCK, PendingWinBlock,
    PrefetchedEngram, Result, WIN_KV_BYTES, WINDOW_RING_CAP, batch_chunk_tile_range, bf16,
    check_cuda, ds41, ensure, ffi, hash_prefill_tokens, merge_cold_expert_routes, next_uniform_f32,
    prefill_chunk_needs_dspark_seed, prefill_completed_window_blocks, prefill_indexer_compact_plan,
    prefill_yoco_decoder_window, schedule_dspark_varlen_by_confidence, size_f32,
};

impl Gb300ModelRunner {
    /// Maximum prompt prefill chunk size supported by this runner (`8192` with `PrefillScratch`, else `<= 16`).
    #[inline]
    pub fn max_prefill_chunk(&self) -> usize {
        self.prefill_scratch
            .as_ref()
            .map_or_else(|| self.scratch.max_batch.min(16), |p| p.max_m)
    }

    /// Maximum consecutive large chunks coalesced into one layer-major prefill group (`1..=4`).
    #[inline]
    pub fn max_prefill_group(&self) -> usize {
        self.prefill_scratch
            .as_ref()
            .map_or(1, |p| p.group_slots.len().max(1))
    }

    /// Number of transformer layers loaded in this runner.
    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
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
        self.ensure_kv_pages_writable_range(seq_slot_u, start_pos, start_pos + k)?;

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
        let enc_layers = n_layers.min(ENC_SWA_LAYERS);
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        let win_blk_bytes = enc_layers * blk_bytes;
        let mtp_blk_bytes = ds41::NUM_MTP_LAYERS * blk_bytes;
        let strip_m = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some")
            .strip_m;
        let yoco = prefill_yoco_decoder_window(
            start_pos,
            k,
            prompt_len,
            is_final,
            shared_target,
            n_layers,
        );
        let encoder_only_chunk = yoco.active_layers <= ENC_SWA_LAYERS && n_layers > ENC_SWA_LAYERS;
        let need_dspark_seed = self.dspark.is_some()
            && !encoder_only_chunk
            && (self.in_warmup
                || is_final
                || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target));
        let dspark_cap = if yoco.dec_k > 0 { yoco.dec_k } else { k };
        let dspark_tail_m = dspark_cap.min(PREFILL_DSPARK_TAIL_M.min(strip_m));
        let dspark_tail_off = k - dspark_tail_m;
        let enc_min_win_pos = self.slot_enc_min_win_pos.get(seq_slot_u).copied().unwrap_or(0);
        let dec_min_win_pos = self.slot_dec_min_win_pos.get(seq_slot_u).copied().unwrap_or(0);

        // Capture encoder-only (layers 0..=20) 128-token `WindowBlock`s even on `encoder_only_chunk`
        // so arbitrary partial-prefix restores work across long (>8k) prompts too!
        let existing_blocks = self.slot_total_win_blocks(seq_slot_u);
        let block_ids = if self.is_probe_mode || self.in_warmup {
            Vec::new()
        } else {
            prefill_completed_window_blocks(
                existing_blocks,
                start_pos,
                k,
                prompt_len,
                MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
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
        let win_bounce_win_ptr: *mut u8 = wb_bank_idx
            .and_then(|bi| self.win_bounce.as_ref().map(|p| p.banks[bi].window_kv.as_ptr().cast_mut()))
            .unwrap_or(std::ptr::null_mut());
        let win_bounce_mtp_ptr: *mut u8 = wb_bank_idx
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
        let win_ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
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

            let active_layers = yoco.active_layers;
            for lid in 0..active_layers {
            flight.set_layer(Some(byte_u8(lid)));
            flight.set_subop(FlightSubop::GpuExec);
            let layer = &self.layers[lid];
            let is_last = lid + 1 == n_layers;
            // DeepInfer YOCO Decoder SWA bounded replay: layers 0..=20 run on all `k` tokens,
            // while consumer layers 21..39 compact to the trailing `yoco.dec_k` (~144) tokens.
            let is_dec = lid >= ENC_SWA_LAYERS;
            let l_off = if is_dec { yoco.dec_off } else { 0 };
            let l_k = if is_dec { yoco.dec_k } else { k };
            let l_m = count_i32(l_k);
            let l_start_pos = start_pos + l_off;
            let l_min_win_pos = if is_dec {
                if yoco.dec_off > 0 {
                    l_start_pos.max(dec_min_win_pos)
                } else {
                    dec_min_win_pos
                }
            } else {
                enc_min_win_pos
            };
            // SAFETY: `l_off <= k` keeps every sliced pointer strictly inside the prefill buffers.
            let h_a_l = unsafe { h_a.add(l_off * hc_u * d_u) };
            // SAFETY: `l_off <= k` keeps every sliced pointer strictly inside the prefill buffers.
            let h_alt_l = unsafe { h_b.add(l_off * hc_u * d_u) };
            // SAFETY: `l_off <= k` keeps every sliced pointer strictly inside the prefill buffers.
            let pm_a_l = unsafe { pm_a.add(l_off * hc_u) };
            // SAFETY: `l_off <= k` keeps every sliced pointer strictly inside the prefill buffers.
            let pm_alt_l = unsafe { pm_b.add(l_off * hc_u) };
            // SAFETY: `l_off <= k` keeps every sliced pointer strictly inside the prefill buffers.
            let pos_l = unsafe { in_bank.d_pos_ids.as_ptr().add(l_off) };
            // SAFETY: `l_off <= k` keeps every sliced pointer strictly inside the prefill buffers.
            let slot_l = unsafe { in_bank.d_seq_slots.as_ptr().add(l_off) };
            // SAFETY: `l_off <= k` keeps every sliced pointer strictly inside the prefill buffers.
            let cand_l = unsafe {
                prefill.cand_blocks.as_ptr().cast_mut().add(l_off * ds41::CANDIDATE_TOPK_BLOCKS)
            };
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
                                prefill.q_bf16_ptr(),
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
                                prefill.q_bf16_ptr(),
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
                let dsp_rel_off = l_k - dspark_tail_m;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_extract_hc_mean_bf16(
                            h_a_l.add(dsp_rel_off * hc_u * d_u),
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

            // Stage prior valid sliding window into per-layer prefill ring ONCE per layer.
            // During bounded replay (`l_min_win_pos >= l_start_pos`), copy_prev = 0 (skip stale slots).
            let win_slot_off = (lid * max_b + seq_slot_u) * win_ring_bytes;
            let win_slot_ptr =
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                unsafe { self.scratch.window_kv.as_ptr().cast_mut().add(win_slot_off) };
            let copy_prev = l_start_pos.saturating_sub(l_min_win_pos).min(ds41::SLIDING_WINDOW);
            if copy_prev > 0 {
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_mxfp8(
                            win_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(l_start_pos),
                            count_i32(copy_prev),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(PREFILL_WIN_RING),
                            s,
                        )
                    },
                    "prefill_win_kv_prepare",
                )?;
            }

            // Fast path on Layer 39 when !is_final: write ONLY window_kv[39],
            // skipping dead Layer-39 attention, shared expert, MoE (incl. 54 cold experts!), and norms.
            if is_last && !is_final && layer.compressor.is_none() {
                let mut so = 0usize;
                while so < l_k {
                    let sub_m = (l_k - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                h_a_l.add(so * hc_u * d_u),
                                pm_a_l.add(so * hc_u),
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
                            ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                                prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                qr_kv_stride,
                                layer.kv_norm.as_ptr(),
                                rope_ptr,
                                pos_l.add(so),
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
                    so += sub_m;
                }
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_mxfp8(
                            prefill.prefill_win_kv.as_ptr(),
                            win_slot_ptr,
                            count_i32(l_start_pos),
                            l_m,
                            count_i32(PREFILL_WIN_RING),
                            count_i32(WINDOW_RING_CAP),
                            s,
                        )
                    },
                    "prefill_last_win_kv_commit",
                )?;
                break;
            }

            // STEP B: Causal <=512-token strips for Attention + Compressor/Indexer + MLA + wo + Shared Expert!
            let (comp_ptr, comp_pt_ptr, comp_max_pages, max_comp, topk) =
                if let Some(src) = layer.kv_src_idx {
                    let clen = self.scratch.compress_max_lens[src];
                    let pkv = &self.scratch.paged_kv[src];
                    (
                        pkv.compress_kv_pool.as_ptr(),
                        pkv.slot_page_table_ptr(seq_slot_u),
                        pkv.max_pages_i32(),
                        count_i32(clen),
                        count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                    )
                } else {
                    (
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        0,
                        count_i32(ds41::SLIDING_WINDOW),
                    )
                };

            let mut aux_d2h_pending = false;
            let mut so = 0usize;
            while so < l_k {
                let sub_m = (l_k - so).min(strip_m);
                let sm = count_i32(sub_m);
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let h_a_s = unsafe { h_a_l.add(so * hc_u * d_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let h_b_strip = unsafe { h_alt_l.add(so * hc_u * d_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let h_norm_s = unsafe { prefill.h_norm.as_ptr().cast_mut().add(so * d_u) };
                // SAFETY: sub_out is allocated for all rows, so each strip's
                // BF16 shared output survives until the post-MoE reduction.
                let sub_out_s = unsafe { prefill.sub_out.as_ptr().cast_mut().add(so * d_u) };
                if aux_d2h_pending {
                    self.ev_join_kv.wait_on(&self.stream)?;
                    aux_d2h_pending = false;
                }
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let pm_a_s = unsafe { pm_a_l.add(so * hc_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let pm_b_strip = unsafe { pm_alt_l.add(so * hc_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let post_s = unsafe { prefill.post_mix.as_ptr().cast_mut().add(so * hc_u) };
                let comb_s =
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    unsafe { prefill.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let pos_strip = unsafe { pos_l.add(so) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let slot_s = unsafe { slot_l.add(so) };
                let topk_s =
                    // SAFETY: l_off + so + sub_m <= k <= max_m keeps the sliced pointer inside d_active_topk_idxs.
                    unsafe { prefill.d_active_topk_idxs.as_ptr().cast_mut().add((l_off + so) * topk_row) };
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                let cand_s = unsafe { cand_l.add(so * ds41::CANDIDATE_TOPK_BLOCKS) };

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
                        ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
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
                                let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                                ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                                    prefill.idx_k_raw_f32.as_ptr(),
                                    kn.as_ptr(),
                                    prefill.comp_latent.as_ptr(),
                                    rope_ptr,
                                    pos_strip,
                                    slot_s,
                                    pkv.index_k_pool.as_ptr().cast_mut(),
                                    pkv.compress_kv_pool.as_ptr().cast_mut(),
                                    pkv.page_table.as_ptr(),
                                    pkv.max_pages_i32(),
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
                                prefill.q_bf16_ptr(),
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
                                let pkv = &self.scratch.paged_kv[idx.kv_src_idx];
                                ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                                    prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                    prefill.idx_w_f32.as_ptr().add(off * ds41::INDEX_N_HEADS),
                                    pkv.index_k_pool.as_ptr(),
                                    pkv.page_table.as_ptr(),
                                    pkv.max_pages_i32(),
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
                                prefill.q_bf16_ptr(),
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

                // 4. SWA bounded-replay window mask (when `l_min_win_pos > 0`) + Tensor Core Sparse MLA
                if l_min_win_pos > 0 {
                    check_cuda(
                        // SAFETY: `pos_strip` and `topk_s` are live device buffers for this strip.
                        unsafe {
                            ffi::ds_mask_window_topk_before_pos(
                                pos_strip,
                                topk_s,
                                sm,
                                count_i32(topk_row),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(l_min_win_pos),
                                s,
                            )
                        },
                        "prefill_mask_window_topk_bounded",
                    )?;
                }
                check_cuda(
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged(
                            prefill.q_bf16_ptr(),
                            prefill.prefill_win_kv.as_ptr(),
                            comp_ptr,
                            comp_pt_ptr,
                            comp_max_pages,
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
                            count_i32(l_min_win_pos),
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
                // Capture any 128-token WindowBlocks completed during this strip from rolling 1536-slot ring
                // asynchronously on aux_stream so main_stream never drains compute for D2H copies!
                if !win_bounce_win_ptr.is_null() && lid < enc_layers {
                    let strip_start = l_start_pos + so;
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
                                ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * WIN_KV_BYTES;
                            let dst_off = bounce_slot * win_blk_bytes + lid * blk_bytes;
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
                                        blk_bytes,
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
                    ffi::ds_prefill_window_kv_commit_mxfp8(
                        prefill.prefill_win_kv.as_ptr(),
                        win_slot_ptr,
                        count_i32(l_start_pos),
                        l_m,
                        count_i32(PREFILL_WIN_RING),
                        count_i32(WINDOW_RING_CAP),
                        aux,
                    )
                },
                "prefill_win_kv_commit_aux",
            )?;
            self.ev_join_kv.record(&self.aux_stream)?;

            // STEP C: FULL l_k-TOKEN ROUTED MXFP4 MoE (up to k=8192 for encoder, <=144 for YOCO decoder!)
            // Router gate GEMM + TopK run in <=strip_m strips reusing strip-sized gate_logits!
            let mut g_so = 0usize;
            while g_so < l_k {
                let sub_m = (l_k - g_so).min(strip_m);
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

            // Q and the Engram projection are dead. This CUDA allocation is
            // 256-byte aligned and sized for k * topk * d FP32 partials.
            // The full router supplies one valid expert for every route.
            let partials = prefill.q_or_shared.as_ptr().cast_mut();
            let topk = count_i32(ds41::NUM_EXPERTS_PER_TOK);
            check_cuda(
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_partials(
                        prefill.h_norm.as_ptr(),
                        layer.expert_ptr_table.as_ptr(),
                        layer.expert_hbm_mask.as_ptr(),
                        prefill.moe_indices.as_ptr(),
                        prefill.moe_weights.as_ptr(),
                        prefill.moe_a_f16_ptr(),
                        prefill.moe_act_f16_ptr(),
                        partials,
                        prefill.moe_group_ws.as_ptr().cast_mut(),
                        prefill.d_cold_meta_uva.as_ptr().cast_mut(),
                        prefill.ev_routes_ready.raw(),
                        l_m,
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
                                    ffi::ds_moe_prefill_mxfp4_cold_range_partials(
                                        prefill.moe_a_f16_ptr(),
                                        layer.expert_ptr_table.as_ptr(),
                                        bank_base,
                                        se.as_ptr(),
                                        count_i32(b_len),
                                        prefill.moe_weights.as_ptr(),
                                        prefill.moe_act_f16_ptr(),
                                        partials,
                                        prefill.moe_group_ws.as_ptr(),
                                        t_start,
                                        t_end,
                                        l_m,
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
                                    ffi::ds_moe_prefill_mxfp4_cold_range_partials(
                                        prefill.moe_a_f16_ptr(),
                                        layer.expert_ptr_table.as_ptr(),
                                        std::ptr::null(),
                                        std::ptr::null(),
                                        0,
                                        prefill.moe_weights.as_ptr(),
                                        prefill.moe_act_f16_ptr(),
                                        partials,
                                        prefill.moe_group_ws.as_ptr(),
                                        t_start,
                                        t_end,
                                        l_m,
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
                            ffi::ds_moe_prefill_mxfp4_cold_range_partials(
                                prefill.moe_a_f16_ptr(),
                                layer.expert_ptr_table.as_ptr(),
                                std::ptr::null(),
                                std::ptr::null(),
                                0,
                                prefill.moe_weights.as_ptr(),
                                prefill.moe_act_f16_ptr(),
                                partials,
                                prefill.moe_group_ws.as_ptr(),
                                t_start,
                                t_end,
                                l_m,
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

            // Both HBM and cold W2 have written their own route rows on s.
            // Sum FP32 partials in route order, then add the shared expert,
            // as for decode. Only the last token needs the final norm.
            if is_last {
                if is_final {
                    let last = l_k - 1;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                prefill.sub_out.as_ptr().add(last * d_u),
                                partials.add(last * ds41::NUM_EXPERTS_PER_TOK * d_u),
                                h_alt_l.add(last * hc_u * d_u),
                                prefill.post_mix.as_ptr().add(last * hc_u),
                                prefill.comb_mix.as_ptr().add(last * hc_u * hc_u),
                                h_a_l.add(last * hc_u * d_u),
                                pm_a_l.add(last * hc_u),
                                self.final_norm.as_ptr(),
                                prefill.h_norm.as_ptr().cast_mut(),
                                1,
                                2, // REDUCE_TOPK
                                topk,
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
                        ffi::ds_hc_post_add_moe_partials_batch_bf16(
                            prefill.sub_out.as_ptr(),
                            partials,
                            h_alt_l,
                            prefill.post_mix.as_ptr(),
                            prefill.comb_mix.as_ptr(),
                            h_a_l,
                            l_m,
                            topk,
                            d,
                            hc,
                            s,
                        )
                    },
                    "prefill_hc_post_ffn_add_partials",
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
                    let mtp_slot_off = (m_lid * max_b + seq_slot_u) * win_ring_bytes;
                    let mtp_slot_ptr =
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        unsafe { dsp.window_kv.as_ptr().cast_mut().add(mtp_slot_off) };
                    check_cuda(
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_prefill_window_kv_prepare_mxfp8(
                                mtp_slot_ptr,
                                prefill.prefill_win_kv.as_ptr().cast_mut(),
                                count_i32(start_pos + dspark_tail_off),
                                count_i32(ds41::SLIDING_WINDOW),
                                count_i32(WINDOW_RING_CAP),
                                count_i32(PREFILL_WIN_RING),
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
                                ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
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
                            ffi::ds_prefill_window_kv_commit_mxfp8(
                                prefill.prefill_win_kv.as_ptr(),
                                mtp_slot_ptr,
                                count_i32(start_pos + dspark_tail_off),
                                count_i32(dspark_tail_m),
                                count_i32(PREFILL_WIN_RING),
                                count_i32(WINDOW_RING_CAP),
                                s,
                            )
                        },
                        "prefill_dspark_win_commit",
                    )?;
                    if !win_bounce_mtp_ptr.is_null() {
                        for (bounce_slot, &b_idx) in block_ids.iter().enumerate() {
                            if let Some(ms) = block_mtp_slots[bounce_slot] {
                                let ring_blk_off =
                                    ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * WIN_KV_BYTES;
                                let dst_off = ms * mtp_blk_bytes + m_lid * blk_bytes;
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
                                            blk_bytes,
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
        // Once the sliding window is fully repopulated past a bounded-replay pivot, clear the guard.
        let chunk_end = start_pos + k;
        if let Some(p) = self.slot_enc_min_win_pos.get_mut(seq_slot_u)
            && *p > 0
            && chunk_end >= *p + ds41::SLIDING_WINDOW
        {
            *p = 0;
        }
        if !encoder_only_chunk
            && let Some(p) = self.slot_dec_min_win_pos.get_mut(seq_slot_u)
            && *p > 0
            && chunk_end >= *p + ds41::SLIDING_WINDOW
        {
            *p = 0;
        }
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

    /// Layer-major multi-chunk prompt prefill group (`G = 2..=4` consecutive large chunks).
    ///
    /// At each layer `l`, executes attention/KV/norms/shared/HBM-MoE for chunks `0..G` in exact
    /// causal order (`window_kv`, `compress_kv`, `index_k`, `comp_kv_state`, `comp_sc_state`, and
    /// 128-token `WindowBlock` snapshots match sequential chunk-major prefill), then merges the
    /// active cold Grace-UVA expert sets across all `G` chunks and stages each cold expert into
    /// `cold_stage_slab` ONCE per layer instead of `G` times.
    ///
    /// Falls back seamlessly to `forward_real_prefill_chunk` when `chunk_lens.len() <= 1` or when
    /// HBM headroom did not permit allocating `>= 2` `PrefillGroupSlot`s.
    ///
    /// # Errors
    ///
    /// Propagates any CUDA launcher, synchronization, or bounds error on the prefill path.
    ///
    /// # Panics
    ///
    /// Panics only if an internal `prefill_scratch` or KV-source indexer invariant is violated.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors forward_real_prefill_chunk plus the chunk_lens partition of the contiguous token slice"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "one linear layer-major launcher sequence keeping stream ordering and causal KV invariants explicit"
    )]
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "single terminal-group flag mirroring forward_real_prefill_chunk"
    )]
    pub fn forward_real_prefill_group(
        &mut self,
        seq_slot: i32,
        start_pos: usize,
        tokens: &[u32],
        chunk_lens: &[usize],
        next_tokens: Option<&[u32]>,
        init_hist: [i64; 3],
        temperature: f32,
        top_p: f32,
        final_chunk_is_terminal: bool,
        prompt_len: usize,
        shared_target: Option<usize>,
        encoded_images: Option<&[crate::vision::EncodedImage]>,
        rng_state: &mut u64,
    ) -> Result<(Option<u32>, [i64; 3])> {
        let g_count = chunk_lens.len();
        ensure!(g_count > 0, "forward_real_prefill_group requires >= 1 chunk");
        let total_k: usize = chunk_lens.iter().sum();
        ensure!(
            total_k == tokens.len(),
            "chunk_lens sum ({total_k}) != tokens.len() ({})",
            tokens.len()
        );
        if g_count == 1
            || g_count > self.max_prefill_group()
            || self.prefill_scratch.is_none()
            || chunk_lens.iter().any(|&k| k < 64)
        {
            let mut cur_pos = start_pos;
            let mut tok_off = 0usize;
            let mut cur_hist = init_hist;
            let mut last_pred = None;
            for (gi, &k) in chunk_lens.iter().enumerate() {
                let is_last_in_group = gi + 1 == g_count;
                let is_final = is_last_in_group && final_chunk_is_terminal;
                let nt = if is_last_in_group {
                    next_tokens
                } else {
                    let nk = chunk_lens[gi + 1];
                    Some(&tokens[tok_off + k..tok_off + k + nk])
                };
                let (pred, nh) = self.forward_real_prefill_chunk(
                    seq_slot,
                    cur_pos,
                    &tokens[tok_off..tok_off + k],
                    nt,
                    cur_hist,
                    if is_final { temperature } else { 0.0 },
                    if is_final { top_p } else { 1.0 },
                    is_final,
                    prompt_len,
                    shared_target,
                    encoded_images,
                    rng_state,
                )?;
                last_pred = pred;
                cur_hist = nh;
                cur_pos += k;
                tok_off += k;
            }
            return Ok((last_pred, cur_hist));
        }

        ensure!(
            seq_slot >= 0 && idx_usize(seq_slot) < self.scratch.max_batch,
            "prefill group seq_slot ({seq_slot}) out of bounds [0, {})",
            self.scratch.max_batch
        );
        let seq_slot_u = idx_usize(seq_slot);
        ensure!(
            start_pos + total_k <= self.scratch.max_seq_len,
            "prefill group range [{start_pos}..{}) exceeds max_seq_len ({})",
            start_pos + total_k,
            self.scratch.max_seq_len
        );
        self.ensure_kv_pages_writable_range(seq_slot_u, start_pos, start_pos + total_k)?;

        if !self.pending_swaps.is_empty() {
            self.commit_completed_hot_swaps()?;
        }
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefillLarge, total_k);
        flight.set_subop(FlightSubop::EngramGather);

        // Compute per-chunk slices, start positions, Engram histories, YOCO plans, and WindowBlocks.
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let n_layers = self.layers.len();
        let enc_layers = n_layers.min(ENC_SWA_LAYERS);
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        let win_blk_bytes = enc_layers * blk_bytes;
        let mtp_blk_bytes = ds41::NUM_MTP_LAYERS * blk_bytes;
        let (max_m, strip_m) = {
            let ps = self
                .prefill_scratch
                .as_ref()
                .expect("prefill_scratch checked Some");
            (ps.max_m, ps.strip_m)
        };

        let mut chunk_start_pos = Vec::with_capacity(g_count);
        let mut chunk_tok_off = Vec::with_capacity(g_count);
        let mut chunk_hists: Vec<Vec<[i64; 3]>> = Vec::with_capacity(g_count);
        let mut chunk_is_final = Vec::with_capacity(g_count);
        let mut chunk_yoco = Vec::with_capacity(g_count);
        let mut chunk_enc_only = Vec::with_capacity(g_count);
        let mut chunk_need_dspark = Vec::with_capacity(g_count);
        let mut chunk_dspark_tail_m = Vec::with_capacity(g_count);
        let mut chunk_dspark_tail_off = Vec::with_capacity(g_count);
        let mut chunk_block_ids: Vec<Vec<usize>> = Vec::with_capacity(g_count);
        let mut chunk_bounce_base = Vec::with_capacity(g_count);
        let mut all_block_ids: Vec<usize> = Vec::new();
        let mut all_block_mtp_slots: Vec<Option<usize>> = Vec::new();

        let mut cur_h = init_hist;
        let mut cur_pos = start_pos;
        let mut tok_off = 0usize;
        let mut running_blocks = self.slot_total_win_blocks(seq_slot_u);
        let mut next_mtp_slot = 0usize;
        let mut dspark_chunk_idx: Option<usize> = None;

        for (g, &k) in chunk_lens.iter().enumerate() {
            ensure!(k >= 64 && k <= max_m, "group chunk[{g}] k={k} must be in 64..={max_m}");
            let is_final_g = (g + 1 == g_count) && final_chunk_is_terminal;
            let yoco = prefill_yoco_decoder_window(
                cur_pos,
                k,
                prompt_len,
                is_final_g,
                shared_target,
                n_layers,
            );
            let enc_only = yoco.active_layers <= ENC_SWA_LAYERS && n_layers > ENC_SWA_LAYERS;
            let need_dspark = self.dspark.is_some()
                && !enc_only
                && (self.in_warmup
                    || is_final_g
                    || prefill_chunk_needs_dspark_seed(cur_pos, k, prompt_len, shared_target));
            let dspark_cap = if yoco.dec_k > 0 { yoco.dec_k } else { k };
            let dsp_tail_m = dspark_cap.min(PREFILL_DSPARK_TAIL_M.min(strip_m));
            let dsp_tail_off = k - dsp_tail_m;
            if need_dspark {
                ensure!(
                    dspark_chunk_idx.is_none(),
                    "at most one chunk per layer-major group may seed DSpark KV"
                );
                dspark_chunk_idx = Some(g);
            }

            let mut hists_g = Vec::with_capacity(k);
            for &tid in &tokens[tok_off..tok_off + k] {
                hists_g.push(cur_h);
                let cid = self
                    .engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |h| h.compress_id(tid));
                cur_h = [cur_h[1], cur_h[2], cid];
            }

            let bids = if self.is_probe_mode || self.in_warmup {
                Vec::new()
            } else {
                prefill_completed_window_blocks(
                    running_blocks,
                    cur_pos,
                    k,
                    prompt_len,
                    MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
                )
            };
            running_blocks += bids.len();
            let bounce_base = all_block_ids.len();
            for &b_idx in &bids {
                let blk_start = b_idx * PREFIX_WIN_BLOCK;
                if need_dspark
                    && blk_start >= cur_pos + dsp_tail_off
                    && next_mtp_slot < MAX_MTP_BOUNCE_SLOTS
                {
                    all_block_mtp_slots.push(Some(next_mtp_slot));
                    next_mtp_slot += 1;
                } else {
                    all_block_mtp_slots.push(None);
                }
                all_block_ids.push(b_idx);
            }

            chunk_start_pos.push(cur_pos);
            chunk_tok_off.push(tok_off);
            chunk_hists.push(hists_g);
            chunk_is_final.push(is_final_g);
            chunk_yoco.push(yoco);
            chunk_enc_only.push(enc_only);
            chunk_need_dspark.push(need_dspark);
            chunk_dspark_tail_m.push(dsp_tail_m);
            chunk_dspark_tail_off.push(dsp_tail_off);
            chunk_block_ids.push(bids);
            chunk_bounce_base.push(bounce_base);

            cur_pos += k;
            tok_off += k;
        }
        debug_assert!(
            all_block_ids.len() <= MAX_PREFILL_GROUP * MAX_WIN_BOUNCE_SLOTS,
            "group window-block capture must fit in the bounce bank"
        );

        let group_active_layers = chunk_yoco
            .iter()
            .map(|y| y.active_layers)
            .max()
            .unwrap_or(0);
        let n_dec_chunks = chunk_yoco
            .iter()
            .filter(|y| y.active_layers > ENC_SWA_LAYERS)
            .count();
        let use_uva_cand_blocks = n_dec_chunks > 1;

        let enc_min_win_pos = self.slot_enc_min_win_pos.get(seq_slot_u).copied().unwrap_or(0);
        let dec_min_win_pos = self.slot_dec_min_win_pos.get(seq_slot_u).copied().unwrap_or(0);

        // Claim reusable pinned bounce bank and drain its older DMA.
        let wb_bank_idx = if all_block_ids.is_empty() {
            None
        } else if let Some(ref mut pool) = self.win_bounce {
            let b_idx = pool.next_bank;
            pool.drain_bank(b_idx, &mut self.slot_win_blocks)?;
            pool.next_bank = b_idx ^ 1;
            Some(b_idx)
        } else {
            None
        };

        // Populate per-chunk input banks in Grace pinned RAM (0 HBM).
        let engram_table_ptrs = self.engram_table_ptrs;
        let engram_hasher = self.engram_hasher.as_deref();
        let can_engram = engram_table_ptrs.is_some() && engram_hasher.is_some();
        let mut engram_dst_addrs = [[0usize; 2]; MAX_PREFILL_GROUP];
        let next_prefetch_plan = {
            let prefill = self
                .prefill_scratch
                .as_mut()
                .expect("prefill_scratch checked Some");
            // Drop any stale single-chunk prefetch; group gathers all G chunks on background thread.
            prefill.prefetched_engram = None;
            for (g, &k) in chunk_lens.iter().enumerate() {
                let bank = &mut prefill.group_slots[g].input_bank;
                if bank.in_flight {
                    bank.done_ev.sync()?;
                    bank.in_flight = false;
                }
                let t_off = chunk_tok_off[g];
                let s_pos = chunk_start_pos[g];
                bank.d_token_ids.as_mut_slice()[..k].copy_from_slice(&tokens[t_off..t_off + k]);
                let pos_sl = bank.d_pos_ids.as_mut_slice();
                let slot_sl = bank.d_seq_slots.as_mut_slice();
                for i in 0..k {
                    pos_sl[i] = count_i32(s_pos + i);
                    slot_sl[i] = seq_slot;
                }
                engram_dst_addrs[g] = [
                    ptr_usize_mut(bank.engram_emb_uva[0].as_mut_slice().as_mut_ptr()),
                    ptr_usize_mut(bank.engram_emb_uva[1].as_mut_slice().as_mut_ptr()),
                ];
            }
            if can_engram && !self.in_warmup && !self.is_probe_mode && !final_chunk_is_terminal {
                next_tokens.and_then(|nt| {
                    if nt.len() >= 64 && nt.len() <= prefill.max_m {
                        let nb_idx = prefill.input_bank_idx;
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
            }
        };
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        let engram_ready: [[std::sync::atomic::AtomicBool; 2]; MAX_PREFILL_GROUP] =
            std::array::from_fn(|_| {
                [
                    std::sync::atomic::AtomicBool::new(!can_engram),
                    std::sync::atomic::AtomicBool::new(!can_engram),
                ]
            });
        let engram_err: parking_lot::Mutex<Option<anyhow::Error>> = parking_lot::Mutex::new(None);
        let next_prefetched_ok = std::sync::atomic::AtomicBool::new(false);
        let wait_engram = |g: usize, eng_idx: usize| -> Result<()> {
            while !engram_ready[g][eng_idx].load(std::sync::atomic::Ordering::Acquire) {
                std::thread::yield_now();
            }
            if let Some(err) = engram_err.lock().take() {
                return Err(err);
            }
            Ok(())
        };

        flight.set_subop(FlightSubop::GpuExec);
        let prefill = self
            .prefill_scratch
            .as_ref()
            .expect("prefill_scratch checked Some");
        let win_bounce_win_ptr: *mut u8 = wb_bank_idx
            .and_then(|bi| {
                self.win_bounce
                    .as_ref()
                    .map(|p| p.banks[bi].window_kv.as_ptr().cast_mut())
            })
            .unwrap_or(std::ptr::null_mut());
        let win_bounce_mtp_ptr: *mut u8 = wb_bank_idx
            .and_then(|bi| {
                self.win_bounce
                    .as_ref()
                    .map(|p| p.banks[bi].mtp_window_kv.as_ptr().cast_mut())
            })
            .unwrap_or(std::ptr::null_mut());
        let s = self.stream.raw();
        let aux = self.aux_stream.raw();
        let swap_s = self.swap_stream.raw();
        let d_u = ds41::HIDDEN_SIZE;
        let hc_u = ds41::HC_MULT;
        let d = count_i32(d_u);
        let hc = count_i32(hc_u);
        let qr_kv_stride = count_i32(ds41::Q_LORA_RANK + ds41::HEAD_DIM);
        let h_b_shared = prefill.h_hc_alt.as_ptr().cast_mut();
        let pm_b_shared = prefill.next_pre_mix.as_ptr().cast_mut();
        let max_b = self.scratch.max_batch;
        let win_ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let topk_row = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK;
        let idx_q_row = ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM;
        let eng_row = ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;

        std::thread::scope(|scope| -> Result<()> {
            if let (Some(ptrs), Some(hasher)) = (engram_table_ptrs, engram_hasher) {
                let ready_ref = &engram_ready;
                let err_ref = &engram_err;
                let next_ok_ref = &next_prefetched_ok;
                let hists_ref = &chunk_hists;
                let tok_off_ref = &chunk_tok_off;
                let next_done_ev = next_prefetch_plan.map(|(nb_idx, need_sync, _, _, _)| {
                    (need_sync, &prefill.input_banks[nb_idx].done_ev)
                });
                let next_job =
                    next_prefetch_plan.map(|(_, _, n_ptrs, nt, _)| (n_ptrs, nt, cur_h));
                scope.spawn(move || {
                    // Gather eng_idx=0 (Layer 1) for all G chunks first, then eng_idx=1 (Layer 14).
                    for eng_idx in 0..2 {
                        let (w_addr, w_len, s_addr, s_len) = ptrs[eng_idx];
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "reconstructing live UVA/mmap slices from table addresses"
                        )]
                        // SAFETY: addresses come from live mmap/UVA slabs owned by the runner for this scope.
                        let (w_bytes, s_bytes) = unsafe {
                            (
                                std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                                std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                            )
                        };
                        for (g, &k) in chunk_lens.iter().enumerate() {
                            let t_off = tok_off_ref[g];
                            let elems = k * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM;
                            // SAFETY: pinned UVA buffer owned by group_slots[g].input_bank for this scope.
                            let out_bf16: &mut [bf16] = unsafe {
                                std::slice::from_raw_parts_mut(
                                    addr_ptr_mut::<u16>(engram_dst_addrs[g][eng_idx]).cast::<bf16>(),
                                    elems,
                                )
                            };
                            if let Err(e) = hasher.hash_and_gather_dequant_bf16(
                                eng_idx,
                                &tokens[t_off..t_off + k],
                                &hists_ref[g],
                                w_bytes,
                                s_bytes,
                                out_bf16,
                            ) {
                                *err_ref.lock() = Some(e);
                            }
                            std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
                            ready_ref[g][eng_idx]
                                .store(true, std::sync::atomic::Ordering::Release);
                        }
                    }
                    if let Some((n_ptrs, nt, init_nh)) = next_job {
                        if let Some((true, ev)) = next_done_ev
                            && ev.sync().is_err()
                        {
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
                                reason = "reconstructing live UVA/mmap slices from table addresses"
                            )]
                            // SAFETY: addresses come from live mmap/UVA slabs owned by the runner for this scope.
                            let (w_bytes, s_bytes) = unsafe {
                                (
                                    std::slice::from_raw_parts(addr_ptr::<u8>(w_addr), w_len),
                                    std::slice::from_raw_parts(addr_ptr::<u8>(s_addr), s_len),
                                )
                            };
                            // SAFETY: pinned UVA buffer owned by input_banks[nb_idx] for this scope.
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

            // Layer-major outer loop: stage each active cold Grace-UVA expert ONCE per layer!
            for lid in 0..group_active_layers {
                flight.set_layer(Some(byte_u8(lid)));
                flight.set_subop(FlightSubop::GpuExec);
                let layer = &self.layers[lid];
                let is_last = lid + 1 == n_layers;
                let is_dec = lid >= ENC_SWA_LAYERS;
                let rope_ptr = if layer.compress_ratio == 0 {
                    self.rope_cos_sin_sw.as_ptr()
                } else {
                    self.rope_cos_sin.as_ptr()
                };
                let win_slot_off = (lid * max_b + seq_slot_u) * win_ring_bytes;
                // SAFETY: fixed offset stays inside window_kv allocation.
                let win_slot_ptr = unsafe { self.scratch.window_kv.as_ptr().cast_mut().add(win_slot_off) };
                let (comp_ptr, comp_pt_ptr, comp_max_pages, max_comp, topk_i32) =
                    if let Some(src) = layer.kv_src_idx {
                        let clen = self.scratch.compress_max_lens[src];
                        let pkv = &self.scratch.paged_kv[src];
                        (
                            pkv.compress_kv_pool.as_ptr(),
                            pkv.slot_page_table_ptr(seq_slot_u),
                            pkv.max_pages_i32(),
                            count_i32(clen),
                            count_i32(ds41::SLIDING_WINDOW + ds41::INDEX_TOPK),
                        )
                    } else {
                        (
                            std::ptr::null(),
                            std::ptr::null(),
                            0,
                            0,
                            count_i32(ds41::SLIDING_WINDOW),
                        )
                    };

                // Partition active chunks at this layer; identify which ones run MoE (vs L39 fast-skip).
                let mut active_chunks: Vec<usize> = Vec::with_capacity(g_count);
                let mut moe_chunks: Vec<usize> = Vec::with_capacity(g_count);
                for g in 0..g_count {
                    if lid < chunk_yoco[g].active_layers {
                        active_chunks.push(g);
                        if !(is_last && !chunk_is_final[g] && layer.compressor.is_none()) {
                            moe_chunks.push(g);
                        }
                    }
                }
                let last_moe_g = moe_chunks.last().copied();

                // PHASE 1: Causal order g = 0 -> 1 -> ... -> G-1 for Attention + KV + Shared + HBM MoE.
                for &g in &active_chunks {
                    let k = chunk_lens[g];
                    let m = count_i32(k);
                    let c_start_pos = chunk_start_pos[g];
                    let yoco = chunk_yoco[g];
                    let l_off = if is_dec { yoco.dec_off } else { 0 };
                    let l_k = if is_dec { yoco.dec_k } else { k };
                    let l_m = count_i32(l_k);
                    let l_start_pos = c_start_pos + l_off;
                    let l_min_win_pos = if is_dec {
                        if yoco.dec_off > 0 {
                            l_start_pos.max(dec_min_win_pos)
                        } else {
                            dec_min_win_pos
                        }
                    } else {
                        enc_min_win_pos
                    };

                    let slot = &prefill.group_slots[g];
                    let in_bank = &slot.input_bank;
                    let h_a = slot.hc_buf.as_ptr().cast_mut();
                    let pm_a = slot.pre_mix.as_ptr().cast_mut();
                    // SAFETY: l_off <= k <= max_m keeps all sliced pointers in bounds.
                    let h_a_l = unsafe { h_a.add(l_off * hc_u * d_u) };
                    // SAFETY: l_off <= k <= max_m keeps all sliced pointers in bounds.
                    let h_alt_l = unsafe { h_b_shared.add(l_off * hc_u * d_u) };
                    // SAFETY: l_off <= k <= max_m keeps all sliced pointers in bounds.
                    let pm_a_l = unsafe { pm_a.add(l_off * hc_u) };
                    // SAFETY: l_off <= k <= max_m keeps all sliced pointers in bounds.
                    let pm_alt_l = unsafe { pm_b_shared.add(l_off * hc_u) };
                    // SAFETY: l_off <= k <= max_m keeps all sliced pointers in bounds.
                    let pos_l = unsafe { in_bank.d_pos_ids.as_ptr().add(l_off) };
                    // SAFETY: l_off <= k <= max_m keeps all sliced pointers in bounds.
                    let slot_l = unsafe { in_bank.d_seq_slots.as_ptr().add(l_off) };
                    let cand_base = if use_uva_cand_blocks {
                        slot.cand_blocks_uva.as_ptr().cast_mut()
                    } else {
                        prefill.cand_blocks.as_ptr().cast_mut()
                    };
                    // SAFETY: l_off <= k <= max_m keeps all sliced pointers in bounds.
                    let cand_l = unsafe { cand_base.add(l_off * ds41::CANDIDATE_TOPK_BLOCKS) };

                    if lid == 0 {
                        check_cuda(
                            // SAFETY: D2D copy within live HBM buffers on stream s.
                            unsafe {
                                ffi::ds_cuda_memcpy_d2d(
                                    pm_a.cast(),
                                    prefill.d_init_pre.as_ptr().cast(),
                                    k * hc_u * 4,
                                    s,
                                )
                            },
                            "prefill_group_init_pre_mix",
                        )?;
                        if let Some(ref embed) = self.embed_weight {
                            check_cuda(
                                // SAFETY: live device/UVA buffers sized for k tokens on stream s.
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
                                "prefill_group_embed_expand_hc",
                            )?;
                        }
                        if let (Some(vis), Some(imgs)) = (self.vision.as_ref(), encoded_images) {
                            // SAFETY: h_a is this chunk's live HBM hc_buf on self.stream.
                            unsafe {
                                vis.inject_into_chunk(imgs, c_start_pos, k, h_a, &self.stream)?;
                            }
                        }
                    }

                    if let Some(ref eng) = layer.engram {
                        wait_engram(g, eng.layer_hash_idx)?;
                        let mut so = 0usize;
                        while so < k {
                            let sub_m = (k - so).min(strip_m);
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "offset arithmetic and launcher are one stream-ordered step"
                                )]
                                // SAFETY: live UVA/HBM buffers sized for k tokens on stream s.
                                unsafe {
                                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                                        in_bank.engram_emb_uva[eng.layer_hash_idx]
                                            .as_ptr()
                                            .add(so * eng_row),
                                        eng.wkv.weight.as_ptr(),
                                        eng.wkv.scale_swizzled.as_ptr(),
                                        prefill.q_bf16_ptr(),
                                        count_i32(sub_m),
                                        count_i32(eng.wkv.n),
                                        count_i32(eng.wkv.k),
                                        s,
                                    )
                                },
                                "prefill_group_engram_wkv",
                            )?;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "offset arithmetic and launcher are one stream-ordered step"
                                )]
                                // SAFETY: live HBM buffers sized for k tokens on stream s.
                                unsafe {
                                    ffi::ds_engram_gate_bf16(
                                        h_a.add(so * hc_u * d_u),
                                        prefill.q_bf16_ptr(),
                                        eng.q_weight.as_ptr(),
                                        eng.k_weight.as_ptr(),
                                        count_i32(sub_m),
                                        d,
                                        hc,
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "prefill_group_engram_gate",
                            )?;
                            so += sub_m;
                        }
                    }

                    if chunk_need_dspark[g] && (37..=39).contains(&lid) {
                        debug_assert!(layer.indexer.is_none(), "L37..L39 must not read cand_blocks");
                        let dsp_tail_m = chunk_dspark_tail_m[g];
                        let dsp_rel_off = l_k - dsp_tail_m;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "offset arithmetic and launcher are one stream-ordered step"
                            )]
                            // SAFETY: live HBM buffers sized for l_k tokens on stream s.
                            unsafe {
                                ffi::ds_extract_hc_mean_bf16(
                                    h_a_l.add(dsp_rel_off * hc_u * d_u),
                                    prefill.dspark_main_hidden_ptr(),
                                    count_i32(lid - 37),
                                    3,
                                    count_i32(dsp_tail_m),
                                    d,
                                    hc,
                                    s,
                                )
                            },
                            "prefill_group_dspark_extract_hc_mean",
                        )?;
                    }

                    // Stage prior sliding window from window_kv[lid, seq_slot] (updated by chunk g-1!).
                    let copy_prev =
                        l_start_pos.saturating_sub(l_min_win_pos).min(ds41::SLIDING_WINDOW);
                    if copy_prev > 0 {
                        check_cuda(
                            // SAFETY: live HBM window ring buffers on stream s.
                            unsafe {
                                ffi::ds_prefill_window_kv_prepare_mxfp8(
                                    win_slot_ptr,
                                    prefill.prefill_win_kv.as_ptr().cast_mut(),
                                    count_i32(l_start_pos),
                                    count_i32(copy_prev),
                                    count_i32(WINDOW_RING_CAP),
                                    count_i32(PREFILL_WIN_RING),
                                    s,
                                )
                            },
                            "prefill_group_win_kv_prepare",
                        )?;
                    }

                    // Fast path on Layer 39 when !is_final: write ONLY window_kv[39].
                    if is_last && !chunk_is_final[g] && layer.compressor.is_none() {
                        let mut so = 0usize;
                        while so < l_k {
                            let sub_m = (l_k - so).min(strip_m);
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "offset arithmetic and launcher are one stream-ordered step"
                                )]
                                // SAFETY: live HBM buffers sized for l_k tokens on stream s.
                                unsafe {
                                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                                        h_a_l.add(so * hc_u * d_u),
                                        pm_a_l.add(so * hc_u),
                                        layer.attn_norm.as_ptr(),
                                        prefill.h_norm.as_ptr().cast_mut().add(so * d_u),
                                        count_i32(sub_m),
                                        d,
                                        hc,
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "prefill_group_last_pre_attn_norm",
                            )?;
                            check_cuda(
                                // SAFETY: live HBM buffers on stream s.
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
                                "prefill_group_last_wq_a_kv",
                            )?;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "offset arithmetic and launcher are one stream-ordered step"
                                )]
                                // SAFETY: live HBM/UVA buffers on stream s.
                                unsafe {
                                    ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                                        prefill.qr.as_ptr().add(ds41::Q_LORA_RANK),
                                        qr_kv_stride,
                                        layer.kv_norm.as_ptr(),
                                        rope_ptr,
                                        pos_l.add(so),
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
                                "prefill_group_last_kv_scatter",
                            )?;
                            so += sub_m;
                        }
                        check_cuda(
                            // SAFETY: live HBM window ring buffers on stream s.
                            unsafe {
                                ffi::ds_prefill_window_kv_commit_mxfp8(
                                    prefill.prefill_win_kv.as_ptr(),
                                    win_slot_ptr,
                                    count_i32(l_start_pos),
                                    l_m,
                                    count_i32(PREFILL_WIN_RING),
                                    count_i32(WINDOW_RING_CAP),
                                    s,
                                )
                            },
                            "prefill_group_last_win_kv_commit",
                        )?;
                        continue;
                    }

                    // STEP B: Causal <=strip_m strips for Attention + Compressor/Indexer + MLA + Shared Expert.
                    let mut aux_d2h_pending = false;
                    let mut so = 0usize;
                    while so < l_k {
                        let sub_m = (l_k - so).min(strip_m);
                        let sm = count_i32(sub_m);
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let h_a_s = unsafe { h_a_l.add(so * hc_u * d_u) };
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let h_b_strip = unsafe { h_alt_l.add(so * hc_u * d_u) };
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let h_norm_s = unsafe { prefill.h_norm.as_ptr().cast_mut().add(so * d_u) };
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let sub_out_s = unsafe { prefill.sub_out.as_ptr().cast_mut().add(so * d_u) };
                        if aux_d2h_pending {
                            self.ev_join_kv.wait_on(&self.stream)?;
                            aux_d2h_pending = false;
                        }
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let pm_a_s = unsafe { pm_a_l.add(so * hc_u) };
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let pm_b_strip = unsafe { pm_alt_l.add(so * hc_u) };
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let post_s = unsafe { slot.post_mix.as_ptr().cast_mut().add(so * hc_u) };
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let comb_s =
                            unsafe { slot.comb_mix.as_ptr().cast_mut().add(so * hc_u * hc_u) };
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let pos_strip = unsafe { pos_l.add(so) };
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let slot_s = unsafe { slot_l.add(so) };
                        // SAFETY: l_off + so + sub_m <= k <= max_m keeps every strip pointer in bounds.
                        let topk_s = unsafe {
                            slot.d_active_topk_idxs
                                .as_ptr()
                                .cast_mut()
                                .add((l_off + so) * topk_row)
                        };
                        // SAFETY: so + sub_m <= l_k keeps every strip pointer in bounds.
                        let cand_s = unsafe { cand_l.add(so * ds41::CANDIDATE_TOPK_BLOCKS) };

                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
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
                            "prefill_group_hc_pre_attn_norm",
                        )?;
                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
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
                            "prefill_group_wq_a_kv",
                        )?;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "offset arithmetic and launcher are one stream-ordered step"
                            )]
                            // SAFETY: live HBM/UVA buffers on stream s.
                            unsafe {
                                ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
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
                            "prefill_group_kv_norm_rope_scatter",
                        )?;
                        if let Some(ref idx) = layer.indexer {
                            if let Some(ref comp) = layer.compressor {
                                check_cuda(
                                    // SAFETY: live HBM buffers on stream s.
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
                                    "prefill_group_comp_wkv",
                                )?;
                                let (sc_ptr, kv_st_ptr, sc_st_ptr) = if let Some(ref wg) = comp.wgate {
                                    check_cuda(
                                        // SAFETY: live HBM buffers on stream s.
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
                                        "prefill_group_comp_wgate",
                                    )?;
                                    (
                                        prefill.comp_sc_f32.as_ptr(),
                                        self.scratch.comp_kv_state[comp.kv_src_idx]
                                            .as_ptr()
                                            .cast_mut(),
                                        self.scratch.comp_sc_state[comp.kv_src_idx]
                                            .as_ptr()
                                            .cast_mut(),
                                    )
                                } else {
                                    (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut())
                                };
                                check_cuda(
                                    // SAFETY: live HBM/UVA buffers on stream s.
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
                                    "prefill_group_compressor_pool_norm",
                                )?;
                                let wk = idx.wk.as_ref().expect("kv source indexer owns wk");
                                let kn = idx.k_norm.as_ref().expect("kv source indexer owns k_norm");
                                check_cuda(
                                    // SAFETY: live HBM buffers on stream s.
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
                                    "prefill_group_indexer_wk",
                                )?;
                                check_cuda(
                                    // SAFETY: live HBM/UVA buffers on stream s.
                                    unsafe {
                                        let pkv = &self.scratch.paged_kv[comp.kv_src_idx];
                                        ffi::ds_indexer_append_k_and_rope_latent_fp4_paged(
                                            prefill.idx_k_raw_f32.as_ptr(),
                                            kn.as_ptr(),
                                            prefill.comp_latent.as_ptr(),
                                            rope_ptr,
                                            pos_strip,
                                            slot_s,
                                            pkv.index_k_pool.as_ptr().cast_mut(),
                                            pkv.compress_kv_pool.as_ptr().cast_mut(),
                                            pkv.page_table.as_ptr(),
                                            pkv.max_pages_i32(),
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
                                    "prefill_group_indexer_append_k",
                                )?;
                            }
                            check_cuda(
                                // SAFETY: live HBM buffers on stream s.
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
                                "prefill_group_indexer_weights_proj",
                            )?;
                            check_cuda(
                                // SAFETY: live HBM buffers on stream s.
                                unsafe {
                                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                        prefill.qr.as_ptr(),
                                        qr_kv_stride,
                                        layer.q_norm.as_ptr(),
                                        layer.wq_b.weight.as_ptr(),
                                        layer.wq_b.scale_swizzled.as_ptr(),
                                        prefill.q_bf16_ptr(),
                                        sm,
                                        count_i32(layer.wq_b.n),
                                        count_i32(layer.wq_b.k),
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "prefill_group_q_norm_wq_b_idx_fused",
                            )?;
                            check_cuda(
                                // SAFETY: live HBM buffers on stream s.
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
                                "prefill_group_indexer_wq_b_prequant",
                            )?;
                            check_cuda(
                                // SAFETY: live HBM/UVA buffers on stream s.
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
                                "prefill_group_indexer_rope_q",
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
                            let max_pos_in_strip = l_start_pos + so + sub_m.saturating_sub(1);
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
                                        reason = "offset arithmetic and launcher are one stream-ordered step"
                                    )]
                                    // SAFETY: live HBM/UVA buffers on stream s.
                                    unsafe {
                                        let pkv = &self.scratch.paged_kv[idx.kv_src_idx];
                                        ffi::ds_indexer_score_topk_candidates_ring_strided_fp4_paged(
                                            prefill.idx_q_bf16.as_ptr().add(off * idx_q_row),
                                            prefill
                                                .idx_w_f32
                                                .as_ptr()
                                                .add(off * ds41::INDEX_N_HEADS),
                                            pkv.index_k_pool.as_ptr(),
                                            pkv.page_table.as_ptr(),
                                            pkv.max_pages_i32(),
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
                                    "prefill_group_indexer_score_topk_strip",
                                )?;
                                off += sub;
                            }
                        } else {
                            check_cuda(
                                // SAFETY: live HBM buffers on stream s.
                                unsafe {
                                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                                        prefill.qr.as_ptr(),
                                        qr_kv_stride,
                                        layer.q_norm.as_ptr(),
                                        layer.wq_b.weight.as_ptr(),
                                        layer.wq_b.scale_swizzled.as_ptr(),
                                        prefill.q_bf16_ptr(),
                                        sm,
                                        count_i32(layer.wq_b.n),
                                        count_i32(layer.wq_b.k),
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "prefill_group_q_norm_wq_b",
                            )?;
                            if layer.compress_ratio == 0 {
                                check_cuda(
                                    // SAFETY: live HBM/UVA buffers on stream s.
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
                                    "prefill_group_build_window_topk_idxs",
                                )?;
                            }
                        }

                        if l_min_win_pos > 0 {
                            check_cuda(
                                // SAFETY: live HBM/UVA buffers on stream s.
                                unsafe {
                                    ffi::ds_mask_window_topk_before_pos(
                                        pos_strip,
                                        topk_s,
                                        sm,
                                        count_i32(topk_row),
                                        count_i32(ds41::SLIDING_WINDOW),
                                        count_i32(l_min_win_pos),
                                        s,
                                    )
                                },
                                "prefill_group_mask_window_topk_bounded",
                            )?;
                        }
                        check_cuda(
                            // SAFETY: live HBM/UVA buffers on stream s.
                            unsafe {
                                ffi::ds_sparse_mla_attn_rope_dual_qkv_bounded_mxfp8_paged(
                                    prefill.q_bf16_ptr(),
                                    prefill.prefill_win_kv.as_ptr(),
                                    comp_ptr,
                                    comp_pt_ptr,
                                    comp_max_pages,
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
                                    topk_i32,
                                    size_f32(ds41::HEAD_DIM).sqrt().recip(),
                                    count_i32(l_min_win_pos),
                                    s,
                                )
                            },
                            "prefill_group_sparse_mla_attn_mxfp8",
                        )?;
                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
                            unsafe {
                                ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                                    layer.wo_a.weight.as_ptr(),
                                    layer.wo_a.scale_swizzled.as_ptr(),
                                    prefill.o_lora.as_ptr().cast_mut(),
                                    sm,
                                    count_i32(ds41::O_GROUPS),
                                    count_i32(ds41::O_LORA_RANK),
                                    count_i32(
                                        ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS,
                                    ),
                                    s,
                                )
                            },
                            "prefill_group_grouped_wo_a",
                        )?;
                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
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
                            "prefill_group_wo_b",
                        )?;
                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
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
                            "prefill_group_hc_attn_mixes",
                        )?;
                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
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
                            "prefill_group_hc_post_attn_pre_ffn_norm",
                        )?;
                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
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
                            "prefill_group_shared_w13",
                        )?;
                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
                            unsafe {
                                ffi::ds_swiglu_stacked_mxfp8_aux(
                                    prefill.ffn_gate.as_ptr(),
                                    sm,
                                    count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                                    ds41::SWIGLU_LIMIT,
                                    s,
                                )
                            },
                            "prefill_group_shared_swiglu",
                        )?;
                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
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
                            "prefill_group_shared_w2",
                        )?;
                        if !win_bounce_win_ptr.is_null() && lid < enc_layers {
                            let strip_start = l_start_pos + so;
                            let strip_end = strip_start + sub_m;
                            let b_base = chunk_bounce_base[g];
                            let mut launched_any = false;
                            for (local_slot, &b_idx) in chunk_block_ids[g].iter().enumerate() {
                                let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
                                if b_end > strip_start && b_end <= strip_end {
                                    if !launched_any {
                                        self.ev_fork_attn.record(&self.stream)?;
                                        self.ev_fork_attn.wait_on(&self.aux_stream)?;
                                        launched_any = true;
                                    }
                                    let ring_blk_off =
                                        ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING)
                                            * WIN_KV_BYTES;
                                    let dst_off =
                                        (b_base + local_slot) * win_blk_bytes + lid * blk_bytes;
                                    check_cuda(
                                        #[expect(
                                            clippy::multiple_unsafe_ops_per_block,
                                            reason = "offset arithmetic and D2H copy are one stream-ordered step"
                                        )]
                                        // SAFETY: pinned bounce bank and prefill_win_kv are live for this call.
                                        unsafe {
                                            ffi::ds_cuda_memcpy_d2h(
                                                win_bounce_win_ptr.add(dst_off).cast(),
                                                prefill
                                                    .prefill_win_kv
                                                    .as_ptr()
                                                    .add(ring_blk_off)
                                                    .cast(),
                                                blk_bytes,
                                                aux,
                                            )
                                        },
                                        "prefill_group_blk_save_win_kv_strip",
                                    )?;
                                }
                            }
                            if launched_any {
                                self.ev_join_kv.record(&self.aux_stream)?;
                                aux_d2h_pending = true;
                            }
                        }
                        check_cuda(
                            // SAFETY: live HBM buffers on stream s.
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
                            "prefill_group_hc_ffn_mixes",
                        )?;
                        so += sub_m;
                    }

                    // Commit chunk g's trailing window_kv on aux_stream overlapped with chunk g's HBM MoE.
                    self.ev_fork_attn.record(&self.stream)?;
                    self.ev_fork_attn.wait_on(&self.aux_stream)?;
                    check_cuda(
                        // SAFETY: live HBM window ring buffers on aux_stream.
                        unsafe {
                            ffi::ds_prefill_window_kv_commit_mxfp8(
                                prefill.prefill_win_kv.as_ptr(),
                                win_slot_ptr,
                                count_i32(l_start_pos),
                                l_m,
                                count_i32(PREFILL_WIN_RING),
                                count_i32(WINDOW_RING_CAP),
                                aux,
                            )
                        },
                        "prefill_group_win_kv_commit_aux",
                    )?;
                    self.ev_join_kv.record(&self.aux_stream)?;

                    // Save post-attention residual h_b -> slot.hc_buf (D2D in HBM) and seed ffn_acc = sub_out.
                    check_cuda(
                        // SAFETY: non-overlapping live HBM buffers on stream s.
                        unsafe {
                            ffi::ds_cuda_memcpy_d2d(
                                h_a_l.cast(),
                                h_alt_l.cast(),
                                l_k * hc_u * d_u * 2,
                                s,
                            )
                        },
                        "prefill_group_save_hb",
                    )?;
                    check_cuda(
                        // SAFETY: live HBM buffers sized for l_k * d elements on stream s.
                        unsafe {
                            ffi::ds_bf16_to_f32(
                                prefill.sub_out.as_ptr(),
                                slot.ffn_acc.as_ptr().cast_mut(),
                                count_i32(l_k * d_u),
                                s,
                            )
                        },
                        "prefill_group_seed_ffn_acc",
                    )?;

                    // Router gate + TopK into slot.moe_weights & shared prefill.moe_indices.
                    let mut g_so = 0usize;
                    while g_so < l_k {
                        let sub_m = (l_k - g_so).min(strip_m);
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "offset arithmetic and launcher are one stream-ordered step"
                            )]
                            // SAFETY: live HBM buffers on stream s.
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
                            "prefill_group_moe_gate_proj",
                        )?;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "offset arithmetic and launcher are one stream-ordered step"
                            )]
                            // SAFETY: live HBM buffers on stream s.
                            unsafe {
                                ffi::ds_moe_gate_topk(
                                    prefill.gate_logits.as_ptr(),
                                    layer.gate_bias.as_ptr(),
                                    slot.moe_weights
                                        .as_ptr()
                                        .cast_mut()
                                        .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                    prefill
                                        .moe_indices
                                        .as_ptr()
                                        .cast_mut()
                                        .add(g_so * ds41::NUM_EXPERTS_PER_TOK),
                                    count_i32(sub_m),
                                    count_i32(ds41::N_ROUTED_EXPERTS),
                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                    ds41::ROUTED_SCALING_FACTOR,
                                    s,
                                )
                            },
                            "prefill_group_moe_gate_topk",
                        )?;
                        g_so += sub_m;
                    }

                    // Stage 1 MoE: quantize h_norm -> slot.moe_a_fp8, build slot.moe_group_ws +
                    // slot.cold_meta_uva, and accumulate HBM hot-expert W2 directly into slot.ffn_acc!
                    // Record ev_routes_ready on the last MoE-active chunk so CPU wakes once per layer.
                    let routes_ev = if Some(g) == last_moe_g {
                        prefill.ev_routes_ready.raw()
                    } else {
                        std::ptr::null_mut()
                    };
                    check_cuda(
                        // SAFETY: live HBM/UVA buffers sized for l_k tokens on stream s.
                        unsafe {
                            ffi::ds_moe_prefill_mxfp4_prepare_and_hbm_accum(
                                prefill.h_norm.as_ptr(),
                                layer.expert_ptr_table.as_ptr(),
                                layer.expert_hbm_mask.as_ptr(),
                                prefill.moe_indices.as_ptr(),
                                slot.moe_weights.as_ptr(),
                                slot.moe_a_fp8.as_ptr().cast_mut(),
                                prefill.moe_act_f16_ptr(),
                                slot.ffn_acc.as_ptr().cast_mut(),
                                slot.moe_group_ws.as_ptr().cast_mut(),
                                slot.cold_meta_uva.as_ptr().cast_mut(),
                                routes_ev,
                                l_m,
                                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                count_i32(layer.n_routed_experts),
                                d,
                                count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                                ds41::SWIGLU_LIMIT,
                                s,
                            )
                        },
                        "prefill_group_moe_prepare_and_hbm_accum",
                    )?;

                    // Join aux_stream window_kv commit + WindowBlock D2H before chunk g+1 reads window_kv!
                    self.ev_join_kv.wait_on(&self.stream)?;
                }

                if moe_chunks.is_empty() {
                    continue;
                }

                // PHASE 2: Coalesced Cold Grace-UVA MoE — stage each unique active cold expert ONCE!
                let _ = self.stream.is_idle();
                flight.set_subop(FlightSubop::RoutesSync);
                prefill.ev_routes_ready.sync()?;
                flight.set_subop(FlightSubop::ColdStage);

                let mut cold_meta_slices: Vec<&[i32]> = Vec::with_capacity(moe_chunks.len());
                for &g in &moe_chunks {
                    cold_meta_slices.push(prefill.group_slots[g].cold_meta_uva.as_slice());
                }
                let union_cold =
                    merge_cold_expert_routes(&cold_meta_slices, ds41::N_ROUTED_EXPERTS);

                if !union_cold.is_empty() {
                    if let (Some(stage_slab), Some(uva_slab)) =
                        (prefill.cold_stage_slab.as_ref(), layer.uva_expert_slab.as_ref())
                    {
                        let num_banks = prefill.cold_stage_banks;
                        let per_bank =
                            prefill.cold_stage_per_bank.min(PREFILL_STAGE_MAX_PER_BANK);
                        let mut u_idx = 0usize;
                        while u_idx < union_cold.len() {
                            let b_end = (u_idx + per_bank).min(union_cold.len());
                            let batch = &union_cold[u_idx..b_end];
                            let b_len = batch.len();
                            let mut se = [-1i32; 16];
                            let mut uva_slots = [-1i16; 16];
                            let mut all_backed = true;
                            for (j, entry) in batch.iter().enumerate() {
                                let e_cold = entry.expert_id;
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

                            if all_backed && per_bank > 0 && num_banks >= 2 {
                                let cursor =
                                    prefill.stage_bank_cursor.fetch_add(1, Ordering::Relaxed);
                                let bank = cursor % num_banks;
                                if prefill.stage_bank_used[bank].load(Ordering::Relaxed) {
                                    prefill.ev_stage_comp_done[bank].wait_on(&self.swap_stream)?;
                                }
                                // SAFETY: bank * per_bank * EXP_STRIDE stays inside stage_slab.
                                let bank_base = unsafe {
                                    stage_slab.as_ptr().add(bank * per_bank * EXP_STRIDE)
                                };
                                for (j, uva_slot) in uva_slots[..b_len].iter().enumerate() {
                                    // SAFETY: j < per_bank keeps dst_p inside bank_base.
                                    let dst_p =
                                        unsafe { bank_base.cast_mut().add(j * EXP_STRIDE) };
                                    // SAFETY: uva_slot is a valid index in uva_slab.
                                    let src_p = unsafe {
                                        uva_slab.as_ptr().add(dim_usize(*uva_slot) * EXP_STRIDE)
                                    };
                                    check_cuda(
                                        // SAFETY: live HBM/UVA ranges on swap_stream.
                                        unsafe {
                                            ffi::ds_cuda_memcpy_h2d(
                                                dst_p.cast(),
                                                src_p.cast(),
                                                EXP_STRIDE,
                                                swap_s,
                                            )
                                        },
                                        "prefill_group_cold_stage_h2d",
                                    )?;
                                }
                                prefill.ev_stage_dma_done[bank].record(&self.swap_stream)?;
                                prefill.ev_stage_dma_done[bank].wait_on(&self.stream)?;

                                // Execute ALL chunks that routed to any expert in this staged batch!
                                for (local_ci, &g) in moe_chunks.iter().enumerate() {
                                    if let Some((t_start, t_end)) =
                                        batch_chunk_tile_range(batch, local_ci)
                                    {
                                        let slot = &prefill.group_slots[g];
                                        let l_k = if is_dec {
                                            chunk_yoco[g].dec_k
                                        } else {
                                            chunk_lens[g]
                                        };
                                        check_cuda(
                                            // SAFETY: live HBM buffers on stream s.
                                            unsafe {
                                                ffi::ds_moe_prefill_mxfp4_cold_range_accum(
                                                    slot.moe_a_fp8.as_ptr(),
                                                    layer.expert_ptr_table.as_ptr(),
                                                    bank_base,
                                                    se.as_ptr(),
                                                    count_i32(b_len),
                                                    slot.moe_weights.as_ptr(),
                                                    prefill.moe_act_f16_ptr(),
                                                    slot.ffn_acc.as_ptr().cast_mut(),
                                                    slot.moe_group_ws.as_ptr(),
                                                    t_start,
                                                    t_end,
                                                    count_i32(l_k),
                                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                                    d,
                                                    count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                                                    ds41::SWIGLU_LIMIT,
                                                    s,
                                                )
                                            },
                                            "prefill_group_moe_cold_staged_accum",
                                        )?;
                                    }
                                }
                                prefill.ev_stage_comp_done[bank].record(&self.stream)?;
                                prefill.stage_bank_used[bank].store(true, Ordering::Relaxed);
                            } else {
                                for (local_ci, &g) in moe_chunks.iter().enumerate() {
                                    if let Some((t_start, t_end)) =
                                        batch_chunk_tile_range(batch, local_ci)
                                    {
                                        let slot = &prefill.group_slots[g];
                                        let l_k = if is_dec {
                                            chunk_yoco[g].dec_k
                                        } else {
                                            chunk_lens[g]
                                        };
                                        check_cuda(
                                            // SAFETY: live HBM/UVA buffers on stream s.
                                            unsafe {
                                                ffi::ds_moe_prefill_mxfp4_cold_range_accum(
                                                    slot.moe_a_fp8.as_ptr(),
                                                    layer.expert_ptr_table.as_ptr(),
                                                    std::ptr::null(),
                                                    std::ptr::null(),
                                                    0,
                                                    slot.moe_weights.as_ptr(),
                                                    prefill.moe_act_f16_ptr(),
                                                    slot.ffn_acc.as_ptr().cast_mut(),
                                                    slot.moe_group_ws.as_ptr(),
                                                    t_start,
                                                    t_end,
                                                    count_i32(l_k),
                                                    count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                                    d,
                                                    count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                                                    ds41::SWIGLU_LIMIT,
                                                    s,
                                                )
                                            },
                                            "prefill_group_moe_cold_direct_batch",
                                        )?;
                                    }
                                }
                            }
                            u_idx = b_end;
                        }
                    } else {
                        for (local_ci, &g) in moe_chunks.iter().enumerate() {
                            if let Some((t_start, t_end)) =
                                batch_chunk_tile_range(&union_cold, local_ci)
                            {
                                let slot = &prefill.group_slots[g];
                                let l_k = if is_dec {
                                    chunk_yoco[g].dec_k
                                } else {
                                    chunk_lens[g]
                                };
                                check_cuda(
                                    // SAFETY: live HBM/UVA buffers on stream s.
                                    unsafe {
                                        ffi::ds_moe_prefill_mxfp4_cold_range_accum(
                                            slot.moe_a_fp8.as_ptr(),
                                            layer.expert_ptr_table.as_ptr(),
                                            std::ptr::null(),
                                            std::ptr::null(),
                                            0,
                                            slot.moe_weights.as_ptr(),
                                            prefill.moe_act_f16_ptr(),
                                            slot.ffn_acc.as_ptr().cast_mut(),
                                            slot.moe_group_ws.as_ptr(),
                                            t_start,
                                            t_end,
                                            count_i32(l_k),
                                            count_i32(ds41::NUM_EXPERTS_PER_TOK),
                                            d,
                                            count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                                            ds41::SWIGLU_LIMIT,
                                            s,
                                        )
                                    },
                                    "prefill_group_moe_cold_direct",
                                )?;
                            }
                        }
                    }
                }

                // PHASE 3: Post-FFN Hyper-Connection update for every MoE-active chunk.
                for &g in &moe_chunks {
                    let slot = &prefill.group_slots[g];
                    let yoco = chunk_yoco[g];
                    let l_off = if is_dec { yoco.dec_off } else { 0 };
                    let l_k = if is_dec { yoco.dec_k } else { chunk_lens[g] };
                    let l_m = count_i32(l_k);
                    // SAFETY: l_off <= k <= max_m keeps all sliced pointers in bounds.
                    let h_slot_l = unsafe { slot.hc_buf.as_ptr().cast_mut().add(l_off * hc_u * d_u) };
                    // SAFETY: l_off <= k <= max_m keeps all sliced pointers in bounds.
                    let pm_slot_l = unsafe { slot.pre_mix.as_ptr().add(l_off * hc_u) };
                    if is_last {
                        if chunk_is_final[g] {
                            let last = l_k - 1;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "offset arithmetic and launcher are one stream-ordered step"
                                )]
                                // SAFETY: non-aliasing live HBM buffers on stream s.
                                unsafe {
                                    ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                                        std::ptr::null(),
                                        slot.ffn_acc.as_ptr().cast_mut().add(last * d_u),
                                        h_slot_l.add(last * hc_u * d_u),
                                        slot.post_mix.as_ptr().add(last * hc_u),
                                        slot.comb_mix.as_ptr().add(last * hc_u * hc_u),
                                        h_b_shared,
                                        pm_slot_l.add(last * hc_u),
                                        self.final_norm.as_ptr(),
                                        prefill.h_norm.as_ptr().cast_mut(),
                                        1,
                                        1, // ADD_F32
                                        0,
                                        0,
                                        ds41::RMS_NORM_EPS,
                                        s,
                                    )
                                },
                                "prefill_group_hc_post_ffn_final_norm_last",
                            )?;
                        }
                    } else {
                        check_cuda(
                            // SAFETY: hc_post_prefill_f32_5120_kernel loads all 4 residual streams
                            // into registers before writing out_hc (no __restrict__ aliasing), so
                            // in-place out_hc == h_slot_l is well-defined and eliminates the 320 MiB D2D copy.
                            unsafe {
                                ffi::ds_hc_post_add_f32_bf16(
                                    std::ptr::null(),
                                    slot.ffn_acc.as_ptr().cast_mut(),
                                    h_slot_l,
                                    slot.post_mix.as_ptr(),
                                    slot.comb_mix.as_ptr(),
                                    h_slot_l,
                                    l_m,
                                    d,
                                    hc,
                                    s,
                                )
                            },
                            "prefill_group_hc_post_ffn_add_f32",
                        )?;
                    }
                }
            }
            Ok(())
        })?;

        // 3. Final-token-only LM head (skipped on intermediate groups!).
        if final_chunk_is_terminal
            && let Some(ref head) = self.head_weight
        {
            check_cuda(
                // SAFETY: live HBM buffers on stream s.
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
                "prefill_group_lm_head_last_tok",
            )?;
            check_cuda(
                // SAFETY: live HBM/UVA buffers on stream s.
                unsafe {
                    ffi::ds_argmax_f32(
                        self.scratch.logits.as_ptr(),
                        self.scratch.out_ids.as_ptr().cast_mut(),
                        1,
                        count_i32(ds41::VOCAB_SIZE),
                        s,
                    )
                },
                "prefill_group_argmax_last_tok",
            )?;
        }

        // 4. Tail-only DSpark KV seeding (at most one chunk in the group).
        if let (Some(dg), Some(dsp)) = (dspark_chunk_idx, self.dspark.as_ref()) {
            let dspark_tail_m = chunk_dspark_tail_m[dg];
            let dspark_tail_off = chunk_dspark_tail_off[dg];
            let d_start_pos = chunk_start_pos[dg];
            let d_in_bank = &prefill.group_slots[dg].input_bank;
            let mut so = 0usize;
            while so < dspark_tail_m {
                let sub_m = (dspark_tail_m - so).min(strip_m);
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "offset arithmetic and launcher are one stream-ordered step"
                    )]
                    // SAFETY: live HBM buffers on stream s.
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
                    "prefill_group_dspark_main_proj",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "offset arithmetic and launcher are one stream-ordered step"
                    )]
                    // SAFETY: live HBM buffers on stream s.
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
                    "prefill_group_dspark_main_norm",
                )?;
                so += sub_m;
            }
            for (m_lid, dlayer) in dsp.layers.iter().enumerate() {
                let mtp_slot_off = (m_lid * max_b + seq_slot_u) * win_ring_bytes;
                // SAFETY: fixed offset stays inside dsp.window_kv.
                let mtp_slot_ptr =
                    unsafe { dsp.window_kv.as_ptr().cast_mut().add(mtp_slot_off) };
                check_cuda(
                    // SAFETY: live HBM window ring buffers on stream s.
                    unsafe {
                        ffi::ds_prefill_window_kv_prepare_mxfp8(
                            mtp_slot_ptr,
                            prefill.prefill_win_kv.as_ptr().cast_mut(),
                            count_i32(d_start_pos + dspark_tail_off),
                            count_i32(ds41::SLIDING_WINDOW),
                            count_i32(WINDOW_RING_CAP),
                            count_i32(PREFILL_WIN_RING),
                            s,
                        )
                    },
                    "prefill_group_dspark_win_prepare",
                )?;
                let mut so = 0usize;
                while so < dspark_tail_m {
                    let sub_m = (dspark_tail_m - so).min(strip_m);
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "offset arithmetic and launcher are one stream-ordered step"
                        )]
                        // SAFETY: live HBM buffers on stream s.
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
                        "prefill_group_dspark_seed_wkv",
                    )?;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "offset arithmetic and launcher are one stream-ordered step"
                        )]
                        // SAFETY: live HBM/UVA buffers on stream s.
                        unsafe {
                            ffi::ds_kv_norm_rope_scatter_strided_mxfp8(
                                prefill.comp_latent.as_ptr(),
                                count_i32(ds41::HEAD_DIM),
                                dlayer.kv_norm.as_ptr(),
                                self.rope_cos_sin_sw.as_ptr(),
                                d_in_bank.d_pos_ids.as_ptr().add(dspark_tail_off + so),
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
                        "prefill_group_dspark_kv_scatter",
                    )?;
                    so += sub_m;
                }
                check_cuda(
                    // SAFETY: live HBM window ring buffers on stream s.
                    unsafe {
                        ffi::ds_prefill_window_kv_commit_mxfp8(
                            prefill.prefill_win_kv.as_ptr(),
                            mtp_slot_ptr,
                            count_i32(d_start_pos + dspark_tail_off),
                            count_i32(dspark_tail_m),
                            count_i32(PREFILL_WIN_RING),
                            count_i32(WINDOW_RING_CAP),
                            s,
                        )
                    },
                    "prefill_group_dspark_win_commit",
                )?;
                if !win_bounce_mtp_ptr.is_null() {
                    for (bounce_slot, &b_idx) in all_block_ids.iter().enumerate() {
                        if let Some(ms) = all_block_mtp_slots[bounce_slot] {
                            let ring_blk_off =
                                ((b_idx * PREFIX_WIN_BLOCK) % PREFILL_WIN_RING) * WIN_KV_BYTES;
                            let dst_off = ms * mtp_blk_bytes + m_lid * blk_bytes;
                            check_cuda(
                                #[expect(
                                    clippy::multiple_unsafe_ops_per_block,
                                    reason = "offset arithmetic and D2H copy are one stream-ordered step"
                                )]
                                // SAFETY: pinned bounce bank and prefill_win_kv are live for this call.
                                unsafe {
                                    ffi::ds_cuda_memcpy_d2h(
                                        win_bounce_mtp_ptr.add(dst_off).cast(),
                                        prefill.prefill_win_kv.as_ptr().add(ring_blk_off).cast(),
                                        blk_bytes,
                                        s,
                                    )
                                },
                                "prefill_group_blk_save_mtp_win_kv",
                            )?;
                        }
                    }
                }
            }
        }

        // Record completion events on main_stream.
        for slot in prefill.group_slots.iter().take(g_count) {
            slot.input_bank.done_ev.record(&self.stream)?;
        }
        let group_end = start_pos + total_k;
        if let Some(p) = self.slot_enc_min_win_pos.get_mut(seq_slot_u)
            && *p > 0
            && group_end >= *p + ds41::SLIDING_WINDOW
        {
            *p = 0;
        }
        if chunk_enc_only.iter().any(|&eo| !eo)
            && let Some(p) = self.slot_dec_min_win_pos.get_mut(seq_slot_u)
            && *p > 0
            && group_end >= *p + ds41::SLIDING_WINDOW
        {
            *p = 0;
        }
        if let (Some(bi), Some(pool)) = (wb_bank_idx, self.win_bounce.as_mut()) {
            let bank = &mut pool.banks[bi];
            bank.ready_ev.record(&self.stream)?;
            bank.dma_in_flight = true;
            for (bounce_slot, &block_idx) in all_block_ids.iter().enumerate() {
                bank.pending.push(PendingWinBlock {
                    seq_slot: seq_slot_u,
                    block_idx,
                    bounce_slot,
                    mtp_bounce_slot: all_block_mtp_slots[bounce_slot],
                });
            }
        }
        if let Some(ref mut ps) = self.prefill_scratch {
            for slot in ps.group_slots.iter_mut().take(g_count) {
                slot.input_bank.in_flight = true;
            }
            if let Some((nb_idx, _, _, nt, n_hash)) = next_prefetch_plan
                && next_prefetched_ok.load(std::sync::atomic::Ordering::Acquire)
            {
                ps.input_banks[nb_idx].in_flight = false;
                ps.prefetched_engram = Some(PrefetchedEngram {
                    bank_idx: nb_idx,
                    seq_slot,
                    start_pos: group_end,
                    len: nt.len(),
                    init_hist: cur_h,
                    tokens_hash: n_hash,
                });
            }
        }

        let mut pred_tok = None;
        if final_chunk_is_terminal {
            flight.set_layer(None);
            flight.set_subop(FlightSubop::StreamSync);
            self.stream.sync()?;
            if let Some(ref mut ps) = self.prefill_scratch {
                for slot in ps.group_slots.iter_mut().take(g_count) {
                    slot.input_bank.in_flight = false;
                }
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
                    let vocab_i32 = count_i32(ds41::VOCAB_SIZE);
                    // SAFETY: live HBM/UVA logits and mask buffers on stream s.
                    let rc =
                        unsafe { ffi::ds_apply_logit_mask_f32(logits_ptr, mask_ptr, 1, vocab_i32, s) };
                    check_cuda(rc, "prefill_group_apply_logit_mask_f32")?;
                    if temperature <= 1e-4 {
                        let out_ptr = self.scratch.out_ids.as_mut_ptr();
                        // SAFETY: live HBM/UVA logits and out_ids buffers on stream s.
                        let rc_am =
                            unsafe { ffi::ds_argmax_f32(logits_ptr, out_ptr, 1, vocab_i32, s) };
                        check_cuda(rc_am, "prefill_group_argmax_masked")?;
                        self.stream.sync()?;
                    }
                }
                let tok = if temperature <= 1e-4 {
                    let t = self.scratch.out_ids.as_slice()[0];
                    self.validate_output_tokens("forward_real_prefill_group", &[t])?;
                    t
                } else {
                    let mut sampled = [0u32; 1];
                    self.sample_logits_on_gpu(
                        1,
                        &[temperature],
                        &[top_p],
                        std::slice::from_mut(rng_state),
                        &mut sampled,
                    )?;
                    self.validate_output_tokens("forward_real_prefill_group_sample", &sampled)?;
                    sampled[0]
                };
                pred_tok = Some(tok);
            } else {
                pred_tok = Some(0);
            }
        } else {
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
    /// Exact `B = 1` `DSpark-5` decode step with non-greedy probabilistic draft and FP64-guarded
    /// rejection sampling, or zero-GPU-cost CPU Prompt-Lookup / Suffix Drafting (PLD) on greedy
    /// streams when `DsparkController` predicts higher `E[tokens] / step_us`.
    ///
    /// # Errors
    ///
    /// Fails when `DSpark` is not loaded (for a `DSpark` choice) or the row exceeds the runner's
    /// token bounds, and propagates the devic error of the decode launchers.
    #[expect(
        clippy::too_many_lines,
        reason = "one linear adaptive B=1 step (plain fallback, CPU PLD, GPU DSpark draft/verify, and controller feedback on one stream)"
    )]
    pub fn forward_real_dspark_decode_b1(
        &mut self,
        item: &mut DsparkBatchItem,
        dspark_sync: crate::dspark_control::DsparkAvailability,
    ) -> DsparkDecodeReturn {
        let seq_slot = item.seq_slot;
        let pos = item.pos;
        let tok_cur = item.tok_cur;
        let init_hist = item.init_hist;
        let max_emit = item.max_emit;
        let ignore_eos = item.ignore_eos;
        let temperature = item.temperature;
        let top_p = item.top_p;
        ensure!(pos > 0 && pos + 6 < self.scratch.max_seq_len);
        self.flush_async_prefill()?;
        self.last_decode_drafter = super::LastDecodeDrafter::PlainOrDspark;
        let stochastic = temperature > 1e-4;
        let sampling_mode = if stochastic {
            crate::dspark_control::DsparkSamplingMode::Stochastic
        } else {
            crate::dspark_control::DsparkSamplingMode::Greedy
        };
        let max_extra = max_emit.saturating_sub(1).min(5);
        let dspark_avail = if self.has_dspark()
            && dspark_sync == crate::dspark_control::DsparkAvailability::Ready
        {
            crate::dspark_control::DsparkAvailability::Ready
        } else {
            crate::dspark_control::DsparkAvailability::Unavailable
        };
        let pld_hint = if stochastic {
            None
        } else {
            item.pld_match.map(crate::suffix_draft::SuffixMatch::hint)
        };
        let choice = self.dspark_controller.choose_b1_strategy(
            sampling_mode,
            max_extra,
            pld_hint,
            dspark_avail,
        );
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());

        // Adaptive plain-decode fallback (`Plain`) when a low-acceptance stretch makes
        // `B = 1` faster per committed token than drafting + verifying; Layer 39 still seeds
        // DSpark KV on `aux_stream` (`batch_size_overlaps_dspark_seed(1)`) so sync is kept!
        let (chosen_k, pld_match_chosen) = match choice {
            crate::dspark_control::B1DraftChoice::Plain => {
                let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeBatched, 1);
                let t_plain = Instant::now();
                let cid = self
                    .engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |h| h.compress_id(tok_cur));
                let after_hist = [init_hist[1], init_hist[2], cid];
                let preds = self.forward_real_step(
                    &[tok_cur],
                    &[count_i32(pos)],
                    &[seq_slot],
                    &[init_hist],
                    &[temperature],
                    &[top_p],
                    &mut item.rng_state,
                )?;
                let plain_us = total_u64(t_plain.elapsed().as_micros());
                drop(flight);
                self.dspark_controller.observe_plain_step(plain_us);
                return Ok((vec![preds[0]], after_hist, 0, [0, plain_us, 0]));
            }
            crate::dspark_control::B1DraftChoice::Pld { k } => {
                let m = item
                    .pld_match
                    .context("PLD strategy selected without suffix match")?;
                self.last_decode_drafter = super::LastDecodeDrafter::CpuPld;
                (k, Some(m))
            }
            crate::dspark_control::B1DraftChoice::Dspark { k } => (k, None),
        };

        let vlen = chosen_k + 1;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, vlen);
        let (draft, raw_confs, draft_us) = if let Some(m) = pld_match_chosen {
            // Zero-GPU-cost CPU suffix draft (`draft_us = 0`)!
            flight.set_subop(FlightSubop::DsparkVerify);
            (m.draft, [0.0f32; 5], 0u64)
        } else {
            flight.set_subop(FlightSubop::DsparkDraft);
            let t0 = Instant::now();
            let d = if stochastic {
                self.dspark_draft_5_prob(
                    seq_slot,
                    count_i32(pos - 1),
                    tok_cur,
                    temperature,
                    top_p,
                    &mut item.rng_state,
                )?
            } else {
                self.dspark_draft_5(seq_slot, count_i32(pos - 1), tok_cur)?
            };
            let rc = self.dspark_last_confidences();
            flight.set_subop(FlightSubop::DsparkVerify);
            (d, rc, total_u64(t0.elapsed().as_micros()))
        };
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
        let mut hists = [[0i64; 3]; 6];
        let mut after_hists = [[0i64; 3]; 6];
        let mut cur_h = init_hist;
        for i in 0..vlen {
            hists[i] = cur_h;
            let cid = self
                .engram_hasher
                .as_deref()
                .map_or(pad_cid, |h| h.compress_id(verify_tids[i]));
            cur_h = [cur_h[1], cur_h[2], cid];
            after_hists[i] = cur_h;
        }
        let mut emitted = Vec::with_capacity(vlen);
        let mut n_accepted = 0usize;
        if stochastic && self.head_weight.is_some() {
            let (raw_count, raw_tokens) = self.forward_real_verify_prob_b6(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                temperature,
                top_p,
                &mut item.rng_state,
            )?;
            for (k, &tok) in raw_tokens[..raw_count].iter().enumerate() {
                emitted.push(tok);
                let is_eos = !ignore_eos && tok == ds41::EOS_TOKEN_ID;
                if is_eos || emitted.len() >= max_emit {
                    break;
                }
                if k + 1 < raw_count {
                    n_accepted += 1;
                }
            }
        } else {
            // Run graphed B = chosen_k + 1 verify (`B in {2, 3, 4, 6}` — all hit warm CUDA
            // graphs and overlap DSpark KV seeding on aux_stream behind Layer 39 lm_head).
            let zeros_t = [0.0f32; 6];
            let ones_p = [1.0f32; 6];
            let target_preds = self.forward_real_step(
                &verify_tids[..vlen],
                &verify_pos[..vlen],
                &verify_slots[..vlen],
                &hists[..vlen],
                &zeros_t[..vlen],
                &ones_p[..vlen],
                &mut item.rng_state,
            )?;
            let eos_policy = if ignore_eos {
                crate::scheduler::EosPolicy::IgnoreEos
            } else {
                crate::scheduler::EosPolicy::StopOnEos
            };
            let (greedy_emitted, greedy_acc) = crate::scheduler::verify_greedy_draft_tokens(
                &target_preds,
                &draft[..chosen_k],
                max_emit,
                eos_policy,
            );
            emitted = greedy_emitted;
            n_accepted = greedy_acc;
        }
        let verify_us = total_u64(t1.elapsed().as_micros());
        if let Some(m) = pld_match_chosen {
            self.dspark_controller
                .observe_pld_step(m.ngram_len, chosen_k, n_accepted, verify_us);
        } else {
            self.dspark_controller.observe_dspark_step(
                chosen_k,
                n_accepted,
                raw_confs,
                draft_us.saturating_add(verify_us),
            );
        }
        let consumed = emitted.len();
        // DSpark KV for all accepted positions already seeded on aux_stream behind Layer 39 lm_head!
        Ok((emitted, after_hists[consumed - 1], n_accepted, [draft_us, verify_us, 0]))
    }

    /// Batched multi-stream speculative decode for `B in 2..=8` competing zero-GPU-cost CPU PLD
    /// (greedy batches) against confidence-scheduled dynamic varlen `DSpark`-5:
    ///   - When all streams are greedy and CPU suffix matches beat batched `DSpark` on
    ///     `E[tokens] / step_us`, skips GPU drafting completely (`draft_us = 0`) and verifies all
    ///     `<= 16` tokens in one `forward_real_step` (overlapping `DSpark` KV seeding on `aux_stream`).
    ///   - Otherwise drafts up to 5 tokens + 5 exact acceptance probabilities per stream via
    ///     `dspark_draft_batch` and distributes total verify budget (`B=2 -> 12`, `B=3 -> 15`,
    ///     `B=4..=8 -> 16`) by calibrated confidence.
    ///   - Preserves exact greedy (`T <= 1e-4`) and exact probabilistic rejection (`T > 1e-4`) per stream!
    ///
    /// # Errors
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub fn forward_real_dspark_decode_batch(
        &mut self,
        items: &mut [DsparkBatchItem],
        dspark_sync: crate::dspark_control::DsparkAvailability,
    ) -> DsparkBatchDecodeReturn {
        let nb = items.len();
        ensure!((2..=8).contains(&nb), "dspark batch size {nb} must be in 2..=8");
        let total_budget: usize = match nb {
            2 => 12,
            3 => 15,
            _ => 16,
        };
        ensure!(total_budget <= self.scratch.max_batch);
        self.flush_async_prefill()?;
        self.last_decode_drafter = super::LastDecodeDrafter::PlainOrDspark;
        let flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::DecodeDspark, total_budget);

        let mut max_extra: Vec<usize> = Vec::with_capacity(nb);
        let vocab = ds41::VOCAB_SIZE;
        let k_prob_draft = ds41::DSPARK_BLOCK_SIZE; // 5 (fixed stride in 8x5 draft_logits_batch)
        for it in items.iter() {
            let room = self.scratch.max_seq_len.saturating_sub(it.pos + 1);
            ensure!(it.pos > 0 && room >= 1);
            let cap = room.min(it.max_emit.saturating_sub(1)).min(5);
            max_extra.push(cap);
        }

        let all_greedy = items.iter().all(|it| it.temperature <= 1e-4);
        let batch_mode = if all_greedy {
            crate::dspark_control::DsparkSamplingMode::Greedy
        } else {
            crate::dspark_control::DsparkSamplingMode::Stochastic
        };
        let dspark_avail = if self.has_dspark()
            && dspark_sync == crate::dspark_control::DsparkAvailability::Ready
        {
            crate::dspark_control::DsparkAvailability::Ready
        } else {
            crate::dspark_control::DsparkAvailability::Unavailable
        };
        let pld_hints: Vec<Option<crate::dspark_control::PldMatchHint>> = if all_greedy {
            items
                .iter()
                .map(|it| it.pld_match.map(crate::suffix_draft::SuffixMatch::hint))
                .collect()
        } else {
            vec![None; nb]
        };
        let batch_choice = self.dspark_controller.choose_batch_strategy(
            batch_mode,
            dspark_avail,
            &max_extra,
            &pld_hints,
            total_budget,
        );

        let (all_drafts, raw_confs, verify_lens, draft_us, used_pld) = match batch_choice {
            crate::dspark_control::BatchDraftChoice::Pld { verify_lens } => {
                self.last_decode_drafter = super::LastDecodeDrafter::CpuPld;
                let drafts: Vec<[u32; 5]> = items
                    .iter()
                    .map(|it| it.pld_match.map_or([0u32; 5], |m| m.draft))
                    .collect();
                (drafts, vec![[0.0f32; 5]; nb], verify_lens, 0u64, true)
            }
            crate::dspark_control::BatchDraftChoice::Plain => {
                // Plain greedy/AR verify (`vlen = 1` per stream, `draft_us = 0`).
                (vec![[0u32; 5]; nb], vec![[0.0f32; 5]; nb], vec![1usize; nb], 0u64, false)
            }
            crate::dspark_control::BatchDraftChoice::Dspark => {
                flight.set_subop(FlightSubop::DsparkDraft);
                let t0 = Instant::now();
                let (d, rc) = self.dspark_draft_batch(items, &max_extra)?;
                let cal_confs: Vec<[f32; 5]> = rc
                    .iter()
                    .map(|&c| self.dspark_controller.calibrate_confidences(c))
                    .collect();
                let d_us = total_u64(t0.elapsed().as_micros());
                let vl = schedule_dspark_varlen_by_confidence(total_budget, &cal_confs, &max_extra);
                (d, rc, vl, d_us, false)
            }
        };
        let total_toks: usize = verify_lens.iter().sum();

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
        let mut row_temps = Vec::with_capacity(total_toks);
        let mut row_top_ps = Vec::with_capacity(total_toks);
        let mut row_offsets = Vec::with_capacity(nb);
        let mut after_hists: Vec<Vec<[i64; 3]>> = Vec::with_capacity(nb);
        for (s_idx, it) in items.iter().enumerate() {
            let vlen = verify_lens[s_idx];
            row_offsets.push(verify_tids.len());
            let mut cur_h = it.init_hist;
            let mut seq_after = Vec::with_capacity(vlen);
            for j in 0..vlen {
                let tid = if j == 0 {
                    it.tok_cur
                } else {
                    all_drafts[s_idx][j - 1]
                };
                verify_tids.push(tid);
                verify_pos.push(count_i32(it.pos + j));
                verify_slots.push(it.seq_slot);
                hists.push(cur_h);
                if vlen == 1 && it.temperature > 1e-4 {
                    row_temps.push(it.temperature);
                    row_top_ps.push(it.top_p);
                } else {
                    row_temps.push(0.0);
                    row_top_ps.push(1.0);
                }
                let cid = self
                    .engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |h| h.compress_id(tid));
                cur_h = [cur_h[1], cur_h[2], cid];
                seq_after.push(cur_h);
            }
            after_hists.push(seq_after);
        }
        let any_stochastic_reject = items
            .iter()
            .enumerate()
            .any(|(s_idx, it)| it.temperature > 1e-4 && verify_lens[s_idx] > 1);
        let mut step_rng = items.first().map_or(0u64, |it| it.rng_state);
        let target_preds = if any_stochastic_reject {
            self.forward_real_step_full_logits(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                &row_temps,
                &row_top_ps,
                &mut step_rng,
            )?
        } else {
            self.forward_real_step(
                &verify_tids,
                &verify_pos,
                &verify_slots,
                &hists,
                &row_temps,
                &row_top_ps,
                &mut step_rng,
            )?
        };
        let any_vlen1_stochastic = verify_lens
            .iter()
            .enumerate()
            .any(|(i, &vl)| vl == 1 && items[i].temperature > 1e-4);
        if any_vlen1_stochastic
            && let Some(first) = items.first_mut()
        {
            first.rng_state = step_rng;
        }

        // Batch all stochastic rejection-sampling launches (for sequences with k_s >= 1) in ONE sync.
        if any_stochastic_reject {
            let dsp = self.dspark.as_mut().context("dspark not loaded")?;
            let p = dsp.d_reject_params.as_mut_slice();
            for (s_idx, it) in items.iter_mut().enumerate() {
                if it.temperature > 1e-4 && verify_lens[s_idx] > 1 {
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
                let k_s = verify_lens[s_idx] - 1;
                if it.temperature > 1e-4 && k_s >= 1 {
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_dspark_reject_sample_k_reuse_f32(
                                self.scratch.logits.as_ptr().add(row_offsets[s_idx] * vocab),
                                dsp.draft_logits_batch.as_ptr().add(s_idx * k_prob_draft * vocab),
                                dsp.d_batch_draft_ids.as_ptr().add(s_idx * k_prob_draft),
                                dsp.d_reject_params.as_ptr().add(s_idx * 8),
                                dsp.d_reject_tokens.as_mut_ptr().add(s_idx * 6),
                                dsp.d_reject_count.as_mut_ptr().add(s_idx),
                                count_i32(k_s),
                                count_i32(12 + s_idx * k_prob_draft),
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
        let mut pld_outcomes: Vec<(usize, usize, usize)> = if used_pld {
            Vec::with_capacity(nb)
        } else {
            Vec::new()
        };
        for (s_idx, it) in items.iter_mut().enumerate() {
            let vlen = verify_lens[s_idx];
            let k_s = vlen - 1;
            let row_off = row_offsets[s_idx];
            let mut emitted = Vec::with_capacity(vlen);
            let mut n_accepted = 0usize;
            if it.temperature > 1e-4 && k_s >= 1 {
                let (raw_count, raw_tokens) = {
                    let dsp = self.dspark.as_ref().context("dspark not loaded")?;
                    let cnt = id_usize(dsp.d_reject_count.as_slice()[s_idx]).clamp(1, vlen);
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
                let pred_slice = &target_preds[row_off..row_off + vlen];
                let eos_policy = if it.ignore_eos {
                    crate::scheduler::EosPolicy::IgnoreEos
                } else {
                    crate::scheduler::EosPolicy::StopOnEos
                };
                let (greedy_emitted, greedy_acc) = crate::scheduler::verify_greedy_draft_tokens(
                    pred_slice,
                    &all_drafts[s_idx][..k_s],
                    it.max_emit,
                    eos_policy,
                );
                emitted = greedy_emitted;
                n_accepted = greedy_acc;
            }
            if k_s >= 1 {
                if used_pld {
                    let ng = it.pld_match.map_or(3, |m| m.ngram_len);
                    pld_outcomes.push((ng, k_s, n_accepted));
                } else {
                    self.dspark_controller
                        .observe_batch_stream(k_s, n_accepted, raw_confs[s_idx]);
                }
            }
            let consumed = emitted.len();
            results.push((emitted, after_hists[s_idx][consumed - 1], n_accepted, [draft_us, 0, 0]));
        }
        let verify_us = total_u64(t1.elapsed().as_micros());
        if used_pld {
            self.dspark_controller
                .observe_pld_batch_step(nb, &pld_outcomes, verify_us);
        } else if draft_us > 0 {
            self.dspark_controller
                .observe_dspark_batch_cost(nb, draft_us.saturating_add(verify_us));
        }
        for r in &mut results {
            r.3[1] = verify_us;
        }
        Ok(results)
    }

}
