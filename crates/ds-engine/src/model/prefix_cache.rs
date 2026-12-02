use crate::alined::{alined_slice, alined_slice_mut};
use crate::nums::{count_i32};

use super::{Gb300ModelRunner, Result, PREFIX_WIN_BLOCK, MAX_PREFIX_WIN_BLOCKS_PER_SNAP, WINDOW_RING_CAP, ds41, check_cuda, ffi, PendingWinBlock, FlightGuard, FlightPhase, COMP_STATE_RING, u16_copy_alloc_thp, Context, Arc, WindowBlock, MAX_PREFIX_SNAPSHOTS, MAX_PREFIX_SNAPSHOT_BYTES, PrefixSnapshot, SlotRingCoverage, par_copy_u16, IdleWarmupTask, Instant, size_f64, size_f32};

impl Gb300ModelRunner {
    /// Reports whether this runner carries `DSpark-5` speculative-decoding weights.
    pub fn has_dspark(&self) -> bool {        self.dspark.is_some()
    }

    /// Save a complete, bit-exact KV + `DSpark` + Engram snapshot for `prefix_tokens` into Grace UVA LRU cache.
    #[inline]
    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache.len()
    }

    /// Total 128-token `WindowBlock`s already captured or queued in bounce DMA for `seq_slot`.
    #[inline]
    pub(super) fn slot_total_win_blocks(&self, seq_slot: usize) -> usize {
        let committed = self.slot_win_blocks.get(seq_slot).map_or(0, std::vec::Vec::len);
        let pending = self
            .win_bounce
            .as_ref()
            .map_or(0, |p| p.count_pending_for_slot(seq_slot));
        committed + pending
    }

    /// Drain all in-flight pinned bounce banks into plain Grace RAM `WindowBlock`s in strict order.
    pub(super) fn flush_pending_win_blocks(&mut self) -> Result<()> {
        if let Some(ref mut pool) = self.win_bounce {
            pool.drain_all(&mut self.slot_win_blocks)?;
        }
        Ok(())
    }

    /// Clear per-slot incremental 128-token sliding-window history at the start of a new sequence.
    #[inline]
    pub fn reset_slot_prefix_blocks(&mut self, seq_slot: usize) {
        if let Some(flag) = self.slot_encoder_only_skipped.get_mut(seq_slot) {
            *flag = false;
        }
        if let Some(cov) = self.slot_ring_cov.get_mut(seq_slot) {
            *cov = SlotRingCoverage::default();
        }
        if let Some(ref mut pool) = self.win_bounce {
            pool.discard_slot(seq_slot);
            if let Some(v) = self.slot_win_blocks.get_mut(seq_slot) {
                pool.recycle_blocks(v.drain(..));
            }
        } else if let Some(v) = self.slot_win_blocks.get_mut(seq_slot) {
            v.clear();
        }
    }

    /// Capture one contiguous 128-token half of the 256-slot sliding-window ring buffer in Grace RAM
    /// right when prefill crosses `end_pos = 128 * m`, using the pre-allocated 2-bank pinned bounce
    /// pool (ZERO per-block `cudaHostAlloc`, ZERO `self.stream.sync()` GPU pipeline drain!).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the 2-bank bounce pool was not
    /// allocated for this runner.
    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    pub fn capture_prefill_window_block(
        &mut self,
        seq_slot: usize,
        end_pos: usize,
        capture_mtp: bool,
    ) -> Result<()> {
        if self.is_probe_mode || end_pos == 0 || !end_pos.is_multiple_of(PREFIX_WIN_BLOCK) {
            return Ok(());
        }
        if seq_slot >= self.slot_win_blocks.len()
            || self
                .slot_encoder_only_skipped
                .get(seq_slot)
                .copied()
                .unwrap_or(false)
        {
            return Ok(());
        }
        let block_idx = end_pos / PREFIX_WIN_BLOCK - 1;
        if block_idx != self.slot_total_win_blocks(seq_slot)
            || block_idx >= MAX_PREFIX_WIN_BLOCKS_PER_SNAP
        {
            return Ok(());
        }
        let Some(ref mut pool) = self.win_bounce else {
            return Ok(());
        };
        let bank_idx = pool.next_bank;
        pool.drain_bank(bank_idx, &mut self.slot_win_blocks)?;
        pool.next_bank = bank_idx ^ 1;

        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let ring_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        // Block 0, 2, 4... live in ring slots [0..128); block 1, 3, 5... live in [128..256).
        let ring_half_off = (block_idx & 1) * blk_elems;
        let s = self.stream.raw();
        let win_dst = self
            .win_bounce
            .as_ref()
            .expect("win_bounce checked Some")
            .banks[bank_idx]
            .window_kv
            .as_ptr().cast_mut();
        for lid in 0..n_layers {
            let src_off = (lid * max_b + seq_slot) * ring_elems + ring_half_off;
            let dst_off = lid * blk_elems;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        win_dst.add(dst_off).cast(),
                        self.scratch.window_kv.as_ptr().add(src_off).cast(),
                        blk_elems * 2,
                        s,
                    )
                },
                "prefix_blk_save_win_kv",
            )?;
        }
        let has_mtp = capture_mtp && self.dspark.is_some();
        if has_mtp {
            let dsp = self.dspark.as_ref().expect("dspark checked Some");
            let mtp_dst = self
                .win_bounce
                .as_ref()
                .expect("win_bounce checked Some")
                .banks[bank_idx]
                .mtp_window_kv
                .as_ptr().cast_mut();
            for m_lid in 0..ds41::NUM_MTP_LAYERS {
                let src_off = (m_lid * max_b + seq_slot) * ring_elems + ring_half_off;
                let dst_off = m_lid * blk_elems;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            mtp_dst.add(dst_off).cast(),
                            dsp.window_kv.as_ptr().add(src_off).cast(),
                            blk_elems * 2,
                            s,
                        )
                    },
                    "prefix_blk_save_mtp_win_kv",
                )?;
            }
        }
        let bank = &mut self
            .win_bounce
            .as_mut()
            .expect("win_bounce checked Some")
            .banks[bank_idx];
        bank.ready_ev.record(&self.stream)?;
        bank.dma_in_flight = true;
        bank.pending.push(PendingWinBlock {
            seq_slot,
            block_idx,
            bounce_slot: 0,
            mtp_bounce_slot: if has_mtp { Some(0) } else { None },
        });
        Ok(())
    }

    #[expect(
        clippy::fn_params_excessive_bools,
        reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Saves a complete, bit-exact KV + `DSpark` + Engram snapshot for `prefix_tokens` into the
    /// Grace-`Uva` LRU prefix cache, with 72-core parallel copies and zero `cudaHostAlloc`.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the bounce `D2H` copies and the stream syncronisation, and
    /// fials when the bounce buffer was not allocated for this runner.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the bounce buffer was not allocated
    /// for this runner.
    pub fn save_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prefix_tokens: &[u32],
        engram_hist: [i64; 3],
        save_mtp: bool,
    ) -> Result<()> {
        let len = prefix_tokens.len();
        if len < 64 || self.is_probe_mode {
            return Ok(());
        }
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefixSave, len);
        if self.prefix_cache.iter().any(|s| s.prefix_tokens.as_slice() == prefix_tokens) {
            return Ok(());
        }
        // Ensure all asynchronously captured WindowBlocks and GPU ATS KV writes are visible to Grace CPU.
        self.flush_pending_win_blocks()?;
        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let s = self.stream.raw();

        // Reuse ONE pre-allocated pinned bounce buffer for HBM window_kv + mtp_window_kv + comp_state
        // (eliminates ~16 per-turn `cudaHostAlloc` calls that caused 600-1,000ms stalls!).
        let win_total = n_layers * win_elems;
        let mtp_total = ds41::NUM_MTP_LAYERS * win_elems;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_u16_elems = st_elems * 2;
        let bounce_ptr = self
            .prefix_bounce_u16
            .as_mut()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_mut_ptr();

        for lid in 0..n_layers {
            let src_off = (lid * max_b + seq_slot) * win_elems;
            let dst_off = lid * win_elems;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        bounce_ptr.add(dst_off).cast(),
                        self.scratch.window_kv.as_ptr().add(src_off).cast(),
                        win_elems * 2,
                        s,
                    )
                },
                "prefix_save_win_kv",
            )?;
        }
        let slot_cov = self
            .slot_ring_cov
            .get(seq_slot)
            .copied()
            .unwrap_or_default();
        let ring_cov = slot_cov.snapshot_at(len, save_mtp && self.dspark.is_some(), WINDOW_RING_CAP);
        let has_mtp = save_mtp && self.dspark.is_some() && ring_cov.dspark_valid_from < len;
        if has_mtp {
            let dsp = self.dspark.as_ref().expect("dspark loaded for the snapshot path");            for m_lid in 0..ds41::NUM_MTP_LAYERS {
                let src_off = (m_lid * max_b + seq_slot) * win_elems;
                let dst_off = win_total + m_lid * win_elems;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_d2h(
                            bounce_ptr.add(dst_off).cast(),
                            dsp.window_kv.as_ptr().add(src_off).cast(),
                            win_elems * 2,
                            s,
                        )
                    },
                    "prefix_save_mtp_win_kv",
                )?;
            }
        }
        let st_base_u16 = win_total + mtp_total;
        for src in 0..3 {
            let st_off = seq_slot * st_elems;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        bounce_ptr.add(st_base_u16 + (2 * src) * st_u16_elems).cast(),
                        self.scratch.comp_kv_state[src].as_ptr().add(st_off).cast(),
                        st_elems * 4,
                        s,
                    )
                },
                "prefix_save_comp_kv_st",
            )?;
            check_cuda(
                #[expect(
                    clippy::multiple_unsafe_ops_per_block,
                    reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                )]
                // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                unsafe {
                    ffi::ds_cuda_memcpy_d2h(
                        bounce_ptr.add(st_base_u16 + (2 * src + 1) * st_u16_elems).cast(),
                        self.scratch.comp_sc_state[src].as_ptr().add(st_off).cast(),
                        st_elems * 4,
                        s,
                    )
                },
                "prefix_save_comp_sc_st",
            )?;
        }
        // Single stream sync guarantees both bounce D2H copies and GPU ATS KV writes are visible to Grace CPU.
        self.stream.sync()?;

        let bounce_sl = self
            .prefix_bounce_u16
            .as_ref()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_slice();        let window_kv = u16_copy_alloc_thp(&bounce_sl[..win_total]);
        let mtp_window_kv = if has_mtp {
            Some(u16_copy_alloc_thp(&bounce_sl[win_total..win_total + mtp_total]))
        } else {
            None
        };
        let mut comp_kv_state = Vec::with_capacity(3);
        let mut comp_sc_state = Vec::with_capacity(3);
        for src in 0..3 {
            let kv_u16 = &bounce_sl[st_base_u16 + (2 * src) * st_u16_elems
                ..st_base_u16 + (2 * src + 1) * st_u16_elems];
            let sc_u16 = &bounce_sl[st_base_u16 + (2 * src + 1) * st_u16_elems
                ..st_base_u16 + (2 * src + 2) * st_u16_elems];
            let mut kvs = vec![0.0f32; st_elems];
            let mut scs = vec![0.0f32; st_elems];
            kvs.copy_from_slice(
                alined_slice(kv_u16).with_context(|| format!("comp_kv_state slot {src}"))?,
            );
            scs.copy_from_slice(
                alined_slice(sc_u16).with_context(|| format!("comp_sc_state slot {src}"))?,
            );
            comp_kv_state.push(kvs);
            comp_sc_state.push(scs);
        }

        // Direct 72-core Grace ATS copy of compress_kv & index_k into plain Grace Vec<u16>
        // (ZERO cudaHostAlloc, ZERO cudaMemcpy -> ~0.4 ms for 50k tokens!).
        let mut compress_kv = Vec::with_capacity(4);
        let mut index_k = Vec::with_capacity(4);
        let mut approx_bytes = win_total * 2 + 6 * st_elems * 4;
        if mtp_window_kv.is_some() {
            approx_bytes += mtp_total * 2;
        }
        for src in 0..4 {
            let ratio = if src < 3 { 2 } else { 1 };
            let comp_len = (len / ratio).min(self.scratch.compress_max_lens[src]);
            let c_elems = comp_len * ds41::HEAD_DIM;
            let i_elems = comp_len * ds41::INDEX_HEAD_DIM;
            approx_bytes += (c_elems + i_elems) * 2;
            let (c_buf, i_buf) = if comp_len > 0 {
                let c_src_off = seq_slot * self.scratch.compress_max_lens[src] * ds41::HEAD_DIM;
                let i_src_off = seq_slot * self.scratch.compress_max_lens[src] * ds41::INDEX_HEAD_DIM;
                let c_src = &self.scratch.compress_kv[src].as_slice()[c_src_off..c_src_off + c_elems];
                let i_src = &self.scratch.index_k[src].as_slice()[i_src_off..i_src_off + i_elems];
                (u16_copy_alloc_thp(c_src), u16_copy_alloc_thp(i_src))
            } else {
                (Vec::new(), Vec::new())
            };
            compress_kv.push(c_buf);
            index_k.push(i_buf);
        }

        let want_blocks = len / PREFIX_WIN_BLOCK;
        let window_blocks: Vec<Arc<WindowBlock>> = self
            .slot_win_blocks
            .get(seq_slot)
            .map_or_default(|v| {
                if v.len() >= want_blocks {
                    v[..want_blocks].to_vec()
                } else {
                    v.clone()
                }
            });
        for blk in &window_blocks {
            approx_bytes = approx_bytes.saturating_add(blk.approx_bytes);
        }

        self.prefix_cache_clock += 1;
        while !self.prefix_cache.is_empty()
            && (self.prefix_cache.len() >= MAX_PREFIX_SNAPSHOTS
                || self
                    .prefix_cache
                    .iter()
                    .map(|sn| sn.approx_bytes)
                    .sum::<usize>()
                    .saturating_add(approx_bytes)
                    > MAX_PREFIX_SNAPSHOT_BYTES)
        {
            if let Some((lru_idx, _)) = self
                .prefix_cache
                .iter()
                .enumerate()
                .min_by_key(|(_, snap)| snap.last_used)
            {
                let evicted = self.prefix_cache.swap_remove(lru_idx);
                if let Some(ref mut pool) = self.win_bounce {
                    pool.recycle_blocks(evicted.window_blocks);
                }
            }
        }
        if approx_bytes <= MAX_PREFIX_SNAPSHOT_BYTES {
            self.prefix_cache.push(PrefixSnapshot {
                prefix_tokens: prefix_tokens.to_vec(),
                engram_hist,
                window_kv,
                mtp_window_kv,
                ring_cov,
                window_blocks,
                compress_kv,
                index_k,
                comp_kv_state,
                comp_sc_state,
                approx_bytes,
                last_used: self.prefix_cache_clock,
            });
        }
        Ok(())
    }

    /// Restore the longest exact or even-aligned partial strict-prefix snapshot
    /// (`cand_len < prompt_tokens.len()`) into `seq_slot`.
    ///
    /// - Exact full-snapshot matches (`cand_len == snap.len`) restore the exact saved ring + compressor state.
    /// - Arbitrary partial-prefix matches (`64 <= cand_len < snap.len`, `cand_len % 2 == 0`) reconstruct
    ///   the exact 128-token sliding window `[cand_len - 128 .. cand_len)` from `snap.window_kv` (when
    ///   within the trailing 256-token ring) or `snap.window_blocks` (128-token `Arc` blocks), copy
    ///   `compress_kv[0..cand_len/ratio]` and `index_k[0..cand_len/ratio]`, and recompute `engram_hist`
    ///   from `prefix_tokens[cand_len-3..cand_len]`. At even `cand_len`, ratio-2 `comp_{kv,sc}_state`
    ///   has zero live state (the next token at even `pos = cand_len` writes fresh before any odd read).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Restors the longest matching prefix snapshot into `seq_slot`: the tail ring or the 128-token
    /// `Arc` block chain, the compressed `KV`/`index_k` sources, and the `DSpark` window state.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the bounce `H2D` copies and of the `DSpark` restore launchers.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the bounce buffer was not allocated for
    /// this runner.
    pub fn restore_prefix_snapshot(        &mut self,
        seq_slot: usize,
        prompt_tokens: &[u32],
    ) -> Result<Option<(usize, [i64; 3], bool)>> {
        self.reset_slot_prefix_blocks(seq_slot);
        if self.is_probe_mode || self.prefix_cache.is_empty() || prompt_tokens.len() <= 1 {
            return Ok(None);
        }
        self.flush_async_prefill()?;
        let _flight = FlightGuard::enter(
            self.metrics.as_ref(),
            FlightPhase::PrefixRestore,
            prompt_tokens.len(),
        );
        let max_strict = prompt_tokens.len() - 1;
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        let mut best_exact = false;

        for (i, snap) in self.prefix_cache.iter().enumerate() {
            let slen = snap.prefix_tokens.len();
            let lcp = snap
                .prefix_tokens
                .iter()
                .zip(prompt_tokens.iter())
                .take(max_strict)
                .take_while(|(a, b)| a == b)
                .count();
            if lcp < 64 {
                continue;
            }
            let (cand_len, is_exact) = if lcp == slen {
                if !snap.ring_cov.tail_ring_covers_window(
                    slen,
                    slen,
                    PREFIX_WIN_BLOCK,
                    WINDOW_RING_CAP,
                ) {
                    continue;
                }
                (slen, true)
            } else {
                // Arbitrary partial prefix must stop on an EVEN position so ratio-2 compressor
                // pairs `[0 .. cand_len)` are complete and `comp_{kv,sc}_state` has zero live state.
                let mut even_lcp = lcp & !1;
                if even_lcp < 64 {
                    continue;
                }
                let in_tail_ring = snap.ring_cov.tail_ring_covers_window(
                    even_lcp,
                    slen,
                    PREFIX_WIN_BLOCK,
                    WINDOW_RING_CAP,
                );
                let blk_cov = snap.window_blocks.len() * PREFIX_WIN_BLOCK;
                if !in_tail_ring && even_lcp > blk_cov {
                    even_lcp = blk_cov;
                }
                if even_lcp < 64 {
                    continue;
                }
                (even_lcp, false)
            };
            if cand_len > best_len || (cand_len == best_len && is_exact && !best_exact) {
                best_len = cand_len;
                best_idx = Some(i);
                best_exact = is_exact;
            }
        }
        let Some(idx) = best_idx else {
            return Ok(None);
        };

        self.prefix_cache_clock += 1;
        let clock = self.prefix_cache_clock;
        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_elems = WINDOW_RING_CAP * ds41::HEAD_DIM;
        let blk_elems = PREFIX_WIN_BLOCK * ds41::HEAD_DIM;
        let s = self.stream.raw();
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let engram_hasher = self.engram_hasher.clone();

        let snap = &mut self.prefix_cache[idx];
        snap.last_used = clock;
        let slen = snap.prefix_tokens.len();
        let snap_ring_cov = snap.ring_cov;

        let hist = if best_exact {
            snap.engram_hist
        } else {
            let mut h = [pad_cid; 3];
            let h_start = best_len.saturating_sub(3);
            for &tid in &snap.prefix_tokens[h_start..best_len] {
                let cid = engram_hasher
                    .as_deref()
                    .map_or(pad_cid, |eh| eh.compress_id(tid));
                h = [h[1], h[2], cid];
            }
            h
        };

        let use_tail_ring = best_exact
            || snap_ring_cov.tail_ring_covers_window(
                best_len,
                slen,
                PREFIX_WIN_BLOCK,
                WINDOW_RING_CAP,
            );
        let mut dspark_restored = self.dspark.is_some();
        let win_total = n_layers * win_elems;
        let mtp_total = ds41::NUM_MTP_LAYERS * win_elems;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_u16_elems = st_elems * 2;
        let st_base_u16 = win_total + mtp_total;

        // Stage window_kv + mtp_window_kv + comp_state into pre-allocated pinned bounce buffer so
        // H2D runs at full C2C DMA speed (~0.05 ms) with ZERO cudaHostAlloc or pageable pinning!
        let bounce_sl = self
            .prefix_bounce_u16
            .as_mut()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_mut_slice();
        if use_tail_ring {
            par_copy_u16(&mut bounce_sl[..win_total], &snap.window_kv);
            let dspark_tail_ok = snap_ring_cov.dspark_tail_ring_covers_window(
                best_len,
                slen,
                PREFIX_WIN_BLOCK,
                WINDOW_RING_CAP,
            );
            if dspark_tail_ok && let Some(ref mtp_buf) = snap.mtp_window_kv {
                bounce_sl[win_total..win_total + mtp_total].copy_from_slice(mtp_buf);
            } else {
                dspark_restored = false;
            }
        }
        if best_exact {
            for src in 0..3 {
                let kv_dst = alined_slice_mut(
                    &mut bounce_sl[st_base_u16 + (2 * src) * st_u16_elems
                        ..st_base_u16 + (2 * src + 1) * st_u16_elems],
                )
                .with_context(|| format!("bounce comp_kv_state slot {src}"))?;
                kv_dst.copy_from_slice(&snap.comp_kv_state[src]);
                let sc_dst = alined_slice_mut(
                    &mut bounce_sl[st_base_u16 + (2 * src + 1) * st_u16_elems
                        ..st_base_u16 + (2 * src + 2) * st_u16_elems],
                )
                .with_context(|| format!("bounce comp_sc_state slot {src}"))?;
                sc_dst.copy_from_slice(&snap.comp_sc_state[src]);
            }
        }
        let bounce_ptr = self
            .prefix_bounce_u16
            .as_ref()
            .expect("prefix_bounce_u16 allocated for full runner")
            .as_ptr();

        if use_tail_ring {
            for lid in 0..n_layers {
                let dst_off = (lid * max_b + seq_slot) * win_elems;
                let src_off = lid * win_elems;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            self.scratch.window_kv.as_mut_ptr().add(dst_off).cast(),
                            bounce_ptr.add(src_off).cast(),
                            win_elems * 2,
                            s,
                        )
                    },
                    "prefix_restore_win_kv",
                )?;
            }
            if dspark_restored
                && let Some(ref mut dsp) = self.dspark {
                    for m_lid in 0..ds41::NUM_MTP_LAYERS {
                        let dst_off = (m_lid * max_b + seq_slot) * win_elems;
                        let src_off = win_total + m_lid * win_elems;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    dsp.window_kv.as_mut_ptr().add(dst_off).cast(),
                                    bounce_ptr.add(src_off).cast(),
                                    win_elems * 2,
                                    s,
                                )
                            },
                            "prefix_restore_mtp_win_kv",
                        )?;
                    }
                }
        } else {
            // Reconstruct the exact 128-token sliding window `[win_start .. best_len)` across
            // at most two contiguous 128-token `WindowBlock`s into exact `pos % 256` ring slots.
            let win_start = best_len.saturating_sub(PREFIX_WIN_BLOCK);
            let mut cur_p = win_start;
            while cur_p < best_len {
                let b_idx = cur_p / PREFIX_WIN_BLOCK;
                let b_end = ((b_idx + 1) * PREFIX_WIN_BLOCK).min(best_len);
                let n_tok = b_end - cur_p;
                let src_tok_off = cur_p % PREFIX_WIN_BLOCK;
                let dst_ring_off = cur_p % WINDOW_RING_CAP;
                let copy_bytes = n_tok * ds41::HEAD_DIM * 2;
                let blk = &snap.window_blocks[b_idx];

                for lid in 0..n_layers {
                    let dst_off = (lid * max_b + seq_slot) * win_elems
                        + dst_ring_off * ds41::HEAD_DIM;
                    let src_off = lid * blk_elems + src_tok_off * ds41::HEAD_DIM;
                    check_cuda(
                        #[expect(
                            clippy::multiple_unsafe_ops_per_block,
                            reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                        )]
                        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                        unsafe {
                            ffi::ds_cuda_memcpy_h2d(
                                self.scratch.window_kv.as_mut_ptr().add(dst_off).cast(),
                                blk.window_kv.as_ptr().add(src_off).cast(),
                                copy_bytes,
                                s,
                            )
                        },
                        "prefix_restore_blk_win_kv",
                    )?;
                }
                if let (Some(dsp), Some(mtp_buf)) = (&mut self.dspark, &blk.mtp_window_kv) {
                    for m_lid in 0..ds41::NUM_MTP_LAYERS {
                        let dst_off = (m_lid * max_b + seq_slot) * win_elems
                            + dst_ring_off * ds41::HEAD_DIM;
                        let src_off = m_lid * blk_elems + src_tok_off * ds41::HEAD_DIM;
                        check_cuda(
                            #[expect(
                                clippy::multiple_unsafe_ops_per_block,
                                reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                            )]
                            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                            unsafe {
                                ffi::ds_cuda_memcpy_h2d(
                                    dsp.window_kv.as_mut_ptr().add(dst_off).cast(),
                                    mtp_buf.as_ptr().add(src_off).cast(),
                                    copy_bytes,
                                    s,
                                )
                            },
                            "prefix_restore_blk_mtp_win_kv",
                        )?;
                    }
                } else {
                    dspark_restored = false;
                }
                cur_p = b_end;
            }
        }

        if best_exact {
            for src in 0..3 {
                let st_off = seq_slot * st_elems;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            self.scratch.comp_kv_state[src].as_mut_ptr().add(st_off).cast(),
                            bounce_ptr.add(st_base_u16 + (2 * src) * st_u16_elems).cast(),
                            st_elems * 4,
                            s,
                        )
                    },
                    "prefix_restore_comp_kv_st",
                )?;
                check_cuda(
                    #[expect(
                        clippy::multiple_unsafe_ops_per_block,
                        reason = "the memcpy computes its devic offset in the argument list, and the arithmetic and the copy are one devic step on the same stream"
                    )]
                    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            self.scratch.comp_sc_state[src].as_mut_ptr().add(st_off).cast(),
                            bounce_ptr.add(st_base_u16 + (2 * src + 1) * st_u16_elems).cast(),
                            st_elems * 4,
                            s,
                        )
                    },
                    "prefix_restore_comp_sc_st",
                )?;
            }
        }

        // Direct 72-core Grace ATS copy of compress_kv & index_k straight into ATS UvaAtsBuf
        // (ZERO cudaMemcpyDefault pageable-pinning stall -> ~0.4 ms for 50k tokens vs ~1,000 ms!).
        for src in 0..4 {
            let ratio = if src < 3 { 2 } else { 1 };
            let comp_len = (best_len / ratio).min(self.scratch.compress_max_lens[src]);
            if comp_len > 0 {
                let c_elems = comp_len * ds41::HEAD_DIM;
                let i_elems = comp_len * ds41::INDEX_HEAD_DIM;
                let c_dst_off = seq_slot * self.scratch.compress_max_lens[src] * ds41::HEAD_DIM;
                let i_dst_off = seq_slot * self.scratch.compress_max_lens[src] * ds41::INDEX_HEAD_DIM;
                let c_dst = &mut self.scratch.compress_kv[src].as_mut_slice()
                    [c_dst_off..c_dst_off + c_elems];
                let i_dst = &mut self.scratch.index_k[src].as_mut_slice()
                    [i_dst_off..i_dst_off + i_elems];
                par_copy_u16(c_dst, &snap.compress_kv[src][..c_elems]);
                par_copy_u16(i_dst, &snap.index_k[src][..i_elems]);
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);

        // Inherit the restored snapshot's `Arc<WindowBlock>` prefix (zero copy!) so any further
        // prefill on this slot seamlessly extends the 128-token block chain.
        let keep_blocks = (best_len / PREFIX_WIN_BLOCK).min(snap.window_blocks.len());
        let inherited: Vec<Arc<WindowBlock>> =
            snap.window_blocks[..keep_blocks].to_vec();
        if let Some(slot_v) = self.slot_win_blocks.get_mut(seq_slot) {
            *slot_v = inherited;
        }
        if let Some(cov) = self.slot_ring_cov.get_mut(seq_slot) {
            *cov = SlotRingCoverage::after_restore(
                snap_ring_cov,
                slen,
                best_len,
                use_tail_ring,
                dspark_restored,
                PREFIX_WIN_BLOCK,
                WINDOW_RING_CAP,
            );
        }

        self.stream.sync()?;
        Ok(Some((best_len, hist, dspark_restored)))
    }

    /// Fast boot warmup: capture ONLY the critical-path `B=1` + `DSpark` `draft`/`B=6` graphs
    /// (~0.3s with disk-cached cuBLASLt!), and enqueue all remaining batch/prefill graphs to warm
    /// incrementally on idle scheduler ticks *after* the HTTP server is already serving traffic!
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn warmup_real_b1(&mut self) -> Result<()> {
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let max_b = self.scratch.max_batch.min(16);
        self.in_warmup = true;
        let warmup_res: Result<()> = (|| {
            let _ = self.forward_real_step(
                &[ds41::BOS_TOKEN_ID],
                &[0],
                &[0],
                &[[pad, pad, pad]],
                &[0.0],
                &[1.0],
                &mut rng,
            )?;
            if self.dspark.is_some() && max_b >= 6 {
                self.dspark_seed_kv(0, 0, 1)?;
                self.dspark_seed_kv(0, 0, 6)?;
                let _ = self.dspark_draft_5(0, 0, ds41::BOS_TOKEN_ID)?;
                let _ = self.forward_real_step(
                    &[ds41::BOS_TOKEN_ID; 6],
                    &[1, 2, 3, 4, 5, 6],
                    &[0; 6],
                    &[[pad, pad, pad]; 6],
                    &[0.0; 6],
                    &[1.0; 6],
                    &mut rng,
                )?;
            }
            Ok(())
        })();
        self.in_warmup = false;
        warmup_res?;
        self.reset_slot_prefix_blocks(0);

        // Queue remaining CUDA graphs & prefill strip cuBLASLt shapes for post-boot idle warming!
        self.idle_warmup_queue.clear();
        if self.dspark.is_some() {
            for &sb in &[2usize, 3, 4, 5, 8, 16] {
                if sb <= max_b {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::DsparkSeed(sb));
                }
            }
        }
        for &wb in &[12usize, 15, 16, 8, 2, 3, 4, 5, 7, 9, 10, 11, 13, 14] {
            if wb <= max_b && !self.real_graphs.contains_key(&wb) {
                self.idle_warmup_queue
                    .push_back(IdleWarmupTask::DecodeGraph(wb));
            }
        }
        for &pb in &[1usize, 2, 4, 8, 16] {
            if pb <= max_b {
                self.idle_warmup_queue
                    .push_back(IdleWarmupTask::PrefillSmallGraph(pb));
            }
        }
        if let Some(max_pm) = self.prefill_scratch.as_ref().map(|p| p.max_m) {
            for &pm in &[8192usize, 4096, 2048, 1024, 512, 256, 128, 64] {
                if pm <= max_pm {
                    self.idle_warmup_queue
                        .push_back(IdleWarmupTask::PrefillLargeStrip(pm));
                }
            }
        }

        self.stream.sync()?;
        if let Some(ref mut ps) = self.prefill_scratch {
            for bank in &mut ps.input_banks {
                bank.in_flight = false;
            }
            ps.input_bank_idx = 0;
            ps.prefetched_engram = None;
        }
        self.flush_pending_win_blocks()?;
        self.prefill_swap_tick = 0;
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        for layer in &mut self.layers {
            layer.uva_miss_hits.fill(0);
            layer.expert_activity.fill(0);
            layer.expert_last_seen.fill(0);
        }
        if let Some(ref mut dsp) = self.dspark {
            dsp.window_kv.zero_async(&self.stream)?;
        }
        self.scratch.window_kv.zero_async(&self.stream)?;
        // Demand-paged ATS compress_kv / index_k are strictly write-before-read from pos=0.
        for buf in &mut self.scratch.comp_kv_state { buf.zero_async(&self.stream)?; }
        for buf in &mut self.scratch.comp_sc_state { buf.zero_async(&self.stream)?; }
        self.stream.sync()?;
        Ok(())
    }

    #[inline]
    /// Reports whether a deferred post-boot graph warmup item is still queued.
    pub fn has_pending_idle_warmup(&self) -> bool {        !self.idle_warmup_queue.is_empty()
    }

    /// Execute ONE deferred post-boot warmup item (~25-40 ms) while the scheduler is idle.
    /// Immediately preemptible between items when any HTTP request arrives.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn warmup_next_idle_task(&mut self) -> Result<bool> {
        let Some(task) = self.idle_warmup_queue.pop_front() else {
            return Ok(false);
        };
        let pad = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        self.in_warmup = true;
        let res: Result<()> = match task {
            IdleWarmupTask::DsparkSeed(sb) => self.dspark_seed_kv(0, 0, sb),
            IdleWarmupTask::DecodeGraph(wb) => {
                if self.real_graphs.contains_key(&wb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; wb];
                    let pos: Vec<i32> = (0..count_i32(wb)).collect();
                    let slots = vec![0i32; wb];
                    let hists = vec![[pad, pad, pad]; wb];
                    let temps = vec![0.0f32; wb];
                    let top_ps = vec![1.0f32; wb];
                    self.forward_real_step(&tids, &pos, &slots, &hists, &temps, &top_ps, &mut rng)
                        .map(|_| ())
                }
            }
            IdleWarmupTask::PrefillSmallGraph(pb) => {
                if self.real_prefill_graphs.contains_key(&pb) {
                    Ok(())
                } else {
                    let tids = vec![ds41::BOS_TOKEN_ID; pb];
                    let pos: Vec<i32> = (0..count_i32(pb)).collect();
                    let slots = vec![0i32; pb];
                    let hists = vec![[pad, pad, pad]; pb];
                    self.forward_real_prefill_step(&tids, &pos, &slots, &hists)
                }
            }
            IdleWarmupTask::PrefillLargeStrip(pm) => {
                let tids = vec![ds41::BOS_TOKEN_ID; pm];
                self.forward_real_prefill_large(
                    0,
                    0,
                    &tids,
                    None,
                    [pad, pad, pad],
                    0.0,
                    1.0,
                    true,
                    pm,
                    None,
                    None,
                    &mut rng,
                )
                .map(|_| ())
            }
        };
        self.in_warmup = false;
        self.flush_async_prefill()?;
        self.reset_slot_prefix_blocks(0);
        self.scratch.d_layer_uva_miss.as_mut_slice().fill(-1);
        self.scratch.d_layer_used_mask.as_mut_slice().fill(0);
        res?;
        Ok(true)
    }

    /// Per-op microsecond breakdown of Layer 0 for exact bottleneck localization.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Profiles the Layer-0 launcher sequence at batch `b` and returns the per-step microsecund
    /// timings.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the timed launchers and of the stream syncronisation.
    ///
    /// # Panics
    ///
    /// Panics when `b` leaves `1..=max_batch`, or when the runner was not fully loaded.
    pub fn profile_layer0(&mut self, b: usize) -> Result<Vec<(&'static str, f64)>> {        let tids = vec![100u32; b];
        let pos = vec![64i32; b];
        // Warmup once
        let _ = self.forward_step(&tids, &pos)?;

        let d = count_i32(ds41::HIDDEN_SIZE);
        let hc = count_i32(ds41::HC_MULT);
        let s = self.stream.raw();
        let layer = &self.layers[0];
        let iters = 20usize;

        let mut out = Vec::new();
        let pos_uva = self.step_arena.alloc_slice_copy(&pos).expect("arena");
        let mut win_idxs = self.step_arena.new_vec_with_capacity::<i32>(b * 8);
        for _ in 0..b {
            for t in 0..8 {
                win_idxs.push(t);
            }
        }

        macro_rules! time_op {
            ($label:expr, $body:expr) => {{
                self.stream.sync()?;
                let t0 = Instant::now();
                for _ in 0..iters {
                    // SAFETY: each timed kernel receives the live buffers of its bench case, which outlive the timing loop, and runs on the stream they were created on.
                    check_cuda(unsafe { $body }, $label)?;
                }
                self.stream.sync()?;
                out.push(($label, t0.elapsed().as_secs_f64() * 1e6 / size_f64(iters)));
            }};
        }

        time_op!(
            "hc_attn_sinkhorn",
            ffi::ds_hc_mixes_sinkhorn_bf16(
                self.scratch.h_hc.as_ptr(),
                layer.hc_attn_fn.as_ptr(),
                layer.hc_attn_scale.as_ptr(),
                layer.hc_attn_base.as_ptr(),
                self.scratch.next_pre_mix.as_mut_ptr(),
                self.scratch.post_mix.as_mut_ptr(),
                self.scratch.comb_mix.as_mut_ptr(),
                count_i32(b),
                d,
                hc,
                count_i32(ds41::HC_SINKHORN_ITERS),
                ds41::RMS_NORM_EPS,
                ds41::HC_EPS,
                s,
            )
        );
        time_op!(
            "hc_pre",
            ffi::ds_hc_pre_bf16(
                self.scratch.h_hc.as_ptr(),
                self.scratch.pre_mix.as_ptr(),
                self.scratch.h_flat.as_mut_ptr(),
                count_i32(b),
                d,
                hc,
                s,
            )
        );
        time_op!(
            "rmsnorm",
            ffi::ds_rmsnorm_bf16(
                self.scratch.h_flat.as_ptr(),
                layer.attn_norm.as_ptr(),
                self.scratch.h_norm.as_mut_ptr(),
                count_i32(b),
                d,
                ds41::RMS_NORM_EPS,
                s,
            )
        );
        time_op!(
            "wq_a_kv_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.h_norm.as_ptr(),
                layer.wq_a_kv.weight.as_ptr(),
                layer.wq_a_kv.scale_swizzled.as_ptr(),
                self.scratch.qr.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.wq_a_kv.n),
                count_i32(layer.wq_a_kv.k),
                s,
            )
        );
        time_op!(
            "wq_b_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.qr.as_ptr(),
                layer.wq_b.weight.as_ptr(),
                layer.wq_b.scale_swizzled.as_ptr(),
                self.scratch.q.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.wq_b.n),
                count_i32(layer.wq_b.k),
                s,
            )
        );
        time_op!(
            "sparse_mla_8",
            ffi::ds_sparse_mla_attn_bf16(
                self.scratch.q.as_ptr(),
                self.scratch.window_kv.as_ptr(),
                layer.attn_sink.as_ptr(),
                win_idxs.as_ptr(),
                self.scratch.attn_out.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::NUM_ATTENTION_HEADS),
                count_i32(ds41::HEAD_DIM),
                8,
                size_f32(ds41::HEAD_DIM).sqrt().recip(),
                s,
            )
        );
        time_op!(
            "grouped_wo_a_lt",
            ffi::ds_cublaslt_grouped_wo_a_mxfp8(
                self.scratch.attn_out.as_ptr(),
                layer.wo_a.weight.as_ptr(),
                layer.wo_a.scale_swizzled.as_ptr(),
                self.scratch.o_lora.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::O_GROUPS),
                count_i32(ds41::O_LORA_RANK),
                count_i32(ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM / ds41::O_GROUPS),
                s,
            )
        );
        time_op!(
            "wo_b_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.o_lora.as_ptr(),
                layer.wo_b.weight.as_ptr(),
                layer.wo_b.scale_swizzled.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.wo_b.n),
                count_i32(layer.wo_b.k),
                s,
            )
        );
        time_op!(
            "hc_post",
            ffi::ds_hc_post_bf16(
                self.scratch.sub_out.as_ptr(),
                self.scratch.h_hc.as_ptr(),
                self.scratch.post_mix.as_ptr(),
                self.scratch.comb_mix.as_ptr(),
                self.scratch.h_hc_alt.as_mut_ptr(),
                count_i32(b),
                d,
                hc,
                s,
            )
        );
        time_op!(
            "moe_gate_lt",
            ffi::ds_cublaslt_bf16_gemm_f32(
                self.scratch.h_norm.as_ptr(),
                layer.gate_weight.as_ptr(),
                self.scratch.gate_logits.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::N_ROUTED_EXPERTS),
                d,
                s,
            )
        );
        time_op!(
            "shared_w13_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.h_norm.as_ptr(),
                layer.shared_w13.weight.as_ptr(),
                layer.shared_w13.scale_swizzled.as_ptr(),
                self.scratch.ffn_gate.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.shared_w13.n),
                count_i32(layer.shared_w13.k),
                s,
            )
        );
        time_op!(
            "shared_w2_lt",
            ffi::ds_cublaslt_mxfp8_gemm_bf16(
                self.scratch.ffn_act.as_ptr(),
                layer.shared_w2.weight.as_ptr(),
                layer.shared_w2.scale_swizzled.as_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                count_i32(b),
                count_i32(layer.shared_w2.n),
                count_i32(layer.shared_w2.k),
                s,
            )
        );
        let n_loaded = count_i32(layer.n_routed_experts);
        time_op!(
            "moe_grouped_mxfp4",
            ffi::ds_moe_grouped_mxfp4_forward(
                self.scratch.h_norm.as_ptr(),
                layer.expert_ptr_table.as_ptr(),
                self.scratch.moe_indices.as_ptr(),
                self.scratch.moe_weights.as_ptr(),
                self.scratch.moe_act.as_mut_ptr(),
                self.scratch.sub_out_f32.as_mut_ptr(),
                self.scratch.moe_w2_partial_f32.as_mut_ptr(),
                self.scratch.moe_group_ws.as_mut_ptr(),
                self.scratch.sub_out.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::NUM_EXPERTS_PER_TOK),
                n_loaded,
                d,
                count_i32(ds41::MOE_INTERMEDIATE_SIZE),
                ds41::SWIGLU_LIMIT,
                s,
            )
        );
        drop(win_idxs);
        let _ = pos_uva;
        self.step_arena.reset();
        Ok(out)
    }
}
