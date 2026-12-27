use crate::prefix_policy::PrefixView;
use crate::alined::{alined_slice, alined_slice_mut};
use crate::nums::{count_i32};

use super::{
    Arc, COMP_KV_BYTES, COMP_STATE_RING, Context, ENC_SWA_LAYERS, FlightGuard, FlightPhase,
    Gb300ModelRunner, INDEX_K_BYTES, IdleWarmupTask, Instant, KV_PAGE_MASK, KV_PAGE_SHIFT,
    KV_PAGE_SIZE, MAX_PREFIX_SNAPSHOT_BYTES, MAX_PREFIX_SNAPSHOTS, MAX_PREFIX_WIN_BLOCKS_PER_SNAP,
    PREFIX_WIN_BLOCK, PendingPrefixSave, PendingWinBlock, PrefixSnapshot, Result, WIN_KV_BYTES,
    WINDOW_RING_CAP, WindowBlock, check_cuda, ds41, ffi, par_copy_u8, size_f32, size_f64,
    u8_copy_alloc_thp,
};

impl PrefixSnapshot {
    fn view(&self) -> PrefixView<'_> {
        PrefixView {
            tokens: &self.prefix_tokens,
            images: &self.prefix_images,
            salt: self.cache_salt.as_deref(),
        }
    }
}

/// Owned Grace RAM buffers unpacked from `prefix_bounce_u8`.
struct UnpackedPrefixBounce {
    window_kv: Vec<u8>,
    mtp_window_kv: Option<Vec<u8>>,
    comp_kv_state: Vec<Vec<f32>>,
    comp_sc_state: Vec<Vec<f32>>,
}

/// Unpacks `window_kv`, optional `mtp_window_kv` (when `mtp_total` is `Some`), and
/// `3 x {comp_kv_state, comp_sc_state}` from the pinned `prefix_bounce_u8` staging buffer.
fn unpack_prefix_bounce_snapshot(
    bounce_sl: &[u8],
    win_total: usize,
    mtp_slot_bytes: usize,
    mtp_total: Option<usize>,
    st_elems: usize,
) -> Result<UnpackedPrefixBounce> {
    let st_bytes = st_elems * 4;
    let st_base = win_total + mtp_slot_bytes;
    let window_kv = u8_copy_alloc_thp(&bounce_sl[..win_total]);
    let mtp_window_kv = mtp_total.map(|len| u8_copy_alloc_thp(&bounce_sl[win_total..win_total + len]));
    let mut comp_kv_state = Vec::with_capacity(3);
    let mut comp_sc_state = Vec::with_capacity(3);
    for src in 0..3 {
        let kv_u8 = &bounce_sl
            [st_base + (2 * src) * st_bytes..st_base + (2 * src + 1) * st_bytes];
        let sc_u8 = &bounce_sl
            [st_base + (2 * src + 1) * st_bytes..st_base + (2 * src + 2) * st_bytes];
        let mut kvs = vec![0.0f32; st_elems];
        let mut scs = vec![0.0f32; st_elems];
        kvs.copy_from_slice(
            alined_slice(kv_u8).with_context(|| format!("comp_kv_state slot {src}"))?,
        );
        scs.copy_from_slice(
            alined_slice(sc_u8).with_context(|| format!("comp_sc_state slot {src}"))?,
        );
        comp_kv_state.push(kvs);
        comp_sc_state.push(scs);
    }
    Ok(UnpackedPrefixBounce {
        window_kv,
        mtp_window_kv,
        comp_kv_state,
        comp_sc_state,
    })
}

impl Gb300ModelRunner {
    /// Reports whether this runner carries `DSpark-5` speculative-decoding weights.
    /// Captures boot-time placement, accelerator, and HBM/NUMA diagnostics for this runner.
    #[must_use]
    pub fn boot_diagnostics(&self, engine_mode: &str) -> crate::metrics::BootDiagnostics {
        let hbm_experts = self.loaded_hbm_experts;
        let total_routed = self.layers.len() * ds41::N_ROUTED_EXPERTS;
        let uva_experts = total_routed.saturating_sub(hbm_experts);
        let hbm_experts_target = super::HBM_HOT_EXPERTS_TARGET;
        let (dspark_enabled, dspark_hbm_experts, dspark_total_experts, dspark_confidence_head) =
            match self.dspark.as_ref() {
                Some(ds) => (
                    true,
                    ds.hbm_experts_per_layer,
                    ds.total_experts_per_layer,
                    ds.confidence_weight.is_some(),
                ),
                None => (false, 0, ds41::DSPARK_N_ROUTED_EXPERTS, false),
            };
        let prefill_max_m = self.prefill_scratch.as_ref().map_or(16, |p| p.max_m);
        let (hbm_free_after_load_bytes, hbm_total_bytes) = self.device.mem_info().map_or((0, 0), |(f, t)| {
            (
                u64::try_from(f).unwrap_or(u64::MAX),
                u64::try_from(t).unwrap_or(u64::MAX),
            )
        });
        let node1_cpu_spill_after_load_bytes =
            ds_cuda::read_numa_node_meminfo(1).map_or(0, |n| n.cpu_spill_bytes());
        crate::metrics::BootDiagnostics {
            engine_mode: engine_mode.to_string(),
            hbm_experts,
            hbm_experts_target,
            uva_experts,
            dspark_enabled,
            dspark_hbm_experts,
            dspark_total_experts,
            dspark_confidence_head,
            prefill_max_m,
            prefill_max_m_target: super::PREFILL_MAX_M,
            vision_enabled: self.vision.is_some(),
            grammar_compiler_enabled: false,
            hbm_free_after_load_bytes,
            hbm_total_bytes,
            node1_cpu_spill_after_load_bytes,
        }
    }

    /// Returns whether the native `DSpark-5` MTP draft engine is loaded and enabled.
    pub fn has_dspark(&self) -> bool {
        self.dspark.is_some()
    }

    /// Returns whether the most recent speculative decode step used zero-GPU-cost CPU PLD.
    #[inline]
    #[must_use]
    pub const fn last_step_used_pld(&self) -> bool {
        matches!(self.last_decode_drafter, super::LastDecodeDrafter::CpuPld)
    }

    /// Returns the GPU runner's allocated decode/verify batch capacity (`>= 16` on `Gb300Full`).
    #[must_use]
    pub fn scratch_max_batch(&self) -> usize {
        self.scratch.max_batch
    }

    /// Save a complete, bit-exact KV + `DSpark` + Engram snapshot for `prefix_tokens` into Grace UVA LRU cache.
    #[inline]
    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache.len() + usize::from(self.pending_prefix_save.is_some())
    }

    /// Reports whether an asynchronous `save_prefix_snapshot` D2H bounce is currently in flight.
    #[inline]
    #[must_use]
    pub const fn has_pending_prefix_save(&self) -> bool {
        self.pending_prefix_save.is_some()
    }

    /// Inserts a GPU-side `ev_prefix_d2h_done.wait_on(&self.stream)` (zero CPU sync stall!) when
    /// `self.stream` is about to overwrite `seq_slot`'s `window_kv` / `mtp_window_kv` /
    /// `comp_{kv,sc}_state` while `self.swap_stream` is still reading that slot for an async
    /// `save_prefix_snapshot`.
    #[inline]
    pub(super) fn wait_pending_prefix_save_for_slot(&mut self, seq_slot: usize) -> Result<()> {
        if let Some(ref mut pending) = self.pending_prefix_save
            && pending.seq_slot == seq_slot
            && !pending.stream_waited
        {
            self.ev_prefix_d2h_done.wait_on(&self.stream)?;
            pending.stream_waited = true;
        }
        Ok(())
    }

    /// Multi-slot variant of [`Self::wait_pending_prefix_save_for_slot`] for batched decode steps.
    #[inline]
    pub(super) fn wait_pending_prefix_save_for_slots(&mut self, seq_slots: &[i32]) -> Result<()> {
        if let Some(ref mut pending) = self.pending_prefix_save
            && !pending.stream_waited
            && seq_slots
                .iter()
                .any(|&s| usize::try_from(s).ok() == Some(pending.seq_slot))
        {
            self.ev_prefix_d2h_done.wait_on(&self.stream)?;
            pending.stream_waited = true;
        }
        Ok(())
    }

    /// Non-blocking poll: finalizes an in-flight async `save_prefix_snapshot` into
    /// `self.prefix_cache` iff its `swap_stream` D2H event has already completed.
    ///
    /// # Errors
    ///
    /// Propagates CUDA event query or finalization errors.
    pub fn poll_pending_prefix_save(&mut self) -> Result<bool> {
        if self.pending_prefix_save.is_none() {
            return Ok(false);
        }
        if !self.ev_prefix_d2h_done.is_complete()? {
            return Ok(false);
        }
        self.flush_pending_prefix_save()
    }

    /// Releases retained snapshot page IDs across all 4 `paged_kv` sources.
    #[inline]
    fn release_kv_pages(&mut self, kv_pages: &[Vec<u32>; 4]) {
        for (src, pages) in kv_pages.iter().enumerate() {
            if let Some(pkv) = self.scratch.paged_kv.get_mut(src) {
                pkv.release_snapshot_pages(pages);
            }
        }
    }

    /// Synchronously finalizes any in-flight async `save_prefix_snapshot`: waits for
    /// `ev_prefix_d2h_done`, unpacks `prefix_bounce_u8` into Grace RAM, and inserts the
    /// `PrefixSnapshot` into `self.prefix_cache`.
    ///
    /// Must run before `restore_prefix_snapshot` (preserving `PrefixCacheThinking.tla`
    /// `NeverMissPriorPromptOnNextTurn`), before a second `save_prefix_snapshot`, and before
    /// `reset_slot_prefix_blocks` / `release_idle_slot_kv_if_held` for the pending slot.
    ///
    /// # Errors
    ///
    /// Propagates CUDA sync or bounce-unpack errors while releasing retained `paged_kv` pages.
    ///
    /// # Panics
    ///
    /// Panics if `prefix_bounce_u8` was not allocated for this runner while a save is pending.
    pub fn flush_pending_prefix_save(&mut self) -> Result<bool> {
        let Some(p) = self.pending_prefix_save.take() else {
            return Ok(false);
        };
        let _flight = FlightGuard::enter(
            self.metrics.as_ref(),
            FlightPhase::PrefixSave,
            p.prefix_tokens.len(),
        );
        let unpacked = (|| -> Result<UnpackedPrefixBounce> {
            self.ev_prefix_d2h_done.sync()?;
            self.flush_pending_win_blocks()?;
            let bounce_sl = self
                .prefix_bounce_u8
                .as_ref()
                .expect("prefix_bounce_u8 allocated for full runner")
                .as_slice();
            unpack_prefix_bounce_snapshot(
                bounce_sl,
                p.win_total,
                p.mtp_total,
                p.has_mtp.then_some(p.mtp_total),
                p.st_elems,
            )
        })();
        let UnpackedPrefixBounce {
            window_kv,
            mtp_window_kv,
            comp_kv_state,
            comp_sc_state,
        } = match unpacked {
            Ok(v) => v,
            Err(err) => {
                self.release_kv_pages(&p.kv_pages);
                return Err(err);
            }
        };
        let window_blocks: Vec<Arc<WindowBlock>> = self
            .slot_win_blocks
            .get(p.seq_slot)
            .map_or_default(|v| {
                if v.len() >= p.want_blocks {
                    v[..p.want_blocks].to_vec()
                } else {
                    v.clone()
                }
            });
        let approx_bytes = window_blocks
            .iter()
            .fold(p.base_approx_bytes, |acc, blk| acc.saturating_add(blk.approx_bytes));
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
            if !self.evict_one_prefix_snapshot() {
                break;
            }
        }
        if approx_bytes <= MAX_PREFIX_SNAPSHOT_BYTES {
            self.prefix_cache.push(PrefixSnapshot {
                prefix_tokens: p.prefix_tokens,
                prefix_images: p.prefix_images,
                engram_hist: p.engram_hist,
                window_kv,
                mtp_window_kv,
                window_blocks,
                kv_pages: p.kv_pages,
                comp_kv_state,
                comp_sc_state,
                approx_bytes,
                last_used: self.prefix_cache_clock,
                hit_count: 0,
                kind: p.kind,
                cache_salt: p.cache_salt,
            });
        } else {
            self.release_kv_pages(&p.kv_pages);
        }
        Ok(true)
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

    /// Evicts one lowest-value `PrefixSnapshot` according to `select_prefix_eviction_victim`,
    /// recycling its `WindowBlock`s and releasing all of its refcounted physical KV pages.
    pub(super) fn evict_one_prefix_snapshot(&mut self) -> bool {
        if self.prefix_cache.is_empty() {
            return false;
        }
        let views: Vec<_> = self
            .prefix_cache
            .iter()
            .map(PrefixSnapshot::view)
            .collect();
        let ancestors = crate::prefix_policy::compute_shorter_ancestors(&views);
        let metas: Vec<crate::prefix_policy::SnapshotMeta> = self
            .prefix_cache
            .iter()
            .zip(ancestors)
            .map(|(sn, anc)| crate::prefix_policy::SnapshotMeta {
                len: sn.prefix_tokens.len(),
                approx_bytes: sn.approx_bytes,
                hit_count: sn.hit_count,
                last_used: sn.last_used,
                kind: sn.kind,
                shorter_ancestor_len: anc,
            })
            .collect();
        let Some(victim_idx) = crate::prefix_policy::select_prefix_eviction_victim(&metas) else {
            return false;
        };
        let evicted = self.prefix_cache.swap_remove(victim_idx);
        if let Some(ref mut pool) = self.win_bounce {
            pool.recycle_blocks(evicted.window_blocks);
        }
        for (src, pages) in evicted.kv_pages.iter().enumerate() {
            if let Some(pkv) = self.scratch.paged_kv.get_mut(src) {
                pkv.release_snapshot_pages(pages);
            }
        }
        true
    }

    /// Ensures every logical KV page written by `(pos_ids[i], seq_slots[i])` is mapped and
    /// exclusively owned (`refcount == 1`), performing single-page fork-on-write (`<= 89 KiB`)
    /// when appending into a partially filled shared page. Evicts cached snapshots if the pool
    /// runs out of free pages.
    pub(super) fn ensure_kv_pages_writable_batch(
        &mut self,
        pos_ids: &[i32],
        seq_slots: &[i32],
    ) -> Result<()> {
        self.wait_pending_prefix_save_for_slots(seq_slots)?;
        if self.scratch.paged_kv.is_empty() {
            return Ok(());
        }
        for (&pos_i, &slot_i) in pos_ids.iter().zip(seq_slots.iter()) {
            if pos_i < 0 || slot_i < 0 {
                continue;
            }
            let pos = usize::try_from(pos_i).expect("checked non-negative");
            let slot = usize::try_from(slot_i).expect("checked non-negative");
            for src in 0..self.scratch.paged_kv.len() {
                let ratio = if src < 3 { 2 } else { 1 };
                if !(pos + 1).is_multiple_of(ratio) {
                    continue;
                }
                let comp_slot = pos / ratio;
                if comp_slot >= self.scratch.compress_max_lens[src] {
                    continue;
                }
                let lp = comp_slot >> KV_PAGE_SHIFT;
                let copy_entries = if (comp_slot & KV_PAGE_MASK) == 0 {
                    0
                } else {
                    KV_PAGE_SIZE
                };
                while !self.scratch.paged_kv[src].ensure_writable_page(slot, lp, copy_entries) {
                    if !self.evict_one_prefix_snapshot() {
                        anyhow::bail!(
                            "paged KV pool exhausted for src={src} slot={slot} logical_page={lp}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Ensures every logical KV page written by `seq_slot` across token positions
    /// `[start_pos .. end_pos)` is mapped and exclusively owned (`refcount == 1`).
    pub(super) fn ensure_kv_pages_writable_range(
        &mut self,
        seq_slot: usize,
        start_pos: usize,
        end_pos: usize,
    ) -> Result<()> {
        self.wait_pending_prefix_save_for_slot(seq_slot)?;
        if self.scratch.paged_kv.is_empty() || start_pos >= end_pos {
            return Ok(());
        }
        for src in 0..self.scratch.paged_kv.len() {
            let ratio = if src < 3 { 2 } else { 1 };
            let max_clen = self.scratch.compress_max_lens[src];
            // Token `p` writes `comp_slot = p / ratio` iff `(p + 1) % ratio == 0`.
            // First written comp_slot for `p >= start_pos` is `start_pos / ratio`;
            // exclusive end comp_slot for `p < end_pos` is `end_pos / ratio`.
            let comp_start = (start_pos / ratio).min(max_clen);
            let comp_end = (end_pos / ratio).min(max_clen);
            if comp_start >= comp_end {
                continue;
            }
            let first_lp = comp_start >> KV_PAGE_SHIFT;
            let last_lp = (comp_end - 1) >> KV_PAGE_SHIFT;
            for lp in first_lp..=last_lp {
                let copy_entries = if lp == first_lp {
                    comp_start & KV_PAGE_MASK
                } else {
                    0
                };
                while !self.scratch.paged_kv[src].ensure_writable_page(seq_slot, lp, copy_entries) {
                    if !self.evict_one_prefix_snapshot() {
                        anyhow::bail!(
                            "paged KV pool exhausted for src={src} slot={seq_slot} logical_page={lp}"
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Releases all paged KV physical blocks and window history for an idle `seq_slot` if held.
    /// O(1) no-op when `seq_slot` is already clean.
    #[inline]
    pub fn release_idle_slot_kv_if_held(&mut self, seq_slot: usize) {
        let has_kv = self
            .scratch
            .paged_kv
            .iter()
            .any(|pkv| pkv.core.slot_has_pages(seq_slot));
        let has_win = self
            .slot_win_blocks
            .get(seq_slot)
            .is_some_and(|v| !v.is_empty());
        let has_pending = self
            .pending_prefix_save
            .as_ref()
            .is_some_and(|p| p.seq_slot == seq_slot);
        if has_kv || has_win || has_pending {
            self.reset_slot_prefix_blocks(seq_slot);
        }
    }

    /// Clear per-slot incremental 128-token sliding-window history and release all paged KV
    /// physical blocks held by `seq_slot`.
    #[inline]
    pub fn reset_slot_prefix_blocks(&mut self, seq_slot: usize) {
        if self
            .pending_prefix_save
            .as_ref()
            .is_some_and(|p| p.seq_slot == seq_slot)
        {
            let _ = self.flush_pending_prefix_save();
        }
        if !self.is_probe_mode {
            let _ = self.flush_async_prefill();
        }
        for pkv in &mut self.scratch.paged_kv {
            pkv.release_slot(seq_slot);
        }
        if let Some(p) = self.slot_enc_min_win_pos.get_mut(seq_slot) {
            *p = 0;
        }
        if let Some(p) = self.slot_dec_min_win_pos.get_mut(seq_slot) {
            *p = 0;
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
        if seq_slot >= self.slot_win_blocks.len() {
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

        let n_layers = self.layers.len().min(ENC_SWA_LAYERS);
        let max_b = self.scratch.max_batch;
        let ring_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        // Block 0, 2, 4... live in ring slots [0..128); block 1, 3, 5... live in [128..256).
        let ring_half_off = (block_idx & 1) * blk_bytes;
        let s = self.stream.raw();
        let win_dst = self
            .win_bounce
            .as_ref()
            .expect("win_bounce checked Some")
            .banks[bank_idx]
            .window_kv
            .as_ptr().cast_mut();
        for lid in 0..n_layers {
            let src_off = (lid * max_b + seq_slot) * ring_bytes + ring_half_off;
            let dst_off = lid * blk_bytes;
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
                        blk_bytes,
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
                let src_off = (m_lid * max_b + seq_slot) * ring_bytes + ring_half_off;
                let dst_off = m_lid * blk_bytes;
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
                            blk_bytes,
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
        prefix: PrefixView<'_>,
        engram_hist: [i64; 3],
        save_mtp: bool,
        kind: crate::prefix_policy::PrefixSnapshotKind,
    ) -> Result<()> {
        let len = prefix.tokens.len();
        if len < 64 || self.is_probe_mode {
            return Ok(());
        }
        // Finalize any prior async save before reusing the single `prefix_bounce_u8` buffer
        // and before checking for an already-cached identical prefix.
        self.flush_pending_prefix_save()?;
        let _flight = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::PrefixSave, len);
        if let Some(existing) = self.prefix_cache.iter_mut().find(|s| s.view() == prefix) {
            if kind == crate::prefix_policy::PrefixSnapshotKind::UserBranch {
                existing.kind = crate::prefix_policy::PrefixSnapshotKind::UserBranch;
            }
            self.prefix_cache_clock += 1;
            existing.last_used = self.prefix_cache_clock;
            return Ok(());
        }

        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let win_total = n_layers * win_bytes;
        let mtp_total = ds41::NUM_MTP_LAYERS * win_bytes;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_bytes = st_elems * 4;
        let has_mtp = save_mtp && self.dspark.is_some();

        // Compute base logical byte footprint and retain physical `paged_kv` pages synchronously
        // (pure CPU refcount increment, zero GPU sync) so any subsequent write to `seq_slot`
        // triggers fork-on-write on shared partial pages while the async D2H is in flight.
        let mut base_approx_bytes = win_total + 6 * st_bytes + std::mem::size_of_val(prefix.images);
        if has_mtp {
            base_approx_bytes += mtp_total;
        }
        let mut comp_lens = [0usize; 4];
        for (src, comp_len_slot) in comp_lens.iter_mut().enumerate() {
            let ratio = if src < 3 { 2 } else { 1 };
            let comp_len = (len / ratio).min(self.scratch.compress_max_lens[src]);
            *comp_len_slot = comp_len;
            base_approx_bytes += comp_len * (COMP_KV_BYTES + INDEX_K_BYTES);
        }
        if base_approx_bytes > MAX_PREFIX_SNAPSHOT_BYTES {
            return Ok(());
        }

        let mut kv_pages: [Vec<u32>; 4] = std::array::from_fn(|_| Vec::new());
        for (src, &comp_len) in comp_lens.iter().enumerate() {
            if comp_len > 0 {
                match self.scratch.paged_kv[src].save_snapshot_pages(seq_slot, comp_len) {
                    Ok(pages) => kv_pages[src] = pages,
                    Err(err) => {
                        for (r_src, r_pages) in kv_pages.iter().enumerate() {
                            if let Some(pkv) = self.scratch.paged_kv.get_mut(r_src) {
                                pkv.release_snapshot_pages(r_pages);
                            }
                        }
                        return Err(err);
                    }
                }
            }
        }

        // Order `self.swap_stream` behind `self.stream` on GPU without blocking CPU!
        let launch_res: Result<()> = (|| {
            self.ev_prefix_src_ready.record(&self.stream)?;
            self.ev_prefix_src_ready.wait_on(&self.swap_stream)?;
            let swap_s = self.swap_stream.raw();
            let bounce_ptr = self
                .prefix_bounce_u8
                .as_mut()
                .expect("prefix_bounce_u8 allocated for full runner")
                .as_mut_ptr();

            for lid in 0..n_layers {
                let src_off = (lid * max_b + seq_slot) * win_bytes;
                let dst_off = lid * win_bytes;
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
                            win_bytes,
                            swap_s,
                        )
                    },
                    "prefix_save_win_kv",
                )?;
            }
            if has_mtp {
                let dsp = self
                    .dspark
                    .as_ref()
                    .expect("dspark loaded for the snapshot path");
                for m_lid in 0..ds41::NUM_MTP_LAYERS {
                    let src_off = (m_lid * max_b + seq_slot) * win_bytes;
                    let dst_off = win_total + m_lid * win_bytes;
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
                                win_bytes,
                                swap_s,
                            )
                        },
                        "prefix_save_mtp_win_kv",
                    )?;
                }
            }
            let st_base = win_total + mtp_total;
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
                            bounce_ptr.add(st_base + (2 * src) * st_bytes).cast(),
                            self.scratch.comp_kv_state[src].as_ptr().add(st_off).cast(),
                            st_bytes,
                            swap_s,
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
                            bounce_ptr.add(st_base + (2 * src + 1) * st_bytes).cast(),
                            self.scratch.comp_sc_state[src].as_ptr().add(st_off).cast(),
                            st_bytes,
                            swap_s,
                        )
                    },
                    "prefix_save_comp_sc_st",
                )?;
            }
            self.ev_prefix_d2h_done.record(&self.swap_stream)?;
            Ok(())
        })();
        if let Err(err) = launch_res {
            for (src, pages) in kv_pages.iter().enumerate() {
                if let Some(pkv) = self.scratch.paged_kv.get_mut(src) {
                    pkv.release_snapshot_pages(pages);
                }
            }
            return Err(err);
        }

        self.pending_prefix_save = Some(PendingPrefixSave {
            seq_slot,
            prefix_tokens: prefix.tokens.to_vec(),
            prefix_images: prefix.images.to_vec(),
            engram_hist,
            has_mtp,
            cache_salt: prefix.salt.map(str::to_owned),
            kind,
            win_total,
            mtp_total,
            st_elems,
            base_approx_bytes,
            want_blocks: len / PREFIX_WIN_BLOCK,
            kv_pages,
            stream_waited: false,
        });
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
    /// Restores the longest matching prefix snapshot into `seq_slot`: the tail ring or the 128-token
    /// `Arc` block chain, the compressed `KV`/`index_k` sources, and the `DSpark` window state.
    /// Returns `(restored_len, engram_hist, dspark_seeded_len)` where `dspark_seeded_len` is the
    /// exact number of contiguous trailing positions (`0..=WINDOW_RING_CAP`) restored in `dsp.window_kv`.
    ///
    /// # Errors
    ///
    /// Propagates the devic error of the bounce `H2D` copies and of the `DSpark` restore launchers.
    ///
    /// # Panics
    ///
    /// Panics when `seq_slot` leaves `max_num_seqs`, or when the bounce buffer was not allocated for
    /// this runner.
    pub fn restore_prefix_snapshot(
        &mut self,
        seq_slot: usize,
        prompt: PrefixView<'_>,
        current_pos: usize,
    ) -> Result<Option<(usize, [i64; 3], usize)>> {
        if !self.is_probe_mode {
            // Finalize any in-flight async save BEFORE lookup so an immediate next turn or
            // coalesced peer NEVER misses the just-saved prefix (`PrefixCacheThinking.tla`
            // `NeverMissPriorPromptOnNextTurn`) and never races on `prefix_bounce_u8`.
            self.flush_pending_prefix_save()?;
            self.flush_async_prefill()?;
        }
        // An upgrade must not clear a peer's window history on a miss or a
        // shorter fallback (e.g. snapshot save skipped due to memory budget).
        if current_pos == 0 {
            self.reset_slot_prefix_blocks(seq_slot);
        }
        let prompt_tokens = prompt.tokens;
        if self.is_probe_mode || self.prefix_cache.is_empty() || prompt_tokens.len() <= 1 {
            return Ok(None);
        }
        let _flight = FlightGuard::enter(
            self.metrics.as_ref(),
            FlightPhase::PrefixRestore,
            prompt_tokens.len(),
        );
        let max_strict = prompt_tokens.len() - 1;
        let mut best_idx: Option<usize> = None;
        let mut best_len = 0usize;
        let mut best_exact = false;
        let mut best_enc_replay = false;

        for (i, snap) in self.prefix_cache.iter().enumerate() {
            let slen = snap.prefix_tokens.len();
            let lcp = snap.view().shared(prompt).min(max_strict);
            if lcp < 64 {
                continue;
            }
            let (cand_len, is_exact, enc_replay) = if lcp == slen {
                (slen, true, false)
            } else {
                // Arbitrary partial prefix must stop on an EVEN position so ratio-2 compressor
                // pairs `[0 .. cand_len)` are complete and `comp_{kv,sc}_state` has zero live state.
                let even_lcp = lcp & !1;
                if even_lcp < 64 {
                    continue;
                }
                let in_tail_ring = even_lcp.saturating_sub(PREFIX_WIN_BLOCK)
                    >= slen.saturating_sub(WINDOW_RING_CAP);
                let blk_cov = snap.window_blocks.len() * PREFIX_WIN_BLOCK;
                if in_tail_ring || even_lcp <= blk_cov {
                    (even_lcp, false, false)
                } else {
                    // DeepInfer Encoder SWA bounded replay: block KV (compress_kv/index_k) covers
                    // `even_lcp`, but SWA WindowBlocks ended at `blk_cov`. Back off by 128 tokens
                    // (one SWA window, even-aligned) and replay those 128 tokens instead of missing!
                    let replay_pos = even_lcp.saturating_sub(ds41::SLIDING_WINDOW) & !1;
                    if replay_pos > blk_cov && replay_pos >= 64 {
                        (replay_pos, false, true)
                    } else if blk_cov >= 64 {
                        (blk_cov, false, false)
                    } else {
                        continue;
                    }
                }
            };
            if cand_len > best_len || (cand_len == best_len && is_exact && !best_exact) {
                best_len = cand_len;
                best_idx = Some(i);
                best_exact = is_exact;
                best_enc_replay = enc_replay;
            }
        }
        let Some(idx) = best_idx else {
            return Ok(None);
        };

        if best_len <= current_pos {
            return Ok(None);
        }
        if current_pos != 0 {
            self.reset_slot_prefix_blocks(seq_slot);
        }
        self.prefix_cache_clock += 1;
        let clock = self.prefix_cache_clock;
        let n_layers = self.layers.len();
        let max_b = self.scratch.max_batch;
        let win_bytes = WINDOW_RING_CAP * WIN_KV_BYTES;
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        let s = self.stream.raw();
        let pad_cid = self
            .engram_hasher
            .as_ref()
            .map_or(2, |h| h.pad_compressed_id());
        let engram_hasher = self.engram_hasher.clone();

        let snap = &mut self.prefix_cache[idx];
        snap.last_used = clock;
        snap.hit_count = snap.hit_count.saturating_add(1);
        let slen = snap.prefix_tokens.len();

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

        let use_tail_ring = !best_enc_replay
            && (best_exact
                || best_len.saturating_sub(PREFIX_WIN_BLOCK)
                    >= slen.saturating_sub(WINDOW_RING_CAP));
        let mut dspark_restored = self.dspark.is_some() && !best_enc_replay;
        let enc_layers = n_layers.min(ENC_SWA_LAYERS);
        let win_total = n_layers * win_bytes;
        let mtp_total = ds41::NUM_MTP_LAYERS * win_bytes;
        let st_elems = COMP_STATE_RING * ds41::HEAD_DIM;
        let st_bytes = st_elems * 4;
        let st_base = win_total + mtp_total;

        // Stage window_kv + mtp_window_kv + comp_state into pre-allocated pinned bounce buffer
        let bounce_sl = self
            .prefix_bounce_u8
            .as_mut()
            .expect("prefix_bounce_u8 allocated for full runner")
            .as_mut_slice();
        if use_tail_ring {
            par_copy_u8(&mut bounce_sl[..win_total], &snap.window_kv);
            if let Some(ref mtp_buf) = snap.mtp_window_kv {
                bounce_sl[win_total..win_total + mtp_total].copy_from_slice(mtp_buf);
            } else {
                dspark_restored = false;
            }
        }
        if best_exact {
            for src in 0..3 {
                let kv_dst = alined_slice_mut(
                    &mut bounce_sl[st_base + (2 * src) * st_bytes
                        ..st_base + (2 * src + 1) * st_bytes],
                )
                .with_context(|| format!("bounce comp_kv_state slot {src}"))?;
                kv_dst.copy_from_slice(&snap.comp_kv_state[src]);
                let sc_dst = alined_slice_mut(
                    &mut bounce_sl[st_base + (2 * src + 1) * st_bytes
                        ..st_base + (2 * src + 2) * st_bytes],
                )
                .with_context(|| format!("bounce comp_sc_state slot {src}"))?;
                sc_dst.copy_from_slice(&snap.comp_sc_state[src]);
            }
        }
        let bounce_ptr = self
            .prefix_bounce_u8
            .as_ref()
            .expect("prefix_bounce_u8 allocated for full runner")
            .as_ptr();

        if use_tail_ring {
            for lid in 0..n_layers {
                let dst_off = (lid * max_b + seq_slot) * win_bytes;
                let src_off = lid * win_bytes;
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
                            win_bytes,
                            s,
                        )
                    },
                    "prefix_restore_win_kv",
                )?;
            }
            if dspark_restored
                && let Some(ref mut dsp) = self.dspark {
                    for m_lid in 0..ds41::NUM_MTP_LAYERS {
                        let dst_off = (m_lid * max_b + seq_slot) * win_bytes;
                        let src_off = win_total + m_lid * win_bytes;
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
                                    win_bytes,
                                    s,
                                )
                            },
                            "prefix_restore_mtp_win_kv",
                        )?;
                    }
                }
        } else if !best_enc_replay {
            // Reconstruct the exact 128-token encoder SWA sliding window `[win_start .. best_len)`
            // across at most two contiguous 128-token encoder-only (`0..=20`) `WindowBlock`s.
            // Decoder SWA layers `21..39` are rebuilt via bounded replay from `best_len`.
            let win_start = best_len.saturating_sub(PREFIX_WIN_BLOCK);
            let mut cur_p = win_start;
            while cur_p < best_len {
                let b_idx = cur_p / PREFIX_WIN_BLOCK;
                let b_end = ((b_idx + 1) * PREFIX_WIN_BLOCK).min(best_len);
                let n_tok = b_end - cur_p;
                let src_tok_off = cur_p % PREFIX_WIN_BLOCK;
                let dst_ring_off = cur_p % WINDOW_RING_CAP;
                let copy_bytes = n_tok * WIN_KV_BYTES;
                let blk = &snap.window_blocks[b_idx];

                for lid in 0..enc_layers {
                    let dst_off = (lid * max_b + seq_slot) * win_bytes
                        + dst_ring_off * WIN_KV_BYTES;
                    let src_off = lid * blk_bytes + src_tok_off * WIN_KV_BYTES;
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
                        let dst_off = (m_lid * max_b + seq_slot) * win_bytes
                            + dst_ring_off * WIN_KV_BYTES;
                        let src_off = m_lid * blk_bytes + src_tok_off * WIN_KV_BYTES;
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
                            bounce_ptr.add(st_base + (2 * src) * st_bytes).cast(),
                            st_bytes,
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
                            bounce_ptr.add(st_base + (2 * src + 1) * st_bytes).cast(),
                            st_bytes,
                            s,
                        )
                    },
                    "prefix_restore_comp_sc_st",
                )?;
            }
        }

        // Zero-copy bind `seq_slot`'s UVA page tables directly to the snapshot's physical KV pages!
        // (0 bytes copied for all shared pages; single-page fork-on-write happens lazily on append.)
        for src in 0..4 {
            let ratio = if src < 3 { 2 } else { 1 };
            let comp_len = (best_len / ratio).min(self.scratch.compress_max_lens[src]);
            if comp_len > 0 {
                self.scratch.paged_kv[src].restore_snapshot_pages(
                    seq_slot,
                    &snap.kv_pages[src],
                    comp_len,
                )?;
            }
        }

        // Inherit the restored snapshot's `Arc<WindowBlock>` prefix (zero copy!) so any further
        // prefill on this slot seamlessly extends the 128-token block chain.
        let keep_blocks = (best_len / PREFIX_WIN_BLOCK).min(snap.window_blocks.len());
        let inherited: Vec<Arc<WindowBlock>> =
            snap.window_blocks[..keep_blocks].to_vec();
        if let Some(slot_v) = self.slot_win_blocks.get_mut(seq_slot) {
            *slot_v = inherited;
        }
        // Record bounded-replay SWA guards:
        // - Exact/tail-ring restore: full 40-layer SWA restored -> (0, 0).
        // - Encoder-only WindowBlock restore: layers 0..=20 restored, layers 21..39 replay from best_len.
        // - Encoder SWA bounded replay: both encoder and decoder SWA replay cleanly from best_len.
        if let Some(p) = self.slot_enc_min_win_pos.get_mut(seq_slot) {
            *p = if best_enc_replay { best_len } else { 0 };
        }
        if let Some(p) = self.slot_dec_min_win_pos.get_mut(seq_slot) {
            *p = if use_tail_ring { 0 } else { best_len };
        }

        let dspark_seeded_len = if !dspark_restored {
            0
        } else if use_tail_ring {
            best_len
                .saturating_sub(slen.saturating_sub(WINDOW_RING_CAP))
                .min(WINDOW_RING_CAP)
        } else {
            best_len.min(PREFIX_WIN_BLOCK)
        };

        self.stream.sync()?;
        Ok(Some((best_len, hist, dspark_seeded_len)))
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
            for slot in &mut ps.group_slots {
                slot.input_bank.in_flight = false;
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
            ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16(
                self.scratch.q.as_ptr(),
                self.scratch.window_kv.as_ptr(),
                std::ptr::null(),
                self.scratch.d_seq_slots.as_ptr(),
                layer.attn_sink.as_ptr(),
                win_idxs.as_ptr(),
                self.rope_cos_sin_sw.as_ptr(),
                self.scratch.d_pos_ids.as_ptr(),
                self.scratch.attn_out.as_mut_ptr(),
                count_i32(b),
                count_i32(ds41::NUM_ATTENTION_HEADS),
                count_i32(ds41::HEAD_DIM),
                count_i32(ds41::QK_ROPE_HEAD_DIM),
                count_i32(WINDOW_RING_CAP),
                0,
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

#[cfg(test)]
mod tests {
    use super::{UnpackedPrefixBounce, unpack_prefix_bounce_snapshot};
    use crate::alined::alined_slice_mut;
    use crate::model::paged_kv::{KvPageTableCore, PageEnsureResult};
    use crate::prefix_policy::PrefixSnapshotKind;

    /// Build a deterministic synthetic bounce buffer matching `save_prefix_snapshot`'s layout:
    /// `[window_kv (win_total)] [mtp_window_kv (mtp_total)] [3 x (comp_kv_state, comp_sc_state)]`.
    fn make_synthetic_bounce(
        win_total: usize,
        mtp_total: usize,
        st_elems: usize,
        seed: u8,
    ) -> Vec<u8> {
        let st_bytes = st_elems * 4;
        let total = win_total + mtp_total + 6 * st_bytes;
        let mut buf = vec![0u8; total];
        for (i, b) in buf[..win_total].iter_mut().enumerate() {
            *b = seed.wrapping_add(u8::try_from(i % 251).expect("mod 251 fits u8"));
        }
        for (i, b) in buf[win_total..win_total + mtp_total].iter_mut().enumerate() {
            *b = seed
                .wrapping_mul(3)
                .wrapping_add(u8::try_from(i % 241).expect("mod 241 fits u8"));
        }
        let st_base = win_total + mtp_total;
        for src in 0..3 {
            let pair = &mut buf[st_base + (2 * src) * st_bytes..st_base + (2 * src + 2) * st_bytes];
            let (kv_raw, scale_raw) = pair.split_at_mut(st_bytes);
            let kv_sl = alined_slice_mut(kv_raw).expect("aligned kv");
            let sc_sl = alined_slice_mut(scale_raw).expect("aligned sc");
            for i in 0..st_elems {
                let s_val = f32::from(seed) + f32::from(u16::try_from(src * 100 + i).expect("small"));
                kv_sl[i] = s_val * 0.25;
                sc_sl[i] = -s_val * 0.125;
            }
        }
        buf
    }

    #[test]
    fn unpack_prefix_bounce_snapshot_preserves_exact_bytes_and_comp_state() {
        let win_total = 128;
        let mtp_total = 64;
        let st_elems = 16;
        let bounce = make_synthetic_bounce(win_total, mtp_total, st_elems, 7);

        let UnpackedPrefixBounce {
            window_kv: win,
            mtp_window_kv: mtp,
            comp_kv_state: kvs,
            comp_sc_state: scs,
        } = unpack_prefix_bounce_snapshot(&bounce, win_total, mtp_total, Some(mtp_total), st_elems)
            .expect("unpack with mtp");
        assert_eq!(win.as_slice(), &bounce[..win_total]);
        assert_eq!(
            mtp.as_deref(),
            Some(&bounce[win_total..win_total + mtp_total])
        );
        assert_eq!(kvs.len(), 3);
        assert_eq!(scs.len(), 3);
        for src in 0..3 {
            for i in 0..st_elems {
                let s_val = 7.0 + f32::from(u16::try_from(src * 100 + i).expect("small"));
                assert_eq!(kvs[src][i].to_bits(), (s_val * 0.25).to_bits());
                assert_eq!(scs[src][i].to_bits(), (-s_val * 0.125).to_bits());
            }
        }

        let UnpackedPrefixBounce {
            window_kv: win_no_mtp,
            mtp_window_kv: mtp_none,
            ..
        } = unpack_prefix_bounce_snapshot(&bounce, win_total, mtp_total, None, st_elems)
            .expect("unpack without mtp");
        assert_eq!(win_no_mtp, win);
        assert!(mtp_none.is_none());
    }

    /// Pure-CPU harness mirroring `Gb300ModelRunner`'s async `save_prefix_snapshot` lifecycle
    /// (`PendingPrefixSave` + `KvPageTableCore` fork-on-write + `unpack_prefix_bounce_snapshot`) so
    /// all barrier points and race-freedom invariants are deterministically verified without GPU.
    struct AsyncPrefixSaveHarness {
        paged_kv: KvPageTableCore,
        page_table: Vec<i32>,
        bounce: Vec<u8>,
        d2h_complete: bool,
        stream_waits: Vec<usize>,
        flushes: usize,
        pending: Option<PendingTestSave>,
        cache: Vec<SavedTestSnap>,
    }

    struct PendingTestSave {
        seq_slot: usize,
        prefix_tokens: Vec<u32>,
        kind: PrefixSnapshotKind,
        win_total: usize,
        mtp_total: usize,
        st_elems: usize,
        has_mtp: bool,
        kv_pages: Vec<u32>,
        stream_waited: bool,
    }

    struct SavedTestSnap {
        prefix_tokens: Vec<u32>,
        window_kv: Vec<u8>,
        mtp_window_kv: Option<Vec<u8>>,
        comp_kv_state: Vec<Vec<f32>>,
        comp_sc_state: Vec<Vec<f32>>,
        kv_pages: Vec<u32>,
    }

    impl AsyncPrefixSaveHarness {
        fn new(max_slots: usize, max_logical_pages: usize, phys_pages: usize) -> Self {
            Self {
                paged_kv: KvPageTableCore::new(max_slots, max_logical_pages, phys_pages, 0)
                    .expect("init page table"),
                page_table: vec![-1; max_slots * max_logical_pages],
                bounce: Vec::new(),
                d2h_complete: false,
                stream_waits: Vec::new(),
                flushes: 0,
                pending: None,
                cache: Vec::new(),
            }
        }

        fn cache_len(&self) -> usize {
            self.cache.len() + usize::from(self.pending.is_some())
        }

        fn ensure_writable(&mut self, slot: usize, lp: usize) -> PageEnsureResult {
            self.paged_kv
                .ensure_writable_page(&mut self.page_table, slot, lp)
        }

        fn wait_stream_for_slot(&mut self, seq_slot: usize) {
            if let Some(ref mut p) = self.pending
                && p.seq_slot == seq_slot
                && !p.stream_waited
            {
                self.stream_waits.push(seq_slot);
                p.stream_waited = true;
            }
        }

        fn flush_pending(&mut self) -> bool {
            let Some(p) = self.pending.take() else {
                return false;
            };
            self.d2h_complete = true;
            self.flushes += 1;
            let UnpackedPrefixBounce {
                window_kv,
                mtp_window_kv,
                comp_kv_state,
                comp_sc_state,
            } = unpack_prefix_bounce_snapshot(
                &self.bounce,
                p.win_total,
                p.mtp_total,
                p.has_mtp.then_some(p.mtp_total),
                p.st_elems,
            )
            .expect("unpack synthetic bounce");
            let _ = p.kind;
            self.cache.push(SavedTestSnap {
                prefix_tokens: p.prefix_tokens,
                window_kv,
                mtp_window_kv,
                comp_kv_state,
                comp_sc_state,
                kv_pages: p.kv_pages,
            });
            true
        }

        fn poll_pending(&mut self) -> bool {
            if self.pending.is_none() || !self.d2h_complete {
                return false;
            }
            self.flush_pending()
        }

        fn save_async(&mut self, seq_slot: usize, prefix_tokens: &[u32], seed: u8) {
            self.flush_pending();
            let comp_len = prefix_tokens.len();
            let kv_pages = self
                .paged_kv
                .save_snapshot_pages(&self.page_table, seq_slot, comp_len)
                .expect("retain snapshot pages");
            let win_total = 128;
            let mtp_total = 64;
            let st_elems = 8;
            self.bounce = make_synthetic_bounce(win_total, mtp_total, st_elems, seed);
            self.d2h_complete = false;
            self.pending = Some(PendingTestSave {
                seq_slot,
                prefix_tokens: prefix_tokens.to_vec(),
                kind: PrefixSnapshotKind::TurnTail,
                win_total,
                mtp_total,
                st_elems,
                has_mtp: true,
                kv_pages,
                stream_waited: false,
            });
        }

        fn restore(&mut self, seq_slot: usize, prompt_tokens: &[u32]) -> Option<&SavedTestSnap> {
            self.flush_pending();
            self.reset_slot(seq_slot);
            self.cache
                .iter()
                .find(|s| prompt_tokens.starts_with(&s.prefix_tokens))
        }

        fn reset_slot(&mut self, seq_slot: usize) {
            if self
                .pending
                .as_ref()
                .is_some_and(|p| p.seq_slot == seq_slot)
            {
                self.flush_pending();
            }
            self.paged_kv.release_slot(&mut self.page_table, seq_slot);
        }
    }

    #[test]
    fn async_prefix_save_flushes_before_restore_second_save_and_slot_reset() {
        let mut h = AsyncPrefixSaveHarness::new(4, 8, 32);
        // Allocate page 0 for slot 0 covering 100 tokens.
        assert_eq!(
            h.ensure_writable(0, 0),
            PageEnsureResult::Ready {
                allocated: true,
                cow_forked: None,
            }
        );
        let p0 = u32::try_from(h.page_table[0]).expect("mapped page 0");
        let prefix_a: Vec<u32> = (1..=100).collect();

        // 1. Launch async save for slot 0: pending, not yet finalized into `cache`.
        h.save_async(0, &prefix_a, 11);
        assert!(h.pending.is_some());
        assert_eq!(h.cache.len(), 0);
        assert_eq!(h.cache_len(), 1);
        assert!(!h.poll_pending(), "poll must not block while D2H is in flight");

        // 2. Different slot executing on `self.stream` does NOT wait; same slot waits ONCE.
        h.wait_stream_for_slot(1);
        assert!(h.stream_waits.is_empty());
        h.wait_stream_for_slot(0);
        h.wait_stream_for_slot(0);
        assert_eq!(h.stream_waits, vec![0]);

        // 3. Continuing to write slot 0 while save is still pending forks the shared page!
        match h.ensure_writable(0, 0) {
            PageEnsureResult::Ready {
                allocated: false,
                cow_forked: Some((old_p, new_p)),
            } => {
                assert_eq!(old_p, p0);
                assert_ne!(new_p, p0, "slot 0 must fork shared snapshot page");
            }
            other => panic!("expected CoW fork on shared snapshot page, got {other:?}"),
        }

        // 4. Immediate Turn-2 restore MUST flush pending save BEFORE lookup (zero miss!).
        let mut turn2_prompt = prefix_a.clone();
        turn2_prompt.push(999);
        let expected_bounce_a = make_synthetic_bounce(128, 64, 8, 11);
        let hit = h
            .restore(1, &turn2_prompt)
            .expect("NeverMissPriorPromptOnNextTurn: pending save must flush before restore");
        assert_eq!(hit.prefix_tokens, prefix_a);
        assert_eq!(hit.kv_pages, vec![p0]);
        assert_eq!(hit.window_kv.as_slice(), &expected_bounce_a[..128]);
        assert_eq!(hit.mtp_window_kv.as_deref(), Some(&expected_bounce_a[128..192]));
        assert_eq!(hit.comp_kv_state.len(), 3);
        assert_eq!(hit.comp_sc_state.len(), 3);
        assert_eq!(h.flushes, 1);

        // 5. Second save flushes any prior pending save before overwriting `prefix_bounce_u8`.
        let _ = h.ensure_writable(1, 0);
        let prefix_b: Vec<u32> = (200..300).collect();
        let prefix_c: Vec<u32> = (400..500).collect();
        h.save_async(1, &prefix_b, 22);
        assert!(h.pending.is_some());
        h.save_async(0, &prefix_c, 33);
        assert_eq!(h.flushes, 2, "second save must flush prior pending save");
        assert_eq!(h.cache.len(), 2);
        assert_eq!(h.cache[1].prefix_tokens, prefix_b);

        // 6. Resetting a DIFFERENT slot does NOT prematurely flush slot 0's pending save;
        //    resetting slot 0 DOES flush slot 0's pending save before releasing its pages.
        h.reset_slot(1);
        assert!(h.pending.is_some(), "resetting slot 1 must not flush slot 0");
        h.reset_slot(0);
        assert!(h.pending.is_none(), "resetting slot 0 must flush its pending save");
        assert_eq!(h.flushes, 3);
        assert_eq!(h.cache.len(), 3);
        assert_eq!(h.cache[2].prefix_tokens, prefix_c);
        assert!(!h.paged_kv.slot_has_pages(0));

        // 7. Non-blocking poll finalizes once `d2h_complete` flips true.
        let _ = h.ensure_writable(2, 0);
        let prefix_d: Vec<u32> = (600..700).collect();
        h.save_async(2, &prefix_d, 44);
        assert!(!h.poll_pending());
        h.d2h_complete = true;
        assert!(h.poll_pending());
        assert!(h.pending.is_none());
        assert_eq!(h.cache.len(), 4);
        assert_eq!(h.cache[3].prefix_tokens, prefix_d);
    }
}
