//! DeepSeek-V4.1-Flash-1214 GPU model loader and SM103 forward executor on DGX Station GB300.
//!
//! Uses `ds_cuda::PinnedArena` (`std::alloc::Allocator` over coherent Grace NVLink-C2C UVA RAM)
//! for zero-churn per-step metadata staging, `HBM3e` for dense + hot experts, Grace UVA for cold
//! MXFP4 experts, and Grace CPU mmap for the 189 GiB Engram tables.

use std::collections::{HashMap, VecDeque};

use crate::alined::alined_slice;
use crate::nums::{
    addr_ptr_mut, count_i32, dim_i16, id_f32, id_usize, idx_usize, ptr_usize,
    ptr_usize_mut, size_f32, size_f64, token_u32, wide_f32,};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::Instant;

use crate::metrics::{EngineMetrics, FlightPhase, FlightSubop};

struct FlightGuard {
    metrics: Option<Arc<EngineMetrics>>,
}

impl FlightGuard {
    #[inline]
    fn enter(metrics: Option<&Arc<EngineMetrics>>, phase: FlightPhase, batch: usize) -> Self {
        let cloned = metrics.cloned();
        if let Some(ref m) = cloned {
            m.enter_flight(phase, batch);
        }
        Self { metrics: cloned }
    }

    #[inline]
    fn set_layer(&self, layer: Option<u8>) {
        if let Some(ref m) = self.metrics {
            m.set_flight_layer(layer);
        }
    }

    #[inline]
    fn set_subop(&self, subop: FlightSubop) {
        if let Some(ref m) = self.metrics {
            m.set_flight_subop(subop);
        }
    }
}

impl Drop for FlightGuard {
    #[inline]
    fn drop(&mut self) {
        if let Some(ref m) = self.metrics {
            m.leave_flight();
        }
    }
}

#[inline]
unsafe fn uva_store_release(ptr: *mut u32, val: u32) {
    // SAFETY: the caller passes a live `u32` flag cell it owns, and this is one release
    // atomic store to it.
    unsafe {
        (&*ptr.cast::<AtomicU32>()).store(val, Ordering::Release);
    }
}

struct EngramFlagGuard {
    ready_ptr: *mut u32,
    epoch: u32,
    done0: bool,
    done1: bool,
}

impl Drop for EngramFlagGuard {
    fn drop(&mut self) {
        #[expect(
            clippy::multiple_unsafe_ops_per_block,
            reason = "the two engram flag words are signalled together for one step, and the second store offset belongs to the same release"
        )]
        // SAFETY: the pointer is a live Grace-`UVa` flag cell owned by the runner, and the store is one release atomic write.
        unsafe {
            if !self.done0 {
                uva_store_release(self.ready_ptr, self.epoch);
            }
            if !self.done1 {
                uva_store_release(self.ready_ptr.add(1), self.epoch);
            }
        }
    }
}

use anyhow::{Context, Result, bail, ensure};
use ds_config::ds41;
use ds_engram::EngramHasher;
use rayon::prelude::*;
use ds_cuda::{
    COMP_KV_BYTES, CudaEvent, CudaGraphExec, CudaStream, DeviceBuf, Gb300Device, INDEX_K_BYTES,
    PinnedArena, StreamPriority, UvaAtsBuf, UvaPinnedBuf, WIN_KV_BYTES, check_cuda, ffi,
};
use ds_weights::SafetensorsStore;
use half::bf16;
use tracing::info;

use self::arena_color::{
    ArenaPlan, ArenaSlice, decode_indexer_row_tile_plan, plan_prefill_arena, plan_scratch_arena,
};

/// Global water-filling `HBM3e` routed-expert budget across all 40 hidden layers (`40 * 321 = 12,840`).
/// Sized for GB300 (`249.5 GiB` `HBM3e`) after the 438 MiB colored-arena reclaim so `128/128` HBM
/// `DSpark-5` experts, `M=8192` prefill scratch + `G=4` layer-major group slots (`>= 2.0 GiB` reserve),
/// and all post-boot CUDA Graphs fit with `~2.25 GiB` free headroom.
pub(crate) const HBM_HOT_EXPERTS_TARGET: usize =
    ds41::NUM_HIDDEN_LAYERS * ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER.saturating_sub(9);

/// Estimated `HBM3e` bytes for all 40 backbone layers' non-routed weights (`MLA`, shared `MLP`,
/// router, norms, indexer, compressor, `Engram`) loaded alongside routed experts.
const HBM_BACKBONE_DENSE_ESTIMATE_BYTES: usize = 7 * 1024 * 1024 * 1024;

/// Explicit `HBM3e` reserve kept free after the 40 backbone layers finish loading:
/// covers `128/128` `DSpark-5` `MTP` experts + dense (`~7.5 GiB`), dual 1M `RoPE` (`~0.1 GiB`),
/// 32k/slot hot `MLA` `KV` + decode scratch (`~3.1 GiB`), `M=8192` prefill scratch + staging
/// (`~1.5 GiB`), and CUDA graph capture + safety margin (`~0.8 GiB`).
const HBM_POST_BACKBONE_RESERVE_BYTES: usize = 13 * 1024 * 1024 * 1024;

/// Computes the safe routed-expert `HBM3e` budget from live `device.mem_info()` measured after
/// `embed`/`norm`/`head` weights are loaded, capped at [`HBM_HOT_EXPERTS_TARGET`].
/// Trims cold routed experts when external Node-1 allocations reduce free `HBM3e` rather than
/// starving `DSpark-5`, `M=8192` prefill scratch, or CUDA graph capture.
pub(crate) fn compute_hbm_expert_budget(free_after_head_bytes: usize) -> usize {
    let reserved = HBM_BACKBONE_DENSE_ESTIMATE_BYTES + HBM_POST_BACKBONE_RESERVE_BYTES;
    let avail_for_experts = free_after_head_bytes.saturating_sub(reserved);
    (avail_for_experts / EXP_STRIDE).min(HBM_HOT_EXPERTS_TARGET)
}

/// Hard SM103 kernel batch bound (`ARGMAX_MAX_M = 64` in `ds_moe.cu` and 64-entry
/// shared-memory grouping tables in `ds_moe.cu` / `ds_megakernel.cu` / `ds_cublaslt.cu`).
pub const MAX_RUNNER_TOKENS: usize = 64;

/// Maximum tokens per large-chunk prefill step (`PrefillScratch` sized up to M=8192 with graceful
/// HBM-checked fallback to 4096/2048/512, keeping >= 384 MiB reserve & >= 2x4 cold-staging banks!).
pub const PREFILL_MAX_M: usize = 8192;

/// Sub-strip token width for attention, Engram, shared expert, and cuBLASLt GEMMs inside
/// `forward_real_prefill_large` so strip buffers (`q_or_shared`, `act_fp8`, `HC_PARTIALS_CAP`,
/// `sub_out`, `gate_logits`) run at 1024 tokens (8 strips per M=8192 chunk -> higher cuBLASLt
/// MFU & 2x fewer launches) while routed `MXFP4` `MoE` executes across the full `M <= 8192` chunk!
pub const PREFILL_ATTN_STRIP_M: usize = 8192;
/// Trailing token cap for `DSpark` KV seeding on large prefill chunks (covers `WINDOW_RING_CAP=256`).
const PREFILL_DSPARK_TAIL_M: usize = 512;

/// Compact rolling per-layer prefill sliding-window ring capacity: `8448` is at least
/// `SLIDING_WINDOW` (`128`) plus `PREFILL_ATTN_STRIP_M` (`8192`) = `8320`, and an exact
/// of both `128` (`PREFIX_WIN_BLOCK`) and `256` (`WINDOW_RING_CAP`). Inline `WindowBlock`
/// `D2H` capture saves 128-token blocks cleanly with `prefill_win_kv` at only 4.25 MiB!
const PREFILL_WIN_RING: usize = 8448;

/// Number of CED encoder layers (`0..=20`, covering all 4 MLA compressed KV sources `[2, 8, 14, 20]`).
/// Only these 21 layers are stored in per-128-token `WindowBlock` prefix snapshots (~1.42 MiB/block);
/// consumer SWA layers (`21..39`) are recovered via bounded replay.
pub(crate) const ENC_SWA_LAYERS: usize = 21;

/// DeepInfer-style YOCO decoder SWA bounded-replay suffix length (`>= 140` = 128-token SWA window
/// + 12-token backtracking/DSpark margin, rounded up to a 16-token Tensor Core tile multiple).
pub(crate) const YOCO_PREFILL_KEEP_TOKENS: usize = 144;

/// YOCO prefill execution plan for one chunk `[start_pos .. start_pos + k)` of a `prompt_len` request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct YocoPrefillPlan {
    /// Layers executed in this chunk (`21` for non-terminal encoder-only chunks, else `n_layers`).
    pub active_layers: usize,
    /// Token offset inside `[0..k)` where decoder layers (`21..39`) start executing (`0` or `k - dec_k`).
    pub dec_off: usize,
    /// Number of tokens processed by decoder layers (`21..39`), `0` when `active_layers <= ENC_SWA_LAYERS`.
    pub dec_k: usize,
}

/// Computes the exact YOCO CED prefill plan:
/// - Non-terminal chunks strictly before the trailing `WINDOW_RING_CAP` tokens skip decoder layers
///   `21..39` completely (`active_layers = 21`).
/// - Terminal / single chunks with `k > YOCO_PREFILL_KEEP_TOKENS` (and no full-40-layer snapshot target
///   requiring earlier decoder tokens) run encoder layers `0..=20` on all `k` tokens and compact
///   decoder layers `21..39` to the trailing `YOCO_PREFILL_KEEP_TOKENS` (`144`) tokens via SWA bounded replay.
#[must_use]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "single terminal-chunk flag mirroring the caller's `is_final` parameter"
)]
pub(crate) fn prefill_yoco_decoder_window(
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    is_final: bool,
    shared_target: Option<usize>,
    n_layers: usize,
) -> YocoPrefillPlan {
    if n_layers <= ENC_SWA_LAYERS {
        return YocoPrefillPlan {
            active_layers: n_layers,
            dec_off: 0,
            dec_k: 0,
        };
    }
    let encoder_only = !is_final
        && shared_target.is_none()
        && start_pos.saturating_add(k).saturating_add(WINDOW_RING_CAP) <= prompt_len;
    if encoder_only {
        return YocoPrefillPlan {
            active_layers: ENC_SWA_LAYERS,
            dec_off: k,
            dec_k: 0,
        };
    }
    if shared_target.is_none() && k > YOCO_PREFILL_KEEP_TOKENS {
        let dec_k = YOCO_PREFILL_KEEP_TOKENS;
        YocoPrefillPlan {
            active_layers: n_layers,
            dec_off: k - dec_k,
            dec_k,
        }
    } else {
        YocoPrefillPlan {
            active_layers: n_layers,
            dec_off: 0,
            dec_k: k,
        }
    }
}

/// Maximum cold Grace-UVA experts staged per HBM ping-pong bank (`up to 3 ring banks x 16 experts`).
const PREFILL_STAGE_MAX_PER_BANK: usize = 16;
const PREFILL_STAGE_MAX_BANKS: usize = 3;
/// HBM safety headroom kept strictly free after `PrefillScratch` + cold staging for CUDA graphs/runtime.
const PREFILL_HBM_RESERVE_BYTES: usize = 384 * 1024 * 1024;
/// Maximum consecutive large prefill chunks coalesced into one layer-major prompt group.
pub const MAX_PREFILL_GROUP: usize = 4;
/// Minimum `HBM3e` headroom strictly preserved after allocating `PrefillGroupSlot`s.
pub const PREFILL_GROUP_HBM_RESERVE_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Maximum decode batch size eligible for the certified-exact Blackwell MXFP8 progressive `lm_head`
/// (matched GB300 benchmarks win across `M = 1..=16`: `1.13x..1.31x` vs `ds_cublaslt_bf16_gemm_f32`).
pub const PROGRESSIVE_LM_HEAD_MAX_M: usize = 16;
/// Maximum candidate survivors per row before Pass 3 automatically falls back to exact full-vocab BF16.
pub const PROGRESSIVE_LM_HEAD_MAX_CANDS: usize = 1_024;
/// Minimum `HBM3e` headroom strictly preserved after allocating `ProgressiveLmHeadMxfp8`.
pub const PROGRESSIVE_LM_HEAD_HBM_RESERVE_BYTES: usize = 2 * 1024 * 1024 * 1024;

/// Returns `true` iff `free_hbm_bytes` can allocate `needed_bytes` for the MXFP8 progressive
/// `lm_head` while keeping at least `PROGRESSIVE_LM_HEAD_HBM_RESERVE_BYTES` (2 GiB) free.
#[must_use]
pub const fn should_alloc_progressive_lm_head(free_hbm_bytes: usize, needed_bytes: usize) -> bool {
    match needed_bytes.checked_add(PROGRESSIVE_LM_HEAD_HBM_RESERVE_BYTES) {
        Some(required) => free_hbm_bytes >= required,
        None => false,
    }
}

/// Returns `true` iff a decode step can safely use the certified-exact MXFP8 progressive `lm_head`
/// without needing full-vocab `scratch.logits` (greedy, unmasked, `1 <= b <= 16`).
#[must_use]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "pure decode-step eligibility predicate mirroring the caller's greedy and mask booleans"
)]
pub const fn is_progressive_lm_head_eligible(
    b: usize,
    is_greedy: bool,
    has_logit_mask: bool,
) -> bool {
    b >= 1 && b <= PROGRESSIVE_LM_HEAD_MAX_M && is_greedy && !has_logit_mask
}

/// Output readout mode for Layer 39 `lm_head` in `record_layer_post_moe_opts`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum LmHeadMode {
    /// Full native BF16 `lm_head` -> `scratch.logits` + `ds_argmax_f32`.
    FullLogitsArgmax,
    /// Full native BF16 `lm_head` -> `scratch.logits` + fused B=6 `DSpark` rejection sampling.
    DsparkRejectB6,
    /// Certified-exact Blackwell tcgen05 MXFP8 coarse + exact BF16 refine -> `scratch.out_ids`
    /// (greedy unmasked `M = 1..=16`; falls back to `FullLogitsArgmax` if not allocated).
    ProgressiveMxfp8Greedy,
}

/// Persistent Blackwell SM103 MXFP8 coarse weight plane + reusable workspace for certified-exact
/// progressive `lm_head` selection (~656 MiB `HBM3e` for DeepSeek-V4.1 `129280 x 5120`).
#[derive(Debug)]
pub struct ProgressiveLmHeadMxfp8 {
    /// FP8-E4M3FN coarse weights `[vocab, hidden]`.
    pub w_mxfp8: DeviceBuf<u8>,
    /// Blackwell 128x4 swizzled UE8M0 block-32 scales `[pad_vocab * pad_k]`.
    pub w_scale_swizzled: DeviceBuf<u8>,
    /// Interleaved `(||w - w_hat||_2, ||w_hat||_2)` per vocab row `[vocab * 2]`.
    pub w_row_meta: DeviceBuf<f32>,
    /// Per-row exact activation L2 norms `[PROGRESSIVE_LM_HEAD_MAX_M]`.
    pub ws_x_norm: DeviceBuf<f32>,
    /// Per-row exact activation MXFP8 quantization error L2 norms `[PROGRESSIVE_LM_HEAD_MAX_M]`.
    pub ws_x_err: DeviceBuf<f32>,
    /// Per-row ordered-u32 certified lower-bound floor `[PROGRESSIVE_LM_HEAD_MAX_M]`.
    pub ws_floor_key: DeviceBuf<u32>,
    /// Coarse BF16 logits from cuBLASLt MXFP8 GEMM `[PROGRESSIVE_LM_HEAD_MAX_M, vocab]`.
    pub ws_coarse_bf16: DeviceBuf<u16>,
    /// Surviving candidate vocab IDs `[PROGRESSIVE_LM_HEAD_MAX_M, PROGRESSIVE_LM_HEAD_MAX_CANDS]`.
    pub ws_cand_ids: DeviceBuf<u32>,
    /// Per-row surviving candidate count `[PROGRESSIVE_LM_HEAD_MAX_M]`.
    pub ws_cand_count: DeviceBuf<u32>,
}

impl ProgressiveLmHeadMxfp8 {
    /// Total `HBM3e` bytes required for the persistent MXFP8 coarse plane + workspace.
    #[must_use]
    pub const fn hbm_bytes(vocab: usize, hidden: usize) -> usize {
        let scale_bytes = ds_cuda::progressive_lm_head_mxfp8_scale_bytes(vocab, hidden);
        let w_bytes = vocab * hidden;
        let meta_bytes = vocab * 2 * 4;
        let max_m = PROGRESSIVE_LM_HEAD_MAX_M;
        let workspace_bytes = max_m * (4 + 4 + 4 + 4)
            + max_m * vocab * 2
            + max_m * PROGRESSIVE_LM_HEAD_MAX_CANDS * 4;
        w_bytes + scale_bytes + meta_bytes + workspace_bytes
    }

    /// Allocate and pack the MXFP8 coarse plane from native BF16 `head_weight` on `stream`.
    ///
    /// # Errors
    ///
    /// Returns an error if any HBM allocation or CUDA pack kernel fails.
    pub fn pack_from_bf16(
        head_weight: &DeviceBuf<u16>,
        vocab: usize,
        hidden: usize,
        stream: &CudaStream,
    ) -> Result<Self> {
        let scale_bytes = ds_cuda::progressive_lm_head_mxfp8_scale_bytes(vocab, hidden);
        let mut w_mxfp8 = DeviceBuf::<u8>::alloc(vocab * hidden)?;
        let mut w_scale_swizzled = DeviceBuf::<u8>::alloc(scale_bytes)?;
        let mut w_row_meta = DeviceBuf::<f32>::alloc(vocab * 2)?;
        check_cuda(
            // SAFETY: all buffers are newly allocated with exact sizes for `[vocab, hidden]` and outlive `stream`.
            unsafe {
                ffi::ds_progressive_lm_head_pack_mxfp8_bf16(
                    head_weight.as_ptr(),
                    w_mxfp8.as_mut_ptr(),
                    w_scale_swizzled.as_mut_ptr(),
                    w_row_meta.as_mut_ptr(),
                    count_i32(vocab),
                    count_i32(hidden),
                    stream.raw(),
                )
            },
            "pack_progressive_lm_head_mxfp8",
        )?;
        let max_m = PROGRESSIVE_LM_HEAD_MAX_M;
        Ok(Self {
            w_mxfp8,
            w_scale_swizzled,
            w_row_meta,
            ws_x_norm: DeviceBuf::<f32>::alloc(max_m)?,
            ws_x_err: DeviceBuf::<f32>::alloc(max_m)?,
            ws_floor_key: DeviceBuf::<u32>::alloc(max_m)?,
            ws_coarse_bf16: DeviceBuf::<u16>::alloc(max_m * vocab)?,
            ws_cand_ids: DeviceBuf::<u32>::alloc(max_m * PROGRESSIVE_LM_HEAD_MAX_CANDS)?,
            ws_cand_count: DeviceBuf::<u32>::alloc(max_m)?,
        })
    }
}

/// Choose how many `PrefillGroupSlot`s (`0` or `2..=MAX_PREFILL_GROUP`) fit in `free_hbm_bytes`
/// while strictly keeping at least `PREFILL_GROUP_HBM_RESERVE_BYTES` free on NUMA Node 1.
#[must_use]
pub(crate) fn choose_prefill_group_capacity(
    free_hbm_bytes: usize,
    per_slot_hbm_bytes: usize,
) -> usize {
    if per_slot_hbm_bytes == 0 {
        return 0;
    }
    let avail = free_hbm_bytes.saturating_sub(PREFILL_GROUP_HBM_RESERVE_BYTES);
    let n = (avail / per_slot_hbm_bytes).min(MAX_PREFILL_GROUP);
    if n >= 2 { n } else { 0 }
}

/// One planned chunk inside a layer-major multi-chunk prefill group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PrefillGroupChunkPlan {
    /// Starting token position of this chunk in the prompt.
    pub start_pos: usize,
    /// Number of tokens in this chunk (`64..=max_chunk` for multi-chunk groups).
    pub len: usize,
    /// Whether this chunk reaches the final prompt token (`start_pos + len >= plen`).
    pub is_final: bool,
    /// YOCO encoder/decoder layer span for this chunk.
    pub yoco: YocoPrefillPlan,
    /// Whether this chunk needs `DSpark` tail KV seeding.
    pub need_dspark_seed: bool,
}

/// Plan `1..=max_group` consecutive large prefill chunks for layer-major execution.
///
/// Invariants:
/// - Under decode contention (`has_decode_contention`), caps group size to `<= 2` so interactive
///   decode ITL stays bounded while still halving cold-expert NVLink-C2C DMA.
/// - Never mixes a small `< 64` CUDA-Graph tail chunk into a multi-chunk group.
/// - Allows at most one chunk needing `DSpark` tail KV seeding per group (so `dspark_main_hidden`
///   never collides).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "pure group-planning function taking the exact prompt, chunking, YOCO, and contention parameters"
)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "single contention flag mirroring scheduler `has_decode` boolean"
)]
pub(crate) fn plan_prefill_group(
    cur: usize,
    stop_at: usize,
    plen: usize,
    max_chunk: usize,
    max_group: usize,
    shared_target: Option<usize>,
    n_layers: usize,
    has_decode_contention: bool,
) -> Vec<PrefillGroupChunkPlan> {
    let rem0 = stop_at.saturating_sub(cur);
    if rem0 == 0 || max_chunk == 0 {
        return Vec::new();
    }
    let cap_group = if has_decode_contention {
        max_group.min(2)
    } else {
        max_group
    }
    .clamp(1, MAX_PREFILL_GROUP);

    let mut out = Vec::with_capacity(cap_group);
    let mut pos = cur;
    let mut has_dspark_chunk = false;

    while out.len() < cap_group {
        let rem = stop_at.saturating_sub(pos);
        if rem == 0 {
            break;
        }
        let k = if rem >= 64 && max_chunk >= 64 {
            rem.min(max_chunk)
        } else {
            // Small chunk (<64): only valid as a standalone G=1 fallback.
            if !out.is_empty() {
                break;
            }
            let cap = max_chunk.clamp(1, 16);
            let c = rem.min(cap);
            1usize << (usize::BITS - 1 - c.leading_zeros())
        };
        if !out.is_empty() && k < 64 {
            break;
        }
        let is_final = pos.saturating_add(k) >= plen;
        let yoco = prefill_yoco_decoder_window(pos, k, plen, is_final, shared_target, n_layers);
        let encoder_only = yoco.active_layers <= ENC_SWA_LAYERS && n_layers > ENC_SWA_LAYERS;
        let need_dspark_seed = !encoder_only
            && (is_final || prefill_chunk_needs_dspark_seed(pos, k, plen, shared_target));
        if !out.is_empty() && need_dspark_seed && has_dspark_chunk {
            break;
        }
        has_dspark_chunk |= need_dspark_seed;
        out.push(PrefillGroupChunkPlan {
            start_pos: pos,
            len: k,
            is_final,
            yoco,
            need_dspark_seed,
        });
        pos = pos.saturating_add(k);
        if is_final || k < 64 {
            break;
        }
    }
    out
}

/// One unique active cold Grace-UVA expert in the merged union across a layer-major chunk group.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct UnionColdExpert {
    /// Routed expert ID (`0..N_ROUTED_EXPERTS`).
    pub expert_id: i32,
    /// Per-chunk contiguous tile range `[tile_start, tile_end)` in that chunk's `moe_group_ws`
    /// (`(0, 0)` when that chunk did not route any tokens to this expert).
    pub tiles: [(i32, i32); MAX_PREFILL_GROUP],
}

/// Merge up to `MAX_PREFILL_GROUP` sorted `cold_meta_uva` buffers into a strictly ascending union
/// of unique active cold experts so each cold expert is DMA-ed over NVLink-C2C ONCE per layer.
#[must_use]
pub(crate) fn merge_cold_expert_routes(
    cold_metas: &[&[i32]],
    n_routed: usize,
) -> Vec<UnionColdExpert> {
    let g_count = cold_metas.len().min(MAX_PREFILL_GROUP);
    let mut curs = [0usize; MAX_PREFILL_GROUP];
    let mut lens = [0usize; MAX_PREFILL_GROUP];
    for g in 0..g_count {
        let meta = cold_metas[g];
        if meta.len() > 3 * n_routed {
            lens[g] = idx_usize(meta[0].max(0)).min(n_routed);
        }
    }
    let mut union = Vec::with_capacity(n_routed);
    loop {
        let mut min_e: Option<i32> = None;
        for g in 0..g_count {
            if curs[g] < lens[g] {
                let e = cold_metas[g][1 + curs[g]];
                min_e = Some(match min_e {
                    Some(cur) => cur.min(e),
                    None => e,
                });
            }
        }
        let Some(e_id) = min_e else {
            break;
        };
        let mut tiles = [(0i32, 0i32); MAX_PREFILL_GROUP];
        for g in 0..g_count {
            if curs[g] < lens[g] && cold_metas[g][1 + curs[g]] == e_id {
                let u = curs[g];
                let ts = cold_metas[g][1 + n_routed + u];
                let te = cold_metas[g][1 + 2 * n_routed + u];
                if te > ts {
                    tiles[g] = (ts, te);
                }
                curs[g] += 1;
            }
        }
        union.push(UnionColdExpert {
            expert_id: e_id,
            tiles,
        });
    }
    union
}

/// Compute the contiguous `[tile_start, tile_end)` range for `chunk_idx` across a staged batch of
/// `UnionColdExpert`s, or `None` if `chunk_idx` routed zero tokens to every expert in `batch`.
#[must_use]
pub(crate) fn batch_chunk_tile_range(
    batch: &[UnionColdExpert],
    chunk_idx: usize,
) -> Option<(i32, i32)> {
    if chunk_idx >= MAX_PREFILL_GROUP {
        return None;
    }
    let mut range: Option<(i32, i32)> = None;
    for entry in batch {
        let (ts, te) = entry.tiles[chunk_idx];
        if te > ts {
            range = Some(match range {
                None => (ts, te),
                Some((r_s, r_e)) => {
                    debug_assert_eq!(
                        r_e, ts,
                        "sorted cold_meta_uva must yield contiguous tile ranges per staged batch"
                    );
                    (r_s, te)
                }
            });
        }
    }
    range
}

/// Sliding-window KV ring capacity (`256 >= SLIDING_WINDOW (128) + MAX_RUNNER_TOKENS (64)`).
/// Prevents ring-slot overwrite collisions during causal multi-token prefill/verify chunks!
pub const WINDOW_RING_CAP: usize = 256;

/// Even-pair compressor state ring capacity (`32` even pairs = `64` consecutive tokens).
/// Enables race-free causal multi-token compressor pooling and zero-cost `DSpark` rollback!
pub const COMP_STATE_RING: usize = 32;

/// Full native DeepSeek-V4.1-Flash-1214 per-request context window (`1,048,576` tokens = 1M).
/// Backed by demand-paged ATS-coherent Grace-C2C UVA native `BF16` compressed MLA KV + Indexer K
/// (4 KV source layers `[2, 8, 14, 20]`, ratios `[2, 2, 2, 1]` = 3.125 GiB per full 1M stream,
/// 50.0 GiB virtual across 16 concurrent slots, 0 `HBM3e` cost, zero extra quantization), full 1M
/// `YaRN` + SW `RoPE` tables, and exact Layer-20 two-level candidate block pre-filtering.
pub const GB300_ACTUAL_MAX_CONTEXT_TOKENS: usize = 1_048_576;

/// Parallel in-place `YaRN` `RoPE` interleaved `(cos, sin)` builder directly into a `UvaAtsBuf<f32>`
/// with hot positions `[0..32_768)` GPU-first-touched onto 5 TB/s `HBM3e` (NUMA Node 1) and
/// bit-exact CPU `cos`/`sin` populated via DMA (0-ULP identical to CPU reference!), while tail
/// positions `[32_768..1M)` live in Grace `LPDDR5x` (NUMA Node 0).
#[expect(
    clippy::too_many_arguments,
    reason = "the RoPE precompute needs the head dim, the token count, the slot base, the base and the stream in one call site"
)]
fn precompute_yarn_cos_sin_ats_hbm_hot(    rope_dim: usize,
    max_pos: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    stream: &CudaStream,
) -> Result<UvaAtsBuf<f32>> {
    let half = rope_dim / 2;
    let mut freqs = vec![0.0f32; half];
    for (i, freq) in freqs.iter_mut().enumerate() {
        *freq = 1.0 / base.powf(size_f32(2 * i) / size_f32(rope_dim));
    }    if original_seq_len > 0 {
        let corrected_dim = |rotations: f32| -> f32 {
            size_f32(rope_dim)
                * (size_f32(original_seq_len) / (rotations * 2.0 * std::f32::consts::PI)).ln()
                / (2.0 * base.ln())
        };
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min(size_f32(rope_dim - 1));
        let span = (high - low).max(1e-3);
        for (i, f) in freqs.iter_mut().enumerate() {
            let ramp = ((size_f32(i) - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *f = (*f / factor) * (1.0 - smooth) + (*f) * smooth;
        }
    }

    let mut buf = UvaAtsBuf::<f32>::alloc(max_pos * rope_dim)?;
    let gpu_hot = max_pos.min(32_768);
    if max_pos > gpu_hot {
        buf.as_mut_slice()[gpu_hot * rope_dim..]
            .par_chunks_exact_mut(rope_dim)
            .enumerate()
            .for_each(|(off, row)| {
                let p = size_f32(gpu_hot + off);
                for i in 0..half {
                    let theta = p * freqs[i];
                    row[i * 2] = theta.cos();
                    row[i * 2 + 1] = theta.sin();
                }
            });
    }
    check_cuda(
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        unsafe {
            ffi::ds_zero_u16_strided(
                buf.as_mut_ptr().cast::<u16>(),
                gpu_hot * rope_dim * 2,
                gpu_hot * rope_dim * 2,
                1,
                stream.raw(),
            )
        },
        "gpu_prefault_rope",
    )?;
    let mut hot_stage = UvaPinnedBuf::<f32>::alloc(gpu_hot * rope_dim)?;
    hot_stage
        .as_mut_slice()
        .par_chunks_exact_mut(rope_dim)
        .enumerate()
        .for_each(|(pos, row)| {
            let p = size_f32(pos);
            for i in 0..half {
                let theta = p * freqs[i];
                row[i * 2] = theta.cos();
                row[i * 2 + 1] = theta.sin();
            }
        });
    check_cuda(
        // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
        unsafe {
            ffi::ds_cuda_memcpy_default(
                buf.as_mut_ptr().cast(),
                hot_stage.as_ptr().cast(),
                gpu_hot * rope_dim * std::mem::size_of::<f32>(),
                stream.raw(),
            )
        },
        "dma_hot_rope",
    )?;
    stream.sync()?;
    Ok(buf)
}

pub(crate) fn validate_forward_step_inputs(
    token_ids: &[u32],
    pos_ids: &[i32],
    max_batch: usize,
    max_pos_len: usize,
) -> Result<()> {
    let n_tokens = token_ids.len();
    ensure!(
        n_tokens > 0,
        "runner forward_step requires n_tokens > 0 (got 0)"
    );
    ensure!(
        n_tokens <= MAX_RUNNER_TOKENS,
        "runner forward_step n_tokens ({n_tokens}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
    );
    ensure!(
        n_tokens <= max_batch,
        "runner forward_step n_tokens ({n_tokens}) exceeds runner max_batch ({max_batch})"
    );
    ensure!(
        pos_ids.len() == n_tokens,
        "runner forward_step pos_ids.len() ({}) != token_ids.len() ({n_tokens})",
        pos_ids.len()
    );
    for (i, &tid) in token_ids.iter().enumerate() {
        ensure!(
            id_usize(tid) < ds41::VOCAB_SIZE,
            "runner forward_step token_ids[{i}] ({tid:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
    }
    for (i, &pos) in pos_ids.iter().enumerate() {
        ensure!(
            pos >= 0 && idx_usize(pos) < max_pos_len,
            "runner forward_step pos_ids[{i}] ({pos}) out of bounds [0, {max_pos_len})"
        );
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "the paged-KV step needs its row shape, positions, KV table and stream in one call site, and a struct would add a hot-path allocation"
)]pub(crate) fn validate_forward_real_step_inputs(
    token_ids: &[u32],
    pos_ids: &[i32],
    seq_slots: &[i32],
    engram_histories: &[[i64; 3]],
    temperatures: &[f32],
    top_ps: &[f32],
    max_batch: usize,
    max_seq_len: usize,
) -> Result<()> {
    let n_tokens = token_ids.len();
    ensure!(
        n_tokens > 0,
        "runner forward_real_step requires n_tokens > 0 (got 0)"
    );
    ensure!(
        n_tokens <= MAX_RUNNER_TOKENS,
        "runner forward_real_step n_tokens ({n_tokens}) exceeds SM103 kernel bound ({MAX_RUNNER_TOKENS})"
    );
    ensure!(
        n_tokens <= max_batch,
        "runner forward_real_step n_tokens ({n_tokens}) exceeds runner max_batch ({max_batch})"
    );
    ensure!(
        pos_ids.len() == n_tokens,
        "runner forward_real_step pos_ids.len() ({}) != token_ids.len() ({n_tokens})",
        pos_ids.len()
    );
    ensure!(
        seq_slots.len() == n_tokens,
        "runner forward_real_step seq_slots.len() ({}) != token_ids.len() ({n_tokens})",
        seq_slots.len()
    );
    ensure!(
        engram_histories.len() == n_tokens,
        "runner forward_real_step engram_histories.len() ({}) != token_ids.len() ({n_tokens})",
        engram_histories.len()
    );
    ensure!(
        temperatures.len() == n_tokens,
        "runner forward_real_step temperatures.len() ({}) != token_ids.len() ({n_tokens})",
        temperatures.len()
    );
    ensure!(
        top_ps.len() == n_tokens,
        "runner forward_real_step top_ps.len() ({}) != token_ids.len() ({n_tokens})",
        top_ps.len()
    );
    for (i, &tid) in token_ids.iter().enumerate() {
        ensure!(
            id_usize(tid) < ds41::VOCAB_SIZE,
            "runner forward_real_step token_ids[{i}] ({tid:#x}) out of vocab bounds [0, {})",
            ds41::VOCAB_SIZE
        );
    }
    for (i, &slot) in seq_slots.iter().enumerate() {
        ensure!(
            slot >= 0 && idx_usize(slot) < max_batch,
            "runner forward_real_step seq_slots[{i}] ({slot}) out of bounds [0, {max_batch})"
        );
    }
    for (i, &pos) in pos_ids.iter().enumerate() {
        ensure!(
            pos >= 0 && idx_usize(pos) < max_seq_len,
            "runner forward_real_step pos_ids[{i}] ({pos}) out of bounds [0, {max_seq_len})"
        );
    }
    Ok(())
}

#[derive(Debug)]
/// One FP8 (E4M3) block-scaled weight with its Blackwell-swizzled `UE8M0` scale view.
pub struct Fp8Weight {
    /// `[N, K]` `F8_E4M3`
    pub weight: DeviceBuf<u8>,
    /// `[N/32, K/32]` `F8_E8M0`
    pub scale: DeviceBuf<u8>,
    /// Blackwell 128x4 swizzled `VEC32_UE8M0` for cuBLASLt tcgen05!
    pub scale_swizzled: DeviceBuf<u8>,
    /// `N` rows of the `[N, K]` `FP8` weight.
    pub n: usize,
    /// `K` cols of the `[N, K]` `FP8` weight.
    pub k: usize,
}

// Exact 256-byte-aligned contiguous layout for ONE MXFP4 routed expert (18,800,640 bytes, 0 padding!)
const EXP_W1_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 2); // 5,898,240
const EXP_W1_SC_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 32); // 368,640
const EXP_W2_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 2); // 5,898,240
const EXP_W2_SC_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 32); // 368,640
const EXP_W3_BYTES: usize = EXP_W1_BYTES;
const EXP_W3_SC_BYTES: usize = EXP_W1_SC_BYTES;

const EXP_W1_OFF: usize = 0;
const EXP_W1_SC_OFF: usize = EXP_W1_OFF + EXP_W1_BYTES;
const EXP_W2_OFF: usize = EXP_W1_SC_OFF + EXP_W1_SC_BYTES;
const EXP_W2_SC_OFF: usize = EXP_W2_OFF + EXP_W2_BYTES;
const EXP_W3_OFF: usize = EXP_W2_SC_OFF + EXP_W2_SC_BYTES;
const EXP_W3_SC_OFF: usize = EXP_W3_OFF + EXP_W3_BYTES;
const EXP_STRIDE: usize = EXP_W3_SC_OFF + EXP_W3_SC_BYTES; // 18,800,640 B

#[derive(Debug)]
/// The Engram tables of one source layer (layer 1 or layer 14) in Grace-CPU mmap form.
pub struct EngramLayerWeights {
    /// 0 for layer 1, 1 for layer 14
    pub layer_hash_idx: usize,
    /// `[25600, 6144]` `F8_E4M3`
    pub wkv: Fp8Weight,
    /// `[4, 5120]` `BF16`
    pub q_weight: DeviceBuf<u16>,
    /// `[4, 5120]` `BF16`
    pub k_weight: DeviceBuf<u16>,
}

#[derive(Debug)]
/// The compressed-MLA source projections of one of the four compressed layers (`2`, `8`, `14`, `20`).
pub struct CompressorWeights {
    /// 2 for layers 2,8,14; 1 for layer 20
    pub ratio: usize,
    /// 0..3
    pub kv_src_idx: usize,
    /// `[512, 5120]` `BF16`
    pub wkv: DeviceBuf<u16>,
    /// `[512, 5120]` `BF16` (when ratio == 2)
    pub wgate: Option<DeviceBuf<u16>>,
    /// `[512]` `BF16`
    pub norm: DeviceBuf<u16>,
}

#[derive(Debug)]
/// The Lightning-Indexer weights that pick the top-k KV blocks of one compressed layer.
pub struct IndexerWeights {
    /// `[4096, 1280]` `F8_E4M3`
    pub wq_b: Fp8Weight,
    /// `[32, 5120]` `BF16`
    pub weights_proj: DeviceBuf<u16>,
    /// `[128, 512]` `BF16` (`owns_k` layers 2,8,14,20)
    pub wk: Option<DeviceBuf<u16>>,
    /// `[128]` `BF16`
    pub k_norm: Option<DeviceBuf<u16>>,
    /// 0..3
    pub kv_src_idx: usize,
    /// Compress ratio of the owner layer (2 for layers 2/8/14, 1 for layer 20).
    pub ratio: usize,
}

#[derive(Debug)]
/// Every weight set of one backbone layer: attention, shared expert, `MoE` slabs and the optional/// Engram / compressor / indexer sub-weights.
pub struct LayerWeights {
    /// Model layer index (`0..40`).
    pub layer_id: usize,
    /// 0 for L0..1, 2 for L2..19, 1 for L20..39
    pub compress_ratio: usize,
    /// None for L0..1, Some(0..3) for L2..39
    pub kv_src_idx: Option<usize>,
    /// Engram tables of layers 1 and 14, absent on every other layer.
    pub engram: Option<EngramLayerWeights>,
    /// Compressed MLA source projections, absent on layers 0..1.
    pub compressor: Option<CompressorWeights>,
    /// Indexer weights, absent on layers 0..1.
    pub indexer: Option<IndexerWeights>,
    /// PRe-norm `BF16` weight `[5120]` of the attention branch.
    pub attn_norm: DeviceBuf<u16>,
    /// PRe-norm `BF16` weight `[5120]` of the routed-FFN branch.
    pub ffn_norm: DeviceBuf<u16>,
    /// Hyper-conection mix funtion `F32` of the attention branch.
    pub hc_attn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the attention branch.
    pub hc_attn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the attention branch.
    pub hc_attn_base: DeviceBuf<f32>,
    /// Hyper-conection mix funtion `F32` of the routed-FFN branch.
    pub hc_ffn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the routed-FFN branch.
    pub hc_ffn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the routed-FFN branch.
    pub hc_ffn_base: DeviceBuf<f32>,
    // Attention
    /// Stacked `[1792, 5120]` = [`wq_a`(1280); wkv(512)] for ONE contention-free `GEMM`!
    pub wq_a_kv: Fp8Weight,
    /// QKV `QK`-norm `BF16` weight `[5120]`.
    pub q_norm: DeviceBuf<u16>,
    /// Down projection of the QKV attention branch (`FP8`).
    pub wq_b: Fp8Weight,
    /// KV-norm `BF16` weight `[512]`.
    pub kv_norm: DeviceBuf<u16>,
    /// PRe-computed attention sink logits `F32` `[64]`.
    pub attn_sink: DeviceBuf<f32>,
    /// Up projection of the attention output branch (`FP8`).
    pub wo_a: Fp8Weight,
    /// Down projection of the attention output branch (`FP8`).
    pub wo_b: Fp8Weight,
    // MoE
    /// `[384, 5120]` `BF16`
    pub gate_weight: DeviceBuf<u16>,
    /// `[384]` F32
    pub gate_bias: DeviceBuf<f32>,
    /// Down projection of the shared expert (`FP8`).
    pub shared_w2: Fp8Weight,
    /// Stacked `[4608, 5120]` for ONE cuBLASLt `MXFP8` call!
    pub shared_w13: Fp8Weight,
    // ONE contiguous HBM slab + ONE contiguous Grace-C2C UVA slab per layer (zero cudaMalloc fragmentation!)
    /// One contiguous `HBM3e` slab holding every hot routed expert of this layer.
    pub hbm_expert_slab: Option<DeviceBuf<u8>>,
    /// One contiguous Grace-`UVa` slab holding every cold routed expert of this layer.
    pub uva_expert_slab: Option<UvaPinnedBuf<u8>>,
    /// Routed expert count of this layer (384 backbone, 128 `DSpark`).
    pub n_routed_experts: usize,
    /// Expert pointer indirection patched per step by `ds_patch_expert_tables`.
    pub expert_ptr_table: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
    /// 6 x u64 = 48B (384-bit HBM residency mask!)
    pub expert_hbm_mask: DeviceBuf<u64>,
    // Zero-stall 2-phase async DMA hot-swap residency state (immutable Grace-UVA shadow backing!)
    /// Expert ids currently resident in `HBM3e`, in pointer-table order.
    pub hbm_ids: Vec<usize>,
    /// [`n_routed_experts`] >=0 if currently in HBM slot, -1 if in UVA
    pub hbm_slot_of: Vec<i16>,
    /// [`n_routed_experts`] immutable Grace-UVA slot for cold+shadow experts (-1 for unbacked hot)
    pub uva_backing_slot: Vec<i16>,
    /// next lazy spare UVA slot for on-demand evicted hot expert backing
    pub uva_next_spare_slot: usize,
    /// total slots allocated in `uva_expert_slab` (cold + spare)
    pub uva_total_slots: usize,
    /// Host-shadow hotness mask of the `HBM3e` experts, one bit per expert.
    pub hbm_mask_host: [u64; 6],
    /// Per-expert `UVa` miss counters driving the hot-swap policy.
    pub uva_miss_hits: Vec<u16>,
    /// Per-expert decayed activity counters driving the hot-swap policy.
    pub expert_activity: Vec<u16>,
    /// Per-expert step stamp of the last access, used for eviction order.
    pub expert_last_seen: Vec<u32>,
    /// `HBM3e` slot below which a resident expert is not candidated for a swap.
    pub swap_floor_slot: usize,
    /// Rotating cursor that keeps eviction fair across the resident experts.
    pub evict_cursor: usize,
}

/// Reusable GPU activation scratch buffers (allocated once at startup -> zero runtime `cudaMalloc`!).
///
/// Transient per-step activation buffers are packed into a single 256-byte-aligned
/// graph-colored `HBM3e` arena (`_transient_arena`) planned and verified by [`arena_color`].
#[derive(Debug)]
pub struct ScratchBuffers {
    /// Packed batch rows the scratch buffers were sized for.
    pub max_batch: usize,
    /// Backing 256-byte-aligned `HBM3e` arena owning all colored transient [`ArenaSlice`]s.
    _transient_arena: DeviceBuf<u8>,
    /// Verified interference-graph coloring plan for `_transient_arena`.
    pub arena_plan: ArenaPlan,
    /// `[B, 4, 5120]`
    pub h_hc: DeviceBuf<u16>,
    /// `[B, 4, 5120]`
    pub h_hc_alt: DeviceBuf<u16>,
    /// `[B, 5120]` (colored transient)
    pub h_flat: ArenaSlice<u16>,
    /// `[B, 5120]`
    pub h_norm: DeviceBuf<u16>,
    /// `[B, 4]`
    pub pre_mix: DeviceBuf<f32>,
    /// `[B, 4]`
    pub post_mix: DeviceBuf<f32>,
    /// `[B, 16]`
    pub comb_mix: DeviceBuf<f32>,
    /// `[B, 4]`
    pub next_pre_mix: DeviceBuf<f32>,
    /// `[B, 1792]` (colored transient)
    pub qr: ArenaSlice<u16>,
    /// `[B, 64 * 512 = 32768]` (colored transient)
    pub q: ArenaSlice<u16>,
    /// `[B, 528]` (colored transient)
    pub kv_cur: ArenaSlice<u8>,
    /// `[B, 32768]` (colored transient)
    pub attn_out: ArenaSlice<u16>,
    /// `[B, 8192]` (colored transient)
    pub o_lora: ArenaSlice<u16>,
    /// `[B, 5120]`
    pub sub_out: DeviceBuf<u16>,
    /// `[B, 384]` (colored transient)
    pub gate_logits: ArenaSlice<f32>,
    /// `[B, 6]` `HBM3e` (zero NVLink-C2C round-trip!)
    pub moe_weights: DeviceBuf<f32>,
    /// `[B, 6]` `HBM3e` (zero NVLink-C2C round-trip!)
    pub moe_indices: DeviceBuf<i32>,
    /// `[B, 4608]` (holds stacked w13 output! colored transient)
    pub ffn_gate: ArenaSlice<u16>,
    /// `[B, 2304]` (colored transient)
    pub ffn_act: ArenaSlice<u16>,
    /// `[B, 6, 2304]` (colored transient)
    pub moe_act: ArenaSlice<u16>,
    /// `[B, 5120]` (colored transient)
    pub sub_out_f32: ArenaSlice<f32>,
    /// [`max_batch` * 6, 5120] deterministic zero-atomic W2 partials (colored transient)
    pub moe_w2_partial_f32: ArenaSlice<f32>,
    /// `[4096]`
    pub moe_group_ws: DeviceBuf<i32>,
    /// `[num_layers, max_batch, WINDOW_RING_CAP, 528]` `MXFP8`
    pub window_kv: DeviceBuf<u8>,
    /// `[B, vocab]` (colored transient; aliases dead indexer/attention buffers at Layer 39)
    pub logits: ArenaSlice<f32>,
    // ATS-coherent Grace-Blackwell NVLink-C2C UVA buffers (ZERO cudaMemcpyAsync per step!)
    /// `[B]`
    pub out_ids: UvaPinnedBuf<u32>,
    /// `[B]` on-GPU top-p/temperature sampler params (0 HBM)
    pub d_sample_temps: UvaPinnedBuf<f32>,
    /// `[B]`
    pub d_sample_top_ps: UvaPinnedBuf<f32>,
    /// `[B]`
    pub d_sample_rng_u: UvaPinnedBuf<f32>,
    /// `[B, ceil(VOCAB_SIZE / 32)]` optional structured-output allowed-token bitmask (Grace UVA, 0 HBM).
    pub d_logit_mask: UvaPinnedBuf<u32>,
    /// `[B]`
    pub d_token_ids: UvaPinnedBuf<u32>,
    /// `[B]`
    pub d_pos_ids: UvaPinnedBuf<i32>,
    /// `[B, 4]`
    pub d_init_pre: DeviceBuf<f32>,
    /// `[B, 8]`
    pub d_win_idxs: DeviceBuf<i32>,
    /// [`num_layers` * 8] ATS Grace-UVA cold miss telemetry
    pub d_layer_uva_miss: UvaPinnedBuf<i32>,
    /// [`num_layers` * 6] ATS 384-bit expert activity mask/layer
    pub d_layer_used_mask: UvaPinnedBuf<u64>,
    // Real full-model inference KV, Engram, Compressor & Indexer buffers
    /// Longest per-row token span the scratch buffers were sized for.
    pub max_seq_len: usize,
    /// `[B]`
    pub d_seq_slots: UvaPinnedBuf<i32>,
    /// `[B, 128 + 512 = 640]`
    pub d_active_topk_idxs: DeviceBuf<i32>,
    /// `[B, 6144]` x 2 (layers 1 & 14, Grace UVA!)
    pub engram_emb_uva: [UvaPinnedBuf<u16>; 2],
    /// `[2]` ATS-coherent epoch flags for overlapped Engram
    pub d_engram_ready: UvaPinnedBuf<u32>,
    /// `[1]` ATS-coherent expected epoch
    pub d_engram_expected: UvaPinnedBuf<u32>,
    /// `[B, 25600]` (colored transient)
    pub engram_kv_proj: ArenaSlice<u16>,
    /// `[B, 1280]` (colored transient)
    pub qr_norm: ArenaSlice<u16>,
    /// `[B, 512]` (colored transient)
    pub comp_kv_f32: ArenaSlice<f32>,
    /// `[B, 512]` (colored transient)
    pub comp_sc_f32: ArenaSlice<f32>,
    /// `[B, 512]` (colored transient)
    pub comp_latent: ArenaSlice<u16>,
    /// `[B, 128]` (colored transient)
    pub idx_k_raw_f32: ArenaSlice<f32>,
    /// `[B, 4096]` (colored transient)
    pub idx_q_bf16: ArenaSlice<u16>,
    /// `[B, 32]` (colored transient)
    pub idx_w_f32: ArenaSlice<f32>,
    /// `[min(B, 4), max_seq_len]` row-tiled decode indexer scores (`16 MiB` vs `64 MiB`, colored transient)
    pub idx_score_scratch: ArenaSlice<f32>,
    /// `[min(B, 4), max_seq_len / 8]` row-tiled candidate block scores (`2 MiB` vs `8 MiB`, colored transient)
    pub cand_block_scores: ArenaSlice<f32>,
    /// `[B, 2048]` (128 KiB HBM for Layers 20..36, persistent across layers)
    pub cand_blocks: DeviceBuf<i32>,
    /// 4 KV sources in paged Grace ATS/UVA (`compress_kv` FP4-E4M3 + `index_k` MXFP4 + UVA page table).
    pub paged_kv: Vec<PagedKvSource>,
    /// `[524288, 524288, 524288, 1048576]`
    pub compress_max_lens: [usize; 4],
    /// 3 ratio=2 sources: `[B, 32, 512]`
    pub comp_kv_state: Vec<DeviceBuf<f32>>,
    /// 3 ratio=2 sources: `[B, 32, 512]`
    pub comp_sc_state: Vec<DeviceBuf<f32>>,
}

impl ScratchBuffers {
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Allocates the per-step scratch set: activations, paged KV scratch, staging buffers and the
    /// prefill stage banks, in one `HBM3e`/`Uva` budget.
    ///
    /// # Errors
    ///
    /// Fails when `max_batch` leaves `1..=MAX_RUNNER_TOKENS`, and propagates the `HBM3e`/`Uva`
    /// allocator error of any buffer that cannot be sized.
    pub fn alloc(num_layers: usize, max_batch: usize, vocab_size: usize) -> Result<Self> {
        ensure!(
            max_batch > 0 && max_batch <= MAX_RUNNER_TOKENS,
            "ScratchBuffers::alloc max_batch ({max_batch}) must be in 1..={MAX_RUNNER_TOKENS}"
        );
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let full = num_layers > 1;
        let max_seq_len = if full { GB300_ACTUAL_MAX_CONTEXT_TOKENS } else { 128 };
        let compress_max_lens = [
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len / 2,
            max_seq_len,
        ];
        let mut paged_kv = Vec::new();
        let mut comp_kv_state = Vec::new();
        let mut comp_sc_state = Vec::new();
        let gpu_prefault_toks: usize = 32_768;
        if full {
            for (src, &clen) in compress_max_lens.iter().enumerate() {
                let ratio = if src < 3 { 2 } else { 1 };
                let max_pages = clen.div_ceil(KV_PAGE_SIZE);
                // Demand-paged ATS virtual pool: room for `max_batch` full 1M sequences plus
                // 16 full 1M unshared prefix snapshots (shared prefixes consume 1x physical pages!).
                let num_phys_pages = (max_batch + 16) * max_pages;
                let hbm_hot_pages = (max_batch * (gpu_prefault_toks / ratio)).div_ceil(KV_PAGE_SIZE);
                paged_kv.push(PagedKvSource::alloc(
                    max_batch,
                    clen,
                    num_phys_pages,
                    hbm_hot_pages,
                )?);
                if src < 3 {
                    comp_kv_state.push(DeviceBuf::alloc(max_batch * COMP_STATE_RING * ds41::HEAD_DIM)?);
                    comp_sc_state.push(DeviceBuf::alloc(max_batch * COMP_STATE_RING * ds41::HEAD_DIM)?);
                }
            }
        }
        let (arena_plan, aidx) = plan_scratch_arena(max_batch, vocab_size, max_seq_len, full)?;
        let transient_arena = DeviceBuf::<u8>::alloc(arena_plan.total_bytes)?;

        let h_flat = ArenaSlice::from_arena(&transient_arena, arena_plan.offset(aidx.h_flat), max_batch * d)?;
        let qr = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.qr),
            max_batch * (ds41::Q_LORA_RANK + ds41::HEAD_DIM),
        )?;
        let q = ArenaSlice::from_arena(&transient_arena, arena_plan.offset(aidx.q), max_batch * q_dim)?;
        let kv_cur = ArenaSlice::from_arena(&transient_arena, arena_plan.offset(aidx.kv_cur), max_batch * WIN_KV_BYTES)?;
        let attn_out = ArenaSlice::from_arena(&transient_arena, arena_plan.offset(aidx.attn_out), max_batch * q_dim)?;
        let o_lora = ArenaSlice::from_arena(&transient_arena, arena_plan.offset(aidx.o_lora), max_batch * o_dim)?;
        let gate_logits = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.gate_logits),
            max_batch * ds41::N_ROUTED_EXPERTS,
        )?;
        let ffn_gate = ArenaSlice::from_arena(&transient_arena, arena_plan.offset(aidx.ffn_gate), max_batch * inter * 2)?;
        let ffn_act = ArenaSlice::from_arena(&transient_arena, arena_plan.offset(aidx.ffn_act), max_batch * inter)?;
        let moe_act = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.moe_act),
            max_batch * ds41::NUM_EXPERTS_PER_TOK * inter,
        )?;
        let sub_out_f32 = ArenaSlice::from_arena(&transient_arena, arena_plan.offset(aidx.sub_out_f32), max_batch * d)?;
        let moe_w2_partial_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.moe_w2_partial_f32),
            max_batch * ds41::NUM_EXPERTS_PER_TOK * d,
        )?;
        let logits = ArenaSlice::from_arena(&transient_arena, arena_plan.offset(aidx.logits), max_batch * vocab_size)?;
        let engram_kv_proj = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.engram_kv_proj),
            aidx.engram_kv_proj_elems,
        )?;
        let qr_norm = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.qr_norm),
            max_batch * ds41::Q_LORA_RANK,
        )?;
        let comp_kv_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.comp_kv_f32),
            max_batch * ds41::HEAD_DIM,
        )?;
        let comp_sc_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.comp_sc_f32),
            max_batch * ds41::HEAD_DIM,
        )?;
        let comp_latent = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.comp_latent),
            max_batch * ds41::HEAD_DIM,
        )?;
        let idx_k_raw_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.idx_k_raw_f32),
            max_batch * ds41::INDEX_HEAD_DIM,
        )?;
        let idx_q_bf16 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.idx_q_bf16),
            max_batch * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM,
        )?;
        let idx_w_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.idx_w_f32),
            max_batch * ds41::INDEX_N_HEADS,
        )?;
        let idx_score_scratch = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.idx_score_scratch),
            aidx.idx_score_elems,
        )?;
        let cand_block_scores = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(aidx.cand_block_scores),
            aidx.cand_block_scores_elems,
        )?;

        Ok(Self {
            max_batch,
            _transient_arena: transient_arena,
            arena_plan,
            h_hc: DeviceBuf::alloc(max_batch * hc * d)?,
            h_hc_alt: DeviceBuf::alloc(max_batch * hc * d)?,
            h_flat,
            h_norm: DeviceBuf::alloc(max_batch * d)?,
            pre_mix: DeviceBuf::alloc(max_batch * hc)?,
            post_mix: DeviceBuf::alloc(max_batch * hc)?,
            comb_mix: DeviceBuf::alloc(max_batch * hc * hc)?,
            next_pre_mix: DeviceBuf::alloc(max_batch * hc)?,
            qr,
            q,
            kv_cur,
            attn_out,
            o_lora,
            sub_out: DeviceBuf::alloc(max_batch * d)?,
            gate_logits,
            moe_weights: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK)?,
            moe_indices: DeviceBuf::alloc(max_batch * ds41::NUM_EXPERTS_PER_TOK)?,
            ffn_gate,
            ffn_act,
            moe_act,
            sub_out_f32,
            moe_w2_partial_f32,
            moe_group_ws: DeviceBuf::alloc(4096)?,
            window_kv: DeviceBuf::alloc(
                num_layers * max_batch * WINDOW_RING_CAP * WIN_KV_BYTES,
            )?,
            logits,
            out_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_sample_temps: UvaPinnedBuf::alloc(max_batch)?,
            d_sample_top_ps: UvaPinnedBuf::alloc(max_batch)?,
            d_sample_rng_u: UvaPinnedBuf::alloc(max_batch)?,
            d_logit_mask: UvaPinnedBuf::alloc(
                max_batch.max(16) * crate::structured::LOGIT_MASK_WORDS,
            )?,
            d_token_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_pos_ids: UvaPinnedBuf::alloc(max_batch)?,
            d_init_pre: DeviceBuf::alloc(max_batch * hc)?,
            d_win_idxs: DeviceBuf::alloc(max_batch * 8)?,
            d_layer_uva_miss: {
                let mut m = UvaPinnedBuf::alloc(num_layers.max(1) * 8)?;
                m.as_mut_slice().fill(-1);
                m
            },
            d_layer_used_mask: {
                let mut u = UvaPinnedBuf::alloc(num_layers.max(1) * 6)?;
                u.as_mut_slice().fill(0);
                u
            },
            max_seq_len,
            d_seq_slots: UvaPinnedBuf::alloc(max_batch)?,
            d_active_topk_idxs: DeviceBuf::alloc(max_batch * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?,
            engram_emb_uva: [
                UvaPinnedBuf::alloc(if full { max_batch * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM } else { 1 })?,
                UvaPinnedBuf::alloc(if full { max_batch * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM } else { 1 })?,
            ],
            d_engram_ready: {
                let mut f = UvaPinnedBuf::alloc(2)?;
                f.as_mut_slice().fill(0);
                f
            },
            d_engram_expected: {
                let mut f = UvaPinnedBuf::alloc(1)?;
                f.as_mut_slice().fill(0);
                f
            },
            engram_kv_proj,
            qr_norm,
            comp_kv_f32,
            comp_sc_f32,
            comp_latent,
            idx_k_raw_f32,
            idx_q_bf16,
            idx_w_f32,
            idx_score_scratch,
            cand_block_scores,
            cand_blocks: DeviceBuf::alloc(if full {
                max_batch * ds41::CANDIDATE_TOPK_BLOCKS
            } else {
                1
            })?,
            paged_kv,
            compress_max_lens,
            comp_kv_state,
            comp_sc_state,
        })
    }
}

/// Double-buffered Grace UVA pinned input bank for zero-bubble pipelined large-chunk prefill (0 HBM).
#[derive(Debug)]
pub struct PrefillInputBank {
    /// [`max_m`]
    pub d_token_ids: UvaPinnedBuf<u32>,
    /// [`max_m`]
    pub d_pos_ids: UvaPinnedBuf<i32>,
    /// [`max_m`]
    pub d_seq_slots: UvaPinnedBuf<i32>,
    /// [`max_m` * 6144] x 2
    pub engram_emb_uva: [UvaPinnedBuf<u16>; 2],
    /// Event signalled once this bank's staged input has been consumed.
    pub done_ev: CudaEvent,
    /// Reports whether this bank currently holds an in-flight prefill.
    pub in_flight: bool,
}

impl PrefillInputBank {
    fn alloc(max_m: usize) -> Result<Self> {
        Ok(Self {
            d_token_ids: UvaPinnedBuf::alloc(max_m)?,
            d_pos_ids: UvaPinnedBuf::alloc(max_m)?,
            d_seq_slots: UvaPinnedBuf::alloc(max_m)?,
            engram_emb_uva: [
                UvaPinnedBuf::alloc(max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM)?,
                UvaPinnedBuf::alloc(max_m * ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM)?,
            ],
            done_ev: CudaEvent::new()?,
            in_flight: false,
        })
    }
}

/// Dedicated reusable large-chunk prefill scratch (`PREFILL_MAX_M = 8192`).
///
/// Packs all per-layer transient activations (attention Q/QR/`o_lora`, Engram projection,
/// compressor/indexer intermediates + 64 MiB/8 MiB indexer score scratch, shared FFN gate,
/// router logits, and routed W2 partials) into a single 256-byte-aligned graph-colored `HBM3e`
/// arena (`_transient_arena`), reclaiming `~369 MiB` at `M = 8192` vs separate allocations.
#[derive(Debug)]
pub struct PrefillScratch {
    /// Largest `M` (prefill strip rows) the prefill scratch was sized for.
    pub max_m: usize,
    /// Strip row count (`M`) the current prefill runs.
    pub strip_m: usize,
    /// Backing 256-byte-aligned `HBM3e` arena owning all colored transient [`ArenaSlice`]s.
    _transient_arena: DeviceBuf<u8>,
    /// Verified interference-graph coloring plan for `_transient_arena`.
    pub arena_plan: ArenaPlan,
    /// `[max_m, 4, 5120]` `BF16` (320 MiB at M=8192). Also aliases `moe_a_f16` `[0..max_m*5120)` and
    /// `moe_act_f16` `[max_m*5120..max_m*(5120+6*2304))` during routed `MoE` when `h_a` is dead!
    pub h_hc: DeviceBuf<u16>,
    /// `[max_m, 4, 5120]`
    pub h_hc_alt: DeviceBuf<u16>,
    /// `[max_m, 5120]`
    pub h_norm: DeviceBuf<u16>,
    /// `[max_m, 4]`
    pub pre_mix: DeviceBuf<f32>,
    /// `[max_m, 4]`
    pub post_mix: DeviceBuf<f32>,
    /// `[max_m, 16]`
    pub comb_mix: DeviceBuf<f32>,
    /// `[max_m, 4]`
    pub next_pre_mix: DeviceBuf<f32>,
    /// `[max_m, 4]`
    pub d_init_pre: DeviceBuf<f32>,
    // Graph-colored transient activation views inside `_transient_arena`:
    /// `[strip_m, 5, 5120]` Engram KV projection (Phase 0).
    pub engram_kv_proj: ArenaSlice<u16>,
    /// `[strip_m, 1792]` (Phase 1..3)
    pub qr: ArenaSlice<u16>,
    /// `[strip_m, 32768]` Attention Q (Phase 3..4).
    pub q: ArenaSlice<u16>,
    /// `[max_m, 6, 5120]` FP32 routed W2 partials (Phase 8).
    pub q_or_shared: ArenaSlice<f32>,
    /// `[strip_m, 8192]` (Phase 5)
    pub o_lora: ArenaSlice<u16>,
    /// `[strip_m, 4608]` (Phase 6)
    pub ffn_gate: ArenaSlice<u16>,
    /// `[strip_m, 512]` (Phase 2)
    pub comp_kv_f32: ArenaSlice<f32>,
    /// `[strip_m, 512]` (Phase 2)
    pub comp_sc_f32: ArenaSlice<f32>,
    /// `[strip_m, 512]` (Phase 2 & Phase 9 `DSpark` seeding)
    pub comp_latent: ArenaSlice<u16>,
    /// `[strip_m, 128]` (Phase 2)
    pub idx_k_raw_f32: ArenaSlice<f32>,
    /// `[strip_m, 4096]` (Phase 3)
    pub idx_q_bf16: ArenaSlice<u16>,
    /// `[strip_m, 32]` (Phase 2..3)
    pub idx_w_f32: ArenaSlice<f32>,
    /// Full-width prefill indexer score scratch (64 MiB at `M >= 4096`, Phase 3 — 0 extra HBM!).
    pub idx_score_scratch: ArenaSlice<f32>,
    /// Full-width prefill candidate block scores (8 MiB at `M >= 4096`, Phase 3 — 0 extra HBM!).
    pub cand_block_scores: ArenaSlice<f32>,
    /// Shared expert BF16 output retained through post-FFN reduction for the whole chunk.
    pub sub_out: DeviceBuf<u16>,
    /// `[strip_m, 384]` (Phase 7)
    pub gate_logits: ArenaSlice<f32>,
    /// `[max_m, 6]`
    pub moe_weights: DeviceBuf<f32>,
    /// `[max_m, 6]`
    pub moe_indices: DeviceBuf<i32>,
    /// `[65536]`
    pub moe_group_ws: DeviceBuf<i32>,
    /// `[PREFILL_WIN_RING, 528]` `MXFP8` rolling ring (read by `aux_stream` — kept persistent).
    pub prefill_win_kv: DeviceBuf<u8>,
    /// `[max_m, 640]` (persistent across non-indexer layers)
    pub d_active_topk_idxs: DeviceBuf<i32>,
    /// `[max_m, 2048]` i32 (live L20..L36). Also aliases `dspark_main_hidden` at layers 37..39.
    pub cand_blocks: DeviceBuf<i32>,
    // Adaptive multi-bank HBM cold-expert Copy-Engine staging ring (`cold_stage_banks * cold_stage_per_bank * EXP_STRIDE`)
    /// Grace slab holding cold-expert weights DMA-ed ahead of the strip.
    pub cold_stage_slab: Option<DeviceBuf<u8>>,
    /// Number of `DMA` stage banks inside `cold_stage_slab`.
    pub cold_stage_banks: usize,
    /// Byties each `DMA` stage bank holds.
    pub cold_stage_per_bank: usize,
    /// Event signalled once the per-strip expert routes are avaiable on the devic.
    pub ev_routes_ready: CudaEvent,
    /// One event per stage bank, signalled when its `H2D` `DMA` completes.
    pub ev_stage_dma_done: Vec<CudaEvent>,
    /// One event per stage bank, signalled when its compute finished.
    pub ev_stage_comp_done: Vec<CudaEvent>,
    /// Monotonic cross-layer & cross-chunk cold-stage ring cursor + per-bank armed flags
    /// (verified by `specs/Gb300Engine.tla`: prevents L+1 `swap_stream` overwriting L's bank).
    pub stage_bank_cursor: AtomicUsize,
    /// Per-bank flags marking a stage bank as in use by an in-flight strip.
    pub stage_bank_used: Vec<AtomicBool>,
    // Grace UVA pinned staging (0 HBM! 2-bank ping-pong removes inter-chunk stream.sync stalls!)
    /// `[1 + 3 * 384]` ATS cold-expert tile metadata
    pub d_cold_meta_uva: UvaPinnedBuf<i32>,
    /// `[512]` (all zeros)
    pub d_zero_slots: UvaPinnedBuf<i32>,
    /// Double-buffered Grace UVA pinned input bank for zero-bubble pipelined large-chunk prefill (0 HBM).
    pub input_banks: [PrefillInputBank; 2],
    /// Index of the input bank the next prefill writes.
    pub input_bank_idx: usize,
    /// Engram gathers prefetched ahead of the strip.
    pub prefetched_engram: Option<PrefetchedEngram>,
    /// Per-chunk HBM + Grace-UVA state slots for layer-major multi-chunk prefill groups (`0` or `2..=4`).
    pub group_slots: Vec<PrefillGroupSlot>,
    /// `HBM3e` bytys the prefill scratch occupies.
    pub approx_hbm_bytes: usize,
}

/// Per-chunk activation + routing state for one member of a layer-major multi-chunk prefill group.
///
/// Uses `~522 MiB` `HBM3e` at `max_m = 8192` (`hc_buf` 320 MiB + `ffn_acc` 160 MiB + `moe_a_fp8`
/// 41.25 MiB + `1.2 MiB` `mixes/routes/group_ws`) so inter-chunk activation C2C traffic is ZERO,
/// while cold-expert metadata, token/Engram inputs, and multi-decoder-chunk `cand_blocks` live in
/// Grace RAM (0 HBM).
#[derive(Debug)]
pub struct PrefillGroupSlot {
    /// `[max_m, 4, 5120]` BF16 inter-layer `h_a` (and intra-layer post-attn residual `h_b`).
    pub hc_buf: DeviceBuf<u16>,
    /// `[max_m, 5120]` FP32 FFN accumulator (`shared_out + hot_MoE + cold_MoE`, 6x smaller than `[M, 6, D]`).
    pub ffn_acc: DeviceBuf<f32>,
    /// `[max_m * (5120 + 160) / 2]` U16 view of quantized MXFP8 `h_norm` + scale factors for cold W13.
    pub moe_a_fp8: DeviceBuf<u16>,
    /// `[max_m, 6]` FP32 router weights for cold W13.
    pub moe_weights: DeviceBuf<f32>,
    /// `[65536]` I32 tile schedule for cold W13/W2.
    pub moe_group_ws: DeviceBuf<i32>,
    /// `[max_m, 4]` FP32 `pre_mix` carried across layers.
    pub pre_mix: DeviceBuf<f32>,
    /// `[max_m, 4]` FP32 `post_mix` for post-FFN HC combine.
    pub post_mix: DeviceBuf<f32>,
    /// `[max_m, 16]` FP32 `comb_mix` for post-FFN HC combine.
    pub comb_mix: DeviceBuf<f32>,
    /// `[max_m, SLIDING_WINDOW + INDEX_TOPK]` I32 active sparse attention `topk_idxs` carried across
    /// non-indexer compressed layers (`3..7`, `9..13`, `15..19`, `21..23`, `25..27`, `29..31`, `33..35`, `37..39`).
    pub d_active_topk_idxs: DeviceBuf<i32>,
    /// `[1 + 3 * 384]` ATS-pinned cold-expert tile metadata (Grace RAM, 0 HBM).
    pub cold_meta_uva: UvaPinnedBuf<i32>,
    /// Token/pos/slot + Engram gather bank (Grace RAM, 0 HBM).
    pub input_bank: PrefillInputBank,
    /// Demand-paged Grace-UVA `cand_blocks` (Node 0, 0 HBM; only touched if >=2 decoder chunks in one group).
    pub cand_blocks_uva: UvaAtsBuf<i32>,
}

impl PrefillGroupSlot {
    fn per_slot_hbm_bytes(max_m: usize) -> usize {
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let hc_bytes = max_m * hc * d * 2;
        let ffn_acc_bytes = max_m * d * 4;
        let moe_a_bytes = max_m * (d + (d >> 5));
        let weights_bytes = max_m * ds41::NUM_EXPERTS_PER_TOK * 4;
        let group_ws_bytes = 65_536 * 4;
        let mixes_bytes = max_m * (hc + hc + hc * hc) * 4;
        let topk_bytes = max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) * 4;
        hc_bytes + ffn_acc_bytes + moe_a_bytes + weights_bytes + group_ws_bytes + mixes_bytes + topk_bytes
    }

    fn alloc(max_m: usize) -> Result<Self> {
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let mut cold_meta_uva = UvaPinnedBuf::<i32>::alloc(1 + 3 * ds41::N_ROUTED_EXPERTS)?;
        cold_meta_uva.as_mut_slice().fill(0);
        let cand_elems = max_m * ds41::CANDIDATE_TOPK_BLOCKS;
        let cand_blocks_uva = UvaAtsBuf::<i32>::alloc(cand_elems)?;
        let _ = cand_blocks_uva.bind_range_node0(0, cand_elems);
        Ok(Self {
            hc_buf: DeviceBuf::alloc(max_m * hc * d)?,
            ffn_acc: DeviceBuf::alloc(max_m * d)?,
            moe_a_fp8: DeviceBuf::alloc((max_m * (d + (d >> 5))).div_ceil(2))?,
            moe_weights: DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?,
            moe_group_ws: DeviceBuf::alloc(65_536)?,
            pre_mix: DeviceBuf::alloc(max_m * hc)?,
            post_mix: DeviceBuf::alloc(max_m * hc)?,
            comb_mix: DeviceBuf::alloc(max_m * hc * hc)?,
            d_active_topk_idxs: DeviceBuf::alloc(max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?,
            cold_meta_uva,
            input_bank: PrefillInputBank::alloc(max_m)?,
            cand_blocks_uva,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Engram gathers prefetched for one input bank ahead of the prefill strip.
pub struct PrefetchedEngram {
    /// Index of the input bank the prefetch ran for.
    pub bank_idx: usize,
    /// Sequence slot the prefetched tokens belong to.
    pub seq_slot: i32,
    /// Promt position the prefetched token range starts at.
    pub start_pos: usize,
    /// Number of tokens in the prefetched range.
    pub len: usize,
    /// Engram history the prefetch was computed against.
    pub init_hist: [i64; 3],
    /// Hash of the prefetched token range, used to validate the reuse.
    pub tokens_hash: u64,
}

#[inline]
fn hash_prefill_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in tokens {
        h ^= u64::from(t);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

impl PrefillScratch {
    /// BF16 attention Q view inside the colored transient arena.
    fn q_bf16_ptr(&self) -> *mut u16 {
        self.q.as_ptr().cast_mut()
    }

    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    /// Allocates the prefill scratch: strip activations, the double-buffered input staging, the
    /// cold-expert `DMA` stage banks and their event pairs.
    ///
    /// # Errors
    ///
    /// Fails when `max_m` leaves `1..=PREFILL_MAX_M`, and propagates the `HBM3e` allocator error of
    /// any buffer that cannot be sized.
    pub fn alloc(max_m: usize, stream: &CudaStream) -> Result<Self> {
        ensure!(
            max_m > 0 && max_m <= PREFILL_MAX_M,
            "PrefillScratch::alloc max_m ({max_m}) must be in 1..={PREFILL_MAX_M}"
        );
        let strip_m = max_m.min(PREFILL_ATTN_STRIP_M);
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;

        let (arena_plan, pidx) =
            plan_prefill_arena(max_m, strip_m, GB300_ACTUAL_MAX_CONTEXT_TOKENS)?;

        // Verify non-overlapping alias capacities at allocation time.
        let hc_elems = max_m * hc * d;
        let moe_alias_elems = max_m * d + max_m * ds41::NUM_EXPERTS_PER_TOK * inter;
        ensure!(
            moe_alias_elems <= hc_elems,
            "h_hc alias overflow: moe_alias_elems={moe_alias_elems} > hc_elems={hc_elems}"
        );
        let cand_bytes = max_m * ds41::CANDIDATE_TOPK_BLOCKS * std::mem::size_of::<i32>();
        let dspark_hidden_bytes = PREFILL_DSPARK_TAIL_M.min(max_m) * 3 * d * std::mem::size_of::<u16>();
        let cand_elems = cand_bytes.max(dspark_hidden_bytes).div_ceil(std::mem::size_of::<i32>());
        let group_ws_elems = 65_536usize;

        let est_act_bytes =
            (hc_elems * 2) * 2
            + max_m * d * 2       // h_norm
            + max_m * d * 2       // sub_out
            + max_m * (4 + 4 + 16 + 4 + 4) * 4
            + arena_plan.total_bytes
            + max_m * ds41::NUM_EXPERTS_PER_TOK * 8
            + group_ws_elems * 4
            + PREFILL_WIN_RING * WIN_KV_BYTES
            + max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK) * 4
            + cand_elems * 4;

        // Pre-check free HBM before allocating large M (> 4096) so we strictly preserve
        // >= PREFILL_HBM_RESERVE_BYTES (384 MiB) + at least 2 full 4-expert Copy-Engine staging banks!
        if max_m > 4096 {
            let mut free_pre = 0usize;
            let mut total_pre = 0usize;
            // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
            let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_pre, &raw mut total_pre) };
            let min_stage = 2 * PREFILL_STAGE_MAX_PER_BANK * EXP_STRIDE;
            let need = est_act_bytes + min_stage + PREFILL_HBM_RESERVE_BYTES;
            ensure!(
                free_pre >= need,
                "PrefillScratch max_m={max_m} requires {:.1} MiB (act={:.1} + 2x4 stage={:.1} + reserve=384) > free {:.1} MiB",
                size_f64(need) / (1024.0 * 1024.0),
                size_f64(est_act_bytes) / (1024.0 * 1024.0),
                size_f64(min_stage) / (1024.0 * 1024.0),
                size_f64(free_pre) / (1024.0 * 1024.0),
            );
        }

        let mut d_init_pre = DeviceBuf::<f32>::alloc(max_m * hc)?;
        let mut init_pre = Vec::with_capacity(max_m * hc);
        for _ in 0..max_m {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
        }
        d_init_pre.copy_from_host(&init_pre, stream)?;

        let mut d_zero_slots = UvaPinnedBuf::<i32>::alloc(strip_m)?;
        d_zero_slots.as_mut_slice().fill(0);
        let mut d_cold_meta_uva = UvaPinnedBuf::<i32>::alloc(1 + 3 * ds41::N_ROUTED_EXPERTS)?;
        d_cold_meta_uva.as_mut_slice().fill(0);

        let transient_arena = DeviceBuf::<u8>::alloc(arena_plan.total_bytes)?;
        let engram_kv_proj = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.engram_kv_proj),
            strip_m * (hc + 1) * d,
        )?;
        let qr = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.qr),
            strip_m * (ds41::Q_LORA_RANK + ds41::HEAD_DIM),
        )?;
        let q = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.q),
            pidx.q_bf16_elems,
        )?;
        let q_or_shared = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.moe_w2_partials),
            pidx.moe_w2_partials_elems,
        )?;
        let o_lora = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.o_lora),
            strip_m * o_dim,
        )?;
        let ffn_gate = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.ffn_gate),
            strip_m * inter * 2,
        )?;
        let comp_kv_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.comp_kv_f32),
            strip_m * ds41::HEAD_DIM,
        )?;
        let comp_sc_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.comp_sc_f32),
            strip_m * ds41::HEAD_DIM,
        )?;
        let comp_latent = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.comp_latent),
            strip_m * ds41::HEAD_DIM,
        )?;
        let idx_k_raw_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.idx_k_raw_f32),
            strip_m * ds41::INDEX_HEAD_DIM,
        )?;
        let idx_q_bf16 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.idx_q_bf16),
            strip_m * ds41::INDEX_N_HEADS * ds41::INDEX_HEAD_DIM,
        )?;
        let idx_w_f32 = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.idx_w_f32),
            strip_m * ds41::INDEX_N_HEADS,
        )?;
        let idx_score_scratch = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.idx_score_scratch),
            pidx.idx_score_elems,
        )?;
        let cand_block_scores = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.cand_block_scores),
            pidx.cand_block_scores_elems,
        )?;
        let gate_logits = ArenaSlice::from_arena(
            &transient_arena,
            arena_plan.offset(pidx.gate_logits),
            strip_m * ds41::N_ROUTED_EXPERTS,
        )?;

        let h_hc = DeviceBuf::alloc(hc_elems)?;
        let h_hc_alt = DeviceBuf::alloc(hc_elems)?;
        let h_norm = DeviceBuf::alloc(max_m * d)?;
        let pre_mix = DeviceBuf::alloc(max_m * hc)?;
        let post_mix = DeviceBuf::alloc(max_m * hc)?;
        let comb_mix = DeviceBuf::alloc(max_m * hc * hc)?;
        let next_pre_mix = DeviceBuf::alloc(max_m * hc)?;
        let sub_out = DeviceBuf::alloc(max_m * d)?;
        let moe_weights = DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?;
        let moe_indices = DeviceBuf::alloc(max_m * ds41::NUM_EXPERTS_PER_TOK)?;
        let moe_group_ws = DeviceBuf::alloc(group_ws_elems)?;
        let prefill_win_kv = DeviceBuf::alloc(PREFILL_WIN_RING * WIN_KV_BYTES)?;
        let d_active_topk_idxs = DeviceBuf::alloc(max_m * (ds41::SLIDING_WINDOW + ds41::INDEX_TOPK))?;
        let cand_blocks = DeviceBuf::alloc(cand_elems)?;

        // Adaptive multi-bank HBM cold-expert Copy-Engine staging ring:
        // Query live free HBM, strictly keep PREFILL_HBM_RESERVE_BYTES (384 MiB) free, and size
        // 2..=12 ring banks of 4 experts each so swap_stream stays saturated across the full HBM MoE phase!
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        let avail_stage = free_b.saturating_sub(PREFILL_HBM_RESERVE_BYTES);
        let mut cold_stage_slab = None;
        let mut cold_stage_banks = 0usize;
        let mut cold_stage_per_bank = 0usize;

        let bank8_bytes = PREFILL_STAGE_MAX_PER_BANK * EXP_STRIDE;
        let target_banks8 = (avail_stage / bank8_bytes).min(PREFILL_STAGE_MAX_BANKS);
        if target_banks8 >= 2 {
            for nb in (2..=target_banks8).rev() {
                if let Ok(buf) = DeviceBuf::<u8>::alloc(nb * bank8_bytes) {
                    cold_stage_slab = Some(buf);
                    cold_stage_banks = nb;
                    cold_stage_per_bank = PREFILL_STAGE_MAX_PER_BANK;
                    break;
                }
            }
        }
        if cold_stage_slab.is_none() {
            for &per_bank in &[8usize, 4usize, 2usize, 1usize] {
                let bytes = 2 * per_bank * EXP_STRIDE;
                if bytes <= avail_stage
                    && let Ok(buf) = DeviceBuf::<u8>::alloc(bytes) {
                        cold_stage_slab = Some(buf);
                        cold_stage_banks = 2;
                        cold_stage_per_bank = per_bank;
                        break;
                    }
            }
        }

        let mut ev_stage_dma_done = Vec::with_capacity(cold_stage_banks);
        let mut ev_stage_comp_done = Vec::with_capacity(cold_stage_banks);
        for _ in 0..cold_stage_banks {
            ev_stage_dma_done.push(CudaEvent::new()?);
            ev_stage_comp_done.push(CudaEvent::new()?);
        }

        // HBM-headroom-aware allocation of layer-major multi-chunk group slots (0 or 2..=4).
        // Always preserves >= PREFILL_GROUP_HBM_RESERVE_BYTES (2.0 GiB) free on NUMA Node 1.
        let per_group_slot_bytes = PrefillGroupSlot::per_slot_hbm_bytes(max_m);
        let mut free_g = 0usize;
        let mut total_g = 0usize;
        // SAFETY: querying CUDA memory info into stack locals.
        let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_g, &raw mut total_g) };
        let target_group_slots = choose_prefill_group_capacity(free_g, per_group_slot_bytes);
        let mut group_slots = Vec::with_capacity(target_group_slots);
        if target_group_slots >= 2 {
            for _ in 0..target_group_slots {
                match PrefillGroupSlot::alloc(max_m) {
                    Ok(slot) => group_slots.push(slot),
                    Err(_) => break,
                }
            }
            if group_slots.len() < 2 {
                group_slots.clear();
            }
        }

        let approx_hbm_bytes = est_act_bytes
            + cold_stage_banks * cold_stage_per_bank * EXP_STRIDE
            + group_slots.len() * per_group_slot_bytes;

        Ok(Self {
            max_m,
            strip_m,
            _transient_arena: transient_arena,
            arena_plan,
            h_hc,
            h_hc_alt,
            h_norm,
            pre_mix,
            post_mix,
            comb_mix,
            next_pre_mix,
            d_init_pre,
            engram_kv_proj,
            qr,
            q,
            q_or_shared,
            o_lora,
            ffn_gate,
            comp_kv_f32,
            comp_sc_f32,
            comp_latent,
            idx_k_raw_f32,
            idx_q_bf16,
            idx_w_f32,
            idx_score_scratch,
            cand_block_scores,
            sub_out,
            gate_logits,
            moe_weights,
            moe_indices,
            moe_group_ws,
            prefill_win_kv,
            d_active_topk_idxs,
            cand_blocks,
            cold_stage_slab,
            cold_stage_banks,
            cold_stage_per_bank,
            ev_routes_ready: CudaEvent::new()?,
            ev_stage_dma_done,
            ev_stage_comp_done,
            stage_bank_cursor: AtomicUsize::new(0),
            stage_bank_used: (0..cold_stage_banks)
                .map(|_| AtomicBool::new(false))
                .collect(),
            d_cold_meta_uva,
            d_zero_slots,
            input_banks: [PrefillInputBank::alloc(max_m)?, PrefillInputBank::alloc(max_m)?],
            input_bank_idx: 0,
            prefetched_engram: None,
            group_slots,
            approx_hbm_bytes,
        })
    }

    #[inline]
    /// Borrows the `[M, 5120]` `f16` view of `h_hc` that the `MoE` up projection reads.
    pub fn moe_a_f16_ptr(&self) -> *mut u16 {
        self.h_hc.as_ptr().cast_mut()
    }

    #[inline]
    /// Borrows the `[M, 5120]` `f16` activation view that fits behind `h_hc` in the same slab.
    pub fn moe_act_f16_ptr(&self) -> *mut u16 {
        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
        unsafe { self.h_hc.as_ptr().cast_mut().add(self.max_m * ds41::HIDDEN_SIZE) }
    }

    #[inline]
    /// Borrows the `[512, 3, 5120]` BF16 `DSpark` main-hidden view that aliases `cand_blocks`.
    pub fn dspark_main_hidden_ptr(&self) -> *mut u16 {
        self.cand_blocks.as_ptr().cast::<u16>().cast_mut()
    }
}

/// Compute compact `(score_stride, cand_block_stride, batch_tokens)` so large-chunk prefill strips
/// pack up to full `sub_m` (512) tokens into the existing `idx_score_scratch` (64 MiB) and
/// `cand_block_scores` (8 MiB) with zero extra `HBM3e`, while scaling down cleanly to 16 at 1M context.
pub(crate) fn prefill_indexer_compact_plan(
    max_pos_in_strip: usize,
    sub_m: usize,
    compress_ratio: usize,
    max_comp_len: usize,
    cand_mode: i32,
    score_scratch_elems: usize,
    cand_block_scores_elems: usize,
) -> (usize, usize, usize) {
    let comp_needed = ((max_pos_in_strip + 1) / compress_ratio.max(1))
        .min(max_comp_len)
        .max(1);
    let cand_span = ds41::CANDIDATE_TOPK_BLOCKS * ds41::CANDIDATE_BLOCK_SIZE;
    // Up to 40k compressed len, keep score_stride = comp_needed even in cand_mode == 2 so
    // native Blackwell tcgen05 M=128xN=256 shared-K scoring (3.85x faster than scattered
    // per-token candidate reads!) runs across 8 tokens/CTA while Stage 2 filters exact
    // candidate blocks; above 40k (incl. 64k..1M), cap to cand_span for O(1) scaling.
    let raw_score_stride = if cand_mode == 2 && comp_needed > 40_960 {
        cand_span
    } else {
        comp_needed
    };
    let score_stride = raw_score_stride
        .next_multiple_of(16)
        .min(max_comp_len.max(16));
    let raw_cand_stride = comp_needed.div_ceil(ds41::CANDIDATE_BLOCK_SIZE).max(1);
    let max_cand_blocks = max_comp_len.div_ceil(ds41::CANDIDATE_BLOCK_SIZE).max(1);
    let cand_block_stride = raw_cand_stride
        .next_multiple_of(16)
        .min(max_cand_blocks.max(16));

    let cap_scores = (score_scratch_elems / score_stride).max(1);
    let cap_cands = if cand_mode == 1 {
        (cand_block_scores_elems / cand_block_stride).max(1)
    } else {
        usize::MAX
    };
    let raw_batch = sub_m.min(cap_scores).min(cap_cands).max(1);
    let batch = if raw_batch == sub_m || raw_batch < 16 {
        raw_batch
    } else {
        raw_batch & !15
    };
    (score_stride, cand_block_stride, batch)
}

/// Decompose a count `rem` into power-of-2 strips capped at `cap` (matching pre-warmed cuBLASLt sizes).
#[cfg(test)]
#[inline]
pub(crate) fn prefill_strip_pow2(rem: usize, cap: usize) -> usize {
    let c = rem.min(cap);
    if c == 0 {
        return 0;
    }
    1usize << (usize::BITS - 1 - c.leading_zeros())
}

/// Compute which 128-token `WindowBlock` indices complete during a prefill chunk `[start_pos .. start_pos + k)`
/// strictly before `prompt_len` (matching `capture_prefill_window_block` semantics).
pub(crate) fn prefill_completed_window_blocks(
    existing_blocks: usize,
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    max_blocks: usize,
) -> Vec<usize> {
    let end_pos = start_pos.saturating_add(k);
    let mut blocks = Vec::new();
    let mut b_idx = existing_blocks;
    while b_idx < max_blocks {
        let b_end = (b_idx + 1) * PREFIX_WIN_BLOCK;
        let b_start = b_idx * PREFIX_WIN_BLOCK;
        if b_end > end_pos || b_end >= prompt_len {
            break;
        }
        // Only capture if all tokens in `[b_start .. b_end)` are available in `prefill_win_kv`
        // (either copied from the prior 128-token sliding window or computed in this chunk).
        if b_start < start_pos.saturating_sub(ds41::SLIDING_WINDOW) {
            break;
        }
        blocks.push(b_idx);
        b_idx += 1;
    }
    blocks
}

/// Determine whether a large-chunk prefill step `[start_pos .. start_pos + k)` needs `DSpark` KV seeding.
/// Needed when capturing 128-token prefix blocks (`mtp_window_kv`), when approaching `prompt_len`
/// (within `WINDOW_RING_CAP = 256` tokens), when approaching a shared-prefix `target`, or on final chunk.
#[cfg(test)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the two flags are consumed as one seed-reuse condition at the call site; an enum would add a conversion at every caller without removing the branch"
)]
pub(crate) fn prefill_needs_dspark_seed(    start_pos: usize,
    k: usize,
    prompt_len: usize,
    target: Option<usize>,
    is_final: bool,
    has_pending_blocks: bool,
) -> bool {
    if is_final || has_pending_blocks {
        return true;
    }
    let end_pos = start_pos.saturating_add(k);
    if end_pos.saturating_add(WINDOW_RING_CAP) >= prompt_len {
        return true;
    }
    if let Some(t) = target
        && end_pos.saturating_add(WINDOW_RING_CAP) >= t {
            return true;
        }
    false
}

/// One `DSpark`-5 MTP draft transformer layer (`mtp.{0,1,2}`: dense weights + top-80 hot `MXFP4` experts in `HBM3e`, 48 cold in Grace UVA).
#[derive(Debug)]
pub struct DsparkLayerWeights {
    /// PRe-norm `BF16` weight `[5120]` of the attention branch.
    pub attn_norm: DeviceBuf<u16>,
    /// PRe-norm `BF16` weight `[5120]` of the routed-FFN branch.
    pub ffn_norm: DeviceBuf<u16>,
    /// Hyper-conection mix funtion `F32` of the attention branch.
    pub hc_attn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the attention branch.
    pub hc_attn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the attention branch.
    pub hc_attn_base: DeviceBuf<f32>,
    /// Hyper-conection mix funtion `F32` of the routed-FFN branch.
    pub hc_ffn_fn: DeviceBuf<f32>,
    /// Hyper-conection mix scale `F32` of the routed-FFN branch.
    pub hc_ffn_scale: DeviceBuf<f32>,
    /// Hyper-conection mix base `F32` of the routed-FFN branch.
    pub hc_ffn_base: DeviceBuf<f32>,
    /// Up projection of the QKV attention branch (`FP8`).
    pub wq_a_kv: Fp8Weight,
    /// Key/value projection of the attention branch (`FP8`).
    pub wkv: Fp8Weight,
    /// QKV `QK`-norm `BF16` weight `[5120]`.
    pub q_norm: DeviceBuf<u16>,
    /// Down projection of the QKV attention branch (`FP8`).
    pub wq_b: Fp8Weight,
    /// KV-norm `BF16` weight `[512]`.
    pub kv_norm: DeviceBuf<u16>,
    /// PRe-computed attention sink logits `F32` `[64]`.
    pub attn_sink: DeviceBuf<f32>,
    /// Up projection of the attention output branch (`FP8`).
    pub wo_a: Fp8Weight,
    /// Down projection of the attention output branch (`FP8`).
    pub wo_b: Fp8Weight,
    /// Routor gate `BF16` weight `[128, 5120]`.
    pub gate_weight: DeviceBuf<u16>,
    /// Routor gate `F32` bias `[128]`.
    pub gate_bias: DeviceBuf<f32>,
    /// Fused gate/up projection of the shared expert (`FP8`).
    pub shared_w13: Fp8Weight,
    /// Down projection of the shared expert (`FP8`).
    pub shared_w2: Fp8Weight,
    /// One contiguous `HBM3e` slab holding the hot routed MTP experts of this layer.
    pub hbm_expert_slab: Option<DeviceBuf<u8>>,
    /// One contiguous Grace-`UVa` slab holding the cold routed MTP experts of this layer.
    pub uva_expert_slab: Option<UvaPinnedBuf<u8>>,
    /// Expert pointer indirection patched per step by `ds_patch_expert_tables`.
    pub expert_ptr_table: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
}

/// Drafter used by the most recent speculative decode step (for trace telemetry).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LastDecodeDrafter {
    PlainOrDspark,
    CpuPld,
}

/// Returns `true` when Layer 39 overlaps `DSpark`-5 sliding-window KV seeding on `aux_stream`
/// behind `lm_head` for a decode/verify step of `b` total tokens (`1..=16`).
#[inline]
#[must_use]
pub const fn batch_size_overlaps_dspark_seed(b: usize) -> bool {
    b >= 1 && b <= 16
}

/// Computes the post-step `slot_dspark_synced` invariant after a decode or verify step of
/// `step_batch_tokens` total tokens.
///
/// - A previously synced slot (`DsparkAvailability::Ready`) stays synced iff Layer 39 overlapped
///   `dspark_seed_kv` for `step_batch_tokens` (`1..=16`), keeping `DSpark`'s 3-layer sliding-window
///   KV exact across PLD -> `DSpark` and plain -> `DSpark` transitions.
/// - An unsynced slot (`DsparkAvailability::Unavailable`) NEVER flips to `true` from a single
///   decode/PLD step (the full 128-token sliding window must be seeded during prefill/restore).
#[inline]
#[must_use]
pub const fn update_dspark_sync_after_step(
    prev: crate::dspark_control::DsparkAvailability,
    step_batch_tokens: usize,
) -> bool {
    matches!(prev, crate::dspark_control::DsparkAvailability::Ready)
        && batch_size_overlaps_dspark_seed(step_batch_tokens)
}

/// Exact per-slot contiguous trailing `DSpark` sliding-window KV coverage (`0..=WINDOW_RING_CAP`).
///
/// Tracks how many contiguous trailing positions `[pos - seeded_len .. pos)` are currently valid
/// in `dsp.window_kv[slot]`, so partial-prefix resumptions, dynamic `shared_target` changes,
/// `WindowBlock` captures (`PREFIX_WIN_BLOCK = 128`), tail-ring snapshots (`WINDOW_RING_CAP = 256`),
/// and `k = 0` plain-fallback decode steps never save or read unseeded drafter KV rows.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DsparkSlotWindowState {
    seeded_len: usize,
}

impl DsparkSlotWindowState {
    /// Creates an empty (unseeded) window tracker.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { seeded_len: 0 }
    }

    /// Number of contiguous trailing positions currently valid in `dsp.window_kv[slot]`.
    #[inline]
    #[must_use]
    pub const fn seeded_len(self) -> usize {
        self.seeded_len
    }

    /// Resets the slot's drafter window state when admitting a fresh request.
    #[inline]
    pub fn reset(&mut self) {
        self.seeded_len = 0;
    }

    /// Sets contiguous trailing coverage after `restore_prefix_snapshot`.
    #[inline]
    pub fn on_prefix_restore(&mut self, restored_seeded_len: usize) {
        self.seeded_len = if restored_seeded_len > WINDOW_RING_CAP {
            WINDOW_RING_CAP
        } else {
            restored_seeded_len
        };
    }

    /// Advances contiguous trailing coverage after a prefill chunk of `chunk_len` tokens where the
    /// trailing `seeded_tail_len` tokens (`0..=chunk_len`) were seeded into `dsp.window_kv`.
    #[inline]
    pub fn on_prefill_chunk(&mut self, chunk_len: usize, seeded_tail_len: usize) {
        if seeded_tail_len == 0 {
            self.seeded_len = 0;
        } else if seeded_tail_len >= chunk_len {
            let next = self.seeded_len.saturating_add(chunk_len);
            self.seeded_len = if next > WINDOW_RING_CAP {
                WINDOW_RING_CAP
            } else {
                next
            };
        } else {
            self.seeded_len = if seeded_tail_len > WINDOW_RING_CAP {
                WINDOW_RING_CAP
            } else {
                seeded_tail_len
            };
        }
    }

    /// Updates contiguous trailing coverage after a decode/verify step of `step_batch_tokens`
    /// total tokens that committed `committed_tokens` tokens for this slot.
    ///
    /// When `dspark_loaded == DsparkAvailability::Ready` and
    /// `batch_size_overlaps_dspark_seed(step_batch_tokens)` (`1..=16`), Layer 39 overlapped
    /// `dspark_seed_kv` on `aux_stream` behind `lm_head`, priming every committed token even
    /// across `k = 0` plain fallback and CPU PLD rounds. When `step_batch_tokens > 16` or
    /// `DSpark` is absent, a gap opens at the tail and coverage resets to `0`.
    #[inline]
    pub fn on_decode_step(
        &mut self,
        step_batch_tokens: usize,
        committed_tokens: usize,
        dspark_loaded: crate::dspark_control::DsparkAvailability,
    ) {
        if matches!(dspark_loaded, crate::dspark_control::DsparkAvailability::Ready)
            && batch_size_overlaps_dspark_seed(step_batch_tokens)
        {
            let next = self.seeded_len.saturating_add(committed_tokens);
            self.seeded_len = if next > WINDOW_RING_CAP {
                WINDOW_RING_CAP
            } else {
                next
            };
        } else {
            self.seeded_len = 0;
        }
    }

    /// Returns `true` when `dsp.window_kv[slot]` holds the full `SLIDING_WINDOW` (or full prompt
    /// when `pos < SLIDING_WINDOW`) required for `DSpark` speculative decode at `pos`.
    #[inline]
    #[must_use]
    pub const fn is_decode_ready(self, pos: usize) -> bool {
        let need = if pos < ds41::SLIDING_WINDOW {
            pos
        } else {
            ds41::SLIDING_WINDOW
        };
        pos > 0 && self.seeded_len >= need
    }

    /// Returns `true` when the trailing 128-token `WindowBlock` ending at `end_pos` is completely
    /// seeded in `dsp.window_kv[slot]`.
    #[inline]
    #[must_use]
    pub const fn can_capture_window_block(self, end_pos: usize) -> bool {
        end_pos >= PREFIX_WIN_BLOCK && self.seeded_len >= PREFIX_WIN_BLOCK
    }

    /// Returns `true` when the full 256-slot tail ring (or full prefix when `snap_len < 256`)
    /// is completely seeded in `dsp.window_kv[slot]` for `save_prefix_snapshot`.
    #[inline]
    #[must_use]
    pub const fn can_save_tail_snapshot(self, snap_len: usize) -> bool {
        let need = if snap_len < WINDOW_RING_CAP {
            snap_len
        } else {
            WINDOW_RING_CAP
        };
        snap_len > 0 && self.seeded_len >= need
    }
}

/// Computes how many trailing tokens of a prefill chunk `[start_pos .. start_pos + k)` are
/// seeded into `dsp.window_kv` (single source of truth shared by small/large/group prefill and
/// the scheduler's `DsparkSlotWindowState` tracker).
#[must_use]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the prefill chunk planner inputs so runner and scheduler never drift"
)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "boolean flags mirror the prefill chunk dispatch conditions (is_final, has_dspark, is_large_path, in_warmup)"
)]
pub fn prefill_chunk_dspark_seeded_tail(
    start_pos: usize,
    k: usize,
    prompt_len: usize,
    is_final: bool,
    shared_target: Option<usize>,
    n_layers: usize,
    has_dspark: bool,
    is_large_path: bool,
    strip_m: usize,
    in_warmup: bool,
) -> usize {
    if !has_dspark || k == 0 {
        return 0;
    }
    if !is_large_path {
        let seed_dspark =
            is_final || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target);
        return if seed_dspark { k } else { 0 };
    }
    let yoco = prefill_yoco_decoder_window(
        start_pos,
        k,
        prompt_len,
        is_final,
        shared_target,
        n_layers,
    );
    let encoder_only = yoco.active_layers <= ENC_SWA_LAYERS && n_layers > ENC_SWA_LAYERS;
    let need_dspark = !encoder_only
        && (in_warmup
            || is_final
            || prefill_chunk_needs_dspark_seed(start_pos, k, prompt_len, shared_target));
    if !need_dspark {
        return 0;
    }
    let dspark_cap = if yoco.dec_k > 0 { yoco.dec_k } else { k };
    dspark_cap.min(PREFILL_DSPARK_TAIL_M.min(strip_m))
}

/// Input descriptor for one sequence participating in `DSpark` or CPU PLD decode (`B = 1..=8`).
#[derive(Debug)]
pub struct DsparkBatchItem {
    /// Sequence slot the row decodes for.
    pub seq_slot: i32,
    /// Absolute prompt position of the row's current token.
    pub pos: usize,
    /// Current token of the row.
    pub tok_cur: u32,
    /// Engram history snapshot the row's draft runs against.
    pub init_hist: [i64; 3],
    /// Output tokens the row may still emit.
    pub max_emit: usize,
    /// Keeps the row decoding past the end-of-sequence token.
    pub ignore_eos: bool,
    /// Temperature of the row's exact rejection sampling.
    pub temperature: f32,
    /// Top-p cutoff of the row's exact rejection sampling.
    pub top_p: f32,
    /// Per-row random state of the draft sampling.
    pub rng_state: u64,
    /// Optional zero-GPU-cost CPU suffix / prompt-lookup match (greedy streams only).
    pub pld_match: Option<crate::suffix_draft::SuffixMatch>,
}

/// Confidence-scheduled variable-length verification allocator matching `DeepInfer`'s
/// `schedule_mtp_varlen.py::compute_seqlens_q_by_confidence_rates_ref`:
/// - Computes cumulative acceptance probability `cum[s][j] = prod_{t=0..=j} conf_rates[s][t]`
///   for each sequence `s` and draft slot `j in 0..5`.
/// - Assigns up to `total_q - num_seqs` extra verification tokens to the globally highest
///   cumulative probabilities (ties broken by flat index `s * 5 + j` ascending), respecting
///   each sequence's `max_extra_per_seq[s]` cap.
/// - Returns `verify_lens[s] = 1 + extra[s]` (`1..=6`), summing to `<= total_q`.
#[must_use]
pub(crate) fn schedule_dspark_varlen_by_confidence(
    total_q: usize,
    conf_rates: &[[f32; 5]],
    max_extra_per_seq: &[usize],
) -> Vec<usize> {
    let nb = conf_rates.len();
    let mut lens = vec![1usize; nb];
    let extra_budget = total_q.saturating_sub(nb);
    if nb == 0 || extra_budget == 0 {
        return lens;
    }
    let mut cands: Vec<(f32, usize, usize)> = Vec::with_capacity(nb * 5);
    for (s, rates) in conf_rates.iter().enumerate() {
        let cap = max_extra_per_seq.get(s).copied().unwrap_or(5).min(5);
        let mut cum = 1.0f32;
        for (j, &raw_p) in rates.iter().enumerate().take(cap) {
            let p = if raw_p.is_finite() {
                raw_p.clamp(0.0, 1.0)
            } else {
                0.0
            };
            cum *= p;
            cands.push((cum, s * 5 + j, s));
        }
    }
    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
    });
    for &(_, _, s) in cands.iter().take(extra_budget) {
        lens[s] += 1;
    }
    lens
}

/// Maximum concurrent streams drafted together in one batched `DSpark`-5 CUDA graph.
pub const DSPARK_MAX_BATCH_STREAMS: usize = 8;
/// Maximum parallel draft tokens in one batched `DSpark`-5 graph (`8 * 5 = 40`).
pub const DSPARK_MAX_BATCH_TOKENS: usize = DSPARK_MAX_BATCH_STREAMS * ds41::DSPARK_BLOCK_SIZE;

/// Compact `HBM3e` activation scratch (~9.24 MiB) for batched multi-stream `DSpark`-5 drafting
/// up to `DSPARK_MAX_BATCH_TOKENS` (`40 = 8 x 5`), independent of `ScratchBuffers::max_batch` (16).
#[derive(Debug)]
pub struct DsparkBatchScratch {
    /// `[40, 4, 5120]` `BF16`
    pub h_hc: DeviceBuf<u16>,
    /// `[40, 4, 5120]` `BF16`
    pub h_hc_alt: DeviceBuf<u16>,
    /// `[40, 5120]` `BF16`
    pub h_norm: DeviceBuf<u16>,
    /// `[40, 4]` `F32`
    pub pre_mix: DeviceBuf<f32>,
    /// `[40, 4]` `F32`
    pub post_mix: DeviceBuf<f32>,
    /// `[40, 16]` `F32`
    pub comb_mix: DeviceBuf<f32>,
    /// `[40, 4]` `F32`
    pub next_pre_mix: DeviceBuf<f32>,
    /// `[40, 4]` `F32` initialized to `0.25`
    pub d_init_pre: DeviceBuf<f32>,
    /// `[40, 1280]` `BF16`
    pub qr: DeviceBuf<u16>,
    /// `[40, 64 * 512]` `BF16`
    pub q: DeviceBuf<u16>,
    /// `[40, 8192]` `BF16`
    pub o_lora: DeviceBuf<u16>,
    /// `[40, 5120]` `BF16`
    pub sub_out: DeviceBuf<u16>,
    /// `[40, 5120]` `F32` (for `b > 16` `MoE` Tensor-Core path)
    pub sub_out_f32: DeviceBuf<f32>,
    /// `[40, 128]` `F32`
    pub gate_logits: DeviceBuf<f32>,
    /// `[40, 3]` `F32`
    pub moe_weights: DeviceBuf<f32>,
    /// `[40, 3]` `I32`
    pub moe_indices: DeviceBuf<i32>,
    /// `[40, 4608]` `BF16`
    pub ffn_gate: DeviceBuf<u16>,
    /// `[40, 3, 2304]` `BF16`
    pub moe_act: DeviceBuf<u16>,
}

impl DsparkBatchScratch {
    fn alloc(stream: &CudaStream) -> Result<Self> {
        let m = DSPARK_MAX_BATCH_TOKENS;
        let d = ds41::HIDDEN_SIZE;
        let hc = ds41::HC_MULT;
        let q_dim = ds41::NUM_ATTENTION_HEADS * ds41::HEAD_DIM;
        let o_dim = ds41::O_GROUPS * ds41::O_LORA_RANK;
        let inter = ds41::MOE_INTERMEDIATE_SIZE;
        let topk = ds41::DSPARK_NUM_EXPERTS_PER_TOK;
        let init_pre = vec![0.25f32; m * hc];
        let d_init_pre = DeviceBuf::from_slice(&init_pre, stream)?;
        Ok(Self {
            h_hc: DeviceBuf::alloc(m * hc * d)?,
            h_hc_alt: DeviceBuf::alloc(m * hc * d)?,
            h_norm: DeviceBuf::alloc(m * d)?,
            pre_mix: DeviceBuf::alloc(m * hc)?,
            post_mix: DeviceBuf::alloc(m * hc)?,
            comb_mix: DeviceBuf::alloc(m * hc * hc)?,
            next_pre_mix: DeviceBuf::alloc(m * hc)?,
            d_init_pre,
            qr: DeviceBuf::alloc(m * (ds41::Q_LORA_RANK + ds41::HEAD_DIM))?,
            q: DeviceBuf::alloc(m * q_dim)?,
            o_lora: DeviceBuf::alloc(m * o_dim)?,
            sub_out: DeviceBuf::alloc(m * d)?,
            sub_out_f32: DeviceBuf::alloc(m * d)?,
            gate_logits: DeviceBuf::alloc(m * ds41::DSPARK_N_ROUTED_EXPERTS)?,
            moe_weights: DeviceBuf::alloc(m * topk)?,
            moe_indices: DeviceBuf::alloc(m * topk)?,
            ffn_gate: DeviceBuf::alloc(m * inter * 2)?,
            moe_act: DeviceBuf::alloc(m * topk * inter)?,
        })
    }
}

/// Complete DeepSeek-V4.1 `DSpark`-5 (3-layer MTP) native draft engine on GB300 SM103.
#[derive(Debug)]
pub struct DsparkState {
    /// `[5120, 15360]` `FP8`
    pub main_proj: Fp8Weight,
    /// `[5120]` `BF16`
    pub main_norm: DeviceBuf<u16>,
    /// `[5120]` `BF16`
    pub final_norm: DeviceBuf<u16>,
    /// `[129280, 256]` `BF16`
    pub markov_embed: DeviceBuf<u16>,
    /// `[129280, 256]` `BF16`
    pub markov_head: DeviceBuf<u16>,
    /// Optional `mtp.2.confidence_head.proj.weight` (`[5376]` `BF16`) for varlen verification.
    pub confidence_weight: Option<DeviceBuf<u16>>,
    /// Number of `DSpark` routed experts pinned in GB300 `HBM3e` per MTP layer (target `128`).
    pub hbm_experts_per_layer: usize,
    /// Total `DSpark` routed experts per MTP layer (`128`).
    pub total_experts_per_layer: usize,
    /// Per-draft-token acceptance probabilities `[5]` written inside the captured draft graph.
    pub d_confidence: UvaPinnedBuf<f32>,
    /// Batched per-stream acceptance probabilities `[8 * 5]` written inside batched draft graphs.
    pub d_batch_confidence: UvaPinnedBuf<f32>,
    /// 3 MTP layers
    pub layers: Vec<DsparkLayerWeights>,
    /// Compact `HBM3e` activation scratch for batched multi-stream drafting (`nb in 2..=8`, `M <= 40`).
    pub batch_scratch: DsparkBatchScratch,
    /// [`max_batch`, 3 * 5120] `BF16`
    pub main_hidden: DeviceBuf<u16>,
    /// [`max_batch`, 5120] `BF16`
    pub main_x_raw: DeviceBuf<u16>,
    /// [`max_batch`, 5120] `BF16`
    pub main_x: DeviceBuf<u16>,
    /// [`max_batch`, 512] `BF16`
    pub main_kv_raw: DeviceBuf<u16>,
    /// [3, `max_batch`, 256, 528] `MXFP8`
    pub window_kv: DeviceBuf<u8>,
    /// `[40, 288]` `FP4-E4M3` (shared: B=1 uses `[0..5]`, batched uses `[0..nb*5]`)
    pub self_kv: DeviceBuf<u8>,
    /// [`max_batch`]
    pub d_seed_pos: UvaPinnedBuf<i32>,
    /// [`max_batch`]
    pub d_seed_slots: UvaPinnedBuf<i32>,
    /// `[5]`
    pub d_draft_tids: UvaPinnedBuf<u32>,
    /// `[5]`
    pub d_draft_pos: UvaPinnedBuf<i32>,
    /// `[5]`
    pub d_draft_slots: UvaPinnedBuf<i32>,
    /// `[1]`
    pub d_start_pos: UvaPinnedBuf<i32>,
    /// `[40, 128 + 5]` (shared: B=1 uses `[0..5]`, batched uses `[0..nb*5]`)
    pub d_topk_idxs: DeviceBuf<i32>,
    /// `[6]`: `[0]`=`first_tok`, `[1..6]`=draft`[0..5]`
    pub d_out_ids: UvaPinnedBuf<u32>,
    /// `[40]` batched draft input token IDs (Grace UVA, 0 HBM).
    pub d_batch_draft_tids: UvaPinnedBuf<u32>,
    /// `[40]` batched draft position IDs (Grace UVA, 0 HBM).
    pub d_batch_draft_pos: UvaPinnedBuf<i32>,
    /// `[40]` batched draft KV slot IDs (Grace UVA, 0 HBM).
    pub d_batch_draft_slots: UvaPinnedBuf<i32>,
    /// `[8]` per-stream `start_pos` for batched top-k index construction (Grace UVA, 0 HBM).
    pub d_batch_start_pos: UvaPinnedBuf<i32>,
    /// `[8 * 6]` per-stream Markov chain tokens (`[s*6 + 0]` = `first_tok`, `[s*6 + 1..6]` = drafts).
    pub d_batch_out_ids: UvaPinnedBuf<u32>,
    /// `[8]` per-stream temperature for batched probabilistic/mixed drafting (Grace UVA, 0 HBM).
    pub d_batch_prob_temp: UvaPinnedBuf<f32>,
    /// `[8]` per-stream `top_p` for batched probabilistic/mixed drafting (Grace UVA, 0 HBM).
    pub d_batch_prob_top_p: UvaPinnedBuf<f32>,
    /// `[8 * 5]` per-stream uniform RNG draws for batched probabilistic drafting (Grace UVA, 0 HBM).
    pub d_batch_prob_rng_u: UvaPinnedBuf<f32>,
    /// Persistent Markov-augmented draft logits `[5, vocab]` (2.47 MiB HBM) for B=1 rejection sampling.
    pub draft_logits: DeviceBuf<f32>,
    /// Multi-stream batched draft logits `[8 * 5, vocab]` (20.68 MiB HBM) for `B=2..=8`.
    pub draft_logits_batch: DeviceBuf<f32>,
    /// `[8 * 5]`
    pub d_batch_draft_ids: UvaPinnedBuf<u32>,
    /// `[1]`
    pub d_prob_temp: UvaPinnedBuf<f32>,
    /// `[1]`
    pub d_prob_top_p: UvaPinnedBuf<f32>,
    /// `[5]`
    pub d_prob_rng_u: UvaPinnedBuf<f32>,
    /// `[8 * 8]`: per-stream temp, `top_p`, `u_acc[0..5]`, `u_tail`
    pub d_reject_params: UvaPinnedBuf<f32>,
    /// `[8 * 6]`
    pub d_reject_tokens: UvaPinnedBuf<u32>,
    /// `[8]`
    pub d_reject_count: UvaPinnedBuf<u32>,
    /// Greedy draft graph, lauched to propose the normal-path token.
    pub draft_graph: Option<CudaGraphExec>,
    /// Exact non-greedy draft graph, lauched to propose one token.
    pub draft_prob_graph: Option<CudaGraphExec>,
    /// Exact non-greedy draft graph for `k = 3` candidated tokens.
    pub draft_prob_graph_k3: Option<CudaGraphExec>,
    /// Exact non-greedy draft graph for `k = 2` candidated tokens.
    pub draft_prob_graph_k2: Option<CudaGraphExec>,
    /// Exact non-greedy draft graph for `k = 1` candidated token.
    pub draft_prob_graph_k1: Option<CudaGraphExec>,
    /// Batched greedy multi-stream draft graphs keyed by `nb` (`2..=8`).
    pub draft_batch_greedy_graphs: HashMap<usize, CudaGraphExec>,
    /// Batched probabilistic/mixed multi-stream draft graphs keyed by `(nb, k_steps)`.
    pub draft_batch_prob_graphs: HashMap<(usize, usize), CudaGraphExec>,
    /// Dedicated B=6 stochastic verify CUDA Graph: L0..L39 + `lm_head` + fused `ds_dspark_reject_sample_f32`
    /// overlapped with `aux_stream` `DSpark` KV seeding (skips dead `argmax` + eliminates 1 CPU sync + 9 ungraphed launches!).
    pub verify_prob_graph_b6: Option<CudaGraphExec>,
    /// Per-batch-size seed graph that resets the step state before each lauch.
    pub seed_graphs: HashMap<usize, CudaGraphExec>,
}

/// One 128-token block of sliding-window KV (40 backbone + 3 MTP layers) stored in plain Grace RAM.
/// `Arc`-shared across derived `PrefixSnapshot`s so multi-turn conversations never duplicate history,
/// and populated from a pre-allocated 2-bank pinned bounce pool (ZERO per-block `cudaHostAlloc`!).
const PREFIX_WIN_BLOCK: usize = 128; // matches SLIDING_WINDOW (half of WINDOW_RING_CAP = 256)
const MAX_PREFIX_WIN_BLOCKS_PER_SNAP: usize = 1024; // up to 131,072 tokens of partial-prefix reuse (0 HBM, Grace LRU cap)
const MAX_WIN_BOUNCE_SLOTS: usize = PREFILL_MAX_M / PREFIX_WIN_BLOCK; // 64 blocks per M<=8192 chunk
const MAX_MTP_BOUNCE_SLOTS: usize = PREFILL_DSPARK_TAIL_M / PREFIX_WIN_BLOCK; // 4 blocks in trailing 512

#[derive(Debug)]
struct WindowBlock {
    window_kv: Vec<u8>,             // [40, 128, 528] = 2.70 MiB plain Grace RAM (0 cudaHostAlloc!)
    mtp_window_kv: Option<Vec<u8>>, // [3, 128, 528] = 0.20 MiB plain Grace RAM
    approx_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingWinBlock {
    seq_slot: usize,
    block_idx: usize,
    bounce_slot: usize,
    mtp_bounce_slot: Option<usize>,
}

/// One ping-pong bank of pre-allocated pinned Grace UVA bounce buffers for async D2H `WindowBlock` capture.
#[derive(Debug)]
struct WinBlockBounceBank {
    window_kv: UvaPinnedBuf<u8>,     // [MAX_WIN_BOUNCE_SLOTS, n_layers, 128, 528] (~87 MiB Grace RAM)
    mtp_window_kv: UvaPinnedBuf<u8>, // [MAX_MTP_BOUNCE_SLOTS, 3, 128, 528] (~0.8 MiB Grace RAM)
    ready_ev: CudaEvent,
    dma_in_flight: bool,
    pending: Vec<PendingWinBlock>,
}

/// Reusable 2-bank pinned bounce pool allocated ONCE at model load (0 HBM, ~175 MiB Grace RAM).
#[derive(Debug)]
struct WinBlockBouncePool {
    banks: [WinBlockBounceBank; 2],
    next_bank: usize,
    n_layers: usize,
    blk_bytes: usize,
    /// Recycled already-faulted hugepage `window_kv` buffers (capped at 256 blocks ~690 MiB Grace RAM).
    free_win_bufs: Vec<Vec<u8>>,
}

const MAX_RECYCLED_WIN_BUFS: usize = 256;

impl WinBlockBouncePool {
    fn alloc(n_layers: usize) -> Result<Self> {
        let blk_bytes = PREFIX_WIN_BLOCK * WIN_KV_BYTES;
        let max_slots = MAX_PREFILL_GROUP * MAX_WIN_BOUNCE_SLOTS;
        let win_total = max_slots * n_layers * blk_bytes;
        let mtp_total = MAX_MTP_BOUNCE_SLOTS * ds41::NUM_MTP_LAYERS * blk_bytes;
        let make_bank = || -> Result<WinBlockBounceBank> {
            Ok(WinBlockBounceBank {
                window_kv: UvaPinnedBuf::alloc(win_total)?,
                mtp_window_kv: UvaPinnedBuf::alloc(mtp_total)?,
                ready_ev: CudaEvent::new()?,
                dma_in_flight: false,
                pending: Vec::with_capacity(max_slots),
            })
        };
        Ok(Self {
            banks: [make_bank()?, make_bank()?],
            next_bank: 0,
            n_layers,
            blk_bytes,
            free_win_bufs: Vec::with_capacity(MAX_RECYCLED_WIN_BUFS),
        })
    }

    #[inline]
    fn recycle_blocks(&mut self, blocks: impl IntoIterator<Item = Arc<WindowBlock>>) {
        let want_bytes = self.n_layers * self.blk_bytes;
        for blk in blocks {
            if self.free_win_bufs.len() >= MAX_RECYCLED_WIN_BUFS {
                break;
            }
            if let Ok(wb) = Arc::try_unwrap(blk)
                && wb.window_kv.len() == want_bytes
            {
                self.free_win_bufs.push(wb.window_kv);
            }
        }
    }

    fn drain_bank(
        &mut self,
        bank_idx: usize,
        slot_win_blocks: &mut [Vec<Arc<WindowBlock>>],
    ) -> Result<()> {
        let bank = &mut self.banks[bank_idx];
        if bank.dma_in_flight {
            bank.ready_ev.sync()?;
            bank.dma_in_flight = false;
        }
        if bank.pending.is_empty() {
            return Ok(());
        }
        let win_blk_bytes = self.n_layers * self.blk_bytes;
        let mtp_blk_bytes = ds41::NUM_MTP_LAYERS * self.blk_bytes;

        // Track per-slot expected block_idx and allocate/pop destination buffers sequentially on
        // the calling thread (zero mmap_lock contention across threads, 2 MiB THP, zero zero-fill).
        let mut expected_len = [0usize; 64];
        for (i, v) in slot_win_blocks.iter().enumerate() {
            if i < expected_len.len() {
                expected_len[i] = v.len();
            }
        }
        let mut jobs: Vec<(PendingWinBlock, Vec<u8>, Option<Vec<u8>>)> =
            Vec::with_capacity(bank.pending.len());
        for p in bank.pending.drain(..) {
            if p.seq_slot >= slot_win_blocks.len() {
                continue;
            }
            let cur_len = if p.seq_slot < expected_len.len() {
                expected_len[p.seq_slot]
            } else {
                slot_win_blocks[p.seq_slot].len()
            };
            if p.block_idx != cur_len {
                continue;
            }
            if p.seq_slot < expected_len.len() {
                expected_len[p.seq_slot] = cur_len + 1;
            }
            let window_kv = self
                .free_win_bufs
                .pop()
                .unwrap_or_else(|| alloc_u8_uninit_cap_thp(win_blk_bytes));
            let mtp_window_kv = p
                .mtp_bounce_slot
                .map(|_| alloc_u8_uninit_cap_thp(mtp_blk_bytes));
            jobs.push((p, window_kv, mtp_window_kv));
        }

        // Copy all pending WindowBlocks in parallel across all 72 Grace Neoverse-V2 cores!
        let win_sl = bank.window_kv.as_slice();
        let mtp_sl = bank.mtp_window_kv.as_slice();
        if jobs.len() >= 2 {
            jobs.par_iter_mut().for_each(|(p, window_kv, mtp_window_kv)| {
                let w_off = p.bounce_slot * win_blk_bytes;
                fill_u8_vec(window_kv, &win_sl[w_off..w_off + win_blk_bytes]);
                if let (Some(ms), Some(buf)) = (p.mtp_bounce_slot, mtp_window_kv.as_mut()) {
                    let m_off = ms * mtp_blk_bytes;
                    fill_u8_vec(buf, &mtp_sl[m_off..m_off + mtp_blk_bytes]);
                }
            });
        } else if let Some((p, window_kv, mtp_window_kv)) = jobs.first_mut() {
            let w_off = p.bounce_slot * win_blk_bytes;
            fill_u8_vec(window_kv, &win_sl[w_off..w_off + win_blk_bytes]);
            if let (Some(ms), Some(buf)) = (p.mtp_bounce_slot, mtp_window_kv.as_mut()) {
                let m_off = ms * mtp_blk_bytes;
                fill_u8_vec(buf, &mtp_sl[m_off..m_off + mtp_blk_bytes]);
            }
        }

        for (p, window_kv, mtp_window_kv) in jobs {
            let approx_bytes = win_blk_bytes
                + if mtp_window_kv.is_some() {
                    mtp_blk_bytes
                } else {
                    0
                };
            slot_win_blocks[p.seq_slot].push(Arc::new(WindowBlock {
                window_kv,
                mtp_window_kv,
                approx_bytes,
            }));
        }
        Ok(())
    }

    /// Drain both banks in strict chronological order (oldest `next_bank` first, newest `next_bank ^ 1` second).
    fn drain_all(&mut self, slot_win_blocks: &mut [Vec<Arc<WindowBlock>>]) -> Result<()> {
        let oldest = self.next_bank;
        let newest = oldest ^ 1;
        self.drain_bank(oldest, slot_win_blocks)?;
        self.drain_bank(newest, slot_win_blocks)?;
        Ok(())
    }

    fn count_pending_for_slot(&self, seq_slot: usize) -> usize {
        self.banks
            .iter()
            .flat_map(|b| b.pending.iter())
            .filter(|p| p.seq_slot == seq_slot)
            .count()
    }

    fn discard_slot(&mut self, seq_slot: usize) {
        for bank in &mut self.banks {
            bank.pending.retain(|p| p.seq_slot != seq_slot);
        }
    }
}

/// Allocates a `u8` buffer whose `len` bytes are *uninitialised* capacity, backed by 2 MiB
/// transparent hugepages (`MADV_HUGEPAGE`) for buffers >= 2 MiB, eliminating the single-threaded
/// zero-fill and 4 KiB page-fault churn before a full-buffer parallel memcpy.
#[inline]
fn alloc_u8_uninit_cap_thp(len: usize) -> Vec<u8> {
    let v = Vec::with_capacity(len);
    if len >= 2 * 1024 * 1024 {
        unsafe extern "C" {
            fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_HUGEPAGE: i32 = 14;
        let ptr = ptr_usize(v.as_ptr());
        let page_aligned = ptr & !4095usize;
        let adj_len = len + (ptr - page_aligned);
        // SAFETY: the range handed to `madvise` starts page-aligned inside the buffer just
        // allocated and cannot alias other live host state.
        unsafe {
            let _ = madvise(addr_ptr_mut::<core::ffi::c_void>(page_aligned), adj_len, MADV_HUGEPAGE);
        }
    }
    v
}

#[inline]
fn fill_u8_vec(dst: &mut Vec<u8>, src: &[u8]) {
    if dst.is_empty() {
        const PAR_THRESHOLD: usize = 1024 * 1024; // 1 MiB
        const CHUNK: usize = 256 * 1024; // 256 KiB per rayon task
        let spare = &mut dst.spare_capacity_mut()[..src.len()];
        if src.len() < PAR_THRESHOLD {
            spare.write_copy_of_slice(src);
        } else {
            spare
                .par_chunks_mut(CHUNK)
                .zip(src.par_chunks(CHUNK))
                .for_each(|(d, s)| {
                    d.write_copy_of_slice(s);
                });
        }
        // SAFETY: the copy above initialised exactly `src.len()` bytes of the former spare
        // capacity, so `set_len` promotes only initialised bytes.
        unsafe {
            dst.set_len(src.len());
        }
    } else {
        debug_assert_eq!(dst.len(), src.len(), "the buffer lengths and strides must agree");
        par_copy_u8(dst.as_mut_slice(), src);
    }
}

/// Allocates a hugepage-backed `u8` snapshot buffer and fills it from `src` in one step.
#[inline]
fn u8_copy_alloc_thp(src: &[u8]) -> Vec<u8> {
    let mut v = alloc_u8_uninit_cap_thp(src.len());
    fill_u8_vec(&mut v, src);
    v
}

/// 72-core parallel Grace memcpy for large ATS KV buffers (`>= 1 MiB` -> ~400 GB/s, zero CUDA calls).
#[inline]
fn par_copy_u8(dst: &mut [u8], src: &[u8]) {
    const PAR_THRESHOLD: usize = 1024 * 1024; // 1 MiB
    debug_assert_eq!(dst.len(), src.len(), "the buffer lengths and strides must agree");
    if dst.len() < PAR_THRESHOLD {
        dst.copy_from_slice(src);
    } else {
        const CHUNK: usize = 256 * 1024; // 256 KiB per rayon task
        dst.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .for_each(|(d, s)| d.copy_from_slice(s));
    }
}

/// Zero-copy paged Grace-UVA prefix snapshot!
/// `compress_kv` & `index_k` are retained by physical page ID (`kv_pages`) in `ScratchBuffers::paged_kv`
/// with **0 bytes copied** on save/restore and single-page fork-on-write on partial-tail append.
/// `window_kv`, `mtp_window_kv`, and `comp_*_state` transfer through one pre-allocated pinned bounce buffer.
#[derive(Debug)]
struct PrefixSnapshot {
    prefix_tokens: Vec<u32>,
    prefix_images: Vec<crate::image_prefix::ImageSpan>,
    engram_hist: [i64; 3],
    window_kv: Vec<u8>,             // [40, 256, 528] MXFP8
    mtp_window_kv: Option<Vec<u8>>, // [3, 256, 528] MXFP8
    /// 128-token block history covering `[0 .. window_blocks.len() * 128)` for arbitrary partial-prefix reuse!
    window_blocks: Vec<Arc<WindowBlock>>,
    /// Refcounted physical page IDs per KV source (`0..4`) covering `[0 .. ceil(comp_len / 256))`.
    kv_pages: [Vec<u32>; 4],
    comp_kv_state: Vec<Vec<f32>>,   // 3 x [32, 512]
    comp_sc_state: Vec<Vec<f32>>,   // 3 x [32, 512]
    approx_bytes: usize,
    last_used: u64,
    hit_count: u64,
    kind: crate::prefix_policy::PrefixSnapshotKind,
    cache_salt: Option<String>,
}

/// In-flight asynchronous `save_prefix_snapshot` whose `~6.2 MiB` D2H bounce copies
/// (`window_kv` + `mtp_window_kv` + `comp_{kv,sc}_state`) execute on `swap_stream`
/// off the prefill → token-1 critical path.
///
/// Race-freedom & cache-hit invariants:
/// 1. Physical `paged_kv` pages for `[0..comp_len)` are retained (refcount incremented) at
///    launch time so any subsequent write to `seq_slot` triggers fork-on-write on shared pages.
/// 2. Before `self.stream` executes any kernel writing `seq_slot`'s `window_kv` /
///    `mtp_window_kv` / `comp_{kv,sc}_state`, `wait_pending_prefix_save_for_slot` issues a
///    GPU-side `ev_prefix_d2h_done.wait_on(&self.stream)` (zero CPU sync stall!).
/// 3. Before `restore_prefix_snapshot`, before another `save_prefix_snapshot`, and before
///    `reset_slot_prefix_blocks` / `release_idle_slot_kv_if_held`, `flush_pending_prefix_save`
///    deterministically syncs `ev_prefix_d2h_done`, unpacks `prefix_bounce_u8` into Grace RAM,
///    and inserts the `PrefixSnapshot` into `self.prefix_cache` (preserving
///    `PrefixCacheThinking.tla` `NeverMissPriorPromptOnNextTurn`).
#[derive(Debug)]
struct PendingPrefixSave {
    seq_slot: usize,
    prefix_tokens: Vec<u32>,
    prefix_images: Vec<crate::image_prefix::ImageSpan>,
    engram_hist: [i64; 3],
    has_mtp: bool,
    cache_salt: Option<String>,
    kind: crate::prefix_policy::PrefixSnapshotKind,
    win_total: usize,
    mtp_total: usize,
    st_elems: usize,
    base_approx_bytes: usize,
    want_blocks: usize,
    kv_pages: [Vec<u32>; 4],
    /// TRUE once `self.stream` has already issued `ev_prefix_d2h_done.wait_on(&self.stream)`.
    stream_waited: bool,
}

const MAX_PREFIX_SNAPSHOTS: usize = 64;
const MAX_PREFIX_SNAPSHOT_BYTES: usize = 16 * 1024 * 1024 * 1024; // 16 GiB Grace UVA LRU cap

/// Whether a prefill chunk `[cur .. cur + k)` must seed `DSpark`'s 128-token sliding-window KV cache.
///
/// `DSpark` attends only to the trailing `SLIDING_WINDOW` (128) tokens at decode time, while
/// tail-ring partial-prefix snapshots (`WINDOW_RING_CAP = 256`) can restore any strict prefix
/// within the trailing 256 tokens of `plen - 1`. Seeding chunks that overlap
/// `[plen - 257 .. plen)` (or `[target - 256 .. target)` for an explicit shared-prefix snapshot)
/// keeps decode and tail-ring partial-prefix snapshots 100% bit-exact while skipping >98% of
/// redundant `dspark_seed_kv` calls on long prompts.
pub(crate) fn prefill_chunk_needs_dspark_seed(
    cur: usize,
    k: usize,
    plen: usize,
    shared_target: Option<usize>,
) -> bool {
    let end = cur.saturating_add(k);
    if end > plen.saturating_sub(WINDOW_RING_CAP + 1) {
        return true;
    }
    if let Some(t) = shared_target
        && cur < t && end > t.saturating_sub(WINDOW_RING_CAP) {
            return true;
        }
    false
}

/// Whether the entire 128-token `WindowBlock` `[end_pos - 128 .. end_pos)` has valid `DSpark` KV
/// seeded in `dsp.window_kv` (so `capture_prefill_window_block` never copies unseeded state and
/// skips wasted `cudaHostAlloc` + D2H traffic on unseeded blocks).
#[cfg(test)]
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "the flags select the devic path (KV, `DSpark`, or graph variant) for the same stage and are consumed as branch conditions at the call site; an enum would add a conversion at every caller without removing the branch"
)]
pub(crate) fn prefill_block_has_dspark_seed(
    end_pos: usize,
    plen: usize,
    shared_target: Option<usize>,
    cached_tokens: usize,
    slot_dspark_synced: bool,
) -> bool {
    if end_pos < PREFIX_WIN_BLOCK {
        return false;
    }
    let blk_start = end_pos - PREFIX_WIN_BLOCK;
    if blk_start < cached_tokens && !slot_dspark_synced {
        return false;
    }
    if blk_start >= plen.saturating_sub(WINDOW_RING_CAP + 1) {
        return true;
    }
    if let Some(t) = shared_target
        && end_pos <= t && blk_start >= t.saturating_sub(WINDOW_RING_CAP) {
            return true;
        }
    false
}

#[derive(Debug, Clone, Copy)]
enum IdleWarmupTask {
    DsparkSeed(usize),
    DecodeGraph(usize),
    PrefillSmallGraph(usize),
    PrefillLargeStrip(usize),
}

/// Whether an asynchronous `dspark_seed_kv` graph launch is currently in flight on `self.stream`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AsyncDsparkSeedState {
    Idle,
    InFlight,
}

/// Real DeepSeek-V4.1-Flash-1214 runner on NVIDIA GB300 SM103.
#[derive(Debug)]
pub struct Gb300ModelRunner {
    /// Fixed GB300 `ATS` devic handle the runner owns.
    pub device: Gb300Device,
    /// Main `HBM3e`/`UVa` compute stream.
    pub stream: CudaStream,
    /// Auxiliary stream for overlapped work (idle warmup, prefetch).
    pub aux_stream: CudaStream,
    /// Low-priority DMA Copy-Engine stream for zero-stall 2-phase async HBM<->UVA hot-swap promotion.
    pub swap_stream: CudaStream,
    /// Pending Phase-1 async H2D copies: (`layer_id`, `expert_id`, `dest_hbm_slot`, `swap_event_idx`).
    pub pending_swaps: VecDeque<(usize, usize, usize, usize)>,
    /// Per-swap completion events on `swap_stream` for zero-blocking immediate pre-verify commits.
    swap_events: Vec<CudaEvent>,
    swap_ev_cursor: usize,
    /// Pinned 2-bank commit + 1-bank evict patch staging for 1-launch Compute-Engine patching (0 H2D CE blocking!).
    commit_ptr_stage: [UvaPinnedBuf<ffi::DsExpertPtrPatch>; 2],
    commit_mask_stage: [UvaPinnedBuf<ffi::DsMaskPatch>; 2],
    commit_stage_bank: usize,
    evict_ptr_stage: UvaPinnedBuf<ffi::DsExpertPtrPatch>,
    evict_mask_stage: UvaPinnedBuf<ffi::DsMaskPatch>,
    /// Round-robin starting layer for fair cross-layer hot-swap promotion.
    pub swap_layer_cursor: usize,
    /// Deterministic `P(e_{L+1} | e_L)` cross-layer expert transition predictor (Grace RAM, 0 HBM).
    pub(super) expert_predictor: expert_interest::CrossLayerExpertPredictor,
    /// Event that forks the attention branch off `stream`.
    pub ev_fork_attn: CudaEvent,
    /// Event signalled once the attention branch wrote its KV.
    pub ev_join_kv: CudaEvent,
    /// Event signalled once the attention branch re-joined `stream`.
    pub ev_join_attn: CudaEvent,
    /// Event that forks the routed-FFN branch off `stream`.
    pub ev_fork_ffn: CudaEvent,
    /// Event that forks the shared-expert path.
    pub ev_fork_shared: CudaEvent,
    /// Event signalled once the routed-FFN branch re-joined `stream`.
    pub ev_join_ffn: CudaEvent,
    /// Per-step pinned Grace arena for metadata, KV tables and request formatting.
    pub step_arena: PinnedArena,
    /// Embedding table in Grace `UVa` (zero `HBM3e` bytys).
    pub embed_weight: Option<UvaPinnedBuf<u16>>,
    /// Final RMS-norm `BF16` weight `[5120]`.
    pub final_norm: DeviceBuf<u16>,
    /// Output head `BF16` weight `[vocab, 5120]`.
    pub head_weight: Option<DeviceBuf<u16>>,
    /// Optional certified-exact Blackwell MXFP8 progressive `lm_head` (allocated only when live
    /// HBM headroom preserves `>= 2 GiB` reserve).
    pub progressive_lm_head: Option<ProgressiveLmHeadMxfp8>,
    /// Full 1M Compressed `YaRN` `RoPE` (`160k` theta, layers `2..39`)
    pub rope_cos_sin: UvaAtsBuf<f32>,
    /// Full 1M Sliding-window base `RoPE` (10k theta, layers 0..1 & `DSpark`)
    pub rope_cos_sin_sw: UvaAtsBuf<f32>,
    /// All 40 backbone layer weight sets.
    pub layers: Vec<LayerWeights>,
    /// Per-step activations, KV scratch and staging buffers.
    pub scratch: ScratchBuffers,
    /// Dedicated large-chunk (M<=512) reusable prefill scratch (~180 MiB `HBM3e`).
    pub prefill_scratch: Option<PrefillScratch>,
    /// Whole-step captured CUDA Graph per batch size (benchmark path).
    pub graphs: HashMap<usize, CudaGraphExec>,
    /// Whole-step captured CUDA Graph per batch size (full real-KV + Engram + Indexer path!).
    pub real_graphs: HashMap<usize, CudaGraphExec>,
    /// Whole-step captured CUDA Graph per batch size (`1..=16`) using certified-exact MXFP8
    /// progressive `lm_head` for greedy unmasked decode steps (preserves `real_graphs` for
    /// stochastic / masked steps that require full-vocab `scratch.logits`).
    pub real_graphs_prog: HashMap<usize, CudaGraphExec>,
    /// Intermediate-prefill CUDA Graph per chunk size (skips dead Layer 39 post-KV + LM head + argmax).
    pub real_prefill_graphs: HashMap<usize, CudaGraphExec>,
    /// Counter for throttling hot-swap scans during intermediate prefill chunks.
    prefill_swap_tick: u32,
    /// Grace-CPU mmap store + Engram hasher (0 HBM for 189.1 GiB n-gram tables!).
    pub store: Option<Arc<SafetensorsStore>>,
    /// Grace-CPU Engram gather/dequant engine over the 189 GiB mmapped tables.
    pub engram_hasher: Option<Arc<EngramHasher>>,
    /// Cached raw mmap byte views for layers.{1,14}.engram.embed.{weight,scale} (kept alive by `store`).
    engram_table_ptrs: Option<[(usize, usize, usize, usize); 2]>,
    engram_epoch: u32,
    /// Native DeepSeek-V4.1 `DSpark`-5 (3-layer MTP) speculative draft state.
    pub dspark: Option<DsparkState>,
    /// Online monotonic confidence calibrator and cost-aware adaptive `DSpark` / PLD controller.
    dspark_controller: crate::dspark_control::DsparkController,
    /// Drafter used by the most recent `forward_real_dspark_decode_{b1,batch}` step.
    last_decode_drafter: LastDecodeDrafter,
    /// `ViT` + Aligner encoder weights, absent for a text-only checkpoint.
    pub vision: Option<crate::vision::VisionState>,
    /// Bounded LRU Grace-UVA shared-prefix KV cache (0 HBM, ~35us NVLink-C2C restore!).
    prefix_cache: Vec<PrefixSnapshot>,
    prefix_cache_clock: u64,
    /// Per-slot incremental 128-token encoder-only (`0..=20`) window blocks captured during prefill.
    slot_win_blocks: Vec<Vec<Arc<WindowBlock>>>,
    /// Per-slot minimum valid SWA position for encoder layers (`0..=20`, non-zero during Encoder SWA bounded replay).
    slot_enc_min_win_pos: Vec<usize>,
    /// Per-slot minimum valid SWA position for decoder layers (`21..39`, non-zero after encoder-only `WindowBlock` restore).
    slot_dec_min_win_pos: Vec<usize>,
    /// Pre-allocated 2-bank pinned bounce pool for zero-cudaHostAlloc async `WindowBlock` capture (0 HBM).
    win_bounce: Option<WinBlockBouncePool>,
    /// Pre-allocated ~6.2 MiB pinned bounce buffer for zero-cudaHostAlloc `save/restore_prefix_snapshot`
    /// (`window_kv` 5.16 MiB MXFP8 + `mtp_window_kv` 0.39 MiB MXFP8 + `6 x comp_state` 0.38 MiB; 0 HBM).
    prefix_bounce_u8: Option<UvaPinnedBuf<u8>>,
    /// Cross-stream fence: `self.stream` records when `window_kv`/`comp_*_state` are ready for
    /// async `save_prefix_snapshot` D2H on `self.swap_stream`.
    ev_prefix_src_ready: CudaEvent,
    /// Cross-stream fence: `self.swap_stream` records when `prefix_bounce_u8` D2H copies finish.
    ev_prefix_d2h_done: CudaEvent,
    /// In-flight async `save_prefix_snapshot` waiting for CPU `Vec<u8>` finalization off the
    /// prefill → token-1 critical path.
    pending_prefix_save: Option<PendingPrefixSave>,
    /// TRUE when an intermediate (`!is_final`) `forward_real_prefill_large` chunk is still executing
    /// asynchronously on `main_stream`/`swap_stream`; must be flushed before switching lanes to
    /// decode, hot-swap, or prefix snapshot (verified by `specs/Gb300Engine.tla`).
    prefill_async_in_flight: bool,
    /// Tracks whether an asynchronous `dspark_seed_kv` graph launch (from a non-final small
    /// prefill chunk or warmup) has not yet been synchronized on `self.stream`.
    dspark_seed_state: AsyncDsparkSeedState,
    /// Optional lock-free telemetry metrics handle for live flight-recorder & stall watchdog.
    metrics: Option<Arc<EngineMetrics>>,
    /// Loads and runs without touching the hot-expert traffic cache.
    pub is_probe_mode: bool,
    /// Marks the deferred idle graph warmup as in progress.
    pub in_warmup: bool,
    /// Monotonic step clock the hot-swap policy stamps evictions with.
    pub swap_step_clock: u32,
    /// Non-zero when at least one row in `scratch.d_logit_mask` is armed for the next decode step.
    logit_mask_rows: usize,
    /// Deferred post-boot CUDA Graph / cuBLASLt warmup queue drained incrementally on idle ticks.
    idle_warmup_queue: VecDeque<IdleWarmupTask>,
    /// Cumulative observed GPU expert hits `[num_layers][384]` persisted to
    /// `$HOME/.cache/deepseek-scratch/hot-experts-v1.bin` to seed warm-boot residency (Card AR6).
    cumulative_expert_hits: Vec<Vec<u64>>,
    /// Routed experts resident in `HBM3e` after the load-time tiering.
    pub loaded_hbm_experts: usize,
    /// Routed experts resident in Grace `UVa` after the load-time tiering.
    pub loaded_uva_experts: usize,
}

const HOT_EXPERT_CACHE_MAGIC: &[u8; 8] = b"DSHOTEX1";

fn hot_expert_cache_path() -> Option<std::path::PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(
        std::path::PathBuf::from(home)
            .join(".cache")
            .join("deepseek-scratch")
            .join("hot-experts-v1.bin"),
    )
}

fn load_hot_expert_cache(n_layers: usize, n_experts: usize) -> Option<Vec<Vec<u64>>> {
    let path = hot_expert_cache_path()?;
    let bytes = std::fs::read(&path).ok()?;
    let expected_len = 16 + n_layers * n_experts * 8;
    if bytes.len() != expected_len || &bytes[0..8] != HOT_EXPERT_CACHE_MAGIC {
        return None;
    }
    let layers = id_usize(u32::from_le_bytes(bytes[8..12].try_into().ok()?));
    let experts = id_usize(u32::from_le_bytes(bytes[12..16].try_into().ok()?));
    if layers != n_layers || experts != n_experts {
        return None;
    }
    let mut out = vec![vec![0u64; n_experts]; n_layers];
    let mut off = 16usize;
    for row in &mut out {
        for v in row.iter_mut() {
            *v = u64::from_le_bytes(bytes[off..off + 8].try_into().ok()?);
            off += 8;
        }
    }
    Some(out)
}

fn save_hot_expert_cache(counts: &[Vec<u64>]) {
    let Some(path) = hot_expert_cache_path() else {
        return;
    };
    if counts.is_empty() || counts[0].is_empty() {
        return;
    }
    let n_layers = counts.len();
    let n_experts = counts[0].len();
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let mut buf = Vec::with_capacity(16 + n_layers * n_experts * 8);
    buf.extend_from_slice(HOT_EXPERT_CACHE_MAGIC);
    buf.extend_from_slice(&token_u32(n_layers).to_le_bytes());
    buf.extend_from_slice(&token_u32(n_experts).to_le_bytes());
    for row in counts {
        for &v in row {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let tmp = path.with_extension(format!("bin.tmp.{}", std::process::id()));
    if std::fs::write(&tmp, &buf).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}

impl Drop for Gb300ModelRunner {
    fn drop(&mut self) {
        if !self.is_probe_mode
            && self
                .cumulative_expert_hits
                .iter()
                .any(|r| r.iter().any(|&v| v > 0))
        {
            save_hot_expert_cache(&self.cumulative_expert_hits);
        }
    }
}

fn load_u16_hbm(store: &SafetensorsStore, name: &str, stream: &CudaStream) -> Result<DeviceBuf<u16>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[u16] = alined_slice(bytes).with_context(|| format!("BF16 tensor {name}"))?;
    DeviceBuf::from_slice(slice, stream)
}

fn load_u16_uva(store: &SafetensorsStore, name: &str) -> Result<UvaPinnedBuf<u16>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[u16] = alined_slice(bytes).with_context(|| format!("BF16 tensor {name}"))?;
    UvaPinnedBuf::from_slice(slice)
}

fn load_f32_hbm(store: &SafetensorsStore, name: &str, stream: &CudaStream) -> Result<DeviceBuf<f32>> {
    let bytes = store.tensor_bytes(name)?;
    let slice: &[f32] = alined_slice(bytes).with_context(|| format!("f32 tensor {name}"))?;
    DeviceBuf::from_slice(slice, stream)
}

fn load_fp8_hbm(store: &SafetensorsStore, prefix: &str, stream: &CudaStream) -> Result<Fp8Weight> {
    let w_name = format!("{prefix}.weight");
    let s_name = format!("{prefix}.scale");
    let w_meta = store
        .get_meta(&w_name)
        .with_context(|| format!("missing {w_name}"))?;
    let n = w_meta.shape[0];
    let k = w_meta.shape[1];
    let weight = DeviceBuf::from_slice(store.tensor_bytes(&w_name)?, stream)?;
    let scale = DeviceBuf::from_slice(store.tensor_bytes(&s_name)?, stream)?;
    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(count_i32(n), count_i32(k)) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                count_i32(n),
                count_i32(k),
                stream.raw(),
            )
        },
        "swizzle_fp8_scales",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        n,
        k,
    })
}

fn pack_expert_into_slot(store: &SafetensorsStore, ep: &str, dst: &mut [u8]) -> Result<()> {
    let w1 = store.tensor_bytes(&format!("{ep}.w1.weight"))?;
    let s1 = store.tensor_bytes(&format!("{ep}.w1.scale"))?;
    let w2 = store.tensor_bytes(&format!("{ep}.w2.weight"))?;
    let s2 = store.tensor_bytes(&format!("{ep}.w2.scale"))?;
    let w3 = store.tensor_bytes(&format!("{ep}.w3.weight"))?;
    let s3 = store.tensor_bytes(&format!("{ep}.w3.scale"))?;
    dst[EXP_W1_OFF..EXP_W1_OFF + EXP_W1_BYTES].copy_from_slice(w1);
    dst[EXP_W1_SC_OFF..EXP_W1_SC_OFF + EXP_W1_SC_BYTES].copy_from_slice(s1);
    dst[EXP_W2_OFF..EXP_W2_OFF + EXP_W2_BYTES].copy_from_slice(w2);
    dst[EXP_W2_SC_OFF..EXP_W2_SC_OFF + EXP_W2_SC_BYTES].copy_from_slice(s2);
    dst[EXP_W3_OFF..EXP_W3_OFF + EXP_W3_BYTES].copy_from_slice(w3);
    dst[EXP_W3_SC_OFF..EXP_W3_SC_OFF + EXP_W3_SC_BYTES].copy_from_slice(s3);
    Ok(())
}

fn load_stacked_fp8_w13_hbm(
    store: &SafetensorsStore,
    p1: &str,
    p3: &str,
    stream: &CudaStream,
) -> Result<Fp8Weight> {
    let w1_b = store.tensor_bytes(&format!("{p1}.weight"))?;
    let s1_b = store.tensor_bytes(&format!("{p1}.scale"))?;
    let w3_b = store.tensor_bytes(&format!("{p3}.weight"))?;
    let s3_b = store.tensor_bytes(&format!("{p3}.scale"))?;
    let m1 = store.get_meta(&format!("{p1}.weight")).context("stacked fp8 p1")?;
    let m3 = store.get_meta(&format!("{p3}.weight")).context("stacked fp8 p2")?;
    let n = m1.shape[0] + m3.shape[0];
    let k = m1.shape[1];
    let mut w_all = Vec::with_capacity(w1_b.len() + w3_b.len());
    w_all.extend_from_slice(w1_b);
    w_all.extend_from_slice(w3_b);
    let mut s_all = Vec::with_capacity(s1_b.len() + s3_b.len());
    s_all.extend_from_slice(s1_b);
    s_all.extend_from_slice(s3_b);

    let weight = DeviceBuf::from_slice(&w_all, stream)?;
    let scale = DeviceBuf::from_slice(&s_all, stream)?;
    // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
    let sw_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(count_i32(n), count_i32(k)) };
    let mut scale_swizzled = DeviceBuf::<u8>::alloc(sw_bytes)?;
    check_cuda(
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scale.as_ptr(),
                scale_swizzled.as_mut_ptr(),
                count_i32(n),
                count_i32(k),
                stream.raw(),
            )
        },
        "swizzle_shared_w13",
    )?;
    Ok(Fp8Weight {
        weight,
        scale,
        scale_swizzled,
        n,
        k,
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "the slab packer needs the layer id, the HBM/UVA expert split, the stager, the stream and the phase callback in one call site"
)]
fn load_layer_slabs(    store: &SafetensorsStore,
    layer_id: usize,
    max_experts: usize,
    hot_hbm_experts: usize,
    seed_hits: Option<&[u64]>,
    staging: &mut UvaPinnedBuf<u8>,
    stream: &CudaStream,
    on_phase: &mut dyn FnMut(&str),
) -> Result<(LayerWeights, usize, usize)> {
    let p = format!("layers.{layer_id}");
    let hbm_exp = hot_hbm_experts.min(max_experts);
    let uva_exp = max_experts.saturating_sub(hbm_exp);

    on_phase("Ranking experts for HBM / Grace placement");
    // Rank experts for HBM3e placement: prefer observed live-traffic seed counts when cached
    // (J-M-Recipes v26 Card AR6: eliminates cold-boot penalty on request #1), falling back to
    // first-principles extreme-value top-6 quantile score on clean boot!
    let mut ranked_ids: Vec<usize> = (0..max_experts).collect();
    if max_experts == ds41::N_ROUTED_EXPERTS
        && let (Ok(bias_bytes), Ok(w_bytes)) = (
            store.tensor_bytes(&format!("{p}.ffn.gate.bias")),
            store.tensor_bytes(&format!("{p}.ffn.gate.weight")),
        ) {
            let biases: &[f32] = alined_slice(bias_bytes)
                .with_context(|| format!("{p}.ffn.gate.bias"))?;
            let w_u16: &[u16] = alined_slice(w_bytes)
                .with_context(|| format!("{p}.ffn.gate.weight"))?;
            let d = ds41::HIDDEN_SIZE;
            let scores: Vec<f32> = (0..max_experts)
                .into_par_iter()
                .map(|e| {
                    let row = &w_u16[e * d..(e + 1) * d];
                    let mut s2 = 0.0f32;
                    for &bits in row {
                        let v = f32::from_bits(u32::from(bits) << 16);
                        s2 += v * v;
                    }
                    let z = 2.15f32 * s2.sqrt();
                    let sp = if z > 20.0 { z } else { z.exp().ln_1p() };
                    sp.sqrt() + biases[e]
                })
                .collect();
            if let Some(hits) = seed_hits {
                ranked_ids.sort_by(|&a, &b| {
                    hits[b]
                        .cmp(&hits[a])
                        .then_with(|| {
                            scores[b]
                                .partial_cmp(&scores[a])
                                .unwrap_or(std::cmp::Ordering::Equal)
                        })
                });
            } else {
                ranked_ids.sort_by(|&a, &b| {
                    scores[b]
                        .partial_cmp(&scores[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
        }
    let hbm_ids = &ranked_ids[..hbm_exp];
    let uva_ids = &ranked_ids[hbm_exp..max_experts];

    // 1. Pack hot HBM experts in sequential NVMe disk order `(shard_idx, file_offset)` across 72 Grace cores
    //    into their target `slot_idx` inside pinned staging, then ONE NVLink-C2C H2D copy!
    let hbm_expert_slab = if hbm_exp > 0 {
        let hbm_bytes = hbm_exp * EXP_STRIDE;
        on_phase("Reading / packing hot checkpoint weights (Grace staging)");
        let mut hbm_work: Vec<(usize, usize, (usize, usize))> = hbm_ids
            .iter()
            .enumerate()
            .map(|(slot_idx, &orig_e)| {
                let ord = store.tensor_disk_order(&format!("{p}.ffn.experts.{orig_e}.w1.weight"));
                (slot_idx, orig_e, ord)
            })
            .collect();
        hbm_work.sort_unstable_by_key(|&(_, _, ord)| ord);
        let stage_base = ptr_usize_mut(staging.as_mut_ptr());
        hbm_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
            let slot = unsafe {
                std::slice::from_raw_parts_mut(
                    addr_ptr_mut::<u8>(stage_base).add(slot_idx * EXP_STRIDE),
                    EXP_STRIDE,
                )
            };
            pack_expert_into_slot(store, &ep, slot)
        })?;
        // This measures allocation/enqueue on the host, not isolated GPU copy latency:
        // the H2D transfer still overlaps cold packing, and we keep the existing sync below.
        on_phase("Allocating HBM / enqueueing hot-weight transfers");
        let mut dev_slab = DeviceBuf::<u8>::alloc(hbm_bytes)?;
        check_cuda(
            // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
            unsafe {
                ffi::ds_cuda_memcpy_h2d(
                    dev_slab.as_mut_ptr().cast(),
                    staging.as_ptr().cast(),
                    hbm_bytes,
                    stream.raw(),
                )
            },
            "hbm_expert_slab_h2d",
        )?;
        Some(dev_slab)
    } else {
        None
    };

    // 2. Pack ONLY the 54 cold Grace-C2C UVA experts in sequential disk order, plus reserve 16 lazy
    //    spare slots/layer for on-demand evicted hot experts (saves ~60 GiB cudaHostAlloc + ~72 GiB
    //    boot memcpy while keeping full LFU hot-swap headroom across the bottom 96 HBM experts!).
    let shadow_floor_span = if max_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        96usize.min(hbm_exp)
    } else {
        0
    };
    let spare_uva_cnt = if max_experts == ds41::N_ROUTED_EXPERTS && uva_exp > 0 {
        16usize
    } else {
        0
    };
    let swap_floor_slot = hbm_exp.saturating_sub(shadow_floor_span);
    let mut uva_backing_slot = vec![-1i16; max_experts];
    let mut hbm_slot_of = vec![-1i16; max_experts];
    for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
        hbm_slot_of[orig_e] = dim_i16(slot_idx);
    }
    let uva_total_slots = if uva_exp > 0 { uva_exp + spare_uva_cnt } else { 0 };
    let uva_next_spare_slot = uva_exp;
    let uva_expert_slab = if uva_exp > 0 {
        on_phase("Allocating Grace cold weight slabs");
        let mut uva_slab = UvaPinnedBuf::<u8>::alloc(uva_total_slots * EXP_STRIDE)?;
        on_phase("Reading / packing cold checkpoint weights (Grace UVA)");
        let mut uva_work: Vec<(usize, usize, (usize, usize))> = uva_ids
            .iter()
            .enumerate()
            .map(|(slot_idx, &orig_e)| {
                let ord = store.tensor_disk_order(&format!("{p}.ffn.experts.{orig_e}.w1.weight"));
                (slot_idx, orig_e, ord)
            })
            .collect();
        uva_work.sort_unstable_by_key(|&(_, _, ord)| ord);
        let uva_base = ptr_usize_mut(uva_slab.as_mut_ptr());
        uva_work.into_par_iter().try_for_each(|(slot_idx, orig_e, _)| {
            let ep = format!("{p}.ffn.experts.{orig_e}");
            #[expect(
                clippy::multiple_unsafe_ops_per_block,
                reason = "the argument list computes the slab offsets the kernel reads, so the arithmetic and the lauch are one devic step on the same stream"
            )]
            // SAFETY: the view was derived from a live `UVa`/mmap slab of exactly this length, so it covers initialised bytys the slab owns.
            let slot = unsafe {
                std::slice::from_raw_parts_mut(
                    addr_ptr_mut::<u8>(uva_base).add(slot_idx * EXP_STRIDE),
                    EXP_STRIDE,
                )
            };
            pack_expert_into_slot(store, &ep, slot)
        })?;
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            uva_backing_slot[orig_e] = dim_i16(slot_idx);
        }
        Some(uva_slab)
    } else {
        None
    };

    on_phase("Building HBM / Grace expert pointer tables");
    // 3. Build device expert pointer table indexed by ORIGINAL expert id `orig_e`!
    let mut ptrs = vec![
        ffi::DsMxfp4ExpertPtrs {
            w1: std::ptr::null(),
            w1_scale: std::ptr::null(),
            w2: std::ptr::null(),
            w2_scale: std::ptr::null(),
            w3: std::ptr::null(),
            w3_scale: std::ptr::null(),
            is_hbm: 0,
        };
        max_experts
    ];
    if let Some(ref hbm_slab) = hbm_expert_slab {
        let base = hbm_slab.as_ptr();
        for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            let base_ptr = unsafe { base.add(slot_idx * EXP_STRIDE) };
            ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1: unsafe { base_ptr.add(EXP_W1_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1_scale: unsafe { base_ptr.add(EXP_W1_SC_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2: unsafe { base_ptr.add(EXP_W2_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2_scale: unsafe { base_ptr.add(EXP_W2_SC_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3: unsafe { base_ptr.add(EXP_W3_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3_scale: unsafe { base_ptr.add(EXP_W3_SC_OFF) },
                is_hbm: 1,
            };
        }
    }
    if let Some(ref uva_slab) = uva_expert_slab {
        let base = uva_slab.as_ptr();
        for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
            // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
            let base_ptr = unsafe { base.add(slot_idx * EXP_STRIDE) };
            ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1: unsafe { base_ptr.add(EXP_W1_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w1_scale: unsafe { base_ptr.add(EXP_W1_SC_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2: unsafe { base_ptr.add(EXP_W2_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w2_scale: unsafe { base_ptr.add(EXP_W2_SC_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3: unsafe { base_ptr.add(EXP_W3_OFF) },
                // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                w3_scale: unsafe { base_ptr.add(EXP_W3_SC_OFF) },
                is_hbm: 0,
            };
        }
    }
    let expert_ptr_table = DeviceBuf::from_slice(&ptrs, stream)?;
    let mut hbm_mask_host = [0u64; 6];
    for (e, p) in ptrs.iter().enumerate() {
        if p.is_hbm != 0 && e < 384 {
            hbm_mask_host[e >> 6] |= 1u64 << (e & 63);
        }
    }
    let expert_hbm_mask = DeviceBuf::from_slice(&hbm_mask_host, stream)?;

    let compress_ratio = if layer_id < 2 {
        0
    } else if layer_id < 20 {
        2
    } else {
        1
    };
    let kv_src_idx = if layer_id < 2 {
        None
    } else if layer_id < 8 {
        Some(0)
    } else if layer_id < 14 {
        Some(1)
    } else if layer_id < 20 {
        Some(2)
    } else {
        Some(3)
    };

    on_phase("Loading dense checkpoint weights & FP8 scale layouts");
    let engram = if max_experts == ds41::N_ROUTED_EXPERTS
        && (layer_id == 1 || layer_id == 14)
    {
        Some(EngramLayerWeights {
            layer_hash_idx: usize::from(layer_id != 1),
            wkv: load_fp8_hbm(store, &format!("{p}.engram.wkv"), stream)?,
            q_weight: load_u16_hbm(store, &format!("{p}.engram.q_weight"), stream)?,
            k_weight: load_u16_hbm(store, &format!("{p}.engram.k_weight"), stream)?,
        })
    } else {
        None
    };

    let compressor = if max_experts == ds41::N_ROUTED_EXPERTS
        && matches!(layer_id, 2 | 8 | 14 | 20)
    {
        let src_i = kv_src_idx.expect("compressor layers carry a KV source index");        Some(CompressorWeights {
            ratio: compress_ratio,
            kv_src_idx: src_i,
            wkv: load_u16_hbm(store, &format!("{p}.attn.compressor.wkv.weight"), stream)?,
            wgate: if compress_ratio > 1 {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.compressor.wgate.weight"),
                    stream,
                )?)
            } else {
                None
            },
            norm: load_u16_hbm(store, &format!("{p}.attn.compressor.norm.weight"), stream)?,
        })
    } else {
        None
    };

    let indexer = if max_experts == ds41::N_ROUTED_EXPERTS
        && matches!(layer_id, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36)
    {
        let owns_k = matches!(layer_id, 2 | 8 | 14 | 20);
        Some(IndexerWeights {
            wq_b: load_fp8_hbm(store, &format!("{p}.attn.indexer.wq_b"), stream)?,
            weights_proj: load_u16_hbm(
                store,
                &format!("{p}.attn.indexer.weights_proj.weight"),
                stream,
            )?,
            wk: if owns_k {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.indexer.wk.weight"),
                    stream,
                )?)
            } else {
                None
            },
            k_norm: if owns_k {
                Some(load_u16_hbm(
                    store,
                    &format!("{p}.attn.indexer.k_norm.weight"),
                    stream,
                )?)
            } else {
                None
            },
            kv_src_idx: kv_src_idx.expect("compressor layers carry a KV source index"),            ratio: compress_ratio,
        })
    } else {
        None
    };

    let lw = LayerWeights {
        layer_id,
        compress_ratio,
        kv_src_idx,
        engram,
        compressor,
        indexer,
        attn_norm: load_u16_hbm(store, &format!("{p}.attn_norm.weight"), stream)?,
        ffn_norm: load_u16_hbm(store, &format!("{p}.ffn_norm.weight"), stream)?,
        hc_attn_fn: load_f32_hbm(store, &format!("{p}.hc_attn_fn"), stream)?,
        hc_attn_scale: load_f32_hbm(store, &format!("{p}.hc_attn_scale"), stream)?,
        hc_attn_base: load_f32_hbm(store, &format!("{p}.hc_attn_base"), stream)?,
        hc_ffn_fn: load_f32_hbm(store, &format!("{p}.hc_ffn_fn"), stream)?,
        hc_ffn_scale: load_f32_hbm(store, &format!("{p}.hc_ffn_scale"), stream)?,
        hc_ffn_base: load_f32_hbm(store, &format!("{p}.hc_ffn_base"), stream)?,
        wq_a_kv: load_stacked_fp8_w13_hbm(
            store,
            &format!("{p}.attn.wq_a"),
            &format!("{p}.attn.wkv"),
            stream,
        )?,
        q_norm: load_u16_hbm(store, &format!("{p}.attn.q_norm.weight"), stream)?,
        wq_b: load_fp8_hbm(store, &format!("{p}.attn.wq_b"), stream)?,
        kv_norm: load_u16_hbm(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
        attn_sink: load_f32_hbm(store, &format!("{p}.attn.attn_sink"), stream)?,
        wo_a: load_fp8_hbm(store, &format!("{p}.attn.wo_a"), stream)?,
        wo_b: load_fp8_hbm(store, &format!("{p}.attn.wo_b"), stream)?,
        gate_weight: load_u16_hbm(store, &format!("{p}.ffn.gate.weight"), stream)?,
        gate_bias: load_f32_hbm(store, &format!("{p}.ffn.gate.bias"), stream)?,
        shared_w2: load_fp8_hbm(store, &format!("{p}.ffn.shared_experts.w2"), stream)?,
        shared_w13: load_stacked_fp8_w13_hbm(
            store,
            &format!("{p}.ffn.shared_experts.w1"),
            &format!("{p}.ffn.shared_experts.w3"),
            stream,
        )?,
        hbm_expert_slab,
        uva_expert_slab,
        n_routed_experts: max_experts,
        expert_ptr_table,
        expert_hbm_mask,
        hbm_ids: hbm_ids.to_vec(),
        hbm_slot_of,
        uva_backing_slot,
        uva_next_spare_slot,
        uva_total_slots,
        hbm_mask_host,
        uva_miss_hits: vec![0u16; max_experts],
        expert_activity: vec![0u16; max_experts],
        expert_last_seen: vec![0u32; max_experts],
        swap_floor_slot,
        evict_cursor: hbm_exp.saturating_sub(1),
    };
    on_phase("Finishing layer transfers & layout kernels (GPU wait)");
    stream.sync()?;

    Ok((lw, hbm_exp, uva_exp))
}

impl DsparkState {
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    fn load(store: &SafetensorsStore, max_batch: usize, stream: &CudaStream) -> Result<Self> {
        let main_proj = load_fp8_hbm(store, "mtp.0.main_proj", stream)?;
        let main_norm = load_u16_hbm(store, "mtp.0.main_norm.weight", stream)?;
        let final_norm = load_u16_hbm(store, "mtp.2.norm.weight", stream)?;
        let markov_embed = load_u16_hbm(store, "mtp.2.markov_head.embed.weight", stream)?;
        let markov_head = load_u16_hbm(store, "mtp.2.markov_head.head.weight", stream)?;
        let confidence_weight = if store.tensor_bytes("mtp.2.confidence_head.proj.weight").is_ok() {
            Some(load_u16_hbm(store, "mtp.2.confidence_head.proj.weight", stream)?)
        } else {
            None
        };
        let mut d_confidence = UvaPinnedBuf::<f32>::alloc(ds41::DSPARK_BLOCK_SIZE)?;
        d_confidence.as_mut_slice().fill(1.0);
        let mut d_batch_confidence = UvaPinnedBuf::<f32>::alloc(DSPARK_MAX_BATCH_TOKENS)?;
        d_batch_confidence.as_mut_slice().fill(1.0);

        let n_exp = ds41::DSPARK_N_ROUTED_EXPERTS; // 128
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        let _ = unsafe { ffi::ds_cuda_mem_info(&raw mut free_b, &raw mut total_b) };
        // Reserve 4.7 GiB HBM safety headroom because DSpark loads BEFORE dual 1M RoPE (~0.1 GiB),
        // 32k/slot HBM3e MLA KV + decode scratch (~3.1 GiB), and M=8192 prefill scratch + headroom (~1.5 GiB).
        // With 328 backbone experts/layer this still fits ALL 128/128 (100%) DSpark MTP experts in HBM3e!
        let reserve_b: usize = 5_046_586_572; // 4.7 GiB
        let avail_for_exp = free_b.saturating_sub(reserve_b);
        let hbm_exp = (avail_for_exp / (ds41::NUM_MTP_LAYERS * EXP_STRIDE)).min(n_exp);
        let uva_exp = n_exp - hbm_exp;
        info!(
            free_gib = size_f64(free_b) / (1024.0 * 1024.0 * 1024.0),
            hbm_exp,
            n_exp,
            uva_exp,
            "DSPARK_EXPERT_PLAN"
        );
        let mut hbm_staging = UvaPinnedBuf::<u8>::alloc(hbm_exp.max(1) * EXP_STRIDE)?;
        let mut layers = Vec::with_capacity(ds41::NUM_MTP_LAYERS);
        for m_lid in 0..ds41::NUM_MTP_LAYERS {
            let p = format!("mtp.{m_lid}");
            let mut ranked_ids: Vec<usize> = (0..n_exp).collect();
            if let (Ok(bias_bytes), Ok(w_bytes)) = (
                store.tensor_bytes(&format!("{p}.ffn.gate.bias")),
                store.tensor_bytes(&format!("{p}.ffn.gate.weight")),
            ) {
                let biases: &[f32] = alined_slice(bias_bytes)
                    .with_context(|| format!("{p}.ffn.gate.bias"))?;
                let w_u16: &[u16] = alined_slice(w_bytes)
                    .with_context(|| format!("{p}.ffn.gate.weight"))?;
                let d = ds41::HIDDEN_SIZE;
                let scores: Vec<f32> = (0..n_exp)
                    .into_par_iter()
                    .map(|e| {
                        let row = &w_u16[e * d..(e + 1) * d];
                        let mut s2 = 0.0f32;
                        for &bits in row {
                            let v = f32::from_bits(u32::from(bits) << 16);
                            s2 += v * v;
                        }
                        let z = 2.15f32 * s2.sqrt();
                        let sp = if z > 20.0 { z } else { z.exp().ln_1p() };
                        sp.sqrt() + biases[e]
                    })
                    .collect();
                ranked_ids.sort_by(|&a, &b| {
                    scores[b]
                        .partial_cmp(&scores[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                });
            }
            let hbm_ids = &ranked_ids[..hbm_exp];
            let uva_ids = &ranked_ids[hbm_exp..];

            let hbm_slab = if hbm_exp > 0 {
                let hbm_bytes = hbm_exp * EXP_STRIDE;
                hbm_staging.as_mut_slice()[..hbm_bytes]
                    .par_chunks_exact_mut(EXP_STRIDE)
                    .enumerate()
                    .try_for_each(|(slot_idx, slot)| {
                        let orig_e = hbm_ids[slot_idx];
                        let ep = format!("{p}.ffn.experts.{orig_e}");
                        pack_expert_into_slot(store, &ep, slot)
                    })?;
                let mut dev = DeviceBuf::<u8>::alloc(hbm_bytes)?;
                check_cuda(
                    // SAFETY: the copy runs between two ranges that are live for the whole call, each side owning the bytys it moves, and it is queued on their own stream.
                    unsafe {
                        ffi::ds_cuda_memcpy_h2d(
                            dev.as_mut_ptr().cast(),
                            hbm_staging.as_ptr().cast(),
                            hbm_bytes,
                            stream.raw(),
                        )
                    },
                    "dspark_hbm_expert_slab_h2d",
                )?;
                stream.sync()?;
                Some(dev)
            } else {
                None
            };

            let uva_slab = if uva_exp > 0 {
                let mut slab = UvaPinnedBuf::<u8>::alloc(uva_exp * EXP_STRIDE)?;
                slab.as_mut_slice()
                    .par_chunks_exact_mut(EXP_STRIDE)
                    .enumerate()
                    .try_for_each(|(slot_idx, slot)| {
                        let orig_e = uva_ids[slot_idx];
                        let ep = format!("{p}.ffn.experts.{orig_e}");
                        pack_expert_into_slot(store, &ep, slot)
                    })?;
                Some(slab)
            } else {
                None
            };

            let mut ptrs = vec![
                ffi::DsMxfp4ExpertPtrs {
                    w1: std::ptr::null(),
                    w1_scale: std::ptr::null(),
                    w2: std::ptr::null(),
                    w2_scale: std::ptr::null(),
                    w3: std::ptr::null(),
                    w3_scale: std::ptr::null(),
                    is_hbm: 0,
                };
                n_exp
            ];
            if let Some(ref dev) = hbm_slab {
                let base = dev.as_ptr();
                for (slot_idx, &orig_e) in hbm_ids.iter().enumerate() {
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    let bp = unsafe { base.add(slot_idx * EXP_STRIDE) };
                    ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1: unsafe { bp.add(EXP_W1_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1_scale: unsafe { bp.add(EXP_W1_SC_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2: unsafe { bp.add(EXP_W2_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2_scale: unsafe { bp.add(EXP_W2_SC_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3: unsafe { bp.add(EXP_W3_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3_scale: unsafe { bp.add(EXP_W3_SC_OFF) },
                        is_hbm: 1,
                    };
                }
            }
            if let Some(ref slab) = uva_slab {
                let base = slab.as_ptr();
                for (slot_idx, &orig_e) in uva_ids.iter().enumerate() {
                    // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                    let bp = unsafe { base.add(slot_idx * EXP_STRIDE) };
                    ptrs[orig_e] = ffi::DsMxfp4ExpertPtrs {
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1: unsafe { bp.add(EXP_W1_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w1_scale: unsafe { bp.add(EXP_W1_SC_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2: unsafe { bp.add(EXP_W2_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w2_scale: unsafe { bp.add(EXP_W2_SC_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3: unsafe { bp.add(EXP_W3_OFF) },
                        // SAFETY: the slab base plus this fixed offset stays inside the slab allocated for it.
                        w3_scale: unsafe { bp.add(EXP_W3_SC_OFF) },
                        is_hbm: 0,
                    };
                }
            }
            let expert_ptr_table = DeviceBuf::from_slice(&ptrs, stream)?;

            layers.push(DsparkLayerWeights {
                attn_norm: load_u16_hbm(store, &format!("{p}.attn_norm.weight"), stream)?,
                ffn_norm: load_u16_hbm(store, &format!("{p}.ffn_norm.weight"), stream)?,
                hc_attn_fn: load_f32_hbm(store, &format!("{p}.hc_attn_fn"), stream)?,
                hc_attn_scale: load_f32_hbm(store, &format!("{p}.hc_attn_scale"), stream)?,
                hc_attn_base: load_f32_hbm(store, &format!("{p}.hc_attn_base"), stream)?,
                hc_ffn_fn: load_f32_hbm(store, &format!("{p}.hc_ffn_fn"), stream)?,
                hc_ffn_scale: load_f32_hbm(store, &format!("{p}.hc_ffn_scale"), stream)?,
                hc_ffn_base: load_f32_hbm(store, &format!("{p}.hc_ffn_base"), stream)?,
                wq_a_kv: load_stacked_fp8_w13_hbm(
                    store,
                    &format!("{p}.attn.wq_a"),
                    &format!("{p}.attn.wkv"),
                    stream,
                )?,
                wkv: load_fp8_hbm(store, &format!("{p}.attn.wkv"), stream)?,
                q_norm: load_u16_hbm(store, &format!("{p}.attn.q_norm.weight"), stream)?,
                wq_b: load_fp8_hbm(store, &format!("{p}.attn.wq_b"), stream)?,
                kv_norm: load_u16_hbm(store, &format!("{p}.attn.kv_norm.weight"), stream)?,
                attn_sink: load_f32_hbm(store, &format!("{p}.attn.attn_sink"), stream)?,
                wo_a: load_fp8_hbm(store, &format!("{p}.attn.wo_a"), stream)?,
                wo_b: load_fp8_hbm(store, &format!("{p}.attn.wo_b"), stream)?,
                gate_weight: load_u16_hbm(store, &format!("{p}.ffn.gate.weight"), stream)?,
                gate_bias: load_f32_hbm(store, &format!("{p}.ffn.gate.bias"), stream)?,
                shared_w13: load_stacked_fp8_w13_hbm(
                    store,
                    &format!("{p}.ffn.shared_experts.w1"),
                    &format!("{p}.ffn.shared_experts.w3"),
                    stream,
                )?,
                shared_w2: load_fp8_hbm(store, &format!("{p}.ffn.shared_experts.w2"), stream)?,
                hbm_expert_slab: hbm_slab,
                uva_expert_slab: uva_slab,
                expert_ptr_table,
            });
        }

        let mut window_kv = DeviceBuf::alloc(
            ds41::NUM_MTP_LAYERS * max_batch * WINDOW_RING_CAP * WIN_KV_BYTES,
        )?;
        window_kv.zero_async(stream)?;

        let batch_scratch = DsparkBatchScratch::alloc(stream)?;
        Ok(Self {
            main_proj,
            main_norm,
            final_norm,
            markov_embed,
            markov_head,
            confidence_weight,
            hbm_experts_per_layer: hbm_exp,
            total_experts_per_layer: n_exp,
            d_confidence,
            d_batch_confidence,
            layers,
            batch_scratch,
            main_hidden: DeviceBuf::alloc(max_batch * 3 * ds41::HIDDEN_SIZE)?,
            main_x_raw: DeviceBuf::alloc(max_batch * ds41::HIDDEN_SIZE)?,
            main_x: DeviceBuf::alloc(max_batch * ds41::HIDDEN_SIZE)?,
            main_kv_raw: DeviceBuf::alloc(max_batch * ds41::HEAD_DIM)?,
            window_kv,
            self_kv: DeviceBuf::alloc(DSPARK_MAX_BATCH_TOKENS * COMP_KV_BYTES)?,
            d_seed_pos: UvaPinnedBuf::alloc(max_batch)?,
            d_seed_slots: UvaPinnedBuf::alloc(max_batch)?,
            d_draft_tids: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_draft_pos: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_draft_slots: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_start_pos: UvaPinnedBuf::alloc(1)?,
            d_topk_idxs: DeviceBuf::alloc(
                DSPARK_MAX_BATCH_TOKENS * (ds41::SLIDING_WINDOW + ds41::DSPARK_BLOCK_SIZE),
            )?,
            d_out_ids: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE + 1)?,
            d_batch_draft_tids: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            d_batch_draft_pos: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            d_batch_draft_slots: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            d_batch_start_pos: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS)?,
            d_batch_out_ids: UvaPinnedBuf::alloc(
                DSPARK_MAX_BATCH_STREAMS * (ds41::DSPARK_BLOCK_SIZE + 1),
            )?,
            d_batch_prob_temp: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS)?,
            d_batch_prob_top_p: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS)?,
            d_batch_prob_rng_u: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            draft_logits: DeviceBuf::alloc(ds41::DSPARK_BLOCK_SIZE * ds41::VOCAB_SIZE)?,
            draft_logits_batch: DeviceBuf::alloc(
                DSPARK_MAX_BATCH_TOKENS * ds41::VOCAB_SIZE,
            )?,
            d_batch_draft_ids: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_TOKENS)?,
            d_prob_temp: UvaPinnedBuf::alloc(1)?,
            d_prob_top_p: UvaPinnedBuf::alloc(1)?,
            d_prob_rng_u: UvaPinnedBuf::alloc(ds41::DSPARK_BLOCK_SIZE)?,
            d_reject_params: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS * 8)?,
            d_reject_tokens: UvaPinnedBuf::alloc(
                DSPARK_MAX_BATCH_STREAMS * (ds41::DSPARK_BLOCK_SIZE + 1),
            )?,
            d_reject_count: UvaPinnedBuf::alloc(DSPARK_MAX_BATCH_STREAMS)?,
            draft_graph: None,
            draft_prob_graph: None,
            draft_prob_graph_k3: None,
            draft_prob_graph_k2: None,
            draft_prob_graph_k1: None,
            draft_batch_greedy_graphs: HashMap::new(),
            draft_batch_prob_graphs: HashMap::new(),
            verify_prob_graph_b6: None,
            seed_graphs: HashMap::new(),
        })
    }
}

impl Gb300ModelRunner {
    /// Load a single real DeepSeek-V4.1-Flash-1214 layer (Layer 0, full attention + shared expert +
    /// 16 real `MXFP4` experts: 12 in `HBM3e` + 4 in Grace `LPDDR5x` C2C UVA = 75%/25%) using <1.5 GiB HBM!
    /// That 12/4 split is a fixed probe fixture, not a mirror of production residency: production is
    /// `hw::DEFAULT_HOT_EXPERTS_PER_LAYER` = 330/384 (85.9%) and is dynamic at runtime.
    /// Safe to run alongside live `vllm-current.service` (~5.8 GiB free HBM).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    pub fn load_single_layer_probe(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        let t0 = Instant::now();
        let device = Gb300Device::init()?;
        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(StreamPriority::High)?;
        let aux_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let swap_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let step_arena = PinnedArena::new(16 * 1024 * 1024)?;

        let mut staging = UvaPinnedBuf::<u8>::alloc(12 * EXP_STRIDE)?;
        let (l0, hbm_exp, uva_exp) = load_layer_slabs(
            store, 0, 16, 12, None, &mut staging, &stream, &mut |_| {},
        )?;
        ensure!(hbm_exp == 12, "probe must have 12 HBM3e experts (75%)");
        ensure!(uva_exp == 4, "probe must have 4 Grace-C2C UVA experts (25%)");
        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let rope_cos_sin = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        let rope_cos_sin_sw = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        let mut scratch = ScratchBuffers::alloc(1, max_batch, 1024)?;
        // Pre-seed h_hc & identity pre_mix & window indices once on GPU (CUDA Graph friendly!)
        let seed_h: Vec<u16> = (0..max_batch * ds41::HC_MULT * ds41::HIDDEN_SIZE)
            .map(|i| bf16::from_f32((size_f32(i % 31) - 15.0) * 0.05).to_bits())
            .collect();
        scratch.h_hc.copy_from_host(&seed_h, &stream)?;
        let mut init_pre = Vec::with_capacity(max_batch * ds41::HC_MULT);
        let mut win_idxs = Vec::with_capacity(max_batch * 8);
        for _ in 0..max_batch {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
            for t in 0..8i32 {
                win_idxs.push(t);
            }
        }
        scratch.d_init_pre.copy_from_host(&init_pre, &stream)?;
        scratch.d_win_idxs.copy_from_host(&win_idxs, &stream)?;
        scratch.window_kv.zero_async(&stream)?;
        scratch.sub_out_f32.zero_async(&stream)?;
        stream.sync()?;

        info!(
            elapsed_ms = t0.elapsed().as_millis(),
            hbm_experts = hbm_exp,
            uva_experts = uva_exp,
            "Loaded real DeepSeek-V4.1 Layer-0 probe on GB300 SM103"
        );

        Ok(Self {
            device,
            aux_stream,
            swap_stream,
            pending_swaps: VecDeque::new(),
            swap_events: Vec::new(),
            swap_ev_cursor: 0,
            commit_ptr_stage: [UvaPinnedBuf::alloc(1)?, UvaPinnedBuf::alloc(1)?],
            commit_mask_stage: [UvaPinnedBuf::alloc(1)?, UvaPinnedBuf::alloc(1)?],
            commit_stage_bank: 0,
            evict_ptr_stage: UvaPinnedBuf::alloc(1)?,
            evict_mask_stage: UvaPinnedBuf::alloc(1)?,
            swap_layer_cursor: 0,
            expert_predictor: expert_interest::CrossLayerExpertPredictor::for_ds41(),
            ev_fork_attn: CudaEvent::new()?,
            ev_join_kv: CudaEvent::new()?,
            ev_join_attn: CudaEvent::new()?,
            ev_fork_ffn: CudaEvent::new()?,
            ev_fork_shared: CudaEvent::new()?,
            ev_join_ffn: CudaEvent::new()?,
            stream,
            step_arena,
            embed_weight: None,
            final_norm,
            head_weight: None,
            progressive_lm_head: None,
            rope_cos_sin,
            rope_cos_sin_sw,
            layers: vec![l0],
            scratch,
            prefill_scratch: None,
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            real_graphs_prog: HashMap::new(),
            real_prefill_graphs: HashMap::new(),
            prefill_swap_tick: 0,
            store: None,
            engram_hasher: None,
            engram_table_ptrs: None,
            engram_epoch: 0,
            dspark: None,
            dspark_controller: crate::dspark_control::DsparkController::new(),
            last_decode_drafter: LastDecodeDrafter::PlainOrDspark,
            vision: None,
            prefix_cache: Vec::new(),
            prefix_cache_clock: 0,
            slot_win_blocks: vec![Vec::new(); max_batch],
            slot_enc_min_win_pos: vec![0; max_batch],
            slot_dec_min_win_pos: vec![0; max_batch],
            win_bounce: None,
            prefix_bounce_u8: None,
            ev_prefix_src_ready: CudaEvent::new()?,
            ev_prefix_d2h_done: CudaEvent::new()?,
            pending_prefix_save: None,
            prefill_async_in_flight: false,
            dspark_seed_state: AsyncDsparkSeedState::Idle,
            metrics: None,
            is_probe_mode: true,
            in_warmup: false,
            swap_step_clock: 0,
            logit_mask_rows: 0,
            idle_warmup_queue: VecDeque::new(),
            cumulative_expert_hits: Vec::new(),
            loaded_hbm_experts: hbm_exp,
            loaded_uva_experts: uva_exp,
        })
    }

    /// Load the full 40-layer DeepSeek-V4.1-Flash-1214 checkpoint onto GB300 `HBM3e` + Grace C2C UVA.
    /// Requires >= 220 GiB free `HBM3e` (stop `vllm-current.service` first).
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn load_full(store: &SafetensorsStore, max_batch: usize) -> Result<Self> {
        Self::load_full_inner(store, None, None, max_batch, &mut |_| {})
    }

    /// Load the full 40-layer model WITH Engram Grace-CPU tables + live startup phase callbacks.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn load_full_with_engram<F: FnMut(&str)>(
        store: &Arc<SafetensorsStore>,        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        mut on_phase: F,
    ) -> Result<Self> {
        let store_ref: &SafetensorsStore = store;        Self::load_full_inner(
            store_ref,
            Some(Arc::clone(store)),            engram_hasher,
            max_batch,
            &mut on_phase,
        )
    }

    #[expect(
        clippy::too_many_lines,
        reason = "this is one linear launcher/allocator sequence for the stage, and spliting it would hide the stream order and the sizing invariants that keep it deadlock-free"
    )]
    fn load_full_inner(
        store: &SafetensorsStore,
        owned_store: Option<Arc<SafetensorsStore>>,
        engram_hasher: Option<Arc<EngramHasher>>,
        max_batch: usize,
        on_phase: &mut dyn FnMut(&str),
    ) -> Result<Self> {
        let t0 = Instant::now();
        on_phase("Initializing GB300 SM103 (ATS NVLink-C2C)");
        let device = Gb300Device::init()?;
        let (free_b, total_b) = device.mem_info()?;
        let free_gib = size_f64(free_b) / (1024.0 * 1024.0 * 1024.0);
        if free_gib < 215.0 {
            bail!(
                "Full DeepSeek-V4.1-Flash-1214 requires >=215 GiB free HBM3e on GB300, but only {:.2}/{:.2} GiB is free (another process such as vllm-current.service is holding HBM). Use `--engine probe` or free GB300 HBM first.",
                free_gib,
                size_f64(total_b) / (1024.0 * 1024.0 * 1024.0)
            );
        }

        // SAFETY: the kernel only touches the live devic/`UVa` ranges built above, which outlive the call and were sized for this shape, and every lauch stays on the stream they were created on.
        check_cuda(unsafe { ffi::ds_cublaslt_init() }, "cublaslt_init")?;
        let stream = device.create_stream_with_priority(StreamPriority::High)?;
        let aux_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let swap_stream = device.create_stream_with_priority(StreamPriority::Normal)?;
        let step_arena = PinnedArena::new(64 * 1024 * 1024)?;

        on_phase("Loading embeddings (Grace UVA) & LM head weights");
        let embed_weight = Some(load_u16_uva(store, "embed.weight")?);
        let final_norm = load_u16_hbm(store, "norm.weight", &stream)?;
        let head_weight = Some(load_u16_hbm(store, "head.weight", &stream)?);

        on_phase("Preparing 40-layer weight staging (HBM + Grace UVA)");
        store.advise_engram_random();
        // Global-optimal water-filling per-layer HBM expert budget from `hot-experts-v1.bin`:
        // ranks all 40*384 experts globally by observed hit count and pins up to `HBM_HOT_EXPERTS_TARGET`
        // (12,840 = 40x321, clamped to [min_hot, 384] per layer), capped dynamically by live
        // `device.mem_info()` minus our explicit dense + DSpark + prefill + CUDA-graph reserve.
        let (free_after_head_b, _) = device.mem_info()?;
        let total_hbm_budget: usize = compute_hbm_expert_budget(free_after_head_b);
        if total_hbm_budget < HBM_HOT_EXPERTS_TARGET {
            tracing::warn!(
                free_after_head_gib = size_f64(free_after_head_b) / (1024.0 * 1024.0 * 1024.0),
                total_hbm_budget,
                target_hbm_budget = HBM_HOT_EXPERTS_TARGET,
                trimmed_experts = HBM_HOT_EXPERTS_TARGET - total_hbm_budget,
                "Live HBM3e headroom below clean target; trimming cold routed experts to preserve DSpark, M=8192 prefill, and CUDA graphs"
            );
        }
        let seed_cache = load_hot_expert_cache(ds41::NUM_HIDDEN_LAYERS, ds41::N_ROUTED_EXPERTS);
        let base_hot = (total_hbm_budget / ds41::NUM_HIDDEN_LAYERS).min(ds41::N_ROUTED_EXPERTS);
        let rem_hot = total_hbm_budget % ds41::NUM_HIDDEN_LAYERS;
        let mut per_layer_hot = [base_hot; ds41::NUM_HIDDEN_LAYERS];
        for slot in per_layer_hot.iter_mut().take(rem_hot) {
            *slot = (*slot + 1).min(ds41::N_ROUTED_EXPERTS);
        }
        if let Some(ref counts) = seed_cache {
            let min_hot = 256usize.min(base_hot);
            per_layer_hot = [min_hot; ds41::NUM_HIDDEN_LAYERS];
            let mut extra: Vec<(u64, usize)> = Vec::with_capacity(
                ds41::NUM_HIDDEN_LAYERS * (ds41::N_ROUTED_EXPERTS - min_hot),
            );
            for (lid, row) in counts.iter().enumerate() {
                let mut sorted = row.clone();
                sorted.sort_unstable_by(|a, b| b.cmp(a));
                for &hits in &sorted[min_hot..ds41::N_ROUTED_EXPERTS] {
                    extra.push((hits, lid));
                }
            }
            #[expect(
                clippy::unnecessary_sort_by,
                reason = "the comparator sorts the hottest layer first, and an ascending key sort cannot express that order"
            )]
            extra.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let rem_budget = total_hbm_budget.saturating_sub(ds41::NUM_HIDDEN_LAYERS * min_hot);
            for &(_, lid) in extra.iter().take(rem_budget) {
                per_layer_hot[lid] += 1;
            }
            let full_cnt = per_layer_hot
                .iter()
                .filter(|&&h| h == ds41::N_ROUTED_EXPERTS)
                .count();
            info!(
                total_hbm_budget,
                full_384_layers = full_cnt,
                min_layer_hot = per_layer_hot.iter().copied().min().unwrap_or(0),
                "Seeding global-optimal water-filling HBM hot-expert placement from hot-experts-v1.bin"
            );
        }
        let mut staging = UvaPinnedBuf::<u8>::alloc(ds41::N_ROUTED_EXPERTS * EXP_STRIDE)?;
        let mut layers = Vec::with_capacity(ds41::NUM_HIDDEN_LAYERS);
        let mut hbm_total = 0usize;
        let mut uva_total = 0usize;
        for lid in 0..ds41::NUM_HIDDEN_LAYERS {
            // Asynchronous NVMe lookahead 2 layers ahead keeps all 4 KIOXIA Gen5 queues saturated!
            if lid + 2 < ds41::NUM_HIDDEN_LAYERS {
                store.prefetch_layer(lid + 2);
            }
            let layer_hot = per_layer_hot[lid];
            let (lw, h, u) = load_layer_slabs(
                store,
                lid,
                ds41::N_ROUTED_EXPERTS,
                layer_hot,
                seed_cache.as_ref().map(|c| c[lid].as_slice()),
                &mut staging,
                &stream,
                on_phase,
            )?;
            hbm_total += h;
            uva_total += u;
            layers.push(lw);
            if (lid + 1) % 4 == 0 {
                store.drop_non_engram_page_cache();
            }
            if lid % 10 == 0 || lid == ds41::NUM_HIDDEN_LAYERS - 1 {
                info!(layer = lid, hbm_experts = hbm_total, uva_experts = uva_total, "loaded layer");
            }
        }
        drop(staging);
        store.drop_non_engram_page_cache();

        let max_batch = max_batch.max(16);
        on_phase("Loading DSpark-5 MTP draft head (3 layers + 128 HBM experts)");
        let dspark = match DsparkState::load(store, max_batch, &stream) {
            Ok(ds) => {
                info!("Loaded native DSpark-5 (3-layer MTP) draft engine");
                Some(ds)
            }
            Err(e) => {
                tracing::warn!(error = %e, "DSPARK_LOAD_FAILED; continuing with AR=1");
                None
            }
        };
        store.drop_non_engram_page_cache();
        store.warm_engram_page_cache_bg();
        stream.sync()?;

        // === All weights are now resident in HBM3e + Grace UVA. Now set up runtime memory! ===
        on_phase("Building dual YaRN RoPE tables in memory");
        // Layers 2..39: full 1,048,576-position compressed YaRN RoPE (theta=160000, orig=65536, factor=16)
        let rope_cos_sin = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            65_536,
            160_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;
        // Layers 0..1 & DSpark: full 1,048,576-position sliding-window base RoPE (theta=10000, no YaRN)
        let rope_cos_sin_sw = precompute_yarn_cos_sin_ats_hbm_hot(
            ds41::QK_ROPE_HEAD_DIM,
            GB300_ACTUAL_MAX_CONTEXT_TOKENS,
            0,
            10_000.0,
            16.0,
            32.0,
            1.0,
            &stream,
        )?;

        on_phase("Allocating MLA KV caches & SM103 scratch buffers");
        let mut scratch = ScratchBuffers::alloc(ds41::NUM_HIDDEN_LAYERS, max_batch, ds41::VOCAB_SIZE)?;
        let mut init_pre = Vec::with_capacity(max_batch * ds41::HC_MULT);
        let mut win_idxs = Vec::with_capacity(max_batch * 8);
        for _ in 0..max_batch {
            init_pre.extend_from_slice(&[1.0f32, 0.0, 0.0, 0.0]);
            for t in 0..8i32 {
                win_idxs.push(t);
            }
        }
        scratch.d_init_pre.copy_from_host(&init_pre, &stream)?;
        scratch.d_win_idxs.copy_from_host(&win_idxs, &stream)?;
        scratch.window_kv.zero_async(&stream)?;
        scratch.sub_out_f32.zero_async(&stream)?;
        on_phase("Placing hot paged KV blocks in HBM / binding overflow to Grace");
        // GPU-first-touch hot physical pages (0..hbm_hot_pages) in 8 TB/s HBM3e (NUMA Node 1),
        // and bind all overflow physical pages strictly to 494 GiB Grace LPDDR5x (NUMA Node 0)
        // via `mbind(MPOL_BIND)` so long contexts NEVER drain GB300 HBM3e (`NoHbmExhaustion`).
        let mut bound_overflow_bytes = 0usize;
        for src in &mut scratch.paged_kv {
            bound_overflow_bytes += src.prefault_hbm_and_bind_grace(&stream)?;
        }
        info!(
            bound_overflow_gib = format_args!("{:.2}", size_f64(bound_overflow_bytes) / (1024.0 * 1024.0 * 1024.0)),
            "Placed hot paged KV blocks in HBM3e and bound overflow pool to Grace NUMA Node 0"
        );
        for buf in &mut scratch.comp_kv_state { buf.zero_async(&stream)?; }
        for buf in &mut scratch.comp_sc_state { buf.zero_async(&stream)?; }
        stream.sync()?;

        on_phase("Allocating reusable M=8192 large-chunk prefill scratch");
        let prefill_scratch = {
            let mut chosen = None;
            for &try_m in &[PREFILL_MAX_M, 4096usize, 2048usize, 512usize] {
                match PrefillScratch::alloc(try_m, &stream) {
                    Ok(ps) => {
                        info!(
                            max_m = ps.max_m,
                            strip_m = ps.strip_m,
                            cold_stage_banks = ps.cold_stage_banks,
                            cold_stage_per_bank = ps.cold_stage_per_bank,
                            group_slots = ps.group_slots.len(),
                            approx_mib = size_f64(ps.approx_hbm_bytes) / (1024.0 * 1024.0),
                            "Allocated dedicated large-chunk prefill scratch in HBM3e"
                        );
                        chosen = Some(ps);
                        break;
                    }
                    Err(e) => {
                        tracing::warn!(
                            try_m,
                            error = %e,
                            "PREFILL_SCRATCH_ALLOC_FAILED; trying smaller M"
                        );
                    }
                }
            }
            chosen
        };
        let win_bounce = Some(WinBlockBouncePool::alloc(layers.len().min(ENC_SWA_LAYERS))?);
        // Pre-allocate ~6.2 MiB pinned bounce buffer ONCE for zero-cudaHostAlloc prefix save/restore!
        let prefix_bounce_bytes = (layers.len() + ds41::NUM_MTP_LAYERS)
            * WINDOW_RING_CAP
            * WIN_KV_BYTES
            + 6 * COMP_STATE_RING * ds41::HEAD_DIM * 4;
        let prefix_bounce_u8 = Some(UvaPinnedBuf::<u8>::alloc(prefix_bounce_bytes)?);
        // MXFP8 progressive lm_head stays disabled by default: on real DeepSeek-V4.1 weights,
        // MXFP8's 3-bit mantissa Cauchy-Schwarz radius overflows `max_cands = 1024`, triggering
        // Pass 3's single-CTA full-vocab scalar fallback (~790 ms vs ~215 us for cuBLASLt BF16).
        // Keeping it off also preserves ~656 MiB of HBM3e headroom on GB300 Node 1.
        let progressive_lm_head: Option<ProgressiveLmHeadMxfp8> = None;
        stream.sync()?;

        if let Ok((free_b, total_b)) = device.mem_info() {
            info!(
                free_gib = size_f64(free_b) / (1024.0 * 1024.0 * 1024.0),
                total_gib = size_f64(total_b) / (1024.0 * 1024.0 * 1024.0),
                hbm_experts = hbm_total,
                uva_experts = uva_total,
                dspark = dspark.is_some(),
                prefill_max_m = prefill_scratch.as_ref().map_or(16, |p| p.max_m),
                "HBM_AFTER_LOAD"
            );
        }
        info!(
            elapsed_s = t0.elapsed().as_secs_f32(),
            hbm_experts = hbm_total,
            uva_experts = uva_total,
            dspark_enabled = dspark.is_some(),
            "Loaded full 40-layer DeepSeek-V4.1-Flash-1214 on GB300 SM103"
        );

        let engram_table_ptrs = if let Some(ref st) = owned_store {
            let w0 = st.tensor_bytes("layers.1.engram.embed.weight")?;
            let s0 = st.tensor_bytes("layers.1.engram.embed.scale")?;
            let w1 = st.tensor_bytes("layers.14.engram.embed.weight")?;
            let s1 = st.tensor_bytes("layers.14.engram.embed.scale")?;
            Some([
                (ptr_usize(w0.as_ptr()), w0.len(), ptr_usize(s0.as_ptr()), s0.len()),
                (ptr_usize(w1.as_ptr()), w1.len(), ptr_usize(s1.as_ptr()), s1.len()),
            ])
        } else {
            None
        };

        let mut swap_events = Vec::with_capacity(32);
        for _ in 0..32 {
            swap_events.push(CudaEvent::new()?);
        }

        Ok(Self {
            device,
            aux_stream,
            swap_stream,
            pending_swaps: VecDeque::with_capacity(32),
            swap_events,
            swap_ev_cursor: 0,
            commit_ptr_stage: [UvaPinnedBuf::alloc(32)?, UvaPinnedBuf::alloc(32)?],
            commit_mask_stage: [
                UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
                UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
            ],
            commit_stage_bank: 0,
            evict_ptr_stage: UvaPinnedBuf::alloc(32)?,
            evict_mask_stage: UvaPinnedBuf::alloc(ds41::NUM_HIDDEN_LAYERS)?,
            swap_layer_cursor: 0,
            expert_predictor: expert_interest::CrossLayerExpertPredictor::for_ds41(),
            ev_fork_attn: CudaEvent::new()?,
            ev_join_kv: CudaEvent::new()?,
            ev_join_attn: CudaEvent::new()?,
            ev_fork_ffn: CudaEvent::new()?,
            ev_fork_shared: CudaEvent::new()?,
            ev_join_ffn: CudaEvent::new()?,
            stream,
            step_arena,
            embed_weight,
            final_norm,
            head_weight,
            progressive_lm_head,
            rope_cos_sin,
            rope_cos_sin_sw,
            layers,
            scratch,
            prefill_scratch,
            graphs: HashMap::new(),
            real_graphs: HashMap::new(),
            real_graphs_prog: HashMap::new(),
            real_prefill_graphs: HashMap::new(),
            prefill_swap_tick: 0,
            store: owned_store,
            engram_hasher,
            engram_table_ptrs,
            engram_epoch: 0,
            dspark,
            vision: match crate::vision::VisionState::load(store) {
                Ok(Some(v)) => {
                    info!("Loaded native DeepSeek-V4.1 ViT + 3x3 Aligner vision encoder (Grace UVA, 0 HBM)");
                    Some(v)
                }
                Ok(None) => None,
                Err(e) => {
                    tracing::warn!(error = %e, "Vision encoder load skipped; running text-only");
                    None
                }
            },
            dspark_controller: crate::dspark_control::DsparkController::new(),
            last_decode_drafter: LastDecodeDrafter::PlainOrDspark,
            prefix_cache: Vec::new(),
            prefix_cache_clock: 0,
            slot_win_blocks: vec![Vec::new(); max_batch],
            slot_enc_min_win_pos: vec![0; max_batch],
            slot_dec_min_win_pos: vec![0; max_batch],
            win_bounce,
            prefix_bounce_u8,
            ev_prefix_src_ready: CudaEvent::new()?,
            ev_prefix_d2h_done: CudaEvent::new()?,
            pending_prefix_save: None,
            prefill_async_in_flight: false,
            dspark_seed_state: AsyncDsparkSeedState::Idle,
            metrics: None,
            is_probe_mode: false,
            in_warmup: false,
            swap_step_clock: 0,
            logit_mask_rows: 0,
            idle_warmup_queue: VecDeque::new(),
            cumulative_expert_hits: seed_cache
                .unwrap_or_else(|| vec![vec![0u64; ds41::N_ROUTED_EXPERTS]; ds41::NUM_HIDDEN_LAYERS]),
            loaded_hbm_experts: hbm_total,
            loaded_uva_experts: uva_total,
        })
    }

    /// Attach shared lock-free `EngineMetrics` for live flight-recorder & stall watchdog telemetry.
    pub fn set_metrics(&mut self, metrics: Arc<EngineMetrics>) {
        self.metrics = Some(metrics);
    }

    /// Synchronize any in-flight asynchronous `dspark_seed_kv` graph launch on `self.stream`
    /// before overwriting `d_seed_{pos,slots}`, resuming prefill, drafting, or saving/restoring
    /// a prefix snapshot. No-op when `dspark_seed_kv` was not left in flight (including all
    /// decode/verify paths that overlap seeding on `aux_stream` behind Layer 39 `lm_head`).
    ///
    /// # Errors
    ///
    /// Propagates the CUDA stream synchronization error if syncing fails.
    pub fn flush_pending_dspark_seed(&mut self) -> Result<()> {
        if self.dspark_seed_state == AsyncDsparkSeedState::Idle {
            return Ok(());
        }
        self.stream.sync()?;
        self.dspark_seed_state = AsyncDsparkSeedState::Idle;
        Ok(())
    }

    /// Returns whether large-chunk `PrefillScratch` is allocated on this runner.
    #[inline]
    #[must_use]
    pub fn has_prefill_scratch(&self) -> bool {
        self.prefill_scratch.is_some()
    }

    /// Returns the attention/DSpark strip size (`strip_m`) for large-chunk prefill (`0` if unallocated).
    #[inline]
    #[must_use]
    pub fn prefill_strip_m(&self) -> usize {
        self.prefill_scratch.as_ref().map_or(0, |ps| ps.strip_m)
    }

    /// Synchronize any in-flight asynchronous intermediate prefill chunk (`!is_final`) and any
    /// pending trailing `dspark_seed_kv` launch before switching lanes to batched decode,
    /// `DSpark`-5, async hot-swap, or prefix snapshot operations.
    /// No-op when consecutive large prefill chunks pipeline back-to-back or when already synced.
    /// # Errors
    ///
    /// Propagates the devic, allocator, or shape error of the operation described above.
    pub fn flush_async_prefill(&mut self) -> Result<()> {
        if !self.prefill_async_in_flight {
            return self.flush_pending_dspark_seed();
        }
        let fg = FlightGuard::enter(self.metrics.as_ref(), FlightPhase::FlushAsyncPrefill, 0);
        fg.set_subop(FlightSubop::StreamSync);
        self.stream.sync()?;
        self.dspark_seed_state = AsyncDsparkSeedState::Idle;
        if let Some(ref mut ps) = self.prefill_scratch {
            for bank in &mut ps.input_banks {
                bank.in_flight = false;
            }
            for slot in &mut ps.group_slots {
                slot.input_bank.in_flight = false;
            }
        }
        fg.set_subop(FlightSubop::WinBounceDrain);
        self.flush_pending_win_blocks()?;
        self.prefill_async_in_flight = false;
        Ok(())
    }

}


#[cfg(test)]
fn sample_top_p(logits: &[f32], temperature: f32, top_p: f32, rng_state: &mut u64) -> Result<u32> {
    use crate::nums::wide_f64;

    let top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };
    if top_p <= 0.0 {
        return argmax_logits(logits);
    }

    let inv_t = 1.0 / temperature.max(1e-5);
    let mut max_l = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_l {
            max_l = v;
        }
    }
    if !max_l.is_finite() {
        let nan = logits.iter().filter(|v| v.is_nan()).count();
        let inf = logits.iter().filter(|v| v.is_infinite()).count();
        bail!(
            "no finite logits for top_p sampling (vocab={}, nan={nan}, inf={inf})",
            logits.len()
        );
    }

    let mut sum = 0.0f64;
    let mut probs: Vec<(f32, u32)> = Vec::new();
    for (idx, &v) in logits.iter().enumerate() {
        if v.is_finite() {
            let p = ((v - max_l) * inv_t).exp();
            if p > 0.0 {
                sum += f64::from(p);
                probs.push((p, token_u32(idx)));
            }
        }
    }
    if probs.is_empty() || sum <= 0.0 {
        return argmax_logits(logits);
    }

    let (keep, norm_sum) = if top_p >= 1.0 {
        (probs.len(), sum)
    } else {
        probs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let p_lim = f64::from(top_p) * sum;
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for &(p, _) in &probs {
            cum += f64::from(p);
            keep += 1;
            if cum >= p_lim {
                break;
            }
        }
        (keep.max(1), cum)
    };

    // SplitMix64 PRNG
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = (wide_f64(z >> 40) / f64::from(1u32 << 24)) * norm_sum;
    let mut acc = 0.0f64;
    for &(p, idx) in &probs[..keep] {
        acc += f64::from(p);
        if acc >= u {
            return Ok(idx);
        }
    }
    Ok(probs[keep - 1].1)
}

/// Initialize an independent per-sequence `SplitMix64` RNG state from an optional explicit `seed`
/// (deterministic across runs and batch orders) or advance `fallback_rng` when unseeded.
#[inline]
pub fn init_rng_state(seed: Option<u64>, fallback_rng: &mut u64) -> u64 {
    let raw = if let Some(s) = seed { s.wrapping_add(0x9E37_79B9_7F4A_7C15) } else {
        *fallback_rng = fallback_rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        *fallback_rng
    };
    let mut z = raw;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    *rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *rng_state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    wide_f32(z >> 40) / id_f32(1u32 << 24)}

#[cfg(test)]
fn argmax_logits(logits: &[f32]) -> Result<u32> {
    let mut best_idx: Option<u32> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && (best_idx.is_none() || v > best_val) {
            best_val = v;
            best_idx = Some(token_u32(i));
        }
    }
    if let Some(idx) = best_idx { Ok(idx) } else {
        let nan = logits.iter().filter(|v| v.is_nan()).count();
        let inf = logits.iter().filter(|v| v.is_infinite()).count();
        bail!(
            "no finite logits for argmax (vocab={}, nan={nan}, inf={inf})",
            logits.len()
        )
    }
}

#[cfg(test)]
pub(crate) fn sample_batch_logits(
    logits: &[f32],
    vocab: usize,
    temperatures: &[f32],
    top_ps: &[f32],
    rng_state: &mut u64,
) -> Result<Vec<u32>> {

    let b = temperatures.len();
    ensure!(top_ps.len() == b, "top_ps must cover every packed row");
    ensure!(logits.len() == b * vocab, "logits must cover every packed row");
    let mut out = Vec::with_capacity(b);
    for i in 0..b {
        let row = &logits[i * vocab..(i + 1) * vocab];
        let tok = if temperatures[i] <= 1e-4 {
            argmax_logits(row).with_context(|| format!("sample_batch_logits row={i}"))?
        } else {
            sample_top_p(row, temperatures[i], top_ps[i], rng_state)
                .with_context(|| format!("sample_batch_logits row={i}"))?
        };
        out.push(tok);
    }
    Ok(out)
}


pub mod arena_color;
mod decode;
mod dspark;
mod expert_interest;
mod layers;
mod paged_kv;
mod prefill;
mod prefix_cache;
#[cfg(test)]
mod tests;

pub use paged_kv::{KV_PAGE_MASK, KV_PAGE_SHIFT, KV_PAGE_SIZE, PagedKvSource};
