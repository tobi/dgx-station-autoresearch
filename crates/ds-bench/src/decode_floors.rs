//! Per-role GB300 cold-LLC decode-floor scorecard (`ds-bench decode-floors`).
//!
//! Measures all 8 DeepSeek-V4.1-Flash-1214 decode roles on real SM103 kernels at exact decode
//! shapes (`M = 1`, `M = 6`, `M = 16`) with **cold-LLC weight rotation** (`> 128 MiB`, strictly
//! exceeding GB300's 114 MiB L2 cache) while keeping peak benchmark HBM strictly `<= 2.5 GiB` so
//! the live `ds` service (~5.5 GiB free HBM on Node 1) is never disturbed.

use std::fs;
use std::io::{self, Write as _};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Result, ensure};
use ds_config::ds41;
use ds_cuda::{
    COMP_KV_BYTES, CudaEvent, CudaStream, DeviceBuf, Gb300Device, UvaPinnedBuf, WIN_KV_BYTES,
    check_cuda, ffi,
};
use half::bf16;
use serde::Serialize;

use crate::nums::{BYTES_PER_GIB, bytes_f64, count_f64, kernel_f32, kernel_i32};

/// GB300 Blackwell Ultra L2 cache (LLC) capacity in bytes (114 MiB).
pub(crate) const GB300_L2_BYTES: usize = 114 * 1024 * 1024;
/// Minimum cold-LLC weight rotation footprint (144 MiB > 128 MiB > 114 MiB L2).
pub(crate) const COLD_LLC_MIN_BYTES: usize = 144 * 1024 * 1024;
/// Maximum HBM budget allowed for any single role benchmark (2.5 GiB safety cap).
pub(crate) const MAX_BENCH_HBM_BYTES: usize = 2_684_354_560;
/// GB300 `HBM3e` peak memory bandwidth in TB/s.
pub(crate) const HBM3E_PEAK_TB_S: f64 = 8.0;
/// Grace NVLink-C2C UVA unidirectional bandwidth in TB/s (450 GB/s).
pub(crate) const NVLINK_C2C_PEAK_TB_S: f64 = 0.45;
/// Per-kernel CUDA launch overhead included in theoretical floor (µs).
pub(crate) const KERNEL_LAUNCH_OVERHEAD_US: f64 = 1.5;

/// Exact 256-byte-aligned contiguous MXFP4 routed expert stride (`18,800,640` B).
const EXP_W1_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 2);
const EXP_W1_SC_BYTES: usize = ds41::MOE_INTERMEDIATE_SIZE * (ds41::HIDDEN_SIZE / 32);
const EXP_W2_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 2);
const EXP_W2_SC_BYTES: usize = ds41::HIDDEN_SIZE * (ds41::MOE_INTERMEDIATE_SIZE / 32);
const EXP_W3_BYTES: usize = EXP_W1_BYTES;
const EXP_W3_SC_BYTES: usize = EXP_W1_SC_BYTES;

const EXP_W1_OFF: usize = 0;
const EXP_W1_SC_OFF: usize = EXP_W1_OFF + EXP_W1_BYTES;
const EXP_W2_OFF: usize = EXP_W1_SC_OFF + EXP_W1_SC_BYTES;
const EXP_W2_SC_OFF: usize = EXP_W2_OFF + EXP_W2_BYTES;
const EXP_W3_OFF: usize = EXP_W2_SC_OFF + EXP_W2_SC_BYTES;
const EXP_W3_SC_OFF: usize = EXP_W3_OFF + EXP_W3_BYTES;
const EXP_STRIDE: usize = EXP_W3_SC_OFF + EXP_W3_SC_BYTES;

const WINDOW_RING_CAP: usize = 256;
const KV_PAGE_SIZE: usize = 256;
const PROGRESSIVE_MAX_CANDS: usize = 512;

/// Choose the number of rotated weight slabs so total rotated bytes strictly exceed
/// [`COLD_LLC_MIN_BYTES`] (144 MiB > 114 MiB L2) while avoiding redundant multi-GiB duplicates
/// when a single slab is already `>= 256 MiB` (e.g. `lm_head` at 1.26 GiB).
#[must_use]
pub(crate) fn cold_llc_slab_count(bytes_per_slab: usize) -> usize {
    if bytes_per_slab >= 256 * 1024 * 1024 {
        1
    } else {
        COLD_LLC_MIN_BYTES.div_ceil(bytes_per_slab.max(1)).max(2)
    }
}

/// Theoretical decode floor in microseconds from memory bytes, peak tier bandwidth (TB/s),
/// and kernel launch count.
#[must_use]
pub(crate) fn compute_floor_us(weight_bytes: usize, peak_tb_s: f64, n_kernels: usize) -> f64 {
    let bw_us = bytes_f64(weight_bytes) / (peak_tb_s * 1e6);
    bw_us + count_f64(n_kernels) * KERNEL_LAUNCH_OVERHEAD_US
}

/// Achieved effective memory bandwidth in TB/s for a given byte volume and elapsed microseconds.
#[must_use]
pub(crate) fn compute_achieved_tb_s(weight_bytes: usize, measured_us: f64) -> f64 {
    if measured_us <= 0.0 {
        0.0
    } else {
        bytes_f64(weight_bytes) / (measured_us * 1e6)
    }
}

/// One measured decode role row in the scorecard.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct RoleScorecardRow {
    /// Machine-readable role key.
    pub role: String,
    /// Human-readable description of kernels and shapes measured.
    pub detail: String,
    /// Memory tier (`HBM3e` or `HBM3e+Grace-C2C-UVA`).
    pub tier: String,
    /// Decode batch size `M`.
    pub batch_m: usize,
    /// Full-step multiplier (40 for backbone layers, 2 for Engram, 1 for `lm_head` / `DSpark`).
    pub step_mult: usize,
    /// Number of cold-LLC rotated weight slabs.
    pub rotated_slabs: usize,
    /// Total rotated weight footprint in MiB (`>= 144 MiB` for cold LLC).
    pub rotated_mib: f64,
    /// Per-layer (or per-invocation) weight + KV bytes read.
    pub weight_bytes: usize,
    /// Full-step weight bytes (`weight_bytes * step_mult`).
    pub step_weight_bytes: usize,
    /// Theoretical per-layer floor (µs).
    pub floor_us: f64,
    /// Cold-LLC p50 measured per-layer latency (µs, CUDA events).
    pub measured_us: f64,
    /// Cold-LLC p90 per-layer latency (µs).
    pub p90_us: f64,
    /// Per-layer gap (`measured_us - floor_us`, µs).
    pub gap_us: f64,
    /// Achieved bandwidth (TB/s).
    pub achieved_tb_s: f64,
    /// Full-step theoretical floor (`floor_us * step_mult`, µs).
    pub step_floor_us: f64,
    /// Full-step measured latency (`measured_us * step_mult`, µs).
    pub step_measured_us: f64,
    /// Full-step gap (`gap_us * step_mult`, µs).
    pub step_gap_us: f64,
    /// Share of total full-step measured time (%).
    pub step_time_pct: f64,
    /// Rank by full-step gap (1 = largest gap; 0 = reference/comparison row excluded from sum).
    pub gap_rank: usize,
    /// Whether this row counts toward the primary full-step sum (excludes alternate `lm_head` / delta rows).
    pub in_step_sum: bool,
}

/// Full scorecard for one batch size `M`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct BatchScorecard {
    /// Batch size `M`.
    pub batch_m: usize,
    /// Sum of `step_floor_us` across primary backbone + `lm_head` roles (µs).
    pub total_step_floor_us: f64,
    /// Sum of `step_measured_us` across primary roles (µs).
    pub total_step_measured_us: f64,
    /// Sum of `step_gap_us` across primary roles (µs).
    pub total_step_gap_us: f64,
    /// Isolated UVA cold-expert incremental penalty across 40 layers (µs).
    pub uva_cold_penalty_step_us: f64,
    /// Rank of `uva_cold_penalty_step_us` (or `routed_moe_uva_cold`) among full-step gaps.
    pub uva_cold_gap_rank: usize,
    /// All measured role rows (sorted by `gap_rank` for display).
    pub rows: Vec<RoleScorecardRow>,
}

/// Complete JSON/Markdown receipt for `ds-bench decode-floors`.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct DecodeFloorReport {
    /// Unix timestamp of the run.
    pub timestamp_unix: u64,
    /// Free GB300 HBM at start (GiB).
    pub gb300_free_gib: f64,
    /// Total GB300 HBM (GiB).
    pub gb300_total_gib: f64,
    /// GB300 L2 cache size (MiB).
    pub l2_cache_mib: f64,
    /// Cold-LLC rotation floor (MiB).
    pub cold_llc_min_mib: f64,
    /// Peak HBM safety cap (GiB).
    pub max_bench_hbm_gib: f64,
    /// Timed iterations per role.
    pub timed_iters: usize,
    /// Scorecards per requested batch size.
    pub batches: Vec<BatchScorecard>,
}

/// Finalizes per-batch percentages, totals, and gap rankings (deterministic, pure CPU).
#[must_use]
pub(crate) fn finalize_batch_scorecard(
    batch_m: usize,
    mut rows: Vec<RoleScorecardRow>,
    uva_cold_penalty_step_us: f64,
) -> BatchScorecard {
    let total_step_floor_us: f64 = rows
        .iter()
        .filter(|r| r.in_step_sum)
        .map(|r| r.step_floor_us)
        .sum();
    let total_step_measured_us: f64 = rows
        .iter()
        .filter(|r| r.in_step_sum)
        .map(|r| r.step_measured_us)
        .sum();
    let total_step_gap_us: f64 = rows
        .iter()
        .filter(|r| r.in_step_sum)
        .map(|r| r.step_gap_us)
        .sum();

    for r in &mut rows {
        r.step_time_pct = if total_step_measured_us > 0.0 {
            100.0 * r.step_measured_us / total_step_measured_us
        } else {
            0.0
        };
    }

    // Rank primary roles by descending full-step gap_us.
    let mut ranked_indices: Vec<usize> = rows
        .iter()
        .enumerate()
        .filter(|(_, r)| r.in_step_sum)
        .map(|(i, _)| i)
        .collect();
    ranked_indices.sort_by(|&a, &b| {
        rows[b]
            .step_gap_us
            .partial_cmp(&rows[a].step_gap_us)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (rank_zero, idx) in ranked_indices.iter().enumerate() {
        rows[*idx].gap_rank = rank_zero + 1;
    }

    // Rank where the UVA cold-expert incremental penalty falls among primary role gaps.
    let uva_cold_gap_rank = rows
        .iter()
        .find(|r| r.role == "routed_moe_uva_cold_delta")
        .map_or_else(
            || {
                1 + ranked_indices
                    .iter()
                    .filter(|&&i| rows[i].step_gap_us > uva_cold_penalty_step_us)
                    .count()
            },
            |r| {
                if r.gap_rank > 0 {
                    r.gap_rank
                } else {
                    1 + ranked_indices
                        .iter()
                        .filter(|&&i| rows[i].step_gap_us > r.step_gap_us)
                        .count()
                }
            },
        );

    BatchScorecard {
        batch_m,
        total_step_floor_us,
        total_step_measured_us,
        total_step_gap_us,
        uva_cold_penalty_step_us,
        uva_cold_gap_rank,
        rows,
    }
}

/// Times a single-role GPU workload over `n_slabs` rotated cold-LLC weight slabs using GPU-side
/// `CudaEvent::new_timed()` events, returning `(p50_us, p90_us)`.
fn measure_cold_llc_p50_p90(
    stream: &CudaStream,
    n_slabs: usize,
    timed_iters: usize,
    mut launch: impl FnMut(usize) -> Result<()>,
) -> Result<(f64, f64)> {
    let warmup = n_slabs.clamp(4, 16);
    for i in 0..warmup {
        launch(i % n_slabs)?;
    }
    stream.sync()?;

    let ev_start = CudaEvent::new_timed()?;
    let ev_stop = CudaEvent::new_timed()?;
    let mut samples = Vec::with_capacity(timed_iters);
    for i in 0..timed_iters {
        let slab = i % n_slabs;
        ev_start.record(stream)?;
        launch(slab)?;
        ev_stop.record(stream)?;
        ev_stop.sync()?;
        samples.push(ev_stop.elapsed_us(&ev_start)?);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p50 = samples[samples.len() / 2];
    let p90_idx = (samples.len() * 9) / 10;
    let p90 = samples[p90_idx.min(samples.len().saturating_sub(1))];
    Ok((p50, p90))
}

struct Fp8Slab {
    weight: DeviceBuf<u8>,
    scale: DeviceBuf<u8>,
    scale_swizzled: DeviceBuf<u8>,
    n: usize,
    k: usize,
}

impl Fp8Slab {
    fn alloc(n: usize, k: usize, stream: &CudaStream) -> Result<Self> {
        let weight = DeviceBuf::<u8>::alloc(n * k)?;
        // Non-zero E4M3FN byte (0x38 = 1.0) via memset so we avoid large host Vec copies.
        check_cuda(
            // SAFETY: `weight` is a live `n * k` device allocation on `stream`.
            unsafe { ffi::ds_cuda_memset_async(weight.as_ptr().cast_mut().cast(), 0x38, n * k, stream.raw()) },
            "memset_fp8_w",
        )?;
        let scale_elems = (n / 32) * (k / 32);
        let scale = DeviceBuf::<u8>::alloc(scale_elems)?;
        check_cuda(
            // SAFETY: `scale` is a live `scale_elems` device allocation on `stream`.
            unsafe { ffi::ds_cuda_memset_async(scale.as_ptr().cast_mut().cast(), 127, scale_elems, stream.raw()) },
            "memset_fp8_sc",
        )?;
        // SAFETY: pure shape query, dereferences no pointer.
        let swizzled_bytes = unsafe { ffi::ds_fp8_swizzled_scale_bytes(kernel_i32(n), kernel_i32(k)) };
        let mut scale_swizzled = DeviceBuf::<u8>::alloc(swizzled_bytes)?;
        check_cuda(
            // SAFETY: `scale` and `scale_swizzled` are live device buffers sized for `(n, k)`.
            unsafe {
                ffi::ds_swizzle_fp8_blk32_scales(
                    scale.as_ptr(),
                    scale_swizzled.as_mut_ptr(),
                    kernel_i32(n),
                    kernel_i32(k),
                    stream.raw(),
                )
            },
            "swizzle_fp8_sc",
        )?;
        Ok(Self {
            weight,
            scale,
            scale_swizzled,
            n,
            k,
        })
    }

    fn weight_bytes(&self) -> usize {
        self.n * self.k + (self.n / 32) * (self.k / 32)
    }
}

fn alloc_bf16_filled(elems: usize, val: f32, stream: &CudaStream) -> Result<DeviceBuf<u16>> {
    let bits = bf16::from_f32(val).to_bits();
    let host = vec![bits; elems];
    DeviceBuf::from_slice(&host, stream)
}

fn alloc_bf16_zero(elems: usize, stream: &CudaStream) -> Result<DeviceBuf<u16>> {
    let buf = DeviceBuf::<u16>::alloc(elems)?;
    check_cuda(
        // SAFETY: `buf` is a live `elems * 2` byte device buffer.
        unsafe { ffi::ds_cuda_memset_async(buf.as_ptr().cast_mut().cast(), 0, elems * 2, stream.raw()) },
        "memset_bf16_zero",
    )?;
    Ok(buf)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepInclusion {
    Primary,
    Reference,
}

struct AttnSlab {
    wq_a_kv: Fp8Slab,
    q_norm: DeviceBuf<u16>,
    wq_b: Fp8Slab,
    wo_a: Fp8Slab,
    wo_b: Fp8Slab,
}

struct HcSlab {
    fn_attn: DeviceBuf<f32>,
    fn_ffn: DeviceBuf<f32>,
    scale: DeviceBuf<f32>,
    base: DeviceBuf<f32>,
    norm_w: DeviceBuf<u16>,
}

struct MtpSlab {
    wq_a_kv: Fp8Slab,
    q_norm: DeviceBuf<u16>,
    wq_b: Fp8Slab,
    wo_a: Fp8Slab,
    wo_b: Fp8Slab,
    w13: Fp8Slab,
    w2: Fp8Slab,
    exp_slab: DeviceBuf<u8>,
    exp_tbl: DeviceBuf<ffi::DsMxfp4ExpertPtrs>,
    gate_w: DeviceBuf<u16>,
    gate_b: DeviceBuf<f32>,
}

#[expect(
    clippy::too_many_arguments,
    reason = "scorecard row builder collects every measured field into RoleScorecardRow in one place"
)]
fn make_row(
    role: &str,
    detail: String,
    tier: &str,
    batch_m: usize,
    step_mult: usize,
    rotated_slabs: usize,
    rotated_bytes: usize,
    weight_bytes: usize,
    floor_us: f64,
    measured_us: f64,
    p90_us: f64,
    inclusion: StepInclusion,
) -> RoleScorecardRow {
    let gap_us = measured_us - floor_us;
    let achieved_tb_s = compute_achieved_tb_s(weight_bytes, measured_us);
    let step_mult_f = count_f64(step_mult);
    RoleScorecardRow {
        role: role.to_string(),
        detail,
        tier: tier.to_string(),
        batch_m,
        step_mult,
        rotated_slabs,
        rotated_mib: bytes_f64(rotated_bytes) / (1024.0 * 1024.0),
        weight_bytes,
        step_weight_bytes: weight_bytes * step_mult,
        floor_us,
        measured_us,
        p90_us,
        gap_us,
        achieved_tb_s,
        step_floor_us: floor_us * step_mult_f,
        step_measured_us: measured_us * step_mult_f,
        step_gap_us: gap_us * step_mult_f,
        step_time_pct: 0.0,
        gap_rank: 0,
        in_step_sum: inclusion == StepInclusion::Primary,
    }
}

/// Role 1: Attention (`wq_a_kv`, `q_norm + wq_b`, Sparse MLA dual-KV paged, `wo_a`, `wo_b`).
#[expect(clippy::too_many_lines, reason = "linear setup + cold-LLC timing of all 5 attention sub-kernels")]
fn bench_role_attention(
    stream: &CudaStream,
    m: usize,
    timed_iters: usize,
) -> Result<RoleScorecardRow> {
    let d = ds41::HIDDEN_SIZE;
    let q_lora = ds41::Q_LORA_RANK;
    let head_dim = ds41::HEAD_DIM;
    let n_heads = ds41::NUM_ATTENTION_HEADS;
    let o_groups = ds41::O_GROUPS;
    let o_lora = ds41::O_LORA_RANK;
    let qr_kv_stride = q_lora + head_dim; // 1792
    let topk = ds41::SLIDING_WINDOW + ds41::INDEX_TOPK; // 640

    let per_slab_bytes = (qr_kv_stride * d + (qr_kv_stride / 32) * (d / 32))
        + (n_heads * head_dim * q_lora + (n_heads * head_dim / 32) * (q_lora / 32) + q_lora * 2)
        + (o_groups * o_lora * (n_heads * head_dim / o_groups)
            + (o_groups * o_lora / 32) * (n_heads * head_dim / o_groups / 32))
        + (d * (o_groups * o_lora) + (d / 32) * (o_groups * o_lora / 32));
    let kv_bytes = m * (ds41::SLIDING_WINDOW * WIN_KV_BYTES + ds41::INDEX_TOPK * COMP_KV_BYTES);
    let weight_bytes = per_slab_bytes + kv_bytes;
    let n_slabs = cold_llc_slab_count(per_slab_bytes); // 2 slabs = ~242 MiB

    let mut slabs = Vec::with_capacity(n_slabs);
    for _ in 0..n_slabs {
        slabs.push(AttnSlab {
            wq_a_kv: Fp8Slab::alloc(qr_kv_stride, d, stream)?,
            q_norm: alloc_bf16_filled(q_lora, 1.0, stream)?,
            wq_b: Fp8Slab::alloc(n_heads * head_dim, q_lora, stream)?,
            wo_a: Fp8Slab::alloc(o_groups * o_lora, n_heads * head_dim / o_groups, stream)?,
            wo_b: Fp8Slab::alloc(d, o_groups * o_lora, stream)?,
        });
    }

    // Activations & paged dual-KV pools
    let h_hc = alloc_bf16_filled(m * ds41::HC_MULT * d, 0.1, stream)?;
    let pre_mix = DeviceBuf::from_slice(&vec![0.25f32; m * ds41::HC_MULT], stream)?;
    let attn_norm = alloc_bf16_filled(d, 1.0, stream)?;
    let h_norm = alloc_bf16_filled(m * d, 0.1, stream)?;
    let qr = alloc_bf16_zero(m * qr_kv_stride, stream)?;
    let q = alloc_bf16_zero(m * n_heads * head_dim, stream)?;
    let attn_out = alloc_bf16_zero(m * n_heads * head_dim, stream)?;
    let o_lora_buf = alloc_bf16_zero(m * o_groups * o_lora, stream)?;
    let sub_out = alloc_bf16_zero(m * d, stream)?;
    let attn_sink = DeviceBuf::from_slice(&vec![0.0f32; n_heads], stream)?;
    let rope_cos_sin = DeviceBuf::from_slice(&vec![1.0f32; 4096 * ds41::QK_ROPE_HEAD_DIM], stream)?;

    let win_kv = DeviceBuf::<u8>::alloc(m * WINDOW_RING_CAP * WIN_KV_BYTES)?;
    check_cuda(
        // SAFETY: `win_kv` is a live device allocation.
        unsafe {
            ffi::ds_cuda_memset_async(
                win_kv.as_ptr().cast_mut().cast(),
                0x38,
                m * WINDOW_RING_CAP * WIN_KV_BYTES,
                stream.raw(),
            )
        },
        "memset_win_kv",
    )?;
    let pages_per_seq = 4usize; // 4 * 256 = 1024 compressed tokens >= 512
    let comp_pool_bytes = m * pages_per_seq * KV_PAGE_SIZE * COMP_KV_BYTES;
    let comp_kv_pool = DeviceBuf::<u8>::alloc(comp_pool_bytes)?;
    check_cuda(
        // SAFETY: `comp_kv_pool` is a live device allocation.
        unsafe {
            ffi::ds_cuda_memset_async(
                comp_kv_pool.as_ptr().cast_mut().cast(),
                0x22,
                comp_pool_bytes,
                stream.raw(),
            )
        },
        "memset_comp_kv",
    )?;
    let mut pt_host = vec![0i32; m * pages_per_seq];
    for seq in 0..m {
        for p in 0..pages_per_seq {
            pt_host[seq * pages_per_seq + p] = kernel_i32(seq * pages_per_seq + p);
        }
    }
    let page_table = DeviceBuf::from_slice(&pt_host, stream)?;
    let seq_slots_host: Vec<i32> = (0..m).map(kernel_i32).collect();
    let d_seq_slots = DeviceBuf::from_slice(&seq_slots_host, stream)?;
    let pos_host = vec![1024i32; m];
    let d_pos_ids = DeviceBuf::from_slice(&pos_host, stream)?;
    let mut topk_host = vec![0i32; m * topk];
    for seq in 0..m {
        for j in 0..ds41::SLIDING_WINDOW {
            topk_host[seq * topk + j] = kernel_i32(j);
        }
        for j in 0..ds41::INDEX_TOPK {
            topk_host[seq * topk + ds41::SLIDING_WINDOW + j] = kernel_i32(WINDOW_RING_CAP + j);
        }
    }
    let d_topk_idxs = DeviceBuf::from_slice(&topk_host, stream)?;

    // Prime internal MXFP8 activation buffer once for M>=2 prequant `wq_a_kv`.
    if m >= 2 {
        check_cuda(
            // SAFETY: all buffers match `(m, d, hc)` and outlive `stream`.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                    h_hc.as_ptr(),
                    pre_mix.as_ptr(),
                    attn_norm.as_ptr(),
                    h_norm.as_ptr().cast_mut(),
                    kernel_i32(m),
                    kernel_i32(d),
                    kernel_i32(ds41::HC_MULT),
                    ds41::RMS_NORM_EPS,
                    stream.raw(),
                )
            },
            "prime_attn_mxfp8",
        )?;
    }

    let inv_sqrt_d = kernel_f32(head_dim).sqrt().recip();
    let (p50_us, p90_us) = measure_cold_llc_p50_p90(stream, n_slabs, timed_iters, |si| {
        let sl = &slabs[si];
        let s = stream.raw();
        if m == 1 {
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_fp8_wqa_160t_bf16(
                        h_norm.as_ptr(),
                        sl.wq_a_kv.weight.as_ptr(),
                        sl.wq_a_kv.scale.as_ptr(),
                        qr.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(sl.wq_a_kv.n),
                        kernel_i32(sl.wq_a_kv.k),
                        s,
                    )
                },
                "attn_wq_a_kv",
            )?;
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_rmsnorm_fp8_block32_gemm_bf16_strided(
                        qr.as_ptr(),
                        kernel_i32(qr_kv_stride),
                        sl.q_norm.as_ptr(),
                        sl.wq_b.weight.as_ptr(),
                        sl.wq_b.scale.as_ptr(),
                        q.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(sl.wq_b.n),
                        kernel_i32(sl.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "attn_q_norm_wq_b",
            )?;
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_bf16_paged(
                        q.as_ptr(),
                        win_kv.as_ptr(),
                        comp_kv_pool.as_ptr(),
                        page_table.as_ptr(),
                        kernel_i32(pages_per_seq),
                        d_seq_slots.as_ptr(),
                        attn_sink.as_ptr(),
                        d_topk_idxs.as_ptr(),
                        rope_cos_sin.as_ptr(),
                        d_pos_ids.as_ptr(),
                        attn_out.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(n_heads),
                        kernel_i32(head_dim),
                        kernel_i32(ds41::QK_ROPE_HEAD_DIM),
                        kernel_i32(WINDOW_RING_CAP),
                        kernel_i32(pages_per_seq * KV_PAGE_SIZE),
                        kernel_i32(topk),
                        inv_sqrt_d,
                        s,
                    )
                },
                "attn_mla_m1",
            )?;
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_grouped_wo_a_fp8_bf16(
                        attn_out.as_ptr(),
                        sl.wo_a.weight.as_ptr(),
                        sl.wo_a.scale.as_ptr(),
                        o_lora_buf.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(o_groups),
                        kernel_i32(o_lora),
                        kernel_i32(n_heads * head_dim / o_groups),
                        s,
                    )
                },
                "attn_wo_a_m1",
            )?;
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_fp8_block32_gemm_bf16(
                        o_lora_buf.as_ptr(),
                        sl.wo_b.weight.as_ptr(),
                        sl.wo_b.scale.as_ptr(),
                        sub_out.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(sl.wo_b.n),
                        kernel_i32(sl.wo_b.k),
                        s,
                    )
                },
                "attn_wo_b_m1",
            )?;
        } else {
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        sl.wq_a_kv.weight.as_ptr(),
                        sl.wq_a_kv.scale_swizzled.as_ptr(),
                        qr.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(sl.wq_a_kv.n),
                        kernel_i32(sl.wq_a_kv.k),
                        s,
                    )
                },
                "attn_wq_a_kv_mxfp8",
            )?;
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        qr.as_ptr(),
                        kernel_i32(qr_kv_stride),
                        sl.q_norm.as_ptr(),
                        sl.wq_b.weight.as_ptr(),
                        sl.wq_b.scale_swizzled.as_ptr(),
                        q.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(sl.wq_b.n),
                        kernel_i32(sl.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "attn_q_norm_wq_b_mxfp8",
            )?;
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8_paged(
                        q.as_ptr(),
                        win_kv.as_ptr(),
                        comp_kv_pool.as_ptr(),
                        page_table.as_ptr(),
                        kernel_i32(pages_per_seq),
                        d_seq_slots.as_ptr(),
                        attn_sink.as_ptr(),
                        d_topk_idxs.as_ptr(),
                        rope_cos_sin.as_ptr(),
                        d_pos_ids.as_ptr(),
                        kernel_i32(m),
                        kernel_i32(n_heads),
                        kernel_i32(head_dim),
                        kernel_i32(ds41::QK_ROPE_HEAD_DIM),
                        kernel_i32(o_groups),
                        kernel_i32(WINDOW_RING_CAP),
                        kernel_i32(pages_per_seq * KV_PAGE_SIZE),
                        kernel_i32(topk),
                        inv_sqrt_d,
                        s,
                    )
                },
                "attn_mla_mxfp8",
            )?;
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        sl.wo_a.weight.as_ptr(),
                        sl.wo_a.scale_swizzled.as_ptr(),
                        o_lora_buf.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(o_groups),
                        kernel_i32(o_lora),
                        kernel_i32(n_heads * head_dim / o_groups),
                        s,
                    )
                },
                "attn_wo_a_mxfp8",
            )?;
            check_cuda(
                // SAFETY: all device buffers match exact production Attention shapes and outlive `stream`.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        o_lora_buf.as_ptr(),
                        sl.wo_b.weight.as_ptr(),
                        sl.wo_b.scale_swizzled.as_ptr(),
                        sub_out.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(sl.wo_b.n),
                        kernel_i32(sl.wo_b.k),
                        s,
                    )
                },
                "attn_wo_b_mxfp8",
            )?;
        }
        Ok(())
    })?;

    let floor_us = compute_floor_us(weight_bytes, HBM3E_PEAK_TB_S, 5);
    Ok(make_row(
        "attention",
        "wq_a_kv + q_norm+wq_b + SparseMLA(640) + wo_a + wo_b".into(),
        "HBM3e",
        m,
        ds41::NUM_HIDDEN_LAYERS,
        n_slabs,
        n_slabs * per_slab_bytes,
        weight_bytes,
        floor_us,
        p50_us,
        p90_us,
        StepInclusion::Primary,
    ))
}

/// Role 2: HC / Norms (`hc_pre_rmsnorm`, `2x hc_mixes_sinkhorn`, `2x hc_post_pre_rmsnorm`).
#[expect(
    clippy::too_many_lines,
    reason = "linear setup + cold-LLC timing of all 5 HC/norm sub-kernels"
)]
fn bench_role_hc_norms(
    stream: &CudaStream,
    m: usize,
    timed_iters: usize,
) -> Result<RoleScorecardRow> {
    let d = ds41::HIDDEN_SIZE;
    let hc = ds41::HC_MULT;
    let hc_fn_elems = ds41::MIX_HC * (hc * d); // 24 * 20480
    let hc_fn_bytes = hc_fn_elems * 4; // f32 = 1,966,080 B
    let per_slab_bytes = 2 * hc_fn_bytes + 3 * d * 2; // ~3.96 MB
    let residual_bytes = m * hc * d * 2 * 6; // read/write HC residual across 2x post_pre + pre
    let weight_bytes = per_slab_bytes + residual_bytes;
    let n_slabs = cold_llc_slab_count(per_slab_bytes); // 37 slabs = ~146 MiB

    let scale_host = vec![0.1f32; ds41::MIX_HC];
    let base_host = vec![0.25f32; ds41::MIX_HC];
    let mut slabs = Vec::with_capacity(n_slabs);
    for _ in 0..n_slabs {
        let fn_attn = DeviceBuf::<f32>::alloc(hc_fn_elems)?;
        let fn_ffn = DeviceBuf::<f32>::alloc(hc_fn_elems)?;
        check_cuda(
            // SAFETY: live device buffer of `hc_fn_bytes`.
            unsafe { ffi::ds_cuda_memset_async(fn_attn.as_ptr().cast_mut().cast(), 0, hc_fn_bytes, stream.raw()) },
            "memset_hc_attn",
        )?;
        check_cuda(
            // SAFETY: live device buffer of `hc_fn_bytes`.
            unsafe { ffi::ds_cuda_memset_async(fn_ffn.as_ptr().cast_mut().cast(), 0, hc_fn_bytes, stream.raw()) },
            "memset_hc_ffn",
        )?;
        slabs.push(HcSlab {
            fn_attn,
            fn_ffn,
            scale: DeviceBuf::from_slice(&scale_host, stream)?,
            base: DeviceBuf::from_slice(&base_host, stream)?,
            norm_w: alloc_bf16_filled(d, 1.0, stream)?,
        });
    }

    let h_a = alloc_bf16_filled(m * hc * d, 0.1, stream)?;
    let h_b = alloc_bf16_filled(m * hc * d, 0.1, stream)?;
    let sub_out = alloc_bf16_filled(m * d, 0.05, stream)?;
    let h_norm = alloc_bf16_zero(m * d, stream)?;
    let pm_a = DeviceBuf::from_slice(&vec![0.25f32; m * hc], stream)?;
    let pm_b = DeviceBuf::from_slice(&vec![0.25f32; m * hc], stream)?;
    let post_mix = DeviceBuf::from_slice(&vec![0.25f32; m * hc], stream)?;
    let comb_mix = DeviceBuf::from_slice(&vec![0.25f32; m * hc * hc], stream)?;
    let moe_partial = DeviceBuf::from_slice(&vec![0.01f32; m * ds41::NUM_EXPERTS_PER_TOK * d], stream)?;

    let (p50_us, p90_us) = measure_cold_llc_p50_p90(stream, n_slabs, timed_iters, |si| {
        let sl = &slabs[si];
        let s = stream.raw();
        // 1. hc_pre_rmsnorm (measured explicitly; in steady-state layers this is fused into post_pre)
        if m >= 2 {
            check_cuda(
                // SAFETY: all buffers match `(m, d, hc)` and outlive `stream`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                        h_a.as_ptr(),
                        pm_a.as_ptr(),
                        sl.norm_w.as_ptr(),
                        h_norm.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(d),
                        kernel_i32(hc),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "hc_pre_rmsnorm",
            )?;
        } else {
            check_cuda(
                // SAFETY: all buffers match `(m, d, hc)` and outlive `stream`.
                unsafe {
                    ffi::ds_hc_pre_rmsnorm_bf16(
                        h_a.as_ptr(),
                        pm_a.as_ptr(),
                        sl.norm_w.as_ptr(),
                        h_norm.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(d),
                        kernel_i32(hc),
                        ds41::RMS_NORM_EPS,
                        s,
                    )
                },
                "hc_pre_rmsnorm",
            )?;
        }
        // 2. hc_attn_mixes_sinkhorn
        check_cuda(
            // SAFETY: all buffers match `(m, d, hc)` and outlive `stream`.
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                    h_a.as_ptr(),
                    sl.fn_attn.as_ptr(),
                    sl.scale.as_ptr(),
                    sl.base.as_ptr(),
                    pm_b.as_ptr().cast_mut(),
                    post_mix.as_ptr().cast_mut(),
                    comb_mix.as_ptr().cast_mut(),
                    0,
                    kernel_i32(m),
                    ds41::RMS_NORM_EPS,
                    ds41::HC_EPS,
                    s,
                )
            },
            "hc_mixes_attn",
        )?;
        // 3. hc_post_attn + pre_ffn_norm
        check_cuda(
            // SAFETY: all buffers match `(m, d, hc)` and outlive `stream`.
            unsafe {
                ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                    sub_out.as_ptr(),
                    std::ptr::null_mut(),
                    h_a.as_ptr(),
                    post_mix.as_ptr(),
                    comb_mix.as_ptr(),
                    h_b.as_ptr().cast_mut(),
                    pm_b.as_ptr(),
                    sl.norm_w.as_ptr(),
                    h_norm.as_ptr().cast_mut(),
                    kernel_i32(m),
                    0,
                    0,
                    if m >= 2 { 3 } else { 0 },
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "hc_post_attn_pre_ffn",
        )?;
        // 4. hc_ffn_mixes_sinkhorn
        check_cuda(
            // SAFETY: all buffers match `(m, d, hc)` and outlive `stream`.
            unsafe {
                ffi::ds_hc_mixes_sinkhorn_fused_bf16(
                    h_b.as_ptr(),
                    sl.fn_ffn.as_ptr(),
                    sl.scale.as_ptr(),
                    sl.base.as_ptr(),
                    pm_a.as_ptr().cast_mut(),
                    post_mix.as_ptr().cast_mut(),
                    comb_mix.as_ptr().cast_mut(),
                    0,
                    kernel_i32(m),
                    ds41::RMS_NORM_EPS,
                    ds41::HC_EPS,
                    s,
                )
            },
            "hc_mixes_ffn",
        )?;
        // 5. hc_post_ffn + pre_next_attn_norm
        check_cuda(
            // SAFETY: all buffers match `(m, d, hc)` and outlive `stream`.
            unsafe {
                ffi::ds_hc_post_pre_rmsnorm_5120_bf16(
                    sub_out.as_ptr(),
                    moe_partial.as_ptr().cast_mut(),
                    h_b.as_ptr(),
                    post_mix.as_ptr(),
                    comb_mix.as_ptr(),
                    h_a.as_ptr().cast_mut(),
                    pm_a.as_ptr(),
                    sl.norm_w.as_ptr(),
                    h_norm.as_ptr().cast_mut(),
                    kernel_i32(m),
                    2,
                    kernel_i32(ds41::NUM_EXPERTS_PER_TOK),
                    if m >= 2 { 2 } else { 0 },
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "hc_post_ffn_pre_next",
        )?;
        Ok(())
    })?;

    let floor_us = compute_floor_us(weight_bytes, HBM3E_PEAK_TB_S, 5);
    Ok(make_row(
        "hc_norms",
        "hc_pre_rmsnorm + 2x hc_mixes_sinkhorn + 2x hc_post_pre_rmsnorm".into(),
        "HBM3e",
        m,
        ds41::NUM_HIDDEN_LAYERS,
        n_slabs,
        n_slabs * per_slab_bytes,
        weight_bytes,
        floor_us,
        p50_us,
        p90_us,
        StepInclusion::Primary,
    ))
}

/// Role 3: Shared expert (`shared_w13`, `swiglu`, `shared_w2`).
#[expect(
    clippy::too_many_lines,
    reason = "linear setup + cold-LLC timing of shared_w13, swiglu, and shared_w2"
)]
fn bench_role_shared_expert(
    stream: &CudaStream,
    m: usize,
    timed_iters: usize,
) -> Result<RoleScorecardRow> {
    let d = ds41::HIDDEN_SIZE;
    let inter = ds41::MOE_INTERMEDIATE_SIZE;
    let per_slab_bytes = (2 * inter * d + (2 * inter / 32) * (d / 32))
        + (d * inter + (d / 32) * (inter / 32)); // 35,424,000 B
    let n_slabs = cold_llc_slab_count(per_slab_bytes); // 5 slabs = ~169 MiB

    let mut slabs = Vec::with_capacity(n_slabs);
    for _ in 0..n_slabs {
        slabs.push((
            Fp8Slab::alloc(2 * inter, d, stream)?,
            Fp8Slab::alloc(d, inter, stream)?,
        ));
    }

    let h_norm = alloc_bf16_filled(m * d, 0.1, stream)?;
    let ffn_gate = alloc_bf16_zero(m * 2 * inter, stream)?;
    let ffn_act = alloc_bf16_zero(m * inter, stream)?;
    let sub_out = alloc_bf16_zero(m * d, stream)?;

    let (p50_us, p90_us) = measure_cold_llc_p50_p90(stream, n_slabs, timed_iters, |si| {
        let (w13, w2) = &slabs[si];
        let s = stream.raw();
        if m == 1 {
            check_cuda(
                // SAFETY: all device buffers match `(m, 2*inter, d)` and outlive `stream`.
                unsafe {
                    ffi::ds_fp8_block32_gemm_bf16(
                        h_norm.as_ptr(),
                        w13.weight.as_ptr(),
                        w13.scale.as_ptr(),
                        ffn_gate.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(w13.n),
                        kernel_i32(w13.k),
                        s,
                    )
                },
                "shared_w13_m1",
            )?;
            check_cuda(
                // SAFETY: `ffn_gate` and `ffn_act` match `(m, inter)` and outlive `stream`.
                unsafe {
                    ffi::ds_swiglu_stacked_bf16(
                        ffn_gate.as_ptr(),
                        ffn_act.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(inter),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "shared_swiglu_m1",
            )?;
            check_cuda(
                // SAFETY: all device buffers match `(m, d, inter)` and outlive `stream`.
                unsafe {
                    ffi::ds_fp8_block32_gemm_bf16(
                        ffn_act.as_ptr(),
                        w2.weight.as_ptr(),
                        w2.scale.as_ptr(),
                        sub_out.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(w2.n),
                        kernel_i32(w2.k),
                        s,
                    )
                },
                "shared_w2_m1",
            )?;
        } else {
            check_cuda(
                // SAFETY: all device buffers match `(m, 2*inter, d)` and outlive `stream`.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                        h_norm.as_ptr(),
                        w13.weight.as_ptr(),
                        w13.scale_swizzled.as_ptr(),
                        ffn_gate.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(w13.n),
                        kernel_i32(w13.k),
                        s,
                    )
                },
                "shared_w13_mxfp8",
            )?;
            check_cuda(
                // SAFETY: `ffn_gate` matches `(m, 2*inter)` and outlives `stream`.
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        ffn_gate.as_ptr(),
                        kernel_i32(m),
                        kernel_i32(inter),
                        ds41::SWIGLU_LIMIT,
                        s,
                    )
                },
                "shared_swiglu_mxfp8",
            )?;
            check_cuda(
                // SAFETY: all device buffers match `(m, d, inter)` and outlive `stream`.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        w2.weight.as_ptr(),
                        w2.scale_swizzled.as_ptr(),
                        sub_out.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(w2.n),
                        kernel_i32(w2.k),
                        s,
                    )
                },
                "shared_w2_mxfp8",
            )?;
        }
        Ok(())
    })?;

    let floor_us = compute_floor_us(per_slab_bytes, HBM3E_PEAK_TB_S, 3);
    Ok(make_row(
        "shared_expert",
        "shared_w13(4608x5120) + swiglu + shared_w2(5120x2304)".into(),
        "HBM3e",
        m,
        ds41::NUM_HIDDEN_LAYERS,
        n_slabs,
        n_slabs * per_slab_bytes,
        per_slab_bytes,
        floor_us,
        p50_us,
        p90_us,
        StepInclusion::Primary,
    ))
}

/// Build an expert descriptor pointing into a contiguous `EXP_STRIDE` slab at slot `slot_idx`.
unsafe fn expert_ptrs_at(base: *const u8, slot_idx: usize, is_hbm: i32) -> ffi::DsMxfp4ExpertPtrs {
    // SAFETY: caller guarantees `slot_idx` is in-bounds of the allocated slab.
    let e = unsafe { base.add(slot_idx * EXP_STRIDE) };
    // SAFETY: `EXP_W1_OFF < EXP_STRIDE` stays inside this expert slot.
    let w1 = unsafe { e.add(EXP_W1_OFF) };
    // SAFETY: `EXP_W1_SC_OFF < EXP_STRIDE` stays inside this expert slot.
    let w1_scale = unsafe { e.add(EXP_W1_SC_OFF) };
    // SAFETY: `EXP_W2_OFF < EXP_STRIDE` stays inside this expert slot.
    let w2 = unsafe { e.add(EXP_W2_OFF) };
    // SAFETY: `EXP_W2_SC_OFF < EXP_STRIDE` stays inside this expert slot.
    let w2_scale = unsafe { e.add(EXP_W2_SC_OFF) };
    // SAFETY: `EXP_W3_OFF < EXP_STRIDE` stays inside this expert slot.
    let w3 = unsafe { e.add(EXP_W3_OFF) };
    // SAFETY: `EXP_W3_SC_OFF < EXP_STRIDE` stays inside this expert slot.
    let w3_scale = unsafe { e.add(EXP_W3_SC_OFF) };
    ffi::DsMxfp4ExpertPtrs {
        w1,
        w1_scale,
        w2,
        w2_scale,
        w3,
        w3_scale,
        is_hbm,
    }
}

/// Roles 4 & 5: Routed HBM `MoE` (100% `HBM3e`) AND Routed UVA Cold Experts (~17.2% Grace-C2C UVA
/// cold-miss rate = `2,640 / 15,360` experts) plus isolated UVA cold-expert incremental penalty.
#[expect(clippy::too_many_lines, reason = "builds deterministic multi-token routing for both 100% HBM and 17.2% UVA cold-miss benchmarks")]
fn bench_roles_routed_moe(
    stream: &CudaStream,
    m: usize,
    timed_iters: usize,
) -> Result<(RoleScorecardRow, RoleScorecardRow, RoleScorecardRow, f64)> {
    let d = ds41::HIDDEN_SIZE;
    let inter = ds41::MOE_INTERMEDIATE_SIZE;
    let n_exp = ds41::N_ROUTED_EXPERTS; // 384
    let topk = ds41::NUM_EXPERTS_PER_TOK; // 6

    // Realistic unique active experts per layer at batch M (coding traffic skew):
    // M=1: 6 unique (1 cold = 16.7%); M=6: 30 unique (5 cold = 16.7%); M=16: 64 unique (11 cold = 17.2%).
    let (unique_experts, cold_experts) = match m {
        1 => (6usize, 1usize),
        2..=8 => ((m * topk * 5) / 6, ((m * topk * 5) / 6).div_ceil(6)),
        _ => (64usize, 11usize),
    };
    let hbm_experts_in_mix = unique_experts - cold_experts;
    let per_slab_expert_bytes = unique_experts * EXP_STRIDE;
    let n_slabs = cold_llc_slab_count(per_slab_expert_bytes); // 2 slabs at M=1 (225 MiB), 1 slab at M=6 (538 MiB) / M=16 (1.12 GiB)
    let total_hbm_experts = n_slabs * unique_experts;
    ensure!(
        total_hbm_experts * EXP_STRIDE < MAX_BENCH_HBM_BYTES - 256 * 1024 * 1024,
        "MoE HBM slab exceeds 2.5 GiB safety cap"
    );

    // Allocate HBM expert slab (all unique experts * n_slabs) and Grace-UVA cold expert slab.
    let hbm_slab = DeviceBuf::<u8>::alloc(total_hbm_experts * EXP_STRIDE)?;
    check_cuda(
        // SAFETY: `hbm_slab` is a live device allocation.
        unsafe {
            ffi::ds_cuda_memset_async(
                hbm_slab.as_ptr().cast_mut().cast(),
                0x22,
                total_hbm_experts * EXP_STRIDE,
                stream.raw(),
            )
        },
        "memset_moe_hbm_slab",
    )?;
    let total_uva_experts = n_slabs * cold_experts;
    let uva_slab = UvaPinnedBuf::<u8>::from_slice(&vec![0x22u8; total_uva_experts * EXP_STRIDE])?;

    // Construct deterministic `h_norm` + `gate_weight` so token `t` selects 6 distinct experts
    // spanning exactly `0..unique_experts` across the batch (spread evenly so cold experts are hit!).
    let mut h_norm_host = vec![0u16; m * d];
    let mut gate_w_host = vec![0u16; n_exp * d];
    for t in 0..m {
        // Orthogonal one-hot basis per token in dims `0..m`
        h_norm_host[t * d + t] = bf16::from_f32(1.0).to_bits();
        for k_i in 0..topk {
            let e_id = (t * (unique_experts / m.max(1)).max(1) + k_i) % unique_experts;
            gate_w_host[e_id * d + t] = bf16::from_f32(4.0).to_bits();
        }
    }
    let h_norm = DeviceBuf::from_slice(&h_norm_host, stream)?;
    let gate_w = DeviceBuf::from_slice(&gate_w_host, stream)?;
    let gate_bias = DeviceBuf::from_slice(&vec![0.0f32; n_exp], stream)?;

    // Prime internal `moe_f16` activation buffer for `2..=16` via `ds_hc_pre_rmsnorm_bf16_and_moe_f16`.
    if (2..=16).contains(&m) {
        let h_hc = alloc_bf16_filled(m * ds41::HC_MULT * d, 0.1, stream)?;
        let pm = DeviceBuf::from_slice(&vec![0.25f32; m * ds41::HC_MULT], stream)?;
        let norm_w = alloc_bf16_filled(d, 1.0, stream)?;
        let h_tmp = alloc_bf16_zero(m * d, stream)?;
        check_cuda(
            // SAFETY: all buffers match `(m, d, hc)` and outlive `stream`.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_bf16_and_moe_f16(
                    h_hc.as_ptr(),
                    pm.as_ptr(),
                    norm_w.as_ptr(),
                    h_tmp.as_ptr().cast_mut(),
                    kernel_i32(m),
                    kernel_i32(d),
                    kernel_i32(ds41::HC_MULT),
                    ds41::RMS_NORM_EPS,
                    stream.raw(),
                )
            },
            "prime_moe_f16",
        )?;
    }

    // Build per-slab expert pointer tables for (A) 100% HBM and (B) 17.2% UVA cold mix.
    let mut hbm_tables = Vec::with_capacity(n_slabs);
    let mut mix_tables = Vec::with_capacity(n_slabs);
    let mut hbm_masks = Vec::with_capacity(n_slabs);
    let mut mix_masks = Vec::with_capacity(n_slabs);

    for si in 0..n_slabs {
        let mut tbl_hbm = Vec::with_capacity(n_exp);
        let mut tbl_mix = Vec::with_capacity(n_exp);
        let mut mask_hbm = [u64::MAX; 6];
        let mut mask_mix = [u64::MAX; 6];
        for e in 0..n_exp {
            let hbm_slot = si * unique_experts + (e % unique_experts);
            // SAFETY: `hbm_slot < total_hbm_experts`.
            let p_hbm = unsafe { expert_ptrs_at(hbm_slab.as_ptr(), hbm_slot, 1) };
            tbl_hbm.push(p_hbm);
            if e < cold_experts {
                let uva_slot = si * cold_experts + e;
                // SAFETY: `uva_slot < total_uva_experts`.
                let p_uva = unsafe { expert_ptrs_at(uva_slab.as_ptr(), uva_slot, 0) };
                tbl_mix.push(p_uva);
                mask_mix[e >> 6] &= !(1u64 << (e & 63));
            } else {
                tbl_mix.push(p_hbm);
            }
        }
        // Keep unused experts marked in-HBM for mask_hbm.
        mask_hbm[0] |= 1;
        hbm_tables.push(DeviceBuf::from_slice(&tbl_hbm, stream)?);
        mix_tables.push(DeviceBuf::from_slice(&tbl_mix, stream)?);
        hbm_masks.push(DeviceBuf::from_slice(&mask_hbm, stream)?);
        mix_masks.push(DeviceBuf::from_slice(&mask_mix, stream)?);
    }

    let miss_out = UvaPinnedBuf::from_slice(&[-1i32; 8])?;
    let used_out = UvaPinnedBuf::from_slice(&[0u64; 6])?;
    let gate_logits = DeviceBuf::<f32>::alloc(m * n_exp)?;
    let moe_weights = DeviceBuf::<f32>::alloc(m * topk)?;
    let moe_indices = DeviceBuf::<i32>::alloc(m * topk)?;
    let moe_act = alloc_bf16_zero(m * topk * inter, stream)?;
    let moe_w2_partial = DeviceBuf::<f32>::alloc(m * topk * d)?;
    let moe_group_ws = DeviceBuf::<i32>::alloc(4096)?;

    let run_moe = |tables: &[DeviceBuf<ffi::DsMxfp4ExpertPtrs>],
                   masks: &[DeviceBuf<u64>],
                   si: usize|
     -> Result<()> {
        let s = stream.raw();
        check_cuda(
            // SAFETY: all router buffers match `(m, 384, 5120)` and outlive `stream`.
            unsafe {
                ffi::ds_ffn_router_hc_megakernel(
                    h_norm.as_ptr(),
                    gate_w.as_ptr(),
                    gate_bias.as_ptr(),
                    tables[si].as_ptr(),
                    masks[si].as_ptr(),
                    miss_out.as_ptr().cast_mut(),
                    used_out.as_ptr().cast_mut(),
                    gate_logits.as_ptr().cast_mut(),
                    moe_weights.as_ptr().cast_mut(),
                    moe_indices.as_ptr().cast_mut(),
                    moe_group_ws.as_ptr().cast_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    0,
                    kernel_i32(m),
                    ds41::ROUTED_SCALING_FACTOR,
                    ds41::RMS_NORM_EPS,
                    ds41::HC_EPS,
                    s,
                )
            },
            "moe_router",
        )?;
        check_cuda(
            // SAFETY: all grouped MoE buffers match `(m, topk=6, 384, 5120, 2304)` and outlive `stream`.
            unsafe {
                ffi::ds_moe_grouped_mxfp4_forward(
                    if (2..=16).contains(&m) { std::ptr::null() } else { h_norm.as_ptr() },
                    tables[si].as_ptr(),
                    if (2..=16).contains(&m) { std::ptr::null() } else { moe_indices.as_ptr() },
                    moe_weights.as_ptr(),
                    moe_act.as_ptr().cast_mut(),
                    std::ptr::null_mut(),
                    moe_w2_partial.as_ptr().cast_mut(),
                    moe_group_ws.as_ptr().cast_mut(),
                    std::ptr::null_mut(),
                    kernel_i32(m),
                    kernel_i32(topk),
                    kernel_i32(n_exp),
                    kernel_i32(d),
                    kernel_i32(inter),
                    ds41::SWIGLU_LIMIT,
                    s,
                )
            },
            "moe_grouped_forward",
        )
    };

    let (hbm_p50, hbm_p90) = measure_cold_llc_p50_p90(stream, n_slabs, timed_iters, |si| {
        run_moe(&hbm_tables, &hbm_masks, si)
    })?;
    let (mix_p50, mix_p90) = measure_cold_llc_p50_p90(stream, n_slabs, timed_iters, |si| {
        run_moe(&mix_tables, &mix_masks, si)
    })?;

    let router_bytes = n_exp * d * 2 + n_exp * 4;
    let total_bytes = router_bytes + per_slab_expert_bytes;
    let hbm_floor_us = compute_floor_us(total_bytes, HBM3E_PEAK_TB_S, 2);

    // For UVA cold mix: HBM portion at 8.0 TB/s + UVA cold portion at 0.45 TB/s (NVLink-C2C).
    let hbm_part_bytes = router_bytes + hbm_experts_in_mix * EXP_STRIDE;
    let uva_part_bytes = cold_experts * EXP_STRIDE;
    let mix_c2c_floor_us = bytes_f64(hbm_part_bytes) / (HBM3E_PEAK_TB_S * 1e6)
        + bytes_f64(uva_part_bytes) / (NVLINK_C2C_PEAK_TB_S * 1e6)
        + 2.0 * KERNEL_LAUNCH_OVERHEAD_US;

    let cold_pct = 100.0 * count_f64(cold_experts) / count_f64(unique_experts);

    // Role 4: Pure HBM MoE (primary step sum uses HBM MoE + UVA cold delta so both are ranked cleanly!)
    let row_hbm = make_row(
        "routed_moe_hbm",
        format!("router + grouped MXFP4 MoE ({unique_experts} unique HBM experts)"),
        "HBM3e",
        m,
        ds41::NUM_HIDDEN_LAYERS,
        n_slabs,
        n_slabs * per_slab_expert_bytes,
        total_bytes,
        hbm_floor_us,
        hbm_p50,
        hbm_p90,
        StepInclusion::Primary,
    );

    // Role 5a: Isolated UVA cold-expert incremental penalty (`mix - hbm`), included in step sum!
    // Its theoretical floor if those cold experts were promoted to HBM is 0 µs incremental penalty.
    let delta_p50 = (mix_p50 - hbm_p50).max(0.0);
    let delta_p90 = (mix_p90 - hbm_p90).max(0.0);
    let row_uva_delta = make_row(
        "routed_moe_uva_cold_delta",
        format!(
            "incremental UVA C2C penalty ({cold_experts}/{unique_experts} = {cold_pct:.1}% cold vs HBM)"
        ),
        "Grace-C2C-UVA",
        m,
        ds41::NUM_HIDDEN_LAYERS,
        n_slabs,
        n_slabs * uva_part_bytes,
        uva_part_bytes,
        0.0,
        delta_p50,
        delta_p90,
        StepInclusion::Primary,
    );

    // Role 5b: Full mixed MoE (HBM + 17.2% UVA cold experts) against C2C-aware floor (reference row).
    let row_uva_mix = make_row(
        "routed_moe_uva_cold_total",
        format!(
            "router + grouped MoE ({hbm_experts_in_mix} HBM + {cold_experts} UVA C2C @ 0.45 TB/s floor)"
        ),
        "HBM3e+Grace-C2C-UVA",
        m,
        ds41::NUM_HIDDEN_LAYERS,
        n_slabs,
        n_slabs * per_slab_expert_bytes,
        total_bytes,
        mix_c2c_floor_us,
        mix_p50,
        mix_p90,
        StepInclusion::Reference,
    );

    let penalty_step_us = delta_p50 * count_f64(ds41::NUM_HIDDEN_LAYERS);
    Ok((row_hbm, row_uva_delta, row_uva_mix, penalty_step_us))
}

/// Role 6: Engram (`engram.wkv` `[25600, 6144]` FP8 + `ds_engram_gate_bf16`, layers 1 & 14 -> x2).
fn bench_role_engram(
    stream: &CudaStream,
    m: usize,
    timed_iters: usize,
) -> Result<RoleScorecardRow> {
    let d = ds41::HIDDEN_SIZE;
    let hc = ds41::HC_MULT;
    let eng_k = ds41::ENGRAM_HASH_COLS * ds41::ENGRAM_HEAD_DIM; // 24 * 256 = 6144
    let eng_n = (hc + 1) * d; // 25600
    let per_slab_bytes = eng_n * eng_k + (eng_n / 32) * (eng_k / 32) + 2 * hc * d * 2; // ~157.5 MB
    let n_slabs = cold_llc_slab_count(per_slab_bytes); // 2 slabs = ~300 MiB

    let mut slabs = Vec::with_capacity(n_slabs);
    for _ in 0..n_slabs {
        slabs.push((
            Fp8Slab::alloc(eng_n, eng_k, stream)?,
            alloc_bf16_filled(hc * d, 1.0, stream)?,
            alloc_bf16_filled(hc * d, 1.0, stream)?,
        ));
    }

    let emb_uva = UvaPinnedBuf::from_slice(&vec![bf16::from_f32(0.1).to_bits(); m * eng_k])?;
    let kv_proj = alloc_bf16_zero(m * eng_n, stream)?;
    let h_a = alloc_bf16_filled(m * hc * d, 0.1, stream)?;

    let (p50_us, p90_us) = measure_cold_llc_p50_p90(stream, n_slabs, timed_iters, |si| {
        let (wkv, qw, kw) = &slabs[si];
        let s = stream.raw();
        if m == 1 {
            check_cuda(
                // SAFETY: all device/UVA buffers match `(m, 25600, 6144)` and outlive `stream`.
                unsafe {
                    ffi::ds_fp8_block32_gemm_bf16(
                        emb_uva.as_ptr(),
                        wkv.weight.as_ptr(),
                        wkv.scale.as_ptr(),
                        kv_proj.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(wkv.n),
                        kernel_i32(wkv.k),
                        s,
                    )
                },
                "engram_wkv",
            )?;
        } else {
            check_cuda(
                // SAFETY: all device/UVA buffers match `(m, 25600, 6144)` and outlive `stream`.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        emb_uva.as_ptr(),
                        wkv.weight.as_ptr(),
                        wkv.scale_swizzled.as_ptr(),
                        kv_proj.as_ptr().cast_mut(),
                        kernel_i32(m),
                        kernel_i32(wkv.n),
                        kernel_i32(wkv.k),
                        s,
                    )
                },
                "engram_wkv",
            )?;
        }
        check_cuda(
            // SAFETY: all buffers match `(m, d, hc)` and outlive `stream`.
            unsafe {
                ffi::ds_engram_gate_bf16(
                    h_a.as_ptr().cast_mut(),
                    kv_proj.as_ptr(),
                    qw.as_ptr(),
                    kw.as_ptr(),
                    kernel_i32(m),
                    kernel_i32(d),
                    kernel_i32(hc),
                    ds41::RMS_NORM_EPS,
                    s,
                )
            },
            "engram_gate",
        )
    })?;

    let floor_us = compute_floor_us(per_slab_bytes, HBM3E_PEAK_TB_S, 2);
    Ok(make_row(
        "engram",
        "engram.wkv(25600x6144 FP8) + engram_gate (L1 & L14)".into(),
        "HBM3e",
        m,
        ds41::ENGRAM_LAYER_IDS.len(),
        n_slabs,
        n_slabs * per_slab_bytes,
        per_slab_bytes,
        floor_us,
        p50_us,
        p90_us,
        StepInclusion::Primary,
    ))
}

/// Role 7: `DSpark` drafting (3-layer MTP at B=5 + `lm_head` + 5x Markov + confidence head).
///
/// Measured in two HBM-bounded phases so peak HBM stays `<= 1.6 GiB` while every single weight
/// read is strictly cold-LLC (`> 144 MiB` rotated for MTP; `1.26 GiB` for `lm_head` + `132 MiB` Markov).
#[expect(clippy::too_many_lines, reason = "measures both 3-layer MTP body and lm_head+Markov+confidence tail")]
fn bench_role_dspark_draft(
    stream: &CudaStream,
    batch_m: usize,
    timed_iters: usize,
) -> Result<RoleScorecardRow> {
    let block = ds41::DSPARK_BLOCK_SIZE; // 5 draft tokens per stream
    let hidden = ds41::HIDDEN_SIZE;
    let hc = ds41::HC_MULT;
    let inter = ds41::MOE_INTERMEDIATE_SIZE;
    let vocab = ds41::VOCAB_SIZE;
    let m_rank = ds41::DSPARK_MARKOV_RANK;
    let m_exp = ds41::DSPARK_N_ROUTED_EXPERTS; // 128
    let m_topk = ds41::DSPARK_NUM_EXPERTS_PER_TOK; // 3
    let unique_mtp_exp = 12usize; // ~12 unique experts across B=5 * topk=3

    // Phase 1: 1 MTP layer rotated across 2 slabs (~760 MiB total -> 100% cold-LLC), scaled x3.
    let qr_kv_stride = ds41::Q_LORA_RANK + ds41::HEAD_DIM;
    let n_heads = ds41::NUM_ATTENTION_HEADS;
    let head_dim = ds41::HEAD_DIM;
    let o_groups = ds41::O_GROUPS;
    let o_lora = ds41::O_LORA_RANK;

    let mtp_layer_bytes;
    let (mtp_1layer_p50, mtp_1layer_p90) = {
        let n_slabs = 2usize;
        let mut slabs = Vec::with_capacity(n_slabs);
        let mut gate_w_host = vec![0u16; m_exp * hidden];
        for t in 0..block {
            for k_i in 0..m_topk {
                let e_id = (t * 2 + k_i) % unique_mtp_exp;
                gate_w_host[e_id * hidden + t] = bf16::from_f32(4.0).to_bits();
            }
        }
        for _ in 0..n_slabs {
            let exp_slab = DeviceBuf::<u8>::alloc(unique_mtp_exp * EXP_STRIDE)?;
            check_cuda(
                // SAFETY: live device allocation.
                unsafe {
                    ffi::ds_cuda_memset_async(
                        exp_slab.as_ptr().cast_mut().cast(),
                        0x22,
                        unique_mtp_exp * EXP_STRIDE,
                        stream.raw(),
                    )
                },
                "memset_mtp_exp",
            )?;
            let mut tbl = Vec::with_capacity(m_exp);
            for e in 0..m_exp {
                // SAFETY: `e % unique_mtp_exp < unique_mtp_exp`.
                tbl.push(unsafe { expert_ptrs_at(exp_slab.as_ptr(), e % unique_mtp_exp, 1) });
            }
            slabs.push(MtpSlab {
                wq_a_kv: Fp8Slab::alloc(qr_kv_stride, hidden, stream)?,
                q_norm: alloc_bf16_filled(ds41::Q_LORA_RANK, 1.0, stream)?,
                wq_b: Fp8Slab::alloc(n_heads * head_dim, ds41::Q_LORA_RANK, stream)?,
                wo_a: Fp8Slab::alloc(o_groups * o_lora, n_heads * head_dim / o_groups, stream)?,
                wo_b: Fp8Slab::alloc(hidden, o_groups * o_lora, stream)?,
                w13: Fp8Slab::alloc(2 * inter, hidden, stream)?,
                w2: Fp8Slab::alloc(hidden, inter, stream)?,
                exp_slab,
                exp_tbl: DeviceBuf::from_slice(&tbl, stream)?,
                gate_w: DeviceBuf::from_slice(&gate_w_host, stream)?,
                gate_b: DeviceBuf::from_slice(&vec![0.0f32; m_exp], stream)?,
            });
        }
        let s0 = &slabs[0];
        mtp_layer_bytes = s0.wq_a_kv.weight_bytes()
            + s0.wq_b.weight_bytes()
            + s0.wo_a.weight_bytes()
            + s0.wo_b.weight_bytes()
            + s0.w13.weight_bytes()
            + s0.w2.weight_bytes()
            + unique_mtp_exp * EXP_STRIDE
            + m_exp * hidden * 2;

        let mut h_norm_host = vec![0u16; block * hidden];
        for t in 0..block {
            h_norm_host[t * hidden + t] = bf16::from_f32(1.0).to_bits();
        }
        let h_norm = DeviceBuf::from_slice(&h_norm_host, stream)?;
        let h_hc = alloc_bf16_filled(block * hc * hidden, 0.1, stream)?;
        let pm = DeviceBuf::from_slice(&vec![0.25f32; block * hc], stream)?;
        let norm_w = alloc_bf16_filled(hidden, 1.0, stream)?;
        let qr = alloc_bf16_zero(block * qr_kv_stride, stream)?;
        let q_buf = alloc_bf16_zero(block * n_heads * head_dim, stream)?;
        let o_lora_buf = alloc_bf16_zero(block * o_groups * o_lora, stream)?;
        let sub_out = alloc_bf16_zero(block * hidden, stream)?;
        let ffn_gate = alloc_bf16_zero(block * 2 * inter, stream)?;
        let attn_sink = DeviceBuf::from_slice(&vec![0.0f32; n_heads], stream)?;
        let rope_sw = DeviceBuf::from_slice(&vec![1.0f32; 4096 * ds41::QK_ROPE_HEAD_DIM], stream)?;
        let win_kv = DeviceBuf::<u8>::alloc(WINDOW_RING_CAP * WIN_KV_BYTES)?;
        let self_kv = DeviceBuf::<u8>::alloc(block * COMP_KV_BYTES)?;
        let d_slots = DeviceBuf::from_slice(&vec![0i32; block], stream)?;
        let d_pos = DeviceBuf::from_slice(&[100i32, 101, 102, 103, 104], stream)?;
        let topk_dspark = ds41::SLIDING_WINDOW + block;
        let topk_host: Vec<i32> = (0..block * topk_dspark).map(|i| kernel_i32(i % ds41::SLIDING_WINDOW)).collect();
        let d_topk = DeviceBuf::from_slice(&topk_host, stream)?;
        let gate_logits = DeviceBuf::<f32>::alloc(block * m_exp)?;
        let moe_w = DeviceBuf::<f32>::alloc(block * m_topk)?;
        let moe_i = DeviceBuf::<i32>::alloc(block * m_topk)?;
        let moe_act = alloc_bf16_zero(block * m_topk * inter, stream)?;
        let moe_p = DeviceBuf::<f32>::alloc(block * m_topk * hidden)?;
        let moe_ws = DeviceBuf::<i32>::alloc(4096)?;

        // Prime prequant buffers
        check_cuda(
            // SAFETY: buffers match `(block, hidden, hc)`.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_mxfp8_bf16(
                    h_hc.as_ptr(),
                    pm.as_ptr(),
                    norm_w.as_ptr(),
                    sub_out.as_ptr().cast_mut(),
                    kernel_i32(block),
                    kernel_i32(hidden),
                    kernel_i32(hc),
                    ds41::RMS_NORM_EPS,
                    stream.raw(),
                )
            },
            "prime_mtp_mxfp8",
        )?;
        check_cuda(
            // SAFETY: buffers match `(block, hidden, hc)`.
            unsafe {
                ffi::ds_hc_pre_rmsnorm_bf16_and_moe_f16(
                    h_hc.as_ptr(),
                    pm.as_ptr(),
                    norm_w.as_ptr(),
                    sub_out.as_ptr().cast_mut(),
                    kernel_i32(block),
                    kernel_i32(hidden),
                    kernel_i32(hc),
                    ds41::RMS_NORM_EPS,
                    stream.raw(),
                )
            },
            "prime_mtp_moe_f16",
        )?;

        let inv_sqrt_d = kernel_f32(head_dim).sqrt().recip();
        let _keep = &slabs[0].exp_slab;
        measure_cold_llc_p50_p90(stream, n_slabs, timed_iters, |si| {
            let sl = &slabs[si];
            let raw_s = stream.raw();
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant(
                        sl.wq_a_kv.weight.as_ptr(),
                        sl.wq_a_kv.scale_swizzled.as_ptr(),
                        qr.as_ptr().cast_mut(),
                        kernel_i32(block),
                        kernel_i32(sl.wq_a_kv.n),
                        kernel_i32(sl.wq_a_kv.k),
                        raw_s,
                    )
                },
                "mtp_wq_a_kv",
            )?;
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_cublaslt_rmsnorm_mxfp8_gemm_bf16_strided(
                        qr.as_ptr(),
                        kernel_i32(qr_kv_stride),
                        sl.q_norm.as_ptr(),
                        sl.wq_b.weight.as_ptr(),
                        sl.wq_b.scale_swizzled.as_ptr(),
                        q_buf.as_ptr().cast_mut(),
                        kernel_i32(block),
                        kernel_i32(sl.wq_b.n),
                        kernel_i32(sl.wq_b.k),
                        ds41::RMS_NORM_EPS,
                        raw_s,
                    )
                },
                "mtp_wq_b",
            )?;
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_sparse_mla_attn_rope_dual_qkv_mxfp8(
                        q_buf.as_ptr(),
                        win_kv.as_ptr(),
                        self_kv.as_ptr(),
                        d_slots.as_ptr(),
                        attn_sink.as_ptr(),
                        d_topk.as_ptr(),
                        rope_sw.as_ptr(),
                        d_pos.as_ptr(),
                        kernel_i32(block),
                        kernel_i32(n_heads),
                        kernel_i32(head_dim),
                        kernel_i32(ds41::QK_ROPE_HEAD_DIM),
                        kernel_i32(o_groups),
                        kernel_i32(WINDOW_RING_CAP),
                        0,
                        kernel_i32(topk_dspark),
                        inv_sqrt_d,
                        raw_s,
                    )
                },
                "mtp_mla",
            )?;
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_cublaslt_grouped_wo_a_mxfp8_prequant(
                        sl.wo_a.weight.as_ptr(),
                        sl.wo_a.scale_swizzled.as_ptr(),
                        o_lora_buf.as_ptr().cast_mut(),
                        kernel_i32(block),
                        kernel_i32(o_groups),
                        kernel_i32(o_lora),
                        kernel_i32(n_heads * head_dim / o_groups),
                        raw_s,
                    )
                },
                "mtp_wo_a",
            )?;
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16(
                        o_lora_buf.as_ptr(),
                        sl.wo_b.weight.as_ptr(),
                        sl.wo_b.scale_swizzled.as_ptr(),
                        sub_out.as_ptr().cast_mut(),
                        kernel_i32(block),
                        kernel_i32(sl.wo_b.n),
                        kernel_i32(sl.wo_b.k),
                        raw_s,
                    )
                },
                "mtp_wo_b",
            )?;
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_aux(
                        h_norm.as_ptr(),
                        sl.w13.weight.as_ptr(),
                        sl.w13.scale_swizzled.as_ptr(),
                        ffn_gate.as_ptr().cast_mut(),
                        kernel_i32(block),
                        kernel_i32(sl.w13.n),
                        kernel_i32(sl.w13.k),
                        raw_s,
                    )
                },
                "mtp_w13",
            )?;
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_swiglu_stacked_mxfp8_aux(
                        ffn_gate.as_ptr(),
                        kernel_i32(block),
                        kernel_i32(inter),
                        ds41::SWIGLU_LIMIT,
                        raw_s,
                    )
                },
                "mtp_swiglu",
            )?;
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_cublaslt_mxfp8_gemm_bf16_prequant_aux(
                        sl.w2.weight.as_ptr(),
                        sl.w2.scale_swizzled.as_ptr(),
                        sub_out.as_ptr().cast_mut(),
                        kernel_i32(block),
                        kernel_i32(sl.w2.n),
                        kernel_i32(sl.w2.k),
                        raw_s,
                    )
                },
                "mtp_w2",
            )?;
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_dspark_router_megakernel(
                        h_norm.as_ptr(),
                        sl.gate_w.as_ptr(),
                        sl.gate_b.as_ptr(),
                        sl.exp_tbl.as_ptr(),
                        gate_logits.as_ptr().cast_mut(),
                        moe_w.as_ptr().cast_mut(),
                        moe_i.as_ptr().cast_mut(),
                        moe_ws.as_ptr().cast_mut(),
                        kernel_i32(ds41::NUM_HIDDEN_LAYERS),
                        kernel_i32(block),
                        ds41::ROUTED_SCALING_FACTOR,
                        raw_s,
                    )
                },
                "mtp_router",
            )?;
            check_cuda(
                // SAFETY: all MTP buffers match exact production DSpark shapes.
                unsafe {
                    ffi::ds_moe_grouped_mxfp4_forward(
                        std::ptr::null(),
                        sl.exp_tbl.as_ptr(),
                        std::ptr::null(),
                        moe_w.as_ptr(),
                        moe_act.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        moe_p.as_ptr().cast_mut(),
                        moe_ws.as_ptr().cast_mut(),
                        std::ptr::null_mut(),
                        kernel_i32(block),
                        kernel_i32(m_topk),
                        kernel_i32(m_exp),
                        kernel_i32(hidden),
                        kernel_i32(inter),
                        ds41::SWIGLU_LIMIT,
                        raw_s,
                    )
                },
                "mtp_moe",
            )
        })?
    };

    // Phase 2: DSpark lm_head (B=5, 1.26 GiB) + 5x Markov (132 MiB) + confidence head (~1.42 GiB total).
    let lm_head_bytes = vocab * hidden * 2;
    let markov_bytes = 2 * vocab * m_rank * 2;
    let conf_bytes = (hidden + m_rank) * 2;
    let (tail_p50, tail_p90) = {
        let head_w = DeviceBuf::<u16>::alloc(vocab * hidden)?;
        check_cuda(
            // SAFETY: live device buffer of `lm_head_bytes`.
            unsafe { ffi::ds_cuda_memset_async(head_w.as_ptr().cast_mut().cast(), 0x3C, lm_head_bytes, stream.raw()) },
            "memset_dspark_head",
        )?;
        let markov_emb = DeviceBuf::<u16>::alloc(vocab * m_rank)?;
        let markov_head = DeviceBuf::<u16>::alloc(vocab * m_rank)?;
        check_cuda(
            // SAFETY: live device buffers of `vocab * m_rank * 2`.
            unsafe {
                ffi::ds_cuda_memset_async(
                    markov_emb.as_ptr().cast_mut().cast(),
                    0x3C,
                    vocab * m_rank * 2,
                    stream.raw(),
                )
            },
            "memset_markov_emb",
        )?;
        check_cuda(
            // SAFETY: live device buffers of `vocab * m_rank * 2`.
            unsafe {
                ffi::ds_cuda_memset_async(
                    markov_head.as_ptr().cast_mut().cast(),
                    0x3C,
                    vocab * m_rank * 2,
                    stream.raw(),
                )
            },
            "memset_markov_head",
        )?;
        let conf_w = alloc_bf16_filled(hidden + m_rank, 0.1, stream)?;
        let h_norm = alloc_bf16_filled(block * hidden, 0.1, stream)?;
        let h_hc = alloc_bf16_filled(block * hc * hidden, 0.1, stream)?;
        let pm = DeviceBuf::from_slice(&vec![0.25f32; block * hc], stream)?;
        let logits = DeviceBuf::<f32>::alloc(block * vocab)?;
        let out_ids = DeviceBuf::from_slice(&[42u32; 6], stream)?;
        let out_conf = DeviceBuf::<f32>::alloc(block)?;

        measure_cold_llc_p50_p90(stream, 1, timed_iters, |_| {
            let raw_s = stream.raw();
            check_cuda(
                // SAFETY: all buffers match `(block=5, vocab, hidden)`.
                unsafe {
                    ffi::ds_cublaslt_bf16_gemm_f32(
                        h_norm.as_ptr(),
                        head_w.as_ptr(),
                        logits.as_ptr().cast_mut(),
                        kernel_i32(block),
                        kernel_i32(vocab),
                        kernel_i32(hidden),
                        raw_s,
                    )
                },
                "dspark_lm_head",
            )?;
            for i in 0..block {
                // SAFETY: `i < block = 5`, so `i * vocab` stays inside `logits`.
                let logits_row = unsafe { logits.as_ptr().cast_mut().add(i * vocab) };
                // SAFETY: `i < 5` stays inside `out_ids[6]`.
                let cur_id = unsafe { out_ids.as_ptr().add(i) };
                // SAFETY: `i + 1 <= 5` stays inside `out_ids[6]`.
                let next_id = unsafe { out_ids.as_ptr().cast_mut().add(i + 1) };
                check_cuda(
                    // SAFETY: all pointers match `(vocab, m_rank)` and outlive `stream`.
                    unsafe {
                        ffi::ds_dspark_markov_add_argmax_f32(
                            logits_row,
                            markov_emb.as_ptr(),
                            markov_head.as_ptr(),
                            cur_id,
                            next_id,
                            kernel_i32(vocab),
                            kernel_i32(m_rank),
                            raw_s,
                        )
                    },
                    "dspark_markov",
                )?;
            }
            check_cuda(
                // SAFETY: all buffers match `(block=5, hidden, hc, m_rank, vocab)`.
                unsafe {
                    ffi::ds_dspark_confidence_hc_f32(
                        h_hc.as_ptr(),
                        pm.as_ptr(),
                        markov_emb.as_ptr(),
                        out_ids.as_ptr(),
                        conf_w.as_ptr(),
                        out_conf.as_ptr().cast_mut(),
                        kernel_i32(block),
                        kernel_i32(hidden),
                        kernel_i32(hc),
                        kernel_i32(m_rank),
                        kernel_i32(vocab),
                        1.0,
                        raw_s,
                    )
                },
                "dspark_conf",
            )
        })?
    };

    let total_bytes = 3 * mtp_layer_bytes + lm_head_bytes + markov_bytes + conf_bytes;
    let total_p50 = 3.0 * mtp_1layer_p50 + tail_p50;
    let total_p90 = 3.0 * mtp_1layer_p90 + tail_p90;
    // 3 * 10 MTP kernels + 1 lm_head + 5 Markov + 1 confidence = 37 kernels.
    let floor_us = compute_floor_us(total_bytes, HBM3E_PEAK_TB_S, 37);

    Ok(make_row(
        "dspark_draft",
        format!(
            "3x MTP(B=5) ({:.0}us) + lm_head+5xMarkov+conf ({:.0}us)",
            3.0 * mtp_1layer_p50,
            tail_p50
        ),
        "HBM3e",
        batch_m,
        1,
        2,
        2 * mtp_layer_bytes + lm_head_bytes + markov_bytes,
        total_bytes,
        floor_us,
        total_p50,
        total_p90,
        StepInclusion::Reference,
    ))
}

/// Role 8: `lm_head` (both native BF16 `ds_cublaslt_bf16_gemm_f32` + argmax AND Idea 4
/// `ds_progressive_lm_head_select_mxfp8_bf16`).
#[expect(
    clippy::too_many_lines,
    reason = "benchmarks both native BF16 and Idea 4 progressive MXFP8 lm_head on the same peaked weight slab"
)]
fn bench_role_lm_head(
    stream: &CudaStream,
    m: usize,
    timed_iters: usize,
) -> Result<(RoleScorecardRow, RoleScorecardRow)> {
    let vocab = ds41::VOCAB_SIZE;
    let d = ds41::HIDDEN_SIZE;
    let bf16_bytes = vocab * d * 2; // 1,323,827,200 B = 1.26 GiB (11x GB300 L2!)

    // Construct realistic peaked BF16 head weight so progressive MXFP8 has realistic survivor count.
    let mut head_host = vec![bf16::from_f32(0.01).to_bits(); vocab * d];
    for c in 0..d {
        head_host[42 * d + c] = bf16::from_f32(0.5).to_bits();
    }
    let head_w = DeviceBuf::from_slice(&head_host, stream)?;
    drop(head_host);

    let h_norm = alloc_bf16_filled(m * d, 0.25, stream)?;
    let logits = DeviceBuf::<f32>::alloc(m * vocab)?;
    let out_ids = DeviceBuf::<u32>::alloc(m)?;

    // 8a. Native BF16 cuBLASLt + ds_argmax_f32
    let (bf16_p50, bf16_p90) = measure_cold_llc_p50_p90(stream, 1, timed_iters, |_| {
        let s = stream.raw();
        check_cuda(
            // SAFETY: `h_norm`, `head_w`, `logits` match `(m, vocab, d)`.
            unsafe {
                ffi::ds_cublaslt_bf16_gemm_f32(
                    h_norm.as_ptr(),
                    head_w.as_ptr(),
                    logits.as_ptr().cast_mut(),
                    kernel_i32(m),
                    kernel_i32(vocab),
                    kernel_i32(d),
                    s,
                )
            },
            "lm_head_bf16",
        )?;
        check_cuda(
            // SAFETY: `logits` and `out_ids` match `(m, vocab)`.
            unsafe {
                ffi::ds_argmax_f32(
                    logits.as_ptr(),
                    out_ids.as_ptr().cast_mut(),
                    kernel_i32(m),
                    kernel_i32(vocab),
                    s,
                )
            },
            "lm_head_argmax",
        )
    })?;

    // 8b. Idea 4 Progressive MXFP8 (`ds_progressive_lm_head_select_mxfp8_bf16`)
    let scale_bytes = ds_cuda::progressive_lm_head_mxfp8_scale_bytes(vocab, d);
    let mut w_mxfp8 = DeviceBuf::<u8>::alloc(vocab * d)?;
    let mut w_scale_swizzled = DeviceBuf::<u8>::alloc(scale_bytes)?;
    let mut w_row_meta = DeviceBuf::<f32>::alloc(vocab * 2)?;
    check_cuda(
        // SAFETY: all pack buffers match `(vocab, d)`.
        unsafe {
            ffi::ds_progressive_lm_head_pack_mxfp8_bf16(
                head_w.as_ptr(),
                w_mxfp8.as_mut_ptr(),
                w_scale_swizzled.as_mut_ptr(),
                w_row_meta.as_mut_ptr(),
                kernel_i32(vocab),
                kernel_i32(d),
                stream.raw(),
            )
        },
        "pack_prog_lm_head",
    )?;
    let ws_x_norm = DeviceBuf::<f32>::alloc(m)?;
    let ws_x_err = DeviceBuf::<f32>::alloc(m)?;
    let ws_floor_key = DeviceBuf::<u32>::alloc(m)?;
    let ws_coarse_bf16 = DeviceBuf::<u16>::alloc(m * vocab)?;
    let ws_cand_ids = DeviceBuf::<u32>::alloc(m * PROGRESSIVE_MAX_CANDS)?;
    let ws_cand_count = DeviceBuf::<u32>::alloc(m)?;

    let (prog_p50, prog_p90) = measure_cold_llc_p50_p90(stream, 1, timed_iters, |_| {
        check_cuda(
            // SAFETY: all progressive lm_head buffers match `(m, vocab, d)` and outlive `stream`.
            unsafe {
                ffi::ds_progressive_lm_head_select_mxfp8_bf16(
                    h_norm.as_ptr(),
                    head_w.as_ptr(),
                    w_mxfp8.as_ptr(),
                    w_scale_swizzled.as_ptr(),
                    w_row_meta.as_ptr(),
                    ws_x_norm.as_ptr().cast_mut(),
                    ws_x_err.as_ptr().cast_mut(),
                    ws_floor_key.as_ptr().cast_mut(),
                    ws_coarse_bf16.as_ptr().cast_mut(),
                    ws_cand_ids.as_ptr().cast_mut(),
                    ws_cand_count.as_ptr().cast_mut(),
                    out_ids.as_ptr().cast_mut(),
                    std::ptr::null_mut(),
                    kernel_i32(m),
                    kernel_i32(vocab),
                    kernel_i32(d),
                    kernel_i32(PROGRESSIVE_MAX_CANDS),
                    0.0,
                    0,
                    stream.raw(),
                )
            },
            "lm_head_prog_mxfp8",
        )
    })?;

    let prog_bytes = vocab * d + scale_bytes + vocab * 8;
    let bf16_floor = compute_floor_us(bf16_bytes, HBM3E_PEAK_TB_S, 2);
    let prog_floor = compute_floor_us(prog_bytes, HBM3E_PEAK_TB_S, 3);

    let row_bf16 = make_row(
        "lm_head_bf16",
        "ds_cublaslt_bf16_gemm_f32(129280x5120) + ds_argmax_f32".into(),
        "HBM3e",
        m,
        1,
        1,
        bf16_bytes,
        bf16_bytes,
        bf16_floor,
        bf16_p50,
        bf16_p90,
        StepInclusion::Reference,
    );
    let row_prog = make_row(
        "lm_head_progressive_mxfp8",
        "Idea 4 ds_progressive_lm_head_select_mxfp8_bf16 (129280x5120)".into(),
        "HBM3e",
        m,
        1,
        1,
        prog_bytes,
        prog_bytes,
        prog_floor,
        prog_p50,
        prog_p90,
        StepInclusion::Primary,
    );
    Ok((row_bf16, row_prog))
}

/// Renders the scorecard as a clean Markdown report.
#[must_use]
pub(crate) fn render_markdown(report: &DecodeFloorReport) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    let _ = writeln!(out, "# GB300 Cold-LLC Decode-Floor Scorecard\n");
    let _ = writeln!(
        out,
        "- **GB300 HBM headroom at start**: `{:.2} / {:.2} GiB` free (peak benchmark cap `{:.1} GiB`)",
        report.gb300_free_gib, report.gb300_total_gib, report.max_bench_hbm_gib
    );
    let _ = writeln!(
        out,
        "- **Cold-LLC rotation**: `>= {:.0} MiB` rotated slabs (GB300 L2 = `{:.0} MiB`), `{}` timed CUDA-event iterations per role",
        report.cold_llc_min_mib, report.l2_cache_mib, report.timed_iters
    );
    let _ = writeln!(
        out,
        "- **Hardware floors**: HBM3e `8.0 TB/s` + `1.5 us/kernel` launch; Grace NVLink-C2C `0.45 TB/s` (noted explicitly for UVA cold experts)\n"
    );

    for batch in &report.batches {
        let _ = writeln!(
            out,
            "## Batch `M = {}` (Full-step primary sum: floor `{:.1} us`, measured `{:.1} us`, gap `{:.1} us`)\n",
            batch.batch_m,
            batch.total_step_floor_us,
            batch.total_step_measured_us,
            batch.total_step_gap_us
        );
        let _ = writeln!(
            out,
            "| Rank | Role | Mult | Weight (MB) | Rotated (MiB) | Floor (us) | Measured p50 (us) | Gap (us) | Step Gap (us) | Step % | Achieved (TB/s) |"
        );
        let _ = writeln!(
            out,
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        let mut sorted: Vec<&RoleScorecardRow> = batch.rows.iter().collect();
        sorted.sort_by(|a, b| match (a.in_step_sum, b.in_step_sum) {
            (true, false) => std::cmp::Ordering::Less,
            (false, true) => std::cmp::Ordering::Greater,
            (true, true) => a.gap_rank.cmp(&b.gap_rank),
            (false, false) => a.role.cmp(&b.role),
        });
        for r in sorted {
            let rank_str = if r.in_step_sum {
                format!("#{}", r.gap_rank)
            } else {
                "ref".to_string()
            };
            let _ = writeln!(
                out,
                "| {rank_str} | `{}` | x{} | {:.2} | {:.0} ({}x) | {:.1} | {:.1} | {:+.1} | {:+.1} | {:.1}% | {:.2} |",
                r.role,
                r.step_mult,
                bytes_f64(r.weight_bytes) / 1e6,
                r.rotated_mib,
                r.rotated_slabs,
                r.floor_us,
                r.measured_us,
                r.gap_us,
                r.step_gap_us,
                r.step_time_pct,
                r.achieved_tb_s,
            );
        }
        let _ = writeln!(
            out,
            "\n- **UVA cold-expert incremental penalty (40 layers)**: `{:.1} us` -> **Rank #{}** among primary step-time gaps.\n",
            batch.uva_cold_penalty_step_us, batch.uva_cold_gap_rank
        );
    }
    out
}

/// Runs the full GB300 cold-LLC decode-floor scorecard for `batches` (e.g. `[1, 6, 16]`) and
/// writes JSON + Markdown receipts under `results_dir`.
///
/// # Errors
///
/// Propagates any CUDA initialization, allocation, or kernel execution error.
pub(crate) fn run_decode_floors(
    batches: &[usize],
    timed_iters: usize,
    results_dir: &Path,
) -> Result<DecodeFloorReport> {
    let dev = Gb300Device::init()?;
    let (free_b, total_b) = dev.mem_info()?;
    ensure!(
        free_b >= MAX_BENCH_HBM_BYTES + 512 * 1024 * 1024,
        "Refusing to run decode-floors: only {:.2} GiB free HBM on GB300 (need >= 3.0 GiB headroom)",
        bytes_f64(free_b) / BYTES_PER_GIB
    );
    check_cuda(
        // SAFETY: idempotent cuBLASLt handle initialization.
        unsafe { ffi::ds_cublaslt_init() },
        "cublaslt_init",
    )?;
    let stream = CudaStream::new()?;

    let mut batch_reports = Vec::with_capacity(batches.len());
    for &m in batches {
        let _ = writeln!(
            io::stderr(),
            "[decode-floors] measuring M={m} ({timed_iters} cold-LLC iters/role)..."
        );
        let mut rows = Vec::with_capacity(10);
        rows.push(bench_role_attention(&stream, m, timed_iters)?);
        rows.push(bench_role_hc_norms(&stream, m, timed_iters)?);
        rows.push(bench_role_shared_expert(&stream, m, timed_iters)?);
        let (r_hbm, r_uva_delta, r_uva_mix, penalty_step_us) =
            bench_roles_routed_moe(&stream, m, timed_iters)?;
        rows.push(r_hbm);
        rows.push(r_uva_delta);
        rows.push(r_uva_mix);
        rows.push(bench_role_engram(&stream, m, timed_iters)?);
        rows.push(bench_role_dspark_draft(&stream, m, timed_iters)?);
        let (r_lm_bf16, r_lm_prog) = bench_role_lm_head(&stream, m, timed_iters)?;
        rows.push(r_lm_bf16);
        rows.push(r_lm_prog);

        batch_reports.push(finalize_batch_scorecard(m, rows, penalty_step_us));
    }

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let report = DecodeFloorReport {
        timestamp_unix: ts,
        gb300_free_gib: bytes_f64(free_b) / BYTES_PER_GIB,
        gb300_total_gib: bytes_f64(total_b) / BYTES_PER_GIB,
        l2_cache_mib: bytes_f64(GB300_L2_BYTES) / (1024.0 * 1024.0),
        cold_llc_min_mib: bytes_f64(COLD_LLC_MIN_BYTES) / (1024.0 * 1024.0),
        max_bench_hbm_gib: bytes_f64(MAX_BENCH_HBM_BYTES) / BYTES_PER_GIB,
        timed_iters,
        batches: batch_reports,
    };

    fs::create_dir_all(results_dir)?;
    let md = render_markdown(&report);
    let json_path = results_dir.join(format!("decode-floors-{ts}.json"));
    let md_path = results_dir.join("decode-floors-latest.md");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    fs::write(&md_path, &md)?;
    let _ = writeln!(io::stdout(), "{md}");
    let _ = writeln!(
        io::stderr(),
        "[decode-floors] wrote {} and {}",
        json_path.display(),
        md_path.display()
    );
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_llc_slab_count_always_exceeds_l2() {
        for &slab in &[
            1_000_000usize,
            4_000_000,
            35_424_000,
            112_803_840,
            126_960_000,
            157_440_000,
            564_019_200,
            1_323_827_200,
        ] {
            let n = cold_llc_slab_count(slab);
            assert!(
                n * slab > GB300_L2_BYTES,
                "slab={slab}, n={n} must exceed 114 MiB L2"
            );
        }
    }

    #[test]
    fn floor_and_bandwidth_math_exact() {
        // 80 MB at 8.0 TB/s = 10.0 us + 2 * 1.5 us = 13.0 us
        let floor = compute_floor_us(80_000_000, 8.0, 2);
        assert!((floor - 13.0).abs() < 1e-9);
        let bw = compute_achieved_tb_s(80_000_000, 20.0);
        assert!((bw - 4.0).abs() < 1e-9);
    }

    #[test]
    fn finalize_ranks_gaps_descending() {
        let r1 = make_row(
            "a",
            "a".into(),
            "HBM3e",
            1,
            40,
            2,
            200,
            100,
            10.0,
            15.0,
            16.0,
            StepInclusion::Primary,
        );
        let r2 = make_row(
            "b",
            "b".into(),
            "HBM3e",
            1,
            40,
            2,
            200,
            100,
            10.0,
            30.0,
            31.0,
            StepInclusion::Primary,
        );
        let r3 = make_row(
            "routed_moe_uva_cold_delta",
            "uva".into(),
            "Grace-C2C-UVA",
            1,
            40,
            2,
            200,
            100,
            0.0,
            25.0,
            26.0,
            StepInclusion::Primary,
        );
        let sc = finalize_batch_scorecard(1, vec![r1, r2, r3], 1000.0);
        // step gaps: r3 = 1000, r2 = 800, r1 = 200
        assert_eq!(sc.uva_cold_gap_rank, 1);
        assert_eq!(
            sc.rows
                .iter()
                .find(|r| r.role == "routed_moe_uva_cold_delta")
                .map(|r| r.gap_rank),
            Some(1)
        );
        assert_eq!(
            sc.rows.iter().find(|r| r.role == "b").map(|r| r.gap_rank),
            Some(2)
        );
        assert_eq!(
            sc.rows.iter().find(|r| r.role == "a").map(|r| r.gap_rank),
            Some(3)
        );
    }
}
