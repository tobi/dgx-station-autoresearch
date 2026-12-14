//! SM103 kernel microbenchmarks and the real DeepSeek-V4.1 Layer-0/40-layer GPU probe.
//!
//! Each kernel group is benchmarked in its own function so a row can only appear in the reciept
//! when that group's warmup and timed loop actually completed inside the cycle cap. The probe
//! reports a measured Layer-0 step (or the whole 40-layer step when the full model fit) and
//! projects it explicitly, so a projection is never mistaken for a full-model measurement.

use std::io::Write as _;
use std::process::Command;
use std::time::Instant;

use anyhow::Result;
use ds_config::ds41;
use ds_cuda::{CudaStream, DeviceBuf, Gb300Device, UvaPinnedBuf, check_cuda, ffi};
use ds_engine::Gb300ModelRunner;
use ds_weights::SafetensorsStore;
use half::bf16;

use crate::nums::{
    BYTES_PER_GIB, bytes_f64, count_f64, kernel_f32, kernel_i32, position_i32, token_u32,
};
use crate::receipt::{KernelBenchResult, LayerProbeResult};

/// Witnessed GB300 vitals plus every kernel row that completed inside the cap.
pub(crate) struct Sm103KernelSweep {
    /// Free HBM in GiB at sweep start.
    pub(crate) free_gib: f64,
    /// Total HBM in GiB.
    pub(crate) total_gib: f64,
    /// Kernel rows that ran to completion.
    pub(crate) kernels: Vec<KernelBenchResult>,
}

/// Warmups then times one kernel launcher `iters` times, preserving the two stream syncs the
/// benchmark has always used: one after the warmup batch and one after the timed loop, so the
/// measured mean latency includes the synchronisation it always did.
fn time_launch(
    stream: &CudaStream,
    iters: usize,
    mut launcher: impl FnMut() -> Result<()>,
) -> Result<f64> {
    for _ in 0..10 {
        launcher()?;
    }
    stream.sync()?;
    let t0 = Instant::now();
    for _ in 0..iters {
        launcher()?;
    }
    stream.sync()?;
    Ok(t0.elapsed().as_secs_f64() * 1e6 / count_f64(iters))
}

/// Benchmarks the MXFP4 expert GEMV `2304x5120` from `HBM3e` and again from `Grace-C2C-UVA`.
///
/// # Errors
///
/// Propagates every CUDA error of the operands' allocation and of the two timed loops.
fn bench_mxfp4_experts(
    stream: &CudaStream,
    kernels: &mut Vec<KernelBenchResult>,
) -> Result<()> {
    let rows = 1usize;
    let cols = ds41::MOE_INTERMEDIATE_SIZE;
    let depth = ds41::HIDDEN_SIZE;
    let activations =
        DeviceBuf::from_slice(&vec![bf16::from_f32(0.5).to_bits(); rows * depth], stream)?;
    let weigths_hbm = DeviceBuf::from_slice(&vec![0x22u8; cols * (depth / 2)], stream)?;
    let scales_hbm = DeviceBuf::from_slice(&vec![127u8; cols * (depth / 32)], stream)?;
    let mut out = DeviceBuf::<u16>::alloc(rows * cols)?;
    let weigths_uva = UvaPinnedBuf::from_slice(&vec![0x22u8; cols * (depth / 2)])?;
    let scales_uva = UvaPinnedBuf::from_slice(&vec![127u8; cols * (depth / 32)])?;
    let iters = 200usize;
    let traffic = bytes_f64(
        cols * (depth / 2) + cols * (depth / 32) + rows * depth * 2 + rows * cols * 2,
    );

    let hbm_us = time_launch(stream, iters, || {
        check_cuda(
            // SAFETY: every pointer comes from a live `DeviceBuf` of the shape the kernel reads or
            // writes (`m x k` activations, `n x k/2` MXFP4 weights, `n x k/32` scales, `m x n` out),
            // they outlive this instant call, and `stream` is the stream the buffers were built on.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    activations.as_ptr(),
                    weigths_hbm.as_ptr(),
                    scales_hbm.as_ptr(),
                    out.as_mut_ptr(),
                    kernel_i32(rows),
                    kernel_i32(cols),
                    kernel_i32(depth),
                    stream.raw(),
                )
            },
            "mxfp4_hbm",
        )
    })?;
    kernels.push(KernelBenchResult {
        name: "mxfp4_expert_w1 (1x2304x5120)".into(),
        tier: "HBM3e",
        iters,
        avg_us: hbm_us,
        effective_gb_s: Some(traffic / (hbm_us * 1e-6) / 1e9),
    });

    let uva_us = time_launch(stream, iters, || {
        check_cuda(
            // SAFETY: same launch as the HBM3e case above, with the weights and scales taken from
            // live `UvaPinnedBuf` Grace-C2C mappings of the same shapes; only those two pointers differ.
            unsafe {
                ffi::ds_mxfp4_gemm_bf16(
                    activations.as_ptr(),
                    weigths_uva.as_ptr(),
                    scales_uva.as_ptr(),
                    out.as_mut_ptr(),
                    kernel_i32(rows),
                    kernel_i32(cols),
                    kernel_i32(depth),
                    stream.raw(),
                )
            },
            "mxfp4_uva",
        )
    })?;
    kernels.push(KernelBenchResult {
        name: "mxfp4_expert_w1 (1x2304x5120)".into(),
        tier: "Grace-C2C-UVA",
        iters,
        avg_us: uva_us,
        effective_gb_s: Some(traffic / (uva_us * 1e-6) / 1e9),
    });
    Ok(())
}

/// Benchmarks the FP8 block-32 UE8M0 `wq_b` GEMV `[32768x1280]` through SM103 `tcgen05` MXFP8.
///
/// # Errors
///
/// Propagates every CUDA error of cuBLASLt initialisation, of the scale swizzle, and of the
/// two timed loops.
fn bench_fp8_wqb(stream: &CudaStream, kernels: &mut Vec<KernelBenchResult>) -> Result<()> {
    check_cuda(
        // SAFETY: the launcher initialises the cuBLASLt handle once; the call takes no pointer and
        // is idempotent, so a second initialisation from another stage is safe.
        unsafe { ffi::ds_cublaslt_init() },
        "cublaslt_init",
    )?;
    let rows = 8usize;
    let cols = 32_768usize;
    let depth = ds41::Q_LORA_RANK;
    let activations =
        DeviceBuf::from_slice(&vec![bf16::from_f32(0.5).to_bits(); rows * depth], stream)?;
    let weigths = DeviceBuf::from_slice(&vec![0x38u8; cols * depth], stream)?;
    let scales_raw = DeviceBuf::from_slice(&vec![127u8; (cols / 32) * (depth / 32)], stream)?;
    let swizzled_bythes = unsafe {
        // SAFETY: the query takes only the two shape dims and returns a byth count; it dereferences
        // no pointer, so it cannot observe any buffer state of this process.
        ffi::ds_fp8_swizzled_scale_bytes(kernel_i32(cols), kernel_i32(depth))
    };
    let mut scales = DeviceBuf::<u8>::alloc(swizzled_bythes)?;
    check_cuda(
        // SAFETY: the swizzle reads the `(n/32) x (k/32)` raw scale block and writes the byth count
        // the query above returned, which is the allocation size of `scales`; both outlive the call.
        unsafe {
            ffi::ds_swizzle_fp8_blk32_scales(
                scales_raw.as_ptr(),
                scales.as_mut_ptr(),
                kernel_i32(cols),
                kernel_i32(depth),
                stream.raw(),
            )
        },
        "swizzle",
    )?;
    let mut out = DeviceBuf::<u16>::alloc(rows * cols)?;
    let iters = 150usize;
    let traffic =
        bytes_f64(cols * depth + (cols / 32) * (depth / 32) + rows * depth * 2 + rows * cols * 2);

    let avg_us = time_launch(stream, iters, || {
        check_cuda(
            // SAFETY: the MXFP8 GEMV reads the `m x k` BF16 activations, the `n x k` FP8 weights and
            // the swizzled scales of the size computed above, and writes `m x n` BF16 output; every
            // buffer is a live `DeviceBuf` and `stream` is the stream they were built on.
            unsafe {
                ffi::ds_cublaslt_mxfp8_gemm_bf16(
                    activations.as_ptr(),
                    weigths.as_ptr(),
                    scales.as_ptr(),
                    out.as_mut_ptr(),
                    kernel_i32(rows),
                    kernel_i32(cols),
                    kernel_i32(depth),
                    stream.raw(),
                )
            },
            "fp8_gemv",
        )
    })?;
    kernels.push(KernelBenchResult {
        name: "fp8_block32_wq_b (1x32768x1280)".into(),
        tier: "HBM3e",
        iters,
        avg_us,
        effective_gb_s: Some(traffic / (avg_us * 1e-6) / 1e9),
    });
    Ok(())
}

/// Benchmarks the Sparse MLA attention kernel (H=64, D=512, topk=640 = 128 window + 512 compressed).
///
/// # Errors
///
/// Propagates every CUDA error of the operands' allocation and of the two timed loops.
fn bench_sparse_mla(stream: &CudaStream, kernels: &mut Vec<KernelBenchResult>) -> Result<()> {
    let rows = 1usize;
    let heads = ds41::NUM_ATTENTION_HEADS;
    let dim = ds41::HEAD_DIM;
    let topk = 640usize;
    let queiry = DeviceBuf::from_slice(&vec![bf16::from_f32(0.1).to_bits(); rows * heads * dim], stream)?;
    let key_values = DeviceBuf::from_slice(&vec![bf16::from_f32(0.1).to_bits(); topk * dim], stream)?;
    let sink = DeviceBuf::from_slice(&vec![0.0f32; heads], stream)?;
    let idcs_host: Vec<i32> = (0..kernel_i32(topk)).collect();
    let idcs = DeviceBuf::from_slice(&idcs_host, stream)?;
    let mut out = DeviceBuf::<u16>::alloc(rows * heads * dim)?;
    let iters = 150usize;

    let avg_us = time_launch(stream, iters, || {
        check_cuda(
            // SAFETY: the attention kernel reads the `m x h x d` queries, the `topk x d` KV block,
            // the `h` HC sinks and the `topk` compressed indexes, and writes `m x h x d`; every
            // buffer is a live `DeviceBuf` of exactly that length and `stream` is theirs.
            unsafe {
                ffi::ds_sparse_mla_attn_bf16(
                    queiry.as_ptr(),
                    key_values.as_ptr(),
                    sink.as_ptr(),
                    idcs.as_ptr(),
                    out.as_mut_ptr(),
                    kernel_i32(rows),
                    kernel_i32(heads),
                    kernel_i32(dim),
                    kernel_i32(topk),
                    kernel_f32(dim).sqrt().recip(),
                    stream.raw(),
                )
            },
            "mla_bench",
        )
    })?;
    kernels.push(KernelBenchResult {
        name: "sparse_mla_attn (B=1, H=64, D=512, topk=640)".into(),
        tier: "HBM3e",
        iters,
        avg_us,
        effective_gb_s: None,
    });
    Ok(())
}

/// Runs every SM103 kernel group that still fits inside the cycle cap.
///
/// # Errors
///
/// Fails when the fixed GB300 cannot be claimed, when its vitals cannot be read, or when any
/// kernel group reports a CUDA error.
pub(crate) fn bench_sm103_kernels(deadline: Instant) -> Result<Sm103KernelSweep> {
    let device = Gb300Device::init()?;
    let (free_bythes, total_bythes) = device.mem_info()?;
    let stream = device.create_stream()?;
    let mut kernels = Vec::new();
    if Instant::now() < deadline {
        bench_mxfp4_experts(&stream, &mut kernels)?;
    }
    if Instant::now() < deadline {
        bench_fp8_wqb(&stream, &mut kernels)?;
    }
    if Instant::now() < deadline {
        bench_sparse_mla(&stream, &mut kernels)?;
    }
    Ok(Sm103KernelSweep {
        free_gib: bytes_f64(free_bythes) / BYTES_PER_GIB,
        total_gib: bytes_f64(total_bythes) / BYTES_PER_GIB,
        kernels,
    })
}

/// Loads the probe runner: the whole 40-layer model when HBM allows it, else one layer.
///
/// # Errors
///
/// Fails when the fixed model symlink is missing or incompatible, or when the chosen runner
/// cannot be loaded.
fn load_probe_runner(
    device: &Gb300Device,
    free_gib: f64,
) -> Result<(Gb300ModelRunner, bool)> {
    let dir = ds_config::require_model_dir()?;
    let full_40_mode = free_gib >= 220.0;
    if !full_40_mode {
        let store = SafetensorsStore::open(&dir, 12)?;
        return Ok((Gb300ModelRunner::load_single_layer_probe(&store, 16)?, false));
    }
    let t_load = Instant::now();
    let store = SafetensorsStore::open(&dir, ds_config::hw::DEFAULT_HOT_EXPERTS_PER_LAYER)?;
    let runner = Gb300ModelRunner::load_full(&store, 16)?;
    let (free_after, total_after) = device.mem_info()?;
    let used_gib = bytes_f64(total_after.saturating_sub(free_after)) / BYTES_PER_GIB;
    let free_after_gib = bytes_f64(free_after) / BYTES_PER_GIB;
    let _ = writeln!(
        std::io::stdout(),
        "\n### Full 40-Layer DeepSeek-V4.1-Flash-1214 Loaded on GB300 in {:.1}s ({} HBM experts / {} UVA experts)",
        t_load.elapsed().as_secs_f32(),
        runner.loaded_hbm_experts,
        runner.loaded_uva_experts
    );
    let _ = writeln!(
        std::io::stdout(),
        "- **Live GB300 HBM3e Used**: {used_gib:.2} GiB / {:.2} GiB ({free_after_gib:.2} GiB free for MLA KV cache)",
        bytes_f64(total_after) / BYTES_PER_GIB
    );
    if let Ok(smi) = Command::new("timeout")
        .args([
            "2",
            "nvidia-smi",
            "--id",
            ds_config::GB300_UUID,
            "--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu",
            "--format=csv",
        ])
        .output()
    {
        let _ = writeln!(std::io::stdout(), "{}", String::from_utf8_lossy(&smi.stdout));
    }
    Ok((runner, true))
}

/// Benchmarks the real DeepSeek-V4.1 step at B=1..16 and the Layer-0 op profile.
///
/// # Errors
///
/// Fails when the model symlink is missing or incompatible, when a forward step reports an
/// engine error, or when the runner cannot be loaded inside the cap.
pub(crate) fn bench_real_layer0_probe(deadline: Instant) -> Result<Vec<LayerProbeResult>> {
    if Instant::now() >= deadline {
        return Ok(vec![]);
    }
    let device = Gb300Device::init()?;
    let (free_bythes, _total_bythes) = device.mem_info()?;
    let free_gib = bytes_f64(free_bythes) / BYTES_PER_GIB;
    let (mut runner, full_40_mode) = load_probe_runner(&device, free_gib)?;
    let mut rows = Vec::new();

    for &batch_size in &[1usize, 4, 6, 8, 16] {
        if Instant::now() >= deadline {
            break;
        }
        let token_ids: Vec<u32> = (0..batch_size)
            .map(|idx| 100 + token_u32(idx) * 37)
            .collect();
        let positions: Vec<i32> = (0..batch_size).map(|idx| 64 + position_i32(idx)).collect();
        for _ in 0..3 {
            let _ = runner.forward_step(&token_ids, &positions)?;
        }
        let iters = if full_40_mode { 15usize } else { 30usize };
        let t0 = Instant::now();
        let mut last_tokens = Vec::new();
        for _ in 0..iters {
            last_tokens = runner.forward_step(&token_ids, &positions)?;
        }
        let step_ms = t0.elapsed().as_secs_f64() * 1e3 / count_f64(iters);
        let (layer0_ms, total_40_ms) = if full_40_mode {
            let _ = writeln!(
                std::io::stdout(),
                "  [FULL 40L B={batch_size}] step={step_ms:.3} ms ({:.1} us/layer) sample_out={last_tokens:?}",
                step_ms * 1000.0 / 40.0
            );
            (step_ms / count_f64(ds41::NUM_HIDDEN_LAYERS), step_ms)
        } else {
            (step_ms, step_ms * count_f64(ds41::NUM_HIDDEN_LAYERS))
        };
        let tps_per_stream = 1000.0 / total_40_ms;
        rows.push(LayerProbeResult {
            batch_size,
            layer0_ms,
            projected_40_layer_ms: total_40_ms,
            projected_tps_per_stream: tps_per_stream,
            projected_aggregate_tps: tps_per_stream * count_f64(batch_size),
        });
    }
    render_layer0_profile(&mut runner);
    Ok(rows)
}

/// Prints the per-op Layer-0 profile at B=1 vs B=8, when the engine can produce one.
fn render_layer0_profile(runner: &mut Gb300ModelRunner) {
    let Ok(profile_b1) = runner.profile_layer0(1) else {
        return;
    };
    let _ = writeln!(std::io::stdout(), "\n### Layer-0 Per-Op Profile (B=1 vs B=8)");
    let profile_b8 = runner.profile_layer0(8).unwrap_or_default();
    let _ = writeln!(std::io::stdout(), "| Op | B=1 (us) | B=8 (us) |");
    let _ = writeln!(std::io::stdout(), "|----|---------:|---------:|");
    for (op_idx, (op_name, b1_us)) in profile_b1.iter().enumerate() {
        let b8_us = profile_b8.get(op_idx).map_or(0.0, |entry| entry.1);
        let _ = writeln!(
            std::io::stdout(),
            "| `{op_name}` | {b1_us:.1} | {b8_us:.1} |"
        );
    }
    let _ = writeln!(std::io::stdout());
}
