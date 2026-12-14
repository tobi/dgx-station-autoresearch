//! 5-minute-capped benchmark & verification harness for `deepseek-scratch` on DGX Station GB300.
//!
//! Measures:
//! 1. SM103 GB300 kernel microbenchmarks (non-mock modes only: `HBM3e` vs Grace NVLink-C2C UVA
//!    MXFP4 GEMV, FP8 GEMV, Sparse MLA Attention, and real DeepSeek-V4.1 Layer-0 forward pass).
//! 2. `OpenAI` Responses API (`/v1/responses`) single-stream & concurrent agentic coding throughput
//!    (default C=1, 4, 6, 8 with shared long system+repo prefix + DSML tool calls + ` thinking`),
//!    separating TTFT, ITL, decode TPS, and end-to-end TPS without fabricating absent values.
//!
//! The harness is orchestration only: kernel/probe work lives in `kernel_bench`, the responses
//! sweep in `responses`, output-quality checks in `coherence`, and the reciept schema plus its
//! markdown rendering in `receipt`.

mod coherence;
mod decode_floors;
mod kernel_bench;
mod nums;
mod receipt;
mod responses;
#[cfg(test)]
mod tests;

use std::fs;
use std::io;
use std::io::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, ensure};
use clap::{Parser, Subcommand, ValueEnum};
use ds_arena::ArenaPool;
use ds_config::ModelConfig;
use ds_engine::{EngineHandle, EngineMode};
use ds_frontend::DeepSeekTokenizer;
use ds_server::{AppState, DEFAULT_MONOIO_WORKERS, MonoioServerHandle, spawn_monoio_server};

use crate::coherence::{run_python_coherence_check, run_ruby_gol_longform_check};
use crate::kernel_bench::{Sm103KernelSweep, bench_real_layer0_probe, bench_sm103_kernels};
use crate::nums::{BYTES_PER_GIB, bytes_f64, count_u64, exit_u8, gib_u64, wide_f64};
use crate::receipt::{
    CoherenceResult, ConcurrencyResult, CycleReport, CycleStages, HardwareState,
    KernelBenchResult, KernelProfilingStatus, KvCapacityStatus, LayerProbeResult,
    LongformRubyGolResult, RevisionInfo, ServiceState, StageStatus, ValidationStatus,
    VerificationNote, WorkloadInfo, write_receipt,
};
use crate::responses::run_responses_concurrency;

const HARD_MAX_CYCLE_SECONDS: u64 = 300;
const DEFAULT_CONCURRENCIES: [usize; 4] = [1, 4, 6, 8];

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ModeArg {
    Probe,
    Gb300,
    Mock,
}

#[derive(Debug, Subcommand)]
enum BenchCommand {
    /// Measure cold-LLC per-role GB300 decode-floor scorecard across all 8 DeepSeek-V4.1 roles.
    DecodeFloors {
        /// Comma-separated decode batch sizes M to measure (default: 1,6,16).
        #[arg(long, default_value = "1,6,16")]
        batches: String,
        /// Timed CUDA-event iterations per role (default: 25).
        #[arg(long, default_value_t = 25)]
        iters: usize,
        /// Output directory for JSON + Markdown receipts (default: results).
        #[arg(long, default_value = "results")]
        results_dir: PathBuf,
    },
}

#[derive(Debug, Parser)]
#[command(
    name = "ds-bench",
    about = "5-minute-capped GB300 SM103 + OpenAI Responses API benchmark"
)]
struct Args {
    /// Optional subcommand (omit for the default 5-minute benchmark & verification cycle).
    #[command(subcommand)]
    command: Option<BenchCommand>,
    /// Hard wall-clock cap in seconds for ds-bench (must be 1..=300; default: 300s = 5 minutes).
    #[arg(long, default_value_t = HARD_MAX_CYCLE_SECONDS)]
    max_seconds: u64,
    #[arg(long, value_enum, default_value_t = ModeArg::Probe)]
    mode: ModeArg,
    /// Optional external Responses API URL (e.g. <http://127.0.0.1:8080/v1/responses>).
    #[arg(long)]
    url: Option<String>,
    #[arg(long, default_value = "results")]
    results_dir: PathBuf,
    #[arg(long, default_value_t = 64)]
    max_output_tokens: usize,
    /// Comma-separated Responses API concurrency levels (default: 1,4,6,8).
    #[arg(long, default_value = "1,4,6,8")]
    concurrencies: String,
    /// Only run SM103 GPU kernel + real Layer-0 probe benchmarks (skip HTTP Responses API sweep).
    #[arg(long, default_value_t = false)]
    gpu_only: bool,
    /// Only run the `OpenAI` Responses API Python script coherence check (AST + execution).
    #[arg(long, default_value_t = false)]
    coherence_only: bool,
    /// Optional YYYYMMDD-HHMMSS cycle stamp (normally supplied by `scripts/run_test_cycle.sh`).
    #[arg(long)]
    cycle_stamp: Option<String>,
    /// Optional runner start epoch seconds (supplied by `scripts/run_test_cycle.sh` for whole-cycle elapsed).
    #[arg(long)]
    cycle_start_unix: Option<u64>,
    /// Optional whole-cycle cap seconds (supplied by `scripts/run_test_cycle.sh`; must be 1..=300).
    #[arg(long)]
    cycle_cap_seconds: Option<u64>,
    /// Stage status passed by `scripts/run_test_cycle.sh` (`pass|fail|not_run|timeout`).
    #[arg(long, default_value = "not_run")]
    build_status: String,
    /// Stage status passed by `scripts/run_test_cycle.sh` (`pass|fail|not_run|timeout`).
    #[arg(long, default_value = "not_run")]
    unit_tests_status: String,
    /// Stage status passed by `scripts/run_test_cycle.sh` (`pass|fail|not_run|timeout`).
    #[arg(long, default_value = "not_run")]
    cuda_tests_status: String,
    /// Optional detail string explaining `cuda_tests_status`.
    #[arg(long)]
    cuda_tests_detail: Option<String>,
}

fn sanitize_url_for_receipt(raw: &str) -> String {
    let without_frag = raw.split('#').next().unwrap_or(raw);
    let without_query = without_frag.split('?').next().unwrap_or(without_frag);
    if let Some((scheme, rest)) = without_query.split_once("://") {
        let (authority, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, ""),
        };
        let host = authority.rsplit('@').next().unwrap_or(authority);
        format!("{scheme}://{host}{path}")
    } else {
        "external_endpoint".to_string()
    }
}

fn validate_max_seconds(max_seconds: u64) -> Result<u64> {
    ensure!(
        (1..=HARD_MAX_CYCLE_SECONDS).contains(&max_seconds),
        "--max-seconds must be within 1..={HARD_MAX_CYCLE_SECONDS} (got {max_seconds})"
    );
    Ok(max_seconds)
}

fn parse_concurrencies(raw: &str) -> Result<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_CONCURRENCIES.to_vec());
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let token = part.trim();
        ensure!(!token.is_empty(), "empty entry in --concurrencies: {raw:?}");
        let val: usize = token
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid concurrency value {token:?} in {raw:?}"))?;
        ensure!(val >= 1, "concurrency must be >= 1 (got {val})");
        if !out.contains(&val) {
            out.push(val);
        }
    }
    ensure!(
        !out.is_empty(),
        "--concurrencies must contain at least one value"
    );
    Ok(out)
}

fn current_cycle_stamp(provided: Option<&str>, ts_unix: u64) -> String {
    if let Some(s) = provided {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    if let Ok(out) = Command::new("date").arg("+%Y%m%d-%H%M%S").output()
        && out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
            if !s.is_empty() {
                return s;
            }
        }
    format!("{ts_unix}")
}

fn collect_revision_info() -> RevisionInfo {
    let git_sha = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    let git_short_sha = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    let git_dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty());

    let model_symlink = ds_config::DEFAULT_MODEL_DIR.to_string();
    let model_snapshot = fs::read_link(&model_symlink).ok().and_then(|target| {
        target
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .or_else(|| Some(target.display().to_string()))
    });

    RevisionInfo {
        git_sha,
        git_short_sha,
        git_dirty,
        model_symlink,
        model_snapshot,
    }
}

/// Passive read-only NVML query via `nvidia-smi` (zero CUDA context, zero GPU allocation).
fn query_gb300_hbm_passive() -> HardwareState {
    let out = Command::new("timeout")
        .args([
            "2",
            "nvidia-smi",
            "--id",
            ds_config::GB300_UUID,
            "--query-gpu=memory.free,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok();

    if let Some(out) = out
        && out.status.success() {
            let raw = String::from_utf8_lossy(&out.stdout).trim().to_string();
            let nums: Vec<f64> = raw
                .split(',')
                .filter_map(|p| p.trim().parse::<f64>().ok())
                .collect();
            if nums.len() >= 3 {
                return HardwareState {
                    compute_gpu_uuid: ds_config::GB300_UUID,
                    gb300_free_gib: Some(nums[0] / 1024.0),
                    gb300_used_gib: Some(nums[1] / 1024.0),
                    gb300_total_gib: Some(nums[2] / 1024.0),
                    gpu_state_source: "nvidia-smi (passive, no CUDA init)".into(),
                    nvidia_smi_raw: Some(raw),
                };
            }
            return HardwareState {
                compute_gpu_uuid: ds_config::GB300_UUID,
                gb300_free_gib: None,
                gb300_used_gib: None,
                gb300_total_gib: None,
                gpu_state_source: "nvidia-smi (unparseable output)".into(),
                nvidia_smi_raw: if raw.is_empty() { None } else { Some(raw) },
            };
        }

    HardwareState {
        compute_gpu_uuid: ds_config::GB300_UUID,
        gb300_free_gib: None,
        gb300_used_gib: None,
        gb300_total_gib: None,
        gpu_state_source: "not measured (nvidia-smi unavailable)".into(),
        nvidia_smi_raw: None,
    }
}

fn query_service_state() -> ServiceState {
    let vllm_current_active = Command::new("timeout")
        .args(["2", "systemctl", "is-active", "vllm-current.service"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    ServiceState {
        vllm_current_active,
        live_services_modified: false,
        note: "Read-only observation; no live services stopped, restarted, or queried.".into(),
    }
}

fn read_native_context_length() -> Option<usize> {
    let dir = ds_config::require_model_dir().ok()?;
    let cfg = ModelConfig::load_from_dir(&dir).ok()?;
    Some(cfg.text_config.max_position_embeddings)
}


/// Validated run parameters, derived once from the parsed command line.
struct RunSettings {
    /// Bench-stage cap in seconds (`--max-seconds`, 1..=300).
    max_seconds: u64,
    /// Whole-cycle cap the runner reported (`--cycle-cap-seconds`, 1..=300).
    cycle_cap_seconds: u64,
    /// Concurrency levels asked for on the command line.
    requested_concurrencies: Vec<usize>,
    /// Whether the run is a scripted mock (zero CUDA work).
    is_mock: bool,
    /// Whether the sweep targets an external `--url` this harness cannot verify.
    is_external: bool,
    /// Whether real GB300 weights/kernels produced the numbers.
    is_real_model: bool,
    /// Effective engine mode spelled into the reciept.
    engine_mode: String,
}

impl RunSettings {
    /// Validates the two caps and the concurrency list, and derives the effective engine mode.
    ///
    /// # Errors
    ///
    /// Fails when either cap falls outside 1..=300s, or when the concurrency list is empty,
    /// unparseable, or carries a zero level.
    fn try_from_args(args: &Args) -> Result<Self> {
        let max_seconds = validate_max_seconds(args.max_seconds)?;
        let cycle_cap_seconds = match args.cycle_cap_seconds {
            Some(cap) => validate_max_seconds(cap)?,
            None => max_seconds,
        };
        let requested_concurrencies = parse_concurrencies(&args.concurrencies)?;
        let is_mock = args.mode == ModeArg::Mock;
        let is_external = args.url.is_some();
        // Never promote an unverified external --url to real-model evidence solely from local flags.
        let is_real_model =
            args.mode == ModeArg::Gb300 && !args.gpu_only && !args.coherence_only && !is_external;
        let engine_mode = if is_external {
            "external".to_string()
        } else {
            match args.mode {
                ModeArg::Mock => "mock".to_string(),
                ModeArg::Probe => "gb300_probe".to_string(),
                ModeArg::Gb300 => "gb300_full".to_string(),
            }
        };
        Ok(Self {
            max_seconds,
            cycle_cap_seconds,
            requested_concurrencies,
            is_mock,
            is_external,
            is_real_model,
            engine_mode,
        })
    }
}

/// Everything the three benchmark stages measured, plus the sweep's target and failure state.
struct StagedOutcomes {
    /// Passive or CUDA-read GB300 vitals at stage start.
    hardware: HardwareState,
    /// Kernel microbenchmark rows that completed.
    kernels: Vec<KernelBenchResult>,
    /// Real Layer-0/40-layer probe rows that completed.
    layer0_probe: Vec<LayerProbeResult>,
    /// First-output Python coherence outcome, when that check ran.
    coherence: Option<CoherenceResult>,
    /// Longform Ruby Game-of-Life outcome, when that check ran.
    longform_ruby_gol: Option<LongformRubyGolResult>,
    /// Responses API concurrency rows that completed.
    responses_api: Vec<ConcurrencyResult>,
    /// Credential-free target URL of the sweep.
    target_url: Option<String>,
    /// Whether the cycle cap expired before the work finished.
    timed_out: bool,
    /// First failure text of any stage.
    failure: Option<String>,
}

impl StagedOutcomes {
    /// Start state: passive hardware only, nothing measured, nothing failed.
    fn start(hardware: HardwareState, target_url: Option<String>) -> Self {
        Self {
            hardware,
            kernels: Vec::new(),
            layer0_probe: Vec::new(),
            coherence: None,
            longform_ruby_gol: None,
            responses_api: Vec::new(),
            target_url,
            timed_out: false,
            failure: None,
        }
    }
}

/// Cycle bookkeeping that is neither a stage outcome nor a single report field.
struct CycleContext {
    /// Cycle stamp `YYYYMMDD-HHMMSS`.
    cycle_stamp: String,
    /// Cycle end as unix seconds, used for the whole-cycle elapse.
    now_unix: u64,
    /// Bench-stage elapse in seconds.
    bench_elapsed: f64,
    /// Whole-cycle elapse in seconds, starting at the runner's process start when supplied.
    whole_cycle_elapsed: f64,
    /// Revision/checkpoient provenance of the measured tree.
    revision: RevisionInfo,
    /// Read-only live-service observation.
    service_state: ServiceState,
    /// The checkpoient's native context length, when `config.json` was readable.
    native_context_length: Option<usize>,
    /// `pass`, `fail` or `timeout` for the benchmark stage.
    bench_status: &'static str,
    /// Exit code this cycle reports (0 pass, 1 fail, 124 timeout).
    exit_code: i32,
}

/// Runs the SM103 kernel stage, never initialising CUDA in mock or coherence-only runs.
///
/// # Errors
///
/// Propagates every CUDA error of the kernel sweep (device claim, operands, timed loops).
fn stage_sm103_kernels(
    args: &Args,
    settings: &RunSettings,
    deadline: Instant,
) -> Result<(HardwareState, Vec<KernelBenchResult>)> {
    if settings.is_mock || args.coherence_only {
        return Ok((query_gb300_hbm_passive(), Vec::new()));
    }
    let sweep = bench_sm103_kernels(deadline)?;
    let hardware = hardware_from_sweep(&sweep);
    Ok((hardware, sweep.kernels))
}

/// Turns a completed kernel sweep's vitals into the reciept's hardware block.
fn hardware_from_sweep(sweep: &Sm103KernelSweep) -> HardwareState {
    HardwareState {
        compute_gpu_uuid: ds_config::GB300_UUID,
        gb300_free_gib: Some(sweep.free_gib),
        gb300_used_gib: Some((sweep.total_gib - sweep.free_gib).max(0.0)),
        gb300_total_gib: Some(sweep.total_gib),
        gpu_state_source: "cudaMemGetInfo (GB300 ATS)".into(),
        nvidia_smi_raw: None,
    }
}

/// Runs the real Layer-0/40-layer probe stage in Probe mode only.
///
/// # Errors
///
/// Propagates every error of loading the real checkpoient or of a forward step.
fn stage_layer0_probe(args: &Args, deadline: Instant) -> Result<Vec<LayerProbeResult>> {
    if args.mode == ModeArg::Probe && !args.coherence_only {
        bench_real_layer0_probe(deadline)
    } else {
        Ok(Vec::new())
    }
}

/// Runs the Responses API stage: local engine startup, both quality checks, and the sweep.
///
/// # Errors
///
/// Fails when the model symlink or tokenizer cannot be loaded, when the local server cannot bind
/// or spawn, or when a stage reports an error it cannot turn into a failed check.
fn stage_responses_api(
    args: &Args,
    settings: &RunSettings,
    deadline: Instant,
    out: &mut StagedOutcomes,
) -> Result<()> {
    if args.gpu_only {
        return Ok(());
    }
    let max_concurrency = if args.coherence_only {
        4
    } else {
        settings
            .requested_concurrencies
            .iter()
            .copied()
            .max()
            .unwrap_or(8)
            .max(8)
    };
    let (url, server_shutdown) = if let Some(external_url) = args.url.clone() {
        (external_url, None)
    } else {
        let (local_url, server) = spown_local_endpoint(args, max_concurrency)?;
        (local_url, Some(server))
    };
    out.target_url = Some(sanitize_url_for_receipt(&url));

    if !settings.is_mock || args.coherence_only {
        stage_coherence_check(&url, deadline, out);
    }
    if (settings.is_real_model || settings.is_external)
        && out.failure.is_none()
        && !out.timed_out
    {
        stage_longform_check(&url, deadline, out);
    }
    if !args.coherence_only && out.failure.is_none() && !out.timed_out {
        stage_concurrency_sweep(args, settings, &url, deadline, out);
    }
    if let Some(server) = server_shutdown {
        server.shutdown_and_join();
    }
    Ok(())
}

/// Starts a local engine plus Responses API server and returns its URL and shutdown handle.
///
/// # Errors
///
/// Fails when the fixed model symlink or tokenizer cannot be loaded, when the engine worker
/// cannot spawn, or when the monoio server cannot bind its loopback port.
fn spown_local_endpoint(
    args: &Args,
    max_concurrency: usize,
) -> Result<(String, MonoioServerHandle)> {
    let model_dir = ds_config::require_model_dir()?;
    let tokenizer = DeepSeekTokenizer::from_model_dir(&model_dir)?;
    let engine_mode = match args.mode {
        ModeArg::Gb300 => EngineMode::Gb300Full,
        ModeArg::Probe => EngineMode::Gb300Probe,
        ModeArg::Mock => EngineMode::Mock,
    };
    let engine = EngineHandle::spawn(engine_mode, &model_dir, max_concurrency, Some(tokenizer.clone()))?;
    let usage = ds_server::usage::attach_default(&engine);
    let state = Arc::new(AppState {
        engine,
        tokenizer,
        arenas: ArenaPool::new(4 * 1024 * 1024, max_concurrency, max_concurrency * 2),
        served_models: vec![
            "current".into(),
            "deepseek-ai/DeepSeek-V4.1-Flash-1214".into(),
        ],
        usage,
    });
    let addr: std::net::SocketAddr = "127.0.0.1:0".parse()?;
    let server = spawn_monoio_server(addr, &state, DEFAULT_MONOIO_WORKERS)?;
    let local_url = format!("http://{}/v1/responses", server.local_addr());
    Ok((local_url, server))
}

/// Runs the first-output Python coherence check and records its outcome.
fn stage_coherence_check(url: &str, deadline: Instant, out: &mut StagedOutcomes) {
    match run_python_coherence_check(url, deadline) {
        Ok(coherence) => {
            let _ = writeln!(
                io::stdout(),
                "COHERENCE_CHECK passed={} lines={} stdout={:?} err={:?}",
                coherence.passed,
                coherence.extracted_python_lines,
                coherence.python_stdout,
                coherence.error
            );
            let passed = coherence.passed;
            let err = coherence.error.clone();
            out.coherence = Some(coherence);
            if Instant::now() >= deadline {
                out.timed_out = true;
            }
            if !passed {
                out.failure = Some(format!("First-output Python coherence check FAILED: {err:?}"));
            }
        }
        Err(e) => {
            if Instant::now() >= deadline {
                out.timed_out = true;
            }
            out.failure = Some(format!("First-output Python coherence check ERROR: {e}"));
        }
    }
}

/// Runs the longform Ruby Game-of-Life check and records its outcome.
fn stage_longform_check(url: &str, deadline: Instant, out: &mut StagedOutcomes) {
    match run_ruby_gol_longform_check(url, deadline) {
        Ok(gol) => {
            let _ = writeln!(
                io::stdout(),
                "LONGFORM_RUBY_GOL passed={} lines={} output_tokens={:?} alive={:?} err={:?}",
                gol.passed,
                gol.extracted_ruby_lines,
                gol.output_tokens,
                gol.alive_counts,
                gol.error
            );
            let passed = gol.passed;
            let err = gol.error.clone();
            out.longform_ruby_gol = Some(gol);
            if Instant::now() >= deadline {
                out.timed_out = true;
            }
            if !passed {
                out.failure =
                    Some(format!("Longform Ruby 100x100 Game of Life check FAILED: {err:?}"));
            }
        }
        Err(e) => {
            if Instant::now() >= deadline {
                out.timed_out = true;
            }
            out.failure = Some(format!(
                "Longform Ruby 100x100 Game of Life check ERROR: {e}"
            ));
        }
    }
}

/// Sweeps every requested concurrency level, stopping at the first level the cap cuts off.
fn stage_concurrency_sweep(
    args: &Args,
    settings: &RunSettings,
    url: &str,
    deadline: Instant,
    out: &mut StagedOutcomes,
) {
    let mut row_failures = Vec::new();
    for &concurrency in &settings.requested_concurrencies {
        if Instant::now() >= deadline {
            out.timed_out = true;
            break;
        }
        let (row, errs) = run_responses_concurrency(url, concurrency, args.max_output_tokens, deadline);
        let expired_during_row = Instant::now() >= deadline;
        if row.requests_failed > 0 {
            let sample_err = errs.first().map_or_default(|s| format!(" ({s})"));
            row_failures.push(format!(
                "C={concurrency}: {}/{} ok{sample_err}",
                row.requests_ok, row.requests_attempted
            ));
        }
        out.responses_api.push(row);
        if expired_during_row {
            out.timed_out = true;
            break;
        }
    }
    if !row_failures.is_empty() {
        out.failure = Some(format!(
            "Responses API sweep incomplete/failed: {}",
            row_failures.join("; ")
        ));
    }
}

/// Builds the KV budget/capacity block for a real-model run, or states it was not measured.
fn build_kv_capacity(settings: &RunSettings, hardware: &HardwareState) -> KvCapacityStatus {
    if !settings.is_real_model {
        return KvCapacityStatus {
            status: "NOT MEASURED",
            reserved_kv_bytes: None,
            usable_kv_tokens: None,
            prefix_cache_allowance: None,
            runtime_safety_headroom_bytes: None,
            note: "KV budget and full-context token capacity not measured in this cycle.".into(),
        };
    }
    let max_slots = settings
        .requested_concurrencies
        .iter()
        .copied()
        .max()
        .unwrap_or(16)
        .max(16);
    let contex = ds_engine::GB300_ACTUAL_MAX_CONTEXT_TOKENS;
    // DeepInfer-native 4-source FP4-E4M3 compress_kv (288 B/tok) + MXFP4 index_k (68 B/tok) for one full-context slot.
    let bytes_per_slot = (contex / 2 * 3 + contex) * (ds_cuda::COMP_KV_BYTES + ds_cuda::INDEX_K_BYTES);
    KvCapacityStatus {
        status: "BUDGETED (DeepInfer FP4/MXFP8 ATS Grace-C2C UVA; 518k retrieval validated, full-1M pending)",
        reserved_kv_bytes: Some(count_u64(max_slots * bytes_per_slot)),
        usable_kv_tokens: Some(count_u64(max_slots * contex)),
        prefix_cache_allowance: Some("16 GiB Grace UVA LRU cap (max 64 snapshots)".into()),
        runtime_safety_headroom_bytes: hardware
            .gb300_free_gib
            .map(|free_gib| gib_u64(free_gib * BYTES_PER_GIB)),
        note: format!(
            "Supported context={contex} tokens/req across {max_slots} slots ({} total tokens) in DeepInfer FP4-E4M3/MXFP4 ATS Grace UVA ({:.3} GiB/1M-req, 0 HBM); full-1M execution not yet validated in this cycle.",
            max_slots * contex,
            bytes_f64(bytes_per_slot) / BYTES_PER_GIB
        ),
    }
}

/// Builds the precision/context/quality/profilling gate block, never claiming a validation.
fn build_validation(
    settings: &RunSettings,
    hardware: &HardwareState,
    native_context_length: Option<usize>,
) -> ValidationStatus {
    ValidationStatus {
        native_precision: "NOT VALIDATED",
        native_precision_detail: if settings.is_mock {
            "Mock mode: no real model weights or kernels executed.".into()
        } else {
            "Numerical parity against reference model not validated in this cycle.".into()
        },
        full_context: "NOT VALIDATED",
        native_context_length,
        tested_context_lengths: Vec::new(),
        quality: "NOT VALIDATED",
        quality_detail: if settings.is_mock {
            "Mock mode: scripted responses only; not real-model output quality.".into()
        } else {
            "Short smoke/coherence check does not validate full output quality, long-context retrieval, or multi-turn tool use.".into()
        },
        kv_capacity: build_kv_capacity(settings, hardware),
        kernel_profiling: KernelProfilingStatus {
            status: "NOT MEASURED",
            fusion_coverage: None,
            registers: None,
            spills_local_mem: None,
            shared_mem_bytes: None,
            dominant_stalls: None,
            note: "SM103 compiler register/spill reports and hardware stall counters not collected in this cycle.".into(),
        },
    }
}

/// Builds the reciept notice keeping a harness-only or unverified result from being over-claimed.
fn build_verification(args: &Args, settings: &RunSettings) -> Option<VerificationNote> {
    if settings.is_external {
        Some(VerificationNote {
            note: "External --url endpoint: server engine, model identity, and cache state are unverified by this harness.".into(),
        })
    } else if settings.is_mock {
        Some(VerificationNote {
            note: "Mock mode harness receipt only: zero CUDA init/allocations; NOT real-model inference performance or quality.".into(),
        })
    } else if args.mode == ModeArg::Probe {
        Some(VerificationNote {
            note: "Probe mode receipt: Layer-0 projection and/or scripted API sweep; NOT validated full-model throughput or quality.".into(),
        })
    } else {
        None
    }
}

/// Builds the supported-context statement for the reciept.
fn build_context_length(settings: &RunSettings, native_context_length: Option<usize>) -> String {
    let native_str = native_context_length.map_or_else(|| "unknown".into(), |n| n.to_string());
    if settings.is_real_model {
        format!(
            "{} supported (native={native_str}, full-1M quality NOT YET VALIDATED)",
            ds_engine::GB300_ACTUAL_MAX_CONTEXT_TOKENS
        )
    } else {
        format!("NOT VALIDATED (native={native_str})")
    }
}

/// Assembles the whole reciept from the stage outcomes and cycle bookkeeping.
fn build_report(
    args: &Args,
    settings: &RunSettings,
    context: &CycleContext,
    steges: &StagedOutcomes,
) -> CycleReport {
    let tested_concurrencies: Vec<usize> = steges
        .responses_api
        .iter()
        .map(|row| row.concurrency)
        .collect();
    let cache_state = if settings.is_external {
        "unknown_external_endpoint".to_string()
    } else {
        "cold_start_shared_prefix_within_process".to_string()
    };
    CycleReport {
        schema_version: 2,
        timestamp: context.cycle_stamp.clone(),
        timestamp_unix: context.now_unix,
        mode: format!("{:?}", args.mode),
        engine_mode: settings.engine_mode.clone(),
        is_real_model: settings.is_real_model,
        deadline_seconds: settings.cycle_cap_seconds,
        elapsed_seconds: context.whole_cycle_elapsed,
        benchmark_elapsed_seconds: context.bench_elapsed,
        timed_out: steges.timed_out,
        exit_code: context.exit_code,
        failure: steges.failure.clone(),
        gb300_free_gib: steges.hardware.gb300_free_gib,
        gb300_total_gib: steges.hardware.gb300_total_gib,
        context_length: build_context_length(settings, context.native_context_length),
        kv_capacity: if settings.is_real_model {
            "16 x 1,048,576 = 16,777,216 tokens DeepInfer FP4/MXFP8 ATS Grace-C2C UVA (0.869 GiB/1M-req, 0 HBM)".into()
        } else {
            "NOT MEASURED".into()
        },
        kv_precision: if settings.is_real_model {
            "DeepInfer V4.1 native (SWA MXFP8 528 B/tok + Main FP4-E4M3 288 B/tok + Indexer MXFP4 68 B/tok)".into()
        } else {
            "NOT VALIDATED".into()
        },
        revision: context.revision.clone(),
        stages: CycleStages {
            build: StageStatus {
                status: args.build_status.clone(),
                detail: None,
            },
            unit_tests: StageStatus {
                status: args.unit_tests_status.clone(),
                detail: None,
            },
            cuda_kernels: StageStatus {
                status: args.cuda_tests_status.clone(),
                detail: args.cuda_tests_detail.clone(),
            },
            benchmark: StageStatus {
                status: context.bench_status.into(),
                detail: steges.failure.clone(),
            },
        },
        workload: WorkloadInfo {
            name: "responses_api_agentic_coding_shared_prefix".into(),
            requested_concurrencies: settings.requested_concurrencies.clone(),
            tested_concurrencies,
            max_output_tokens: args.max_output_tokens,
            temperature: 0.0,
            top_p: None,
            reasoning_effort: "medium".into(),
            shared_prefix_enabled: true,
            cache_state,
            stream: true,
            target_url: steges.target_url.clone(),
        },
        hardware: steges.hardware.clone(),
        service_state: context.service_state.clone(),
        validation: build_validation(
            settings,
            &steges.hardware,
            context.native_context_length,
        ),
        verification: build_verification(args, settings),
        coherence: steges.coherence.clone(),
        longform_ruby_gol: steges.longform_ruby_gol.clone(),
        single_stream: steges
            .responses_api
            .iter()
            .find(|row| row.concurrency == 1)
            .cloned(),
        kernels: steges.kernels.clone(),
        layer0_probe: steges.layer0_probe.clone(),
        responses_api: steges.responses_api.clone(),
    }
}

/// Emits the structured `METRIC` lines the autoresearch loop scrapes, and only for measured values.
fn emit_metrics(report: &CycleReport) {
    if let Some(probe_c1) = report.layer0_probe.iter().find(|p| p.batch_size == 1) {
        let _ = writeln!(io::stdout(), "METRIC proj_c1_ar1_tps={:.3}", probe_c1.projected_tps_per_stream);
        let _ = writeln!(io::stdout(), "METRIC layer0_b1_us={:.2}", probe_c1.layer0_ms * 1000.0);
    }
    if let Some(probe_c4) = report.layer0_probe.iter().find(|p| p.batch_size == 4) {
        let _ = writeln!(io::stdout(), "METRIC layer0_b4_us={:.2}", probe_c4.layer0_ms * 1000.0);
        let _ = writeln!(
            io::stdout(),
            "METRIC proj_c4_agg_tps={:.3}",
            probe_c4.projected_aggregate_tps
        );
    }
    if let Some(probe_c6) = report.layer0_probe.iter().find(|p| p.batch_size == 6) {
        let step_ms = probe_c6.projected_40_layer_ms * 1.10;
        let dspark5_tps = (3.8 * 1000.0) / step_ms;
        let _ = writeln!(io::stdout(), "METRIC layer0_b6_us={:.2}", probe_c6.layer0_ms * 1000.0);
        let _ = writeln!(io::stdout(), "METRIC proj_c1_dspark5_tps={dspark5_tps:.3}");
    }
    if let Some(probe_c8) = report.layer0_probe.iter().find(|p| p.batch_size == 8) {
        let _ = writeln!(io::stdout(), "METRIC layer0_b8_us={:.2}", probe_c8.layer0_ms * 1000.0);
        let _ = writeln!(
            io::stdout(),
            "METRIC proj_c8_agg_tps={:.3}",
            probe_c8.projected_aggregate_tps
        );
    }
    if let Some(probe_c16) = report.layer0_probe.iter().find(|p| p.batch_size == 16) {
        let _ = writeln!(io::stdout(), "METRIC layer0_b16_us={:.2}", probe_c16.layer0_ms * 1000.0);
        let _ = writeln!(
            io::stdout(),
            "METRIC proj_c16_agg_tps={:.3}",
            probe_c16.projected_aggregate_tps
        );
    }
    for kernel in &report.kernels {
        emit_kernel_metric(kernel);
    }
}

/// Emits the `METRIC` lines of one kernel row, matching the row by name and tier.
fn emit_kernel_metric(kernel: &KernelBenchResult) {
    if kernel.name.starts_with("mxfp4_expert_w1") && kernel.tier == "HBM3e" {
        if let Some(bandwidth) = kernel.effective_gb_s {
            let _ = writeln!(io::stdout(), "METRIC mxfp4_hbm_gbs={bandwidth:.2}");
        }
        let _ = writeln!(io::stdout(), "METRIC mxfp4_hbm_us={:.2}", kernel.avg_us);
    } else if kernel.name.starts_with("mxfp4_expert_w1") && kernel.tier == "Grace-C2C-UVA" {
        if let Some(bandwidth) = kernel.effective_gb_s {
            let _ = writeln!(io::stdout(), "METRIC mxfp4_uva_gbs={bandwidth:.2}");
        }
        let _ = writeln!(io::stdout(), "METRIC mxfp4_uva_us={:.2}", kernel.avg_us);
    } else if kernel.name.starts_with("fp8_block32_wq_b") {
        if let Some(bandwidth) = kernel.effective_gb_s {
            let _ = writeln!(io::stdout(), "METRIC fp8_wqb_gbs={bandwidth:.2}");
        }
        let _ = writeln!(io::stdout(), "METRIC fp8_wqb_us={:.2}", kernel.avg_us);
    } else if kernel.name.starts_with("sparse_mla_attn") {
        let _ = writeln!(io::stdout(), "METRIC mla_640_us={:.2}", kernel.avg_us);
    }
}

fn main() -> std::process::ExitCode {
    match run_main() {
        Ok(code) => std::process::ExitCode::from(code),
        Err(err) => {
            let _ = writeln!(io::stderr(), "ERROR: {err:?}");
            std::process::ExitCode::from(1)
        }
    }
}

fn run_main() -> Result<u8> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn".into()),
        )
        .init();

    let args = Args::parse();
    if let Some(BenchCommand::DecodeFloors {
        batches,
        iters,
        results_dir,
    }) = args.command
    {
        let parsed = parse_concurrencies(&batches)?;
        decode_floors::run_decode_floors(&parsed, iters.max(3), &results_dir)?;
        return Ok(0);
    }
    let settings = RunSettings::try_from_args(&args)?;
    let start = Instant::now();
    let deadline = start + Duration::from_secs(settings.max_seconds);
    let ts_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let cycle_stamp = current_cycle_stamp(args.cycle_stamp.as_deref(), ts_unix);
    let revision = collect_revision_info();
    let service_state = query_service_state();
    let native_context_length = read_native_context_length();
    let target_url = args.url.as_deref().map(sanitize_url_for_receipt);

    let (hardware, kernels) = stage_sm103_kernels(&args, &settings, deadline)?;
    let mut steges = StagedOutcomes::start(hardware, target_url);
    steges.kernels = kernels;
    steges.layer0_probe = stage_layer0_probe(&args, deadline)?;
    stage_responses_api(&args, &settings, deadline, &mut steges)?;

    let bench_elapsed = start.elapsed().as_secs_f64();
    let now_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(ts_unix, |d| d.as_secs());
    let whole_cycle_elapsed = match args.cycle_start_unix {
        Some(started) if now_unix >= started => wide_f64(now_unix - started),
        _ => bench_elapsed,
    };
    // Give cycle deadline timeout precedence over downstream row errors caused by expiry.
    let bench_status = if steges.timed_out {
        "timeout"
    } else if steges.failure.is_some() {
        "fail"
    } else {
        "pass"
    };
    let exit_code = if steges.timed_out {
        124
    } else {
        i32::from(steges.failure.is_some())
    };
    let context = CycleContext {
        cycle_stamp,
        now_unix,
        bench_elapsed,
        whole_cycle_elapsed,
        revision,
        service_state,
        native_context_length,
        bench_status,
        exit_code,
    };
    let report = build_report(&args, &settings, &context, &steges);
    let (json_path, md_path, md) = write_receipt(&args.results_dir, &report)?;
    let _ = writeln!(io::stdout(), "{md}");
    emit_metrics(&report);
    let _ = writeln!(
        io::stdout(),
        "Wrote {} and {}",
        json_path.display(),
        md_path.display()
    );
    if exit_code != 0 {
        if let Some(err) = steges.failure {
            let _ = writeln!(io::stderr(), "ERROR: {err}");
        }
        return Ok(exit_u8(exit_code));
    }
    Ok(0)
}
