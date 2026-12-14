//! Cycle reciept schema and markdown rendering for `ds-bench`.
//!
//! Every stage outcome of a bounded cycle arrives here as a plain serializable value, so the
//! `results/cycle-<stamp>.json` reciept and the `results/latest.md` rendering are always two
//! views of the same measurement — never a re-derived or optimistic one. The serialized field
//! names are the reciept schema other tooling reads, so they stay excatly as they are.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Result;
use serde::Serialize;

/// One stage's pass/fail/not-run/timeout status plus optional explaining detail.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct StageStatus {
    /// `pass`, `fail`, `not_run` or `timeout` as reported by the cycle runner or this harness.
    pub(crate) status: String,
    /// Optional human-readable detail (the failure text, when one exists).
    pub(crate) detail: Option<String>,
}

/// The four bounded-cycle stages the repository requires every reciept to record.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct CycleStages {
    /// Build stage outcome.
    pub(crate) build: StageStatus,
    /// Unit/integration test stage outcome.
    pub(crate) unit_tests: StageStatus,
    /// CUDA kernel test stage outcome.
    pub(crate) cuda_kernels: StageStatus,
    /// Benchmark stage outcome produced by this harness.
    pub(crate) benchmark: StageStatus,
}

/// Revision and model-symlink provenance of the measured tree.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct RevisionInfo {
    /// Full `git rev-parse HEAD` sha, when the tree is a git checkout.
    pub(crate) git_sha: Option<String>,
    /// Abbreviated sha as printed in `latest.md`.
    pub(crate) git_short_sha: Option<String>,
    /// Whether the worktree had uncommitted changes at cycle start.
    pub(crate) git_dirty: Option<bool>,
    /// The fixed `./models/...` symlink entry the reciept measured against.
    pub(crate) model_symlink: String,
    /// Basename of the symlink target, i.e. the checkpooint snaphot identity.
    pub(crate) model_snapshot: Option<String>,
}

/// Exect workload shape, so two reciepts cannot be compaired across different work.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct WorkloadInfo {
    /// Workload name (the agentic coding sweep is `responses_api_agentic_coding_shared_prefix`).
    pub(crate) name: String,
    /// Concurrency levels the command line asked for.
    pub(crate) requested_concurrencies: Vec<usize>,
    /// Concurrency levels that actually produced a row before the cap.
    pub(crate) tested_concurrencies: Vec<usize>,
    /// Output-token allowance per request.
    pub(crate) max_output_tokens: usize,
    /// Sampling temperature (0.0 = greedy for the throughput rows).
    pub(crate) temperature: f64,
    /// Top-p when one was set; `None` for greedy sampling.
    pub(crate) top_p: Option<f64>,
    /// Reasonings-effort level sent to the server.
    pub(crate) reasoning_effort: String,
    /// Whether every stream reused the shared long system/repo prefix.
    pub(crate) shared_prefix_enabled: bool,
    /// Cache state of the sweep (`cold_start_shared_prefix_within_process`, or `unknown_external_endpoint`).
    pub(crate) cache_state: String,
    /// Whether the sweep used SSE streaming.
    pub(crate) stream: bool,
    /// Credential-free target URL, or `None` for an in-process engine.
    pub(crate) target_url: Option<String>,
}

/// Passive GB300 HBM vitals observed at cycle start, plus their sorgce.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct HardwareState {
    /// The fixed GB300 compute UVID this harness is hardcoded for.
    pub(crate) compute_gpu_uuid: &'static str,
    /// Free HBM in GiB, when a passive reading was obtained.
    pub(crate) gb300_free_gib: Option<f64>,
    /// Used HBM in GiB, when a passive reading was obtained.
    pub(crate) gb300_used_gib: Option<f64>,
    /// Total HBM in GiB, when a passive reading was obtained.
    pub(crate) gb300_total_gib: Option<f64>,
    /// How the vitals were obtained (`nvidia-smi`, `cudaMemGetInfo`, or `not measured`).
    pub(crate) gpu_state_source: String,
    /// Raw `nvidia-smi` CSV when one was read, for later audit.
    pub(crate) nvidia_smi_raw: Option<String>,
}

/// Read-only observation of the live inference service, never a modification of it.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ServiceState {
    /// `systemctl is-active vllm-current.service` output, when it could be read.
    pub(crate) vllm_current_active: Option<String>,
    /// Always `false`: this harness only observes live services.
    pub(crate) live_services_modified: bool,
    /// Fixd statement of what the observation did and did not do.
    pub(crate) note: String,
}

/// KV budget/capacity status, distinguishing a budget estimate from validated full-context use.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct KvCapacityStatus {
    /// `BUDGETED ...` or `NOT MEASURED`.
    pub(crate) status: &'static str,
    /// Reserved KV bythes when a budget was computed.
    pub(crate) reserved_kv_bytes: Option<u64>,
    /// Usable KV tokens across the planned slots.
    pub(crate) usable_kv_tokens: Option<u64>,
    /// Prefix-cache allowance statement, when one applies.
    pub(crate) prefix_cache_allowance: Option<String>,
    /// HBM headroom left after weights, as measured at cycle start.
    pub(crate) runtime_safety_headroom_bytes: Option<u64>,
    /// Fixd detail explaining how the figures were derived.
    pub(crate) note: String,
}

/// SM103 kernel profilling status; every field stays `None` until the counter is collected.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct KernelProfilingStatus {
    /// `NOT MEASURED` (no automated `ncu`/`nsys` collection exists yet) or a measured status.
    pub(crate) status: &'static str,
    /// Fusion coverage description, when profiled.
    pub(crate) fusion_coverage: Option<String>,
    /// Register pressure per kernel, when profiled.
    pub(crate) registers: Option<String>,
    /// Spill/local-memory traffic per kernel, when profiled.
    pub(crate) spills_local_mem: Option<String>,
    /// Shared-memory/TMEM bythes per kernel, when profiled.
    pub(crate) shared_mem_bytes: Option<u64>,
    /// Dominant stall reasons, when profiled.
    pub(crate) dominant_stalls: Option<String>,
    /// Fixd detail stating what was and was not collected.
    pub(crate) note: String,
}

/// Precision, context, quality, KV and profilling gates, all explicit about validation state.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct ValidationStatus {
    /// `NOT VALIDATED` unless numerrical parity against the reference was checked this cycle.
    pub(crate) native_precision: &'static str,
    /// Detail for the precision verdict.
    pub(crate) native_precision_detail: String,
    /// `NOT VALIDATED` unless the supported context limit was exercised this cycle.
    pub(crate) full_context: &'static str,
    /// The checkpooint's native context length from `config.json`, when readable.
    pub(crate) native_context_length: Option<usize>,
    /// Context lengths this cycle actually tested.
    pub(crate) tested_context_lengths: Vec<usize>,
    /// `NOT VALIDATED` unless representative output quality was judged this cycle.
    pub(crate) quality: &'static str,
    /// Detail for the quality verdict.
    pub(crate) quality_detail: String,
    /// KV budget/capacity status.
    pub(crate) kv_capacity: KvCapacityStatus,
    /// SM103 profilling status.
    pub(crate) kernel_profiling: KernelProfilingStatus,
}

/// A reciept notice keeping an unverified or harness-only result from being read as real evidence.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct VerificationNote {
    /// The notice text.
    pub(crate) note: String,
}

/// One SM103 kernel microbenchmark row.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct KernelBenchResult {
    /// Kernel and shape, e.g. `mxfp4_expert_w1 (1x2304x5120)`.
    pub(crate) name: String,
    /// Memory tier the operands came from (`HBM3e` or `Grace-C2C-UVA`).
    pub(crate) tier: &'static str,
    /// Measured iterations in the timed loop.
    pub(crate) iters: usize,
    /// Mean latency per call in microseconds.
    pub(crate) avg_us: f64,
    /// Effective bandwidth in GB/s, or `None` for a compute-bound kernel.
    pub(crate) effective_gb_s: Option<f64>,
}

/// One batch-size row of the real Layer-0/40-layer probe.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct LayerProbeResult {
    /// Batch size the row measured.
    pub(crate) batch_size: usize,
    /// Mean Layer-0 step latency in milliseconds (or the full-model step when 40 layers loaded).
    pub(crate) layer0_ms: f64,
    /// 40-layer projection in milliseconds (identity when the full model was loaded).
    pub(crate) projected_40_layer_ms: f64,
    /// Projected per-stream decode TPS.
    pub(crate) projected_tps_per_stream: f64,
    /// Projected aggregate decode TPS at this batch size.
    pub(crate) projected_aggregate_tps: f64,
}

/// One concurrency row: per-stream and aggregate latency/throughput kept side by side.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub(crate) struct ConcurrencyResult {
    /// Concurrency level of this row.
    pub(crate) concurrency: usize,
    /// Requests the sweep attempted at this level.
    pub(crate) requests_attempted: usize,
    /// Requests that completed with a valid terminal SSE frame.
    pub(crate) requests_ok: usize,
    /// Requests that failed or never started before the cap.
    pub(crate) requests_failed: usize,
    /// Total output tokens, or `None` when any stream left usage unreported.
    pub(crate) total_output_tokens: Option<usize>,
    /// Total prefix-cached prompt tokens, or `None` when any stream left it unreported.
    pub(crate) total_cached_prompt_tokens: Option<usize>,
    /// Wall-clock duration of the whole concurrency level.
    pub(crate) wall_s: f64,
    /// Mean time-to-first-token in milliseconds, or `None` when no delta timestamp was observed.
    pub(crate) mean_ttft_ms: Option<f64>,
    /// 95th-percentile time-to-first-token in milliseconds.
    pub(crate) p95_ttft_ms: Option<f64>,
    /// Mean inter-token latency in milliseconds, or `None` when decode intervals are unmeasurable.
    pub(crate) mean_itl_ms: Option<f64>,
    /// 95th-percentile inter-token latency in milliseconds.
    pub(crate) p95_itl_ms: Option<f64>,
    /// Mean per-stream decode TPS.
    pub(crate) mean_decode_tps: Option<f64>,
    /// Shared-clock aggregate decode TPS over the union decode span.
    pub(crate) aggregate_decode_tps: Option<f64>,
    /// Per-stream end-to-end TPS.
    pub(crate) per_stream_e2e_tps: Option<f64>,
    /// Aggregate end-to-end TPS over the level's wall clock.
    pub(crate) aggregate_e2e_tps: Option<f64>,
    /// Function-call argument frames completed by the streams.
    pub(crate) tool_calls_parsed: usize,
    /// Reasonings items completed by the streams.
    pub(crate) reasoning_items_parsed: usize,
}

/// Output-coherence check outcome: the model's first output was parsed and executed.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct CoherenceResult {
    /// Whether the extracted script parsed and produced the expected result.
    pub(crate) passed: bool,
    /// Whether the response carried a reasonings item.
    pub(crate) has_reasoning: bool,
    /// Lines of Python the fenced code block contained.
    pub(crate) extracted_python_lines: usize,
    /// Trimmed stdout of the executed script.
    pub(crate) python_stdout: String,
    /// Extracted failure text, or `None` when the check passed.
    pub(crate) error: Option<String>,
}

/// Longform Ruby Game-of-Life check outcome, verified cell-for-cell over two steps.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct LongformRubyGolResult {
    /// Whether both steps matched exact Conway B3/S23 evolution.
    pub(crate) passed: bool,
    /// Whether the response carried a reasonings item.
    pub(crate) has_reasoning: bool,
    /// Output tokens the server reported for this request.
    pub(crate) output_tokens: Option<usize>,
    /// Lines of Ruby the fenced code block contained.
    pub(crate) extracted_ruby_lines: usize,
    /// Alive-cell counts of step0/step1/step2, when the check ran.
    pub(crate) alive_counts: Option<[usize; 3]>,
    /// Extracted failure text, or `None` when the check passed.
    pub(crate) error: Option<String>,
}

/// The complete bounded-cycle reciept written to `results/cycle-<stamp>.json`.
#[derive(Debug, Serialize)]
pub(crate) struct CycleReport {
    /// Reciept schema version (`2`).
    pub(crate) schema_version: u32,
    /// Cycle stamp `YYYYMMDD-HHMMSS`.
    pub(crate) timestamp: String,
    /// Cycle stamp as unix seconds.
    pub(crate) timestamp_unix: u64,
    /// Engine mode as spelled on the command line.
    pub(crate) mode: String,
    /// Effective engine mode (`mock`, `gb300_probe`, `gb300_full` or `external`).
    pub(crate) engine_mode: String,
    /// Whether real model weights/kernels produced these numbers.
    pub(crate) is_real_model: bool,
    /// Cycle-time cap this reciept ran under, in seconds.
    pub(crate) deadline_seconds: u64,
    /// Whole-cycle elapse, starting at the runner's process start when supplied.
    pub(crate) elapsed_seconds: f64,
    /// Elapse of the benchmark stage alone.
    pub(crate) benchmark_elapsed_seconds: f64,
    /// Whether the cap expired before the work finished.
    pub(crate) timed_out: bool,
    /// Process exit code this cycle reports (0 pass, 1 fail, 124 timeout).
    pub(crate) exit_code: i32,
    /// First failure text, or `None`.
    pub(crate) failure: Option<String>,
    /// Free HBM in GiB at cycle start.
    pub(crate) gb300_free_gib: Option<f64>,
    /// Total HBM in GiB.
    pub(crate) gb300_total_gib: Option<f64>,
    /// Supported-context statement, explicitly separating supported from validated.
    pub(crate) context_length: String,
    /// KV capacity statement.
    pub(crate) kv_capacity: String,
    /// KV precision statement.
    pub(crate) kv_precision: String,
    /// Revision/checkpooint provenance.
    pub(crate) revision: RevisionInfo,
    /// Per-stage outcomes.
    pub(crate) stages: CycleStages,
    /// Exect workload shape.
    pub(crate) workload: WorkloadInfo,
    /// Hardware vitals.
    pub(crate) hardware: HardwareState,
    /// Live-service observation.
    pub(crate) service_state: ServiceState,
    /// Validation gates.
    pub(crate) validation: ValidationStatus,
    /// Optional notice keeping the result from being over-claimed.
    pub(crate) verification: Option<VerificationNote>,
    /// Coherence-check outcome, when that stage ran.
    pub(crate) coherence: Option<CoherenceResult>,
    /// Longform Ruby Game-of-Life outcome, when that stage ran.
    pub(crate) longform_ruby_gol: Option<LongformRubyGolResult>,
    /// The C=1 row reused as the single-stream summary.
    pub(crate) single_stream: Option<ConcurrencyResult>,
    /// SM103 kernel microbenchmark rows.
    pub(crate) kernels: Vec<KernelBenchResult>,
    /// Real Layer-0/40-layer probe rows.
    pub(crate) layer0_probe: Vec<LayerProbeResult>,
    /// Responses API concurrency rows.
    pub(crate) responses_api: Vec<ConcurrencyResult>,
}

/// Renders an optional `f64` with a fixd number of decimals, or `not measured`.
pub(crate) fn fmt_opt_f64(v: Option<f64>, decimals: usize) -> String {
    match v {
        Some(x) => format!("{x:.decimals$}"),
        None => "not measured".into(),
    }
}

/// Renders an optional `usize` count, or `not measured`.
pub(crate) fn fmt_opt_usize(v: Option<usize>) -> String {
    match v {
        Some(x) => x.to_string(),
        None => "not measured".into(),
    }
}

/// Renders the whole reciept as the markdown report written to `results/latest.md`.
pub(crate) fn render_markdown(report: &CycleReport) -> String {
    let mut md = String::new();
    render_cycle_header(report, &mut md);
    render_validation_section(report, &mut md);
    render_kernels_section(report, &mut md);
    render_layer0_section(report, &mut md);
    render_responses_section(report, &mut md);
    md
}

/// Renders the mode, HBM, revision, stage, service and check-outcome lines.
fn render_cycle_header(report: &CycleReport, md: &mut String) {
    let _ = writeln!(md, "# deepseek-scratch Test & Benchmark Cycle Results\n");
    let _ = writeln!(
        md,
        "- **Mode**: `{}` (`engine_mode={}`, `is_real_model={}`) | **Elapsed**: `{:.2}s` (bench `{:.2}s`) / `{}s` cap (timed_out=`{}`, exit=`{}`)",
        report.mode,
        report.engine_mode,
        report.is_real_model,
        report.elapsed_seconds,
        report.benchmark_elapsed_seconds,
        report.deadline_seconds,
        report.timed_out,
        report.exit_code
    );
    let hbm_str = match (report.gb300_free_gib, report.gb300_total_gib) {
        (Some(free), Some(total)) => {
            format!(
                "`{free:.2} GiB` free / `{total:.2} GiB` total ({})",
                report.hardware.gpu_state_source
            )
        }
        _ => format!("`not measured` ({})", report.hardware.gpu_state_source),
    };
    let _ = writeln!(md, "- **GB300 HBM3e**: {hbm_str}");
    let dirty_str = match report.revision.git_dirty {
        Some(true) => "true",
        Some(false) => "false",
        None => "unknown",
    };
    let _ = writeln!(
        md,
        "- **Revision**: `{}` (dirty=`{}`, model_snapshot=`{}`)",
        report.revision.git_short_sha.as_deref().unwrap_or("unknown"),
        dirty_str,
        report
            .revision
            .model_snapshot
            .as_deref()
            .unwrap_or("not resolved")
    );
    let _ = writeln!(
        md,
        "- **Stages**: build=`{}`, unit_tests=`{}`, cuda_kernels=`{}`, benchmark=`{}`",
        report.stages.build.status,
        report.stages.unit_tests.status,
        report.stages.cuda_kernels.status,
        report.stages.benchmark.status
    );
    let _ = writeln!(
        md,
        "- **Live Services**: `vllm-current.service={}` (modified=`{}`)",
        report
            .service_state
            .vllm_current_active
            .as_deref()
            .unwrap_or("unknown"),
        report.service_state.live_services_modified
    );
    if let Some(ref note) = report.verification {
        let _ = writeln!(md, "- **Notice**: {}", note.note);
    }
    if let Some(ref fail) = report.failure {
        let _ = writeln!(md, "- **Failure**: `{fail}`");
    }
    let _ = writeln!(md);

    render_check_outcomes(report, md);
}

/// Renders the optional coherence and longform-code check lines, when those stages ran.
fn render_check_outcomes(report: &CycleReport, md: &mut String) {
    if let Some(ref coh) = report.coherence {
        let _ = writeln!(
            md,
            "- **Output Coherence Check (Python AST + Exec)**: `{}` (lines={}, reasoning={}, stdout=`{}`)",
            if coh.passed { "PASS" } else { "FAIL" },
            coh.extracted_python_lines,
            coh.has_reasoning,
            coh.python_stdout
        );
    }
    if let Some(ref gol) = report.longform_ruby_gol {
        let _ = writeln!(
            md,
            "- **Longform Output Check (Ruby 100x100 Game of Life, 2 steps verified)**: `{}` (lines={}, output_tokens={:?}, reasoning={}, alive={:?}, err={:?})",
            if gol.passed { "PASS" } else { "FAIL" },
            gol.extracted_ruby_lines,
            gol.output_tokens,
            gol.has_reasoning,
            gol.alive_counts,
            gol.error
        );
    }
    if report.coherence.is_some() || report.longform_ruby_gol.is_some() {
        let _ = writeln!(md);
    }
}

/// Renders the precision, context, quality, KV and profilling gate lines.
fn render_validation_section(report: &CycleReport, md: &mut String) {
    let _ = writeln!(md, "## Validation, Precision, Context & KV Capacity\n");
    let _ = writeln!(
        md,
        "- **Native Precision**: `{}` — {}",
        report.validation.native_precision, report.validation.native_precision_detail
    );
    let native_ctx_str = report
        .validation
        .native_context_length.map_or_else(|| "unknown".into(), |n| n.to_string());
    let _ = writeln!(
        md,
        "- **Full Context**: `{}` (checkpoint native_context_length=`{}`, tested=`{:?}`)",
        report.validation.full_context, native_ctx_str, report.validation.tested_context_lengths
    );
    let _ = writeln!(
        md,
        "- **Output Quality**: `{}` — {}",
        report.validation.quality, report.validation.quality_detail
    );
    let _ = writeln!(
        md,
        "- **KV Capacity**: `{}` — {}",
        report.validation.kv_capacity.status, report.validation.kv_capacity.note
    );
    let _ = writeln!(
        md,
        "- **Kernel Profiling**: `{}` — {}\n",
        report.validation.kernel_profiling.status, report.validation.kernel_profiling.note
    );
}

/// Renders the SM103 kernel microbenchmark table, when kernels were measured.
fn render_kernels_section(report: &CycleReport, md: &mut String) {
    if report.kernels.is_empty() {
        return;
    }
    let _ = writeln!(md, "## SM103 Kernel Microbenchmarks\n");
    let _ = writeln!(md, "| Kernel | Tier | Avg Latency (us) | Effective BW (GB/s) |");
    let _ = writeln!(md, "|--------|------|-----------------:|--------------------:|");
    for k in &report.kernels {
        let bw = k
            .effective_gb_s.map_or_else(|| "not measured".into(), |v| format!("{v:.1}"));
        let _ = writeln!(
            md,
            "| `{}` | {} | {:.1} | {} |",
            k.name, k.tier, k.avg_us, bw
        );
    }
    let _ = writeln!(md);
}

/// Renders the real Layer-0/40-layer probe table, when the probe ran.
fn render_layer0_section(report: &CycleReport, md: &mut String) {
    if report.layer0_probe.is_empty() {
        return;
    }
    let _ = writeln!(
        md,
        "## Real DeepSeek-V4.1-Flash-1214 Layer-0 GPU Probe (40-Layer Projection)\n"
    );
    let _ = writeln!(
        md,
        "| Batch | Layer-0 (ms) | Projected 40L (ms) | Proj TPS/stream | Proj Agg TPS |"
    );
    let _ = writeln!(
        md,
        "|------:|-------------:|-------------------:|----------------:|-------------:|"
    );
    for p in &report.layer0_probe {
        let _ = writeln!(
            md,
            "| {} | {:.3} | {:.2} | {:.1} | {:.1} |",
            p.batch_size,
            p.layer0_ms,
            p.projected_40_layer_ms,
            p.projected_tps_per_stream,
            p.projected_aggregate_tps
        );
    }
    let _ = writeln!(md);
}

/// Renders the Responses API concurrency table, when that sweep produced rows.
fn render_responses_section(report: &CycleReport, md: &mut String) {
    if report.responses_api.is_empty() {
        return;
    }
    let heading = if report.is_real_model {
        "## OpenAI Responses API (`/v1/responses`) Agentic Coding Workload\n"
    } else {
        "## OpenAI Responses API (`/v1/responses`) Harness Sweep (Non-Real-Model)\n"
    };
    md.push_str(heading);
    let _ = writeln!(md, "| Concurrency | OK | Output Toks | Cached Toks | Mean TTFT (ms) | P95 TTFT (ms) | Mean ITL (ms) | Mean Decode TPS | Agg Decode TPS | Per-Stream E2E TPS | Agg E2E TPS | Tools | Reasoning |");
    let _ = writeln!(md, "|------------:|---:|------------:|------------:|---------------:|--------------:|--------------:|----------------:|---------------:|-------------------:|------------:|------:|----------:|");
    for c in &report.responses_api {
        let _ = writeln!(
            md,
            "| C={} | {}/{} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            c.concurrency,
            c.requests_ok,
            c.requests_attempted,
            fmt_opt_usize(c.total_output_tokens),
            fmt_opt_usize(c.total_cached_prompt_tokens),
            fmt_opt_f64(c.mean_ttft_ms, 1),
            fmt_opt_f64(c.p95_ttft_ms, 1),
            fmt_opt_f64(c.mean_itl_ms, 2),
            fmt_opt_f64(c.mean_decode_tps, 1),
            fmt_opt_f64(c.aggregate_decode_tps, 1),
            fmt_opt_f64(c.per_stream_e2e_tps, 1),
            fmt_opt_f64(c.aggregate_e2e_tps, 1),
            c.tool_calls_parsed,
            c.reasoning_items_parsed,
        );
    }
    let _ = writeln!(md);
}

/// Replaces `path` with `contents` via a same-direstory tempfile and one rename.
fn atomic_write(path: &Path, contents: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("receipt");
    let tmp = parent.join(format!(".{file_name}.tmp.{}", std::process::id()));
    fs::write(&tmp, contents)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

/// Writes both reciept files and returns their paths plus the rendered markdown.
pub(crate) fn write_receipt(
    results_dir: &Path,
    report: &CycleReport,
) -> Result<(PathBuf, PathBuf, String)> {
    let md = render_markdown(report);
    fs::create_dir_all(results_dir)?;
    let json_path = results_dir.join(format!("cycle-{}.json", report.timestamp));
    let md_path = results_dir.join("latest.md");
    let json_str = serde_json::to_string_pretty(report)?;
    atomic_write(&json_path, json_str.as_bytes())?;
    atomic_write(&md_path, md.as_bytes())?;
    Ok((json_path, md_path, md))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_measurements_reneder_as_not_measured_never_as_zero() {
        assert_eq!(fmt_opt_f64(Some(12.345), 2), "12.35");
        assert_eq!(fmt_opt_f64(None, 2), "not measured");
        assert_eq!(fmt_opt_usize(Some(4_096)), "4096");
        assert_eq!(fmt_opt_usize(None), "not measured");
    }

    #[test]
    fn markdown_sections_are_omitted_when_the_stage_measured_nothing() {
        let report = minimal_report();
        let md = render_markdown(&report);
        assert!(md.contains("deepseek-scratch Test & Benchmark Cycle Results"));
        assert!(md.contains("KV Capacity"));
        assert!(!md.contains("SM103 Kernel Microbenchmarks"));
        assert!(!md.contains("Layer-0 GPU Probe"));
        assert!(!md.contains("Responses API"));
    }

    /// Smallest reciept exercising all five renderers without inventing a measured value.
    fn minimal_report() -> CycleReport {
        let stage = StageStatus {
            status: "not_run".into(),
            detail: None,
        };
        CycleReport {
            schema_version: 2,
            timestamp: "20260101-000000".into(),
            timestamp_unix: 0,
            mode: "Probe".into(),
            engine_mode: "gb300_probe".into(),
            is_real_model: false,
            deadline_seconds: 300,
            elapsed_seconds: 1.0,
            benchmark_elapsed_seconds: 1.0,
            timed_out: false,
            exit_code: 0,
            failure: None,
            gb300_free_gib: None,
            gb300_total_gib: None,
            context_length: "NOT VALIDATED".into(),
            kv_capacity: "NOT MEASURED".into(),
            kv_precision: "NOT VALIDATED".into(),
            revision: RevisionInfo {
                git_sha: None,
                git_short_sha: None,
                git_dirty: None,
                model_symlink: "./models/x".into(),
                model_snapshot: None,
            },
            stages: CycleStages {
                build: stage.clone(),
                unit_tests: stage.clone(),
                cuda_kernels: stage.clone(),
                benchmark: stage,
            },
            workload: WorkloadInfo {
                name: "responses_api_agentic_coding_shared_prefix".into(),
                requested_concurrencies: vec![1],
                tested_concurrencies: vec![],
                max_output_tokens: 64,
                temperature: 0.0,
                top_p: None,
                reasoning_effort: "medium".into(),
                shared_prefix_enabled: true,
                cache_state: "cold_start_shared_prefix_within_process".into(),
                stream: true,
                target_url: None,
            },
            hardware: HardwareState {
                compute_gpu_uuid: "UVID",
                gb300_free_gib: None,
                gb300_used_gib: None,
                gb300_total_gib: None,
                gpu_state_source: "not measured".into(),
                nvidia_smi_raw: None,
            },
            service_state: ServiceState {
                vllm_current_active: None,
                live_services_modified: false,
                note: "Read-only observation.".into(),
            },
            validation: ValidationStatus {
                native_precision: "NOT VALIDATED",
                native_precision_detail: "not checked".into(),
                full_context: "NOT VALIDATED",
                native_context_length: None,
                tested_context_lengths: vec![],
                quality: "NOT VALIDATED",
                quality_detail: "not checked".into(),
                kv_capacity: KvCapacityStatus {
                    status: "NOT MEASURED",
                    reserved_kv_bytes: None,
                    usable_kv_tokens: None,
                    prefix_cache_allowance: None,
                    runtime_safety_headroom_bytes: None,
                    note: "not measured".into(),
                },
                kernel_profiling: KernelProfilingStatus {
                    status: "NOT MEASURED",
                    fusion_coverage: None,
                    registers: None,
                    spills_local_mem: None,
                    shared_mem_bytes: None,
                    dominant_stalls: None,
                    note: "not measured".into(),
                },
            },
            verification: None,
            coherence: None,
            longform_ruby_gol: None,
            single_stream: None,
            kernels: vec![],
            layer0_probe: vec![],
            responses_api: vec![],
        }
    }
}
