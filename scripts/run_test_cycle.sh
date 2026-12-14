#!/usr/bin/env bash
set -euo pipefail

# Hard 5-minute (300s) wall-clock cap per test & benchmark cycle.
# Strict 1..3-digit base-10 regex prevents leading-zero octal and 64-bit overflow bypasses.
RAW_CAP="${MAX_CYCLE_SECONDS:-300}"
if ! [[ "$RAW_CAP" =~ ^[1-9][0-9]{0,2}$ ]] || (( RAW_CAP > 300 )); then
  echo "ERROR: MAX_CYCLE_SECONDS must be a decimal integer in 1..=300 (got: ${RAW_CAP})" >&2
  exit 2
fi
export MAX_CYCLE_SECONDS="$RAW_CAP"

# Fixed GB300 hardware safety invariants (not user configuration).
export CUDA_VISIBLE_DEVICES="GPU-266a22fe-380a-3200-afa4-40faf996ff4a"
export CUDA_DEVICE_MODALITY="ATS"
export CUDA_HOME="/usr/local/cuda"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"
mkdir -p results

START_TS="$(date +%s)"
CYCLE_STAMP="$(date +%Y%m%d-%H%M%S)"
CYCLE_JSON="results/cycle-${CYCLE_STAMP}.json"
LATEST_MD="results/latest.md"
GB300_UUID="GPU-266a22fe-380a-3200-afa4-40faf996ff4a"

# Budget kill-after + bounded fallback receipt publication inside MAX_CYCLE_SECONDS.
if (( MAX_CYCLE_SECONDS >= 20 )); then
  KILL_AFTER=5
  INNER_CAP=$(( MAX_CYCLE_SECONDS - 15 ))
elif (( MAX_CYCLE_SECONDS >= 5 )); then
  KILL_AFTER=1
  INNER_CAP=$(( MAX_CYCLE_SECONDS - 2 ))
else
  KILL_AFTER=1
  INNER_CAP=$MAX_CYCLE_SECONDS
fi

remaining_secs() {
  local now elapsed rem
  now="$(date +%s)"
  elapsed=$(( now - START_TS ))
  rem=$(( INNER_CAP - elapsed ))
  if (( rem < 0 )); then
    rem=0
  fi
  echo "$rem"
}

is_timeout_rc() {
  local rc="$1"
  local rem
  rem="$(remaining_secs)"
  if (( rc == 124 )); then
    return 0
  fi
  # Forced SIGKILL (137) or SIGTERM (143) when budget is exhausted counts as timeout.
  if (( (rc == 137 || rc == 143) && rem <= 0 )); then
    return 0
  fi
  return 1
}

emit_fallback_receipt() {
  local mode_label="$1"
  local engine_mode="$2"
  local exit_code="$3"
  local timed_out="$4"
  local failure_msg="$5"
  local build_st="$6"
  local unit_st="$7"
  local cuda_st="$8"
  local cuda_detail="$9"
  local bench_st="${10}"
  local workload_name="${11}"

  local now_ts elapsed_s git_sha git_short git_dirty_bool model_snap
  git_sha="$(timeout --kill-after=1 2 git rev-parse HEAD 2>/dev/null || true)"
  git_short="$(timeout --kill-after=1 2 git rev-parse --short HEAD 2>/dev/null || true)"
  git_dirty_bool="null"
  model_snap=""
  if [[ -L "models/deepseek-4.1-flash-1214" ]]; then
    model_snap="$(basename "$(readlink models/deepseek-4.1-flash-1214)")"
  fi

  local smi_raw="" free_gib="null" used_gib="null" total_gib="null" gpu_src="not measured (skipped near deadline)"
  local vllm_active=""
  local probe_rem=$(( MAX_CYCLE_SECONDS - ( $(date +%s) - START_TS ) ))
  if (( probe_rem >= 3 )); then
    if [[ -n "$(timeout --kill-after=1 2 git status --porcelain 2>/dev/null || true)" ]]; then
      git_dirty_bool=true
    else
      git_dirty_bool=false
    fi
    gpu_src="not measured (nvidia-smi unavailable)"
    if smi_raw="$(timeout --kill-after=1 2 nvidia-smi --id="$GB300_UUID" --query-gpu=memory.free,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1)"; then
      if [[ "$smi_raw" =~ ^[[:space:]]*([0-9]+(\.[0-9]+)?)[[:space:]]*,[[:space:]]*([0-9]+(\.[0-9]+)?)[[:space:]]*,[[:space:]]*([0-9]+(\.[0-9]+)?) ]]; then
        free_gib="$(awk -v m="${BASH_REMATCH[1]}" 'BEGIN { printf "%.6f", m / 1024.0 }')"
        used_gib="$(awk -v m="${BASH_REMATCH[3]}" 'BEGIN { printf "%.6f", m / 1024.0 }')"
        total_gib="$(awk -v m="${BASH_REMATCH[5]}" 'BEGIN { printf "%.6f", m / 1024.0 }')"
        gpu_src="nvidia-smi (passive, no CUDA init)"
      else
        gpu_src="nvidia-smi (unparseable output)"
      fi
    fi
    vllm_active="$(timeout --kill-after=1 2 systemctl is-active vllm-current.service 2>/dev/null || true)"
  fi

  # Capture elapsed immediately before receipt publication so probe time is included.
  now_ts="$(date +%s)"
  elapsed_s=$(( now_ts - START_TS ))

  local tmp_json="results/.cycle-${CYCLE_STAMP}.json.tmp.$$"
  local tmp_md="results/.latest.md.tmp.$$"

  jq -n \
    --arg timestamp "$CYCLE_STAMP" \
    --argjson timestamp_unix "$now_ts" \
    --arg mode "$mode_label" \
    --arg engine_mode "$engine_mode" \
    --argjson deadline_seconds "$MAX_CYCLE_SECONDS" \
    --argjson elapsed_seconds "$elapsed_s" \
    --argjson timed_out "$timed_out" \
    --argjson exit_code "$exit_code" \
    --arg failure "$failure_msg" \
    --argjson gb300_free_gib "$free_gib" \
    --argjson gb300_used_gib "$used_gib" \
    --argjson gb300_total_gib "$total_gib" \
    --arg gpu_src "$gpu_src" \
    --arg smi_raw "$smi_raw" \
    --arg gpu_uuid "$GB300_UUID" \
    --arg vllm_active "$vllm_active" \
    --arg git_sha "$git_sha" \
    --arg git_short "$git_short" \
    --argjson git_dirty "$git_dirty_bool" \
    --arg model_snap "$model_snap" \
    --arg build_st "$build_st" \
    --arg unit_st "$unit_st" \
    --arg cuda_st "$cuda_st" \
    --arg cuda_detail "$cuda_detail" \
    --arg bench_st "$bench_st" \
    --arg workload_name "$workload_name" \
    '{
      schema_version: 2,
      timestamp: $timestamp,
      timestamp_unix: $timestamp_unix,
      mode: $mode,
      engine_mode: $engine_mode,
      is_real_model: false,
      deadline_seconds: $deadline_seconds,
      elapsed_seconds: $elapsed_seconds,
      benchmark_elapsed_seconds: null,
      timed_out: $timed_out,
      exit_code: $exit_code,
      failure: (if ($failure | length) > 0 then $failure else null end),
      gb300_free_gib: $gb300_free_gib,
      gb300_total_gib: $gb300_total_gib,
      context_length: "NOT VALIDATED",
      kv_capacity: "NOT MEASURED",
      kv_precision: "NOT VALIDATED",
      revision: {
        git_sha: (if ($git_sha | length) > 0 then $git_sha else null end),
        git_short_sha: (if ($git_short | length) > 0 then $git_short else null end),
        git_dirty: $git_dirty,
        model_symlink: "models/deepseek-4.1-flash-1214",
        model_snapshot: (if ($model_snap | length) > 0 then $model_snap else null end)
      },
      stages: {
        build: { status: $build_st, detail: null },
        unit_tests: { status: $unit_st, detail: null },
        cuda_kernels: { status: $cuda_st, detail: (if ($cuda_detail | length) > 0 then $cuda_detail else null end) },
        benchmark: { status: $bench_st, detail: (if ($failure | length) > 0 then $failure else null end) }
      },
      workload: {
        name: $workload_name,
        requested_concurrencies: [],
        tested_concurrencies: [],
        max_output_tokens: null,
        temperature: null,
        top_p: null,
        reasoning_effort: null,
        shared_prefix_enabled: null,
        cache_state: "not_measured",
        stream: null,
        target_url: null
      },
      hardware: {
        compute_gpu_uuid: $gpu_uuid,
        gb300_free_gib: $gb300_free_gib,
        gb300_used_gib: $gb300_used_gib,
        gb300_total_gib: $gb300_total_gib,
        gpu_state_source: $gpu_src,
        nvidia_smi_raw: (if ($smi_raw | length) > 0 then $smi_raw else null end)
      },
      service_state: {
        vllm_current_active: (if ($vllm_active | length) > 0 then $vllm_active else null end),
        live_services_modified: false,
        note: "Read-only observation; no live services stopped, restarted, or queried."
      },
      validation: {
        native_precision: "NOT VALIDATED",
        native_precision_detail: "No real model execution completed in this cycle.",
        full_context: "NOT VALIDATED",
        native_context_length: null,
        tested_context_lengths: [],
        quality: "NOT VALIDATED",
        quality_detail: "No real model output quality validation completed in this cycle.",
        kv_capacity: {
          status: "NOT MEASURED",
          reserved_kv_bytes: null,
          usable_kv_tokens: null,
          prefix_cache_allowance: null,
          runtime_safety_headroom_bytes: null,
          note: "KV budget and token capacity not measured in this cycle."
        },
        kernel_profiling: {
          status: "NOT MEASURED",
          fusion_coverage: null,
          registers: null,
          spills_local_mem: null,
          shared_mem_bytes: null,
          dominant_stalls: null,
          note: "SM103 compiler register/spill reports and hardware stall counters not collected."
        }
      },
      verification: {
        note: "Runner receipt emitted without completed real-model inference benchmark."
      },
      coherence: null,
      single_stream: null,
      kernels: [],
      layer0_probe: [],
      responses_api: []
    }' > "$tmp_json"
  mv -f "$tmp_json" "$CYCLE_JSON"

  local hbm_line="not measured (${gpu_src})"
  if [[ "$free_gib" != "null" && "$total_gib" != "null" ]]; then
    hbm_line="\`${free_gib} GiB\` free / \`${total_gib} GiB\` total (${gpu_src})"
  fi

  {
    printf '# deepseek-scratch Test & Benchmark Cycle Results\n\n'
    printf -- '- **Mode**: `%s` (`engine_mode=%s`, `is_real_model=false`) | **Elapsed**: `%ss` / `%ss` cap (timed_out=`%s`, exit=`%s`)\n' \
      "$mode_label" "$engine_mode" "$elapsed_s" "$MAX_CYCLE_SECONDS" "$timed_out" "$exit_code"
    printf -- '- **GB300 HBM3e**: %s\n' "$hbm_line"
    printf -- '- **Revision**: `%s` (dirty=`%s`, model_snapshot=`%s`)\n' \
      "${git_short:-unknown}" "$git_dirty_bool" "${model_snap:-not resolved}"
    printf -- '- **Stages**: build=`%s`, unit_tests=`%s`, cuda_kernels=`%s`, benchmark=`%s`\n' \
      "$build_st" "$unit_st" "$cuda_st" "$bench_st"
    printf -- '- **Live Services**: `vllm-current.service=%s` (modified=`false`)\n' "${vllm_active:-unknown}"
    if [[ -n "$failure_msg" ]]; then
      printf -- '- **Failure**: `%s`\n' "$failure_msg"
    fi
    printf -- '- **Receipt**: `%s`\n\n' "$CYCLE_JSON"
    printf '## Validation, Precision, Context & KV Capacity\n\n'
    printf -- '- **Native Precision**: `NOT VALIDATED`\n'
    printf -- '- **Full Context**: `NOT VALIDATED`\n'
    printf -- '- **Output Quality**: `NOT VALIDATED`\n'
    printf -- '- **KV Capacity**: `NOT MEASURED`\n'
    printf -- '- **Single-Stream & Concurrent Throughput**: `not measured`\n'
    printf -- '- **SM103 Kernel Benchmarks & Profiling**: `not measured`\n'
  } > "$tmp_md"
  mv -f "$tmp_md" "$LATEST_MD"

  echo "Wrote fallback receipt ${CYCLE_JSON} and ${LATEST_MD}" >&2
}

# Run external API/agent benchmarks or verification commands through the same hard wall-clock guard.
# If the command writes its own fresh cycle JSON and updates latest.md, preserve them; otherwise
# emit a structured receipt (recording executable name only, never raw arguments/headers).
if [[ "${1:-}" == "--command" ]]; then
  shift
  if (( $# == 0 )); then
    emit_fallback_receipt "Command" "not_run" 2 false "Missing command after --command" \
      "not_run" "not_run" "not_run" "" "fail" "external_command"
    exit 2
  fi

  CMD_BIN="$(basename -- "$1")"
  MARKER="$(mktemp)"
  set +e
  timeout --signal=TERM --kill-after="${KILL_AFTER}" "${INNER_CAP}" "$@"
  rc=$?
  set -e

  has_fresh_json=false
  if [[ -n "$(find results -maxdepth 1 -name 'cycle-*.json' -newer "$MARKER" 2>/dev/null | head -n 1)" ]]; then
    has_fresh_json=true
  fi
  has_fresh_md=false
  if [[ -s "$LATEST_MD" && "$LATEST_MD" -nt "$MARKER" ]]; then
    has_fresh_md=true
  fi
  rm -f "$MARKER"

  if [[ "$has_fresh_json" != "true" || "$has_fresh_md" != "true" ]]; then
    timed_out=false
    fail_msg=""
    bench_st="pass"
    if is_timeout_rc "$rc"; then
      timed_out=true
      bench_st="timeout"
      fail_msg="External --command (${CMD_BIN}) timed out after ${INNER_CAP}s (cap=${MAX_CYCLE_SECONDS}s, exit=${rc})"
    elif (( rc != 0 )); then
      bench_st="fail"
      fail_msg="External --command (${CMD_BIN}) failed with exit ${rc}"
    fi
    emit_fallback_receipt "Command" "external" "$rc" "$timed_out" "$fail_msg" \
      "not_run" "not_run" "not_run" "not run in --command wrapper" "$bench_st" "command:${CMD_BIN}"
  fi
  exit "$rc"
fi

MODE="${1:-probe}"
EXTRA_BENCH_ARGS=("${@:2}")

case "$MODE" in
  probe) MODE_TITLE="Probe"; ENGINE_MODE="gb300_probe" ;;
  mock)  MODE_TITLE="Mock";  ENGINE_MODE="mock" ;;
  gb300) MODE_TITLE="Gb300"; ENGINE_MODE="gb300_full" ;;
  *)
    emit_fallback_receipt "Unknown" "not_run" 2 false "Unsupported mode '${MODE}' (expected probe, mock, gb300, or --command)" \
      "not_run" "not_run" "not_run" "" "fail" "invalid_mode"
    exit 2
    ;;
esac

echo "=== deepseek-scratch test cycle (cap=${MAX_CYCLE_SECONDS}s, inner_cap=${INNER_CAP}s, mode=${MODE}, stamp=${CYCLE_STAMP}) ==="

BUILD_ST="not_run"
UNIT_ST="not_run"
CUDA_ST="not_run"
CUDA_DETAIL=""
BENCH_ST="not_run"
TIMED_OUT=false
FAILURE_MSG=""
EXIT_CODE=0

run_bounded_step() {
  local rem
  rem="$(remaining_secs)"
  if (( rem <= 0 )); then
    return 124
  fi
  set +e
  timeout --signal=TERM --kill-after="${KILL_AFTER}" "${rem}" "$@"
  local rc=$?
  set -e
  return "$rc"
}

# [1/3] Build release workspace (CPU compilation only; no CUDA runtime init)
echo "[1/3] Building release workspace (Rust 1.100.0 + neoverse-v2 + CUDA 13.2 sm_103a)..."
if run_bounded_step cargo build --release --workspace; then
  BUILD_ST="pass"
else
  rc=$?
  EXIT_CODE=$rc
  if is_timeout_rc "$rc"; then
    BUILD_ST="timeout"
    TIMED_OUT=true
    FAILURE_MSG="cargo build --release --workspace timed out within ${MAX_CYCLE_SECONDS}s cap (exit ${rc})"
  else
    BUILD_ST="fail"
    FAILURE_MSG="cargo build --release --workspace failed (exit ${rc})"
  fi
  emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$EXIT_CODE" "$TIMED_OUT" "$FAILURE_MSG" \
    "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
  exit "$EXIT_CODE"
fi

# [1b/3] Formal TLA+ state-machine verification via everystate (fast <1s CPU gate)
if command -v everystate >/dev/null 2>&1 && [[ -x "${ROOT_DIR}/scripts/verify_specs.sh" ]]; then
  echo "[1b/3] Verifying TLA+ state-machine specs (specs/*.tla via everystate)..."
  if ! run_bounded_step "${ROOT_DIR}/scripts/verify_specs.sh"; then
    rc=$?
    EXIT_CODE=$rc
    UNIT_ST="fail"
    FAILURE_MSG="everystate formal spec verification failed (exit ${rc})"
    emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$EXIT_CODE" "$TIMED_OUT" "$FAILURE_MSG" \
      "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
    exit "$EXIT_CODE"
  fi
fi

# [2/3] Workspace unit tests (CPU/mock always; ds-cuda GPU tests skipped in mock mode)
echo "[2/3] Running CPU/mock workspace unit tests..."
if run_bounded_step cargo test --release --workspace --exclude ds-cuda -- --nocapture; then
  UNIT_ST="pass"
else
  rc=$?
  EXIT_CODE=$rc
  if is_timeout_rc "$rc"; then
    UNIT_ST="timeout"
    TIMED_OUT=true
    FAILURE_MSG="CPU/mock unit tests timed out within ${MAX_CYCLE_SECONDS}s cap (exit ${rc})"
  else
    UNIT_ST="fail"
    FAILURE_MSG="CPU/mock unit tests failed (exit ${rc})"
  fi
  emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$EXIT_CODE" "$TIMED_OUT" "$FAILURE_MSG" \
    "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
  exit "$EXIT_CODE"
fi

if [[ "$MODE" == "mock" ]]; then
  CUDA_ST="not_run"
  CUDA_DETAIL="mock mode: GPU/CUDA tests intentionally skipped"
  echo "[2b/3] Skipping ds-cuda GPU tests in mock mode."
else
  echo "[2b/3] Running GB300 SM103 ds-cuda GPU tests..."
  if run_bounded_step cargo test --release -p ds-cuda -- --nocapture; then
    CUDA_ST="pass"
  else
    rc=$?
    EXIT_CODE=$rc
    if is_timeout_rc "$rc"; then
      CUDA_ST="timeout"
      TIMED_OUT=true
      FAILURE_MSG="ds-cuda GPU tests timed out within ${MAX_CYCLE_SECONDS}s cap (exit ${rc})"
    else
      CUDA_ST="fail"
      FAILURE_MSG="ds-cuda GPU tests failed (exit ${rc})"
    fi
    emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$EXIT_CODE" "$TIMED_OUT" "$FAILURE_MSG" \
      "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
    exit "$EXIT_CODE"
  fi
fi

# [3/3] Benchmark sweep
REMAINING="$(remaining_secs)"
if (( REMAINING < 10 )); then
  TIMED_OUT=true
  BENCH_ST="not_run"
  FAILURE_MSG="Remaining budget (${REMAINING}s) too small for ds-bench within ${MAX_CYCLE_SECONDS}s cap"
  emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" 124 true "$FAILURE_MSG" \
    "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
  exit 124
fi

echo "[3/3] Running ds-bench (remaining budget=${REMAINING}s, mode=${MODE})..."
BENCH_CMD=(
  ./target/release/ds-bench
  --mode "$MODE"
  --max-seconds "$REMAINING"
  --results-dir results
  --cycle-stamp "$CYCLE_STAMP"
  --cycle-start-unix "$START_TS"
  --cycle-cap-seconds "$MAX_CYCLE_SECONDS"
  --build-status "$BUILD_ST"
  --unit-tests-status "$UNIT_ST"
  --cuda-tests-status "$CUDA_ST"
)
if [[ -n "$CUDA_DETAIL" ]]; then
  BENCH_CMD+=(--cuda-tests-detail "$CUDA_DETAIL")
fi
if (( ${#EXTRA_BENCH_ARGS[@]} > 0 )); then
  BENCH_CMD+=("${EXTRA_BENCH_ARGS[@]}")
fi

BENCH_MARKER="$(mktemp)"
set +e
timeout --signal=TERM --kill-after="${KILL_AFTER}" "${REMAINING}" "${BENCH_CMD[@]}"
rc=$?
set -e

has_fresh_pair=false
if [[ -s "$CYCLE_JSON" && "$CYCLE_JSON" -nt "$BENCH_MARKER" && -s "$LATEST_MD" && "$LATEST_MD" -nt "$BENCH_MARKER" ]]; then
  has_fresh_pair=true
fi
rm -f "$BENCH_MARKER"

if [[ "$has_fresh_pair" != "true" ]]; then
  if is_timeout_rc "$rc"; then
    TIMED_OUT=true
    BENCH_ST="timeout"
    FAILURE_MSG="ds-bench timed out after ${REMAINING}s (cap=${MAX_CYCLE_SECONDS}s, exit=${rc})"
  elif (( rc != 0 )); then
    BENCH_ST="fail"
    FAILURE_MSG="ds-bench exited with code ${rc} without publishing both ${CYCLE_JSON} and ${LATEST_MD}"
  else
    BENCH_ST="fail"
    FAILURE_MSG="ds-bench exited 0 without publishing both ${CYCLE_JSON} and ${LATEST_MD}"
    rc=1
  fi
  emit_fallback_receipt "$MODE_TITLE" "$ENGINE_MODE" "$rc" "$TIMED_OUT" "$FAILURE_MSG" \
    "$BUILD_ST" "$UNIT_ST" "$CUDA_ST" "$CUDA_DETAIL" "$BENCH_ST" "responses_api_agentic_coding_shared_prefix"
fi

exit "$rc"
