#!/usr/bin/env bash
# Focused CPU/mock cycle for the fixed checkpoint-path contract; no GPU allocations.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ "${1:-}" != "--bounded" ]]; then
  exec ./scripts/run_test_cycle.sh --command bash "$0" --bounded
fi

mkdir -p results
stamp="$(date +%Y%m%d-%H%M%S)"
started=$SECONDS
build=not_run
tests=not_run
smoke=not_run
ignore=not_run
log="results/model-path-${stamp}.log"

finish() {
  local rc=$?
  trap - EXIT TERM
  local gpu
  gpu="$(nvidia-smi --query-gpu=uuid,memory.free,memory.used --format=csv,noheader 2>&1 || true)"
  jq -n --arg timestamp "$stamp" --argjson elapsed "$((SECONDS - started))" \
    --argjson exit_code "$rc" --arg build "$build" --arg tests "$tests" \
    --arg smoke "$smoke" --arg ignore "$ignore" --arg gpu "$gpu" --arg log "$log" \
    '{timestamp:$timestamp, scope:"fixed-model-path", mode:"cpu/mock", elapsed_seconds:$elapsed,
      exit_code:$exit_code, build:$build, unit_and_cli_tests:$tests, real_tokenizer_mock_smoke:$smoke,
      git_ignore:$ignore, cuda_kernel_tests:"not run: path-only change",
      single_stream_tps:"not measured: mock results are not inference performance",
      concurrent_tps:"not measured: path-only change",
      kernel_hbm_c2c:"not measured: no GPU allocations", gpu_state:$gpu,
      live_services:"not modified", log:$log}' \
    | tee "results/cycle-${stamp}.json"
  {
    printf '# Model path cycle — %s\n\n' "$stamp"
    printf -- '- Exit: %s; elapsed: %ss (300s hard outer cap)\n' "$rc" "$((SECONDS - started))"
    printf -- '- Build: %s; CPU/mock tests: %s; real-tokenizer mock smoke: %s; Git ignore: %s\n' "$build" "$tests" "$smoke" "$ignore"
    printf -- '- GPU kernel tests not run. TTFT/ITL/TPS, concurrency, HBM/C2C benchmarks not measured.\n'
    printf -- '- No GPU allocations or live-service changes.\n- Receipts: results/cycle-%s.json; %s\n\n' "$stamp" "$log"
    printf 'Live GPU memory (UUID, free MiB, used MiB):\n\n```text\n%s\n```\n' "$gpu"
  } > results/latest.md
  exit "$rc"
}
trap finish EXIT
trap 'exit 124' TERM

build=failed
cargo build --release --workspace 2>&1 | tee "$log"
build=passed
tests=failed
cargo test --release -p ds-config -p ds-cli -p ds-server 2>&1 | tee -a "$log"
tests=passed
smoke=failed
./target/release/ds query --local --engine mock "Hello" 2>&1 | tee -a "$log"
smoke=passed
ignore=failed
test -L models/deepseek-4.1-flash-1214
test -d models/deepseek-4.1-flash-1214
# Git cannot inspect a path beyond a directory symlink; check the ignored link itself.
if [[ -L models ]]; then
  git check-ignore models | tee -a "$log"
else
  git check-ignore models/deepseek-4.1-flash-1214 | tee -a "$log"
fi
git diff --check
ignore=passed
