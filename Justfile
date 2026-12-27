# Build the full workspace in release mode.
build:
    cargo build --release --locked --workspace

# Build and install the release ds CLI into Cargo's bin directory.
install:
    cargo install --profile release --locked --path crates/ds-cli --bin ds --force

# Exhaustively model-check all TLA+ state machines + broken-mutation checks via everystate (~0.7s).
verify-specs:
    ./scripts/verify_specs.sh

# Run GB300 SM103 compute-sanitizer (memcheck, synccheck, racecheck, initcheck) over ds-cuda tests (<=300s).
verify-cuda:
    ./scripts/run_test_cycle.sh --command scripts/verify_cuda_sanitizer.sh

# CPU-only SM103a static compiler/SASS audit across all 7 CUDA TUs with zero-new-spill gate.
audit-sass max_spills="6":
    #!/usr/bin/env bash
    set -euo pipefail
    OUT="results/sm103-audit-$(date -u +%Y%m%d-%H%M%S)"
    bun scripts/sm103_static_audit.ts --out-dir "$OUT" --no-lineinfo --max-spilling-kernels {{max_spills}}

# Verify cross-mode serving equivalence (cold/warm cache, SSE/JSON, C=1 vs C=4 isolation, multi-turn) <=300s.
verify-equiv url="http://127.0.0.1:8002":
    ./scripts/run_test_cycle.sh --command uv run --quiet python scripts/verify_serving_equivalence.py --url {{url}}

# Verify real-weight long-context multi-depth (10%/50%/90%) retrieval + prefix reuse (default >=505k tokens) <=300s.
verify-long-context target="505000" url="http://127.0.0.1:8002":
    ./scripts/run_test_cycle.sh --command uv run --quiet python scripts/verify_long_context.py --url {{url}} --target-tokens {{target}}

# Exercise full image histories, same-size swaps and Responses tool images against local ds.
eval-vision:
    ./scripts/run_test_cycle.sh --command uv run --script evals/vision_torture.py

# Run Rust trace-conformance tests (`everystate conform`).
test-conform:
    cargo test --release -p ds-frontend everystate_conform_ -- --nocapture
    cargo test --release -p ds-engine everystate_conform_ -- --nocapture
    cargo test --release -p ds-server everystate_conform_ -- --nocapture
    cargo test --release -p d1-decision everystate_conform_ -- --nocapture
    cargo test --release -p ds-cli --bin ds printer_fsm_tests -- --nocapture

# Strict BeautifulRust clippy (-D warnings) across the entire workspace (0 warnings).
clippy:
    cargo clippy --workspace --all-targets -- -D warnings

# Alias of `clippy`: the whole-workspace strict lints of every crate and every target.
clippy-all:
    cargo clippy --workspace --all-targets -- -D warnings

# Full gate: TLA+ specs and mutations, strict clippy, workspace CPU and conformance tests.
test: verify-specs clippy
    cargo test --release -p ds-arena -p ds-config -p ds-engram -p ds-weights -p ds-frontend -p ds-engine -p ds-server -p ds-bench -p qwen3-embed -- --skip gb300_
    cargo test --release -p d1-decision -- --skip rtx2000_
    cargo test --release -p ds-cli --bin ds -- --skip gb300_

# Measure cold-LLC per-role GB300 decode-floor scorecard across all 8 DeepSeek-V4.1 roles (<=300s).
bench-decode-floors batches="1,6,16" iters="25":
    cargo build --release --locked -p ds-bench
    ./scripts/run_test_cycle.sh --command target/release/ds-bench decode-floors --batches {{batches}} --iters {{iters}} --results-dir results

# Measure max C=1 & C=4 TPS on a 3-turn shared-prefix coding task against live ds serve (<=300s).
bench url="http://127.0.0.1:8002":
    ./scripts/run_test_cycle.sh --command uv run --quiet python scripts/bench_coding.py --url {{url}}

# Run the Pi SDK + just-bash in-memory coding-agent benchmark (zero files left behind, <=300s).
bench-pi url="http://127.0.0.1:8002":
    cd benchmarks/pi-coding-bench && ([ -x dist/pi-coding-bench ] || bun run build)
    ./scripts/run_test_cycle.sh --command benchmarks/pi-coding-bench/dist/pi-coding-bench --url {{url}} --thinking medium --greedy --emit-metrics

# Benchmark live ds-d1 decision endpoint on RTX PRO 2000 Blackwell (C=1 & C=4, <=300s).
bench-d1 url="http://127.0.0.1:8003/v1/decisions":
    ./scripts/run_test_cycle.sh --command uv run --quiet python scripts/bench_d1.py --url {{url}}

# Run ~10 minutes of stratified MMLU-Pro (100 cases across 2x <=300s bounded cycles at C=4).
bench-mmlu url="http://127.0.0.1:8002/v1":
    #!/usr/bin/env bash
    set -euo pipefail
    LOG_DIR="evals/logs/mmlu-pro-10m-$(date -u +%Y%m%d-%H%M%S)"
    mkdir -p "$LOG_DIR"
    for slice in 0:50 50:100; do
      ./scripts/run_test_cycle.sh --command uv run --project evals python evals/run.py \
        --tasks ds_mmlu_pro_200 --mmlu-samples 200 --slice "$slice" \
        --base-url "{{url}}" --max-connections 4 --temperature 1.0 \
        --reasoning-effort low --timeout 120 --log-dir "$LOG_DIR"
    done
    echo "MMLU-Pro (10m / 100 cases) logs: $LOG_DIR"

# Run full 200/200 stratified MMLU-Pro across 4x <=300s bounded cycles at C=4.
bench-mmlu-full url="http://127.0.0.1:8002/v1":
    #!/usr/bin/env bash
    set -euo pipefail
    LOG_DIR="evals/logs/mmlu-pro-full-$(date -u +%Y%m%d-%H%M%S)"
    mkdir -p "$LOG_DIR"
    for slice in 0:50 50:100 100:150 150:200; do
      ./scripts/run_test_cycle.sh --command uv run --project evals python evals/run.py \
        --tasks ds_mmlu_pro_200 --mmlu-samples 200 --slice "$slice" \
        --base-url "{{url}}" --max-connections 4 --temperature 1.0 \
        --reasoning-effort low --timeout 120 --log-dir "$LOG_DIR"
    done
    echo "MMLU-Pro (full 200/200) logs: $LOG_DIR"

# Run ~10 minutes of Terminal-Bench (12 trials = 3x C=4 batches, each strictly <=300s).
bench-terminal url="http://127.0.0.1:8002/v1":
    #!/usr/bin/env bash
    set -euo pipefail
    IMG_ARGS=()
    MANIFEST="$(ls -1t evals/logs/terminal-arm64-*/images.json 2>/dev/null | head -n 1 || true)"
    if [[ -n "$MANIFEST" ]]; then
      IMG_ARGS=(--terminal-images "$MANIFEST" --ready-images-only)
    fi
    uv run --project evals python evals/terminal_campaign.py \
      --trials 12 --concurrency 4 --base-url "{{url}}" \
      --continue-task-errors "${IMG_ARGS[@]}"

# Run the full Terminal-Bench suite (all unique tasks at C=4, each batch strictly <=300s).
bench-terminal-full url="http://127.0.0.1:8002/v1":
    #!/usr/bin/env bash
    set -euo pipefail
    IMG_ARGS=()
    TRIALS=89
    MANIFEST="$(ls -1t evals/logs/terminal-arm64-*/images.json 2>/dev/null | head -n 1 || true)"
    if [[ -n "$MANIFEST" ]]; then
      IMG_ARGS=(--terminal-images "$MANIFEST" --ready-images-only)
      TRIALS="$(uv run --quiet python -c 'import json,sys; d=json.load(open(sys.argv[1]))["tasks"]; print(sum(1 for v in d.values() if v.get("status")=="ready"))' "$MANIFEST")"
    fi
    uv run --project evals python evals/terminal_campaign.py \
      --trials "$TRIALS" --concurrency 4 --base-url "{{url}}" \
      --continue-task-errors "${IMG_ARGS[@]}"
