#!/usr/bin/env bash
set -euo pipefail

# SM103 GB300 CUDA sanitizer gate (memcheck, synccheck, racecheck, initcheck)
# over the small (<2 GiB HBM) ds-cuda kernel test suite.
# Run through ./scripts/run_test_cycle.sh so execution stays strictly <=300s.

# Fixed GB300 hardware safety invariants (never configurable).
export CUDA_VISIBLE_DEVICES="GPU-266a22fe-380a-3200-afa4-40faf996ff4a"
export CUDA_DEVICE_MODALITY="ATS"
export CUDA_HOME="/usr/local/cuda"

GB300_UUID="GPU-266a22fe-380a-3200-afa4-40faf996ff4a"
SANITIZER="/usr/local/cuda/bin/compute-sanitizer"
MIN_FREE_MIB=1536

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if [[ ! -x "$SANITIZER" ]]; then
  echo "ERROR: compute-sanitizer not found at ${SANITIZER}" >&2
  exit 2
fi

TOOLS_CSV="memcheck,synccheck,racecheck,initcheck"
TEST_ARGS=()
while (( $# > 0 )); do
  case "$1" in
    --tools)
      TOOLS_CSV="${2:-}"
      shift 2
      ;;
    --)
      shift
      TEST_ARGS=("$@")
      break
      ;;
    *)
      TEST_ARGS+=("$1")
      shift
      ;;
  esac
done

IFS=',' read -r -a TOOLS <<< "$TOOLS_CSV"
for t in "${TOOLS[@]}"; do
  case "$t" in
    memcheck|synccheck|racecheck|initcheck) ;;
    *)
      echo "ERROR: unsupported compute-sanitizer tool '${t}' (expected memcheck,synccheck,racecheck,initcheck)" >&2
      exit 2
      ;;
  esac
done

# Passive HBM check before any CUDA context init (never disturb live inference server).
FREE_MIB="$(nvidia-smi --id="$GB300_UUID" --query-gpu=memory.free --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
if ! [[ "$FREE_MIB" =~ ^[0-9]+$ ]]; then
  echo "ERROR: unable to read GB300 free HBM via nvidia-smi (got: '${FREE_MIB}')" >&2
  exit 2
fi
echo "=== GB300 compute-sanitizer gate (free_hbm=${FREE_MIB} MiB, min_required=${MIN_FREE_MIB} MiB) ==="
if (( FREE_MIB < MIN_FREE_MIB )); then
  echo "ERROR: GB300 free HBM (${FREE_MIB} MiB) is below safe sanitizer headroom (${MIN_FREE_MIB} MiB)." >&2
  exit 2
fi

echo "[build] Compiling ds-cuda release test binary..."
TEST_BIN="$(cargo test --release -p ds-cuda --lib --no-run --message-format=json \
  | jq -r 'select(.reason == "compiler-artifact" and .target.name == "ds_cuda" and .profile.test == true) | .executable' \
  | tail -n 1)"

if [[ -z "$TEST_BIN" || ! -x "$TEST_BIN" ]]; then
  echo "ERROR: failed to locate compiled ds-cuda test binary" >&2
  exit 1
fi
echo "[build] Test binary: ${TEST_BIN}"

FAILURES=0
for tool in "${TOOLS[@]}"; do
  t0="$(date +%s)"
  echo ""
  echo "=== [${tool}] compute-sanitizer --tool ${tool} ==="
  EXTRA_FLAGS=(--error-exitcode=1 --force-synchronization-limit=32)
  if [[ "$tool" == "memcheck" ]]; then
    EXTRA_FLAGS+=(--check-bulk-copy=yes)
  elif [[ "$tool" == "synccheck" ]]; then
    # compute-sanitizer 2026.1 raises an internal instrumentation error on cuBLASLt's
    # closed-source nvjet_sm103_* kernels under synccheck; check 100% of our custom kernels.
    EXTRA_FLAGS+=(--kernel-name-exclude kernel_substring=nvjet_)
  elif [[ "$tool" == "racecheck" ]]; then
    EXTRA_FLAGS+=(--racecheck-report=hazard)
  fi

  set +e
  "$SANITIZER" --tool "$tool" "${EXTRA_FLAGS[@]}" \
    "$TEST_BIN" --test-threads=1 --nocapture "${TEST_ARGS[@]}"
  rc=$?
  set -e

  elapsed=$(( $(date +%s) - t0 ))
  if (( rc == 0 )); then
    echo "PASS [${tool}] (${elapsed}s)"
  else
    echo "FAIL [${tool}] (exit=${rc}, ${elapsed}s)" >&2
    FAILURES=$((FAILURES + 1))
  fi
done

echo ""
if (( FAILURES > 0 )); then
  echo "=== compute-sanitizer gate FAILED (${FAILURES}/${#TOOLS[@]} tools reported errors) ===" >&2
  exit 1
fi
echo "=== compute-sanitizer gate PASSED (${#TOOLS[@]}/${#TOOLS[@]} tools clean) ==="
