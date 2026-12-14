#!/usr/bin/env bash
# Bounded GB300 SM103 Prefill Autoresearch Benchmark & Correctness Gate (<=285s, <300s cap).
#
# Measures real cold prefill throughput across 2k, 8k, and 32k prompts on DeepSeek-V4.1-Flash-1214
# with embedded deep-needle retrieval verification at 8k & 32k, shared-prefix partial reuse check,
# and C=1 greedy DSpark-5 decode TPS + executable Python fib(10) guardrail.
#
# Usage (from worktree/repo root):
#   ./scripts/bench_prefill.sh [--skip-build] [--port PORT]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

SKIP_BUILD=0
PORT=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-build) SKIP_BUILD=1; shift ;;
    --port) PORT="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

export CUDA_VISIBLE_DEVICES="GPU-266a22fe-380a-3200-afa4-40faf996ff4a"
export CUDA_DEVICE_MODALITY="ATS"

STAMP="$(date +%Y%m%d-%H%M%S)"
mkdir -p results
RECEIPT="results/prefill-${STAMP}.json"
SRV_LOG="/tmp/ds-bench-prefill-${STAMP}.log"
T_START=$(date +%s)

if [[ "$PORT" -eq 0 ]]; then
  PORT=$(uv --project evals run --no-sync python -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
fi

echo "=== bench_prefill (stamp=${STAMP}, port=${PORT}, cap=285s) ==="

# 1. Build & CPU unit tests
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "[1/4] Building release workspace..."
  cargo build --release --workspace
  echo "[2/4] Running CPU/mock workspace unit tests..."
  cargo test --release --workspace --exclude ds-cuda
else
  echo "[1-2/4] Skipping build/unit tests (--skip-build)"
fi

# 2. Passive GB300 HBM preflight check (never kill live services!)
FREE_MIB=$(nvidia-smi --query-gpu=uuid,memory.free --format=csv,noheader,nounits | awk -F', ' '/GPU-266a22fe-380a-3200-afa4-40faf996ff4a/{print $2}')
FREE_GIB=$(awk -v m="${FREE_MIB:-0}" 'BEGIN{printf "%.2f", m/1024.0}')
echo "[3/4] GB300 free HBM3e: ${FREE_GIB} GiB"
if [[ "${FREE_MIB:-0}" -lt 225280 ]]; then
  echo "ERROR: HBM_UNAVAILABLE (${FREE_GIB} GiB free < 220 GiB required on GB300)" >&2
  exit 3
fi

# 3. Boot freshly built ds serve on ephemeral port
echo "[4/4] Launching ./target/release/ds serve --engine gb300 --port ${PORT}..."
./target/release/ds serve --engine gb300 --port "$PORT" >"${SRV_LOG}.out" 2>"${SRV_LOG}.err" &
SRV_PID=$!
cleanup() {
  if kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$SRV_PID" 2>/dev/null || break
      sleep 0.2
    done
    kill -9 "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

READY=0
for i in $(seq 1 90); do
  if curl -sf -m 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Server ready in ${i}s"
    READY=1
    break
  fi
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "ERROR: ds serve exited during boot:" >&2
    tail -n 40 "${SRV_LOG}.err" >&2
    exit 4
  fi
  sleep 1
done
if [[ "$READY" -ne 1 ]]; then
  echo "ERROR: ds serve timed out waiting for /health" >&2
  tail -n 40 "${SRV_LOG}.err" >&2
  exit 4
fi

# 4. Run deterministic prefill + needle + partial-prefix + DSpark decode suite
COMMIT_SHA="$(git rev-parse --short HEAD)"
DIRTY="$(git status --porcelain | wc -l | awk '{print ($1 > 0) ? "true" : "false"}')"

uv --project evals run --no-sync python - "$PORT" "$RECEIPT" "$COMMIT_SHA" "$DIRTY" "$FREE_GIB" "$T_START" <<'PY'
import json, re, subprocess, sys, time, urllib.request
from datetime import datetime, timezone
import httpx

port = int(sys.argv[1])
receipt_path = sys.argv[2]
commit_sha = sys.argv[3]
dirty = sys.argv[4] == "true"
free_gib = float(sys.argv[5])
t_start = int(sys.argv[6])
base = f"http://127.0.0.1:{port}"
salt = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
SECRET_RE = re.compile(r"\b(\d{6})\b")

def make_code_block(approx_tokens: int, tag: str) -> str:
    # ~25.5 tokens per line on DeepSeek-V4.1 tokenizer
    n_lines = max(16, int(approx_tokens / 25.5))
    lines = [f"// Workspace benchmark snapshot {tag} ({salt})"]
    for i in range(n_lines):
        lines.append(
            f"pub fn kernel_tile_{tag}_{i}(a: u64, b: u64) -> u64 {{ "
            f"(a.wrapping_mul({i * 13 + 5}) ^ b.wrapping_add({i * 29 + 11})).rotate_left({(i % 15) + 1}) }}"
        )
    return "\n".join(lines)

def embed_secret(text: str, code: int, depth: float = 0.6) -> str:
    cut = text.find("\n", int(len(text) * depth))
    if cut < 0:
        cut = len(text)
    return text[:cut] + f"\n// SECRET_CODE: {code}\n" + text[cut:]

def stream_request(prompt: str, max_out: int, effort: str = "none", temp: float = 0.0) -> dict:
    body = {
        "model": "current",
        "input": prompt,
        "max_output_tokens": max_out,
        "temperature": temp,
        "stream": True,
        "reasoning": {"effort": effort},
    }
    t0 = time.perf_counter()
    ttft_s = None
    last_tok_s = None
    text_parts = []
    usage = {}
    err = None
    with httpx.stream("POST", f"{base}/v1/responses", json=body, timeout=220.0) as r:
        if r.status_code >= 400:
            err = f"HTTP {r.status_code}: {r.read().decode(errors='replace')[:300]}"
            return {"error": err}
        for line in r.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                ev = json.loads(payload)
            except json.JSONDecodeError:
                continue
            et = ev.get("type")
            if et in ("response.output_text.delta", "response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
                now = time.perf_counter()
                if ttft_s is None:
                    ttft_s = now - t0
                last_tok_s = now
                if et == "response.output_text.delta":
                    text_parts.append(ev.get("delta") or "")
            elif et in ("response.completed", "response.incomplete"):
                usage = ev.get("response", {}).get("usage") or {}
            elif et == "response.failed":
                err = json.dumps(ev)[:300]
    wall_s = time.perf_counter() - t0
    if ttft_s is None:
        ttft_s = wall_s
    in_tok = int(usage.get("input_tokens") or 0)
    out_tok = int(usage.get("output_tokens") or 0)
    cached_tok = int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)
    decode_s = max(1e-6, (last_tok_s - (t0 + ttft_s))) if (last_tok_s and out_tok > 1) else max(1e-6, wall_s - ttft_s)
    decode_tps = (out_tok - 1) / decode_s if out_tok > 1 else 0.0
    prefill_tok_s = in_tok / max(1e-6, ttft_s) if in_tok > 0 else 0.0
    return {
        "error": err,
        "input_tokens": in_tok,
        "cached_tokens": cached_tok,
        "output_tokens": out_tok,
        "ttft_ms": ttft_s * 1000.0,
        "wall_ms": wall_s * 1000.0,
        "prefill_tok_s": prefill_tok_s,
        "decode_tps": decode_tps,
        "text": "".join(text_parts),
    }

# --- 1. Cold 2k prefill ---
p2k = make_code_block(2048, "p2k") + "\n\nReply with just: OK"
r2k = stream_request(p2k, max_out=8)
assert not r2k.get("error"), f"2k failed: {r2k}"
assert r2k["cached_tokens"] == 0, f"2k must be cold, got cached={r2k['cached_tokens']}"

# --- 2. Cold 8k prefill + deep needle verification ---
code8 = 482917
base8 = embed_secret(make_code_block(8192, "p8k"), code8, 0.6)
p8k = base8 + "\n\nThe comment above contains `// SECRET_CODE: <number>`. Reply with ONLY that 6-digit number."
r8k = stream_request(p8k, max_out=16)
assert not r8k.get("error"), f"8k failed: {r8k}"
assert r8k["cached_tokens"] == 0, f"8k must be cold, got cached={r8k['cached_tokens']}"
m8 = SECRET_RE.search(r8k["text"])
needle_8k_ok = bool(m8) and int(m8.group(1)) == code8

# --- 3. Warm 8k shared-prefix partial reuse (different tail!) ---
p8k_warm = base8 + "\n\nWhat is the 6-digit number after `// SECRET_CODE:`? Output ONLY the digits."
r8k_warm = stream_request(p8k_warm, max_out=16)
assert not r8k_warm.get("error"), f"8k warm failed: {r8k_warm}"
m8w = SECRET_RE.search(r8k_warm["text"])
warm_8k_ok = bool(m8w) and int(m8w.group(1)) == code8
warm_8k_cached_pct = (100.0 * r8k_warm["cached_tokens"] / max(1, r8k_warm["input_tokens"]))
partial_cache_ok = warm_8k_ok and warm_8k_cached_pct >= 90.0

# --- 4. Cold 32k prefill + deep needle verification ---
code32 = 739264
p32k = embed_secret(make_code_block(32768, "p32k"), code32, 0.6) + (
    "\n\nThe comment above contains `// SECRET_CODE: <number>`. Reply with ONLY that 6-digit number."
)
r32k = stream_request(p32k, max_out=16)
assert not r32k.get("error"), f"32k failed: {r32k}"
assert r32k["cached_tokens"] == 0, f"32k must be cold, got cached={r32k['cached_tokens']}"
m32 = SECRET_RE.search(r32k["text"])
needle_32k_ok = bool(m32) and int(m32.group(1)) == code32

# --- 5. C=1 greedy DSpark-5 decode guardrail + executable Python fib(10) ---
pfib = (
    "Write a standalone Python function `def fib(n):` that computes the nth Fibonacci number "
    "(with fib(0)=0, fib(1)=1, fib(10)=55) and prints `fib(10)`. Return ONLY a ```python``` code block."
)
rfib = stream_request(pfib, max_out=128, effort="none", temp=0.0)
assert not rfib.get("error"), f"fib failed: {rfib}"
code_m = re.search(r"```(?:python)?\s*(.*?)```", rfib["text"], re.S)
fib_code = code_m.group(1) if code_m else rfib["text"]
fib_ok = False
try:
    proc = subprocess.run(
        [sys.executable, "-c", fib_code + "\nassert fib(10) == 55, fib(10)\nprint('FIB_OK')"],
        capture_output=True, text=True, timeout=5
    )
    fib_ok = proc.returncode == 0 and "FIB_OK" in proc.stdout
except Exception:
    fib_ok = False

# --- Aggregate primary metric: total cold prefill tokens / total cold TTFT across 2k + 8k + 32k ---
tot_in = r2k["input_tokens"] + r8k["input_tokens"] + r32k["input_tokens"]
tot_ttft_s = (r2k["ttft_ms"] + r8k["ttft_ms"] + r32k["ttft_ms"]) / 1000.0
agg_prefill_tok_s = tot_in / max(1e-6, tot_ttft_s)

gates_passed = bool(needle_8k_ok and needle_32k_ok and partial_cache_ok and fib_ok)
elapsed_s = time.time() - t_start

receipt = {
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "commit": commit_sha,
    "dirty": dirty,
    "free_hbm_gib": free_gib,
    "elapsed_s": round(elapsed_s, 1),
    "primary_metric": "prefill_tok_s",
    "prefill_tok_s": round(agg_prefill_tok_s, 2),
    "runs": {
        "cold_2k": {k: round(v, 2) if isinstance(v, float) else v for k, v in r2k.items() if k != "text"},
        "cold_8k": {k: round(v, 2) if isinstance(v, float) else v for k, v in r8k.items() if k != "text"},
        "warm_8k": {k: round(v, 2) if isinstance(v, float) else v for k, v in r8k_warm.items() if k != "text"},
        "cold_32k": {k: round(v, 2) if isinstance(v, float) else v for k, v in r32k.items() if k != "text"},
        "decode_c1_fib": {k: round(v, 2) if isinstance(v, float) else v for k, v in rfib.items() if k != "text"},
    },
    "gates": {
        "needle_8k_ok": needle_8k_ok,
        "needle_8k_got": m8.group(1) if m8 else r8k["text"][:40],
        "needle_32k_ok": needle_32k_ok,
        "needle_32k_got": m32.group(1) if m32 else r32k["text"][:40],
        "partial_cache_ok": partial_cache_ok,
        "warm_8k_cached_pct": round(warm_8k_cached_pct, 2),
        "fib_ok": fib_ok,
        "gates_passed": gates_passed,
    },
}
with open(receipt_path, "w") as f:
    json.dump(receipt, f, indent=2)

print("\n=== PREFILL BENCHMARK SUMMARY ===")
print(f"METRIC prefill_tok_s={agg_prefill_tok_s:.2f}")
print(f"METRIC prefill_2k_tok_s={r2k['prefill_tok_s']:.2f}")
print(f"METRIC prefill_8k_tok_s={r8k['prefill_tok_s']:.2f}")
print(f"METRIC prefill_32k_tok_s={r32k['prefill_tok_s']:.2f}")
print(f"METRIC ttft_2k_ms={r2k['ttft_ms']:.1f}")
print(f"METRIC ttft_8k_ms={r8k['ttft_ms']:.1f}")
print(f"METRIC ttft_32k_ms={r32k['ttft_ms']:.1f}")
print(f"METRIC warm_8k_ttft_ms={r8k_warm['ttft_ms']:.1f}")
print(f"METRIC warm_8k_cached_pct={warm_8k_cached_pct:.2f}")
print(f"METRIC c1_decode_tps={rfib['decode_tps']:.2f}")
print(f"METRIC needle_8k_ok={int(needle_8k_ok)}")
print(f"METRIC needle_32k_ok={int(needle_32k_ok)}")
print(f"METRIC partial_cache_ok={int(partial_cache_ok)}")
print(f"METRIC fib_ok={int(fib_ok)}")
print(f"METRIC gates_passed={int(gates_passed)}")
print(f"RECEIPT {receipt_path}")
if not gates_passed:
    print(f"GATES FAILED: {receipt['gates']}", file=sys.stderr)
    sys.exit(1)
PY
