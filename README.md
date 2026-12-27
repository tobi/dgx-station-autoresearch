# dgx-station-autoresearch

Autoresearched Rust LLM inference providers for worthwhile models, built for a
single, fixed NVIDIA DGX Station GB300 + RTX PRO 2000 Blackwell machine.
**No hardware configuration, no portability layer, no alternate-machine support.**

The goal is useful local inference, not a model zoo: pick models worth running,
implement hardware-specialized providers, and improve them through repeatable
experiments. Optimize both **single-stream latency** for interactive work and
**concurrent throughput** for coding agents—without sacrificing correctness,
model quality, or serving functionality.

## Measured Performance (`ds serve` vs native `vLLM` on GB300)

Measured head-to-head on this NVIDIA DGX Station GB300 (`deepseek-ai/DeepSeek-V4.1-Flash-1017`,
native MXFP4/FP8/BF16 precision, 1,048,576 context, probabilistic DSpark-5, `thinking=low`,
`temperature=0.6`, `top_p=0.95`) on the end-to-end in-memory Pi SDK + `just-bash` agentic
coding benchmark (`benchmarks/pi-coding-bench`, 15k→53k context, 20–28 turns, 100% visible +
hidden grader tests passing):

| Metric | `ds serve` (`da59dae`) | `vLLM` (`main69d27bf80`) | `ds serve` vs vLLM |
| --- | ---: | ---: | --- |
| **Boot time** | **5 s** | ~250 s | **~50× faster** |
| **Decode TPS (accurate)** | **383.9–434.1 tok/s** | 253.6 tok/s | **1.51×–1.71× faster** |
| **Step time (`step_ms`)** | **10.48–11.05 ms** | 18.49 ms | **1.67×–1.76× faster** |
| **Output-Only TPS** | **503.3 tok/s** | 277.3 tok/s | **1.81× faster** |
| **Thinking-Only TPS** | **304.6–347.4 tok/s** | 224.9 tok/s | **1.35×–1.54× faster** |
| **Max Turn Decode TPS** | **538.9–561.5 tok/s** | 390.8 tok/s | **1.38×–1.44× faster** |
| **ITL (mean / p50 / p95)** | **2.3–2.6 / 2.7 / 3.5 ms** | 3.9 / 3.8 / 4.5 ms | **1.5× lower latency** |
| **Warm TTFT p50** | **132–172 ms** | 199.7 ms (max 2,956 ms) | **Faster & tighter tail** |
| **Cold Prefill TPS (15k)** | 21,468–22,834 tok/s (warm FS) | **23,757 tok/s** (`634 ms`) | Within **~4%** |
| **Wall time / Verdict** | **77.9 s** (`PASS`, 53/53) | 89.0 s (`PASS`, 52/52) | **12.5% faster E2E** |
| **MMLU-Pro 200 (`C=4`)** | **84.0%** (`168/200`) | 84.5% (`169/200`) | Exact parity (`-1 / 200`) |
| **MMLU-Pro 200 C=4 Throughput** | **131.9 tok/s/stream** | 81.2 tok/s/stream | **1.62× faster** |

## Systems & Architecture Decisions

- **Zero-config, single-machine specialization**: Hardcoded to this exact GB300 (`sm_103a`) + 72-core Grace Neoverse-V2 + ATS NVLink-C2C machine. No device selectors, portability layers, or user tuning configs; strict process-level GPU isolation (`CUDA_DEVICE_MODALITY=ATS` enforced before CUDA init, never mixing ATS and non-ATS GPUs in one process).
- **5-second boot (vs ~250s for vLLM)**: Disk-ordered safetensors packing with async 2-layer NVMe lookahead, lazy on-demand shadow-slab packing for evicted experts, persistent `cuBLASLt` SM103 autotune (`cublaslt-sm103-v2.bin`) and hot-expert residency (`hot-experts-v1.bin`) caches, and a deferred post-boot `idle_warmup_queue` that pre-captures CUDA graphs during idle ticks and immediately preempts on incoming requests.
- **Zero-allocation hot path**: `ds-arena::BumpArena` and `ds-cuda::PinnedArena` reset in O(1) per step for step metadata, gather staging, KV tables, and prompt formatting; direct native prompt token emission in Rust (no Jinja interpreter) + incremental streaming `<think>` and DSML tool-call parser.
- **Monoio `io_uring` serving**: Thread-per-core `monoio` (`io_uring` × 4) OpenAI `/v1/responses` + `/v1/chat/completions` + vLLM-compatible `/metrics` server with clean client-disconnect cancellation and graceful `ds serve --reload`.
- **O(1) prefix-cached KV pool & coherent Grace UVA tiering**: `IntrusiveFreeList` KV block allocator (45k-token warm admit `936 ms → 0.84 ms`); full 1M-token virtual KV pool in ATS-coherent Grace UVA with hot-prefix HBM3e first-touch and even-aligned partial-prefix reuse via `Arc<WindowBlock>` snapshots.
- **Dynamic zero-stall expert hot-swapping & Grace CPU overlap**: Runtime `expert_ptr_table` indirection patched on the Compute Engine (~1.5 µs) so HBM3e and Grace UVA expert slots swap between steps without CUDA Graph recapture; 72-core Grace parallel Engram row gathers + non-blocking `mincore`-gated background page-cache warmer overlapped with GPU execution via UVA release/acquire flags.
- **Protocol verification (TLA+ via `everystate`)**: bounded safety and liveness checks, broken mutations and Rust conformance traces, including image replay and tool results. See [specs](specs/README.md).
- **Symlink-only model contract**: Fixed relative symlinks (`./models/{name}`), no Hugging Face cache scanning, no startup downloads, no `--model-dir` or env-var overrides.
- **RTX PRO 2000 Blackwell sidecars**: Isolated RTX-only OS processes (`sm_120a`, `LiquidAI/d1-3B` decision endpoint and `Qwen3-Embedding-8B` `/v1/embeddings` proxy, coordinated by a mutually-exclusive TLA+-verified `RtxSidecarMux`) that exist primarily to get productive value out of the extra 16 GiB RTX PRO 2000 display GPU without touching GB300 HBM or ATS state.

## Scope

- **Rust + native CUDA**, specialized for Grace Neoverse-V2 and Blackwell Ultra
  SM 10.3 (`sm_103a`). Portability is not a goal.
- **HBM + coherent Grace memory**: use NVLink-C2C to fit worthwhile models beyond
  GPU memory, and measure the latency/bandwidth trade-offs.
- **Real agent workloads**: long shared prefixes, multi-turn reasoning, tool
  calls, streaming, and concurrent requests.
- **Evidence-driven optimization**: bounded experiments, correctness checks,
  reproducible benchmarks, and retained results—not unsupported TPS claims.

A worthwhile model offers a meaningful capability, quality, latency, or throughput
advantage on this machine. Adding a provider should have a concrete use case and
a measurable baseline, not just another supported model name.

## Current provider

The existing workspace targets **`deepseek-ai/DeepSeek-V4.1-Flash-1017`**.
Its crates and binaries retain the `ds-*` / `ds` names; the repository rename
does not imply other model providers have been implemented.

The workspace includes checkpoint loading, CPU Engram lookup, SM103 kernels,
an inference engine, a CLI, and an OpenAI Responses API server. Optimization goals
and safety constraints are in [AGENTS.md](AGENTS.md); goals are not
a claim that every path has been validated. See [results/](results/) for recorded
experiments, including their mode and limitations.

## Hardware and prerequisites

This repository targets **only this exact machine**:

| Component | Fixed hardware |
| --- | --- |
| Inference GPU | NVIDIA GB300, Blackwell Ultra SM 10.3 / `sm_103a`, 256,703 MiB HBM3e (~250.7 GiB) |
| Inference GPU UUID | `GPU-266a22fe-380a-3200-afa4-40faf996ff4a` |
| Display GPU | NVIDIA RTX PRO 2000 Blackwell, 16 GiB; never used for inference |
| Display GPU UUID | `GPU-286193ac-34a5-bcf6-1b1d-516e184c0e00` |
| CPU | ARM Grace Neoverse-V2, 72 cores, 114 MiB L3, SVE2/BF16/I8MM |
| System memory | 744 GiB total; roughly 488 GiB for the coherent Grace tier |
| CPU–GPU link | ATS-coherent NVLink-C2C, Grace memory accessible through UVA |

Hardware selection and tuning belong in provider code, not user configuration.
Do not introduce GPU selectors, hardware profiles, architecture fallbacks, or
runtime tuning files.

- Rust **1.100.0**, pinned in `rust-toolchain.toml`; edition 2024.
- CUDA **13.2** at `/usr/local/cuda`, targeting `sm_103a`.
- Local model weights and tokenizer files, linked as described below.

Providers and launchers must enforce the fixed GB300 UUID and ATS modality
internally, before CUDA initialization. Users should not need to configure GPU
environment variables. Never mix ATS and non-ATS devices in one CUDA process.

**Do not stop `vllm-current.service` or other live inference services without
explicit operator approval.** Full-model loading requires sufficient free HBM;
check the live GPU state first.

## Memory and KV budget (`DeepSeek-V4.1-Flash-1017`)

The 475.24 GiB checkpoint is tiered across GB300 HBM3e (NUMA Node 1) and coherent
Grace LPDDR5x (NUMA Node 0) over ATS NVLink-C2C, preserving native MXFP4/FP8
weights and native BF16/FP32 KV with full 1,048,576-token context per stream:

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ GB300 HBM3e — NUMA Node 1 (~250.7 GiB total)                               │
│  ├─ Hot routed experts (330/384 × 40 layers, MXFP4+E8M0) ....... ~231.1 GiB│
│  ├─ Embeddings/head, attn, shared experts, HC, norms (FP8/BF16) .. ~8.2 GiB│
│  ├─ DSpark-5 MTP draft head (3 layers, 128/128 experts, MXFP4) ... ~7.2 GiB│
│  ├─ Decode scratch, logits, window ring, M=8192 prefill scratch .. ~2.6 GiB│
│  ├─ Hot KV prefix [0..8,192) × 16 slots (ATS GPU-prefaulted) ..... ~0.4 GiB│
│  └─ Safety headroom + OS page cache .............................. ~1.2 GiB│
└───────────────────────────────────┬────────────────────────────────────────┘
                                    │ ATS NVLink-C2C (UVA, zero copy)
┌───────────────────────────────────▼────────────────────────────────────────┐
│ Grace LPDDR5x — NUMA Node 0 (~494.5 GiB total; ~373 GiB available live)    │
│  ├─ Engram hash tables (L1 & L14, mmap resident, CPU gathered) .. 189.0 GiB│
│  ├─ Cold routed experts (54/384 + 16 lazy spare slots × 40 L) ... ~52.6 GiB│
│  ├─ Overflow KV [8k..1M) × 16 slots (`mbind(MPOL_BIND, node0)`) . ≤49.5 GiB│
│  │    └─ 3.12 GiB/slot virtual (2.50 GiB compress_kv + 0.62 GiB index_k)   │
│  ├─ Prefix snapshot cache (up to 64 snaps / 16 GiB cap) ......... ≤16.0 GiB│
│  └─ Linux page cache (warm reload shards) + free headroom ..... ~187+ GiB  │
└────────────────────────────────────────────────────────────────────────────┘
```

| Tier / Pool | Capacity | Measured / Budget | Code |
| --- | --- | --- | --- |
| **GB300 HBM3e (Node 1)** | 250.7 GiB (`256,703 MiB`) | ~249.5 GiB allocated, ~1 GiB headroom | `ds-config::hw`, `model.rs` |
| **Grace LPDDR5x (Node 0)** | 494.5 GiB (744 GiB unified) | ~373 GiB Linux `available` (0 swap) | `ds-weights`, `ds-cuda` |
| **Active KV Pool (`16 × 1M`)** | **16,777,216 tokens** (`1,048,576` blocks × 16 tok) | `3.12 GiB`/full-1M slot; `~0.22%` live under C=4 Terminal-Bench | `kv_cache.rs`, `ScratchBuffers::alloc` |
| **Prefix Snapshot Cache** | **64 snapshots / 16 GiB** cap (`128`-tok `WindowBlock`s) | `49` live snaps (`91.5%` hit rate) | `model.rs` (`PrefixSnapshot`) |
| **Hot ↔ Cold Expert Residency** | 330 HBM / 54 UVA + 16 lazy spare per layer | Dynamic runtime `expert_ptr_table` swap (`3.0×` hysteresis) | `model.rs` (`step_async_hot_swap`) |

See [docs/knowledge/memory-and-expert-residency.md](docs/knowledge/memory-and-expert-residency.md)
and [specs/README.md](specs/README.md) (`Gb300Engine.tla`, `KvCachePool.tla`, `PrefixCacheThinking.tla`)
for implementation details and formally verified memory/KV invariants.

## Models: symlinks only

Every checkpoint must be exposed through **`./models/{name}`**, relative to the
repository root. Run provider commands from the repository root. Each entry is a
symlink to an existing checkpoint directory containing its weights, tokenizer,
and checkpoint metadata. Do not copy weights into the repository.

Model entries link **directly to Hugging Face snapshot directories**. No extra
shared model directory is needed; HF's cache already stores the shared weights.
No checkpoint files are moved or copied.

For a fresh checkout and the current provider:

```bash
# Manual download only; prints the checkpoint directory and reuses cached files.
checkpoint="$(hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 --quiet)"
mkdir -p models
ln -s "$checkpoint" models/deepseek-4.1-flash-1017
```

If `hf` is not installed, use `uvx hf download` instead
([Hugging Face CLI docs](https://huggingface.co/docs/huggingface_hub/guides/cli)).
For an already-downloaded checkpoint, set `checkpoint` to its existing directory
instead. Preserve valid existing links; replace only missing/broken links deliberately.
Missing or broken model entries print the manual `hf download` command, never run it.

Providers must use their fixed `models/{name}` entry: **no model-path flags,
configuration files, environment overrides, cache scanning, or automatic
downloads**. A missing, broken, or non-symlink entry must fail with a clear error.
Changing the symlink target is the only checkpoint-location setup.

The CLI, server, and benchmark runner use the fixed symlink path. The old
`--model-dir` option is rejected and `DS_MODEL_DIR` is ignored. All of `models/`,
including symlinks and checkpoint contents, is excluded from Git.

## Build and use

Install the `ds` CLI into Cargo's bin directory (normally `~/.cargo/bin`):

```bash
just install
```

This builds in release mode and replaces any existing `ds` installation. Keep
running `ds` from the repository root so it can resolve `./models/`.

To build the full workspace in release mode without installing:

```bash
just build

# Protocol testing without loading the full model.
# The current server still requires local tokenizer files.
./target/release/ds serve --engine mock --port 8080

# In another terminal: explicitly use that endpoint.
./target/release/ds query --url http://127.0.0.1:8080 "Write a Rust ring buffer"
```

For real inference, once the GB300 has enough free memory:

```bash
./target/release/ds serve --engine gb300           # default port 8002 (-p to override)
./target/release/ds serve --reload                 # SIGHUP in-place reload of running ds serve
./target/release/ds query "Explain this project"
./target/release/ds chat
./target/release/ds exec -- python my_agent.py     # injects PORT + OPENAI_* envs
./target/release/ds pi -- -p "Review this repository"
```

### `Justfile` tasks

Run `just --list` for all recipes. Benchmark and eval tasks target a running `ds serve`
endpoint (`http://127.0.0.1:8002` by default; pass a custom URL as the first argument) and
keep every individual cycle capped at `<= 300s` via `./scripts/run_test_cycle.sh`:

| Command | Purpose |
| --- | --- |
| `just build` | Build the full workspace in release mode (`--locked`) |
| `just install` | Build and install the release `ds` binary into `~/.cargo/bin` |
| `just eval-vision` | Run a scored conversation with accumulating images plus swap and tool-result controls against local `ds` (port 8002). Writes `evals/logs/vision-torture-*/`. |
| `just verify-specs` | Check the TLA+ models and confirm broken mutations fail |
| `just test-conform` | Check Rust traces against the TLA+ specs |
| `just test` | Run `verify-specs` plus all workspace CPU & conform tests (safe alongside a live GB300 server) |
| `just bench [url]` | Measure `C = 1` and `C = 4` max turn TPS, per-stream/aggregate TPS, TTFT, ITL, cache hit %, and DSpark acceptance on a 3-turn ~4k shared-prefix coding task (`results/bench-coding-<ts>.json`) |
| `just bench-mmlu [url]` | Run ~10 minutes of stratified MMLU-Pro (`100` cases across 2× `<=300s` slices at `C = 4`, `temp = 1.0`) |
| `just bench-mmlu-full [url]` | Run full `200/200` stratified MMLU-Pro across 4× `<=300s` slices at `C = 4` |
| `just bench-terminal [url]` | Run ~10 minutes of Terminal-Bench (`12` trials = 3× `C = 4` bounded batches, auto-using the latest ARM64 `images.json` if present) |
| `just bench-terminal-full [url]` | Run the full Terminal-Bench suite (all unique ready tasks at `C = 4` in `<=300s` batches) |

`ds chat` shows each turn's backend-reported cache hit/miss, cached input tokens,
and token reuse percentage. `/cache` displays session hit-turn and token-weighted
reuse totals (also printed on exit). `/clear` resets history, not backend caches or
session counters. Missing/invalid cache usage is shown as **unreported**, not a miss.
The local `Gb300Full` engine supports arbitrary even-aligned partial-prefix reuse
(`128`-token `Arc<WindowBlock>`s in Grace RAM, 64 snapshots / 16 GiB cap) and reports
real `cached_tokens` in both `/v1/responses` and `/v1/chat/completions` (and via
`vllm:prefix_cache_*` on `/metrics`).

`query`, `chat`, `exec`, and `pi` reuse a healthy server on `localhost:8002` by
default. If none is available, they load the model **in-process**; the default local
engine is `gb300`. Use `--local` (alias `--self`) to force a private session-only
engine or `--port` to change discovery. `query` and `chat` also accept `--url`: an
unavailable explicit endpoint fails instead of loading locally. Model locations must
follow the symlink-only contract above, not a configurable path.
`--url` and `--local` are mutually exclusive.

In local mode, `ds pi` owns the engine and a private loopback Responses API bridge
for the Pi session. It closes the bridge when Pi exits and leaves reused remote
servers alone. Use `--pi-bin PATH` to select Pi.

### HTTP interface

- `POST /v1/responses` — streaming SSE or non-streaming JSON (primary agent API).
- `POST /v1/chat/completions` — streaming SSE (`stream_options.include_usage`) and non-streaming JSON.
- `GET /v1/models` — current model identifiers (`current`, `deepseek-ai/DeepSeek-V4.1-Flash-1017`).
- `GET /metrics` — vLLM-compatible Prometheus / OpenMetrics exposition (`vllm:prefix_cache_*`, `vllm:kv_cache_usage_perc`, `vllm:spec_decode_*`, TTFT/ITL/TPOT/E2E histograms, HTTP/process counters).
- `GET /health` — health check.

### Output length: the KV window is the only limit

There is no output-length cap, magic default, or per-endpoint budget. An omitted
`max_output_tokens` (or `max_completion_tokens`) means "all remaining context":
`ds_engine::available_output_tokens(mode, prompt_tokens)` =
`1_048_576 - prompt_tokens`. A larger explicit budget is clamped to that same
remaining window rather than rejected; reaching it still reports
`incomplete_details.reason == "max_output_tokens"`, so truncation is never silent.
`GET /v1/models` and `/pi.sh` therefore advertise `maxTokens` = the whole window.
`ds query -m`/`ds chat -m` are optional overrides of that same default. Mock has no
KV buffers, so its budget is unbounded and its scripted completion is bounded by
the script.

`scripts/run_terminal_bench.sh` and `evals/run.py` still pass their own explicit
output budgets (Terminus model info, eval harness); those are external harness
workload settings, not server restrictions.

### Lifetime usage ledger

Real-model servers (`ds serve`, `ds-bench` with gb300) append one JSON line per completed
request to `~/.local/state/ds/usage.jsonl` (`$DS_USAGE_LEDGER` overrides; `off` disables).
`GET /pi-stats` tails that file and returns lifetime totals: tokens, prefix-cache hits,
speculative acceptance, per-stream and peak aggregate tok/s, exact concurrency, hourly history,
and 1k-token prompt buckets. The landing page prices these against the newest GPT Astra,
Claude Fable/Opus and Gemini models, plus DeepSeek's hosted price for the same model, using
live models.dev prices. Backfill history from logs (idempotent; skips anything recorded live):

```bash
journalctl --user -u ds-serve -o cat --no-pager | ds usage import-journal
ds usage show   # same JSON as /pi-stats
```

The landing page also has a copyable setup prompt for any harness (endpoint, model ID,
context, and a link to the Responses protocol docs).

### Zero-to-Pi bootstrap

The Rust server also serves `/`: a small model-status page with a copyable install
command. `/pi.sh` is an inspectable Bash installer; `/pi-status` reports the engine
mode, model IDs, and actual context guard (mock is explicitly labeled).

```bash
curl -fsSL https://YOUR-SERVER/pi.sh | bash
# Later, from any project:
pi-local
```

Linux/macOS clients need Bash, curl, internet access, and access to this server
(e.g. the same Tailscale network). Windows clients can use WSL; this is not a native
Windows installer. No sudo or local GPU is needed. Only run installers from a
trusted server; HTTPS is recommended. Prompts and attached code go to this server.

The installer reuses mise when available, installs **Bun 1.4.5** without changing
any global mise tool selection, and installs the **latest Pi** release from npm into
`~/.pi-local/runtime` (rerunning upgrades it; the landing page shows the current
npm version). `~/.local/bin/pi-local` uses `mise exec bun@1.4.5` to run
Pi under Bun, with `PI_CODING_AGENT_DIR=~/.pi-local`. Sessions and settings remain separate.
The installer also registers `ds-local/current` and the full DeepSeek model ID in
normal Pi's `~/.pi/agent/models.json`, preserving other providers, credentials and
settings. Updates create a private backup. Unwritable, invalid or symlinked catalogs
and conflicting provider origins are skipped, not overwritten. Shell PATH setup
is best effort: if dotfiles are managed, launch `~/.local/bin/pi-local` directly.

`GET /v1/models` and `GET /v1/models/{id}` expose the same `api`, `input`,
`reasoning`, `thinkingLevelMap`, `contextWindow`, `maxTokens` and `compat` fields
used by the Pi installer, plus a `capabilities` object. These are additive server
extensions, not standard OpenAI discovery semantics. Only primary Responses cards
include them. Image input depends on the loaded vision encoder. The server accepts
mid-conversation `system`/`developer` messages and function declarations via
`additional_tools` at their original transcript positions. Later definitions update
an earlier addition, not a top-level tool. Tool search, configuration updates,
strict function schemas and explicit cache retention are not advertised.

`~/.pi-local/models.json` (Pi uses the plural filename) contains exactly the
server's advertised model IDs and the request's server origin. Model scope and
startup selection are set in `settings.json`, with compaction budgets matched to
the actual context limit. Re-running refreshes that snapshot, including context
increases from autoresearch, while preserving other settings and sessions. Changed
configuration gets a `.previous` backup. This installer owns `models.json` and
`pi-local`; it does not merge unrelated providers into this isolated installation.
Pi's automatic catalog/update checks are disabled; rerun the installer to refresh.
The installer always writes `~/.pi-local/skills/herdr/SKILL.md` for longer tasks,
background servers, multiplexing, splits, and cross-terminal coordination. Its
shell expansion checks for `hc`: when present it runs `hc --skill` for local CLI
guidance; otherwise it displays `curl -fsSL https://releases.herdr.dev/app/install.sh | sh`
to install Herdr. The bootstrap itself does not execute the Herdr installer.

A reverse proxy must preserve `Host` and set `X-Forwarded-Proto` to `http` or
`https`; the installer rejects unsafe origin headers. Deploy the site with the
inference API on the **same origin**, not as a standalone static page. These routes
add no API authentication; keep access restricted to trusted clients.

The one-liner reconnects stdin to `/dev/tty` and launches Pi. Without an interactive
terminal it finishes installation and prints how to start Pi instead.

Focused checks (no GPU allocation or live-service changes):

```bash
./scripts/run_test_cycle.sh --command bash -lc 'cargo test --release -p ds-server && mise exec bun@1.4.5 -- bun scripts/test_pi_bootstrap.mjs'
./scripts/run_test_cycle.sh --command mise exec bun@1.4.5 -- bun scripts/test_pi_bootstrap_real.mjs
```

The latter uses disposable homes to download the real Bun/Pi packages, verify the
Pi model catalog, and exercise the terminal handoff with `--version`. It does not
validate real inference or model quality.

## Formal verification

The [TLA+ models](specs/) describe selected concurrency and serving invariants.
The verifier runs 26 configurations across 19 modules and checks 39 broken
mutations. Run checks from the repository root within the cycle cap:

```bash
./scripts/run_test_cycle.sh --command just verify-specs
./scripts/run_test_cycle.sh --command just test
./scripts/run_test_cycle.sh --command just test-conform
```

| Spec | Subsystem verified |
| --- | --- |
| `specs/Gb300Engine.tla` | ATS HBM/Grace KV overflow `mbind(node0)`, cold-stage bank ring, async prefill/decode flush, Engram spin (+ liveness) |
| `specs/ExpertHotSwap.tla` | Dynamic HBM ↔ Grace UVA expert residency, pointer-patch-before-DMA ordering, lazy spare UVA packing (+ liveness) |
| `specs/SchedulerLane.tla` | Continuous-batching prefill/decode lane fairness, KV decode reservations, DSpark sync soundness |
| `specs/IdleWarmup.tla` | Post-boot deferred CUDA Graph warmup queue, immediate incoming-request preemption, slot-0 reset (+ liveness) |
| `specs/KvCachePool.tla` | `PagedKvAllocator`, O(1) `IntrusiveFreeList`, refcounted prefix sharing, LRU eviction & hash unindexing |
| `specs/PrefixCacheThinking.tla` | DeepSeek-V4.1 `drop_thinking`, `plen - 1` pre-`<think>` snapshots, post-decode snapshots, even-aligned partial restore |
| `specs/ImageReplay.tla` | Same-size user and tool image replacements cannot reuse the changed span; unchanged retries can hit |
| `specs/HttpApiSurface.tla` | All 9 HTTP routes, request validation (`400`/`413`/`503`), metrics accounting, graceful `SIGHUP` reload drain (+ liveness) |
| `specs/ResponsesSse.tla` | `POST /v1/responses` streaming SSE lifecycle, single open item, exact `sequence_number` |
| `specs/ChatCompletionsSse.tla` | `POST /v1/chat/completions` SSE chunks, `StopSequenceMatcher`, `include_usage`, contiguous tool-call indices |
| `specs/DsmlParser.tla` | Streaming `<think>...</think>` + `<｜DSML｜ calls>` / `invoke` / `parameter` extraction + EOF invoke preservation |
| `specs/StreamPrinter.tla` | CLI incremental `<think>` rail & answer rendering state machine |

*Scope note: Model checking covers the specified finite configurations, not every implementation behavior;
GPU numerical precision and model output quality are gated separately by reference
numerical tests and `evals/`.*

## Study guide

If you are reading this repository to study GB300 / Blackwell SM103 LLM inference
engineering, start in this order:

1. **Model & memory layout:** [docs/knowledge/deepseek-v41-architecture.md](docs/knowledge/deepseek-v41-architecture.md) and [docs/knowledge/memory-and-expert-residency.md](docs/knowledge/memory-and-expert-residency.md) — why 4 compressed MLA KV layers + 384 MXFP4 experts + 189 GiB Engram shape every placement decision.
2. **SM103 Blackwell kernels:** [docs/knowledge/sm103-kernels-and-audit.md](docs/knowledge/sm103-kernels-and-audit.md), `crates/ds-cuda/csrc/ds_quant_gemm.cu` (`tcgen05` `UTCQMMA`/TMEM MXFP4 MoE), `crates/ds-cuda/csrc/ds_megakernel.cu` (fused router/HC/attention), `crates/ds-cuda/csrc/ds_norm_rope.cu` (exact FP64-accumulated GPU top-p & DSpark rejection samplers), and `crates/ds-cuda/csrc/ds_cublaslt.cu` (disk-cached SM103 cuBLASLt algorithms).
3. **Engine, KV cache & speculative decoding:** `crates/ds-engine/src/{kv_block,kv_cache,lane,scheduler,model}.rs` — O(1) `IntrusiveFreeList`, ATS `mbind(node0)` 1M-token KV overflow, dynamic `expert_ptr_table` hot-swapping, and non-greedy + batched `B=1..3` DSpark-5 speculation.
4. **Prompt encoding & API server:** `crates/ds-frontend/src/{template,parser}.rs` (zero-Jinja arena DeepSeek-V4.1 formatter & streaming DSML parser) and `crates/ds-server/src/{lib,chat,sse_fsm}.rs`.
5. **Formal models & autoresearch receipts:** [specs/README.md](specs/README.md) and [docs/knowledge/autoresearch-history.md](docs/knowledge/autoresearch-history.md) (including measured negative results not to repeat).

## Autoresearch workflow

1. Choose a model or bottleneck and state a testable hypothesis.
2. Establish a correctness and performance baseline on the actual workload.
3. Make one focused change and run a **maximum five-minute** test cycle.
4. Compare quality, latency, throughput, and memory use under matching conditions.
5. Keep improvements supported by evidence; revert regressions and record why.

Run the existing bounded build/test/benchmark cycle with:

```bash
./scripts/run_test_cycle.sh

# Focused build + CPU/mock checks for the fixed model-path contract; no GPU loads.
./scripts/run_model_path_cycle.sh
```

Cycles must emit structured results and preserve `results/cycle-<timestamp>.json`
and `results/latest.md`. Report mock/probe measurements as such; they are not
full-model inference results. Missing measurements are not passes or zeroes.

## Workspace

| Path | Purpose |
| --- | --- |
| `crates/ds-arena` | Allocation arenas and reusable buffers |
| `crates/ds-config` | Current model configuration and hardware constants |
| `crates/ds-weights` | Safetensors loading and tiered weight residency |
| `crates/ds-engram` | DeepSeek-specific CPU Engram lookup |
| `crates/ds-cuda` | SM103 kernels, device guards, and pinned memory |
| `crates/ds-engine` | Scheduling, KV cache, and model execution |
| `crates/ds-frontend` | Tokenization, prompt formatting, and output parsing |
| `crates/ds-server` | OpenAI Responses API HTTP/SSE server |
| `crates/ds-cli` | `ds` query, chat, serve, and Pi commands |
| `crates/ds-bench` | Benchmark and verification runner |
| `models/{name}` | Required symlinks to local model checkpoints |
| `specs/` | Executable TLA+ formal models (`19` modules, `26` specs, `39` broken mutations) verified by `everystate` |
| `scripts/` | Bounded test, formal verification, and benchmark entry points |
| `docs/knowledge/` | Notes on non-obvious engine facts (KV layout, expert residency, audit blind spots, receipt provenance) |
| `results/` | Experiment receipts and summaries |

See [AGENTS.md](AGENTS.md) before changing providers, kernels, or benchmarks.
