# `evals/` — LightEval + Terminal-Bench Suite for `deepseek-scratch`

Self-contained `uv` project wrapping Hugging Face **LightEval** (`0.13.0`, Inspect-AI `0.3.264` backend) with coherence/quality tasks, subject-balanced MMLU-Pro, and sandboxed Terminal-Bench tasks. All runs must stay bounded inside `../scripts/run_test_cycle.sh --command` (300s cap).

Install from the repository root with `uv sync --project evals` or, for Terminal-Bench, `uv sync --project evals --extra terminal`. Do not sync the shared environment while another evaluation is running.

## Tasks (`evals/custom_tasks.py`)

- **`ds_python_fib`** — Python `fib(10) == 55` AST parse + execution check (ported from `crates/ds-bench`).
- **`ds_ruby_gol`** — Ruby 10×10 Conway's Game of Life (`B3/S23`, dead borders): script reads a 10×10 `0`/`1` grid from stdin, computes two steps forward, and prints the resulting 10×10 grid to stdout; verified cell-for-cell across 3 deterministic test grids (`glider_blinker_block`, `borders_corners`, `random_dense_10x10`).
- **`ds_mmlu_pro_200`** — Deterministic, subject-balanced 200-question stratified sample across all 14 disciplines of `TIGER-Lab/MMLU-Pro` (seed 42, pinned revision), shuffled across disciplines and sliceable via `--slice START:END`.
- **`ds_terminal_bench`** (`terminal_tasks.py`) — unchanged Terminal-Bench v2 task environments and verifiers via `inspect-harbor==1.0.0`, using Inspect's ReAct agent. Optional `terminal` extra; Docker required. Defaults to the single `polyglot-c-py` task, not a full suite.
- **Any built-in LightEval task** — e.g. `mmlu_pro`, `gpqa:diamond`, `gsm8k`.

## KV / prefix-cache serving eval (`evals/cache_eval.py`)

A serving-invariant eval, not a model-quality `@task`: it needs a *sequence* of
requests plus per-request TTFT and the reported
`usage.input_tokens_details.cached_tokens`, which Inspect/LightEval's
independently scored samples cannot observe. It drives `/v1/responses` over SSE
and writes `summary.json` to `evals/logs/cache-eval-<stamp>/`.

| Check | Severity | Asserts |
| --- | --- | --- |
| `cold_miss` | gate | a unique prompt reports `cached_tokens=0` |
| `exact_repeat_hit` | gate | an identical repeat reports ~all prompt tokens cached **and** TTFT drops ≥3x (reported hit must be real reuse) |
| `no_false_hit` | gate | same-length prompt with a different *first* token reports `cached_tokens=0` |
| `shared_prefix_reuse` | gate | a different tail under an identical long prefix reuses that prefix (AGENTS.md shared-prefix requirement) |
| `capacity_survives` | gate | after `max_num_seqs + 4` distinct prompts, an early prompt still answers; `/health` stays `ok` |
| `correctness_cold_warm` | gate | a fact embedded deep in the prefix is answered correctly cold **and** identically on the cache-hit request |
| `no_stale_kv` | gate | two prompts with an identical long prefix but different embeded facts each return their own fact (catches wrong/stale KV reuse) |
| `health_after` | gate | `engine_mode` and `max_model_len` unchanged |

`gate` failures exit non-zero. A check may also be declared `gap` when it names a
contract requirement that is known unmet but must not block the suite; such
failures print as **KNOWN GAP** and `--strict-gaps` promotes them to gates. No
check is currently a `gap`.

Current result against the live GB300 server (2026-11-29, `prefix-tokens=5000`):
all 7 gates pass. Whole-prompt repeats reuse KV (`5725/5726` cached, TTFT
`5774ms -> 155ms`, `37.3x`) and so do *shared prefixes*: an identical `5709`-token
prefix with a different tail reuses `5720` tokens (`TTFT 151.6ms -> 156.2ms`).
The `no_stale_kv` gate shows the reuse is content-correct: two prompts sharing a
5.7k-token prefix but carrying different facts at 60% depth reused `3436` tokens
and each returned its own fact. Reuse comes from the GPU prefix-snapshot path
(`save_prefix_snapshot` / `restore_prefix_snapshot` -> `seq.cached_tokens`), not
from the paged allocator's `match_prefix`, which `Gb300Full` does not feed into
the runner. Correctness holds on both the cold and cache-hit path.

```bash
# Direct, against the auto-detected live server
uv --project evals run --no-sync python evals/cache_eval.py
uv --project evals run --no-sync python evals/cache_eval.py --prefix-tokens 5000 --strict-gaps

# Inside the bounded 300s cycle
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/cache_eval.py
```

## Defaults (`evals/run.py`)

- Transport: `--api responses` (`/v1/responses`, auto-detects live native `ds` server on localhost; `--api chat` also supported)
- Concurrency: `--max-connections 6`
- Output-token budget: no explicit cap by default; `--max-tokens` remains an opt-in override
- Per-request timeout: `--timeout 90`

## Commands (run from repo root)

```bash
# 1. Ported Python fib + Ruby 10x10 GOL checks
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/run.py \
  --tasks ds_python_fib,ds_ruby_gol

# 2. Subject-balanced MMLU-Pro (50-sample slices fit cleanly inside the 300s cap at C=4)
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/run.py \
  --tasks ds_mmlu_pro_200 --slice 0:50
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/run.py \
  --tasks ds_mmlu_pro_200 --slice 50:100

# 3. Terminal-Bench 2.0 smoke test through the SAME evals/run.py runner.
# Install once first: uv sync --project evals --extra terminal
hc run --bg --name terminal-bench \
  './scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/run.py --tasks ds_terminal_bench --reasoning-effort high'

# Reuse the cached official task from the previous Harbor runner (no download).
# Set this to the task directory, not to its solution or tests.
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python evals/run.py \
  --tasks ds_terminal_bench --terminal-path /path/to/polyglot-c-py

# Existing entrypoint now delegates to evals/run.py (same environment/setup).
DS_BENCH_BASE_URL=http://127.0.0.1:<ds_port>/v1 ./scripts/run_terminal_bench.sh
```

## Full MMLU-Pro test split

`ds_mmlu_pro_full` includes **all 12,032 test questions / 14 subjects** at the
pinned `MMLU_PRO_REV`, without stratified sampling. It uses the same **zero-shot
Inspect `multiple_choice` / `choice` protocol** as `ds_mmlu_pro_200`, not a claim
of the original paper's few-shot CoT protocol. `--slice START:END` indexes the
original test split; increasing the balanced sampler's `--mmlu-samples` is **not**
a substitute for full coverage because small categories would be exhausted.

```bash
# Each batch is separately wrapped in the mandatory <=300s cycle.
hc run --bg --name mmlu-pro-full \
  'uv --project evals run --no-sync python evals/mmlu_campaign.py'
```

The campaign freezes all question IDs, revision, category counts, and runner/task
source hashes in `plan.json`. It runs four questions per batch, concurrency 4,
low reasoning (the existing MMLU default), no explicit output-token cap, and a
240s per-request timeout with no hidden retries. It preserves per-batch `.eval`
logs and `result.json` receipts, plus a progressive `summary.json` with accuracy
on **scored questions only**, coverage, errors, and per-subject scores. Wrong
answers are retained. Endpoint loss, process failures, an entirely unscored batch,
or source changes stop for review; the inference service is never restarted.

Resume with `--run-dir evals/logs/mmlu-pro-full-<stamp>` only after reviewing the
blocker. Existing recorded batches are not rerun; interrupted logs are never
overwritten. A `pause.request` file pauses before the next batch. Full coverage
requires the summary to show 12,032 scored questions, not just scheduled ones.

## Terminal-Bench details and 200-trial campaigns

The integration uses [inspect-harbor](https://meridianlabs-ai.github.io/inspect_harbor/)
with the same Inspect task/solver/scorer API as LightEval. Docker environments,
original instructions, and original verifier scripts are retained. Tests are
injected only at scoring time, never in the agent prompt or initial filesystem.
GPU/device-reserving sandboxes are rejected on this live inference host.

**This changes the agent:** deadline-aware Inspect ReAct (bash, Python, planning), not Harbor's
Terminus-2. Capped selected-task results are not a full-suite or Terminus-2 score.
Official v2 is pinned to `sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b`.
`--terminal-task` selects task names/globs (repeatable); `--terminal-path` reuses
an unchanged local task or dataset. The default smoke task is `polyglot-c-py`.
The agent time budget defaults to 180s, verifier cap to 45s; Docker startup,
execution, scoring, and cleanup must still fit the external 300s cycle cap.
The versioned `inspect-react-deadline-v1` scaffold explicitly reserves the last
60s (one third for shorter tasks) for checks, cleanup of the agent's own expendable
artifacts, and submission. It reports the live Inspect wall-clock budget after
each turn and caps individual bash/Python executions at 30s. The reserve is
agent guidance, not an automatic cleanup or a guaranteed successful completion:
the original verifier alone decides the reward. No task-specific hints, verifier
feedback, token caps, or extra scoring attempts are added. Task instructions and
pre-existing sandbox assets are unchanged. Four concurrent sandboxes are the default.

```bash
# 200 actual agent trials, four concurrent sandboxes / API calls; no token cap.
# The campaign internally wraps preparation and EACH batch in run_test_cycle.sh.
hc run --bg --name terminal-200 \
  'uv --project evals run --no-sync python evals/terminal_campaign.py --trials 200 --concurrency 4'

# Resume an existing campaign at the first unrecorded batch. A failed/interrupted
# batch stops for review rather than silently rerunning or overwriting evidence.
hc run --bg --name terminal-200 \
  'uv --project evals run --no-sync python evals/terminal_campaign.py --run-dir evals/logs/terminal-200-<stamp>'
```

The campaign freezes a seeded order of all 89 tasks: two complete passes plus
22 third-pass trials for a target of 200. It saves `plan.json`, immutable task
symlinks, batch `.eval`/`summary.json`/`result.json` files, and a progressive
campaign `summary.json` under `evals/logs/terminal-200-<stamp>/`. Errors and
missing samples are reported separately, not scored as model failures. The
campaign stops on infrastructure errors or an unavailable endpoint; it never
restarts the inference server. Use a new directory to intentionally retry a
failed campaign, preserving the old receipts. Agent setup/version/source hash are
frozen in each new plan; a changed scaffold requires a **new campaign directory**
rather than mixing old and new results. To pause cleanly after the active batch,
create `pause.request` in the campaign directory; remove it before a deliberate
resume. Old campaign concurrency is frozen in its plan, not changed on resume.

### Native ARM64 images

The registry's prebuilt images can be AMD64-only. On this ARM64 host, rebuild
from each task's **original `environment/Dockerfile`** instead of enabling host
emulation or changing task/verifier files:

```bash
hc run --bg --name terminal-arm64-rebuild \
  'uv --project evals run --no-sync python evals/terminal_images.py --plan evals/logs/terminal-200-<stamp>/plan.json --output evals/logs/terminal-arm64'
```

Every build plus native-shell validation gets its own 300s cycle. The builder
uses only `environment/` as Docker's context (never `tests/` or `solution/`),
creates separate `ds-terminal-arm64:<environment-hash>` tags, and records image
IDs, source/config hashes, build logs, and failures in `images.json`. Re-running
with the same output directory reuses validated images and retries failures.
There is no fallback to an incompatible registry image or silent task omission.

```bash
# Verify the harness against a rebuilt image, without calling a model.
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python \
  evals/tests/terminal_sandbox_smoke.py --image-manifest evals/logs/terminal-arm64/images.json

# Start a NEW campaign, retaining the earlier incompatible-image failure logs.
hc run --bg --name terminal-200 \
  'uv --project evals run --no-sync python evals/terminal_campaign.py --terminal-images evals/logs/terminal-arm64/images.json'
```

`--terminal-images` is also available on `evals/run.py` for individual tasks.
It binds the exact validated local image ID, sets `linux/arm64` / no pulling,
and checks source hashes without editing cached upstream files. The campaign
freezes its own manifest copy; all selected tasks must have a ready image.
When only some images rebuilt successfully, explicitly add `--ready-images-only`
to the campaign command. It records the excluded task IDs and schedules the
requested number of trials across the ready subset (e.g. 200 trials over 83
tasks = two complete passes plus 34 third-pass trials). The results are labeled
as a subset, never full-suite coverage. `--continue-task-errors` permits a long
campaign to continue past individual recorded sample errors; these remain
unscored, and batch/process failures or an unavailable endpoint still stop it.
Rebuilds validate sandbox startup, **not** model quality or verifier parity on
architecture-sensitive tasks; those still require per-task evaluation.

Verification (no model or GPU allocation):

```bash
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python \
  -m unittest discover -s evals/tests -v
./scripts/run_test_cycle.sh --command uv --project evals run --no-sync python \
  evals/tests/terminal_sandbox_smoke.py
```

The Docker test uses a synthetic fixture to validate pass/fail rewards and
verifier isolation; its result is **not** a Terminal-Bench score. Inspect and
adapter upgrades were checked in an isolated environment, leaving ongoing
quality runs' shared virtualenv untouched. ACP is constrained below 1.0 because
Inspect 0.3.264 imports `acp.helpers`, removed in ACP 1.x.

### Local Responses regression checks

Use `just eval-vision` for the 32-turn, 80-image numbered-card conversation.
Each newly generated card has a distinct five-digit number. Only the pixels carry
its number and background color. Each turn appends the actual assistant answer,
including mistakes. `replay_hits` scores exact number, background, and ordered
pair separately, excluding controls. Swaps keep prompt text and shape fixed;
identical retries and independently salted calls deliberately use the same card.
The runner also compares tool results to direct inputs, cold histories to warm
histories, and the newest batch alone. Inputs include 1/8/16-bit PNG, RGBA,
CMYK JPEG, GIF, WebP and BMP, through 8192×8192 and a large uncompressed BMP.

```sh
./scripts/run_test_cycle.sh --command uv run --script evals/vision_torture.py --quick
./scripts/run_test_cycle.sh --command uv run --script evals/vision_torture.py --seed 413
./scripts/run_test_cycle.sh --command uv run --script evals/vision_torture.py --resume YYYYMMDD-HHMMSS
./scripts/run_test_cycle.sh --command uv run --script evals/additional_tools.py
```

`--resume` uses the timestamp under `evals/logs/vision-torture-*`. Wait for any
in-flight request to finish before resuming. Previously answered requests are
verified against their hashes, not re-sent; unanswered transport errors are
retained and keep the reliability check red. Elapsed time includes interruptions.
Use a new seed/run, not resume, for matched performance comparisons. The tool
check records synthetic calls without executing anything. All target port 8002.

### Pi streaming transcript and rejection tests

From the repo root, after `bun install --frozen-lockfile` in
`benchmarks/pi-coding-bench/`, run these independently under light load:

```sh
./scripts/run_test_cycle.sh --command bun benchmarks/pi-coding-bench/test-transcript.mjs
./scripts/run_test_cycle.sh --command bun benchmarks/pi-coding-bench/test-invalid-updates.mjs
```

The first uses the benchmark's pinned Pi AI Responses adapter against the
live model card. It checks the actual streamed text or tool name and argument
object, stop reason, unchanged earlier wire items and cache reads. It records
synthetic prompts, assistant outputs, server headroom and per-request seconds
under `evals/logs/pi-transcript-*`. Calls get synthetic results only. Named
prompt sections and tool removals are textual instructions emitted by Pi,
not server-side access control: the client must enforce tool permissions.
The second sends malformed updates Pi itself would not generate and expects
HTTP 400. It doesn't require any tokens to be generated.
