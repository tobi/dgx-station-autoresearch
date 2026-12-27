# Spock checks and image-prefix induction

These models supplement, not replace, `specs/*.tla`, the everystate gate and Rust
conformance tests. Each `.cfg` has a model with exactly the config's basename.
Negative controls require **the named invariant** (or `Gb300EngineDeadlock`'s
deadlock), not just a failing process. `scripts/verify_spock.sh` runs CPU-only,
keeps the full counterexample traces under a fresh `results/spock-*/`, and fails
on missing configs, unknown or unchecked proof obligations, or unexpected results.

## Reproduce from the repo root

Local source build of [leostera/spock](https://github.com/leostera/spock),
`main` at `e36c6b812069555e114d927169bf0480fa05afea` (2026-12-27, reports
0.20.0, newer than release tag `v0.20.0` at `6cc80270540314da3c9a4bfe6f91e352dd54cab2`).
No global Spock or Z3 install. Use the already installed stable Rust (1.101.0 here) explicitly
to avoid rustup syncing the source tree's floating `stable` channel.

```bash
mkdir -p target
git init target/spock
git -C target/spock fetch --depth 1 https://github.com/leostera/spock e36c6b812069555e114d927169bf0480fa05afea
git -C target/spock checkout --detach FETCH_HEAD
(cd target/spock && CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
    CARGO_PROFILE_RELEASE_OPT_LEVEL=2 cargo +stable build --release --locked -p spock-cli)
uv venv target/z3
uv pip install --python target/z3/bin/python z3-solver==5.5.0.0
./scripts/run_test_cycle.sh --command scripts/verify_spock.sh
```

The first migration used `spock migrate` (v0.20.0 release) per config,
merged shared actions and properties, and kept the TLA+ bounds. Manual fixes:
`ImageReplay` uses one role enum; `KvCachePool` builds an ordered free list,
not a map; `PrefixCacheThinking` concatenates variable-length sequences, not
fixed-arity tuples. The migrator dropped four `RtxSidecarMux` fairness clauses;
without them the liveness checker found a pending request stuttering forever.
Restored all five weakly fair actions per kind. Do not blindly regenerate.

## Evidence and scope

* `check --exact --no-cache`: all **26** passing configs (19 safety models and
  seven liveness variants) match everystate 0.4.3's distinct-state counts and
  depths. All **39** broken configs trigger their expected failures. This is
  exhaustive for those finite instances, **not** a translation equivalence proof.
* Additional models: a 99-state sharing instance, a safety-only replay copy,
  two symbolic models automatically proved by Spock, and ten new fault models.
  Overall check output: 28 ok, 2 proved, 48 expected invariant violations and
  1 expected deadlock. The replay copy disables deadlock checking only for
  induction; the original `ImageReplay` model still checks deadlock.
* `prove --solver z3`: **93/93** safety obligations discharged by induction,
  with no unknowns or unchecked obligations. No induction claim about liveness.

| Model | Obligations | Claim within the abstraction |
| --- | ---: | --- |
| `replay_induction` | 9 | Fixed source (user or tool), two same-length images, immediate repeats hit, swaps do not, expanded content preserved. |
| `identity_induction` | 38 | A single interner entry versus one retained KV key: a nonzero serial never aliases a different (parent serial, prepared image) pair, even across eviction. Other allocations can advance the serial. Arbitrary serial budget and image alphabet; exhaustion rejects new allocations. |
| `sharing_induction` | 46 | For arbitrary ordered positive boundaries and image alphabet, a live producer or saved snapshot reuses no token after a changed image starts, and stops only if the next available token is unsafe. A tool image can be appended, omitted or replaced. |

The last model fixes one same-salt text prefix, a user span, and an optional
tool span. The candidate cut is exclusive, before block-alignment or strict
last-token policy. A cut **inside** an image depends on the whole image. With
`[1,3)` and `[3,5)` the cached tokens-only mutant reuses through cut 2 for
user 1 → 2; the unordered mutant accepts `[1,2]` → `[2,1]` through cut 5.
Other controls drop either source, compare only completed spans or only the
first image, incorrectly invalidate an earlier cut on append, bypass checks
for a live peer, recycle an evicted serial, or forget the parent identity.

Prepared-image equality (including start) is an input abstraction. The models
are separate, not a machine-checked refinement of the multi-entry LRU, Rust,
CUDA, or template parser. Identity eviction may legitimately turn a repeat into
a miss. The sharing model assumes stable identities and models the content cap,
not scheduler interleavings beyond one producer and one consuming action.
No model weights, numerical outputs, context lengths, throughput, GPU timing or
GPU acceleration validated. Spock's `--gpu` targets explicit search, not Z3;
there was insufficient safe GB300 headroom and no device run was attempted.
