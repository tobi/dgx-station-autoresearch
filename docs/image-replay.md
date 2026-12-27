# Image replay: cache boundary and regression evidence

## Safety argument for the serving path

Assume one engine lifetime, causally masked prefill, and correctly ordered, non-overlapping
image spans. A request's model token IDs are unchanged. Image identity is additional
metadata, **not** an alternative embedding, `cache_salt`, or synthetic vocabulary token.

* `collect_image_urls` and the segmented formatter visit message and tool parts in
  conversation order. A real image produces one special token; literal marker text
  does not. `expand_images` checks the count before decoding and assigns each prepared
  tensor the start of its expanded span. Decode errors reject the request.
* In `ImageInterner`, zero denotes no prior image. A new nonzero serial is assigned
  under one engine-local lock, with checked increment. A serial can be returned again
  only for the same parent serial **and** equal `PreparedImage`, including position,
  BF16 patches, dimensions and row mapping. By induction on the parent chain, equal
  serials imply equal ordered image histories. The converse need not hold after
  eviction. Eviction never recycles a serial, and a failed increment rejects the job.
  Entries are bounded to 64; later images get fresh IDs and still execute normally.
* For a prefix `[0, n)`, take exactly the spans with `start < n`. If two lists
  diverge, their common prefix must stop at or before the earlier divergent start.
  This is conservative even if `n` cuts through an image: any patch may influence
  any visual embedding. An image appended at `n` cannot alter a causal state before
  `n`. `PrefixView` intersects this bound with the ordinary token and salt checks.
  Rounding down a partial restore or replaying a shorter tail preserves the bound.
* Snapshot metadata, including in-flight saves, carries the covered identities.
  Peer upgrades and coalescing compare image-aware prefixes. Each complete paged
  block also checks the exact cumulative serial at its end, not just its hash.
  The vision embedding LRU compares full encoder inputs but ignores prompt position;
  the returned span always uses the requesting position.

This argument concerns *image* equivalence. It assumes the existing text-token
cache and model computations are correct. It is not a numerical proof of the CUDA
kernels, an assertion that the model always answers correctly, or a claim that
finite model checking verifies arbitrary Rust execution.

## December 27 baseline (PST, before deployment)

Running process `/proc/148591/exe` SHA-256 at inspection:
`34d9ade0987fcfdf958f016199916eb6817fe02784b273d593ce7351f1480b98`.
The shared GB300 was serving other traffic. The baseline used one sequential
client on port 8002, temperature zero, reasoning off, max 64 output tokens.
Local evidence: `evals/logs/vision-torture-20261227-122935/requests.jsonl`,
`summary.json` and `replay-summary.json` in the same directory. This initial
fixture used a repeated color-list question and replayed actual answers, including
mistakes. Subsequent fixture revisions are not matched performance comparisons.

* Red then blue with the same text: 229/230 tokens reused, **red** returned for
  blue. The same blue under a fresh salt returned **blue**, with 0 reused.
* Two images as a tool output: 83 input tokens, response reported no images.
  Direct input: 414 tokens, but only the last color returned. Token count and
  semantic correctness are separate signals.
* All 32 accumulating turns returned HTTP 200. Only 1/32 matched the complete
  ordered color list. The last 31 answers were `black`; previous-answer feedback,
  image quality and other serving issues have not been ruled out.
* The last turn carried 80 images, including an 8192×8192 RGB PNG; it took 39.92 s
  client wall time. The compressed JSON request was 863,622 bytes, not a test of
  the 64 MiB HTTP limit. Five formats and ten format/mode combinations were used.
* All 40 requests including controls: 127 output tokens in 132.76 s (0.96 output
  tokens/s per stream and aggregate at C=1, including preparation and headroom
  checks). Peak sampled KV usage 6.98% during replay. This is not decode throughput.

## Acceptance and remaining gates

The pre-fix mock HTTP test reused 240/247 tokens on a tool image replacement
(`results/cycle-20261227-122600.json`). After the fix, `just test` via the cycle
wrapper passed 201 tests, Clippy, 25 TLA+ configurations and 32 expected broken
mutations (`results/cycle-20261227-123101.json`). The Rust `ImageReplay` trace
uses real HTTP and decoding with a mock engine, **not** real model inference.

## Operator-authorized deployment and smoke test

Restarted only `ds-serve.service` after building `ds-cli` in locked release mode.
The running executable matched SHA-256
`e50a540a3163caf8d80335618c47035daa4a48b363537a7dcea593e35c96ed86`.
Rollback copy and hashes: `results/deploy-image-20261227/`. No change to the unit,
model, GPU state or settings. Health reported `Gb300Full`, vision enabled and no
degradations. The first smoke client timed out after 25 s during concurrent
long prefills. A fresh run with a 90 s timeout passed all six requests
(`results/deploy-image-20261227/smoke-2.jsonl`, `results/cycle-20261227-123702.json`):

- Direct red → blue: both correct, 0/230 tokens reused on the change; blue repeat
  correct with 229/230 reused. A cold blue control agreed.
- Mixed text/image tool result red → blue: both correct, 80/270 tokens reused on
  the change (text prefix only).

Spock 0.20.0 with Z3 verified 93 induction obligations on the image models
(`results/spock-aR7HCBNY/`, `specs/spock/README.md`). This is not a proof of
model quality or Rust refinement. The revised 32-turn torture session, numerical
reference, full-context and matched concurrent throughput/latency comparisons
remain unverified on the patched GPU process. Do not extrapolate from smoke latency.

## Follow-up: deployed discovery and incremental tools

On the same service, build `c2194b0b0c5a2290cd4f9c4dafcaba39b7d3f82336b4209657eec34a0824bc24`
passed the direct Responses run in `evals/logs/additional-tools-20261227-125512/`:
initial tool, late addition, retained tool, replacement argument, and a tool-result
image followed by a new color-reporting function. A conflicting top-level tool
was rejected. This checks actual names/arguments, not merely admission.

Pi AI 1.7.0 streaming exposed a harder case. Baseline transcript
`pi-transcript-2f2bc716-8c6f-4040-9013-1e9109b14b6c` passed 16/17. After
replacing the book schema and removing and re-adding the station tool, the
model incorrectly returned `UNAVAILABLE` for a book. Raw replays with 0 and
2,039 cached tokens both failed, as did low reasoning effort. Appending an
explicit reminder after each incremental DSML block restored the correct
`store_book` call with `accession=X174` in the isolated replay. This preserves
prior turns and does not re-advertise removed schemas. The output still depends
on model interpretation. Clients must check tool availability and arguments.

The 32-turn numbered image run `vision-torture-20261227-124525` recorded all
36 cards in the first 20 turns correctly. Transport timeouts on turn 21 under
concurrent large prefills prevent a full-run pass. The service was reloaded
between attempts. Do not use these sessions for throughput comparisons.
