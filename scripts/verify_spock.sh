#!/usr/bin/env bash
# Run via ./scripts/run_test_cycle.sh --command scripts/verify_spock.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MAX_CYCLE_SECONDS:?run via scripts/run_test_cycle.sh --command}"
spock=target/spock/target/release/spock
export PATH="$PWD/target/z3/bin:$PATH"
out=$(mktemp -d results/spock-XXXXXXXX)
echo "Reports and counterexamples: $out"
{
    git -C target/spock rev-parse HEAD
    "$spock" --version
    z3 --version
} | tee "$out/versions.txt"

# --exact disables state-space reductions for comparison with everystate.
# No --gpu: even probing a CUDA context needs safe live headroom.
opts=(--json --no-cache --workers 4)
"$spock" check --exact "${opts[@]}" specs/spock >"$out/check.jsonl"
"$spock" prove --solver z3 --filter _induction "${opts[@]}" specs/spock >"$out/prove.jsonl"

# Check every TLA config is represented, including the negative controls.
for f in specs/*.cfg; do basename "$f" .cfg; done >"$out/configs.txt"
jq -es --rawfile configs "$out/configs.txt" '
    (map(.model)) as $models |
    ([$configs | split("\n")[] | select(length>0)] - $models == []) and
    ($models | unique | length == ($models | length)) and
    all(.passed and .unchecked == []) and
    all(.[] | select(.model | test("Broken|^Gb300Engine(Current|Deadlock)$|^broken_|^last_image_only$|^recycled_after_eviction$"));
        (.outcome.kind == "invariant" or .outcome.kind == "deadlock") and (.trace | length > 0))
' "$out/check.jsonl" >/dev/null
jq -es '
    (map(.model) | sort) == ["identity_induction", "replay_induction", "sharing_induction"] and
    all(.passed and .unchecked == [] and .outcome.kind == "proved" and
        .obligations > 0 and .proved == .obligations and .unknown == 0 and .failed == 0)
' "$out/prove.jsonl" >/dev/null
jq -sr 'group_by(.outcome.kind)[] | "check: \(length) \(.[0].outcome.kind)"' "$out/check.jsonl"
jq -r '"prove: \(.model) \(.proved)/\(.obligations)"' "$out/prove.jsonl"
