#!/usr/bin/env bash
set -euo pipefail

# Exhaustively model-check all TLA+ state machines under specs/ using `everystate`,
# and confirm every broken-mutation config still fails with its expected exit code.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

if ! command -v everystate >/dev/null 2>&1; then
  echo "ERROR: everystate binary not found on PATH (install with: cargo install everystate)" >&2
  exit 127
fi

echo "=== everystate formal verification ($(everystate --version 2>/dev/null || echo 'everystate')) ==="

check_pass() {
  local label="$1"
  local cfg="$2"
  local spec="$3"
  local workers="${4:-auto}"
  local out rc
  set +e
  if [[ "$workers" == "1" ]]; then
    out="$(everystate -json -config "$cfg" "$spec" 2>&1)"
  else
    out="$(everystate -json -workers "$workers" -config "$cfg" "$spec" 2>&1)"
  fi
  rc=$?
  set -e
  local last_line
  last_line="$(printf '%s\n' "$out" | tail -n 1)"
  if (( rc != 0 )); then
    echo "FAIL [$label] expected exit 0, got $rc: $last_line" >&2
    exit 1
  fi
  local distinct depth
  distinct="$(printf '%s\n' "$last_line" | jq -r '.distinct // "?"')"
  depth="$(printf '%s\n' "$last_line" | jq -r '.depth // "?"')"
  printf "  PASS  %-26s distinct=%-6s depth=%s\n" "$label" "$distinct" "$depth"
}

check_expected_fail() {
  local label="$1"
  local cfg="$2"
  local spec="$3"
  local want_rc="$4"
  local want_status="$5"
  local out rc
  set +e
  out="$(everystate -json -config "$cfg" "$spec" 2>&1)"
  rc=$?
  set -e
  local last_line
  last_line="$(printf '%s\n' "$out" | tail -n 1)"
  local got_status got_name depth
  got_status="$(printf '%s\n' "$last_line" | jq -r '.status // "?"')"
  got_name="$(printf '%s\n' "$last_line" | jq -r '.name // "-"' )"
  depth="$(printf '%s\n' "$last_line" | jq -r '.depth // "?"')"
  if (( rc != want_rc )) || [[ "$got_status" != "$want_status" ]]; then
    echo "FAIL [$label] expected rc=$want_rc status=$want_status, got rc=$rc status=$got_status ($last_line)" >&2
    exit 1
  fi
  printf "  CAUGHT %-25s status=%-9s prop=%-22s depth=%s\n" "$label" "$got_status" "$got_name" "$depth"
}

# 1. Fixed designs must pass safety, deadlock-freedom, and temporal liveness.
check_pass "Gb300Engine (3-slot)"     specs/Gb300Engine.cfg         specs/Gb300Engine.tla   auto
check_pass "Gb300Engine (liveness)"   specs/Gb300EngineLiveness.cfg specs/Gb300Engine.tla   1
check_pass "SchedulerLane (3-slot)"   specs/SchedulerLane.cfg       specs/SchedulerLane.tla auto
check_pass "ResponsesSse"             specs/ResponsesSse.cfg        specs/ResponsesSse.tla  auto
check_pass "StreamPrinter"            specs/StreamPrinter.cfg          specs/StreamPrinter.tla       auto
check_pass "PrefixCacheThinking"      specs/PrefixCacheThinking.cfg    specs/PrefixCacheThinking.tla auto
check_pass "ChatCompletionsSse"       specs/ChatCompletionsSse.cfg     specs/ChatCompletionsSse.tla  auto
check_pass "HttpApiSurface"           specs/HttpApiSurface.cfg         specs/HttpApiSurface.tla      auto
check_pass "HttpApiSurface (liveness)" specs/HttpApiSurfaceLiveness.cfg specs/HttpApiSurface.tla     1
check_pass "KvCachePool"              specs/KvCachePool.cfg            specs/KvCachePool.tla         auto
check_pass "ExpertHotSwap"            specs/ExpertHotSwap.cfg          specs/ExpertHotSwap.tla       auto
check_pass "ExpertHotSwap (liveness)" specs/ExpertHotSwapLiveness.cfg  specs/ExpertHotSwap.tla       1
check_pass "DsmlParser"               specs/DsmlParser.cfg             specs/DsmlParser.tla          auto
check_pass "IdleWarmup"               specs/IdleWarmup.cfg             specs/IdleWarmup.tla          auto
check_pass "IdleWarmup (liveness)"    specs/IdleWarmupLiveness.cfg     specs/IdleWarmup.tla          1
check_pass "DecisionEndpoint"         specs/DecisionEndpoint.cfg       specs/DecisionEndpoint.tla    auto
check_pass "DecisionEndpoint (live)"  specs/DecisionEndpointLiveness.cfg specs/DecisionEndpoint.tla  1
check_pass "D1Sidecar"                specs/D1Sidecar.cfg              specs/D1Sidecar.tla           auto
check_pass "D1Sidecar (liveness)"     specs/D1SidecarLiveness.cfg      specs/D1Sidecar.tla           1
check_pass "RtxSidecarMux"            specs/RtxSidecarMux.cfg          specs/RtxSidecarMux.tla       auto
check_pass "RtxSidecarMux (liveness)" specs/RtxSidecarMuxLiveness.cfg  specs/RtxSidecarMux.tla       1
check_pass "VisionCache"              specs/VisionCache.cfg            specs/VisionCache.tla         auto
check_pass "Discovery"                specs/Discovery.cfg              specs/Discovery.tla           auto
check_pass "ImageReplay"              specs/ImageReplay.cfg            specs/ImageReplay.tla         auto
check_pass "StructuredOutput"         specs/StructuredOutput.cfg       specs/StructuredOutput.tla    auto
check_pass "PrefixCoalesceEvict"      specs/PrefixCoalesceEvict.cfg    specs/PrefixCoalesceEvict.tla auto

# 2. Broken-mutation configs must keep catching their exact real-world bugs.
check_expected_fail "Gb300EngineDeadlock"            specs/Gb300EngineDeadlock.cfg            specs/Gb300Engine.tla         11 deadlock
check_expected_fail "Gb300EngineCurrent"             specs/Gb300EngineCurrent.cfg             specs/Gb300Engine.tla         12 invariant
check_expected_fail "SchedulerLaneBroken"            specs/SchedulerLaneBroken.cfg            specs/SchedulerLane.tla       12 invariant
check_expected_fail "SchedulerLaneBrokenDebt"        specs/SchedulerLaneBrokenDebt.cfg        specs/SchedulerLane.tla       12 invariant
check_expected_fail "ResponsesSseBroken"             specs/ResponsesSseBroken.cfg             specs/ResponsesSse.tla        12 invariant
check_expected_fail "StreamPrinterBroken"            specs/StreamPrinterBroken.cfg            specs/StreamPrinter.tla       12 invariant
check_expected_fail "PrefixCacheThinkingBrokenSnap"  specs/PrefixCacheThinkingBrokenSnap.cfg  specs/PrefixCacheThinking.tla 12 invariant
check_expected_fail "PrefixCacheThinkingBrokenEvict" specs/PrefixCacheThinkingBrokenEvict.cfg specs/PrefixCacheThinking.tla 12 invariant
check_expected_fail "ChatCompletionsSseBroken"       specs/ChatCompletionsSseBroken.cfg       specs/ChatCompletionsSse.tla  12 invariant
check_expected_fail "HttpApiSurfaceBrokenReload"     specs/HttpApiSurfaceBrokenReload.cfg     specs/HttpApiSurface.tla      12 invariant
check_expected_fail "HttpApiSurfaceBrokenValidation" specs/HttpApiSurfaceBrokenValidation.cfg specs/HttpApiSurface.tla      12 invariant
check_expected_fail "KvCachePoolBrokenEvictPinned"   specs/KvCachePoolBrokenEvictPinned.cfg   specs/KvCachePool.tla         12 invariant
check_expected_fail "KvCachePoolBrokenStaleHash"     specs/KvCachePoolBrokenStaleHash.cfg     specs/KvCachePool.tla         12 invariant
check_expected_fail "ExpertHotSwapBrokenPatchOrder"  specs/ExpertHotSwapBrokenPatchOrder.cfg  specs/ExpertHotSwap.tla       12 invariant
check_expected_fail "ExpertHotSwapBrokenNoLazyBack"  specs/ExpertHotSwapBrokenNoLazyBack.cfg  specs/ExpertHotSwap.tla       12 invariant
check_expected_fail "DsmlParserBrokenEof"            specs/DsmlParserBrokenEof.cfg            specs/DsmlParser.tla          12 invariant
check_expected_fail "IdleWarmupBrokenNoPreempt"      specs/IdleWarmupBrokenNoPreempt.cfg      specs/IdleWarmup.tla          12 invariant
check_expected_fail "IdleWarmupBrokenDirtySlot0"     specs/IdleWarmupBrokenDirtySlot0.cfg     specs/IdleWarmup.tla          12 invariant
check_expected_fail "DecisionEndpointBrokenVal"      specs/DecisionEndpointBrokenValidation.cfg specs/DecisionEndpoint.tla    12 invariant
check_expected_fail "DecisionEndpointBrokenCap"      specs/DecisionEndpointBrokenCapacity.cfg   specs/DecisionEndpoint.tla    12 invariant
check_expected_fail "D1SidecarBrokenGpuMix"          specs/D1SidecarBrokenGpuMix.cfg            specs/D1Sidecar.tla           12 invariant
check_expected_fail "D1SidecarBrokenUnloadBusy"      specs/D1SidecarBrokenUnloadBusy.cfg        specs/D1Sidecar.tla           12 invariant
check_expected_fail "RtxSidecarMuxBrokenOom"         specs/RtxSidecarMuxBrokenOom.cfg           specs/RtxSidecarMux.tla       12 invariant
check_expected_fail "RtxSidecarMuxBrokenKillBusy"    specs/RtxSidecarMuxBrokenKillBusy.cfg      specs/RtxSidecarMux.tla       12 invariant
check_expected_fail "RtxSidecarMuxBrokenGpuMix"      specs/RtxSidecarMuxBrokenGpuMix.cfg        specs/RtxSidecarMux.tla       12 invariant
check_expected_fail "VisionCacheBrokenCap"           specs/VisionCacheBrokenCap.cfg             specs/VisionCache.tla         12 invariant
check_expected_fail "VisionCacheBrokenArena"         specs/VisionCacheBrokenArena.cfg           specs/VisionCache.tla         12 invariant
for bug in Mid Tools Search Validation Prefix Image Sidecar; do
  check_expected_fail "DiscoveryBroken$bug" "specs/DiscoveryBroken$bug.cfg" specs/Discovery.tla 12 invariant
done
check_expected_fail "ImageReplayBrokenTool"          specs/ImageReplayBrokenTool.cfg           specs/ImageReplay.tla         12 invariant
check_expected_fail "ImageReplayBrokenPixels"        specs/ImageReplayBrokenPixels.cfg         specs/ImageReplay.tla         12 invariant
check_expected_fail "StructuredOutputBroken"         specs/StructuredOutputBroken.cfg           specs/StructuredOutput.tla    12 invariant
check_expected_fail "PrefixCoalesceBrokenUserBranch" specs/PrefixCoalesceEvictBrokenUserBranch.cfg specs/PrefixCoalesceEvict.tla 12 invariant
check_expected_fail "PrefixCoalesceBrokenCycle"      specs/PrefixCoalesceEvictBrokenCycle.cfg   specs/PrefixCoalesceEvict.tla 12 invariant

echo "=== All 26 specs (19 modules + 7 liveness) + 39 mutation checks verified ==="
