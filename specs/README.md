# Formal State-Machine Specs (`everystate` / TLA+)

This directory holds executable TLA+ specifications verified with
[`everystate`](https://github.com/mattzcarey/everystate) (`cargo install everystate`),
covering the core concurrent GPU, scheduling, streaming-API, and CLI state machines.

## Quick Run

```bash
# Exhaustively verify all 4 specs + liveness + 5 bug-catching mutations (< 1s):
./scripts/verify_specs.sh
# or via Just:
just verify-specs

# Run Rust trace-conformance tests (`everystate conform` inside `cargo test`):
just test-conform
```

## Specs & Code Mapping

| Spec | Rust implementation | Promises verified | Broken-mutation check |
| --- | --- | --- | --- |
| `Gb300Engine.tla` | `crates/ds-cuda/src/lib.rs` (`UvaAtsBuf::bind_range_node0`), `crates/ds-engine/src/model.rs` (`forward_real_prefill_large`, `flush_async_prefill`, `stage_bank_cursor`/`stage_bank_used`) | `NoHbmExhaustion`, `NoColdStageOverwrite`, `NoAsyncPrefillDecodeRace`, `NoEngramSpinDeadlock`, deadlock-freedom (29,120 states at 3 slots × 3 layers), plus `PrefillChunkAlwaysCompletes` & `AsyncPrefillAlwaysDrains` liveness | `Gb300EngineDeadlock.cfg` (exit 11 deadlock: ATS overflow draining Node 1 HBM3e), `Gb300EngineCurrent.cfg` (exit 12: cross-layer `bi=0` cold-stage bank clobber) |
| `SchedulerLane.tla` | `crates/ds-engine/src/lane.rs`, `crates/ds-engine/src/scheduler.rs`, `crates/ds-engine/src/kv_block.rs` | `KvAccountingExact`, `NoDecodeStarvation`, `DsparkSyncSoundness`, `CleanIdleSlots`, deadlock-freedom | `SchedulerLaneBroken.cfg` (exit 12: KV reservation leak on abort) |
| `ResponsesSse.tla` | `crates/ds-server/src/sse_fsm.rs`, `crates/ds-server/src/lib.rs` (`stream_responses_sse`) | `SingleOpenItem`, `NoEmitAfterTerminal`, `AllItemsClosedOnTerminal`, `IndexAccounting`, exact wire `seqNum`, deadlock-freedom | `ResponsesSseBroken.cfg` (exit 12: legacy dual-open reasoning + message item bug) |
| `StreamPrinter.tla` | `crates/ds-cli/src/ui.rs` (`printer_fsm`, `StreamPrinter`) | `NoFormatViolation`, `NoRailOpenDuringAnswerOrFinish`, `HiddenThinkingNeverOpensRail`, deadlock-freedom | `StreamPrinterBroken.cfg` (exit 12: legacy `think_started` blocking second thinking rail) |
| `PrefixCacheThinking.tla` | `crates/ds-frontend/src/template.rs` (`format_deepseek_v41_prompt`), `crates/ds-engine/src/scheduler.rs` (`save_prefix_snapshot`), `crates/ds-engine/src/model.rs` (`restore_prefix_snapshot`) | `CachedPrefixExactMatch`, `EvenAlignedPartialRestore`, `NeverMissPriorPromptOnNextTurn`, `ToolContinuationHitsPostDecode`, `PreThinkSnapStopsBeforeThink`, deadlock-freedom | `PrefixCacheThinkingBrokenSnap.cfg` (exit 12: caching `<think>` at `plen` instead of `plen - 1`), `PrefixCacheThinkingBrokenEvict.cfg` (exit 12: overwriting pre-`<think>` snapshot with post-decode snapshot loses odd-boundary hit on Turn 3) |
| `ChatCompletionsSse.tla` | `crates/ds-server/src/chat.rs` (`stream_chat_completion_sse`, `StopSequenceMatcher`) | `RoleChunkFirst`, `FinishReasonSound`, `UsageChunkContract`, `DoneOnlyAfterTerminalFinish`, `EngineRxClosedAtTerminal`, deadlock-freedom | `ChatCompletionsSseBroken.cfg` (exit 12: emitting usage chunk when `include_usage = FALSE`) |
| `HttpApiSurface.tla` | `crates/ds-server/src/{lib,chat,bootstrap}.rs` (all 9 routes, admission validation, HTTP metrics middleware, `SIGHUP` graceful drain) | `HttpMetricsExactAccounting`, `InFlightBoundedAndClean`, `InvalidRequestNeverEntersEngine`, `UsageBoundsExact`, `GracefulReloadNeverDropsActiveStream`, plus `DrainingAlwaysCompletesReload` liveness | `HttpApiSurfaceBrokenReload.cfg` (exit 12: forced `SIGHUP` exec while `inFlight > 0`), `HttpApiSurfaceBrokenValidation.cfg` (exit 12: admitting invalid request to engine) |
| `KvCachePool.tla` | `crates/ds-engine/src/{kv_block,kv_cache}.rs` (`PagedKvAllocator`, `IntrusiveFreeList`) | `NeverEvictPinned`, `FreeListUnique`, `FreeListMatchesZeroRef`, `BlockConservation`, `SeqRefCountsExact`, `HashIndexExact`, deadlock-freedom | `KvCachePoolBrokenEvictPinned.cfg` (exit 12: evicting a `refCount > 0` pinned block), `KvCachePoolBrokenStaleHash.cfg` (exit 12: leaving stale prefix hash in `hashIndex` after LRU recycle) |
| `ExpertHotSwap.tla` | `crates/ds-engine/src/model.rs` (`step_async_hot_swap`, `commit_completed_hot_swaps`, `ds_patch_expert_tables`, lazy spare UVA packing) | `EveryExpertAlwaysValidPtr`, `EvictedExpertAlwaysBackedInUva`, `SpareUvaSlotsNeverOverflow`, `HbmMaskMatchesTable`, `WarmupNeverSwaps`, plus `PendingSwapAlwaysCommits` liveness | `ExpertHotSwapBrokenPatchOrder.cfg` (exit 12: starting H2D DMA before patching evicted expert to UVA), `ExpertHotSwapBrokenNoLazyBack.cfg` (exit 12: evicting unbacked hot expert without lazy UVA pack) |
| `DsmlParser.tla` | `crates/ds-frontend/src/parser.rs` (`DeepSeekV41OutputParser`) | `ReasoningClosedBeforeTextOrTool`, `ChatModeNeverEmitsReasoning`, `NoDroppedInvokeAtEof`, `CleanTerminalBuffer`, deadlock-freedom | `DsmlParserBrokenEof.cfg` (exit 12: dropping final `<｜DSML｜ invoke>` at EOF without `</｜DSML｜ calls>`) |
| `IdleWarmup.tla` | `crates/ds-engine/src/{scheduler,model}.rs` (`idle_warmup_queue`, `warmup_next_idle_task`, `in_warmup`) | `RequestPreemptsWarmup`, `Slot0CleanBeforeServe`, `WarmupQueueBounded`, plus `AllRequestsAlwaysComplete` & `WarmupDrainsWhenIdle` liveness | `IdleWarmupBrokenNoPreempt.cfg` (exit 12: running warmup ahead of waiting requests), `IdleWarmupBrokenDirtySlot0.cfg` (exit 12: serving real request with dirty warmup slot 0) |
| `DecisionEndpoint.tla` | `crates/d1-decision/src/server.rs` (`ds-d1` `/v1/decisions` admission & bounded concurrency) | `InvalidNeverAdmitted`, `InFlightBounded`, plus liveness | `DecisionEndpointBrokenValidation.cfg`, `DecisionEndpointBrokenCapacity.cfg` |
| `D1Sidecar.tla` | `crates/ds-server/src/d1_proxy.rs` + `crates/d1-decision/src/server.rs` (lazy RTX PRO 2000 sidecar spawn, GPU isolation, 15m idle VRAM unload) | `ZeroVramUntilDemand`, `StrictGpuIsolation`, `IdleUnloadOnlyWhenQuiescent`, `VramMatchesSidecarState`, plus `RequestAlwaysCompletes` & `IdleEventuallyUnloadsVram` liveness | `D1SidecarBrokenGpuMix.cfg` (exit 12: inheriting GB300 ATS modality), `D1SidecarBrokenUnloadBusy.cfg` (exit 12: idle-exiting while `inFlight > 0`) |
| `RtxSidecarMux.tla` | `crates/ds-server/src/d1_proxy.rs` (`RtxSidecarMux` mutually-exclusive `ds-d1` ↔ `ds-embed` sidecar swap on 16 GiB RTX PRO 2000) | `MutualExclusionNoOom`, `SwapDrainsBeforeUnload`, `ZeroVramUntilDemand`, `StrictGpuIsolation`, plus `AllDecisionReqsComplete`, `AllEmbedReqsComplete`, `IdleEventuallyUnloadsBoth` liveness | `RtxSidecarMuxBrokenOom.cfg`, `RtxSidecarMuxBrokenKillBusy.cfg`, `RtxSidecarMuxBrokenGpuMix.cfg` |
| `TerminalPrefill.tla` | `crates/ds-engine/src/model/{mod,dspark,prefill,prefix_cache}.rs` (`CedWindowShape`, `SlotRingCoverage`, `SnapRingCoverage`, `forward_real_prefill_large`, `dspark_seed_kv`, `save_prefix_snapshot`, `restore_prefix_snapshot`) | `NoStaleFinalLogit`, `NoStaleTailRing`, `PrefixSnapshotWindowComplete`, `NoAliasedTailRingRead`, `NoStaleMtpRestore`, deadlock-freedom | `TerminalPrefillBrokenGuard.cfg` (exit 12: `ec0d7dc` `guard = WINDOW_RING_CAP` stale `window_kv[21..39]` read), `TerminalPrefillBrokenBlocks.cfg` (exit 12: capturing contaminated `WindowBlock`s after an encoder-only skip), `TerminalPrefillBrokenRingAlias.cfg` (exit 12: tail-ring restore -> short continuation -> save aliasing ancestor future KV), `TerminalPrefillBrokenMtpGap.cfg` (exit 12: mid-prefill peer arrival restoring unseeded DSpark MTP window) |

## Trace Conformance (`everystate conform`)

Every protocol state machine has a live Rust trace-conformance test (`just test-conform`)
checking emitted JSONL traces directly against its `.tla` spec using `everystate conform`:

- `ds-frontend`: `template::tests::everystate_conform_prefix_cache_thinking_trace` → `specs/PrefixCacheThinking.tla`
- `ds-frontend`: `parser::tests::everystate_conform_dsml_parser_trace` → `specs/DsmlParser.tla`
- `ds-engine`: `lane::tests::everystate_conform_scheduler_lane_trace` → `specs/SchedulerLane.tla`
- `ds-engine`: `kv_cache::tests::everystate_conform_kv_cache_pool_trace` → `specs/KvCachePool.tla`
- `ds-engine`: `scheduler::tests::everystate_conform_expert_hot_swap_trace` → `specs/ExpertHotSwap.tla`
- `ds-engine`: `scheduler::tests::everystate_conform_idle_warmup_trace` → `specs/IdleWarmup.tla`
- `ds-engine`: `model::tests::everystate_conform_terminal_prefill_trace` → `specs/TerminalPrefill.tla`
- `ds-server`: `sse_fsm::tests::everystate_conform_responses_sse_trace` → `specs/ResponsesSse.tla`
- `ds-server`: `tests::everystate_conform_chat_completions_sse_trace` → `specs/ChatCompletionsSse.tla`
- `ds-server`: `tests::everystate_conform_http_api_surface_trace` → `specs/HttpApiSurface.tla`
- `ds-server`: `d1_proxy::tests::everystate_conform_rtx_sidecar_mux_trace` → `specs/RtxSidecarMux.tla`
- `ds-cli`: `ui::printer_fsm_tests::everystate_conform_stream_printer_trace` → `specs/StreamPrinter.tla`

## Bounds & Scope

Exhaustive verification covers finite small-model bounds (2–3 slots, 2–3 layers, 2 staging
banks, 4–6 KV blocks, up to 4 SSE output items per stream). Model checking proves design-level
interleaving safety and liveness within those bounds; numerical kernel parity and full-scale
GPU behavior are still gated separately by `./scripts/run_test_cycle.sh` and `evals/`.
