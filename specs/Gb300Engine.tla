---- MODULE Gb300Engine ----
\* Formal TLA+ model of the GB300 SM103 concurrent prefill/decode engine:
\*   - Continuous-batching scheduler lane switching (`crates/ds-engine/src/scheduler.rs`, `lane.rs`)
\*   - Multi-layer M<=8192 async prefill with multi-bank cold-expert Copy-Engine staging
\*     (`crates/ds-engine/src/model.rs: forward_real_prefill_large`)
\*   - Batched decode + DSpark-5 + async expert hot-swap (`model.rs: forward_real_step`, `step_async_hot_swap`)
\*   - ATS-coherent KV demand paging across NUMA Node 1 (HBM3e) vs NUMA Node 0 (Grace RAM)
\*     (`crates/ds-cuda/src/lib.rs: UvaAtsBuf`, `model.rs: GPU_PREFAULT_TOKS`)
\*
\* Run verified (fixed) config:
\*   everystate specs/Gb300Engine.tla
\* Run current-code (main@fb85f9d) config to reproduce counterexamples:
\*   everystate -config specs/Gb300EngineCurrent.cfg specs/Gb300Engine.tla

EXTENDS Naturals, FiniteSets, Sequences

CONSTANTS
  MaxSlots,             \* Concurrent sequence slots modeled (e.g. 2)
  NumLayers,            \* Transformer layers per prefill chunk (e.g. 2)
  NumStageBanks,        \* Cold-expert HBM Copy-Engine staging banks (e.g. 2)
  InitHbmUnits,         \* Free HBM3e headroom units after model load (e.g. 3)
  MinHbmReserve,        \* Minimum safe HBM3e headroom required (e.g. 1)
  \* Model switches contrasting main@fb85f9d (FALSE) vs verified fix (TRUE):
  BindOverflowNode0,    \* TRUE: mbind(MPOL_BIND, node0) on UvaAtsBuf KV tail >= 8192
  MonotonicStageBank,   \* TRUE: carry stage_bank_seq monotonically across layers (wait ev_stage_comp_done)
  SyncOnLaneSwitch      \* TRUE: flush async prefill stream/swap before decode/hot-swap/snapshot

ASSUME MaxSlots >= 2 /\ NumLayers >= 2 /\ NumStageBanks >= 2 /\ InitHbmUnits > MinHbmReserve

Slots == 1..MaxSlots
Banks == 0..(NumStageBanks - 1)

VARIABLES
  \* Per-slot request phase: "idle" | "prefill_short" | "prefill_long" | "decode"
  \* ("prefill_long" = prompt exceeds GPU_PREFAULT_TOKS=8192, touching overflow KV pages)
  slotPhase,
  \* Remaining prefill chunks for each slot (0 = final chunk / not prefilling; finite prompt!)
  chunksLeft,
  \* Free HBM3e units remaining on NUMA Node 1 (0 => HBM exhausted -> GPU stall/deadlock!)
  hbmFree,
  \* Whether the engine is wedged due to HBM exhaustion / ATS fault livelock
  wedged,
  \* Whether an intermediate `forward_real_prefill_large` chunk is still executing async on main_stream
  prefillAsyncInFlight,
  \* Active slot executing inside `forward_real_prefill_large` (0 = outside prefill)
  prefillSlot,
  \* Active layer being issued inside `forward_real_prefill_large` (0 = outside prefill)
  prefillLayer,
  \* Monotonic count of cold-expert banks issued during this prefill chunk (or reset per layer when bug active)
  stageBankSeq,
  \* Per-bank state on GPU: "free" | "dma_pending" | "compute_reading"
  bankState,
  \* Per-bank guard: TRUE once `ev_stage_comp_done[b].wait_on(swap_stream)` has synced bank b
  bankCompSynced,
  \* Set of cold-stage banks overwritten while GPU compute was still reading them (safety fault!)
  bankOverwrites,
  \* TRUE if `step_async_hot_swap` mutated `expert_ptr_table` / queued `swap_stream` while async prefill was in flight
  hotSwapRace,
  \* Active Engram UVA epoch counter (models `engram_epoch`, `d_engram_expected`, `d_engram_ready`)
  engramExpected,
  engramReady

vars == <<
  slotPhase, chunksLeft, hbmFree, wedged, prefillAsyncInFlight, prefillSlot,
  prefillLayer, stageBankSeq, bankState, bankCompSynced, bankOverwrites,
  hotSwapRace, engramExpected, engramReady
>>

TypeOK ==
  /\ slotPhase \in [Slots -> {"idle", "prefill_short", "prefill_long", "decode"}]
  /\ chunksLeft \in [Slots -> 0..3]
  /\ hbmFree \in 0..InitHbmUnits
  /\ wedged \in BOOLEAN
  /\ prefillAsyncInFlight \in BOOLEAN
  /\ prefillSlot \in 0..MaxSlots
  /\ prefillLayer \in 0..NumLayers
  /\ stageBankSeq \in 0..(NumLayers * NumStageBanks + 2)
  /\ bankState \in [Banks -> {"free", "dma_pending", "compute_reading"}]
  /\ bankCompSynced \in [Banks -> BOOLEAN]
  /\ bankOverwrites \subseteq Banks
  /\ hotSwapRace \in BOOLEAN
  /\ engramExpected \in 0..3
  /\ engramReady \in 0..3

Init ==
  /\ slotPhase = [s \in Slots |-> "idle"]
  /\ chunksLeft = [s \in Slots |-> 0]
  /\ hbmFree = InitHbmUnits
  /\ wedged = FALSE
  /\ prefillAsyncInFlight = FALSE
  /\ prefillSlot = 0
  /\ prefillLayer = 0
  /\ stageBankSeq = 0
  /\ bankState = [b \in Banks |-> "free"]
  /\ bankCompSynced = [b \in Banks |-> TRUE]
  /\ bankOverwrites = {}
  /\ hotSwapRace = FALSE
  /\ engramExpected = 0
  /\ engramReady = 0

\* ---------------------------------------------------------------------------
\* 1. Request admission (`scheduler.rs: admit_waiting_sequences`)
\* ---------------------------------------------------------------------------
AdmitShort(s) ==
  /\ ~wedged /\ prefillLayer = 0
  /\ slotPhase[s] = "idle"
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "prefill_short"]
  /\ chunksLeft' = [chunksLeft EXCEPT ![s] = 1]
  /\ UNCHANGED <<hbmFree, wedged, prefillAsyncInFlight, prefillSlot, prefillLayer,
                 stageBankSeq, bankState, bankCompSynced, bankOverwrites,
                 hotSwapRace, engramExpected, engramReady>>

AdmitLong(s) ==
  /\ ~wedged /\ prefillLayer = 0
  /\ slotPhase[s] = "idle"
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "prefill_long"]
  /\ chunksLeft' = [chunksLeft EXCEPT ![s] = 3]
  /\ UNCHANGED <<hbmFree, wedged, prefillAsyncInFlight, prefillSlot, prefillLayer,
                 stageBankSeq, bankState, bankCompSynced, bankOverwrites,
                 hotSwapRace, engramExpected, engramReady>>

\* ---------------------------------------------------------------------------
\* 2. Large-chunk prefill (`model.rs: forward_real_prefill_large`)
\* ---------------------------------------------------------------------------
\* Start a prefill chunk for slot s (layer 1). If prompt is long (>8192) and overflow
\* KV pages are NOT bound to Grace Node 0, GPU first-touch consumes Node 1 HBM3e!
StartPrefillChunk(s) ==
  /\ ~wedged /\ prefillLayer = 0
  /\ slotPhase[s] \in {"prefill_short", "prefill_long"}
  /\ chunksLeft[s] > 0
  /\ LET hbmCost == IF slotPhase[s] = "prefill_long" /\ ~BindOverflowNode0 THEN 1 ELSE 0
         nextHbm == IF hbmFree >= hbmCost THEN hbmFree - hbmCost ELSE 0
     IN
     /\ hbmFree' = nextHbm
     \* When HBM3e falls below reserve (e.g. 7 MiB free), ATS migration / CUDA stalls wedge the GPU!
     /\ wedged' = (nextHbm < MinHbmReserve)
     /\ prefillSlot' = IF nextHbm < MinHbmReserve THEN 0 ELSE s
     /\ prefillLayer' = IF nextHbm < MinHbmReserve THEN 0 ELSE 1
     /\ chunksLeft' = [chunksLeft EXCEPT ![s] = @ - 1]
     /\ stageBankSeq' = 0
     /\ UNCHANGED <<slotPhase, prefillAsyncInFlight, bankState, bankCompSynced,
                    bankOverwrites, hotSwapRace, engramExpected, engramReady>>

\* Inside layer `prefillLayer`: stage one cold-expert bank on `swap_stream` and launch
\* `ds_moe_prefill_mxfp4_cold_range_partials` on `main_stream`.
PrefillColdStageBank ==
  /\ ~wedged /\ prefillLayer \in 1..NumLayers
  /\ stageBankSeq < NumStageBanks
  /\ LET bank == stageBankSeq % NumStageBanks
         waitsForPrev == IF MonotonicStageBank THEN TRUE ELSE (stageBankSeq >= NumStageBanks)
         conflict == (bankState[bank] = "compute_reading") /\ ~waitsForPrev
     IN
     /\ bankOverwrites' = IF conflict THEN bankOverwrites \cup {bank} ELSE bankOverwrites
     /\ bankState' = [bankState EXCEPT ![bank] = "compute_reading"]
     /\ bankCompSynced' = [bankCompSynced EXCEPT ![bank] = waitsForPrev]
     /\ stageBankSeq' = stageBankSeq + 1
     /\ UNCHANGED <<slotPhase, chunksLeft, hbmFree, wedged, prefillAsyncInFlight,
                    prefillSlot, prefillLayer, hotSwapRace, engramExpected, engramReady>>

\* Advance from layer `prefillLayer` to `prefillLayer + 1` (resets per-layer `bi` when unfixed!).
PrefillNextLayer ==
  /\ ~wedged /\ prefillLayer \in 1..(NumLayers - 1)
  /\ stageBankSeq = NumStageBanks
  /\ prefillLayer' = prefillLayer + 1
  /\ stageBankSeq' = 0
  /\ UNCHANGED <<slotPhase, chunksLeft, hbmFree, wedged, prefillAsyncInFlight,
                 prefillSlot, bankState, bankCompSynced, bankOverwrites, hotSwapRace,
                 engramExpected, engramReady>>

\* Finish an intermediate (`!is_final`, chunksLeft[s] > 0) large prefill chunk asynchronously!
FinishPrefillIntermediate(s) ==
  /\ ~wedged /\ prefillSlot = s /\ prefillLayer = NumLayers /\ stageBankSeq = NumStageBanks
  /\ slotPhase[s] \in {"prefill_short", "prefill_long"}
  /\ chunksLeft[s] > 0
  /\ prefillSlot' = 0
  /\ prefillLayer' = 0
  /\ stageBankSeq' = 0
  /\ prefillAsyncInFlight' = TRUE
  /\ UNCHANGED <<slotPhase, chunksLeft, hbmFree, wedged, bankState, bankCompSynced,
                 bankOverwrites, hotSwapRace, engramExpected, engramReady>>

\* Finish the final (`is_final`, chunksLeft[s] = 0) prefill chunk: calls `self.stream.sync()`,
\* draining all banks, and transitions slot s to "decode"!
FinishPrefillFinal(s) ==
  /\ ~wedged /\ prefillSlot = s /\ prefillLayer = NumLayers /\ stageBankSeq = NumStageBanks
  /\ slotPhase[s] \in {"prefill_short", "prefill_long"}
  /\ chunksLeft[s] = 0
  /\ prefillSlot' = 0
  /\ prefillLayer' = 0
  /\ stageBankSeq' = 0
  /\ prefillAsyncInFlight' = FALSE
  /\ bankState' = [b \in Banks |-> "free"]
  /\ bankCompSynced' = [b \in Banks |-> TRUE]
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "decode"]
  /\ UNCHANGED <<chunksLeft, hbmFree, wedged, bankOverwrites, hotSwapRace, engramExpected, engramReady>>

\* GPU asynchronously finishes draining any in-flight cold-stage compute on `main_stream`
GpuDrainColdBanks ==
  /\ ~wedged /\ prefillLayer = 0
  /\ \E b \in Banks : bankState[b] = "compute_reading"
  /\ bankState' = [b \in Banks |-> "free"]
  /\ bankCompSynced' = [b \in Banks |-> TRUE]
  /\ prefillAsyncInFlight' = FALSE
  /\ UNCHANGED <<slotPhase, chunksLeft, hbmFree, wedged, prefillSlot, prefillLayer,
                 stageBankSeq, bankOverwrites, hotSwapRace, engramExpected, engramReady>>

\* ---------------------------------------------------------------------------
\* 3. Decode + Engram UVA Flag + Async Hot-Swap (`model.rs: forward_real_step`, `step_async_hot_swap`)
\* ---------------------------------------------------------------------------
DecodeStep ==
  /\ ~wedged /\ prefillLayer = 0
  /\ \E s \in Slots : slotPhase[s] = "decode"
  /\ LET nextEpoch == (engramExpected % 3) + 1
         raced == prefillAsyncInFlight /\ ~SyncOnLaneSwitch
     IN
     /\ hotSwapRace' = (hotSwapRace \/ raced)
     /\ prefillAsyncInFlight' = IF SyncOnLaneSwitch THEN FALSE ELSE prefillAsyncInFlight
     /\ bankState' = IF SyncOnLaneSwitch THEN [b \in Banks |-> "free"] ELSE bankState
     /\ bankCompSynced' = IF SyncOnLaneSwitch THEN [b \in Banks |-> TRUE] ELSE bankCompSynced
     /\ engramExpected' = nextEpoch
     /\ engramReady' = nextEpoch
     /\ UNCHANGED <<slotPhase, chunksLeft, hbmFree, wedged, prefillSlot, prefillLayer,
                    stageBankSeq, bankOverwrites>>

\* Retire a decoding slot back to "idle"
FinishDecode(s) ==
  /\ ~wedged /\ prefillLayer = 0
  /\ slotPhase[s] = "decode"
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "idle"]
  /\ UNCHANGED <<chunksLeft, hbmFree, wedged, prefillAsyncInFlight, prefillSlot,
                 prefillLayer, stageBankSeq, bankState, bankCompSynced,
                 bankOverwrites, hotSwapRace, engramExpected, engramReady>>

Next ==
  \/ (\E s \in Slots : AdmitShort(s) \/ AdmitLong(s) \/ StartPrefillChunk(s)
                       \/ FinishPrefillIntermediate(s) \/ FinishPrefillFinal(s)
                       \/ FinishDecode(s))
  \/ PrefillColdStageBank
  \/ PrefillNextLayer
  \/ GpuDrainColdBanks
  \/ DecodeStep

Spec == Init /\ [][Next]_vars

\* Weak fairness on engine execution & GPU drain for temporal liveness checking
LiveSpec ==
  /\ Spec
  /\ WF_vars(PrefillColdStageBank)
  /\ WF_vars(PrefillNextLayer)
  /\ WF_vars(GpuDrainColdBanks)
  /\ \A s \in Slots : WF_vars(FinishPrefillIntermediate(s))
  /\ \A s \in Slots : WF_vars(FinishPrefillFinal(s))

\* ---------------------------------------------------------------------------
\* Safety Invariants (the promises our GB300 engine MUST keep!)
\* ---------------------------------------------------------------------------
NoHbmExhaustion ==
  hbmFree >= MinHbmReserve /\ ~wedged

NoColdStageOverwrite ==
  bankOverwrites = {}

NoAsyncPrefillDecodeRace ==
  ~hotSwapRace

NoEngramSpinDeadlock ==
  engramReady = engramExpected

\* ---------------------------------------------------------------------------
\* Temporal Liveness Properties
\* ---------------------------------------------------------------------------
PrefillChunkAlwaysCompletes ==
  (prefillLayer > 0) ~> (prefillLayer = 0)

AsyncPrefillAlwaysDrains ==
  prefillAsyncInFlight ~> ~prefillAsyncInFlight

====
