---- MODULE SchedulerLane ----
\* Formal TLA+ model of the continuous-batching scheduler & lane/KV/DSpark state machine
\* (`crates/ds-engine/src/lane.rs` + `crates/ds-engine/src/scheduler.rs`).
\*
\* Verifies:
\*   1. Exact KV block conservation & decode-reservation safety across admit/decode/finish/abort
\*   2. Bounded prefill fairness & elapsed-time decode-debt repayment (heavy prefill chunks
\*      repay proportional decode time before the next prefill chunk runs)
\*   3. DSpark-5 MTP sync soundness (never runs speculative decode on unsynced/stale MTP KV)
\*   4. Clean slot teardown on completion, max_tokens truncation, or client disconnect/abort
\*
\* Run verified spec:
\*   everystate -workers auto specs/SchedulerLane.tla
\* Run broken mutation #1 (forgetting reservation release on abort):
\*   everystate -config specs/SchedulerLaneBroken.cfg specs/SchedulerLane.tla
\* Run broken mutation #2 (ignoring elapsed-time decode debt under contention):
\*   everystate -config specs/SchedulerLaneBrokenDebt.cfg specs/SchedulerLane.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
  MaxSlots,              \* Number of concurrent sequence slots (e.g. 3)
  KvTotal,               \* Total paged KV blocks available (e.g. 6)
  MaxDebt,               \* Upper bound on accrued decode debt units (e.g. 4)
  ReleaseReserveOnAbort, \* TRUE in fixed code; FALSE reproduces reservation leak bug
  EnforceDecodeDebt      \* TRUE in fixed code; FALSE reproduces debt-ignoring starvation bug

ASSUME MaxSlots >= 2 /\ KvTotal >= 4 /\ MaxDebt >= 2

Slots == 1..MaxSlots

RECURSIVE SumFn(_, _)
SumFn(f, S) ==
  IF S = {} THEN 0
  ELSE LET x == CHOOSE y \in S : TRUE
       IN f[x] + SumFn(f, S \ {x})

VARIABLES
  slotPhase,      \* [Slots -> {"idle", "prefill", "decode"}]
  kvAlloc,        \* [Slots -> 0..KvTotal] blocks physically allocated to slot
  kvReserved,     \* [Slots -> 0..KvTotal] blocks reserved for slot's remaining decode allowance
  kvFree,         \* 0..KvTotal unallocated KV blocks
  totalReserved,  \* 0..KvTotal aggregate reserved decode blocks across active slots
  dsparkSynced,   \* [Slots -> BOOLEAN] whether slot's 3-layer DSpark MTP KV matches backbone KV
  laneTurn,       \* "prefill" | "decode" (mirrors `lane::Turn`)
  lastLane,       \* "prefill" | "decode" | "batched" (mirrors `lane::Lane`)
  decodeDebt,     \* 0..MaxDebt elapsed-time decode debt units owed under prefill/decode contention
  prefillStreak,  \* consecutive prefill iterations while >=1 slot was waiting to decode
  dsparkViolation,\* TRUE if DSpark ever ran on unsynced or multi-stream state
  debtViolation   \* TRUE if prefill ran under contention while decode debt was still owed

vars == <<
  slotPhase, kvAlloc, kvReserved, kvFree, totalReserved,
  dsparkSynced, laneTurn, lastLane, decodeDebt, prefillStreak,
  dsparkViolation, debtViolation
>>

ActiveSlots == {s \in Slots : slotPhase[s] /= "idle"}
PrefillSlots == {s \in Slots : slotPhase[s] = "prefill"}
DecodeSlots == {s \in Slots : slotPhase[s] = "decode"}

Min(a, b) == IF a <= b THEN a ELSE b

TypeOK ==
  /\ slotPhase \in [Slots -> {"idle", "prefill", "decode"}]
  /\ kvAlloc \in [Slots -> 0..KvTotal]
  /\ kvReserved \in [Slots -> 0..KvTotal]
  /\ kvFree \in 0..KvTotal
  /\ totalReserved \in 0..KvTotal
  /\ dsparkSynced \in [Slots -> BOOLEAN]
  /\ laneTurn \in {"prefill", "decode"}
  /\ lastLane \in {"prefill", "decode", "batched"}
  /\ decodeDebt \in 0..MaxDebt
  /\ prefillStreak \in 0..3
  /\ dsparkViolation \in BOOLEAN
  /\ debtViolation \in BOOLEAN

Init ==
  /\ slotPhase = [s \in Slots |-> "idle"]
  /\ kvAlloc = [s \in Slots |-> 0]
  /\ kvReserved = [s \in Slots |-> 0]
  /\ kvFree = KvTotal
  /\ totalReserved = 0
  /\ dsparkSynced = [s \in Slots |-> FALSE]
  /\ laneTurn = "prefill"
  /\ lastLane = "batched"
  /\ decodeDebt = 0
  /\ prefillStreak = 0
  /\ dsparkViolation = FALSE
  /\ debtViolation = FALSE

\* Admit a new request into idle slot `s`, allocating 1 prompt block and reserving 1 decode block.
\* Mirrors `scheduler.rs: admit_waiting_sequences`.
Admit(s) ==
  /\ slotPhase[s] = "idle"
  /\ kvFree >= totalReserved + 2
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "prefill"]
  /\ kvAlloc' = [kvAlloc EXCEPT ![s] = 1]
  /\ kvReserved' = [kvReserved EXCEPT ![s] = 1]
  /\ kvFree' = kvFree - 1
  /\ totalReserved' = totalReserved + 1
  /\ dsparkSynced' = [dsparkSynced EXCEPT ![s] = FALSE]
  /\ UNCHANGED <<laneTurn, lastLane, decodeDebt, prefillStreak, dsparkViolation, debtViolation>>

\* Lane selects Prefill (`lane::step` + `lane::record_elapsed`).
\* Under contention, prefill may run only when `laneTurn = "prefill"` and `decodeDebt = 0`
\* (unless the broken mutation disables `EnforceDecodeDebt`), and accrues `cost \in 1..2` debt units.
PrefillChunk(s, cost) ==
  /\ slotPhase[s] = "prefill"
  /\ cost \in 1..2
  /\ (DecodeSlots = {} \/ (laneTurn = "prefill" /\ (~EnforceDecodeDebt \/ decodeDebt = 0)))
  /\ laneTurn' = "decode"
  /\ lastLane' = "prefill"
  /\ decodeDebt' = IF DecodeSlots /= {} THEN Min(MaxDebt, decodeDebt + cost) ELSE 0
  /\ prefillStreak' = IF DecodeSlots /= {} THEN prefillStreak + 1 ELSE 0
  /\ debtViolation' = (debtViolation \/ (DecodeSlots /= {} /\ decodeDebt > 0))
  /\ UNCHANGED <<slotPhase, kvAlloc, kvReserved, kvFree, totalReserved,
                 dsparkSynced, dsparkViolation>>

\* Final prefill chunk completes for slot `s`: transitions to "decode" and seeds DSpark KV (`synced \in BOOLEAN`).
PrefillFinish(s, synced, cost) ==
  /\ slotPhase[s] = "prefill"
  /\ synced \in BOOLEAN
  /\ cost \in 1..2
  /\ (DecodeSlots = {} \/ (laneTurn = "prefill" /\ (~EnforceDecodeDebt \/ decodeDebt = 0)))
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "decode"]
  /\ dsparkSynced' = [dsparkSynced EXCEPT ![s] = synced]
  /\ laneTurn' = "decode"
  /\ lastLane' = "prefill"
  /\ LET remPrefill == PrefillSlots \ {s}
     IN decodeDebt' = IF DecodeSlots /= {} /\ remPrefill /= {} THEN Min(MaxDebt, decodeDebt + cost) ELSE 0
  /\ prefillStreak' = IF DecodeSlots /= {} THEN prefillStreak + 1 ELSE 0
  /\ debtViolation' = (debtViolation \/ (DecodeSlots /= {} /\ decodeDebt > 0))
  /\ UNCHANGED <<kvAlloc, kvReserved, kvFree, totalReserved, dsparkViolation>>

\* Single- or 2-stream DSpark-5 fast path (`scheduler.rs:677..740`): requires 1 or 2 decoding slots
\* with `dsparkSynced[s] = TRUE` on every participating slot. Repays 1 unit of decode debt under contention.
DecodeDsparkB1(s) ==
  /\ ActiveSlots = {s}
  /\ slotPhase[s] = "decode"
  /\ dsparkSynced[s] = TRUE
  /\ (PrefillSlots = {} \/ laneTurn = "decode" \/ decodeDebt > 0)
  /\ LET useRes == IF kvReserved[s] > 0 /\ kvFree > 0 THEN 1 ELSE 0
     IN
     /\ kvAlloc' = [kvAlloc EXCEPT ![s] = @ + useRes]
     /\ kvReserved' = [kvReserved EXCEPT ![s] = @ - useRes]
     /\ kvFree' = kvFree - useRes
     /\ totalReserved' = totalReserved - useRes
     /\ laneTurn' = "prefill"
     /\ lastLane' = "decode"
     /\ decodeDebt' = 0
     /\ prefillStreak' = 0
     /\ dsparkViolation' = (dsparkViolation \/ ~dsparkSynced[s] \/ Cardinality(ActiveSlots) /= 1)
     /\ UNCHANGED <<slotPhase, dsparkSynced, debtViolation>>

DecodeDsparkB2(s1, s2) ==
  /\ s1 /= s2
  /\ DecodeSlots = {s1, s2}
  /\ dsparkSynced[s1] /\ dsparkSynced[s2]
  /\ (PrefillSlots = {} \/ laneTurn = "decode" \/ decodeDebt > 0)
  /\ \E cap \in {MaxDebt, 2} :
       LET effDebt == Min(decodeDebt, cap)
           nextDebt == IF PrefillSlots /= {} /\ effDebt > 0 THEN effDebt - 1 ELSE 0
       IN /\ decodeDebt' = nextDebt
          /\ laneTurn' = IF PrefillSlots /= {} /\ nextDebt > 0 /\ EnforceDecodeDebt
                         THEN "decode"
                         ELSE "prefill"
  /\ lastLane' = "decode"
  /\ prefillStreak' = 0
  /\ dsparkViolation' = (dsparkViolation \/ ~dsparkSynced[s1] \/ ~dsparkSynced[s2])
  /\ UNCHANGED <<slotPhase, kvAlloc, kvReserved, kvFree, totalReserved, dsparkSynced, debtViolation>>

\* Batched decode step across all decoding slots (`scheduler.rs:748`).
\* Repays 1 unit of decode debt under contention; when a short prefill tail (`< 1024` tokens)
\* is waiting, remaining debt is bounded to `cap = 2` units (`SHORT_PREFILL_DEBT_CAP_US`) before
\* decrementing so warm-cache follow-ups never stall 200+ ms behind an earlier heavy chunk's debt.
\* Yields back to prefill only once debt reaches 0 (`NoPrefillWhileDecodeOwed`).
DecodeBatched ==
  /\ DecodeSlots /= {}
  /\ (PrefillSlots = {} \/ laneTurn = "decode" \/ decodeDebt > 0)
  /\ dsparkSynced' = [s \in Slots |-> IF s \in DecodeSlots THEN FALSE ELSE dsparkSynced[s]]
  /\ \E cap \in {MaxDebt, 2} :
       LET effDebt == Min(decodeDebt, cap)
           nextDebt == IF PrefillSlots /= {} /\ effDebt > 0 THEN effDebt - 1 ELSE 0
       IN /\ decodeDebt' = nextDebt
          /\ laneTurn' = IF PrefillSlots /= {} /\ nextDebt > 0 /\ EnforceDecodeDebt
                         THEN "decode"
                         ELSE "prefill"
  /\ lastLane' = "decode"
  /\ prefillStreak' = 0
  /\ UNCHANGED <<slotPhase, kvAlloc, kvReserved, kvFree, totalReserved, dsparkViolation, debtViolation>>

\* Normal completion of a decoding slot `s`: releases all allocated KV blocks and remaining reservations.
CompleteDecode(s) ==
  /\ slotPhase[s] = "decode"
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "idle"]
  /\ kvFree' = kvFree + kvAlloc[s]
  /\ totalReserved' = totalReserved - kvReserved[s]
  /\ kvAlloc' = [kvAlloc EXCEPT ![s] = 0]
  /\ kvReserved' = [kvReserved EXCEPT ![s] = 0]
  /\ dsparkSynced' = [dsparkSynced EXCEPT ![s] = FALSE]
  /\ decodeDebt' = IF (DecodeSlots \ {s}) = {} \/ PrefillSlots = {} THEN 0 ELSE decodeDebt
  /\ UNCHANGED <<laneTurn, lastLane, prefillStreak, dsparkViolation, debtViolation>>

\* Client disconnect / mid-prefill or mid-decode abort of slot `s`.
\* Mirrors `scheduler.rs: cleanup_cancelled_sequences` & error cleanup paths.
AbortSlot(s) ==
  /\ slotPhase[s] \in {"prefill", "decode"}
  /\ slotPhase' = [slotPhase EXCEPT ![s] = "idle"]
  /\ kvFree' = kvFree + kvAlloc[s]
  /\ totalReserved' = IF ReleaseReserveOnAbort
                      THEN totalReserved - kvReserved[s]
                      ELSE totalReserved
  /\ kvAlloc' = [kvAlloc EXCEPT ![s] = 0]
  /\ kvReserved' = [kvReserved EXCEPT ![s] = 0]
  /\ dsparkSynced' = [dsparkSynced EXCEPT ![s] = FALSE]
  /\ decodeDebt' = IF (DecodeSlots \ {s}) = {} \/ (PrefillSlots \ {s}) = {} THEN 0 ELSE decodeDebt
  /\ UNCHANGED <<laneTurn, lastLane, prefillStreak, dsparkViolation, debtViolation>>

Next ==
  \/ (\E s \in Slots : Admit(s)
                       \/ (\E c \in 1..2 : PrefillChunk(s, c))
                       \/ (\E syn \in BOOLEAN, c \in 1..2 : PrefillFinish(s, syn, c))
                       \/ DecodeDsparkB1(s) \/ CompleteDecode(s) \/ AbortSlot(s))
  \/ (\E s1, s2 \in Slots : DecodeDsparkB2(s1, s2))
  \/ DecodeBatched

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------
KvAccountingExact ==
  /\ kvFree + SumFn(kvAlloc, Slots) = KvTotal
  /\ totalReserved = SumFn(kvReserved, Slots)
  /\ totalReserved <= kvFree

NoDecodeStarvation ==
  prefillStreak <= 1

DebtBounded ==
  decodeDebt <= MaxDebt

NoPrefillWhileDecodeOwed ==
  ~debtViolation

DsparkSyncSoundness ==
  ~dsparkViolation

CleanIdleSlots ==
  \A s \in Slots :
    slotPhase[s] = "idle" => (kvAlloc[s] = 0 /\ kvReserved[s] = 0 /\ ~dsparkSynced[s])

====
