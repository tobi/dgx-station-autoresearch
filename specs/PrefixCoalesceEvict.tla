---- MODULE PrefixCoalesceEvict ----
\* Formal TLA+ model of prefix-cache value-per-byte eviction with UserBranch protection,
\* cache_salt tenant isolation, and acyclic in-flight producer/waiter coalescing
\* (`crates/ds-engine/src/prefix_policy.rs`, `crates/ds-engine/src/model/prefix_cache.rs`,
\*  `crates/ds-engine/src/scheduler.rs`).
\*
\* Verifies:
\*   1. `UserBranchSparedWhenTailExists`: eviction never drops a protected UserBranch
\*      checkpoint while any unprotected TurnTail snapshot exists.
\*   2. `SaltIsolationExact`: a peer only awaits or upgrades from a producer with the
\*      exact same `cache_salt` partition.
\*   3. `WaiterGraphAcyclic`: the in-flight producer/waiter relation is strictly acyclic
\*      (no mutual waiting / deadlock even when multiple peers arrive at progress 0).
\*   4. `NoOrphanedWaiter`: if a producer aborts or finishes, waiting peers unblock on
\*      the next scheduling step (deadlock-freedom).
\*
\* Run verified spec:
\*   everystate -workers auto -config specs/PrefixCoalesceEvict.cfg specs/PrefixCoalesceEvict.tla
\* Broken mutation #1 (ignore UserBranch protection during eviction):
\*   everystate -config specs/PrefixCoalesceEvictBrokenUserBranch.cfg specs/PrefixCoalesceEvict.tla
\* Broken mutation #2 (allow symmetric mutual waiting when peers share equal progress):
\*   everystate -config specs/PrefixCoalesceEvictBrokenCycle.cfg specs/PrefixCoalesceEvict.tla

EXTENDS Naturals, FiniteSets

CONSTANTS
  MaxPeers,             \* Number of concurrent prefill peers (e.g. 2)
  MaxSnaps,             \* Cache slot capacity (e.g. 2)
  ProtectUserBranch,    \* TRUE in fixed code; FALSE reproduces premature UserBranch eviction
  AcyclicProducerOrder  \* TRUE in fixed code; FALSE reproduces symmetric mutual-wait deadlock

ASSUME MaxPeers >= 2 /\ MaxSnaps >= 2

Peers == 1..MaxPeers
Salts == {"none", "saltA"}
SnapKinds == {"none", "tail", "user_branch"}

VARIABLES
  peerState,     \* [Peers -> {"idle", "prefill", "awaiting", "done"}]
  peerSalt,      \* [Peers -> Salts]
  peerProg,      \* [Peers -> 0..2] (0 = start, 1 = shared prefix boundary, 2 = full prompt)
  awaitingOf,    \* [Peers -> 0..MaxPeers] (0 = not awaiting; j /= 0 = awaiting producer j)
  snapKind,      \* [1..MaxSnaps -> SnapKinds]
  snapSalt,      \* [1..MaxSnaps -> Salts]
  evictViolation,\* TRUE if a UserBranch was evicted while a TurnTail existed
  saltViolation  \* TRUE if a peer ever awaited or upgraded from a different cache_salt

vars == <<
  peerState, peerSalt, peerProg, awaitingOf,
  snapKind, snapSalt, evictViolation, saltViolation
>>

SnapSlots == 1..MaxSnaps
TailSnaps == {k \in SnapSlots : snapKind[k] = "tail"}
UserSnaps == {k \in SnapSlots : snapKind[k] = "user_branch"}
FreeSnaps == {k \in SnapSlots : snapKind[k] = "none"}

TypeOK ==
  /\ peerState \in [Peers -> {"idle", "prefill", "awaiting", "done"}]
  /\ peerSalt \in [Peers -> Salts]
  /\ peerProg \in [Peers -> 0..2]
  /\ awaitingOf \in [Peers -> 0..MaxPeers]
  /\ snapKind \in [SnapSlots -> SnapKinds]
  /\ snapSalt \in [SnapSlots -> Salts]
  /\ evictViolation \in BOOLEAN
  /\ saltViolation \in BOOLEAN

Init ==
  /\ peerState = [p \in Peers |-> "idle"]
  /\ peerSalt = [p \in Peers |-> "none"]
  /\ peerProg = [p \in Peers |-> 0]
  /\ awaitingOf = [p \in Peers |-> 0]
  /\ snapKind = [k \in SnapSlots |-> "none"]
  /\ snapSalt = [k \in SnapSlots |-> "none"]
  /\ evictViolation = FALSE
  /\ saltViolation = FALSE

\* Strict total order over peers: higher progress first, lower peer ID breaks ties.
Ahead(j, i) ==
  IF AcyclicProducerOrder
  THEN (peerProg[j] > peerProg[i]) \/ (peerProg[j] = peerProg[i] /\ j < i)
  ELSE (peerProg[j] >= peerProg[i])

\* Admit peer p with salt s into prefill at progress 0.
AdmitPeer(p, s) ==
  /\ peerState[p] = "idle"
  /\ s \in Salts
  /\ peerState' = [peerState EXCEPT ![p] = "prefill"]
  /\ peerSalt' = [peerSalt EXCEPT ![p] = s]
  /\ peerProg' = [peerProg EXCEPT ![p] = 0]
  /\ awaitingOf' = [awaitingOf EXCEPT ![p] = 0]
  /\ UNCHANGED <<snapKind, snapSalt, evictViolation, saltViolation>>

\* Coalesce peer p onto an in-flight same-salt producer j that is strictly ahead.
WaitOnProducer(p, j) ==
  /\ p /= j
  /\ peerState[p] = "prefill"
  /\ peerState[j] \in {"prefill", "awaiting"}
  /\ peerProg[p] = 0 /\ peerProg[j] = 0
  /\ peerSalt[p] = peerSalt[j]
  /\ Ahead(j, p)
  /\ (AcyclicProducerOrder => peerState[j] = "prefill")
  /\ peerState' = [peerState EXCEPT ![p] = "awaiting"]
  /\ awaitingOf' = [awaitingOf EXCEPT ![p] = j]
  /\ saltViolation' = (saltViolation \/ (peerSalt[p] /= peerSalt[j]))
  /\ UNCHANGED <<peerSalt, peerProg, snapKind, snapSalt, evictViolation>>

\* Producer p completes shared prefix (progress 0 -> 1), saves a snapshot (evicting a victim
\* if full), and upgrades any same-salt waiters directly to progress 1.
PublishSharedPrefix(p, kind, slot) ==
  /\ peerState[p] = "prefill"
  /\ peerProg[p] = 0
  /\ kind \in {"tail", "user_branch"}
  /\ slot \in SnapSlots
  /\ IF FreeSnaps /= {} THEN slot \in FreeSnaps
     ELSE IF ProtectUserBranch /\ TailSnaps /= {} THEN slot \in TailSnaps
     ELSE TRUE
  /\ LET evictedUserWithTail == (FreeSnaps = {} /\ snapKind[slot] = "user_branch" /\ TailSnaps /= {})
     IN evictViolation' = (evictViolation \/ evictedUserWithTail)
  /\ snapKind' = [snapKind EXCEPT ![slot] = kind]
  /\ snapSalt' = [snapSalt EXCEPT ![slot] = peerSalt[p]]
  /\ peerProg' = [q \in Peers |->
        IF q = p THEN 1
        ELSE IF peerState[q] = "awaiting" /\ awaitingOf[q] = p /\ peerSalt[q] = peerSalt[p] THEN 1
        ELSE peerProg[q]]
  /\ peerState' = [q \in Peers |->
        IF peerState[q] = "awaiting" /\ awaitingOf[q] = p THEN "prefill"
        ELSE peerState[q]]
  /\ awaitingOf' = [q \in Peers |->
        IF peerState[q] = "awaiting" /\ awaitingOf[q] = p THEN 0
        ELSE awaitingOf[q]]
  /\ UNCHANGED <<peerSalt, saltViolation>>

\* Peer finishes tail prefill (progress 1 -> 2) and completes.
FinishPeer(p) ==
  /\ peerState[p] = "prefill"
  /\ peerProg[p] = 1
  /\ peerState' = [peerState EXCEPT ![p] = "done"]
  /\ peerProg' = [peerProg EXCEPT ![p] = 2]
  /\ UNCHANGED <<peerSalt, awaitingOf, snapKind, snapSalt, evictViolation, saltViolation>>

\* Peer aborts/disconnects; any peer awaiting it unblocks immediately back to prefill.
AbortPeer(p) ==
  /\ peerState[p] \in {"prefill", "awaiting"}
  /\ peerState' = [q \in Peers |->
        IF q = p THEN "idle"
        ELSE IF peerState[q] = "awaiting" /\ awaitingOf[q] = p THEN "prefill"
        ELSE peerState[q]]
  /\ peerProg' = [peerProg EXCEPT ![p] = 0]
  /\ awaitingOf' = [q \in Peers |->
        IF q = p \/ (peerState[q] = "awaiting" /\ awaitingOf[q] = p) THEN 0
        ELSE awaitingOf[q]]
  /\ UNCHANGED <<peerSalt, snapKind, snapSalt, evictViolation, saltViolation>>

\* Recycle a completed peer slot back to idle so new requests can arrive.
RecycleDone(p) ==
  /\ peerState[p] = "done"
  /\ peerState' = [peerState EXCEPT ![p] = "idle"]
  /\ peerProg' = [peerProg EXCEPT ![p] = 0]
  /\ awaitingOf' = [awaitingOf EXCEPT ![p] = 0]
  /\ UNCHANGED <<peerSalt, snapKind, snapSalt, evictViolation, saltViolation>>

Next ==
  \E p \in Peers :
    \/ (\E s \in Salts : AdmitPeer(p, s))
    \/ (\E j \in Peers : WaitOnProducer(p, j))
    \/ (\E k \in {"tail", "user_branch"}, sl \in SnapSlots : PublishSharedPrefix(p, k, sl))
    \/ FinishPeer(p)
    \/ AbortPeer(p)
    \/ RecycleDone(p)

Spec == Init /\ [][Next]_vars

\* ---------------------------------------------------------------------------
\* Safety Invariants
\* ---------------------------------------------------------------------------
UserBranchSparedWhenTailExists ==
  ~evictViolation

SaltIsolationExact ==
  /\ ~saltViolation
  /\ \A p \in Peers :
       peerState[p] = "awaiting" =>
         (awaitingOf[p] \in Peers /\ peerSalt[p] = peerSalt[awaitingOf[p]])

WaiterGraphAcyclic ==
  \A p, q \in Peers :
    ~(peerState[p] = "awaiting" /\ awaitingOf[p] = q /\ peerState[q] = "awaiting" /\ awaitingOf[q] = p)

NoOrphanedWaiter ==
  \A p \in Peers :
    peerState[p] = "awaiting" =>
      (awaitingOf[p] \in Peers /\ peerState[awaitingOf[p]] \in {"prefill", "awaiting"})

====
