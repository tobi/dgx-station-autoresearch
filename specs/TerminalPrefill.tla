---- MODULE TerminalPrefill ----
\* Formal TLA+ model of multi-chunk CED `TerminalPrefill` across encoder layers
\* (0..20, always executed) and stacked sliding-window decoder layers (21..39),
\* coupled with incremental `WindowBlock` partial-prefix capture, multi-turn
\* tail-ring snapshot save/restore aliasing protection, and contiguous DSpark
\* MTP seed-coverage tracking across mid-prefill peer arrivals
\* (`crates/ds-engine/src/model/{mod,dspark,prefill,prefix_cache}.rs`:
\* `CedWindowShape`, `SlotRingCoverage`, `SnapRingCoverage`,
\* `forward_real_prefill_large`, `dspark_seed_kv`, `save_prefix_snapshot`,
\* `restore_prefix_snapshot`).
\*
\* Verifies:
\*   1. `NoStaleFinalLogit`: the final logit at `promptLen - 1` never depends on
\*      any unwritten `window_kv` slot.
\*   2. `NoStaleTailRing`: every slot in the trailing `TailRingCap` window ring
\*      has exact written `window_kv` at every decoder layer.
\*   3. `PrefixSnapshotWindowComplete`: every captured `WindowBlock` contains
\*      exact written `window_kv` across every decoder layer.
\*   4. `NoAliasedTailRingRead`: a partial tail-ring restore followed by a short
\*      continuation (< `TailRingCap`) and snapshot save NEVER allows a third turn
\*      to read mod-`TailRingCap` aliased future KV slots from the ancestor snapshot.
\*   5. `NoStaleMtpRestore`: restoring a prefix snapshot (mid-prefill or terminal)
\*      NEVER marks `dspark_restored = TRUE` unless every position in the required
\*      `WinWidth`-token MTP window was contiguously seeded.
\*   6. Deadlock-freedom across all multi-chunk, mid-prefill peer, and multi-turn trajectories.

EXTENDS Naturals, FiniteSets

CONSTANTS
  NumDecLayers,           \* Stacked sliding-window decoder layers (3 in small check; 19 in Rust)
  WinWidth,               \* Per-layer sliding window & WindowBlock width (2 in small check; 128 in Rust)
  TailRingCap,            \* Trailing window ring capacity (4 in small check; 256 in Rust)
  UseReceptiveFieldGuard, \* TRUE: guard = NumDecLayers * WinWidth + TailRingCap; FALSE: ec0d7dc bug
  TrackSkipForBlocks,     \* TRUE: suppress WindowBlock capture after encoder-only skip; FALSE: capture bug
  TrackRingValidFrom,     \* TRUE: track exact ring win_valid_from across restore/save; FALSE: alias bug
  TrackMtpCoverage        \* TRUE: track contiguous (dspark_valid_from, dspark_valid_end); FALSE: MTP gap bug

ASSUME NumDecLayers >= 2 /\ WinWidth >= 2 /\ TailRingCap >= 2 * WinWidth

DecLayers == 1..NumDecLayers
MaxPromptLen == 12
PromptLens == {8, 12}
ChunkSizes == {2, 4}

GuardTokens ==
  IF UseReceptiveFieldGuard
  THEN NumDecLayers * WinWidth + TailRingCap
  ELSE TailRingCap

Win(p) == { q \in 0..p : p - q < WinWidth }

RECURSIVE DecKvAfter(_, _, _, _)
RECURSIVE DecOutAfter(_, _, _, _)

DecKvAfter(kv, l, s, e) ==
  IF l = 1 THEN kv[1] \cup (s..(e - 1))
  ELSE kv[l] \cup DecOutAfter(kv, l - 1, s, e)

DecOutAfter(kv, l, s, e) ==
  LET curKv == DecKvAfter(kv, l, s, e)
  IN { p \in s..(e - 1) : Win(p) \subseteq curKv }

VARIABLES
  phase,               \* "init" | "prefilling" | "saved_a" | "saved_b" | "done" | "mid_peer_done"
  promptLen,           \* Total prompt length of Turn A (0 before start, else in PromptLens)
  hasSharedTarget,     \* BOOLEAN: whether a shared-prefix snapshot target disables encoder-only skips
  pos,                 \* Tokens prefilled so far in Turn A (0..MaxPromptLen)
  encoderSkipped,      \* BOOLEAN: TRUE once any chunk on this slot skipped decoder layers
  winKvExact,          \* [DecLayers -> SUBSET (0..(MaxPromptLen - 1))]: exact written window_kv slots
  finalLogitExact,     \* BOOLEAN: TRUE iff final logit at promptLen - 1 is causally exact
  capturedBlocks,      \* Nat: contiguous prefix of captured WinWidth-token WindowBlocks
  blockContaminated,   \* BOOLEAN: TRUE if any captured WindowBlock read unwritten/stale decoder KV
  ringValidFrom,       \* Nat: true earliest non-aliased position in current snapshot's tail ring
  advertisedValidFrom, \* Nat: lower bound checked by restore_prefix_snapshot's in_tail_ring test
  snapBLen,            \* Nat: length of Turn B's short continuation snapshot (0 before saved_b)
  ringAliasRead,       \* BOOLEAN: TRUE if Turn C read mod-TailRingCap aliased ancestor future KV
  mtpSeeded,           \* SUBSET (0..(MaxPromptLen - 1)): exact positions seeded into dsp.window_kv
  mtpValidFrom,        \* Nat: contiguous DSpark MTP coverage lower bound (SlotRingCoverage.dspark_valid_from)
  mtpValidEnd,         \* Nat: contiguous DSpark MTP coverage exclusive end (SlotRingCoverage.dspark_valid_end)
  mtpStaleRestore      \* BOOLEAN: TRUE if any restore marked dspark_restored=TRUE with unseeded MTP window

vars == <<
  phase, promptLen, hasSharedTarget, pos, encoderSkipped,
  winKvExact, finalLogitExact, capturedBlocks, blockContaminated,
  ringValidFrom, advertisedValidFrom, snapBLen, ringAliasRead,
  mtpSeeded, mtpValidFrom, mtpValidEnd, mtpStaleRestore
>>

TypeOK ==
  /\ phase \in {"init", "prefilling", "saved_a", "saved_b", "done", "mid_peer_done"}
  /\ promptLen \in ({0} \cup PromptLens)
  /\ hasSharedTarget \in BOOLEAN
  /\ pos \in 0..MaxPromptLen
  /\ encoderSkipped \in BOOLEAN
  /\ winKvExact \in [DecLayers -> SUBSET (0..(MaxPromptLen - 1))]
  /\ finalLogitExact \in BOOLEAN
  /\ capturedBlocks \in 0..(MaxPromptLen \div WinWidth)
  /\ blockContaminated \in BOOLEAN
  /\ ringValidFrom \in 0..MaxPromptLen
  /\ advertisedValidFrom \in 0..MaxPromptLen
  /\ snapBLen \in 0..MaxPromptLen
  /\ ringAliasRead \in BOOLEAN
  /\ mtpSeeded \subseteq (0..(MaxPromptLen - 1))
  /\ mtpValidFrom \in 0..MaxPromptLen
  /\ mtpValidEnd \in 0..MaxPromptLen
  /\ mtpStaleRestore \in BOOLEAN

Init ==
  /\ phase = "init"
  /\ promptLen = 0
  /\ hasSharedTarget = FALSE
  /\ pos = 0
  /\ encoderSkipped = FALSE
  /\ winKvExact = [l \in DecLayers |-> {}]
  /\ finalLogitExact = FALSE
  /\ capturedBlocks = 0
  /\ blockContaminated = FALSE
  /\ ringValidFrom = 0
  /\ advertisedValidFrom = 0
  /\ snapBLen = 0
  /\ ringAliasRead = FALSE
  /\ mtpSeeded = {}
  /\ mtpValidFrom = 0
  /\ mtpValidEnd = 0
  /\ mtpStaleRestore = FALSE

StartPrefill(plen, shared) ==
  /\ phase = "init"
  /\ plen \in PromptLens
  /\ shared \in BOOLEAN
  /\ phase' = "prefilling"
  /\ promptLen' = plen
  /\ hasSharedTarget' = shared
  /\ pos' = 0
  /\ encoderSkipped' = FALSE
  /\ winKvExact' = [l \in DecLayers |-> {}]
  /\ finalLogitExact' = FALSE
  /\ capturedBlocks' = 0
  /\ blockContaminated' = FALSE
  /\ ringValidFrom' = 0
  /\ advertisedValidFrom' = 0
  /\ snapBLen' = 0
  /\ ringAliasRead' = FALSE
  /\ mtpSeeded' = {}
  /\ mtpValidFrom' = 0
  /\ mtpValidEnd' = 0
  /\ mtpStaleRestore' = FALSE

StepChunk(k) ==
  /\ phase = "prefilling"
  /\ k \in ChunkSizes
  /\ pos + k <= promptLen
  /\ LET endPos == pos + k
         isFinal == (endPos = promptLen)
         skipDec == (~isFinal) /\ (~hasSharedTarget) /\ (endPos + GuardTokens <= promptLen)
     IN IF skipDec THEN
          LET cleanFrom == endPos + NumDecLayers * WinWidth
              nextClean == IF cleanFrom > ringValidFrom THEN cleanFrom ELSE ringValidFrom
          IN /\ pos' = endPos
             /\ encoderSkipped' = TRUE
             /\ ringValidFrom' = IF nextClean <= MaxPromptLen THEN nextClean ELSE MaxPromptLen
             /\ phase' = "prefilling"
             /\ UNCHANGED <<
                  promptLen, hasSharedTarget, winKvExact, finalLogitExact,
                  capturedBlocks, blockContaminated, advertisedValidFrom,
                  snapBLen, ringAliasRead, mtpSeeded, mtpValidFrom,
                  mtpValidEnd, mtpStaleRestore
                >>
        ELSE
          LET nextKv == [l \in DecLayers |-> DecKvAfter(winKvExact, l, pos, endPos)]
              finalOut == DecOutAfter(winKvExact, NumDecLayers, pos, endPos)
              prevWinStart == IF pos >= WinWidth THEN pos - WinWidth ELSE 0
              canCapture ==
                (IF TrackSkipForBlocks THEN ~encoderSkipped ELSE TRUE)
                /\ (capturedBlocks * WinWidth >= prevWinStart)
              maxCompleted ==
                IF endPos = promptLen
                THEN (endPos - 1) \div WinWidth
                ELSE endPos \div WinWidth
              newBlocks ==
                IF canCapture /\ maxCompleted > capturedBlocks
                THEN maxCompleted
                ELSE capturedBlocks
              newlyCaptured ==
                IF newBlocks > capturedBlocks
                THEN (capturedBlocks * WinWidth)..(newBlocks * WinWidth - 1)
                ELSE {}
              badBlock ==
                \E l \in DecLayers : \E p \in newlyCaptured : p \notin nextKv[l]
              tailFloor == IF promptLen >= TailRingCap THEN promptLen - TailRingCap ELSE 0
              snapWinFrom == IF ringValidFrom > tailFloor THEN ringValidFrom ELSE tailFloor
              seedMtp == isFinal \/ (endPos + TailRingCap >= promptLen)
              nextMtpSeeded == IF seedMtp THEN mtpSeeded \cup (pos..(endPos - 1)) ELSE mtpSeeded
              baseMtpFrom ==
                IF ~seedMtp THEN mtpValidFrom
                ELSE IF pos > mtpValidEnd THEN pos
                ELSE mtpValidFrom
              rawMtpFrom ==
                IF seedMtp /\ ringValidFrom > baseMtpFrom THEN ringValidFrom ELSE baseMtpFrom
              nextMtpEnd == IF seedMtp /\ endPos > mtpValidEnd THEN endPos ELSE mtpValidEnd
              snapMtpFrom ==
                IF nextMtpEnd < promptLen THEN promptLen
                ELSE IF rawMtpFrom > snapWinFrom THEN rawMtpFrom
                ELSE snapWinFrom
          IN /\ pos' = endPos
             /\ winKvExact' = nextKv
             /\ finalLogitExact' = IF isFinal THEN ((promptLen - 1) \in finalOut) ELSE finalLogitExact
             /\ capturedBlocks' = newBlocks
             /\ blockContaminated' = (blockContaminated \/ badBlock)
             /\ ringValidFrom' = IF isFinal THEN snapWinFrom ELSE ringValidFrom
             /\ advertisedValidFrom' = IF isFinal THEN snapWinFrom ELSE advertisedValidFrom
             /\ mtpSeeded' = nextMtpSeeded
             /\ mtpValidFrom' = IF isFinal THEN snapMtpFrom ELSE rawMtpFrom
             /\ mtpValidEnd' = nextMtpEnd
             /\ phase' = IF isFinal THEN "saved_a" ELSE "prefilling"
             /\ UNCHANGED <<promptLen, hasSharedTarget, encoderSkipped, snapBLen, ringAliasRead, mtpStaleRestore>>

\* Mid-prefill peer arrival shifts `shared_target` to `pos + (WinWidth \div 2)` after an unseeded
\* prefix chunk (`mtpValidEnd < pos`): only the short continuation `[pos .. midEnd)` is seeded
\* before `save_prefix_snapshot(midEnd, save_mtp=TRUE)`. Restoring `midEnd` requires MTP coverage
\* across `[midEnd - WinWidth .. midEnd)`; `TrackMtpCoverage = TRUE` rejects stale MTP restore.
StepMidPeerChunkAndSave ==
  /\ phase = "prefilling"
  /\ ~encoderSkipped
  /\ pos >= WinWidth
  /\ pos + (WinWidth \div 2) < promptLen
  /\ mtpValidEnd < pos
  /\ LET midEnd == pos + (WinWidth \div 2)
         nextKv == [l \in DecLayers |-> DecKvAfter(winKvExact, l, pos, midEnd)]
         nextMtpSeeded == mtpSeeded \cup (pos..(midEnd - 1))
         nextMtpFrom == pos
         nextMtpEnd == midEnd
         reqWin == (midEnd - WinWidth)..(midEnd - 1)
         covered == (nextMtpEnd = midEnd) /\ (midEnd - WinWidth >= nextMtpFrom)
         dsparkRestored == IF TrackMtpCoverage THEN covered ELSE TRUE
         staleMtp == dsparkRestored /\ ~(reqWin \subseteq nextMtpSeeded)
     IN /\ pos' = midEnd
        /\ winKvExact' = nextKv
        /\ mtpSeeded' = nextMtpSeeded
        /\ mtpValidFrom' = nextMtpFrom
        /\ mtpValidEnd' = nextMtpEnd
        /\ mtpStaleRestore' = (mtpStaleRestore \/ staleMtp)
        /\ phase' = "mid_peer_done"
        /\ UNCHANGED <<
             promptLen, hasSharedTarget, encoderSkipped, finalLogitExact,
             capturedBlocks, blockContaminated, ringValidFrom,
             advertisedValidFrom, snapBLen, ringAliasRead
           >>

\* Turn B partially restores Turn A's tail ring at (promptLen - WinWidth), runs a short
\* continuation of (WinWidth \div 2) tokens (so ancestor future slots remain aliased in
\* the mod-TailRingCap ring!), and saves snapshot B at snapBLen = promptLen - WinWidth + (WinWidth \div 2).
TurnBRestoreShortSave ==
  /\ phase = "saved_a"
  /\ LET restoreLen == promptLen - WinWidth
         contTokens == WinWidth \div 2
         bLen == restoreLen + contTokens
         blindFloor == IF bLen >= TailRingCap THEN bLen - TailRingCap ELSE 0
         trueValid == IF ringValidFrom > blindFloor THEN ringValidFrom ELSE blindFloor
         bReqWin == (restoreLen - WinWidth)..(restoreLen - 1)
         bMtpCovered == (mtpValidFrom < promptLen) /\ (restoreLen - WinWidth >= mtpValidFrom)
         bDsparkRestored == IF TrackMtpCoverage THEN bMtpCovered ELSE TRUE
         bStaleMtp == bDsparkRestored /\ ~(bReqWin \subseteq mtpSeeded)
         bMtpSeeded == mtpSeeded \cup (restoreLen..(bLen - 1))
         bMtpFrom ==
           IF ~bDsparkRestored THEN restoreLen
           ELSE IF mtpValidFrom > trueValid THEN mtpValidFrom
           ELSE trueValid
     IN /\ snapBLen' = bLen
        /\ ringValidFrom' = trueValid
        /\ advertisedValidFrom' = IF TrackRingValidFrom THEN trueValid ELSE blindFloor
        /\ mtpSeeded' = bMtpSeeded
        /\ mtpValidFrom' = bMtpFrom
        /\ mtpValidEnd' = bLen
        /\ mtpStaleRestore' = (mtpStaleRestore \/ bStaleMtp)
        /\ phase' = "saved_b"
        /\ UNCHANGED <<
             promptLen, hasSharedTarget, pos, encoderSkipped, winKvExact,
             finalLogitExact, capturedBlocks, blockContaminated, ringAliasRead
           >>

\* Turn C branches at (snapBLen - WinWidth), requiring window [snapBLen - 2*WinWidth .. snapBLen - WinWidth).
\* If restore_prefix_snapshot accepts via tail ring when reqStart < ringValidFrom, Turn C reads
\* Turn A's aliased future KV slots!
TurnCAttemptRestore ==
  /\ phase = "saved_b"
  /\ LET cLen == snapBLen - WinWidth
         reqStart == IF cLen >= WinWidth THEN cLen - WinWidth ELSE 0
         admitted == (reqStart >= advertisedValidFrom)
         cReqWin == reqStart..(cLen - 1)
         cMtpCovered == admitted /\ (mtpValidFrom < snapBLen) /\ (reqStart >= mtpValidFrom)
         cDsparkRestored == IF TrackMtpCoverage THEN cMtpCovered ELSE admitted
         cStaleMtp == cDsparkRestored /\ ~(cReqWin \subseteq mtpSeeded)
     IN /\ ringAliasRead' = (ringAliasRead \/ (admitted /\ reqStart < ringValidFrom))
        /\ mtpStaleRestore' = (mtpStaleRestore \/ cStaleMtp)
        /\ phase' = "done"
        /\ UNCHANGED <<
             promptLen, hasSharedTarget, pos, encoderSkipped, winKvExact,
             finalLogitExact, capturedBlocks, blockContaminated,
             ringValidFrom, advertisedValidFrom, snapBLen,
             mtpSeeded, mtpValidFrom, mtpValidEnd
           >>

DoneStutter ==
  /\ phase \in {"done", "mid_peer_done"}
  /\ UNCHANGED vars

Next ==
  \/ (\E plen \in PromptLens, shared \in BOOLEAN : StartPrefill(plen, shared))
  \/ (\E k \in ChunkSizes : StepChunk(k))
  \/ StepMidPeerChunkAndSave
  \/ TurnBRestoreShortSave
  \/ TurnCAttemptRestore
  \/ DoneStutter

Spec == Init /\ [][Next]_vars

NoStaleFinalLogit ==
  phase \in {"saved_a", "saved_b", "done"} => finalLogitExact

NoStaleTailRing ==
  phase \in {"saved_a", "saved_b", "done"} =>
    (\A l \in DecLayers :
       \A p \in (promptLen - TailRingCap)..(promptLen - 1) :
         p \in winKvExact[l])

PrefixSnapshotWindowComplete ==
  /\ ~blockContaminated
  /\ (capturedBlocks > 0 =>
        (\A l \in DecLayers :
           \A p \in 0..(capturedBlocks * WinWidth - 1) :
             p \in winKvExact[l]))

NoAliasedTailRingRead ==
  ~ringAliasRead

NoStaleMtpRestore ==
  ~mtpStaleRestore

====
