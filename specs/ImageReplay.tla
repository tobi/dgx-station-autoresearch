---- MODULE ImageReplay ----
\* Fixed template, two equally sized pictures, immediate retries without eviction.
\* A hit means restoring *past* the start of the image, not a shared text hit.
EXTENDS Naturals
CONSTANTS DropTool, IgnorePixels
VARIABLES source, requested, expanded, prior, hit
vars == <<source, requested, expanded, prior, hit>>

Init == /\ source = "none"
        /\ requested = 0 /\ expanded = 0 /\ prior = 0 /\ hit = FALSE

Replay(s, k) ==
    /\ source \in {"none", s}
    /\ source' = s
    /\ requested' = k
    /\ expanded' = IF DropTool /\ s = "tool" THEN 0 ELSE k
    /\ prior' = expanded
    /\ hit' = (expanded # 0 /\ (IgnorePixels \/ expanded = k))

Next == \E s \in {"user", "tool"}, k \in 1..2: Replay(s, k)
Spec == Init /\ [][Next]_vars
ImagePreserved == expanded = requested
NoStaleImage == hit => (prior = requested /\ requested # 0)
RepeatReused == (prior # 0 /\ prior = requested) => hit
====
