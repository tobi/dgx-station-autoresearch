---- MODULE Discovery ----
\* Each observation is one model card. Vision is fixed for the server lifetime.
CONSTANTS DropMid, DropTools, LeakSearch, AcceptBad, Hoist, ForceImage, LeakSidecar
VARIABLES vision, surface, compat, mid, additional, search, image, op, accepted, anchored
vars == <<vision, surface, compat, mid, additional, search, image, op, accepted, anchored>>
Primary == {"list", "detail", "pi"}
Init == /\ vision \in BOOLEAN /\ surface = "boot"
        /\ compat = FALSE /\ mid = FALSE /\ additional = FALSE
        /\ search = FALSE /\ image = FALSE
        /\ op = "none" /\ accepted = FALSE /\ anchored = FALSE

Observe(s) ==
    LET publish == s \in Primary \/ LeakSidecar IN
    /\ UNCHANGED vision
    /\ surface' = s
    /\ compat' = publish
    /\ mid' = (publish /\ ~(DropMid /\ s = "pi"))
    /\ additional' = (publish /\ ~(DropTools /\ s = "list"))
    /\ search' = (LeakSearch /\ s = "detail")
    /\ image' = (publish /\ (vision \/ ForceImage))

    /\ op' = "none" /\ accepted' = FALSE /\ anchored' = FALSE

\* One developer addition followed by a replacement at a later turn.
Submit(k) ==
    /\ additional
    /\ (k = "update" => op = "add")
    /\ UNCHANGED <<vision, surface, compat, mid, additional, search, image>>
    /\ op' = k
    /\ accepted' = (k \in {"add", "update"} \/ AcceptBad)
    /\ anchored' = (k \in {"add", "update"} /\ ~(Hoist /\ k = "update"))

Next == \/ \E k \in {"add", "update", "invalid", "conflict"}: Submit(k)
        \/ \E s \in {"list", "detail", "pi", "sideList", "sideDetail"}: Observe(s)
Spec == Init /\ [][Next]_vars
PrimaryOnly == compat = (surface \in Primary)
SystemMessages == mid = compat
ToolFlags == additional = compat /\ ~search
ValidOnly == accepted = (op \in {"add", "update"})
PreservePrefix == accepted => anchored
BootInput == image = (compat /\ vision)
====
