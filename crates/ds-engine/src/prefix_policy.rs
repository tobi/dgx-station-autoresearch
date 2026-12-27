//! Pure prefix-cache eviction policy, `cache_salt` isolation, and acyclic in-flight
//! producer/waiter prefill coalescing (`specs/PrefixCoalesceEvict.tla`).
//!
//! Three surgical serving upgrades:
//! 1. **Value-per-byte eviction (`worth`)**: prices each snapshot by marginal tokens saved
//!    over the longest shorter same-salt prefix snapshot multiplied by `(1 + hit_count)`,
//!    divided by `approx_bytes` using exact `u128` cross-multiplication (no float NaN/drift).
//! 2. **`UserBranch` protection**: spares pre-tool-loop / shared-prefix checkpoints over
//!    ephemeral intermediate `TurnTail` snapshots whenever any `TurnTail` exists.
//! 3. **Acyclic in-flight producer/waiter coalescing**: prevents duplicate parallel prefills
//!    when multiple same-salt requests share a long prefix, using a strict total order
//!    `(prefill_idx, Reverse(peer_index))` so mutual waiting is mathematically impossible.

use std::cmp::Ordering;

use crate::image_prefix::{ImageSpan, covered, divergence};

/// Minimum shared-prefix token gain over a peer's current `prefill_idx` required to wait on
/// an in-flight producer instead of prefilling independently.
pub const MIN_INFLIGHT_WAIT_GAIN: usize = 128;

/// Minimum common prefix length required for any shared-prefix snapshot or coalescing.
pub const MIN_SHARED_PREFIX_TOKENS: usize = 64;

/// Protection class of a resident prefix snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "`specs/PrefixCoalesceEvict.tla` proves eviction protection over exactly these two classes"
)]
pub enum PrefixSnapshotKind {
    /// Ephemeral turn-tail snapshot (first eligible for value-per-byte eviction).
    TurnTail,
    /// Shared-prefix or pre-tool-loop user-turn checkpoint (spared while any `TurnTail` exists).
    UserBranch,
}

/// Metadata summary of one resident prefix snapshot for victim selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SnapshotMeta {
    /// Total prompt tokens covered by this snapshot.
    pub len: usize,
    /// Approximate Grace-RAM footprint in bytes.
    pub approx_bytes: usize,
    /// Empirical restore hit count since insertion.
    pub hit_count: u64,
    /// Logical LRU clock of the most recent insert or hit (tie-breaker).
    pub last_used: u64,
    /// Whether this snapshot is a protected `UserBranch` or an ephemeral `TurnTail`.
    pub kind: PrefixSnapshotKind,
    /// Length of the longest strictly shorter same-salt prefix snapshot already resident
    /// (determines marginal tokens lost if this snapshot is evicted).
    pub shorter_ancestor_len: usize,
}

impl SnapshotMeta {
    /// Marginal prefill tokens saved by retaining this snapshot over its best resident fallback.
    #[inline]
    #[must_use]
    pub fn marginal_tokens(self) -> u128 {
        u128::try_from(self.len.saturating_sub(self.shorter_ancestor_len).max(1)).unwrap_or(1)
    }

    /// Worth numerator: `marginal_tokens * (1 + hit_count)`.
    #[inline]
    #[must_use]
    pub fn worth_numerator(self) -> u128 {
        self.marginal_tokens()
            .saturating_mul(u128::from(self.hit_count).saturating_add(1))
    }

    /// Worth denominator: `approx_bytes.max(1)`.
    #[inline]
    #[must_use]
    pub fn worth_denominator(self) -> u128 {
        u128::try_from(self.approx_bytes.max(1)).unwrap_or(1)
    }
}

/// Compare two snapshots by value-per-byte ascending (lowest worth first), breaking ties by
/// oldest `last_used` ascending and finally snapshot index ascending.
#[inline]
#[must_use]
fn cmp_victim(a: (usize, SnapshotMeta), b: (usize, SnapshotMeta)) -> Ordering {
    let lhs = a.1.worth_numerator().saturating_mul(b.1.worth_denominator());
    let rhs = b.1.worth_numerator().saturating_mul(a.1.worth_denominator());
    lhs.cmp(&rhs)
        .then_with(|| a.1.last_used.cmp(&b.1.last_used))
        .then_with(|| a.0.cmp(&b.0))
}

/// Select the snapshot index to evict under value-per-byte scoring with `UserBranch` protection.
///
/// - Never selects a `PrefixSnapshotKind::UserBranch` while any `PrefixSnapshotKind::TurnTail`
///   snapshot is present.
/// - Among eligible snapshots, selects the one with the lowest `(marginal_tokens * (1 + hits)) / bytes`,
///   breaking ties by oldest `last_used` then lowest index.
#[must_use]
pub fn select_prefix_eviction_victim(metas: &[SnapshotMeta]) -> Option<usize> {
    if metas.is_empty() {
        return None;
    }
    let has_turn_tail = metas
        .iter()
        .any(|m| m.kind == PrefixSnapshotKind::TurnTail);
    metas
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, m)| !has_turn_tail || m.kind == PrefixSnapshotKind::TurnTail)
        .min_by(|&a, &b| cmp_victim(a, b))
        .map(|(idx, _)| idx)
}

/// Model tokens and their out-of-band cache identity. The model never sees the
/// image serials, even on partial replay or Engram history reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixView<'a> {
    /// Actual model input IDs.
    pub tokens: &'a [u32],
    /// Ordered images touching this token range.
    pub images: &'a [ImageSpan],
    /// Client-supplied cache partition.
    pub salt: Option<&'a str>,
}

impl PrefixView<'_> {
    pub(crate) fn through(self, end: usize) -> Self {
        Self {
            tokens: &self.tokens[..end],
            images: covered(self.images, end),
            salt: self.salt,
        }
    }

    pub(crate) fn shared(self, other: Self) -> usize {
        if self.salt != other.salt {
            return 0;
        }
        longest_common_prefix(self.tokens, other.tokens).min(divergence(self.images, other.images))
    }
}

/// Compute the longest strictly shorter, same-salt, image-identical ancestor.
#[must_use]
pub fn compute_shorter_ancestors(snaps: &[PrefixView<'_>]) -> Vec<usize> {
    let mut out = vec![0usize; snaps.len()];
    for (i, &snap) in snaps.iter().enumerate() {
        for &candidate in snaps {
            let len = candidate.tokens.len();
            if len < snap.tokens.len() && len > out[i] && snap.through(len) == candidate {
                out[i] = len;
            }
        }
    }
    out
}

/// Minimal view of one active sequence for in-flight prefix producer/waiter coalescing.
#[derive(Debug, Clone, Copy)]
pub struct PrefillPeer<'a> {
    /// Tokens already written into this sequence's KV cache.
    pub prefill_idx: usize,
    /// Positioned image identities in this prompt.
    pub images: &'a [ImageSpan],
    /// Full formatted prompt tokens.
    pub prompt_tokens: &'a [u32],
    /// Optional `cache_salt` tenant partition (`None` shares only with `None`).
    pub cache_salt: Option<&'a str>,
}

/// Longest common prefix length between two token slices.
#[inline]
#[must_use]
pub fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Strict total order over prefilling peers: higher `prefill_idx` is ahead; on equal progress,
/// lower peer index is ahead. Strictly transitive and irreflexive, guaranteeing an acyclic
/// producer/waiter graph.
#[inline]
#[must_use]
fn peer_is_strictly_ahead(j: usize, prog_j: usize, i: usize, prog_i: usize) -> bool {
    prog_j > prog_i || (prog_j == prog_i && j < i)
}

/// Returns `Some((producer_idx, shared_len))` if prefilling peer `peer_idx` should wait for
/// an active same-salt producer `producer_idx` that is strictly ahead and still prefilling
/// toward a worthwhile shared prefix (`shared_len >= peer.prefill_idx + MIN_INFLIGHT_WAIT_GAIN`).
#[must_use]
pub fn find_inflight_prefix_producer(
    peer_idx: usize,
    peers: &[PrefillPeer<'_>],
) -> Option<(usize, usize)> {
    let me = peers.get(peer_idx)?;
    let my_plen = me.prompt_tokens.len();
    if me.prefill_idx >= my_plen || my_plen <= MIN_SHARED_PREFIX_TOKENS {
        return None;
    }
    let mut best: Option<(usize, usize)> = None;
    for (j, other) in peers.iter().enumerate() {
        if j == peer_idx {
            continue;
        }
        let other_plen = other.prompt_tokens.len();
        if other.prefill_idx >= other_plen || other.cache_salt != me.cache_salt {
            continue;
        }
        if !peer_is_strictly_ahead(j, other.prefill_idx, peer_idx, me.prefill_idx) {
            continue;
        }
        let lcp = longest_common_prefix(me.prompt_tokens, other.prompt_tokens)
            .min(divergence(me.images, other.images))
            .min(my_plen.saturating_sub(1))
            .min(other_plen.saturating_sub(1));
        if lcp >= MIN_SHARED_PREFIX_TOKENS
            && lcp >= me.prefill_idx.saturating_add(MIN_INFLIGHT_WAIT_GAIN)
            && other.prefill_idx < lcp
        {
            best = match best {
                Some((prev_j, prev_lcp)) if prev_lcp > lcp || (prev_lcp == lcp && prev_j < j) => {
                    Some((prev_j, prev_lcp))
                }
                _ => Some((j, lcp)),
            };
        }
    }
    best
}

/// Select the next prefilling peer to advance, skipping any peer currently coalesced onto
/// an active in-flight same-salt producer.
///
/// Because `peer_is_strictly_ahead` is a strict total order on a finite set, whenever at least
/// one peer is prefilling, at least one non-waiting peer is guaranteed to exist.
#[must_use]
pub fn select_prefill_candidate(peers: &[PrefillPeer<'_>]) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    for (i, peer) in peers.iter().enumerate() {
        if peer.prefill_idx >= peer.prompt_tokens.len() {
            continue;
        }
        if find_inflight_prefix_producer(i, peers).is_some() {
            continue;
        }
        best = match best {
            Some((prev_i, prev_prog))
                if prev_prog > peer.prefill_idx
                    || (prev_prog == peer.prefill_idx && prev_i < i) =>
            {
                Some((prev_i, prev_prog))
            }
            _ => Some((i, peer.prefill_idx)),
        };
    }
    best.map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worth_eviction_keeps_high_value_long_prefix_over_recent_short_tail() {
        let metas = [
            // Long 50k repo prefix, hit 4 times, older last_used
            SnapshotMeta {
                len: 50_000,
                approx_bytes: 50_000_000,
                hit_count: 4,
                last_used: 10,
                kind: PrefixSnapshotKind::TurnTail,
                shorter_ancestor_len: 0,
            },
            // Incremental tail only 200 tokens past the 50k ancestor, 0 hits, newer last_used
            SnapshotMeta {
                len: 50_200,
                approx_bytes: 50_200_000,
                hit_count: 0,
                last_used: 99,
                kind: PrefixSnapshotKind::TurnTail,
                shorter_ancestor_len: 50_000,
            },
        ];
        // Pure LRU would evict idx 0 (the 50k repo prefix); worth-per-byte evicts idx 1!
        assert_eq!(select_prefix_eviction_victim(&metas), Some(1));
    }

    #[test]
    fn user_branch_is_spared_while_any_turn_tail_exists() {
        let metas = [
            // Older, 0-hit UserBranch
            SnapshotMeta {
                len: 10_000,
                approx_bytes: 100_000_000,
                hit_count: 0,
                last_used: 1,
                kind: PrefixSnapshotKind::UserBranch,
                shorter_ancestor_len: 9_900,
            },
            // Hotter TurnTail
            SnapshotMeta {
                len: 20_000,
                approx_bytes: 20_000_000,
                hit_count: 10,
                last_used: 50,
                kind: PrefixSnapshotKind::TurnTail,
                shorter_ancestor_len: 0,
            },
        ];
        assert_eq!(select_prefix_eviction_victim(&metas), Some(1));

        // When only UserBranches remain, lowest worth UserBranch is evicted.
        let all_user = [
            metas[0],
            SnapshotMeta {
                len: 20_000,
                approx_bytes: 20_000_000,
                hit_count: 10,
                last_used: 50,
                kind: PrefixSnapshotKind::UserBranch,
                shorter_ancestor_len: 0,
            },
        ];
        assert_eq!(select_prefix_eviction_victim(&all_user), Some(0));
    }

    #[test]
    fn inflight_coalescing_respects_cache_salt_and_strict_acyclic_order() {
        let shared: Vec<u32> = (0..512).collect();
        let mut p0 = shared.clone();
        p0.push(9000);
        let mut p1 = shared.clone();
        p1.push(9001);
        let mut p2 = shared;
        p2.push(9002);

        let peers = [
            PrefillPeer {
                images: &[],
                prefill_idx: 0,
                prompt_tokens: &p0,
                cache_salt: Some("tenant-a"),
            },
            PrefillPeer {
                images: &[],
                prefill_idx: 0,
                prompt_tokens: &p1,
                cache_salt: Some("tenant-a"),
            },
            PrefillPeer {
                images: &[],
                prefill_idx: 0,
                prompt_tokens: &p2,
                cache_salt: Some("tenant-b"),
            },
        ];
        // Peer 0 is the producer for tenant-a (lower index breaks tie); peer 1 waits on peer 0!
        assert_eq!(find_inflight_prefix_producer(0, &peers), None);
        assert_eq!(find_inflight_prefix_producer(1, &peers), Some((0, 512)));
        // Peer 2 has a different cache_salt -> never waits on peer 0!
        assert_eq!(find_inflight_prefix_producer(2, &peers), None);
        // Scheduler selects peer 0 first (lowest index among non-waiting peers at prog 0).
        assert_eq!(select_prefill_candidate(&peers), Some(0));
    }

    #[test]
    fn image_divergence_bounds_ancestors_upgrades_and_waits() {
        use crate::image_prefix::{ImageInterner, sample};

        let mut ids = ImageInterner::default();
        let a = ids
            .identify(&[sample(48, 1), sample(160, 2)])
            .expect("valid spans");
        let b = ids
            .identify(&[sample(48, 1), sample(160, 3)])
            .expect("valid spans");
        let first = PrefixView {
            tokens: &[7; 512],
            images: &a,
            salt: None,
        };
        let second = PrefixView {
            images: &b,
            ..first
        };
        assert_eq!(first.shared(second), 160, "partial restore bound");
        assert_eq!(first.through(160), second.through(160), "safe upgrade");
        assert_ne!(first.through(161), second.through(161), "unsafe upgrade");
        let ancestors =
            compute_shorter_ancestors(&[first.through(160), first.through(161), second]);
        assert_eq!(ancestors, vec![0, 160, 160], "no cross-image ancestry");
        let producer = PrefillPeer {
            images: &a,
            prefill_idx: 0,
            prompt_tokens: first.tokens,
            cache_salt: None,
        };
        let mut peers = [
            producer,
            PrefillPeer {
                images: &b,
                ..producer
            },
        ];
        assert_eq!(
            find_inflight_prefix_producer(1, &peers),
            Some((0, 160)),
            "wait for shared part"
        );
        peers[0].prefill_idx = 160;
        assert_eq!(
            find_inflight_prefix_producer(1, &peers),
            None,
            "no wait beyond divergence"
        );
    }

    #[test]
    fn compute_shorter_ancestors_isolates_salts() {
        let a: Vec<u32> = (0..100).collect();
        let b: Vec<u32> = (0..200).collect();
        let c: Vec<u32> = (0..200).collect();
        let anc = compute_shorter_ancestors(&[
            PrefixView {
                tokens: &a,
                images: &[],
                salt: Some("s1"),
            },
            PrefixView {
                tokens: &b,
                images: &[],
                salt: Some("s1"),
            },
            PrefixView {
                tokens: &c,
                images: &[],
                salt: Some("s2"),
            },
        ]);
        assert_eq!(anc, vec![0, 100, 0]);
    }

    #[test]
    fn everystate_conform_prefix_coalesce_evict_trace() {
        use std::io::Write as _;

        // Drive real `find_inflight_prefix_producer`, `select_prefill_candidate`, and
        // `select_prefix_eviction_victim` through a 2-peer, 2-slot scenario and verify
        // trace conformance against `specs/PrefixCoalesceEvict.tla`.
        let shared: Vec<u32> = (0..256).collect();
        let mut p1_toks = shared.clone();
        p1_toks.push(7001);
        let mut p2_toks = shared;
        p2_toks.push(7002);

        let mut lines = vec![
            r#"{"state":{"evictViolation":false,"saltViolation":false}}"#.to_string(),
            // Admit peer 1 with saltA, then peer 2 with saltA
            r#"{"action":"AdmitPeer","params":[1,"saltA"],"state":{"evictViolation":false,"saltViolation":false}}"#.to_string(),
            r#"{"action":"AdmitPeer","params":[2,"saltA"],"state":{"evictViolation":false,"saltViolation":false}}"#.to_string(),
        ];

        // Real coalescing check: peer 2 awaits peer 1, peer 1 is selected producer.
        let peers = [&p1_toks, &p2_toks].map(|tokens| PrefillPeer {
            images: &[],
            prefill_idx: 0,
            prompt_tokens: tokens,
            cache_salt: Some("saltA"),
        });
        assert_eq!(find_inflight_prefix_producer(1, &peers), Some((0, 256)));
        assert_eq!(select_prefill_candidate(&peers), Some(0));
        lines.push(
            r#"{"action":"WaitOnProducer","params":[2,1],"state":{"saltViolation":false}}"#
                .to_string(),
        );

        // Peer 1 publishes UserBranch into slot 1, waking & upgrading peer 2 to progress 1.
        lines.push(
            r#"{"action":"PublishSharedPrefix","params":[1,"user_branch",1],"state":{"evictViolation":false}}"#
                .to_string(),
        );
        // Peer 1 & 2 finish and recycle; new peer 1 saves a TurnTail into slot 2 (free).
        lines.push(r#"{"action":"FinishPeer","params":[1],"state":{"evictViolation":false}}"#.to_string());
        lines.push(r#"{"action":"FinishPeer","params":[2],"state":{"evictViolation":false}}"#.to_string());
        lines.push(r#"{"action":"RecycleDone","params":[1],"state":{"evictViolation":false}}"#.to_string());
        lines.push(r#"{"action":"AdmitPeer","params":[1,"saltA"],"state":{"evictViolation":false}}"#.to_string());
        lines.push(
            r#"{"action":"PublishSharedPrefix","params":[1,"tail",2],"state":{"evictViolation":false}}"#
                .to_string(),
        );

        // Now cache is full: slot 1 = UserBranch, slot 2 = TurnTail.
        // Real victim selector MUST pick slot 2 (index 1) and spare UserBranch (index 0)!
        let metas = [
            SnapshotMeta {
                len: 256,
                approx_bytes: 1_000_000,
                hit_count: 0,
                last_used: 1,
                kind: PrefixSnapshotKind::UserBranch,
                shorter_ancestor_len: 0,
            },
            SnapshotMeta {
                len: 300,
                approx_bytes: 1_000_000,
                hit_count: 5,
                last_used: 10,
                kind: PrefixSnapshotKind::TurnTail,
                shorter_ancestor_len: 256,
            },
        ];
        let victim_slot = select_prefix_eviction_victim(&metas).expect("cache full") + 1;
        assert_eq!(victim_slot, 2);

        lines.push(r#"{"action":"FinishPeer","params":[1],"state":{"evictViolation":false}}"#.to_string());
        lines.push(r#"{"action":"RecycleDone","params":[1],"state":{"evictViolation":false}}"#.to_string());
        lines.push(r#"{"action":"AdmitPeer","params":[1,"saltA"],"state":{"evictViolation":false}}"#.to_string());
        lines.push(format!(
            r#"{{"action":"PublishSharedPrefix","params":[1,"tail",{victim_slot}],"state":{{"evictViolation":false}}}}"#,
        ));

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/PrefixCoalesceEvict.tla");
        if spec_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-prefix-coalesce-evict-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for l in &lines {
                    writeln!(f, "{l}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-trace"])
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
