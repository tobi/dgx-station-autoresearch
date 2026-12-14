//! Zero-GPU-cost CPU Suffix / Prompt-Lookup Drafter (PLD).
//!
//! Inspired by Magnitude's `suffix.rs`, this module maintains a strictly bounded
//! 32,768-token (`128 KiB`) rolling token ring plus compact 2-way set-associative
//! 4-gram (`64 KiB`) and 3-gram (`32 KiB`) recency hash tables purely on Grace CPU
//! (`0` bytes HBM).
//!
//! - **O(1)** update per prompt or emitted token (`push` / `push_slice`).
//! - **`< 10 µs`** suffix lookup proposing up to `k <= 5` continuation tokens.
//! - **Automatic wraparound eviction**: every stored table entry is an absolute
//!   token position (`abs_pos + 1`, `0` = empty) validated against the live ring
//!   window `[oldest_pos, cur_pos]` before comparing tokens, so overwritten ring
//!   slots can never produce a stale match.
//! - **Greedy-only exactness**: in the scheduler/runner, PLD drafts are verified
//!   only on greedy streams (`temperature <= 1e-4`) against exact target argmax,
//!   producing 100% bit-identical output to plain greedy decode.

use crate::dspark_control::{DSPARK_MAX_K, PldMatchHint};
use crate::nums::id_usize;

/// Rolling token ring capacity (`32,768` tokens = `128 KiB` of `u32`).
pub const SUFFIX_RING_CAP: usize = 32_768;

/// Bitmask for indexing into the power-of-two rolling ring.
const RING_MASK: usize = SUFFIX_RING_CAP - 1;

/// Number of 2-way buckets in the 4-gram hash table (`8,192 * 2 * 4 B = 64 KiB`).
const HASH4_BUCKETS: usize = 8_192;

/// Mask for `HASH4_BUCKETS` (`8,192 - 1`).
const HASH4_MASK: u64 = 8_191;

/// Number of 2-way buckets in the 3-gram hash table (`4,096 * 2 * 4 B = 32 KiB`).
const HASH3_BUCKETS: usize = 4_096;

/// Mask for `HASH3_BUCKETS` (`4,096 - 1`).
const HASH3_MASK: u64 = 4_095;

/// Maximum continuation draft tokens proposed by PLD (matches `DSpark`-5 width).
pub const MAX_PLD_DRAFT_K: usize = DSPARK_MAX_K;

/// A verified suffix / prompt-lookup match proposing `len` continuation tokens (`1..=5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SuffixMatch {
    /// Proposed continuation draft tokens (entries `0..len` are valid).
    pub draft: [u32; MAX_PLD_DRAFT_K],
    /// Number of valid draft tokens in `draft` (`1..=MAX_PLD_DRAFT_K`).
    pub len: usize,
    /// Matched suffix n-gram length (`3` or `4`).
    pub ngram_len: usize,
}

impl SuffixMatch {
    /// Compact hint passed to [`crate::dspark_control::DsparkController`] for competition.
    #[inline]
    #[must_use]
    pub const fn hint(self) -> PldMatchHint {
        PldMatchHint {
            ngram_len: self.ngram_len,
            draft_len: self.len,
        }
    }
}

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^= x >> 33;
    x
}

#[inline]
fn hash4_bucket(t0: u32, t1: u32, t2: u32, t3: u32) -> usize {
    let lo = u64::from(t0) | (u64::from(t1) << 32);
    let hi = u64::from(t2) | (u64::from(t3) << 32);
    let h = mix64(lo ^ mix64(hi.wrapping_add(0x9e37_79b9_7f4a_7c15)));
    usize::try_from(h & HASH4_MASK).unwrap_or(0)
}

#[inline]
fn hash3_bucket(t0: u32, t1: u32, t2: u32) -> usize {
    let lo = u64::from(t0) | (u64::from(t1) << 32);
    let h = mix64(lo ^ u64::from(t2).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    usize::try_from(h & HASH3_MASK).unwrap_or(0)
}

/// Bounded per-sequence CPU suffix / prompt-lookup drafter (`128 KiB` token ring + `96 KiB` index).
#[derive(Debug, Clone)]
pub struct SuffixDrafter {
    /// Rolling 32k-token ring (`ring[abs_pos & RING_MASK]`).
    ring: Box<[u32]>,
    /// 2-way recency-ordered 4-gram index storing `abs_pos + 1` (`0` = empty).
    hash4: Box<[[u32; 2]]>,
    /// 2-way recency-ordered 3-gram index storing `abs_pos + 1` (`0` = empty).
    hash3: Box<[[u32; 2]]>,
    /// Total tokens pushed into this drafter (next write goes to `total_pushed & RING_MASK`).
    total_pushed: u64,
}

impl Default for SuffixDrafter {
    fn default() -> Self {
        Self::new()
    }
}

impl SuffixDrafter {
    /// Allocate an empty bounded suffix drafter (`0` bytes HBM, `224 KiB` CPU heap).
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: vec![0u32; SUFFIX_RING_CAP].into_boxed_slice(),
            hash4: vec![[0u32; 2]; HASH4_BUCKETS].into_boxed_slice(),
            hash3: vec![[0u32; 2]; HASH3_BUCKETS].into_boxed_slice(),
            total_pushed: 0,
        }
    }

    /// Construct a drafter seeded from `prompt_tokens`.
    ///
    /// Only the trailing `<= SUFFIX_RING_CAP` tokens are scanned, keeping seeding `O(min(P, 32k))`
    /// even for 500k–1M token prompts.
    #[must_use]
    pub fn from_prompt(prompt_tokens: &[u32]) -> Self {
        let mut drafter = Self::new();
        let start = prompt_tokens.len().saturating_sub(SUFFIX_RING_CAP);
        drafter.push_slice(&prompt_tokens[start..]);
        drafter
    }

    /// Total tokens pushed into this drafter (including evicted prefix tokens).
    #[inline]
    #[must_use]
    pub const fn total_pushed(&self) -> u64 {
        self.total_pushed
    }

    /// Heap memory footprint in bytes (token ring + 4-gram & 3-gram hash tables).
    #[inline]
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.ring.len() * std::mem::size_of::<u32>()
            + self.hash4.len() * std::mem::size_of::<[u32; 2]>()
            + self.hash3.len() * std::mem::size_of::<[u32; 2]>()
    }

    /// Rolling token ring memory in bytes (`131,072` = `128 KiB`).
    #[inline]
    #[must_use]
    pub fn ring_bytes(&self) -> usize {
        self.ring.len() * std::mem::size_of::<u32>()
    }

    /// Push one token in `O(1)` time.
    ///
    /// Indexes the *previous* end position (`cur - 1`) once `tok` arrives at `cur`, so every
    /// indexed position is guaranteed to have at least one live continuation token and never
    /// wastes a bucket slot on the current lookup suffix itself.
    #[inline]
    pub fn push(&mut self, tok: u32) {
        // Guard against impossible u32 overflow (>4B tokens) by resetting cleanly.
        if self.total_pushed >= u64::from(u32::MAX) - 1 {
            self.reset();
        }
        let cur = self.total_pushed;
        let cur_idx = usize::try_from(cur).unwrap_or(0) & RING_MASK;
        self.ring[cur_idx] = tok;
        self.total_pushed = cur + 1;

        // Index `prev = cur - 1` now that `cur` provides at least 1 continuation token.
        if cur >= 3 {
            let prev = cur - 1;
            let entry = u32::try_from(prev + 1).unwrap_or(0);
            let p_idx = usize::try_from(prev).unwrap_or(0);
            let t2 = self.ring[p_idx & RING_MASK];
            let t1 = self.ring[p_idx.wrapping_sub(1) & RING_MASK];
            let t0 = self.ring[p_idx.wrapping_sub(2) & RING_MASK];
            let b3 = hash3_bucket(t0, t1, t2);
            let slot3 = &mut self.hash3[b3];
            if slot3[0] != entry {
                slot3[1] = slot3[0];
                slot3[0] = entry;
            }

            if prev >= 3 {
                let t_neg1 = self.ring[p_idx.wrapping_sub(3) & RING_MASK];
                let b4 = hash4_bucket(t_neg1, t0, t1, t2);
                let slot4 = &mut self.hash4[b4];
                if slot4[0] != entry {
                    slot4[1] = slot4[0];
                    slot4[0] = entry;
                }
            }
        }
    }

    /// Push a slice of tokens in order (`O(slice.len())`).
    #[inline]
    pub fn push_slice(&mut self, tokens: &[u32]) {
        for &tok in tokens {
            self.push(tok);
        }
    }

    /// Clear all state without reallocating.
    pub fn reset(&mut self) {
        self.hash4.fill([0u32; 2]);
        self.hash3.fill([0u32; 2]);
        self.total_pushed = 0;
    }

    /// Look up the most recent 4-gram (preferred) or 3-gram suffix match ending at the latest
    /// pushed token, proposing up to `max_k.min(MAX_PLD_DRAFT_K)` continuation tokens.
    #[must_use]
    pub fn lookup(&self, max_k: usize) -> Option<SuffixMatch> {
        let cap = max_k.min(MAX_PLD_DRAFT_K);
        if cap == 0 || self.total_pushed < 4 {
            return None;
        }
        let cur = self.total_pushed - 1;
        let oldest = self.total_pushed.saturating_sub(
            u64::try_from(SUFFIX_RING_CAP).unwrap_or(u64::MAX),
        );
        let cur_idx = usize::try_from(cur).unwrap_or(0);
        let s3 = self.ring[cur_idx & RING_MASK];
        let s2 = self.ring[cur_idx.wrapping_sub(1) & RING_MASK];
        let s1 = self.ring[cur_idx.wrapping_sub(2) & RING_MASK];

        // 1. Prefer 4-gram match (most recent valid candidate first).
        if cur >= 4 {
            let s0 = self.ring[cur_idx.wrapping_sub(3) & RING_MASK];
            let b4 = hash4_bucket(s0, s1, s2, s3);
            for &entry in &self.hash4[b4] {
                if entry == 0 {
                    continue;
                }
                let m = u64::from(entry - 1);
                if m >= cur || m < oldest.saturating_add(3) {
                    continue;
                }
                let m_idx = id_usize(entry - 1);
                if self.ring[m_idx & RING_MASK] == s3
                    && self.ring[m_idx.wrapping_sub(1) & RING_MASK] == s2
                    && self.ring[m_idx.wrapping_sub(2) & RING_MASK] == s1
                    && self.ring[m_idx.wrapping_sub(3) & RING_MASK] == s0
                {
                    return Some(self.build_match(m, cur, cap, 4));
                }
            }
        }

        // 2. Fall back to 3-gram match.
        let b3 = hash3_bucket(s1, s2, s3);
        for &entry in &self.hash3[b3] {
            if entry == 0 {
                continue;
            }
            let m = u64::from(entry - 1);
            if m >= cur || m < oldest.saturating_add(2) {
                continue;
            }
            let m_idx = id_usize(entry - 1);
            if self.ring[m_idx & RING_MASK] == s3
                && self.ring[m_idx.wrapping_sub(1) & RING_MASK] == s2
                && self.ring[m_idx.wrapping_sub(2) & RING_MASK] == s1
            {
                return Some(self.build_match(m, cur, cap, 3));
            }
        }

        None
    }

    #[inline]
    fn build_match(&self, m: u64, cur: u64, cap: usize, ngram_len: usize) -> SuffixMatch {
        let avail = usize::try_from(cur - m).unwrap_or(cap).min(cap);
        let mut draft = [0u32; MAX_PLD_DRAFT_K];
        let base = usize::try_from(m + 1).unwrap_or(0);
        for (j, slot) in draft.iter_mut().enumerate().take(avail) {
            *slot = self.ring[base.wrapping_add(j) & RING_MASK];
        }
        SuffixMatch {
            draft,
            len: avail,
            ngram_len,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn four_gram_preferred_over_three_gram_and_recency_wins() {
        let mut sd = SuffixDrafter::new();
        // Earlier 4-gram: [10, 20, 30, 40] -> [100, 101, 102, 103, 104]
        // Later 3-gram only: [99, 20, 30, 40] -> [200, 201, 202]
        // Even later 4-gram: [10, 20, 30, 40] -> [300, 301, 302, 303, 304]
        sd.push_slice(&[
            10, 20, 30, 40, 100, 101, 102, 103, 104, 99, 20, 30, 40, 200, 201, 202, 10, 20, 30,
            40, 300, 301, 302, 303, 304, 7, 8, 10, 20, 30, 40,
        ]);
        let m = sd.lookup(5).expect("expected 4-gram suffix match");
        assert_eq!(m.ngram_len, 4, "4-gram match must take priority over 3-gram");
        assert_eq!(m.len, 5, "should propose 5 continuation tokens");
        assert_eq!(
            m.draft,
            [300, 301, 302, 303, 304],
            "most recent 4-gram occurrence must win"
        );
    }

    #[test]
    fn falls_back_to_three_gram_when_four_gram_absent() {
        let mut sd = SuffixDrafter::new();
        sd.push_slice(&[1, 20, 30, 40, 500, 501, 502, 9, 20, 30, 40]);
        let m = sd.lookup(5).expect("expected 3-gram fallback match");
        assert_eq!(m.ngram_len, 3, "should fall back to 3-gram");
        assert_eq!(m.len, 5, "should copy up to 5 continuation tokens");
        assert_eq!(
            &m.draft[..3],
            &[500, 501, 502],
            "first 3 continuation tokens must match"
        );
    }

    #[test]
    fn ring_wraparound_evicts_stale_entries_cleanly() {
        let mut sd = SuffixDrafter::new();
        // Insert a unique 4-gram right at the start of the stream.
        let needle = [900_001u32, 900_002, 900_003, 900_004];
        sd.push_slice(&needle);
        sd.push_slice(&[777, 778, 779, 780, 781]);

        // Push SUFFIX_RING_CAP distinct filler tokens so the original needle is completely evicted.
        for i in 0..SUFFIX_RING_CAP {
            let tok = u32::try_from(10_000 + i).unwrap_or(10_000);
            sd.push(tok);
        }
        // Now push the needle again at the tail — the old hash entry is stale and must NOT match!
        sd.push_slice(&needle);
        assert!(
            sd.lookup(5).is_none(),
            "stale pre-wraparound hash entry must be evicted and return None"
        );

        // Push a fresh continuation and then repeat the needle: now it MUST match the fresh copy!
        sd.push_slice(&[888, 889, 890, 891, 892]);
        sd.push_slice(&needle);
        let m = sd.lookup(5).expect("fresh post-wraparound needle must match");
        assert_eq!(m.ngram_len, 4, "fresh match should be a 4-gram");
        assert_eq!(
            m.draft,
            [888, 889, 890, 891, 892],
            "fresh continuation tokens must be returned after wraparound"
        );
    }

    #[test]
    fn memory_bound_is_strictly_constant_across_long_prompts() {
        let long_prompt: Vec<u32> = (0..100_000u32).map(|i| i % 50_000).collect();
        let sd = SuffixDrafter::from_prompt(&long_prompt);
        assert_eq!(
            sd.ring_bytes(),
            128 * 1024,
            "rolling token ring must be exactly 128 KiB (32,768 x u32)"
        );
        assert!(
            sd.heap_bytes() <= 256 * 1024,
            "total per-sequence PLD memory ({} B) must stay strictly bounded <= 256 KiB",
            sd.heap_bytes()
        );
        assert_eq!(
            sd.total_pushed(),
            u64::try_from(SUFFIX_RING_CAP).unwrap_or(0),
            "from_prompt should only scan trailing 32k window on >32k prompts"
        );
    }

    #[test]
    fn repeated_code_json_edit_lookup_is_under_ten_microseconds() {
        // Simulate a 16k-token multi-turn code/JSON edit prompt with repeated struct & tool spans.
        let mut prompt = Vec::with_capacity(16_384);
        for block in 0..512u32 {
            // Repeated JSON tool-call boilerplate + file edit span
            prompt.extend_from_slice(&[
                101, 102, 103, 104, 200 + (block % 16), 301, 302, 303, 304, 305, 401, 402, 403,
                404, 500 + (block % 32), 601, 602, 603, 604, 605, 701, 702, 703, 704, 705, 801,
                802, 803, 804, 805, 901, 902,
            ]);
        }
        // End with a repeated code/JSON edit prefix
        prompt.extend_from_slice(&[301, 302, 303, 304]);
        let sd = SuffixDrafter::from_prompt(&prompt);

        // Warmup + timed 10,000 lookups
        let first = sd.lookup(5).expect("expected repeated code/JSON edit match");
        assert_eq!(first.ngram_len, 4, "expected 4-gram match on repeated JSON span");
        assert_eq!(
            first.draft,
            [305, 401, 402, 403, 404],
            "expected exact continuation of repeated code/JSON span"
        );

        let iters = 10_000u32;
        let t0 = Instant::now();
        let mut acc = 0usize;
        for _ in 0..iters {
            if let Some(m) = sd.lookup(5) {
                acc = acc.wrapping_add(m.len);
            }
        }
        let elapsed_ns = t0.elapsed().as_nanos();
        let per_lookup_ns = elapsed_ns / u128::from(iters);
        assert_eq!(acc, usize::try_from(iters).unwrap_or(0) * 5, "all lookups must hit");
        assert!(
            per_lookup_ns < 10_000,
            "average lookup took {per_lookup_ns} ns (>= 10 us budget!)"
        );
    }
}
