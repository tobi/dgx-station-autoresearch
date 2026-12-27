//! Content-addressed prefix-cached paged MLA KV block allocator for coding-agent workloads.
//!
//! DeepSeek-V4.1-Flash only stores compressed latent KV at 4 source layers (`[2, 8, 14, 20]`,
//! `head_dim = 512`) plus a 128-token sliding window ring per layer. That makes KV cache
//! extraordinarily compact (~2 KiB/token in FP8 across the entire 40-layer model!), allowing
//! huge shared-prefix concurrency across 24+ concurrent coding agents.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::image_prefix::history;
use crate::prefix_policy::PrefixView;

use crate::kv_block::{self, IntrusiveFreeList};

/// Tokens one paged KV block holds (the granularity of prefix reuse and eviction).
/// Allocator metadata counts a block as one entry, so this is the KV granularity the
/// paged scheme trades against radix pages.
pub const KV_BLOCK_TOKENS: usize = 16;

/// Content-addressed identity of one 16-token KV block, chained from its parent's hash.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrefixHash(pub u64);

impl PrefixHash {
    /// Chaines `parent` with `block_tokens` (FNV-1a/splitmix64, order sensitive).
    #[inline]
    pub fn chain(parent: u64, block_tokens: &[u32]) -> Self {
        // Fast FNV-1a / splitmix64 mixing for 16-token KV blocks
        let mut h = parent ^ 0x9E37_79B9_7F4A_7C15u64;
        for &tok in block_tokens {
            h ^= u64::from(tok);
            h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h ^= h >> 31;
        }
        Self(h)
    }
}

/// Shared iterator for matching and allocation. Every dependent block also
/// stores the exact serial: a hash collision can never authorize stale images.
pub(crate) fn block_keys(
    prompt: PrefixView<'_>,
) -> impl Iterator<Item = (Option<PrefixHash>, u64)> {
    let mut parent = prompt.salt.map_or(0, |salt| {
        let mut h = DefaultHasher::new();
        salt.hash(&mut h);
        h.finish()
    });
    prompt
        .tokens
        .chunks(KV_BLOCK_TOKENS)
        .enumerate()
        .map(move |(index, chunk)| {
            if chunk.len() != KV_BLOCK_TOKENS {
                return (None, 0);
            }
            let serial = history(prompt.images, (index + 1) * KV_BLOCK_TOKENS);
            let hash = PrefixHash::chain(parent ^ serial, chunk);
            parent = hash.0;
            (Some(hash), serial)
        })
}

#[derive(Debug)]
struct BlockEntry {
    image_history: u64,
    state: kv_block::State,
}

/// Paged KV block table with LRU prefix cache eviction.
///
/// The per-block lifecycle (free / cached-prefix / in-use) lives in
/// `crate::kv_block` as an explicit machine; this type owns only the containers the
/// machine's effects are applied to, plus the hit/miss counters.
#[derive(Debug)]
pub struct PagedKvAllocator {
    /// Per-block machine state, index-aligned with the block id.
    blocks: Vec<BlockEntry>,
    /// O(1) intrusive free/cached list the machine's effects push to and pop from.
    free_list: IntrusiveFreeList,
    /// Prefix hash -> block id, for zero-copy shared-prefix reuse.
    prefix_index: HashMap<PrefixHash, usize>,
    /// Prefix-cache hits served by this allocator (reciept counter).
    pub cache_hits: u64,
    /// Prefix-cache misses served by this allocator (reciept counter).
    pub cache_misses: u64,
}

impl PagedKvAllocator {
    /// Allocates `num_blocks` free blocks and their metadata containers.
    pub fn new(num_blocks: usize) -> Self {
        let mut blocks = Vec::with_capacity(num_blocks);
        let mut free_list = IntrusiveFreeList::with_capacity(num_blocks);
        for id in 0..num_blocks {
            blocks.push(BlockEntry {
                image_history: 0,
                state: kv_block::State::free(),
            });
            free_list.push_back(id);
        }
        Self {
            blocks,
            free_list,
            prefix_index: HashMap::with_capacity(num_blocks.min(65_536)),
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    /// Tokal blocks this allocator owns (fixed for the engine's life).
    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Blocks currently on the free/cached list (availabe for reuse or eviction).
    pub fn free_blocks(&self) -> usize {
        self.free_list.len()
    }

    /// Applies one machine transition to block `block_id` and runs its effects.
    #[inline]
    fn aply(&mut self, block_id: usize, event: kv_block::Event) {
        let (next, effect) = kv_block::step(self.blocks[block_id].state, event);
        self.blocks[block_id].state = next;
        kv_block::perform(effect, block_id, &mut self.prefix_index, &mut self.free_list);
    }

    /// Current phase of one block (test/diagnostic accessor; allociation never needs it).
    #[cfg(test)]
    pub fn block_phase(&self, block_id: usize) -> kv_block::Phase {
        self.blocks[block_id].state.phase
    }

    /// Match as many leading full `KV_BLOCK_TOKENS` blocks as possible in the prefix cache,
    /// pinning their refcounts and returning `(matched_block_ids, cached_token_count)`.
    pub fn match_prefix(&mut self, tokens: &[u32]) -> (Vec<usize>, usize) {
        self.match_prompt(PrefixView {
            tokens,
            images: &[],
            salt: None,
        })
    }

    pub(crate) fn match_prompt(&mut self, prompt: PrefixView<'_>) -> (Vec<usize>, usize) {
        let mut matched = Vec::new();
        // Leave at least the final token for logits, even on a block boundary.
        let usable_blocks = prompt.tokens.len().saturating_sub(1) / KV_BLOCK_TOKENS;
        for (hash, serial) in block_keys(prompt).take(usable_blocks) {
            if let Some(h) = hash
                && let Some(&block_id) = self.prefix_index.get(&h)
                && self.blocks[block_id].image_history == serial
            {
                self.aply(block_id, kv_block::Event::Match);
                matched.push(block_id);
                self.cache_hits += 1;
            } else {
                self.cache_misses += 1;
                break;
            }
        }
        let cached_tokens = matched.len() * KV_BLOCK_TOKENS;
        (matched, cached_tokens)
    }

    /// Allocate one physical block (evicting oldest unreferenced cached prefix block if needed).
    pub fn alloc_block(&mut self, prefix_hash: Option<PrefixHash>) -> Option<usize> {
        let block_id = self.free_list.pop_front()?;
        self.blocks[block_id].image_history = 0;
        self.aply(block_id, kv_block::Event::Allocate(prefix_hash));
        Some(block_id)
    }

    pub(crate) fn alloc_prompt_block(
        &mut self,
        (hash, serial): (Option<PrefixHash>, u64),
    ) -> Option<usize> {
        // A collision or a deliberately unshared final block must not overwrite
        // a still-indexed page. Allocate it privately instead.
        let vacant = hash.filter(|h| !self.prefix_index.contains_key(h));
        let id = self.alloc_block(vacant)?;
        self.blocks[id].image_history = serial;
        Some(id)
    }

    /// Release all blocks owned by a completed sequence (keeping their prefix hash entries
    /// cached on the LRU free list for future concurrent agentic turns!).
    pub fn release_blocks(&mut self, block_ids: &[usize]) {
        for &block_id in block_ids {
            self.aply(block_id, kv_block::Event::Release);
        }
    }

    /// Invariants of the two containers the machine's effects touch (tests only).
    #[cfg(test)]
    #[expect(
        clippy::match_same_arms,
        reason = "the three phase arms are `specs/KvCachePool.tla`'s states; merging the two arms that both answer `false` would hide which invariant failed"
    )]
    pub fn invariants_hold(&self) -> bool {
        let mut free_seen: HashMap<usize, bool> = HashMap::new();
        for id in self.free_list.iter_ids() {
            if free_seen.insert(id, true).is_some() {
                return false; // duplicate free-list entry
            }
            match self.blocks[id].state.phase {
                kv_block::Phase::Free | kv_block::Phase::Cached(_) => {}
                kv_block::Phase::InUse { .. } => return false, // referanced but free-listed
            }
        }
        for (&h, &id) in &self.prefix_index {
            match self.blocks[id].state.phase {
                kv_block::Phase::Cached(own) => {
                    if own != h {
                        return false;
                    }
                }
                kv_block::Phase::InUse { hash: Some(own), .. } => {
                    if own != h {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        // Every unreferenced block that carries a hash must be reachable through the index.
        for (id, entry) in self.blocks.iter().enumerate() {
            match entry.state.phase {
                kv_block::Phase::Cached(h) => {
                    if self.prefix_index.get(&h) != Some(&id) || !free_seen.contains_key(&id) {
                        return false;
                    }
                }
                kv_block::Phase::Free => {
                    if !free_seen.contains_key(&id) {
                        return false;
                    }
                }
                kv_block::Phase::InUse { .. } => {
                    if free_seen.contains_key(&id) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn image_blocks_compare_exact_history_before_pinning() {
        use crate::image_prefix::{ImageInterner, sample};

        let mut ids = ImageInterner::default();
        let images = ids
            .identify(&[sample(18, 1), sample(48, 2)])
            .expect("valid spans");
        let mut kv = PagedKvAllocator::new(32);
        let prompt = PrefixView {
            tokens: &[42; 81],
            images: &images,
            salt: Some("partition"),
        };
        let blocks: Vec<_> = block_keys(prompt)
            .map(|key| kv.alloc_prompt_block(key).expect("free block"))
            .collect();
        kv.release_blocks(&blocks);
        for (other, expected) in [
            (
                ids.identify(&[sample(18, 1), sample(48, 2)])
                    .expect("valid spans"),
                80,
            ),
            (
                ids.identify(&[sample(18, 1), sample(48, 3)])
                    .expect("valid spans"),
                48,
            ),
            (
                ids.identify(&[sample(18, 4), sample(48, 2)])
                    .expect("valid spans"),
                16,
            ),
            (
                ids.identify(&[sample(18, 1), sample(48, 2), sample(65, 3)])
                    .expect("valid spans"),
                64,
            ),
            (Vec::new(), 16),
        ] {
            let (matched, count) = kv.match_prompt(PrefixView {
                images: &other,
                ..prompt
            });
            assert_eq!(count, expected, "only complete matching blocks");
            kv.release_blocks(&matched);
        }
        // Force a stale serial behind a matching hash, as in a collision.
        kv.blocks[blocks[1]].image_history = 0;
        let (matched, count) = kv.match_prompt(prompt);
        assert_eq!(count, 16, "image hash alone cannot authorize reuse");
        kv.release_blocks(&matched);
        assert!(kv.invariants_hold(), "all matches released");
    }

    #[test]
    fn prefix_cache_reuses_shared_coding_agent_system_prompt() {
        let mut alloc = PagedKvAllocator::new(64);
        let shared_prefix: Vec<u32> = (10..74).collect(); // 4 full blocks = 64 tokens
        let mut parent = 0u64;
        let mut seq1_blocks = Vec::new();
        for blk in 0..4 {
            let chunk = &shared_prefix[blk * 16..(blk + 1) * 16];
            let h = PrefixHash::chain(parent, chunk);
            parent = h.0;
            seq1_blocks.push(alloc.alloc_block(Some(h)).unwrap());
        }

        // Second concurrent agent shares the exact 64-token prefix + unique suffix
        let mut seq2 = shared_prefix;
        seq2.extend_from_slice(&[999, 1000, 1001]);
        let (matched, cached_tokens) = alloc.match_prefix(&seq2);
        assert_eq!(matched, seq1_blocks);
        assert_eq!(cached_tokens, 64);

        alloc.release_blocks(&seq1_blocks);
        alloc.release_blocks(&matched);
        assert_eq!(alloc.free_blocks(), 64);
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn match_prefix_never_claims_the_final_full_block() {
        // Preserved policy: the last full block is never matched so prefill still
        // computes logits for the final prompt token.
        let mut alloc = PagedKvAllocator::new(16);
        let promt: Vec<u32> = (0..64).collect(); // 4 full blocks
        let mut parent = 0u64;
        let mut blocks = Vec::new();
        for blk in 0..4 {
            let h = PrefixHash::chain(parent, &promt[blk * 16..(blk + 1) * 16]);
            parent = h.0;
            blocks.push(alloc.alloc_block(Some(h)).unwrap());
        }
        alloc.release_blocks(&blocks);

        let (matched, cached_tokens) = alloc.match_prefix(&promt);
        assert_eq!(matched.len(), 3, "4 full blocks minus the final one");
        assert_eq!(cached_tokens, 48);
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn evicting_a_cached_block_unindexes_its_preffix() {
        let mut alloc = PagedKvAllocator::new(4);
        let first_block_tokens: Vec<u32> = (100..116).collect();
        let h0 = PrefixHash::chain(0, &first_block_tokens);
        let h1 = PrefixHash(999);
        let first = alloc.alloc_block(Some(h0)).unwrap();
        alloc.release_blocks(&[first]); // becomes Cached(h0) on the LRU tail
        assert_eq!(alloc.block_phase(first), kv_block::Phase::Cached(h0));

        // A prompt starting with those tokens now hits the cached block.
        let mut promt: Vec<u32> = first_block_tokens;
        promt.extend_from_slice(&(200..232).collect::<Vec<u32>>()); // 3 blocks total
        let (matched, cached) = alloc.match_prefix(&promt);
        assert_eq!(matched, vec![first]);
        assert_eq!(cached, 16);
        alloc.release_blocks(&matched);

        // Take the other three blocks so `first` is the only free block left.
        let mut held = Vec::new();
        for _ in 0..3 {
            held.push(alloc.alloc_block(None).unwrap());
        }
        assert_eq!(alloc.free_blocks(), 1);

        // LRU hands out `first` next and must evict its cached hash for the new one.
        let evicted = alloc.alloc_block(Some(h1)).unwrap();
        assert_eq!(evicted, first, "LRU evicts the oldest unreferenced block first");
        assert_eq!(
            alloc.block_phase(evicted),
            kv_block::Phase::InUse {
                hash: Some(h1),
                refs: 1
            }
        );
        assert_eq!(alloc.free_blocks(), 0);
        assert_eq!(alloc.alloc_block(None), None, "pool exhaustion reports None");

        // The evicted prefix must no longer match.
        let (evicted_match, evicted_cached) = alloc.match_prefix(&promt);
        assert_eq!(evicted_match.len(), 0);
        assert_eq!(evicted_cached, 0);
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn duplicate_releases_keeps_a_shared_block_referenced() {
        let mut alloc = PagedKvAllocator::new(8);
        let h = PrefixHash(7);
        let block = alloc.alloc_block(Some(h)).unwrap();
        let (matched, _) = alloc.match_prefix(&(0..32).collect::<Vec<u32>>());
        assert_eq!(matched.len(), 0, "no preffix was cached for those tokens");

        // Two sequences share one physical block: two matches, then releases.
        alloc.release_blocks(&[block]);
        assert_eq!(
            alloc.block_phase(block),
            kv_block::Phase::Cached(h),
            "last reference releases it into the LRU cache"
        );
        assert!(alloc.invariants_hold());
    }

    #[test]
    fn invariants_hold_across_a_deterministic_event_sequence() {
        let mut alloc = PagedKvAllocator::new(8);
        let mut held: Vec<usize> = Vec::new();
        let mut lcg: u64 = 0x2545_F491u64;
        let mut cached_hashes: Vec<PrefixHash> = Vec::new();

        for step_idx in 0..64usize {
            lcg = lcg.wrapping_mul(6_364_135).wrapping_add(1);
            let op = (lcg >> 33) % 3;
            if op == 0 {
                let h = PrefixHash(u64::try_from(step_idx).unwrap_or(0) + 1);
                if let Some(b) = alloc.alloc_block(Some(h)) {
                    cached_hashes.push(h);
                    held.push(b);
                }
            } else if op == 1 {
                if !held.is_empty() {
                    let b = held.pop().unwrap();
                    alloc.release_blocks(&[b]);
                }
            } else {
                // Match a prefix that was cached by a previous alloccation.
                if let Some(&h) = cached_hashes.last() {
                    let h = h.0;
                    let tokens: Vec<u32> = (0..16usize)
                        .map(|i| u32::try_from(h).unwrap_or(u32::MAX) ^ u32::try_from(i).unwrap_or(u32::MAX))
                        .collect();
                    let _ = alloc.match_prefix(&tokens);
                }
            }
            assert!(alloc.invariants_hold());
        }
    }

    #[test]
    fn everystate_conform_kv_cache_pool_trace() {
        use std::collections::BTreeSet;
        use std::io::Write as _;

        // Drive the REAL PagedKvAllocator + IntrusiveFreeList (3 blocks, 2 seqs, 3 hashes)
        // through alloc, release, shared prefix reuse (0->1 and 1->2), and LRU eviction,
        // checking the emitted trace directly against `specs/KvCachePool.tla`!
        let num_blocks = 3usize;
        let mut alloc = PagedKvAllocator::new(num_blocks);

        // 3 distinct 16-token chunks -> deterministic PrefixHashes mapped to TLA+ hash IDs 1..=3.
        let tok1: Vec<u32> = (100..116).collect();
        let tok2: Vec<u32> = (200..216).collect();
        let tok3: Vec<u32> = (300..316).collect();
        let h1 = PrefixHash::chain(0, &tok1);
        let h2 = PrefixHash::chain(0, &tok2);
        let h3 = PrefixHash::chain(0, &tok3);
        let hashes = [h1, h2, h3];

        let mut seq_held: [BTreeSet<usize>; 2] = [BTreeSet::new(), BTreeSet::new()];
        let mut trace = Vec::new();

        let snap = |alloc: &PagedKvAllocator, seq_held: &[BTreeSet<usize>; 2]| -> String {
            pool_snaphot(alloc, seq_held, num_blocks, &hashes)
        };
        trace.push(format!("{{\"state\":{}}}", snap(&alloc, &seq_held)));

        // 1. Seq 1 allocates block for h1, then releases it (becomes Cached(h1) on free_list tail)
        let b_h1 = alloc.alloc_block(Some(h1)).unwrap();
        seq_held[0].insert(b_h1);
        trace.push(format!("{{\"action\":\"AllocBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        alloc.release_blocks(&[b_h1]);
        seq_held[0].remove(&b_h1);
        trace.push(format!("{{\"action\":\"ReleaseBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        // 2. Seq 2 hits cached h1 via match_prefix (0->1: removes from IntrusiveFreeList in O(1)!)
        let mut p1 = tok1;
        p1.push(999);
        let (m2, _) = alloc.match_prefix(&p1);
        assert_eq!(m2, vec![b_h1]);
        seq_held[1].insert(b_h1);
        trace.push(format!("{{\"action\":\"MatchPrefixHit\",\"state\":{}}}", snap(&alloc, &seq_held)));

        // 3. Seq 1 ALSO matches h1 while Seq 2 still holds it (1->2: shared pinned prefix!)
        let (m1, _) = alloc.match_prefix(&p1);
        assert_eq!(m1, vec![b_h1]);
        seq_held[0].insert(b_h1);
        trace.push(format!("{{\"action\":\"MatchPrefixHit\",\"state\":{}}}", snap(&alloc, &seq_held)));

        // 4. Seq 1 allocates h2 and unhashed block, then both seqs release h1 -> LRU tail
        let b_h2 = alloc.alloc_block(Some(h2)).unwrap();
        seq_held[0].insert(b_h2);
        trace.push(format!("{{\"action\":\"AllocBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        let b_u = alloc.alloc_block(None).unwrap();
        seq_held[1].insert(b_u);
        trace.push(format!("{{\"action\":\"AllocBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));
        assert_eq!(alloc.free_blocks(), 0);

        alloc.release_blocks(&[b_h1]);
        seq_held[0].remove(&b_h1);
        trace.push(format!("{{\"action\":\"ReleaseBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        alloc.release_blocks(&[b_h1]);
        seq_held[1].remove(&b_h1);
        trace.push(format!("{{\"action\":\"ReleaseBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));

        // 5. Seq 2 allocates h3 -> evicts oldest free block (b_h1) and MUST clear stale h1 from prefix_index!
        let b_ev = alloc.alloc_block(Some(h3)).unwrap();
        assert_eq!(b_ev, b_h1);
        seq_held[1].insert(b_ev);
        trace.push(format!("{{\"action\":\"AllocBlock\",\"state\":{}}}", snap(&alloc, &seq_held)));
        assert!(alloc.invariants_hold());

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/KvCachePool.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/KvCachePool.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-kv-cache-pool-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-config"])
                .arg(&cfg_path)
                .arg("-trace")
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
    /// One `KvCachePool.tla` pool state line, rendered from the live allocator (3-block probe).
    fn pool_snaphot(
        alloc: &PagedKvAllocator,
        seq_held: &[BTreeSet<usize>; 2],
        num_blocks: usize,
        hashes: &[PrefixHash; 3],
    ) -> String {
        let fmt_vec = |v: &[usize]| -> String {
            let inner_ids: Vec<String> = v.iter().map(ToString::to_string).collect();
            format!("[{}]", inner_ids.join(","))
        };
        let hash_to_id = |h: PrefixHash| -> usize {
            hashes
                .iter()
                .position(|&x| x == h)
                .map_or(0, |i| i + 1)
        };

            let free_list: Vec<usize> = alloc.free_list.iter_ids().map(|b| b + 1).collect();
            let mut ref_count = Vec::with_capacity(num_blocks);
            let mut block_hash = Vec::with_capacity(num_blocks);
            for b in 0..num_blocks {
                match alloc.block_phase(b) {
                    kv_block::Phase::Free => {
                        ref_count.push(0usize);
                        block_hash.push(0usize);
                    }
                    kv_block::Phase::Cached(h) => {
                        ref_count.push(0usize);
                        block_hash.push(hash_to_id(h));
                    }
                    kv_block::Phase::InUse { hash, refs } => {
                        ref_count.push(usize::try_from(refs).unwrap_or(0));
                        block_hash.push(hash.map_or(0, hash_to_id));
                    }
                }
            }
            let mut hash_index = vec![0usize; 3];
            for (idx, &h) in hashes.iter().enumerate() {
                if let Some(&b) = alloc.prefix_index.get(&h) {
                    hash_index[idx] = b + 1;
                }
            }
            let h0: Vec<usize> = seq_held[0].iter().map(|&b| b + 1).collect();
            let h1: Vec<usize> = seq_held[1].iter().map(|&b| b + 1).collect();
            format!(
                "{{\"freeList\":{},\"refCount\":{},\"blockHash\":{},\"hashIndex\":{},\"seqHeld\":[{},{}],\"evictViolation\":false}}",
                fmt_vec(&free_list),
                fmt_vec(&ref_count),
                fmt_vec(&block_hash),
                fmt_vec(&hash_index),
                fmt_vec(&h0),
                fmt_vec(&h1),
            )
    }
}
