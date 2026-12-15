//! Pure-Rust `llguidance` JSON & JSON-Schema constrained decoding FSM.
//!
//! Computes exact per-step allowed-token bitmasks (`[ceil(VOCAB_SIZE / 32)]` `u32`s)
//! on Grace CPU in ~30-50 us so `ds_apply_logit_mask_f32` masks disallowed tokens to `-inf`
//! before sampling. Reasoning inside `<think>...</think>` remains unconstrained; the JSON
//! constraint engages automatically once `</think>` is emitted (or immediately when thinking
//! is disabled).
//!
//! Includes:
//! - A bounded LRU cache of compiled `llguidance` `Matcher` templates keyed by canonical
//!   `(constraint_kind, payload_hash, payload)` so repeated tool/JSON schemas reuse the
//!   compiled grammar in microseconds without recompiling.
//! - Static greedy-exactness certification (`GrammarCertification`) that analyzes literal
//!   and structural token-boundary properties against the active `TokTrie` to detect
//!   greedy-lexing token-merge / prefix collisions (strictly advisory/diagnostic; valid
//!   schemas are never rejected and always retain exact runtime `llguidance` masking).

use std::collections::HashMap;
use std::fmt;
use std::path::Path;
use std::sync::Arc;
use std::thread;

use anyhow::{Context, Result, anyhow};
use ds_config::ds41;
use ds_frontend::StructuredOutputSpec;
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use llguidance::{Matcher, ParserFactory};
use parking_lot::Mutex;
use toktrie::{TokEnv, TokTrie};
use toktrie_hf_tokenizers::ByteTokenizer;

/// Number of `u32` bitmask words required to cover `ds41::VOCAB_SIZE`.
pub const LOGIT_MASK_WORDS: usize = ds41::VOCAB_SIZE.div_ceil(32);

/// Builds a static all-ones `[LOGIT_MASK_WORDS]` bitmask with every token ID in
/// `suppressed_tokens` cleared to `0` (disallowed).
///
/// Returns `None` when `suppressed_tokens` is empty so unconstrained streams incur zero
/// mask allocation or kernel overhead. Out-of-range token IDs (`>= ds41::VOCAB_SIZE`) are
/// ignored defensively.
#[must_use]
pub fn build_suppression_mask(suppressed_tokens: &[u32]) -> Option<Vec<u32>> {
    if suppressed_tokens.is_empty() {
        return None;
    }
    let mut mask = vec![u32::MAX; LOGIT_MASK_WORDS];
    for &tok in suppressed_tokens {
        let idx = usize::try_from(tok).unwrap_or(usize::MAX);
        if idx < ds41::VOCAB_SIZE {
            mask[idx >> 5] &= !(1u32 << (idx & 31));
        }
    }
    Some(mask)
}

/// Bitwise-ANDs a static suppression bitmask into `mask` in place so both constraints hold.
#[inline]
pub fn apply_suppression_mask_in_place(mask: &mut [u32], suppression: &[u32]) {
    for (dst, &sup) in mask.iter_mut().zip(suppression.iter()) {
        *dst &= sup;
    }
}

/// Returns whether `token_id` is allowed (bit == 1) in a `LOGIT_MASK_WORDS` bitmask.
#[inline]
#[must_use]
pub fn is_token_allowed(mask: &[u32], token_id: u32) -> bool {
    let Ok(idx) = usize::try_from(token_id) else {
        return false;
    };
    let word_idx = idx >> 5;
    if word_idx >= mask.len() {
        return false;
    }
    ((mask[word_idx] >> (idx & 31)) & 1) != 0
}

/// Default maximum number of compiled `llguidance` grammar templates held in the LRU cache.
pub const DEFAULT_GRAMMAR_CACHE_CAPACITY: usize = 64;

/// Maximum JSON Schema nesting depth explored by static greedy-exactness certification.
const MAX_CERTIFY_DEPTH: usize = 16;

/// Maximum number of finite literal values expanded per schema node during certification.
const MAX_CERTIFY_LITERALS: usize = 128;

/// Whether the request is generating inside a `<think>...</think>` reasoning block first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ThinkingMode {
    /// No `<think>` block; JSON constraint engages immediately at token 0.
    Disabled,
    /// `<think>...</think>` is enabled; JSON constraint engages after `</think>`.
    Enabled,
}

/// Explicit lifecycle phase of a per-request structured-output constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConstraintPhase {
    /// Thinking is enabled and `</think>` has not been emitted yet; logits are unconstrained.
    WaitingForThinkClose,
    /// JSON / JSON-Schema grammar mask is actively constraining every decode step.
    Active,
    /// Grammar reached a terminal accepting/stopped state or EOS was emitted.
    Done,
}

impl ConstraintPhase {
    /// Returns the TLA+ state name used by `specs/StructuredOutput.tla`.
    #[must_use]
    pub fn as_tla_str(self) -> &'static str {
        match self {
            Self::WaitingForThinkClose => "waiting_think",
            Self::Active => "active",
            Self::Done => "done",
        }
    }
}

/// Kind of structured-output grammar stored in the compiled grammar cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ConstraintKind {
    /// Unconstrained JSON object (`{"type": "json_object"}`).
    JsonObject,
    /// Explicit JSON Schema (`json_schema` / `guided_json`).
    JsonSchema,
    /// Regular-expression grammar constraint.
    Regex,
    /// Lark context-free grammar constraint.
    Lark,
}

impl ConstraintKind {
    const fn tag_byte(self) -> u8 {
        match self {
            Self::JsonObject => 1,
            Self::JsonSchema => 2,
            Self::Regex => 3,
            Self::Lark => 4,
        }
    }
}

/// Canonical cache key `(constraint_kind, payload_hash, payload)` for compiled grammars.
#[derive(Debug, Clone, Eq)]
pub struct GrammarCacheKey {
    kind: ConstraintKind,
    payload_hash: u64,
    payload: Arc<str>,
}

impl PartialEq for GrammarCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.payload_hash == other.payload_hash
            && self.kind == other.kind
            && self.payload == other.payload
    }
}

impl std::hash::Hash for GrammarCacheKey {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.payload_hash.hash(state);
        self.kind.hash(state);
        self.payload.hash(state);
    }
}

impl GrammarCacheKey {
    /// Builds a canonical key from an explicit kind and canonical payload string.
    #[must_use]
    pub fn new(kind: ConstraintKind, canonical_payload: impl Into<Arc<str>>) -> Self {
        let payload: Arc<str> = canonical_payload.into();
        let payload_hash = fnv1a_64(kind, &payload);
        Self {
            kind,
            payload_hash,
            payload,
        }
    }

    /// Builds a canonical key for a [`StructuredOutputSpec`], normalizing JSON object key order.
    #[must_use]
    pub fn from_spec(spec: &StructuredOutputSpec) -> Self {
        match spec {
            StructuredOutputSpec::JsonSchema(v) => {
                let mut canonical = String::new();
                write_canonical_json(v, &mut canonical);
                Self::new(ConstraintKind::JsonSchema, canonical)
            }
            StructuredOutputSpec::JsonObject | _ => Self::new(ConstraintKind::JsonObject, "{}"),
        }
    }

    /// Grammar constraint kind.
    #[must_use]
    pub const fn kind(&self) -> ConstraintKind {
        self.kind
    }

    /// Deterministic 64-bit FNV-1a hash of `(kind, payload)`.
    #[must_use]
    pub const fn payload_hash(&self) -> u64 {
        self.payload_hash
    }

    /// Canonical serialized grammar payload.
    #[must_use]
    pub fn payload(&self) -> &str {
        &self.payload
    }
}

/// Runtime hit/miss/eviction counters for the compiled `llguidance` grammar LRU cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GrammarCacheStats {
    /// Number of constraint builds satisfied by cloning a cached compiled template.
    pub hits: u64,
    /// Number of constraint builds that required fresh `llguidance` compilation.
    pub misses: u64,
    /// Number of least-recently-used compiled templates evicted to stay within capacity.
    pub evictions: u64,
    /// Current number of cached compiled templates.
    pub entries: usize,
    /// Configured maximum cache capacity.
    pub capacity: usize,
}

/// Specific greedy-lexing boundary collision detected during static certification.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct BoundaryCollision {
    /// Human-readable location in the schema or grammar.
    pub context: String,
    /// Left literal or delimiter immediately before the boundary.
    pub left: String,
    /// Right literal or delimiter immediately after the boundary (empty for prefix collisions).
    pub right: String,
    /// Diagnostic explanation of the greedy-lexing mismatch.
    pub detail: String,
}

/// Reason why a grammar requires exact runtime `llguidance` masking rather than static certification.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum CertificationFallbackReason {
    /// Schema/grammar contains open-ended constructs (e.g. unconstrained `object`, free-form
    /// `string`, regex `pattern`, `$ref`, or `additionalProperties != false`).
    OpenEndedConstruct {
        /// Diagnostic description of the open-ended construct.
        detail: String,
    },
    /// One or more static grammar boundaries exhibit greedy-lexing token-merge or prefix
    /// collisions in the active `TokTrie`.
    TokenBoundaryCollisions {
        /// Deterministic list of detected collisions.
        collisions: Vec<BoundaryCollision>,
    },
}

/// Result of static greedy-exactness certification for a grammar against the active tokenizer.
///
/// Certification is strictly advisory/diagnostic: valid user JSON/regex/lark schemas are never
/// rejected, and `NeedsRuntimeMask` guarantees exact per-step `llguidance` masking at runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum GrammarCertification {
    /// Every static literal and delimiter boundary preserves exact greedy tokenization.
    CertifiedExact {
        /// Number of static boundary transitions verified against the tokenizer trie.
        checked_boundaries: usize,
    },
    /// Grammar requires exact runtime `llguidance` token masking.
    NeedsRuntimeMask {
        /// Deterministic diagnostic reason why runtime masking is needed.
        reason: CertificationFallbackReason,
    },
}

impl GrammarCertification {
    /// Returns `true` when static analysis certified all grammar boundaries greedy-exact.
    #[must_use]
    pub const fn is_certified_exact(&self) -> bool {
        matches!(self, Self::CertifiedExact { .. })
    }
}

struct CacheSlot {
    last_used: u64,
    template: Matcher,
    certification: GrammarCertification,
}

struct GrammarLruCache {
    capacity: usize,
    clock: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    entries: HashMap<GrammarCacheKey, CacheSlot>,
}

impl GrammarLruCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            clock: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            entries: HashMap::with_capacity(capacity.min(256)),
        }
    }

    fn get_clone(&mut self, key: &GrammarCacheKey) -> Option<(Matcher, GrammarCertification)> {
        if self.capacity == 0 {
            return None;
        }
        let slot = self.entries.get_mut(key)?;
        self.clock = self.clock.wrapping_add(1);
        slot.last_used = self.clock;
        self.hits += 1;
        Some((slot.template.deep_clone(), slot.certification.clone()))
    }

    fn record_miss_and_insert(
        &mut self,
        key: GrammarCacheKey,
        template: Matcher,
        certification: GrammarCertification,
    ) {
        self.misses += 1;
        if self.capacity == 0 {
            return;
        }
        self.clock = self.clock.wrapping_add(1);
        if let Some(existing) = self.entries.get_mut(&key) {
            existing.last_used = self.clock;
            existing.template = template;
            existing.certification = certification;
            return;
        }
        if self.entries.len() >= self.capacity
            && let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, slot)| slot.last_used)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&lru_key);
            self.evictions += 1;
        }
        self.entries.insert(
            key,
            CacheSlot {
                last_used: self.clock,
                template,
                certification,
            },
        );
    }

    fn stats(&self) -> GrammarCacheStats {
        GrammarCacheStats {
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            entries: self.entries.len(),
            capacity: self.capacity,
        }
    }
}

/// Shared, boot-time-initialized `llguidance` parser factory with bounded LRU compiled grammar cache.
pub struct StructuredFactory {
    factory: Arc<ParserFactory>,
    think_close_token_id: Option<u32>,
    cache: Arc<Mutex<GrammarLruCache>>,
}

impl fmt::Debug for StructuredFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.cache_stats();
        f.debug_struct("StructuredFactory")
            .field("think_close_token_id", &self.think_close_token_id)
            .field("cache_stats", &stats)
            .finish_non_exhaustive()
    }
}

impl StructuredFactory {
    /// Builds a [`StructuredFactory`] from the checkpoint's `tokenizer.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokenizer.json` cannot be read or converted into a `toktrie` `TokEnv`.
    pub fn from_tokenizer_file(
        tokenizer_json: &Path,
        think_close_token_id: Option<u32>,
    ) -> Result<Self> {
        let bt = ByteTokenizer::from_file(tokenizer_json)
            .map_err(|e| anyhow!("load ByteTokenizer from {}: {e}", tokenizer_json.display()))?;
        let tok_env: TokEnv = bt.into_tok_env(Some(ds41::VOCAB_SIZE)).map_err(|e| {
            anyhow!("build toktrie TokEnv from {}: {e}", tokenizer_json.display())
        })?;
        Self::from_tok_env(&tok_env, think_close_token_id)
    }

    /// Builds a [`StructuredFactory`] from an existing `toktrie` [`TokEnv`].
    ///
    /// # Errors
    ///
    /// Returns an error if `llguidance` fails to initialize its [`ParserFactory`].
    pub fn from_tok_env(tok_env: &TokEnv, think_close_token_id: Option<u32>) -> Result<Self> {
        let factory = ParserFactory::new_simple(tok_env)
            .map_err(|e| anyhow!("init llguidance ParserFactory: {e}"))?;
        Ok(Self {
            factory: Arc::new(factory),
            think_close_token_id,
            cache: Arc::new(Mutex::new(GrammarLruCache::new(
                DEFAULT_GRAMMAR_CACHE_CAPACITY,
            ))),
        })
    }

    /// Replaces the compiled grammar LRU cache with a fresh cache of `capacity` entries.
    #[must_use]
    pub fn with_cache_capacity(mut self, capacity: usize) -> Self {
        self.cache = Arc::new(Mutex::new(GrammarLruCache::new(capacity)));
        self
    }

    /// Returns a snapshot of the compiled grammar cache hit/miss/eviction counters.
    #[must_use]
    pub fn cache_stats(&self) -> GrammarCacheStats {
        self.cache.lock().stats()
    }

    /// Statically certifies a [`StructuredOutputSpec`] for greedy-lexing boundary exactness
    /// against this factory's active `TokTrie`.
    #[must_use]
    pub fn certify_spec(&self, spec: &StructuredOutputSpec) -> GrammarCertification {
        certify_spec_against_trie(self.factory.tok_env().tok_trie(), spec)
    }

    /// Statically certifies a regular-expression pattern for greedy-lexing boundary exactness
    /// against this factory's active `TokTrie`.
    #[must_use]
    pub fn certify_regex(&self, pattern: &str) -> GrammarCertification {
        certify_regex_against_trie(self.factory.tok_env().tok_trie(), pattern)
    }

    /// Statically certifies a Lark grammar for greedy-lexing boundary exactness
    /// against this factory's active `TokTrie`.
    #[must_use]
    pub fn certify_lark(&self, lark: &str) -> GrammarCertification {
        certify_lark_against_trie(self.factory.tok_env().tok_trie(), lark)
    }

    /// Compiles (or clones from the LRU cache) a [`StructuredOutputSpec`] into a live
    /// [`StructuredConstraint`] for one request.
    ///
    /// # Errors
    ///
    /// Returns an error if the JSON Schema is invalid or rejected by `llguidance`.
    pub fn build_constraint(
        &self,
        spec: &StructuredOutputSpec,
        thinking: ThinkingMode,
    ) -> Result<StructuredConstraint> {
        let key = GrammarCacheKey::from_spec(spec);
        let (matcher, certification) = if let Some(cached) = self.cache.lock().get_clone(&key) {
            cached
        } else {
            let schema = match spec {
                StructuredOutputSpec::JsonSchema(v) => v.clone(),
                StructuredOutputSpec::JsonObject | _ => serde_json::json!({ "type": "object" }),
            };
            let grammar = TopLevelGrammar {
                grammars: vec![GrammarWithLexer::from_json_schema(schema)],
                max_tokens: None,
            };
            let parser = self
                .factory
                .create_parser(grammar)
                .map_err(|e| anyhow!("compile JSON schema grammar: {e}"))?;
            let template = Matcher::new(Ok(parser));
            let certification = self.certify_spec(spec);
            let live_matcher = template.deep_clone();
            self.cache
                .lock()
                .record_miss_and_insert(key, template, certification.clone());
            (live_matcher, certification)
        };
        let phase = if thinking == ThinkingMode::Enabled && self.think_close_token_id.is_some() {
            ConstraintPhase::WaitingForThinkClose
        } else {
            ConstraintPhase::Active
        };
        Ok(StructuredConstraint {
            phase,
            think_close_token_id: self.think_close_token_id,
            matcher,
            certification,
            mask_buf: vec![u32::MAX; LOGIT_MASK_WORDS],
        })
    }
}

/// Handle to an off-thread `llguidance` JSON-schema compilation in flight.
pub struct PendingConstraint {
    rx: flume::Receiver<Result<StructuredConstraint>>,
}

impl fmt::Debug for PendingConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PendingConstraint").finish_non_exhaustive()
    }
}

impl PendingConstraint {
    /// Non-blocking poll: returns `Some(res)` when background compilation finished, `None` if still running.
    #[must_use]
    pub fn try_take(&self) -> Option<Result<StructuredConstraint>> {
        self.rx.try_recv().ok()
    }

    /// Blocks until the off-thread grammar compilation completes (used only if still running when decode starts).
    ///
    /// # Errors
    ///
    /// Returns an error if the compiler worker exited or rejected the schema.
    pub fn wait(self) -> Result<StructuredConstraint> {
        self.rx
            .recv()
            .map_err(|_| anyhow!("async grammar compiler worker shut down"))?
    }
}

struct CompileJob {
    spec: StructuredOutputSpec,
    thinking: ThinkingMode,
    reply: flume::Sender<Result<StructuredConstraint>>,
}

/// Dedicated off-thread `llguidance` grammar compilation worker pool so complex JSON schemas
/// compile in parallel with queueing/prefill and NEVER stall the GPU engine/scheduler thread.
pub struct AsyncGrammarCompiler {
    factory: Arc<StructuredFactory>,
    tx: Option<flume::Sender<CompileJob>>,
    workers: Vec<thread::JoinHandle<()>>,
}

impl fmt::Debug for AsyncGrammarCompiler {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsyncGrammarCompiler")
            .field("workers", &self.workers.len())
            .field("cache_stats", &self.factory.cache_stats())
            .finish_non_exhaustive()
    }
}

impl AsyncGrammarCompiler {
    /// Spawns `n_workers` (clamped to `1..=4`) background compiler threads sharing `factory`.
    #[must_use]
    pub fn new(factory: StructuredFactory, n_workers: usize) -> Self {
        let factory = Arc::new(factory);
        let (tx, rx) = flume::unbounded::<CompileJob>();
        let count = n_workers.clamp(1, 4);
        let mut workers = Vec::with_capacity(count);
        for i in 0..count {
            let rx_w = rx.clone();
            let sf = Arc::clone(&factory);
            if let Ok(handle) = thread::Builder::new()
                .name(format!("ds-grammar-{i}"))
                .spawn(move || {
                    while let Ok(job) = rx_w.recv() {
                        let res = sf.build_constraint(&job.spec, job.thinking);
                        let _ = job.reply.send(res);
                    }
                })
            {
                workers.push(handle);
            }
        }
        Self {
            factory,
            tx: Some(tx),
            workers,
        }
    }

    /// Returns a snapshot of the underlying compiled grammar LRU cache statistics.
    #[must_use]
    pub fn cache_stats(&self) -> GrammarCacheStats {
        self.factory.cache_stats()
    }

    /// Enqueues a JSON-schema compilation onto the background pool and returns immediately.
    #[must_use]
    pub fn compile_async(
        &self,
        spec: StructuredOutputSpec,
        thinking: ThinkingMode,
    ) -> PendingConstraint {
        let (reply_tx, reply_rx) = flume::bounded(1);
        if let Some(ref tx) = self.tx {
            let _ = tx.send(CompileJob {
                spec,
                thinking,
                reply: reply_tx,
            });
        }
        PendingConstraint { rx: reply_rx }
    }
}

impl Drop for AsyncGrammarCompiler {
    fn drop(&mut self) {
        self.tx.take();
        for w in self.workers.drain(..) {
            if w.thread().id() != thread::current().id() {
                let _ = w.join();
            }
        }
    }
}

/// Per-request `llguidance` constrained-decoding state machine.
pub struct StructuredConstraint {
    phase: ConstraintPhase,
    think_close_token_id: Option<u32>,
    matcher: Matcher,
    certification: GrammarCertification,
    mask_buf: Vec<u32>,
}

impl fmt::Debug for StructuredConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredConstraint")
            .field("phase", &self.phase)
            .field("think_close_token_id", &self.think_close_token_id)
            .field("certification", &self.certification)
            .finish_non_exhaustive()
    }
}

impl StructuredConstraint {
    /// Current lifecycle phase of this constraint.
    #[inline]
    #[must_use]
    pub fn phase(&self) -> ConstraintPhase {
        self.phase
    }

    /// Static greedy-exactness certification recorded when this constraint's grammar was compiled.
    #[inline]
    #[must_use]
    pub fn certification(&self) -> &GrammarCertification {
        &self.certification
    }

    /// Computes the allowed-token bitmask if `Active`; returns `None` while waiting for `</think>` or `Done`.
    ///
    /// # Errors
    ///
    /// Returns an error if `llguidance` fails to compute the token bitmask.
    pub fn compute_mask(&mut self) -> Result<Option<&[u32]>> {
        if self.prepare_mask_with_suppression(None)? {
            Ok(Some(&self.mask_buf))
        } else {
            Ok(None)
        }
    }

    /// Computes the allowed-token bitmask into `self.mask_buf` when `Active`, bitwise-ANDing an
    /// optional static `suppression` bitmask in place with zero heap allocation.
    ///
    /// Returns `Ok(true)` when `self.mask_buf` now holds an active mask, or `Ok(false)` while
    /// waiting for `</think>` or `Done`.
    ///
    /// # Errors
    ///
    /// Returns an error if `llguidance` fails to compute the token bitmask.
    pub fn prepare_mask_with_suppression(&mut self, suppression: Option<&[u32]>) -> Result<bool> {
        if self.phase != ConstraintPhase::Active {
            return Ok(false);
        }
        let vob = self
            .matcher
            .compute_mask()
            .context("llguidance compute_mask failed")?;
        let src = vob.as_slice();
        let copy_len = src.len().min(self.mask_buf.len());
        self.mask_buf[..copy_len].copy_from_slice(&src[..copy_len]);
        for w in &mut self.mask_buf[copy_len..] {
            *w = 0;
        }
        if let Some(sup) = suppression {
            apply_suppression_mask_in_place(&mut self.mask_buf, sup);
        }
        Ok(true)
    }

    /// Computes the composed step mask: `llguidance & suppression` when `Active`, or `suppression`
    /// alone while waiting for `</think>` or `Done` (zero per-step allocation).
    ///
    /// # Errors
    ///
    /// Returns an error if `llguidance` fails to compute the token bitmask.
    pub fn compute_mask_with_suppression<'a>(
        &'a mut self,
        suppression: Option<&'a [u32]>,
    ) -> Result<Option<&'a [u32]>> {
        if self.prepare_mask_with_suppression(suppression)? {
            Ok(Some(&self.mask_buf))
        } else {
            Ok(suppression)
        }
    }

    /// Returns the most recently prepared `LOGIT_MASK_WORDS` bitmask slice.
    #[inline]
    #[must_use]
    pub fn mask_buf(&self) -> &[u32] {
        &self.mask_buf
    }

    /// Advances the constraint state machine after `tok` is sampled.
    ///
    /// # Errors
    ///
    /// Returns an error if `llguidance` rejects an active token.
    pub fn on_token(&mut self, tok: u32) -> Result<()> {
        if tok == ds41::EOS_TOKEN_ID {
            self.phase = ConstraintPhase::Done;
            return Ok(());
        }
        match self.phase {
            ConstraintPhase::WaitingForThinkClose => {
                if self.think_close_token_id == Some(tok) {
                    self.phase = ConstraintPhase::Active;
                }
            }
            ConstraintPhase::Active => {
                self.matcher
                    .consume_token(tok)
                    .with_context(|| format!("llguidance consume_token({tok}) failed"))?;
                if self.matcher.is_stopped() {
                    self.phase = ConstraintPhase::Done;
                }
            }
            ConstraintPhase::Done => {}
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Canonicalization & hashing helpers
// ---------------------------------------------------------------------------

fn fnv1a_64(kind: ConstraintKind, payload: &str) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0100_0000_01b3;
    let mut h = OFFSET;
    for b in [kind.tag_byte(), 0xff].into_iter().chain(payload.bytes()) {
        h ^= u64::from(b);
        h = h.wrapping_mul(PRIME);
    }
    h
}

fn write_canonical_json(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Null
        | serde_json::Value::Bool(_)
        | serde_json::Value::Number(_)
        | serde_json::Value::String(_) => {
            if let Ok(s) = serde_json::to_string(value) {
                out.push_str(&s);
            }
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            let mut entries: Vec<(&str, &serde_json::Value)> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            entries.sort_unstable_by_key(|(k, _)| *k);
            out.push('{');
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Ok(ks) = serde_json::to_string(k) {
                    out.push_str(&ks);
                }
                out.push(':');
                write_canonical_json(v, out);
            }
            out.push('}');
        }
    }
}

// ---------------------------------------------------------------------------
// Static greedy-exactness certification
// ---------------------------------------------------------------------------

struct CertifyCollector {
    boundaries: Vec<(String, String, String)>,
    prefix_groups: Vec<(String, Vec<String>)>,
}

impl CertifyCollector {
    fn new() -> Self {
        Self {
            boundaries: Vec::new(),
            prefix_groups: Vec::new(),
        }
    }

    fn push_boundary(&mut self, context: String, left: impl Into<String>, right: impl Into<String>) {
        self.boundaries.push((context, left.into(), right.into()));
    }
}

/// Checks whether concatenating `left` and `right` preserves greedy tokenization boundaries
/// in `trie`, i.e. `greedy_tokenize(left || right) == greedy_tokenize(left) ++ greedy_tokenize(right)`.
fn check_boundary_pair(
    trie: &TokTrie,
    context: &str,
    left: &str,
    right: &str,
) -> Option<BoundaryCollision> {
    if left.is_empty() || right.is_empty() {
        return None;
    }
    let toks_left = trie.greedy_tokenize(left.as_bytes());
    let toks_right = trie.greedy_tokenize(right.as_bytes());
    let mut joined = String::with_capacity(left.len() + right.len());
    joined.push_str(left);
    joined.push_str(right);
    let toks_joined = trie.greedy_tokenize(joined.as_bytes());

    let expected_len = toks_left.len() + toks_right.len();
    let matches_split = toks_joined.len() == expected_len
        && toks_joined[..toks_left.len()] == toks_left[..]
        && toks_joined[toks_left.len()..] == toks_right[..];

    if matches_split {
        None
    } else {
        Some(BoundaryCollision {
            context: context.to_string(),
            left: left.to_string(),
            right: right.to_string(),
            detail: format!(
                "greedy tokenization merges across boundary: split={toks_left:?}+{toks_right:?} vs joined={toks_joined:?}"
            ),
        })
    }
}

/// Checks for multi-token prefix ambiguities among sibling literal alternatives (e.g. `"a"` vs `"ab"`
/// where the tokenizer has vocabulary extensions continuing past `"a"`).
fn check_prefix_group(
    trie: &TokTrie,
    context: &str,
    literals: &[String],
    collisions: &mut Vec<BoundaryCollision>,
) {
    let mut sorted: Vec<&str> = literals.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    sorted.dedup();
    for (i, &shorter) in sorted.iter().enumerate() {
        for &longer in &sorted[i + 1..] {
            if longer.starts_with(shorter) && longer.len() > shorter.len() {
                if trie.has_extensions(shorter.as_bytes()) {
                    collisions.push(BoundaryCollision {
                        context: context.to_string(),
                        left: shorter.to_string(),
                        right: longer.to_string(),
                        detail: format!(
                            "literal `{shorter}` is a proper prefix of `{longer}` and has vocabulary token extensions"
                        ),
                    });
                }
            } else {
                break;
            }
        }
    }
}

/// Recursively extracts finite literal representations and adjacent structural boundaries from a
/// JSON Schema node. Returns `Err(detail)` if the node is open-ended and cannot be statically bounded.
fn extract_schema_literals(
    schema: &serde_json::Value,
    path: &str,
    depth: usize,
    collector: &mut CertifyCollector,
) -> std::result::Result<Vec<String>, String> {
    if depth > MAX_CERTIFY_DEPTH {
        return Err(format!("{path}: schema nesting exceeds static depth bound ({MAX_CERTIFY_DEPTH})"));
    }
    let Some(obj) = schema.as_object() else {
        return Err(format!("{path}: non-object schema cannot be statically bounded"));
    };

    for open_kw in ["$ref", "anyOf", "oneOf", "allOf", "not", "pattern", "patternProperties"] {
        if obj.contains_key(open_kw) {
            return Err(format!("{path}: contains open/dynamic JSON Schema keyword `{open_kw}`"));
        }
    }

    if let Some(const_val) = obj.get("const") {
        let mut lit = String::new();
        write_canonical_json(const_val, &mut lit);
        return Ok(vec![lit]);
    }

    if let Some(enum_vals) = obj.get("enum").and_then(serde_json::Value::as_array) {
        if enum_vals.is_empty() {
            return Err(format!("{path}: empty enum"));
        }
        if enum_vals.len() > MAX_CERTIFY_LITERALS {
            return Err(format!(
                "{path}: enum cardinality {} exceeds static certification bound ({MAX_CERTIFY_LITERALS})",
                enum_vals.len()
            ));
        }
        let mut lits = Vec::with_capacity(enum_vals.len());
        for v in enum_vals {
            let mut s = String::new();
            write_canonical_json(v, &mut s);
            lits.push(s);
        }
        collector.prefix_groups.push((path.to_string(), lits.clone()));
        return Ok(lits);
    }

    let Some(ty) = obj.get("type").and_then(serde_json::Value::as_str) else {
        return Err(format!("{path}: schema lacks closed `type`, `const`, or `enum`"));
    };

    match ty {
        "boolean" => Ok(vec!["true".to_string(), "false".to_string()]),
        "null" => Ok(vec!["null".to_string()]),
        "string" => Err(format!(
            "{path}: unconstrained `type: string` without `enum`/`const` can collide with closing quotes/escapes"
        )),
        "integer" | "number" => Err(format!(
            "{path}: open-ended numeric `type: {ty}` without `enum`/`const` requires runtime masking"
        )),
        "array" => Err(format!(
            "{path}: variable-length `type: array` requires runtime masking"
        )),
        "object" => {
            if obj.get("additionalProperties") != Some(&serde_json::Value::Bool(false)) {
                return Err(format!(
                    "{path}: `type: object` without `additionalProperties: false` allows arbitrary keys"
                ));
            }
            let Some(props) = obj.get("properties").and_then(serde_json::Value::as_object) else {
                collector.push_boundary(path.to_string(), "{", "}");
                return Ok(vec!["{}".to_string()]);
            };
            if props.is_empty() {
                collector.push_boundary(path.to_string(), "{", "}");
                return Ok(vec!["{}".to_string()]);
            }

            let mut sorted_props: Vec<(&str, &serde_json::Value)> =
                props.iter().map(|(k, v)| (k.as_str(), v)).collect();
            sorted_props.sort_unstable_by_key(|(k, _)| *k);

            let multi = sorted_props.len() > 1;
            let mut key_lits = Vec::with_capacity(sorted_props.len());
            for (k, prop_schema) in &sorted_props {
                let k_lit = serde_json::to_string(k).unwrap_or_else(|_| format!("\"{k}\""));
                key_lits.push(k_lit.clone());
                let prop_path = format!("{path}.properties.{k}");
                let val_lits =
                    extract_schema_literals(prop_schema, &prop_path, depth + 1, collector)?;

                collector.push_boundary(format!("{prop_path}[open]"), "{", k_lit.as_str());
                collector.push_boundary(format!("{prop_path}[colon]"), k_lit.as_str(), ":");
                if multi {
                    collector.push_boundary(format!("{prop_path}[comma_key]"), ",", k_lit.as_str());
                }
                for v_lit in &val_lits {
                    collector.push_boundary(format!("{prop_path}[colon_val]"), ":", v_lit.as_str());
                    collector.push_boundary(format!("{prop_path}[close]"), v_lit.as_str(), "}");
                    if multi {
                        collector.push_boundary(format!("{prop_path}[val_comma]"), v_lit.as_str(), ",");
                    }
                }
            }
            collector
                .prefix_groups
                .push((format!("{path}.properties"), key_lits));
            // Nested object produces `{...}` boundaries; represent outer value boundary by `{` and `}`.
            Ok(vec!["{".to_string(), "}".to_string()])
        }
        other => Err(format!("{path}: unsupported/open schema type `{other}`")),
    }
}

/// Statically certifies a [`StructuredOutputSpec`] against `trie`.
#[must_use]
pub fn certify_spec_against_trie(
    trie: &TokTrie,
    spec: &StructuredOutputSpec,
) -> GrammarCertification {
    match spec {
        StructuredOutputSpec::JsonSchema(schema) => {
            let mut collector = CertifyCollector::new();
            if let Err(detail) = extract_schema_literals(schema, "$", 0, &mut collector) {
                return GrammarCertification::NeedsRuntimeMask {
                    reason: CertificationFallbackReason::OpenEndedConstruct { detail },
                };
            }
            let mut collisions = Vec::new();
            for (ctx, left, right) in &collector.boundaries {
                if let Some(c) = check_boundary_pair(trie, ctx, left, right) {
                    collisions.push(c);
                }
            }
            for (ctx, group) in &collector.prefix_groups {
                check_prefix_group(trie, ctx, group, &mut collisions);
            }
            if collisions.is_empty() {
                GrammarCertification::CertifiedExact {
                    checked_boundaries: collector.boundaries.len(),
                }
            } else {
                GrammarCertification::NeedsRuntimeMask {
                    reason: CertificationFallbackReason::TokenBoundaryCollisions { collisions },
                }
            }
        }
        StructuredOutputSpec::JsonObject | _ => GrammarCertification::NeedsRuntimeMask {
            reason: CertificationFallbackReason::OpenEndedConstruct {
                detail: "unconstrained json_object allows arbitrary keys and values".to_string(),
            },
        },
    }
}

/// Statically certifies a regular-expression pattern against `trie`.
///
/// Pure literal alternations (`foo|bar|baz`) are checked for prefix-extension collisions;
/// patterns with regex quantifiers, wildcards, or character classes report `OpenEndedConstruct`.
#[must_use]
pub fn certify_regex_against_trie(trie: &TokTrie, pattern: &str) -> GrammarCertification {
    const META: &[char] = &['*', '+', '?', '.', '[', ']', '(', ')', '{', '}', '\\', '^', '$'];
    if pattern.is_empty() {
        return GrammarCertification::CertifiedExact {
            checked_boundaries: 0,
        };
    }
    if pattern.chars().any(|c| META.contains(&c)) {
        return GrammarCertification::NeedsRuntimeMask {
            reason: CertificationFallbackReason::OpenEndedConstruct {
                detail: format!(
                    "regex pattern `{pattern}` contains dynamic quantifiers/classes/anchors"
                ),
            },
        };
    }
    let alts: Vec<String> = pattern.split('|').map(ToString::to_string).collect();
    let mut collisions = Vec::new();
    check_prefix_group(trie, "regex.alternation", &alts, &mut collisions);
    if collisions.is_empty() {
        GrammarCertification::CertifiedExact {
            checked_boundaries: alts.len(),
        }
    } else {
        GrammarCertification::NeedsRuntimeMask {
            reason: CertificationFallbackReason::TokenBoundaryCollisions { collisions },
        }
    }
}

/// Statically certifies a Lark grammar against `trie`.
///
/// Lark grammars containing regex terminals (`/.../`) or EBNF quantifiers (`*`, `+`, `?`) report
/// `OpenEndedConstruct`; pure quoted literal rules are checked for cross-boundary token merges.
#[must_use]
pub fn certify_lark_against_trie(trie: &TokTrie, lark: &str) -> GrammarCertification {
    for line in lark.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('%') {
            continue;
        }
        if trimmed.contains('/') {
            return GrammarCertification::NeedsRuntimeMask {
                reason: CertificationFallbackReason::OpenEndedConstruct {
                    detail: "lark grammar contains regex terminal `/.../`".to_string(),
                },
            };
        }
        // Check for unquoted EBNF quantifiers outside string literals.
        let mut in_quotes = false;
        let mut escaped = false;
        for ch in trimmed.chars() {
            if escaped {
                escaped = false;
                continue;
            }
            if ch == '\\' && in_quotes {
                escaped = true;
                continue;
            }
            if ch == '"' {
                in_quotes = !in_quotes;
                continue;
            }
            if !in_quotes && matches!(ch, '*' | '+' | '?') {
                return GrammarCertification::NeedsRuntimeMask {
                    reason: CertificationFallbackReason::OpenEndedConstruct {
                        detail: format!("lark rule contains EBNF quantifier `{ch}`"),
                    },
                };
            }
        }
    }

    let mut collisions = Vec::new();
    let mut checked = 0usize;
    for (line_idx, line) in lark.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('%') {
            continue;
        }
        let body = trimmed.split_once(':').map_or(trimmed, |(_, rhs)| rhs);
        for alt in body.split('|') {
            let lits = extract_quoted_literals(alt);
            for pair in lits.windows(2) {
                checked += 1;
                let ctx = format!("lark.line_{}", line_idx + 1);
                if let Some(c) = check_boundary_pair(trie, &ctx, &pair[0], &pair[1]) {
                    collisions.push(c);
                }
            }
        }
    }

    if collisions.is_empty() {
        GrammarCertification::CertifiedExact {
            checked_boundaries: checked,
        }
    } else {
        GrammarCertification::NeedsRuntimeMask {
            reason: CertificationFallbackReason::TokenBoundaryCollisions { collisions },
        }
    }
}

fn extract_quoted_literals(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_quotes = false;
    let mut escaped = false;
    let mut cur = String::new();
    for ch in s.chars() {
        if escaped {
            cur.push(ch);
            escaped = false;
            continue;
        }
        if ch == '\\' && in_quotes {
            escaped = true;
            continue;
        }
        if ch == '"' {
            if in_quotes {
                out.push(std::mem::take(&mut cur));
                in_quotes = false;
            } else {
                in_quotes = true;
            }
            continue;
        }
        if in_quotes {
            cur.push(ch);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;
    use toktrie::{ApproximateTokEnv, TokRxInfo};

    /// Builds a deterministic byte-level `TokEnv` with optional extra multi-byte BPE tokens.
    fn synthetic_tok_env(extra_tokens: &[&[u8]]) -> TokEnv {
        let mut words: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        for tok in extra_tokens {
            words.push(tok.to_vec());
        }
        let eos_id = u32::try_from(words.len()).expect("synthetic vocab fits in u32");
        words.push(b"<|eos|>".to_vec());
        let vocab_size = u32::try_from(words.len()).expect("synthetic vocab fits in u32");
        let info = TokRxInfo::new(vocab_size, eos_id);
        let trie = TokTrie::from(&info, &words);
        Arc::new(ApproximateTokEnv::new(trie))
    }

    #[test]
    fn everystate_conform_structured_output_trace() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tok_path = root.join("models/deepseek-4.1-flash-1214/tokenizer.json");
        let think_close_id = 128_799u32;
        let factory = if tok_path.exists() {
            StructuredFactory::from_tokenizer_file(&tok_path, Some(think_close_id))
                .expect("load StructuredFactory")
        } else {
            let env = synthetic_tok_env(&[b"</think>"]);
            let close_id = env
                .tok_trie()
                .token_id(b"</think>")
                .expect("synthetic </think> token exists");
            StructuredFactory::from_tok_env(&env, Some(close_id))
                .expect("load synthetic StructuredFactory")
        };
        let active_think_close = factory
            .think_close_token_id
            .expect("think_close_token_id configured");
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        });
        let mut c = factory
            .build_constraint(&StructuredOutputSpec::JsonSchema(schema), ThinkingMode::Enabled)
            .expect("compile schema");

        let mut trace = Vec::new();
        let snap = |phase: ConstraintPhase, mask_applied: bool| {
            format!(
                r#"{{"state":{{"phase":"{}","maskApplied":{mask_applied},"thinkMaskBug":false}}}}"#,
                phase.as_tla_str()
            )
        };

        // Init: waiting_think
        trace.push(snap(c.phase(), false));
        // Emit a think token -> compute_mask must be None (unconstrained)
        let m0 = c.compute_mask().expect("mask in waiting_think");
        assert!(m0.is_none(), "mask must not apply while waiting for </think>");
        c.on_token(42).expect("consume think token");
        trace.push(snap(c.phase(), false));
        // Close </think> -> transitions to Active
        c.on_token(active_think_close).expect("close think");
        trace.push(snap(c.phase(), false));
        // Active: compute_mask returns Some(bitmask); pick first allowed token
        let first_tok = {
            let mask = c
                .compute_mask()
                .expect("mask in active")
                .expect("active constraint must produce a bitmask");
            let mut found = None;
            for (wi, &w) in mask.iter().enumerate() {
                if w != 0 {
                    let bit = usize::try_from(w.trailing_zeros()).expect("bit index fits in usize");
                    found = Some(u32::try_from(wi * 32 + bit).expect("vocab token fits in u32"));
                    break;
                }
            }
            found.expect("at least one token must be allowed")
        };
        c.on_token(first_tok).expect("consume constrained token");
        trace.push(snap(c.phase(), true));
        // EOS -> transitions to Done
        c.on_token(ds41::EOS_TOKEN_ID).expect("consume eos");
        trace.push(snap(c.phase(), false));

        let tmp = std::env::temp_dir().join("ds_structured_output_conform.jsonl");
        let mut f = std::fs::File::create(&tmp).expect("create trace file");
        for line in &trace {
            writeln!(f, "{line}").expect("write trace line");
        }
        drop(f);
        let out = std::process::Command::new("everystate")
            .args([
                "conform",
                "-config",
                root.join("specs/StructuredOutput.cfg").to_str().unwrap(),
                "-trace",
                tmp.to_str().unwrap(),
                root.join("specs/StructuredOutput.tla").to_str().unwrap(),
            ])
            .output()
            .expect("invoke everystate conform");
        let _ = std::fs::remove_file(&tmp);
        assert!(
            out.status.success(),
            "StructuredOutput conform failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    #[test]
    fn async_grammar_compiler_compiles_off_hot_thread() {
        let env = synthetic_tok_env(&[]);
        let factory =
            StructuredFactory::from_tok_env(&env, None).expect("load synthetic StructuredFactory");
        let compiler = AsyncGrammarCompiler::new(factory, 2);
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "name": { "type": "string" }, "count": { "type": "integer" } },
            "required": ["name", "count"],
            "additionalProperties": false
        });
        let pending = compiler.compile_async(
            StructuredOutputSpec::JsonSchema(schema),
            ThinkingMode::Disabled,
        );
        let mut constraint = pending.wait().expect("async grammar compile succeeded");
        assert_eq!(
            constraint.phase(),
            ConstraintPhase::Active,
            "disabled thinking enters Active immediately"
        );
        assert!(
            constraint.compute_mask().expect("mask").is_some(),
            "compiled async constraint produces valid active bitmask"
        );
    }

    #[test]
    fn grammar_cache_hits_misses_and_canonical_key_normalization() {
        let env = synthetic_tok_env(&[]);
        let factory = StructuredFactory::from_tok_env(&env, None)
            .expect("load synthetic StructuredFactory")
            .with_cache_capacity(8);

        let schema_a = serde_json::json!({
            "type": "object",
            "required": ["ok"],
            "additionalProperties": false,
            "properties": { "ok": { "type": "boolean" } }
        });
        // Semantically identical schema with differently ordered object keys.
        let schema_a_reordered = serde_json::json!({
            "properties": { "ok": { "type": "boolean" } },
            "additionalProperties": false,
            "type": "object",
            "required": ["ok"]
        });

        let key1 = GrammarCacheKey::from_spec(&StructuredOutputSpec::JsonSchema(schema_a.clone()));
        let key2 = GrammarCacheKey::from_spec(&StructuredOutputSpec::JsonSchema(
            schema_a_reordered.clone(),
        ));
        assert_eq!(
            key1, key2,
            "canonical JSON key must normalize object key ordering"
        );

        let mut c1 = factory
            .build_constraint(
                &StructuredOutputSpec::JsonSchema(schema_a),
                ThinkingMode::Disabled,
            )
            .expect("first compile succeeds");
        let stats1 = factory.cache_stats();
        assert_eq!(stats1.misses, 1, "first compile must be a cache miss");
        assert_eq!(stats1.hits, 0, "no hits yet");
        assert_eq!(stats1.entries, 1, "one template cached");

        let mut c2 = factory
            .build_constraint(
                &StructuredOutputSpec::JsonSchema(schema_a_reordered),
                ThinkingMode::Disabled,
            )
            .expect("second compile hits cache");
        let stats2 = factory.cache_stats();
        assert_eq!(stats2.misses, 1, "reordered identical schema must not recompile");
        assert_eq!(stats2.hits, 1, "second compile must be a cache hit");

        // Verify cloned matchers maintain completely independent parser state.
        let m1 = c1
            .compute_mask()
            .expect("c1 mask")
            .expect("c1 active")
            .to_vec();
        let m2 = c2
            .compute_mask()
            .expect("c2 mask")
            .expect("c2 active")
            .to_vec();
        assert_eq!(m1, m2, "fresh cloned constraints must produce identical initial masks");

        // Advance c1 by '{' (ASCII 123); c2 must remain at the root state!
        c1.on_token(u32::from(b'{')).expect("c1 consumes '{'");
        let m1_after = c1
            .compute_mask()
            .expect("c1 mask after '{'")
            .expect("c1 still active")
            .to_vec();
        let m2_still = c2
            .compute_mask()
            .expect("c2 mask unchanged")
            .expect("c2 still active")
            .to_vec();
        assert_ne!(
            m1_after, m2_still,
            "advancing c1 must not mutate c2's independent deep-cloned parser state"
        );
    }

    #[test]
    fn grammar_cache_lru_eviction_respects_capacity_and_recency() {
        let env = synthetic_tok_env(&[]);
        let factory = StructuredFactory::from_tok_env(&env, None)
            .expect("load synthetic StructuredFactory")
            .with_cache_capacity(2);

        let mk = |field: &str| {
            StructuredOutputSpec::JsonSchema(serde_json::json!({
                "type": "object",
                "properties": { field: { "type": "boolean" } },
                "required": [field],
                "additionalProperties": false
            }))
        };
        let s_a = mk("alpha");
        let s_b = mk("beta");
        let s_c = mk("gamma");

        let _ = factory
            .build_constraint(&s_a, ThinkingMode::Disabled)
            .expect("compile A");
        let _ = factory
            .build_constraint(&s_b, ThinkingMode::Disabled)
            .expect("compile B");
        // Touch A so B becomes the LRU entry.
        let _ = factory
            .build_constraint(&s_a, ThinkingMode::Disabled)
            .expect("hit A");
        assert_eq!(factory.cache_stats().hits, 1, "A should be a cache hit");
        assert_eq!(factory.cache_stats().evictions, 0, "within capacity 2");

        // Insert C -> must evict B (LRU), keeping A and C.
        let _ = factory
            .build_constraint(&s_c, ThinkingMode::Disabled)
            .expect("compile C");
        let st = factory.cache_stats();
        assert_eq!(st.entries, 2, "cache bounded to capacity 2");
        assert_eq!(st.evictions, 1, "one LRU entry evicted");

        // A must still hit; B must miss (and evict C).
        let _ = factory
            .build_constraint(&s_a, ThinkingMode::Disabled)
            .expect("hit A after C");
        assert_eq!(factory.cache_stats().hits, 2, "A retained as MRU");

        let _ = factory
            .build_constraint(&s_b, ThinkingMode::Disabled)
            .expect("recompile evicted B");
        let st_final = factory.cache_stats();
        assert_eq!(st_final.misses, 4, "B was evicted and had to recompile");
        assert_eq!(st_final.evictions, 2, "second eviction occurred");
    }

    #[test]
    fn grammar_cache_concurrent_reuse_across_async_workers() {
        let env = synthetic_tok_env(&[]);
        let factory = StructuredFactory::from_tok_env(&env, None)
            .expect("load synthetic StructuredFactory")
            .with_cache_capacity(16);
        let compiler = AsyncGrammarCompiler::new(factory, 4);

        let schema = StructuredOutputSpec::JsonSchema(serde_json::json!({
            "type": "object",
            "properties": {
                "tool": { "enum": ["read", "edit", "bash"] },
                "ok": { "type": "boolean" }
            },
            "required": ["tool", "ok"],
            "additionalProperties": false
        }));

        // Warm once so subsequent concurrent submissions are guaranteed cache hits.
        let warm = compiler
            .compile_async(schema.clone(), ThinkingMode::Disabled)
            .wait()
            .expect("warm compile");
        assert_eq!(warm.phase(), ConstraintPhase::Active, "warm constraint active");

        let handles: Vec<PendingConstraint> = (0..16)
            .map(|_| compiler.compile_async(schema.clone(), ThinkingMode::Disabled))
            .collect();
        for pending in handles {
            let mut c = pending.wait().expect("concurrent cached compile");
            assert!(
                c.compute_mask().expect("mask").is_some(),
                "concurrent cloned constraint yields valid mask"
            );
        }

        let st = compiler.cache_stats();
        assert_eq!(st.misses, 1, "only initial warm compile should miss");
        assert_eq!(st.hits, 16, "all 16 concurrent reuses must hit cache");
    }

    #[test]
    fn greedy_exactness_certification_distinguishes_exact_vs_collision_grammars() {
        let closed_schema = StructuredOutputSpec::JsonSchema(serde_json::json!({
            "type": "object",
            "properties": { "ok": { "type": "boolean" } },
            "required": ["ok"],
            "additionalProperties": false
        }));

        // 1. Clean byte-level tokenizer: no multi-byte tokens can merge across boundaries.
        let clean_env = synthetic_tok_env(&[]);
        let clean_factory =
            StructuredFactory::from_tok_env(&clean_env, None).expect("clean factory");
        let clean_cert = clean_factory.certify_spec(&closed_schema);
        assert!(
            clean_cert.is_certified_exact(),
            "closed schema on clean byte tokenizer should be CertifiedExact, got {clean_cert:?}"
        );

        // 2. Tokenizer with a cross-boundary BPE merge token `":true` -> must detect collision!
        let colliding_env = synthetic_tok_env(&[b":true"]);
        let colliding_factory =
            StructuredFactory::from_tok_env(&colliding_env, None).expect("colliding factory");
        let colliding_cert = colliding_factory.certify_spec(&closed_schema);
        match colliding_cert {
            GrammarCertification::NeedsRuntimeMask {
                reason: CertificationFallbackReason::TokenBoundaryCollisions { collisions },
            } => {
                assert!(
                    collisions.iter().any(|c| c.left == ":" && c.right == "true"),
                    "must report exact `:` + `true` boundary collision, got {collisions:?}"
                );
            }
            other => panic!("expected TokenBoundaryCollisions, got {other:?}"),
        }

        // Advisory guarantee: colliding schema still compiles and masks cleanly!
        let mut live = colliding_factory
            .build_constraint(&closed_schema, ThinkingMode::Disabled)
            .expect("colliding schema must never be rejected");
        assert!(
            !live.certification().is_certified_exact(),
            "constraint records NeedsRuntimeMask certification"
        );
        assert!(
            live.compute_mask().expect("mask").is_some(),
            "exact runtime llguidance mask still works"
        );

        // 3. Open-ended schema (`type: string` / `JsonObject`) -> OpenEndedConstruct.
        let open_cert = clean_factory.certify_spec(&StructuredOutputSpec::JsonObject);
        assert!(
            matches!(
                open_cert,
                GrammarCertification::NeedsRuntimeMask {
                    reason: CertificationFallbackReason::OpenEndedConstruct { .. }
                }
            ),
            "JsonObject must report OpenEndedConstruct, got {open_cert:?}"
        );

        // 4. Regex & Lark certification: pure literals exact vs prefix/quantifier fallback.
        let prefix_env = synthetic_tok_env(&[b"yes_no"]);
        let prefix_factory =
            StructuredFactory::from_tok_env(&prefix_env, None).expect("prefix factory");
        assert!(
            prefix_factory.certify_regex("cat|dog").is_certified_exact(),
            "disjoint literal regex alternation should certify exact"
        );
        assert!(
            matches!(
                prefix_factory.certify_regex("yes|yes_no"),
                GrammarCertification::NeedsRuntimeMask {
                    reason: CertificationFallbackReason::TokenBoundaryCollisions { .. }
                }
            ),
            "prefix-extending regex alternation must detect boundary collision"
        );
        assert!(
            matches!(
                prefix_factory.certify_regex("[a-z]+"),
                GrammarCertification::NeedsRuntimeMask {
                    reason: CertificationFallbackReason::OpenEndedConstruct { .. }
                }
            ),
            "quantified regex must report OpenEndedConstruct"
        );
        assert!(
            clean_factory
                .certify_lark(r#"start: "hello" "world""#)
                .is_certified_exact(),
            "pure literal Lark rule on clean tokenizer should certify exact"
        );
        assert!(
            matches!(
                colliding_factory.certify_lark(r#"start: ":" "true""#),
                GrammarCertification::NeedsRuntimeMask {
                    reason: CertificationFallbackReason::TokenBoundaryCollisions { .. }
                }
            ),
            "Lark literal boundary merged by `:true` token must detect collision"
        );
    }

    #[test]
    fn suppression_mask_construction_handles_empty_boundaries_and_oob() {
        assert!(
            build_suppression_mask(&[]).is_none(),
            "empty suppressed_tokens must return None"
        );

        let last_valid = u32::try_from(ds41::VOCAB_SIZE - 1).expect("vocab fits u32");
        let out_of_range = u32::try_from(ds41::VOCAB_SIZE).expect("vocab fits u32");
        let sup_mask = build_suppression_mask(&[0, 31, 32, last_valid, out_of_range])
            .expect("non-empty suppression mask");
        assert_eq!(
            sup_mask.len(),
            LOGIT_MASK_WORDS,
            "suppression mask must span LOGIT_MASK_WORDS"
        );
        for &blocked in &[0u32, 31, 32, last_valid] {
            assert!(
                !is_token_allowed(&sup_mask, blocked),
                "suppressed token {blocked} must have bit cleared"
            );
        }
        for &allowed in &[1u32, 30, 33, 128_822, last_valid - 1] {
            assert!(
                is_token_allowed(&sup_mask, allowed),
                "unsuppressed token {allowed} must stay allowed"
            );
        }
    }

    #[test]
    fn suppression_mask_bitwise_and_composes_with_llguidance() {
        // Synthetic vocab: bytes 0..=255, EOS = 256, </think> = 257.
        let mut words: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        let eos_id = 256u32;
        words.push(b"<|eos|>".to_vec());
        let think_close_id = 257u32;
        words.push(b"</think>".to_vec());
        let vocab_size = u32::try_from(words.len()).expect("synthetic vocab fits u32");
        let think_env: TokEnv = Arc::new(toktrie::ApproximateTokEnv::new(TokTrie::from(
            &toktrie::TokRxInfo::new(vocab_size, eos_id),
            &words,
        )));
        let factory = StructuredFactory::from_tok_env(&think_env, Some(think_close_id))
            .expect("factory with think_close");
        let schema = StructuredOutputSpec::JsonSchema(serde_json::json!({
            "type": "object",
            "properties": { "a": { "type": "boolean" } },
            "required": ["a"],
            "additionalProperties": false
        }));
        let mut constraint = factory
            .build_constraint(&schema, ThinkingMode::Enabled)
            .expect("compile constraint");
        assert_eq!(constraint.phase(), ConstraintPhase::WaitingForThinkClose, "starts waiting");

        let (space_tok, lbrace_tok, tab_tok) = (u32::from(b' '), u32::from(b'{'), u32::from(b'\t'));
        let composed_sup =
            build_suppression_mask(&[space_tok, lbrace_tok]).expect("suppression mask");

        // While waiting for </think>, suppression mask still applies alone.
        let think_mask = constraint
            .compute_mask_with_suppression(Some(&composed_sup))
            .expect("mask while thinking")
            .expect("suppression mask must remain active during thinking");
        assert!(
            !is_token_allowed(think_mask, space_tok) && !is_token_allowed(think_mask, lbrace_tok),
            "suppressed tokens must stay blocked during <think>"
        );
        assert!(is_token_allowed(think_mask, think_close_id), "</think> remains allowed");

        // Close </think> -> llguidance becomes Active; both constraints hold via bitwise AND.
        constraint.on_token(think_close_id).expect("transition on </think>");
        assert_eq!(constraint.phase(), ConstraintPhase::Active, "phase becomes Active");

        let pure_llg = constraint
            .compute_mask()
            .expect("pure llguidance mask")
            .expect("active llguidance mask")
            .to_vec();
        assert!(
            is_token_allowed(&pure_llg, lbrace_tok),
            "pure JSON object grammar allows '{{'"
        );
        assert!(
            !is_token_allowed(&pure_llg, u32::from(b'z')),
            "pure JSON object grammar disallows 'z'"
        );

        let active_composed = constraint
            .compute_mask_with_suppression(Some(&composed_sup))
            .expect("composed mask")
            .expect("active composed mask")
            .to_vec();
        assert!(
            !is_token_allowed(&active_composed, lbrace_tok)
                && !is_token_allowed(&active_composed, space_tok)
                && !is_token_allowed(&active_composed, u32::from(b'z')),
            "composed mask must clear both suppressed and grammar-disallowed tokens"
        );
        assert_eq!(
            is_token_allowed(&active_composed, tab_tok),
            is_token_allowed(&pure_llg, tab_tok),
            "unsuppressed grammar-allowed tokens must remain allowed"
        );
        for (i, (&got, (&llg_w, &sup_w))) in active_composed
            .iter()
            .zip(pure_llg.iter().zip(composed_sup.iter()))
            .enumerate()
        {
            assert_eq!(
                got,
                llg_w & sup_w,
                "word {i} must equal exact bitwise AND of llguidance & suppression"
            );
        }

        assert!(
            constraint
                .prepare_mask_with_suppression(Some(&composed_sup))
                .expect("prepare composed mask"),
            "prepare_mask_with_suppression must return true when Active"
        );
        assert_eq!(
            constraint.mask_buf(),
            active_composed.as_slice(),
            "two-pass prepared mask_buf must match compute_mask_with_suppression"
        );
    }
}
