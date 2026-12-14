//! Direct `HuggingFace` `tokenizer.json` wrapper with incremental UTF-8 streaming decoder.

use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use deepseek_recipe_encoding::{RenderedPrompt, TokenizerEncoder};
use rayon::prelude::*;
use tokenizers::{AddedVocabulary, Tokenizer};

/// One structured segment of a formatted `DeepSeek`-V4.1 prompt:
/// either an explicit template-inserted special token ID or an ordinary text byte span
/// in the caller's arena string that must be encoded with added/special token matching disabled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "closed two-variant prompt segment IR (special token ID or ordinary text range)"
)]
pub enum PromptSegment {
    /// Explicit template-inserted special control token ID (never produced from user/tool text).
    Special(u32),
    /// Byte range `[start..end)` of ordinary text inside the arena prompt buffer.
    Text {
        /// Inclusive start byte offset in the prompt buffer.
        start: usize,
        /// Exclusive end byte offset in the prompt buffer.
        end: usize,
    },
}

/// Split a long ordinary text span into sub-chunks of ~`target_bytes` strictly at bit-exact
/// `DeepSeek`-V4.1 BPE pre-tokenizer boundaries (immediately after `\n` when followed by an
/// ASCII alphanumeric byte, where the pre-tokenizer regex never merges across the boundary).
fn split_exact_bpe_chunks(text: &str, target_bytes: usize) -> Vec<&str> {
    if text.len() <= target_bytes {
        return vec![text];
    }
    let bytes = text.as_bytes();
    let mut chunks = Vec::with_capacity(text.len() / target_bytes + 2);
    let mut start = 0usize;
    while text.len() - start > target_bytes {
        let mut cut = start + target_bytes;
        // Advance to the next exact boundary: byte[pos - 1] == b'\n' && byte[pos].is_ascii_alphanumeric().
        let mut found = None;
        while cut < bytes.len() {
            if bytes[cut - 1] == b'\n' && bytes[cut].is_ascii_alphanumeric() {
                found = Some(cut);
                break;
            }
            cut += 1;
        }
        let Some(split_at) = found else {
            break;
        };
        chunks.push(&text[start..split_at]);
        start = split_at;
    }
    if start < text.len() {
        chunks.push(&text[start..]);
    }
    chunks
}

#[derive(Clone)]
/// Shared `HuggingFace` tokenizer wrapper used by every request handler.
pub struct DeepSeekTokenizer {
    /// The loaded `tokenizer.json` engine (with added/special tokens), shared across requests.
    inner: Arc<Tokenizer>,
    /// Clone of `inner` with its added vocabulary cleared, for encoding plain-text spans.
    plain: Arc<Tokenizer>,
    /// Map of added-vocabulary special token spellings to their token IDs.
    added_vocab: Arc<HashMap<String, u32>>,
}

impl std::fmt::Debug for DeepSeekTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeepSeekTokenizer")
    }
}

impl DeepSeekTokenizer {
    /// Construct from an already-loaded `Tokenizer`.
    fn from_tokenizer(tok: Tokenizer) -> Self {
        let added_vocab: HashMap<String, u32> = tok
            .get_added_vocabulary()
            .get_vocab()
            .iter()
            .map(|(token, &id)| (token.clone(), id))
            .collect();
        let mut plain = tok.clone();
        plain.with_added_vocabulary(AddedVocabulary::new());
        Self {
            inner: Arc::new(tok),
            plain: Arc::new(plain),
            added_vocab: Arc::new(added_vocab),
        }
    }

    /// From model dir.
    ///
    /// # Errors
    /// Returns an error if `tokenizer.json` cannot be read from `model_dir` or does not parse.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("tokenizer.json");
        let tok = Tokenizer::from_file(&path)
            .map_err(|e| anyhow!("failed to load {}: {e}", path.display()))
            .with_context(|| format!("tokenizer path: {}", path.display()))?;
        Ok(Self::from_tokenizer(tok))
    }

    /// From json str.
    ///
    /// # Errors
    /// Returns an error if the JSON text is not a valid `tokenizer.json`.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let raw = json.as_bytes();
        let tok = Tokenizer::from_bytes(raw)
            .map_err(|e| anyhow!("failed to parse tokenizer json: {e}"))?;
        Ok(Self::from_tokenizer(tok))
    }

    /// Inner.
    pub fn inner(&self) -> &Tokenizer {
        &self.inner
    }

    /// Encode (full tokenizer including added/special token matching).
    ///
    /// # Errors
    /// Returns an error if the underlying tokenizer fails to encode the text.
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let enc = self
            .inner
            .encode(text, false)
            .map_err(|e| anyhow!("tokenize failed: {e}"))?;
        Ok(enc.get_ids().to_vec())
    }

    /// Encode ordinary text with added/special token matching disabled, parallelizing long spans
    /// across Grace cores via `rayon` at bit-exact BPE pre-tokenizer boundaries.
    ///
    /// # Errors
    /// Returns an error if the underlying tokenizer fails to encode any chunk.
    pub fn encode_plain(&self, text: &str) -> Result<Vec<u32>> {
        const PAR_CHUNK_BYTES: usize = 32 * 1024;
        if text.is_empty() {
            return Ok(Vec::new());
        }
        if text.len() <= PAR_CHUNK_BYTES {
            let enc = self
                .plain
                .encode(text, false)
                .map_err(|e| anyhow!("plain tokenize failed: {e}"))?;
            return Ok(enc.get_ids().to_vec());
        }
        let chunks = split_exact_bpe_chunks(text, PAR_CHUNK_BYTES);
        if chunks.len() == 1 {
            let enc = self
                .plain
                .encode(chunks[0], false)
                .map_err(|e| anyhow!("plain tokenize failed: {e}"))?;
            return Ok(enc.get_ids().to_vec());
        }
        let encoded: Result<Vec<Vec<u32>>> = chunks
            .par_iter()
            .map(|chunk| {
                let enc = self
                    .plain
                    .encode(*chunk, false)
                    .map_err(|e| anyhow!("plain tokenize failed: {e}"))?;
                Ok(enc.get_ids().to_vec())
            })
            .collect();
        let parts = encoded?;
        let total_len: usize = parts.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total_len);
        for part in parts {
            out.extend_from_slice(&part);
        }
        Ok(out)
    }

    /// Encode structured [`PromptSegment`]s (`DeepSeek` Recipe): explicit `Special(id)` tokens are
    /// emitted verbatim while `Text` spans are encoded in parallel with added-token matching disabled.
    ///
    /// # Errors
    /// Returns an error if any text segment fails to tokenize.
    pub fn encode_segments(&self, text_buf: &str, segments: &[PromptSegment]) -> Result<Vec<u32>> {
        const PAR_CHUNK_BYTES: usize = 32 * 1024;
        enum WorkItem<'a> {
            Special(u32),
            Text(&'a str),
        }

        let mut items: Vec<WorkItem<'_>> = Vec::with_capacity(segments.len() + 8);
        let mut text_bytes = 0usize;
        let mut text_items = 0usize;
        for &seg in segments {
            match seg {
                PromptSegment::Special(id) => items.push(WorkItem::Special(id)),
                PromptSegment::Text { start, end } => {
                    if start >= end {
                        continue;
                    }
                    let slice = &text_buf[start..end];
                    text_bytes += slice.len();
                    if slice.len() > PAR_CHUNK_BYTES {
                        for chunk in split_exact_bpe_chunks(slice, PAR_CHUNK_BYTES) {
                            if !chunk.is_empty() {
                                items.push(WorkItem::Text(chunk));
                                text_items += 1;
                            }
                        }
                    } else {
                        items.push(WorkItem::Text(slice));
                        text_items += 1;
                    }
                }
            }
        }

        if text_items >= 2 && text_bytes >= 8 * 1024 {
            let encoded: Result<Vec<Vec<u32>>> = items
                .par_iter()
                .map(|item| match item {
                    WorkItem::Special(id) => Ok(vec![*id]),
                    WorkItem::Text(s) => {
                        let enc = self
                            .plain
                            .encode(*s, false)
                            .map_err(|e| anyhow!("segment tokenize failed: {e}"))?;
                        Ok(enc.get_ids().to_vec())
                    }
                })
                .collect();
            let parts = encoded?;
            let total: usize = parts.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(total);
            for part in parts {
                out.extend_from_slice(&part);
            }
            return Ok(out);
        }

        let mut out = Vec::with_capacity(text_bytes / 3 + segments.len());
        for item in items {
            match item {
                WorkItem::Special(id) => out.push(id),
                WorkItem::Text(s) => {
                    let enc = self
                        .plain
                        .encode(s, false)
                        .map_err(|e| anyhow!("segment tokenize failed: {e}"))?;
                    out.extend_from_slice(enc.get_ids());
                }
            }
        }
        Ok(out)
    }

    /// Reports whether this tokenizer carries an added-token special vocabulary (false only for
    /// minimal synthetic test tokenizers with `"added_tokens": []`).
    #[must_use]
    pub fn has_added_vocab(&self) -> bool {
        !self.added_vocab.is_empty()
    }

    /// Encode a [`RenderedPrompt`] using 1214 span-aware special-token boundaries:
    /// explicit `special_ranges` map directly to added-vocabulary IDs, while all plain-text
    /// regions between them are tokenized without the added vocabulary.
    ///
    /// # Errors
    /// Returns an error if any plain-text region fails to encode or a special range is not
    /// present in the tokenizer's added vocabulary.
    pub fn encode_rendered(&self, rendered: &RenderedPrompt) -> Result<Vec<u32>> {
        self.encode_ids(&rendered.prompt, &rendered.special_ranges)
            .map_err(|e| anyhow!("span-aware tokenize failed: {e}"))
    }

    /// Decode all.
///
/// # Errors
/// Returns an error if the ids cannot be decoded (wrong id range or non-UTF-8 bytes).
    pub fn decode_all(&self, ids: &[u32], special: SpecialTok) -> Result<String> {
        self.inner
            .decode(ids, special.as_flag())
            .map_err(|e| anyhow!("decode failed: {e}"))
    }

    /// Incremental decoder.
    pub fn incremental_decoder(&self) -> IncrementalDecoder {
        IncrementalDecoder {
            tokenizer: self.clone(),
            tokens: Vec::with_capacity(256),
            emitted_bytes: 0,
        }
    }
}

impl TokenizerEncoder for DeepSeekTokenizer {
    fn encode_ids(&self, text: &str, special_ranges: &[Range<usize>]) -> Result<Vec<u32>, String> {
        let mut regions = Vec::with_capacity(special_ranges.len() + 1);
        let mut start = 0;
        for range in special_ranges {
            regions.push(&text[start..range.start]);
            start = range.end;
        }
        regions.push(&text[start..]);

        let encodings = self
            .plain
            .encode_batch_fast(regions, false)
            .map_err(|e| format!("plain-text batch tokenize failed: {e}"))?;

        let mut ids = Vec::new();
        for (idx, enc) in encodings.into_iter().enumerate() {
            ids.extend_from_slice(enc.get_ids());
            if let Some(range) = special_ranges.get(idx) {
                let spelling = &text[range.start..range.end];
                let id = self.added_vocab.get(spelling).copied().ok_or_else(|| {
                    format!("special token {spelling:?} is not in the added vocabulary")
                })?;
                ids.push(id);
            }
        }
        Ok(ids)
    }
}

/// Whether special (`<|...|>`) tokens are skipped while decording.
///
/// Two-valued on purpose: it mirrors the underlying tokenizer's `skip_special` knob one-to-one.
#[expect(
    clippy::exhaustive_enums,
    reason = "two-valued decorder flag (keep or skip special tokens) mirroring the underlying tokenizer knob"
)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecialTok {
    /// Keep special tokens in the decoded text (the streaming parsers need their markers).
    Keep,
    /// Skip special tokens entirely.
    Skip,
}

impl SpecialTok {
    /// The `skip_special` flag handed to the underlying tokenizer.
    fn as_flag(self) -> bool {
        match self {
            Self::Keep => false,
            Self::Skip => true,
        }
    }
}

/// UTF-8 safe incremental token-by-token decoder preserving `DeepSeek` special markers
/// (`<think>`, `</think>`, `｜DSML｜`) so the streaming parser sees exact boundaries.
pub struct IncrementalDecoder {
    tokenizer: DeepSeekTokenizer,
    tokens: Vec<u32>,
    emitted_bytes: usize,
}

impl std::fmt::Debug for IncrementalDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IncrementalDecoder")
            .field("tokens", &self.tokens.len())
            .field("emitted_bytes", &self.emitted_bytes)
            .finish_non_exhaustive()
    }
}

impl IncrementalDecoder {
    /// Push token.
    pub fn push_token(&mut self, token_id: u32) -> String {
        self.tokens.push(token_id);
        let decoded = self
            .tokenizer
            .decode_all(&self.tokens, SpecialTok::Keep)
            .unwrap_or_default();
        if decoded.len() <= self.emitted_bytes {
            return String::new();
        }
        let delta = &decoded[self.emitted_bytes..];
        // Hold back trailing replacement char while a multi-byte UTF-8 sequence is incomplete.
        if delta.ends_with('\u{FFFD}') {
            return String::new();
        }
        let out = delta.to_string();
        self.emitted_bytes = decoded.len();
        out
    }

    /// Flush.
    pub fn flush(&mut self) -> String {
        let decoded = self
            .tokenizer
            .decode_all(&self.tokens, SpecialTok::Keep)
            .unwrap_or_default();
        if decoded.len() > self.emitted_bytes {
            let out = decoded[self.emitted_bytes..].to_string();
            self.emitted_bytes = decoded.len();
            out
        } else {
            String::new()
        }
    }
}
