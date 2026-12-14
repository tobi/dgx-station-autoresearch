//! Direct `HuggingFace` `tokenizer.json` wrapper with incremental UTF-8 streaming decoder.

use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use rayon::prelude::*;
use tokenizers::Tokenizer;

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

/// Build a plain BPE tokenizer from `raw_json` with `"added_tokens"` cleared so ordinary text
/// encoding skips the added-token matcher and can NEVER emit injected control tokens.
fn build_plain_tokenizer(raw_json: &[u8]) -> Option<Tokenizer> {
    let mut val: serde_json::Value = serde_json::from_slice(raw_json).ok()?;
    let obj = val.as_object_mut()?;
    if let Some(arr) = obj.get_mut("added_tokens").and_then(serde_json::Value::as_array_mut) {
        arr.clear();
    }
    let stripped = serde_json::to_vec(&val).ok()?;
    Tokenizer::from_bytes(&stripped).ok()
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
    /// Identical BPE model with `added_tokens` cleared so ordinary text segments encode faster
    /// and cannot inject control tokens (`<｜User｜>`, `</think>`, `｜DSML｜`, `<｜deepseek_image｜>`).
    plain_inner: Arc<Tokenizer>,
}

impl std::fmt::Debug for DeepSeekTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeepSeekTokenizer")
    }
}

impl DeepSeekTokenizer {
    /// From model dir.
    ///
    /// # Errors
    /// Returns an error if `tokenizer.json` cannot be read from `model_dir` or does not parse.
    pub fn from_model_dir(model_dir: impl AsRef<Path>) -> Result<Self> {
        let path = model_dir.as_ref().join("tokenizer.json");
        let raw = std::fs::read(&path)
            .with_context(|| format!("failed to read tokenizer path: {}", path.display()))?;
        let tok = Tokenizer::from_bytes(&raw)
            .map_err(|e| anyhow!("failed to parse {}: {e}", path.display()))?;
        let inner = Arc::new(tok);
        let plain_inner = build_plain_tokenizer(&raw).map_or_else(|| Arc::clone(&inner), Arc::new);
        Ok(Self { inner, plain_inner })
    }

    /// From json str.
    ///
    /// # Errors
    /// Returns an error if the JSON text is not a valid `tokenizer.json`.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let raw = json.as_bytes();
        let tok = Tokenizer::from_bytes(raw)
            .map_err(|e| anyhow!("failed to parse tokenizer json: {e}"))?;
        let inner = Arc::new(tok);
        let plain_inner = build_plain_tokenizer(raw).map_or_else(|| Arc::clone(&inner), Arc::new);
        Ok(Self { inner, plain_inner })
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
                .plain_inner
                .encode(text, false)
                .map_err(|e| anyhow!("plain tokenize failed: {e}"))?;
            return Ok(enc.get_ids().to_vec());
        }
        let chunks = split_exact_bpe_chunks(text, PAR_CHUNK_BYTES);
        if chunks.len() == 1 {
            let enc = self
                .plain_inner
                .encode(chunks[0], false)
                .map_err(|e| anyhow!("plain tokenize failed: {e}"))?;
            return Ok(enc.get_ids().to_vec());
        }
        let encoded: Result<Vec<Vec<u32>>> = chunks
            .par_iter()
            .map(|chunk| {
                let enc = self
                    .plain_inner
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
                            .plain_inner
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
                        .plain_inner
                        .encode(s, false)
                        .map_err(|e| anyhow!("segment tokenize failed: {e}"))?;
                    out.extend_from_slice(enc.get_ids());
                }
            }
        }
        Ok(out)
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
