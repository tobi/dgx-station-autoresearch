//! Pure-Rust `llguidance` JSON & JSON-Schema constrained decoding FSM.
//!
//! Computes exact per-step allowed-token bitmasks (`[ceil(VOCAB_SIZE / 32)]` `u32`s)
//! on Grace CPU in ~30-50 us so `ds_apply_logit_mask_f32` masks disallowed tokens to `-inf`
//! before sampling. Reasoning inside `<think>...</think>` remains unconstrained; the JSON
//! constraint engages automatically once `</think>` is emitted (or immediately when thinking
//! is disabled).

use std::fmt;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow};
use ds_config::ds41;
use ds_frontend::StructuredOutputSpec;
use llguidance::api::{GrammarWithLexer, TopLevelGrammar};
use llguidance::{Matcher, ParserFactory};
use toktrie::TokEnv;
use toktrie_hf_tokenizers::ByteTokenizer;

/// Number of `u32` bitmask words required to cover `ds41::VOCAB_SIZE`.
pub const LOGIT_MASK_WORDS: usize = ds41::VOCAB_SIZE.div_ceil(32);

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
    pub fn as_tla_str(self) -> &'static str {
        match self {
            Self::WaitingForThinkClose => "waiting_think",
            Self::Active => "active",
            Self::Done => "done",
        }
    }
}

/// Shared, boot-time-initialized `llguidance` parser factory (one per `ds-engine` instance).
pub struct StructuredFactory {
    factory: Arc<ParserFactory>,
    think_close_token_id: Option<u32>,
}

impl fmt::Debug for StructuredFactory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredFactory")
            .field("think_close_token_id", &self.think_close_token_id)
            .finish_non_exhaustive()
    }
}

impl StructuredFactory {
    /// Builds a [`StructuredFactory`] from the checkpoint's `tokenizer.json`.
    ///
    /// # Errors
    ///
    /// Returns an error if `tokenizer.json` cannot be read or converted into a `toktrie` `TokEnv`.
    pub fn from_tokenizer_file(tokenizer_json: &Path, think_close_token_id: Option<u32>) -> Result<Self> {
        let bt = ByteTokenizer::from_file(tokenizer_json)
            .map_err(|e| anyhow!("load ByteTokenizer from {}: {e}", tokenizer_json.display()))?;
        let tok_env: TokEnv = bt.into_tok_env(Some(ds41::VOCAB_SIZE)).map_err(|e| {
            anyhow!("build toktrie TokEnv from {}: {e}", tokenizer_json.display())
        })?;
        let factory = ParserFactory::new_simple(&tok_env)
            .map_err(|e| anyhow!("init llguidance ParserFactory: {e}"))?;
        Ok(Self {
            factory: Arc::new(factory),
            think_close_token_id,
        })
    }

    /// Compiles a [`StructuredOutputSpec`] into a live [`StructuredConstraint`] for one request.
    ///
    /// # Errors
    ///
    /// Returns an error if the JSON Schema is invalid or rejected by `llguidance`.
    pub fn build_constraint(
        &self,
        spec: &StructuredOutputSpec,
        thinking: ThinkingMode,
    ) -> Result<StructuredConstraint> {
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
        let matcher = Matcher::new(Ok(parser));
        let phase = if thinking == ThinkingMode::Enabled && self.think_close_token_id.is_some() {
            ConstraintPhase::WaitingForThinkClose
        } else {
            ConstraintPhase::Active
        };
        Ok(StructuredConstraint {
            phase,
            think_close_token_id: self.think_close_token_id,
            matcher,
            mask_buf: vec![u32::MAX; LOGIT_MASK_WORDS],
        })
    }
}

/// Per-request `llguidance` constrained-decoding state machine.
pub struct StructuredConstraint {
    phase: ConstraintPhase,
    think_close_token_id: Option<u32>,
    matcher: Matcher,
    mask_buf: Vec<u32>,
}

impl fmt::Debug for StructuredConstraint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StructuredConstraint")
            .field("phase", &self.phase)
            .field("think_close_token_id", &self.think_close_token_id)
            .finish_non_exhaustive()
    }
}

impl StructuredConstraint {
    /// Current lifecycle phase of this constraint.
    #[inline]
    pub fn phase(&self) -> ConstraintPhase {
        self.phase
    }

    /// Computes the allowed-token bitmask if `Active`; returns `None` while waiting for `</think>` or `Done`.
    ///
    /// # Errors
    ///
    /// Returns an error if `llguidance` fails to compute the token bitmask.
    pub fn compute_mask(&mut self) -> Result<Option<&[u32]>> {
        if self.phase != ConstraintPhase::Active {
            return Ok(None);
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
        Ok(Some(&self.mask_buf))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write as _;

    #[test]
    fn everystate_conform_structured_output_trace() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let tok_path = root.join("models/deepseek-4.1-flash-1214/tokenizer.json");
        if !tok_path.exists() {
            return;
        }
        let think_close_id = 128_799u32;
        let factory = StructuredFactory::from_tokenizer_file(&tok_path, Some(think_close_id))
            .expect("load StructuredFactory");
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
        c.on_token(think_close_id).expect("close think");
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
}
