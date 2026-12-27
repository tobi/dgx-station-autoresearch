//! `OpenAI` Responses API wire types (`/v1/responses`), adapted cleanly for DeepSeek-V4.1-Flash.

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use serde::de::{self, Deserializer, SeqAccess, Visitor};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Deserialize)]
/// `ResponsesRequest` payload.
pub struct ResponsesRequest {
    #[serde(default)]
    /// Optional model.
    pub model: Option<String>,
    /// Input.
    pub input: ResponsesInput,
    #[serde(default)]
    /// Optional instructions.
    pub instructions: Option<String>,
    #[serde(default)]
    /// List of tools.
    pub tools: Vec<ResponseTool>,
    #[serde(default)]
    /// Optional tool choice.
    pub tool_choice: Option<Value>,
    #[serde(default = "default_true")]
    /// Whether parallel tool calls.
    pub parallel_tool_calls: bool,
    #[serde(default)]
    /// Optional max output tokens.
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    /// Optional reasoning.
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    /// Optional stream.
    pub stream: Option<bool>,
    #[serde(default)]
    /// Optional temperature.
    pub temperature: Option<f32>,
    #[serde(default)]
    /// Optional top p.
    pub top_p: Option<f32>,
    #[serde(default)]
    /// Optional seed.
    pub seed: Option<u64>,
    #[serde(default)]
    /// Optional stop.
    pub stop: Option<StopSequences>,
    #[serde(default)]
    /// Optional metadata.
    pub metadata: Option<HashMap<String, String>>,
    #[serde(default)]
    /// Optional user.
    pub user: Option<String>,
    #[serde(default)]
    /// Optional store.
    pub store: Option<bool>,
    #[serde(default)]
    /// Optional ignore eos.
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    /// Optional structured text output format (`text.format`).
    pub text: Option<ResponseTextConfig>,
    #[serde(default)]
    /// Optional `OpenAI`-style `response_format` (`json_object` / `json_schema`).
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    /// Optional `vLLM`-style `guided_json` JSON Schema value.
    pub guided_json: Option<Value>,
    #[serde(default)]
    /// Optional prefix-cache partition salt (matching `vLLM` / `SGLang` / Magnitude).
    pub cache_salt: Option<String>,
    #[serde(default)]
    /// Optional strict token suppression map (`token_id_str -> -100.0`).
    pub logit_bias: Option<BTreeMap<String, f64>>,
}

/// Normalized structured-output constraint passed to the inference engine.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum StructuredOutputSpec {
    /// Any valid JSON object (`{"type": "json_object"}`).
    JsonObject,
    /// JSON matching an explicit JSON Schema (`json_schema` / `guided_json`).
    JsonSchema(Value),
}

/// `OpenAI` Responses API `text` configuration block (`{"format": ...}`).
#[derive(Debug, Clone, Deserialize, Default)]
pub struct ResponseTextConfig {
    #[serde(default)]
    /// Optional output format constraint.
    pub format: Option<ResponseFormat>,
}

/// `OpenAI` `response_format` / `text.format` payload (`text`, `json_object`, or `json_schema`).
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseFormat {
    /// Format type: `"text"`, `"json_object"`, or `"json_schema"`.
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    /// Top-level schema (Responses API `text.format.schema`).
    pub schema: Option<Value>,
    #[serde(default)]
    /// Nested schema object (Chat Completions `response_format.json_schema`).
    pub json_schema: Option<ResponseJsonSchema>,
}

/// Nested `json_schema` object inside `response_format`.
#[derive(Debug, Clone, Deserialize)]
pub struct ResponseJsonSchema {
    #[serde(default)]
    /// Optional schema name.
    pub name: Option<String>,
    #[serde(default)]
    /// JSON Schema definition.
    pub schema: Option<Value>,
}

impl ResponseFormat {
    /// Resolves this format into a [`StructuredOutputSpec`], returning `None` for plain text.
    ///
    /// # Errors
    ///
    /// Returns an error message if `type` is unsupported or `json_schema` lacks a `schema` object.
    pub fn to_structured_spec(&self) -> Result<Option<StructuredOutputSpec>, String> {
        match self.kind.as_str() {
            "text" | "" => Ok(None),
            "json_object" => Ok(Some(StructuredOutputSpec::JsonObject)),
            "json_schema" => {
                let schema = self
                    .schema
                    .clone()
                    .or_else(|| self.json_schema.as_ref().and_then(|j| j.schema.clone()))
                    .ok_or_else(|| {
                        "json_schema format requires a `schema` JSON Schema object".to_string()
                    })?;
                Ok(Some(StructuredOutputSpec::JsonSchema(schema)))
            }
            other => Err(format!("unsupported response_format type: `{other}`")),
        }
    }
}

fn default_true() -> bool {
    true
}

impl ResponsesRequest {
    /// Resolves `text.format`, `response_format`, or `guided_json` into a [`StructuredOutputSpec`].
    ///
    /// # Errors
    ///
    /// Returns an error message if the requested format is unsupported or malformed.
    pub fn structured_output_spec(&self) -> Result<Option<StructuredOutputSpec>, String> {
        if let Some(ref schema) = self.guided_json {
            return Ok(Some(StructuredOutputSpec::JsonSchema(schema.clone())));
        }
        if let Some(fmt) = self.text.as_ref().and_then(|t| t.format.as_ref()) {
            return fmt.to_structured_spec();
        }
        if let Some(ref fmt) = self.response_format {
            return fmt.to_structured_spec();
        }
        Ok(None)
    }

    /// Validates and normalizes `logit_bias` into a sorted, deduplicated list of suppressed token IDs.
    ///
    /// Strict token suppression only:
    /// - `None` or an empty `{}` map returns `Ok(Vec::new())` (unconstrained).
    /// - Every key must parse as a base-10 non-negative integer token ID strictly `< ds41::VOCAB_SIZE`.
    /// - Every value must be finite and equal to `-100.0`.
    /// - Suppressing the `</think>` end-of-thinking token (`THINK_END_TOKEN_ID`) is rejected so
    ///   clients cannot trap thinking mode open indefinitely.
    ///
    /// # Errors
    ///
    /// Returns an error message when any key or value violates the strict suppression rules.
    pub fn suppressed_tokens(&self) -> Result<Vec<u32>, String> {
        let Some(ref map) = self.logit_bias else {
            return Ok(Vec::new());
        };
        if map.is_empty() {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(map.len());
        for (raw_id, &bias) in map {
            if raw_id.is_empty() || !raw_id.bytes().all(|b| b.is_ascii_digit()) {
                return Err(format!(
                    "logit_bias key `{raw_id}` must be a base-10 non-negative integer token ID in 0..{}",
                    ds_config::ds41::VOCAB_SIZE
                ));
            }
            let Ok(tok_id) = raw_id.parse::<u32>() else {
                return Err(format!(
                    "logit_bias token ID `{raw_id}` is out of range (must be < {})",
                    ds_config::ds41::VOCAB_SIZE
                ));
            };
            let tok_usize = usize::try_from(tok_id).unwrap_or(usize::MAX);
            if tok_usize >= ds_config::ds41::VOCAB_SIZE {
                return Err(format!(
                    "logit_bias token ID {tok_id} is out of range (must be < {})",
                    ds_config::ds41::VOCAB_SIZE
                ));
            }
            if !bias.is_finite() || bias.to_bits() != (-100.0_f64).to_bits() {
                return Err(format!(
                    "logit_bias only supports strict token suppression (-100.0); got {bias} for token ID {tok_id}"
                ));
            }
            if tok_id == crate::template::THINK_END_TOKEN_ID {
                return Err(format!(
                    "logit_bias cannot suppress the </think> end-of-thinking token (ID {})",
                    crate::template::THINK_END_TOKEN_ID
                ));
            }
            out.push(tok_id);
        }
        out.sort_unstable();
        out.dedup();
        Ok(out)
    }

    /// Whether the transcript declares tools in place.
    pub fn has_additional_tools(&self) -> bool {
        matches!(&self.input, ResponsesInput::Items(items) if items.iter().any(|item| matches!(item, ResponseInputItem::AdditionalTools { .. })))
    }

    /// Check updates without hoisting future tools into the initial system message.
    ///
    /// # Errors
    /// Rejects invalid declarations, disabled tools and shadowing of top-level tools.
    pub fn validate_additional_tools(&self) -> Result<(), String> {
        let ResponsesInput::Items(items) = &self.input else {
            return Ok(());
        };
        let mut reserved = None;
        for item in items {
            let ResponseInputItem::AdditionalTools { role, tools } = item else {
                continue;
            };
            if self.tool_choice.as_ref().and_then(Value::as_str) == Some("none") {
                return Err("additional_tools conflicts with tool_choice: none".into());
            }
            if !matches!(role.as_str(), "developer" | "system") || tools.is_empty() {
                return Err(
                    "additional_tools requires a developer or system role and nonempty tools"
                        .into(),
                );
            }
            let names = reserved.get_or_insert_with(|| {
                self.tools
                    .iter()
                    .filter_map(ResponseTool::resolved_name)
                    .collect::<std::collections::BTreeSet<_>>()
            });
            for tool in tools {
                let name = tool.name.as_deref().unwrap_or_default();
                if tool.kind != "function"
                    || name.trim().is_empty()
                    || tool.function.is_some()
                    || !tool.parameters.as_ref().is_some_and(Value::is_object)
                {
                    return Err(
                        "additional_tools requires named function tools with object parameters"
                            .into(),
                    );
                }
                if names.contains(name) {
                    return Err(format!(
                        "additional_tools cannot replace top-level tool {name}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Collect image URLs in prompt order across messages and tool results.
    pub fn collect_image_urls(&self) -> Vec<&str> {
        let mut urls = Vec::new();
        if let ResponsesInput::Items(items) = &self.input {
            for item in items {
                let (ResponseInputItem::Message {
                    content: ResponseMessageContent::Parts(parts),
                    ..
                }
                | ResponseInputItem::FunctionCallOutput {
                    output: ResponseToolOutput::Parts(parts),
                    ..
                }) = item
                else {
                    continue;
                };
                for part in parts {
                    if let Some(url) = part.image_url_str() {
                        urls.push(url);
                    }
                }
            }
        }
        urls
    }
}

#[derive(Debug, Clone)]
/// `ResponsesInput` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed OpenAI `input` wire shapes; every deserializer/matcher must stay total so an unhandeled input form can never be silently accepted"
)]
pub enum ResponsesInput {
    /// Text.
    Text(String),
    /// Items.
    Items(Vec<ResponseInputItem>),
}

impl<'de> Deserialize<'de> for ResponsesInput {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct InputVisitor;
        impl<'de> Visitor<'de> for InputVisitor {
            type Value = ResponsesInput;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string or a list of Responses input items")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(ResponsesInput::Text(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(ResponsesInput::Text(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(ResponsesInput::Items(items))
            }
        }
        deserializer.deserialize_any(InputVisitor)
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
/// `ResponseInputItem` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed OpenAI output-item input union; a new tag needs a deserializer arm and must therefore break every match"
)]
pub enum ResponseInputItem {
    /// Function Call.
    FunctionCall {
        #[serde(rename = "type")]
        /// Kind.
        kind: FunctionCallTag,
        #[serde(default)]
        /// Call id.
        call_id: String,
        /// Name.
        name: String,
        /// Arguments.
        arguments: String,
    },
    /// Function Call Output.
    FunctionCallOutput {
        #[serde(rename = "type")]
        /// Kind.
        kind: FunctionCallOutputTag,
        /// Call id.
        call_id: String,
        /// Output.
        output: ResponseToolOutput,
    },
    /// Reasoning.
    Reasoning {
        #[serde(rename = "type")]
        /// Kind.
        kind: ReasoningTag,
        #[serde(default)]
        /// List of content.
        content: Vec<ReasoningTextPart>,
        #[serde(default)]
        /// List of summary.
        summary: Vec<ReasoningTextPart>,
    },
    /// Incremental function declarations at this position in the transcript.
    #[serde(deserialize_with = "deserialize_additional_tools")]
    AdditionalTools {
        /// Developer or system.
        role: String,
        /// Newly available or replaced functions.
        tools: Vec<ResponseTool>,
    },
    /// Message.
    #[serde(deserialize_with = "deserialize_message")]
    Message {
        /// Role.
        role: String,
        /// Content.
        content: ResponseMessageContent,
    },
}

// Prevent the untagged fallback from swallowing malformed updates with content.
fn deserialize_message<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<(String, ResponseMessageContent), D::Error> {
    #[derive(Deserialize)]
    struct Message {
        #[serde(rename = "type")]
        kind: Option<String>,
        role: String,
        content: ResponseMessageContent,
        tools: Option<de::IgnoredAny>,
    }
    let msg = Message::deserialize(deserializer)?;
    if !matches!(
        msg.role.as_str(),
        "developer" | "system" | "user" | "assistant"
    ) {
        return Err(de::Error::custom("unsupported message role"));
    }
    if msg.kind.as_deref() == Some("additional_tools") || msg.tools.is_some() {
        return Err(de::Error::custom("unexpected tools in message"));
    }
    Ok((msg.role, msg.content))
}

fn deserialize_additional_tools<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<(String, Vec<ResponseTool>), D::Error> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Update {
        #[serde(rename = "type")]
        kind: String,
        role: String,
        tools: Vec<Function>,
    }
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Function {
        #[serde(rename = "type")]
        kind: String,
        name: String,
        description: Option<String>,
        parameters: serde_json::Map<String, Value>,
        #[serde(rename = "strict")]
        _strict: Option<bool>,
    }
    let update = Update::deserialize(deserializer)?;
    if update.kind != "additional_tools" {
        return Err(de::Error::custom("expected additional_tools"));
    }
    let tools = update
        .tools
        .into_iter()
        .map(|tool| ResponseTool {
            kind: tool.kind,
            name: Some(tool.name),
            description: tool.description,
            parameters: Some(Value::Object(tool.parameters)),
            function: None,
        })
        .collect();
    Ok((update.role, tools))
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
/// `FunctionCallTag` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "fixed `function_call` tag discriminator of the OpenAI wire format"
)]
pub enum FunctionCallTag {
    /// Function Call.
    FunctionCall,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
/// `FunctionCallOutputTag` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "fixed `function_call_output` tag discriminator of the OpenAI wire format"
)]
pub enum FunctionCallOutputTag {
    /// Function Call Output.
    FunctionCallOutput,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
/// `ReasoningTag` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "fixed `reasoning` tag discriminator of the OpenAI wire format"
)]
pub enum ReasoningTag {
    /// Reasoning.
    Reasoning,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
/// `ResponseMessageContent` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "fixed OpenAI message-content part set (`input_text`/`output_text`); matches must stay total"
)]
pub enum ResponseMessageContent {
    /// Text.
    Text(String),
    /// Parts.
    Parts(Vec<ResponseContentPart>),
}

impl ResponseMessageContent {
    /// Write text.
    ///
    /// # Errors
    /// Returns a formatting error if the underlying writer rejects the text.
    pub fn write_text(&self, out: &mut impl fmt::Write) -> fmt::Result {
        match self {
            Self::Text(s) => out.write_str(s),
            Self::Parts(parts) => {
                let mut wrote = false;
                for p in parts {
                    if p.image_url_str().is_some() {
                        out.write_str("<｜deepseek_image｜>")?;
                        wrote = true;
                    } else if let Some(t) = p.text() {
                        if wrote {
                            out.write_str("\n")?;
                        }
                        out.write_str(t)?;
                        wrote = true;
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
/// `ResponseContentPart` payload.
pub struct ResponseContentPart {
    #[serde(rename = "type")]
    /// Kind.
    pub kind: String,
    #[serde(default)]
    /// Optional text.
    pub text: Option<String>,
    #[serde(default)]
    /// Optional image url.
    pub image_url: Option<serde_json::Value>,
}

impl ResponseContentPart {
    /// Text.
    pub fn text(&self) -> Option<&str> {
        self.text.as_deref()
    }

    /// Image url str.
    pub fn image_url_str(&self) -> Option<&str> {
        let v = self.image_url.as_ref()?;
        if let Some(s) = v.as_str() {
            return Some(s);
        }
        v.get("url").and_then(|u| u.as_str())
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
/// `ResponseToolOutput` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed tool-output wire shapes; an unhandeled form must break the deserializer rather than be guessed"
)]
pub enum ResponseToolOutput {
    /// Text.
    Text(String),
    /// Parts.
    Parts(Vec<ResponseContentPart>),
}

impl ResponseToolOutput {
    /// Write text.
    ///
    /// # Errors
    /// Returns a formatting error if the underlying writer rejects the text.
    pub fn write_text(&self, out: &mut impl fmt::Write) -> fmt::Result {
        match self {
            Self::Text(s) => out.write_str(s),
            Self::Parts(parts) => {
                for (i, p) in parts.iter().enumerate() {
                    if i > 0 {
                        out.write_str("\n")?;
                    }
                    if p.image_url_str().is_some() {
                        out.write_str(crate::template::IMAGE_TOKEN)?;
                    } else if let Some(t) = p.text() {
                        out.write_str(t)?;
                    }
                }
                Ok(())
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `ReasoningTextPart` payload.
pub struct ReasoningTextPart {
    #[serde(rename = "type", default = "default_reasoning_text_type")]
    /// Kind.
    pub kind: String,
    /// Text.
    pub text: String,
}

fn default_reasoning_text_type() -> String {
    "reasoning_text".to_string()
}

fn deserialize_opt_string_or_int<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OptStringOrIntVisitor;
    impl<'de> Visitor<'de> for OptStringOrIntVisitor {
        type Value = Option<String>;
        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a string, integer, or null")
        }
        fn visit_none<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
            d.deserialize_any(OptStringOrIntVisitor)
        }
        fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
            Ok(Some(v.to_owned()))
        }
        fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
            Ok(Some(v))
        }
        fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
            Ok(Some(v.to_string()))
        }
        fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
            Ok(Some(v.to_string()))
        }
    }
    deserializer.deserialize_option(OptStringOrIntVisitor)
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
/// `ResponsesReasoning` payload.
pub struct ResponsesReasoning {
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_opt_string_or_int"
    )]
    /// Optional effort.
    pub effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Optional summary.
    pub summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `ResponseTool` payload.
pub struct ResponseTool {
    #[serde(rename = "type")]
    /// Kind.
    pub kind: String,
    #[serde(default)]
    /// Optional name.
    pub name: Option<String>,
    #[serde(default)]
    /// Optional description.
    pub description: Option<String>,
    #[serde(default)]
    /// Optional parameters.
    pub parameters: Option<Value>,
    #[serde(default)]
    /// Optional function.
    pub function: Option<LegacyFunctionDef>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `LegacyFunctionDef` payload.
pub struct LegacyFunctionDef {
    /// Name.
    pub name: String,
    #[serde(default)]
    /// Optional description.
    pub description: Option<String>,
    #[serde(default)]
    /// Optional parameters.
    pub parameters: Option<Value>,
}

impl ResponseTool {
    /// Resolved name.
    pub fn resolved_name(&self) -> Option<&str> {
        self.name
            .as_deref()
            .or_else(|| self.function.as_ref().map(|f| f.name.as_str()))
    }

    /// Resolved description.
    pub fn resolved_description(&self) -> Option<&str> {
        self.description
            .as_deref()
            .or_else(|| self.function.as_ref().and_then(|f| f.description.as_deref()))
    }

    /// Resolved parameters.
    pub fn resolved_parameters(&self) -> Option<&Value> {
        self.parameters
            .as_ref()
            .or_else(|| self.function.as_ref().and_then(|f| f.parameters.as_ref()))
    }
}

// -----------------------------------------------------------------------------
// Responses API Output & Streaming Types
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
/// `ResponsesResponse` payload.
pub struct ResponsesResponse {
    /// Id.
    pub id: String,
    /// Object.
    pub object: &'static str,
    /// Created at.
    pub created_at: u64,
    /// Status.
    pub status: &'static str,
    /// Model.
    pub model: String,
    /// List of output.
    pub output: Vec<ResponseOutputItem>,
    /// Output text.
    pub output_text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional usage.
    pub usage: Option<ResponseUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional reasoning.
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional incomplete details.
    pub incomplete_details: Option<IncompleteDetails>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional error.
    pub error: Option<Value>,
}

#[derive(Debug, Clone, Serialize)]
/// `IncompleteDetails` payload.
pub struct IncompleteDetails {
    /// Reason.
    pub reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
/// `ResponseUsage` payload.
pub struct ResponseUsage {
    /// Input tokens.
    pub input_tokens: usize,
    /// Input tokens details.
    pub input_tokens_details: InputTokensDetails,
    /// Output tokens.
    pub output_tokens: usize,
    /// Output tokens details.
    pub output_tokens_details: OutputTokensDetails,
    /// Total tokens.
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
/// `InputTokensDetails` payload.
pub struct InputTokensDetails {
    /// Cached tokens.
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
/// `OutputTokensDetails` payload.
pub struct OutputTokensDetails {
    /// Reasoning tokens.
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
/// `ResponseOutputItem` variant set.
#[expect(
    clippy::exhaustive_enums,
    reason = "closed `output` item set of the Responses API; the SSE machine and parsers match it exhaustively"
)]
pub enum ResponseOutputItem {
    /// Reasoning.
    Reasoning {
        /// Id.
        id: String,
        /// Status.
        status: &'static str,
        /// List of content.
        content: Vec<ReasoningTextPart>,
        /// List of summary.
        summary: Vec<ReasoningTextPart>,
    },
    /// Message.
    Message {
        /// Id.
        id: String,
        /// Status.
        status: &'static str,
        /// Role.
        role: &'static str,
        /// List of content.
        content: Vec<OutputTextPart>,
    },
    /// Function Call.
    FunctionCall {
        /// Id.
        id: String,
        /// Status.
        status: &'static str,
        /// Call id.
        call_id: String,
        /// Name.
        name: String,
        /// Arguments.
        arguments: String,
    },
}

#[derive(Debug, Clone, Serialize)]
/// `OutputTextPart` payload.
pub struct OutputTextPart {
    #[serde(rename = "type")]
    /// Kind.
    pub kind: &'static str,
    /// Text.
    pub text: String,
    /// List of annotations.
    pub annotations: Vec<Value>,
}

impl OutputTextPart {
    /// New.
    pub fn new(text: String) -> Self {
        Self {
            kind: "output_text",
            text,
            annotations: Vec::new(),
        }
    }
}

/// Accepts either a single stop string (`"END"`) or an array of stop strings (`["END", "\n\n"]`),
/// matching both `OpenAI` `/v1/responses` and `/v1/chat/completions`.
#[derive(Debug, Clone)]
#[expect(
    clippy::exhaustive_enums,
    reason = "`stop` accepts exactly a string or a string list on the OpenAI wire; a third shape must break deserialization"
)]
pub enum StopSequences {
    /// Single.
    Single(String),
    /// Many.
    Many(Vec<String>),
}

impl StopSequences {
    /// Into non empty.
    pub fn into_non_empty(self) -> Vec<String> {
        match self {
            Self::Single(s) => {
                if s.is_empty() {
                    Vec::new()
                } else {
                    vec![s]
                }
            }
            Self::Many(v) => v.into_iter().filter(|s| !s.is_empty()).collect(),
        }
    }

    /// As non empty vec.
    pub fn as_non_empty_vec(&self) -> Vec<String> {
        self.clone().into_non_empty()
    }
}

impl<'de> Deserialize<'de> for StopSequences {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StopVisitor;
        impl<'de> Visitor<'de> for StopVisitor {
            type Value = StopSequences;
            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a stop string or a list of stop strings")
            }
            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StopSequences::Single(v.to_owned()))
            }
            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StopSequences::Single(v))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(StopSequences::Many(items))
            }
        }
        deserializer.deserialize_any(StopVisitor)
    }
}

/// Sequenced SSE event payload for `POST /v1/responses` (`stream: true`).
#[derive(Debug, Clone, Serialize)]
pub struct SequencedSseEvent<T: Serialize> {
    #[serde(rename = "type")]
    /// Event type.
    pub event_type: &'static str,
    /// Sequence number.
    pub sequence_number: u64,
    #[serde(flatten)]
    /// Body.
    pub body: T,
}

// -----------------------------------------------------------------------------
// OpenAI Chat Completions API Types (`/v1/chat/completions`)
// -----------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
/// `ChatCompletionRequest` payload.
pub struct ChatCompletionRequest {
    #[serde(default)]
    /// Optional model.
    pub model: Option<String>,
    /// List of messages.
    pub messages: Vec<ChatMessage>,
    #[serde(default)]
    /// List of tools.
    pub tools: Vec<ResponseTool>,
    #[serde(default)]
    /// Optional tool choice.
    pub tool_choice: Option<Value>,
    #[serde(default = "default_true")]
    /// Whether parallel tool calls.
    pub parallel_tool_calls: bool,
    #[serde(default)]
    /// Optional max completion tokens.
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    /// Optional max tokens.
    pub max_tokens: Option<usize>,
    #[serde(default)]
    /// Optional temperature.
    pub temperature: Option<f32>,
    #[serde(default)]
    /// Optional top p.
    pub top_p: Option<f32>,
    #[serde(default)]
    /// Optional n.
    pub n: Option<usize>,
    #[serde(default)]
    /// Optional stream.
    pub stream: Option<bool>,
    #[serde(default)]
    /// Optional stream options.
    pub stream_options: Option<ChatStreamOptions>,
    #[serde(default)]
    /// Optional stop.
    pub stop: Option<StopSequences>,
    #[serde(default)]
    /// Optional seed.
    pub seed: Option<u64>,
    #[serde(default)]
    /// Optional user.
    pub user: Option<String>,
    #[serde(default, deserialize_with = "deserialize_opt_string_or_int")]
    /// Optional reasoning effort.
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    /// Optional reasoning.
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    /// Optional chat template kwargs.
    pub chat_template_kwargs: Option<Value>,
    #[serde(default)]
    /// Optional ignore eos.
    pub ignore_eos: Option<bool>,
    #[serde(default)]
    /// Optional `OpenAI` `response_format` (`text` / `json_object` / `json_schema`).
    pub response_format: Option<ResponseFormat>,
    #[serde(default)]
    /// Optional `vLLM`-style `guided_json` JSON Schema value.
    pub guided_json: Option<Value>,
    #[serde(default)]
    /// Optional prefix-cache partition salt (matching `vLLM` / `SGLang` / Magnitude).
    pub cache_salt: Option<String>,
    #[serde(default)]
    /// Optional strict token suppression map (`token_id_str -> -100.0`).
    pub logit_bias: Option<BTreeMap<String, f64>>,
}

#[derive(Debug, Clone, Deserialize, Default)]
/// `ChatStreamOptions` payload.
pub struct ChatStreamOptions {
    #[serde(default)]
    /// Optional include usage.
    pub include_usage: Option<bool>,
}

#[derive(Debug, Clone, Deserialize)]
/// `ChatMessage` payload.
pub struct ChatMessage {
    /// Role.
    pub role: String,
    #[serde(default)]
    /// Optional content.
    pub content: Option<ResponseMessageContent>,
    #[serde(default)]
    /// Optional reasoning content.
    pub reasoning_content: Option<String>,
    #[serde(default)]
    /// Optional tool calls.
    pub tool_calls: Option<Vec<ChatToolCall>>,
    #[serde(default)]
    /// Optional tool call id.
    pub tool_call_id: Option<String>,
    #[serde(default)]
    /// Optional name.
    pub name: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `ChatToolCall` payload.
pub struct ChatToolCall {
    /// Id.
    pub id: String,
    #[serde(rename = "type", default = "default_function_tool_type")]
    /// Kind.
    pub kind: String,
    /// Function.
    pub function: ChatToolCallFunction,
}

fn default_function_tool_type() -> String {
    "function".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// `ChatToolCallFunction` payload.
pub struct ChatToolCallFunction {
    /// Name.
    pub name: String,
    /// Arguments.
    pub arguments: String,
}

impl ChatCompletionRequest {
    /// Convert a `/v1/chat/completions` request into a [`ResponsesRequest`] so both APIs
    /// share the exact same zero-churn arena DeepSeek-V4.1 prompt formatter.
    ///
    /// # Errors
    /// Returns `(message, param)` for an unsupported/invalid chat-completion request: empty or
    /// malformed `messages`, `n != 1`, an unknown role, or an unsupported content part.
    pub fn to_responses_request(&self) -> Result<ResponsesRequest, (String, &'static str)> {
        let items = self.convert_chat_messages()?;
        Ok(ResponsesRequest {
            model: self.model.clone(),
            input: ResponsesInput::Items(items),
            instructions: None,
            tools: self.tools.clone(),
            tool_choice: self.tool_choice.clone(),
            parallel_tool_calls: self.parallel_tool_calls,
            max_output_tokens: self.max_completion_tokens.or(self.max_tokens),
            reasoning: self.chat_reasoning(),
            stream: self.stream,
            temperature: self.temperature,
            top_p: self.top_p,
            seed: self.seed,
            stop: self.stop.clone(),
            metadata: None,
            user: self.user.clone(),
            store: None,
            ignore_eos: self.ignore_eos,
            text: None,
            response_format: self.response_format.clone(),
            guided_json: self.guided_json.clone(),
            cache_salt: self.cache_salt.clone(),
            logit_bias: self.logit_bias.clone(),
        })
    }

    /// Convert the chat `messages` array into Responses `input` items.
    ///
    /// # Errors
    /// Returns `(message, param)` for an empty `messages` array, a `n != 1` request, or a message
    /// role this server cannot express as a Responses item.
    fn convert_chat_messages(&self) -> Result<Vec<ResponseInputItem>, (String, &'static str)> {
        if self.messages.is_empty() {
            return Err((
                "messages must be a non-empty array".to_string(),
                "messages",
            ));
        }
        if let Some(n) = self.n
            && n != 1
        {
            return Err((
                format!("n must be 1 (got {n})"),
                "n",
            ));
        }
        let mut items = Vec::with_capacity(self.messages.len());
        for msg in &self.messages {
            match msg.role.as_str() {
                "system" | "developer" | "user" => {
                    items.push(ResponseInputItem::Message {
                        role: msg.role.clone(),
                        content: msg
                            .content
                            .clone()
                            .unwrap_or_else(|| ResponseMessageContent::Text(String::new())),
                    });
                }
                "assistant" => {
                    if let Some(reasoning) = msg.reasoning_content.clone() {
                        items.push(ResponseInputItem::Reasoning {
                            kind: ReasoningTag::Reasoning,
                            content: vec![ReasoningTextPart {
                                kind: "reasoning_text".into(),
                                text: reasoning,
                            }],
                            summary: Vec::new(),
                        });
                    }
                    if let Some(content) = msg.content.clone() {
                        items.push(ResponseInputItem::Message {
                            role: "assistant".into(),
                            content,
                        });
                    }
                    if let Some(calls) = &msg.tool_calls {
                        for call in calls {
                            items.push(ResponseInputItem::FunctionCall {
                                kind: FunctionCallTag::FunctionCall,
                                call_id: call.id.clone(),
                                name: call.function.name.clone(),
                                arguments: call.function.arguments.clone(),
                            });
                        }
                    }
                }
                "tool" | "function" => {
                    let output = match msg.content.clone() {
                        Some(ResponseMessageContent::Text(s)) => ResponseToolOutput::Text(s),
                        Some(ResponseMessageContent::Parts(parts)) => {
                            ResponseToolOutput::Parts(parts)
                        }
                        None => ResponseToolOutput::Text(String::new()),
                    };
                    items.push(ResponseInputItem::FunctionCallOutput {
                        kind: FunctionCallOutputTag::FunctionCallOutput,
                        call_id: msg
                            .tool_call_id
                            .clone()
                            .or_else(|| msg.name.clone())
                            .unwrap_or_default(),
                        output,
                    });
                }
                other => {
                    return Err((
                        format!("unsupported message role '{other}'"),
                        "messages",
                    ));
                }
            }
        }
        Ok(items)
    }

    /// Effective `reasoning` block of a chat request (`reconing_effort` and chat-template kwargs).
    fn chat_reasoning(&self) -> Option<ResponsesReasoning> {
        let mut reasoning = self.reasoning.clone();
        if reasoning.is_none()
            && let Some(eff) = self.reasoning_effort.clone()
        {
            reasoning = Some(ResponsesReasoning {
                effort: Some(eff),
                summary: None,
            });
        }
        if let Some(kwargs) = &self.chat_template_kwargs {
            let explicit_off = kwargs
                .get("thinking")
                .and_then(serde_json::Value::as_bool)
                .or_else(|| kwargs.get("enable_thinking").and_then(serde_json::Value::as_bool));
            if explicit_off == Some(false) {
                reasoning = Some(ResponsesReasoning {
                    effort: Some("none".into()),
                    summary: None,
                });
            }
        }
        reasoning
    }
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionResponse` payload.
pub struct ChatCompletionResponse {
    /// Id.
    pub id: String,
    /// Object.
    pub object: &'static str,
    /// Created.
    pub created: u64,
    /// Model.
    pub model: String,
    /// List of choices.
    pub choices: Vec<ChatCompletionChoice>,
    /// Usage.
    pub usage: ChatCompletionUsage,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionChoice` payload.
pub struct ChatCompletionChoice {
    /// Index.
    pub index: u32,
    /// Message.
    pub message: ChatAssistantMessage,
    /// Optional logprobs.
    pub logprobs: Option<Value>,
    /// Finish reason.
    pub finish_reason: &'static str,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatAssistantMessage` payload.
pub struct ChatAssistantMessage {
    /// Role.
    pub role: &'static str,
    /// Optional content.
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional reasoning content.
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional tool calls.
    pub tool_calls: Option<Vec<ChatToolCall>>,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionUsage` payload.
pub struct ChatCompletionUsage {
    /// Prompt tokens.
    pub prompt_tokens: usize,
    /// Completion tokens.
    pub completion_tokens: usize,
    /// Total tokens.
    pub total_tokens: usize,
    /// Prompt tokens details.
    pub prompt_tokens_details: ChatPromptTokensDetails,
    /// Completion tokens details.
    pub completion_tokens_details: ChatCompletionTokensDetails,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatPromptTokensDetails` payload.
pub struct ChatPromptTokensDetails {
    /// Cached tokens.
    pub cached_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionTokensDetails` payload.
pub struct ChatCompletionTokensDetails {
    /// Reasoning tokens.
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionChunk` payload.
pub struct ChatCompletionChunk {
    /// Id.
    pub id: String,
    /// Object.
    pub object: &'static str,
    /// Created.
    pub created: u64,
    /// Model.
    pub model: String,
    /// List of choices.
    pub choices: Vec<ChatCompletionChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional usage.
    pub usage: Option<ChatCompletionUsage>,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatCompletionChunkChoice` payload.
pub struct ChatCompletionChunkChoice {
    /// Index.
    pub index: u32,
    /// Delta.
    pub delta: ChatCompletionDelta,
    /// Optional logprobs.
    pub logprobs: Option<Value>,
    /// Optional finish reason.
    pub finish_reason: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize, Default)]
/// `ChatCompletionDelta` payload.
pub struct ChatCompletionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional role.
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional content.
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional reasoning content.
    pub reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional tool calls.
    pub tool_calls: Option<Vec<ChatToolCallDelta>>,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatToolCallDelta` payload.
pub struct ChatToolCallDelta {
    /// Index.
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional id.
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    /// Optional kind.
    pub kind: Option<&'static str>,
    /// Function.
    pub function: ChatToolCallFunctionDelta,
}

#[derive(Debug, Clone, Serialize)]
/// `ChatToolCallFunctionDelta` payload.
pub struct ChatToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    /// Optional name.
    pub name: Option<String>,
    /// Arguments.
    pub arguments: String,
}
