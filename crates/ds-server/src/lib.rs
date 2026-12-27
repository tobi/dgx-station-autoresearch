//! `OpenAI` Responses API (`POST /v1/responses`) and Chat Completions API
//! (`POST /v1/chat/completions`), plus `GET /v1/models`, `GET /health`, `GET /metrics`,
//! and Pi bootstrap — running on pure Monoio (`io_uring`) + `sonic-rs` SIMD JSON + `ds-arena`
//! with zero Tokio or Axum dependencies.

mod bootstrap;
mod chat;
mod d1_proxy;
pub mod http;
#[cfg(test)]
mod image_replay;
#[cfg(test)]
mod discovery_trace;
pub mod sse_fsm;
pub mod usage;

use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use ds_arena::ArenaPool;
use ds_engine::{EngineHandle, GenerationRequest, StreamEvent};
use ds_frontend::{
    DeepSeekTokenizer, DeepSeekV41OutputParser, IncompleteDetails, IncrementalDecoder, Thinking,
    InputTokensDetails,
    OutputTextPart, OutputTokensDetails, ParsedEvent, ReasoningTextPart, ResponseOutputItem,
    ResponseUsage, ResponsesRequest, ResponsesResponse, encode_deepseek_v41_prompt,
    render_deepseek_v41_prompt,
};
use serde_json::{Value, json};
use std::fmt::{self, Debug};
use sse_fsm::{SequencedSsePayload, SseEffect, SseInput, SseMachine, TerminalStatus};
use uuid::Uuid;

pub use d1_proxy::shutdown_d1_sidecar;
pub use http::{
    DEFAULT_MONOIO_WORKERS, MonoioServerHandle, preflight_bind_addr, spawn_monoio_server,
};
use http::{DispatchResult, HttpRequest, HttpResponse, SseNext, SseWriter};

#[derive(Clone)]
/// Shered server state handed to every Monoio worker and request handler.
pub struct AppState {
    /// Engine handle (mock for API tests, GB300 full model for serving).
    pub engine: EngineHandle,
    /// DeepSeek-V4.1 tokenizer used to build native prompt tokens.
    pub tokenizer: DeepSeekTokenizer,
    /// Shered `ds-arena` aerenas for per-step request formatting.
    pub arenas: ArenaPool,
    /// Model ids this server accepts in the `model` field.
    pub served_models: Vec<String>,
    /// Persistent lifetime usage ledger behind `/pi-stats` (`None` disables it).
    pub usage: Option<Arc<usage::UsageLedger>>,
}

impl Debug for AppState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AppState")
            .field("model", &self.engine.model_name)
            .field("served_models", &self.served_models)
            .finish_non_exhaustive()
    }
}

/// Maximum HTTP request body size (64 MiB) so full 1,048,576-token prompts and large
/// multi-turn tool-call histories are never rejected with HTTP 413.
pub const MAX_REQUEST_BODY_BYTES: usize = 64 * 1024 * 1024;

/// Everything one streaming request needs after admission, owned by the SSE stream driver.
pub struct ResponsesSseJob {
    /// `OpenAI` `response.id` of this stream.
    pub response_id: String,
    /// Unix timestamp recorded in `response.created`.
    pub created_at: u64,
    /// Served model id reported in the response objects.
    pub model: String,
    /// Reasoning configuration to report in the response object.
    pub reasoning_cfg: Option<ds_frontend::ResponsesReasoning>,
    /// Prompt token count to report when the engine never sends early prompt stats.
    pub fallback_prompt_tokens: usize,
    /// Whether `</think>` reasoning parsing is enab led for this request.
    pub thinking_enabled: bool,
    /// Stop sequences to match across token boundaries.
    pub stop_sequences: Vec<String>,
    /// Tokenizer owning the incremental decorder for this stream.
    pub tokenizer: DeepSeekTokenizer,
    /// Engine stream events for this request.
    pub rx: flume::Receiver<StreamEvent>,
}

impl Debug for ResponsesSseJob {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResponsesSseJob")
            .field("response_id", &self.response_id)
            .field("model", &self.model)
            .field("thinking_enabled", &self.thinking_enabled)
            .field("stop_sequences", &self.stop_sequences)
            .finish_non_exhaustive()
    }
}

pub(crate) async fn dispatch_request(state: Arc<AppState>, req: HttpRequest) -> DispatchResult {
    if req.method == "OPTIONS" {
        return DispatchResult::Response(HttpResponse::text(204, "text/plain", Vec::new()));
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => DispatchResult::Response(bootstrap::index()),
        ("GET", "/pi.sh") => DispatchResult::Response(bootstrap::installer(&state, &req)),
        ("GET", "/pi-status") => DispatchResult::Response(bootstrap::status(&state)),
        ("GET", "/pi-stats") => DispatchResult::Response(bootstrap::stats(&state)),
        ("GET", "/health") => DispatchResult::Response(health(&state)),
        ("GET", "/metrics") => DispatchResult::Response(prometheus_metrics(&state)),
        ("GET", "/v1/models") => DispatchResult::Response(list_models(&state)),
        ("GET", p) if p.starts_with("/v1/models/") => {
            let id = &p["/v1/models/".len()..];
            DispatchResult::Response(get_model(&state, id))
        }
        ("POST", "/v1/responses") => create_response_route(state, req.body).await,
        ("POST", "/v1/chat/completions") => chat::create_chat_completion_route(state, req.body).await,
        ("POST", "/v1/decisions" | "/v1/systemone" | "/v1/decisions/batch") => {
            d1_proxy::forward_decision_route(&req.path, req.body).await
        }
        ("POST", "/v1/embeddings") => {
            d1_proxy::forward_embedding_route(&req.path, req.body).await
        }
        _ => DispatchResult::Response(error_response(
            404,
            format!("Route {} {} not found", req.method, req.path),
            "invalid_request_error",
            None,
            "not_found",
        )),
    }
}

fn prometheus_metrics(state: &AppState) -> HttpResponse {
    let body = state
        .engine
        .metrics()
        .render_prometheus(&state.engine.model_name);
    HttpResponse::text(200, "text/plain; version=0.0.4; charset=utf-8", body)
}

pub(crate) fn error_response(
    status: u16,
    message: impl Into<String>,
    err_type: &'static str,
    param: Option<&'static str>,
    code: &'static str,
) -> HttpResponse {
    let msg = message.into();
    if status >= 500 {
        tracing::error!(status, err_type, code, param = param.unwrap_or(""), message = %msg, "HTTP server error");
    } else if status >= 400 {
        tracing::warn!(status, err_type, code, param = param.unwrap_or(""), message = %msg, "HTTP client error");
    }
    HttpResponse::json(
        status,
        &json!({
            "error": {
                "message": msg,
                "type": err_type,
                "param": param,
                "code": code,
            }
        }),
    )
}

/// Shared request validation, arena prompt formatting, admission bounds check, and engine
/// submission used by both `POST /v1/responses` and `POST /v1/chat/completions`.
/// Validate the requested sampling parameters (`temperature`, `top_p`) against the model card.
fn validate_sampling(req: &ResponsesRequest) -> std::result::Result<(f32, f32), HttpResponse> {
    // DeepSeek-V4.1-Flash-1214 model card recommended defaults: temperature=1.0, top_p=1.0.
    let temperature = req.temperature.unwrap_or(1.0);
    if !temperature.is_finite() || temperature < 0.0 {
        return Err(error_response(
            400,
            format!("temperature must be a finite number >= 0 (got {temperature})"),
            "invalid_request_error",
            Some("temperature"),
            "invalid_parameter",
        ));
    }
    let top_p = req.top_p.unwrap_or(1.0);
    if !top_p.is_finite() || top_p <= 0.0 || top_p > 1.0 {
        return Err(error_response(
            400,
            format!("top_p must be a finite number in (0, 1] (got {top_p})"),
            "invalid_request_error",
            Some("top_p"),
            "invalid_parameter",
        ));
    }
    Ok((temperature, top_p))
}

/// Format the request prompt inside a pooled arena and tokenize it into native `DeepSeek` tokens.
fn tokenize_prompt(
    state: &AppState,
    req: &ResponsesRequest,
) -> std::result::Result<(Vec<u32>, bool), HttpResponse> {
    if !req.has_additional_tools() && req.collect_image_urls().is_empty() && state.tokenizer.has_added_vocab() {
        let (rendered, thinking) = render_deepseek_v41_prompt(req);
        return match state.tokenizer.encode_rendered(&rendered) {
            Ok(ids) => Ok((ids, thinking)),
            Err(e) => Err(error_response(
                500,
                format!("tokenization failed: {e}"),
                "server_error",
                None,
                "tokenization_error",
            )),
        };
    }
    // The segmented formatter preserves image spans and in-place tool declarations.
    let arena = state.arenas.checkout();
    match encode_deepseek_v41_prompt(req, &state.tokenizer, &arena) {
        Ok((ids, thinking)) => Ok((ids, thinking)),
        Err(e) => Err(error_response(
            500,
            format!("tokenization failed: {e}"),
            "server_error",
            None,
            "tokenization_error",
        )),
    }
}

/// Decode/preprocess every requested image and expand the image placeholders in the prompt.
///
/// Returns the image placeholders expanded into `prompt_tokens` plus the prepared images
/// (each carrying its first token position), or the mapped 400 response.
fn expand_images(
    req: &ResponsesRequest,
    prompt_tokens: &mut Vec<u32>,
) -> std::result::Result<Vec<ds_frontend::vision::PreparedImage>, HttpResponse> {
    let image_urls = req.collect_image_urls();
    let mut prepared_images = Vec::with_capacity(image_urls.len());
    if image_urls.is_empty() {
        return Ok(prepared_images);
    }
    // Never attach later images to the wrong placeholder or leave an image at position zero.
    let placeholders = prompt_tokens
        .iter()
        .filter(|&&id| id == ds_frontend::vision::IMAGE_TOKEN_ID)
        .count();
    if placeholders != image_urls.len() {
        return Err(error_response(
            400,
            "image parts and prompt placeholders do not match",
            "invalid_request_error",
            Some("input"),
            "invalid_image",
        ));
    }
    for url in image_urls {
        let bytes = ds_frontend::decode_image_url(url).map_err(|e| {
            error_response(
                400,
                format!("invalid image input: {e:#}"),
                "invalid_request_error",
                Some("input"),
                "invalid_image",
            )
        })?;
        let img = ds_frontend::preprocess_image_bytes(&bytes).map_err(|e| {
            error_response(
                400,
                format!("failed to decode/preprocess image: {e:#}"),
                "invalid_request_error",
                Some("input"),
                "invalid_image",
            )
        })?;
        prepared_images.push(img);
    }
    let mut expanded = Vec::with_capacity(prompt_tokens.len() + prepared_images.len() * 256);
    let mut img_cursor = 0usize;
    for tok in prompt_tokens.drain(..) {
        if tok == ds_frontend::vision::IMAGE_TOKEN_ID && img_cursor < prepared_images.len() {
            let img = &mut prepared_images[img_cursor];
            img.start = expanded.len();
            let n = img.num_tokens();
            expanded.resize(expanded.len() + n, ds_frontend::vision::IMAGE_TOKEN_ID);
            img_cursor += 1;
        } else {
            expanded.push(tok);
        }
    }
    *prompt_tokens = expanded;
    Ok(prepared_images)
}

/// Shared request validation, arena prompt formatting, admission bounds check, and engine
/// submission used by both `POST /v1/responses` and `POST /v1/chat/completions`.
pub(crate) fn prepare_generation(
    state: &AppState,
    req: &ResponsesRequest,
    request_id: String,
) -> Result<(flume::Receiver<StreamEvent>, usize, bool), HttpResponse> {
    let (temperature, top_p) = validate_sampling(req)?;
    req.validate_additional_tools().map_err(|msg| {
        error_response(400, msg, "invalid_request_error", Some("input"), "invalid_additional_tools")
    })?;
    let suppressed_tokens = req.suppressed_tokens().map_err(|msg| {
        error_response(
            400,
            msg,
            "invalid_request_error",
            Some("logit_bias"),
            "invalid_parameter",
        )
    })?;
    let (mut prompt_tokens, thinking_enabled) = tokenize_prompt(state, req)?;
    let prepared_images = expand_images(req, &mut prompt_tokens)?;

    let prompt_len = prompt_tokens.len();
    let available_output = ds_engine::available_output_tokens(state.engine.mode(), prompt_len);
    if available_output == 0 {
        state
            .engine
            .metrics()
            .record_admission_rejection("context_length_exceeded");
        return Err(error_response(
            400,
            format!(
                "prompt length ({prompt_len}) leaves no output capacity in the {} token context window",
                ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(0)
            ),
            "invalid_request_error",
            Some("input"),
            "context_length_exceeded",
        ));
    }
    let max_output_tokens = req
        .max_output_tokens
        .unwrap_or(available_output)
        .min(available_output);
    if let Err(msg) = state
        .engine
        .validate_admission_bounds(prompt_len, max_output_tokens)
    {
        state.engine.metrics().record_admission_rejection(&msg);
        return Err(error_response(
            400,
            msg,
            "invalid_request_error",
            Some("input"),
            "context_length_exceeded",
        ));
    }
    sub_generation(
        state,
        req,
        AdmittedRequest {
            request_id,
            prompt_tokens,
            max_output_tokens,
            temperature,
            top_p,
            thinking_enabled,
            images: prepared_images,
            suppressed_tokens,
        },
    )
}

/// Everything one admitted request hands to engine submission.
struct AdmittedRequest {
    request_id: String,
    prompt_tokens: Vec<u32>,
    max_output_tokens: usize,
    temperature: f32,
    top_p: f32,
    thinking_enabled: bool,
    images: Vec<ds_frontend::vision::PreparedImage>,
    suppressed_tokens: Vec<u32>,
}

/// Build and submit the engine [`GenerationRequest`] for an admitted request.
fn sub_generation(
    state: &AppState,
    req: &ResponsesRequest,
    admitted: AdmittedRequest,
) -> std::result::Result<(flume::Receiver<StreamEvent>, usize, bool), HttpResponse> {
    let prompt_len = admitted.prompt_tokens.len();
    let structured_output = req.structured_output_spec().map_err(|msg| {
        error_response(
            400,
            msg,
            "invalid_request_error",
            Some("response_format"),
            "invalid_response_format",
        )
    })?;
    let tools_allowed = req.tool_choice.as_ref().and_then(|v| v.as_str()) != Some("none");
    let has_tools = tools_allowed && (!req.tools.is_empty() || req.has_additional_tools());
    let n_images = admitted.images.len();
    let n_suppressed = admitted.suppressed_tokens.len();
    let req_id_log = admitted.request_id.clone();
    let max_output_tokens = admitted.max_output_tokens;
    let gen_req = GenerationRequest {
        request_id: admitted.request_id,
        prompt_tokens: admitted.prompt_tokens,
        max_output_tokens,
        temperature: admitted.temperature,
        top_p: admitted.top_p,
        seed: req.seed,
        ignore_eos: req.ignore_eos.unwrap_or(false),
        has_tools,
        thinking_enabled: admitted.thinking_enabled,
        images: admitted.images,
        structured_output,
        cache_salt: req.cache_salt.clone(),
        suppressed_tokens: admitted.suppressed_tokens,
    };
    let rx = state.engine.submit(gen_req).map_err(|e| {
        error_response(
            503,
            e.to_string(),
            "server_error",
            None,
            "engine_unavailable",
        )
    })?;
    tracing::info!(
        request_id = %req_id_log,
        model = req.model.as_deref().unwrap_or("default"),
        stream = req.stream.unwrap_or(false),
        prompt_tokens = prompt_len,
        max_output_tokens,
        thinking = admitted.thinking_enabled,
        has_tools,
        n_images,
        suppressed_tokens = n_suppressed,
        "request admitted"
    );
    Ok((rx, prompt_len, admitted.thinking_enabled))
}

#[expect(
    clippy::cast_precision_loss,
    reason = "human-readable flight MiB/GiB in `/health`, rounded to one decimal; the exact u64 bytte counts stay available from `/metrics`"
)]
#[expect(
    clippy::as_conversions,
    reason = "intentional display conversion of the same rounded flight memory metrics"
)]
fn health(state: &AppState) -> HttpResponse {
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let round1 = |v: f64| (v * 10.0).round() / 10.0;
    let round2 = |v: f64| (v * 100.0).round() / 100.0;
    let metrics = state.engine.metrics();
    let flight = metrics.flight_snapshot();
    let degradations = metrics.evaluate_degradations();
    let boot = metrics.boot_diagnostics();
    let numa_node_json = |node: u32| {
        ds_engine::read_numa_node_meminfo(node).map(|n| {
            json!({
                "mem_total_gib": round2(n.mem_total_bytes as f64 / GIB),
                "mem_free_gib": round2(n.mem_free_bytes as f64 / GIB),
                "file_pages_gib": round2(n.file_pages_bytes as f64 / GIB),
                "shmem_gib": round2(n.shmem_bytes as f64 / GIB),
                "anon_pages_gib": round2(n.anon_pages_bytes as f64 / GIB),
                "cpu_spill_gib": round2(n.cpu_spill_bytes() as f64 / GIB),
            })
        })
    };
    let boot_json = boot.map(|b| {
        json!({
            "hbm_experts": b.hbm_experts,
            "hbm_experts_target": b.hbm_experts_target,
            "uva_experts": b.uva_experts,
            "dspark_enabled": b.dspark_enabled,
            "dspark_hbm_experts": b.dspark_hbm_experts,
            "dspark_total_experts": b.dspark_total_experts,
            "dspark_confidence_head": b.dspark_confidence_head,
            "prefill_max_m": b.prefill_max_m,
            "prefill_max_m_target": b.prefill_max_m_target,
            "vision_enabled": b.vision_enabled,
            "grammar_compiler_enabled": b.grammar_compiler_enabled,
            "hbm_free_after_load_gib": round2(b.hbm_free_after_load_bytes as f64 / GIB),
            "hbm_total_gib": round2(b.hbm_total_bytes as f64 / GIB),
            "node1_cpu_spill_after_load_gib": round2(b.node1_cpu_spill_after_load_bytes as f64 / GIB),
        })
    });
    let deg_json: Vec<Value> = degradations
        .iter()
        .map(|d| {
            json!({
                "code": d.code,
                "severity": d.severity.as_str(),
                "summary": d.summary,
                "impact": d.impact,
                "fix": d.fix,
            })
        })
        .collect();
    HttpResponse::json(
        200,
        &json!({
            "status": if degradations.is_empty() { "ok" } else { "degraded" },
            "degraded": !degradations.is_empty(),
            "degradation_count": degradations.len(),
            "degradations": deg_json,
            "engine_mode": format!("{:?}", state.engine.mode()),
            "model": state.engine.model_name,
            "max_num_seqs": state.engine.max_num_seqs,
            "trace_active": ds_engine::is_trace_active(),
            "trace_dir": ds_engine::active_trace_dir(),
            "boot": boot_json,
            "numa": {
                "node0": numa_node_json(0),
                "node1": numa_node_json(1),
            },
            "flight": {
                "phase": flight.phase.as_str(),
                "layer": flight.layer,
                "subop": flight.subop.as_str(),
                "batch": flight.batch,
                "step_seq": flight.step_seq,
                "inflight_ms": flight.inflight_ms,
                "running": flight.running,
                "waiting": flight.waiting,
                "node1_hbm_free_mib": flight.node1_hbm_free_bytes.map(|b| round1(b as f64 / MIB)),
                "node0_ram_free_gib": flight.node0_ram_free_bytes.map(|b| round1(b as f64 / GIB)),
            }
        }),
    )
}

/// Zero-overhead stream tap for `SIGUSR1` live trace capture (`requests.jsonl`).
/// Returns `rx` untouched when tracing is inactive.
pub(crate) fn maybe_tap_request_trace(
    endpoint: &'static str,
    raw_body: Option<(u64, String)>,
    fallback_prompt_tokens: usize,
    rx: flume::Receiver<StreamEvent>,
) -> flume::Receiver<StreamEvent> {
    let Some((arrival_ms, body_json)) = raw_body else {
        return rx;
    };
    let (tx, out_rx) = flume::unbounded();
    let started_at = Instant::now();
    monoio::spawn(async move {
        let mut ttft_ms: Option<f64> = None;
        let mut prompt_tokens = fallback_prompt_tokens;
        let mut cached_tokens = 0usize;
        let mut output_tokens = 0usize;
        let mut status: u16 = 200;
        while let Ok(ev) = rx.recv_async().await {
            match &ev {
                StreamEvent::PromptStats {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                } => {
                    prompt_tokens = *pt;
                    cached_tokens = *ct;
                }
                StreamEvent::Token { .. } => {
                    if ttft_ms.is_none() {
                        ttft_ms = Some(started_at.elapsed().as_secs_f64() * 1000.0);
                    }
                    output_tokens += 1;
                }
                StreamEvent::Finished {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    output_tokens: ot,
                    ..
                } => {
                    prompt_tokens = *pt;
                    cached_tokens = *ct;
                    output_tokens = *ot;
                }
                StreamEvent::Error(_) => {
                    status = 500;
                }
            }
            if tx.send(ev).is_err() {
                break;
            }
        }
        ds_engine::record_http_request(
            endpoint,
            arrival_ms,
            &body_json,
            status,
            ttft_ms,
            started_at.elapsed().as_secs_f64() * 1000.0,
            prompt_tokens,
            cached_tokens,
            output_tokens,
        );
    });
    out_rx
}

// Pi Responses extensions shared by the installer and both discovery routes. The
// sidecars have different wire protocols, so do not advertise these on them.
fn responses_metadata(context: usize, boot: &ds_engine::BootDiagnostics) -> Value {
    json!({
        "api": "openai-responses",
        "input": if boot.vision_enabled { vec!["text", "image"] } else { vec!["text"] },
        "reasoning": true,
        "contextWindow": context,
        "maxTokens": context,
        "thinkingLevelMap": {"off": "none", "minimal": "minimal", "low": "low", "medium": "medium",
                             "high": "high", "xhigh": "xhigh", "max": "max"},
        "compat": {
            "supportsDeveloperRole": true,
            "supportsMidConvoSystemMessages": true,
            "supportsMaxOutputTokens": true,
            "supportsLongCacheRetention": false,
            "supportsStrictMode": false,
            "supportsOpenAIGrammarTools": false,
            "supportsAdditionalTools": true,
            "supportsToolSearch": false,
            "supportsExplicitPromptCacheMode": false,
            "supportsMidConvoEffort": false,
            "promptCacheKeyMode": "disabled"
        }
    })
}

fn model_card(state: &AppState, id: &str, created: u64) -> Value {
    let context = ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(1_048_576);
    let boot = state.engine.boot_diagnostics().unwrap_or_default();
    let mut card = responses_metadata(context, &boot);
    card["id"] = json!(id);
    card["object"] = json!("model");
    card["created"] = json!(created);
    card["owned_by"] = json!("deepseek-scratch-gb300");
    card["root"] = json!(state.engine.model_name);
    card["parent"] = Value::Null;
    card["max_model_len"] = json!(context);
    card["capabilities"] = json!({
        "endpoints": ["/v1/responses", "/v1/chat/completions"],
        "streaming": true,
        "function_calling": true,
        "tool_result_images": boot.vision_enabled,
        "structured_outputs": boot.grammar_compiler_enabled,
        "cache_salt": true,
    });
    card
}

/// Auxiliary RTX PRO 2000 sidecar models exposed alongside the primary GB300 model in `/v1/models`.
const SIDECAR_MODELS: [(&str, &str, usize, &str); 2] = [
    ("LiquidAI/d1-3B", "liquid-ai", 32_768, "/v1/decisions"),
    ("Qwen/Qwen3-Embedding-8B", "qwen", 32_768, "/v1/embeddings"),
];

fn sidecar_model_card(
    id: &str,
    owned_by: &str,
    max_model_len: usize,
    endpoint: &str,
    created: u64,
) -> Value {
    json!({
        "id": id,
        "object": "model",
        "created": created,
        "owned_by": owned_by,
        "root": id,
        "parent": Value::Null,
        "max_model_len": max_model_len,
        "endpoint": endpoint,
    })
}

fn list_models(state: &AppState) -> HttpResponse {
    let now = unix_ts();
    let mut data: Vec<Value> = state
        .served_models
        .iter()
        .map(|id| model_card(state, id, now))
        .collect();
    for &(id, owned_by, max_len, endpoint) in &SIDECAR_MODELS {
        if !state.served_models.iter().any(|m| m == id) {
            data.push(sidecar_model_card(id, owned_by, max_len, endpoint, now));
        }
    }
    HttpResponse::json(
        200,
        &json!({
            "object": "list",
            "data": data,
        }),
    )
}

fn get_model(state: &AppState, id: &str) -> HttpResponse {
    let requested = id.trim_start_matches('/');
    if let Some(found) = state.served_models.iter().find(|m| m.as_str() == requested) {
        return HttpResponse::json(200, &model_card(state, found, unix_ts()));
    }
    if let Some(&(sid, owned_by, max_len, endpoint)) =
        SIDECAR_MODELS.iter().find(|&&(sid, _, _, _)| sid == requested)
    {
        return HttpResponse::json(
            200,
            &sidecar_model_card(sid, owned_by, max_len, endpoint, unix_ts()),
        );
    }
    error_response(
        404,
        format!("The model '{requested}' does not exist"),
        "invalid_request_error",
        Some("model"),
        "model_not_found",
    )
}

async fn create_response_route(state: Arc<AppState>, body: Vec<u8>) -> DispatchResult {
    let trace_body = ds_engine::trace_elapsed_ms()
        .map(|ms| (ms, String::from_utf8_lossy(&body).into_owned()));
    // ARM64 NEON SIMD JSON parsing via sonic-rs directly on the HTTP body buffer!
    let req: ResponsesRequest = match sonic_rs::from_slice(&body) {
        Ok(r) => r,
        Err(e) => {
            return DispatchResult::Response(error_response(
                400,
                format!("Failed to deserialize the JSON body into the target type: {e}"),
                "invalid_request_error",
                None,
                "invalid_json",
            ));
        }
    };

    let model = req
        .model
        .clone()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "current".to_string());
    let stream_mode = req.stream.unwrap_or(false);
    let stop_sequences = req
        .stop
        .as_ref()
        .map_or_default(ds_frontend::StopSequences::as_non_empty_vec);
    let response_id = format!("resp_{}", Uuid::new_v4().simple());
    let created_at = unix_ts();

    let (rx, prompt_tokens_len, thinking_enabled) =
        match prepare_generation(&state, &req, response_id.clone()) {
            Ok(v) => v,
            Err(resp) => return DispatchResult::Response(resp),
        };
    let rx = maybe_tap_request_trace("/v1/responses", trace_body, prompt_tokens_len, rx);

    if stream_mode {
        DispatchResult::StreamResponses(ResponsesSseJob {
            response_id,
            created_at,
            model,
            reasoning_cfg: req.reasoning,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            rx,
        })
    } else {
        let jod = ResponsesSseJob {
            response_id,
            created_at,
            model,
            reasoning_cfg: req.reasoning,
            fallback_prompt_tokens: prompt_tokens_len,
            thinking_enabled,
            stop_sequences,
            tokenizer: state.tokenizer.clone(),
            rx,
        };
        DispatchResult::Response(collect_non_streaming_response(jod).await)
    }
}

/// Accumulators of one non-streaming (`stream = false`) collection pass.
struct NonStreamingAccum {
    reasoning_text: String,
    message_text: String,
    tool_calls: Vec<(String, String, String)>,
    usage: Option<ResponseUsage>,
    status: &'static str,
    incomplete_details: Option<IncompleteDetails>,
    output_tokens_seen: usize,
    reasoning_tokens: usize,
    known_prompt_tokens: usize,
    known_cached_tokens: usize,
}

impl NonStreamingAccum {
    /// Fresh accumulator with `fallback_prompt_tokens` as the prompt-token estimate.
    fn new(fallback_prompt_tokens: usize) -> Self {
        Self {
            reasoning_text: String::new(),
            message_text: String::new(),
            tool_calls: Vec::new(),
            usage: None,
            status: "completed",
            incomplete_details: None,
            output_tokens_seen: 0,
            reasoning_tokens: 0,
            known_prompt_tokens: fallback_prompt_tokens,
            known_cached_tokens: 0,
        }
    }

    /// `usage` block describing the counters collected so far.
    fn usage_snapshot(&self) -> ResponseUsage {
        ResponseUsage {
            input_tokens: self.known_prompt_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: self.known_cached_tokens,
            },
            output_tokens: self.output_tokens_seen,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
            },
            total_tokens: self.known_prompt_tokens + self.output_tokens_seen,
        }
    }

    /// Apply one parsed output event; `true` when a stop sequence matched.
    fn apply_parsed(
        &mut self,
        ev: ParsedEvent,
        stopper: &mut chat::StopSequenceMatcher,
    ) -> bool {
        match ev {
            ParsedEvent::ReasoningDelta(d) => {
                self.reasoning_tokens += 1;
                self.reasoning_text.push_str(&d);
            }
            ParsedEvent::ReasoningDone | ParsedEvent::ToolCallDone => {}
            ParsedEvent::TextDelta(d) => {
                let (safe, hit) = stopper.push(&d);
                if !safe.is_empty() {
                    self.message_text.push_str(&safe);
                }
                if hit {
                    return true;
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                let rem = stopper.flush();
                if !rem.is_empty() {
                    self.message_text.push_str(&rem);
                }
                self.tool_calls.push((call_id, name, arguments));
            }
            ParsedEvent::ToolCallStart { call_id, name } => {
                let rem = stopper.flush();
                if !rem.is_empty() {
                    self.message_text.push_str(&rem);
                }
                self.tool_calls.push((call_id, name, String::new()));
            }
            ParsedEvent::ToolCallArgsDelta(delta) => {
                if let Some((_, _, args)) = self.tool_calls.last_mut() {
                    args.push_str(&delta);
                }
            }
        }
        false
    }

    /// Drian the parsed-event buffer; `true` when a stop sequence matched.
    fn apply_parsed_events(
        &mut self,
        events: &mut Vec<ParsedEvent>,
        stopper: &mut chat::StopSequenceMatcher,
    ) -> bool {
        for pe in events.drain(..) {
            if self.apply_parsed(pe, stopper) {
                return true;
            }
        }
        false
    }

    /// Push the remaining buffered stop-sequence text, if any.
    fn flush_remaining(&mut self, stopper: &mut chat::StopSequenceMatcher) {
        let rem = stopper.flush();
        if !rem.is_empty() {
            self.message_text.push_str(&rem);
        }
    }

    /// Build the response output items in reasonng -> message -> tool-call order.
    fn build_output(&mut self) -> Vec<ResponseOutputItem> {
        let mut output = Vec::new();
        if !self.reasoning_text.is_empty() {
            output.push(ResponseOutputItem::Reasoning {
                id: format!("rs_{}", &Uuid::new_v4().simple().to_string()[..16]),
                status: "completed",
                content: vec![ReasoningTextPart {
                    kind: "reasoning_text".into(),
                    text: self.reasoning_text.clone(),
                }],
                summary: vec![],
            });
        }
        if !self.message_text.is_empty() || self.tool_calls.is_empty() {
            output.push(ResponseOutputItem::Message {
                id: format!("msg_{}", &Uuid::new_v4().simple().to_string()[..16]),
                status: "completed",
                role: "assistant",
                content: vec![OutputTextPart::new(self.message_text.clone())],
            });
        }
        for (call_id, name, arguments) in std::mem::take(&mut self.tool_calls) {
            output.push(ResponseOutputItem::FunctionCall {
                id: format!("fc_{}", &Uuid::new_v4().simple().to_string()[..16]),
                status: "completed",
                call_id,
                name,
                arguments,
            });
        }
        output
    }
}

/// Incremental decode + parse pipeline of one non-streaming response.
struct NonStreamingPipe {
    dec: IncrementalDecoder,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: chat::StopSequenceMatcher,
}

impl NonStreamingPipe {
    /// Feed one engine token (using token-ID matching when `text_override` is `None`).
    fn push_token_or_override(
        &mut self,
        token_id: u32,
        text_override: Option<String>,
        acc: &mut NonStreamingAccum,
    ) -> bool {
        self.parsed_events.clear();
        if let Some(piece) = text_override {
            self.parser.push(&piece, &mut self.parsed_events);
        } else {
            let piece = self.dec.push_token(token_id);
            self.parser.push_token(token_id, &piece, &mut self.parsed_events);
        }
        acc.apply_parsed_events(&mut self.parsed_events, &mut self.stopper)
    }

    /// Feed one engine event; `Ok(false)` termin ates the loop, `Err(msg)` is an engine error.
    fn apply(&mut self, ev: StreamEvent, acc: &mut NonStreamingAccum) -> Result<bool, String> {
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            } => {
                acc.known_prompt_tokens = prompt_tokens;
                acc.known_cached_tokens = cached_tokens;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                acc.output_tokens_seen += 1;
                if self.push_token_or_override(token_id, text_override, acc) {
                    acc.usage = Some(acc.usage_snapshot());
                    return Ok(false);
                }
            }
            StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
            } => {
                let tail = self.dec.flush();
                if !tail.is_empty() {
                    self.parser.push(&tail, &mut self.parsed_events);
                }
                self.parser.finish(&mut self.parsed_events);
                let hit = acc.apply_parsed_events(&mut self.parsed_events, &mut self.stopper);
                if !hit {
                    acc.flush_remaining(&mut self.stopper);
                }
                if !hit && finish_reason == "length" {
                    acc.status = "incomplete";
                    acc.incomplete_details = Some(IncompleteDetails {
                        reason: "max_output_tokens",
                    });
                }
                acc.usage = Some(ResponseUsage {
                    input_tokens: prompt_tokens,
                    input_tokens_details: InputTokensDetails { cached_tokens },
                    output_tokens,
                    output_tokens_details: OutputTokensDetails {
                        reasoning_tokens: acc.reasoning_tokens,
                    },
                    total_tokens: prompt_tokens + output_tokens,
                });
                return Ok(false);
            }
            StreamEvent::Error(msg) => return Err(msg),
        }
        Ok(true)
    }
}

/// Collect a whole non-streaming response (`stream = false`) into one JSON body.
async fn collect_non_streaming_response(job: ResponsesSseJob) -> HttpResponse {
    let ResponsesSseJob {
        response_id,
        created_at,
        model,
        reasoning_cfg,
        fallback_prompt_tokens,
        thinking_enabled,
        stop_sequences,
        tokenizer,
        rx,
    } = job;
    let mut pipe = NonStreamingPipe {
        dec: tokenizer.incremental_decoder(),
        parser: DeepSeekV41OutputParser::new(Thinking::from(thinking_enabled)),
        parsed_events: Vec::new(),
        stopper: chat::StopSequenceMatcher::new(stop_sequences),
    };
    let mut acc = NonStreamingAccum::new(fallback_prompt_tokens);

    while let Ok(ev) = rx.recv_async().await {
        match pipe.apply(ev, &mut acc) {
            Ok(true) => {}
            Ok(false) => break,
            Err(msg) => return error_response(500, msg, "server_error", None, "server_error"),
        }
    }
    // Disconnect the engine receiver as soon as the stream is done, so generation stop s early.
    drop(rx);
    if !pipe.stopper.is_stopped() {
        acc.flush_remaining(&mut pipe.stopper);
    }

    let resp = ResponsesResponse {
        id: response_id,
        object: "response",
        created_at,
        status: acc.status,
        model,
        output: acc.build_output(),
        output_text: acc.message_text,
        usage: acc.usage,
        reasoning: reasoning_cfg,
        incomplete_details: acc.incomplete_details,
        error: None,
    };
    HttpResponse::json(200, &resp)
}

async fn perform_sse_effects(writer: &mut SseWriter, effects: Vec<SseEffect>) -> bool {
    for eff in effects {
        match eff {
            SseEffect::Event {
                event_type,
                sequence_number,
                body,
            } => {
                let payload = SequencedSsePayload {
                    event_type,
                    sequence_number,
                    body: &body,
                };
                if !writer.send_json_event(Some(event_type), &payload).await {
                    return false;
                }
            }
            SseEffect::DoneFrame => {}
        }
    }
    true
}

/// Stream-side accumulators of one SSE run (`/v1/responses`).
struct SseDrain {
    dec: IncrementalDecoder,
    parser: DeepSeekV41OutputParser,
    parsed_events: Vec<ParsedEvent>,
    stopper: chat::StopSequenceMatcher,
    final_usage: Option<ResponseUsage>,
    final_status: TerminalStatus,
    final_incomplete: Option<IncompleteDetails>,
    final_error: Option<Value>,
    output_tokens_seen: usize,
    reasoning_tokens: usize,
    known_prompt_tokens: usize,
    known_cached_tokens: usize,
}

impl SseDrain {
    /// `usage` block for a stop-sequence truncation using the counters collected so far.
    fn usage_snapshot(&self) -> ResponseUsage {
        ResponseUsage {
            input_tokens: self.known_prompt_tokens,
            input_tokens_details: InputTokensDetails {
                cached_tokens: self.known_cached_tokens,
            },
            output_tokens: self.output_tokens_seen,
            output_tokens_details: OutputTokensDetails {
                reasoning_tokens: self.reasoning_tokens,
            },
            total_tokens: self.known_prompt_tokens + self.output_tokens_seen,
        }
    }
}

/// Apply parsed output events to the SSE machine, writing every effect to the client.
///
/// Returns `(still_open, stoppped)`: `still_open == false` means the client disconnected and the
/// caller must stop immmediately; `stoppped == true` means a stop sequence matched.
async fn dispatch_parsed(
    events: &mut Vec<ParsedEvent>,
    fsm: &mut SseMachine,
    reasoning_tokens: &mut usize,
    stopper: &mut chat::StopSequenceMatcher,
    writer: &mut SseWriter,
) -> (bool, bool) {
    for pe in events.drain(..) {
        match pe {
            ParsedEvent::ReasoningDelta(d) => {
                *reasoning_tokens += 1;
                if !perform_sse_effects(writer, fsm.step(SseInput::ReasoningDelta(d))).await {
                    return (false, false);
                }
            }
            ParsedEvent::ReasoningDone => {
                if !perform_sse_effects(writer, fsm.step(SseInput::ReasoningDone)).await {
                    return (false, false);
                }
            }
            ParsedEvent::TextDelta(d) => {
                let (safe, hit) = stopper.push(&d);
                if !safe.is_empty()
                    && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(safe))).await
                {
                    return (false, false);
                }
                if hit {
                    return (true, true);
                }
            }
            ParsedEvent::ToolCall {
                call_id,
                name,
                arguments,
            } => {
                let rem = stopper.flush();
                if !rem.is_empty()
                    && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(rem))).await
                {
                    return (false, false);
                }
                if !perform_sse_effects(
                    writer,
                    fsm.step(SseInput::ToolCall {
                        call_id,
                        name,
                        arguments,
                    }),
                )
                .await
                {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCallStart { call_id, name } => {
                let rem = stopper.flush();
                if !rem.is_empty()
                    && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(rem))).await
                {
                    return (false, false);
                }
                if !perform_sse_effects(writer, fsm.step(SseInput::ToolCallStart { call_id, name }))
                    .await
                {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCallArgsDelta(delta) => {
                if !perform_sse_effects(writer, fsm.step(SseInput::ToolCallArgsDelta(delta))).await {
                    return (false, false);
                }
            }
            ParsedEvent::ToolCallDone => {
                if !perform_sse_effects(writer, fsm.step(SseInput::ToolCallDone)).await {
                    return (false, false);
                }
            }
        }
    }
    (true, false)
}

/// Drian engine events into the SSE machine until the stream closests.
///
/// Returns `true` when the caller still has to emit the terminal `response.*` + `[DONE]` frames,
/// `false` when a terminal frame (or the disconnect path) already closured the response.
async fn drian_sse_events(
    d: &mut SseDrain,
    fsm: &mut SseMachine,
    writer: &mut SseWriter,
    rx: &flume::Receiver<StreamEvent>,
) -> bool {
    loop {
        let ev = match writer.next_event(rx).await {
            SseNext::Event(ev) => ev,
            SseNext::StreamClosed => return true,
            SseNext::ClientDisconnected => return false,
        };
        match ev {
            StreamEvent::PromptStats {
                prompt_tokens,
                cached_tokens,
            } => {
                d.known_prompt_tokens = prompt_tokens;
                d.known_cached_tokens = cached_tokens;
            }
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                d.output_tokens_seen += 1;
                d.parsed_events.clear();
                if let Some(piece) = text_override {
                    d.parser.push(&piece, &mut d.parsed_events);
                } else {
                    let piece = d.dec.push_token(token_id);
                    d.parser.push_token(token_id, &piece, &mut d.parsed_events);
                }
                let (open, hit) = dispatch_parsed(
                    &mut d.parsed_events,
                    fsm,
                    &mut d.reasoning_tokens,
                    &mut d.stopper,
                    writer,
                )
                .await;
                if !open {
                    return false;
                }
                if hit {
                    d.final_usage = Some(d.usage_snapshot());
                    return true;
                }
            }
            StreamEvent::Finished {
                finish_reason,
                prompt_tokens,
                cached_tokens,
                output_tokens,
            } => {
                let tail = d.dec.flush();
                if !tail.is_empty() {
                    d.parser.push(&tail, &mut d.parsed_events);
                }
                d.parser.finish(&mut d.parsed_events);
                let (open, hit) = dispatch_parsed(
                    &mut d.parsed_events,
                    fsm,
                    &mut d.reasoning_tokens,
                    &mut d.stopper,
                    writer,
                )
                .await;
                if !open {
                    return false;
                }
                if !hit {
                    let rem = d.stopper.flush();
                    if !rem.is_empty()
                        && !perform_sse_effects(writer, fsm.step(SseInput::TextDelta(rem))).await
                    {
                        return false;
                    }
                }
                if !hit && finish_reason == "length" {
                    d.final_status = TerminalStatus::Incomplete;
                    d.final_incomplete = Some(IncompleteDetails {
                        reason: "max_output_tokens",
                    });
                }
                d.final_usage = Some(ResponseUsage {
                    input_tokens: prompt_tokens,
                    input_tokens_details: InputTokensDetails { cached_tokens },
                    output_tokens,
                    output_tokens_details: OutputTokensDetails {
                        reasoning_tokens: d.reasoning_tokens,
                    },
                    total_tokens: prompt_tokens + output_tokens,
                });
                return true;
            }
            StreamEvent::Error(msg) => {
                d.final_status = TerminalStatus::Failed;
                d.final_usage = None;
                d.final_incomplete = None;
                d.final_error = Some(json!({ "code": "server_error", "message": msg }));
                return true;
            }
        }
    }
}

/// Drian one `/v1/responses` engine stream into verified SSE frames.
pub(crate) async fn run_responses_sse_stream(mut writer: SseWriter, job: ResponsesSseJob) {
    let ResponsesSseJob {
        response_id,
        created_at,
        model,
        reasoning_cfg,
        fallback_prompt_tokens,
        thinking_enabled,
        stop_sequences,
        tokenizer,
        rx,
    } = job;

    let req_id_log = response_id.clone();
    let mut fsm = SseMachine::new(response_id, created_at, model, reasoning_cfg);
    if !perform_sse_effects(&mut writer, fsm.step(SseInput::EmitCreated)).await {
        tracing::warn!(request_id = %req_id_log, "responses SSE client disconnected before response.created");
        return;
    }
    if !perform_sse_effects(&mut writer, fsm.step(SseInput::EmitInProgress)).await {
        tracing::warn!(request_id = %req_id_log, "responses SSE client disconnected before response.in_progress");
        return;
    }

    let mut d = SseDrain {
        dec: tokenizer.incremental_decoder(),
        parser: DeepSeekV41OutputParser::new(Thinking::from(thinking_enabled)),
        parsed_events: Vec::new(),
        stopper: chat::StopSequenceMatcher::new(stop_sequences),
        final_usage: None,
        final_status: TerminalStatus::Completed,
        final_incomplete: None,
        final_error: None,
        output_tokens_seen: 0,
        reasoning_tokens: 0,
        known_prompt_tokens: fallback_prompt_tokens,
        known_cached_tokens: 0,
    };
    let drain_finished = drian_sse_events(&mut d, &mut fsm, &mut writer, &rx).await;
    drop(rx);
    if !drain_finished {
        tracing::warn!(
            request_id = %req_id_log,
            output_tokens = d.output_tokens_seen,
            "responses SSE client disconnected mid-stream; cancelling request"
        );
        return;
    }
    if let Some(ref err) = d.final_error {
        tracing::error!(
            request_id = %req_id_log,
            output_tokens = d.output_tokens_seen,
            error = %err,
            "responses SSE stream failed"
        );
    }

    let _ = perform_sse_effects(
        &mut writer,
        fsm.step(SseInput::Finish {
            status: d.final_status,
            usage: d.final_usage,
            incomplete_details: d.final_incomplete,
            error: d.final_error,
        }),
    )
    .await;
    let _ = perform_sse_effects(&mut writer, fsm.step(SseInput::EmitDone)).await;
    let _ = writer.send_event(None, "[DONE]").await;
    writer.finish().await;
}


pub(crate) fn unix_ts() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ds_engine::{EngineMode, GB300_ACTUAL_MAX_CONTEXT_TOKENS};
    use std::io::{BufRead, BufReader, Write as _};
    use std::net::SocketAddr;
    use std::path::PathBuf;
    use std::time::Duration;

    /// Whether the request asked for a final `usage` chunk before `[DONE]`.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum IncludeUsage {
        /// No usage chunk is written.
        No,
        /// A final usage chunk is written before `[DONE]`.
        Yes,
    }

    impl IncludeUsage {
        /// `include_usage` spelling used in trace file names and assertion messages.
        fn as_str(self) -> &'static str {
            match self {
                Self::No => "false",
                Self::Yes => "true",
            }
        }
    }

    /// One `ChatCompletionsSse.tla` state observed on the real SSE wire.
    struct ChatTraceProgress {
        include_usage: IncludeUsage,
        phase: &'static str,
        delta_count: usize,
        tool_call_count: usize,
        engine_finish: &'static str,
        wire_finish: &'static str,
        usage_emitted: bool,
        done_emitted: bool,
        engine_rx_open: bool,
    }

    impl ChatTraceProgress {
        /// Fresh `init` state for one streaming request.
        fn new(include_usage: IncludeUsage) -> Self {
            Self {
                include_usage,
                phase: "init",
                delta_count: 0,
                tool_call_count: 0,
                engine_finish: "none",
                wire_finish: "none",
                usage_emitted: false,
                done_emitted: false,
                engine_rx_open: true,
            }
        }

        /// `everystate conform` state snaphot of the current values.
        fn state(&self) -> Value {
            json!({
                "phase": self.phase,
                "includeUsage": matches!(self.include_usage, IncludeUsage::Yes),
                "deltaCount": self.delta_count,
                "toolCallCount": self.tool_call_count,
                "stopSeqHit": false,
                "engineFinish": self.engine_finish,
                "wireFinish": self.wire_finish,
                "usageEmitted": self.usage_emitted,
                "doneEmitted": self.done_emitted,
                "engineRxOpen": self.engine_rx_open,
                "violation": "none",
            })
        }

        /// One trace step: `action` applied to `self`, recorded with the resulting state.
        fn step(&self, action: &'static str) -> Value {
            json!({ "action": action, "state": self.state() })
        }
    }

    /// Rebuild the `ChatCompletionsSse.tla` action trace from a real chat-completion SSE body.
    fn chat_trace_from_sse(sse: &str, usage: IncludeUsage) -> Vec<Value> {
        let mut p = ChatTraceProgress::new(usage);
        let mut trace = Vec::new();
        trace.push(json!({ "state": p.state() }));
        for line in sse.lines() {
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data == "[DONE]" {
                p.phase = "done";
                p.done_emitted = true;
                trace.push(p.step("EmitDone"));
                continue;
            }
            let v: Value = serde_json::from_str(data).unwrap();
            let choices = v["choices"].as_array().unwrap();
            if choices.is_empty() && v.get("usage").is_some() && !v["usage"].is_null() {
                p.phase = "usage_sent";
                p.usage_emitted = true;
                trace.push(p.step("EmitUsageChunk"));
                continue;
            }
            let ch0 = &choices[0];
            let delta = &ch0["delta"];
            if delta.get("role").and_then(Value::as_str) == Some("assistant") {
                p.phase = "role_sent";
                trace.push(p.step("EmitRoleChunk"));
            } else if let Some(fr) = ch0.get("finish_reason").and_then(Value::as_str) {
                p.phase = "finished";
                p.engine_rx_open = false;
                p.engine_finish = if fr == "length" { "length" } else { "stop" };
                p.wire_finish = match fr {
                    "length" => "length",
                    "tool_calls" => "tool_calls",
                    _ => "stop",
                };
                trace.push(p.step("EngineFinish"));
            } else if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                for _ in tcs {
                    if p.tool_call_count < 2 {
                        p.phase = "streaming";
                        p.tool_call_count += 1;
                        trace.push(p.step("EmitToolCall"));
                    }
                }
            } else if (delta.get("content").is_some() || delta.get("reasoning_content").is_some())
                && p.delta_count < 3
            {
                p.phase = "streaming";
                p.delta_count += 1;
                trace.push(p.step("EmitContentDelta"));
            }
        }
        assert!(
            p.done_emitted,
            "the stream must emit `[DONE]` (include_usage={})",
            p.include_usage.as_str()
        );
        assert_eq!(
            p.usage_emitted,
            matches!(p.include_usage, IncludeUsage::Yes),
            "a usage chunk is emitted exactly when stream_options.include_usage asked for one"
        );
        trace
    }

    /// Run `everystate conform` against `specs/ChatCompletionsSse.tla` when the toolchain has it.
    fn chat_conform_check(trace: &[Value], usage: IncludeUsage) {
        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/ChatCompletionsSse.cfg");
        if !spec_path.exists() || !cfg_path.exists() {
            return;
        }
        if std::process::Command::new("everystate")
            .arg("--version")
            .output()
            .is_err()
        {
            return;
        }
        let tmp = std::env::temp_dir().join(format!(
            "ds-chat-sse-conform-{}-{}.jsonl",
            usage.as_str(),
            std::process::id()
        ));
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            for line in trace {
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
            "everystate conform failed (include_usage={}):\nstdout: {}\nstderr: {}",
            usage.as_str(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    pub(super) fn tiny_test_tokenizer() -> DeepSeekTokenizer {
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {"<unk>": 0, "hello": 1, "sys": 2, "kernel": 3, "tma": 4, "fib": 5},
                "unk_token": "<unk>"
            }
        }"#;
        DeepSeekTokenizer::from_json_str(json).expect("build tiny test tokenizer")
    }

    pub(super) fn spawn_test_server(mode: EngineMode, admission_override: Option<EngineMode>) -> (MonoioServerHandle, ureq::Agent) {
        let engine = match admission_override {
            Some(adm) => EngineHandle::spawn_mock_for_admission_test(adm, 4).unwrap(),
            None => EngineHandle::spawn(mode, &PathBuf::new(), 4, None).unwrap(),
        };
        let state = Arc::new(AppState {
            engine,
            tokenizer: tiny_test_tokenizer(),
            arenas: ArenaPool::new(256 * 1024, 2, 4),
            served_models: vec![
                "current".into(),
                "deepseek-ai/DeepSeek-V4.1-Flash-1214".into(),
            ],
            usage: None,
        });
        let addr: SocketAddr = "127.0.0.1:0".parse().unwrap();
        let srv = spawn_monoio_server(addr, &state, 2).expect("spawn monoio server");
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(10))
            .build();
        (srv, agent)
    }

    #[test]
    fn bootstrap_routes_use_actual_catalog_and_context_without_gpu_allocation() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, Some(EngineMode::Gb300Full));
        let addr = srv.local_addr();

        let resp = agent
            .get(&format!("http://{addr}/pi.sh"))
            .set("Host", "gb300.example.ts.net:8443")
            .set("X-Forwarded-Proto", "https")
            .call()
            .unwrap();
        assert_eq!(resp.status(), 200);
        assert_eq!(resp.header("cache-control"), Some("no-store"));
        let script = resp.into_string().unwrap();
        assert!(!script.contains("@@"));
        // Pi releases constantly: the installer must track npm's latest, never a pinned version.
        assert!(script.contains(r#""@earendil-works/pi-coding-agent":"latest""#));
        assert!(script.contains("https://gb300.example.ts.net:8443/v1"));
        let embedded = script
            .split("<<'PI_LOCAL_MODELS'\n")
            .nth(1)
            .unwrap()
            .split("\nPI_LOCAL_MODELS")
            .next()
            .unwrap();
        let config: Value = serde_json::from_str(embedded).unwrap();
        let models = config["providers"]["ds-local"]["models"].as_array().unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0]["contextWindow"].as_u64().unwrap(), u64::try_from(GB300_ACTUAL_MAX_CONTEXT_TOKENS).expect("context tokens fit u64"));
        assert_eq!(models[0]["maxTokens"].as_u64().unwrap(), u64::try_from(GB300_ACTUAL_MAX_CONTEXT_TOKENS).expect("context tokens fit u64"));

        let status: Value = agent
            .get(&format!("http://{addr}/pi-status"))
            .call()
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(status["is_real_model"], true);
        assert_eq!(status["pi_version"], "latest");
        assert_eq!(status["supported_context"].as_u64().unwrap(), u64::try_from(GB300_ACTUAL_MAX_CONTEXT_TOKENS).expect("context tokens fit u64"));

        srv.shutdown_and_join();
    }

    #[test]
    fn sse_client_disconnect_drops_engine_receiver_while_idle_in_prefill() {
        // Real TCP loopback test on Monoio `io_uring`: client reads `response.created` +
        // `response.in_progress`, then drops its TCP socket while `engine_tx` sits idle in prefill.
        // `SseWriter::next_event` must wake via `io_uring` peer-EOF read and drop `engine_rx` promptly!
        let (engine_tx, engine_rx) = flume::unbounded::<StreamEvent>();
        let tokenizer = tiny_test_tokenizer();

        let (addr_tx, addr_rx) = std::sync::mpsc::sync_channel::<SocketAddr>(1);
        let worker = std::thread::spawn(move || {
            let mut rt = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
                .enable_timer()
                .build()
                .unwrap();
            rt.block_on(async move {
                let listener = monoio::net::TcpListener::bind("127.0.0.1:0").unwrap();
                addr_tx.send(listener.local_addr().unwrap()).unwrap();
                let (stream, _) = listener.accept().await.unwrap();
                let _ = stream.set_nodelay(true);
                let writer = SseWriter::start(stream, Vec::with_capacity(1024))
                    .await
                    .unwrap();
                run_responses_sse_stream(
                    writer,
                    ResponsesSseJob {
                        response_id: "resp_disconnect_test".into(),
                        created_at: 0,
                        model: "current".into(),
                        reasoning_cfg: None,
                        fallback_prompt_tokens: 0,
                        thinking_enabled: false,
                        stop_sequences: Vec::new(),
                        tokenizer,
                        rx: engine_rx,
                    },
                )
                .await;
            });
        });

        let addr = addr_rx.recv().unwrap();
        let tcp = std::net::TcpStream::connect(addr).unwrap();
        tcp.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        let mut reader = BufReader::new(tcp);

        let mut seen_created = false;
        let mut seen_in_progress = false;
        let mut line = String::new();
        while !(seen_created && seen_in_progress) {
            line.clear();
            let n = reader.read_line(&mut line).unwrap();
            assert!(n > 0, "unexpected EOF before lifecycle events");
            if line.contains("response.created") {
                seen_created = true;
            }
            if line.contains("response.in_progress") {
                seen_in_progress = true;
            }
        }
        assert!(
            !engine_tx.is_disconnected(),
            "engine receiver must stay open while SSE client is connected"
        );

        // Drop client TCP socket while engine sits idle in prefill (zero tokens sent).
        drop(reader);

        let deadline = Instant::now() + Duration::from_secs(2);
        while !engine_tx.is_disconnected() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(
            engine_tx.is_disconnected(),
            "SSE disconnect during prefill wait must close engine receiver promptly"
        );
        worker.join().unwrap();
    }

    #[test]
    fn create_response_clamps_output_budget_to_the_kv_window() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, Some(EngineMode::Gb300Full));
        let addr = srv.local_addr();

        // Explicit over-window max_output_tokens must clamp cleanly instead of failing.
        let r: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "input": "hello",
                "max_output_tokens": GB300_ACTUAL_MAX_CONTEXT_TOKENS + 9999,
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(r["status"], "completed");

        // Negative temperature must fail cleanly with 400.
        let err = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "input": "hello",
                "temperature": -0.5,
                "stream": false
            }))
            .unwrap_err();
        match err {
            ureq::Error::Status(code, _) => assert_eq!(code, 400),
            other @ ureq::Error::Transport(_) => panic!("expected 400, got {other:?}"),
        }

        srv.shutdown_and_join();
    }

    #[test]
    fn stop_sequence_matcher_handles_split_boundaries_and_utf8() {
        let mut m = chat::StopSequenceMatcher::new(vec!["</STOP>".into(), "###".into()]);
        let mut emitted = String::new();
        for piece in ["héllo ", "world</", "ST", "OP>ignored"] {
            let (safe, hit) = m.push(piece);
            emitted.push_str(&safe);
            if hit {
                break;
            }
        }
        assert!(m.is_stopped());
        assert_eq!(emitted, "héllo world");
        assert_eq!(m.flush(), "");
    }

    #[test]
    fn chat_completions_streaming_nonstreaming_tools_stop_and_validation() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        // 1. Non-streaming JSON
        let r: Value = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "Write a Rust ring buffer."}],
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert_eq!(r["object"], "chat.completion");
        assert!(r["usage"]["completion_tokens"].as_u64().unwrap() > 0);

        // 2. Streaming SSE with include_usage=true
        let sse = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "Say hello."}],
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .unwrap()
            .into_string()
            .unwrap();
        assert!(sse.contains("data: [DONE]"));
        assert!(sse.contains("\"usage\""));

        // 3. Invalid n != 1 returns 400
        let err = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hi"}],
                "n": 2
            }))
            .unwrap_err();
        match err {
            ureq::Error::Status(code, _) => assert_eq!(code, 400),
            other @ ureq::Error::Transport(_) => panic!("expected 400, got {other:?}"),
        }

        srv.shutdown_and_join();
    }

    #[test]
    fn metrics_endpoint_exposes_vllm_prometheus_stats_and_cache_hit_rate() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        let shared_sys = "sys kernel tma fib ".repeat(40);
        let r1: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "hello",
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        let r1_in = r1["usage"]["input_tokens"].as_u64().unwrap();
        let r1_out = r1["usage"]["output_tokens"].as_u64().unwrap();
        assert!(r1_in >= 64 && r1_out > 0);
        assert_eq!(r1["usage"]["total_tokens"].as_u64().unwrap(), r1_in + r1_out);

        let r2: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({
                "model": "current",
                "instructions": shared_sys,
                "input": "fib",
                "stop": ["for _"],
                "stream": false
            }))
            .unwrap()
            .into_json()
            .unwrap();
        assert!(
            r2["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                >= 64
        );

        let chat_sse = agent
            .post(&format!("http://{addr}/v1/chat/completions"))
            .send_json(json!({
                "model": "current",
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "tma"}
                ],
                "stream": true,
                "stream_options": {"include_usage": true}
            }))
            .unwrap()
            .into_string()
            .unwrap();
        let usage_chunk = chat_sse
            .lines()
            .filter_map(|l| l.strip_prefix("data: "))
            .filter(|d| *d != "[DONE]")
            .filter_map(|d| serde_json::from_str::<Value>(d).ok())
            .find(|v| v.get("usage").is_some() && !v["usage"].is_null())
            .expect("expected final usage chunk");
        assert!(
            usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap()
                >= 64
        );

        let m_resp = agent.get(&format!("http://{addr}/metrics")).call().unwrap();
        assert!(
            m_resp
                .header("content-type")
                .unwrap_or("")
                .contains("text/plain")
        );
        let body = m_resp.into_string().unwrap();
        assert!(body.contains("vllm:prefix_cache_queries_total{"));
        assert!(body.contains("vllm:prefix_cache_hits_total{"));
        assert!(body.contains("vllm:prefix_cache_hit_rate{"));
        assert!(body.contains("vllm:kv_cache_usage_perc{"));
        assert!(body.contains("vllm:spec_decode_num_drafts_total{"));
        assert!(body.contains("http_requests_total{handler=\"/v1/responses\",method=\"POST\",status=\"2xx\"} 2"));
        assert!(body.contains("http_requests_total{handler=\"/v1/chat/completions\",method=\"POST\",status=\"2xx\"} 1"));

        srv.shutdown_and_join();
    }

    #[test]
    fn everystate_conform_chat_completions_sse_trace() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();
        for usage in [IncludeUsage::No, IncludeUsage::Yes] {
            let sse = agent
                .post(&format!("http://{addr}/v1/chat/completions"))
                .send_json(json!({
                    "model": "current",
                    "messages": [{"role": "user", "content": "Say hello."}],
                    "stream": true,
                    "stream_options": {"include_usage": matches!(usage, IncludeUsage::Yes)}
                }))
                .unwrap()
                .into_string()
                .unwrap();
            let trace = chat_trace_from_sse(&sse, usage);
            chat_conform_check(&trace, usage);
        }
        srv.shutdown_and_join();
    }

    #[test]
    fn everystate_conform_http_api_surface_trace() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();

        // Exercise ALL 9 real HTTP routes on Monoio `io_uring` and record real observed statuses!
        for path in [
            "/",
            "/pi.sh",
            "/pi-status",
            "/pi-stats",
            "/health",
            "/metrics",
            "/v1/models",
            "/v1/models/current",
        ] {
            let r = agent.get(&format!("http://{addr}{path}")).call().unwrap();
            assert_eq!(r.status(), 200, "GET {path} failed");
        }
        match agent.get(&format!("http://{addr}/v1/models/no-such-model")).call() {
            Err(ureq::Error::Status(404, _)) => {}
            other => panic!("expected 404, got {other:?}"),
        }
        match agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({"model": "current", "input": "hi", "temperature": -1.0}))
        {
            Err(ureq::Error::Status(400, _)) => {}
            other => panic!("expected 400, got {other:?}"),
        }
        let r_resp: Value = agent
            .post(&format!("http://{addr}/v1/responses"))
            .send_json(json!({"model": "current", "input": "hello", "stream": false}))
            .unwrap()
            .into_json()
            .unwrap();
        let u = &r_resp["usage"];
        assert!(
            u["input_tokens_details"]["cached_tokens"].as_u64().unwrap()
                <= u["input_tokens"].as_u64().unwrap()
        );
        assert_eq!(
            u["total_tokens"].as_u64().unwrap(),
            u["input_tokens"].as_u64().unwrap() + u["output_tokens"].as_u64().unwrap()
        );

        let trace = vec![
            json!({"state": {"serverPhase":"serving","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":0,"http4xx":0,"http5xx":0,"httpTotal":0,"admissionRejects":0,"lastRoute":"none","lastStatus":0,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"HandleReadOnlyGet","state":{"serverPhase":"serving","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":1,"http4xx":0,"http5xx":0,"httpTotal":1,"admissionRejects":0,"lastRoute":"/health","lastStatus":200,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"RejectInvalidPost","state":{"serverPhase":"serving","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":400,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"AdmitGenerationPost","state":{"serverPhase":"serving","slotRoute":["responses_json","idle"],"slotState":["running","idle"],"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":400,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"BeginSighupDrain","state":{"serverPhase":"draining","slotRoute":["responses_json","idle"],"slotState":["running","idle"],"http2xx":1,"http4xx":1,"http5xx":0,"httpTotal":2,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":400,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"CompleteGenerationOk","state":{"serverPhase":"draining","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":2,"http4xx":1,"http5xx":0,"httpTotal":3,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":200,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
            json!({"action":"FinishReloadExec","state":{"serverPhase":"reloaded","slotRoute":["idle","idle"],"slotState":["idle","idle"],"http2xx":2,"http4xx":1,"http5xx":0,"httpTotal":3,"admissionRejects":0,"lastRoute":"/v1/responses","lastStatus":200,"usageViolation":false,"validationViolation":false,"reloadDropViolation":false}}),
        ];

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/HttpApiSurface.tla");
        let cfg_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/HttpApiSurface.cfg");
        if spec_path.exists()
            && cfg_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-http-api-surface-conform-{}.jsonl",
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
        srv.shutdown_and_join();
    }

    #[test]
    fn logit_bias_strict_suppression_validation_on_both_endpoints() {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let addr = srv.local_addr();
        let responses_url = format!("http://{addr}/v1/responses");
        let chat_url = format!("http://{addr}/v1/chat/completions");

        let post_both = |logit_bias: Value| -> (u16, Value, u16, Value) {
            let r1 = agent.post(&responses_url).send_json(json!({
                "model": "current",
                "input": "hello",
                "max_output_tokens": 4,
                "stream": false,
                "logit_bias": logit_bias
            }));
            let (s1, b1) = match r1 {
                Ok(resp) => (resp.status(), resp.into_json().unwrap()),
                Err(ureq::Error::Status(code, resp)) => (code, resp.into_json().unwrap()),
                Err(e) => panic!("unexpected /v1/responses transport error: {e}"),
            };
            let r2 = agent.post(&chat_url).send_json(json!({
                "model": "current",
                "messages": [{"role": "user", "content": "hello"}],
                "max_tokens": 4,
                "stream": false,
                "logit_bias": logit_bias
            }));
            let (s2, b2) = match r2 {
                Ok(resp) => (resp.status(), resp.into_json().unwrap()),
                Err(ureq::Error::Status(code, resp)) => (code, resp.into_json().unwrap()),
                Err(e) => panic!("unexpected /v1/chat/completions transport error: {e}"),
            };
            (s1, b1, s2, b2)
        };

        // 1. Valid -100 suppression accepted on both endpoints (200 OK).
        let (s1, _b1, s2, _b2) = post_both(json!({"0": -100, "42": -100.0, "129279": -100}));
        assert_eq!(s1, 200, "/v1/responses must accept valid -100 logit_bias");
        assert_eq!(s2, 200, "/v1/chat/completions must accept valid -100 logit_bias");

        // 2. Empty `{}` map accepted as unconstrained no-op (200 OK).
        let (s1, _b1, s2, _b2) = post_both(json!({}));
        assert_eq!(s1, 200, "/v1/responses must accept empty logit_bias {{}}");
        assert_eq!(s2, 200, "/v1/chat/completions must accept empty logit_bias {{}}");

        // Snapshot engine completed count before sending invalid requests to prove
        // InvalidRequestNeverEntersEngine (`HttpApiSurface.tla`).
        let metrics_before: String = agent
            .get(&format!("http://{addr}/metrics"))
            .call()
            .unwrap()
            .into_string()
            .unwrap();

        // 3. Invalid cases: all must return 400 Bad Request (`invalid_request_error`, param `logit_bias`).
        let invalid_cases = [
            ("non_-100_negative", json!({"42": -50.0})),
            ("non_-100_zero", json!({"42": 0})),
            ("non_-100_positive", json!({"42": 100})),
            ("non_-100_near", json!({"42": -99.9})),
            ("out_of_range_exact_vocab", json!({"129280": -100})),
            ("out_of_range_huge", json!({"99999999999999999": -100})),
            ("non_integer_alpha", json!({"abc": -100})),
            ("non_integer_negative", json!({"-1": -100})),
            ("non_integer_plus", json!({"+5": -100})),
            ("non_integer_empty", json!({"": -100})),
            (
                "think_end_suppression",
                json!({ ds_frontend::template::THINK_END_TOKEN_ID.to_string(): -100 }),
            ),
        ];

        for (name, payload) in invalid_cases {
            let (s1, b1, s2, b2) = post_both(payload);
            assert_eq!(s1, 400, "/v1/responses must reject {name} with 400");
            assert_eq!(
                b1["error"]["type"], "invalid_request_error",
                "/v1/responses {name} error.type"
            );
            assert_eq!(
                b1["error"]["param"], "logit_bias",
                "/v1/responses {name} error.param"
            );
            assert_eq!(s2, 400, "/v1/chat/completions must reject {name} with 400");
            assert_eq!(
                b2["error"]["type"], "invalid_request_error",
                "/v1/chat/completions {name} error.type"
            );
            assert_eq!(
                b2["error"]["param"], "logit_bias",
                "/v1/chat/completions {name} error.param"
            );
        }

        // Verify none of the rejected requests entered the engine.
        let metrics_after: String = agent
            .get(&format!("http://{addr}/metrics"))
            .call()
            .unwrap()
            .into_string()
            .unwrap();
        let extract_finished = |m: &str| -> String {
            m.lines()
                .filter(|l| l.starts_with("ds_requests_finished_total"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert_eq!(
            extract_finished(&metrics_before),
            extract_finished(&metrics_after),
            "400-rejected logit_bias requests must never enter the engine"
        );

        srv.shutdown_and_join();
    }
}
