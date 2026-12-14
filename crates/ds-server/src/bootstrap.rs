//! Self-contained, same-origin Pi bootstrap. No model allocation or external discovery.
use std::sync::Arc;

use serde_json::{Value, json};

use crate::AppState;
use crate::http::{HttpRequest, HttpResponse};

pub(crate) const BUN_VERSION: &str = "1.4.5";
const INSTALLER: &str = include_str!("../web/pi.sh");

pub(crate) fn index() -> HttpResponse {
    HttpResponse::html(include_str!("../web/index.html"))
}

// Reverse proxies must preserve Host and set X-Forwarded-Proto. Do not interpolate
// arbitrary header text into executable shell: only a validated HTTP authority.
fn origin_from_headers(host_hdr: Option<&str>, proto_hdr: Option<&str>) -> Result<String, (u16, &'static str)> {
    let bad = (400u16, "Invalid Host or X-Forwarded-Proto header");
    let host = host_hdr.ok_or(bad)?;
    if host.is_empty()
        || !host
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b".-:[]".contains(&c))
    {
        return Err(bad);
    }
    // Validate host[:port] syntax cleanly without hyper/http crate dependency.
    let host_part = if let Some(rest) = host.strip_prefix('[') {
        let Some((v6, after)) = rest.split_once(']') else {
            return Err(bad);
        };
        if v6.is_empty() || !v6.bytes().all(|c| c.is_ascii_hexdigit() || c == b':') {
            return Err(bad);
        }
        if let Some(port_s) = after.strip_prefix(':') {
            if port_s.parse::<u16>().is_err() {
                return Err(bad);
            }
        } else if !after.is_empty() {
            return Err(bad);
        }
        v6
    } else if let Some((h, port_s)) = host.rsplit_once(':') {
        if h.is_empty() || h.contains(':') || port_s.parse::<u16>().is_err() {
            return Err(bad);
        }
        h
    } else {
        host
    };
    if host_part.is_empty() || host_part.starts_with('.') || host_part.ends_with('.') {
        return Err(bad);
    }

    let scheme = match proto_hdr {
        None => "http",
        Some(value) => match value.trim() {
            "https" => "https",
            "http" => "http",
            _ => return Err(bad),
        },
    };
    Ok(format!("{scheme}://{host}"))
}

fn configuration(state: &AppState, origin: &str) -> Value {
    let context = ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(1_048_576);
    let models: Vec<Value> = state
        .served_models
        .iter()
        .map(|id| {
            json!({
                "id": id,
                "name": if id == "current" { state.engine.model_name.as_str() } else { id.as_str() },
                "api": "openai-responses",
                "reasoning": true,
                "input": ["text"],
                "contextWindow": context,
                "maxTokens": context,
                "thinkingLevelMap": {"off": "none", "minimal": null, "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"},
                "samplingParams": {"temperature": 1.0, "top_p": 1.0},
                "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
                "compat": {"supportsLongCacheRetention": false, "supportsStrictMode": false}
            })
        })
        .collect();
    json!({"providers": {"ds-local": {
        "baseUrl": format!("{origin}/v1"),
        "api": "openai-responses",
        "apiKey": "ds-local",
        "models": models
    }}})
}

pub(crate) fn installer(state: &Arc<AppState>, req: &HttpRequest) -> HttpResponse {
    if state.served_models.is_empty() {
        return HttpResponse::text(503, "text/plain; charset=utf-8", "No models available");
    }
    let origin = match origin_from_headers(req.header("host"), req.header("x-forwarded-proto")) {
        Ok(o) => o,
        Err((code, msg)) => return HttpResponse::text(code, "text/plain; charset=utf-8", msg),
    };
    let models = serde_json::to_string_pretty(&configuration(state, &origin))
        .expect("installer configuration is a plain struct and always serializes");
    let context = ds_engine::actual_max_context_tokens(state.engine.mode()).unwrap_or(1_048_576);
    let compaction: serde_json::Map<String, Value> = state
        .served_models
        .iter()
        .map(|id| {
            (
                format!("ds-local/{id}"),
                json!({"reserveTokens": (context / 2).min(16_384), "keepRecentTokens": (context / 4).min(20_000)}),
            )
        })
        .collect();
    let settings = json!({
        "defaultProvider": "ds-local",
        "defaultModel": state.served_models.first(),
        "enabledModels": state.served_models.iter().map(|id| format!("ds-local/{id}")).collect::<Vec<_>>(),
        "compaction": {"modelOverrides": compaction}
    });
    let script = INSTALLER
        .replace("@@BUN_VERSION@@", BUN_VERSION)
        .replace("@@MODELS_JSON@@", &models)
        .replace(
            "@@SETTINGS_JSON@@",
            &serde_json::to_string_pretty(&settings)
                .expect("installer settings are plain JSON values and always serialize"),
        );
    HttpResponse::text(200, "text/x-shellscript; charset=utf-8", script)
        .with_header("Cache-Control", "no-store")
}

pub(crate) fn status(state: &Arc<AppState>) -> HttpResponse {
    let actual = ds_engine::actual_max_context_tokens(state.engine.mode());
    HttpResponse::json(
        200,
        &json!({
            "model": state.engine.model_name,
            "models": state.served_models,
            "engine_mode": format!("{:?}", state.engine.mode()),
            "is_real_model": matches!(state.engine.mode(), ds_engine::EngineMode::Gb300Full),
            "native_context": 1_048_576,
            "supported_context": actual,
            "context_note": if actual.is_some() { "Temporary safety guard; full-context goal not validated" } else { "Mock engine; no real model loaded" },
            "pi_version": "latest",
            "bun_version": BUN_VERSION
        }),
    )
}

/// Lifetime usage from the persistent ledger (real logged counts only; pricing is client-side).
pub(crate) fn stats(state: &Arc<AppState>) -> HttpResponse {
    let body = state.usage.as_ref().map_or_else(
        || json!({"enabled": false}),
        |ledger| {
            let mut v = ledger.snapshot();
            v["enabled"] = json!(true);
            v
        },
    );
    HttpResponse::json(200, &body).with_header("Cache-Control", "no-store")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_accepts_proxy_https_and_rejects_shell_injection() {
        for host in [
            "gb300.example.ts.net:8443",
            "localhost:8000",
            "[::1]:8000",
        ] {
            assert_eq!(
                origin_from_headers(Some(host), Some("https")).unwrap(),
                format!("https://{host}")
            );
        }
        for host in [
            "evil'host",
            "$(id)",
            "host/path",
            "host;id",
            "host@evil",
            "host\\evil",
        ] {
            assert!(origin_from_headers(Some(host), Some("https")).is_err(), "{host}");
        }
        assert!(origin_from_headers(None, None).is_err());
        assert_eq!(
            origin_from_headers(Some("localhost:8000"), None).unwrap(),
            "http://localhost:8000"
        );
        assert!(origin_from_headers(Some("localhost:8000"), Some("https,http")).is_err());
    }
}
