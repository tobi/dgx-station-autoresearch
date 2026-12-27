//! Project loopback discovery responses onto Discovery.tla (text-only mock boot).
use super::tests::spawn_test_server;
use ds_engine::EngineMode;
use serde_json::{Value, json};
use std::fmt::Write as _;

fn observe(trace: &mut String, surface: &str, card: &Value) -> Value {
    let compat = card.get("compat");
    let flag = |key: &str| compat.is_some_and(|c| c[key].as_bool().expect(key));
    if compat.is_some() {
        assert_eq!(card["api"], "openai-responses");
        assert_eq!(card["input"], json!(["text"]));
    } else {
        assert!(card.get("input").is_none() && card.get("api").is_none());
    }
    let state = json!({
        "op": "none", "accepted": false, "anchored": false,
        "vision": false, "surface": surface, "compat": compat.is_some(),
        "mid": flag("supportsMidConvoSystemMessages"),
        "additional": flag("supportsAdditionalTools"), "search": flag("supportsToolSearch"),
        "image": card["input"].as_array().is_some_and(|a| a.iter().any(|v| v == "image")),
    });
    writeln!(trace, "{}", json!({"state":state})).unwrap();
    state
}

#[test]
fn everystate_conform_discovery() {
    let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
    let addr = srv.local_addr();
    let get = |path: &str| agent.get(&format!("http://{addr}{path}")).call().unwrap();
    let list: Value = get("/v1/models").into_json().unwrap();
    let script = get("/pi.sh").into_string().unwrap();
    let (_, rest) = script.split_once("<<'PI_LOCAL_MODELS'\n").unwrap();
    let (embedded, _) = rest.split_once("\nPI_LOCAL_MODELS").unwrap();
    let config: Value = serde_json::from_str(embedded).unwrap();
    let pi = config["providers"]["ds-local"]["models"]
        .as_array()
        .unwrap();
    let cards = list["data"].as_array().unwrap();
    assert_eq!(pi.len(), 2);
    assert_eq!(cards.len(), pi.len() + super::SIDECAR_MODELS.len());
    let mut trace = String::new();
    observe(&mut trace, "boot", &json!({}));
    let primary = ["current", "deepseek-ai/DeepSeek-V4.1-Flash-1214"];
    for id in primary
        .into_iter()
        .chain(super::SIDECAR_MODELS.map(|m| m.0))
    {
        let card = cards.iter().find(|c| c["id"] == id).unwrap();
        let detail: Value = get(&format!("/v1/models/{id}")).into_json().unwrap();
        assert_eq!(detail["id"], id);
        if primary.contains(&id) {
            observe(&mut trace, "list", card);
            observe(&mut trace, "detail", &detail);
            let state = observe(&mut trace, "pi", pi.iter().find(|c| c["id"] == id).unwrap());
            if id == "current" {
                tool_trace(
                    &mut trace,
                    state,
                    &agent,
                    &format!("http://{addr}/v1/responses"),
                );
            }
        } else {
            observe(&mut trace, "sideList", card);
            observe(&mut trace, "sideDetail", &detail);
        }
    }
    srv.shutdown_and_join();
    let path = std::env::temp_dir().join(format!("ds-discovery-{}.jsonl", uuid::Uuid::new_v4()));
    std::fs::write(&path, trace).unwrap();
    let result = std::process::Command::new("everystate")
        .current_dir(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs"))
        .args(["conform", "-config", "Discovery.cfg", "-trace"])
        .arg(&path)
        .arg("Discovery.tla")
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert!(result.status.success(), "{result:?}");
}

#[test]
fn vision_responses_configuration_matches_the_wire_parser() {
    let boot = ds_engine::BootDiagnostics {
        vision_enabled: true,
        ..Default::default()
    };
    let model = super::responses_metadata(1_048_576, &boot);
    assert_eq!(model["input"], json!(["text", "image"]));
    assert_eq!(model["compat"]["supportsDeveloperRole"], true);
    assert_eq!(model["compat"]["supportsMaxOutputTokens"], true);
    for role in ["system", "developer"] {
        let request = json!({"input":[{"role":"user","content":"hello"},
            {"role":"assistant","content":"hi"}, {"role":role,"content":"now use French"},
            {"role":"user","content":"hello"}], "max_output_tokens":15});
        let parsed: super::ResponsesRequest = serde_json::from_value(request).unwrap();
        assert_eq!(parsed.max_output_tokens, Some(15));
    }
    assert_eq!(model["compat"]["supportsAdditionalTools"], true);
    assert_eq!(model["compat"]["supportsToolSearch"], false);
    let _: super::ResponsesRequest =
        serde_json::from_value(json!({"input":[addition("v1")]})).unwrap();
}

fn addition(description: &str) -> Value {
    json!({"type":"additional_tools","role":"developer","tools":[
        {"type":"function","name":"foo","description":description,
         "parameters":{"type":"object","properties":{}}}
    ]})
}

// Keep control IDs distinct from ordinary text when comparing prefix bytes.
fn segments(body: &Value) -> String {
    use ds_frontend::PromptSegment;
    let request = serde_json::from_value(body.clone()).unwrap();
    let arena = ds_arena::BumpArena::new(256 * 1024);
    let (text, parts, _) = ds_frontend::format_deepseek_v41_segments(&request, &arena);
    let mut output = String::new();
    for part in parts {
        match part {
            PromptSegment::Special(id) => write!(output, "#{id}#").unwrap(),
            PromptSegment::Text { start, end } => output.push_str(&text[start..end]),
        }
    }
    output
}

fn tool_trace(trace: &mut String, mut state: Value, agent: &ureq::Agent, url: &str) {
    use ds_frontend::template::{SYSTEM_TOKEN_ID, USER_TOKEN_ID};
    let mut body = json!({"model":"current","stream":false,"max_output_tokens":2,"input":[
        {"role":"user","content":"start"}, {"role":"assistant","content":"ready"},
        {"role":"user","content":"first question"}
    ]});
    for (op, description) in [("add", "first version"), ("update", "second version")] {
        let before = segments(&body);
        let user = format!("#{USER_TOKEN_ID}#");
        let (prefix, suffix) = before.rsplit_once(&user).unwrap();
        if op == "update" {
            assert!(prefix.contains("first version"));
        }
        let input = body["input"].as_array_mut().unwrap();
        input.insert(input.len() - 1, addition(description));
        let after = segments(&body);
        let block = after
            .strip_prefix(prefix)
            .unwrap()
            .strip_prefix(&format!("#{SYSTEM_TOKEN_ID}#"))
            .unwrap()
            .strip_suffix(&format!("{user}{suffix}"))
            .unwrap();
        let anchored = block.contains("foo") && block.contains(description);
        assert!(anchored, "{op}: {after}");
        let response = agent.post(url).send_json(&body).unwrap();
        assert_eq!(response.status(), 200);
        state["op"] = json!(op);
        state["accepted"] = json!(response.status() == 200);
        state["anchored"] = json!(anchored);
        writeln!(trace, "{}", json!({"state":state})).unwrap();
        if op == "add" {
            body["input"].as_array_mut().unwrap().extend([
                json!({"role":"assistant","content":"done"}),
                json!({"role":"user","content":"second question"}),
            ]);
        }
    }
    for op in ["invalid", "conflict"] {
        let mut bad = body.clone();
        if op == "invalid" {
            bad["input"][2]["tools"][0]["name"] = Value::Null;
        } else {
            bad["tools"] = addition("top level")["tools"].clone();
        }
        let reply = agent.post(url).send_json(bad);
        assert!(
            matches!(reply, Err(ureq::Error::Status(400, _))),
            "{op}: {reply:?}"
        );
        state["op"] = json!(op);
        state["accepted"] = json!(reply.is_ok());
        state["anchored"] = json!(false);
        writeln!(trace, "{}", json!({"state":state})).unwrap();
    }
}
