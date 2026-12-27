//! Trace real Responses parsing, image expansion and HTTP mock-engine KV accounting.
use super::tests::{spawn_test_server, tiny_test_tokenizer};
use super::{ResponsesRequest, encode_deepseek_v41_prompt, expand_images};
use ds_engine::EngineMode;
use serde_json::{Value, json};
use std::fmt::Write as _;

// Red and blue RGB PNGs, both 1x1. The processor upscales both to the same grid.
const RED: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
const BLUE: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC";

fn request(source: &str, png: &str) -> Value {
    let parts = json!([
        {"type":"input_text", "text":"Name this color."},
        {"type":"input_image", "detail":"auto", "image_url":format!("data:image/png;base64,{png}")}
    ]);
    let input = if source == "tool" {
        json!([
            {"role":"user", "content":"Read the picture."},
            {"type":"function_call", "name":"read", "arguments":"{}", "call_id":"c"},
            {"type":"function_call_output", "call_id":"c", "output":parts}
        ])
    } else {
        json!([{"role":"user", "content":parts}])
    };
    json!({"model":"current", "input":input, "max_output_tokens":2, "stream":false})
}

#[test]
fn everystate_conform_image_replay() {
    let tokenizer = tiny_test_tokenizer();
    let arena = ds_arena::BumpArena::new(256 * 1024);
    for source in ["tool", "user"] {
        let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
        let url = format!("http://{}/v1/responses", srv.local_addr());
        let mut trace = String::new();
        let mut prior = 0;
        let init = json!({"source":"none", "requested":0, "expanded":0, "prior":0, "hit":false});
        writeln!(trace, "{}", json!({"state":init})).unwrap();
        for (requested, png) in [(1, RED), (1, RED), (2, BLUE), (2, BLUE)] {
            let body = request(source, png);
            let req: ResponsesRequest = serde_json::from_value(body.clone()).unwrap();
            let (mut ids, _) = encode_deepseek_v41_prompt(&req, &tokenizer, &arena).unwrap();
            let images = expand_images(&req, &mut ids).expect("expand image");
            assert_eq!(images.len(), 1);
            let image = &images[0];
            let bytes = ds_frontend::decode_image_url(png).unwrap();
            let expected = ds_frontend::preprocess_image_bytes(&bytes).unwrap();
            assert!(image.patches_bf16 == expected.patches_bf16, "wrong pixels");
            let reply: Value = agent
                .post(&url)
                .send_json(body)
                .unwrap()
                .into_json()
                .unwrap();
            let usage = &reply["usage"];
            assert_eq!(usage["input_tokens"], ids.len());
            let cached = usage["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap();
            let hit = cached > u64::try_from(image.start).unwrap();
            assert_eq!(
                hit,
                prior == requested,
                "{source} {prior}->{requested}: {usage}"
            );
            let state = json!({"source":source, "requested":requested, "expanded":requested,
                               "prior":prior, "hit":hit});
            writeln!(trace, "{}", json!({"state":state})).unwrap();
            prior = requested;
        }
        let path = std::env::temp_dir().join(format!("ds-replay-{}.jsonl", uuid::Uuid::new_v4()));
        std::fs::write(&path, trace).unwrap();
        let specs = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../specs");
        let result = std::process::Command::new("everystate")
            .current_dir(specs)
            .args(["conform", "-config", "ImageReplay.cfg", "-trace"])
            .arg(&path)
            .arg("ImageReplay.tla")
            .output()
            .unwrap();
        std::fs::remove_file(path).unwrap();
        assert!(result.status.success(), "{source}: {result:?}");
    }
}

#[test]
fn malformed_tool_images_are_not_silently_ignored() {
    let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
    let url = format!("http://{}/v1/responses", srv.local_addr());
    for bad in ["!", "YWJj"] {
        let response = agent.post(&url).send_json(request("tool", bad));
        let Err(ureq::Error::Status(400, reply)) = response else {
            panic!("expected 400 for invalid image, got {response:?}");
        };
        let error: Value = reply.into_json().unwrap();
        assert_eq!(error["error"]["code"], "invalid_image");
    }
    let req: ResponsesRequest = serde_json::from_value(request("tool", RED)).unwrap();
    let mut missing_placeholder = vec![1, 2];
    let error = expand_images(&req, &mut missing_placeholder).expect_err("missing marker");
    assert_eq!(error.status, 400);
}

#[test]
fn changing_only_the_tool_image_reuses_the_earlier_user_image() {
    let (srv, agent) = spawn_test_server(EngineMode::Mock, None);
    let url = format!("http://{}/v1/responses", srv.local_addr());
    let tokenizer = tiny_test_tokenizer();
    let arena = ds_arena::BumpArena::new(256 * 1024);
    for png in [RED, BLUE] {
        let mut body = request("tool", png);
        body["input"][0] = request("user", RED)["input"][0].clone();
        let req: ResponsesRequest = serde_json::from_value(body.clone()).unwrap();
        let (mut ids, _) = encode_deepseek_v41_prompt(&req, &tokenizer, &arena).unwrap();
        let images = expand_images(&req, &mut ids).unwrap();
        assert_eq!(images.len(), 2);
        let reply: Value = agent
            .post(&url)
            .send_json(body)
            .unwrap()
            .into_json()
            .unwrap();
        let cached = reply["usage"]["input_tokens_details"]["cached_tokens"]
            .as_u64()
            .unwrap();
        if png == BLUE {
            let reused = usize::try_from(cached).unwrap();
            assert!(
                reused > images[0].start && reused <= images[1].start,
                "restored {reused} tokens, tool image starts at {}",
                images[1].start
            );
        } else {
            assert_eq!(cached, 0);
        }
    }
}
