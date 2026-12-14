//! Exercise backend selection and Pi integration without a checkpoint or GPU allocation.
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};

struct ModelFixture(PathBuf);

impl ModelFixture {
    fn new() -> Self {
        static NEXT_ID: AtomicUsize = AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "ds-cli-test-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).expect("the model fixture must be writable and readable");
        std::fs::create_dir(path.join("models")).expect("the model fixture must be writable and readable");
        // Exercise the production fixed path with no model-path override.
        std::os::unix::fs::symlink("..", path.join(ds_config::DEFAULT_MODEL_DIR)).expect("the model fixture must be writable and readable");
        // Mock generation uses text overrides; a tiny tokenizer suffices for prompts.
        std::fs::write(
            path.join("tokenizer.json"),
            r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0},"unk_token":"[UNK]"}}"#,
        )
        .expect("the model fixture must be writable and readable");
        Self(path)
    }

    fn local_command(&self, subcommand: &str) -> Command {
        let mut cmd = self.command(subcommand);
        cmd.arg("--local");
        cmd
    }

    fn command(&self, subcommand: &str) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_ds"));
        cmd.current_dir(&self.0)
            .arg(subcommand)
            .args(["--engine", "mock"]);
        cmd
    }
}

impl Drop for ModelFixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn successful_output(output: Output) -> (String, String) {
    let stdout = String::from_utf8(output.stdout).expect("the mock engine emitts UTF-8 only");
    let stderr = String::from_utf8(output.stderr).expect("the mock engine emitts UTF-8 only");
    assert!(
        output.status.success(),
        "stdout: {stdout}\nstderr: {stderr}"
    );
    assert!(stdout.contains("in-process (Mock)"), "{stdout}");
    assert!(!stderr.contains("No server"), "{stderr}");
    (stdout, stderr)
}

#[test]
fn query_streams_in_process_with_reasoning_and_metrics() {
    let model = ModelFixture::new();
    let output = model
        .local_command("query")
        .arg("Write Fibonacci")
        .output()
        .unwrap();
    let (stdout, stderr) = successful_output(output);
    assert!(stdout.contains("Analyzing the Rust workspace"), "{stdout}");
    assert!(stdout.contains("COHERENT_PY_OK"), "{stdout}");
    assert!(stdout.contains("tok/s"), "{stdout}");
    assert!(
        stderr.contains("In-process inference (--local)"),
        "{stderr}"
    );
}

#[test]
fn query_preserves_reasoning_controls() {
    let model = ModelFixture::new();
    for flag in ["--no-think", "--hide-think"] {
        let output = model
            .local_command("query")
            .args([flag, "Fibonacci"])
            .output()
            .unwrap();
        let (stdout, _) = successful_output(output);
        assert!(stdout.contains("COHERENT_PY_OK"), "{stdout}");
        assert!(!stdout.contains("Analyzing the Rust workspace"), "{stdout}");
    }
}

#[test]
fn chat_loads_once_for_multiple_turns_and_controls() {
    let model = ModelFixture::new();
    let mut child = model
        .local_command("chat")
        .arg("First turn")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"Second turn\n/clear\n/think\nThird turn\n/quit\n")
        .unwrap();
    let (stdout, stderr) = successful_output(child.wait_with_output().unwrap());
    assert_eq!(stdout.matches("in-process (Mock)").count(), 3, "{stdout}");
    assert_eq!(
        stderr.matches("In-process inference (--local)").count(),
        1,
        "{stderr}"
    );
    assert!(stderr.contains("conversation cleared"), "{stderr}");
    assert!(stderr.contains("thinking mode: off"), "{stderr}");
}

#[test]
fn chat_tracks_local_and_remote_cache_hits_across_history_clear() {
    for remote in [false, true] {
        let model = ModelFixture::new();
        let server = remote.then(|| MockServer::start(&model));
        let mut cmd = if let Some(server) = &server {
            let mut cmd = model.command("chat");
            cmd.args(["--url", &format!("http://127.0.0.1:{}", server.port)]);
            cmd
        } else {
            model.local_command("chat")
        };
        // More than one KV block of shared system tokens exercises real mock
        // prefix bookkeeping, without weights or any GPU allocation.
        cmd.args(["--system", &"shared ".repeat(140), "First turn"]);
        let mut child = cmd
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(b"Second turn\n/cache\n/clear\nThird turn\n/cache\n/quit\n")
            .unwrap();
        let output = child.wait_with_output().unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(output.status.success(), "{stderr}");
        assert_eq!(stdout.matches("cache miss 0/").count(), 1, "{stdout}");
        assert_eq!(stdout.matches("cache hit ").count(), 2, "{stdout}");
        assert!(stderr.contains("1/2 cache-hit turns (50.0%)"), "{stderr}");
        assert!(stderr.contains("2/3 cache-hit turns (66.7%)"), "{stderr}");
        assert!(stderr.contains("0 unreported turns"), "{stderr}");
        assert!(stderr.contains("conversation cleared"), "{stderr}");
    }
}

#[test]
fn chat_does_not_count_unreported_remote_usage_as_a_miss() {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;
    use std::sync::Arc;

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let next = Arc::new(AtomicUsize::new(0));
    let next_srv = Arc::clone(&next);
    let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);
    listener.set_nonblocking(true).unwrap();

    let server = std::thread::spawn(move || {
        while !stop_srv.load(Ordering::Relaxed) {
            let Ok((mut stream, _)) = listener.accept() else {
                std::thread::sleep(std::time::Duration::from_millis(5));
                continue;
            };
            stream.set_nonblocking(false).unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut req_line = String::new();
            if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                continue;
            }
            let mut content_len = 0usize;
            loop {
                let mut h = String::new();
                if reader.read_line(&mut h).unwrap_or(0) == 0 || h == "\r\n" || h == "\n" {
                    break;
                }
                if let Some((k, v)) = h.split_once(':')
                    && k.eq_ignore_ascii_case("content-length") {
                        content_len = v.trim().parse().unwrap_or(0);
                    }
            }
            if content_len > 0 {
                let mut body = vec![0u8; content_len];
                let _ = std::io::Read::read_exact(&mut reader, &mut body);
            }
            if req_line.starts_with("GET /health ") {
                let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok");
            } else {
                let index = next_srv.fetch_add(1, Ordering::Relaxed);
                let mut usage = serde_json::json!({"input_tokens": 100, "output_tokens": 1});
                if index < 2 {
                    usage["input_tokens_details"] = serde_json::json!({
                        "cached_tokens": if index == 0 { 0 } else { 75 },
                    });
                }
                let completed = serde_json::json!({"response": {"usage": usage}});
                let sse = format!(
                    "event: response.output_text.delta\ndata: {{\"delta\":\"Hello\"}}\n\nevent: {}\ndata: {completed}\n\ndata: [DONE]\n\n",
                    if index == 1 { "response.incomplete" } else { "response.completed" },
                );
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        }
    });

    let model = ModelFixture::new();
    std::fs::remove_file(model.0.join("tokenizer.json")).unwrap();
    let mut child = model
        .command("chat")
        .args(["--url", &format!("http://{addr}"), "First"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"Second\nThird\n/cache\n/quit\n")
        .unwrap();
    let output = child.wait_with_output().unwrap();
    stop.store(true, Ordering::Relaxed);
    let _ = server.join();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");
    assert!(
        stdout.contains("cache miss 0/100 tokens (0.0%)"),
        "{stdout}"
    );
    assert!(
        stdout.contains("cache hit 75/100 tokens (75.0%)"),
        "{stdout}"
    );
    assert!(stdout.contains("cache unreported"), "{stdout}");
    assert!(stderr.contains("1/2 cache-hit turns (50.0%)"), "{stderr}");
    assert!(
        stderr.contains("75/200 cached input tokens (37.5%)"),
        "{stderr}"
    );
    assert!(stderr.contains("1 unreported turns"), "{stderr}");
}

#[test]
fn missing_local_model_fails_instead_of_using_a_server() {
    let model = ModelFixture::new();
    std::fs::remove_file(model.0.join("tokenizer.json")).unwrap();
    for subcommand in ["query", "chat"] {
        let output = model
            .local_command(subcommand)
            .arg("Hello")
            .output()
            .unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(!output.status.success());
        assert!(stderr.contains("tokenizer.json"), "{stderr}");
        assert!(!stderr.contains("/health"), "{stderr}");
    }
}

#[test]
fn legacy_model_path_flags_are_rejected() {
    for subcommand in ["query", "chat", "pi", "serve"] {
        let output = Command::new(env!("CARGO_BIN_EXE_ds"))
            .args([subcommand, "--model-dir", "/tmp/not-a-model"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("unexpected argument '--model-dir'")
        );
    }
}

#[test]
fn legacy_environment_override_is_ignored() {
    let model = ModelFixture::new();
    let output = model
        .local_command("query")
        .env("DS_MODEL_DIR", "/nonexistent/legacy/model")
        .arg("Hello")
        .output()
        .unwrap();
    successful_output(output);
}

#[test]
fn invalid_model_entries_fail_before_starting_local_inference() {
    let model = ModelFixture::new();
    let entry = model.0.join(ds_config::DEFAULT_MODEL_DIR);
    std::fs::remove_file(&entry).unwrap();
    for state in ["missing", "broken", "directory", "file"] {
        match state {
            "broken" => std::os::unix::fs::symlink("missing-checkpoint", &entry).unwrap(),
            "directory" => std::fs::create_dir(&entry).unwrap(),
            "file" => std::fs::write(&entry, b"not a model").unwrap(),
            _ => {}
        }
        for subcommand in ["query", "chat", "pi", "serve"] {
            let mut cmd = model.command(subcommand);
            if subcommand != "serve" {
                cmd.arg("--local");
            }
            if matches!(subcommand, "query" | "chat") {
                cmd.arg("Hello");
            }
            let output = cmd.output().unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!output.status.success(), "{state}: {subcommand}");
            assert!(stderr.contains(ds_config::DEFAULT_MODEL_DIR), "{stderr}");
            assert!(stderr.contains("symlink"), "{stderr}");
            if matches!(state, "missing" | "broken") {
                assert!(
                    stderr.contains("hf download deepseek-ai/DeepSeek-V4.1-Flash-1214"),
                    "{stderr}"
                );
                assert!(
                    stderr.contains("./models/deepseek-4.1-flash-1214"),
                    "{stderr}"
                );
            } else {
                assert!(!stderr.contains("hf download"), "{stderr}");
            }
            assert!(!stderr.contains("Loading DeepSeek"), "{stderr}");
        }
        if state == "directory" {
            std::fs::remove_dir(&entry).unwrap();
        } else if state != "missing" {
            std::fs::remove_file(&entry).unwrap();
        }
    }
}

#[test]
fn local_and_url_are_mutually_exclusive() {
    for subcommand in ["query", "chat"] {
        let output = Command::new(env!("CARGO_BIN_EXE_ds"))
            .args([
                subcommand,
                "--local",
                "--url",
                "http://127.0.0.1:8000",
                "Hello",
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("cannot be used with"));
    }
}

/// The exact `host:port` prefix the `ds serve` ready banner prints for a loopback bind.
fn ds_endpoint_prefix() -> &'static str {
    "http://127.0.0.1:"
}

struct MockServer {
    child: std::process::Child,
    port: u16,
}

impl MockServer {
    fn start(model: &ModelFixture) -> Self {
        use std::io::{BufRead, BufReader};
        let mut child = model
            .command("serve")
            .args(["--port", "0"])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the model fixture must be writable and readable");
        let mut reader = BufReader::new(child.stderr.take().expect("the fixture server stderr is piped"));
        let mut line = String::new();
        let port = loop {
            assert_ne!(
                reader
                    .read_line(&mut line)
                    .expect("the fixture server banner must be readable"),
                0,
                "server exited: {line}"
            );
            // The ready banner aligns keys, so match the endpoint by its value, not its padding.
            if let Some((_, endpoint)) = line.trim().split_once(ds_endpoint_prefix()) {
                let digits = endpoint
                    .split('/')
                    .next()
                    .expect("the banner endpoint is `host:port/...`");
                break digits
                    .parse()
                    .expect("the banner endpoint carries a parsable port");
            }
            line.clear();
        };
        Self { child, port }
    }
}

impl Drop for MockServer {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn query_and_chat_reuse_a_healthy_server_without_loading_local_weights() {
    let model = ModelFixture::new();
    let server = MockServer::start(&model);
    // With no tokenizer remaining, any accidental local load will fail.
    std::fs::remove_file(model.0.join("tokenizer.json")).unwrap();
    for subcommand in ["query", "chat"] {
        let output = model
            .command(subcommand)
            .args(["--port", &server.port.to_string(), "Hello"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        assert!(output.status.success(), "{stderr}");
        assert!(stderr.contains("Remote inference"), "{stderr}");
        assert!(
            stderr.contains(&format!("127.0.0.1:{}", server.port)),
            "{stderr}"
        );
        assert!(stdout.contains("COHERENT_PY_OK"), "{stdout}");
        assert!(!stderr.contains("Loading DeepSeek"), "{stderr}");
    }
}

#[test]
fn local_overrides_a_healthy_server_for_query_and_chat() {
    let model = ModelFixture::new();
    let server = MockServer::start(&model);
    for subcommand in ["query", "chat"] {
        let output = model
            .local_command(subcommand)
            .args(["--port", &server.port.to_string(), "Hello"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let (_, stderr) = successful_output(output);
        assert!(
            stderr.contains("In-process inference (--local)"),
            "{stderr}"
        );
        assert!(!stderr.contains("Remote inference"), "{stderr}");
    }
}

#[test]
fn query_and_chat_fall_back_to_in_process_without_a_server() {
    let model = ModelFixture::new();
    for subcommand in ["query", "chat"] {
        let output = model
            .command(subcommand)
            .args(["--port", "0", "Hello"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let (_, stderr) = successful_output(output);
        assert!(stderr.contains("No healthy server"), "{stderr}");
    }
}

fn fake_pi(model: &ModelFixture) -> PathBuf {
    use std::os::unix::fs::PermissionsExt;
    let path = model.0.join("fake-pi.mjs");
    std::fs::write(&path, include_str!("fake_pi.mjs")).expect("the model fixture must be writable and readable");
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o700)).expect("the fake pi binary must be writable and executable");
    path
}

/// Which endpoint shape `ds pi` was asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EndpointKind {
    Remote,
    Local,
}

fn assert_pi_report(model: &ModelFixture, kind: EndpointKind) {
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(model.0.join("pi-report.json")).expect("the pi report is valid JSON with the expected fields")).expect("the pi report is valid JSON with the expected fields");
    let extension = report["extensionPath"].as_str().expect("the pi report is valid JSON with the expected fields");
    assert!(
        !std::path::Path::new(extension).exists(),
        "extension was not cleaned up"
    );
    if kind == EndpointKind::Local {
        let authority = report["baseUrl"]
            .as_str()
            .expect("the pi report carries a `baseUrl`")
            .strip_prefix("http://")
            .expect("the pi provider base URL is an http URL")
            .strip_suffix("/v1")
            .expect("the pi provider base URL is a `/v1` endpoint");
        let address = authority.parse().expect("the server banner carries a parsable endpoint");
        assert!(
            std::net::TcpStream::connect_timeout(&address, std::time::Duration::from_secs(1))
                .is_err(),
            "private bridge survived Pi"
        );
    }
}

#[test]
fn pi_local_owns_an_engine_and_cleans_up_on_success_and_failure() {
    for exit_code in [0, 23] {
        let model = ModelFixture::new();
        let server = MockServer::start(&model);
        let binary = fake_pi(&model);
        let output = model
            .local_command("pi")
            .args(["--port", &server.port.to_string(), "--pi-bin"])
            .arg(binary)
            .args(["--", "--no-session"])
            .env("DS_TEST_PI_REPORT", model.0.join("pi-report.json"))
            .env("DS_TEST_PI_EXIT", exit_code.to_string())
            .output()
            .unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(exit_code), "{stderr}");
        assert!(
            stderr.contains("in-process inference (--local)"),
            "{stderr}"
        );
        assert!(stderr.contains("private, session-only"), "{stderr}");
        assert_pi_report(&model, EndpointKind::Local);
        // The separately running server was not stopped by ds pi --local.
        assert!(std::net::TcpStream::connect(("127.0.0.1", server.port)).is_ok());
    }
}

#[test]
fn pi_reuses_remote_and_does_not_load_a_local_model() {
    let model = ModelFixture::new();
    let server = MockServer::start(&model);
    let binary = fake_pi(&model);
    std::fs::remove_file(model.0.join("tokenizer.json")).unwrap();
    let expected_base = format!("http://127.0.0.1:{}/v1", server.port);
    let output = model
        .command("pi")
        .args(["--port", &server.port.to_string(), "--pi-bin"])
        .arg(binary)
        .args(["--", "--no-session"])
        .env("DS_TEST_PI_REPORT", model.0.join("pi-report.json"))
        .env("DS_TEST_PI_EXPECT_BASE", &expected_base)
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("remote inference (no local model loaded)"),
        "{stderr}"
    );
    assert!(!stderr.contains("Loading DeepSeek"), "{stderr}");
    assert_pi_report(&model, EndpointKind::Remote);
    assert!(std::net::TcpStream::connect(("127.0.0.1", server.port)).is_ok());
}

#[test]
fn pi_falls_back_to_its_own_engine_when_no_server_is_available() {
    let model = ModelFixture::new();
    let binary = fake_pi(&model);
    let output = model
        .command("pi")
        .args(["--port", "0", "--pi-bin"])
        .arg(binary)
        .args(["--", "--no-session"])
        .env("DS_TEST_PI_REPORT", model.0.join("pi-report.json"))
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");
    assert!(
        stderr.contains("no healthy remote server; loading in-process"),
        "{stderr}"
    );
    assert_pi_report(&model, EndpointKind::Local);
}

#[test]
fn exec_reuses_remote_and_injects_openai_envs_and_port() {
    let model = ModelFixture::new();
    let server = MockServer::start(&model);
    // Remove local tokenizer so any accidental local model load would fail immediately.
    std::fs::remove_file(model.0.join("tokenizer.json")).unwrap();
    let output = model
        .command("exec")
        .args([
            "--port",
            &server.port.to_string(),
            "--",
            "sh",
            "-c",
            "printf '%s|%s|%s|%s|%s|%s\n' \"$PORT\" \"$OPENAI_BASE_URL\" \"$OPENAI_API_BASE\" \"$OPENAI_API_KEY\" \"$OPENAI_MODEL\" \"$DS_BASE_URL\"",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");
    let expected_v1 = format!("http://127.0.0.1:{}/v1", server.port);
    let expected_base = format!("http://127.0.0.1:{}", server.port);
    assert_eq!(
        stdout.trim(),
        format!(
            "{}|{expected_v1}|{expected_v1}|ds-local|current|{expected_base}",
            server.port
        )
    );
    assert!(!stderr.contains("Loading DeepSeek"), "{stderr}");
    assert!(std::net::TcpStream::connect(("127.0.0.1", server.port)).is_ok());
}

#[test]
fn exec_self_alias_boots_private_server_passes_port_and_cleans_up() {
    for exit_code in [0, 17] {
        let model = ModelFixture::new();
        let server = MockServer::start(&model);
        let output = model
            .command("exec")
            .args([
                "--self",
                "--port",
                &server.port.to_string(),
                "--",
                "sh",
                "-c",
                &format!(
                    "curl -sf \"http://127.0.0.1:$PORT/health\" >/dev/null && printf '%s|%s\n' \"$PORT\" \"$OPENAI_BASE_URL\" && exit {exit_code}"
                ),
            ])
            .output()
            .unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(output.status.code(), Some(exit_code), "{stderr}");
        let mut parts = stdout.trim().split('|');
        let child_port: u16 = parts
            .next()
            .expect("PORT printed")
            .parse()
            .expect("numeric PORT");
        let base_v1 = parts.next().expect("OPENAI_BASE_URL printed");
        assert_ne!(child_port, server.port, "private --self port must not reuse remote server");
        assert_eq!(base_v1, format!("http://127.0.0.1:{child_port}/v1"));
        // Private bridge must shut down cleanly after the child exits, while remote server stays up.
        assert!(
            std::net::TcpStream::connect_timeout(
                &format!("127.0.0.1:{child_port}").parse().unwrap(),
                std::time::Duration::from_secs(1),
            )
            .is_err(),
            "private ds exec bridge survived child exit"
        );
        assert!(std::net::TcpStream::connect(("127.0.0.1", server.port)).is_ok());
    }
}

#[test]
fn exec_falls_back_to_local_when_no_server_is_available() {
    let model = ModelFixture::new();
    let output = model
        .command("exec")
        .args([
            "--port",
            "0",
            "--model",
            "deepseek-ai/DeepSeek-V4.1-Flash-1214",
            "--",
            "sh",
            "-c",
            "curl -sf \"$OPENAI_BASE_URL/models\" >/dev/null && printf '%s|%s\n' \"$PORT\" \"$OPENAI_MODEL\"",
        ])
        .output()
        .unwrap();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{stderr}");
    let mut parts = stdout.trim().split('|');
    let child_port: u16 = parts.next().unwrap().parse().unwrap();
    assert_ne!(child_port, 0);
    assert_eq!(
        parts.next().unwrap(),
        "deepseek-ai/DeepSeek-V4.1-Flash-1214"
    );
}

#[test]
fn serve_detects_already_running_and_suggests_reload() {
    let model = ModelFixture::new();
    let server = MockServer::start(&model);
    let output = model
        .command("serve")
        .args(["--port", &server.port.to_string()])
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(!output.status.success(), "duplicate ds serve must fail fast");
    assert!(
        stderr.contains("already running"),
        "expected already-running message, got: {stderr}"
    );
    assert!(
        stderr.contains("ds serve --reload"),
        "expected reload hint, got: {stderr}"
    );
    // Original server must still be healthy.
    assert!(std::net::TcpStream::connect(("127.0.0.1", server.port)).is_ok());
}

#[test]
fn serve_reload_reexecs_running_server_via_sighup() {
    let model = ModelFixture::new();
    let server = MockServer::start(&model);
    let pid_file = std::env::temp_dir().join(format!("ds-serve-{}.pid", server.port));
    // The child writes the pid file while its ready banner streams, so wait for it instead of
    // assuming the write is already visible.
    let mut waited_ms = 0u64;
    while !pid_file.exists() && waited_ms < 2_000 {
        std::thread::sleep(std::time::Duration::from_millis(10));
        waited_ms += 10;
    }
    let before: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pid_file).expect("pid file written"))
            .unwrap();
    let before_pid = before["pid"].as_u64().unwrap();
    let before_ts: u128 = before["started_ns"].as_str().unwrap().parse().unwrap();

    let output = model
        .command("serve")
        .args(["--reload", "--port", &server.port.to_string()])
        .output()
        .unwrap();
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "ds serve --reload failed: {stderr}");
    assert!(
        stderr.contains("Reloaded ds serve"),
        "expected Reloaded message, got: {stderr}"
    );

    let after: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&pid_file).expect("pid file refreshed"))
            .unwrap();
    let after_pid = after["pid"].as_u64().unwrap();
    let after_ts: u128 = after["started_ns"].as_str().unwrap().parse().unwrap();
    assert_eq!(after_pid, before_pid, "SIGHUP reload must preserve PID in-place");
    assert!(after_ts > before_ts, "reloaded server must record newer started_ns");
    assert!(std::net::TcpStream::connect(("127.0.0.1", server.port)).is_ok());
}
