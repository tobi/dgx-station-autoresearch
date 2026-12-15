//! `ds` — DeepSeek-V4.1-Flash-1214 CLI for NVIDIA DGX Station GB300.
//!
//! Subcommands:
//! - `ds serve`               Start the `OpenAI` Responses API HTTP/SSE server (default port 8002, `-p/--port`)
//! - `ds exec -- <cmd...>`    Run a command with `PORT` and `OPENAI_*` pointing at :8002 or a private `--local`/`--self` server
//! - `ds pi [-- <pi-args>]`   Launch Pi via the same session bridge (reuses :8002 or `--local`/`--self`)
//! - `ds query "text"`        Stream a query; reuse localhost:8002 or load in-process (`--local`/`--self` to force)
//! - `ds chat ["first"]`      Interactive chat; reuse localhost:8002 or load once in-process (`--local`/`--self` to force)

mod cache;
mod nums;
mod ui;

use std::io::{self, BufRead, BufReader, IsTerminal, Write};
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};
use cache::{CacheTracker, CacheUsage};
use clap::{Parser, Subcommand, ValueEnum};
use ds_arena::{ArenaPool, BumpArena};
use ds_engine::{
    EngineHandle, EngineMetrics, EngineMode, GenerationRequest, RequestStats, StreamEvent,
};
use ds_frontend::{
    DeepSeekTokenizer, DeepSeekV41OutputParser, ParsedEvent, ResponseInputItem,
    Thinking,
    ResponseMessageContent, ResponsesInput, ResponsesReasoning, ResponsesRequest,
    render_deepseek_v41_prompt,
};
use ds_server::{
    AppState, DEFAULT_MONOIO_WORKERS, MonoioServerHandle, preflight_bind_addr, spawn_monoio_server,
};
use ratatui::style::Color;
use serde_json::{Value, json};
use ui::{
    ServeStatsPanel, StartupSequence, StreamPrinter, print_chat_prompt, print_inline_banner,
};

#[cfg(unix)]
mod unix_signals {
    use std::sync::atomic::{AtomicBool, Ordering};

    pub(crate) static SHUTDOWN: AtomicBool = AtomicBool::new(false);
    pub(crate) static RELOAD: AtomicBool = AtomicBool::new(false);
    pub(crate) static TRACE_TOGGLE: AtomicBool = AtomicBool::new(false);

    extern "C" fn handle_shutdown(_sig: libc::c_int) {
        SHUTDOWN.store(true, Ordering::SeqCst);
    }
    extern "C" fn handle_reload(_sig: libc::c_int) {
        RELOAD.store(true, Ordering::SeqCst);
        SHUTDOWN.store(true, Ordering::SeqCst);
    }
    extern "C" fn handle_trace(_sig: libc::c_int) {
        TRACE_TOGGLE.store(true, Ordering::SeqCst);
    }

    pub(crate) fn install_serve_handlers() {
        SHUTDOWN.store(false, Ordering::SeqCst);
        RELOAD.store(false, Ordering::SeqCst);
        TRACE_TOGGLE.store(false, Ordering::SeqCst);
        register(libc::SIGINT, handle_shutdown);
        register(libc::SIGTERM, handle_shutdown);
        register(libc::SIGHUP, handle_reload);
        register(libc::SIGUSR1, handle_trace);
    }

    pub(crate) fn ignore_sigint_for_child() {
        // SAFETY: restoring/ignoring one signumber only touches this process's disposition and
        // keeps it consistent with the runtime: the child must outlive the parent's Ctrl+C so its own signals are handled.
        unsafe {
            libc::signal(libc::SIGINT, libc::SIG_IGN);
        }
    }

    pub(crate) fn restore_default_sigint() {
        // SAFETY: restoring/ignoring one signumber only touches this process's disposition and
        // keeps it consistent with the runtime: the CLI must react to Ctrl+C again once the child has exited.
        unsafe {
            libc::signal(libc::SIGINT, libc::SIG_DFL);
        }
    }

    /// Instal `handeler` for `sig`, keeping each `libc::signal` call in its own unsafe block.
    ///
    /// # Panics
    ///
    /// Panics never: the helper only registrates a handler and discards `libc::signal`'s return.
    #[expect(
        clippy::as_conversions,
        reason = "a plain `extern \"C\" fn(c_int)` has the C signial-handler adress shape; both casts stay in this one audited place"
    )]
    fn register(sig: libc::c_int, handeler: extern "C" fn(libc::c_int)) {
        let dispostion = handeler as *const () as libc::sighandler_t;
        // SAFETY: the handler is a plain `extern "C" fn(c_int)` returning nothing, the only shape
        // `libc::signal` accepts; the process-wide disposition is set once at startup.
        unsafe {
            libc::signal(sig, dispostion);
        }
    }
}

const DEFAULT_PORT: u16 = 8002;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EngineArg {
    Gb300,
    Probe,
    Mock,
}

impl From<EngineArg> for EngineMode {
    fn from(a: EngineArg) -> Self {
        match a {
            EngineArg::Gb300 => EngineMode::Gb300Full,
            EngineArg::Probe => EngineMode::Gb300Probe,
            EngineArg::Mock => EngineMode::Mock,
        }
    }
}

#[derive(Debug, Parser)]
#[command(
    name = "ds",
    about = "DeepSeek-V4.1-Flash-1214 inference CLI (NVIDIA DGX Station GB300 SM103)",
    version
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Start the `OpenAI` Responses API HTTP/SSE protocol server.
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long, default_value_t = 6)]
        max_num_seqs: usize,
        /// Reload an already-running `ds serve` on this port (or start fresh if none is running).
        #[arg(long, default_value_t = false)]
        reload: bool,
        /// Toggle live SIGUSR1 trace capture (`requests.jsonl` + `steps.jsonl` + `summary.md`) on a running `ds serve`.
        #[arg(long, default_value_t = false)]
        trace: bool,
        /// Fail startup immediately (exit non-zero) if any hardware, HBM, `DSpark`, or prefill degradation is detected.
        #[arg(long, default_value_t = false)]
        strict: bool,
    },

    /// Lifetime usage ledger: backfill from logs or print the aggregate behind `/pi-stats`.
    Usage {
        #[command(subcommand)]
        action: UsageAction,
    },

    /// Inspect live server health, GB300 HBM/NUMA placement, and any active performance degradations.
    Status {
        /// Host of the server to inspect.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port of the server to inspect.
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Explicit server base URL (e.g. <http://127.0.0.1:8002>).
        #[arg(long)]
        url: Option<String>,
        /// Emit machine-readable JSON instead of the formatted status report.
        #[arg(long, default_value_t = false)]
        json: bool,
    },

    /// Run any command with `PORT` and `OPENAI_*` envs pointing at :8002 (or a private `--local`/`--self` server).
    Exec {
        /// Host of an existing server to reuse.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port of an existing server to reuse (0 = always load in-process on an ephemeral port).
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Always boot a private session-only server instead of reusing an existing server.
        #[arg(long, alias = "self", alias = "new-server", default_value_t = false)]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long, default_value_t = 6)]
        max_num_seqs: usize,
        /// Default `OPENAI_MODEL` advertised to the child process.
        #[arg(long, default_value = "current")]
        model: String,
        /// Command and arguments to execute (use `--` before command flags if needed).
        #[arg(required = true, trailing_var_arg = true, allow_hyphen_values = true)]
        command: Vec<String>,
    },

    /// Launch Pi using localhost:8002 if available, or an in-process engine (--local/--self to force).
    Pi {
        /// Host of an existing server to reuse.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        /// Port of an existing server to reuse (0 = always load in-process).
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Always load the model in-process, even if a server is running.
        #[arg(long, alias = "self", alias = "new-server", default_value_t = false)]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        #[arg(long, default_value_t = 6)]
        max_num_seqs: usize,
        /// Model ID served by `/v1/models` to select in `pi`.
        #[arg(long, default_value = "current")]
        model: String,
        /// Path or binary name of the `pi` CLI.
        #[arg(long, env = "DS_PI_BIN", default_value = "pi")]
        pi_bin: String,
        /// Extra arguments passed directly through to `pi` (use `--` before flags like `-p`).
        #[arg(last = true)]
        pi_args: Vec<String>,
    },

    /// Stream a query using localhost:8002 if available, or load in-process (--local/--self to force).
    Query {
        /// Prompt text (multiple words allowed without extra quoting).
        #[arg(required = true)]
        text: Vec<String>,
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Explicit server base URL (e.g. <http://127.0.0.1:8001>).
        #[arg(long)]
        url: Option<String>,
        /// Force running the engine locally in-process instead of connecting to a server.
        #[arg(long, alias = "self", default_value_t = false, conflicts_with = "url")]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        /// Max output tokens (default: all remaining context; the KV window is the only limit).
        #[arg(short = 'm', long)]
        max_tokens: Option<usize>,
        #[arg(short = 't', long, default_value_t = 0.0)]
        temperature: f32,
        /// Disable `<think>` reasoning mode in prompt template.
        #[arg(long, default_value_t = false)]
        no_think: bool,
        /// Hide `<think>` output while still allowing reasoning.
        #[arg(long, default_value_t = false)]
        hide_think: bool,
        #[arg(long)]
        system: Option<String>,
    },

    /// Chat using localhost:8002 if available, or load once in-process (--local/--self to force).
    Chat {
        /// Optional initial message to send immediately.
        first_query: Vec<String>,
        #[arg(short = 'p', long, default_value_t = DEFAULT_PORT)]
        port: u16,
        /// Explicit server base URL (e.g. <http://127.0.0.1:8001>).
        #[arg(long)]
        url: Option<String>,
        /// Force running the engine locally in-process instead of connecting to a server.
        #[arg(long, alias = "self", default_value_t = false, conflicts_with = "url")]
        local: bool,
        #[arg(long, value_enum, default_value_t = EngineArg::Gb300)]
        engine: EngineArg,
        /// Max output tokens (default: all remaining context; the KV window is the only limit).
        #[arg(short = 'm', long)]
        max_tokens: Option<usize>,
        #[arg(short = 't', long, default_value_t = 0.2)]
        temperature: f32,
        #[arg(long, default_value_t = false)]
        no_think: bool,
        #[arg(long, default_value_t = false)]
        hide_think: bool,
        #[arg(long)]
        system: Option<String>,
    },
}

enum Backend {
    Remote {
        base_url: String,
        agent: ureq::Agent,
    },
    Local {
        engine: EngineHandle,
        tokenizer: DeepSeekTokenizer,
        arena: BumpArena,
    },
}

#[derive(Debug, Clone)]
struct ChatTurn {
    role: &'static str,
    text: String,
}

struct TurnResult {
    answer: String,
    cache: Option<CacheUsage>,
}

fn main() -> Result<()> {
    match Cli::parse().command {
        comand @ Command::Serve { .. } => dispatch_serve(comand),
        comand @ Command::Status { .. } => dispatch_status(comand),
        Command::Usage { action } => dispatch_usage(action),
        comand @ Command::Exec { .. } => dispatch_exec(comand),
        comand @ Command::Pi { .. } => dispatch_pi(comand),
        comand @ Command::Query { .. } => dispatch_query(comand),
        comand @ Command::Chat { .. } => dispatch_chat(comand),
    }
}

/// Install the `tracing` subscriber when `RUST_LOG` is set or when stderr is not a TTY
/// (e.g. systemd/journald or redirected logs, where the interactive TUI panels are disabled).
///
/// Writes to stderr with ANSI disabled on non-TTY so journald/log files stay clean and stdout
/// stays reserved for CLI output.
fn init_tracing() {
    let rust_log_set = std::env::var_os("RUST_LOG").is_some();
    let is_tty = io::stderr().is_terminal();
    if !rust_log_set && is_tty {
        return;
    }
    let filter = if rust_log_set {
        tracing_subscriber::EnvFilter::from_default_env()
    } else {
        tracing_subscriber::EnvFilter::new("info")
    };
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(io::stderr)
        .with_ansi(is_tty)
        .with_target(true)
        .try_init();
}

/// `ds serve`: destructure the parsedy payload and hand it to the server entry point.
fn dispatch_serve(comand: Command) -> Result<()> {
    let Command::Serve {
        host,
        port,
        engine,
        max_num_seqs,
        reload,
        trace,
        strict,
    } = comand
    else {
        return Err(anyhow::anyhow!("dispatch_serve received a non-serve command"));
    };
    init_tracing();
    cmd_serve(
        &host,
        port,
        engine,
        max_num_seqs,
        if reload {
            ReloadIntent::Reload
        } else {
            ReloadIntent::KeapExisting
        },
        if trace {
            TraceIntent::Toggled
        } else {
            TraceIntent::Serve
        },
        if strict {
            StrictBoot::FailOnDegraded
        } else {
            StrictBoot::WarnOnDegraded
        },
    )
}

/// `ds usage` actions.
#[derive(Debug, Subcommand)]
enum UsageAction {
    /// Append historic `request completed` log lines from stdin, e.g.
    /// `journalctl --user -u ds-serve -o cat --no-pager | ds usage import-journal`.
    /// Idempotent; skips anything already recorded live.
    ImportJournal {
        /// Ledger file (default: `$DS_USAGE_LEDGER` or `~/.local/state/ds/usage.jsonl`).
        #[arg(long)]
        ledger: Option<PathBuf>,
        /// Model name stored on imported records.
        #[arg(long, default_value = "deepseek-ai/DeepSeek-V4.1-Flash-1017")]
        model: String,
    },
    /// Print the lifetime aggregate JSON (same payload as `GET /pi-stats`).
    Show {
        /// Ledger file (default: `$DS_USAGE_LEDGER` or `~/.local/state/ds/usage.jsonl`).
        #[arg(long)]
        ledger: Option<PathBuf>,
    },
}

fn usage_ledger_path(ledger: Option<PathBuf>) -> Result<PathBuf> {
    ledger
        .or_else(ds_server::usage::UsageLedger::default_path)
        .ok_or_else(|| anyhow::anyhow!("usage ledger disabled (DS_USAGE_LEDGER=off) and no --ledger given"))
}

/// `ds usage`: journal backfill and aggregate inspection.
fn dispatch_usage(action: UsageAction) -> Result<()> {
    let mut out = std::io::stdout().lock();
    match action {
        UsageAction::ImportJournal { ledger, model } => {
            let path = usage_ledger_path(ledger)?;
            let report = ds_server::usage::import_journal(std::io::stdin().lock(), &path, &model)?;
            writeln!(out, "{}", json!({"ledger": path.display().to_string(), "report": report}))?;
        }
        UsageAction::Show { ledger } => {
            let path = usage_ledger_path(ledger)?;
            let ledger = ds_server::usage::UsageLedger::open(&path)?;
            writeln!(out, "{}", serde_json::to_string_pretty(&ledger.snapshot())?)?;
        }
    }
    Ok(())
}

/// Whether `ds serve` should fail fast when boot-time degradations are detected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrictBoot {
    /// Emit loud warnings on stderr/tracing and continue serving.
    WarnOnDegraded,
    /// Shut down and return an error before serving if any degradation is active.
    FailOnDegraded,
}

/// Output format for `ds status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatusFormat {
    /// Human-readable colorized status banner.
    Human,
    /// Pretty-printed JSON report for scripts.
    Json,
}

/// `ds status`: inspect a live server's `/health` payload and local GB300 NUMA/HBM hygiene.
fn dispatch_status(comand: Command) -> Result<()> {
    let Command::Status {
        host,
        port,
        url,
        json,
    } = comand
    else {
        return Err(anyhow::anyhow!("dispatch_status received a non-status command"));
    };
    cmd_status(
        &host,
        port,
        url.as_deref(),
        if json {
            StatusFormat::Json
        } else {
            StatusFormat::Human
        },
    )
}

/// `ds exec`: destructure the parsedy payload and run the requested child.
fn dispatch_exec(comand: Command) -> Result<()> {
    let Command::Exec {
        host,
        port,
        local,
        engine,
        max_num_seqs,
        model,
        command,
    } = comand
    else {
        return Err(anyhow::anyhow!("dispatch_exec received a non-exec command"));
    };
    init_tracing();
    let spec = SessionSpec {
        caller_label: "exec",
        host: &host,
        port,
        local: local_policy(local),
        mode: engine.into(),
        max_num_seqs,
        model: &model,
        banner: Bannner::Hidden,
    };
    cmd_exec(&spec, &command)
}

/// `ds pi`: destructure the parsedy payload and launch Pi on the session endpoint.
fn dispatch_pi(comand: Command) -> Result<()> {
    let Command::Pi {
        host,
        port,
        local,
        engine,
        max_num_seqs,
        model,
        pi_bin,
        pi_args,
    } = comand
    else {
        return Err(anyhow::anyhow!("dispatch_pi received a non-pi command"));
    };
    init_tracing();
    let spec = SessionSpec {
        caller_label: "pi",
        host: &host,
        port,
        local: local_policy(local),
        mode: engine.into(),
        max_num_seqs,
        model: &model,
        banner: Bannner::Shown,
    };
    cmd_pi(&spec, &pi_bin, &pi_args)
}

/// `ds query`: destructure the parsedy payload and stream one turn.
fn dispatch_query(comand: Command) -> Result<()> {
    let Command::Query {
        text,
        port,
        url,
        local,
        engine,
        max_tokens,
        temperature,
        no_think,
        hide_think,
        system,
    } = comand
    else {
        return Err(anyhow::anyhow!("dispatch_query received a non-query command"));
    };
    cmd_query(
        &text,
        port,
        url.as_deref(),
        local_policy(local),
        engine.into(),
        cli_turn_options(
            system.as_deref(),
            max_tokens,
            temperature,
            if no_think {
                ReasoninsgMode::Disabed
            } else {
                ReasoninsgMode::Enabled
            },
            if hide_think {
                RailHiding::Hide
            } else {
                RailHiding::Show
            },
        ),
    )
}

/// `ds chat`: destructure the parsedy payload and run the interactive session.
fn dispatch_chat(comand: Command) -> Result<()> {
    let Command::Chat {
        first_query,
        port,
        url,
        local,
        engine,
        max_tokens,
        temperature,
        no_think,
        hide_think,
        system,
    } = comand
    else {
        return Err(anyhow::anyhow!("dispatch_chat received a non-chat command"));
    };
    cmd_chat(
        &first_query,
        port,
        url.as_deref(),
        local_policy(local),
        engine.into(),
        cli_turn_options(
            system.as_deref(),
            max_tokens,
            temperature,
            if no_think {
                ReasoninsgMode::Disabed
            } else {
                ReasoninsgMode::Enabled
            },
            if hide_think {
                RailHiding::Hide
            } else {
                RailHiding::Show
            },
        ),
    )
}

/// Widen the CLI's `--local`/`--self` flag into the session-local policy.
///
/// `clap` models the presence-only flag as a `bool`, so the bool stops exactly here: every caller
/// above already passes the flag through and every consumer below takes `LocalPolicy`.
#[expect(
    clippy::fn_params_excessive_bools,
    reason = "clap hands the presence-only `--local` flag over as a bool; it becomes `LocalPolicy` right here"
)]
fn local_policy(force_local: bool) -> LocalPolicy {
    if force_local {
        LocalPolicy::ForceLocal
    } else {
        LocalPolicy::ReuseRemote
    }
}

/// Build the turn options from an already-resolved flag pair set.
fn cli_turn_options(
    system: Option<&str>,
    max_tokens: Option<usize>,
    temperature: f32,
    reasoninsg: ReasoninsgMode,
    hiting: RailHiding,
) -> TurnOptions<'_> {
    TurnOptions::new(system, max_tokens, temperature, reasoninsg, hiting)
}

/// One-shot `ds query`: reuse a healthy server or load in-process, then stream one turn.
fn cmd_query(
    text: &[String],
    port: u16,
    url: Option<&str>,
    local: LocalPolicy,
    mode: EngineMode,
    opts: TurnOptions<'_>,
) -> Result<()> {
    let prompt = text.join(" ");
    let mut backend = connect_or_boot(url, port, local, mode)?;
    let turns = vec![ChatTurn {
        role: "user",
        text: prompt,
    }];
    let _ = run_turn(&mut backend, &turns, &opts)?;
    Ok(())
}

/// Interactive `ds chat`: reuse a healthy server or load once, then read turns off stdin.
fn cmd_chat(
    first_query: &[String],
    port: u16,
    url: Option<&str>,
    local: LocalPolicy,
    mode: EngineMode,
    mut opts: TurnOptions<'_>,
) -> Result<()> {
    let mut backend = connect_or_boot(url, port, local, mode)?;
    let target = match &backend {
        Backend::Remote { base_url, .. } => format!("remote · {base_url}"),
        Backend::Local { engine, .. } => format!("in-process · {:?}", engine.mode()),
    };

    print_inline_banner(
        "DeepSeek-V4.1-Flash Chat",
        &[
            ("Backend".into(), target),
            (
                "Controls".into(),
                "/think (toggle)  /clear (history)  /cache (stats)  /quit or Ctrl-D".into(),
            ),
        ],
        Color::Cyan,
    );

    let mut cache_tracker = CacheTracker::default();
    let mut history: Vec<ChatTurn> = Vec::new();
    if !first_query.is_empty() {
        history.push(ChatTurn {
            role: "user",
            text: first_query.join(" "),
        });
        let reply = run_turn(&mut backend, &history, &opts)?;
        cache_tracker.record(reply.cache);
        push_answer(&mut history, reply.answer);
    }

    let stdin = io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print_chat_prompt();
        let Some(line_res) = lines.next() else {
            let _ = writeln!(io::stdout());
            break;
        };
        let line = line_res?;
        match ChashDirective::parse(line.trim()) {
            Some(ChashDirective::Quit) => break,
            Some(ChashDirective::Clear) => {
                history.clear();
                let _ = writeln!(io::stderr(), "  ↺ conversation cleared");
                continue;
            }
            Some(ChashDirective::Cache) => {
                let _ = writeln!(io::stderr(), "  {}", cache_tracker.summary());
                continue;
            }
            Some(ChashDirective::ToggledThinking) => {
                opts.toggl_thinking();
                let _ = writeln!(
                    io::stderr(),
                    "  ◆ thinking mode: {}",
                    if opts.reasoninsg.enabled() {
                        "on"
                    } else {
                        "off"
                    }
                );
                continue;
            }
            Some(ChashDirective::Blank) => continue,
            None => {}
        }

        history.push(ChatTurn {
            role: "user",
            text: line.trim().to_string(),
        });
        match run_turn(&mut backend, &history, &opts) {
            Ok(reply) => {
                cache_tracker.record(reply.cache);
                push_answer(&mut history, reply.answer);
            }
            Err(e) => {
                history.pop();
                let _ = writeln!(io::stderr(), "\n✗ error: {e}");
            }
        }
    }
    let _ = writeln!(io::stderr(), "  {}", cache_tracker.summary());
    Ok(())
}

/// Keep the assistant reply as history context only when the model actually answered.
fn push_answer(history: &mut Vec<ChatTurn>, answer: String) {
    if !answer.is_empty() {
        history.push(ChatTurn {
            role: "assistant",
            text: answer,
        });
    }
}

/// A `/slash` directive typed at the `ds chat` promp, or `None` for ordinary text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChashDirective {
    Blank,
    Quit,
    Clear,
    Cache,
    ToggledThinking,
}

impl ChashDirective {
    /// Classify one trimmed input line; ordinary promp text is `None`.
    fn parse(trimmed: &str) -> Option<Self> {
        match trimmed {
            "" => Some(Self::Blank),
            "/quit" | "/exit" | ":q" => Some(Self::Quit),
            "/clear" | "/reset" => Some(Self::Clear),
            "/cache" => Some(Self::Cache),
            "/think" => Some(Self::ToggledThinking),
            _ => None,
        }
    }
}

/// Whether `ds serve` may replace an already-running server on the same port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReloadIntent {
    /// Leave a healthy server untouched and refuse to double-serve the port.
    KeapExisting,
    /// Reload or replace the running server before serving.
    Reload,
}

/// Whether this `ds serve` invocation toggles live trace capture instead of serving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraceIntent {
    Serve,
    Toggled,
}

/// Whether `reasoning` is requested for a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoninsgMode {
    Enabled,
    Disabed,
}

impl ReasoninsgMode {
    fn enabled(self) -> bool {
        matches!(self, Self::Enabled)
    }

    /// Flip the `/think` toggle.
    fn toggled(self) -> Self {
        if self == Self::Enabled {
            Self::Disabed
        } else {
            Self::Enabled
        }
    }
}

/// Whether a requested `reasoning` rail is rendered at all (`--hide-think`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RailHiding {
    Hide,
    Show,
}

impl RailHiding {
    fn hides(self) -> bool {
        matches!(self, Self::Hide)
    }
}

/// Sampling, promp, and renderer options shared by `ds query` and `ds chat`.
#[derive(Debug, Clone, Copy)]
struct TurnOptions<'a> {
    system: Option<&'a str>,
    max_tokens: Option<usize>,
    temperature: f32,
    reasoninsg: ReasoninsgMode,
    hiting: RailHiding,
    visibility: ui::printer_fsm::ThinkingVisibility,
}

impl<'a> TurnOptions<'a> {
    fn new(
        system: Option<&'a str>,
        max_tokens: Option<usize>,
        temperature: f32,
        reasoninsg: ReasoninsgMode,
        hiting: RailHiding,
    ) -> Self {
        let mut opts = Self {
            system,
            max_tokens,
            temperature,
            reasoninsg,
            hiting,
            visibility: ui::printer_fsm::ThinkingVisibility::Hidden,
        };
        opts.visibility = opts.rail_visibility();
        opts
    }

    /// Which rail visibility the current `reasoning` + hide choice implies.
    fn rail_visibility(self) -> ui::printer_fsm::ThinkingVisibility {
        if self.reasoninsg == ReasoninsgMode::Enabled && !self.hiting.hides() {
            ui::printer_fsm::ThinkingVisibility::Shown
        } else {
            ui::printer_fsm::ThinkingVisibility::Hidden
        }
    }

    /// `/think` flip: the rail reappears only when it is both requested and not hidden.
    fn toggl_thinking(&mut self) {
        self.reasoninsg = self.reasoninsg.toggled();
        self.visibility = self.rail_visibility();
    }
}

/// A locally booted engine + `OpenAI` router pair plus the boot time and stats stream that the
/// `ds serve` live panel consumes.
struct LocalServer {
    server: MonoioServerHandle,
    bound: SocketAddr,
    stats_rx: flume::Receiver<RequestStats>,
    metrics: Arc<EngineMetrics>,
}

fn boot_local_server(
    title: &str,
    host: &str,
    port: u16,
    mode: EngineMode,
    max_num_seqs: usize,
    monoio_workers: usize,
) -> Result<LocalServer> {
    if mode != EngineMode::Mock
        && let Err(e) = ds_cuda::bind_cpu_allocations_to_grace_node0()
    {
        tracing::warn!(
            error = %e,
            "Failed to bind process CPU allocations to Grace NUMA Node 0; HBM3e spill protection degraded"
        );
    }
    let model_dir = ds_config::require_model_dir()?;
    // Pre-bind the listening port BEFORE loading 475 GiB of model weights so port conflicts
    // (e.g., Address already in use) fail in <1ms instead of after boot.
    let addr: SocketAddr = format!("{host}:{port}").parse()?;
    let (preflight_listener, bound_addr) = preflight_bind_addr(addr)?;

    let startup = StartupSequence::start(
        title,
        format!(
            "DGX Station GB300 SM103 · mode={mode:?} · port={}",
            bound_addr.port()
        ),
    );

    startup.phase("Loading DeepSeek-V4.1 tokenizer (129,280 vocab)");
    let tokenizer = match DeepSeekTokenizer::from_model_dir(&model_dir) {
        Ok(t) => t,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };

    let engine = match EngineHandle::spawn_with_progress(
        mode,
        &model_dir,
        max_num_seqs,
        Some(tokenizer.clone()),
        |phase| startup.phase(phase),
    ) {
        Ok(e) => e,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };
    let stats_rx = engine.subscribe_stats();
    let metrics = engine.metrics();

    startup.phase(format!(
        "Starting OpenAI API router (Monoio io_uring ×{monoio_workers}) on http://{bound_addr}"
    ));
    let usage = ds_server::usage::attach_default(&engine);
    let arenas = ArenaPool::new(4 * 1024 * 1024, max_num_seqs.min(32), 64);
    let state = Arc::new(AppState {
        engine,
        tokenizer,
        arenas,
        served_models: vec![
            "current".to_string(),
            "deepseek-ai/DeepSeek-V4.1-Flash-1214".to_string(),
        ],
        usage,
    });
    // Release preflight probe socket and bind Monoio `SO_REUSEPORT` `io_uring` listeners.
    drop(preflight_listener);
    let server = match spawn_monoio_server(bound_addr, &state, monoio_workers) {
        Ok(s) => s,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };
    let final_addr = server.local_addr();
    let _total_s = startup.finish(Some(&format!("Ready on http://{final_addr}/v1")));
    Ok(LocalServer {
        server,
        bound: final_addr,
        stats_rx,
        metrics,
    })
}

#[derive(Debug, Clone)]
struct RunningServeInfo {
    pid: u32,
    reload_sighup: bool,
    started_ns: u128,
}

fn serve_pid_file(port: u16) -> PathBuf {
    std::env::temp_dir().join(format!("ds-serve-{port}.pid"))
}

struct PidFileGuard {
    path: PathBuf,
    pid: u32,
    started_ns: u128,
}

impl PidFileGuard {
    fn write(host: &str, port: u16) -> Self {
        let path = serve_pid_file(port);
        let pid = std::process::id();
        let started_ns = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let body = json!({
            "pid": pid,
            "port": port,
            "host": host,
            "reload_sighup": true,
            "started_ns": started_ns.to_string(),
        });
        if let Err(e) = std::fs::write(&path, body.to_string()) {
            // `ds serve --reload` would otherwise silently lose the running-server discovery hint.
            let _ = writeln!(
                io::stderr(),
                "warning: could not write the serve pid file {}: {e}",
                path.display()
            );
        }
        Self {
            path,
            pid,
            started_ns,
        }
    }
}

impl Drop for PidFileGuard {
    fn drop(&mut self) {
        if let Ok(raw) = std::fs::read_to_string(&self.path)
            && let Ok(v) = serde_json::from_str::<Value>(&raw) {
                let same_pid = v.get("pid").and_then(Value::as_u64) == Some(u64::from(self.pid));
                let same_ts = v
                    .get("started_ns")
                    .and_then(Value::as_str)
                    .and_then(|s| s.parse::<u128>().ok())
                    == Some(self.started_ns);
                if same_pid && same_ts {
                    let _ = std::fs::remove_file(&self.path);
                }
            }
    }
}

fn read_pid_file_info(port: u16) -> Option<RunningServeInfo> {
    let raw = std::fs::read_to_string(serve_pid_file(port)).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    let pid = nums::pid_u32(v.get("pid")?.as_u64()?)?;
    if pid == std::process::id() || !is_live_ds_serve_pid(pid, None) {
        return None;
    }
    let reload_sighup = v
        .get("reload_sighup")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let started_ns = v
        .get("started_ns")
        .and_then(Value::as_str)
        .and_then(|s| s.parse::<u128>().ok())
        .unwrap_or(0);
    Some(RunningServeInfo {
        pid,
        reload_sighup,
        started_ns,
    })
}

fn proc_cmdline(pid: u32) -> Option<Vec<String>> {
    let bytes = std::fs::read(format!("/proc/{pid}/cmdline")).ok()?;
    if bytes.is_empty() {
        return None;
    }
    let parts: Vec<String> = bytes
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect();
    if parts.is_empty() { None } else { Some(parts) }
}

fn is_live_ds_serve_pid(pid: u32, expected_port: Option<u16>) -> bool {
    let Some(argv) = proc_cmdline(pid) else {
        return false;
    };
    let bin_name = std::path::Path::new(&argv[0])
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    if bin_name != "ds" {
        return false;
    }
    let has_serve = argv.get(1).is_some_and(|a| a == "serve");
    if !has_serve {
        return false;
    }
    let Some(want_port) = expected_port else {
        return true;
    };
    let mut parsed_port: u16 = DEFAULT_PORT;
    let mut i = 2;
    while i < argv.len() {
        if (argv[i] == "-p" || argv[i] == "--port") && i + 1 < argv.len() {
            if let Ok(p) = argv[i + 1].parse::<u16>() {
                parsed_port = p;
            }
            i += 2;
            continue;
        }
        if let Some(rest) = argv[i].strip_prefix("--port=")
            && let Ok(p) = rest.parse::<u16>() {
                parsed_port = p;
            }
        i += 1;
    }
    parsed_port == want_port
}

fn is_ds_serve_healthy(connect_host: &str, port: u16) -> bool {
    let agent = ureq::AgentBuilder::new()
        .timeout(Duration::from_millis(500))
        .build();
    let Ok(resp) = agent
        .get(&format!("http://{connect_host}:{port}/health"))
        .call()
    else {
        return false;
    };
    if resp.status() != 200 {
        return false;
    }
    resp.into_json::<Value>()
        .is_ok_and(|v| v.get("engine_mode").is_some() && v.get("model").is_some())
}

fn find_running_ds_serve(connect_host: &str, port: u16) -> Option<RunningServeInfo> {
    if port == 0 {
        return None;
    }
    if let Some(info) = read_pid_file_info(port) {
        return Some(info);
    }
    if !is_ds_serve_healthy(connect_host, port) {
        return None;
    }
    let self_pid = std::process::id();
    let entries = std::fs::read_dir("/proc").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Ok(pid) = name.to_string_lossy().parse::<u32>() else {
            continue;
        };
        if pid != self_pid && is_live_ds_serve_pid(pid, Some(port)) {
            return Some(RunningServeInfo {
                pid,
                reload_sighup: false,
                started_ns: 0,
            });
        }
    }
    None
}

fn send_signal(pid: u32, sig: &str) -> Result<()> {
    let status = std::process::Command::new("kill")
        .arg(format!("-{sig}"))
        .arg(pid.to_string())
        .status()
        .with_context(|| format!("failed to invoke `kill -{sig} {pid}`"))?;
    if !status.success() {
        bail!("failed to send SIG{sig} to ds serve pid {pid}");
    }
    Ok(())
}

fn resolve_fresh_exe_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        let s = exe.to_string_lossy();
        if let Some(stripped) = s.strip_suffix(" (deleted)") {
            let candidate = PathBuf::from(stripped);
            if candidate.exists() {
                return candidate;
            }
        }
        return exe;
    }
    PathBuf::from("ds")
}

fn engine_arg_str(a: EngineArg) -> &'static str {
    match a {
        EngineArg::Gb300 => "gb300",
        EngineArg::Probe => "probe",
        EngineArg::Mock => "mock",
    }
}

fn cmd_serve(
    host: &str,
    port: u16,
    engine_arg: EngineArg,
    max_num_seqs: usize,
    reload: ReloadIntent,
    trace: TraceIntent,
    strict: StrictBoot,
) -> Result<()> {
    let mode: EngineMode = engine_arg.into();
    let connect_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    };

    if trace == TraceIntent::Toggled {
        return toggle_trace_capture(connect_host, port);
    }
    if reload == ReloadIntent::KeapExisting {
        let _ = ds_config::require_model_dir()?;
    }
    if port != 0 && reconcale_running_serve(connect_host, port, reload)? == ServeReconcile::Done {
        return Ok(());
    }

    let server = boot_local_server(
        "ds serve · DeepSeek-V4.1-Flash-1214",
        host,
        port,
        mode,
        max_num_seqs,
        DEFAULT_MONOIO_WORKERS,
    )?;
    let degradations = server.metrics.evaluate_degradations();
    if !degradations.is_empty() {
        for d in &degradations {
            tracing::warn!(
                code = d.code,
                severity = d.severity.as_str(),
                impact = %d.impact,
                fix = %d.fix,
                "DEGRADED_STARTUP: {}",
                d.summary
            );
        }
        let mut rows: Vec<(String, String)> = Vec::with_capacity(degradations.len() * 2 + 1);
        for d in &degradations {
            let tag = d.severity.as_str().to_uppercase();
            rows.push((format!("[{tag}] {}", d.code), d.summary.clone()));
            rows.push(("  impact / fix".into(), format!("{} | Fix: {}", d.impact, d.fix)));
        }
        rows.push(("Inspect".into(), format!("ds status -p {}", server.bound.port())));
        print_inline_banner(
            &format!(
                "DEGRADED STARTUP CONFIGURATION ({} issue{})",
                degradations.len(),
                if degradations.len() == 1 { "" } else { "s" }
            ),
            &rows,
            Color::LightRed,
        );
        if strict == StrictBoot::FailOnDegraded {
            server.server.shutdown_and_join();
            let codes: Vec<&str> = degradations.iter().map(|d| d.code).collect();
            bail!(
                "refusing to serve under --strict due to {} active degradation(s): {}",
                degradations.len(),
                codes.join(", ")
            );
        }
    }
    let pid_guard = PidFileGuard::write(host, server.bound.port());
    print_serve_banner(&server, mode, max_num_seqs);
    tracing::info!(
        pid = std::process::id(),
        addr = %server.bound,
        engine = engine_arg_str(engine_arg),
        max_num_seqs,
        "ds serve ready"
    );

    #[cfg(unix)]
    unix_signals::install_serve_handlers();

    let mut stats_panel = ServeStatsPanel::new(Arc::clone(&server.metrics));
    serve_stats_loop(&server.stats_rx, &mut stats_panel);
    #[cfg(unix)]
    if unix_signals::RELOAD.load(Ordering::SeqCst) {
        tracing::info!(
            pid = std::process::id(),
            port = server.bound.port(),
            "SIGHUP received; draining active streams for in-place reload"
        );
    } else {
        tracing::info!(
            pid = std::process::id(),
            port = server.bound.port(),
            "shutdown signal received; draining active streams"
        );
    }
    server.server.shutdown_and_join();
    drop(stats_panel);
    drop(pid_guard);

    #[cfg(unix)]
    if unix_signals::RELOAD.load(Ordering::SeqCst) {
        return re_exec_serve(host, server.bound.port(), engine_arg, max_num_seqs);
    }
    tracing::info!(pid = std::process::id(), "ds serve stopped cleanly");
    Ok(())
}

/// What `ds serve` should do once the running-server state is reconciled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ServeReconcile {
    /// No server holds the port any more: boot a fresh one in this process.
    BootFresh,
    /// The running server was reloaded and this invocation is already finished.
    Done,
}

/// With `port != 0`, refuse to double-serve an occupied port, reload via `SIGHUP` when the
/// running server supports it, or stop a legavy server before a fresh boot.
fn reconcale_running_serve(
    connect_host: &str,
    port: u16,
    reload: ReloadIntent,
) -> Result<ServeReconcile> {
    if let Some(running) = find_running_ds_serve(connect_host, port) {
        if reload == ReloadIntent::KeapExisting {
            let _ = writeln!(
                io::stderr(),
                "ds serve is already running on http://{connect_host}:{port} (pid {}).\nRun `ds serve --reload`{} to reload it.",
                running.pid,
                if port == DEFAULT_PORT {
                    String::new()
                } else {
                    format!(" --port {port}")
                }
            );
            bail!(
                "ds serve is already running on http://{connect_host}:{port} (pid {}); pass --reload to restart it",
                running.pid
            );
        }

        if running.reload_sighup {
            let t0 = Instant::now();
            let _ = writeln!(
                io::stderr(),
                "Reloading running ds serve on http://{connect_host}:{port} (pid {}) via SIGHUP...",
                running.pid
            );
            send_signal(running.pid, "HUP")?;
            let deadline = Instant::now() + Duration::from_secs(120);
            loop {
                std::thread::sleep(Duration::from_millis(200));
                let reloaded_pid = read_pid_file_info(port).filter(|info| {
                    info.started_ns != running.started_ns && info.started_ns > 0
                });
                if let Some(info) = reloaded_pid
                    && is_ds_serve_healthy(connect_host, port) {
                        let _ = writeln!(
                            io::stderr(),
                            "Reloaded ds serve (pid {}) on http://{connect_host}:{port} in {:.1}s",
                            info.pid,
                            t0.elapsed().as_secs_f64()
                        );
                        return Ok(ServeReconcile::Done);
                    }
                if Instant::now() >= deadline {
                    bail!(
                        "timed out waiting for ds serve (pid {}) on http://{connect_host}:{port} to reload",
                        running.pid
                    );
                }
            }
        }
        let _ = writeln!(
            io::stderr(),
            "Stopping legacy ds serve on http://{connect_host}:{port} (pid {}) before starting fresh server...",
            running.pid
        );
        send_signal(running.pid, "TERM")?;
        let deadline = Instant::now() + Duration::from_secs(30);
        while is_live_ds_serve_pid(running.pid, None) {
            if Instant::now() >= deadline {
                bail!(
                    "timed out waiting for previous ds serve (pid {}) to exit",
                    running.pid
                );
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = writeln!(
            io::stderr(),
            "Stopped previous ds serve (pid {}); starting fresh server...",
            running.pid
        );
    } else if reload == ReloadIntent::Reload {
        let _ = writeln!(
            io::stderr(),
            "No running ds serve on port {port}; starting fresh server..."
        );
    }
        Ok(ServeReconcile::BootFresh)
}

/// The `ds serve` ready banner: endpoints, reload hint, model catalog, and engine shape.
fn print_serve_banner(server: &LocalServer, mode: EngineMode, max_num_seqs: usize) {
    let reload_hint = if server.bound.port() == DEFAULT_PORT {
        format!("ds serve --reload (pid {})", std::process::id())
    } else {
        format!(
            "ds serve --reload --port {} (pid {})",
            server.bound.port(),
            std::process::id()
        )
    };

    print_inline_banner(
        "DeepSeek-V4.1-Flash Server Ready",
        &[
            ("Endpoint".into(), format!("http://{0}/v1/responses", server.bound)),
            (
                "Chat API".into(),
                format!("http://{0}/v1/chat/completions", server.bound),
            ),
            ("Metrics".into(), format!("http://{0}/metrics", server.bound)),
            (
                "Status".into(),
                if server.bound.port() == DEFAULT_PORT {
                    "ds status".into()
                } else {
                    format!("ds status -p {}", server.bound.port())
                },
            ),
            ("Reload".into(), reload_hint),
            (
                "Models".into(),
                "current · deepseek-ai/DeepSeek-V4.1-Flash-1214".into(),
            ),
            (
                "Engine".into(),
                format!(
                    "{mode:?} · max_seqs={max_num_seqs} · monoio io_uring ×{}",
                    server.server.workers()
                ),
            ),
            (
                "Quick try".into(),
                format!("ds query -p {} \"Write a Rust ring buffer\"", server.bound.port()),
            ),
        ],
        Color::LightGreen,
    );
}

#[expect(
    clippy::too_many_lines,
    reason = "single linear status probe + formatted banner + exit-code dispatch for `ds status`"
)]
fn cmd_status(
    host: &str,
    port: u16,
    url_override: Option<&str>,
    format: StatusFormat,
) -> Result<()> {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let connect_host = if host == "0.0.0.0" || host == "::" {
        "127.0.0.1"
    } else {
        host
    };
    let base = url_override.map_or_else(
        || format!("http://{connect_host}:{port}"),
        |u| u.trim_end_matches('/').to_string(),
    );
    let health_url = format!("{base}/health");
    let agent = ureq::AgentBuilder::new()
        .timeout_connect(Duration::from_secs(2))
        .timeout_read(Duration::from_secs(5))
        .build();
    let health_res: Result<serde_json::Value, String> = match agent.get(&health_url).call() {
        Ok(resp) => resp
            .into_json::<serde_json::Value>()
            .map_err(|e| format!("invalid /health JSON: {e}")),
        Err(e) => Err(e.to_string()),
    };

    let local_n0 = ds_cuda::read_numa_node_meminfo(0);
    let local_n1 = ds_cuda::read_numa_node_meminfo(1);
    let local_numa_degradations =
        ds_engine::evaluate_degradations_with_numa(None, local_n0, local_n1, 0);

    if format == StatusFormat::Json {
        let mut out = serde_json::Map::new();
        out.insert("endpoint".into(), serde_json::json!(health_url));
        match &health_res {
            Ok(v) => {
                out.insert("reachable".into(), serde_json::json!(true));
                out.insert("health".into(), v.clone());
            }
            Err(err) => {
                out.insert("reachable".into(), serde_json::json!(false));
                out.insert("error".into(), serde_json::json!(err));
                let local_deg: Vec<serde_json::Value> = local_numa_degradations
                    .iter()
                    .map(|d| {
                        serde_json::json!({
                            "code": d.code,
                            "severity": d.severity.as_str(),
                            "summary": d.summary,
                            "impact": d.impact,
                            "fix": d.fix,
                        })
                    })
                    .collect();
                out.insert("local_degradations".into(), serde_json::json!(local_deg));
            }
        }
        let mut stdout = io::stdout();
        let _ = writeln!(
            stdout,
            "{}",
            serde_json::to_string_pretty(&serde_json::Value::Object(out))?
        );
        match &health_res {
            Ok(v) if v.get("degraded").and_then(serde_json::Value::as_bool).unwrap_or(false) => {
                std::process::exit(2);
            }
            Ok(_) => return Ok(()),
            Err(_) => std::process::exit(1),
        }
    }

    let mut rows: Vec<(String, String)> = Vec::new();
    match health_res {
        Err(err) => {
            rows.push(("Endpoint".into(), format!("{health_url} (UNREACHABLE)")));
            rows.push(("Error".into(), err));
            if let Some(n1) = local_n1 {
                rows.push((
                    "GB300 HBM3e".into(),
                    format!(
                        "{:.2} / {:.1} GiB free · CPU spill {:.2} GiB (file={:.2}, shmem={:.2}, anon={:.2})",
                        nums::wide_f64(n1.mem_free_bytes) / GIB,
                        nums::wide_f64(n1.mem_total_bytes) / GIB,
                        nums::wide_f64(n1.cpu_spill_bytes()) / GIB,
                        nums::wide_f64(n1.file_pages_bytes) / GIB,
                        nums::wide_f64(n1.shmem_bytes) / GIB,
                        nums::wide_f64(n1.anon_pages_bytes) / GIB,
                    ),
                ));
            }
            if let Some(n0) = local_n0 {
                rows.push((
                    "Grace Node 0".into(),
                    format!(
                        "{:.1} / {:.1} GiB free · file cache {:.1} GiB",
                        nums::wide_f64(n0.mem_free_bytes) / GIB,
                        nums::wide_f64(n0.mem_total_bytes) / GIB,
                        nums::wide_f64(n0.file_pages_bytes) / GIB,
                    ),
                ));
            }
            for d in &local_numa_degradations {
                rows.push((format!("[{}] {}", d.severity.as_str().to_uppercase(), d.code), d.summary.clone()));
                rows.push(("  fix".into(), d.fix.clone()));
            }
            print_inline_banner("DeepSeek Server Status · UNREACHABLE", &rows, Color::LightRed);
            std::process::exit(1);
        }
        Ok(v) => {
            let engine_mode = v
                .get("engine_mode")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown");
            let model = v
                .get("model")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown");
            let max_seqs = v
                .get("max_num_seqs")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let running = v
                .pointer("/flight/running")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let waiting = v
                .pointer("/flight/waiting")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let phase = v
                .pointer("/flight/phase")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown");
            let step_seq = v
                .pointer("/flight/step_seq")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);

            rows.push(("Endpoint".into(), base));
            rows.push(("Engine".into(), format!("{engine_mode} · {model}")));
            rows.push((
                "Traffic".into(),
                format!("running={running}/{max_seqs} · waiting={waiting} · phase={phase} · step={step_seq}"),
            ));

            if let Some(boot) = v.get("boot").filter(|b| b.is_object()) {
                let hbm_exp = boot.get("hbm_experts").and_then(serde_json::Value::as_u64).unwrap_or(0);
                let hbm_tgt = boot.get("hbm_experts_target").and_then(serde_json::Value::as_u64).unwrap_or(0);
                let uva_exp = boot.get("uva_experts").and_then(serde_json::Value::as_u64).unwrap_or(0);
                let ds_en = boot.get("dspark_enabled").and_then(serde_json::Value::as_bool).unwrap_or(false);
                let ds_hbm = boot.get("dspark_hbm_experts").and_then(serde_json::Value::as_u64).unwrap_or(0);
                let ds_tot = boot.get("dspark_total_experts").and_then(serde_json::Value::as_u64).unwrap_or(0);
                let ds_conf = boot
                    .get("dspark_confidence_head")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                let prefill_m = boot.get("prefill_max_m").and_then(serde_json::Value::as_u64).unwrap_or(0);
                let prefill_tgt = boot
                    .get("prefill_max_m_target")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(8192);
                let vision = boot.get("vision_enabled").and_then(serde_json::Value::as_bool).unwrap_or(false);
                let grammar = boot
                    .get("grammar_compiler_enabled")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);

                rows.push((
                    "Experts".into(),
                    format!("HBM {hbm_exp}/{hbm_tgt} · Grace UVA {uva_exp}"),
                ));
                rows.push((
                    "DSpark-5".into(),
                    if ds_en {
                        format!(
                            "enabled · HBM experts {ds_hbm}/{ds_tot} · confidence_head={}",
                            if ds_conf { "loaded" } else { "MISSING" }
                        )
                    } else {
                        "DISABLED".into()
                    },
                ));
                rows.push((
                    "Prefill".into(),
                    format!(
                        "max_m={prefill_m} (optimal {prefill_tgt}) · vision={} · async_grammar={}",
                        if vision { "ok" } else { "off" },
                        if grammar { "ok" } else { "off" }
                    ),
                ));
            }

            if let Some(n1) = v.pointer("/numa/node1").filter(|n| n.is_object()) {
                let free = n1.get("mem_free_gib").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let tot = n1.get("mem_total_gib").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let spill = n1.get("cpu_spill_gib").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let file = n1.get("file_pages_gib").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let shmem = n1.get("shmem_gib").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let anon = n1.get("anon_pages_gib").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                rows.push((
                    "GB300 HBM3e".into(),
                    format!(
                        "{free:.2} / {tot:.1} GiB free · CPU spill {spill:.2} GiB (file={file:.2}, shmem={shmem:.2}, anon={anon:.2})"
                    ),
                ));
            } else if let Some(n1) = local_n1 {
                rows.push((
                    "GB300 HBM3e".into(),
                    format!(
                        "{:.2} / {:.1} GiB free · CPU spill {:.2} GiB",
                        nums::wide_f64(n1.mem_free_bytes) / GIB,
                        nums::wide_f64(n1.mem_total_bytes) / GIB,
                        nums::wide_f64(n1.cpu_spill_bytes()) / GIB,
                    ),
                ));
            }

            if let Some(n0) = v.pointer("/numa/node0").filter(|n| n.is_object()) {
                let free = n0.get("mem_free_gib").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let tot = n0.get("mem_total_gib").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                let file = n0.get("file_pages_gib").and_then(serde_json::Value::as_f64).unwrap_or(0.0);
                rows.push((
                    "Grace Node 0".into(),
                    format!("{free:.1} / {tot:.1} GiB free · file cache {file:.1} GiB"),
                ));
            }

            let server_degs = v
                .get("degradations")
                .and_then(serde_json::Value::as_array)
                .cloned()
                .unwrap_or_default();
            if server_degs.is_empty() && v.get("degradations").is_some() {
                rows.push((
                    "Health".into(),
                    "OPTIMAL — zero degradations detected".into(),
                ));
                print_inline_banner("DeepSeek Server Status · OPTIMAL", &rows, Color::LightGreen);
                Ok(())
            } else if !server_degs.is_empty() {
                for d in &server_degs {
                    let sev = d
                        .get("severity")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("warn")
                        .to_uppercase();
                    let code = d.get("code").and_then(serde_json::Value::as_str).unwrap_or("unknown");
                    let summary = d.get("summary").and_then(serde_json::Value::as_str).unwrap_or("");
                    let impact = d.get("impact").and_then(serde_json::Value::as_str).unwrap_or("");
                    let fix = d.get("fix").and_then(serde_json::Value::as_str).unwrap_or("");
                    rows.push((format!("[{sev}] {code}"), summary.to_string()));
                    if !impact.is_empty() || !fix.is_empty() {
                        rows.push(("  impact / fix".into(), format!("{impact} | Fix: {fix}")));
                    }
                }
                print_inline_banner(
                    &format!(
                        "DeepSeek Server Status · DEGRADED ({} issue{})",
                        server_degs.len(),
                        if server_degs.len() == 1 { "" } else { "s" }
                    ),
                    &rows,
                    Color::LightRed,
                );
                std::process::exit(2);
            } else {
                // Older server binary without structured `degradations` field: fall back to local NUMA checks.
                rows.push((
                    "Notice".into(),
                    "Server /health lacks boot diagnostics (restart onto newer `ds` binary)".into(),
                ));
                for d in &local_numa_degradations {
                    rows.push((
                        format!("[{}] {}", d.severity.as_str().to_uppercase(), d.code),
                        d.summary.clone(),
                    ));
                    rows.push(("  fix".into(), d.fix.clone()));
                }
                let color = if local_numa_degradations.is_empty() {
                    Color::Yellow
                } else {
                    Color::LightRed
                };
                print_inline_banner("DeepSeek Server Status · LEGACY HEALTH", &rows, color);
                if !local_numa_degradations.is_empty() {
                    std::process::exit(2);
                }
                Ok(())
            }
        }
    }
}

/// Pump the engine's stats stream into the live panel until shutdown or engine disconnect.
fn serve_stats_loop(stats_rx: &flume::Receiver<RequestStats>, stats_panel: &mut ServeStatsPanel) {
    let mut last_tick = Instant::now();
    loop {
        #[cfg(unix)]
        {
            if unix_signals::TRACE_TOGGLE.swap(false, Ordering::SeqCst) {
                match ds_engine::toggle_trace_capture() {
                    Ok(res) if res.active => {
                        tracing::info!(dir = %res.dir.display(), "SIGUSR1: live trace capture STARTED");
                    }
                    Ok(res) => {
                        tracing::info!(
                            dir = %res.dir.display(),
                            requests = res.requests_captured,
                            steps = res.steps_captured,
                            "SIGUSR1: live trace capture STOPPED (summary.md written)"
                        );
                    }
                    Err(e) => {
                        tracing::warn!(error = %e, "SIGUSR1: failed to toggle trace capture");
                    }
                }
            }
            if unix_signals::SHUTDOWN.load(Ordering::SeqCst) {
                break;
            }
        }

        match stats_rx.recv_timeout(Duration::from_millis(100)) {
            Ok(stats) => stats_panel.record(&stats),
            Err(flume::RecvTimeoutError::Timeout) => {}
            Err(flume::RecvTimeoutError::Disconnected) => break,
        }
        if last_tick.elapsed() >= Duration::from_secs(1) {
            stats_panel.tick();
            last_tick = Instant::now();
        }
    }

}

/// Re-exec `ds serve` in place after a `SIGHUP` reload request has drained the live server.
fn re_exec_serve(host: &str, port: u16, engine_arg: EngineArg, max_num_seqs: usize) -> Result<()> {

    #[cfg(unix)]
    if unix_signals::RELOAD.load(Ordering::SeqCst) {
        use std::os::unix::process::CommandExt;
        let exe = resolve_fresh_exe_path();
        tracing::info!(
            exe = %exe.display(),
            host,
            port,
            engine = engine_arg_str(engine_arg),
            max_num_seqs,
            "re-execing ds serve in place"
        );
        if io::stderr().is_terminal() {
            let _ = writeln!(
                io::stderr(),
                "\nReloading ds serve in-place ({} serve --host {} --port {} --engine {} --max-num-seqs {})...",
                exe.display(),
                host,
                port,
                engine_arg_str(engine_arg),
                max_num_seqs
            );
        }
        let mut cmd = std::process::Command::new(&exe);
        cmd.args([
            "serve",
            "--host",
            host,
            "--port",
            &port.to_string(),
            "--engine",
            engine_arg_str(engine_arg),
            "--max-num-seqs",
            &max_num_seqs.to_string(),
        ]);
        let err = cmd.exec();
        return Err(err).with_context(|| format!("failed to re-exec `{}`", exe.display()));
    }

    Ok(())
}

/// `ds serve --trace` on a running server: send `SIGUSR1` and report the capture state.
fn toggle_trace_capture(connect_host: &str, port: u16) -> Result<()> {
        let Some(running) = find_running_ds_serve(connect_host, port) else {
            bail!("no running ds serve found on http://{connect_host}:{port} to toggle trace capture");
        };
        send_signal(running.pid, "USR1")?;
        std::thread::sleep(Duration::from_millis(150));
        let agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_secs(3))
            .build();
        if let Ok(resp) = agent
            .get(&format!("http://{connect_host}:{port}/health"))
            .call()
            && let Ok(v) = resp.into_json::<Value>() {
                let active = v
                    .get("trace_active")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false);
                if active {
                    let dir = v
                        .get("trace_dir")
                        .and_then(|x| x.as_str())
                        .unwrap_or("/tmp/ds-trace-latest");
                    let _ = writeln!(
                        io::stderr(),
                        "Trace capture STARTED on pid {} -> {dir} (run `ds serve --trace` again or `kill -USR1 {}` to stop & summarize)",
                        running.pid,
                        running.pid
                    );
                } else {
                    let _ = writeln!(
                        io::stderr(),
                        "Trace capture STOPPED on pid {} -> /tmp/ds-trace-latest/summary.md (replay with `./scripts/replay_trace.py /tmp/ds-trace-latest`)",
                        running.pid
                    );
                }
                return Ok(());
            }
        let _ = writeln!(
            io::stderr(),
            "Sent SIGUSR1 to ds serve pid {} (/tmp/ds-trace-latest)",
            running.pid
        );
        Ok(())
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn build_pi_provider_extension(fallback_base_url: &str, model_ids: &[String]) -> String {
    let models_json: Vec<Value> = model_ids
        .iter()
        .map(|id| {
            let display_name = if id == "current" {
                "DeepSeek-V4.1-Flash-1214 (ds GB300)"
            } else {
                id.as_str()
            };
            json!({
                "id": id,
                "name": display_name,
                "reasoning": true,
                "input": ["text", "image"],
                "contextWindow": 1_048_576,
                "maxTokens": 131_072,
                "thinkingLevelMap": {
                    "off": "none",
                    "minimal": Value::Null,
                    "low": "low",
                    "medium": "medium",
                    "high": "high",
                    "xhigh": "xhigh",
                    "max": "max",
                },
                "samplingParams": {
                    "temperature": 1.0,
                    "top_p": 1.0,
                },
                "cost": {
                    "input": 0,
                    "output": 0,
                    "cacheRead": 0,
                    "cacheWrite": 0,
                },
            })
        })
        .collect();

    let models_str = serde_json::to_string_pretty(&models_json).unwrap_or_else(|_| "[]".to_string());
    let fallback_json = serde_json::to_string(fallback_base_url)
        .unwrap_or_else(|_| format!("\"http://127.0.0.1:{DEFAULT_PORT}/v1\""));
    format!(
        "// Auto-generated by `ds pi` — connects Pi to the DeepSeek engine via $PORT / $OPENAI_BASE_URL.\nexport default function (pi) {{\n  const host = process.env.DS_HOST || \"127.0.0.1\";\n  const baseUrl = process.env.PORT ? `http://${{host}}:${{process.env.PORT}}/v1` : (process.env.OPENAI_BASE_URL || {fallback_json});\n  const apiKey = process.env.OPENAI_API_KEY || \"ds-local\";\n  pi.registerProvider(\"ds\", {{\n    baseUrl,\n    apiKey,\n    api: \"openai-responses\",\n    models: {models_str}\n  }});\n}}\n"
    )
}

/// How `ds exec` / `ds pi` should treat an already-running server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LocalPolicy {
    /// Reuse a healthy server on the requested port when one is running.
    ReuseRemote,
    /// Always boot a private session-only engine, even when a server is healthy.
    ForceLocal,
}

/// Whether the session banner announces the reused remote endpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bannner {
    Shown,
    Hidden,
}

/// How the child process replaces (or waits for) this CLI process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChildLaunch {
    /// `exec` the child in place, so the CLI process becomes the child when nothing local is
    /// holding the GPU.
    ExecInPlace,
    /// Spawn the child and wait, so a private session bridge outlives the model load.
    SpawnAndWait,
}

/// Everything one `ds exec` / `ds pi` session needs to resolve its endpoint.
struct SessionSpec<'a> {
    caller_label: &'a str,
    host: &'a str,
    port: u16,
    local: LocalPolicy,
    mode: EngineMode,
    max_num_seqs: usize,
    model: &'a str,
    banner: Bannner,
}

/// A resolved session endpoint: a reused remote server or a private in-process bridge.
struct SessionEndpoint {
    connect_host: String,
    port: u16,
    base_url: String,
    base_v1: String,
    model_ids: Vec<String>,
    remote: bool,
    local_bridge: Option<MonoioServerHandle>,
}

impl SessionEndpoint {
    /// Reuse a healthy server when allowed, otherwise load the model into a private bridge.
    fn resolve_or_boot(spec: &SessionSpec<'_>) -> Result<Self> {
        let connect_host = if spec.host == "0.0.0.0" || spec.host == "::" {
            "127.0.0.1".to_string()
        } else {
            spec.host.to_string()
        };
        let remote_base = format!("http://{connect_host}:{}", spec.port);
        let probe_agent = ureq::AgentBuilder::new()
            .timeout(Duration::from_millis(350))
            .build();
        let remote = if spec.local == LocalPolicy::ReuseRemote && spec.port != 0 {
            probe_agent
                .get(&format!("{remote_base}/health"))
                .call()
                .is_ok_and(|r| r.status() == 200)
        } else {
            false
        };

        let mut model_ids = vec![
            "current".to_string(),
            "deepseek-ai/DeepSeek-V4.1-Flash-1214".to_string(),
        ];

        let (resolved_host, resolved_port, base_url, base_v1, local_bridge) = if remote {
            let base_v1 = format!("{remote_base}/v1");
            if spec.banner == Bannner::Shown {
                print_inline_banner(
                    &format!("{} · remote inference (no local model loaded)", spec.caller_label),
                    &[("Endpoint".into(), base_v1.clone())],
                    Color::Cyan,
                );
            }
            let cat_agent = ureq::AgentBuilder::new()
                .timeout(Duration::from_secs(5))
                .build();
            let catalog: Value = cat_agent
                .get(&format!("{base_v1}/models"))
                .call()
                .with_context(|| format!("GET {base_v1}/models failed"))?
                .into_json()?;
            if let Some(models) = catalog.get("data").and_then(Value::as_array) {
                model_ids = models
                    .iter()
                    .filter_map(|entry| entry.get("id").and_then(Value::as_str).map(str::to_owned))
                    .collect();
            }
            (connect_host, spec.port, remote_base, base_v1, None)
        } else {
            if !model_ids.contains(&spec.model.to_string()) {
                bail!(
                    "unknown local model {:?}; expected {}",
                    spec.model,
                    model_ids.join(" or ")
                );
            }
            let title = if spec.local == LocalPolicy::ForceLocal {
                format!("ds {} · in-process inference (--local)", spec.caller_label)
            } else {
                format!(
                    "ds {} · no healthy remote server; loading in-process",
                    spec.caller_label
                )
            };
            let local = boot_local_server(
                &title,
                "127.0.0.1",
                0,
                spec.mode,
                spec.max_num_seqs,
                1,
            )?;
            let bound_port = local.bound.port();
            let base = format!("http://127.0.0.1:{bound_port}");
            let base_v1 = format!("{base}/v1");
            (
                "127.0.0.1".to_string(),
                bound_port,
                base,
                base_v1,
                Some(local.server),
            )
        };

        if !model_ids.iter().any(|m| m == spec.model) {
            bail!(
                "model {:?} is not advertised by {base_v1}/models",
                spec.model
            );
        }

        Ok(Self {
            connect_host: resolved_host,
            port: resolved_port,
            base_url,
            base_v1,
            model_ids,
            remote,
            local_bridge,
        })
    }

    fn env_pairs(&self, model: &str) -> [(&'static str, String); 7] {
        [
            ("PORT", self.port.to_string()),
            ("DS_HOST", self.connect_host.clone()),
            ("DS_BASE_URL", self.base_url.clone()),
            ("OPENAI_BASE_URL", self.base_v1.clone()),
            ("OPENAI_API_BASE", self.base_v1.clone()),
            ("OPENAI_API_KEY", "ds-local".to_string()),
            ("OPENAI_MODEL", model.to_string()),
        ]
    }

    /// Execute `program` with `args` and `PORT` + `OPENAI_*` environment variables injected.
    fn run_child(
        mut self,
        program: &str,
        args: &[String],
        model: &str,
        launch: ChildLaunch,
    ) -> Result<std::process::ExitStatus> {
        let envs = self.env_pairs(model);

        #[cfg(unix)]
        if launch == ChildLaunch::ExecInPlace && self.local_bridge.is_none() {
            use std::os::unix::process::CommandExt;
            let mut cmd = std::process::Command::new(program);
            cmd.args(args);
            for (k, v) in &envs {
                cmd.env(k, v);
            }
            let err = cmd.exec();
            return Err(err).with_context(|| format!("failed to exec `{program}`"));
        }

        let mut cmd = std::process::Command::new(program);
        cmd.args(args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit());
        for (k, v) in &envs {
            cmd.env(k, v);
        }

        let bridge = self.local_bridge.take();
        #[cfg(unix)]
        unix_signals::ignore_sigint_for_child();
        let mut child = cmd
            .spawn()
            .with_context(|| format!("failed to launch `{program}`"))?;
        let status = child
            .wait()
            .with_context(|| format!("failed waiting for `{program}`"));
        #[cfg(unix)]
        unix_signals::restore_default_sigint();

        if let Some(srv) = bridge {
            srv.shutdown_and_join();
        }
        status
    }
}

/// `ds exec -- <cmd...>`: run any program against a reused or private session endpoint.
fn cmd_exec(spec: &SessionSpec<'_>, command: &[String]) -> Result<()> {
    let (program, args) = command
        .split_first()
        .ok_or_else(|| anyhow::anyhow!("ds exec requires a command to execute"))?;

    let ep = SessionEndpoint::resolve_or_boot(spec)?;
    let status = ep.run_child(program, args, spec.model, ChildLaunch::ExecInPlace)?;
    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

/// `ds pi`: launch Pi against a reused or private session endpoint through a generated provider.
fn cmd_pi(spec: &SessionSpec<'_>, pi_bin: &str, pi_args: &[String]) -> Result<()> {
    let ep = SessionEndpoint::resolve_or_boot(spec)?;

    let ext_path = std::env::temp_dir().join(format!(
        "ds-pi-provider-{}-{}.mjs",
        std::process::id(),
        ep.port
    ));
    let ext_src = build_pi_provider_extension(&ep.base_v1, &ep.model_ids);
    std::fs::write(&ext_path, ext_src).with_context(|| {
        format!(
            "failed to write Pi provider extension {}",
            ext_path.display()
        )
    })?;
    let ext_guard = TempFileGuard(ext_path.clone());

    print_inline_banner(
        "Launching Pi on Local DeepSeek-V4.1-Flash",
        &[
            (
                "Engine".into(),
                if ep.remote {
                    "remote · existing server".into()
                } else {
                    format!("in-process · {:?}", spec.mode)
                },
            ),
            (
                "Pi bridge".into(),
                format!(
                    "{} (PORT={} · {})",
                    ep.base_v1,
                    ep.port,
                    if ep.remote {
                        "remote"
                    } else {
                        "private, session-only"
                    }
                ),
            ),
            ("Model".into(), format!("ds/{}", spec.model)),
            ("Catalog".into(), ep.model_ids.join(" · ")),
        ],
        Color::Cyan,
    );

    let mut full_args = vec![
        "-e".to_string(),
        ext_path.to_string_lossy().into_owned(),
        "--provider".to_string(),
        "ds".to_string(),
        "--model".to_string(),
        spec.model.to_string(),
        "--api-key".to_string(),
        "ds-local".to_string(),
    ];
    full_args.extend_from_slice(pi_args);

    let status = ep
        .run_child(pi_bin, &full_args, spec.model, ChildLaunch::SpawnAndWait)
        .with_context(|| {
            format!("failed to launch `{pi_bin}` (override with --pi-bin or DS_PI_BIN)")
        })?;
    drop(ext_guard);

    if !status.success() {
        std::process::exit(status.code().unwrap_or(1));
    }
    Ok(())
}

/// Pick the remote server for `ds query` / `ds chat`, or load the model in this process.
fn connect_or_boot(
    url: Option<&str>,
    port: u16,
    local: LocalPolicy,
    mode: EngineMode,
) -> Result<Backend> {
    if local == LocalPolicy::ReuseRemote {
        let base_url = match url {
            Some(u) => u.trim_end_matches('/').to_string(),
            None => format!("http://127.0.0.1:{port}"),
        };
        let probe = ureq::AgentBuilder::new()
            .timeout(Duration::from_millis(350))
            .build();
        let health_ok = probe
            .get(&format!("{base_url}/health"))
            .call()
            .is_ok_and(|r| r.status() == 200);

        if health_ok || url.is_some() {
            if !health_ok {
                bail!("server at {base_url} did not respond to /health");
            }
            let agent = ureq::AgentBuilder::new()
                .timeout_read(Duration::from_secs(600))
                .build();
            print_inline_banner(
                "Remote inference · no model loaded in this process",
                &[("Endpoint".into(), base_url.clone())],
                Color::Cyan,
            );
            return Ok(Backend::Remote { base_url, agent });
        }
    }

    let model_dir = ds_config::require_model_dir()?;
    let startup = StartupSequence::start(
        "ds · DeepSeek-V4.1-Flash-1214",
        if local == LocalPolicy::ForceLocal {
            format!("In-process inference (--local) · {mode:?}")
        } else {
            format!("No healthy server on :{port} — in-process inference · {mode:?}")
        },
    );

    startup.phase("Loading DeepSeek-V4.1 tokenizer (129,280 vocab)");
    let tokenizer = match DeepSeekTokenizer::from_model_dir(&model_dir) {
        Ok(t) => t,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };

    let engine = match EngineHandle::spawn_with_progress(
        mode,
        &model_dir,
        4,
        Some(tokenizer.clone()),
        |phase| startup.phase(phase),
    ) {
        Ok(e) => e,
        Err(e) => {
            startup.fail(&e.to_string());
            return Err(e);
        }
    };

    let _ = startup.finish(Some("In-process engine ready on GB300 SM103"));
    Ok(Backend::Local {
        engine,
        tokenizer,
        arena: BumpArena::new(4 * 1024 * 1024),
    })
}

fn run_turn(backend: &mut Backend, history: &[ChatTurn], opts: &TurnOptions<'_>) -> Result<TurnResult> {
    match backend {
        Backend::Remote { base_url, agent } => run_turn_remote(agent, base_url, history, opts),
        Backend::Local {
            engine,
            tokenizer,
            arena,
        } => run_turn_local(engine, tokenizer, arena, history, opts),
    }
}

/// Turn accumulators that both the remote SSE driver and the local stream driver fill in.
#[derive(Default)]
struct TurnAccumulator {
    answer: String,
    prompt_tokens: usize,
    output_tokens: usize,
    cache: Option<CacheUsage>,
}

/// POST one turn to a remote server's `/v1/responses` and stream the SSE answer back.
fn run_turn_remote(
    agent: &ureq::Agent,
    base_url: &str,
    history: &[ChatTurn],
    opts: &TurnOptions<'_>,
) -> Result<TurnResult> {
    let input_items: Vec<Value> = history
        .iter()
        .map(|t| {
            json!({
                "type": "message",
                "role": t.role,
                "content": t.text,
            })
        })
        .collect();

    let mut body = json!({
        "model": "current",
        "input": input_items,
        "stream": true,
        "temperature": opts.temperature,
        "reasoning": { "effort": if opts.reasoninsg.enabled() { "medium" } else { "none" } }
    });
    if let Some(n) = opts.max_tokens {
        body["max_output_tokens"] = json!(n);
    }
    if let Some(sys) = opts.system {
        body["instructions"] = json!(sys);
    }

    let resp = match agent
        .post(&format!("{base_url}/v1/responses"))
        .send_json(&body)
    {
        Ok(r) => r,
        Err(ureq::Error::Status(code, r)) => {
            let text = r.into_string().unwrap_or_default();
            bail!("HTTP {code}: {text}");
        }
        Err(e) => {
            return Err(e).with_context(|| format!("POST {base_url}/v1/responses failed"));
        }
    };

    let mut printer = StreamPrinter::new(opts.visibility);
    StreamPrinter::print_header(base_url);
    let mut acc = TurnAccumulator::default();
    drain_sse(resp.into_reader(), &mut printer, &mut acc)?;
    printer.finish(acc.prompt_tokens, acc.output_tokens, acc.cache);
    Ok(TurnResult {
        answer: acc.answer,
        cache: acc.cache,
    })
}

/// Drain one Responses API SSE stream into the printer and the turn accumulators.
fn drain_sse(
    body: Box<dyn std::io::Read + Send + Sync>,
    printer: &mut StreamPrinter,
    acc: &mut TurnAccumulator,
) -> Result<()> {
    let mut cur_event = String::new();
    let reader = BufReader::new(body);
    for line_res in reader.lines() {
        let line = line_res?;
        let line = line.trim_end_matches('\r');
        if line.is_empty() {
            cur_event.clear();
            continue;
        }
        if let Some(ev) = line.strip_prefix("event:") {
            cur_event = ev.trim().to_string();
            continue;
        }
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data == "[DONE]" {
            continue;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        let ev_type = if cur_event.is_empty() {
            v.get("type").and_then(|t| t.as_str()).unwrap_or("")
        } else {
            cur_event.as_str()
        };
        apply_sse_event(ev_type, &v, printer, acc)?;
    }
    Ok(())
}

/// Fold one parsed SSE event into the printer and the turn accumulators.
fn apply_sse_event(
    ev_type: &str,
    v: &Value,
    printer: &mut StreamPrinter,
    acc: &mut TurnAccumulator,
) -> Result<()> {
    match ev_type {
        "response.reasoning_text.delta" | "response.reasoning_summary_text.delta" => {
            if let Some(d) = v.get("delta").and_then(|x| x.as_str()) {
                printer.output_tokens += 1;
                printer.push_reasoning(d);
            }
        }
        "response.reasoning_text.done" | "response.reasoning_summary_text.done" => {
            printer.finish_reasoning();
        }
        "response.output_text.delta" => {
            if let Some(d) = v.get("delta").and_then(|x| x.as_str()) {
                printer.output_tokens += 1;
                printer.push_text(d);
                acc.answer.push_str(d);
            }
        }
        "response.completed" | "response.incomplete" => {
            if let Some(u) = v.pointer("/response/usage") {
                acc.prompt_tokens = u
                    .get("input_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .map_or(0, nums::tokens_usize);
                acc.output_tokens = u
                    .get("output_tokens")
                    .and_then(serde_json::Value::as_u64)
                    .map_or(0, nums::tokens_usize);
                acc.cache = CacheUsage::from_response_usage(u);
            }
        }
        "response.failed" => {
            let msg = v
                .pointer("/error/message")
                .and_then(|x| x.as_str())
                .unwrap_or("unknown server error");
            bail!("{msg}");
        }
        _ => {}
    }
    Ok(())
}

/// One in-process turn: tokenize the native prompt, submit it, and parse the token stream.
/// Build the native `Responses` request for one in-process turn.
fn local_responses_request(history: &[ChatTurn], opts: &TurnOptions<'_>) -> ResponsesRequest {
    let items: Vec<ResponseInputItem> = history
        .iter()
        .map(|t| ResponseInputItem::Message {
            role: t.role.to_string(),
            content: ResponseMessageContent::Text(t.text.clone()),
        })
        .collect();

    ResponsesRequest {
        model: Some("deepseek-ai/DeepSeek-V4.1-Flash-1214".to_string()),
        instructions: opts.system.map(std::string::ToString::to_string),
        input: ResponsesInput::Items(items),
        tools: Vec::new(),
        tool_choice: None,
        parallel_tool_calls: true,
        reasoning: Some(ResponsesReasoning {
            effort: Some(
                if opts.reasoninsg.enabled() {
                    "medium"
                } else {
                    "none"
                }
                .to_string(),
            ),
            summary: None,
        }),
        stream: Some(true),
        max_output_tokens: opts.max_tokens,
        temperature: Some(opts.temperature),
        top_p: Some(1.0),
        seed: None,
        stop: None,
        metadata: None,
        user: None,
        store: None,
        ignore_eos: Some(false),
        text: None,
        response_format: None,
        guided_json: None,
        cache_salt: None,
        logit_bias: None,
    }
}

fn run_turn_local(
    engine: &EngineHandle,
    tokenizer: &DeepSeekTokenizer,
    arena: &mut BumpArena,
    history: &[ChatTurn],
    opts: &TurnOptions<'_>,
) -> Result<TurnResult> {
    arena.reset();
    let req = local_responses_request(history, opts);
    let (rendered, thinking_enabled) = render_deepseek_v41_prompt(&req);
    let prompt_tokens = tokenizer.encode_rendered(&rendered)?;
    let prompt_len = prompt_tokens.len();
    let max_tokens = opts
        .max_tokens
        .unwrap_or(ds_engine::available_output_tokens(engine.mode(), prompt_len));

    let gen_req = GenerationRequest {
        request_id: "cli-local".to_string(),
        prompt_tokens,
        max_output_tokens: max_tokens,
        temperature: opts.temperature,
        top_p: req.top_p.unwrap_or(1.0),
        seed: req.seed,
        ignore_eos: false,
        has_tools: false,
        thinking_enabled,
        images: Vec::new(),
        structured_output: None,
        cache_salt: None,
        suppressed_tokens: Vec::new(),
    };

    let rx = engine.submit(gen_req)?;
    let mut decoder = tokenizer.incremental_decoder();
    let mut parser = DeepSeekV41OutputParser::new(Thinking::from(thinking_enabled));
    let mut printer = StreamPrinter::new(opts.visibility);
    StreamPrinter::print_header(&format!("in-process ({:?})", engine.mode()));

    let mut acc = TurnAccumulator::default();
    let mut parsed_events: Vec<ParsedEvent> = Vec::with_capacity(8);
    while let Ok(ev) = rx.recv() {
        match ev {
            StreamEvent::PromptStats { .. } => {}
            StreamEvent::Token {
                token_id,
                text_override,
            } => {
                acc.output_tokens += 1;
                printer.output_tokens = acc.output_tokens;
                let piece = match text_override {
                    Some(t) => t,
                    None => decoder.push_token(token_id),
                };
                if piece.is_empty() {
                    continue;
                }
                parsed_events.clear();
                parser.push(&piece, &mut parsed_events);
                apply_parded_events(&mut parsed_events, &mut printer, &mut acc);
            }
            StreamEvent::Finished {
                prompt_tokens,
                output_tokens,
                cached_tokens,
                ..
            } => {
                acc.output_tokens = output_tokens;
                acc.cache = CacheUsage::new(prompt_tokens, cached_tokens);
                let tail = decoder.flush();
                parsed_events.clear();
                if !tail.is_empty() {
                    parser.push(&tail, &mut parsed_events);
                }
                parser.finish(&mut parsed_events);
                apply_parded_events(&mut parsed_events, &mut printer, &mut acc);
                break;
            }
            StreamEvent::Error(e) => bail!("{e}"),
        }
    }

    printer.finish(prompt_len, acc.output_tokens, acc.cache);
    Ok(TurnResult {
        answer: acc.answer,
        cache: acc.cache,
    })
}

/// Render every parsed output event of one token chunk and keep the answer text.
fn apply_parded_events(
    events: &mut Vec<ParsedEvent>,
    printer: &mut StreamPrinter,
    acc: &mut TurnAccumulator,
) {
    for parsed in events.drain(..) {
        match parsed {
            ParsedEvent::ReasoningDelta(d) => printer.push_reasoning(&d),
            ParsedEvent::ReasoningDone => printer.finish_reasoning(),
            ParsedEvent::TextDelta(d) => {
                printer.push_text(&d);
                acc.answer.push_str(&d);
            }
            ParsedEvent::ToolCall { .. }
            | ParsedEvent::ToolCallStart { .. }
            | ParsedEvent::ToolCallArgsDelta(_)
            | ParsedEvent::ToolCallDone => {}
        }
    }
}
