//! Non-alt-screen `ratatui` inline UI components for the `ds` CLI:
//! - Compact startup tree with cumulative weight, memory-setup, and warmup timers
//! - Clean inline banners, streaming `<think>` + answer renderer, and metrics strip

use std::collections::{HashSet, VecDeque};
use std::io::{self, IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::cache::CacheUsage;
use crate::nums::{count_f64, count_u64, dim_u16, wide_f64};
use crossterm::style::{Attribute, Color as CtColor, ResetColor, SetAttribute, SetForegroundColor};
use ds_engine::{EngineMetrics, RequestStats};
use parking_lot::Mutex;
use ratatui::backend::CrosstermBackend;
use ratatui::layout::{Constraint, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, BorderType, Borders, Padding, Paragraph, Sparkline};
use ratatui::{Terminal, TerminalOptions, Viewport};

const SPINNER: &[&str] = &["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

struct PhaseEntry {
    label: String,
    started_at: Instant,
    elapsed_done: Option<Duration>,
    elapsed_before: Duration,
}

struct StartupState {
    title: String,
    subtitle: String,
    started_at: Instant,
    phases: Vec<PhaseEntry>,
    done: bool,
    total_done: Option<Duration>,
    failed: Option<String>,
}

impl StartupState {
    fn seal_phase(&mut self, now: Instant) {
        if let Some(prev) = self.phases.last_mut()
            && prev.elapsed_done.is_none() {
                prev.elapsed_done = Some(prev.elapsed_before + now.duration_since(prev.started_at));
            }
    }

    fn advance_phase(&mut self, label: String, now: Instant) {
        self.seal_phase(now);
        // Repeated layer subphases accumulate instead of filling the card with 40 copies.
        let elapsed_before = self
            .phases
            .iter()
            .position(|p| p.label == label)
            .map_or_default(|idx| self.phases.remove(idx).elapsed_done.unwrap_or_default());
        self.phases.push(PhaseEntry {
            label,
            started_at: now,
            elapsed_done: None,
            elapsed_before,
        });
    }
}

/// Live inline `ratatui` startup tree with grouped cumulative elapsed times
/// without entering the alternate screen.
pub(crate) struct StartupSequence {
    state: Arc<Mutex<StartupState>>,
    stop_flag: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    is_tty: bool,
}

impl StartupSequence {
    pub(crate) fn start(title: impl Into<String>, subtitle: impl Into<String>) -> Self {
        // Avoid fighting tracing logs over stderr cursor positioning when RUST_LOG is enabled.
        let is_tty = io::stderr().is_terminal() && std::env::var_os("RUST_LOG").is_none();
        let state = Arc::new(Mutex::new(StartupState {
            title: title.into(),
            subtitle: subtitle.into(),
            started_at: Instant::now(),
            phases: Vec::new(),
            done: false,
            total_done: None,
            failed: None,
        }));
        let stop_flag = Arc::new(AtomicBool::new(false));

        let handle = if is_tty {
            let st = Arc::clone(&state);
            let stop = Arc::clone(&stop_flag);
            Some(thread::spawn(move || {
                let backend = CrosstermBackend::new(io::stderr());
                let Ok(mut terminal) = Terminal::with_options(
                    backend,
                    TerminalOptions {
                        viewport: Viewport::Inline(6),
                    },
                ) else {
                    return;
                };
                let mut tick: usize = 0;
                loop {
                    let is_stopping = stop.load(Ordering::Relaxed);
                    {
                        let guard = st.lock();
                        let _ = draw_startup(&mut terminal, &guard, tick);
                    }
                    if is_stopping {
                        break;
                    }
                    tick = tick.wrapping_add(1);
                    thread::sleep(Duration::from_millis(80));
                }
                // Keep the finished 5-line boot tree on screen; position cursor cleanly right below it.
                let area = terminal.get_frame().area();
                let rendered_rows = {
                    let guard = st.lock();
                    dim_u16(startup_tree(&guard, tick, Instant::now()).len())
                };
                let next_row = area
                    .y
                    .saturating_add(rendered_rows.min(area.height))
                    .saturating_sub(1);
                let _ = crossterm::execute!(
                    io::stderr(),
                    crossterm::cursor::MoveTo(0, next_row),
                    crossterm::cursor::Show
                );
                let _ = writeln!(io::stderr());
            }))
        } else {
            let guard = state.lock();
            let _ = writeln!(io::stderr(), "◆ {} — {}", guard.title, guard.subtitle);
            None
        };

        Self {
            state,
            stop_flag,
            handle,
            is_tty,
        }
    }

    /// Advance the internal phase timer without printing each transition.
    /// The live tree rolls these timings into three stable branches.
    pub(crate) fn phase(&self, label: impl Into<String>) {
        let label = label.into();
        let now = Instant::now();
        let mut guard = self.state.lock();
        guard.advance_phase(label, now);
    }

    /// Complete the startup sequence cleanly and return total elapsed seconds.
    pub(crate) fn finish(mut self, ready_note: Option<&str>) -> f64 {
        let now = Instant::now();
        let total = {
            let mut guard = self.state.lock();
            guard.seal_phase(now);
            if let Some(note) = ready_note {
                guard.subtitle = note.to_string();
            }
            guard.done = true;
            let elapsed = now.duration_since(guard.started_at);
            guard.total_done = Some(elapsed);
            elapsed.as_secs_f64()
        };
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        if !self.is_tty {
            let guard = self.state.lock();
            for line in startup_tree(&guard, 0, now) {
                let _ = writeln!(io::stderr(), "{line}");
            }
        }
        total
    }

    pub(crate) fn fail(mut self, err: &str) {
        let now = Instant::now();
        {
            let mut guard = self.state.lock();
            guard.seal_phase(now);
            guard.failed = Some(err.to_string());
        }
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for StartupSequence {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

fn draw_startup(
    terminal: &mut Terminal<CrosstermBackend<io::Stderr>>,
    st: &StartupState,
    tick: usize,
) -> io::Result<()> {
    terminal.draw(|frame| render_startup(frame, st, tick))?;
    Ok(())
}

fn render_startup(frame: &mut ratatui::Frame<'_>, st: &StartupState, tick: usize) {
    let lines = startup_tree(st, tick, Instant::now());
    let mut area = frame.area();
    area.height = area.height.min(dim_u16(lines.len()));
    area.width = area.width.min(dim_u16(lines.iter().map(Line::width).max().unwrap_or(0)));
    frame.render_widget(Paragraph::new(lines), area);
}

// Group detailed boot phase callbacks into 4 strictly monotonic top-to-bottom branches:
//   0 = Init    (tokenizer, safetensors mmap, Engram hasher, GB300 SM103 init)
//   1 = Weights (embed/head, 40-layer HBM+UVA slabs/transfers/tables, DSpark-5 MTP)
//   2 = Memory  (dual 1M YaRN RoPE, 1M MLA KV & scratch, hot/overflow placement, M=8192 prefill)
//   3 = Warmup  (CUDA Graphs, API router)
fn startup_branch(label: &str) -> usize {
    if label.starts_with("Warming") || label.starts_with("Starting OpenAI") {
        3
    } else if label.contains("tokenizer")
        || label.starts_with("Opening")
        || label.starts_with("Building Engram")
        || label.starts_with("Initializing")
    {
        0
    } else if label.starts_with("Reading / packing")
        || label.starts_with("Loading")
        || label.starts_with("Preparing 40-layer")
        || label.starts_with("Ranking experts")
        || label.starts_with("Allocating HBM")
        || label.starts_with("Allocating Grace")
        || label.starts_with("Waiting for HBM")
        || label.starts_with("Copying hot-expert")
    {
        1
    } else {
        2
    }
}

/// Concise human-friendly chip for a boot callback so every branch retains all rich info
/// without wrapping or scrolling.
fn phase_chip(label: &str) -> Option<&'static str> {
    if label.starts_with("Warming") {
        Some("B=1,6 + DSpark graphs")
    } else if label.starts_with("Starting OpenAI") {
        Some("API router")
    } else if label.contains("tokenizer") {
        Some("129k vocab")
    } else if label.contains("safetensors") {
        Some("48 shards (475G)")
    } else if label.starts_with("Building Engram") {
        Some("Engram")
    } else if label.contains("GB300") {
        Some("GB300 SM103")
    } else if label.contains("mock") {
        Some("mock backend")
    } else if label.contains("embeddings") {
        Some("embed/head")
    } else if label.starts_with("Loading 40-layer")
        || label.starts_with("Preparing 40-layer")
        || label.contains("hot checkpoint")
        || label.contains("cold checkpoint")
        || label.contains("dense checkpoint")
    {
        Some("40 layers (HBM+UVA)")
    } else if label.contains("DSpark-5") {
        Some("DSpark-5")
    } else if label.contains("RoPE") {
        Some("1M YaRN RoPE")
    } else if label.contains("MLA KV") {
        Some("1M MLA KV")
    } else if label.contains("M=8192") || label.contains("prefill scratch") {
        Some("M=8192 prefill")
    } else {
        None
    }
}

/// Counced boot-branch names, top-to-bottom, matching `startup_branch`.
const BRANCH_NAMES: [&str; 4] = ["Init", "Weights", "Memory", "Warmup"];

/// Per-branch rollup of the detailed boot callbacks: cumulative elapsed time, whether the branch
/// ran, the chips seen, and which branch/phase is currently active.
struct BranchTimings<'a> {
    elapsed: [Duration; 4],
    seen: [bool; 4],
    chips: [Vec<&'static str>; 4],
    active: Option<usize>,
    active_label: Option<&'a str>,
}

/// Roll the detailed boot callbacks up into the four stable tree branches.
fn rollup_branches(st: &StartupState, now: Instant) -> BranchTimings<'_> {
    let mut timings = BranchTimings {
        elapsed: [Duration::ZERO; 4],
        seen: [false; 4],
        chips: Default::default(),
        active: None,
        active_label: None,
    };
    for phase in &st.phases {
        let branch = startup_branch(&phase.label);
        timings.seen[branch] = true;
        if let Some(chip) = phase_chip(&phase.label)
            && !timings.chips[branch].contains(&chip) {
                timings.chips[branch].push(chip);
            }
        let duration = if let Some(done) = phase.elapsed_done { done } else {
            timings.active = Some(branch);
            timings.active_label = Some(phase.label.as_str());
            phase.elapsed_before + now.saturating_duration_since(phase.started_at)
        };
        timings.elapsed[branch] += duration;
    }
    timings
}

/// Header line: spinner / `✓` / `✗` icon, title, total elapsed time, and the ready note.
fn startup_header(st: &StartupState, tick: usize, now: Instant) -> Line<'static> {
    let total_secs = st
        .total_done
        .unwrap_or_else(|| now.saturating_duration_since(st.started_at))
        .as_secs_f64();
    let (hdr_icon, hdr_color) = if st.failed.is_some() {
        ("✗", Color::LightRed)
    } else if st.done {
        ("✓", Color::LightGreen)
    } else {
        (SPINNER[tick % SPINNER.len()], Color::Cyan)
    };
    let mut spars = vec![
        Span::styled(
            format!("{hdr_icon} {}", st.title),
            Style::default().fg(hdr_color).add_modifier(Modifier::BOLD),
        ),
        Span::styled(" · ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{total_secs:.1}s"),
            Style::default().fg(if st.done { Color::LightGreen } else { Color::White }),
        ),
    ];
    if st.done && !st.subtitle.is_empty() {
        spars.push(Span::styled(" · ", Style::default().fg(Color::DarkGray)));
        spars.push(Span::styled(
            st.subtitle.clone(),
            Style::default().fg(Color::DarkGray),
        ));
    }
    Line::from(spars)
}

/// One branch line: connector, icon, name, cumulative time, and the chip detail (or the raw
/// active phase label while that branch is still running).
fn branch_line(
    st: &StartupState,
    tick: usize,
    branch: usize,
    name: &str,
    timings: &BranchTimings<'_>,
) -> Line<'static> {
    let failed = st.failed.is_some();
    let active = timings.active;
    let is_active = !st.done && !failed && active == Some(branch);
    let is_done = st.done || (timings.seen[branch] && active != Some(branch));
    let connoctor = if branch == BRANCH_NAMES.len() - 1 {
        "└─"
    } else {
        "├─"
    };
    let (icon, icon_color, name_color, time_color) = if is_active {
        (
            SPINNER[tick % SPINNER.len()],
            Color::LightCyan,
            Color::LightCyan,
            Color::White,
        )
    } else if failed && active == Some(branch) {
        ("✗", Color::LightRed, Color::LightRed, Color::LightRed)
    } else if is_done {
        ("✓", Color::LightGreen, Color::White, Color::DarkGray)
    } else {
        ("·", Color::DarkGray, Color::DarkGray, Color::DarkGray)
    };

    let detail = if !timings.chips[branch].is_empty() {
        timings.chips[branch].join(" · ")
    } else if is_active {
        timings.active_label.unwrap_or("").to_string()
    } else {
        String::new()
    };

    let mut spars = vec![
        Span::styled(format!("  {connoctor} "), Style::default().fg(Color::DarkGray)),
        Span::styled(format!("{icon} "), Style::default().fg(icon_color)),
        Span::styled(format!("{name:<7} "), Style::default().fg(name_color)),
        Span::styled(
            format!("{:4.1}s", timings.elapsed[branch].as_secs_f64()),
            Style::default().fg(time_color),
        ),
    ];
    if !detail.is_empty() {
        spars.push(Span::styled("  ", Style::default().fg(Color::DarkGray)));
        spars.push(Span::styled(
            detail,
            Style::default().fg(if is_active { Color::Gray } else { Color::DarkGray }),
        ));
    }
    Line::from(spars)
}

/// Terminal failure line naming the exact boot phase that failed.
fn startup_failure(st: &StartupState) -> Option<Line<'static>> {
    let err = st.failed.as_deref()?;
    let phase = st.phases.last().map_or("Startup", |p| p.label.as_str());
    Some(Line::styled(
        format!("  ✗ {phase}: {err}"),
        Style::default().fg(Color::LightRed),
    ))
}

/// Content-sized boot tree: one header line plus exactly one line per stable branch, and a
/// failure line when a step failed.
fn startup_tree(st: &StartupState, tick: usize, now: Instant) -> Vec<Line<'static>> {
    let timings = rollup_branches(st, now);
    let mut lines = vec![startup_header(st, tick, now)];
    for (branch, name) in BRANCH_NAMES.iter().enumerate() {
        lines.push(branch_line(st, tick, branch, name, &timings));
    }
    if let Some(line) = startup_failure(st) {
        lines.push(line);
    }
    lines
}

/// Render content-sized metadata rows for `ds chat` or `ds serve` (stays in scrollback).
pub(crate) fn print_inline_banner(title: &str, entries: &[(String, String)], accent: Color) {
    if !io::stderr().is_terminal() || std::env::var_os("RUST_LOG").is_some() {
        for line in metadata_lines(title, entries, accent) {
            let _ = writeln!(io::stderr(), "{line}");
        }
        return;
    }
    let h = dim_u16(entries.len() + 3);
    let backend = CrosstermBackend::new(io::stderr());
    if let Ok(mut terminal) = Terminal::with_options(
        backend,
        TerminalOptions {
            viewport: Viewport::Inline(h),
        },
    ) {
        let _ = terminal.draw(|frame| {
            let text_lines = metadata_lines(title, entries, accent);
            let mut area = frame.area();
            area.width = area
                .width
                .min(dim_u16(text_lines.iter().map(Line::width).max().unwrap_or(0)));
            frame.render_widget(Paragraph::new(text_lines), area);
        });
        let last_row = terminal.get_frame().area().bottom().saturating_sub(1);
        let _ = crossterm::execute!(
            io::stderr(),
            crossterm::cursor::MoveTo(0, last_row),
            crossterm::cursor::Show
        );
        let _ = writeln!(io::stderr());
    }
}

fn metadata_lines<'a>(
    title: &str,
    entries: &'a [(String, String)],
    accent: Color,
) -> Vec<Line<'a>> {
    let key_width = entries.iter()
        .map(|(key, _)| Line::from(key.as_str()).width())
        .max().unwrap_or(0);
    let mut lines = vec![
        Line::default(),
        Line::styled(format!("◆ {title}"), Style::default().fg(accent)),
    ];
    lines.extend(entries.iter().map(|(key, value)| {
        let padding = " ".repeat(key_width.saturating_sub(Line::from(key.as_str()).width()));
        Line::from(vec![
            Span::styled(format!("  {key}{padding} · "), Style::default().fg(Color::DarkGray)),
            Span::styled(value.as_str(), Style::default().fg(Color::White)),
        ])
    }));
    lines.push(Line::default());
    lines
}

#[derive(Clone, Copy)]
struct ReqEvent {
    at: Instant,
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    elapsed_ms: f64,
    conc_at_finish: usize,
    session_key: u64,
    dspark_steps: u64,
    dspark_accepted: u64,
}

#[derive(Clone, Copy, Default)]
struct SecBucket {
    epoch_sec: u64,
    reqs: u64,
    output_tokens: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    concurrency: u64,
}

/// Rolled-up totals for one stats-panel horison (`1m`, `5m`, `15m`, `all`).
#[derive(Clone, Copy, Default)]
struct WindowTotals {
    reqs: u64,
    promppt_tokens: u64,
    answer_tokens: u64,
    cached_tokens: u64,
    latancy_ms_sum: f64,
    peak_concurrency: usize,
    sessions: usize,
    spann_s: f64,
    spec_steps: u64,
    spec_accepted: u64,
}

/// The 60 one-second sparkline series plus the peaks that scale them.
struct SparkSeries {
    reqs: Vec<u64>,
    emmitted: Vec<u64>,
    hits: Vec<u64>,
    concurrency: Vec<u64>,
    reqs_peak: u64,
    emmitted_peak: u64,
    concurrency_peak: u64,
}

/// One sampled stats-panel frame: everything `render_stats_frame` needs, sampled once per
/// redraw so the draw closure borrows neither the panel nor the terminal.
struct StatsSnaphot {
    running: usize,
    waiteng: usize,
    kv_pct: f64,
    snaphots: u64,
    uptime_s: u64,
    diag_line: Line<'static>,
    rows: [Line<'static>; 4],
    series: SparkSeries,
    all_peak_conc: usize,
    all_sessions_cnt: usize,
}


/// Live inline `ratatui` stats panel for `ds serve` with multi-horizon summaries (`1m`, `5m`,
/// `15m`, `all`) and 60-second sparkline histograms for requests, throughput, cache hit rate,
/// and concurrency.
pub(crate) struct ServeStatsPanel {
    terminal: Option<Terminal<CrosstermBackend<io::Stderr>>>,
    metrics: Arc<EngineMetrics>,
    started_at: Instant,
    is_tty: bool,
    // Timestamped events retained up to 15 minutes for exact sliding windows
    events: VecDeque<ReqEvent>,
    // 60 one-second buckets for live sparkline histograms
    sec_buckets: VecDeque<SecBucket>,
    // Lifetime totals ("all" horizon)
    all_reqs: u64,
    all_in_tokens: u64,
    all_out_tokens: u64,
    all_cached_tokens: u64,
    all_elapsed_ms_sum: f64,
    all_peak_conc: usize,
    all_sessions: HashSet<u64>,
    all_dspark_steps: u64,
    all_dspark_accepted: u64,
}

impl ServeStatsPanel {
    const SPARK_SECS: usize = 60;
    const PANEL_HEIGHT: u16 = 14;

    pub(crate) fn new(metrics: Arc<EngineMetrics>) -> Self {
        let is_tty = io::stderr().is_terminal() && std::env::var_os("RUST_LOG").is_none();
        let terminal = if is_tty {
            let backend = CrosstermBackend::new(io::stderr());
            Terminal::with_options(
                backend,
                TerminalOptions {
                    viewport: Viewport::Inline(Self::PANEL_HEIGHT),
                },
            )
            .ok()
        } else {
            None
        };
        let mut sec_buckets = VecDeque::with_capacity(Self::SPARK_SECS);
        for _ in 0..Self::SPARK_SECS {
            sec_buckets.push_back(SecBucket::default());
        }
        let mut panel = Self {
            terminal,
            metrics,
            started_at: Instant::now(),
            is_tty,
            events: VecDeque::with_capacity(256),
            sec_buckets,
            all_reqs: 0,
            all_in_tokens: 0,
            all_out_tokens: 0,
            all_cached_tokens: 0,
            all_elapsed_ms_sum: 0.0,
            all_peak_conc: 0,
            all_sessions: HashSet::new(),
            all_dspark_steps: 0,
            all_dspark_accepted: 0,
        };
        panel.redraw();
        panel
    }

    fn current_sec(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    fn advance_buckets(&mut self, now_sec: u64, live_conc: usize) {
        if let Some(back) = self.sec_buckets.back() {
            if now_sec > back.epoch_sec {
                let delta = (now_sec - back.epoch_sec).min(count_u64(Self::SPARK_SECS));
                let start = now_sec.saturating_sub(delta) + 1;
                for s in start..=now_sec {
                    if self.sec_buckets.len() == Self::SPARK_SECS {
                        self.sec_buckets.pop_front();
                    }
                    self.sec_buckets.push_back(SecBucket {
                        epoch_sec: s,
                        concurrency: count_u64(live_conc),
                        ..Default::default()
                    });
                }
            } else if let Some(cur) = self.sec_buckets.back_mut() {
                cur.concurrency = count_u64(live_conc);
            }
        }
        let cutoff = Instant::now()
            .checked_sub(Duration::from_mins(15))
            .unwrap_or(self.started_at);
        while let Some(front) = self.events.front() {
            if front.at < cutoff {
                self.events.pop_front();
            } else {
                break;
            }
        }
    }

    /// Periodic 1 Hz tick: advances sparklines & samples live scheduler concurrency / KV usage.
    pub(crate) fn tick(&mut self) {
        let running = self.metrics.requests_running.load(Ordering::Relaxed);
        let waiting = self.metrics.requests_waiting.load(Ordering::Relaxed);
        let live_conc = running + waiting;
        if live_conc > self.all_peak_conc {
            self.all_peak_conc = live_conc;
        }
        let now_sec = self.current_sec();
        self.advance_buckets(now_sec, live_conc);
        if self.is_tty {
            self.redraw();
        }
    }

    /// Record a completed request and redraw immediately.
    pub(crate) fn record(&mut self, stats: &RequestStats) {
        let now = Instant::now();
        let now_sec = self.current_sec();
        let running = self.metrics.requests_running.load(Ordering::Relaxed);
        let waiting = self.metrics.requests_waiting.load(Ordering::Relaxed);
        let live_conc = running + waiting;
        // A completed request implies at least one historical stream, but must not
        // turn an idle live-concurrency sample into a height-one sparkline bar.
        let conc_now = live_conc.max(1);
        if conc_now > self.all_peak_conc {
            self.all_peak_conc = conc_now;
        }
        self.advance_buckets(now_sec, live_conc);

        let session_key = session_key(stats);
        let capped_cached = stats.cached_tokens.min(stats.prompt_tokens);

        self.all_reqs += 1;
        self.all_in_tokens += count_u64(stats.prompt_tokens);
        self.all_out_tokens += count_u64(stats.output_tokens);
        self.all_cached_tokens += count_u64(capped_cached);
        self.all_elapsed_ms_sum += stats.elapsed_ms;
        self.all_dspark_steps += count_u64(stats.dspark_steps);
        self.all_dspark_accepted += count_u64(stats.dspark_accepted);
        self.all_sessions.insert(session_key);

        self.events.push_back(ReqEvent {
            at: now,
            prompt_tokens: stats.prompt_tokens,
            cached_tokens: capped_cached,
            output_tokens: stats.output_tokens,
            elapsed_ms: stats.elapsed_ms,
            conc_at_finish: conc_now,
            session_key,
            dspark_steps: count_u64(stats.dspark_steps),
            dspark_accepted: count_u64(stats.dspark_accepted),
        });

        if let Some(cur) = self.sec_buckets.back_mut() {
            cur.reqs += 1;
            cur.output_tokens += count_u64(stats.output_tokens);
            cur.prompt_tokens += count_u64(stats.prompt_tokens);
            cur.cached_tokens += count_u64(capped_cached);
            cur.concurrency = count_u64(live_conc);
        }

        if !self.is_tty {
            log_request_completed(stats);
            return;
        }
        self.redraw();
    }

    /// Roll the retained events up for one horison; `None` is the lifetime `all` window.
    fn window_totals(&self, dur: Option<Duration>) -> WindowTotals {
        match dur {
            Some(d) => {
                let cutoff = Instant::now().checked_sub(d).unwrap_or(self.started_at);
                let mut totals = WindowTotals::default();
                let mut sessions = HashSet::new();
                for e in &self.events {
                    if e.at < cutoff {
                        continue;
                    }
                    totals.reqs += 1;
                    totals.promppt_tokens += count_u64(e.prompt_tokens);
                    totals.answer_tokens += count_u64(e.output_tokens);
                    totals.cached_tokens += count_u64(e.cached_tokens);
                    totals.latancy_ms_sum += e.elapsed_ms;
                    totals.peak_concurrency = totals.peak_concurrency.max(e.conc_at_finish);
                    totals.spec_steps += e.dspark_steps;
                    totals.spec_accepted += e.dspark_accepted;
                    sessions.insert(e.session_key);
                }
                totals.sessions = sessions.len();
                totals.spann_s = self
                    .started_at
                    .elapsed()
                    .as_secs_f64()
                    .min(d.as_secs_f64())
                    .max(1.0);
                totals
            }
            None => WindowTotals {
                reqs: self.all_reqs,
                promppt_tokens: self.all_in_tokens,
                answer_tokens: self.all_out_tokens,
                cached_tokens: self.all_cached_tokens,
                latancy_ms_sum: self.all_elapsed_ms_sum,
                peak_concurrency: self.all_peak_conc,
                sessions: self.all_sessions.len(),
                spann_s: self.started_at.elapsed().as_secs_f64().max(1.0),
                spec_steps: self.all_dspark_steps,
                spec_accepted: self.all_dspark_accepted,
            },
        }
    }

    /// One multi-horizon table row.
    fn window_row(&self, label: &str, dur: Option<Duration>) -> Line<'static> {
        let totals = self.window_totals(dur);
        let out_tps = wide_f64(totals.answer_tokens) / totals.spann_s;
        let hit_pct = if totals.promppt_tokens > 0 {
            100.0 * wide_f64(totals.cached_tokens) / wide_f64(totals.promppt_tokens)
        } else {
            0.0
        };
        let avg_lat_ms = if totals.reqs > 0 {
            totals.latancy_ms_sum / wide_f64(totals.reqs)
        } else {
            0.0
        };
        let avg_accepted = if totals.spec_steps > 0 {
            Some(wide_f64(totals.spec_accepted) / wide_f64(totals.spec_steps))
        } else {
            None
        };

        Line::from(vec![
            Span::styled(
                format!("{label:<4} "),
                Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                format!("{:>5} ", totals.reqs),
                Style::default().fg(Color::White),
            ),
            Span::styled(
                format!("{:>7} ", fmt_compact(totals.promppt_tokens)),
                Style::default().fg(Color::Gray),
            ),
            Span::styled(
                format!("{:>7} ", fmt_compact(totals.answer_tokens)),
                Style::default().fg(Color::White),
            ),
            Span::styled(format!("{out_tps:>6.1} "), Style::default().fg(Color::LightGreen)),
            Span::styled(
                format!("{hit_pct:>5.1}% "),
                Style::default()
                    .fg(cache_hit_color(totals.promppt_tokens, hit_pct))
                    .add_modifier(Modifier::BOLD),
            ),
            speculativa_cell(avg_accepted),
            Span::styled(
                format!("{:>4} ", totals.sessions),
                Style::default().fg(Color::Gray),
            ),
            Span::styled(
                format!("{:>5} ", totals.peak_concurrency),
                Style::default().fg(Color::LightCyan),
            ),
            Span::styled(
                format!("{:>7}", fmt_ms(avg_lat_ms)),
                Style::default().fg(Color::DarkGray),
            ),
        ])
    }

    fn redraw(&mut self) {
        if self.terminal.is_none() {
            return;
        }
        let snaphot = self.snaphot();
        let Some(ref mut terminal) = self.terminal else {
            return;
        };
        let _ = terminal.draw(|frame| render_stats_frame(frame, &snaphot));
    }

    /// Sample one frame: live counters, the four horison rows, and the sparkline series.
    fn snaphot(&self) -> StatsSnaphot {
        let running = self.metrics.requests_running.load(Ordering::Relaxed);
        let waiteng = self.metrics.requests_waiting.load(Ordering::Relaxed);
        let kv_used = self.metrics.kv_blocks_used.load(Ordering::Relaxed);
        let kv_total = self.metrics.kv_blocks_total.load(Ordering::Relaxed);
        let kv_pct = if kv_total > 0 {
            100.0 * count_f64(kv_used) / count_f64(kv_total)
        } else {
            0.0
        };

        StatsSnaphot {
            running,
            waiteng,
            kv_pct,
            snaphots: count_u64(self.metrics.prefix_cache_snapshots.load(Ordering::Relaxed)),
            uptime_s: self.started_at.elapsed().as_secs(),
            diag_line: engine_diagnostics_line(&self.metrics),
            rows: [
                self.window_row("1m", Some(Duration::from_secs(60))),
                self.window_row("5m", Some(Duration::from_mins(5))),
                self.window_row("15m", Some(Duration::from_mins(15))),
                self.window_row("all", None),
            ],
            series: self.sparr_series(),
            all_peak_conc: self.all_peak_conc,
            all_sessions_cnt: self.all_sessions.len(),
        }
    }

    /// 60 one-second sparkline series plus the peaks that scale them.
    fn sparr_series(&self) -> SparkSeries {
        let reqs: Vec<u64> = self.sec_buckets.iter().map(|b| b.reqs).collect();
        let emmitted: Vec<u64> = self.sec_buckets.iter().map(|b| b.output_tokens).collect();
        let hits: Vec<u64> = self
            .sec_buckets
            .iter()
            .map(|b| {
                b.cached_tokens
                    .saturating_mul(100)
                    .checked_div(b.prompt_tokens)
                    .unwrap_or(0)
                    .min(100)
            })
            .collect();
        let concurrency: Vec<u64> = self.sec_buckets.iter().map(|b| b.concurrency).collect();
        SparkSeries {
            reqs_peak: reqs.iter().copied().max().unwrap_or(0),
            emmitted_peak: emmitted.iter().copied().max().unwrap_or(0),
            concurrency_peak: concurrency.iter().copied().max().unwrap_or(0),
            reqs,
            emmitted,
            hits,
            concurrency,
        }
    }
}

impl Drop for ServeStatsPanel {
    fn drop(&mut self) {
        if let Some(ref mut terminal) = self.terminal {
            let last_row = terminal.get_frame().area().bottom().saturating_sub(1);
            let _ = crossterm::execute!(
                io::stderr(),
                crossterm::cursor::MoveTo(0, last_row),
                crossterm::cursor::Show
            );
            let _ = writeln!(io::stderr());
        }
    }
}

/// Color for a cache-hit percentange, grey when nothing was promped at all.
fn cache_hit_color(prompt_tokens: u64, hit_pct: f64) -> Color {
    if prompt_tokens == 0 {
        Color::DarkGray
    } else if hit_pct >= 60.0 {
        Color::LightGreen
    } else if hit_pct >= 20.0 {
        Color::LightCyan
    } else {
        Color::Yellow
    }
}

/// `SPEC` cell: average accepted `DSpark` draft tokens per step, an em dash when no drafts ran.
fn speculativa_cell(avg_accepted: Option<f64>) -> Span<'static> {
    let Some(avg_accepted) = avg_accepted else {
        return Span::styled(format!("{:>6} ", "—"), Style::default().fg(Color::DarkGray));
    };
    let color = if avg_accepted >= 2.5 {
        Color::LightGreen
    } else if avg_accepted >= 1.5 {
        Color::LightCyan
    } else {
        Color::Yellow
    };
    Span::styled(format!("{avg_accepted:>6.2} "), Style::default().fg(color))
}

/// Draw one sampled stats panel frame.
fn render_stats_frame(frame: &mut ratatui::Frame<'_>, snaphot: &StatsSnaphot) {
    let area = frame.area();
    let bottom_summary = format!(
        " up {} · /metrics ready · Ctrl+C to stop ",
        fmt_uptime(snaphot.uptime_s)
    );
    let block = Block::default()
        .borders(Borders::ALL)
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(Color::Cyan))
        .padding(Padding::horizontal(1))
        .title(Span::styled(
            " ◆ Live Server Stats ",
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ))
        .title_bottom(Span::styled(
            bottom_summary,
            Style::default().fg(Color::DarkGray),
        ));

    let inner = block.inner(area);
    frame.render_widget(block, area);

    let rows = Layout::vertical([
        Constraint::Length(1), // live status bar
        Constraint::Length(1), // engine health / bottleneck diagnostics strip
        Constraint::Length(1), // table header
        Constraint::Length(4), // 1m / 5m / 15m / all
        Constraint::Length(2), // top sparklines (reqs/s + out tok/s)
        Constraint::Length(2), // bottom sparklines (cache hit % + concurrency)
    ])
    .split(inner);

    render_stats_status(frame, rows[0], rows[1], snaphot);
    render_stats_table(frame, &rows[2..=3], snaphot);
    render_stats_sparklines(frame, &rows[4..=5], &snaphot.series);
}

/// Live concurrency / sessions / KV strip plus the engine diagnostics strip.
fn render_stats_status(
    frame: &mut ratatui::Frame<'_>,
    status_row: ratatui::layout::Rect,
    diag_row: ratatui::layout::Rect,
    snaphot: &StatsSnaphot,
) {
    let status_spans = vec![
        Span::styled("running ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{}", snaphot.running),
            Style::default()
                .fg(if snaphot.running > 0 {
                    Color::LightGreen
                } else {
                    Color::Gray
                })
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("  waiting ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{}", snaphot.waiteng),
            Style::default().fg(if snaphot.waiteng > 0 {
                Color::Yellow
            } else {
                Color::Gray
            }),
        ),
        Span::styled("  peak ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{}", snaphot.all_peak_conc),
            Style::default().fg(Color::LightCyan),
        ),
        Span::styled("  sessions ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{}", snaphot.all_sessions_cnt),
            Style::default().fg(Color::White),
        ),
        Span::styled("  kv ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{:.1}%", snaphot.kv_pct),
            Style::default().fg(Color::White),
        ),
        Span::styled("  snaps ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            format!("{}", snaphot.snaphots),
            Style::default().fg(Color::Gray),
        ),
    ];
    frame.render_widget(Paragraph::new(Line::from(status_spans)), status_row);
    frame.render_widget(Paragraph::new(snaphot.diag_line.clone()), diag_row);
}

/// Multi-horizon table header plus its `1m` / `5m` / `15m` / `all` rows.
fn render_stats_table(
    frame: &mut ratatui::Frame<'_>,
    table_rows: &[ratatui::layout::Rect],
    snaphot: &StatsSnaphot,
) {
    let hdr = Line::from(vec![Span::styled(
        format!(
            "{:<4} {:>5} {:>7} {:>7} {:>6} {:>6} {:>6} {:>4} {:>5} {:>7}",
            "WIN", "REQS", "IN TOK", "OUT TOK", "OUT/S", "CACHE%", "SPEC", "SESS", "PEAKC", "AVGLAT"
        ),
        Style::default()
            .fg(Color::DarkGray)
            .add_modifier(Modifier::BOLD),
    )]);
    frame.render_widget(Paragraph::new(hdr), table_rows[0]);
    frame.render_widget(
        Paragraph::new(Vec::from(snaphot.rows.clone())),
        table_rows[1],
    );
}

/// 2x2 sparkline histograms for reqs/s, out tok/s, cache hit %, and concurrency.
fn render_stats_sparklines(
    frame: &mut ratatui::Frame<'_>,
    rows: &[ratatui::layout::Rect],
    series: &SparkSeries,
) {
    let top_cols = Layout::horizontal([
        Constraint::Percentage(50),
        Constraint::Length(2),
        Constraint::Percentage(50),
    ])
    .split(rows[0]);
    let bot_cols = Layout::horizontal([
        Constraint::Percentage(50),
        Constraint::Length(2),
        Constraint::Percentage(50),
    ])
    .split(rows[1]);

    render_labeled_sparkline(
        frame,
        top_cols[0],
        &format!("reqs/s (60s · peak {})", series.reqs_peak),
        &series.reqs,
        series.reqs_peak.max(1),
        Color::LightCyan,
    );
    render_labeled_sparkline(
        frame,
        top_cols[2],
        &format!("out tok/s (60s · peak {})", series.emmitted_peak),
        &series.emmitted,
        series.emmitted_peak.max(1),
        Color::LightGreen,
    );
    render_labeled_sparkline(
        frame,
        bot_cols[0],
        "cache hit % (60s · 0-100%)",
        &series.hits,
        100,
        Color::Yellow,
    );
    render_labeled_sparkline(
        frame,
        bot_cols[2],
        &format!("concurrency (60s · peak {})", series.concurrency_peak),
        &series.concurrency,
        series.concurrency_peak.max(1),
        Color::Magenta,
    );
}

/// One-line live bottleneck diagnostics strip for `ServeStatsPanel`:
///   `prefill X.Xk/s  ttft XXXms  dspark XX%  hbm XXXM  [stalls N]`
/// Surfaces prefill throughput, TTFT, `DSpark` coverage (catches AR=1 fallback!), and HBM headroom.
fn engine_diagnostics_line(metrics: &EngineMetrics) -> Line<'static> {
    let (pf_str, pf_color) = prefills_cell(metrics);
    let (ttft_str, ttft_color) = ttft_cell(metrics);
    let (dspark_str, dspark_color) = dspark_cell(metrics);
    let (hbm_str, hbm_color) = hbm_cell(metrics);

    let stalls = metrics.watchdog_stalls_total.load(Ordering::Relaxed);
    let mut spans = vec![
        Span::styled("prefill ", Style::default().fg(Color::DarkGray)),
        Span::styled(pf_str, Style::default().fg(pf_color)),
        Span::styled("  ttft ", Style::default().fg(Color::DarkGray)),
        Span::styled(ttft_str, Style::default().fg(ttft_color)),
        Span::styled("  dspark ", Style::default().fg(Color::DarkGray)),
        Span::styled(dspark_str, Style::default().fg(dspark_color)),
        Span::styled("  hbm ", Style::default().fg(Color::DarkGray)),
        Span::styled(hbm_str, Style::default().fg(hbm_color)),
    ];
    if stalls > 0 {
        spans.push(Span::styled("  stalls ", Style::default().fg(Color::DarkGray)));
        spans.push(Span::styled(
            format!("{stalls}"),
            Style::default().fg(Color::LightRed).add_modifier(Modifier::BOLD),
        ));
    }
    Line::from(spans)
}

/// Uncached prefill tokens per second of promp-side time, `—` before the first prefill.
fn prefills_cell(metrics: &EngineMetrics) -> (String, Color) {
    let prompt_tot = metrics.prompt_tokens_total.load(Ordering::Relaxed);
    let cache_hits = metrics.prefix_cache_hits_total.load(Ordering::Relaxed);
    let uncached_prompt = prompt_tot.saturating_sub(cache_hits);
    let (ttft_sum_s, _) = metrics.ttft_seconds.sum_and_count();
    if ttft_sum_s <= 1e-4 || uncached_prompt == 0 {
        return ("—".to_string(), Color::DarkGray);
    }
    let pf_tps = wide_f64(uncached_prompt) / ttft_sum_s;
    let color = if pf_tps >= 8_000.0 {
        Color::LightGreen
    } else if pf_tps >= 3_000.0 {
        Color::LightCyan
    } else {
        Color::Yellow
    };
    let text = if pf_tps >= 1_000.0 {
        format!("{:.1}k/s", pf_tps / 1_000.0)
    } else {
        format!("{pf_tps:.0}/s")
    };
    (text, color)
}

/// Average time-to-first-token, `—` before the first completed promp.
fn ttft_cell(metrics: &EngineMetrics) -> (String, Color) {
    let (ttft_sum_s, ttft_cnt) = metrics.ttft_seconds.sum_and_count();
    if ttft_cnt == 0 {
        return ("—".to_string(), Color::DarkGray);
    }
    let avg_ms = (ttft_sum_s / wide_f64(ttft_cnt)) * 1000.0;
    let color = if avg_ms <= 300.0 {
        Color::LightGreen
    } else if avg_ms <= 1000.0 {
        Color::Yellow
    } else {
        Color::LightRed
    };
    (fmt_ms(avg_ms), color)
}

/// `DSpark` coverage of generated tokens (drafted + accepted over generated), `—` before any
/// generation; a low value exposes an AR=1 fallback.
fn dspark_cell(metrics: &EngineMetrics) -> (String, Color) {
    let gen_tot = metrics.generation_tokens_total.load(Ordering::Relaxed);
    if gen_tot == 0 {
        return ("—".to_string(), Color::DarkGray);
    }
    let steps = metrics.spec_decode_num_drafts_total.load(Ordering::Relaxed);
    let accepted = metrics.spec_decode_num_accepted_tokens_total.load(Ordering::Relaxed);
    let dspark_toks = steps.saturating_add(accepted).min(gen_tot);
    let pct = 100.0 * wide_f64(dspark_toks) / wide_f64(gen_tot);
    let color = if pct >= 80.0 {
        Color::LightGreen
    } else if pct >= 40.0 {
        Color::Yellow
    } else {
        Color::LightRed
    };
    (format!("{pct:.0}%"), color)
}

/// Free HBM on the compute GB300, `—` while the flight snaphot has no node-1 reading.
fn hbm_cell(metrics: &EngineMetrics) -> (String, Color) {
    let Some(bytes) = metrics.flight_snapshot().node1_hbm_free_bytes else {
        return ("—".to_string(), Color::DarkGray);
    };
    let mib = wide_f64(bytes) / (1024.0 * 1024.0);
    let color = if mib >= 256.0 {
        Color::LightGreen
    } else if mib >= 64.0 {
        Color::Yellow
    } else {
        Color::LightRed
    };
    (format!("{mib:.0}M"), color)
}

fn render_labeled_sparkline(
    frame: &mut ratatui::Frame<'_>,
    area: ratatui::layout::Rect,
    label: &str,
    data: &[u64],
    max_val: u64,
    color: Color,
) {
    let chunks = Layout::vertical([Constraint::Length(1), Constraint::Length(1)]).split(area);
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            label,
            Style::default().fg(Color::DarkGray),
        ))),
        chunks[0],
    );
    // Right-align the most recent `width` seconds so the sparkline always fits any terminal width
    let w = usize::from(chunks[1].width);
    let slice = if data.len() > w {
        &data[data.len() - w..]
    } else {
        data
    };
    let spark = Sparkline::default()
        .data(slice)
        .max(max_val)
        .style(Style::default().fg(color));
    frame.render_widget(spark, chunks[1]);
}

fn fmt_compact(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.2}M", wide_f64(n) / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{:.1}k", wide_f64(n) / 1_000.0)
    } else {
        n.to_string()
    }
}

fn fmt_ms(ms: f64) -> String {
    if ms <= 0.0 {
        "—".to_string()
    } else if ms >= 1000.0 {
        format!("{:.2}s", ms / 1000.0)
    } else {
        format!("{ms:.0}ms")
    }
}

fn fmt_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    if h > 0 {
        format!("{h}h{m:02}m")
    } else if m > 0 {
        format!("{m}m{s:02}s")
    } else {
        format!("{s}s")
    }
}

/// Distinguish sessions by cached-prefix bucket or request-stream signature.
fn session_key(stats: &RequestStats) -> u64 {
    if stats.cached_tokens > 0 {
        count_u64(stats.cached_tokens) << 1 | 1
    } else {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in stats.request_id.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h & !1
    }
}

/// Structured completed-request log for the non-TTY / `RUST_LOG` path.
fn log_request_completed(stats: &RequestStats) {
    let hit_pct = if stats.prompt_tokens > 0 {
        100.0 * count_f64(stats.cached_tokens) / count_f64(stats.prompt_tokens)
    } else {
        0.0
    };
    let tps = if stats.elapsed_ms > 0.0 {
        count_f64(stats.output_tokens) / (stats.elapsed_ms / 1000.0)
    } else {
        0.0
    };
    tracing::info!(
        request_id = %stats.request_id,
        prompt_tokens = stats.prompt_tokens,
        cached_tokens = stats.cached_tokens,
        cache_hit_pct = format_args!("{hit_pct:.1}"),
        output_tokens = stats.output_tokens,
        tps = format_args!("{tps:.1}"),
        elapsed_ms = format_args!("{:.1}", stats.elapsed_ms),
        dspark_steps = stats.dspark_steps,
        dspark_accepted = stats.dspark_accepted,
        "request completed"
    );
}

/// Pure `State`/`Event`/`Effect`/`step` machine for `StreamPrinter`, formally verified
/// against `specs/StreamPrinter.tla` via `everystate` (`NoFormatViolation`,
/// `NoRailOpenDuringAnswerOrFinish`, `HiddenThinkingNeverOpensRail`).
pub(crate) mod printer_fsm {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum PrinterPhase {
        Idle,
        Thinking,
        Answering,
        Finished,
    }

    impl PrinterPhase {
        #[cfg(test)]
        pub(crate) fn as_tla_str(self) -> &'static str {
            match self {
                Self::Idle => "idle",
                Self::Thinking => "thinking",
                Self::Answering => "answering",
                Self::Finished => "finished",
            }
        }
    }

    /// Whether `thinking` rails are rendered at all.
    ///
    /// Mirrors `specs/StreamPrinter.tla`'s `showThinking` constant as a two-variant enum so no
    /// bare bool flag travels through the printer API; the conformance trace maps it back to the
    /// spec's boolean.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum ThinkingVisibility {
        Shown,
        Hidden,
    }

    impl ThinkingVisibility {
        /// Whether the rail text is written to the terminal.
        pub(crate) fn shos(self) -> bool {
            matches!(self, Self::Shown)
        }

        /// `specs/StreamPrinter.tla`'s boolean form of this mode.
        #[cfg(test)]
        pub(crate) fn as_tla_bool(self) -> bool {
            self.shos()
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct PrinterState {
        pub phase: PrinterPhase,
        pub rail_open: bool,
        pub ever_opened_rail: bool,
        pub at_line_start: bool,
        pub show_thinking: ThinkingVisibility,
    }

    impl PrinterState {
        pub(crate) fn new(show_thinking: ThinkingVisibility) -> Self {
            Self {
                phase: PrinterPhase::Idle,
                rail_open: false,
                ever_opened_rail: false,
                at_line_start: true,
                show_thinking,
            }
        }
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum PrinterEvent<'a> {
        PushReasoning(&'a str),
        FinishReasoning,
        PushText(&'a str),
        Finish,
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) enum PrinterEffect {
        OpenThinkingRail,
        WriteThinkingChunk { text: String, started_at_line_start: bool },
        CloseThinkingRail { needs_leading_newline: bool },
        WriteAnswerText(String),
        WriteFooter,
    }

    /// Pure deterministic transition matching `specs/StreamPrinter.tla`.
    pub(crate) fn step(mut state: PrinterState, event: PrinterEvent<'_>) -> (PrinterState, Vec<PrinterEffect>) {
        let mut effects = Vec::new();
        if state.phase == PrinterPhase::Finished {
            return (state, effects);
        }
        match event {
            PrinterEvent::PushReasoning(delta) => {
                if delta.is_empty() || !state.show_thinking.shos() {
                    return (state, effects);
                }
                if !state.rail_open {
                    state.rail_open = true;
                    state.ever_opened_rail = true;
                    state.at_line_start = true;
                    effects.push(PrinterEffect::OpenThinkingRail);
                }
                let started_at_line_start = state.at_line_start;
                for ch in delta.chars() {
                    state.at_line_start = ch == '\n';
                }
                state.phase = PrinterPhase::Thinking;
                effects.push(PrinterEffect::WriteThinkingChunk {
                    text: delta.to_string(),
                    started_at_line_start,
                });
            }
            PrinterEvent::FinishReasoning => {
                if state.rail_open {
                    let needs_leading_newline = !state.at_line_start;
                    state.rail_open = false;
                    state.at_line_start = true;
                    effects.push(PrinterEffect::CloseThinkingRail {
                        needs_leading_newline,
                    });
                }
            }
            PrinterEvent::PushText(delta) => {
                if delta.is_empty() {
                    return (state, effects);
                }
                if state.rail_open {
                    let needs_leading_newline = !state.at_line_start;
                    state.rail_open = false;
                    state.at_line_start = true;
                    effects.push(PrinterEffect::CloseThinkingRail {
                        needs_leading_newline,
                    });
                }
                state.phase = PrinterPhase::Answering;
                effects.push(PrinterEffect::WriteAnswerText(delta.to_string()));
            }
            PrinterEvent::Finish => {
                if state.rail_open {
                    let needs_leading_newline = !state.at_line_start;
                    state.rail_open = false;
                    state.at_line_start = true;
                    effects.push(PrinterEffect::CloseThinkingRail {
                        needs_leading_newline,
                    });
                }
                state.phase = PrinterPhase::Finished;
                effects.push(PrinterEffect::WriteFooter);
            }
        }
        (state, effects)
    }
}

/// Non-alt-screen streaming output printer with styled `<think>` rail and crisp answer text.
pub(crate) struct StreamPrinter {
    fsm: printer_fsm::PrinterState,
    started_at: Instant,
    first_token_at: Option<Instant>,
    pub output_tokens: usize,
}

impl StreamPrinter {
    pub(crate) fn new(visibility: printer_fsm::ThinkingVisibility) -> Self {
        Self {
            fsm: printer_fsm::PrinterState::new(visibility),
            started_at: Instant::now(),
            first_token_at: None,
            output_tokens: 0,
        }
    }

    pub(crate) fn print_header(subtitle: &str) {
        let mut out = io::stdout();
        let _ = writeln!(
            out,
            "{}{}◆ DeepSeek-V4.1-Flash{} {}· {}{}",
            SetForegroundColor(CtColor::Cyan),
            SetAttribute(Attribute::Bold),
            ResetColor,
            SetForegroundColor(CtColor::DarkGrey),
            subtitle,
            ResetColor
        );
        let _ = out.flush();
    }

    fn perform_effects(effects: Vec<printer_fsm::PrinterEffect>) {
        if effects.is_empty() {
            return;
        }
        let mut out = io::stdout();
        for eff in effects {
            match eff {
                printer_fsm::PrinterEffect::OpenThinkingRail => {
                    let _ = writeln!(
                        out,
                        "{}┌─ thinking{}",
                        SetForegroundColor(CtColor::DarkCyan),
                        ResetColor
                    );
                }
                printer_fsm::PrinterEffect::WriteThinkingChunk {
                    text,
                    started_at_line_start,
                } => {
                    let _ = write!(
                        out,
                        "{}{}",
                        SetForegroundColor(CtColor::DarkGrey),
                        SetAttribute(Attribute::Italic)
                    );
                    let mut at_start = started_at_line_start;
                    for ch in text.chars() {
                        if at_start {
                            let _ = write!(
                                out,
                                "{}{}│ {}{}",
                                SetAttribute(Attribute::Reset),
                                SetForegroundColor(CtColor::DarkCyan),
                                SetForegroundColor(CtColor::DarkGrey),
                                SetAttribute(Attribute::Italic)
                            );
                            at_start = false;
                        }
                        let _ = write!(out, "{ch}");
                        if ch == '\n' {
                            at_start = true;
                        }
                    }
                    let _ = write!(out, "{}", SetAttribute(Attribute::Reset));
                }
                printer_fsm::PrinterEffect::CloseThinkingRail {
                    needs_leading_newline,
                } => {
                    if needs_leading_newline {
                        let _ = writeln!(out);
                    }
                    let _ = writeln!(
                        out,
                        "{}└─{}",
                        SetForegroundColor(CtColor::DarkCyan),
                        ResetColor
                    );
                }
                printer_fsm::PrinterEffect::WriteAnswerText(delta) => {
                    let _ = write!(out, "{delta}");
                }
                printer_fsm::PrinterEffect::WriteFooter => {}
            }
        }
        let _ = out.flush();
    }

    pub(crate) fn push_reasoning(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
        let (next, effects) =
            printer_fsm::step(self.fsm, printer_fsm::PrinterEvent::PushReasoning(delta));
        self.fsm = next;
        StreamPrinter::perform_effects(effects);
    }

    pub(crate) fn finish_reasoning(&mut self) {
        let (next, effects) =
            printer_fsm::step(self.fsm, printer_fsm::PrinterEvent::FinishReasoning);
        self.fsm = next;
        StreamPrinter::perform_effects(effects);
    }

    pub(crate) fn push_text(&mut self, delta: &str) {
        if delta.is_empty() {
            return;
        }
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
        let (next, effects) =
            printer_fsm::step(self.fsm, printer_fsm::PrinterEvent::PushText(delta));
        self.fsm = next;
        StreamPrinter::perform_effects(effects);
    }

    pub(crate) fn finish(
        &mut self,
        prompt_tokens: usize,
        output_tokens: usize,
        cache: Option<CacheUsage>,
    ) {
        let (next, effects) = printer_fsm::step(self.fsm, printer_fsm::PrinterEvent::Finish);
        self.fsm = next;
        StreamPrinter::perform_effects(effects);
        let total_s = self.started_at.elapsed().as_secs_f64();
        let ttft_ms = self
            .first_token_at
            .map_or(total_s * 1000.0, |t| t.duration_since(self.started_at).as_secs_f64() * 1000.0);
        let decode_s = self
            .first_token_at
            .map_or(total_s, |t| t.elapsed().as_secs_f64())
            .max(1e-4);
        let out_toks = output_tokens.max(self.output_tokens);
        let tps = if out_toks > 1 {
            count_f64(out_toks - 1) / decode_s
        } else {
            count_f64(out_toks) / total_s.max(1e-4)
        };

        let mut out = io::stdout();
        let _ = writeln!(out);
        let cache_str = format!(
            " · {}",
            cache.map_or_else(|| "cache unreported".into(), CacheUsage::label),
        );
        let _ = writeln!(
            out,
            "{}⚡ {:.1} tok/s{} {}· TTFT {:.0}ms · {} out / {} in{} · {:.2}s{}",
            SetForegroundColor(CtColor::Green),
            tps,
            ResetColor,
            SetForegroundColor(CtColor::DarkGrey),
            ttft_ms,
            out_toks,
            prompt_tokens,
            cache_str,
            total_s,
            ResetColor
        );
        let _ = out.flush();
    }
}

#[cfg(test)]
mod startup_ui_tests {
    use super::*;
    use ratatui::backend::TestBackend;

    fn state(now: Instant) -> StartupState {
        StartupState {
            title: "ds".into(),
            subtitle: "Loading".into(),
            started_at: now,
            phases: vec![],
            done: false,
            total_done: None,
            failed: None,
        }
    }

    #[test]
    fn repeated_weight_subphases_accumulate_without_duplicate_rows() {
        let now = Instant::now();
        let mut st = state(now);
        st.advance_phase("Weights".into(), now);
        st.advance_phase("Memory copies".into(), now + Duration::from_secs(3));
        st.advance_phase("Weights".into(), now + Duration::from_secs(5));
        st.seal_phase(now + Duration::from_secs(9));
        st.seal_phase(now + Duration::from_secs(10)); // sealing twice is idempotent
        assert_eq!(st.phases.len(), 2);
        assert_eq!(st.phases[0].label, "Memory copies");
        assert_eq!(st.phases[0].elapsed_done, Some(Duration::from_secs(2)));
        assert_eq!(st.phases[1].label, "Weights");
        assert_eq!(st.phases[1].elapsed_done, Some(Duration::from_secs(7)));
    }

    #[test]
    fn completed_boot_keeps_full_five_line_tree_on_screen() {
        let now = Instant::now();
        let mut st = state(now);
        st.advance_phase("Loading DeepSeek-V4.1 tokenizer (129,280 vocab)".into(), now);
        st.advance_phase(
            "Loading 40-layer slabs (HBM3e + Grace UVA)".into(),
            now + Duration::from_secs(1),
        );
        st.advance_phase(
            "Allocating MLA KV caches & SM103 scratch buffers".into(),
            now + Duration::from_secs(5),
        );
        st.advance_phase(
            "Warming SM103 B=1..16 real-KV + Engram CUDA Graphs".into(),
            now + Duration::from_secs(6),
        );
        st.seal_phase(now + Duration::from_secs(8));
        st.done = true;
        st.total_done = Some(Duration::from_millis(7900));
        let mut terminal = Terminal::new(TestBackend::new(120, 6)).unwrap();
        terminal.draw(|f| render_startup(f, &st, 0)).unwrap();
        let buffer = terminal.backend().buffer();
        let rows: Vec<String> = (0..5)
            .map(|y| {
                (0..120)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
                    .trim_end()
                    .to_string()
            })
            .collect();
        assert!(rows[0].starts_with("✓ ds · 7.9s"), "row0={:?}", rows[0]);
        assert!(rows[1].contains("Init") && rows[1].contains("129k vocab"));
        assert!(rows[2].contains("Weights") && rows[2].contains("40 layers (HBM+UVA)"));
        assert!(rows[3].contains("Memory") && rows[3].contains("1M MLA KV"));
        assert!(rows[4].contains("Warmup") && rows[4].contains("B=1,6 + DSpark graphs"));
    }

    #[test]
    fn tree_is_content_sized_and_failure_keeps_internal_phase_detail() {
        let mut st = state(Instant::now());
        // Internal steps never expand the tree beyond 5+1 lines, and failure names the exact step.
        for i in 0..20 {
            st.advance_phase(format!("Phase {i}"), Instant::now());
        }
        st.failed = Some("out of memory".into());
        let mut terminal = Terminal::new(TestBackend::new(120, 6)).unwrap();
        terminal.draw(|f| render_startup(f, &st, 0)).unwrap();
        let buffer = terminal.backend().buffer();
        let mut text = String::new();
        for y in 0..6 {
            for x in 0..120 {
                text.push_str(buffer[(x, y)].symbol());
            }
        }
        assert!(text.contains("Phase 19: out of memory"));
        assert!(text.contains("✗ ds"));
    }

    #[test]
    fn internal_steps_roll_up_into_four_stable_tree_branches() {
        let now = Instant::now();
        let mut st = state(now);
        st.advance_phase("Opening 48 safetensors shards".into(), now);
        st.advance_phase(
            "Reading / packing hot checkpoint weights (Grace staging)".into(),
            now + Duration::from_secs(1),
        );
        st.advance_phase(
            "Allocating MLA KV caches & SM103 scratch buffers".into(),
            now + Duration::from_secs(5),
        );
        st.advance_phase(
            "Warming SM103 CUDA Graphs".into(),
            now + Duration::from_secs(6),
        );
        let lines = startup_tree(&st, 0, now + Duration::from_secs(8));
        assert_eq!(lines.len(), 5);
        assert_eq!(startup_branch("Loading DeepSeek-V4.1 tokenizer"), 0);
        assert_eq!(startup_branch("Opening 48 safetensors shards"), 0);
        assert_eq!(startup_branch("Loading 40-layer slabs"), 1);
        assert_eq!(startup_branch("Allocating MLA KV caches"), 2);
        assert_eq!(startup_branch("Warming SM103 CUDA Graphs"), 3);
        let text: Vec<_> = lines.iter().map(Line::to_string).collect();
        assert!(text[1].contains("Init") && text[1].contains("1.0s"));
        assert!(text[2].contains("Weights") && text[2].contains("4.0s"));
        assert!(text[3].contains("Memory") && text[3].contains("1.0s"));
        assert!(text[4].contains("Warmup") && text[4].contains("2.0s"));
    }

    #[test]
    fn metadata_aligns_labels_and_has_one_blank_line_before_and_after() {
        let entries = vec![
            ("Engine".into(), "gb300".into()),
            ("URL".into(), "localhost".into()),
        ];
        let lines = metadata_lines("Ready", &entries, Color::Cyan);
        assert_eq!(lines.len(), 5);
        assert_eq!(lines[0].to_string(), "");
        assert_eq!(lines[1].to_string(), "◆ Ready");
        assert_eq!(lines[2].to_string(), "  Engine · gb300");
        assert_eq!(lines[3].to_string(), "  URL    · localhost");
        assert_eq!(lines[4].to_string(), "");
        assert!(lines.iter().all(|line| line.width() < 30));
    }

    #[test]
    fn boot_summary_handles_narrow_and_short_terminals() {
        let mut st = state(Instant::now());
        st.done = true;
        st.total_done = Some(Duration::from_secs(42));
        for (width, height) in [(8, 1), (1, 1), (80, 2)] {
            let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
            terminal.draw(|f| render_startup(f, &st, 0)).unwrap();
        }
    }
}

#[cfg(test)]
mod stats_panel_tests {
    use super::*;
    use ratatui::backend::TestBackend;

    fn panel() -> ServeStatsPanel {
        ServeStatsPanel {
            terminal: None,
            metrics: Arc::new(EngineMetrics::default()),
            started_at: Instant::now(),
            is_tty: false,
            events: VecDeque::new(),
            sec_buckets: VecDeque::from([SecBucket::default()]),
            all_reqs: 0, all_in_tokens: 0, all_out_tokens: 0,
            all_cached_tokens: 0, all_elapsed_ms_sum: 0.0, all_peak_conc: 0,
            all_sessions: HashSet::new(), all_dspark_steps: 0, all_dspark_accepted: 0,
        }
    }

    #[test]
    fn idle_tick_clears_live_concurrency_without_erasing_historical_peak() {
        let mut panel = panel();
        panel.metrics.requests_running.store(4, Ordering::Relaxed);
        panel.tick();
        assert_eq!(panel.sec_buckets.back().unwrap().concurrency, 4);
        panel.metrics.requests_running.store(0, Ordering::Relaxed);
        panel.tick();
        assert_eq!(panel.sec_buckets.back().unwrap().concurrency, 0);
        assert_eq!(panel.all_peak_conc, 4);
    }

    #[test]
    fn completed_request_does_not_create_a_phantom_live_stream() {
        let mut panel = panel();
        panel.record(&RequestStats {
            request_id: "test".into(), prompt_tokens: 4, cached_tokens: 0,
            output_tokens: 1, finish_reason: "stop", elapsed_ms: 1.0,
            dspark_steps: 0, dspark_accepted: 0, avg_tok_per_step: 1.0,
            draft_ms: 0.0, verify_ms: 0.0, seed_ms: 0.0,
        });
        assert_eq!(panel.sec_buckets.back().unwrap().concurrency, 0);
        assert_eq!(panel.all_peak_conc, 1);
        assert_eq!(panel.events.back().unwrap().conc_at_finish, 1);
    }

    #[test]
    fn speculative_acceptance_reports_avg_accepted_per_window_and_handles_no_drafts() {
        let mut panel = panel();
        // No speculative steps yet -> shows `—`
        let empty_1m = panel.window_row("1m", Some(Duration::from_secs(60))).to_string();
        assert!(empty_1m.contains("—"), "row={empty_1m}");

        // Record a request with 10 DSpark steps and 32 accepted draft tokens (avg 3.20)
        panel.record(&RequestStats {
            request_id: "r1".into(),
            prompt_tokens: 100,
            cached_tokens: 80,
            output_tokens: 42,
            finish_reason: "stop",
            elapsed_ms: 120.0,
            dspark_steps: 10,
            dspark_accepted: 32,
            avg_tok_per_step: 4.2,
            draft_ms: 0.0,
            verify_ms: 0.0,
            seed_ms: 0.0,
        });
        let row_1m = panel.window_row("1m", Some(Duration::from_secs(60))).to_string();
        let row_all = panel.window_row("all", None).to_string();
        assert!(row_1m.contains("3.20"), "row_1m={row_1m}");
        assert!(row_all.contains("3.20"), "row_all={row_all}");

        // Record a second request with 10 steps and 20 accepted -> combined avg 2.60
        panel.record(&RequestStats {
            request_id: "r2".into(),
            prompt_tokens: 50,
            cached_tokens: 0,
            output_tokens: 30,
            finish_reason: "stop",
            elapsed_ms: 100.0,
            dspark_steps: 10,
            dspark_accepted: 20,
            avg_tok_per_step: 3.0,
            draft_ms: 0.0,
            verify_ms: 0.0,
            seed_ms: 0.0,
        });
        let row_1m_2 = panel.window_row("1m", Some(Duration::from_secs(60))).to_string();
        assert!(row_1m_2.contains("2.60"), "row_1m_2={row_1m_2}");
    }

    #[test]
    fn zero_concurrency_renders_as_a_blank_bar() {
        let mut terminal = Terminal::new(TestBackend::new(3, 2)).unwrap();
        for data in [[2, 0, 1], [0, 0, 0]] {
            terminal.draw(|frame| render_labeled_sparkline(
                frame, frame.area(), "live", &data, 2, Color::Cyan,
            )).unwrap();
            let buffer = terminal.backend().buffer();
            assert_eq!(buffer[(1, 1)].symbol(), " ");
            if data[0] == 0 {
                assert_eq!(buffer[(0, 1)].symbol(), " ");
                assert_eq!(buffer[(2, 1)].symbol(), " ");
            }
        }
    }
}

#[cfg(test)]
mod printer_fsm_tests {
    use super::printer_fsm::*;
    use std::io::Write as _;

    #[test]
    fn reopens_second_thinking_rail_cleanly_and_closes_idempotently() {
        let s0 = PrinterState::new(ThinkingVisibility::Shown);
        let (s1, e1) = step(s0, PrinterEvent::PushReasoning("first"));
        assert!(s1.rail_open);
        assert!(matches!(e1[0], PrinterEffect::OpenThinkingRail));

        let (s2, e2) = step(s1, PrinterEvent::FinishReasoning);
        assert!(!s2.rail_open);
        assert!(matches!(
            e2.as_slice(),
            [PrinterEffect::CloseThinkingRail { needs_leading_newline: true }]
        ));

        // Second finish_reasoning is a strict no-op (no duplicate `└─`).
        let (s2b, e2b) = step(s2, PrinterEvent::FinishReasoning);
        assert_eq!(e2b.len(), 0);

        // Second thinking block MUST reopen the rail (fixes legacy `think_started` bug).
        let (s3, e3) = step(s2b, PrinterEvent::PushReasoning("second\n"));
        assert!(s3.rail_open);
        assert!(s3.at_line_start);
        assert!(matches!(e3[0], PrinterEffect::OpenThinkingRail));

        let (s4, e4) = step(s3, PrinterEvent::PushText("answer"));
        assert!(!s4.rail_open);
        assert_eq!(s4.phase, PrinterPhase::Answering);
        assert!(matches!(
            e4[0],
            PrinterEffect::CloseThinkingRail { needs_leading_newline: false }
        ));
    }

    #[test]
    fn everystate_conform_stream_printer_trace() {
        let mut s = PrinterState::new(ThinkingVisibility::Shown);
        let mut trace = Vec::new();
        let snap = |st: PrinterState| {
            serde_json::json!({
                "phase": st.phase.as_tla_str(),
                "railOpen": st.rail_open,
                "everOpenedRail": st.ever_opened_rail,
                "atLineStart": st.at_line_start,
                "showThinking": st.show_thinking.as_tla_bool(),
                "violation": "none",
            })
        };
        trace.push(serde_json::json!({ "state": snap(s) }));

        let steps: &[(&str, PrinterEvent<'_>)] = &[
            ("PushReasoning", PrinterEvent::PushReasoning("step1")),
            ("PushReasoning", PrinterEvent::PushReasoning(" done\n")),
            ("FinishReasoning", PrinterEvent::FinishReasoning),
            ("PushReasoning", PrinterEvent::PushReasoning("round2")),
            ("PushText", PrinterEvent::PushText("hello")),
            ("Finish", PrinterEvent::Finish),
        ];
        for (action, ev) in steps {
            let (next, _) = step(s, *ev);
            s = next;
            trace.push(serde_json::json!({ "action": action, "state": snap(s) }));
        }

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/StreamPrinter.tla");
        if spec_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-stream-printer-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for line in &trace {
                    writeln!(f, "{line}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-trace"])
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
    }
}

pub(crate) fn print_chat_prompt() {
    let mut out = io::stdout();
    let _ = write!(
        out,
        "\n{}{}you ❯{} ",
        SetForegroundColor(CtColor::Magenta),
        SetAttribute(Attribute::Bold),
        ResetColor
    );
    let _ = out.flush();
}
