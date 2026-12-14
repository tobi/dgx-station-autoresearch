//! Persistent usage ledger: one JSON line per completed request, kept forever.
//!
//! The JSONL file is the single source of truth. Live servers append records from the engine's
//! stats bus; `ds usage import-journal` backfills historic `request completed` log lines. The
//! `/pi-stats` route tails the file incrementally, so records appended by any process (another
//! server, an import) show up without a restart. Only real logged counts are aggregated; the
//! landing page applies retail prices client-side from models.dev.
use std::collections::{BTreeMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use ds_engine::RequestStats;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Draft tokens proposed per `DSpark-5` verification step.
pub const SPEC_DRAFT_TOKENS_PER_STEP: u64 = 5;
/// Prompt-size bucket width, fine enough to apply any provider's long-context price tier.
const PROMPT_BUCKET_TOKENS: u64 = 1_000;
/// Timeline events older than this behind the newest completion are folded into totals.
const FINALIZE_LAG_MS: i64 = 30 * 60 * 1000;
/// Window for the peak aggregate output throughput.
const THROUGHPUT_WINDOW_S: i64 = 10;
/// Requests shorter than this are excluded from the per-request peak speed (noise).
const MIN_OUTPUT_FOR_PEAK_TPS: u64 = 256;

/// One completed request.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct UsageRecord {
    /// Completion time, Unix milliseconds.
    pub ts: i64,
    /// Request id from the engine / log line.
    pub id: String,
    /// Model that served the request.
    pub model: String,
    /// Prompt tokens admitted.
    pub prompt: u64,
    /// Prompt tokens served from the prefix cache.
    pub cached: u64,
    /// Generated tokens.
    pub output: u64,
    /// Admission-to-finish wall time.
    pub elapsed_ms: f64,
    /// Finish reason (`stop`, `length`, `canceled`, ... or `unknown` for imported logs).
    pub finish: String,
    /// `DSpark` verification steps.
    pub spec_steps: u64,
    /// Draft tokens accepted by the verifier.
    pub spec_accepted: u64,
    /// `live` (engine stats bus) or `journal` (imported log line).
    pub src: String,
}

impl UsageRecord {
    fn start_ms(&self) -> i64 {
        self.ts - ms_i64(self.elapsed_ms)
    }

    fn dedupe_key(&self) -> String {
        format!("{}@{}", self.id, self.ts)
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct Bucket {
    requests: u64,
    prompt: u64,
    cached: u64,
    output: u64,
}

impl Bucket {
    fn add(&mut self, r: &UsageRecord) {
        self.requests += 1;
        self.prompt += r.prompt;
        self.cached += r.cached.min(r.prompt);
        self.output += r.output;
    }

    fn row(self, key: i64) -> Value {
        json!([key, self.requests, self.prompt, self.cached, self.output])
    }
}

/// Exact concurrency sweep and windowed throughput over completed requests.
#[derive(Debug, Default, Clone)]
struct Timeline {
    /// Pending start/end deltas not yet folded (ms → delta).
    events: BTreeMap<i64, i64>,
    /// Pending output tokens per second (spread evenly across each request's lifetime).
    tokens: BTreeMap<i64, f64>,
    /// Everything before this instant is final.
    finalized_ms: i64,
    level: i64,
    last_ms: Option<i64>,
    busy_ms_by_level: BTreeMap<i64, i64>,
    peak_level: i64,
    window: VecDeque<(i64, f64)>,
    window_sum: f64,
    peak_tps: f64,
    newest_end: i64,
}

impl Timeline {
    fn add(&mut self, r: &UsageRecord) {
        let end = r.ts;
        let start = r.start_ms().max(self.finalized_ms).min(end);
        *self.events.entry(start).or_default() += 1;
        *self.events.entry(end).or_default() -= 1;
        let (s0, s1) = (start.div_euclid(1000), end.div_euclid(1000));
        let span = ms_f64(end - start).max(1.0);
        for sec in s0..=s1 {
            let lo = (sec * 1000).max(start);
            let hi = ((sec + 1) * 1000).min(end);
            let share = if end == start { 1.0 } else { ms_f64(hi - lo) / span };
            *self.tokens.entry(sec).or_default() += wide_f64(r.output) * share;
        }
        self.newest_end = self.newest_end.max(end);
        self.finalize(self.newest_end - FINALIZE_LAG_MS);
    }

    fn finalize(&mut self, until_ms: i64) {
        if until_ms <= self.finalized_ms {
            return;
        }
        let later = self.events.split_off(&until_ms);
        for (t, delta) in std::mem::replace(&mut self.events, later) {
            self.step(t, delta);
        }
        let later = self.tokens.split_off(&until_ms.div_euclid(1000));
        for (sec, tok) in std::mem::replace(&mut self.tokens, later) {
            self.push_second(sec, tok);
        }
        self.finalized_ms = until_ms;
    }

    fn step(&mut self, t: i64, delta: i64) {
        if let Some(last) = self.last_ms
            && self.level > 0
        {
            *self.busy_ms_by_level.entry(self.level).or_default() += t - last;
        }
        self.level += delta;
        self.peak_level = self.peak_level.max(self.level);
        self.last_ms = Some(t);
    }

    fn push_second(&mut self, sec: i64, tok: f64) {
        while let Some(&(s, v)) = self.window.front() {
            if s > sec - THROUGHPUT_WINDOW_S {
                break;
            }
            self.window.pop_front();
            self.window_sum -= v;
        }
        self.window.push_back((sec, tok));
        self.window_sum += tok;
        self.peak_tps = self.peak_tps.max(self.window_sum / wide_f64_i(THROUGHPUT_WINDOW_S));
    }

    /// Fold everything, including pending events, into a copy.
    fn settled(&self) -> Self {
        let mut t = self.clone();
        t.finalize(i64::MAX);
        t
    }
}

#[derive(Debug, Default)]
struct Aggregate {
    requests: u64,
    prompt: u64,
    cached: u64,
    output: u64,
    elapsed_ms: f64,
    spec_requests: u64,
    spec_steps: u64,
    spec_accepted: u64,
    max_request_tps: f64,
    first_ts: Option<i64>,
    last_ts: Option<i64>,
    finish: BTreeMap<String, u64>,
    sources: BTreeMap<String, u64>,
    models: BTreeMap<String, u64>,
    hourly: BTreeMap<i64, Bucket>,
    prompt_buckets: BTreeMap<u64, Bucket>,
    timeline: Timeline,
}

impl Aggregate {
    fn add(&mut self, r: &UsageRecord) {
        self.requests += 1;
        self.prompt += r.prompt;
        self.cached += r.cached.min(r.prompt);
        self.output += r.output;
        self.elapsed_ms += r.elapsed_ms.max(0.0);
        if r.spec_steps > 0 {
            self.spec_requests += 1;
            self.spec_steps += r.spec_steps;
            self.spec_accepted += r.spec_accepted;
        }
        if r.output >= MIN_OUTPUT_FOR_PEAK_TPS && r.elapsed_ms > 0.0 {
            self.max_request_tps = self.max_request_tps.max(wide_f64(r.output) / (r.elapsed_ms / 1000.0));
        }
        self.first_ts = Some(self.first_ts.map_or(r.ts, |t| t.min(r.ts)));
        self.last_ts = Some(self.last_ts.map_or(r.ts, |t| t.max(r.ts)));
        *self.finish.entry(r.finish.clone()).or_default() += 1;
        *self.sources.entry(r.src.clone()).or_default() += 1;
        *self.models.entry(r.model.clone()).or_default() += 1;
        self.hourly.entry(r.ts.div_euclid(3_600_000) * 3600).or_default().add(r);
        self.prompt_buckets.entry(r.prompt / PROMPT_BUCKET_TOKENS).or_default().add(r);
        self.timeline.add(r);
    }

    fn snapshot(&self, path: &Path) -> Value {
        let t = self.timeline.settled();
        let busy_ms: i64 = t.busy_ms_by_level.values().sum();
        let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
        json!({
            "ledger": {
                "path": path.display().to_string(),
                "first_ts": self.first_ts,
                "last_ts": self.last_ts,
                "sources": self.sources,
                "models": self.models,
            },
            "totals": {
                "requests": self.requests,
                "prompt_tokens": self.prompt,
                "cached_tokens": self.cached,
                "uncached_prompt_tokens": self.prompt - self.cached,
                "output_tokens": self.output,
                "cache_hit_rate": ratio(wide_f64(self.cached), wide_f64(self.prompt)),
                "finish": self.finish,
            },
            "speed": {
                "mean_request_tps": ratio(wide_f64(self.output), self.elapsed_ms / 1000.0),
                "max_request_tps": self.max_request_tps,
                "max_request_tps_min_output": MIN_OUTPUT_FOR_PEAK_TPS,
                "peak_aggregate_tps": t.peak_tps,
                "peak_aggregate_window_s": THROUGHPUT_WINDOW_S,
                "busy_seconds": ms_f64(busy_ms) / 1000.0,
            },
            "spec": {
                "requests": self.spec_requests,
                "steps": self.spec_steps,
                "accepted": self.spec_accepted,
                "drafted": self.spec_steps * SPEC_DRAFT_TOKENS_PER_STEP,
                "acceptance_rate": ratio(wide_f64(self.spec_accepted), wide_f64(self.spec_steps * SPEC_DRAFT_TOKENS_PER_STEP)),
                "tokens_per_step": ratio(wide_f64(self.spec_accepted + self.spec_steps), wide_f64(self.spec_steps)),
            },
            "concurrency": {
                "peak": t.peak_level,
                // Log timestamps trail completion by a few ms; ignore sub-second blips.
                "peak_sustained": t.busy_ms_by_level.iter().filter(|(_, ms)| **ms >= 1000).map(|(l, _)| *l).max().unwrap_or(0),
                "busy_seconds_by_level": t.busy_ms_by_level.iter()
                    .map(|(level, ms)| (level.to_string(), ms_f64(*ms) / 1000.0))
                    .collect::<BTreeMap<_, _>>(),
            },
            "hourly": self.hourly.iter().map(|(k, b)| b.row(*k)).collect::<Vec<_>>(),
            "prompt_bucket_tokens": PROMPT_BUCKET_TOKENS,
            "prompt_buckets": self.prompt_buckets.iter()
                .map(|(k, b)| b.row(i64::try_from(*k).unwrap_or(i64::MAX)))
                .collect::<Vec<_>>(),
            "columns": ["key", "requests", "prompt_tokens", "cached_tokens", "output_tokens"],
        })
    }
}

#[derive(Debug, Default)]
struct Tail {
    offset: u64,
    agg: Aggregate,
    bad_lines: u64,
}

/// Append-only ledger file plus an incrementally tailed aggregate.
#[derive(Debug)]
pub struct UsageLedger {
    path: PathBuf,
    writer: Mutex<File>,
    tail: Mutex<Tail>,
}

impl UsageLedger {
    /// Ledger path: `$DS_USAGE_LEDGER`, else `$XDG_STATE_HOME/ds/usage.jsonl`, else
    /// `~/.local/state/ds/usage.jsonl`. `DS_USAGE_LEDGER=off` disables recording.
    pub fn default_path() -> Option<PathBuf> {
        match std::env::var_os("DS_USAGE_LEDGER") {
            Some(v) if v == "off" => return None,
            Some(v) if !v.is_empty() => return Some(PathBuf::from(v)),
            _ => {}
        }
        let state = std::env::var_os("XDG_STATE_HOME")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/state")))?;
        Some(state.join("ds/usage.jsonl"))
    }

    /// Opens (creating if needed) the ledger and folds every existing record.
    ///
    /// # Errors
    /// Fails if the parent directory or file cannot be created or read.
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let writer = OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("open usage ledger {}", path.display()))?;
        let ledger = Arc::new(Self {
            path: path.to_path_buf(),
            writer: Mutex::new(writer),
            tail: Mutex::new(Tail::default()),
        });
        ledger.catch_up()?;
        Ok(ledger)
    }

    /// Ledger file location.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Appends one record as a single `O_APPEND` write (atomic for one line on local disks).
    ///
    /// # Errors
    /// Fails if the record cannot be written.
    pub fn append(&self, record: &UsageRecord) -> Result<()> {
        let mut line = serde_json::to_vec(record)?;
        line.push(b'\n');
        let mut file = self.writer.lock().unwrap_or_else(PoisonError::into_inner);
        file.write_all(&line)?;
        Ok(())
    }

    /// Records every engine completion on a background thread until the engine shuts down.
    pub fn spawn_recorder(self: &Arc<Self>, rx: flume::Receiver<RequestStats>, model: String) {
        let ledger = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("ds-usage-ledger".into())
            .spawn(move || {
                for stats in &rx {
                    let record = UsageRecord {
                        ts: now_ms(),
                        id: stats.request_id.clone(),
                        model: model.clone(),
                        prompt: wide_u64(stats.prompt_tokens),
                        cached: wide_u64(stats.cached_tokens),
                        output: wide_u64(stats.output_tokens),
                        elapsed_ms: stats.elapsed_ms,
                        finish: stats.finish_reason.to_string(),
                        spec_steps: wide_u64(stats.dspark_steps),
                        spec_accepted: wide_u64(stats.dspark_accepted),
                        src: "live".into(),
                    };
                    if let Err(e) = ledger.append(&record) {
                        tracing::warn!(error = %e, path = %ledger.path.display(), "usage ledger append failed");
                    }
                }
            });
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "failed to start usage ledger recorder");
        }
    }

    /// Folds any lines appended since the last call (by this or any other process).
    fn catch_up(&self) -> Result<()> {
        let mut tail = self.tail.lock().unwrap_or_else(PoisonError::into_inner);
        let mut file = File::open(&self.path)?;
        let len = file.metadata()?.len();
        if len < tail.offset {
            // Truncated or replaced: rebuild from scratch.
            *tail = Tail::default();
        }
        if len == tail.offset {
            return Ok(());
        }
        file.seek(SeekFrom::Start(tail.offset))?;
        let mut buf = Vec::new();
        file.take(len - tail.offset).read_to_end(&mut buf)?;
        // Only fold complete lines; a concurrent writer's partial line waits for the next call.
        let complete = buf.iter().rposition(|&b| b == b'\n').map_or(0, |i| i + 1);
        for line in buf[..complete].split(|&b| b == b'\n') {
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            match serde_json::from_slice::<UsageRecord>(line) {
                Ok(r) => tail.agg.add(&r),
                Err(_) => tail.bad_lines += 1,
            }
        }
        tail.offset += wide_u64(complete);
        Ok(())
    }

    /// Lifetime aggregate as JSON (catches up with the file first).
    pub fn snapshot(&self) -> Value {
        if let Err(e) = self.catch_up() {
            tracing::warn!(error = %e, path = %self.path.display(), "usage ledger read failed");
        }
        let tail = self.tail.lock().unwrap_or_else(PoisonError::into_inner);
        let mut v = tail.agg.snapshot(&self.path);
        v["ledger"]["bad_lines"] = json!(tail.bad_lines);
        v
    }
}

/// Opens the default ledger and records `engine`'s completions, for the real model only (mock
/// and probe engines never pollute lifetime usage). Failures are logged, never fatal.
pub fn attach_default(engine: &ds_engine::EngineHandle) -> Option<Arc<UsageLedger>> {
    if engine.mode() != ds_engine::EngineMode::Gb300Full {
        return None;
    }
    let path = UsageLedger::default_path()?;
    match UsageLedger::open(&path) {
        Ok(ledger) => {
            ledger.spawn_recorder(engine.subscribe_stats(), engine.model_name.clone());
            tracing::info!(path = %path.display(), "usage ledger recording");
            Some(ledger)
        }
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "usage ledger disabled");
            None
        }
    }
}

/// Outcome of a journal import.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ImportReport {
    /// New records appended.
    pub imported: u64,
    /// Lines already present in the ledger.
    pub duplicates: u64,
    /// Lines at or after the first live record (already recorded live).
    pub covered_by_live: u64,
    /// `request completed` lines that could not be parsed.
    pub unparsed: u64,
}

/// Parses one `request completed` tracing line (`journalctl -o cat` format).
pub fn parse_completed_line(line: &str, model: &str) -> Option<UsageRecord> {
    let line = strip_ansi(line);
    if !line.contains("request completed") {
        return None;
    }
    let ts = parse_rfc3339_ms(line.split_whitespace().next()?)?;
    let field = |name: &str| {
        line.split_whitespace()
            .find_map(|kv| kv.strip_prefix(name)?.strip_prefix('='))
            .map(|v| v.trim_matches('"'))
    };
    let num = |name: &str| field(name).and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
    Some(UsageRecord {
        ts,
        id: field("request_id")?.to_string(),
        model: model.to_string(),
        prompt: field("prompt_tokens")?.parse().ok()?,
        cached: num("cached_tokens"),
        output: field("output_tokens")?.parse().ok()?,
        elapsed_ms: field("elapsed_ms").and_then(|v| v.parse().ok()).unwrap_or(0.0),
        finish: "unknown".into(),
        spec_steps: num("dspark_steps"),
        spec_accepted: num("dspark_accepted"),
        src: "journal".into(),
    })
}

/// Imports `request completed` lines into the ledger, skipping duplicates and anything at or
/// after the first live-recorded record (so live and journal never double count).
///
/// # Errors
/// Fails if the ledger cannot be read or appended.
pub fn import_journal(input: impl BufRead, ledger_path: &Path, model: &str) -> Result<ImportReport> {
    let mut seen = HashSet::new();
    let mut live_from = i64::MAX;
    if ledger_path.exists() {
        for line in BufReader::new(File::open(ledger_path)?).lines() {
            if let Ok(r) = serde_json::from_str::<UsageRecord>(&line?) {
                if r.src == "live" {
                    live_from = live_from.min(r.ts);
                }
                seen.insert(r.dedupe_key());
            }
        }
    }
    let ledger = UsageLedger::open(ledger_path)?;
    let mut report = ImportReport::default();
    for line in input.lines() {
        let line = line?;
        if !line.contains("request completed") {
            continue;
        }
        let Some(r) = parse_completed_line(&line, model) else {
            report.unparsed += 1;
            continue;
        };
        if r.ts >= live_from {
            report.covered_by_live += 1;
        } else if seen.insert(r.dedupe_key()) {
            ledger.append(&r)?;
            report.imported += 1;
        } else {
            report.duplicates += 1;
        }
    }
    Ok(report)
}

fn strip_ansi(s: &str) -> std::borrow::Cow<'_, str> {
    if !s.contains('\u{1b}') {
        return s.into();
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            for c in chars.by_ref() {
                if c.is_ascii_alphabetic() {
                    break;
                }
            }
        } else {
            out.push(c);
        }
    }
    out.into()
}

/// `2026-12-12T15:26:30.221919Z` → Unix ms (UTC only, as emitted by `tracing`).
fn parse_rfc3339_ms(stamp: &str) -> Option<i64> {
    let s = stamp.strip_suffix('Z')?;
    let (date, time) = s.split_once('T')?;
    let mut ymd = date.splitn(3, '-').map(|p| p.parse::<i64>().ok());
    let (year, mo, da) = (ymd.next()??, ymd.next()??, ymd.next()??);
    let (hms, frac) = time.split_once('.').unwrap_or((time, "0"));
    let mut parts = hms.splitn(3, ':').map(|p| p.parse::<i64>().ok());
    let (hour, mi, se) = (parts.next()??, parts.next()??, parts.next()??);
    let ms = format!("{frac:0<3}").get(..3)?.parse::<i64>().ok()?;
    if !(1..=12).contains(&mo) || !(1..=31).contains(&da) || hour > 23 || mi > 59 || se > 60 {
        return None;
    }
    // Howard Hinnant's days-from-civil.
    let y = if mo <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (mo + 9) % 12;
    let doy = (153 * mp + 2) / 5 + da - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(((days * 24 + hour) * 60 + mi) * 60_000 + se * 1000 + ms)
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

fn wide_u64(v: usize) -> u64 {
    u64::try_from(v).unwrap_or(u64::MAX)
}

#[expect(clippy::cast_precision_loss, clippy::as_conversions, reason = "token counters stay far below 2^52")]
fn wide_f64(v: u64) -> f64 {
    v as f64
}

#[expect(clippy::cast_precision_loss, clippy::as_conversions, reason = "millisecond spans stay far below 2^52")]
fn ms_f64(v: i64) -> f64 {
    v as f64
}

fn wide_f64_i(v: i64) -> f64 {
    ms_f64(v)
}

#[expect(
    clippy::cast_possible_truncation,
    clippy::as_conversions,
    reason = "request durations are finite and far below i64::MAX milliseconds; NaN maps to 0"
)]
fn ms_i64(v: f64) -> i64 {
    if v.is_finite() { v.max(0.0).round() as i64 } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(id: &str, end_s: i64, elapsed_s: i64, output: u64) -> UsageRecord {
        UsageRecord {
            ts: end_s * 1000,
            id: id.into(),
            model: "m".into(),
            prompt: 10_000,
            cached: 8_000,
            output,
            elapsed_ms: ms_f64(elapsed_s * 1000),
            finish: "stop".into(),
            spec_steps: 10,
            spec_accepted: 30,
            src: "live".into(),
        }
    }

    #[test]
    fn parses_journal_line_and_timestamp() {
        let line = "2026-12-12T15:26:30.221969Z  INFO ds::ui: request completed request_id=chatcmpl-d19b prompt_tokens=56865 cached_tokens=49284 cache_hit_pct=86.7 output_tokens=1081 tps=184.9 elapsed_ms=5845.2 dspark_steps=289 dspark_accepted=791";
        let r = parse_completed_line(line, "deepseek").expect("parses");
        assert_eq!(r.ts, 1_797_089_190_221, "UTC epoch ms");
        assert_eq!((r.prompt, r.cached, r.output, r.spec_steps, r.spec_accepted), (56865, 49284, 1081, 289, 791));
        assert!((r.elapsed_ms - 5845.2).abs() < 1e-9, "elapsed parsed");
        assert_eq!(r.id, "chatcmpl-d19b");
        assert!(parse_completed_line("2026-12-12T15:26:30Z INFO request admitted", "m").is_none(), "other lines ignored");
        assert_eq!(parse_rfc3339_ms("1970-01-01T00:00:00Z"), Some(0), "epoch");
        assert_eq!(parse_rfc3339_ms("2000-03-01T00:00:00.5Z"), Some(951_868_800_500), "leap-year March");
    }

    #[test]
    fn concurrency_and_throughput_are_exact() {
        let mut agg = Aggregate::default();
        // Three requests: [0,10], [5,15], [6,8] seconds → peak 3 during [6,8].
        agg.add(&rec("a", 10, 10, 1000));
        agg.add(&rec("b", 15, 10, 1000));
        agg.add(&rec("c", 8, 2, 200));
        let v = agg.snapshot(Path::new("x"));
        assert_eq!(v["concurrency"]["peak"], 3, "peak level");
        assert_eq!(v["concurrency"]["peak_sustained"], 3, "2 s at level 3 is sustained");
        let by = &v["concurrency"]["busy_seconds_by_level"];
        assert_eq!(by["1"].as_f64(), Some(10.0), "level 1: [0,5] and [10,15]");
        assert_eq!(by["2"].as_f64(), Some(3.0), "level 2: [5,6] and [8,10]");
        assert_eq!(by["3"].as_f64(), Some(2.0), "level 3: [6,8]");
        assert_eq!(v["speed"]["busy_seconds"].as_f64(), Some(15.0), "busy union");
        // Each request streams 100 tok/s; the best 10 s window holds 1700 tokens.
        let peak = v["speed"]["peak_aggregate_tps"].as_f64().unwrap();
        assert!((peak - 170.0).abs() < 1e-6, "10s window peak {peak}");
        assert_eq!(v["totals"]["output_tokens"], 2200, "totals");
        assert_eq!(v["spec"]["drafted"], 150, "5 drafts per step");
        assert!((v["spec"]["tokens_per_step"].as_f64().unwrap() - 4.0).abs() < 1e-9, "(30+10)/10");
    }

    #[test]
    fn ledger_tails_external_appends_and_import_dedupes() {
        let dir = std::env::temp_dir().join(format!("ds-usage-test-{}", uuid::Uuid::new_v4()));
        let path = dir.join("usage.jsonl");
        let ledger = UsageLedger::open(&path).unwrap();
        assert_eq!(ledger.snapshot()["totals"]["requests"], 0, "empty");
        let journal = "\
2026-12-04T03:13:30.694683Z  INFO ds::ui: request completed request_id=a prompt_tokens=522 cached_tokens=0 cache_hit_pct=0.0 output_tokens=114 tps=100.3 elapsed_ms=1136.3 dspark_steps=0 dspark_accepted=0
2026-12-04T03:13:32.411932Z  INFO ds::ui: request completed request_id=b prompt_tokens=550 cached_tokens=248 cache_hit_pct=45.1 output_tokens=272 tps=158.7 elapsed_ms=1714.2 dspark_steps=0 dspark_accepted=0
2026-12-04T03:13:33.000000Z  INFO ds::ui: request completed request_id=broken
";
        let first = import_journal(journal.as_bytes(), &path, "m").unwrap();
        assert_eq!((first.imported, first.unparsed), (2, 1), "imported");
        let again = import_journal(journal.as_bytes(), &path, "m").unwrap();
        assert_eq!((again.imported, again.duplicates), (0, 2), "idempotent");
        // The live ledger picks up another process's appends without reopening.
        let s = ledger.snapshot();
        assert_eq!(s["totals"]["requests"], 2, "tailed");
        assert_eq!(s["totals"]["output_tokens"], 386, "tailed tokens");
        // Journal lines at/after the first live record are already counted live.
        let mut live = rec("live", 1_796_000_000, 1, 5);
        live.ts = parse_rfc3339_ms("2026-12-04T03:13:31.000000Z").unwrap();
        ledger.append(&live).unwrap();
        let fresh = dir.join("fresh.jsonl");
        std::fs::copy(&path, &fresh).unwrap();
        let with_live = import_journal(journal.as_bytes(), &fresh, "m").unwrap();
        assert_eq!((with_live.imported, with_live.duplicates, with_live.covered_by_live), (0, 1, 1), "live cutoff");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
