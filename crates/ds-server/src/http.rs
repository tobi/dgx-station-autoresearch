//! Pure Monoio (`io_uring`) thread-per-core HTTP/1.1 + streaming SSE server.
//!
//! Zero Tokio, zero Axum, zero Hyper, zero Tower:
//! - Spawns `workers` dedicated OS threads (`ds-monoio-0..N`, default 4) using `SO_REUSEPORT` so
//!   the Linux kernel fans out TCP connections lock-free across independent `io_uring` rings.
//! - Eliminates Tokio's 72-thread work-stealing pool on 72-core Grace Neoverse-V2.
//! - Writes HTTP/1.1 responses and chunked SSE frames directly via `io_uring` `write_all` with
//!   zero intermediate SSE channel bounce and immediate TCP-EOF disconnect detection during prefill.

use std::cell::Cell;
use std::net::SocketAddr;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use anyhow::{Context, Result, anyhow};
use ds_engine::StreamEvent;
use monoio::io::{AsyncReadRent, AsyncWriteRentExt, OwnedReadHalf, OwnedWriteHalf, Splitable};
use monoio::net::{ListenerOpts, TcpListener, TcpStream};
use serde::Serialize;
use std::fmt::{self, Debug};

use crate::{AppState, MAX_REQUEST_BODY_BYTES};

/// Default thread-per-core Monoio `io_uring` HTTP workers on 72-core Grace GB300.
pub const DEFAULT_MONOIO_WORKERS: usize = 4;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

#[derive(Debug)]
/// One parsers HTTP/1.1 request: request line, lowercased headers, and decoded body.
pub struct HttpRequest {
    /// Upper case HTTP method (`GET`, `POST`, ...).
    pub method: String,
    /// Request target with any query string stripped.
    pub path: String,
    /// Lowercased `(name, value)` header pairs in wire order.
    pub headers: Vec<(String, String)>,
    /// Decoded request body (empty when the request carries none).
    pub body: Vec<u8>,
    /// Whether the connection may serve another request after this one.
    pub keep_alive: bool,
}

impl HttpRequest {
    /// Case-insensitive header lookup (header names are stored lowercased).
    pub fn header(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.headers
            .iter()
            .find(|(k, _)| k == &lower)
            .map(|(_, v)| v.as_str())
    }
}

/// One HTTP/1.1 response ready to be written: status line, headers, and body.
#[derive(Debug)]
pub struct HttpResponse {
    /// HTTP status code (`200`, `400`, `503`, ...).
    pub status: u16,
    /// `Content-Type` header value.
    pub content_type: &'static str,
    /// Extra response headers appmended after the standard set.
    pub extra_headers: Vec<(&'static str, &'static str)>,
    /// Response body byttes.
    pub body: Vec<u8>,
}

impl HttpResponse {
    /// Build a JSON response, replacing the body with `{}` if serialization fails.
    pub fn json<T: Serialize>(status: u16, value: &T) -> Self {
        let body = sonic_rs::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
        Self {
            status,
            content_type: "application/json",
            extra_headers: Vec::new(),
            body,
        }
    }

    /// Build a plain response with the given content type and body.
    pub fn text(status: u16, content_type: &'static str, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            content_type,
            extra_headers: Vec::new(),
            body: body.into(),
        }
    }

    /// Build a `200` `text/html` response from a static HTML body.
    pub fn html(body: &'static str) -> Self {
        Self::text(200, "text/html; charset=utf-8", body.as_bytes())
    }

    /// Add one extra response header (chainable).
    #[must_use]
    pub fn with_header(mut self, k: &'static str, v: &'static str) -> Self {
        self.extra_headers.push((k, v));
        self
    }
}

/// Reasen phrase of an HTTP status code (unknown codes fall back to `OK`).
pub fn status_reason(code: u16) -> &'static str {
    match code {
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

/// Direct `io_uring` chunked SSE writer with zero-allocation reusable frame/peer buffers
/// and live TCP-EOF disconnect detection during idle prefill.
pub struct SseWriter {
    read_half: OwnedReadHalf<TcpStream>,
    write_half: OwnedWriteHalf<TcpStream>,
    /// Reusable `io_uring` write buffer (returned on every `write_all` -> zero malloc per token!).
    frame_buf: Vec<u8>,
    /// Reusable `io_uring` scratch buffer for formatting SSE lines before chunk wrapping.
    sse_buf: Vec<u8>,
    /// Reusable `io_uring` peer-read buffer for instant TCP FIN/RST detection.
    peer_buf: Vec<u8>,
    disconnected: bool,
}

impl Debug for SseWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SseWriter")
            .field("frame_buf_len", &self.frame_buf.len())
            .field("disconnected", &self.disconnected)
            .finish_non_exhaustive()
    }
}

#[expect(
    clippy::exhaustive_enums,
    reason = "closed outcome set of `next_event`; the caller only distinguishes an engine event, a clean engine close, and a client disconnect"
)]
#[derive(Debug)]
/// Outcome of waiting for the next `OpenAI` SSE engine event.
pub enum SseNext {
    /// One engine stream event is ready to send.
    Event(StreamEvent),
    /// The engine dropped its sender cleanly (`[DONE]` already handled).
    StreamClosed,
    /// The client closed its TCP socket; the stream must stop immmediately.
    ClientDisconnected,
}

impl SseWriter {
    pub(crate) async fn start(stream: TcpStream, mut frame_buf: Vec<u8>) -> Option<Self> {
        let (read_half, mut write_half) = stream.into_split();
        frame_buf.clear();
        frame_buf.extend_from_slice(
            b"HTTP/1.1 200 OK\r\n\
Content-Type: text/event-stream\r\n\
Cache-Control: no-cache\r\n\
Connection: close\r\n\
Transfer-Encoding: chunked\r\n\
Access-Control-Allow-Origin: *\r\n\
Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
Access-Control-Allow-Headers: *\r\n\
\r\n",
        );
        let (res, returned) = write_half.write_all(frame_buf).await;
        if res.is_err() {
            return None;
        }
        Some(Self {
            read_half,
            write_half,
            frame_buf: returned,
            sse_buf: Vec::with_capacity(1024),
            peer_buf: vec![0u8; 16],
            disconnected: false,
        })
    }

    async fn write_chunk_from_sse_buf(&mut self) -> bool {
        use std::io::Write as _;
        if self.disconnected || self.sse_buf.is_empty() {
            return !self.disconnected;
        }
        let mut frame = std::mem::take(&mut self.frame_buf);
        frame.clear();
        let _ = write!(&mut frame, "{:x}\r\n", self.sse_buf.len());
        frame.extend_from_slice(&self.sse_buf);
        frame.extend_from_slice(b"\r\n");
        let (res, returned) = self.write_half.write_all(frame).await;
        self.frame_buf = returned;
        if res.is_err() {
            self.disconnected = true;
            return false;
        }
        true
    }

    /// Serialize a JSON SSE event straight into `self.sse_buf` via `sonic-rs` ARM64 NEON SIMD
    /// and write the chunk directly over `io_uring` (zero `String` heap allocation per token!).
    pub async fn send_json_event<T: Serialize>(&mut self, event: Option<&str>, value: &T) -> bool {
        self.sse_buf.clear();
        if let Some(ev) = event {
            self.sse_buf.extend_from_slice(b"event: ");
            self.sse_buf.extend_from_slice(ev.as_bytes());
            self.sse_buf.push(b'\n');
        }
        self.sse_buf.extend_from_slice(b"data: ");
        if sonic_rs::to_writer(&mut self.sse_buf, value).is_err() {
            return true;
        }
        self.sse_buf.extend_from_slice(b"\n\n");
        self.write_chunk_from_sse_buf().await
    }

    /// Emit one SSE event (`[event: <name>\n]data: <data>\n\n`) directly over `io_uring`
    /// reusing `self.sse_buf` and `self.frame_buf` (zero heap allocation per token!).
    pub async fn send_event(&mut self, event: Option<&str>, data: &str) -> bool {
        self.sse_buf.clear();
        if let Some(ev) = event {
            self.sse_buf.extend_from_slice(b"event: ");
            self.sse_buf.extend_from_slice(ev.as_bytes());
            self.sse_buf.push(b'\n');
        }
        for line in data.split('\n') {
            self.sse_buf.extend_from_slice(b"data: ");
            self.sse_buf.extend_from_slice(line.as_bytes());
            self.sse_buf.push(b'\n');
        }
        self.sse_buf.push(b'\n');
        self.write_chunk_from_sse_buf().await
    }

    /// Emit an SSE keep-alive comment frame (`: keep-alive\n\n`).
    pub async fn send_keepalive(&mut self) -> bool {
        self.sse_buf.clear();
        self.sse_buf.extend_from_slice(b": keep-alive\n\n");
        self.write_chunk_from_sse_buf().await
    }

    /// Receive the next engine event while simultaneously watching for client TCP disconnect
    /// (FIN/RST via `io_uring` read) and 15-second SSE keep-alive heartbeats!
    pub async fn next_event(&mut self, rx: &flume::Receiver<StreamEvent>) -> SseNext {
        if self.disconnected {
            return SseNext::ClientDisconnected;
        }
        loop {
            // Fast path: non-blocking check avoids registering timer/read on active decode!
            match rx.try_recv() {
                Ok(ev) => return SseNext::Event(ev),
                Err(flume::TryRecvError::Disconnected) => return SseNext::StreamClosed,
                Err(flume::TryRecvError::Empty) => {}
            }

            let peer_buf = std::mem::take(&mut self.peer_buf);
            let read_fut = self.read_half.read(peer_buf);
            let recv_fut = rx.recv_async();
            let ka_fut = monoio::time::sleep(SSE_KEEPALIVE_INTERVAL);

            monoio::select! {
                res = recv_fut => {
                    self.peer_buf = vec![0u8; 16];
                    return match res {
                        Ok(ev) => SseNext::Event(ev),
                        Err(_) => SseNext::StreamClosed,
                    };
                }
                (r, ret_buf) = read_fut => {
                    self.peer_buf = ret_buf;
                    match r {
                        Ok(0) | Err(_) => {
                            self.disconnected = true;
                            return SseNext::ClientDisconnected;
                        }
                        Ok(_) => {}
                    }
                }
                () = ka_fut => {
                    self.peer_buf = vec![0u8; 16];
                    if !self.send_keepalive().await {
                        return SseNext::ClientDisconnected;
                    }
                }
            }
        }
    }

    /// Terminate the HTTP/1.1 chunked response (`0\r\n\r\n`).
    pub async fn finish(mut self) {
        if !self.disconnected {
            let mut frame = std::mem::take(&mut self.frame_buf);
            frame.clear();
            frame.extend_from_slice(b"0\r\n\r\n");
            let _ = self.write_half.write_all(frame).await;
        }
    }
}

/// Pre-bind a standard TCP listener before loading 475 GiB of model weights so port conflicts
/// fail in <1 ms instead of after boot. Drop right before calling `spawn_monoio_server`.
///
/// # Errors
/// Returns an error if the address cannot be bound (port busy, unsupported family) or the bound
/// local address cannot be read back.
pub fn preflight_bind_addr(addr: SocketAddr) -> Result<(std::net::TcpListener, SocketAddr)> {
    let std_listener =
        std::net::TcpListener::bind(addr).with_context(|| format!("failed to bind {addr}"))?;
    let bound = std_listener.local_addr()?;
    Ok((std_listener, bound))
}

/// Handle to a running multi-worker Monoio `io_uring` HTTP/1.1 server.
///
/// Holds the bound address, the worker join handles, and the shutdown latch used to drain
/// active streams on exit.
pub struct MonoioServerHandle {
    addr: SocketAddr,
    workers: usize,
    shutdown: Arc<AtomicBool>,
    shutdown_tx: Option<flume::Sender<()>>,
    in_flight: Arc<AtomicUsize>,
    joins: Vec<JoinHandle<()>>,
}

impl Debug for MonoioServerHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MonoioServerHandle")
            .field("addr", &self.addr)
            .field("workers", &self.workers)
            .field("in_flight", &self.in_flight.load(Ordering::Relaxed))
            .field("joins", &self.joins.len())
            .finish_non_exhaustive()
    }
}

impl MonoioServerHandle {
    /// Bound local address of the worker set (concrete port when `0` was requested).
    #[inline]
    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// Number of Monoio `io_uring` workers serving this listener.
    #[inline]
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// Connections currently in fligth across all workers.
    #[inline]
    pub fn in_flight_connections(&self) -> usize {
        self.in_flight.load(Ordering::Relaxed)
    }

    /// Gracefully stop accepting new connections, close idle keep-alive sockets, drain all
    /// active streaming requests, and join every Monoio worker thread.
    pub fn shutdown_and_join(mut self) {
        let in_flight = self.in_flight.load(Ordering::Relaxed);
        tracing::info!(in_flight, workers = self.workers, "HTTP server draining active connections");
        self.shutdown.store(true, Ordering::SeqCst);
        self.shutdown_tx.take(); // dropping sender wakes every worker's shutdown_rx.recv_async()!
        for j in self.joins.drain(..) {
            let _ = j.join();
        }
        tracing::info!("HTTP server workers joined");
    }
}

impl Drop for MonoioServerHandle {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.shutdown_tx.take();
        for j in self.joins.drain(..) {
            let _ = j.join();
        }
    }
}

/// Start `workers` thread-per-core Monoio (`io_uring`) HTTP/1.1 workers bound with `SO_REUSEPORT`.
///
/// # Errors
/// Returns an error if worker 0 cannot bind the requested address (surfaced before any weight load),
/// if any worker thread cannot be spawned, or if a worker exits during binding.
pub fn spawn_monoio_server(
    addr: SocketAddr,
    state: &Arc<AppState>,
    workers: usize,
) -> Result<MonoioServerHandle> {
    let workers = workers.max(1);
    let shutdown = Arc::new(AtomicBool::new(false));
    let (shutdown_tx, shutdown_rx) = flume::bounded::<()>(1);
    let in_flight = Arc::new(AtomicUsize::new(0));
    let mut joins = Vec::with_capacity(workers);

    // Worker 0 binds first so port 0 resolves to a concrete port for workers 1..N.
    let (addr_tx, addr_rx) = std_mpsc::sync_channel::<Result<SocketAddr>>(1);
    {
        let state = Arc::clone(state);
        let shutdown = Arc::clone(&shutdown);
        let shutdown_rx = shutdown_rx.clone();
        let in_flight = Arc::clone(&in_flight);
        let j = thread::Builder::new()
            .name("ds-monoio-0".to_string())
            .spawn(move || {
                run_monoio_worker(0, addr, state, shutdown, shutdown_rx, in_flight, Some(addr_tx));
            })
            .context("spawn ds-monoio-0")?;
        joins.push(j);
    }

    let bound_addr = addr_rx
        .recv()
        .map_err(|_| anyhow!("ds-monoio-0 exited before binding {addr}"))??;

    let mut ready_rxs = Vec::with_capacity(workers.saturating_sub(1));
    for wid in 1..workers {
        let (tx, rx) = std_mpsc::sync_channel::<Result<SocketAddr>>(1);
        ready_rxs.push(rx);
        let state = Arc::clone(state);
        let shutdown = Arc::clone(&shutdown);
        let shutdown_rx = shutdown_rx.clone();
        let in_flight = Arc::clone(&in_flight);
        let j = thread::Builder::new()
            .name(format!("ds-monoio-{wid}"))
            .spawn(move || {
                run_monoio_worker(wid, bound_addr, state, shutdown, shutdown_rx, in_flight, Some(tx));
            })
            .with_context(|| format!("spawn ds-monoio-{wid}"))?;
        joins.push(j);
    }

    for (idx, rx) in ready_rxs.into_iter().enumerate() {
        let res = rx
            .recv()
            .map_err(|_| anyhow!("ds-monoio-{} exited before binding {bound_addr}", idx + 1))?;
        if let Err(e) = res {
            shutdown.store(true, Ordering::SeqCst);
            drop(shutdown_tx);
            for j in joins.drain(..) {
                let _ = j.join();
            }
            return Err(e);
        }
    }

    Ok(MonoioServerHandle {
        addr: bound_addr,
        workers,
        shutdown,
        shutdown_tx: Some(shutdown_tx),
        in_flight,
        joins,
    })
}

#[derive(Clone)]
struct LocalActive(Rc<Cell<usize>>);

impl LocalActive {
    fn new() -> Self {
        Self(Rc::new(Cell::new(0)))
    }
    fn inc(&self) {
        self.0.set(self.0.get() + 1);
    }
    fn dec(&self) {
        self.0.set(self.0.get().saturating_sub(1));
    }
    fn get(&self) -> usize {
        self.0.get()
    }
}

fn run_monoio_worker(
    wid: usize,
    addr: SocketAddr,
    state: Arc<AppState>,
    shutdown: Arc<AtomicBool>,
    shutdown_rx: flume::Receiver<()>,
    in_flight: Arc<AtomicUsize>,
    ready_tx: Option<std_mpsc::SyncSender<Result<SocketAddr>>>,
) {
    let rt_res = monoio::RuntimeBuilder::<monoio::FusionDriver>::new()
        .with_entries(1024)
        .enable_timer()
        .build();
    let mut rt = match rt_res {
        Ok(rt) => rt,
        Err(e) => {
            if let Some(tx) = ready_tx {
                let _ = tx.send(Err(anyhow!("monoio runtime init failed on worker {wid}: {e}")));
            }
            return;
        }
    };

    rt.block_on(async move {
        let opts = ListenerOpts::default().reuse_port(true).reuse_addr(true);
        let listener = match TcpListener::bind_with_config(addr, &opts) {
            Ok(l) => l,
            Err(e) => {
                if let Some(tx) = ready_tx {
                    let _ = tx.send(Err(anyhow!("monoio bind {addr} failed (worker {wid}): {e}")));
                }
                return;
            }
        };
        let bound = match listener.local_addr() {
            Ok(a) => a,
            Err(e) => {
                if let Some(tx) = ready_tx {
                    let _ = tx.send(Err(anyhow!("local_addr failed (worker {wid}): {e}")));
                }
                return;
            }
        };
        if let Some(tx) = ready_tx {
            let _ = tx.send(Ok(bound));
        }

        let local_active = LocalActive::new();

        loop {
            if shutdown.load(Ordering::SeqCst) {
                break;
            }
            let accepted = monoio::select! {
                _ = shutdown_rx.recv_async() => break,
                res = listener.accept() => res,
            };
            let (stream, _peer) = match accepted {
                Ok(v) => v,
                Err(e) => {
                    if shutdown.load(Ordering::SeqCst) {
                        break;
                    }
                    tracing::debug!(worker = wid, error = %e, "monoio accept error");
                    continue;
                }
            };
            let _ = stream.set_nodelay(true);
            let st = Arc::clone(&state);
            let sd = Arc::clone(&shutdown);
            let sdrx = shutdown_rx.clone();
            let inf = Arc::clone(&in_flight);
            let la = local_active.clone();
            la.inc();
            inf.fetch_add(1, Ordering::Relaxed);

            monoio::spawn(async move {
                struct Guard(Arc<AtomicUsize>, LocalActive);
                impl Drop for Guard {
                    fn drop(&mut self) {
                        self.0.fetch_sub(1, Ordering::Relaxed);
                        self.1.dec();
                    }
                }
                let _guard = Guard(inf, la);
                handle_connection(stream, st, sd, sdrx).await;
            });
        }

        drop(listener);
        while local_active.get() > 0 {
            monoio::time::sleep(Duration::from_millis(5)).await;
        }
    });
}

enum ReadOutcome {
    Request(HttpRequest),
    Eof,
    Error(u16, &'static str),
}

/// Parsed HTTP/1.1 request line and headers, before the body is read.
struct ParsedHead {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    content_length: Option<usize>,
    is_chunked: bool,
    keep_alive: bool,
}

impl ReadOutcome {
    /// Wrap a `(status, message)` wire error as an error outcome.
    fn from_wire((code, msg): (u16, &'static str)) -> Self {
        Self::Error(code, msg)
    }
}

/// Read until the `\r\n\r\n` header terminator, reusing `io_chunk` across every read.
async fn read_header_end(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    io_chunk: &mut Vec<u8>,
    shutdown: &AtomicBool,
    shutdown_rx: &flume::Receiver<()>,
) -> std::result::Result<usize, ReadOutcome> {
    loop {
        if let Some(pos) = find_header_end(buf) {
            return Ok(pos);
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err(ReadOutcome::Error(400, "HTTP headers exceed 64 KiB"));
        }
        if shutdown.load(Ordering::SeqCst) {
            return Err(ReadOutcome::Eof);
        }
        let chunk = std::mem::take(io_chunk);
        let (res, returned) = if buf.is_empty() {
            monoio::select! {
                _ = shutdown_rx.recv_async() => {
                    *io_chunk = vec![0u8; 4096];
                    return Err(ReadOutcome::Eof);
                }
                r = stream.read(chunk) => r,
            }
        } else {
            stream.read(chunk).await
        };
        *io_chunk = returned;
        match res {
            Ok(n) if n > 0 => buf.extend_from_slice(&io_chunk[..n]),
            _ => return Err(ReadOutcome::Eof),
        }
    }
}

/// Parse the HTTP/1.x request line and headers via `httparse`.
fn parse_head(buf: &[u8], header_end: usize) -> std::result::Result<ParsedHead, ReadOutcome> {
    let mut parsed_headers = [httparse::EMPTY_HEADER; 64];
    let mut req = httparse::Request::new(&mut parsed_headers);
    match req.parse(&buf[..header_end]) {
        Ok(httparse::Status::Complete(_)) => {}
        _ => return Err(ReadOutcome::Error(400, "Malformed HTTP/1.1 request")),
    }

    let method = req.method.unwrap_or("GET").to_string();
    let raw_target = req.path.unwrap_or("/");
    let path = raw_target.split('?').next().unwrap_or("/").to_string();
    let version = req.version.unwrap_or(1);

    let mut headers = Vec::with_capacity(req.headers.len());
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    let mut conn_close = false;
    let mut conn_keep_alive = false;

    for h in req.headers.iter() {
        let name = h.name.to_ascii_lowercase();
        let val = String::from_utf8_lossy(h.value).trim().to_string();
        if name == "content-length" {
            match val.parse::<usize>() {
                Ok(n) => content_length = Some(n),
                Err(_) => return Err(ReadOutcome::Error(400, "Invalid Content-Length")),
            }
        } else if name == "transfer-encoding" && val.to_ascii_lowercase().contains("chunked") {
            is_chunked = true;
        } else if name == "connection" {
            let lv = val.to_ascii_lowercase();
            if lv.contains("close") {
                conn_close = true;
            }
            if lv.contains("keep-alive") {
                conn_keep_alive = true;
            }
        }
        headers.push((name, val));
    }

    let keep_alive = if conn_close {
        false
    } else if version >= 1 {
        true
    } else {
        conn_keep_alive
    };

    Ok(ParsedHead {
        method,
        path,
        headers,
        content_length,
        is_chunked,
        keep_alive,
    })
}

/// Read the request body (`Content-Length` or `Transfer-Encoding: chunked`), capped at 64 MiB.
async fn read_request_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    head: &ParsedHead,
) -> std::result::Result<Vec<u8>, ReadOutcome> {
    if head.is_chunked {
        return read_chunked_body(stream, buf).await.map_err(ReadOutcome::from_wire);
    }
    let Some(cl) = head.content_length else {
        return Ok(Vec::new());
    };
    if cl > MAX_REQUEST_BODY_BYTES {
        return Err(ReadOutcome::Error(413, "Request body exceeds 64 MiB limit"));
    }
    while buf.len() < cl {
        let need = (cl - buf.len()).min(65_536);
        let chunk = vec![0u8; need];
        let (res, chunk) = stream.read(chunk).await;
        match res {
            Ok(0) => return Err(ReadOutcome::Error(400, "Unexpected EOF reading request body")),
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(_) => return Err(ReadOutcome::Eof),
        }
    }
    let body = buf[..cl].to_vec();
    buf.drain(..cl);
    Ok(body)
}

/// Read and pars one complete HTTP/1.1 request, reusing the connection's buffers.
async fn read_http_request(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
    io_chunk: &mut Vec<u8>,
    shutdown: &AtomicBool,
    shutdown_rx: &flume::Receiver<()>,
) -> ReadOutcome {
    let header_end = match read_header_end(stream, buf, io_chunk, shutdown, shutdown_rx).await {
        Ok(end) => end,
        Err(out) => return out,
    };
    let head = match parse_head(buf, header_end) {
        Ok(head) => head,
        Err(out) => return out,
    };
    // Consume the header bytes from the persistent connection buffer.
    buf.drain(..header_end);
    let body = match read_request_body(stream, buf, &head).await {
        Ok(body) => body,
        Err(out) => return out,
    };
    ReadOutcome::Request(HttpRequest {
        method: head.method,
        path: head.path,
        headers: head.headers,
        body,
        keep_alive: head.keep_alive,
    })
}

async fn read_chunked_body(
    stream: &mut TcpStream,
    buf: &mut Vec<u8>,
) -> std::result::Result<Vec<u8>, (u16, &'static str)> {
    let mut out = Vec::new();
    loop {
        // Read chunk-size line ending in \r\n
        let line_end = loop {
            if let Some(pos) = find_crlf(buf) {
                break pos;
            }
            let chunk = vec![0u8; 4096];
            let (res, chunk) = stream.read(chunk).await;
            match res {
                Ok(0) | Err(_) => return Err((400, "Unexpected EOF in chunked body")),
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        };
        let size_str = std::str::from_utf8(&buf[..line_end])
            .map_err(|_| (400, "Invalid UTF-8 chunk size"))?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let chunk_len = usize::from_str_radix(size_str, 16)
            .map_err(|_| (400, "Invalid hex chunk size"))?;
        buf.drain(..line_end + 2);
        if chunk_len == 0 {
            // Drain trailing CRLF (or trailers ending in empty line)
            loop {
                if buf.starts_with(b"\r\n") {
                    buf.drain(..2);
                    break;
                }
                if let Some(pos) = find_header_end(buf) {
                    buf.drain(..pos);
                    break;
                }
                let chunk = vec![0u8; 512];
                let (res, chunk) = stream.read(chunk).await;
                match res {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            return Ok(out);
        }
        if out.len().saturating_add(chunk_len) > MAX_REQUEST_BODY_BYTES {
            return Err((413, "Chunked request body exceeds 64 MiB limit"));
        }
        while buf.len() < chunk_len + 2 {
            let need = (chunk_len + 2 - buf.len()).min(65_536);
            let chunk = vec![0u8; need];
            let (res, chunk) = stream.read(chunk).await;
            match res {
                Ok(0) | Err(_) => return Err((400, "Unexpected EOF in chunk data")),
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        out.extend_from_slice(&buf[..chunk_len]);
        buf.drain(..chunk_len + 2);
    }
}

#[inline]
fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

#[inline]
fn find_crlf(buf: &[u8]) -> Option<usize> {
    buf.windows(2).position(|w| w == b"\r\n")
}

async fn write_http_response(
    stream: &mut TcpStream,
    wire_buf: &mut Vec<u8>,
    resp: &HttpResponse,
    keep_alive: KeepAlive,
) -> bool {
    use std::io::Write as _;
    let mut wire = std::mem::take(wire_buf);
    wire.clear();
    let conn_hdr = keep_alive.header_value();
    let _ = write!(
        &mut wire,
        "HTTP/1.1 {} {}\r\n\
Content-Type: {}\r\n\
Content-Length: {}\r\n\
Connection: {}\r\n\
Access-Control-Allow-Origin: *\r\n\
Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
Access-Control-Allow-Headers: *\r\n",
        resp.status,
        status_reason(resp.status),
        resp.content_type,
        resp.body.len(),
        conn_hdr,
    );
    for (k, v) in &resp.extra_headers {
        let _ = write!(&mut wire, "{k}: {v}\r\n");
    }
    wire.extend_from_slice(b"\r\n");
    wire.extend_from_slice(&resp.body);
    let (res, returned) = stream.write_all(wire).await;
    *wire_buf = returned;
    res.is_ok()
}

#[expect(
    clippy::exhaustive_enums,
    reason = "closed dispatch outcome set of the HTTP router; a new outcome needs a new handler in `handle_connection`"
)]
/// What one HTTP request dispatches to: a complete response or a streaming job.
pub enum DispatchResult {
    /// Complete the request with a static response.
    Response(HttpResponse),
    /// Stream `/v1/responses` SSE from the engine.
    StreamResponses(crate::ResponsesSseJob),
    /// Stream `/v1/chat/completions` SSE from the engine.
    StreamChat(crate::chat::ChatSseJob),
}

impl Debug for DispatchResult {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Response(_) => "DispatchResult::Response",
            Self::StreamResponses(_) => "DispatchResult::StreamResponses",
            Self::StreamChat(_) => "DispatchResult::StreamChat",
        })
    }
}

/// Whether an HTTP/1.1 response must keep its socket alive after the write completes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeepAlive {
    /// Emit `Connection: keep-alive` and expect another request on the same socket.
    Keep,
    /// Emit `Connection: close` and termin the connection after this response.
    Close,
}

impl KeepAlive {
    /// Header value this policy writes into `Connection:`.
    fn header_value(self) -> &'static str {
        match self {
            Self::Keep => "keep-alive",
            Self::Close => "close",
        }
    }
}

async fn handle_connection(
    mut stream: TcpStream,
    state: Arc<AppState>,
    shutdown: Arc<AtomicBool>,
    shutdown_rx: flume::Receiver<()>,
) {
    // Reusable per-connection `io_uring` buffers -> zero heap allocation per keep-alive request!
    let mut buf = Vec::with_capacity(4096);
    let mut io_chunk = vec![0u8; 4096];
    let mut wire_buf = Vec::with_capacity(4096);
    loop {
        let req =
            match read_http_request(&mut stream, &mut buf, &mut io_chunk, &shutdown, &shutdown_rx)
                .await
            {
                ReadOutcome::Request(r) => r,
                ReadOutcome::Eof => return,
                ReadOutcome::Error(code, msg) => {
                    let err =
                        crate::error_response(code, msg, "invalid_request_error", None, "bad_request");
                    let _ = write_http_response(&mut stream, &mut wire_buf, &err, KeepAlive::Close).await;
                    return;
                }
            };

        let metric_handler = if req.path.starts_with("/v1/models") {
            "/v1/models".to_string()
        } else {
            req.path.clone()
        };
        let keep_alive = if req.keep_alive && !shutdown.load(Ordering::SeqCst) {
            KeepAlive::Keep
        } else {
            KeepAlive::Close
        };

        match crate::dispatch_request(Arc::clone(&state), req).await {
            DispatchResult::Response(resp) => {
                state.engine.metrics().record_http(&metric_handler, resp.status);
                if !write_http_response(&mut stream, &mut wire_buf, &resp, keep_alive).await
                    || matches!(keep_alive, KeepAlive::Close)
                {
                    return;
                }
            }
            DispatchResult::StreamResponses(job) => {
                state.engine.metrics().record_http(&metric_handler, 200);
                if let Some(writer) = SseWriter::start(stream, wire_buf).await {
                    crate::run_responses_sse_stream(writer, job).await;
                }
                return;
            }
            DispatchResult::StreamChat(job) => {
                state.engine.metrics().record_http(&metric_handler, 200);
                if let Some(writer) = SseWriter::start(stream, wire_buf).await {
                    crate::chat::run_chat_sse_stream(writer, job).await;
                }
                return;
            }
        }
    }
}
