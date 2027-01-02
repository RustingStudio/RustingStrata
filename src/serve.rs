//! The small HTTP/1.1 subset `rustingstrata serve` speaks (std::net, one request per connection) and its chat request.

use crate::chat::{Json, Msg, tool_def};
use anyhow::{Context, bail};
use serde_json::Value;
use std::io::{BufRead, Read};
use std::path::{Path, PathBuf};

pub struct Request {
    pub method: String,
    pub path: String,
    pub host: String,
    pub auth: String,
    pub json: bool,
    /// `application/x-www-form-urlencoded`.
    pub form: bool,
    /// A reverse proxy's header is present (`Forwarded`, `X-Forwarded-*`, `X-Real-IP`): the peer address is the
    /// proxy's, not the client's.
    pub proxied: bool,
    /// `Origin` and `Access-Control-Request-Headers`, for `--cors-origin`.
    pub origin: String,
    pub cors_headers: String,
    pub body: Vec<u8>,
    /// Set by the accept loop for a streamed chat that waits in the queue (`Queued`).
    pub queued: Option<std::sync::Arc<Queued>>,
}

/// Default limit on an HTTP request body (8 MiB); raised with `serve --max-body`.
pub const MAX_BODY: usize = 8 << 20;

/// How long and how much unread request data [`drain_before_close`] discards after writing an early error response.
pub const DRAIN_TIME: std::time::Duration = std::time::Duration::from_secs(3);
pub const DRAIN_IDLE: std::time::Duration = std::time::Duration::from_millis(500);
pub const DRAIN_BYTES: usize = 64 << 20;

/// A request body exceeded its route's limit.
#[derive(Debug)]
pub struct BodyTooLarge {
    /// Claimed `Content-Length`, or the cumulative chunk bytes seen so far (`None` if adding a chunk overflowed).
    pub size: Option<usize>,
    pub limit: usize,
    pub chunked: bool,
    /// Request `Origin` header, so the error response still carries CORS lines when `--cors-origin` is set.
    pub origin: String,
}

impl std::fmt::Display for BodyTooLarge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match (self.chunked, self.size) {
            (false, Some(n)) => write!(f, "body too large: {n} bytes, limit {}", self.limit),
            (true, Some(n)) => write!(f, "body too large: at least {n} bytes, limit {}", self.limit),
            (_, None) => write!(f, "body too large: over limit {} bytes", self.limit),
        }
    }
}

impl std::error::Error for BodyTooLarge {}

/// Reads one request, with a `Content-Length` or a chunked body (`Transfer-Encoding: chunked`, which wins when both
/// are present). Headers are capped at 64 KiB and the body at [`MAX_BODY`] (8 MiB).
pub fn read_request(r: &mut impl BufRead) -> anyhow::Result<Request> { read_request_with(r, &|_| false) }

/// [`read_request`], but a saved chat may be 256 MiB and a sandbox file 48 MiB when `big` passes the request's head
/// (its body still empty): the caller's guard, so a stranger cannot make the server hold that much.
pub fn read_request_with(r: &mut impl BufRead, big: &dyn Fn(&Request) -> bool) -> anyhow::Result<Request> {
    read_request_limited(r, MAX_BODY, big)
}

/// [`read_request_with`] with a caller-supplied default body cap (`max_body`, from `--max-body`). Saved chats and
/// sandbox files keep at least 256 MiB and 48 MiB when `big` passes.
pub fn read_request_limited(r: &mut impl BufRead, max_body: usize, big: &dyn Fn(&Request) -> bool) -> anyhow::Result<Request> {
    let mut h = r.take(64 << 10);
    let mut line = String::new();
    h.read_line(&mut line)?;
    let mut it = line.split_whitespace();
    let (method, path) = (it.next().context("empty request")?.to_string(), it.next().context("no path")?.to_string());
    let (mut len, mut host, mut auth, mut json, mut form, mut proxied, mut chunked) = (0, String::new(), String::new(), false, false, false, false);
    let (mut origin, mut cors_headers) = (String::new(), String::new());
    loop {
        line.clear();
        if h.read_line(&mut line)? == 0 { bail!("headers cut off or too long"); }
        let l = line.trim_end();
        if l.is_empty() { break; }
        let Some((k, v)) = l.split_once(':') else { continue };
        let (k, v) = (k.to_ascii_lowercase(), v.trim());
        match k.as_str() {
            "content-length" => len = v.parse().context("bad Content-Length")?,
            "transfer-encoding" => chunked = v.to_ascii_lowercase().contains("chunked"),
            "host" => host = v.to_string(),
            "authorization" => auth = v.to_string(),
            // The Anthropic API's key header (Claude Code with ANTHROPIC_API_KEY).
            "x-api-key" if auth.is_empty() => auth = format!("Bearer {v}"),
            "content-type" => {
                let ty = v.split(';').next().unwrap_or_default().trim();
                json = ty.eq_ignore_ascii_case("application/json");
                form = ty.eq_ignore_ascii_case("application/x-www-form-urlencoded");
            }
            "forwarded" | "x-real-ip" => proxied = true,
            "origin" => origin = v.to_string(),
            "access-control-request-headers" => cors_headers = v.to_string(),
            _ if k.starts_with("x-forwarded-") => proxied = true,
            _ => {}
        }
    }
    // A saved chat holds its images, and a file for the sandbox may be 32 MB as base64: those two routes take more,
    // but only from someone the guard lets in.
    let mut q = Request { method, path, host, auth, json, form, proxied, origin, cors_headers, body: Vec::new(), queued: None };
    let max: usize = match q.path.split('?').next().unwrap_or_default() {
        "/api/chat" if q.method == "POST" && big(&q) => max_body.max(256 << 20),
        "/api/sandbox/file" if q.method == "POST" && big(&q) => max_body.max(48 << 20),
        _ => max_body,
    };
    // Never sized up front: memory follows the bytes that arrive, not the size the client claims. A short body is
    // still io's UnexpectedEof, the error `read_exact` gave.
    let mut body = Vec::new();
    if chunked {
        // Each chunk: a hex size (extensions after ';' are ignored), CRLF, the bytes, CRLF. Size 0 ends the body;
        // trailer lines after it are read and dropped.
        loop {
            line.clear();
            if r.by_ref().take(1 << 10).read_line(&mut line)? == 0 { bail!("chunked body cut off"); }
            let n = usize::from_str_radix(line.split(';').next().unwrap_or_default().trim(), 16).context("bad chunk size")?;
            if n == 0 { break; }
            if n > max - body.len() {
                return Err(BodyTooLarge { size: body.len().checked_add(n), limit: max, chunked: true, origin: q.origin }.into());
            }
            let at = body.len();
            r.by_ref().take(n as u64).read_to_end(&mut body)?;
            if body.len() != at + n { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "chunked body cut off").into()); }
            line.clear();
            r.by_ref().take(1 << 10).read_line(&mut line)?;
            if !line.trim_end().is_empty() { bail!("bad chunk end"); }
        }
        let mut t = r.by_ref().take(64 << 10);
        loop {
            line.clear();
            if t.read_line(&mut line)? == 0 || line.trim_end().is_empty() { break; }
        }
    } else {
        if len > max {
            return Err(BodyTooLarge { size: Some(len), limit: max, chunked: false, origin: q.origin }.into());
        }
        r.by_ref().take(len as u64).read_to_end(&mut body)?;
        if body.len() != len { return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof, "body cut off").into()); }
    }
    if q.json && body.starts_with(b"\xef\xbb\xbf") { body.drain(..3); }
    q.body = body;
    Ok(q)
}

/// Finishes an early error response without triggering TCP RST (RFC 9112 §9.6): shuts down the write half so the
/// client receives the response and FIN, then reads and discards in-flight request bytes until the peer closes, goes
/// quiet for `idle`, or reaches `max_bytes` or `max_time`.
pub fn drain_before_close(
    c: &std::net::TcpStream,
    max_bytes: usize,
    max_time: std::time::Duration,
    idle: std::time::Duration,
) {
    let _ = c.shutdown(std::net::Shutdown::Write);
    if max_bytes == 0 || max_time.is_zero() || idle.is_zero() { return; }
    let end = std::time::Instant::now() + max_time;
    let mut buf = [0u8; 16 << 10];
    let mut drained = 0usize;
    while drained < max_bytes {
        let left = end.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() { break; }
        if c.set_read_timeout(Some(left.min(idle).max(std::time::Duration::from_millis(1)))).is_err() { break; }
        let want = buf.len().min(max_bytes - drained);
        match (&*c).read(&mut buf[..want]) {
            Ok(0) => break,
            Ok(n) => drained += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

/// How long a whole request (headers and body) may take to arrive: an 8 MiB body still gets through at about 70 KB/s.
pub const REQUEST_TIME: std::time::Duration = std::time::Duration::from_secs(120);

/// A connection read until `end`, which the accept loop sets `REQUEST_TIME` ahead (the error names that limit). Each
/// read still waits at most 30 s for the next byte, but that alone let a client that sends a byte every 29 s hold its
/// connection, and a place in `--max-waiting`, for as long as it liked.
pub struct Deadline<'a> { c: &'a std::net::TcpStream, end: std::time::Instant }

impl<'a> Deadline<'a> {
    pub fn new(c: &'a std::net::TcpStream, end: std::time::Instant) -> Self { Deadline { c, end } }
}

impl Read for Deadline<'_> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        use std::io::{Error, ErrorKind};
        let late = || Error::new(ErrorKind::TimedOut, format!("the request did not arrive within {} s", REQUEST_TIME.as_secs()));
        let left = self.end.saturating_duration_since(std::time::Instant::now());
        // `set_read_timeout` refuses a zero duration.
        if left.is_zero() { return Err(late()); }
        let wait = left.min(std::time::Duration::from_secs(30));
        self.c.set_read_timeout(Some(wait))?;
        // A read that waited for all the time left ran into `end` (Unix reports WouldBlock, Windows TimedOut).
        self.c.read(b).map_err(|e| if wait == left && matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) { late() } else { e })
    }
}

/// `POST /v1/vram`'s body, `{"reserve_mib": N}`: the VRAM to keep free in bytes, or `None` for `null` or no key (the
/// `--vram-margin` each device loaded with). A number past what fits saturates, which shrinks the cache to its floor.
pub fn vram_reserve_request(body: &[u8]) -> anyhow::Result<Option<usize>> {
    let v: Value = serde_json::from_slice(body).context("the body must be JSON, as {\"reserve_mib\": 4096}")?;
    match &v["reserve_mib"] {
        Value::Null => Ok(None),
        r => r.as_u64().map(|n| Some(usize::try_from(n).unwrap_or(usize::MAX).saturating_mul(1 << 20)))
            .context("reserve_mib: a whole number of MiB, 0 or more, or null"),
    }
}

/// A slot file name (`POST /slots/{id}`): letters, digits, `-`, `_` and `.`, not starting with `.`, so it stays
/// inside `--slot-save-path`.
pub fn plain_file_name(f: &str) -> bool {
    !f.is_empty() && f.len() <= 255 && !f.starts_with('.') && f.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
}

/// Host header check against DNS rebinding: a loopback name, the host the server was bound to, or a name the user
/// explicitly allowed (`--allowed-hosts` / `STRATA_ALLOWED_HOSTS`).
pub fn host_ok(host: &str, bound: &str, allowed: &[String]) -> bool {
    let name = |s: &str| {
        let s = s.trim();
        s.rsplit_once(':').filter(|(_, p)| p.parse::<u16>().is_ok()).map_or(s, |x| x.0).trim_end_matches('.').to_ascii_lowercase()
    };
    let n = name(host);
    !n.is_empty() && (matches!(n.as_str(), "localhost" | "127.0.0.1" | "[::1]") || n == name(bound) || allowed.iter().any(|a| name(a) == n))
}

/// Whether the client closed the connection (it sends nothing more after its request).
pub fn gone(c: &std::net::TcpStream) -> bool {
    if c.set_nonblocking(true).is_err() { return false; }
    let r = c.peek(&mut [0]);
    let _ = c.set_nonblocking(false);
    match r { Ok(n) => n == 0, Err(e) => e.kind() != std::io::ErrorKind::WouldBlock }
}

/// Only installed for the duration of a server prefill. The parallel scheduler owns the
/// GPU thread, so its request thread polls the socket and hands it a flag instead.
pub enum PrefillWatch {
    Socket(std::net::TcpStream),
    Closed,
    Flag(std::sync::Arc<std::sync::atomic::AtomicBool>),
}

thread_local! {
    static WATCH: std::cell::RefCell<Option<PrefillWatch>> = const { std::cell::RefCell::new(None) };
}

#[derive(Debug)]
pub struct ClientGone;
impl std::fmt::Display for ClientGone {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str("client closed the connection") }
}
impl std::error::Error for ClientGone {}

impl PrefillWatch {
    pub fn socket(c: &std::net::TcpStream) -> std::io::Result<Self> { c.try_clone().map(Self::Socket) }

    /// Keep a cancellation local to this prompt, including on an error or panic. A forward
    /// that normally returns plain logits may stop at a chunk boundary without producing
    /// logits. Check again here before the caller can start decode or publish a cache hit.
    pub fn run<T>(self, f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
        struct Restore(Option<PrefillWatch>);
        impl Drop for Restore {
            fn drop(&mut self) { WATCH.set(self.0.take()); }
        }
        let _restore = Restore(WATCH.replace(Some(self)));
        check_prefill()?;
        let result = f()?;
        check_prefill()?;
        Ok(result)
    }
}

pub(crate) fn prefill_cancelled() -> bool {
    WATCH.with_borrow_mut(|watch| {
        let cancelled = match watch {
            None => false,
            Some(PrefillWatch::Closed) => return true,
            Some(PrefillWatch::Socket(c)) => gone(c),
            Some(PrefillWatch::Flag(flag)) => flag.load(std::sync::atomic::Ordering::Relaxed),
        };
        // A socket error may be reported just once. Never hand partial logits to decode.
        if cancelled { *watch = Some(PrefillWatch::Closed); }
        cancelled
    })
}

pub(crate) fn check_prefill() -> anyhow::Result<()> {
    if prefill_cancelled() { return Err(ClientGone.into()); }
    Ok(())
}

/// The longest time a stream sends nothing.
const KEEP: std::time::Duration = std::time::Duration::from_secs(15);

/// The error text for a prompt longer than the context. Clients that compact a conversation when it overflows (Pi, and
/// others with the same patterns) look for these words: "prompt is too long" (Anthropic) and "exceeds the available
/// context size" (llama.cpp server) (issue #130).
pub fn too_long(prompt: usize, limit: usize) -> String {
    too_long_for(prompt, limit, "raise --ctx")
}

/// `too_long` with what is in the way: a card without room for the rows of a longer context.
pub fn too_long_for(prompt: usize, limit: usize, why: impl std::fmt::Display) -> String {
    format!("prompt is too long: {prompt} tokens, the limit is {limit} (the request exceeds the available context size; {why})")
}

/// One untimed 512-token prefill at load (`STRATA_WARMUP=0` skips it); `prefill` feeds the tokens and resets the
/// model. A MoE model larger than free RAM otherwise reads its CPU experts off the drive one page fault at a time
/// during the first request (GigaChat 4: 33 tok/s instead of ~400); this fills the VRAM expert cache and the page
/// cache before a request waits on them.
pub fn warm_up(tok: &crate::tokenizer::Tokenizer, prefill: impl FnOnce(&[u32])) -> anyhow::Result<()> {
    try_warm_up(tok, |ids| { prefill(ids); Ok(()) })
}

pub fn try_warm_up(tok: &crate::tokenizer::Tokenizer, prefill: impl FnOnce(&[u32]) -> anyhow::Result<()>) -> anyhow::Result<()> {
    if std::env::var("STRATA_WARMUP").as_deref() == Ok("0") { return Ok(()); }
    let t = std::time::Instant::now();
    let text = "The river town woke before dawn. Fishermen checked their nets, bakers lit ovens, and a clockmaker argued with his apprentice about gears, tides and the price of brass. ";
    let ids: Vec<u32> = tok.encode(&text.repeat(16))?.into_iter().take(512).collect();
    prefill(&ids)?;
    crate::say!("warm-up: {} tokens in {:.1} s", ids.len(), t.elapsed().as_secs_f32());
    Ok(())
}

/// Runs `f`, the prefill of a request. For a stream, whose response head is written before the call, an SSE comment
/// goes out every 15 s until `f` returns, so a client that waits a limited time for the next byte keeps waiting
/// through a long prompt (`f` must not write to `c`).
pub fn alive<T>(c: &std::net::TcpStream, stream: bool, f: impl FnOnce() -> T) -> T { alive_every(c, stream.then_some(KEEP), f) }

/// `alive` for a stream that asked for `return_progress`: while `f` runs, `chunk` (a `chat.completion.chunk`) goes
/// out with llama.cpp's `prompt_progress` each time more of the `total` prompt tokens have been read, the last one
/// with `processed == total` when `f` succeeds (`Prefilled`). When it fails, the last count that was really read
/// stays. Comments keep a quiet stream open as in `alive` (`f` must not write to `c`).
pub fn alive_progress<T: Prefilled>(c: &std::net::TcpStream, total: usize, mut chunk: Value, f: impl FnOnce() -> T) -> T {
    use std::io::Write;
    use std::sync::mpsc::RecvTimeoutError;
    crate::term::reuse_reset();
    let (tx, rx) = std::sync::mpsc::channel::<bool>();
    std::thread::scope(|s| {
        s.spawn(move || {
            let mut c = c;
            let start = std::time::Instant::now();
            let (mut wrote, mut sent) = (start, None);
            loop {
                // `f` returned (or panicked: disconnected). One more look, so the final count goes out.
                let msg = rx.recv_timeout(std::time::Duration::from_millis(100));
                let done = msg != Err(RecvTimeoutError::Timeout);
                // A prompt that was read whole is complete: not every model's prefill loop counts its last token.
                // After a failure the count stays what was really read.
                let whole = msg == Ok(true);
                let now = crate::term::reuse_progress()
                    .map(|(cache, read)| (cache, if whole { total } else { (cache + read).min(total) }));
                let ok = if let Some((cache, processed)) = now.filter(|_| now != sent) {
                    sent = now;
                    wrote = std::time::Instant::now();
                    chunk["prompt_progress"] = serde_json::json!({"total": total, "cache": cache,
                        "processed": processed, "time_ms": start.elapsed().as_millis() as u64});
                    write!(c, "data: {chunk}\n\n").is_ok()
                } else if !done && wrote.elapsed() >= KEEP {
                    wrote = std::time::Instant::now();
                    c.write_all(b": keep-alive\n\n").is_ok()
                } else {
                    true
                };
                if done || !ok { break; }
            }
        });
        let r = f();
        let _ = tx.send(r.read_whole());
        r
    })
}

/// What `alive_progress` needs to know of a finished prompt phase: whether all of the prompt was read.
pub trait Prefilled {
    fn read_whole(&self) -> bool;
}

impl<T, E> Prefilled for Result<T, E> {
    fn read_whole(&self) -> bool { self.is_ok() }
}

// Prefill that cannot fail returns its logits (a failure there panics, which `alive_progress` takes as a failed read).
impl Prefilled for Vec<f32> {
    fn read_whole(&self) -> bool { true }
}

impl Prefilled for (usize, Vec<f32>) {
    fn read_whole(&self) -> bool { true }
}

/// The prompt phase of a model with its own chat (`Own`): `alive_progress` if the request asked for it, else `alive`.
/// `f` says how much it takes from the cache with `term::reused`, before it reads the rest.
pub fn alive_prompt<T: Prefilled>(c: &std::net::TcpStream, q: &ChatRequest, model: &str, total: usize, f: impl FnOnce() -> T) -> T {
    if q.stream && q.return_progress {
        let first = serde_json::json!({"object": "chat.completion.chunk", "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant", "content": null}, "finish_reason": null}]});
        alive_progress(c, total, first, f)
    } else {
        alive(c, q.stream, f)
    }
}

/// Like `alive_prompt`, with disconnect checks at the model's chunk boundaries.
pub(crate) fn read_prompt<T>(c: &std::net::TcpStream, q: &ChatRequest, model: &str, total: usize,
    f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
    alive_prompt(c, q, model, total, || PrefillWatch::socket(c)?.run(f))
}

/// A streamed chat in the queue of a model that answers one request at a time (a model outside the main engine,
/// such as Inkling 2). After `QUEUE_HEAD` in the queue its response head goes out, then `: keep-alive` every 15 s,
/// so a client with a time limit for the head (OpenCode) waits for its turn instead of giving up. `take` ends that
/// when the model picks the request; the thread also ends when the request is dropped.
pub struct Queued { picked: std::sync::Mutex<bool>, cv: std::sync::Condvar, head: std::sync::atomic::AtomicBool }

pub const QUEUE_HEAD: std::time::Duration = std::time::Duration::from_secs(10);

impl Queued {
    pub fn start(c: &std::net::TcpStream) -> std::io::Result<std::sync::Arc<Queued>> {
        use std::io::Write;
        let q = std::sync::Arc::new(Queued { picked: Default::default(), cv: Default::default(), head: Default::default() });
        let (w, mut c) = (std::sync::Arc::downgrade(&q), c.try_clone()?);
        std::thread::spawn(move || {
            let mut wait = QUEUE_HEAD;
            while let Some(q) = w.upgrade() {
                let (g, _) = q.cv.wait_timeout_while(q.picked.lock().unwrap(), wait, |p| !*p).unwrap();
                // A dropped request leaves only this thread's reference: write nothing for it.
                if *g || std::sync::Arc::strong_count(&q) == 1 { return; }
                // Written under the lock, so `take` returns after a write in progress.
                let out = if q.head.swap(true, std::sync::atomic::Ordering::Relaxed) { c.write_all(b": keep-alive\n\n") } else { c.write_all(sse_head(&c).as_bytes()) };
                if out.is_err() { return; }
                wait = KEEP;
            }
        });
        Ok(q)
    }
    /// The model picked the request: stops the thread. True when the response head is already out.
    pub fn take(&self) -> bool {
        *self.picked.lock().unwrap() = true;
        self.cv.notify_all();
        self.head.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// The response head of a streamed chat.
pub fn sse_head(c: &std::net::TcpStream) -> String {
    format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-store\r\nConnection: close\r\n{}\r\n", cors(c))
}

/// Time of the first call in nanoseconds, shared by all requests.
static STARTED: std::sync::OnceLock<u128> = std::sync::OnceLock::new();
/// Counter of tool calls in this process.
static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Include the process id for servers starting on the same clock tick.
pub fn call_id() -> String {
    let started = *STARTED.get_or_init(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos()));
    call_id_at(started, std::process::id(), CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
}

fn call_id_at(started: u128, pid: u32, n: u64) -> String {
    format!("call_{started:x}_{pid:x}_{n:x}")
}

/// `--cors-origin`: the origins whose pages may call the server (`*` for any). Not set: no CORS headers.
pub static CORS_ORIGINS: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();

/// The CORS header lines (each ending in CRLF) for a request from `origin`; empty when `--cors-origin` is not set or
/// does not name it. `requested` is the preflight's `Access-Control-Request-Headers`, allowed besides the key headers.
pub fn cors_lines(origin: &str, requested: &str) -> String {
    CORS_ORIGINS.get().map_or_else(String::new, |a| cors_lines_for(a, origin, requested))
}

fn cors_lines_for(allowed: &[String], origin: &str, requested: &str) -> String {
    let o = if allowed.iter().any(|a| a == "*") { "*" } else if !origin.is_empty() && allowed.iter().any(|a| a == origin) { origin } else { return String::new() };
    let extra = if requested.is_empty() { String::new() } else { format!(", {requested}") };
    format!("Access-Control-Allow-Origin: {o}\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
        Access-Control-Allow-Headers: Authorization, Content-Type, x-api-key{extra}\r\nAccess-Control-Max-Age: 600\r\nVary: Origin\r\n")
}

/// The CORS lines of each open connection's request, by peer address: the response heads are written in many
/// places, each takes its connection's lines (`cors`) once, as every connection carries one response.
static CORS_CONNS: std::sync::Mutex<Option<std::collections::HashMap<std::net::SocketAddr, String>>> = std::sync::Mutex::new(None);

/// Keeps `r`'s CORS lines for the response head of connection `c` (nothing when `--cors-origin` is not set).
pub fn cors_keep(c: &std::net::TcpStream, r: &Request) {
    let lines = cors_lines(&r.origin, "");
    if lines.is_empty() { return }
    let Ok(p) = c.peer_addr() else { return };
    let mut m = CORS_CONNS.lock().unwrap();
    let m = m.get_or_insert_default();
    // ponytail: a connection whose head was never written leaves its entry; the cap bounds that.
    if m.len() > 4096 { m.clear(); }
    m.insert(p, lines);
}

/// The CORS lines kept for connection `c` (`cors_keep`), taken for its response head; empty without them.
pub fn cors(c: &std::net::TcpStream) -> String {
    if CORS_ORIGINS.get().is_none() { return String::new() }
    c.peer_addr().ok().and_then(|p| CORS_CONNS.lock().unwrap().as_mut()?.remove(&p)).unwrap_or_default()
}

/// `alive` with the time between two comments (`None`: no stream, nothing is written).
pub fn alive_every<T>(c: &std::net::TcpStream, every: Option<std::time::Duration>, f: impl FnOnce() -> T) -> T {
    use std::io::Write;
    let Some(every) = every else { return f() };
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|s| {
        // The end of `f` drops `tx`, which ends the wait at once.
        s.spawn(move || { let mut c = c; while rx.recv_timeout(every) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) && c.write_all(b": keep-alive\n\n").is_ok() {} });
        let r = f();
        drop(tx);
        r
    })
}

/// What a stream writes while its text is held back (the body of a tool call): an SSE comment when `last` is 15 s
/// old, so a client that gives up after some minutes without a byte (undici: 300 s) keeps reading. False when the
/// client is gone.
pub fn held(c: &mut impl std::io::Write, last: &mut std::time::Instant) -> bool {
    if last.elapsed() < KEEP { return true; }
    *last = std::time::Instant::now();
    c.write_all(b": keep-alive\n\n").is_ok()
}

/// `Authorization` header check for `--api-key`, without an early exit on the first differing byte.
/// The chat page of `serve`.
pub const PAGE: &str = include_str!("web/index.html");

/// The KaTeX files the chat page needs to show math in replies, by the path they are served at. Embedded like the
/// page itself, so the server stays one file that works without the network.
pub const KATEX: &[(&str, &str, &[u8])] = &[
    ("katex.min.js", "application/javascript; charset=utf-8", include_bytes!("web/katex/katex.min.js")),
    ("katex.min.css", "text/css; charset=utf-8", include_bytes!("web/katex/katex.min.css")),
    ("fonts/KaTeX_AMS-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_AMS-Regular.woff2")),
    ("fonts/KaTeX_Caligraphic-Bold.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Caligraphic-Bold.woff2")),
    ("fonts/KaTeX_Caligraphic-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Caligraphic-Regular.woff2")),
    ("fonts/KaTeX_Fraktur-Bold.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Fraktur-Bold.woff2")),
    ("fonts/KaTeX_Fraktur-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Fraktur-Regular.woff2")),
    ("fonts/KaTeX_Main-Bold.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Main-Bold.woff2")),
    ("fonts/KaTeX_Main-BoldItalic.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Main-BoldItalic.woff2")),
    ("fonts/KaTeX_Main-Italic.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Main-Italic.woff2")),
    ("fonts/KaTeX_Main-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Main-Regular.woff2")),
    ("fonts/KaTeX_Math-BoldItalic.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Math-BoldItalic.woff2")),
    ("fonts/KaTeX_Math-Italic.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Math-Italic.woff2")),
    ("fonts/KaTeX_SansSerif-Bold.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_SansSerif-Bold.woff2")),
    ("fonts/KaTeX_SansSerif-Italic.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_SansSerif-Italic.woff2")),
    ("fonts/KaTeX_SansSerif-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_SansSerif-Regular.woff2")),
    ("fonts/KaTeX_Script-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Script-Regular.woff2")),
    ("fonts/KaTeX_Size1-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Size1-Regular.woff2")),
    ("fonts/KaTeX_Size2-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Size2-Regular.woff2")),
    ("fonts/KaTeX_Size3-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Size3-Regular.woff2")),
    ("fonts/KaTeX_Size4-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Size4-Regular.woff2")),
    ("fonts/KaTeX_Typewriter-Regular.woff2", "font/woff2", include_bytes!("web/katex/fonts/KaTeX_Typewriter-Regular.woff2")),
];

/// What a chat of a model outside the main engine did, for the server's log and statistics.
pub struct Done {
    pub prompt: usize,
    pub cached: usize,
    pub completion: usize,
    pub prefill_s: f64,
    pub finish: &'static str,
    /// Speculative drafts `(kind, proposed, accepted)` for this request, when any were proposed.
    pub drafts: Option<(&'static str, usize, usize)>,
}

impl Done {
    /// The llama-server `timings` block of this reply; `t` is when its prefill started.
    pub fn timings(&self, t: std::time::Instant) -> Value {
        let decode_ms = (t.elapsed().as_secs_f64() - self.prefill_s).max(0.0) * 1e3;
        timings(self.prompt, self.cached, self.completion, self.prefill_s * 1e3, decode_ms, self.drafts.map(|(_, proposed, accepted)| (proposed, accepted)))
    }
}

/// Primary model-based speculative drafter attached to a runner, paired with optional n-gram/suffix drafting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftModel {
    None,
    Mtp,
    DFlash,
    External,
    Dspark,
}

/// Whether an optional `NgramDrafter` is actively enabled.
pub fn ngram_enabled(ng: Option<&crate::ngram::NgramDrafter>) -> bool {
    ng.is_some_and(|n| n.cfg.is_enabled())
}

/// Label for speculative draft acceptance logs across both the main GPU engine and `Runner::Own` architectures.
pub fn draft_kind(model: DraftModel, ngram: bool) -> &'static str {
    match (model, ngram) {
        (DraftModel::DFlash, true) => "FlashCascade (DFlash + suffix/ngram)",
        (DraftModel::DFlash, false) => "DFlash",
        (DraftModel::External, true) => "FlashCascade (external draft + suffix/ngram)",
        (DraftModel::External, false) => "external draft",
        (DraftModel::Dspark, true) => "DSpark + speculative ngram",
        (DraftModel::Dspark, false) => "DSpark",
        (DraftModel::Mtp | DraftModel::None, true) => "speculative ngram",
        (DraftModel::Mtp, false) => "MTP",
        (DraftModel::None, false) => "speculative",
    }
}

/// Per-request speculative draft counts `(kind, proposed, accepted)` from cumulative `(proposed, accepted)`
/// counters before and after one request, or `None` when no drafts were proposed.
pub fn draft_delta(kind: &'static str, before: (usize, usize), after: (usize, usize)) -> Option<(&'static str, usize, usize)> {
    let proposed = after.0.saturating_sub(before.0);
    (proposed > 0).then(|| (kind, proposed, after.1.saturating_sub(before.1).min(proposed)))
}

/// Suffix appended to `serve`'s `done:` log line when speculative drafts were proposed.
pub fn format_drafts_suffix(drafts: Option<(&str, usize, usize)>) -> String {
    match drafts {
        Some((kind, proposed, accepted)) if proposed > 0 => {
            format!(", {kind} drafts accepted {accepted}/{proposed} ({:.1}%)", 100.0 * accepted as f64 / proposed as f64)
        }
        _ => String::new(),
    }
}

/// The `timings` block llama-server puts in its responses. llama-swap and other OpenAI-compatible clients read it for
/// prefill/decode rates. `prompt_n` is the uncached part of the prompt and `cache_n` the part served from cache, as in
/// llama-server. `drafts` is `(proposed, accepted)` when the reply proposed speculative drafts; it is then reported as
/// `draft_n` and `draft_n_accepted`, the names llama-server uses for the same counters.
pub fn timings(prompt: usize, cached: usize, completion: usize, prefill_ms: f64, decode_ms: f64, drafts: Option<(usize, usize)>) -> Value {
    let prompt_n = prompt.saturating_sub(cached);
    let per_token_ms = |ms: f64, n: usize| if n == 0 { 0.0 } else { ms / n as f64 };
    let per_second = |ms: f64, n: usize| if ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 };
    let mut v = serde_json::json!({
        "prompt_n": prompt_n,
        "prompt_ms": prefill_ms,
        "prompt_per_token_ms": per_token_ms(prefill_ms, prompt_n),
        "prompt_per_second": per_second(prefill_ms, prompt_n),
        "predicted_n": completion,
        "predicted_ms": decode_ms,
        "predicted_per_token_ms": per_token_ms(decode_ms, completion),
        "predicted_per_second": per_second(decode_ms, completion),
        "cache_n": cached,
    });
    if let Some((proposed, accepted)) = drafts {
        v["draft_n"] = proposed.into();
        v["draft_n_accepted"] = accepted.into();
    }
    v
}

/// What goes out for a chat request that failed: a `400` response, or, when the head of its stream is out already, one
/// line, the stream's last (no `[DONE]`, as after an error of the main engine).
pub fn error_reply(c: &std::net::TcpStream, head_out: bool, err: &anyhow::Error) -> String {
    let b = serde_json::json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}).to_string();
    if head_out { return format!("data: {b}\n\n"); }
    format!("HTTP/1.1 400 Bad Request\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{}\r\n{b}", b.len(), cors(c))
}

/// Writes one response with a body.
pub fn send(c: &mut std::net::TcpStream, status: &str, ty: &str, b: &str) {
    use std::io::Write;
    let _ = write!(c, "HTTP/1.1 {status}\r\nContent-Type: {ty}\r\nContent-Length: {}\r\nConnection: close\r\n{}\r\n{b}", b.len(), cors(c));
}

/// The chat of a model outside the main engine (Gemma 4, GLM, DeepSeek, Hy4, Inkling 2), which owns the model: it
/// writes the whole reply to a POST /v1/chat/completions and returns what it did. An error is returned before
/// anything is written.
pub type Own<'a> = Box<dyn FnMut(&mut std::net::TcpStream, &ChatRequest) -> anyhow::Result<Done> + 'a>;
/// An `Own` that answers several requests at once, each on a thread of its own.
pub type Shared<'a> = std::sync::Arc<dyn Fn(&mut std::net::TcpStream, &ChatRequest) -> anyhow::Result<Done> + Send + Sync + 'a>;

pub fn key_ok(auth: &str, key: &str) -> bool {
    if key.is_empty() { return false; }
    let a = auth.strip_prefix("Bearer ").unwrap_or("").as_bytes();
    a.len() == key.len() && a.iter().zip(key.as_bytes()).fold(0, |x, (p, q)| x | (p ^ q)) == 0
}

/// The requests each customer key has open (`--max-per-key`), by key id.
pub type Open = std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u64, usize>>>;

/// One request's place in its key's count of open requests; dropping it frees the place.
pub struct Hold(Open, u64);

impl Hold {
    /// A place for key `id`, or None when it already has `cap` requests open.
    pub fn take(open: &Open, id: u64, cap: usize) -> Option<Hold> {
        let mut m = open.lock().unwrap();
        let n = m.entry(id).or_default();
        if *n >= cap { return None; }
        *n += 1;
        Some(Hold(open.clone(), id))
    }
}

impl Drop for Hold {
    fn drop(&mut self) {
        let mut m = self.0.lock().unwrap();
        if let Some(n) = m.get_mut(&self.1) { *n -= 1; if *n == 0 { m.remove(&self.1); } }
    }
}

/// The API keys: `--api-key` (all routes) and the `--api-keys` file (chat and model list only). No key at all
/// leaves the server open, as for local use.
#[derive(Clone, Default)]
pub struct Keys {
    pub admin: Option<String>,
    /// (name, key), the name as the file gives it.
    pub users: Vec<(String, String)>,
}

/// Who sent a request: the key's name for the usage log, a number that keeps each key's cached conversations
/// apart (0 for the admin key or an open server), and whether it may use the admin routes.
#[derive(Clone, Debug, PartialEq)]
pub struct Who { pub name: String, pub id: u64, pub admin: bool }

impl Keys {
    /// Reads a key file: one `name key` pair a line, `#` starts a comment.
    pub fn parse(text: &str) -> anyhow::Result<Vec<(String, String)>> {
        let mut v: Vec<(String, String)> = vec![];
        for (n, line) in text.lines().enumerate() {
            let l = line.split('#').next().unwrap_or("").trim();
            if l.is_empty() { continue; }
            let mut it = l.split_whitespace();
            let (Some(name), Some(key), None) = (it.next(), it.next(), it.next()) else { bail!("line {}: want `name key`", n + 1) };
            if key.len() < 16 { bail!("line {}: key of {name} is shorter than 16 characters", n + 1); }
            if v.iter().any(|(a, k)| a == name || k == key) { bail!("line {}: name or key of {name} repeats", n + 1); }
            v.push((name.into(), key.into()));
        }
        Ok(v)
    }

    pub fn any(&self) -> bool { self.admin.is_some() || !self.users.is_empty() }

    /// The sender of `auth` (an `Authorization` header), or None for a missing or wrong key.
    pub fn who(&self, auth: &str) -> Option<Who> {
        if !self.any() { return Some(Who { name: String::new(), id: 0, admin: true }); }
        if self.admin.as_deref().is_some_and(|k| key_ok(auth, k)) { return Some(Who { name: "admin".into(), id: 0, admin: true }); }
        // The id comes from the key, not its line, so a reloaded file with other lines gives no key another's id.
        self.users.iter().find(|(_, k)| key_ok(auth, k)).map(|(n, k)| {
            use std::hash::{Hash, Hasher};
            let mut h = std::hash::DefaultHasher::new();
            k.hash(&mut h);
            Who { name: n.clone(), id: h.finish().max(1), admin: false }
        })
    }
}

/// GGUF models under `dir` and two folder levels below it, as (name relative to `dir` with `/` separators, path,
/// bytes over all shards), sorted by name; see `models`.
pub fn list_models(dir: &Path) -> Vec<(String, PathBuf, u64)> {
    list_models_for(dir, false)
}

/// Like `list_models`, filtering out CPU-only architectures when `gpu_only` is true.
pub fn list_models_for(dir: &Path, gpu_only: bool) -> Vec<(String, PathBuf, u64)> {
    let (mut files, mut dirs) = (Vec::new(), vec![(dir.to_path_buf(), 0)]);
    while let Some((d, depth)) = dirs.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for p in rd.flatten().map(|e| e.path()) {
            if p.is_dir() { if depth < 2 { dirs.push((p, depth + 1)); } continue; }
            let id = p.strip_prefix(dir).unwrap_or(&p).to_string_lossy().replace('\\', "/");
            files.push((id, std::fs::metadata(&p).map_or(0, |m| m.len())));
        }
    }
    let mut out: Vec<_> = models(&files).into_iter().map(|(id, n)| (id.clone(), dir.join(id), n)).filter(|m| loads(&m.1, gpu_only)).collect();
    out.sort();
    out
}

/// Whether the GGUF at `p` is a supported model to load, not a file that only `--lora` (`general.type` "adapter"),
/// `--mmproj` (`general.type` "mmproj"), `--draft-model` (a DFlash drafter), or `--mtp-model` (an MTP head) takes,
/// nor an architecture or tokenizer `serve` cannot load (issues #211, #473).
/// A file whose header does not read stays listed, so loading it says why.
fn loads(p: &Path, gpu_only: bool) -> bool {
    let Ok(g) = crate::gguf::Gguf::head(p) else { return true };
    let s = |k| g.meta.get(k).and_then(|v| v.as_str());
    g.meta.get("general.type").is_none_or(|v| v.as_str() == Some("model"))
        && s("general.architecture").is_some_and(|a| crate::config::is_supported_arch_for(a, gpu_only))
        && crate::tokenizer::Tokenizer::supports_gguf(&g)
        && !g.is_mtp_head()
}

/// GGUF models that the Hugging Face hub cache (`hf download`, `huggingface_hub`, llama.cpp `-hf`) and llama.cpp's
/// own cache already hold, so the page offers them without a second download. Hub repos appear as
/// `hf/<org>/<repo>/<file>` preferring `refs/main` and falling through newer snapshots so files downloaded across
/// commits are all offered once each; llama.cpp's cache appears as `llama.cpp/<file>`.
pub fn cached_models() -> Vec<(String, PathBuf, u64)> {
    cached_models_for(false)
}

/// Like `cached_models`, filtering out CPU-only architectures when `gpu_only` is true.
pub fn cached_models_for(gpu_only: bool) -> Vec<(String, PathBuf, u64)> {
    let env = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    let home = env("HOME").or_else(|| env("USERPROFILE")).unwrap_or_default();
    let cache = env("XDG_CACHE_HOME").unwrap_or_else(|| home.join(".cache"));
    let hub = env("HF_HUB_CACHE").or_else(|| env("HF_HOME").map(|h| h.join("hub"))).unwrap_or_else(|| cache.join("huggingface/hub"));
    let mut out = hub_models_for(&hub, gpu_only);
    let llama = env("LLAMA_CACHE").unwrap_or_else(|| cache.join("llama.cpp"));
    out.extend(list_models_for(&llama, gpu_only).into_iter().map(|(id, p, n)| (format!("llama.cpp/{id}"), p, n)));
    out
}

/// The models of a Hugging Face hub cache folder (`cached_models`).
/// Scans `refs/main` first when valid, then remaining snapshot directories newest-first by mtime, keeping
/// the first complete, loadable model seen for each relative file path so incomplete or multi-commit
/// snapshots neither hide nor duplicate cached models (issue #473).
pub fn hub_models(hub: &Path) -> Vec<(String, PathBuf, u64)> {
    hub_models_for(hub, false)
}

/// Like `hub_models`, filtering out CPU-only architectures when `gpu_only` is true.
pub fn hub_models_for(hub: &Path, gpu_only: bool) -> Vec<(String, PathBuf, u64)> {
    let mut out = Vec::new();
    for repo in std::fs::read_dir(hub).into_iter().flatten().flatten().map(|e| e.path()) {
        let Some(name) = repo.file_name().and_then(|n| n.to_str()).and_then(|n| n.strip_prefix("models--")) else { continue };
        let snaps = repo.join("snapshots");
        let main = std::fs::read_to_string(repo.join("refs/main")).ok()
            .and_then(|h| {
                let h = h.trim();
                let mut cs = Path::new(h).components();
                matches!((cs.next(), cs.next()), (Some(std::path::Component::Normal(_)), None)).then(|| snaps.join(h))
            })
            .filter(|p| p.is_dir());
        let mut dirs: Vec<_> = std::fs::read_dir(&snaps).into_iter().flatten().flatten()
            .map(|e| e.path()).filter(|p| p.is_dir() && main.as_ref() != Some(p))
            .collect();
        dirs.sort_by(|a, b| {
            let mt = |p: &Path| std::fs::metadata(p).and_then(|m| m.modified()).ok();
            mt(b).cmp(&mt(a)).then_with(|| b.file_name().cmp(&a.file_name()))
        });
        let prefix = name.replacen("--", "/", 1);
        let mut seen = std::collections::HashSet::new();
        let mut found = Vec::new();
        for snap in main.into_iter().chain(dirs) {
            for (id, p, n) in list_models_for(&snap, gpu_only) {
                if seen.insert(id.clone()) {
                    found.push((format!("hf/{prefix}/{id}"), p, n));
                }
            }
        }
        found.sort();
        out.extend(found);
    }
    out.sort();
    out
}

/// Whether an error is a GPU failure no later request can recover from: a lost Vulkan device, or a CUDA error that
/// leaves the context unusable (the CUDA documentation: "the process must be terminated and relaunched"). It looks
/// only at the backend's typed error in the chain, never at message text: an error message can quote request data.
pub fn gpu_dead(err: &anyhow::Error) -> bool {
    use cudarc::driver::sys::CUresult as C;
    err.chain().any(|e| e.is::<GpuLost>() || e.downcast_ref::<ash::vk::Result>() == Some(&ash::vk::Result::ERROR_DEVICE_LOST)
        || e.downcast_ref::<cudarc::driver::DriverError>().is_some_and(|d| matches!(d.0, C::CUDA_ERROR_ILLEGAL_ADDRESS
            | C::CUDA_ERROR_LAUNCH_FAILED | C::CUDA_ERROR_ECC_UNCORRECTABLE | C::CUDA_ERROR_HARDWARE_STACK_ERROR
            | C::CUDA_ERROR_ILLEGAL_INSTRUCTION | C::CUDA_ERROR_MISALIGNED_ADDRESS | C::CUDA_ERROR_INVALID_ADDRESS_SPACE
            | C::CUDA_ERROR_INVALID_PC | C::CUDA_ERROR_CONTEXT_IS_DESTROYED)))
}

/// Marks a copy of an error that was `gpu_dead` (`copy_err`).
#[derive(Debug)]
pub struct GpuLost;
impl std::fmt::Display for GpuLost { fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str("GPU device lost") } }
impl std::error::Error for GpuLost {}

/// A copy of `err` for each of several waiting requests (`anyhow::Error` is not `Clone`): its text, and still `gpu_dead`.
pub fn copy_err(err: &anyhow::Error) -> anyhow::Error {
    let text = format!("{err:#}");
    if gpu_dead(err) { anyhow::Error::new(GpuLost).context(text) } else { anyhow::anyhow!(text) }
}

/// After `gpu_dead` the server exits with status 1, so a service manager restarts it (`Restart=on-failure`) instead of
/// every later request failing on a server that looks healthy.
pub fn exit_if_gpu_dead(err: &anyhow::Error) {
    if gpu_dead(err) {
        crate::say!("the GPU device is lost and this process cannot use it again: exiting with status 1 (restart the server)");
        std::process::exit(1);
    }
}

/// A projector filename (`mmproj*`, `*-mmproj.gguf`), matching `vision::is_mmproj` without reading the header.
fn is_mmproj_name(name: &str) -> bool { name.starts_with("mmproj") || name.contains("-mmproj") || name.contains("mmproj-") }

fn is_model_candidate(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    if !name.ends_with(".gguf") || is_mmproj_name(name) { return false; }
    // OpenBMB ships several independent encoders and a custom fused LCO format.
    !path.split('/').any(|p| p == "token2wav-gguf")
        && !name.starts_with("LCO-MiniCPM-o-5_5-")
        && !["audio", "vision", "projector", "tts"].iter().any(|part| name.starts_with(&format!("MiniCPM-o-5_5-{part}-")))
}

#[test]
fn minicpm_model_choices_skip_encoders_and_lco() {
    let files: Vec<_> = ["MiniCPM-o-5_5-Q4_K_M.gguf", "audio/MiniCPM-o-5_5-audio-F16.gguf",
        "vision/MiniCPM-o-5_5-vision-F16.gguf", "tts/MiniCPM-o-5_5-projector-F16.gguf",
        "token2wav-gguf/encoder.gguf", "LCO-MiniCPM-o-5_5-Q4_K_M.gguf"].into_iter()
        .map(|s| (s.to_owned(), 42)).collect();
    assert_eq!(models(&files), files[..1]);
}

/// The models among files given as (name, bytes): .gguf files, complete split models once by their first shard
/// with the bytes of their shards, vision projectors (`mmproj*`, `*-mmproj.gguf`) left out.
pub fn models(files: &[(String, u64)]) -> Vec<(String, u64)> {
    let sizes: std::collections::HashMap<&str, u64> = files.iter().map(|(name, bytes)| (name.as_str(), *bytes)).collect();
    files.iter().filter(|(n, _)| is_model_candidate(n))
        .filter_map(|(n, b)| match shard_parts(n) {
            Some((stem, 1, total)) if total > 0 && total as usize <= files.len() => {
                (1..=total).try_fold(0u64, |bytes, i| {
                    sizes.get(format!("{stem}-{i:05}-of-{total:05}.gguf").as_str())
                        .and_then(|part| bytes.checked_add(*part))
                }).map(|bytes| (n.clone(), bytes))
            }
            Some(_) => None,
            None => Some((n.clone(), *b)),
        }).collect()
}

/// The chat page's /api/hf/files response.
pub(crate) fn hf_choices(files: &[(String, u64)]) -> Value {
    let choices = models(files);
    // A repository can have GGUF shards but no complete model to offer for download.
    if choices.is_empty() && files.iter().any(|(name, _)| {
        is_model_candidate(name)
            && matches!(shard_parts(name), Some((_, i, n)) if n > 1 && (1..=n).contains(&i))
    }) {
        return serde_json::json!({"files": [], "incomplete": true});
    }
    let files: Vec<_> = choices.iter().map(|(file, bytes)| serde_json::json!({"file": file, "bytes": bytes})).collect();
    serde_json::json!({"files": files})
}

#[test]
fn hf_choices_explain_incomplete_splits() {
    use serde_json::json;
    let first = ("q/model-00001-of-00002.gguf".into(), 10);
    let second = ("q/model-00002-of-00002.gguf".into(), 20);
    let incomplete = json!({"files": [], "incomplete": true});
    assert_eq!(hf_choices(&[]), json!({"files": []}));
    assert_eq!(hf_choices(std::slice::from_ref(&first)), incomplete);
    assert_eq!(hf_choices(std::slice::from_ref(&second)), incomplete);
    assert_eq!(hf_choices(&[("readme.md".into(), 1), ("q/mmproj-00001-of-00002.gguf".into(), 2)]), json!({"files": []}));
    assert_eq!(hf_choices(&[first.clone(), ("ok.gguf".into(), 7)]), json!({"files": [{"file": "ok.gguf", "bytes": 7}]}));
    assert_eq!(hf_choices(&[first, second]), json!({"files": [{"file": "q/model-00001-of-00002.gguf", "bytes": 30}]}));
}

/// "dir/name-00002-of-00003.gguf" gives ("dir/name", 2).
pub fn shard(n: &str) -> Option<(&str, u32)> {
    shard_parts(n).map(|(stem, i, _)| (stem, i))
}

fn shard_parts(n: &str) -> Option<(&str, u32, u32)> {
    let (head, total) = n.strip_suffix(".gguf")?.rsplit_once("-of-")?;
    let (stem, i) = head.rsplit_once('-')?;
    let digits = |s: &str| s.len() == 5 && s.bytes().all(|b| b.is_ascii_digit());
    if !digits(total) || !digits(i) { return None; }
    Some((stem, i.parse().ok()?, total.parse().ok()?))
}

/// The parts of an OpenAI chat completion request that strata uses. Sampling fields left out fall back to the
/// server's flags (greedy by default).
pub struct ChatRequest {
    pub messages: Vec<Msg>,
    /// Tool definitions as the template prints them (`chat::tool_def`).
    pub tools: Vec<Json>,
    /// Whether to look for tool calls in the reply (`tool_choice` other than "none"). "required" and a named
    /// function are enforced only by the families that read `tool_required` (NemoChonk Nano); the others may still
    /// answer in text.
    pub tool_calls: bool,
    /// `tool_choice` "required" or a named function, and that function's name: the families that enforce it make the
    /// reply a tool call.
    pub tool_required: bool,
    pub tool_name: Option<String>,
    /// `parallel_tool_calls` (default true); false keeps the first call of a reply (the families that read it).
    pub parallel_tool_calls: bool,
    pub max_tokens: Option<usize>,
    pub stream: bool,
    pub include_usage: bool,
    /// llama.cpp's `return_progress`: a stream reports `prompt_progress` while the prompt is read.
    pub return_progress: bool,
    pub think: Option<bool>,
    /// Optional reasoning effort (`"none"|"minimal"|"low"|"medium"|"high"|"xhigh"|"max"` or float in `[0.0, 0.99]`).
    pub reasoning_effort: Option<String>,
    /// Maximum tokens allowed inside `<think>` before forcing `</think>\n\n` (0 = unlimited).
    pub thinking_budget: Option<usize>,
    /// `chat_template_kwargs.preserve_thinking`; the server's `--preserve-thinking` when absent.
    pub preserve_thinking: Option<bool>,
    pub temperature: Option<f32>,
    /// Temperature inside `<think>` / after `</think>` (OpenAI extension; overrides the server's flags).
    pub think_temperature: Option<f32>,
    pub answer_temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    /// llama.cpp server names: the repeat penalty and how many of the reply's last tokens it looks at.
    pub repeat_penalty: Option<f32>,
    pub penalty_last_n: Option<i32>,
    /// DRY sampler (llama.cpp server names): multiplier, base, allowed length.
    pub dry_multiplier: Option<f32>,
    pub dry_base: Option<f32>,
    pub dry_allowed_length: Option<usize>,
    pub seed: Option<u64>,
    /// The reply ends before the first of these strings (`stop`).
    pub stop: Vec<String>,
    /// `logit_bias`, and a GBNF `grammar` the reply must follow (see `crate::grammar`).
    pub logit_bias: Vec<(crate::grammar::BiasKey, f32)>,
    pub grammar: Option<std::sync::Arc<crate::grammar::Grammar>>,
    /// Per-request control vector toggle (`cvec` or `chat_template_kwargs.cvec`).
    #[cfg(feature = "cvec")]
    pub cvec: Option<bool>,
    /// The response head went out while the request waited in the queue (`Queued`): the handler must not write it.
    pub head_sent: bool,
    /// The API key the request came with (`Who::id`), set by the server: a cached conversation belongs to one key.
    pub owner: u64,
    /// The handler wrote the stream's head itself: an error it returns then goes out as a line of the stream.
    pub head_out: std::cell::Cell<bool>,
    /// When a `Shared` model took the request, after the wait for its turn.
    pub taken: std::cell::Cell<Option<std::time::Instant>>,
}

pub fn chat_request(body: &[u8]) -> anyhow::Result<ChatRequest> {
    let v: Value = serde_json::from_slice(body)?;
    // Messages and tools are read again in key order: the template prints tools and call arguments as given.
    let j: Json = serde_json::from_slice(body)?;
    let Json::Arr(msgs) = j.get("messages") else { bail!("missing messages") };
    let messages = msgs.iter().map(Msg::from_json).collect::<anyhow::Result<Vec<_>>>()?;
    if messages.is_empty() { bail!("no messages"); }
    let tools = match j.get("tools") {
        Json::Null => vec![],
        Json::Arr(a) => a.iter().map(tool_def).collect::<anyhow::Result<_>>()?,
        _ => bail!("tools must be an array"),
    };
    let tool_calls = match &v["tool_choice"] {
        Value::Null => true,
        Value::String(s) if ["auto", "required", "none"].contains(&s.as_str()) => s != "none",
        Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("function") => true,
        _ => bail!("tool_choice must be \"auto\", \"required\", \"none\" or a function"),
    };
    let tool_required = v["tool_choice"].as_str() == Some("required") || v["tool_choice"].is_object();
    let tool_name = v["tool_choice"]["function"]["name"].as_str().map(str::to_string);
    // Optional fields: absent or null means the default, anything else must be valid.
    let int = |k: &str, min: u64| match &v[k] {
        Value::Null => Ok(None),
        x => x.as_u64().filter(|&n| n >= min).map(Some).with_context(|| format!("{k} must be an integer >= {min}")),
    };
    let num = |k: &str, ok: fn(f64) -> bool, want: &str| match &v[k] {
        Value::Null => Ok(None),
        x => x.as_f64().filter(|&f| ok(f)).map(|f| f as f32)
            .filter(|&f| f.is_finite() && ok(f64::from(f))).map(Some).with_context(|| format!("{k} must be {want}")),
    };
    let max_tokens = int("max_completion_tokens", 1)?.or(int("max_tokens", 1)?).map(|n| n as usize);
    if int("n", 1)?.is_some_and(|n| n != 1) { bail!("only n = 1 is supported"); }
    let stop = match &v["stop"] {
        Value::Null => Some(vec![]),
        Value::String(s) => Some(vec![s.clone()]),
        Value::Array(a) => a.iter().map(|s| s.as_str().map(str::to_owned)).collect(),
        _ => None,
    }.context("stop must be a string or an array of strings")?.into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>();
    // Hold checks every prefix of every stop string at each token, so both are bounded.
    if stop.len() > 16 || stop.iter().any(|s| s.len() > 256) { bail!("stop takes at most 16 strings of at most 256 bytes"); }
    let grammar = match &v["grammar"] {
        Value::Null => None,
        Value::String(s) if s.trim().is_empty() => None,
        Value::String(s) => Some(std::sync::Arc::new(crate::grammar::Grammar::parse(s)?)),
        _ => bail!("grammar must be a string"),
    };
    let grammar = match crate::grammar::response_format(&{
        #[derive(serde::Deserialize)]
        struct R { #[serde(default)] response_format: Option<crate::grammar::Json> }
        serde_json::from_slice::<R>(body)?.response_format.unwrap_or(crate::grammar::Json::Leaf(Value::Null))
    })? {
        Some(g) if grammar.is_none() => Some(std::sync::Arc::new(g)),
        Some(_) => bail!("grammar and response_format do not go together"),
        None => grammar,
    };
    // A grammar is for the answer: thinking is off unless the request turns it on, and then the grammar holds from
    // `</think>` on (`Constraint::after_think`).
    let think = v["chat_template_kwargs"]["enable_thinking"].as_bool().or(grammar.as_ref().map(|_| false));
    let include_usage = v["stream_options"]["include_usage"].as_bool().unwrap_or(false);
    let raw_effort = if !v["reasoning_effort"].is_null() {
        &v["reasoning_effort"]
    } else {
        &v["chat_template_kwargs"]["reasoning_effort"]
    };
    let reasoning_effort = match raw_effort {
        Value::Null => None,
        // "off" is Qwen4's name for "none" (some agents send "false" or "disabled"); the other families know only "none".
        Value::String(s) => Some(match s.trim() { "off" | "false" | "disabled" => "none", t => t }.to_string()),
        Value::Number(n) => {
            let f = n.as_f64().context("reasoning_effort must be a finite number")?;
            Some(if f == 0.0 { "0".into() } else { format!("{f}") })
        }
        _ => bail!("reasoning_effort must be a string or a number"),
    };
    // `reasoning_effort: "none"` turns thinking off for every family, not only those whose template reads it.
    let think = think.or((reasoning_effort.as_deref() == Some("none")).then_some(false));
    let thinking_budget = match int("thinking_budget", 0)? {
        Some(n) => Some(n as usize),
        None => match &v["chat_template_kwargs"]["thinking_budget"] {
            Value::Null => None,
            x => Some(x.as_u64().context("chat_template_kwargs.thinking_budget must be an integer >= 0")? as usize),
        },
    };
    #[cfg(feature = "cvec")]
    let cvec = v["cvec"].as_bool()
        .or_else(|| v["chat_template_kwargs"]["cvec"].as_bool());
    Ok(ChatRequest { messages, tools, tool_calls, tool_required, tool_name, parallel_tool_calls: v["parallel_tool_calls"].as_bool().unwrap_or(true), max_tokens, stream: v["stream"].as_bool().unwrap_or(false), include_usage,
        return_progress: v["return_progress"].as_bool().unwrap_or(false), think, reasoning_effort, thinking_budget,
        preserve_thinking: v["chat_template_kwargs"]["preserve_thinking"].as_bool(),
        temperature: num("temperature", |f| f >= 0.0, "a number >= 0")?, think_temperature: num("think_temperature", |f| f >= 0.0, "a number >= 0")?, answer_temperature: num("answer_temperature", |f| f >= 0.0, "a number >= 0")?, top_k: int("top_k", 0)?.map(|n| n as usize),
        top_p: num("top_p", |f| f > 0.0 && f <= 1.0, "a number in (0, 1]")?,
        min_p: num("min_p", |f| (0.0..=1.0).contains(&f), "a number in [0, 1]")?,
        presence_penalty: num("presence_penalty", |f| (-2.0..=2.0).contains(&f), "a number in [-2, 2]")?,
        frequency_penalty: num("frequency_penalty", |f| (-2.0..=2.0).contains(&f), "a number in [-2, 2]")?,
        repeat_penalty: num("repeat_penalty", |f| f > 0.0 && f <= 5.0, "a number in (0, 5]")?,
        penalty_last_n: match &v["penalty_last_n"] {
            Value::Null => None,
            x => Some(x.as_i64().and_then(|n| i32::try_from(n).ok()).context("penalty_last_n must be an integer")?),
        },
        dry_multiplier: num("dry_multiplier", |f| (0.0..=5.0).contains(&f), "a number in [0, 5]")?,
        dry_base: num("dry_base", |f| f > 1.0 && f <= 4.0, "a number in (1, 4]")?,
        dry_allowed_length: int("dry_allowed_length", 1)?.map(|n| n as usize), seed: int("seed", 0)?, stop,
        logit_bias: crate::grammar::parse_bias(&v["logit_bias"])?, grammar, #[cfg(feature = "cvec")] cvec, head_sent: false, owner: 0, head_out: Default::default(), taken: Default::default() })
}

impl ChatRequest {
    /// `serve --reasoning-effort`: the effort of a request that names none; skipped when the request turned thinking
    /// off (`enable_thinking: false`, Anthropic `thinking.type: "disabled"`, or a grammar), and a default of "none",
    /// "off", or 0 does not turn off a request that explicitly asked for thinking.
    pub fn default_effort(&mut self, effort: Option<&str>) {
        if self.reasoning_effort.is_some() || self.think == Some(false) { return; }
        let Some(e) = effort else { return };
        let e = if e == "off" { "none" } else { e };
        let off = e == "none" || e.parse::<f32>().is_ok_and(|n| n == 0.0);
        if off && self.think == Some(true) { return; }
        self.reasoning_effort = Some(e.to_string());
        if e == "none" { self.think = Some(false); }
    }

    /// `serve --force-sampling`: forget the request's sampling fields, so the server's flags hold for clients (many
    /// agent apps) that send their own temperature or top_p and cannot be told not to.
    pub fn drop_sampling(&mut self) {
        (self.temperature, self.top_k, self.top_p, self.min_p, self.presence_penalty, self.frequency_penalty, self.repeat_penalty,
            self.penalty_last_n, self.dry_multiplier, self.dry_base, self.dry_allowed_length) = Default::default();
        (self.think_temperature, self.answer_temperature) = Default::default();
    }

    /// `serve --router`: forget the request's sampling fields for the flags (`temp`, `top_k`, ...) the router file set.
    pub fn drop_sampling_of(&mut self, flags: &[String]) {
        for f in flags {
            match f.as_str() {
                "temp" => self.temperature = None,
                "think_temp" => self.think_temperature = None,
                "answer_temp" => self.answer_temperature = None,
                "top_k" => self.top_k = None,
                "top_p" => self.top_p = None,
                "min_p" => self.min_p = None,
                "presence_penalty" => self.presence_penalty = None,
                "frequency_penalty" => self.frequency_penalty = None,
                "repeat_penalty" => self.repeat_penalty = None,
                "penalty_last_n" => self.penalty_last_n = None,
                "dry_multiplier" => self.dry_multiplier = None,
                "dry_base" => self.dry_base = None,
                "dry_allowed_length" => self.dry_allowed_length = None,
                _ => {}
            }
        }
    }
}

/// `GET /slots` as `who` may see it: an admin key (or no keys at all) gets every slot, a customer key only the
/// slots it owns, so it cannot read another key's owner id or cached prompt length.
pub fn slots_for(mut v: serde_json::Value, who: Option<&Who>) -> serde_json::Value {
    if who.is_some_and(|w| w.admin) { return v; }
    let id = who.map_or(u64::MAX, |w| w.id);
    if let Some(a) = v["slots"].as_array_mut() { a.retain(|x| x["owner"].as_u64() == Some(id)); }
    v
}

/// Inline `GET /slots` answer from the model thread's last snapshot (used on the connection thread
/// so polling does not queue behind an active reply). Matches `handle()`'s status codes: 503 while no model is loaded,
/// loading or auto-unloaded, 501 when a loaded CPU/own-backend model exposes no slot state, and 200 otherwise.
pub fn inline_slots_reply(st: &Stats, who: Option<&Who>) -> (&'static str, Value) {
    if st.model.is_none() || st.loading || st.unloaded {
        return ("503 Service Unavailable", serde_json::json!({"error": {"message": "no model loaded", "type": "server_error"}}));
    }
    if st.slot_list.is_empty() {
        return ("501 Not Implemented", serde_json::json!({"error": {"message": "slot state is not available for this model", "type": "not_supported_error"}}));
    }
    let slots = &st.slot_list;
    ("200 OK", slots_for(serde_json::json!({"slots": slots, "n_slots": slots.len()}), who))
}

/// One slot's llama-server `/slots` record, published by the model thread into `Stats` so a connection thread can
/// answer `GET /slots` without queueing behind an in-flight generation (gputaskman polls it; at `--parallel 1` the
/// model thread is busy generating, so a `/slots` that enqueued would block until the reply finishes).
#[derive(Clone, serde::Serialize)]
pub struct SlotSnapshot {
    pub id: usize,
    pub n_ctx: usize,
    pub is_processing: bool,
    pub n_prompt_tokens: usize,
    pub n_prompt_tokens_processed: usize,
    pub n_ctx_processed: usize,
    pub n_cache_tokens: usize,
    pub owner: u64,
    pub search_start: u64,
    pub n_evaluated_tokens: u64,
}

impl SlotSnapshot {
    pub fn begin(&mut self, owner: u64, total: usize) {
        // A new key must not see the previous user's cache length.
        if self.owner != owner { self.n_cache_tokens = 0; }
        self.owner = owner;
        self.is_processing = true;
        self.n_prompt_tokens = total;
        self.n_prompt_tokens_processed = 0;
        self.n_ctx_processed = 0;
    }

    pub fn advance(&mut self, position: usize) {
        self.n_prompt_tokens_processed = self.n_prompt_tokens_processed.max(position.min(self.n_prompt_tokens));
        self.n_ctx_processed = self.n_prompt_tokens_processed;
    }
}

/// What the chat page's side panel shows about the server, kept by the request loop and answered by the reader
/// threads (`GET /api/stats`), so it is current while a reply is generated or a model loads.
#[derive(Clone, serde::Serialize)]
pub struct Stats {
    pub notes: Vec<String>,
    pub last_error: Option<&'static str>,
    /// The loaded model's name, or the one loading.
    pub model: Option<String>,
    /// The file name of `model` without `.gguf`, which `--alias` hides.
    #[serde(skip)]
    pub file: String,
    pub loading: bool,
    /// `--auto-unload` freed `model`; a chat request loads it again.
    pub unloaded: bool,
    /// "cuda", "vulkan" or "cpu", and the GPU's name.
    pub backend: String,
    pub device: String,
    pub ctx: usize,
    #[serde(skip)]
    pub ctx_train: Option<u64>,
    /// Requests decoded at once (`--parallel`).
    pub slots: usize,
    /// The loaded model answers one request at a time outside the main engine (`Queued` applies).
    #[serde(skip)]
    pub own: bool,
    /// The `reasoning_effort` levels the loaded model honours, for `/v1/models`' meta and the page's think dropdown;
    /// empty while a model loads or none is loaded.
    #[serde(skip)]
    pub efforts: Vec<String>,
    /// Device memory in use and in total, measured after load, after each request and when available during generation.
    pub vram: Option<(u64, u64)>,
    /// Host RAM cap in bytes (`total - --ram-margin`, or `--max-ram`); `None` if undetectable.
    pub ram_cap: Option<u64>,
    /// MoE expert cache hits and misses, and speculative drafts tried and accepted, since the model loaded.
    pub experts: Option<(u64, u64)>,
    pub drafts: Option<(u64, u64)>,
    /// Label for `drafts` (used for the unload summary of `Runner::Own` models).
    pub draft_kind: Option<&'static str>,
    /// Replies being generated, and their tokens so far.
    pub busy: usize,
    pub live_tokens: usize,
    /// Every slot's llama-server record, published by the model thread (`publish_slots`) so a connection thread can
    /// answer `GET /slots` from shared state without queueing behind an in-flight generation. `None` before a model
    /// loads. Kept out of the `/api/stats` JSON (the panel reads `slots` for the count alone); only `/slots` reads it.
    #[serde(skip)]
    pub slot_list: Vec<SlotSnapshot>,
    /// "idle", "loading" (a model loads), "reading" (a prompt prefills) or "generating" (a reply decodes).
    pub state: &'static str,
    /// Prompt tokens of the newest in-flight request, how many the model actually processed (prefix-cache hits
    /// excluded), and its engine-measured mean prefill rate; 0.0 while unknown or idle.
    pub live_prompt: usize,
    pub live_prompt_read: usize,
    pub live_prefill_tok_s: f64,
    /// The engine's processed-token counter when the current prefill started (see `refresh_live`).
    #[serde(skip)]
    pub prefill_base: usize,
    #[serde(skip)]
    pub prefill_started: Option<std::time::Instant>,
    pub requests: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    /// The latest requests, oldest first (at most 40).
    pub recent: std::collections::VecDeque<Last>,
}

/// One answered chat request.
#[derive(Clone, Default, serde::Serialize)]
pub struct Last {
    /// Unix time in seconds when it started.
    pub at: u64,
    pub model: String,
    /// Prompt tokens: the system part, reused from the previous request (cached, which includes the system part
    /// when it was kept) and in total; reply tokens.
    pub system_tokens: usize,
    pub cached_tokens: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Prefill (up to the first token) and decode times in milliseconds.
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub finish: String,
}

/// Totals of answered chat requests for one model or one API key, kept across server runs (`rustingstrata stats`).
#[derive(Clone, Default, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Totals {
    pub requests: u64,
    pub prompt_tokens: u64,
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    /// Unix seconds of the first and the latest request.
    pub first: u64,
    pub last: u64,
}

/// The file behind `rustingstrata stats`: totals by model and by key name ("open" without `--api-keys`).
#[derive(Default, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Usage {
    pub models: std::collections::BTreeMap<String, Totals>,
    pub keys: std::collections::BTreeMap<String, Totals>,
}

impl Totals {
    fn add(&mut self, l: &Last) {
        if self.requests == 0 { self.first = l.at; }
        self.requests += 1;
        self.prompt_tokens += l.prompt_tokens as u64;
        self.cached_tokens += l.cached_tokens as u64;
        self.completion_tokens += l.completion_tokens as u64;
        self.prefill_ms += l.prefill_ms;
        self.decode_ms += l.decode_ms;
        self.last = l.at;
    }
}

impl Usage {
    pub fn load(path: &Path) -> anyhow::Result<Usage> {
        match std::fs::read(path) {
            Ok(b) => serde_json::from_slice(&b).with_context(|| format!("{}", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Usage::default()),
            Err(e) => Err(e).with_context(|| format!("{}", path.display())),
        }
    }

    /// Adds one request to `path` (written to a temporary file and renamed, so a crash leaves the old totals).
    pub fn add(path: &Path, key: &str, l: &Last) -> anyhow::Result<()> {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = path.parent() { std::fs::create_dir_all(d)?; }
        // Servers sharing a data directory must lock the same file across renames of usage.json.
        let lock = std::fs::File::options().write(true).create(true).truncate(false).open(path.with_extension("json.lock"))?;
        lock.lock()?;
        let mut u = Usage::load(path)?;
        u.models.entry(l.model.clone()).or_default().add(l);
        u.keys.entry(key.to_string()).or_default().add(l);
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec_pretty(&u)?)?;
        Ok(std::fs::rename(&tmp, path)?)
    }

    /// The table `rustingstrata stats` prints.
    pub fn table(&self) -> String {
        let n = |v: u64| match v {
            v if v >= 1_000_000_000 => format!("{:.2}B", v as f64 / 1e9),
            v if v >= 1_000_000 => format!("{:.2}M", v as f64 / 1e6),
            v if v >= 10_000 => format!("{:.1}k", v as f64 / 1e3),
            v => v.to_string(),
        };
        let rate = |t: u64, ms: f64| if ms > 0.0 { format!("{:.1}", t as f64 * 1e3 / ms) } else { "-".into() };
        let mut s = String::new();
        for (title, m) in [("model", &self.models), ("key", &self.keys)] {
            let w = m.keys().map(|k| k.chars().count()).max().unwrap_or(0).max(title.len());
            s += &format!("{title:<w$}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}  {:>13}  {:>12}  {:<10}  {:<10}\n",
                "requests", "prompt", "cached", "output", "total", "prefill tok/s", "decode tok/s", "first", "last");
            let mut all = Totals::default();
            for (k, t) in m {
                s += &format!("{k:<w$}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}  {:>13}  {:>12}  {:<10}  {:<10}\n",
                    t.requests, n(t.prompt_tokens), n(t.cached_tokens), n(t.completion_tokens), n(t.prompt_tokens + t.completion_tokens),
                    rate(t.prompt_tokens - t.cached_tokens.min(t.prompt_tokens), t.prefill_ms), rate(t.completion_tokens, t.decode_ms),
                    date(t.first), date(t.last));
                all.requests += t.requests;
                all.prompt_tokens += t.prompt_tokens;
                all.cached_tokens += t.cached_tokens;
                all.completion_tokens += t.completion_tokens;
            }
            if m.len() > 1 {
                s += &format!("{:<w$}  {:>8}  {:>8}  {:>8}  {:>8}  {:>8}\n", "all", all.requests, n(all.prompt_tokens),
                    n(all.cached_tokens), n(all.completion_tokens), n(all.prompt_tokens + all.completion_tokens));
            }
            s += "\n";
        }
        s
    }
}

/// `YYYY-MM-DD` (UTC) of Unix seconds.
fn date(secs: u64) -> String {
    // Days to civil date (Howard Hinnant's algorithm).
    let z = (secs / 86400) as i64 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{m:02}-{d:02}", yoe + era * 400 + (m <= 2) as i64)
}

#[cfg(test)]
mod usage_tests {
    /// `--cors-origin`: a listed origin is echoed, `*` allows any, another origin gets no CORS lines.
    #[test]
    fn cors_origins() {
        let list = ["http://a.example".to_string(), "http://b.example".into()];
        let l = super::cors_lines_for(&list, "http://b.example", "x-stainless-os");
        assert!(l.starts_with("Access-Control-Allow-Origin: http://b.example\r\n") && l.contains("x-api-key, x-stainless-os\r\n") && l.contains("Vary: Origin"));
        assert!(super::cors_lines_for(&list, "http://evil.example", "").is_empty());
        assert!(super::cors_lines_for(&list, "", "").is_empty());
        assert!(super::cors_lines_for(&["*".into()], "", "").starts_with("Access-Control-Allow-Origin: *\r\n"));
    }

    #[test]
    fn slot_file_names_stay_in_the_folder() {
        for f in ["a.bin", "slot_0-save.bin", "x"] { assert!(super::plain_file_name(f), "{f}"); }
        for f in ["", ".", "..", "../x", "a/b", "a\\b", ".hidden", "c:x", "a b", "\u{e9}"] { assert!(!super::plain_file_name(f), "{f}"); }
    }

    use super::{Last, Usage, date};

    #[test]
    fn usage_from_two_servers() {
        use std::{env, fs, process};
        const N: u64 = 64;
        if let Some(path) = env::var_os("STRATA_TEST_USAGE_PATH") {
            let last = Last { model: "tiny".into(), prompt_tokens: 3, ..Default::default() };
            for _ in 0..N { Usage::add(path.as_ref(), "open", &last).unwrap(); }
            return;
        }

        // Each server has its own process mutex and shares the same data directory.
        let dir = env::temp_dir().join(format!("strata-servers-{}", process::id()));
        fs::create_dir(&dir).unwrap();
        let path = dir.join("usage.json");
        let servers = [(); 2].map(|_| process::Command::new(env::current_exe().unwrap())
            .args(["--exact", "serve::usage_tests::usage_from_two_servers"])
            .env("STRATA_TEST_USAGE_PATH", &path).spawn().unwrap());
        let results = servers.map(|mut s| s.wait().unwrap());
        let usage = Usage::load(&path);
        fs::remove_dir_all(dir).unwrap();
        assert!(results.iter().all(|s| s.success()));
        let u = usage.unwrap();
        assert_eq!(u.models["tiny"].requests, 2 * N);
        assert_eq!(u.keys["open"].prompt_tokens, 2 * N * 3);
    }

    #[test]
    fn usage_adds_and_persists() {
        assert_eq!(date(0), "1970-01-01");
        assert_eq!(date(1795728053), "2026-11-26");
        assert_eq!(date(951782400), "2000-02-29");
        let p = std::env::temp_dir().join(format!("strata-usage-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&p);
        let l = |at, model: &str| Last { at, model: model.into(), prompt_tokens: 100, cached_tokens: 40, completion_tokens: 20,
            prefill_ms: 60.0, decode_ms: 400.0, ..Default::default() };
        Usage::add(&p, "open", &l(10, "a")).unwrap();
        Usage::add(&p, "open", &l(20, "a")).unwrap();
        Usage::add(&p, "bob", &l(30, "b")).unwrap();
        let u = Usage::load(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        std::fs::remove_file(p.with_extension("json.lock")).unwrap();
        let a = &u.models["a"];
        assert_eq!((a.requests, a.prompt_tokens, a.cached_tokens, a.completion_tokens, a.first, a.last), (2, 200, 80, 40, 10, 20));
        assert_eq!((u.keys["open"].requests, u.keys["bob"].requests, u.models["b"].first), (2, 1, 30));
        let t = u.table();
        // 120 new prompt tokens in 120 ms, 40 reply tokens in 800 ms.
        assert!(t.lines().any(|r| r.starts_with("a ") && r.contains(" 1000.0 ") && r.contains(" 50.0 ")), "{t}");
        assert!(t.lines().any(|r| r.starts_with("all ")), "{t}");
    }
}

impl Default for Stats {
    fn default() -> Self {
        Stats {
            notes: vec![], last_error: None, model: None, file: String::new(), loading: false, unloaded: false, backend: String::new(),
            device: String::new(), ctx: 0, ctx_train: None, slots: 0, own: false, efforts: Vec::new(),
            vram: None, ram_cap: None, experts: None, drafts: None, draft_kind: None, busy: 0, live_tokens: 0,
            slot_list: Vec::new(),
            state: "idle", live_prompt: 0, live_prompt_read: 0, live_prefill_tok_s: 0.0,
            prefill_base: 0, prefill_started: None,
            requests: 0, prompt_tokens: 0, cached_tokens: 0, completion_tokens: 0, recent: Default::default(),
        }
    }
}

impl Stats {
    /// A request starts prefilling `prompt` tokens: `reading` from now, with the engine's processed-token counter
    /// (which only counts chunks that reach the model, so prefix-cache hits are already excluded) as the origin.
    pub fn start_prefill(&mut self, prompt: usize) {
        self.state = "reading";
        self.live_prompt = prompt;
        self.live_prompt_read = 0;
        self.live_prefill_tok_s = 0.0;
        self.prefill_base = crate::term::prefilled_count();
        self.prefill_started = Some(std::time::Instant::now());
    }

    /// The prompt is done: `processed` tokens reached the model in `secs`, and the reply starts decoding.
    pub fn finish_prefill(&mut self, processed: usize, secs: f64) {
        self.state = "generating";
        self.live_prompt_read = processed.min(self.live_prompt);
        self.live_prefill_tok_s = if secs > 0.0 { processed as f64 / secs } else { 0.0 };
        self.prefill_started = None;
    }

    /// The request loop calls this when a request ends: `busy` reaching zero leaves the server idle and clears the
    /// per-request fields. With `--parallel` other requests may still be in flight, so they stay (the newest request's
    /// values are the ones kept; `read` is the server-wide processed count, shared by concurrent prefills).
    pub fn finish_request(&mut self) {
        if self.busy != 0 { return; }
        self.state = "idle";
        self.live_tokens = 0;
        self.live_prompt = 0;
        self.live_prompt_read = 0;
        self.live_prefill_tok_s = 0.0;
        self.prefill_started = None;
    }

    /// Advance the live read count and mean prefill rate from the engine's processed-token counter, for a reader
    /// (`GET /api/stats`) while a prompt prefills. The request loop itself blocks in that call, so this is where the
    /// progress the engine already reports (`term::prefilled`) becomes visible.
    pub fn refresh_live(&mut self) {
        if self.busy > 0 && self.vram.is_some() && let Some(vram) = crate::deepseek::mat::dev::live_vram() {
            self.vram = Some(vram);
        }
        let Some(started) = self.prefill_started else { return };
        if self.state != "reading" { return }
        let read = crate::term::prefilled_count().saturating_sub(self.prefill_base).min(self.live_prompt);
        let secs = started.elapsed().as_secs_f64();
        self.live_prompt_read = read;
        self.live_prefill_tok_s = if secs > 0.0 { read as f64 / secs } else { 0.0 };
    }

    pub fn record(&mut self, l: Last) {
        if matches!(l.finish.as_str(), "stop" | "length" | "tool_calls" | "end_turn" | "max_tokens") { self.last_error = None; }
        self.requests += 1;
        self.prompt_tokens += l.prompt_tokens as u64;
        self.cached_tokens += l.cached_tokens as u64;
        self.completion_tokens += l.completion_tokens as u64;
        if self.recent.len() == 40 { self.recent.pop_front(); }
        self.recent.push_back(l);
    }

    /// Adds one request's speculative draft counts to the loaded model's cumulative `drafts`.
    pub fn add_drafts(&mut self, kind: &'static str, proposed: u64, accepted: u64) {
        if proposed == 0 { return; }
        let accepted = accepted.min(proposed);
        let (p, a) = self.drafts.unwrap_or((0, 0));
        self.drafts = Some((p.saturating_add(proposed), a.saturating_add(accepted)));
        self.draft_kind = Some(kind);
    }

    /// The stats in Prometheus text format, with `waiting` requests open besides the scrape.
    pub fn prometheus(&self, waiting: usize, uptime_s: u64) -> String {
        let mut s = String::new();
        let mut m = |name: &str, kind: &str, help: &str, v: u64| {
            s += &format!("# HELP strata_{name} {help}\n# TYPE strata_{name} {kind}\nstrata_{name} {v}\n");
        };
        m("up", "gauge", "1 when a model is loaded and not loading.", (self.model.is_some() && !self.loading) as u64);
        m("slots", "gauge", "Requests generated at once (--parallel).", self.slots as u64);
        m("busy", "gauge", "Replies being generated.", self.busy as u64);
        m("waiting", "gauge", "Requests being read, generated or queued.", waiting as u64);
        m("uptime_seconds", "counter", "Seconds since the server started.", uptime_s);
        m("requests_total", "counter", "Chat requests answered since start.", self.requests);
        m("prompt_tokens_total", "counter", "Prompt tokens of answered requests.", self.prompt_tokens);
        m("cached_prompt_tokens_total", "counter", "Prompt tokens reused from earlier requests.", self.cached_tokens);
        m("completion_tokens_total", "counter", "Reply tokens of answered requests.", self.completion_tokens);
        if let Some((u, t)) = self.vram {
            m("vram_used_bytes", "gauge", "Device memory in use.", u);
            m("vram_total_bytes", "gauge", "Device memory in total.", t);
        }
        if let Some(c) = self.ram_cap {
            m("ram_cap_bytes", "gauge", "Host RAM cap (total minus margin, or --max-ram).", c);
        }
        if let Some((h, x)) = self.experts {
            m("expert_hits_total", "counter", "Routed experts found on the GPU since the model loaded.", h);
            m("expert_misses_total", "counter", "Routed experts computed on the CPU since the model loaded.", x);
        }
        // Auto-unload keeps the name and context so the next chat can reload the model.
        if let Some(name) = &self.model && !self.loading && !self.unloaded {
            if self.ctx != 0 {
                m("context_limit_tokens", "gauge", "Context limit of the loaded model in tokens.", self.ctx as u64);
            }
            let name = name.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
            s += &format!("# HELP strata_model_info The loaded model by its public name.\n# TYPE strata_model_info gauge\nstrata_model_info{{model=\"{name}\"}} 1\n");
        }
        s
    }

    /// The stats with no model loaded (`model` while it loads), keeping the totals and recent requests since start.
    pub fn unload(&mut self, model: Option<String>) {
        let recent = std::mem::take(&mut self.recent);
        *self = Stats { loading: model.is_some(), state: if model.is_some() { "loading" } else { "idle" }, model,
            requests: self.requests, prompt_tokens: self.prompt_tokens, cached_tokens: self.cached_tokens,
            completion_tokens: self.completion_tokens, recent, ..Default::default() };
    }
}

/// This machine's memory and CPU use and this process's resident memory, as JSON for the chat page. CPU use is
/// over the time since the previous call. Linux and Windows; elsewhere only the thread count.
pub fn system() -> Value {
    static PREV: std::sync::Mutex<(u64, u64)> = std::sync::Mutex::new((0, 0));
    let mut v = serde_json::json!({"threads": std::thread::available_parallelism().map_or(0, |n| n.get())});
    // (busy, total) CPU time since boot, in any unit.
    let cpu_pct = |busy: u64, total: u64| -> Value {
        let mut p = PREV.lock().unwrap();
        let (db, dt) = (busy.saturating_sub(p.0), total.saturating_sub(p.1));
        *p = (busy, total);
        if dt > 0 { (100.0 * db as f64 / dt as f64).into() } else { Value::Null }
    };
    #[cfg(target_os = "linux")]
    {
        let read = |p: &str| std::fs::read_to_string(p).unwrap_or_default();
        let kb = |s: &str, k: &str| s.lines().find_map(|l| l.strip_prefix(k)?.trim().strip_suffix("kB")?.trim().parse::<u64>().ok()).map(|n| n << 10);
        if let Some(l) = read("/proc/stat").lines().next() {
            let n: Vec<u64> = l.split_whitespace().skip(1).filter_map(|x| x.parse().ok()).collect();
            if n.len() >= 5 { let total = n.iter().take(8).sum::<u64>(); v["cpu_pct"] = cpu_pct(total - n[3] - n[4], total); }
        }
        let m = read("/proc/meminfo");
        if let (Some(t), Some(a)) = (kb(&m, "MemTotal:"), kb(&m, "MemAvailable:")) { (v["ram_total"], v["ram_used"]) = (t.into(), (t - a).into()); }
        if let Some(r) = kb(&read("/proc/self/status"), "VmRSS:") { v["rss"] = r.into(); }
        if let Some(n) = read("/proc/cpuinfo").lines().find_map(|l| l.strip_prefix("model name")?.split_once(':').map(|x| x.1.trim().to_string())) { v["cpu"] = n.into(); }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemStatus { len: u32, load: u32, total: u64, avail: u64, rest: [u64; 5] }
        #[repr(C)]
        struct ProcMem { cb: u32, faults: u32, peak: usize, ws: usize, rest: [usize; 6] }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(m: *mut MemStatus) -> i32;
            fn GetSystemTimes(idle: *mut u64, kernel: *mut u64, user: *mut u64) -> i32;
            fn GetCurrentProcess() -> isize;
            fn K32GetProcessMemoryInfo(p: isize, m: *mut ProcMem, cb: u32) -> i32;
        }
        let mut m = MemStatus { len: size_of::<MemStatus>() as u32, load: 0, total: 0, avail: 0, rest: [0; 5] };
        if unsafe { GlobalMemoryStatusEx(&mut m) } != 0 { (v["ram_total"], v["ram_used"]) = (m.total.into(), (m.total - m.avail).into()); }
        let (mut i, mut k, mut u) = (0, 0, 0);
        // Kernel time includes idle time.
        if unsafe { GetSystemTimes(&mut i, &mut k, &mut u) } != 0 { v["cpu_pct"] = cpu_pct(k + u - i, k + u); }
        let mut p = ProcMem { cb: size_of::<ProcMem>() as u32, faults: 0, peak: 0, ws: 0, rest: [0; 6] };
        if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut p, size_of::<ProcMem>() as u32) } != 0 { v["rss"] = (p.ws as u64).into(); }
        if let Ok(n) = std::env::var("PROCESSOR_IDENTIFIER") { v["cpu"] = n.into(); }
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    let _ = cpu_pct;
    v
}

/// llama.cpp's `POST /tokenize`: `{"content", "add_special", "with_pieces"}` to `{"tokens": [id, ...]}`, or with
/// pieces `{"tokens": [{"id", "piece"}, ...]}`, a piece being a string, or its bytes when it is not whole UTF-8.
pub fn tokenize(tok: &crate::tokenizer::Tokenizer, body: &[u8]) -> anyhow::Result<Value> {
    let v: Value = serde_json::from_slice(body)?;
    let content = v["content"].as_str().context("content: a string is required")?;
    let flag = |k: &str| -> anyhow::Result<bool> { Ok(match &v[k] { Value::Null => false, x => x.as_bool().with_context(|| format!("{k}: not a boolean"))? }) };
    let ids = tok.encode_special(content, flag("add_special")?)?;
    if !flag("with_pieces")? { return Ok(serde_json::json!({"tokens": ids})); }
    let tokens: Vec<Value> = ids.iter().map(|&id| {
        let b = tok.token_bytes(id);
        let piece = match std::str::from_utf8(b) { Ok(s) => Value::from(s), Err(_) => Value::from(b.to_vec()) };
        serde_json::json!({"id": id, "piece": piece})
    }).collect();
    Ok(serde_json::json!({"tokens": tokens}))
}

/// llama.cpp's `POST /detokenize`: `{"tokens": [id, ...]}` to `{"content": text}`.
pub fn detokenize(tok: &crate::tokenizer::Tokenizer, body: &[u8]) -> anyhow::Result<Value> {
    let v: Value = serde_json::from_slice(body)?;
    let ids = match &v["tokens"] {
        Value::Null => vec![],
        Value::Array(a) => a.iter().map(|t| t.as_u64().filter(|&t| (t as usize) < tok.vocab_size()).map(|t| t as u32)
            .with_context(|| format!("tokens: {t} is not a token id"))).collect::<anyhow::Result<Vec<_>>>()?,
        _ => bail!("tokens: an array of ids is required"),
    };
    Ok(serde_json::json!({"content": tok.decode(&ids)?}))
}

/// An Anthropic Messages API request (`POST /v1/messages`, what Claude Code sends) as the OpenAI chat request
/// `chat_request` reads: the system blocks become a system message, `tool_use` blocks tool calls, `tool_result`
/// blocks tool messages, and `thinking: {"type": "enabled"}` / `{"type": "disabled"}` turns thinking on / off.
/// User and `tool_result` image blocks keep their position alongside text; server tools are dropped.
pub fn messages_body(body: &[u8]) -> anyhow::Result<Vec<u8>> {
    let j: Json = serde_json::from_slice(body)?;
    let s = |x: &str| Json::Str(x.into());
    let obj = |v: Vec<(&str, Json)>| Json::Obj(v.into_iter().map(|(k, v)| (k.to_string(), v)).collect());
    // A string, or the text of an array of blocks.
    let text = |c: &Json| match c {
        Json::Str(t) => t.clone(),
        Json::Arr(a) => a.iter().filter(|b| b.get("type").as_str() == Some("text")).filter_map(|b| b.get("text").as_str()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    };
    let image_part = |b: &Json| {
        let src = b.get("source");
        let url = src.get("url").as_str().map(str::to_owned).or_else(|| {
            (src.get("type").as_str() == Some("base64")).then(|| {
                format!("data:{};base64,{}", src.get("media_type").as_str().unwrap_or("image/png"), src.get("data").as_str().unwrap_or(""))
            })
        });
        url.filter(|u| !u.is_empty() && !u.ends_with(";base64,")).map(|url| {
            obj(vec![("type", s("image_url")), ("image_url", obj(vec![("url", Json::Str(url))]))])
        })
    };
    let mut msgs = vec![];
    let sys = text(j.get("system"));
    if !sys.is_empty() { msgs.push(obj(vec![("role", s("system")), ("content", Json::Str(sys))])); }
    let Json::Arr(ms) = j.get("messages") else { bail!("missing messages") };
    for m in ms {
        let role = m.get("role").as_str().context("message without role")?;
        let blocks = match m.get("content") { Json::Str(t) => vec![obj(vec![("type", s("text")), ("text", s(t))])], Json::Arr(a) => a.clone(), _ => bail!("bad content") };
        let (mut texts, mut parts, mut calls, mut reasoning) = (vec![], vec![], vec![], String::new());
        for b in &blocks {
            match (role, b.get("type").as_str().unwrap_or("")) {
                ("assistant", "text") => texts.push(b.get("text").as_str().unwrap_or("").to_string()),
                (_, "text") => parts.push(obj(vec![("type", s("text")), ("text", s(b.get("text").as_str().unwrap_or("")))])),
                ("assistant", "image") => {}
                (_, "image") => if let Some(img) = image_part(b) { parts.push(img); }
                ("assistant", "thinking") => reasoning += b.get("thinking").as_str().unwrap_or(""),
                ("assistant", "tool_use") => calls.push(obj(vec![("id", b.get("id").clone()), ("type", s("function")),
                    ("function", obj(vec![("name", b.get("name").clone()), ("arguments", b.get("input").clone())]))])),
                ("user", "tool_result") => {
                    if !parts.is_empty() {
                        msgs.push(obj(vec![("role", s(role)), ("content", Json::Arr(std::mem::take(&mut parts)))]));
                    }
                    let is_error = matches!(b.get("is_error"), Json::Bool(true));
                    let mut res_parts = vec![];
                    let mut has_image = false;
                    if let Json::Arr(a) = b.get("content") {
                        for p in a {
                            match p.get("type").as_str().unwrap_or("") {
                                "text" => if let Some(t) = p.get("text").as_str() { res_parts.push(Ok(t.to_string())); }
                                "image" => if let Some(img) = image_part(p) { has_image = true; res_parts.push(Err(img)); }
                                _ => {}
                            }
                        }
                    }
                    let content = if has_image {
                        if is_error {
                            match res_parts.first_mut() {
                                Some(Ok(t)) => *t = format!("Error: {t}"),
                                _ => res_parts.insert(0, Ok("Error:".into())),
                            }
                        }
                        Json::Arr(res_parts.into_iter().map(|p| match p {
                            Ok(t) => obj(vec![("type", s("text")), ("text", Json::Str(t))]),
                            Err(img) => img,
                        }).collect())
                    } else {
                        let mut c = text(b.get("content"));
                        if is_error { c = format!("Error: {c}"); }
                        Json::Str(c)
                    };
                    msgs.push(obj(vec![("role", s("tool")), ("tool_call_id", b.get("tool_use_id").clone()), ("content", content)]));
                }
                _ => {}
            }
        }
        if role == "assistant" {
            let mut a = vec![("role", s("assistant")), ("content", Json::Str(texts.join("\n")))];
            if !reasoning.is_empty() { a.push(("reasoning_content", Json::Str(reasoning))); }
            if !calls.is_empty() { a.push(("tool_calls", Json::Arr(calls))); }
            msgs.push(obj(a));
        } else if !parts.is_empty() {
            msgs.push(obj(vec![("role", s(role)), ("content", Json::Arr(parts))]));
        }
    }
    let mut out = vec![("messages", Json::Arr(msgs))];
    if let Json::Arr(ts) = j.get("tools") {
        // Server tools (web search and the like) have a type other than "custom" and no input_schema.
        let ts = ts.iter().filter(|t| !matches!(t.get("input_schema"), Json::Null)).map(|t| obj(vec![("type", s("function")),
            ("function", obj(vec![("name", t.get("name").clone()), ("description", t.get("description").clone()), ("parameters", t.get("input_schema").clone())]))]));
        out.push(("tools", Json::Arr(ts.collect())));
    }
    match j.get("tool_choice").get("type").as_str() {
        Some("any") => out.push(("tool_choice", s("required"))),
        Some("none") => out.push(("tool_choice", s("none"))),
        Some("tool") => out.push(("tool_choice", obj(vec![("type", s("function")), ("function", obj(vec![("name", j.get("tool_choice").get("name").clone())]))]))),
        _ => {}
    }
    for (from, to) in [("max_tokens", "max_tokens"), ("temperature", "temperature"), ("top_p", "top_p"), ("min_p", "min_p"), ("top_k", "top_k"), ("stop_sequences", "stop"), ("stream", "stream"), ("cvec", "cvec")] {
        if !matches!(j.get(from), Json::Null) { out.push((to, j.get(from).clone())); }
    }
    match j.get("thinking").get("type").as_str() {
        Some("enabled") => {
            out.push(("chat_template_kwargs", obj(vec![("enable_thinking", Json::Bool(true))])));
            if !matches!(j.get("thinking").get("budget_tokens"), Json::Null) {
                out.push(("thinking_budget", j.get("thinking").get("budget_tokens").clone()));
            }
        }
        // Without this the server default (`--think`) applies, and a client could not turn thinking off.
        Some("disabled") => out.push(("chat_template_kwargs", obj(vec![("enable_thinking", Json::Bool(false))]))),
        _ => {}
    }
    Ok(obj(out).dump().into_bytes())
}

#[cfg(test)]
mod messages_tests {
    use super::messages_body;

    /// `serve --reasoning-effort` fills only a request that names no effort; "none" also turns thinking off.
    #[test]
    fn server_default_effort() {
        let req = |b: &str| super::chat_request(b.as_bytes()).unwrap();
        let mut q = req(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        q.default_effort(Some("xhigh"));
        assert_eq!((q.reasoning_effort.as_deref(), q.think), (Some("xhigh"), None));
        let mut q = req(r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"low"}"#);
        q.default_effort(Some("xhigh"));
        assert_eq!(q.reasoning_effort.as_deref(), Some("low"));
        let mut q = req(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        q.default_effort(Some("none"));
        assert_eq!(q.think, Some(false));
        // "off" is "none", from the flag and from a request (Inkling 2 and Kolibri know only "none").
        let mut q = req(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        q.default_effort(Some("off"));
        assert_eq!((q.reasoning_effort.as_deref(), q.think), (Some("none"), Some(false)));
        let q = req(r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"off"}"#);
        assert_eq!((q.reasoning_effort.as_deref(), q.think), (Some("none"), Some(false)));
        let mut q = req(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        q.default_effort(None);
        assert_eq!((q.reasoning_effort, q.think), (None, None));
    }

    /// `--reasoning-effort` must not re-enable thinking on requests that disabled it (`enable_thinking: false`,
    /// Anthropic `thinking.type: "disabled"`, or `response_format`/`grammar`), and `--reasoning-effort none|off|0`
    /// must not override an explicit `enable_thinking: true` or Anthropic `thinking.type: "enabled"`.
    #[test]
    fn server_default_effort_respects_request_thinking_switch() {
        let req = |b: &str| super::chat_request(b.as_bytes()).unwrap();
        let anth = |b: &str| super::chat_request(&messages_body(b.as_bytes()).unwrap()).unwrap();

        // Request explicitly turns thinking off (or uses response_format without enable_thinking: true).
        for mut q in [
            req(r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":false}}"#),
            req(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_object"}}"#),
            anth(r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"}}"#),
        ] {
            q.default_effort(Some("high"));
            assert_eq!((q.reasoning_effort.as_deref(), q.think), (None, Some(false)));
            assert_eq!(crate::inkling2::chat::parse_effort(q.reasoning_effort.as_deref(), q.think, true).unwrap(), "0");
            assert_eq!(crate::kolibri::chat::effort(q.think, q.reasoning_effort.as_deref()), "none");
            assert_eq!(crate::nemochonk::chat::effort(q.think, q.reasoning_effort.as_deref()), "low");
        }

        // Request explicitly turns thinking on: server default none/off/0 must not force thinking back off.
        for srv in ["none", "off", "0", "0.0"] {
            for mut q in [
                req(r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true}}"#),
                anth(r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":256}}"#),
            ] {
                q.default_effort(Some(srv));
                assert_eq!((q.reasoning_effort.as_deref(), q.think), (None, Some(true)), "server default {srv}");
                let (_, q4_think) = crate::chat::Template::Qwen4 { effort: None }.with_effort(q.reasoning_effort.as_deref(), q.think);
                assert_eq!(q4_think, Some(true), "Qwen4 with server default {srv}");
                assert_eq!(crate::inkling2::chat::parse_effort(q.reasoning_effort.as_deref(), q.think, false).unwrap(), "0.9", "Inkling 2 with server default {srv}");
                assert_eq!(crate::kolibri::chat::effort(q.think, q.reasoning_effort.as_deref()), "high", "Kolibri with server default {srv}");
                assert_eq!(crate::nemochonk::chat::effort(q.think, q.reasoning_effort.as_deref()), "high", "NemoChonk with server default {srv}");
            }
        }

        // A non-zero server default still supplies the effort level when the request enables thinking.
        let mut q = req(r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true}}"#);
        q.default_effort(Some("low"));
        assert_eq!((q.reasoning_effort.as_deref(), q.think), (Some("low"), Some(true)));
    }

    /// `thinking` maps to the template's `enable_thinking`, both ways, and its budget to `thinking_budget`.
    #[test]
    fn thinking_turns_thinking_on_and_off() {
        let mapped = |thinking: &str| {
            let body = format!(r#"{{"model":"m","max_tokens":8,"messages":[{{"role":"user","content":"hi"}}]{thinking}}}"#);
            let v: serde_json::Value = serde_json::from_slice(&messages_body(body.as_bytes()).unwrap()).unwrap();
            (v["chat_template_kwargs"]["enable_thinking"].clone(), v["thinking_budget"].clone())
        };
        assert_eq!(mapped(r#","thinking":{"type":"enabled","budget_tokens":512}"#), (serde_json::json!(true), serde_json::json!(512)));
        assert_eq!(mapped(r#","thinking":{"type":"disabled"}"#), (serde_json::json!(false), serde_json::Value::Null));
        assert_eq!(mapped(""), (serde_json::Value::Null, serde_json::Value::Null));  // the server default
    }

    /// Interleaved text and image blocks in Anthropic `user` messages keep their original order.
    #[test]
    fn user_messages_preserve_text_and_image_order() {
        let anth = |b: &str| super::chat_request(&messages_body(b.as_bytes()).unwrap()).unwrap();
        let mark = crate::chat::IMAGE_MARK;

        // Standard Anthropic vision order: image first, question second.
        let q = anth(r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}},
            {"type":"text","text":"What is this?"}
        ]}]}"#);
        assert_eq!(q.messages[0].content, format!("{mark}\nWhat is this?"));
        assert_eq!(q.messages[0].images, ["data:image/png;base64,AA=="]);

        // Multi-image interleaved prompt: labels stay paired with their images; empty base64 is skipped.
        let q = anth(r#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[
            {"type":"text","text":"Before:"},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}},
            {"type":"image","source":{"type":"base64","media_type":"image/png","data":""}},
            {"type":"text","text":"After:"},
            {"type":"image","source":{"type":"url","url":"https://example.com/b.png"}}
        ]}]}"#);
        assert_eq!(q.messages[0].content, format!("Before:\n{mark}\nAfter:\n{mark}"));
        assert_eq!(q.messages[0].images, ["data:image/png;base64,AA==", "https://example.com/b.png"]);
    }

    /// Anthropic `tool_result` blocks keep image blocks in order alongside text and `is_error`, while
    /// text-only results remain plain strings and non-URL image sources are still rejected by `chat_request`.
    #[test]
    fn tool_result_preserves_images_and_error_prefix() {
        let mark = crate::chat::IMAGE_MARK;

        let body = r#"{"model":"m","max_tokens":8,"messages":[
            {"role":"assistant","content":[{"type":"tool_use","id":"t1","name":"snap","input":{}}]},
            {"role":"user","content":[
                {"type":"tool_result","tool_use_id":"t1","content":[
                    {"type":"text","text":"Screenshot:"},
                    {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}},
                    {"type":"text","text":"Done"}
                ]},
                {"type":"tool_result","tool_use_id":"t2","is_error":true,"content":[
                    {"type":"text","text":"failed"},
                    {"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"BB=="}}
                ]},
                {"type":"tool_result","tool_use_id":"t3","is_error":true,"content":[
                    {"type":"image","source":{"type":"url","url":"https://example.com/err.png"}}
                ]},
                {"type":"tool_result","tool_use_id":"t4","is_error":true,"content":[
                    {"type":"text","text":"plain"}
                ]}
            ]}
        ]}"#;
        let translated = messages_body(body.as_bytes()).unwrap();
        let v: serde_json::Value = serde_json::from_slice(&translated).unwrap();
        assert!(v["messages"][4]["content"].is_string(), "text-only tool_result stays a string");

        let q = super::chat_request(&translated).unwrap();
        assert_eq!(q.messages[1].role, "tool");
        assert_eq!(q.messages[1].content, format!("Screenshot:\n{mark}\nDone"));
        assert_eq!(q.messages[1].images, ["data:image/png;base64,AA=="]);

        assert_eq!(q.messages[2].content, format!("Error: failed\n{mark}"));
        assert_eq!(q.messages[2].images, ["data:image/jpeg;base64,BB=="]);

        assert_eq!(q.messages[3].content, format!("Error:\n{mark}"));
        assert_eq!(q.messages[3].images, ["https://example.com/err.png"]);

        assert_eq!(q.messages[4].content, "Error: plain");
        assert!(q.messages[4].images.is_empty());

        // Rendered prompt preserves one IMAGE_MARK per image across tool responses.
        let rendered = crate::chat::Template::Xml.render(&q.messages, &[], false, false, true);
        let n_imgs: usize = q.messages.iter().map(|m| m.images.len()).sum();
        assert_eq!((n_imgs, rendered.matches(mark).count()), (3, 3));

        // Security boundary: a local file path inside a tool_result image is still rejected.
        let bad = messages_body(br#"{"model":"m","max_tokens":8,"messages":[{"role":"user","content":[
            {"type":"tool_result","tool_use_id":"t1","content":[{"type":"image","source":{"type":"url","url":"/etc/hostname"}}]}
        ]}]}"#).unwrap();
        assert!(super::chat_request(&bad).is_err());
    }

    /// Plain text-only `assistant` turns (string or text blocks, with no `tool_use` or `thinking`)
    /// stay in the translated conversation history.
    #[test]
    fn text_only_assistant_turns_are_preserved() {
        let body = r#"{"model":"m","max_tokens":8,"messages":[
            {"role":"user","content":"first"},
            {"role":"assistant","content":"plain string reply"},
            {"role":"user","content":"second"},
            {"role":"assistant","content":[{"type":"text","text":"line 1"},{"type":"text","text":"line 2"}]},
            {"role":"user","content":"third"}
        ]}"#;
        let q = super::chat_request(&messages_body(body.as_bytes()).unwrap()).unwrap();
        let summary: Vec<_> = q.messages.iter().map(|m| (m.role.as_str(), m.content.as_str(), m.calls.len(), m.reasoning.as_deref())).collect();
        assert_eq!(summary, [
            ("user", "first", 0, None),
            ("assistant", "plain string reply", 0, None),
            ("user", "second", 0, None),
            ("assistant", "line 1\nline 2", 0, None),
            ("user", "third", 0, None),
        ]);
    }

    /// A `user` turn mixing `tool_result` with surrounding text/image blocks preserves exact order.
    #[test]
    fn mixed_user_tool_result_preserves_surrounding_text_and_image_order() {
        let mark = crate::chat::IMAGE_MARK;
        let body = r#"{"model":"m","max_tokens":8,"messages":[
            {"role":"assistant","content":[
                {"type":"tool_use","id":"t1","name":"snap","input":{}},
                {"type":"tool_use","id":"t2","name":"check","input":{}}
            ]},
            {"role":"user","content":[
                {"type":"text","text":"Before:"},
                {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AA=="}},
                {"type":"tool_result","tool_use_id":"t1","content":[
                    {"type":"text","text":"Tool shot:"},
                    {"type":"image","source":{"type":"base64","media_type":"image/png","data":"BB=="}}
                ]},
                {"type":"text","text":"Between"},
                {"type":"tool_result","tool_use_id":"t2","content":"ok"},
                {"type":"image","source":{"type":"url","url":"https://example.com/c.png"}},
                {"type":"text","text":"After"}
            ]}
        ]}"#;
        let q = super::chat_request(&messages_body(body.as_bytes()).unwrap()).unwrap();
        let roles_and_text: Vec<_> = q.messages.iter().skip(1).map(|m| (m.role.as_str(), m.content.as_str())).collect();
        assert_eq!(roles_and_text, [
            ("user", format!("Before:\n{mark}").as_str()),
            ("tool", format!("Tool shot:\n{mark}").as_str()),
            ("user", "Between"),
            ("tool", "ok"),
            ("user", format!("{mark}\nAfter").as_str()),
        ]);
        let images: Vec<&str> = q.messages.iter().flat_map(|m| m.images.iter().map(String::as_str)).collect();
        assert_eq!(images, ["data:image/png;base64,AA==", "data:image/png;base64,BB==", "https://example.com/c.png"]);
        let rendered = crate::chat::Template::Xml.render(&q.messages, &[], false, false, true);
        assert_eq!(rendered.matches(mark).count(), 3);
        let p_before = rendered.find("Before:").unwrap();
        let p_tool1 = rendered.find("Tool shot:").unwrap();
        let p_between = rendered.find("Between").unwrap();
        let p_tool2 = rendered.find("<tool_response>\nok\n</tool_response>").unwrap();
        let p_after = rendered.find("After").unwrap();
        assert!(p_before < p_tool1 && p_tool1 < p_between && p_between < p_tool2 && p_tool2 < p_after);
    }
}

#[cfg(test)]
mod stats_tests {
    use super::Stats;

    /// `efforts` starts empty and stays out of the `GET /api/stats` JSON, so the page's panel is unchanged.
    #[test]
    fn efforts_stay_out_of_the_stats_json() {
        let s = Stats::default();
        assert!(s.efforts.is_empty());
        assert!(serde_json::to_value(&s).unwrap().get("efforts").is_none());
    }

    /// The live fields follow a request: reading while the prompt prefills, generating while it decodes, idle after.
    #[test]
    fn live_state_transitions() {
        let mut s = Stats::default();
        assert_eq!(s.state, "idle");
        assert_eq!((s.live_prompt, s.live_prompt_read), (0, 0));
        s.start_prefill(1500);
        assert_eq!(s.state, "reading");
        assert_eq!((s.live_prompt, s.live_prompt_read, s.live_prefill_tok_s), (1500, 0, 0.0));
        s.finish_prefill(1200, 2.0);
        assert_eq!(s.state, "generating");
        assert_eq!(s.live_prompt_read, 1200);
        assert!((s.live_prefill_tok_s - 600.0).abs() < 1e-9);
        s.busy = 0;
        s.live_tokens = 120;
        s.finish_request();
        assert_eq!((s.state, s.live_tokens, s.live_prompt, s.live_prompt_read, s.live_prefill_tok_s), ("idle", 0, 0, 0, 0.0));
    }

    /// Finishing one request under `--parallel` leaves the newest in-flight request's live fields alone.
    #[test]
    fn finish_request_keeps_live_values_while_others_are_busy() {
        let mut s = Stats::default();
        s.start_prefill(800);
        s.finish_prefill(800, 1.0);
        s.busy = 1;
        s.finish_request();
        assert_eq!(s.state, "generating");
        assert_eq!(s.live_prompt_read, 800);
        s.busy = 0;
        s.finish_request();
        assert_eq!(s.state, "idle");
    }

    /// `state` and the live fields are in the JSON, and `draft_kind` names the speculative drafter.
    #[test]
    fn live_fields_and_draft_kind_serialize() {
        let mut s = Stats::default();
        s.draft_kind = Some("mtp");
        s.start_prefill(2048);
        let v = serde_json::to_value(&s).unwrap();
        assert_eq!(v["state"], "reading");
        assert_eq!(v["live_prompt"], 2048);
        assert_eq!(v["live_prompt_read"], 0);
        assert_eq!(v["live_prefill_tok_s"], 0.0);
        assert_eq!(v["draft_kind"], "mtp");
    }

    #[test]
    fn oom_clears_after_success_or_unload() {
        use super::Last;
        let mut s = Stats { last_error: Some("out of memory"), notes: vec!["no drafts".into()], ..Default::default() };
        s.record(Last { finish: "error".into(), ..Default::default() });
        assert!(s.last_error.is_some());
        s.record(Last { finish: "stop".into(), ..Default::default() });
        assert!(s.last_error.is_none());
        s.last_error = Some("out of memory");
        s.unload(None);
        assert!(s.last_error.is_none() && s.notes.is_empty());
    }

    /// A model becoming "loading" shows as `state: "loading"`, and unloading it returns to idle.
    #[test]
    fn unload_marks_loading() {
        let mut s = Stats::default();
        s.unload(Some("m".into()));
        assert_eq!((s.state, s.loading), ("loading", true));
        s.unload(None);
        assert_eq!((s.state, s.loading), ("idle", false));
    }

    /// `unload` rebuilds the stats from defaults: a freed model takes its `reasoning_effort` levels with it.
    #[test]
    fn unload_clears_efforts() {
        let mut s = Stats::default();
        s.efforts = vec!["none".into(), "low".into()];
        s.unload(None);
        assert!(s.efforts.is_empty());
    }
}

#[cfg(test)]
mod phase_request_tests {
    #[test]
    fn chat_request_parses_phase_temperatures() {
        let q = crate::serve::chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"think_temperature":0.9,"answer_temperature":0.6}"#).unwrap();
        assert_eq!((q.think_temperature, q.answer_temperature), (Some(0.9), Some(0.6)));
        let q = crate::serve::chat_request(br#"{"messages":[{"role":"user","content":"hi"}]}"#).unwrap();
        assert_eq!((q.think_temperature, q.answer_temperature), (None, None));
    }
}

#[cfg(test)]
mod progress_tests {
    use std::io::Read;
    use std::time::Duration;

    // Other tests also update the process-wide prefill counters. A lock shared only by the
    // progress tests cannot keep those writes out of the interval between samples.
    fn run_in_isolation() -> bool {
        let thread = std::thread::current();
        let name = thread.name().unwrap();
        if std::env::var("STRATA_TEST_PROGRESS").as_deref() == Ok(name) { return false; }
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name, "--nocapture"]).env("STRATA_TEST_PROGRESS", name).output().unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success() && stdout.contains("1 passed"), "{stdout}{}", String::from_utf8_lossy(&out.stderr));
        true
    }

    #[test]
    fn cancelled_prefill_socket_is_scoped_to_one_request() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let client = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let server = l.accept().unwrap().0;
        let result = super::PrefillWatch::socket(&server).unwrap().run(|| {
            assert!(!super::prefill_cancelled());
            drop(client);
            let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !super::prefill_cancelled() {
                assert!(std::time::Instant::now() < until);
                std::thread::yield_now();
            }
            Ok(vec![0.0])
        });
        assert!(result.unwrap_err().is::<super::ClientGone>());
        assert!(!super::prefill_cancelled());
    }

    /// Runs `f` as the prompt phase of a 100-token prompt with 40 tokens cached, and returns the `prompt_progress`
    /// chunks it wrote.
    fn progress_of(f: impl FnOnce() -> anyhow::Result<()>) -> (anyhow::Result<()>, Vec<serde_json::Value>) {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let mut client = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let server = l.accept().unwrap().0;
        let r = super::alive_progress(&server, 100, serde_json::json!({}), f);
        drop(server);
        let mut out = String::new();
        client.read_to_string(&mut out).unwrap();
        let chunks = out.split("\n\n").filter_map(|m| m.strip_prefix("data: ")).map(|m| serde_json::from_str(m).unwrap()).collect();
        (r, chunks)
    }

    fn counts(c: &serde_json::Value) -> (Option<u64>, Option<u64>, Option<u64>) {
        let p = &c["prompt_progress"];
        (p["total"].as_u64(), p["cache"].as_u64(), p["processed"].as_u64())
    }

    #[test]
    fn prompt_progress_ends_at_total() {
        if run_in_isolation() { return; }
        let (r, chunks) = progress_of(|| {
            crate::term::reused(40);
            for _ in 0..2 {
                std::thread::sleep(Duration::from_millis(150));
                crate::term::prefilled(20);
            }
            // Only 80 of the 100 tokens were counted, like the prefill loops that leave the last one out.
            Ok(())
        });
        assert!(r.is_ok());
        assert_eq!(chunks.first().map(counts), Some((Some(100), Some(40), Some(40))), "{chunks:?}");
        assert_eq!(chunks.last().map(counts), Some((Some(100), Some(40), Some(100))), "{chunks:?}");
        assert!(super::chat_request(br#"{"messages":[{"role":"user","content":"a"}],"return_progress":true}"#).unwrap().return_progress);
    }

    #[test]
    fn failed_prefill_keeps_the_count_it_really_read() {
        if run_in_isolation() { return; }
        let (r, chunks) = progress_of(|| {
            crate::term::reused(40);
            std::thread::sleep(Duration::from_millis(150));
            crate::term::prefilled(20);
            std::thread::sleep(Duration::from_millis(150));
            anyhow::bail!("out of memory")
        });
        assert!(r.is_err());
        assert!(!chunks.is_empty());
        assert!(chunks.iter().all(|c| counts(c).2 < Some(100)), "a failed prompt must not report all of it read: {chunks:?}");
        assert_eq!(chunks.last().map(counts), Some((Some(100), Some(40), Some(60))), "{chunks:?}");
    }

    #[test]
    fn failure_before_anything_was_read_writes_no_progress() {
        if run_in_isolation() { return; }
        let (r, chunks) = progress_of(|| anyhow::bail!("cache lookup failed"));
        assert!(r.is_err());
        assert!(chunks.is_empty(), "{chunks:?}");
    }
}

#[cfg(test)]
mod error_reply_tests {
    #[test]
    fn a_failed_request_is_a_400_or_a_line_of_its_stream() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let c = std::net::TcpStream::connect(l.local_addr().unwrap()).unwrap();
        let msg = super::too_long_for(9000, 4096, "no room for 96 MiB, 12 MiB are free");
        assert_eq!(msg, "prompt is too long: 9000 tokens, the limit is 4096 (the request exceeds the available context size; no room for 96 MiB, 12 MiB are free)");
        let err = anyhow::anyhow!("{msg}");
        let message = |b: &str| serde_json::from_str::<serde_json::Value>(b).unwrap()["error"]["message"].as_str().unwrap().to_string();

        let whole = super::error_reply(&c, false, &err);
        let (head, body) = whole.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 400 Bad Request\r\n"), "{head}");
        assert!(head.contains(&format!("Content-Length: {}\r\n", body.len())), "{head}");
        assert_eq!(message(body), msg);

        let line = super::error_reply(&c, true, &err);
        assert!(!line.contains("HTTP/1.1"), "a second head inside the stream: {line}");
        // It ends the stream as an error of the main engine does: `[DONE]` only follows a whole reply.
        assert_eq!(line.matches("data: ").count(), 1, "{line}");
        assert_eq!(message(line.strip_prefix("data: ").unwrap().strip_suffix("\n\n").unwrap()), msg);
    }
}

#[cfg(test)]
mod call_id_tests {
    #[test]
    fn call_id_differs_in_a_row() {
        let (a, b) = (super::call_id(), super::call_id());
        assert_ne!(a, b);
        assert_eq!(a.split('_').nth(1), b.split('_').nth(1));
    }

    #[test]
    fn call_id_differs_after_restart() {
        // A restart: the counter starts again from 0, the start time is new.
        assert_ne!(super::call_id_at(100, 1, 0), super::call_id_at(101, 1, 0));
        assert_ne!(super::call_id_at(100, 1, 0), super::call_id_at(100, 2, 0));
    }
}
