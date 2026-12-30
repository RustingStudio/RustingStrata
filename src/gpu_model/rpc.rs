//! Layer stages on other machines (`--rpc`, `rpc-worker`). A worker runs the first layers of the model; the main
//! machine embeds the tokens, sends the rows through the workers in layer order, and runs the rest of the layers,
//! the head and sampling itself. One forward costs one round trip per worker.
//!
//! Plain TCP. A frame is a u32 LE body length, a u8 op and the body (little-endian fields), at most 1 GiB. The worker
//! answers HELLO, LOAD, STEP and PREFILL; RESET, SAVE_STATE, RESTORE_STATE and ROLLBACK have no answer. An error is
//! answered with ERR, in place of the next answer for a message without one, and the connection stays.

use super::{gq_min, prefill::HandOut, GpuModel};
use crate::backend::Backend;
use crate::model::Model;
use anyhow::{bail, ensure, Context};
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream, ToSocketAddrs};
use std::ops::Range;
use std::time::Duration;

/// Bumped when a frame changes: both machines must run the same protocol.
pub const VERSION: u32 = 3;
const MAGIC: &[u8] = b"STRATA-RPC";

/// The shared key from `STRATA_RPC_KEY`, empty when unset. A worker with a key takes only clients that send the same.
pub fn key() -> Vec<u8> { std::env::var("STRATA_RPC_KEY").unwrap_or_default().into_bytes() }

/// Compares in time that does not depend on where the keys differ.
fn same_key(a: &[u8], b: &[u8]) -> bool { a.len() == b.len() && a.iter().zip(b).fold(0u8, |d, (x, y)| d | (x ^ y)) == 0 }

/// A first frame is a HELLO with the magic and, when the worker has a key, the same key.
fn hello_ok(b: &[u8], want: &[u8]) -> bool {
    let mut r = Rd(b);
    r.bytes().is_ok_and(|m| m == MAGIC) && r.u32().is_ok() && r.bytes().is_ok_and(|k| want.is_empty() || same_key(k, want))
}
const MAX_FRAME: usize = 1 << 30;

pub const HELLO: u8 = 1;
pub const HELLO_OK: u8 = 2;
pub const LOAD: u8 = 3;
pub const LOADED: u8 = 4;
pub const STEP: u8 = 5;
pub const ROWS: u8 = 6;
pub const PREFILL: u8 = 7;
pub const RESET: u8 = 8;
pub const SAVE_STATE: u8 = 9;
pub const RESTORE_STATE: u8 = 10;
pub const ROLLBACK: u8 = 11;
pub const ERR: u8 = 12;
pub const SET_CVEC: u8 = 13;
pub const SET_CVEC_ON: u8 = 14;
pub const CVEC_OK: u8 = 15;

pub fn write_frame(w: &mut impl Write, op: u8, body: &[u8]) -> io::Result<()> {
    if body.len() > MAX_FRAME { return Err(io::Error::new(io::ErrorKind::InvalidInput, format!("message of {} bytes", body.len()))); }
    let mut b = Vec::with_capacity(5 + body.len());
    b.extend_from_slice(&(body.len() as u32).to_le_bytes());
    b.push(op);
    b.extend_from_slice(body);
    w.write_all(&b)
}

pub fn read_frame(r: &mut impl Read) -> io::Result<(u8, Vec<u8>)> { read_frame_max(r, MAX_FRAME) }

/// `read_frame` of a body up to `max` bytes.
fn read_frame_max(r: &mut impl Read, max: usize) -> io::Result<(u8, Vec<u8>)> {
    let mut h = [0u8; 5];
    r.read_exact(&mut h)?;
    let n = u32::from_le_bytes(h[..4].try_into().unwrap()) as usize;
    if n > max { return Err(io::Error::new(io::ErrorKind::InvalidData, format!("message of {n} bytes"))); }
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok((h[4], b))
}

/// A frame body being written.
#[derive(Default)]
pub struct Body(pub Vec<u8>);

impl Body {
    pub fn new() -> Self { Self::default() }
    pub fn u8(mut self, v: u8) -> Self { self.0.push(v); self }
    pub fn u32(mut self, v: u32) -> Self { self.0.extend_from_slice(&v.to_le_bytes()); self }
    pub fn u64(mut self, v: u64) -> Self { self.0.extend_from_slice(&v.to_le_bytes()); self }
    pub fn bytes(self, v: &[u8]) -> Self { let mut s = self.u32(v.len() as u32); s.0.extend_from_slice(v); s }
    pub fn str(self, v: &str) -> Self { self.bytes(v.as_bytes()) }
    pub fn u32s(self, v: &[u32]) -> Self { let mut s = self.u32(v.len() as u32); for x in v { s.0.extend_from_slice(&x.to_le_bytes()); } s }
    pub fn f32s(self, v: &[f32]) -> Self { let mut s = self.u32(v.len() as u32); for x in v { s.0.extend_from_slice(&x.to_le_bytes()); } s }
}

/// A frame body being read: every field checks that the bytes are there.
struct Rd<'a>(&'a [u8]);

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> anyhow::Result<&'a [u8]> {
        ensure!(n <= self.0.len(), "truncated message");
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }
    fn u8(&mut self) -> anyhow::Result<u8> { Ok(self.take(1)?[0]) }
    fn u32(&mut self) -> anyhow::Result<u32> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> anyhow::Result<u64> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn bytes(&mut self) -> anyhow::Result<&'a [u8]> { let n = self.u32()? as usize; self.take(n) }
    fn str(&mut self) -> anyhow::Result<String> { Ok(String::from_utf8_lossy(self.bytes()?).into_owned()) }
    fn words(&mut self) -> anyhow::Result<impl Iterator<Item = [u8; 4]> + 'a> {
        let n = self.u32()? as usize;
        let b = self.take(n.checked_mul(4).context("truncated message")?)?;
        Ok(b.chunks_exact(4).map(|c| c.try_into().unwrap()))
    }
    fn u32s(&mut self) -> anyhow::Result<Vec<u32>> { Ok(self.words()?.map(u32::from_le_bytes).collect()) }
    fn f32s(&mut self) -> anyhow::Result<Vec<f32>> { Ok(self.words()?.map(f32::from_le_bytes).collect()) }
}

/// What a worker says about itself.
#[derive(Debug, Clone, PartialEq)]
pub struct Hello {
    pub version: u32,
    pub file_size: u64,
    pub header_hash: u64,
    pub n_layer: u32,
    pub free_vram: u64,
    pub backend: String,
    pub device: String,
}

/// The main machine's connection to one worker, which runs the layers `range`.
pub struct Remote {
    s: TcpStream,
    startup_timeout: Duration,
    pub addr: String,
    pub range: Range<usize>,
    /// The worker's prefill chunk (0: it has none, the prompt goes through its decode step).
    chunk: usize,
}

/// Only the last device uploads the head. Deduct it before dividing dense layers by free memory.
pub fn dense_shares(m: &Model<'_>, free: &mut [f64]) -> anyhow::Result<()> {
    let head = super::part_weight_bytes(m, 0..0, true, true, super::TMAX);
    let last = free.last_mut().context("no local device")?;
    ensure!(*last > head as f64, "last GPU needs {} MiB for the output head alone", head >> 20);
    *last -= head as f64;
    Ok(())
}

impl Remote {
    pub fn connect(addr: &str) -> anyhow::Result<Remote> {
        let sa = addr.to_socket_addrs().with_context(|| format!("worker address {addr}"))?.next()
            .with_context(|| format!("worker address {addr}: no such host"))?;
        let s = TcpStream::connect_timeout(&sa, Duration::from_secs(10)).with_context(|| format!("cannot reach worker {addr}"))?;
        s.set_nodelay(true)?;
        let configured = std::env::var("STRATA_RPC_TIMEOUT").ok().and_then(|v| v.parse().ok());
        let secs = configured.unwrap_or(120);
        let startup_timeout = Duration::from_secs(configured.unwrap_or(600));
        s.set_read_timeout(Some(Duration::from_secs(secs)))?;
        s.set_write_timeout(Some(Duration::from_secs(secs)))?;
        Ok(Remote { s, startup_timeout, addr: addr.to_string(), range: 0..0, chunk: 0 })
    }

    fn lost(&self, e: io::Error) -> anyhow::Error {
        if e.kind() == io::ErrorKind::UnexpectedEof { anyhow::anyhow!("lost connection to worker {}: it closed the connection", self.addr) }
        else { anyhow::anyhow!("lost connection to worker {}: {e}", self.addr) }
    }

    pub fn send(&mut self, op: u8, body: &[u8]) -> anyhow::Result<()> {
        write_frame(&mut self.s, op, body).map_err(|e| self.lost(e))
    }

    fn recv(&mut self, want: u8) -> anyhow::Result<Vec<u8>> {
        let (op, b) = read_frame(&mut self.s).map_err(|e| self.lost(e))?;
        if op == ERR { bail!("worker {}: {}", self.addr, Rd(&b).str().unwrap_or_else(|_| "error".into())); }
        ensure!(op == want, "worker {}: unexpected answer {op}", self.addr);
        Ok(b)
    }

    // HELLO opens the device (possibly compiling kernels), LOAD uploads the weights.
    // Restore the shorter inference timeout even when the worker refuses a load.
    fn startup_reply(&mut self, want: u8) -> anyhow::Result<Vec<u8>> {
        let old = self.s.read_timeout()?;
        self.s.set_read_timeout(Some(self.startup_timeout))?;
        let result = self.recv(want);
        self.s.set_read_timeout(old)?;
        result
    }

    pub fn hello(&mut self) -> anyhow::Result<Hello> {
        self.send(HELLO, &Body::new().bytes(MAGIC).u32(VERSION).bytes(&key()).0)?;
        let b = self.startup_reply(HELLO_OK)?;
        let mut r = Rd(&b);
        let version = r.u32()?;
        ensure!(version == VERSION, "worker speaks another protocol version ({version}, this machine {VERSION}): update RustingStrata on both");
        Ok(Hello { version, file_size: r.u64()?, header_hash: r.u64()?, n_layer: r.u32()?, free_vram: r.u64()?, backend: r.str()?, device: r.str()? })
    }

    /// Load the layers `range` on the worker. Returns its rollback snapshots and draft length, which can be lower
    /// than asked (its backend verifies fewer rows).
    #[allow(clippy::too_many_arguments)]
    pub fn load(&mut self, range: Range<usize>, ctx: usize, chunk: usize, k: usize, kv: &str, llama_numerics: bool, spec_snap: bool) -> anyhow::Result<(usize, usize)> {
        self.send(LOAD, &Body::new().u32(range.start as u32).u32(range.end as u32).u64(ctx as u64).u64(chunk as u64)
            .u32(k as u32).str(kv).u8(llama_numerics as u8).u8(spec_snap as u8).0)?;
        let b = self.startup_reply(LOADED)?;
        let mut r = Rd(&b);
        let (nsnap, chunk, k) = (r.u32()? as usize, r.u64()? as usize, r.u32()? as usize);
        (self.range, self.chunk) = (range, chunk);
        Ok((nsnap, k))
    }

    /// Run `nt` rows at position `pos` through the worker's layers: `rows` becomes their output.
    pub fn step(&mut self, pos: usize, nt: usize, rows: &mut Vec<f32>) -> anyhow::Result<()> {
        self.send(STEP, &Body::new().u64(pos as u64).u32(nt as u32).f32s(rows).0)?;
        let out = Rd(&self.recv(ROWS)?).f32s()?;
        ensure!(out.len() == rows.len(), "worker {}: {} values for {}", self.addr, out.len(), rows.len());
        *rows = out;
        Ok(())
    }

    /// `step` for a prompt's `toks` at `pos`, in the worker's prefill chunks.
    pub fn prefill(&mut self, pos: usize, toks: &[u32], rows: &mut [f32]) -> anyhow::Result<()> {
        let d = rows.len() / toks.len().max(1);
        let n = if self.chunk == 0 { 1 } else { self.chunk };
        for (i, (ch, r)) in toks.chunks(n).zip(rows.chunks_mut(n * d)).enumerate() {
            let op = if self.chunk == 0 { STEP } else { PREFILL };
            let body = if op == STEP { Body::new().u64((pos + i * n) as u64).u32(1).f32s(r) } else { Body::new().u64((pos + i * n) as u64).u32s(ch).f32s(r) };
            self.send(op, &body.0)?;
            let out = Rd(&self.recv(ROWS)?).f32s()?;
            ensure!(out.len() == r.len(), "worker {}: {} values for {}", self.addr, out.len(), r.len());
            r.copy_from_slice(&out);
        }
        Ok(())
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec(&mut self, host: &crate::cvec::CvecHost) -> anyhow::Result<()> {
        self.send(SET_CVEC, &encode_cvec(host))?;
        let _ = self.recv(CVEC_OK)?;
        Ok(())
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec_enabled(&mut self, on: bool) -> anyhow::Result<()> {
        self.send(SET_CVEC_ON, &Body::new().u8(u8::from(on)).0)
    }
}

#[cfg(feature = "cvec")]
fn encode_cvec(host: &crate::cvec::CvecHost) -> Vec<u8> {
    let steered: Vec<u8> = host.steered.iter().map(|&b| u8::from(b)).collect();
    Body::new()
        .u8(host.mode as u8)
        .u32(host.first as u32)
        .u32(host.last as u32)
        .u32(host.n_embd as u32)
        .u8(u8::from(host.default_on))
        .u64(host.digest)
        .str(&host.summary)
        .bytes(&steered)
        .f32s(&host.s)
        .f32s(&host.dir)
        .0
}

#[cfg(feature = "cvec")]
fn decode_cvec(r: &mut Rd) -> anyhow::Result<crate::cvec::CvecHost> {
    let mode = match r.u8()? {
        0 => crate::cvec::CvecMode::Project,
        1 => crate::cvec::CvecMode::Add,
        m => bail!("invalid cvec mode {m}"),
    };
    let first = r.u32()? as usize;
    let last = r.u32()? as usize;
    let n_embd = r.u32()? as usize;
    let default_on_b = r.u8()?;
    ensure!(default_on_b <= 1, "invalid cvec default_on flag {default_on_b}");
    let default_on = default_on_b != 0;
    let digest = r.u64()?;
    let summary = r.str()?;
    let steered_b = r.bytes()?;
    ensure!(steered_b.iter().all(|&b| b <= 1), "invalid cvec steered mask");
    let steered: Vec<bool> = steered_b.iter().map(|&b| b != 0).collect();
    let s = r.f32s()?;
    let dir = r.f32s()?;
    let n_layer = steered.len();
    ensure!(n_layer > 0 && n_embd > 0, "invalid cvec dimensions ({n_layer}x{n_embd})");
    ensure!(s.len() == n_layer, "cvec scale length {} != {n_layer}", s.len());
    ensure!(dir.len() == n_layer.checked_mul(n_embd).context("cvec dir size overflow")?, "cvec dir length mismatch");
    ensure!(first <= last && last < n_layer, "cvec layer range {first}..={last} out of bounds for {n_layer}");
    ensure!(s.iter().all(|v| v.is_finite()) && dir.iter().all(|v| v.is_finite()), "cvec contains non-finite values");
    Ok(crate::cvec::CvecHost {
        dir,
        s,
        steered,
        mode,
        first,
        last,
        n_embd,
        default_on,
        digest,
        summary,
    })
}

/// Check that a worker serves the same model file as this machine (`Gguf::header_hash`).
pub fn check_model(addr: &str, h: &Hello, (size, hash): (u64, u64)) -> anyhow::Result<()> {
    ensure!(h.file_size == size && h.header_hash == hash,
        "worker {addr} has a different model file (size or header differs). Both machines need the same GGUF.");
    Ok(())
}

/// What the worker's command line fixes; LOAD must ask for the same.
pub struct WorkerOpts {
    /// `--kv` as `effective_kv` resolves it ("q8_0/q8_0").
    pub kv: String,
    pub llama_numerics: bool,
    pub fixed_experts: bool,
    pub vram_margin: usize,
}

/// Serve the layers of `m` to clients on `listener`, forever. `open` opens the GPU for a client's load.
pub fn serve_worker<'a>(m: &'a Model<'a>, open: &dyn Fn() -> anyhow::Result<Box<dyn Backend>>, opts: &WorkerOpts, listener: TcpListener) -> anyhow::Result<()> {
    // ponytail: one client at a time; a second one waits in the accept queue until the first leaves.
    for s in listener.incoming() {
        let s = match s { Ok(s) => s, Err(e) => { crate::say!("rpc-worker: {e}"); continue } };
        let peer = s.peer_addr().map_or_else(|_| "?".into(), |a| a.to_string());
        crate::say!("client {peer} connected");
        if let Err(e) = serve_client(m, open, opts, s) { crate::say!("client {peer}: {e:#}"); }
        crate::say!("client left, waiting");
    }
    Ok(())
}

/// One client's connection: its model lives until the client leaves.
fn serve_client<'a>(m: &'a Model<'a>, open: &dyn Fn() -> anyhow::Result<Box<dyn Backend>>, opts: &WorkerOpts, mut s: TcpStream) -> anyhow::Result<()> {
    s.set_nodelay(true)?;
    // A main machine that goes away without closing the connection (WiFi drop, sleep) is noticed in about a minute.
    socket2::SockRef::from(&s).set_tcp_keepalive(&socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(30)).with_interval(Duration::from_secs(10)).with_retries(3))?;
    // The first message comes soon; after it, main may stay idle for hours between requests.
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    let (mut gpu, mut g): (Option<Box<dyn Backend>>, Option<GpuModel<'a>>) = (None, None);
    let (mut first, mut pending, want) = (true, None::<String>, key());
    let r = loop {
        let f = if first { read_frame_max(&mut s, 64 + want.len().max(256)) } else { read_frame(&mut s) };
        if std::mem::take(&mut first) {
            // Anyone on the network can connect: only a HELLO gets further.
            let (op, b) = f.as_ref().map_err(|e| match e.kind() {
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => anyhow::anyhow!("sent nothing for 10 s"),
                _ => anyhow::anyhow!("{e}"),
            })?;
            // An old client sends no key: its version is checked by the client against HELLO_OK, so let it through
            // only when the worker has no key.
            if !(*op == HELLO && (hello_ok(b, &want) || want.is_empty() && Rd(b).bytes().is_ok_and(|m| m == MAGIC))) {
                let msg = if *op == HELLO && !want.is_empty() { "wrong STRATA_RPC_KEY: give both machines the same key" } else { "not a RustingStrata client" };
                let _ = write_frame(&mut s, ERR, &Body::new().str(msg).0);
                bail!("{msg}");
            }
            s.set_read_timeout(None)?;
        }
        let (op, b) = match f {
            Ok(f) => f,
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break Ok(()),
            Err(e) => break Err(e.into()),
        };
        // An error keeps the connection and the layers. One of a message without an answer waits for the next
        // message that has one, which it answers instead, so main sees it and the two stay in step.
        let answered = matches!(op, HELLO | LOAD | STEP | PREFILL | SET_CVEC);
        let (r, old) = match pending.take() {
            Some(e) if answered => (Err(anyhow::anyhow!(e)), true),
            p => { pending = p; (handle(m, open, opts, &mut gpu, &mut g, op, &b), false) }
        };
        let w = match r {
            Ok(Some((op, body))) => write_frame(&mut s, op, &body),
            Ok(None) => Ok(()),
            Err(e) => {
                if !old { crate::say!("error: {e:#}"); }
                if answered { write_frame(&mut s, ERR, &Body::new().str(&format!("{e:#}")).0) }
                else { pending.get_or_insert(format!("{e:#}")); Ok(()) }
            }
        };
        if let Err(e) = w { break Err(e.into()); }
    };
    if let Some(c) = g.as_ref().and_then(|g| g.cache.as_ref()) { c.save_profile()?; }
    r
}

fn loaded<'b, 'a>(g: &'b mut Option<GpuModel<'a>>) -> anyhow::Result<&'b mut GpuModel<'a>> { g.as_mut().context("no layers loaded") }

fn handle<'a>(m: &'a Model<'a>, open: &dyn Fn() -> anyhow::Result<Box<dyn Backend>>, opts: &WorkerOpts,
              gpu: &mut Option<Box<dyn Backend>>, g: &mut Option<GpuModel<'a>>, op: u8, b: &[u8]) -> anyhow::Result<Option<(u8, Vec<u8>)>> {
    let mut r = Rd(b);
    Ok(match op {
        HELLO => {
            ensure!(r.bytes()? == MAGIC, "not a RustingStrata client");
            let _client = r.u32()?;
            if gpu.is_none() && g.is_none() { *gpu = Some(open()?); }
            let free = match (gpu.as_ref(), g.as_ref()) { (Some(d), _) => d.mem_info()?.0, (None, Some(g)) => g.gpu.mem_info()?.0, _ => 0 };
            let name = gpu.as_ref().map(|d| (d.name().to_string(), d.device())).or_else(|| g.as_ref().map(|g| (g.gpu.name().to_string(), g.gpu.device()))).unwrap_or_default();
            let (size, hash) = m.w.g.header_hash();
            Some((HELLO_OK, Body::new().u32(VERSION).u64(size).u64(hash).u32(m.cfg.n_layer as u32).u64(free as u64).str(&name.0).str(&name.1).0))
        }
        LOAD => {
            let (a, e, ctx, chunk, k) = (r.u32()? as usize, r.u32()? as usize, r.u64()? as usize, r.u64()? as usize, r.u32()? as usize);
            let (kv, llama, snap) = (r.str()?, r.u8()? != 0, r.u8()? != 0);
            ensure!(kv == opts.kv, "the worker runs --kv {} and the main machine {kv}: give both the same --kv", opts.kv);
            ensure!(llama == opts.llama_numerics, "give both machines the same --llama-numerics");
            ensure!(a < e && e < m.cfg.n_layer, "layers {a}..{e} of {}: a worker runs some of the layers before the last", m.cfg.n_layer);
            ensure!((1..=1 << 24).contains(&ctx) && chunk <= ctx && k <= 64, "load of {ctx} positions, chunk {chunk}, {k} drafts: out of range");
            // A reload frees the old layers first.
            if let Some(old) = g.take() { drop(old); *gpu = Some(open()?); }
            let dev = match gpu.take() { Some(d) => d, None => open()? };
            // `snap`: the snapshots a verify writes when the drafts come from n-grams.
            let mut gm = GpuModel::load_part_snap(m, dev, ctx, chunk, opts.vram_margin, k, a..e, 1, None, snap)?;
            gm.kv_window_on = false;
            if opts.fixed_experts { gm.adapt_every = 0; }
            crate::say!("layers {a}-{} loaded", e - 1);
            let reply = Body::new().u32(gm.nsnap as u32).u64(gm.pf_chunk() as u64).u32(gm.k as u32).0;
            *g = Some(gm);
            Some((LOADED, reply))
        }
        STEP => {
            let (pos, nt, rows) = (r.u64()? as usize, r.u32()? as usize, r.f32s()?);
            Some((ROWS, Body::new().f32s(&loaded(g)?.rpc_step(pos, nt, &rows)?).0))
        }
        PREFILL => {
            let (pos, toks, rows) = (r.u64()? as usize, r.u32s()?, r.f32s()?);
            Some((ROWS, Body::new().f32s(&loaded(g)?.rpc_prefill(pos, &toks, &rows)?).0))
        }
        RESET => { loaded(g)?.reset()?; None }
        SAVE_STATE => { loaded(g)?.save_state()?; None }
        RESTORE_STATE => { loaded(g)?.restore_state()?; None }
        ROLLBACK => { let (start, keep) = (r.u64()? as usize, r.u64()? as usize); loaded(g)?.rollback(start, keep)?; None }
        SET_CVEC => {
            #[cfg(feature = "cvec")]
            {
                let host = decode_cvec(&mut r)?;
                let gm = loaded(g)?;
                ensure!(host.n_embd == gm.m.cfg.n_embd && host.steered.len() == gm.m.cfg.n_layer,
                    "cvec dimensions ({}x{}) do not match model ({}x{})", host.steered.len(), host.n_embd, gm.m.cfg.n_layer, gm.m.cfg.n_embd);
                gm.set_cvec(&host)?;
                Some((CVEC_OK, Vec::new()))
            }
            #[cfg(not(feature = "cvec"))]
            { bail!("worker built without cvec feature"); }
        }
        SET_CVEC_ON => {
            #[cfg(feature = "cvec")]
            {
                let on_b = r.u8()?;
                ensure!(on_b <= 1, "invalid cvec flag {on_b}");
                loaded(g)?.set_cvec_enabled(on_b != 0)?;
                None
            }
            #[cfg(not(feature = "cvec"))]
            { bail!("worker built without cvec feature"); }
        }
        _ => bail!("unknown message {op}"),
    })
}

/// The models `--rpc` cannot split: a draft head that reads hidden states of several layers, a second draft model,
/// and the PLE layers' shared history ring.
pub fn refuse(m: &Model<'_>) -> anyhow::Result<()> {
    ensure!(m.cfg.arch != crate::mellum::config::ARCH, "Mellum GPU does not support RPC");
    ensure!(m.cfg.eagle3.is_none(), "the EAGLE3 draft head does not work with --rpc");
    ensure!(m.cfg.dflash.is_none() && m.draft_model.is_none(), "draft models do not work with --rpc");
    ensure!((0..m.cfg.n_layer).all(|il| m.w.layer(il, "ple_key.weight").is_err()), "models with PLE layers do not work with --rpc");
    Ok(())
}

impl GpuModel<'_> {
    /// Put the workers in front of this model's layers (`load_split_from`'s `start`), in layer order, each with the
    /// rollback snapshots and draft length its LOAD answered. Returns the draft length every machine can run.
    pub fn set_rpc(&mut self, remotes: Vec<(Remote, usize, usize)>) -> usize {
        let nsnap = remotes.iter().fold(self.nsnap, |n, r| n.min(r.1));
        let k = remotes.iter().fold(self.k, |k, r| k.min(r.2));
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            (q.nsnap, q.kv_window_on) = (q.nsnap.min(nsnap), false);
            p = q.next.as_deref_mut();
        }
        self.rpc = remotes.into_iter().map(|r| r.0).collect();
        self.cap_k(k)
    }

    fn rpc_check(&mut self, pos: usize, nt: usize, rows: usize) -> anyhow::Result<()> {
        let d = self.m.cfg.hc_n.max(1) * self.m.cfg.n_embd;
        // Main's own layers failed after this worker ran its step, and main runs it again: the K/V rows are written
        // again, so going back is enough. Recurrent states cannot go back.
        if pos < self.pos && !self.has_delta() { self.pos = pos; }
        ensure!(pos == self.pos, "out of step (position {pos}, the worker is at {})", self.pos);
        ensure!(nt > 0 && rows == nt * d, "{rows} values for {nt} rows");
        ensure!(pos + nt <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        Ok(())
    }

    /// The worker's forward of `nt` rows at `pos`, as `pass` runs a part before the last.
    fn rpc_step(&mut self, pos: usize, nt: usize, rows: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.rpc_check(pos, nt, rows.len())?;
        ensure!(nt <= self.tmax(), "a step of {nt} rows, the worker takes {}", self.tmax());
        self.kv_room(nt)?;
        let seq = self.begin_seq();
        self.gpu.put(rows, &self.x, 0)?;
        let steps: Vec<i32> = (0..nt).flat_map(|t| [self.kv_row(pos + t) as i32, seq as i32]).collect();
        let rope: Vec<i32> = (0..nt).flat_map(|t| [(pos + t) as i32 + self.rope_offset, seq as i32]).collect();
        self.gpu.put(&steps, &self.step_buf, 0)?;
        self.gpu.put(&rope, &self.rope_buf, 0)?;
        self.run(nt)?;
        self.gpu.sync()?;
        self.finish(nt, gq_min(self.pos, nt), None)?;
        let xs = self.gpu.get::<f32>(&self.x, 0, rows.len())?;
        self.after_forward(nt)?;
        Ok(xs)
    }

    /// The worker's prefill chunk of `toks` at `pos`, as a part before the last runs it.
    fn rpc_prefill(&mut self, pos: usize, toks: &[u32], rows: &[f32]) -> anyhow::Result<Vec<f32>> {
        self.rpc_check(pos, toks.len(), rows.len())?;
        self.kv_room(toks.len())?;
        let mut o = HandOut::default();
        self.prefill_chunk_to(toks, Some((rows, &[])), None, Some(&mut o))?;
        Ok(o.xs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(op: u8, body: &[u8]) -> Vec<u8> { let mut v = vec![]; write_frame(&mut v, op, body).unwrap(); v }

    #[test]
    fn frame_round_trip() {
        let body = Body::new().u8(7).u32(1 << 20).u64(u64::MAX - 3).str("q8_0").u32s(&[1, 2, 3]).f32s(&[1.5, -0.0, f32::MIN_POSITIVE]).0;
        let v = frame(STEP, &body);
        assert_eq!(&v[..4], &(body.len() as u32).to_le_bytes());
        let (op, b) = read_frame(&mut &v[..]).unwrap();
        assert_eq!((op, &b), (STEP, &body));
        let mut r = Rd(&b);
        assert_eq!((r.u8().unwrap(), r.u32().unwrap(), r.u64().unwrap()), (7, 1 << 20, u64::MAX - 3));
        assert_eq!(r.str().unwrap(), "q8_0");
        assert_eq!(r.u32s().unwrap(), vec![1, 2, 3]);
        let f = r.f32s().unwrap();
        assert_eq!(f.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), [1.5f32, -0.0, f32::MIN_POSITIVE].map(f32::to_bits));
        assert!(r.0.is_empty());
    }

    #[test]
    fn truncated_frames_and_bodies_are_errors() {
        let v = frame(ROWS, &Body::new().f32s(&[1.0, 2.0]).0);
        for n in 0..v.len() { assert!(read_frame(&mut &v[..n]).is_err(), "{n} bytes"); }
        // A count past the body.
        let b = Body::new().u32(1000).0;
        assert!(Rd(&b).f32s().unwrap_err().to_string().contains("truncated"));
        assert!(Rd(&b).u32s().is_err());
        assert!(Rd(&[1, 2]).u32().is_err());
        // A count whose bytes overflow.
        assert!(Rd(&u32::MAX.to_le_bytes()).f32s().is_err());
    }

    #[test]
    fn oversized_frames_are_refused() {
        let mut v = ((MAX_FRAME + 1) as u32).to_le_bytes().to_vec();
        v.push(STEP);
        assert_eq!(read_frame(&mut &v[..]).unwrap_err().kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn hello_checks_the_key() {
        let hello = |k: &[u8]| Body::new().bytes(MAGIC).u32(VERSION).bytes(k).0;
        assert!(hello_ok(&hello(b""), b""));
        assert!(hello_ok(&hello(b"abc"), b""));
        assert!(hello_ok(&hello(b"abc"), b"abc"));
        assert!(!hello_ok(&hello(b"abd"), b"abc"));
        assert!(!hello_ok(&hello(b""), b"abc"));
        assert!(!hello_ok(&Body::new().bytes(b"OTHER").u32(VERSION).bytes(b"abc").0, b"abc"));
    }

    /// A fake worker on a local socket: it answers HELLO with `version`, then reads one frame and closes.
    fn fake_worker(version: u32, reply: Option<(u8, Vec<u8>)>) -> (String, std::thread::JoinHandle<()>) {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let (op, b) = read_frame(&mut s).unwrap();
            assert_eq!(op, HELLO);
            let mut r = Rd(&b);
            assert_eq!(r.bytes().unwrap(), MAGIC);
            assert_eq!(r.u32().unwrap(), VERSION);
            write_frame(&mut s, HELLO_OK, &Body::new().u32(version).u64(10).u64(20).u32(4).u64(1 << 30).str("cuda").str("test").0).unwrap();
            let _ = read_frame(&mut s);
            if let Some((op, b)) = reply { write_frame(&mut s, op, &b).unwrap(); }
        });
        (addr, t)
    }

    #[test]
    fn startup_restores_inference_timeout_even_on_load_error() {
        let (addr, t) = fake_worker(VERSION, Some((ERR, Body::new().str("load refused").0)));
        let mut r = Remote::connect(&addr).unwrap();
        r.s.set_read_timeout(Some(Duration::from_secs(17))).unwrap();
        let old = r.s.read_timeout().unwrap();
        r.hello().unwrap();
        assert_eq!(r.s.read_timeout().unwrap(), old);
        assert!(r.load(0..2, 256, 4, 0, "q4/q4", false, false).unwrap_err().to_string().contains("load refused"));
        assert_eq!(r.s.read_timeout().unwrap(), old);
        t.join().unwrap();
    }

    #[test]
    fn hello_checks_version_and_model() {
        let (addr, t) = fake_worker(VERSION, None);
        let mut r = Remote::connect(&addr).unwrap();
        let h = r.hello().unwrap();
        assert_eq!((h.file_size, h.header_hash, h.n_layer, h.backend.as_str()), (10, 20, 4, "cuda"));
        assert!(check_model(&addr, &h, (10, 20)).is_ok());
        assert!(check_model(&addr, &h, (10, 21)).unwrap_err().to_string().contains("different model file"));
        drop(r);
        t.join().unwrap();
        let (addr, t) = fake_worker(VERSION + 1, None);
        let e = Remote::connect(&addr).unwrap().hello().unwrap_err().to_string();
        assert!(e.contains("another protocol version"), "{e}");
        t.join().unwrap();
    }

    #[test]
    fn a_closed_worker_is_a_lost_connection_and_err_is_its_message() {
        let (addr, t) = fake_worker(VERSION, None);
        let mut r = Remote::connect(&addr).unwrap();
        r.hello().unwrap();
        let e = r.step(0, 1, &mut vec![0.0; 4]).unwrap_err().to_string();
        assert!(e.starts_with(&format!("lost connection to worker {addr}")), "{e}");
        t.join().unwrap();
        let (addr, t) = fake_worker(VERSION, Some((ERR, Body::new().str("out of step").0)));
        let mut r = Remote::connect(&addr).unwrap();
        r.hello().unwrap();
        let e = r.step(0, 1, &mut vec![0.0; 4]).unwrap_err().to_string();
        assert_eq!(e, format!("worker {addr}: out of step"));
        t.join().unwrap();
    }

    #[cfg(feature = "cvec")]
    #[test]
    fn cvec_frame_round_trip() {
        let host = crate::cvec::CvecHost {
            dir: vec![0.0, 0.0, 0.0, 0.0, 0.6, 0.8, 0.0, 0.0],
            s: vec![0.0, 2.5],
            steered: vec![false, true],
            mode: crate::cvec::CvecMode::Project,
            first: 1,
            last: 1,
            n_embd: 4,
            default_on: true,
            digest: 0xdead_beef,
            summary: "project:1-1 (1 steered)".to_string(),
        };
        let enc = encode_cvec(&host);
        let mut rd = Rd(&enc);
        let dec = decode_cvec(&mut rd).unwrap();
        assert!(rd.0.is_empty());
        assert_eq!(dec.mode, host.mode);
        assert_eq!((dec.first, dec.last, dec.n_embd, dec.default_on, dec.digest), (host.first, host.last, host.n_embd, host.default_on, host.digest));
        assert_eq!(dec.summary, host.summary);
        assert_eq!(dec.steered, host.steered);
        assert_eq!(dec.s, host.s);
        assert_eq!(dec.dir, host.dir);

        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = l.local_addr().unwrap().to_string();
        let expected_digest = host.digest;
        let t = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let (op, _) = read_frame(&mut s).unwrap();
            assert_eq!(op, HELLO);
            write_frame(&mut s, HELLO_OK, &Body::new().u32(VERSION).u64(10).u64(20).u32(2).u64(1 << 30).str("cuda").str("test").0).unwrap();
            let (op, b) = read_frame(&mut s).unwrap();
            assert_eq!(op, SET_CVEC);
            let got = decode_cvec(&mut Rd(&b)).unwrap();
            assert_eq!(got.digest, expected_digest);
            write_frame(&mut s, CVEC_OK, &[]).unwrap();
            let (op, b) = read_frame(&mut s).unwrap();
            assert_eq!(op, SET_CVEC_ON);
            assert_eq!(b, vec![0u8]);
        });
        let mut r = Remote::connect(&addr).unwrap();
        r.hello().unwrap();
        r.set_cvec(&host).unwrap();
        r.set_cvec_enabled(false).unwrap();
        t.join().unwrap();
    }
}
