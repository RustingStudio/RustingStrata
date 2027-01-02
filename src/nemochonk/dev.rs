//! NemoChonk decode with the residual streams on the GPU: one token at a time, or a token and its MTP draft, the layers' mixers (recurrent and
//! attention) chained on the device without a readback. The host steps in once a layer, for the FFN: the block input and
//! the router input come back in one readback, the host runs the FFN (`moe` or `dense`), and its output goes back up
//! with the stream write queued behind it. Where the host can wait for a part of the queue (`Ahead`), a MoE layer's router
//! logits and latent come back before its mixer has run, so the CPU experts start beside the mixer.
//! The attention runs here for a context of at most `CTX` keys, the model's indexer `top_k`: until then the indexer keeps
//! every key, so it needs no selection (`mix_attn`). Past that, and at every length where the card chooses the experts, the attention
//! reads the caches the prompt path keeps on the card (`mix_attn_card`): the indexer scores every key, picks the top ones and the
//! attention runs over them, all queued. Over few keys that costs little, and its kernels spread one token over the whole card. Where that is not possible (`NemoModel::forward_at`) it reads its input back and runs from the host's caches
//! (`mixer_in`, `mixer_out`); the recurrent layers stay on the device.
use crate::backend::{Buf, GpuTensor, HostSignal, LOGITS_NEAR, SignalWaiter};
use crate::deepseek::mat::{Mat, dev::{Beside, Dev, KvSrc, NemoGdp, STAGED}};
use std::sync::atomic::Ordering::Relaxed;

/// Rows of the device K/V and indexer caches of an attention layer.
pub(super) const CTX: usize = 2048;

/// Tokens one device forward takes with an MTP head: the token and its drafts.
pub(super) const ROWS: usize = 4;

/// The normed trunk rows the card keeps for an MTP head (`NemoDev::rows`), those of the last steps.
pub(super) const KEPT: usize = 256;

/// The tokens an MTP head guesses among on the card, the first ones of the vocabulary (262144): of 2920 of its guesses that held, on German chat and prose,
/// code and JSON, 97 % were below this, and the output projection is most of the head's time.
pub(super) const GUESSED: usize = 131072;

/// `GUESSED` on this card. HIP's head guesses among all tokens.
pub(super) fn guessed(d: &Dev) -> usize { if d.parts[0].be.name() == "hip" { usize::MAX } else { GUESSED } }

/// A trunk row an MTP head has not run yet: on the host, in place `0..KEPT` of `NemoDev::rows`, or for the second draft of a chain and those after it the
/// head's own output (`HeadDev::own`).
#[derive(Clone)]
pub(super) enum Row { Host(Vec<f32>), Card(usize), Own }

/// A stream block's weights: read (3), write (3), mix (3 x 3, row-major), as one buffer.
pub(super) struct DevHc(pub(super) Buf);

/// `nw`, `nb`: the indexer keys' norm; `qw`, `qb`: the indexer queries' norm (prompt chunks).
pub(super) struct DevKv { pub kc: Buf, pub vc: Buf, pub ic: Buf, pub nw: Buf, pub nb: Buf, pub qw: Buf, pub qb: Buf }

/// `route`: the router's stream read weights and norm; `rnorm`: the norm of the routed sums (MoE layers).
/// `bias`: the router's selection bias (MoE layers).
pub(super) struct DevFfn { pub norm: Buf, pub hc: DevHc, pub route: Option<(Buf, Buf)>, pub rnorm: Option<Buf>, pub bias: Option<Buf> }

pub(super) struct DevLayer { pub attn_norm: Buf, pub attn_hc: DevHc, pub ffn: Option<DevFfn>, pub kv: Option<DevKv> }

pub(super) struct NemoDev {
    pub n: usize,
    /// A write to the streams that goes out with the next read of them (`write`): the weights' mix and write, the update, rows added to it, and
    /// how many tokens'. Only while `joins` is up, which a step on the card without a readback does.
    pub unwritten: std::sync::Mutex<Option<([u64; 4], usize)>>,
    pub joins: std::sync::atomic::AtomicBool,
    /// The buffers below hold a row (or three streams, `xs`) for each of up to `ROWS` tokens.
    pub xs: Buf,
    pub cur: Buf,
    /// For each token the block input of the FFN and the router input, `n` floats each, read back together.
    pub fin: Buf,
    pub upd: Buf,
    /// Hidden row of a dense FFN or of the shared expert on the device (`ffn_dense`, `moe_shared`).
    pub hid: Buf,
    /// Of tokens whose experts are chosen on the card (`route.rs`): the normalized routed sums, the shared
    /// expert's rows.
    pub sums: Buf,
    pub shared: Buf,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub ik: Buf,
    /// The indexer's queries [ih][id] and raw weights [ih] (`mix_attn_card`).
    pub iq: Buf,
    pub iw: Buf,
    pub att: Buf,
    pub logits: Buf,
    /// The normed rows of the last steps' tokens, what `head_queue` projects: `KEPT` with an MTP head, which reads them here, else one. And where the
    /// next step's go.
    pub rows: Buf,
    pub next_row: std::sync::atomic::AtomicUsize,
    /// Host memory from which the card copies the rows a step begins with (`send`), its address there, and where the next go.
    pub sent: Option<(Buf, usize, std::sync::atomic::AtomicUsize)>,
    pub head_read: Buf,
    pub out_norm: Buf,
    pub ahead: Option<Ahead>,
    pub layers: Vec<DevLayer>,
}

/// What the MTP head needs on the device beside `NemoDev`'s buffers: its norm weights, the joined input rows (`2 n` floats
/// each) and its residual rows.
pub(super) struct HeadDev {
    pub enorm: Buf,
    pub hnorm: Buf,
    pub attn_norm: Buf,
    pub ffn_norm: Buf,
    pub pre_norm: Buf,
    pub routed_norm: Buf,
    pub shared_norm: Buf,
    pub bias: Buf,
    /// The indexer's key and query norms, weight and bias.
    pub k_norm: (Buf, Buf),
    pub q_norm: (Buf, Buf),
    pub joined: Buf,
    pub res: Buf,
    /// The head's own normed output of its last row.
    pub own: Buf,
}

/// Host memory the card copies a MoE layer's router logits, latent and shared expert row to, one after another, each
/// read once the signal queued behind its copy is up.
pub(super) struct Ahead { buf: Buf, ptr: usize, wait: SignalWaiter }

impl Ahead {
    /// Room for `floats`; None on a backend that cannot signal the host from within the queue.
    pub fn new(d: &Dev, floats: usize) -> Option<Ahead> {
        let wait = be(d).signal_waiter()?;
        let (buf, ptr) = if be(d).name() == "cuda" {
            let (buf, ptr) = be(d).host_mailbox(floats).ok()?;
            (buf, ptr.cast())
        } else { be(d).alloc_host_mapped(4 * floats).ok()?? };
        Some(Ahead { buf, ptr: ptr as usize, wait })
    }

    /// Queue the copy of `n` floats at `y` of the first GPU's output scratch to float `at`, and submit with a signal.
    fn send(&self, d: &Dev, y: usize, at: usize, n: usize) -> Option<HostSignal> {
        let p = &d.parts[0];
        p.be.dtod(&p.y, 4 * y, &self.buf, 4 * at, 4 * n).ok()?;
        p.be.kick_signal().ok()?
    }

    /// The `n` floats at `at` once `signal` is up. Needs no device lock.
    pub fn take(&self, signal: HostSignal, at: usize, n: usize) -> Option<Vec<f32>> {
        assert!(4 * (at + n) <= self.buf.len());
        (self.wait)(signal).ok()?;
        // SAFETY: in bounds of the mapping `buf` owns; the copy behind `signal` is done, and the next one to these floats is
        // queued only after this read (`forward_dev` takes a layer's rows before it queues the next layer).
        Some(unsafe { std::slice::from_raw_parts((self.ptr as *const f32).add(at), n) }.to_vec())
    }
}

/// Dimensions the attention ops need.
#[derive(Clone, Copy)]
pub(super) struct AttnDims { pub nh: usize, pub hd: usize, pub id: usize, pub ih: usize, pub top: usize }

fn be(d: &Dev) -> &dyn crate::backend::Backend { &*d.parts[0].be }

/// The ops of `f`, none of which reads what another writes, queued with no ordering among them (`Backend::batch`).
pub(super) fn together(d: &Dev, mut f: impl FnMut() -> Option<()>) -> Option<()> {
    let mut done = None;
    be(d).batch(&mut || { done = f(); Ok(()) }).ok()?;
    done
}

/// `together` for step `i` of a mixer, with the caller's ops for it queued first.
fn step_beside(d: &Dev, beside: Option<Beside>, i: usize, mut f: impl FnMut() -> Option<()>) -> Option<()> {
    together(d, || { if let Some(b) = beside { b(d, i)?; } f() })
}

/// The logits `Backend::logits_near` left as `words`, most likely first; empty when there were more than it returns.
pub(super) fn near(words: &[u32]) -> Vec<(u32, f32)> {
    let n = words[0] as usize;
    if n > LOGITS_NEAR { return vec![]; }
    let mut v: Vec<(u32, f32)> = words[1..1 + 2 * n].chunks_exact(2).map(|p| (p[1], f32::from_bits(p[0]))).collect();
    v.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v
}

pub(super) fn upload(d: &Dev, v: &[f32]) -> Option<Buf> {
    d.small_f32(v)
}

pub(super) fn zeros(d: &Dev, n: usize) -> Option<Buf> {
    if 4 * n > 1 << 20 { crate::deepseek::mat::dev::big_alloc(be(d), 4 * n).ok() } else { d.small_f32(&vec![0f32; n]) }
}

pub(super) fn hc_buf(d: &Dev, read: &[f32], write: &[f32], mix: &[f32]) -> Option<DevHc> {
    let all: Vec<f32> = read.iter().chain(write).chain(mix).copied().collect();
    upload(d, &all).map(DevHc)
}

impl DevHc {
    fn read(&self) -> u64 { self.0.addr() }
    fn write(&self) -> u64 { self.0.addr() + 12 }
    fn mix(&self) -> u64 { self.0.addr() + 24 }
}

/// Matrices of one op, all in VRAM on the first GPU.
fn resident(d: &Dev, ms: &[&Mat]) -> bool { ms.iter().all(|m| d.part_of(m) == Some(0) && m.gpu != Some(STAGED)) }

impl NemoDev {
    fn a(b: &Buf) -> u64 { b.addr() }

    /// Row `t` of a buffer of `n`-float rows.
    fn row(b: &Buf, t: usize, n: usize) -> u64 { b.addr() + 4 * (t * n) as u64 }

    /// Queue the write of `nt` tokens' updates in `upd`, plus the rows at `add` (0: none), to their streams with `hc`'s weights. Where
    /// the backend has both in one kernel, it only goes out with the next `read` of the streams, or with `settle`.
    fn write(&self, d: &Dev, hc: &DevHc, nt: usize, add: u64) -> Option<()> {
        self.settle(d)?;
        let upd = Self::a(&self.upd);
        if self.joins.load(Relaxed) && be(d).nemo_streams_ok() {
            *self.unwritten.lock().unwrap_or_else(|e| e.into_inner()) = Some(([hc.mix(), hc.write(), upd, add], nt));
            return Some(());
        }
        self.write_now(d, [hc.mix(), hc.write(), upd, add], nt)
    }

    fn write_now(&self, d: &Dev, [mix, wr, upd, add]: [u64; 4], nt: usize) -> Option<()> {
        if add != 0 { be(d).add(upd, add, nt * self.n).ok()?; }
        together(d, || { for t in 0..nt { be(d).nemo_write(Self::row(&self.xs, t, 3 * self.n), mix, wr, upd + 4 * (t * self.n) as u64, self.n).ok()?; } Some(()) })
    }

    /// Queue the write that waits for a read, if there is one: before what else needs the streams, and where what is queued after it may
    /// run without what is queued before (a combine that gives up, the end of a step begun ahead of its token).
    pub fn settle(&self, d: &Dev) -> Option<()> {
        let Some((w, nt)) = self.unwritten.lock().unwrap_or_else(|e| e.into_inner()).take() else { return Some(()) };
        self.write_now(d, w, nt)
    }

    /// Queue block inputs of `nt` tokens from their streams, none waiting for another, with the write before them: per input the weights, the
    /// norm, where the first token's goes and the floats from one token's to the next.
    fn read(&self, d: &Dev, reads: &[(u64, u64, u64, usize)], nt: usize, eps: f32) -> Option<()> {
        let kept = self.unwritten.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(([mix, wr, upd, add], of)) = kept {
            assert!(nt == of, "nemochonk: a stream write kept for {of} tokens, read for {nt}");
            return be(d).nemo_streams(Self::a(&self.xs), mix, wr, upd, add, reads, self.n, eps, nt).ok();
        }
        together(d, || {
            for t in 0..nt { for &(w, norm, to, step) in reads { be(d).nemo_read(Self::row(&self.xs, t, 3 * self.n), w, norm, to + 4 * (t * step) as u64, self.n, eps).ok()?; } }
            Some(())
        })
    }

    /// `rows` from the host to float `at` of `to`, for each of `ats`, queued. For a step whose end the caller waits for: the room for them is used again
    /// a few steps later. Through the command buffer, `put`'s way, the host takes four times as long, and the card waits for it.
    fn send(&self, d: &Dev, rows: &[f32], to: &Buf, ats: &[usize]) -> Option<()> {
        let room = self.sent.as_ref().map_or(0, |s| s.0.len() / 4);
        let Some((buf, host, next)) = self.sent.as_ref().filter(|_| rows.len() <= room / 4) else {
            for &at in ats { be(d).put(rows, to, at).ok()?; }
            return Some(());
        };
        let (mut at, len) = (next.load(Relaxed), rows.len());
        if at + len > room { at = 0; }
        next.store(at + len, Relaxed);
        // SAFETY: inside `sent`, whose rows of that long ago the card has read.
        unsafe { std::ptr::copy_nonoverlapping(rows.as_ptr(), (*host as *mut f32).add(at), len) };
        together(d, || { for &a in ats { be(d).dtod(buf, 4 * at, to, 4 * a, 4 * len).ok()?; } Some(()) })
    }

    /// The embedding of token `t` into all three of its streams.
    pub fn embed(&self, d: &Dev, t: usize, emb: &[f32]) -> Option<()> {
        self.settle(d)?;
        self.send(d, emb, &self.xs, &[0, 1, 2].map(|i| (3 * t + i) * self.n))
    }

    /// The router inputs of layer `il` (the streams before its mixer) into the second half of the rows of `fin`.
    pub fn route_read(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        together(d, || { for t in 0..nt { be(d).nemo_read(Self::row(&self.xs, t, 3 * self.n), Self::a(w), Self::a(norm), Self::row(&self.fin, 2 * t + 1, self.n), self.n, eps).ok()?; } Some(()) })?;
        Some(())
    }

    /// `m` on `nt` rows of the first GPU, inputs `xs` floats apart and outputs one after another.
    fn mv(d: &Dev, m: &GpuTensor, x: u64, xs: usize, y: u64, nt: usize) -> Option<()> {
        if nt == 1 { be(d).gemv(m, x, y).ok() } else { be(d).gemvn(m, x, xs, y, m.rows, nt).ok() }
    }

    /// The router logits and the latent of the router inputs in `fin`, queued and submitted ahead of the mixer: the
    /// projections of `Dev::nemo_moe_in` and `nemo_moe_chunk_in`. None, with nothing queued, unless `ahead` is there and
    /// the layer's four input matrices are in VRAM on the first GPU.
    pub fn moe_route_ahead(&self, d: &Dev, ms: [&Mat; 4], nt: usize) -> Option<HostSignal> {
        let (ahead, p, [gate, lat, up_sh, down_sh]) = (self.ahead.as_ref()?, &d.parts[0], ms);
        let (ng, nl) = (gate.rows, lat.rows);
        if !resident(d, &ms) || 4 * nt * (ng + nl + self.n) > ahead.buf.len() || down_sh.rows != self.n || 4 * nt * (ng + nl).max(up_sh.rows + self.n) > p.y.len() { return None; }
        let (owned, ts) = d.tensors(p, &[&[*gate, *lat][..]])?;
        let (xr, y) = (Self::row(&self.fin, 1, self.n), p.y.addr());
        Self::mv(d, &ts[0], xr, 2 * self.n, y, nt)?;
        Self::mv(d, &ts[1], xr, 2 * self.n, y + 4 * (nt * ng) as u64, nt)?;
        let s = ahead.send(d, 0, 0, nt * (ng + nl));
        drop(owned);
        s
    }

    /// The shared expert on the FFN's block inputs of layer `il`, queued behind the mixer and submitted; its rows go to
    /// float `at` of `ahead`.
    pub fn moe_shared_ahead(&self, d: &Dev, il: usize, up_sh: &Mat, down_sh: &Mat, nt: usize, at: usize, lim: f32, eps: f32) -> Option<HostSignal> {
        let (ahead, p) = (self.ahead.as_ref()?, &d.parts[0]);
        self.ffn_read(d, il, nt, eps)?;
        let (owned, ts) = d.tensors(p, &[&[*up_sh, *down_sh][..]])?;
        let y = p.y.addr();
        Self::mv(d, &ts[0], Self::a(&self.fin), 2 * self.n, y, nt)?;
        p.be.relu_sqr(y, nt * up_sh.rows, lim).ok()?;
        Self::mv(d, &ts[1], y, up_sh.rows, y + 4 * (nt * up_sh.rows) as u64, nt)?;
        let s = ahead.send(d, nt * up_sh.rows, at, nt * self.n);
        drop(owned);
        s
    }

    /// The device address of the tokens' router inputs (`route_read`) and the floats from one to the next.
    pub fn router_input(&self) -> (u64, usize) { (Self::row(&self.fin, 1, self.n), 2 * self.n) }

    /// The weights of the norm of layer `il`'s routed sum.
    pub fn routed_norm(&self, il: usize) -> Option<u64> { self.layers[il].ffn.as_ref()?.rnorm.as_ref().map(Self::a) }

    /// The router's bias of layer `il`.
    pub fn router_bias(&self, il: usize) -> Option<u64> { self.layers[il].ffn.as_ref()?.bias.as_ref().map(Self::a) }

    /// Step `step` of the shared expert of `nt` tokens on their block inputs in `fin`, into `shared`; each reads what the one before
    /// wrote. With `il` step 0 reads those inputs from the streams behind the mixer. None, with nothing queued,
    /// unless both matrices are in VRAM on the first GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_shared(&self, d: &Dev, il: Option<usize>, up_sh: &Mat, down_sh: &Mat, nt: usize, step: usize, lim: f32, eps: f32) -> Option<()> {
        if !resident(d, &[up_sh, down_sh]) || 4 * nt * up_sh.rows > self.hid.len() || 4 * nt * down_sh.rows > self.shared.len() { return None; }
        let (p, h) = (&d.parts[0], Self::a(&self.hid));
        let (owned, ts) = d.tensors(p, &[&[*up_sh, *down_sh][..]])?;
        match step {
            0 => if let Some(il) = il { self.ffn_read(d, il, nt, eps)?; },
            1 => Self::mv(d, &ts[0], Self::a(&self.fin), 2 * self.n, h, nt)?,
            2 => p.be.relu_sqr(h, nt * up_sh.rows, lim).ok()?,
            _ => Self::mv(d, &ts[1], h, up_sh.rows, Self::a(&self.shared), nt)?,
        }
        drop(owned);
        Some(())
    }

    /// The MTP head's input for `embs.len() / n` rows, queued: the normed embeddings and trunk rows `hs` joined, `eh_proj`, the
    /// attention's projections of the normed result (`q` too, and the indexer's, when `query`). `router`: the choice of the last row's
    /// experts, which reads the row before the attention, in two steps beside the projections, so that the CPU has its request early.
    /// Returns where its K/V rows come from.
    #[allow(clippy::too_many_arguments)]
    pub fn head_in<'k>(&self, d: &Dev, h: &HeadDev, eh: &Mat, ms: [&Mat; 6], embs: &[f32], hs: &[Row], router: Option<&dyn Fn(usize) -> Option<()>>, dims: AttnDims, eps: f32, norm_eps: f32, kv: (&'k [f32], &'k [f32], &'k [f32])) -> Option<KvSrc<'k>> {
        let (n, nt, p) = (self.n, embs.len() / self.n, &d.parts[0]);
        let AttnDims { id, ih, .. } = dims;
        let all = [&[*eh][..], &ms.map(|m| *m)[..]].concat();
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let b = &*p.be;
        let (cur, upd, res, joined) = (Self::a(&self.cur), Self::a(&self.upd), Self::a(&h.res), Self::a(&h.joined));
        // Without a router nothing waits for these rows.
        if router.is_some() { self.send(d, embs, &self.cur, &[0])?; } else { b.put(embs, &self.cur, 0).ok()?; }
        // The rows where they are when the card has them one after another.
        let place = |i: usize| match &hs[i] { Row::Card(s) => Some(Self::row(&self.rows, *s, n)), Row::Own => Some(Self::a(&h.own)), Row::Host(_) => None };
        let hs_at = match place(0) { Some(a) if (1..nt).all(|i| place(i) == Some(a + 4 * (i * n) as u64)) => a, _ => upd };
        if hs_at == upd {
            for (i, r) in hs.iter().enumerate() {
                match r {
                    Row::Host(v) => b.put(v, &self.upd, i * n),
                    Row::Card(s) => b.dtod(&self.rows, 4 * s * n, &self.upd, 4 * i * n, 4 * n),
                    Row::Own => b.dtod(&h.own, 0, &self.upd, 4 * i * n, 4 * n),
                }.ok()?;
            }
        }
        together(d, || {
            b.rms_norm(cur, n, Self::a(&h.enorm), joined, 2 * n, n, nt, eps).ok()?;
            b.rms_norm(hs_at, n, Self::a(&h.hnorm), joined + 4 * n as u64, 2 * n, n, nt, eps).ok()
        })?;
        Self::mv(d, &ts[0], joined, 2 * n, res, nt)?;
        together(d, || {
            b.rms_norm(res, n, Self::a(&h.attn_norm), cur, n, n, nt, eps).ok()?;
            if router.is_some() { b.rms_norm(Self::row(&h.res, nt - 1, n), n, Self::a(&h.pre_norm), Self::row(&self.fin, 1, n), n, n, 1, eps).ok()?; }
            Some(())
        })?;
        together(d, || {
            if let Some(f) = router { f(0)?; }
            for (t, out) in ts[1..4].iter().zip([&self.k, &self.v, &self.ik]) { Self::mv(d, t, cur, n, Self::a(out), nt)?; }
            Some(())
        })?;
        if let Some(f) = router {
            together(d, || {
                f(1)?;
                Self::mv(d, &ts[4], cur, n, Self::a(&self.q), nt)?;
                Self::mv(d, &ts[6], cur, n, Self::a(&self.iw), nt)?;
                b.vit_norm(cur, upd, Self::a(&h.q_norm.0), Self::a(&h.q_norm.1), nt, n, norm_eps).ok()
            })?;
            // The card starts on these while the rest is recorded. No earlier: it would be done before the next submission comes, and stand still.
            b.kick().ok()?;
            Self::mv(d, &ts[5], upd, n, Self::a(&self.iq), nt)?;
        }
        drop(owned);
        Some(KvSrc { k_at: Self::a(&self.k), v_at: Self::a(&self.v), ik_at: Self::a(&self.ik), iq_at: Self::a(&self.iq), w_at: Self::a(&self.iw),
            nw: Self::a(&h.k_norm.0), nb: Self::a(&h.k_norm.1), eps: norm_eps, wscale: 1.0 / ((id * ih) as f32).sqrt(), k: kv.0, v: kv.1, ik: kv.2,
            host: None })
    }

    /// The MTP head's last row of `nt` behind its attention (in `att`), up to the shared expert's input in `fin`, queued: the normed sum of the two.
    pub fn head_mid(&self, d: &Dev, h: &HeadDev, o: &Mat, nt: usize, eps: f32) -> Option<()> {
        let (n, p) = (self.n, &d.parts[0]);
        let (owned, ts) = d.tensors(p, &[&[*o][..]])?;
        let (b, last) = (&*p.be, Self::row(&h.res, nt - 1, n));
        b.gemv(&ts[0], Self::row(&self.att, nt - 1, o.cols), Self::a(&self.upd)).ok()?;
        b.add(last, Self::a(&self.upd), n).ok()?;
        b.rms_norm(last, n, Self::a(&h.ffn_norm), Self::a(&self.fin), n, n, 1, eps).ok()?;
        drop(owned);
        Some(())
    }

    /// The MTP head's logits of that row, whose routed sum is in `sums`, queued: those of the first `GUESSED` tokens.
    #[allow(clippy::too_many_arguments)]
    pub fn head_out(&self, d: &Dev, h: &HeadDev, lat_up: &Mat, out_w: &Mat, nt: usize, eps: f32) -> Option<()> {
        let (n, p) = (self.n, &d.parts[0]);
        let (owned, ts) = d.tensors(p, &[&[*lat_up, *out_w][..]])?;
        let (b, last) = (&*p.be, Self::row(&h.res, nt - 1, n));
        b.gemv(&ts[0], Self::a(&self.sums), Self::a(&self.upd)).ok()?;
        b.add(last, Self::a(&self.upd), n).ok()?;
        b.add(last, Self::a(&self.shared), n).ok()?;
        b.rms_norm(last, n, Self::a(&h.shared_norm), Self::a(&h.own), n, n, 1, eps).ok()?;
        let w = &ts[1];
        let rows = w.rows.min(guessed(d));
        let some = GpuTensor::new(w.ty, rows, w.cols, Buf::new(w.ptr, w.bytes() / w.rows * rows, ())).with_scale(w.scale);
        // A matrix with a LoRA adapter goes whole: the view has no part of its factors, and the product would leave the step out.
        b.gemv(if w.adapter.is_some() { w } else { &some }, Self::a(&h.own), Self::a(&self.logits)).ok()?;
        drop(owned);
        Some(())
    }

    /// The rest of a MoE layer for `nt` tokens whose routed sums are in `sums`: normalized, projected up, the shared expert's
    /// rows added, and into the streams.
    pub fn moe_tail(&self, d: &Dev, il: usize, lat_up: &Mat, nt: usize) -> Option<()> {
        let (f, nl) = (self.layers[il].ffn.as_ref()?, lat_up.cols);
        if !resident(d, &[lat_up]) || self.sums.len() < 4 * nt * nl { return None; }
        let (owned, ts) = d.tensors(&d.parts[0], &[&[*lat_up][..]])?;
        Self::mv(d, &ts[0], Self::a(&self.sums), nl, Self::a(&self.upd), nt)?;
        drop(owned);
        self.write(d, &f.hc, nt, Self::a(&self.shared))
    }

    /// The router inputs (`route_read`) and the mixer's block inputs of layer `il`, which read the same streams, side by side: the
    /// mixer runs with `read` false.
    pub fn block_in(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let (l, n) = (&self.layers[il], self.n);
        let (w, norm) = l.ffn.as_ref()?.route.as_ref()?;
        self.read(d, &[(Self::a(w), Self::a(norm), Self::row(&self.fin, 1, n), 2 * n), (l.attn_hc.read(), Self::a(&l.attn_norm), Self::a(&self.cur), n)], nt, eps)
    }

    /// The mixer's block inputs (`read`: not there yet), then the mixer into `upd`, then the stream writes.
    fn mixer_io(&self, d: &Dev, il: usize, nt: usize, read: bool, eps: f32, run: &dyn Fn() -> Option<()>) -> Option<()> {
        let (l, n) = (&self.layers[il], self.n);
        if read { self.read(d, &[(l.attn_hc.read(), Self::a(&l.attn_norm), Self::a(&self.cur), n)], nt, eps)?; }
        run()?;
        self.write(d, &l.attn_hc, nt, 0)
    }

    /// The mixer's block inputs of layer `il`, read back: for an attention layer that runs from the host's caches.
    pub fn mixer_in(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<Vec<Vec<f32>>> {
        let (l, n) = (&self.layers[il], self.n);
        for t in 0..nt { be(d).nemo_read(Self::row(&self.xs, t, 3 * n), l.attn_hc.read(), Self::a(&l.attn_norm), Self::row(&self.cur, t, n), n, eps).ok()?; }
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        Some(be(d).get::<f32>(&self.cur, 0, nt * n).ok()?.chunks_exact(n).map(|c| c.to_vec()).collect())
    }

    /// The mixer outputs of layer `il` go up and into the streams (queued): the other half of `mixer_in`.
    pub fn mixer_out(&self, d: &Dev, il: usize, upd: &[Vec<f32>]) -> Option<()> {
        let (l, n) = (&self.layers[il], self.n);
        be(d).put(&upd.concat(), &self.upd, 0).ok()?;
        for t in 0..upd.len() { be(d).nemo_write(Self::row(&self.xs, t, 3 * n), l.attn_hc.mix(), l.attn_hc.write(), Self::row(&self.upd, t, n), n).ok()?; }
        Some(())
    }

    /// Recurrent layer `il`, queued. `snap`: keep the state after the first token (`Dev::nemo_gdp_restore`); `scan`: with the prompt chunk's
    /// kernels; `beside` as there (`Dev::nemo_gdp_dev`).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gdp(&self, d: &Dev, il: usize, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, nt: usize, snap: bool, scan: bool, read: bool, dims: (usize, usize, usize, usize), eps: f32, dmin: Option<f32>, beside: Option<Beside>) -> Option<()> {
        let (h, dk, dv, r) = dims;
        self.mixer_io(d, il, nt, read, eps, &|| d.nemo_gdp_dev(g, ms, o, Self::a(&self.cur), Self::a(&self.upd), self.n, nt, snap, scan, h, dk, dv, r, eps, 1e-6, dmin, beside))
    }

    /// Attention layer `il` on the tokens at `pos..pos + nt`, queued: q, k, v and the indexer key from the block inputs, then
    /// token by token the cache row and the attention over the keys up to its own, then the output projection. `beside`: step 0 is
    /// the indexer's part of the projections, step 1 q, k and v.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn(&self, d: &Dev, il: usize, ms: [&Mat; 5], norm_eps: f32, dims: AttnDims, pos: usize, nt: usize, read: bool, eps: f32, beside: Option<Beside>) -> Option<()> {
        let [q, k, v, o, idx_k] = ms;
        if !resident(d, &ms) || pos + nt > CTX { return None; }
        let p = &d.parts[0];
        let all = [*q, *k, *v, *idx_k, *o];
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let kv = self.layers[il].kv.as_ref()?;
        let AttnDims { nh, hd, id, .. } = dims;
        self.mixer_io(d, il, nt, read, eps, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            let mv = |i: usize, x: u64, xs: usize, y: &Buf, ys: usize| if nt == 1 { b.gemv(&ts[i], x, Self::a(y)) } else { b.gemvn(&ts[i], x, xs, Self::a(y), ys, nt) };
            step_beside(d, beside, 0, || mv(3, cur, self.n, &self.ik, id).ok())?;
            step_beside(d, beside, 1, || b.adapters_after(&mut || {
                mv(0, cur, self.n, &self.q, nh * hd)?;
                mv(1, cur, self.n, &self.k, hd)?;
                mv(2, cur, self.n, &self.v, hd)
            }).ok())?;
            for t in 0..nt {
                b.nemo_kv(Self::row(&self.k, t, hd), Self::row(&self.v, t, hd), Self::row(&self.ik, t, id), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos + t, hd, id, norm_eps).ok()?;
                b.nemo_attn(Self::row(&self.q, t, nh * hd), Self::a(&kv.kc), Self::a(&kv.vc), Self::row(&self.att, t, nh * hd), pos + t + 1, hd, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            }
            mv(4, Self::a(&self.att), nh * hd, &self.upd, self.n).ok()
        })?;
        drop(owned);
        Some(())
    }

    /// Attention layer `il` on the tokens at `pos..pos + nt` past the indexer's `top_k` keys, queued, over the caches the prompt path keeps on the card
    /// under `keys` (indexer keys, K/V; `Dev::idx_attn_card`): q, k, v, the indexer key, query and weights from the block
    /// input, the token's cache rows into the caches there, the indexer's scores over all `pos + 1` keys, the pick of
    /// the top `dims.top` and the attention over them, the output projection. `host`: the host's cache rows (K, V,
    /// indexer keys), read only for rows the card lacks. None when a matrix is not in VRAM or a kernel refuses before
    /// anything is queued. `beside` as in `mix_attn`.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn_card(&self, d: &mut Dev, il: usize, ms: [&Mat; 7], keys: (usize, usize), host: (&[f32], &[f32], &[f32]), norm_eps: f32, dims: AttnDims, pos: usize, nt: usize, read: bool, eps: f32, beside: Option<Beside>) -> Option<()> {
        let [q, k, v, o, idx_k, idx_q, idx_w] = ms;
        if !resident(d, &ms) { return None; }
        let (l, kv) = (&self.layers[il], self.layers[il].kv.as_ref()?);
        let AttnDims { nh, hd, id, ih, top } = dims;
        let (cur, upd, n) = (Self::a(&self.cur), Self::a(&self.upd), self.n);
        {
            let p = &d.parts[0];
            let all = [*q, *k, *v, *idx_k, *idx_q, *idx_w];
            let (owned, ts) = d.tensors(p, &[&all[..]])?;
            let b = &*p.be;
            if read { self.read(d, &[(l.attn_hc.read(), Self::a(&l.attn_norm), Self::a(&self.cur), n)], nt, eps)?; }
            // The indexer query reads the layer-normed block input (in `upd` until the output lands there).
            step_beside(d, beside, 0, || {
                b.vit_norm(cur, upd, Self::a(&kv.qw), Self::a(&kv.qb), nt, n, norm_eps).ok()?;
                for (t, out) in [(&ts[3], &self.ik), (&ts[5], &self.iw)] { Self::mv(d, t, cur, n, Self::a(out), nt)?; }
                Some(())
            })?;
            step_beside(d, beside, 1, || {
                for (t, out) in ts[..3].iter().zip([&self.q, &self.k, &self.v]) { Self::mv(d, t, cur, n, Self::a(out), nt)?; }
                Self::mv(d, &ts[4], upd, n, Self::a(&self.iq), nt)
            })?;
            drop(owned);
        }
        let src = KvSrc { k_at: Self::a(&self.k), v_at: Self::a(&self.v), ik_at: Self::a(&self.ik), iq_at: Self::a(&self.iq), w_at: Self::a(&self.iw),
            nw: Self::a(&kv.nw), nb: Self::a(&kv.nb), eps: norm_eps, wscale: 1.0 / ((id * ih) as f32).sqrt(), k: host.0, v: host.1, ik: host.2, host: None };
        d.idx_attn_card(keys.0, keys.1, pos, nt, &src, Self::a(&self.q), Self::a(&self.att), nh, hd, ih, id, top)?;
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*o][..]])?;
        Self::mv(d, &ts[0], Self::a(&self.att), nh * hd, upd, nt)?;
        drop(owned);
        self.write(d, &l.attn_hc, nt, 0)
    }

    /// The FFN's block inputs of layer `il` into their rows of `fin`, queued.
    fn ffn_read(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        self.read(d, &[(f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), 2 * self.n)], nt, eps)
    }

    /// The FFN's block inputs and router inputs of layer `il`, read back in one trip.
    #[allow(clippy::type_complexity)]
    pub fn ffn_in(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let (f, n) = (self.layers[il].ffn.as_ref()?, self.n);
        self.ffn_read(d, il, nt, eps)?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let v = be(d).get::<f32>(&self.fin, 0, if f.route.is_some() { 2 * nt * n } else { (2 * nt - 1) * n }).ok()?;
        let rows: Vec<Vec<f32>> = v.chunks_exact(n).map(|c| c.to_vec()).collect();
        let (mut curs, mut routed) = (vec![], vec![]);
        for (i, r) in rows.into_iter().enumerate() { if i % 2 == 0 { curs.push(r) } else { routed.push(r) } }
        Some((curs, routed))
    }

    /// Dense FFN of layer `il` wholly on the device, queued: the block input, up, the clamped squared ReLU,
    /// down, the stream write. None (nothing queued) unless both matrices are in VRAM on the first GPU.
    pub fn ffn_dense(&self, d: &Dev, il: usize, up: &Mat, down: &Mat, nt: usize, eps: f32) -> Option<()> {
        if !resident(d, &[up, down]) || 4 * nt * up.rows > self.hid.len() { return None; }
        let f = self.layers[il].ffn.as_ref()?;
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*up, *down][..]])?;
        let b = &*p.be;
        self.ffn_read(d, il, nt, eps)?;
        Self::mv(d, &ts[0], Self::a(&self.fin), 2 * self.n, Self::a(&self.hid), nt)?;
        b.relu_sqr(Self::a(&self.hid), nt * up.rows, super::RELU_CLAMP).ok()?;
        Self::mv(d, &ts[1], Self::a(&self.hid), up.rows, Self::a(&self.upd), nt)?;
        drop(owned);
        self.write(d, &f.hc, nt, 0)
    }

    /// The FFN's outputs of layer `il` go up and into the streams (queued).
    pub fn ffn_out(&self, d: &Dev, il: usize, upd: &[Vec<f32>]) -> Option<()> {
        let (f, n) = (self.layers[il].ffn.as_ref()?, self.n);
        be(d).put(&upd.concat(), &self.upd, 0).ok()?;
        for t in 0..upd.len() { be(d).nemo_write(Self::row(&self.xs, t, 3 * n), f.hc.mix(), f.hc.write(), Self::row(&self.upd, t, n), n).ok()?; }
        Some(())
    }

    /// The three streams of the first token (check runs).
    pub fn streams(&self, d: &Dev) -> Option<Vec<f32>> { self.settle(d)?; be(d).get::<f32>(&self.xs, 0, 3 * self.n).ok() }

    /// The head on the streams of one token at device address `xs`.
    pub fn head_at(&self, d: &Dev, out_w: &Mat, xs: u64, half: bool, eps: f32) -> Option<Vec<f32>> {
        if !resident(d, &[out_w]) { return None; }
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        if half { p.be.nemo_read_f16(xs, Self::a(&self.head_read), Self::a(&self.out_norm), Self::a(&self.cur), self.n, eps, true, 1).ok()?; }
        else { p.be.nemo_read(xs, Self::a(&self.head_read), Self::a(&self.out_norm), Self::a(&self.cur), self.n, eps).ok()?; }
        p.be.gemv(&ts[0], Self::a(&self.cur), Self::a(&self.logits)).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let y = p.be.get::<f32>(&self.logits, 0, out_w.rows).ok()?;
        drop(owned);
        Some(y)
    }

    /// The head, queued: the streams weighted and normed, then the output projection of tokens `from..nt` (none when `from == nt`),
    /// with `beside` beside it. `head_read` brings the logits. Returns the place of the first token's normed row in `rows`, the others' follow.
    pub fn head_queue(&self, d: &Dev, out_w: &Mat, nt: usize, from: usize, eps: f32, beside: impl Fn() -> Option<()>) -> Option<usize> {
        if !resident(d, &[out_w]) { return None; }
        let (p, n) = (&d.parts[0], self.n);
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        let kept = self.rows.len() / 4 / n;
        let at = self.next_row.load(Relaxed);
        let at = if at + nt > kept { 0 } else { at };
        self.next_row.store(at + nt, Relaxed);
        self.read(d, &[(Self::a(&self.head_read), Self::a(&self.out_norm), Self::row(&self.rows, at, n), n)], nt, eps)?;
        let x = Self::row(&self.rows, at + from, n);
        together(d, || {
            beside()?;
            match nt - from {
                0 => Some(()),
                1 => p.be.gemv(&ts[0], x, Self::a(&self.logits)).ok(),
                want => p.be.gemvn(&ts[0], x, n, Self::a(&self.logits), out_w.rows, want).ok(),
            }
        })?;
        drop(owned);
        Some(at)
    }

    /// Rows `from..from + rows` of the logits of that `head_queue`.
    pub fn head_read(&self, d: &Dev, out_w: &Mat, from: usize, rows: usize) -> Option<Vec<f32>> {
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        be(d).get::<f32>(&self.logits, from * out_w.rows, rows * out_w.rows).ok()
    }

    /// The normed row at place `s` of `rows`, read back.
    pub fn row_down(&self, d: &Dev, s: usize) -> Option<Vec<f32>> {
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        be(d).get::<f32>(&self.rows, s * self.n, self.n).ok()
    }

    /// The logits of the last `head_queue` of one token within `range` of the best (`near`), read back in place of all of them, which
    /// stay on the card (`head_read`). None where the backend cannot pick them.
    pub fn head_near(&self, d: &Dev, out_w: &Mat, range: f32) -> Option<Vec<(u32, f32)>> {
        let at = be(d).logits_near(Self::a(&self.logits), out_w.rows, range).ok()??;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let n = 1 + 2 * LOGITS_NEAR;
        Some(near(&be(d).get::<u32>(&Buf::new(at, 4 * n, ()), 0, n).ok()?))
    }

    /// Rows `0..rows` of layer `il`'s caches: K, V, indexer keys.
    pub fn kv_down(&self, d: &Dev, il: usize, rows: usize, dims: AttnDims) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let kv = self.layers[il].kv.as_ref()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let b = be(d);
        Some((b.get(&kv.kc, 0, rows * dims.hd).ok()?, b.get(&kv.vc, 0, rows * dims.hd).ok()?, b.get(&kv.ic, 0, rows * dims.id).ok()?))
    }

    /// Replace layer `il`'s caches with the host's rows.
    pub fn kv_up(&self, d: &Dev, il: usize, k: &[f32], v: &[f32], idx: &[f32]) -> Option<()> {
        let kv = self.layers[il].kv.as_ref()?;
        let b = be(d);
        if !k.is_empty() { b.put(k, &kv.kc, 0).ok()?; b.put(v, &kv.vc, 0).ok()?; b.put(idx, &kv.ic, 0).ok()?; }
        Some(())
    }
}

/// The rows of a prompt chunk on the card (`forward_chunk_dev`), for up to `cap` tokens: the streams [token][3][n], the
/// block input `cur`, the router input `routed`, the block output `upd` and the shared expert's rows `shared`
/// ([token][n] each); the router logits [token][ne]; the latent `lat` and the routed sums `sums` ([token][nl]);
/// the attention's rows `att` (q, k, v, indexer key, query and weights, then its output), a view of the recurrent
/// layers' scratch (`Dev::prepare_nemo_chunk`).
/// `ids`: the router's choice, `k` expert ids then `k` weights a token (`cap * k` words each); `host`: the same in
/// host-mapped memory (buffer, pointer), where the host reads the choice without waiting for later work. None where
/// the backend has no such memory.
pub(super) struct ChunkDev { /// The chunk's streams, block outputs and the shared expert's rows are halves.
                             pub half: std::sync::atomic::AtomicBool,
                             /// They can be (`Dev::nemo_halves_ok`).
                             halves: bool,
                             /// The shared expert's rows are still to be added to the block output: the streams' kernel does it.
                             pub split: std::sync::atomic::AtomicBool,
                             /// The last block input `chunk_out_next` made is int8 rows only, its floats nowhere.
                             pub rounded: std::sync::atomic::AtomicBool,
                             pub cap: usize, pub xs: Buf, pub cur: Buf, pub routed: Buf, pub upd: Buf, pub shared: Buf, pub logits: Buf, pub lat: Buf, pub sums: Buf, pub att: Buf,
                             pub ids: Buf, pub host: Option<(Buf, usize)>,
                             /// What `start` writes the embedding into each stream with: three ones, then a mix of nine zeros.
                             first: Buf }

impl ChunkDev {
    /// The VRAM `new` takes for `cap` tokens.
    pub fn bytes(halves: bool, n: usize, ne: usize, nl: usize, k: usize, cap: usize) -> usize { 4 * (Self::streams(halves, n, cap) + cap * (4 * n + ne + 2 * nl + 2 * k)) }

    /// The floats the streams of `cap` tokens take: half as many where they are halves, which those of a chunk under `HALF_FROM` are not.
    fn streams(halves: bool, n: usize, cap: usize) -> usize { 3 * n * if halves { cap.div_ceil(2).max(cap.min(Self::HALF_FROM)) } else { cap } }
    const HALF_FROM: usize = 512;

    #[allow(clippy::too_many_arguments)]
    pub fn new(d: &Dev, halves: bool, n: usize, ne: usize, nl: usize, k: usize, cap: usize, att: Buf) -> Option<Self> {
        let host = be(d).alloc_host_mapped(8 * k * cap).ok().flatten().map(|(b, p)| (b, p as usize));
        let first = zeros(d, 12)?;
        be(d).put(&[1f32; 3], &first, 0).ok()?;
        Some(ChunkDev { half: Default::default(), halves, split: Default::default(), rounded: Default::default(), first, cap, xs: zeros(d, Self::streams(halves, n, cap))?, cur: zeros(d, n * cap)?, routed: zeros(d, n * cap)?, upd: zeros(d, n * cap)?,
                        shared: zeros(d, n * cap)?, logits: zeros(d, ne * cap)?, lat: zeros(d, nl * cap)?, sums: zeros(d, nl * cap)?,
                        att, ids: zeros(d, 2 * k * cap)?, host })
    }

    /// The streams of token `t`.
    pub fn row(&self, n: usize, t: usize) -> u64 { self.xs.addr() + self.out_bytes() * (3 * n * t) as u64 }
    pub fn half(&self) -> bool { self.half.load(Relaxed) }
    /// Bytes of a value of the streams and of `upd`.
    pub fn out_bytes(&self) -> u64 { if self.half() { 2 } else { 4 } }
    /// Host rows as the block output.
    pub fn put_out(&self, d: &Dev, rows: &[Vec<f32>]) -> Option<()> {
        self.split.store(false, Relaxed);
        if !self.half() { return Self::up(d, &self.upd, rows); }
        let flat: Vec<u16> = rows.iter().flatten().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        be(d).put(&flat, &self.upd, 0).ok()
    }
    /// What the streams' kernel adds to `upd`: the shared expert's rows, once, or nothing (0).
    fn added(&self) -> u64 { if self.split.swap(false, Relaxed) { self.shared.addr() } else { 0 } }
    /// The shared expert's rows on the host.
    pub fn get_shared(&self, d: &Dev, len: usize) -> Option<Vec<f32>> {
        if !self.half() { return be(d).get::<f32>(&self.shared, 0, len).ok(); }
        Some(be(d).get::<u16>(&self.shared, 0, len).ok()?.into_iter().map(|v| half::f16::from_bits(v).to_f32()).collect())
    }

    /// `nt` rows of `buf` as host rows of `n`.
    pub fn down(d: &Dev, buf: &Buf, n: usize, nt: usize) -> Option<Vec<Vec<f32>>> {
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let v = be(d).get::<f32>(buf, 0, n * nt).ok()?;
        Some(v.chunks_exact(n).map(|c| c.to_vec()).collect())
    }

    /// The streams of a chunk's `nt` tokens, all three the token's embedding, which `row` writes: it goes up once, through `shared`, in
    /// pieces the host's threads fill: into `host`, memory the card copies from, while it takes the pieces before, or without that through the backend's staging.
    pub fn start(&self, d: &Dev, n: usize, nt: usize, host: Option<(&Buf, &mut [f32])>, row: impl Fn(usize, &mut [f32]) + Sync) -> Option<()> {
        use rayon::prelude::*;
        const ROWS: usize = 1024;
        // Cleared first: a mix of zeros would keep a NaN of the chunk before.
        be(d).memset(&self.xs).ok()?;
        be(d).kick().ok()?;
        let one = self.first.addr();
        self.split.store(false, Relaxed);
        self.half.store(nt >= Self::HALF_FROM && self.halves, Relaxed);
        let streams = |at: usize, rows: usize| {
            let (x, e) = (self.row(n, at), self.shared.addr() + 4 * (at * n) as u64);
            if self.half() { be(d).nemo_streams_f16(x, one + 12, one, e, true, 0, &[], n, 0.0, rows).ok() } else { be(d).nemo_write_rows(x, one + 12, one, e, n, rows).ok() }
        };
        if let Some((buf, all)) = host {
            for (i, part) in all[..n * nt].chunks_mut(n * ROWS).enumerate() {
                let at = i * ROWS;
                part.par_chunks_exact_mut(n).enumerate().for_each(|(i, e)| row(at + i, e));
                be(d).dtod(buf, 4 * at * n, &self.shared, 4 * at * n, 4 * part.len()).ok()?;
                streams(at, part.len() / n)?;
                be(d).kick().ok()?;
            }
            return Some(());
        }
        let mut part = vec![0f32; n * nt.min(ROWS)];
        for at in (0..nt).step_by(ROWS) {
            let part = &mut part[..n * ROWS.min(nt - at)];
            part.par_chunks_exact_mut(n).enumerate().for_each(|(i, e)| row(at + i, e));
            be(d).put(part, &self.shared, at * n).ok()?;
        }
        streams(0, nt)
    }

    /// Host rows into `buf`.
    pub fn up(d: &Dev, buf: &Buf, rows: &[Vec<f32>]) -> Option<()> {
        let flat: Vec<f32> = rows.concat();
        be(d).put(&flat, buf, 0).ok()
    }
}

impl NemoDev {
    #[allow(clippy::too_many_arguments)]
    fn chunk_read(&self, d: &Dev, c: &ChunkDev, w: u64, norm: u64, o: u64, eps: f32, keep: bool, nt: usize) -> Option<()> {
        if c.half() { be(d).nemo_read_f16(c.xs.addr(), w, norm, o, self.n, eps, keep, nt).ok() } else { be(d).nemo_read_rows(c.xs.addr(), w, norm, o, self.n, eps, nt).ok() }
    }
    fn chunk_write(&self, d: &Dev, c: &ChunkDev, mix: u64, wr: u64, nt: usize) -> Option<()> {
        if !c.half() { return be(d).nemo_write_rows(c.xs.addr(), mix, wr, c.upd.addr(), self.n, nt).ok(); }
        be(d).nemo_streams_f16(c.xs.addr(), mix, wr, c.upd.addr(), false, c.added(), &[], self.n, 0.0, nt).ok()
    }

    /// The mixer's block input of layer `il` for the chunk's `nt` tokens into `c.cur`.
    pub fn chunk_mixer_in(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let l = &self.layers[il];
        self.chunk_read(d, c, l.attn_hc.read(), Self::a(&l.attn_norm), c.cur.addr(), eps, false, nt)
    }

    /// The router input of layer `il` (the streams before its mixer) into `c.routed`; nothing on a layer without experts.
    pub fn chunk_route_in(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        self.chunk_read(d, c, Self::a(w), Self::a(norm), c.routed.addr(), eps, false, nt)
    }

    /// The mixer's output `c.upd` into the streams.
    pub fn chunk_mixer_out(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize) -> Option<()> {
        let l = &self.layers[il];
        self.chunk_write(d, c, l.attn_hc.mix(), l.attn_hc.write(), nt)
    }

    /// The FFN's block input of layer `il` into `c.cur`.
    pub fn chunk_ffn_in(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        self.chunk_read(d, c, f.hc.read(), Self::a(&f.norm), c.cur.addr(), eps, false, nt)
    }

    /// The normed trunk row of every token of the chunk (what the head reads) into `c.cur`, queued.
    pub fn chunk_rows_queue(&self, d: &Dev, c: &ChunkDev, nt: usize, eps: f32) -> Option<()> {
        self.chunk_read(d, c, Self::a(&self.head_read), Self::a(&self.out_norm), c.cur.addr(), eps, true, nt)
    }

    /// `chunk_rows_queue`, read back.
    pub fn chunk_rows(&self, d: &Dev, c: &ChunkDev, nt: usize, eps: f32) -> Option<Vec<Vec<f32>>> {
        self.chunk_rows_queue(d, c, nt, eps)?;
        ChunkDev::down(d, &c.cur, self.n, nt)
    }

    /// The output `c.upd` of layer `il`'s mixer (`ffn` false) or FFN into the streams, and from the new values, not read back, what reads
    /// them next: the FFN's block input, or the next layer's router and mixer inputs. True when it did both: the backend has the kernel
    /// (`Backend::nemo_streams`) and a block follows. `up`: what reads the FFN's input next, and alone: then it may leave as its int8 rows only.
    pub fn chunk_out_next(&self, d: &Dev, c: &ChunkDev, il: usize, ffn: bool, nt: usize, eps: f32, up: Option<&crate::backend::GpuTensor>) -> Option<bool> {
        let (l, n) = (&self.layers[il], self.n);
        if !be(d).nemo_streams_ok() { return Some(false); }
        let hc = if ffn { &l.ffn.as_ref()?.hc } else { &l.attn_hc };
        let mut reads = vec![];
        match (&l.ffn, self.layers.get(il + 1)) {
            (Some(f), _) if !ffn => reads.push((f.hc.read(), Self::a(&f.norm), c.cur.addr(), n)),
            (_, Some(next)) => {
                if let Some(DevFfn { route: Some((w, norm)), .. }) = &next.ffn { reads.push((Self::a(w), Self::a(norm), c.routed.addr(), n)); }
                reads.push((next.attn_hc.read(), Self::a(&next.attn_norm), c.cur.addr(), n));
            }
            _ => return Some(false),
        }
        let rounded = if let ([read], Some(up)) = (&reads[..], up) { be(d).nemo_streams_i8(c.xs.addr(), hc.mix(), hc.write(), c.upd.addr(), *read, n, eps, nt, up, c.half()).ok()? } else { false };
        c.rounded.store(rounded, std::sync::atomic::Ordering::Relaxed);
        if rounded { return Some(true); }
        if c.half() { be(d).nemo_streams_f16(c.xs.addr(), hc.mix(), hc.write(), c.upd.addr(), false, c.added(), &reads, n, eps, nt).ok()?; return Some(true); }
        be(d).nemo_streams(c.xs.addr(), hc.mix(), hc.write(), c.upd.addr(), 0, &reads, n, eps, nt).ok()?;
        Some(true)
    }

    /// The FFN's output `c.upd` into the streams.
    pub fn chunk_ffn_out(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        self.chunk_write(d, c, f.hc.mix(), f.hc.write(), nt)
    }
}
