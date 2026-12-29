//! NemoChonk decode with the residual streams on the GPU: one token at a time, or a token and its MTP draft, the layers' mixers (recurrent and
//! attention) chained on the device without a readback. The host steps in once a layer, for the FFN: the block input and
//! the router input come back in one readback, the host runs the FFN (`moe` or `dense`), and its output goes back up
//! with the stream write queued behind it. Where the host can wait for a part of the queue (`Ahead`), a MoE layer's router
//! logits and latent come back before its mixer has run, so the CPU experts start beside the mixer.
//! The attention runs here for a context of at most `CTX` keys, the model's indexer `top_k`: until then the indexer keeps
//! every key, so it needs no selection. Past that an attention layer reads its input back and runs from the host's caches
//! (`mixer_in`, `mixer_out`), or stays on the card over the caches the prompt path keeps there (`mix_attn_card`: the
//! indexer scores every key, picks the top ones and the attention runs over them, all queued); the recurrent layers stay
//! on the device.
use crate::backend::{Backend, Buf, GpuTensor, HostSignal, SignalWaiter};
use crate::deepseek::mat::{Mat, dev::{Dev, KvSrc, NemoGdp, STAGED}};
use std::sync::atomic::Ordering::Relaxed;

/// Rows of the device K/V and indexer caches of an attention layer.
pub(super) const CTX: usize = 2048;

/// Tokens one device forward takes with an MTP head: the token and its draft.
pub(super) const ROWS: usize = 2;

/// Whether `mix_attn_card` is there: attention past `CTX` keys without the host, which the device route needs for a long
/// context.
pub(super) const CARD_ATTN: bool = true;

/// A stream block's weights: read (3), write (3), mix (3 x 3, row-major), as one buffer.
pub(super) struct DevHc(pub(super) Buf);

/// `nw`, `nb`: the indexer keys' norm; `qw`, `qb`: the indexer queries' norm (prompt chunks).
pub(super) struct DevKv { pub kc: Buf, pub vc: Buf, pub ic: Buf, pub nw: Buf, pub nb: Buf, pub qw: Buf, pub qb: Buf }

/// `route`: the router's stream read weights and norm; `rnorm`: the norm of the routed sums (MoE layers).
/// `bias`: the router's selection bias (MoE layers).
pub(super) struct DevFfn { pub norm: Buf, pub hc: DevHc, pub route: Option<(Buf, Buf)>, pub rnorm: Option<Buf>, pub bias: Option<Buf> }

pub(super) struct DevLayer { pub attn_norm: Buf, pub attn_hc: DevHc, pub ffn: Option<DevFfn>, pub kv: Option<DevKv> }

/// What the MTP head needs beside its layer (the one after the trunk's last in `NemoDev::layers`): the norms of the
/// token's embedding, of the trunk row and of its output, the stream weights 1, 0, 0 and the guess (`Backend::nemo_draft_pick`).
pub(super) struct DevHead { pub enorm: Buf, pub hnorm: Buf, pub norm: Buf, pub first: Buf, pub pick: Buf }

pub(super) struct NemoDev {
    pub n: usize,
    /// The buffers below hold a row (or three streams, `xs`) for each of up to `ROWS` tokens.
    pub xs: Buf,
    pub cur: Buf,
    /// For each token the block input of the FFN and the router input, `n` floats each, read back together.
    pub fin: Buf,
    pub upd: Buf,
    /// The FFN on the card: the up rows of a dense FFN or of the shared expert, the shared expert's down rows, and the
    /// routed sums and their normed rows (`latent` floats each).
    pub hid: Buf,
    pub shared: Buf,
    pub sums: Buf,
    pub normed: Buf,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub ik: Buf,
    /// The indexer's queries [ih][id] and raw weights [ih] of each token (`mix_attn_card`).
    pub iq: Buf,
    pub iw: Buf,
    pub att: Buf,
    pub logits: Buf,
    pub head_read: Buf,
    pub out_norm: Buf,
    pub ahead: Option<Ahead>,
    /// The trunk's layers, then the MTP head's when there is one. The head has no stream mixing: its row is the first stream,
    /// and its stream weights read and write only that one (`DevHc::one`).
    pub layers: Vec<DevLayer>,
    pub head: Option<DevHead>,
}

/// Host memory the card copies a MoE layer's router logits, latent and shared expert row to, one after another, each
/// read once the signal queued behind its copy is up.
pub(super) struct Ahead { buf: Buf, ptr: usize, wait: SignalWaiter }

impl Ahead {
    /// Room for `floats`; None on a backend that cannot signal the host from within the queue.
    pub fn new(d: &Dev, floats: usize) -> Option<Ahead> {
        let wait = be(d).signal_waiter()?;
        let (buf, ptr) = be(d).alloc_host_mapped(4 * floats).ok()??;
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
    /// Weights of a layer without streams: it reads the first one and adds to it.
    pub fn one(d: &Dev) -> Option<DevHc> { hc_buf(d, &[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]) }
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

    /// The embedding of token `t` into all three of its streams.
    pub fn embed(&self, d: &Dev, t: usize, emb: &[f32]) -> Option<()> {
        be(d).put(&emb.repeat(3), &self.xs, 3 * t * self.n).ok()
    }

    /// The router inputs of layer `il` (the streams before its mixer) into the second half of the rows of `fin`.
    pub fn route_read(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        for t in 0..nt { be(d).nemo_read(Self::row(&self.xs, t, 3 * self.n), Self::a(w), Self::a(norm), Self::row(&self.fin, 2 * t + 1, self.n), self.n, eps).ok()?; }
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

    /// The mixer's block inputs, then the mixer into `upd`, then the stream writes.
    fn mixer_io(&self, d: &Dev, il: usize, nt: usize, eps: f32, run: &dyn Fn() -> Option<()>) -> Option<()> {
        let (l, n) = (&self.layers[il], self.n);
        for t in 0..nt { be(d).nemo_read(Self::row(&self.xs, t, 3 * n), l.attn_hc.read(), Self::a(&l.attn_norm), Self::row(&self.cur, t, n), n, eps).ok()?; }
        run()?;
        for t in 0..nt { be(d).nemo_write(Self::row(&self.xs, t, 3 * n), l.attn_hc.mix(), l.attn_hc.write(), Self::row(&self.upd, t, n), n).ok()?; }
        Some(())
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

    /// Recurrent layer `il`, queued. `snap`: keep the state after the first token (`Dev::nemo_gdp_restore`).
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gdp(&self, d: &Dev, il: usize, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, nt: usize, snap: bool, dims: (usize, usize, usize, usize), eps: f32, dmin: Option<f32>) -> Option<()> {
        let (h, dk, dv, r) = dims;
        self.mixer_io(d, il, nt, eps, &|| d.nemo_gdp_dev(g, ms, o, Self::a(&self.cur), Self::a(&self.upd), self.n, nt, snap, h, dk, dv, r, eps, 1e-6, dmin))
    }

    /// Attention layer `il` on the tokens at `pos..pos + nt`, queued: q, k, v and the indexer key from the block inputs, then
    /// token by token the cache row and the attention over the keys up to its own, then the output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn(&self, d: &Dev, il: usize, ms: [&Mat; 5], norm_eps: f32, dims: AttnDims, pos: usize, nt: usize, eps: f32) -> Option<()> {
        let [q, k, v, o, idx_k] = ms;
        if !resident(d, &ms) || pos + nt > CTX { return None; }
        let p = &d.parts[0];
        let all = [*q, *k, *v, *idx_k, *o];
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let kv = self.layers[il].kv.as_ref()?;
        let AttnDims { nh, hd, id, .. } = dims;
        self.mixer_io(d, il, nt, eps, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            let mv = |i: usize, x: u64, xs: usize, y: &Buf, ys: usize| if nt == 1 { b.gemv(&ts[i], x, Self::a(y)).ok() } else { b.gemvn(&ts[i], x, xs, Self::a(y), ys, nt).ok() };
            mv(0, cur, self.n, &self.q, nh * hd)?;
            mv(1, cur, self.n, &self.k, hd)?;
            mv(2, cur, self.n, &self.v, hd)?;
            mv(3, cur, self.n, &self.ik, id)?;
            for t in 0..nt {
                b.nemo_kv(Self::row(&self.k, t, hd), Self::row(&self.v, t, hd), Self::row(&self.ik, t, id), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos + t, hd, id, norm_eps).ok()?;
                b.nemo_attn(Self::row(&self.q, t, nh * hd), Self::a(&kv.kc), Self::a(&kv.vc), Self::row(&self.att, t, nh * hd), pos + t + 1, hd, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            }
            mv(4, Self::a(&self.att), nh * hd, &self.upd, self.n)
        })?;
        drop(owned);
        Some(())
    }

    /// Attention layer `il` on the tokens at `pos..pos + nt` past the indexer's `top_k` keys, queued, over the caches the
    /// prompt path keeps on the card under `keys` (indexer keys, K/V; `Dev::idx_attn_card`), after papillon's of one
    /// token: q, k, v, the indexer key, query and weights from the block inputs, the tokens' rows into the caches there,
    /// the indexer's scores over all keys up to each token's own, the pick of the top `dims.top` and the attention over
    /// them, the output projection. `ms`: q, k, v, o, idx_k, idx_q, idx_w. `host`: the host's cache rows (K, V, indexer
    /// keys), read only for rows the card lacks. None when a matrix is not in VRAM or a kernel refuses; the streams are
    /// as they were then.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn_card(&self, d: &mut Dev, il: usize, ms: [&Mat; 7], keys: (usize, usize), host: (&[f32], &[f32], &[f32]), norm_eps: f32, dims: AttnDims, pos: usize, nt: usize, eps: f32) -> Option<()> {
        let [q, k, v, o, idx_k, idx_q, idx_w] = ms;
        if nt == 0 || nt > ROWS || !resident(d, &ms) { return None; }
        let (l, n, kv) = (&self.layers[il], self.n, self.layers[il].kv.as_ref()?);
        let AttnDims { nh, hd, id, ih, top } = dims;
        let (cur, upd) = (Self::a(&self.cur), Self::a(&self.upd));
        let mv = |b: &dyn crate::backend::Backend, m: &crate::backend::GpuTensor, x: u64, xs: usize, y: u64, ys: usize|
            if nt == 1 { b.gemv(m, x, y).ok() } else { b.gemvn(m, x, xs, y, ys, nt).ok() };
        {
            let p = &d.parts[0];
            let (owned, ts) = d.tensors(p, &[&[*q, *k, *v, *idx_k, *idx_q, *idx_w][..]])?;
            let b = &*p.be;
            for t in 0..nt { b.nemo_read(Self::row(&self.xs, t, 3 * n), l.attn_hc.read(), Self::a(&l.attn_norm), Self::row(&self.cur, t, n), n, eps).ok()?; }
            for (t, (y, ys)) in ts[..4].iter().zip([(&self.q, nh * hd), (&self.k, hd), (&self.v, hd), (&self.ik, id)]) { mv(b, t, cur, n, Self::a(y), ys)?; }
            // The indexer query reads the layer-normed block input (in `upd` until the output lands there).
            b.vit_norm(cur, upd, Self::a(&kv.qw), Self::a(&kv.qb), nt, n, norm_eps).ok()?;
            mv(b, &ts[4], upd, n, Self::a(&self.iq), ih * id)?;
            mv(b, &ts[5], cur, n, Self::a(&self.iw), ih)?;
            drop(owned);
        }
        let src = KvSrc { k_at: Self::a(&self.k), v_at: Self::a(&self.v), ik_at: Self::a(&self.ik), iq_at: Self::a(&self.iq), w_at: Self::a(&self.iw),
            nw: Self::a(&kv.nw), nb: Self::a(&kv.nb), eps: norm_eps, wscale: 1.0 / ((id * ih) as f32).sqrt(), k: host.0, v: host.1, ik: host.2, host: None };
        d.idx_attn_card(keys.0, keys.1, pos, nt, &src, Self::a(&self.q), Self::a(&self.att), nh, hd, ih, id, top)?;
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*o][..]])?;
        mv(&*p.be, &ts[0], Self::a(&self.att), nh * hd, upd, n)?;
        drop(owned);
        for t in 0..nt { p.be.nemo_write(Self::row(&self.xs, t, 3 * n), l.attn_hc.mix(), l.attn_hc.write(), Self::row(&self.upd, t, n), n).ok()?; }
        Some(())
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

    /// The FFN's outputs of layer `il` go up and into the streams (queued).
    pub fn ffn_out(&self, d: &Dev, il: usize, upd: &[Vec<f32>]) -> Option<()> {
        be(d).put(&upd.concat(), &self.upd, 0).ok()?;
        self.ffn_write(d, il, upd.len())
    }

    /// Device address of the router input of the first token (`route_read`), and the floats from one token's to the next's.
    pub fn route_at(&self) -> (u64, usize) { (Self::row(&self.fin, 1, self.n), 2 * self.n) }

    /// The FFN's block inputs of layer `il` into the even rows of `fin`, queued.
    pub fn ffn_read(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let (f, n) = (self.layers[il].ffn.as_ref()?, self.n);
        for t in 0..nt { be(d).nemo_read(Self::row(&self.xs, t, 3 * n), f.hc.read(), Self::a(&f.norm), Self::row(&self.fin, 2 * t, n), n, eps).ok()?; }
        Some(())
    }

    /// The FFN's outputs of layer `il` in `upd` into the streams, queued.
    fn ffn_write(&self, d: &Dev, il: usize, nt: usize) -> Option<()> {
        let (f, n) = (self.layers[il].ffn.as_ref()?, self.n);
        for t in 0..nt { be(d).nemo_write(Self::row(&self.xs, t, 3 * n), f.hc.mix(), f.hc.write(), Self::row(&self.upd, t, n), n).ok()?; }
        Some(())
    }

    /// `up`, the clamped squared ReLU and `down` on the block inputs in `fin`, into the rows at `y`, queued.
    fn up_down(&self, d: &Dev, up: &Mat, down: &Mat, y: u64, nt: usize) -> Option<()> {
        let (owned, ts) = d.tensors(&d.parts[0], &[&[*up, *down][..]])?;
        Self::mv(d, &ts[0], Self::a(&self.fin), 2 * self.n, Self::a(&self.hid), nt)?;
        be(d).relu_sqr(Self::a(&self.hid), nt * up.rows, super::RELU_CLAMP).ok()?;
        Self::mv(d, &ts[1], Self::a(&self.hid), up.rows, y, nt)?;
        drop(owned);
        Some(())
    }

    /// Whether `up_down` takes these matrices for `nt` tokens.
    pub fn ffn_fits(&self, d: &Dev, up: &Mat, down: &Mat, nt: usize) -> bool { resident(d, &[up, down]) && 4 * nt * up.rows <= self.hid.len() }

    /// Dense FFN of layer `il` wholly on the device, queued. None (nothing queued) unless both matrices are in VRAM on the
    /// first GPU.
    pub fn ffn_dense(&self, d: &Dev, il: usize, up: &Mat, down: &Mat, nt: usize, eps: f32) -> Option<()> {
        if !self.ffn_fits(d, up, down, nt) { return None; }
        self.ffn_read(d, il, nt, eps)?;
        self.up_down(d, up, down, Self::a(&self.upd), nt)?;
        self.ffn_write(d, il, nt)
    }

    /// The shared expert's down rows from the block inputs `ffn_read` left, into `shared`, queued.
    pub fn moe_shared(&self, d: &Dev, up_sh: &Mat, down_sh: &Mat, nt: usize) -> Option<()> {
        if !self.ffn_fits(d, up_sh, down_sh, nt) { return None; }
        self.up_down(d, up_sh, down_sh, Self::a(&self.shared), nt)
    }

    /// The rest of MoE layer `il`, queued: the routed sums in `sums` (the CPU experts' in them, `nemo_moe_combine`) normed and
    /// projected up, the shared expert's rows added, the stream write.
    pub fn ffn_moe_tail_card_pre(&self, d: &Dev, il: usize, lat_up: &Mat, nt: usize, eps: f32) -> Option<()> {
        if !resident(d, &[lat_up]) { return None; }
        let (b, nl) = (be(d), lat_up.cols);
        let (owned, ts) = d.tensors(&d.parts[0], &[&[*lat_up][..]])?;
        b.rms_norm(Self::a(&self.sums), nl, Self::a(self.layers[il].ffn.as_ref()?.rnorm.as_ref()?), Self::a(&self.normed), nl, nl, nt, eps).ok()?;
        Self::mv(d, &ts[0], Self::a(&self.normed), nl, Self::a(&self.upd), nt)?;
        b.add(Self::a(&self.upd), Self::a(&self.shared), nt * self.n).ok()?;
        drop(owned);
        self.ffn_write(d, il, nt)
    }

    /// The MTP head's rows (`head_run`) into the first streams, queued: for each the embedding of the token after a trunk row
    /// and that row, normed, joined and projected by `eh`.
    pub fn draft_in(&self, d: &Dev, eh: &Mat, embs: &[Vec<f32>], hs: &[Vec<f32>], eps: f32) -> Option<()> {
        if !resident(d, &[eh]) || embs.len() != hs.len() || hs.len() > ROWS { return None; }
        let (h, b, n) = (self.head.as_ref()?, be(d), self.n);
        let nt = hs.len();
        b.put(&[embs.concat(), hs.concat()].concat(), &self.xs, 0).ok()?;
        b.rms_norm(Self::a(&self.xs), n, Self::a(&h.enorm), Self::a(&self.fin), 2 * n, n, nt, eps).ok()?;
        b.rms_norm(Self::row(&self.xs, nt, n), n, Self::a(&h.hnorm), Self::row(&self.fin, 1, n), 2 * n, n, nt, eps).ok()?;
        let (owned, ts) = d.tensors(&d.parts[0], &[&[*eh][..]])?;
        for t in 0..nt { b.gemv(&ts[0], Self::row(&self.fin, 2 * t, n), Self::row(&self.xs, 3 * t, n)).ok()?; }
        drop(owned);
        Some(())
    }

    /// The router input of the head's row `t`, where `route_at` has the first token's, queued.
    pub fn draft_route_read(&self, d: &Dev, il: usize, t: usize, eps: f32) -> Option<()> {
        let (w, norm) = self.layers[il].ffn.as_ref()?.route.as_ref()?;
        be(d).nemo_read(Self::row(&self.xs, t, 3 * self.n), Self::a(w), Self::a(norm), Self::row(&self.fin, 1, self.n), self.n, eps).ok()
    }

    /// Row `t` of the head goes on alone as the first one, queued: nothing reads what the FFN makes of the others.
    pub fn draft_only(&self, d: &Dev, t: usize) -> Option<()> {
        if t == 0 { return Some(()); }
        be(d).dtod(&self.xs, 4 * 3 * t * self.n, &self.xs, 0, 4 * self.n).ok()
    }

    /// The head's logits of its first row, queued: its output norm, the trunk's output projection, and the guess into `pick`.
    /// False where the backend has no kernel for the guess: the logits stay in `logits`.
    pub fn draft_out(&self, d: &Dev, out_w: &Mat, eps: f32) -> Option<bool> {
        if !resident(d, &[out_w]) { return None; }
        let (h, b) = (self.head.as_ref()?, be(d));
        b.nemo_read(Self::a(&self.xs), Self::a(&h.first), Self::a(&h.norm), Self::a(&self.cur), self.n, eps).ok()?;
        let (owned, ts) = d.tensors(&d.parts[0], &[&[*out_w][..]])?;
        b.gemv(&ts[0], Self::a(&self.cur), Self::a(&self.logits)).ok()?;
        drop(owned);
        Some(b.nemo_draft_pick(Self::a(&self.logits), out_w.rows, Self::a(&h.pick)).is_ok())
    }

    /// The three streams of the first token (check runs).
    pub fn streams(&self, d: &Dev) -> Option<Vec<f32>> { be(d).get::<f32>(&self.xs, 0, 3 * self.n).ok() }

    /// The head on the streams of one token at device address `xs`.
    pub fn head_at(&self, d: &Dev, out_w: &Mat, xs: u64, eps: f32) -> Option<Vec<f32>> {
        if !resident(d, &[out_w]) { return None; }
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        p.be.nemo_read(xs, Self::a(&self.head_read), Self::a(&self.out_norm), Self::a(&self.cur), self.n, eps).ok()?;
        p.be.gemv(&ts[0], Self::a(&self.cur), Self::a(&self.logits)).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let y = p.be.get::<f32>(&self.logits, 0, out_w.rows).ok()?;
        drop(owned);
        Some(y)
    }

    /// The head: the streams weighted and normed, then the output projection. Returns the logits of tokens `from..nt` (none
    /// when `from == nt`) and, with `rows`, the normed row of every token.
    pub fn head(&self, d: &Dev, out_w: &Mat, nt: usize, from: usize, rows: bool, eps: f32) -> Option<(Vec<f32>, Vec<Vec<f32>>)> {
        self.head_queue(d, out_w, nt, from, eps)?;
        let (p, n, want) = (&d.parts[0], self.n, nt - from);
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let y = if want > 0 { p.be.get::<f32>(&self.logits, 0, want * out_w.rows).ok()? } else { vec![] };
        let hs = if rows { p.be.get::<f32>(&self.cur, 0, nt * n).ok()?.chunks_exact(n).map(|c| c.to_vec()).collect() } else { vec![] };
        Some((y, hs))
    }

    /// `head` without the readback: the normed rows in `cur`, the logits of tokens `from..nt` from the start of `logits`.
    pub fn head_queue(&self, d: &Dev, out_w: &Mat, nt: usize, from: usize, eps: f32) -> Option<()> {
        if !resident(d, &[out_w]) { return None; }
        let (p, n) = (&d.parts[0], self.n);
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        for t in 0..nt { p.be.nemo_read(Self::row(&self.xs, t, 3 * n), Self::a(&self.head_read), Self::a(&self.out_norm), Self::row(&self.cur, t, n), n, eps).ok()?; }
        let want = nt - from;
        match want {
            0 => {}
            1 => p.be.gemv(&ts[0], Self::row(&self.cur, from, n), Self::a(&self.logits)).ok()?,
            _ => p.be.gemvn(&ts[0], Self::row(&self.cur, from, n), n, Self::a(&self.logits), out_w.rows, want).ok()?,
        }
        drop(owned);
        Some(())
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
pub(super) struct ChunkDev { pub cap: usize, pub xs: Buf, pub cur: Buf, pub routed: Buf, pub upd: Buf, pub shared: Buf, pub logits: Buf, pub lat: Buf, pub sums: Buf, pub att: Buf,
                             pub ids: Buf, pub host: Option<(Buf, usize)> }

/// `words` of host memory the card writes and the host reads after a signal: `Backend::alloc_host_mapped`, on HIP the memory
/// of its mailboxes (there the first is not offered, since `--arena` would move the experts into it).
pub(super) fn host_words(be: &dyn Backend, words: usize) -> Option<(Buf, *mut u8)> {
    if be.name() == "hip" { return be.host_mailbox(words).ok().map(|(b, p)| (b, p.cast())); }
    be.alloc_host_mapped(4 * words).ok().flatten()
}

impl ChunkDev {
    /// The VRAM `new` takes for `cap` tokens.
    pub fn bytes(n: usize, ne: usize, nl: usize, k: usize, cap: usize) -> usize { 4 * cap * (7 * n + ne + 2 * nl + 2 * k) }

    #[allow(clippy::too_many_arguments)]
    pub fn new(d: &Dev, n: usize, ne: usize, nl: usize, k: usize, cap: usize, att: Buf) -> Option<Self> {
        let host = host_words(be(d), 2 * k * cap).map(|(b, p)| (b, p as usize));
        Some(ChunkDev { cap, xs: zeros(d, 3 * n * cap)?, cur: zeros(d, n * cap)?, routed: zeros(d, n * cap)?, upd: zeros(d, n * cap)?,
                        shared: zeros(d, n * cap)?, logits: zeros(d, ne * cap)?, lat: zeros(d, nl * cap)?, sums: zeros(d, nl * cap)?,
                        att, ids: zeros(d, 2 * k * cap)?, host })
    }

    /// The streams of token `t`.
    pub fn row(&self, n: usize, t: usize) -> u64 { self.xs.addr() + 4 * (3 * n * t) as u64 }

    /// `nt` rows of `buf` as host rows of `n`.
    pub fn down(d: &Dev, buf: &Buf, n: usize, nt: usize) -> Option<Vec<Vec<f32>>> {
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let v = be(d).get::<f32>(buf, 0, n * nt).ok()?;
        Some(v.chunks_exact(n).map(|c| c.to_vec()).collect())
    }

    /// Host rows into `buf`.
    pub fn up(d: &Dev, buf: &Buf, rows: &[Vec<f32>]) -> Option<()> {
        let flat: Vec<f32> = rows.concat();
        be(d).put(&flat, buf, 0).ok()
    }
}

impl NemoDev {
    /// The mixer's block input of layer `il` for the chunk's `nt` tokens into `c.cur`.
    pub fn chunk_mixer_in(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let l = &self.layers[il];
        be(d).nemo_read_rows(c.xs.addr(), l.attn_hc.read(), Self::a(&l.attn_norm), c.cur.addr(), self.n, eps, nt).ok()
    }

    /// The router input of layer `il` (the streams before its mixer) into `c.routed`; nothing on a layer without experts.
    pub fn chunk_route_in(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        be(d).nemo_read_rows(c.xs.addr(), Self::a(w), Self::a(norm), c.routed.addr(), self.n, eps, nt).ok()
    }

    /// The mixer's output `c.upd` into the streams.
    pub fn chunk_mixer_out(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize) -> Option<()> {
        let l = &self.layers[il];
        be(d).nemo_write_rows(c.xs.addr(), l.attn_hc.mix(), l.attn_hc.write(), c.upd.addr(), self.n, nt).ok()
    }

    /// The FFN's block input of layer `il` into `c.cur`.
    pub fn chunk_ffn_in(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read_rows(c.xs.addr(), f.hc.read(), Self::a(&f.norm), c.cur.addr(), self.n, eps, nt).ok()
    }

    /// The normed trunk row of every token of the chunk (what the head reads), read back.
    pub fn chunk_rows(&self, d: &Dev, c: &ChunkDev, nt: usize, eps: f32) -> Option<Vec<Vec<f32>>> {
        be(d).nemo_read_rows(c.xs.addr(), Self::a(&self.head_read), Self::a(&self.out_norm), c.cur.addr(), self.n, eps, nt).ok()?;
        ChunkDev::down(d, &c.cur, self.n, nt)
    }

    /// The FFN's output `c.upd` into the streams.
    pub fn chunk_ffn_out(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_write_rows(c.xs.addr(), f.hc.mix(), f.hc.write(), c.upd.addr(), self.n, nt).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;

    fn rand(n: usize, seed: &mut u64, scale: f32) -> Vec<f32> {
        (0..n).map(|_| { *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (((*seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 2.0 * scale }).collect()
    }
    fn r16(x: f32) -> f32 { half::f16::from_f32(x).to_f32() }
    fn matvec(m: &[f32], x: &[f32]) -> Vec<f32> { m.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect() }
    fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
        let mut y = vec![0f32; x.len()];
        crate::ops::layer_norm(x, w, b, eps, &mut y);
        y
    }

    /// `mix_attn_card` on HIP against the same layer on the host: one token and two (a token and its draft), just past the
    /// indexer's top 2048 keys and at 4200, where it drops half of them. The first call finds no row on the card and
    /// brings the host's up; the ones after it get no host rows and read what the calls before left there, their own
    /// rows included.
    #[test]
    fn mix_attn_card_matches_host() { mix_attn_card_on_hip(false); }

    /// The time of `mix_attn_card` past 8192 and 65536 keys, not a check: what the host spends to queue a layer, and the
    /// layer with the card's work (200 queued back to back). Its projections are smaller than the model's (512 wide, f32).
    #[test]
    #[ignore = "timing only"]
    fn mix_attn_card_times() { mix_attn_card_on_hip(true); }

    fn mix_attn_card_on_hip(times: bool) {
        let (n, nh, hd, id, ih, top) = (512usize, 16usize, 256usize, 128usize, 4usize, 2048usize);
        let (eps, norm_eps) = (1e-6f32, 1e-5f32);
        let mut s = 3;
        // q, k, v, o, idx_k, idx_q, idx_w: rows x columns.
        let shapes = [(nh * hd, n), (hd, n), (hd, n), (n, nh * hd), (id, n), (ih * id, n), (ih, n)];
        let ms: Vec<Vec<f32>> = shapes.iter().map(|&(r, c)| rand(r * c, &mut s, 3.0 / (c as f32).sqrt())).collect();
        let gpu = match crate::backend::open(Some("hip"), 0) { Ok(b) => b, Err(e) => return eprintln!("SKIP: no HIP device ({e:#})") };
        let mats: Vec<(usize, usize, &[f32])> = shapes.iter().zip(&ms).map(|(&(r, c), m)| (r, c, &m[..])).collect();
        let mut d = crate::deepseek::mat::dev::test_dev(gpu, &mats);
        // SAFETY: the f32 values as bytes, for `Mat`'s view.
        let bytes = |m: &[f32]| unsafe { std::slice::from_raw_parts(m.as_ptr().cast::<u8>(), 4 * m.len()) };
        let views: Vec<Mat> = mats.iter().enumerate().map(|(i, &(rows, cols, m))| Mat { data: bytes(m), ty: GgmlType::F32, rows, cols, cpu: false, gpu: Some(i as u32), scale: 1.0 }).collect();
        let (norm, read, write, mix) = (rand(n, &mut s, 1.5), rand(3, &mut s, 1.0), rand(3, &mut s, 1.0), rand(9, &mut s, 1.0));
        let (nw, nb, qw, qb) = (rand(id, &mut s, 1.0), rand(id, &mut s, 0.3), rand(n, &mut s, 1.0), rand(n, &mut s, 0.3));
        let dims = AttnDims { nh, hd, id, ih, top };
        let nd = {
            let d = &d;
            let z = |n: usize| zeros(d, n * ROWS).unwrap();
            let kv = DevKv { kc: z(1), vc: z(1), ic: z(1), nw: upload(d, &nw).unwrap(), nb: upload(d, &nb).unwrap(), qw: upload(d, &qw).unwrap(), qb: upload(d, &qb).unwrap() };
            let l = DevLayer { attn_norm: upload(d, &norm).unwrap(), attn_hc: hc_buf(d, &read, &write, &mix).unwrap(), ffn: None, kv: Some(kv) };
            NemoDev { n, xs: z(3 * n), cur: z(n), fin: z(2 * n), upd: z(n), hid: z(1), shared: z(1), sums: z(1), normed: z(1), q: z(nh * hd), k: z(hd), v: z(hd), ik: z(id), iq: z(ih * id), iw: z(ih), att: z(nh * hd),
                logits: z(1), head_read: z(3), out_norm: z(n), ahead: None, layers: vec![l], head: None }
        };
        for (case, start) in (if times { [8192usize, 65536] } else { [2047, 4200] }).into_iter().enumerate() {
            let keys = (10 + 2 * case, 11 + 2 * case);
            // The host's cache, its values on the f16 grid.
            let mut hk: Vec<f32> = rand(start * hd, &mut s, 2.0).into_iter().map(r16).collect();
            let mut hv: Vec<f32> = rand(start * hd, &mut s, 1.0).into_iter().map(r16).collect();
            let mut hi: Vec<f32> = rand(start * id, &mut s, 1.0).into_iter().map(r16).collect();
            let mut pos = start;
            if times {
                be(&d).put(&rand(ROWS * 3 * n, &mut s, 2.0), &nd.xs, 0).unwrap();
                for nt in [1usize, 1, 2, 2] {
                    let t = std::time::Instant::now();
                    for _ in 0..200 {
                        nd.mix_attn_card(&mut d, 0, [&views[0], &views[1], &views[2], &views[3], &views[4], &views[5], &views[6]], keys, (&hk, &hv, &hi), norm_eps, dims, pos, nt, eps).unwrap();
                    }
                    let queued = t.elapsed();
                    be(&d).sync().unwrap();
                    eprintln!("mix_attn_card, {nt} token(s) after {pos} keys: queued in {:.1} us, done in {:.1} us a layer", queued.as_secs_f64() * 5e3, t.elapsed().as_secs_f64() * 5e3);
                }
                continue;
            }
            for (call, nt) in [2usize, 1, 2, 1].into_iter().enumerate() {
                let xs = rand(nt * 3 * n, &mut s, 2.0);
                be(&d).put(&xs, &nd.xs, 0).unwrap();
                let host = if call == 0 { (&hk[..], &hv[..], &hi[..]) } else { (&[][..], &[][..], &[][..]) };
                nd.mix_attn_card(&mut d, 0, [&views[0], &views[1], &views[2], &views[3], &views[4], &views[5], &views[6]], keys, host, norm_eps, dims, pos, nt, eps).expect("the layer stays on the card");
                let got = be(&d).get::<f32>(&nd.xs, 0, nt * 3 * n).unwrap();
                let curs: Vec<Vec<f32>> = xs.chunks_exact(3 * n).map(|x| {
                    let y: Vec<f32> = (0..n).map(|e| (0..3).map(|i| read[i] * x[i * n + e]).sum()).collect();
                    let inv = 1.0 / (y.iter().map(|v| v * v).sum::<f32>() / n as f32 + eps).sqrt();
                    y.iter().zip(&norm).map(|(v, w)| v * inv * w).collect()
                }).collect();
                for c in &curs {
                    hk.extend(matvec(&ms[1], c).into_iter().map(r16));
                    hv.extend(matvec(&ms[2], c).into_iter().map(r16));
                    hi.extend(layer_norm(&matvec(&ms[4], c), &nw, &nb, norm_eps).into_iter().map(r16));
                }
                for (t, c) in curs.iter().enumerate() {
                    let (q, iw) = (matvec(&ms[0], c), matvec(&ms[6], c));
                    let iq = matvec(&ms[5], &layer_norm(c, &qw, &qb, norm_eps));
                    let mut order: Vec<(f32, usize)> = hi[..(pos + t + 1) * id].chunks_exact(id).enumerate().map(|(j, k)| {
                        ((0..ih).map(|h| iq[h * id..][..id].iter().zip(k).map(|(a, b)| a * b).sum::<f32>().max(0.0) * iw[h]).sum::<f32>(), j)
                    }).collect();
                    order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    order.truncate(top);
                    let mut att = vec![0f32; nh * hd];
                    for (h, o) in att.chunks_exact_mut(hd).enumerate() {
                        let p: Vec<f32> = order.iter().map(|x| q[h * hd..][..hd].iter().zip(&hk[x.1 * hd..]).map(|(a, b)| a * b).sum::<f32>() / (hd as f32).sqrt()).collect();
                        let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                        let z: f32 = p.iter().map(|x| (x - mx).exp()).sum();
                        for (p, x) in p.iter().zip(&order) { for (o, v) in o.iter_mut().zip(&hv[x.1 * hd..]) { *o += (p - mx).exp() / z * v; } }
                    }
                    let (u, x, g) = (matvec(&ms[3], &att), &xs[t * 3 * n..][..3 * n], &got[t * 3 * n..][..3 * n]);
                    // What the attention put into the streams, not the streams, which are larger.
                    let (mut err, mut all) = (0f64, 0f64);
                    for o in 0..3 { for e in 0..n {
                        let kept = (0..3).map(|i| mix[o * 3 + i] * x[i * n + e]).sum::<f32>();
                        err += ((g[o * n + e] - kept - write[o] * u[e]) as f64).powi(2);
                        all += ((write[o] * u[e]) as f64).powi(2);
                    } }
                    let rel = (err / all).sqrt();
                    eprintln!("position {}, token {t} of {nt}: {rel:.2e}", pos + t);
                    assert!(rel < 3e-3, "position {}, token {t} of {nt}: rel err {rel:e}", pos + t);
                }
                pos += nt;
                assert_eq!((d.rows_held(keys.0), d.rows_held(keys.1)), (pos, pos));
            }
        }
    }
}
