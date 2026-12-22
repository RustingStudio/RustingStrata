//! NemoChonk decode with the residual streams on the GPU: one token at a time, the layers' mixers (recurrent and
//! attention) chained on the device without a readback. The host steps in once a layer, for the FFN: the block input and
//! the router input come back in one readback, the host runs the FFN (`moe` or `dense`), and its output goes back up
//! with the stream write queued behind it. Where the host can wait for a part of the queue (`Ahead`), a MoE layer's router
//! logits and latent come back before its mixer has run, so the CPU experts start beside the mixer.
//! Valid for a context of at most `CTX` keys, the model's indexer `top_k`: until then the indexer keeps every key, so
//! the attention needs no selection.
use crate::backend::{Buf, HostSignal, SignalWaiter};
use crate::deepseek::mat::{Mat, dev::{Dev, NemoGdp, STAGED}};
use std::sync::atomic::Ordering::Relaxed;

/// Rows of the device K/V and indexer caches of an attention layer.
pub(super) const CTX: usize = 2048;

/// A stream block's weights: read (3), write (3), mix (3 x 3, row-major), as one buffer.
pub(super) struct DevHc(pub(super) Buf);

pub(super) struct DevKv { pub kc: Buf, pub vc: Buf, pub ic: Buf, pub nw: Buf, pub nb: Buf }

pub(super) struct DevFfn { pub norm: Buf, pub hc: DevHc, pub route: Option<(Buf, Buf)> }

pub(super) struct DevLayer { pub attn_norm: Buf, pub attn_hc: DevHc, pub ffn: Option<DevFfn>, pub kv: Option<DevKv> }

pub(super) struct NemoDev {
    pub n: usize,
    pub xs: Buf,
    pub cur: Buf,
    /// Block input of the FFN (floats 0..n) and router input (n..2n), read back together.
    pub fin: Buf,
    pub upd: Buf,
    pub q: Buf,
    pub k: Buf,
    pub v: Buf,
    pub ik: Buf,
    pub att: Buf,
    pub logits: Buf,
    pub head_read: Buf,
    pub out_norm: Buf,
    pub ahead: Option<Ahead>,
    pub layers: Vec<DevLayer>,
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
pub(super) struct AttnDims { pub nh: usize, pub hd: usize, pub id: usize }

fn be(d: &Dev) -> &dyn crate::backend::Backend { &*d.parts[0].be }

pub(super) fn upload(d: &Dev, v: &[f32]) -> Option<Buf> {
    d.small_f32(v)
}

pub(super) fn zeros(d: &Dev, n: usize) -> Option<Buf> {
    if 4 * n > 1 << 20 { be(d).zeros::<f32>(n).ok() } else { d.small_f32(&vec![0f32; n]) }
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

    /// The embedding into all three streams.
    pub fn embed(&self, d: &Dev, emb: &[f32]) -> Option<()> {
        for s in 0..3 { be(d).put(emb, &self.xs, s * self.n).ok()?; }
        Some(())
    }

    /// The router input of layer `il` (the streams before its mixer) into `fin[n..]`.
    pub fn route_read(&self, d: &Dev, il: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        be(d).nemo_read(Self::a(&self.xs), Self::a(w), Self::a(norm), Self::a(&self.fin) + 4 * self.n as u64, self.n, eps).ok()
    }

    /// The router logits and the latent of the router input in `fin[n..]`, queued and submitted ahead of the mixer: the
    /// projections of `Dev::nemo_moe_in`. None, with nothing queued, unless `ahead` is there and the layer's four input
    /// matrices are in VRAM on the first GPU.
    pub fn moe_route_ahead(&self, d: &Dev, ms: [&Mat; 4]) -> Option<HostSignal> {
        let (ahead, p, [gate, lat, up_sh, down_sh]) = (self.ahead.as_ref()?, &d.parts[0], ms);
        let (ng, nl) = (gate.rows, lat.rows);
        if !resident(d, &ms) || 4 * (ng + nl + self.n) > ahead.buf.len() || down_sh.rows != self.n || 4 * (ng + nl).max(up_sh.rows + self.n) > p.y.len() { return None; }
        let (owned, ts) = d.tensors(p, &[&[*gate, *lat][..]])?;
        let (xr, y) = (Self::a(&self.fin) + 4 * self.n as u64, p.y.addr());
        p.be.gemv(&ts[0], xr, y).ok()?;
        p.be.gemv(&ts[1], xr, y + 4 * ng as u64).ok()?;
        let s = ahead.send(d, 0, 0, ng + nl);
        drop(owned);
        s
    }

    /// The shared expert on the FFN's block input of layer `il`, queued behind the mixer and submitted; its row goes to
    /// float `at` of `ahead`.
    pub fn moe_shared_ahead(&self, d: &Dev, il: usize, up_sh: &Mat, down_sh: &Mat, at: usize, lim: f32, eps: f32) -> Option<HostSignal> {
        let (ahead, p) = (self.ahead.as_ref()?, &d.parts[0]);
        self.ffn_read(d, il, eps)?;
        let (owned, ts) = d.tensors(p, &[&[*up_sh, *down_sh][..]])?;
        let y = p.y.addr();
        p.be.gemv(&ts[0], Self::a(&self.fin), y).ok()?;
        p.be.relu_sqr(y, up_sh.rows, lim).ok()?;
        p.be.gemv(&ts[1], y, y + 4 * up_sh.rows as u64).ok()?;
        let s = ahead.send(d, up_sh.rows, at, self.n);
        drop(owned);
        s
    }

    /// The mixer's block input, then the mixer into `upd`, then the stream write.
    fn mixer_io(&self, d: &Dev, il: usize, eps: f32, run: &dyn Fn() -> Option<()>) -> Option<()> {
        let l = &self.layers[il];
        be(d).nemo_read(Self::a(&self.xs), l.attn_hc.read(), Self::a(&l.attn_norm), Self::a(&self.cur), self.n, eps).ok()?;
        run()?;
        be(d).nemo_write(Self::a(&self.xs), l.attn_hc.mix(), l.attn_hc.write(), Self::a(&self.upd), self.n).ok()
    }

    /// Recurrent layer `il`, queued.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gdp(&self, d: &Dev, il: usize, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, dims: (usize, usize, usize, usize), eps: f32, dmin: Option<f32>) -> Option<()> {
        let (h, dk, dv, r) = dims;
        self.mixer_io(d, il, eps, &|| d.nemo_gdp_dev(g, ms, o, Self::a(&self.cur), Self::a(&self.upd), self.n, h, dk, dv, r, eps, 1e-6, dmin))
    }

    /// Attention layer `il` at position `pos`, queued: q, k, v and the indexer key from the block input, the cache row, the
    /// attention over the `pos + 1` keys, the output projection.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn(&self, d: &Dev, il: usize, ms: [&Mat; 5], norm_eps: f32, dims: AttnDims, pos: usize, eps: f32) -> Option<()> {
        let [q, k, v, o, idx_k] = ms;
        if !resident(d, &ms) || pos >= CTX { return None; }
        let p = &d.parts[0];
        let all = [*q, *k, *v, *idx_k, *o];
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let kv = self.layers[il].kv.as_ref()?;
        let AttnDims { nh, hd, id, .. } = dims;
        self.mixer_io(d, il, eps, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            b.gemv(&ts[0], cur, Self::a(&self.q)).ok()?;
            b.gemv(&ts[1], cur, Self::a(&self.k)).ok()?;
            b.gemv(&ts[2], cur, Self::a(&self.v)).ok()?;
            b.gemv(&ts[3], cur, Self::a(&self.ik)).ok()?;
            b.nemo_kv(Self::a(&self.k), Self::a(&self.v), Self::a(&self.ik), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos, hd, id, norm_eps).ok()?;
            b.nemo_attn(Self::a(&self.q), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&self.att), pos + 1, hd, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            b.gemv(&ts[4], Self::a(&self.att), Self::a(&self.upd)).ok()
        })?;
        drop(owned);
        Some(())
    }

    /// The FFN's block input of layer `il` into `fin[..n]`, queued.
    fn ffn_read(&self, d: &Dev, il: usize, eps: f32) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, eps).ok()
    }

    /// The FFN's block input and router input of layer `il`, read back in one trip.
    pub fn ffn_in(&self, d: &Dev, il: usize, eps: f32) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        self.ffn_read(d, il, eps)?;
        let f = self.layers[il].ffn.as_ref()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let n = self.n;
        let mut v = be(d).get::<f32>(&self.fin, 0, if f.route.is_some() { 2 * n } else { n }).ok()?;
        let routed = f.route.is_some().then(|| v.split_off(n));
        Some((v, routed))
    }

    /// The FFN's output of layer `il` goes up and into the streams (queued).
    pub fn ffn_out(&self, d: &Dev, il: usize, upd: &[f32]) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).put(upd, &self.upd, 0).ok()?;
        be(d).nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n).ok()
    }

    /// The three streams (check runs).
    pub fn streams(&self, d: &Dev) -> Option<Vec<f32>> { be(d).get::<f32>(&self.xs, 0, 3 * self.n).ok() }

    /// The head: the streams weighted and normed, then the output projection; the logits come back.
    pub fn head(&self, d: &Dev, out_w: &Mat, eps: f32) -> Option<Vec<f32>> {
        if !resident(d, &[out_w]) { return None; }
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        p.be.nemo_read(Self::a(&self.xs), Self::a(&self.head_read), Self::a(&self.out_norm), Self::a(&self.cur), self.n, eps).ok()?;
        p.be.gemv(&ts[0], Self::a(&self.cur), Self::a(&self.logits)).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let y = p.be.get::<f32>(&self.logits, 0, out_w.rows).ok()?;
        drop(owned);
        Some(y)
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
