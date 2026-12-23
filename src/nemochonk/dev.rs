//! NemoChonk decode with the residual streams on the GPU: one token at a time, the layers' mixers (recurrent and
//! attention) chained on the device without a readback. The host steps in once a layer, for the FFN: the block input and
//! the router input come back in one readback, the host runs the FFN (`moe` or `dense`), and its output goes back up
//! with the stream write queued behind it.
//! Attention runs plain over the cache within `CTX` keys, the model's indexer `top_k`; a chunk beyond grows the
//! caches to at most the configured context (`kv_max`) and lets the device select the top-2048 keys per query.
use crate::backend::Buf;
use crate::deepseek::mat::{Mat, dev::{Dev, NemoGdp, STAGED}};
use std::sync::atomic::Ordering::Relaxed;

/// Rows of the device K/V and indexer caches of an attention layer.
pub(super) const CTX: usize = 2048;

/// Sparse-attention attribution (`STRATA_NEMO_PROF_ATTN`): run time of the selection scoring and of the
/// gather-attend, each drained right after its enqueue.
pub(super) static SELECT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static ATTEND_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A stream block's weights: read (3), write (3), mix (3 x 3, row-major), as one buffer.
pub(super) struct DevHc(pub(super) Buf);

/// The caches of an attention layer: K, V and indexer keys, the indexer key norm (`nw`, `nb`) and the query norm
/// (`qnw`, `qnb`) of the block input.
pub(super) struct DevKv { pub kc: Buf, pub vc: Buf, pub ic: Buf, pub nw: Buf, pub nb: Buf, pub qnw: Buf, pub qnb: Buf }

pub(super) struct DevFfn { pub norm: Buf, pub hc: DevHc, pub route: Option<(Buf, Buf)> }

pub(super) struct DevLayer { pub attn_norm: Buf, pub attn_hc: DevHc, pub ffn: Option<DevFfn>, pub kv: Option<DevKv> }

pub(super) struct NemoDev {
    pub n: usize,
    pub dims: AttnDims,
    /// Rows the working buffers hold; the decode token uses row 0, chunks grow them.
    pub cap: usize,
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
    /// The sparse attention's scratch: the block input through the query norm, the indexer projections, and the
    /// selection's scores and ids (the last two with the first cache growth).
    pub lnorm: Buf,
    pub iq: Buf,
    pub iw: Buf,
    pub sel_scores: Option<Buf>,
    pub sel_ids: Option<Buf>,
    /// Rows the K/V and indexer caches hold.
    pub kv_cap: usize,
    /// The largest the caches grow to: the configured context (`n_ctx`).
    pub kv_max: usize,
    pub logits: Buf,
    pub head_read: Buf,
    pub out_norm: Buf,
    pub layers: Vec<DevLayer>,
}

/// Dimensions the attention ops need.
#[derive(Clone, Copy)]
pub(super) struct AttnDims { pub nh: usize, pub hd: usize, pub id: usize, pub ih: usize }

fn be(d: &Dev) -> &dyn crate::backend::Backend { &*d.parts[0].be }

/// Allocate `bytes` on the first GPU, giving back expert slots first when VRAM is short (as `rows_on` does).
fn grow_alloc(d: &mut Dev, bytes: usize) -> Option<Buf> {
    match be(d).alloc(bytes) {
        Ok(b) => Some(b),
        Err(_) => { d.release(0, bytes); be(d).alloc(bytes).ok() }
    }
}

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

    /// Grow the working buffers (streams, block inputs, projections) to `nt` rows.
    pub fn grow(&mut self, d: &Dev, nt: usize) -> Option<()> {
        if nt <= self.cap { return Some(()); }
        let (n, AttnDims { nh, hd, id, ih }) = (self.n, self.dims);
        self.xs = zeros(d, nt * 3 * n)?;
        self.cur = zeros(d, nt * n)?;
        self.fin = zeros(d, nt * 2 * n)?;
        self.upd = zeros(d, nt * n)?;
        self.q = zeros(d, nt * nh * hd)?;
        self.k = zeros(d, nt * hd)?;
        self.v = zeros(d, nt * hd)?;
        self.ik = zeros(d, nt * id)?;
        self.att = zeros(d, nt * nh * hd)?;
        self.lnorm = zeros(d, nt * n)?;
        self.iq = zeros(d, nt * ih * id)?;
        self.iw = zeros(d, nt * ih)?;
        self.cap = nt;
        Some(())
    }

    /// Grow the K/V and indexer caches to hold `need` rows, keeping the device's first `rows` of them; the selection
    /// scratch is allocated with the first growth. The capacity overshoots `need` by a quarter (clamped to `kv_max`,
    /// so it never passes the configured context) to spare repeated reallocations. None unless a reallocation or the
    /// copy fails.
    pub fn grow_kv(&mut self, d: &mut Dev, need: usize, rows: usize) -> Option<()> {
        let cap = (need + 128 + need / 4).next_multiple_of(CTX).min(self.kv_max);
        if cap <= self.kv_cap { return Some(()); }
        let AttnDims { hd, id, .. } = self.dims;
        for l in &mut self.layers {
            let Some(kv) = &mut l.kv else { continue };
            let old = if rows > 0 {
                Some((be(d).get::<f32>(&kv.kc, 0, rows * hd).ok()?, be(d).get::<f32>(&kv.vc, 0, rows * hd).ok()?, be(d).get::<f32>(&kv.ic, 0, rows * id).ok()?))
            } else { None };
            kv.kc = grow_alloc(d, 4 * cap * hd)?;
            kv.vc = grow_alloc(d, 4 * cap * hd)?;
            kv.ic = grow_alloc(d, 4 * cap * id)?;
            if let Some((k, v, i)) = old { be(d).put(&k, &kv.kc, 0).ok()?; be(d).put(&v, &kv.vc, 0).ok()?; be(d).put(&i, &kv.ic, 0).ok()?; }
        }
        if self.sel_scores.is_none() {
            // A batch of `b` queries over `nk` keys scores into at most `b * nk <= 16M` floats for any `nk`.
            self.sel_scores = Some(grow_alloc(d, 4 * 16 * 1024 * 1024)?);
            self.sel_ids = Some(grow_alloc(d, 4 * 1024 * 2048)?);
        }
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        self.kv_cap = cap;
        Some(())
    }

    /// The embedding into all three streams.
    pub fn embed(&self, d: &Dev, emb: &[f32]) -> Option<()> {
        for s in 0..3 { be(d).put(emb, &self.xs, s * self.n).ok()?; }
        Some(())
    }

    /// The router input of layer `il` (the streams before its mixer) into `fin[n..]`.
    pub fn route_read(&self, d: &Dev, il: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        be(d).nemo_read(Self::a(&self.xs), Self::a(w), Self::a(norm), Self::a(&self.fin) + 4 * self.n as u64, self.n, 1, eps).ok()
    }

    /// The mixer's block input for `nt` rows, then the mixer into `upd`, then the stream write.
    fn mixer_io(&self, d: &Dev, il: usize, eps: f32, nt: usize, run: &dyn Fn() -> Option<()>) -> Option<()> {
        let l = &self.layers[il];
        be(d).nemo_read(Self::a(&self.xs), l.attn_hc.read(), Self::a(&l.attn_norm), Self::a(&self.cur), self.n, nt, eps).ok()?;
        run()?;
        be(d).nemo_write(Self::a(&self.xs), l.attn_hc.mix(), l.attn_hc.write(), Self::a(&self.upd), self.n, nt).ok()
    }

    /// Recurrent layer `il`, queued.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gdp(&self, d: &Dev, il: usize, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, dims: (usize, usize, usize, usize), eps: f32, dmin: Option<f32>) -> Option<()> {
        let (h, dk, dv, r) = dims;
        self.mixer_io(d, il, eps, 1, &|| d.nemo_gdp_dev(g, ms, o, Self::a(&self.cur), Self::a(&self.upd), self.n, h, dk, dv, r, eps, 1e-6, dmin))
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
        self.mixer_io(d, il, eps, 1, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            b.gemv(&ts[0], cur, Self::a(&self.q)).ok()?;
            b.gemv(&ts[1], cur, Self::a(&self.k)).ok()?;
            b.gemv(&ts[2], cur, Self::a(&self.v)).ok()?;
            b.gemv(&ts[3], cur, Self::a(&self.ik)).ok()?;
            b.nemo_kv(Self::a(&self.k), Self::a(&self.v), Self::a(&self.ik), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos, hd, id, 1, norm_eps).ok()?;
            b.nemo_attn(Self::a(&self.q), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&self.att), pos + 1, hd, nh, 1.0 / (hd as f32).sqrt()).ok()?;
            b.gemv(&ts[4], Self::a(&self.att), Self::a(&self.upd)).ok()
        })?;
        drop(owned);
        Some(())
    }

    /// Recurrent layer `il` on a chunk of `nt` tokens, queued: the block input, the six projections, the conv and the
    /// scan (the state stays on the device), the output projection into `upd`, then the stream write.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_gdp_chunk(&self, d: &Dev, il: usize, g: &NemoGdp, ms: [&Mat; 6], o: &Mat, nt: usize, dims: (usize, usize, usize, usize), eps: f32, dmin: Option<f32>) -> Option<()> {
        let (h, dk, dv, r) = dims;
        self.mixer_io(d, il, eps, nt, &|| d.nemo_gdp_chunk_dev(g, ms, o, Self::a(&self.cur), Self::a(&self.upd), self.n, nt, h, dk, dv, r, eps, dmin))
    }

    /// Attention layer `il` on a chunk of `nt` tokens at position `p0`, queued: the block input, the q/k/v/indexer-key
    /// projections, the cache rows `p0 .. p0 + nt`, the attention over them and the output projection into `upd`, then
    /// the stream write. Within CTX keys the attention is plain causal over the whole cache; beyond, the indexer's
    /// queries come from the query norm and the two indexer projections, and the device picks each query's top-2048
    /// keys in batches before attending to them. None unless the matrices are resident or the chunk is past `kv_max`.
    pub fn mix_attn_chunk(&self, d: &Dev, il: usize, ms: [&Mat; 7], norm_eps: f32, dims: AttnDims, p0: usize, nt: usize, eps: f32) -> Option<()> {
        let [q, k, v, o, idx_k, idx_q, idx_w] = ms;
        let sparse = p0 + nt > CTX;
        if !resident(d, &ms) || p0 + nt > self.kv_max { return None; }
        let p = &d.parts[0];
        let all = [*q, *k, *v, *idx_k, *idx_q, *idx_w, *o];
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let kv = self.layers[il].kv.as_ref()?;
        let AttnDims { nh, hd, id, ih } = dims;
        let scale = 1.0 / (hd as f32).sqrt();
        self.mixer_io(d, il, eps, nt, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            let proj = |m: usize, x: u64, xs: usize, y: u64, ys: usize| -> Option<()> {
                if nt <= 4 { b.gemvn(&ts[m], x, xs, y, ys, nt).ok()?; } else { b.gemm_dense(&ts[m], nt, x, xs, y, ys, 0).ok()?; }
                Some(())
            };
            proj(0, cur, self.n, Self::a(&self.q), nh * hd)?;
            proj(1, cur, self.n, Self::a(&self.k), hd)?;
            proj(2, cur, self.n, Self::a(&self.v), hd)?;
            proj(3, cur, self.n, Self::a(&self.ik), id)?;
            b.nemo_kv(Self::a(&self.k), Self::a(&self.v), Self::a(&self.ik), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), p0, hd, id, nt, norm_eps).ok()?;
            if sparse {
                b.vit_norm(cur, Self::a(&self.lnorm), Self::a(&kv.qnw), Self::a(&kv.qnb), nt, self.n, norm_eps).ok()?;
                proj(4, Self::a(&self.lnorm), self.n, Self::a(&self.iq), ih * id)?;
                proj(5, cur, self.n, Self::a(&self.iw), ih)?;
                let (scores, ids) = (Self::a(self.sel_scores.as_ref()?), Self::a(self.sel_ids.as_ref()?));
                let wscale = 1.0 / ((id * ih) as f32).sqrt();
                let bq = (16 * 1024 * 1024 / (p0 + nt)).min(1024);
                let prof = std::env::var_os("STRATA_NEMO_PROF_ATTN").is_some();
                let mut start = 0;
                while start < nt {
                    let (len, base) = (bq.min(nt - start), p0 + start);
                    b.nemo_select(Self::a(&self.iq) + (start * ih * id * 4) as u64, Self::a(&self.iw) + (start * ih * 4) as u64, Self::a(&kv.ic), scores, ids, len, base + len, wscale).ok()?;
                    if prof { let t = std::time::Instant::now(); self.drain(d)?; SELECT_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed); }
                    b.nemo_attend(Self::a(&self.q) + (start * nh * hd * 4) as u64, Self::a(&kv.kc), Self::a(&kv.vc), ids, Self::a(&self.att) + (start * nh * hd * 4) as u64, base, len, nh, scale).ok()?;
                    if prof { let t = std::time::Instant::now(); self.drain(d)?; ATTEND_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed); }
                    start += len;
                }
            } else {
                b.nemo_attn_chunk(Self::a(&self.q), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&self.att), p0, nt, nh, hd, scale).ok()?;
            }
            proj(6, Self::a(&self.att), nh * hd, Self::a(&self.upd), o.rows)
        })?;
        drop(owned);
        Some(())
    }

    /// The router input of layer `il` for a chunk into the second half of `fin`.
    pub fn route_read_chunk(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let Some(DevFfn { route: Some((w, norm)), .. }) = &self.layers[il].ffn else { return Some(()) };
        be(d).nemo_read(Self::a(&self.xs), Self::a(w), Self::a(norm), Self::a(&self.fin) + 4 * (nt * self.n) as u64, self.n, nt, eps).ok()
    }

    /// The FFN's block input of layer `il` for a chunk into the first half of `fin`, queued without a readback.
    pub fn ffn_read_chunk(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, nt, eps).ok()
    }

    /// Sync the stream with a minimal readback: everything queued before it has run. Attribution only — the fused
    /// projection's readback would otherwise include the drain of the attention, recurrent and read ops.
    pub fn drain(&self, d: &Dev) -> Option<()> {
        be(d).get::<f32>(&self.fin, 0, 4).ok().map(|_| ())
    }

    /// The FFN's block input and router input of layer `il` for a chunk, read back in one trip.
    pub fn ffn_in_chunk(&self, d: &Dev, il: usize, nt: usize, eps: f32) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, nt, eps).ok()?;
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        let n = self.n;
        let mut v = be(d).get::<f32>(&self.fin, 0, if f.route.is_some() { 2 * nt * n } else { nt * n }).ok()?;
        let routed = f.route.is_some().then(|| v.split_off(nt * n));
        Some((v, routed))
    }

    /// The FFN's output of layer `il` (`nt` rows of `n` floats) goes up and into the streams (queued).
    pub fn ffn_out_chunk(&self, d: &Dev, il: usize, upd: &[f32], nt: usize) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).put(upd, &self.upd, 0).ok()?;
        be(d).nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n, nt).ok()
    }

    /// The FFN's block input and router input of layer `il`, read back in one trip.
    pub fn ffn_in(&self, d: &Dev, il: usize, eps: f32) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, 1, eps).ok()?;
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
        be(d).nemo_write(Self::a(&self.xs), f.hc.mix(), f.hc.write(), Self::a(&self.upd), self.n, 1).ok()
    }

    /// The three streams (check runs).
    pub fn streams(&self, d: &Dev) -> Option<Vec<f32>> { be(d).get::<f32>(&self.xs, 0, 3 * self.n).ok() }

    /// The head: the streams of row `row` weighted and normed, then the output projection; the logits come back.
    pub fn head(&self, d: &Dev, out_w: &Mat, eps: f32, row: usize) -> Option<Vec<f32>> {
        if !resident(d, &[out_w]) { return None; }
        let p = &d.parts[0];
        let (owned, ts) = d.tensors(p, &[&[*out_w][..]])?;
        p.be.nemo_read(Self::a(&self.xs) + 12 * (row * self.n) as u64, Self::a(&self.head_read), Self::a(&self.out_norm), Self::a(&self.cur), self.n, 1, eps).ok()?;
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
