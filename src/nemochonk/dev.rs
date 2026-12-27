//! NemoChonk decode with the residual streams on the GPU: one token at a time, the layers' mixers (recurrent and
//! attention) chained on the device without a readback. The host steps in once a layer, for the FFN: the block input and
//! the router input come back in one readback, the host runs the FFN (`moe` or `dense`), and its output goes back up
//! with the stream write queued behind it.
//! Attention runs plain over the cache within `CTX` keys, the model's indexer `top_k`; a token beyond grows the caches
//! to at most the configured context (`kv_max`) and lets the device select the top-2048 keys of the cache for it.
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

/// `nw`, `nb`: the indexer keys' norm; `qw`, `qb`: the indexer queries' norm.
pub(super) struct DevKv { pub kc: Buf, pub vc: Buf, pub ic: Buf, pub nw: Buf, pub nb: Buf, pub qw: Buf, pub qb: Buf }

/// `route`: the router's stream read weights and norm; `rnorm`: the norm of the routed sums (MoE layers).
/// `bias`: the router's selection bias (MoE layers).
pub(super) struct DevFfn { pub norm: Buf, pub hc: DevHc, pub route: Option<(Buf, Buf)>, pub rnorm: Option<Buf>, pub bias: Option<Buf> }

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
    /// The selection's scratch: the block input through the query norm, the indexer projections, and the scores and
    /// ids of the top-2048 pick (the last two with the first cache growth).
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

pub(super) fn upload(d: &Dev, v: &[f32]) -> Option<Buf> {
    d.small_f32(v)
}

pub(super) fn zeros(d: &Dev, n: usize) -> Option<Buf> {
    if 4 * n > 1 << 20 { crate::deepseek::mat::dev::big_alloc(be(d), 4 * n).ok() } else { d.small_f32(&vec![0f32; n]) }
}

/// Allocate `bytes` on the first GPU, giving back expert slots first when VRAM is short (as `rows_on` does).
fn grow_alloc(d: &mut Dev, bytes: usize) -> Option<Buf> {
    match be(d).alloc(bytes) {
        Ok(b) => Some(b),
        Err(_) => { d.release(0, bytes); be(d).alloc(bytes).ok() }
    }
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

    /// Attention layer `il` at position `pos >= CTX`, queued: like `mix_attn`, but the indexer scores the cache and
    /// picks the top-2048 keys for the query, and the attention runs over those. The caches must hold row `pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn mix_attn_sel(&self, d: &Dev, il: usize, ms: [&Mat; 7], norm_eps: f32, dims: AttnDims, pos: usize, eps: f32) -> Option<()> {
        let [q, k, v, o, idx_k, idx_q, idx_w] = ms;
        if !resident(d, &ms) || pos + 1 > self.kv_max { return None; }
        let p = &d.parts[0];
        let all = [*q, *k, *v, *idx_k, *idx_q, *idx_w, *o];
        let (owned, ts) = d.tensors(p, &[&all[..]])?;
        let kv = self.layers[il].kv.as_ref()?;
        let AttnDims { nh, hd, id, ih } = dims;
        let scale = 1.0 / (hd as f32).sqrt();
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        self.mixer_io(d, il, eps, &|| {
            let (cur, b) = (Self::a(&self.cur), &*p.be);
            b.gemv(&ts[0], cur, Self::a(&self.q)).ok()?;
            b.gemv(&ts[1], cur, Self::a(&self.k)).ok()?;
            b.gemv(&ts[2], cur, Self::a(&self.v)).ok()?;
            b.gemv(&ts[3], cur, Self::a(&self.ik)).ok()?;
            b.nemo_kv(Self::a(&self.k), Self::a(&self.v), Self::a(&self.ik), Self::a(&kv.nw), Self::a(&kv.nb), Self::a(&kv.kc), Self::a(&kv.vc), Self::a(&kv.ic), pos, hd, id, norm_eps).ok()?;
            b.vit_norm(cur, Self::a(&self.lnorm), Self::a(&kv.qw), Self::a(&kv.qb), 1, self.n, norm_eps).ok()?;
            b.gemv(&ts[4], Self::a(&self.lnorm), Self::a(&self.iq)).ok()?;
            b.gemv(&ts[5], cur, Self::a(&self.iw)).ok()?;
            let (scores, ids) = (Self::a(self.sel_scores.as_ref()?), Self::a(self.sel_ids.as_ref()?));
            let prof = std::env::var_os("STRATA_NEMO_PROF_ATTN").is_some();
            b.nemo_select(Self::a(&self.iq), Self::a(&self.iw), Self::a(&kv.ic), scores, ids, 1, pos + 1, wscale).ok()?;
            if prof { let t = std::time::Instant::now(); self.drain(d)?; SELECT_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed); }
            b.nemo_attend(Self::a(&self.q), Self::a(&kv.kc), Self::a(&kv.vc), ids, Self::a(&self.att), pos, 1, nh, scale).ok()?;
            if prof { let t = std::time::Instant::now(); self.drain(d)?; ATTEND_NS.fetch_add(t.elapsed().as_nanos() as u64, Relaxed); }
            b.gemv(&ts[6], Self::a(&self.att), Self::a(&self.upd)).ok()
        })?;
        drop(owned);
        Some(())
    }

    /// Sync the stream with a minimal readback: everything queued before it has run. Attribution only — the fused
    /// projection's readback would otherwise include the drain of the attention.
    pub fn drain(&self, d: &Dev) -> Option<()> {
        be(d).get::<f32>(&self.fin, 0, 4).ok().map(|_| ())
    }

    /// The FFN's block input and router input of layer `il`, read back in one trip.
    pub fn ffn_in(&self, d: &Dev, il: usize, eps: f32) -> Option<(Vec<f32>, Option<Vec<f32>>)> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_read(Self::a(&self.xs), f.hc.read(), Self::a(&f.norm), Self::a(&self.fin), self.n, eps).ok()?;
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
    pub fn head(&self, d: &Dev, out_w: &Mat, eps: f32) -> Option<Vec<f32>> { self.head_at(d, out_w, Self::a(&self.xs), eps) }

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

    /// Grow the K/V and indexer caches to hold `need` rows, keeping the device's first `rows` of them; the selection
    /// scratch is allocated with the first growth. The capacity overshoots `need` by a quarter (clamped to `kv_max`,
    /// so it never passes the configured context) to spare repeated reallocations. None unless a reallocation or the
    /// copy fails.
    pub fn grow_kv(&mut self, d: &mut Dev, need: usize, rows: usize, dims: AttnDims) -> Option<()> {
        let cap = (need + 128 + need / 4).next_multiple_of(CTX).min(self.kv_max);
        if cap <= self.kv_cap { return Some(()); }
        let AttnDims { hd, id, .. } = dims;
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
            // One query over `nk <= kv_max` keys scores into `nk` floats and picks 2048 ids.
            self.sel_scores = Some(grow_alloc(d, 4 * self.kv_max)?);
            self.sel_ids = Some(grow_alloc(d, 4 * 2048)?);
        }
        crate::deepseek::mat::TRIPS.fetch_add(1, Relaxed);
        self.kv_cap = cap;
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

impl ChunkDev {
    /// The VRAM `new` takes for `cap` tokens.
    pub fn bytes(n: usize, ne: usize, nl: usize, k: usize, cap: usize) -> usize { 4 * cap * (7 * n + ne + 2 * nl + 2 * k) }

    #[allow(clippy::too_many_arguments)]
    pub fn new(d: &Dev, n: usize, ne: usize, nl: usize, k: usize, cap: usize, att: Buf) -> Option<Self> {
        let host = be(d).alloc_host_mapped(8 * k * cap).ok().flatten().map(|(b, p)| (b, p as usize));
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

    /// The FFN's output `c.upd` into the streams.
    pub fn chunk_ffn_out(&self, d: &Dev, c: &ChunkDev, il: usize, nt: usize) -> Option<()> {
        let f = self.layers[il].ffn.as_ref()?;
        be(d).nemo_write_rows(c.xs.addr(), f.hc.mix(), f.hc.write(), c.upd.addr(), self.n, nt).ok()
    }
}
