//! Muse Glimmer with every layer on the GPU (one GPU or several, each layer whole on one GPU): one upload of the
//! embeddings, layers queued without a readback within a GPU, one host bounce when crossing a GPU boundary, and one
//! readback of the logits. Used when every layer's matrices are resident on a single GPU and every used backend has
//! the kernels; otherwise `forward` runs the attention on the CPU.
//!
//! K/V caches, 1 KB a position and layer at f16. A sliding-window layer keeps a fixed number of rows. A global layer
//! reads its whole history every token, so its cache grows with the conversation: in VRAM while there is room, then,
//! layer by layer, in pinned host memory the kernels read over PCIe. Keeping only the newest rows of such a layer in
//! VRAM would save nothing: the bytes read over PCIe are the bytes that do not fit, whichever layers they belong to.
use crate::backend::{ATT_SPLITS, Backend, Buf};
use crate::deepseek::mat::{Mat, dev::{Dev, STAGED}};
use super::forward::MuseConfig;

/// Rows a global layer's cache starts with.
const ROWS0: usize = 1024;

pub(super) struct LayerRef<'m, 'a> {
    /// q, k, v, gate, output, FFN gate, up, down.
    pub ms: [&'m Mat<'a>; 8],
    /// Attention, Q, K, post-attention, FFN and post-FFN norms.
    pub norms: [&'m [f32]; 6],
}

struct Kv { k: Buf, v: Buf, rows: usize, host: bool, window: bool }

impl Kv {
    fn bytes(&self) -> usize { self.k.len() + self.v.len() }
}

/// VRAM the global layers' caches take: what `STRATA_MUSE_KV_MB` caps. The window caches have a fixed size.
fn global_vram<'k>(kv: impl Iterator<Item = &'k Kv>) -> usize { kv.filter(|c| !c.host && !c.window).map(Kv::bytes).sum() }

pub(super) struct MuseDev {
    norms: Vec<[Buf; 6]>,
    out_norm: Buf,
    /// GPU part index owning each layer (all 8 matrices + norms + KV cache).
    layer_part: Vec<usize>,
    /// GPU part index owning `out_w`, `out_norm`, and `logits`.
    out_part: usize,
    kv: Vec<Kv>,
    /// Position of row 0 of the sliding-window caches.
    base: usize,
    /// Per-part first cache row of the chunk, `[row, 0]` a token: the global layers' `STEPS` pairs, then the window layers'.
    steps: Vec<Option<Buf>>,
    /// Per-part attention split partials.
    part: Vec<Option<Buf>>,
    /// Four rows of logits on `out_part`.
    logits: Buf,
    /// Bytes of a K and of a V row.
    row: (usize, usize),
    /// Bytes of global K/V that may sit in VRAM (`STRATA_MUSE_KV_MB`).
    vram_max: usize,
    /// The caches of a second conversation and its `base` (`open_second`).
    other: Option<(Vec<Kv>, usize)>,
}

const STEPS: usize = 64;

/// Rows of a sliding-window cache: the window moves to the front once per `window` tokens, never onto itself. A verify
/// batch may be longer than a small `chunk`.
fn window_rows(window: usize, chunk: usize) -> usize { 2 * window + chunk.max(STEPS) }

/// The size a global cache of `rows` grows to for `need` rows: half as much again, within the context limit.
fn grown(rows: usize, need: usize, ctx: usize) -> usize {
    (rows + rows / 2).max(need).next_multiple_of(ROWS0).min(ctx.max(need))
}

/// Floats of the scratch sections for `nt` tokens: x, normed x (then a layer's output), q, gate, attention, k, v, FFN
/// gate, up.
fn sections(cfg: &MuseConfig, nt: usize) -> [usize; 9] {
    let (n, qw, kvw) = (cfg.n_embd, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim);
    [n, n, qw, qw, qw, kvw, kvw, cfg.n_ff, cfg.n_ff].map(|w| w * nt)
}

/// Bytes of scratch a chunk of `nt` tokens takes.
pub(super) fn scratch_bytes(cfg: &MuseConfig, nt: usize) -> usize {
    sections(cfg, nt).iter().map(|n| (4 * n).next_multiple_of(16)).sum()
}

/// Return the single non-staged GPU part holding every matrix in `ms`, or `None` if any matrix is missing/staged or split.
fn layer_home(d: &Dev, ms: &[&Mat; 8]) -> Option<usize> {
    let p = d.part_of(ms[0])?;
    if ms.iter().all(|m| m.gpu != Some(STAGED) && d.part_of(m) == Some(p)) { Some(p) } else { None }
}

impl MuseDev {
    /// None: not every layer is whole on a resident GPU, or a used backend lacks the kernels.
    pub fn new(d: &Dev, cfg: &MuseConfig, layers: &[LayerRef], out_w: &Mat, out_norm: &[f32], chunk: usize) -> Option<Self> {
        if std::env::var("STRATA_MUSE_DEV").is_ok_and(|v| v == "0") { return None; }
        if cfg.head_dim != 128 {
            crate::say!("Muse Glimmer GPU attention disabled: head_dim {} != 128", cfg.head_dim);
            return None;
        }
        if out_w.gpu == Some(STAGED) {
            crate::say!("Muse Glimmer GPU attention disabled: output.weight is staged");
            return None;
        }
        let Some(out_part) = d.part_of(out_w) else {
            crate::say!("Muse Glimmer GPU attention disabled: output.weight is not in VRAM");
            return None;
        };
        let mut layer_part = Vec::with_capacity(layers.len());
        for (il, l) in layers.iter().enumerate() {
            let Some(p) = layer_home(d, &l.ms) else {
                crate::say!("Muse Glimmer GPU attention disabled: layer {il} is not whole in VRAM on one GPU");
                return None;
            };
            layer_part.push(p);
        }
        let n_parts = d.parts.len();
        let mut layer_used = vec![false; n_parts];
        for &p in &layer_part { layer_used[p] = true; }
        for (p, &u) in layer_used.iter().enumerate() {
            if u && !d.parts[p].be.has_rope_pairs() {
                crate::say!("Muse Glimmer GPU attention disabled: part {p} lacks rms_norm_rope_pairs");
                return None;
            }
        }
        let kvw = cfg.n_head_kv * cfg.head_dim;
        let row_of = |p: usize| {
            let be = &*d.parts[p].be;
            (2 * be.kv_words(kvw, cfg.head_dim), 2 * be.kv_words_v(kvw, cfg.head_dim))
        };
        let row = row_of(layer_part.first().copied().unwrap_or(out_part));
        for (p, &u) in layer_used.iter().enumerate() {
            if u && row_of(p) != row {
                crate::say!("Muse Glimmer GPU attention disabled: part {p} KV row size differs");
                return None;
            }
        }
        let mut norms = Vec::with_capacity(layers.len());
        for (il, l) in layers.iter().enumerate() {
            let p = layer_part[il];
            let Some(v) = l.norms.iter().map(|w| d.small_f32_on(p, w)).collect::<Option<Vec<Buf>>>() else {
                crate::say!("Muse Glimmer GPU attention disabled: failed to upload norms for layer {il} on part {p}");
                return None;
            };
            norms.push(v.try_into().ok()?);
        }
        let vram_max = std::env::var("STRATA_MUSE_KV_MB").ok().and_then(|v| v.parse::<usize>().ok()).map_or(usize::MAX, |m| m << 20);
        let mut steps = vec![None; n_parts];
        let mut part = vec![None; n_parts];
        for (p, &u) in layer_used.iter().enumerate() {
            if !u { continue; }
            let be = &*d.parts[p].be;
            steps[p] = Some(be.zeros::<i32>(4 * STEPS).ok()?);
            part[p] = Some(be.zeros::<f32>(4 * cfg.n_head * ATT_SPLITS * (cfg.head_dim + 2)).ok()?);
        }
        let out_be = &*d.parts[out_part].be;
        let mut me = Self {
            norms, out_norm: d.small_f32_on(out_part, out_norm)?, layer_part, out_part, kv: vec![], base: 0,
            steps, part,
            logits: out_be.zeros::<f32>(4 * out_w.rows).ok()?,
            row, vram_max, other: None,
        };
        // The window layers first: their size is fixed, and every token reads them whole.
        for pass in [true, false] {
            for il in 0..cfg.n_layer {
                if pass { me.kv.push(Kv { k: Buf::new(0, 0, ()), v: Buf::new(0, 0, ()), rows: 0, host: false, window: true }); }
                if cfg.swa[il] == pass {
                    let p = me.layer_part[il];
                    let be = &*d.parts[p].be;
                    match me.cache(be, if pass { window_rows(cfg.window, chunk) } else { ROWS0 }, pass, 0) {
                        Ok(c) => me.kv[il] = c,
                        Err(e) => {
                            crate::say!("Muse Glimmer GPU attention disabled: KV alloc failed for layer {il} on part {p}: {e:#}");
                            return None;
                        }
                    }
                }
            }
        }
        // The backend allocates its GEMM and GEMV scratch on first use. Do that now: a drafter loaded next may leave no
        // room for it, and a prompt chunk that fails half way cannot move to the CPU.
        for nt in [chunk, 1] {
            let x = vec![0f32; nt * cfg.n_embd];
            if let Err(e) = me.forward(d, cfg, layers, out_w, &x, 0, None, nt, false, nt - 1..nt, &[], |_| {}) {
                crate::say!("Muse Glimmer on the GPU: {e:#}");
                return None;
            }
        }
        Some(me)
    }

    /// Short human-readable summary of layer placement across GPU parts and initial KV usage.
    pub fn summary(&self) -> String {
        let mut counts = vec![0usize; self.steps.len()];
        for &p in &self.layer_part { counts[p] += 1; }
        let parts: Vec<String> = counts.iter().enumerate().filter(|&(_, &c)| c > 0).map(|(p, c)| format!("part {p}: {c} layers")).collect();
        let (_, vram_mb, host_mb) = self.placement();
        format!("{}, out part {}, KV {} MiB VRAM / {} MiB host", parts.join(", "), self.out_part, vram_mb, host_mb)
    }
    /// Caches for a second conversation. False: no room in VRAM for its sliding-window layers.
    pub fn open_second(&mut self, d: &Dev, cfg: &MuseConfig) -> bool {
        let mut kv: Vec<Kv> = self.kv.iter().map(|c| Kv { k: Buf::new(0, 0, ()), v: Buf::new(0, 0, ()), rows: 0, host: false, window: c.window }).collect();
        for pass in [true, false] {
            for il in (0..kv.len()).filter(|&il| cfg.swa[il] == pass) {
                let be = &*d.parts[self.layer_part[il]].be;
                let c = if pass { self.cache_vram(be, self.kv[il].rows, true, 0) } else { self.cache(be, ROWS0, false, 0).ok() };
                let Some(c) = c else { return false };
                kv[il] = c;
            }
        }
        self.other = Some((kv, 0));
        true
    }

    /// The second conversation's caches become the ones at work, and the other way round.
    pub fn swap(&mut self) {
        if let Some((kv, base)) = &mut self.other { std::mem::swap(kv, &mut self.kv); std::mem::swap(base, &mut self.base); }
    }

    /// The caches of both conversations.
    fn caches(&self) -> impl Iterator<Item = &Kv> { self.kv.iter().chain(self.other.iter().flat_map(|o| &o.0)) }

    /// Position of row 0 of the sliding-window caches.
    pub fn swa_base(&self) -> usize { self.base }

    /// What `write` is to fill: sliding-window caches whose row 0 is position `base`.
    pub fn set_swa_base(&mut self, base: usize) { self.base = base; }

    /// Whether the sliding-window caches give up rows for `nt` more after position `p0`.
    pub fn shifts(&self, p0: usize, nt: usize) -> bool { self.kv.iter().any(|c| c.window && p0 - self.base + nt > c.rows) }

    /// K and V of layer `il` at positions `from..to`.
    pub fn read(&self, d: &Dev, cfg: &MuseConfig, il: usize, from: usize, to: usize) -> anyhow::Result<(Vec<u8>, Vec<u8>)> {
        let (be, (rk, rv), c) = (&*d.parts[self.layer_part[il]].be, self.row, &self.kv[il]);
        let (at, n) = (from - if cfg.swa[il] { self.base } else { 0 }, to - from);
        let (mut k, mut v) = (vec![0u8; n * rk], vec![0u8; n * rv]);
        be.dtoh(&c.k, at * rk, &mut k)?;
        be.dtoh(&c.v, at * rv, &mut v)?;
        Ok((k, v))
    }

    /// Puts what `read` gave for positions from `from` on back, up to position `to`. A global layer must get all its rows.
    #[allow(clippy::too_many_arguments)]
    pub fn write(&mut self, d: &Dev, cfg: &MuseConfig, il: usize, from: usize, to: usize, k: &[u8], v: &[u8]) -> anyhow::Result<()> {
        let (be, (rk, rv)) = (&*d.parts[self.layer_part[il]].be, self.row);
        if !cfg.swa[il] { self.grow(be, cfg, il, to, 0)?; }
        let (at, n, c) = (from - if cfg.swa[il] { self.base } else { 0 }, to - from, &self.kv[il]);
        be.htod(&k[..n * rk], &c.k, at * rk)?;
        be.htod(&v[..n * rv], &c.v, at * rv)?;
        be.sync()
    }

    /// An empty cache of `rows` in VRAM, else in host memory. A global one counts against `vram_max`, less the `freed`
    /// bytes it replaces.
    fn cache(&self, be: &dyn Backend, rows: usize, window: bool, freed: usize) -> anyhow::Result<Kv> {
        if let Some(c) = self.cache_vram(be, rows, window, freed) { return Ok(c); }
        Ok(Kv { k: be.alloc_host_gpu_reads(rows * self.row.0)?, v: be.alloc_host_gpu_reads(rows * self.row.1)?, rows, host: true, window })
    }

    /// None: over the cap, or no room.
    fn cache_vram(&self, be: &dyn Backend, rows: usize, window: bool, freed: usize) -> Option<Kv> {
        let (bk, bv) = (rows * self.row.0, rows * self.row.1);
        if !window && global_vram(self.caches()).saturating_sub(freed) + bk + bv > self.vram_max { return None; }
        Some(Kv { k: be.alloc(bk).ok()?, v: be.alloc(bv).ok()?, rows, host: false, window })
    }

    fn vram_bytes(&self) -> usize { self.caches().filter(|c| !c.host).map(Kv::bytes).sum() }

    /// Layers whose cache is in host memory, and the MiB of K/V in VRAM and on the host.
    pub fn placement(&self) -> (usize, usize, usize) {
        let host: usize = self.caches().filter(|c| c.host).map(Kv::bytes).sum();
        (self.caches().filter(|c| c.host).count(), self.vram_bytes() >> 20, host >> 20)
    }

    /// Forget the conversation. Global caches in host memory are dropped, so the next one starts in VRAM.
    pub fn reset(&mut self, d: &Dev, cfg: &MuseConfig) {
        self.base = 0;
        for il in 0..self.kv.len() {
            if cfg.swa[il] || !self.kv[il].host { continue; }
            let be = &*d.parts[self.layer_part[il]].be;
            if let Ok(c) = self.cache(be, ROWS0, false, 0) { self.kv[il] = c; }
        }
    }

    /// Move the first `n` rows of layer `il` to `new` and free the old cache.
    fn replace(&mut self, be: &dyn Backend, il: usize, new: Kv, n: usize) -> anyhow::Result<()> {
        let (rk, rv) = self.row;
        let c = &self.kv[il];
        if n > 0 {
            be.dtod(&c.k, 0, &new.k, 0, n * rk)?;
            be.dtod(&c.v, 0, &new.v, 0, n * rv)?;
            be.sync()?;
        }
        self.kv[il] = new;
        Ok(())
    }

    /// Room for `need` rows in the cache of global layer `il`, whose first `n` rows stay.
    fn grow(&mut self, be: &dyn Backend, cfg: &MuseConfig, il: usize, need: usize, n: usize) -> anyhow::Result<()> {
        let c = &self.kv[il];
        if need <= c.rows { return Ok(()); }
        let was_vram = !c.host;
        let new = self.cache(be, grown(c.rows, need, cfg.n_ctx), false, if was_vram { c.bytes() } else { 0 })?;
        self.replace(be, il, new, n)?;
        // The old and the new cache may not fit side by side where the new one alone does: the old one is gone now.
        if was_vram && self.kv[il].host && let Some(new) = self.cache_vram(be, self.kv[il].rows, false, 0) {
            self.replace(be, il, new, n)?;
        }
        Ok(())
    }

    /// Room for `nt` more rows after position `p0` in every cache.
    fn make_room(&mut self, d: &Dev, cfg: &MuseConfig, p0: usize, nt: usize) -> anyhow::Result<()> {
        let (rk, rv) = self.row;
        if self.shifts(p0, nt) {
            let from = p0 - cfg.window;
            for il in (0..cfg.n_layer).filter(|&i| cfg.swa[i]) {
                let be = &*d.parts[self.layer_part[il]].be;
                let c = &self.kv[il];
                be.dtod(&c.k, (from - self.base) * rk, &c.k, 0, cfg.window * rk)?;
                be.dtod(&c.v, (from - self.base) * rv, &c.v, 0, cfg.window * rv)?;
            }
            self.base = from;
        }
        let before = self.placement().0;
        for il in (0..cfg.n_layer).filter(|&i| !cfg.swa[i]) {
            self.grow(&*d.parts[self.layer_part[il]].be, cfg, il, p0 + nt, p0)?;
        }
        let (host, vram_mb, host_mb) = self.placement();
        if host > before { crate::say!("K/V: {vram_mb} MiB in VRAM, {host_mb} MiB of {host} global layers in host memory"); }
        Ok(())
    }

    /// Run `x` (`nt` embedding rows at positions `p0` on). Returns the head's output for `rows` of them, before
    /// the logit scale and softcap. `verify`: every row through the decode kernels, four at a time. `captured` gets the
    /// output rows of each layer in `capture`, in layer order. `second`: `x` is a token of this conversation and then one of the other
    /// (`open_second`), which is at that position.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(&mut self, d: &Dev, cfg: &MuseConfig, layers: &[LayerRef], out_w: &Mat, x: &[f32], p0: usize, second: Option<usize>, nt: usize,
                   verify: bool, rows: std::ops::Range<usize>, capture: &[usize], mut captured: impl FnMut(Vec<f32>)) -> anyhow::Result<Vec<f32>> {
        use anyhow::Context;
        let mut talks = vec![(p0, 0)];
        let each = if second.is_some() { 1 } else { nt };
        self.make_room(d, cfg, p0, each)?;
        talks[0].1 = self.base;
        if let Some(p1) = second {
            self.swap();
            let room = self.make_room(d, cfg, p1, 1);
            talks.push((p1, self.base));
            self.swap();
            room?;
        }
        let (n, nh, nkv, hd) = (cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let (qw, kvw) = (nh * hd, nkv * hd);
        let decode = verify || nt <= 4;
        anyhow::ensure!(!decode || nt <= STEPS, "a verify batch of {nt} tokens (at most {STEPS})");
        let sizes = sections(cfg, nt).map(|n| 4 * n);
        let row_of = |start: usize| (0..each.min(STEPS)).flat_map(move |t| [(start + t) as i32, 0]);
        let mut steps_data: Vec<i32> = talks.iter().flat_map(|&(p, _)| row_of(p)).collect();
        steps_data.resize(2 * STEPS, 0);
        steps_data.extend(talks.iter().flat_map(|&(p, base)| row_of(p - base)));
        for (p, sb) in self.steps.iter().enumerate() {
            if let Some(sb) = sb { d.parts[p].be.put(&steps_data, sb, 0)?; }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let mut cur_p: Option<usize> = None;
        let mut cur_scr: Option<(Buf, [u64; 9])> = None;
        for (il, l) in layers.iter().enumerate() {
            let p = self.layer_part[il];
            if cur_p != Some(p) {
                let (nb, no) = d.scratch_on(p, &sizes).context("no VRAM for the prompt scratch")?;
                let addrs: [u64; 9] = std::array::from_fn(|i| nb.addr() + no[i] as u64);
                if let (Some(prev_p), Some((prev_b, _))) = (cur_p, cur_scr.as_ref()) {
                    let h: Vec<f32> = d.parts[prev_p].be.get(prev_b, 0, nt * n)?;
                    d.parts[p].be.put(&h, &nb, 0)?;
                } else {
                    d.parts[p].be.put(x, &nb, 0)?;
                }
                cur_p = Some(p);
                cur_scr = Some((nb, addrs));
            }
            let be = &*d.parts[p].be;
            let (ref b, [xa, na, qa, ga, aa, ka, va, fa, ua]) = *cur_scr.as_ref().unwrap();
            let steps_buf = self.steps[p].as_ref().context("missing steps buffer")?;
            let part_buf = self.part[p].as_ref().context("missing attention partials buffer")?;
            let mv = |m: &Mat, x: u64, y: u64, nt: usize| -> anyhow::Result<()> {
                let w = d.tensor(m.gpu.context("a matrix left the GPU")?);
                if !decode { return be.gemm_dense(w, nt, x, m.cols, y, m.rows, 0); }
                for t in (0..nt).step_by(4) {
                    be.gemvn(w, x + (4 * t * m.cols) as u64, m.cols, y + (4 * t * m.rows) as u64, m.rows, (nt - t).min(4))?;
                }
                Ok(())
            };
            let [wq, wk, wv, wg, wo, fg, fu, fd] = l.ms;
            let w: [u64; 6] = std::array::from_fn(|i| self.norms[il][i].addr());
            be.rms_norm(xa, n, w[0], na, n, n, nt, cfg.eps)?;
            mv(wq, na, qa, nt)?;
            mv(wk, na, ka, nt)?;
            mv(wv, na, va, nt)?;
            mv(wg, na, ga, nt)?;
            let base = if cfg.rope[il] { cfg.rope_base } else { 0.0 };
            let win = if cfg.swa[il] { cfg.window } else { 0 };
            for (s, &(p0, _)) in talks.iter().enumerate() {
                let kv = match &self.other { Some(o) if s == 1 => &o.0[il], _ => &self.kv[il] };
                let (kc, vc) = (kv.k.addr(), kv.v.addr());
                let (qa, aa, ka, va) = (qa + (4 * s * qw) as u64, aa + (4 * s * qw) as u64, ka + (4 * s * kvw) as u64, va + (4 * s * kvw) as u64);
                be.rms_norm_rope_pairs(qa, w[1], hd, each * nh, nh, cfg.eps, p0, base)?;
                be.rms_norm_rope_pairs(ka, w[2], hd, each * nkv, nkv, cfg.eps, p0, base)?;
                let step = steps_buf.addr() + 8 * s as u64 + if cfg.swa[il] { 8 * STEPS as u64 } else { 0 };
                be.kv_store(ka, va, kc, vc, kvw, each, step, hd)?;
                if decode {
                    for t in (0..each).step_by(4) {
                        let at = (4 * t * qw) as u64;
                        be.attn_decode_gq(qa + at, kc, vc, 0, aa + at, part_buf.addr(), step + 8 * t as u64, nh, nkv, hd, scale,
                            crate::backend::att_gqa_min(), (each - t).min(4), 0, win)?;
                    }
                } else {
                    be.attn_prefill_m(qa, kc, vc, 0, aa, step, nt, nh, nkv, hd, scale, 0, 0, 0, win)?;
                }
            }
            be.sigmoid_mul(aa, ga, nt * qw)?;
            mv(wo, aa, na, nt)?;
            be.rms_norm(na, n, w[3], na, n, n, nt, cfg.post_eps)?;
            be.add(xa, na, nt * n)?;
            be.rms_norm(xa, n, w[4], na, n, n, nt, cfg.eps)?;
            mv(fg, na, fa, nt)?;
            mv(fu, na, ua, nt)?;
            be.swiglu(fa, ua, nt * cfg.n_ff)?;
            mv(fd, fa, na, nt)?;
            be.rms_norm(na, n, w[5], na, n, n, nt, cfg.post_eps)?;
            be.add(xa, na, nt * n)?;
            if capture.contains(&il) { captured(be.get(b, 0, nt * n)?); }
        }
        if rows.is_empty() {
            if let Some(p) = cur_p { d.parts[p].be.sync()?; }
            return Ok(vec![]);
        }
        let op = self.out_part;
        if cur_p != Some(op) {
            let (nb, no) = d.scratch_on(op, &sizes).context("no VRAM for the head scratch")?;
            let addrs: [u64; 9] = std::array::from_fn(|i| nb.addr() + no[i] as u64);
            if let (Some(prev_p), Some((prev_b, _))) = (cur_p, cur_scr.as_ref()) {
                let h: Vec<f32> = d.parts[prev_p].be.get(prev_b, rows.start * n, rows.len() * n)?;
                d.parts[op].be.put(&h, &nb, rows.start * n)?;
            } else {
                d.parts[op].be.put(&x[rows.start * n..rows.end * n], &nb, rows.start * n)?;
            }
            cur_scr = Some((nb, addrs));
        }
        let out_be = &*d.parts[op].be;
        let (_, [xa, na, ..]) = *cur_scr.as_ref().unwrap();
        // The head, as many rows at a time as the FFN sections hold.
        let mut out = Vec::with_capacity(rows.len() * out_w.rows);
        out_be.rms_norm(xa + (4 * rows.start * n) as u64, n, self.out_norm.addr(), na, n, n, rows.len(), cfg.eps)?;
        for t in (0..rows.len()).step_by(4) {
            let k = (rows.len() - t).min(4);
            out_be.gemvn(d.tensor(out_w.gpu.context("the head left the GPU")?), na + (4 * t * n) as u64, n, self.logits.addr(), out_w.rows, k)?;
            out.extend(out_be.get::<f32>(&self.logits, 0, k * out_w.rows)?);
        }
        Ok(out)
    }
    #[cfg(test)]
    pub(super) fn debug_cache_state(&self) -> (usize, Vec<usize>) {
        (self.base, self.kv.iter().map(|c| c.rows).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn caches_grow_by_half_within_the_context() {
        assert_eq!(grown(1024, 1025, 8192), 2048);
        assert_eq!(grown(4096, 4097, 1 << 20), 6144);
        assert_eq!(grown(6144, 6145, 8192), 8192);
        assert_eq!(grown(1024, 5000, 1 << 20), 5120);
        // Past the limit the rows are still there: the caller enforces the context.
        assert_eq!(grown(8192, 8200, 8192), 8200);
    }

    #[test]
    fn the_cap_counts_only_global_caches_in_vram() {
        let kv = |len, host, window| Kv { k: Buf::new(0, len, ()), v: Buf::new(0, len, ()), rows: 1, host, window };
        assert_eq!(global_vram([kv(1000, false, true), kv(10, false, false), kv(100, true, false)].iter()), 20);
    }

    #[test]
    fn the_window_never_moves_onto_itself() {
        let (win, chunk) = (2048, 256);
        // The first chunk that does not fit leaves at least two windows of rows behind it.
        for nt in [1, 7, chunk] { assert!(window_rows(win, chunk) - nt + 1 - win >= win); }
        // A verify batch with a chunk of one token.
        assert!(window_rows(win, 1) - STEPS + 1 - win >= win);
    }

    #[test]
    fn layer_home_rejects_split_and_staged_matrices() {
        let d = Dev::default();
        let mat = |gpu| Mat { data: &[], ty: crate::quant::GgmlType::F32, rows: 1, cols: 1, cpu: false, gpu, scale: 1.0 };
        let same0 = [mat(Some(0)); 8];
        let same1 = [mat(Some(1 << 24)); 8];
        let mut split = [mat(Some(0)); 8];
        split[7] = mat(Some(1 << 24));
        let mut staged = [mat(Some(0)); 8];
        staged[0] = mat(Some(STAGED));
        fn r<'m, 'a>(ms: &'m [Mat<'a>; 8]) -> [&'m Mat<'a>; 8] { std::array::from_fn(|i| &ms[i]) }
        assert_eq!(layer_home(&d, &r(&same0)), Some(0));
        assert_eq!(layer_home(&d, &r(&same1)), Some(1));
        assert_eq!(layer_home(&d, &r(&split)), None);
        assert_eq!(layer_home(&d, &r(&staged)), None);
    }
}
