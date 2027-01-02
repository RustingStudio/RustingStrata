//! Muse Glimmer GPU execution engine: full-model GPU residency (`0..n_layer` + head) or contiguous
//! GPU-prefix execution (`0..gpu_layers`) with explicit activation handoff to the CPU tail, plus
//! live F16<->F32 KV state export/import for transactional layer promotion and demotion.
//!
//! K/V caches, 1 KB a position and layer at f16. A sliding-window layer keeps a fixed number of rows. A global layer
//! reads its whole history every token, so its cache grows with the conversation: in VRAM while there is room, then,
//! layer by layer, in pinned host memory the kernels read over PCIe.
use crate::backend::{ATT_SPLITS, Backend, Buf};
use crate::deepseek::mat::{Mat, dev::{Dev, STAGED}};
use super::forward::MuseConfig;

/// Rows a global layer's cache starts with.
pub(super) const ROWS0: usize = 1024;

pub(super) struct LayerRef<'m, 'a> {
    /// q, k, v, gate, output, FFN gate, up, down.
    pub ms: [&'m Mat<'a>; 8],
    /// Attention, Q, K, post-attention, FFN and post-FFN norms.
    pub norms: [&'m [f32]; 6],
}

pub(super) struct Kv {
    k: Buf,
    v: Buf,
    rows: usize,
    host: bool,
    window: bool,
}

impl Kv {
    pub(super) fn bytes(&self) -> usize {
        self.k.len() + self.v.len()
    }
}

/// VRAM the global layers' caches take: what `STRATA_MUSE_KV_MB` caps. The window caches have a fixed size.
fn global_vram(kv: &[Kv]) -> usize {
    kv.iter().filter(|c| !c.host && !c.window).map(Kv::bytes).sum()
}

/// Optional GPU output head (`out_part`, `out_norm`, `logits`, `amax`).
struct GpuOutHead {
    out_part: usize,
    out_norm: Buf,
    logits: Buf,
    amax: Buf,
}

/// Staged GPU buffers prepared during Steps 4–5 of a CPU->GPU layer or head promotion before Step 7 commit.
pub(super) struct PreparedMusePromotion {
    pub target_gpu_layers: usize,
    pub target_base: usize,
    pub new_layer_parts: Vec<usize>,
    pub new_norms: Vec<[Buf; 6]>,
    pub new_kv: Vec<Kv>,
    pub new_head: Option<(usize, Buf, Buf, Buf)>,
    pub steps: Option<Vec<Option<Buf>>>,
    pub part: Option<Vec<Option<Buf>>>,
    pub row: (usize, usize),
    pub vram_max: usize,
    pub kv_transferred_bytes: usize,
    pub allocated_gpu_bytes: usize,
}

pub(super) struct MuseDev {
    gpu_layers: usize,
    norms: Vec<[Buf; 6]>,
    /// GPU part index owning each resident GPU layer (`0..gpu_layers`).
    layer_part: Vec<usize>,
    out_head: Option<GpuOutHead>,
    kv: Vec<Kv>,
    /// Position of row 0 of the sliding-window caches.
    base: usize,
    /// Per-part first cache row of the chunk, `[row, 0]` a token: the global layers' `STEPS` pairs, then the window layers'.
    steps: Vec<Option<Buf>>,
    /// Per-part attention split partials.
    part: Vec<Option<Buf>>,
    /// Bytes of a K and of a V row.
    row: (usize, usize),
    /// Bytes of global K/V that may sit in VRAM (`STRATA_MUSE_KV_MB`).
    vram_max: usize,
}

pub(super) const STEPS: usize = 64;

/// Rows of a sliding-window cache: the window moves to the front once per `window` tokens, never onto itself. A verify
/// batch may be longer than a small `chunk`.
pub(super) fn window_rows(window: usize, chunk: usize) -> usize {
    2 * window + chunk.max(STEPS)
}

/// The size a global cache of `rows` grows to for `need` rows: half as much again, within the context limit.
pub(super) fn grown(rows: usize, need: usize, ctx: usize) -> usize {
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
pub(super) fn layer_home(d: &Dev, ms: &[&Mat; 8]) -> Option<usize> {
    let p = d.part_of(ms[0])?;
    if ms.iter().all(|m| m.gpu != Some(STAGED) && d.part_of(m) == Some(p)) {
        Some(p)
    } else {
        None
    }
}

fn alloc_kv_with_cap(
    be: &dyn Backend,
    row: (usize, usize),
    rows: usize,
    window: bool,
    current_global_vram: usize,
    vram_max: usize,
) -> anyhow::Result<Kv> {
    let (bk, bv) = (rows * row.0, rows * row.1);
    if window || current_global_vram.saturating_add(bk + bv) <= vram_max {
        if let (Ok(k), Ok(v)) = (be.alloc(bk), be.alloc(bv)) {
            return Ok(Kv { k, v, rows, host: false, window });
        }
    }
    Ok(Kv {
        k: be.alloc_host_gpu_reads(bk)?,
        v: be.alloc_host_gpu_reads(bv)?,
        rows,
        host: true,
        window,
    })
}

impl MuseDev {
    /// Full-GPU constructor: every layer and `out_w` whole in VRAM on supported backend(s).
    pub fn new(
        d: &Dev,
        cfg: &MuseConfig,
        layers: &[LayerRef],
        out_w: &Mat,
        out_norm: &[f32],
        chunk: usize,
    ) -> Option<Self> {
        Self::new_prefix(d, cfg, layers, layers.len(), Some((out_w, out_norm)), chunk)
    }

    /// Prefix, head-only, or full-GPU constructor: layers `0..gpu_layers` (`0 <= gpu_layers <= layers.len()`)
    /// on GPU, with independent optional GPU output head `out_head_spec`.
    pub fn new_prefix(
        d: &Dev,
        cfg: &MuseConfig,
        layers: &[LayerRef],
        gpu_layers: usize,
        out_head_spec: Option<(&Mat, &[f32])>,
        chunk: usize,
    ) -> Option<Self> {
        if std::env::var("STRATA_MUSE_DEV").is_ok_and(|v| v == "0") {
            return None;
        }
        if (gpu_layers == 0 && out_head_spec.is_none()) || gpu_layers > layers.len() {
            return None;
        }
        if gpu_layers > 0 && cfg.head_dim != 128 {
            crate::say!("Muse Glimmer GPU attention disabled: head_dim {} != 128", cfg.head_dim);
            return None;
        }
        let n_parts = d.parts.len();
        if n_parts == 0 {
            return None;
        }
        let mut layer_part = Vec::with_capacity(gpu_layers);
        for (il, l) in layers[..gpu_layers].iter().enumerate() {
            let Some(p) = layer_home(d, &l.ms) else {
                crate::say!(
                    "Muse Glimmer GPU attention disabled: layer {il} is not whole in VRAM on one GPU"
                );
                return None;
            };
            layer_part.push(p);
        }

        let out_part_opt = match out_head_spec {
            Some((out_w, _)) => {
                if out_w.gpu == Some(STAGED) {
                    crate::say!("Muse Glimmer GPU attention disabled: output.weight is staged");
                    return None;
                }
                let Some(op) = d.part_of(out_w) else {
                    crate::say!("Muse Glimmer GPU attention disabled: output.weight is not in VRAM");
                    return None;
                };
                Some(op)
            }
            None => None,
        };

        let mut layer_used = vec![false; n_parts];
        for &p in &layer_part {
            layer_used[p] = true;
        }
        for (p, &u) in layer_used.iter().enumerate() {
            if u && !d.parts[p].be.has_rope_pairs() {
                crate::say!(
                    "Muse Glimmer GPU attention disabled: part {p} lacks rms_norm_rope_pairs"
                );
                return None;
            }
        }
        let kvw = cfg.n_head_kv * cfg.head_dim;
        let row_of = |p: usize| {
            let be = &*d.parts[p].be;
            (2 * be.kv_words(kvw, cfg.head_dim), 2 * be.kv_words_v(kvw, cfg.head_dim))
        };
        let first_part = layer_part.first().copied().or(out_part_opt)?;
        let row = row_of(first_part);
        for (p, &u) in layer_used.iter().enumerate() {
            if u && row_of(p) != row {
                crate::say!("Muse Glimmer GPU attention disabled: part {p} KV row size differs");
                return None;
            }
        }
        let mut norms = Vec::with_capacity(gpu_layers);
        for (il, l) in layers[..gpu_layers].iter().enumerate() {
            let p = layer_part[il];
            let Some(v) = l
                .norms
                .iter()
                .map(|w| d.small_f32_on(p, w))
                .collect::<Option<Vec<Buf>>>()
            else {
                crate::say!(
                    "Muse Glimmer GPU attention disabled: failed to upload norms for layer {il} on part {p}"
                );
                return None;
            };
            norms.push(v.try_into().ok()?);
        }
        let vram_max = std::env::var("STRATA_MUSE_KV_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(usize::MAX, |m| m << 20);
        let mut steps = vec![None; n_parts];
        let mut part = vec![None; n_parts];
        for (p, &u) in layer_used.iter().enumerate() {
            if !u {
                continue;
            }
            let be = &*d.parts[p].be;
            steps[p] = Some(be.zeros::<i32>(4 * STEPS).ok()?);
            part[p] = Some(
                be.zeros::<f32>(4 * cfg.n_head * ATT_SPLITS * (cfg.head_dim + 2))
                    .ok()?,
            );
        }
        let out_head = match (out_head_spec, out_part_opt) {
            (Some((out_w, out_norm)), Some(op)) => {
                let out_be = &*d.parts[op].be;
                Some(GpuOutHead {
                    out_part: op,
                    out_norm: d.small_f32_on(op, out_norm)?,
                    logits: out_be.zeros::<f32>(4 * out_w.rows).ok()?,
                    amax: out_be.zeros::<u32>(4).ok()?,
                })
            }
            _ => None,
        };
        let mut me = Self {
            gpu_layers,
            norms,
            layer_part,
            out_head,
            kv: vec![],
            base: 0,
            steps,
            part,
            row,
            vram_max,
        };
        // Window layers first: their size is fixed, and every token reads them whole.
        for pass in [true, false] {
            for il in 0..gpu_layers {
                if pass {
                    me.kv.push(Kv {
                        k: Buf::new(0, 0, ()),
                        v: Buf::new(0, 0, ()),
                        rows: 0,
                        host: false,
                        window: true,
                    });
                }
                if cfg.swa[il] == pass {
                    let p = me.layer_part[il];
                    let be = &*d.parts[p].be;
                    let init_rows = if pass {
                        window_rows(cfg.window, chunk)
                    } else {
                        ROWS0
                    };
                    match me.cache(be, init_rows, pass, 0) {
                        Ok(c) => me.kv[il] = c,
                        Err(e) => {
                            crate::say!(
                                "Muse Glimmer GPU attention disabled: KV alloc failed for layer {il} on part {p}: {e:#}"
                            );
                            return None;
                        }
                    }
                }
            }
        }
        // Warm up backend GEMM and GEMV scratch on first load before any tokens are stored.
        if gpu_layers == 0 {
            if let Some((out_w, _)) = out_head_spec {
                let x = vec![0f32; cfg.n_embd];
                if let Err(e) = me.project_host_hidden(d, cfg, out_w, &x, &[0]) {
                    crate::say!("Muse Glimmer GPU head warmup failed: {e:#}");
                    return None;
                }
            }
        } else {
            for nt in [chunk, 1] {
                let x = vec![0f32; nt * cfg.n_embd];
                let res = match (out_head_spec, me.out_head.is_some()) {
                    (Some((out_w, _)), true) => {
                        me.forward(d, cfg, layers, out_w, &x, 0, nt, false, nt - 1..nt, &[], |_| {})
                            .map(|_| ())
                    }
                    _ => me
                        .forward_prefix(d, cfg, layers, &x, 0, nt, false, &[], |_, _| {})
                        .map(|_| ()),
                };
                if let Err(e) = res {
                    crate::say!("Muse Glimmer on the GPU: {e:#}");
                    return None;
                }
            }
        }
        me.base = 0;
        Some(me)
    }

    pub fn gpu_layers(&self) -> usize {
        self.gpu_layers
    }

    pub fn has_gpu_head(&self) -> bool {
        self.out_head.is_some()
    }

    /// Short human-readable summary of layer placement across GPU parts and initial KV usage.
    pub fn summary(&self) -> String {
        let mut counts = vec![0usize; self.steps.len()];
        for &p in &self.layer_part {
            counts[p] += 1;
        }
        let parts: Vec<String> = counts
            .iter()
            .enumerate()
            .filter(|&(_, &c)| c > 0)
            .map(|(p, c)| format!("part {p}: {c} layers"))
            .collect();
        let (_, vram_mb, host_mb) = self.placement();
        let head_desc = match &self.out_head {
            Some(h) => format!("out part {}", h.out_part),
            None => "out CPU".to_string(),
        };
        let layer_summary = if parts.is_empty() {
            "0 layers".to_string()
        } else {
            parts.join(", ")
        };
        format!(
            "{layer_summary}, {head_desc}, KV {vram_mb} MiB VRAM / {host_mb} MiB host"
        )
    }

    /// Position of row 0 of the sliding-window caches.
    pub fn swa_base(&self) -> usize {
        self.base
    }

    /// An empty cache of `rows` in VRAM, else in host memory. A global one counts against `vram_max`, less the `freed`
    /// bytes it replaces.
    fn cache(&self, be: &dyn Backend, rows: usize, window: bool, freed: usize) -> anyhow::Result<Kv> {
        if let Some(c) = self.cache_vram(be, rows, window, freed) {
            return Ok(c);
        }
        Ok(Kv {
            k: be.alloc_host_gpu_reads(rows * self.row.0)?,
            v: be.alloc_host_gpu_reads(rows * self.row.1)?,
            rows,
            host: true,
            window,
        })
    }

    /// None: over the cap, or no room.
    fn cache_vram(&self, be: &dyn Backend, rows: usize, window: bool, freed: usize) -> Option<Kv> {
        let (bk, bv) = (rows * self.row.0, rows * self.row.1);
        if !window && global_vram(&self.kv).saturating_sub(freed) + bk + bv > self.vram_max {
            return None;
        }
        Some(Kv {
            k: be.alloc(bk).ok()?,
            v: be.alloc(bv).ok()?,
            rows,
            host: false,
            window,
        })
    }

    pub fn vram_bytes(&self) -> usize {
        self.kv.iter().filter(|c| !c.host).map(Kv::bytes).sum()
    }

    /// Layers whose cache is in host memory, and the MiB of K/V in VRAM and on the host.
    pub fn placement(&self) -> (usize, usize, usize) {
        let host: usize = self.kv.iter().filter(|c| c.host).map(Kv::bytes).sum();
        (
            self.kv.iter().filter(|c| c.host).count(),
            self.vram_bytes() >> 20,
            host >> 20,
        )
    }

    /// Forget the conversation. Global caches in host memory are dropped, so the next one starts in VRAM.
    pub fn reset(&mut self, d: &Dev, cfg: &MuseConfig) {
        self.base = 0;
        for il in 0..self.kv.len() {
            if cfg.swa[il] || !self.kv[il].host {
                continue;
            }
            let be = &*d.parts[self.layer_part[il]].be;
            if let Ok(c) = self.cache(be, ROWS0, false, 0) {
                self.kv[il] = c;
            }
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

    /// Room for `nt` more rows after position `p0` in every resident GPU layer's cache (`0..gpu_layers`).
    fn make_room(&mut self, d: &Dev, cfg: &MuseConfig, p0: usize, nt: usize) -> anyhow::Result<()> {
        let (rk, rv) = self.row;
        let shift = cfg.swa[..self.gpu_layers]
            .iter()
            .zip(&self.kv)
            .any(|(&w, c)| w && p0 - self.base + nt > c.rows);
        if shift {
            let from = p0 - cfg.window;
            for il in (0..self.gpu_layers).filter(|&i| cfg.swa[i]) {
                let be = &*d.parts[self.layer_part[il]].be;
                let c = &self.kv[il];
                be.dtod(&c.k, (from - self.base) * rk, &c.k, 0, cfg.window * rk)?;
                be.dtod(&c.v, (from - self.base) * rv, &c.v, 0, cfg.window * rv)?;
            }
            self.base = from;
        }
        let before = self.placement().0;
        for il in (0..self.gpu_layers).filter(|&i| !cfg.swa[i]) {
            let c = &self.kv[il];
            if p0 + nt <= c.rows {
                continue;
            }
            let be = &*d.parts[self.layer_part[il]].be;
            let was_vram = !c.host;
            let new = self.cache(
                be,
                grown(c.rows, p0 + nt, cfg.n_ctx),
                false,
                if was_vram { c.bytes() } else { 0 },
            )?;
            self.replace(be, il, new, p0)?;
            if was_vram
                && self.kv[il].host
                && let Some(new) = self.cache_vram(be, self.kv[il].rows, false, 0)
            {
                self.replace(be, il, new, p0)?;
            }
        }
        let (host, vram_mb, host_mb) = self.placement();
        if host > before {
            crate::say!(
                "K/V: {vram_mb} MiB in VRAM, {host_mb} MiB of {host} global layers in host memory"
            );
        }
        Ok(())
    }

    /// Execute resident GPU prefix layers `0..self.gpu_layers` and return the scratch handle `(last_part, last_buf, addrs)`
    /// holding the `nt * n_embd` post-layer hidden activations.
    #[allow(clippy::too_many_arguments)]
    fn run_gpu_layers(
        &mut self,
        d: &Dev,
        cfg: &MuseConfig,
        layers: &[LayerRef],
        x: &[f32],
        p0: usize,
        nt: usize,
        verify: bool,
        capture: &[usize],
        mut captured: impl FnMut(usize, Vec<f32>),
    ) -> anyhow::Result<(usize, Buf, [u64; 9], [usize; 9])> {
        use anyhow::Context;
        self.make_room(d, cfg, p0, nt)?;
        let (n, nh, nkv, hd) = (cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let (qw, kvw) = (nh * hd, nkv * hd);
        let decode = verify || nt <= 4;
        anyhow::ensure!(
            !decode || nt <= STEPS,
            "a verify batch of {nt} tokens (at most {STEPS})"
        );
        let sizes = sections(cfg, nt).map(|s| 4 * s);
        let row_of = |start: usize| (0..nt.min(STEPS)).flat_map(move |t| [(start + t) as i32, 0]);
        let mut steps_data: Vec<i32> = row_of(p0).collect();
        steps_data.resize(2 * STEPS, 0);
        steps_data.extend(row_of(p0 - self.base));
        for (p, sb) in self.steps.iter().enumerate() {
            if let Some(sb) = sb {
                d.parts[p].be.put(&steps_data, sb, 0)?;
            }
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let mut cur_p: Option<usize> = None;
        let mut cur_scr: Option<(Buf, [u64; 9])> = None;
        for (il, l) in layers[..self.gpu_layers].iter().enumerate() {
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
            let part_buf = self.part[p]
                .as_ref()
                .context("missing attention partials buffer")?;
            let mv = |m: &Mat, x: u64, y: u64, nt: usize| -> anyhow::Result<()> {
                let w = d.tensor(m.gpu.context("a matrix left the GPU")?);
                if !decode {
                    return be.gemm_dense(w, nt, x, m.cols, y, m.rows, 0);
                }
                for t in (0..nt).step_by(4) {
                    be.gemvn(
                        w,
                        x + (4 * t * m.cols) as u64,
                        m.cols,
                        y + (4 * t * m.rows) as u64,
                        m.rows,
                        (nt - t).min(4),
                    )?;
                }
                Ok(())
            };
            let [wq, wk, wv, wg, wo, fg, fu, fd] = l.ms;
            let w: [u64; 6] = std::array::from_fn(|i| self.norms[il][i].addr());
            let (kc, vc) = (self.kv[il].k.addr(), self.kv[il].v.addr());
            be.rms_norm(xa, n, w[0], na, n, n, nt, cfg.eps)?;
            mv(wq, na, qa, nt)?;
            mv(wk, na, ka, nt)?;
            mv(wv, na, va, nt)?;
            mv(wg, na, ga, nt)?;
            let base = if cfg.rope[il] { cfg.rope_base } else { 0.0 };
            be.rms_norm_rope_pairs(qa, w[1], hd, nt * nh, nh, cfg.eps, p0, base)?;
            be.rms_norm_rope_pairs(ka, w[2], hd, nt * nkv, nkv, cfg.eps, p0, base)?;
            let step = steps_buf.addr() + if cfg.swa[il] { 8 * STEPS as u64 } else { 0 };
            let win = if cfg.swa[il] { cfg.window } else { 0 };
            be.kv_store(ka, va, kc, vc, kvw, nt, step, hd)?;
            if decode {
                for t in (0..nt).step_by(4) {
                    let at = (4 * t * qw) as u64;
                    be.attn_decode_gq(
                        qa + at,
                        kc,
                        vc,
                        0,
                        aa + at,
                        part_buf.addr(),
                        step + 8 * t as u64,
                        nh,
                        nkv,
                        hd,
                        scale,
                        crate::backend::att_gqa_min(),
                        (nt - t).min(4),
                        0,
                        win,
                    )?;
                }
            } else {
                be.attn_prefill_m(qa, kc, vc, 0, aa, step, nt, nh, nkv, hd, scale, 0, 0, 0, win)?;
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
            if capture.contains(&il) {
                captured(il, be.get(b, 0, nt * n)?);
            }
        }
        let last_p = cur_p.context("no GPU layers executed")?;
        let (last_b, addrs) = cur_scr.context("missing GPU scratch")?;
        Ok((last_p, last_b, addrs, sizes))
    }

    /// Mixed-execution GPU prefix pass: runs layers `0..self.gpu_layers` on GPU and hands off
    /// the post-layer hidden activation (`nt * cfg.n_embd` floats) back to host memory in one transfer.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_prefix(
        &mut self,
        d: &Dev,
        cfg: &MuseConfig,
        layers: &[LayerRef],
        x: &[f32],
        p0: usize,
        nt: usize,
        verify: bool,
        capture: &[usize],
        captured: impl FnMut(usize, Vec<f32>),
    ) -> anyhow::Result<Vec<f32>> {
        let (last_p, last_b, _, _) =
            self.run_gpu_layers(d, cfg, layers, x, p0, nt, verify, capture, captured)?;
        d.parts[last_p].be.get(&last_b, 0, nt * cfg.n_embd)
    }

    /// Full-GPU pass (`0..n_layer` + GPU `out_w`): runs all layers and output projection on GPU.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        d: &Dev,
        cfg: &MuseConfig,
        layers: &[LayerRef],
        out_w: &Mat,
        x: &[f32],
        p0: usize,
        nt: usize,
        verify: bool,
        rows: std::ops::Range<usize>,
        capture: &[usize],
        mut captured: impl FnMut(Vec<f32>),
    ) -> anyhow::Result<Vec<f32>> {
        use anyhow::Context;
        let (cur_p, cur_b, cur_addrs, sizes) =
            self.run_gpu_layers(d, cfg, layers, x, p0, nt, verify, capture, |_, f| captured(f))?;
        if rows.is_empty() {
            d.parts[cur_p].be.sync()?;
            return Ok(vec![]);
        }
        let head = self
            .out_head
            .as_ref()
            .context("MuseDev has no GPU output head")?;
        let op = head.out_part;
        let n = cfg.n_embd;
        let (_scr_b, [xa, na, ..]) = if cur_p != op {
            let (nb, no) = d.scratch_on(op, &sizes).context("no VRAM for the head scratch")?;
            let addrs: [u64; 9] = std::array::from_fn(|i| nb.addr() + no[i] as u64);
            let h: Vec<f32> = d.parts[cur_p].be.get(&cur_b, rows.start * n, rows.len() * n)?;
            d.parts[op].be.put(&h, &nb, rows.start * n)?;
            (nb, addrs)
        } else {
            (cur_b, cur_addrs)
        };
        let out_be = &*d.parts[op].be;
        let mut out = Vec::with_capacity(rows.len() * out_w.rows);
        out_be.rms_norm(
            xa + (4 * rows.start * n) as u64,
            n,
            head.out_norm.addr(),
            na,
            n,
            n,
            rows.len(),
            cfg.eps,
        )?;
        for t in (0..rows.len()).step_by(4) {
            let k = (rows.len() - t).min(4);
            out_be.gemvn(
                d.tensor(out_w.gpu.context("the head left the GPU")?),
                na + (4 * t * n) as u64,
                n,
                head.logits.addr(),
                out_w.rows,
                k,
            )?;
            out.extend(out_be.get::<f32>(&head.logits, 0, k * out_w.rows)?);
        }
        Ok(out)
    }

    /// Independent GPU output projection from host-resident hidden states `x` (`rows` selects which
    /// token rows to project, avoiding full-prompt transfers when only the final token needs logits).
    /// Returns raw (unscaled, uncapped) logits in row-major `[rows.len(), out_w.rows]`.
    pub fn project_host_hidden(
        &self,
        d: &Dev,
        cfg: &MuseConfig,
        out_w: &Mat,
        x: &[f32],
        rows: &[usize],
    ) -> anyhow::Result<Vec<f32>> {
        use anyhow::Context;
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let head = self
            .out_head
            .as_ref()
            .context("MuseDev has no GPU output head")?;
        let op = head.out_part;
        let n = cfg.n_embd;
        let mut h_in = Vec::with_capacity(rows.len() * n);
        for &r in rows {
            h_in.extend_from_slice(&x[r * n..(r + 1) * n]);
        }
        let bytes = 4 * h_in.len();
        let (nb, no) = d
            .scratch_on(op, &[bytes, bytes])
            .context("no VRAM for independent GPU head scratch")?;
        let xa = nb.addr() + no[0] as u64;
        let na = nb.addr() + no[1] as u64;
        let out_be = &*d.parts[op].be;
        out_be.put(&h_in, &nb, no[0] / 4)?;
        out_be.rms_norm(xa, n, head.out_norm.addr(), na, n, n, rows.len(), cfg.eps)?;
        let mut out = Vec::with_capacity(rows.len() * out_w.rows);
        let out_t = d.tensor(out_w.gpu.context("output.weight is not on GPU")?);
        for t in (0..rows.len()).step_by(4) {
            let k = (rows.len() - t).min(4);
            out_be.gemvn(out_t, na + (4 * t * n) as u64, n, head.logits.addr(), out_w.rows, k)?;
            out.extend(out_be.get::<f32>(&head.logits, 0, k * out_w.rows)?);
        }
        Ok(out)
    }

    /// Reduced-readback GPU greedy argmax from a single host hidden state (`n_embd` floats).
    /// Transfers `4 * n_embd` bytes H2D and reads back only `4` bytes (`u32` token ID) D2H.
    /// Mathematically equivalent to argmax after positive `logit_scale` + strictly monotonic `tanh` softcap.
    pub fn project_host_hidden_greedy(
        &self,
        d: &Dev,
        cfg: &MuseConfig,
        out_w: &Mat,
        x: &[f32],
    ) -> anyhow::Result<u32> {
        use anyhow::Context;
        anyhow::ensure!(
            cfg.logit_scale > 0.0,
            "GPU greedy argmax requires positive logit_scale (got {})",
            cfg.logit_scale
        );
        let head = self
            .out_head
            .as_ref()
            .context("MuseDev has no GPU output head")?;
        let op = head.out_part;
        let n = cfg.n_embd;
        anyhow::ensure!(x.len() == n, "hidden width mismatch ({} != {n})", x.len());
        let bytes = 4 * n;
        let (nb, no) = d
            .scratch_on(op, &[bytes, bytes])
            .context("no VRAM for independent GPU head scratch")?;
        let xa = nb.addr() + no[0] as u64;
        let na = nb.addr() + no[1] as u64;
        let out_be = &*d.parts[op].be;
        out_be.put(x, &nb, no[0] / 4)?;
        out_be.rms_norm(xa, n, head.out_norm.addr(), na, n, n, 1, cfg.eps)?;
        let out_t = d.tensor(out_w.gpu.context("output.weight is not on GPU")?);
        out_be.gemvn(out_t, na, n, head.logits.addr(), out_w.rows, 1)?;
        out_be.argmax_rows(head.logits.addr(), out_w.rows, 1, head.amax.addr())?;
        let id = out_be.get::<u32>(&head.amax, 0, 1)?;
        Ok(id[0])
    }

    /// Full-GPU single-token greedy pass (`0..n_layer` + GPU `out_w` + GPU `argmax_rows`, 4 B D2H).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_greedy(
        &mut self,
        d: &Dev,
        cfg: &MuseConfig,
        layers: &[LayerRef],
        out_w: &Mat,
        x: &[f32],
        p0: usize,
    ) -> anyhow::Result<u32> {
        use anyhow::Context;
        anyhow::ensure!(
            cfg.logit_scale > 0.0,
            "GPU greedy argmax requires positive logit_scale (got {})",
            cfg.logit_scale
        );
        let (cur_p, cur_b, cur_addrs, sizes) =
            self.run_gpu_layers(d, cfg, layers, x, p0, 1, false, &[], |_, _| {})?;
        let head = self
            .out_head
            .as_ref()
            .context("MuseDev has no GPU output head")?;
        let op = head.out_part;
        let n = cfg.n_embd;
        let (_scr_b, [xa, na, ..]) = if cur_p != op {
            let (nb, no) = d.scratch_on(op, &sizes).context("no VRAM for the head scratch")?;
            let addrs: [u64; 9] = std::array::from_fn(|i| nb.addr() + no[i] as u64);
            let h: Vec<f32> = d.parts[cur_p].be.get(&cur_b, 0, n)?;
            d.parts[op].be.put(&h, &nb, 0)?;
            (nb, addrs)
        } else {
            (cur_b, cur_addrs)
        };
        let out_be = &*d.parts[op].be;
        out_be.rms_norm(xa, n, head.out_norm.addr(), na, n, n, 1, cfg.eps)?;
        let out_t = d.tensor(out_w.gpu.context("the head left the GPU")?);
        out_be.gemvn(out_t, na, n, head.logits.addr(), out_w.rows, 1)?;
        out_be.argmax_rows(head.logits.addr(), out_w.rows, 1, head.amax.addr())?;
        let id = out_be.get::<u32>(&head.amax, 0, 1)?;
        Ok(id[0])
    }

    /// Export active KV rows of GPU layer `il` (`il < self.gpu_layers`) to F32 host vectors for
    /// GPU->CPU demotion at token count `total_toks`. Returns `(cache_base, k_f32, v_f32)`.
    pub fn export_layer_kv_f32(
        &self,
        d: &Dev,
        cfg: &MuseConfig,
        il: usize,
        total_toks: usize,
    ) -> anyhow::Result<(usize, Vec<f32>, Vec<f32>)> {
        anyhow::ensure!(il < self.gpu_layers, "layer {il} is not GPU-resident");
        let kvw = cfg.n_head_kv * cfg.head_dim;
        let (base, active_rows) = if cfg.swa[il] {
            (self.base, total_toks.saturating_sub(self.base))
        } else {
            (0, total_toks)
        };
        if active_rows == 0 {
            return Ok((base, Vec::new(), Vec::new()));
        }
        let p = self.layer_part[il];
        let be = &*d.parts[p].be;
        be.sync()?;
        let words = active_rows * kvw;
        let k_u16 = be.get::<u16>(&self.kv[il].k, 0, words)?;
        let v_u16 = be.get::<u16>(&self.kv[il].v, 0, words)?;
        let k_f32 = k_u16
            .into_iter()
            .map(|bits| half::f16::from_bits(bits).to_f32())
            .collect();
        let v_f32 = v_u16
            .into_iter()
            .map(|bits| half::f16::from_bits(bits).to_f32())
            .collect();
        Ok((base, k_f32, v_f32))
    }

    /// Shrink this `MuseDev` in place to `new_gpu_layers` (`1 <= new_gpu_layers <= self.gpu_layers`),
    /// dropping demoted tail layers' norms, KV caches, and GPU output head when `keep_gpu_head == false`.
    pub fn demote_to(&mut self, new_gpu_layers: usize, keep_gpu_head: bool) {
        if !keep_gpu_head {
            self.out_head = None;
        }
        self.norms.truncate(new_gpu_layers);
        self.layer_part.truncate(new_gpu_layers);
        self.kv.truncate(new_gpu_layers);
        self.gpu_layers = new_gpu_layers;
    }

    /// Steps 4–6 of CPU->GPU layer promotion: allocate destination norms, KV buffers, and optional
    /// GPU output head for layers `old_k..new_k`, transfer active CPU KV history (`f32 -> f16`)
    /// into the newly allocated GPU KV buffers, and synchronize affected GPU parts without mutating
    /// existing `MuseDev` state.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_promotion(
        existing: Option<&Self>,
        d: &Dev,
        cfg: &MuseConfig,
        layers: &[LayerRef],
        old_k: usize,
        new_k: usize,
        out_head_spec: Option<(&Mat, &[f32])>,
        chunk: usize,
        total_toks: usize,
        cpu_cache_base: &[usize],
        cpu_k_cache: &[Vec<f32>],
        cpu_v_cache: &[Vec<f32>],
        inject_kv_fail_at: Option<usize>,
    ) -> anyhow::Result<PreparedMusePromotion> {
        use anyhow::Context;
        anyhow::ensure!(
            old_k <= new_k && new_k <= layers.len(),
            "invalid promotion range {old_k}..{new_k}"
        );
        anyhow::ensure!(cfg.head_dim == 128, "Muse GPU requires head_dim == 128");
        let n_parts = d.parts.len();
        anyhow::ensure!(n_parts > 0, "no GPU device open in Dev");

        let mut new_layer_parts = Vec::with_capacity(new_k - old_k);
        for il in old_k..new_k {
            let p = layer_home(d, &layers[il].ms)
                .with_context(|| format!("promoted layer {il} is not whole in VRAM on one GPU"))?;
            anyhow::ensure!(
                d.parts[p].be.has_rope_pairs(),
                "part {p} lacks rms_norm_rope_pairs"
            );
            new_layer_parts.push(p);
        }

        let kvw = cfg.n_head_kv * cfg.head_dim;
        let row_of = |p: usize| {
            let be = &*d.parts[p].be;
            (
                2 * be.kv_words(kvw, cfg.head_dim),
                2 * be.kv_words_v(kvw, cfg.head_dim),
            )
        };
        let row = match existing {
            Some(ex) => ex.row,
            None => {
                let first_p = new_layer_parts
                    .first()
                    .copied()
                    .or_else(|| out_head_spec.and_then(|(ow, _)| d.part_of(ow)))
                    .unwrap_or(0);
                row_of(first_p)
            }
        };
        for &p in &new_layer_parts {
            anyhow::ensure!(row_of(p) == row, "part {p} KV row size differs");
        }

        let vram_max = existing.map_or_else(
            || {
                std::env::var("STRATA_MUSE_KV_MB")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .map_or(usize::MAX, |m| m << 20)
            },
            |ex| ex.vram_max,
        );

        let mut allocated_gpu_bytes = 0usize;
        let (steps, part) = if existing.is_none() {
            let mut st = vec![None; n_parts];
            let mut pt = vec![None; n_parts];
            let mut used = vec![false; n_parts];
            for &p in &new_layer_parts {
                used[p] = true;
            }
            for (p, &u) in used.iter().enumerate() {
                if !u {
                    continue;
                }
                let be = &*d.parts[p].be;
                let sb = be.zeros::<i32>(4 * STEPS)?;
                let pb = be.zeros::<f32>(4 * cfg.n_head * ATT_SPLITS * (cfg.head_dim + 2))?;
                allocated_gpu_bytes = allocated_gpu_bytes
                    .saturating_add(sb.len())
                    .saturating_add(pb.len());
                st[p] = Some(sb);
                pt[p] = Some(pb);
            }
            (Some(st), Some(pt))
        } else {
            (None, None)
        };

        let mut new_norms: Vec<[Buf; 6]> = Vec::with_capacity(new_k - old_k);
        for (offset, il) in (old_k..new_k).enumerate() {
            let p = new_layer_parts[offset];
            let mut arr = Vec::with_capacity(6);
            for w in &layers[il].norms {
                let b = d
                    .small_f32_on(p, w)
                    .with_context(|| format!("failed uploading norm for layer {il} on part {p}"))?;
                allocated_gpu_bytes = allocated_gpu_bytes.saturating_add(b.len());
                arr.push(b);
            }
            new_norms.push(
                arr.try_into()
                    .map_err(|_| anyhow::anyhow!("norm count mismatch"))?,
            );
        }

        // Compute unified SWA base across existing GPU layers (0..old_k) and newly promoted CPU layers (old_k..new_k).
        let cpu_max_swa_base = (old_k..new_k)
            .filter(|&il| cfg.swa[il])
            .map(|il| cpu_cache_base[il])
            .max()
            .unwrap_or(0);
        let target_base = match existing {
            Some(ex) if (0..old_k).any(|il| cfg.swa[il]) => ex.base.max(cpu_max_swa_base),
            _ => cpu_max_swa_base,
        };

        let mut running_global_vram = existing.map_or(0, |ex| global_vram(&ex.kv));
        let mut new_kv = Vec::with_capacity(new_k - old_k);
        let mut kv_transferred_bytes = 0usize;
        let win_cap = window_rows(cfg.window, chunk);

        for (offset, il) in (old_k..new_k).enumerate() {
            if inject_kv_fail_at == Some(il) {
                anyhow::bail!("injected KV allocation failure during promotion of layer {il}");
            }
            let p = new_layer_parts[offset];
            let be = &*d.parts[p].be;
            let is_swa = cfg.swa[il];
            let cap_rows = if is_swa {
                win_cap
            } else if total_toks <= ROWS0 {
                ROWS0
            } else {
                grown(ROWS0, total_toks, cfg.n_ctx)
            };
            let kv_buf = alloc_kv_with_cap(
                be,
                row,
                cap_rows,
                is_swa,
                running_global_vram,
                vram_max,
            )?;
            if !kv_buf.host {
                allocated_gpu_bytes = allocated_gpu_bytes.saturating_add(kv_buf.bytes());
                if !is_swa {
                    running_global_vram = running_global_vram.saturating_add(kv_buf.bytes());
                }
            }

            // Transfer active KV rows from CPU F32 cache -> GPU F16 cache.
            let (start_pos, end_pos) = if is_swa {
                (target_base, total_toks)
            } else {
                (0, total_toks)
            };
            let active_rows = end_pos.saturating_sub(start_pos);
            if active_rows > 0 {
                anyhow::ensure!(
                    active_rows <= cap_rows,
                    "promoted layer {il} active KV rows {active_rows} exceed capacity {cap_rows}"
                );
                let cpu_base = cpu_cache_base[il];
                anyhow::ensure!(
                    start_pos >= cpu_base,
                    "promoted layer {il} start_pos {start_pos} < cpu_base {cpu_base}"
                );
                let elem_start = (start_pos - cpu_base) * kvw;
                let elem_end = elem_start + active_rows * kvw;
                anyhow::ensure!(
                    elem_end <= cpu_k_cache[il].len() && elem_end <= cpu_v_cache[il].len(),
                    "promoted layer {il} CPU KV slice {elem_start}..{elem_end} out of bounds ({}/{})",
                    cpu_k_cache[il].len(),
                    cpu_v_cache[il].len()
                );
                let k_u16: Vec<u16> = cpu_k_cache[il][elem_start..elem_end]
                    .iter()
                    .map(|&v| half::f16::from_f32(v).to_bits())
                    .collect();
                let v_u16: Vec<u16> = cpu_v_cache[il][elem_start..elem_end]
                    .iter()
                    .map(|&v| half::f16::from_f32(v).to_bits())
                    .collect();
                be.put(&k_u16, &kv_buf.k, 0)?;
                be.put(&v_u16, &kv_buf.v, 0)?;
                kv_transferred_bytes = kv_transferred_bytes
                    .saturating_add(k_u16.len() * 2)
                    .saturating_add(v_u16.len() * 2);
            }
            new_kv.push(kv_buf);
        }

        let new_head = match out_head_spec {
            Some((out_w, out_norm)) if existing.is_none_or(|ex| ex.out_head.is_none()) => {
                anyhow::ensure!(out_w.gpu != Some(STAGED), "output.weight is staged");
                let op = d.part_of(out_w).context("output.weight is not in VRAM")?;
                let out_be = &*d.parts[op].be;
                let on_buf = d
                    .small_f32_on(op, out_norm)
                    .context("failed uploading output_norm")?;
                let lg_buf = out_be.zeros::<f32>(4 * out_w.rows)?;
                let amax_buf = out_be.zeros::<u32>(4)?;
                allocated_gpu_bytes = allocated_gpu_bytes
                    .saturating_add(on_buf.len())
                    .saturating_add(lg_buf.len())
                    .saturating_add(amax_buf.len());
                Some((op, on_buf, lg_buf, amax_buf))
            }
            _ => None,
        };

        // Step 6: Synchronize all affected GPU parts before committing.
        for part_entry in &d.parts {
            part_entry.be.sync()?;
        }

        Ok(PreparedMusePromotion {
            target_gpu_layers: new_k,
            target_base,
            new_layer_parts,
            new_norms,
            new_kv,
            new_head,
            steps,
            part,
            row,
            vram_max,
            kv_transferred_bytes,
            allocated_gpu_bytes,
        })
    }

    /// Commit a [`PreparedMusePromotion`] onto an existing `MuseDev` (or construct a new `MuseDev`
    /// when promoting from `0` GPU layers).
    pub fn apply_promotion(
        existing: Option<&mut Self>,
        d: &Dev,
        cfg: &MuseConfig,
        total_toks: usize,
        prep: PreparedMusePromotion,
    ) -> anyhow::Result<Option<Self>> {
        match existing {
            Some(ex) => {
                // Ensure per-part `steps` and `part` buffers exist for any newly used GPU part.
                for &p in &prep.new_layer_parts {
                    if ex.steps[p].is_none() {
                        let be = &*d.parts[p].be;
                        ex.steps[p] = Some(be.zeros::<i32>(4 * STEPS)?);
                        ex.part[p] = Some(
                            be.zeros::<f32>(4 * cfg.n_head * ATT_SPLITS * (cfg.head_dim + 2))?,
                        );
                    }
                }
                if prep.target_base > ex.base {
                    let shift_rows = prep.target_base - ex.base;
                    let keep_rows = total_toks.saturating_sub(prep.target_base);
                    if keep_rows > 0 {
                        let (rk, rv) = ex.row;
                        for il in (0..ex.gpu_layers).filter(|&i| cfg.swa[i]) {
                            let be = &*d.parts[ex.layer_part[il]].be;
                            let c = &ex.kv[il];
                            be.dtod(&c.k, shift_rows * rk, &c.k, 0, keep_rows * rk)?;
                            be.dtod(&c.v, shift_rows * rv, &c.v, 0, keep_rows * rv)?;
                            be.sync()?;
                        }
                    }
                    ex.base = prep.target_base;
                } else if !(0..ex.gpu_layers).any(|il| cfg.swa[il]) {
                    ex.base = prep.target_base;
                }
                ex.layer_part.extend(prep.new_layer_parts);
                ex.norms.extend(prep.new_norms);
                ex.kv.extend(prep.new_kv);
                if let Some((op, on, lg, amax)) = prep.new_head {
                    ex.out_head = Some(GpuOutHead {
                        out_part: op,
                        out_norm: on,
                        logits: lg,
                        amax,
                    });
                }
                ex.gpu_layers = prep.target_gpu_layers;
                Ok(None)
            }
            None => {
                let out_head = prep.new_head.map(|(op, on, lg, amax)| GpuOutHead {
                    out_part: op,
                    out_norm: on,
                    logits: lg,
                    amax,
                });
                Ok(Some(Self {
                    gpu_layers: prep.target_gpu_layers,
                    norms: prep.new_norms,
                    layer_part: prep.new_layer_parts,
                    out_head,
                    kv: prep.new_kv,
                    base: prep.target_base,
                    steps: prep.steps.unwrap_or_default(),
                    part: prep.part.unwrap_or_default(),
                    row: prep.row,
                    vram_max: prep.vram_max,
                }))
            }
        }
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
        let kv = |len, host, window| Kv {
            k: Buf::new(0, len, ()),
            v: Buf::new(0, len, ()),
            rows: 1,
            host,
            window,
        };
        assert_eq!(
            global_vram(&[kv(1000, false, true), kv(10, false, false), kv(100, true, false)]),
            20
        );
    }

    #[test]
    fn the_window_never_moves_onto_itself() {
        let (win, chunk) = (2048, 256);
        // The first chunk that does not fit leaves at least two windows of rows behind it.
        for nt in [1, 7, chunk] {
            assert!(window_rows(win, chunk) - nt + 1 - win >= win);
        }
        // A verify batch with a chunk of one token.
        assert!(window_rows(win, 1) - STEPS + 1 - win >= win);
    }

    #[test]
    fn layer_home_rejects_split_and_staged_matrices() {
        let d = Dev::default();
        let mat = |gpu| Mat {
            data: &[],
            ty: crate::quant::GgmlType::F32,
            rows: 1,
            cols: 1,
            cpu: false,
            gpu,
            scale: 1.0,
        };
        let same0 = [mat(Some(0)); 8];
        let same1 = [mat(Some(1 << 24)); 8];
        let mut split = [mat(Some(0)); 8];
        split[7] = mat(Some(1 << 24));
        let mut staged = [mat(Some(0)); 8];
        staged[0] = mat(Some(STAGED));
        fn r<'m, 'a>(ms: &'m [Mat<'a>; 8]) -> [&'m Mat<'a>; 8] {
            std::array::from_fn(|i| &ms[i])
        }
        assert_eq!(layer_home(&d, &r(&same0)), Some(0));
        assert_eq!(layer_home(&d, &r(&same1)), Some(1));
        assert_eq!(layer_home(&d, &r(&split)), None);
        assert_eq!(layer_home(&d, &r(&staged)), None);
    }
}
