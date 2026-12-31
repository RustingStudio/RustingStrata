//! Resident decode for Gemma 4 (`STRATA_G4_RESIDENT=1`): one token is a chain of `Backend` ops on the card, with a
//! single readback of the logits. The host forward in `../forward.rs` stays the reference. The routed experts live in
//! Qwen's slot pool (`expert_cache`), as many as fit beside the other weights; the ones that do not are computed by
//! the CPU worker of `cpu_worker` from the mapped file while the card runs the resident ones, and `moe_combine` adds
//! its answer. A prompt goes through `gpu_prefill.rs` in chunks; `gpu_mtp.rs` drafts tokens a step then checks. Limits: no PLE or shared-KV layers (the E models);
//! the K/V cache is f16, full-attention layers hold `--ctx` rows and sliding-window layers a bounded ring
//! (`STRATA_G4_LAYERS=N` runs only the first N layers).
use super::{Gemma4Model, Layer};
use crate::backend::{Backend, Buf, GpuTensor, att_gqa_min};
use crate::cpu_worker::{CpuWorker, HostExperts};
use crate::deepseek::mat::Mat;
use crate::expert_cache::{ExpertCache, ExpertSource};
use crate::gguf::Gguf;
use crate::weights::Tensor;
use anyhow::{Context, Result, ensure};

#[path = "gpu_prefill.rs"]
mod prefill;
#[path = "gpu_mtp.rs"]
mod mtp;
pub(in crate::gemma4) use mtp::prob as draft_prob;

/// What a step returns of its rows: nothing, their logits, or the argmax of each, taken on the card.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Want { Nothing, Logits, Argmax }

/// A layer's routed experts in the mapped file: gate_up, down, and the per-expert down scale. `'static` because the
/// worker thread holds them: they borrow the `Gguf` the model borrows, and the worker is joined when `GpuG4` drops.
#[derive(Clone)]
struct LayerExps { gate_up: Mat<'static>, down: Mat<'static>, down_scale: Vec<f32> }

/// The expert source of the slot pool: an expert's gate_up rows are `[gate; up]`, handed out as two halves.
struct G4Experts { layers: Vec<Option<LayerExps>>, n_expert: usize, n_used: usize, nf: usize, profile: std::path::PathBuf }

impl ExpertSource for G4Experts {
    fn n_layer(&self) -> usize { self.layers.len() }
    fn n_expert(&self) -> usize { self.n_expert }
    fn n_used(&self) -> usize { self.n_used }
    fn is_moe(&self, il: usize) -> bool { self.layers.get(il).is_some_and(|l| l.is_some()) }
    fn expert(&self, il: usize, e: usize) -> Result<[Tensor<'_>; 3]> {
        let l = self.layers.get(il).and_then(|l| l.as_ref()).with_context(|| format!("layer {il} has no routed experts"))?;
        let (g, d) = (l.gate_up.expert_host(e, self.n_expert), l.down.expert_host(e, self.n_expert));
        let half = g.data.len() / 2;
        let t = |m: &Mat<'static>, data: &'static [u8], rows: usize| Tensor { ty: m.ty, cols: m.cols, rows, data, scale: 1.0 };
        Ok([t(&g, &g.data[..half], self.nf), t(&g, &g.data[half..], self.nf), t(&d, d.data, d.rows)])
    }
    fn profile_path(&self) -> std::path::PathBuf { self.profile.clone() }
}

/// The CPU side: the missed experts' sum, each scaled by its routed weight and its `down_scale`.
struct G4Host { layers: Vec<Option<LayerExps>>, n_expert: usize, nf: usize, n: usize, y: Vec<f32> }

impl HostExperts for G4Host {
    fn ranges(&self, il: usize, experts: &[usize]) -> Vec<(usize, usize)> {
        let Some(l) = &self.layers[il] else { return vec![] };
        [&l.gate_up, &l.down].iter().flat_map(|t| experts.iter().map(|&e| { let d = t.expert_host(e, self.n_expert).data; (d.as_ptr() as usize, d.len()) })).collect()
    }
    fn one(&mut self, il: usize, h: &[f32], sel: &[(usize, f32)]) -> &[f32] { self.sums(il, &[h], &[sel]) }
    fn many(&mut self, il: usize, hs: &[Vec<f32>], sels: &[Vec<(usize, f32)>]) -> Option<&[f32]> {
        let hs: Vec<&[f32]> = hs.iter().map(|h| h.as_slice()).collect();
        let sels: Vec<&[(usize, f32)]> = sels.iter().map(|s| s.as_slice()).collect();
        Some(self.sums(il, &hs, &sels))
    }
}

impl G4Host {
    /// The weighted expert sum of each row of `hs` over its `sels`, a row of `n` each: the experts of all rows in one
    /// parallel pass, with the bits of a pass per row.
    fn sums(&mut self, il: usize, hs: &[&[f32]], sels: &[&[(usize, f32)]]) -> &[f32] {
        let (n, ne) = (self.n, self.n_expert);
        self.y.clear();
        self.y.resize(hs.len() * n, 0.0);
        let Some(l) = &self.layers[il] else { return &self.y };
        let picks: Vec<(usize, usize, f32)> = sels.iter().enumerate().flat_map(|(t, s)| s.iter().map(move |&(e, w)| (t, e, w))).collect();
        if picks.is_empty() { return &self.y; }
        let mats: Vec<(Mat, Mat)> = picks.iter().map(|&(_, e, _)| (l.gate_up.expert_host(e, ne), l.down.expert_host(e, ne))).collect();
        let rows: Vec<usize> = picks.iter().map(|p| p.0).collect();
        let dv = super::cpu_experts(&mats, hs, &rows, self.nf, n);
        for (d, &(t, e, w)) in dv.chunks_exact(n).zip(&picks) {
            let sc = w * l.down_scale[e];
            self.y[t * n..(t + 1) * n].iter_mut().zip(d).for_each(|(y, d)| *y += sc * d);
        }
        &self.y
    }
}

struct GLayer {
    attn_norm: Buf,
    q_norm: Buf,
    k_norm: Buf,
    wq: GpuTensor,
    wk: GpuTensor,
    wv: Option<GpuTensor>,
    wo: GpuTensor,
    post_attn_norm: Buf,
    ffn_norm: Buf,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    post_ffw_norm: Buf,
    moe: Option<GMoe>,
    kc: Buf,
    vc: Buf,
    /// A sliding-window layer: its cache is compacted and its stores and attention use row positions.
    swa: bool,
    /// Rows in `kc` and `vc`: `ctx`, or the compacted sliding-window size.
    rows: usize,
    /// Bytes per position row in `kc` and `vc`.
    k_row: usize,
    v_row: usize,
}

struct GMoe {
    post_ffw_norm_1: Buf,
    pre_ffw_norm_2: Buf,
    post_ffw_norm_2: Buf,
    /// router_scale / sqrt(n_embd), so one weighted rms_norm gives the router input
    router_w: Buf,
    router: GpuTensor,
    down_scale: Buf,
}

pub struct GpuG4 {
    be: Box<dyn Backend>,
    layers: Vec<GLayer>,
    out_norm: Buf,
    out: GpuTensor,
    ones: Buf,
    /// i32 [position, sequence] a row of the step
    step: Buf,
    /// i32 [cache row of the position, sequence] a row, for the sliding-window layers
    step_row: Buf,
    /// Leading absolute positions dropped from every sliding-window cache (a multiple of `SWA_DROP_STEP`).
    drop: usize,
    /// Rows each sliding-window layer's cache holds; 0 without compaction.
    swa_cap: usize,
    /// Sliding-window caches are compacted (`STRATA_G4_SWA_FULL` turns it off for A/B and reference runs).
    swa_compact: bool,
    x: Buf, xn: Buf, tmp: Buf, tmp2: Buf,
    q: Buf, q2: Buf, k: Buf, k2: Buf, v: Buf, v2: Buf, ao: Buf, part: Buf,
    g: Buf, u: Buf, mlp: Buf, m1: Buf, m2: Buf,
    rt: Buf, logits_r: Buf, ids: Buf, wts: Buf, slots: Buf, wh: Buf, mi: Buf, gu: Buf, ye: Buf, moe: Buf,
    logits: Buf,
    ctx: usize,
    n_run: usize,
    /// The routed experts' slots; None for a model without them.
    cache: Option<ExpertCache>,
    src: G4Experts,
    /// The CPU worker for the experts outside the slots; None when every expert is in one (no mailbox at all).
    worker: Option<CpuWorker>,
    /// Routed picks found in a slot and computed on the CPU, and tokens, since the load.
    hits: usize,
    misses: usize,
    tokens: usize,
    /// Steps run again because a combine gave up waiting for the CPU worker.
    reruns: usize,
    adapt_every: usize,
    adapt_swaps: usize,
    /// Time spent in `adapt` (the swaps' copies), for the end-of-run line.
    adapt_time: std::time::Duration,
    adapt_max: std::time::Duration,
    /// The prefill's scratch and expert staging; None with `STRATA_G4_CHUNK=1`.
    pf: Option<prefill::Pf>,
    /// The MTP drafter of `--mtp-model`.
    mtp: Option<mtp::Drafter>,
    /// First position and rows of the last step, when `xn` holds their normed output (`Want::Logits` or `Argmax`).
    normed: Option<(usize, usize)>,
    /// The argmax of each row.
    amax: Buf,
}

/// Most rows one step takes (the current token and its drafts): what `gemvn` takes on every backend.
pub(super) const STEP_ROWS: usize = 4;

/// Rows a sliding-window cache is compacted in, so every row's position keeps its alignment.
const SWA_DROP_STEP: usize = prefill::SWA_KEY_STEP;

/// Rows a sliding-window layer's cache holds: the window, the largest prefill chunk and one drop step of slack,
/// rounded to the drop step, and never more than the context.
fn swa_cap_for(window: usize, chunk_max: usize, ctx: usize) -> usize {
    (window + chunk_max + SWA_DROP_STEP).next_multiple_of(SWA_DROP_STEP).min(ctx)
}

/// The number of leading positions to discard for a forward of `t` tokens at `p0`: `drop` when they all fit in
/// `cap` rows, else the front rounded up to `SWA_DROP_STEP`. Errors when the rows needed would pass the window of
/// the forward's first query, or when a rewind went back to a query whose window starts before the dropped rows.
fn swa_plan(drop: usize, p0: usize, t: usize, cap: usize, window: usize) -> Result<usize> {
    let k_lo = (p0 + 1).saturating_sub(window);
    ensure!(drop <= k_lo, "SWA cache: position {p0} needs rows from {k_lo} on, but the first {drop} are dropped");
    if p0 + t - drop <= cap { return Ok(drop); }
    let to = (p0 + t - cap).div_ceil(SWA_DROP_STEP) * SWA_DROP_STEP;
    ensure!(to <= k_lo, "SWA cache: no room for positions up to {} (cap {cap}, window {window}, drop {drop}, would drop {to})", p0 + t);
    Ok(to)
}

/// The lowest position the resident cache can serve a query at: the rows before `drop` are gone, and a
/// sliding-window query at `p` reads keys from `p + 1 - window` on. `drop` is a multiple of the key step, so
/// the floor is exactly `drop + window - 1`; with nothing dropped yet, every position is servable.
fn serve_floor(drop: usize, window: usize) -> usize {
    if drop == 0 { 0 } else { drop + window - 1 }
}

/// Move the first `used` rows of `b` (of `row` bytes each) down by `d` rows in pieces of `d` rows from the front,
/// so no copy reads a row an earlier piece overwrote.
fn swa_shift(be: &dyn Backend, b: &Buf, row: usize, d: usize, used: usize) -> Result<()> {
    let mut i = d;
    while i < used {
        let n = d.min(used - i);
        be.dtod(b, i * row, b, (i - d) * row, n * row)?;
        i += n;
    }
    Ok(())
}

fn up_t(be: &dyn Backend, m: &Mat) -> Result<GpuTensor> {
    be.upload(&Tensor { ty: m.ty, cols: m.cols, rows: m.rows, data: m.data, scale: m.scale })
}

fn up_v(be: &dyn Backend, v: &[f32]) -> Result<Buf> {
    let b = be.zeros::<f32>(v.len())?;
    be.put(v, &b, 0)?;
    Ok(b)
}

impl GpuG4 {
    pub(super) fn backend_name(&self) -> &'static str { self.be.name() }

    pub(super) fn has_mtp(&self) -> bool { self.mtp.is_some() }

    /// Positions the K/V cache holds.
    pub(super) fn ctx(&self) -> usize { self.ctx }

    /// None unless `STRATA_G4_RESIDENT` is set. `drafter`: the file of `--mtp-model`.
    pub fn open(m: &Gemma4Model, ctx: usize, drafter: Option<&Gguf>) -> Result<Option<GpuG4>> {
        if std::env::var_os("STRATA_G4_RESIDENT").is_none() { return Ok(None); }
        ensure!(std::env::var_os("STRATA_G4_CPU").is_none(), "STRATA_G4_RESIDENT and STRATA_G4_CPU are both set");
        // The control vector is added to the hidden state between the layers, which only the host forward does.
        #[cfg(feature = "cvec")]
        if m.has_cvec() {
            crate::say!("STRATA_G4_RESIDENT: off, the control vector needs the host forward");
            return Ok(None);
        }
        let cfg = &m.cfg;
        // The decode kernels have only been run with up to 32 experts a token.
        ensure!(cfg.n_used <= 32, "STRATA_G4_RESIDENT: {} experts per token, at most 32 supported", cfg.n_used);
        // The K/V cache is sized by `--ctx` (4096 without it, not the trained 262144): full-attention layers allocate
        // that many rows whole, sliding-window layers the smaller ring below.
        let ctx = if crate::CTX.load(std::sync::atomic::Ordering::Relaxed) != 0 { ctx } else { ctx.min(4096) };
        ensure!(cfg.n_embd_pl == 0 && cfg.kv_from == cfg.n_layer, "STRATA_G4_RESIDENT: the E models (PLE, shared K/V) are not supported");
        ensure!(m.rope_freqs.len() == cfg.hd_full / 2, "rope_freqs has {} entries for head size {}", m.rope_freqs.len(), cfg.hd_full);
        // Proportional rope: the first `rot` pairs turn, every other pair has a factor so large it is the identity.
        let rot = m.rope_freqs.iter().take_while(|&&f| f == 1.0).count();
        ensure!(m.rope_freqs[rot..].iter().all(|&f| f >= 1e20), "rope_freqs is not 1 up to a pair and huge after it");
        let kind = std::env::var("STRATA_DS_BACKEND").ok();
        let devices = std::env::var("STRATA_DS_DEVICES").unwrap_or_else(|_| "0".into());
        let device = devices.trim().parse::<usize>().map_err(|_| anyhow::anyhow!("resident Gemma 4 needs a single --device, got {devices}"))?;
        let be = crate::backend::open(kind.as_deref(), device)?;
        // `--vram-margin` when given, else 3 GiB: the K/V cache and scratch are allocated after the weights.
        let margin = match crate::deepseek::mat::dev_margin() { 0 => 3072 << 20, b => b };
        be.set_vram_margin(margin);
        let n_run = m.n_run();
        let has_swa = cfg.swa[..n_run].iter().any(|&s| s);
        ensure!(!has_swa || cfg.window > 0, "STRATA_G4_RESIDENT: sliding-window layers need a positive attention.sliding_window");
        // The largest prefill chunk `prefill_seq` can pass; the sliding-window ring must hold it beside the window.
        let chunk: usize = std::env::var("STRATA_G4_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        let swa_compact = has_swa && std::env::var_os("STRATA_G4_SWA_FULL").is_none();
        let swa_cap = if swa_compact { swa_cap_for(cfg.window, chunk.max(STEP_ROWS).min(ctx), ctx) } else { 0 };
        let (n, nf) = (cfg.n_embd, cfg.n_ff_exp);
        let be_ref: &dyn Backend = be.as_ref();
        let mut layers = vec![];
        let mut exps: Vec<Option<LayerExps>> = vec![];
        for il in 0..n_run {
            let l: &Layer = &m.layers[il];
            let (nkv, hd) = (cfg.n_kv[il], cfg.hd(il));
            let swa = cfg.swa[il];
            let rows = if swa && swa_compact { swa_cap } else { ctx };
            let moe = match (&l.router, &l.gate_up, &l.down_exps) {
                (Some(router), Some(gu), Some(dn)) if cfg.n_expert > 0 => {
                    let s = 1.0 / (n as f32).sqrt();
                    let rs: Vec<f32> = l.router_scale.as_ref().unwrap().iter().map(|w| w * s).collect();
                    // Sound while `GpuG4` lives: the model owns it and borrows the `Gguf` these slices are in.
                    let st = |m: &Mat| unsafe { std::mem::transmute::<Mat<'_>, Mat<'static>>(*m) };
                    exps.push(Some(LayerExps { gate_up: st(gu), down: st(dn), down_scale: l.down_scale.clone().unwrap() }));
                    Some(GMoe {
                        post_ffw_norm_1: up_v(be_ref, l.post_ffw_norm_1.as_ref().unwrap())?,
                        pre_ffw_norm_2: up_v(be_ref, l.pre_ffw_norm_2.as_ref().unwrap())?,
                        post_ffw_norm_2: up_v(be_ref, l.post_ffw_norm_2.as_ref().unwrap())?,
                        router_w: up_v(be_ref, &rs)?,
                        router: up_t(be_ref, router)?,
                        down_scale: up_v(be_ref, l.down_scale.as_ref().unwrap())?,
                    })
                }
                _ => { exps.push(None); None }
            };
            ensure!(moe.is_some() == (cfg.n_expert > 0), "layer {il}: expert tensors missing");
            let kvw = be_ref.kv_words(rows * nkv * hd, hd) * 2;
            let kvv = be_ref.kv_words_v(rows * nkv * hd, hd) * 2;
            let k_row = be_ref.kv_words(nkv * hd, hd) * 2;
            let v_row = be_ref.kv_words_v(nkv * hd, hd) * 2;
            ensure!(kvw == rows * k_row && kvv == rows * v_row, "layer {il}: K/V row size is not uniform over {rows} rows");
            layers.push(GLayer {
                attn_norm: up_v(be_ref, &l.attn_norm)?,
                q_norm: up_v(be_ref, &l.q_norm)?,
                k_norm: up_v(be_ref, &l.k_norm)?,
                wq: up_t(be_ref, &l.wq)?,
                wk: up_t(be_ref, l.wk.as_ref().unwrap())?,
                wv: l.wv.as_ref().map(|w| up_t(be_ref, w)).transpose()?,
                wo: up_t(be_ref, &l.wo)?,
                post_attn_norm: up_v(be_ref, &l.post_attn_norm)?,
                ffn_norm: up_v(be_ref, &l.ffn_norm)?,
                gate: up_t(be_ref, &l.gate)?,
                up: up_t(be_ref, &l.up)?,
                down: up_t(be_ref, &l.down)?,
                post_ffw_norm: up_v(be_ref, &l.post_ffw_norm)?,
                moe,
                kc: be_ref.alloc(kvw)?,
                vc: be_ref.alloc(kvv)?,
                swa,
                rows,
                k_row,
                v_row,
            });
        }
        let nh = cfg.n_head;
        let hd_max = cfg.hd_swa.max(cfg.hd_full);
        let nkv_max = *cfg.n_kv.iter().max().unwrap();
        // the scratch holds a row a token of the step
        let z = |n: usize| be_ref.zeros::<f32>(STEP_ROWS * n);
        let zi = |n: usize| be_ref.zeros::<i32>(STEP_ROWS * n);
        let nff = cfg.n_ff.iter().copied().max().unwrap();
        let k = cfg.n_used.max(1);
        let ty = exps.iter().flatten().next().map_or(String::new(), |l| format!("{:?}", l.gate_up.ty));
        let src = G4Experts { layers: exps, n_expert: cfg.n_expert, n_used: cfg.n_used, nf,
            profile: crate::expert_cache::cache_dir().join(format!("gemma4-profile-{}x{}-{}-{ty}.f32", cfg.n_layer, cfg.n_expert, n)) };
        let g = GpuG4 {
            out_norm: up_v(be_ref, &m.out_norm)?,
            out: up_t(be_ref, &m.tok_embd)?,
            ones: up_v(be_ref, &vec![1.0; hd_max])?,
            step: zi(2)?,
            step_row: zi(2)?,
            drop: 0,
            swa_cap,
            swa_compact,
            x: z(n)?, xn: z(n)?, tmp: z(n)?, tmp2: z(n)?,
            q: z(nh * hd_max)?, q2: z(nh * hd_max)?, k: z(nkv_max * hd_max)?, k2: z(nkv_max * hd_max)?, v: z(nkv_max * hd_max)?, v2: z(nkv_max * hd_max)?,
            ao: z(nh * hd_max)?, part: z(nh * crate::backend::ATT_SPLITS * (hd_max + 2))?,
            g: z(nff)?, u: z(nff)?, mlp: z(n)?, m1: z(n)?, m2: z(n)?,
            rt: z(n)?, logits_r: z(cfg.n_expert.max(1))?, ids: zi(k)?, wts: z(k)?, slots: zi(k)?, wh: z(k)?, mi: z(n)?,
            gu: z(k * 2 * nf.max(1))?, ye: z(k * n)?, moe: z(n)?,
            logits: z(cfg.n_vocab)?,
            layers, ctx, n_run, cache: None, src, worker: None, hits: 0, misses: 0, tokens: 0, reruns: 0,
            adapt_every: std::env::var("STRATA_ADAPT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1),
            adapt_swaps: std::env::var("STRATA_ADAPT_SWAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
            adapt_time: Default::default(), adapt_max: Default::default(), pf: None,
            // before the expert slots, which take what is left
            mtp: drafter.map(|d| mtp::Drafter::new(be_ref, d, m)).transpose().context("MTP drafter")?, normed: None, amax: zi(1)?,
            be,
        };
        let mut g = g;
        // The prefill's scratch before the slots, which take what is left.
        if chunk > 1 {
            let max = |f: fn(&LayerExps) -> &Mat<'static>| g.src.layers.iter().flatten().map(|l| f(l).expert_host(0, cfg.n_expert).data.len()).max().unwrap_or(0);
            let (gub, db) = (max(|l| &l.gate_up), max(|l| &l.down));
            let pf = prefill::Pf::new(g.be.as_ref(), m, chunk.min(ctx), gub, db)
                .with_context(|| format!("prefill scratch of {} tokens (STRATA_G4_CHUNK sets it, 1 = none)", chunk.min(ctx)))?;
            crate::say!("gemma4: prefill scratch {} MB for {} tokens a chunk", pf.bytes() >> 20, chunk.min(ctx));
            g.pf = Some(pf);
        }
        if cfg.n_expert > 0 { g.pool(cfg.n_used, n, margin)?; }
        crate::say!("gemma4: resident decode on {} ({} layers, ctx {ctx}, rope pairs {rot})", g.be.name(), n_run);
        Ok(Some(g))
    }

    /// The expert slots, last, in the VRAM the rest left above the margin (`STRATA_EXPERT_MB` sets the budget, 0: every
    /// expert on the CPU), and the CPU worker unless every expert got a slot.
    fn pool(&mut self, k: usize, n: usize, margin: usize) -> Result<()> {
        let be = self.be.as_ref();
        // The mailbox is device memory on Vulkan (BAR): its room comes off the budget.
        let mb_bytes = 4 * crate::cpu_worker::Mailbox::new(k, n).stride() * self.n_run + (64 << 20);
        let budget = match std::env::var("STRATA_EXPERT_MB").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(mb) => mb << 20,
            None => be.mem_info()?.0.saturating_sub(margin + mb_bytes),
        };
        let t = std::time::Instant::now();
        let cache = ExpertCache::new(&self.src, be, budget, margin, 0..self.n_run)?;
        for il in 0..self.n_run {
            let lx = cache.layer(il).context("a layer without expert slots")?;
            // gpu.rs reads gate and up of a slot as one matrix of 2 * nf rows
            ensure!(lx.mats[1].off == lx.mats[0].bytes, "layer {il}: the up half of gate_up does not follow its gate half in a slot");
        }
        crate::say!("gemma4: {} of {} experts in {} MB of VRAM slots ({:.1} s)", cache.resident_count(), cache.total_experts(),
            cache.slot_bytes_total() >> 20, t.elapsed().as_secs_f64());
        if !(cache.fully_resident() && be.moe_mailbox_optional()) {
            let host = G4Host { layers: self.src.layers.clone(), n_expert: self.src.n_expert, nf: self.src.nf, n, y: vec![] };
            self.worker = Some(CpuWorker::with(be, k, n, (0..self.n_run).collect(), move || host)?);
        }
        self.cache = Some(cache);
        Ok(())
    }

    /// Make room for the `t` positions `p0..` in the sliding-window caches: when they pass `swa_cap`, move the rows
    /// still needed down by `d` (a multiple of `SWA_DROP_STEP`, so a quantized row keeps its alignment) and record
    /// the drop. `p0 == 0` starts a new sequence and resets the drop.
    fn compact_swa(&mut self, p0: usize, t: usize, window: usize) -> Result<()> {
        Self::compact_swa_parts(&mut self.drop, &self.layers, self.be.as_ref(), self.swa_compact, self.swa_cap, p0, t, window)
    }

    /// The lowest position the resident cache can serve a query at, see `serve_floor`.
    pub(super) fn serve_floor(&self, window: usize) -> usize { serve_floor(self.drop, window) }

    #[allow(clippy::too_many_arguments)]
    fn compact_swa_parts(drop: &mut usize, layers: &[GLayer], be: &dyn Backend, swa_compact: bool, swa_cap: usize,
                         p0: usize, t: usize, window: usize) -> Result<()> {
        if p0 == 0 { *drop = 0; }
        if !swa_compact { return Ok(()); }
        let new_drop = swa_plan(*drop, p0, t, swa_cap, window)?;
        let d = new_drop - *drop;
        if d > 0 {
            let used = p0 - *drop;
            for l in layers.iter().filter(|l| l.swa && l.rows == swa_cap) {
                for (b, row) in [(&l.kc, l.k_row), (&l.vc, l.v_row)] {
                    swa_shift(be, b, row, d, used)?;
                }
            }
            *drop = new_drop;
        }
        Ok(())
    }

    /// Routed picks found in a slot, picks computed on the CPU, and steps run again, since the load.
    pub fn stats(&self) -> [usize; 3] { [self.hits, self.misses, self.reruns] }

    /// The tokens at positions `pos..` (`x`: their scaled embeddings, a row each, at most `STEP_ROWS`), each attending
    /// to the ones before it. The logits, or the argmax, of every row as `want` says; the other is empty. A caller that
    /// rejects the last rows goes on from an earlier position: their K/V rows are written over, and the caches keep the
    /// window of the first row.
    pub fn step(&mut self, m: &Gemma4Model, x: &[f32], pos: usize, want: Want) -> Result<(Vec<f32>, Vec<u32>)> {
        let t = x.len() / m.cfg.n_embd;
        ensure!((1..=STEP_ROWS).contains(&t), "resident decode: {t} rows in a step (1 to {STEP_ROWS})");
        ensure!(pos + t <= self.ctx, "resident decode: position {} is past the {} reserved for the K/V cache", pos + t - 1, self.ctx);
        // Once, before the retry loop: a retried step must not shift the cache twice.
        self.compact_swa(pos, t, m.cfg.window)?;
        self.normed = None;
        let dump = std::env::var_os("STRATA_G4_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some();
        let mut last = None;
        let out = loop {
            let seq = self.worker.as_mut().map_or(0, |w| w.begin());
            let out = self.run(m, x, pos, want, seq)?;
            // A Vulkan combine gave up waiting for the CPU worker (a cold drive) and the rest of the submission was
            // skipped. A step runs again whole from its embeddings: its K/V stores write the same rows.
            if !self.be.stalled() { break out; }
            ensure!(!dump, "a MoE combine gave up waiting for the CPU worker in a STRATA_G4_DUMP run");
            let w = self.worker.as_ref().context("a MoE combine gave up waiting, but there is no CPU worker")?;
            let il = w.stalled_layer().context("a MoE combine gave up waiting, but no layer says so")?;
            ensure!(last != Some(il), "moe_combine: the GPU does not see the CPU expert worker's answers. On an AMD RX 9000 \
                (RDNA4) GPU set radv_device_coherent_memory=true in the environment");
            last = Some(il);
            self.reruns += 1;
            w.wait_done(il)?;
        };
        if want != Want::Nothing { self.normed = Some((pos, t)); }
        // Every row counts, rejected ones too: a step reads the experts of its drafts whether they are kept or not.
        self.tokens += t;
        if let (Some(cache), Some(w)) = (self.cache.as_mut(), self.worker.as_ref()) {
            for il in 0..self.n_run {
                let r = w.routing(il);
                let hit = r.iter().filter(|p| p.2 >= 0).count();
                self.hits += hit;
                self.misses += r.len() - hit;
                cache.record(il, &r.iter().map(|p| p.0).collect::<Vec<_>>());
            }
            // Between steps, with the queue idle: the slots a swap overwrites are read by nothing.
            if (self.tokens - t) / self.adapt_every < self.tokens / self.adapt_every {
                let t = std::time::Instant::now();
                cache.adapt(&self.src, self.be.as_ref(), self.adapt_swaps)?;
                self.adapt_time += t.elapsed();
                self.adapt_max = self.adapt_max.max(t.elapsed());
            }
        }
        Ok(out)
    }

    fn run(&self, m: &Gemma4Model, x: &[f32], pos: usize, want: Want, seq: u32) -> Result<(Vec<f32>, Vec<u32>)> {
        let cfg = &m.cfg;
        let (n, nf, eps, nh, nk) = (cfg.n_embd, cfg.n_ff_exp, cfg.eps, cfg.n_head, cfg.n_used);
        let t = x.len() / n;
        let be = self.be.as_ref();
        let steps = |p0: usize| (p0..p0 + t).flat_map(|p| [p as i32, seq as i32]).collect::<Vec<_>>();
        be.put(&steps(pos), &self.step, 0)?;
        be.put(&steps(pos - self.drop), &self.step_row, 0)?;
        be.put(x, &self.x, 0)?;
        let rot = m.rope_freqs.iter().take_while(|&&f| f == 1.0).count();
        // as `gq_min` of `gpu_model`: rows on both sides of the switch leave the choice to the kernels
        let gq = { let g = att_gqa_min(); if pos + t < g as usize { i32::MAX } else if pos + 1 >= g as usize { 0 } else { g } };
        let a = |b: &Buf| b.addr();
        let step = a(&self.step);
        let step_row = a(&self.step_row);
        let mv = |w: &GpuTensor, x: &Buf, y: &Buf| if t == 1 { be.gemv(w, a(x), a(y)) } else { be.gemvn(w, a(x), w.cols, a(y), w.rows, t) };
        // test aid: STRATA_G4_DUMP writes the host forward's trace points from the card, one sync each
        let dump = std::env::var_os("STRATA_G4_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some();
        let tr = |name: &str, il: usize, b: &Buf, n: usize| -> Result<()> {
            if dump { be.sync()?; m.tr(name, il as i32, &be.get::<f32>(b, 0, t * n)?); }
            Ok(())
        };
        for il in 0..self.n_run {
            let l = &self.layers[il];
            let (nkv, hd, swa) = (cfg.n_kv[il], cfg.hd(il), cfg.swa[il]);
            let (base, hi, n_rot) = if swa { (cfg.base_swa, hd / 2, hd) } else { (cfg.base_full, rot, hd) };
            let ml = &m.layers[il];
            // attention
            be.rms_norm(a(&self.x), n, a(&l.attn_norm), a(&self.xn), n, n, t, eps)?;
            mv(&l.wq, &self.xn, &self.q)?;
            mv(&l.wk, &self.xn, &self.k)?;
            match &l.wv {
                Some(wv) => mv(wv, &self.xn, &self.v)?,
                None => be.dtod(&self.k, 0, &self.v, 0, 4 * t * nkv * hd)?,
            }
            be.rms_norm(a(&self.q), hd, a(&l.q_norm), a(&self.q2), hd, hd, t * nh, eps)?;
            be.rms_norm(a(&self.k), hd, a(&l.k_norm), a(&self.k2), hd, hd, t * nkv, eps)?;
            be.rms_norm(a(&self.v), hd, a(&self.ones), a(&self.v2), hd, hd, t * nkv, eps)?;
            be.rope_pairs(a(&self.q2), hd, t * nh, nh, n_rot, step, base, 0, hi)?;
            be.rope_pairs(a(&self.k2), hd, t * nkv, nkv, n_rot, step, base, 0, hi)?;
            // A compacted sliding layer stores and attends in cache rows (`step_row`); `STRATA_G4_SWA_FULL` and a
            // layout without a ring keep the absolute step, where no row has been dropped.
            let compacted = swa && self.swa_compact;
            let (store_step, att_step) = if compacted { (step_row, step_row) } else { (step, step) };
            be.kv_store(a(&self.k2), a(&self.v2), a(&l.kc), a(&l.vc), nkv * hd, t, store_step, hd)?;
            let win = if swa { cfg.window } else { 0 };
            be.attn_decode_gq(a(&self.q2), a(&l.kc), a(&l.vc), 0, a(&self.ao), a(&self.part), att_step, nh, nkv, hd, 1.0, gq, t, 0, win)?;
            mv(&l.wo, &self.ao, &self.tmp)?;
            be.rms_norm(a(&self.tmp), n, a(&l.post_attn_norm), a(&self.tmp2), n, n, t, eps)?;
            be.add(a(&self.x), a(&self.tmp2), t * n)?;
            tr("attn_out", il, &self.x, n)?;
            // dense FFN
            let nff = cfg.n_ff[il];
            be.rms_norm(a(&self.x), n, a(&l.ffn_norm), a(&self.xn), n, n, t, eps)?;
            mv(&l.gate, &self.xn, &self.g)?;
            mv(&l.up, &self.xn, &self.u)?;
            be.geglu(a(&self.g), nff, a(&self.u), nff, nff, t)?;
            mv(&l.down, &self.g, &self.mlp)?;
            match &l.moe {
                None => be.rms_norm(a(&self.mlp), n, a(&l.post_ffw_norm), a(&self.tmp2), n, n, t, eps)?,
                Some(mo) => {
                    be.rms_norm(a(&self.mlp), n, a(&mo.post_ffw_norm_1), a(&self.m1), n, n, t, eps)?;
                    be.rms_norm(a(&self.x), n, a(&mo.router_w), a(&self.rt), n, n, t, eps)?;
                    mv(&mo.router, &self.rt, &self.logits_r)?;
                    tr("ffn_moe_logits", il, &self.logits_r, cfg.n_expert)?;
                    // The route copies `mi` to the CPU worker when an expert missed.
                    be.rms_norm(a(&self.x), n, a(&mo.pre_ffw_norm_2), a(&self.mi), n, n, t, eps)?;
                    let cache = self.cache.as_ref().context("expert layer without slots")?;
                    let lx = cache.layer(il).context("expert layer without slots")?;
                    let (mb, h_off, y_off) = match &self.worker {
                        Some(w) => (w.dev() + (4 * il * w.layout().stride()) as u64, w.layout().h(), w.layout().y()),
                        None => (0, 0, 0),
                    };
                    be.moe_route(a(&self.logits_r), cfg.n_expert, nk, 0.0, lx.table_dev.addr(), a(&self.ids), a(&self.wts), a(&self.slots),
                        a(&self.wh), a(&self.mi), mb, n, h_off, step, t, 0, false, 0, 0)?;
                    // The weights of the slots' experts times their down scale (the worker scales its own).
                    be.gather_mul(a(&self.wh), a(&self.ids), a(&mo.down_scale), t * nk)?;
                    let [(wg, sg), _, (wd, sd)] = cache.mat_addrs(lx);
                    let [mg, _, md] = lx.mats;
                    be.moe_gemv(mg.ty, 2 * nf, mg.cols, wg, sg, a(&self.slots), t * nk, a(&self.mi), n, nk, a(&self.gu), None, 0)?;
                    be.geglu(a(&self.gu), 2 * nf, a(&self.gu) + 4 * nf as u64, 2 * nf, nf, t * nk)?;
                    // a row picks an expert once, so at most t slots share one
                    be.moe_gemv_dup(md.ty, md.rows, md.cols, wd, sd, a(&self.slots), t * nk, a(&self.gu), 2 * nf, 1, a(&self.ye), None, 0, t)?;
                    be.memset(&self.moe)?;
                    be.moe_combine(a(&self.moe), a(&self.ye), a(&self.wh), nk, 0, 0, mb, y_off, step, a(&self.slots), n, t)?;
                    be.rms_norm(a(&self.moe), n, a(&mo.post_ffw_norm_2), a(&self.m2), n, n, t, eps)?;
                    tr("ffn_mlp", il, &self.m1, n)?;
                    tr("ffn_moe", il, &self.m2, n)?;
                    be.add(a(&self.m1), a(&self.m2), t * n)?;
                    be.rms_norm(a(&self.m1), n, a(&l.post_ffw_norm), a(&self.tmp2), n, n, t, eps)?;
                }
            }
            be.add_scale(a(&self.x), a(&self.tmp2), t * n, ml.out_scale)?;
            tr("l_out", il, &self.x, n)?;
        }
        if want == Want::Nothing { be.sync()?; return Ok((vec![], vec![])); }
        be.rms_norm(a(&self.x), n, a(&self.out_norm), a(&self.xn), n, n, t, eps)?;
        mv(&self.out, &self.xn, &self.logits)?;
        if cfg.softcap > 0.0 { be.softcap(a(&self.logits), t * cfg.n_vocab, cfg.softcap)?; }
        if want == Want::Argmax {
            be.argmax_rows(a(&self.logits), cfg.n_vocab, t, a(&self.amax))?;
            be.sync()?;
            return Ok((vec![], be.get::<i32>(&self.amax, 0, t)?.iter().map(|&i| i as u32).collect()));
        }
        be.sync()?;
        Ok((be.get::<f32>(&self.logits, 0, t * cfg.n_vocab)?, vec![]))
    }
}

impl Drop for GpuG4 {
    fn drop(&mut self) {
        // The worker first: it reads the mapped experts and writes the mailbox.
        self.worker = None;
        let Some(cache) = &self.cache else { return };
        let picks = self.hits + self.misses;
        if picks > 0 {
            crate::say!("gemma4: experts {:.1}% in VRAM over {} tokens ({} swaps in {:.0} ms, the longest adapt {:.1} ms)", 100.0 * self.hits as f64 / picks as f64,
                self.tokens, cache.swaps, self.adapt_time.as_secs_f64() * 1e3, self.adapt_max.as_secs_f64() * 1e3);
        }
        if let Err(e) = cache.save_profile() { crate::say!("gemma4: expert profile not saved: {e:#}"); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The floor is exactly where a query's window stops reaching into the dropped rows: one position below it
    /// the window starts at `drop - SWA_KEY_STEP`, one above it at `drop` itself.
    #[test]
    fn serve_floor_is_the_first_servable_position() {
        assert_eq!(serve_floor(0, 1024), 0);
        assert_eq!(serve_floor(256, 1024), 1279);
        assert_eq!(serve_floor(128, 512), 639);
        for &(drop, window) in &[(0usize, 1024usize), (256, 1024), (128, 512), (1152, 1024)] {
            let floor = serve_floor(drop, window);
            let k_lo = |p: usize| (p + 1).saturating_sub(window) / SWA_DROP_STEP * SWA_DROP_STEP;
            assert!(k_lo(floor) >= drop, "floor {floor} serves below drop {drop}");
            assert!(floor == 0 || k_lo(floor - 1) < drop, "floor {floor} is not the first servable position");
        }
    }

    /// The sliding-window compaction planner keeps the window of every forward's first query and never drops a row
    /// a later query needs, at the ring's size and over a long run of chunks and single tokens.
    #[test]
    fn swa_plan_keeps_the_window_of_the_first_query() {
        for &(window, chunk, ctx) in &[(1024usize, 256usize, 4096usize), (1024, 512, 16384), (1024, 1, 2048), (512, 256, 512)] {
            let cap = swa_cap_for(window, chunk.max(1).min(ctx), ctx);
            assert!(cap >= window + chunk.max(1).min(ctx) || cap == ctx, "cap {cap} for window {window} chunk {chunk} ctx {ctx}");
            assert_eq!(cap % SWA_DROP_STEP, 0, "cap {cap} is not a multiple of the drop step");
            let mut drop = 0usize;
            let mut p0 = 0usize;
            let mut last_shift = None;
            while p0 + chunk <= ctx {
                if p0 == 0 { drop = 0; }
                let t = chunk.min(ctx - p0);
                let next = swa_plan(drop, p0, t, cap, window).unwrap();
                if next != drop {
                    assert_eq!(next % SWA_DROP_STEP, 0);
                    assert!(next > drop);
                    let k_lo = (p0 + 1).saturating_sub(window);
                    assert!(next <= k_lo, "drop {next} passes k_lo {k_lo} at p0 {p0}");
                    if let Some(prev) = last_shift { assert!(p0 - prev >= SWA_DROP_STEP, "shifts closer than the drop step at {p0}"); }
                    last_shift = Some(p0);
                }
                drop = next;
                // every position a query of this forward reads must still be in the buffer
                assert!(p0 + t - drop <= cap, "positions {}..{} do not fit cap {cap} at drop {drop}", p0, p0 + t);
                p0 += t;
            }
            // a single forward larger than the ring minus the window cannot be placed: refuse rather than drop a needed row
            assert!(swa_plan(0, 0, cap + 1, cap, window).is_err());
        }
        assert_eq!(swa_cap_for(1024, 256, 4096), 1408);
        assert_eq!(swa_cap_for(1024, 256, 1024), 1024);
        assert!(swa_plan(0, 100, 1, 1408, 1024).is_ok());
        assert!(swa_plan(0, 0, 1409, 1408, 1024).is_err());
        assert_eq!(swa_plan(0, 1500, 1, 1408, 1024).unwrap(), 128);
        // three rows that compact at their first one, then a rewind to any of them: the window is still there
        assert_eq!(swa_plan(0, 1406, 3, 1408, 1024).unwrap(), 128);
        for p in 1407..1409 { assert_eq!(swa_plan(128, p, 3, 1408, 1024).unwrap(), 128); }
        // a rewind past the dropped rows' window is refused, not run on a shorter window
        assert_eq!(swa_plan(128, 1151, 1, 1408, 1024).unwrap(), 128);
        assert!(swa_plan(128, 1150, 1, 1408, 1024).is_err());
    }

    /// K/V rows of a quantized cache are a whole number of storage words per position (compaction copies rows whole;
    /// a mode whose row does not divide the buffer would break the row offsets).
    #[test]
    fn kv_row_bytes_divide_the_cache() {
        for &mode in &[0u32, 1, 2, 3, 4, 5, 6, 7] {
            if crate::cuda::kv_turbo(mode) { continue; } // turbo caches are not the Gemma resident layout
            for &(nkv, hd) in &[(8usize, 256usize), (2, 512), (4, 128)] {
                let rows = 1408usize;
                let words = crate::cuda::kv_mode_words(mode, rows * nkv * hd, hd);
                let per_row = crate::cuda::kv_mode_words(mode, nkv * hd, hd);
                assert_eq!(words, rows * per_row, "mode {mode} nkv {nkv} hd {hd}: {words} != {rows} * {per_row}");
            }
        }
    }
}
