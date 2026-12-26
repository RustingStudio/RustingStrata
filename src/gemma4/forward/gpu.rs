//! Resident decode for Gemma 4 (`STRATA_G4_RESIDENT=1`): one token is a chain of `Backend` ops on the card, with a
//! single readback of the logits. The host forward in `../forward.rs` stays the reference. The routed experts live in
//! Qwen's slot pool (`expert_cache`), as many as fit beside the other weights; the ones that do not are computed by
//! the CPU worker of `cpu_worker` from the mapped file while the card runs the resident ones, and `moe_combine` adds
//! its answer. A prompt goes through `gpu_prefill.rs` in chunks. Limits: no PLE or shared-KV layers (the E models),
//! and the K/V cache is f16 for the whole context (`STRATA_G4_LAYERS=N` runs only the first N layers).
use super::{Gemma4Model, Layer};
use crate::backend::{Backend, Buf, GpuTensor, att_gqa_min};
use crate::cpu_worker::{CpuWorker, HostExperts};
use crate::deepseek::mat::Mat;
use crate::expert_cache::{ExpertCache, ExpertSource};
use crate::weights::Tensor;
use anyhow::{Context, Result, ensure};

#[path = "gpu_prefill.rs"]
mod prefill;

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
    fn one(&mut self, il: usize, h: &[f32], sel: &[(usize, f32)]) -> &[f32] {
        let (n, ne) = (self.n, self.n_expert);
        self.y.clear();
        self.y.resize(n, 0.0);
        let Some(l) = &self.layers[il] else { return &self.y };
        if sel.is_empty() { return &self.y; }
        let mats: Vec<(Mat, Mat)> = sel.iter().map(|&(e, _)| (l.gate_up.expert_host(e, ne), l.down.expert_host(e, ne))).collect();
        let dv = super::cpu_experts(&mats, h, self.nf, n);
        for (d, &(e, w)) in dv.chunks_exact(n).zip(sel) {
            let sc = w * l.down_scale[e];
            self.y.iter_mut().zip(d).for_each(|(y, d)| *y += sc * d);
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
    /// i32 [position, 0]
    step: Buf,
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
    adapt_every: usize,
    adapt_swaps: usize,
    /// Time spent in `adapt` (the swaps' copies), for the end-of-run line.
    adapt_time: std::time::Duration,
    adapt_max: std::time::Duration,
    /// The prefill's scratch and expert staging; None with `STRATA_G4_CHUNK=1`.
    pf: Option<prefill::Pf>,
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
    /// None unless `STRATA_G4_RESIDENT` is set.
    pub fn open(m: &Gemma4Model, ctx: usize) -> Result<Option<GpuG4>> {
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
        // The K/V cache of every layer is allocated whole: `--ctx`, and 4096 without it (not the trained 262144).
        let ctx = if crate::CTX.load(std::sync::atomic::Ordering::Relaxed) != 0 { ctx } else { ctx.min(4096) };
        ensure!(cfg.n_embd_pl == 0 && cfg.kv_from == cfg.n_layer, "STRATA_G4_RESIDENT: the E models (PLE, shared K/V) are not supported");
        ensure!(m.rope_freqs.len() == cfg.hd_full / 2, "rope_freqs has {} entries for head size {}", m.rope_freqs.len(), cfg.hd_full);
        // Proportional rope: the first `rot` pairs turn, every other pair has a factor so large it is the identity.
        let rot = m.rope_freqs.iter().take_while(|&&f| f == 1.0).count();
        ensure!(m.rope_freqs[rot..].iter().all(|&f| f >= 1e20), "rope_freqs is not 1 up to a pair and huge after it");
        let kind = std::env::var("STRATA_DS_BACKEND").ok();
        let be = crate::backend::open(kind.as_deref(), 0)?;
        // `--vram-margin` when given, else 3 GiB: the K/V cache and scratch are allocated after the weights.
        let margin = match crate::deepseek::mat::dev_margin() { 0 => 3072 << 20, b => b };
        be.set_vram_margin(margin);
        let n_run = m.n_run();
        let (n, nf) = (cfg.n_embd, cfg.n_ff_exp);
        let be_ref: &dyn Backend = be.as_ref();
        let mut layers = vec![];
        let mut exps: Vec<Option<LayerExps>> = vec![];
        for il in 0..n_run {
            let l: &Layer = &m.layers[il];
            let (nkv, hd) = (cfg.n_kv[il], cfg.hd(il));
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
            let kvw = be_ref.kv_words(ctx * nkv * hd, hd) * 2;
            let kvv = be_ref.kv_words_v(ctx * nkv * hd, hd) * 2;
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
            });
        }
        let nh = cfg.n_head;
        let hd_max = cfg.hd_swa.max(cfg.hd_full);
        let nkv_max = *cfg.n_kv.iter().max().unwrap();
        let z = |n: usize| be_ref.zeros::<f32>(n);
        let nff = cfg.n_ff.iter().copied().max().unwrap();
        let k = cfg.n_used.max(1);
        let ty = exps.iter().flatten().next().map_or(String::new(), |l| format!("{:?}", l.gate_up.ty));
        let src = G4Experts { layers: exps, n_expert: cfg.n_expert, n_used: cfg.n_used, nf,
            profile: crate::expert_cache::cache_dir().join(format!("gemma4-profile-{}x{}-{}-{ty}.f32", cfg.n_layer, cfg.n_expert, n)) };
        let g = GpuG4 {
            out_norm: up_v(be_ref, &m.out_norm)?,
            out: up_t(be_ref, &m.tok_embd)?,
            ones: up_v(be_ref, &vec![1.0; hd_max])?,
            step: be_ref.zeros::<i32>(2)?,
            x: z(n)?, xn: z(n)?, tmp: z(n)?, tmp2: z(n)?,
            q: z(nh * hd_max)?, q2: z(nh * hd_max)?, k: z(nkv_max * hd_max)?, k2: z(nkv_max * hd_max)?, v: z(nkv_max * hd_max)?, v2: z(nkv_max * hd_max)?,
            ao: z(nh * hd_max)?, part: z(nh * crate::backend::ATT_SPLITS * (hd_max + 2))?,
            g: z(nff)?, u: z(nff)?, mlp: z(n)?, m1: z(n)?, m2: z(n)?,
            rt: z(n)?, logits_r: z(cfg.n_expert.max(1))?, ids: be_ref.zeros::<i32>(k)?, wts: z(k)?, slots: be_ref.zeros::<i32>(k)?, wh: z(k)?, mi: z(n)?,
            gu: z(k * 2 * nf.max(1))?, ye: z(k * n)?, moe: z(n)?,
            logits: z(cfg.n_vocab)?,
            layers, ctx, n_run, cache: None, src, worker: None, hits: 0, misses: 0, tokens: 0,
            adapt_every: std::env::var("STRATA_ADAPT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(8).max(1),
            adapt_swaps: std::env::var("STRATA_ADAPT_SWAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(64),
            adapt_time: Default::default(), adapt_max: Default::default(), pf: None,
            be,
        };
        let mut g = g;
        // The prefill's scratch before the slots, which take what is left.
        let chunk: usize = std::env::var("STRATA_G4_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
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
        let mb_bytes = 4 * crate::cpu_worker::Mailbox::new(k, n).stride * self.n_run + (64 << 20);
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

    /// One token at position `pos` (the host forward's `x` is its scaled embedding). The logits when `want`.
    pub fn step(&mut self, m: &Gemma4Model, x: &[f32], pos: usize, want: bool) -> Result<Vec<f32>> {
        ensure!(pos < self.ctx, "resident decode: position {pos} is past the {} reserved for the K/V cache", self.ctx);
        let dump = std::env::var_os("STRATA_G4_DUMP").is_some();
        let mut last = None;
        let logits = loop {
            let seq = self.worker.as_mut().map_or(0, |w| w.begin());
            let logits = self.run(m, x, pos, want, seq)?;
            // A Vulkan combine gave up waiting for the CPU worker (a cold drive) and the rest of the submission was
            // skipped. A token runs again whole from its embedding: its K/V stores write the same rows.
            if !self.be.stalled() { break logits; }
            ensure!(!dump, "a MoE combine gave up waiting for the CPU worker in a STRATA_G4_DUMP run");
            let w = self.worker.as_ref().context("a MoE combine gave up waiting, but there is no CPU worker")?;
            let il = w.stalled_layer().context("a MoE combine gave up waiting, but no layer says so")?;
            ensure!(last != Some(il), "moe_combine: the GPU does not see the CPU expert worker's answers. On an AMD RX 9000 \
                (RDNA4) GPU set radv_device_coherent_memory=true in the environment");
            last = Some(il);
            w.wait_done(il)?;
        };
        self.tokens += 1;
        if let (Some(cache), Some(w)) = (self.cache.as_mut(), self.worker.as_ref()) {
            for il in 0..self.n_run {
                let r = w.routing(il);
                let hit = r.iter().filter(|p| p.2 >= 0).count();
                self.hits += hit;
                self.misses += r.len() - hit;
                cache.record(il, &r.iter().map(|p| p.0).collect::<Vec<_>>());
            }
            // Between tokens, with the queue idle: the slots a swap overwrites are read by nothing.
            if self.tokens % self.adapt_every == 0 {
                let t = std::time::Instant::now();
                cache.adapt(&self.src, self.be.as_ref(), self.adapt_swaps)?;
                self.adapt_time += t.elapsed();
                self.adapt_max = self.adapt_max.max(t.elapsed());
            }
        }
        Ok(logits)
    }

    fn run(&self, m: &Gemma4Model, x: &[f32], pos: usize, want: bool, seq: u32) -> Result<Vec<f32>> {
        let cfg = &m.cfg;
        let (n, nf, eps, nh, nk) = (cfg.n_embd, cfg.n_ff_exp, cfg.eps, cfg.n_head, cfg.n_used);
        let be = self.be.as_ref();
        be.put(&[pos as i32, seq as i32], &self.step, 0)?;
        be.put(x, &self.x, 0)?;
        let rot = m.rope_freqs.iter().take_while(|&&f| f == 1.0).count();
        let gq = { let t = att_gqa_min(); if pos + 1 < t as usize { i32::MAX } else { 0 } };
        let a = |b: &Buf| b.addr();
        let step = a(&self.step);
        // test aid: STRATA_G4_DUMP writes the host forward's trace points from the card, one sync each
        let dump = std::env::var_os("STRATA_G4_DUMP").is_some();
        let tr = |name: &str, il: usize, b: &Buf, n: usize| -> Result<()> {
            if dump { be.sync()?; m.tr(name, il as i32, &be.get::<f32>(b, 0, n)?); }
            Ok(())
        };
        for il in 0..self.n_run {
            let l = &self.layers[il];
            let (nkv, hd, swa) = (cfg.n_kv[il], cfg.hd(il), cfg.swa[il]);
            let (base, hi, n_rot) = if swa { (cfg.base_swa, hd / 2, hd) } else { (cfg.base_full, rot, hd) };
            let ml = &m.layers[il];
            // attention
            be.rms_norm(a(&self.x), n, a(&l.attn_norm), a(&self.xn), n, n, 1, eps)?;
            be.gemv(&l.wq, a(&self.xn), a(&self.q))?;
            be.gemv(&l.wk, a(&self.xn), a(&self.k))?;
            match &l.wv {
                Some(wv) => be.gemv(wv, a(&self.xn), a(&self.v))?,
                None => be.dtod(&self.k, 0, &self.v, 0, 4 * nkv * hd)?,
            }
            be.rms_norm(a(&self.q), hd, a(&l.q_norm), a(&self.q2), hd, hd, nh, eps)?;
            be.rms_norm(a(&self.k), hd, a(&l.k_norm), a(&self.k2), hd, hd, nkv, eps)?;
            be.rms_norm(a(&self.v), hd, a(&self.ones), a(&self.v2), hd, hd, nkv, eps)?;
            be.rope_pairs(a(&self.q2), hd, nh, nh, n_rot, step, base, 0, hi)?;
            be.rope_pairs(a(&self.k2), hd, nkv, nkv, n_rot, step, base, 0, hi)?;
            be.kv_store(a(&self.k2), a(&self.v2), a(&l.kc), a(&l.vc), nkv * hd, 1, step, hd)?;
            let win = if swa { cfg.window } else { 0 };
            be.attn_decode_gq(a(&self.q2), a(&l.kc), a(&l.vc), 0, a(&self.ao), a(&self.part), step, nh, nkv, hd, 1.0, gq, 1, 0, win)?;
            be.gemv(&l.wo, a(&self.ao), a(&self.tmp))?;
            be.rms_norm(a(&self.tmp), n, a(&l.post_attn_norm), a(&self.tmp2), n, n, 1, eps)?;
            be.add(a(&self.x), a(&self.tmp2), n)?;
            tr("attn_out", il, &self.x, n)?;
            // dense FFN
            let nff = cfg.n_ff[il];
            be.rms_norm(a(&self.x), n, a(&l.ffn_norm), a(&self.xn), n, n, 1, eps)?;
            be.gemv(&l.gate, a(&self.xn), a(&self.g))?;
            be.gemv(&l.up, a(&self.xn), a(&self.u))?;
            be.geglu(a(&self.g), nff, a(&self.u), nff, nff, 1)?;
            be.gemv(&l.down, a(&self.g), a(&self.mlp))?;
            match &l.moe {
                None => be.rms_norm(a(&self.mlp), n, a(&l.post_ffw_norm), a(&self.tmp2), n, n, 1, eps)?,
                Some(mo) => {
                    be.rms_norm(a(&self.mlp), n, a(&mo.post_ffw_norm_1), a(&self.m1), n, n, 1, eps)?;
                    be.rms_norm(a(&self.x), n, a(&mo.router_w), a(&self.rt), n, n, 1, eps)?;
                    be.gemv(&mo.router, a(&self.rt), a(&self.logits_r))?;
                    tr("ffn_moe_logits", il, &self.logits_r, cfg.n_expert)?;
                    // The route copies `mi` to the CPU worker when an expert missed.
                    be.rms_norm(a(&self.x), n, a(&mo.pre_ffw_norm_2), a(&self.mi), n, n, 1, eps)?;
                    let cache = self.cache.as_ref().context("expert layer without slots")?;
                    let lx = cache.layer(il).context("expert layer without slots")?;
                    let (mb, h_off, y_off) = match &self.worker {
                        Some(w) => (w.dev + (4 * il * w.layout.stride) as u64, w.layout.h, w.layout.y),
                        None => (0, 0, 0),
                    };
                    be.moe_route(a(&self.logits_r), cfg.n_expert, nk, 0.0, lx.table_dev.addr(), a(&self.ids), a(&self.wts), a(&self.slots),
                        a(&self.wh), a(&self.mi), mb, n, h_off, step, 1, 0, false, 0, 0)?;
                    // The weights of the slots' experts times their down scale (the worker scales its own).
                    be.gather_mul(a(&self.wh), a(&self.ids), a(&mo.down_scale), nk)?;
                    let [(wg, sg), _, (wd, sd)] = cache.mat_addrs(lx);
                    let [mg, _, md] = lx.mats;
                    be.moe_gemv(mg.ty, 2 * nf, mg.cols, wg, sg, a(&self.slots), nk, a(&self.mi), n, nk, a(&self.gu), None, 0)?;
                    be.geglu(a(&self.gu), 2 * nf, a(&self.gu) + 4 * nf as u64, 2 * nf, nf, nk)?;
                    be.moe_gemv(md.ty, md.rows, md.cols, wd, sd, a(&self.slots), nk, a(&self.gu), 2 * nf, 1, a(&self.ye), None, 0)?;
                    be.memset(&self.moe)?;
                    be.moe_combine(a(&self.moe), a(&self.ye), a(&self.wh), nk, 0, 0, mb, y_off, step, a(&self.slots), n, 1)?;
                    be.rms_norm(a(&self.moe), n, a(&mo.post_ffw_norm_2), a(&self.m2), n, n, 1, eps)?;
                    tr("ffn_mlp", il, &self.m1, n)?;
                    tr("ffn_moe", il, &self.m2, n)?;
                    be.add(a(&self.m1), a(&self.m2), n)?;
                    be.rms_norm(a(&self.m1), n, a(&l.post_ffw_norm), a(&self.tmp2), n, n, 1, eps)?;
                }
            }
            be.add_scale(a(&self.x), a(&self.tmp2), n, ml.out_scale)?;
            tr("l_out", il, &self.x, n)?;
        }
        if !want { be.sync()?; return Ok(vec![]); }
        be.rms_norm(a(&self.x), n, a(&self.out_norm), a(&self.xn), n, n, 1, eps)?;
        be.gemv(&self.out, a(&self.xn), a(&self.logits))?;
        if cfg.softcap > 0.0 { be.softcap(a(&self.logits), cfg.n_vocab, cfg.softcap)?; }
        be.sync()?;
        be.get::<f32>(&self.logits, 0, cfg.n_vocab)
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
