//! Resident decode for Gemma 4 (`STRATA_G4_RESIDENT=1`): one token is a chain of `Backend` ops on the card, with a
//! single readback of the logits. The host forward in `../forward.rs` stays the reference. Limits of this first
//! cut: all weights of the layers that run must fit in VRAM (`STRATA_G4_LAYERS=N` runs only the first N layers, for
//! tests on a card smaller than the model), no PLE or shared-KV layers (the E models), the prompt goes through the
//! same one-token path, and the K/V cache is f16 for the whole context.
use super::{Gemma4Model, Layer};
use crate::backend::{Backend, Buf, GpuTensor, att_gqa_min};
use crate::deepseek::mat::Mat;
use crate::weights::Tensor;
use anyhow::{Result, ensure};

/// A routed-expert tensor of one layer: all experts back to back.
struct Experts { w: Buf, ty: crate::quant::GgmlType, rows: usize, cols: usize, stride: usize }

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
    gate_up: Experts,
    down: Experts,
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
    rt: Buf, logits_r: Buf, ids: Buf, wts: Buf, mi: Buf, gu: Buf, ye: Buf, moe: Buf,
    logits: Buf,
    ctx: usize,
    n_run: usize,
}

fn up_t(be: &dyn Backend, m: &Mat) -> Result<GpuTensor> {
    be.upload(&Tensor { ty: m.ty, cols: m.cols, rows: m.rows, data: m.data, scale: m.scale })
}

fn up_v(be: &dyn Backend, v: &[f32]) -> Result<Buf> {
    let b = be.zeros::<f32>(v.len())?;
    be.put(v, &b, 0)?;
    Ok(b)
}

fn up_experts(be: &dyn Backend, m: &Mat, n_expert: usize) -> Result<Experts> {
    let rows = m.rows / n_expert;
    let b = be.alloc(m.data.len())?;
    be.htod(m.data, &b, 0)?;
    Ok(Experts { w: b, ty: m.ty, rows, cols: m.cols, stride: rows * m.ty.row_bytes(m.cols as u64) })
}

impl GpuG4 {
    /// None unless `STRATA_G4_RESIDENT` is set.
    pub fn open(m: &Gemma4Model, ctx: usize) -> Result<Option<GpuG4>> {
        if std::env::var_os("STRATA_G4_RESIDENT").is_none() { return Ok(None); }
        ensure!(std::env::var_os("STRATA_G4_CPU").is_none(), "STRATA_G4_RESIDENT and STRATA_G4_CPU are both set");
        let cfg = &m.cfg;
        // `gather_mul` is one 32-lane group.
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
        for il in 0..n_run {
            let l: &Layer = &m.layers[il];
            let (nkv, hd) = (cfg.n_kv[il], cfg.hd(il));
            let moe = match (&l.router, &l.gate_up, &l.down_exps) {
                (Some(router), Some(gu), Some(dn)) if cfg.n_expert > 0 => {
                    let s = 1.0 / (n as f32).sqrt();
                    let rs: Vec<f32> = l.router_scale.as_ref().unwrap().iter().map(|w| w * s).collect();
                    Some(GMoe {
                        post_ffw_norm_1: up_v(be_ref, l.post_ffw_norm_1.as_ref().unwrap())?,
                        pre_ffw_norm_2: up_v(be_ref, l.pre_ffw_norm_2.as_ref().unwrap())?,
                        post_ffw_norm_2: up_v(be_ref, l.post_ffw_norm_2.as_ref().unwrap())?,
                        router_w: up_v(be_ref, &rs)?,
                        router: up_t(be_ref, router)?,
                        down_scale: up_v(be_ref, l.down_scale.as_ref().unwrap())?,
                        gate_up: up_experts(be_ref, gu, cfg.n_expert)?,
                        down: up_experts(be_ref, dn, cfg.n_expert)?,
                    })
                }
                _ => None,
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
        let g = GpuG4 {
            out_norm: up_v(be_ref, &m.out_norm)?,
            out: up_t(be_ref, &m.tok_embd)?,
            ones: up_v(be_ref, &vec![1.0; hd_max])?,
            step: be_ref.zeros::<i32>(2)?,
            x: z(n)?, xn: z(n)?, tmp: z(n)?, tmp2: z(n)?,
            q: z(nh * hd_max)?, q2: z(nh * hd_max)?, k: z(nkv_max * hd_max)?, k2: z(nkv_max * hd_max)?, v: z(nkv_max * hd_max)?, v2: z(nkv_max * hd_max)?,
            ao: z(nh * hd_max)?, part: z(nh * crate::backend::ATT_SPLITS * (hd_max + 2))?,
            g: z(nff)?, u: z(nff)?, mlp: z(n)?, m1: z(n)?, m2: z(n)?,
            rt: z(n)?, logits_r: z(cfg.n_expert.max(1))?, ids: be_ref.zeros::<i32>(k)?, wts: z(k)?, mi: z(n)?,
            gu: z(k * 2 * nf.max(1))?, ye: z(k * n)?, moe: z(n)?,
            logits: z(cfg.n_vocab)?,
            layers, ctx, n_run, be,
        };
        crate::say!("gemma4: resident decode on {} ({} layers, ctx {ctx}, rope pairs {rot})", g.be.name(), n_run);
        Ok(Some(g))
    }

    /// One token at position `pos` (the host forward's `x` is its scaled embedding). The logits when `want`.
    pub fn step(&mut self, m: &Gemma4Model, x: &[f32], pos: usize, want: bool) -> Result<Vec<f32>> {
        let cfg = &m.cfg;
        ensure!(pos < self.ctx, "resident decode: position {pos} is past the {} reserved for the K/V cache", self.ctx);
        let (n, nf, eps, nh, nk) = (cfg.n_embd, cfg.n_ff_exp, cfg.eps, cfg.n_head, cfg.n_used);
        let be = self.be.as_ref();
        be.put(&[pos as i32, 0], &self.step, 0)?;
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
                    be.router_topk(a(&self.logits_r), cfg.n_expert, nk, 0.0, a(&self.ids), a(&self.wts), 1, false)?;
                    be.gather_mul(a(&self.wts), a(&self.ids), a(&mo.down_scale), nk)?;
                    be.rms_norm(a(&self.x), n, a(&mo.pre_ffw_norm_2), a(&self.mi), n, n, 1, eps)?;
                    let (gu, dn) = (&mo.gate_up, &mo.down);
                    be.moe_gemv(gu.ty, gu.rows, gu.cols, a(&gu.w), gu.stride, a(&self.ids), nk, a(&self.mi), n, nk, a(&self.gu), None, 0)?;
                    be.geglu(a(&self.gu), 2 * nf, a(&self.gu) + 4 * nf as u64, 2 * nf, nf, nk)?;
                    be.moe_gemv(dn.ty, dn.rows, dn.cols, a(&dn.w), dn.stride, a(&self.ids), nk, a(&self.gu), 2 * nf, 1, a(&self.ye), None, 0)?;
                    be.wsum(a(&self.moe), a(&self.ye), a(&self.wts), nk, n)?;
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
