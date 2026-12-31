//! Single-token CPU reference forward for Gemma 4 (26B-A4B, dense, and the E models with per-layer embeddings and
//! shared-KV layers; mirrors llama.cpp gemma4.cpp). Matvecs use the GPU when enabled.
use super::Gemma4Config;
use crate::deepseek::mat::{Mat, matvec_many, matvec_rows, matvec_rows_many, matvec_rows_sets, vec_f32};
use crate::deepseek::ops::{rms_norm, rms_norm_w};
use crate::gguf::Gguf;
use anyhow::Result;
use rayon::prelude::*;

mod gpu;

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wq: Mat<'a>,
    /// none on a shared-KV layer
    wk: Option<Mat<'a>>,
    /// full-attention layers have no V projection: V = K before its norm
    wv: Option<Mat<'a>>,
    wo: Mat<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    /// per-layer embedding block (E models): input gate, projection, post norm
    ple: Option<(Mat<'a>, Mat<'a>, Vec<f32>)>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate: Mat<'a>,
    up: Mat<'a>,
    down: Mat<'a>,
    post_ffw_norm: Vec<f32>,
    post_ffw_norm_1: Option<Vec<f32>>,
    pre_ffw_norm_2: Option<Vec<f32>>,
    post_ffw_norm_2: Option<Vec<f32>>,
    router: Option<Mat<'a>>,
    router_scale: Option<Vec<f32>>,
    gate_up: Option<Mat<'a>>,
    down_exps: Option<Mat<'a>>,
    down_scale: Option<Vec<f32>>,
    out_scale: f32,
}

/// The per-layer embeddings of the E models: a token table with a slice a layer, and a projection of the input row.
struct Ple<'a> {
    embd: Mat<'a>,
    proj: Mat<'a>,
    norm: Vec<f32>,
}

#[derive(Default)]
struct Cache {
    k: Vec<f32>,
    v: Vec<f32>,
}

pub struct Gemma4Model<'a> {
    pub cfg: Gemma4Config,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    /// proportional-rope frequency factors of the full-attention layers
    rope_freqs: Vec<f32>,
    ple: Option<Ple<'a>>,
    layers: Vec<Layer<'a>>,
    cache: Vec<Cache>,
    pub toks: Vec<u32>,
    pub trace: bool,
    #[cfg(feature = "cvec")]
    cvec: Option<crate::cvec::CvecHost>,
    #[cfg(feature = "cvec")]
    cvec_on: bool,
    #[cfg(feature = "cvec")]
    cvec_kv_on: bool,
    /// `STRATA_G4_RESIDENT`: the layers run on the card (see `gpu`).
    gpu: Option<gpu::GpuG4>,
    /// Drafts a step takes from the MTP drafter at most; 0 without one.
    mtp: usize,
    /// Drafts checked and accepted.
    drafts: (usize, usize),
}

/// The least probability, the product of the drafter's, of a run of drafts worth checking. Checking one more row costs about
/// a third of a one-row step. Over 1730 rounds on nine prompts, first drafts given 0.3 to 0.5 were right 25% of the
/// time, 0.5 to 0.8 43%, and 0.9 and up 93%; by those counts the speed is flat between 0.5 and 0.8.
const MTP_MIN_P: f32 = 0.7;

fn gelu(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044715 * x * x)).tanh())
}

/// NEOX rope on one head: pairs (i, i + n_rot/2), theta = pos * base^(-2i/n_rot) / factor[i].
/// (sin, cos) of each pair's angle at `pos`: one table serves every head of a token.
fn rope_table(pos: usize, n_rot: usize, base: f32, factors: Option<&[f32]>) -> Vec<(f32, f32)> {
    (0..n_rot / 2).map(|i| {
        let mut theta = pos as f32 * base.powf(-2.0 * i as f32 / n_rot as f32);
        if let Some(f) = factors { theta /= f[i]; }
        theta.sin_cos()
    }).collect()
}

/// `m` times each of the `nt` rows of `x`: decode's matvec for one row.
fn mv(m: &Mat, x: &[f32], nt: usize) -> Vec<f32> {
    if nt > 1 { return matvec_rows(m, &x.chunks_exact(m.cols).collect::<Vec<_>>()); }
    let mut y = vec![0f32; m.rows];
    m.matvec(x, &mut y);
    y
}

fn rope_by(x: &mut [f32], table: &[(f32, f32)]) {
    let h = table.len();
    for (i, &(s, c)) in table.iter().enumerate() {
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * c - b * s;
        x[i + h] = a * s + b * c;
    }
}

pub static PROF: [std::sync::atomic::AtomicU64; 12] = [const { std::sync::atomic::AtomicU64::new(0) }; 12];
fn lap(i: usize, t: &mut std::time::Instant) { PROF[i].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed); *t = std::time::Instant::now(); }

impl<'a> Gemma4Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> { Self::with_mtp(g, None) }

    /// `new` with an MTP drafter file and the drafts to take from it a step, which the resident decode uses.
    pub fn with_mtp(g: &'a Gguf, mtp: Option<(&Gguf, usize)>) -> Result<Self> {
        let cfg = Gemma4Config::from_gguf(g)?;
        let mut layers = vec![];
        for il in 0..cfg.n_layer {
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            let om = |n: &str| -> Result<Option<Mat<'a>>> { Ok(if g.tensors.contains_key(&format!("blk.{il}.{n}")) { Some(m(n)?) } else { None }) };
            let ov = |n: &str| -> Result<Option<Vec<f32>>> { Ok(if g.tensors.contains_key(&format!("blk.{il}.{n}")) { Some(v(n)?) } else { None }) };
            anyhow::ensure!(il >= cfg.kv_from || g.tensors.contains_key(&format!("blk.{il}.attn_k.weight")), "layer {il} has no attn_k");
            layers.push(Layer {
                attn_norm: v("attn_norm.weight")?,
                wq: m("attn_q.weight")?,
                wk: om("attn_k.weight")?,
                wv: if g.tensors.contains_key(&format!("blk.{il}.attn_v.weight")) { Some(m("attn_v.weight")?) } else { None },
                wo: m("attn_output.weight")?,
                q_norm: v("attn_q_norm.weight")?,
                k_norm: if il < cfg.kv_from { v("attn_k_norm.weight")? } else { vec![] },
                ple: if cfg.n_embd_pl > 0 { Some((m("inp_gate.weight")?, m("proj.weight")?, v("post_norm.weight")?)) } else { None },
                post_attn_norm: v("post_attention_norm.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                gate: m("ffn_gate.weight")?,
                up: m("ffn_up.weight")?,
                down: m("ffn_down.weight")?,
                post_ffw_norm: v("post_ffw_norm.weight")?,
                post_ffw_norm_1: ov("post_ffw_norm_1.weight")?,
                pre_ffw_norm_2: ov("pre_ffw_norm_2.weight")?,
                post_ffw_norm_2: ov("post_ffw_norm_2.weight")?,
                router: om("ffn_gate_inp.weight")?,
                router_scale: ov("ffn_gate_inp.scale")?,
                gate_up: om("ffn_gate_up_exps.weight")?,
                down_exps: om("ffn_down_exps.weight")?,
                down_scale: ov("ffn_down_exps.scale")?,
                out_scale: v("layer_output_scale.weight")?[0],
            });
        }
        let n = cfg.n_layer;
        let mut model = Gemma4Model {
            gpu: None,
            mtp: 0,
            drafts: (0, 0),
            tok_embd: Mat::load(g, "token_embd.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            rope_freqs: vec_f32(g, "rope_freqs.weight")?,
            // the token table is only read a row at a time: it stays in the mmap
            ple: if cfg.n_embd_pl > 0 { Some(Ple {
                embd: Mat::load_host(g, "per_layer_token_embd.weight")?,
                proj: Mat::load(g, "per_layer_model_proj.weight")?,
                norm: vec_f32(g, "per_layer_proj_norm.weight")?,
            }) } else { None },
            layers,
            cache: (0..n).map(|_| Cache::default()).collect(),
            toks: vec![],
            trace: std::env::var("STRATA_G4_TRACE").is_ok(),
            #[cfg(feature = "cvec")]
            cvec: crate::cvec::load_for_own(cfg.n_layer, cfg.n_embd, "gemma4")?,
            #[cfg(feature = "cvec")]
            cvec_on: crate::cvec::active_enabled(),
            #[cfg(feature = "cvec")]
            cvec_kv_on: crate::cvec::active_enabled(),
            cfg,
        };
        let ctx = crate::ctx_limit(model.cfg.n_ctx_train);
        let mtp = mtp.filter(|m| m.1 > 0);
        model.gpu = gpu::GpuG4::open(&model, ctx, mtp.map(|m| m.0))?;
        if let Some((_, k)) = mtp {
            if model.gpu.is_some() { model.mtp = k.min(gpu::STEP_ROWS - 1); }
            else { crate::say!("warning: Gemma 4 drafts only in the resident decode (STRATA_G4_RESIDENT=1): --mtp is ignored"); }
        }
        Ok(model)
    }

    /// Resident inference opens its own backend outside the shared mat engine.
    pub fn resident_backend(&self) -> Option<&'static str> {
        self.gpu.as_ref().map(gpu::GpuG4::backend_name)
    }

    /// Layers a token runs through: all, or `STRATA_G4_LAYERS` of them (tests on a card smaller than the model).
    fn n_run(&self) -> usize {
        std::env::var("STRATA_G4_LAYERS").ok().and_then(|v| v.parse().ok()).unwrap_or(self.cfg.n_layer).min(self.cfg.n_layer)
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec(&mut self, host: crate::cvec::CvecHost) {
        self.cvec_on = host.default_on;
        self.cvec_kv_on = host.default_on;
        self.cvec = Some(host);
        // The resident layers do not add the vector, and their K/V cache is not the host's: start over on the host.
        if self.gpu.take().is_some() { self.reset(); }
    }

    #[cfg(feature = "cvec")]
    pub fn has_cvec(&self) -> bool { self.cvec.is_some() }

    #[cfg(feature = "cvec")]
    pub fn cvec_kv_on(&self) -> bool { self.cvec_kv_on }

    #[cfg(feature = "cvec")]
    pub fn set_cvec_enabled(&mut self, on: bool) {
        self.cvec_on = on;
        self.cvec_kv_on = on;
    }

    pub fn reset(&mut self) {
        self.cache.iter_mut().for_each(|c| { c.k.clear(); c.v.clear(); });
        self.toks.clear();
    }

    /// Drops the KV rows and tokens from `keep` on; the first `keep` positions are untouched, so the
    /// prefill of a diverged suffix overwrites the rest in order, each position before attention
    /// reads it. Rows are appended one position at a time, so a row is `k.len() / toks.len()` wide.
    pub fn truncate_to(&mut self, keep: usize) {
        let n = self.toks.len();
        if keep >= n { return; }
        for c in &mut self.cache {
            let row = c.k.len() / n;
            c.k.truncate(keep * row);
            c.v.truncate(keep * row);
        }
        self.toks.truncate(keep);
    }

    /// The lowest position the KV cache can still serve a query at: the resident sliding-window layers drop the
    /// rows a window has moved past, and a query at `p` attends over the `cfg.window` before it. Without a
    /// resident cache nothing is dropped and every position is servable.
    pub fn kv_floor(&self) -> usize {
        match &self.gpu { Some(g) => g.serve_floor(self.cfg.window), None => 0 }
    }

    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_G4_DUMP").or_else(|_| std::env::var("STRATA_DUMP")) {
            use std::io::Write;
            let fname = if il < 0 { format!("{dir}/{name}.f32") } else { format!("{dir}/{name}-{il}.f32") };
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(fname).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    /// Attention of the `nt` tokens at positions `p0..` (the cache holds `p0` earlier rows). `h`: a normed row a
    /// token. Returns the output projection, a row a token. One token: the matvecs of decode; more: one pass of
    /// each matrix over all rows.
    fn attn(&mut self, il: usize, h: &[f32], p0: usize, nt: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nh, nkv, hd, eps) = (cfg.n_head, cfg.n_kv[il], cfg.hd(il), cfg.eps);
        let swa = cfg.swa[il];
        let l = &self.layers[il];
        let (base, factors) = if swa { (cfg.base_swa, None) } else { (cfg.base_full, Some(&self.rope_freqs[..])) };
        let src = cfg.kv_src(il);
        let own = src == il;
        let ms: Vec<_> = if own { [Some(l.wq), l.wk, l.wv].into_iter().flatten().collect() } else { vec![l.wq] };
        let mut tp = std::time::Instant::now();
        let qkv = if nt == 1 { matvec_many(&ms, h, 0) } else { matvec_rows_sets(&ms.iter().map(|&m| (m, 0)).collect::<Vec<_>>(), h, nt) };
        lap(6, &mut tp);
        let (qw, kw) = (nh * hd, nkv * hd);
        let mut q = qkv[..nt * qw].to_vec();
        let mut kraw = if own { qkv[nt * qw..nt * (qw + kw)].to_vec() } else { vec![] };
        let mut vraw = if l.wv.is_some() && own { qkv[nt * (qw + kw)..].to_vec() } else { kraw.clone() };
        // per head: RMS norm (weighted for Q and K), then rope at the token's position for Q and K
        let heads = |x: &mut [f32], per: usize, w: Option<&[f32]>, rot: bool| {
            x.par_chunks_mut(per).enumerate().for_each(|(t, xt)| {
                let mut tmp = vec![0f32; hd];
                let table = if rot { rope_table(p0 + t, hd, base, factors) } else { vec![] };
                for hx in xt.chunks_exact_mut(hd) {
                    match w { Some(w) => rms_norm_w(hx, w, eps, &mut tmp), None => rms_norm(hx, eps, &mut tmp) }
                    hx.copy_from_slice(&tmp);
                    if rot { rope_by(hx, &table); }
                }
            });
        };
        heads(&mut q, qw, Some(&l.q_norm), true);
        heads(&mut kraw, kw, Some(&l.k_norm), true);
        heads(&mut vraw, kw, None, false);
        lap(11, &mut tp);
        if own {
            let c = &mut self.cache[il];
            c.k.extend_from_slice(&kraw);
            c.v.extend_from_slice(&vraw);
        }
        let c = &self.cache[src];
        let rep = nh / nkv;
        let (ck, cv, window) = (&c.k, &c.v, cfg.window);
        let mut o = vec![0f32; nt * qw];
        // a key head's `rep` query heads share one pass over its K rows and one over its V rows
        o.par_chunks_mut(rep * hd).enumerate().for_each(|(g, og)| {
            let (pos, kvh) = (p0 + g / nkv, g % nkv);
            let lo = if swa { (pos + 1).saturating_sub(window) } else { 0 };
            let np = pos + 1 - lo;
            let at = |p: usize| (p * nkv + kvh) * hd..(p * nkv + kvh + 1) * hd;
            let mut sc = vec![0f32; rep * np];
            for i in 0..np {
                let kp = &ck[at(lo + i)];
                for r in 0..rep { sc[r * np + i] = crate::weights::dot(&q[(g * rep + r) * hd..(g * rep + r + 1) * hd], kp); }
            }
            for s in sc.chunks_exact_mut(np) {
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                s.iter_mut().for_each(|s| { *s = (*s - mx).exp(); sum += *s; });
                s.iter_mut().for_each(|s| *s /= sum);
            }
            for i in 0..np {
                let vp = &cv[at(lo + i)];
                for (r, oh) in og.chunks_exact_mut(hd).enumerate() {
                    let w = sc[r * np + i];
                    oh.iter_mut().zip(vp).for_each(|(o, v)| *o += w * v);
                }
            }
        });
        lap(7, &mut tp);
        if nt == 1 {
            self.tr("attn_core", il as i32, &o);
            let mut out = vec![0f32; cfg.n_embd];
            self.layers[il].wo.matvec(&o, &mut out);
            lap(8, &mut tp);
            return out;
        }
        matvec_rows(&self.layers[il].wo, &o.chunks_exact(qw).collect::<Vec<_>>())
    }

    /// The per-layer inputs of the E models for `nt` tokens (`x`: their input rows; `ids`: the table row of each,
    /// 0 for a projector embedding as llama.cpp does): `n_layer` slices of `n_embd_pl` a token. Empty without them.
    fn ple_inputs(&self, ids: &[u32], x: &[f32]) -> Vec<f32> {
        let Some(p) = &self.ple else { return vec![] };
        let (n, npl, nl, eps) = (self.cfg.n_embd, self.cfg.n_embd_pl, self.cfg.n_layer, self.cfg.eps);
        let proj = mv(&p.proj, x, ids.len());
        let (ps, es) = (1.0 / (n as f32).sqrt(), (npl as f32).sqrt());
        let mut out = vec![0f32; ids.len() * nl * npl];
        out.par_chunks_mut(nl * npl).zip(proj.par_chunks(nl * npl)).zip(ids).for_each(|((o, pr), &id)| {
            let mut e = vec![0f32; nl * npl];
            p.embd.row_into(id as usize, &mut e);
            let (mut sc, mut nr) = (vec![0f32; npl], vec![0f32; npl]);
            for ((o, pr), e) in o.chunks_exact_mut(npl).zip(pr.chunks_exact(npl)).zip(e.chunks_exact(npl)) {
                sc.iter_mut().zip(pr).for_each(|(s, p)| *s = p * ps);
                rms_norm_w(&sc, &p.norm, eps, &mut nr);
                for j in 0..npl { o[j] = (nr[j] + e[j] * es) * std::f32::consts::FRAC_1_SQRT_2; }
            }
        });
        out
    }

    /// Layer `il`'s per-layer embedding block on the `nt` rows `x`, in place (`inp`: their `ple_inputs`).
    fn ple_layer(&self, il: usize, x: &mut [f32], inp: &[f32], nt: usize) {
        let Some((gate, proj, norm)) = &self.layers[il].ple else { return };
        let (n, npl, nl, eps) = (self.cfg.n_embd, self.cfg.n_embd_pl, self.cfg.n_layer, self.cfg.eps);
        let mut g = mv(gate, x, nt);
        g.par_chunks_mut(npl).enumerate().for_each(|(t, g)| {
            g.iter_mut().zip(&inp[(t * nl + il) * npl..]).for_each(|(g, i)| *g = gelu(*g) * i);
        });
        let p = mv(proj, &g, nt);
        x.par_chunks_mut(n).zip(p.par_chunks(n)).for_each(|(x, p)| {
            let mut t = vec![0f32; n];
            rms_norm_w(p, norm, eps, &mut t);
            x.iter_mut().zip(&t).for_each(|(x, t)| *x += t);
        });
    }

    /// Dense FFN + routed experts for one token (`x` = attention output with residual).
    fn ffn(&self, il: usize, x: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        let (n, eps, nff, nf) = (cfg.n_embd, cfg.eps, cfg.n_ff[il], cfg.n_ff_exp);
        let l = &self.layers[il];
        let mut nrm = vec![0f32; n];
        rms_norm_w(x, &l.ffn_norm, eps, &mut nrm);
        let act = |g: &[f32], w: usize, o: &mut [f32]| for j in 0..w { o[j] = gelu(g[j]) * g[w + j]; };
        if cfg.n_expert == 0 {
            let mut g = vec![0f32; nff];
            act(&matvec_many(&[l.gate, l.up], &nrm, 0), nff, &mut g);
            let mut mlp = vec![0f32; n];
            l.down.matvec(&g, &mut mlp);
            let mut out = vec![0f32; n];
            rms_norm_w(&mlp, &l.post_ffw_norm, eps, &mut out);
            self.tr("ffn_out", il as i32, &out);
            return out;
        }
        // router sees the unweighted-normed attention output scaled by 1/sqrt(n_embd) and the learned scale
        let mut tp = std::time::Instant::now();
        let mut t = vec![0f32; n];
        rms_norm(x, eps, &mut t);
        let s = 1.0 / (n as f32).sqrt();
        t.iter_mut().zip(l.router_scale.as_ref().expect("expert FFN has no router scale")).for_each(|(t, w)| *t *= s * w);
        let mut logits = vec![0f32; cfg.n_expert];
        l.router.as_ref().expect("expert FFN has no router").matvec(&t, &mut logits);
        lap(10, &mut tp);
        self.tr("ffn_moe_logits", il as i32, &logits);
        let sel = route(&logits, cfg.n_used);
        let ids: Vec<f32> = sel.iter().map(|s| s.0 as f32).collect();
        self.tr("ffn_moe_topk", il as i32, &ids);

        let mut moe_in = vec![0f32; n];
        rms_norm_w(x, l.pre_ffw_norm_2.as_ref().expect("expert FFN has no pre_ffw_norm_2"), eps, &mut moe_in);
        let mut cpu_sel = vec![];
        let mut gpu_sel = vec![];
        for (e, w) in sel {
            let (gu_m, dn_m) = (l.gate_up.as_ref().expect("expert FFN has no gate_up").expert(e, cfg.n_expert), l.down_exps.as_ref().expect("expert FFN has no down_exps").expert(e, cfg.n_expert));
            let sc = w * l.down_scale.as_ref().expect("expert FFN has no down_scale")[e];
            if gu_m.gpu.is_some() || dn_m.gpu.is_some() { gpu_sel.push((gu_m, dn_m, sc)); } else { cpu_sel.push((gu_m, dn_m, sc)); }
        }
        // The dense matrices and the experts on the card share two round trips (gate and up, then down), and the
        // experts that have no room on the card run on the CPU in the same time.
        let on_card = || {
            let mut tp = std::time::Instant::now();
            let (k, w) = (gpu_sel.len(), nff.max(nf));
            let ms: Vec<Mat> = [l.gate, l.up].into_iter().chain(gpu_sel.iter().map(|g| g.0)).collect();
            let gu = matvec_many(&ms, &[nrm.repeat(2), moe_in.repeat(k)].concat(), n);
            let mut a = vec![0f32; (1 + k) * w];
            act(&gu, nff, &mut a);
            for i in 0..k { act(&gu[2 * nff + i * 2 * nf..], nf, &mut a[(1 + i) * w..]); }
            let ms: Vec<Mat> = std::iter::once(l.down).chain(gpu_sel.iter().map(|g| g.1)).collect();
            let d = matvec_many(&ms, &a, w);
            lap(4, &mut tp);
            d
        };
        let on_cpu = || {
            let mut tp = std::time::Instant::now();
            if cpu_sel.is_empty() { return vec![]; }
            let dv = cpu_experts(&cpu_sel.iter().map(|s| (s.0, s.1)).collect::<Vec<_>>(), &[&moe_in], &vec![0; cpu_sel.len()], nf, n);
            lap(5, &mut tp);
            dv
        };
        let (d, dv) = rayon::join(on_card, on_cpu);
        let mut mlp_n = vec![0f32; n];
        rms_norm_w(&d[..n], l.post_ffw_norm_1.as_ref().expect("expert FFN has no post_ffw_norm_1"), eps, &mut mlp_n);
        self.tr("ffn_mlp", il as i32, &mlp_n);
        let mut moe = vec![0f32; n];
        for (dn, (_, _, sc)) in d[n..].chunks_exact(n).zip(&gpu_sel).chain(dv.chunks_exact(n).zip(&cpu_sel)) {
            moe.iter_mut().zip(dn).for_each(|(m, d)| *m += sc * d);
        }
        let mut moe_n = vec![0f32; n];
        rms_norm_w(&moe, l.post_ffw_norm_2.as_ref().expect("expert FFN has no post_ffw_norm_2"), eps, &mut moe_n);
        self.tr("ffn_moe", il as i32, &moe_n);
        let sum: Vec<f32> = mlp_n.iter().zip(&moe_n).map(|(a, b)| a + b).collect();
        let mut out = vec![0f32; n];
        rms_norm_w(&sum, &l.post_ffw_norm, eps, &mut out);
        out
    }

    /// `ffn` for the `nt` tokens of a prompt chunk (`x`: a row a token). Each matrix runs once on all rows, and
    /// each routed expert once on the rows of the tokens that picked it.
    fn ffn_chunk(&self, il: usize, x: &[f32], nt: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let (n, eps, nff) = (cfg.n_embd, cfg.eps, cfg.n_ff[il]);
        let l = &self.layers[il];
        // `f(row, out)` on every row
        let rows = |x: &[f32], f: &(dyn Fn(&[f32], &mut [f32]) + Sync)| {
            let mut o = vec![0f32; x.len()];
            o.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, x)| f(x, o));
            o
        };
        fn split(x: &[f32], w: usize) -> Vec<&[f32]> { x.chunks_exact(w).collect() }
        let nrm = rows(x, &|x, o| rms_norm_w(x, &l.ffn_norm, eps, o));
        let gu = matvec_rows_sets(&[(l.gate, 0), (l.up, 0)], &nrm, nt);
        let (g, u) = gu.split_at(nt * nff);
        let act: Vec<f32> = g.par_iter().zip(u).map(|(g, u)| gelu(*g) * u).collect();
        let mlp = matvec_rows(&l.down, &act.chunks_exact(nff).collect::<Vec<_>>());
        if cfg.n_expert == 0 { return rows(&mlp, &|x, o| rms_norm_w(x, &l.post_ffw_norm, eps, o)); }
        let mlp_n = rows(&mlp, &|x, o| rms_norm_w(x, l.post_ffw_norm_1.as_ref().expect("expert FFN has no post_ffw_norm_1"), eps, o));

        let (s, rs) = (1.0 / (n as f32).sqrt(), l.router_scale.as_ref().expect("expert FFN has no router scale"));
        let rin = rows(x, &|x, o| { rms_norm(x, eps, o); o.iter_mut().zip(rs).for_each(|(t, w)| *t *= s * w); });
        let logits = matvec_rows(l.router.as_ref().expect("expert FFN has no router"), &split(&rin, n));
        let sels: Vec<Vec<(usize, f32)>> = logits.chunks_exact(cfg.n_expert).map(|r| route(r, cfg.n_used)).collect();
        let moe_in = rows(x, &|x, o| rms_norm_w(x, l.pre_ffw_norm_2.as_ref().expect("expert FFN has no pre_ffw_norm_2"), eps, o));

        // per expert the (token, slot) pairs that picked it; experts with a VRAM copy share GPU round trips
        let (nf, k) = (cfg.n_ff_exp, cfg.n_used);
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for (t, sel) in sels.iter().enumerate() { for (j, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, j)); } }
        let (gate_up, down_exps) = (l.gate_up.as_ref().expect("expert FFN has no gate_up"), l.down_exps.as_ref().expect("expert FFN has no down_exps"));
        let mut d = vec![0f32; nt * k * n];
        let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
        for (e, uses) in by_e {
            let (gm, dm) = (gate_up.expert(e, cfg.n_expert), down_exps.expert(e, cfg.n_expert));
            if gm.gpu.is_some() && dm.gpu.is_some() { on_gpu.push((gm, dm, uses)); } else { on_cpu.push((gm, dm, uses)); }
        }
        let xin = |uses: &[(usize, usize)]| -> Vec<f32> { uses.iter().flat_map(|&(t, _)| moe_in[t * n..(t + 1) * n].iter().copied()).collect() };
        let acts = |y: &[f32]| -> Vec<f32> { y.par_chunks_exact(2 * nf).flat_map_iter(|g| (0..nf).map(move |j| gelu(g[j]) * g[nf + j])).collect() };
        let mut put = |uses: &[(usize, usize)], y: &[f32]| for (i, &(t, j)) in uses.iter().enumerate() {
            d[(t * k + j) * n..(t * k + j + 1) * n].copy_from_slice(&y[i * n..(i + 1) * n]);
        };
        if !on_gpu.is_empty() {
            let x: Vec<f32> = on_gpu.iter().flat_map(|e| xin(&e.2)).collect();
            let a = acts(&matvec_rows_many(&on_gpu.iter().map(|e| (e.0, e.2.len())).collect::<Vec<_>>(), &x));
            let y = matvec_rows_many(&on_gpu.iter().map(|e| (e.1, e.2.len())).collect::<Vec<_>>(), &a);
            let mut at = 0;
            for (_, _, uses) in &on_gpu { put(uses, &y[at..at + uses.len() * n]); at += uses.len() * n; }
        }
        for (gm, dm, uses) in &on_cpu {
            let a = acts(&matvec_rows(gm, &split(&xin(uses), n)));
            put(uses, &matvec_rows(dm, &split(&a, nf)));
        }
        let ds = l.down_scale.as_ref().expect("expert FFN has no down_scale");
        let (n1, n2) = (l.post_ffw_norm_2.as_ref().expect("expert FFN has no post_ffw_norm_2"), &l.post_ffw_norm);
        let mut out = vec![0f32; nt * n];
        out.par_chunks_mut(n).enumerate().for_each(|(t, o)| {
            let mut moe = vec![0f32; n];
            for (j, &(e, w)) in sels[t].iter().enumerate() {
                moe.iter_mut().zip(&d[(t * k + j) * n..(t * k + j + 1) * n]).for_each(|(m, d)| *m += w * ds[e] * d);
            }
            let mut sum = vec![0f32; n];
            rms_norm_w(&moe, n1, eps, &mut sum);
            sum.iter_mut().zip(&mlp_n[t * n..(t + 1) * n]).for_each(|(s, m)| *s += m);
            rms_norm_w(&sum, n2, eps, o);
        });
        out
    }

    /// Layer-major pass over a chunk of prompt tokens (no logits). `x`: the input row of each token.
    /// `ple_ids`: the per-layer table row of each token (`ple_inputs`).
    fn prefill_chunk(&mut self, toks: &[u32], mut x: Vec<f32>, ple_ids: &[u32]) {
        let (n, nt, p0, eps) = (self.cfg.n_embd, toks.len(), self.toks.len(), self.cfg.eps);
        self.toks.extend_from_slice(toks);
        let pl = self.ple_inputs(ple_ids, &x);
        for il in 0..self.n_run() {
            let mut nrm = vec![0f32; nt * n];
            nrm.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, x)| rms_norm_w(x, &self.layers[il].attn_norm, eps, o));
            let mut t0 = std::time::Instant::now();
            let a = self.attn(il, &nrm, p0, nt);
            lap(0, &mut t0);
            let l = &self.layers[il];
            let mut an = vec![0f32; nt * n];
            an.par_chunks_mut(n).zip(a.par_chunks(n)).zip(x.par_chunks(n)).for_each(|((o, a), x)| {
                rms_norm_w(a, &l.post_attn_norm, eps, o);
                o.iter_mut().zip(x).for_each(|(o, x)| *o += x);
            });
            let f = self.ffn_chunk(il, &an, nt);
            lap(1, &mut t0);
            let os = self.layers[il].out_scale;
            x = an.iter().zip(&f).map(|(a, f)| a + f).collect();
            self.ple_layer(il, &mut x, &pl, nt);
            x.iter_mut().for_each(|v| *v *= os);
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && self.cvec_on {
                crate::cvec::apply_cpu(&mut x, cv, il, 1, nt, true);
            }
        }
    }

    /// Feed a prompt and return the logits of its last token. An entry with an embedding (a vision projector
    /// row) uses it as its input, unscaled as llama.cpp does for embedding batches. The tokens before the last go
    /// in chunks of `STRATA_G4_CHUNK` (default 256; 1: one token at a time, which the traces use).
    pub fn prefill_seq(&mut self, seq: &[(u32, Option<&[f32]>)]) -> Vec<f32> {
        let Some((&(id, emb), head)) = seq.split_last() else { return vec![] };
        let chunk: usize = std::env::var("STRATA_G4_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
        // Resident: the tokens before the last as batches on the card (`gpu_prefill.rs`); STRATA_G4_CHUNK=1 keeps
        // them on the one-token path.
        if chunk > 1 && !head.is_empty() && let Some(mut g) = self.gpu.take() {
            let rows = |r: std::ops::Range<usize>| -> Vec<f32> {
                head[r].iter().flat_map(|&(id, e)| match e { Some(e) => e.to_vec(), None => self.embed(id) }).collect()
            };
            let r = g.prefill(self, head.len(), self.toks.len(), chunk, &rows);
            self.gpu = Some(g);
            r.unwrap_or_else(|e| panic!("resident prefill: {e:#}"));
            if crate::serve::prefill_cancelled() { return vec![]; }
            self.toks.extend(head.iter().map(|c| c.0));
            return match emb { Some(e) => self.step_embed_opt(id, e, true), None => self.step_opt(id, true) };
        }
        let chunk = if self.gpu.is_some() || self.trace || std::env::var_os("STRATA_G4_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some() { 1 } else { chunk.max(1) };
        for c in head.chunks(chunk) {
            if crate::serve::prefill_cancelled() { return vec![]; }
            if c.len() == 1 {
                match c[0] { (id, Some(e)) => self.step_embed_opt(id, e, false), (id, None) => self.step_opt(id, false) };
                continue;
            }
            let x: Vec<f32> = c.iter().flat_map(|&(id, e)| match e { Some(e) => e.to_vec(), None => self.embed(id) }).collect();
            let ple_ids: Vec<u32> = c.iter().map(|&(id, e)| if e.is_some() { 0 } else { id }).collect();
            self.prefill_chunk(&c.iter().map(|c| c.0).collect::<Vec<_>>(), x, &ple_ids);
            crate::term::prefilled(c.len());
        }
        match emb { Some(e) => self.step_embed_opt(id, e, true), None => self.step_opt(id, true) }
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        self.step_opt(tok, true)
    }

    /// Feed the tokens `toks` (the current one and its drafts, at most 4) in one step and return the logits after each.
    /// `rewind` drops the ones a caller rejects. Resident: one forward of all rows; else a token at a time.
    pub fn step_rows(&mut self, toks: &[u32]) -> Vec<Vec<f32>> {
        let Some(mut g) = self.gpu.take() else { return toks.iter().map(|&t| self.step(t)).collect() };
        let x: Vec<f32> = toks.iter().flat_map(|&t| self.embed(t)).collect();
        let r = g.step(self, &x, self.toks.len(), gpu::Want::Logits);
        self.gpu = Some(g);
        self.toks.extend_from_slice(toks);
        r.unwrap_or_else(|e| panic!("resident decode: {e:#}")).0.chunks_exact(self.cfg.n_vocab).map(<[f32]>::to_vec).collect()
    }

    /// Drop the last `n` tokens: the next one takes the first dropped position, over the cache rows of the old.
    pub fn rewind(&mut self, n: usize) {
        let keep = self.toks.len().checked_sub(n).expect("rewind past the first token");
        self.toks.truncate(keep);
        for (il, c) in self.cache.iter_mut().enumerate() {
            let w = self.cfg.n_kv[il] * self.cfg.hd(il);
            c.k.truncate(keep * w);
            c.v.truncate(keep * w);
        }
    }

    /// Feed `next` and return the greedy tokens after it, at least one and at most `room`. With an MTP drafter the step
    /// also checks its drafts, and the accepted ones come before the token the target adds. The model has then been fed
    /// all but the last of them.
    pub fn greedy_step(&mut self, next: u32, room: usize) -> Vec<u32> {
        if self.gpu.is_none() || std::env::var_os("STRATA_G4_LOGITS_DUMP").is_some() { return vec![crate::ops::argmax(&self.step(next)) as u32]; }
        let mut row = vec![next];
        let mut run = 1f32;
        row.extend(self.draft(next, self.mtp.min(room.max(1) - 1), &mut |_, p| { run *= p; run >= MTP_MIN_P }).iter().map(|t| t[0].0));
        if run < MTP_MIN_P { row.pop(); }
        let mut g = self.gpu.take().unwrap();
        let x: Vec<f32> = row.iter().flat_map(|&t| self.embed(t)).collect();
        let r = g.step(self, &x, self.toks.len(), gpu::Want::Argmax);
        self.gpu = Some(g);
        let mut ids = r.unwrap_or_else(|e| panic!("resident decode: {e:#}")).1;
        let ok = row[1..].iter().zip(&ids).take_while(|(d, t)| d == t).count();
        self.drafts.0 += row.len() - 1;
        self.drafts.1 += ok;
        self.toks.extend_from_slice(&row[..=ok]);
        ids.truncate(ok + 1);
        ids
    }

    /// Up to `k` drafts after `next`, which the model has not been fed: the drafter's top 10 (id, logit) for each.
    /// `go(i, p)` is asked after draft i, whose probability is p. Empty without a drafter, before the first step, and
    /// when the context has no room.
    pub fn draft(&self, next: u32, k: usize, go: &mut dyn FnMut(usize, f32) -> bool) -> Vec<Vec<(u32, f32)>> {
        let Some(g) = &self.gpu else { return vec![] };
        let k = k.min(g.ctx().saturating_sub(self.toks.len() + 1));
        g.draft(self, next, self.toks.len(), k, go).unwrap_or_else(|e| panic!("MTP drafter: {e:#}"))
    }

    /// One draft of the token after `next`, which the model has not been fed: the drafter's best when it gives it at
    /// least `MTP_MIN_P`, as a `greedy_step` run weighs one, else none.
    pub fn draft_one(&self, next: u32) -> Option<u32> {
        if self.mtp == 0 { return None; }
        let top = self.draft(next, 1, &mut |_, _| true).into_iter().next()?;
        (gpu::draft_prob(&top) >= MTP_MIN_P).then_some(top[0].0)
    }

    /// The probability the drafter gives the first of a draft's candidates.
    pub fn draft_prob(top: &[(u32, f32)]) -> f32 { gpu::draft_prob(top) }

    /// Drafts a step at most.
    pub fn mtp(&self) -> usize { self.mtp }

    /// Take at most `k` drafts a step from the drafter the model was loaded with.
    pub fn set_mtp(&mut self, k: usize) {
        if self.gpu.as_ref().is_some_and(|g| g.has_mtp()) { self.mtp = k.min(gpu::STEP_ROWS - 1); }
    }

    /// Drafts checked and accepted so far.
    pub fn drafts(&self) -> (usize, usize) { self.drafts }

    /// Count a draft as checked, and accepted when the token taken was it (a sampled run checks its drafts itself).
    pub fn note_draft(&mut self, accepted: bool) { self.drafts.0 += 1; self.drafts.1 += usize::from(accepted); }

    /// Resident decode: routed picks found in a VRAM slot, picks computed on the CPU, and steps that ran again after
    /// a combine gave up waiting for the CPU. None on the host forward.
    pub fn resident_stats(&self) -> Option<[usize; 3]> { self.gpu.as_ref().map(gpu::GpuG4::stats) }

    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        self.prefill_seq(&toks.iter().map(|&t| (t, None)).collect::<Vec<_>>())
    }

    /// Feed one token whose input embedding is supplied by the caller (the vision projector). The token
    /// id only records the sequence; the embedding is used as-is, as llama.cpp does for embedding batches.
    pub fn step_embed(&mut self, tok: u32, emb: &[f32]) -> Vec<f32> { self.step_embed_opt(tok, emb, true) }

    /// `step_embed` without the output head unless `want` is set (prompt ingestion).
    pub fn step_embed_opt(&mut self, tok: u32, emb: &[f32], want: bool) -> Vec<f32> {
        assert_eq!(emb.len(), self.cfg.n_embd, "step_embed: embedding width");
        self.forward(tok, emb.to_vec(), want, 0)
    }

    /// `step` without the output head unless `want` is set (prompt ingestion).
    pub fn step_opt_pub(&mut self, tok: u32, want: bool) -> Vec<f32> { self.step_opt(tok, want) }

    /// The input row of a token: its embedding times sqrt(n_embd).
    fn embed(&self, tok: u32) -> Vec<f32> {
        let n = self.cfg.n_embd;
        let mut x = vec![0f32; n];
        self.tok_embd.row_into(tok as usize, &mut x);
        let sc = (n as f32).sqrt();
        x.iter_mut().for_each(|v| *v *= sc);
        x
    }

    fn step_opt(&mut self, tok: u32, want: bool) -> Vec<f32> {
        let x = self.embed(tok);
        self.forward(tok, x, want, tok)
    }

    /// One token, on a thread of the pool, where the fork in `ffn` costs no hand-over of the card's half.
    /// `ple_id`: the per-layer table row (`ple_inputs`).
    fn forward(&mut self, tok: u32, x: Vec<f32>, want: bool, ple_id: u32) -> Vec<f32> {
        let r = rayon::scope(|_| self.forward_in(tok, x, want, ple_id));
        // test aid: every returned logit row appended to the file, as raw f32
        if let (Some(p), false) = (std::env::var_os("STRATA_G4_LOGITS_DUMP"), r.is_empty()) {
            use std::io::Write;
            let b: Vec<u8> = r.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|mut f| f.write_all(&b)).expect("logits dump");
        }
        r
    }

    fn forward_in(&mut self, tok: u32, mut x: Vec<f32>, want: bool, ple_id: u32) -> Vec<f32> {
        let n = self.cfg.n_embd;
        let pos = self.toks.len();
        self.toks.push(tok);
        if let Some(mut g) = self.gpu.take() {
            let r = g.step(self, &x, pos, if want { gpu::Want::Logits } else { gpu::Want::Nothing });
            self.gpu = Some(g);
            return r.unwrap_or_else(|e| panic!("resident decode: {e:#}")).0;
        }
        self.tr("inp_scaled", -1, &x);
        let pl = self.ple_inputs(&[ple_id], &x);
        let mut nrm = vec![0f32; n];
        for il in 0..self.n_run() {
            rms_norm_w(&x, &self.layers[il].attn_norm, self.cfg.eps, &mut nrm);
            let mut t0 = std::time::Instant::now();
            let a = self.attn(il, &nrm, pos, 1);
            lap(0, &mut t0);
            let mut an = vec![0f32; n];
            rms_norm_w(&a, &self.layers[il].post_attn_norm, self.cfg.eps, &mut an);
            an.iter_mut().zip(&x).for_each(|(a, x)| *a += x);
            self.tr("attn_out", il as i32, &an);
            let f = self.ffn(il, &an);
            lap(1, &mut t0);
            let os = self.layers[il].out_scale;
            x = an.iter().zip(&f).map(|(a, f)| a + f).collect();
            self.ple_layer(il, &mut x, &pl, 1);
            x.iter_mut().for_each(|v| *v *= os);
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && self.cvec_on {
                crate::cvec::apply_cpu(&mut x, cv, il, 1, 1, true);
            }
            self.tr("l_out", il as i32, &x);
        }
        if !want { return vec![]; }
        let mut t0 = std::time::Instant::now();
        rms_norm_w(&x, &self.out_norm, self.cfg.eps, &mut nrm);
        self.tr("result_norm", -1, &nrm);
        let mut logits = vec![0f32; self.cfg.n_vocab];
        self.tok_embd.matvec(&nrm, &mut logits);
        let cap = self.cfg.softcap;
        if cap > 0.0 { logits.iter_mut().for_each(|l| *l = cap * (*l / cap).tanh()); }
        lap(2, &mut t0);
        self.tr("result_output", -1, &logits);
        logits
    }
}

/// The outputs (`n` floats each, back to back) of the experts `sel` (gate_up, down), expert i on `xs[row[i]]`, on the
/// CPU: integer dots on Q8_K activations where the types have them, as llama.cpp's CPU path.
fn cpu_experts(sel: &[(Mat, Mat)], xs: &[&[f32]], row: &[usize], nf: usize, n: usize) -> Vec<f32> {
    let act = |g: &[f32], w: usize, o: &mut [f32]| for j in 0..w { o[j] = gelu(g[j]) * g[w + j]; };
    let k = sel.len();
    for (g, d) in sel { g.prefetch_expert(0, 1); d.prefetch_expert(0, 1); }
    use crate::cpu_moe::{int_dot, quantize_q8k};
    let (Some(dgu), Some(ddn)) = (int_dot(sel[0].0.ty), int_dot(sel[0].1.ty)) else {
        // An expert type with no integer kernel (BF16 experts of a UD-Q8_K_XL file): each expert through
        // Mat::matvec, which takes every type.
        return sel.iter().zip(row).flat_map(|((g, d), &t)| {
            let mut gu = vec![0f32; 2 * nf];
            g.matvec(xs[t], &mut gu);
            let mut a = vec![0f32; nf];
            act(&gu, nf, &mut a);
            let mut o = vec![0f32; n];
            d.matvec(&a, &mut o);
            o
        }).collect();
    };
    let xq: Vec<_> = xs.iter().map(|x| quantize_q8k(x)).collect();
    let mut gu = vec![0f32; k * 2 * nf];
    gu.par_chunks_mut(16).enumerate().for_each(|(c, ys)| for (j, v) in ys.iter_mut().enumerate() {
        let i = c * 16 + j;
        let (m, r) = (&sel[i / (2 * nf)].0, i % (2 * nf));
        let rb = m.data.len() / m.rows;
        *v = dgu(&m.data[r * rb..(r + 1) * rb], &xq[row[i / (2 * nf)]]);
    });
    let aq: Vec<_> = gu.chunks_exact(2 * nf).map(|g| {
        let mut a = vec![0f32; nf];
        act(g, nf, &mut a);
        quantize_q8k(&a)
    }).collect();
    let mut dv = vec![0f32; k * n];
    dv.par_chunks_mut(16).enumerate().for_each(|(c, ys)| for (j, v) in ys.iter_mut().enumerate() {
        let i = c * 16 + j;
        let (m, r) = (&sel[i / n].1, i % n);
        let rb = m.data.len() / m.rows;
        *v = ddn(&m.data[r * rb..(r + 1) * rb], &aq[i / n]);
    });
    dv
}

/// softmax over all experts, top `k` by probability (ties to the lower index), weights = their probs normalised by the sum (clamped like ggml).
pub fn route(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f32> = logits.iter().map(|&l| (l - mx).exp()).collect();
    let s: f32 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= s);
    let mut idx: Vec<usize> = (0..p.len()).collect();
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
    idx.truncate(k);
    let sum = idx.iter().map(|&i| p[i]).sum::<f32>().max(6.103_515_6e-5);
    idx.into_iter().map(|i| (i, p[i] / sum)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn route_normalises_top_k() {
        let r = route(&[0.0, 2.0, 1.0, 2.0], 2);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 3]);
        assert!((r.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
    }
    /// A prompt fed as one chunk gives the bits of the token-by-token pass on the CPU (the dense tiny model and the
    /// 26B with experts; a model that is not on this machine is skipped).
    #[test]
    fn chunked_prefill_matches_token_by_token() {
        for path in ["/home/vasylt/models/gemma4-uv-0.8b/gemma-4-unified-0.8B-tiny.Q2_K.gguf", "/home/vasylt/models/gemma4-26b/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf",
            "/home/vasylt/models/gemma4-e2b/gemma-4-E2B-it-Q4_0.gguf"] {
            let Ok(g) = Gguf::open(std::path::Path::new(path)) else { continue };
            let toks: Vec<u32> = (0..12).map(|i| 2 + i * 977).collect();
            let (mut a, mut b) = (Gemma4Model::new(&g).unwrap(), Gemma4Model::new(&g).unwrap());
            for &t in &toks[..11] { a.step_opt(t, false); }
            let x = toks[..11].iter().flat_map(|&t| b.embed(t)).collect();
            b.prefill_chunk(&toks[..11], x, &toks[..11]);
            assert_eq!(a.step(toks[11]), b.step(toks[11]), "{path}");
        }
    }
    #[test]
    fn rope_pos0_is_identity() {
        let mut x = [1.0, 2.0, 3.0, 4.0];
        rope_by(&mut x, &rope_table(0, 4, 10000.0, None));
        assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
    }
}
