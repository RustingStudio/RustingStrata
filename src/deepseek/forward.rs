//! Hybrid CPU/GPU forward for DeepSeek-V4.1 (mirrors llama.cpp deepseek41.cpp).
//! Not implemented: indexer top-k (only matters beyond 512 visible compressed rows, i.e. >1024 tokens)
//! and the candidate-block prune (beyond 4096 rows). The window boundary (128) is unverified.
use super::mat::{Mat, matvec_many, matvec_rows, matvec_rows_many, matvec_rows_queued, vec_f32};
use super::ops::*;
use super::host_prefill as host;
use super::{AttnKind, DsConfig};
use crate::gguf::Gguf;
use anyhow::Result;

// Opt-in shape evidence contains positions and dimensions only.
fn shape(pos: usize, layer: usize, op: &str, rows: usize, width: usize) {
    static LOG: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var_os("STRATA_DS_SHAPES").is_some());
    if *LOG { eprintln!("DS_SHAPE {pos} {layer} {op} {rows} {width}"); }
}

struct Hcw<'a> {
    f: Mat<'a>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

struct CompW<'a> {
    kv: Mat<'a>,
    gate: Option<Mat<'a>>,
    norm: Vec<f32>,
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    sinks: Vec<f32>,
    q_a_norm: Vec<f32>,
    kv_a_norm: Vec<f32>,
    wq_a: Mat<'a>,
    wq_b: Mat<'a>,
    wkv: Mat<'a>,
    wo_a: Mat<'a>,
    wo_b: Mat<'a>,
    hc_attn: Hcw<'a>,
    hc_ffn: Hcw<'a>,
    ffn_norm: Vec<f32>,
    gate_inp: Mat<'a>,
    bias: Vec<f32>,
    vision_bias: Option<Vec<f32>>,
    gexps: Mat<'a>,
    uexps: Mat<'a>,
    dexps: Mat<'a>,
    gsh: Mat<'a>,
    ush: Mat<'a>,
    dsh: Mat<'a>,
    comp: Option<CompW<'a>>,
    engram: Option<(Mat<'a>, Vec<f32>)>,
    rope: Rope,
}

#[derive(Default)]
struct Cache {
    raw: Vec<Vec<f32>>,
    comp: Vec<Vec<f32>>,
    pend_v: Vec<Vec<f32>>,
    pend_s: Vec<Vec<f32>>,
}

/// Every layer's attention keys as f16 rows for `mla_attn` (GPU attention): a sink row a layer, then the raw and
/// compressed rows as they come. A row is the key (`head_dim` values, zero-padded to `vd`) and `n_head` more dims,
/// zero but in a layer's sink row, where dim vd + h holds head h's sink logit: head h's query has 1 at dim vd + h,
/// so the sink row scores the sink and adds nothing to V (its first vd dims are zero).
struct Gkv {
    rows: Vec<u16>,
    w: usize,
    vd: usize,
    /// Rows already on the card.
    sent: usize,
    sink: Vec<u32>,
    /// Row of each raw key [layer][position] (u32::MAX: left out, outside every window).
    raw: Vec<Vec<u32>>,
    /// Row of each compressed key [layer][index].
    comp: Vec<Vec<u32>>,
}

impl Gkv {
    fn push(&mut self, k: &[f32]) -> u32 {
        let n = self.rows.len() / self.w;
        self.rows.extend(k.iter().map(|v| half::f16::from_f32(*v).to_bits()));
        self.rows.resize((n + 1) * self.w, 0);
        n as u32
    }
}

/// Image marker for prefill_images. Outside the vocabulary so an image also breaks the next text n-gram.
pub const IMAGE: u32 = u32::MAX;

/// What `STRATA_DS_REPRODUCIBLE` has checked at load and keeps for the model's life, whatever the environment says later.
struct Exact {
    /// Tokens in a chunk.
    chunk: usize,
    /// The values of `KNOBS`.
    knobs: [Option<std::ffi::OsString>; KNOBS.len()],
}
/// Variables that the CUDA backend reads at every launch and that choose a kernel or its blocks. A prompt or step after a change is refused.
const KNOBS: [&str; 12] = ["STRATA_CUDA_BLAS", "STRATA_LLAMA_NUMERICS", "STRATA_MMQ", "STRATA_RPW", "STRATA_RPW_MOE", "STRATA_RPW_DENSE", "STRATA_RPW_TQ",
    "STRATA_GEMV_BLOCK", "STRATA_GEMV_BLOCK_MOE", "STRATA_GEMV_BLOCK_DENSE", "STRATA_SK", "STRATA_MLA_SIMT"];

/// A decode step that was given up (`exact::fail` has the reason). Nothing may run on a GPU for it any more.
#[derive(Debug)]
struct Failed;

pub struct DsModel<'a> {
    pub cfg: DsConfig,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    engram_tab: Option<Mat<'a>>,
    layers: Vec<Layer<'a>>,
    cache: Vec<Cache>,
    /// The keys on each GPU (`mla_attn`), a layer's on the GPU of its matrices; empty: attention on the CPU (no
    /// GPU, or `STRATA_DS_CPU_ATTN`).
    gkv: Vec<Box<Gkv>>,
    /// The GPU of each layer's attention.
    card: Vec<usize>,
    pub toks: Vec<u32>,
    pub trace: bool,
    /// The share of the VRAM-cache misses the CPU computes (`share`), tuned each layer by `balance`.
    cpu_share: std::cell::Cell<f32>,
    host: host::Workspace,
    prefill_chain_enabled: bool,
    /// `STRATA_DS_REPRODUCIBLE`: a prompt or step has the arithmetic of one card on any split and budget, or it is an error.
    exact: Option<Exact>,
    #[cfg(feature = "cvec")]
    cvec: Option<crate::cvec::CvecHost>,
    #[cfg(feature = "cvec")]
    cvec_on: bool,
    #[cfg(feature = "cvec")]
    cvec_kv_on: bool,
}

fn act(gate: f32, up: f32, limit: f32) -> f32 {
    if limit > 1e-6 { swiglu_clamp(gate, up, limit) } else { gate / (1.0 + (-gate).exp()) * up }
}

impl<'a> DsModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        super::mat::dev::exact::usable()?;
        let cfg = DsConfig::from_gguf(g)?;
        let rope_for = |k: AttnKind| match k {
            AttnKind::Window => Rope::new(cfg.rope_base, 1.0, 0.0, cfg.n_rot, 0, cfg.yarn_beta_fast, cfg.yarn_beta_slow),
            _ => Rope::new(cfg.compress_rope_base, 1.0 / cfg.yarn_factor, 1.0, cfg.n_rot, cfg.yarn_orig_ctx as u32, cfg.yarn_beta_fast, cfg.yarn_beta_slow),
        };
        let mut sizes = vec![0; cfg.n_layer];
        for (name, tensor) in &g.tensors {
            if tensor.dims.len() != 2 || name.contains("_exps") || name.contains(".indexer.") { continue; }
            if let Some(il) = name.strip_prefix("blk.").and_then(|s| s.split('.').next()?.parse::<usize>().ok()) {
                if let Some(size) = sizes.get_mut(il) { *size += g.bytes(tensor).len(); }
            }
        }
        super::mat::dev::init(Some(&sizes));
        let mut layers = vec![];
        for (il, size) in sizes.into_iter().enumerate() {
            super::mat::dev_pick(size);
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            let hcw = |s: &str| -> Result<Hcw> { Ok(Hcw { f: m(&format!("hc_{s}_fn.weight"))?, base: v(&format!("hc_{s}_base.weight"))?, scale: v(&format!("hc_{s}_scale.weight"))? }) };
            let comp = if cfg.kv_src[il] == il as i32 {
                Some(CompW {
                    kv: m("attn_compressor_kv.weight")?,
                    gate: if cfg.attn[il] == AttnKind::Csa { Some(m("attn_compressor_gate.weight")?) } else { None },
                    norm: v("attn_compressor_norm.weight")?,
                })
            } else { None };
            let engram = if cfg.engram_index(il).is_some() { Some((m("engram_kv.weight")?, v("engram_gate.weight")?)) } else { None };
            layers.push(Layer {
                attn_norm: v("attn_norm.weight")?, sinks: v("attn_sinks.weight")?, q_a_norm: v("attn_q_a_norm.weight")?, kv_a_norm: v("attn_kv_a_norm.weight")?,
                wq_a: m("attn_q_a.weight")?, wq_b: m("attn_q_b.weight")?, wkv: m("attn_kv.weight")?, wo_a: Mat::load_groups(g, &format!("blk.{il}.attn_output_a.weight"), cfg.o_groups)?, wo_b: m("attn_output_b.weight")?,
                hc_attn: hcw("attn")?, hc_ffn: hcw("ffn")?, ffn_norm: v("ffn_norm.weight")?, gate_inp: m("ffn_gate_inp.weight")?, bias: v("exp_probs_b.bias")?,
                vision_bias: g.tensors.contains_key(&format!("blk.{il}.exp_probs_b_vl.bias"))
                    .then(|| v("exp_probs_b_vl.bias")).transpose()?,
                gexps: m("ffn_gate_exps.weight")?, uexps: m("ffn_up_exps.weight")?, dexps: m("ffn_down_exps.weight")?,
                gsh: m("ffn_gate_shexp.weight")?, ush: m("ffn_up_shexp.weight")?, dsh: m("ffn_down_shexp.weight")?,
                comp, engram, rope: rope_for(cfg.attn[il]),
            });
        }
        let engram_tab = if cfg.engram.is_some() { Some(Mat::load_host(g, "per_layer_token_embd.weight")?) } else { None };
        // A token reads a few scattered rows of this table: MADV_RANDOM, so a page fault reads its page and not a
        // readahead window around it (as the n-gram table in `model.rs`). Nothing when the model fits in RAM.
        if let Some(t) = &engram_tab { crate::weights::random_access(t.data); }
        let n = cfg.n_layer;
        let vd = cfg.head_dim.next_multiple_of(64);
        let card: Vec<usize> = layers.iter().map(|l| match l.wq_b.gpu { Some(i) if i != super::mat::dev::STAGED => super::mat::dev::gpu_of(i), _ => 0 }).collect();
        let on = super::mat::dev_info().is_some() && std::env::var_os("STRATA_DS_CPU_ATTN").is_none() && vd <= 512 && cfg.n_head % 4 == 0;
        let gkv = (0..if on { card.iter().max().map_or(1, |c| c + 1) } else { 0 })
            .map(|_| Box::new(Gkv { rows: vec![], w: vd + cfg.n_head, vd, sent: 0, sink: vec![], raw: vec![vec![]; n], comp: vec![vec![]; n] })).collect();
        let mut m = DsModel {
            tok_embd: Mat::load_host(g, "token_embd.weight")?, out_norm: vec_f32(g, "output_norm.weight")?, out_w: Mat::load(g, "output.weight")?,
            engram_tab, layers, cache: (0..n).map(|_| Cache::default()).collect(), toks: vec![], trace: std::env::var("STRATA_DS_TRACE").is_ok(),
            cpu_share: std::cell::Cell::new(0.5), gkv, card, host: Default::default(),
            exact: None,
            prefill_chain_enabled: on && host::enabled("STRATA_DS_PREFILL_CHAIN")
                && super::mat::dev::get().is_some_and(|g| g.lock().unwrap().chain_enabled()),
            #[cfg(feature = "cvec")]
            cvec: crate::cvec::load_for_own(n, cfg.n_embd, "deepseek41")?,
            #[cfg(feature = "cvec")]
            cvec_on: crate::cvec::active_enabled(),
            #[cfg(feature = "cvec")]
            cvec_kv_on: crate::cvec::active_enabled(),
            cfg,
        };
        let groups: Vec<_> = m.layers.iter().map(|l| {
            let local = l.gsh.gpu.filter(|&id| id != super::mat::dev::STAGED).map(super::mat::dev::gpu_of);
            (l.gexps.data.as_ptr() as usize, l.gexps.data.len() + l.uexps.data.len() + l.dexps.data.len(), local)
        }).collect();
        super::mat::plan_deepseek(&groups);
        m.gkv_build();
        if host::enabled("STRATA_DS_REPRODUCIBLE") { m.set_exact().map_err(|e| anyhow::anyhow!("STRATA_DS_REPRODUCIBLE: {e:#}"))?; }
        Ok(m)
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec(&mut self, host: crate::cvec::CvecHost) {
        self.cvec_on = host.default_on;
        self.cvec_kv_on = host.default_on;
        self.cvec = Some(host);
    }

    /// Whether a control vector changes the residuals after each layer.
    fn steered(&self) -> bool {
        #[cfg(feature = "cvec")]
        return self.cvec.is_some() && self.cvec_on;
        #[cfg(not(feature = "cvec"))]
        false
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

    /// (Re)build the GPU key rows from the caches, leaving out raw rows outside every window; all go up again.
    /// A GPU's key rows: the sinks of every layer, the raw rows of its layers, the compressed rows its layers read.
    fn gkv_build(&mut self) {
        for d in 0..self.gkv.len() {
            let uses = self.uses(d);
            let g = &mut self.gkv[d];
            g.rows.clear();
            g.sent = 0;
            g.sink.clear();
            for l in &self.layers {
                let mut r = vec![0f32; g.vd + l.sinks.len()];
                r[g.vd..].copy_from_slice(&l.sinks);
                let at = g.push(&r);
                g.sink.push(at);
            }
            for (il, c) in self.cache.iter().enumerate() {
                g.comp[il] = if uses[il] { c.comp.iter().map(|k| g.push(k)).collect() } else { vec![] };
                let w0 = c.raw.len().saturating_sub(self.cfg.window);
                g.raw[il] = if self.card[il] != d { vec![] } else {
                    c.raw.iter().enumerate().map(|(p, k)| if p < w0 { u32::MAX } else { g.push(k) }).collect()
                };
            }
        }
    }

    /// Per source layer: whether a layer on GPU `d` reads its compressed rows.
    fn uses(&self, d: usize) -> Vec<bool> {
        let mut u = vec![false; self.layers.len()];
        for (il, &c) in self.card.iter().enumerate() { if c == d { u[self.cfg.kv_src[il].max(0) as usize] = true; } }
        u
    }

    /// The GPU of each layer's attention (its key rows live there).
    pub fn attn_cards(&self) -> &[usize] { &self.card }

    /// Forget the whole sequence (new conversation).
    pub fn reset(&mut self) {
        self.cache.iter_mut().for_each(|c| *c = Cache::default());
        self.gkv_build();
        self.toks.clear();
    }

    /// Whether `tr` writes anything.
    fn dumps(&self) -> bool { self.exact.is_none() && (self.trace || std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some()) }
    fn tr(&self, name: &str, il: i32, v: &[f32]) {
        if self.exact.is_some() { return; }
        if let Ok(dir) = std::env::var("STRATA_DS_DUMP").or_else(|_| std::env::var("STRATA_DUMP")) {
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

    /// The hashed Engram table rows of the token at `pos` (layer slot `e`): the input of `engram_kv`.
    fn engram_rows(en: &super::EngramConfig, tab: Mat, tokens: &[u32], e: usize, pos: usize, rows: &mut [f32]) {
        let (ng, nh) = (en.ngram, en.heads_per_ngram);
        let ncol = (ng - 1) * nh;
        let cid = |t: u32| -> i64 { en.token_map.get(t as usize).map_or(-1, |&c| c as i64) };
        let pad = en.token_map[en.pad_id] as u64;
        let mut blocked = false;
        let mut rolling = 0u64;
        for o in 0..ng {
            let c = pos.checked_sub(o).map_or(-1, |i| cid(tokens[i]));
            blocked |= c < 0;
            let token = if blocked { pad } else { c as u64 };
            rolling ^= token.wrapping_mul(en.multipliers[e * ng + o]);
            if o == 0 { continue; }
            for h in 0..nh {
                let col = (o - 1) * nh + h;
                let id = rolling % en.primes[e * ncol + col] + en.offsets[e * ncol + col];
                tab.row_into(id as usize, &mut rows[col * en.head_dim..(col + 1) * en.head_dim]);
            }
        }
    }

    /// Add the gated Engram value `kv` (`engram_kv` of the token's rows) to the streams `x`.
    fn engram_apply(&self, il: usize, kv: &[f32], x: &mut [f32]) {
        let gatew = &self.layers[il].engram.as_ref().unwrap().1;
        let n = self.cfg.n_embd;
        let (mut xn, mut kn) = (vec![0f32; n], vec![0f32; n]);
        for s in 0..4 {
            rms_norm(&x[s * n..(s + 1) * n], self.cfg.eps, &mut xn);
            rms_norm(&kv[s * n..(s + 1) * n], self.cfg.eps, &mut kn);
            let dot = (0..n).map(|j| xn[j] * kn[j] * gatew[s * n + j]).sum::<f32>() / (n as f32).sqrt();
            let g = 1.0 / (1.0 + (-(dot.signum() * dot.abs().max(1e-6).sqrt())).exp());
            for j in 0..n {
                x[s * n + j] += kv[4 * n + j] * g;
            }
        }
    }

    /// The hyper-connection coefficients of each stream set in `xs`, and the matrices `extra` on the rows `nrms`
    /// ([matrix][token][rows], as `rows`). The rows do not depend on the coefficients, so a decode step runs both in
    /// one GPU round trip.
    fn hc_mix(&self, h: &Hcw<'a>, xs: &[Vec<f32>], extra: &[Mat<'a>], nrms: &[Vec<f32>]) -> Result<(Vec<Hc>, Vec<Vec<f32>>), Failed> {
        let xn: Vec<Vec<f32>> = xs.iter().map(|x| { let mut xn = vec![0f32; x.len()]; rms_norm(x, self.cfg.eps, &mut xn); xn }).collect();
        let (mixes, ys) = if xs.len() == 1 {
            // Job i reads x[i * w..]: the normed streams, then a padded copy of the row for each extra matrix.
            let w = xn[0].len();
            let mut x = xn[0].clone();
            for _ in extra { x.extend(&nrms[0]); x.resize(x.len() + w - nrms[0].len(), 0.0); }
            let ms: Vec<Mat<'a>> = std::iter::once(h.f).chain(extra.iter().copied()).collect();
            let y = self.many(&ms, &x, w)?;
            let mut at = 0;
            let mut ys: Vec<Vec<f32>> = ms.iter().map(|m| { at += m.rows; y[at - m.rows..at].to_vec() }).collect();
            (ys.remove(0), ys)
        } else {
            let mixes = self.rows(&[h.f], &xn.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?.swap_remove(0);
            (mixes, self.rows(extra, &nrms.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?)
        };
        Ok((mixes.chunks_exact(24).map(|m| hc_coeffs(m, &h.scale, &h.base, self.cfg.hc_eps, self.cfg.hc_iters)).collect(), ys))
    }

    /// The matrices that read attention's normed row: wq_a, wkv and the compressor's kv and gate.
    fn first(&self, il: usize) -> Vec<Mat<'a>> {
        let l = &self.layers[il];
        let mut first = vec![l.wq_a, l.wkv];
        if let Some(cw) = &l.comp { first.push(cw.kv); first.extend(cw.gate); }
        first
    }

    /// Attention of layer `il` for `nt` tokens at `p0..`, given `ys`, the matrices of `first` on their normed rows:
    /// their outputs, token after token. Empty when the prefill chain left them in `dest` on the layer's GPU.
    fn attention(&mut self, il: usize, p0: usize, nt: usize, ys: Vec<Vec<f32>>, dest: Option<&crate::backend::Buf>) -> Result<Vec<f32>, Failed> {
        use rayon::prelude::*;
        let profile = nt > 1 && std::env::var_os("STRATA_DS_PROF").is_some();
        let mut last = profile.then(std::time::Instant::now);
        let mut elapsed = || last.as_mut().map_or(0.0, |t| {
            let now = std::time::Instant::now();
            let ms = (now - *t).as_secs_f64() * 1e3;
            *t = now;
            ms
        });
        let first = self.first(il);
        let cfg = &self.cfg;
        let (nh, hd, ql) = (cfg.n_head, cfg.head_dim, cfg.q_lora);
        let l = &self.layers[il];
        // Each token's outputs of `first`, concatenated as one `matvec_many` gives them.
        let y0: Vec<Vec<f32>> = (0..nt).map(|t| first.iter().zip(&ys).flat_map(|(m, y)| y[t * m.rows..(t + 1) * m.rows].iter().copied()).collect()).collect();
        shape(p0, il, "q_norm", y0.len(), ql);
        shape(p0, il, "kv_norm", y0.len(), hd);
        if l.comp.is_some() {
            shape(p0, il, "compressor", ys[2].len() / hd, hd);
            if let Some(gate) = ys.get(3) { shape(p0, il, "compressor_gate", gate.len() / hd, hd); }
        }
        let qr: Vec<f32> = y0.iter().flat_map(|y| { let mut r = vec![0f32; ql]; rms_norm_w(&y[..ql], &l.q_a_norm, cfg.eps, &mut r); r }).collect();
        if nt == 1 { self.tr("qr_norm", il as i32, &qr); }

        // Source ownership is constant across the chunk.
        let readers: Vec<_> = (0..self.gkv.len()).filter(|&d| {
            self.layers[il].comp.is_some() && self.card.iter().zip(&cfg.kv_src).any(|(&card, &src)| card == d && src == il as i32)
        }).collect();
        // The cache, token after token: the raw row, and on source layers the compressor's pending rows.
        let src = cfg.kv_src[il].max(0) as usize;
        let ratio = match cfg.attn[il] { AttnKind::Window => 0, AttnKind::Csa => 2, AttnKind::Hca => 1 };
        let previous = self.cache[il].comp.len();
        for (t, y) in y0.iter().enumerate() {
            let pos = p0 + t;
            let kv0_pre = &y[ql..];
            let mut kv = vec![0f32; hd];
            rms_norm_w(&kv0_pre[..hd], &self.layers[il].kv_a_norm, self.cfg.eps, &mut kv);
            self.layers[il].rope.apply(&mut kv, pos, false);
            if nt == 1 { self.tr("kv", il as i32, &kv); }
            if let Some(cw) = &self.layers[il].comp {
                let v = kv0_pre[hd..2 * hd].to_vec();
                let s = if cw.gate.is_some() { kv0_pre[2 * hd..3 * hd].to_vec() } else { vec![0f32; hd] };
                let c = &mut self.cache[il];
                c.pend_v.push(v);
                c.pend_s.push(s);
                if c.pend_v.len() == ratio {
                    let mut comp = vec![0f32; hd];
                    if ratio == 1 {
                        comp.copy_from_slice(&c.pend_v[0]);
                    } else {
                        // CSA always combines two rows. Avoid allocating a softmax vector per head dimension.
                        for j in 0..hd {
                            let (a, b) = (c.pend_s[0][j], c.pend_s[1][j]);
                            let mx = a.max(b);
                            let (a, b) = ((a - mx).exp(), (b - mx).exp());
                            let z = a + b;
                            comp[j] = a / z * c.pend_v[0][j] + b / z * c.pend_v[1][j];
                        }
                    }
                    c.pend_v.clear();
                    c.pend_s.clear();
                    let g = c.comp.len();
                    let mut row = vec![0f32; hd];
                    rms_norm_w(&comp, &cw.norm, self.cfg.eps, &mut row);
                    if nt == 1 { self.tr("comp_latent", il as i32, &row); }
                    self.layers[il].rope.apply(&mut row, g * ratio, false);
                    for &d in &readers {
                        let g = &mut self.gkv[d];
                        let r = g.push(&row);
                        g.comp[il].push(r);
                    }
                    self.cache[il].comp.push(row);
                }
            }
            if let Some(g) = self.gkv.get_mut(self.card[il]) { let r = g.push(&kv); g.raw[il].push(r); }
            self.cache[il].raw.push(kv);
        }
        if l.comp.is_some() { shape(p0, il, "compressor_norm", self.cache[il].comp.len() - previous, hd); }
        // This forward uses all causal compressed keys, without a learned top-k indexer.
        let keys = (p0 + nt).min(cfg.window) + (p0 + nt).checked_div(ratio).unwrap_or(0).min(self.cache[src].comp.len());
        shape(p0, il, "key_list_with_sink", nt, 1 + keys);
        shape(p0, il, "attention", qr.len() / ql, nh * hd);
        // One decode token, no dumps: wq_b, attention, wo_a and wo_b chained on the GPU, one readback.
        if nt == 1 && !self.dumps() && let Some(y) = self.attn_chain(il, p0, &qr) { return Ok(y); }
        if nt == 1 && self.exact.is_some() { return self.attn_again(il, p0, nt, |m| m.attn_chain(il, p0, &qr)); }
        let optimize = nt > 1 && !self.dumps();
        if self.prefill_chain_enabled && optimize && nt == 512 {
            let result = self.prefill_chain(il, p0, &qr, dest);
            if host::enabled("STRATA_DS_PROF") {
                eprintln!("DS_PREFILL_CHAIN {p0} {il} {nt} {}", result.is_some() as u8);
            }
            if let Some(y) = result {
                shape(p0, il, "wo_a", nt, nh * hd / self.cfg.o_groups);
                shape(p0, il, "wo_b", nt, self.layers[il].wo_b.cols);
                return Ok(y);
            }
        }
        let cfg = &self.cfg;
        let fast = optimize && self.reuses_buffers(nt);
        let l = &self.layers[il];
        let nr = l.rope.n_dims;
        let cs = if fast { host::coefficients(&l.rope, p0, nt) } else { vec![] };
        if fast && !self.gkv.is_empty() {
            let d = self.card[il];
            let groups: Vec<_> = (0..cfg.o_groups).map(|g| l.wo_a.group(g, cfg.o_groups)).collect();
            if let Some((idx, ns, cnt)) = self.key_lists(il, p0, nt) {
                let g = &mut self.gkv[d];
                let result = self.host.project(d, &**g as *const Gkv as usize, g.sent, &g.rows,
                    &idx, ns, &cnt, &qr, l.wq_b, &groups, nh, hd, g.w, g.vd, nr, &cs);
                if host::enabled("STRATA_DS_PROF") {
                    eprintln!("DS_HOST_PREFILL {p0} {il} {nt} {}", result.is_some() as u8);
                }
                if let Some(oa) = result {
                    g.sent = g.rows.len() / g.w;
                    shape(p0, il, "wo_a", nt, nh * hd / cfg.o_groups);
                    shape(p0, il, "wo_b", nt, l.wo_b.cols);
                    return Ok(rows(&[l.wo_b], &oa.chunks_exact(l.wo_b.cols).collect::<Vec<_>>()).swap_remove(0));
                }
            }
        }
        let prep_ms = elapsed();
        let mut q = self.rows(&[l.wq_b], &qr.chunks_exact(ql).collect::<Vec<_>>())?.swap_remove(0);
        let rope = l.rope;
        let angles = (nt > 1).then(|| rope.angles(p0, nt));
        let rotate = |h: &mut [f32], t, inverse| match &angles {
            Some(a) => rope.apply_angles(h, a, t, inverse),
            None => rope.apply(h, p0 + t, inverse),
        };
        if nt > 1 {
            q.par_chunks_exact_mut(nh * hd).enumerate().for_each(|(t, qt)| {
                for h in qt.chunks_exact_mut(hd) { rotate(h, t, false); }
            });
        } else {
            for h in q.chunks_exact_mut(hd) { rotate(h, 0, false); }
        }
        if nt == 1 { self.tr("q", il as i32, &q); }
        let query_ms = elapsed();
        let mut gpu = self.attn_gpu(il, p0, &q);
        if self.exact.is_some() && gpu.is_none() { gpu = Some(self.attn_again(il, p0, nt, |m| m.attn_gpu(il, p0, &q))?); }
        let device_ms = elapsed();
        let path = if gpu.is_some() { "gpu" } else if self.gkv.is_empty() { "cpu" } else { "cpu-fallback" };

        let cfg = &self.cfg;
        let l = &self.layers[il];
        let (raw, comp) = (&self.cache[il].raw, &self.cache[src].comp);
        let scale = 1.0 / (hd as f32).sqrt();
        // Token t sees the raw rows of its window and the compressed rows complete by its position (src <= il, so
        // the source layer has already run this chunk). Every (token, head) is independent: spread over the cores.
        let mut out = vec![0f32; nt * nh * hd];
        if let Some(y) = gpu {
            out.par_chunks_mut(hd).enumerate().for_each(|(i, o)| {
                o.copy_from_slice(&y[i * (y.len() / (nt * nh))..][..hd]);
                rotate(o, i / nh, true);
            });
        } else { out.par_chunks_mut(hd).enumerate().for_each(|(i, o)| {
            let (t, h) = (i / nh, i % nh);
            let pos = p0 + t;
            let w0 = (pos + 1).saturating_sub(cfg.window);
            let ncomp = if ratio == 0 { 0 } else { ((pos + 1) / ratio).min(comp.len()) };
            let keys: Vec<&[f32]> = raw[w0..=pos].iter().map(|k| &k[..]).chain(comp[..ncomp].iter().map(|k| &k[..hd])).collect();
            let qh = &q[i * hd..(i + 1) * hd];
            let mut sc: Vec<f32> = keys.iter().map(|k| k.iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale).collect();
            let mx = sc.iter().cloned().fold(l.sinks[h], f32::max);
            let mut z = (l.sinks[h] - mx).exp();
            for s in sc.iter_mut() { *s = (*s - mx).exp(); z += *s; }
            for (s, k) in sc.iter().zip(&keys) {
                for j in 0..hd { o[j] += s / z * k[j]; }
            }
            rotate(o, t, true);
        }); }
        let host_ms = elapsed();
        if nt == 1 { self.tr("attn_derope", il as i32, &out); }
        let og = cfg.o_groups;
        let gsz = nh * hd / og;
        let subs: Vec<_> = (0..og).map(|g| l.wo_a.group(g, og)).collect();
        let oa = if nt == 1 {
            matvec_many(&subs, &out, gsz)
        } else if fast {
            let mut x = vec![0.; out.len()];
            host::transpose(&out, &mut x, nt, og, gsz);
            let y = self.rows_many(&subs.iter().map(|m| (*m, nt)).collect::<Vec<_>>(), &x)?;
            let mut oa = vec![0.; y.len()];
            host::transpose(&y, &mut oa, og, nt, subs[0].rows);
            oa
        } else {
            // Group g reads its slice of every token's heads; the outputs come back group-major.
            let x: Vec<f32> = (0..og).flat_map(|g| out.chunks_exact(nh * hd).flat_map(move |o| o[g * gsz..(g + 1) * gsz].iter().copied())).collect();
            let y = self.rows_many(&subs.iter().map(|m| (*m, nt)).collect::<Vec<_>>(), &x)?;
            let r = subs[0].rows;
            (0..nt).flat_map(|t| (0..og).flat_map(move |g| (g * nt + t) * r..(g * nt + t + 1) * r)).map(|i| y[i]).collect()
        };
        shape(p0, il, "wo_a", out.len() / (nh * hd), gsz);
        shape(p0, il, "wo_b", oa.len() / l.wo_b.cols, l.wo_b.cols);
        if nt == 1 { self.tr("attn_wo_a", il as i32, &oa); }
        let output = self.rows(&[l.wo_b], &oa.chunks_exact(l.wo_b.cols).collect::<Vec<_>>())?.swap_remove(0);
        if profile {
            // Wall time, including copies. The host stage includes attention itself on CPU fallback.
            eprintln!("DS_ATTN pos={p0} layer={il} nt={nt} path={path} ms prep={prep_ms:.2} query_rope={query_ms:.2} gpu_with_copies={device_ms:.2} host_derope={host_ms:.2} output={:.2}", elapsed());
        }
        Ok(output)
    }

    /// Whether the attention of a chunk of `nt` tokens goes through reused host buffers (`host_prefill`), which fall back by themselves.
    fn reuses_buffers(&self, nt: usize) -> bool { self.exact.is_none() && reuse_buffers(std::env::var("STRATA_DS_PREFILL_HOST").ok().as_deref(), self.prefill_chain_enabled && nt <= 512) }

    /// Attention of layer `il` on the GPU (`mla_attn`) for the roped queries `q` of the tokens at `p0..`, their keys
    /// already in the caches: [token][head][vd], before the de-rope. None without GPU attention or on failure.
    fn attn_gpu(&mut self, il: usize, p0: usize, q: &[f32]) -> Option<Vec<f32>> {
        let cfg = &self.cfg;
        let d = self.card[il];
        let (nh, hd) = (cfg.n_head, cfg.head_dim);
        let nt = q.len() / (nh * hd);
        let (idx, ns, cnt) = self.key_lists(il, p0, nt)?;
        let g = self.gkv.get_mut(d)?;
        let (w, vd) = (g.w, g.vd);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut qg = vec![0f32; nt * nh * w];
        for (i, d) in qg.chunks_exact_mut(w).enumerate() {
            for (d, v) in d.iter_mut().zip(&q[i * hd..(i + 1) * hd]) { *d = v * scale; }
            d[vd + i % nh] = 1.0;
        }
        let n = g.rows.len() / w;
        let y = super::mat::mla_attn_on(d, &**g as *const Gkv as usize, g.sent, &qg, &g.rows, Some((&idx, ns)), &cnt, nh, w, vd)?;
        g.sent = n;
        Some(y)
    }

    fn prefill_chain(&mut self, il: usize, p0: usize, qr: &[f32], dest: Option<&crate::backend::Buf>) -> Option<Vec<f32>> {
        let (idx, ns, cnt) = self.key_lists(il, p0, 512)?;
        let d = self.card[il];
        let l = &self.layers[il];
        let og = self.cfg.o_groups;
        let groups: Vec<_> = (0..og).map(|i| l.wo_a.group(i, og)).collect();
        let cs = host::coefficients(&l.rope, p0, 512);
        let g = self.gkv.get_mut(d)?;
        let y = super::mat::dev::get()?.lock().unwrap().prefill_chain(d,
            &**g as *const Gkv as usize, g.sent, &g.rows, &idx, ns, &cnt, qr,
            l.wq_b, &groups, l.wo_b, &cs, l.rope.n_dims, self.cfg.n_head,
            self.cfg.head_dim, g.w, g.vd, dest)?;
        g.sent = g.rows.len() / g.w;
        Some(y)
    }

    /// `attention`'s wq_b, GPU attention, de-rope, wo_a and wo_b for one decode token at `p0` in one round trip
    /// (`ds_attn_on`), its keys already in the caches. None where that does not apply.
    fn attn_chain(&mut self, il: usize, p0: usize, qr: &[f32]) -> Option<Vec<f32>> {
        let (idx, ..) = self.key_lists(il, p0, 1)?;
        let (d, nh, hd) = (self.card[il], self.cfg.n_head, self.cfg.head_dim);
        let l = &self.layers[il];
        let cs: Vec<f32> = (0..l.rope.n_dims / 2).flat_map(|i| { let (c, s) = l.rope.cs(p0 as f32, i); [c, s] }).collect();
        let subs: Vec<_> = (0..self.cfg.o_groups).map(|g| l.wo_a.group(g, self.cfg.o_groups)).collect();
        let g = &mut self.gkv[d];
        let n = g.rows.len() / g.w;
        let y = super::mat::ds_attn_on(d, &**g as *const Gkv as usize, g.sent, &g.rows, &idx, qr, &l.wq_b, &subs, &l.wo_b, &cs, nh, hd, g.w, g.vd, 1.0 / (hd as f32).sqrt())?;
        g.sent = n;
        Some(y)
    }

    /// Each of the `nt` tokens at `p0..` its key rows in layer `il`'s GPU rows (as in `attention`: the sink, its
    /// window's raw rows, the compressed rows complete by its position), padded to `ns` each, and their counts.
    fn key_lists(&self, il: usize, p0: usize, nt: usize) -> Option<(Vec<u32>, usize, Vec<i32>)> {
        let cfg = &self.cfg;
        let g = self.gkv.get(self.card[il])?;
        let src = cfg.kv_src[il].max(0) as usize;
        let ratio = match cfg.attn[il] { AttnKind::Window => 0, AttnKind::Csa => 2, AttnKind::Hca => 1 };
        let lists: Vec<Vec<u32>> = (0..nt).map(|t| {
            let pos = p0 + t;
            let w0 = (pos + 1).saturating_sub(cfg.window);
            let ncomp = if ratio == 0 { 0 } else { ((pos + 1) / ratio).min(g.comp[src].len()) };
            std::iter::once(g.sink[il]).chain(g.raw[il][w0..=pos].iter().copied()).chain(g.comp[src][..ncomp].iter().copied()).collect()
        }).collect();
        let ns = lists.iter().map(|l| l.len()).max()?;
        let idx: Vec<u32> = lists.iter().flat_map(|l| l.iter().copied().chain(std::iter::repeat(0)).take(ns)).collect();
        let cnt: Vec<i32> = lists.iter().map(|l| l.len() as i32).collect();
        Some((idx, ns, cnt))
    }

    pub(super) fn supports_images(&self) -> bool {
        self.layers.iter().all(|l| l.vision_bias.as_ref().is_some_and(|b| b.len() == self.cfg.n_expert))
    }

    fn router_bias(&self, il: usize, token: u32) -> &[f32] {
        let l = &self.layers[il];
        if token == IMAGE { l.vision_bias.as_deref().unwrap() } else { &l.bias }
    }

    /// The MoE FFN of one token: `cur` its normed row, `logits` the router's on it.
    fn ffn(&self, il: usize, token: u32, cur: &[f32], logits: &[f32]) -> Result<Vec<f32>, Failed> {
        let t0 = std::time::Instant::now();
        let cfg = &self.cfg;
        let l = &self.layers[il];
        self.tr("ffn_moe_logits", il as i32, &logits);
        let mut sel = route(&logits, self.router_bias(il, token), cfg.n_used, cfg.weights_norm, cfg.weights_scale);
        // debug: force llama.cpp's expert ids (STRATA_DS_FORCE_TOPK=dir of i32 dumps, prompt tokens only) to separate routing flips from math errors
        if self.exact.is_none() && let Some(dir) = std::env::var_os("STRATA_DS_FORCE_TOPK") {
            let pos = self.cache[0].raw.len().saturating_sub(1);
            if let Ok(b) = std::fs::read(std::path::Path::new(&dir).join(format!("ffn_moe_topk-{il}.f32"))) {
                if (pos + 1) * 24 <= b.len() {
                    let ids: Vec<usize> = (0..6).map(|k| u32::from_le_bytes(b[(pos * 6 + k) * 4..][..4].try_into().unwrap()) as usize).collect();
                    let p = |i: usize| { let l = logits[i]; (if l > 20.0 { l } else { l.exp().ln_1p() }).sqrt() };
                    let sum: f32 = ids.iter().map(|&i| p(i)).sum();
                    sel = ids.into_iter().map(|i| (i, p(i) / (sum + 1e-20) * cfg.weights_scale)).collect();
                }
            }
        }
        let ids: Vec<f32> = sel.iter().map(|s| s.0 as f32).collect();
        self.tr("ffn_moe_topk", il as i32, &ids);
        let n = cfg.n_embd;
        let mut out = vec![0f32; n];
        if !crate::weights::preloaded() && std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
            for &(e, _) in &sel {
                for m in [&l.gexps, &l.uexps, &l.dexps] { m.prefetch_expert(e, cfg.n_expert); }
            }
        }
        let t1 = std::time::Instant::now();
        let (ne, lim) = (cfg.n_expert, cfg.clamp_exp[il]);
        let (share, fixed) = self.share();
        let (batch, n_miss) = super::mat::dev::routed([l.gexps, l.uexps, l.dexps], ne, sel.iter().map(|s| s.0), share);
        let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
        for ((_, [g, u, d], cpu), &(_, w)) in batch.into_iter().zip(&sel) {
            let side = if cpu { &mut on_cpu } else { &mut on_gpu };
            side.push((g, u, d, w));
        }
        PROF[3].fetch_add(1000 * on_gpu.iter().filter(|x| x.0.gpu.is_some_and(|i| i != u32::MAX)).count() as u64, std::sync::atomic::Ordering::Relaxed);
        // On the cards alone, with one card's kernels: the host's activation rounds otherwise.
        if self.exact.is_some() {
            let y = self.ffn_exact(il, cur, &on_gpu);
            PROF[1].fetch_add(t1.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            PROF[0].fetch_add((t1 - t0).as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            return y;
        }
        // The shared expert rides with the routed ones on the GPU (weight 1) when it has their shape and clamp: no
        // round trips of its own. A trace keeps it apart, for its own dump.
        let apart = self.trace || super::mat::dev_info().is_none() || cfg.n_shared != 1 || lim != cfg.clamp_shexp[il]
            || !l.gsh.gpu.is_some_and(|i| i != u32::MAX);
        if !apart { on_gpu.push((l.gsh, l.ush, l.dsh, 1.0)); }
        let gpu_side = || {
            let t = std::time::Instant::now();
            if on_gpu.is_empty() { return (vec![0f32; n], 0.0); }
            // One round trip with the clamp on the device, else two (gates and ups, then downs).
            let col = |i: usize| -> Vec<Mat<'a>> { on_gpu.iter().map(|x| [x.0, x.1, x.2][i]).collect() };
            let mix = match super::mat::swiglu_experts(&col(0), &col(1), &col(2), cur, 1, lim) {
                Some(dy) => {
                    let mut mix = vec![0f32; n];
                    for (x, d) in on_gpu.iter().zip(dy.chunks_exact(n)) {
                        for (m, v) in mix.iter_mut().zip(d) { *m += x.3 * v; }
                    }
                    mix
                }
                None => crate::hy4::forward::run_experts(&on_gpu, cur, lim, n),
            };
            (mix, t.elapsed().as_secs_f32())
        };
        let cpu_side = || {
            let t = std::time::Instant::now();
            (crate::hy4::forward::run_experts(&on_cpu, cur, lim, n), t.elapsed().as_secs_f32())
        };
        let ((a, tg), (b, tc)) = if on_cpu.is_empty() || on_gpu.is_empty() { (gpu_side(), cpu_side()) } else { rayon::join(gpu_side, cpu_side) };
        if !fixed && n_miss > 0 { self.balance(tg, tc); }
        for j in 0..n { out[j] += a[j] + b[j]; }
        PROF[1].fetch_add(t1.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        PROF[0].fetch_add((t1 - t0).as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        if !apart { return Ok(out); }
        self.tr("ffn_moe_out", il as i32, &out);
        let ts = std::time::Instant::now();
        let fs = cfg.n_ff_exp * cfg.n_shared;
        let (mut g, mut u, mut d) = (vec![0f32; fs], vec![0f32; fs], vec![0f32; n]);
        l.gsh.matvec(cur, &mut g);
        l.ush.matvec(cur, &mut u);
        for j in 0..fs { g[j] = act(g[j], u[j], cfg.clamp_shexp[il]); }
        l.dsh.matvec(&g, &mut d);
        prof(4, ts);
        self.tr("ffn_shexp", il as i32, &d);
        for j in 0..n { out[j] += d[j]; }
        Ok(out)
    }

    /// Check once, at load, that prompts and steps can run on the cards with one card's arithmetic, and take the room they need.
    fn set_exact(&mut self) -> Result<()> {
        use super::mat::dev::{STAGED, get, gpu_of};
        let set = |k: &str| std::env::var_os(k).is_some();
        for k in ["STRATA_DS_TRACE", "STRATA_DS_DUMP", "STRATA_DUMP", "STRATA_DS_FORCE_TOPK", "STRATA_DS_CPU_ATTN"] { anyhow::ensure!(!set(k), "not with {k}"); }
        // Ways to run a prompt that round otherwise, or fall back to one that does.
        for k in ["STRATA_DS_PREFILL_CHAIN", "STRATA_DS_PREFILL_RESIDENT", "STRATA_DS_PREFILL_HOST"] { anyhow::ensure!(!host::enabled(k), "not with {k}=1"); }
        let number = |k: &str, unset: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(unset).max(1);
        anyhow::ensure!(number("STRATA_DS_PREFILL_GROUP", 1) == 1, "STRATA_DS_PREFILL_GROUP={} (only 1)", number("STRATA_DS_PREFILL_GROUP", 1));
        // Asked here, so that a change before the first step comes too late.
        anyhow::ensure!(super::mat::batching() && std::env::var("STRATA_DS_BATCH").as_deref() != Ok("0"), "not with STRATA_DS_BATCH=0");
        // Taken only by GEMMs of 1,024 rows and more, and only where its 128 MiB fit beside the experts.
        anyhow::ensure!(std::env::var("STRATA_CUDA_BLAS").as_deref() != Ok("1"), "not with STRATA_CUDA_BLAS=1");
        let share = std::env::var("STRATA_DS_CPU_SHARE").ok();
        anyhow::ensure!(share.as_ref().is_none_or(|v| v.parse() == Ok(0f32)), "STRATA_DS_CPU_SHARE={} (only 0)", share.unwrap());
        let gpus = get().ok_or_else(|| anyhow::anyhow!("no GPU"))?;
        let cuda = gpus.lock().unwrap().equal_cuda_cards();
        anyhow::ensure!(cfg!(test) || cuda, "CUDA cards of one kind only");
        anyhow::ensure!(!self.gkv.is_empty(), "attention cannot run on these cards");
        let on = |what: &str, m: &Mat| match m.gpu.filter(|&i| i != STAGED) {
            Some(i) => Ok(gpu_of(i)),
            None => Err(anyhow::anyhow!("{what} did not fit in VRAM")),
        };
        on("output.weight", &self.out_w)?;
        let (nt, room) = (number("STRATA_DS_CHUNK", 512), gpus.lock().unwrap().most_tokens(self.cfg.n_embd));
        anyhow::ensure!(nt <= room, "STRATA_DS_CHUNK={nt} (at most {room})");
        let (mut most, mut projections, mut experts) = (0, vec![], vec![]);
        for (il, l) in self.layers.iter().enumerate() {
            let name = |n: &str| format!("blk.{il}.{n}");
            for (n, m) in [("attn_q_b", &l.wq_b), ("attn_output_a", &l.wo_a), ("attn_output_b", &l.wo_b)] {
                anyhow::ensure!(on(&name(n), m)? == self.card[il], "{} is not on its layer's card", name(n));
            }
            for (n, m) in [("attn_q_a", &l.wq_a), ("attn_kv", &l.wkv), ("hc_attn_fn", &l.hc_attn.f), ("hc_ffn_fn", &l.hc_ffn.f), ("ffn_gate_inp", &l.gate_inp),
                ("ffn_gate_shexp", &l.gsh), ("ffn_up_shexp", &l.ush), ("ffn_down_shexp", &l.dsh)] { on(&name(n), m)?; }
            if let Some(c) = &l.comp { on(&name("attn_compressor_kv"), &c.kv)?; if let Some(g) = &c.gate { on(&name("attn_compressor_gate"), g)?; } }
            if let Some((kv, _)) = &l.engram { on(&name("engram_kv"), kv)?; }
            anyhow::ensure!(self.cfg.clamp_exp[il] > 0.0, "layer {il} has no activation clamp");
            let expert = [&l.gexps, &l.uexps, &l.dexps];
            // Such a matrix is converted when it gets a slot, and copied as it is when it gets none.
            for m in expert { anyhow::ensure!(crate::backend::upload_type(m.ty) == m.ty, "layer {il}: {} experts", m.ty.name()); }
            // The tile GEMMs of a prompt know no scale.
            let shared = [&l.gsh, &l.ush, &l.dsh];
            anyhow::ensure!(expert.iter().chain(shared.iter().filter(|_| self.joins(il))).all(|m| m.scale == 1.0), "layer {il} has scaled experts");
            projections.extend([l.wq_a, l.wkv, l.wq_b, l.wo_b, l.hc_attn.f, l.hc_ffn.f, l.gate_inp, l.gsh, l.ush, l.dsh]);
            projections.extend((0..self.cfg.o_groups).map(|g| l.wo_a.group(g, self.cfg.o_groups)));
            if let Some(c) = &l.comp { projections.push(c.kv); projections.extend(c.gate); }
            projections.extend(l.engram.as_ref().map(|e| e.0));
            experts.push(expert.map(|m| m.expert_host(0, self.cfg.n_expert)));
            let bytes = |m: &Mat| m.data.len().next_multiple_of(64);
            most = most.max(expert.map(|m| bytes(&m.expert_host(0, self.cfg.n_expert))).iter().sum::<usize>() * self.cfg.n_used + [&l.gsh, &l.ush, &l.dsh].map(bytes).iter().sum::<usize>());
        }
        let (nh, lists) = (self.cfg.n_head, 1 + self.cfg.window + nt);
        let attention: Vec<_> = self.gkv.iter().enumerate().map(|(d, g)| self.card.contains(&d).then_some([4 * nt * nh * g.w, 4 * nt * lists, 4 * nt, 4 * nt * nh * g.vd])).collect();
        let mut d = gpus.lock().unwrap();
        d.reserve_chunk(nt, &projections, &experts, &attention)?;
        // Room for a token's experts, which is more than the smallest wave of a chunk needs: one expert.
        d.reserve_staging(most)?;
        drop(d);
        self.exact = Some(Exact { chunk: nt, knobs: KNOBS.map(|k| std::env::var_os(k)) });
        crate::say!("STRATA_DS_REPRODUCIBLE: identical model, settings, token history, chunk boundaries and prefix construction produce identical logits across supported GPU counts and budgets; a prompt or step that cannot is an error");
        Ok(())
    }

    /// Whether a request with this many images can start: an error before anything of it is encoded or sent to a GPU.
    pub(super) fn takes(&mut self, images: usize) -> Result<()> {
        anyhow::ensure!(self.exact.is_none() || images == 0, "STRATA_DS_REPRODUCIBLE: no images");
        self.ready()
    }

    /// An error if the GPUs were given up on (`Dev::drain`).
    fn ready(&mut self) -> Result<()> {
        if let Some(e) = &self.exact && let Some(i) = (0..KNOBS.len()).find(|&i| std::env::var_os(KNOBS[i]) != e.knobs[i]) {
            self.reset();
            anyhow::bail!("STRATA_DS_REPRODUCIBLE: {} changed after the load", KNOBS[i]);
        }
        let Some(why) = super::mat::dev::exact::broken() else { return Ok(()) };
        self.reset();
        anyhow::bail!("{why}")
    }

    /// `matvec_many`; with `exact` only in one batch on the cards, else the step fails.
    fn many(&self, ms: &[Mat], x: &[f32], xs: usize) -> Result<Vec<f32>, Failed> {
        if self.exact.is_none() { return Ok(matvec_many(ms, x, xs)); }
        super::mat::matvec_many_opt(ms, x, xs).ok_or_else(|| {
            super::mat::dev::exact::fail("a GPU refused a decode step's matrices".into());
            Failed
        })
    }

    /// `f` on the cards, which are free again when it has failed and the prompt or step is given up.
    fn on_cards<R>(&self, f: impl FnOnce(&mut super::mat::dev::Dev) -> Result<R>) -> Result<R, Failed> {
        let y = f(&mut super::mat::dev::get().unwrap().lock().unwrap());
        y.map_err(|e| { super::mat::dev::exact::fail(format!("{e:#}")); Failed })
    }

    /// `matvec_rows_many`; with `exact` only on the cards and with the kernels of each whole projection, else the prompt fails.
    fn rows_many(&self, jobs: &[(Mat, usize)], x: &[f32]) -> Result<Vec<f32>, Failed> {
        if self.exact.is_none() { return Ok(matvec_rows_many(jobs, x)); }
        self.on_cards(|d| d.rows_many_exact(jobs, x))
    }

    /// `rows`; with `exact` a single row through `many`, and several as in `rows_many`.
    fn rows(&self, ms: &[Mat], xs: &[&[f32]]) -> Result<Vec<Vec<f32>>, Failed> {
        if self.exact.is_none() { return Ok(rows(ms, xs)); }
        if xs.len() != 1 { return ms.iter().map(|m| self.on_cards(|d| d.rows_exact(m, xs))).collect(); }
        let y = self.many(ms, xs[0], 0)?;
        let mut at = 0;
        Ok(ms.iter().map(|m| { at += m.rows; y[at - m.rows..at].to_vec() }).collect())
    }

    /// The attention of the `nt` tokens at `p0..` once more, by `run`, after giving up expert slots for its key rows and buffers. Refused again, the prompt or
    /// step fails. No expert has been looked up for this layer yet, so no address of a slot is held.
    fn attn_again(&mut self, il: usize, p0: usize, nt: usize, run: impl FnOnce(&mut Self) -> Option<Vec<f32>>) -> Result<Vec<f32>, Failed> {
        let (d, nh) = (self.card[il], self.cfg.n_head);
        let g = &self.gkv[d];
        // What `mla_with` puts side by side, with the lists of keys; the attention of one token takes less.
        let keys = self.key_lists(il, p0, nt).map_or(0, |l| l.1);
        let scratch = 4 * nt * nh * (g.w + g.vd) + 4 * nt * (keys + 1) + 64;
        // Once for everything it lacks, and not on a card that could not say its work has ended. What the kernel allocates itself is less.
        let room = super::mat::dev::get().is_some_and(|dev| {
            let mut dev = dev.lock().unwrap();
            let lacks = dev.attention_lacks(d, &**g as *const Gkv as usize, g.rows.len() / g.w, 2 * g.w, scratch);
            dev.give_up_slots(d, lacks.max(super::mat::dev::SLOT))
        });
        if room && let Some(y) = run(self) { return Ok(y); }
        super::mat::dev::exact::fail(format!("GPU {} refused the attention of layer {il}", self.card[il]));
        Err(Failed)
    }

    /// The end of `ffn` with `exact`: the routed experts and the shared one on their cards, summed on the host in the router's order, the
    /// shared one last, as `ffn` sums a batch of one card.
    fn ffn_exact(&self, il: usize, cur: &[f32], routed: &[(Mat, Mat, Mat, f32)]) -> Result<Vec<f32>, Failed> {
        let (l, n, lim, lim_sh) = (&self.layers[il], self.cfg.n_embd, self.cfg.clamp_exp[il], self.cfg.clamp_shexp[il]);
        let mut experts: Vec<[Mat; 3]> = routed.iter().map(|e| [e.0, e.1, e.2]).collect();
        let joins = self.cfg.n_shared == 1 && lim == lim_sh;
        if joins { experts.push([l.gsh, l.ush, l.dsh]); }
        let mut out = vec![0f32; n];
        let y = super::mat::dev::get().unwrap().lock().unwrap().experts_exact(&experts, cur, lim);
        match y {
            Ok(y) => for (d, w) in y.chunks_exact(n).zip(routed.iter().map(|e| e.3).chain([1.0])) {
                for (o, v) in out.iter_mut().zip(d) { *o += w * v; }
            },
            Err(e) => { super::mat::dev::exact::fail(format!("{e:#}")); return Err(Failed); }
        }
        if joins { return Ok(out); }
        // A shared expert of another width or clamp runs apart, as on one card.
        let y = self.many(&[l.gsh, l.ush], cur, 0)?;
        let (g, u) = y.split_at(l.gsh.rows);
        let a: Vec<f32> = g.iter().zip(u).map(|(g, u)| act(*g, *u, lim_sh)).collect();
        for (o, v) in out.iter_mut().zip(self.many(&[l.dsh], &a, 0)?) { *o += v; }
        Ok(out)
    }

    /// Whether the shared expert of layer `il` runs in the batch of a chunk's routed ones, where it lies on a card: one type a projection, and
    /// one clamp.
    fn joins(&self, il: usize) -> bool {
        let (cfg, l) = (&self.cfg, &self.layers[il]);
        cfg.n_shared == 1 && cfg.clamp_exp[il] == cfg.clamp_shexp[il] && [l.gsh.ty, l.ush.ty, l.dsh.ty] == [l.gexps.ty, l.uexps.ty, l.dexps.ty]
    }

    /// The CPU's share of a layer's VRAM-cache misses, and whether it is fixed (no GPU, or `STRATA_DS_CPU_SHARE`;
    /// `--fixed-experts` is 0: every expert on the GPU).
    fn share(&self) -> (f32, bool) {
        if self.exact.is_some() { return (0.0, true); }
        static FIXED: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let fixed = *FIXED.get_or_init(|| {
            let share = std::env::var("STRATA_DS_CPU_SHARE").ok().and_then(|v| v.parse().ok());
            share.or(std::env::var_os("STRATA_FIXED_EXPERTS").map(|_| 0.0))
        });
        if super::mat::dev_info().is_none() { return (1.0, true); }
        (fixed.unwrap_or(self.cpu_share.get()).clamp(0.0, 1.0), fixed.is_some())
    }

    /// Move the CPU share toward the side that finished first (GPU time `tg`, CPU time `tc`).
    fn balance(&self, tg: f32, tc: f32) {
        if tg + tc > 0.0 { self.cpu_share.set((self.cpu_share.get() + 0.1 * (tg - tc) / (tg + tc)).clamp(0.0, 1.0)); }
    }

    /// `ffn` for the rows of a prefill chunk, token-major. A routed expert is read once for every token that picked
    /// it; experts are split between the GPU and the CPU like the misses in `ffn` (as `gigachat4::forward::ffn_batch`).
    fn ffn_batch(&self, il: usize, tokens: &[u32], xs: &[&[f32]], logits: &[f32], record: Option<&mut Vec<usize>>) -> Result<Vec<f32>, Failed> {
        use rayon::prelude::*;
        let t0 = std::time::Instant::now();
        let cfg = &self.cfg;
        let l = &self.layers[il];
        let (ne, n, lim, lim_sh) = (cfg.n_expert, cfg.n_embd, cfg.clamp_exp[il], cfg.clamp_shexp[il]);
        let biases: Vec<&[f32]> = tokens.iter().map(|&t| self.router_bias(il, t)).collect();
        let sels = route_rows(logits, ne, &biases, |lg, bias| route(lg, bias, cfg.n_used, cfg.weights_norm, cfg.weights_scale));
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for (t, sel) in sels.iter().enumerate() {
            for (k, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, k)); }
        }
        if !crate::weights::preloaded() && std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
            by_e.keys().collect::<Vec<_>>().par_iter().for_each(|&&e| {
                for m in [&l.gexps, &l.uexps, &l.dexps] { m.prefetch_expert(e, ne); }
            });
        }
        let t1 = std::time::Instant::now();
        let (share, fixed) = self.share();
        if let Some(ids) = record { ids.extend(by_e.keys().copied()); }
        let (batch, n_miss) = super::mat::dev::routed([l.gexps, l.uexps, l.dexps], ne, by_e.keys().copied(), share);
        let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
        for (e, mats, cpu) in batch {
            let side = if cpu { &mut on_cpu } else { &mut on_gpu };
            side.push((e, mats));
        }
        // swiglu_chunk needs one weight type per projection. On 1214 the shared
        // Q5_K expert would force every routed IQ expert back to individual calls.
        let sh = (self.joins(il) && l.gsh.gpu.is_some_and(|i| i != u32::MAX)).then_some([l.gsh, l.ush, l.dsh]);
        let rows_of = |e: usize| -> Vec<&[f32]> { by_e[&e].iter().map(|&(t, _)| xs[t]).collect() };
        // (token, place, weight) of each expert's rows; the shared one's place is the last.
        let pairs_of = |experts: &[(usize, [Mat<'a>; 3])]| -> Vec<Vec<(usize, usize, f32)>> {
            let routed = experts.iter().map(|(e, _)| by_e[e].iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect());
            routed.chain(sh.map(|_| (0..xs.len()).map(|t| (t, cfg.n_used, 1.0)).collect())).collect()
        };
        if self.exact.is_some() {
            // No slot is given up between the lookups above and the end of this: their addresses stay good.
            let experts: Vec<[Mat; 3]> = on_gpu.iter().map(|g| g.1).chain(sh).collect();
            let mut out = self.on_cards(|d| d.chunk_exact(&experts, &pairs_of(&on_gpu), &xs.concat(), cfg.n_used + 1, lim))?;
            PROF[1].fetch_add(t1.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            PROF[0].fetch_add((t1 - t0).as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            if sh.is_none() {
                // Apart, as on one card: the host's activation, and its sum after the others'.
                let ts = std::time::Instant::now();
                let (g, u) = (self.rows(&[l.gsh], xs)?.swap_remove(0), self.rows(&[l.ush], xs)?.swap_remove(0));
                let a = activate(g, &u, l.gsh.rows, lim_sh);
                let d = self.rows(&[l.dsh], &a.chunks_exact(l.gsh.rows).collect::<Vec<_>>())?.swap_remove(0);
                for (o, d) in out.iter_mut().zip(&d) { *o += d; }
                prof(4, ts);
            }
            return Ok(out);
        }
        let gpu = || {
            let t = std::time::Instant::now();
            if on_gpu.is_empty() { return (vec![], None, 0.0); }
            let col = |i: usize| -> Vec<Mat<'a>> { on_gpu.iter().map(|g| g.1[i]).chain(sh.map(|s| s[i])).collect() };
            let pairs = pairs_of(&on_gpu);
            if let Some(sum) = super::mat::swiglu_chunk(&col(0), &col(1), &col(2), &pairs, &xs.concat(), cfg.n_used + 1, lim) {
                return (vec![], Some((sum, sh.is_some())), t.elapsed().as_secs_f32());
            }
            // An adaptive share follows the times of both sides: there the GPU's stay what they were.
            let out = swiglu_experts(&on_gpu, &rows_of, (share, fixed) == (0.0, true), lim);
            (out, None, t.elapsed().as_secs_f32())
        };
        let cpu = || {
            let t = std::time::Instant::now();
            let out: Vec<(usize, Vec<f32>)> = on_cpu.par_iter().map(|(e, [g, u, d])| (*e, swiglu_rows(g, u, d, &rows_of(*e), lim))).collect();
            (out, t.elapsed().as_secs_f32())
        };
        let ((a, gsum, tg), (b, tc)) = if on_cpu.is_empty() || on_gpu.is_empty() { (gpu(), cpu()) } else { rayon::join(gpu, cpu) };
        if !fixed && n_miss > 0 { self.balance(tg, tc); }
        // Each token sums its experts in its own selection order, as `ffn` does; the shared expert comes last.
        let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
        for (e, dy) in a.iter().chain(&b) {
            for (&(t, k), d) in by_e[e].iter().zip(dy.chunks_exact(n)) { ds[t][k] = d; }
        }
        let mut out = vec![0f32; xs.len() * n];
        out.par_chunks_exact_mut(n).enumerate().for_each(|(t, o)| {
            // An expert of the device's chunk has no row here: its weighted output is in `gsum`.
            for (d, &(_, w)) in ds[t].iter().zip(&sels[t]).filter(|(d, _)| !d.is_empty()) {
                for j in 0..n { o[j] += w * d[j]; }
            }
            if let Some((g, _)) = &gsum { for j in 0..n { o[j] += g[t * n + j]; } }
        });
        PROF[1].fetch_add(t1.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        PROF[0].fetch_add((t1 - t0).as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        if gsum.as_ref().is_none_or(|g| !g.1) {
            let ts = std::time::Instant::now();
            let d = swiglu_rows(&l.gsh, &l.ush, &l.dsh, &xs, lim_sh);
            for (o, d) in out.iter_mut().zip(&d) { *o += d; }
            prof(4, ts);
        }
        Ok(out)
    }

    /// Feed one token at the next position; returns logits.
    pub fn step(&mut self, tok: u32) -> Vec<f32> { self.try_step(tok).unwrap_or_else(|e| panic!("{e:#}")) }

    /// `step`, or why it has no logits; the sequence is forgotten then.
    pub fn try_step(&mut self, tok: u32) -> Result<Vec<f32>> {
        if self.exact.is_some() { self.ready()?; }
        let logits = self.forward(&[tok], 1, true, &mut std::iter::empty(), &mut []);
        if self.exact.is_some() { self.usable(logits) } else { Ok(logits) }
    }

    /// `logits`, unless an unresolved device error invalidated this prompt or step.
    /// Clears sequence state when invalid so no partial KV cache survives.
    fn usable(&mut self, logits: Vec<f32>) -> Result<Vec<f32>> {
        let Some(why) = super::mat::dev::take_lost() else { return Ok(logits) };
        self.reset();
        anyhow::bail!("{why}")
    }

    /// Feed prompt tokens; logits of the last one. All but the last run layer-major in chunks of `STRATA_DS_CHUNK`
    /// tokens (default 512, or 1 with a trace or tensor dump). STRATA_DS_PREFILL_GROUP=N visits N
    /// chunks per layer on CPU or with all misses assigned to the GPU. The default is one chunk.
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let logits = self.ready().map(|_| self.prefill_rows(toks, &[])).and_then(|l| self.usable(l));
        logits.unwrap_or_else(|e| panic!("{e:#}"))
    }

    /// Feed one projection row per IMAGE position, in prompt order, including delimiters and newlines.
    pub fn prefill_images(&mut self, toks: &[u32], images: &[Vec<f32>]) -> Result<Vec<f32>> {
        anyhow::ensure!(toks.iter().filter(|&&id| id == IMAGE).count() == images.len(), "image token count mismatch");
        anyhow::ensure!(images.is_empty() || self.supports_images(), "missing DeepSeek vision routing bias");
        anyhow::ensure!(images.iter().all(|row| row.len() == self.cfg.n_embd), "wrong DeepSeek image embedding width");
        self.takes(images.len())?;
        let logits = self.prefill_rows(toks, images);
        self.usable(logits)
    }

    fn prefill_rows(&mut self, toks: &[u32], images: &[Vec<f32>]) -> Vec<f32> {
        let mut features = images.iter().map(Vec::as_slice);
        let Some((&last, head)) = toks.split_last() else { return vec![] };
        let kept = self.exact.as_ref().map(|e| e.chunk);
        let dump = self.dumps();
        let chunk: usize = kept.or_else(|| std::env::var("STRATA_DS_CHUNK").ok().and_then(|v| v.parse().ok())).unwrap_or(if dump { 1 } else { 512 });
        let chunk = chunk.max(1);
        let requested = if kept.is_some() { 1 } else { std::env::var("STRATA_DS_PREFILL_GROUP").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1) };
        // Cache hits can change with the visit order. Keep the original schedule when misses
        // can move between CPU and GPU, or when tracing the order of individual tokens.
        let (mut group, mut fallback_why, mut snapshot) = (1usize, None, None);
        if requested > 1 && head.len() > chunk {
            let force_topk = std::env::var_os("STRATA_DS_FORCE_TOPK").is_some();
            let on_gpu = !dump && !force_topk && super::mat::dev_info().is_some();
            let fixed_gpu_only = !on_gpu || (chunk > 1 && self.share() == (0.0, true));
            (group, fallback_why) = prefill_group_gate(
                requested,
                chunk,
                head.len(),
                dump,
                force_topk,
                on_gpu,
                fixed_gpu_only,
            );
            // A single-row tail uses the decode kernels. Finish any grouped work
            // and put the expert slots back in chunk order before running it.
            if group > 1 && on_gpu {
                let min_bytes = if self.cfg.n_expert > 0 {
                    self.layers.iter().flat_map(|l| [l.gexps, l.uexps, l.dexps])
                        .map(|m| m.expert_host(0, self.cfg.n_expert).data.len()).min().unwrap_or(0)
                } else { 0 };
                match super::mat::dev::snapshot(min_bytes) {
                    super::mat::dev::GroupReady::SingleCard => {}
                    super::mat::dev::GroupReady::Ready(saved) => snapshot = Some(saved),
                    super::mat::dev::GroupReady::Disabled(why) => { group = 1; fallback_why = Some(why); }
                }
            }
        }
        if let Some(why) = fallback_why {
            note_group_fallback(requested, why);
        }
        let tail = usize::from(snapshot.is_some() && head.len() % chunk == 1);
        let (body, tail) = head.split_at(head.len() - tail);
        let count = if snapshot.is_some() { body.len().div_ceil(chunk) * self.cfg.n_layer } else { 0 };
        let mut order = vec![Vec::new(); count];
        let mut offset = 0;
        let (mut groups_formed, mut grouped_chunks, mut single_chunks) = (0usize, 0usize, 0usize);
        for batch in body.chunks(chunk.saturating_mul(group)) {
            if crate::serve::prefill_cancelled() { break; }
            if batch.len() == 1 { self.host.finish(); }
            let chunks = batch.len().div_ceil(chunk);
            if chunks > 1 { groups_formed += 1; grouped_chunks += chunks; } else { single_chunks += 1; }
            self.forward(batch, chunk, false, &mut features, &mut order[offset..]);
            if snapshot.is_some() { offset += chunks * self.cfg.n_layer; }
            if self.exact.is_some() && super::mat::dev::has_lost() { self.host.finish(); return vec![]; }
            crate::term::prefilled(batch.len());
        }
        if requested > 1 && std::env::var_os("STRATA_DS_PROF").is_some() {
            eprintln!("DS_PREFILL_GROUP requested {requested} group_limit {group} groups {groups_formed} grouped_chunks {grouped_chunks} single_chunks {single_chunks} tail {}", tail.len());
        }
        // No more multi-row attention. Release both DMA slabs before replay or decode.
        self.host.finish();
        if let Some(saved) = snapshot {
            let stacks: Vec<_> = self.layers.iter().map(|l| [l.gexps, l.uexps, l.dexps]).collect();
            super::mat::dev::restore_order(saved, &stacks, self.cfg.n_expert, &order[..offset]);
            if super::mat::dev::has_lost() { return vec![]; }
        }
        if crate::serve::prefill_cancelled() { return vec![]; }
        if !tail.is_empty() {
            self.forward(tail, 1, false, &mut features, &mut []);
            crate::term::prefilled(1);
            if super::mat::dev::has_lost() { return vec![]; }
        }
        let logits = self.forward(&[last], 1, true, &mut features, &mut []);
        debug_assert!(features.next().is_none());
        crate::term::prefilled(1);
        logits
    }

    /// Buffers to keep the residuals of `group` full chunks on the GPUs of a split, when asked for and every matrix the
    /// layers apply there is on its layer's GPU. The experts must be too (no CPU share), as for a grouped prefill.
    /// When asked for but not possible, says why once.
    fn resident(&self, group: usize) -> Option<super::mat::dev::resident::Body> {
        use super::mat::dev::{STAGED, gpu_of, resident::Body};
        if self.exact.is_some() || !host::enabled("STRATA_DS_PREFILL_RESIDENT") { return None; }
        let fits = |il: usize| {
            let (l, first) = (&self.layers[il], self.first(il));
            Body::fits(self.cfg.n_embd, &first, l.gate_inp.rows, ([&l.wq_b, &l.wo_a, &l.wo_b], [self.cfg.n_head, self.gkv[0].w, self.gkv[0].vd]))
                && first.iter().chain([&l.hc_attn.f, &l.hc_ffn.f, &l.gate_inp, &l.wq_b, &l.wo_a, &l.wo_b]).all(|m| m.gpu.is_some_and(|id| id != STAGED && gpu_of(id) == self.card[il]))
        };
        let why = if !self.prefill_chain_enabled { Some("the CUDA prefill chain is not active (STRATA_DS_PREFILL_CHAIN)".to_string()) }
            else if group > super::mat::dev::resident::MAX_CHUNKS {
                Some(format!("a group of {group} chunks is over the {} the pinned slab holds (STRATA_DS_PREFILL_GROUP)", super::mat::dev::resident::MAX_CHUNKS))
            }
            else if super::mat::dev::resident::slab_kept() { Some("an earlier copy on a GPU never ended, and its pinned memory is kept".to_string()) }
            else if self.trace || std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some() { Some("a trace or dump is on".to_string()) }
            else if self.card.iter().all(|&d| d == self.card[0]) { Some("the layers are on one GPU".to_string()) }
            else if super::mat::dev::max_margin() > 0 { Some("--vram-margin is set".to_string()) }
            else if self.layers.iter().any(|l| [l.hc_attn.f, l.hc_ffn.f].iter().any(super::mat::dev::resident::quantizes)) { Some("a hyper-connection matrix is quantized".to_string()) }
            else if self.steered() { Some("a control vector is on, which changes the residuals on the host".to_string()) }
            else if self.share() != (0.0, true) { Some("the CPU share of the experts is not fixed at 0".to_string()) }
            else { (0..self.cfg.n_layer).find(|&il| !fits(il)).map(|il| format!("layer {il}'s outputs or residuals do not fit the buffers, or one of its matrices is not on its GPU")) };
        if let Some(why) = why { no_effect(&why); return None; }
        let body = Body::new(self.cfg.n_embd, group);
        if body.is_none() { no_effect("the GPU backend has no resident kernels, or the pinned slab was refused"); }
        body
    }

    /// The key rows of layer `il`'s GPU after the attention of a full chunk at `p0`, and its longest key list.
    fn keys_after(&self, il: usize, p0: usize) -> (usize, usize) {
        let (cfg, d, end) = (&self.cfg, self.card[il], p0 + 512);
        let ratio = match cfg.attn[il] { AttnKind::Window => 0, AttnKind::Csa => 2, AttnKind::Hca => 1 };
        let read = self.layers[il].comp.is_some() && self.card.iter().zip(&cfg.kv_src).any(|(&card, &src)| card == d && src == il as i32);
        let comp = if read { (self.cache[il].pend_v.len() + 512).checked_div(ratio).unwrap_or(0) } else { 0 };
        (self.gkv[d].rows.len() / self.gkv[d].w + 512 + comp, 1 + end.min(cfg.window) + end.checked_div(ratio).unwrap_or(0))
    }

    /// Layer `il` of `forward` with the residuals on its GPU. The coefficients and the experts' input stay on the
    /// host, so every rounding is that of the host path. Ok(true) when the attention ran on the host. Err says how
    /// far the layer got when a GPU step was refused, so the host path can finish it (`Short`).
    fn resident_layer(&mut self, body: &mut super::mat::dev::resident::Body, il: usize, p0: usize, toks: &[u32], xs: &[Vec<f32>], pre: &mut [[f32; 4]],
                      order: Option<&mut Vec<usize>>) -> Result<bool, Short> {
        use rayon::prelude::*;
        let (hc_eps, iters, eps) = (self.cfg.hc_eps, self.cfg.hc_iters, self.cfg.eps);
        let coeffs = |h: &Hcw, mix: &[f32]| -> Vec<Hc> { mix.par_chunks_exact(24).map(|m| hc_coeffs(m, &h.scale, &h.base, hc_eps, iters)).collect() };
        // Nothing of this layer has run before the attention: a refusal up to there hands the whole layer over.
        // After it the cache holds this layer's keys, so the host path finishes only the FFN half (`Short::Ffn`).
        // A failed `post` is a GPU fault with the cache already written: no host path can redo it.
        const FAULT: &str = "a GPU fault after this layer's attention";
        let th = std::time::Instant::now();
        body.input(self.card[il], xs).ok_or(Short::Layer)?;
        let ((rows, list), l, d, g) = (self.keys_after(il, p0), &self.layers[il], self.card[il], &self.gkv[self.card[il]]);
        let chain = ([&l.wq_b, &l.wo_a, &l.wo_b], [self.cfg.n_head, g.w, g.vd]);
        if !super::mat::dev::resident::room_for_attention(d, &**g as *const Gkv as usize, rows, chain, l.rope.n_dims, list) { return Err(Short::Layer); }
        let (mix, ys, _) = body.side(pre, &l.attn_norm, eps, l.hc_attn.f, &self.first(il), false).ok_or(Short::Layer)?;
        let a = coeffs(&l.hc_attn, &mix);
        let out = body.output().ok_or(Short::Layer)?;
        prof(5, th);
        let ta = std::time::Instant::now();
        let att = self.attention(il, p0, toks.len(), ys, Some(&out)).expect("nothing is given up here");
        prof(2, ta);
        debug_assert_eq!(self.gkv[d].rows.len() / self.gkv[d].w, rows);
        let th = std::time::Instant::now();
        body.post(&a, (!att.is_empty()).then_some(&att)).expect(FAULT);
        for (p, a) in pre.iter_mut().zip(&a) { *p = a.pre; }
        if body.settle().is_none() { return Err(Short::Ffn(a)); }
        let l = &self.layers[il];
        let Some((mix, lg, nrms)) = body.side(pre, &l.ffn_norm, eps, l.hc_ffn.f, &[l.gate_inp], true) else { return Err(Short::Ffn(a)) };
        let f = coeffs(&l.hc_ffn, &mix);
        prof(5, th);
        // The same expert visit record as the host path's: a grouped prefill replays it to restore the slots.
        let ff = self.ffn_batch(il, toks, &nrms.chunks_exact(self.cfg.n_embd).collect::<Vec<_>>(), &lg[0], order).expect("nothing is given up here");
        let th = std::time::Instant::now();
        body.post(&f, Some(&ff)).expect(FAULT);
        for (p, f) in pre.iter_mut().zip(&f) { *p = f.pre; }
        prof(5, th);
        Ok(!att.is_empty())
    }

    /// The FFN half of layer `il` on the host, after the attention's `hc_post`: `a` that sublayer's coefficients.
    fn ffn_half(&mut self, il: usize, p0: usize, toks: &[u32], xs: &mut [Vec<f32>], pre: &mut [[f32; 4]], a: &[Hc], order: Option<&mut Vec<usize>>) -> Result<(), Failed> {
        let (n, nt, eps) = (self.cfg.n_embd, toks.len(), self.cfg.eps);
        let th = std::time::Instant::now();
        let curs: Vec<Vec<f32>> = xs.iter().zip(a).map(|(x, a)| { let mut o = vec![0f32; n]; hc_collapse(x, &a.pre, &mut o); o }).collect();
        shape(p0, il, "hc_ffn_pre", curs.len(), n);
        if nt == 1 { self.tr("hc_ffn_pre", il as i32, &curs[0]); }
        let nrms: Vec<Vec<f32>> = curs.iter().map(|c| { let mut o = vec![0f32; c.len()]; rms_norm_w(c, &self.layers[il].ffn_norm, eps, &mut o); o }).collect();
        shape(p0, il, "ffn_norm", nrms.len(), n);
        shape(p0, il, "hc_ffn_rms", xs.len(), 4 * n);
        shape(p0, il, "hc_ffn_mix", xs.len(), 4 * n);
        if nt == 1 { self.tr("ffn_norm", il as i32, &nrms[0]); }
        // The router reads the normed row with the hyper-connection mix: one round trip.
        let (f, mut lg) = self.hc_mix(&self.layers[il].hc_ffn, xs, &[self.layers[il].gate_inp], &nrms)?;
        prof(5, th);
        let lg = lg.swap_remove(0);
        shape(p0, il, "router", lg.len() / self.cfg.n_expert, self.cfg.n_expert);
        let ff = if nt == 1 { self.ffn(il, toks[0], &nrms[0], &lg)? } else { self.ffn_batch(il, toks, &nrms.iter().map(|c| c.as_slice()).collect::<Vec<_>>(), &lg, order)? };
        if nt == 1 { self.tr("ffn_out", il as i32, &ff); }
        let th = std::time::Instant::now();
        shape(p0, il, "hc_ffn_post", ff.len() / n, 4 * n);
        for (((x, ff), f), p) in xs.iter_mut().zip(ff.chunks_exact(n)).zip(&f).zip(pre.iter_mut()) {
            let mut x2 = vec![0f32; 4 * n];
            hc_post(ff, x, f, &mut x2);
            *x = x2;
            *p = f.pre;
        }
        #[cfg(feature = "cvec")]
        if let Some(cv) = &self.cvec && self.cvec_on {
            for x in xs.iter_mut() {
                crate::cvec::apply_cpu(x, cv, il, 4, 1, true);
            }
        }
        prof(5, th);
        if nt == 1 { self.tr("l_out", il as i32, &xs[0]); }
        Ok(())
    }

    /// Layer-major pass over consecutive tokens; the logits of the last one when `want`. One token is a decode step. Given up, it has
    /// none, and `usable` says why.
    fn forward<'b>(&mut self, toks: &[u32], chunk: usize, want: bool, features: &mut dyn Iterator<Item = &'b [f32]>, order: &mut [Vec<usize>]) -> Vec<f32> {
        self.pass(toks, chunk, want, features, order).unwrap_or_default()
    }
    fn pass<'b>(&mut self, toks: &[u32], chunk: usize, want: bool, features: &mut dyn Iterator<Item = &'b [f32]>, order: &mut [Vec<usize>]) -> Result<Vec<f32>, Failed> {
        let t_all = std::time::Instant::now();
        let (n, nt, p0) = (self.cfg.n_embd, toks.len(), self.toks.len());
        debug_assert!(nt != 1 || self.host.is_empty());
        self.toks.extend_from_slice(toks);
        let live = self.cfg.n_layer * (1 + self.cfg.window) + self.cache.iter().map(|c| c.comp.len()).sum::<usize>();
        if self.gkv.iter().any(|g| g.rows.len() / g.w > 2 * live + 4096) { self.gkv_build(); }
        let mut xs = Vec::with_capacity(nt);
        for (i, block) in toks.chunks(chunk).enumerate() {
            shape(p0 + i * chunk, self.cfg.n_layer, "embed", block.len(), 4 * n);
            xs.extend(block.iter().map(|&t| {
                let mut x = vec![0f32; 4 * n];
                if t == IMAGE { x[..n].copy_from_slice(features.next().unwrap()); }
                else { self.tok_embd.row_into(t as usize, &mut x[..n]); }
                x.copy_within(..n, n);
                x.copy_within(..2*n, 2*n);
                x
            }));
        }
        if nt == 1 { self.tr("hc_init", -1, &xs[0]); }
        // Each token's collapse weights of the previous sublayer.
        let mut pre = vec![[1.0f32, 0.0, 0.0, 0.0]; nt];
        let norm = |x: &[f32], w: &[f32], eps: f32| { let mut o = vec![0f32; x.len()]; rms_norm_w(x, w, eps, &mut o); o };
        let collapse = |x: &[f32], w: &[f32; 4]| { let mut o = vec![0f32; n]; hc_collapse(x, w, &mut o); o };
        // Revisit a layer's weights while they are still hot. Each chunk keeps its own
        // matrix shapes and sees only the keys up to each token's absolute position.
        let text: Vec<usize> = (0..nt).filter(|&i| toks[i] != IMAGE).collect();
        let th = std::time::Instant::now();
        let group = resident_group(nt, chunk, want, text.len() == nt);
        // Slots, scratch and free memory per GPU, before the buffers are allocated (`STRATA_DS_PROF`).
        let held = (group > 0 && host::enabled("STRATA_DS_PREFILL_RESIDENT") && host::enabled("STRATA_DS_PROF")).then(super::mat::dev::resident::held);
        let mut resident = if group > 0 { self.resident(group) } else { None };
        if resident.is_some() { prof(5, th); }
        // One warning per forward each: the attention on the host, and the residuals leaving the GPUs.
        let mut warned = (false, false);
        let starts = (0..nt).step_by(chunk);
        for (il, start) in (0..self.cfg.n_layer).flat_map(|il| starts.clone().map(move |i| (il, i))) {
            let end = start.saturating_add(chunk).min(nt);
            let (p0, nt, k) = (p0 + start, end - start, start / chunk);
            let (toks, pre) = (&toks[start..end], &mut pre[start..end]);
            let (before, rest) = xs.split_at_mut(start);
            let (xs, after) = rest.split_at_mut(end - start);
            let eps = self.cfg.eps;
            // A short last chunk of a group is not resident: it runs the host path.
            let held_chunk = resident.as_ref().is_some_and(|b| k < b.group());
            if held_chunk && let Some(body) = &mut resident {
                let th = std::time::Instant::now();
                body.leave(k, self.card[il], self.cfg.engram_index(il).is_some(), xs).expect("the prompt's residuals on the GPU");
                prof(5, th);
            } else if let Some(body) = &mut resident {
                body.shed().expect("the prompt's residuals on the GPU");
            }
            if let Some(e) = self.cfg.engram_index(il)
                && let text = &text[text.partition_point(|&i| i < start)..text.partition_point(|&i| i < end)]
                && !text.is_empty()
            {
                let t = std::time::Instant::now();
                use rayon::prelude::*;
                let kvw = self.layers[il].engram.as_ref().unwrap().0;
                let (en, tab, tokens) = (self.cfg.engram.as_ref().unwrap(), self.engram_tab.unwrap(), &self.toks);
                let mut rs = vec![0.0; text.len() * kvw.cols];
                let fill = |(i, r)| Self::engram_rows(en, tab, tokens, e, p0 + (text[i] - start), r);
                if text.len() == 1 { fill((0, &mut rs[..])); }
                else { rs.par_chunks_mut(kvw.cols).enumerate().for_each(fill); }
                shape(p0, il, "engram", rs.len() / kvw.cols, kvw.cols);
                let kv = self.rows(&[kvw], &rs.chunks_exact(kvw.cols).collect::<Vec<_>>())?.swap_remove(0);
                for (&i, kv) in text.iter().zip(kv.chunks_exact(kvw.rows)) { self.engram_apply(il, kv, &mut xs[i - start]); }
                prof(6, t);
                if nt == 1 { self.tr("engram_out", il as i32, &xs[0]); }
            }
            if nt == 1 { self.tr("layer_inp", il as i32, &xs[0]); }
            let mut ffn_only = None;
            if held_chunk && let Some(body) = &mut resident {
                match self.resident_layer(body, il, p0, toks, xs, pre, order.get_mut(k * self.cfg.n_layer + il)) {
                    Ok(host_attention) => {
                        if host_attention && !warned.0 {
                            crate::say!("warning: DeepSeek prefill at {p0}: a layer's attention ran on the host (the GPU chain was refused); its rounding may differ from the chain's");
                            warned.0 = true;
                        }
                        let th = std::time::Instant::now();
                        body.park().expect("a GPU fault after this layer");
                        prof(5, th);
                        continue;
                    }
                    Err(short) => {
                        // Every chunk of the group back to its host rows, each from its own current copy: earlier
                        // chunks have finished this layer, later ones the previous layer.
                        let mut rows: Vec<&mut [Vec<f32>]> = before.chunks_mut(chunk).collect();
                        rows.push(&mut *xs);
                        rows.extend(after.chunks_mut(chunk));
                        resident.take().unwrap().drain(&mut rows).expect("the prompt's residuals back from the GPU");
                        if !warned.1 {
                            crate::say!("warning: DeepSeek prefill at {p0}: the residuals left the GPUs at layer {il} (short of GPU memory, or a GPU step was refused); the prompt goes on with them on the host");
                            warned.1 = true;
                        }
                        if let Short::Ffn(a) = short { ffn_only = Some(a); }
                    }
                }
            }
            if let Some(a) = ffn_only {
                self.ffn_half(il, p0, toks, xs, pre, &a, order.get_mut(start / chunk * self.cfg.n_layer + il))?;
                continue;
            }
            let th = std::time::Instant::now();
            let curs: Vec<Vec<f32>> = xs.iter().zip(pre.iter()).map(|(x, p)| collapse(x, p)).collect();
            shape(p0, il, "hc_attn_pre", curs.len(), n);
            if nt == 1 { self.tr("hc_attn_pre", il as i32, &curs[0]); }
            let nrms: Vec<Vec<f32>> = curs.iter().map(|c| norm(c, &self.layers[il].attn_norm, eps)).collect();
            shape(p0, il, "attn_norm", nrms.len(), n);
            shape(p0, il, "hc_attn_rms", xs.len(), 4 * n);
            shape(p0, il, "hc_attn_mix", xs.len(), 4 * n);
            if nt == 1 { self.tr("attn_norm", il as i32, &nrms[0]); }
            let (a, ys) = self.hc_mix(&self.layers[il].hc_attn, xs, &self.first(il), &nrms)?;
            prof(5, th);
            let ta = std::time::Instant::now();
            let att = self.attention(il, p0, nt, ys, None)?;
            PROF[2].fetch_add(ta.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
            if nt == 1 { self.tr("attn_out", il as i32, &att); }
            let th = std::time::Instant::now();
            shape(p0, il, "hc_attn_post", att.len() / n, 4 * n);
            for ((x, at), a) in xs.iter_mut().zip(att.chunks_exact(n)).zip(&a) {
                let mut x2 = vec![0f32; 4 * n];
                hc_post(at, x, a, &mut x2);
                *x = x2;
            }
            if nt == 1 { self.tr("hc_attn_post", il as i32, &xs[0]); }
            prof(5, th);
            self.ffn_half(il, p0, toks, xs, pre, &a, order.get_mut(start / chunk * self.cfg.n_layer + il))?;
        }
        if let Some(body) = resident {
            let th = std::time::Instant::now();
            let chunks = body.group();
            // The buffers and the pinned slab go back before the caller replays the expert order or decodes.
            body.finish();
            prof(5, th);
            if let Some(before) = &held {
                for (d, (a, b)) in before.iter().zip(super::mat::dev::resident::held()).enumerate() {
                    eprintln!("DS_PREFILL_RESIDENT {p0} layers {} chunks {chunks} card {d}: slots {} {} scratch {} {} free {}",
                        self.cfg.n_layer, a.0, b.0, a.1, b.1, a.2);
                }
            }
        }
        if held.is_some() {
            let [made, copied, waited, settled, grown] = super::mat::dev::resident::MOVED.each_ref().map(|c| c.swap(0, std::sync::atomic::Ordering::Relaxed));
            eprintln!("DS_PREFILL_MOVED {p0} settled {settled} us made {made} copied {copied} waited {waited} key rows grown {grown}");
        }
        let th = std::time::Instant::now();
        let logits = if want {
            let cur = collapse(&xs[nt - 1], &pre[nt - 1]);
            if nt == 1 { self.tr("hc_out", -1, &cur); }
            let nrm = norm(&cur, &self.out_norm, self.cfg.eps);
            if nt == 1 { self.tr("result_norm", -1, &nrm); }
            let mut logits = vec![0f32; self.cfg.n_vocab];
            shape(p0, self.cfg.n_layer, "hc_out", 1, cur.len());
            shape(p0, self.cfg.n_layer, "result_norm", 1, nrm.len());
            shape(p0, self.cfg.n_layer, "head", 1, logits.len());
            if self.exact.is_some() { logits = self.many(&[self.out_w], &nrm, 0)?; } else { self.out_w.matvec(&nrm, &mut logits); }
            if nt == 1 { self.tr("result_output", -1, &logits); }
            logits
        } else { vec![] };
        prof(7, th);
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            let g = |i: usize| PROF[i].swap(0, Relaxed) as f64 / 1e3;
            if let Some(d) = super::mat::dev::get() {
                d.lock().unwrap().profile_parts(if self.gkv.is_empty() { &[] } else { &self.card });
            }
            if self.exact.is_some() && nt == 1 {
                let [experts, split, cards, rows, held, staged] = super::mat::dev::exact::RAN.each_ref().map(|c| c.swap(0, Relaxed));
                eprintln!("DS_REPRODUCIBLE {p0} experts {experts} split {split} cards {cards} bytes of rows moved {rows} of matrices held {held} staged {staged}");
            }
            if self.exact.is_some() && nt > 1 {
                use super::mat::dev::exact::{chunk::CHUNKS, rows::LAUNCHED};
                let [experts, rows, waves, moved, staged, cheaper, together, down, up, gate, three, few, some, tile, more] = CHUNKS.each_ref().map(|c| c.swap(0, Relaxed));
                let [cut, pieces, short, gemvn] = LAUNCHED.each_ref().map(|c| c.swap(0, Relaxed));
                eprintln!("DS_REPRODUCIBLE {p0} chunks of {nt} experts {experts} rows {rows} waves {waves} bytes of rows moved {moved} staged {staged} matrices smaller than their rows {cheaper} together {together} down apart {down} up {up} gate {gate} on three cards {three} experts of up to 4 rows {few} 32 {some} 128 {tile} more {more} projections cut {cut} pieces {pieces} GEMMs of up to 4 rows {short} gemvn {gemvn}");
            }
            let rb = std::fs::read_to_string("/proc/self/io").ok().and_then(|t| t.lines().find_map(|l| l.strip_prefix("read_bytes: ")?.trim().parse::<u64>().ok())).unwrap_or(0);
            eprintln!("{nt} tok at {p0}: disk_read_MB {} prof ms: route {:.1} experts {:.1} shexp {:.1} attn {:.1} hc {:.1} engram {:.1} head {:.1} gpu-round-trips {} vram-expert-lookups hit {} miss {} total {:.1}",
                rb >> 20, g(0), g(1), g(4), g(2), g(5), g(6), g(7), super::mat::TRIPS.swap(0, Relaxed),
                super::mat::EX_LOOKUPS[0].swap(0, Relaxed), super::mat::EX_LOOKUPS[1].swap(0, Relaxed), t_all.elapsed().as_secs_f64() * 1e3);
        }
        Ok(logits)
    }

}

/// Each matrix of `ms` on every row of `xs`: [matrix][token][rows]. One token is one `matvec_many` (one GPU round
/// trip, the decode kernels); more go through `matvec_rows`.
fn rows(ms: &[Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    if xs.len() == 1 {
        let y = matvec_many(ms, xs[0], 0);
        let mut at = 0;
        return ms.iter().map(|m| { at += m.rows; y[at - m.rows..at].to_vec() }).collect();
    }
    ms.iter().map(|m| matvec_rows(m, xs)).collect()
}

/// A (clamped) SwiGLU FFN on each row of `x`: [token][down rows].
fn swiglu_rows(gate: &Mat, up: &Mat, down: &Mat, x: &[&[f32]], lim: f32) -> Vec<f32> {
    let (gy, uy) = (matvec_rows(gate, x), matvec_rows(up, x));
    matvec_rows(down, &activate(gy, &uy, gate.rows, lim).chunks_exact(gate.rows).collect::<Vec<_>>())
}

/// `act` on each element, a token's row of `rows` at a time over the cores. A few rows, as an expert run on its own often has,
/// are done before the other cores wake up.
fn activate(mut gate: Vec<f32>, up: &[f32], rows: usize, lim: f32) -> Vec<f32> {
    use rayon::prelude::*;
    let row = |(g, u): (&mut [f32], &[f32])| for (g, u) in g.iter_mut().zip(u) { *g = act(*g, *u, lim); };
    if gate.len() < 1 << 14 { row((&mut gate, up)); } else { gate.par_chunks_mut(rows).zip(up.par_chunks(rows)).for_each(row); }
    gate
}

/// The experts of each token of a prompt chunk, in token order: `one` on the token's `ne` logits and its bias. The tokens
/// don't depend on each other, so they run over the cores.
fn route_rows(logits: &[f32], ne: usize, biases: &[&[f32]], one: impl Fn(&[f32], &[f32]) -> Vec<(usize, f32)> + Sync) -> Vec<Vec<(usize, f32)>> {
    use rayon::prelude::*;
    logits.par_chunks_exact(ne).zip(biases).map(|(lg, bias)| one(lg, bias)).collect()
}

/// A prompt chunk's routing and a feed-forward's activation over the cores give the bits and the order of one thread: ties, large
/// and tiny logits, signed zeros and infinities included, with and without a clamp.
#[test]
fn routing_and_activation_over_the_cores_are_those_of_one_thread() {
    let mut seed = 5u32;
    let mut rnd = |scale: f32| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); ((seed >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale };
    for (n, ne) in [(1, 8), (2, 64), (511, 256), (512, 384)] {
        let mut logits: Vec<f32> = (0..n * ne).map(|_| rnd(60.0)).collect();
        for (i, v) in logits.iter_mut().enumerate() { match i % 97 { 0 => *v = 1.5, 1 => *v = -0.0, 2 => *v = 0.0, 3 => *v = 20.0, 4 => *v = -200.0, _ => () } }
        let bias: Vec<Vec<f32>> = (0..3).map(|b| (0..ne).map(|i| if i % 5 == 0 { 0.0 } else { rnd(b as f32) }).collect()).collect();
        let (of, one) = (|t: usize| &bias[t % 3][..], |lg: &[f32], b: &[f32]| route(lg, b, 6, true, 1.5));
        let bits = |v: &[Vec<(usize, f32)>]| v.iter().map(|s| s.iter().map(|&(e, w)| (e, w.to_bits())).collect()).collect::<Vec<Vec<_>>>();
        let serial: Vec<_> = logits.chunks_exact(ne).enumerate().map(|(t, lg)| one(lg, of(t))).collect();
        assert_eq!(bits(&route_rows(&logits, ne, &(0..n).map(of).collect::<Vec<_>>(), one)), bits(&serial), "{n} tokens, {ne} experts");
    }
    for (n, rows) in [(1, 7), (3, 64), (16, 1024), (511, 33), (512, 1024)] {
        let mut v = |scale| (0..n * rows).map(|i| match i % 89 { 0 => -0.0, 1 => f32::INFINITY, 2 => -90.0, 3 => 1e-30, _ => rnd(scale) }).collect::<Vec<f32>>();
        let (g, u) = (v(30.0), v(8.0));
        for lim in [0.0, 10.0] {
            let serial: Vec<u32> = g.iter().zip(&u).map(|(g, u)| act(*g, *u, lim).to_bits()).collect();
            assert_eq!(activate(g.clone(), &u, rows, lim).iter().map(|v| v.to_bits()).collect::<Vec<_>>(), serial, "{n} tokens, width {rows}, clamp {lim}");
        }
    }
}


/// `swiglu_rows` of the experts (id, matrices), each on `rows_of(id)`. With `queue` they wait for the GPUs together where a split can do that.
fn swiglu_experts<'x>(experts: &[(usize, [Mat; 3])], rows_of: &dyn Fn(usize) -> Vec<&'x [f32]>, queue: bool, lim: f32) -> Vec<(usize, Vec<f32>)> {
    if !queue || experts.len() < 2 || !super::mat::dev::get().is_some_and(|d| d.lock().unwrap().queues(&experts[0].1[0])) {
        return experts.iter().map(|(e, [g, u, d])| (*e, swiglu_rows(g, u, d, &rows_of(*e), lim))).collect();
    }
    let with_rows: Vec<_> = experts.iter().map(|(e, m)| (*m, rows_of(*e))).collect();
    experts.iter().map(|e| e.0).zip(swiglu_each(&with_rows, lim)).collect()
}

/// `swiglu_rows` of each expert on its rows, in this order and with the same values. Experts in a row that only have to be launched
/// (`dev::Dev::ready_run`) wait for the GPUs together: all gates and ups, the activation on every core, all downs.
/// The others stay between them: memory they free is back only after a wait, and the next one asks for memory.
fn swiglu_each(experts: &[([Mat; 3], Vec<&[f32]>)], lim: f32) -> Vec<Vec<f32>> {
    use rayon::prelude::*;
    let mut out = Vec::with_capacity(experts.len());
    while out.len() < experts.len() {
        let left = &experts[out.len()..];
        let n = super::mat::dev::get().map_or(0, |d| d.lock().unwrap().ready_run(left));
        if n < 2 {
            let ([g, u, d], xs) = &left[0];
            out.push(swiglu_rows(g, u, d, xs, lim));
            continue;
        }
        let run = &left[..n];
        let sets: Vec<&[&[f32]]> = run.iter().map(|e| e.1.as_slice()).collect();
        let y = matvec_rows_queued(&sets, &run.iter().enumerate().flat_map(|(i, e)| [(e.0[0], i), (e.0[1], i)]).collect::<Vec<_>>());
        // Nothing reads the gates and ups after this.
        let a: Vec<Vec<f32>> = y.into_par_iter().chunks(2).map(|y| y[0].iter().zip(&y[1]).map(|(g, u)| act(*g, *u, lim)).collect()).collect();
        let rows: Vec<Vec<&[f32]>> = a.iter().zip(run).map(|(a, e)| a.chunks_exact(e.0[0].rows).collect()).collect();
        let sets: Vec<&[&[f32]]> = rows.iter().map(|r| r.as_slice()).collect();
        out.extend(matvec_rows_queued(&sets, &run.iter().enumerate().map(|(i, e)| (e.0[2], i)).collect::<Vec<_>>()));
    }
    out
}

/// Add the microseconds since `t` to timer `i` of STRATA_DS_PROF.
fn prof(i: usize, t: std::time::Instant) { PROF[i].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed); }

/// STRATA_DS_PROF timers (us): route, experts, attention, VRAM hits x1000, shared expert, hyper-connections, Engram, head.
static PROF: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Whether a multi-token chunk's attention reuses pinned host buffers (`host_prefill`), by `STRATA_DS_PREFILL_HOST`. Unset it goes
/// with the prefill chain for chunks of up to 512 tokens (`short`): the chain takes full ones only, and a prompt's last tokens and
/// the short turns of a chat would otherwise take the slowest path. Larger chunks would pin much more memory.
fn reuse_buffers(set: Option<&str>, short: bool) -> bool { set.map_or(short, |v| v == "1") }

#[test]
fn the_chain_brings_the_reused_buffers_unless_told_otherwise() {
    for (set, short, want) in [(None, false, false), (None, true, true), (Some("0"), true, false), (Some("1"), false, true), (Some(""), true, false)] {
        assert_eq!(reuse_buffers(set, short), want, "{set:?}, short chunk with the chain {short}");
    }
}

/// Gate `STRATA_DS_PREFILL_GROUP` before checking GPU split cache eligibility.
/// Returns `(effective_group, fallback_reason)`. No reason is reported when grouping was not requested (`<= 1`)
/// or when the prompt has at most one chunk (`head_len <= chunk`).
fn prefill_group_gate(
    requested: usize,
    chunk: usize,
    head_len: usize,
    dump: bool,
    force_topk: bool,
    on_gpu: bool,
    fixed_gpu_only: bool,
) -> (usize, Option<&'static str>) {
    if requested <= 1 || head_len <= chunk { return (1, None); }
    if dump { return (1, Some("STRATA_DS_TRACE or STRATA_DS_DUMP is set")); }
    if force_topk { return (1, Some("STRATA_DS_FORCE_TOPK is set")); }
    if on_gpu && chunk <= 1 { return (1, Some("STRATA_DS_CHUNK is 1 on GPU")); }
    if on_gpu && !fixed_gpu_only { return (1, Some("the CPU share of the experts is not fixed at 0")); }
    (requested, None)
}

fn group_fallback_once(seen: &mut std::collections::HashSet<&'static str>, why: &'static str) -> bool {
    seen.insert(why)
}

fn note_group_fallback(requested: usize, why: &'static str) {
    static SEEN: std::sync::OnceLock<std::sync::Mutex<std::collections::HashSet<&'static str>>> = std::sync::OnceLock::new();
    let mut seen = SEEN.get_or_init(Default::default).lock().unwrap();
    if group_fallback_once(&mut seen, why) {
        crate::say!("note: STRATA_DS_PREFILL_GROUP={requested} fell back to 1: {why}");
    }
}

#[test]
fn prefill_group_gate_reasons_and_once_logging() {
    // Grouping unset (1) or zero: always silent, even with dump/force_topk/adaptive share.
    assert_eq!(prefill_group_gate(1, 512, 4096, true, true, true, false), (1, None));
    assert_eq!(prefill_group_gate(0, 512, 4096, true, true, true, false), (1, None));
    // Single-chunk prompts: no spurious fallback note when grouping is requested.
    assert_eq!(prefill_group_gate(8, 512, 512, false, false, true, true), (1, None));
    assert_eq!(prefill_group_gate(8, 512, 256, false, false, true, false), (1, None));
    // Multi-chunk prompts: each blocking condition yields a clear reason.
    assert_eq!(prefill_group_gate(8, 512, 4096, true, false, true, true), (1, Some("STRATA_DS_TRACE or STRATA_DS_DUMP is set")));
    assert_eq!(prefill_group_gate(8, 512, 4096, false, true, true, true), (1, Some("STRATA_DS_FORCE_TOPK is set")));
    assert_eq!(prefill_group_gate(8, 1, 4096, false, false, true, true), (1, Some("STRATA_DS_CHUNK is 1 on GPU")));
    assert_eq!(prefill_group_gate(8, 1, 4096, false, false, false, false), (8, None));
    assert_eq!(prefill_group_gate(8, 512, 4096, false, false, true, false), (1, Some("the CPU share of the experts is not fixed at 0")));
    assert_eq!(prefill_group_gate(8, 512, 4096, false, false, true, true), (8, None));
    // Once-per-reason deduplication.
    let mut seen = std::collections::HashSet::new();
    assert!(group_fallback_once(&mut seen, "the expert cache still has allocation capacity"));
    assert!(!group_fallback_once(&mut seen, "the expert cache still has allocation capacity"));
    assert!(group_fallback_once(&mut seen, "STRATA_DS_NOEVICT is set"));
    assert!(!group_fallback_once(&mut seen, "STRATA_DS_NOEVICT is set"));
    // Verify `expert_host` byte length matches mixed-shape expert stacks (gate/up vs down) even with trailing padding.
    let raw = vec![0u8; 4 * 8 * 4 + 16];
    let gate = Mat { data: &raw, ty: crate::quant::GgmlType::F32, rows: 16, cols: 2, cpu: true, gpu: None, scale: 1.0 };
    let down = Mat { data: &raw, ty: crate::quant::GgmlType::F32, rows: 8, cols: 2, cpu: true, gpu: None, scale: 1.0 };
    assert_eq!([gate.expert_host(0, 4).data.len(), down.expert_host(0, 4).data.len()], [32, 16]);
}

#[test]
fn engram_stops_at_unmapped_tokens_and_pads_short_history() {
    let en = super::EngramConfig {
        layers: vec![0], ngram: 3, heads_per_ngram: 1, head_dim: 1,
        multipliers: vec![1, 2, 4], offsets: vec![0, 16], primes: vec![13, 13],
        pad_id: 0, token_map: vec![0, 1, 2, -1],
    };
    let data: Vec<_> = (0..32).flat_map(|i| (i as f32).to_le_bytes()).collect();
    let tab = Mat { data: &data, ty: crate::quant::GgmlType::F32, rows: 32, cols: 1, cpu: true, gpu: None, scale: 1. };
    let mut out = [0.; 2];
    let tokens = [1, 2, 1, 3, 2];
    for (pos, expected) in [[1., 17.], [0., 16.], [5., 17.], [0., 16.], [2., 18.]].into_iter().enumerate() {
        DsModel::engram_rows(&en, tab, &tokens, 0, pos, &mut out);
        assert_eq!(out, expected);
    }
}
#[cfg(test)]
mod exact;
#[cfg(test)]
mod queued;

/// Full 512-row chunks a forward can keep resident: every full chunk of a text-only prompt pass that runs 512-row
/// chunks and wants no logits (a grouped prefill passes several). 0 otherwise. A short last chunk is not counted.
fn resident_group(nt: usize, chunk: usize, want: bool, text_only: bool) -> usize {
    if chunk != 512 || want || !text_only { 0 } else { nt / 512 }
}

/// `STRATA_DS_PREFILL_RESIDENT=1` without its effect: say why, each reason once per process. It can change from one prompt to
/// the next (a control vector switched on or off).
fn no_effect(why: &str) {
    static SAID: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(vec![]);
    let mut said = SAID.lock().unwrap();
    if said.iter().any(|s| s == why) { return; }
    said.push(why.to_string());
    crate::say!("note: STRATA_DS_PREFILL_RESIDENT=1 has no effect here: {why}");
}

/// How far `DsModel::resident_layer` got when a GPU step was refused: nothing of the layer had run, or everything up
/// to the FFN half, with the attention's coefficients.
enum Short { Layer, Ffn(Vec<Hc>) }

#[cfg(test)]
mod tests {
    /// Full 512-row chunks of a text-only pass: one, a group's eight, a short last chunk left out; none with other
    /// chunk sizes, logits wanted or images.
    #[test]
    fn resident_chunks_are_the_full_ones() {
        use super::resident_group as g;
        assert_eq!([g(512, 512, false, true), g(4096, 512, false, true), g(1024, 512, false, true), g(1025 - 1, 512, false, true)], [1, 8, 2, 2]);
        assert_eq!([g(4096 + 300, 512, false, true), g(511, 512, false, true), g(1, 512, false, true)], [8, 0, 0]);
        assert_eq!([g(512, 256, false, true), g(512, 512, true, true), g(512, 512, false, false)], [0, 0, 0]);
    }
}
