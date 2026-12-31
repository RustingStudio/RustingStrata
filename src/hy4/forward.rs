//! Hy4-flash forward, mirroring llama.cpp `src/models/hy-v4-flash.cpp` (trace names are its callback names, so
//! `STRATA_DS_DUMP` output lines up with `llama-eval-callback`). Decode is one token at a time; prefill runs a chunk
//! of prompt tokens layer by layer, so a routed expert is read once for all the tokens that picked it.
use super::Hy4Config;
use crate::deepseek::mat::{Mat, matvec_many, matvec_many_opt, matvec_rows, vec_f32};
use crate::deepseek::ops::{Rope, hc_collapse, rms_norm, rms_norm_w, swiglu_clamp};
use crate::gguf::Gguf;
use crate::quant::GgmlType;
use crate::weights::dot;
use anyhow::{Context, Result};
use rayon::prelude::*;

/// Epsilon of every Engram norm (FLT_EPSILON).
const ENGRAM_EPS: f32 = 1.1920929e-7;

struct Hcw<'a> {
    f: Mat<'a>,
    base: Vec<f32>,
    scale: Vec<f32>,
}

struct Engram<'a> {
    gate: Vec<f32>,
    hc_scale: Vec<f32>,
    kv: Mat<'a>,
    kv_b: Vec<f32>,
    lookup_norm: Vec<f32>,
    pre_gamma: Vec<f32>,
}

enum Ffn<'a> {
    Dense { gate: Mat<'a>, up: Mat<'a>, down: Mat<'a> },
    Moe {
        gate_inp: Mat<'a>,
        bias: Vec<f32>,
        gexps: Mat<'a>,
        uexps: Mat<'a>,
        dexps: Mat<'a>,
        routed_down: Mat<'a>,
        routed_up: Mat<'a>,
        gate_sh: Mat<'a>,
        up_sh: Mat<'a>,
        down_sh: Mat<'a>,
    },
}

/// kpool indexer of a sparse layer: picks the groups of earlier positions the layer attends.
struct Indexer<'a> {
    k: Mat<'a>,
    k_norm: Vec<f32>,
    value: Mat<'a>,
    gate: Mat<'a>,
    /// [kpool][key width]
    ape: Vec<f32>,
    comp_norm: Vec<f32>,
    q_b: Mat<'a>,
    proj: Mat<'a>,
}

struct Layer<'a> {
    idx: Option<Indexer<'a>>,
    hc_attn: Hcw<'a>,
    hc_ffn: Hcw<'a>,
    attn_norm: Vec<f32>,
    q_a: Mat<'a>,
    q_a_norm: Vec<f32>,
    q_b: Mat<'a>,
    kv_a: Mat<'a>,
    kv_a_norm: Vec<f32>,
    /// Per-head [kv_rank x nope] and [val_len x kv_rank] (row groups, see `Mat::load_groups`).
    k_b: Mat<'a>,
    v_b: Mat<'a>,
    sinks: Vec<f32>,
    gate: Mat<'a>,
    out: Mat<'a>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    post_ffw_norm: Vec<f32>,
    ffn: Ffn<'a>,
    engram: Option<Engram<'a>>,
    rope: Rope,
    nh: usize,
    swa: bool,
}

pub struct Hy4Model<'a> {
    pub cfg: Hy4Config,
    tok_embd: Mat<'a>,
    out_hc: Hcw<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    engram_tab: Option<Mat<'a>>,
    layers: Vec<Layer<'a>>,
    placement: super::placement::Placement,
    warmup: Option<super::warmup::Warmup>,
    /// Per layer: one row of kv_rank + n_rot floats per position (normed compressed KV, then the rotated key part).
    keys: Vec<Vec<f32>>,
    device_keys: Vec<DeviceKeys>,
    /// Per indexer layer: value|gate rows of the open group, and the pooled keys of the complete groups.
    idx_open: Vec<Vec<f32>>,
    idx_pools: Vec<Vec<f32>>,
    /// Share of a layer's VRAM-cache misses that the CPU computes while the GPU runs the rest (see `ffn`).
    cpu_share: std::cell::Cell<f32>,
    pub toks: Vec<u32>,
    pub trace: bool,
    #[cfg(feature = "cvec")]
    cvec: Option<crate::cvec::CvecHost>,
    #[cfg(feature = "cvec")]
    cvec_on: bool,
    #[cfg(feature = "cvec")]
    cvec_kv_on: bool,
}

/// A table that is only read row by row: never uploaded (the Engram table is 36 GB).
pub(crate) fn host_mat<'a>(g: &'a Gguf, name: &str) -> Result<Mat<'a>> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    Ok(Mat { data: g.bytes(t), ty: GgmlType::from_u32(t.ty)?, rows: t.dims[1] as usize, cols: t.dims[0] as usize, cpu: false, gpu: None, scale: 1.0 })
}

pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

fn act(gate: f32, up: f32, limit: f32) -> f32 {
    if limit > 1e-6 { swiglu_clamp(gate, up, limit) } else { silu(gate) * up }
}

/// Weighted sum of the listed experts' outputs, `(gate, up, down, weight)` each, for the latent input `x`. Experts
/// that share a GPU run as two batched round trips; otherwise each matvec runs where its matrix lives.
pub(crate) fn run_experts(list: &[(Mat, Mat, Mat, f32)], x: &[f32], clamp: f32, nl: usize) -> Vec<f32> {
    let mut mix = vec![0f32; nl];
    let Some(first) = list.first() else { return mix };
    let (k, nf) = (list.len(), first.0.rows);
    let batched = list.iter().all(|e| e.0.gpu.is_some()).then(|| {
        let gu: Vec<Mat> = list.iter().map(|e| e.0).chain(list.iter().map(|e| e.1)).collect();
        let y = matvec_many_opt(&gu, x, 0)?;
        let a: Vec<f32> = (0..k * nf).map(|i| act(y[i], y[k * nf + i], clamp)).collect();
        matvec_many_opt(&list.iter().map(|e| e.2).collect::<Vec<_>>(), &a, nf)
    }).flatten();
    match batched {
        Some(dy) => {
            for (i, e) in list.iter().enumerate() {
                for j in 0..nl { mix[j] += e.3 * dy[i * nl + j]; }
            }
        }
        None => {
            // Host experts: every gate and up row in one parallel pass, then every down row in another (the dots of
            // `Mat::matvec`, so the same bits): two pool wake-ups a layer instead of three an expert.
            let gu: Vec<Mat> = list.iter().flat_map(|e| [e.0, e.1]).collect();
            if let Some(y) = crate::deepseek::mat::matvec_many_cpu_shared(&gu, x) {
                let a: Vec<Vec<f32>> = y.chunks_exact(2 * nf).map(|c| c[..nf].iter().zip(&c[nf..]).map(|(g, u)| act(*g, *u, clamp)).collect()).collect();
                let downs: Vec<Mat> = list.iter().map(|e| e.2).collect();
                if let Some(dy) = crate::deepseek::mat::matvec_many_cpu(&downs, &a.iter().map(|a| a.as_slice()).collect::<Vec<_>>()) {
                    for (e, d) in list.iter().zip(dy.chunks_exact(nl)) {
                        for j in 0..nl { mix[j] += e.3 * d[j]; }
                    }
                    return mix;
                }
            }
            let (mut gy, mut uy, mut dy) = (vec![0f32; nf], vec![0f32; nf], vec![0f32; nl]);
            for (g, u, d, w) in list {
                g.matvec(x, &mut gy);
                u.matvec(x, &mut uy);
                for (g, u) in gy.iter_mut().zip(&uy) { *g = act(*g, *u, clamp); }
                d.matvec(&gy, &mut dy);
                for j in 0..nl { mix[j] += w * dy[j]; }
            }
        }
    }
    mix
}

/// The routed experts of one token and their weights, best first.
fn route(logits: &[f32], bias: &[f32], cfg: &Hy4Config) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
    let mut sel: Vec<usize> = (0..probs.len()).collect();
    let cmp = |&a: &usize, &b: &usize| (probs[b] + bias[b]).partial_cmp(&(probs[a] + bias[a])).unwrap().then(a.cmp(&b));
    if cfg.n_used < sel.len() {
        sel.select_nth_unstable_by(cfg.n_used, cmp);
        sel.truncate(cfg.n_used);
    }
    sel.sort_unstable_by(cmp);
    // llama.cpp clamps the sum to the smallest F16 before dividing.
    let sum = if cfg.exp_norm { sel.iter().map(|&e| probs[e]).sum::<f32>().max(6.103515625e-5) } else { 1.0 };
    sel.into_iter().map(|e| (e, probs[e] / sum * cfg.exp_scale)).collect()
}

/// One head's softmax mix of the compressed value rows of `keys`, for the query parts `qa` (against the compressed row)
/// and `qp` (rotary). The sink only takes probability mass: it is in the denominator and has no value.
fn head_mix(keys: &[&[f32]], qa: &[f32], qp: &[f32], sink: f32, scale: f32, o: &mut [f32]) {
    let kr = qa.len();
    let mut sc: Vec<f32> = keys.iter().map(|k| (dot(&k[..kr], qa) + dot(&k[kr..], qp)) * scale).collect();
    let mx = sc.iter().cloned().fold(sink, f32::max);
    let mut z = (sink - mx).exp();
    for s in sc.iter_mut() {
        *s = (*s - mx).exp();
        z += *s;
    }
    for (s, k) in sc.iter().zip(keys) {
        let p = s / z;
        for (o, k) in o.iter_mut().zip(&k[..kr]) { *o += p * k; }
    }
}

// Keep at least the previous window for the first query of a chunk. Amortize
// compaction over a window of decode steps. RoPE still uses absolute positions.
fn window_base(keys: &mut Vec<f32>, pos: usize, window: usize, width: usize) -> usize {
    if keys.len() / width >= 2 * window {
        keys.drain(..keys.len() - window * width);
    }
    pos - keys.len() / width
}

fn grouped_experts() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("STRATA_HY4_GROUPED").as_deref() != Ok("0")
        && std::env::var_os("STRATA_LLAMA_NUMERICS").is_none())
}

/// The key rows position `pos` attends: the indexer's groups plus its own open group, or every row from `w0`.
fn key_rows<'k>(all: &'k [f32], sel: Option<&[usize]>, pos: usize, w0: usize, kp: usize, kw: usize) -> Vec<&'k [f32]> {
    match sel {
        Some(groups) => groups.iter().flat_map(|&g| g * kp..(g + 1) * kp).chain(pos / kp * kp..=pos).map(|t| &all[t * kw..(t + 1) * kw]).collect(),
        None => all.chunks_exact(kw).take(pos + 1).skip(w0).collect(),
    }
}

/// Per-model cache. A window compaction changes the row numbering and
/// invalidates the device copy. Sparse layers only append new rows.
#[derive(Clone, Default)]
struct DeviceKeys {
    buf: Option<crate::backend::Buf>,
    uploaded: usize,
    base: usize,
}

impl DeviceKeys {
    // When qn is absent, keep both per-head projections and the attention
    // output on this card. Only the rotated Q and projected V cross the bus.
    fn attention(&mut self, l: &Layer, base: usize, all: &[f32], qn: Option<&[f32]>, q: &[f32], idx: &[u32], nt: usize) -> Option<Vec<f32>> {
        use crate::deepseek::mat::dev;
        let dev = dev::get()?.lock().unwrap();
        let card = dev.part_of(&l.q_b).unwrap_or(0);
        let p = dev.parts.get(card)?;
        let be = &p.be;
        if !matches!(be.name(), "cuda" | "vulkan") { return None; }
        let (nh, sinks) = (l.nh, &l.sinks);
        let size = nt * nh * 512;
        let weights = |m: &Mat| {
            let id = m.gpu?;
            if id == dev::STAGED || dev.part_of(m)? != card { return None; }
            Some((0..nh).map(|i| dev.tensor(id + i as u32)).collect::<Vec<_>>())
        };
        let heads = if qn.is_none() {
            if l.k_b.cols != 192 || l.k_b.rows != nh * 512 || l.v_b.cols != 512 || l.v_b.rows != nh * 256 { return None; }
            Some((weights(&l.k_b)?, weights(&l.v_b)?))
        } else { None };
        let (b, off) = dev::sections(p, &[4 * size, 4 * q.len(), 4 * sinks.len(), 4 * idx.len(), 4 * size])?;
        if self.buf.as_ref().is_none_or(|b| b.len() < 4 * all.len()) {
            self.buf = None;
            self.uploaded = 0;
            self.buf = Some(be.alloc(4 * (all.len() + (all.len() / 4).max(512 * 576))).ok()?);
        }
        let kv = self.buf.as_ref()?;
        if base != self.base { self.uploaded = 0; self.base = base; }
        be.put(&all[self.uploaded..], kv, self.uploaded).ok()?;
        self.uploaded = all.len();
        be.put(q, &b, off[1] / 4).ok()?;
        be.put(sinks, &b, off[2] / 4).ok()?;
        be.put(idx, &b, off[3] / 4).ok()?;
        let at = |i: usize| b.addr() + off[i] as u64;
        let project = |ws: &[&crate::backend::GpuTensor], x: u64, stride: usize, y: u64| -> Option<()> {
            // CUDA's expert GEMV already supports one independent input
            // per head. The K input skips the trailing 64 rotary channels.
            if nt == 1 && dev::Dev::gemv_many_on(p, ws, x, stride, 1, y).is_some() { return Some(()); }
            for (h, w) in ws.iter().enumerate() {
                let src = x + (4 * h * stride) as u64;
                let dst = y + (4 * h * w.rows) as u64;
                if nt == 1 { be.gemv(w, src, dst).ok()?; }
                else { be.gemm_dense(w, nt, src, nh * stride, dst, nh * w.rows, 0).ok()?; }
            }
            Some(())
        };
        if let Some(qn) = qn { be.put(qn, &b, 0).ok()?; }
        else { project(&heads.as_ref()?.0, at(1), 256, at(0))?; }
        be.hy4_attn(at(0), at(1), kv.addr(), at(2), at(3), at(4), nh, nt).ok()?;
        if let Some((_, v)) = heads {
            // Q is dead after attention and has exactly the projected V shape.
            project(&v, at(4), 512, at(1))?;
            be.get(&b, off[1] / 4, q.len()).ok()
        } else {
            be.get(&b, off[4] / 4, size).ok()
        }
    }
}

fn mix_attention<'a>(cache: &mut DeviceKeys, cfg: &Hy4Config, l: &Layer<'a>, all: &[f32], base: usize,
                 sels: &[Option<Vec<usize>>], q: &[f32], grouped: impl Fn(&Mat<'a>, &[f32], usize) -> Vec<f32>) -> Vec<f32> {
    let (nt, nh, kr, kl, kw) = (sels.len(), l.nh, cfg.kv_rank, cfg.key_len, cfg.kv_rank + cfg.n_rot);
    let p0 = all.len() / kw - nt;
    let start = |pos: usize| if l.swa { (pos + 1).saturating_sub(cfg.n_swa) } else { 0 };
    let qn = std::cell::LazyCell::new(|| grouped(&l.k_b, q, kl));
    if (kr, kl, kw) == (512, 256, 576) && (1..=65535).contains(&nt) && (1..=65535).contains(&nh)
        && l.k_b.rows == nh * kr && q.len() == nt * nh * kl && nt * nh * kr <= i32::MAX as usize
        && l.sinks.len() == nh && all.len() <= u32::MAX as usize
        && (nt > 1 || p0 >= 256) && std::env::var_os("STRATA_LLAMA_NUMERICS").is_none()
        && std::env::var("STRATA_HY4_ATTN").as_deref() != Ok("0") && crate::deepseek::mat::dev::get().is_some() {
        let mut idx = vec![0u32; nt + 1];
        for (t, sel) in sels.iter().enumerate() {
            let pos = p0 + t;
            idx[t] = idx.len() as u32;
            if let Some(groups) = sel {
                let kp = cfg.kpool;
                for &g in groups { idx.extend((g * kp) as u32..((g + 1) * kp) as u32); }
                idx.extend((pos / kp * kp) as u32..=pos as u32);
            } else {
                idx.extend(start(pos) as u32..=pos as u32);
            }
            if !(1..=2048).contains(&(idx.len() - idx[t] as usize)) { break; }
            idx[t + 1] = idx.len() as u32;
        }
        if idx[nt] != 0 {
            // Match the reference choice of GEMV vs GEMM for short batches.
            if (nt == 1 || (nt >= nh && nt > 4)) && std::env::var("STRATA_HY4_CHAIN").as_deref() != Ok("0")
                && let Some(y) = cache.attention(l, base, all, None, q, &idx, nt) { return y; }
            if let Some(y) = cache.attention(l, base, all, Some(&qn), q, &idx, nt) {
                return grouped(&l.v_b, &y, kr);
            }
        }
    }
    let keys: Vec<_> = sels.iter().enumerate().map(|(t, s)| {
        key_rows(all, s.as_deref(), p0 + t, start(p0 + t), cfg.kpool, kw)
    }).collect();
    let qn = &*qn;
    let mut att = vec![0f32; nt * nh * kr];
    let scale = 1.0 / (kl as f32).sqrt();
    att.par_chunks_mut(kr).enumerate().for_each(|(i, o)| {
        head_mix(&keys[i / nh], &qn[i * kr..(i + 1) * kr], &q[(i + 1) * kl - cfg.n_rot..(i + 1) * kl], l.sinks[i % nh], scale, o);
    });
    grouped(&l.v_b, &att, kr)
}

/// The shared key/value row of a position from its `kv_a` projection: normed compressed KV, then the rotated key part.
fn key_row(l: &Layer, kv: &[f32], pos: usize, kr: usize, eps: f32) -> Vec<f32> {
    let mut krow = vec![0f32; kv.len()];
    rms_norm_w(&kv[..kr], &l.kv_a_norm, eps, &mut krow[..kr]);
    krow[kr..].copy_from_slice(&kv[kr..]);
    l.rope.apply(&mut krow, pos, false);
    krow
}

/// llama.cpp `build_kpool_select` for one position: caches the position's indexer value and gate (`vg`), and returns
/// the complete groups of `kpool` earlier positions the layer keeps (None: all of them fit). The group of `pos` itself
/// is always attended. A group's pooled key is the gate-softmax mix of its members' values, rotated to its first
/// position. `qw` gives the position's unrotated indexer query and head weights; it is asked only for a selection.
#[allow(clippy::too_many_arguments)]
fn kpool_select(ix: &Indexer, rope: &Rope, cfg: &Hy4Config, open: &mut Vec<f32>, pools: &mut Vec<f32>, vg: &[f32], pos: usize, qw: impl FnOnce() -> (Vec<f32>, Vec<f32>)) -> Option<Vec<usize>> {
    let (n, kp) = (ix.k_norm.len(), cfg.kpool);
    open.extend_from_slice(vg);
    let sel = (pools.len() / n > cfg.idx_top).then(|| {
        let (mut q, w) = qw();
        for qh in q.chunks_exact_mut(n) { rope.apply(qh, pos, false); }
        // The reference scales the score by 1/sqrt(n * nh), which does not change the order.
        let mut score: Vec<(f32, usize)> = pools.par_chunks(n).enumerate()
            .map(|(p, pk)| (q.chunks_exact(n).zip(&w).map(|(qh, w)| w * dot(qh, pk).max(0.0)).sum(), p)).collect();
        score.select_nth_unstable_by(cfg.idx_top - 1, |a, b| b.0.total_cmp(&a.0));
        score[..cfg.idx_top].iter().map(|s| s.1).collect()
    });
    if open.len() == kp * 2 * n {
        let mut pk = vec![0f32; n];
        for (d, o) in pk.iter_mut().enumerate() {
            let lg: Vec<f32> = (0..kp).map(|m| open[m * 2 * n + n + d] + ix.ape[m * n + d]).collect();
            let mx = lg.iter().cloned().fold(f32::MIN, f32::max);
            let z: f32 = lg.iter().map(|l| (l - mx).exp()).sum();
            *o = (0..kp).map(|m| (lg[m] - mx).exp() / z * open[m * 2 * n + d]).sum();
        }
        let mut out = vec![0f32; n];
        rms_norm_w(&pk, &ix.comp_norm, cfg.eps, &mut out);
        rope.apply(&mut out, pos + 1 - kp, false);
        pools.extend(out);
        open.clear();
    }
    sel
}

impl<'a> Hy4Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = Hy4Config::from_gguf(g)?;
        let hcw = |p: &str| -> Result<Hcw<'a>> {
            Ok(Hcw { f: Mat::load(g, &format!("{p}_fn.weight"))?, base: vec_f32(g, &format!("{p}_base.weight"))?, scale: vec_f32(g, &format!("{p}_scale.weight"))? })
        };
        // Include grouped K/V projections, exclude routed stacks and host-only vectors.
        let mut sizes = vec![0; cfg.n_layer];
        if let Some(device) = crate::deepseek::mat::dev::get() {
            let mut d = device.lock().unwrap();
            if d.parts.len() > 1 {
                for (name, tensor) in &g.tensors {
                    if tensor.dims.len() < 2 || name.contains("_exps") { continue; }
                    if let Some(il) = name.strip_prefix("blk.").and_then(|n| n.split('.').next()?.parse::<usize>().ok())
                        && let Some(size) = sizes.get_mut(il) {
                        let ty = GgmlType::from_u32(tensor.ty)?;
                        *size += ty.row_bytes(tensor.dims[0]) * tensor.dims[1..].iter().product::<u64>() as usize;
                    }
                }
                d.split_layers(&sizes);
            }
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (il, size) in sizes.into_iter().enumerate() {
            if size > 0 { crate::deepseek::mat::dev_pick(size); }
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}.weight"));
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}.weight"));
            let nh = cfg.n_head[il];
            let ffn = if il < cfg.n_dense {
                Ffn::Dense { gate: m("ffn_gate")?, up: m("ffn_up")?, down: m("ffn_down")? }
            } else {
                Ffn::Moe {
                    gate_inp: m("ffn_gate_inp")?,
                    bias: vec_f32(g, &format!("blk.{il}.exp_probs_b.bias"))?,
                    gexps: m("ffn_gate_exps")?,
                    uexps: m("ffn_up_exps")?,
                    dexps: m("ffn_down_exps")?,
                    routed_down: m("ffn_routed_down")?,
                    routed_up: m("ffn_routed_up")?,
                    gate_sh: m("ffn_gate_shexp")?,
                    up_sh: m("ffn_up_shexp")?,
                    down_sh: m("ffn_down_shexp")?,
                }
            };
            let engram = if cfg.engram_index(il).is_some() {
                Some(Engram { gate: v("engram_gate")?, hc_scale: v("engram_hc_scale")?, kv: m("engram_kv")?, kv_b: v("engram_kv_b")?, lookup_norm: v("engram_lookup_norm")?, pre_gamma: v("engram_pre_gamma")? })
            } else {
                None
            };
            let base = if cfg.swa[il] { cfg.rope_base_swa } else { cfg.rope_base };
            let idx = if cfg.kpool > 0 && g.tensors.contains_key(&format!("blk.{il}.indexer.attn_k.weight")) {
                anyhow::ensure!(!cfg.swa[il], "layer {il}: a sliding-window layer cannot own an indexer");
                Some(Indexer { k: m("indexer.attn_k")?, k_norm: v("indexer.k_norm")?, value: m("indexer_compressor_value")?, gate: m("indexer_compressor_gate")?,
                    ape: v("indexer_compressor_ape")?, comp_norm: v("indexer_compressor_norm")?, q_b: m("indexer.attn_q_b")?, proj: m("indexer.proj")? })
            } else {
                None
            };
            layers.push(Layer {
                idx,
                hc_attn: hcw(&format!("blk.{il}.hc_attn"))?,
                hc_ffn: hcw(&format!("blk.{il}.hc_ffn"))?,
                attn_norm: v("attn_norm")?,
                q_a: m("attn_q_a")?,
                q_a_norm: v("attn_q_a_norm")?,
                q_b: m("attn_q_b")?,
                kv_a: m("attn_kv_a_mqa")?,
                kv_a_norm: v("attn_kv_a_norm")?,
                k_b: Mat::load_groups(g, &format!("blk.{il}.attn_k_b.weight"), nh)?,
                v_b: Mat::load_groups(g, &format!("blk.{il}.attn_v_b.weight"), nh)?,
                sinks: v("attn_sinks")?,
                gate: m("attn_gate")?,
                out: m("attn_output")?,
                post_attn_norm: v("post_attention_norm")?,
                ffn_norm: v("ffn_norm")?,
                post_ffw_norm: v("post_ffw_norm")?,
                ffn,
                engram,
                rope: Rope::new(base, 1.0, 0.0, cfg.n_rot, 0, 0.0, 0.0),
                nh,
                swa: cfg.swa[il],
            });
        }
        let engram_tab = if cfg.engram.is_some() { Some(host_mat(g, "per_layer_token_embd.weight")?) } else { None };
        // Engram reads scattered 96-byte rows. Avoid fetching an entire readahead
        // window for each, even when the main shard alone fits in RAM.
        if let Some(t) = &engram_tab { crate::weights::random_access_always(t.data); }
        Ok(Hy4Model {
            tok_embd: host_mat(g, "token_embd.weight")?,
            out_hc: hcw("output_hc")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w: Mat::load(g, "output.weight")?,
            engram_tab,
            placement: super::placement::Placement::new(cfg.n_expert),
            warmup: super::warmup::Warmup::plan(g, cfg.n_layer),
            keys: vec![vec![]; cfg.n_layer],
            device_keys: vec![DeviceKeys::default(); cfg.n_layer],
            idx_open: vec![vec![]; cfg.n_layer],
            idx_pools: vec![vec![]; cfg.n_layer],
            cpu_share: std::cell::Cell::new(0.5),
            layers,
            toks: vec![],
            trace: std::env::var("STRATA_DS_TRACE").is_ok(),
            #[cfg(feature = "cvec")]
            cvec: crate::cvec::load_for_own(cfg.n_layer, cfg.n_embd, super::ARCH)?,
            #[cfg(feature = "cvec")]
            cvec_on: crate::cvec::active_enabled(),
            #[cfg(feature = "cvec")]
            cvec_kv_on: crate::cvec::active_enabled(),
            cfg,
        })
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec(&mut self, host: crate::cvec::CvecHost) {
        self.cvec_on = host.default_on;
        self.cvec_kv_on = host.default_on;
        self.cvec = Some(host);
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
        for v in self.keys.iter_mut().chain(&mut self.idx_open).chain(&mut self.idx_pools) { v.clear(); }
        for k in &mut self.device_keys { k.uploaded = 0; }
        self.toks.clear();
    }

    fn tr(&self, name: &str, il: i32, v: &[f32]) {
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

    /// Hyper-connection mixes of the 4 streams: `w.f` on the RMS-normed flat state.
    fn hc_mixes(&self, x: &[f32], w: &Hcw) -> Vec<f32> {
        let mut flat = vec![0f32; x.len()];
        rms_norm(x, self.cfg.eps, &mut flat);
        let mut mixes = vec![0f32; w.f.rows];
        w.f.matvec(&flat, &mut mixes);
        mixes
    }

    /// Reduce weights of a sublayer or of the output head (`pre`).
    fn hc_pre(&self, mixes: &[f32], w: &Hcw) -> [f32; 4] {
        std::array::from_fn(|i| sigmoid(mixes[i] * w.scale[0] + w.base[i]) + self.cfg.hc_eps)
    }

    /// Reduced input of a sublayer and the per-stream gates its output is written back with.
    fn hc_in(&self, il: usize, x: &[f32], w: &Hcw, cur: &mut [f32]) -> [f32; 4] {
        self.hc_in_m(il, x, w, &self.hc_mixes(x, w), cur)
    }

    /// `hc_in` for every token of a prefill chunk, with the sublayer's input norm applied: (inputs, gates).
    fn hc_in_rows(&self, il: usize, xs: &[Vec<f32>], w: &Hcw, norm: &[f32]) -> (Vec<Vec<f32>>, Vec<[f32; 4]>) {
        let flats: Vec<Vec<f32>> = xs.iter().map(|x| {
            let mut f = vec![0f32; x.len()];
            rms_norm(x, self.cfg.eps, &mut f);
            f
        }).collect();
        let mixes = matvec_rows(&w.f, &flats.iter().map(|f| f.as_slice()).collect::<Vec<_>>());
        let mut cur = vec![0f32; norm.len()];
        xs.iter().zip(mixes.chunks_exact(w.f.rows)).map(|(x, m)| {
            let post = self.hc_in_m(il, x, w, m, &mut cur);
            let mut h = vec![0f32; norm.len()];
            rms_norm_w(&cur, norm, self.cfg.eps, &mut h);
            (h, post)
        }).unzip()
    }

    fn hc_in_m(&self, il: usize, x: &[f32], w: &Hcw, mixes: &[f32], cur: &mut [f32]) -> [f32; 4] {
        self.tr("hc_mixes", il as i32, mixes);
        let pre = self.hc_pre(mixes, w);
        self.tr("hc_pre", il as i32, &pre);
        let post: [f32; 4] = std::array::from_fn(|i| sigmoid(mixes[4 + i] * w.scale[1] + w.base[4 + i]) * self.cfg.hc_mag + self.cfg.hc_eps);
        self.tr("hc_post_gate", il as i32, &post);
        hc_collapse(x, &pre, cur);
        post
    }

    /// `attention` for the consecutive positions from `p0` of a prefill chunk: each projection is one GPU call for the
    /// whole chunk instead of one per position.
    fn attention_batch(&mut self, il: usize, curs: &[Vec<f32>], p0: usize) -> Vec<Vec<f32>> {
        let (cfg, l) = (&self.cfg, &self.layers[il]);
        let (nh, kl, kr, nr, eps, nt) = (l.nh, cfg.key_len, cfg.kv_rank, cfg.n_rot, cfg.eps, curs.len());
        let (kw, nq) = (kr + nr, l.q_a.rows);
        let xs: Vec<&[f32]> = curs.iter().map(|c| c.as_slice()).collect();
        let rows = |m: &Mat, x: &[f32], w: usize| matvec_rows(m, &x.chunks_exact(w).collect::<Vec<_>>());
        let normed = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let mut y = vec![0f32; x.len()];
            for (a, b) in x.chunks_exact(w.len()).zip(y.chunks_exact_mut(w.len())) { rms_norm_w(a, w, eps, b); }
            y
        };
        // A matrix of `nh` row groups applied to every token's [nh][w] input (a group reads the first `cols` of its
        // `w`), token-major: one call per head for a long chunk, one per token for a short one.
        let grouped = |m: &Mat<'a>, x: &[f32], w: usize| -> Vec<f32> {
            let gs: Vec<Mat> = (0..nh).map(|h| m.group(h, nh)).collect();
            if nt < nh { return x.chunks_exact(nh * w).flat_map(|xt| matvec_many(&gs, xt, w)).collect(); }
            let r = gs[0].rows;
            let mut y = vec![0f32; nt * nh * r];
            for (h, g) in gs.iter().enumerate() {
                let yh = matvec_rows(g, &x.chunks_exact(nh * w).map(|xt| &xt[h * w..][..g.cols]).collect::<Vec<_>>());
                for (t, yt) in yh.chunks_exact(r).enumerate() { y[(t * nh + h) * r..][..r].copy_from_slice(yt); }
            }
            y
        };
        let qr = normed(&matvec_rows(&l.q_a, &xs), &l.q_a_norm);
        let mut q = rows(&l.q_b, &qr, nq);
        for (t, qt) in q.chunks_exact_mut(nh * kl).enumerate() {
            for qh in qt.chunks_exact_mut(kl) { l.rope.apply(qh, p0 + t, false); }
        }
        let base = if l.swa { window_base(&mut self.keys[il], p0, cfg.n_swa, kw) } else { 0 };
        for (t, kv) in matvec_rows(&l.kv_a, &xs).chunks_exact(kw).enumerate() {
            self.keys[il].extend(key_row(l, kv, p0 + t, kr, eps));
        }
        let sels: Vec<Option<Vec<usize>>> = match &l.idx {
            Some(ix) => {
                let (n, nw) = (ix.k_norm.len(), ix.proj.rows);
                let ik = normed(&matvec_rows(&ix.k, &xs), &ix.k_norm);
                let (v, g) = (rows(&ix.value, &ik, n), rows(&ix.gate, &ik, n));
                // The query side is needed only once more than `idx_top` groups are complete.
                let ask = self.idx_pools[il].len() / n + nt / cfg.kpool + 1 > cfg.idx_top;
                let (iq, iw) = if ask { (rows(&ix.q_b, &qr, nq), matvec_rows(&ix.proj, &xs)) } else { (vec![], vec![]) };
                (0..nt).map(|t| {
                    let vg = [&v[t * n..(t + 1) * n], &g[t * n..(t + 1) * n]].concat();
                    kpool_select(ix, &l.rope, cfg, &mut self.idx_open[il], &mut self.idx_pools[il], &vg, p0 + t,
                        || (iq[t * nw * n..(t + 1) * nw * n].to_vec(), iw[t * nw..(t + 1) * nw].to_vec()))
                }).collect()
            }
            None => vec![None; nt],
        };
        let mut a = mix_attention(&mut self.device_keys[il], cfg, l, &self.keys[il], base, &sels, &q, grouped);
        for (a, g) in a.iter_mut().zip(&matvec_rows(&l.gate, &xs)) { *a *= sigmoid(*g); }
        let o = rows(&l.out, &a, a.len() / nt);
        normed(&o, &l.post_attn_norm).chunks_exact(l.out.rows).map(|r| r.to_vec()).collect()
    }

    fn engram(&self, il: usize, e: usize, p0: usize, xs: &mut [Vec<f32>]) {
        let (en, l, tab) = (self.cfg.engram.as_ref().unwrap(), self.layers[il].engram.as_ref().unwrap(), self.engram_tab.as_ref().unwrap());
        let n = self.cfg.n_embd;
        let cid = |t: u32| -> i64 { en.token_map.get(t as usize).map_or(-1, |&c| c as i64) };
        // Only project mapped tokens. Unmapped tokens still occupy a position
        // in the n-gram history, but receive no signal.
        let mut inputs = vec![];
        let mut active = Vec::with_capacity(xs.len());
        for pos in p0..p0 + xs.len() {
            let c0 = cid(self.toks[pos]);
            active.push(c0 >= 0);
            if c0 < 0 { continue; }
            let (ng, nh, hd) = (en.ngram, en.heads_per_ngram, en.head_dim);
            let ncol = (ng - 1) * nh;
            // Context tokens before the sequence start or without a compressed id read as the pad id.
            let mut toks = vec![en.token_map[en.pad_id] as u64; ng];
            toks[0] = c0 as u64;
            for s in 1..ng.min(pos + 1) {
                let c = cid(self.toks[pos - s]);
                if c >= 0 { toks[s] = c as u64; }
            }
            let mult = &en.multipliers[e * ng..];
            let mut rolling = toks[0].wrapping_mul(mult[0]);
            let mut rows = vec![0f32; ncol * hd];
            for o in 1..ng {
                rolling ^= toks[o].wrapping_mul(mult[o]);
                for h in 0..nh {
                    let col = (o - 1) * nh + h;
                    let id = rolling % en.primes[e * ncol + col] + en.offsets[e * ncol + col];
                    tab.row_into(id as usize, &mut rows[col * hd..(col + 1) * hd]);
                }
            }
            self.tr("engram_rows", il as i32, &rows);
            let mut r = vec![0f32; ncol * hd];
            for c in 0..ncol {
                let s = c * hd..(c + 1) * hd;
                rms_norm_w(&rows[s.clone()], &l.lookup_norm[s.clone()], ENGRAM_EPS, &mut r[s]);
            }
            self.tr("engram_rows_normed", il as i32, &r);
            inputs.push(r);
        }
        let mut projected = match inputs.as_slice() {
            [] => vec![],
            [r] => {
                let mut y = vec![0.0; l.kv.rows];
                l.kv.matvec(r, &mut y);
                y
            }
            _ => matvec_rows(&l.kv, &inputs.iter().map(Vec::as_slice).collect::<Vec<_>>()),
        };
        let mut rows = projected.chunks_exact_mut(l.kv.rows);
        for (x, mapped) in xs.iter_mut().zip(active) {
            if !mapped { self.tr("engram_out", il as i32, x); continue; }
            // Four keys (one per stream) then the value.
            let kv = rows.next().unwrap();
            for (a, b) in kv.iter_mut().zip(&l.kv_b) { *a += b; }
            self.tr("engram_kv", il as i32, kv);
            let mut signal = vec![0f32; n];
            rms_norm_w(&kv[4 * n..], &l.pre_gamma, ENGRAM_EPS, &mut signal);
            let (mut xn, mut kn) = (vec![0f32; n], vec![0f32; n]);
            for s in 0..4 {
                rms_norm(&x[s * n..(s + 1) * n], ENGRAM_EPS, &mut xn);
                rms_norm(&kv[s * n..(s + 1) * n], ENGRAM_EPS, &mut kn);
                let d = (0..n).map(|j| xn[j] * kn[j] * l.gate[s * n + j]).sum::<f32>() / (n as f32).sqrt();
                let gate = sigmoid(d.signum() * d.abs().max(1e-6).sqrt());
                for j in 0..n { x[s * n + j] += signal[j] * (gate + l.hc_scale[s * n + j]); }
            }
            self.tr("engram_out", il as i32, x);
        }
    }

    fn attention(&mut self, il: usize, cur: &[f32], pos: usize) -> Vec<f32> {
        let (cfg, l) = (&self.cfg, &self.layers[il]);
        let (nh, kl, kr, nr, eps) = (l.nh, cfg.key_len, cfg.kv_rank, cfg.n_rot, cfg.eps);
        let kw = kr + nr;
        // The sparse indexer uses the same inputs as Q and KV. Include its
        // readouts in those two batches, skipping the query until needed.
        let ix = l.idx.as_ref();
        let ask = ix.filter(|i| self.idx_pools[il].len() / i.k_norm.len() > cfg.idx_top);
        let mut inputs = vec![l.q_a, l.kv_a, l.gate];
        if let Some(i) = ix { inputs.push(i.k); }
        if let Some(i) = ask { inputs.push(i.proj); }
        let y = matvec_many(&inputs, cur, 0);
        let (qa, rest) = y.split_at(l.q_a.rows);
        let (kv, rest) = rest.split_at(kw);
        let (gate, index) = rest.split_at(l.gate.rows);
        let mut qr = vec![0f32; qa.len()];
        rms_norm_w(qa, &l.q_a_norm, eps, &mut qr);
        self.tr("q_resid", il as i32, &qr);
        // Per head: `nope` no-position dims, then `nr` rotary dims.
        let mut q = if let Some(i) = ask {
            matvec_many(&[l.q_b, i.q_b], &qr, 0)
        } else {
            let mut out = vec![0f32; nh * kl];
            l.q_b.matvec(&qr, &mut out);
            out
        };
        let iq = q.split_off(nh * kl);
        for qh in q.chunks_exact_mut(kl) { l.rope.apply(qh, pos, false); }
        // One shared key/value row per position: normed compressed KV, then the rotated key part.
        let krow = key_row(l, kv, pos, kr, eps);
        self.tr("kv_cmpr", il as i32, &krow[..kr]);
        self.tr("k_pe", il as i32, &krow[kr..]);
        let base = if l.swa { window_base(&mut self.keys[il], pos, cfg.n_swa, kw) } else { 0 };
        self.keys[il].extend_from_slice(&krow);
        // Absorb k_b into the query, so scores are taken against the compressed row directly.
        let grouped = |m: &Mat, x: &[f32], w: usize| {
            let heads: Vec<Mat> = (0..nh).map(|h| m.group(h, nh)).collect();
            if std::env::var("STRATA_HY4_CHAIN").as_deref() != Ok("0")
                && std::env::var_os("STRATA_LLAMA_NUMERICS").is_none()
                && let Some(y) = crate::deepseek::mat::dev::get().and_then(|d| d.lock().unwrap().head_rows(&heads, x, w)) {
                return y;
            }
            matvec_many(&heads, x, w)
        };
        let sel = l.idx.as_ref().and_then(|ix| {
            let n = ix.k_norm.len();
            let (k, weights) = index.split_at(n);
            let mut ik = vec![0f32; n];
            rms_norm_w(k, &ix.k_norm, eps, &mut ik);
            let vg = matvec_many(&[ix.value, ix.gate], &ik, 0);
            kpool_select(ix, &l.rope, cfg, &mut self.idx_open[il], &mut self.idx_pools[il], &vg, pos, || {
                (iq, weights.to_vec())
            })
        });
        if let Some(groups) = &sel { self.tr("indexer_sel", il as i32, &groups.iter().map(|&g| g as f32).collect::<Vec<_>>()); }
        let mut a = mix_attention(&mut self.device_keys[il], cfg, l, &self.keys[il], base, &[sel], &q, grouped);
        self.tr("attn_kqv", il as i32, &a);
        for (a, g) in a.iter_mut().zip(gate) { *a *= sigmoid(*g); }
        self.tr("attn_gated", il as i32, &a);
        let mut o = vec![0f32; l.out.rows];
        l.out.matvec(&a, &mut o);
        let mut out = vec![0f32; o.len()];
        rms_norm_w(&o, &l.post_attn_norm, eps, &mut out);
        self.tr("attn_out", il as i32, &out);
        out
    }

    fn ffn(&self, il: usize, cur: &[f32]) -> Vec<f32> {
        let cfg = &self.cfg;
        match &self.layers[il].ffn {
            Ffn::Dense { gate, up, down } => {
                let y = matvec_many(&[*gate, *up], cur, 0);
                let a: Vec<f32> = (0..gate.rows).map(|i| silu(y[i]) * y[gate.rows + i]).collect();
                let mut out = vec![0f32; down.rows];
                down.matvec(&a, &mut out);
                out
            }
            Ffn::Moe { gate_inp, bias, gexps, uexps, dexps, routed_down, routed_up, gate_sh, up_sh, down_sh } => {
                // The router and the shared expert read the full-width input, the routed experts the latent one.
                let y = matvec_many(&[*gate_inp, *routed_down, *gate_sh, *up_sh], cur, 0);
                let (logits, rest) = y.split_at(cfg.n_expert);
                let (rin, sh) = rest.split_at(routed_down.rows);
                self.tr("ffn_moe_logits", il as i32, logits);
                let sel = route(logits, bias, cfg);
                if self.warmup.as_ref().is_none_or(|w| !w.done()) && !crate::weights::preloaded() && std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
                    for &(e, _) in &sel {
                        for m in [gexps, uexps, dexps] { m.prefetch_expert(e, cfg.n_expert); }
                    }
                }
                let ne = cfg.n_expert;
                let nl = dexps.rows / ne;
                // Experts resident in VRAM run on the GPU. Of the others, the CPU computes `cpu_share` from the mapped
                // file while the GPU uploads and runs the rest, both at once. The share follows the two
                // sides' times, so a machine with many cores or the model in RAM leans on the CPU and one with a fast
                // card on the GPU. `STRATA_DS_CPU_SHARE` fixes it; 0 (also `--fixed-experts`) runs every expert on
                // the GPU, replacing the least recently used VRAM slots: the same numerics on every run.
                let (share, fixed) = self.share();
                // A miss the GPU takes replaces the least recently used VRAM slot, so the expert is resident the next
                // time it is picked (`STRATA_DS_NOEVICT`: a copy per use instead). The upload is part of the GPU side.
                let placement = &self.placement;
                let gates = placement.gates(gexps, &sel, ne, share == 0.0);
                let n_miss = gates.iter().filter(|m| m.gpu.is_none()).count();
                let mut left = (share * n_miss as f32).round() as usize;
                let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
                for (g, &(e, w)) in gates.into_iter().zip(&sel) {
                    if g.gpu.is_none() && left > 0 {
                        left -= 1;
                        on_cpu.push((g, uexps.expert_host(e, ne), dexps.expert_host(e, ne), w));
                    } else {
                        on_gpu.push((g, e, w));
                    }
                }
                let clamp = cfg.clamp_exp[il];
                let timed = |list: &[(Mat, Mat, Mat, f32)]| { let t = std::time::Instant::now(); (run_experts(list, rin, clamp, nl), t.elapsed().as_secs_f32()) };
                let gpu_side = || {
                    let t = std::time::Instant::now();
                    let list = placement.decode(&on_gpu, gexps, uexps, dexps, ne);
                    if grouped_experts() && clamp > 1e-6 && !list.is_empty() {
                        let gs: Vec<_> = list.iter().map(|e| e.0).collect();
                        let us: Vec<_> = list.iter().map(|e| e.1).collect();
                        let ds: Vec<_> = list.iter().map(|e| e.2).collect();
                        if let Some(y) = placement.run(on_gpu.iter().map(|e| e.1), &gs, &us, &ds, rin, clamp, None) {
                            let mut mix = vec![0.0; nl];
                            for (e, row) in list.iter().zip(y.chunks_exact(nl)) {
                                for j in 0..nl { mix[j] += e.3 * row[j]; }
                            }
                            return (mix, t.elapsed().as_secs_f32());
                        }
                    }
                    (run_experts(&list, rin, clamp, nl), t.elapsed().as_secs_f32())
                };
                let (mix, tg, tc) = if on_cpu.is_empty() {
                    let (a, tg) = gpu_side();
                    (a, tg, 0.0)
                } else {
                    let ((a, tg), (b, tc)) = rayon::join(gpu_side, || timed(&on_cpu));
                    (a.iter().zip(&b).map(|(a, b)| a + b).collect(), tg, tc)
                };
                if !fixed && n_miss > 0 { self.balance(tg, tc); }
                self.tr("ffn_moe_out", il as i32, &mix);
                let a: Vec<f32> = (0..gate_sh.rows).map(|i| silu(sh[i]) * sh[gate_sh.rows + i]).collect();
                let y = matvec_many(&[*routed_up, *down_sh], &[mix, a].concat(), nl.max(gate_sh.rows));
                let n = routed_up.rows;
                self.tr("ffn_moe_up", il as i32, &y[..n]);
                self.tr("ffn_shexp", il as i32, &y[n..]);
                (0..n).map(|j| y[j] + y[n + j]).collect()
            }
        }
    }

    /// The CPU's share of a layer's VRAM-cache misses, and whether it is fixed (no GPU, or set by the user).
    fn share(&self) -> (f32, bool) {
        static FIXED: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let fixed = *FIXED.get_or_init(|| {
            let share = std::env::var("STRATA_DS_CPU_SHARE").ok().and_then(|v| v.parse().ok());
            share.or(std::env::var_os("STRATA_FIXED_EXPERTS").map(|_| 0.0))
        });
        if crate::deepseek::mat::dev_info().is_none() { return (1.0, true); }
        (fixed.unwrap_or(self.cpu_share.get()).clamp(0.0, 1.0), fixed.is_some())
    }

    /// Move the share toward the side that finished first (`tg`, `tc`: seconds the GPU and the CPU side took).
    fn balance(&self, tg: f32, tc: f32) {
        if tg + tc > 0.0 { self.cpu_share.set((self.cpu_share.get() + 0.1 * (tg - tc) / (tg + tc)).clamp(0.0, 1.0)); }
    }

    /// `ffn` for the tokens of a prefill chunk. A routed expert is read once and applied to every token that picked
    /// it; the experts are split between the GPU and the CPU like the misses in `ffn`.
    fn ffn_batch(&self, il: usize, curs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let xs: Vec<&[f32]> = curs.iter().map(|c| c.as_slice()).collect();
        let split = |y: Vec<f32>, w: usize| -> Vec<Vec<f32>> { y.chunks_exact(w).map(|r| r.to_vec()).collect() };
        match &self.layers[il].ffn {
            Ffn::Dense { gate, up, down } => {
                let (gy, uy) = (matvec_rows(gate, &xs), matvec_rows(up, &xs));
                let a: Vec<f32> = gy.iter().zip(&uy).map(|(g, u)| silu(*g) * u).collect();
                split(matvec_rows(down, &a.chunks_exact(gate.rows).collect::<Vec<_>>()), down.rows)
            }
            Ffn::Moe { gate_inp, bias, gexps, uexps, dexps, routed_down, routed_up, gate_sh, up_sh, down_sh } => {
                let ne = cfg.n_expert;
                let (nf, nl, nin, clamp) = (gexps.rows / ne, dexps.rows / ne, routed_down.rows, cfg.clamp_exp[il]);
                let logits = matvec_rows(gate_inp, &xs);
                let rin = matvec_rows(routed_down, &xs);
                let sels: Vec<Vec<(usize, f32)>> = logits.par_chunks_exact(ne).map(|l| route(l, bias, cfg)).collect();
                // Per expert: the (token, rank in the token's selection) pairs that use it.
                let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
                for (t, sel) in sels.iter().enumerate() {
                    for (k, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, k)); }
                }
                if self.warmup.as_ref().is_none_or(|w| !w.done()) && !crate::weights::preloaded() && std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
                    for &e in by_e.keys() {
                        for m in [gexps, uexps, dexps] { m.prefetch_expert_whole(e, ne); }
                    }
                }
                let (share, fixed) = self.share();
                // A chunk can touch all 512 experts. Never evict weights while
                // collecting handles for this dispatch. Stream the misses instead.
                let placement = &self.placement;
                let on = |m: &Mat<'a>, e: usize| {
                    let x = placement.lookup(m, e, ne, false);
                    if x.gpu.is_some() { x } else { x.staged() }
                };
                let gates: Vec<(usize, Mat)> = by_e.keys().map(|&e| (e, placement.lookup(gexps, e, ne, false))).collect();
                let n_miss = gates.iter().filter(|g| g.1.gpu.is_none()).count();
                let mut left = (share * n_miss as f32).round() as usize;
                let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
                for (e, g) in gates {
                    if g.gpu.is_none() && left > 0 {
                        left -= 1;
                        on_cpu.push((e, g, uexps.expert_host(e, ne), dexps.expert_host(e, ne)));
                    } else {
                        on_gpu.push((e, if g.gpu.is_some() { g } else { g.staged() }, on(uexps, e), on(dexps, e)));
                    }
                }
                let rows_of = |e: usize| -> Vec<&[f32]> { by_e[&e].iter().map(|&(t, _)| &rin[t * nin..(t + 1) * nin]).collect() };
                let gpu = || {
                    let t = std::time::Instant::now();
                    if grouped_experts() && !on_gpu.is_empty() {
                        let gs: Vec<_> = on_gpu.iter().map(|e| e.1).collect();
                        let us: Vec<_> = on_gpu.iter().map(|e| e.2).collect();
                        let ds: Vec<_> = on_gpu.iter().map(|e| e.3).collect();
                        let pairs: Vec<Vec<_>> = on_gpu.iter().map(|(e, ..)| {
                            by_e[e].iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()
                        }).collect();
                        if let Some(mix) = placement.run(on_gpu.iter().map(|e| e.0), &gs, &us, &ds, &rin, clamp, Some((pairs, cfg.n_used))) {
                            return (vec![], Some(mix), t.elapsed().as_secs_f32());
                        }
                    }
                    let out: Vec<(usize, Vec<f32>)> = on_gpu.iter().map(|(e, g, u, d)| {
                        let x = rows_of(*e);
                        let (gy, uy) = (matvec_rows(g, &x), matvec_rows(u, &x));
                        let a: Vec<f32> = gy.iter().zip(&uy).map(|(g, u)| act(*g, *u, clamp)).collect();
                        (*e, matvec_rows(d, &a.chunks_exact(nf).collect::<Vec<_>>()))
                    }).collect();
                    (out, None, t.elapsed().as_secs_f32())
                };
                let cpu = || {
                    let t = std::time::Instant::now();
                    let out: Vec<(usize, Vec<f32>)> = on_cpu.par_iter().map(|(e, g, u, d)| {
                        let x = rows_of(*e);
                        let (mut gy, mut uy, mut dy) = (vec![0f32; nf], vec![0f32; nf], vec![0f32; x.len() * nl]);
                        for (x, dy) in x.iter().zip(dy.chunks_exact_mut(nl)) {
                            g.matvec(x, &mut gy);
                            u.matvec(x, &mut uy);
                            for (g, u) in gy.iter_mut().zip(&uy) { *g = act(*g, *u, clamp); }
                            d.matvec(&gy, dy);
                        }
                        (*e, dy)
                    }).collect();
                    (out, t.elapsed().as_secs_f32())
                };
                let ((a, grouped, tg), (b, tc)) = rayon::join(gpu, cpu);
                if !fixed && n_miss > 0 { self.balance(tg, tc); }
                // Grouped GPU results already include their routing weights.
                // Add any CPU contribution in rank order, skipping GPU slots.
                let mut mix = grouped.unwrap_or_else(|| vec![0f32; curs.len() * nl]);
                if !a.is_empty() || !b.is_empty() {
                    let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
                    for (e, dy) in a.iter().chain(&b) {
                        for (&(t, k), d) in by_e[e].iter().zip(dy.chunks_exact(nl)) { ds[t][k] = d; }
                    }
                    for (t, m) in mix.chunks_exact_mut(nl).enumerate() {
                        for (d, &(_, w)) in ds[t].iter().zip(&sels[t]) {
                            for (v, &y) in m.iter_mut().zip(*d) { *v += w * y; }
                        }
                    }
                }
                let up = matvec_rows(routed_up, &mix.chunks_exact(nl).collect::<Vec<_>>());
                let (sg, su) = (matvec_rows(gate_sh, &xs), matvec_rows(up_sh, &xs));
                let a: Vec<f32> = sg.iter().zip(&su).map(|(g, u)| silu(*g) * u).collect();
                let sh = matvec_rows(down_sh, &a.chunks_exact(gate_sh.rows).collect::<Vec<_>>());
                split(up.iter().zip(&sh).map(|(a, b)| a + b).collect(), routed_up.rows)
            }
        }
    }

    /// Layer-major pass over a chunk of prompt tokens (no logits).
    fn prefill_chunk(&mut self, toks: &[u32]) {
        let t0 = std::time::Instant::now();
        let n = self.cfg.n_embd;
        let p0 = self.toks.len();
        self.toks.extend_from_slice(toks);
        let mut xs: Vec<Vec<f32>> = toks.iter().map(|&t| {
            let mut emb = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut emb);
            emb.repeat(4)
        }).collect();
        let mut cur = vec![0f32; n];
        let add = |x: &mut [f32], y: &[f32], post: &[f32; 4]| {
            for s in 0..4 {
                for j in 0..n { x[s * n + j] += y[j] * post[s]; }
            }
        };
        let (mut t_attn, mut t_ffn) = (0f64, 0f64);
        for il in 0..self.cfg.n_layer {
            let t = std::time::Instant::now();
            if let Some(e) = self.cfg.engram_index(il) {
                self.engram(il, e, p0, &mut xs);
            }
            let (hs, posts) = self.hc_in_rows(il, &xs, &self.layers[il].hc_attn, &self.layers[il].attn_norm);
            for ((x, post), y) in xs.iter_mut().zip(&posts).zip(self.attention_batch(il, &hs, p0)) { add(x, &y, post); }
            t_attn += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let (hs, posts) = self.hc_in_rows(il, &xs, &self.layers[il].hc_ffn, &self.layers[il].ffn_norm);
            for ((x, post), f) in xs.iter_mut().zip(&posts).zip(self.ffn_batch(il, &hs)) {
                rms_norm_w(&f, &self.layers[il].post_ffw_norm, self.cfg.eps, &mut cur);
                add(x, &cur, post);
            }
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && self.cvec_on {
                for x in xs.iter_mut() {
                    crate::cvec::apply_cpu(x, cv, il, 4, 1, true);
                }
            }
            t_ffn += t.elapsed().as_secs_f64();
        }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            eprintln!("PROF chunk of {} at {p0}: {:.0} ms (attn {:.0}, ffn {:.0}), cpu share {:.2}",
                toks.len(), t0.elapsed().as_secs_f64() * 1e3, t_attn * 1e3, t_ffn * 1e3, self.share().0);
        }
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        self.step_opt(tok, true)
    }

    /// Run `toks` through the model; logits only for the last one. All but the last go in chunks of
    /// `STRATA_DS_CHUNK` tokens (default 1024; 1 or a tensor dump: token by token). A chunk reads each routed expert
    /// once, so on a machine whose RAM does not hold the experts a larger chunk means less disk traffic per token.
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let Some((&last, head)) = toks.split_last() else { return vec![] };
        if let Some(w) = &mut self.warmup { w.start(); }
        let chunk: usize = std::env::var("STRATA_DS_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        if chunk > 1 && !self.trace && std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_none() {
            for c in head.chunks(chunk) {
                if crate::serve::prefill_cancelled() { return vec![]; }
                self.prefill_chunk(c);
                crate::term::prefilled(c.len());
            }
        } else {
            for &t in head {
                if crate::serve::prefill_cancelled() { return vec![]; }
                self.step_opt(t, false);
            }
        }
        self.step_opt(last, true)
    }

    fn step_opt(&mut self, tok: u32, want: bool) -> Vec<f32> {
        let t0 = std::time::Instant::now();
        let n = self.cfg.n_embd;
        let pos = self.toks.len();
        // Keep bench's cumulative totals intact, excluding prefill from this token.
        let counts = || crate::deepseek::mat::EX_LOOKUPS.each_ref().map(|n| n.load(std::sync::atomic::Ordering::Relaxed));
        let before = std::env::var_os("STRATA_DS_PROF").map(|_| counts());
        self.toks.push(tok);
        let mut emb = vec![0f32; n];
        self.tok_embd.row_into(tok as usize, &mut emb);
        let mut x = emb.repeat(4);
        self.tr("hc_init", -1, &x);
        let (mut cur, mut h) = (vec![0f32; n], vec![0f32; n]);
        let (mut t_attn, mut t_ffn) = (0f64, 0f64);
        for il in 0..self.cfg.n_layer {
            if let Some(e) = self.cfg.engram_index(il) { self.engram(il, e, pos, std::slice::from_mut(&mut x)); }
            let t = std::time::Instant::now();
            let post = self.hc_in(il, &x, &self.layers[il].hc_attn, &mut cur);
            rms_norm_w(&cur, &self.layers[il].attn_norm, self.cfg.eps, &mut h);
            self.tr("attn_norm", il as i32, &h);
            let att = self.attention(il, &h, pos);
            for s in 0..4 {
                for j in 0..n { x[s * n + j] += att[j] * post[s]; }
            }
            self.tr("hc_attn_out", il as i32, &x);
            t_attn += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let post = self.hc_in(il, &x, &self.layers[il].hc_ffn, &mut cur);
            rms_norm_w(&cur, &self.layers[il].ffn_norm, self.cfg.eps, &mut h);
            self.tr("ffn_norm", il as i32, &h);
            let f = self.ffn(il, &h);
            rms_norm_w(&f, &self.layers[il].post_ffw_norm, self.cfg.eps, &mut cur);
            self.tr("ffn_out", il as i32, &cur);
            for s in 0..4 {
                for j in 0..n { x[s * n + j] += cur[j] * post[s]; }
            }
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && self.cvec_on {
                crate::cvec::apply_cpu(&mut x, cv, il, 4, 1, true);
            }
            self.tr("l_out", il as i32, &x);
            t_ffn += t.elapsed().as_secs_f64();
        }
        let mut logits = vec![];
        if want {
            let mixes = self.hc_mixes(&x, &self.out_hc);
            self.tr("hc_head_mixes", -1, &mixes);
            let pre = self.hc_pre(&mixes, &self.out_hc);
            self.tr("hc_head_pre", -1, &pre);
            hc_collapse(&x, &pre, &mut cur);
            self.tr("hc_head", -1, &cur);
            rms_norm_w(&cur, &self.out_norm, self.cfg.eps, &mut h);
            self.tr("result_norm", -1, &h);
            logits = vec![0f32; self.out_w.rows];
            self.out_w.matvec(&h, &mut logits);
        }
        if let Some([h, m]) = before {
            let [hits, misses] = counts();
            eprintln!("PROF pos {pos}: {:.0} ms (attn {:.0}, ffn {:.0}), expert cache hit {} miss {}, cpu share {:.2}",
                t0.elapsed().as_secs_f64() * 1e3, t_attn * 1e3, t_ffn * 1e3, hits.saturating_sub(h), misses.saturating_sub(m), self.share().0);
        }
        logits
    }
}

#[test]
fn sliding_cache_survives_chunk_boundaries() {
    let mut keys = vec![];
    let mut p = 0;
    for n in [511, 1, 1, 1024, 9, 512, 2048, 4096, 1] {
        let base = window_base(&mut keys, p, 512, 2);
        assert!(keys.len() < 2 * 1024);
        for i in p..p+n { keys.extend([i as f32, 0.0]); }
        for i in p..p+n {
            let start = (i + 1).saturating_sub(512);
            let rows = key_rows(&keys, None, i - base, start - base, 4, 2);
            assert_eq!(rows.len(), i + 1 - start);
            assert_eq!(rows[0][0], start as f32);
            assert_eq!(rows.last().unwrap()[0], i as f32);
        }
        p += n;
    }
}
