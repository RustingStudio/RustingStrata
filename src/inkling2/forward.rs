//! Inkling 2 forward, mirroring llama.cpp `src/models/inkling2.cpp` and `inkling2-loop.cpp` (trace names are its
//! callback names, so `STRATA_DS_DUMP` output lines up with `llama-eval-callback`).
//! A slot is one layer run of a token: the core layers run once per pass with the same weights, and every pass keeps
//! its own attention rows and convolution state.
//! The prompt runs layer by layer over a chunk of tokens: one GPU GEMM per dense matrix and per routed expert.
//! ponytail: the attention scores run on the CPU. Move them to the GPU when a long prompt waits on them.
use super::Inkling2Config;
use crate::deepseek::mat::{Mat, matvec_many, matvec_many_cpu, matvec_many_opt, matvec_rows, matvec_rows_many, matvec_rows_sets, situ_chunk, situ_experts};
use crate::deepseek::ops::{rms_norm, rms_norm_w};
use crate::deepseek::host_pins::HostPins;
use crate::gguf::Gguf;
use crate::gpu_model::DraftGate;
use crate::quant::GgmlType;
use crate::weights::dot;
use anyhow::{Context, Result, ensure};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;

pub(super) mod device;
mod pool;
mod worker;

/// Epsilon of the norms without a weight (depth mix, loop controllers).
const MIX_EPS: f32 = 1e-6;

struct Layer<'a> {
    swa: bool,
    /// Depth-mix queries of the attention inputs: one (sliding window) or three (Q, K, V). Layer 0 has none.
    res_query: Option<Vec<f32>>,
    /// Input norms: one (sliding window) or three (Q, K, V).
    norms: Vec<Vec<f32>>,
    wq: Mat<'a>,
    wk: Mat<'a>,
    wv: Mat<'a>,
    wo: Mat<'a>,
    gate: Mat<'a>,
    rel: Mat<'a>,
    sink: Mat<'a>,
    /// Full-attention layers: projections to the input-dependent taps of the K and V convolutions.
    conv_proj: Option<[Mat<'a>; 2]>,
    q_clip: Vec<f32>,
    /// The relative bias table as `[channel][rel_extent - 1 - distance]`: the rows a token sees, oldest first, are
    /// then a run of each channel.
    rel_bias: Vec<f32>,
    rel_clip: Vec<f32>,
    /// Convolution weights `[channel][lag]` of K, V, the attention output and the FFN output.
    convs: [Vec<f32>; 4],
    ffn_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate_inp: Vec<f32>,
    bias: Vec<f32>,
    gate_up: Mat<'a>,
    down: Mat<'a>,
    /// Per-expert scales of the gate_up and down outputs (`ffn_*_exps.scale`, e.g. NVFP4 files); ones without them.
    gu_scale: Vec<f32>,
    down_scale: Vec<f32>,
}

/// Cross-pass controllers of one core layer, in the order Q, K, V, FFN.
struct Loop {
    msg_query: Vec<f32>,
    /// The controller matrices of Q, K, V and the feed-forward input, as f16 (`dot_h`). `gain` and `forget` are
    /// `[rank][channel]`, the transpose of the file: a column of them is one `axpy_h`.
    down: Vec<Vec<f16>>,
    gain: Vec<Vec<f16>>,
    forget: Vec<Vec<f16>>,
}

#[derive(Default, Clone)]
struct Slot {
    /// Key and value rows of the visible positions per key head, the newest last. f16, as llama.cpp keeps them: a
    /// token reads all of them, so the scores run at the speed of the memory.
    k: Vec<Vec<f16>>,
    v: Vec<Vec<f16>>,
    /// The last `n_conv - 1` inputs of the four convolutions, the oldest first.
    hist: [Vec<f32>; 4],
}

/// Snapshot of an `Inkling2Model` at a token boundary (`toks.len()`). Full-attention GPU KV rows `< toks.len()`
/// are never overwritten by future positions, so a GPU checkpoint only snapshots the conv histories and SWA ring buffers.
#[derive(Clone)]
pub struct Checkpoint {
    pub toks: Vec<u32>,
    slots: Vec<Slot>,
    dev_hist: Vec<Vec<f32>>,
    dev_swa: Vec<Option<(Vec<u16>, Vec<u16>)>>,
    dev_synced: usize,
    dev_ahead: bool,
}

pub struct Inkling2Model<'a> {
    pub cfg: Inkling2Config,
    /// Active context cap for this instance (`1..=cfg.ctx`).
    pub max_ctx: usize,
    tok_embd: Mat<'a>,
    tok_norm: Vec<f32>,
    layers: Vec<Layer<'a>>,
    loops: Vec<Loop>,
    out_query: Vec<f32>,
    out_norm: Vec<f32>,
    pub(super) output: Mat<'a>,
    slots: Vec<Slot>,
    /// Share of a verify chunk's VRAM-cache misses the CPU computes; it follows the two sides' times.
    cpu_share: std::cell::Cell<f32>,
    /// The same share for a chunk of tokens, where an expert runs once for all its tokens.
    chunk_share: std::cell::Cell<f32>,
    /// One token's split of the last `plan` (CPU experts, staged experts), and the seconds one expert takes on the
    /// CPU and to copy up and run, with the plans since the copy was last timed (see `stage_count`).
    split: std::cell::Cell<(usize, usize)>,
    split_cost: std::cell::Cell<[f32; 3]>,
    pub toks: Vec<u32>,
    pub trace: bool,
    /// Seconds per part of a token, printed with `STRATA_DS_PROF`; see `PROF`.
    prof: [std::cell::Cell<f64>; PROF.len()],
    /// The state of `step` in VRAM, made by the first `step`. `no_device`: it cannot be made, `run` does every token.
    device: Option<Box<device::Device>>,
    no_device: bool,
    /// The pooled experts' pages registered with the GPU (`pin_experts`). Declared after `device`, so the pool and its
    /// CPU worker go first.
    pins: std::cell::OnceCell<HostPins<'a>>,
    /// Optional context-lookup speculative drafter (`--spec-type`).
    pub ngram: Option<crate::ngram::NgramDrafter>,
    /// Optional Inkling 2 DSpark speculative draft model (`--draft-model`).
    pub dspark: Option<super::dspark::DsparkDrafter>,
    /// Maximum draft tokens per speculative step (`1..=15`, default 3 for DSpark so `nt <= 4` stays on fast `gemvq`).
    pub spec_draft_max: usize,
    /// Speculative decoding stats: `(drafts_proposed, drafts_accepted)`.
    pub drafts: (usize, usize),
    /// DSpark's draft length, following its acceptance.
    ds_gate: DraftGate,
    /// Streak-adaptive draft length (`STRATA_DS_GATE=2|3`, never drops below 2 or pauses).
    ds_streak: usize,
}

/// A token of `device` counts all the device work before the router as "mix": the queue runs while the host waits
/// for the router's input.
/// Per-token expert counters of `plan` for STRATA_DS_PROF: CPU bytes, CPU experts, GPU experts copied up for one
/// use, GPU experts; and the experts `Dev::admit` moved into VRAM.
static ADMITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static HYB: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];
const PROF: [&str; 11] = ["mix", "proj", "scores", "out-proj", "route", "experts-gpu", "experts-cpu", "logits", "attn", "ffn", "step"];

/// A tensor read from the mapped file only: never uploaded.
fn host_mat<'a>(g: &'a Gguf, name: &str) -> Result<Mat<'a>> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    let rows = t.dims[1..].iter().product::<u64>() as usize;
    Ok(Mat { data: g.bytes(t), ty: GgmlType::from_u32(t.ty)?, rows, cols: t.dims[0] as usize, cpu: false, gpu: None, scale: 1.0 })
}

/// A small tensor as f32, row-major (`dims[0]` is the row width).
fn f32s(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let m = host_mat(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for (r, row) in v.chunks_exact_mut(m.cols).enumerate() { m.row_into(r, row); }
    Ok(v)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + exp(-x))
}

/// e^x to 2 ulp (cephes `expf`) with no branch and no table, so a loop of it compiles to vector code. libm's `exp`
/// and `tanh` are calls: about 4 ms per token in the activation and the loop controllers.
#[inline(always)]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let k = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = k.mul_add(2.121_944_4e-4, k.mul_add(-0.693_359_375, x));
    let mut p = 1.987_569_1e-4f32;
    for c in [1.398_2e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5] { p = p.mul_add(r, c); }
    ((p * r).mul_add(r, r) + 1.0) * f32::from_bits(((k as i32 + 127) as u32) << 23)
}

/// tanh from `exp`: an absolute error of 1.2e-7.
#[inline(always)]
fn tanh(x: f32) -> f32 {
    let t = exp(2.0 * x.clamp(-10.0, 10.0));
    (t - 1.0) / (t + 1.0)
}

/// Scale each row of width `w` down to an L2 norm of at most `thr`, after the optional per-channel scale.
fn clip(x: &mut [f32], scale: Option<&[f32]>, thr: f32, w: usize) {
    if let Some(s) = scale {
        for (x, s) in x.iter_mut().zip(s) { *x *= s; }
    }
    for row in x.chunks_exact_mut(w) {
        let f = (thr / (dot(row, row).sqrt() + 1e-6)).clamp(0.0, 1.0);
        for v in row { *v *= f; }
    }
}

/// Attention over the depth: for each query row, the softmax-weighted sum of the normalised states. The states are
/// the earlier block outputs (the newest first, as llama.cpp stacks them) and the current stream.
fn mix(blocks: &[Vec<f32>], cur: &[f32], query: &[f32]) -> Vec<f32> {
    let n = cur.len();
    let states: Vec<Vec<f32>> = blocks.iter().rev().map(|b| b.as_slice()).chain([cur]).map(|s| {
        let mut o = vec![0f32; n];
        rms_norm(s, MIX_EPS, &mut o);
        o
    }).collect();
    let scale = 1.0 / (n as f32).sqrt();
    let mut out = vec![0f32; query.len()];
    for (q, o) in query.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        let mut sc: Vec<f32> = states.iter().map(|s| dot(s, q) * scale).collect();
        let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        for s in sc.iter_mut() { *s = (*s - mx).exp(); }
        let z: f32 = sc.iter().sum();
        for (s, p) in states.iter().zip(&sc) {
            for (o, s) in o.iter_mut().zip(s) { *o += p / z * s; }
        }
    }
    out
}

/// Causal short convolution with a residual. `hist` holds the last `n_conv - 1` inputs and is advanced by `cur`.
/// `taps` (`[head][lag]`, lag 0 is the current input) adds input-dependent taps shared by the channels of a head.
fn convolve(cur: &[f32], w: &[f32], taps: Option<&[f32]>, hist: &mut Vec<f32>, n_conv: usize) -> Vec<f32> {
    let n = cur.len();
    hist.resize((n_conv - 1) * n, 0.0);
    let x = |k: usize, c: usize| if k + 1 < n_conv { hist[k * n + c] } else { cur[c] };
    let per = taps.map_or(n, |t| n / (t.len() / n_conv));
    let s = 1.0 / ((if taps.is_some() { 2 * n_conv + 1 } else { n_conv + 1 }) as f32).sqrt();
    let out = (0..n).map(|c| {
        let mut o: f32 = (0..n_conv).map(|k| x(k, c) * w[c * n_conv + k]).sum();
        if let Some(t) = taps {
            for lag in 0..n_conv { o += x(n_conv - 1 - lag, c) * t[c / per * n_conv + lag]; }
        }
        (cur[c] + o) * s
    }).collect();
    hist.copy_within(n.., 0);
    hist[(n_conv - 2) * n..].copy_from_slice(cur);
    out
}

/// `convolve` of a chunk of tokens at once: token t reads the inputs of the tokens before it, those of the chunk
/// and (in `hist`) those before the chunk.
fn convolve_rows(rows: &[&[f32]], w: &[f32], taps: Option<&[&[f32]]>, hist: &mut Vec<f32>, n_conv: usize) -> Vec<Vec<f32>> {
    if let [row] = rows { return vec![convolve(row, w, taps.map(|t| t[0]), hist, n_conv)]; }
    let n = rows[0].len();
    hist.resize((n_conv - 1) * n, 0.0);
    let mut all = std::mem::take(hist);
    for r in rows { all.extend_from_slice(r); }
    let out = (0..rows.len()).into_par_iter().map(|t| {
        convolve(rows[t], w, taps.map(|x| x[t]), &mut all[t * n..(t + n_conv - 1) * n].to_vec(), n_conv)
    }).collect();
    *hist = all[rows.len() * n..].to_vec();
    out
}

/// Sum of the eight values, as a tree.
#[cfg(all(target_feature = "f16c", target_feature = "fma"))]
#[inline(always)]
fn hsum(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    // SAFETY: the features are those of the build.
    unsafe {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)))
    }
}

/// `p[j * n + row]` += `scale` times the dot of f16 row `row` of `w` (`n` rows) with row j of `x`.
/// One to three rows of `x` take the same sums in the same order, so a token gets the same bits alone or in a chunk.
pub(crate) fn dots_h(p: &mut [f32], scale: f32, w: &[f16], x: &[f32], n: usize) {
    let hd = w.len() / n;
    #[cfg(all(target_feature = "f16c", target_feature = "fma"))]
    if hd % 32 == 0 && x.len() % hd == 0 && p.len() == x.len() / hd * n {
        match x.len() / hd {
            1 => return dots_k::<1>(p, scale, w, x, n),
            2 => return dots_k::<2>(p, scale, w, x, n),
            3 => return dots_k::<3>(p, scale, w, x, n),
            _ => {}
        }
    }
    for (a, w) in w.chunks_exact(hd).enumerate() {
        for (j, x) in x.chunks_exact(hd).enumerate() { p[j * n + a] += scale * dot_h(w, x); }
    }
}

/// `dots_h` for `K` rows of `x`: a weight is widened once for `K` products, and the sums stay in registers.
#[cfg(all(target_feature = "f16c", target_feature = "fma"))]
fn dots_k<const K: usize>(p: &mut [f32], scale: f32, w: &[f16], x: &[f32], n: usize) {
    use std::arch::x86_64::*;
    let hd = w.len() / n;
    assert!(x.len() == K * hd && p.len() == K * n && hd % 32 == 0);
    for a in 0..n {
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 4]; K];
            for c in (0..hd).step_by(32) {
                for b in 0..4 {
                    let k = _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(a * hd + c + 8 * b).cast()));
                    for j in 0..K { acc[j][b] = _mm256_fmadd_ps(k, _mm256_loadu_ps(x.as_ptr().add(j * hd + c + 8 * b)), acc[j][b]); }
                }
            }
            for j in 0..K { p[j * n + a] += scale * hsum(_mm256_add_ps(_mm256_add_ps(acc[j][0], acc[j][1]), _mm256_add_ps(acc[j][2], acc[j][3]))); }
        }
    }
}

/// Dot of f16 weights and f32 values. The loop controllers are 113 MB of F32 in the file and every token reads them
/// twice, at the speed of the memory: as f16 they take half the time (their values stay within 5e-4 relative).
pub(crate) fn dot_h(w: &[f16], x: &[f32]) -> f32 {
    #[cfg(all(target_feature = "f16c", target_feature = "fma"))]
    {
        use std::arch::x86_64::*;
        let (cw, cx) = (w.chunks_exact(32), x.chunks_exact(32));
        let tail: f32 = cw.remainder().iter().zip(cx.remainder()).map(|(w, x)| w.to_f32() * x).sum();
        // Four sums: one would wait on its own multiply-add.
        let mut acc = [unsafe { _mm256_setzero_ps() }; 4];
        for (w, x) in cw.zip(cx) {
            for i in 0..4 {
                // SAFETY: both chunks hold 32 values, and the features are those of the build.
                acc[i] = unsafe { _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(8 * i).cast())), _mm256_loadu_ps(x.as_ptr().add(8 * i)), acc[i]) };
            }
        }
        let s: [f32; 8] = unsafe { std::mem::transmute(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]))) };
        s.iter().sum::<f32>() + tail
    }
    #[cfg(not(all(target_feature = "f16c", target_feature = "fma")))]
    w.iter().zip(x).map(|(w, x)| w.to_f32() * x).sum()
}

/// o += p * w, for f16 w.
fn axpy_h(o: &mut [f32], p: f32, w: &[f16]) {
    #[cfg(all(target_feature = "f16c", target_feature = "fma"))]
    {
        use std::arch::x86_64::*;
        let (co, cw) = (o.chunks_exact_mut(8), w.chunks_exact(8));
        let tail = cw.remainder();
        for (o, w) in co.zip(cw) {
            // SAFETY: both chunks hold 8 values, and the features are those of the build.
            unsafe { _mm256_storeu_ps(o.as_mut_ptr(), _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().cast())), _mm256_set1_ps(p), _mm256_loadu_ps(o.as_ptr()))) };
        }
        let at = o.len() - tail.len();
        for (o, w) in o[at..].iter_mut().zip(tail) { *o += p * w.to_f32(); }
    }
    #[cfg(not(all(target_feature = "f16c", target_feature = "fma")))]
    for (o, w) in o.iter_mut().zip(w) { *o += p * w.to_f32(); }
}

/// Row j of `o` += the sum over the `n` f16 rows of `w` of `p[j * n + row]` times that row. One to three rows of
/// `o` take the same sums in the same order.
pub(crate) fn mix_h(o: &mut [f32], p: &[f32], w: &[f16], n: usize) {
    let hd = w.len() / n;
    #[cfg(all(target_feature = "f16c", target_feature = "fma"))]
    if hd % 32 == 0 && o.len() % hd == 0 && p.len() == o.len() / hd * n {
        match o.len() / hd {
            1 => return mix_k::<1>(o, p, w, n),
            2 => return mix_k::<2>(o, p, w, n),
            3 => return mix_k::<3>(o, p, w, n),
            _ => {}
        }
    }
    for (a, w) in w.chunks_exact(hd).enumerate() {
        for (j, o) in o.chunks_exact_mut(hd).enumerate() { axpy_h(o, p[j * n + a], w); }
    }
}

/// `mix_h` for `K` rows of `o`, 32 columns at a time in registers.
#[cfg(all(target_feature = "f16c", target_feature = "fma"))]
fn mix_k<const K: usize>(o: &mut [f32], p: &[f32], w: &[f16], n: usize) {
    use std::arch::x86_64::*;
    let hd = w.len() / n;
    assert!(o.len() == K * hd && p.len() == K * n && hd % 32 == 0);
    for c in (0..hd).step_by(32) {
        unsafe {
            let mut acc = [[_mm256_setzero_ps(); 4]; K];
            for j in 0..K { for b in 0..4 { acc[j][b] = _mm256_loadu_ps(o.as_ptr().add(j * hd + c + 8 * b)); } }
            for a in 0..n {
                let pj: [__m256; K] = std::array::from_fn(|j| _mm256_broadcast_ss(&p[j * n + a]));
                for b in 0..4 {
                    let v = _mm256_cvtph_ps(_mm_loadu_si128(w.as_ptr().add(a * hd + c + 8 * b).cast()));
                    for j in 0..K { acc[j][b] = _mm256_fmadd_ps(v, pj[j], acc[j][b]); }
                }
            }
            for j in 0..K { for b in 0..4 { _mm256_storeu_ps(o.as_mut_ptr().add(j * hd + c + 8 * b), acc[j][b]); } }
        }
    }
}

/// Mix a cross-pass message into a looped layer input: `(1 - forget)*cur + gain*message`, both gated on the two.
/// Controller `c` on a run of tokens, `jobs` = (state, message). Three tokens share a pass over the matrices
/// (`dots_h`, `mix_h`): a weight is widened from f16 once for three products.
fn control(jobs: &[(&[f32], &[f32])], lp: &Loop, c: usize) -> Vec<Vec<f32>> {
    let n = jobs[0].0.len();
    let rank = lp.down[c].len() / (2 * n);
    jobs.par_chunks(3).flat_map_iter(|js| {
        let mut cat = vec![0f32; js.len() * 2 * n];
        for (cat, &(cur, msg)) in cat.chunks_exact_mut(2 * n).zip(js) {
            rms_norm(cur, MIX_EPS, &mut cat[..n]);
            rms_norm(msg, MIX_EPS, &mut cat[n..]);
        }
        let (mut gate, mut g, mut f) = (vec![0f32; js.len() * rank], vec![0f32; js.len() * n], vec![0f32; js.len() * n]);
        dots_h(&mut gate, 1.0, &lp.down[c], &cat, rank);
        mix_h(&mut g, &gate, &lp.gain[c], rank);
        mix_h(&mut f, &gate, &lp.forget[c], rank);
        js.iter().zip(g.chunks_exact(n).zip(f.chunks_exact(n))).map(|(&(cur, msg), (g, f))| {
            (0..n).map(|i| cur[i] - tanh(f[i]) * cur[i] + tanh(g[i]) * msg[i]).collect::<Vec<f32>>()
        }).collect::<Vec<_>>()
    }).collect()
}

/// situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb) on one output of the fused gate_up matrix
/// (the gate rows first), both times the expert's gate_up scale `s`.
fn situ(y: &[f32], s: f32, cfg: &Inkling2Config) -> Vec<f32> {
    let (nf, beta, lb) = (cfg.n_ff_exp, cfg.situ_beta, cfg.situ_linear_beta);
    let (g, u, mut o) = (&y[..nf], &y[nf..2 * nf], vec![0f32; nf]);
    for i in 0..nf {
        let (g, u) = (g[i] * s, u[i] * s);
        let up = if lb > 0.0 { lb * tanh(u / lb) } else { u };
        o[i] = beta * tanh(g / beta) * sigmoid(g) * up;
    }
    o
}

/// The experts of one token and their weights: sigmoid router, the selection bias only picks the experts. The
/// weight carries the expert's down scale.
fn route(l: &Layer, x: &[f32], cfg: &Inkling2Config) -> Vec<(usize, f32)> {
    let probs: Vec<f32> = l.gate_inp.chunks_exact(x.len()).map(|w| sigmoid(dot(w, x))).collect();
    let mut sel: Vec<usize> = (0..cfg.n_expert).collect();
    sel.sort_by(|&a, &b| (probs[b] + l.bias[b]).partial_cmp(&(probs[a] + l.bias[a])).unwrap().then(a.cmp(&b)));
    sel.truncate(cfg.n_used);
    let sum = sel.iter().map(|&e| probs[e]).sum::<f32>() + 1e-20;
    sel.into_iter().map(|e| (e, probs[e] / sum * cfg.exp_scale * l.down_scale[e])).collect()
}

/// Weighted sum of the listed experts' outputs, `(gate_up, down, weight, gate_up scale)` each. Experts that share a GPU run as two
/// batched round trips; otherwise each matvec runs where its matrix lives.
fn run_experts(list: &[(Mat, Mat, f32, f32)], x: &[f32], cfg: &Inkling2Config) -> Vec<f32> {
    let (nf, nl) = (cfg.n_ff_exp, x.len());
    let mut mix = vec![0f32; nl];
    let batched = (!list.is_empty() && list.iter().all(|e| e.0.gpu.is_some())).then(|| {
        let (gus, downs): (Vec<Mat>, Vec<Mat>) = list.iter().map(|e| (e.0, e.1)).unzip();
        let gs: Vec<f32> = list.iter().map(|e| e.3).collect();
        // One round trip with the activation on the device; two, with the activation here, on more than one GPU.
        situ_experts(&gus, &downs, &gs, x, cfg.situ_beta, cfg.situ_linear_beta).or_else(|| {
            let y = matvec_many_opt(&gus, x, 0)?;
            let a: Vec<f32> = y.chunks_exact(2 * nf).zip(&gs).flat_map(|(y, &s)| situ(y, s, cfg)).collect();
            matvec_many_opt(&downs, &a, nf)
        })
    }).flatten();
    match batched {
        Some(dy) => {
            for (e, dy) in list.iter().zip(dy.chunks_exact(nl)) {
                for (m, d) in mix.iter_mut().zip(dy) { *m += e.2 * d; }
            }
        }
        None => {
            let gus: Vec<Mat> = list.iter().map(|e| e.0).collect();
            let downs: Vec<Mat> = list.iter().map(|e| e.1).collect();
            let gs: Vec<f32> = list.iter().map(|e| e.3).collect();
            let gx: Vec<&[f32]> = vec![x; list.len()];
            if let Some(y) = matvec_many_cpu(&gus, &gx) {
                let a: Vec<f32> = y.chunks_exact(2 * nf).zip(&gs).flat_map(|(y, &s)| situ(y, s, cfg)).collect();
                let acts: Vec<&[f32]> = a.chunks_exact(nf).collect();
                if let Some(dy) = matvec_many_cpu(&downs, &acts) {
                    for (e, dy) in list.iter().zip(dy.chunks_exact(nl)) {
                        for (m, d) in mix.iter_mut().zip(dy) { *m += e.2 * d; }
                    }
                    return mix;
                }
            }
            let (mut y, mut dy) = (vec![0f32; 2 * nf], vec![0f32; nl]);
            for (gu, down, w, s) in list {
                gu.matvec(x, &mut y);
                down.matvec(&situ(&y, *s, cfg), &mut dy);
                for (m, d) in mix.iter_mut().zip(&dy) { *m += w * d; }
            }
        }
    }
    mix
}

impl Drop for Inkling2Model<'_> {
    fn drop(&mut self) {
        if std::env::var_os("STRATA_VK_PROF").is_some()
            && let Some(dm) = crate::deepseek::mat::dev::get()
            && let Ok(d) = dm.lock()
        {
            d.parts[0].be.dump_prof();
        }
    }
}

impl<'a> Inkling2Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        Self::new_with_ctx(g, 0)
    }

    /// Load the model with a context limit up to `cfg.ctx`.
    pub fn new_with_ctx(g: &'a Gguf, max_ctx: usize) -> Result<Self> {
        if std::env::var_os("STRATA_DS_GPU_FRACTION").is_none() {
            unsafe { std::env::set_var("STRATA_DS_GPU_FRACTION", "0.6,0.9"); }
        }
        let cfg = Inkling2Config::from_gguf(g)?;
        crate::detail!("inkling2: {} layers (core {}..{} x{}), n_embd {}, n_head {} @ head_dim {}, n_head_kv {}, n_expert {}, used {}, n_ff_exp {}, n_conv {}, window {}",
            cfg.n_layer, cfg.loop_start, cfg.loop_end, cfg.loop_count, cfg.n_embd, cfg.n_head, cfg.head_dim,
            cfg.n_head_kv, cfg.n_expert, cfg.n_used, cfg.n_ff_exp, cfg.n_conv, cfg.n_swa);
        let has = |n: &str| g.tensors.contains_key(n);
        let mut layers = vec![];
        for il in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let m = |s: &str| Mat::load(g, &p(s));
            let v = |s: &str| f32s(g, &p(s));
            let swa = cfg.swa[il];
            layers.push(Layer {
                swa,
                res_query: if has(&p("attn_res_query.weight")) { Some(v("attn_res_query.weight")?) } else { None },
                norms: if swa {
                    vec![v("attn_norm.weight")?]
                } else {
                    vec![v("attn_q_inp_norm.weight")?, v("attn_k_inp_norm.weight")?, v("attn_v_inp_norm.weight")?]
                },
                wq: m("attn_q.weight")?,
                wk: m("attn_k.weight")?,
                wv: m("attn_v.weight")?,
                wo: m("attn_output.weight")?,
                gate: m("attn_gate.weight")?,
                // Few rows: `Mat` would take the f32 reference dots on the CPU, which cost more than all of Q's
                // integer dots. `cpu` selects the integer dots; with a VRAM copy the flag changes nothing.
                rel: Mat { cpu: true, ..m("attn_rel.weight")? },
                sink: Mat { cpu: true, ..m("attn_sink_proj.weight")? },
                conv_proj: if swa { None } else { Some([m("attn_k_conv_proj.weight")?, m("attn_v_conv_proj.weight")?]) },
                q_clip: v("attn_q_clip.weight")?,
                rel_bias: {
                    let (b, nr, ext) = (v("attn_rel_bias.weight")?, cfg.n_rel, cfg.rel_extent);
                    ensure!(b.len() == nr * ext, "attn_rel_bias: {} values for {ext} distances of {nr}", b.len());
                    (0..nr * ext).map(|i| b[(ext - 1 - i % ext) * nr + i / ext]).collect()
                },
                rel_clip: v("attn_rel_clip.weight")?,
                convs: [v("attn_k_conv.weight")?, v("attn_v_conv.weight")?, v("attn_post_conv.weight")?, v("ffn_post_conv.weight")?],
                ffn_query: v("ffn_res_query.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                gate_inp: v("ffn_gate_inp.weight")?,
                bias: if has(&p("exp_probs_b.bias")) { v("exp_probs_b.bias")? } else { vec![0.0; cfg.n_expert] },
                gate_up: m("ffn_gate_up_exps.weight")?,
                down: m("ffn_down_exps.weight")?,
                gu_scale: if has(&p("ffn_gate_up_exps.scale")) { v("ffn_gate_up_exps.scale")? } else { vec![1.0; cfg.n_expert] },
                down_scale: if has(&p("ffn_down_exps.scale")) { v("ffn_down_exps.scale")? } else { vec![1.0; cfg.n_expert] },
            });
        }
        let mut loops = vec![];
        // The `inkling2` layout: the message queries of all core layers are two tensors, (Q, FFN) and (K, V) per layer.
        let runs = has("loop_res_query.weight");
        let pairs = if runs { Some([f32s(g, "loop_res_query.weight")?, f32s(g, "loop_kv_res_query.weight")?]) } else { None };
        for il in cfg.loop_start..cfg.loop_end {
            let v = |s: &str| f32s(g, &format!("blk.{il}.loop_{s}.weight"));
            let ctrl = |kind: &str| [("q", "attn"), ("k", "k"), ("v", "v"), ("ffn", "mlp")].iter().map(|(c, r)| {
                let mut w = v(&if runs { format!("{r}_{kind}") } else { format!("{c}_ctrl_{kind}") })?;
                if kind != "down" {
                    let (n, rank) = (cfg.n_embd, w.len() / cfg.n_embd);
                    w = (0..w.len()).map(|i| w[i % n * rank + i / n]).collect();
                }
                let mut h = vec![f16::ZERO; w.len()];
                h.convert_from_f32_slice(&w);
                Ok(h)
            }).collect::<Result<Vec<_>>>();
            let msg_query = match &pairs {
                Some([qf, kv]) => {
                    let (n, at) = (cfg.n_embd, 2 * (il - cfg.loop_start) * cfg.n_embd);
                    ensure!(qf.len() >= at + 2 * n && kv.len() >= at + 2 * n, "loop_res_query: too few rows for the core layers");
                    [&qf[at..at + n], &kv[at..at + n], &kv[at + n..at + 2 * n], &qf[at + n..at + 2 * n]].concat()
                }
                None => v("msg_query")?,
            };
            loops.push(Loop { msg_query, down: ctrl("down")?, gain: ctrl("gain")?, forget: ctrl("forget")? });
        }
        let ctx_cap = if max_ctx == 0 { cfg.n_ctx } else { max_ctx.clamp(1, cfg.n_ctx) };
        let mut m = Self {
            max_ctx: ctx_cap,
            tok_embd: host_mat(g, "token_embd.weight")?,
            tok_norm: f32s(g, "token_embd_norm.weight")?,
            layers,
            loops,
            out_query: f32s(g, "output_res_query.weight")?,
            out_norm: f32s(g, "output_norm.weight")?,
            output: Mat::load(g, "output.weight")?,
            slots: (0..cfg.n_slot()).map(|_| Slot::default()).collect(),
            cpu_share: std::cell::Cell::new(0.5),
            chunk_share: std::cell::Cell::new(0.3),
            split: Default::default(),
            split_cost: Default::default(),
            toks: vec![],
            trace: std::env::var_os("STRATA_DS_TRACE").is_some(),
            prof: Default::default(),
            device: None,
            no_device: false,
            pins: Default::default(),
            ngram: None,
            dspark: None,
            spec_draft_max: 3,
            drafts: (0, 0),
            ds_gate: DraftGate::default(),
            ds_streak: 2,
            cfg,
        };
        if !m.trace && std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_none() {
            m.device = device::Device::new(&m).map(Box::new);
            m.no_device = m.device.is_none();
        }
        Ok(m)
    }

    /// Page-locks the experts of `layers` in the mapped file, so a prompt chunk's staging copies are DMAs from there
    /// instead of a host copy through the pinned ring. Not in `Pool`: a rebuild makes a new pool of the same layers
    /// while the device is locked, and `HostPins` takes that lock.
    fn pin_experts(&self, layers: &[usize]) {
        let t0 = std::time::Instant::now();
        let experts: Vec<&'a [u8]> = layers.iter().flat_map(|&ip| [self.layers[ip].gate_up.data, self.layers[ip].down.data]).collect();
        let (pins, r) = HostPins::register(&experts);
        if let Err(e) = r { eprintln!("inkling2: pinning the experts failed ({e:#}); staging copies go through the ring"); }
        eprintln!("inkling2: pinned {:.2} GB of experts in {:.1} s", pins.bytes() as f64 / 1e9, t0.elapsed().as_secs_f64());
        let _ = self.pins.set(pins);
    }

    pub fn reset(&mut self) {
        for s in &mut self.slots { *s = Slot::default(); }
        self.toks.clear();
        if let Some(d) = &mut self.device { d.forget(); }
        if let Some(ng) = &mut self.ngram { ng.reset(); }
        if let Some(ds) = &mut self.dspark { ds.reset(); }
        self.ds_gate = DraftGate::default();
        self.ds_streak = 2;
    }

    /// Layers whose experts all sit on a card as one slab (`bench` counts them as resident; the expert cache never sees them).
    pub fn slab_layers(&self) -> usize {
        self.device.as_ref().map_or(0, |d| d.slab_layers())
    }

    pub fn has_spec(&self) -> bool {
        self.ngram.as_ref().is_some_and(|ng| ng.cfg.is_enabled()) || self.dspark.is_some()
    }

    /// Look up `tok` in `tok_embd`, writing the row to `out` (`[n_embd]`) with no norm.
    pub fn embed_raw(&self, tok: u32, out: &mut [f32]) {
        assert!((tok as usize) < self.tok_embd.rows, "token {tok} is outside the vocabulary");
        self.tok_embd.row_into(tok as usize, out);
    }

    /// Look up `tok` in `tok_embd` and RMS-normalize with `tok_norm` (`cfg.eps`), writing `out` (`[n_embd]`).
    pub fn embed_normed(&self, tok: u32, out: &mut [f32]) {
        assert!((tok as usize) < self.tok_embd.rows, "token {tok} is outside the vocabulary");
        let mut emb = vec![0.0f32; self.cfg.n_embd];
        self.tok_embd.row_into(tok as usize, &mut emb);
        rms_norm_w(&emb, &self.tok_norm, self.cfg.eps, out);
    }

    /// Project `nt` hidden states (`[nt, n_embd]`) through the target LM head on GPU, keeping the logits on device.
    pub(super) fn lm_head_batch_gpu(&mut self, h_rows: &[f32], nt: usize) -> bool {
        if let Some(mut d) = self.device.take() {
            let ok = d.lm_head_batch_gpu(self, h_rows, nt).is_ok();
            self.device = Some(d);
            return ok;
        }
        false
    }

    /// Add `w2 @ latent + bias` onto `pf.logits_buf[step]` on GPU and return the argmax token ID.
    pub(super) fn markov_w2_argmax_gpu(
        &self, w2: &crate::backend::GpuTensor, bias_addr: u64, bias_len: usize, latent: &[f32], step: usize,
    ) -> Option<u32> {
        self.device.as_ref()?.markov_w2_argmax_gpu(self, w2, bias_addr, bias_len, latent, step).ok()
    }

    pub(super) fn output_rows(&self) -> usize { self.output.rows }

    /// Project `nt` hidden states (`[nt, n_embd]`) through the target LM head on CPU only.
    pub(super) fn lm_head_batch_cpu(&self, h_rows: &[f32], nt: usize) -> Vec<f32> {
        let rows: Vec<&[f32]> = h_rows.chunks_exact(self.cfg.n_embd).take(nt).collect();
        let raw = matvec_rows(&self.output, &rows);
        if self.output.rows == self.cfg.n_vocab {
            return raw;
        }
        let mut out = Vec::with_capacity(nt * self.cfg.n_vocab);
        for row in raw.chunks_exact(self.output.rows) {
            out.extend_from_slice(&row[..self.cfg.n_vocab]);
        }
        out
    }

    /// Project a single hidden state `h` (`[n_embd]`) through the target LM head (`output.weight`) and return the
    /// greedy argmax token ID (`0..cfg.n_vocab`) of the logits before the softcap. For drafts.
    pub fn lm_head_argmax(&self, h: &[f32]) -> u32 {
        if let Some(d) = &self.device
            && let Ok(id) = d.lm_head_argmax(self, h)
        {
            return id;
        }
        let mut logits = vec![0.0f32; self.output.rows];
        self.output.matvec(h, &mut logits);
        logits.truncate(self.cfg.n_vocab);
        crate::ops::argmax(&logits) as u32
    }

    /// Add the time since `t` to part `i` of the profile; returns the time now.
    fn lap(&self, i: usize, t: std::time::Instant) -> std::time::Instant {
        self.prof[i].set(self.prof[i].get() + t.elapsed().as_secs_f64());
        std::time::Instant::now()
    }

    fn tr(&self, name: &str, il: usize, v: &[f32]) {
        if let Ok(dir) = std::env::var("STRATA_DS_DUMP").or_else(|_| std::env::var("STRATA_DUMP")) {
            use std::io::Write;
            let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/{name}-{il}.f32")).unwrap().write_all(&bytes).unwrap();
        }
        if self.trace {
            let n = v.len();
            let f = |i: usize| format!("{:12.4}", v[i]);
            eprintln!("TRACE {name}-{il} [{} {} {} ... {} {} {}] sum={:.6}", f(0), f(1), f(2), f(n - 3), f(n - 2), f(n - 1), v.iter().sum::<f32>());
        }
    }

    /// Attention of a chunk of tokens (the first at `pos`) in `slot` with the weights of layer `ip`. `ins` are the
    /// normed inputs of each token: one shared, or one each for Q, K and V.
    fn attention(&self, ip: usize, slot: &mut Slot, ins: &[Vec<Vec<f32>>], pos: usize) -> Vec<Vec<f32>> {
        let (cfg, l, nt) = (&self.cfg, &self.layers[ip], ins.len());
        let (hd, nh, nkv, nr, nc) = (cfg.head_dim, cfg.n_head, cfg.n_head_kv, cfg.n_rel, cfg.n_conv);
        let kw = hd * nkv;
        // Q, the relative-position code, the sink and the output gate read the Q input, K and V (and their tap
        // projections) their own. One token: every projection in one round trip. A chunk: one GEMM per matrix.
        let t = std::time::Instant::now();
        let mut ms = vec![(l.wq, 0), (l.rel, 0), (l.sink, 0), (l.gate, 0), (l.wk, 1), (l.wv, 2)];
        if let Some([kp, vp]) = l.conv_proj { ms.extend([(kp, 1), (vp, 2)]); }
        let inp = |t: usize, j: usize| &ins[t][j.min(ins[t].len() - 1)][..];
        let ys = if nt == 1 {
            let mats: Vec<Mat> = ms.iter().map(|m| m.0).collect();
            if ins[0].len() == 1 {
                matvec_many(&mats, inp(0, 0), 0)
            } else {
                matvec_many(&mats, &ms.iter().flat_map(|m| inp(0, m.1).iter().copied()).collect::<Vec<_>>(), cfg.n_embd)
            }
        } else {
            // The inputs go up once: one set when the three are the same.
            let sets = ins[0].len().min(3);
            let mut x = Vec::with_capacity(sets * nt * cfg.n_embd);
            for j in 0..sets { for t in 0..nt { x.extend_from_slice(inp(t, j)); } }
            matvec_rows_sets(&ms.iter().map(|&(m, j)| (m, j.min(sets - 1))).collect::<Vec<_>>(), &x, nt)
        };
        // Matrix after matrix, each a row a token.
        let at: Vec<usize> = ms.iter().scan(0, |a, m| { *a += nt * m.0.rows; Some(*a - nt * m.0.rows) }).collect();
        let row = |m: usize, t: usize| { let w = ms[m].0.rows; &ys[at[m] + t * w..at[m] + (t + 1) * w] };
        let t0 = self.lap(1, t);
        // A sliding-window layer sees the last `n_swa` positions; drop the older rows now and then.
        slot.k.resize(nkv, vec![]);
        slot.v.resize(nkv, vec![]);
        if l.swa && slot.k[0].len() >= 2 * cfg.n_swa * hd {
            let cut = slot.k[0].len() - cfg.n_swa * hd;
            for h in slot.k.iter_mut().chain(&mut slot.v) { h.drain(..cut); }
        }
        let base = slot.k[0].len() / hd;
        let mut half = vec![f16::ZERO; kw];
        let (mut qs, mut rs) = (Vec::with_capacity(nt * nh * hd), Vec::with_capacity(nt * nh * nr));
        let rows_of = |m: usize| -> Vec<&[f32]> { (0..nt).map(|t| row(m, t)).collect() };
        let taps = l.conv_proj.map(|_| (rows_of(6), rows_of(7)));
        let ks = convolve_rows(&rows_of(4), &l.convs[0], taps.as_ref().map(|t| &t.0[..]), &mut slot.hist[0], nc);
        let vs = convolve_rows(&rows_of(5), &l.convs[1], taps.as_ref().map(|t| &t.1[..]), &mut slot.hist[1], nc);
        let prep: Vec<[Vec<f32>; 4]> = ks.into_par_iter().zip(vs).enumerate().map(|(t, (mut k, mut v))| {
            let (mut q, mut r) = (row(0, t).to_vec(), row(1, t).to_vec());
            clip(&mut q, Some(&l.q_clip), cfg.qk_clip, hd);
            clip(&mut k, None, cfg.qk_clip, hd);
            for h in v.chunks_exact_mut(hd) {
                let t = h.to_vec();
                rms_norm(&t, cfg.eps, h);
            }
            clip(&mut r, Some(&l.rel_clip), cfg.rel_clip, nr);
            if !l.swa {
                // Log-scaled positions sharpen the full-attention layers in a long context.
                let tau = 1.0 + cfg.log_alpha * ((pos + t + 1) as f32 / cfg.log_floor).max(1.0).ln();
                for x in q.iter_mut().chain(r.iter_mut()) { *x *= tau; }
            }
            [q, r, k, v]
        }).collect();
        for [q, r, k, v] in &prep {
            if nt == 1 {
                self.tr("Qcur", ip, q);
                self.tr("Kcur", ip, k);
                self.tr("Vcur", ip, v);
            }
            qs.extend_from_slice(q);
            rs.extend_from_slice(r);
            for (rows, x) in [(&mut slot.k, k), (&mut slot.v, v)] {
                half.convert_from_f32_slice(x);
                for (rows, h) in rows.iter_mut().zip(half.chunks_exact(hd)) { rows.extend_from_slice(h); }
            }
        }
        let (scale, group) = (1.0 / (hd as f32).sqrt(), nh / nkv);
        let (keys, vals) = (&slot.k, &slot.v);
        let mut out = vec![0f32; nt * nh * hd];
        // One task per key head: the query heads that share it read its rows once.
        let head = |(i, o): (usize, &mut [f32])| {
            let (t, kh) = (i / nkv, i % nkv);
            // Token t sees the rows up to its own.
            let rows = base + t + 1;
            let first = if l.swa { rows.saturating_sub(cfg.n_swa) } else { 0 };
            let (keys, vals, n) = (&keys[kh], &vals[kh], rows - first);
            // Logit of a row at distance d: q.k/sqrt(width) + bias[d].r - sink. Rows past the bias table have no
            // bias. The sink is one more logit of zero that takes probability mass and has no value.
            let mut sc = vec![0f32; group * n];
            let (h0, ext) = (t * nh + kh * group, cfg.rel_extent);
            // The bias of the last `m` rows, a channel at a time: a dot per row costs as much as the row's q.k.
            let m = n.min(ext);
            for (j, sc) in sc.chunks_exact_mut(n).enumerate() {
                sc.fill(-row(2, t)[kh * group + j]);
                for (c, &r) in rs[(h0 + j) * nr..(h0 + j + 1) * nr].iter().enumerate() {
                    for (s, b) in sc[n - m..].iter_mut().zip(&l.rel_bias[(c + 1) * ext - m..(c + 1) * ext]) { *s += r * b; }
                }
            }
            dots_h(&mut sc, scale, &keys[first * hd..rows * hd], &qs[h0 * hd..(h0 + group) * hd], n);
            for sc in sc.chunks_exact_mut(n) {
                let mx = sc.iter().cloned().fold(0f32, f32::max);
                let mut z = (-mx).exp();
                // Two loops: the running sum keeps the first from vector code.
                for s in sc.iter_mut() { *s = exp(*s - mx); }
                for s in sc.iter() { z += *s; }
                for s in sc.iter_mut() { *s /= z; }
            }
            mix_h(o, &sc, &vals[first * hd..rows * hd], n);
        };
        out.par_chunks_mut(group * hd).enumerate().for_each(head);
        for (t, o) in out.chunks_exact_mut(nh * hd).enumerate() {
            for (o, g) in o.iter_mut().zip(row(3, t)) { *o *= sigmoid(*g); }
        }
        let t0 = self.lap(2, t0);
        let proj = if nt == 1 {
            let mut proj = vec![0f32; l.wo.rows];
            l.wo.matvec(&out, &mut proj);
            proj
        } else {
            matvec_rows(&l.wo, &out.chunks_exact(nh * hd).collect::<Vec<_>>())
        };
        self.lap(3, t0);
        convolve_rows(&proj.chunks_exact(l.wo.rows).collect::<Vec<_>>(), &l.convs[2], None, &mut slot.hist[2], nc)
    }

    /// The CPU's share of a layer's VRAM-cache misses, and whether it is fixed (no GPU, or set by the user).
    fn share(&self, share: &std::cell::Cell<f32>) -> (f32, bool) {
        static FIXED: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let fixed = *FIXED.get_or_init(|| {
            let share = std::env::var("STRATA_DS_CPU_SHARE").ok().and_then(|v| v.parse().ok());
            share.or(std::env::var_os("STRATA_FIXED_EXPERTS").map(|_| 0.0))
        });
        if crate::deepseek::mat::dev_info().is_none() { return (1.0, true); }
        // A single token (and a draft check) gives every miss to the CPU by default: staging an expert costs an
        // allocation, copies and a wait a layer run, which the balance does not see as a fixed cost. That is also the
        // placement that made the output repeatable on main: the share never moves, so a hit and a miss compute the
        // same way on every run. `STRATA_DS_STAGE=1` opts into the timed split (one token's misses split between the
        // CPU and staged copies, `stage_count`), which is faster on some cards but lets the route depend on timings.
        let fixed = fixed.or(std::ptr::eq(share, &self.cpu_share).then_some(1.0));
        (fixed.unwrap_or(share.get()).clamp(0.0, 1.0), fixed.is_some())
    }

    /// Whether a token's misses split between the CPU and staged copies by measured times (`STRATA_DS_STAGE=1`).
    /// Off by default: the split then follows `share()`, so the output is the same on every run.
    fn stage_split(&self) -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("STRATA_DS_STAGE").is_some())
    }

    /// The routed experts of one token in layer `ip`: those of the GPU as `(gate_up, expert, weight)`, those of the
    /// CPU as `(gate_up, down, weight, gate_up scale)`, and whether the CPU share follows the two times.
    #[allow(clippy::type_complexity)]
    fn plan(&self, ip: usize, x: &[f32]) -> (Vec<(Mat<'a>, usize, f32)>, Vec<(Mat<'a>, Mat<'a>, f32, f32)>, bool) {
        let (cfg, l) = (&self.cfg, &self.layers[ip]);
        let ne = cfg.n_expert;
        let t = std::time::Instant::now();
        let sel = route(l, x, cfg);
        if std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
            for &(e, _) in &sel {
                for m in [&l.gate_up, &l.down] { m.prefetch_expert(e, ne); }
            }
        }
        // Experts resident in VRAM run on the GPU. Of the others, the CPU computes some from the mapped file while the
        // GPU uploads and runs the rest, both at once (`stage_count` picks how many). `STRATA_DS_CPU_SHARE` fixes the
        // share; 0 (also `--fixed-experts`) runs every expert on the GPU: the same numerics on every run.
        self.lap(4, t);
        let (share, fixed) = self.share(&self.cpu_share);
        let mut gus: Vec<Mat> = sel.iter().map(|s| l.gate_up.expert_opt_in(s.0, ne, share == 0.0, &l.gate_up, l.down.data.len())).collect();
        if !fixed && let Some(d) = crate::deepseek::mat::dev::get() {
            // An expert runs on the GPU when both its matrices are in VRAM. The most used of the others may take the
            // slots of a less used one (`Dev::admit`): the cache follows what this text routes to.
            let mut d = d.lock().unwrap();
            let mat = |m: &Mat<'a>| (m.data, m.ty, m.rows, m.cols, m.scale);
            let mut miss = vec![];
            for (gu, &(e, _)) in gus.iter_mut().zip(&sel) {
                let dn = l.down.expert_host(e, ne);
                if gu.gpu.is_some() && d.resident(dn.data) { continue; }
                gu.gpu = None;
                miss.push((e, [mat(&l.gate_up.expert_host(e, ne)), mat(&dn)]));
            }
            let cands: Vec<_> = miss.iter().map(|m| m.1).collect();
            if let Some(i) = d.admit(&cands) {
                let e = miss[i].0;
                let j = sel.iter().position(|s| s.0 == e).unwrap();
                gus[j] = l.gate_up.expert_host(e, ne);
                gus[j].gpu = d.ex.get(&(gus[j].data.as_ptr() as usize)).map(|&p| d.exs[p].0);
                ADMITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        let n_miss = gus.iter().filter(|m| m.gpu.is_none()).count();
        // No staged copies unless `share()` said so (`--fixed-experts`' 0.0) or `STRATA_DS_STAGE=1` asked for the timed
        // split: with the share fixed at 1.0 every miss goes to the CPU, as on main, and the output repeats run to run.
        let n_stage = if fixed { n_miss - (share * n_miss as f32).round() as usize }
            else if self.stage_split() { self.stage_count(n_miss) } else { 0 };
        let mut left = n_miss - n_stage;
        self.split.set((left, n_stage));
        let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
        for (gu, &(e, w)) in gus.into_iter().zip(&sel) {
            if gu.gpu.is_none() && left > 0 {
                left -= 1;
                on_cpu.push((gu, l.down.expert_host(e, ne), w, l.gu_scale[e]));
            } else {
                on_gpu.push((gu, e, w));
            }
        }
        {
            use std::sync::atomic::Ordering::Relaxed;
            let b = |m: &Mat| m.data.len() as u64;
            HYB[0].fetch_add(on_cpu.iter().map(|e| b(&e.0) + b(&e.1)).sum(), Relaxed);
            HYB[1].fetch_add(on_cpu.len() as u64, Relaxed);
            HYB[2].fetch_add(on_gpu.iter().filter(|e| e.0.gpu.is_none()).count() as u64, Relaxed);
            HYB[3].fetch_add(on_gpu.len() as u64, Relaxed);
        }
        (on_gpu, on_cpu, !fixed && n_stage > 0)
    }

    /// How many of a token's `n_miss` routed experts outside VRAM the GPU copies up for this use; the CPU computes
    /// the rest from the mapped file. The two run at once, so the split is the one whose slower side is fastest, from
    /// the measured time of one expert on each side. A layer has a handful of misses, and one copy can cost more than
    /// the CPU takes for all of them (PCIe 3.0 against dual-channel DDR4, an 8.5 MB Q8_0 expert: 2.5 ms against
    /// 0.25 ms): then nothing is copied. The copy cost is measured on first use and again every 512 plans.
    fn stage_count(&self, n_miss: usize) -> usize {
        if n_miss == 0 { return 0; }
        let [cpu, up, since] = self.split_cost.get();
        if up == 0.0 || since >= 512.0 {
            self.split_cost.set([cpu, up, 0.0]);
            return 1;
        }
        self.split_cost.set([cpu, up, since + 1.0]);
        let t = |s: usize| ((n_miss - s) as f32 * cpu).max(s as f32 * up);
        (0..=n_miss).min_by(|&a, &b| t(a).total_cmp(&t(b))).unwrap()
    }

    /// The times of the two sides of the last `plan` of one token: the per-expert costs `stage_count` splits by.
    /// `staged`: the GPU side copied experts up and waited for its queue, so `tg` is their cost.
    fn balance_split(&self, staged: bool, tg: f32, tc: f32) {
        self.prof[5].set(self.prof[5].get() + tg as f64);
        self.prof[6].set(self.prof[6].get() + tc as f64);
        let ((n_cpu, n_stage), [mut cpu, mut up, since]) = (self.split.get(), self.split_cost.get());
        let ema = |old: f32, new: f32| if old == 0.0 { new } else { 0.8 * old + 0.2 * new };
        if n_cpu > 0 { cpu = ema(cpu, tc / n_cpu as f32); }
        if staged && n_stage > 0 { up = ema(up, tg / n_stage as f32); }
        self.split_cost.set([cpu, up, since]);
    }

    /// The GPU's experts of `plan` with both matrices in VRAM: in a cache slot, or copied up for this use.
    fn resident(l: &Layer<'a>, ne: usize, on_gpu: &[(Mat<'a>, usize, f32)]) -> Vec<(Mat<'a>, Mat<'a>, f32, f32)> {
        let on = |m: &Mat<'a>, e: usize| { let x = m.expert_opt_in(e, ne, true, &l.gate_up, l.down.data.len()); if x.gpu.is_some() { x } else { x.staged() } };
        on_gpu.iter().map(|&(gu, e, w)| (if gu.gpu.is_some() { gu } else { on(&l.gate_up, e) }, on(&l.down, e), w, l.gu_scale[e])).collect()
    }

    /// The experts `plan` gave to the GPU, on the host: for a card with no room left to stage a routed weight.
    pub(super) fn experts_host(&self, ip: usize, on_gpu: &[(Mat<'a>, usize, f32)], x: &[f32]) -> Vec<f32> {
        let (l, ne) = (&self.layers[ip], self.cfg.n_expert);
        let list: Vec<_> = on_gpu.iter().map(|&(_, e, w)| (l.gate_up.expert_host(e, ne), l.down.expert_host(e, ne), w, l.gu_scale[e])).collect();
        run_experts(&list, x, &self.cfg)
    }

    /// MoE of one token with the weights of layer `ip`.
    fn ffn(&self, ip: usize, x: &[f32]) -> Vec<f32> {
        let (cfg, l) = (&self.cfg, &self.layers[ip]);
        let ne = cfg.n_expert;
        let (on_gpu, on_cpu, adapt) = self.plan(ip, x);
        let gpu_side = || {
            let t = std::time::Instant::now();
            (run_experts(&Self::resident(l, ne, &on_gpu), x, cfg), t.elapsed().as_secs_f32())
        };
        let cpu_side = || {
            let t = std::time::Instant::now();
            (run_experts(&on_cpu, x, cfg), t.elapsed().as_secs_f32())
        };
        let ((a, tg), (b, tc)) = rayon::join(gpu_side, cpu_side);
        self.balance_split(adapt, tg, tc);
        a.iter().zip(&b).map(|(a, b)| a + b).collect()
    }

    /// MoE of a chunk of tokens: each routed expert runs once, on all the tokens that picked it (see
    /// `hy4::forward`). The split of the VRAM-cache misses between the GPU and the CPU is that of `ffn`.
    fn ffn_batch(&self, ip: usize, xs: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let (cfg, l) = (&self.cfg, &self.layers[ip]);
        let (ne, nf, nl) = (cfg.n_expert, cfg.n_ff_exp, cfg.n_embd);
        let t = std::time::Instant::now();
        let sels: Vec<Vec<(usize, f32)>> = xs.par_iter().map(|x| route(l, x, cfg)).collect();
        // Per expert: the (token, rank in the token's selection) pairs that use it.
        let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
        for (t, sel) in sels.iter().enumerate() {
            for (k, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, k)); }
        }
        if std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
            for &e in by_e.keys() {
                for m in [&l.gate_up, &l.down] { m.prefetch_expert(e, ne); }
            }
        }
        self.lap(4, t);
        // A draft check is a few rows with nearly no shared experts, so it splits like single tokens and leaves the
        // split of the prefill chunks alone.
        let cell = if xs.len() <= device::VERIFY_MAX { &self.cpu_share } else { &self.chunk_share };
        let (share, fixed) = self.share(cell);
        let on = |m: &Mat<'a>, e: usize| { let x = m.expert_opt_in(e, ne, share == 0.0, &l.gate_up, l.down.data.len()); if x.gpu.is_some() { x } else { x.staged() } };
        let gus: Vec<(usize, Mat)> = by_e.keys().map(|&e| (e, l.gate_up.expert_opt_in(e, ne, share == 0.0, &l.gate_up, l.down.data.len()))).collect();
        let n_miss = gus.iter().filter(|g| g.1.gpu.is_none()).count();
        let mut left = (share * n_miss as f32).round() as usize;
        let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
        for (e, gu) in gus {
            if gu.gpu.is_none() && left > 0 {
                left -= 1;
                on_cpu.push((e, gu, l.down.expert_host(e, ne)));
            } else {
                on_gpu.push((e, if gu.gpu.is_some() { gu } else { gu.staged() }, on(&l.down, e)));
            }
        }
        let rows_of = |e: usize| -> Vec<&[f32]> { by_e[&e].iter().map(|&(t, _)| &xs[t][..]).collect() };
        let gpu_side = || {
            let t = std::time::Instant::now();
            // All the experts of the layer in one round trip, with a row a token up and down. Without room on the
            // device (or on more than one GPU): two round trips with a row a (token, expert) pair, the activation here.
            let (gus, downs): (Vec<Mat>, Vec<Mat>) = on_gpu.iter().map(|(_, gu, d)| (*gu, *d)).unzip();
            let pairs: Vec<Vec<(usize, usize, f32)>> = on_gpu.iter().map(|(e, ..)| by_e[e].iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
            let gs: Vec<f32> = on_gpu.iter().map(|(e, ..)| l.gu_scale[*e]).collect();
            if let Some(sum) = situ_chunk(&gus, &downs, &gs, &pairs, &xs.concat(), cfg.n_used, cfg.situ_beta, cfg.situ_linear_beta) {
                return ((Some(sum), vec![]), t.elapsed().as_secs_f32());
            }
            let mut x = Vec::with_capacity(on_gpu.iter().map(|(e, ..)| by_e[e].len()).sum::<usize>() * nl);
            for (e, ..) in &on_gpu {
                for &(t, _) in &by_e[e] { x.extend_from_slice(&xs[t]); }
            }
            let jobs = |down: bool| -> Vec<(Mat, usize)> { on_gpu.iter().map(|(e, gu, d)| (if down { *d } else { *gu }, by_e[e].len())).collect() };
            let rs: Vec<f32> = on_gpu.iter().flat_map(|(e, ..)| std::iter::repeat_n(l.gu_scale[*e], by_e[e].len())).collect();
            let a: Vec<f32> = matvec_rows_many(&jobs(false), &x).par_chunks_exact(2 * nf).zip(&rs).flat_map_iter(|(y, &s)| situ(y, s, cfg)).collect();
            let dy = matvec_rows_many(&jobs(true), &a);
            let mut at = 0;
            let out: Vec<(usize, Vec<f32>)> = on_gpu.iter().map(|(e, ..)| {
                at += by_e[e].len() * nl;
                (*e, dy[at - by_e[e].len() * nl..at].to_vec())
            }).collect();
            ((None, out), t.elapsed().as_secs_f32())
        };
        let cpu_side = || {
            let t = std::time::Instant::now();
            let out: Vec<(usize, Vec<f32>)> = on_cpu.par_iter().map(|(e, gu, d)| {
                let a: Vec<f32> = matvec_rows(gu, &rows_of(*e)).chunks_exact(2 * nf).flat_map(|y| situ(y, l.gu_scale[*e], cfg)).collect();
                (*e, matvec_rows(d, &a.chunks_exact(nf).collect::<Vec<_>>()))
            }).collect();
            (out, t.elapsed().as_secs_f32())
        };
        let (((sum, a), tg), (b, tc)) = rayon::join(gpu_side, cpu_side);
        // A layer with few misses says nothing of the split: the GPU side is then the experts it holds.
        self.balance(cell, !fixed && 2 * n_miss >= by_e.len(), tg, tc);
        // Each token sums its experts in its own selection order, as `ffn` does (after the sum made on the device).
        let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
        for (e, dy) in a.iter().chain(&b) {
            for (&(t, k), d) in by_e[e].iter().zip(dy.chunks_exact(nl)) { ds[t][k] = d; }
        }
        ds.par_iter().zip(&sels).enumerate().map(|(t, (ds, sel))| {
            let mut m = sum.as_ref().map_or_else(|| vec![0f32; nl], |s| s[t * nl..(t + 1) * nl].to_vec());
            for (d, &(_, w)) in ds.iter().zip(sel) {
                for (m, d) in m.iter_mut().zip(*d) { *m += w * d; }
            }
            m
        }).collect()
    }

    /// Count the two sides' times and move the CPU share toward the side that finished first.
    fn balance(&self, share: &std::cell::Cell<f32>, adapt: bool, tg: f32, tc: f32) {
        self.prof[5].set(self.prof[5].get() + tg as f64);
        self.prof[6].set(self.prof[6].get() + tc as f64);
        if adapt && tg + tc > 0.0 { share.set((share.get() + 0.1 * (tg - tc) / (tg + tc)).clamp(0.0, 1.0)); }
    }

    /// One layer run of a chunk of tokens (the first at `pos`): slot `il` (state) with the weights of layer `ip`.
    /// `cur`, `blocks` and `msgs` (the four cross-pass messages of a repeated core layer) have one entry a token.
    fn layer(&mut self, il: usize, ip: usize, cur: Vec<Vec<f32>>, blocks: &mut [Vec<Vec<f32>>], msgs: Option<&[Vec<f32>]>, pos: usize) -> Vec<Vec<f32>> {
        let mut slot = std::mem::take(&mut self.slots[il]);
        let (cfg, l, nt) = (&self.cfg, &self.layers[ip], cur.len());
        let n = cfg.n_embd;
        let lp = &self.loops[ip.clamp(cfg.loop_start, cfg.loop_end - 1) - cfg.loop_start];
        let t = std::time::Instant::now();
        let bl = &*blocks;
        // Attention inputs: a sliding-window layer mixes one, a full-attention layer one each for Q, K and V.
        let mut ins: Vec<Vec<Vec<f32>>> = (0..nt).into_par_iter().map(|t| match &l.res_query {
            Some(q) => mix(&bl[t], &cur[t], q).chunks_exact(n).map(|c| c.to_vec()).collect(),
            None => vec![cur[t].clone()],
        }).collect();
        if let Some(m) = msgs {
            // The messages make the Q, K and V inputs of a sliding-window layer differ.
            let mut o: Vec<Vec<Vec<f32>>> = (0..3usize).into_par_iter().map(|j| {
                control(&(0..nt).map(|t| (&ins[t][j.min(ins[t].len() - 1)][..], &m[t][j * n..(j + 1) * n])).collect::<Vec<_>>(), lp, j)
            }).collect();
            ins = (0..nt).map(|t| (0..3).map(|j| std::mem::take(&mut o[j][t])).collect()).collect();
        }
        let ins: Vec<Vec<Vec<f32>>> = ins.into_par_iter().map(|ins| {
            (0..ins.len().max(l.norms.len())).map(|j| {
                let mut o = vec![0f32; n];
                rms_norm_w(&ins[j.min(ins.len() - 1)], &l.norms[j.min(l.norms.len() - 1)], cfg.eps, &mut o);
                o
            }).collect()
        }).collect();
        self.lap(0, t);
        let mut x = self.attention(ip, &mut slot, &ins, pos);
        if nt == 1 { self.tr("attn_out", il, &x[0]); }
        // The first layer of each block starts a new residual stream; the earlier one joins the mixed blocks.
        for ((x, cur), blocks) in x.iter_mut().zip(cur).zip(blocks.iter_mut()) {
            if ip % cfg.block_size == 0 {
                blocks.push(cur);
            } else {
                for (x, c) in x.iter_mut().zip(&cur) { *x += c; }
            }
        }
        if nt == 1 { self.tr("ffn_inp", il, &x[0]); }
        let t = std::time::Instant::now();
        let bl = &*blocks;
        let mut h: Vec<Vec<f32>> = (0..nt).into_par_iter().map(|t| mix(&bl[t], &x[t], &l.ffn_query)).collect();
        if let Some(m) = msgs { h = control(&(0..nt).map(|t| (&h[t][..], &m[t][3 * n..])).collect::<Vec<_>>(), lp, 3); }
        let hn: Vec<Vec<f32>> = h.into_par_iter().map(|h| {
            let mut hn = vec![0f32; n];
            rms_norm_w(&h, &l.ffn_norm, cfg.eps, &mut hn);
            hn
        }).collect();
        self.lap(0, t);
        let ys = if nt == 1 { vec![self.ffn(ip, &hn[0])] } else { self.ffn_batch(ip, &hn) };
        let ys = convolve_rows(&ys.iter().map(|y| &y[..]).collect::<Vec<_>>(), &l.convs[3], None, &mut slot.hist[3], cfg.n_conv);
        for (x, y) in x.iter_mut().zip(&ys) {
            if nt == 1 { self.tr("ffn_out", il, y); }
            for (x, y) in x.iter_mut().zip(y) { *x += y; }
        }
        if nt == 1 { self.tr("l_out", il, &x[0]); }
        self.slots[il] = slot;
        x
    }

    /// Run one token. Returns the logits of the next one.
    fn step_with<T>(
        &mut self,
        tok: u32,
        on_dev: impl FnOnce(&mut device::Device, &Self) -> T,
        on_host: impl FnOnce(Vec<f32>) -> T,
    ) -> T {
        let (pos, t0) = (self.toks.len(), std::time::Instant::now());
        if self.device.is_none() && !self.no_device {
            self.device = device::Device::new(self).map(Box::new);
            self.no_device = self.device.is_none();
        }
        if let Some(mut d) = self.device.take() {
            match d.prepare(self, pos) {
                Ok(()) => {
                    let out = on_dev(&mut d, self);
                    self.device = Some(d);
                    self.toks.push(tok);
                    self.report(pos, 1, t0);
                    return out;
                }
                Err(e) => {
                    crate::say!("inkling2: no room in VRAM for the decode state ({e:#}); the tokens run as prompt chunks do");
                    d.to_host(&self.cfg, &self.layers, &mut self.slots, pos, self.max_ctx);
                    self.no_device = true;
                }
            }
        }
        on_host(self.run(&[tok], true))
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        if self.dspark.is_some() {
            return self.verify_one(tok);
        }
        let out = self.step_with(tok, |d, m| d.step(m, tok), |l| l);
        if let Some(ng) = &mut self.ngram { ng.accept(&[tok]); }
        out
    }

    pub fn step_argmax(&mut self, tok: u32) -> u32 {
        if self.dspark.is_some() {
            return self.verify_one_argmax(tok);
        }
        let out = self.step_with(tok, |d, m| d.step_argmax(m, tok), |l| crate::ops::argmax(&l) as u32);
        if let Some(ng) = &mut self.ngram { ng.accept(&[tok]); }
        out
    }

    fn verify_one(&mut self, tok: u32) -> Vec<f32> {
        let pos0 = self.toks.len();
        let (mut logits, feats) = self.verify_batch(&[tok], self.dspark.is_some());
        self.commit_batch(pos0, 1, 1, &[tok], feats.as_deref());
        logits.pop().unwrap_or_default()
    }

    fn verify_one_argmax(&mut self, tok: u32) -> u32 {
        let pos0 = self.toks.len();
        let (ids, feats) = self.verify_batch_argmax(&[tok], self.dspark.is_some());
        self.commit_batch(pos0, 1, 1, &[tok], feats.as_deref());
        ids.into_iter().next().unwrap_or(0)
    }

    fn dspark_gpu_ready(&mut self) -> bool {
        if let Some(ds) = &mut self.dspark {
            ds.ensure_gpu(self.max_ctx)
        } else {
            false
        }
    }

    fn verify_batch(&mut self, cand: &[u32], capture_dspark: bool) -> (Vec<Vec<f32>>, Option<Vec<f32>>) {
        let pos0 = self.toks.len();
        if self.device.is_none() && !self.no_device {
            self.device = device::Device::new(self).map(Box::new);
            self.no_device = self.device.is_none();
        }
        let download_dspark = capture_dspark && !self.dspark_gpu_ready();
        if let Some(mut d) = self.device.take() {
            match d.prepare(self, pos0 + cand.len() - 1) {
                Ok(()) => match d.verify_forward(self, cand, capture_dspark, download_dspark) {
                    Ok(res) => {
                        self.device = Some(d);
                        return res;
                    }
                    Err(e) => {
                        crate::say!("inkling2: GPU verify failed ({e:#}); falling back to host");
                        d.to_host(&self.cfg, &self.layers, &mut self.slots, pos0, self.max_ctx);
                        self.no_device = true;
                    }
                },
                Err(e) => {
                    crate::say!("inkling2: no room in VRAM for verify ({e:#}); falling back to host");
                    d.to_host(&self.cfg, &self.layers, &mut self.slots, pos0, self.max_ctx);
                    self.no_device = true;
                }
            }
        }
        self.host_verify_forward(cand, capture_dspark)
    }

    fn verify_batch_argmax(&mut self, cand: &[u32], capture_dspark: bool) -> (Vec<u32>, Option<Vec<f32>>) {
        let pos0 = self.toks.len();
        if self.device.is_none() && !self.no_device {
            self.device = device::Device::new(self).map(Box::new);
            self.no_device = self.device.is_none();
        }
        let download_dspark = capture_dspark && !self.dspark_gpu_ready();
        if let Some(mut d) = self.device.take() {
            match d.prepare(self, pos0 + cand.len() - 1) {
                Ok(()) => match d.verify_forward_argmax(self, cand, capture_dspark, download_dspark) {
                    Ok(res) => {
                        self.device = Some(d);
                        return res;
                    }
                    Err(e) => {
                        crate::say!("inkling2: GPU verify_argmax failed ({e:#}); falling back to host");
                        d.to_host(&self.cfg, &self.layers, &mut self.slots, pos0, self.max_ctx);
                        self.no_device = true;
                    }
                },
                Err(e) => {
                    crate::say!("inkling2: no room in VRAM for verify ({e:#}); falling back to host");
                    d.to_host(&self.cfg, &self.layers, &mut self.slots, pos0, self.max_ctx);
                    self.no_device = true;
                }
            }
        }
        let (logits, feats) = self.host_verify_forward(cand, capture_dspark);
        let ids = logits.iter().map(|l| crate::ops::argmax(l) as u32).collect();
        (ids, feats)
    }

    fn commit_batch(&mut self, pos0: usize, keep: usize, nt: usize, cand: &[u32], feats: Option<&[f32]>) {
        let dspark_addr = self.device.as_ref().and_then(|d| d.dspark_buf_addr());
        if let Some(d) = &self.device {
            d.commit_verify(self, pos0, keep, nt).expect("inkling2 commit_verify");
            self.toks.extend_from_slice(&cand[..keep]);
        }
        if let Some(ng) = &mut self.ngram {
            ng.accept(&cand[..keep]);
        }
        let max_ctx = self.max_ctx;
        if let Some(ds) = &mut self.dspark {
            if let Some(f) = feats {
                ds.inject_subset(pos0, keep, nt, f);
            } else if ds.gpu_active() && let Some(addr) = dspark_addr {
                ds.inject_subset_gpu(pos0, keep, nt, addr, max_ctx).expect("inkling2 dspark inject_subset_gpu");
            }
        }
    }

    /// Drafts for the next verify, and whether DSpark made them (its acceptance then steers `ds_gate`).
    fn propose_drafts(&mut self, anchor_tok: u32, max_draft: usize, eos: &[u32]) -> (Vec<u32>, bool) {
        // Drafts are verified in one batch on the GPU; without a device there is nothing to gain from them.
        if self.device.is_none() && self.no_device { return (Vec::new(), false); }
        let cap_ng = max_draft.min(device::VERIFY_MAX - 1);
        let cap_ds = max_draft.min(self.spec_draft_max).min(device::VERIFY_MAX - 1);
        let mut draft = Vec::new();
        if cap_ng > 0 && let Some(ng) = &mut self.ngram && ng.cfg.is_enabled() {
            draft = ng.draft(anchor_tok, cap_ng);
        }
        let ds = draft.is_empty() && cap_ds > 0 && self.dspark.is_some();
        if ds {
            let gate_mode: u32 = std::env::var("STRATA_DS_GATE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let n = match gate_mode {
                0 => cap_ds,
                2 | 3 => self.ds_streak.clamp(2.min(cap_ds), cap_ds),
                _ => self.ds_gate.take(cap_ds),
            };
            if n > 0 {
                let pos0 = self.toks.len();
                let mut dspark = self.dspark.take().unwrap();
                let gpu_ok = dspark.ensure_gpu(self.max_ctx);
                if gpu_ok && let Some(mut dev) = self.device.take() {
                    let args = dev.dspark_gpu_args(self, n);
                    self.device = Some(dev);
                    match args.and_then(|(la, og, vr)| dspark.draft_gpu(self, anchor_tok, pos0, n, la, og, vr)) {
                        Ok(d) => draft = d,
                        Err(e) => {
                            crate::say!("inkling2: GPU DSpark draft failed ({e:#}); falling back to CPU");
                            draft = dspark.draft(self, anchor_tok, pos0, n);
                        }
                    }
                } else {
                    draft = dspark.draft(self, anchor_tok, pos0, n);
                }
                self.dspark = Some(dspark);
            }
        }
        if let Some(p) = draft.iter().position(|t| eos.contains(t)) {
            draft.truncate(p + 1);
        }
        (draft, ds)
    }

    /// Greedy speculative step from `anchor_tok`: proposes up to `max_draft` draft tokens, verifies `[anchor_tok, drafts..]`
    /// in one batched pass, commits `[anchor_tok, accepted_drafts..]` into `self.toks`, and returns the newly verified
    /// tokens `[accepted_drafts.., bonus]` (where `bonus` is the next anchor token, not yet in `self.toks`, unless an
    /// accepted draft was EOS).
    pub fn spec_step_argmax(&mut self, anchor_tok: u32, max_draft: usize, eos: &[u32]) -> Vec<u32> {
        let timing = std::env::var_os("STRATA_INK_TIMING").is_some_and(|v| !v.is_empty() && v != "0");
        // Avoid triggering a cold `nt=2` Vulkan pipeline compile on the final token (`max_draft == 1`):
        // reuse the already-warmed `spec_draft_max` verify batch and commit only `keep = 1` token.
        let pad_last = max_draft == 1
            && self.dspark.is_some()
            && self.spec_draft_max >= 2
            && self.toks.len() + 1 + self.spec_draft_max <= self.max_ctx;
        let ask_draft = if pad_last { self.spec_draft_max } else { max_draft };
        let t_draft = std::time::Instant::now();
        let (draft, from_ds) = self.propose_drafts(anchor_tok, ask_draft, eos);
        let draft_ms = t_draft.elapsed().as_secs_f64() * 1e3;
        if draft.is_empty() {
            return vec![self.step_argmax(anchor_tok)];
        }
        let pos0 = self.toks.len();
        let mut cand = Vec::with_capacity(1 + draft.len());
        cand.push(anchor_tok);
        cand.extend_from_slice(&draft);
        let t_ver = std::time::Instant::now();
        let (argmax_ids, feats) = self.verify_batch_argmax(&cand, self.dspark.is_some());
        let verify_ms = t_ver.elapsed().as_secs_f64() * 1e3;
        // The host fallback verifies the anchor only.
        cand.truncate(argmax_ids.len());
        let (draft, nt) = (&draft[..cand.len() - 1], cand.len());
        if pad_last {
            let b = argmax_ids[0];
            self.commit_batch(pos0, 1, nt, &cand, feats.as_deref());
            return vec![b];
        }
        let mut out = Vec::with_capacity(nt);
        let mut accepted = 0usize;
        let mut hit_eos = false;
        let mut bonus = None;
        for (j, &d_tok) in draft.iter().enumerate() {
            let want = argmax_ids[j];
            if want == d_tok {
                accepted += 1;
                out.push(d_tok);
                if eos.contains(&d_tok) {
                    hit_eos = true;
                    break;
                }
            } else {
                bonus = Some(want);
                break;
            }
        }
        if !hit_eos {
            let b = bonus.unwrap_or_else(|| argmax_ids[accepted]);
            out.push(b);
        }
        let keep = 1 + accepted;
        self.drafts.0 += draft.len();
        self.drafts.1 += accepted;
        if from_ds {
            let cap = self.spec_draft_max.min(device::VERIFY_MAX - 1);
            self.ds_gate.feedback(draft.len(), accepted, cap);
            let gate_mode: u32 = std::env::var("STRATA_DS_GATE").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            let min_n = 2.min(cap);
            if accepted == draft.len() {
                self.ds_streak = (draft.len() + 1).min(cap);
            } else if gate_mode == 2 {
                self.ds_streak = min_n;
            } else if accepted == 0 {
                self.ds_streak = draft.len().saturating_sub(1).max(min_n);
            }
        }
        let t_com = std::time::Instant::now();
        self.commit_batch(pos0, keep, nt, &cand, feats.as_deref());
        let commit_ms = t_com.elapsed().as_secs_f64() * 1e3;
        if timing {
            let tot = draft_ms + verify_ms + commit_ms;
            eprintln!(
                "INK_TIMING pos={pos0} nt={nt} acc={accepted}/{} keep={keep} draft={draft_ms:.2}ms verify={verify_ms:.2}ms commit+inj={commit_ms:.2}ms tot={tot:.2}ms ({:.1} tok/s)",
                draft.len(), (out.len() as f64) / (tot * 1e-3).max(1e-9)
            );
        }
        out
    }

    /// Speculative step with `Sampler` (supports both greedy/penalized and probabilistic `temp > 0` rejection sampling).
    pub fn spec_step(
        &mut self,
        anchor_tok: u32,
        max_draft: usize,
        eos: &[u32],
        smp: &mut crate::ops::Sampler,
    ) -> Vec<u32> {
        let pure_greedy = smp.temp <= 0.0 && smp.repeat == 1.0 && smp.presence == 0.0 && smp.frequency == 0.0 && smp.dry_mult <= 0.0;
        if pure_greedy {
            return self.spec_step_argmax(anchor_tok, max_draft, eos);
        }
        let pad_last = max_draft == 1
            && self.dspark.is_some()
            && self.spec_draft_max >= 2
            && self.toks.len() + 1 + self.spec_draft_max <= self.max_ctx;
        let ask_draft = if pad_last { self.spec_draft_max } else { max_draft };
        let (draft, from_ds) = self.propose_drafts(anchor_tok, ask_draft, eos);
        if draft.is_empty() {
            let l = self.step(anchor_tok);
            let next = smp.pick(&l).unwrap_or_else(|_| crate::ops::argmax(&l)) as u32;
            return vec![next];
        }
        let pos0 = self.toks.len();
        let mut cand = Vec::with_capacity(1 + draft.len());
        cand.push(anchor_tok);
        cand.extend_from_slice(&draft);
        let (logits, feats) = self.verify_batch(&cand, self.dspark.is_some());
        // The host fallback verifies the anchor only.
        cand.truncate(logits.len());
        let (draft, nt) = (&draft[..cand.len() - 1], cand.len());
        if pad_last {
            let b = smp.pick(&logits[0]).unwrap_or_else(|_| crate::ops::argmax(&logits[0])) as u32;
            self.commit_batch(pos0, 1, nt, &cand, feats.as_deref());
            return vec![b];
        }
        let mut out = Vec::with_capacity(nt);
        let mut accepted = 0usize;
        let mut hit_eos = false;
        let mut bonus = None;
        for (j, &d_tok) in draft.iter().enumerate() {
            if smp.temp <= 0.0 {
                let want = smp.pick(&logits[j]).unwrap_or_else(|_| crate::ops::argmax(&logits[j])) as u32;
                if want == d_tok {
                    accepted += 1;
                    out.push(d_tok);
                    if eos.contains(&d_tok) {
                        hit_eos = true;
                        break;
                    }
                } else {
                    bonus = Some(want);
                    break;
                }
            } else {
                match smp.accept(&logits[j], d_tok as usize) {
                    Ok(None) => {
                        accepted += 1;
                        out.push(d_tok);
                        if eos.contains(&d_tok) {
                            hit_eos = true;
                            break;
                        }
                    }
                    Ok(Some(rep)) => {
                        bonus = Some(rep as u32);
                        break;
                    }
                    Err(_) => {
                        bonus = Some(crate::ops::argmax(&logits[j]) as u32);
                        break;
                    }
                }
            }
        }
        if !hit_eos {
            let b = bonus.unwrap_or_else(|| smp.pick(&logits[accepted]).unwrap_or_else(|_| crate::ops::argmax(&logits[accepted])) as u32);
            out.push(b);
        }
        let keep = 1 + accepted;
        self.drafts.0 += draft.len();
        self.drafts.1 += accepted;
        if from_ds {
            let cap = self.spec_draft_max.min(device::VERIFY_MAX - 1);
            self.ds_gate.feedback(draft.len(), accepted, cap);
            let gate_mode: u32 = std::env::var("STRATA_DS_GATE").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            let min_n = 2.min(cap);
            if accepted == draft.len() {
                self.ds_streak = (draft.len() + 1).min(cap);
            } else if gate_mode == 2 {
                self.ds_streak = min_n;
            } else if accepted == 0 {
                self.ds_streak = draft.len().saturating_sub(1).max(min_n);
            }
        }
        self.commit_batch(pos0, keep, nt, &cand, feats.as_deref());
        out
    }

    /// Snapshot the current prefix state so a later turn can roll back generated tokens in milliseconds.
    pub fn checkpoint(&self) -> Checkpoint {
        let (dev_hist, dev_swa, dev_synced, dev_ahead) = match &self.device {
            Some(d) => d.save_checkpoint(&self.cfg),
            None => (vec![], vec![], 0, false),
        };
        Checkpoint {
            toks: self.toks.clone(),
            slots: self.slots.clone(),
            dev_hist,
            dev_swa,
            dev_synced,
            dev_ahead,
        }
    }

    /// Roll back the model to a previously saved prefix `Checkpoint`.
    pub fn restore(&mut self, ckpt: &Checkpoint) {
        self.toks.clone_from(&ckpt.toks);
        self.slots.clone_from(&ckpt.slots);
        if let Some(d) = &mut self.device {
            d.restore_checkpoint(&ckpt.dev_hist, &ckpt.dev_swa, ckpt.dev_synced, ckpt.dev_ahead);
        }
        if let Some(ng) = &mut self.ngram {
            ng.begin(&self.toks);
        }
        if let Some(ds) = &mut self.dspark {
            ds.truncate(self.toks.len());
        }
    }

    /// Run prompt tokens on GPU via batched `Device::prefill_chunk` when available, else on CPU chunks (`STRATA_DS_CHUNK`).
    /// Returns the logits after the last token (empty when `toks` is empty).
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let seq: Vec<(u32, Option<&[f32]>)> = toks.iter().map(|&t| (t, None)).collect();
        self.prefill_embds(&seq)
    }

    /// Run a sequence of prompt tokens and/or raw vision embeddings (`Some(emb)` skips `tok_norm`, per `inkling2.cpp`).
    pub fn prefill_embds(&mut self, seq: &[(u32, Option<&[f32]>)]) -> Vec<f32> {
        if seq.is_empty() { return vec![]; }
        assert!(self.toks.len() + seq.len() <= self.max_ctx, "context is limited to {} tokens", self.max_ctx);
        let dump_or_trace = self.trace || std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some();
        let env_chunk: Option<usize> = std::env::var("STRATA_DS_CHUNK").ok().and_then(|v| v.parse().ok());
        let cap_ds = self.dspark.is_some();
        if !dump_or_trace && env_chunk != Some(0) {
            if self.device.is_none() && !self.no_device {
                self.device = device::Device::new(self).map(Box::new);
                self.no_device = self.device.is_none();
            }
            if let Some(mut d) = self.device.take() {
                let target_end = self.toks.len() + seq.len() - 1;
                match d.prepare(self, target_end) {
                    Ok(()) => {
                        let chunk = env_chunk.unwrap_or(device::pf_tokens()).clamp(1, device::pf_tokens());
                        let chunk = d.prefill_rows(self, chunk.min(seq.len()).max(1));
                        let mut logits = vec![];
                        let mut done = 0usize;
                        let mut failed = None;
                        let ds_gpu = cap_ds && self.dspark_gpu_ready();
                        let download_dspark = cap_ds && !ds_gpu;
                        let max_ctx = self.max_ctx;
                        if ds_gpu && let Some(ds) = &mut self.dspark {
                            if let Err(e) = ds.prepare_gpu(target_end + 1, max_ctx) {
                                failed = Some(e);
                            }
                        }
                        if failed.is_none() {
                        for (i, c) in seq.chunks(chunk).enumerate() {
                            if crate::serve::prefill_cancelled() { break; }
                            let want = (i + 1) * chunk >= seq.len();
                            let pos0 = self.toks.len();
                            match d.prefill_chunk_seq(self, c, want, cap_ds, download_dspark) {
                                Ok((l, feats)) => {
                                    self.toks.extend(c.iter().map(|&(t, _)| t));
                                    if let Some(ds) = &mut self.dspark {
                                        if let Some(f) = &feats {
                                            ds.inject_subset(pos0, c.len(), c.len(), f);
                                        } else if ds.gpu_active() && let Some(addr) = d.dspark_buf_addr() {
                                            if let Err(e) = ds.inject_subset_gpu(pos0, c.len(), c.len(), addr, max_ctx) {
                                                failed = Some(e);
                                                break;
                                            }
                                        }
                                    }
                                    done += c.len();
                                    crate::term::prefilled(c.len());
                                    if want { logits = l; }
                                }
                                Err(e) => { failed = Some(e); break; }
                            }
                        }
                        }
                        if let Some(e) = failed {
                            crate::say!("inkling2: GPU prefill failed ({e:#}); falling back to host chunk path");
                            let pos = self.toks.len();
                            d.to_host(&self.cfg, &self.layers, &mut self.slots, pos, self.max_ctx);
                            self.no_device = true;
                            for (i, c) in seq[done..].chunks(512).enumerate() {
                                if crate::serve::prefill_cancelled() { break; }
                                let want = done + (i + 1) * 512 >= seq.len();
                                logits = self.run_seq(c, want);
                                crate::term::prefilled(c.len());
                            }
                            if let Some(ng) = &mut self.ngram { ng.begin(&self.toks); }
                            return logits;
                        }
                        self.device = Some(d);
                        if let Some(ng) = &mut self.ngram { ng.begin(&self.toks); }
                        return logits;
                    }
                    Err(e) => {
                        crate::say!("inkling2: no room in VRAM for prefill ({e:#}); falling back to host chunk path");
                        let pos = self.toks.len();
                        d.to_host(&self.cfg, &self.layers, &mut self.slots, pos, self.max_ctx);
                        self.no_device = true;
                    }
                }
            }
        }
        let mut chunk = env_chunk.unwrap_or(512);
        if dump_or_trace { chunk = 1; }
        let mut logits = vec![];
        for (i, c) in seq.chunks(chunk.max(1)).enumerate() {
            if crate::serve::prefill_cancelled() { break; }
            logits = self.run_seq(c, (i + 1) * chunk.max(1) >= seq.len());
            crate::term::prefilled(c.len());
        }
        if let Some(ng) = &mut self.ngram { ng.begin(&self.toks); }
        logits
    }

    /// Host fallback for `verify_forward`: saves `slots` before running `cand`, computes all `nt` logits,
    /// and leaves `commit_batch` to restore/re-run when `keep < nt` (only hit when GPU is disabled).
    fn host_verify_forward(&mut self, cand: &[u32], _capture_dspark: bool) -> (Vec<Vec<f32>>, Option<Vec<f32>>) {
        // ponytail: the host forward has no batched verify and no rollback, so it runs the anchor only and the
        // caller drops the drafts. Token by token it would cost a forward per draft and gain nothing.
        (vec![self.run(&cand[..1], true)], None)
    }

    /// Run a chunk of tokens layer by layer. Returns the logits after the last one when `want`.
    fn run(&mut self, toks: &[u32], want: bool) -> Vec<f32> {
        let seq: Vec<(u32, Option<&[f32]>)> = toks.iter().map(|&t| (t, None)).collect();
        self.run_seq(&seq, want)
    }

    fn run_seq(&mut self, seq: &[(u32, Option<&[f32]>)], want: bool) -> Vec<f32> {
        let cfg = self.cfg.clone();
        let (pos, nt) = (self.toks.len(), seq.len());
        let t0 = std::time::Instant::now();
        if let Some(d) = &mut self.device { d.to_host(&cfg, &self.layers, &mut self.slots, pos, self.max_ctx); }
        assert!(pos + nt <= self.max_ctx, "context is limited to {} tokens", self.max_ctx);
        let n = cfg.n_embd;
        let mut cur: Vec<Vec<f32>> = seq.iter().map(|&(tok, raw_emb)| {
            if let Some(e) = raw_emb {
                assert_eq!(e.len(), n, "embedding width mismatch");
                e.to_vec()
            } else {
                assert!((tok as usize) < self.tok_embd.rows, "token {tok} is outside the vocabulary");
                let (mut emb, mut cur) = (vec![0f32; n], vec![0f32; n]);
                self.tok_embd.row_into(tok as usize, &mut emb);
                rms_norm_w(&emb, &self.tok_norm, cfg.eps, &mut cur);
                cur
            }
        }).collect();
        let mut blocks: Vec<Vec<Vec<f32>>> = vec![vec![]; nt];
        for il in 0..cfg.loop_start { cur = self.layer(il, il, cur, &mut blocks, None, pos); }
        // Every pass of the core starts from the prelude output.
        let (prelude, n_pre, core) = (cur.clone(), blocks[0].len(), cfg.loop_end - cfg.loop_start);
        for pass in 0..cfg.loop_count {
            // The bank of the previous pass, per token: its blocks after the first core block, and its output.
            let bank: Option<Vec<(Vec<Vec<f32>>, Vec<f32>)>> = (pass > 0).then(|| {
                let outs = std::mem::replace(&mut cur, prelude.clone());
                blocks.iter_mut().zip(outs).map(|(b, out)| (b.split_off(n_pre).into_iter().skip(1).collect(), out)).collect()
            });
            for ip in cfg.loop_start..cfg.loop_end {
                let il = if pass == 0 { ip } else { cfg.n_layer + (pass - 1) * core + ip - cfg.loop_start };
                let query = &self.loops[ip - cfg.loop_start].msg_query;
                let msgs: Option<Vec<Vec<f32>>> = bank.as_ref().map(|bk| bk.par_iter().map(|(b, out)| mix(b, out, query)).collect());
                cur = self.layer(il, ip, cur, &mut blocks, msgs.as_deref(), pos);
            }
        }
        for il in cfg.loop_end..cfg.n_layer { cur = self.layer(il, il, cur, &mut blocks, None, pos); }
        self.toks.extend(seq.iter().map(|&(t, _)| t));
        let t = std::time::Instant::now();
        let mut logits = vec![];
        if want {
            let x = mix(&blocks[nt - 1], &cur[nt - 1], &self.out_query);
            let mut h = vec![0f32; n];
            rms_norm_w(&x, &self.out_norm, cfg.eps, &mut h);
            self.tr("result_norm", 0, &h);
            logits = vec![0f32; self.output.rows];
            self.output.matvec(&h, &mut logits);
            logits.truncate(cfg.n_vocab);
            if cfg.softcap != 0.0 { logits.par_iter_mut().for_each(|v| *v = cfg.softcap * (*v / cfg.softcap).tanh()); }
        }
        self.lap(7, t);
        self.report(pos, nt, t0);
        logits
    }

    /// The `STRATA_DS_PROF` line of `nt` tokens run from `pos` on.
    fn report(&self, pos: usize, nt: usize, t0: std::time::Instant) {
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            let ex = &crate::deepseek::mat::EX_LOOKUPS;
            let parts: Vec<String> = PROF.iter().zip(&self.prof).map(|(n, c)| format!("{n} {:.1}", c.replace(0.0) * 1e3)).collect();
            eprintln!("PROF pos {pos}, {nt} tokens: {:.1} ms ({}), expert cache hit {} miss {}, expert ms cpu {:.2} copy {:.2}, chunk share {:.2}, CPU experts {} MB in {}, copied up {} of the GPU's {}, admitted {}",
                t0.elapsed().as_secs_f64() * 1e3, parts.join(", "), ex[0].swap(0, Relaxed), ex[1].swap(0, Relaxed), self.split_cost.get()[0] * 1e3, self.split_cost.get()[1] * 1e3, self.chunk_share.get(),
                HYB[0].swap(0, Relaxed) >> 20, HYB[1].swap(0, Relaxed), HYB[2].swap(0, Relaxed), HYB[3].swap(0, Relaxed), ADMITS.swap(0, Relaxed));
        }
    }
}

#[cfg(test)]
mod tests {
    /// #154: low acceptance shortens DSpark's drafts and then pauses them; full acceptance lengthens them to the cap.
    #[test]
    fn draft_gate_follows_acceptance() {
        let mut g = DraftGate::default();
        assert_eq!(g.take(3), 3, "starts at the cap");
        g.feedback(3, 0, 3);
        assert_eq!(g.take(3), 2);
        g.feedback(2, 1, 3);
        assert_eq!(g.take(3), 2, "a partly taken draft keeps its length");
        g.feedback(2, 0, 3);
        assert_eq!(g.take(3), 1);
        g.feedback(1, 0, 3);
        for _ in 0..DraftGate::PAUSE { assert_eq!(g.take(3), 0, "paused"); }
        assert_eq!(g.take(3), 1, "tries one again after the pause");
        g.feedback(1, 1, 3);
        g.feedback(2, 2, 3);
        g.feedback(3, 3, 3);
        assert_eq!(g.take(3), 3, "full acceptance grows back to the cap, not past it");
    }
    use super::*;

    #[test]
    fn f16_dot_and_axpy_follow_the_f16_values() {
        let x: Vec<f32> = (0..77).map(|i| (i as f32 * 0.37).sin()).collect();
        let w: Vec<f16> = (0..77).map(|i| f16::from_f32((i as f32 * 0.11).cos())).collect();
        let want: f32 = w.iter().zip(&x).map(|(w, x)| w.to_f32() * x).sum();
        assert!((dot_h(&w, &x) - want).abs() < 1e-5);
        let mut o = x.clone();
        axpy_h(&mut o, 0.5, &w);
        for i in 0..77 { assert!((o[i] - (x[i] + 0.5 * w[i].to_f32())).abs() < 1e-6); }
    }

    #[test]
    fn rows_in_one_pass_follow_the_row_kernels_and_do_not_depend_on_the_row_count() {
        let (n, hd) = (5, 64);
        let w: Vec<f16> = (0..n * hd).map(|i| f16::from_f32((i as f32 * 0.11).cos())).collect();
        let x: Vec<f32> = (0..3 * hd).map(|i| (i as f32 * 0.37).sin()).collect();
        let (mut p, mut o) = (vec![0f32; 3 * n], vec![0.25f32; 3 * hd]);
        dots_h(&mut p, 0.5, &w, &x, n);
        mix_h(&mut o, &p, &w, n);
        for j in 0..3 {
            for a in 0..n { assert!((p[j * n + a] - 0.5 * dot_h(&w[a * hd..(a + 1) * hd], &x[j * hd..(j + 1) * hd])).abs() < 1e-5); }
            let mut want = vec![0.25f32; hd];
            for a in 0..n { axpy_h(&mut want, p[j * n + a], &w[a * hd..(a + 1) * hd]); }
            for i in 0..hd { assert!((o[j * hd + i] - want[i]).abs() < 1e-4); }
            // A row alone: the same bits as in the pass of three.
            let (mut p1, mut o1) = (vec![0f32; n], vec![0.25f32; hd]);
            dots_h(&mut p1, 0.5, &w, &x[j * hd..(j + 1) * hd], n);
            mix_h(&mut o1, &p1, &w, n);
            assert!(p1 == p[j * n..(j + 1) * n] && o1 == o[j * hd..(j + 1) * hd]);
        }
    }

    #[test]
    fn exp_and_tanh_follow_libm() {
        let mut x = -87.0f32;
        while x < 87.0 {
            assert!((exp(x) / x.exp() - 1.0).abs() < 3e-7, "exp({x})");
            assert!((tanh(x) - x.tanh()).abs() < 3e-7, "tanh({x})");
            x += 0.0137;
        }
        assert_eq!((tanh(-50.0), tanh(50.0), exp(-1e9)), (-1.0, 1.0, exp(-87.0)));
    }

    #[test]
    fn convolve_uses_the_last_inputs() {
        // Two channels, three lags. Weight of lag k is 10^k for channel 0 and zero for channel 1.
        let w = [1.0, 10.0, 100.0, 0.0, 0.0, 0.0];
        let mut hist = vec![];
        let s = 0.5; // 1/sqrt(n_conv + 1)
        assert_eq!(convolve(&[1.0, 5.0], &w, None, &mut hist, 3), vec![(1.0 + 100.0) * s, 5.0 * s]);
        assert_eq!(convolve(&[2.0, 5.0], &w, None, &mut hist, 3), vec![(2.0 + 10.0 + 200.0) * s, 5.0 * s]);
        assert_eq!(convolve(&[3.0, 5.0], &w, None, &mut hist, 3), vec![(3.0 + 1.0 + 20.0 + 300.0) * s, 5.0 * s]);
        // Taps: one head over both channels; lag 0 is the current input, lag 2 the oldest.
        let got = convolve(&[4.0, 5.0], &[0.0; 6], Some(&[1.0, 0.0, 10.0]), &mut hist, 3);
        let s = 1.0 / 7f32.sqrt();
        assert_eq!(got, vec![(4.0 + 4.0 + 20.0) * s, (5.0 + 5.0 + 50.0) * s]);
    }

    #[test]
    fn clip_caps_the_row_norm() {
        let mut x = [3.0, 4.0, 0.3, 0.4];
        clip(&mut x, None, 1.0, 2);
        assert!((x[0] - 0.6).abs() < 1e-5 && (x[1] - 0.8).abs() < 1e-5);
        assert_eq!(&x[2..], &[0.3, 0.4]);
    }

    #[test]
    fn mix_of_equal_scores_is_the_mean_of_the_normed_states() {
        let got = mix(&[vec![2.0, 0.0]], &[0.0, 3.0], &[0.0, 0.0]);
        let r = 2f32.sqrt() / 2.0;
        assert!((got[0] - r).abs() < 1e-4 && (got[1] - r).abs() < 1e-4, "{got:?}");
    }

    /// A config with no file behind it: the shapes the scratch layout uses.
    fn scratch_cfg(n_embd: usize, n_head: usize, n_used: usize) -> Inkling2Config {
        Inkling2Config {
            n_layer: 3, n_ctx: 4096, n_embd, n_head, n_head_kv: n_head / 3, head_dim: 128, n_expert: 128, n_used,
            n_ff_exp: 1152, n_vocab: 1024, eps: 1e-6, n_swa: 1024, swa: vec![true, false, true], n_conv: 4,
            exp_scale: 8.0, situ_beta: 4.0, situ_linear_beta: 25.0, block_size: 6, softcap: 30.0, n_rel: 16,
            rel_extent: 1024, qk_clip: 22.6, rel_clip: 8.0, log_floor: 8192.0, log_alpha: 0.1,
            loop_start: 1, loop_end: 2, loop_count: 1, ctx: 4096,
        }
    }

    /// Every region of the decode scratch is 16-byte aligned: `situ_q` reads `float4` from `y`, which follows `hn`,
    /// `wh` and `step`. At the model's sizes most widths are a multiple of 4 floats anyway, so the odd ones are taken
    /// too (`ids` is 3 * n_used floats, `pos` one), along with odd vocabularies.
    #[test]
    fn decode_scratch_regions_are_16_byte_aligned() {
        for (n_embd, n_head, n_used, vocab) in [(2304, 24, 8, 248320), (2304, 24, 7, 1021), (2560, 32, 9, 1024), (2304, 24, 5, 999)] {
            let c = scratch_cfg(n_embd, n_head, n_used);
            assert!(device::Scratch::aligned(0, &c, 64, vocab), "n_used {n_used}, vocab {vocab}");
            assert!(device::Scratch::aligned(1 << 20, &c, 64, vocab), "n_used {n_used}, vocab {vocab}, other base");
        }
    }

    /// `--tail-skip` can drop every CPU expert of a token. The worker writes what `run_experts` returns, so it has to be zeros.
    #[test]
    fn a_token_with_every_cpu_expert_dropped_gets_zeros() {
        // A mailbox of one token with four picks: ids, weights, slots. The two lightest are on the CPU (slot -1).
        let v: Vec<u32> = [10, 11, 12, 13].into_iter().chain([0.4f32, 0.3, 0.2, 0.1].map(f32::to_bits)).chain([0, 1, u32::MAX, u32::MAX]).collect();
        let on_cpu = |rank| { let keep = crate::cpu_worker::tail_keep(&v, 4, 4, rank); (0..4).filter(|&j| (v[8 + j] as i32) < 0 && keep[j]).count() };
        assert_eq!((on_cpu(0), on_cpu(3), on_cpu(2)), (2, 1, 0), "off, then --tail-skip 3 and 2");
        assert_eq!(run_experts(&[], &[1.0; 64], &scratch_cfg(64, 4, 8)), vec![0.0; 64]);
    }
}
