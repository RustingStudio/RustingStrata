//! GigaChat 4 forward, mirroring llama.cpp `src/models/gigachat4.cpp` (trace names are its callback names, so
//! `STRATA_DS_DUMP` output lines up with `llama-eval-callback`). Decode is one token at a time; prefill runs a chunk
//! of prompt tokens layer by layer, so a routed expert is read once for all the tokens that picked it.
//! With `MTP` on, the file's MTP block drafts one token a decode step and the trunk checks it with the step's own
//! token (`draft`, `verify`).
use super::GigaChat4Config;
use crate::deepseek::host_pins::HostPins;
use crate::deepseek::mat::{Mat, swiglu_chunk, matvec_many, matvec_rows, matvec_rows_many, vec_f32};
use crate::deepseek::ops::{Rope, rms_norm, rms_norm_w, swiglu_clamp};
use crate::gguf::Gguf;
use crate::glm::forward::route_sigmoid;
use crate::hy4::forward::{host_mat, run_experts, sigmoid, silu};
use crate::inkling2::forward::{dots_h, mix_h};
use anyhow::Result;
use half::f16;
use half::slice::HalfFloatSliceExt;
use rayon::prelude::*;

/// RMS norm with a learned low-rank sigmoid gate (llama.cpp `build_gated_norm`): w * rms(x) * sigmoid(down silu(up
/// rms)) * 2.
struct GNorm {
    w: Vec<f32>,
    /// [rank][n], and the down map [n][rank] stored transposed, [rank][n], so its sums run over n in SIMD lanes
    up: Vec<f32>,
    down: Vec<f32>,
}

impl GNorm {
    fn load(g: &Gguf, name: &str) -> Result<Self> {
        let (w, up, d) = (vec_f32(g, &format!("{name}.weight"))?, vec_f32(g, &format!("{name}_gate_up.weight"))?, vec_f32(g, &format!("{name}_gate_down.weight"))?);
        let r = up.len() / w.len();
        let down = (0..r).flat_map(|k| d.iter().skip(k).step_by(r).copied()).collect();
        Ok(GNorm { w, up, down })
    }

    fn apply(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let n = x.len();
        let mut cur = vec![0f32; n];
        rms_norm_w(x, &self.w, eps, &mut cur);
        let h: Vec<f32> = self.up.chunks_exact(n).map(|r| silu(crate::weights::dot(r, &cur))).collect();
        // The gate sums over the rank in order, as a dot of each row would.
        let mut acc = vec![0f32; n];
        for (r, &hk) in self.down.chunks_exact(n).zip(&h) {
            for (a, d) in acc.iter_mut().zip(r) { *a += d * hk; }
        }
        for (c, a) in cur.iter_mut().zip(&acc) { *c *= 2.0 * sigmoid(*a); }
        cur
    }
}

struct Gdn<'a> {
    qkv: Mat<'a>,
    z: Mat<'a>,
    alpha: Mat<'a>,
    beta: Mat<'a>,
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    conv: Vec<f32>,
    norm: Vec<f32>,
    out: Mat<'a>,
}

struct Indexer<'a> {
    q_b: Mat<'a>,
    k: Mat<'a>,
    k_norm: Vec<f32>,
    proj: Mat<'a>,
}

struct Mla<'a> {
    gate: Mat<'a>,
    q_a: Mat<'a>,
    q_a_norm: GNorm,
    q_b: Mat<'a>,
    kv_a: Mat<'a>,
    kv_a_norm: GNorm,
    k_b: Vec<Mat<'a>>,
    v_b: Vec<Mat<'a>>,
    out: Mat<'a>,
    ix: Option<Indexer<'a>>,
}

enum Mixer<'a> {
    Gdn(Gdn<'a>),
    Mla(Mla<'a>),
}

enum Ffn<'a> {
    Dense { gate: Mat<'a>, up: Mat<'a>, down: Mat<'a> },
    Moe { gate_inp: Mat<'a>, bias: Vec<f32>, gexps: Mat<'a>, uexps: Mat<'a>, dexps: Mat<'a>, gate_sh: Mat<'a>, up_sh: Mat<'a>, down_sh: Mat<'a> },
}

struct Layer<'a> {
    attn_norm: GNorm,
    post_attn_norm: GNorm,
    ffn_norm: GNorm,
    post_ffw_norm: GNorm,
    mixer: Mixer<'a>,
    ffn: Ffn<'a>,
}

/// The MTP block (llama.cpp `graph_mtp`): the embedding of token t and the normed trunk row of token t - 1, joined by
/// `eh_proj`, go through one more MLA layer (`layers[n_layer]`, dense FFN) and a head of their own; its greedy token
/// is the guess at token t + 1.
struct Mtp<'a> {
    eh_proj: Mat<'a>,
    enorm: GNorm,
    hnorm: GNorm,
    head_norm: GNorm,
    embed: Mat<'a>,
    head: Mat<'a>,
    /// The normed trunk rows h[m - 1..] not yet fed to the block (h[-1] is zeros); `m` is the rows in its cache.
    hs: Vec<Vec<f32>>,
    m: usize,
}

/// Per-layer cache: DeltaNet conv rows and state, or the MLA latent rows [kv_cmpr, k_pe] (f16, as llama.cpp keeps
/// them) and the indexer keys.
#[derive(Clone, Default)]
struct State {
    conv: Vec<f32>,
    s: Vec<f32>,
    /// `conv` and `s` live on the GPU (`gdn_prompt`); the host copies are stale.
    on_card: bool,
    kv: Vec<f16>,
    ik: Vec<f32>,
}

pub struct GigaChat4Model<'a> {
    pub cfg: GigaChat4Config,
    tok_embd: Mat<'a>,
    out_norm: GNorm,
    out_w: Mat<'a>,
    layers: Vec<Layer<'a>>,
    state: Vec<State>,
    rope: Rope,
    /// Share of a layer's VRAM-cache misses that the CPU computes while the GPU runs the rest (see `ffn`).
    /// The decode balances in [0]; a prefill chunk in [1 + layer], each layer apart: a chunk's misses are many
    /// experts of many tokens each, and how many miss differs a lot between layers (few in the middle ones).
    cpu_share: Vec<std::cell::Cell<f32>>,
    /// Loaded with `MTP` on, and dropped when a draft cannot be rolled back.
    mtp: Option<Mtp<'a>>,
    /// MTP drafts checked and accepted.
    pub drafts: (usize, usize),
    pub toks: Vec<u32>,
    pub trace: bool,
    /// The experts' pages registered with the GPU (`STRATA_DS_PIN`), released when the model goes.
    pins: HostPins<'a>,
}

/// SwiGLU, clamped like ggml `swiglu_oai`-free `swiglu_clamp` when `limit` > 0.
fn act(g: f32, u: f32, limit: f32) -> f32 {
    if limit > 1e-6 { swiglu_clamp(g, u, limit) } else { silu(g) * u }
}

/// `x / sqrt(sum x² + eps)` (llama.cpp `build_gdn_l2_norm`).
fn l2_norm(x: &mut [f32], eps: f32) {
    let s = 1.0 / (x.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
    for v in x { *v *= s; }
}

/// NeoX RoPE of the first `2 * rope.n_dims / 2` dims of `x` (pairs i, i + n_dims/2), the rest unrotated.
fn rope_neox(rope: &Rope, x: &mut [f32], pos: usize) {
    let h = rope.n_dims / 2;
    for i in 0..h {
        let (c, s) = rope.cs(pos as f32, i);
        let (a, b) = (x[i], x[i + h]);
        x[i] = a * c - b * s;
        x[i + h] = a * s + b * c;
    }
}

/// The `n` best of `scored` (score, index): highest score first, the lower index on a tie. Returns the indices.
fn top_n(mut scored: Vec<(f32, u32)>, n: usize) -> Vec<u32> {
    if scored.len() > n {
        scored.select_nth_unstable_by(n - 1, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        scored.truncate(n);
    }
    scored.into_iter().map(|s| s.1).collect()
}

/// A SwiGLU FFN on each row of `x`: [t][down rows].
fn swiglu_rows(gate: &Mat, up: &Mat, down: &Mat, x: &[&[f32]], lim: f32) -> Vec<f32> {
    let (gy, uy) = (matvec_rows(gate, x), matvec_rows(up, x));
    let a: Vec<f32> = gy.iter().zip(&uy).map(|(g, u)| act(*g, *u, lim)).collect();
    matvec_rows(down, &a.chunks_exact(gate.rows).collect::<Vec<_>>())
}

/// `m` on each row of `xs`, row-major: one GPU round trip for a single token.
fn rows(ms: &[Mat], xs: &[&[f32]]) -> Vec<Vec<f32>> {
    if xs.len() == 1 {
        let y = matvec_many(ms, xs[0], 0);
        let mut at = 0;
        return ms.iter().map(|m| { at += m.rows; y[at - m.rows..at].to_vec() }).collect();
    }
    ms.iter().map(|m| matvec_rows(m, xs)).collect()
}

impl<'a> GigaChat4Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        // More of the expert cache in VRAM: 95% of free VRAM on a card with 8 GB or more free (decode +10% on a
        // 12 GB card), the 80% default below that so a smaller card keeps room to stage experts.
        if std::env::var_os("STRATA_DS_GPU_FRACTION").is_none() { unsafe { std::env::set_var("STRATA_DS_GPU_FRACTION", "0.8,0.95") } }
        let cfg = GigaChat4Config::from_gguf(g)?;
        // The K/V rows and indexer keys of the MLA layers and the prefill scratch live outside the expert budget.
        // Without room for them at --ctx the expert cache fills VRAM and long prompts fall back to CPU attention
        // (prefill dropped from ~400 to ~50 tok/s past 13-33k tokens on a 12 GB card). Before the first Mat::load opens the GPU.
        let mla = cfg.recurrent[..cfg.n_layer].iter().filter(|r| !**r).count() + 1;
        let kv = mla * cfg.n_ctx * (2 * (cfg.kv_lora + cfg.n_rot) + 4 * cfg.idx_head_dim);
        let scratch = 4 * 1024 * cfg.n_ctx + (256 << 20);
        // A `--vram-margin` that was given is held free by the backend, so these buffers come on top of it; without one
        // it only sized the budget, and the larger of the two stands.
        let own = kv * 5 / 4 + scratch;
        let margin = crate::deepseek::mat::dev_margin();
        crate::deepseek::mat::dev_set_margin(&[if crate::backend::margin_floor() { margin + own } else { margin.max(own) }]);
        let nextn = |n: &str| format!("blk.{}.nextn.{n}", cfg.n_layer);
        let dump = std::env::var_os("STRATA_DS_TRACE").is_some() || std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some();
        let with_mtp = super::MTP.load(std::sync::atomic::Ordering::Relaxed) && !dump && g.tensors.contains_key(&nextn("eh_proj.weight"));
        let mut layers = Vec::with_capacity(cfg.n_layer + 1);
        for il in 0..cfg.n_layer + with_mtp as usize {
            // The MTP block's layer is MLA with a dense FFN.
            let last = il == cfg.n_layer;
            let name = |n: &str| format!("blk.{il}.{n}");
            let m = |n: &str| Mat::load(g, &name(&format!("{n}.weight")));
            let v = |n: &str| vec_f32(g, &name(n));
            let gn = |n: &str| GNorm::load(g, &name(n));
            let mixer = if !last && cfg.recurrent[il] {
                Mixer::Gdn(Gdn {
                    qkv: m("attn_qkv")?, z: m("attn_gate")?, alpha: m("ssm_alpha")?, beta: m("ssm_beta")?,
                    a: v("ssm_a")?, dt_bias: v("ssm_dt.bias")?, conv: v("ssm_conv1d.weight")?, norm: v("ssm_norm.weight")?, out: m("ssm_out")?,
                })
            } else {
                // One VRAM copy a head (`Mat::load` leaves a 3-D tensor on the host).
                let nh = cfg.n_head;
                let (k_b, v_b) = (Mat::load_groups(g, &name("attn_k_b.weight"), nh)?, Mat::load_groups(g, &name("attn_v_b.weight"), nh)?);
                Mixer::Mla(Mla {
                    gate: m("attn_gate")?, q_a: m("attn_q_a")?, q_a_norm: gn("attn_q_a_norm")?, q_b: m("attn_q_b")?,
                    kv_a: m("attn_kv_a_mqa")?, kv_a_norm: gn("attn_kv_a_norm")?,
                    k_b: (0..nh).map(|h| k_b.group(h, nh)).collect(), v_b: (0..nh).map(|h| v_b.group(h, nh)).collect(),
                    out: m("attn_output")?,
                    ix: match g.tensors.contains_key(&name("indexer.attn_q_b.weight")) {
                        true => Some(Indexer { q_b: m("indexer.attn_q_b")?, k: m("indexer.attn_k")?, k_norm: v("indexer.k_norm.weight")?, proj: m("indexer.proj")? }),
                        false => None,
                    },
                })
            };
            let ffn = if last || il < cfg.n_dense {
                Ffn::Dense { gate: m("ffn_gate")?, up: m("ffn_up")?, down: m("ffn_down")? }
            } else {
                Ffn::Moe {
                    gate_inp: m("ffn_gate_inp")?, bias: v("exp_probs_b.bias")?,
                    gexps: m("ffn_gate_exps")?, uexps: m("ffn_up_exps")?, dexps: m("ffn_down_exps")?,
                    gate_sh: m("ffn_gate_shexp")?, up_sh: m("ffn_up_shexp")?, down_sh: m("ffn_down_shexp")?,
                }
            };
            layers.push(Layer { attn_norm: gn("attn_norm")?, post_attn_norm: gn("post_attention_norm")?, ffn_norm: gn("ffn_norm")?, post_ffw_norm: gn("post_ffw_norm")?, mixer, ffn });
        }
        let ext = if cfg.rope_scale > 1.0 { 1.0 } else { 0.0 };
        let rope = Rope::new(cfg.rope_base, 1.0 / cfg.rope_scale, ext, cfg.n_rot, cfg.rope_ctx_orig, cfg.beta_fast, cfg.beta_slow);
        let mtp = with_mtp.then(|| -> Result<Mtp<'a>> {
            Ok(Mtp {
                eh_proj: Mat::load(g, &nextn("eh_proj.weight"))?,
                enorm: GNorm::load(g, &nextn("enorm"))?, hnorm: GNorm::load(g, &nextn("hnorm"))?, head_norm: GNorm::load(g, &nextn("shared_head_norm"))?,
                embed: host_mat(g, &nextn("embed_tokens.weight"))?,
                head: Mat::load(g, &nextn("shared_head_head.weight"))?,
                hs: vec![], m: 0,
            })
        }).transpose()?;
        let mut m = GigaChat4Model {
            tok_embd: host_mat(g, "token_embd.weight")?,
            out_norm: GNorm::load(g, "output_norm")?,
            out_w: Mat::load(g, "output.weight")?,
            state: vec![State::default(); layers.len()],
            rope,
            cpu_share: vec![std::cell::Cell::new(0.5); 1 + layers.len()],
            mtp,
            drafts: (0, 0),
            layers,
            cfg,
            toks: vec![],
            trace: std::env::var("STRATA_DS_TRACE").is_ok(),
            pins: HostPins::default(),
        };
        // STRATA_DS_PIN=1: page-lock the routed experts in the mapped file, so a prompt's staged copies are DMAs from
        // there instead of a CPU copy into the pinned ring first.
        if std::env::var("STRATA_DS_PIN").is_ok_and(|v| v == "1") {
            let t0 = std::time::Instant::now();
            let experts: Vec<&'a [u8]> = m.layers.iter().filter_map(|l| match &l.ffn {
                Ffn::Moe { gexps, uexps, dexps, .. } => Some([gexps.data, uexps.data, dexps.data]),
                _ => None,
            }).flatten().collect();
            let (pins, r) = HostPins::register(&experts);
            if let Err(e) = r { crate::say!("warning: gigachat4: registering the experts' pages stopped ({e:#}); the rest are copied through the ring"); }
            crate::say!("gigachat4: pinned {:.2} GB of experts in {:.1} s", pins.bytes() as f64 / 1e9, t0.elapsed().as_secs_f64());
            m.pins = pins;
        }
        m.reset();
        Ok(m)
    }

    pub fn reset(&mut self) {
        let c = &self.cfg;
        let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
        for (il, st) in self.state.iter_mut().enumerate() {
            *st = State::default();
            if il < c.n_layer && c.recurrent[il] {
                st.conv = vec![0.0; (c.ssm_conv - 1) * channels];
                st.s = vec![0.0; c.ssm_d_inner * c.ssm_d_state];
            }
        }
        if let Some(mt) = &mut self.mtp { (mt.hs, mt.m) = (vec![vec![0.0; c.n_embd]], 0); }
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

    /// Gated DeltaNet of the consecutive tokens `hs` (llama.cpp `build_layer_attn_linear`), before `ssm_out`'s norm.
    fn gdn(&mut self, il: usize, hs: &[&[f32]]) -> Vec<f32> {
        let c = &self.cfg;
        let Mixer::Gdn(w) = &self.layers[il].mixer else { unreachable!() };
        let (dk, nk, nv, kw, eps) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank, c.ssm_conv, c.eps);
        let dv = c.ssm_d_inner / nv;
        let channels = c.ssm_d_inner + 2 * nk * dk;
        let st = &mut self.state[il];
        // The whole layer on the GPU, its state kept there (the gate's factor 2 goes into the norm weights).
        if !self.trace {
            let key = st as *const State as usize + 2;
            let x: Vec<f32> = hs.concat();
            let norm: Vec<f32> = w.norm.iter().map(|v| 2.0 * v).collect();
            if let Some(y) = crate::deepseek::mat::gdn_prompt(key, !st.on_card, false, &[w.qkv, w.z, w.beta, w.alpha, w.out], &x, &w.conv, &w.dt_bias, &w.a, &norm, &mut st.conv, &mut st.s, nk, dk, eps) {
                st.on_card = true;
                return y;
            }
            // ponytail: a failure after the scan started leaves a half-updated card state; it only fails on allocation.
            if st.on_card { st.on_card = !crate::deepseek::mat::gdn_fetch(key, &mut st.conv, &mut st.s); }
        }
        let p = rows(&[w.qkv, w.z, w.beta, w.alpha], hs);
        let mut out = vec![0f32; hs.len() * nv * dv];
        let scale = 1.0 / (dk as f32).sqrt();
        // A prompt chunk scans on the GPU; the norm and gate stay here.
        if hs.len() > 1 && !self.trace {
            if let Some(o) = crate::deepseek::mat::gdn_scan(&p[0], &p[2], &p[3], &w.conv, &w.dt_bias, &w.a, &mut st.conv, &mut st.s, nk, dk, dv, eps) {
                out.par_chunks_exact_mut(dv).zip(o.par_chunks_exact(dv)).enumerate().for_each(|(i, (oh, o))| {
                    rms_norm_w(o, &w.norm, eps, oh);
                    for (x, zz) in oh.iter_mut().zip(&p[1][i * dv..(i + 1) * dv]) { *x *= 2.0 * sigmoid(*zz); }
                });
                return matvec_rows(&w.out, &out.chunks_exact(nv * dv).collect::<Vec<_>>());
            }
        }
        for t in 0..hs.len() {
            let qkv = &p[0][t * channels..(t + 1) * channels];
            let z = &p[1][t * nv * dv..(t + 1) * nv * dv];
            let beta: Vec<f32> = p[2][t * nv..(t + 1) * nv].iter().map(|&b| sigmoid(b)).collect();
            let g: Vec<f32> = p[3][t * nv..(t + 1) * nv].iter().enumerate().map(|(i, &al)| crate::ops::softplus(al + w.dt_bias[i]) * w.a[i]).collect();
            // Causal depthwise conv over [state..., current], then SiLU.
            let mut y = vec![0f32; channels];
            for ch in 0..channels {
                let mut acc = qkv[ch] * w.conv[ch * kw + kw - 1];
                for k in 0..kw - 1 { acc += st.conv[k * channels + ch] * w.conv[ch * kw + k]; }
                y[ch] = silu(acc);
            }
            st.conv.copy_within(channels.., 0);
            st.conv[(kw - 2) * channels..].copy_from_slice(qkv);
            let (q, rest) = y.split_at_mut(nk * dk);
            let (k, v) = rest.split_at_mut(nk * dk);
            for h in q.chunks_exact_mut(dk).chain(k.chunks_exact_mut(dk)) { l2_norm(h, eps); }
            let (q, k, v) = (&*q, &*k, &*v);
            let o = &mut out[t * nv * dv..(t + 1) * nv * dv];
            st.s.par_chunks_exact_mut(dv * dk).zip(o.par_chunks_exact_mut(dv)).enumerate().for_each(|(vh, (sm, oh))| {
                // v-head vh reads k-head vh / (nv / nk) (ggml repeats each k-head for consecutive v-heads)
                let kh = vh / (nv / nk);
                let (qh, khv, vv) = (&q[kh * dk..(kh + 1) * dk], &k[kh * dk..(kh + 1) * dk], &v[vh * dv..(vh + 1) * dv]);
                let decay = g[vh].exp();
                let mut o = vec![0f32; dv];
                for j in 0..dv {
                    let row = &mut sm[j * dk..(j + 1) * dk];
                    for x in row.iter_mut() { *x *= decay; }
                    let sk: f32 = row.iter().zip(khv).map(|(a, b)| a * b).sum();
                    let d = beta[vh] * (vv[j] - sk);
                    for (r, kk) in row.iter_mut().zip(khv) { *r += d * kk; }
                    o[j] = row.iter().zip(qh).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                rms_norm_w(&o, &w.norm, eps, oh);
                for (x, zz) in oh.iter_mut().zip(&z[vh * dv..(vh + 1) * dv]) { *x *= 2.0 * sigmoid(*zz); }
            });
        }
        matvec_rows(&w.out, &out.chunks_exact(nv * dv).collect::<Vec<_>>())
    }

    /// The positions a query at `pos` attends by the lightning indexer, or None for all of them.
    fn select(&self, il: usize, iq: &[f32], iw: &[f32], pos: usize) -> Option<Vec<u32>> {
        let c = &self.cfg;
        if pos < c.idx_top_k { return None; }
        let (hd, ik) = (c.idx_head_dim, &self.state[il].ik);
        let scored: Vec<(f32, u32)> = (0..=pos as u32).into_par_iter().map(|j| {
            let kj = &ik[j as usize * hd..][..hd];
            (iq.chunks_exact(hd).zip(iw).map(|(q, w)| q.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>().max(0.0) * w).sum(), j)
        }).collect();
        let mut sel = top_n(scored, c.idx_top_k);
        sel.sort_unstable();
        Some(sel)
    }

    /// MLA attention of the consecutive tokens `hs` from position `p0` (llama.cpp `build_layer_attn_mla`).
    fn mla(&mut self, il: usize, hs: &[&[f32]], p0: usize) -> Vec<f32> {
        let c = &self.cfg;
        let Mixer::Mla(w) = &self.layers[il].mixer else { unreachable!() };
        let (nt, nh, kd, kl, nr, eps) = (hs.len(), c.n_head, c.k_mla, c.kv_lora, c.n_rot, c.eps);
        let (row, vd) = (kl + nr, c.v_mla);
        let mut ms = vec![w.gate, w.q_a, w.kv_a];
        if let Some(ix) = &w.ix { ms.extend([ix.k, ix.proj]); }
        let p = rows(&ms, hs);
        let alpha_q = (c.n_embd as f32 / c.q_lora as f32).sqrt();
        let alpha_kv = (c.n_embd as f32 / kl as f32).sqrt();
        let qr: Vec<f32> = p[1].par_chunks_exact(c.q_lora).flat_map_iter(|x| w.q_a_norm.apply(x, eps).into_iter().map(|v| v * alpha_q)).collect();
        let qrs: Vec<&[f32]> = qr.chunks_exact(c.q_lora).collect();
        // one decode token past the indexer's window: its indexer query rides with q (one round trip)
        let long: Vec<usize> = (0..nt).filter(|&t| w.ix.is_some() && p0 + t >= c.idx_top_k).collect();
        let (mut q, mut iq) = match &w.ix {
            Some(ix) if nt == 1 && long.len() == 1 => { let mut r = rows(&[w.q_b, ix.q_b], &qrs); let iq = r.pop(); (r.pop().unwrap(), iq) }
            _ => (matvec_rows(&w.q_b, &qrs), None),
        };
        if nt == 1 { self.tr("q", il as i32, &q); }
        let rope = &self.rope;
        let kvs: Vec<f16> = p[2].par_chunks_exact(row).enumerate().flat_map_iter(|(t, kv)| {
            let mut k_pe = kv[kl..].to_vec();
            rope.apply(&mut k_pe, p0 + t, false);
            let lat: Vec<f32> = w.kv_a_norm.apply(&kv[..kl], eps).into_iter().map(|v| v * alpha_kv).collect();
            lat.into_iter().chain(k_pe).map(f16::from_f32).collect::<Vec<_>>()
        }).collect();
        self.state[il].kv.extend(kvs);
        q.par_chunks_exact_mut(nh * kd).enumerate().for_each(|(t, qt)| {
            for h in qt.chunks_exact_mut(kd) { rope.apply(h, p0 + t, false); }
        });
        // indexer keys of these tokens, then each query's selection
        let mut sels: Vec<Option<Vec<u32>>> = vec![None; nt];
        if let Some(ix) = &w.ix {
            let hd = c.idx_head_dim;
            for t in 0..nt {
                let mut ik = vec![0f32; hd];
                rms_norm(&p[3][t * hd..(t + 1) * hd], 1e-6, &mut ik);
                for (x, n) in ik.iter_mut().zip(&ix.k_norm) { *x *= n; }
                rope_neox(&self.rope, &mut ik, p0 + t);
                self.state[il].ik.extend_from_slice(&ik);
            }
            if !long.is_empty() {
                let mut iq = iq.take().unwrap_or_else(|| matvec_rows(&ix.q_b, &long.iter().map(|&t| qrs[t]).collect::<Vec<_>>()));
                let sc = 1.0 / ((hd * c.idx_n_head) as f32).sqrt();
                let nq = c.idx_n_head * hd;
                let rope = &self.rope;
                iq.par_chunks_exact_mut(nq).zip(&long).for_each(|(q, &t)| {
                    for h in q.chunks_exact_mut(hd) { rope_neox(rope, h, p0 + t); }
                });
                let iw: Vec<f32> = long.iter().flat_map(|&t| &p[4][t * c.idx_n_head..(t + 1) * c.idx_n_head]).map(|v| v * sc).collect();
                // On the GPU: the scores of every query over all the keys, then each query's top keys among its own.
                let ik = &self.state[il].ik;
                let key = &self.state[il] as *const _ as usize + 1;
                let gpu = (!self.trace).then(|| crate::deepseek::mat::idx_score(key, p0, ik, &iq, &iw, c.idx_n_head, hd)).flatten();
                if let Some(scores) = gpu {
                    let nk = ik.len() / hd;
                    let got: Vec<Vec<u32>> = long.par_iter().enumerate().map(|(i, &t)| {
                        let mut sel = top_n(scores[i * nk..i * nk + p0 + t + 1].iter().copied().zip(0u32..).collect(), c.idx_top_k);
                        sel.sort_unstable();
                        sel
                    }).collect();
                    for (&t, s) in long.iter().zip(got) { sels[t] = Some(s); }
                } else {
                    for (i, &t) in long.iter().enumerate() {
                        sels[t] = self.select(il, &iq[i * nq..(i + 1) * nq], &iw[i * c.idx_n_head..(i + 1) * c.idx_n_head], p0 + t);
                    }
                }
            }
        }
        let mscale = c.mscale();
        let scale = mscale * mscale / (kd as f32).sqrt();
        let gpu = !self.trace && std::env::var_os("STRATA_GIGA_CPU_ATTN").is_none();
        // Each query's key list for `mla_attn`: its selection, or all its positions when the prompt has a selection.
        let lists = || {
            let ns = sels.iter().enumerate().map(|(t, s)| s.as_ref().map_or(p0 + t + 1, |s| s.len())).max().unwrap();
            let mut idx = vec![0u32; nt * ns];
            let cnt: Vec<i32> = sels.iter().zip(idx.chunks_exact_mut(ns)).enumerate().map(|(t, (s, r))| match s {
                Some(s) => { r[..s.len()].copy_from_slice(s); s.len() as i32 }
                None => { for (i, x) in r[..p0 + t + 1].iter_mut().enumerate() { *x = i as u32; } (p0 + t + 1) as i32 }
            }).collect();
            (idx, ns, cnt)
        };
        let all = sels.iter().all(|s| s.is_none());
        let causal = || (0..nt).map(|t| (p0 + t + 1) as i32).collect::<Vec<i32>>();
        // Absorption, attention and the value maps in one GPU round trip.
        let fused = gpu.then(|| {
            let key = &self.state[il] as *const _ as usize;
            let kc: &[u16] = self.state[il].kv[..(p0 + nt) * row].reinterpret_cast();
            if all { return crate::deepseek::mat::mla_prompt(key, p0, &q, kc, None, &causal(), &w.k_b, &w.v_b, row, scale); }
            let (idx, ns, cnt) = lists();
            crate::deepseek::mat::mla_prompt(key, p0, &q, kc, Some((&idx, ns)), &cnt, &w.k_b, &w.v_b, row, scale)
        }).flatten();
        let mut heads = match fused {
            Some(h) => h,
            None => self.mla_heads(il, &q, &sels, p0, scale, gpu, &lists, &causal),
        };
        if nt == 1 { self.tr("attn_pregate", il as i32, &heads); }
        heads.par_chunks_mut(4096).zip(p[0].par_chunks(4096)).for_each(|(h, g)| for (x, g) in h.iter_mut().zip(g) { *x *= sigmoid(*g); });
        matvec_rows(&w.out, &heads.chunks_exact(nh * vd).collect::<Vec<_>>())
    }

    /// The heads [t][head][vd] of an MLA layer, step by step: absorbed queries, attention (GPU or CPU), value maps.
    #[allow(clippy::too_many_arguments)]
    fn mla_heads(&self, il: usize, q: &[f32], sels: &[Option<Vec<u32>>], p0: usize, scale: f32, gpu: bool, lists: &dyn Fn() -> (Vec<u32>, usize, Vec<i32>), causal: &dyn Fn() -> Vec<i32>) -> Vec<f32> {
        let c = &self.cfg;
        let Mixer::Mla(w) = &self.layers[il].mixer else { unreachable!() };
        let (nt, nh, kd, kl, nr) = (sels.len(), c.n_head, c.k_mla, c.kv_lora, c.n_rot);
        let (nope, row, vd) = (kd - nr, kl + nr, c.v_mla);
        // Absorbed query per head: [k_b q_nope (kl), q_pe (nr)]
        // All heads in one batch (head after head, each on its nt rows).
        let mut qc = vec![0f32; nt * nh * row];
        let x: Vec<f32> = (0..nh).flat_map(|h| (0..nt).flat_map(move |t| (t * nh + h) * kd..(t * nh + h) * kd + nope)).map(|i| q[i]).collect();
        let ys = matvec_rows_many(&w.k_b.iter().map(|m| (*m, nt)).collect::<Vec<_>>(), &x);
        for h in 0..nh {
            let y = &ys[h * nt * kl..(h + 1) * nt * kl];
            for t in 0..nt {
                let dst = &mut qc[(t * nh + h) * row..][..row];
                dst[..kl].copy_from_slice(&y[t * kl..(t + 1) * kl]);
                dst[kl..].copy_from_slice(&q[(t * nh + h) * kd + nope..][..nr]);
            }
        }
        if nt == 1 { self.tr("Qcur", il as i32, &qc); }
        let cache = &self.state[il].kv;
        // On the GPU (`mla_attn`, the queries pre-scaled): each query brings its list of keys when one has a selection.
        let key = &self.state[il] as *const _ as usize;
        let on_gpu = gpu.then(|| {
            let q: Vec<f32> = qc.iter().map(|v| v * scale).collect();
            let kc: &[u16] = cache[..(p0 + nt) * row].reinterpret_cast();
            if sels.iter().all(|s| s.is_none()) { return crate::deepseek::mat::mla_attn(key, p0, &q, kc, None, &causal(), nh, row, kl); }
            let (idx, ns, cnt) = lists();
            crate::deepseek::mat::mla_attn(key, p0, &q, kc, Some((&idx, ns)), &cnt, nh, row, kl)
        }).flatten();
        // Else one task per token and group of 4 heads; V is the first kl dims of each row.
        const G: usize = 4;
        let ast = if on_gpu.is_some() { kl } else { row };
        let att = on_gpu.unwrap_or_else(|| {
        let mut att = vec![0f32; nt * nh * row];
        att.par_chunks_mut(G * row).enumerate().for_each(|(i, o)| {
            let t = i * G / nh;
            let pos = p0 + t;
            let gathered: Vec<f16>;
            let k: &[f16] = match &sels[t] {
                Some(sel) => { gathered = sel.iter().flat_map(|&p| &cache[p as usize * row..][..row]).copied().collect(); &gathered }
                None => &cache[..(pos + 1) * row],
            };
            let nk = k.len() / row;
            let qh = &qc[i * G * row..][..o.len()];
            let mut p = vec![0f32; o.len() / row * nk];
            dots_h(&mut p, scale, k, qh, nk);
            for p in p.chunks_exact_mut(nk) {
                let mx = p.iter().cloned().fold(f32::MIN, f32::max);
                let mut z = 0f32;
                for s in p.iter_mut() { *s = (*s - mx).exp(); z += *s; }
                for s in p.iter_mut() { *s /= z; }
            }
            mix_h(o, &p, k, nk);
        });
        att
        });
        let mut heads = vec![0f32; nt * nh * vd];
        let x: Vec<f32> = (0..nh).flat_map(|h| (0..nt).flat_map(move |t| (t * nh + h) * ast..(t * nh + h) * ast + kl)).map(|i| att[i]).collect();
        let ys = matvec_rows_many(&w.v_b.iter().map(|m| (*m, nt)).collect::<Vec<_>>(), &x);
        for h in 0..nh {
            let y = &ys[h * nt * vd..(h + 1) * nt * vd];
            for t in 0..nt { heads[(t * nh + h) * vd..][..vd].copy_from_slice(&y[t * vd..(t + 1) * vd]); }
        }
        heads
    }

    /// The (gate, up) clamps of layer `il`: routed experts, shared expert / dense FFN.
    fn clamps(&self, il: usize) -> (f32, f32) {
        // The MTP block's FFN is a plain SwiGLU (the clamp arrays have an entry for it all the same).
        if il >= self.cfg.n_layer { return (0.0, 0.0); }
        (self.cfg.clamp_exp.get(il).copied().unwrap_or(0.0), self.cfg.clamp_shexp.get(il).copied().unwrap_or(0.0))
    }

    /// The FFN of 1 to 4 tokens (a decode step, or a step with an MTP draft), [t][n_embd]: the routed experts the
    /// tokens picked run once for all of them. One token takes the plain decode path.
    fn ffn(&self, il: usize, curs: &[Vec<f32>]) -> Vec<f32> {
        let cfg = &self.cfg;
        let (lim, lim_sh) = self.clamps(il);
        let nt = curs.len();
        let xs: Vec<&[f32]> = curs.iter().map(|c| c.as_slice()).collect();
        match &self.layers[il].ffn {
            Ffn::Dense { gate, up, down } if nt == 1 => {
                let y = matvec_many(&[*gate, *up], xs[0], 0);
                let a: Vec<f32> = (0..gate.rows).map(|i| act(y[i], y[gate.rows + i], lim_sh)).collect();
                let mut out = vec![0f32; down.rows];
                down.matvec(&a, &mut out);
                out
            }
            Ffn::Dense { gate, up, down } => swiglu_rows(gate, up, down, &xs, lim_sh),
            Ffn::Moe { gate_inp, bias, gexps, uexps, dexps, gate_sh, up_sh, down_sh } => {
                let ne = cfg.n_expert;
                // The shared expert rides with the routed ones on the GPU (weight 1) when both have the same clamp; a
                // tensor dump keeps it apart.
                let apart = self.trace || std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some() || crate::deepseek::mat::dev_info().is_none() || lim != lim_sh;
                // [router logits], then [shared gate], [shared up] when apart; each [t][rows]
                let y = if apart { rows(&[*gate_inp, *gate_sh, *up_sh], &xs) } else { rows(&[*gate_inp], &xs) };
                if nt == 1 { self.tr("ffn_moe_logits", il as i32, &y[0]); }
                let sels: Vec<Vec<(usize, f32)>> = y[0].chunks_exact(ne).map(|l| route_sigmoid(l, bias, cfg.n_used, cfg.expert_norm, cfg.expert_scale)).collect();
                // The experts of all the tokens, in the order they first appear; `wt` is a token's weight of one.
                let mut ex: Vec<usize> = vec![];
                for &(e, _) in sels.iter().flatten() { if !ex.contains(&e) { ex.push(e); } }
                let wt = |t: usize, e: usize| sels[t].iter().find(|s| s.0 == e).map(|s| s.1);
                if std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
                    for &e in &ex {
                        for m in [gexps, uexps, dexps] { m.prefetch_expert(e, ne); }
                    }
                }
                let nl = dexps.rows / ne;
                // Experts resident in VRAM run on the GPU; of the others the CPU computes `cpu_share` while the GPU
                // uploads and runs the rest (as in `kolibri::forward`).
                let (share, fixed) = self.share(0);
                let on = |m: &Mat<'a>, e: usize| { let x = m.expert_opt(e, ne, true); if x.gpu.is_some() { x } else { x.staged() } };
                // An expert is a hit only when its three matrices are in VRAM (each has its own slot).
                let mats: Vec<[Mat; 3]> = ex.iter().map(|&e| [gexps, uexps, dexps].map(|m| m.expert_opt(e, ne, share == 0.0))).collect();
                let miss = |m: &[Mat; 3]| m.iter().any(|x| x.gpu.is_none());
                let n_miss = mats.iter().filter(|m| miss(m)).count();
                let mut left = (share * n_miss as f32).round() as usize;
                let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
                for (m, &e) in mats.into_iter().zip(&ex) {
                    if miss(&m) && left > 0 {
                        left -= 1;
                        on_cpu.push((gexps.expert_host(e, ne), uexps.expert_host(e, ne), dexps.expert_host(e, ne), e));
                    } else {
                        on_gpu.push((m, e));
                    }
                }
                // Each token runs the experts of `list` it picked (an expert of None, the shared one, with weight 1).
                let per_token = |list: &[(Mat<'a>, Mat<'a>, Mat<'a>, Option<usize>)]| -> Vec<f32> {
                    (0..nt).flat_map(|t| {
                        let mine: Vec<_> = list.iter().filter_map(|&(g, u, d, e)| e.map_or(Some(1.0), |e| wt(t, e)).map(|w| (g, u, d, w))).collect();
                        run_experts(&mine, xs[t], lim, nl)
                    }).collect()
                };
                let cpu_side = || {
                    let t = std::time::Instant::now();
                    if nt == 1 {
                        let list: Vec<_> = on_cpu.iter().map(|&(g, u, d, e)| (g, u, d, Some(e))).collect();
                        return (per_token(&list), t.elapsed().as_secs_f32());
                    }
                    // Each expert read once for the tokens that picked it.
                    let mut mix = vec![0f32; nt * nl];
                    for &(g, u, d, e) in &on_cpu {
                        let ts: Vec<(usize, f32)> = (0..nt).filter_map(|t| wt(t, e).map(|w| (t, w))).collect();
                        let y = swiglu_rows(&g, &u, &d, &ts.iter().map(|&(t, _)| xs[t]).collect::<Vec<_>>(), lim);
                        for (&(t, w), y) in ts.iter().zip(y.chunks_exact(nl)) {
                            for (m, v) in mix[t * nl..(t + 1) * nl].iter_mut().zip(y) { *m += w * v; }
                        }
                    }
                    (mix, t.elapsed().as_secs_f32())
                };
                let gpu_side = || {
                    let t = std::time::Instant::now();
                    let pick = |x: Mat<'a>, m: &Mat<'a>, e: usize| if x.gpu.is_some() { x } else { on(m, e) };
                    let mut list: Vec<_> = on_gpu.iter().map(|&([g, u, d], e)| (pick(g, gexps, e), pick(u, uexps, e), pick(d, dexps, e), Some(e))).collect();
                    if !apart { list.push((*gate_sh, *up_sh, *down_sh, None)); }
                    // One round trip for all of them (gates and ups, clamp, downs), else two a token.
                    if !list.is_empty() && std::env::var_os("STRATA_KOL_NOCHUNK").is_none() {
                        let col = |i: usize| -> Vec<Mat> { list.iter().map(|g| [g.0, g.1, g.2][i]).collect() };
                        if let Some(dy) = crate::deepseek::mat::swiglu_experts(&col(0), &col(1), &col(2), &xs.concat(), nt, lim) {
                            let mut mix = vec![0f32; nt * nl];
                            for (e, d) in list.iter().zip(dy.chunks(nt * nl)) {
                                for (t, (m, d)) in mix.chunks_exact_mut(nl).zip(d.chunks_exact(nl)).enumerate() {
                                    let Some(w) = e.3.map_or(Some(1.0), |e| wt(t, e)) else { continue };
                                    for (m, v) in m.iter_mut().zip(d) { *m += w * v; }
                                }
                            }
                            return (mix, t.elapsed().as_secs_f32());
                        }
                    }
                    (per_token(&list), t.elapsed().as_secs_f32())
                };
                let ((a, tg), (b, tc)) = rayon::join(gpu_side, cpu_side);
                if !fixed && n_miss > 0 { self.balance(0, tg, tc); }
                let mut mix: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
                if !apart { return mix; }
                if nt == 1 { self.tr("ffn_moe_out", il as i32, &mix); }
                let ng = gate_sh.rows;
                for (t, m) in mix.chunks_exact_mut(nl).enumerate() {
                    let a: Vec<f32> = (0..ng).map(|i| act(y[1][t * ng + i], y[2][t * ng + i], lim_sh)).collect();
                    let mut s = vec![0f32; down_sh.rows];
                    down_sh.matvec(&a, &mut s);
                    if nt == 1 { self.tr("ffn_shared", il as i32, &s); }
                    for (m, v) in m.iter_mut().zip(&s) { *m += v; }
                }
                mix
            }
        }
    }

    /// The CPU's share of a layer's VRAM-cache misses, and whether it is fixed (no GPU, or set by the user).
    fn share(&self, i: usize) -> (f32, bool) {
        static FIXED: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let fixed = *FIXED.get_or_init(|| {
            let share = std::env::var("STRATA_DS_CPU_SHARE").ok().and_then(|v| v.parse().ok());
            share.or(std::env::var_os("STRATA_FIXED_EXPERTS").map(|_| 0.0))
        });
        if crate::deepseek::mat::dev_info().is_none() { return (1.0, true); }
        (fixed.unwrap_or(self.cpu_share[i].get()).clamp(0.0, 1.0), fixed.is_some())
    }

    fn balance(&self, i: usize, tg: f32, tc: f32) {
        let c = &self.cpu_share[i];
        if tg + tc > 0.0 { c.set((c.get() + 0.1 * (tg - tc) / (tg + tc)).clamp(0.0, 1.0)); }
    }

    /// `ffn` for the tokens of a prefill chunk, token-major. A routed expert is read once and applied to every token
    /// that picked it; the experts are split between the GPU and the CPU like the misses in `ffn`.
    fn ffn_batch(&self, il: usize, curs: &[Vec<f32>]) -> Vec<f32> {
        let cfg = &self.cfg;
        let (lim, lim_sh) = self.clamps(il);
        let xs: Vec<&[f32]> = curs.iter().map(|c| c.as_slice()).collect();
        let swiglu = swiglu_rows;
        match &self.layers[il].ffn {
            Ffn::Dense { gate, up, down } => swiglu(gate, up, down, &xs, lim_sh),
            Ffn::Moe { gate_inp, bias, gexps, uexps, dexps, gate_sh, up_sh, down_sh } => {
                let ne = cfg.n_expert;
                let (nf, nl) = (gexps.rows / ne, dexps.rows / ne);
                let logits = matvec_rows(gate_inp, &xs);
                let sels: Vec<Vec<(usize, f32)>> = logits.par_chunks_exact(ne).map(|l| route_sigmoid(l, bias, cfg.n_used, cfg.expert_norm, cfg.expert_scale)).collect();
                let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
                for (t, sel) in sels.iter().enumerate() {
                    for (k, &(e, _)) in sel.iter().enumerate() { by_e.entry(e).or_default().push((t, k)); }
                }
                if std::env::var_os("STRATA_DS_NOPREFETCH").is_none() {
                    by_e.keys().collect::<Vec<_>>().par_iter().for_each(|&&e| {
                        for m in [gexps, uexps, dexps] { m.prefetch_expert_whole(e, ne); }
                    });
                }
                let (share, fixed) = self.share(1 + il);
                // A chunk never evicts: its misses stream through `swiglu_chunk`'s slots or run on the CPU, and
                // admitting each would thrash the cache the decode needs (hits fell to 0 with the share at 0).
                let on = |m: &Mat<'a>, e: usize| { let x = m.expert_opt(e, ne, false); if x.gpu.is_some() { x } else { x.staged() } };
                let gates: Vec<(usize, Mat)> = by_e.keys().map(|&e| (e, gexps.expert_opt(e, ne, false))).collect();
                // The CPU takes the misses with the fewest tokens: its time grows with the tokens, while a staged
                // expert costs the GPU mostly its copy.
                let mut misses: Vec<usize> = gates.iter().filter(|g| g.1.gpu.is_none()).map(|g| g.0).collect();
                let n_miss = misses.len();
                misses.sort_by_key(|e| by_e[e].len());
                misses.truncate((share * n_miss as f32).round() as usize);
                let (mut on_gpu, mut on_cpu) = (vec![], vec![]);
                for (e, g) in gates {
                    if g.gpu.is_none() && misses.contains(&e) {
                        on_cpu.push((e, g, uexps.expert_host(e, ne), dexps.expert_host(e, ne)));
                    } else {
                        on_gpu.push((e, if g.gpu.is_some() { g } else { g.staged() }, on(uexps, e), on(dexps, e)));
                    }
                }
                let rows_of = |e: usize| -> Vec<&[f32]> { by_e[&e].iter().map(|&(t, _)| xs[t]).collect() };
                let gpu = || {
                    let t = std::time::Instant::now();
                    // One round trip for all the experts (as in `kolibri::forward`): the per-token weighted sums come
                    // back; the shared expert rides along in slot `n_used` with weight 1 when it has the same clamp.
                    if std::env::var_os("STRATA_KOL_NOCHUNK").is_none() {
                        let sh = (lim == lim_sh).then_some([gate_sh, up_sh, down_sh]);
                        let col = |i: usize| -> Vec<Mat> { on_gpu.iter().map(|g| [g.1, g.2, g.3][i]).chain(sh.map(|s| *s[i])).collect() };
                        let mut pairs: Vec<Vec<(usize, usize, f32)>> = on_gpu.iter().map(|(e, ..)| by_e[e].iter().map(|&(t, k)| (t, k, sels[t][k].1)).collect()).collect();
                        if sh.is_some() { pairs.push((0..xs.len()).map(|t| (t, cfg.n_used, 1.0)).collect()); }
                        if !col(0).is_empty() && let Some(sum) = swiglu_chunk(&col(0), &col(1), &col(2), &pairs, &xs.concat(), cfg.n_used + 1, lim) {
                            return (vec![], Some((sum, sh.is_some())), t.elapsed().as_secs_f32());
                        }
                    }
                    let n_of = |e: &usize| by_e[e].len();
                    let mut x = Vec::with_capacity(2 * on_gpu.iter().map(|(e, ..)| n_of(e)).sum::<usize>() * cfg.n_embd);
                    for (e, ..) in &on_gpu {
                        for _ in 0..2 { for &(t, _) in &by_e[e] { x.extend_from_slice(xs[t]); } }
                    }
                    let y = matvec_rows_many(&on_gpu.iter().flat_map(|(e, g, u, _)| [(*g, n_of(e)), (*u, n_of(e))]).collect::<Vec<_>>(), &x);
                    let mut a = Vec::with_capacity(y.len() / 2);
                    let mut at = 0;
                    for (e, ..) in &on_gpu {
                        let n = n_of(e) * nf;
                        a.extend(y[at..at + n].iter().zip(&y[at + n..at + 2 * n]).map(|(g, u)| act(*g, *u, lim)));
                        at += 2 * n;
                    }
                    let dy = matvec_rows_many(&on_gpu.iter().map(|(e, _, _, d)| (*d, n_of(e))).collect::<Vec<_>>(), &a);
                    let mut at = 0;
                    let out: Vec<(usize, Vec<f32>)> = on_gpu.iter().map(|(e, ..)| { at += n_of(e) * nl; (*e, dy[at - n_of(e) * nl..at].to_vec()) }).collect();
                    (out, None, t.elapsed().as_secs_f32())
                };
                let cpu = || {
                    let t = std::time::Instant::now();
                    let out: Vec<(usize, Vec<f32>)> = on_cpu.par_iter().map(|(e, g, u, d)| (*e, swiglu(g, u, d, &rows_of(*e), lim))).collect();
                    (out, t.elapsed().as_secs_f32())
                };
                let ((a, gsum, tg), (b, tc)) = rayon::join(gpu, cpu);
                if !fixed && n_miss > 0 { self.balance(1 + il, tg, tc); }
                // Each token sums its experts in its own selection order, as `ffn` does; the shared expert is added last.
                let mut ds: Vec<Vec<&[f32]>> = sels.iter().map(|s| vec![&[][..]; s.len()]).collect();
                for (e, dy) in a.iter().chain(&b) {
                    for (&(t, k), d) in by_e[e].iter().zip(dy.chunks_exact(nl)) { ds[t][k] = d; }
                }
                let mut mix = if gsum.as_ref().is_some_and(|g| g.1) { vec![0f32; xs.len() * nl] } else { swiglu(gate_sh, up_sh, down_sh, &xs, lim_sh) };
                mix.par_chunks_exact_mut(nl).enumerate().for_each(|(t, m)| {
                    let mut sum = vec![0f32; nl];
                    // An expert of the device's chunk has no row here: its weighted output is in `gsum`.
                    for (d, &(_, w)) in ds[t].iter().zip(&sels[t]).filter(|(d, _)| !d.is_empty()) {
                        for j in 0..nl { sum[j] += w * d[j]; }
                    }
                    if let Some((g, _)) = &gsum { for j in 0..nl { sum[j] += g[t * nl + j]; } }
                    for j in 0..nl { m[j] += sum[j]; }
                });
                mix
            }
        }
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> {
        self.forward(&[tok], true)
    }

    /// Run `toks` through the model; logits only for the last one. All but the last go in chunks of
    /// `STRATA_DS_CHUNK` tokens (default 1024, or 1 with a tensor dump).
    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let Some((&last, head)) = toks.split_last() else { return vec![] };
        let dump = self.trace || std::env::var_os("STRATA_DS_DUMP").or_else(|| std::env::var_os("STRATA_DUMP")).is_some();
        let chunk: usize = std::env::var("STRATA_DS_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(if dump { 1 } else { 1024 });
        for c in head.chunks(chunk.max(1)) {
            if crate::serve::prefill_cancelled() { return vec![]; }
            self.forward(c, false);
            crate::term::prefilled(c.len());
        }
        self.step(last)
    }

    /// Layer-major pass over consecutive tokens; the logits of the last one when `want`.
    fn forward(&mut self, toks: &[u32], want: bool) -> Vec<f32> {
        let xs = self.trunk(toks);
        let eps = self.cfg.eps;
        if self.mtp.is_none() {
            return if want { self.head(&self.out_norm.apply(&xs[xs.len() - 1], eps)) } else { vec![] };
        }
        // The MTP block reads every normed row; it runs once a few have gathered (a draft takes the rest).
        let hn: Vec<Vec<f32>> = xs.par_iter().map(|x| self.out_norm.apply(x, eps)).collect();
        let logits = if want { self.head(&hn[hn.len() - 1]) } else { vec![] };
        let mt = self.mtp.as_mut().unwrap();
        mt.hs.extend(hn);
        if mt.hs.len() > 3 { self.feed(); }
        logits
    }

    /// The trunk over consecutive tokens, layer by layer: the rows after the last layer, before the output norm.
    fn trunk(&mut self, toks: &[u32]) -> Vec<Vec<f32>> {
        let t0 = std::time::Instant::now();
        let (n, nt) = (self.cfg.n_embd, toks.len());
        let p0 = self.toks.len();
        self.toks.extend_from_slice(toks);
        let mut xs: Vec<Vec<f32>> = toks.iter().map(|&t| {
            let mut emb = vec![0f32; n];
            self.tok_embd.row_into(t as usize, &mut emb);
            emb
        }).collect();
        let mut tm = [0f64; 3];
        for il in 0..self.cfg.n_layer {
            for (a, b) in tm.iter_mut().zip(self.layer(il, &mut xs, p0)) { *a += b; }
        }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            use std::sync::atomic::Ordering::Relaxed;
            let ex = &crate::deepseek::mat::EX_LOOKUPS;
            eprintln!("PROF {nt} at {p0}: {:.0} ms (attn {:.0} of it mla {:.0}, ffn {:.0}), expert cache hit {} miss {}, cpu share {:.2} (prefill: mean of the layers)",
                t0.elapsed().as_secs_f64() * 1e3, tm[0] * 1e3, tm[1] * 1e3, tm[2] * 1e3, ex[0].swap(0, Relaxed), ex[1].swap(0, Relaxed), if nt > 1 { self.cpu_share[1..].iter().map(|c| c.get()).sum::<f32>() / (self.cpu_share.len() - 1) as f32 } else { self.cpu_share[0].get() });
        }
        xs
    }

    /// Layer `il` on the rows `xs` of consecutive tokens from position `p0`, in place. Returns the seconds of the
    /// attention (with its norms and residual), of the MLA in it, and of the FFN.
    fn layer(&mut self, il: usize, xs: &mut [Vec<f32>], p0: usize) -> [f64; 3] {
        let (n, nt, eps) = (self.cfg.n_embd, xs.len(), self.cfg.eps);
        let t = std::time::Instant::now();
        let mut t_mla = 0.0;
        let hs: Vec<Vec<f32>> = xs.par_iter().map(|x| self.layers[il].attn_norm.apply(x, eps)).collect();
        if nt == 1 { self.tr("attn_norm", il as i32, &hs[0]); }
        let hr: Vec<&[f32]> = hs.iter().map(|h| h.as_slice()).collect();
        let att = if matches!(self.layers[il].mixer, Mixer::Gdn(_)) { self.gdn(il, &hr) } else { let t = std::time::Instant::now(); let a = self.mla(il, &hr, p0); t_mla = t.elapsed().as_secs_f64(); a };
        if nt == 1 { self.tr("attn_out", il as i32, &att); }
        xs.par_iter_mut().zip(att.par_chunks_exact(n)).for_each(|(x, a)| {
            for (x, a) in x.iter_mut().zip(self.layers[il].post_attn_norm.apply(a, eps)) { *x += a; }
        });
        if nt == 1 { self.tr("attn_residual", il as i32, &xs[0]); }
        let t_attn = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        let hs: Vec<Vec<f32>> = xs.par_iter().map(|x| self.layers[il].ffn_norm.apply(x, eps)).collect();
        if nt == 1 { self.tr("ffn_norm", il as i32, &hs[0]); }
        // A few tokens with MTP (a draft check) go the decode way: each picked expert once for all of them.
        let f = if nt == 1 || (nt <= 4 && self.mtp.is_some()) { self.ffn(il, &hs) } else { self.ffn_batch(il, &hs) };
        if nt == 1 { self.tr("ffn_out", il as i32, &f); }
        xs.par_iter_mut().zip(f.par_chunks_exact(n)).for_each(|(x, a)| {
            for (x, a) in x.iter_mut().zip(self.layers[il].post_ffw_norm.apply(a, eps)) { *x += a; }
        });
        if nt == 1 { self.tr("l_out", il as i32, &xs[0]); }
        [t_attn, t_mla, t.elapsed().as_secs_f64()]
    }

    /// The soft-capped logits of a row after the output norm.
    fn head(&self, cur: &[f32]) -> Vec<f32> {
        self.tr("result_norm", -1, cur);
        let mut logits = vec![0f32; self.out_w.rows];
        self.out_w.matvec(cur, &mut logits);
        let cap = self.cfg.softcap;
        if cap > 0.0 { for l in logits.iter_mut() { *l = (*l / cap).tanh() * cap; } }
        self.tr("result_output", -1, &logits);
        logits
    }

    /// Whether `draft` and `verify` can run: the MTP block is loaded and every DeltaNet layer has its matrices in VRAM
    /// of the first GPU (else `gdn_prompt` keeps no state to step back to).
    pub fn mtp_ready(&self) -> bool {
        use crate::deepseek::mat::dev::{STAGED, gpu_of};
        let first = |m: &Mat<'a>| m.gpu.is_some_and(|i| i != STAGED && gpu_of(i) == 0);
        self.mtp.is_some() && self.layers.iter().all(|l| match &l.mixer {
            Mixer::Gdn(w) => [w.qkv, w.z, w.beta, w.alpha, w.out].iter().all(first),
            Mixer::Mla(_) => true,
        })
    }

    /// Feed the MTP block every gathered row but the last (that one waits for its next token).
    fn feed(&mut self) {
        let mt = self.mtp.as_mut().unwrap();
        let mut hs = std::mem::take(&mut mt.hs);
        let last = hs.pop().unwrap();
        let toks = self.toks[mt.m..].to_vec();
        self.mtp_run(&hs, &toks, false);
        self.mtp.as_mut().unwrap().hs.push(last);
    }

    /// The MTP block on positions m.. (row h[t - 1] and token t each); the head's logits of the last when `want`.
    fn mtp_run(&mut self, hs: &[Vec<f32>], toks: &[u32], want: bool) -> Vec<f32> {
        assert_eq!(hs.len(), toks.len());
        let (n, eps, il) = (self.cfg.n_embd, self.cfg.eps, self.cfg.n_layer);
        let Some(mt) = &self.mtp else { return vec![] };
        let cat: Vec<Vec<f32>> = hs.par_iter().zip(toks.par_iter()).map(|(h, &t)| {
            let mut e = vec![0f32; n];
            mt.embed.row_into(t as usize, &mut e);
            let mut x = mt.enorm.apply(&e, eps);
            x.extend(mt.hnorm.apply(h, eps));
            x
        }).collect();
        let y = matvec_rows(&mt.eh_proj, &cat.iter().map(|c| c.as_slice()).collect::<Vec<_>>());
        let p0 = mt.m;
        let mut xs: Vec<Vec<f32>> = y.chunks_exact(n).map(|r| r.to_vec()).collect();
        self.layer(il, &mut xs, p0);
        let mt = self.mtp.as_mut().unwrap();
        mt.m += toks.len();
        if !want { return vec![]; }
        let cur = mt.head_norm.apply(&xs[xs.len() - 1], eps);
        let mut logits = vec![0f32; mt.head.rows];
        mt.head.matvec(&cur, &mut logits);
        logits
    }

    /// The MTP head's greedy guess at the token after `next` (the token the trunk takes next). Call `verify` (or
    /// `step(next)`) after it.
    pub fn draft(&mut self, next: u32) -> u32 {
        let mt = self.mtp.as_mut().unwrap();
        let hs = std::mem::take(&mut mt.hs);
        let mut toks = self.toks[mt.m..].to_vec();
        toks.push(next);
        let mut logits = self.mtp_run(&hs, &toks, true);
        crate::grammar::greedy(&mut None, &mut logits)
    }

    /// `next` and the draft `d` through the trunk at once. Returns whether `d` is the greedy token after `next`, and
    /// the logits after the last token kept: `d` when it is, else `next` (`d` is taken back out of the caches).
    pub fn verify(&mut self, next: u32, d: u32) -> (bool, Vec<f32>) {
        let (p, eps) = (self.toks.len(), self.cfg.eps);
        let xs = self.trunk(&[next, d]);
        let nl = self.cfg.n_layer;
        // A DeltaNet state steps back only on the card (`gdn_prompt` keeps the state after `next`).
        if (0..nl).any(|il| self.cfg.recurrent[il] && !self.state[il].on_card) { return (false, self.rebuild(p + 1)); }
        let hn: Vec<Vec<f32>> = xs.par_iter().map(|x| self.out_norm.apply(x, eps)).collect();
        let mut l0 = self.head(&hn[0]);
        self.drafts.0 += 1;
        if crate::grammar::greedy(&mut None, &mut l0) == d {
            self.drafts.1 += 1;
            let l1 = self.head(&hn[1]);
            self.mtp.as_mut().unwrap().hs.extend(hn);
            return (true, l1);
        }
        self.toks.truncate(p + 1);
        let (row, hd) = (self.cfg.kv_lora + self.cfg.n_rot, self.cfg.idx_head_dim);
        let mut ok = true;
        for il in 0..nl {
            let st = &mut self.state[il];
            if self.cfg.recurrent[il] {
                ok &= crate::deepseek::mat::gdn_rollback(&*st as *const State as usize + 2, st.s.len() + st.conv.len());
            } else {
                // The card copies follow the host rows (`rows_on_card` uploads from the first new one).
                st.kv.truncate((p + 1) * row);
                st.ik.truncate((p + 1) * hd);
            }
        }
        if !ok { return (false, self.rebuild(p + 1)); }
        self.mtp.as_mut().unwrap().hs.push(hn.into_iter().next().unwrap());
        (false, l0)
    }

    /// The caches again from the first `p` tokens, with MTP off from now on (a draft could not be taken back).
    /// Returns the logits after the last.
    fn rebuild(&mut self, p: usize) -> Vec<f32> {
        crate::say!("warning: gigachat4: an MTP draft could not be rolled back; decoding without MTP");
        let toks = self.toks[..p].to_vec();
        self.mtp = None;
        self.reset();
        self.prefill(&toks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gated_norm_and_l2() {
        // rank 1: up = [1, 0], down = [[0], [1]]; x = [3, 4] → rms = sqrt(12.5)
        let g = GNorm { w: vec![1.0, 1.0], up: vec![1.0, 0.0], down: vec![0.0, 1.0] };
        let y = g.apply(&[3.0, 4.0], 0.0);
        let r = 12.5f32.sqrt();
        let (c0, c1) = (3.0 / r, 4.0 / r);
        let h = silu(c0);
        assert!((y[0] - c0 * 2.0 * 0.5).abs() < 1e-6 && (y[1] - c1 * 2.0 * sigmoid(h)).abs() < 1e-6, "{y:?}");
        let mut v = [3.0, 4.0];
        l2_norm(&mut v, 0.0);
        assert!((v[0] - 0.6).abs() < 1e-6 && (v[1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn neox_rope_rotates_the_first_dims() {
        let rope = Rope::new(10000.0, 1.0, 0.0, 4, 4096, 32.0, 1.0);
        let mut x = [1.0, 2.0, 0.0, 0.0, 7.0, 8.0];
        rope_neox(&rope, &mut x, 1);
        assert!((x[0] - 1f32.cos()).abs() < 1e-6 && (x[2] - 1f32.sin()).abs() < 1e-6);
        assert!((x[1] - 2.0 * 0.01f32.cos()).abs() < 1e-6 && (x[3] - 2.0 * 0.01f32.sin()).abs() < 1e-6);
        assert_eq!(x[4..], [7.0, 8.0]);
    }

    #[test]
    fn top_n_ties_to_the_lower_index() {
        assert_eq!(top_n(vec![(1.0, 0), (2.0, 1), (2.0, 2), (0.5, 3)], 2), [1, 2]);
        assert_eq!(top_n(vec![(1.0, 0), (1.0, 1), (1.0, 2)], 2), [0, 1]);
    }

    #[test]
    fn routing_normalises_then_scales() {
        let r = route_sigmoid(&[0.0, 0.0, 10.0], &[1.0, 0.0, 0.0], 2, true, 2.5);
        assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [0, 2]);
        assert!((r[0].1 + r[1].1 - 2.5).abs() < 1e-6);
        assert!((act(20.0, 20.0, 10.0) - swiglu_clamp(10.0, 10.0, 10.0)).abs() < 1e-6);
    }
}
