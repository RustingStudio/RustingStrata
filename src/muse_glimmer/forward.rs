//! Muse Glimmer 1.5 text forward, mirroring llama.cpp `src/models/muse-glimmer.cpp`.
//! Dense transformer: pre/post RMS norms around attention and FFN, gated attention, QK-norm, NORM RoPE on the
//! sliding-window layers only, `[L,L,L,G]` attention pattern, final logit scaling and tanh softcap.
use super::dev::{LayerRef, MuseDev};
use crate::deepseek::mat::{Mat, matvec_rows};
use crate::deepseek::ops::{rms_norm, rms_norm_w};
use crate::gguf::Gguf;
use crate::ops::{sigmoid, silu};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

#[path = "forward/talk.rs"]
pub mod talk;

pub const ARCH: &str = "muse-glimmer";

#[derive(Debug, Clone)]
pub struct MuseConfig {
    pub n_layer: usize,
    pub n_ctx: usize,
    pub n_ctx_train: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub post_eps: f32,
    pub rope_base: f32,
    pub window: usize,
    /// Per layer: sliding-window attention (the others see the whole context).
    pub swa: Vec<bool>,
    /// Per layer: apply RoPE (the local layers; global layers have none).
    pub rope: Vec<bool>,
    pub softcap: f32,
    pub logit_scale: f32,
    pub n_expert: usize,
}

// Every local layer and head uses the same angles for a given token.
fn rope_table(p0: usize, nt: usize, hd: usize, base: f32) -> Vec<(f32, f32)> {
    let freq: Vec<_> = (0..hd / 2).map(|i| (base as f64).powf(-2.0 * i as f64 / hd as f64)).collect();
    let mut table = Vec::with_capacity(nt * freq.len());
    for pos in p0..p0 + nt {
        for &f in &freq {
            let theta = pos as f64 * f;
            table.push((theta.sin() as f32, theta.cos() as f32));
        }
    }
    table
}

fn rotate(head: &mut [f32], angles: &[(f32, f32)]) {
    for (pair, &(s, c)) in head.chunks_exact_mut(2).zip(angles) {
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * c - b * s;
        pair[1] = a * s + b * c;
    }
}

impl MuseConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == ARCH, "architecture '{arch}' is not {ARCH}");
        let k = |s: &str| format!("{ARCH}.{s}");
        let u = |s: &str| -> Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let n_layer = u("block_count")?;
        let mut swa: Vec<bool> = g.get(&k("attention.sliding_window_pattern")).ok()
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x != 0).collect())
            .unwrap_or_default();
        if swa.is_empty() { swa = (0..n_layer).map(|i| i % 4 != 3).collect(); }
        ensure!(swa.len() == n_layer, "attention.sliding_window_pattern has {} entries for {n_layer} layers", swa.len());
        let rope = swa.clone();
        let n_head = u("attention.head_count")?;
        let n_head_kv = u("attention.head_count_kv")?;
        let head_dim = u("attention.key_length")?;
        ensure!(n_head > 0 && n_head_kv > 0 && n_head % n_head_kv == 0, "bad head counts {n_head}/{n_head_kv}");
        ensure!(u("attention.value_length")? == head_dim, "key and value head widths differ");
        ensure!(head_dim > 0 && head_dim % 2 == 0, "invalid Muse head width {head_dim}");
        let n_vocab = *g.tensors.get("token_embd.weight").and_then(|t| t.dims.get(1))
            .context("expected a token_embd.weight matrix")? as usize;
        let n_ctx_train = g.get(&k("context_length")).ok().and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(1_048_576);
        let out = Self {
            n_layer,
            n_ctx: crate::ctx_limit(n_ctx_train),
            n_ctx_train,
            n_embd: u("embedding_length")?,
            n_ff: u("feed_forward_length")?,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            eps: f("attention.layer_norm_rms_epsilon")?,
            post_eps: 1e-8,
            rope_base: f("rope.freq_base")?,
            window: u("attention.sliding_window")?,
            swa,
            rope,
            softcap: g.get(&k("final_logit_softcapping")).ok().and_then(|v| v.as_f32()).unwrap_or(0.0),
            logit_scale: g.get(&k("logit_scale")).ok().and_then(|v| v.as_f32()).unwrap_or(1.0),
            n_expert: 0,
        };
        ensure!(out.window >= 1 && out.n_embd > 0 && out.n_ff > 0 && n_vocab > 0 && n_layer > 0, "bad Muse Glimmer hyperparameters");
        out.validate_shapes(g)?;
        Ok(out)
    }

    // Reject incompatible conversions before loading device weights or slicing the KV rows.
    fn validate_shapes(&self, g: &Gguf) -> Result<()> {
        let check = |name: &str, dims: &[u64]| -> Result<()> {
            let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
            ensure!(shape_matches(&t.dims, dims), "{name}: expected {dims:?}, got {:?}", t.dims);
            Ok(())
        };
        let (n, v, f, d) = (self.n_embd as u64, self.n_vocab as u64, self.n_ff as u64, self.head_dim as u64);
        let q = d.checked_mul(self.n_head as u64).context("invalid attention width")?;
        let kv = d * self.n_head_kv as u64;
        check("token_embd.weight", &[n, v])?;
        check("output.weight", &[n, v])?;
        check("output_norm.weight", &[n])?;
        for i in 0..self.n_layer {
            for name in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
                check(&format!("blk.{i}.{name}.weight"), &[n])?;
            }
            for name in ["attn_q_norm", "attn_k_norm"] {
                check(&format!("blk.{i}.{name}.weight"), &[d])?;
            }
            for (name, cols, rows) in [
                ("attn_q", n, q), ("attn_k", n, kv), ("attn_v", n, kv), ("attn_gate", n, q),
                ("attn_output", q, n), ("ffn_gate", n, f), ("ffn_up", n, f), ("ffn_down", f, n),
            ] {
                check(&format!("blk.{i}.{name}.weight"), &[cols, rows])?;
            }
        }
        Ok(())
    }
}

// Keep required singleton axes, ignoring only padding beyond the expected rank.
fn shape_matches(stored: &[u64], expected: &[u64]) -> bool {
    stored.strip_prefix(expected).is_some_and(|tail| tail.iter().all(|&d| d == 1))
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wq: Mat<'a>,
    wk: Mat<'a>,
    wv: Mat<'a>,
    wgate: Mat<'a>,
    wo: Mat<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Mat<'a>,
    ffn_up: Mat<'a>,
    ffn_down: Mat<'a>,
    post_ffw_norm: Vec<f32>,
}

fn vec_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    Ok(crate::weights::Tensor { ty: crate::quant::GgmlType::from_u32(t.ty)?, cols: t.dims[0] as usize,
        rows: t.dims.iter().skip(1).product::<u64>() as usize, data: g.bytes(t), scale: 1.0 }.to_f32())
}

pub struct MuseModel<'a> {
    pub cfg: MuseConfig,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    layers: Vec<Layer<'a>>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    /// Absolute position of row 0 of each layer's K/V cache (sliding-window layers drop old rows).
    cache_base: Vec<usize>,
    pub toks: Vec<u32>,
    capture_layers: Vec<usize>,
    pending_feats: Vec<Vec<f32>>,
    /// Set when the whole model runs on the GPU; the K/V caches above then stay empty.
    dev: Option<MuseDev>,
    /// For `talk`: where the last prompt ended, rows the sliding-window layers gave up, whose conversation it is, and whether it can go on.
    end: usize,
    marks: Vec<talk::Mark>,
    owner: u64,
    keeps: bool,
    /// No features for a drafter: none drafts in this reply.
    pub mute: bool,
    /// The second conversation (`open_second`).
    side: Option<Side>,
}

/// What `MuseModel` holds of a conversation beside its K/V rows on the GPU.
#[derive(Default)]
struct Side { toks: Vec<u32>, pending_feats: Vec<Vec<f32>>, end: usize, marks: Vec<talk::Mark>, owner: u64, keeps: bool, mute: bool }

#[derive(Clone, Copy, PartialEq, Eq)]
enum Want { None, Last, All }

/// Share one upload and readback across projections with the same input.
/// On a partially offloaded layer keep CPU matrices batched and split only
/// the resident matrices into decode-sized launches during verification.
/// Up to four rows take the decode kernels either way, so a decode step shares its round trip too.
fn project<const N: usize>(ms: [Mat; N], x: &[f32], nt: usize, verify: bool) -> [Vec<f32>; N] {
    use crate::deepseek::mat::dev;
    let decode = verify || nt <= 4;
    if ms.iter().all(|m| !m.host_only())
        && let Some(device) = dev::get()
        && let Some(mut buf) = device.lock().unwrap().rows_sets(&ms.map(|m| (m, 0)), x, nt, decode)
    {
        let mut out = std::array::from_fn(|_| Vec::new());
        for i in (1..N).rev() {
            out[i] = buf.split_off(buf.len() - nt * ms[i].rows);
        }
        out[0] = buf;
        return out;
    }
    let inputs: Vec<_> = x.chunks_exact(ms[0].cols).collect();
    ms.map(|m| {
        if verify && nt > 4 && !m.host_only() {
            inputs.chunks(4).flat_map(|rows| matvec_rows(&m, rows)).collect()
        } else {
            matvec_rows(&m, &inputs)
        }
    })
}

/// down (silu(gate x) * up x): on the device in one round trip when it holds all three matrices.
fn ffn(gate: Mat, up: Mat, down: Mat, x: &[f32], nt: usize, verify: bool) -> Vec<f32> {
    if [gate, up, down].iter().all(|m| !m.host_only())
        && let Some(device) = crate::deepseek::mat::dev::get()
        && let Some(y) = device.lock().unwrap().swiglu_dense(&gate, &up, &down, x, nt, verify)
    {
        return y;
    }
    let [mut g, u] = project([gate, up], x, nt, verify);
    g.par_iter_mut().zip(&u).for_each(|(g, u)| *g = silu(*g) * u);
    let [y] = project([down], &g, nt, verify);
    y
}

/// Query heads one attention task takes: a whole K/V group, which reads each key once for all its heads, or a part of
/// it when the step has fewer groups than the pool has threads (one token of a two-K/V-head model has two).
fn heads_per_task(rep: usize, groups: usize, threads: usize) -> usize {
    let want = (rep * groups / threads).clamp(1, rep);
    (1..=want).rev().find(|w| rep % w == 0).unwrap_or(1)
}

fn layer_refs<'m, 'a>(layers: &'m [Layer<'a>]) -> Vec<LayerRef<'m, 'a>> {
    layers.iter().map(|l| LayerRef {
        ms: [&l.wq, &l.wk, &l.wv, &l.wgate, &l.wo, &l.ffn_gate, &l.ffn_up, &l.ffn_down],
        norms: [&l.attn_norm, &l.q_norm, &l.k_norm, &l.post_attn_norm, &l.ffn_norm, &l.post_ffw_norm],
    }).collect()
}

/// Prompt tokens a forward pass takes.
pub(super) fn prompt_chunk() -> usize {
    std::env::var("STRATA_MUSE_CHUNK").ok().or_else(|| std::env::var("STRATA_DS_CHUNK").ok())
        .and_then(|v| v.parse::<usize>().ok()).unwrap_or(256).max(1)
}

impl<'a> MuseModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = MuseConfig::from_gguf(g)?;
        let scr_bytes = super::dev::scratch_bytes(&cfg, prompt_chunk());
        let mat_names = [
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
            "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        ];
        let layer_sizes: Vec<usize> = (0..cfg.n_layer).map(|il| {
            mat_names.iter().filter_map(|n| g.tensors.get(&format!("blk.{il}.{n}")).map(|t| g.bytes(t).len())).sum()
        }).collect();
        let out_bytes = g.tensors.get("output.weight").map_or(0, |t| g.bytes(t).len());
        if let Some(d) = crate::deepseek::mat::dev::get() {
            let mut d = d.lock().unwrap();
            for p in 0..d.part_count() { d.reserve_scratch_on(p, scr_bytes); }
            let mut all_sizes = layer_sizes.clone();
            all_sizes.push(out_bytes);
            d.split_layers(&all_sizes);
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (il, &layer_bytes) in layer_sizes.iter().enumerate() {
            let part = crate::deepseek::mat::dev::get().map(|d| d.lock().unwrap().pick_group(layer_bytes));
            let m = |n: &str| {
                let name = format!("blk.{il}.{n}");
                let res = match part {
                    Some(p) => Mat::load_on(g, &name, p),
                    None => Mat::load(g, &name),
                };
                res.with_context(|| name)
            };
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            layers.push(Layer {
                attn_norm: v("attn_norm.weight")?,
                wq: m("attn_q.weight")?,
                wk: m("attn_k.weight")?,
                wv: m("attn_v.weight")?,
                wgate: m("attn_gate.weight")?,
                wo: m("attn_output.weight")?,
                q_norm: v("attn_q_norm.weight")?,
                k_norm: v("attn_k_norm.weight")?,
                post_attn_norm: v("post_attention_norm.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                ffn_gate: m("ffn_gate.weight")?,
                ffn_up: m("ffn_up.weight")?,
                ffn_down: m("ffn_down.weight")?,
                post_ffw_norm: v("post_ffw_norm.weight")?,
            });
        }
        let n = cfg.n_layer;
        let out_w = if let Some(d) = crate::deepseek::mat::dev::get() {
            let p = d.lock().unwrap().pick_group(out_bytes);
            Mat::load_on(g, "output.weight", p)?
        } else {
            Mat::load(g, "output.weight")?
        };
        let mut m = Self {
            tok_embd: Mat::load_host(g, "token_embd.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w,
            layers,
            k_cache: (0..n).map(|_| Vec::new()).collect(),
            v_cache: (0..n).map(|_| Vec::new()).collect(),
            cache_base: vec![0; n],
            toks: Vec::new(),
            capture_layers: Vec::new(),
            pending_feats: Vec::new(),
            dev: None,
            end: 0,
            marks: Vec::new(),
            owner: 0,
            keeps: false,
            mute: false,
            side: None,
            cfg,
        };
        if let Some(d) = crate::deepseek::mat::dev::get() {
            let d = d.lock().unwrap();
            m.dev = MuseDev::new(&d, &m.cfg, &layer_refs(&m.layers), &m.out_w, &m.out_norm, prompt_chunk());
            if let Some(md) = &m.dev {
                crate::say!("Muse Glimmer GPU attention enabled: {}", md.summary());
            } else {
                crate::say!("attention runs on the CPU: not every layer is in VRAM, or the backend has no kernels for it");
            }
        }
        Ok(m)
    }

    pub fn set_capture_layers(&mut self, layers: Vec<usize>) {
        self.capture_layers = layers;
        self.pending_feats.clear();
    }

    pub fn take_pending_feats(&mut self) -> Vec<Vec<f32>> { std::mem::take(&mut self.pending_feats) }

    /// The captured positions that no one has taken.
    pub fn feats(&self) -> usize { self.pending_feats.len() }

    /// Raw token embedding (DFlash's anchor token; the target's embedding norm is not applied here).
    pub fn embed_tok(&self, tok: u32, out: &mut [f32]) {
        self.tok_embd.row_into(tok as usize, out);
    }

    /// Target lm_head rows without the logit scale / softcap (DFlash selector input).
    pub fn lm_head_rows(&self, xs: &[&[f32]]) -> Vec<f32> { matvec_rows(&self.out_w, xs) }

    pub fn reset(&mut self) {
        for k in &mut self.k_cache { k.clear(); }
        for v in &mut self.v_cache { v.clear(); }
        self.cache_base.fill(0);
        self.toks.clear();
        self.pending_feats.clear();
        self.marks.clear();
        self.end = 0;
        self.mute = false;
        if let (Some(m), Some(d)) = (&mut self.dev, crate::deepseek::mat::dev::get()) { m.reset(&d.lock().unwrap(), &self.cfg); }
    }

    /// Whether the live KV cache holds every row needed to rewind cleanly to `keep` tokens.
    pub fn can_rewind(&self, keep: usize) -> bool {
        if keep == 0 || keep > self.toks.len() { return false; }
        if let Some(dev) = &self.dev {
            let base = dev.swa_base();
            base == 0 || keep >= base.saturating_add(self.cfg.window)
        } else {
            self.cfg.swa.iter().zip(&self.cache_base).all(|(&swa, &b)| !swa || b == 0 || keep >= b.saturating_add(self.cfg.window))
        }
    }

    /// Rewind the KV cache to `keep` tokens when SWA invariants hold; otherwise reset completely and return false.
    pub fn rewind(&mut self, keep: usize) -> bool {
        if !self.can_rewind(keep) {
            self.reset();
            return false;
        }
        self.toks.truncate(keep);
        self.pending_feats.clear();
        if self.dev.is_none() {
            let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
            for il in 0..self.cfg.n_layer {
                let rows = keep - self.cache_base[il];
                self.k_cache[il].truncate(rows * kvw);
                self.v_cache[il].truncate(rows * kvw);
            }
        }
        true
    }

    /// Reuse as much of the cached token prefix as safely possible for `ids`, returning the number of cached tokens kept.
    /// Always leaves at least 1 token in `ids[keep..]` so the caller can compute next-token logits.
    pub fn reuse_prefix(&mut self, ids: &[u32], allow_rewind: bool) -> usize {
        self.mute = false;
        if !self.toks.is_empty() && self.toks.len() < ids.len() && ids.starts_with(&self.toks) {
            return self.toks.len();
        }
        if allow_rewind {
            let limit = ids.len().saturating_sub(1);
            let lcp = self.toks.iter().zip(ids.iter().take(limit)).take_while(|(a, b)| a == b).count();
            if lcp > 0 && self.rewind(lcp) {
                return lcp;
            }
        }
        self.reset();
        0
    }

    fn attention(&self, il: usize, q: &[f32], p0: usize, nt: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nh, nkv, hd) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let qw = nh * hd;
        let kvw = nkv * hd;
        let rep = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let ck = &self.k_cache[il];
        let cv = &self.v_cache[il];
        let base = self.cache_base[il];
        let swa = cfg.swa[il];
        let window = cfg.window;
        let mut o = vec![0f32; nt * qw];
        let nq = heads_per_task(rep, nt * nkv, rayon::current_num_threads());
        o.par_chunks_mut(nq * hd).enumerate().for_each(|(g, og)| {
            let (t, h0) = (g / (nh / nq), g % (nh / nq) * nq);
            let kvh = h0 / rep;
            let pos = p0 + t;
            let lo = if swa { (pos + 1).saturating_sub(window).max(base) } else { base };
            let np = pos + 1 - lo;
            let mut sc = vec![0f32; nq * np];
            for i in 0..np {
                let off = (lo - base + i) * kvw + kvh * hd;
                let kp = &ck[off..off + hd];
                for r in 0..nq {
                    let qh = &q[(t * nh + h0 + r) * hd..(t * nh + h0 + r + 1) * hd];
                    sc[r * np + i] = crate::weights::dot(qh, kp) * scale;
                }
            }
            for s in sc.chunks_exact_mut(np) {
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for v in s.iter_mut() { *v = (*v - mx).exp(); sum += *v; }
                for v in s.iter_mut() { *v /= sum; }
            }
            for i in 0..np {
                let off = (lo - base + i) * kvw + kvh * hd;
                let vp = &cv[off..off + hd];
                for (r, oh) in og.chunks_exact_mut(hd).enumerate() {
                    let w = sc[r * np + i];
                    for (a, b) in oh.iter_mut().zip(vp) { *a += w * b; }
                }
            }
        });
        o
    }

    fn logits_for(&self, x: &[f32], rows: &[usize]) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let mut h = vec![0f32; rows.len() * n];
        let mut tmp = vec![0f32; n];
        for (i, &t) in rows.iter().enumerate() {
            rms_norm_w(&x[t * n..(t + 1) * n], &self.out_norm, cfg.eps, &mut tmp);
            h[i * n..(i + 1) * n].copy_from_slice(&tmp);
        }
        let [raw] = project([self.out_w], &h, rows.len(), rows.len() > 1);
        self.cap_logits(&raw)
    }

    /// The head's rows scaled and soft-capped.
    fn cap_logits(&self, raw: &[f32]) -> Vec<Vec<f32>> {
        let (nv, cap, scale) = (self.out_w.rows, self.cfg.softcap, self.cfg.logit_scale);
        raw.par_chunks_exact(nv).map(|row| {
            let mut v: Vec<f32> = row.iter().map(|&x| x * scale).collect();
            if cap > 0.0 { for x in &mut v { *x = cap * (*x / cap).tanh(); } }
            v
        }).collect()
    }

    fn embed(&self, seq: &[(u32, Option<&[f32]>)]) -> Vec<f32> {
        let (n, eps) = (self.cfg.n_embd, self.cfg.eps);
        let mut x = vec![0f32; seq.len() * n];
        let mut raw = vec![0f32; n];
        for ((id, emb), normed) in seq.iter().zip(x.chunks_exact_mut(n)) {
            if let Some(e) = emb {
                assert_eq!(e.len(), n, "embedding width mismatch");
                rms_norm(e, eps, normed);
            } else {
                self.tok_embd.row_into(*id as usize, &mut raw);
                rms_norm(&raw, eps, normed);
            }
        }
        x
    }

    /// Room for a second conversation beside the first, which `swap_seats` changes with it. False: not every layer is on the GPU, or no VRAM.
    pub fn open_second(&mut self) -> bool {
        let (Some(m), Some(d)) = (&mut self.dev, crate::deepseek::mat::dev::get()) else { return false };
        let open = m.open_second(&d.lock().unwrap(), &self.cfg);
        if open { self.side = Some(Side::default()); }
        open
    }

    pub fn swap_seats(&mut self) {
        let (Some(m), Some(s)) = (&mut self.dev, &mut self.side) else { return };
        m.swap();
        std::mem::swap(&mut self.toks, &mut s.toks);
        std::mem::swap(&mut self.pending_feats, &mut s.pending_feats);
        std::mem::swap(&mut self.end, &mut s.end);
        std::mem::swap(&mut self.marks, &mut s.marks);
        std::mem::swap(&mut self.owner, &mut s.owner);
        std::mem::swap(&mut self.keeps, &mut s.keeps);
        std::mem::swap(&mut self.mute, &mut s.mute);
    }

    /// One step for both conversations: the token `mine` of the one at work and `other` of the second. Their logits.
    pub fn step_both(&mut self, mine: u32, other: u32) -> [Vec<f32>; 2] {
        for _ in 0..2 {
            if self.dev.as_ref().is_some_and(|d| d.shifts(self.toks.len(), 1)) { self.mark_end(); }
            self.swap_seats();
        }
        let x = self.embed(&[(mine, None), (other, None)]);
        let (Some(m), Some(s)) = (&mut self.dev, &mut self.side) else { unreachable!("step_both without open_second") };
        let (n, p) = (self.cfg.n_embd, [self.toks.len(), s.toks.len()]);
        self.toks.push(mine);
        s.toks.push(other);
        let mut feats = [vec![], vec![]];
        let layers: &[usize] = if self.mute && s.mute { &[] } else { &self.capture_layers };
        let d = crate::deepseek::mat::dev::get().expect("the device forward was built on it").lock().unwrap();
        let raw = m.forward(&d, &self.cfg, &layer_refs(&self.layers), &self.out_w, &x, p[0], Some(p[1]), 2, true, 0..2, layers, |f| {
            for (o, row) in feats.iter_mut().zip(f.chunks_exact(n)) { o.extend_from_slice(row); }
        }).unwrap_or_else(|e| panic!("Muse Glimmer on the GPU, two conversations at {p:?}: {e:#}"));
        drop(d);
        let [a, b] = feats;
        if !layers.is_empty() && !self.mute { self.pending_feats.push(a); }
        if !layers.is_empty() && !s.mute { s.pending_feats.push(b); }
        self.cap_logits(&raw).try_into().expect("two rows of logits")
    }

    /// Forward `seq` tokens, appending their K/V rows (and captured layer features).
    fn forward_seq(&mut self, seq: &[(u32, Option<&[f32]>)], want: Want) -> Vec<Vec<f32>> {
        let nt = seq.len();
        if nt == 0 { return Vec::new(); }
        if self.dev.as_ref().is_some_and(|d| d.shifts(self.toks.len(), nt)) { self.mark_end(); }
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let verify = want == Want::All;
        let eps = cfg.eps;
        let post_eps = cfg.post_eps;
        let p0 = self.toks.len();
        for (id, _) in seq { self.toks.push(*id); }
        let capture = !self.capture_layers.is_empty() && !self.mute;
        if capture { self.pending_feats.reserve(nt); }
        let mut chunk_feats: Vec<Vec<f32>> = if capture {
            (0..nt).map(|_| Vec::with_capacity(self.capture_layers.len() * n)).collect()
        } else { Vec::new() };

        // Input embeddings, then the norm over them (weightless RMS norm in the graph's `embd_norm`).
        let mut x = self.embed(seq);

        if let Some(m) = &mut self.dev {
            let d = crate::deepseek::mat::dev::get().expect("the device forward was built on it").lock().unwrap();
            let rows = match want { Want::None => 0..0, Want::Last => nt - 1..nt, Want::All => 0..nt };
            let raw = m.forward(&d, cfg, &layer_refs(&self.layers), &self.out_w, &x, p0, None, nt, verify, rows, if capture { &self.capture_layers } else { &[] }, |f| {
                for (t, row) in f.chunks_exact(n).enumerate() { chunk_feats[t].extend_from_slice(row); }
            }).unwrap_or_else(|e| panic!("Muse Glimmer on the GPU, {nt} tokens at {p0}: {e:#}"));
            if capture { self.pending_feats.extend(chunk_feats); }
            return self.cap_logits(&raw);
        }

        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let qw = nh * hd;
        let kvw = nkv * hd;
        let angles = rope_table(p0, nt, hd, cfg.rope_base);
        let mut tmp_n = vec![0f32; n];
        for il in 0..cfg.n_layer {
            let l = &self.layers[il];
            // pre-attention norm
            let mut nrm = vec![0f32; nt * n];
            nrm.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, xi)| rms_norm_w(xi, &l.attn_norm, eps, o));
            let [mut q, mut k, v, mut gate] = project([l.wq, l.wk, l.wv, l.wgate], &nrm, nt, verify);
            // Q/K norm per head, then NORM rope on local layers.
            let roped = cfg.rope[il];
            let mut tmp = vec![0f32; hd];
            for t in 0..nt {
                let row = &angles[t * (hd / 2)..(t + 1) * (hd / 2)];
                let qrow = &mut q[t * qw..(t + 1) * qw];
                for h in qrow.chunks_exact_mut(hd) {
                    rms_norm_w(h, &l.q_norm, eps, &mut tmp);
                    h.copy_from_slice(&tmp);
                    if roped { rotate(h, row); }
                }
                let krow = &mut k[t * kvw..(t + 1) * kvw];
                for h in krow.chunks_exact_mut(hd) {
                    rms_norm_w(h, &l.k_norm, eps, &mut tmp);
                    h.copy_from_slice(&tmp);
                    if roped { rotate(h, row); }
                }
            }
            self.k_cache[il].extend_from_slice(&k);
            self.v_cache[il].extend_from_slice(&v);
            let mut att = self.attention(il, &q, p0, nt);
            for (a, g) in att.iter_mut().zip(&mut gate) { *a *= sigmoid(*g); }
            let [ao] = project([l.wo], &att, nt, verify);
            // post-attention norm, then residual
            let mut an = vec![0f32; nt * n];
            for t in 0..nt {
                rms_norm_w(&ao[t * n..(t + 1) * n], &l.post_attn_norm, post_eps, &mut tmp_n);
                let dst = &mut an[t * n..(t + 1) * n];
                for j in 0..n { dst[j] = tmp_n[j] + x[t * n + j]; }
            }
            // pre-FFN norm
            let mut fnrm = vec![0f32; nt * n];
            fnrm.par_chunks_mut(n).zip(an.par_chunks(n)).for_each(|(o, xi)| rms_norm_w(xi, &l.ffn_norm, eps, o));
            let fd = ffn(l.ffn_gate, l.ffn_up, l.ffn_down, &fnrm, nt, verify);
            // post-FFN norm, then residual
            let mut xn = vec![0f32; nt * n];
            for t in 0..nt {
                rms_norm_w(&fd[t * n..(t + 1) * n], &l.post_ffw_norm, post_eps, &mut tmp_n);
                let dst = &mut xn[t * n..(t + 1) * n];
                for j in 0..n { dst[j] = tmp_n[j] + an[t * n + j]; }
            }
            x = xn;
            if capture && self.capture_layers.contains(&il) {
                for t in 0..nt { chunk_feats[t].extend_from_slice(&x[t * n..(t + 1) * n]); }
            }
        }
        if capture { self.pending_feats.extend(chunk_feats); }
        // A verification batch can roll back to the anchor. Trim only committed rows.
        if want != Want::All { self.trim_cache(); }
        match want {
            Want::None => Vec::new(),
            Want::Last => self.logits_for(&x, &[nt - 1]),
            Want::All => self.logits_for(&x, &(0..nt).collect::<Vec<_>>()),
        }
    }

    fn trim_cache(&mut self) {
        if self.dev.is_some() { return; }
        let (slack, held) = (self.cfg.window + 256, self.toks.len());
        if self.cfg.swa.iter().zip(&self.cache_base).any(|(&swa, b)| swa && held - b > slack) { self.mark_end(); }
        // Sliding-window layers only ever read the last `window` rows: trim in slack chunks so a
        // long context does not keep their whole K/V history (the global layers still need it).
        let cfg = &self.cfg;
        let kvw = cfg.n_head_kv * cfg.head_dim;
        let total = self.toks.len();
        for il in 0..cfg.n_layer {
            if !cfg.swa[il] || cfg.window == 0 { continue; }
            let rows = total - self.cache_base[il];
            if rows > cfg.window + 256 {
                let drop = rows - cfg.window;
                let cut = drop * kvw;
                for cache in [&mut self.k_cache[il], &mut self.v_cache[il]] {
                    let len = cache.len();
                    cache.copy_within(cut..len, 0);
                    cache.truncate(len - cut);
                }
                self.cache_base[il] += drop;
            }
        }
    }

    pub fn step_opt(&mut self, tok: u32, want: bool) -> Vec<f32> {
        let out = self.forward_seq(&[(tok, None)], if want { Want::Last } else { Want::None });
        out.into_iter().next().unwrap_or_default()
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> { self.step_opt(tok, true) }

    pub fn step_embed(&mut self, tok: u32, emb: &[f32]) -> Vec<f32> {
        self.forward_seq(&[(tok, Some(emb))], Want::Last).into_iter().next().unwrap_or_default()
    }

    /// Feed a prompt (with optional projector embedding per token) and return the last token's logits.
    /// `flush` runs after every forwarded chunk when layer capture is enabled, so a drafter can
    /// consume captured features without holding the whole prompt in memory.
    pub fn prefill_seq_with(&mut self, seq: &[(u32, Option<&[f32]>)], flush: impl FnMut(&mut Self)) -> Vec<f32> {
        self.prefill_marked(seq, None, flush)
    }

    /// A part of a prompt that goes on after it: `prefill_marked` without logits. False: the client is gone.
    pub fn read_on(&mut self, seq: &[(u32, Option<&[f32]>)], mark: Option<usize>, mut flush: impl FnMut(&mut Self)) -> bool {
        for c in seq.chunks(prompt_chunk()) {
            if crate::serve::prefill_cancelled() { return false; }
            self.forward_seq(c, Want::None);
            crate::term::prefilled(c.len());
            if mark == Some(self.toks.len()) { self.mark(self.toks.len()); }
            if !self.capture_layers.is_empty() { flush(self); }
        }
        true
    }

    /// `prefill_seq_with` that keeps the sliding-window layers' rows at position `mark`, when a chunk ends there.
    pub fn prefill_marked(&mut self, seq: &[(u32, Option<&[f32]>)], mark: Option<usize>, mut flush: impl FnMut(&mut Self)) -> Vec<f32> {
        let Some((last, head)) = seq.split_last() else { return Vec::new() };
        if !self.read_on(head, mark, &mut flush) { return vec![]; }
        let logits = self.forward_seq(std::slice::from_ref(last), Want::Last).into_iter().next().unwrap_or_default();
        if !self.capture_layers.is_empty() { flush(self); }
        logits
    }

    pub fn prefill_seq(&mut self, seq: &[(u32, Option<&[f32]>)]) -> Vec<f32> {
        self.prefill_seq_with(seq, |_| {})
    }

    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let seq: Vec<(u32, Option<&[f32]>)> = toks.iter().map(|&t| (t, None)).collect();
        self.prefill_seq(&seq)
    }

    /// Verify `draft` tokens after `anchor` in one batched pass; returns accepted prefix and next logits.
    pub fn verify_greedy(&mut self, anchor: u32, draft: &[u32], eos: &[u32]) -> (Vec<u32>, Vec<f32>) {
        if draft.is_empty() { return (Vec::new(), self.step(anchor)); }
        let p0 = self.toks.len();
        let pf0 = self.pending_feats.len();
        let mut seq: Vec<(u32, Option<&[f32]>)> = Vec::with_capacity(1 + draft.len());
        seq.push((anchor, None));
        for &d in draft { seq.push((d, None)); }
        let mut logits = self.forward_seq(&seq, Want::All);
        let (accepted, next_idx) = greedy_accepted_prefix(draft, &mut logits, eos);
        if next_idx < draft.len() {
            let keep_len = p0 + next_idx + 1;
            self.toks.truncate(keep_len);
            if !self.capture_layers.is_empty() { self.pending_feats.truncate(pf0 + next_idx + 1); }
            let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
            // On the GPU the next forward writes over the rows past `toks`.
            for il in (0..self.cfg.n_layer).filter(|_| self.dev.is_none()) {
                let base = self.cache_base[il];
                if keep_len <= base {
                    self.k_cache[il].clear();
                    self.v_cache[il].clear();
                    self.cache_base[il] = keep_len;
                } else {
                    let rows = keep_len - base;
                    self.k_cache[il].truncate(rows * kvw);
                    self.v_cache[il].truncate(rows * kvw);
                }
            }
        }
        self.trim_cache();
        (accepted, logits.swap_remove(next_idx))
    }

    #[cfg(test)]
    pub(super) fn has_dev(&self) -> bool { self.dev.is_some() }

    #[cfg(test)]
    pub(super) fn debug_cpu_kv_state(&self) -> (&[usize], Vec<usize>, Vec<usize>) {
        (&self.cache_base, self.k_cache.iter().map(Vec::len).collect(), self.v_cache.iter().map(Vec::len).collect())
    }

    #[cfg(test)]
    pub(super) fn debug_perturb_v(&mut self, il: usize, row: usize, delta: f32) {
        let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
        self.v_cache[il][row * kvw] += delta;
    }

    #[cfg(test)]
    pub(super) fn debug_dev_cache_state(&self) -> Option<(usize, Vec<usize>)> {
        self.dev.as_ref().map(MuseDev::debug_cache_state)
    }
}

/// Matches `draft` against greedy argmax predictions in `logits[0..draft.len()]`, stopping at the first mismatch or EOS.
fn greedy_accepted_prefix(draft: &[u32], logits: &mut [Vec<f32>], eos: &[u32]) -> (Vec<u32>, usize) {
    let mut accepted = Vec::with_capacity(draft.len());
    for (j, &d) in draft.iter().enumerate() {
        // Use the same tie break as ordinary Muse decoding (last maximum).
        let pred = crate::grammar::greedy(&mut None, &mut logits[j]);
        if pred == d && !eos.contains(&pred) {
            accepted.push(d);
        } else {
            return (accepted, j);
        }
    }
    (accepted, draft.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailing_unit_dims_match_but_real_mismatches_fail() {
        use crate::gguf::logical_dims;
        assert!(super::shape_matches(&[64, 1], &[64, 1]));
        assert!(super::shape_matches(&[64, 1, 1, 1], &[64, 1]));
        assert!(!super::shape_matches(&[64], &[64, 1]));
        assert!(!super::shape_matches(&[64, 1, 2], &[64, 1]));
        // PyTorch-style 4-D storage of a matrix and a vector.
        assert_eq!(logical_dims(&[6656, 202048, 1, 1]), &[6656, 202048]);
        assert_eq!(logical_dims(&[6656, 1, 1, 1]), &[6656]);
        assert_eq!(logical_dims(&[6656, 202048]), &[6656, 202048]);
        assert_eq!(logical_dims(&[1, 1, 1, 1]), &[1]);
        // A real extra dimension is kept, so a mismatch is still detected.
        assert_eq!(logical_dims(&[6656, 202048, 2, 1]), &[6656, 202048, 2]);
        assert_ne!(logical_dims(&[6656, 202047, 1, 1]), &[6656, 202048][..]);
        assert_ne!(logical_dims(&[6656, 2, 1, 1]), &[6656][..]);
        // GPU upload treats padded matrices as matrices, but not 3-D expert tensors.
        assert!(crate::gguf::is_matrix(&[6656, 4096, 1, 1]));
        assert!(crate::gguf::is_matrix(&[6656, 1]));
        assert!(!crate::gguf::is_matrix(&[6656, 1, 1, 1]));
        assert!(!crate::gguf::is_matrix(&[256, 512, 8]));
    }

    /// One sliding-window layer of zero matrices with empty caches.
    fn test_model(n_head: usize, head_dim: usize, n_head_kv: usize, window: usize) -> MuseModel<'static> {
        let cfg = MuseConfig {
            n_layer: 1, n_ctx: 512, n_ctx_train: 512, n_embd: 8, n_ff: 8, n_head, n_head_kv,
            head_dim, n_vocab: 8, eps: 1e-5, post_eps: 1e-8, rope_base: 10000.0, window,
            swa: vec![true], rope: vec![true], softcap: 0.0, logit_scale: 1.0, n_expert: 0,
        };
        let mat = || Mat { data: &[0; 256], ty: crate::quant::GgmlType::F32, rows: 8, cols: 8,
                            cpu: true, gpu: None, scale: 1.0 };
        let norm = || vec![1.0; 8];
        let layer = Layer {
            attn_norm: norm(), wq: mat(), wk: mat(), wv: mat(), wgate: mat(), wo: mat(), q_norm: norm(),
            k_norm: norm(), post_attn_norm: norm(), ffn_norm: norm(), ffn_gate: mat(), ffn_up: mat(),
            ffn_down: mat(), post_ffw_norm: norm(),
        };
        MuseModel {
            cfg, tok_embd: mat(), out_norm: norm(), out_w: mat(), layers: vec![layer],
            k_cache: vec![vec![]], v_cache: vec![vec![]],
            cache_base: vec![0], toks: vec![], capture_layers: vec![0], pending_feats: vec![], dev: None,
            end: 0,
            marks: vec![],
            owner: 0,
            keeps: false,
            mute: false,
            side: None,
        }
    }

    #[test]
    fn rejected_draft_keeps_the_window_at_the_trim_boundary() {
        let mut m = test_model(1, 8, 1, 8);
        // The anchor fits in the slack. Appending a draft would trigger a trim.
        let rows = m.cfg.window + 255;
        m.k_cache = vec![vec![1.0; rows * 8]];
        m.v_cache = vec![vec![2.0; rows * 8]];
        m.toks = vec![0; rows];
        let (accepted, _) = m.verify_greedy(0, &[1; 15], &[]);
        assert!(accepted.is_empty());
        assert_eq!(m.pending_feats.len(), 1);
        assert_eq!(m.toks.len(), rows + 1);
        assert_eq!(m.cache_base[0], 0);
        assert_eq!(m.k_cache[0].len(), (rows + 1) * 8);
        assert_eq!(m.v_cache[0].len(), (rows + 1) * 8);
        let (accepted, _) = m.verify_greedy(0, &[7; 15], &[]);
        assert_eq!(accepted, [7; 15]); // all logits tie
        assert_eq!(m.pending_feats.len(), 17);
        assert_eq!(m.cache_base[0], m.toks.len() - m.cfg.window);
        assert_eq!(m.k_cache[0].len(), m.cfg.window * 8);
    }

    #[test]
    fn heads_per_task_fills_the_pool_and_divides_the_group() {
        assert_eq!(heads_per_task(16, 2, 8), 4);
        assert_eq!(heads_per_task(16, 2, 16), 2);
        assert_eq!(heads_per_task(16, 2, 64), 1);
        assert_eq!(heads_per_task(16, 512, 16), 16);
        assert_eq!(heads_per_task(12, 2, 5), 4);
        assert_eq!(heads_per_task(1, 1, 8), 1);
    }

    #[test]
    fn attention_does_not_depend_on_the_thread_count() {
        let mut m = test_model(8, 8, 2, 12);
        let mut s = 1u32;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 16) as f32 / 32768.0 - 1.0 }).collect()
        };
        m.k_cache = vec![rnd(20 * 16)];
        m.v_cache = vec![rnd(20 * 16)];
        for (p0, nt) in [(19, 1), (17, 3)] {
            let q = rnd(nt * 64);
            let run = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
                .install(|| m.attention(0, &q, p0, nt));
            let one = run(1);
            assert!(one.iter().any(|v| *v != 0.0));
            for threads in [3, 8, 32] { assert_eq!(one, run(threads), "{threads} threads"); }
        }
    }

    #[test]
    fn shared_angles_match_per_head_rope() {
        for p0 in [0, 2047, 1_048_570] {
            let table = rope_table(p0, 5, 128, 500000.0);
            for (t, angles) in table.chunks_exact(64).enumerate() {
                let mut h: Vec<f32> = (0..128).map(|i| (i as f32 - 40.0) / 17.0).collect();
                let mut expected = h.clone();
                crate::ops::rope_norm(&mut expected, 128, p0 + t, 500000.0);
                rotate(&mut h, angles);
                assert!(h.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn greedy_prefix_stops_at_first_mismatch() {
        let one_hot = |t: u32| { let mut v = vec![0f32; 8]; v[t as usize] = 1.0; v };
        let draft = [1, 2, 3];
        let (acc, idx) = greedy_accepted_prefix(&draft, &mut [one_hot(1), one_hot(4), one_hot(3), one_hot(5)], &[7]);
        assert_eq!((acc, idx), (vec![1], 1));
        let (acc, idx) = greedy_accepted_prefix(&draft, &mut [one_hot(1), one_hot(2), one_hot(3), one_hot(5)], &[7]);
        assert_eq!((acc, idx), (vec![1, 2, 3], 3));
    }

    #[test]
    fn reuse_prefix_rewinds_when_swa_base_allows_and_resets_otherwise() {
        // Case 1: base == 0 -> partial LCP rewind succeeds and truncates caches + toks.
        let mut m = test_model(1, 8, 1, 8);
        m.toks = vec![1, 2, 3, 4, 5, 6];
        m.k_cache = vec![vec![1.0; 6 * 8]];
        m.v_cache = vec![vec![2.0; 6 * 8]];
        assert_eq!(m.reuse_prefix(&[1, 2, 3, 9, 10], true), 3);
        assert_eq!(m.toks, vec![1, 2, 3]);
        assert_eq!(m.k_cache[0].len(), 3 * 8);
        assert_eq!(m.v_cache[0].len(), 3 * 8);

        // Case 2: exact retry (same length) leaves at least 1 token to forward (limit = ids.len() - 1).
        assert_eq!(m.reuse_prefix(&[1, 2, 3], true), 2);
        assert_eq!(m.toks, vec![1, 2]);
        assert_eq!(m.k_cache[0].len(), 2 * 8);

        // Case 3: lcp == 0 or empty ids -> full reset (base cleared).
        m.cache_base[0] = 4;
        assert_eq!(m.reuse_prefix(&[9, 10], true), 0);
        assert!(m.toks.is_empty());
        assert_eq!(m.cache_base[0], 0);
        assert_eq!(m.reuse_prefix(&[], true), 0);

        // Case 4: shifted SWA (base > 0): accept when lcp >= base + window, reject & reset when lcp < base + window.
        let mut m = test_model(1, 8, 1, 4);
        m.toks = (0..12).collect();
        m.cache_base[0] = 4; // rows 4..12 live in cache (8 rows); base + window == 8
        m.k_cache = vec![vec![1.0; 8 * 8]];
        m.v_cache = vec![vec![2.0; 8 * 8]];
        // lcp == 9 >= 8 -> accepted, 9 - 4 = 5 rows kept.
        let mut next: Vec<u32> = (0..9).collect();
        next.extend([99, 100]);
        assert_eq!(m.reuse_prefix(&next, true), 9);
        assert_eq!(m.toks.len(), 9);
        assert_eq!(m.cache_base[0], 4);
        assert_eq!(m.k_cache[0].len(), 5 * 8);

        // lcp == 7 < 8 (base + window) -> rejected, full reset.
        let mut bad: Vec<u32> = (0..7).collect();
        bad.extend([88, 89]);
        assert_eq!(m.reuse_prefix(&bad, true), 0);
        assert!(m.toks.is_empty());
        assert_eq!(m.cache_base[0], 0);
        assert!(m.k_cache[0].is_empty());

        // Case 5: allow_rewind == false (e.g. drafter attached) rejects partial LCP and resets.
        let mut m = test_model(1, 8, 1, 8);
        m.toks = vec![1, 2, 3, 4];
        m.k_cache = vec![vec![1.0; 4 * 8]];
        m.v_cache = vec![vec![2.0; 4 * 8]];
        assert_eq!(m.reuse_prefix(&[1, 2, 9, 10], false), 0);
        assert!(m.toks.is_empty());
    }
}
