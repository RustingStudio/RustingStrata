//! Muse Glimmer 1.5 text forward, mirroring llama.cpp `src/models/muse-glimmer.cpp`.
//! Dense transformer: pre/post RMS norms around attention and FFN, gated attention, QK-norm, NORM RoPE on the
//! sliding-window layers only, `[L,L,L,G]` attention pattern, final logit scaling and tanh softcap.
use crate::deepseek::mat::{Mat, matvec_rows};
use crate::deepseek::ops::{rms_norm, rms_norm_w};
use crate::gguf::Gguf;
use crate::ops::{sigmoid, silu};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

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
    gpu_kv: Option<gpu_kv::MuseGpu>,
}

#[path = "gpu_kv.rs"]
pub(crate) mod gpu_kv;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Want { None, Last, All }

/// Share one upload and readback across projections with the same input.
/// On a partially offloaded layer keep CPU matrices batched and split only
/// the resident matrices into decode-sized launches during verification.
fn project<const N: usize>(ms: [Mat; N], x: &[f32], nt: usize, verify: bool) -> [Vec<f32>; N] {
    use crate::deepseek::mat::dev;
    if verify && ms.iter().all(|m| !m.host_only())
        && let Some(device) = dev::get()
        && let Some(mut buf) = device.lock().unwrap().rows_sets(&ms.map(|m| (m, 0)), x, nt, true)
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

impl<'a> MuseModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = MuseConfig::from_gguf(g)?;
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let m = |n: &str| Mat::load(g, &format!("blk.{il}.{n}")).with_context(|| format!("blk.{il}.{n}"));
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
        let mut model = Self {
            tok_embd: Mat::load_host(g, "token_embd.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w: Mat::load(g, "output.weight")?,
            layers,
            k_cache: (0..n).map(|_| Vec::new()).collect(),
            v_cache: (0..n).map(|_| Vec::new()).collect(),
            cache_base: vec![0; n],
            toks: Vec::new(),
            capture_layers: Vec::new(),
            pending_feats: Vec::new(),
            gpu_kv: None,
            cfg,
        };
        model.gpu_kv = gpu_kv::open_for_model(&model);
        Ok(model)
    }

    pub fn set_capture_layers(&mut self, layers: Vec<usize>) {
        self.capture_layers = layers;
        self.pending_feats.clear();
    }

    pub fn take_pending_feats(&mut self) -> Vec<Vec<f32>> { std::mem::take(&mut self.pending_feats) }

    /// Raw token embedding (DFlash's anchor token; the target's embedding norm is not applied here).
    pub fn embed_tok(&self, tok: u32, out: &mut [f32]) {
        self.tok_embd.row_into(tok as usize, out);
    }

    /// Target lm_head rows without the logit scale / softcap (DFlash selector input).
    pub fn lm_head_rows(&self, xs: &[&[f32]]) -> Vec<f32> { matvec_rows(&self.out_w, xs) }
    pub(crate) fn lm_head_mat(&self) -> &Mat<'_> { &self.out_w }

    pub fn reset(&mut self) {
        for k in &mut self.k_cache { k.clear(); }
        for v in &mut self.v_cache { v.clear(); }
        self.cache_base.fill(0);
        self.toks.clear();
        self.pending_feats.clear();
    }

    /// Keep only the first `keep` committed tokens, discarding any generated or diverged suffix from K/V state.
    /// GPU K/V rows below `p0` are overwritten in place on the next forward, so only CPU caches need truncating.
    pub fn truncate_to(&mut self, keep: usize) {
        if keep >= self.toks.len() { return; }
        let pending_start = self.toks.len().saturating_sub(self.pending_feats.len());
        self.toks.truncate(keep);
        if !self.capture_layers.is_empty() { self.pending_feats.truncate(keep.saturating_sub(pending_start)); }
        if self.gpu_kv.is_some() { return; }
        let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
        for il in 0..self.cfg.n_layer {
            let base = self.cache_base[il];
            if keep <= base {
                self.k_cache[il].clear();
                self.v_cache[il].clear();
                self.cache_base[il] = keep;
            } else {
                let rows = keep - base;
                self.k_cache[il].truncate(rows * kvw);
                self.v_cache[il].truncate(rows * kvw);
            }
        }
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
        o.par_chunks_mut(rep * hd).enumerate().for_each(|(g, og)| {
            let (t, kvh) = (g / nkv, g % nkv);
            let pos = p0 + t;
            let lo = if swa { (pos + 1).saturating_sub(window).max(base) } else { base };
            let np = pos + 1 - lo;
            let mut sc = vec![0f32; rep * np];
            for i in 0..np {
                let off = (lo - base + i) * kvw + kvh * hd;
                let kp = &ck[off..off + hd];
                for r in 0..rep {
                    let qh = &q[(t * nh + kvh * rep + r) * hd..(t * nh + kvh * rep + r + 1) * hd];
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
        let nv = self.out_w.rows;
        let cap = cfg.softcap;
        let scale = cfg.logit_scale;
        raw.par_chunks_exact(nv).map(|row| {
            let mut v: Vec<f32> = row.iter().map(|&x| x * scale).collect();
            if cap > 0.0 { for x in &mut v { *x = cap * (*x / cap).tanh(); } }
            v
        }).collect()
    }

    /// Forward `seq` tokens, appending their K/V rows (and captured layer features).
    fn forward_seq(&mut self, seq: &[(u32, Option<&[f32]>)], want: Want) -> Vec<Vec<f32>> {
        let nt = seq.len();
        if nt == 0 { return Vec::new(); }
        let verify = want == Want::All;
        let p0 = self.toks.len();
        for (id, _) in seq { self.toks.push(*id); }
        let capture = !self.capture_layers.is_empty();
        if self.gpu_kv.is_some() {
            let all_logits = want == Want::All;
            let want_last = want == Want::Last;
            let mut gpu = self.gpu_kv.take().unwrap();
            let out = crate::deepseek::mat::dev::get().and_then(|d| {
                let guard = d.lock().unwrap();
                let be = guard.backend0();
                // Branch rewind into compacted SWA territory: rebuild SWA rows from the shared prefix on GPU
                // rather than dropping GPU K/V permanently and running the rest of a long prompt on CPU.
                if p0 > 0 && p0 < gpu.swa_base() {
                    gpu.reset_window();
                    let mut off = 0usize;
                    let prefix: Vec<u32> = self.toks[..p0].to_vec();
                    while off < p0 {
                        let end = (off + 512).min(p0);
                        let chunk: Vec<(u32, Option<&[f32]>)> = prefix[off..end].iter().map(|&t| (t, None)).collect();
                        if gpu.forward(be, &guard, self, &chunk, off, false, false).is_none() { return None; }
                        off = end;
                    }
                }
                gpu.forward(be, &guard, self, seq, p0, want_last, all_logits)
            });
            self.gpu_kv = Some(gpu);
            if let Some((logits, captured)) = out { if !captured.is_empty() { self.pending_feats.extend(captured); } return logits; }
            // GPU KV did not run: CPU K/V never saw earlier tokens, so running CPU attention on an
            // empty cache would read out of bounds. Replay prior tokens on CPU once to populate it.
            eprintln!("[muse] GPU KV forward unavailable at p0={p0} (nt={nt}); rebuilding CPU KV cache");
            self.gpu_kv = None;
            if p0 > 0 {
                // Reset CPU KV AND self.toks together so trim_cache's self.toks.len() invariant holds.
                let all_toks: Vec<u32> = self.toks.clone();
                let pf_len = self.pending_feats.len();
                for k in &mut self.k_cache { k.clear(); }
                for v in &mut self.v_cache { v.clear(); }
                self.cache_base.fill(0);
                self.pending_feats.clear();
                self.toks.clear();
                let c: usize = std::env::var("STRATA_MUSE_CHUNK").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(256).max(1);
                for chunk in all_toks[..p0].chunks(c) {
                    let hv: Vec<(u32, Option<&[f32]>)> = chunk.iter().map(|&t| (t, None)).collect();
                    self.forward_seq(&hv, Want::None);
                }
                self.pending_feats.truncate(pf_len);
                // forward_seq above extended self.toks by p0; extend by the new seq's ids so toks and k_cache agree.
                for (id, _) in seq { self.toks.push(*id); }
            }
        }
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let eps = cfg.eps;
        let post_eps = cfg.post_eps;
        if capture { self.pending_feats.reserve(nt); }
        let mut chunk_feats: Vec<Vec<f32>> = if capture {
            (0..nt).map(|_| Vec::with_capacity(self.capture_layers.len() * n)).collect()
        } else { Vec::new() };

        // Input embeddings, then the norm over them (weightless RMS norm in the graph's `embd_norm`).
        let mut x = vec![0f32; nt * n];
        {
            let mut raw = vec![0f32; n];
            let mut normed = vec![0f32; n];
            for (t, (id, emb)) in seq.iter().enumerate() {
                if let Some(e) = emb {
                    assert_eq!(e.len(), n, "embedding width mismatch");
                    rms_norm(e, eps, &mut normed);
                } else {
                    self.tok_embd.row_into(*id as usize, &mut raw);
                    rms_norm(&raw, eps, &mut normed);
                }
                x[t * n..(t + 1) * n].copy_from_slice(&normed);
            }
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
            let [mut fg, fu] = project([l.ffn_gate, l.ffn_up], &fnrm, nt, verify);
            for (g, u) in fg.iter_mut().zip(&fu) { *g = silu(*g) * *u; }
            let [fd] = project([l.ffn_down], &fg, nt, verify);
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
        if self.gpu_kv.is_some() { return; }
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
    pub fn prefill_seq_with(&mut self, seq: &[(u32, Option<&[f32]>)], mut flush: impl FnMut(&mut Self)) -> Vec<f32> {
        let Some((last, head)) = seq.split_last() else { return Vec::new() };
        let chunk: usize = std::env::var("STRATA_MUSE_CHUNK").ok().or_else(|| std::env::var("STRATA_DS_CHUNK").ok())
            .and_then(|v| v.parse::<usize>().ok()).unwrap_or(256).max(1);
        for c in head.chunks(chunk) {
            self.forward_seq(c, Want::None);
            crate::term::prefilled(c.len());
            if !self.capture_layers.is_empty() { flush(self); }
        }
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
            for il in 0..self.cfg.n_layer {
                if self.gpu_kv.is_some() { break; }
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
    fn project_groups_match_per_matrix_rows() {
        let cols = 64usize;
        let rows_set = [16usize, 32, 8, 24];
        let mats: Vec<Vec<u8>> = rows_set.iter().enumerate().map(|(k, &r)| {
            let mut b = Vec::with_capacity(r * cols * 4);
            for idx in 0..r * cols {
                let v = ((idx * 31 + k * 17 + r * 7) % 101) as f32 / 101.0 - 0.5;
                b.extend_from_slice(&v.to_le_bytes());
            }
            b
        }).collect();
        let mat_refs: Vec<Mat> = mats.iter().zip(&rows_set).map(|(b, &r)| Mat {
            data: b, ty: crate::quant::GgmlType::F32, rows: r, cols, cpu: false, gpu: None, scale: 1.0,
        }).collect();
        let arr: [Mat; 4] = [mat_refs[0], mat_refs[1], mat_refs[2], mat_refs[3]];
        for nt in [1usize, 3, 7] {
            let x: Vec<f32> = (0..nt * cols).map(|i| ((i * 13 + 5) % 43) as f32 / 43.0).collect();
            let refs: Vec<&[f32]> = x.chunks_exact(cols).collect();
            for verify in [false, true] {
                let got = project(arr, &x, nt, verify);
                for (i, &m) in arr.iter().enumerate() {
                    let expected = matvec_rows(&m, &refs);
                    assert_eq!(got[i].len(), nt * rows_set[i]);
                    assert_eq!(got[i], expected, "nt={nt} verify={verify} matrix {i}");
                }
            }
        }
    }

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

    #[test]
    fn rejected_draft_keeps_the_window_at_the_trim_boundary() {
        let cfg = MuseConfig {
            n_layer: 1, n_ctx: 512, n_ctx_train: 512, n_embd: 8, n_ff: 8, n_head: 1, n_head_kv: 1,
            head_dim: 8, n_vocab: 8, eps: 1e-5, post_eps: 1e-8, rope_base: 10000.0, window: 8,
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
        // The anchor fits in the slack. Appending a draft would trigger a trim.
        let rows = cfg.window + 255;
        let mut m = MuseModel {
            cfg, tok_embd: mat(), out_norm: norm(), out_w: mat(), layers: vec![layer],
            k_cache: vec![vec![1.0; rows * 8]], v_cache: vec![vec![2.0; rows * 8]],
            cache_base: vec![0], toks: vec![0; rows], capture_layers: vec![0], pending_feats: vec![],
            gpu_kv: None,
        };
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
    fn truncate_to_keeps_pending_features_aligned_to_kept_tokens() {
        let cfg = MuseConfig {
            n_layer: 1, n_ctx: 512, n_ctx_train: 512, n_embd: 4, n_ff: 4, n_head: 1, n_head_kv: 1,
            head_dim: 4, n_vocab: 4, eps: 1e-5, post_eps: 1e-8, rope_base: 10000.0, window: 8,
            swa: vec![true], rope: vec![true], softcap: 0.0, logit_scale: 1.0, n_expert: 0,
        };
        let mat = || Mat { data: &[0u8; 64], ty: crate::quant::GgmlType::F32, rows: 4, cols: 4,
                           cpu: true, gpu: None, scale: 1.0 };
        let norm = || vec![1.0; 4];
        let layer = Layer {
            attn_norm: norm(), wq: mat(), wk: mat(), wv: mat(), wgate: mat(), wo: mat(), q_norm: norm(),
            k_norm: norm(), post_attn_norm: norm(), ffn_norm: norm(), ffn_gate: mat(), ffn_up: mat(),
            ffn_down: mat(), post_ffw_norm: norm(),
        };
        let mut m = MuseModel {
            cfg, tok_embd: mat(), out_norm: norm(), out_w: mat(), layers: vec![layer],
            k_cache: vec![vec![0.0; 400]], v_cache: vec![vec![0.0; 400]],
            cache_base: vec![0], toks: vec![0; 50], capture_layers: vec![0],
            pending_feats: (0..10).map(|i| vec![i as f32]).collect(), gpu_kv: None,
        };
        // pending_feats holds tokens 40..50; keeping 45 keeps tokens 40..45 (5 entries), dropping 45..50.
        m.truncate_to(45);
        assert_eq!(m.toks.len(), 45);
        assert_eq!(m.pending_feats, (0..5).map(|i| vec![i as f32]).collect::<Vec<_>>());
        m.truncate_to(38);
        assert!(m.pending_feats.is_empty());
        assert_eq!(m.toks.len(), 38);
    }
}
