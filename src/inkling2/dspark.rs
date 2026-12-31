//! Inkling 2 DSpark speculative drafter (`general.architecture = "dflash"` with `dspark_fuse.weight`),
//! matching `llama.cpp` PR #32218 (`src/models/dflash.cpp`, `src/models/dspark.cpp`, `common/speculative.cpp`).
//!
//! Target features from slot visits `[5, 23, 41, 48]` are fused per layer via `dspark_fuse.weight` + `dflare_norm`
//! and projected through `attn_k_ctx` / `attn_v_ctx` into the 3-layer draft KV cache; row 3 (`dspark_norm`)
//! produces the committed context vector. To draft a block of `block_size = 8` tokens (`anchor` + 7 `mask_embd`),
//! the 3 non-causal SWA/full transformer layers compute `hidden[0..8]`, and the chained Markov RNN head
//! (`markov_w1`, `joint_proj`, `dspark_hidden_out`) predicts up to 7 draft tokens through the target's LM head.

use crate::backend::{ATT_SPLITS, Backend, Buf, GemvInput, GpuTensor};
use crate::deepseek::mat::{Mat, dev, matvec_rows, matvec_rows_sets};
use crate::deepseek::ops::rms_norm_w;
use crate::gguf::Gguf;
use crate::quant::GgmlType;
use crate::weights::dot;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::path::Path;

use super::forward::Inkling2Model;

struct DsparkGpuLayer {
    attn_k_ctx_norm: Buf,
    attn_norm: Buf,
    attn_q_norm: Buf,
    attn_k_norm: Buf,
    ffn_norm: Buf,
    kc: Buf,
    vc: Buf,
}

struct DsparkGpu {
    fuse_sm: Buf,
    mix_norms: Buf,
    mask_embd: Buf,
    output_norm: Buf,
    layers: Vec<DsparkGpuLayer>,
    cap: usize,
    ctx_cache: Buf,
    joint_proj: GpuTensor,
    joint_proj_b: Buf,
    w2: GpuTensor,
    w2_bias: Buf,
    out_w_short: Option<GpuTensor>,
    out_w_short_tried: bool,
    short_ids: Option<Buf>,
    short_ids_cpu: Vec<u32>,
    n_static: usize,
    dyn_cap: usize,
    in_static: Vec<u8>,
    dyn_map: std::collections::HashMap<u32, usize>,
    dyn_ring: Vec<u32>,
    dyn_next: usize,
    dyn_scanned: usize,
    w1_host: Buf,
    w1_ty: u32,
    // Working scratch for block_size tokens and inject chunks (up to VERIFY_MAX = 16).
    x: Buf,
    h: Buf,
    hq: Buf,
    q: Buf,
    k_tmp: Buf,
    k_out: Buf,
    v_tmp: Buf,
    att: Buf,
    attp: Buf,
    attq: Buf,
    mix: Buf,
    ge: Buf,
    ue: Buf,
    ffq: Buf,
    ye: Buf,
    mix_out: Buf,
    mix_xq: Buf,
    xq_layer_stride: usize,
    step_swa: Buf,
    step_full: Buf,
    ctx_step: Buf,
    mk_state: Buf,
    mk_joint_in: Buf,
    mk_joint: Buf,
    mk_latent: Buf,
    mk_drafts: Buf,
    mk_pos_anchor: Buf,
    tmp_logits: Buf,
    graph_keys: Vec<u64>,
}

struct DsparkLayer {
    swa: bool,
    dflare_norm: Vec<f32>,
    attn_k_ctx: Mat<'static>,
    attn_v_ctx: Mat<'static>,
    attn_k_ctx_norm: Vec<f32>,
    attn_norm: Vec<f32>,
    wq: Mat<'static>,
    wk: Mat<'static>,
    wv: Mat<'static>,
    wo: Mat<'static>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Mat<'static>,
    ffn_up: Mat<'static>,
    ffn_down: Mat<'static>,
}

struct MarkovW2Gpu {
    w2: crate::backend::GpuTensor,
    bias: crate::backend::Buf,
}

enum MarkovHead {
    /// Legacy Unsloth DSpark: projects `latent` (`[rank]`) to hidden space (`[n_embd]`), adds `h_row`, then runs target LM head.
    HiddenOut { weight: Mat<'static>, bias: Vec<f32> },
    /// Mainline llama.cpp DSpark: adds low-rank logit delta `markov_w2 @ latent + bias` onto batched target LM head logits.
    Logits { w2: Mat<'static>, bias: Vec<f32>, gpu: std::sync::OnceLock<Option<MarkovW2Gpu>> },
}

pub struct DsparkDrafter {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ff: usize,
    pub rank: usize,
    pub block_size: usize,
    pub n_swa: usize,
    pub eps: f32,
    pub rope_theta: f32,
    pub target_layers: [usize; 4],
    fuse: Vec<f32>,
    dspark_norm: Vec<f32>,
    token_embd_norm: Option<Vec<f32>>,
    mask_embd: Vec<f32>,
    output_norm: Vec<f32>,
    markov_w1: Mat<'static>,
    joint_proj: Mat<'static>,
    joint_proj_b: Vec<f32>,
    markov_head: MarkovHead,
    layers: Vec<DsparkLayer>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    ctx_cache: Vec<f32>,
    gpu: Option<DsparkGpu>,
    gpu_tried: bool,
    pub kv_len: usize,
    // Kept last so its mmap outlives all `'static` matrix views above.
    _gguf: Box<Gguf>,
}

fn host_mat<'a>(g: &'a Gguf, name: &str) -> Result<Mat<'a>> {
    let t = g.tensors.get(name).with_context(|| format!("dspark: missing tensor {name}"))?;
    let rows = t.dims[1..].iter().product::<u64>() as usize;
    Ok(Mat { data: g.bytes(t), ty: GgmlType::from_u32(t.ty)?, rows, cols: t.dims[0] as usize, cpu: true, gpu: None, scale: 1.0 })
}

fn f32s(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let m = host_mat(g, name)?;
    let mut v = vec![0f32; m.rows * m.cols];
    for (r, row) in v.chunks_exact_mut(m.cols).enumerate() { m.row_into(r, row); }
    Ok(v)
}

/// Re-quantize a `Q8_0` matrix (`34` B / 32 elems) to MSE-refined `Q4_0` (`18` B / 32 elems) on CPU with `rayon`.
/// Used only for the speculative DSpark drafter weights (target model verification remains 100% lossless).
fn q8_0_to_q4_0(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let nb = cols / 32;
    let src_rb = nb * 34;
    let dst_rb = nb * 18;
    let mut out = vec![0u8; rows * dst_rb];
    out.par_chunks_exact_mut(dst_rb).enumerate().for_each(|(r, dst_row)| {
        let src_row = &src[r * src_rb..(r + 1) * src_rb];
        for b in 0..nb {
            let sb = &src_row[b * 34..(b + 1) * 34];
            let db = &mut dst_row[b * 18..(b + 1) * 18];
            let d8 = half::f16::from_le_bytes([sb[0], sb[1]]).to_f32();
            let mut x = [0.0f32; 32];
            let mut amax = 0.0f32;
            let mut max_v = 0.0f32;
            for i in 0..32 {
                let v = (sb[2 + i] as i8) as f32;
                x[i] = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                    max_v = v;
                }
            }
            if amax == 0.0 || d8 == 0.0 {
                db[0] = 0;
                db[1] = 0;
                db[2..18].fill(0x88);
                continue;
            }
            // Start from standard ggml Q4_0 scale (`max_v / -8.0`), then refine via 2 steps of alternating LS.
            let mut s = max_v / -8.0;
            let mut q = [8i32; 32];
            for _ in 0..2 {
                let inv_s = 1.0 / s;
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for i in 0..32 {
                    let qi = ((x[i] * inv_s + 8.5).floor() as i32).clamp(0, 15);
                    q[i] = qi;
                    let w = (qi - 8) as f32;
                    num += x[i] * w;
                    den += w * w;
                }
                if den > 0.0 && num != 0.0 {
                    s = num / den;
                } else {
                    break;
                }
            }
            let d4 = half::f16::from_f32(d8 * s).to_le_bytes();
            db[0] = d4[0];
            db[1] = d4[1];
            for j in 0..16 {
                db[2 + j] = (q[j] as u8) | ((q[j + 16] as u8) << 4);
            }
        }
    });
    out
}

/// Re-quantize a `Q8_0` matrix (`34` B / 32 elems) to MSE-refined `Q5_0` (`22` B / 32 elems) on CPU with `rayon`.
fn q8_0_to_q5_0(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let nb = cols / 32;
    let src_rb = nb * 34;
    let dst_rb = nb * 22;
    let mut out = vec![0u8; rows * dst_rb];
    out.par_chunks_exact_mut(dst_rb).enumerate().for_each(|(r, dst_row)| {
        let src_row = &src[r * src_rb..(r + 1) * src_rb];
        for b in 0..nb {
            let sb = &src_row[b * 34..(b + 1) * 34];
            let db = &mut dst_row[b * 22..(b + 1) * 22];
            let d8 = half::f16::from_le_bytes([sb[0], sb[1]]).to_f32();
            let mut x = [0.0f32; 32];
            let mut amax = 0.0f32;
            let mut max_v = 0.0f32;
            for i in 0..32 {
                let v = (sb[2 + i] as i8) as f32;
                x[i] = v;
                let av = v.abs();
                if av > amax {
                    amax = av;
                    max_v = v;
                }
            }
            if amax == 0.0 || d8 == 0.0 {
                db[0..6].fill(0);
                db[6..22].fill(0);
                // zero maps to code 16 -> low nibble 0, high bit 1 for all 32 elements
                db[2..6].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                continue;
            }
            let mut s = max_v / -16.0;
            let mut q = [16i32; 32];
            for _ in 0..2 {
                let inv_s = 1.0 / s;
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for i in 0..32 {
                    let qi = ((x[i] * inv_s + 16.5).floor() as i32).clamp(0, 31);
                    q[i] = qi;
                    let w = (qi - 16) as f32;
                    num += x[i] * w;
                    den += w * w;
                }
                if den > 0.0 && num != 0.0 {
                    s = num / den;
                } else {
                    break;
                }
            }
            let d5 = half::f16::from_f32(d8 * s).to_le_bytes();
            db[0] = d5[0];
            db[1] = d5[1];
            let mut qh = 0u32;
            for j in 0..16 {
                let q0 = q[j] as u32;
                let q1 = q[j + 16] as u32;
                db[6 + j] = ((q0 & 0xF) | ((q1 & 0xF) << 4)) as u8;
                qh |= ((q0 >> 4) & 1) << j;
                qh |= ((q1 >> 4) & 1) << (j + 16);
            }
            db[2..6].copy_from_slice(&qh.to_le_bytes());
        }
    });
    out
}

/// Load a DSpark matrix onto GPU; when `quant_ty` is `Some(Q4_0 | Q5_0)` and the tensor is `Q8_0`, re-quantize before
/// uploading so both VRAM footprint and memory bandwidth drop (host mmap stays untouched for CPU fallback).
fn load_dspark_mat<'a>(g: &'a Gguf, name: &str, quant_ty: Option<GgmlType>, saved_bytes: &mut usize) -> Result<Mat<'a>> {
    let Some(dst_ty) = quant_ty else {
        return Mat::load(g, name);
    };
    let mut m = Mat::load_host(g, name)?;
    if m.ty != GgmlType::Q8_0 || m.cols % 32 != 0 {
        return Mat::load(g, name);
    }
    if let Some(dm) = dev::get() {
        let qbytes = match dst_ty {
            GgmlType::Q4_0 => q8_0_to_q4_0(m.data, m.rows, m.cols),
            GgmlType::Q5_0 => q8_0_to_q5_0(m.data, m.rows, m.cols),
            _ => return Mat::load(g, name),
        };
        let mut d = dm.lock().unwrap();
        let gpu_idx = d.pick(qbytes.len());
        m.gpu = d.upload_on(gpu_idx, &qbytes, dst_ty, m.rows, m.cols, m.scale);
        if m.gpu.is_some() {
            *saved_bytes += m.data.len().saturating_sub(qbytes.len());
        }
    }
    Ok(m)
}

impl DsparkDrafter {
    pub fn open(path: &Path) -> Result<Self> {
        let g = Box::new(Gguf::open(path)?);
        // SAFETY: `g` is boxed and stored as `_gguf` (the last field of `DsparkDrafter`), so its mmap lives as long
        // as the struct and is dropped after all `Mat<'static>` slices that point into it.
        let g_ref: &'static Gguf = unsafe { &*(&*g as *const Gguf) };
        let arch = g_ref.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == "dflash", "{}: expected architecture 'dflash', got '{arch}'", path.display());
        let u = |k: &str| -> Result<usize> { Ok(g_ref.get(k)?.as_u64().with_context(|| k.to_string())? as usize) };
        let f = |k: &str| -> Result<f32> { g_ref.get(k)?.as_f32().with_context(|| k.to_string()) };

        let n_layer = u("dflash.block_count")?;
        let n_embd = u("dflash.embedding_length")?;
        let n_ff = u("dflash.feed_forward_length")?;
        let n_head = u("dflash.attention.head_count")?;
        let n_head_kv = u("dflash.attention.head_count_kv")?;
        let head_dim = u("dflash.attention.key_length")?;
        let rope_theta = f("dflash.rope.freq_base").unwrap_or(1_000_000.0);
        let eps = f("dflash.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let block_size = u("dflash.block_size").unwrap_or(8);
        let n_swa = u("dflash.attention.sliding_window").unwrap_or(1024);
        let swa: Vec<bool> = g_ref
            .get("dflash.attention.sliding_window_pattern")?
            .as_arr()
            .context("dflash.attention.sliding_window_pattern")?
            .iter()
            .map(|v| match v {
                crate::gguf::Value::Bool(b) => *b,
                other => other.as_u64().unwrap_or(0) != 0,
            })
            .collect();
        ensure!(swa.len() == n_layer, "dspark: sliding_window_pattern len {} != {n_layer}", swa.len());
        let tl_arr = g_ref.get("dflash.target_layers")?.as_arr().context("dflash.target_layers")?;
        ensure!(tl_arr.len() == 4, "dspark: expected 4 target_layers, got {}", tl_arr.len());
        let mut target_layers = [0usize; 4];
        for (i, v) in tl_arr.iter().enumerate() {
            target_layers[i] = v.as_u64().context("dflash.target_layers entry")? as usize;
        }

        let markov_w1 = host_mat(g_ref, "markov_w1.weight")?;
        let rank = markov_w1.cols;
        let fuse = if g_ref.tensors.contains_key("dspark_fuse.weight") {
            let f = f32s(g_ref, "dspark_fuse.weight")?;
            ensure!(f.len() == 4 * (n_layer + 1), "dspark_fuse.weight len {} != {}", f.len(), 4 * (n_layer + 1));
            f
        } else {
            let mut f = Vec::with_capacity(4 * (n_layer + 1));
            for il in 0..n_layer {
                let row = f32s(g_ref, &format!("blk.{il}.ctx_mix.weight"))?;
                ensure!(row.len() == 4, "blk.{il}.ctx_mix.weight len {} != 4", row.len());
                f.extend_from_slice(&row);
            }
            let row = f32s(g_ref, "markov_ctx_mix.weight")?;
            ensure!(row.len() == 4, "markov_ctx_mix.weight len {} != 4", row.len());
            f.extend_from_slice(&row);
            f
        };
        let dspark_norm = if g_ref.tensors.contains_key("dspark_norm.weight") {
            f32s(g_ref, "dspark_norm.weight")?
        } else {
            f32s(g_ref, "markov_ctx_norm.weight")?
        };
        let token_embd_norm = if g_ref.tensors.contains_key("token_embd_norm.weight") {
            Some(f32s(g_ref, "token_embd_norm.weight")?)
        } else {
            None
        };
        let mask_embd = f32s(g_ref, "mask_embd.weight")?;
        ensure!(mask_embd.len() >= n_embd && mask_embd.len() % n_embd == 0, "dspark: mask_embd.weight len {} is not rows of {n_embd}", mask_embd.len());
        let output_norm = f32s(g_ref, "output_norm.weight")?;
        let joint_proj = host_mat(g_ref, "joint_proj.weight")?;
        let joint_proj_b = f32s(g_ref, "joint_proj.bias")?;
        let markov_head = if g_ref.tensors.contains_key("markov_w2.weight") {
            let (w2, bias) = (host_mat(g_ref, "markov_w2.weight")?, f32s(g_ref, "markov_w2.bias")?);
            ensure!(w2.cols == rank, "dspark: markov_w2.weight has {} columns, markov_w1 gives rank {rank}", w2.cols);
            ensure!(bias.len() == w2.rows, "dspark: markov_w2.bias len {} != {} rows of markov_w2.weight", bias.len(), w2.rows);
            MarkovHead::Logits { w2, bias, gpu: std::sync::OnceLock::new() }
        } else {
            MarkovHead::HiddenOut {
                weight: host_mat(g_ref, "dspark_hidden_out.weight")?,
                bias: f32s(g_ref, "dspark_hidden_out.bias")?,
            }
        };

        let q4_mode: u32 = std::env::var("STRATA_DSPARK_Q4")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2);
        let mut saved_q4 = 0usize;
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            let p = |s: &str| format!("blk.{il}.{s}");
            let v = |s: &str| f32s(g_ref, &p(s));
            let dflare_norm = if g_ref.tensors.contains_key(&p("dflare_norm.weight")) {
                v("dflare_norm.weight")?
            } else {
                v("ctx_norm.weight")?
            };
            let (q_attn, q_ffn) = match q4_mode {
                1 => (None, Some(GgmlType::Q4_0)),
                2 => (Some(GgmlType::Q4_0), Some(GgmlType::Q4_0)),
                3 => (Some(GgmlType::Q5_0), Some(GgmlType::Q5_0)),
                4 => (Some(GgmlType::Q5_0), Some(GgmlType::Q4_0)),
                _ => (None, None),
            };
            layers.push(DsparkLayer {
                swa: swa[il],
                dflare_norm,
                attn_k_ctx: load_dspark_mat(g_ref, &p("attn_k_ctx.weight"), q_attn, &mut saved_q4)?,
                attn_v_ctx: load_dspark_mat(g_ref, &p("attn_v_ctx.weight"), q_attn, &mut saved_q4)?,
                attn_k_ctx_norm: v("attn_k_ctx_norm.weight")?,
                attn_norm: v("attn_norm.weight")?,
                wq: load_dspark_mat(g_ref, &p("attn_q.weight"), q_attn, &mut saved_q4)?,
                wk: load_dspark_mat(g_ref, &p("attn_k.weight"), q_attn, &mut saved_q4)?,
                wv: load_dspark_mat(g_ref, &p("attn_v.weight"), q_attn, &mut saved_q4)?,
                wo: load_dspark_mat(g_ref, &p("attn_output.weight"), q_attn, &mut saved_q4)?,
                attn_q_norm: v("attn_q_norm.weight")?,
                attn_k_norm: v("attn_k_norm.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                ffn_gate: load_dspark_mat(g_ref, &p("ffn_gate.weight"), q_ffn, &mut saved_q4)?,
                ffn_up: load_dspark_mat(g_ref, &p("ffn_up.weight"), q_ffn, &mut saved_q4)?,
                ffn_down: load_dspark_mat(g_ref, &p("ffn_down.weight"), q_ffn, &mut saved_q4)?,
            });
        }
        if saved_q4 > 0 {
            crate::detail!(
                "inkling2: DSpark Q8_0->Q4_0 (mode {q4_mode}) saved {:.1} MiB VRAM",
                saved_q4 as f64 / (1024.0 * 1024.0)
            );
        }

        Ok(Self {
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ff,
            rank,
            block_size,
            n_swa,
            eps,
            rope_theta,
            target_layers,
            fuse,
            dspark_norm,
            token_embd_norm,
            mask_embd,
            output_norm,
            markov_w1,
            joint_proj,
            joint_proj_b,
            markov_head,
            layers,
            k_cache: vec![Vec::new(); n_layer],
            v_cache: vec![Vec::new(); n_layer],
            ctx_cache: Vec::new(),
            gpu: None,
            gpu_tried: false,
            kv_len: 0,
            _gguf: g,
        })
    }

    /// Initialize GPU DSpark state on GPU 0 if supported and all layer matrices live on GPU 0.
    pub fn ensure_gpu(&mut self, max_ctx: usize) -> bool {
        if self.gpu.is_some() { return true; }
        if self.gpu_tried { return false; }
        self.gpu_tried = true;
        if std::env::var_os("STRATA_DSPARK_CPU").is_some_and(|v| !v.is_empty() && v != "0") {
            return false;
        }
        if self.n_embd % 32 != 0 || self.head_dim % 32 != 0 || self.rank % 32 != 0 || self.n_ff % 32 != 0 {
            return false;
        }
        let w1_ty = match self.markov_w1.ty {
            GgmlType::Q8_0 => 0u32,
            GgmlType::F16 => 1u32,
            GgmlType::F32 => 2u32,
            _ => return false,
        };
        let MarkovHead::Logits { w2, bias, .. } = &self.markov_head else { return false; };
        let Some(dm) = dev::get() else { return false; };
        let Ok(d) = dm.lock() else { return false; };
        let be = &*d.parts[0].be;
        if !be.has_dspark_gpu() { return false; }
        let on0 = |m: &Mat| !m.host_only() && d.on_first(m);
        for l in &self.layers {
            if ![&l.attn_k_ctx, &l.attn_v_ctx, &l.wq, &l.wk, &l.wv, &l.wo, &l.ffn_gate, &l.ffn_up, &l.ffn_down]
                .into_iter().all(on0)
            {
                return false;
            }
        }
        let up = |v: &[f32]| -> Result<Buf> {
            let b = be.alloc(v.len() * 4)?;
            be.put(v, &b, 0)?;
            Ok(b)
        };
        let build = || -> Result<DsparkGpu> {
            let (bs, n, nh, nkv, hd, nf, r) = (self.block_size, self.n_embd, self.n_head, self.n_head_kv, self.head_dim, self.n_ff, self.rank);
            let (qd, kw) = (nh * hd, nkv * hd);
            let cap = max_ctx.min(4096).max(self.kv_len + bs + 64);
            let (kwk, kwv) = (be.kv_words(kw, hd), be.kv_words_v(kw, hd));
            let mut fuse_sm = Vec::with_capacity(4 * (self.n_layer + 1));
            for row in 0..=self.n_layer {
                let mut w = self.fuse[row * 4..(row + 1) * 4].to_vec();
                crate::ops::softmax(&mut w);
                fuse_sm.extend_from_slice(&w);
            }
            let mut mix_norms = Vec::with_capacity((self.n_layer + 1) * n);
            for l in &self.layers { mix_norms.extend_from_slice(&l.dflare_norm); }
            mix_norms.extend_from_slice(&self.dspark_norm);
            let per_pos_mask = self.mask_embd.len() >= (bs - 1) * n;
            let mut mask_flat = Vec::with_capacity((bs - 1) * n);
            for i in 1..bs {
                let src = if per_pos_mask { &self.mask_embd[(i - 1) * n..i * n] } else { &self.mask_embd[..n] };
                mask_flat.extend_from_slice(src);
            }
            let is_vk = be.name() == "vulkan";
            let kv_host = super::forward::device::ink_kv_host() && is_vk;
            let alloc_kv = |bytes: usize| -> Result<Buf> {
                if kv_host {
                    be.alloc_host(bytes)
                } else {
                    match be.alloc(bytes) {
                        Ok(b) => Ok(b),
                        Err(_) if is_vk => be.alloc_host(bytes),
                        Err(e) => Err(e),
                    }
                }
            };
            let mut layers = Vec::with_capacity(self.n_layer);
            for l in &self.layers {
                layers.push(DsparkGpuLayer {
                    attn_k_ctx_norm: up(&l.attn_k_ctx_norm)?,
                    attn_norm: up(&l.attn_norm)?,
                    attn_q_norm: up(&l.attn_q_norm)?,
                    attn_k_norm: up(&l.attn_k_norm)?,
                    ffn_norm: up(&l.ffn_norm)?,
                    kc: alloc_kv(2 * cap * kwk)?,
                    vc: alloc_kv(2 * cap * kwv)?,
                });
            }
            // Committed context cache + markov_w1 live in pinned host RAM (0 MiB VRAM) with GPU device pointers.
            let ctx_cache = be.alloc_host(cap * n * 4)?;
            let w1_host = be.alloc_host(self.markov_w1.data.len())?;
            be.htod(self.markov_w1.data, &w1_host, 0)?;
            let joint_proj = be.upload(&crate::weights::Tensor {
                ty: self.joint_proj.ty,
                rows: self.joint_proj.rows,
                cols: self.joint_proj.cols,
                data: self.joint_proj.data,
                scale: self.joint_proj.scale,
            })?;
            let joint_proj_b = up(&self.joint_proj_b)?;
            let nv_full = w2.rows.min(bias.len());
            let shortlist_env = std::env::var("STRATA_DSPARK_SHORTLIST")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(49152);
            let dyn_env = std::env::var("STRATA_DSPARK_DYN")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(512)
                .min(4096);
            let (w2_gpu, w2_bias, short_ids, short_ids_cpu, n_static, dyn_cap, in_static) = if shortlist_env > 0 && shortlist_env < nv_full {
                let n_short = shortlist_env.clamp(4096, nv_full);
                let dyn_cap = dyn_env.min(nv_full.saturating_sub(n_short));
                let nv_tot = n_short + dyn_cap;
                let base_n = 2048usize.min(n_short);
                let mut ids: Vec<u32> = (0..base_n as u32).collect();
                let mut rest: Vec<usize> = (base_n..nv_full).collect();
                let take = n_short - base_n;
                if take < rest.len() {
                    rest.select_nth_unstable_by(take, |&a, &b| bias[b].total_cmp(&bias[a]));
                    rest.truncate(take);
                }
                ids.extend(rest.into_iter().map(|i| i as u32));
                ids.sort_unstable();
                let mut in_static = vec![0u8; nv_full.div_ceil(8)];
                for &id in &ids {
                    let i = id as usize;
                    in_static[i >> 3] |= 1u8 << (i & 7);
                }
                let row_bytes = (w2.cols / w2.ty.block_elems()) * w2.ty.block_bytes();
                let mut w2_sub = vec![0u8; nv_tot * row_bytes];
                let mut bias_sub = vec![-1e20f32; nv_tot];
                for (slot, &id) in ids.iter().enumerate() {
                    let i = id as usize;
                    w2_sub[slot * row_bytes..(slot + 1) * row_bytes]
                        .copy_from_slice(&w2.data[i * row_bytes..(i + 1) * row_bytes]);
                    bias_sub[slot] = bias[i];
                }
                ids.resize(nv_tot, 0);
                let w2_t = be.upload(&crate::weights::Tensor {
                    ty: w2.ty,
                    rows: nv_tot,
                    cols: w2.cols,
                    data: &w2_sub,
                    scale: w2.scale,
                })?;
                let bias_b = up(&bias_sub)?;
                let ids_i32: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
                let ids_b = be.alloc(ids_i32.len() * 4)?;
                be.put(&ids_i32, &ids_b, 0)?;
                (w2_t, bias_b, Some(ids_b), ids, n_short, dyn_cap, in_static)
            } else {
                let w2_t = be.upload(&crate::weights::Tensor {
                    ty: w2.ty,
                    rows: w2.rows,
                    cols: w2.cols,
                    data: w2.data,
                    scale: w2.scale,
                })?;
                (w2_t, up(bias)?, None, Vec::new(), 0, 0, Vec::new())
            };
            let w2_rows = w2_gpu.rows;
            let xq_bytes = |rows: usize, cols: usize| (rows * (cols + cols / 8)).next_multiple_of(16);
            const INJECT_CHUNK: usize = 64;
            let xq_layer_stride = xq_bytes(INJECT_CHUNK, n);
            let k_chunk = bs.max(INJECT_CHUNK);
            Ok(DsparkGpu {
                fuse_sm: up(&fuse_sm)?,
                mix_norms: up(&mix_norms)?,
                mask_embd: up(&mask_flat)?,
                output_norm: up(&self.output_norm)?,
                layers,
                cap,
                ctx_cache,
                joint_proj,
                joint_proj_b,
                w2: w2_gpu,
                w2_bias,
                out_w_short: None,
                out_w_short_tried: false,
                short_ids,
                short_ids_cpu,
                n_static,
                dyn_cap,
                in_static,
                dyn_map: std::collections::HashMap::new(),
                dyn_ring: vec![u32::MAX; dyn_cap],
                dyn_next: 0,
                dyn_scanned: 0,
                w1_host,
                w1_ty,
                x: be.alloc(bs * n * 4)?,
                h: be.alloc(bs * n * 4)?,
                hq: be.alloc(xq_bytes(bs, n))?,
                q: be.alloc(bs * qd * 4)?,
                k_tmp: be.alloc(self.n_layer * k_chunk * kw * 4)?,
                k_out: be.alloc(self.n_layer * k_chunk * kw * 4)?,
                v_tmp: be.alloc(self.n_layer * k_chunk * kw * 4)?,
                att: be.alloc(bs * qd * 4)?,
                attp: be.alloc(bs * nh * ATT_SPLITS.max(64) * (hd + 2) * 4)?,
                attq: be.alloc(xq_bytes(bs, qd))?,
                mix: be.alloc(bs * n * 4)?,
                ge: be.alloc(bs * nf * 4)?,
                ue: be.alloc(bs * nf * 4)?,
                ffq: be.alloc(xq_bytes(bs, nf))?,
                ye: be.alloc(bs * n * 4)?,
                mix_out: be.alloc(self.n_layer * INJECT_CHUNK * n * 4)?,
                mix_xq: be.alloc(self.n_layer * xq_layer_stride)?,
                xq_layer_stride,
                step_swa: be.alloc(2 * bs * 4)?,
                step_full: be.alloc(2 * bs * 4)?,
                // rms_norm_rope_kv reads only step[0] and offsets each token t = r / nkv by +t.
                ctx_step: be.alloc(2 * 4)?,
                mk_state: be.alloc(r * 4)?,
                mk_joint_in: be.alloc((2 * r + 2 * n) * 4)?,
                mk_joint: be.alloc(3 * r * 4)?,
                mk_latent: be.alloc(r * 4)?,
                mk_drafts: be.alloc(bs * 4)?,
                mk_pos_anchor: be.alloc(2 * 4)?,
                tmp_logits: be.alloc(w2_rows * 4)?,
                graph_keys: Vec::new(),
            })
        };
        match build() {
            Ok(g) => {
                if g.short_ids.is_some() {
                    crate::detail!("inkling2: GPU DSpark active ({} layers, cap {}, Markov shortlist {}/{})", self.n_layer, g.cap, g.short_ids_cpu.len(), self.markov_w1.rows);
                } else {
                    crate::detail!("inkling2: GPU DSpark active ({} layers, cap {}, Markov head on GPU)", self.n_layer, g.cap);
                }
                self.gpu = Some(g);
                true
            }
            Err(e) => {
                crate::say!("inkling2: GPU DSpark init failed ({e:#}); falling back to CPU DSpark");
                false
            }
        }
    }

    pub fn gpu_active(&self) -> bool { self.gpu.is_some() }

    /// Pre-grow GPU DSpark KV and context cache to cover `need_pos` before a long prefill so we allocate once instead
    /// of reallocating and copying on every chunk boundary.
    pub fn prepare_gpu(&mut self, need_pos: usize, max_ctx: usize) -> Result<()> {
        if self.gpu.is_none() { return Ok(()); }
        let dm = dev::get().context("dspark gpu: no device")?;
        let d = dm.lock().map_err(|_| anyhow::anyhow!("GPU device lock poisoned"))?;
        let be = &*d.parts[0].be;
        self.ensure_gpu_cap(be, need_pos + self.block_size, max_ctx)
    }

    fn ensure_gpu_cap(&mut self, be: &dyn Backend, need: usize, max_ctx: usize) -> Result<()> {
        let g = self.gpu.as_mut().unwrap();
        if need <= g.cap { return Ok(()); }
        let new_cap = (need + need / 4).next_multiple_of(1024).min(max_ctx + self.block_size).max(need);
        let (kw, hd, n) = (self.n_head_kv * self.head_dim, self.head_dim, self.n_embd);
        let (rk, rv) = (2 * be.kv_words(kw, hd), 2 * be.kv_words_v(kw, hd));
        be.sync()?;
        for key in g.graph_keys.drain(..) { be.graph_drop(key)?; }
        let is_vk = be.name() == "vulkan";
        let mut use_host_kv = super::forward::device::ink_kv_host() && is_vk;
        if !use_host_kv && is_vk {
            let n_vram_layers = self.layers.iter().filter(|l| !(l.swa && new_cap > 8192)).count();
            let need_bytes = n_vram_layers * new_cap * (rk + rv) + new_cap * rk.max(rv) + (128 << 20);
            if be.mem_info().is_ok_and(|(free, _)| free < need_bytes) {
                use_host_kv = true;
            }
        }
        for (il, gl) in g.layers.iter_mut().enumerate() {
            // SWA DSpark layers only ever read the last ~1025 rows (~1.2 MB), so past 8K place them in host GTT
            // to free ~288 MiB of VRAM at 128K for full-attention KV at zero measurable speed cost.
            let layer_host = use_host_kv || (is_vk && self.layers[il].swa && new_cap > 8192);
            let mut alloc_one = |bytes: usize| -> Result<Buf> {
                if layer_host {
                    be.alloc_host(bytes)
                } else {
                    match be.alloc(bytes) {
                        Ok(b) => Ok(b),
                        Err(_) if is_vk => {
                            use_host_kv = true;
                            be.alloc_host(bytes)
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            let nk = alloc_one(new_cap * rk)?;
            let nv = alloc_one(new_cap * rv)?;
            if self.kv_len > 0 {
                be.dtod(&gl.kc, 0, &nk, 0, self.kv_len * rk)?;
                be.dtod(&gl.vc, 0, &nv, 0, self.kv_len * rv)?;
                be.sync()?;
            }
            gl.kc = nk;
            gl.vc = nv;
        }
        let nctx = be.alloc_host(new_cap * n * 4)?;
        if self.kv_len > 0 {
            be.dtod(&g.ctx_cache, 0, &nctx, 0, self.kv_len * n * 4)?;
        }
        g.ctx_cache = nctx;
        g.cap = new_cap;
        be.sync()?;
        Ok(())
    }

    /// Inject `keep` tokens (`pos0..pos0+keep`) directly from target GPU `dspark_buf` (`[4][nt][n_embd]`) with zero CPU copies.
    pub fn inject_subset_gpu(&mut self, pos0: usize, keep: usize, nt: usize, feats_addr: u64, max_ctx: usize) -> Result<()> {
        if keep == 0 { return Ok(()); }
        let (n, kw, hd, nkv, n_layer, eps, theta) = (self.n_embd, self.n_head_kv * self.head_dim, self.head_dim, self.n_head_kv, self.n_layer, self.eps, self.rope_theta);
        self.truncate(pos0);
        let dm = dev::get().context("dspark gpu: no device")?;
        let d = dm.lock().map_err(|_| anyhow::anyhow!("GPU device lock poisoned"))?;
        let be = &*d.parts[0].be;
        self.ensure_gpu_cap(be, pos0 + keep + self.block_size, max_ctx)?;
        let g = self.gpu.as_ref().unwrap();
        let w = |m: &Mat| d.tensor(m.gpu.unwrap());
        const INJECT_CHUNK: usize = 64;
        for t0 in (0..keep).step_by(INJECT_CHUNK) {
            let bt = (keep - t0).min(INJECT_CHUNK);
            let p0 = pos0 + t0;
            // rms_norm_rope_kv reads step[0] (p0) and computes position p0 + r / nkv for all bt tokens.
            be.put(&[p0 as i32, 0i32], &g.ctx_step, 0)?;
            let feats_chunk = feats_addr + (4 * t0 * n) as u64;
            let use_gemm = bt > crate::cpu_worker::TMAX;
            be.dspark_mix_norm(
                feats_chunk, g.fuse_sm.addr(), g.mix_norms.addr(),
                g.mix_out.addr(), if use_gemm { 0 } else { g.mix_xq.addr() }, g.ctx_cache.addr(),
                nt, bt, n, n_layer, p0, g.xq_layer_stride, eps,
            )?;
            if use_gemm {
                for il in 0..n_layer {
                    let l = &self.layers[il];
                    let x_a = g.mix_out.addr() + (4 * il * bt * n) as u64;
                    let k_a = g.k_tmp.addr() + (4 * il * bt * kw) as u64;
                    let v_a = g.v_tmp.addr() + (4 * il * bt * kw) as u64;
                    be.gemm_dense(w(&l.attn_k_ctx), bt, x_a, n, k_a, kw, 0)?;
                    be.gemm_dense(w(&l.attn_v_ctx), bt, x_a, n, v_a, kw, crate::backend::SAME_X)?;
                }
            } else {
                be.batch(&mut || {
                    for il in 0..n_layer {
                        let l = &self.layers[il];
                        let x_a = g.mix_out.addr() + (4 * il * bt * n) as u64;
                        let xq_a = g.mix_xq.addr() + (il * g.xq_layer_stride) as u64;
                        let k_a = g.k_tmp.addr() + (4 * il * bt * kw) as u64;
                        let v_a = g.v_tmp.addr() + (4 * il * bt * kw) as u64;
                        be.gemvq2(w(&l.attn_k_ctx), w(&l.attn_v_ctx), x_a, n, xq_a, k_a, v_a, bt)?;
                    }
                    Ok(())
                })?;
            }
            be.batch(&mut || {
                for il in 0..n_layer {
                    let gl = &g.layers[il];
                    let k_a = g.k_tmp.addr() + (4 * il * bt * kw) as u64;
                    let ko_a = g.k_out.addr() + (4 * il * bt * kw) as u64;
                    let v_a = g.v_tmp.addr() + (4 * il * bt * kw) as u64;
                    be.rms_norm_rope_kv(
                        k_a, hd, gl.attn_k_ctx_norm.addr(), ko_a,
                        hd, bt * nkv, eps, nkv, hd, g.ctx_step.addr(), theta,
                        v_a, gl.kc.addr(), gl.vc.addr(),
                    )?;
                }
                Ok(())
            })?;
        }
        self.kv_len = pos0 + keep;
        Ok(())
    }

    /// Draft up to `max_draft` (`<= 7`) tokens 100% on GPU (3 non-causal layers + target LM head + chained Markov RNN)
    /// inside a single recorded Vulkan graph.
    pub fn draft_gpu(
        &mut self,
        target: &mut Inkling2Model,
        anchor_tok: u32,
        pos0: usize,
        max_draft: usize,
        logits_buf_addr: u64,
        out_w_gpu: u32,
        _vrows: usize,
    ) -> Result<Vec<u32>> {
        let count = max_draft.min(self.block_size.saturating_sub(1));
        if count == 0 || pos0 == 0 || pos0 > self.kv_len {
            return Ok(Vec::new());
        }
        let bs = if let Ok(v) = std::env::var("STRATA_DSPARK_BS").ok().and_then(|s| s.parse::<usize>().ok()).ok_or(()) {
            v.clamp(count + 1, self.block_size)
        } else if std::env::var("STRATA_DSPARK_TRIM_BS").ok().as_deref() != Some("0") {
            (count + 1).min(self.block_size)
        } else {
            self.block_size
        };
        let (n, nh, nkv, hd, nf, r) = (self.n_embd, self.n_head, self.n_head_kv, self.head_dim, self.n_ff, self.rank);
        let (qd, _kw, eps, theta) = (nh * hd, nkv * hd, self.eps, self.rope_theta);
        let scale = 1.0 / (hd as f32).sqrt();
        let n_vocab = target.cfg.n_vocab;

        // 1. Anchor embedding (1 row = 9 KB) uploaded inline; mask rows copied on GPU inside the graph.
        let mut anchor_emb = vec![0.0f32; n];
        if let Some(norm_w) = &self.token_embd_norm {
            let mut emb = vec![0.0f32; n];
            target.embed_raw(anchor_tok, &mut emb);
            rms_norm_w(&emb, norm_w, eps, &mut anchor_emb);
        } else {
            target.embed_normed(anchor_tok, &mut anchor_emb);
        }

        let dm = dev::get().context("dspark gpu: no device")?;
        let d = dm.lock().map_err(|_| anyhow::anyhow!("GPU device lock poisoned"))?;
        let be = &*d.parts[0].be;
        self.ensure_gpu_cap(be, pos0 + bs, target.max_ctx)?;
        let g = self.gpu.as_mut().unwrap();
        let MarkovHead::Logits { w2: w2_host, bias: bias_host, .. } = &self.markov_head else {
            anyhow::bail!("dspark gpu: expected Logits head");
        };
        // Lazily pack target `output.weight` rows for the shortlist contiguously in VRAM (~26 MiB at 16k+512),
        // turning scattered `gemv_rows_n` (452 us) into dense `gemvq` (~75 us).
        if g.short_ids.is_some() && !g.out_w_short_tried {
            g.out_w_short_tried = true;
            let use_contig = std::env::var("STRATA_DSPARK_CONTIG").map_or(true, |v| v != "0");
            let ow = &target.output;
            let max_static = g.short_ids_cpu[..g.n_static].iter().copied().max().unwrap_or(0) as usize;
            if use_contig && ow.ty != GgmlType::F16 && ow.cols == n && max_static < ow.rows {
                let rb = ow.ty.row_bytes(ow.cols as u64);
                let nv_tot = g.short_ids_cpu.len();
                let mut packed = vec![0u8; nv_tot * rb];
                for (i, &id) in g.short_ids_cpu[..g.n_static].iter().enumerate() {
                    let src_i = id as usize;
                    packed[i * rb..(i + 1) * rb].copy_from_slice(&ow.data[src_i * rb..(src_i + 1) * rb]);
                }
                match be.upload(&crate::weights::Tensor {
                    ty: ow.ty,
                    rows: nv_tot,
                    cols: ow.cols,
                    data: &packed,
                    scale: ow.scale,
                }) {
                    Ok(t) => {
                        crate::detail!(
                            "inkling2: GPU DSpark packed contiguous out_w_short ({}x{} {}, {:.1} MiB, +{} dyn slots)",
                            nv_tot, ow.cols, ow.ty.name(), packed.len() as f64 / (1024.0 * 1024.0), g.dyn_cap
                        );
                        g.out_w_short = Some(t);
                    }
                    Err(e) => {
                        crate::detail!("inkling2: DSpark out_w_short alloc skipped ({e:#}); using indirect gemv_rows_n");
                    }
                }
            }
        }
        // Maintain dynamic ring of prompt/context rare tokens outside the static shortlist so domain/code/needle
        // tokens get scored in the same contiguous `gemvq` with zero graph invalidation.
        let static_in_vocab = g.n_static > 0 && (g.short_ids_cpu[g.n_static - 1] as usize) < n_vocab;
        if g.dyn_cap > 0 && static_in_vocab && let Some(ref sb) = g.short_ids {
            if target.toks.len() < g.dyn_scanned {
                g.dyn_map.clear();
                g.dyn_ring.fill(u32::MAX);
                g.dyn_next = 0;
                g.dyn_scanned = 0;
                g.short_ids_cpu[g.n_static..].fill(0);
                let neg = vec![-1e20f32; g.dyn_cap];
                be.put(&neg, &g.w2_bias, g.n_static)?;
            }
            let nv_lim = w2_host.rows.min(bias_host.len()).min(n_vocab).min(target.output.rows);
            let mut updates: Vec<(usize, u32)> = Vec::new();
            let scan_from = g.dyn_scanned.min(target.toks.len());
            for &tok in target.toks[scan_from..].iter().chain(std::iter::once(&anchor_tok)) {
                let ti = tok as usize;
                if ti < nv_lim
                    && (g.in_static[ti >> 3] & (1u8 << (ti & 7))) == 0
                    && !g.dyn_map.contains_key(&tok)
                {
                    let slot = g.dyn_next;
                    g.dyn_next = (g.dyn_next + 1) % g.dyn_cap;
                    let evicted = g.dyn_ring[slot];
                    if evicted != u32::MAX {
                        g.dyn_map.remove(&evicted);
                    }
                    g.dyn_ring[slot] = tok;
                    g.dyn_map.insert(tok, slot);
                    g.short_ids_cpu[g.n_static + slot] = tok;
                    updates.push((slot, tok));
                }
            }
            g.dyn_scanned = target.toks.len();
            if !updates.is_empty() {
                let w2_rb = (w2_host.cols / w2_host.ty.block_elems()) * w2_host.ty.block_bytes();
                let ow = &target.output;
                let ow_rb = ow.ty.row_bytes(ow.cols as u64);
                // Collapse updates into at most 2 contiguous slot ranges (or full ring if > dyn_cap updates).
                let ranges: Vec<(usize, usize)> = if updates.len() >= g.dyn_cap {
                    vec![(0, g.dyn_cap)]
                } else {
                    let s0 = updates[0].0;
                    let len = updates.len();
                    if s0 + len <= g.dyn_cap {
                        vec![(s0, len)]
                    } else {
                        let first = g.dyn_cap - s0;
                        vec![(s0, first), (0, len - first)]
                    }
                };
                for (s0, len) in ranges {
                    let idx0 = g.n_static + s0;
                    let mut ids_i32 = Vec::with_capacity(len);
                    let mut bias_v = Vec::with_capacity(len);
                    let mut w2_v = vec![0u8; len * w2_rb];
                    let mut ow_v = if g.out_w_short.is_some() { vec![0u8; len * ow_rb] } else { Vec::new() };
                    for j in 0..len {
                        let tok = g.dyn_ring[s0 + j];
                        if tok == u32::MAX {
                            ids_i32.push(0i32);
                            bias_v.push(-1e20f32);
                        } else {
                            let ti = tok as usize;
                            ids_i32.push(tok as i32);
                            bias_v.push(bias_host[ti]);
                            w2_v[j * w2_rb..(j + 1) * w2_rb]
                                .copy_from_slice(&w2_host.data[ti * w2_rb..(ti + 1) * w2_rb]);
                            if !ow_v.is_empty() {
                                ow_v[j * ow_rb..(j + 1) * ow_rb]
                                    .copy_from_slice(&ow.data[ti * ow_rb..(ti + 1) * ow_rb]);
                            }
                        }
                    }
                    be.put(&ids_i32, sb, idx0)?;
                    be.put(&bias_v, &g.w2_bias, idx0)?;
                    be.htod(&w2_v, g.w2.buf(), idx0 * w2_rb)?;
                    if let Some(ref ow_short) = g.out_w_short {
                        be.htod(&ow_v, ow_short.buf(), idx0 * ow_rb)?;
                    }
                }
            }
        }
        let (nv, short_ids_addr) = if let Some(ref sb) = g.short_ids {
            let n_act = if g.dyn_cap > 0 && static_in_vocab {
                g.short_ids_cpu.len().min(g.w2.rows)
            } else {
                g.short_ids_cpu[..g.n_static].partition_point(|&id| (id as usize) < n_vocab).min(g.w2.rows)
            };
            (n_act, sb.addr())
        } else {
            (n_vocab.min(g.w2.rows).min(g.w2_bias.len() / 4), 0u64)
        };
        ensure!(nv > 0, "dspark gpu: empty vocab intersection");

        let swa_steps: Vec<i32> = (0..bs).flat_map(|i| [(pos0 + i) as i32, 0]).collect();
        let full_pos = (pos0 + bs - 1) as i32;
        let full_steps: Vec<i32> = (0..bs).flat_map(|_| [full_pos, 0]).collect();

        be.put(&anchor_emb, &g.x, 0)?;
        be.put(&swa_steps, &g.step_swa, 0)?;
        be.put(&full_steps, &g.step_full, 0)?;
        be.put(&[pos0 as i32, anchor_tok as i32], &g.mk_pos_anchor, 0)?;

        let split_tier = if pos0 + bs <= 896 {
            1usize
        } else if pos0 + bs <= 4096 {
            16
        } else if pos0 + bs <= 16384 {
            32
        } else {
            64
        };
        let out_short_ptr = g.out_w_short.as_ref().map_or(0u64, |t| t.ptr);
        let key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::hash::DefaultHasher::new();
            (count, bs, nv, split_tier, short_ids_addr, out_short_ptr, logits_buf_addr, g.cap, g.ctx_cache.addr(), g.layers[0].kc.addr()).hash(&mut h);
            0x4453_504B_0000_0000u64 | (h.finish() & 0x0000_FFFF_FFFF_FFFF)
        };
        if !g.graph_keys.contains(&key) { g.graph_keys.push(key); }

        let g = self.gpu.as_ref().unwrap();
        let w = |m: &Mat| d.tensor(m.gpu.unwrap());
        let mut out_w = d.tensor(out_w_gpu).clone();
        if short_ids_addr == 0 {
            out_w.rows = nv.min(out_w.rows);
        }
        let vrows = if short_ids_addr != 0 { nv } else { out_w.rows };
        let n_swa = self.n_swa;
        let layers = &self.layers;

        be.graph(key, &mut || {
            be.dtod(&g.mask_embd, 0, &g.x, 4 * n, 4 * (bs - 1) * n)?;
            let mut res = 0u64;
            for (il, l) in layers.iter().enumerate() {
                let gl = &g.layers[il];
                be.rms_norm_q(g.x.addr(), n, gl.attn_norm.addr(), g.h.addr(), n, n, bs, eps, g.hq.addr(), res)?;
                be.batch(&mut || {
                    be.gemvq(w(&l.wq), g.h.addr(), n, g.hq.addr(), g.q.addr(), qd, bs)?;
                    be.gemvq2(w(&l.wk), w(&l.wv), g.h.addr(), n, g.hq.addr(), g.k_tmp.addr(), g.v_tmp.addr(), bs)
                })?;
                be.batch(&mut || {
                    be.rms_norm_rope(
                        g.q.addr(), hd, gl.attn_q_norm.addr(), g.q.addr(),
                        hd, bs * nh, eps, nh, hd, g.step_swa.addr(), theta,
                    )?;
                    be.rms_norm_rope_kv(
                        g.k_tmp.addr(), hd, gl.attn_k_norm.addr(), g.k_out.addr(),
                        hd, bs * nkv, eps, nkv, hd, g.step_swa.addr(), theta,
                        g.v_tmp.addr(), gl.kc.addr(), gl.vc.addr(),
                    )
                })?;
                let win = if l.swa { n_swa + bs } else { 0 };
                let splits = if split_tier == 1 { 1 } else if l.swa { 8 } else { split_tier };
                let attq_used = be.dspark_attn_q(
                    g.q.addr(), gl.kc.addr(), gl.vc.addr(),
                    g.att.addr(), g.attp.addr(), g.step_full.addr(),
                    nh, nkv, hd, scale, bs, g.attq.addr(), win, splits,
                )?;
                be.gemvq(w(&l.wo), g.att.addr(), qd, attq_used, g.mix.addr(), n, bs)?;
                be.rms_norm_q(g.x.addr(), n, gl.ffn_norm.addr(), g.h.addr(), n, n, bs, eps, g.hq.addr(), g.mix.addr())?;
                be.gemvq2(w(&l.ffn_gate), w(&l.ffn_up), g.h.addr(), n, g.hq.addr(), g.ge.addr(), g.ue.addr(), bs)?;
                let down = w(&l.ffn_down);
                let dq = if be.name() == "vulkan" && down.ty == GgmlType::Q8_0 && be.gemv_input(down.ty) == GemvInput::F32 {
                    be.swiglu(g.ge.addr(), g.ue.addr(), nf * bs)?;
                    0
                } else {
                    be.swiglu_q(g.ge.addr(), g.ue.addr(), nf, bs, g.ffq.addr())?
                };
                be.gemvq(down, g.ge.addr(), nf, dq, g.ye.addr(), n, bs)?;
                res = g.ye.addr();
            }
            // Output norm on draft slots 1..=count (fused with final residual add + quant_xq for target LM head).
            let off1 = (4 * n) as u64;
            be.rms_norm_q(g.x.addr() + off1, n, g.output_norm.addr(), g.h.addr() + off1, n, n, count, eps, g.hq.addr(), res + off1)?;
            if let Some(ref ow_short) = g.out_w_short {
                be.gemvq(ow_short, g.h.addr() + off1, n, g.hq.addr(), logits_buf_addr, vrows, count)?;
            } else if short_ids_addr != 0 {
                be.gemv_rows_n(&out_w, g.h.addr() + off1, n, g.hq.addr(), short_ids_addr, nv, logits_buf_addr, count)?;
            } else {
                be.gemvq(&out_w, g.h.addr() + off1, n, g.hq.addr(), logits_buf_addr, vrows, count)?;
            }

            // Chained Markov RNN across 0..count (zero intermediate CPU syncs!).
            for step in 0..count {
                be.dspark_markov(
                    g.w1_host.addr(), g.mk_state.addr(), g.h.addr(), g.ctx_cache.addr(),
                    g.mk_joint_in.addr(), 0, short_ids_addr, 0, g.mk_drafts.addr(), g.mk_pos_anchor.addr(),
                    r, n, step, nv, vrows, 0, g.w1_ty,
                )?;
                be.gemvq(&g.joint_proj, g.mk_joint_in.addr(), 2 * r + 2 * n, 0, g.mk_joint.addr(), 3 * r, 1)?;
                be.dspark_markov(
                    0, g.mk_state.addr(), 0, 0, 0, g.mk_joint.addr(), g.joint_proj_b.addr(),
                    g.mk_latent.addr(), 0, 0, r, n, step, nv, vrows, 1, 0,
                )?;
                be.gemvq(&g.w2, g.mk_latent.addr(), r, 0, g.tmp_logits.addr(), g.w2.rows, 1)?;
                be.dspark_markov(
                    0, 0, 0, 0, logits_buf_addr, g.tmp_logits.addr(), g.w2_bias.addr(),
                    0, 0, 0, r, n, step, nv, vrows, 2, 0,
                )?;
                be.argmax_rows(g.tmp_logits.addr(), nv, 1, g.mk_drafts.addr() + (4 * step) as u64)?;
            }
            Ok(())
        })?;

        let raw: Vec<i32> = be.get(&g.mk_drafts, 0, count)?;
        if short_ids_addr != 0 {
            Ok(raw.into_iter().map(|idx| g.short_ids_cpu[idx as usize]).collect())
        } else {
            Ok(raw.into_iter().map(|id| id as u32).collect())
        }
    }

    pub fn reset(&mut self) {
        self.truncate(0);
    }

    pub fn truncate(&mut self, len: usize) {
        if len == 0 && let Some(g) = &mut self.gpu {
            g.dyn_scanned = usize::MAX;
        }
        if len < self.kv_len {
            let kw = self.n_head_kv * self.head_dim;
            for il in 0..self.n_layer {
                if !self.k_cache[il].is_empty() {
                    self.k_cache[il].truncate(len * kw);
                    self.v_cache[il].truncate(len * kw);
                }
            }
            if !self.ctx_cache.is_empty() {
                self.ctx_cache.truncate(len * self.n_embd);
            }
            self.kv_len = len;
        }
    }

    /// Mix the 4 target layer features (`[4][nt][n_embd]`) for `keep` tokens (`0..keep`) using row `row` of `dspark_fuse`
    /// and RMS-normalize each token with `norm_w`.
    fn mix_features(&self, keep: usize, nt: usize, target_feats: &[f32], row: usize, norm_w: &[f32]) -> Vec<f32> {
        let n = self.n_embd;
        let mut w = self.fuse[row * 4..(row + 1) * 4].to_vec();
        crate::ops::softmax(&mut w);
        let mut out = vec![0.0f32; keep * n];
        out.par_chunks_mut(n).enumerate().for_each(|(t, dst)| {
            let mut mixed = vec![0.0f32; n];
            for k in 0..4 {
                let wk = w[k];
                let src = &target_feats[(k * nt + t) * n..(k * nt + t + 1) * n];
                for (m, &s) in mixed.iter_mut().zip(src) { *m += wk * s; }
            }
            rms_norm_w(&mixed, norm_w, self.eps, dst);
        });
        out
    }

    /// Inject the first `keep` tokens (`pos0 .. pos0 + keep`) of a target batch (`nt` tokens, `target_feats` `[4][nt][n_embd]`)
    /// into the DSpark KV cache and `committed_context`.
    pub fn inject_subset(&mut self, pos0: usize, keep: usize, nt: usize, target_feats: &[f32]) {
        if keep == 0 { return; }
        let (n, kw, hd, nkv) = (self.n_embd, self.n_head_kv * self.head_dim, self.head_dim, self.n_head_kv);
        assert_eq!(target_feats.len(), 4 * nt * n, "dspark: invalid target_feats size");
        self.truncate(pos0);
        for il in 0..self.n_layer {
            let ctx = self.mix_features(keep, nt, target_feats, il, &self.layers[il].dflare_norm);
            let l = &self.layers[il];
            let kv = matvec_rows_sets(&[(l.attn_k_ctx, 0), (l.attn_v_ctx, 0)], &ctx, keep);
            let (k_part, v_part) = kv.split_at(keep * kw);
            let mut k_vec = k_part.to_vec();
            let k_norm = &l.attn_k_ctx_norm;
            let eps = self.eps;
            let theta = self.rope_theta;
            k_vec.par_chunks_mut(kw).enumerate().for_each(|(t, row)| {
                let pos = pos0 + t;
                let mut tmp = vec![0.0f32; hd];
                for kh in 0..nkv {
                    let h = &mut row[kh * hd..(kh + 1) * hd];
                    tmp.copy_from_slice(h);
                    rms_norm_w(&tmp, k_norm, eps, h);
                    crate::ops::rope_neox(h, hd, pos, theta);
                }
            });
            self.k_cache[il].extend_from_slice(&k_vec);
            self.v_cache[il].extend_from_slice(v_part);
        }
        let committed = self.mix_features(keep, nt, target_feats, self.n_layer, &self.dspark_norm);
        self.ctx_cache.extend_from_slice(&committed);
        self.kv_len = pos0 + keep;
    }

    /// Draft up to `max_draft` (`<= 7`) tokens starting after `anchor_tok` (which will sit at `pos0`).
    /// Uses `committed_context[pos0 - 1]` and the committed KV cache `[0..pos0]`.
    pub fn draft(&self, target: &mut Inkling2Model, anchor_tok: u32, pos0: usize, max_draft: usize) -> Vec<u32> {
        let count = max_draft.min(self.block_size.saturating_sub(1));
        if count == 0 || pos0 == 0 || pos0 > self.kv_len {
            return Vec::new();
        }
        let (bs, n, nh, nkv, hd, nf) = (self.block_size, self.n_embd, self.n_head, self.n_head_kv, self.head_dim, self.n_ff);
        let (qd, kw, group) = (nh * hd, nkv * hd, nh / nkv);
        let scale = 1.0 / (hd as f32).sqrt();

        // 1. Build 8-token input: slot 0 is normed target token embedding of `anchor_tok`, slots 1..8 are `mask_embd`.
        let mut inp = vec![0.0f32; bs * n];
        if let Some(norm_w) = &self.token_embd_norm {
            let mut emb = vec![0.0f32; n];
            target.embed_raw(anchor_tok, &mut emb);
            rms_norm_w(&emb, norm_w, self.eps, &mut inp[..n]);
        } else {
            target.embed_normed(anchor_tok, &mut inp[..n]);
        }
        let per_pos_mask = self.mask_embd.len() >= (bs - 1) * n;
        for i in 1..bs {
            let src = if per_pos_mask { &self.mask_embd[(i - 1) * n..i * n] } else { &self.mask_embd[..n] };
            inp[i * n..(i + 1) * n].copy_from_slice(src);
        }

        // 2. Run the 3 non-causal DSpark transformer layers over the 8-token block.
        let mut h = vec![0.0f32; bs * n];
        for il in 0..self.n_layer {
            let l = &self.layers[il];
            for i in 0..bs {
                rms_norm_w(&inp[i * n..(i + 1) * n], &l.attn_norm, self.eps, &mut h[i * n..(i + 1) * n]);
            }
            let qkv = matvec_rows_sets(&[(l.wq, 0), (l.wk, 0), (l.wv, 0)], &h, bs);
            let (q_slice, kv_slice) = qkv.split_at(bs * qd);
            let (k_slice, v_slice) = kv_slice.split_at(bs * kw);
            let mut q = q_slice.to_vec();
            let mut k_blk = k_slice.to_vec();
            let v_blk = v_slice;

            let (eps, theta) = (self.eps, self.rope_theta);
            q.par_chunks_mut(qd).enumerate().for_each(|(i, row)| {
                let pos = pos0 + i;
                let mut tmp = vec![0.0f32; hd];
                for head in row.chunks_exact_mut(hd) {
                    tmp.copy_from_slice(head);
                    rms_norm_w(&tmp, &l.attn_q_norm, eps, head);
                    crate::ops::rope_neox(head, hd, pos, theta);
                }
            });
            k_blk.par_chunks_mut(kw).enumerate().for_each(|(i, row)| {
                let pos = pos0 + i;
                let mut tmp = vec![0.0f32; hd];
                for head in row.chunks_exact_mut(hd) {
                    tmp.copy_from_slice(head);
                    rms_norm_w(&tmp, &l.attn_k_norm, eps, head);
                    crate::ops::rope_neox(head, hd, pos, theta);
                }
            });

            // Non-causal attention: every query in 0..bs sees committed KV in `[first..pos0]` plus all `0..bs` block keys.
            let first = if l.swa { pos0.saturating_sub(self.n_swa) } else { 0 };
            let n_ctx = pos0 - first;
            let n_tot = n_ctx + bs;
            let kc = &self.k_cache[il][first * kw..pos0 * kw];
            let vc = &self.v_cache[il][first * kw..pos0 * kw];
            let mut attn = vec![0.0f32; bs * qd];
            attn.par_chunks_mut(hd).enumerate().for_each(|(idx, oh)| {
                let (i, qh) = (idx / nh, idx % nh);
                let kh = qh / group;
                let q_vec = &q[i * qd + qh * hd..i * qd + (qh + 1) * hd];
                let mut scores = vec![0.0f32; n_tot];
                for s in 0..n_ctx {
                    let k_vec = &kc[s * kw + kh * hd..s * kw + (kh + 1) * hd];
                    scores[s] = dot(q_vec, k_vec) * scale;
                }
                for s in 0..bs {
                    let k_vec = &k_blk[s * kw + kh * hd..s * kw + (kh + 1) * hd];
                    scores[n_ctx + s] = dot(q_vec, k_vec) * scale;
                }
                crate::ops::softmax(&mut scores);
                for s in 0..n_ctx {
                    let v_vec = &vc[s * kw + kh * hd..s * kw + (kh + 1) * hd];
                    let w = scores[s];
                    for (a, &b) in oh.iter_mut().zip(v_vec) { *a += w * b; }
                }
                for s in 0..bs {
                    let v_vec = &v_blk[s * kw + kh * hd..s * kw + (kh + 1) * hd];
                    let w = scores[n_ctx + s];
                    for (a, &b) in oh.iter_mut().zip(v_vec) { *a += w * b; }
                }
            });

            let attn_rows: Vec<&[f32]> = attn.chunks_exact(qd).collect();
            let attn_out = matvec_rows(&l.wo, &attn_rows);
            for (a, &b) in inp.iter_mut().zip(&attn_out) { *a += b; }

            for i in 0..bs {
                rms_norm_w(&inp[i * n..(i + 1) * n], &l.ffn_norm, self.eps, &mut h[i * n..(i + 1) * n]);
            }
            let gu = matvec_rows_sets(&[(l.ffn_gate, 0), (l.ffn_up, 0)], &h, bs);
            let (gate_s, up_s) = gu.split_at(bs * nf);
            let mut act = gate_s.to_vec();
            act.par_iter_mut().zip(up_s).for_each(|(g, &u)| *g = crate::ops::silu(*g) * u);
            let act_rows: Vec<&[f32]> = act.chunks_exact(nf).collect();
            let down = matvec_rows(&l.ffn_down, &act_rows);
            for (a, &b) in inp.iter_mut().zip(&down) { *a += b; }
        }

        let mut hidden = vec![0.0f32; bs * n];
        for i in 0..bs {
            rms_norm_w(&inp[i * n..(i + 1) * n], &self.output_norm, self.eps, &mut hidden[i * n..(i + 1) * n]);
        }

        // 3. Chained Markov RNN Head across draft positions `1..=count`.
        let r = self.rank;
        let ctx_feat = &self.ctx_cache[(pos0 - 1) * n..pos0 * n];
        let mut state = vec![0.0f32; r];
        let mut prev_embd = vec![0.0f32; r];
        let mut joint_in = vec![0.0f32; 2 * r + 2 * n];
        joint_in[2 * r + n..].copy_from_slice(ctx_feat);
        let mut joint = vec![0.0f32; 3 * r];
        let mut latent = vec![0.0f32; r];
        let mut prev = anchor_tok;
        let mut drafts = Vec::with_capacity(count);

        let markov_step = |prev_tok: u32,
                           h_row: &[f32],
                           state: &mut [f32],
                           prev_embd: &mut [f32],
                           joint_in: &mut [f32],
                           joint: &mut [f32],
                           latent: &mut [f32]| {
            self.markov_w1.row_into(prev_tok as usize, prev_embd);
            joint_in[..r].copy_from_slice(state);
            joint_in[r..2 * r].copy_from_slice(prev_embd);
            joint_in[2 * r..2 * r + n].copy_from_slice(h_row);
            self.joint_proj.matvec(joint_in, joint);
            for (v, &b) in joint.iter_mut().zip(&self.joint_proj_b) { *v += b; }
            for k in 0..r {
                let gate = crate::ops::sigmoid(joint[k]);
                let cand = joint[r + k].tanh();
                state[k] = cand + gate * (state[k] - cand);
                latent[k] = joint[2 * r + k].tanh();
            }
        };

        match &self.markov_head {
            MarkovHead::HiddenOut { weight, bias } => {
                let mut corr = vec![0.0f32; n];
                for step in 0..count {
                    let h_row = &hidden[(step + 1) * n..(step + 2) * n];
                    markov_step(prev, h_row, &mut state, &mut prev_embd, &mut joint_in, &mut joint, &mut latent);
                    weight.matvec(&latent, &mut corr);
                    for ((c, &b), &h_v) in corr.iter_mut().zip(bias).zip(h_row) {
                        *c = *c + b + h_v;
                    }
                    prev = target.lm_head_argmax(&corr);
                    drafts.push(prev);
                }
            }
            MarkovHead::Logits { w2, bias, gpu } => {
                let gpu_w2 = gpu.get_or_init(|| {
                    if w2.rows > target.output_rows() || w2.cols > n {
                        return None;
                    }
                    let dm = crate::deepseek::mat::dev::get()?;
                    let d = dm.lock().ok()?;
                    let be = &*d.parts[0].be;
                    let w2_gpu = be.upload_with_use(&crate::weights::Tensor {
                        ty: w2.ty,
                        rows: w2.rows,
                        cols: w2.cols,
                        data: w2.data,
                        scale: w2.scale,
                    }, crate::backend::WeightUse::Matrix).ok()?;
                    let bias_buf = be.alloc(bias.len() * 4).ok()?;
                    be.put(bias, &bias_buf, 0).ok()?;
                    Some(MarkovW2Gpu { w2: w2_gpu, bias: bias_buf })
                });
                let mut use_gpu = gpu_w2.is_some()
                    && target.lm_head_batch_gpu(&hidden[n..(1 + count) * n], count);
                let mut cpu_base: Option<Vec<f32>> = None;
                let mut delta = Vec::new();
                let n_vocab = target.cfg.n_vocab;
                let nv = n_vocab.min(w2.rows).min(bias.len());

                for step in 0..count {
                    let h_row = &hidden[(step + 1) * n..(step + 2) * n];
                    markov_step(prev, h_row, &mut state, &mut prev_embd, &mut joint_in, &mut joint, &mut latent);
                    if use_gpu {
                        let g = gpu_w2.as_ref().unwrap();
                        if let Some(id) = target.markov_w2_argmax_gpu(&g.w2, g.bias.addr(), bias.len(), &latent, step) {
                            prev = id;
                            drafts.push(prev);
                            continue;
                        }
                        use_gpu = false;
                    }
                    let base_all = cpu_base.get_or_insert_with(|| target.lm_head_batch_cpu(&hidden[n..(1 + count) * n], count));
                    if delta.is_empty() { delta.resize(w2.rows, 0.0); }
                    w2.matvec(&latent, &mut delta);
                    let base = &base_all[step * n_vocab..(step + 1) * n_vocab];
                    let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
                    for i in 0..nv {
                        let v = base[i] + delta[i] + bias[i];
                        if v > best_v {
                            best_v = v;
                            best_i = i;
                        }
                    }
                    prev = best_i as u32;
                    drafts.push(prev);
                }
            }
        }
        drafts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_to_q4_0_matches_dequant() {
        let (rows, cols) = (4usize, 128usize);
        let nb = cols / 32;
        let mut q8 = vec![0u8; rows * nb * 34];
        let mut s = 0x1234_5678_9abc_def0u64;
        for r in 0..rows {
            for b in 0..nb {
                let off = (r * nb + b) * 34;
                let d = half::f16::from_f32(0.015 * (1 + (r + b) % 5) as f32).to_le_bytes();
                q8[off] = d[0];
                q8[off + 1] = d[1];
                for i in 0..32 {
                    s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                    let v = ((s >> 56) as i8).clamp(-120, 120);
                    q8[off + 2 + i] = v as u8;
                }
            }
        }
        let q4 = q8_0_to_q4_0(&q8, rows, cols);
        assert_eq!(q4.len(), rows * nb * 18);
        let (mut y8, mut y4) = (vec![0.0f32; cols], vec![0.0f32; cols]);
        let (mut err2, mut ref2) = (0.0f64, 0.0f64);
        for r in 0..rows {
            crate::quant::dequant_row(GgmlType::Q8_0, &q8[r * nb * 34..(r + 1) * nb * 34], &mut y8);
            crate::quant::dequant_row(GgmlType::Q4_0, &q4[r * nb * 18..(r + 1) * nb * 18], &mut y4);
            for i in 0..cols {
                let d = (y8[i] - y4[i]) as f64;
                err2 += d * d;
                ref2 += (y8[i] as f64) * (y8[i] as f64);
            }
        }
        let rel_rmse = (err2 / ref2).sqrt();
        assert!(rel_rmse < 0.08, "Q8_0->Q4_0 rel_rmse={rel_rmse:.4} too large");

        let q5 = q8_0_to_q5_0(&q8, rows, cols);
        assert_eq!(q5.len(), rows * nb * 22);
        let mut y5 = vec![0.0f32; cols];
        let mut err5 = 0.0f64;
        for r in 0..rows {
            crate::quant::dequant_row(GgmlType::Q8_0, &q8[r * nb * 34..(r + 1) * nb * 34], &mut y8);
            crate::quant::dequant_row(GgmlType::Q5_0, &q5[r * nb * 22..(r + 1) * nb * 22], &mut y5);
            for i in 0..cols {
                let d = (y8[i] - y5[i]) as f64;
                err5 += d * d;
            }
        }
        let rel_rmse5 = (err5 / ref2).sqrt();
        assert!(rel_rmse5 < 0.04, "Q8_0->Q5_0 rel_rmse={rel_rmse5:.4} too large");
    }
}
