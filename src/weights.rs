//! Named tensor views over the mmapped GGUF, page cache advice for them, and a reference parallel matvec.

use crate::config::ModelConfig;
use crate::gguf::{Gguf, PleRows};
use crate::quant::{GgmlType, dequant_row};
use anyhow::Context;
use rayon::prelude::*;
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Tensor<'a> {
    pub ty: GgmlType,
    /// Elements per row (GGUF dims[0]).
    pub cols: usize,
    /// Product of the remaining dims; for 3-D expert tensors this is out_rows * n_expert.
    pub rows: usize,
    pub data: &'a [u8],
    /// Optional per-tensor post-dequant multiplier (e.g. NVFP4 `<stem>.scale` F32 scalar, else `1.0`).
    pub scale: f32,
}

impl<'a> Tensor<'a> {
    pub fn row_bytes(&self) -> usize { self.ty.row_bytes(self.cols as u64) }

    pub fn row(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        self.row_of(&self.data[r * rb..(r + 1) * rb], out);
    }

    /// A row of this tensor from `bytes`, its bytes read elsewhere (`DirectRows`).
    pub fn row_of(&self, bytes: &[u8], out: &mut [f32]) {
        dequant_row(self.ty, bytes, out);
        if self.scale != 1.0 {
            for v in out.iter_mut() { *v *= self.scale; }
        }
    }

    /// Borrow the native F32 values when the mapped tensor needs no conversion.
    pub(crate) fn as_f32(&self) -> Option<&'a [f32]> {
        if self.ty != GgmlType::F32 || self.scale != 1.0 || !cfg!(target_endian = "little") { return None; }
        // Safety: every bit pattern is a valid f32 and align_to checks the alignment of the middle slice.
        let (prefix, values, _) = unsafe { self.data.align_to::<f32>() };
        if !prefix.is_empty() { return None; }
        values.get(..self.rows.checked_mul(self.cols)?)
    }

    /// y[r] = row_r · x for all rows.
    pub fn matvec(&self, x: &[f32], y: &mut [f32]) {
        self.matvec_with(x, y, |w, x| w.iter().zip(x).map(|(a, b)| a * b).sum());
    }

    pub(crate) fn matvec_with(&self, x: &[f32], y: &mut [f32], dot: fn(&[f32], &[f32]) -> f32) {
        assert_eq!((x.len(), y.len()), (self.cols, self.rows));
        if let Some(w) = self.as_f32() {
            return y.par_chunks_mut(16).enumerate().for_each(|(ci, ys)| {
                for (k, yv) in ys.iter_mut().enumerate() {
                    let r = ci * 16 + k;
                    *yv = dot(&w[r * self.cols..(r + 1) * self.cols], x);
                }
            });
        }
        y.par_chunks_mut(16).enumerate().for_each_init(|| vec![0f32; self.cols], |buf, (ci, ys)| {
            for (k, yv) in ys.iter_mut().enumerate() {
                self.row(ci * 16 + k, buf);
                *yv = dot(buf, x);
            }
        });
    }

    /// out[t][r] = row_r · x[t] for all rows and tokens. `x` is `n_tokens * cols`, `out` is `n_tokens * rows`.
    pub fn matmul(&self, x: &[f32], n_tokens: usize, out: &mut [f32]) {
        assert_eq!((x.len(), out.len()), (n_tokens * self.cols, n_tokens * self.rows));
        if n_tokens <= 1 {
            if n_tokens == 1 {
                self.matvec_with(x, out, dot);
            }
            return;
        }
        // Row-outer: each weight row is decoded once, whatever n_tokens is. Blocks of rows that fit the L2 cache stay
        // there while every token passes over them.
        let block = (1 << 16) / self.cols.max(1) + 1;
        let mut by_row = vec![0f32; out.len()];
        by_row.par_chunks_mut(block * n_tokens).enumerate().for_each_init(|| vec![0f32; block * self.cols], |buf, (b, ys)| {
            let nr = ys.len() / n_tokens;
            for (r, w) in buf.chunks_exact_mut(self.cols).take(nr).enumerate() { self.row(b * block + r, w); }
            for (t, xt) in x.chunks_exact(self.cols).enumerate() {
                for (r, w) in buf.chunks_exact(self.cols).take(nr).enumerate() { ys[r * n_tokens + t] = dot(w, xt); }
            }
        });
        out.par_chunks_mut(self.rows).enumerate().for_each(|(t, ys)| {
            for (r, yv) in ys.iter_mut().enumerate() { *yv = by_row[r * n_tokens + t]; }
        });
    }

    /// `matmul` through the register-blocked `sgemm_nt` for 8 or more tokens (vision encoder on the CPU). It sums in
    /// another order than `dot`, so the text model keeps `matmul`.
    pub fn matmul_tiled(&self, x: &[f32], n_tokens: usize, out: &mut [f32]) {
        assert_eq!((x.len(), out.len()), (n_tokens * self.cols, n_tokens * self.rows));
        if n_tokens < 8 { return self.matmul(x, n_tokens, out); }
        let n_threads = rayon::current_num_threads().max(1);
        // Strip-mine weight rows so the decoded f32 band fits comfortably in L3 (~8-16 MB).
        let r_band = ((4 << 20) / self.cols.max(1)).clamp(64, 1024);
        let t_blk = (n_tokens.div_ceil(n_threads * 4)).clamp(16, 64);
        let mut wf = vec![0f32; r_band.min(self.rows) * self.cols];
        for r0 in (0..self.rows).step_by(r_band) {
            let nr = (self.rows - r0).min(r_band);
            let w_slice = &mut wf[..nr * self.cols];
            w_slice.par_chunks_mut(self.cols).enumerate().for_each(|(r, dst)| self.row(r0 + r, dst));
            out.par_chunks_mut(t_blk * self.rows).enumerate().for_each(|(bi, out_blk)| {
                let t0 = bi * t_blk;
                let mt = out_blk.len() / self.rows;
                let x_blk = &x[t0 * self.cols..(t0 + mt) * self.cols];
                // Tile `w` rows in L2-resident chunks of 64.
                for rb in (0..nr).step_by(64) {
                    let nb = (nr - rb).min(64);
                    sgemm_nt(
                        x_blk,
                        &w_slice[rb * self.cols..(rb + nb) * self.cols],
                        &mut out_blk[r0 + rb..],
                        mt,
                        nb,
                        self.cols,
                        self.rows,
                        1.0,
                    );
                }
            });
        }
    }

    /// Rows belonging to expert `e` of an [cols, out, n_expert] tensor.
    pub fn expert(&self, e: usize, n_expert: usize) -> Tensor<'a> {
        let rows = self.rows / n_expert;
        let rb = self.row_bytes();
        Tensor { rows, data: &self.data[e * rows * rb..(e + 1) * rows * rb], ..*self }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.rows * self.cols];
        for (r, out) in v.chunks_exact_mut(self.cols).enumerate() { self.row(r, out); }
        v
    }
}

/// An adapter on one matrix the forward reads: y += mult * B (A x), A [rank][cols] and B [rows][rank].
pub(crate) struct LoraTarget<'l> { pub name: String, pub mult: f32, pub rank: usize, pub a: &'l [f32], pub b: Vec<f32> }

pub struct Weights<'a> {
    pub g: &'a Gguf,
    pub aux_g: Option<&'a Gguf>,
    aliases: &'static [(&'static str, &'static str)],
    phys_layer: Vec<usize>,
    /// Loader-owned overrides: synthesized `ssm_beta`/`ssm_alpha` and LoRA-baked tensors.
    pub built: HashMap<String, Tensor<'a>>,
    /// Heap storage the baked tensors in `built` point into. Kept beside `built` so a reload frees it instead of
    /// leaking the F32 copy; `built` is cleared before `baked` so no tensor outlives its bytes.
    baked: HashMap<String, Box<[u8]>>,
    /// The LoRA-baked tensors in `built`, each with what was there before.
    pub lora_baked: HashMap<String, Option<Tensor<'a>>>,
    /// The stored matrices the loader cuts up for the forward, which reads the parts only: the parts of each, with their rows in it.
    pub(crate) parts: HashMap<String, Vec<(String, Vec<std::ops::Range<usize>>)>>,
    /// Heap storage of the PTQ1_0 tensors `repack_ptq1_0` put in `built`. Declared after `built`, so it is dropped
    /// after the tensors that point into it, and `clear_baked` does not touch it.
    repacked: Vec<Box<[u8]>>,
    /// The expert tensors `home_experts` moved, by their address in the file: the bytes and the buffer that owns them.
    /// They stay until `self` drops, so a `Tensor` must not outlive it (`'static` only keeps `Weights` covariant).
    homes: std::sync::RwLock<HashMap<usize, (&'static [u8], crate::backend::Buf)>>,
}

impl<'a> Weights<'a> {
    pub fn new(g: &'a Gguf) -> anyhow::Result<Weights<'a>> {
        Self::new_with_aux(g, None)
    }

    pub fn new_with_aux(g: &'a Gguf, aux_g: Option<&'a Gguf>) -> anyhow::Result<Weights<'a>> {
        let c = ModelConfig::from_gguf(g)?;
        let mut w = Weights {
            g,
            aux_g,
            aliases: c.aliases,
            phys_layer: c.phys_layer.clone(),
            built: HashMap::new(),
            baked: HashMap::new(),
            lora_baked: HashMap::new(),
            parts: HashMap::new(),
            repacked: Vec::new(),
            homes: Default::default(),
        };
        // llama.cpp src/models/qwen3next.cpp: per key head group, r = nv / nk beta rows, then r alpha rows.
        for il in 0..c.n_layer {
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il { continue; }
            let leak = |v: Vec<u8>| -> &'a [u8] { Box::leak(v.into_boxed_slice()) };
            if let Ok(qkvg) = w.layer(il, "attn_qkv_gate.weight") {
                let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
                let rb = qkvg.row_bytes();
                anyhow::ensure!(qkvg.rows == channels + c.ssm_d_inner,
                    "blk.{il}.attn_qkv_gate: {} rows, expected {}", qkvg.rows, channels + c.ssm_d_inner);
                let split_at = channels * rb;
                w.built.insert(format!("blk.{il}.attn_qkv.weight"), Tensor { rows: channels, data: &qkvg.data[..split_at], ..qkvg });
                w.built.insert(format!("blk.{il}.attn_gate.weight"), Tensor { rows: c.ssm_d_inner, data: &qkvg.data[split_at..], ..qkvg });
                w.cut(il, "attn_qkv_gate", [("attn_qkv", vec![0..channels]), ("attn_gate", vec![channels..qkvg.rows])]);
            }
            if let Ok(ba) = w.layer(il, "ssm_beta_alpha.weight") {
                let (nv, rb) = (c.ssm_dt_rank, ba.row_bytes());
                anyhow::ensure!(nv > 0 && ba.rows == 2 * nv, "blk.{il}.ssm_beta_alpha: {} rows for {nv}", ba.rows);
                let split_at = nv * rb;
                let half = Tensor { rows: nv, ..ba };
                w.built.insert(format!("blk.{il}.ssm_beta.weight"), Tensor { data: &ba.data[..split_at], ..half });
                w.built.insert(format!("blk.{il}.ssm_alpha.weight"), Tensor { data: &ba.data[split_at..], ..half });
                w.cut(il, "ssm_beta_alpha", [("ssm_beta", vec![0..nv]), ("ssm_alpha", vec![nv..2 * nv])]);
            }
            let Ok(ba) = w.layer(il, "ssm_ba.weight") else { continue };
            let (nk, nv, rb) = (c.ssm_n_group, c.ssm_dt_rank, ba.row_bytes());
            anyhow::ensure!(nk > 0 && nv > 0 && nv % nk == 0 && ba.rows == 2 * nv && ba.data.len() == ba.rows * rb,
                "blk.{il}.ssm_ba: {} rows, {} bytes for group_count {nk}, time_step_rank {nv}", ba.rows, ba.data.len());
            let r = nv / nk;
            let (mut b, mut a) = (Vec::with_capacity(ba.data.len() / 2), Vec::with_capacity(ba.data.len() / 2));
            for grp in ba.data.chunks_exact(2 * r * rb) {
                b.extend_from_slice(&grp[..r * rb]);
                a.extend_from_slice(&grp[r * rb..]);
            }
            // ponytail: leaked, a few KB per layer per load; own the bytes in Weights if one process loads many models.
            let half = Tensor { rows: ba.rows / 2, ..ba };
            w.built.insert(format!("blk.{il}.ssm_beta.weight"), Tensor { data: leak(b), ..half });
            w.built.insert(format!("blk.{il}.ssm_alpha.weight"), Tensor { data: leak(a), ..half });
            let every = |from: usize| (0..nk).map(|g| 2 * r * g + from..2 * r * g + from + r).collect();
            w.cut(il, "ssm_ba", [("ssm_beta", every(0)), ("ssm_alpha", every(r))]);
        }
        // Qwen4 (qwen4exp) converters merge the hyper-connection down and inject matmuls: hc_rank hc_down rows, then
        // hc_n hc_inject rows (llama.cpp src/models/qwen4exp.cpp `create_merged`). The nextn block has them too.
        // A standalone MTP draft GGUF (`--mtp-model`) holds the block in the companion file: the target then has no
        // `nextn_predict_layers`, n_nextn is 0, and blk.{n_layer} still needs the split.
        for il in 0..c.n_layer + c.n_nextn.max(1) {
            for m in ["attn", "ffn"] {
                // Only an absent tensor is skipped (other architectures); a type or shape error stops the load.
                let di = match w.layer(il, &format!("hc_{m}_down_inject.weight")) {
                    Ok(t) => t,
                    Err(e) if e.to_string().starts_with("missing tensor ") => continue,
                    Err(e) => return Err(e),
                };
                anyhow::ensure!(c.hc_n > 0 && di.rows == c.hc_rank + c.hc_n,
                    "blk.{il}.hc_{m}_down_inject: {} rows, expected {}", di.rows, c.hc_rank + c.hc_n);
                let split_at = c.hc_rank * di.row_bytes();
                w.built.insert(format!("blk.{il}.hc_{m}_down.weight"), Tensor { rows: c.hc_rank, data: &di.data[..split_at], ..di });
                w.built.insert(format!("blk.{il}.hc_{m}_inject.weight"), Tensor { rows: c.hc_n, data: &di.data[split_at..], ..di });
                w.cut(il, &format!("hc_{m}_down_inject"), [(&format!("hc_{m}_down"), vec![0..c.hc_rank]), (&format!("hc_{m}_inject"), vec![c.hc_rank..di.rows])]);
            }
        }
        // Standalone llama.cpp DFlash / DFlash2 GGUF (`general.architecture = "dflash"` with unprefixed tensors).
        if let Some(ag) = aux_g.filter(|ag| {
            !ag.tensors.contains_key("dflash.fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) == Some("dflash")
        }) {
            for (name, t) in &ag.tensors {
                let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };
                let dst = match name.as_str() {
                    "fc.weight" => "dflash.fc.weight".to_string(),
                    "enc.output_norm.weight" => "dflash.hidden_norm.weight".to_string(),
                    "output_norm.weight" => "dflash.norm.weight".to_string(),
                    "markov_w1.weight" => "dflash.markov_w1.weight".to_string(),
                    "markov_w2.weight" => "dflash.markov_w2.weight".to_string(),
                    "conf_proj.weight" => "dflash.conf_proj.weight".to_string(),
                    "conf_proj.bias" => "dflash.conf_proj.bias".to_string(),
                    "selector_hidden.weight" => "dflash.selector.hidden_proj.weight".to_string(),
                    "selector_predecessor.weight" => "dflash.selector.pred_codebook.weight".to_string(),
                    "selector_successor.weight" => "dflash.selector.succ_codebook.weight".to_string(),
                    _ if name.starts_with("blk.") => {
                        if let Some(s) = name.strip_suffix("_base") {
                            format!("dflash.{}_base.weight", s.replace(".ffn_conv", ".mlp_conv"))
                        } else if let Some(rest) = name.strip_prefix("blk.") {
                            format!("dflash.blk.{}", rest.replace(".ffn_conv", ".mlp_conv"))
                        } else {
                            continue;
                        }
                    }
                    _ => continue,
                };
                let Some(&cols) = t.dims.first() else { continue };
                w.built.insert(dst, Tensor {
                    ty,
                    cols: cols as usize,
                    rows: t.dims[1..].iter().product::<u64>() as usize,
                    data: ag.bytes(t),
                    scale: 1.0,
                });
            }
        }
        // Standalone EAGLE3 draft GGUF: remap layer-0 draft weights onto blk.{n_layer}.* so they never shadow layer 0.
        if let Some(ag) = aux_g.filter(|ag| {
            ag.tensors.contains_key("fc.weight")
                && ag.meta.get("general.architecture").and_then(|v| v.as_str()) != Some("dflash")
        }) {
            let nl = c.n_layer;
            for (name, t) in &ag.tensors {
                if matches!(name.as_str(), "d2t" | "t2d" | "token_embd.weight") { continue; }
                let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };
                let dst = match name.as_str() {
                    "fc.weight" => format!("blk.{nl}.eagle3.fc.weight"),
                    "output.weight" => format!("blk.{nl}.eagle3.output.weight"),
                    "output_norm.weight" => format!("blk.{nl}.nextn.shared_head_norm.weight"),
                    "blk.0.attn_norm.weight" => format!("blk.{nl}.nextn.enorm.weight"),
                    "blk.0.attn_norm_2.weight" => format!("blk.{nl}.nextn.hnorm.weight"),
                    "blk.0.ffn_norm.weight" => format!("blk.{nl}.post_attention_norm.weight"),
                    _ if name.starts_with("blk.0.") => format!("blk.{nl}.{}", &name["blk.0.".len()..]),
                    _ => continue,
                };
                w.built.insert(dst, Tensor {
                    ty,
                    cols: t.dims[0] as usize,
                    rows: t.dims[1..].iter().product::<u64>() as usize,
                    data: ag.bytes(t),
                    scale: 1.0,
                });
            }
        }
        Ok(w)
    }

    /// Note that the forward reads block `il`'s matrix `whole` as `parts` (each with its rows in it), which `new_with_aux` put in `built`. The
    /// virtual blocks of a looped model have names of their own for the parts of the block they repeat.
    fn cut(&mut self, il: usize, whole: &str, parts: [(&str, Vec<std::ops::Range<usize>>); 2]) {
        let stored = self.phys_layer.get(il).copied().unwrap_or(il);
        self.parts.entry(format!("blk.{stored}.{whole}.weight")).or_default().extend(parts.map(|(p, rows)| (format!("blk.{il}.{p}.weight"), rows)));
    }

    /// `name` with the architecture's alias for a canonical suffix tried second.
    pub fn get(&self, name: &str) -> anyhow::Result<Tensor<'a>> {
        if let Some(t) = self.built.get(name) { return Ok(*t); }
        let (t, owner_g) = self.find(name).with_context(|| format!("missing tensor {name}"))?;
        let ty = GgmlType::from_u32(t.ty).with_context(|| format!("tensor {name}"))?;
        let scale = t.name.strip_suffix(".weight")
            .and_then(|stem| owner_g.tensors.get(&format!("{stem}.scale")))
            .and_then(|st| {
                if st.ty == 0 && owner_g.bytes(st).len() == 4 {
                    Some(f32::from_le_bytes(owner_g.bytes(st).try_into().unwrap()))
                } else {
                    None
                }
            })
            .unwrap_or(1.0);
        Ok(Tensor {
            ty,
            cols: t.dims[0] as usize,
            rows: t.dims[1..].iter().product::<u64>() as usize,
            data: self.home(owner_g.bytes(t)),
            scale,
        })
    }

    /// `name`, or its alias, in the model file or the auxiliary one.
    fn find(&self, name: &str) -> Option<(&'a crate::gguf::TensorInfo, &'a Gguf)> {
        let find_t = |g: &'a Gguf| g.tensors.get(name)
            .or_else(|| self.aliases.iter().find_map(|&(c, a)| g.tensors.get(&format!("{}{a}", name.strip_suffix(c)?))))
            .map(|t| (t, g));
        find_t(self.g).or_else(|| self.aux_g.and_then(find_t))
    }

    /// Where `data`, a tensor's bytes in the file, is read from: its home if `home_experts` gave it one.
    fn home(&self, data: &'a [u8]) -> &'a [u8] {
        self.homes.read().unwrap().get(&(data.as_ptr() as usize)).map_or(data, |h| h.0)
    }

    /// `--arena` where the GPU copies from host memory in place (`Backend::alloc_host_mapped`, Vulkan on a discrete
    /// card): the routed experts of `layers` move there, tensor by tensor, at most `cap` bytes and as long as
    /// `Gguf::move_spare` of RAM stays free. Every later `get` returns the moved bytes, so staged experts and cache swaps
    /// skip the staging buffer and the CPU experts read the same copy. The other tensors stay where the file is. A slice
    /// taken before stays valid: the file still holds the same bytes there. Returns (bytes moved, bytes of all these
    /// tensors that can move).
    pub fn home_experts(&self, be: &dyn crate::backend::Backend, layers: impl Iterator<Item = usize>, cap: usize) -> (usize, usize) {
        let (mut bytes, mut all, mut full) = (0usize, 0usize, false);
        for il in layers {
            let p = self.phys_layer.get(il).copied().unwrap_or(il);
            for name in crate::expert_cache::MATS {
                let names = [format!("blk.{il}.{name}"), format!("blk.{p}.{name}")];
                // A tensor the loader built has no bytes in the file to give back.
                if names.iter().any(|n| self.built.contains_key(n)) { continue; }
                let Some((t, g)) = names.iter().find_map(|n| self.find(n)).filter(|(t, g)| g.can_move_out(t)) else { continue };
                let src = g.bytes(t);
                let (key, n) = (src.as_ptr() as usize, src.len());
                all += n;
                // Moved already, or by a load on a device that is gone (one that ran out of VRAM and is tried again), whose
                // copies `be` cannot read: nothing of that load is left to read them, so they go first.
                let there = self.homes.read().unwrap().get(&key).map(|h| be.in_host_mapped(h.0));
                match there {
                    Some(true) => { bytes += n; continue; }
                    Some(false) => { self.homes.write().unwrap().remove(&key); }
                    None => {}
                }
                if full { continue; }
                full = bytes + n > cap || crate::memory::available_ram().is_none_or(|r| (r as usize) < n + g.move_spare(t));
                let home = if full { None } else { be.alloc_host_mapped(n).unwrap_or_else(|e| { crate::say!("arena: {e:#}"); None }) };
                let Some((b, at)) = home else { full = true; continue };
                // SAFETY: `n` bytes of a live allocation nothing else uses yet. After the copy they are only read, and
                // `b` stays in `homes` as long as `self`.
                if let Err(e) = g.move_out(t, unsafe { std::slice::from_raw_parts_mut(at, n) }) {
                    crate::say!("arena: {e:#}");
                    full = true;
                    continue;
                }
                self.homes.write().unwrap().insert(key, (unsafe { std::slice::from_raw_parts(at, n) }, b));
                bytes += n;
            }
        }
        (bytes, all)
    }

    pub fn layer(&self, il: usize, suffix: &str) -> anyhow::Result<Tensor<'a>> {
        let p = self.phys_layer.get(il).copied().unwrap_or(il);
        if p != il
            && let Ok(t) = self.get(&format!("blk.{il}.{suffix}"))
        {
            return Ok(t);
        }
        self.get(&format!("blk.{p}.{suffix}"))
    }

    /// Every PTQ1_0 tensor but the token embedding (a row lookup, never a matvec) as a PTQ1_0R heap copy for the CPU
    /// integer kernels, which unpack its 2-bit codes with a shift and a mask instead of base-3 arithmetic. The copy is
    /// 34/28 of the file's bytes, read in place of them; the file's pages stay in the page cache, where the kernel can
    /// drop them. Returns the bytes copied.
    pub fn repack_ptq1_0(&mut self) -> usize {
        let mut names: Vec<String> = self.g.tensors.keys().chain(self.built.keys()).cloned().collect();
        names.sort();
        names.dedup();
        let mut total = 0;
        for name in names {
            if name == "token_embd.weight" || self.lora_baked.contains_key(&name) { continue; }
            let Ok(t) = self.get(&name) else { continue };
            if t.ty != GgmlType::PTQ1_0 || t.data.len() % 28 != 0 { continue; }
            let mut bytes = vec![0u8; t.data.len() / 28 * 34].into_boxed_slice();
            const CHUNK: usize = 28 * 512;
            bytes.par_chunks_mut(CHUNK / 28 * 34).zip(t.data.par_chunks(CHUNK))
                .for_each(|(d, s)| crate::quant::repack_ptq1_0(s, d));
            // `bytes` stays in `self.repacked` until `self` drops, after `built`.
            let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            total += bytes.len();
            self.built.insert(name, Tensor { ty: GgmlType::PTQ1R, data, ..t });
            self.repacked.push(bytes);
        }
        total
    }

    /// Refuse files containing quant types this engine does not implement, except in the MTP (nextn) layers, blocks
    /// `n_layer` on: false if one of those has such a type, so that the model loads without MTP.
    /// Drop the LoRA-baked overrides and the heap copies they point into, and put back what `built` held in their place.
    pub fn clear_baked(&mut self) {
        for (name, before) in std::mem::take(&mut self.lora_baked) {
            match before { Some(t) => self.built.insert(name, t), None => self.built.remove(&name) };
        }
        self.baked.clear();
    }

    /// The matrices the forward reads for the stored matrix `name`, each with its rows in it, in order: the parts where the loader cut it up
    /// (`parts`), else itself, under the name the forward asks for (`aliases`). An adapter goes on these. An error when something reads a part that `parts` does not know: the adapter would
    /// not reach it.
    pub(crate) fn read_as(&self, name: &str) -> anyhow::Result<Vec<(String, Vec<std::ops::Range<usize>>)>> {
        if let Some(p) = self.parts.get(name) { return Ok(p.clone()); }
        let asked = self.aliases.iter().find_map(|&(c, a)| Some(format!("{}{c}", name.strip_suffix(a)?))).filter(|n| !self.g.tensors.contains_key(n));
        let name = asked.as_deref().unwrap_or(name);
        let t = self.get(name)?;
        let span = |t: &Tensor| t.data.as_ptr_range();
        if let Some((part, _)) = self.built.iter().find(|(n, b)| *n != name && span(b).start < span(&t).end && span(&t).start < span(b).end) {
            anyhow::bail!("lora: {name} cannot be adapted: the model reads {part}, which is a part of it, on its own");
        }
        Ok(vec![(name.to_string(), vec![0..t.rows])])
    }

    /// For tests: an F32 copy in the place of the matrix `name`.
    #[cfg(test)]
    pub(crate) fn put_f32(&mut self, name: &str) -> Tensor<'a> {
        let t = self.get(name).unwrap();
        let bytes: Box<[u8]> = t.to_f32().iter().flat_map(|f| f.to_le_bytes()).collect();
        // As in `bake_lora`; a test never clears it.
        let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
        let t = Tensor { ty: GgmlType::F32, data, scale: 1.0, ..t };
        self.built.insert(name.to_string(), t);
        self.baked.insert(name.to_string(), bytes);
        t
    }

    /// What `loras` add to the dense matrices, by the matrix the forward reads (`read_as`). Says which targets it leaves out.
    pub(crate) fn lora_targets<'l>(&self, loras: &'l [crate::model::Lora]) -> anyhow::Result<Vec<LoraTarget<'l>>> {
        let mut out = vec![];
        for lora in loras {
            for (name, entry) in &lora.entries {
                if name.ends_with("ffn_down_exps.weight") { continue; }
                if entry.n_expert != 1 {
                    crate::say!("lora: target {name} has {} experts, expected 1; skipping", entry.n_expert);
                    continue;
                }
                let base = match self.get(name) { Ok(t) => t, Err(_) => { crate::say!("lora: target {name} not found, skipping"); continue; } };
                if base.cols != entry.in_dim || base.rows != entry.out_dim {
                    crate::say!("lora: target {name} is {}x{}, adapter is {}x{}; skipping", base.rows, base.cols, entry.out_dim, entry.in_dim);
                    continue;
                }
                let mult = if lora.alpha > 0.0 { lora.scale * lora.alpha / entry.rank as f32 } else { lora.scale };
                if mult == 0.0 { continue; }
                for (name, rows) in self.read_as(name)? {
                    let b = rows.iter().flat_map(|r| &entry.b[0][r.start * entry.rank..r.end * entry.rank]).copied().collect();
                    out.push(LoraTarget { name, mult, rank: entry.rank, a: &entry.a[0], b });
                }
            }
        }
        Ok(out)
    }

    /// Put W + m B A in the place of each target, as F32.
    pub(crate) fn bake_lora(&mut self, todo: &[LoraTarget]) -> anyhow::Result<()> {
        // Each target becomes an F32 copy: a dense model with every projection targeted needs 4 bytes a weight
        // (about 100 GB for 27B), which swapped for minutes with no message (issue #142). Refuse that up front.
        let mut names: Vec<&String> = todo.iter().map(|t| &t.name).collect();
        names.sort();
        names.dedup();
        let need: u64 = names.iter().fold(0u64, |acc, n| {
            let b = self.get(n).map_or(0, |t| (t.rows as u64).saturating_mul(t.cols as u64).saturating_mul(4));
            acc.saturating_add(b)
        });
        if let Some(avail) = crate::memory::available_ram() {
            anyhow::ensure!(need < avail, "lora: the adapter targets {} tensors, which take {} MB of host RAM as F32 once \
                applied, and only {} MB is available; use an adapter with fewer targets (for example only attn_output and ffn_down)",
                names.len(), need >> 20, avail >> 20);
        }
        if !names.is_empty() { crate::say!("lora: applying to {} tensors ({} MB as F32)", names.len(), need >> 20); }
        for LoraTarget { name, mult, rank, a, b } in todo {
            let base = self.get(name)?;
            let mut w = base.to_f32();
            // Row o of W += sum over r of (m * B[o][r]) * row r of A: contiguous rows, one output row per task.
            w.par_chunks_mut(base.cols).enumerate().for_each(|(o, row)| {
                for r in 0..*rank {
                    let c = mult * b[o * rank + r];
                    for (wv, av) in row.iter_mut().zip(&a[r * base.cols..(r + 1) * base.cols]) { *wv += c * av; }
                }
            });
            let bytes: Box<[u8]> = w.iter().flat_map(|f| f.to_le_bytes()).collect();
            // `bytes` lives in `self.baked` until `clear_baked`, which takes the tensor out of `built` first.
            let data: &'a [u8] = unsafe { std::slice::from_raw_parts(bytes.as_ptr(), bytes.len()) };
            let before = self.built.insert(name.clone(), Tensor { ty: crate::quant::GgmlType::F32, data, scale: 1.0, ..base });
            // A second adapter on the matrix starts from the first one's copy, which goes now.
            self.lora_baked.entry(name.clone()).or_insert(before);
            self.baked.insert(name.clone(), bytes);
        }
        Ok(())
    }
    pub fn validate(&self, n_layer: usize) -> anyhow::Result<bool> {
        let mut nextn = true;
        let iter = self.g.tensors.values().chain(self.aux_g.into_iter().flat_map(|ag| ag.tensors.values()));
        for t in iter {
            if matches!(t.name.as_str(), "d2t" | "t2d") { continue; }
            if let Err(e) = GgmlType::from_u32(t.ty) {
                let il = t.name.strip_prefix("blk.").and_then(|r| r.split('.').next()).and_then(|i| i.parse::<usize>().ok());
                if il.is_some_and(|il| il >= n_layer) { nextn = false; continue; }
                return Err(e).with_context(|| format!("tensor {}", t.name));
            }
        }
        Ok(nextn)
    }
}

/// Host memory a GPU driver mapped (`Backend::alloc_host_mapped`): (address, bytes).
static DRIVER_MEMORY: std::sync::RwLock<Vec<(usize, usize)>> = std::sync::RwLock::new(Vec::new());

/// Weights live in driver memory at `p` (`len` 0: no longer), or the card copies from them there (`HeldPages`). `cold` and the other page
/// advice leave it alone: driver memory has no file behind it to read dropped pages from.
pub fn driver_memory(p: usize, len: usize) {
    let mut m = DRIVER_MEMORY.write().unwrap();
    m.retain(|r| r.0 != p);
    if len > 0 { m.push((p, len)); }
}

#[cfg(target_os = "linux")]
fn madvise(p: usize, n: usize, advice: i32) {
    if DRIVER_MEMORY.read().unwrap().iter().any(|&(a, len)| p < a + len && a < p + n) { return; }
    unsafe extern "C" { fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32; }
    unsafe { madvise(p as *mut _, n, advice) };
}
#[cfg(not(target_os = "linux"))]
fn madvise(_: usize, _: usize, _: i32) {}

/// The pages of p..p + n leave this process's mapping of a file (MADV_DONTNEED); a later read faults them in again.
#[cfg(target_os = "linux")]
pub(crate) fn drop_mapped(p: usize, n: usize) { madvise(p, n, 4); }

/// Pages of the model file that `--arena` keeps in RAM for a card that copies from them in place (`Backend::copies_from_file`, HIP): locked as far
/// as `ulimit -l` allows, and left alone by `cold` and the other page advice, so also a model larger than RAM keeps them. Registering them
/// with the card is not enough: amdgpu lets the kernel reclaim registered pages and faults them in again. Released on drop.
pub struct HeldPages { ranges: Vec<(usize, usize)>, pub locked: bool }

impl HeldPages {
    /// RAM that stays free, as `--arena` leaves elsewhere.
    const SPARE: usize = 6 << 30;

    /// Holds the first of `tensors` that fit in RAM; returns how many. Their pages must stay mapped until the drop.
    pub fn new(tensors: &[&[u8]]) -> (usize, HeldPages) {
        Self::within(tensors, (crate::memory::available_ram().unwrap_or(0) as usize).saturating_sub(Self::SPARE))
    }

    fn within(tensors: &[&[u8]], room: usize) -> (usize, HeldPages) {
        let n = tensors.iter().scan(0usize, |sum, t| { *sum += t.len(); Some(*sum) }).take_while(|&sum| sum <= room).count();
        let ranges = crate::deepseek::host_pins::ranges(&tensors[..n], false);
        for &(p, len) in &ranges { driver_memory(p, len); }
        let locked = ranges.iter().all(|&(p, len)| mlock(p, len) == 0);
        (n, HeldPages { ranges, locked })
    }

    /// For the line that says how much was registered: what `rest`, the tensors that did not fit, comes to, and a lock that failed.
    pub fn note(&self, rest: &[&[u8]]) -> String {
        let (mb, mut s) = (rest.iter().map(|t| t.len()).sum::<usize>() >> 20, String::new());
        if mb > 0 { s += &format!(", {mb} MB more do not fit in RAM"); }
        if !self.locked { s += ", not locked in RAM (`ulimit -l`)"; }
        s
    }
}

impl Drop for HeldPages {
    fn drop(&mut self) {
        for &(p, len) in &self.ranges { munlock(p, len); driver_memory(p, 0); }
    }
}

/// `STRATA_MLOCK_EXPERTS` set and not "0". Linux only: elsewhere `mlock` is a no-op, and on Windows the expert pages
/// registered with the device then failed their staging copies (CUDA_ERROR_INVALID_VALUE in a long prefill, #263).
pub fn mlock_experts_asked() -> bool {
    std::env::var_os("STRATA_MLOCK_EXPERTS").is_some_and(|v| v != "0")
}
pub fn mlock_experts_on() -> bool { cfg!(target_os = "linux") && mlock_experts_asked() }

/// Pins mapped pages in RAM (`mlock`): the kernel cannot reclaim them, so memory pressure leaves them in place and a
/// prompt that streams them does not fault them back in. Returns 0, or -1 with the errno in
/// `std::io::Error::last_os_error()` (`ENOMEM` when the pages would exceed the `ulimit -l` locked-memory limit). The
/// lock lasts until the process exits or `munlock` releases it. A no-op elsewhere.
#[cfg(target_os = "linux")]
pub fn mlock(p: usize, n: usize) -> i32 {
    unsafe extern "C" { fn mlock(addr: *mut std::ffi::c_void, len: usize) -> i32; }
    unsafe { mlock(p as *mut _, n) }
}
#[cfg(not(target_os = "linux"))]
pub fn mlock(_: usize, _: usize) -> i32 { 0 }

/// Releases an `mlock`.
#[cfg(target_os = "linux")]
pub fn munlock(p: usize, n: usize) {
    unsafe extern "C" { fn munlock(addr: *const std::ffi::c_void, len: usize) -> i32; }
    unsafe { munlock(p as *const _, n); }
}
#[cfg(not(target_os = "linux"))]
pub fn munlock(_: usize, _: usize) {}

/// Windows counts the file pages a process has touched as its memory, so a model on the card looked loaded twice in
/// Task Manager. Emptying the working set after the upload leaves the pages in the file cache; the ones the CPU still
/// reads come back on use (issue #100).
pub fn trim_working_set() {
    #[cfg(windows)]
    {
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn SetProcessWorkingSetSize(p: isize, min: usize, max: usize) -> i32;
        }
        unsafe { SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX) };
    }
}

/// Reads mapped bytes p..p + n in and maps them, waiting for the drive (MADV_POPULATE_READ, Linux 5.14; elsewhere, and where it fails, nothing).
/// The pages stay reclaimable, but count as used: the kernel takes pages that were only read ahead first.
pub fn populate(p: usize, n: usize) {
    if cfg!(target_os = "linux") { madvise(p & !4095, p + n - (p & !4095), 22); }
}

/// Starts reading mapped bytes p..p + n into the page cache without waiting (MADV_WILLNEED).
pub fn will_need(p: usize, n: usize) {
    // Windows has no madvise: PrefetchVirtualMemory (Windows 8+) queues the reads of the whole range at once. Without
    // it the model on a hard disk was read a page fault at a time while it decoded.
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Range { va: usize, n: usize }
        unsafe extern "system" {
            fn GetCurrentProcess() -> isize;
            fn PrefetchVirtualMemory(p: isize, count: usize, ranges: *const Range, flags: u32) -> i32;
        }
        let r = Range { va: p & !4095, n: p + n - (p & !4095) };
        unsafe { PrefetchVirtualMemory(GetCurrentProcess(), 1, &r, 0) };
    }
    // One call reads at most one readahead window and silently skips the rest of its range (16 MB steps on a 4 MB
    // window read 25% of a file). The window is read_ahead_kb, 128 KB unless the system or the file system raised it.
    #[cfg(not(windows))]
    {
        let (mut a, end) = (p & !4095, p + n);
        while a < end {
            let l = (end - a).min(128 << 10);
            madvise(a, l, 3);
            a += l;
        }
    }
}

/// Bytes of the GGUF files this process has mapped now.
static MAPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Cached host RAM budget (total RAM capped by available RAM at first check, read once before model pages load).
pub(crate) fn ram_budget() -> Option<u64> {
    static RAM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *RAM.get_or_init(|| crate::memory::total_ram().map(|t| crate::memory::available_ram().map_or(t, |a| a.min(t))))
}

/// Bytes of the non-PLE GGUF files this process has mapped now.
pub fn mapped_bytes() -> u64 {
    MAPPED.load(std::sync::atomic::Ordering::Relaxed)
}

/// Whether the mapped model files fit in RAM with 4 GiB to spare: then their pages stay in the page cache (`cold` is
/// a no-op) and `preload` reads them. RAM is the total, or less what other programs hold when that is known (read
/// once: a 22 GB file on a 30 GB desktop with 20 GB available thrashed the page cache when it was preloaded).
/// `STRATA_PRELOAD=0`/`1` overrides.
pub fn fits_ram() -> bool {
    #[cfg(test)]
    if NO_FIT.get() { return false; }
    match std::env::var("STRATA_PRELOAD").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => ram_budget().is_some_and(|t| mapped_bytes().saturating_add(4 << 30) <= t),
    }
}

/// Whether `path` is on a network file system (SMB, NFS, 9p, Ceph, Gluster or a FUSE mount), from
/// `/proc/self/mountinfo`. `preload` asks for the whole file at once: a server on the network then gets every read
/// together, and they take the link from all other programs (issue #94). So such a file is read when its pages are
/// touched. `STRATA_PRELOAD=1` reads it ahead all the same.
pub fn net_fs(path: &std::path::Path) -> bool {
    if std::env::var_os("STRATA_PRELOAD").is_some() { return false; }
    is_net_fs(path)
}

/// Pure network-filesystem check from `/proc/self/mountinfo`, ignoring `STRATA_PRELOAD`.
pub fn is_net_fs(path: &std::path::Path) -> bool {
    let (Ok(p), Ok(mounts)) = (path.canonicalize(), std::fs::read_to_string("/proc/self/mountinfo")) else { return false };
    net_fs_in(&p, &mounts)
}

/// `net_fs` for the text of a mountinfo file.
fn net_fs_in(p: &std::path::Path, mounts: &str) -> bool {
    fs_type_in(p, mounts).is_some_and(|t| ["cifs", "smb3", "smbfs", "nfs", "nfs4", "9p", "ceph", "glusterfs"].contains(&t) || t.starts_with("fuse."))
}

/// The mountinfo line of `p`'s mount: the longest mount point that is a prefix of `p` decides.
// ponytail: a mount point with a space is written with \040 and does not match, so the mount above it decides.
fn mount_line<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mounts.lines().filter_map(|l| Some((l.split_once(" - ")?.0.split(' ').nth(4)?, l)))
        .filter(|(m, _)| p.starts_with(m)).max_by_key(|(m, _)| m.len()).map(|(_, l)| l)
}

/// The file system type of `p` in the text of a mountinfo file.
fn fs_type_in<'m>(p: &std::path::Path, mounts: &'m str) -> Option<&'m str> {
    mount_line(p, mounts)?.split_once(" - ")?.1.split(' ').next()
}

/// `p` is on a btrfs mount with `compress` or `compress-force` (the CachyOS default). A model that does not fit in RAM
/// re-reads expert pages from the drive, and each re-read decompresses: on a 7900 XTX + 9800X3D the CPU worker took
/// 11.6-12.3 ms a token instead of 5.4 on XFS, decode 48-78 tok/s instead of 76-86 (issue #168).
fn btrfs_compressed_in(p: &std::path::Path, mounts: &str) -> bool {
    mount_line(p, mounts).and_then(|l| l.split_once(" - ")).is_some_and(|(_, b)| {
        let mut f = b.split(' ');
        f.next() == Some("btrfs") && f.nth(1).is_some_and(|o| o.split(',').any(|o| o.starts_with("compress")))
    })
}

/// The file has `chattr +m` (no compression) or `+C` (no copy-on-write, which btrfs never compresses) set (issue #177).
#[cfg(target_os = "linux")]
fn uncompressed_file(p: &std::path::Path) -> bool {
    use std::os::fd::AsRawFd;
    unsafe extern "C" { fn ioctl(fd: i32, req: u64, ...) -> i32; }
    const FS_IOC_GETFLAGS: u64 = 0x8008_6601;
    const FS_NOCOMP_FL: u32 = 0x400;
    const FS_NOCOW_FL: u32 = 0x80_0000;
    let Ok(f) = std::fs::File::open(p) else { return false };
    let mut flags = 0u64; // the kernel writes an int; a long-sized buffer is safe either way
    unsafe { ioctl(f.as_raw_fd(), FS_IOC_GETFLAGS, &mut flags) == 0 && flags as u32 & (FS_NOCOMP_FL | FS_NOCOW_FL) != 0 }
}
#[cfg(not(target_os = "linux"))]
fn uncompressed_file(_: &std::path::Path) -> bool { false }

/// Says once when a model that does not fit in RAM is on a compressed btrfs mount (`btrfs_compressed_in`).
pub fn warn_compressed_fs(path: &std::path::Path) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    if fits_ram() || ONCE.is_completed() { return; }
    let (Ok(p), Ok(m)) = (path.canonicalize(), std::fs::read_to_string("/proc/self/mountinfo")) else { return };
    if btrfs_compressed_in(&p, &m) && !uncompressed_file(&p) {
        ONCE.call_once(|| crate::say!("note: {} is on a btrfs mount with compression and does not fit in RAM, so reading it from the drive is slow. \
            Copy it into a folder with `chattr +m` or `chattr +C`, or onto another file system.", path.display()));
    }
}

/// Bounded flat-slab 2-way set-associative cache for `DirectRows` (hot PLE rows on `--ple-rows disk`).
/// Zero per-lookup heap allocation and strictly capped RAM (`STRATA_PLE_CACHE_MB`, MiB, off by default).
struct DirectRowCache {
    sets: usize,
    row: usize,
    /// Two ways per set: `tags[2*set + way]` holds the cached row index (`usize::MAX` = empty).
    tags: Vec<usize>,
    /// Flat row data slab: `data[(2*set + way) * row .. +row]`.
    data: Vec<u8>,
    /// 1-bit replacement selector per set (flipped on miss, pointed away from hit).
    victim: Vec<u8>,
}

impl DirectRowCache {
    fn new(row: usize, budget_bytes: usize) -> Option<Self> {
        if row == 0 || budget_bytes == 0 { return None; }
        let slot_bytes = row.checked_add(std::mem::size_of::<usize>() + 1)?;
        let max_sets = budget_bytes / slot_bytes.checked_mul(2)?;
        if max_sets == 0 { return None; }
        let sets = 1usize << max_sets.ilog2();
        let slots = sets * 2;
        Some(Self {
            sets,
            row,
            tags: vec![usize::MAX; slots],
            data: vec![0u8; slots * row],
            victim: vec![0u8; sets],
        })
    }

    #[inline]
    fn set_of(&self, r: usize) -> usize {
        // Fibonacci / splitmix hash so strided PLE heads distribute uniformly across sets.
        let h = (r as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15u64);
        ((h ^ (h >> 32)) as usize) & (self.sets - 1)
    }

    #[inline]
    fn get(&mut self, r: usize, dst: &mut [u8]) -> bool {
        if r == usize::MAX { return false; }
        let s = self.set_of(r);
        let base = s * 2;
        if self.tags[base] == r {
            dst.copy_from_slice(&self.data[base * self.row..(base + 1) * self.row]);
            self.victim[s] = 1;
            return true;
        }
        if self.tags[base + 1] == r {
            dst.copy_from_slice(&self.data[(base + 1) * self.row..(base + 2) * self.row]);
            self.victim[s] = 0;
            return true;
        }
        false
    }

    #[inline]
    fn insert(&mut self, r: usize, src: &[u8]) {
        let s = self.set_of(r);
        let base = s * 2;
        let way = if self.tags[base] == usize::MAX {
            0
        } else if self.tags[base + 1] == usize::MAX {
            1
        } else {
            self.victim[s] as usize & 1
        };
        let slot = base + way;
        self.tags[slot] = r;
        self.data[slot * self.row..(slot + 1) * self.row].copy_from_slice(src);
        self.victim[s] = (way ^ 1) as u8;
    }

    fn slots(&self) -> usize { self.sets * 2 }
    fn bytes(&self) -> usize { self.data.len() + self.tags.len() * std::mem::size_of::<usize>() + self.victim.len() }
}

fn ple_cache_budget_bytes() -> usize {
    const DEFAULT_MB: usize = 0;
    let mb = std::env::var("STRATA_PLE_CACHE_MB").ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_MB);
    mb.checked_mul(1 << 20).unwrap_or(0)
}

/// Rows of a mapped table read from its file with `pread` and `O_DIRECT`, past the page cache and the file system's
/// own readahead. On ZFS a page fault in the mapped Flash-Next n-gram table starts ZFS's prefetch (up to 64 MB by
/// default), which no madvise reaches: a few scattered rows a token then read about 40 times the bytes they need
/// (issue #132). `STRATA_DIRECT_ROWS=1` reads this way on any file system, `0` never; by default on ZFS when the model
/// does not fit in RAM (when it fits, the preload keeps the table in the page cache). `--ple-rows` decides instead of it.
/// Hot rows are served from a strictly bounded in-RAM 2-way cache (`STRATA_PLE_CACHE_MB`, MiB, off by default).
// Only Linux opens one (O_DIRECT); elsewhere `open` returns `None`.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub struct DirectRows { f: std::fs::File, at: u64, row: usize, cache: Option<std::sync::Mutex<DirectRowCache>> }

impl DirectRows {
    /// For the table at byte `at` of `path`, `row` bytes a row. `rows`: the model's `--ple-rows`.
    #[cfg_attr(not(target_os = "linux"), allow(unused_variables))]
    pub fn open(path: &std::path::Path, at: u64, row: usize, rows: Option<PleRows>) -> Option<DirectRows> {
        let on = match (rows, std::env::var("STRATA_DIRECT_ROWS").ok().as_deref()) {
            (Some(PleRows::Ram), _) | (None, Some("0")) => false,
            (Some(PleRows::Disk), _) | (None, Some(_)) => true,
            (Some(PleRows::Auto), _) | (None, None) => !fits_ram() && path.canonicalize().ok().zip(std::fs::read_to_string("/proc/self/mountinfo").ok())
                .is_some_and(|(p, m)| fs_type_in(&p, &m) == Some("zfs")),
        };
        if !on { return None; }
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::fs::OpenOptionsExt;
            // O_DIRECT differs between architectures.
            const O_DIRECT: i32 = if cfg!(any(target_arch = "aarch64", target_arch = "arm")) { 0o200000 }
                else if cfg!(any(target_arch = "powerpc", target_arch = "powerpc64")) { 0o400000 } else { 0o40000 };
            match std::fs::OpenOptions::new().read(true).custom_flags(O_DIRECT).open(path) {
                Ok(f) => {
                    let cache = DirectRowCache::new(row, ple_cache_budget_bytes());
                    if let Some(c) = &cache {
                        crate::say!("reading rows of {} with O_DIRECT + {:.1} MiB row cache ({} rows; STRATA_PLE_CACHE_MB=0 disables)",
                            path.display(), c.bytes() as f64 / 1048576.0, c.slots());
                    } else {
                        crate::say!("reading rows of {} with O_DIRECT (`--ple-rows ram` maps them)", path.display());
                    }
                    return Some(DirectRows { f, at, row, cache: cache.map(std::sync::Mutex::new) });
                }
                Err(e) => crate::say!("O_DIRECT open of {}: {e}; its rows are read through the map", path.display()),
            }
        }
        None
    }

    /// The bytes of row `r`, read into `buf` (cached in RAM when enabled, else `O_DIRECT` whole 4 KiB pages).
    pub fn read<'b>(&self, r: usize, buf: &'b mut Vec<u8>) -> std::io::Result<&'b [u8]> {
        if let Some(cache) = &self.cache {
            if buf.len() < self.row { buf.resize(self.row, 0); }
            if cache.lock().unwrap().get(r, &mut buf[..self.row]) {
                return Ok(&buf[..self.row]);
            }
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            const P: u64 = 4096;
            let o = self.at + (r * self.row) as u64;
            let a = o & !(P - 1);
            let (len, start) = ((((o + self.row as u64) + P - 1) & !(P - 1)) - a, (o - a) as usize);
            let need = len as usize + P as usize;
            if buf.len() < need { buf.resize(need, 0); }
            let s = buf.as_ptr().align_offset(P as usize);
            let w = &mut buf[s..s + len as usize];
            let mut n = 0;
            // The last page of the file reads short; the row is in it.
            while n < start + self.row {
                let k = self.f.read_at(&mut w[n..], a + n as u64)?;
                if k == 0 { return Err(std::io::ErrorKind::UnexpectedEof.into()); }
                n += k;
            }
            let slice = &buf[s + start..s + start + self.row];
            if let Some(cache) = &self.cache {
                cache.lock().unwrap().insert(r, slice);
            }
            Ok(slice)
        }
        #[cfg(not(unix))]
        { let _ = (r, buf); Err(std::io::ErrorKind::Unsupported.into()) }
    }
}

#[test]
fn net_fs_reads_mountinfo() {
    let m = "22 1 8:2 / / rw,relatime shared:1 - ext4 /dev/sda2 rw\n\
             40 22 0:35 / /mnt/nas rw,relatime shared:20 - cifs //nas/models rw,vers=3.1.1\n\
             41 40 8:17 / /mnt/nas/local rw - xfs /dev/sdb1 rw\n\
             42 22 0:40 / /home/u/remote rw,nosuid - fuse.sshfs u@host:/ rw\n\
             43 22 8:33 / /mnt/win rw - fuseblk /dev/sdc1 rw\n";
    let on = |p: &str| net_fs_in(std::path::Path::new(p), m);
    assert!(on("/mnt/nas/a.gguf") && on("/home/u/remote/a.gguf"));
    assert!(!on("/mnt/nas/local/a.gguf") && !on("/mnt/nasty/a.gguf") && !on("/home/u/a.gguf") && !on("/mnt/win/a.gguf"));
}

#[test]
fn btrfs_compression_reads_super_options() {
    let m = "22 1 0:30 /@ / rw,noatime - btrfs /dev/nvme0n1p2 rw,compress=zstd:1,ssd,subvol=/@\n\
             23 22 0:31 /@m /mnt/m rw - btrfs /dev/nvme1n1p1 rw,ssd,subvol=/@m\n\
             24 22 0:32 / /mnt/x rw - xfs /dev/sdb1 rw,compress\n\
             25 22 0:33 /@f /mnt/f rw - btrfs /dev/sdc1 rw,compress-force=zstd\n";
    let on = |p: &str| btrfs_compressed_in(std::path::Path::new(p), m);
    assert!(on("/home/u/a.gguf") && on("/mnt/f/a.gguf"));
    assert!(!on("/mnt/m/a.gguf") && !on("/mnt/x/a.gguf"));
}

#[cfg(target_os = "linux")]
#[test]
fn direct_rows_read_what_the_file_holds() {
    let path = std::env::temp_dir().join(format!("strata-direct-{}", std::process::id()));
    let bytes: Vec<u8> = (0..19_017u32).map(|i| (i * 7 % 251) as u8).collect();
    std::fs::write(&path, &bytes).unwrap();
    // A table at an odd offset with rows that cross pages; the last row ends 4 bytes before EOF.
    let (at, row) = (13u64, 1000usize);
    assert!(DirectRows::open(&path, at, row, Some(PleRows::Ram)).is_none());
    let d = DirectRows::open(&path, at, row, Some(PleRows::Disk));
    // tmpfs has no O_DIRECT before Linux 6.6; then there is nothing to check.
    if let Some(d) = d {
        let mut buf = Vec::new();
        for pass in 0..2 {
            for r in [0, 3, 4, 18] {
                let o = at as usize + r * row;
                assert_eq!(d.read(r, &mut buf).unwrap(), &bytes[o..o + row], "pass {pass} row {r}");
            }
        }
    }
    std::fs::remove_file(&path).ok();
}

#[test]
fn direct_row_cache_hits_evicts_and_stays_exact() {
    // 72-byte rows (Qwen4 PLE IQ4_NL row size) in a small 16 KiB budget.
    let mut cache = DirectRowCache::new(72, 16 << 10).unwrap();
    assert!(cache.bytes() <= (16 << 10));
    assert!(cache.slots() >= 64);
    let mut out = [0u8; 72];
    assert!(!cache.get(42, &mut out));
    let row_data = |r: usize| -> [u8; 72] {
        let mut b = [0u8; 72];
        for (i, x) in b.iter_mut().enumerate() { *x = ((r * 31 + i * 13) & 0xFF) as u8; }
        b
    };
    for r in 0..500 {
        let src = row_data(r);
        cache.insert(r, &src);
        assert!(cache.get(r, &mut out));
        assert_eq!(out, src, "row {r} corrupted immediately after insert");
    }
    // Every retained row must still return its exact bytes (never stale data from another row).
    let mut hits = 0usize;
    for r in 0..500 {
        if cache.get(r, &mut out) {
            assert_eq!(out, row_data(r), "cached row {r} returned wrong bytes");
            hits += 1;
        }
    }
    assert!(hits > 0 && hits <= cache.slots(), "hits={hits} slots={}", cache.slots());
    assert!(DirectRowCache::new(72, 0).is_none());
    assert!(DirectRowCache::new(usize::MAX, 1024).is_none());
    assert!(!cache.get(usize::MAX, &mut out));
    let mut pair = DirectRowCache::new(72, 180).unwrap();
    pair.insert(1, &row_data(1));
    pair.insert(2, &row_data(2));
    assert!(pair.get(1, &mut out));
    pair.insert(3, &row_data(3));
    assert!(!pair.get(2, &mut out));
    assert!(pair.get(1, &mut out));
    assert_eq!(out, row_data(1));
}

#[cfg(test)]
thread_local! {
    /// `(total_calls, read_calls, started_reads)` recorded by `preload` on the current thread.
    static THREAD_PRELOAD: std::cell::Cell<(usize, usize, usize)> = const { std::cell::Cell::new((0, 0, 0)) };
}

#[cfg(test)]
pub(crate) fn thread_preload_counts() -> (usize, usize, usize) {
    THREAD_PRELOAD.with(std::cell::Cell::get)
}

/// Cancellable handle for a background page-cache preload thread group; dropping cancels non-blockingly.
pub struct PreloadHandle {
    cancel: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Drop for PreloadHandle {
    fn drop(&mut self) {
        self.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Decrements `PRELOADING` on drop, ensuring `preloaded()` never gets stuck false on early exit or panic.
pub struct PreloadPermit {
    armed: bool,
}

impl PreloadPermit {
    pub fn acquire() -> Self {
        PRELOADING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self { armed: true }
    }
}

impl Drop for PreloadPermit {
    fn drop(&mut self) {
        if self.armed {
            PRELOADING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Worker thread count for file-backed page-cache preloading on Linux.
/// Bounded to 4 by default so synchronous `read_at` saturates NVMe / compressed-FS reads without
/// flooding all `blk_mq` tags and starving foreground startup reads (`token_embd`, GPU upload).
/// `STRATA_PRELOAD_THREADS=<n>` overrides (clamped to `1..=avail`).
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn preload_threads_for(avail: usize, env_override: Option<&str>) -> usize {
    let avail = avail.max(1);
    if let Some(n) = env_override.and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0) {
        return n.min(avail);
    }
    avail.min(4)
}

/// Initial CPU affinity mask and parallelism captured before `--pin` calls `pin_host()` on the main thread.
/// Without this, `start_deferred_preload()` running after `pin_host()` would see `available_parallelism() == 1`
/// (on non-SMT hosts) and inherit Core 0's single-core affinity mask onto every `strata-preload` worker thread.
#[cfg(target_os = "linux")]
fn initial_preload_affinity() -> &'static (Option<[u64; 16]>, usize) {
    static AFFINITY: std::sync::OnceLock<(Option<[u64; 16]>, usize)> = std::sync::OnceLock::new();
    AFFINITY.get_or_init(|| {
        unsafe extern "C" { fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32; }
        let mut set = [0u64; 16];
        let mask = unsafe {
            (sched_getaffinity(0, std::mem::size_of_val(&set), set.as_mut_ptr()) == 0).then_some(set)
        };
        let avail = std::thread::available_parallelism().map_or(1, |k| k.get());
        (mask, avail)
    })
}

#[cfg(target_os = "linux")]
fn restore_preload_affinity(mask: Option<[u64; 16]>) {
    if let Some(set) = mask {
        unsafe extern "C" { fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32; }
        unsafe { sched_setaffinity(0, std::mem::size_of_val(&set), set.as_ptr()); }
    }
}

/// Widen the calling thread back to the mask the process started with: a thread spawned after `--pin` would
/// otherwise share the main thread's core (the expert pages' background registration).
#[cfg(target_os = "linux")]
pub(crate) fn unpin_this_thread() { restore_preload_affinity(initial_preload_affinity().0) }
#[cfg(not(target_os = "linux"))]
pub(crate) fn unpin_this_thread() {}

#[cfg(target_os = "linux")]
pub fn spawn_file_preload(path: std::path::PathBuf, len: usize, permit: Option<PreloadPermit>) -> Option<PreloadHandle> {
    if len == 0 || !fits_ram() {
        return None;
    }
    let permit = permit.unwrap_or_else(PreloadPermit::acquire);
    let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_bg = std::sync::Arc::clone(&cancel);
    let &(affinity_mask, avail) = initial_preload_affinity();
    let env_k = std::env::var("STRATA_PRELOAD_THREADS").ok();
    let k = preload_threads_for(avail, env_k.as_deref());
    let spawn = std::thread::Builder::new().name("strata-preload".into()).spawn(move || {
        use std::os::unix::fs::FileExt;
        let _permit = permit;
        restore_preload_affinity(affinity_mask);
        let Ok(f) = std::fs::File::open(&path) else { return };
        let next = std::sync::atomic::AtomicUsize::new(0);
        let piece = 2usize << 20;
        let buf_len = (1usize << 20).min(len.max(4096));
        std::thread::scope(|s| {
            for _ in 0..k {
                let f = &f;
                let next = &next;
                let cancel_bg = &cancel_bg;
                s.spawn(move || {
                    let mut buf = vec![0u8; buf_len];
                    while !cancel_bg.load(std::sync::atomic::Ordering::Relaxed) {
                        let start = next.fetch_add(piece, std::sync::atomic::Ordering::Relaxed);
                        if start >= len {
                            break;
                        }
                        let mut off = start;
                        let end = (start + piece).min(len);
                        while off < end && !cancel_bg.load(std::sync::atomic::Ordering::Relaxed) {
                            let take = (end - off).min(buf.len());
                            match f.read_at(&mut buf[..take], off as u64) {
                                Ok(0) | Err(_) => return,
                                Ok(got) => off += got,
                            }
                        }
                    }
                });
            }
        });
    });
    match spawn {
        Ok(_) => {
            #[cfg(test)]
            THREAD_PRELOAD.with(|c| {
                let (total, reads, starts) = c.get();
                c.set((total, reads, starts + 1));
            });
            Some(PreloadHandle { cancel })
        }
        Err(_) => None,
    }
}

/// Counts a newly mapped model file and, when `read` is set and the files fit in RAM (`fits_ram`), warms it into
/// the page cache in the background without starving foreground NVMe reads (Linux uses bounded synchronous `read_at`
/// instead of `N_cpu` async `MADV_WILLNEED` threads; other platforms fall back to `will_need`).
pub fn preload_file(b: &[u8], path: &std::path::Path, read: bool) -> Option<PreloadHandle> {
    #[cfg(target_os = "linux")]
    {
        // Snapshot the unpinned affinity mask before `--pin` later restricts the main thread to Core 0.
        let _ = initial_preload_affinity();
        #[cfg(test)]
        THREAD_PRELOAD.with(|c| {
            let (total, reads, starts) = c.get();
            c.set((total + 1, reads + usize::from(read), starts));
        });
        MAPPED.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
        if read && fits_ram() {
            return spawn_file_preload(path.to_path_buf(), b.len(), None);
        }
        None
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        preload(b, read);
        None
    }
}

/// Counts a newly mapped model file; with `read`, when the files fit in RAM (`fits_ram`), a background thread starts
/// reading it into the page cache, so experts that run on the CPU do not wait for the drive on their first use
/// (issue #49).
pub fn preload(b: &[u8], read: bool) {
    #[cfg(test)]
    THREAD_PRELOAD.with(|c| {
        let (total, reads, starts) = c.get();
        c.set((total + 1, reads + usize::from(read), starts));
    });
    MAPPED.fetch_add(b.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let (p, n) = (b.as_ptr() as usize, b.len());
    // The thread holds no borrow: MADV_WILLNEED on a range unmapped in the meantime fails without a fault.
    if read && fits_ram() {
        #[cfg(test)]
        THREAD_PRELOAD.with(|c| {
            let (total, reads, starts) = c.get();
            c.set((total, reads, starts + 1));
        });
        let permit = PreloadPermit::acquire();
        std::thread::spawn(move || {
            let _permit = permit;
            // One reader per CPU, taking 2 MB pieces in file order. A page cache page lands on the NUMA node of the
            // thread that reads it, so on a two-socket host the model spreads over both nodes instead of filling the
            // first. Not measured on two nodes; `numactl --interleave=all` is the sure way (docs/dev/deepseek-multigpu.md).
            let next = std::sync::atomic::AtomicUsize::new(0);
            let k = std::thread::available_parallelism().map_or(1, |k| k.get());
            std::thread::scope(|s| for _ in 0..k { s.spawn(|| loop {
                let a = next.fetch_add(2 << 20, std::sync::atomic::Ordering::Relaxed);
                if a >= n { break; }
                will_need(p + a, (2 << 20).min(n - a));
            }); });
        });
    }
}

#[cfg(test)]
mod preload_tests {
    use super::*;

    /// `HeldPages` takes the tensors that fit and keeps their pages through `cold`, which drops them again once it is gone.
    #[cfg(target_os = "linux")]
    #[test]
    fn held_pages_stay_until_the_drop() {
        use std::os::unix::fs::FileExt;
        const PAGE: usize = 4096;
        let path = std::env::temp_dir().join(format!("strata-held-{}", std::process::id()));
        std::fs::write(&path, vec![7u8; 12 * PAGE]).unwrap();
        let map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&path).unwrap()).unwrap() };
        std::fs::remove_file(&path).ok();
        let here = |t: &[u8]| {
            let mut b = [0u8; 8];
            std::fs::File::open("/proc/self/pagemap").unwrap().read_exact_at(&mut b, (t.as_ptr() as u64 + PAGE as u64) / PAGE as u64 * 8).unwrap();
            u64::from_le_bytes(b) >> 63 == 1
        };
        // The first two share a page.
        let ts = [&map[..4 * PAGE + 100], &map[4 * PAGE + 100..8 * PAGE], &map[8 * PAGE..]];
        let (n, held) = HeldPages::within(&ts, 8 * PAGE);
        assert_eq!((n, held.ranges.clone()), (2, vec![(map.as_ptr() as usize, 8 * PAGE)]));
        assert_eq!(held.note(&ts[n..]).contains("ulimit"), !held.locked);
        NO_FIT.set(true);
        let drop_all = || { assert!(map.iter().all(|&b| b == 7)); ts.iter().for_each(|t| cold(t)); ts.map(here) };
        assert_eq!(drop_all(), [true, true, false]);
        drop(held);
        assert_eq!(drop_all(), [false; 3]);
        NO_FIT.set(false);
    }

    #[test]
    fn preload_threads_clamps_default_and_override() {
        assert_eq!(preload_threads_for(16, None), 4);
        assert_eq!(preload_threads_for(2, None), 2);
        assert_eq!(preload_threads_for(1, None), 1);
        assert_eq!(preload_threads_for(16, Some("2")), 2);
        assert_eq!(preload_threads_for(4, Some("16")), 4);
        assert_eq!(preload_threads_for(8, Some("0")), 4);
        assert_eq!(preload_threads_for(8, Some("bad")), 4);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn restore_preload_affinity_unpins_child_thread() {
        let &(mask, avail) = initial_preload_affinity();
        assert!(avail >= 1);
        let Some(full_mask) = mask else { return };
        let expected_bits: u32 = full_mask.iter().map(|w| w.count_ones()).sum();
        if expected_bits <= 1 {
            return;
        }
        // Pin an isolated child thread to one CPU from full_mask, then verify restore_preload_affinity widens it back.
        let first_cpu = (0..1024).find(|&c| (full_mask[c / 64] & (1u64 << (c % 64))) != 0).unwrap();
        let restored_bits = std::thread::spawn(move || -> Option<u32> {
            unsafe extern "C" {
                fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32;
                fn sched_getaffinity(pid: i32, size: usize, mask: *mut u64) -> i32;
            }
            let mut single = [0u64; 16];
            single[first_cpu / 64] = 1u64 << (first_cpu % 64);
            if unsafe { sched_setaffinity(0, std::mem::size_of_val(&single), single.as_ptr()) } != 0 {
                return None;
            }
            restore_preload_affinity(Some(full_mask));
            let mut after = [0u64; 16];
            if unsafe { sched_getaffinity(0, std::mem::size_of_val(&after), after.as_mut_ptr()) } != 0 {
                return None;
            }
            Some(after.iter().map(|w| w.count_ones()).sum::<u32>())
        }).join().unwrap();
        if let Some(bits) = restored_bits {
            assert_eq!(bits, expected_bits);
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn populate_maps_the_pages_of_a_file() {
        unsafe extern "C" { fn mincore(addr: *mut std::ffi::c_void, len: usize, v: *mut u8) -> i32; }
        let path = std::env::temp_dir().join(format!("strata-populate-test-{}", std::process::id()));
        std::fs::write(&path, vec![0x5Au8; (3 << 20) + 123]).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let m = unsafe { memmap2::Mmap::map(&f) }.unwrap();
        // From an address inside a page, as a tensor starts in its file.
        let (p, n) = (m.as_ptr() as usize + 100, m.len() - 100);
        super::populate(p, n);
        let mut v = vec![0u8; m.len().div_ceil(4096)];
        assert_eq!(unsafe { mincore(m.as_ptr() as *mut _, m.len(), v.as_mut_ptr()) }, 0);
        assert!(v.iter().all(|x| x & 1 != 0));
        drop(m);
        // Unmapped: nothing happens, no fault.
        super::populate(p, n);
        std::fs::remove_file(&path).ok();
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn spawn_file_preload_completes_and_releases_permit() {
        let path = std::env::temp_dir().join(format!("strata-preload-test-{}", std::process::id()));
        let bytes = vec![0x5Au8; 3 * (1 << 20) + 123];
        std::fs::write(&path, &bytes).unwrap();
        let handle = spawn_file_preload(path.clone(), bytes.len(), None);
        if fits_ram() {
            let h = handle.as_ref().expect("spawn_file_preload must return a handle when fits_ram()");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            // Wait on the thread-local Arc refcount (drops together with `_permit` on thread exit)
            // instead of polling the process-global PRELOADING counter under parallel `cargo test`.
            while std::sync::Arc::strong_count(&h.cancel) > 1 && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert_eq!(std::sync::Arc::strong_count(&h.cancel), 1, "preload worker thread did not finish");
        }
        drop(handle);
        std::fs::remove_file(&path).ok();
    }
}

/// Takes the bytes of an unmapped model file off the count.
pub fn unmapped(n: usize) {
    MAPPED.fetch_sub(n as u64, std::sync::atomic::Ordering::Relaxed);
}

/// `preload` threads still queueing reads.
static PRELOADING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Whether every read `preload` asked for is queued: from then on a readahead request for a part of the model adds
/// nothing. False until then, and always when the model does not fit in RAM.
pub fn preloaded() -> bool {
    static FITS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    PRELOADING.load(std::sync::atomic::Ordering::Relaxed) == 0 && *FITS.get_or_init(fits_ram)
}

/// Drops the whole pages of `b` (MADV_DONTNEED): bytes now on the GPU, whose host copy competes with the experts that
/// missed VRAM for page cache. Expert files exceed the page cache, so pages read once at load would otherwise outlive
/// the experts a prompt reads from it. `STRATA_COLD_KEEP` only marks them reclaimable (MADV_COLD) instead. Nothing is
/// dropped when the model fits in RAM (`fits_ram`).
pub fn cold(b: &[u8]) {
    if fits_ram() { return; }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, if std::env::var_os("STRATA_COLD_KEEP").is_some() { 20 } else { 4 }); }
}

/// `cold` for heap bytes (a load-time repack, not a mapped file): MADV_DONTNEED would zero-fill their pages, and the
/// CPU paths that still read them would read zeros. MADV_COLD only marks them reclaimable; their contents stay.
pub fn cold_heap(b: &[u8]) {
    if fits_ram() { return; }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, 20); }
}

#[cfg(test)]
thread_local! {
    /// Tests: `fits_ram` is false on this thread, so `cold` drops pages as it does for a model larger than RAM.
    pub static NO_FIT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// MADV_RANDOM on a mapped table read a few scattered rows at a time (the n-gram table): a page fault then reads its
/// page, not a readahead window. With the window each 96-byte row of a 15 GB table brought ~88 KB into the page
/// cache, so a long prompt filled GBs of it and pushed out the experts that decode reads from the host.
/// Nothing when the model fits in RAM (`fits_ram`).
pub fn random_access(b: &[u8]) {
    if fits_ram() { return; }
    random_access_always(b)
}

/// `random_access` whether or not the model fits in RAM (a table `fits_ram` does not count).
pub fn random_access_always(b: &[u8]) {
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, 1); }
}

/// `cold` for weights a VRAM copy now serves: MADV_PAGEOUT drops the pages from the page cache too, so a model
/// larger than RAM keeps room there for the experts it still reads from the host. STRATA_NO_PAGEOUT turns it off.
pub fn drop_cached(b: &[u8]) {
    if fits_ram() || std::env::var_os("STRATA_NO_PAGEOUT").is_some() { return cold(b); }
    let (a, e) = ((b.as_ptr() as usize + 4095) & !4095, (b.as_ptr() as usize + b.len()) & !4095);
    if e > a { madvise(a, e - a, 21); }
}

/// Reads ranges of mapped weights into the page cache from a background thread (`will_need`), in the order sent, so
/// a cold read keeps many drive reads in flight instead of one page fault at a time. Dropping it joins the thread.
pub struct Prefetch { tx: Option<std::sync::mpsc::Sender<Vec<(usize, usize)>>>, th: Option<std::thread::JoinHandle<()>> }

impl Prefetch {
    pub fn start() -> Prefetch {
        let (tx, rx) = std::sync::mpsc::channel::<Vec<(usize, usize)>>();
        let th = std::thread::spawn(move || for rs in rx { for (p, n) in rs { will_need(p, n); } });
        Prefetch { tx: Some(tx), th: Some(th) }
    }
    /// (address, bytes) ranges of mapped weights.
    pub fn send(&self, rs: Vec<(usize, usize)>) { let _ = self.tx.as_ref().unwrap().send(rs); }
}

impl Drop for Prefetch {
    fn drop(&mut self) {
        self.tx = None;
        if let Some(t) = self.th.take() { let _ = t.join(); }
    }
}

/// Dot product with 16 independent partial sums, so the compiler vectorizes it (a single running f32 sum cannot
/// be). 32 and 64 sums measured slower.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let (ca, cb) = (a.chunks_exact(16), b.chunks_exact(16));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) { for i in 0..16 { acc[i] += x[i] * y[i]; } }
    acc.iter().sum::<f32>() + tail
}

/// Register-blocked `out[t * out_stride + r] = scale * dot(x[t], w[r])` for `t in 0..m`, `r in 0..n`
/// (`x` is `[m][k]`, `w` is `[n][k]`). Dispatches to AVX-512F (`4x4`) or AVX2+FMA (`3x3`) on x86_64.
pub fn sgemm_nt(x: &[f32], w: &[f32], out: &mut [f32], m: usize, n: usize, k: usize, out_stride: usize, scale: f32) {
    if m == 0 || n == 0 { return; }
    let x_need = m.checked_mul(k).expect("sgemm_nt: m * k overflow");
    let w_need = n.checked_mul(k).expect("sgemm_nt: n * k overflow");
    assert!(x.len() >= x_need, "sgemm_nt: x len {} < m * k ({})", x.len(), x_need);
    assert!(w.len() >= w_need, "sgemm_nt: w len {} < n * k ({})", w.len(), w_need);
    assert!(out_stride >= n, "sgemm_nt: out_stride {out_stride} < n {n}");
    let out_need = (m - 1).checked_mul(out_stride).and_then(|o| o.checked_add(n)).expect("sgemm_nt: out index overflow");
    assert!(out.len() >= out_need, "sgemm_nt: out len {} < required {}", out.len(), out_need);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: avx512f checked above.
            unsafe { sgemm_nt_avx512(x, w, out, m, n, k, out_stride, scale); }
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            // SAFETY: avx2 + fma checked above.
            unsafe { sgemm_nt_avx2(x, w, out, m, n, k, out_stride, scale); }
            return;
        }
    }
    sgemm_nt_scalar(x, w, out, m, n, k, out_stride, scale);
}

fn sgemm_nt_scalar(x: &[f32], w: &[f32], out: &mut [f32], m: usize, n: usize, k: usize, out_stride: usize, scale: f32) {
    for t in 0..m {
        let xt = &x[t * k..(t + 1) * k];
        let o = &mut out[t * out_stride..t * out_stride + n];
        for r in 0..n {
            o[r] = dot(xt, &w[r * k..(r + 1) * k]) * scale;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sgemm_nt_avx512(x: &[f32], w: &[f32], out: &mut [f32], m: usize, n: usize, k: usize, out_stride: usize, scale: f32) {
    use std::arch::x86_64::*;
    let k16 = k & !15;
    let mut t = 0;
    while t + 4 <= m {
        let xp = [
            unsafe { x.as_ptr().add(t * k) },
            unsafe { x.as_ptr().add((t + 1) * k) },
            unsafe { x.as_ptr().add((t + 2) * k) },
            unsafe { x.as_ptr().add((t + 3) * k) },
        ];
        let mut r = 0;
        while r + 4 <= n {
            let wp = [
                unsafe { w.as_ptr().add(r * k) },
                unsafe { w.as_ptr().add((r + 1) * k) },
                unsafe { w.as_ptr().add((r + 2) * k) },
                unsafe { w.as_ptr().add((r + 3) * k) },
            ];
            let mut c = [[_mm512_setzero_ps(); 4]; 4];
            let mut p = 0;
            while p < k16 {
                let w0 = unsafe { _mm512_loadu_ps(wp[0].add(p)) };
                let w1 = unsafe { _mm512_loadu_ps(wp[1].add(p)) };
                let w2 = unsafe { _mm512_loadu_ps(wp[2].add(p)) };
                let w3 = unsafe { _mm512_loadu_ps(wp[3].add(p)) };
                for ti in 0..4 {
                    let xv = unsafe { _mm512_loadu_ps(xp[ti].add(p)) };
                    c[ti][0] = _mm512_fmadd_ps(xv, w0, c[ti][0]);
                    c[ti][1] = _mm512_fmadd_ps(xv, w1, c[ti][1]);
                    c[ti][2] = _mm512_fmadd_ps(xv, w2, c[ti][2]);
                    c[ti][3] = _mm512_fmadd_ps(xv, w3, c[ti][3]);
                }
                p += 16;
            }
            let mut rem = [[0f32; 4]; 4];
            if p + 8 <= k {
                let w0 = unsafe { _mm256_loadu_ps(wp[0].add(p)) };
                let w1 = unsafe { _mm256_loadu_ps(wp[1].add(p)) };
                let w2 = unsafe { _mm256_loadu_ps(wp[2].add(p)) };
                let w3 = unsafe { _mm256_loadu_ps(wp[3].add(p)) };
                for ti in 0..4 {
                    let xv = unsafe { _mm256_loadu_ps(xp[ti].add(p)) };
                    let h = |v: __m256| -> f32 {
                        let lo = _mm256_castps256_ps128(v);
                        let hi = _mm256_extractf128_ps(v, 1);
                        let s = _mm_add_ps(lo, hi);
                        let sh = _mm_movehdup_ps(s);
                        let s = _mm_add_ps(s, sh);
                        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(sh, s)))
                    };
                    rem[ti][0] = h(_mm256_mul_ps(xv, w0));
                    rem[ti][1] = h(_mm256_mul_ps(xv, w1));
                    rem[ti][2] = h(_mm256_mul_ps(xv, w2));
                    rem[ti][3] = h(_mm256_mul_ps(xv, w3));
                }
                p += 8;
            }
            for ti in 0..4 {
                for rj in 0..4 {
                    let mut sum = _mm512_reduce_add_ps(c[ti][rj]) + rem[ti][rj];
                    for q in p..k {
                        sum += unsafe { *xp[ti].add(q) * *wp[rj].add(q) };
                    }
                    out[(t + ti) * out_stride + r + rj] = sum * scale;
                }
            }
            r += 4;
        }
        while r < n {
            let wp = unsafe { w.as_ptr().add(r * k) };
            let mut c = [_mm512_setzero_ps(); 4];
            let mut p = 0;
            while p < k16 {
                let wv = unsafe { _mm512_loadu_ps(wp.add(p)) };
                for ti in 0..4 {
                    c[ti] = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(xp[ti].add(p)) }, wv, c[ti]);
                }
                p += 16;
            }
            for ti in 0..4 {
                let mut sum = _mm512_reduce_add_ps(c[ti]);
                for q in k16..k { sum += unsafe { *xp[ti].add(q) * *wp.add(q) }; }
                out[(t + ti) * out_stride + r] = sum * scale;
            }
            r += 1;
        }
        t += 4;
    }
    while t < m {
        let xp = unsafe { x.as_ptr().add(t * k) };
        let mut r = 0;
        while r + 4 <= n {
            let wp = [
                unsafe { w.as_ptr().add(r * k) },
                unsafe { w.as_ptr().add((r + 1) * k) },
                unsafe { w.as_ptr().add((r + 2) * k) },
                unsafe { w.as_ptr().add((r + 3) * k) },
            ];
            let mut c = [_mm512_setzero_ps(); 4];
            let mut p = 0;
            while p < k16 {
                let xv = unsafe { _mm512_loadu_ps(xp.add(p)) };
                for rj in 0..4 { c[rj] = _mm512_fmadd_ps(xv, unsafe { _mm512_loadu_ps(wp[rj].add(p)) }, c[rj]); }
                p += 16;
            }
            for rj in 0..4 {
                let mut sum = _mm512_reduce_add_ps(c[rj]);
                for q in k16..k { sum += unsafe { *xp.add(q) * *wp[rj].add(q) }; }
                out[t * out_stride + r + rj] = sum * scale;
            }
            r += 4;
        }
        while r < n {
            out[t * out_stride + r] = dot(&x[t * k..(t + 1) * k], &w[r * k..(r + 1) * k]) * scale;
            r += 1;
        }
        t += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sgemm_nt_avx2(x: &[f32], w: &[f32], out: &mut [f32], m: usize, n: usize, k: usize, out_stride: usize, scale: f32) {
    use std::arch::x86_64::*;
    #[target_feature(enable = "avx2")]
    unsafe fn hsum256(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps(v, 1);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s);
        let s = _mm_add_ps(s, shuf);
        let shuf = _mm_movehl_ps(shuf, s);
        _mm_cvtss_f32(_mm_add_ss(s, shuf))
    }
    let k8 = k & !7;
    let mut t = 0;
    while t + 3 <= m {
        let xp = [
            unsafe { x.as_ptr().add(t * k) },
            unsafe { x.as_ptr().add((t + 1) * k) },
            unsafe { x.as_ptr().add((t + 2) * k) },
        ];
        let mut r = 0;
        while r + 3 <= n {
            let wp = [
                unsafe { w.as_ptr().add(r * k) },
                unsafe { w.as_ptr().add((r + 1) * k) },
                unsafe { w.as_ptr().add((r + 2) * k) },
            ];
            let mut c = [[_mm256_setzero_ps(); 3]; 3];
            let mut p = 0;
            while p < k8 {
                let w0 = unsafe { _mm256_loadu_ps(wp[0].add(p)) };
                let w1 = unsafe { _mm256_loadu_ps(wp[1].add(p)) };
                let w2 = unsafe { _mm256_loadu_ps(wp[2].add(p)) };
                for ti in 0..3 {
                    let xv = unsafe { _mm256_loadu_ps(xp[ti].add(p)) };
                    c[ti][0] = _mm256_fmadd_ps(xv, w0, c[ti][0]);
                    c[ti][1] = _mm256_fmadd_ps(xv, w1, c[ti][1]);
                    c[ti][2] = _mm256_fmadd_ps(xv, w2, c[ti][2]);
                }
                p += 8;
            }
            for ti in 0..3 {
                for rj in 0..3 {
                    let mut sum = unsafe { hsum256(c[ti][rj]) };
                    for q in k8..k { sum += unsafe { *xp[ti].add(q) * *wp[rj].add(q) }; }
                    out[(t + ti) * out_stride + r + rj] = sum * scale;
                }
            }
            r += 3;
        }
        while r < n {
            let wp = unsafe { w.as_ptr().add(r * k) };
            let mut c = [_mm256_setzero_ps(); 3];
            let mut p = 0;
            while p < k8 {
                let wv = unsafe { _mm256_loadu_ps(wp.add(p)) };
                for ti in 0..3 { c[ti] = _mm256_fmadd_ps(unsafe { _mm256_loadu_ps(xp[ti].add(p)) }, wv, c[ti]); }
                p += 8;
            }
            for ti in 0..3 {
                let mut sum = unsafe { hsum256(c[ti]) };
                for q in k8..k { sum += unsafe { *xp[ti].add(q) * *wp.add(q) }; }
                out[(t + ti) * out_stride + r] = sum * scale;
            }
            r += 1;
        }
        t += 3;
    }
    while t < m {
        for r in 0..n {
            out[t * out_stride + r] = dot(&x[t * k..(t + 1) * k], &w[r * k..(r + 1) * k]) * scale;
        }
        t += 1;
    }
}

#[cfg(target_os = "linux")]
#[test]
fn nocow_file_counts_as_uncompressed() {
    let d = std::env::temp_dir().join(format!("strata-nocow-{}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    let f = d.join("m");
    std::fs::write(&f, b"").unwrap();
    let plain = uncompressed_file(&f);
    // Only btrfs (and a few others) take +C; elsewhere there is nothing to check.
    let set = std::process::Command::new("chattr").arg("+C").arg(&f).status().is_ok_and(|s| s.success());
    let after = uncompressed_file(&f);
    std::fs::remove_dir_all(&d).ok();
    assert!(!plain);
    if set { assert!(after) }
}

#[test]
fn sgemm_nt_matches_scalar_for_odd_shapes() {
    for (m, n, k) in [(19, 23, 72), (17, 13, 37), (64, 65, 1152)] {
        let x: Vec<f32> = (0..m * k).map(|i| ((i * 19 + 1) % 71) as f32 * 0.02 - 0.7).collect();
        let w: Vec<f32> = (0..n * k).map(|i| ((i * 29 + 3) % 67) as f32 * 0.02 - 0.6).collect();
        let mut got = vec![0f32; m * n];
        let mut expected = vec![0f32; m * n];
        sgemm_nt(&x, &w, &mut got, m, n, k, n, 0.25);
        sgemm_nt_scalar(&x, &w, &mut expected, m, n, k, n, 0.25);
        let max_err = got.iter().zip(&expected).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(max_err < 1e-4, "({m},{n},{k}): max_err = {max_err}");
    }
}

#[test]
#[should_panic(expected = "sgemm_nt:")]
fn sgemm_nt_rejects_short_input_slice() {
    let x = vec![0f32; 4];
    let w = vec![0f32; 16];
    let mut out = vec![0f32; 16];
    sgemm_nt(&x, &w, &mut out, 4, 4, 4, 4, 1.0);
}

#[test]
#[should_panic(expected = "sgemm_nt:")]
fn sgemm_nt_rejects_short_output_slice() {
    let x = vec![0f32; 16];
    let w = vec![0f32; 16];
    let mut out = vec![0f32; 10];
    sgemm_nt(&x, &w, &mut out, 4, 4, 4, 4, 1.0);
}
