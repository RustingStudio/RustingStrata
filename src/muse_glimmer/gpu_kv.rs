//! Persistent GPU K/V cache and single-submit layer forward for Muse Glimmer (Vulkan `deepseek::mat` backend).
//! Sliding-window (SWA) layers keep only `[window + max_nt]` rows on GPU and compact down to the active window
//! (`swa_base`) via non-overlapping scratch copies, so long contexts never exceed SWA cache capacity. Global layers
//! store linear positions `0..global_cap`. Activations, K/V and norm weights stay on GPU 0; a forward pass records
//! its dispatches into one command buffer and reads back logits once (one fence).

use super::{MuseModel, rms_norm};
use crate::backend::{ATT_SPLITS, Backend, Buf, att_gqa_min};
use crate::cpu_worker::TMAX;
use crate::deepseek::mat::dev::Dev;
use rayon::prelude::*;

pub(crate) struct MuseGpu {
    /// Absolute token position stored at local row 0 of the SWA layer caches.
    swa_base: usize,
    swa_cap: usize,
    global_cap: usize,
    kv_row_k: Vec<usize>,
    kv_row_v: Vec<usize>,
    max_nt: usize,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    x: Buf, nrm: Buf, q: Buf, qn: Buf, k: Buf, kn: Buf, v: Buf, gate: Buf, att: Buf, ao: Buf, tmp: Buf,
    fnrm: Buf, fg: Buf, fu: Buf, fd: Buf, h: Buf, logits: Buf, part: Buf, step: Buf, step_swa: Buf, xq: Buf,
    scratch_k: Buf, scratch_v: Buf,
    out_norm_w: Buf,
    cap: Option<(usize, Buf)>,
    attn_norm: Vec<Buf>, q_norm: Vec<Buf>, k_norm: Vec<Buf>, post_attn_norm: Vec<Buf>,
    ffn_norm: Vec<Buf>, post_ffw_norm: Vec<Buf>,
}

impl MuseGpu {
    pub fn new(d: &Dev, m: &MuseModel, global_cap: usize, max_nt: usize) -> Option<Self> {
        let be = d.backend0();
        if be.name() != "vulkan" || d.backend_count() != 1 { return None; }
        let cfg = &m.cfg;
        let (n, qw, kvw, ffn) = (cfg.n_embd, cfg.n_head * cfg.head_dim, cfg.n_head_kv * cfg.head_dim, cfg.n_ff);
        let hd = cfg.head_dim;
        let swa_cap = 2 * cfg.window.max(1) + max_nt;
        let mut kv_row_k = Vec::with_capacity(cfg.n_layer);
        let mut kv_row_v = Vec::with_capacity(cfg.n_layer);
        let mut kc = Vec::with_capacity(cfg.n_layer);
        let mut vc = Vec::with_capacity(cfg.n_layer);
        for il in 0..cfg.n_layer {
            let kv_w_row = be.kv_words(kvw, hd).max(1);
            let kv_v_row = be.kv_words_v(kvw, hd).max(1);
            let rows = if cfg.swa[il] { swa_cap } else { global_cap };
            kc.push(be.alloc(rows * kv_w_row * 2).ok()?);
            vc.push(be.alloc(rows * kv_v_row * 2).ok()?);
            kv_row_k.push(kv_w_row * 2);
            kv_row_v.push(kv_v_row * 2);
        }
        let put_w = |w: &[f32]| -> Option<Buf> {
            let b = be.alloc(4 * w.len()).ok()?;
            be.put(w, &b, 0).ok()?;
            Some(b)
        };
        // Upload weights flush once after the loop (be.sync below), so allocate and copy first.
        let mut attn_norm = Vec::new(); let mut q_norm = Vec::new(); let mut k_norm = Vec::new();
        let mut post_attn_norm = Vec::new(); let mut ffn_norm = Vec::new(); let mut post_ffw_norm = Vec::new();
        for l in &m.layers {
            attn_norm.push(put_w(&l.attn_norm)?);
            q_norm.push(put_w(&l.q_norm)?);
            k_norm.push(put_w(&l.k_norm)?);
            post_attn_norm.push(put_w(&l.post_attn_norm)?);
            ffn_norm.push(put_w(&l.ffn_norm)?);
            post_ffw_norm.push(put_w(&l.post_ffw_norm)?);
        }
        let out_norm_w = put_w(&m.out_norm)?;
        be.sync().ok()?;
        let k0 = kv_row_k[0];
        let v0 = kv_row_v[0];
        let win_rows = cfg.window.max(1);
        Some(Self {
            swa_base: 0, swa_cap, global_cap, kv_row_k, kv_row_v, max_nt,
            kc, vc,
            x: be.alloc(4 * max_nt * n).ok()?, nrm: be.alloc(4 * max_nt * n).ok()?,
            q: be.alloc(4 * max_nt * qw).ok()?, qn: be.alloc(4 * max_nt * qw).ok()?,
            k: be.alloc(4 * max_nt * kvw).ok()?, kn: be.alloc(4 * max_nt * kvw).ok()?,
            v: be.alloc(4 * max_nt * kvw).ok()?, gate: be.alloc(4 * max_nt * qw).ok()?,
            att: be.alloc(4 * max_nt * qw).ok()?, ao: be.alloc(4 * max_nt * n).ok()?, tmp: be.alloc(4 * max_nt * n).ok()?,
            fnrm: be.alloc(4 * max_nt * n).ok()?, fg: be.alloc(4 * max_nt * ffn).ok()?, fu: be.alloc(4 * max_nt * ffn).ok()?,
            fd: be.alloc(4 * max_nt * n).ok()?, h: be.alloc(4 * max_nt * n).ok()?,
            logits: be.alloc(4 * TMAX * cfg.n_vocab).ok()?,
            part: be.alloc(4 * max_nt.min(TMAX) * cfg.n_head * ATT_SPLITS * (hd + 2)).ok()?,
            step: be.alloc(4 * 2 * max_nt).ok()?, step_swa: be.alloc(4 * 2 * max_nt).ok()?, xq: be.alloc(2 * max_nt * n * 2).ok()?,
            scratch_k: be.alloc(win_rows * k0).ok()?, scratch_v: be.alloc(win_rows * v0).ok()?,
            out_norm_w, cap: { let sz = 4 * max_nt * 16 * n; Some((sz, be.alloc(sz).ok()?)) }, attn_norm, q_norm, k_norm, post_attn_norm, ffn_norm, post_ffw_norm,
        })
    }

    pub fn swa_base(&self) -> usize { self.swa_base }

    /// Reset only the SWA window anchor so a branch rewind can replay prefix tokens into the same buffers.
    pub fn reset_window(&mut self) { self.swa_base = 0; }

    fn gemv(be: &dyn Backend, w: &crate::backend::GpuTensor, x: u64, y: u64, nt: usize, cols: usize, rows: usize) -> anyhow::Result<()> {
        if nt <= TMAX { be.gemvn(w, x, cols, y, rows, nt) } else { be.gemm_dense(w, nt, x, cols, y, rows, 0) }
    }
    fn gemv_xq(be: &dyn Backend, w: &crate::backend::GpuTensor, x: u64, xq: u64, y: u64, nt: usize, cols: usize, rows: usize) -> anyhow::Result<()> {
        if nt <= TMAX { be.gemvq(w, x, cols, xq, y, rows, nt) } else { be.gemm_dense(w, nt, x, cols, y, rows, 0) }
    }

    pub fn forward(&mut self, be: &dyn Backend, d: &Dev, m: &MuseModel, seq: &[(u32, Option<&[f32]>)], p0: usize, want_last: bool, all_logits: bool) -> Option<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let cfg = &m.cfg;
        // Logits staging holds TMAX rows; wide all-logits requests are never issued by DFlash verify (blocks < TMAX).
        if seq.is_empty() || p0 + seq.len() > self.global_cap || (all_logits && seq.len() > TMAX) { return None; }
        let nt = seq.len();
        if nt > self.max_nt {
            let mut all_log = Vec::new();
            let mut all_cap = Vec::new();
            let len = nt;
            let mut off = 0usize;
            while off < len {
                let end = (off + self.max_nt).min(len);
                let last_chunk = end == len;
                let (lg, cp) = self.forward(be, d, m, &seq[off..end], p0 + off, want_last && last_chunk, all_logits && last_chunk)?;
                if all_logits { all_log.extend(lg); } else if last_chunk { all_log = lg; }
                all_cap.extend(cp);
                off = end;
            }
            return Some((all_log, all_cap));
        }

        // Reconcile SWA window base with incoming absolute position (fresh reset or window slide).
        // A backward jump before swa_base would read rows compaction already dropped: let CPU replay rebuild.
        if p0 == 0 {
            self.swa_base = 0;
        } else if p0 < self.swa_base {
            return None;
        }
        let mut loc0 = p0 - self.swa_base;
        if loc0 + nt > self.swa_cap {
            let new_base = p0.saturating_sub(cfg.window);
            let drop_rows = new_base.saturating_sub(self.swa_base).min(loc0);
            let keep_rows = loc0 - drop_rows;
            for il in 0..cfg.n_layer {
                if !cfg.swa[il] { continue; }
                if keep_rows > 0 {
                    let (rk, rv) = (self.kv_row_k[il], self.kv_row_v[il]);
                    be.dtod(&self.kc[il], drop_rows * rk, &self.scratch_k, 0, keep_rows * rk).ok()?;
                    be.dtod(&self.scratch_k, 0, &self.kc[il], 0, keep_rows * rk).ok()?;
                    be.dtod(&self.vc[il], drop_rows * rv, &self.scratch_v, 0, keep_rows * rv).ok()?;
                    be.dtod(&self.scratch_v, 0, &self.vc[il], 0, keep_rows * rv).ok()?;
                }
            }
            self.swa_base = new_base;
            loc0 = p0 - self.swa_base;
        }

        let (n, nh, nkv, hd) = (cfg.n_embd, cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let (qw, kvw) = (nh * hd, nkv * hd);
        let eps = cfg.eps;
        let post_eps = cfg.post_eps;
        let base = cfg.rope_base;
        let cap_layers: Vec<usize> = (0..cfg.n_layer).filter(|il| m.capture_layers.contains(il)).collect();
        let have_cap = !cap_layers.is_empty() && self.cap.as_ref().map(|(sz, _)| 4 * nt * cap_layers.len() * n <= *sz).unwrap_or(false);
        if !cap_layers.is_empty() && !have_cap { return None; }
        let cap_count = if have_cap { cap_layers.len() } else { 0 };

        let mut x0 = vec![0f32; nt * n];
        let mut raw = vec![0f32; n];
        for (t, (id, emb)) in seq.iter().enumerate() {
            if let Some(e) = emb { raw.copy_from_slice(e); } else { m.embed_tok(*id, &mut raw); }
            // Raw token embeddings must pass through the target's embedding RMS norm before layer 0.
            rms_norm(&raw, eps, &mut x0[t * n..(t + 1) * n]);
        }
        let mut steps = vec![0i32; 2 * nt];
        let mut steps_swa = vec![0i32; 2 * nt];
        for t in 0..nt {
            steps[2 * t] = (p0 + t) as i32;
            steps_swa[2 * t] = (loc0 + t) as i32;
        }
        macro_rules! gt {
            ($e:expr) => { match $e { Ok(v) => v, Err(e) => { eprintln!("[muse-gpu-kv] op failed at gpu_kv.rs:{}: {e:#}", line!()); return None; } } };
        }
        macro_rules! gt_gpu {
            ($m:expr) => { match d.local_id(&$m) { Some(s) => d.tensor(s), None => return None } };
        }
        gt!(be.put(&x0, &self.x, 0));
        gt!(be.put(&steps, &self.step, 0));
        gt!(be.put(&steps_swa, &self.step_swa, 0));

        let mut cap_slot = 0usize;
        for il in 0..cfg.n_layer {
            let l = &m.layers[il];
            let swa = cfg.swa[il];
            let st_buf = if swa { self.step_swa.addr() } else { self.step.addr() };
            gt!(be.rms_norm(self.x.addr(), n, self.attn_norm[il].addr(), self.nrm.addr(), n, n, nt, eps));
            if nt <= TMAX { gt!(be.quant_xq(self.nrm.addr(), n, n, nt, self.xq.addr())); }
            Self::gemv_xq(be, gt_gpu!(l.wq), self.nrm.addr(), self.xq.addr(), self.q.addr(), nt, n, qw).ok()?;
            Self::gemv_xq(be, gt_gpu!(l.wk), self.nrm.addr(), self.xq.addr(), self.k.addr(), nt, n, kvw).ok()?;
            Self::gemv_xq(be, gt_gpu!(l.wv), self.nrm.addr(), self.xq.addr(), self.v.addr(), nt, n, kvw).ok()?;
            Self::gemv_xq(be, gt_gpu!(l.wgate), self.nrm.addr(), self.xq.addr(), self.gate.addr(), nt, n, qw).ok()?;
            gt!(be.rms_norm(self.q.addr(), hd, self.q_norm[il].addr(), self.qn.addr(), hd, hd, nh * nt, eps));
            gt!(be.rms_norm(self.k.addr(), hd, self.k_norm[il].addr(), self.kn.addr(), hd, hd, nkv * nt, eps));
            if cfg.rope[il] {
                // RoPE phase must use absolute token positions (self.step), never compacted local row indices.
                gt!(be.rope_adjacent(self.qn.addr(), self.step.addr(), nt * nh, nh, hd, base));
                gt!(be.rope_adjacent(self.kn.addr(), self.step.addr(), nt * nkv, nkv, hd, base));
            }
            gt!(be.kv_store(self.kn.addr(), self.v.addr(), self.kc[il].addr(), self.vc[il].addr(), kvw, nt, st_buf, hd));
            let win = if swa { cfg.window } else { 0 };
            if nt >= 16 {
                // Batched prefill / wide verify: attention kernel over GPU KV rows up to local start + row.
                gt!(be.attn_prefill_m(self.qn.addr(), self.kc[il].addr(), self.vc[il].addr(), 0, self.att.addr(), st_buf,
                    nt, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), 0, 0, 0, win));
            } else {
                gt!(be.attn_decode_gq(self.qn.addr(), self.kc[il].addr(), self.vc[il].addr(), 0, self.att.addr(), self.part.addr(),
                    st_buf, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), att_gqa_min(), nt, 0, win));
            }
            gt!(be.sigmoid_mul(self.att.addr(), self.gate.addr(), nt * qw));
            gt!(Self::gemv(be, gt_gpu!(l.wo), self.att.addr(), self.ao.addr(), nt, qw, n));
            gt!(be.rms_norm(self.ao.addr(), n, self.post_attn_norm[il].addr(), self.tmp.addr(), n, n, nt, post_eps));
            gt!(be.add(self.x.addr(), self.tmp.addr(), nt * n));
            gt!(be.rms_norm(self.x.addr(), n, self.ffn_norm[il].addr(), self.fnrm.addr(), n, n, nt, eps));
            if nt <= TMAX { gt!(be.quant_xq(self.fnrm.addr(), n, n, nt, self.xq.addr())); }
            gt!(Self::gemv_xq(be, gt_gpu!(l.ffn_gate), self.fnrm.addr(), self.xq.addr(), self.fg.addr(), nt, n, cfg.n_ff));
            gt!(Self::gemv_xq(be, gt_gpu!(l.ffn_up), self.fnrm.addr(), self.xq.addr(), self.fu.addr(), nt, n, cfg.n_ff));
            gt!(be.swiglu(self.fg.addr(), self.fu.addr(), nt * cfg.n_ff));
            gt!(Self::gemv(be, gt_gpu!(l.ffn_down), self.fg.addr(), self.fd.addr(), nt, cfg.n_ff, n));
            gt!(be.rms_norm(self.fd.addr(), n, self.post_ffw_norm[il].addr(), self.tmp.addr(), n, n, nt, post_eps));
            gt!(be.add(self.x.addr(), self.tmp.addr(), nt * n));
            if m.capture_layers.contains(&il) {
                if let Some((_, cb)) = &self.cap {
                    if cap_slot < cap_count { gt!(be.dtod(&self.x, 0, cb, cap_slot * 4 * n * nt, 4 * n * nt)); }
                }
                cap_slot += 1;
            }
        }

        // Queue lm_head before any readback so outputs travel in one command-buffer submit + fence.
        let log_rows = if all_logits { nt } else if want_last { 1 } else { 0 };
        if log_rows > 0 {
            let src = if all_logits { self.x.addr() } else { self.x.addr() + 4 * ((nt - 1) * n) as u64 };
            gt!(be.rms_norm(src, n, self.out_norm_w.addr(), self.h.addr(), n, n, log_rows, eps));
            gt!(Self::gemv(be, gt_gpu!(m.out_w), self.h.addr(), self.logits.addr(), log_rows, n, cfg.n_vocab));
        }
        let cap_bytes = if have_cap { cap_count * nt * n * 4 } else { 0 };
        let cap_off_floats = log_rows * cfg.n_vocab;
        let logits_buf_bytes = 4 * TMAX * cfg.n_vocab;
        let use_tail = cap_count > 0 && log_rows * cfg.n_vocab * 4 + cap_bytes <= logits_buf_bytes;
        if use_tail {
            if let Some((_, cb)) = &self.cap {
                gt!(be.dtod(cb, 0, &self.logits, 4 * cap_off_floats, cap_bytes));
            }
        }

        let mut logits_out = Vec::new();
        let mut captured: Vec<Vec<f32>> = Vec::new();
        if use_tail {
            let flat = gt!(be.get(&self.logits, 0, cap_off_floats + cap_count * nt * n));
            let tail = &flat[cap_off_floats..];
            captured = vec![Vec::with_capacity(cap_count * n); nt];
            for s_i in 0..cap_count {
                for t in 0..nt { captured[t].extend_from_slice(&tail[(s_i * nt + t) * n..(s_i * nt + t + 1) * n]); }
            }
            if log_rows > 0 { logits_out = softcap_rows(flat[..cap_off_floats].to_vec(), log_rows, cfg.n_vocab, cfg.logit_scale, cfg.softcap); }
        } else {
            if log_rows > 0 {
                let raw = gt!(be.get(&self.logits, 0, log_rows * cfg.n_vocab));
                logits_out = softcap_rows(raw, log_rows, cfg.n_vocab, cfg.logit_scale, cfg.softcap);
            } else {
                gt!(be.sync());
            }
            if cap_count > 0 {
                if let Some((_, cb)) = &self.cap {
                    let flat = gt!(be.get(cb, 0, cap_count * nt * n));
                    captured = vec![Vec::with_capacity(cap_count * n); nt];
                    for s_i in 0..cap_count {
                        for t in 0..nt { captured[t].extend_from_slice(&flat[(s_i * nt + t) * n..(s_i * nt + t + 1) * n]); }
                    }
                }
            }
        }
        Some((logits_out, captured))
    }
}

fn softcap_rows(raw: Vec<f32>, rows: usize, nv: usize, scale: f32, cap: f32) -> Vec<Vec<f32>> {
    raw.par_chunks(nv).take(rows).map(|row| row.iter().map(|&x| if cap > 0.0 { cap * ((x * scale / cap).tanh()) } else { x * scale }).collect()).collect()
}

/// Construct GPU state for a model when running on the single-GPU Vulkan `deepseek::mat` backend.
pub(crate) fn open_for_model(m: &MuseModel) -> Option<MuseGpu> {
    if std::env::var("STRATA_MUSE_NO_GPU_KV").ok().as_deref() == Some("1") { return None; }
    let d = crate::deepseek::mat::dev::get()?;
    let guard = d.lock().unwrap();
    if guard.backend_count() != 1 || guard.backend0().name() != "vulkan" { return None; }
    let global_cap = std::env::var("STRATA_MUSE_GPU_MAX_CTX").ok().and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| m.cfg.n_ctx.clamp(4096, 131072));
    let max_nt = 512usize;
    let gpu = MuseGpu::new(&guard, m, global_cap, max_nt)?;
    drop(guard);
    Some(gpu)
}
