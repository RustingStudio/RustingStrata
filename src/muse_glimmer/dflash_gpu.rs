//! GPU-resident DFlash drafter: persistent context K/V on GPU and one command buffer per `commit_ctx` or
//! `draft_block` (one readback of logits + selector hidden projection at the end of `draft_block`).
use super::{MuseDFlash, Selector};
use super::super::forward::MuseModel;
use crate::backend::{Backend, Buf, GpuTensor};
use crate::cpu_worker::TMAX;
use crate::deepseek::mat::dev::Dev;
use crate::weights::dot;
use half::f16;

pub(super) struct DFlashGpu {
    max_ctx: usize,
    n: usize, nh: usize, nkv: usize, hd: usize, n_ff: usize, rank: usize, n_voc: usize,
    fc_t: u32, out_t: u32, sel_t: Option<u32>,
    wq_t: Vec<u32>, wk_t: Vec<u32>, wv_t: Vec<u32>, wo_t: Vec<u32>,
    gate_t: Vec<u32>, up_t: Vec<u32>, down_t: Vec<u32>,
    conv_t: Vec<Option<u32>>, fconv_t: Vec<Option<u32>>,
    kc: Vec<Buf>, vc: Vec<Buf>,
    attn_norm: Vec<Buf>, q_norm: Vec<Buf>, k_norm: Vec<Buf>, ffn_norm: Vec<Buf>,
    attn_conv_b: Vec<Option<Buf>>, ffn_conv_b: Vec<Option<Buf>>,
    enc_norm: Buf, out_norm: Buf,
    x: Buf, h: Buf, q_in: Buf, dyn_w: Buf, qs: Buf, ks: Buf, vs: Buf, qn: Buf, kn: Buf, att: Buf, o: Buf, tmp: Buf,
    fg: Buf, fu: Buf, fd: Buf, ws: Buf, feats_buf: Buf, fc_out: Buf, h_draft: Buf, logits: Buf, step: Buf,
    ctx_len: usize,
    // Only replayed if a GPU op fails unexpectedly; stored as f16 in one flat buffer to bound idle memory.
    history_f16: Vec<f16>,
}

fn put_w(be: &dyn Backend, w: &[f32]) -> Option<Buf> {
    let b = be.alloc(4 * w.len()).ok()?;
    be.put(w, &b, 0).ok()?;
    Some(b)
}


impl DFlashGpu {
    pub fn new(d: &crate::deepseek::mat::dev::Dev, dflash: &MuseDFlash, target: &MuseModel) -> Option<Self> {
        let be = d.backend0();
        if crate::cuda::kv_k_mode() != 0 || crate::cuda::kv_v_mode() != 0 || be.name() != "vulkan" || d.backend_count() != 1 {
            eprintln!("[muse-gpu-drafter] unavailable: requires single-GPU Vulkan with f16 KV cache");
            return None;
        }
        let (n, nh, nkv, hd) = (dflash.n_embd, dflash.n_head, dflash.n_head_kv, dflash.head_dim);
        let kvw = nkv * hd;
        let n_ff = dflash.layers.first()?.gate.rows;
        let rank = dflash.selector.as_ref().map(|s| s.rank).unwrap_or(0);
        let n_voc = target.cfg.n_vocab;
        // Generation never runs past target n_ctx, so drafter context stays within max_ctx.
        let max_ctx = target.cfg.n_ctx.clamp(2048, 4096);
        let max_b = TMAX;
        let alloc = |bytes: usize| be.alloc(bytes).ok();
        let b4 = |rows: usize, cols: usize| alloc(4 * rows * cols);

        let fc_t = d.local_id(&dflash.fc)?;
        let out_t = d.local_id(target.lm_head_mat())?;
        let sel_t = match &dflash.selector { Some(s) => Some(d.local_id(&s.hidden)?), None => None };

        let mut kc = Vec::new();
        let mut vc = Vec::new();
        let mut attn_norm = Vec::new();
        let mut q_norm = Vec::new();
        let mut k_norm = Vec::new();
        let mut ffn_norm = Vec::new();
        let mut attn_conv_b = Vec::new();
        let mut ffn_conv_b = Vec::new();
        let mut wq_t = Vec::new();
        let mut wk_t = Vec::new();
        let mut wv_t = Vec::new();
        let mut wo_t = Vec::new();
        let mut gate_t = Vec::new();
        let mut up_t = Vec::new();
        let mut down_t = Vec::new();
        let mut conv_t = Vec::new();
        let mut fconv_t = Vec::new();
        for l in &dflash.layers {
            kc.push(alloc(max_ctx * kvw * 2)?);
            vc.push(alloc(max_ctx * kvw * 2)?);
            attn_norm.push(put_w(be, &l.attn_norm)?);
            q_norm.push(put_w(be, &l.q_norm)?);
            k_norm.push(put_w(be, &l.k_norm)?);
            ffn_norm.push(put_w(be, &l.ffn_norm)?);
            attn_conv_b.push(l.attn_conv.as_ref().and_then(|cv| put_w(be, &cv.base)));
            ffn_conv_b.push(l.ffn_conv.as_ref().and_then(|cv| put_w(be, &cv.base)));
            wq_t.push(d.local_id(&l.wq)?);
            wk_t.push(d.local_id(&l.wk)?);
            wv_t.push(d.local_id(&l.wv)?);
            wo_t.push(d.local_id(&l.wo)?);
            gate_t.push(d.local_id(&l.gate)?);
            up_t.push(d.local_id(&l.up)?);
            down_t.push(d.local_id(&l.down)?);
            conv_t.push(match &l.attn_conv { Some(cv) => Some(d.local_id(&cv.proj)?), None => None });
            fconv_t.push(match &l.ffn_conv { Some(cv) => Some(d.local_id(&cv.proj)?), None => None });
        }
        let enc_norm = put_w(be, &dflash.enc_norm)?;
        let out_norm = put_w(be, &dflash.out_norm)?;
        be.sync().ok()?;

        Some(Self {
            max_ctx, n, nh, nkv, hd, n_ff, rank, n_voc,
            fc_t, out_t, sel_t, wq_t, wk_t, wv_t, wo_t, gate_t, up_t, down_t, conv_t, fconv_t,
            kc, vc, attn_norm, q_norm, k_norm, ffn_norm, attn_conv_b, ffn_conv_b,
            enc_norm, out_norm,
            x: b4(max_b, n)?, h: b4(max_b, n)?, q_in: b4(max_b, n)?,
            dyn_w: alloc(4 * max_b * 2 * dflash.conv_k * (n / dflash.conv_gs))?,
            qs: b4(max_b, nh * hd)?, ks: b4(max_b, kvw)?, vs: b4(max_b, kvw)?,
            qn: b4(max_b, nh * hd)?, kn: b4(max_b, kvw)?, att: b4(max_b, nh * hd)?, o: b4(max_b, n)?, tmp: b4(max_b, n)?,
            fg: b4(max_b, n_ff)?, fu: b4(max_b, n_ff)?, fd: b4(max_b, n)?,
            ws: alloc(4 * max_b * nh * (max_ctx + TMAX))?,
            feats_buf: b4(max_b, dflash.fc.cols)?, fc_out: b4(max_b, n)?, h_draft: b4(max_b, n)?,
            logits: alloc(4 * (max_b * n_voc + max_b * rank.max(1) + 64))?, step: alloc(4 * 2 * max_b)?,
            ctx_len: 0, history_f16: Vec::new(),
        })
    }

    pub fn reset(&mut self) { self.ctx_len = 0; self.history_f16.clear(); }

    fn gemv_gt(be: &dyn Backend, gt: &GpuTensor, x: u64, y: u64, nt: usize) -> anyhow::Result<()> {
        if nt <= TMAX { be.gemvn(gt, x, gt.cols, y, gt.rows, nt) } else { be.gemm_dense(gt, nt, x, gt.cols, y, gt.rows, 0) }
    }

    /// Returns `false` without advancing `ctx_len` or CPU state if any GPU operation fails, so the caller
    /// can fall back via `replay_cpu`.
    pub fn commit_ctx(&mut self, be: &dyn Backend, d: &Dev, dflash: &MuseDFlash, feats: &[Vec<f32>]) -> bool {
        if feats.is_empty() { return true; }
        // Guard against out-of-bounds K/V writes once context exceeds drafter GPU cache capacity.
        if self.ctx_len + feats.len() > self.max_ctx { return false; }
        if self.commit_ctx_gpu(be, d, dflash, feats).is_err() { return false; }
        self.ctx_len += feats.len();
        self.history_f16.extend(feats.iter().flat_map(|f| f.iter().map(|&x| f16::from_f32(x))));
        true
    }

    fn commit_ctx_gpu(&self, be: &dyn Backend, d: &Dev, dflash: &MuseDFlash, feats: &[Vec<f32>]) -> anyhow::Result<()> {
        let (n, kvw, hd) = (self.n, self.nkv * self.hd, self.hd);
        let fc_cols = dflash.fc.cols;
        for (base_t, chunk) in feats.chunks(TMAX).enumerate() {
            let off_t = base_t * TMAX;
            let nt = chunk.len();
            let mut flat = Vec::with_capacity(nt * fc_cols);
            for f in chunk { anyhow::ensure!(f.len() == fc_cols, "feature width mismatch"); flat.extend_from_slice(f); }
            be.put(&flat, &self.feats_buf, 0)?;
            let steps: Vec<i32> = (0..nt).map(|t| (self.ctx_len + off_t + t) as i32).collect();
            be.put(&steps, &self.step, 0)?;
            Self::gemv_gt(be, d.tensor(self.fc_t), self.feats_buf.addr(), self.fc_out.addr(), nt)?;
            be.rms_norm(self.fc_out.addr(), n, self.enc_norm.addr(), self.x.addr(), n, n, nt, dflash.eps)?;
            for il in 0..dflash.layers.len() {
                Self::gemv_gt(be, d.tensor(self.wk_t[il]), self.x.addr(), self.ks.addr(), nt)?;
                Self::gemv_gt(be, d.tensor(self.wv_t[il]), self.x.addr(), self.vs.addr(), nt)?;
                be.rms_norm(self.ks.addr(), hd, self.k_norm[il].addr(), self.kn.addr(), hd, hd, nt * self.nkv, dflash.eps)?;
                be.rope_neox(self.kn.addr(), hd, nt * self.nkv, self.nkv, hd, self.step.addr(), dflash.rope_base)?;
                be.kv_store(self.kn.addr(), self.vs.addr(), self.kc[il].addr(), self.vc[il].addr(), kvw, nt, self.step.addr(), hd)?;
            }
        }
        be.sync()?;
        Ok(())
    }

    pub fn draft_block(&self, be: &dyn Backend, d: &Dev, target: &MuseModel, dflash: &MuseDFlash, anchor: u32, k_eff: usize) -> Option<Vec<u32>> {
        let k_eff = k_eff.min(dflash.block_size.saturating_sub(1));
        if k_eff == 0 { return Some(Vec::new()); }
        let b_len = k_eff + 1;
        if b_len > TMAX || self.ctx_len + b_len > self.max_ctx { return None; }
        let (n, nh, nkv, hd, kvw, n_ff) = (self.n, self.nh, self.nkv, self.hd, self.nkv * self.hd, self.n_ff);
        let start = self.ctx_len;

        let mut x0 = vec![0f32; b_len * n];
        target.embed_tok(anchor, &mut x0[..n]);
        let mut mask_emb = vec![0f32; n];
        target.embed_tok(dflash.mask_token_id, &mut mask_emb);
        for t in 1..b_len { x0[t * n..(t + 1) * n].copy_from_slice(&mask_emb); }
        // Step buffer holds one position per token row for rope_neox (`step[t]` for t in 0..nt).
        let pos_arr: Vec<i32> = (0..b_len).map(|t| (start + t) as i32).collect();
        be.put(&x0, &self.x, 0).ok()?;
        be.put(&pos_arr, &self.step, 0).ok()?;
        let scale = 1.0 / (hd as f32).sqrt();

        for il in 0..dflash.layers.len() {
            let ne = n;
            be.rms_norm(self.x.addr(), ne, self.attn_norm[il].addr(), self.h.addr(), ne, ne, b_len, dflash.eps).ok()?;
            if let Some(cb) = &self.attn_conv_b[il] {
                if let Some(ct) = self.conv_t[il] {
                    Self::gemv_gt(be, d.tensor(ct), self.h.addr(), self.dyn_w.addr(), b_len).ok()?;
                    be.dflash2_conv(self.h.addr(), self.dyn_w.addr(), cb.addr(), self.q_in.addr(), ne, dflash.conv_gs, dflash.conv_k, b_len, 0).ok()?;
                } else { return None; }
            } else {
                be.dtod(&self.h, 0, &self.q_in, 0, 4 * b_len * ne).ok()?;
            }
            Self::gemv_gt(be, d.tensor(self.wq_t[il]), self.q_in.addr(), self.qs.addr(), b_len).ok()?;
            Self::gemv_gt(be, d.tensor(self.wk_t[il]), self.q_in.addr(), self.ks.addr(), b_len).ok()?;
            Self::gemv_gt(be, d.tensor(self.wv_t[il]), self.q_in.addr(), self.vs.addr(), b_len).ok()?;
            be.rms_norm(self.qs.addr(), hd, self.q_norm[il].addr(), self.qn.addr(), hd, hd, b_len * nh, dflash.eps).ok()?;
            be.rms_norm(self.ks.addr(), hd, self.k_norm[il].addr(), self.kn.addr(), hd, hd, b_len * nkv, dflash.eps).ok()?;
            be.rope_neox(self.qn.addr(), hd, b_len * nh, nh, hd, self.step.addr(), dflash.rope_base).ok()?;
            be.rope_neox(self.kn.addr(), hd, b_len * nkv, nkv, hd, self.step.addr(), dflash.rope_base).ok()?;
            let win = if dflash.swa.get(il).copied().unwrap_or(false) { dflash.swa_window.max(1) } else { 0 };
            be.attn_dflash_block(self.qn.addr(), self.kc[il].addr(), self.vc[il].addr(), self.kn.addr(), self.vs.addr(), self.att.addr(),
                b_len, nh, nkv, hd, start, kvw, win, self.ws.addr(), self.max_ctx + TMAX, scale).ok()?;
            Self::gemv_gt(be, d.tensor(self.wo_t[il]), self.att.addr(), self.o.addr(), b_len).ok()?;
            if let Some(cb) = &self.attn_conv_b[il] {
                be.dflash2_conv(self.o.addr(), self.dyn_w.addr(), cb.addr(), self.tmp.addr(), ne, dflash.conv_gs, dflash.conv_k, b_len, 1).ok()?;
                be.add(self.x.addr(), self.tmp.addr(), b_len * ne).ok()?;
            } else {
                be.add(self.x.addr(), self.o.addr(), b_len * ne).ok()?;
            }

            be.rms_norm(self.x.addr(), ne, self.ffn_norm[il].addr(), self.h.addr(), ne, ne, b_len, dflash.eps).ok()?;
            if let Some(cb) = &self.ffn_conv_b[il] {
                if let Some(ct) = self.fconv_t[il] {
                    Self::gemv_gt(be, d.tensor(ct), self.h.addr(), self.dyn_w.addr(), b_len).ok()?;
                    be.dflash2_conv(self.h.addr(), self.dyn_w.addr(), cb.addr(), self.q_in.addr(), ne, dflash.conv_gs, dflash.conv_k, b_len, 0).ok()?;
                } else { return None; }
            } else {
                be.dtod(&self.h, 0, &self.q_in, 0, 4 * b_len * ne).ok()?;
            }
            Self::gemv_gt(be, d.tensor(self.gate_t[il]), self.q_in.addr(), self.fg.addr(), b_len).ok()?;
            Self::gemv_gt(be, d.tensor(self.up_t[il]), self.q_in.addr(), self.fu.addr(), b_len).ok()?;
            be.swiglu(self.fg.addr(), self.fu.addr(), b_len * n_ff).ok()?;
            Self::gemv_gt(be, d.tensor(self.down_t[il]), self.fg.addr(), self.fd.addr(), b_len).ok()?;
            if let Some(cb) = &self.ffn_conv_b[il] {
                be.dflash2_conv(self.fd.addr(), self.dyn_w.addr(), cb.addr(), self.tmp.addr(), ne, dflash.conv_gs, dflash.conv_k, b_len, 1).ok()?;
                be.add(self.x.addr(), self.tmp.addr(), b_len * ne).ok()?;
            } else {
                be.add(self.x.addr(), self.fd.addr(), b_len * ne).ok()?;
            }
        }

        be.rms_norm(self.x.addr() + (4 * n) as u64, n, self.out_norm.addr(), self.h_draft.addr(), n, n, k_eff, dflash.eps).ok()?;
        Self::gemv_gt(be, d.tensor(self.out_t), self.h_draft.addr(), self.logits.addr(), k_eff).ok()?;
        let has_sel = self.sel_t.is_some();
        if let Some(st) = self.sel_t {
            let h_off = (k_eff * self.n_voc * 4) as u64;
            Self::gemv_gt(be, d.tensor(st), self.h_draft.addr(), self.logits.addr() + h_off, k_eff).ok()?;
        }
        let n_read = k_eff * self.n_voc + if has_sel { k_eff * self.rank } else { 0 };
        let raw = be.get(&self.logits, 0, n_read).ok()?;
        Some(select_tokens(dflash.selector.as_ref(), &raw, self.n_voc, self.rank, anchor, k_eff))
    }

    /// Replays prior GPU-committed features plus `extra` onto clean CPU drafter state. Used once when GPU
    /// commit or draft fails; CPU state is reset first so nothing is applied twice.
    pub(super) fn replay_cpu(&self, dflash: &mut MuseDFlash, extra: &[Vec<f32>]) {
        let cols = dflash.fc.cols;
        let mut feats: Vec<Vec<f32>> = Vec::new();
        if cols > 0 {
            for row in self.history_f16.chunks_exact(cols) { feats.push(row.iter().map(|v| v.to_f32()).collect()); }
        }
        feats.extend(extra.iter().cloned());
        dflash.rebuild_cpu(&feats);
    }
}

fn top_k_rows(row: &[f32], k: usize) -> Vec<(usize, f32)> {
    if k == 0 { return Vec::new(); }
    let mut best: Vec<(usize, f32)> = Vec::with_capacity(k);
    for (i, &v) in row.iter().enumerate() {
        if best.len() < k {
            best.push((i, v));
            if best.len() == k { best.sort_by(|a, b| b.1.total_cmp(&a.1)); }
        } else if v.total_cmp(&best[k - 1].1).is_gt() {
            best[k - 1] = (i, v);
            let mut j = k - 1;
            while j > 0 && best[j].1.total_cmp(&best[j - 1].1).is_gt() { best.swap(j, j - 1); j -= 1; }
        }
    }
    best
}

fn select_tokens(sel: Option<&Selector>, raw: &[f32], n_voc: usize, rank: usize, anchor: u32, k_eff: usize) -> Vec<u32> {
    if let Some(sel) = sel {
        let k_top = sel.top_k.min(n_voc).max(1);
        let cands: Vec<Vec<(usize, f32)>> = (0..k_eff).map(|p| top_k_rows(&raw[p * n_voc..(p + 1) * n_voc], k_top)).collect();
        let mut pred = anchor;
        let mut out_toks = Vec::with_capacity(k_eff);
        let mut pred_vec = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut q_vec = vec![0.0f32; rank];
        for (pos, cands) in cands.iter().enumerate() {
            sel.pred.row_into(pred as usize, &mut pred_vec);
            let hp = &raw[k_eff * n_voc + pos * rank..k_eff * n_voc + (pos + 1) * rank];
            for r in 0..rank { q_vec[r] = pred_vec[r] * hp[r]; }
            let mut best_tok = cands[0].0 as u32;
            let mut best_s = f32::NEG_INFINITY;
            for &(idx, u) in cands {
                sel.succ.row_into(idx, &mut succ_vec);
                let s = u + dot(&q_vec, &succ_vec);
                if s > best_s { best_s = s; best_tok = idx as u32; }
            }
            pred = best_tok;
            out_toks.push(pred);
        }
        out_toks
    } else {
        (0..k_eff).map(|i| crate::ops::argmax(&raw[i * n_voc..(i + 1) * n_voc]) as u32).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::top_k_rows;

    #[test]
    fn top_k_rows_selects_highest_values_in_descending_order() {
        let row: Vec<f32> = (0..200).map(|i| ((i * 37 % 101) as f32) * 0.25).collect();
        let got = top_k_rows(&row, 16);
        assert_eq!(got.len(), 16);
        for w in got.windows(2) {
            assert!(w[0].1 >= w[1].1, "top_k_rows must be sorted descending");
        }
        let mut sorted = row.clone();
        sorted.sort_by(|a, b| b.total_cmp(a));
        for (i, &(_, v)) in got.iter().enumerate() {
            assert!((v - sorted[i]).abs() < 1e-6, "rank {i}: got {v}, want {}", sorted[i]);
        }
        for (idx, v) in &got {
            assert_eq!(row[*idx], *v);
        }
        assert_eq!(top_k_rows(&row, 0), Vec::new());
    }
}
