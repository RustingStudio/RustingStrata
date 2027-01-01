//! Gated DeltaNet layers.

use super::*;
use crate::backend::GpuTensor;

impl Dev {
    /// A Gated DeltaNet scan of `nt` tokens on the GPU (`conv_seq`, `l2_norm`, `deltanet` with raw gates): `qkv`
    /// [nt][ch] before the conv, `beta`/`alpha` [nt][nv] raw; the conv state `conv` and the state `s` are read and
    /// written back. Returns o [nt][nv * dv] (scaled, before the norm).
    pub fn gdn_scan(&self, qkv: &[f32], beta: &[f32], alpha: &[f32], w: &[f32], dtb: &[f32], a: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, dv: usize, eps: f32) -> Option<Vec<f32>> {
        let be = &self.parts.first()?.be;
        let (nv, nt) = (dtb.len(), beta.len() / dtb.len());
        let (ch, kw) = (qkv.len() / nt, w.len() / (qkv.len() / nt));
        let f = |v: &[f32]| 4 * v.len();
        let (b, o) = sections(&self.parts[0], &[f(s), f(qkv), f(qkv), f(beta), f(alpha), f(conv), f(w), f(dtb), f(a), 4 * nt * nv * dv])?;
        for (i, v) in [&*s, qkv, &[][..], beta, alpha, &*conv, w, dtb, a].into_iter().enumerate() {
            if !v.is_empty() { be.put(v, &b, o[i] / 4).ok()?; }
        }
        let at = |i: usize| b.addr() + o[i] as u64;
        be.conv_seq(at(1), at(5), at(6), at(2), ch, kw, nt, 0, 0).ok()?;
        be.l2_norm(at(2), dk, 2 * nk, ch, nt * 2 * nk, eps).ok()?;
        be.deltanet(at(2), at(0), at(3), at(4), at(7), at(8), at(9), nk, nv, true, dk, dv, 1.0 / (dk as f32).sqrt(), nt, ch, 0, 0).ok()?;
        trip();
        s.copy_from_slice(&be.get::<f32>(&b, o[0] / 4, s.len()).ok()?);
        trip();
        conv.copy_from_slice(&be.get::<f32>(&b, o[5] / 4, conv.len()).ok()?);
        trip();
        be.get(&b, o[9] / 4, nt * nv * dv).ok()
    }
    /// A whole Gated DeltaNet layer of a prompt chunk on the first GPU: `ms` = [qkv, z, beta, alpha, out] on the
    /// token rows `x`, the scan as `gdn_scan`, then o = rms_norm(o) * `norm` * sigmoid(z) per head of `dv` (fold
    /// any constant gate factor into `norm`) and the out projection. Reads and writes back `conv` and `s`.
    /// `conv` and `s` stay on the card under `key`: `fresh` uploads them first, `back` reads them back after.
    /// Returns [nt][out rows]. None when a matrix is on another GPU or a kernel is missing, or (a few tokens) a
    /// matrix is staged.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_prompt(&mut self, key: usize, fresh: bool, back: bool, ms: &[Mat; 5], x: &[f32], w: &[f32], dtb: &[f32], a: &[f32], norm: &[f32], conv: &mut [f32], s: &mut [f32], nk: usize, dk: usize, eps: f32) -> Option<Vec<f32>> {
        if ms.iter().any(|m| self.part_of(m) != Some(0)) { return None; }
        let (nt, nv, dv) = (x.len() / ms[0].cols, dtb.len(), norm.len());
        if nt <= 4 && ms.iter().any(|m| m.gpu == Some(STAGED)) { return None; }
        // [s | conv] and the same again for the state after the first token of a call (`gdn_rollback`)
        let sb = 4 * (s.len() + conv.len());
        if fresh || self.gdn.get(&key).is_none_or(|b| b.len() < 2 * sb) {
            self.gdn.remove(&key);
            let b = match self.parts[0].be.alloc(2 * sb) {
                Ok(b) => b,
                Err(_) => { self.release(0, 2 * sb); self.parts[0].be.alloc(2 * sb).ok()? }
            };
            self.parts[0].be.put(s, &b, 0).ok()?;
            self.parts[0].be.put(conv, &b, s.len()).ok()?;
            self.gdn.insert(key, b);
        }
        let be = &self.parts[0].be;
        let sbuf = &self.gdn[&key];
        let (s_at, conv_at) = (sbuf.addr(), sbuf.addr() + 4 * s.len() as u64);
        let (snap, nsnap) = if nt <= 4 { (sbuf.addr() + sb as u64, 1) } else { (0, 0) };
        let ch = ms[0].rows;
        let f = |v: &[f32]| 4 * v.len();
        // staged weights go up once for this call
        let owned: Vec<Option<GpuTensor>> = ms.iter().map(|m| match m.gpu? {
            STAGED => {
                let b = be.alloc(m.data.len()).ok()?;
                be.htod(m.data, &b, 0).ok()?;
                Some(Some(GpuTensor::new(m.ty, m.rows, m.cols, b).with_scale(m.scale).with_adapter(crate::deepseek::mat::lora::on_gpu(m.data, 0))))
            }
            _ => Some(None),
        }).collect::<Option<_>>()?;
        let wt = |i: usize| owned[i].as_ref().unwrap_or_else(|| self.tensor(ms[i].gpu.unwrap()));
        let sz = [f(x), 0, 0, f(w), f(dtb), f(a), f(norm), 4 * nt * ch, 4 * nt * ch, 4 * nt * nv * dv, 4 * nt * nv, 4 * nt * nv, 4 * nt * nv * dv, 4 * nt * ms[4].rows];
        let (b, o) = sections(&self.parts[0], &sz)?;
        for (i, v) in [x, &[][..], &[][..], w, dtb, a, norm].into_iter().enumerate() { if !v.is_empty() { be.put(v, &b, o[i] / 4).ok()?; } }
        let at = |i: usize| match i { 1 => s_at, 2 => conv_at, _ => b.addr() + o[i] as u64 };
        let mm = |i: usize, x: u64, y: u64| -> Option<()> {
            let (w, m) = (wt(i), &ms[i]);
            if nt <= 4 { be.gemvn(w, x, m.cols, y, m.rows, nt).ok() } else { be.gemm_dense(w, nt, x, m.cols, y, m.rows, 0).ok() }
        };
        // 7 qkv, 8 conv out, 9 z, 10 beta, 11 alpha, 12 o, 13 out
        for (i, y) in [(0, 7), (1, 9), (2, 10), (3, 11)] { mm(i, at(0), at(y))?; }
        be.conv_seq(at(7), at(2), at(3), at(8), ch, w.len() / ch, nt, snap + 4 * s.len() as u64, nsnap).ok()?;
        be.l2_norm(at(8), dk, 2 * nk, ch, nt * 2 * nk, eps).ok()?;
        be.deltanet(at(8), at(1), at(10), at(11), at(4), at(5), at(12), nk, nv, true, dk, dv, 1.0 / (dk as f32).sqrt(), nt, ch, snap, nsnap).ok()?;
        be.norm_gate_sig(at(12), at(6), at(9), dv, nt * nv, eps, 0).ok()?;
        mm(4, at(12), at(13))?;
        if back {
            trip();
            s.copy_from_slice(&be.get::<f32>(sbuf, 0, s.len()).ok()?);
            trip();
            conv.copy_from_slice(&be.get::<f32>(sbuf, s.len(), conv.len()).ok()?);
        }
        trip();
        let y = be.get(&b, o[13] / 4, nt * ms[4].rows).ok();
        drop(owned);
        y
    }
    /// Back to the state `gdn_prompt` kept after the first token of its last call (of 2 to 4 tokens) under `key`;
    /// `n` is the length of s plus conv.
    pub fn gdn_rollback(&self, key: usize, n: usize) -> bool {
        let (Some(b), Some(p)) = (self.gdn.get(&key), self.parts.first()) else { return false };
        p.be.dtod(b, 4 * n, b, 0, 4 * n).is_ok()
    }
    /// The `conv` and `s` that `gdn_prompt` keeps under `key`; false when it keeps none.
    pub fn gdn_fetch(&self, key: usize, conv: &mut [f32], s: &mut [f32]) -> bool {
        let (Some(b), Some(p)) = (self.gdn.get(&key), self.parts.first()) else { return false };
        trip();
        let (Ok(a), Ok(c)) = (p.be.get::<f32>(b, 0, s.len()), p.be.get::<f32>(b, s.len(), conv.len())) else { return false };
        s.copy_from_slice(&a);
        conv.copy_from_slice(&c);
        true
    }
}
