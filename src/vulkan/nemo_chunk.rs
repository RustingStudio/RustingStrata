//! NemoChonk's prompt chunks in fast mode on cards with cooperative matrices: matrices in tiles of 256 rows, the six projections of a mixer side by side,
//! streams and block outputs in f16, keys chosen in one pass, a blocked scan beside the convolution of the next run. Each stands in for kernels that
//! run where it does not apply. `Backend::set_chunk_kernels` turns them on for a device; only NemoChonk does, so that no other model meets them.
use super::{I8D_ROWS, I8D_W, I8D_X, Vk};
use crate::backend::{Backend, GpuTensor, SAME_W, SAME_X};
use crate::quant::GgmlType;
use std::sync::atomic::Ordering::Relaxed;

/// The kernels of this module: f16 arithmetic and cooperative matrices.
pub(super) const KERNELS: [&str; 30] = [
    "nemo_scores_chunk", "nemo_select_chunk", "nemo_select_chunk_long", "gemm_i8d_256", "gemm_i8d_256_f16", "gemm_i8d_256_relu",
    "gemm_i8d_256_relu_f16", "gemm_i8d_col_256", "gemm_i8d_col_256_f16", "gemm_h_256", "gemm_h_256_f16", "dense_f16_mxfp8", "dense_f16_bf16",
    "dense_f16_f32", "dense_f16_q8_0", "dense_f16_mxfp8_lora", "dense_f16_bf16_lora", "dense_f16_f32_lora", "dense_f16_q8_0_lora", "dense_i8_lora",
    "nemo_streams_i8", "nemo_streams_f16", "nemo_streams_f16_uf32", "nemo_streams_f16_i8", "nemo_read_f16", "quant_i8_f16", "nemo_conv_chunk_f16",
    "attn_sel_cm_chunk", "nemo_gdp_wy_prep_chunk", "nemo_gdp_wy_scan_chunk",
];

/// `gemm_dense`: the weights lie behind those of the matrix before, as with `SAME_X`, whatever x is.
pub const KEEP_W: i32 = 1 << 20;
/// `gemm_dense`: x is, or y becomes, rows of halves (f16), their strides counted in halves. An error where no kernel does it (`Backend::gemm_writes_halves`).
pub const HALF_X: i32 = 1 << 21;
pub const HALF_Y: i32 = 1 << 22;

/// Bytes for the int8 rows of x and for the weights in the buffer of `gemm_tiles` with these kernels: a whole chunk of 16384 rows of 3072, and a mixer's four
/// matrices with its output projection as halves.
const WIDE: (usize, usize) = (48 << 20, 66 << 20);
/// Where the weights there end: int8 with a factor a row, or halves (kind 2).
pub(super) fn tiles_end(kept: &[([u64; 5], usize)]) -> usize {
    kept.last().map_or(0, |(k, at)| at + (k[1] * if k[3] == 2 { 2 * k[2] } else { k[2] + 4 }) as usize)
}

impl Vk {
    /// Whether these kernels are on and the card takes them. They read and write the elements of cooperative matrices where RADV keeps them (`layout_test`).
    /// A kernel the driver refuses is not tried again.
    fn chunk_kernels_ok(&self, kernels: &[(&'static str, &[u32])]) -> bool {
        if !self.0.chunk_kernels.load(Relaxed) || !(self.0.radv && self.0.coop_i8u8 && self.0.ballot && self.0.wg_max >= 512) { return false; }
        kernels.iter().all(|&(name, spec)| {
            let mut st = self.0.st();
            if !st.gemmi_r || st.refused.contains(&name) || !self.lanes32_fit(name, spec) { return false; }
            let Err(e) = self.0.pipeline(&mut st, name, spec) else { return true };
            if st.refused.is_empty() { crate::say!("warning: vulkan: the driver refuses {name} ({e:#}); prompts are read with slower kernels"); }
            st.refused.push(name);
            false
        })
    }

    /// Bytes for the int8 rows of x and for the weights in the buffer of `gemm_tiles`, as it was made or would be now.
    pub(super) fn tile_bytes(&self) -> (usize, usize) {
        let wide = match self.8.get() { Some((b, _)) => b.len() >= WIDE.0 + 4 * I8D_ROWS + WIDE.1, None => self.i8_256_ok(256, false) };
        if wide { WIDE } else { (I8D_X, I8D_W) }
    }

    /// `nemo_select` of a chunk in portions whose scores stay in the cache, the dispatches of a portion side by side.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn select_chunk(&self, q: u64, w: u64, k: u64, scratch: u64, ids: u64, nt: usize, nk: usize, scale: f32) -> anyhow::Result<bool> {
        let spec = [0, !crate::nemochonk::forward::int8() as u32];
        if nk > 1 << 20 || !self.chunk_kernels_ok(&[("nemo_scores_chunk", &spec), ("nemo_select_chunk", &[]), ("nemo_select_chunk_long", &[])]) { return Ok(false); }
        // `block` queries a portion, `gr` workgroups for each 64 of them: about 128 workgroups at once, over scores that fit the card's cache (64 MB) up to
        // 262144 keys. RX 9070 XT, 2048 queries over 262144 keys: 10.8 ms, in portions of 32 or 128 queries 14.2 and 12.5.
        let (block, gr) = match nk { ..=32768 => (512, 16), ..=65536 => (256, 32), _ => (64, 128) };
        for s0 in (0..nt).step_by(block) {
            let m = block.min(nt - s0);
            let n = nk - nt + s0 + m;
            self.batch(&mut || {
                for r in (0..m).step_by(64) {
                    let at = s0 + r;
                    self.run("nemo_scores_chunk", &spec, [n.div_ceil(64).min(gr), 1, 1], &[&(q + (4 * 512 * at) as u64), &(w + (4 * 4 * at) as u64), &k, &(scratch + (4 * n * r) as u64),
                        &((n - m + r) as u32), &((m - r).min(64) as u32), &(n as u32), &scale])?;
                }
                Ok(())
            })?;
            self.run(if n > 65536 { "nemo_select_chunk_long" } else { "nemo_select_chunk" }, &[], [m, 1, 1], &[&scratch, &(ids + (4 * 2048 * s0) as u64), &(m as u32), &(n as u32)])?;
        }
        Ok(true)
    }

    /// Whether `gemm_tiles` runs a matrix of `rows` with these kernels.
    pub(super) fn i8_256_ok(&self, rows: usize, by_col: bool) -> bool {
        (by_col || rows % 256 == 0) && self.chunk_kernels_ok(&[("gemm_i8d_256", &[]), ("gemm_i8d_256_relu", &[]), ("gemm_i8d_col_256", &[]), ("dense_i8_lora", &[0, 0, 2])])
    }
    /// Whether W multiplies as int8 by rows over n positions of x. An adapter is in the weights then: nothing waits for the result, and nothing reads x as floats.
    fn i8_rows_ok(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize) -> bool {
        (w.ty == GgmlType::MXFP8Tiles || w.i8x == Some(false)) && n >= 256 && w.ptr % 4 == 0 && x % 16 == 0 && xs % 4 == 0 && ys % 4 == 0 && y % 16 == 0
            && self.i8_256_ok(w.rows, false) && self.whole(w).is_ok()
    }

    /// The six projections of a recurrent mixer: x rounded once, then all of them with no barrier among them.
    pub(super) fn mixer_matrices(&self, ws: &[&GpuTensor; 6], n: usize, x: u64, xs: usize, outs: &[(u64, usize); 6], again: bool, half: bool) -> anyhow::Result<bool> {
        if ![0, 1, 2, 5].iter().all(|&i| self.i8_rows_ok(ws[i], n, x, xs, outs[i].0, outs[i].1)) { return Ok(false); }
        if !again {
            // All four first: a barrier follows each.
            let (q, xb, wb, kept) = self.tile_room()?;
            for (i, flags) in [(0, 0), (1, SAME_X), (2, SAME_X), (5, SAME_X)] { self.tile_weights(ws[i], false, flags, q + (xb + 4 * I8D_ROWS) as u64, wb, &mut kept.lock().unwrap())?; }
        }
        self.batch(&mut || {
            // The gate before alpha and beta, which end what `i8x` says of x.
            for (i, flags) in [(0, 0), (1, SAME_X), (2, SAME_X), (5, SAME_X), (3, SAME_X), (4, SAME_X)] {
                self.gemm_dense(ws[i], n, x, xs, outs[i].0, outs[i].1, flags | SAME_W | if half && i < 3 { HALF_Y } else { 0 })?;
            }
            Ok(())
        })?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn up_squared(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize, lim: f32, half: bool) -> anyhow::Result<bool> {
        if !self.i8_rows_ok(w, n, x, xs, y, ys) { return Ok(false); }
        self.q8_mutex(n, w.cols).lock().unwrap().1 = None;  // as in gemm_dense
        self.gemm_tiles_act(w, n, x, xs, y, ys, if half { HALF_Y } else { 0 }, Some(lim))?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn streams_rounded(&self, x: u64, mix: u64, wr: u64, u: u64, read: (u64, u64, u64, usize), n: usize, eps: f32, rows: usize, up: &GpuTensor, half: bool) -> anyhow::Result<bool> {
        let name = if half { "nemo_streams_f16_i8" } else { "nemo_streams_i8" };
        let spec = [0, n as u32, 1, 0];
        let (xb, _) = self.tile_bytes();
        if n != 3072 || up.cols != n || read.3 != n || rows > I8D_ROWS || rows * n > xb || !self.i8_rows_ok(up, rows, read.2, n, 0, 4) || !self.chunk_kernels_ok(&[(name, &spec)]) { return Ok(false); }
        let q = self.tile_room()?.0;
        let s = q + xb as u64;
        self.run(name, &spec, [1, rows, 1], &[&x, &mix, &wr, &u, &0u64, &read.0, &s, &read.1, &read.1, &read.2, &q, &(n as u32), &eps, &(n as u32), &(n as u32)])?;
        self.0.st().i8x_next = Some([read.2, n as u64, rows as u64, n as u64, q]);
        Ok(true)
    }

    /// `gemm_h` and `gemm_f` of a matrix of at least 512 rows over a chunk: the same f16 products in the same order, the weights turned into halves in tiles first,
    /// with the matrix's adapter in them.
    /// False, with nothing done, where it does not apply.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_h_chunk(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize, flags: i32) -> anyhow::Result<bool> {
        let (rows, cols) = (w.rows, w.cols);
        let (turn, with, align) = match w.ty { GgmlType::MXFP8 => ("dense_f16_mxfp8", "dense_f16_mxfp8_lora", 1), GgmlType::BF16 => ("dense_f16_bf16", "dense_f16_bf16_lora", 16), GgmlType::F32 => ("dense_f16_f32", "dense_f16_f32_lora", 16),
            GgmlType::Q8_0 if flags & HALF_Y != 0 => ("dense_f16_q8_0", "dense_f16_q8_0_lora", 4), _ => return Ok(false) };
        if n < 256 || rows < 512 || rows % 256 != 0 || cols % 128 != 0 || w.ptr % align != 0 || x % 16 != 0 || xs % 4 != 0 || y % 16 != 0 || ys % 4 != 0
            || 2 * rows * cols > self.tile_bytes().1 || !self.chunk_kernels_ok(&[(turn, &[]), (with, &[]), ("gemm_h_256", &[])]) || self.whole(w).is_err() { return Ok(false); }
        self.q8_mutex(n, cols).lock().unwrap().1 = None;  // as in gemm_h
        let (q, xb, wb, kept) = self.tile_room()?;
        let mut kept = kept.lock().unwrap();
        let on = w.adapter.as_ref().map(|a| a.factors());
        let id = [w.ptr, rows as u64, cols as u64, 2, on.map_or(0, |a| a.1)];
        let there = kept.iter().find(|k| flags & SAME_W != 0 && k.0 == id).map(|k| k.1);
        let at = there.unwrap_or_else(|| {
            let end = tiles_end(&kept);
            if flags & KEEP_W != 0 && end + 2 * rows * cols <= wb { end } else { kept.clear(); 0 }
        });
        let wh = q + (xb + 4 * I8D_ROWS + at) as u64;
        if there.is_none() {
            let groups = [rows / 16, cols / 128, 1];
            match on {
                None => self.run(turn, &[], groups, &[&w.ptr, &wh, &(cols as u32)])?,
                Some((a, b, rank, bs, ls)) => self.run(with, &[], groups, &[&w.ptr, &wh, &(cols as u32), &0u32, &a, &b, &(rank as u32), &(bs as u32), &(ls / w.scale)])?,
            }
            kept.push((id, at));
        }
        self.run(if flags & HALF_Y != 0 { "gemm_h_256_f16" } else { "gemm_h_256" }, &[], [rows / 256, n.div_ceil(128), 1], &[&wh, &x, &y, &(n as u32), &(xs as u32), &(ys as u32), &(rows as u32), &((cols / 64) as u32), &w.scale])?;
        Ok(true)
    }

    /// `gemm_dense` with HALF_X or HALF_Y.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn dense_half(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize, flags: i32) -> anyhow::Result<()> {
        anyhow::ensure!(flags & 3 == 0, "rows of halves: no activation");
        let tiles = matches!(w.ty, GgmlType::MXFP8Tiles | GgmlType::MXFP8Cols) || w.i8x.is_some();
        if tiles && w.ptr % 4 == 0 {
            self.whole(w)?;
            self.q8_mutex(n, w.cols).lock().unwrap().1 = None;
            return self.gemm_tiles(w, n, x, xs, y, ys, flags);
        }
        anyhow::ensure!(!tiles && flags & HALF_X == 0 && self.gemm_h_chunk(w, n, x, xs, y, ys, flags)?, "rows of halves: no kernel for {} {} x {}, {n} rows", w.ty.name(), w.rows, w.cols);
        Ok(())
    }

    /// Whether `dense_half` has a kernel for `w` with HALF_Y, and with `x` HALF_X: the conditions of `gemm_tiles` and `gemm_h_chunk` on the matrix. The smaller formats have none.
    pub(super) fn half_out(&self, w: &GpuTensor, x: bool) -> bool {
        if matches!(w.ty, GgmlType::MXFP8Tiles | GgmlType::MXFP8Cols) || w.i8x.is_some() {
            let by_col = w.i8x.unwrap_or(w.ty == GgmlType::MXFP8Cols);
            return w.ptr % 4 == 0 && (by_col || !x) && self.i8_256_ok(w.rows, by_col);
        }
        let align = match w.ty { GgmlType::MXFP8 => 1, GgmlType::Q8_0 => 4, GgmlType::BF16 | GgmlType::F32 => 16, _ => return false };
        !x && self.chunk_kernels_ok(&[("gemm_h_256_f16", &[])]) && w.ptr % align == 0 && w.rows >= 512 && w.rows % 256 == 0 && w.cols % 128 == 0 && 2 * w.rows * w.cols <= self.tile_bytes().1
    }

    /// Whether a chunk's streams and block outputs can be halves.
    pub(super) fn half_ok(&self, n: usize) -> bool {
        let s = |reads: u32, add: u32| [0, n as u32, reads, add];
        n == 3072 && self.chunk_kernels_ok(&[("nemo_streams_f16", &s(0, 0)), ("nemo_streams_f16", &s(0, 1)), ("nemo_streams_f16", &s(1, 0)),
            ("nemo_streams_f16", &s(1, 1)), ("nemo_streams_f16", &s(2, 0)), ("nemo_streams_f16", &s(2, 1)), ("nemo_streams_f16_uf32", &s(0, 0)), ("nemo_streams_f16_i8", &s(1, 0)), ("nemo_read_f16", &s(1, 0)),
            ("gemm_i8d_256_f16", &[]), ("gemm_i8d_256_relu_f16", &[]), ("gemm_i8d_col_256_f16", &[]), ("gemm_h_256_f16", &[]), ("quant_i8_f16", &[]), ("nemo_conv_chunk_f16", &[])])
    }

    /// `nemo_streams` on streams of halves, up to two reads, u and `add` as halves too, or u as floats (`uf`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn streams_half(&self, x: u64, mix: u64, wr: u64, u: u64, uf: bool, add: u64, reads: &[(u64, u64, u64, usize)], n: usize, eps: f32, rows: usize) -> anyhow::Result<()> {
        anyhow::ensure!(reads.len() <= 2 && !(uf && (add != 0 || !reads.is_empty())), "nemo_streams_f16: {} reads", reads.len());
        let (a, b) = (reads.first().copied().unwrap_or_default(), reads.last().copied().unwrap_or_default());
        self.run(if uf { "nemo_streams_f16_uf32" } else { "nemo_streams_f16" }, &[0, n as u32, reads.len() as u32, (add != 0) as u32], [1, rows, 1],
            &[&x, &mix, &wr, &u, &add, &a.0, &b.0, &a.1, &b.1, &a.2, &b.2, &(n as u32), &eps, &(a.3 as u32), &(b.3 as u32)])
    }
    /// `nemo_read_rows` on streams of halves; `keep`: o not rounded to halves.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_half(&self, x: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32, keep: bool, rows: usize) -> anyhow::Result<()> {
        let eps = if keep { -eps } else { eps };
        self.run("nemo_read_f16", &[0, n as u32, 1, 0], [1, rows, 1], &[&x, &0u64, &0u64, &0u64, &0u64, &w, &w, &norm, &norm, &o, &o, &(n as u32), &eps, &(n as u32), &(n as u32)])
    }
    /// `nemo_conv_chunk` (mode 0) or `nemo_conv_state` (1) on qkv of halves.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn conv_half(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, nt: usize, nn: usize, mode: u32) -> anyhow::Result<()> {
        anyhow::ensure!(nt <= 65535 && ch % 128 == 0, "nemo_conv_chunk_f16: {nt} tokens of {ch}");
        self.run("nemo_conv_chunk_f16", &[], [ch / 128, if mode == 0 { nt.div_ceil(16) } else { 1 }, 1], &[&qkv, &st, &w, &y, &(ch as u32), &(nt as u32), &(nn as u32), &mode])
    }

    pub(super) fn attn_chunk_ok(&self) -> bool { self.chunk_kernels_ok(&[("attn_sel_cm_chunk", &[])]) }

    /// Convolution and blocked scan of a recurrent mixer's `nt` tokens, `run` at a time (the last run takes what would be a short one after it): the scan
    /// of a run beside the convolution of the next, which share nothing. False, with nothing done, where it does not apply.
    pub(super) fn state_runs(&self, a: &crate::backend::NemoScan, half: bool, h: usize, nt: usize, run: usize, eps: f32, dmin: Option<f32>) -> anyhow::Result<bool> {
        if !(128..=65535).contains(&nt) || run < 128 || run % 16 != 0 || !self.nemo_wy_ok() || !self.chunk_kernels_ok(&[("nemo_gdp_wy_prep_chunk", &[]), ("nemo_gdp_wy_scan_chunk", &[])]) { return Ok(false); }
        let (ch, h32) = (h * 704, h as u32);
        let at = |b: u64, t: usize, w: usize| b + (4 * t * w) as u64;
        let conv = |t: usize, n: usize, state: bool| -> anyhow::Result<()> {
            if half { self.conv_half(a.qkv + (2 * t * ch) as u64, a.conv, a.conv_w, a.mixed, ch, n, 4 * h, state as u32) }
            else if state { self.nemo_conv_state(at(a.qkv, t, ch), a.conv, ch, n) }
            else { self.nemo_conv_chunk(at(a.qkv, t, ch), a.conv, a.conv_w, a.mixed, ch, n, 4 * h) }
        };
        let scan = |(t, n): (usize, usize)| self.run("nemo_gdp_wy_scan_chunk", &[], [h, 4, 1], &[&a.ws, &at(a.gt, t, h * 64), &a.state, &at(a.o, t, h * 64), &h32, &(n as u32)]);
        let norm = |(t, n): (usize, usize)| self.run("nemo_gdp_norm", &[], [h, n, 1], &[&at(a.o, t, h * 64), &a.norm, &h32, &64u32, &eps]);
        let (mut t, mut last) = (0, None);
        while t < nt {
            let n = if nt - t >= 2 * run { run } else { nt - t };
            self.batch(&mut || { if let Some(l) = last { scan(l)?; } conv(t, n, false) })?;
            self.batch(&mut || { if let Some(l) = last { norm(l)?; } conv(t, n, true) })?;
            self.run("nemo_gdp_wy_prep_chunk", &[], [n.div_ceil(16), h, 1], &[&a.mixed, &at(a.al, t, h), &at(a.be, t, 3 * h), &a.dtb, &a.a, &a.ws, &h32, &(ch as u32), &(n as u32),
                     &dmin.unwrap_or(0.0), &(dmin.is_some() as u32), &(1.0 / 128f32.sqrt())])?;
            last = Some((t, n));
            t += n;
        }
        if let Some(l) = last { scan(l)?; norm(l)?; }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Buf, NemoScan};
    use half::f16;

    /// The device with the kernels on, or None where the card does not take them.
    fn card() -> Option<Vk> {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return None };
        vk.set_chunk_kernels(true);
        if !vk.half_ok(3072) { eprintln!("SKIP: the card does not take the kernels"); return None }
        Some(vk)
    }
    fn up<T: crate::backend::Plain>(g: &dyn Backend, v: &[T]) -> Buf { let b = g.zeros::<T>(v.len()).unwrap(); g.put(v, &b, 0).unwrap(); b }
    fn zeros<T: crate::backend::Plain>(g: &dyn Backend, n: usize) -> Buf { g.zeros::<T>(n).unwrap() }
    fn down<T: crate::backend::Plain>(g: &dyn Backend, b: &Buf) -> Vec<T> { g.get(b, 0, b.len() / size_of::<T>()).unwrap() }
    /// Evenly spread over -a to a.
    fn rnd(n: usize, a: f32, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 33) as f64 / (1u64 << 31) as f64 * 2.0 - 1.0) as f32 * a }).collect()
    }
    fn halves(v: &[f32]) -> Vec<u16> { v.iter().map(|&x| f16::from_f32(x).to_bits()).collect() }
    fn floats(v: &[u16]) -> Vec<f32> { v.iter().map(|&x| f16::from_bits(x).to_f32()).collect() }
    /// The share of halves that differ, and the largest distance between two.
    fn differ(a: &[u16], b: &[u16]) -> (f64, f32) {
        assert_eq!(a.len(), b.len());
        let (x, y) = (floats(a), floats(b));
        (a.iter().zip(b).filter(|(x, y)| x != y).count() as f64 / a.len() as f64, x.iter().zip(&y).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max))
    }

    /// The 2048 best keys of rows on both sides of 65536, where `nemo_select_chunk_long` takes over, against a sort on the CPU. The made scores have what the
    /// bound from a sample can miss: few or none above zero, runs of good keys, and ties across the last place.
    #[test]
    fn vulkan_nemo_select_chunk_picks_the_best() {
        let Some(vk) = card() else { return };
        const NT: usize = 3;
        for nk in [4200usize, 65_536, 70_001] {
            let (z, seg) = (rnd(NT * nk, 1.0, nk as u64), rnd(NT * nk / 200 + 1, 1.0, 5));
            // A shift that leaves about 1200 scores of a row above zero.
            let cut = 1.0 - 2400.0 / nk as f32;
            let cases: [(&str, &dyn Fn(usize) -> f32); 6] = [("few above zero", &|i| z[i] - cut), ("none above zero", &|i| -(3.0 * z[i]).exp()), ("in runs", &|i| seg[i / 200] + 0.3 * z[i] - 1.1),
                ("ties", &|i| (16.0 * z[i]).round()), ("zeros", &|i| (z[i] - cut).max(0.0)), ("all the same", &|_| -0.25)];
            for (what, f) in cases {
                // As the kernels of the scores leave them: in the order of the floats, as unsigned integers.
                let sc: Vec<u32> = (0..NT * nk).map(|i| { let u = f(i).to_bits(); if u >> 31 != 0 { !u } else { u ^ 0x8000_0000 } }).collect();
                let want: Vec<u32> = (0..NT).flat_map(|t| {
                    let (n, row) = (nk - NT + t + 1, &sc[t * nk..]);
                    let mut w: Vec<u32> = (0..n as u32).collect();
                    w.select_nth_unstable_by_key(2047, |&j| (std::cmp::Reverse(row[j as usize]), j));
                    w.truncate(2048);
                    w.sort_unstable();
                    w
                }).collect();
                let scores = up(&vk, &sc);
                for name in ["nemo_select_chunk", "nemo_select_chunk_long"] {
                    let ids = zeros::<u32>(&vk, NT * 2048);
                    vk.run(name, &[], [NT, 1, 1], &[&scores.addr(), &ids.addr(), &(NT as u32), &(nk as u32)]).unwrap();
                    assert!(down::<u32>(&vk, &ids) == want, "{name}: {nk} keys, {what}");
                }
            }
        }
    }

    /// `nemo_select` with these kernels and without: the same keys, from more queries than one launch of scores takes, over rows of both lengths.
    #[test]
    fn vulkan_nemo_select_in_portions_picks_the_same() {
        let Some(vk) = card() else { return };
        const NT: usize = 150;
        // Two heads of four with a negative weight: most scores are then below zero.
        let (q, w) = (up(&vk, &rnd(NT * 512, 1.0, 1)), up(&vk, &rnd(NT * 4, 0.01, 2).iter().enumerate().map(|(i, v)| v + if i % 4 < 2 { 0.02 } else { -0.03 }).collect::<Vec<_>>()));
        for nk in [40_000usize, 65_600] {
            let k = up(&vk, &halves(&rnd(nk * 128, 1.0, 3)));
            let scratch = vk.alloc(4 * NT * nk).unwrap();
            let [new, old] = [true, false].map(|on| {
                vk.set_chunk_kernels(on);
                let ids = zeros::<u32>(&vk, NT * 2048);
                vk.nemo_select(q.addr(), w.addr(), k.addr(), scratch.addr(), ids.addr(), NT, nk, 1.0).unwrap();
                down::<u32>(&vk, &ids)
            });
            assert!(new == old && new[2047] > 2047, "{nk} keys");
        }
    }

    /// The streams as halves against the CPU, each step rounded as the kernels round it, and the block inputs read from them; the input that leaves as int8 rows
    /// against the floats rounded by `quant_i8h`.
    #[test]
    fn vulkan_streams_of_halves_match_the_cpu() {
        let Some(vk) = card() else { return };
        const N: usize = 3072;
        const ROWS: usize = 5;
        const EPS: f32 = 1e-6;
        // Of halves from 8 to 16, more than any value here.
        const STEP: f32 = 1.0 / 128.0;
        let r = |x: f32| f16::from_f32(x).to_f32();
        let (x, u, v) = (halves(&rnd(3 * N * ROWS, 3.0, 1)), halves(&rnd(N * ROWS, 2.0, 2)), halves(&rnd(N * ROWS, 1.0, 3)));
        let (fx, fu, fv) = (floats(&x), floats(&u), floats(&v));
        let (mix, wr, w, norm) = (rnd(9, 1.0, 4), rnd(3, 1.0, 5), rnd(6, 1.0, 6), rnd(2 * N, 1.5, 7));
        let [bm, bw, bws, bn, bf] = [&mix, &wr, &w, &norm, &fu].map(|v| up(&vk, v));
        let (bu, bv) = (up(&vk, &u), up(&vk, &v));
        let o = zeros::<f32>(&vk, 2 * N * ROWS);
        let reads: [(u64, u64, u64, usize); 2] = std::array::from_fn(|k| (bws.addr() + 12 * k as u64, bn.addr() + (4 * N * k) as u64, o.addr() + (4 * N * ROWS * k) as u64, N));
        let written = |add: bool| -> Vec<f32> { (0..3 * N * ROWS).map(|i| {
            let (t, s, i) = (i / (3 * N), i / N % 3, i % N);
            let ur = if add { r(fu[t * N + i] + fv[t * N + i]) } else { fu[t * N + i] };
            r((0..3).map(|j| mix[3 * s + j] * fx[(3 * t + j) * N + i]).sum::<f32>() + wr[s] * ur)
        }).collect() };
        let read = |y: &[f32], k: usize| -> Vec<f32> { (0..ROWS).flat_map(|t| {
            let a: Vec<f32> = (0..N).map(|i| (0..3).map(|s| w[3 * k + s] * y[(3 * t + s) * N + i]).sum()).collect();
            let inv = 1.0 / (a.iter().map(|&a| a as f64 * a as f64).sum::<f64>() / N as f64 + EPS as f64).sqrt() as f32;
            a.iter().enumerate().map(|(i, a)| a * inv * norm[k * N + i]).collect::<Vec<_>>()
        }).collect() };
        for (n, add, uf) in [(0, false, false), (0, true, false), (1, false, false), (1, true, false), (2, false, false), (2, true, false), (0, false, true)] {
            let bx = up(&vk, &x);
            vk.streams_half(bx.addr(), bm.addr(), bw.addr(), if uf { bf.addr() } else { bu.addr() }, uf, if add { bv.addr() } else { 0 }, &reads[..n], N, EPS, ROWS).unwrap();
            let y = written(add);
            let off = differ(&down(&vk, &bx), &halves(&y));
            assert!(off.0 < 0.02 && off.1 <= STEP, "streams, {n} reads, add {add}, floats {uf}: {off:?}");
            let got = down::<f32>(&vk, &o);
            for k in 0..n {
                let got = &got[k * N * ROWS..(k + 1) * N * ROWS];
                let off = differ(&halves(got), &halves(&read(&y, k)));
                assert!(got.iter().all(|&x| r(x) == x) && off.0 < 0.02 && off.1 <= STEP, "read {k} of {n}, add {add}: {off:?}");
            }
        }
        // The head's input keeps its floats.
        let bx = up(&vk, &x);
        for keep in [false, true] {
            vk.read_half(bx.addr(), reads[0].0, reads[0].1, o.addr(), N, EPS, keep, ROWS).unwrap();
            let (got, want) = (down::<f32>(&vk, &o), read(&fx, 0));
            if keep { assert!(got.iter().zip(&want).all(|(a, b)| (a - b).abs() < 1e-4) && got.iter().any(|&x| r(x) != x), "the head's input"); }
            else { let off = differ(&halves(&got[..N * ROWS]), &halves(&want)); assert!(off.0 < 0.02 && off.1 <= STEP, "read alone: {off:?}"); }
        }
        // Each form of the streams with the block input as int8 rows, then a factor a row.
        for half in [true, false] {
            let bx = || if half { up(&vk, &x) } else { up(&vk, &fx) };
            let (a, b, u) = (bx(), bx(), if half { &bu } else { &bf });
            let [q, want] = [0; 2].map(|_| zeros::<u32>(&vk, N * ROWS / 4 + ROWS));
            let s = |b: &Buf| b.addr() + (N * ROWS) as u64;
            vk.run(if half { "nemo_streams_f16_i8" } else { "nemo_streams_i8" }, &[0, N as u32, 1, 0], [1, ROWS, 1], &[&a.addr(), &bm.addr(), &bw.addr(), &u.addr(), &0u64, &reads[0].0, &s(&q), &reads[0].1, &reads[0].1,
                &o.addr(), &q.addr(), &(N as u32), &EPS, &(N as u32), &(N as u32)]).unwrap();
            if half { vk.streams_half(b.addr(), bm.addr(), bw.addr(), u.addr(), false, 0, &reads[..1], N, EPS, ROWS).unwrap(); }
            else { vk.nemo_streams(b.addr(), bm.addr(), bw.addr(), u.addr(), 0, &reads[..1], N, EPS, ROWS).unwrap(); }
            vk.run("quant_i8h", &[0, 0, 0, 0, 0, 0, (N / 32) as u32], [ROWS, 1, 1], &[&o.addr(), &want.addr(), &s(&want), &(N as u32), &(N as u32)]).unwrap();
            assert!(down::<u32>(&vk, &q) == down::<u32>(&vk, &want) && down::<u32>(&vk, &a) == down::<u32>(&vk, &b), "int8 rows, halves {half}");
        }
    }

    /// Each product that writes halves against the one that writes floats, rounded, with a part of a tile at the end; and x by column rounded to int8 from either.
    #[test]
    fn vulkan_products_of_halves_match_floats() {
        let Some(vk) = card() else { return };
        const ROWS: usize = 512;
        const COLS: usize = 1024;
        let bytes = |n: usize, seed: u64| -> Vec<u8> { rnd(n, 127.0, seed).iter().map(|&x| x as i8 as u8).collect() };
        let factors: Vec<f32> = rnd(512, 0.01, 9).iter().map(|x| x.abs() + 1e-3).collect();
        // int8 weights with a factor a row behind them, the same of x in a buffer of its own; the kernel by column reads x without a sign.
        let mut w = bytes(ROWS * COLS, 10);
        w.extend(factors.iter().flat_map(|x| x.to_le_bytes()));
        let (w, x, xu, xs) = (up(&vk, &w), up(&vk, &bytes(512 * COLS, 11)), up(&vk, &bytes(512 * COLS, 12).iter().map(|&x| (x as i8).unsigned_abs()).collect::<Vec<u8>>()), up(&vk, &factors));
        let (wh, xf) = (up(&vk, &halves(&rnd(ROWS * COLS, 1.0, 13))), up(&vk, &rnd(512 * COLS, 1.0, 14)));
        for n in [127usize, 300] {
            let (rows, nk, n32, cols) = (ROWS as u32, (COLS / 64) as u32, n as u32, COLS as u32);
            for (name, half) in [("gemm_i8d_256", "gemm_i8d_256_f16"), ("gemm_i8d_256_relu", "gemm_i8d_256_relu_f16"), ("gemm_i8d_col_256", "gemm_i8d_col_256_f16"), ("gemm_h_256", "gemm_h_256_f16")] {
                let (a, b) = (zeros::<f32>(&vk, n * ROWS), zeros::<u16>(&vk, n * ROWS));
                let groups = if name == "gemm_i8d_col_256" { [ROWS / 128, n.div_ceil(256), 1] } else { [ROWS / 256, n.div_ceil(128), 1] };
                for (name, y) in [(name, a.addr()), (half, b.addr())] {
                    if name.starts_with("gemm_h") { vk.run(name, &[], groups, &[&wh.addr(), &xf.addr(), &y, &n32, &cols, &rows, &rows, &nk, &0.1f32]).unwrap(); continue; }
                    let args: [&dyn super::super::Arg; 10] = [&w.addr(), if name.contains("_col_") { &xu.addr() } else { &x.addr() }, &y, &xs.addr(), &n32, &rows, &rows, &nk, &0.01f32, &50f32];
                    vk.run(name, &[], groups, &args[..if name.contains("relu") { 10 } else { 9 }]).unwrap();
                }
                // A few values round the other way.
                let (a, b) = (down::<f32>(&vk, &a), down::<u16>(&vk, &b));
                let near = a.iter().zip(floats(&b)).all(|(a, b)| (a - b).abs() <= a.abs() / 1024.0 + 1e-7);
                assert!(a.iter().any(|&x| x != 0.0) && near && differ(&b, &halves(&a)).0 < 1e-3, "{half}, {n} rows");
            }
        }
        let v = halves(&rnd(300 * COLS, 3.0, 15).iter().map(|x| x.max(0.0)).collect::<Vec<_>>());
        let (vh, vf) = (up(&vk, &v), up(&vk, &floats(&v)));
        let [a, b] = [("quant_i8_f16", &vh), ("quant_i8", &vf)].map(|(name, x)| {
            let q = zeros::<u32>(&vk, 300 * COLS / 4 + 300);
            vk.run(name, &[], [300, 1, 1], &[&x.addr(), &q.addr(), &(q.addr() + (300 * COLS) as u64), &0u64, &(COLS as u32), &(COLS as u32), &((COLS / 4) as u32), &1u32]).unwrap();
            down::<u32>(&vk, &q)
        });
        assert!(a == b, "quant_i8_f16");
    }

    /// A recurrent mixer's tokens in runs, each scanned beside the convolution of the next, against the kernels one after the other: the same bits, whatever
    /// the last run's length leaves for its last block of 16. And the convolution of halves against that of the same floats.
    #[test]
    fn vulkan_scan_beside_the_convolution_matches_one_after_the_other() {
        let Some(vk) = card() else { return };
        const H: usize = 4;
        const CH: usize = H * 704;
        const RUN: usize = 128;
        const EPS: f32 = 1e-6;
        let room = 3 * RUN + 255;
        let q = halves(&rnd(room * CH, 2.0, 21));
        let (qh, qf) = (up(&vk, &q), up(&vk, &floats(&q)));
        let [conv_w, al, be, gt, dtb, norm] = [(4 * CH, 0.7), (room * H, 1.0), (room * 3 * H, 1.0), (room * H * 64, 1.0), (H, 0.5), (H * 64, 1.0)].map(|(n, a)| up(&vk, &rnd(n, a, n as u64)));
        let a = up(&vk, &rnd(H, 0.01, 27).iter().map(|x| x - 0.05).collect::<Vec<_>>());
        let (conv0, state0) = (rnd(3 * CH, 1.0, 23), rnd(H * 64 * 128, 0.5, 29));
        // The convolution's output of two runs, then the scan's workspace.
        let mixed = zeros::<u32>(&vk, 2 * RUN * CH + (2 * RUN / 16) * H * 9220);
        let ws = mixed.addr() + (4 * 2 * RUN * CH) as u64;
        for last in [128usize, 129, 131, 135, 143, 241, 255] {
            let nt = 2 * RUN + last;
            let [new, old] = [true, false].map(|new| {
                let (conv, state, o) = (up(&vk, &conv0), up(&vk, &state0), zeros::<f32>(&vk, nt * H * 64));
                if new {
                    let at = NemoScan { qkv: qf.addr(), conv: conv.addr(), conv_w: conv_w.addr(), mixed: mixed.addr(), al: al.addr(), be: be.addr(), gt: gt.addr(), dtb: dtb.addr(), a: a.addr(), norm: norm.addr(),
                        state: state.addr(), o: o.addr(), ws };
                    assert!(vk.nemo_scan_chunk(&at, false, H, nt, RUN, EPS, None).unwrap());
                } else {
                    for (t, n) in [(0, RUN), (RUN, RUN), (2 * RUN, last)] {
                        let at = |b: &Buf, w: usize| b.addr() + (4 * t * w) as u64;
                        vk.nemo_conv_chunk(at(&qf, CH), conv.addr(), conv_w.addr(), mixed.addr(), CH, n, 4 * H).unwrap();
                        vk.nemo_conv_state(at(&qf, CH), conv.addr(), CH, n).unwrap();
                        assert!(vk.nemo_gdp_wy(mixed.addr(), at(&al, H), at(&be, 3 * H), at(&gt, H * 64), dtb.addr(), a.addr(), norm.addr(), state.addr(), at(&o, H * 64), ws, H, n, EPS, None).unwrap());
                    }
                }
                [conv, state, o].map(|b| down::<u32>(&vk, &b))
            });
            assert!(new[2].iter().any(|&x| x != 0) && new == old, "{nt} tokens");
        }
        let [(ca, a), (cb, b)] = [false, true].map(|half| {
            let (conv, y) = (up(&vk, &conv0), zeros::<f32>(&vk, 143 * CH));
            if half { vk.nemo_conv_chunk_f16(qh.addr(), conv.addr(), conv_w.addr(), y.addr(), CH, 143, 4 * H).unwrap(); }
            else { vk.nemo_conv_chunk(qf.addr(), conv.addr(), conv_w.addr(), y.addr(), CH, 143, 4 * H).unwrap(); vk.nemo_conv_state(qf.addr(), conv.addr(), CH, 143).unwrap(); }
            (down::<u32>(&vk, &conv), down::<f32>(&vk, &y))
        });
        assert!(ca == cb && a.iter().zip(&b).all(|(a, b)| (a - b).abs() < 1e-5), "the convolution of halves");
    }
}
