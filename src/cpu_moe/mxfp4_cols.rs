//! MXFP4 matrices stored by column (`GgmlType::MXFP4Cols`): NemoChonk's down experts, whose activation is mostly zero after
//! the squared ReLU (85 to 91 % of the columns), so that the columns of a zero are not read.
//! A tile is 128 rows x 32 columns in the 2176 bytes the same rows take by row: 128 exponents, then 64 bytes a column,
//! the low nibbles rows 0..64 and the high ones rows 64..128. The tiles of a matrix: by 128 rows, then by 32 columns.
use super::Q8K;
use rayon::prelude::*;
use std::arch::x86_64::*;

pub const ROWS: usize = 128;
pub const TILE: usize = ROWS * 17;
/// Columns prefetched ahead of the one computed.
const AHEAD: usize = 12;

/// Whether a matrix of this shape can be stored by column (`Vk::nemo_down_cols` takes at most 4096 columns), and this
/// process computes with the integer kernels.
pub fn takes(rows: usize, cols: usize) -> bool {
    rows > 0 && rows % ROWS == 0 && cols > 0 && cols % 64 == 0 && cols <= 4096
        && std::env::var_os("STRATA_SCALAR").is_none() && std::env::var_os("STRATA_CPU_REF").is_none()
}

/// The rows of `m` (by row, 17 bytes per 32 columns) turned to columns in place; `buf` is scratch.
pub fn to_cols(m: &mut [u8], cols: usize, buf: &mut Vec<u8>) {
    let rb = cols / 32 * 17;
    assert!(cols % 32 == 0 && m.len() % (ROWS * rb) == 0);
    for tiles in m.chunks_exact_mut(ROWS * rb) {
        buf.clear();
        buf.extend_from_slice(tiles);
        for (g, o) in tiles.chunks_exact_mut(TILE).enumerate() {
            let at = |r: usize| r * rb + g * 17;
            for r in 0..ROWS { o[r] = buf[at(r)]; }
            // 16 rows of each half at a time: byte b of a block holds the codes of columns b (low) and 16 + b (high).
            for q in 0..4 {
                // SAFETY: SSE2 loads of 16 bytes inside `buf` and stores inside `o`, both bounds-checked slices.
                unsafe {
                    let load = |h: usize| transpose(std::array::from_fn(|i| _mm_loadu_si128(buf[at(h * 64 + q * 16 + i) + 1..][..16].as_ptr().cast())));
                    let (a, b, low) = (load(0), load(1), _mm_set1_epi8(15));
                    for c in 0..16 {
                        let lo = _mm_or_si128(_mm_and_si128(a[c], low), _mm_slli_epi16::<4>(_mm_and_si128(b[c], low)));
                        let hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(a[c]), low), _mm_andnot_si128(low, b[c]));
                        _mm_storeu_si128(o[ROWS + c * 64 + q * 16..][..16].as_mut_ptr().cast(), lo);
                        _mm_storeu_si128(o[ROWS + (16 + c) * 64 + q * 16..][..16].as_mut_ptr().cast(), hi);
                    }
                }
            }
        }
    }
}

/// A 16 x 16 byte matrix transposed: four rounds of interleaving row i with row i + 8.
unsafe fn transpose(mut v: [__m128i; 16]) -> [__m128i; 16] {
    for _ in 0..4 {
        v = std::array::from_fn(|i| unsafe { if i % 2 == 0 { _mm_unpacklo_epi8(v[i / 2], v[i / 2 + 8]) } else { _mm_unpackhi_epi8(v[i / 2], v[i / 2 + 8]) } });
    }
    v
}

/// W x[t] for each row of `xs`, a token after the other: the bits of the same matrix by row.
pub fn matvec(data: &[u8], rows: usize, cols: usize, scale: f32, xs: &[&[f32]]) -> Vec<f32> {
    assert!(rows % ROWS == 0 && cols % 32 == 0 && data.len() == rows * (cols / 32) * 17 && xs.iter().all(|x| x.len() == cols));
    let sz = ROWS * (cols / 32) * 17;
    let xq: Vec<(Vec<Q8K>, Active)> = xs.par_iter().map(|x| { let q = super::quantize_q8k(x); let mut a = Active::default(); a.of(&q, cols); (q, a) }).collect();
    let mut y = vec![0f32; xs.len() * rows];
    y.par_chunks_mut(ROWS).enumerate().for_each(|(i, o)| {
        let (t, r) = (i / (rows / ROWS), i % (rows / ROWS));
        rows128(&data[r * sz..(r + 1) * sz], &xq[t].0, &xq[t].1, o);
        if scale != 1.0 { for v in o { *v *= scale; } }
    });
    y
}

/// The columns of `xq` that are not zero, as (column within its group, value), and where each group of 32 starts.
#[derive(Default)]
pub struct Active { cols: Vec<(u8, i8)>, start: Vec<u32> }
impl Active {
    pub fn of(&mut self, xq: &[Q8K], cols: usize) {
        self.cols.clear(); self.start.clear();
        for g in 0..cols / 32 {
            self.start.push(self.cols.len() as u32);
            let q = &xq[g / 8].qs[g % 8 * 32..][..32];
            let mut m = unsafe { !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_loadu_si256(q.as_ptr().cast()), _mm256_setzero_si256())) as u32) };
            while m != 0 { let c = m.trailing_zeros(); self.cols.push((c as u8, q[c as usize])); m &= m - 1; }
        }
        self.start.push(self.cols.len() as u32);
    }
}

/// 128 rows (`w`: their tiles, one per 32 columns) times the activation `xq` with its columns `a`: the bits of
/// `dotn_mxfp4` a row.
pub fn rows128(w: &[u8], xq: &[Q8K], a: &Active, out: &mut [f32]) {
    assert!(out.len() == ROWS && w.len() == (a.start.len() - 1) * TILE && xq.len() * 8 >= a.start.len() - 1);
    out.fill(0.0);
    unsafe {
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast()));
        let (low, half) = (_mm256_set1_epi8(15), _mm256_set1_ps(crate::quant::mxfp4_scale(127)));
        let base = w.as_ptr();
        let ahead = AHEAD;
        for g in 0..a.start.len() - 1 {
            let (s, e) = (a.start[g] as usize, a.start[g + 1] as usize);
            if s == e { continue; }
            // The columns a few steps on, which no hardware prefetcher can guess.
            let mut pg = g;
            for k in if g == 0 { s } else { s + ahead }..(e + ahead).min(a.cols.len()) {
                while a.start[pg + 1] as usize <= k { pg += 1; }
                let p = base.add(pg * TILE);
                _mm_prefetch::<_MM_HINT_T0>(p.add(ROWS + a.cols[k].0 as usize * 64).cast());
                if k == a.start[pg] as usize { _mm_prefetch::<_MM_HINT_T0>(p.cast()); _mm_prefetch::<_MM_HINT_T0>(p.add(64).cast()); }
            }
            let t = base.add(g * TILE);
            let yd = _mm256_set1_ps(xq[g / 8].d);
            for h in 0..2usize {
                // Rows h * 64.. in the unpack order: [32-row half][rows 0-7 and 16-23, rows 8-15 and 24-31].
                let mut wide = [_mm256_setzero_si256(); 8];
                let mut k = s;
                while k < e {
                    let mut acc = [_mm256_setzero_si256(); 4];
                    // Two products of at most 127 x 12 a lane and step: ten steps stay within i16.
                    let stop = e.min(k + 20);
                    while k < stop {
                        let (c0, q0) = a.cols[k];
                        let (c1, q1) = if k + 1 < stop { a.cols[k + 1] } else { (c0, 0) };
                        k += 2;
                        let mag = _mm256_set1_epi16(i16::from_le_bytes([q0.unsigned_abs(), q1.unsigned_abs()]));
                        let (s0, s1) = (_mm256_set1_epi8(q0), _mm256_set1_epi8(q1));
                        for v in 0..2 {
                            let ld = |c: u8| {
                                let x = _mm256_loadu_si256(t.add(ROWS + c as usize * 64 + 32 * v).cast());
                                _mm256_shuffle_epi8(lut, _mm256_and_si256(if h == 0 { x } else { _mm256_srli_epi16::<4>(x) }, low))
                            };
                            let (x0, x1) = (_mm256_sign_epi8(ld(c0), s0), _mm256_sign_epi8(ld(c1), s1));
                            acc[2 * v] = _mm256_add_epi16(acc[2 * v], _mm256_maddubs_epi16(mag, _mm256_unpacklo_epi8(x0, x1)));
                            acc[2 * v + 1] = _mm256_add_epi16(acc[2 * v + 1], _mm256_maddubs_epi16(mag, _mm256_unpackhi_epi8(x0, x1)));
                        }
                    }
                    for v in 0..2 {
                        let (lo, hi) = (acc[2 * v], acc[2 * v + 1]);
                        let add = |w: &mut __m256i, x: __m128i| *w = _mm256_add_epi32(*w, _mm256_cvtepi16_epi32(x));
                        add(&mut wide[4 * v], _mm256_castsi256_si128(lo));
                        add(&mut wide[4 * v + 1], _mm256_castsi256_si128(hi));
                        add(&mut wide[4 * v + 2], _mm256_extracti128_si256::<1>(lo));
                        add(&mut wide[4 * v + 3], _mm256_extracti128_si256::<1>(hi));
                    }
                }
                for (i, &n) in wide.iter().enumerate() {
                    let r = h * 64 + i * 8;
                    let ex = _mm256_slli_epi32::<23>(_mm256_cvtepu8_epi32(_mm_loadl_epi64(t.add(r).cast())));
                    let d = _mm256_mul_ps(_mm256_castsi256_ps(ex), half);
                    let o = out.as_mut_ptr().add(r);
                    _mm256_storeu_ps(o, _mm256_add_ps(_mm256_loadu_ps(o), _mm256_mul_ps(yd, _mm256_mul_ps(d, _mm256_cvtepi32_ps(n)))));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    struct Rng(u64);
    impl Rng { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } }

    /// `to_cols` a code at a time, from its definition.
        fn cols_ref(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        assert!(rows % ROWS == 0 && cols % 32 == 0);
        let (rb, ng) = (cols / 32 * 17, cols / 32);
        let mut out = vec![0u8; src.len()];
        for t in 0..rows / ROWS {
            for g in 0..ng {
                let o = &mut out[(t * ng + g) * TILE..][..TILE];
                for r in 0..ROWS {
                    let b = &src[(t * ROWS + r) * rb + g * 17..][..17];
                    o[r] = b[0];
                    for c in 0..32 {
                        let v = if c < 16 { b[1 + c] & 15 } else { b[1 + c - 16] >> 4 };
                        o[ROWS + c * 64 + r % 64] |= v << (4 * (r / 64));
                    }
                }
            }
        }
        out
    }

    fn weights(r: &mut Rng, bytes: usize) -> Vec<u8> {
        let mut v = vec![0u8; bytes];
        for b in v.chunks_mut(17) { for x in b.iter_mut() { *x = r.next() as u8; } b[0] = 105 + b[0] % 20; }
        v
    }
    /// An activation after the squared ReLU, `keep` of 1000 values not zero.
    fn act(r: &mut Rng, n: usize, keep: u64) -> Vec<Q8K> {
        let x: Vec<f32> = (0..n).map(|_| if r.next() % 1000 < keep { let v = (r.next() % 1000 + 60) as f32 / 1000.0; v * v } else { 0.0 }).collect();
        x.chunks(256).map(super::super::quantize_q8k_block).collect()
    }

    #[test]
    fn columns_give_the_bits_of_the_rows() {
        let mut r = Rng(7);
        let (rows, cols) = (768, 4096);
        let w = weights(&mut r, rows * cols / 32 * 17);
        let mut c = w.clone();
        to_cols(&mut c, cols, &mut vec![]);
        assert!(c == cols_ref(&w, rows, cols));
        let (rb, dot) = (cols / 32 * 17, super::super::int_dot(crate::quant::GgmlType::MXFP4).unwrap());
        for keep in [0, 1, 20, 90, 140, 500, 1000] {
            let mut x = act(&mut r, cols, keep);
            // Both signs too, as a kernel for any activation must take them.
            if keep == 500 { for b in &mut x { for (i, q) in b.qs.iter_mut().enumerate() { if i % 3 == 0 { *q = -*q; } } } }
            let mut a = Active::default(); a.of(&x, cols);
            for t in 0..rows / ROWS {
                let mut o = [0f32; ROWS];
                rows128(&c[t * ROWS * rb..(t + 1) * ROWS * rb], &x, &a, &mut o);
                for i in 0..ROWS { let k = t * ROWS + i; assert_eq!(o[i].to_bits(), dot(&w[k * rb..(k + 1) * rb], &x).to_bits(), "keep {keep}, row {k}"); }
            }
        }
    }

    /// One layer's CPU experts of a decode token, picked at random from more RAM than the caches hold: the up rows, then the
    /// down rows by row (today) and by column. `NS_THREADS` (12), `NS_EXPERTS` a layer (7).
    #[test]
    #[ignore]
    fn probe_down_by_column() {
        let env = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (threads, ne) = (env("NS_THREADS", 12), env("NS_EXPERTS", 7));
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
        let (nl, ur, bank) = (768usize, 4096usize, 360usize);
        let (rbu, rbd) = (nl / 32 * 17, ur / 32 * 17);
        let mut r = Rng(99);
        let size = nl * rbd;
        let one = weights(&mut r, size);
        let cols = cols_ref(&one, nl, ur);
        // The same contents at every place: only where they lie in RAM matters for the time.
        let huge = env("NS_HUGE", 0) == 1;
        unsafe extern "C" { fn madvise(a: *mut std::ffi::c_void, n: usize, how: i32) -> i32; }
        let fill = |src: &[u8]| { let mut v: Vec<u8> = Vec::with_capacity(bank * size);
            let (a, e) = ((v.as_ptr() as usize).next_multiple_of(4096), (v.as_ptr() as usize + bank * size) & !4095);
            unsafe { madvise(a as *mut _, e - a, if huge { 14 } else { 15 }); }
            v.resize(bank * size, 0); v.chunks_mut(size).for_each(|c| c.copy_from_slice(src)); v };
        let (up, down, downc) = (fill(&one), fill(&one), fill(&cols));
        let dot = super::super::int_dot(crate::quant::GgmlType::MXFP4).unwrap();
        let lat = act(&mut r, nl, 1000);
        for keep in [90u64, 140] {
            let xs: Vec<Vec<Q8K>> = (0..ne).map(|_| act(&mut r, ur, keep)).collect();
            let nz = xs.iter().flat_map(|x| x.iter().flat_map(|b| b.qs.iter())).filter(|&&q| q != 0).count() as f64 / (ne * ur) as f64;
            let mut ts: [Vec<f64>; 3] = Default::default();
            let mut picks = || -> Vec<usize> { let mut v: Vec<usize> = vec![]; while v.len() < ne { let k = r.next() as usize % bank; if !v.contains(&k) { v.push(k); } } v };
            let run = |n: usize, f: &(dyn Fn(usize) + Sync)| { let next = AtomicUsize::new(0); let t = std::time::Instant::now();
                super::super::on_pool(|| loop { let i = next.fetch_add(1, Relaxed); if i >= n { break; } f(i); }); t.elapsed().as_secs_f64() * 1e6 };
            let mut y = vec![0f32; ne * ur.max(nl)];
            for it in 0..700 {
                let yp = y.as_mut_ptr() as usize;
                let p = picks();
                let t_up = run(ne * ur / 64, &|i| { let (e, c) = (i / (ur / 64), i % (ur / 64)); let w = &up[p[e] * size..][..size];
                    for q in c * 64..(c + 1) * 64 { unsafe { *(yp as *mut f32).add(e * ur + q) = dot(&w[q * rbu..(q + 1) * rbu], &lat); } } });
                let p = picks();
                let t_row = run(ne * nl / 32, &|i| { let (e, c) = (i / (nl / 32), i % (nl / 32)); let w = &down[p[e] * size..][..size];
                    for q in c * 32..(c + 1) * 32 { unsafe { *(yp as *mut f32).add(e * nl + q) = dot(&w[q * rbd..(q + 1) * rbd], &xs[e]); } } });
                let p = picks();
                // The lists of active columns are part of the new way's cost.
                let t0 = std::time::Instant::now();
                let act: Vec<Active> = xs.iter().map(|x| { let mut a = Active::default(); a.of(x, ur); a }).collect();
                let t_list = t0.elapsed().as_secs_f64() * 1e6;
                let t_col = t_list + run(ne * nl / ROWS, &|i| { let (e, c) = (i / (nl / ROWS), i % (nl / ROWS)); let w = &downc[p[e] * size..][..size];
                    let o = unsafe { std::slice::from_raw_parts_mut((yp as *mut f32).add(e * nl + c * ROWS), ROWS) };
                    rows128(&w[c * ROWS * rbd..(c + 1) * ROWS * rbd], &xs[e], &act[e], o); });
                if it >= 100 { for (v, t) in ts.iter_mut().zip([t_up, t_row, t_col]) { v.push(t); } }
            }
            let q = |v: &mut Vec<f64>, f: f64| { v.sort_by(f64::total_cmp); v[(v.len() as f64 * f) as usize] };
            let m: Vec<[f64; 3]> = ts.iter_mut().map(|v| [q(v, 0.1), q(v, 0.5), q(v, 0.9)]).collect();
            println!("{threads} threads, {ne} experts, {:.1} % not zero: up {:.0} us, down by row {:.0} ({:.0}-{:.0}), by column {:.0} ({:.0}-{:.0}): {:.2}x; up + down {:.0} -> {:.0} us ({:+.0} %)",
                100.0 * nz, m[0][1], m[1][1], m[1][0], m[1][2], m[2][1], m[2][0], m[2][2], m[1][1] / m[2][1], m[0][1] + m[1][1], m[0][1] + m[2][1], 100.0 * ((m[0][1] + m[2][1]) / (m[0][1] + m[1][1]) - 1.0));
        }
    }

    /// Both steps in one dispatch, as `cpu_picks_rows` runs them: a thread that ends an expert's last up chunk hands out its
    /// down chunks. `by_col`: 128-row tiles by column, else 32 rows by row. The activation of `xs` stands in for the up rows'.
    #[test]
    #[ignore]
    fn probe_layer() {
        use std::sync::atomic::{AtomicBool, Ordering::{AcqRel, Acquire, Release}};
        let env = |n: &str, d: usize| std::env::var(n).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (threads, bank) = (env("NS_THREADS", 12), 360usize);
        rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok();
        let (nl, ur) = (768usize, 4096usize);
        let (rbu, rbd) = (nl / 32 * 17, ur / 32 * 17);
        let mut r = Rng(99);
        let size = nl * rbd;
        let one = weights(&mut r, size);
        let cols = cols_ref(&one, nl, ur);
        let fill = |src: &[u8]| { let mut v = vec![0u8; bank * size]; v.chunks_mut(size).for_each(|c| c.copy_from_slice(src)); v };
        let (up, down, downc) = (fill(&one), fill(&one), fill(&cols));
        let dot = super::super::int_dot(crate::quant::GgmlType::MXFP4).unwrap();
        let lat = act(&mut r, nl, 1000);
        for ne in [4usize, 7, 10] { for keep in [90u64, 140] {
            let xs: Vec<Vec<Q8K>> = (0..ne).map(|_| act(&mut r, ur, keep)).collect();
            let mut ts: [Vec<f64>; 2] = Default::default();
            let mut sums = [0u32; 2];
            for it in 0..1400 {
                let by_col = it % 2 == 1;
                let mut p: Vec<usize> = vec![]; while p.len() < ne { let k = r.next() as usize % bank; if !p.contains(&k) { p.push(k); } }
                let (ga, cd) = (ur / 64, if by_col { ROWS } else { 32 });
                let da = nl / cd;
                let left: Vec<AtomicUsize> = (0..ne).map(|_| AtomicUsize::new(ga)).collect();
                let ready: Vec<AtomicBool> = (0..ne).map(|_| AtomicBool::new(false)).collect();
                let dn: Vec<AtomicUsize> = (0..ne).map(|_| AtomicUsize::new(0)).collect();
                let lists: Vec<std::sync::OnceLock<Active>> = (0..ne).map(|_| Default::default()).collect();
                let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
                let (mut u, mut y) = (vec![0f32; ne * ur], vec![0f32; ne * nl]);
                let (uo, yo) = (u.as_mut_ptr() as usize, y.as_mut_ptr() as usize);
                let t = std::time::Instant::now();
                super::super::on_pool(|| loop {
                    let i = next.fetch_add(1, Relaxed);
                    if i < ne * ga {
                        let (e, c) = (i / ga, i % ga);
                        let w = &up[p[e] * size..][..size];
                        for q in c * 64..(c + 1) * 64 { unsafe { *(uo as *mut f32).add(e * ur + q) = dot(&w[q * rbu..(q + 1) * rbu], &lat); } }
                        if left[e].fetch_sub(1, AcqRel) == 1 {
                            // The activation and its rounding cost both ways the same; only the list is the new way's own.
                            let row = unsafe { std::slice::from_raw_parts_mut((uo as *mut f32).add(e * ur), ur) };
                            for v in row.iter_mut() { *v = if *v > 0.0 { *v * *v } else { 0.0 }; }
                            for b in row.chunks(256) { std::hint::black_box(super::super::quantize_q8k_block(b)); }
                            if by_col { let mut a = Active::default(); a.of(&xs[e], ur); let _ = lists[e].set(a); }
                            ready[e].store(true, Release);
                        }
                        continue;
                    }
                    let mut got = false;
                    for e in 0..ne {
                        if !ready[e].load(Acquire) { continue; }
                        let j = dn[e].fetch_add(1, Relaxed);
                        if j >= da { continue; }
                        let w = &(if by_col { &downc } else { &down })[p[e] * size + j * cd * rbd..][..cd * rbd];
                        let o = unsafe { std::slice::from_raw_parts_mut((yo as *mut f32).add(e * nl + j * cd), cd) };
                        if by_col { rows128(w, &xs[e], lists[e].get().unwrap(), o); } else { for (q, v) in o.iter_mut().enumerate() { *v = dot(&w[q * rbd..(q + 1) * rbd], &xs[e]); } }
                        done.fetch_add(1, Relaxed);
                        got = true;
                        break;
                    }
                    if got { continue; }
                    if done.load(Relaxed) >= ne * da { break; }
                    std::hint::spin_loop();
                });
                let us = t.elapsed().as_secs_f64() * 1e6;
                sums[by_col as usize] = y.iter().fold(0u32, |h, v| h.rotate_left(5) ^ v.to_bits());
                if it >= 200 { ts[by_col as usize].push(us); }
            }
            assert_eq!(sums[0], sums[1], "the two ways differ");
            let q = |v: &mut Vec<f64>, f: f64| { v.sort_by(f64::total_cmp); v[(v.len() as f64 * f) as usize] };
            let m: Vec<[f64; 3]> = ts.iter_mut().map(|v| [q(v, 0.1), q(v, 0.5), q(v, 0.9)]).collect();
            println!("layer, {threads} threads, {ne} experts, {} % not zero: by row {:.0} us ({:.0}-{:.0}), by column {:.0} ({:.0}-{:.0}): {:+.0} %",
                keep / 10, m[0][1], m[0][0], m[0][2], m[1][1], m[1][0], m[1][2], 100.0 * (m[1][1] / m[0][1] - 1.0));
        } }
    }
}
