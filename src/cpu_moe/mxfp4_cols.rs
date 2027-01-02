//! MXFP4 matrices stored by column (`GgmlType::MXFP4Cols`): NemoChonk's down experts, whose activation is mostly zero after
//! the squared ReLU (85 to 91 % of the columns), so that the columns of a zero are not read.
//! 32 columns take the bytes they take by row: first the exponents of all rows, then a column after the other, each whole: 64 bytes for
//! every 128 rows, the low nibbles rows 0..64 and the high ones rows 64..128. So a column that is read lies in one piece: a card fetches
//! 256 bytes at a time, and a CPU the line next to the one it asks for, which here another thread's rows need.
use super::Q8K;
use rayon::prelude::*;
use std::arch::x86_64::*;

pub const ROWS: usize = 128;
/// Columns prefetched ahead of the one computed.
const AHEAD: usize = 12;

/// Whether a matrix of this shape can be stored by column (what `Vk::nemo_down_cols` and `Vk::moe_f8_cols` take), and this
/// process computes with the integer kernels.
pub fn takes(rows: usize, cols: usize) -> bool {
    rows > 0 && rows % ROWS == 0 && cols > 0 && cols % 256 == 0 && cols <= 4096
        && std::env::var_os("STRATA_SCALAR").is_none() && std::env::var_os("STRATA_CPU_REF").is_none()
}

/// The rows of `m` (by row, 17 bytes per 32 columns) turned to columns in place; `buf` is scratch.
pub fn to_cols(m: &mut [u8], cols: usize, buf: &mut Vec<u8>) {
    let rb = cols / 32 * 17;
    let rows = m.len() / rb;
    assert!(cols % 32 == 0 && rows % ROWS == 0 && m.len() == rows * rb);
    buf.clear();
    buf.extend_from_slice(m);
    for (g, o) in m.chunks_exact_mut(17 * rows).enumerate() {
        for t in 0..rows / ROWS {
            let at = |r: usize| (t * ROWS + r) * rb + g * 17;
            for r in 0..ROWS { o[t * ROWS + r] = buf[at(r)]; }
            // 16 rows of each half at a time: byte b of a block holds the codes of columns b (low) and 16 + b (high).
            for q in 0..4 {
                // SAFETY: SSE2 loads of 16 bytes inside `buf` and stores inside `o`, both bounds-checked slices.
                unsafe {
                    let load = |h: usize| transpose(std::array::from_fn(|i| _mm_loadu_si128(buf[at(h * 64 + q * 16 + i) + 1..][..16].as_ptr().cast())));
                    let (a, b, low) = (load(0), load(1), _mm_set1_epi8(15));
                    for c in 0..16 {
                        let lo = _mm_or_si128(_mm_and_si128(a[c], low), _mm_slli_epi16::<4>(_mm_and_si128(b[c], low)));
                        let hi = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(a[c]), low), _mm_andnot_si128(low, b[c]));
                        _mm_storeu_si128(o[rows + c * rows / 2 + t * 64 + q * 16..][..16].as_mut_ptr().cast(), lo);
                        _mm_storeu_si128(o[rows + (16 + c) * rows / 2 + t * 64 + q * 16..][..16].as_mut_ptr().cast(), hi);
                    }
                }
            }
        }
    }
}

/// The most a row of `m` (by row, as `to_cols` takes it) can make of an x between 0 and 1: the larger of its positive and its negative weights' sums, with
/// what rounding them to `moe_i8`'s 8 bits can add. Infinity where a weight is not finite.
pub fn reach(m: &[u8], cols: usize) -> f32 {
    m.chunks_exact(cols / 32 * 17).map(|row| {
        // A code's magnitude in halves; the codes from 8 on are negative.
        // SAFETY: AVX2, which this module is built for; the loads are of the 16 codes of a 17-byte block.
        let [pos, neg] = unsafe {
            let (low, zero) = (_mm256_set1_epi8(15), _mm256_setzero_si256());
            let p = _mm256_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0);
            let n = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 6, 8, 12);
            let mut sum = _mm256_setzero_ps();
            for b in row.chunks_exact(17) {
                let c = _mm_loadu_si128(b[1..].as_ptr().cast());
                let c = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(c), c), low);
                // The sums of eight codes: the positive ones in the even lanes, the negative ones in the odd.
                let s = _mm256_or_si256(_mm256_sad_epu8(_mm256_shuffle_epi8(p, c), zero), _mm256_slli_epi64::<32>(_mm256_sad_epu8(_mm256_shuffle_epi8(n, c), zero)));
                sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_cvtepi32_ps(s), _mm256_set1_ps(f32::from_bits((b[0] as u32) << 23))));
            }
            let v: [f32; 8] = std::mem::transmute(sum);
            [v[0] + v[2] + v[4] + v[6], v[1] + v[3] + v[5] + v[7]]
        };
        // A block more than three binades below the row's largest rounds, each of its 32 values by at most half a step of 2^(top - 131).
        let top = row.iter().step_by(17).copied().max().unwrap_or(0);
        let rounds = row.iter().step_by(17).filter(|&&e| top - e > 3).count();
        let v = pos.max(neg) / 2.0 + rounds as f32 * f32::from_bits((top as u32) << 23);
        if top == 255 || !v.is_finite() { f32::INFINITY } else { v }
    }).fold(0.0, f32::max)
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
    let xq: Vec<(Vec<Q8K>, Active)> = xs.par_iter().map(|x| { let q = super::quantize_q8k(x); let mut a = Active::default(); a.of(&q, cols); (q, a) }).collect();
    let mut y = vec![0f32; xs.len() * rows];
    y.par_chunks_mut(ROWS).enumerate().for_each(|(i, o)| {
        let (t, r) = (i / (rows / ROWS), i % (rows / ROWS));
        rows128(data, rows, r, &xq[t].0, &xq[t].1, o);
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

/// Rows `128 part ..` of the matrix `w` of `rows` rows times the activation `xq` with its columns `a`: the bits of `dotn_mxfp4` a row.
pub fn rows128(w: &[u8], rows: usize, part: usize, xq: &[Q8K], a: &Active, out: &mut [f32]) {
    // The bytes of 32 columns and of one.
    let (group, column) = (17 * rows, rows / 2);
    assert!(out.len() == ROWS && (part + 1) * ROWS <= rows && w.len() == (a.start.len() - 1) * group && xq.len() * 8 >= a.start.len() - 1);
    out.fill(0.0);
    unsafe {
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast()));
        let (low, half) = (_mm256_set1_epi8(15), _mm256_set1_ps(crate::quant::mxfp4_scale(127)));
        // These rows' exponents and their piece of the columns in the first 32 columns.
        let (exps, cols) = (w.as_ptr().add(part * ROWS), w.as_ptr().add(rows + part * 64));
        let ahead = AHEAD;
        for g in 0..a.start.len() - 1 {
            let (s, e) = (a.start[g] as usize, a.start[g + 1] as usize);
            if s == e { continue; }
            // The columns a few steps on, which no hardware prefetcher can guess.
            let mut pg = g;
            for k in if g == 0 { s } else { s + ahead }..(e + ahead).min(a.cols.len()) {
                while a.start[pg + 1] as usize <= k { pg += 1; }
                let p = exps.add(pg * group);
                _mm_prefetch::<_MM_HINT_T0>(cols.add(pg * group + a.cols[k].0 as usize * column).cast());
                if k == a.start[pg] as usize { _mm_prefetch::<_MM_HINT_T0>(p.cast()); _mm_prefetch::<_MM_HINT_T0>(p.add(64).cast()); }
            }
            let (t, tc) = (exps.add(g * group), cols.add(g * group));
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
                                let x = _mm256_loadu_si256(tc.add(c as usize * column + 32 * v).cast());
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

    struct Rng(u64);
    impl Rng { fn next(&mut self) -> u64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; self.0 } }

    /// `reach` against the 8-bit weights themselves: never below what they can sum to, and close to it.
    #[test]
    fn reach_bounds_the_rounded_rows() {
        let (mut rng, cols) = (Rng(0x9E3779B97F4A7C15), 4096);
        for spread in [1, 4, 12] {
            let m: Vec<u8> = (0..32 * cols / 32 * 17).map(|i| if i % 17 > 0 { rng.next() as u8 } else { (118 + rng.next() % spread) as u8 }).collect();
            let want = m.chunks_exact(cols / 32 * 17).map(|row| {
                let top = row.iter().step_by(17).map(|&e| e as i32).max().unwrap();
                let mut s = [0f64; 2];
                for b in row.chunks_exact(17) { for c in b[1..].iter().flat_map(|&c| [c & 15, c >> 4]) {
                    let v = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(c & 7) as usize] * 16.0 * 2f64.powi(b[0] as i32 - top);
                    s[(c >> 3) as usize] += v.round_ties_even() * 2f64.powi(top - 131);
                } }
                s[0].max(s[1])
            }).fold(0.0, f64::max);
            let got = reach(&m, cols) as f64;
            assert!(got >= want * (1.0 - 1e-6) && got <= want * 1.1, "spread {spread}: {got} for {want}");
        }
        let mut m = vec![0u8; 17 * 128];
        m[17] = 255;
        assert_eq!(reach(&m, cols), f32::INFINITY);
    }

    /// `to_cols` a code at a time, from its definition.
    fn cols_ref(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
        assert!(rows % ROWS == 0 && cols % 32 == 0);
        let (rb, ng) = (cols / 32 * 17, cols / 32);
        let mut out = vec![0u8; src.len()];
        for t in 0..rows / ROWS {
            for g in 0..ng {
                let o = &mut out[g * 17 * rows..][..17 * rows];
                for r in 0..ROWS {
                    let b = &src[(t * ROWS + r) * rb + g * 17..][..17];
                    o[t * ROWS + r] = b[0];
                    for c in 0..32 {
                        let v = if c < 16 { b[1 + c] & 15 } else { b[1 + c - 16] >> 4 };
                        o[rows + c * rows / 2 + t * 64 + r % 64] |= v << (4 * (r / 64));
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
                rows128(&c, rows, t, &x, &a, &mut o);
                for i in 0..ROWS { let k = t * ROWS + i; assert_eq!(o[i].to_bits(), dot(&w[k * rb..(k + 1) * rb], &x).to_bits(), "keep {keep}, row {k}"); }
            }
        }
    }
}
