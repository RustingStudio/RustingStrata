//! Host MXFP4 experts. Transpose the activation once so a VNNI dot produces
//! two adjacent i32 lanes per 32-weight block, with no cross-block reduction.

use super::{Q8K, avx2, quantize_q8k};
use rayon::prelude::*;
use std::arch::x86_64::*;

struct Packed(Vec<Q8K>);

fn pack(x: &[f32]) -> Packed {
    let mut blocks = quantize_q8k(x);
    for block in &mut blocks {
        let q = block.qs;
        // Four vectors, each holding the same eight positions from all eight blocks.
        for (j, dst) in block.qs.chunks_exact_mut(64).enumerate() {
            for (lane, src) in dst.chunks_exact_mut(8).zip(q.chunks_exact(32)) {
                lane.copy_from_slice(&src[j * 8..][..8]);
            }
        }
    }
    Packed(blocks)
}

/// Called only for a host matrix eligible for integer dots. Leave short final
/// Q8K blocks and CPUs without VBMI/VNNI on the general path.
pub(crate) fn rows(data: &[u8], rows: usize, cols: usize, scale: f32, xs: &[&[f32]]) -> Option<Vec<f32>> {
    if cols == 0
        || cols % 256 != 0
        || xs.is_empty()
        || !avx2::has_avx512_tq()
        || std::env::var_os("STRATA_SCALAR").is_some()
        || xs.iter().any(|x| x.len() != cols)
    {
        return None;
    }
    let stride = cols / 32 * 17;
    let data = &data[..rows * stride];
    let n = xs.len();
    if rows == 0 {
        return Some(Vec::new());
    }
    let mut out = vec![0.0; rows * n];
    // SAFETY: has_avx512_tq checks the target features before dispatch.
    if let [x] = xs {
        let input = pack(x);
        out.par_chunks_mut(32).enumerate().for_each(|(tile, dst)| {
            let start = tile * 32 * stride;
            unsafe {
                decode_tile(&data[start..], stride, &input, scale, dst);
            }
        });
        return Some(out);
    }
    let inputs: Vec<_> = xs.iter().map(|x| pack(x)).collect();
    out.par_chunks_mut(32 * n).enumerate().for_each(|(tile, dst)| {
        let start = tile * 32 * stride;
        unsafe {
            prefill_tile(&data[start..], stride, &inputs, scale, dst);
        }
    });
    let mut tokens = vec![0.0; out.len()];
    tokens.par_chunks_mut(rows).enumerate().for_each(|(t, dst)| {
        for (v, row) in dst.iter_mut().zip(out.chunks_exact(n)) {
            *v = row[t];
        }
    });
    Some(tokens)
}

// Keep the runtime feature boundary outside the decode loop so the compiler
// can reuse the shuffle constants across all rows of a tile.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
unsafe fn decode_tile(data: &[u8], stride: usize, input: &Packed, scale: f32, dst: &mut [f32]) {
    // Keep four independent sums in flight. All four rows reuse the same
    // activation bytes and block sums without reassociating the float adds.
    let mut chunks = dst.chunks_exact_mut(4);
    let mut weights = data;
    for group in &mut chunks {
        let (four, rest) = weights.split_at(4 * stride);
        let sums = unsafe { dot::<4, 1>(four, stride, [input]) };
        for (v, [sum]) in group.iter_mut().zip(sums) {
            *v = sum * scale;
        }
        weights = rest;
    }
    for (v, row) in chunks.into_remainder().iter_mut().zip(weights.chunks_exact(stride)) {
        *v = unsafe { dot::<1, 1>(row, stride, [input])[0][0] } * scale;
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
unsafe fn prefill_tile(data: &[u8], stride: usize, inputs: &[Packed], scale: f32, dst: &mut [f32]) {
    for (ys, row) in dst.chunks_exact_mut(inputs.len()).zip(data.chunks_exact(stride)) {
        for (x, y) in inputs.chunks(4).zip(ys.chunks_mut(4)) {
            unsafe {
                match x {
                    [a, b, c, d] => y.copy_from_slice(&dot::<1, 4>(row, stride, [a, b, c, d])[0]),
                    [a, b, c] => y.copy_from_slice(&dot::<1, 3>(row, stride, [a, b, c])[0]),
                    [a, b] => y.copy_from_slice(&dot::<1, 2>(row, stride, [a, b])[0]),
                    [a] => y[0] = dot::<1, 1>(row, stride, [a])[0][0],
                    _ => unreachable!(),
                }
            }
            for v in y {
                *v *= scale;
            }
        }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
#[inline]
unsafe fn dot<const R: usize, const N: usize>(data: &[u8], stride: usize, xs: [&Packed; N]) -> [[f32; N]; R] {
    let mut rows = [&[][..]; R];
    for (r, row) in rows.iter_mut().enumerate() {
        *row = data[r * stride..][..stride].as_chunks::<136>().0;
    }
    let mut out = [[0.0; N]; R];
    // SAFETY: each weight slice has 136 bytes (last load at 72), qs has
    // four 64-byte vectors and bs has 16 i16 sums. All loads are unaligned.
    unsafe {
        // VNNI takes unsigned weights. Bias by 16 and subtract 16 times the original
        // activation sums below. The repeated table makes only the low nibble significant.
        let lut = _mm512_add_epi8(
            _mm512_set1_epi8(16),
            _mm512_broadcast_i32x4(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast())),
        );
        // Each half contains four 17-byte blocks. Gather the first eight code bytes
        // from each, skipping its exponent. For the next eight, move the loads
        // and indices forward by four each to stay inside the 136-byte group.
        let idx: [u8; 64] = std::array::from_fn(|i| (i % 8 + 17 * ((i / 8) % 4) + 1 + 64 * (i / 32)) as u8);
        let ix = _mm512_loadu_si512(idx.as_ptr().cast());
        let ix2 = _mm512_add_epi8(ix, _mm512_set1_epi8(4));
        // Exponent offsets 0,17,34,51 in each of the two source vectors.
        let sel = _mm512_setr_epi64(0x7362514033221100, 0, 0, 0, 0, 0, 0, 0);
        for i in 0..stride / 136 {
            for (row, sums) in rows.iter().zip(&mut out) {
                let b = &row[i];
                let left = _mm512_loadu_si512(b.as_ptr().cast());
                let right = _mm512_loadu_si512(b[68..].as_ptr().cast());
                let a = _mm512_permutex2var_epi8(left, ix, right);
                let b1 = _mm512_permutex2var_epi8(
                    _mm512_loadu_si512(b[4..].as_ptr().cast()),
                    ix2,
                    _mm512_loadu_si512(b[72..].as_ptr().cast()),
                );
                let unpack = |p| _mm512_permutexvar_epi8(p, lut);
                let w = [
                    unpack(a),
                    unpack(b1),
                    unpack(_mm512_srli_epi16::<4>(a)),
                    unpack(_mm512_srli_epi16::<4>(b1)),
                ];
                let e = _mm256_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_permutex2var_epi8(left, sel, right)));
                // mxfp4_scale, including the two subnormal exponents.
                let normal = _mm256_slli_epi32::<23>(_mm256_sub_epi32(e, _mm256_set1_epi32(1)));
                let small = _mm256_sllv_epi32(_mm256_set1_epi32(0x0020_0000), e);
                let d = _mm256_castsi256_ps(_mm256_blendv_epi8(
                    normal,
                    small,
                    _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e),
                ));
                for (sum, x) in sums.iter_mut().zip(xs) {
                    let y = &x.0[i];
                    let dot =
                        |j: usize, t| _mm512_dpbusd_epi32(t, w[j], _mm512_loadu_si512(y.qs[j * 64..].as_ptr().cast()));
                    let z = _mm512_setzero_si512();
                    let t = _mm512_add_epi32(dot(1, dot(0, z)), dot(3, dot(2, z)));
                    let dots = _mm256_add_epi32(
                        _mm512_cvtepi64_epi32(t),
                        _mm512_cvtepi64_epi32(_mm512_srli_epi64::<32>(t)),
                    );
                    let corr = _mm256_madd_epi16(_mm256_loadu_si256(y.bs.as_ptr().cast()), _mm256_set1_epi16(16));
                    let v = _mm256_mul_ps(
                        _mm256_set1_ps(y.d),
                        _mm256_mul_ps(d, _mm256_cvtepi32_ps(_mm256_sub_epi32(dots, corr))),
                    );
                    // Add the scaled block results in the same order as the scalar kernel.
                    let mut terms = [0.0; 8];
                    _mm256_storeu_ps(terms.as_mut_ptr(), v);
                    for t in terms {
                        *sum += t;
                    }
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_experts_match_original_including_tail_tiles() {
        if !avx2::has_avx512_tq() || std::env::var_os("STRATA_SCALAR").is_some() {
            return;
        }
        let reference = super::super::affine_dot1::<false>(crate::quant::GgmlType::MXFP4).unwrap();
        for cols in [256, 768, 4096] {
            let stride = cols / 32 * 17;
            let mut data = vec![0; 35 * stride];
            let mut state = 17u64;
            for b in data.chunks_exact_mut(17) {
                for q in &mut b[1..] {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *q = (state >> 32) as u8;
                }
                b[0] = 110 + (state % 20) as u8;
            }
            for (i, b) in data[..stride].chunks_exact_mut(17).enumerate() {
                b[0] = (i % 3) as u8;
            }
            let xs: Vec<Vec<f32>> = (0..9)
                .map(|t| {
                    (0..cols)
                        .map(|i| {
                            if t == 8 {
                                0.0
                            } else {
                                ((i * 37 + t * 13) % 251) as f32 - 125.0
                            }
                        })
                        .collect()
                })
                .collect();
            let refs: Vec<_> = xs.iter().map(Vec::as_slice).collect();
            let mut want = Vec::new();
            for x in &xs {
                let q = quantize_q8k(x);
                for r in data.chunks_exact(stride) {
                    want.push((reference(r, &q) * 0.8125).to_bits());
                }
            }
            for n in 1..=9 {
                let got = rows(&data, 35, cols, 0.8125, &refs[..n]).unwrap();
                assert_eq!(
                    got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
                    want[..35 * n],
                    "cols={cols}, n={n}"
                );
            }
        }
    }

    #[test]
    fn partial_blocks_fall_back() {
        assert!(rows(&[0; 17], 1, 32, 1.0, &[&[0.0; 32]]).is_none());
    }
}
