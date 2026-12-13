//! Eight independent value rows of the 128-wide recurrent state.
//! Each SIMD lane follows the original dot products in increasing key order.
use std::arch::x86_64::*;

#[inline(always)]
fn transpose(v: [__m256; 8]) -> [__m256; 8] {
    // The module is compiled only when AVX2 is a target feature.
    unsafe {
        let pairs: [__m256; 8] = std::array::from_fn(|i| {
            let (a, b) = (v[i & 6], v[(i & 6) + 1]);
            if i % 2 == 0 { _mm256_unpacklo_ps(a, b) } else { _mm256_unpackhi_ps(a, b) }
        });
        let quads: [__m256; 8] = std::array::from_fn(|i| {
            let j = (i & 4) + (i % 4) / 2;
            if i % 2 == 0 { _mm256_shuffle_ps::<0x44>(pairs[j], pairs[j + 2]) }
            else { _mm256_shuffle_ps::<0xee>(pairs[j], pairs[j + 2]) }
        });
        std::array::from_fn(|i| {
            let j = i % 4;
            if i < 4 { _mm256_permute2f128_ps::<0x20>(quads[j], quads[j + 4]) }
            else { _mm256_permute2f128_ps::<0x31>(quads[j], quads[j + 4]) }
        })
    }
}

/// One DeltaNet head. The stored state remains row-major. Transpose only
/// eight rows at a time (4 KiB) and use separate products and sums, so
/// rounding matches both scalar dot products and the intervening update.
pub(super) fn update(
    state: &mut [f32], v: &[f32], k: &[f32], q: &[f32],
    decay: f32, beta: f32, scale: f32, out: &mut [f32; 128],
) {
    const D: usize = 128;
    assert_eq!((state.len(), v.len(), k.len(), q.len()), (D * D, D, D, D));
    // Each tile contains eight complete rows. i and r advance in steps of
    // eight and both D and the number of value rows are multiples of eight.
    // State, v and out need no alignment beyond that of f32.
    unsafe {
        let mut cols = [_mm256_setzero_ps(); D];
        for r in (0..D).step_by(8) {
            let tile = state.as_mut_ptr().add(D * r);
            let mut sk = _mm256_set1_ps(-0.0);
            for i in (0..D).step_by(8) {
                let a = transpose(std::array::from_fn(|j| {
                    _mm256_mul_ps(_mm256_loadu_ps(tile.add(j * D + i)), _mm256_set1_ps(decay))
                }));
                for j in 0..8 {
                    cols[i + j] = a[j];
                    sk = _mm256_add_ps(sk, _mm256_mul_ps(a[j], _mm256_set1_ps(k[i + j])));
                }
            }
            let diff = _mm256_sub_ps(_mm256_loadu_ps(v.as_ptr().add(r)), sk);
            let d = _mm256_mul_ps(_mm256_set1_ps(beta), diff);
            let mut y = _mm256_set1_ps(-0.0);
            for i in (0..D).step_by(8) {
                let mut a = [_mm256_setzero_ps(); 8];
                for j in 0..8 {
                    a[j] = _mm256_add_ps(cols[i + j], _mm256_mul_ps(d, _mm256_set1_ps(k[i + j])));
                    y = _mm256_add_ps(y, _mm256_mul_ps(a[j], _mm256_set1_ps(q[i + j])));
                }
                let rows = transpose(a);
                for j in 0..8 { _mm256_storeu_ps(tile.add(j * D + i), rows[j]); }
            }
            _mm256_storeu_ps(out.as_mut_ptr().add(r), _mm256_mul_ps(y, _mm256_set1_ps(scale)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_and_output_match_after_repeated_updates() {
        let mut s = 617u32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s as i32 as f32) * 1e-10
        };
        let mut state: Vec<f32> = (0..128 * 128).map(|_| next()).collect();
        let mut reference = state.clone();
        for t in 0..12usize {
            let mut input = || -> [f32; 128] { std::array::from_fn(|_| next()) };
            let (q, k, v) = (input(), input(), input());
            let decay = [0.0, 1.0, 0.997, 0.75][t % 4];
            let beta = [0.33, 0.0, 0.93][t % 3];
            let scale = 1.0 / 128f32.sqrt();
            let mut out = [0f32; 128];
            update(&mut state, &v, &k, &q, decay, beta, scale, &mut out);
            for (j, row) in reference.chunks_exact_mut(128).enumerate() {
                for a in row.iter_mut() { *a *= decay; }
                let sk: f32 = row.iter().zip(&k).map(|(x, y)| x * y).sum();
                let d = beta * (v[j] - sk);
                for (a, b) in row.iter_mut().zip(&k) { *a += d * b; }
                let y = row.iter().zip(&q).map(|(x, y)| x * y).sum::<f32>() * scale;
                assert_eq!(out[j].to_bits(), y.to_bits(), "step {t} row {j}");
            }
            for (i, (&x, &y)) in state.iter().zip(&reference).enumerate() {
                assert_eq!(x.to_bits(), y.to_bits(), "step {t} state element {i}");
            }
        }
    }
}
