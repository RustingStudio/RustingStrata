//! Partial Q8_K block dispatch and batched matmul helpers for widths divisible by a
//! quantization block (e.g. 896) but not by 256.

use super::{AffineDot, Q8K, affine_block_elems, affine_dot1, affine_kernel, matmul_q8k_with_dot4, q8o};
use crate::quant::GgmlType;
use crate::weights::Tensor;

/// True when `ty` and `cols` need partial Q8K block handling (divisible by quant block size, not 256).
pub(crate) fn partial_q8k_eligible(ty: GgmlType, cols: usize) -> bool {
    affine_block_elems(ty).is_some_and(|elems| cols % elems == 0 && cols % 256 != 0)
}

pub(crate) fn partial_block_dot(ty: GgmlType) -> Option<fn(&[u8], &[Q8K]) -> f32> {
    if q8o::q8o_simd_enabled() {
        return affine_dot1::<true>(ty);
    }
    affine_dot1::<false>(ty)
}

pub(crate) fn partial_block_dot4(ty: GgmlType) -> Option<AffineDot<4>> {
    if q8o::q8o_simd_enabled() {
        return affine_kernel::<4, true>(ty);
    }
    affine_kernel::<4, false>(ty)
}

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn matmul_q8k_partial(t: &Tensor, xq: &[Vec<Q8K>], dot: fn(&[u8], &[Q8K]) -> f32) -> Vec<Vec<f32>> {
    matmul_q8k_with_dot4(t, xq, dot, partial_block_dot4(t.ty))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_moe::{matvec_q8k, quantize_q8k};
    use half::f16;

    #[test]
    fn partial_q8k_rows_match_dequantized_reference() {
        let (rows, cols, count) = (3usize, 896usize, 5usize);
        for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0] {
            let rb = ty.row_bytes(cols as u64);
            let mut data: Vec<u8> = (0..rows * rb).map(|i| (i * 37 % 251) as u8).collect();
            for block in data.chunks_exact_mut(ty.block_bytes()) {
                block[..2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
            }
            let t = Tensor { ty, cols, rows, data: &data, scale: 1.25 };
            let inputs: Vec<Vec<Q8K>> = (0..count).map(|j| quantize_q8k(
                &(0..cols).map(|i| ((i * 13 + j * 17) % 97) as f32 / 37.0 - 1.0).collect::<Vec<_>>()
            )).collect();
            let dot = partial_block_dot(ty).unwrap();
            let batch = matmul_q8k_partial(&t, &inputs, dot);
            for (j, input) in inputs.iter().enumerate() {
                let mut one = vec![0.0; rows];
                matvec_q8k(&t, input, &mut one, dot);
                for r in 0..rows {
                    let mut w = vec![0.0; cols];
                    crate::quant::dequant_row(ty, &data[r * rb..(r + 1) * rb], &mut w);
                    let want: f64 = w.iter().enumerate().map(|(i, &v)| {
                        f64::from(v) * f64::from(input[i / 256].d) * f64::from(input[i / 256].qs[i % 256])
                    }).sum::<f64>() * f64::from(t.scale);
                    assert!((f64::from(one[r]) - want).abs() < 1e-4 * want.abs().max(1.0));
                    assert_eq!(batch[j][r].to_bits(), one[r].to_bits(), "{} row {r} input {j}", ty.name());
                }
            }
        }
    }

    #[test]
    fn partial_q8k_high_amplitude_matches_dequantized_reference() {
        let (rows, cols) = (3usize, 896usize);
        let act: Vec<f32> = (0..cols).map(|i| (((i * 29) % 97) as f32 / 48.5 - 1.0) * 3.0e5).collect();
        let xq = quantize_q8k(&act);
        for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0] {
            let rb = ty.row_bytes(cols as u64);
            let mut data: Vec<u8> = (0..rows * rb).map(|i| (i * 41 + 9) as u8).collect();
            for block in data.chunks_exact_mut(ty.block_bytes()) {
                block[..2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
            }
            let t = Tensor { ty, cols, rows, data: &data, scale: 1.25 };
            let dot = partial_block_dot(ty).unwrap();
            let batch = matmul_q8k_partial(&t, std::slice::from_ref(&xq), dot);
            for r in 0..rows {
                let mut w = vec![0.0; cols];
                crate::quant::dequant_row(ty, &data[r * rb..(r + 1) * rb], &mut w);
                let want: f64 = w.iter().enumerate().map(|(i, &v)| {
                    f64::from(v) * f64::from(xq[i / 256].d) * f64::from(xq[i / 256].qs[i % 256])
                }).sum::<f64>() * f64::from(t.scale);
                assert!((f64::from(batch[0][r]) - want).abs() <= 1e-4 * want.abs().max(1.0), "{} row {r}", ty.name());
            }
        }
    }
}
