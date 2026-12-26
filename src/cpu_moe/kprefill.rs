//! Opt-in batch K-quant prefill (`STRATA_KPREFILL=1`) with reusable 8-row repacked tiles and
//! generic 1–8 token tail dispatch over upstream `avx2::dotn_*` / `dot4_*` kernels.
//!
//! Independent of Q8_0 activation kernels and model architecture: dispatches solely on
//! tensor format (`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`) and CPU capabilities.

use std::sync::OnceLock;

use rayon::prelude::*;

use super::Q8K;
#[cfg(target_feature = "avx2")]
use super::{AffineDot, avx2, int_dot4_with_policy, KQuantAccumPolicy, uses_avx2_dot};
use crate::quant::GgmlType;
use crate::weights::Tensor;

/// Cached opt-in gate for batched K-quant prefill (`STRATA_KPREFILL=1`). Disabled by default.
#[inline(always)]
pub(super) fn kprefill_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("STRATA_KPREFILL").as_deref() == Ok("1"))
}

/// Cached gate matching `cpu_moe::rows_x8`, avoiding per-chunk environment lookups.
#[cfg(target_feature = "avx2")]
#[inline(always)]
fn x8_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var_os("STRATA_SCALAR").is_none()
            && std::env::var_os("STRATA_AVX512").is_none()
            && std::env::var("STRATA_Q4K_X8").as_deref() != Ok("0")
    })
}

/// Batch K-quant kernels paired with their matching AVX2 single-input kernel.
#[derive(Clone, Copy)]
pub(super) struct KPrefill {
    dot: fn(&[u8], &[Q8K]) -> f32,
    #[cfg(target_feature = "avx2")]
    dot2: AffineDot<2>,
    #[cfg(target_feature = "avx2")]
    dot3: AffineDot<3>,
    #[cfg(target_feature = "avx2")]
    dot4: AffineDot<4>,
    #[cfg(target_feature = "avx2")]
    dot5: Option<AffineDot<5>>,
    #[cfg(target_feature = "avx2")]
    dot6: Option<AffineDot<6>>,
    #[cfg(target_feature = "avx2")]
    dot7: Option<AffineDot<7>>,
    #[cfg(target_feature = "avx2")]
    dot8: Option<AffineDot<8>>,
}

impl KPrefill {
    pub(super) fn new(ty: GgmlType, dot: fn(&[u8], &[Q8K]) -> f32) -> Option<Self> {
        #[cfg(target_feature = "avx2")]
        {
            macro_rules! kernel {
                ($single:ident, $batch:ident, wide = true) => {{
                    if !uses_avx2_dot(dot, avx2::$single) { return None; }
                    Some(Self {
                        dot,
                        dot2: avx2::$batch::<2>,
                        dot3: avx2::$batch::<3>,
                        dot4: int_dot4_with_policy(ty, KQuantAccumPolicy::ScalarOrder)?,
                        dot5: Some(avx2::$batch::<5>),
                        dot6: Some(avx2::$batch::<6>),
                        dot7: Some(avx2::$batch::<7>),
                        dot8: Some(avx2::$batch::<8>),
                    })
                }};
                ($single:ident, $batch:ident, wide = false) => {{
                    if !uses_avx2_dot(dot, avx2::$single) { return None; }
                    Some(Self {
                        dot,
                        dot2: avx2::$batch::<2>,
                        dot3: avx2::$batch::<3>,
                        dot4: int_dot4_with_policy(ty, KQuantAccumPolicy::ScalarOrder)?,
                        // Q5_K carries both `sumi` and `acc` per token; cap at 4 to avoid register spills.
                        dot5: None,
                        dot6: None,
                        dot7: None,
                        dot8: None,
                    })
                }};
            }
            match ty {
                GgmlType::Q2K => kernel!(dot_q2k, dotn_q2k, wide = true),
                GgmlType::Q3K => kernel!(dot_q3k, dotn_q3k, wide = true),
                GgmlType::Q4K => kernel!(dot_q4k, dot4_q4k_n, wide = true),
                GgmlType::Q5K => kernel!(dot_q5k, dotn_q5k, wide = false),
                GgmlType::Q6K => kernel!(dot_q6k, dotn_q6k, wide = true),
                _ => None,
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            let _ = (ty, dot);
            None
        }
    }

    #[cfg(target_feature = "avx2")]
    #[inline(always)]
    fn try_rows_x8(
        ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32], tile: &mut Vec<u8>,
    ) -> bool {
        let n = xq.len();
        // Match the crossover of existing CPU x8 callers.
        let use_x8 = match ty {
            GgmlType::Q4K => n >= 2,
            GgmlType::Q2K | GgmlType::Q3K | GgmlType::Q6K => n >= 8,
            _ => false,
        };
        if !use_x8 || o.len() / n % 8 != 0 || !x8_enabled() {
            return false;
        }
        if avx2::has_avx512_vl() {
            avx2::vl::rows_x8_with_tile::<true>(ty, w, rb, xq, sc, o, tile)
        } else {
            avx2::rows_x8_with_tile::<0, true>(ty, w, rb, xq, sc, o, tile)
        }
    }

    /// Compute `out[row * n + j] = (w_row · xq[j]) * t.scale` for every row in `w`.
    /// Reuses `tile` across chunks when taking the 8-row repacked kernel.
    pub(super) fn rows_slice(
        self, t: &Tensor, w: &[u8], out: &mut [f32], xq: &[Vec<Q8K>], tile: &mut Vec<u8>,
    ) {
        let n = xq.len();
        let rb = t.row_bytes();
        debug_assert!(n > 0 && w.len() % rb == 0 && w.len() / rb * n == out.len());
        #[cfg(target_feature = "avx2")]
        {
            if Self::try_rows_x8(t.ty, w, rb, xq, t.scale, out, tile) {
                return;
            }
            for (row, dst) in w.chunks_exact(rb).zip(out.chunks_exact_mut(n)) {
                self.row_tails(row, dst, t.scale, |i| &xq[i]);
            }
        }
        #[cfg(not(target_feature = "avx2"))]
        {
            let _ = tile;
            for (row, dst) in w.chunks_exact(rb).zip(out.chunks_exact_mut(n)) {
                for (j, y) in dst.iter_mut().enumerate() {
                    *y = (self.dot)(row, &xq[j]) * t.scale;
                }
            }
        }
    }

    #[cfg(target_feature = "avx2")]
    #[inline(always)]
    fn row_tails<'a>(self, row: &[u8], dst: &mut [f32], scale: f32, x: impl Fn(usize) -> &'a [Q8K]) {
        let n = dst.len();
        let mut at = 0;
        // Preserve the existing 4-token fast path for full tiles above 8 tokens.
        while n - at > 8 {
            let vals = (self.dot4)(row, std::array::from_fn(|i| x(at + i)));
            for (y, v) in dst[at..at + 4].iter_mut().zip(vals) {
                *y = v * scale;
            }
            at += 4;
        }
        macro_rules! run_n {
            ($f:expr, $k:expr) => {{
                let vals = $f(row, std::array::from_fn::<_, $k, _>(|i| x(at + i)));
                for (y, v) in dst[at..at + $k].iter_mut().zip(vals) {
                    *y = v * scale;
                }
            }};
        }
        let rem = n - at;
        match rem {
            0 => {}
            1 => dst[at] = (self.dot)(row, x(at)) * scale,
            2 => run_n!(self.dot2, 2),
            3 => run_n!(self.dot3, 3),
            4 => run_n!(self.dot4, 4),
            5 => if let Some(f) = self.dot5 { run_n!(f, 5); } else { run_n!(self.dot4, 4); dst[at + 4] = (self.dot)(row, x(at + 4)) * scale; },
            6 => if let Some(f) = self.dot6 { run_n!(f, 6); } else { run_n!(self.dot4, 4); at += 4; run_n!(self.dot2, 2); },
            7 => if let Some(f) = self.dot7 { run_n!(f, 7); } else { run_n!(self.dot4, 4); at += 4; run_n!(self.dot3, 3); },
            8 => if let Some(f) = self.dot8 { run_n!(f, 8); } else { run_n!(self.dot4, 4); at += 4; run_n!(self.dot4, 4); },
            _ => unreachable!(),
        }
    }
}

/// Optional entry point called from `cpu_moe::matmul_q8k`.
/// Returns `None` when `STRATA_KPREFILL` is disabled or the tensor/kernel is unsupported,
/// preserving exact default behavior with zero per-row overhead.
#[inline(always)]
pub(super) fn try_matmul_q8k(
    t: &Tensor, xq: &[Vec<Q8K>], dot: fn(&[u8], &[Q8K]) -> f32,
) -> Option<Vec<Vec<f32>>> {
    if !kprefill_enabled() || xq.is_empty() {
        return None;
    }
    let batch = KPrefill::new(t.ty, dot)?;
    Some(matmul_q8k_with(batch, t, xq))
}

fn matmul_q8k_with(batch: KPrefill, t: &Tensor, xq: &[Vec<Q8K>]) -> Vec<Vec<f32>> {
    const ROWS: usize = 32;
    let (rb, n) = (t.row_bytes(), xq.len());
    let mut out = vec![0.0; t.rows * n];
    out.par_chunks_mut(ROWS * n).enumerate().for_each_init(Vec::new, |tile, (chunk, dst)| {
        let start = chunk * ROWS * rb;
        let rows = dst.len() / n;
        batch.rows_slice(t, &t.data[start..start + rows * rb], dst, xq, tile);
    });
    (0..n).map(|j| out.chunks_exact(n).map(|r| r[j]).collect()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_moe::{int_dot, matvec_q8k, quantize_q8k};
    use half::f16;

    fn make_kquant_data(ty: GgmlType, rows: usize, cols: usize) -> Vec<u8> {
        let rb = ty.row_bytes(cols as u64);
        let mut data: Vec<u8> = (0..rows * rb).map(|i| (i * 53 + 11) as u8).collect();
        for (r, row) in data.chunks_exact_mut(rb).enumerate() {
            for b in row.chunks_exact_mut(ty.block_bytes()) {
                let d = f16::from_f32(((r % 5) as f32 + 1.0) / 128.0).to_le_bytes();
                match ty {
                    GgmlType::Q2K => { b[80..82].copy_from_slice(&d); b[82..84].copy_from_slice(&d); }
                    GgmlType::Q3K => b[108..110].copy_from_slice(&d),
                    GgmlType::Q4K | GgmlType::Q5K => { b[0..2].copy_from_slice(&d); b[2..4].copy_from_slice(&d); }
                    GgmlType::Q6K => b[208..210].copy_from_slice(&d),
                    _ => unreachable!(),
                }
            }
        }
        data
    }

    #[test]
    fn kprefill_kquant_tails_match_single_dot() {
        let (cols, max_n) = (512usize, 17usize);
        let inputs: Vec<Vec<Q8K>> = (0..max_n).map(|j| {
            quantize_q8k(&(0..cols).map(|i| ((i * 17 + j * 23) % 89) as f32 / 31.0 - 1.2).collect::<Vec<_>>())
        }).collect();
        for rows in [13usize, 16usize] {
            for ty in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
                let Some(dot) = int_dot(ty) else { continue };
                let Some(batch) = KPrefill::new(ty, dot) else { continue };
                let data = make_kquant_data(ty, rows, cols);
                let t = Tensor { ty, cols, rows, data: &data, scale: 1.25 };
                let singles: Vec<Vec<f32>> = inputs.iter().map(|xq| {
                    let mut y = vec![0.0; rows];
                    matvec_q8k(&t, xq, &mut y, dot);
                    y
                }).collect();
                for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17] {
                    let got = matmul_q8k_with(batch, &t, &inputs[..n]);
                    assert_eq!(got.len(), n);
                    for j in 0..n {
                        for r in 0..rows {
                            assert_eq!(
                                got[j][r].to_bits(),
                                singles[j][r].to_bits(),
                                "{} rows={rows} n={n} j={j} r={r}",
                                ty.name(),
                            );
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn kprefill_row_tails_without_x8_match_single_dot() {
        let (rows, cols, max_n) = (10usize, 512usize, 13usize);
        let inputs: Vec<Vec<Q8K>> = (0..max_n).map(|j| {
            quantize_q8k(&(0..cols).map(|i| ((i * 29 + j * 13) % 97) as f32 / 37.0 - 1.1).collect::<Vec<_>>())
        }).collect();
        for ty in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
            let Some(dot) = int_dot(ty) else { continue };
            let Some(batch) = KPrefill::new(ty, dot) else { continue };
            let data = make_kquant_data(ty, rows, cols);
            let t = Tensor { ty, cols, rows, data: &data, scale: 0.75 };
            let singles: Vec<Vec<f32>> = inputs.iter().map(|xq| {
                let mut y = vec![0.0; rows];
                matvec_q8k(&t, xq, &mut y, dot);
                y
            }).collect();
            for n in 1..=max_n {
                let mut out = vec![0.0f32; rows * n];
                for (row, dst) in data.chunks_exact(t.row_bytes()).zip(out.chunks_exact_mut(n)) {
                    batch.row_tails(row, dst, t.scale, |i| &inputs[i]);
                }
                for j in 0..n {
                    for r in 0..rows {
                        assert_eq!(
                            out[r * n + j].to_bits(),
                            singles[j][r].to_bits(),
                            "row_tails {} n={n} j={j} r={r}",
                            ty.name(),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn kprefill_rejects_non_kquant_and_mismatched_dot() {
        if let Some(dot) = int_dot(GgmlType::Q8_0) {
            assert!(KPrefill::new(GgmlType::Q8_0, dot).is_none());
        }
        fn dummy_dot(_: &[u8], _: &[Q8K]) -> f32 { 0.0 }
        for ty in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
            assert!(KPrefill::new(ty, dummy_dot).is_none());
        }
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn kprefill_reuses_tile_buffer_across_groups() {
        let (rows, cols, n) = (16usize, 512usize, 8usize);
        let inputs: Vec<Vec<Q8K>> = (0..n).map(|j| {
            quantize_q8k(&(0..cols).map(|i| ((i * 7 + j * 11) % 53) as f32 / 19.0 - 1.0).collect::<Vec<_>>())
        }).collect();
        let data = make_kquant_data(GgmlType::Q4K, rows, cols);
        let rb = GgmlType::Q4K.row_bytes(cols as u64);
        let mut tile = Vec::new();
        let mut out = vec![0.0f32; 8 * n];
        assert!(avx2::rows_x8_with_tile::<0, true>(GgmlType::Q4K, &data[..8 * rb], rb, &inputs, 1.0, &mut out, &mut tile));
        let ptr_first = tile.as_ptr();
        let cap_first = tile.capacity();
        assert!(cap_first > 0);
        assert!(avx2::rows_x8_with_tile::<0, true>(GgmlType::Q4K, &data[8 * rb..], rb, &inputs, 1.0, &mut out, &mut tile));
        assert_eq!(tile.as_ptr(), ptr_first);
        assert_eq!(tile.capacity(), cap_first);
    }
}
