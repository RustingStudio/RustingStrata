//! Reusable precision-selectable CPU reductions for RMSNorm and Softmax.
//!
//! # Numerical reference
//!
//! The [`ReductionPrecision::Fp64Accum`] variants follow the CPU reference
//! reduction contract of `llama.cpp` commit `7b923e6` (`ggml-org/llama.cpp`):
//!
//! - `ggml_compute_forward_rms_norm_f32` (`ggml/src/ggml-cpu/ops.cpp`):
//!   FP32 inputs, weights, epsilon, and outputs; `ggml_float` (`double`)
//!   accumulation of squared elements and mean before computing the inverse
//!   RMS scale factor.
//! - `ggml_compute_forward_soft_max_f32` (`ggml/src/ggml-cpu/ops.cpp`),
//!   `ggml_vec_soft_max_f32` (`ggml/src/ggml-cpu/vec.h`,
//!   `ggml/src/ggml-cpu/vec.cpp`), and `ggml_vec_scale_f32`
//!   (`ggml/src/ggml-cpu/vec.h`):
//!   FP32 inputs/outputs and `expf(x[i] - max)` values, `ggml_float`
//!   (`double`) accumulation of the partition sum, `1.0 / sum` reciprocal in
//!   `f64`, then a single cast to `f32` for the scaling pass.
//!
//! # Notice
//!
//! `llama.cpp` / `ggml` is distributed under the MIT License
//! (Copyright (c) 2023-2024 The ggml authors; Copyright (c) 2023-2026
//! Georgi Gerganov and contributors). Only the mathematical reduction
//! specification is referenced here; RustingStrata remains governed by
//! `LICENSE.md` (Section 7 covers third-party components).

/// Precision policy for scalar CPU reductions.
///
/// [`ReductionPrecision::Fp32`] is the default and delegates directly to the
/// existing operators in [`crate::ops`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub enum ReductionPrecision {
    /// Existing RustingStrata FP32 accumulation path (default).
    #[default]
    Fp32,
    /// FP64 reduction accumulation with FP32 inputs, weights, and outputs.
    Fp64Accum,
}

/// Programmatic precision selection for reusable CPU reductions.
///
/// Intended for callers (such as future model-specific integrations) that want
/// to opt into FP64 accumulation per operator without altering global defaults.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Hash)]
pub struct ReductionPolicy {
    /// Precision for RMSNorm sum-of-squares accumulation and scale factor.
    pub rms_norm: ReductionPrecision,
    /// Precision for MoE router softmax normalization.
    pub router_softmax: ReductionPrecision,
    /// Precision for attention softmax normalization (prefill and decode).
    pub attn_softmax: ReductionPrecision,
}

impl ReductionPolicy {
    /// Default policy preserving existing FP32 reduction behavior.
    pub const FP32: Self = Self {
        rms_norm: ReductionPrecision::Fp32,
        router_softmax: ReductionPrecision::Fp32,
        attn_softmax: ReductionPrecision::Fp32,
    };

    /// Policy enabling FP64 accumulation for RMSNorm, router softmax, and attention softmax.
    pub const FP64_ACCUM: Self = Self {
        rms_norm: ReductionPrecision::Fp64Accum,
        router_softmax: ReductionPrecision::Fp64Accum,
        attn_softmax: ReductionPrecision::Fp64Accum,
    };
}

/// Computes the RMSNorm inverse scale factor `1 / sqrt(mean(x^2) + eps)` using
/// FP64 accumulation over `x` (widening each element before squaring so extreme
/// finite `f32` values do not prematurely overflow or underflow).
///
/// Inputs and return value remain `f32`.
#[inline]
pub fn rms_norm_scale_fp64(x: &[f32], eps: f32) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for &v in x {
        let vd = v as f64;
        sum += vd * vd;
    }
    let mean = sum / x.len() as f64;
    (1.0f64 / (mean + eps as f64).sqrt()) as f32
}

/// RMSNorm with FP64 sum-of-squares accumulation and mean/scale computation.
///
/// Caller contract: `x.len() == w.len() && x.len() == out.len()` (enforced via `debug_assert_eq!`;
/// `out.iter_mut().zip(x).zip(w)` otherwise stops at the shortest slice, matching `crate::ops::rms_norm`).
/// Preserves FP32 inputs (`x`), weights (`w`), epsilon (`eps`), and outputs (`out`),
/// and preserves the existing `v * scale * w` output multiply order.
pub fn rms_norm_fp64(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len(), "rms_norm_fp64: x and w length mismatch");
    debug_assert_eq!(x.len(), out.len(), "rms_norm_fp64: x and out length mismatch");
    let s = rms_norm_scale_fp64(x, eps);
    for ((o, &v), &wv) in out.iter_mut().zip(x).zip(w) {
        *o = v * s * wv;
    }
}

/// RMSNorm dispatching through `precision`, preserving [`crate::ops::rms_norm`]
/// bit-for-bit when `precision == ReductionPrecision::Fp32`.
#[inline]
pub fn rms_norm_with(x: &[f32], w: &[f32], eps: f32, out: &mut [f32], precision: ReductionPrecision) {
    match precision {
        ReductionPrecision::Fp32 => super::rms_norm(x, w, eps, out),
        ReductionPrecision::Fp64Accum => rms_norm_fp64(x, w, eps, out),
    }
}

#[inline]
fn softmax_fp64_inner(x: &mut [f32], sink: Option<f32>) {
    if x.is_empty() {
        return;
    }
    let init = sink.unwrap_or(f32::NEG_INFINITY);
    let max = x.iter().copied().fold(init, f32::max);
    if max == f32::NEG_INFINITY {
        x.fill(0.0);
        return;
    }
    let mut sum = sink.map_or(0.0f64, |s| (s - max).exp() as f64);
    for v in x.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e as f64;
    }
    let inv = (1.0f64 / sum) as f32;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Softmax with FP64 accumulation of the partition sum and `f64` reciprocal.
///
/// Mirrors `ggml_vec_soft_max_f32` (`expf(x[i] - max)` accumulated in `double`)
/// followed by `1.0 / sum` cast once to `f32` for `ggml_vec_scale_f32`.
pub fn softmax_fp64(x: &mut [f32]) {
    softmax_fp64_inner(x, None);
}

/// Attention-sink softmax with FP64 accumulation of the partition sum and `f64` reciprocal.
///
/// `sink == None` behaves identically to [`softmax_fp64`].
pub fn softmax_sink_fp64(x: &mut [f32], sink: Option<f32>) {
    softmax_fp64_inner(x, sink);
}

/// Softmax dispatching through `precision`, preserving [`crate::ops::softmax`]
/// bit-for-bit when `precision == ReductionPrecision::Fp32`.
#[inline]
pub fn softmax_with(x: &mut [f32], precision: ReductionPrecision) {
    match precision {
        ReductionPrecision::Fp32 => super::softmax(x),
        ReductionPrecision::Fp64Accum => softmax_fp64(x),
    }
}

/// Attention-sink softmax dispatching through `precision`, preserving
/// [`crate::ops::softmax_sink`] bit-for-bit when `precision == ReductionPrecision::Fp32`.
#[inline]
pub fn softmax_sink_with(x: &mut [f32], sink: Option<f32>, precision: ReductionPrecision) {
    match precision {
        ReductionPrecision::Fp32 => super::softmax_sink(x, sink),
        ReductionPrecision::Fp64Accum => softmax_sink_fp64(x, sink),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_rms_norm_f64(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let sum: f64 = x.iter().map(|&v| {
            let d = v as f64;
            d * d
        }).sum();
        let scale = (1.0f64 / (sum / x.len() as f64 + eps as f64).sqrt()) as f32;
        x.iter().zip(w).map(|(&v, &wv)| v * scale * wv).collect()
    }

    fn reference_softmax_f64(x: &[f32], sink: Option<f32>) -> Vec<f32> {
        let max = x.iter().copied().fold(sink.unwrap_or(f32::NEG_INFINITY), f32::max);
        let mut exps: Vec<f32> = x.iter().map(|&v| (v - max).exp()).collect();
        let mut sum: f64 = sink.map_or(0.0, |s| (s - max).exp() as f64);
        for &e in &exps {
            sum += e as f64;
        }
        let inv = (1.0f64 / sum) as f32;
        for e in &mut exps {
            *e *= inv;
        }
        exps
    }

    #[test]
    fn default_policy_is_fp32_and_preserves_existing_bits() {
        let policy = ReductionPolicy::default();
        assert_eq!(policy, ReductionPolicy::FP32);
        assert_eq!(policy.rms_norm, ReductionPrecision::Fp32);
        assert_eq!(policy.router_softmax, ReductionPrecision::Fp32);
        assert_eq!(policy.attn_softmax, ReductionPrecision::Fp32);

        let x: Vec<f32> = (0..128).map(|i| (i as f32 * 0.13).sin()).collect();
        let w: Vec<f32> = (0..128).map(|i| 0.5 + (i as f32 * 0.07).cos()).collect();
        let mut out_default = vec![0.0f32; x.len()];
        let mut out_policy = vec![0.0f32; x.len()];
        super::super::rms_norm(&x, &w, 1e-6, &mut out_default);
        rms_norm_with(&x, &w, 1e-6, &mut out_policy, policy.rms_norm);
        assert_eq!(
            out_default.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            out_policy.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );

        let mut sm_default = x.clone();
        let mut sm_policy = x.clone();
        super::super::softmax(&mut sm_default);
        softmax_with(&mut sm_policy, policy.router_softmax);
        assert_eq!(
            sm_default.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            sm_policy.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );

        let mut ss_default = x.clone();
        let mut ss_policy = x;
        super::super::softmax_sink(&mut ss_default, Some(0.4));
        softmax_sink_with(&mut ss_policy, Some(0.4), policy.attn_softmax);
        assert_eq!(
            ss_default.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            ss_policy.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn rms_norm_fp64_matches_reference_for_ordinary_inputs() {
        let x: Vec<f32> = (0..256).map(|i| ((i as f32) - 128.0) * 0.03125).collect();
        let w: Vec<f32> = (0..256).map(|i| 0.75 + (i as f32 * 0.05).sin() * 0.25).collect();
        let eps = 1e-5;
        let want = reference_rms_norm_f64(&x, &w, eps);
        let mut got = vec![0.0f32; x.len()];
        rms_norm_with(&x, &w, eps, &mut got, ReductionPrecision::Fp64Accum);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn rms_norm_fp64_handles_extreme_values_without_overflow_or_underflow() {
        // Values whose f32 square overflows to +inf (1e20^2 = 1e40 > f32::MAX).
        let huge = vec![1e20f32; 8];
        let ones = vec![1.0f32; 8];
        let mut got_huge = vec![0.0f32; 8];
        rms_norm_fp64(&huge, &ones, 1e-6, &mut got_huge);
        for &v in &got_huge {
            assert!(v.is_finite(), "expected finite output for huge input, got {v}");
            assert!((v - 1.0).abs() < 1e-6, "expected ~1.0, got {v}");
        }

        // Values whose f32 square underflows to 0.0 (1e-25^2 = 1e-50).
        let tiny = vec![1e-25f32; 8];
        let mut got_tiny = vec![0.0f32; 8];
        rms_norm_fp64(&tiny, &ones, 0.0, &mut got_tiny);
        for &v in &got_tiny {
            assert!(v.is_finite(), "expected finite output for tiny input, got {v}");
            assert!((v - 1.0).abs() < 1e-6, "expected ~1.0, got {v}");
        }

        // All zeros with positive eps must produce zeros cleanly.
        let zeros = vec![0.0f32; 16];
        let ones_16 = vec![1.0f32; 16];
        let mut got_zero = vec![1.0f32; 16];
        rms_norm_fp64(&zeros, &ones_16, 1e-6, &mut got_zero);
        assert!(got_zero.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn rms_norm_fp64_avoids_long_reduction_saturation() {
        // After accumulating a single 1.0, adding 1e-8^2 or small terms in f32 loses precision.
        // With 16_384 elements of 1e-3 preceded by 16.0:
        //   f32 sum saturates when adding 1e-6 to 256.0? Better: 1e4^2 = 1e8, then 1_000_000 * 1.0^2.
        let mut x = vec![1.0f32; 1_000_001];
        x[0] = 1e4; // 1e8 in f64; adding 1.0 to 1e8 in f32 drops every single 1.0 term!
        let w = vec![1.0f32; x.len()];
        let mut got_f32 = vec![0.0f32; x.len()];
        let mut got_f64 = vec![0.0f32; x.len()];
        super::super::rms_norm(&x, &w, 0.0, &mut got_f32);
        rms_norm_fp64(&x, &w, 0.0, &mut got_f64);

        let exact_mean = (1e8f64 + 1_000_000.0f64) / x.len() as f64;
        let exact_zero = (1e4f64 / exact_mean.sqrt()) as f32;
        let err_f64 = (got_f64[0] - exact_zero).abs();
        let err_f32 = (got_f32[0] - exact_zero).abs();
        assert!(err_f64 < 1e-3, "fp64 error too large: {err_f64}");
        assert!(err_f64 < err_f32, "expected fp64 ({err_f64}) < fp32 ({err_f32})");
    }

    #[test]
    fn softmax_fp64_matches_reference_and_sums_to_one() {
        let base: Vec<f32> = (0..128).map(|i| (i as f32 * 0.19).sin() * 4.0).collect();
        let want = reference_softmax_f64(&base, None);
        let mut got = base.clone();
        softmax_with(&mut got, ReductionPrecision::Fp64Accum);
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        let sum: f64 = got.iter().map(|&v| v as f64).sum();
        assert!((sum - 1.0).abs() < 1e-6, "sum={sum}");

        // Sink variant: probabilities of visible keys plus sink sum to 1.
        let sink = 3.5f32;
        let want_sink = reference_softmax_f64(&base, Some(sink));
        let mut got_sink = base;
        softmax_sink_with(&mut got_sink, Some(sink), ReductionPrecision::Fp64Accum);
        assert_eq!(
            got_sink.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want_sink.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        );
        assert!(got_sink.iter().all(|&v| v.is_finite() && v >= 0.0));
        let sink_sum: f64 = got_sink.iter().map(|&v| v as f64).sum();
        assert!(sink_sum < 1.0, "expected sink to absorb positive probability mass, got sum={sink_sum}");
    }

    #[test]
    fn softmax_fp64_is_shift_invariant_and_handles_extremes() {
        let base = vec![-2.0f32, -0.5, 0.0, 0.5, 2.0];
        let mut p0 = base.clone();
        let mut p_hi: Vec<f32> = base.iter().map(|&v| v + 1000.0).collect();
        let mut p_lo: Vec<f32> = base.iter().map(|&v| v - 1000.0).collect();
        softmax_fp64(&mut p0);
        softmax_fp64(&mut p_hi);
        softmax_fp64(&mut p_lo);
        for i in 0..base.len() {
            assert_eq!(p0[i].to_bits(), p_hi[i].to_bits());
            assert_eq!(p0[i].to_bits(), p_lo[i].to_bits());
        }

        // All -inf rows return zeros cleanly instead of NaNs.
        let mut neg_inf = vec![f32::NEG_INFINITY; 4];
        softmax_fp64(&mut neg_inf);
        assert!(neg_inf.iter().all(|&v| v == 0.0));

        // Empty slice is a no-op.
        let mut empty: Vec<f32> = Vec::new();
        softmax_fp64(&mut empty);
        assert!(empty.is_empty());
    }

    #[test]
    fn softmax_fp64_preserves_long_reduction_mass() {
        // Large peak followed by many small tails that still carry non-trivial total mass.
        let mut x = vec![-12.0f32; 200_000];
        x[0] = 0.0;
        let mut got_f32 = x.clone();
        let mut got_f64 = x;
        super::super::softmax(&mut got_f32);
        softmax_fp64(&mut got_f64);

        let exact_sum = 1.0f64 + 199_999.0f64 * (-12.0f32).exp() as f64;
        let exact_p0 = (1.0f64 / exact_sum) as f32;
        let err_f64 = (got_f64[0] - exact_p0).abs();
        let err_f32 = (got_f32[0] - exact_p0).abs();
        assert!(err_f64 <= f32::EPSILON, "fp64 error={err_f64}");
        assert!(err_f64 <= err_f32, "expected fp64 ({err_f64}) <= fp32 ({err_f32})");
    }

    #[test]
    fn softmax_fp64_handles_all_equal_and_peaked_inputs() {
        let mut eq = vec![7.0f32; 64];
        softmax_fp64(&mut eq);
        for &v in &eq {
            assert!((v - 1.0 / 64.0).abs() < 1e-7);
        }

        let mut peaked = vec![-100.0f32; 32];
        peaked[17] = 50.0;
        softmax_fp64(&mut peaked);
        assert_eq!(peaked[17], 1.0);
        for (i, &v) in peaked.iter().enumerate() {
            if i != 17 {
                assert_eq!(v, 0.0);
            }
        }
    }

    #[test]
    fn empty_rms_norm_returns_zero_scale_and_no_panic() {
        assert_eq!(rms_norm_scale_fp64(&[], 1e-6), 0.0);
        let mut out = [];
        rms_norm_fp64(&[], &[], 1e-6, &mut out);
    }

    #[test]
    fn fp64_accum_policy_exposes_all_three_operators() {
        let policy = ReductionPolicy::FP64_ACCUM;
        assert_eq!(policy.rms_norm, ReductionPrecision::Fp64Accum);
        assert_eq!(policy.router_softmax, ReductionPrecision::Fp64Accum);
        assert_eq!(policy.attn_softmax, ReductionPrecision::Fp64Accum);
    }
}
