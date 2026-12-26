//! Reusable Q4_K / Q6_K × Q8_K SIMD FMA accumulation matching the arithmetic
//! order of llama.cpp commit `7b923e60af99239b876f33c192b736623ab573cf`
//! (`ggml/src/ggml-cpu/arch/x86/quants.c`, `ggml_vec_dot_q4_K_q8_K` and
//! `ggml_vec_dot_q6_K_q8_K`).
//!
//! # Arithmetic order
//!
//! Unlike RustingStrata's default scalar-order kernels (which horizontally
//! reduce each superblock's integer partial sums to a single `i32` before
//! adding one `f32` per superblock), llama.cpp's AVX2+FMA kernels accumulate
//! the 8-lane `f32` scaled partial sums in a YMM register (`__m256`) using FMA
//! across all superblocks—and for Q4_K, accumulate the 4-lane `f32` min
//! correction in an XMM register (`__m128`) using FMA—before performing a
//! single horizontal reduction at the end:
//!
//! - **Q4_K**:
//!   - `d = y[i].d * f16_to_f32(x[i].d)`
//!   - `dmin = -y[i].d * f16_to_f32(x[i].dmin)`
//!   - `acc_m = fmadd(dmin, cvtepi32_ps(prod_4), acc_m)`
//!   - `acc = fmadd(d, cvtepi32_ps(sumi_8), acc)`
//!   - `result = hsum_float_8(acc) + hsum_float_4(acc_m)`
//! - **Q6_K**:
//!   - `d = y[i].d * f16_to_f32(x[i].d)`
//!   - `q8sclsub = slli_epi32(madd_epi16(y[i].bs, cvtepi8_epi16(x[i].scales)), 5)`
//!   - `sumi = sub_epi32(sumi, q8sclsub)`
//!   - `acc = fmadd(d, cvtepi32_ps(sumi), acc)`
//!   - `result = hsum_float_8(acc)`
//!
//! # Source reference & license notice
//!
//! Derived from `ggml/src/ggml-cpu/arch/x86/quants.c` in `ggml-org/llama.cpp`
//! at commit `7b923e60af99239b876f33c192b736623ab573cf` (`7b923e6`):
//!
//! ```text
//! MIT License
//! Copyright (c) 2023-2026 The ggml authors
//! ```
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files, subject to the MIT
//! License terms in `ggml-org/llama.cpp` (`LICENSE`).

use crate::quant::GgmlType;

/// Accumulation policy for K-quant (`Q4_K`, `Q6_K`) × `Q8_K` dot products.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KQuantAccumPolicy {
    /// Default RustingStrata behavior: per-superblock integer horizontal
    /// reduction followed by scalar `f32` accumulation across superblocks.
    /// Bit-identical to the scalar reference kernels and packed `rows_x8`.
    #[default]
    ScalarOrder,
    /// SIMD register FMA accumulation across superblocks with a single final
    /// horizontal reduction, matching llama.cpp commit `7b923e6`
    /// (`ggml_vec_dot_q4_K_q8_K` and `ggml_vec_dot_q6_K_q8_K` AVX2+FMA order).
    ///
    /// Falls back to `ScalarOrder` / existing scalar kernels when AVX2+FMA is
    /// unavailable or when `STRATA_SCALAR`, `STRATA_AVX512`, or
    /// `STRATA_CPU_SHARED_INT` selects another backend.
    SimdFma,
}

/// Process-wide default K-quant accumulation policy.
///
/// Defaults to [`KQuantAccumPolicy::ScalarOrder`] to preserve existing
/// numerical behavior. Setting `STRATA_KQUANT_FMA=1` opts into
/// [`KQuantAccumPolicy::SimdFma`] globally through the standard `int_dot` /
/// `int_dot4` / `rows_x8` entry points.
#[inline]
pub fn default_policy() -> KQuantAccumPolicy {
    if std::env::var("STRATA_KQUANT_FMA").as_deref() == Ok("1") {
        KQuantAccumPolicy::SimdFma
    } else {
        KQuantAccumPolicy::ScalarOrder
    }
}

/// Returns `true` when the active target and CPU support the AVX2+FMA K-quant
/// accumulation kernels.
#[inline]
pub fn is_supported() -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        is_x86_feature_detected!("fma")
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        false
    }
}

/// Returns `true` when `ty` has a dedicated SIMD FMA accumulation kernel.
#[inline]
pub const fn supports_type(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q4K | GgmlType::Q6K)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod simd {
    use super::super::{Q8K, avx2, avx_vnni, d16};
    use std::arch::x86_64::*;

    /// Horizontally sum 4 `f32` lanes matching llama.cpp `acc_m` reduction:
    /// `acc_m = add_ps(acc_m, movehl_ps(acc_m, acc_m));`
    /// `acc_m = add_ss(acc_m, movehdup_ps(acc_m));`
    #[inline(always)]
    unsafe fn hsum_f32x4(v: __m128) -> f32 {
        unsafe {
            let s = _mm_add_ps(v, _mm_movehl_ps(v, v));
            _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
        }
    }

    // Keep each four-byte dot in its original lane for the later FP32 FMA.
    #[inline]
    #[target_feature(enable = "avx2,avxvnni")]
    unsafe fn madd_bytes_scaled(acc: __m256i, w: __m256i, q: __m256i, scale: __m256i) -> __m256i {
        unsafe { avx_vnni::dpwssd_fused(acc, _mm256_maddubs_epi16(w, q), scale) }
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub(super) unsafe fn dotn_q4k_vnni<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
        unsafe { dotn_q4k::<T, true>(row, xq) }
    }

    /// Q4_K × `T` Q8_K dot products with SIMD FMA accumulation across
    /// superblocks (`ggml_vec_dot_q4_K_q8_K` AVX2+FMA arithmetic order).
    ///
    /// # Safety
    /// Caller must ensure the CPU supports AVX2 and FMA, plus AVX-VNNI when `VNNI` is true.
    #[inline(always)]
    pub(super) unsafe fn dotn_q4k<const T: usize, const VNNI: bool>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
        unsafe {
            let m4 = _mm256_set1_epi8(0xF);
            let mut acc = [_mm256_setzero_ps(); T];
            let mut acc_m = [_mm_setzero_ps(); T];
            let nb = xq
                .iter()
                .map(|x| x.len())
                .min()
                .unwrap_or(0)
                .min(row.len() / 144);
            for (i, b) in row.chunks_exact(144).take(nb).enumerate() {
                let (sc, mn) = avx2::unpack_k4_sm(&b[4..16]);
                let mins16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(mn as i64));
                let mut sumi = [_mm256_setzero_si256(); T];
                for j in 0..4 {
                    let bits = avx2::ld(b, 16 + 32 * j);
                    let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                    let w0 = _mm256_and_si256(bits, m4);
                    let w1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                    for k in 0..T {
                        let y = xq[k].get_unchecked(i);
                        let q0 = avx2::q8(y, 64 * j);
                        let q1 = avx2::q8(y, 64 * j + 32);
                        sumi[k] = if VNNI {
                            let lo = madd_bytes_scaled(sumi[k], w0, q0, _mm256_set1_epi16(s0 as i16));
                            madd_bytes_scaled(lo, w1, q1, _mm256_set1_epi16(s1 as i16))
                        } else {
                            let lo = avx2::udot32_1(w0, q0, s0);
                            let hi = avx2::udot32_1(w1, q1, s1);
                            _mm256_add_epi32(sumi[k], _mm256_add_epi32(lo, hi))
                        };
                    }
                }
                let d_w = d16(b);
                let dm_w = d16(&b[2..]);
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    let d = y.d * d_w;
                    let dmin = -y.d * dm_w;
                    let q8sums = _mm256_loadu_si256(y.bs.as_ptr().cast::<__m256i>());
                    let q8s = _mm_hadd_epi16(
                        _mm256_castsi256_si128(q8sums),
                        _mm256_extracti128_si256::<1>(q8sums),
                    );
                    let prod = _mm_madd_epi16(mins16, q8s);
                    acc_m[k] = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m[k]);
                    acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
                }
            }
            std::array::from_fn(|k| avx2::hsum(acc[k]) + hsum_f32x4(acc_m[k]))
        }
    }

    /// Two Q4_K rows against one Q8_K activation, sharing activation loads and
    /// bit-identical to `dot_q4k`.
    ///
    /// # Safety
    /// Caller must ensure the CPU supports AVX2 and FMA.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot2_rows_q4k_fma(row0: &[u8], row1: &[u8], xq: &[Q8K]) -> [f32; 2] {
        unsafe {
            let m4 = _mm256_set1_epi8(0xF);
            let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let (mut acc_m0, mut acc_m1) = (_mm_setzero_ps(), _mm_setzero_ps());
            let nb = (row0.len() / 144).min(row1.len() / 144).min(xq.len());
            let (p0, p1) = (row0.as_ptr(), row1.as_ptr());
            for (i, ((b0, b1), y)) in row0
                .chunks_exact(144)
                .zip(row1.chunks_exact(144))
                .zip(xq)
                .take(nb)
                .enumerate()
            {
                if i + 1 < nb {
                    let next_off = (i + 1) * 144;
                    _mm_prefetch(p0.add(next_off).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(p0.add(next_off + 64).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(p1.add(next_off).cast::<i8>(), _MM_HINT_T0);
                    _mm_prefetch(p1.add(next_off + 64).cast::<i8>(), _MM_HINT_T0);
                }
                let (sc0, mn0) = avx2::unpack_k4_sm(&b0[4..16]);
                let (sc1, mn1) = avx2::unpack_k4_sm(&b1[4..16]);
                let (mut sumi0, mut sumi1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                for j in 0..4 {
                    let q0 = avx2::q8(y, 64 * j);
                    let q1 = avx2::q8(y, 64 * j + 32);

                    let bits0 = avx2::ld(b0, 16 + 32 * j);
                    let s00 = ((sc0 >> (16 * j)) & 0xFF) as i32;
                    let s01 = ((sc0 >> (16 * j + 8)) & 0xFF) as i32;
                    let w00 = _mm256_and_si256(bits0, m4);
                    let w01 = _mm256_and_si256(_mm256_srli_epi16(bits0, 4), m4);
                    let p0l = avx2::udot32_1(w00, q0, s00);
                    let p0h = avx2::udot32_1(w01, q1, s01);
                    sumi0 = _mm256_add_epi32(sumi0, _mm256_add_epi32(p0l, p0h));

                    let bits1 = avx2::ld(b1, 16 + 32 * j);
                    let s10 = ((sc1 >> (16 * j)) & 0xFF) as i32;
                    let s11 = ((sc1 >> (16 * j + 8)) & 0xFF) as i32;
                    let w10 = _mm256_and_si256(bits1, m4);
                    let w11 = _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4);
                    let p1l = avx2::udot32_1(w10, q0, s10);
                    let p1h = avx2::udot32_1(w11, q1, s11);
                    sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(p1l, p1h));
                }
                let q8sums = _mm256_loadu_si256(y.bs.as_ptr().cast::<__m256i>());
                let q8s = _mm_hadd_epi16(
                    _mm256_castsi256_si128(q8sums),
                    _mm256_extracti128_si256::<1>(q8sums),
                );
                let mins0 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(mn0 as i64));
                let mins1 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(mn1 as i64));
                let prod0 = _mm_madd_epi16(mins0, q8s);
                let prod1 = _mm_madd_epi16(mins1, q8s);

                let d0 = y.d * d16(b0);
                let dmin0 = -y.d * d16(&b0[2..]);
                let d1 = y.d * d16(b1);
                let dmin1 = -y.d * d16(&b1[2..]);

                acc_m0 = _mm_fmadd_ps(_mm_set1_ps(dmin0), _mm_cvtepi32_ps(prod0), acc_m0);
                acc_m1 = _mm_fmadd_ps(_mm_set1_ps(dmin1), _mm_cvtepi32_ps(prod1), acc_m1);
                acc0 = _mm256_fmadd_ps(_mm256_set1_ps(d0), _mm256_cvtepi32_ps(sumi0), acc0);
                acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d1), _mm256_cvtepi32_ps(sumi1), acc1);
            }
            [
                avx2::hsum(acc0) + hsum_f32x4(acc_m0),
                avx2::hsum(acc1) + hsum_f32x4(acc_m1),
            ]
        }
    }

    /// Q6_K × `T` Q8_K dot products with SIMD FMA accumulation across
    /// superblocks (`ggml_vec_dot_q6_K_q8_K` AVX2+FMA arithmetic order).
    ///
    /// # Safety
    /// Caller must ensure the CPU supports AVX2 and FMA, plus AVX-VNNI when `VNNI` is true.
    #[inline(always)]
    pub(super) unsafe fn dotn_q6k<const T: usize, const VNNI: bool>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
        unsafe {
            let m4 = _mm256_set1_epi8(0xF);
            let mut acc = [_mm256_setzero_ps(); T];
            let nb = xq
                .iter()
                .map(|x| x.len())
                .min()
                .unwrap_or(0)
                .min(row.len() / 210);
            for (i, b) in row.chunks_exact(210).take(nb).enumerate() {
                let sc = |g: usize| b[192 + g] as i8 as i32;
                let mut sumi = [_mm256_setzero_si256(); T];
                for n in 0..2 {
                    let (la, lb, qh) = (
                        avx2::ld(b, 64 * n),
                        avx2::ld(b, 64 * n + 32),
                        avx2::ld(b, 128 + 32 * n),
                    );
                    let w = [
                        _mm256_or_si256(
                            _mm256_and_si256(la, m4),
                            _mm256_slli_epi16(avx2::crumb_c::<0>(qh), 4),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(lb, m4),
                            _mm256_slli_epi16(avx2::crumb_c::<1>(qh), 4),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(la, 4), m4),
                            _mm256_slli_epi16(avx2::crumb_c::<2>(qh), 4),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16(lb, 4), m4),
                            _mm256_slli_epi16(avx2::crumb_c::<3>(qh), 4),
                        ),
                    ];
                    for (kk, w) in w.into_iter().enumerate() {
                        let g = 8 * n + 2 * kk;
                        for k in 0..T {
                            let y = xq[k].get_unchecked(i);
                            let q = avx2::q8(y, 128 * n + 32 * kk);
                            let (lo, hi) = (sc(g), sc(g + 1));
                            sumi[k] = if VNNI {
                                let scale = _mm256_set_m128i(
                                    _mm_set1_epi16(hi as i16),
                                    _mm_set1_epi16(lo as i16),
                                );
                                madd_bytes_scaled(sumi[k], w, q, scale)
                            } else {
                                _mm256_add_epi32(sumi[k], avx2::udot32(w, q, lo, hi))
                            };
                        }
                    }
                }
                let d6 = d16(&b[208..]);
                let scales16 =
                    _mm256_cvtepi8_epi16(_mm_loadu_si128(b[192..208].as_ptr().cast::<__m128i>()));
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    let d = y.d * d6;
                    let q8sums = _mm256_loadu_si256(y.bs.as_ptr().cast::<__m256i>());
                    let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales16), 5);
                    let adj = _mm256_sub_epi32(sumi[k], q8sclsub);
                    acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(adj), acc[k]);
                }
            }
            std::array::from_fn(|k| avx2::hsum(acc[k]))
        }
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub(super) unsafe fn dotn_q6k_vnni<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
        unsafe { dotn_q6k::<T, true>(row, xq) }
    }

    #[target_feature(enable = "avx2,fma,avxvnni")]
    pub(super) unsafe fn span_vnni<const Q4: bool>(
        weights: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32],
    ) {
        for (r, value) in out.iter_mut().enumerate() {
            let row = &weights[r * rb..(r + 1) * rb];
            let dot = unsafe {
                if Q4 { dotn_q4k::<1, true>(row, [xq])[0] }
                else { dotn_q6k::<1, true>(row, [xq])[0] }
            };
            *value = dot * scale;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dotn_q4k_fma<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
        unsafe { dotn_q4k::<T, false>(row, xq) }
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dotn_q6k_fma<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
        unsafe { dotn_q6k::<T, false>(row, xq) }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub use kernels::*;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod kernels {
    use super::super::Q8K;
    use super::simd;

    /// Single-activation Q4_K × Q8_K dot with SIMD FMA accumulation.
    pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe { simd::dotn_q4k_fma::<1>(row, [xq])[0] }
    }

    /// Two Q4_K rows against one Q8_K activation with SIMD FMA accumulation.
    #[inline(always)]
    pub(crate) fn dot2_rows_q4k(row0: &[u8], row1: &[u8], xq: &[Q8K]) -> [f32; 2] {
        unsafe { simd::dot2_rows_q4k_fma(row0, row1, xq) }
    }

    /// Two-activation Q4_K × Q8_K dot with SIMD FMA accumulation.
    #[inline(always)]
    pub(crate) fn dot2_q4k(row: &[u8], xq: [&[Q8K]; 2]) -> [f32; 2] {
        unsafe { simd::dotn_q4k_fma::<2>(row, xq) }
    }

    /// Three-activation Q4_K × Q8_K dot with SIMD FMA accumulation.
    #[inline(always)]
    pub(crate) fn dot3_q4k(row: &[u8], xq: [&[Q8K]; 3]) -> [f32; 3] {
        unsafe { simd::dotn_q4k_fma::<3>(row, xq) }
    }

    /// Four-activation Q4_K × Q8_K dot with SIMD FMA accumulation.
    pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        unsafe { simd::dotn_q4k_fma::<4>(row, xq) }
    }

    /// Single-activation Q6_K × Q8_K dot with SIMD FMA accumulation.
    pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe { simd::dotn_q6k_fma::<1>(row, [xq])[0] }
    }

    /// Four-activation Q6_K × Q8_K dot with SIMD FMA accumulation.
    pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        unsafe { simd::dotn_q6k_fma::<4>(row, xq) }
    }

    /// AVX-512VL/VNNI re-compilation of the four-activation FMA kernels, picked
    /// at runtime when `avx2::has_avx512_vl()` and `fma` are available (32 YMM
    /// registers, bit-identical to the AVX2+FMA kernels above).
    pub mod vl {
        use super::super::super::Q8K;
        use super::super::simd;

        pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
            unsafe fn k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
                unsafe { simd::dotn_q4k::<4, false>(row, xq) }
            }
            unsafe { k(row, xq) }
        }

        pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
            unsafe fn k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
                unsafe { simd::dotn_q6k::<4, false>(row, xq) }
            }
            unsafe { k(row, xq) }
        }
    }
}

/// VEX word-dot entries for SimdFma. The scalar-order Pack variant uses a
/// different lane map, so these entries always use the Dpwssd operation.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub(super) mod vnni {
    use super::{simd, GgmlType};
    use super::super::{avx2, avx_vnni, Q8K};

    pub(in crate::cpu_moe) fn enabled() -> bool {
        !avx2::has_avx512_vl() && avx_vnni::has_avx_vnni()
    }

    pub(in crate::cpu_moe) fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 {
        dotn_q4k(row, [xq])[0]
    }

    pub(in crate::cpu_moe) fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe { simd::dotn_q6k_vnni(row, [xq])[0] }
    }

    pub(in crate::cpu_moe) fn dotn_q4k<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
        unsafe { simd::dotn_q4k_vnni(row, xq) }
    }

    pub(in crate::cpu_moe) fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        unsafe { simd::dotn_q6k_vnni(row, xq) }
    }

    pub(in crate::cpu_moe) fn select_span_dot(ty: GgmlType, dot: fn(&[u8], &[Q8K]) -> f32) -> Option<avx_vnni::SpanDot> {
        fn span<const Q4: bool>(w: &[u8], rb: usize, xq: &[Q8K], sc: f32, out: &mut [f32]) {
            unsafe { simd::span_vnni::<Q4>(w, rb, xq, sc, out) }
        }
        match ty {
            GgmlType::Q4K if std::ptr::fn_addr_eq(dot, dot_q4k as fn(&[u8], &[Q8K]) -> f32) => Some(span::<true>),
            GgmlType::Q6K if std::ptr::fn_addr_eq(dot, dot_q6k as fn(&[u8], &[Q8K]) -> f32) => Some(span::<false>),
            _ => None,
        }
    }
}

/// Infers the accumulation policy corresponding to a resolved single-token
/// kernel pointer, so batched helpers (`matmul_q8k`, fused expert down paths)
/// stay numerically consistent with the caller's chosen `dot`.
#[inline]
pub(super) fn policy_for_dot(ty: GgmlType, dot: fn(&[u8], &[super::Q8K]) -> f32) -> KQuantAccumPolicy {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        if vnni::select_span_dot(ty, dot).is_some()
            || (ty == GgmlType::Q4K && std::ptr::fn_addr_eq(dot, dot_q4k as fn(&[u8], &[super::Q8K]) -> f32))
            || (ty == GgmlType::Q6K && std::ptr::fn_addr_eq(dot, dot_q6k as fn(&[u8], &[super::Q8K]) -> f32))
        {
            return KQuantAccumPolicy::SimdFma;
        }
    }
    let _ = (ty, dot);
    KQuantAccumPolicy::ScalarOrder
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_moe::{
        Q8K, d16, dot_q4k as scalar_dot_q4k, dot_q6k as scalar_dot_q6k, quantize_q8k,
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    use crate::cpu_moe::{
        int_dot4_with_policy, int_dot_with_policy, matmul_q8k, matvec_q8k, rows_x8_with_policy,
    };
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    use crate::quant::GgmlType;
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    use crate::weights::Tensor;
    use half::f16;

    /// Exact horizontal reduction of 8 `f32` lanes (`hsum_float_8` in llama.cpp `7b923e6`).
    fn ref_hsum8(a: [f32; 8]) -> f32 {
        let s = [a[0] + a[4], a[1] + a[5], a[2] + a[6], a[3] + a[7]];
        (s[0] + s[2]) + (s[1] + s[3])
    }

    /// Exact horizontal reduction of 4 `f32` lanes (`acc_m` reduction in llama.cpp `7b923e6`).
    fn ref_hsum4(a: [f32; 4]) -> f32 {
        (a[0] + a[2]) + (a[1] + a[3])
    }

    /// Pure-Rust scalar reference implementing the exact lane-wise arithmetic
    /// order of llama.cpp commit `7b923e6` `ggml_vec_dot_q4_K_q8_K` (AVX2+FMA).
    fn ref_q4k_7b923e6(row: &[u8], xq: &[Q8K]) -> f32 {
        let mut acc = [0.0f32; 8];
        let mut acc_m = [0.0f32; 4];
        for (b, y) in row.chunks_exact(144).zip(xq) {
            let sm: [(u8, u8); 8] =
                std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
            let mut sumi = [0i32; 8];
            for j in 0..4 {
                let s0 = sm[2 * j].0 as i32;
                let s1 = sm[2 * j + 1].0 as i32;
                for l in 0..8 {
                    let mut pl = 0i32;
                    let mut ph = 0i32;
                    for t in 0..4 {
                        let byte = b[16 + 32 * j + 4 * l + t];
                        let q4l = (byte & 0xF) as i32;
                        let q4h = (byte >> 4) as i32;
                        pl += q4l * y.qs[64 * j + 4 * l + t] as i32;
                        ph += q4h * y.qs[64 * j + 32 + 4 * l + t] as i32;
                    }
                    sumi[l] += s0 * pl + s1 * ph;
                }
            }
            let d = y.d * d16(b);
            let dmin = -y.d * d16(&b[2..]);
            for l in 0..4 {
                let q8s0 = (y.bs[4 * l] + y.bs[4 * l + 1]) as i32;
                let q8s1 = (y.bs[4 * l + 2] + y.bs[4 * l + 3]) as i32;
                let prod = sm[2 * l].1 as i32 * q8s0 + sm[2 * l + 1].1 as i32 * q8s1;
                acc_m[l] = dmin.mul_add(prod as f32, acc_m[l]);
            }
            for l in 0..8 {
                acc[l] = d.mul_add(sumi[l] as f32, acc[l]);
            }
        }
        ref_hsum8(acc) + ref_hsum4(acc_m)
    }

    /// Pure-Rust scalar reference implementing the exact lane-wise arithmetic
    /// order of llama.cpp commit `7b923e6` `ggml_vec_dot_q6_K_q8_K` (AVX2+FMA).
    fn ref_q6k_7b923e6(row: &[u8], xq: &[Q8K]) -> f32 {
        let mut acc = [0.0f32; 8];
        for (b, y) in row.chunks_exact(210).zip(xq) {
            let mut sumi = [0i32; 8];
            for n in 0..2 {
                let (ql, qh) = (&b[64 * n..], &b[128 + 32 * n..]);
                let mut w = [[0u8; 32]; 4];
                for idx in 0..32 {
                    w[0][idx] = (ql[idx] & 0xF) | ((qh[idx] & 3) << 4);
                    w[1][idx] = (ql[idx + 32] & 0xF) | (((qh[idx] >> 2) & 3) << 4);
                    w[2][idx] = (ql[idx] >> 4) | (((qh[idx] >> 4) & 3) << 4);
                    w[3][idx] = (ql[idx + 32] >> 4) | ((qh[idx] >> 6) << 4);
                }
                for kk in 0..4 {
                    let g = 8 * n + 2 * kk;
                    let s_lo = b[192 + g] as i8 as i32;
                    let s_hi = b[192 + g + 1] as i8 as i32;
                    for l in 0..8 {
                        let scale = if l < 4 { s_lo } else { s_hi };
                        let mut p = 0i32;
                        for t in 0..4 {
                            let idx = 4 * l + t;
                            p += w[kk][idx] as i32 * y.qs[128 * n + 32 * kk + idx] as i32;
                        }
                        sumi[l] += scale * p;
                    }
                }
            }
            let d = y.d * d16(&b[208..]);
            for l in 0..8 {
                let s0 = b[192 + 2 * l] as i8 as i32;
                let s1 = b[192 + 2 * l + 1] as i8 as i32;
                let q8sclsub = (y.bs[2 * l] as i32 * s0 + y.bs[2 * l + 1] as i32 * s1) << 5;
                let adj = sumi[l] - q8sclsub;
                acc[l] = d.mul_add(adj as f32, acc[l]);
            }
        }
        ref_hsum8(acc)
    }

    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed
    }

    fn make_q4k_row(blocks: usize, mut seed: u64, extra_tail_bytes: usize) -> Vec<u8> {
        let mut row = vec![0u8; blocks * 144 + extra_tail_bytes];
        for b in row.chunks_exact_mut(144) {
            let sign_d = if lcg(&mut seed) & 1 == 0 { 1.0 } else { -1.0 };
            let sign_dm = if lcg(&mut seed) & 1 == 0 { 1.0 } else { -1.0 };
            let d = sign_d * (0.015 + ((lcg(&mut seed) & 0xFF) as f32) * 0.002);
            let dm = sign_dm * (0.01 + ((lcg(&mut seed) & 0xFF) as f32) * 0.0015);
            b[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
            b[2..4].copy_from_slice(&f16::from_f32(dm).to_le_bytes());
            for byte in &mut b[4..144] {
                *byte = (lcg(&mut seed) >> 32) as u8;
            }
        }
        for byte in &mut row[blocks * 144..] {
            *byte = 0xA5;
        }
        row
    }

    fn make_q6k_row(blocks: usize, mut seed: u64, extra_tail_bytes: usize) -> Vec<u8> {
        let mut row = vec![0u8; blocks * 210 + extra_tail_bytes];
        for (bi, b) in row.chunks_exact_mut(210).enumerate() {
            for byte in &mut b[0..208] {
                *byte = (lcg(&mut seed) >> 32) as u8;
            }
            // Include extreme signed scale values (-128, -1, 0, 1, 127) on first block.
            if bi == 0 {
                b[192] = (-128i8) as u8;
                b[193] = (-1i8) as u8;
                b[194] = 0;
                b[195] = 1;
                b[196] = 127;
            }
            let sign_d = if lcg(&mut seed) & 1 == 0 { 1.0 } else { -1.0 };
            let d = sign_d * (0.01 + ((lcg(&mut seed) & 0xFF) as f32) * 0.002);
            b[208..210].copy_from_slice(&f16::from_f32(d).to_le_bytes());
        }
        for byte in &mut row[blocks * 210..] {
            *byte = 0x5A;
        }
        row
    }

    fn make_q8k(blocks: usize, mut seed: u64) -> Vec<Q8K> {
        let mut x = vec![0.0f32; blocks * 256];
        for v in &mut x {
            let r = ((lcg(&mut seed) >> 32) as i32 as f32) / (i32::MAX as f32);
            *v = r * 3.5;
        }
        quantize_q8k(&x)
    }

    #[test]
    fn reference_agrees_closely_with_scalar_kernels() {
        for blocks in [1usize, 3, 9] {
            let q4 = make_q4k_row(blocks, 0x1111 + blocks as u64, 0);
            let q6 = make_q6k_row(blocks, 0x2222 + blocks as u64, 0);
            let xq = make_q8k(blocks, 0x3333 + blocks as u64);

            let r4 = ref_q4k_7b923e6(&q4, &xq);
            let s4 = scalar_dot_q4k(&q4, &xq);
            let tol4 = 1e-4 * s4.abs().max(1.0);
            assert!(
                (r4 - s4).abs() <= tol4,
                "Q4_K blocks={blocks}: ref={r4} scalar={s4} diff={}",
                (r4 - s4).abs()
            );

            let r6 = ref_q6k_7b923e6(&q6, &xq);
            let s6 = scalar_dot_q6k(&q6, &xq);
            let tol6 = 1e-4 * s6.abs().max(1.0);
            assert!(
                (r6 - s6).abs() <= tol6,
                "Q6_K blocks={blocks}: ref={r6} scalar={s6} diff={}",
                (r6 - s6).abs()
            );
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn q4k_fma_matches_reference_mixed_signs_and_multi_superblock() {
        if !is_supported() {
            return;
        }
        for blocks in [0usize, 1, 2, 7, 16] {
            let row0 = make_q4k_row(blocks, 0xA001 + blocks as u64, 0);
            let row1 = make_q4k_row(blocks, 0xB002 + blocks as u64, 0);
            let xqs: [Vec<Q8K>; 4] =
                std::array::from_fn(|k| make_q8k(blocks, 0xC003 + (blocks * 8 + k) as u64));
            let xs: [&[Q8K]; 4] = std::array::from_fn(|k| xqs[k].as_slice());

            let exp0: [f32; 4] = std::array::from_fn(|k| ref_q4k_7b923e6(&row0, xs[k]));
            let exp1 = ref_q4k_7b923e6(&row1, xs[0]);

            assert_eq!(dot_q4k(&row0, xs[0]).to_bits(), exp0[0].to_bits(), "Q4_K dot1 blocks={blocks}");
            if super::super::avx_vnni::cpu_has_avxvnni() {
                let vnni = unsafe { simd::dotn_q4k_vnni(&row0, [xs[0]])[0] };
                assert_eq!(vnni.to_bits(), exp0[0].to_bits(), "VNNI Q4_K dot1 blocks={blocks}");
            }
            let d2r = dot2_rows_q4k(&row0, &row1, xs[0]);
            assert_eq!(d2r[0].to_bits(), exp0[0].to_bits(), "Q4_K dot2_rows[0] blocks={blocks}");
            assert_eq!(d2r[1].to_bits(), exp1.to_bits(), "Q4_K dot2_rows[1] blocks={blocks}");

            let d2 = dot2_q4k(&row0, [xs[0], xs[1]]);
            let d3 = dot3_q4k(&row0, [xs[0], xs[1], xs[2]]);
            let d4 = dot4_q4k(&row0, xs);
            for k in 0..2 {
                assert_eq!(d2[k].to_bits(), exp0[k].to_bits(), "Q4_K dot2[{k}] blocks={blocks}");
            }
            for k in 0..3 {
                assert_eq!(d3[k].to_bits(), exp0[k].to_bits(), "Q4_K dot3[{k}] blocks={blocks}");
            }
            for k in 0..4 {
                assert_eq!(d4[k].to_bits(), exp0[k].to_bits(), "Q4_K dot4[{k}] blocks={blocks}");
            }
            if super::super::avx2::has_avx512_vl() {
                let d4_vl = vl::dot4_q4k(&row0, xs);
                for k in 0..4 {
                    assert_eq!(
                        d4_vl[k].to_bits(),
                        exp0[k].to_bits(),
                        "Q4_K vl::dot4[{k}] blocks={blocks}"
                    );
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn q6k_fma_matches_reference_mixed_signs_and_multi_superblock() {
        if !is_supported() {
            return;
        }
        for blocks in [0usize, 1, 2, 7, 16] {
            let row = make_q6k_row(blocks, 0xD001 + blocks as u64, 0);
            let xqs: [Vec<Q8K>; 4] =
                std::array::from_fn(|k| make_q8k(blocks, 0xE002 + (blocks * 8 + k) as u64));
            let xs: [&[Q8K]; 4] = std::array::from_fn(|k| xqs[k].as_slice());

            let exp: [f32; 4] = std::array::from_fn(|k| ref_q6k_7b923e6(&row, xs[k]));
            assert_eq!(dot_q6k(&row, xs[0]).to_bits(), exp[0].to_bits(), "Q6_K dot1 blocks={blocks}");

            let d4 = dot4_q6k(&row, xs);
            for k in 0..4 {
                assert_eq!(d4[k].to_bits(), exp[k].to_bits(), "Q6_K dot4[{k}] blocks={blocks}");
            }
            if super::super::avx2::has_avx512_vl() {
                let d4_vl = vl::dot4_q6k(&row, xs);
                for k in 0..4 {
                    assert_eq!(
                        d4_vl[k].to_bits(),
                        exp[k].to_bits(),
                        "Q6_K vl::dot4[{k}] blocks={blocks}"
                    );
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn tail_and_length_mismatch_cases() {
        if !is_supported() {
            return;
        }
        // Trailing unaligned bytes in row and mismatched Q8K lengths.
        let q4_tail = make_q4k_row(3, 0xF101, 17);
        let q6_tail = make_q6k_row(3, 0xF202, 23);
        let xq_short = make_q8k(2, 0xF303);
        let xq_long = make_q8k(5, 0xF404);

        assert_eq!(dot_q4k(&q4_tail, &xq_short).to_bits(), ref_q4k_7b923e6(&q4_tail, &xq_short).to_bits());
        assert_eq!(dot_q4k(&q4_tail, &xq_long).to_bits(), ref_q4k_7b923e6(&q4_tail, &xq_long).to_bits());
        assert_eq!(dot_q6k(&q6_tail, &xq_short).to_bits(), ref_q6k_7b923e6(&q6_tail, &xq_short).to_bits());
        assert_eq!(dot_q6k(&q6_tail, &xq_long).to_bits(), ref_q6k_7b923e6(&q6_tail, &xq_long).to_bits());

        let d4_q4 = dot4_q4k(&q4_tail, [&xq_short, &xq_long, &xq_short, &xq_long]);
        for (k, x) in [&xq_short, &xq_long, &xq_short, &xq_long].into_iter().enumerate() {
            // Length-mismatch truncates all lanes in a batch to the shortest activation slice.
            assert_eq!(
                d4_q4[k].to_bits(),
                ref_q4k_7b923e6(&q4_tail, &x[..2]).to_bits(),
                "Q4_K batch truncation lane {k}"
            );
        }
        let d4_q6 = dot4_q6k(&q6_tail, [&xq_short, &xq_long, &xq_short, &xq_long]);
        for (k, x) in [&xq_short, &xq_long, &xq_short, &xq_long].into_iter().enumerate() {
            assert_eq!(
                d4_q6[k].to_bits(),
                ref_q6k_7b923e6(&q6_tail, &x[..2]).to_bits(),
                "Q6_K batch truncation lane {k}"
            );
        }

        // Batch token tails (n = 1, 2, 3, 5, 7) through matmul_q8k must match matvec_q8k bit-for-bit.
        for (ty, rb, make_row) in [
            (GgmlType::Q4K, 3 * 144, make_q4k_row as fn(usize, u64, usize) -> Vec<u8>),
            (GgmlType::Q6K, 3 * 210, make_q6k_row as fn(usize, u64, usize) -> Vec<u8>),
        ] {
            let rows = 9;
            let cols = 3 * 256;
            let mut data = Vec::with_capacity(rows * rb);
            for r in 0..rows {
                data.extend_from_slice(&make_row(3, 0x9000 + r as u64, 0));
            }
            let tensor = Tensor {
                data: &data,
                ty,
                rows,
                cols,
                scale: 0.75,
            };
            let Some(dot) = int_dot_with_policy(ty, KQuantAccumPolicy::SimdFma) else {
                continue;
            };
            let all_xq: Vec<Vec<Q8K>> = (0..7).map(|t| make_q8k(3, 0x9500 + t as u64)).collect();
            for n in [1usize, 2, 3, 5, 7] {
                let batched = matmul_q8k(&tensor, &all_xq[..n], dot);
                for t in 0..n {
                    let mut single = vec![0.0f32; rows];
                    matvec_q8k(&tensor, &all_xq[t], &mut single, dot);
                    for r in 0..rows {
                        assert_eq!(
                            batched[t][r].to_bits(),
                            single[r].to_bits(),
                            "{} matmul_q8k n={n} tok={t} row={r}",
                            ty.name()
                        );
                    }
                }
            }
        }
    }

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    #[test]
    fn vnni_matches_avx2_fma_lanes_batches_and_spans() {
        if !is_supported() || !super::super::avx_vnni::cpu_has_avxvnni() {
            return;
        }
        let bits = |xs: [f32; 4]| xs.map(f32::to_bits);
        for blocks in [0, 1, 2, 7, 16] {
            for lane in 0..8 {
                let q4 = make_q4k_row(blocks, 3086 + lane as u64, 13);
                let q6 = make_q6k_row(blocks, 8012 + lane as u64, 17);
                let xs: [Vec<Q8K>; 4] = std::array::from_fn(|t| {
                    let mut x = make_q8k(blocks + t, 701 + t as u64);
                    if t == 0 {
                        for block in &mut x {
                            for (i, q) in block.qs.iter_mut().enumerate() {
                                if i / 4 % 8 != lane { *q = 0; }
                            }
                            block.bs = std::array::from_fn(|i| {
                                block.qs[16 * i..16 * (i + 1)].iter().map(|&q| i16::from(q)).sum()
                            });
                        }
                    }
                    x
                });
                let x = xs.each_ref().map(Vec::as_slice);
                assert_eq!(vnni::dot_q4k(&q4, x[0]).to_bits(), dot_q4k(&q4, x[0]).to_bits());
                assert_eq!(vnni::dot_q6k(&q6, x[0]).to_bits(), dot_q6k(&q6, x[0]).to_bits());
                assert_eq!(vnni::dotn_q4k(&q4, [x[0], x[1]]).map(f32::to_bits), dot2_q4k(&q4, [x[0], x[1]]).map(f32::to_bits));
                assert_eq!(vnni::dotn_q4k(&q4, [x[0], x[1], x[2]]).map(f32::to_bits), dot3_q4k(&q4, [x[0], x[1], x[2]]).map(f32::to_bits));
                assert_eq!(bits(vnni::dotn_q4k(&q4, x)), bits(dot4_q4k(&q4, x)));
                assert_eq!(bits(vnni::dot4_q6k(&q6, x)), bits(dot4_q6k(&q6, x)));
            }
        }

        type Dot = fn(&[u8], &[Q8K]) -> f32;
        type MakeRow = fn(usize, u64, usize) -> Vec<u8>;
        for (ty, make_row, avx2, vnni) in [
            (GgmlType::Q4K, make_q4k_row as MakeRow, dot_q4k as Dot, vnni::dot_q4k as Dot),
            (GgmlType::Q6K, make_q6k_row as MakeRow, dot_q6k as Dot, vnni::dot_q6k as Dot),
        ] {
            let span = super::super::avx_vnni::select_span_dot(ty, vnni).unwrap();
            let rows: Vec<_> = (0..5).map(|i| make_row(3, 66314 + i, 0)).collect();
            let rb = rows[0].len();
            let weights = rows.concat();
            let scale = -0.3125;
            let xs: Vec<_> = (0..7).map(|i| make_q8k(3, 6983 + i)).collect();
            let mut output = [0.0; 5];
            span(&weights, rb, &xs[0], scale, &mut output);
            for (row, val) in rows.iter().zip(output) {
                assert_eq!(val.to_bits(), (avx2(row, &xs[0]) * scale).to_bits());
            }
            if vnni::enabled() && !super::super::prefer_shared_int()
                && std::env::var_os("STRATA_AVX512").is_none()
            {
                let tensor = super::super::Tensor {
                    ty, cols: 3 * 256, rows: rows.len(), data: &weights, scale,
                };
                let actual = super::super::matmul_q8k(&tensor, &xs, vnni);
                for (x, values) in xs.iter().zip(actual) {
                    for (row, val) in rows.iter().zip(values) {
                        assert_eq!(val.to_bits(), (avx2(row, x) * scale).to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn dispatch_policy_default_and_opt_in() {
        assert_eq!(KQuantAccumPolicy::default(), KQuantAccumPolicy::ScalarOrder);

        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        if is_supported()
            && std::env::var_os("STRATA_SCALAR").is_none()
            && std::env::var_os("STRATA_AVX512").is_none()
            && std::env::var("STRATA_CPU_SHARED_INT").as_deref() != Ok("1")
        {
            let d1_q4_def = int_dot_with_policy(GgmlType::Q4K, KQuantAccumPolicy::ScalarOrder).unwrap();
            let d1_q4_fma = int_dot_with_policy(GgmlType::Q4K, KQuantAccumPolicy::SimdFma).unwrap();
            let expected_q4_default = if vnni::enabled() {
                super::super::avx_vnni::select_dot(GgmlType::Q4K).unwrap()
            } else {
                super::super::avx2::dot_q4k
            };
            assert!(std::ptr::fn_addr_eq(d1_q4_def, expected_q4_default));
            let expected_q4_fma: fn(&[u8], &[Q8K]) -> f32 =
                if vnni::enabled() { vnni::dot_q4k } else { dot_q4k };
            assert!(std::ptr::fn_addr_eq(d1_q4_fma, expected_q4_fma));
            assert_eq!(policy_for_dot(GgmlType::Q4K, d1_q4_def), KQuantAccumPolicy::ScalarOrder);
            assert_eq!(policy_for_dot(GgmlType::Q4K, d1_q4_fma), KQuantAccumPolicy::SimdFma);

            let d1_q6_def = int_dot_with_policy(GgmlType::Q6K, KQuantAccumPolicy::ScalarOrder).unwrap();
            let d1_q6_fma = int_dot_with_policy(GgmlType::Q6K, KQuantAccumPolicy::SimdFma).unwrap();
            let expected_q6_default = if vnni::enabled() {
                super::super::avx_vnni::select_dot(GgmlType::Q6K).unwrap()
            } else {
                super::super::avx2::dot_q6k
            };
            assert!(std::ptr::fn_addr_eq(d1_q6_def, expected_q6_default));
            let expected_q6_fma: fn(&[u8], &[Q8K]) -> f32 =
                if vnni::enabled() { vnni::dot_q6k } else { dot_q6k };
            assert!(std::ptr::fn_addr_eq(d1_q6_fma, expected_q6_fma));
            assert_eq!(policy_for_dot(GgmlType::Q6K, d1_q6_def), KQuantAccumPolicy::ScalarOrder);
            assert_eq!(policy_for_dot(GgmlType::Q6K, d1_q6_fma), KQuantAccumPolicy::SimdFma);

            let d4_q4_fma = int_dot4_with_policy(GgmlType::Q4K, KQuantAccumPolicy::SimdFma).unwrap();
            let d4_q6_fma = int_dot4_with_policy(GgmlType::Q6K, KQuantAccumPolicy::SimdFma).unwrap();
            let exp_d4_q4: fn(&[u8], [&[Q8K]; 4]) -> [f32; 4] = if super::super::avx2::has_avx512_vl() {
                vl::dot4_q4k
            } else if vnni::enabled() {
                vnni::dotn_q4k::<4>
            } else {
                dot4_q4k
            };
            let exp_d4_q6: fn(&[u8], [&[Q8K]; 4]) -> [f32; 4] = if super::super::avx2::has_avx512_vl() {
                vl::dot4_q6k
            } else if vnni::enabled() {
                vnni::dot4_q6k
            } else {
                dot4_q6k
            };
            assert!(std::ptr::fn_addr_eq(d4_q4_fma, exp_d4_q4));
            assert!(std::ptr::fn_addr_eq(d4_q6_fma, exp_d4_q6));

            // Packed rows_x8 must decline Q4_K / Q6_K under SimdFma so callers
            // stay on the FMA-order path instead of scalar-order 8-row tiles.
            let q4 = make_q4k_row(2, 0x7001, 0);
            let mut w4 = Vec::with_capacity(8 * q4.len());
            for _ in 0..8 {
                w4.extend_from_slice(&q4);
            }
            let xq = vec![make_q8k(2, 0x7002)];
            let mut out = vec![0.0f32; 8];
            assert!(!rows_x8_with_policy(
                GgmlType::Q4K,
                &w4,
                q4.len(),
                &xq,
                1.0,
                &mut out,
                KQuantAccumPolicy::SimdFma,
            ));
            let q6 = make_q6k_row(2, 0x7003, 0);
            let mut w6 = Vec::with_capacity(8 * q6.len());
            for _ in 0..8 {
                w6.extend_from_slice(&q6);
            }
            assert!(!rows_x8_with_policy(
                GgmlType::Q6K,
                &w6,
                q6.len(),
                &xq,
                1.0,
                &mut out,
                KQuantAccumPolicy::SimdFma,
            ));
        }
    }
}
