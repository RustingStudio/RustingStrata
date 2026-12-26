//! Mellum-specific CPU routing and RoPE/YaRN policies.
//!
//! Mellum uses plain NeoX RoPE (`rope.freq_base_swa`) on local sliding-window layers and
//! YaRN (`rope.freq_base` + YaRN scaling/gain) on full-attention layers, built on upstream
//! `ops::RopeFreq` and `model::rope_cs_slice`.

pub(crate) use super::config::ARCH;
use crate::config::ModelConfig;
use crate::cpu_moe::kquant_fma::{self, KQuantAccumPolicy};
use crate::cpu_moe::q8o;
use crate::ops::RopeFreq;
use crate::ops::reductions::ReductionPolicy;
use crate::weights::Tensor;

/// Mellum uses `Q8O` for 32-element quantized projections (e.g. 896-column `ffn_down_exps`).
#[inline]
pub(crate) fn uses_q8o(cfg: &ModelConfig, t: &Tensor) -> bool {
    (cfg.mellum_rope.is_some() || q8o::q8o_opt_in()) && q8o::ggml_uses_q8o(t)
}

/// Mellum uses blocked CPU Flash Attention on compatible CPU paths.
/// Non-Mellum models remain behind the explicit `STRATA_CPU_FLASH_ATTN=1` opt-in.
#[inline]
pub(crate) fn uses_flash_attn(cfg: &ModelConfig) -> bool {
    cfg.mellum_rope.is_some()
}

/// Mellum opts into `KQuantAccumPolicy::SimdFma` (`Q4_K`/`Q6_K` x `Q8_K` matching `llama.cpp` `7b923e6`).
/// Non-Mellum models keep `kquant_fma::default_policy()`.
#[inline]
pub(crate) fn kquant_policy(cfg: &ModelConfig) -> KQuantAccumPolicy {
    if cfg.mellum_rope.is_some() {
        KQuantAccumPolicy::SimdFma
    } else {
        kquant_fma::default_policy()
    }
}

/// Mellum opts into `ReductionPolicy::FP64_ACCUM` for RMSNorm and attention softmax.
/// Non-Mellum models keep `ReductionPolicy::FP32`.
#[inline]
pub(crate) fn reduction_policy(cfg: &ModelConfig) -> ReductionPolicy {
    if cfg.mellum_rope.is_some() {
        ReductionPolicy::FP64_ACCUM
    } else {
        ReductionPolicy::FP32
    }
}

// Router reference: llama.cpp 7b923e60af99239b876f33c192b736623ab573cf.
// ggml/src/ggml-cpu/{vec.cpp,simd-mappings.h}: ggml_vec_dot_f32, AVX F32 reduction.
// ggml/src/ggml-cpu/{vec.h,vec.cpp,ops.cpp}: ggml_v_expf, ggml_vec_soft_max_f32,
// ggml_compute_forward_soft_max_f32, ggml_compute_forward_argsort_f32, and sum_rows.
// src/{models/mellum.cpp,llama-graph.cpp}: Mellum's build_moe_ffn routing graph.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

pub(crate) fn router_projection(gate: &Tensor, input: &[f32]) -> Vec<f32> {
    let mut logits = vec![0.0; gate.rows];
    let dot = router_dot_portable;
    #[cfg(target_arch = "x86_64")]
    let dot = if std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("fma") {
        |a: &[f32], b: &[f32]| {
            // SAFETY: AVX and FMA were checked before selecting this callback.
            unsafe { router_x86::dot(a, b) }
        }
    } else {
        dot
    };
    gate.matvec_with(input, &mut logits, dot);
    logits
}

fn router_dot_portable(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0; 32];
    let end = a.len() / 32 * 32;
    for (a, b) in a[..end].chunks_exact(32).zip(b[..end].chunks_exact(32)) {
        for i in 0..32 {
            acc[i] = a[i].mul_add(b[i], acc[i]);
        }
    }
    let lanes: [f32; 4] = std::array::from_fn(|i| {
        let lane = |j| (acc[j] + acc[j + 16]) + (acc[j + 8] + acc[j + 24]);
        lane(i) + lane(i + 4)
    });
    dot_tail(&a[end..], &b[end..], (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
}

fn dot_tail(a: &[f32], b: &[f32], mut sum: f32) -> f32 {
    for (&a, &b) in a.iter().zip(b) {
        sum += a * b;
    }
    sum
}

pub(crate) fn route_logits(mut logits: Vec<f32>, k: usize, scale: f32) -> Vec<(usize, f32)> {
    router_softmax(&mut logits);
    // Production Mellum selects eight experts (GGUF expert_used_count). The shared
    // top-k prefers lower IDs on exact probability ties, including at the cutoff.
    // ggml's descending std::sort gives equal scores no defined relative order.
    let mut route: Vec<_> = crate::ops::top_k(&logits, k).into_iter()
        .map(|id| (id, logits[id]))
        .collect();
    normalize_weights(&mut route, scale);
    route
}

fn normalize_weights(route: &mut [(usize, f32)], scale: f32) {
    let sum = route.iter().map(|&(_, w)| f64::from(w)).sum::<f64>() as f32;
    let divisor = sum.max(6.103515625e-5);
    for (_, w) in route {
        *w /= divisor;
        if scale != 0.0 && scale != 1.0 {
            *w *= scale;
        }
    }
}

fn router_softmax(logits: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max == f32::NEG_INFINITY {
            logits.fill(0.0);
            return;
        }
        // SAFETY: AVX2 and FMA are available.
        let sum = unsafe { router_x86::softmax_exp(logits, max) };
        let inv = (1.0 / sum) as f32;
        for v in logits {
            *v *= inv;
        }
        return;
    }
    crate::ops::reductions::softmax_fp64(logits);
}

#[cfg(target_arch = "x86_64")]
mod router_x86 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx,fma")]
    pub(super) fn dot(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [_mm256_setzero_ps(); 4];
        let end = a.len() / 32 * 32;
        for (a, b) in a[..end].chunks_exact(32).zip(b[..end].chunks_exact(32)) {
            for (i, sum) in acc.iter_mut().enumerate() {
                // SAFETY: each unaligned load is inside its 32-element chunk.
                let (x, y) = unsafe {
                    (_mm256_loadu_ps(a.as_ptr().add(8 * i)), _mm256_loadu_ps(b.as_ptr().add(8 * i)))
                };
                *sum = _mm256_fmadd_ps(x, y, *sum);
            }
        }
        let v = _mm256_add_ps(_mm256_add_ps(acc[0], acc[2]), _mm256_add_ps(acc[1], acc[3]));
        let halves = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
        let pairs = _mm_hadd_ps(halves, halves);
        let sum = _mm_cvtss_f32(_mm_hadd_ps(pairs, pairs));
        super::dot_tail(&a[end..], &b[end..], sum)
    }

    #[target_feature(enable = "avx2,fma")]
    pub(super) fn softmax_exp(logits: &mut [f32], max: f32) -> f64 {
        let mut sum = 0.0;
        let mut groups = logits.chunks_exact_mut(8);
        for group in &mut groups {
            // SAFETY: the group contains exactly eight floats and loads/stores are unaligned.
            let x = unsafe { _mm256_loadu_ps(group.as_ptr()) };
            let v = exp_nonpositive(_mm256_sub_ps(x, _mm256_set1_ps(max)));
            unsafe { _mm256_storeu_ps(group.as_mut_ptr(), v) };
            // Unlike the dot product, softmax pairs lanes 0+2 and 1+3 after folding halves.
            let halves = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
            let pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
            sum += f64::from(_mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehdup_ps(pairs))));
        }
        for v in groups.into_remainder() {
            *v = (*v - max).exp();
            sum += f64::from(*v);
        }
        sum
    }

    // ggml_v_expf's AVX2 approximation (adapted there from Arm Limited's
    // optimized routine). Softmax supplies only max-shifted, nonpositive inputs.
    #[target_feature(enable = "avx2,fma")]
    fn exp_nonpositive(x: __m256) -> __m256 {
        let r = _mm256_set1_ps(12_582_912.0); // 0x1.8p23
        let z = _mm256_fmadd_ps(x, _mm256_set1_ps(f32::from_bits(0x3fb8aa3b)), r);
        let n = _mm256_sub_ps(z, r);
        let b = _mm256_fnmadd_ps(n, _mm256_set1_ps(f32::from_bits(0x3f317200)), x);
        let b = _mm256_fnmadd_ps(n, _mm256_set1_ps(f32::from_bits(0x35bfbe8e)), b);
        let exponent = _mm256_slli_epi32::<23>(_mm256_castps_si256(z));
        let k = _mm256_castsi256_ps(_mm256_add_epi32(exponent, _mm256_set1_epi32(0x3f800000)));
        let b2 = _mm256_mul_ps(b, b);
        let hi = _mm256_fmadd_ps(_mm256_set1_ps(f32::from_bits(0x3c072010)), b, _mm256_set1_ps(f32::from_bits(0x3d2b9f17)));
        let lo = _mm256_fmadd_ps(_mm256_set1_ps(f32::from_bits(0x3e2aaf33)), b, _mm256_set1_ps(f32::from_bits(0x3efffedb)));
        let j = _mm256_fmadd_ps(_mm256_fmadd_ps(hi, b2, lo), b2, _mm256_mul_ps(_mm256_set1_ps(f32::from_bits(0x3f7ffff6)), b));
        let normal = _mm256_fmadd_ps(j, k, k);
        let small = _mm256_cmp_ps::<_CMP_LT_OQ>(n, _mm256_set1_ps(-126.0));
        if _mm256_movemask_ps(small) == 0 {
            return normal;
        }
        // Split the exponent so the final multiplication can produce subnormals.
        let s2 = _mm256_castsi256_ps(_mm256_sub_epi32(exponent, _mm256_set1_epi32(0x82000000u32 as i32)));
        let subnormal = _mm256_mul_ps(_mm256_fmadd_ps(s2, j, s2), _mm256_set1_ps(f32::from_bits(0x01000000)));
        let underflow = _mm256_cmp_ps::<_CMP_LT_OQ>(n, _mm256_set1_ps(-192.0));
        let result = _mm256_blendv_ps(normal, subnormal, small);
        _mm256_andnot_ps(underflow, result)
    }
}

/// Precomputed F64 RoPE frequency profiles for Mellum's local SWA and global full-attention layers.
pub(crate) struct MellumRope {
    swa: RopeFreq,
    yarn: RopeFreq,
}

impl MellumRope {
    pub(crate) fn from_config(cfg: &ModelConfig) -> Option<Self> {
        let r = cfg.mellum_rope.as_ref()?;
        Some(Self {
            swa: RopeFreq::neox(cfg.n_rot, r.local_base),
            yarn: RopeFreq::yarn(
                cfg.n_rot, cfg.rope_base, r.original_context, r.factor,
                r.beta_fast, r.beta_slow, r.attention_factor,
            ),
        })
    }

    /// Select the local NeoX profile on sliding-window layers or global YaRN on full-attention layers.
    #[inline]
    pub(crate) fn select(&self, is_swa: bool) -> &RopeFreq {
        if is_swa { &self.swa } else { &self.yarn }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu_moe::{partial_q8k, q8o};
    use crate::model::rope_cs_slice;
    use crate::quant::GgmlType;
    use crate::weights::Tensor;
    use half::f16;

    // Fixture generated with the pinned AVX2/FMA ggml-cpu build, one thread.
    // Graph: mul_mat -> soft_max -> argsort_top_k -> get_rows -> sum_rows /
    // clamp / div -> scale. The second row exercises subnormals and underflow.
    #[test]
    fn router_matches_pinned_cpu_reference() {
        const COLS: usize = 2304;
        const ROWS: usize = 17;
        let expected_logits = [
            [
                0x40c4525a, 0xc07d4c86, 0x40241f89, 0xc08364e4, 0xbffacf77, 0xbf8da14d,
                0x3fca4fd4, 0xc0b31839, 0x405157e6, 0xbe87f914, 0xbf1c4c50, 0xc0d27a90,
                0x4092c01b, 0x3f8aae7f, 0x3f5b34cf, 0xc04dff43, 0xbf6d89ab,
            ],
            [
                0xc030414e, 0x421d87a9, 0x41083fdc, 0xc181a4ae, 0x420acbf6, 0xc2825fcc,
                0x413611f7, 0x424309e1, 0xc26f66ee, 0x42795123, 0xc1836a46, 0x4238d9e1,
                0xc20c69d0, 0x3dbd7900, 0xc1c60aba, 0x42274cc5, 0xc1020620,
            ],
        ];
        let expected_probs = [
            [
                0x3f414710, 0x380304cb, 0x3cae0806, 0x37e1ed95, 0x39719fd9, 0x3a0dbfe3,
                0x3c0220c9, 0x36cb8a9a, 0x3d3061d9, 0x3aa45267, 0x3a68c283, 0x3618aae5,
                0x3e243d0c, 0x3b9e4f5e, 0x3b7c46dd, 0x38892db1, 0x3a2977d7,
            ],
            [
                0x1089a3de, 0x2eee007c, 0x18a4a832, 0x06cfb6cb, 0x2b8cdf96, 0x00000000,
                0x1ab46192, 0x35aba336, 0x00000000, 0x3f7fffe9, 0x06a6729d, 0x33d71959,
                0x0000015a, 0x12943304, 0x00a4b229, 0x30ab1699, 0x0ca394af,
            ],
        ];
        let expected_ids = [[0, 12, 8, 2, 6, 13, 14, 9], [9, 7, 11, 15, 1, 4, 6, 2]];
        let expected_weights = [
            [[
                0x3f41bff5, 0x3e24a3c7, 0x3d30d02d, 0x3cae74e1, 0x3c02722e, 0x3b9eb264,
                0x3b7ce4aa, 0x3aa4b930,
            ], [
                0x3f079ff8, 0x3de67ee3, 0x3cf789d8, 0x3c743d3b, 0x3bb69fda, 0x3b5e2cf2,
                0x3b310677, 0x3a669cdd,
            ]],
            [[
                0x3f7fffe9, 0x35aba336, 0x33d71959, 0x30ab1699, 0x2eee007c, 0x2b8cdf96,
                0x1ab46192, 0x18a4a832,
            ], [
                0x3f333323, 0x35704ae5, 0x339691be, 0x306f8609, 0x2ea699f0, 0x2b453905,
                0x1a7c8899, 0x18668513,
            ]],
        ];
        let mut seed = 0x7b923e6u32;
        let mut sample = |scale: f32| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as i32 - 32768) as f32 * scale
        };
        let weights: Vec<_> = (0..COLS * ROWS).map(|_| sample(1.0 / 262144.0)).collect();
        let bytes: Vec<_> = weights.iter().flat_map(|v| v.to_le_bytes()).collect();
        let gate = Tensor { ty: GgmlType::F32, cols: COLS, rows: ROWS, data: &bytes, scale: 1.0 };
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for (t, input_scale) in [1.0 / 16384.0, 1.0 / 2048.0].into_iter().enumerate() {
            let input: Vec<_> = (0..COLS).map(|_| sample(input_scale)).collect();
            let logits = router_projection(&gate, &input);
            assert_eq!(bits(&logits), expected_logits[t]);
            let portable: Vec<_> = weights.chunks_exact(COLS)
                .map(|row| router_dot_portable(row, &input)).collect();
            assert_eq!(bits(&portable), expected_logits[t]);

            #[cfg(target_arch = "x86_64")]
            if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                let mut probs = logits.clone();
                router_softmax(&mut probs);
                assert_eq!(bits(&probs), expected_probs[t]);
                for (i, scale) in [0.0, 0.7].into_iter().enumerate() {
                    let route = route_logits(logits.clone(), 8, scale);
                    let (ids, weights): (Vec<_>, Vec<_>) = route.into_iter().unzip();
                    assert_eq!(ids, expected_ids[t]);
                    assert_eq!(bits(&weights), expected_weights[t][i]);
                }
            }
        }
    }

    #[test]
    fn router_ties_and_clamped_weights() {
        let route = route_logits(vec![0.0; 17], 8, -0.0);
        assert_eq!(route, (0..8).map(|id| (id, 0.125)).collect::<Vec<_>>());

        // ggml_sum_rows followed by ggml_clamp and ggml_div on these same weights.
        let mut tiny: Vec<_> = (0..8).map(|id| (id, (id + 1) as f32 / 4194304.0)).collect();
        normalize_weights(&mut tiny, 0.0);
        assert_eq!(tiny.iter().map(|(_, w)| w.to_bits()).collect::<Vec<_>>(), [0x3b800000, 0x3c000000, 0x3c400000, 0x3c800000, 0x3ca00000, 0x3cc00000, 0x3ce00000, 0x3d000000]);
    }

    fn make_quant_tensor(ty: GgmlType, cols: usize, rows: usize, seed0: u32) -> (Vec<u8>, usize) {
        let bpr = cols / ty.block_elems();
        let rb = bpr * ty.block_bytes();
        let mut data = vec![0u8; rows * rb];
        let mut seed = seed0;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed
        };
        for r in 0..rows {
            for bi in 0..bpr {
                let off = r * rb + bi * ty.block_bytes();
                let block = &mut data[off..off + ty.block_bytes()];
                let d = f16::from_f32(0.015 + 0.002 * ((r + bi) % 7) as f32).to_le_bytes();
                let dm = f16::from_f32(0.004 + 0.001 * ((r + bi) % 5) as f32).to_le_bytes();
                for byte in block.iter_mut() { *byte = (next() >> 24) as u8; }
                match ty {
                    GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => block[..2].copy_from_slice(&d),
                    GgmlType::Q4K | GgmlType::Q2K => {
                        block[..2].copy_from_slice(&d);
                        block[2..4].copy_from_slice(&dm);
                    }
                    _ => {}
                }
            }
        }
        (data, rb)
    }

    #[test]
    fn rope_profile_selection_and_non_mellum_isolation() {
        let p = std::env::temp_dir().join(format!("strata-mellum-rope-iso-{}.gguf", std::process::id()));
        crate::testutil::make_qwen3(&p, 2);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        let mut cfg = ModelConfig::from_gguf(&g).unwrap();
        let _ = std::fs::remove_file(&p);

        // Non-Mellum models do not construct MellumRope profiles.
        assert!(MellumRope::from_config(&cfg).is_none());

        // Mellum config builds distinct local NeoX (gain=1) and global YaRN (gain=attention_factor) profiles.
        cfg.arch = crate::mellum::config::ARCH.into();
        cfg.n_rot = 128;
        cfg.rope_base = 500000.0;
        cfg.swa = vec![true, true, true, false];
        cfg.mellum_rope = Some(crate::config::MellumRope {
            local_base: 500000.0,
            factor: 16.0,
            original_context: 8192,
            context: 131072,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 1.2772589,
        });
        let profiles = MellumRope::from_config(&cfg).unwrap();
        assert_eq!(profiles.select(true).gain, 1.0);
        assert!((profiles.select(false).gain - 1.2772589).abs() < 1e-6);

        let (mut stack, mut heap) = ([(0.0f32, 0.0f32); 128], Vec::new());
        let local_cs = rope_cs_slice(Some(profiles.select(true)), 33, &mut stack, &mut heap).unwrap().to_vec();
        let global_cs = rope_cs_slice(Some(profiles.select(false)), 33, &mut stack, &mut heap).unwrap().to_vec();
        assert_eq!(local_cs.len(), 64);
        assert_eq!(global_cs.len(), 64);
        assert_ne!(local_cs, global_cs);
    }

    #[test]
    fn q8o_and_partial_block_eligibility_for_896_col_mellum_experts() {
        // Mellum 2.1 routed expert geometry: gate/up cols = 2304 (9 * 256), down cols = 896 (28 * 32, not % 256).
        const GATE_COLS: usize = 2304;
        const DOWN_COLS: usize = 896;
        const ROWS: usize = 16;

        // 896-column down-projections in Q4_0 / Q5_0 / Q8_0 are eligible for Q8O kernels.
        for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0] {
            let (data, _) = make_quant_tensor(ty, DOWN_COLS, ROWS, 0x100 + ty as u32);
            let t = Tensor { ty, cols: DOWN_COLS, rows: ROWS, data: &data, scale: 1.0 };
            assert!(q8o::ggml_uses_q8o(&t), "{ty:?} with {DOWN_COLS} cols must be Q8O-eligible");

            let xs: Vec<Vec<f32>> = (0..3)
                .map(|j| (0..DOWN_COLS).map(|i| ((i * 17 + j * 31 + 5) % 97) as f32 / 48.5 - 1.0).collect())
                .collect();
            let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();

            // Decode MvCache reuse and accuracy vs dequantized reference.
            let mv_cache = q8o::MvCache::new();
            let mut y_q8o = vec![0.0f32; ROWS];
            mv_cache.matvec_q8o(&t, &xs[0], &mut y_q8o);
            let mut y_ref = vec![0.0f32; ROWS];
            t.matvec(&xs[0], &mut y_ref);
            let dot: f64 = y_q8o.iter().zip(&y_ref).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum();
            let na: f64 = y_q8o.iter().map(|&a| f64::from(a) * f64::from(a)).sum::<f64>().sqrt();
            let nb: f64 = y_ref.iter().map(|&b| f64::from(b) * f64::from(b)).sum::<f64>().sqrt();
            assert!(dot / (na * nb) > 0.995, "{ty:?} 896-col MvCache cosine {}", dot / (na * nb));

            // Prefill MmCache reuse matches single-token MvCache within float rounding.
            let mm_cache = q8o::MmCache::new();
            let ys_mm = mm_cache.matmul_q8o_packed(&t, &refs);
            assert_eq!(ys_mm.len(), xs.len());
            for (&a, &b) in ys_mm[0].iter().zip(&y_q8o) {
                assert!((a - b).abs() < 1e-4, "{ty:?} 896-col MmCache vs MvCache diff: {a} vs {b}");
            }
        }

        // Mixed quantization formats on 2304-column gate/up projections (Q2_K / Q4_K use Q8K, not Q8O)
        // and partial-block Q8K eligibility on 896-column MXFP4.
        for ty in [GgmlType::Q2K, GgmlType::Q4K] {
            let (data, _) = make_quant_tensor(ty, GATE_COLS, ROWS, 0x200 + ty as u32);
            let t = Tensor { ty, cols: GATE_COLS, rows: ROWS, data: &data, scale: 1.0 };
            assert!(!q8o::ggml_uses_q8o(&t), "{ty:?} should stay on Q8K, not Q8O");
            assert!(crate::cpu_moe::int_dot(ty).is_some(), "{ty:?} must have an integer Q8K kernel");
        }
        assert!(partial_q8k::partial_q8k_eligible(GgmlType::MXFP4, DOWN_COLS));
        assert!(!partial_q8k::partial_q8k_eligible(GgmlType::MXFP4, GATE_COLS));
    }

    #[test]
    fn mellum_policies_isolated_from_non_mellum_defaults() {
        let p = std::env::temp_dir().join(format!("strata-mellum-policies-{}.gguf", std::process::id()));
        crate::testutil::make_qwen3(&p, 2);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        let mut cfg = ModelConfig::from_gguf(&g).unwrap();
        let _ = std::fs::remove_file(&p);

        assert_eq!(reduction_policy(&cfg), ReductionPolicy::FP32);
        assert_eq!(kquant_policy(&cfg), kquant_fma::default_policy());

        cfg.arch = crate::mellum::config::ARCH.into();
        cfg.mellum_rope = Some(crate::config::MellumRope {
            local_base: 500000.0,
            factor: 16.0,
            original_context: 8192,
            context: 131072,
            beta_fast: 32.0,
            beta_slow: 1.0,
            attention_factor: 1.2772589,
        });
        assert_eq!(reduction_policy(&cfg), ReductionPolicy::FP64_ACCUM);
        assert_eq!(kquant_policy(&cfg), KQuantAccumPolicy::SimdFma);
        let dummy = [0u8; 34 * 28];
        let q8_down = Tensor { ty: GgmlType::Q8_0, cols: 896, rows: 1, data: &dummy, scale: 1.0 };
        assert!(uses_q8o(&cfg, &q8_down));
    }
}
