//! Mellum-specific CPU RoPE/YaRN profile selection.
//!
//! Mellum uses plain NeoX RoPE (`rope.freq_base_swa`) on local sliding-window layers and
//! YaRN (`rope.freq_base` + YaRN scaling/gain) on full-attention layers, built on upstream
//! `ops::RopeFreq` and `model::rope_cs_slice`.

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

/// Mellum opts into `ReductionPolicy::FP64_ACCUM` for RMSNorm, attention softmax, and router softmax.
/// Non-Mellum models keep `ReductionPolicy::FP32`.
#[inline]
pub(crate) fn reduction_policy(cfg: &ModelConfig) -> ReductionPolicy {
    if cfg.mellum_rope.is_some() {
        ReductionPolicy::FP64_ACCUM
    } else {
        ReductionPolicy::FP32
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
