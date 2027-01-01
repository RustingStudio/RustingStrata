//! Shared-memory preflight for the Vulkan pipelines a model needs.
//!
//! `Vk::pipeline` refuses a pipeline whose `Workgroup` size exceeds `maxComputeSharedMemorySize`, which is the only
//! place where one can be created. `Vk::preflight` runs the same accounting ahead of the first pipeline, over the
//! (kernel, specialization) pairs the model's weight types reach, so a doomed model fails before any weight is
//! uploaded (and before any pipeline or buffer exists). It is SPIR-V plus spec-constant arithmetic only.

use anyhow::Result;
use crate::quant::GgmlType;
use super::{Vk, spv_smem};
use std::collections::HashSet;
use std::time::Instant;

impl Vk {
    /// The `Workgroup` bytes of kernel `name` with `spec` and this device's KV cache mode.
    pub fn shared_bytes(&self, name: &str, spec: &[u32]) -> Result<u32> {
        spv_smem::shared_bytes_split(name, spec, self.0.kv_k_mode, self.0.kv_v_mode)
    }

    /// Check the (kernel, specialization) pairs the weight types `types` reach (see `gpu_model::gpu_weight_types`)
    /// against this device's limit. `verbose` lists each pair; the summary line names the pair with the most bytes.
    ///
    /// Mirrors `gemm_raw`'s kernel choice: without cooperative matrices `gemm_f_dp` / `gemmi_dp` run, with them the
    /// full `gemm_f` / `gemmi` (and `gemm_fs` / `gemmi_s` for small dense tiles). `gemv_q`/`gemv_f` take `NT` (1 to 4)
    /// and `gemv_f` `32 * wpb` (8 rows a workgroup for tall matrices, else 1) as further constants, so the largest of
    /// each is checked. No pipeline, buffer or dispatch is created here.
    pub fn preflight(&self, types: &[GgmlType], verbose: bool) -> Result<()> {
        let t0 = Instant::now();
        let mut checked = HashSet::new();
        let (mut n, mut worst) = (0usize, (0u32, "", Vec::new()));
        for (name, spec) in self.shared_memory_pairs(types) {
            if !checked.insert((name, spec.clone())) { continue; }
            let bytes = spv_smem::check_shared_memory(name, &spec, self.0.kv_k_mode, self.0.kv_v_mode, self.0.smem_limit)?;
            n += 1;
            if verbose { crate::say!("vulkan: preflight {name} {spec:?}: {bytes} bytes"); }
            if bytes > worst.0 { worst = (bytes, name, spec); }
        }
        if verbose || crate::term::verbose() { crate::say!("vulkan: shared-memory preflight: {n} (kernel, specialization) pairs checked, largest {} bytes \
            ({}) of {} allowed, {:.1} ms", worst.0, worst.1, self.0.smem_limit, t0.elapsed().as_secs_f64() * 1e3); }
        if !verbose {
            let mut st = self.0.st();
            for &ty in types {
                let ws = self.wspec(ty);
                if !ty.float_x() {
                    for nt in [1u32, 3, 5, 9, 17] {
                        let _ = self.0.pipeline(&mut st, "gemv_q", &[&ws[..], &[nt]].concat());
                    }
                    if self.0.gemv_wgs > 0 {  // few-row matrices split each row over 2, 4 or 8 subgroups (`gemv_split`)
                        for split in [2u32, 4, 8] {
                            let _ = self.0.pipeline(&mut st, "gemv_q", &[&ws[..], &[1, split]].concat());
                        }
                    }
                    for nm in [1u32, 4, 8, 17] {
                        let _ = self.0.pipeline(&mut st, "moe_gemv_q", &[&ws[..], &[nm]].concat());
                    }
                    let has_min = matches!(ty, GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q2K | GgmlType::Q4K | GgmlType::Q5K);
                    if matches!(ty, GgmlType::Q4_0 | GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K | GgmlType::IQ4XS | GgmlType::IQ4NL) {
                        for nt in [1u32, 3, 4] {
                            let _ = self.0.pipeline(&mut st, "gemv_q", &[&ws[..], &[nt, 1, 4, 1]].concat());
                            if nt >= 3 && (has_min || matches!(ty, GgmlType::IQ4XS | GgmlType::IQ4NL)) {
                                let _ = self.0.pipeline(&mut st, "gemv_q", &[&ws[..], &[nt, 1, 2, 1]].concat());
                            }
                        }
                    }
                    let _ = self.0.pipeline(&mut st, "moe_down_combine", &ws);
                } else {
                    for nt in [1u32, 3, 5, 9, 17] {
                        for wpb in [1u32, 8] {
                            let _ = self.0.pipeline(&mut st, "gemv_f", &[&ws[..], &[nt, 32 * wpb]].concat());
                        }
                        if ty == GgmlType::MXFP8 {  // gemvq: (8 subgroups, 2 rows each) or (1, 1)
                            for (wpb, r) in [(8u32, 2u32), (1, 1)] {
                                let _ = self.0.pipeline(&mut st, "gemv_f8", &[&ws[..], &[nt, 32 * wpb, r]].concat());
                            }
                        }
                    }
                }
            }
            for name in ["moe_combine", "conv_silu", "conv_seq", "conv_state", "l2_norm", "norm_gate", "argmax_rows", "attn_merge"] {
                let _ = self.0.pipeline(&mut st, name, &[]);
            }
            // The router top-k (`topk_spec`: R = 8 up to 256 experts) and deltanet (`delta_spec`, the head dims 128 of
            // the Qwen3.5 / Qwen3-Next models) as the forward passes specialize them.
            for spec in [&[][..], &[0, 8]] { let _ = self.0.pipeline(&mut st, "moe_route", spec); }
            if let Ok((nc, sgs, _)) = self.delta_cfg(128, 128) {
                // `(snapshot stride, strided)` as the forward passes ask: stride 1 (a decode step) and 4 (the snapshots of a
                // prompt). The two differ in the key on every device that has a non-default `(nc, sgs)`, as Intel Arc has.
                for (stride, strided) in [(1, false), (4, false), (4, true)] {
                    let _ = self.0.pipeline(&mut st, "deltanet", &self.delta_spec(stride, nc, sgs, strided));
                }
            }
            if (self.0.wave64 || self.0.request_sg) && self.0.delta_sg >= 16 {
                let _ = self.0.pipeline(&mut st, "deltanet_chunk", &[]);
            }
            // rms_norm: (llama numerics, residual, RoPE, K/V store) as `rms_norm_q` and `rms_norm_rope_kv` pass them.
            for flags in [[0u32, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 1]] {
                let _ = self.0.pipeline(&mut st, "rms_norm", &[&[self.0.llama][..], &flags].concat());
            }
            for name in ["swiglu_q", "quant_xq", "hc_write_norm", "hc_mix_q"] {
                let _ = self.0.pipeline(&mut st, name, &[self.0.llama]);
            }
            for nt in 1u32..=4 {
                let _ = self.0.pipeline(&mut st, "hc_up_mix_q", &[self.0.llama, nt]);
            }
        }
        Ok(())
    }

    /// The largest shared-memory request among the `(kernel, specialization)` pairs `types` reach, checked against
    /// this device's limit (the same accounting as `preflight`, without the listing). Returns the byte count.
    pub fn max_shared_bytes(&self, types: &[GgmlType]) -> Result<u32> {
        let mut checked = HashSet::new();
        let mut max = 0;
        for (name, spec) in self.shared_memory_pairs(types) {
            if !checked.insert((name, spec.clone())) { continue; }
            max = max.max(spv_smem::check_shared_memory(name, &spec, self.0.kv_k_mode, self.0.kv_v_mode, self.0.smem_limit)?);
        }
        Ok(max)
    }

    /// `(kernel, specialization)` pairs: the same vectors `gemm_raw`, `gemvq`, `moe_gemv` and `dequant` pass to
    /// `pipeline`.
    fn shared_memory_pairs(&self, types: &[GgmlType]) -> Vec<(&'static str, Vec<u32>)> {
        let mut pairs: Vec<(&'static str, Vec<u32>)> = Vec::new();
        for &ty in types {
            let ws = self.wspec(ty).to_vec();
            let float = ty.float_x();
            let mut push = |name: &'static str, spec: Vec<u32>| pairs.push((name, spec));
            // gemm_raw: `f = !mmq_ty(ty) || cols % 128 != 0`; the float kernel takes every type, the int8 one the rest.
            // Without int8 cooperative matrices or hardware int8 dot products every type takes the float kernel.
            let no_i8 = self.0.coop_i8 == 0 && !self.0.dp4;
            let r2 = self.0.rdna2 && !self.0.mm && std::env::var_os("STRATA_VK_NO_R2_GEMM").is_none();
            if float || !self.mmq_ty(ty) || no_i8 {
                if self.0.coop { push("gemm_f", ws.clone()); push("gemm_fs", ws.clone()); }
                else if r2 { push("gemm_f_r2", [&ws[..], &[64u32, 256, 0, 128]].concat()); }
                else if self.0.xmx { push("gemm_f_xmx", ws.clone()); }
                else { push(if self.0.mm { "gemm_f_mm" } else { "gemm_f_dp" }, ws.clone()); }
            }
            if !float {
                if self.0.coop_i8 == 32 { push("gemmi", ws.clone()); push("gemmi_s", ws.clone()); }
                else if self.0.coop_i8 == 16 { push("gemmi_16", ws.clone()); push("gemmi_s_16", ws.clone()); push("gemmi_r", ws.clone()); push("gemmi_rt", ws.clone()); }
                else if !no_i8 {
                    if r2 { push("gemmi_r2", [&ws[..], &[64u32, 256, 0, 128]].concat()); }
                    else if self.0.xmx_i8 { push("gemmi_xmx", ws.clone()); }
                    else { push(if self.0.mm { "gemmi_mm" } else { "gemmi_dp" }, ws.clone()); }
                }
                for nt in 1..=4 { push("gemv_q", [&ws[..], &[nt]].concat()); }
                for nm in [1u32, 4, 8, 17] { push("moe_gemv_q", [&ws[..], &[nm]].concat()); }
                push("dequant", ws.clone());
            } else {
                for nt in 1..=4 { for wpb in [1u32, 8] { push("gemv_f", [&ws[..], &[nt, 32 * wpb]].concat()); } }
                if ty == GgmlType::MXFP8 { for nt in 1..=4 { for (wpb, r) in [(8u32, 2u32), (1, 1)] { push("gemv_f8", [&ws[..], &[nt, 32 * wpb, r]].concat()); } } }
                push("moe_gemv_f", ws.clone());
            }
        }
        pairs
    }
}
