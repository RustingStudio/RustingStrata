//! Vulkan backend on a dynamically loaded libvulkan (`ash`). Every buffer has its own allocation and a device
//! address, so `Buf` addresses are real pointers that kernels take as push constants. Ops are recorded into an open
//! command buffer, which a host copy or `sync` submits and waits for. Every op ends with a full compute and transfer
//! barrier, which also orders it before the work of later submissions.

use crate::backend::{BATCHED, ATT_SPLITS, ATT_SPLITS_1, Backend, Buf, GpuTensor, HostSignal, SignalWaiter, SAME_X};
use crate::quant::GgmlType;
use anyhow::{Context, anyhow, ensure};
use ash::vk;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};

pub mod preflight;
pub mod spv_smem;

/// Host-visible buffer that host copies go through, in chunks of this size.
const STAGING: usize = 64 << 20;
/// Staged copies are submitted once this many bytes are queued: a submit per expert matrix costs more than the copy.
const SUBMIT_BYTES: usize = 4 << 20;

/// SPIR-V of every kernel, from `tools/gen_spirv.sh`.
const SPV: &[(&str, &[u8])] = &[
    ("add", include_bytes!("spv/add.spv")),
    ("argmax_rows", include_bytes!("spv/argmax_rows.spv")),
    ("attn_decode", include_bytes!("spv/attn_decode.spv")),
    ("attn_decode_llama", include_bytes!("spv/attn_decode_llama.spv")),
    ("attn_merge", include_bytes!("spv/attn_merge.spv")),
    ("attn_prefill_64", include_bytes!("spv/attn_prefill_64.spv")),
    ("attn_prefill_dp", include_bytes!("spv/attn_prefill_dp.spv")),
    ("attn_prefill_llama", include_bytes!("spv/attn_prefill_llama.spv")),
    ("attn_prefill_tile", include_bytes!("spv/attn_prefill_tile.spv")),
    ("attn_prefill_tile_dot", include_bytes!("spv/attn_prefill_tile_dot.spv")),
    ("attn_prefill_128", include_bytes!("spv/attn_prefill_128.spv")),
    ("attn_prefill_256", include_bytes!("spv/attn_prefill_256.spv")),
    ("attn_prefill_gather", include_bytes!("spv/attn_prefill_gather.spv")),
    ("conv_silu", include_bytes!("spv/conv_silu.spv")),
    ("conv_seq", include_bytes!("spv/conv_seq.spv")),
    ("conv_state", include_bytes!("spv/conv_state.spv")),
    #[cfg(feature = "cvec")]
    ("cvec_apply", include_bytes!("spv/cvec_apply.spv")),
    ("deltanet", include_bytes!("spv/deltanet.spv")),
    ("deltanet_chunk", include_bytes!("spv/deltanet_chunk.spv")),
    ("dequant", include_bytes!("spv/dequant.spv")),
    ("dflash2_conv", include_bytes!("spv/dflash2_conv.spv")),
    ("dspark_attn", include_bytes!("spv/dspark_attn.spv")),
    ("dspark_markov", include_bytes!("spv/dspark_markov.spv")),
    ("dspark_mix_norm", include_bytes!("spv/dspark_mix_norm.spv")),
    ("gemm_f", include_bytes!("spv/gemm_f.spv")),
    ("gemm_f_dp", include_bytes!("spv/gemm_f_dp.spv")),
    ("gemm_f_r2", include_bytes!("spv/gemm_f_r2.spv")),
    ("gemm_fs", include_bytes!("spv/gemm_fs.spv")),
    ("gemmi", include_bytes!("spv/gemmi.spv")),
    ("gemmi_16", include_bytes!("spv/gemmi_16.spv")),
    ("gemmi_dp", include_bytes!("spv/gemmi_dp.spv")),
    ("gemmi_r2", include_bytes!("spv/gemmi_r2.spv")),
    ("gemmi_mm", include_bytes!("spv/gemmi_mm.spv")),
    ("gemmi_r", include_bytes!("spv/gemmi_r.spv")),
    ("gemmi_rt", include_bytes!("spv/gemmi_rt.spv")),
    ("coop_layout", include_bytes!("spv/coop_layout.spv")),
    ("gemm_f_mm", include_bytes!("spv/gemm_f_mm.spv")),
    ("gemm_f_mm_f16", include_bytes!("spv/gemm_f_mm_f16.spv")),
    ("gemmi_s", include_bytes!("spv/gemmi_s.spv")),
    ("gemm_red", include_bytes!("spv/gemm_red.spv")),
    ("gemmi_s_16", include_bytes!("spv/gemmi_s_16.spv")),
    ("gemmi_s2", include_bytes!("spv/gemmi_s2.spv")),
    ("gemmi_s2_16", include_bytes!("spv/gemmi_s2_16.spv")),
    ("gemv_f", include_bytes!("spv/gemv_f.spv")),
    ("gemv_f8", include_bytes!("spv/gemv_f8.spv")),
    ("gemv_q", include_bytes!("spv/gemv_q.spv")),
    ("hadamard", include_bytes!("spv/hadamard.spv")),
    ("hc_mix", include_bytes!("spv/hc_mix.spv")),
    ("hc_mix_q", include_bytes!("spv/hc_mix_q.spv")),
    ("hc_up_mix_q", include_bytes!("spv/hc_up_mix_q.spv")),
    ("hc_silu", include_bytes!("spv/hc_silu.spv")),
    ("hc_write", include_bytes!("spv/hc_write.spv")),
    ("hc_write_norm", include_bytes!("spv/hc_write_norm.spv")),
    ("ink_attn", include_bytes!("spv/ink_attn.spv")),
    ("ink_attn_merge", include_bytes!("spv/ink_attn_merge.spv")),
    ("ink_attn_paged", include_bytes!("spv/ink_attn_paged.spv")),
    ("ink_attn_prefill", include_bytes!("spv/ink_attn_prefill.spv")),
    ("ink_attn_prefill_tile", include_bytes!("spv/ink_attn_prefill_tile.spv")),
    ("ink_attn_verify", include_bytes!("spv/ink_attn_verify.spv")),
    ("ink_attn_verify_1p", include_bytes!("spv/ink_attn_verify_1p.spv")),
    ("ink_attn_verify_merge", include_bytes!("spv/ink_attn_verify_merge.spv")),
    ("ink_attn_prefill_paged", include_bytes!("spv/ink_attn_prefill_paged.spv")),
    ("attn_sel", include_bytes!("spv/attn_sel.spv")),
    ("vit_attn", include_bytes!("spv/vit_attn.spv")),
    ("vit_attn_cm", include_bytes!("spv/vit_attn_cm.spv")),
    ("vit_attn_x16", include_bytes!("spv/vit_attn_x16.spv")),
    ("add_norm_f16", include_bytes!("spv/add_norm_f16.spv")),
    ("vit_v_tiles", include_bytes!("spv/vit_v_tiles.spv")),
    ("swiglu_f16", include_bytes!("spv/swiglu_f16.spv")),
    ("vit_norm", include_bytes!("spv/vit_norm.spv")),
    ("vit_bias", include_bytes!("spv/vit_bias.spv")),
    ("vit_rope", include_bytes!("spv/vit_rope.spv")),
    ("gemm_x16", include_bytes!("spv/gemm_x16.spv")),
    ("to_f16", include_bytes!("spv/to_f16.spv")),
    ("vit_rope_tab", include_bytes!("spv/vit_rope_tab.spv")),
    ("ink_clip", include_bytes!("spv/ink_clip.spv")),
    ("ink_commit_verify", include_bytes!("spv/ink_commit_verify.spv")),
    ("ink_clip_paged", include_bytes!("spv/ink_clip_paged.spv")),
    ("ink_conv", include_bytes!("spv/ink_conv.spv")),
    ("ink_conv_batch", include_bytes!("spv/ink_conv_batch.spv")),
    ("ink_conv_clip_kv", include_bytes!("spv/ink_conv_clip_kv.spv")),
    ("ink_conv_fused", include_bytes!("spv/ink_conv_fused.spv")),
    ("ink_ctrl_gate", include_bytes!("spv/ink_ctrl_gate.spv")),
    ("ink_ctrl_out", include_bytes!("spv/ink_ctrl_out.spv")),
    ("ink_ffn_sum", include_bytes!("spv/ink_ffn_sum.spv")),
    ("ink_mix", include_bytes!("spv/ink_mix.spv")),
    ("ink_mix_norm_q", include_bytes!("spv/ink_mix_norm_q.spv")),
    ("ink_route", include_bytes!("spv/ink_route.spv")),
    ("ink_route_compact", include_bytes!("spv/ink_route_compact.spv")),
    ("kv_store", include_bytes!("spv/kv_store.spv")),
    ("l2_norm", include_bytes!("spv/l2_norm.spv")),
    ("moe_combine", include_bytes!("spv/moe_combine.spv")),
    ("moe_down_combine", include_bytes!("spv/moe_down_combine.spv")),
    ("moe_combine_seq", include_bytes!("spv/moe_combine_seq.spv")),
    ("moe_gemv_f", include_bytes!("spv/moe_gemv_f.spv")),
    ("moe_gemv_q", include_bytes!("spv/moe_gemv_q.spv")),
    ("moe_gemv_q8", include_bytes!("spv/moe_gemv_q8.spv")),
    ("moe_gemv_iq8", include_bytes!("spv/moe_gemv_iq8.spv")),
    ("moe_route", include_bytes!("spv/moe_route.spv")),
    ("norm_gate", include_bytes!("spv/norm_gate.spv")),
    ("ple_conv", include_bytes!("spv/ple_conv.spv")),
    ("ple_gate", include_bytes!("spv/ple_gate.spv")),
    ("quant_q8", include_bytes!("spv/quant_q8.spv")),
    ("quant_xq", include_bytes!("spv/quant_xq.spv")),
    ("qsa_pool", include_bytes!("spv/qsa_pool.spv")),
    ("qsa_score", include_bytes!("spv/qsa_score.spv")),
    ("qsa_select", include_bytes!("spv/qsa_select.spv")),
    ("rms_norm", include_bytes!("spv/rms_norm.spv")),
    ("rope_neox", include_bytes!("spv/rope_neox.spv")),
    ("rope_table", include_bytes!("spv/rope_table.spv")),
    ("router_topk", include_bytes!("spv/router_topk.spv")),
    ("ssm_gates", include_bytes!("spv/ssm_gates.spv")),
    ("situ", include_bytes!("spv/situ.spv")),
    ("situ_q", include_bytes!("spv/situ_q.spv")),
    ("softcap", include_bytes!("spv/softcap.spv")),
    ("swiglu", include_bytes!("spv/swiglu.spv")),
    ("hy4_attn", include_bytes!("spv/hy4_attn.spv")),
    ("geglu", include_bytes!("spv/geglu.spv")),
    ("gather_mul", include_bytes!("spv/gather_mul.spv")),
    ("wsum", include_bytes!("spv/wsum.spv")),
    ("add_scale", include_bytes!("spv/add_scale.spv")),
    ("swiglu_clamp", include_bytes!("spv/swiglu_clamp.spv")),
    ("relu_sqr", include_bytes!("spv/relu_sqr.spv")),
    ("nemo_gdp", include_bytes!("spv/nemo_gdp.spv")),
    ("nemo_conv_chunk", include_bytes!("spv/nemo_conv_chunk.spv")),
    ("nemo_gdp_scan", include_bytes!("spv/nemo_gdp_scan.spv")),
    ("nemo_gdp_gram", include_bytes!("spv/nemo_gdp_gram.spv")),
    ("nemo_gdp_ring", include_bytes!("spv/nemo_gdp_ring.spv")),
    ("nemo_gdp_norm", include_bytes!("spv/nemo_gdp_norm.spv")),
    ("nemo_read", include_bytes!("spv/nemo_read.spv")),
    ("nemo_write", include_bytes!("spv/nemo_write.spv")),
    ("nemo_kv", include_bytes!("spv/nemo_kv.spv")),
    ("nemo_kv_rows", include_bytes!("spv/nemo_kv_rows.spv")),
    ("nemo_attn", include_bytes!("spv/nemo_attn.spv")),
    ("nemo_scores", include_bytes!("spv/nemo_scores.spv")),
    ("idx_scores_cm", include_bytes!("spv/idx_scores_cm.spv")),
    ("nemo_select", include_bytes!("spv/nemo_select.spv")),
    ("nemo_attend", include_bytes!("spv/nemo_attend.spv")),
    ("nemo_attn_chunk", include_bytes!("spv/nemo_attn_chunk.spv")),
    ("nemo_moe_f8_dev", include_bytes!("spv/nemo_moe_f8_dev.spv")),
    ("nemo_moe_route", include_bytes!("spv/nemo_moe_route.spv")),
    ("nemo_moe_combine", include_bytes!("spv/nemo_moe_combine.spv")),
    ("prefetch", include_bytes!("spv/prefetch.spv")),
    ("idx_score_dec", include_bytes!("spv/idx_score_dec.spv")),
    ("attn_sel_wide", include_bytes!("spv/attn_sel_wide.spv")),
    ("attn_sel_cm", include_bytes!("spv/attn_sel_cm.spv")),
    // quant_xq under another name, so that it gets no barrier inside a batch: its output is read after the batch.
    ("swiglu_q", include_bytes!("spv/quant_xq.spv")),
    ("topk_rows", include_bytes!("spv/topk_rows.spv")),
    ("quant_f8", include_bytes!("spv/quant_f8.spv")),
    ("moe_f8", include_bytes!("spv/moe_f8.spv")),
    ("moe_f8_256", include_bytes!("spv/moe_f8_256.spv")),
    ("moe_f8_col", include_bytes!("spv/moe_f8_col.spv")),
    ("moe_f8_256_col", include_bytes!("spv/moe_f8_256_col.spv")),
    ("nemo_down_col", include_bytes!("spv/nemo_down_col.spv")),
    ("gemm_h_bf16", include_bytes!("spv/gemm_h_bf16.spv")),
    ("gemm_h_mxfp8", include_bytes!("spv/gemm_h_mxfp8.spv")),
];

/// Whether `attn_sel_cm` was refused once.
static ATTN_CM_REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

// These are optional half-precision paths. The encoder has a separate full-precision
// path and the experimental accumulator is selected only on shaderFloat16 devices.
fn requires_fp16(name: &str) -> bool {
    matches!(name, "gemm_f_mm_f16" | "to_f16" | "swiglu_f16" | "add_norm_f16" | "vit_rope_tab" | "vit_v_tiles")
}

/// Kernels using half/f16 helpers, built with `-DNO_FP16` by `tools/gen_spirv.sh` for devices without `shaderFloat16`.
const SPV_NOFP16: &[(&str, &[u8])] = &[
    ("attn_decode", include_bytes!("spv/attn_decode_nofp16.spv")),
    ("attn_decode_llama", include_bytes!("spv/attn_decode_llama_nofp16.spv")),
    ("attn_prefill_dp", include_bytes!("spv/attn_prefill_dp_nofp16.spv")),
    ("attn_prefill_gather", include_bytes!("spv/attn_prefill_gather_nofp16.spv")),
    ("attn_prefill_llama", include_bytes!("spv/attn_prefill_llama_nofp16.spv")),
    ("attn_prefill_tile", include_bytes!("spv/attn_prefill_tile_nofp16.spv")),
    ("attn_prefill_tile_dot", include_bytes!("spv/attn_prefill_tile_dot_nofp16.spv")),
    ("attn_sel", include_bytes!("spv/attn_sel_nofp16.spv")),
    ("dequant", include_bytes!("spv/dequant_nofp16.spv")),
    ("dspark_attn", include_bytes!("spv/dspark_attn_nofp16.spv")),
    ("dspark_markov", include_bytes!("spv/dspark_markov_nofp16.spv")),
    ("gemm_f_dp", include_bytes!("spv/gemm_f_dp_nofp16.spv")),
    ("gemm_f_mm", include_bytes!("spv/gemm_f_mm_nofp16.spv")),
    ("gemm_f_r2", include_bytes!("spv/gemm_f_r2_nofp16.spv")),
    ("gemmi_dp", include_bytes!("spv/gemmi_dp_nofp16.spv")),
    ("gemmi_mm", include_bytes!("spv/gemmi_mm_nofp16.spv")),
    ("gemmi_r2", include_bytes!("spv/gemmi_r2_nofp16.spv")),
    ("gemv_f", include_bytes!("spv/gemv_f_nofp16.spv")),
    ("gemv_q", include_bytes!("spv/gemv_q_nofp16.spv")),
    ("hc_up_mix_q", include_bytes!("spv/hc_up_mix_q_nofp16.spv")),
    ("ink_attn", include_bytes!("spv/ink_attn_nofp16.spv")),
    ("ink_attn_paged", include_bytes!("spv/ink_attn_paged_nofp16.spv")),
    ("ink_attn_prefill", include_bytes!("spv/ink_attn_prefill_nofp16.spv")),
    ("ink_attn_prefill_paged", include_bytes!("spv/ink_attn_prefill_paged_nofp16.spv")),
    ("ink_attn_prefill_tile", include_bytes!("spv/ink_attn_prefill_tile_nofp16.spv")),
    ("ink_attn_verify", include_bytes!("spv/ink_attn_verify_nofp16.spv")),
    ("ink_attn_verify_1p", include_bytes!("spv/ink_attn_verify_1p_nofp16.spv")),
    ("ink_clip", include_bytes!("spv/ink_clip_nofp16.spv")),
    ("ink_clip_paged", include_bytes!("spv/ink_clip_paged_nofp16.spv")),
    ("ink_conv_clip_kv", include_bytes!("spv/ink_conv_clip_kv_nofp16.spv")),
    ("kv_store", include_bytes!("spv/kv_store_nofp16.spv")),
    ("moe_down_combine", include_bytes!("spv/moe_down_combine_nofp16.spv")),
    ("moe_gemv_f", include_bytes!("spv/moe_gemv_f_nofp16.spv")),
    ("moe_gemv_iq8", include_bytes!("spv/moe_gemv_iq8_nofp16.spv")),
    ("moe_gemv_q", include_bytes!("spv/moe_gemv_q_nofp16.spv")),
    ("moe_gemv_q8", include_bytes!("spv/moe_gemv_q8_nofp16.spv")),
    ("rms_norm", include_bytes!("spv/rms_norm_nofp16.spv")),
];

/// The kernels that use `double` (RoPE angles, quantizer reciprocals), built again with `-DNO_FP64` by `tools/gen_spirv.sh`:
/// float-float arithmetic and `fdiv`, no Float64 capability. A device without shaderFloat64 (Intel Arc) runs these.
const SPV_NOFP64: &[(&str, &[u8])] = &[
    ("attn_merge", include_bytes!("spv/attn_merge_nofp64.spv")),
    ("dspark_mix_norm", include_bytes!("spv/dspark_mix_norm_nofp64.spv")),
    ("ink_attn_verify_1p", include_bytes!("spv/ink_attn_verify_1p_nofp64.spv")),
    ("ink_attn_verify_merge", include_bytes!("spv/ink_attn_verify_merge_nofp64.spv")),
    ("hc_mix_q", include_bytes!("spv/hc_mix_q_nofp64.spv")),
    ("hc_up_mix_q", include_bytes!("spv/hc_up_mix_q_nofp64.spv")),
    ("hc_write_norm", include_bytes!("spv/hc_write_norm_nofp64.spv")),
    ("ink_clip", include_bytes!("spv/ink_clip_nofp64.spv")),
    ("ink_clip_paged", include_bytes!("spv/ink_clip_paged_nofp64.spv")),
    ("ink_conv_clip_kv", include_bytes!("spv/ink_conv_clip_kv_nofp64.spv")),
    ("ink_mix_norm_q", include_bytes!("spv/ink_mix_norm_q_nofp64.spv")),
    ("kv_store", include_bytes!("spv/kv_store_nofp64.spv")),
    ("moe_route", include_bytes!("spv/moe_route_nofp64.spv")),
    ("norm_gate", include_bytes!("spv/norm_gate_nofp64.spv")),
    ("qsa_pool", include_bytes!("spv/qsa_pool_nofp64.spv")),
    ("quant_q8", include_bytes!("spv/quant_q8_nofp64.spv")),
    ("quant_xq", include_bytes!("spv/quant_xq_nofp64.spv")),
    ("rms_norm", include_bytes!("spv/rms_norm_nofp64.spv")),
    ("rope_neox", include_bytes!("spv/rope_neox_nofp64.spv")),
    ("router_topk", include_bytes!("spv/router_topk_nofp64.spv")),
    ("situ_q", include_bytes!("spv/situ_q_nofp64.spv")),
    ("swiglu_q", include_bytes!("spv/quant_xq_nofp64.spv")),
    ("vit_rope", include_bytes!("spv/vit_rope_nofp64.spv")),
];

/// The device, a scratch buffer of XQ bytes for x quantized by `quant_xq` when an op does that itself, the IQ lookup
/// tables (`iq_tables`), the growable q8 rows for `gemmi` prefill, a fixed q8 buffer for `<= TMAX` graphed forwards,
/// and the split-K slices of batched-decode GEMMs (`SPLIT_SCR` bytes, made at first use).
pub struct Vk(Arc<Inner>, Buf, Buf, Mutex<(Buf, Option<[u64; 5]>)>, Mutex<(Buf, Option<[u64; 5]>)>, Mutex<Option<Buf>>, bool);

/// Split-K scratch of a batched GEMM: ks * nd * rows floats, ks chosen so ks * workgroups <= SPLIT_WG (so it fits:
/// rows <= 64 g0 and nd <= 64 g1). 224, 448 and 896 measured alike at 16 rows; 448 was best at 64.
const SPLIT_WG: usize = 448;
const SPLIT_SCR: usize = SPLIT_WG * 64 * 64 * 4;

/// The IQ lookup tables in one buffer, and the `tables.glsl` that names each at its offset from the buffer's address
/// (spec constants 3 and 4). As GLSL const arrays the tables went to per-thread local memory on NVIDIA, which made
/// IQ2_XS expert GEMVs about 200 times slower than on CUDA.
pub fn iq_tables() -> (Vec<u8>, String) {
    use crate::quant::tables::*;
    let (mut b, mut g) = (Vec::new(), String::from("\
// Generated by vulkan::iq_tables via tests/backend.rs glsl_tables_are_fresh (STRATA_WRITE_TABLES=1).
layout(constant_id = 3) const uint TAB_LO = 0;
layout(constant_id = 4) const uint TAB_HI = 0;
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Tab64 { uint64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Tab32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer TabI { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer TabF { float v[]; };
#define TAB (uint64_t(TAB_LO) | uint64_t(TAB_HI) << 32)
"));
    let mut add = |name: &str, ty: &str, v: Vec<u8>| { g += &format!("#define {name} {ty}(TAB + {}ul).v\n", b.len()); b.extend(v) };
    let le64 = |v: &[u64]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let le32 = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
    add("iq2xs_grid", "Tab64", le64(&IQ2XS_GRID));
    add("iq2xxs_grid", "Tab64", le64(&IQ2XXS_GRID));
    add("iq2s_grid", "Tab64", le64(&IQ2S_GRID));
    add("iq1s_grid", "Tab64", le64(&IQ1S_GRID));
    add("iq3xxs_grid", "Tab32", le32(&IQ3XXS_GRID));
    add("iq3s_grid", "Tab32", le32(&IQ3S_GRID));
    add("ksigns_iq2xs", "Tab32", le32(&KSIGNS_IQ2XS.map(u32::from)));
    add("kvalues_iq4nl", "TabI", KVALUES_IQ4NL.iter().flat_map(|&x| i32::from(x).to_le_bytes()).collect());
    add("tq_lut", "TabF", crate::quant::TQ_LUT.iter().flatten().flat_map(|x| x.to_le_bytes()).collect());
    // Pre-packed 2-bit-per-trit IQ1_S/IQ1_M grid (1024 x u32 = 4 KB) so moe_gemv_iq8 loads it with 4 coalesced u32 reads.
    let iq1s_packed: Vec<u32> = IQ1S_GRID.chunks_exact(2).map(|pair| {
        let pack8 = |v: u64| -> u32 {
            let mut p = 0u32;
            for j in 0..8 {
                p |= ((((v >> (8 * j)) & 0xFF) as u32).wrapping_add(1) & 3) << (2 * j);
            }
            p
        };
        pack8(pair[0]) | (pack8(pair[1]) << 16)
    }).collect();
    add("iq1s_packed", "Tab32", le32(&iq1s_packed));
    (b, g)
}

/// Memory types to allocate from, in order of preference (`Inner::buffer`). Flags: 1 device-local, 2 host-visible,
/// 4 host-coherent, 8 host-cached.
const DEVICE: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(1)];
/// Host memory: cached if possible, as CUDA's pinned memory (host reads of uncached memory are slow).
const HOST: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(0xe), vk::MemoryPropertyFlags::from_raw(6)];
/// Device memory the host maps through the PCIe BAR, for the CPU expert mailbox. A kernel polling host memory for the
/// worker's answer can keep reading a stale copy (in L2 on NVIDIA) for hundreds of milliseconds, even with an acquire
/// load; device memory written through the BAR is seen at once. Host reads of it are uncached and slow.
const BAR: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(7), vk::MemoryPropertyFlags::from_raw(0xe),
    vk::MemoryPropertyFlags::from_raw(6)];
/// `BAR` with VK_AMD_device_coherent_memory: AMD's GPU caches device memory without seeing host writes through the
/// BAR (and holds its own writes from the host), so the mailbox is memory the GPU does not cache (flags 0x40, 0x80).
const BAR_AMD: &[vk::MemoryPropertyFlags] = &[vk::MemoryPropertyFlags::from_raw(0xc7), vk::MemoryPropertyFlags::from_raw(0xc6),
    vk::MemoryPropertyFlags::from_raw(7), vk::MemoryPropertyFlags::from_raw(0xe), vk::MemoryPropertyFlags::from_raw(6)];

// Allocation and initial fill must cover the same last word, even for a one-byte buffer.
fn buffer_size(bytes: usize) -> u64 { bytes.max(1).next_multiple_of(4) as u64 }

/// Zero `size` bytes (a multiple of 4) of `buf` from `off`, one vkCmdFillBuffer per GiB. The expert arena of
/// --chunk dynamic is one buffer above maxBufferSize, and its prefill slab passes 4 GiB (16384 tokens of Qwen4-35B-A3B:
/// 4240 MB). On RADV (Mesa 26.3.2) one fill of more than 4 GiB left the bytes past 4 GiB as they were: old expert
/// data, which the combine added into the zero-expected `mo` rows (NaN logits).
fn fill_zero(dev: &ash::Device, cb: vk::CommandBuffer, buf: vk::Buffer, off: u64, size: u64) {
    const PIECE: u64 = 1 << 30;
    let mut at = 0;
    while at < size {
        let n = PIECE.min(size - at);
        unsafe { dev.cmd_fill_buffer(cb, buf, off + at, n, 0) };
        at += n;
    }
}

/// A tuning flag the user can force: `NAME=1` / `NAME=0` overrides the value picked from the device, unset keeps it.
fn tune_flag(name: &str, auto: bool) -> bool {
    match std::env::var(name).ok().as_deref() { Some("0") => false, Some(_) => true, None => auto }
}

/// STRATA_VK_HOSTTIME: (last fence done, seconds waiting for fences, seconds of host work between them, count) of the flushes that wait > 5 ms.
static HOSTTIME: std::sync::Mutex<(Option<std::time::Instant>, f64, f64, usize)> = std::sync::Mutex::new((None, 0.0, 0.0, 0));

/// How long a waiting submit polls its fence before it sleeps in the driver.
const SPIN: std::time::Duration = std::time::Duration::from_micros(300);
/// How long the host waits for a submission before it tells MoE combines still waiting for the CPU worker to give up
/// (err[2], see `Inner::submit`).
const GIVE_UP: std::time::Duration = std::time::Duration::from_secs(1);

/// Bytes of the quantized-x scratch buffer.
const XQ: usize = 4 << 20;

const BATCH_XQ_FMT_Q8_1: u8 = 1;

/// Key for batch-scoped reuse of the private `Vk.1` (`XQ`) scratch buffer after a `Q8_1` `quant_xq` write.
/// Valid only inside an active `Vk::batch`, outside graph recording, and without shared Vulkan handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BatchQ8_1Key {
    src_x: u64,
    eff_stride: usize,
    input_rows: usize,
    cols: usize,
    format: u8,
}

impl BatchQ8_1Key {
    fn new(src_x: u64, x_stride: usize, input_rows: usize, cols: usize, format: u8) -> Self {
        Self {
            src_x,
            eff_stride: if input_rows <= 1 { 0 } else { x_stride },
            input_rows,
            cols,
            format,
        }
    }

    fn src_bytes(self) -> u64 {
        f32_span_bytes(self.input_rows, self.eff_stride, self.cols)
    }
}

fn ranges_overlap(a_start: u64, a_len: u64, b_start: u64, b_len: u64) -> bool {
    if a_len == 0 || b_len == 0 { return false; }
    let a_end = a_start.saturating_add(a_len);
    let b_end = b_start.saturating_add(b_len);
    a_start < b_end && b_start < a_end
}

fn f32_span_bytes(rows: usize, stride: usize, cols: usize) -> u64 {
    if rows == 0 || cols == 0 { return 0; }
    let eff_stride = if rows <= 1 { 0 } else { stride };
    let elems = (rows - 1).saturating_mul(eff_stride).saturating_add(cols);
    (elems as u64).saturating_mul(4)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct BatchQ8_1State {
    entry: Option<(u64, BatchQ8_1Key)>,
}

impl BatchQ8_1State {
    fn clear(&mut self) { self.entry = None; }

    fn is_hit(&self, in_batch: bool, recording_graph: bool, shared: bool, scratch_addr: u64, key: BatchQ8_1Key) -> bool {
        in_batch && !recording_graph && !shared && key.format == BATCH_XQ_FMT_Q8_1 && self.entry == Some((scratch_addr, key))
    }

    fn record(&mut self, in_batch: bool, recording_graph: bool, shared: bool, scratch_addr: u64, key: BatchQ8_1Key) {
        if in_batch && !recording_graph && !shared && key.format == BATCH_XQ_FMT_Q8_1 {
            self.entry = Some((scratch_addr, key));
        } else {
            self.entry = None;
        }
    }

    fn invalidate_if_overlaps(&mut self, dst_addr: u64, dst_bytes: u64) {
        let Some((scratch_addr, key)) = self.entry else { return; };
        if ranges_overlap(dst_addr, dst_bytes, key.src_x, key.src_bytes())
            || ranges_overlap(dst_addr, dst_bytes, scratch_addr, XQ as u64)
        {
            self.entry = None;
        }
    }
}

struct Inner {
    timeline: Arc<()>,
    _entry: ash::Entry,
    instance: ash::Instance,
    pd: vk::PhysicalDevice,
    dev: ash::Device,
    queue: vk::Queue,
    /// A transfer-only queue (copy engines) for the copies inside `beside`, unless STRATA_VK_NO_TQ; its family and
    /// the compute family, which every buffer is shared between.
    tq: Option<vk::Queue>,
    qfs: [u32; 2],
    /// Timeline semaphores signalled by each compute submit (`State::cval`) and transfer submit (`State::tval`).
    csem: vk::Semaphore,
    tsem: vk::Semaphore,
    mem: vk::PhysicalDeviceMemoryProperties,
    budget: bool,
    /// Resolve the amdgpu card once, then read its counters on each memory query.
    drm: Option<std::path::PathBuf>,
    /// Device-local bytes freed in the last second: RADV's budget counts them as used until the kernel releases them
    /// (up to half a second later, measured on gfx1201), so `mem_info` adds them back, as the HIP backend does.
    freed: crate::hip::RecentFrees,
    /// Buffers whose memory is bound in portions (`Range`) work on the compute queue.
    sparse: bool,
    /// `--vram-margin` in bytes (`Backend::set_vram_margin`): device-local VRAM `alloc` keeps free. 0: no floor.
    margin: std::sync::atomic::AtomicUsize,
    /// `Inner::check_budget`: what other processes held of the device-local heap at the first check (None before it),
    /// and the shortfall of the last warning (0: none yet).
    overcommit: Mutex<(Option<u64>, u64)>,
    /// Integrated GPU (APU sharing unified system LPDDR memory between device and host heaps).
    igpu: bool,
    rdna2: bool,
    /// Intel GPU (vendor ID 0x8086), cached from physical device properties.
    intel: bool,
    /// PCI vendor ID cached from physical device properties.
    vendor_id: u32,
    /// Intel proprietary Windows driver (conservative float fallback for non-Xe2).
    intel_win_prop: bool,
    /// The device runs fixed 64-lane subgroups, split into logical 32-lane warps.
    wave64: bool,
    /// Whether compute pipelines may request an explicit subgroup size.
    request_sg: bool,
    /// Use double-precision quantizer reciprocals (`RCP_D`, spec constant 13) on AMD devices even in wave32.
    rcp_d: bool,
    /// warp_sum uses the native subgroup add (spec constant FAST_SUM; on Intel).
    fast_sum: bool,
    /// deltanet: 4-float chunks of a state row per lane (4; 2 on Intel: fewer registers per lane).
    delta_nc: u32,
    /// gemm_raw runs `gemmi_mm` / `gemm_f_mm` (small per-invocation tile, any subgroup size) instead of gemmi_dp / gemm_f_dp; STRATA_VK_MM overrides.
    mm: bool,
    /// Experimental f16vec2 partial accumulator for gemm_f_mm (STRATA_VK_F16_ACC=1, off in llama_numerics).
    f16_acc: bool,
    /// Down experts and their combine in one dispatch (moe_down_combine): not on Intel, where moe_gemv_q + moe_combine is faster.
    fuse_down: bool,
    /// Subgroup size of gemmi_mm / gemm_f_mm (they use no subgroup operation).
    mm_sg: u32,
    /// deltanet subgroup size (32, or 16 on Intel; the kernel needs dk / (4 NC) lanes at most).
    delta_sg: u32,
    /// AMD RDNA3 / RDNA3.5 (gfx11xx) or iGPU whose small L2 cache hurts from next-layer MoE prefetch.
    gfx11: bool,
    /// gemv_q: a matrix with fewer rows than this many workgroups (rows / 8) splits each row over several subgroups
    /// (0 = never, except on Intel: 128).
    gemv_wgs: u32,
    /// moe_gemv_q: rows-per-warp numerator (`rpw = (moe_rpw_num / cols).clamp(1, 32)`) for multi-token `max_nm > 1`
    /// dispatches (default 8192; 0 falls back to 1). Also reused by Mellum `moe_gemv_f` tiling (`clamp(1, 8)` when
    /// `xg == 1 && cols < 2048`; 0 disables tiling). Cached at init to avoid per-dispatch env lookups.
    moe_rpw_num: usize,
    /// The device has (and the kernels use) shaderFloat64; without it the `SPV_NOFP64` variants run.
    fp64: bool,
    /// Device has shaderFloat16; without it the `SPV_NOFP16` variants run when available.
    fp16: bool,
    /// Decode attention never switches to its long-context kernel (attn_decode_gqa): the AMD proprietary driver gives
    /// NaN from it on Vega. AMD devices off RADV, unless STRATA_ATT_GQA_MIN is set.
    gqa1: bool,
    /// VK_KHR_cooperative_matrix with the 16 x 16 x 16 f16 / f32 shape is enabled (`gemm_f`, `attn_prefill`).
    coop: bool,
    /// Subgroup vote in compute shaders (`attn_sel_cm`).
    vote: bool,
    /// Without cooperative matrices: run the tiled `attn_prefill_tile` (one KV-head tile shared by 32 query/head tasks)
    /// when the device allows it. STRATA_VK_DP_OLD=1 keeps the older per-query `attn_prefill_dp`.
    dp_tile: bool,
    /// STRATA_VK_ATTN_DOTK=1 and this device can run it: prefill attention's QK^T goes through the hardware 4x8
    /// int8 dot products over the K cache's own codes, reused losslessly, so only Q adds noise. One kernel,
    /// `attn_prefill_tile_dot`: the K mode's algebra (q8/q4/q2/q5) is an early-return path off the KV_MODE
    /// spec constant, pruned per pipeline. Needs the tiled path, head_dim 128 or 256 (checked per call) and a
    /// non-turbo V cache. Numeric by design; default off.
    attn_dotk: bool,
    /// The int8-dot decision is journaled once per process, so a bench run shows whether the path engaged.
    dotk_logged: std::sync::atomic::AtomicBool,
    /// Measured prefill-attention pair rate (pairs/s) per attention shape, sizing the adaptive slice
    /// budget; empty = nothing probed yet.
    attn_rates: Mutex<Vec<(AttnShape, usize)>>,
    /// Int8 cooperative matrix K-dimension (`32` for NVIDIA `16x16x32`, `16` for AMD RDNA3/3.5 `16x16x16`, `0` = off).
    coop_i8: u32,
    /// VK_EXT_shader_float8 with 16 x 16 x 16 E4M3 x E5M2 / f32 cooperative matrices is enabled (`moe_f8`).
    coop_f8: bool,
    /// Without int8 cooperative matrices, GEMMs of quantized weights run as gemmi_dp (int8 dot products), else as
    /// gemm_f_dp (`gemm_raw`): false without hardware int8 dot products, except on RADV.
    dp4: bool,
    explicit_handoff: bool,
    host_mailbox: bool,
    /// VK_AMD_device_coherent_memory is enabled (the mailbox uses `BAR_AMD`).
    amd_coherent: bool,
    /// An AMD GPU without it: the CPU expert mailbox cannot work (the GPU caches it), so a timeout names the fix.
    amd_plain: bool,
    /// VK_EXT_conditional_rendering, unless STRATA_VK_NO_COND or its self-test failed: a MoE combine whose wait for
    /// the CPU worker gave up skips the rest of the submission (`skip_rest`), and the host finishes the forward.
    cr: Option<ash::ext::conditional_rendering::Device>,
    /// Specialization constant 0 of kernels that quantize x: llama.cpp q8_K numerics (`--llama-numerics`).
    llama: u32,
    /// Specialization constants 15 and 16 of every kernel: independent K and V cache modes
    /// (0 = f16, 1 = q8, 2 = q4, 3 = q2, 4 = turbo4, 5 = turbo3, 6 = turbo2).
    kv_k_mode: u32,
    kv_v_mode: u32,
    /// `maxComputeSharedMemorySize` of the device (or STRATA_VK_SMEM_LIMIT, a test hook): no pipeline may need more
    /// `Workgroup` bytes than this (`Vk::pipeline`), or the driver accepts it and faults at dispatch (Xid 13 on Volta).
    smem_limit: u32,
    /// Nanoseconds per GPU timestamp tick (`VkPhysicalDeviceLimits::timestampPeriod`).
    ts_period: f32,
    /// STRATA_VK_STATS: print the driver's statistics (registers, ...) of each pipeline as it is created.
    stats: bool,
    /// The one pipeline layout: a 128-byte push constant range (the Vulkan minimum), no descriptor sets.
    layout: vk::PipelineLayout,
    st: Mutex<State>,
}

struct State {
    /// Command buffers for ops outside graphs, recycled after each wait.
    pool: vk::CommandPool,
    spare: Vec<vk::CommandBuffer>,
    /// Submitted since the last wait.
    used: Vec<vk::CommandBuffer>,
    /// Closed command buffers and graph replays queued in execution order for the next `submit`.
    queued: Vec<vk::CommandBuffer>,
    /// The open command buffer.
    cur: Option<vk::CommandBuffer>,
    /// The command buffer with conditional rendering on (`cond_on`), ended before the buffer is.
    cond: Option<vk::CommandBuffer>,
    /// Conditional rendering failed the self-test in `Vk::new`: not used.
    no_cond: bool,
    /// The driver lays cooperative matrices out as `gemmi_r` reads them (`Vk::layout_test`).
    gemmi_r: bool,
    /// Set by `skip_rest` when a non-fast-path MoE combine (`mb != 0`) uses conditional rendering.
    need_cond: bool,
    /// A MoE combine gave up waiting for the CPU worker since the last `stalled` (see `Backend::stalled`).
    stalled: bool,
    /// Work was submitted since the last wait.
    busy: bool,
    /// Graph command buffers, kept for the backend's life.
    gpool: vk::CommandPool,
    graphs: HashMap<u64, vk::CommandBuffer>,
    /// The graph being recorded; ops go there instead of `cur`.
    rec: Option<vk::CommandBuffer>,
    /// Inside `batch`: dispatches get no barrier after them (except `quant_xq`, read by the GEMV after it). Repeated
    /// immutable Q8_1 projections in the same batch may reuse `Vk.1` via `batch_q8_1`.
    batch: bool,
    /// Shared `Vk.1` scratch has been written inside the active `batch`; a later `quant_xq` into `Vk.1` in the same
    /// batch must emit a compute barrier first so earlier in-flight GEMVs finish reading it.
    batch_xq_used: bool,
    #[cfg(test)]
    batch_xq_prebarriers: usize,
    /// Set once `Vk::share()` clones this handle; disables batch-scoped `Vk.1` reuse conservatively.
    shared: bool,
    /// Batch-scoped `Q8_1` scratch state in `Vk.1` (`self.1`), cleared on entry, exit, error, and writes.
    batch_q8_1: BatchQ8_1State,
    /// Shared `Vk.1` scratch has been written inside the active `batch`; a later `quant_xq` into `Vk.1` in the same
    /// batch must emit a compute barrier first so earlier in-flight GEMVs finish reading it (from upstream #701).
    batch_xq_used: bool,
    #[cfg(test)]
    batch_xq_prebarriers: usize,
    #[cfg(test)]
    quant_q8_1_dispatches: usize,
    #[cfg(test)]
    quant_q8_dispatches: usize,
    #[cfg(test)]
    gemm_q8_cache_hits: usize,
    #[cfg(test)]
    gemm_f_fallbacks: usize,
    /// Inside `beside` (with a transfer queue): staged copies go to `tcur` on the transfer queue, after the compute
    /// submit `bwait` (the work before `beside`).
    beside: bool,
    tpool: vk::CommandPool,
    tcur: Option<vk::CommandBuffer>,
    tspare: Vec<vk::CommandBuffer>,
    tused: Vec<vk::CommandBuffer>,
    /// Bytes copied in `tcur`, from `staging` at `tstart` on.
    tbytes: usize,
    tstart: usize,
    /// Submitted transfer command buffers that may still read `staging`: (start, end, `tsem` value when done). The
    /// copies inside `beside` use `staging` as a ring, waiting only for these; `cstaged`: a compute-queue copy reads
    /// it too (until the next wait).
    tring: std::collections::VecDeque<(usize, usize, u64)>,
    cstaged: bool,
    /// Last values signalled on `csem` and `tsem`; `bwait` as above; the next compute submit waits for `tsem` to
    /// reach `twait` (0: no wait).
    cval: u64,
    tval: u64,
    bwait: u64,
    twait: u64,
    /// `tval` after the last `beside`: the compute submit after the next `beside` waits for it.
    tlag: u64,
    /// `tval` after the last `copy_beside` / `copy_independent`: `copy_join` folds it into `twait`.
    cwait: u64,
    copy_bwait: u64,
    pipes: HashMap<(&'static str, Vec<u32>), vk::Pipeline>,
    fence: vk::Fence,
    staging: (vk::Buffer, vk::DeviceMemory),
    /// Mapped `staging` (a pointer kept as an integer so the state is `Send`).
    map: usize,
    /// Bytes of `staging` that queued host-to-device copies still read; freed by the next wait.
    staged: usize,
    /// `open_cb` calls; `copied` holds its value after the last staged copy and the staged bytes in `cur` not yet
    /// submitted, so `htod` knows when `cur` holds nothing but its own copies.
    ops: usize,
    copied: (usize, usize),
    /// Live buffers by start address: (buffer, bytes, memory heap index).
    bufs: BTreeMap<u64, (vk::Buffer, usize, usize)>,
    /// The buffers of `alloc_host_mapped` by host address: `htod` copies from them in place.
    hosts: BTreeMap<usize, (vk::Buffer, usize)>,
    /// Host-mapped words: the error that `moe_combine` sets when it gives up waiting for the CPU worker, then the
    /// polls the combines spent waiting since the last wait here (see mb_wait.glsl). Buffer, memory, host pointer,
    /// device address.
    err: (vk::Buffer, vk::DeviceMemory, usize, u64),
    /// Device-local scratch (512 B) for Inkling compacted unique MoE expert ids, slot bitmasks, and VkDispatchIndirectCommand args.
    moe_ind: (vk::Buffer, vk::DeviceMemory, u64),
    /// STRATA_VK_PROF: timestamps before and after each dispatch outside graphs (its own time, without the copies and
    /// waits before it), names in order, and per-name totals (ns, calls)
    /// printed on drop.
    prof: Option<(vk::QueryPool, Vec<String>, HashMap<String, (u64, usize)>)>,
    /// The prefill position last read from a `step` buffer, and that buffer's address. A host copy into the buffer
    /// clears it, so a chunk reads it once, not once per layer.
    step_pos: Option<(u64, usize)>,
}

/// Owner of one `Buf`: the buffer and its memory, freed on drop. `host`: its host address when it came from
/// `alloc_host_mapped`, else 0.
struct Mem { vk: Arc<Inner>, buf: vk::Buffer, mem: vk::DeviceMemory, addr: u64, device_bytes: usize, host: usize }

impl Drop for Mem {
    fn drop(&mut self) {
        let mut st = self.vk.st();
        st.batch_q8_1.clear();
        let _ = self.vk.flush(&mut st); // queued work may still use the buffer
        st.bufs.remove(&self.addr);
        if self.host != 0 { st.hosts.remove(&self.host); crate::weights::driver_memory(self.host, 0); }
        // Host buffers are mapped in `buf` (`device_bytes` 0): unmapping precedes the free.
        if self.device_bytes == 0 { unsafe { self.vk.dev.unmap_memory(self.mem) }; }
        unsafe { self.vk.dev.destroy_buffer(self.buf, None); self.vk.dev.free_memory(self.mem, None) }
        self.vk.freed.note(self.device_bytes);
    }
}

/// For tests: the backend binds no memory in portions, as on a device without sparse buffers.
#[doc(hidden)]
pub static NO_PORTIONS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A sparse buffer with memory bound under it from its start (`Backend::portions`), each piece (offset, bytes) an
/// allocation of its own.
struct Range { vk: Arc<Inner>, buf: vk::Buffer, addr: u64, len: usize, portion: usize, align: usize, ty: u32, host: bool, fence: vk::Fence, mems: Mutex<Vec<(usize, usize, vk::DeviceMemory)>> }

/// Sizes and offsets of `Range`'s binds are multiples of this (the alignment RADV asks for), or of the driver's alignment
/// where that is larger (`Range::align`).
const SPARSE_ALIGN: usize = 64 << 10;

impl Range {
    fn buffer(vk: &Inner, len: usize) -> anyhow::Result<vk::Buffer> {
        let mut bi = vk::BufferCreateInfo::default().size(len as u64).usage(vk.usage())
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_RESIDENCY);
        if vk.qfs[0] != vk.qfs[1] { bi = bi.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&vk.qfs); }
        Ok(unsafe { vk.dev.create_buffer(&bi, None) }?)
    }
    fn align(vk: &Inner) -> anyhow::Result<usize> {
        let buf = Self::buffer(vk, SPARSE_ALIGN)?;
        let req = unsafe { vk.dev.get_buffer_memory_requirements(buf) };
        unsafe { vk.dev.destroy_buffer(buf, None) };
        Ok(SPARSE_ALIGN.max(req.alignment as usize))
    }
    fn new(vk: &Arc<Inner>, len: usize, portion: usize, host: bool) -> anyhow::Result<Range> {
        let align = Self::align(vk)?;
        ensure!(len > 0 && portion > 0 && portion.is_multiple_of(align), "a range of {len} bytes in portions of {portion}");
        let buf = Self::buffer(vk, len.next_multiple_of(align))?;
        let req = unsafe { vk.dev.get_buffer_memory_requirements(buf) };
        let ty = if host { HOST } else { DEVICE }.iter().find_map(|&want| (0..vk.mem.memory_type_count).find(|&i| req.memory_type_bits & (1 << i) != 0
            && mem_type_ok(vk.mem.memory_types[i as usize].property_flags, want, vk.igpu)));
        let fence = unsafe { vk.dev.create_fence(&vk::FenceCreateInfo::default(), None) };
        let (Some(ty), Ok(fence), true) = (ty, fence, (align as u64).is_multiple_of(req.alignment)) else {
            unsafe { if let Ok(f) = fence { vk.dev.destroy_fence(f, None) } vk.dev.destroy_buffer(buf, None) };
            anyhow::bail!("no memory type for a sparse buffer, or an alignment of {} bytes", req.alignment);
        };
        let addr = unsafe { vk.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        let heap = vk.mem.memory_types[ty as usize].heap_index as usize;
        vk.st().bufs.insert(addr, (buf, len, heap));
        Ok(Range { vk: vk.clone(), buf, addr, len, portion, align, ty, host, fence, mems: Mutex::new(vec![]) })
    }
    fn mems(&self) -> MutexGuard<'_, Vec<(usize, usize, vk::DeviceMemory)>> { self.mems.lock().unwrap_or_else(|e| e.into_inner()) }
    /// Where the memory of `mems` ends.
    fn end(mems: &[(usize, usize, vk::DeviceMemory)]) -> usize { mems.last().map_or(0, |m| m.0 + m.1) }
    /// Put `mem` (null: none) under the `size` bytes at `at`, and wait until it is there. The state is held: the queue
    /// has one user at a time.
    fn bind(&self, _st: &mut State, at: usize, size: usize, mem: vk::DeviceMemory) -> anyhow::Result<()> {
        let binds = [vk::SparseMemoryBind::default().resource_offset(at as u64).size(size as u64).memory(mem)];
        let bufs = [vk::SparseBufferMemoryBindInfo::default().buffer(self.buf).binds(&binds)];
        unsafe {
            self.vk.dev.queue_bind_sparse(self.vk.queue, &[vk::BindSparseInfo::default().buffer_binds(&bufs)], self.fence)?;
            self.vk.dev.wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.vk.dev.reset_fences(&[self.fence])?;
        }
        Ok(())
    }
    /// Memory of its own for the next `size` bytes behind what is bound.
    fn extend(&self, mems: &mut Vec<(usize, usize, vk::DeviceMemory)>, size: usize) -> anyhow::Result<()> {
        let (at, mut flags) = (Self::end(mems), vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS));
        let m = unsafe { self.vk.dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(size as u64)
            .memory_type_index(self.ty).push_next(&mut flags), None) }?;
        if let Err(e) = self.bind(&mut self.vk.st(), at, size, m) {
            unsafe { self.vk.dev.free_memory(m, None) };
            return Err(e);
        }
        mems.push((at, size, m));
        Ok(())
    }
    /// The driver's count after `bytes` were bound (`Inner::check_budget`).
    fn counted(&self, bytes: usize) {
        if bytes > 0 && !self.host { self.vk.check_budget(self.vk.mem.memory_types[self.ty as usize].heap_index as usize, bytes as u64); }
    }
}

impl crate::backend::Portions for Range {
    fn addr(&self) -> u64 { self.addr }
    fn len(&self) -> usize { self.len }
    fn portion(&self) -> usize { self.portion }
    fn bound(&self) -> usize { Self::end(&self.mems()).min(self.len) }
    fn bind_while(&self, room: &mut dyn FnMut(usize) -> bool) -> anyhow::Result<()> {
        let mut mems = self.mems();
        let had = Self::end(&mems);
        let mut err = Ok(());
        while err.is_ok() && Self::end(&mems) < self.len {
            let n = (self.len - Self::end(&mems)).min(self.portion).next_multiple_of(self.align);
            if !room(n) { break; }
            err = self.extend(&mut mems, n);
        }
        self.counted(Self::end(&mems) - had);
        err
    }
    fn bind_to(&self, end: usize) -> anyhow::Result<()> {
        ensure!(end <= self.len, "{end} bytes of a range of {}", self.len);
        let mut mems = self.mems();
        let had = Self::end(&mems);
        if end <= had { return Ok(()); }
        self.extend(&mut mems, end.next_multiple_of(self.portion).min(self.len.next_multiple_of(self.align)) - had)?;
        self.counted(Self::end(&mems) - had);
        Ok(())
    }
    fn unbind_from(&self, keep: usize) -> anyhow::Result<()> {
        let mut mems = self.mems();
        if mems.last().is_none_or(|m| m.0 < keep) { return Ok(()); }
        let (mut out, mut bytes, mut err) = (vec![], 0, Ok(()));
        {
            let mut st = self.vk.st();
            self.vk.flush(&mut st)?;
            while let Some(&(at, size, m)) = mems.last().filter(|m| m.0 >= keep) {
                if let Err(e) = self.bind(&mut st, at, size, vk::DeviceMemory::null()) { err = Err(e); break; }
                mems.pop();
                out.push(m);
                bytes += size;
            }
        }
        let before = self.vk.free_now();
        for m in out { unsafe { self.vk.dev.free_memory(m, None) } }
        if self.host { return err; }
        let t = std::time::Instant::now();
        // Other processes may take some of it meanwhile, so most of it is enough.
        let want = before + bytes - (bytes / 8).min(64 << 20);
        while self.vk.free_now() < want && t.elapsed() < crate::backend::FREE_SETTLE { std::thread::sleep(std::time::Duration::from_millis(1)); }
        err
    }
}

impl Drop for Range {
    fn drop(&mut self) {
        let mut st = self.vk.st();
        let _ = self.vk.flush(&mut st);
        st.bufs.remove(&self.addr);
        let mems = std::mem::take(self.mems.get_mut().unwrap_or_else(|e| e.into_inner()));
        let bytes = if self.host { 0 } else { Self::end(&mems) };
        unsafe {
            self.vk.dev.destroy_buffer(self.buf, None);
            for m in mems { self.vk.dev.free_memory(m.2, None) }
            self.vk.dev.destroy_fence(self.fence, None);
        }
        self.vk.freed.note(bytes);
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        if std::env::var_os("STRATA_VK_HOSTTIME").is_some() {
            let h = HOSTTIME.lock().unwrap();
            if h.3 > 1 { eprintln!("hosttime: {} long flushes, waiting for the GPU {:.2} ms each, host work between flushes {:.2} ms each", h.3, 1e3 * h.1 / h.3 as f64, 1e3 * h.2 / (h.3 - 1) as f64); }
        }
        let st = self.st.get_mut().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, tot)) = &st.prof {
            let scale = self.ts_period as f64;
            let mut v: Vec<_> = tot.iter().collect(); v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
            let all: f64 = v.iter().filter(|(k, _)| k.as_str() != "_barrier_gap").map(|x| x.1.0 as f64 * scale).sum();
            eprintln!("vulkan prof (timestampPeriod = {:.2} ns, active kernel sum = {:.2} ms):", self.ts_period, all / 1e6);
            for (n, (ticks, c)) in v {
                let ns = *ticks as f64 * scale;
                eprintln!("prof {n:24} {:9.2} ms {:5.1}% {c:7} calls {:8.2} us", ns / 1e6, ns * 100.0 / all.max(1.0), ns / 1e3 / (*c).max(1) as f64);
            }
        }
        unsafe {
            let _ = self.dev.device_wait_idle();
            self.dev.destroy_buffer(st.staging.0, None);
            self.dev.free_memory(st.staging.1, None);
            self.dev.destroy_buffer(st.err.0, None);
            self.dev.free_memory(st.err.1, None);
            self.dev.destroy_buffer(st.moe_ind.0, None);
            self.dev.free_memory(st.moe_ind.1, None);
            if let Some((qp, ..)) = &st.prof { self.dev.destroy_query_pool(*qp, None) }
            self.dev.destroy_fence(st.fence, None);
            self.dev.destroy_command_pool(st.pool, None);
            self.dev.destroy_command_pool(st.gpool, None);
            self.dev.destroy_command_pool(st.tpool, None);
            self.dev.destroy_semaphore(self.csem, None);
            self.dev.destroy_semaphore(self.tsem, None);
            for &p in st.pipes.values() { self.dev.destroy_pipeline(p, None) }
            self.dev.destroy_pipeline_layout(self.layout, None);
            self.dev.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// NVK can guarantee 32 lanes without allowing an explicit compute subgroup size.
fn supported_subgroup(min: u32, max: u32, default: u32, request: bool) -> bool {
    (request && (min..=max).contains(&32))
        || (min == max && min == default && matches!(default, 32 | 64))
}

/// Why `pd` cannot run the kernels, if it cannot.
fn unusable(instance: &ash::Instance, pd: vk::PhysicalDevice) -> Option<String> {
    let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut p11);
    unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
    let p = p2.properties;
    if p.device_type == vk::PhysicalDeviceType::CPU { return Some("a CPU device".into()); }
    if p.api_version < vk::API_VERSION_1_3 { return Some("Vulkan 1.3 is needed".into()); }
    if !supported_subgroup(sg.min_subgroup_size, sg.max_subgroup_size, p11.subgroup_size,
        sg.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE)) {
        return Some(format!("subgroup size 32 or fixed size 64 is needed (it has {}-{})", sg.min_subgroup_size, sg.max_subgroup_size));
    }
    let ops = vk::SubgroupFeatureFlags::ARITHMETIC | vk::SubgroupFeatureFlags::SHUFFLE;
    if !p11.subgroup_supported_operations.contains(ops) || !p11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE) {
        return Some("subgroup arithmetic and shuffle in compute shaders are needed".into());
    }
    let (mut f11, mut f12, mut f13) = Default::default();
    let mut f = features(&mut f11, &mut f12, &mut f13);
    unsafe { instance.get_physical_device_features2(pd, &mut f) };
    let (int16, int64) = (f.features.shader_int16, f.features.shader_int64);
    let missing: Vec<_> = [
        ("shaderInt16", int16), ("shaderInt64", int64), ("storageBuffer16BitAccess", f11.storage_buffer16_bit_access),
        ("bufferDeviceAddress", f12.buffer_device_address), ("storageBuffer8BitAccess", f12.storage_buffer8_bit_access),
        ("shaderInt8", f12.shader_int8), ("vulkanMemoryModel", f12.vulkan_memory_model),
        ("vulkanMemoryModelDeviceScope", f12.vulkan_memory_model_device_scope),
        ("subgroupSizeControl", f13.subgroup_size_control), ("computeFullSubgroups", f13.compute_full_subgroups),
        ("shaderIntegerDotProduct", f13.shader_integer_dot_product),
    ].into_iter().filter(|f| f.1 == vk::FALSE).map(|f| f.0).collect();
    (!missing.is_empty()).then(|| format!("missing {}", missing.join(", ")))
}

/// `VkPhysicalDeviceShaderFloat8FeaturesEXT` (VK_EXT_shader_float8), newer than the headers of ash 0.38.
#[repr(C)]
#[derive(Clone, Copy)]
struct Float8Features { s_type: vk::StructureType, p_next: *mut std::ffi::c_void, shader_float8: vk::Bool32, shader_float8_cooperative_matrix: vk::Bool32 }
impl Default for Float8Features {
    fn default() -> Self { Float8Features { s_type: vk::StructureType::from_raw(F8_FEATURES), p_next: std::ptr::null_mut(), shader_float8: 0, shader_float8_cooperative_matrix: 0 } }
}
// SAFETY: laid out as the Vulkan struct, which extends VkPhysicalDeviceFeatures2 (and so VkDeviceCreateInfo).
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for Float8Features {}
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT8_FEATURES_EXT`, `VK_COMPONENT_TYPE_FLOAT8_E4M3_EXT` and `_E5M2_EXT`.
const F8_FEATURES: i32 = 1000567000;
const F8_E4M3: i32 = 1000491002;
const F8_E5M2: i32 = 1000491003;

/// Feature chain for querying (all false) or enabling (filled by the caller).
fn features<'a>(f11: &'a mut vk::PhysicalDeviceVulkan11Features<'static>, f12: &'a mut vk::PhysicalDeviceVulkan12Features<'static>,
                f13: &'a mut vk::PhysicalDeviceVulkan13Features<'static>) -> vk::PhysicalDeviceFeatures2<'a> {
    vk::PhysicalDeviceFeatures2::default().push_next(f11).push_next(f12).push_next(f13)
}

/// The first queue family with compute that has graphics too (`gfx`) or has none, else the first with compute.
fn compute_family(q: &[vk::QueueFamilyProperties], gfx: bool) -> Option<usize> {
    let has = |q: &vk::QueueFamilyProperties, f| q.queue_flags.contains(f);
    q.iter().position(|q| has(q, vk::QueueFlags::COMPUTE) && has(q, vk::QueueFlags::GRAPHICS) == gfx)
        .or_else(|| q.iter().position(|q| has(q, vk::QueueFlags::COMPUTE)))
}

impl Vk {
    /// The usable GPU with index `device` (`backend::device_order`). Fails with "Vulkan init" (and the reasons) when there is none.
    pub fn new(device: usize) -> anyhow::Result<Vk> {
        Self::new_with_kv(device, crate::cuda::kv_k_mode(), crate::cuda::kv_v_mode())
    }
    #[cfg(test)]
    fn new_kv(device: usize, kv_k_mode: u32, kv_v_mode: u32) -> anyhow::Result<Vk> {
        Self::new_with_kv(device, kv_k_mode, kv_v_mode)
    }
    fn new_with_kv(device: usize, kv_k_mode: u32, kv_v_mode: u32) -> anyhow::Result<Vk> {
        // TurboQuant K/V modes (4..=6) now fit in <=48 KiB LDS across attn_prefill and are wired in
        // attn_prefill_gather; keep them opt-in (`STRATA_VK_TURBO=1`) until the Qwen3-4B case is verified.
        let ready = |m: u32| m < 4 || m == 7;  // f16, q8, q4, q2 and q5
        ensure!((ready(kv_k_mode) && ready(kv_v_mode)) || std::env::var("STRATA_VK_TURBO").ok().as_deref() == Some("1"),
            "--kv turbo* is opt-in on Vulkan (set STRATA_VK_TURBO=1); use the CUDA backend or --kv q8/q4/q5");
        ensure!(!((kv_k_mode > 0 || kv_v_mode > 0) && crate::cuda::llama_numerics()), "--llama-numerics requires --kv f16 for both keys and values");
        // RADV hides VK_AMD_device_coherent_memory on RDNA4 (RX 9000) unless this driconf option is set, and without
        // it the GPU caches the CPU expert mailbox: MoE combines miss the worker's answer and wait until they give up.
        // Mesa reads the option from the environment when the device is created; other drivers ignore it.
        if std::env::var_os("radv_device_coherent_memory").is_none() { unsafe { std::env::set_var("radv_device_coherent_memory", "true") } }
        let entry = unsafe { ash::Entry::load() }.context("Vulkan init")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }
            .context("Vulkan init")?;
        let mut usable = vec![];
        let mut why = vec![];
        for pd in unsafe { instance.enumerate_physical_devices() }.unwrap_or_default() {
            let p = unsafe { instance.get_physical_device_properties(pd) };
            let name = p.device_name_as_c_str().map_or("?".into(), |s| s.to_string_lossy().into_owned());
            match unusable(&instance, pd) { None => usable.push((pd, name, p.device_type)), Some(w) => why.push(format!("{name}: {w}")) }
        }
        // Discrete GPUs first (stable), so device 0 is the dedicated card, not an integrated GPU that comes first in the driver's list.
        usable.sort_by_key(|u| match u.2 { vk::PhysicalDeviceType::DISCRETE_GPU => 0, vk::PhysicalDeviceType::INTEGRATED_GPU => 1, _ => 2 });
        let usable: Vec<_> = usable.into_iter().map(|u| (u.0, u.1)).collect();
        // `device` counts as CUDA does where CUDA knows the cards, so that an index is the same card on both backends:
        // CUDA puts the fastest card first and Vulkan does not, so device 1 of a run that fell back from CUDA to
        // Vulkan for that device only was the card device 0 already ran on.
        let ids: Vec<_> = usable.iter().map(|u| {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            unsafe { instance.get_physical_device_properties2(u.0, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut id)) };
            id.device_uuid
        }).collect();
        let pick = crate::backend::device_order(&crate::cuda::device_uuids(), &ids).get(device).copied().flatten();
        let Some((pd, name)) = pick.map(|i| usable[i].clone()) else {
            unsafe { instance.destroy_instance(None) };
            return Err(anyhow!("no usable Vulkan device {device} ({} usable; {})", usable.len(), why.join("; "))).context("Vulkan init");
        };
        crate::say!("vulkan device {device}: {name}");
        // ponytail: the instance leaks if device setup below fails; it is a one-time startup error.
        let mut sg = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut sg).push_next(&mut p11).push_next(&mut drv)) };
        let sg_ops = if p11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE) { p11.subgroup_supported_operations } else { vk::SubgroupFeatureFlags::empty() };
        let request_sg = sg.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        let wave64 = sg.min_subgroup_size == 64;
        // A compute-only family (AMD's async compute rings) first: the graphics ring is the desktop's, and a long
        // prefill dispatch there holds the compositor's frames back. STRATA_VK_GFX_QUEUE=1 takes the graphics one, as
        // before. NVIDIA's driver always gets that one: on its compute-only family (550.163.01, GTX 1660 SUPER)
        // vkCmdBeginConditionalRenderingEXT crashes in a command buffer that used conditional rendering before it was
        // reset, and `submit` reuses them all that way.
        let qfp = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let gfx = drv.driver_id == vk::DriverId::NVIDIA_PROPRIETARY || std::env::var_os("STRATA_VK_GFX_QUEUE").is_some();
        let qf = compute_family(&qfp, gfx).context("no compute queue")? as u32;
        crate::detail!("vulkan: queue family {qf} ({:?})", qfp[qf as usize].queue_flags);
        let dexts = unsafe { instance.enumerate_device_extension_properties(pd) }?;
        let has = |n: &std::ffi::CStr| dexts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        let budget = has(ash::ext::memory_budget::NAME);
        let mut exts = if budget { vec![ash::ext::memory_budget::NAME.as_ptr()] } else { vec![] };
        // 16 x 16 x 16 f16 products summed in f32 and 16 x 16 x 32 int8 ones summed in int32, per subgroup: the
        // mma.sync shapes of the CUDA kernels.
        // AMD RDNA has the f16 shape but int8 only as 16 x 16 x 16, so its gemmi runs without them.
        let cm = ash::khr::cooperative_matrix::Instance::new(&entry, &instance);
        let props = if has(ash::khr::cooperative_matrix::NAME) { unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }
            .unwrap_or_default() } else { vec![] };
        let shape = |k, ab, cr| props.iter().any(|c| (c.m_size, c.n_size, c.k_size) == (16, 16, k) && c.scope == vk::ScopeKHR::SUBGROUP
            && c.a_type == ab && c.b_type == ab && c.c_type == cr && c.result_type == cr);
        let fp16 = std::env::var_os("STRATA_VK_NO_FP16").is_none() && {
            let mut f12_q = vk::PhysicalDeviceVulkan12Features::default();
            let mut f_q = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12_q);
            unsafe { instance.get_physical_device_features2(pd, &mut f_q) };
            f12_q.shader_float16 == vk::TRUE
        };
        let coop = fp16 && !wave64 && shape(16, vk::ComponentTypeKHR::FLOAT16, vk::ComponentTypeKHR::FLOAT32)
            && std::env::var_os("STRATA_VK_NO_COOP").is_none() && std::env::var_os("STRATA_VK_NO_FP16").is_none();  // STRATA_VK_NO_COOP: run the kernels for devices without them
        let coop_i8 = if !coop || std::env::var_os("STRATA_VK_NO_COOP_I8").is_some() { 0 }
            else if shape(32, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) { 32 }
            else if shape(16, vk::ComponentTypeKHR::SINT8, vk::ComponentTypeKHR::SINT32) { 16 }
            else { 0 };
        // E4M3 x E5M2 products summed in f32 (VK_EXT_shader_float8, RDNA4 on RADV): the routed experts' GEMMs (`moe_f8`).
        let (e4m3, e5m2) = (vk::ComponentTypeKHR::from_raw(F8_E4M3), vk::ComponentTypeKHR::from_raw(F8_E5M2));
        let mut f8f = Float8Features { s_type: vk::StructureType::from_raw(F8_FEATURES), ..Default::default() };
        let coop_f8 = coop && has(c"VK_EXT_shader_float8") && props.iter().any(|c| (c.m_size, c.n_size, c.k_size) == (16, 16, 16)
            && c.scope == vk::ScopeKHR::SUBGROUP && c.a_type == e4m3 && c.b_type == e5m2 && c.c_type == vk::ComponentTypeKHR::FLOAT32
            && c.result_type == vk::ComponentTypeKHR::FLOAT32) && {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut f8f)) };
            f8f.shader_float8 == vk::TRUE && f8f.shader_float8_cooperative_matrix == vk::TRUE
        };
        // Without int8 cooperative matrices the int8 GEMM (gemmi_dp) sums with dotPacked4x8EXT. A device without a
        // 4 x int8 dot instruction (Vega 10 / gfx900: it came with gfx906) has the driver emulate it. The AMD
        // proprietary driver does that so slowly that its float GEMM is 11x faster there (issue #133: prefill 30 vs
        // 340 tok/s on a Vega 56), so gemm_raw takes gemm_f_dp, as llama.cpp does. RADV keeps gemmi_dp there, as before
        // 1.4.2: since gemm_f_dp became the default, a Vega 64 hangs in long agentic runs (issue #148). STRATA_VK_DP4=0
        // or 1 overrides the choice.
        let mut idp = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut idp)) };
        let dp4 = match std::env::var("STRATA_VK_DP4").ok().as_deref() {
            Some("0") => false,
            Some(_) => true,
            None => idp.integer_dot_product4x8_bit_packed_signed_accelerated != 0 || drv.driver_id == vk::DriverId::MESA_RADV,
        };
        // The tiled fallback needs a 1024-thread workgroup and 32 KB of shared memory (see attn_prefill_tile.comp).
        let dev_props = unsafe { instance.get_physical_device_properties(pd) };
        let limits = dev_props.limits;
        let igpu = dev_props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        let name_up = name.to_ascii_uppercase();
        let rdna2 = dev_props.vendor_id == 0x1002 && !igpu
            && ["RX 6", "W6", "GFX103", "NAVI2", "V620"].iter().any(|k| name_up.contains(k));
        // shaderFloat64: the kernels that use double have FP64-free variants (`SPV_NOFP64`), taken when the device has none
        // (Intel Arc) or with STRATA_VK_NO_FP64 set, to try them on a device that does.
        let fp64 = std::env::var_os("STRATA_VK_NO_FP64").is_none() && {
            let mut f = vk::PhysicalDeviceFeatures2::default();
            unsafe { instance.get_physical_device_features2(pd, &mut f) };
            f.features.shader_float64 == vk::TRUE
        };
        let gfx11 = dev_props.vendor_id == 0x1002 && (igpu || (coop && coop_i8 != 32)
            || ["GFX11", "STRIX", "PHOENIX", "KRACKAN", "NAVI3", "RADEON 8", "RADEON 7", "RX 7"]
                .iter().any(|k| name_up.contains(k)));
        // attn_sel_cm.
        let vote = sg_ops.contains(vk::SubgroupFeatureFlags::VOTE);
        if coop { exts.push(ash::khr::cooperative_matrix::NAME.as_ptr()) }
        if coop_f8 { exts.push(c"VK_EXT_shader_float8".as_ptr()) }
        let mut f8f = Float8Features { s_type: vk::StructureType::from_raw(F8_FEATURES), shader_float8: vk::TRUE, shader_float8_cooperative_matrix: vk::TRUE, ..Default::default() };
        let mut fdc = vk::PhysicalDeviceCoherentMemoryFeaturesAMD::default();
        let amd_coherent = has(ash::amd::device_coherent_memory::NAME) && {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut fdc)) };
            fdc.device_coherent_memory == vk::TRUE
        };
        if amd_coherent { exts.push(ash::amd::device_coherent_memory::NAME.as_ptr()) }
        let amd_plain = !amd_coherent && unsafe { instance.get_physical_device_properties(pd) }.vendor_id == 0x1002;
        let discrete = dev_props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU;
        let explicit_handoff = !amd_coherent && (igpu || (discrete && tune_flag("STRATA_VK_EXPLICIT_HANDOFF", false)));
        let host_mailbox = explicit_handoff && tune_flag("STRATA_VK_HOST_MAILBOX", false);
        if amd_plain && !explicit_handoff { crate::say!("warning: this AMD GPU has no VK_AMD_device_coherent_memory; experts on the CPU will make decode slow (the GPU \
            does not see the CPU worker's answers in time)"); }
        let mut fcr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default();
        let cond = has(ash::ext::conditional_rendering::NAME) && std::env::var_os("STRATA_VK_NO_COND").is_none() && {
            unsafe { instance.get_physical_device_features2(pd, &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut fcr)) };
            fcr.conditional_rendering == vk::TRUE
        };
        if cond { exts.push(ash::ext::conditional_rendering::NAME.as_ptr()) }
        let mut fcr = vk::PhysicalDeviceConditionalRenderingFeaturesEXT::default().conditional_rendering(true);
        let stats = std::env::var_os("STRATA_VK_STATS").is_some() && has(ash::khr::pipeline_executable_properties::NAME);
        if stats { exts.push(ash::khr::pipeline_executable_properties::NAME.as_ptr()) }
        let mut fstats = vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default().pipeline_executable_info(true);
        let mut fcoop = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true)
            .storage_buffer8_bit_access(true).timeline_semaphore(true).shader_int8(true).shader_float16(fp16).vulkan_memory_model(true).vulkan_memory_model_device_scope(true);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true).compute_full_subgroups(true)
            .shader_integer_dot_product(true);
        let mut f = features(&mut f11, &mut f12, &mut f13);
        // Buffers whose memory is bound in portions (`Range`).
        let sparse = qfp[qf as usize].queue_flags.contains(vk::QueueFlags::SPARSE_BINDING) && {
            let mut has = vk::PhysicalDeviceFeatures2::default();
            unsafe { instance.get_physical_device_features2(pd, &mut has) };
            has.features.sparse_binding == vk::TRUE && has.features.sparse_residency_buffer == vk::TRUE
        };
        if sparse { f.features.sparse_binding = vk::TRUE; f.features.sparse_residency_buffer = vk::TRUE; }
        f.features.shader_int16 = vk::TRUE;
        f.features.shader_int64 = vk::TRUE;
        f.features.shader_float64 = if fp64 { vk::TRUE } else { vk::FALSE };
        if coop { f = f.push_next(&mut fcoop) }
        if coop_f8 { f = f.push_next(&mut f8f) }
        if stats { f = f.push_next(&mut fstats) }
        if amd_coherent { f = f.push_next(&mut fdc) }
        if cond { f = f.push_next(&mut fcr) }
        let prio = [1.0];
        let tf = unsafe { instance.get_physical_device_queue_family_properties(pd) }.iter()
            .position(|q| q.queue_flags.contains(vk::QueueFlags::TRANSFER) && !q.queue_flags.intersects(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS))
            .filter(|_| std::env::var_os("STRATA_VK_NO_TQ").is_none()).map(|i| i as u32);
        // STRATA_VK_PRIORITY=low|medium|high: the compute queue's global priority, so a desktop on the same GPU stays
        // smooth (low). Without the driver extension it is ignored with a warning.
        let gp = std::env::var("STRATA_VK_PRIORITY").ok().and_then(|v| match v.as_str() {
            "low" => Some(vk::QueueGlobalPriorityKHR::LOW),
            "medium" => Some(vk::QueueGlobalPriorityKHR::MEDIUM),
            "high" => Some(vk::QueueGlobalPriorityKHR::HIGH),
            _ => { crate::say!("warning: STRATA_VK_PRIORITY={v} is not low, medium or high; ignored"); None }
        });
        let gp_ext = [ash::khr::global_priority::NAME, ash::ext::global_priority::NAME].into_iter().find(|n| has(n));
        if gp.is_some() && gp_ext.is_none() { crate::say!("warning: this driver has no queue priorities; STRATA_VK_PRIORITY ignored"); }
        let gp = gp.filter(|_| gp_ext.is_some());
        let mut gpi = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default().global_priority(gp.unwrap_or(vk::QueueGlobalPriorityKHR::MEDIUM));
        let mut qi: Vec<_> = [qf].into_iter().chain(tf).map(|f| vk::DeviceQueueCreateInfo::default().queue_family_index(f).queue_priorities(&prio)).collect();
        let base_exts = exts.len();
        if let (Some(_), Some(n)) = (gp, gp_ext) { qi[0] = qi[0].push_next(&mut gpi); exts.push(n.as_ptr()); }
        let mut dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi)
            .enabled_extension_names(&exts).push_next(&mut f), None) };
        if gp.is_some() && dev.is_err() {
            // High priority may need privileges (VK_ERROR_NOT_PERMITTED): the default queue then.
            crate::say!("warning: the driver refused STRATA_VK_PRIORITY ({:?}); default priority", dev.as_ref().err().unwrap());
            qi[0] = vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&prio);
            exts.truncate(base_exts);
            dev = unsafe { instance.create_device(pd, &vk::DeviceCreateInfo::default().queue_create_infos(&qi)
                .enabled_extension_names(&exts).push_next(&mut f), None) };
        }
        let dev = dev.with_context(|| format!("create device {name}"))?;
        let queue = unsafe { dev.get_device_queue(qf, 0) };
        let tq = tf.map(|f| unsafe { dev.get_device_queue(f, 0) });
        let tpool = unsafe { dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(tf.unwrap_or(qf)), None) }?;
        let mut sti = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let csem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut sti), None) }?;
        let tsem = unsafe { dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut sti), None) }?;
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        // Workgroup shared memory of a pipeline may not exceed this. Volta has 48 KB: gemmi_dp's KS = 16
        // specialization needs exactly 49152 (the 49168-byte request of the pre-fix gemmi_dp crossed it and lost the
        // device with Xid 13). STRATA_VK_SMEM_LIMIT pretends the device reports another value, so a test can exercise
        // the refusal without a doctored shader.
        let mut smem_limit = unsafe { instance.get_physical_device_properties(pd) }.limits.max_compute_shared_memory_size;
        // The AMD proprietary driver on Windows reports 32768 on RDNA3/4 cards (cooperative matrices) and on GCN (Vega,
        // issue #133), which really have 64 KB (issue #20; vulkaninfo agrees with the driver, Linux RADV reports 65536).
        // No kernel needs more than 49152.
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { instance.get_physical_device_properties2(pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drv)) };
        if drv.driver_id == vk::DriverId::AMD_PROPRIETARY && smem_limit == 32768 { smem_limit = 49152; }
        if let Ok(v) = std::env::var("STRATA_VK_SMEM_LIMIT") { smem_limit = v.parse().context("STRATA_VK_SMEM_LIMIT")?; }
        let dp_tile = !coop && limits.max_compute_work_group_invocations >= 1024 && smem_limit >= 33 << 10
            && std::env::var_os("STRATA_VK_DP_OLD").is_none();
        // Int8-dot QK prefill attention (STRATA_VK_ATTN_DOTK): one family gate, one kernel
        // (`attn_prefill_tile_dot`) whose K-mode algebra (q8/q4/q2/q5) is an early-return path off the KV_MODE
        // spec constant. Q is quantized per query row to int8 and the K cache's own codes feed the hardware 4x8
        // dots losslessly, so only Q adds noise. Opt-in, default off; needs the tiled path, an accelerated signed
        // 4x8 dot, a K mode the kernel reads (1/2/3/7) and a non-turbo V cache (`ready` is the engine's
        // non-turbo predicate). head_dim (128 or 256) is checked per call in attn_prefill_m; f16 and turbo K
        // keep the f16 tile.
        let v_ok = ready(kv_v_mode);
        let dotk_env = std::env::var("STRATA_VK_ATTN_DOTK").ok().as_deref() == Some("1");
        let i8_dot = idp.integer_dot_product4x8_bit_packed_signed_accelerated != 0;
        let dotk_k = matches!(kv_k_mode, 1 | 2 | 3 | 7);
        let attn_dotk = dotk_env && dp_tile && i8_dot && v_ok && dotk_k;
        if dotk_env {
            let msg = if attn_dotk {
                format!("vulkan: prefill attention int8-dot QK on (tiled path, K mode {kv_k_mode}, hardware 4x8 dot); head_dim 128/256 use it")
            } else {
                format!("vulkan: STRATA_VK_ATTN_DOTK=1 but int8-dot QK stays off here (dp_tile={dp_tile}, kv_k_mode={kv_k_mode} needs 1/2/3/7 for q8/q4/q2/q5, 4x8 dot accelerated={i8_dot}, non-turbo V={v_ok})")
            };
            crate::term::say(&msg);
        }
        let pool_info = vk::CommandPoolCreateInfo::default().queue_family_index(qf);
        let pool = unsafe { dev.create_command_pool(&pool_info, None) }?;
        let gpool = unsafe { dev.create_command_pool(&pool_info, None) }?;
        let fence = unsafe { dev.create_fence(&vk::FenceCreateInfo::default(), None) }?;
        let pc = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
        let layout = unsafe { dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&pc), None) }?;
        let st = State { pool, spare: vec![], used: vec![], queued: vec![], cur: None, cond: None, no_cond: false, gemmi_r: false, need_cond: false, stalled: false, busy: false, gpool, graphs: HashMap::new(), rec: None, batch: false, batch_xq_used: false, #[cfg(test)] batch_xq_prebarriers: 0, shared: false, batch_q8_1: BatchQ8_1State::default(), #[cfg(test)] quant_q8_1_dispatches: 0, #[cfg(test)] quant_q8_dispatches: 0, #[cfg(test)] gemm_q8_cache_hits: 0, #[cfg(test)] gemm_f_fallbacks: 0, beside: false, tpool, tcur: None,
            tspare: vec![], tused: vec![], tbytes: 0, tstart: 0, tring: Default::default(), cstaged: false, cval: 0, tval: 0, bwait: 0, twait: 0, tlag: 0, cwait: 0, copy_bwait: 0,
            pipes: HashMap::new(), fence, staging: Default::default(), map: 0, staged: 0, ops: 0, copied: (0, 0), bufs: BTreeMap::new(), hosts: BTreeMap::new(), err: Default::default(), moe_ind: Default::default(),
            prof: if std::env::var_os("STRATA_VK_PROF").is_some() { Some((unsafe { dev.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(65536), None) }?, vec![], HashMap::new())) } else { None }, step_pos: None };
        let cr = cond.then(|| ash::ext::conditional_rendering::Device::new(&instance, &dev));
        let ts_period = limits.timestamp_period;
        let rcp_d = dev_props.vendor_id == 0x1002;
        let vendor_id = dev_props.vendor_id;
        let intel = vendor_id == 0x8086;
        let intel_win_prop = intel && drv.driver_id == vk::DriverId::INTEL_PROPRIETARY_WINDOWS;
        let fuse_down = !intel;
        let fast_sum = intel && !crate::cuda::llama_numerics() && std::env::var("STRATA_VK_FAST_SUM").as_deref() == Ok("1");
        let gemv_wgs = if intel { 128 } else { 0 };
        let mm = tune_flag("STRATA_VK_MM", intel) && limits.max_compute_work_group_invocations >= 512;
        let f16_acc = fp16 && !crate::cuda::llama_numerics() && std::env::var("STRATA_VK_F16_ACC").as_deref() == Ok("1");
        let has_sg = |n: u32| (sg.min_subgroup_size..=sg.max_subgroup_size).contains(&n);
        let mm_sg = if intel && sg.min_subgroup_size <= 8 { 8 } else { 32 };  // Intel: the smallest size, as llama.cpp
        let delta_sg = if intel && has_sg(16) { 16 } else { 32 };  // Intel Xe spills at SIMD32 (as llama.cpp's gated delta net scan notes)
        let delta_nc = if intel || rdna2 { 2 } else { 4 };  // Intel: 128 GRF per lane at SIMD32
        // Vega (wave64) on AMD's proprietary driver produced NaN in grouped decode attention (attn_decode_gqa);
        // RDNA2+ wave32 is clean, so only wave64 off-RADV stays pinned to one-head-per-block unless overridden.
        let gqa1 = rcp_d && wave64 && drv.driver_id != vk::DriverId::MESA_RADV && std::env::var_os("STRATA_ATT_GQA_MIN").is_none();
        let moe_rpw_num = std::env::var("STRATA_VK_MOE_RPW_NUM").ok().and_then(|v| v.parse().ok()).unwrap_or(8192);

        let drm = if cfg!(target_os = "linux") && dev_props.vendor_id == 0x1002 && dev_props.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
            drm_device(dev_props.vendor_id, dev_props.device_id, std::path::Path::new("/sys/class/drm"))
        } else { None };
        let inner = Inner { timeline: Arc::new(()), _entry: entry, instance, pd, dev, queue, tq, qfs: [qf, tf.unwrap_or(qf)], csem, tsem, mem, budget, drm, freed: Default::default(), sparse, margin: Default::default(), overcommit: Mutex::new((None, 0)), igpu, rdna2, intel, vendor_id, intel_win_prop, gfx11, fast_sum, fuse_down, wave64, request_sg, rcp_d, delta_nc, mm, mm_sg, delta_sg, gemv_wgs, moe_rpw_num, fp64, fp16, f16_acc, gqa1, coop, vote, dp_tile, attn_dotk, dotk_logged: Default::default(), attn_rates: Default::default(), coop_i8, coop_f8, dp4, explicit_handoff, host_mailbox, amd_coherent, amd_plain, cr, llama: crate::cuda::llama_numerics() as u32, kv_k_mode, kv_v_mode, smem_limit, ts_period, stats, layout, st: Mutex::new(st) };
        let staging = inner.buffer(STAGING, HOST)?;
        let map = unsafe { inner.dev.map_memory(staging.1, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) };
        let mut st = inner.st();
        st.staging = (staging.0, staging.1);
        st.map = map? as usize;
        // In mailbox memory: the GPU must see the host's give-up word (err[2]) at once, as it sees the worker's answers.
        let (b, m, _) = inner.buffer(12, if inner.amd_coherent { BAR_AMD } else { BAR })?;
        let p = unsafe { inner.dev.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?;
        unsafe { (p as *mut [u32; 3]).write_volatile([0, 0, 0]) };
        st.err = (b, m, p as usize, unsafe { inner.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b)) });
        let (ib, im, _) = inner.buffer(512, DEVICE)?;
        st.moe_ind = (ib, im, unsafe { inner.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(ib)) });
        drop(st);
        let mut v = Vk(
            Arc::new(inner),
            Buf::new(0, 0, ()),
            Buf::new(0, 0, ()),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Default::default(),
            false,
        );
        v.1 = v.buf(XQ, DEVICE)?.0;
        v.4.lock().unwrap().0 = v.alloc(1 << 20)?;
        let t = iq_tables().0;
        v.2 = v.alloc(t.len())?;
        v.htod(&t, &v.2, 0)?;
        // A driver that refuses the test keeps gemmi_16.
        let gemmi_r = v.0.coop_i8 == 16 && v.layout_test().unwrap_or(false);
        v.0.st().gemmi_r = gemmi_r;
        if v.0.cr.is_some() && !v.cond_test()? {
            v.0.st().no_cond = true;
            crate::say!("note: Vulkan conditional rendering failed its self-test; a CPU expert worker that is slow on \
                a layer will be an error");
        }
        // One line with what the device has, so a pasted bug report shows it.
        let mut drv = vk::PhysicalDeviceDriverProperties::default();
        unsafe { v.0.instance.get_physical_device_properties2(v.0.pd, &mut vk::PhysicalDeviceProperties2::default().push_next(&mut drv)) };
        let s = |c: &[std::ffi::c_char]| unsafe { std::ffi::CStr::from_ptr(c.as_ptr()) }.to_string_lossy().into_owned();
        let yn = |b: bool| if b { "yes" } else { "no" };
        let amd = if v.0.amd_plain || v.0.amd_coherent { format!(", device-coherent memory {}", yn(v.0.amd_coherent)) } else { String::new() };
        let i8_s = match v.0.coop_i8 { 32 => "yes (16x16x32)", 16 => "yes (16x16x16)", _ => "no" };
        let igpu_s = if v.0.igpu { ", iGPU unified" } else { "" };
        crate::detail!("vulkan: {name} ({} {}){amd}{igpu_s}, shaderFloat16 {}, shaderFloat64 {}, cooperative matrix f16 {} int8 {i8_s} e4m3 x e5m2 {}, int8 dot product {}, conditional rendering {}, maxComputeSharedMemorySize {}",
            s(&drv.driver_name), s(&drv.driver_info), yn(v.0.fp16), yn(v.0.fp64), yn(v.0.coop), yn(v.0.coop_f8), yn(v.0.dp4), yn(v.0.cr.is_some() && !v.0.st().no_cond), v.0.smem_limit);
        if !v.0.coop { crate::detail!("vulkan: prefill attention: {} (no cooperative matrices)", if v.0.dp_tile { "tiled" } else { "per-query" }); }
        Ok(v)
    }

    /// Whether the large int8 prompt GEMMs run as `gemmi_r` (tile lists as `gemmi_rt`) on this device, not as `gemmi_16`.
    pub fn gemmi_r(&self) -> bool { self.0.st().gemmi_r }

    /// The kernels that have a pipeline on this device, sorted: those launched so far, and those `preflight` made.
    pub fn kernels(&self) -> Vec<&'static str> {
        let mut k: Vec<_> = self.0.st().pipes.keys().map(|p| p.0).collect();
        k.sort_unstable();
        k.dedup();
        k
    }

    /// Whether the elements of 16 x 16 cooperative matrices are where `gemmi_r` expects them (the driver decides that).
    fn layout_test(&self) -> anyhow::Result<bool> {
        let (b, p) = self.buf(4, HOST)?;
        unsafe { p.cast::<u32>().write_volatile(0) };
        self.run("coop_layout", &[], [1, 1, 1], &[&b.addr()])?;
        self.sync()?;
        Ok(unsafe { p.cast::<u32>().read_volatile() } == 1)
    }

    /// Whether conditional rendering skips dispatches after a nonzero error word and runs them after a zero one.
    fn cond_test(&self) -> anyhow::Result<bool> {
        let (mk, p) = self.buf(16, HOST)?;
        let p = p.cast::<f32>();
        unsafe { p.write_volatile(1.0) };
        let (one, err) = (mk.addr(), self.0.st().err.3);
        self.add(err, one, 1)?;  // err = bits of 1.0, nonzero
        self.0.skip_rest(&mut self.0.st())?;
        self.add(one + 4, one, 1)?;
        self.sync()?;
        let stalled = self.stalled();
        let skipped = unsafe { p.add(1).read_volatile() } == 0.0 && stalled;
        self.0.skip_rest(&mut self.0.st())?;
        self.add(one + 8, one, 1)?;
        self.sync()?;
        Ok(skipped && unsafe { p.add(2).read_volatile() } == 1.0 && !self.stalled())
    }
}

// Adapted from Andrey Svininykh's #472 (6354065e).
// Only submitted signals are safe to wait on during recovery.
fn submit_signal(value: &mut u64, submit: impl FnOnce(u64) -> Result<(), vk::Result>) -> Result<(), vk::Result> {
    let next = value.checked_add(1).ok_or(vk::Result::ERROR_TOO_MANY_OBJECTS)?;
    submit(next)?;
    *value = next;
    Ok(())
}

#[test]
fn failed_submit_preserves_last_waitable_signal() {
    let mut value = 7;
    let result = submit_signal(&mut value, |signal| {
        assert_eq!(signal, 8);
        Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)
    });
    assert!(result.is_err());
    assert_eq!(value, 7);
    submit_signal(&mut value, |signal| { assert_eq!(signal, 8); Ok(()) }).unwrap();
    assert_eq!(value, 8);
}

fn check_readback(graph: bool, batch: bool, beside: bool, pending: bool) -> anyhow::Result<()> {
    ensure!(!graph && !batch && !beside, "host readback inside a graph, batch or beside operation");
    ensure!(pending, "host readback requires pending compute work");
    Ok(())
}

impl Inner {
    fn st(&self) -> MutexGuard<'_, State> { self.st.lock().unwrap_or_else(|e| e.into_inner()) }

    /// What every buffer may be used for.
    fn usage(&self) -> vk::BufferUsageFlags {
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | if self.cr.is_some() { vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT } else { vk::BufferUsageFlags::empty() }
    }

    /// The free bytes of a discrete card now: the kernel's counters where the card matches one in sysfs (`drm_free`),
    /// else the budget of its device-local heaps less their usage.
    fn free_now(&self) -> usize {
        self.drm.as_deref().and_then(drm_free).unwrap_or_else(|| self.budget_free(&device_local_heaps(&self.mem)))
    }

    /// The `VK_EXT_memory_budget` budget of `heaps` less their usage.
    fn budget_free(&self, heaps: &[usize]) -> usize {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pd, &mut p) };
        let _ = p;
        heaps.iter().map(|&h| b.heap_budget[h].saturating_sub(b.heap_usage[h]) as usize).fold(0usize, usize::saturating_add)
    }

    /// A buffer usable by kernels (device address) and copies, of at least `bytes`, in the first memory of `wants`
    /// (`DEVICE`, `HOST` or `BAR`) there is. Returns `(buffer, memory, selected_heap_index)`.
    fn buffer(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags]) -> anyhow::Result<(vk::Buffer, vk::DeviceMemory, usize)> {
        let size = buffer_size(bytes);
        let mut bi = vk::BufferCreateInfo::default().size(size).usage(self.usage());
        if self.tq.is_some() { bi = bi.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.qfs); }
        let buf = unsafe { self.dev.create_buffer(&bi, None) }?;
        let req = unsafe { self.dev.get_buffer_memory_requirements(buf) };
        // Memory the GPU does not cache (AMD flags 0xc0) only when asked for: it would be slow for anything else.
        let ok = |f: vk::MemoryPropertyFlags, want| mem_type_ok(f, want, self.igpu);
        // On an iGPU, device-local and GTT heaps live in the same LPDDR: fall back to HOST if DEVICE heap is full.
        let candidates: Vec<vk::MemoryPropertyFlags> = if wants == DEVICE && self.igpu {
            wants.iter().chain(HOST.iter()).copied().collect()
        } else {
            wants.to_vec()
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut last_err = anyhow::anyhow!("no matching memory type for {bytes} bytes");
        let mut mem_ok = None;
        let mut ty = 0;
        'outer: for want in candidates {
            for i in 0..self.mem.memory_type_count {
                if req.memory_type_bits & (1 << i) != 0 && ok(self.mem.memory_types[i as usize].property_flags, want) {
                    match unsafe {
                        self.dev.allocate_memory(
                            &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(i).push_next(&mut flags),
                            None,
                        )
                    } {
                        Ok(m) => { (mem_ok, ty) = (Some(m), i); break 'outer; }
                        Err(e) => last_err = anyhow::Error::from(e).context(format!("allocate {bytes} bytes")),
                    }
                }
            }
        }
        let mem = match mem_ok { Some(m) => m, None => { unsafe { self.dev.destroy_buffer(buf, None) }; return Err(last_err); } };
        unsafe { self.dev.bind_buffer_memory(buf, mem, 0) }?;
        let h = self.mem.memory_types[ty as usize].heap_index as usize;
        if self.budget && !self.igpu && req.size >= 1 << 20 && self.mem.memory_heaps[h].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            self.check_budget(h, req.size);
        }
        Ok((buf, mem, h))
    }

    /// A warning when an allocation of `bytes` has left device-local heap `h` short, and again each time the shortfall
    /// has grown by a further 256 MiB: the kernel driver then keeps buffers in system memory, where the kernels read
    /// them over PCIe. Short is what the amdgpu kernel driver counts as this process's VRAM buffers held elsewhere
    /// (`evicted_vram`). Without that count it is this process's usage past the `VK_EXT_memory_budget` budget, or on RADV, as
    /// its budget grows by what the kernel moved out (it is the usage plus what the kernel has free), the heap less
    /// the budget fallen below what other processes held at the first check: other processes that take more VRAM
    /// after it hide a shortfall of that size, and ones that free VRAM after it show one that is not there.
    fn check_budget(&self, h: usize, bytes: u64) {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.instance.get_physical_device_memory_properties2(self.pd, &mut p) };
        let _ = p;
        let (used, budget, heap) = (b.heap_usage[h], b.heap_budget[h], self.mem.memory_heaps[h].size);
        let mut oc = self.overcommit.lock().unwrap_or_else(|e| e.into_inner());
        let others = *oc.0.get_or_insert(heap.saturating_sub(budget));
        let short = evicted_vram().unwrap_or_else(|| {
            let radv = unsafe { self.instance.get_physical_device_properties(self.pd) }.device_name_as_c_str().is_ok_and(|n| n.to_string_lossy().contains("RADV"));
            used.saturating_sub(budget).max(if radv { others.saturating_sub(heap.saturating_sub(budget)) } else { 0 })
        });
        if short >= (128 << 20).max(oc.1 + (256 << 20) * (oc.1 > 0) as u64) {
            oc.1 = short;
            crate::say!("warning: VRAM overcommitted by about {} MiB (this process {} MiB, others {} MiB, heap {} MiB, after allocating {} MiB); \
                the driver keeps buffers in system memory: lower STRATA_DS_GPU_EXPERTS or the chunk size", short >> 20, used >> 20, others >> 20, heap >> 20, bytes >> 20);
        }
    }

    /// Where ops record: the graph being recorded, else the open command buffer.
    fn cb(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        match st.rec { Some(c) => Ok(c), None => self.open_cb(st) }
    }

    /// The open command buffer, begun if needed.
    fn open_cb(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        st.ops += 1;
        if let Some(c) = st.cur { return Ok(c); }
        let c = match st.spare.pop() { Some(c) => c, None => unsafe { self.dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(st.pool).command_buffer_count(1)) }?[0] };
        unsafe { self.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }?;
        st.cur = Some(c);
        if st.need_cond { self.cond_on(st, c); }
        Ok(c)
    }

    /// Compute-only barrier (`COMPUTE_SHADER` -> `COMPUTE_SHADER`) to finish earlier GEMV reads of shared `Vk.1`
    /// scratch before a subsequent batched `quant_xq` overwrites it (reused from upstream #701).
    fn barrier_compute(&self, cb: vk::CommandBuffer) {
        let m = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        unsafe {
            self.dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[m],
                &[],
                &[],
            );
        }
    }

    /// Orders everything recorded so far before what follows (`HOST`: also before host reads).
    fn barrier(&self, cb: vk::CommandBuffer, host: bool) {
        let all = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER;
        let (dst, dst_access) = if host { (vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_READ) } else {
            (all, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)
        };
        let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(dst_access);
        unsafe { self.dev.cmd_pipeline_barrier(cb, all, dst, vk::DependencyFlags::empty(), &[m], &[], &[]) }
    }

    /// Compute-only barrier (`COMPUTE_SHADER` -> `COMPUTE_SHADER`) to finish earlier GEMV reads of shared `Vk.1`
    /// scratch before a subsequent batched `quant_xq` overwrites it.
    fn barrier_compute(&self, cb: vk::CommandBuffer) {
        let m = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        unsafe {
            self.dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[m],
                &[],
                &[],
            );
        }
    }

    /// Orders shader writes before a subsequent indirect compute dispatch (`DRAW_INDIRECT` + `COMPUTE_SHADER`).
    fn barrier_indirect(&self, cb: vk::CommandBuffer) {
        let m = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        unsafe {
            self.dev.cmd_pipeline_barrier(
                cb,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[m], &[], &[],
            );
        }
    }

    /// After a MoE combine that may give up waiting for the CPU worker: the dispatches `cb` records next run only
    /// while the error word is 0, so nothing after a combine that gave up runs until the host has seen it (no-op
    /// without conditional rendering). Every compute command buffer starts this way too, for the submissions after.
    fn skip_rest(&self, st: &mut State) -> anyhow::Result<()> {
        st.need_cond = true;
        let cb = self.cb(st)?;
        self.end_cond(st, cb);
        self.cond_on(st, cb);
        Ok(())
    }

    fn cond_on(&self, st: &mut State, cb: vk::CommandBuffer) {
        let Some(cr) = self.cr.as_ref().filter(|_| !st.no_cond) else { return };
        let m = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::CONDITIONAL_RENDERING_READ_EXT);
        unsafe {
            self.dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::CONDITIONAL_RENDERING_EXT,
                vk::DependencyFlags::empty(), &[m], &[], &[]);
            (cr.fp().cmd_begin_conditional_rendering_ext)(cb, &vk::ConditionalRenderingBeginInfoEXT::default().buffer(st.err.0)
                .flags(vk::ConditionalRenderingFlagsEXT::INVERTED));
        }
        st.cond = Some(cb);
    }

    /// End conditional rendering in `cb` if it is on there (before ending `cb`).
    fn end_cond(&self, st: &mut State, cb: vk::CommandBuffer) {
        if st.cond == Some(cb) {
            unsafe { (self.cr.as_ref().unwrap().fp().cmd_end_conditional_rendering_ext)(cb) };
            st.cond = None;
        }
    }

    /// Close `st.cur` if open and append it (plus `graph` if given) to `st.queued` in order.
    fn enqueue_cb(&self, st: &mut State, graph: Option<vk::CommandBuffer>) -> anyhow::Result<()> {
        if let Some(c) = st.cur.take() {
            st.copied.1 = 0;
            self.end_cond(st, c);
            unsafe { self.dev.end_command_buffer(c) }?;
            st.used.push(c);
            st.queued.push(c);
        }
        st.queued.extend(graph);
        Ok(())
    }

    /// Wait on the compute timeline semaphore without locking `State` (Vulkan `vkWaitSemaphores` is thread-safe).
    fn wait_signal(&self, signal: HostSignal) -> anyhow::Result<()> {
        ensure!(Arc::ptr_eq(&signal.timeline, &self.timeline), "host signal belongs to another timeline");
        let val = signal.value();
        unsafe {
            self.dev.wait_semaphores(
                &vk::SemaphoreWaitInfo::default().semaphores(&[self.csem]).values(&[val]),
                u64::MAX,
            )?;
        }
        Ok(())
    }

    /// Submit the open command buffer, then `graph`; with `wait`, wait for all submitted work.
    fn submit(&self, st: &mut State, graph: Option<vk::CommandBuffer>, wait: bool) -> anyhow::Result<()> {
        self.enqueue_cb(st, graph)?;
        let cbs = std::mem::take(&mut st.queued);
        if cbs.is_empty() && !(wait && st.busy) { return Ok(()); }
        let fence = if wait { st.fence } else { vk::Fence::null() };
        let t_sub = std::time::Instant::now();
        submit_signal(&mut st.cval, |signal| {
            let (wv, sv, ws, ss, wst) = ([st.twait], [signal], [self.tsem], [self.csem], [vk::PipelineStageFlags::ALL_COMMANDS]);
            let n = (st.twait > 0) as usize;
            let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv[..n]).signal_semaphore_values(&sv);
            let si = vk::SubmitInfo::default().command_buffers(&cbs).wait_semaphores(&ws[..n]).wait_dst_stage_mask(&wst[..n])
                .signal_semaphores(&ss).push_next(&mut tl);
            unsafe { self.dev.queue_submit(self.queue, &[si], fence) }
        })?;
        st.twait = 0;
        st.busy = true;
        if wait {
            // A fence also covers every earlier submission on the queue; the transfer queue's copies are waited too.
            // A MoE combine waiting for the CPU worker gives up after SPINS polls, but a poll can be slow enough (RADV)
            // for that to outlast the driver's job timeout (amdgpu: 10 s, then the device is lost). So after GIVE_UP
            // the host raises err[2] and a waiting combine gives up within 256 polls. Without conditional rendering
            // giving up is an error, so only near the timeout.
            let e = st.err.2 as *mut u32;
            let give_up = if self.cr.is_some() && !st.no_cond { GIVE_UP } else { 8 * GIVE_UP };
            let t0 = std::time::Instant::now();
            // A short round trip (a matvec of one token) ends before a sleeping thread would wake: poll first.
            while t0.elapsed() < SPIN && !unsafe { self.dev.get_fence_status(st.fence) }? { std::hint::spin_loop(); }
            loop {
                match unsafe { self.dev.wait_for_fences(&[st.fence], true, 20_000_000) } {
                    Err(vk::Result::TIMEOUT) => if t0.elapsed() >= give_up && !e.is_null() { unsafe { e.add(2).write_volatile(1) } },
                    r => break r?,
                }
            }
            if !e.is_null() { unsafe { e.add(2).write_volatile(0) } }
            if std::env::var_os("STRATA_VK_HOSTTIME").is_some() {
                let now = std::time::Instant::now();
                let waited = now.duration_since(t_sub).as_secs_f64();
                let mut h = HOSTTIME.lock().unwrap();
                if waited > 0.005 {
                    if let Some(prev) = h.0 { h.2 += t_sub.duration_since(prev).as_secs_f64(); }
                    h.1 += waited; h.3 += 1;
                }
                h.0 = Some(now);
            }
            unsafe {
                self.dev.reset_fences(&[st.fence])?;
                self.dev.reset_command_pool(st.pool, vk::CommandPoolResetFlags::empty())?;
                if st.tval > 0 {
                    self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.tsem]).values(&[st.tval]), u64::MAX)?;
                    self.dev.reset_command_pool(st.tpool, vk::CommandPoolResetFlags::empty())?;
                    let t = std::mem::take(&mut st.tused);
                    st.tspare.extend(t);
                }
                st.tring.clear();
                st.cstaged = false;
                st.cwait = 0;
                st.copy_bwait = 0;
            }
            if let Some((qp, names, tot)) = &mut st.prof { if !names.is_empty() {
                let mut t = vec![0u64; 2 * names.len()];
                unsafe { self.dev.get_query_pool_results(*qp, 0, &mut t, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }?;
                // STRATA_VK_TRACE=file: every dispatch of this flush in order (flush, index, label, microseconds, gap before it).
                if let Some(path) = std::env::var_os("STRATA_VK_TRACE") {
                    use std::io::Write;
                    static FLUSH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    let f = FLUSH.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if let Ok(mut o) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
                        let us = |ticks: u64| ticks as f64 * self.ts_period as f64 / 1000.0;
                        // One line per flush: host wall clock (microseconds) when the results were read, and the GPU span of the flush.
                        let wall = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros());
                        let _ = writeln!(o, "#flush\t{f}\t{wall}\t{:.2}\t{}", us(flush_span(&t, names.len())), names.len());
                        for (i, n) in names.iter().enumerate() {
                            let gap = if i > 0 { t[2 * i].saturating_sub(t[2 * i - 1]) } else { 0 };
                            let _ = writeln!(o, "{f}\t{i}\t{n}\t{:.2}\t{:.2}", us(t[2 * i + 1].saturating_sub(t[2 * i])), us(gap));
                        }
                    }
                }
                for (i, n) in names.drain(..).enumerate() {
                    let e = tot.entry(n).or_default();
                    e.0 += t[2 * i + 1].saturating_sub(t[2 * i]);
                    e.1 += 1;
                    if i > 0 && t[2 * i] >= t[2 * i - 1] {
                        let g = tot.entry("_barrier_gap".to_string()).or_default();
                        g.0 += t[2 * i] - t[2 * i - 1];
                        g.1 += 1;
                    }
                }
            } }
            let used = std::mem::take(&mut st.used);
            st.spare.extend(used);
            st.busy = false;
            st.need_cond = false;
            st.staged = 0;
            if !e.is_null() { unsafe { e.add(1).write_volatile(0) }; }
            if !e.is_null() && unsafe { e.read_volatile() } != 0 {
                // The word stays up until the caller has asked (`Backend::stalled`): what it queues before that, after a wait in
                // the middle of its forward, is skipped too.
                if self.cr.is_some() && !st.no_cond { (st.stalled, st.need_cond) = (true, true); return Ok(()); }
                unsafe { e.write_volatile(0) };
                anyhow::ensure!(!self.amd_plain, "moe_combine: the CPU expert worker did not answer in time. This AMD GPU \
                    has no VK_AMD_device_coherent_memory, which the CPU expert path needs; RADV hides it on RDNA4 \
                    (RX 9000) unless you set radv_device_coherent_memory=true in the environment");
                // Without conditional rendering the rest of the submission would run on a half-done layer.
                anyhow::bail!("moe_combine: the CPU expert worker did not answer in time, and without Vulkan conditional \
                    rendering the forward cannot resume");
            }
        }
        Ok(())
    }

    /// Submit and wait for everything queued.
    fn flush(&self, st: &mut State) -> anyhow::Result<()> {
        ensure!(st.rec.is_none(), "a host copy or sync while recording a graph");
        st.batch_q8_1.clear();
        self.tsubmit(st)?;
        self.submit(st, None, true)
    }

    /// Submit the open transfer command buffer, after compute submit `bwait`.
    fn tsubmit(&self, st: &mut State) -> anyhow::Result<()> {
        let (Some(c), Some(q)) = (st.tcur.take(), self.tq) else { return Ok(()) };
        unsafe { self.dev.end_command_buffer(c) }?;
        st.tused.push(c);
        let (a, b) = (st.tstart, st.staged);
        st.tbytes = 0;
        submit_signal(&mut st.tval, |signal| {
            let (wv, sv, ws, ss, wst) = ([st.bwait], [signal], [self.csem], [self.tsem], [vk::PipelineStageFlags::TRANSFER]);
            let nw = (st.bwait > 0) as usize;
            let mut tl = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&wv[..nw]).signal_semaphore_values(&sv);
            let cs = [c];
            let si = vk::SubmitInfo::default().command_buffers(&cs).wait_semaphores(&ws[..nw]).wait_dst_stage_mask(&wst[..nw])
                .signal_semaphores(&ss).push_next(&mut tl);
            unsafe { self.dev.queue_submit(q, &[si], vk::Fence::null()) }
        })?;
        st.tring.push_back((a, b, st.tval));
        st.busy = true;
        Ok(())
    }

    /// Wait for the transfer submits that read `staging` bytes `at .. at + n`.
    fn ring_wait(&self, st: &mut State, at: usize, n: usize) -> anyhow::Result<()> {
        if let Some(v) = st.tring.iter().filter(|r| r.0 < at + n && at < r.1).map(|r| r.2).max() {
            unsafe { self.dev.wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[self.tsem]).values(&[v]), u64::MAX) }?;
            st.tring.retain(|r| r.2 > v);
        }
        Ok(())
    }

    /// The open transfer command buffer, begun if needed.
    fn topen(&self, st: &mut State) -> anyhow::Result<vk::CommandBuffer> {
        if let Some(c) = st.tcur { return Ok(c); }
        st.tstart = st.staged;
        let c = match st.tspare.pop() { Some(c) => c, None => unsafe { self.dev.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default().command_pool(st.tpool).command_buffer_count(1)) }?[0] };
        unsafe { self.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)) }?;
        st.tcur = Some(c);
        Ok(c)
    }

    /// The pipeline of kernel `name` with specialization constants `spec` (ids 0, 1, ...), created on first use.
    fn pipeline(&self, st: &mut State, name: &'static str, spec: &[u32]) -> anyhow::Result<vk::Pipeline> {
        if let Some(&p) = st.pipes.get(&(name, spec.to_vec())) { return Ok(p); }
        ensure!(self.fp16 || !requires_fp16(name), "Vulkan kernel {name} requires shaderFloat16");
        let code: &[u8] = (if self.fp16 { None } else { SPV_NOFP16.iter().find(|s| s.0 == name) })
            .or_else(|| if self.fp64 { None } else { SPV_NOFP64.iter().find(|s| s.0 == name) })
            .or_else(|| SPV.iter().find(|s| s.0 == name)).with_context(|| format!("no Vulkan kernel {name}"))?.1;
        // One choke point for Workgroup shared memory: the driver creates such a pipeline and faults at dispatch.
        spv_smem::check_shared_memory(name, spec, self.kv_k_mode, self.kv_v_mode, self.smem_limit)?;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code))?;
        let m = unsafe { self.dev.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }?;
        let n = spec.len() as u32;
        let entries: Vec<_> = (0..n).map(|i| vk::SpecializationMapEntry::default().constant_id(i).offset(4 * i).size(4))
            .chain([vk::SpecializationMapEntry::default().constant_id(15).offset(4 * n).size(4),
                    vk::SpecializationMapEntry::default().constant_id(16).offset(4 * n + 4).size(4),
                    vk::SpecializationMapEntry::default().constant_id(14).offset(4 * n + 8).size(4),
                    vk::SpecializationMapEntry::default().constant_id(13).offset(4 * n + 12).size(4),
                    vk::SpecializationMapEntry::default().constant_id(17).offset(4 * n + 16).size(4)]).collect();
        let data: Vec<u8> = spec.iter().chain([&self.kv_k_mode, &self.kv_v_mode, &(self.wave64 as u32), &(self.rcp_d as u32), &(self.fast_sum as u32)]).flat_map(|v| v.to_le_bytes()).collect();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(&data);
        let sgs = if name == "deltanet" && spec.len() > 3 { spec[3] } else if name == "gemmi_mm" || name == "gemm_f_mm" || name == "gemm_f_mm_f16" { self.mm_sg } else { 32 };
        let mut sub = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(sgs);
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(m).name(c"main").specialization_info(&si);
        let stage = if self.wave64 { stage } else {
            let stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            if self.request_sg { stage.push_next(&mut sub) } else { stage }
        };
        let r = unsafe { self.dev.create_compute_pipelines(vk::PipelineCache::null(),
            &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(self.layout)
                .flags(if self.stats { vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR } else { vk::PipelineCreateFlags::empty() })], None) };
        unsafe { self.dev.destroy_shader_module(m, None) };
        let p = r.map_err(|e| e.1).with_context(|| format!("create pipeline {name}"))?[0];
        if self.stats {
            let pe = ash::khr::pipeline_executable_properties::Device::new(&self.instance, &self.dev);
            let s = unsafe { pe.get_pipeline_executable_statistics(&vk::PipelineExecutableInfoKHR::default().pipeline(p)) }?;
            let v = s.iter().map(|s| format!("{} {}", s.name_as_c_str().map_or("?".into(), |n| n.to_string_lossy()), unsafe {
                match s.format { vk::PipelineExecutableStatisticFormatKHR::INT64 => s.value.i64.to_string(),
                    vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => s.value.f64.to_string(), _ => s.value.u64.to_string() } }));
            eprintln!("vk stats {name} {spec:?}: {}", v.collect::<Vec<_>>().join(", "));
        }
        st.pipes.insert((name, spec.to_vec()), p);
        Ok(p)
    }
}

impl Vk {
    /// `step[0]` on the host, cached until a host copy writes that step buffer. Prefill reads it once per chunk to
    /// choose how much attention work one submit may hold.
    fn step_pos(&self, step: u64) -> anyhow::Result<usize> {
        let st = self.0.st();
        if let Some((a, p)) = st.step_pos { if a == step { return Ok(p); } }
        drop(st);
        let mut b = [0u8; 4];
        self.dtoh(&Buf::new(step, 4, ()), 0, &mut b)?;
        let p = i32::from_le_bytes(b).max(0) as usize;
        self.0.st().step_pos = Some((step, p));
        Ok(p)
    }
}

/// A push constant argument: pointers are u64, the rest 32-bit, each at its natural alignment (std430).
trait Arg { fn put(&self, v: &mut Vec<u8>); }
impl Arg for u64 { fn put(&self, v: &mut Vec<u8>) { v.resize(v.len().next_multiple_of(8), 0); v.extend(self.to_le_bytes()) } }
impl Arg for f64 { fn put(&self, v: &mut Vec<u8>) { v.resize(v.len().next_multiple_of(8), 0); v.extend(self.to_le_bytes()) } }
/// The RoPE frequency step `ts`: the f64 the kernels read as `double ts`, or, for the FP64-free variants (`vec2 ts`, same 8
/// bytes and alignment), that value as a float-float pair (hi, lo).
struct Ts(f64, bool);
impl Arg for Ts {
    fn put(&self, v: &mut Vec<u8>) {
        if self.1 { return self.0.put(v) }
        let (hi, lo) = (self.0 as f32, (self.0 - self.0 as f32 as f64) as f32);
        v.resize(v.len().next_multiple_of(8), 0);
        v.extend(hi.to_le_bytes());
        v.extend(lo.to_le_bytes());
    }
}
impl Arg for u32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }
impl Arg for i32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }
impl Arg for f32 { fn put(&self, v: &mut Vec<u8>) { v.extend(self.to_le_bytes()) } }

impl Vk {
    /// As the CUDA one: both kernels run, the step decides which one works, then attn_merge combines the splits (and
    /// writes out quantized into xq when not null). `pg`: `Some((page_table, ring_k, ring_v, page_size))` for the paged
    /// pool ‒ the bases ride the same push constants (zeros when contiguous, so the contiguous codegen is untouched)
    /// and the PAGED specialization picks the page-resolved loads.
    fn attn(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize, kvt: u64, splits: usize, pg: Option<(u64, u64, u64, usize)>) -> anyhow::Result<()> {
        ensure!([64, 128, 256, 512].contains(&hd), "attention head_dim {hd} unsupported (64, 128, 256 or 512)");
        let (per, pz) = ((hd / 32) as u32, (nh * splits * (hd + 2)) as u32);  // splits: of attn_decode_gqa
        let (pt, rkk, rvv, ps) = pg.unwrap_or((0, 0, 0, 0));
        let pf = usize::from(pg.is_some()) as u32;  // the PAGED specialization's value (id 5); the contiguous spec stops at id 4
        if self.0.llama != 0 {  // one head per workgroup, merged as the attn_decode splits (empty ones weigh 0)
            ensure!(pg.is_none(), "paged decode attention: llama numerics not implemented");
            self.run("attn_decode_llama", &[0, hd as u32], [nh * nt, ATT_SPLITS_1, 1], &[&q, &kc, &vc, &part, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale, &pz, &(nt as u32), &(win as i32)])?;
            return self.run("attn_merge", &[], [nh, 1, nt], &[&part, &qg, &out, &step, &(hd as u32), &(ATT_SPLITS as u32), &(ATT_SPLITS_1 as u32), &i32::MAX, &0u64, &sink]);
        }
        // gqa1: the one-head-per-block kernel at every position, the one tested clean on that driver.
        let gq_min = if self.0.gqa1 { i32::MAX } else { gq_min };
        // On AMD (rcp_d), cap G * hd <= 1024 (acc[<=32] floats/thread): G=8 at hd=256 (acc[64] + s_part[32])
        // spills VGPRs on RDNA2 and runs 1.63-1.77x slower than G=4.
        let g_max = if self.0.rcp_d { 1024 } else { 2048 };
        let g = [8, 4, 2, 1].into_iter().find(|&g| (nh / nkv) % g == 0 && g * hd <= g_max).unwrap();
        let args: [&dyn Arg; 19] = [&q, &kc, &vc, &part, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale, &gq_min, &pz, &(nt as u32), &(win as i32), &kvt, &pt, &rkk, &rvv, &(ps as u32)];
        // gq_min i32::MAX or 0 fixes the regime, so the dispatch that would exit at once is skipped.
        let wide = (nt >= 2) as u32;
        let sp1: [u32; 6] = [0, per, 1, 0, wide, pf];
        let sp2: [u32; 6] = [0, per, g as u32, 1, wide, pf];
        let nsp = if pg.is_some() { 6 } else { 5 };
        if gq_min != 0 { self.run("attn_decode", &sp1[..nsp], [nh * nt, ATT_SPLITS_1, 1], &args)?; }
        if gq_min != i32::MAX { self.run("attn_decode", &sp2[..nsp], [nh / g * nt, splits, 1], &args)?; }
        self.run("attn_merge", &[], [nh, 1, nt], &[&part, &qg, &out, &step, &(hd as u32), &(splits as u32), &(ATT_SPLITS_1 as u32), &gq_min, &xq, &sink])
    }
    /// rms_norm with rope and (kc, or kvt with v) the K/V store; see rms_norm.comp.
    fn rope_rows(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64, kvt: u64) -> anyhow::Result<()> {
        if kc != 0 || (kvt != 0 && v != 0) {
            let turbo = crate::cuda::kv_turbo(self.0.kv_k_mode) || crate::cuda::kv_turbo(self.0.kv_v_mode);
            ensure!(!turbo || n % 128 == 0, "turbo KV cache: head_dim {n} is not a multiple of 128");
        }
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        let has_kv = kc != 0 || (kvt != 0 && v != 0);
        self.run("rms_norm", &[self.0.llama, 0, 1, has_kv as u32], [rows, 1, 1], &[&x, &w, &out, &0u64, &(x_stride as u32), &(n as u32), &(n as u32), &eps, &step, &Ts(ts, self.0.fp64 && self.0.fp16), &(per as u32), &(n_rot as u32), &0u64, &v, &kc, &vc, &kvt])
    }
    /// Record kernel `name` over `groups` workgroups with push constants `args`.
    fn run(&self, name: &'static str, spec: &[u32], groups: [usize; 3], args: &[&dyn Arg]) -> anyhow::Result<()> {
        let mut pc = Vec::with_capacity(128);
        for a in args { a.put(&mut pc) }
        assert!(pc.len() <= 128, "{name}: {} bytes of push constants", pc.len());
        let mut st = self.0.st();
        if !matches!(name, "gemv_q" | "gemv_f" | "moe_gemv_q" | "moe_gemv_f") {
            st.batch_q8_1.clear();
        }
        let p = self.0.pipeline(&mut st, name, spec)?;
        let cb = self.0.cb(&mut st)?;
        let d = &self.0.dev;
        let writes_scratch = quant_xq_writes_scratch(name, &pc, self.1.addr());
        if st.batch && writes_scratch && st.batch_xq_used {
            // Earlier batched GEMV(s) may still be reading the shared Vk.1 scratch buffer (upstream #701).
            self.0.barrier_compute(cb);
            #[cfg(test)]
            { st.batch_xq_prebarriers += 1; }
        }
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            d.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
                if names.is_empty() { d.cmd_reset_query_pool(cb, *qp, 0, 65536); }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32); } } }
            d.cmd_dispatch(cb, groups[0] as u32, groups[1] as u32, groups[2] as u32);
        }
        if !st.batch || name == "quant_xq" { self.0.barrier(cb, false); }
        if st.batch && writes_scratch { st.batch_xq_used = true; }
        if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
            let label = match (name, spec.get(1).copied()) {
                ("gemv_q", Some(11)) => "gemv_q:Q3_K",
                ("gemv_q", Some(13)) => "gemv_q:Q5_K",
                ("gemv_q", Some(14)) => "gemv_q:Q6_K",
                ("gemv_q", Some(8)) => "gemv_q:Q8_0",
                ("gemv_q", Some(18)) => "gemv_q:IQ3_XXS",
                ("moe_gemv_q", Some(i)) | ("moe_down_combine", Some(i)) => {
                    let n = GgmlType::from_u32(i).map_or(String::from("?"), |t| t.name().to_string());
                    Box::leak(format!("{name}:{n}").into_boxed_str())
                }
                _ => name,
            };
            // STRATA_VK_PROF: the matrix shape (rows x cols, read back from the push constants) tells slow shapes apart.
            let rd = |o: usize| u32::from_le_bytes(pc[o..o + 4].try_into().unwrap());
            let label: String = match name {
                "gemv_q" => {
                    let ty = spec.get(1).and_then(|&i| GgmlType::from_u32(i).ok()).map_or(String::new(), |t| format!(":{}", t.name()));
                    format!("gemv_q{ty} {}x{}", rd(52), rd(60))
                }
                "gemv_f" | "gemv_f8" => format!("{label} {}x{}", rd(36), rd(32)),
                "gemm_f_mm" => {
                    let ty = spec.get(1).and_then(|&i| GgmlType::from_u32(i).ok()).map_or(String::new(), |t| format!(":{}", t.name()));
                    format!("gemm_f_mm{ty} nd{} rows{} k{}", rd(40), rd(52), rd(56) * 64)
                }
                "gemmi_mm" => {
                    let ty = spec.get(1).and_then(|&i| GgmlType::from_u32(i).ok()).map_or(String::new(), |t| format!(":{}", t.name()));
                    format!("gemmi_mm{ty} nd{} rows{} k{}", rd(40), rd(48), rd(52) * 64)
                }
                _ => label.to_string(),
            };
            // The dispatch size (workgroups of 256 invocations at most) shows how much of the GPU a call can fill.
            let label = format!("{label} g{}", groups[0] * groups[1] * groups[2]);
            unsafe { d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32 + 1) }; names.push(label); } } }
        Ok(())
    }

    /// Record kernel `name` with indirect dispatch arguments from `(ind_buf, ind_off)` and push constants `args`.
    fn run_indirect(&self, name: &'static str, spec: &[u32], ind_buf: vk::Buffer, ind_off: u64, args: &[&dyn Arg]) -> anyhow::Result<()> {
        let mut pc = Vec::with_capacity(128);
        for a in args { a.put(&mut pc) }
        assert!(pc.len() <= 128, "{name}: {} bytes of push constants", pc.len());
        let mut st = self.0.st();
        st.batch_q8_1.clear();
        let p = self.0.pipeline(&mut st, name, spec)?;
        let cb = self.0.cb(&mut st)?;
        let d = &self.0.dev;
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, p);
            d.cmd_push_constants(cb, self.0.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
                if names.is_empty() { d.cmd_reset_query_pool(cb, *qp, 0, 65536); }
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32); } } }
            d.cmd_dispatch_indirect(cb, ind_buf, ind_off);
        }
        if !st.batch { self.0.barrier(cb, false); }
        if st.rec.is_none() { if let Some((qp, names, _)) = &mut st.prof { if names.len() < 32767 {
            let ty = spec.get(1).and_then(|&i| GgmlType::from_u32(i).ok()).map_or(String::new(), |t| format!(":{}", t.name()));
            let rd = |o: usize| u32::from_le_bytes(pc[o..o + 4].try_into().unwrap());
            let label = format!("{name}{ty} {}x{} ind", rd(56), rd(60));
            unsafe { d.cmd_write_timestamp(cb, vk::PipelineStageFlags::BOTTOM_OF_PIPE, *qp, 2 * names.len() as u32 + 1) }; names.push(label); } } }
        Ok(())
    }

    /// A zeroed buffer of `bytes` in memory `wants`; unless `DEVICE`, mapped, with its host pointer.
    fn buf(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags]) -> anyhow::Result<(Buf, *mut u8)> { self.buf_as(bytes, wants, false) }

    /// `buf`; `home`: host memory for `alloc_host_mapped`, which is not zeroed and which `htod` finds by its host address.
    fn buf_as(&self, bytes: usize, wants: &[vk::MemoryPropertyFlags], home: bool) -> anyhow::Result<(Buf, *mut u8)> {
        let (buf, mem, heap) = self.0.buffer(bytes, wants)?;
        let host = wants != DEVICE;
        let addr = unsafe { self.0.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        let mut owner = Mem { vk: self.0.clone(), buf, mem, addr, device_bytes: if host { 0 } else { bytes }, host: 0 };
        let mut st = self.0.st();
        st.batch_q8_1.clear();
        st.bufs.insert(addr, (buf, bytes, heap));
        let mut ptr = std::ptr::null_mut();
        if host {
            ptr = unsafe { self.0.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()) }?.cast::<u8>();
            if home {
                owner.host = ptr as usize;
                st.hosts.insert(ptr as usize, (buf, bytes));
                crate::weights::driver_memory(ptr as usize, bytes);
            } else { unsafe { ptr.write_bytes(0, bytes) }; }
        } else {
            // Outside any graph being recorded: zeroing is done once, now.
            let cb = self.0.open_cb(&mut st)?;
            fill_zero(&self.0.dev, cb, buf, 0, buffer_size(bytes));
            self.0.barrier(cb, false);
        }
        drop(st);
        Ok((Buf::new(addr, bytes, owner), ptr))
    }
}

impl State {
    /// The buffer holding `bytes` from device address `addr`, and the offset of `addr` in it.
    fn find(&self, addr: u64, bytes: usize) -> anyhow::Result<(vk::Buffer, u64)> {
        let (&a, &(b, len, _)) = self.bufs.range(..=addr).next_back().with_context(|| format!("{addr:#x} is not a device buffer"))?;
        ensure!(addr - a + bytes as u64 <= len as u64, "{bytes} bytes at {addr:#x} pass the end of its buffer");
        Ok((b, addr - a))
    }

    /// The `alloc_host_mapped` buffer that holds all of `src`, and the offset of `src` in it.
    fn home_of(&self, src: &[u8]) -> Option<(vk::Buffer, u64)> {
        let p = src.as_ptr() as usize;
        let (&a, &(b, len)) = self.hosts.range(..=p).next_back()?;
        (p - a + src.len() <= len).then_some((b, (p - a) as u64))
    }
}

/// An op the Vulkan backend does not have yet.

impl Vk {
    /// Specialization constants of the weight kernels (deq.glsl): llama numerics, the ggml type id, the bytes per
    /// 256-element super-block and the IQ tables' address (low, high).
    /// Subgroups per row for a gemv_q of `rows` x `cols`: the smallest of 1, 2, 4, 8 that gives `gemv_wgs` workgroups, while
    /// each subgroup still has at least two super-blocks (256 columns) to do.
    fn gemv_split(&self, rows: usize, cols: usize) -> u32 {
        let wgs = self.0.gemv_wgs as usize;
        let mut s = 1usize;
        while wgs > 0 && s < 8 && rows.div_ceil(8 / s) < wgs && cols / 256 >= 4 * s { s *= 2 }
        s as u32
    }
    /// deltanet: (chunks per lane, subgroup size, rows per 1/8 workgroup) for head dims dk/dv. A lane holds 4 NC floats of a state
    /// row, so a row takes L = dk / (4 NC) lanes; the subgroup must hold at least one row (else back to 32 lanes).
    /// Specialization of `deltanet`: nothing for the defaults (NC 4, SGS 32), so those pipelines keep the keys `preflight` warms.
    fn delta_spec(&self, snap_stride: usize, nc: u32, sgs: u32, strided: bool) -> Vec<u32> {
        if (nc, sgs) != (4, 32) { vec![0, snap_stride.max(1) as u32, nc, sgs] }
        else if strided && snap_stride > 1 { vec![0, snap_stride as u32] } else { vec![] }
    }
    fn delta_cfg(&self, dk: usize, dv: usize) -> anyhow::Result<(u32, u32, usize)> {
        let nc = self.0.delta_nc;
        let l = dk / (4 * nc as usize).max(1);
        ensure!(matches!(dk, 32 | 64 | 128 | 256) && l >= 2 && l <= 32, "deltanet: head dims {dk}/{dv} unsupported");
        let sgs = if (self.0.delta_sg as usize) < l { 32 } else { self.0.delta_sg };
        let rows = 32 * 128 * nc as usize / 32 / dk.max(1);  // = 32 / L: rows per 32 lanes, what the grid divides by
        ensure!(dv % (sgs as usize / l) == 0 && dv % rows == 0, "deltanet: head dims {dk}/{dv} unsupported");
        Ok((nc, sgs, rows))
    }
    /// The reference Vulkan Q8_0 GEMV dequantizes when integer dot is unavailable.
    /// For single activations on Intel, MMVQ starts at width 2048.
    fn mellum_q8_float_gemv(&self, ty: GgmlType, cols: usize, nt: usize) -> bool {
        vk_kquant_float_gemv(self.6, self.0.dp4, self.0.vendor_id, self.0.intel_win_prop, ty, cols, nt)
    }

    fn intel_short_single_gemv(&self, cols: usize, tokens: usize) -> bool {
        tokens == 1 && cols < 2048 && self.0.intel
    }

    fn mellum_q45_down_float_gemv(&self, ty: GgmlType, cols: usize, tokens: usize) -> bool {
        self.6 && matches!(ty, GgmlType::Q4_0 | GgmlType::Q5_0) && self.intel_short_single_gemv(cols, tokens)
    }

    fn quant_projection(&self, ty: GgmlType, x: u64, xs: usize, cols: usize, nt: usize) -> anyhow::Result<()> {
        let out = self.1.addr();
        if mellum_q8_1_input(self.6, ty) {
            let key = BatchQ8_1Key::new(x, xs, nt, cols, BATCH_XQ_FMT_Q8_1);
            {
                let st = self.0.st();
                if st.batch_q8_1.is_hit(st.batch, st.rec.is_some(), st.shared, out, key) {
                    return Ok(());
                }
            }
            self.run("quant_xq", &[0, 1], [cols.div_ceil(256), nt, 1],
                &[&x, &out, &0u64, &(xs as u32), &(cols as u32)])?;
            let mut st = self.0.st();
            #[cfg(test)]
            { st.quant_q8_1_dispatches += 1; }
            let (batch, rec, shared) = (st.batch, st.rec.is_some(), st.shared);
            st.batch_q8_1.record(batch, rec, shared, out, key);
            Ok(())
        } else {
            self.quant_xq(x, xs, cols, nt, out)
        }
    }

    fn invalidate_batch_q8_1_overlap(&self, dst_addr: u64, dst_bytes: u64) {
        if !self.6 { return; }
        self.0.st().batch_q8_1.invalidate_if_overlaps(dst_addr, dst_bytes);
    }

    fn wspec(&self, ty: GgmlType) -> [u32; 5] {
        let id = (0..256).find(|&i| GgmlType::from_u32(i).is_ok_and(|t| t == ty)).unwrap();
        let t = self.2.addr();
        [self.0.llama, id, (ty.block_bytes() * 256 / ty.block_elems()) as u32, t as u32, (t >> 32) as u32]
    }
}

impl Vk {
    fn q8_mutex(&self, n_x: usize, cols: usize) -> &Mutex<(Buf, Option<[u64; 5]>)> {
        let need = n_x * (cols + cols / 8 + cols / 4);
        if n_x <= crate::cpu_worker::TMAX && need <= (1 << 20) { &self.4 } else { &self.3 }
    }

    /// Whether `ty` runs on the int8 GEMM path on this Vulkan device. Like CUDA's `mmq_on`, dp4a devices
    /// (without int8 tensor cores) also take `IQ2_XS` and `IQ2_S` (~2.9x faster than scalar f16 GEMM).
    fn mmq_ty(&self, ty: GgmlType) -> bool {
        crate::cuda::Gpu::mmq(ty)
            || (self.0.coop_i8 == 0 && self.0.dp4 && matches!(ty, GgmlType::IQ2XS | GgmlType::IQ2S) && std::env::var_os("STRATA_MMQ").is_none())
    }

    /// Shared `(mode, cache_key)` builder for `q8_x` and `gemm_raw` so both always agree.
    fn q8_cache_key(&self, ty: GgmlType, x: u64, x_stride: usize, n_x: usize, cols: usize) -> (u32, Option<[u64; 5]>) {
        let mode = vk_q8_mode(self.6, ty);
        (mode, Some([x, x_stride as u64, n_x as u64, cols as u64, mode as u64]))
    }

    /// Quantize `x` for the int8 GEMM, unless the cache already holds the same rows; `None` when `ty` or `cols`
    /// selects the f16 path. Shared by `gemm_raw` and `prequant_gemm_x`.
    fn q8_x(&self, q8: &mut (Buf, Option<[u64; 5]>), ty: GgmlType, cols: usize, n_x: usize, x: u64, x_stride: usize) -> anyhow::Result<Option<u64>> {
        if !self.mmq_ty(ty) || !cols.is_multiple_of(128) { return Ok(None); }
        let (mode, key) = self.q8_cache_key(ty, x, x_stride, n_x, cols);
        if q8.1 == key {
            #[cfg(test)]
            { self.0.st().gemm_q8_cache_hits += 1; }
            return Ok(Some(q8.0.addr()));
        }
        let need = n_x * (cols + cols / 8 + cols / 4);
        if q8.0.len() < need {
            if self.0.margin.load(std::sync::atomic::Ordering::Relaxed) > 0 && q8.0.len() >= 1 << 20 {
                q8.0 = Buf::new(0, 0, ());
                q8.1 = None;
            }
            q8.0 = self.alloc(need)?;
        }  // dropping the old buffer waits for work that uses it
        let xq = q8.0.addr();
        self.run("quant_q8", &[self.0.llama, (mode != 0) as u32, (mode == 2) as u32], [n_x, 1, 1], &[&x, &xq, &(x_stride as u32), &(cols as u32)])?;
        #[cfg(test)]
        { self.0.st().quant_q8_dispatches += 1; }
        q8.1 = key;
        Ok(Some(xq))
    }

    /// A BF16 or MXFP8 matrix over at least 256 positions as `gemm_h`: gemm_f's f16 products in the same order, so the
    /// same bits, in tiles of 256 positions x 128 rows. False (nothing done) where it does not apply: gemm_raw runs it.
    fn gemm_h(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize) -> anyhow::Result<bool> {
        let (rows, cols) = (w.rows, w.cols);
        let name = match w.ty {
            GgmlType::BF16 if w.ptr % 16 == 0 && cols % 64 == 0 => "gemm_h_bf16",
            GgmlType::MXFP8 if w.ptr % 4 == 0 && cols % 128 == 0 => "gemm_h_mxfp8",
            _ => return Ok(false),
        };
        if !self.0.coop || n < 256 || rows % 8 != 0 || xs % 4 != 0 || x % 16 != 0 || ys % 4 != 0 || y % 16 != 0
            || !spv_smem::shared_bytes(name, &[], 0).is_ok_and(|b| b <= self.0.smem_limit) {
            return Ok(false);
        }
        self.q8_mutex(n, cols).lock().unwrap().1 = None;  // y may overwrite quantized rows of x, as in gemm_raw
        let args: [&dyn Arg; 9] = [&w.ptr, &x, &y, &(n as u32), &(xs as u32), &(ys as u32), &(rows as u32), &((cols / 64) as u32), &w.scale];
        self.run(name, &[], [rows.div_ceil(128), n.div_ceil(256), 1], &args)?;
        Ok(true)
    }

    /// `gemm` over a tile list, or (tiles = 0) the dense matrix `wd` over positions 0 .. nd; as `gemm_raw` in
    /// src/cuda/mod.rs, with the same choice of f16 or int8 products (`Gpu::mmq`).
    fn gemm_raw(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, wd: u64, nd: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32, w_scale: f32) -> anyhow::Result<()> {
        // Partial super-blocks (Q2_0's 640 columns, BF16's 320) are fine: K steps are 64 deep.
        ensure!(cols % 64 == 0, "{} matrix with {cols} columns: GEMM needs a multiple of 64", ty.name());
        if n_tiles == 0 { return Ok(()); }
        let (spec, grid, nk) = (self.wspec(ty), [rows.div_ceil(64), n_tiles, 1], (cols / 64) as u32);
        let (same, batched, act) = (act & SAME_X != 0, act & BATCHED != 0, act & 3);
        let mut q8 = self.q8_mutex(n_x, cols).lock().unwrap();
        let (_, key) = self.q8_cache_key(ty, x, x_stride, n_x, cols);  // as on CUDA
        let reuse = same && q8.1 == key;
        // A gemm inside a batch cannot quantize x (the quantize and the gemm would not be ordered): when the cached
        // q8 rows are not x's (or, without SAME_X, may not be), use the f16 kernel (as on CUDA).
        let int8 = self.mmq_ty(ty) && cols.is_multiple_of(128);
        let batch_miss_fallback = int8 && !reuse && self.0.st().batch;
        #[cfg(test)]
        if batch_miss_fallback { self.0.st().gemm_f_fallbacks += 1; }
        let f = !int8 || batch_miss_fallback || (self.0.coop_i8 == 0 && !self.0.dp4);
        let r2 = self.0.rdna2 && !self.0.mm && std::env::var_os("STRATA_VK_NO_R2_GEMM").is_none();
        // A dense GEMM of few workgroups runs as gemm_fs/gemmi_s (cooperative matrices only), 32 positions a
        // workgroup (as on CUDA).
        let sm = tiles == 0 && grid[0] * grid[1] < 112 && if f { self.0.coop } else { self.0.coop_i8 != 0 };
        let grid = if sm { [grid[0], nd.div_ceil(32), 1] } else { grid };
        let tail = [&(rows as u32) as &dyn Arg, &nk, &act, &w_scale];
        // gemmi loads q8 rows 16 bytes at a time: their stride (cols * 11 / 8) is aligned only for cols % 128 == 0.
        if f {
            if !same { q8.1 = None; }
            let args: [&dyn Arg; 12] = [&tiles, &wd, &x, &xrow, &y, &(nd as u32), &(x_stride as u32), &(y_stride as u32), tail[0], tail[1], tail[2], tail[3]];
            if !self.0.coop && r2 {
                if tiles == 0 {
                    let xm = if nd <= 16 { 16u32 } else if nd <= 32 || grid[0] * nd.div_ceil(64) < 80 { 32u32 } else { 64u32 };
                    let r2_spec = [&spec[..], &[xm, 4 * xm, 0, 128]].concat();
                    return self.run("gemm_f_r2", &r2_spec, [grid[0], nd.div_ceil(xm as usize), 1], &args);
                }
                let in_batch = self.0.st().batch;
                let mut dispatch_tiles = || -> anyhow::Result<()> {
                    let s16 = [&spec[..], &[16u32, 64, 0, 16]].concat();
                    self.run("gemm_f_r2", &s16, grid, &args)?;
                    if n_x > 16 {
                        let s32 = [&spec[..], &[32u32, 128, 16, 32]].concat();
                        self.run("gemm_f_r2", &s32, grid, &args)?;
                    }
                    if n_x > 32 {
                        let s64 = [&spec[..], &[64u32, 256, 32, 128]].concat();
                        self.run("gemm_f_r2", &s64, grid, &args)?;
                    }
                    Ok(())
                };
                return if in_batch { dispatch_tiles() } else { self.batch(&mut dispatch_tiles) };
            }
            self.run(if !self.0.coop { if self.0.mm { if self.0.f16_acc { "gemm_f_mm_f16" } else { "gemm_f_mm" } } else { "gemm_f_dp" } } else if sm { "gemm_fs" } else { "gemm_f" }, &spec, grid, &args)?;
            // Tile lists: gemm_f skips the tiles of at most 32 positions, which gemm_fs takes (as gemms_* on CUDA).
            if self.0.coop && tiles != 0 { self.run("gemm_fs", &spec, grid, &args)?; }
            return Ok(());
        }
        // Only SAME_X promises that x still holds what was quantized (as on CUDA).
        if !same { q8.1 = None; }
        let xq = self.q8_x(&mut q8, ty, cols, n_x, x, x_stride)?.expect("int8 GEMM without a quantized x");
        // A step of a batch of requests (at most 64 rows of x): gemmi_s, K split over ks workgroups so that the few
        // weight-row tiles fill the device, each slice into the scratch, then gemm_red sums them (as gemmd on CUDA).
        if batched && tiles == 0 && xrow == 0 && nd <= 64 && self.0.coop_i8 != 0 && !self.0.st().batch {
            // More than 32 positions: gemmi_s2, one tile of 64, so each weight is decoded once.
            let s2 = nd > 32;
            let g = [rows.div_ceil(64), nd.div_ceil(if s2 { 64 } else { 32 }), 1];
            let ks = (SPLIT_WG / (g[0] * g[1])).clamp(1, 8).min(nk as usize / 4).max(1);
            let (sk, scr) = if ks > 1 {
                let mut split = self.5.lock().unwrap();
                if split.is_none() {
                    if let Ok(b) = self.alloc(SPLIT_SCR) { *split = Some(b); }
                }
                match split.as_ref() {
                    Some(b) => (ks, b.addr()),
                    None => (1, y),
                }
            } else { (1, y) };
            let (ys, a) = if sk > 1 { (rows, 0) } else { (y_stride, act) };
            let args: [&dyn Arg; 11] = [&tiles, &wd, &xq, &xrow, &scr, &(nd as u32), &(ys as u32), tail[0], tail[1], &a, tail[3]];
            self.run(match (s2, self.0.coop_i8 == 32) { (false, true) => "gemmi_s", (false, false) => "gemmi_s_16", (true, true) => "gemmi_s2", (true, false) => "gemmi_s2_16" }, &spec, [g[0], g[1], sk], &args)?;
            if sk > 1 {
                self.run("gemm_red", &[], [(rows * nd).div_ceil(256), 1, 1],
                    &[&scr, &y, &(rows as u32), &(nd as u32), &(y_stride as u32), &(sk as u32), &act])?;
            }
            return Ok(());
        }
        let args: [&dyn Arg; 11] = [&tiles, &wd, &xq, &xrow, &y, &(nd as u32), &(y_stride as u32), tail[0], tail[1], tail[2], tail[3]];
        // A dense matrix or an expert tile list where gemmi_r can run: gemmi_16's bits, tiles of 128 positions x 128 rows.
        if !sm && (tiles != 0 || xrow == 0) && self.0.st().gemmi_r {
            self.run(if tiles != 0 { "gemmi_rt" } else { "gemmi_r" }, &spec, [rows.div_ceil(128), grid[1], 1], &args)?;
            if tiles != 0 { self.run("gemmi_s_16", &spec, grid, &args)?; }
            return Ok(());
        }
        if self.0.coop_i8 == 0 && r2 {
            if tiles == 0 {
                let xm = if nd <= 16 { 16u32 } else if nd <= 32 || grid[0] * nd.div_ceil(64) < 80 { 32u32 } else { 64u32 };
                let r2_spec = [&spec[..], &[xm, 4 * xm, 0, 128]].concat();
                return self.run("gemmi_r2", &r2_spec, [grid[0], nd.div_ceil(xm as usize), 1], &args);
            }
            let in_batch = self.0.st().batch;
            let mut dispatch_tiles = || -> anyhow::Result<()> {
                let s16 = [&spec[..], &[16u32, 64, 0, 16]].concat();
                self.run("gemmi_r2", &s16, grid, &args)?;
                if n_x > 16 {
                    let s32 = [&spec[..], &[32u32, 128, 16, 32]].concat();
                    self.run("gemmi_r2", &s32, grid, &args)?;
                }
                if n_x > 32 {
                    let s64 = [&spec[..], &[64u32, 256, 32, 128]].concat();
                    self.run("gemmi_r2", &s64, grid, &args)?;
                }
                Ok(())
            };
            return if in_batch { dispatch_tiles() } else { self.batch(&mut dispatch_tiles) };
        }
        let (gk, gks) = match self.0.coop_i8 { 32 => ("gemmi", "gemmi_s"), 16 => ("gemmi_16", "gemmi_s_16"), _ => ("gemmi_dp", "gemmi_dp") };
        let kernel = if self.0.coop_i8 == 0 { if self.0.mm { "gemmi_mm" } else { "gemmi_dp" } } else if sm { gks } else { gk };
        if kernel == "gemmi_dp" {
            // Opt-in single-buffered gemmi_dp (STRATA_VK_GEMMI_SINGLE=1): default stays double-buffered on every device.
            static SINGLE: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
            let single = *SINGLE.get_or_init(|| (std::env::var("STRATA_VK_GEMMI_SINGLE").as_deref() == Ok("1")) as u32);
            let spec6 = [spec[0], spec[1], spec[2], spec[3], spec[4], single];
            self.run("gemmi_dp", &spec6, grid, &args)?;
        } else {
            self.run(kernel, &spec, grid, &args)?;
        }
        if self.0.coop_i8 != 0 && tiles != 0 { self.run(gks, &spec, grid, &args)?; }
        Ok(())
    }
}

/// Adaptive prefill-attention slice sizing: on only for STRATA_VK_ATTN_ADAPTIVE=1, else the fixed budgets.
fn adaptive_on(raw: Option<String>) -> bool { raw.as_deref() == Some("1") }

/// The attention shape that changes the per-pair work of a prefill-attention dispatch: the kernel is
/// chosen by head dim, the work scales with the head count, the GQA ratio changes the tile path's KV
/// sharing, and a QSA mask can skip key blocks. The kernel path itself (coop / tile / dp) is fixed per device.
#[derive(Clone, Copy, PartialEq, Eq)]
struct AttnShape { hd: usize, nh: usize, nkv: usize, qsa: bool }

impl AttnShape {
    fn matches(&self, hd: usize, nh: usize, nkv: usize, qsa: bool) -> bool {
        *self == Self { hd, nh, nkv, qsa }
    }
}

/// The measured pair rate for one shape; 0 = not probed yet.
fn shape_rate(rates: &[(AttnShape, usize)], hd: usize, nh: usize, nkv: usize, qsa: bool) -> usize {
    rates.iter().find(|(s, _)| s.matches(hd, nh, nkv, qsa)).map(|(_, r)| *r).unwrap_or(0)
}

/// Record a measured rate, replacing any earlier one for the same shape.
fn record_rate(rates: &mut Vec<(AttnShape, usize)>, shape: AttnShape, rate: usize) {
    match rates.iter_mut().find(|(s, _)| *s == shape) { Some(e) => e.1 = rate, None => rates.push((shape, rate)) }
}

/// STRATA_VK_ATTN_TARGET_MS in milliseconds: the adaptive slice target is that much of the measured
/// rate per dispatch. Unparseable or zero stays at 1 s, ~2x inside the driver's 2 s job timeout;
/// the margin absorbs throttling and a rate probed earlier in the session.
fn attn_target_ms(raw: Option<String>) -> usize {
    raw.and_then(|v| v.parse::<usize>().ok()).filter(|&ms| ms > 0).unwrap_or(1000)
}

/// Slice budget (query-key pairs per dispatch): the manual STRATA_VK_ATTN_BUDGET override always wins
/// (0 = slicing off), else target_ms milliseconds of the shape's measured rate, once probed, else the
/// fixed default.
fn attn_budget(over: Option<usize>, rate: usize, adaptive: bool, default: usize, target_ms: usize) -> usize {
    if let Some(b) = over { return b; }
    if adaptive && rate > 0 { return rate.saturating_mul(target_ms) / 1000; }
    default
}

/// Probe size in queries: `default / 8` pairs at the current depth, never fewer than one query and
/// never more than the chunk.
fn probe_queries(default: usize, pos: usize, t: usize) -> usize {
    ((default / 8) / pos.saturating_add(t).max(1)).clamp(1, t)
}

/// Vulkan's QSA gather threshold: `STRATA_VK_QSA_GATHER=N` must be set to a positive position (opt-in; unset, zero
/// or an invalid value keeps the tile sweep), and the K/V cache must be one the gather reads.
fn vk_qsa_gather_min(value: Option<&str>, has: bool) -> Option<usize> {
    has.then(|| value.and_then(|v| v.trim().parse::<usize>().ok()).filter(|&n| n > 0)).flatten()
}

/// Warps that share the column blocks of four rows in `nemo_moe_f8_dev` and `nemo_down_col` (the order of their sums, so one
/// rule for both): few rows (an expert's down GEMV) make a grid too small to hide memory latency, so the columns are split
/// over warps, as long as there are blocks for them, until the picks have enough warps.
fn down_split(rows: usize, cols: usize, k: usize) -> usize {
    let mut split = 1;
    while split < 8 && (rows / 4) * split * k < 4096 && cols / 32 >= 8 * split { split *= 2; }
    split
}

/// Specialization of the router top-k kernels (R = 8 up to 256 experts, 16 otherwise; PRECISE = 1 for Mellum FP64/df).
fn topk_spec(n: usize, precise: bool) -> &'static [u32] {
    match (n <= 256, precise) {
        (true, false) => &[0, 8],
        (false, false) => &[],
        (true, true) => &[0, 8, 1],
        (false, true) => &[0, 16, 1],
    }
}

/// GPU span of a flush in timestamp ticks: from the first dispatch's start to the last one's end. 0 for a flush with no dispatches.
fn flush_span(t: &[u64], n: usize) -> u64 {
    if n == 0 || t.len() < 2 * n { return 0 }
    t[2 * n - 1].saturating_sub(t[0])
}

/// GEMV column count: a multiple of 32 and of the type's block (a partial last super-block is read by the lanes
/// inside it). llama numerics take one x scale per 256 values, so they need whole super-blocks.
fn gemv_cols(llama: u32, ty: GgmlType, cols: usize) -> anyhow::Result<u32> {
    let b = if llama != 0 { 256 } else { ty.block_elems().max(32) };
    ensure!(cols % b == 0, "{} tensor with {cols} columns: GEMV needs a multiple of {b}", ty.name());
    Ok(cols as u32)
}

/// A card can have several DRM entries pointing to one PCI directory.
/// Fall back to the Vulkan budget when multiple cards have the same IDs.
fn drm_device(vendor: u32, device: u32, root: &std::path::Path) -> Option<std::path::PathBuf> {
    let hex = |p: std::path::PathBuf| std::fs::read_to_string(p).ok().and_then(|s| u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok());
    let mut found = None;
    let mut seen: Vec<std::path::PathBuf> = Vec::new();
    for e in std::fs::read_dir(root).ok()?.flatten() {
        let dev = e.path().join("device");
        if hex(dev.join("vendor")) != Some(vendor) || hex(dev.join("device")) != Some(device) { continue }
        let pci = std::fs::canonicalize(&dev).ok()?;
        if seen.contains(&pci) { continue }
        seen.push(pci.clone());
        if drm_free(&pci).is_none() { continue }
        if found.is_some() { return None }
        found = Some(pci);
    }
    found
}

fn drm_free(dev: &std::path::Path) -> Option<usize> {
    let dec = |p: std::path::PathBuf| std::fs::read_to_string(p).ok().and_then(|s| s.trim().parse::<usize>().ok());
    let total = dec(dev.join("mem_info_vram_total"))?;
    Some(total.saturating_sub(dec(dev.join("mem_info_vram_used"))?))
}

/// Matches pinned llama.cpp `ggml_vk_should_use_mmvq` (7b923e60, ggml-vulkan.cpp:8274-8362)
/// for Mellum `Q8_0` and K-quants (`Q2_K`..`Q6_K`). Returns `true` when the float GEMV path
/// should be selected instead of `Q8_1` integer-dot MMVQ.
///
/// Intentionally retained conservative differences (no device-architecture enum cached in `Inner`):
/// - Pre-Turing NVIDIA `Q8_0` and AMD GCN `Q8_0` fall back to float at `cols <= 4096` / `>= 2048`.
/// - Intel Xe2 on Windows proprietary driver falls back to float (perf-only heuristic).
pub(crate) fn vk_kquant_float_gemv(
    mellum: bool,
    dp4: bool,
    vendor_id: u32,
    intel_win_prop: bool,
    ty: GgmlType,
    cols: usize,
    tokens: usize,
) -> bool {
    if !mellum_q8_1_input(mellum, ty) {
        return false;
    }
    if !dp4 {
        return true;
    }
    use GgmlType::*;
    const VK_VENDOR_NVIDIA: u32 = 0x10DE;
    const VK_VENDOR_AMD: u32 = 0x1002;
    const VK_VENDOR_INTEL: u32 = 0x8086;
    const VK_VENDOR_ARM: u32 = 0x13B5;
    const VK_VENDOR_QUALCOMM: u32 = 0x5143;

    if vendor_id == VK_VENDOR_ARM || vendor_id == VK_VENDOR_QUALCOMM {
        return true;
    }
    if ty == Q6K && vendor_id != VK_VENDOR_INTEL {
        return true;
    }
    if tokens > 1 {
        return false;
    }
    match vendor_id {
        VK_VENDOR_NVIDIA => match ty {
            Q2K | Q3K => false,
            Q8_0 | Q4K | Q5K => cols <= 4096,
            _ => false,
        },
        VK_VENDOR_AMD => match ty {
            _ if cols < 2048 => true,
            Q8_0 => true,
            _ => false,
        },
        VK_VENDOR_INTEL => {
            if intel_win_prop {
                return true;
            }
            cols < 2048
        }
        _ => false,
    }
}

pub(crate) fn mellum_q8_1_input(mellum: bool, ty: GgmlType) -> bool {
    mellum && (ty == GgmlType::Q8_0 || crate::cuda::kquant_mmvq(ty))
}

/// Conservative `moe_gemv_f` dispatch policy informed by RS-VK-03:
/// - `SpecId 5 = VEC_X` (aligned vec4 activation loads, matching #710).
/// - `SpecId 6 = local_size_x_id` (32 on wave32 untiled, 64 on wave64 untiled or iGPU tiled, 256 on dGPU/wave64 tiled).
/// - `SpecId 7 = TILED`: enabled only for Mellum-eligible per-route, narrow-column projections
///   (`xg == 1 && cols < 2048 && moe_rpw_num > 0`), reusing #427's `moe_rpw_num` (`STRATA_VK_MOE_RPW_NUM`, default 8192).
///   Untiled dispatches keep `TILED = false` so the outer row loop is dead-code eliminated (avoiding BF16 register spills on Xe).
fn moe_gemv_f_dispatch(
    mellum: bool, moe_rpw_num: usize, wave64: bool, igpu: bool,
    rows: usize, cols: usize, xg: usize, x: u64, x_stride: usize,
) -> (bool, u32, bool, usize, usize) {
    let vec_x = x % 16 == 0 && x_stride % 4 == 0;
    let tile = mellum && xg == 1 && cols < 2048 && moe_rpw_num > 0;
    let (wgs, rpw, tiled) = if tile {
        let wgs = if wave64 { 256u32 } else if igpu { 64 } else { 256 };
        let rpw = (moe_rpw_num / cols).clamp(1, 8);
        (wgs, rpw, true)
    } else {
        let wgs = if wave64 { 64u32 } else { 32 };
        (wgs, 1usize, false)
    };
    let wpb = (wgs / 32) as usize;
    (vec_x, wgs, tiled, rpw, rows.div_ceil(wpb * rpw))
}

/// Vulkan `quant_q8` activation mode and cache-key discriminator:
/// - `0`: Generic (`Q8_1 = false`, `Q8_1_SUM32 = false`)
/// - `1`: Q8_1 with per-16 sums (`Q8_1 = true`, `Q8_1_SUM32 = false`: `Q2_K` only — `MIN && KS == 16`)
/// - `2`: Q8_1 with binary16 `sum32 * d` (`Q8_1 = true`, `Q8_1_SUM32 = true`: `Q4_K`, `Q5_K`, and non-`MIN` `Q8_0`, `Q3_K`, `Q6_K`)
///
/// Non-`MIN` formats never read `xsum`, and `xq`/`xd` are bit-identical between modes `1` and `2`,
/// so consolidating them under mode `2` eliminates unnecessary cache misses and F16 GEMM fallbacks
/// in mixed-quant `SAME_X` batches while preserving separate per-16 sums for `Q2_K`.
pub(crate) fn vk_q8_mode(mellum: bool, ty: GgmlType) -> u32 {
    if !mellum_q8_1_input(mellum, ty) { return 0; }
    if ty == GgmlType::Q2K { 1 } else { 2 }
}

#[allow(unused_variables)]
impl Backend for Vk {
    fn set_mellum_projections(&mut self) { self.6 = true; }
    fn gemv_input(&self, ty: GgmlType) -> crate::backend::GemvInput {
        if ty.float_x() || mellum_q8_1_input(self.6, ty) {
            crate::backend::GemvInput::F32
        } else {
            crate::backend::GemvInput::Q8_32
        }
    }

    fn name(&self) -> &'static str { "vulkan" }
    // The int8 GEMM runs only with int8 cooperative matrices or dot products (`gemm_raw`); tests pick the reference by it.
    fn mmq(&self, ty: GgmlType) -> bool { (self.0.coop_i8 != 0 || self.0.dp4) && self.mmq_ty(ty) }
    fn device(&self) -> String {
        let p = unsafe { self.0.instance.get_physical_device_properties(self.0.pd) };
        p.device_name_as_c_str().map_or(String::new(), |s| s.to_string_lossy().into_owned())
    }
    fn share(&self) -> anyhow::Result<Box<dyn Backend>> {
        {
            let mut st = self.0.st();
            st.shared = true;
            st.batch_q8_1.clear();
        }
        let v = Vk(
            self.0.clone(),
            self.1.clone(),
            self.2.clone(),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Mutex::new((Buf::new(0, 0, ()), None)),
            Default::default(),
            self.6,
        );
        v.4.lock().unwrap().0 = v.alloc(1 << 20)?;
        Ok(Box::new(v))
    }

    /// Refuses, past the `--vram-margin` floor, before the driver would hand out the VRAM the desktop needs, as the HIP
    /// backend does. `mem_info` counts what other processes hold when the driver has `VK_EXT_memory_budget`. Not on an
    /// iGPU, whose device-local allocations fall back to host memory, and not under 1 MiB (short-lived scratch).
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
        let margin = self.0.margin.load(std::sync::atomic::Ordering::Relaxed);
        if margin > 0 && bytes >= 1 << 20 && !self.0.igpu {
            let (free, _) = self.mem_info()?;
            crate::backend::check_margin(bytes, free, margin)?;
        }
        Ok(self.buf(bytes, DEVICE)?.0)
    }

    /// Vulkan names no recommended granule, only the least alignment (64 KiB on RADV). AMD's HIP runtime recommends 2 MiB
    /// for the same card (`hipMemGetAllocationGranularity`, RX 9070 XT).
    fn bind_granule(&self) -> usize { (2usize << 20).next_multiple_of(Range::align(&self.0).unwrap_or(SPARSE_ALIGN)) }

    /// Only where the free VRAM can be counted: the driver reports no error when a portion finds none.
    fn portions(&self, bytes: usize, portion: usize, host: bool) -> anyhow::Result<Option<Arc<dyn crate::backend::Portions>>> {
        if !self.0.sparse || !self.0.budget || self.0.igpu || NO_PORTIONS.load(std::sync::atomic::Ordering::Relaxed) { return Ok(None); }
        Ok(Some(Arc::new(Range::new(&self.0, bytes, portion, host)?)))
    }

    fn set_vram_margin(&self, bytes: usize) { self.0.margin.store(bytes, std::sync::atomic::Ordering::Relaxed) }

    fn reserve_q8(&self, bytes: usize) -> anyhow::Result<bool> {
        if bytes <= (1 << 20) || (self.0.coop_i8 == 0 && !self.0.dp4) { return Ok(false); }
        let mut q8 = self.3.lock().unwrap();
        if q8.0.len() < bytes {
            q8.0 = self.alloc(bytes)?;
            q8.1 = None;
        }
        Ok(true)
    }

    /// `STRATA_KV_HOST` on Vulkan: the K/V cache in host-visible memory (GTT on a discrete AMD card), which the
    /// GPU kernels read over PCIe, so the VRAM it would take is free for experts. There is no CPU decode attention
    /// here (`attn_host` keeps the default): decode runs the usual GPU kernels on the host-backed buffers, which
    /// costs PCIe reads per attended row — little for sparse-attention layers, the whole cache for dense ones.
    /// Unlike `alloc` this takes no margin check: host memory is not VRAM.
    fn alloc_host(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(self.buf(bytes, HOST)?.0) }

    /// Cached host memory only (`HOST[0]`): the CPU experts read it too. None on an iGPU, whose device memory is that
    /// RAM already, and when the heap's budget would keep less than 1 GiB for the driver's own host allocations.
    fn alloc_host_mapped(&self, bytes: usize) -> anyhow::Result<Option<(Buf, *mut u8)>> {
        let m = &self.0.mem;
        let ty = m.memory_types[..m.memory_type_count as usize].iter().find(|t| mem_type_ok(t.property_flags, HOST[0], false));
        let Some(heap) = ty.map(|t| t.heap_index as usize).filter(|_| !self.0.igpu) else { return Ok(None) };
        if self.0.budget && self.0.budget_free(&[heap]) < bytes + (1 << 30) { return Ok(None); }
        self.buf_as(bytes, &HOST[..1], true).map(Some)
    }

    fn in_host_mapped(&self, data: &[u8]) -> bool { self.0.st().home_of(data).is_some() }

    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
        ensure!(off + src.len() <= dst.len(), "htod: {} bytes at {off} into {}", src.len(), dst.len());
        let mut st = self.0.st();
        st.batch_q8_1.clear();
        if st.step_pos.is_some_and(|(a, _)| dst.addr() + off as u64 == a) { st.step_pos = None; }
        // A small copy goes inline into the open command buffer, with no staging round trip and no wait: the next
        // submit (a graph replay or a flush) carries it.
        if !src.is_empty() && src.len() <= 65536 && src.len() % 4 == 0 && st.rec.is_none() && !st.beside {
            let (b, o) = st.find(dst.addr() + off as u64, src.len())?;
            if o % 4 == 0 {
                let cb = self.0.open_cb(&mut st)?;
                self.0.barrier(cb, false);
                unsafe { self.0.dev.cmd_update_buffer(cb, b, o, src) };
                self.0.barrier(cb, false);
                return Ok(());
            }
        }
        // Larger copies fill `staging` front to back and wait only when it is full, so a run of uploads (experts
        // streamed in prefill) overlaps each copy on the GPU with the host filling the next.
        ensure!(st.rec.is_none(), "a host copy while recording a graph");
        // From `alloc_host_mapped` memory the device copies in place: no host copy, no staging, no wait.
        if let Some((s, so)) = st.home_of(src) {
            let (b, o) = st.find(dst.addr() + off as u64, src.len())?;
            let r = [vk::BufferCopy::default().src_offset(so).dst_offset(o).size(src.len() as u64)];
            if st.beside {
                let cb = self.0.topen(&mut st)?;
                unsafe { self.0.dev.cmd_copy_buffer(cb, s, b, &r) };
                st.tbytes += src.len();
                if st.tbytes >= SUBMIT_BYTES { self.0.tsubmit(&mut st)?; }
            } else {
                // Submitted as the copies through `staging` below: before new work piles up behind them, and as soon as
                // a few MB are queued. Else a run of cache swaps waits for the next decode step, which then pays for it.
                if st.cur.is_some() && st.ops != st.copied.0 { self.0.submit(&mut st, None, false)?; }
                let cb = self.0.open_cb(&mut st)?;
                unsafe { self.0.dev.cmd_copy_buffer(cb, s, b, &r) };
                if !st.batch { self.0.barrier(cb, false); }
                st.copied = (st.ops, st.copied.1 + src.len());
                if st.copied.1 >= SUBMIT_BYTES { self.0.submit(&mut st, None, false)?; }
                // Command buffers come back only at a wait, and these copies have no staging that fills up and waits:
                // without one, filling 10 GB of expert slots left 2500 of them in 200 MB of VRAM.
                if !st.batch && st.used.len() >= 64 { self.0.flush(&mut st)?; }
            }
            return Ok(());
        }
        if st.beside {
            for (i, c) in src.chunks(STAGING).enumerate() {
                if st.staged + c.len() > STAGING {
                    // Wrap to the start of the ring, past the copies of the open command buffer.
                    if st.cstaged { self.0.flush(&mut st)?; } else { self.0.tsubmit(&mut st)?; st.staged = 0; }
                }
                let at = st.staged;
                self.0.ring_wait(&mut st, at, c.len())?;
                let (b, o) = st.find(dst.addr() + (off + i * STAGING) as u64, c.len())?;
                unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (st.map + at) as *mut u8, c.len()) };
                let cb = self.0.topen(&mut st)?;
                let r = vk::BufferCopy::default().src_offset(at as u64).dst_offset(o).size(c.len() as u64);
                unsafe { self.0.dev.cmd_copy_buffer(cb, st.staging.0, b, &[r]) };
                st.staged = (at + c.len()).next_multiple_of(256);
                st.tbytes += c.len();
                crate::backend::SIDE_BYTES.fetch_add(c.len() as u64, std::sync::atomic::Ordering::Relaxed);
                if st.tbytes >= SUBMIT_BYTES { self.0.tsubmit(&mut st)?; }
            }
            return Ok(());
        }
        for (i, c) in src.chunks(STAGING).enumerate() {
            if st.staged + c.len() > STAGING { self.0.flush(&mut st)?; }
            // Submit the work recorded so far first, so the GPU runs it while the host fills staging.
            if st.cur.is_some() && st.ops != st.copied.0 { self.0.submit(&mut st, None, false)?; }
            let (b, o) = st.find(dst.addr() + (off + i * STAGING) as u64, c.len())?;
            let at = st.staged;
            self.0.ring_wait(&mut st, at, c.len())?;
            unsafe { std::ptr::copy_nonoverlapping(c.as_ptr(), (st.map + at) as *mut u8, c.len()) };
            let cb = self.0.open_cb(&mut st)?;
            let r = vk::BufferCopy::default().src_offset(at as u64).dst_offset(o).size(c.len() as u64);
            unsafe { self.0.dev.cmd_copy_buffer(cb, st.staging.0, b, &[r]) };
            // Inside `batch` the copy may overlap the dispatches after it; the batch ends with a barrier.
            if !st.batch { self.0.barrier(cb, false); }
            st.staged = (at + c.len()).next_multiple_of(256);
            st.cstaged = true;
            st.copied = (st.ops, st.copied.1 + c.len());
            if st.copied.1 >= SUBMIT_BYTES { self.0.submit(&mut st, None, false)?; }
        }
        Ok(())
    }

    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
        ensure!(off + dst.len() <= src.len(), "dtoh: {} bytes at {off} from {}", dst.len(), src.len());
        let mut st = self.0.st();
        for (i, c) in dst.chunks_mut(STAGING).enumerate() {
            let (b, o) = st.find(src.addr() + (off + i * STAGING) as u64, c.len())?;
            self.0.ring_wait(&mut st, 0, c.len())?;  // transfer-queue copies may still read staging
            let cb = self.0.cb(&mut st)?;
            let r = vk::BufferCopy::default().src_offset(o).size(c.len() as u64);
            unsafe { self.0.dev.cmd_copy_buffer(cb, b, st.staging.0, &[r]) };
            self.0.barrier(cb, true);
            self.0.flush(&mut st)?;
            unsafe { std::ptr::copy_nonoverlapping(st.map as *const u8, c.as_mut_ptr(), c.len()) };
        }
        Ok(())
    }

    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
        ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod: {bytes} bytes out of range");
        if bytes == 0 { return Ok(()); }
        let mut st = self.0.st();
        st.batch_q8_1.clear();
        let (s, so) = st.find(src.addr() + src_off as u64, bytes)?;
        let (d, d_o) = st.find(dst.addr() + dst_off as u64, bytes)?;
        let cb = self.0.cb(&mut st)?;
        unsafe { self.0.dev.cmd_copy_buffer(cb, s, d, &[vk::BufferCopy::default().src_offset(so).dst_offset(d_o).size(bytes as u64)]) };
        if !st.batch { self.0.barrier(cb, false); }
        Ok(())
    }

    fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
        // Only `dst`'s own bytes: it may be a slice of a larger buffer (the prefill slab at the top of the expert
        // arena under --chunk dynamic), and filling the whole buffer wiped the resident experts.
        let len = dst.len();
        if len == 0 { return Ok(()); }
        let tail = len % 4;
        {
            let mut st = self.0.st();
            st.batch_q8_1.clear();
            let (b, o) = st.find(dst.addr(), len)?;
            ensure!(o % 4 == 0, "memset: offset {o} is not 4-byte aligned");
            if len >= 4 {
                let cb = self.0.cb(&mut st)?;
                fill_zero(&self.0.dev, cb, b, o, (len - tail) as u64);
                self.0.barrier(cb, false);
            }
        }
        if tail > 0 { self.htod(&[0u8; 3][..tail], dst, len - tail)?; }
        Ok(())
    }

    /// Free from the kernel's counters when a discrete card matches one in sysfs (`drm_free`), else from
    /// `VK_EXT_memory_budget` when the driver has it, else the heap size less this backend's buffers.
    /// On an iGPU (e.g. AMD Radeon 890M), `Inner::buffer` falls back from the small BIOS DEVICE_LOCAL carveout to the
    /// unified HOST (GTT) heap, so sum all unique DEVICE+HOST heaps and cap `free` by available host RAM to avoid OOM.
    fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        let m = &self.0.mem;
        let heaps = if self.0.igpu {
            igpu_heaps(m)
        } else {
            device_local_heaps(m)
        };
        anyhow::ensure!(!heaps.is_empty(), "no device-local heap");
        let total: usize = heaps.iter().map(|&h| m.memory_heaps[h].size as usize).fold(0usize, usize::saturating_add);
        let add_freed = if crate::backend::margin_floor() { self.0.freed.sum_at(std::time::Instant::now()) } else { 0 };
        // The iGPU's sysfs figure is the BIOS carve-out, not its free space (that is GTT), so it keeps the budget path.
        let free = if !self.0.budget {
            total.saturating_sub(fallback_used_bytes(&self.0.st().bufs, &heaps))
        } else if self.0.igpu {
            self.0.budget_free(&heaps).saturating_add(add_freed)
        } else {
            self.0.free_now().saturating_add(add_freed)
        };
        let free = if self.0.igpu {
            let capped = crate::memory::available_ram().map_or(free, |avail| free.min(avail as usize));
            capped.min(total)
        } else {
            free.min(total)
        };
        Ok((free, total))
    }

    fn freed_recent(&self) -> usize { self.0.freed.sum_at(std::time::Instant::now()) }
    fn free_now(&self) -> Option<usize> { (self.0.budget && !self.0.igpu).then(|| self.0.free_now()) }
    /// `VK_EXT_memory_budget`'s usage of the device-local heaps (not on an iGPU).
    fn mem_used(&self) -> Option<usize> {
        if !self.0.budget || self.0.igpu { return None; }
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.0.instance.get_physical_device_memory_properties2(self.0.pd, &mut p) };
        let _ = p;
        Some(device_local_heaps(&self.0.mem).iter().map(|&h| b.heap_usage[h] as usize).sum())
    }
    fn is_uma(&self) -> bool { self.0.igpu }
    fn sync(&self) -> anyhow::Result<()> { self.0.flush(&mut self.0.st()) }
    fn dump_prof(&self) {
        let mut st = self.0.st();
        let _ = self.0.flush(&mut st);
        if let Some((_, _, tot)) = &mut st.prof {
            if tot.is_empty() { return; }
            let scale = self.0.ts_period as f64;
            let mut v: Vec<_> = tot.iter().map(|(k, &val)| (k.clone(), val)).collect();
            v.sort_by_key(|x| std::cmp::Reverse(x.1.0));
            let all: f64 = v.iter().filter(|(k, _)| k.as_str() != "_barrier_gap").map(|x| x.1.0 as f64 * scale).sum();
            eprintln!("vulkan prof (timestampPeriod = {:.2} ns, active kernel sum = {:.2} ms):", self.0.ts_period, all / 1e6);
            for (n, (ticks, c)) in v {
                let ns = ticks as f64 * scale;
                eprintln!("prof {n:24} {:9.2} ms {:5.1}% {c:7} calls {:8.2} us", ns / 1e6, ns * 100.0 / all.max(1.0), ns / 1e3 / c.max(1) as f64);
            }
            tot.clear();
        }
    }

    fn batch_overlaps(&self) -> bool { true }

    /// A reusable command buffer per key, submitted without waiting. `STRATA_NO_GRAPH` runs `f` every time instead.
    fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        struct BatchGuard<'a> { inner: &'a Inner, prev: bool, active: bool }
        impl Drop for BatchGuard<'_> {
            fn drop(&mut self) {
                if self.active {
                    let mut st = self.inner.st();
                    st.batch = self.prev;
                    if !self.prev { st.batch_xq_used = false; }
                    st.batch_q8_1.clear();
                    if !self.prev { st.batch_xq_used = false; }
                }
            }
        }
        let prev = {
            let mut st = self.0.st();
            st.batch_q8_1.clear();
            let prev = std::mem::replace(&mut st.batch, true);
            if !prev { st.batch_xq_used = false; }
            prev
        };
        let mut guard = BatchGuard { inner: &self.0, prev, active: true };
        let r = f();
        let mut st = self.0.st();
        st.batch = prev;
        if !prev { st.batch_xq_used = false; }
        st.batch_q8_1.clear();
        if !prev { st.batch_xq_used = false; }
        guard.active = false;
        if !prev {
            let cb = self.0.cb(&mut st)?;
            self.0.barrier(cb, false);
        }
        r
    }
    fn beside_overlaps(&self) -> bool { self.0.tq.is_some() }
    fn stalled(&self) -> bool {
        let mut st = self.0.st();
        if !std::mem::take(&mut st.stalled) { return false; }
        // SAFETY: the error word is host-mapped for the backend's life, and nothing runs since the wait that saw it raised.
        unsafe { (st.err.2 as *mut u32).write_volatile(0) };
        st.need_cond = false;
        true
    }
    /// With a transfer queue: the work so far is submitted, the copies of `f` go to the transfer queue after it, and
    /// `f`'s dispatches are submitted without waiting for them; the compute submit after the next `beside` waits for them.
    fn beside_active(&self) -> bool { self.0.tq.is_some() && self.0.st().beside }

    fn beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return f(); }
        let prev = {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "beside inside a graph or batch");
            self.0.submit(&mut st, None, false)?;
            st.bwait = st.cval;
            std::mem::replace(&mut st.beside, true)
        };
        struct Off<'a>(&'a Inner, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.st().beside = self.1; }
        }
        let r = {
            let _off = Off(&self.0, prev);
            f()
        };
        let mut st = self.0.st();
        self.0.tsubmit(&mut st)?;
        self.0.submit(&mut st, None, false)?;
        let tv = st.tval;
        st.twait = st.twait.max(std::mem::replace(&mut st.tlag, tv));
        r
    }
    fn kick(&self) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if st.rec.is_some() || st.batch || st.beside { return Ok(()); }
        self.0.submit(&mut st, None, false)
    }
    fn kick_signal(&self) -> anyhow::Result<Option<HostSignal>> {
        let mut st = self.0.st();
        check_readback(st.rec.is_some(), st.batch, st.beside, st.cur.is_some() || !st.queued.is_empty())?;
        // Include queued command buffers too. All HOST, BAR and BAR_AMD choices require
        // HOST_COHERENT, so the host needs no mapped-range invalidation after the wait.
        let cb = self.0.open_cb(&mut st)?;
        self.0.barrier(cb, true);
        self.0.submit(&mut st, None, false)?;
        let value = std::num::NonZeroU64::new(st.cval).ok_or_else(|| anyhow::anyhow!("missing compute signal"))?;
        Ok(Some(HostSignal { timeline: self.0.timeline.clone(), value }))
    }
    fn signal_waiter(&self) -> Option<SignalWaiter> {
        let inner = Arc::clone(&self.0);
        Some(Arc::new(move |signal| inner.wait_signal(signal)))
    }
    /// With a transfer queue the copies go there, a `vkCmdCopyBuffer` with all regions of one pair of buffers, after
    /// the compute submit `side_waits` named; else `htod`s in order.
    fn htod_side_many(&self, copies: &[(&[u8], u64)]) -> anyhow::Result<()> {
        if self.0.tq.is_none() {
            for &(s, d) in copies { self.htod(s, &Buf::new(d, s.len(), ()), 0)?; }
            return Ok(());
        }
        let mut st = self.0.st();
        st.batch_q8_1.clear();
        ensure!(!st.beside, "htod_side_many inside beside");
        let mut runs: Vec<((vk::Buffer, vk::Buffer), Vec<vk::BufferCopy>)> = vec![];
        let mut bytes = 0;
        for &(s, d) in copies {
            let Some((sb, so)) = st.home_of(s) else { anyhow::bail!("htod_side_many: a source outside alloc_host_mapped memory") };
            let (db, d_o) = st.find(d, s.len())?;
            let r = vk::BufferCopy::default().src_offset(so).dst_offset(d_o).size(s.len() as u64);
            match runs.last_mut() { Some(x) if x.0 == (sb, db) => x.1.push(r), _ => runs.push(((sb, db), vec![r])) }
            bytes += s.len();
        }
        let cb = self.0.topen(&mut st)?;
        for ((sb, db), rs) in &runs { unsafe { self.0.dev.cmd_copy_buffer(cb, *sb, *db, rs) }; }
        crate::backend::SIDE_BYTES.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
    fn copies_in_place(&self, data: &[u8]) -> bool { self.0.st().home_of(data).is_some() }
    /// The compute work queued so far is submitted; the mark is the value it signals on `csem`.
    fn main_mark(&self) -> anyhow::Result<usize> {
        let mut st = self.0.st();
        ensure!(st.rec.is_none() && !st.batch && !st.beside, "main_mark inside a graph, batch or beside");
        let _ = self.0.cb(&mut st)?;
        self.0.submit(&mut st, None, false)?;
        Ok(st.cval as usize)
    }
    /// The next compute submit waits for the transfer queue to reach mark `m` (`side_mark`).
    fn main_waits(&self, m: usize) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return Ok(()); }
        let mut st = self.0.st();
        st.twait = st.twait.max(m as u64);
        Ok(())
    }
    /// The next transfer submit starts after compute submit `m` (`main_mark`).
    fn side_waits(&self, m: usize) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return Ok(()); }
        let mut st = self.0.st();
        st.bwait = m as u64;
        Ok(())
    }
    /// The open transfer command buffer is submitted; the mark is the value it signals on `tsem`.
    fn side_mark(&self) -> anyhow::Result<usize> {
        if self.0.tq.is_none() { return Ok(0); }
        let mut st = self.0.st();
        self.0.tsubmit(&mut st)?;
        Ok(st.tval as usize)
    }
    fn beside_join(&self) -> anyhow::Result<()> {
        if self.0.tq.is_none() { return Ok(()); }
        let mut st = self.0.st();
        st.twait = st.twait.max(st.tval);
        st.tlag = 0;
        Ok(())
    }
    fn copy_beside_overlaps(&self) -> bool { self.0.tq.is_some() && std::env::var_os("STRATA_VK_NO_COPY_BESIDE").is_none() }
    fn async_copy_capability(&self) -> crate::backend::AsyncCopyCapability {
        if self.copy_beside_overlaps() {
            crate::backend::AsyncCopyCapability::DedicatedCopyQueue
        } else {
            crate::backend::AsyncCopyCapability::SingleQueueGpuAsync
        }
    }
    fn copy_waits(&self, main_mark: usize) -> anyhow::Result<()> {
        if !self.copy_beside_overlaps() { return Ok(()); }
        let mut st = self.0.st();
        st.copy_bwait = st.copy_bwait.max(main_mark as u64);
        Ok(())
    }
    fn copy_beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if !self.copy_beside_overlaps() { return f(); }
        {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "copy_beside inside a graph or batch");
            self.0.submit(&mut st, None, false)?;
            st.copy_bwait = st.copy_bwait.max(st.cval);
        }
        self.copy_independent(f)
    }
    fn copy_independent(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if !self.copy_beside_overlaps() { return f(); }
        let (prev, prev_tval) = {
            let mut st = self.0.st();
            ensure!(st.rec.is_none() && !st.batch, "copy_independent inside a graph or batch");
            st.bwait = std::mem::take(&mut st.copy_bwait);
            (std::mem::replace(&mut st.beside, true), st.tval)
        };
        struct Off<'a>(&'a Inner, bool);
        impl Drop for Off<'_> {
            fn drop(&mut self) { self.0.st().beside = self.1; }
        }
        let r = {
            let _off = Off(&self.0, prev);
            f()
        };
        let mut st = self.0.st();
        let tsub = self.0.tsubmit(&mut st);
        st.bwait = 0;
        if st.tval > prev_tval {
            st.cwait = st.cwait.max(st.tval);
        }
        if r.is_err() || tsub.is_err() {
            // Drain outstanding queue work on partial submission errors before returning control.
            let _ = self.0.flush(&mut st);
        }
        r?;
        tsub
    }
    fn copy_join(&self) -> anyhow::Result<()> {
        if !self.copy_beside_overlaps() { return Ok(()); }
        let mut st = self.0.st();
        let tv = st.cwait;
        if tv > 0 {
            // Submit any already-recorded compute first so only ops queued AFTER copy_join depend on `tv`.
            self.0.submit(&mut st, None, false)?;
            st.twait = st.twait.max(tv);
            st.cwait = 0;
        }
        Ok(())
    }
    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        let mut st = self.0.st();
        st.batch_q8_1.clear();
        if let Some(&g) = st.graphs.get(&key) { return self.0.enqueue_cb(&mut st, Some(g)); }
        if std::env::var_os("STRATA_NO_GRAPH").is_some() { drop(st); return f(); }
        let c = unsafe { self.0.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(st.gpool)
            .command_buffer_count(1)) }?[0];
        unsafe { self.0.dev.begin_command_buffer(c, &vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::SIMULTANEOUS_USE)) }?;
        st.rec = Some(c);
        if st.need_cond { self.0.cond_on(&mut st, c); }
        drop(st);
        let r = f();
        let mut st = self.0.st();
        st.rec = None;
        st.batch_q8_1.clear();
        self.0.end_cond(&mut st, c);
        unsafe { self.0.dev.end_command_buffer(c) }?;
        if let Err(e) = r { unsafe { self.0.dev.free_command_buffers(st.gpool, &[c]) }; return Err(e); }
        st.graphs.insert(key, c);
        self.0.enqueue_cb(&mut st, Some(c))
    }
    fn graph_drop(&self, key: u64) -> anyhow::Result<()> {
        let mut st = self.0.st();
        let Some(c) = st.graphs.remove(&key) else { return Ok(()) };
        // The buffer may still be queued or running.
        self.0.flush(&mut st)?;
        unsafe { self.0.dev.free_command_buffers(st.gpool, &[c]) };
        Ok(())
    }
    fn graph_clear(&self) -> anyhow::Result<()> {
        let mut st = self.0.st();
        if st.graphs.is_empty() { return Ok(()) }
        self.0.flush(&mut st)?;
        let cs: Vec<_> = st.graphs.drain().map(|(_, c)| c).collect();
        unsafe { self.0.dev.free_command_buffers(st.gpool, &cs) };
        Ok(())
    }

    fn moe_mailbox_optional(&self) -> bool { true }
    fn moe_explicit_handoff(&self) -> bool { self.0.explicit_handoff }
    fn verify_rows(&self) -> usize { crate::cpu_worker::TMAX }

    /// Explicit handoff waits for route completion before the CPU reads the mailbox.
    /// Prefer cached host memory on request to avoid CPU readback across the BAR.
    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
        let flags = if self.0.amd_coherent { BAR_AMD } else if self.0.host_mailbox { HOST } else { BAR };
        let (b, p) = self.buf(4 * words.max(1), flags)?;
        Ok((b, p.cast()))
    }
    fn preflight(&self, types: &[GgmlType], verbose: bool) -> anyhow::Result<()> { Vk::preflight(self, types, verbose) }
    fn kv_words(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.0.kv_k_mode, n, hd)
    }
    fn kv_words_v(&self, n: usize, hd: usize) -> usize {
        crate::cuda::kv_mode_words(self.0.kv_v_mode, n, hd)
    }

    fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm_raw(ty, rows, cols, tiles, n_tiles, 0, 0, x, x_stride, n_x, xrow, y, y_stride, act, 1.0f32)
    }
    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        if act == 0 && self.gemm_h(w, n, x, x_stride, y, y_stride)? { return Ok(()); }
        self.gemm_raw(w.ty, w.rows, w.cols, 0, n.div_ceil(128), w.ptr, n, x, x_stride, n, 0, y, y_stride, act, w.scale)
    }
    fn int8_gemm(&self, ty: GgmlType) -> bool { Vk::mmq(self, ty) }

    fn prequant_gemm_x(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize) -> anyhow::Result<()> {
        let mut q8 = self.q8_mutex(n, w.cols).lock().unwrap();
        self.q8_x(&mut q8, w.ty, w.cols, n, x, x_stride)?;
        Ok(())
    }
    fn prefetch(&self, addr: u64, bytes: usize, sink: u64) -> anyhow::Result<()> {
        ensure!(addr % 16 == 0 && sink != 0, "prefetch: unaligned buffer {addr:#x}");
        let n = bytes / 16;
        if n == 0 { return Ok(()); }
        self.run("prefetch", &[], [n.div_ceil(256).min(4096), 1, 1], &[&addr, &sink, &(n as u32)])
    }
    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()> { self.gemvq(w, x, 0, 0, y, 0, 1) }
    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        self.gemvq(w, x, x_stride, 0, y, y_stride, nt)
    }
    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()> {
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemvn: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, mut spec) = (gemv_cols(self.0.llama, w.ty, w.cols)?, [&self.wspec(w.ty)[..], &[nt as u32]].concat());
        if w.ty == GgmlType::MXFP8 && self.0.gfx11 && self.0.llama == 0 && crate::nemochonk::forward::fast() {
            // Keep the reordered sums on RDNA in fast mode. On NVIDIA they exceed the BF16 comparison tolerance.
            // Two rows a subgroup and 8 subgroups a workgroup; a few-row matrix (a latency-bound call) one row a
            // workgroup, to spread over more of the GPU.
            let (wpb, r) = if w.rows >= 2048 { (8, 2) } else { (1, 1) };
            let spec = [&spec[..], &[32 * wpb as u32, r as u32]].concat();
            return self.run("gemv_f8", &spec, [w.rows.div_ceil(wpb * r), 1, 1], &[&w.ptr, &x, &y, &(x_stride as u32), &(y_stride as u32), &nc, &(w.rows as u32), &w.scale]);
        }
        if w.ty.float_x() || self.mellum_q8_float_gemv(w.ty, w.cols, nt) {
            // Rows per workgroup as CUDA gemv_cfg: 8 for tall matrices, else 1 (hc_attn_up 10240 x 320).
            let wpb = if w.rows >= 4096 { 8 } else { 1 };
            let xs = x_stride.max(w.cols);
            spec.push(32 * wpb as u32);
            // Every activation row must start at a 16-byte boundary. The default specialization uses scalar loads.
            if x % 16 == 0 && xs % 4 == 0 { spec.push(1); }
            self.invalidate_batch_q8_1_overlap(y, f32_span_bytes(nt, y_stride.max(w.rows), w.rows));
            return self.run("gemv_f", &spec, [w.rows.div_ceil(wpb), 1, 1], &[&w.ptr, &x, &y, &(xs as u32), &(y_stride.max(w.rows) as u32), &nc, &(w.rows as u32), &w.scale]);
        }
        let xq = if xq != 0 && !mellum_q8_1_input(self.6, w.ty) { xq } else {
            ensure!(nt * w.cols * 9 / 8 <= XQ, "gemv: {nt} x {} inputs do not fit the quantized-x buffer", w.cols);
            self.quant_projection(w.ty, x, x_stride.max(w.cols), w.cols, nt)?;
            self.1.addr()
        };
        let split = self.gemv_split(w.rows, w.cols);
        let spec = if split > 1 { [&spec[..], &[split]].concat() } else { spec };
        self.invalidate_batch_q8_1_overlap(y, f32_span_bytes(nt, y_stride.max(w.rows), w.rows));
        self.run("gemv_q", &spec, [w.rows.div_ceil(8 / split as usize), 1, 1], &[&w.ptr, &xq, &y, &0u64, &0u64, &0u64, &(y_stride as u32), &(w.rows as u32), &0u32, &nc, &w.scale, &1.0f32, &0.0f32])
    }
    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        if a.ty != b.ty || a.cols != b.cols || a.ty.float_x() || self.mellum_q8_float_gemv(a.ty, a.cols, nt) {
            self.gemvq(a, x, x_stride, xq, ya, a.rows, nt)?;
            return self.gemvq(b, x, x_stride, xq, yb, b.rows, nt);
        }
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemvq2: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, a.ty, a.cols)?, [&self.wspec(a.ty)[..], &[nt as u32]].concat());
        let xq = if xq != 0 && !mellum_q8_1_input(self.6, a.ty) { xq } else {
            ensure!(nt * a.cols * 9 / 8 <= XQ, "gemvq2: {nt} x {} inputs do not fit the quantized-x buffer", a.cols);
            self.quant_projection(a.ty, x, x_stride, a.cols, nt)?;
            self.1.addr()
        };
        let split = self.gemv_split(a.rows + b.rows, a.cols);
        let spec = if split > 1 { [&spec[..], &[split]].concat() } else { spec };
        self.invalidate_batch_q8_1_overlap(ya, f32_span_bytes(nt, a.rows, a.rows));
        self.invalidate_batch_q8_1_overlap(yb, f32_span_bytes(nt, b.rows, b.rows));
        self.run("gemv_q", &spec, [(a.rows + b.rows).div_ceil(8 / split as usize), 1, 1],
            &[&a.ptr, &xq, &ya, &b.ptr, &yb, &0u64, &(a.rows as u32), &(a.rows as u32), &(b.rows as u32), &nc, &a.scale, &b.scale, &0.0f32])
    }
    fn gemvq2_silu(&self, a: &GpuTensor, b: &GpuTensor, x: u64, xq: u64, ya: u64, yb: u64, sc: f32, nt: usize) -> anyhow::Result<bool> {
        if a.ty != b.ty || a.cols != b.cols || a.ty.float_x() || sc == 0.0 || !(1..=crate::cpu_worker::TMAX).contains(&nt) {
            return Ok(false);
        }
        let Ok(nc) = gemv_cols(self.0.llama, a.ty, a.cols) else { return Ok(false); };
        let spec = [&self.wspec(a.ty)[..], &[nt as u32]].concat();
        let xq = if xq != 0 { xq } else {
            if nt * a.cols * 9 / 8 > XQ { return Ok(false); }
            self.quant_xq(x, a.cols, a.cols, nt, self.1.addr())?;
            self.1.addr()
        };
        let split = self.gemv_split(a.rows + b.rows, a.cols);
        let spec = if split > 1 { [&spec[..], &[split]].concat() } else { spec };
        self.invalidate_batch_q8_1_overlap(ya, f32_span_bytes(nt, a.rows, a.rows));
        self.invalidate_batch_q8_1_overlap(yb, f32_span_bytes(nt, b.rows, b.rows));
        self.run("gemv_q", &spec, [(a.rows + b.rows).div_ceil(8 / split as usize), 1, 1],
            &[&a.ptr, &xq, &ya, &b.ptr, &yb, &0u64, &(a.rows as u32), &(a.rows as u32), &(b.rows as u32), &nc, &a.scale, &b.scale, &sc])?;
        Ok(true)
    }
    fn supports_gemv_rows(&self) -> bool { true }
    fn gemv_rows(&self, w: &GpuTensor, x: u64, ids: u64, n_rows: usize, y: u64) -> anyhow::Result<()> {
        self.gemv_rows_n(w, x, w.cols, 0, ids, n_rows, y, 1)
    }
    fn gemv_rows_n(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, ids: u64, n_rows: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        ensure!(!w.ty.float_x(), "gemv_rows: float weights unsupported");
        ensure!((1..=crate::cpu_worker::TMAX).contains(&nt), "gemv_rows_n: {nt} inputs (1 to {})", crate::cpu_worker::TMAX);
        let (nc, spec) = (gemv_cols(self.0.llama, w.ty, w.cols)?, [&self.wspec(w.ty)[..], &[nt as u32]].concat());
        let xq = if xq != 0 && !mellum_q8_1_input(self.6, w.ty) { xq } else {
            ensure!(nt * w.cols * 9 / 8 <= XQ, "gemv_rows: {nt} x {} do not fit quantized-x buffer", w.cols);
            self.quant_projection(w.ty, x, x_stride.max(w.cols), w.cols, nt)?;
            self.1.addr()
        };
        self.invalidate_batch_q8_1_overlap(y, f32_span_bytes(nt, n_rows, n_rows));
        self.run("gemv_q", &spec, [n_rows.div_ceil(8), 1, 1], &[&w.ptr, &xq, &y, &0u64, &0u64, &ids, &(n_rows as u32), &(n_rows as u32), &0u32, &nc, &w.scale, &1.0f32, &0.0f32])
    }
    fn moe_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()> {
        self.moe_gemv_nm(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq, k / xg.max(1), false)
    }
    fn moe_gemv_dup(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, max_dup: usize) -> anyhow::Result<()> {
        self.moe_gemv_nm(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq, max_dup, false)
    }
    fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> anyhow::Result<()> {
        self.run("dequant", &self.wspec(w.ty), [rows, 1, 1], &[&w.ptr, &out, &gemv_cols(0, w.ty, w.cols)?, &w.scale])
    }
    fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()> {
        self.run("quant_xq", &[self.0.llama], [n.div_ceil(256), nt, 1], &[&x, &out, &0u64, &(x_stride as u32), &(n as u32)])
    }
    // The SwiGLU computed while quantizing x for the GEMV: one dispatch fewer (on CUDA a separate quantization lost).
    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
        self.run("swiglu_q", &[self.0.llama], [n.div_ceil(256), rows, 1], &[&g, &xq, &u, &(n as u32), &(n as u32)])?;
        Ok(xq)
    }
    fn rms_norm(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.rms_norm_q(x, x_stride, w, out, out_stride, n, rows, eps, 0, 0)
    }
    fn rms_norm_q(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32, xq: u64, res: u64) -> anyhow::Result<()> {
        self.run("rms_norm", &[self.0.llama, (res != 0) as u32, 0, 0], [rows, 1, 1], &[&x, &w, &out, &xq, &(x_stride as u32), &(out_stride as u32), &(n as u32), &eps, &0u64, &0f64, &0u32, &0u32, &res, &0u64, &0u64, &0u64, &0u64])
    }
    /// All `hc` streams of `nt` tokens in one dispatch (fused `hc_write_norm` with optional inline `xq`).
    fn rms_norm_streams(&self, x: u64, w: u64, out: u64, n: usize, hc: usize, nt: usize, eps: f32, xq: u64) -> anyhow::Result<()> {
        if hc == 0 || nt == 0 { return Ok(()); }
        let inline_xq = xq != 0 && n % 32 == 0 && (self.0.llama == 0 || n % 256 == 0);
        let q = if inline_xq { xq } else { 0u64 };
        self.run("hc_write_norm", &[self.0.llama], [hc, nt, 1],
            &[&x, &0u64, &0u64, &w, &out, &q, &0u64, &(n as u32), &(hc as u32), &0u32, &eps])?;
        if xq != 0 && !inline_xq { self.quant_xq(out, hc * n, hc * n, nt, xq)?; }
        Ok(())
    }
    fn rms_norm_rope(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rms_norm_rope_kv(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, 0, 0, 0)
    }
    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        self.rope_rows(x, x_stride, w, out, n, rows, eps, per, n_rot, step, base, v, kc, vc, 0)
    }
    fn kv_rows(&self) -> bool { self.0.llama == 0 }  // attn_decode_llama has no kvt
    fn rms_norm_rope_qk_rows(&self, q: u64, q_stride: usize, qw: u64, qo: u64, nh: usize, k: u64, kw: u64, ko: u64, nkv: usize, hd: usize, eps: f32, n_rot: usize,
                             step: u64, base: f32, v: u64, kvt: u64, nt: usize) -> anyhow::Result<()> {
        self.rope_rows(q, q_stride, qw, qo, hd, nt * nh, eps, nh, n_rot, step, base, 0, 0, 0, kvt)?;
        self.rope_rows(k, hd, kw, ko, hd, nt * nkv, eps, nkv, n_rot, step, base, v, 0, 0, kvt)
    }
    fn attn_rows(&self, q: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize, sink: u64, win: usize, kvt: u64, splits: usize) -> anyhow::Result<()> {
        self.attn(q, 0, 0, qg, out, part, step, nh, nkv, hd, scale, 0, nt, 0, 0, 0, sink, win, kvt, splits, None)
    }
    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()> {
        // One workgroup per row reads 1 MB (a 248320-token vocabulary) in ~25 us; 64 per row share it. The partials go
        // to the quantized-x scratch buffer, which no op reads before writing it.
        ensure!(rows * 64 * 8 <= XQ, "argmax_rows: {rows} rows");
        let part = self.1.addr();
        self.run("argmax_rows", &[0, 0], [64, rows, 1], &[&x, &part, &out, &(n as u32)])?;
        self.run("argmax_rows", &[0, 1], [rows, 1, 1], &[&x, &part, &out, &(n as u32)])
    }
    fn topk_rows(&self, x: u64, n: usize, rows: usize, k: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        const PARTS: usize = 32;
        const MAX_K: usize = 32;
        const MAX_ROWS: usize = 32;
        const PART_OFF: usize = 65536;
        if k == 0 || k > n || k > MAX_K || rows == 0 || rows > MAX_ROWS || n == 0 || n > i32::MAX as usize {
            return Ok(None);
        }
        let n_out = rows * k;
        if n_out * 8 > PART_OFF || PART_OFF + rows * PARTS * k * 8 > XQ {
            return Ok(None);
        }
        let out = self.1.addr();
        let part = out + PART_OFF as u64;
        self.run("topk_rows", &[0, 0], [PARTS, rows, 1], &[&x, &part, &out, &(n as u32), &(k as u32)])?;
        self.run("topk_rows", &[0, 1], [rows, 1, 1], &[&x, &part, &out, &(n as u32), &(k as u32)])?;
        let mut raw = [[0i32; 2]; MAX_ROWS * MAX_K];
        let dst = unsafe { std::slice::from_raw_parts_mut(raw.as_mut_ptr().cast::<u8>(), n_out * 8) };
        self.dtoh(&self.1, 0, dst)?;
        let mut res = Vec::with_capacity(n_out);
        for &[vb, idx] in &raw[..n_out] {
            if idx < 0 || (idx as usize) >= n {
                return Ok(None);
            }
            let v = f32::from_bits(vb as u32);
            if !v.is_finite() {
                return Ok(None);
            }
            res.push((idx as u32, v));
        }
        Ok(Some(res))
    }
    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        self.run("l2_norm", &[], [rows, 1, 1], &[&x, &(n as u32), &(per as u32), &(stride as u32), &eps])
    }
    fn rope_table(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, fr: u64, gain: f32) -> anyhow::Result<()> {
        ensure!(per > 0 && heads % per == 0 && n_rot > 0 && n_rot <= stride && n_rot % 2 == 0, "invalid prepared RoPE shape");
        self.run("rope_table", &[], [heads / per, 1, 1], &[&x, &step, &fr, &(stride as u32), &(per as u32), &(n_rot as u32), &gain])
    }
    fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()> {
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("rope_neox", &[], [heads / per, 1, 1], &[&x, &step, &Ts(ts, self.0.fp64), &(stride as u32), &(per as u32), &(n_rot as u32), &(lo as u32), &(hi as u32), &0u32, &0u32, &0u32, &0u32, &0u32])
    }
    fn rope_interleaved(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, pos: u64, base: f32, sections: [usize; 4], inc: [bool; 4]) -> anyhow::Result<()> {
        let [t, y, z, _] = sections.map(|n| n as u32);
        let period = sections.iter().sum::<usize>() as u32;
        let mask = inc.iter().enumerate().fold(0u32, |m, (i, &v)| m | ((v as u32) << i));
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("rope_neox", &[], [heads / per, 1, 1], &[&x, &pos, &Ts(ts, self.0.fp64), &(stride as u32), &(per as u32), &(n_rot as u32), &0u32, &((n_rot / 2) as u32), &t, &y, &z, &period, &mask])
    }
    fn add(&self, x: u64, y: u64, n: usize) -> anyhow::Result<()> { self.run("add", &[], [n.div_ceil(256), 1, 1], &[&x, &y, &(n as u32)]) }
    fn swiglu(&self, g: u64, u: u64, n: usize) -> anyhow::Result<()> { self.run("swiglu", &[], [n.div_ceil(256), 1, 1], &[&g, &u, &(n as u32)]) }
    fn relu_sqr(&self, x: u64, n: usize, lim: f32) -> anyhow::Result<()> {
        // Elementwise: launches of at most 65535 workgroups (the guaranteed grid size) in turn.
        const STEP: usize = 65535 * 256;
        for at in (0..n).step_by(STEP) { self.run("relu_sqr", &[], [(n - at).min(STEP).div_ceil(256), 1, 1], &[&(x + 4 * at as u64), &((n - at).min(STEP) as u32), &lim])?; }
        Ok(())
    }
    // The `moe_f8` variant with tiles of 256 rows sets the shared memory asked of the device.
    fn moe_f8_ok(&self) -> bool {
        self.0.coop_f8 && spv_smem::shared_bytes("moe_f8_256", &[], 0).is_ok_and(|b| b <= self.0.smem_limit)
    }
    fn quant_f8(&self, x: u64, xs: usize, f16: bool, idx: u64, cols: usize, n: usize, q: u64, qs: usize, s: u64) -> anyhow::Result<()> {
        ensure!(self.0.coop_f8 && cols % 4 == 0 && xs % 4 == 0 && qs % 4 == 0 && qs >= 2 * cols && n <= 65535, "quant_f8: {n} rows of {cols}");
        if n == 0 { return Ok(()); }
        self.run("quant_f8", &[], [n, 1, 1], &[&x, &q, &s, &idx, &(cols as u32), &(xs as u32), &((qs / 4) as u32), &(f16 as u32)])
    }
    fn moe_f8(&self, tiles: u64, n_tiles: usize, big: bool, rows: usize, cols: usize, x: u64, xs: usize, s: u64, xrow: u64, y: u64, ys: usize, lim: Option<f32>) -> anyhow::Result<()> {
        ensure!(self.moe_f8_ok() && cols % 64 == 0 && xs % 16 == 0 && xs >= 2 * cols && rows % 8 == 0 && ys % 8 == 0 && n_tiles <= 65535, "moe_f8: {rows} x {cols}, {n_tiles} tiles");
        if n_tiles == 0 { return Ok(()); }
        let (act, lim) = (lim.is_some() as u32, lim.unwrap_or(0.0));
        let args: [&dyn Arg; 11] = [&tiles, &x, &s, &xrow, &y, &(xs as u32), &(ys as u32), &(rows as u32), &((cols / 64) as u32), &act, &lim];
        self.run(if big { "moe_f8_256" } else { "moe_f8" }, &[], [rows.div_ceil(128), n_tiles, 1], &args)
    }
    fn nemo_dev_route_ok(&self) -> bool {
        // Without device-coherent memory the card caches the mailbox, and without conditional rendering a combine that gave up on
        // the CPU worker has no way back.
        self.moe_f8_ok() && !self.0.amd_plain && self.0.cr.is_some() && !self.0.st().no_cond
    }
    fn moe_f8_cols_ok(&self) -> bool {
        self.moe_f8_ok() && spv_smem::shared_bytes("moe_f8_256_col", &[], 0).is_ok_and(|b| b <= self.0.smem_limit)
    }
    fn moe_f8_cols(&self, tiles: u64, n_tiles: usize, big: bool, rows: usize, cols: usize, x: u64, xs: usize, s: u64, xrow: u64, y: u64, ys: usize) -> anyhow::Result<()> {
        ensure!(self.moe_f8_cols_ok() && cols % 64 == 0 && xs % 16 == 0 && xs >= 2 * cols && rows % 128 == 0 && ys % 8 == 0 && n_tiles <= 65535, "moe_f8_cols: {rows} x {cols}, {n_tiles} tiles");
        if n_tiles == 0 { return Ok(()); }
        self.run(if big { "moe_f8_256_col" } else { "moe_f8_col" }, &[], [rows / 128, n_tiles, 1],
            &[&tiles, &x, &s, &xrow, &y, &(xs as u32), &(ys as u32), &(rows as u32), &((cols / 64) as u32), &0u32, &0f32])
    }
    fn nemo_down_cols(&self, rows: usize, cols: usize, tab: u64, ids: u64, slots: u64, k: usize, x: u64, s: u64, y: u64) -> anyhow::Result<()> {
        ensure!(rows % 128 == 0 && cols % 256 == 0 && k > 0 && k <= 65535, "nemo_down_cols: {rows} x {cols}, {k} picks");
        let split = down_split(rows, cols, k);
        self.run("nemo_down_col", &[], [rows.div_ceil(8 / split * 4), k, 1], &[&tab, &ids, &slots, &x, &s, &y, &(rows as u32), &(cols as u32), &(split as u32)])
    }
    #[allow(clippy::too_many_arguments)]
    fn nemo_moe_route(&self, logits: u64, bias: u64, res: u64, ids: u64, wts: u64, slots: u64, wh: u64, lat: u64, mb: u64, miss: u64,
                      k: usize, n_expert: usize, nl: usize, h_off: usize, seq: u32, rows: usize, scale: f32) -> anyhow::Result<()> {
        ensure!(n_expert <= 512 && k > 0 && (1..=2).contains(&rows) && k * rows <= 32, "nemo_moe_route: top {k} of {n_expert} experts, {rows} rows");
        self.run("nemo_moe_route", &[], [1, 1, 1], &[&logits, &bias, &res, &ids, &wts, &slots, &wh, &lat, &mb, &miss,
            &(k as u32), &(n_expert as u32), &(nl as u32), &(h_off as u32), &seq, &(rows as u32), &scale])
    }
    fn nemo_experts_1_f8_dev(&self, rows: usize, cols: usize, tab: u64, ids: u64, slots: u64, k: usize, x: u64, s: u64, y: u64,
                             side: u32, act: bool, per_slot: bool, lim: f32) -> anyhow::Result<()> {
        ensure!(cols % 64 == 0 && rows % 8 == 0 && k > 0 && k <= 65535, "nemo_experts_1_f8_dev: {rows} x {cols}, {k} picks");
        // The kernel's workgroup is 8 warps of 4 rows each; `split` warps take the same rows and share the column
        // blocks (summed in shared memory) so that a shape with few rows (a down GEMV) still fills the card.
        const R: usize = 4;
        let split = down_split(rows, cols, k);
        let rows_per_wg = (8 / split) * R;
        self.run("nemo_moe_f8_dev", &[], [rows.div_ceil(rows_per_wg), k, 1], &[&tab, &ids, &slots, &x, &s, &y,
            &(rows as u32), &(cols as u32), &side, &(per_slot as u32), &(act as u32), &lim, &(split as u32)])
    }
    fn nemo_moe_combine(&self, x: u64, ye: u64, wh: u64, slots: u64, mb: u64, abort: u64, k: usize, nl: usize, y_off: usize, seq: u32, rows: usize, rnorm: u64, eps: f32) -> anyhow::Result<()> {
        ensure!(k > 0 && k <= 32 && rows > 0 && nl <= 1024, "nemo_moe_combine: top {k}, {rows} rows");
        let err = self.0.st().err.3;
        self.run("nemo_moe_combine", &[], [rows, 1, 1], &[&x, &ye, &wh, &slots, &mb, &abort, &err, &(k as u32), &(nl as u32), &(y_off as u32), &seq, &(rows as u32), &rnorm, &eps])?;
        self.0.skip_rest(&mut self.0.st())
    }
    fn nemo_read(&self, x: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32) -> anyhow::Result<()> {
        self.run("nemo_read", &[], [1, 1, 1], &[&x, &w, &norm, &o, &(n as u32), &eps])
    }
    fn nemo_write(&self, x: u64, mix: u64, wr: u64, u: u64, n: usize) -> anyhow::Result<()> {
        self.run("nemo_write", &[], [n.div_ceil(256), 1, 1], &[&x, &mix, &wr, &u, &(n as u32)])
    }
    fn nemo_read_rows(&self, x: u64, w: u64, norm: u64, o: u64, n: usize, eps: f32, rows: usize) -> anyhow::Result<()> {
        ensure!(rows <= 65535, "nemo_read_rows: {rows} tokens in one launch");
        self.run("nemo_read", &[], [1, rows, 1], &[&x, &w, &norm, &o, &(n as u32), &eps])
    }
    fn nemo_write_rows(&self, x: u64, mix: u64, wr: u64, u: u64, n: usize, rows: usize) -> anyhow::Result<()> {
        ensure!(rows <= 65535, "nemo_write_rows: {rows} tokens in one launch");
        self.run("nemo_write", &[], [n.div_ceil(256), rows, 1], &[&x, &mix, &wr, &u, &(n as u32)])
    }
    fn nemo_kv(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, pos: usize, hd: usize, id: usize, eps: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256, "nemo_kv: indexer width {id} is over 256");
        self.run("nemo_kv", &[], [1, 1, 1], &[&k, &v, &ik, &nw, &nb, &kc, &vc, &ic, &(pos as u32), &(hd as u32), &(id as u32), &eps])
    }
    fn nemo_kv_rows(&self, k: u64, v: u64, ik: u64, nw: u64, nb: u64, kc: u64, vc: u64, ic: u64, wi: u64, wo: u64, hk: [u64; 3],
                    nt: usize, hd: usize, id: usize, ih: usize, eps: f32, ws: f32) -> anyhow::Result<()> {
        anyhow::ensure!(id <= 256 && ih <= 256 && hd % 2 == 0 && nt <= 65535, "nemo_kv_rows: {nt} rows of {hd} and {id} are over the kernel's limits");
        if nt == 0 { return Ok(()); }
        self.run("nemo_kv_rows", &[], [nt, 1, 1], &[&k, &v, &ik, &nw, &nb, &kc, &vc, &ic, &wi, &wo, &hk[0], &hk[1], &hk[2], &(hd as u32), &(id as u32), &(ih as u32), &eps, &ws])
    }
    fn nemo_attn(&self, q: u64, kc: u64, vc: u64, o: u64, n: usize, hd: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(n <= 2048 && hd <= 256, "nemo_attn: {n} keys of {hd} are over the kernel's limits");
        self.run("nemo_attn", &[], [nh, 1, 1], &[&q, &kc, &vc, &o, &(n as u32), &(hd as u32), &scale])
    }
    fn nemo_select(&self, q: u64, w: u64, k: u64, scratch: u64, ids: u64, nt: usize, nk: usize, scale: f32) -> anyhow::Result<()> {
        ensure!(nt <= 65535 && nk <= 8 * 65535 && nt <= nk && nt * nk < 1 << 32, "nemo_select: {nt} queries over {nk} keys");
        // A chunk's scores on cooperative matrices round differently from nemo_scores (the caller runs in fast mode only).
        if nt == 1 && scale == 1.0 && nk.div_ceil(128) <= 65535 {
            // One query (decode), its weights scaled already: whole rows a load. RX 9070 XT, 65536 keys: 240 us with a
            // kernel whose lanes each read a row of their own.
            self.run("idx_score_dec", &[], [nk.div_ceil(128), 1, 1], &[&q, &w, &k, &scratch, &(nk as u32)])?;
        } else if nt < 16 || !self.idx_scores_cm(q, Some((w, scale)), k, scratch, 0, nk - nt, nt, nk, 0)? {
            self.run("nemo_scores", &[], [nk.div_ceil(8), nt, 1], &[&q, &w, &k, &scratch, &(nt as u32), &(nk as u32), &scale])?;
        }
        self.run("nemo_select", &[], [nt, 1, 1], &[&scratch, &ids, &(nt as u32), &(nk as u32)])
    }

    fn nemo_attend(&self, q: u64, k: u64, v: u64, ids: u64, out: u64, p0: usize, nt: usize, nh: usize, scale: f32) -> anyhow::Result<()> {
        self.run("nemo_attend", &[], [nh, nt, 1], &[&q, &k, &v, &ids, &out, &(p0 as u32), &(nh as u32), &scale])
    }

    fn nemo_attn_chunk(&self, q: u64, kc: u64, vc: u64, o: u64, p0: usize, nt: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        anyhow::ensure!(p0 + nt <= 2048 && hd <= 256, "nemo_attn_chunk: {} keys of {hd} are over the kernel's limits", p0 + nt);
        self.run("nemo_attn_chunk", &[], [nh, nt, 1], &[&q, &kc, &vc, &o, &(p0 as u32), &(nh as u32), &(hd as u32), &scale])
    }
    fn nemo_gdp(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                h: usize, dk: usize, dv: usize, r: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk <= 128 && dv <= 64 && r <= 3, "nemo_gdp: shape {dk} x {dv} x {r} is over the kernel's limits");
        self.run("nemo_gdp", &[], [h, 1, 1], &[&mixed, &al, &be, &gt, &dtb, &a, &norm, &s, &o,
                 &(h as u32), &(dk as u32), &(dv as u32), &(r as u32), &scale, &eps, &dmin.unwrap_or(0.0), &(dmin.is_some() as u32)])
    }
    fn nemo_conv_chunk(&self, qkv: u64, st: u64, w: u64, y: u64, ch: usize, nt: usize, nn: usize) -> anyhow::Result<()> {
        ensure!(nt <= 65535, "nemo_conv_chunk: {nt} tokens in one launch");
        self.run("nemo_conv_chunk", &[], [ch.div_ceil(128), nt, 1], &[&qkv, &st, &w, &y, &(ch as u32), &(nt as u32), &(nn as u32), &0u32])
    }
    fn nemo_conv_state(&self, qkv: u64, st: u64, ch: usize, nt: usize) -> anyhow::Result<()> {
        self.run("nemo_conv_chunk", &[], [ch.div_ceil(128), 1, 1], &[&qkv, &st, &0u64, &0u64, &(ch as u32), &(nt as u32), &0u32, &1u32])
    }
    fn nemo_gdp_scan(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64,
                     h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk == 128 && dv <= 64 && dv % 4 == 0 && r == 3, "nemo_gdp_scan: shape {dk} x {dv} x {r} is not the kernel's (128 x 4k x 3)");
        self.run("nemo_gdp_scan", &[], [h * dv / 4, 1, 1], &[&mixed, &al, &be, &gt, &dtb, &a, &s, &o,
                 &(h as u32), &(dv as u32), &(nt as u32), &(ch as u32), &scale, &dmin.unwrap_or(0.0), &(dmin.is_some() as u32)])?;
        self.run("nemo_gdp_norm", &[], [h, nt, 1], &[&o, &norm, &(h as u32), &(dv as u32), &eps])
    }
    fn nemo_gdp_ring(&self, mixed: u64, al: u64, be: u64, gt: u64, dtb: u64, a: u64, norm: u64, s: u64, o: u64, rec: u64, mid: u64,
                     h: usize, dk: usize, dv: usize, r: usize, nt: usize, ch: usize, scale: f32, eps: f32, dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::ensure!(dk == 128 && dv <= 64 && dv % 4 == 0 && r == 3, "nemo_gdp_ring: shape {dk} x {dv} x {r} is not the kernel's (128 x 4k x 3)");
        ensure!(nt <= 65535, "nemo_gdp_ring: {nt} tokens in one launch");
        self.run("nemo_gdp_gram", &[], [h, nt, 1], &[&mixed, &al, &be, &dtb, &a, &rec, &(h as u32), &(ch as u32), &dmin.unwrap_or(0.0), &(dmin.is_some() as u32)])?;
        self.run("nemo_gdp_ring", &[], [h * dv / 4, 1, 1], &[&mixed, &rec, &gt, &s, &o, &mid, &(h as u32), &(dv as u32), &(nt as u32), &(ch as u32), &scale, &((mid != 0) as u32)])?;
        self.run("nemo_gdp_norm", &[], [h, nt, 1], &[&o, &norm, &(h as u32), &(dv as u32), &eps])
    }
    fn hy4_attn(&self, qn: u64, q: u64, kv: u64, sink: u64, idx: u64, out: u64, nh: usize, nt: usize) -> anyhow::Result<()> {
        self.run("hy4_attn", &[], [nh, nt, 1], &[&qn, &q, &kv, &sink, &idx, &out])
    }
    fn swiglu_clamp(&self, g: u64, u: u64, n: usize, lim: f32) -> anyhow::Result<()> {
        // Hy4.1 selects 16 experts per token. A 1024-token chunk exceeds
        // Vulkan's guaranteed 65535 workgroups in X.
        const STEP: usize = 65535 * 256;
        for i in (0..n).step_by(STEP) {
            let count = STEP.min(n - i);
            let off = (4 * i) as u64;
            self.run("swiglu_clamp", &[], [count.div_ceil(256), 1, 1], &[&(g + off), &(u + off), &(count as u32), &lim])?;
        }
        Ok(())
    }
    fn gather_mul(&self, w: u64, ids: u64, table: u64, k: usize) -> anyhow::Result<()> {
        self.run("gather_mul", &[], [k.div_ceil(256), 1, 1], &[&w, &ids, &table, &(k as u32)])
    }
    fn wsum(&self, y: u64, ye: u64, w: u64, k: usize, n: usize) -> anyhow::Result<()> {
        self.run("wsum", &[], [n.div_ceil(256), 1, 1], &[&y, &ye, &w, &(k as u32), &(n as u32)])
    }
    fn add_scale(&self, x: u64, y: u64, n: usize, s: f32) -> anyhow::Result<()> {
        self.run("add_scale", &[], [n.div_ceil(256), 1, 1], &[&x, &y, &(n as u32), &s])
    }
    fn geglu(&self, g: u64, gs: usize, u: u64, us: usize, n: usize, rows: usize) -> anyhow::Result<()> {
        self.run("geglu", &[], [n.div_ceil(256), rows, 1], &[&g, &u, &(gs as u32), &(us as u32), &(n as u32), &(rows as u32)])
    }
    fn situ(&self, y: u64, n: usize, rows: usize, scale: u64, beta: f32, lb: f32) -> anyhow::Result<()> {
        self.run("situ", &[], [(n * rows).div_ceil(256), 1, 1], &[&y, &scale, &(n as u32), &(rows as u32), &beta, &lb])
    }
    fn situ_q(&self, y: u64, n: usize, rows: usize, s: u64, beta: f32, lb: f32, xq: u64) -> anyhow::Result<()> {
        ensure!(n % 32 == 0, "situ_q: n ({n}) must be a multiple of 32");
        self.run("situ_q", &[self.0.llama], [n.div_ceil(256), rows, 1], &[&y, &xq, &s, &(n as u32), &beta, &lb])
    }
    fn softcap(&self, x: u64, n: usize, cap: f32) -> anyhow::Result<()> {
        self.run("softcap", &[], [n.div_ceil(256), 1, 1], &[&x, &(n as u32), &cap])
    }
    fn ink_mix_n(&self, blocks: u64, nb: usize, cur: u64, q: u64, nq: usize, out: u64, n: usize, nt: usize) -> anyhow::Result<()> {
        let nb_spec = if nb <= 4 { nb as u32 } else { 255u32 };
        self.run("ink_mix", &[0u32, nb_spec], [nq, nt, 1], &[&blocks, &cur, &q, &out, &(nb as u32), &(n as u32), &(nt as u32)])
    }
    fn ink_ctrl_n(&self, down: u64, gain: u64, forget: u64, cur: u64, nins: usize, msg: u64, gate: u64, out: u64, n: usize, rank: usize, count: usize, nt: usize) -> anyhow::Result<()> {
        let tb = nt.div_ceil(4);
        // Decode FFN (nt <= 4, count == 1, rank == 64): R_PER_WG=1 launches 64 WGs across 40+ CUs (1.54x faster than 16 WGs).
        // Q/K/V (count == 3 -> 48 WGs) and prefill (nt > 4) keep R_PER_WG=4 for 4x cur/msg reuse.
        let rpw: u32 = if nt <= 4 && count == 1 { 1 } else { 4 };
        let gate_spec: &[u32] = if rpw == 4 { &[] } else { &[0u32, rpw] };
        self.run("ink_ctrl_gate", gate_spec, [rank.div_ceil(rpw as usize), count, tb], &[&down, &cur, &msg, &gate, &(nins as u32), &(n as u32), &(rank as u32), &(nt as u32)])?;
        self.run("ink_ctrl_out", &[], [n.div_ceil(64), count, tb], &[&gain, &forget, &gate, &cur, &msg, &out, &(nins as u32), &(n as u32), &(rank as u32), &(nt as u32)])
    }
    fn ink_conv(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize) -> anyhow::Result<()> {
        self.run("ink_conv", &[], [n.div_ceil(256), 1, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32)])
    }
    fn ink_conv_batch(&self, cur: u64, w: u64, taps: u64, hist: u64, out: u64, n: usize, n_conv: usize, per: usize, nt: usize) -> anyhow::Result<()> {
        ensure!(cur != out, "ink_conv_batch: out must not alias cur");
        ensure!(n_conv <= 8, "ink_conv_batch: n_conv={n_conv} > 8");
        self.run("ink_conv_batch", &[], [n.div_ceil(256), nt, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32), &(nt as u32), &0u32])?;
        {
            let mut st = self.0.st();
            if st.batch {
                let cb = self.0.cb(&mut st)?;
                self.0.barrier(cb, false);
            }
        }
        self.run("ink_conv_batch", &[], [n.div_ceil(256), 1, 1], &[&cur, &w, &taps, &hist, &out, &(n as u32), &(n_conv as u32), &(per as u32), &(nt as u32), &1u32])
    }
    fn ink_clip_n(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        let quant = |m: u32| m > 0;
        ensure!(!(quant(self.0.kv_k_mode) || quant(self.0.kv_v_mode)) || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &0u64, &(w as u32), &thr, &eps, &mul,
            &(dst_at0 as u32), &(ring as u32), &(pos0 as u32), &log_alpha, &fl, &0u32,
        ])
    }
    fn ink_clip_pos(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        ensure!(!(self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0) || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &pos_ptr, &(w as u32), &thr, &eps, &mul,
            &0u32, &(ring as u32), &0u32, &log_alpha, &fl, &0u32,
        ])
    }
    fn ink_clip_n_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_n: w={w} > 128");
        let quant = self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0;
        ensure!(!quant || dst == 0 || w % 32 == 0, "ink_clip_n: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &0u64, &(w as u32), &thr, &eps, &mul,
            &(dst_at0 as u32), &(ring as u32), &(pos0 as u32), &log_alpha, &fl, &1u32,
        ])
    }
    fn ink_clip_pos_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_pos: w={w} > 128");
        let quant = self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0;
        ensure!(!quant || dst == 0 || w % 32 == 0, "ink_clip_pos: quantized KV requires w % 32 == 0 (got {w})");
        let ring = if dst != 0 { dst_ring.max(1) } else { 1 };
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &pos_ptr, &(w as u32), &thr, &eps, &mul,
            &0u32, &(ring as u32), &0u32, &log_alpha, &fl, &1u32,
        ])
    }
    fn ink_conv_clip_kv(
        &self, cur: u64, w: u64, taps: u64, hist: u64, conv_log: u64, dst: u64, pos_ptr: u64,
        nkv: usize, hd: usize, nc: usize, nt: usize, thr: f32, eps: f32,
        dst_at0: usize, dst_ring: usize, which: u32,
    ) -> anyhow::Result<bool> {
        if hd != 128 || nc != 4 || nt == 0 || dst == 0 {
            return Ok(false);
        }
        let kw = nkv * hd;
        let ring = dst_ring.max(1);
        self.run("ink_conv_clip_kv", &[], [nkv, 1, 1], &[
            &cur, &w, &taps, &hist, &conv_log, &dst, &pos_ptr,
            &(kw as u32), &(nt as u32), &thr, &eps, &(dst_at0 as u32), &(ring as u32), &which,
        ])?;
        Ok(true)
    }
    fn ink_clip_paged(&self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
                      thr: f32, eps: f32, mul: f32, dst: u64, page_table: u64,
                      pos0: usize, log_alpha: f32, log_floor: f32, which: u32, page_size: usize) -> anyhow::Result<()> {
        ensure!(w <= 128, "ink_clip_paged: w={w} > 128");
        // The paged store supports the non-turbo KV modes (f16/q8/q4/q2); the shader has no turbo rotation yet.
        ensure!(self.0.kv_k_mode < 4 && self.0.kv_v_mode < 4, "ink_clip_paged: turbo KV (mode >= 4) is not supported yet");
        ensure!(!(self.0.kv_k_mode > 0 || self.0.kv_v_mode > 0) || dst == 0 || w % 32 == 0, "ink_clip_paged: quantized KV requires w % 32 == 0 (got {w})");
        let fl = if log_alpha == 0.0 && log_floor == 0.0 { 1.0 } else { log_floor };
        self.run("ink_clip_paged", &[], [rows, nt, 1], &[
            &x, &scale, &dst, &0u64, &page_table, &(w as u32), &thr, &eps, &mul,
            &(pos0 as u32), &log_alpha, &fl, &which, &(page_size as u32),
        ])
    }
    fn ink_attn(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, rows: usize, at: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let chunks = rows.div_ceil(64);
        self.run("ink_attn", &[], [nh, chunks, 1], &[&q, &r, &sink, &k, &v, &bias, &sc, &0u64, &(rows as u32), &(at as u32), &1u32, &(nh as u32), &(nkv as u32), &(hd as u32), &(nr as u32), &(ext as u32)])?;
        self.run("ink_attn_merge", &[], [nh, 1, 1], &[&sc, &gate, &out, &(chunks as u32), &(hd as u32)])
    }
    fn ink_attn_pos(&self, q: u64, r: u64, sink: u64, gate: u64, k: u64, v: u64, bias: u64, sc: u64, out: u64, max_rows: usize, ring: usize, pos_ptr: u64, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize) -> anyhow::Result<()> {
        let chunks = max_rows.div_ceil(64);
        self.run("ink_attn", &[], [nh, chunks, 1], &[&q, &r, &sink, &k, &v, &bias, &sc, &pos_ptr, &0u32, &0u32, &(ring.max(1) as u32), &(nh as u32), &(nkv as u32), &(hd as u32), &(nr as u32), &(ext as u32)])?;
        self.run("ink_attn_merge", &[], [nh, 1, 1], &[&sc, &gate, &out, &(chunks as u32), &(hd as u32)])
    }
    fn ink_attn_paged(&self, q: u64, r: u64, sink: u64, gate: u64, pool_k: u64, pool_v: u64, ring_k: u64, ring_v: u64,
                      page_table: u64, bias: u64, sc: u64, out: u64, rows: usize, pos: usize, nh: usize, nkv: usize,
                      hd: usize, nr: usize, ext: usize, page_size: usize, _k_row: usize, _v_row: usize) -> anyhow::Result<()> {
        // Vulkan's `ldkv` derives the row stride from `hd` + KV_MODE, so `k_row`/`v_row` are not needed here (the HIP
        // kernel takes them for its byte addressing); they ride the shared Backend signature.
        let chunks = rows.div_ceil(64);
        self.run("ink_attn_paged", &[], [nh, chunks, 1], &[
            &q, &r, &sink, &pool_k, &pool_v, &ring_k, &ring_v, &page_table, &bias, &sc,
            &(rows as u32), &(pos as u32), &(nh as u32), &(nkv as u32), &(hd as u32), &(nr as u32),
            &(ext as u32), &(page_size as u32),
        ])?;
        self.run("ink_attn_merge", &[], [nh, 1, 1], &[&sc, &gate, &out, &(chunks as u32), &(hd as u32)])
    }
    fn ink_attn_prefill(
        &self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64, bias: u64, out: u64,
        pos: usize, nt: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize,
    ) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128 && hd % 32 == 0, "ink_attn_prefill: unsupported hd={hd}");
        // A full layer (no kc_new) costs nt * (pos + nt) query-key pairs and grows past amdgpu's job timeout at a deep
        // context (#338). Cut it into query slices, each its own submit, the way attn_prefill_m does; every query is
        // independent, so the output is the same. kc_new reads rows relative to pos, so SWA chunks stay whole (their
        // window bounds them anyway). STRATA_VK_ATTN_BUDGET overrides the pairs per slice, 0 turns slicing off.
        let budget = std::env::var("STRATA_VK_ATTN_BUDGET").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1 << 25);
        let kv_ok = |m: u32| m < 4 || m == 7;
        let tile_ok = hd == 128 && nkv > 0 && nh % nkv == 0 && (1..=4).contains(&(nh / nkv))
            && kv_ok(self.0.kv_k_mode) && kv_ok(self.0.kv_v_mode);
        let per_slice = if budget == 0 || kc_new != 0 {
            nt
        } else {
            let s = (budget / pos.saturating_add(nt).max(1)).max(if tile_ok { 32 } else { 1 }).min(nt);
            if tile_ok && s < nt && s > 32 { (s / 32) * 32 } else { s }
        };
        let sliced = per_slice < nt;
        for t0 in (0..nt.max(1)).step_by(per_slice.max(1)) {
            let n = per_slice.min(nt - t0);
            let f = |base: u64, w: usize| base + (4 * t0 * w) as u64;
            if tile_ok && n >= 8 {
                let g = (nh / nkv) as u32;
                self.run("ink_attn_prefill_tile", &[0, g], [n.div_ceil(32), nkv, 1], &[
                    &f(q, nh * hd), &f(r, nh * nr), &f(sink, nh), &f(gate, nh * hd), &kc, &vc, &kc_new, &vc_new, &bias, &f(out, nh * hd), &0u64,
                    &((pos + t0) as u32), &(n as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
                ])?;
            } else {
                self.run("ink_attn_prefill", &[0, (hd / 32) as u32], [n.div_ceil(4), nh, 1], &[
                    &f(q, nh * hd), &f(r, nh * nr), &f(sink, nh), &f(gate, nh * hd), &kc, &vc, &kc_new, &vc_new, &bias, &f(out, nh * hd), &0u64,
                    &((pos + t0) as u32), &(n as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
                ])?;
            }
            if sliced {
                let mut st = self.0.st();
                self.0.submit(&mut st, None, false)?;
            }
        }
        Ok(())
    }
    fn ink_attn_prefill_pos(
        &self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64, bias: u64, out: u64,
        pos_ptr: u64, nt: usize, nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize,
    ) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128 && hd % 32 == 0, "ink_attn_prefill_pos: unsupported hd={hd}");
        self.run("ink_attn_prefill", &[0, (hd / 32) as u32], [nt.div_ceil(4), nh, 1], &[
            &q, &r, &sink, &gate, &kc, &vc, &kc_new, &vc_new, &bias, &out, &pos_ptr,
            &0u32, &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
        ])
    }
    fn has_dspark_gpu(&self) -> bool { true }
    fn dspark_mix_norm(
        &self, feats: u64, fuse_sm: u64, norms: u64, out_layers: u64, xq_layers: u64, ctx_cache: u64,
        nt: usize, keep: usize, n: usize, n_layer: usize, pos0: usize, xq_layer_stride: usize, eps: f32,
    ) -> anyhow::Result<()> {
        self.run("dspark_mix_norm", &[self.0.llama], [keep, n_layer + 1, 1], &[
            &feats, &fuse_sm, &norms, &out_layers, &xq_layers, &ctx_cache,
            &(nt as u32), &(keep as u32), &(n as u32), &(n_layer as u32), &(pos0 as u32), &(xq_layer_stride as u32), &eps,
        ])
    }
    fn dspark_markov(
        &self, w1: u64, state: u64, hidden: u64, ctx_cache: u64, joint_in: u64, joint: u64, bias: u64,
        latent: u64, drafts: u64, pos_anchor: u64, r: usize, n: usize, step: usize, nv: usize, vrows: usize,
        mode: u32, w1_ty: u32,
    ) -> anyhow::Result<()> {
        let grid_x = match mode {
            0 => (2 * r + 2 * n).div_ceil(256),
            1 => r.div_ceil(256),
            _ => nv.div_ceil(256),
        };
        self.run("dspark_markov", &[], [grid_x, 1, 1], &[
            &w1, &state, &hidden, &ctx_cache, &joint_in, &joint, &bias, &latent, &drafts, &pos_anchor,
            &(r as u32), &(n as u32), &(step as u32), &(nv as u32), &(vrows as u32), &mode, &w1_ty,
        ])
    }
    fn ink_attn_verify(
        &self, q: u64, r: u64, sink: u64, gate: u64, kc: u64, vc: u64, kc_new: u64, vc_new: u64,
        bias: u64, sc: u64, out: u64, att_xq: u64, pos_ptr: u64, pos: usize, nt: usize,
        nh: usize, nkv: usize, hd: usize, nr: usize, ext: usize, ring: usize, win: usize, splits: usize,
    ) -> anyhow::Result<Option<u64>> {
        if hd != 128 || nkv == 0 || nh % nkv != 0 || self.0.kv_k_mode >= 4 || self.0.kv_v_mode >= 4 {
            return Ok(None);
        }
        let g = nh / nkv;
        if !(1..=4).contains(&g) || splits == 0 {
            return Ok(None);
        }
        let xq = if self.0.llama != 0 { 0 } else { att_xq };
        if splits == 1 {
            self.run("ink_attn_verify_1p", &[0, 1u32, g as u32], [nh, nt, 1], &[
                &q, &r, &sink, &gate, &kc, &vc, &kc_new, &vc_new, &bias, &out, &xq, &pos_ptr,
                &(pos as u32), &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
            ])?;
            return Ok(Some(xq));
        }
        let (nt_blk, gx) = if nt == 3 && g == 3 && splits >= 8 { (3u32, nkv) } else { (1u32, nkv * nt) };
        self.run("ink_attn_verify", &[0, g as u32, nt_blk], [gx, splits, 1], &[
            &q, &r, &sink, &kc, &vc, &kc_new, &vc_new, &bias, &sc, &pos_ptr,
            &(pos as u32), &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(ring.max(1) as u32), &(win as u32),
        ])?;
        self.run("ink_attn_verify_merge", &[], [nh, nt, 1], &[
            &sc, &gate, &out, &xq, &(splits as u32), &(hd as u32), &(nh as u32), &(nt as u32),
        ])?;
        Ok(Some(xq))
    }
    fn ink_conv_fused(
        &self, cur: u64, wts: u64, w: u64, taps: u64, hist: u64, conv_log: u64, o: u64, add_res: u64,
        n: usize, nc: usize, per: usize, nt: usize, ne: usize,
    ) -> anyhow::Result<()> {
        ensure!(nc <= 8, "ink_conv_fused: nc={nc} > 8");
        self.run("ink_conv_fused", &[], [n.div_ceil(64), 1, 1], &[
            &cur, &wts, &w, &taps, &hist, &conv_log, &o, &add_res,
            &(n as u32), &(nc as u32), &(per as u32), &(nt as u32), &(ne as u32),
        ])
    }
    fn ink_commit_verify(
        &self, ptrs: u64, hist_bak: u64, conv_log: u64, swa_kc_log: u64, swa_vc_log: u64,
        n_slot: usize, kw: usize, n: usize, hm: usize, verify_max: usize,
        pos0: usize, keep: usize, nt: usize, n_swa: usize, rk: usize, rv: usize, mode: u32,
    ) -> anyhow::Result<bool> {
        if rk % 4 != 0 || rv % 4 != 0 { return Ok(false); }
        let gy = if mode == 0 { 4 } else { 6 };
        self.run("ink_commit_verify", &[], [n_slot, gy, 1], &[
            &ptrs, &hist_bak, &conv_log, &swa_kc_log, &swa_vc_log,
            &(kw as u32), &(n as u32), &(hm as u32), &(verify_max as u32),
            &(pos0 as u32), &(keep as u32), &(nt as u32), &(n_swa.max(1) as u32),
            &((rk / 4) as u32), &((rv / 4) as u32), &mode,
        ])?;
        Ok(true)
    }
    fn ink_mix_norm_q(
        &self, blocks: u64, nb: usize, cur: u64, q: u64, nw: u64, o: u64, xq: u64,
        n: usize, nt: usize, n_in: usize, n_w: usize, n_n: usize, xq_stride_bytes: usize, eps: f32,
    ) -> anyhow::Result<()> {
        let nb_spec = if nb <= 4 { nb as u32 } else { 255u32 };
        self.run("ink_mix_norm_q", &[self.0.llama, nb_spec], [n_n, nt, 1], &[
            &blocks, &cur, &q, &nw, &o, &xq,
            &(nb as u32), &(n as u32), &(nt as u32), &(n_in as u32), &(n_w as u32), &(xq_stride_bytes as u32), &eps,
        ])
    }
    fn dspark_attn_q(
        &self, q: u64, kc: u64, vc: u64, out: u64, scratch: u64, step_full: u64,
        n_head: usize, n_head_kv: usize, head_dim: usize, scale: f32, bs: usize, xq: u64, window: usize, splits: usize,
    ) -> anyhow::Result<u64> {
        let g = n_head / n_head_kv.max(1);
        if head_dim == 128 && bs <= 8 && n_head % n_head_kv == 0 && (1..=8).contains(&g) && self.0.kv_k_mode < 4 && self.0.kv_v_mode < 4 && self.0.llama == 0 {
            if splits == 1 {
                let z = 0u64;
                self.run("ink_attn_verify_1p", &[0u32, 0u32, g as u32], [n_head, bs, 1], &[
                    &q, &z, &z, &z, &kc, &vc, &z, &z, &z, &out, &xq, &step_full,
                    &scale.to_bits(), &(bs as u32), &(n_head as u32), &(n_head_kv as u32), &0u32, &0u32, &0u32, &(window as u32),
                ])?;
                return Ok(xq);
            }
            let sp = splits.max(1);
            let (nt_blk, gx) = if bs == 3 && g == 3 && sp >= 8 { (3u32, n_head_kv) } else { (1u32, n_head_kv * bs) };
            self.run("dspark_attn", &[0u32, g as u32, nt_blk], [gx, sp, 1], &[
                &q, &kc, &vc, &scratch, &step_full,
                &(bs as u32), &(n_head as u32), &(n_head_kv as u32), &(window as u32), &scale,
            ])?;
            self.run("ink_attn_verify_merge", &[], [n_head, bs, 1], &[
                &scratch, &0u64, &out, &xq,
                &(sp as u32), &(head_dim as u32), &(n_head as u32), &(bs as u32),
            ])?;
            return Ok(xq);
        }
        self.attn_decode_q(q, kc, vc, 0, out, scratch, step_full, n_head, n_head_kv, head_dim, scale, i32::MAX, bs, xq, 0, 0, 0, window)
    }
    fn ink_attn_prefill_paged(&self, q: u64, r: u64, sink: u64, gate: u64, pool_k: u64, pool_v: u64, ring_k: u64,
                              ring_v: u64, page_table: u64, bias: u64, out: u64, pos: usize, nt: usize, nh: usize,
                              nkv: usize, hd: usize, nr: usize, ext: usize, page_size: usize) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128 && hd % 32 == 0, "ink_attn_prefill_paged: unsupported hd={hd}");
        self.run("ink_attn_prefill_paged", &[0, (hd / 32) as u32], [nt.div_ceil(4), nh, 1], &[
            &q, &r, &sink, &gate, &pool_k, &pool_v, &ring_k, &ring_v, &page_table, &bias, &out,
            &(pos as u32), &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(page_size as u32),
        ])
    }
    fn attn_sel(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, nt: usize, nh: usize, nkv: usize, hd: usize, ns: usize, scale: f32) -> anyhow::Result<()> {
        let per = nh / nkv.max(1);
        ensure!(nt <= 65535, "attn_sel: {nt} queries in one launch");
        // One K/V head for more than 8 query heads (NemoChonk): attn_sel.comp would hold every head's query in shared
        // memory, so these take a kernel that keeps the queries in registers; it reads f16 rows whatever `--kv` says.
        if nkv == 1 && per > 8 {
            ensure!(per % 8 == 0 && per <= 32 && hd % 32 == 0 && hd <= 256,
                "attn_sel: unsupported shape nh={nh} nkv={nkv} hd={hd}");
            // NemoChonk's 16 heads of 256 on cooperative matrices (`attn_sel_cm`: f16 Q and softmax weights, f32 sums;
            // 4e-4 relative to attn_sel_wide on a real layer). A device or driver that refuses the kernel keeps
            // attn_sel_wide (said once).
            if nh == 16 && hd == 256 && self.0.coop && self.0.vote && !ATTN_CM_REFUSED.load(std::sync::atomic::Ordering::Relaxed) {
                match self.run("attn_sel_cm", &[], [nt, 1, 1], &[&q, &kc, &vc, &idx, &cnt, &out, &(ns as u32), &scale, &0u64, &0u32]) {
                    Ok(()) => return Ok(()),
                    Err(e) => if !ATTN_CM_REFUSED.swap(true, std::sync::atomic::Ordering::Relaxed) { crate::say!("warning: vulkan: attn_sel_cm refused ({e}); attention over key lists in f32"); },
                }
            }
            return self.run("attn_sel_wide", &[0, (nh / 8) as u32, (hd / 32) as u32], [nt, 1, 1], &[&q, &kc, &vc, &idx, &cnt, &out, &(nh as u32), &(ns as u32), &scale]);
        }
        ensure!(hd % 32 == 0 && hd <= 256 && nkv > 0 && nh % nkv == 0 && (1..=8).contains(&per), "attn_sel: unsupported shape nh={nh} nkv={nkv} hd={hd}");
        self.run("attn_sel", &[0, hd as u32, per as u32, (32 * per) as u32], [nt, nkv, 1], &[&q, &kc, &vc, &idx, &cnt, &out, &(nh as u32), &(nkv as u32), &(ns as u32), &scale])
    }
    fn attn_sel_split(&self, q: u64, kc: u64, vc: u64, idx: u64, cnt: u64, out: u64, part: u64, nt: usize, nh: usize, nkv: usize, hd: usize, ns: usize, scale: f32, chunk: usize) -> anyhow::Result<()> {
        // NemoChonk's shape on cooperative matrices only (`attn_sel_cm`, its chunks as workgroups), then attn_merge over
        // the chunks: its `step` (read, then moot with `ns1` = `ns`) points at the key lists.
        // Only on AMD: NVIDIA's compiler (driver 620.85.02) did not finish this specialization in minutes.
        ensure!(self.0.amd_coherent || self.0.amd_plain, "attn_sel_split: not on this device");
        let nc = ns.div_ceil(chunk.max(1));
        ensure!(nkv == 1 && nh == 16 && hd == 256 && chunk > 0 && chunk % 32 == 0 && nc <= 256 && nt <= 65535 && self.0.coop && self.0.vote
            && !ATTN_CM_REFUSED.load(std::sync::atomic::Ordering::Relaxed), "attn_sel_split: unsupported shape nh={nh} nkv={nkv} hd={hd} chunk={chunk}");
        self.run("attn_sel_cm", &[0, 1], [nt, nc, 1], &[&q, &kc, &vc, &idx, &cnt, &out, &(ns as u32), &scale, &part, &(chunk as u32)])?;
        self.run("attn_merge", &[], [nh, 1, nt], &[&part, &0u64, &out, &idx, &(hd as u32), &(nc as u32), &(nc as u32), &i32::MIN, &0u64, &0u64])
    }
    fn vit_norm(&self, x: u64, out: u64, w: u64, b: u64, rows: usize, n: usize, eps: f32) -> anyhow::Result<()> {
        self.run("vit_norm", &[], [rows, 1, 1], &[&x, &out, &w, &b, &(n as u32), &eps])
    }
    fn vit_bias(&self, y: u64, stride: usize, bias: u64, rows: usize, cols: usize, act: i32) -> anyhow::Result<()> {
        self.run("vit_bias", &[], [cols.div_ceil(256), rows, 1], &[&y, &bias, &(stride as u32), &(cols as u32), &act])
    }
    fn vit_rope(&self, x: u64, n: usize, nh: usize, hd: usize, m: usize, mx: usize, base: f32) -> anyhow::Result<()> {
        let ts = base.powf(-2.0 / (hd / 2) as f32);
        self.run("vit_rope", &[], [n, 1, 1], &[&x, &(nh as u32), &(hd as u32), &(m as u32), &(mx as u32), &ts])
    }
    fn gemm_x16_ok(&self, w: &GpuTensor) -> bool {
        w.ty == GgmlType::F16 && self.0.coop && w.ptr % 16 == 0 && w.cols % 64 == 0 && w.rows % 8 == 0
            && spv_smem::shared_bytes("gemm_x16", &[], 0).is_ok_and(|b| b <= self.0.smem_limit)
    }
    fn to_f16(&self, x: u64, out: u64, rest: u64, n: usize) -> anyhow::Result<()> {
        ensure!(n % 2 == 0 && n <= 65535 * 512, "to_f16: {n} values");
        self.run("to_f16", &[], [n.div_ceil(512), 1, 1], &[&x, &out, &rest, &(n as u32)])
    }
    fn gemm_x16(&self, w: &GpuTensor, n: usize, x: u64, xs: usize, y: u64, ys: usize) -> anyhow::Result<()> {
        ensure!(self.gemm_x16_ok(w) && xs % 8 == 0 && x % 16 == 0 && ys % 4 == 0 && y % 16 == 0, "gemm_x16: {} x {}, strides {xs} and {ys}", w.rows, w.cols);
        self.run("gemm_x16", &[], [w.rows.div_ceil(256), n.div_ceil(256), 1], &[&w.ptr, &x, &y, &(n as u32), &(xs as u32), &(ys as u32), &(w.rows as u32), &((w.cols / 64) as u32), &w.scale])
    }
    fn swiglu_f16(&self, x: u64, out: u64, rest: u64, n: usize, rows: usize, s: f32) -> anyhow::Result<()> {
        ensure!(n % 512 == 0 && rows <= 65535, "swiglu_f16: {rows} rows of {n}");
        self.run("swiglu_f16", &[], [n / 512, rows, 1], &[&x, &out, &rest, &(n as u32), &s])
    }
    fn vit_rope_tab(&self, x: u64, xs: usize, tab: u64, out: u64, n: usize, nh: usize, hd: usize) -> anyhow::Result<()> {
        self.run("vit_rope_tab", &[], [n, 1, 1], &[&x, &tab, &out, &(xs as u32), &(nh as u32), &(hd as u32)])
    }
    fn add_norm_f16(&self, x: u64, y: u64, w: u64, out: u64, n: usize, rows: usize, eps: f32) -> anyhow::Result<()> {
        ensure!(n % 8 == 0 && n <= 4096 && rows <= 65535, "add_norm_f16: {rows} rows of {n}");
        self.run("add_norm_f16", &[], [rows, 1, 1], &[&x, &y, &w, &out, &(n as u32), &eps])
    }
    fn vit_v_tiles(&self, v: u64, vs: usize, out: u64, n: usize, nh: usize, hd: usize) -> anyhow::Result<()> {
        ensure!(hd == 128, "vit_v_tiles: head dim {hd}");
        self.run("vit_v_tiles", &[], [16 * n.div_ceil(64), nh, 1], &[&v, &out, &(n as u32), &(nh as u32), &(vs as u32)])
    }
    fn vit_x16_ok(&self, hd: usize) -> bool {
        // The kernel relies on where the driver keeps a matrix's elements (`layout_test`).
        hd == 128 && self.0.coop && self.0.st().gemmi_r && spv_smem::shared_bytes("vit_attn_x16", &[], 0).is_ok_and(|b| b <= self.0.smem_limit)
    }
    fn vit_attn_x16(&self, q: u64, k: u64, v: u64, out: u64, half: bool, n: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        ensure!(self.vit_x16_ok(hd), "vit_attn_x16: head dim {hd} or this device");
        self.run("vit_attn_x16", &[], [n.div_ceil(256), nh, 1], &[&q, &k, &v, &out, &(n as u32), &(nh as u32), &(scale * std::f32::consts::LOG2_E), &(half as u32)])
    }
    fn vit_attn(&self, q: u64, k: u64, v: u64, out: u64, n: usize, nh: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        ensure!(hd > 0 && hd <= 128, "vit_attn: head dim {hd} not supported");
        // Cooperative matrices: the head padded to 80 (STRATA_VIT_SCALAR=1 keeps the scalar kernel).
        if self.0.coop && hd <= 80 && hd % 8 == 0 && std::env::var_os("STRATA_VIT_SCALAR").is_none() {
            return self.run("vit_attn_cm", &[], [n.div_ceil(64), nh, 1], &[&q, &k, &v, &out, &(n as u32), &(nh as u32), &(hd as u32), &scale]);
        }
        // A few heads a submission: for thousands of rows all of them take seconds on a small GPU, and drivers reset one that
        // works on a submission for too long (2 s on Windows, 10 s with amdgpu).
        let step = ((1 << 26) / (n * n)).clamp(1, nh);
        for h in (0..nh).step_by(step) {
            let at = (4 * h * hd) as u64;
            self.run("vit_attn", &[0, hd as u32], [n.div_ceil(32), step.min(nh - h), 1], &[&(q + at), &(k + at), &(v + at), &(out + at), &(n as u32), &(nh as u32), &scale])?;
            if step < nh { self.sync()?; }
        }
        Ok(())
    }
    fn ink_ffn_sum_n(&self, acc: u64, d: u64, wts: u64, ne: usize, n: usize, nt: usize, cpu: u64) -> anyhow::Result<()> {
        self.run("ink_ffn_sum", &[], [n.div_ceil(256), nt, 1], &[&acc, &d, &wts, &cpu, &(ne as u32), &(n as u32)])
    }
    fn ink_route(&self, logits: u64, bias: u64, ids: u64, wts: u64, gu_sc: u64, dn_sc: u64, gsc_out: u64, n_expert: usize, k: usize, exp_scale: f32, rows: usize) -> anyhow::Result<()> {
        ensure!(n_expert <= 512 && k <= 32, "ink_route: n_expert={n_expert} k={k}");
        self.run("ink_route", &[], [rows, 1, 1], &[&logits, &bias, &ids, &wts, &gu_sc, &dn_sc, &gsc_out, &(n_expert as u32), &(k as u32), &exp_scale])
    }
    fn ink_moe_ffn(
        &self,
        rlogits: u64, bias: u64, ids: u64, wts: u64, gu_sc: u64, dn_sc: u64, gsc_out: u64,
        n_expert: usize, k: usize, exp_scale: f32, nt: usize,
        gu_ty: GgmlType, gu_rows: usize, gu_cols: usize, gu_w: u64, gu_stride: usize,
        dn_ty: GgmlType, dn_rows: usize, dn_cols: usize, dn_w: u64, dn_stride: usize,
        hn: u64, n: usize, xh: u64, y: u64, xq: u64, d: u64,
        nf: usize, beta: f32, lin_beta: f32,
    ) -> anyhow::Result<()> {
        let np = nt * k;
        if nt >= 2 && nt <= 4 && k <= 8 && n_expert <= 512 && !gu_ty.float_x() && !dn_ty.float_x() && nf % 32 == 0 && xh != 0 {
            if let (Some((gu_k, gu_spec, gu_rpw, gu_gx)), Some((dn_k, dn_spec, dn_rpw, dn_gx))) = (
                self.ink_moe_plan(gu_ty, gu_rows, gu_cols, nt, true),
                self.ink_moe_plan(dn_ty, dn_rows, dn_cols, nt, true),
            ) {
                let gu_nc = gemv_cols(self.0.llama, gu_ty, gu_cols)?;
                let dn_nc = gemv_cols(self.0.llama, dn_ty, dn_cols)?;
                let (ind_buf, ind_addr) = {
                    let st = self.0.st();
                    (st.moe_ind.0, st.moe_ind.2)
                };
                let uniq_ids = ind_addr;
                let uniq_masks = ind_addr + 128;
                let ind_args = ind_addr + 256;
                self.run(
                    "ink_route_compact", &[], [1, 1, 1],
                    &[
                        &rlogits, &bias, &ids, &wts, &gu_sc, &dn_sc, &gsc_out,
                        &uniq_ids, &uniq_masks, &ind_args,
                        &(n_expert as u32), &(k as u32), &exp_scale, &(nt as u32), &(gu_gx as u32), &(dn_gx as u32),
                    ],
                )?;
                {
                    let mut st = self.0.st();
                    let cb = self.0.cb(&mut st)?;
                    self.0.barrier_indirect(cb);
                }
                self.run_indirect(
                    gu_k, &gu_spec, ind_buf, 256,
                    &[&gu_w, &uniq_ids, &xh, &y, &(gu_stride as u64), &uniq_masks, &0u64, &(gu_rows as u32), &gu_nc, &(k as u32), &(nt as u32), &(gu_rpw as u32)],
                )?;
                self.situ_q(y, nf, np, gsc_out, beta, lin_beta, xq)?;
                self.run_indirect(
                    dn_k, &dn_spec, ind_buf, 268,
                    &[&dn_w, &uniq_ids, &xq, &d, &(dn_stride as u64), &uniq_masks, &0u64, &(dn_rows as u32), &dn_nc, &1u32, &(np as u32), &(dn_rpw as u32)],
                )?;
                return Ok(());
            }
        }
        self.ink_route(rlogits, bias, ids, wts, gu_sc, dn_sc, gsc_out, n_expert, k, exp_scale, nt)?;
        self.moe_gemv(gu_ty, gu_rows, gu_cols, gu_w, gu_stride, ids, np, hn, n, k, y, None, xh)?;
        if dn_ty.float_x() || nf % 32 != 0 {
            self.situ(y, nf, np, gsc_out, beta, lin_beta)?;
            self.moe_gemv_dup(dn_ty, dn_rows, dn_cols, dn_w, dn_stride, ids, np, y, 2 * nf, 1, d, None, 0, nt)
        } else {
            self.situ_q(y, nf, np, gsc_out, beta, lin_beta, xq)?;
            self.moe_gemv_dup(dn_ty, dn_rows, dn_cols, dn_w, dn_stride, ids, np, y, 2 * nf, 1, d, None, xq, nt)
        }
    }
    fn hadamard(&self, x: u64, u: u64, s: u64, perm: u64, out: u64, n: usize, block: usize, rows: usize) -> anyhow::Result<()> {
        // A block is one workgroup of at most 128 invocations (what every Vulkan device takes) and 16 KB of shared floats.
        ensure!((2..=4096).contains(&block), "prism.hadamard.block_size {block}: 2 to 4096 on Vulkan");
        self.run("hadamard", &[self.0.llama, block as u32, block.min(128) as u32], [n / block, rows, 1], &[&x, &u, &s, &perm, &out, &(n as u32), &(1.0 / (block as f32).sqrt())])
    }
    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()> {
        self.run("ssm_gates", &[], [n.div_ceil(256), 1, 1], &[&beta, &g, &dt_bias, &a, &(n as u32), &(nv as u32)])
    }
    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()> {
        self.run("conv_silu", &[], [ch.div_ceil(128), 1, 1], &[&qkv, &state, &w, &y, &(ch as u32), &(kw as u32), &(nn as u32), &eps, &0u64])
    }
    fn conv_silu_rows(&self, qkv: u64, tab: u64, states: &[u64], w: u64, y: u64, ch: usize, kw: usize, eps: f32) -> anyhow::Result<()> {
        self.run("conv_silu", &[], [ch.div_ceil(128), states.len(), 1], &[&qkv, &0u64, &w, &y, &(ch as u32), &(kw as u32), &0u32, &eps, &tab])
    }
    fn deltanet_rows(&self, y: u64, tab: u64, states: &[u64], beta: u64, g: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, ych: usize) -> anyhow::Result<()> {
        let (nc, sgs, rows) = self.delta_cfg(dk, dv)?;
        self.run("deltanet", &self.delta_spec(1, nc, sgs, false), [nv, dv.div_ceil(8 * rows), states.len()], &[&y, &0u64, &beta, &g, &o, &0u64, &0u64, &0u64, &tab, &(nk as u32), &(nv as u32),
            &(interleave as u32), &(dk as u32), &(dv as u32), &scale, &1u32, &(ych as u32), &0u32])
    }
    fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        self.deltanet_strided(y, s, beta, g, dt_bias, a, o, nk, nv, interleave, dk, dv, scale, t, ych, snap, nsnap, 1)
    }
    fn delta_snap_stride(&self) -> usize { crate::gpu_model::SNAP_STRIDE }
    fn deltanet_strided(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize, snap_stride: usize) -> anyhow::Result<()> {
        if t >= 16 && nsnap == 0 && dk == 128 && dv % 16 == 0 && ych % 4 == 0
            && (self.0.wave64 || self.0.request_sg) && self.0.delta_sg >= 16
            && std::env::var_os("STRATA_VK_NO_DELTA_CHUNK").is_none()
        {
            return self.run("deltanet_chunk", &[], [nv, dv / 16, 1], &[
                &y, &s, &beta, &g, &o, &dt_bias, &a,
                &(nk as u32), &(nv as u32), &(interleave as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32),
            ]);
        }
        let (nc, sgs, rows) = self.delta_cfg(dk, dv)?;  // rows: state rows per workgroup / 8, as before
        let spec = self.delta_spec(snap_stride, nc, sgs, true);
        self.run("deltanet", &spec, [nv, dv.div_ceil(8 * rows), 1], &[&y, &s, &beta, &g, &o, &snap, &dt_bias, &a, &0u64, &(nk as u32), &(nv as u32),
            &(interleave as u32), &(dk as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32), &(nsnap as u32)])
    }
    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
        // In runs of tokens that keep the grid within 65535 workgroups (the guaranteed size): each run leaves the
        // state at its end for the next, so the result is the one long launch's. The snapshots are the first run's.
        let step = (65535 * 256 / ch.max(1)).max(1);
        ensure!(t <= step || nsnap < step, "conv_seq: {nsnap} snapshots over runs of {step} tokens");
        for t0 in (0..t).step_by(step) {
            let (m, off) = (step.min(t - t0), 4 * (t0 * ch) as u64);
            let (sn, ns) = if t0 == 0 { (snap, nsnap) } else { (0, 0) };
            self.run("conv_seq", &[], [(m * ch).div_ceil(256), 1, 1], &[&(qkv + off), &state, &w, &(y + off), &(ch as u32), &(kw as u32), &(m as u32)])?;
            self.run("conv_state", &[], [ch.div_ceil(256), 1, 1], &[&(qkv + off), &state, &sn, &(ch as u32), &(kw as u32), &(m as u32), &(ns as u32)])?;
        }
        Ok(())
    }
    fn dflash2_conv(&self, x: u64, dyn_w: u64, base: u64, out: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> anyhow::Result<()> {
        self.run("dflash2_conv", &[], [h.div_ceil(256), t, 1], &[&x, &dyn_w, &base, &out, &(h as u32), &(gs as u32), &(k as u32), &(t as u32), &(part as u32)])
    }
    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        let name = match hd { 64 => "attn_prefill_64", 128 => "attn_prefill_128", 256 => "attn_prefill_256",
            _ => anyhow::bail!("attention prefill: head_dim {hd} unsupported (64, 128 or 256)") };
        if t == 0 { return Ok(()); }
        // A chunk's prefill attention is t * (pos + t) query-key pairs, which can grow past the driver's job timeout
        // at a long context. Cut it into query slices, each its own submit, so no one job runs that long. The budget
        // is query-key pairs per slice; STRATA_VK_ATTN_BUDGET overrides it (0 turns slicing off). 2^30 does not split
        // the reported chunk 4096 at position 131072, so the default is 2^28: about 0.45 s on the 3060, and about
        // 3.5 s at the 8x slower AMD pace the report implies. That is the cooperative-matrix kernel. Without
        // cooperative matrices (tiled, dp, llama numerics) a pair costs about 8x more: measured 13 ns on the 3060
        // (attn_prefill_tile, Flash-Next, q8 KV), so 2^28 did not split chunk 4096 below position 61440 while one
        // job there already ran 2.5 s on the 3060 and past 10 s on RDNA2 (#42). Their default is 2^25, 0.44 s on
        // the 3060.
        // STRATA_VK_ATTN_ADAPTIVE=1 sizes the slices from the device's own measured rate: a probe
        // dispatch (1/8 of the fixed default) times the card once per attention shape, and every slice
        // is then STRATA_VK_ATTN_TARGET_MS (1 s by default) of that card's work — inside the
        // driver's job timeout at any depth. A shape with no rate yet runs the probe before its first slice.
        let pos = self.step_pos(step)?;
        let default = if self.0.coop && self.0.llama == 0 { 1 << 28 } else { 1 << 25 };
        let over = std::env::var("STRATA_VK_ATTN_BUDGET").ok().and_then(|v| v.parse::<usize>().ok());
        let adaptive = adaptive_on(std::env::var("STRATA_VK_ATTN_ADAPTIVE").ok());
        let target_ms = attn_target_ms(std::env::var("STRATA_VK_ATTN_TARGET_MS").ok());
        let qsa = qm != 0;
        let rate = if adaptive { shape_rate(&self.0.attn_rates.lock().unwrap(), hd, nh, nkv, qsa) } else { 0 };
        let mut budget = attn_budget(over, rate, adaptive, default, target_ms);
        let coop_fits = self.0.coop
            && spv_smem::shared_bytes_split(name, &[], self.0.kv_k_mode, self.0.kv_v_mode)? <= self.0.smem_limit;
        let run = |q_off: usize, n: usize| -> anyhow::Result<()> {
            let q = q + (4 * nh * hd) as u64 * q_off as u64;
            let out = out + (4 * nh * hd) as u64 * q_off as u64;
            let qg = if qg != 0 { qg + (4 * nh * 2 * hd) as u64 * q_off as u64 } else { 0 };
            if self.0.llama != 0 {
                return self.run("attn_prefill_llama", &[0, hd as u32], [n, nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)]);
            }
            if !coop_fits {
                if self.0.dp_tile {
                    // One workgroup: 32 (query, head) tasks of one KV head, sharing a 32 KB K/V tile. hper query heads
                    // per KV head, bq queries each; h groups when there are more than 32 heads per KV head.
                    let g = nh / nkv;
                    let hper = g.min(32);
                    let bq = 32 / hper;
                    let hgroups = g.div_ceil(hper);
                    // The int8-dot family runs this dispatch over the hardware 4x8 dots when the gate is on and
                    // head_dim is 128 or 256; else the f16 tile.
                    let dotk = self.0.attn_dotk && (hd == 128 || hd == 256);
                    if self.0.attn_dotk && !self.0.dotk_logged.swap(true, std::sync::atomic::Ordering::Relaxed) {
                        eprintln!("vk attn int8-dot: {} (hd={hd}, K mode {})", if dotk { "int8-dot tile kernel active" } else { "f16 tile, head_dim not 128/256" }, self.0.kv_k_mode);
                    }
                    let tile = if dotk { "attn_prefill_tile_dot" } else { "attn_prefill_tile" };
                    return self.run(tile, &[0, hd as u32], [n.div_ceil(bq), nkv * hgroups, 1],
                        &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32),
                          &(bq as u32), &(hper as u32), &(hgroups as u32), &(q_off as u32), &sink, &(win as i32)]);
                }
                return self.run("attn_prefill_dp", &[0, (hd / 32) as u32], [n.div_ceil(4), nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)]);
            }
            self.run(name, &[], [n.div_ceil(64), nh, 1], &[&q, &kc, &vc, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale, &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32)])
        };
        // The probe recomputes queries [0, n) into the same output; the slices below overwrite them with
        // the same arithmetic, so the result stays bit-exact. The fence wait covers any backlog, so the
        // measured rate can only be slow — smaller slices than optimal, never larger. It is sized for the
        // kernel that will run — the coop default only when the coop kernel fits, else the tile/dp pace —
        // and skipped under 2^20 pairs, where the clock measures launch overhead rather than the card:
        // that call keeps the fixed default (work that small is never sliced by it), and the shape's
        // next, bigger call probes.
        if over.is_none() && adaptive && rate == 0 {
            let probe_default = if coop_fits && self.0.llama == 0 { 1 << 28 } else { 1 << 25 };
            let n = probe_queries(probe_default, pos, t);
            let pairs = (n as f64) * ((pos + n) as f64);
            if pairs >= (1 << 20) as f64 {
                let t0 = std::time::Instant::now();
                run(0, n)?;
                let mut st = self.0.st();
                self.0.submit(&mut st, None, true)?;
                drop(st);
                let secs = t0.elapsed().as_secs_f64().max(1e-6);
                let r = ((pairs / secs) as usize).max(1);
                record_rate(&mut self.0.attn_rates.lock().unwrap(), AttnShape { hd, nh, nkv, qsa }, r);
                eprintln!("vk attn adaptive: probe n={n} pos={pos} pairs={pairs:.3e} in {secs:.4}s -> {r} pairs/s (hd={hd} nh={nh} nkv={nkv} qsa={qsa})");
                budget = attn_budget(over, r, adaptive, default, target_ms);
            }
        }
        let per_slice = if budget == 0 { t } else { (budget / pos.saturating_add(t).max(1)).max(1).min(t) };
        let sliced = per_slice < t;
        for q_off in (0..t).step_by(per_slice) {
            let n = per_slice.min(t - q_off);
            run(q_off, n)?;
            if sliced {
                let mut st = self.0.st();
                self.0.submit(&mut st, None, false)?;
            }
        }
        Ok(())
    }
    /// `attn_prefill_m` over the paged KV pool: as `attn_decode_q_paged`, the query tokens' causal keys resolve
    /// through the page table (the PAGED specialization of the coop and dp kernels). The sliced submits, the QSA mask,
    /// sink and window are `attn_prefill_m`'s; the llama-numerics and tiled non-coop kernels are not paged yet.
    fn attn_prefill_m_paged(&self, q: u64, pool_k: u64, pool_v: u64, ring_k: u64, ring_v: u64, page_table: u64,
                            qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32,
                            page_size: usize, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        ensure!(self.0.llama == 0, "paged prefill attention: llama numerics not implemented");
        ensure!(!self.0.dp_tile, "paged prefill attention: the tiled non-coop kernel is not paged yet");
        if self.0.coop { ensure!([64, 128, 256].contains(&hd), "attention prefill: head_dim {hd} unsupported (64, 128 or 256)"); }
        if t == 0 { return Ok(()); }
        let pos = self.step_pos(step)?;
        let default = 1 << 25;
        let over = std::env::var("STRATA_VK_ATTN_BUDGET").ok().and_then(|v| v.parse::<usize>().ok());
        let adaptive = adaptive_on(std::env::var("STRATA_VK_ATTN_ADAPTIVE").ok());
        let target_ms = attn_target_ms(std::env::var("STRATA_VK_ATTN_TARGET_MS").ok());
        let qsa = qm != 0;
        let rate = if adaptive { shape_rate(&self.0.attn_rates.lock().unwrap(), hd, nh, nkv, qsa) } else { 0 };
        let mut budget = attn_budget(over, rate, adaptive, default, target_ms);
        let coop_fits = self.0.coop;
        let run = |q_off: usize, n: usize| -> anyhow::Result<()> {
            let q = q + (4 * nh * hd) as u64 * q_off as u64;
            let out = out + (4 * nh * hd) as u64 * q_off as u64;
            let qg = if qg != 0 { qg + (4 * nh * 2 * hd) as u64 * q_off as u64 } else { 0 };
            let args: [&dyn Arg; 19] = [&q, &pool_k, &pool_v, &qg, &out, &step, &(n as u32), &(nh as u32), &(nkv as u32), &scale,
                &qm, &(mw as u32), &(q_off as u32), &sink, &(win as i32), &page_table, &ring_k, &ring_v, &(page_size as u32)];
            if self.0.coop {
                let name = match hd { 64 => "attn_prefill_64", 128 => "attn_prefill_128", _ => "attn_prefill_256" };
                self.run(name, &[0, 1], [n.div_ceil(64), nh, 1], &args)
            } else {
                self.run("attn_prefill_dp", &[0, (hd / 32) as u32, 1], [n.div_ceil(4), nh, 1], &args)
            }
        };
        if over.is_none() && adaptive && rate == 0 {
            let probe_default = if coop_fits { 1 << 28 } else { 1 << 25 };
            let n = probe_queries(probe_default, pos, t);
            let pairs = (n as f64) * ((pos + n) as f64);
            if pairs >= (1 << 20) as f64 {
                let t0 = std::time::Instant::now();
                run(0, n)?;
                let mut st = self.0.st();
                self.0.submit(&mut st, None, true)?;
                drop(st);
                let secs = t0.elapsed().as_secs_f64().max(1e-6);
                let r = ((pairs / secs) as usize).max(1);
                record_rate(&mut self.0.attn_rates.lock().unwrap(), AttnShape { hd, nh, nkv, qsa }, r);
                eprintln!("vk attn adaptive: probe n={n} pos={pos} pairs={pairs:.3e} in {secs:.4}s -> {r} pairs/s (hd={hd} nh={nh} nkv={nkv} qsa={qsa})");
                budget = attn_budget(over, r, adaptive, default, target_ms);
            }
        }
        let per_slice = if budget == 0 { t } else { (budget / pos.saturating_add(t).max(1)).max(1).min(t) };
        let sliced = per_slice < t;
        for q_off in (0..t).step_by(per_slice) {
            run(q_off, per_slice.min(t - q_off))?;
            if sliced {
                let mut st = self.0.st();
                self.0.submit(&mut st, None, false)?;
            }
        }
        Ok(())
    }
    /// attn_prefill_gather.comp: one workgroup per (token, KV head), flat in depth (about idx_top_k cells a token),
    /// so a chunk is one dispatch; the sweep's query slicing against amdgpu's job timeout is not needed.
    fn attn_prefill_gather(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize,
                           hd: usize, scale: f32, sel: u64, sst: usize) -> anyhow::Result<()> {
        ensure!(crate::cuda::attn_prefill_gather_reads_kv(self.0.kv_k_mode, self.0.kv_v_mode), "attn_prefill_gather: a turbo K/V cache needs the rotated Q");
        ensure!(crate::cuda::attn_prefill_gather_fits(nh, nkv, hd),
                "attn_prefill_gather: head_dim {hd} with {nh} heads on {nkv} KV heads unsupported (256, group 1/2/4/8/12/16)");
        if t == 0 { return Ok(()); }
        self.run("attn_prefill_gather", &[0, (nh / nkv) as u32], [t, nkv, 1],
                 &[&q, &kc, &vc, &qg, &out, &step, &sel, &(sst as u32), &(nh as u32), &(nkv as u32), &scale])
    }
    /// Supports all K/V cache modes including turbo4/turbo3/turbo2 (`attn_prefill_gather.comp` rotates Q and V).
    fn has_qsa_gather(&self) -> bool { crate::cuda::attn_prefill_gather_reads_kv(self.0.kv_k_mode, self.0.kv_v_mode) }
    /// Vulkan's QSA gather is opt-in: `STRATA_VK_QSA_GATHER=N` with N > 0 is the prompt-position threshold; unset or
    /// `0` keeps the tile sweep.
    fn qsa_gather_min(&self, _idx_top_k: usize) -> Option<usize> {
        let value = std::env::var("STRATA_VK_QSA_GATHER").ok();
        vk_qsa_gather_min(value.as_deref(), self.has_qsa_gather())
    }
    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()> {
        // In runs of tokens that keep the grid within 65535 workgroups; `ye` is addressed through `inv`.
        let step = (65535 * 256 / n.max(1)).max(1);
        let at = |a: u64, per: usize, t0: usize| if a == 0 { 0 } else { a + 4 * (t0 * per) as u64 };
        for t0 in (0..t).step_by(step) {
            let m = step.min(t - t0);
            self.run("moe_combine_seq", &[], [(m * n).div_ceil(256), 1, 1], &[&at(x, n, t0), &ye, &at(wts, k, t0), &at(inv, k, t0), &at(sh, n, t0), &at(sg, 1, t0),
                &(k as u32), &(n as u32), &(m as u32)])?;
        }
        Ok(())
    }
    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()> {
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &0u64, &0u32])
    }
    fn norm_gate_q(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        // llama numerics take one scale per 256 values, more than a head.
        if self.0.llama != 0 || n % 32 != 0 { self.norm_gate(o, w, z, n, heads, eps)?; return Ok(0); }
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &xq, &0u32])?;
        Ok(xq)
    }
    fn norm_gate_sig(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, xq: u64) -> anyhow::Result<u64> {
        let xq = if self.0.llama != 0 || n % 32 != 0 { 0 } else { xq };
        self.run("norm_gate", &[], [heads, 1, 1], &[&o, &w, &z, &(n as u32), &eps, &xq, &1u32])?;
        Ok(xq)
    }
    fn hc_silu(&self, x: u64, sc: f32, n: usize) -> anyhow::Result<()> { self.run("hc_silu", &[], [n.div_ceil(256), 1, 1], &[&x, &sc, &(n as u32)]) }
    fn hc_mix(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        self.run("hc_mix", &[], [n.div_ceil(256), nt, 1], &[&xn, &g, &out, &(n as u32), &(hc as u32)])
    }
    // The norm quantizes each stream row of n on its own, so its rows are quant_xq's only when n is whole 32-blocks.
    fn hc_norm_xq(&self, n: usize) -> bool { n % 32 == 0 }
    fn hc_write_norm(&self, r: u64, out: u64, inj: u64, w: u64, xn: u64, n: usize, hc: usize, nt: usize, clear: bool, eps: f32, cnt: u64, xq: u64) -> anyhow::Result<()> {
        if hc == 0 || nt == 0 { return Ok(()); }
        if hc >= 256 || (clear && cnt == 0) {
            self.hc_write(r, out, inj, n, hc, nt, clear)?;
            return self.rms_norm_streams(r, w, xn, n, hc, nt, eps, xq);
        }
        let inline_xq = xq != 0 && n % 32 == 0 && (self.0.llama == 0 || n % 256 == 0);
        let q = if inline_xq { xq } else { 0u64 };
        self.run("hc_write_norm", &[self.0.llama], [hc, nt, 1],
            &[&r, &out, &inj, &w, &xn, &q, &cnt, &(n as u32), &(hc as u32), &(clear as u32), &eps])?;
        if xq != 0 && !inline_xq { self.quant_xq(xn, hc * n, hc * n, nt, xq)?; }
        Ok(())
    }
    fn hc_mix_q(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<()> {
        if xq == 0 || hc >= 256 || n % 32 != 0 || (self.0.llama != 0 && n % 256 != 0) {
            self.hc_mix(xn, g, out, n, hc, nt)?;
            if xq != 0 { self.quant_xq(out, n, n, nt, xq)?; }
            return Ok(());
        }
        self.run("hc_mix_q", &[self.0.llama], [n.div_ceil(256), nt, 1], &[&xn, &g, &out, &xq, &(n as u32), &(hc as u32)])
    }
    fn hc_up_mix_q(&self, up: &GpuTensor, lo: u64, xn: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<bool> {
        if self.0.llama != 0 || up.ty != GgmlType::Q8_0 || up.rows != hc * n
            || up.cols == 0 || up.cols > 1024 || up.cols % 256 != 0
            || n % 32 != 0 || hc == 0 || hc > 16 || nt == 0
        {
            return Ok(false);
        }
        let (nt_spec, gy) = if nt <= 4 { (nt as u32, 1usize) } else { (1u32, nt) };
        self.run("hc_up_mix_q", &[self.0.llama, nt_spec], [n / 32, gy, 1], &[
            &up.ptr, &lo, &xn, &out, &xq,
            &(up.cols as u32), &(n as u32), &(hc as u32), &up.scale, &(nt as u32),
        ])?;
        Ok(true)
    }
    fn hc_write(&self, r: u64, out: u64, inj: u64, n: usize, hc: usize, nt: usize, clear: bool) -> anyhow::Result<()> {
        self.run("hc_write", &[], [n.div_ceil(256), nt, 1], &[&r, &out, &inj, &(n as u32), &(hc as u32), &(clear as u32)])
    }
    #[cfg(feature = "cvec")]
    fn cvec_apply(&self, r: u64, dir: u64, s: u64, on: u64, mode: i32, layer: i32, n: usize, hc: usize, nt: usize, on_stride: i32) -> anyhow::Result<()> {
        self.run("cvec_apply", &[], [hc, nt, 1], &[&r, &dir, &s, &on, &(mode as u32), &(layer as u32), &(n as u32), &(hc as u32), &(on_stride as u32)])
    }
    fn ple_gate(&self, key: u64, query: u64, value: u64, gated: u64, n: usize, hc: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ple_gate", &[], [hc, nt, 1], &[&key, &query, &value, &gated, &(n as u32)])
    }
    fn ple_conv(&self, r: u64, gated: u64, norm: u64, kw: u64, ring: u64, step: u64, d: usize, nt: usize) -> anyhow::Result<()> {
        self.run("ple_conv", &[], [d.div_ceil(256), 1, 1], &[&r, &gated, &norm, &kw, &ring, &step, &(d as u32), &(nt as u32)])
    }
    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()> {
        // q8/q4: each subgroup quantizes one 32-value block of one row.
        ensure!((self.0.kv_k_mode == 0 && self.0.kv_v_mode == 0) || (hd % 32 == 0 && n % hd == 0), "quantized KV cache: head_dim {hd} is not a multiple of 32");
        let turbo = crate::cuda::kv_turbo(self.0.kv_k_mode) || crate::cuda::kv_turbo(self.0.kv_v_mode);
        ensure!(!turbo || hd % 128 == 0, "turbo KV cache: head_dim {hd} is not a multiple of 128");
        // The paged fields ride the push constants as zeros (the shader's P declares them; PAGED stays off).
        self.run("kv_store", &[], [(n * t).div_ceil(256), 1, 1], &[&k, &v, &kc, &vc, &step, &(n as u32), &((n * t) as u32), &(hd as u32), &0u64, &0u32])
    }
    /// `kv_store` into the layer's paged pool: each written token's cell resolves through the page table (written
    /// pages are resident by `prepare`). The turbo modes' inverse rotation is not in the paged store yet.
    fn kv_store_paged(&self, k: u64, v: u64, pool_k: u64, pool_v: u64, page_table: u64, n: usize, t: usize, step: u64, hd: usize, page_size: usize) -> anyhow::Result<()> {
        ensure!((self.0.kv_k_mode == 0 && self.0.kv_v_mode == 0) || (hd % 32 == 0 && n % hd == 0), "quantized KV cache: head_dim {hd} is not a multiple of 32");
        ensure!(self.0.kv_k_mode < 4 && self.0.kv_v_mode < 4, "paged KV store: the turbo modes are not implemented");
        self.run("kv_store", &[0, 1], [(n * t).div_ceil(256), 1, 1],
            &[&k, &v, &pool_k, &pool_v, &step, &(n as u32), &((n * t) as u32), &(hd as u32), &page_table, &(page_size as u32)])
    }
    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()> {
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, 0, 0, 0, sink, win, 0, ATT_SPLITS, None)
    }
    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        let xq = if self.0.llama != 0 { 0 } else { xq };
        self.attn(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, xq, sel, sst, sink, win, 0, ATT_SPLITS, None)?;
        Ok(xq)
    }
    /// `attn_decode_q` over the paged KV pool: the layer's pool K/V bases, the ring slot bases and the page table,
    /// resolved per key position by the PAGED specialization (as `ink_attn_paged` does for Inkling 2).
    fn attn_decode_q_paged(&self, q: u64, pool_k: u64, pool_v: u64, ring_k: u64, ring_v: u64, page_table: u64,
                           qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32,
                           gq_min: i32, nt: usize, page_size: usize, xq: u64, sel: u64, sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        ensure!(self.0.llama == 0, "paged decode attention: llama numerics not implemented");
        self.attn(q, pool_k, pool_v, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, xq, sel, sst, sink, win, 0, ATT_SPLITS,
                  Some((page_table, ring_k, ring_v, page_size)))?;
        Ok(xq)
    }
    fn qsa_pool(&self, ik: u64, ring: u64, pool: u64, w: u64, step: u64, t: usize, n_rot: usize, base: f32, eps: f32, off: usize) -> anyhow::Result<()> {
        ensure!(off == 0, "vulkan: QSA under a sliding K/V window is not implemented");
        let ts = (base as f64).powf(-2.0 / n_rot as f64);
        self.run("qsa_pool", &[], [t / 4 + 1, 1, 1], &[&ik, &ring, &pool, &w, &step, &Ts(ts, self.0.fp64), &(t as u32), &(n_rot as u32), &eps])
    }
    fn qsa_select(&self, q: u64, pool: u64, score: u64, sel: u64, mask: u64, step: u64, r0: usize, rows: usize, nbs: usize, top: usize, sst: usize, mw: usize, _win: usize, _par: bool) -> anyhow::Result<()> {
        // `_win` (a sliding K/V window) is always 0 here: a QSA model on Vulkan opens none (`kv_reserve`).
        self.run("qsa_score", &[], [64, rows.div_ceil(8), 1], &[&q, &pool, &score, &step, &(r0 as i32), &(rows as u32), &(nbs as u32), &(top as u32)])?;
        self.run("qsa_select", &[], [rows, 1, 1], &[&score, &sel, &mask, &step, &(r0 as i32), &(nbs as u32), &(top as u32), &(sst as u32), &(mw as u32)])
    }
    fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()> {
        ensure!(n <= 512 && k <= 32, "router_topk: {n} experts, top {k}");
        self.run("router_topk", topk_spec(n, false), [t, 1, 1], &[&p, &ids, &wts, &(n as u32), &(k as u32), &extra_scale, &(sigmoid as u32)])
    }
    fn router_topk_fp64(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize) -> anyhow::Result<()> {
        ensure!(n <= 512 && k <= 32, "router_topk: {n} experts, top {k}");
        self.run("router_topk", topk_spec(n, true), [t, 1, 1], &[&p, &ids, &wts, &(n as u32), &(k as u32), &extra_scale, &0u32])
    }
    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, sigmoid: bool, hid: u64, hmin: i32) -> anyhow::Result<()> {
        let _ = (hid, hmin);
        debug_assert_eq!(pid, 0, "the Vulkan backend has no next-layer prefetch");
        ensure!(n <= 512 && k <= 32, "moe_route: {n} experts, top {k}");
        self.run("moe_route", topk_spec(n, false), [1, 1, 1], &[&p, &table, &ids, &wts, &slots, &wh, &h, &mb, &step, &(n as u32), &(k as u32), &extra_scale, &(nh as u32), &(h_off as u32), &(t as u32), &(sigmoid as u32)])
    }
    fn moe_route_fp64(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, hid: u64, hmin: i32) -> anyhow::Result<()> {
        let _ = (hid, hmin);
        debug_assert_eq!(pid, 0, "the Vulkan backend has no next-layer prefetch");
        ensure!(n <= 512 && k <= 32, "moe_route: {n} experts, top {k}");
        self.run("moe_route", topk_spec(n, true), [1, 1, 1], &[&p, &table, &ids, &wts, &slots, &wh, &h, &mb, &step, &(n as u32), &(k as u32), &extra_scale, &(nh as u32), &(h_off as u32), &(t as u32), &0u32])
    }
    fn moe_indirect_supported(&self) -> bool { true }
    fn moe_prefetch_supported(&self) -> bool { !self.0.gfx11 && !self.0.igpu }
    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()> {
        let err = self.0.st().err.3;
        self.run("moe_combine", &[], [n.div_ceil(256), t, 1], &[&x, &ye, &w, &sh, &sg, &mb, &step, &slots, &err, &(k as u32), &(y_off as u32), &(n as u32)])?;
        if mb != 0 { self.0.skip_rest(&mut self.0.st())?; }
        Ok(())
    }
    fn moe_down_needs_float_input(&self, ty: GgmlType, cols: usize, tokens: usize) -> bool {
        mellum_q8_1_input(self.6, ty) || self.mellum_q45_down_float_gemv(ty, cols, tokens)
    }
    fn moe_down_combine(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, slots: u64, k: usize, h: u64, ye: u64, xq: u64,
                        x: u64, wh: u64, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, t: usize) -> anyhow::Result<()> {
        let float_down = self.mellum_q45_down_float_gemv(ty, cols, t);
        if float_down || t > 1 || xq == 0 || cols % 256 != 0 || k > 32 || !self.0.fuse_down {  // t > 1 deduplicates shared experts across tokens in moe_gemv
            self.moe_gemv_nm(ty, rows, cols, w, stride, slots, t * k, h, cols, 1, ye, None, xq, t, float_down)?;
            return self.moe_combine(x, ye, wh, k, sh, sg, mb, y_off, step, slots, rows, t);
        }
        // Rows per workgroup as moe_gemv's rows per subgroup: each subgroup takes a slot.
        let (rpw, err) = ((2048 / cols).clamp(1, 8), self.0.st().err.3);
        self.run("moe_down_combine", &self.wspec(ty), [rows.div_ceil(rpw), t, 1], &[&w, &slots, &xq, &(stride as u64), &x, &wh, &sh, &sg, &mb, &step,
            &err, &(rows as u32), &((cols / 256) as u32), &((t * k) as u32), &(k as u32), &(y_off as u32), &(rpw as u32)])?;
        if mb != 0 { self.0.skip_rest(&mut self.0.st())?; }
        Ok(())
    }
}

impl Vk {
    /// Sparse-attention scores of a chunk on cooperative matrices, 64 query rows a dispatch: QSA's (`nemo` None, as
    /// `qsa_score`, query r at position step[0] + r0 + r) or NemoChonk's (`nemo` = head weights and scale, as `nemo_scores`,
    /// query r at position r0 + r, keys on the f16 grid), `sst` scores a row. False, with nothing recorded, when the device
    /// or its driver does not take the kernel: the caller then runs the f32 one.
    #[allow(clippy::too_many_arguments)]
    pub fn idx_scores_cm(&self, q: u64, nemo: Option<(u64, f32)>, k: u64, out: u64, step: u64, r0: usize, rows: usize, sst: usize, top: usize) -> anyhow::Result<bool> {
        if !self.0.coop { return Ok(false); }
        static SAID: std::sync::Once = std::sync::Once::new();
        let spec = [0, nemo.is_some() as u32];
        let ready = self.0.pipeline(&mut self.0.st(), "idx_scores_cm", &spec).map(|_| ());
        if let Err(e) = ready {
            SAID.call_once(|| crate::say!("warning: vulkan: sparse-attention scores stay on the f32 kernel: {e:#}"));
            return Ok(false);
        }
        SAID.call_once(|| crate::detail!("vulkan: sparse-attention scores of prefill chunks on cooperative matrices"));
        let (w, scale) = nemo.unwrap_or((0, 1.0));
        for r in (0..rows).step_by(64) {
            self.run("idx_scores_cm", &spec, [sst.div_ceil(64).min(128), 1, 1], &[&(q + (4 * 512 * r) as u64), &(w + (4 * 4 * r) as u64), &k, &(out + (4 * sst * r) as u64),
                &step, &((r0 + r) as i32), &((rows - r).min(64) as u32), &(sst as u32), &(top as u32), &scale])?;
        }
        Ok(true)
    }
}

impl Vk {
    /// Select a dedicated lean Inkling MoE kernel (`moe_gemv_q8` for cols=1152 IQ4_NL/Q2_0 or `moe_gemv_iq8` for cols=2304 IQ*).
    fn ink_moe_plan(&self, ty: GgmlType, rows: usize, cols: usize, max_dup: usize, compact: bool) -> Option<(&'static str, Vec<u32>, usize, usize)> {
        let lean_max_nm = match max_dup.min(17) {
            0 | 1 => 1u32,
            2..=3 => 3,
            4 => 4,
            _ => return None,
        };
        let lean_rpw_num = if self.0.rdna2 { 24576 } else { 8192 };
        let lean_rpw = if lean_max_nm > 1 {
            (lean_rpw_num / cols).clamp(1, 32)
        } else {
            (4096 / cols).max(1)
        };
        if matches!(ty, GgmlType::IQ4NL | GgmlType::Q2_0) && cols == 1152 {
            let need_lds = (lean_max_nm as usize) * 1296 + 1024;
            if need_lds <= (self.0.smem_limit as usize).min(16384) {
                let mut r = ((lean_rpw + 2) / 4).max(1) * 4;
                if rows % 32 == 0 {
                    let row_blocks = rows / 8;
                    while r > 4 && row_blocks % r != 0 { r -= 4; }
                }
                let gx = rows.div_ceil(8 * r);
                let tid = if ty == GgmlType::IQ4NL { 20u32 } else { 42u32 };
                return Some(("moe_gemv_q8", vec![0, tid, lean_max_nm, compact as u32], r, gx));
            }
        }
        if matches!(ty, GgmlType::IQ1S | GgmlType::IQ1M | GgmlType::IQ2XXS | GgmlType::IQ2XS | GgmlType::IQ2S | GgmlType::IQ3XXS | GgmlType::IQ3S)
            && cols == 2304
        {
            let tbl_bytes = match ty {
                GgmlType::IQ2S => 8192usize,
                GgmlType::IQ2XS | GgmlType::IQ1S | GgmlType::IQ1M => 4096,
                GgmlType::IQ3S | GgmlType::IQ2XXS => 2048,
                GgmlType::IQ3XXS => 1024,
                _ => 0,
            };
            let need_lds = (lean_max_nm as usize) * 2592 + tbl_bytes + 16;
            if need_lds <= (self.0.smem_limit as usize).min(20480) {
                let r = ((lean_rpw + 2) / 4).max(1) * 4;
                let gx = rows.div_ceil(8 * r);
                let ws = self.wspec(ty);
                return Some(("moe_gemv_iq8", [&ws[..], &[lean_max_nm, compact as u32]].concat(), r, gx));
            }
        }
        None
    }
    fn moe_gemv_nm(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, tokens: usize, float_down: bool) -> anyhow::Result<()> {
        ensure!(xg > 0 && k % xg == 0, "moe_gemv: {k} slots in groups of {xg}");
        let (nc, ws, input_rows) = (gemv_cols(self.0.llama, ty, cols)?, self.wspec(ty), k / xg);
        let (w2, y2) = pair.unwrap_or((0, 0));
        let y_bytes = f32_span_bytes(k, rows, rows);
        // The reference indexed GEMV selects MMVQ using the token dimension (src1->ne[2]).
        // Down projections have one distinct activation row per routed expert.
        if float_down || ty.float_x() || self.mellum_q8_float_gemv(ty, cols, tokens) {
            let z = if pair.is_some() { 2 } else { 1 };
            let (vec_x, wgs, tiled, rpw, grid_x) = moe_gemv_f_dispatch(
                self.6, self.0.moe_rpw_num, self.0.wave64, self.0.igpu, rows, cols, xg, x, x_stride,
            );
            let spec = [&ws[..], &[vec_x as u32, wgs, tiled as u32]].concat();
            self.invalidate_batch_q8_1_overlap(y, y_bytes);
            if pair.is_some() { self.invalidate_batch_q8_1_overlap(y.wrapping_add(y2 as u64), y_bytes); }
            return self.run("moe_gemv_f", &spec, [grid_x, k, z], &[&w, &ids, &x, &y, &(stride as u64), &(w2 as u64), &(y2 as u64),
                &(x_stride as u32), &(rows as u32), &nc, &(xg as u32), &(rpw as u32)]);
        }
        let xq = if xq != 0 && !mellum_q8_1_input(self.6, ty) { xq } else {
            ensure!(input_rows * cols * 9 / 8 <= XQ, "moe_gemv: {input_rows} x {cols} inputs do not fit the quantized-x buffer");
            self.quant_projection(ty, x, x_stride, cols, input_rows)?;
            self.1.addr()
        };
        // Two tokens (an MTP verify step) share an expert in about one MoE call of five: the one-slot kernel reads it twice (the
        // second read comes from the L2) and is faster than the deduplicating variant, which costs registers and two barriers.
        let max_nm = match tokens.min(17) {
            0..=2 => 1u32,
            3..=4 => 4,
            5..=8 => 8,
            _ => 17,
        };
        let spec = [&ws[..], &[max_nm]].concat();
        let rpw = if max_nm > 1 {
            if self.0.moe_rpw_num == 0 { 1 } else { (self.0.moe_rpw_num / cols).clamp(1, 32) }
        } else {
            (4096 / cols).max(1)
        };
        let z = if pair.is_some() { 2 } else { 1 };
        self.invalidate_batch_q8_1_overlap(y, y_bytes);
        if pair.is_some() { self.invalidate_batch_q8_1_overlap(y.wrapping_add(y2 as u64), y_bytes); }
        self.run("moe_gemv_q", &spec, [rows.div_ceil(8 * rpw), k, z], &[&w, &ids, &xq, &y, &(stride as u64), &(w2 as u64), &(y2 as u64),
            &(rows as u32), &nc, &(xg as u32), &(input_rows as u32), &(rpw as u32)])
    }
}

/// Does memory type `f` serve an allocation wanted for `want`? Memory the GPU does not cache (AMD flags 0xc0) only
/// when asked for: it would be slow for anything else. On a discrete GPU a DEVICE_LOCAL type serves no HOST
/// allocation — it would pin VRAM — but on UMA iGPUs (`igpu`) residency means nothing: the Intel Arc 140T exposes
/// three types, every one carrying DEVICE_LOCAL and two host-visible, with no plain host-visible type at all.
fn mem_type_ok(f: vk::MemoryPropertyFlags, want: vk::MemoryPropertyFlags, igpu: bool) -> bool {
    f.contains(want) && (f & vk::MemoryPropertyFlags::from_raw(0xc0) & !want).is_empty()
        && (igpu || !f.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) || want.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL))
}

/// Unique Vulkan heap indices usable by `DEVICE` or `HOST` allocations on an integrated GPU (excluding AMD uncached
/// flags 0xc0). Matches `Inner::buffer`'s fallback from `DEVICE` to `HOST` on APUs with a small BIOS VRAM carveout.
fn igpu_heaps(m: &vk::PhysicalDeviceMemoryProperties) -> Vec<usize> {
    let ok = |f: vk::MemoryPropertyFlags, want| f.contains(want) && (f & vk::MemoryPropertyFlags::from_raw(0xc0) & !want).is_empty();
    let mut heaps = Vec::new();
    for i in 0..m.memory_type_count as usize {
        let mt = m.memory_types[i];
        let h = mt.heap_index as usize;
        if h < m.memory_heap_count as usize
            && DEVICE.iter().chain(HOST.iter()).any(|&w| ok(mt.property_flags, w))
            && !heaps.contains(&h)
        {
            heaps.push(h);
        }
    }
    heaps
}

/// Sum bytes of live buffers in `bufs` whose selected memory heap belongs to `heaps`.
fn fallback_used_bytes(bufs: &BTreeMap<u64, (vk::Buffer, usize, usize)>, heaps: &[usize]) -> usize {
    bufs.values()
        .filter(|&&(_, _, h)| heaps.contains(&h))
        .map(|&(_, bytes, _)| bytes)
        .fold(0usize, usize::saturating_add)
}

/// The device-local heaps of a discrete GPU. RADV splits VRAM around a resizable BAR smaller than the card (an MI50
/// with an 8 GiB BAR: 24 + 8 GiB), so every heap counts. The first always does; a later one only above 256 MiB: that
/// is the legacy BAR window, which NVIDIA reports beside a first heap already holding all of VRAM (where a split
/// driver has it, leaving it out undercounts by at most 256 MiB).
fn device_local_heaps(m: &vk::PhysicalDeviceMemoryProperties) -> Vec<usize> {
    let mut v: Vec<usize> = Vec::new();
    for h in 0..m.memory_heap_count as usize {
        let mh = m.memory_heaps[h];
        if mh.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) && (v.is_empty() || mh.size > 256 << 20) { v.push(h); }
    }
    v
}

/// The bytes of this process's VRAM buffers that the amdgpu kernel driver keeps in system memory, from
/// `/proc/self/fdinfo`, once per DRM client: what it asked to have in VRAM (`amd-requested-vram`) less what is there
/// (`drm-resident-vram`). A buffer created while VRAM is short goes straight to system memory and counts here, while
/// `amd-evicted-vram` counts only buffers moved out later. None where no open file has the lines (another driver,
/// another OS, an older kernel).
fn evicted_vram() -> Option<u64> {
    evicted_vram_in(std::fs::read_dir("/proc/self/fdinfo").ok()?.flatten().filter_map(|e| std::fs::read_to_string(e.path()).ok()))
}

fn evicted_vram_in(fdinfos: impl Iterator<Item = String>) -> Option<u64> {
    let (mut seen, mut sum) = (std::collections::HashSet::new(), None);
    for s in fdinfos {
        let field = |k: &str| s.lines().find_map(|l| l.strip_prefix(k)).map(str::trim);
        let kib = |k: &str| field(k).and_then(|v| v.strip_suffix("KiB")).and_then(|v| v.trim().parse::<u64>().ok());
        if let (Some(id), Some(want), Some(has)) = (field("drm-client-id:"), kib("amd-requested-vram:"), kib("drm-resident-vram:")) {
            let out = want.saturating_sub(has).max(kib("amd-evicted-vram:").unwrap_or(0));
            if seen.insert(id.to_owned()) { *sum.get_or_insert(0) += out << 10; }
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Vulkan hardware"]
    fn moe_gemv_f_vec4_matches_scalar() -> anyhow::Result<()> {
        let vk = Vk::new(0)?;
        let gpu = &vk as &dyn Backend;
        let cols = if vk.0.llama == 0 { 384 } else { 512 };
        let rows = 7;
        let ids = [2i32, -1, 0, 1];
        let routes = ids.len();
        let ids_buf = gpu.zeros::<i32>(routes)?;
        gpu.put(&ids, &ids_buf, 0)?;
        let y = gpu.zeros::<f32>(2 * routes * rows)?;
        let sentinel = vec![99.0f32; 2 * routes * rows];

        for (ty, fixture, indirect, xg, scalar_offset, scalar_stride) in [
            (GgmlType::F32, &include_bytes!("../../tests/fixtures/F32.raw")[..], false, 2, 0, cols + 1),
            (GgmlType::BF16, &include_bytes!("../../tests/fixtures/BF16.raw")[..], true, 1, 1, cols + 4),
            (GgmlType::TQK6, &include_bytes!("../../tests/fixtures/TQK6.raw")[..], true, 2, 0, cols + 1),
        ] {
            let row_bytes = ty.row_bytes(cols as u64);
            let matrix_bytes = rows * row_bytes;
            let weight_offset = 32;
            let slot_bytes = (weight_offset + 2 * matrix_bytes).next_multiple_of(32);
            let mut weights = vec![0u8; 3 * slot_bytes];
            let bb = ty.block_bytes();
            for (slot, bytes) in weights.chunks_exact_mut(slot_bytes).enumerate() {
                for (r, row) in bytes[weight_offset..weight_offset + 2 * matrix_bytes].chunks_exact_mut(row_bytes).enumerate() {
                    for (b, block) in row.chunks_exact_mut(bb).enumerate() {
                        let start = (slot * 3 + r + b) * bb % fixture.len();
                        block.copy_from_slice(&fixture[start..start + bb]);
                    }
                }
            }
            let w = gpu.zeros::<u8>(weights.len())?;
            gpu.put(&weights, &w, 0)?;
            let table = gpu.zeros::<u64>(3)?;
            let (w_addr, stride, slots) = if indirect {
                gpu.put(&[w.addr() + (2 * slot_bytes) as u64, 0, w.addr()], &table, 0)?;
                (table.addr(), crate::backend::INDIRECT_STRIDE_FLAG | weight_offset, [Some(2), None, Some(0)])
            } else {
                (w.addr() + weight_offset as u64, slot_bytes, [Some(0), Some(1), Some(2)])
            };
            let pair = Some((matrix_bytes as i64, (4 * routes * rows) as i64));
            let input_rows = routes / xg;
            let activations: Vec<f32> = (0..input_rows * cols).map(|i| (i % 29) as f32 / 16.0 - 0.875).collect();
            let x = gpu.zeros::<f32>(1 + input_rows * (cols + 4))?;
            let run = |offset, xs, vec_x| -> anyhow::Result<Vec<u32>> {
                for (t, input) in activations.chunks_exact(cols).enumerate() {
                    gpu.put(input, &x, offset + t * xs)?;
                }
                gpu.put(&sentinel, &y, 0)?;
                vk.moe_gemv(ty, rows, cols, w_addr, stride, ids_buf.addr(), routes, x.addr() + 4 * offset as u64,
                    xs, xg, y.addr(), pair, 0)?;
                let mut spec = vk.wspec(ty).to_vec();
                if vec_x { spec.push(1); }
                assert!(vk.0.st().pipes.contains_key(&("moe_gemv_f", spec)));
                gpu.get(&y, 0, sentinel.len())
            };
            let scalar = run(scalar_offset, scalar_stride, false)?;
            let vector = run(0, cols + 4, true)?;
            assert_eq!(scalar, vector, "{ty:?} indirect={indirect} xg={xg}");

            let mut dequant = vec![0.0; cols];
            for (z, output) in vector.chunks_exact(routes * rows).enumerate() {
                for (k, (&id, out)) in ids.iter().zip(output.chunks_exact(rows)).enumerate() {
                    let Some(slot) = usize::try_from(id).ok().and_then(|id| slots[id]) else {
                        assert!(out.iter().all(|&v| v == 99.0f32.to_bits()), "{ty:?} skipped route {k}");
                        continue;
                    };
                    let input = &activations[k / xg * cols..][..cols];
                    let base = slot * slot_bytes + weight_offset + z * matrix_bytes;
                    for (r, &got) in out.iter().enumerate() {
                        crate::quant::dequant_row(ty, &weights[base + r * row_bytes..][..row_bytes], &mut dequant);
                        let want: f32 = dequant.iter().zip(input).map(|(&w, &x)| w * x).sum();
                        assert!((f32::from_bits(got) - want).abs() < 2e-4 * want.abs().max(1.0),
                            "{ty:?} matrix {z}, route {k}, row {r}: {} vs {want}", f32::from_bits(got));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires Vulkan hardware"]
    fn gemv_f_vec4_matches_scalar_for_strided_activations() -> anyhow::Result<()> {
        let vk = Vk::new(0)?;
        let gpu = &vk as &dyn Backend;
        let cols = if vk.0.llama == 0 { 1056 } else { 1280 };
        let rows = 4097;
        let ys = rows + 3;
        let weights: Vec<_> = (0..rows * cols).map(|i| (i % 31) as f32 / 16.0 - 1.0).collect();
        let w = gpu.zeros::<f32>(weights.len())?;
        gpu.put(&weights, &w, 0)?;
        let w = GpuTensor::new(GgmlType::F32, rows, cols, w).with_scale(0.5);
        let x = gpu.zeros::<f32>(3 * (cols + 4))?;
        let y = gpu.zeros::<f32>(3 * ys)?;
        let activations: Vec<_> = (0..3 * cols).map(|i| (i % 29) as f32 / 16.0 - 0.875).collect();
        let sentinel = vec![99.0f32; 3 * ys];
        let mut vector = Vec::new();
        for (offset, xs, nt, vec_x) in [(0, cols + 4, 3, true), (0, cols + 1, 3, false), (1, 0, 1, false)] {
            for t in 0..nt {
                gpu.put(&activations[t * cols..(t + 1) * cols], &x, offset + t * xs)?;
            }
            gpu.put(&sentinel[..nt * ys], &y, 0)?;
            let x_addr = x.addr() + 4 * offset as u64;
            if nt == 1 {
                vk.gemv(&w, x_addr, y.addr())?;
            } else {
                vk.gemvn(&w, x_addr, xs, y.addr(), ys, nt)?;
            }
            let mut spec = vk.wspec(GgmlType::F32).to_vec();
            spec.extend([nt as u32, 256]);
            if vec_x { spec.push(1); }
            assert!(vk.0.st().pipes.contains_key(&("gemv_f", spec)));

            let actual = gpu.get::<f32>(&y, 0, nt * ys)?;
            for t in 0..nt {
                let x = &activations[t * cols..(t + 1) * cols];
                let (out, pad) = actual[t * ys..(t + 1) * ys].split_at(rows);
                assert!(pad.iter().all(|&v| v == 99.0));
                for row in [0, rows / 2, rows - 1] {
                    let weight_row = &weights[row * cols..(row + 1) * cols];
                    let expected: f32 = weight_row.iter().zip(x).map(|(&a, &b)| a * b).sum();
                    assert_eq!(out[row], expected * w.scale, "token {t}, row {row}");
                }
            }
            if vec_x {
                vector = actual;
            } else {
                assert_eq!(actual, vector[..nt * ys]);
            }
        }
        Ok(())
    }

    /// Two files of one DRM client count once; files without the lines (other drivers, sockets) are skipped.
    #[test]
    fn evicted_vram_sums_each_drm_client_once() {
        let f = |id: u32, want: u32, has: u32| format!("pos:\t0\ndrm-driver:\tamdgpu\ndrm-client-id:\t{id}\n\
            drm-resident-vram:\t{has} KiB\namd-evicted-vram:\t0 KiB\namd-requested-vram:\t{want} KiB\n");
        let files = [f(7, 5120, 4096), f(7, 5120, 4096), f(9, 4096, 2048), f(11, 4096, 4096), "pos:\t0\nflags:\t02\n".to_owned()];
        assert_eq!(evicted_vram_in(files.into_iter()), Some(3 << 20));
        assert_eq!(evicted_vram_in(["pos:\t0\n".to_owned()].into_iter()), None);
    }

    /// Vulkan's QSA gather is opt-in: unset, zero and invalid values keep the tile sweep, a positive threshold turns
    /// it on, and an unsupported K/V layout keeps it off.
    #[test]
    fn vk_qsa_gather_requires_a_positive_explicit_threshold() {
        assert_eq!(super::vk_qsa_gather_min(None, true), None);
        assert_eq!(super::vk_qsa_gather_min(Some("0"), true), None);
        assert_eq!(super::vk_qsa_gather_min(Some("no"), true), None);
        assert_eq!(super::vk_qsa_gather_min(Some(" 8192 "), true), Some(8192));
        assert_eq!(super::vk_qsa_gather_min(Some("8192"), false), None);
    }

    /// The asked kind of queue family wins wherever the driver lists it; without one, any family with compute does.
    #[test]
    fn compute_family_takes_the_asked_kind() {
        use vk::QueueFlags as F;
        let pick = |flags: &[F], gfx| super::compute_family(&flags.iter()
            .map(|&f| vk::QueueFamilyProperties { queue_flags: f, ..Default::default() }).collect::<Vec<_>>(), gfx);
        let (both, compute, copy) = (F::GRAPHICS | F::COMPUTE, F::COMPUTE, F::TRANSFER);
        assert_eq!((pick(&[both, copy, compute], true), pick(&[both, copy, compute], false)), (Some(0), Some(2)));
        assert_eq!((pick(&[compute, both], true), pick(&[compute, both], false)), (Some(1), Some(0)));
        assert_eq!((pick(&[copy, compute], true), pick(&[copy, both], false)), (Some(1), Some(1)));
        assert_eq!(pick(&[copy], true), None);
    }

    /// `attn_prefill_gather` on the device against an fp32 CPU reference built from the same cache words (as the HIP
    /// test `attn_prefill_gather_matches`): f16, q8, q4 and q2 K/V rows (`ldkv`/`ldkv4`: the block's f16 scale, the
    /// product rounded once to f16), fp32 dots over ascending dims and cells, softmax, gate. Runs once per K/V layout
    /// in a child process (the layout is fixed when the device opens): f16, q8, q4, q2 and mixed q4/q2. Cell lists
    /// with gaps, dense rows (count -1), a later chunk (steps 40, 3000) and the query groups 1, 2, 8 (Qwen4), 12 and
    /// 16 (three and two score scatters a chunk).
    #[test]
    fn attn_prefill_gather_matches() {
        if std::env::var_os("VK_GATHER_KV").is_none() {
            if Vk::new(0).is_err() { eprintln!("skipping: no Vulkan device"); return }
            for (k, v) in [("f16", "f16"), ("q8", "q8"), ("q4", "q4"), ("q2", "q2"), ("q4", "q2")] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "vulkan::tests::attn_prefill_gather_matches", "--nocapture", "--test-threads=1"])
                    .env("VK_GATHER_KV", format!("{k}-{v}")).env("STRATA_KV_K", k).env("STRATA_KV_V", v)
                    .env_remove("STRATA_KV").env_remove("STRATA_KV_Q8").env_remove("STRATA_QSA_GATHER")
                    .output().unwrap();
                let err = String::from_utf8_lossy(&out.stderr);
                eprintln!("--- {k}/{v} ---\n{err}");
                assert!(out.status.success() && err.contains("gather vs the fp32 reference"), "gather with {k}/{v} K/V failed");
            }
            return;
        }
        let Ok(vk) = Vk::new(0) else { eprintln!("skipping: no Vulkan device"); return };
        let (km, vm) = (vk.0.kv_k_mode, vk.0.kv_v_mode);
        assert!(km <= 3 && vm <= 3, "the gather test needs f16/q8/q4/q2 K/V, got {km}/{vm}");
        for (nh, nkv, step0, gated) in [(24, 2, 0, false), (16, 16, 0, false), (16, 2, 40, true), (8, 4, 40, true), (32, 2, 40, true), (16, 2, 3000, true)] {
            gather_case(&vk, km, vm, nh, nkv, step0, gated);
        }
    }

    fn put_byte(buf: &mut [u16], at: usize, v: u8) {
        let sh = (at & 1) * 8;
        buf[at / 2] = (buf[at / 2] & !(0xff << sh)) | ((v as u16) << sh);
    }

    fn get_byte(buf: &[u16], at: usize) -> u8 { ((buf[at / 2] >> ((at & 1) * 8)) & 0xff) as u8 }

    /// Dequantized cache value `off` of row `row` at head width `hd` in K/V mode `m` (0 f16, 1 q8, 2 q4, 3 q2), as
    /// `ldkv`/`ldkv4` in common.glsl.
    fn kv_val(buf: &[u16], row: usize, hd: usize, off: usize, m: u32) -> f32 {
        let rw = crate::cuda::kv_mode_words(m, hd, hd);
        let rb = row * rw * 2;
        let h16 = |i: usize| half::f16::from_bits(buf[i]).to_f32();
        match m {
            0 => h16(row * rw + off),
            1 => {
                let sc = h16(row * rw + hd / 2 + off / 32);
                let qv = get_byte(buf, rb + off) as i8 as f32;
                half::f16::from_f32(qv * sc).to_f32()
            }
            2 => {
                let b = get_byte(buf, rb + off / 2);
                let q = (if off & 1 == 0 { b & 15 } else { b >> 4 }) as i32 - 8;
                let d = h16(row * rw + hd / 4 + off / 32);
                half::f16::from_f32(q as f32 * d).to_f32()
            }
            3 => {
                let b = get_byte(buf, rb + off / 4);
                let q = (b >> (2 * (off & 3))) & 3;
                let d = h16(row * rw + hd / 8 + off / 32);
                let mn = h16(row * rw + hd / 8 + hd / 32 + off / 32);
                half::f16::from_f32((q as f32).mul_add(d, mn)).to_f32()
            }
            _ => unreachable!(),
        }
    }

    fn fill_cache(dst: &mut [u16], rows: usize, hd: usize, m: u32, rnd: &mut impl FnMut() -> f32) {
        let rw = crate::cuda::kv_mode_words(m, hd, hd);
        let h16 = |f: f32| half::f16::from_f32(f).to_bits();
        for r in 0..rows {
            let rb = r * rw * 2;
            match m {
                0 => for d in 0..hd { dst[r * rw + d] = h16(rnd() * 0.1); },
                1 => for b in 0..hd / 32 {
                    dst[r * rw + hd / 2 + b] = h16((rnd().abs() + 0.05) * 0.01);
                    for d in 0..32 { put_byte(dst, rb + 32 * b + d, (rnd() * 25.0) as i8 as u8); }
                },
                2 => {
                    for b in 0..hd / 32 { dst[r * rw + hd / 4 + b] = h16((rnd().abs() + 0.05) * 0.02); }
                    for j in 0..hd / 2 { put_byte(dst, rb + j, ((rnd() + 0.5) * 255.0) as u8); }
                }
                3 => {
                    for b in 0..hd / 32 {
                        dst[r * rw + hd / 8 + b] = h16((rnd().abs() + 0.05) * 0.05);
                        dst[r * rw + hd / 8 + hd / 32 + b] = h16(rnd() * 0.05);
                    }
                    for j in 0..hd / 4 { put_byte(dst, rb + j, ((rnd() + 0.5) * 255.0) as u8); }
                }
                _ => unreachable!(),
            }
        }
    }

    fn gather_case(g: &dyn Backend, km: u32, vm: u32, nh: usize, nkv: usize, step0: usize, gated: bool) {
        let (hd, t) = (256usize, 64usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut st = 7u32 + (nh * 131 + step0) as u32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..t * nh * hd).map(|_| rnd()).collect();
        let qg: Vec<f32> = if gated { (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect() } else { vec![] };
        let rows = (step0 + t) * nkv;
        let mut kc = vec![0u16; rows * crate::cuda::kv_mode_words(km, hd, hd)];
        let mut vc = vec![0u16; rows * crate::cuda::kv_mode_words(vm, hd, hd)];
        fill_cache(&mut kc, rows, hd, km, &mut rnd);
        fill_cache(&mut vc, rows, hd, vm, &mut rnd);
        // Whole 4-cell blocks, ascending, up to sst's 2052 cells; every 16th row dense (qsa_select's count -1).
        let sst = 1 + 2052 + 4;
        let mut sel = vec![0i32; t * sst];
        for r in 0..t {
            let p = (step0 + r) as i32;
            if r % 16 == 15 { sel[r * sst] = -1; continue; }
            let cells: Vec<i32> = (0..=p / 4).filter(|&b| b == 0 || b % 5 != 0)
                .flat_map(|b| [4 * b, 4 * b + 1, 4 * b + 2, 4 * b + 3]).filter(|&c| c <= p).take(2052).collect();
            sel[r * sst] = cells.len() as i32;
            sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
        }
        let mut cpu = vec![0f32; q.len()];
        for r in 0..t {
            let dense = sel[r * sst] < 0;
            let n = if dense { step0 + r + 1 } else { sel[r * sst] as usize };
            let own: Vec<i32> = (0..=(step0 + r) as i32).collect();
            let cells: &[i32] = if dense { &own } else { &sel[r * sst + 1..r * sst + 1 + n] };
            for h in 0..nh {
                let kh = h / (nh / nkv);
                let qrow = &q[r * nh * hd + h * hd..r * nh * hd + (h + 1) * hd];
                let sc: Vec<f32> = cells.iter().map(|&c| (0..hd).map(|d| qrow[d] * kv_val(&kc, c as usize * nkv + kh, hd, d, km)).sum::<f32>() * scale).collect();
                let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let e: Vec<f32> = sc.iter().map(|&s| (s - mx).exp()).collect();
                let den: f32 = e.iter().sum();
                for d in 0..hd {
                    let a: f32 = cells.iter().enumerate().map(|(j, &c)| e[j] * kv_val(&vc, c as usize * nkv + kh, hd, d, vm)).sum();
                    let gate = if gated { 1.0 / (1.0 + (-qg[r * nh * 2 * hd + h * 2 * hd + hd + d]).exp()) } else { 1.0 };
                    cpu[r * nh * hd + h * hd + d] = a / den * gate;
                }
            }
        }
        let (gq, gk, gv) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap());
        let (go, gsel, gs) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * sel.len()).unwrap(), g.alloc(4).unwrap());
        let gg = g.alloc(4 * qg.len().max(1)).unwrap();
        g.put(&q, &gq, 0).unwrap();
        g.put(&kc, &gk, 0).unwrap();
        g.put(&vc, &gv, 0).unwrap();
        g.put(&sel, &gsel, 0).unwrap();
        g.put(&[step0 as i32], &gs, 0).unwrap();
        if gated { g.put(&qg, &gg, 0).unwrap(); }
        let qga = if gated { gg.addr() } else { 0 };
        g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), qga, go.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
        g.sync().unwrap();
        let gather: Vec<f32> = g.get(&go, 0, q.len()).unwrap();
        let wg = gather.iter().zip(&cpu).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let mag = cpu.iter().map(|v| v.abs()).fold(0f32, f32::max);
        eprintln!("G {} step {step0} gate {gated} K/V {km}/{vm}: gather vs the fp32 reference: max |diff| {wg:e} (max |out| {mag:e})", nh / nkv);
        assert!(mag > 1e-3 && wg < 1e-4, "G {} step {step0} gate {gated} K/V {km}/{vm}: gather vs the fp32 reference: max |diff| = {wg}", nh / nkv);
    }

    /// `attn_prefill_gather` against the masked tile sweep (`attn_prefill_m`) on the same Q/K/V and the same selected
    /// cells, compared on the attention output itself (before the output projection and the following layers). One
    /// block selection per row feeds both the sweep's block mask and the gather's cell list, with selected 4-cell
    /// blocks on both sides of a 32-key tile boundary (blocks 7 and 8 around key 32) and of a 128-key mask word
    /// boundary (blocks 31 and 32 around key 128); 128 queries starting at 96 cross the 64-query tile boundary.
    /// Gather reduces in fp32 while the sweep rounds q and the softmax weights to f16, so the two agree only to that
    /// rounding.
    #[test]
    fn attn_prefill_gather_matches_sweep_across_tile_boundary() {
        let Ok(vk) = Vk::new(0) else { eprintln!("skipping: no Vulkan device"); return };
        let g: &dyn Backend = &vk;
        let (km, vm) = (vk.0.kv_k_mode, vk.0.kv_v_mode);
        assert!(km <= 3 && vm <= 3, "the gather test needs f16/q8/q4/q2 K/V, got {km}/{vm}");
        let (hd, nh, nkv, step0, t) = (256usize, 24usize, 2usize, 96usize, 128usize);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut st = 0x5eedu32;
        let mut rnd = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); (st >> 9) as f32 / 8388608.0 - 0.5 };
        let q: Vec<f32> = (0..t * nh * hd).map(|_| 4.0 * rnd()).collect();
        let qg: Vec<f32> = (0..t * nh * 2 * hd).map(|_| 4.0 * rnd()).collect();
        let rows = (step0 + t) * nkv;
        let mut kc = vec![0u16; rows * crate::cuda::kv_mode_words(km, hd, hd)];
        let mut vc = vec![0u16; rows * crate::cuda::kv_mode_words(vm, hd, hd)];
        fill_cache(&mut kc, rows, hd, km, &mut rnd);
        fill_cache(&mut vc, rows, hd, vm, &mut rnd);
        let (sst, mw) = (1 + 2052 + 4, (step0 + t).div_ceil(128) + 1);
        let mrows = t.next_multiple_of(64);
        let mut sel = vec![0i32; t * sst];
        let mut mask = vec![0u32; mrows * mw];
        let (mut cross32, mut cross128) = (0usize, 0usize);
        for r in 0..t {
            let p = step0 + r;
            let blocks: Vec<usize> = (0..=p / 4)
                .filter(|&b| 4 * b + 3 <= p && (b == 0 || b % 3 == 0 || matches!(b, 7 | 8 | 15 | 16 | 31 | 32))).collect();
            if blocks.iter().any(|&b| 4 * b + 3 < 32) && blocks.iter().any(|&b| 4 * b >= 32) { cross32 += 1; }
            if blocks.iter().any(|&b| 4 * b + 3 < 128) && blocks.iter().any(|&b| 4 * b >= 128) { cross128 += 1; }
            let cells: Vec<i32> = blocks.iter().flat_map(|&b| [4 * b as i32, 4 * b as i32 + 1, 4 * b as i32 + 2, 4 * b as i32 + 3]).collect();
            assert!(!cells.is_empty() && cells.len() < sst);
            sel[r * sst] = cells.len() as i32;
            sel[r * sst + 1..r * sst + 1 + cells.len()].copy_from_slice(&cells);
            for &b in &blocks { mask[r * mw + (b >> 5)] |= 1u32 << (b & 31); }
        }
        assert!(cross32 > 0 && cross128 > 0, "no row selects cells on both sides of the 32-key and 128-key boundaries");
        let (gq, gk, gv, gg) = (g.alloc(4 * q.len()).unwrap(), g.alloc(2 * kc.len()).unwrap(), g.alloc(2 * vc.len()).unwrap(), g.alloc(4 * qg.len()).unwrap());
        let (gm, gsel, gs) = (g.alloc(4 * mask.len()).unwrap(), g.alloc(4 * sel.len()).unwrap(), g.alloc(4).unwrap());
        let (gom, gog) = (g.alloc(4 * q.len()).unwrap(), g.alloc(4 * q.len()).unwrap());
        g.put(&q, &gq, 0).unwrap();
        g.put(&kc, &gk, 0).unwrap();
        g.put(&vc, &gv, 0).unwrap();
        g.put(&qg, &gg, 0).unwrap();
        g.put(&mask, &gm, 0).unwrap();
        g.put(&sel, &gsel, 0).unwrap();
        g.put(&[step0 as i32], &gs, 0).unwrap();
        g.attn_prefill_m(gq.addr(), gk.addr(), gv.addr(), gg.addr(), gom.addr(), gs.addr(), t, nh, nkv, hd, scale, gm.addr(), mw, 0, 0).unwrap();
        g.sync().unwrap();
        let sweep: Vec<f32> = g.get(&gom, 0, q.len()).unwrap();
        g.attn_prefill_gather(gq.addr(), gk.addr(), gv.addr(), gg.addr(), gog.addr(), gs.addr(), t, nh, nkv, hd, scale, gsel.addr(), sst).unwrap();
        g.sync().unwrap();
        let gather: Vec<f32> = g.get(&gog, 0, q.len()).unwrap();
        assert!(sweep.iter().all(|v| v.is_finite()), "sweep output contains non-finite values");
        assert!(gather.iter().all(|v| v.is_finite()), "gather output contains non-finite values");
        let diff = gather.iter().zip(&sweep).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let mag = gather.iter().map(|v| v.abs()).fold(0f32, f32::max);
        eprintln!("gather vs sweep across the 32/128-key and 64-query tile boundaries: max |diff| {diff:e} (max |out| {mag:e})");
        assert!(mag > 1e-3, "attention output is too small to compare: max |out| {mag:e}");
        assert!(diff <= 5e-3 * mag.max(1e-3), "gather vs sweep across tile boundaries: max |diff| {diff:e} of max |out| {mag:e}");
    }

    #[test]
    fn nofp16_spv_capabilities() {
        const OP_CAPABILITY: u16 = 17;
        const CAP_FLOAT16: u32 = 9;
        const CAP_FLOAT64: u32 = 10;
        const CAP_COOP_MAT_KHR: u32 = 6022;
        let caps_of = |name: &str, bytes: &[u8]| -> Vec<u32> {
            assert!(bytes.len() >= 20 && bytes.len() % 4 == 0, "{name}: invalid SPIR-V size");
            let (mut caps, mut i) = (Vec::new(), 20);
            while i < bytes.len() {
                let w = u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
                let (op, cnt) = ((w & 0xffff) as u16, (w >> 16) as usize);
                assert!(cnt > 0 && i + cnt * 4 <= bytes.len(), "{name}: truncated instruction");
                if op == OP_CAPABILITY && cnt >= 2 {
                    caps.push(u32::from_le_bytes(bytes[i + 4..i + 8].try_into().unwrap()));
                }
                i += cnt * 4;
            }
            caps
        };
        for (name, bytes) in SPV_NOFP16 {
            let caps = caps_of(name, bytes);
            assert!(!caps.contains(&CAP_FLOAT16), "{name}_nofp16 declares OpCapability Float16");
            if SPV_NOFP64.iter().any(|s| s.0 == *name) {
                assert!(!caps.contains(&CAP_FLOAT64), "{name}_nofp16 declares OpCapability Float64");
            }
        }
        for (name, bytes) in SPV {
            let caps = caps_of(name, bytes);
            if caps.contains(&CAP_FLOAT16) && !caps.contains(&CAP_COOP_MAT_KHR) {
                assert!(requires_fp16(name) || SPV_NOFP16.iter().any(|s| s.0 == *name), "non-coop Float16 kernel {name} missing from SPV_NOFP16");
            }
        }
    }

    #[test]
    fn fixed_subgroup_without_size_requests() {
        assert!(supported_subgroup(32, 32, 32, false));
        assert!(supported_subgroup(64, 64, 64, false));
        assert!(!supported_subgroup(32, 32, 64, false));
        assert!(!supported_subgroup(16, 16, 16, false));
        assert!(!supported_subgroup(16, 64, 32, false));
        assert!(supported_subgroup(16, 64, 16, true));
    }

    #[test]
    fn buffer_size_covers_partial_words() {
        for n in 0..=4 { assert_eq!(buffer_size(n), 4); }
        for n in 5..=8 { assert_eq!(buffer_size(n), 8); }
        assert_eq!(buffer_size((1usize << 32) + 1), (1u64 << 32) + 4);
    }

    #[test]
    fn igpu_heaps_combines_vram_and_gtt_without_duplicates_or_uncached() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        m.memory_heaps[0] = vk::MemoryHeap { size: 512 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 16 << 30, flags: vk::MemoryHeapFlags::empty() };
        m.memory_heaps[2] = vk::MemoryHeap { size: 256 << 20, flags: vk::MemoryHeapFlags::empty() };
        m.memory_type_count = 5;
        // Heap 0: DEVICE_LOCAL (512 MB BIOS carveout on Radeon 890M)
        m.memory_types[0] = vk::MemoryType { property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL, heap_index: 0 };
        // Heap 0 duplicate: DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT
        m.memory_types[1] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 0,
        };
        // Heap 1: GTT HOST_VISIBLE | HOST_COHERENT | HOST_CACHED (16 GB unified LPDDR)
        m.memory_types[2] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            heap_index: 1,
        };
        // Heap 2: AMD device-coherent / uncached only (flags 0xc0) — must be excluded
        m.memory_types[3] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::from_raw(0xc6),
            heap_index: 2,
        };
        // Heap 1 duplicate: HOST_VISIBLE | HOST_COHERENT
        m.memory_types[4] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            heap_index: 1,
        };
        assert_eq!(igpu_heaps(&m), vec![0, 1]);
    }

    #[test]
    fn drm_free_reads_the_matching_cards_sysfs_counters() {
        let root = std::env::temp_dir().join(format!("strata-drm-free-{}", std::process::id()));
        // A card with other IDs next to a matching one.
        for (card, vendor, device) in [("card0", "0x8086", "0x4680"), ("card2", "0x1002", "0x66a0")] {
            let dev = root.join(card).join("device");
            std::fs::create_dir_all(&dev).unwrap();
            std::fs::write(dev.join("vendor"), format!("{vendor}\n")).unwrap();
            std::fs::write(dev.join("device"), format!("{device}\n")).unwrap();
        }
        let matched = root.join("card2").join("device");
        std::fs::write(matched.join("mem_info_vram_total"), "34342961152\n").unwrap();
        std::fs::write(matched.join("mem_info_vram_used"), "26446422016\n").unwrap();
        // The render node of the same card: its device/ is a symlink to the same PCI directory.
        #[cfg(unix)]
        {
            let rn = root.join("renderD129").join("device");
            std::fs::create_dir_all(rn.parent().unwrap()).unwrap();
            std::os::unix::fs::symlink(matched, rn).unwrap();
        }
        // The same IDs on a card with no counters: found first or not, it must not spoil the match.
        let bare = root.join("card3").join("device");
        std::fs::create_dir_all(&bare).unwrap();
        std::fs::write(bare.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(bare.join("device"), "0x66a0\n").unwrap();
        let dev = drm_device(0x1002, 0x66a0, &root).unwrap();
        assert_eq!(drm_free(&dev), Some(34342961152 - 26446422016));
        std::fs::write(dev.join("mem_info_vram_used"), "34342961150").unwrap();
        assert_eq!(drm_free(&dev), Some(2));
        assert_eq!(drm_device(0x1002, 0x4680, &root), None, "no card carries both IDs");
        assert_eq!(drm_device(0x9999, 0x66a0, &root), None, "no such card");
        // A second card with the same IDs and counters: nothing says which one the device is — no guess.
        let twin = root.join("card4").join("device");
        std::fs::create_dir_all(&twin).unwrap();
        std::fs::write(twin.join("vendor"), "0x1002\n").unwrap();
        std::fs::write(twin.join("device"), "0x66a0\n").unwrap();
        std::fs::write(twin.join("mem_info_vram_total"), "34342961152\n").unwrap();
        std::fs::write(twin.join("mem_info_vram_used"), "10000000000\n").unwrap();
        assert_eq!(drm_device(0x1002, 0x66a0, &root), None, "two identical cards: ambiguous");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn mem_type_ok_serves_host_allocations_from_device_local_types_on_an_intel_uma_igpu() {
        // Intel Arc 140T (vulkaninfo): one DEVICE_LOCAL heap, three types, every one DEVICE_LOCAL,
        // two host-visible, no plain host-visible type. A HOST want must not come back empty-handed.
        let device_local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let coherent = device_local | vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let cached = coherent | vk::MemoryPropertyFlags::HOST_CACHED;
        assert!(!mem_type_ok(device_local, HOST[0], true)); // not host-visible: unusable for HOST anywhere
        assert!(!mem_type_ok(coherent, HOST[0], true)); // missing HOST_CACHED
        assert!(mem_type_ok(cached, HOST[0], true));
        assert!(mem_type_ok(coherent, HOST[1], true));
        assert!(mem_type_ok(device_local, DEVICE[0], true));
        // On a discrete GPU the old rule stands: DEVICE_LOCAL types serve no HOST allocation.
        assert!(!mem_type_ok(cached, HOST[0], false));
        assert!(mem_type_ok(
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            HOST[0],
            false
        ));
    }

    #[test]
    fn device_local_heaps_sums_all_heaps_when_vram_is_split_around_the_bar_aperture() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        // Heap 0: main device-local VRAM
        m.memory_heaps[0] = vk::MemoryHeap { size: 24 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        // Heap 1: host/GTT heap
        m.memory_heaps[1] = vk::MemoryHeap { size: 4 << 30, flags: vk::MemoryHeapFlags::empty() };
        // Heap 2: second device-local heap — the BAR-visible window
        // (resizable BAR smaller than total VRAM splits VRAM around the aperture)
        m.memory_heaps[2] = vk::MemoryHeap { size: 8 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        assert_eq!(device_local_heaps(&m), vec![0, 2]);
    }

    #[test]
    fn device_local_heaps_single_heap_card_unchanged() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 2;
        m.memory_heaps[0] = vk::MemoryHeap { size: 24 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 4 << 30, flags: vk::MemoryHeapFlags::empty() };
        assert_eq!(device_local_heaps(&m), vec![0]);
    }

    #[test]
    fn device_local_heaps_skips_the_small_bar_window() {
        // NVIDIA without resizable BAR: all of VRAM in heap 0, and a 246 MiB DEVICE_LOCAL window into it in heap 2.
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 3;
        m.memory_heaps[0] = vk::MemoryHeap { size: 12 << 30, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 16 << 30, flags: vk::MemoryHeapFlags::empty() };
        m.memory_heaps[2] = vk::MemoryHeap { size: 246 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        assert_eq!(device_local_heaps(&m), vec![0]);
    }

    #[test]
    fn fallback_accounting_separates_host_kv_and_reconciles_device_ledger() {
        use crate::gpu_arena::{BudgetCategory, DeviceLedger, StorageStrategy};

        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 2;
        m.memory_heaps[0] = vk::MemoryHeap { size: 2048 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 4096 << 20, flags: vk::MemoryHeapFlags::empty() };
        m.memory_type_count = 2;
        m.memory_types[0] = vk::MemoryType { property_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL, heap_index: 0 };
        m.memory_types[1] = vk::MemoryType {
            property_flags: vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT | vk::MemoryPropertyFlags::HOST_CACHED,
            heap_index: 1,
        };

        let mut bufs: BTreeMap<u64, (vk::Buffer, usize, usize)> = BTreeMap::new();
        bufs.insert(0x1000, (vk::Buffer::null(), 128 << 20, 0)); // device KV on heap 0
        bufs.insert(0x2000, (vk::Buffer::null(), 512 << 20, 1)); // host KV on heap 1

        // Discrete fallback: only device-local heap 0 counts -> 1920 MiB free, zero false pressure.
        let d_heaps = device_local_heaps(&m);
        assert_eq!(d_heaps, vec![0]);
        let d_total: usize = d_heaps.iter().map(|&h| m.memory_heaps[h].size as usize).sum();
        assert_eq!(d_total, 2048 << 20);
        let d_free = d_total.saturating_sub(fallback_used_bytes(&bufs, &d_heaps));
        assert_eq!(d_free, 1920 << 20);

        let mut discrete = DeviceLedger::new(d_total, d_total, 256 << 20, false, StorageStrategy::Contiguous);
        discrete.set_category(BudgetCategory::KvCache, 128 << 20);
        discrete.record_host_memory(0, 512 << 20);
        discrete.reconcile(d_free);
        assert_eq!(discrete.external_pressure_bytes, 0);
        assert_eq!(discrete.budget.kv_cache_bytes, 128 << 20);
        assert_eq!(discrete.host_mapped_bytes, 512 << 20);

        // UMA fallback: eligible DEVICE + HOST heaps both count -> both 128 MiB + 512 MiB accounted.
        let u_heaps = igpu_heaps(&m);
        assert_eq!(u_heaps, vec![0, 1]);
        let u_total: usize = u_heaps.iter().map(|&h| m.memory_heaps[h].size as usize).sum();
        let u_used = fallback_used_bytes(&bufs, &u_heaps);
        assert_eq!(u_used, 640 << 20);
        let u_free = u_total.saturating_sub(u_used);

        let mut uma = DeviceLedger::new(u_total, u_total, 256 << 20, true, StorageStrategy::Contiguous);
        uma.set_category(BudgetCategory::KvCache, 640 << 20);
        uma.record_host_memory(0, 512 << 20);
        uma.reconcile(u_free);
        assert_eq!(uma.external_pressure_bytes, 0);
        assert_eq!(uma.budget.kv_cache_bytes, 640 << 20);
        assert_eq!(uma.host_mapped_bytes, 512 << 20);
    }

    #[test]
    fn fallback_accounting_handles_staging_bar_and_release() {
        let mut m = vk::PhysicalDeviceMemoryProperties::default();
        m.memory_heap_count = 4;
        m.memory_heaps[0] = vk::MemoryHeap { size: 1536 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        m.memory_heaps[1] = vk::MemoryHeap { size: 4096 << 20, flags: vk::MemoryHeapFlags::empty() };
        // Heap 2: large split BAR device-local heap (> 256 MiB) -> counted by device_local_heaps.
        m.memory_heaps[2] = vk::MemoryHeap { size: 512 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };
        // Heap 3: small legacy BAR window (<= 256 MiB) -> skipped by device_local_heaps.
        m.memory_heaps[3] = vk::MemoryHeap { size: 246 << 20, flags: vk::MemoryHeapFlags::DEVICE_LOCAL };

        let heaps = device_local_heaps(&m);
        assert_eq!(heaps, vec![0, 2]);
        let total: usize = heaps.iter().map(|&h| m.memory_heaps[h].size as usize).sum();
        assert_eq!(total, 2048 << 20);

        let mut bufs: BTreeMap<u64, (vk::Buffer, usize, usize)> = BTreeMap::new();
        bufs.insert(0x1000, (vk::Buffer::null(), 64 << 20, 0)); // device staging (kv_stage) on heap 0
        bufs.insert(0x2000, (vk::Buffer::null(), 32 << 20, 1)); // host-only staging on heap 1
        bufs.insert(0x3000, (vk::Buffer::null(), 16 << 20, 2)); // device-local host-visible BAR on counted heap 2
        bufs.insert(0x4000, (vk::Buffer::null(), 8 << 20, 3));  // legacy BAR window heap 3 (not in heaps)

        assert_eq!(fallback_used_bytes(&bufs, &heaps), 80 << 20);
        assert_eq!(total.saturating_sub(fallback_used_bytes(&bufs, &heaps)), 1968 << 20);

        // Dropping the device staging and BAR allocations immediately releases their bytes.
        bufs.remove(&0x1000);
        assert_eq!(fallback_used_bytes(&bufs, &heaps), 16 << 20);
        bufs.remove(&0x3000);
        assert_eq!(fallback_used_bytes(&bufs, &heaps), 0);
        assert_eq!(total.saturating_sub(fallback_used_bytes(&bufs, &heaps)), 2048 << 20);
    }

    #[test]
    fn topk_rows_shared_memory_fits_16kb() {
        for final_pass in [0u32, 1] {
            let smem = spv_smem::shared_bytes("topk_rows", &[0, final_pass], 0).unwrap();
            assert!(smem <= 16384, "topk_rows pass {final_pass} needs {smem} bytes of shared memory");
        }
    }

    #[test]
    fn vulkan_topk_rows_matches_cpu() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let n = 248_320usize;
        let rows = 4usize;
        let k = 32usize;
        let mut data = vec![0f32; rows * n];
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for v in &mut data {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            *v = ((s >> 40) as f32 / (1u64 << 24) as f32) * 20.0 - 10.0;
        }
        // Row 1: deliberate ties
        data[n + 500] = 15.0; data[n + 100] = 15.0; data[n + 90000] = 15.0;
        // Row 2: adversarial — 14 top entries all mapped to thread 0 in workgroup 0 (i = 256 * 32 * m)
        for m in 0..14 { data[2 * n + m * 256 * 32] = 50.0 - m as f32 * 0.25; }
        let buf = vk.alloc(rows * n * 4).unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), data.len() * 4) };
        vk.htod(bytes, &buf, 0).unwrap();
        let got = vk.topk_rows(buf.addr(), n, rows, k).unwrap().expect("Some topk");
        assert_eq!(got.len(), rows * k);
        for r in 0..rows {
            let row = &data[r * n..(r + 1) * n];
            let mut idx: Vec<(u32, f32)> = row.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            idx.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let expect = &idx[..k];
            let actual = &got[r * k..(r + 1) * k];
            assert_eq!(actual, expect, "row {r} mismatch");
        }
    }

    #[test]
    fn attn_budget_prefers_the_manual_override_then_the_measured_rate() {
        assert_eq!(attn_budget(Some(0), 1 << 30, true, 1 << 25, 750), 0);                // 0 = slicing off, wins
        assert_eq!(attn_budget(Some(123), 1 << 30, true, 1 << 25, 750), 123);            // manual value wins
        assert_eq!(attn_budget(None, 4_000_000, true, 1 << 25, 750), 3_000_000);         // 750 ms of the measured work
        assert_eq!(attn_budget(None, 4_000_000, true, 1 << 25, 1500), 6_000_000);        // the target scales the budget
        assert_eq!(attn_budget(None, 0, true, 1 << 25, 750), 1 << 25);                   // not probed yet
        assert_eq!(attn_budget(None, 4_000_000, false, 1 << 25, 750), 1 << 25);          // adaptive off
    }

    #[test]
    fn attn_target_ms_falls_back_to_the_default() {
        assert_eq!(attn_target_ms(None), 1000);                      // the default
        assert_eq!(attn_target_ms(Some("1500".into())), 1500);       // explicit target
        assert_eq!(attn_target_ms(Some("0".into())), 1000);          // zero is not a target
        assert_eq!(attn_target_ms(Some("x".into())), 1000);          // unparseable falls back
    }

    #[test]
    fn adaptive_is_opt_in_and_only_the_exact_one_enables() {
        assert!(!adaptive_on(None));                    // default off: the fixed budgets
        assert!(adaptive_on(Some("1".into())));         // explicit opt-in
        assert!(!adaptive_on(Some("0".into())));
        assert!(!adaptive_on(Some("true".into())));     // anything else stays off
    }

    #[test]
    fn measured_rates_are_keyed_per_attention_shape() {
        let s = AttnShape { hd: 128, nh: 32, nkv: 8, qsa: false };
        let mut rates = vec![];
        assert_eq!(shape_rate(&rates, 128, 32, 8, false), 0);           // nothing probed yet
        record_rate(&mut rates, s, 161_805_383);                        // the MI50 rate
        assert_eq!(shape_rate(&rates, 128, 32, 8, false), 161_805_383);
        assert_eq!(shape_rate(&rates, 256, 32, 8, false), 0);           // other head dim: probes itself
        assert_eq!(shape_rate(&rates, 128, 64, 8, false), 0);           // other head count
        assert_eq!(shape_rate(&rates, 128, 32, 4, false), 0);           // other GQA ratio
        assert_eq!(shape_rate(&rates, 128, 32, 8, true), 0);            // QSA on: probes itself
        record_rate(&mut rates, s, 160_000_000);                        // a re-probe replaces, never duplicates
        assert_eq!(shape_rate(&rates, 128, 32, 8, false), 160_000_000);
        assert_eq!(rates.len(), 1);
    }

    #[test]
    fn probe_sizing_stays_small_at_any_depth() {
        assert_eq!(probe_queries(1 << 25, 0, 2048), 2048);        // pos 0: the chunk itself (2^22 pairs)
        assert_eq!(probe_queries(1 << 28, 0, 2048), 2048);        // the coop default clamps to the chunk too
        assert_eq!(probe_queries(1 << 25, 262144, 2048), 15);     // 256K: 2^22 pairs over 264192 keys
        assert_eq!(probe_queries(1 << 25, 1 << 30, 2048), 1);     // one query at any depth
        assert_eq!(probe_queries(1 << 25, 0, 7), 7);              // a small chunk is the chunk
    }

    /// Cooperative-matrix prefill with TurboQuant K/V must fit in 48 KiB LDS (no fallback to slow attn_prefill_tile).
    #[test]
    fn attn_prefill_turbo_fits_48kb() {
        for name in ["attn_prefill_128", "attn_prefill_256"] {
            for (km, vm) in [(4u32, 4u32), (5, 5), (6, 6), (4, 1), (1, 4)] {
                let smem = spv_smem::shared_bytes_split(name, &[], km, vm).unwrap();
                assert!(smem <= 49152, "{name} turbo K={km}/V={vm} needs {smem} B shared memory (> 48 KiB)");
            }
        }
    }

    #[test]
    fn vulkan_attn_decode_gqa_matches_g1() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let (nh, nkv, hd, ctx) = (16usize, 2usize, 256usize, 4096usize);
        let scale = 1.0 / (hd as f32).sqrt();
        // Fill f16 K and V caches for 4096 positions in BOTH VRAM and host-visible GTT memory.
        let kv_elems = ctx * nkv * hd;
        let mut k_f16 = vec![0u16; kv_elems];
        let mut v_f16 = vec![0u16; kv_elems];
        for x in &mut k_f16 { *x = half::f16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.6 - 0.3).to_bits(); }
        for x in &mut v_f16 { *x = half::f16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.6 - 0.3).to_bits(); }
        let k_bytes = unsafe { std::slice::from_raw_parts(k_f16.as_ptr().cast::<u8>(), k_f16.len() * 2) };
        let v_bytes = unsafe { std::slice::from_raw_parts(v_f16.as_ptr().cast::<u8>(), v_f16.len() * 2) };
        let kc_dev = vk.alloc(k_bytes.len()).unwrap();
        let vc_dev = vk.alloc(v_bytes.len()).unwrap();
        let kc_host = vk.alloc_host(k_bytes.len()).unwrap();
        let vc_host = vk.alloc_host(v_bytes.len()).unwrap();
        vk.htod(k_bytes, &kc_dev, 0).unwrap();
        vk.htod(v_bytes, &vc_dev, 0).unwrap();
        vk.htod(k_bytes, &kc_host, 0).unwrap();
        vk.htod(v_bytes, &vc_host, 0).unwrap();

        // QSA sparse cell list: 4 rows x (1 + 2048) ints selecting 512 scattered 4-token blocks across 0..4096.
        let sst = 2056usize;
        let mut sel_data = vec![0i32; 4 * sst];
        for r in 0..4 {
            sel_data[r * sst] = 2048;
            for b in 0..512 {
                let blk = ((b * 7 + r * 13) % 1024) as i32;
                for m in 0..4 { sel_data[r * sst + 1 + 4 * b + m] = 4 * blk + m as i32; }
            }
        }
        let sel_b = vk.alloc(sel_data.len() * 4).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(sel_data.as_ptr().cast::<u8>(), sel_data.len() * 4) }, &sel_b, 0).unwrap();

        let part = vk.alloc(4 * nh * ATT_SPLITS * (hd + 2) * 4).unwrap();
        let out_g1 = vk.alloc(4 * nh * hd * 4).unwrap();
        let out_g8 = vk.alloc(4 * nh * hd * 4).unwrap();

        for (label, kc, vc, sel_addr, nt) in [
            ("vram_dense_nt1", &kc_dev, &vc_dev, 0u64, 1usize),
            ("host_dense_nt1", &kc_host, &vc_host, 0u64, 1usize),
            ("host_qsa_nt4",   &kc_host, &vc_host, sel_b.addr(), 4usize),
            ("vram_qsa_nt4",   &kc_dev,  &vc_dev,  sel_b.addr(), 4usize),
        ] {
            let q_vals: Vec<f32> = (0..nt * nh * hd).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.6 - 0.3).collect();
            let q_b = vk.alloc(q_vals.len() * 4).unwrap();
            vk.htod(to_bytes(&q_vals), &q_b, 0).unwrap();
            let steps: Vec<i32> = (0..nt).flat_map(|t| [(ctx - nt + t) as i32, 0]).collect();
            let step_b = vk.alloc(steps.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(steps.as_ptr().cast::<u8>(), steps.len() * 4) }, &step_b, 0).unwrap();

            // G = 1 reference (gq_min = i32::MAX) vs grouped GQA (gq_min = 0)
            vk.attn(q_b.addr(), kc.addr(), vc.addr(), 0, out_g1.addr(), part.addr(), step_b.addr(), nh, nkv, hd, scale, i32::MAX, nt, 0, sel_addr, sst, 0, 0, 0, ATT_SPLITS, None).unwrap();
            vk.attn(q_b.addr(), kc.addr(), vc.addr(), 0, out_g8.addr(), part.addr(), step_b.addr(), nh, nkv, hd, scale, 0, nt, 0, sel_addr, sst, 0, 0, 0, ATT_SPLITS, None).unwrap();
            let r1 = read_f32(&vk, &out_g1, nt * nh * hd);
            let r8 = read_f32(&vk, &out_g8, nt * nh * hd);
            let mut max_diff = 0f32;
            for (i, (&a, &b)) in r1.iter().zip(&r8).enumerate() {
                assert!(a.is_finite() && b.is_finite(), "{label}: non-finite at {i}: g1={a} g8={b}");
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(max_diff < 1e-4, "{label}: grouped GQA vs G=1 max_diff={max_diff}");
        }
    }

    #[test]
    fn vulkan_qsa_select_bit_exact() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let top = 512usize;
        let sst = 4 * top + 8;
        for &(pos, rows, tie_heavy) in &[(2048usize, 4usize, false), (25_000, 4, false), (50_000, 4, true)] {
            let nbs = (pos + rows + 4) / 4;
            let mut scores = vec![0f32; rows * nbs];
            for r in 0..rows {
                for b in 0..nbs {
                    let u = next();
                    scores[r * nbs + b] = if tie_heavy {
                        // Heavy ties + zeros + realistic positive score range [0, 32]
                        match u & 7 { 0 => 0.0, 1 | 2 => 3.5, 3 => 7.25, _ => ((u >> 40) as f32 / (1u64 << 24) as f32) * 32.0 }
                    } else {
                        ((u >> 40) as f32 / (1u64 << 24) as f32) * 20.0
                    };
                }
            }
            let score_b = vk.alloc(scores.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(scores.as_ptr().cast::<u8>(), scores.len() * 4) }, &score_b, 0).unwrap();
            let sel_b = vk.alloc(rows * sst * 4).unwrap();
            let step_v = [pos as i32, 0];
            let step_b = vk.alloc(8).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(step_v.as_ptr().cast::<u8>(), 8) }, &step_b, 0).unwrap();

            // Warmup & time
            for _ in 0..5 {
                vk.run("qsa_select", &[], [rows, 1, 1], &[&score_b.addr(), &sel_b.addr(), &0u64, &step_b.addr(), &0i32, &(nbs as u32), &(top as u32), &(sst as u32), &0u32]).unwrap();
            }
            vk.sync().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..50 {
                vk.run("qsa_select", &[], [rows, 1, 1], &[&score_b.addr(), &sel_b.addr(), &0u64, &step_b.addr(), &0i32, &(nbs as u32), &(top as u32), &(sst as u32), &0u32]).unwrap();
            }
            vk.sync().unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;
            eprintln!("qsa_select pos={pos} rows={rows} tie={tie_heavy}: {us:.1} us");

            let mut got = vec![0i32; rows * sst];
            vk.dtoh(&sel_b, 0, unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), got.len() * 4) }).unwrap();
            for r in 0..rows {
                let rp = pos + r;
                let nb = (rp + 1) / 4;
                let row = &got[r * sst..(r + 1) * sst];
                if nb <= top {
                    assert_eq!(row[0], -1, "dense row must write -1");
                    continue;
                }
                // Exact CPU oracle: top `top` blocks by f32 bits descending, ties to lower block index, emitted in block order + tail positions.
                let mut idx: Vec<usize> = (0..nb).collect();
                idx.sort_by(|&a, &b| scores[r * nbs + b].to_bits().cmp(&scores[r * nbs + a].to_bits()).then(a.cmp(&b)));
                idx.truncate(top);
                idx.sort_unstable();
                let mut exp = Vec::with_capacity(1 + 4 * top + 4);
                exp.push((4 * top + rp + 1 - 4 * nb) as i32);
                for b in idx { for m in 0..4 { exp.push((4 * b + m) as i32); } }
                for q in 4 * nb..=rp { exp.push(q as i32); }
                assert_eq!(&row[..exp.len()], &exp[..], "qsa_select mismatch pos={pos} r={r} tie={tie_heavy}");
            }
        }
    }

    /// Verify warp-cooperative `qw_sb` in `deq.glsl` for IQ4_XS, Q5_K, Q4_K, Q8_0, and IQ3_S against CPU dequantization.
    /// Uses odd super-block counts (cols = 768 = 3 super-blocks) so odd rows exercise 2-byte-unaligned super-blocks too.
    #[test]
    fn vulkan_qw_sb_matches_cpu_dequant() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let (rows, cols) = (17usize, 768usize);
        let mut seed = 0x1357_9bdfu32;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        let x: Vec<f32> = (0..cols).map(|i| ((i * 17 % 31) as f32 - 15.0) * 0.03).collect();
        let bx = vk.alloc(cols * 4).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(x.as_ptr().cast::<u8>(), cols * 4) }, &bx, 0).unwrap();

        let mut xq_deq = vec![0f32; cols];
        for b in 0..(cols / 32) {
            let blk = &x[b * 32..(b + 1) * 32];
            let mx = blk.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let d = mx / 127.0;
            let id = if mx > 0.0 { 127.0 / mx } else { 0.0 };
            for i in 0..32 {
                xq_deq[b * 32 + i] = (blk[i] * id).round_ties_even() * d;
            }
        }

        for ty in [GgmlType::IQ4XS, GgmlType::Q5K, GgmlType::Q4K, GgmlType::Q8_0, GgmlType::IQ3S] {
            let rb = ty.row_bytes(cols as u64);
            let mut raw = vec![0u8; rows * rb];
            for b in &mut raw { *b = next_u8(); }
            let sb_bytes = ty.block_bytes() * 256 / ty.block_elems();
            for r in 0..rows {
                for s in 0..(cols / 256) {
                    let base = r * rb + s * sb_bytes;
                    let fix_f16 = |buf: &mut [u8], off: usize| {
                        let lo = buf[off];
                        let hi = (buf[off + 1] & 0x03) | 0x30;
                        buf[off] = lo;
                        buf[off + 1] = hi;
                    };
                    match ty {
                        GgmlType::IQ4XS | GgmlType::IQ3S => fix_f16(&mut raw, base),
                        GgmlType::Q4K | GgmlType::Q5K => { fix_f16(&mut raw, base); fix_f16(&mut raw, base + 2); }
                        GgmlType::Q8_0 => { for k in 0..8 { fix_f16(&mut raw, base + k * 34); } }
                        _ => {}
                    }
                }
            }

            let bw = vk.alloc(raw.len()).unwrap();
            vk.htod(&raw, &bw, 0).unwrap();
            let by = vk.alloc(rows * 4).unwrap();
            let gt = crate::backend::GpuTensor::new(ty, rows, cols, bw);
            vk.gemv(&gt, bx.addr(), by.addr()).unwrap();
            let mut got = vec![0f32; rows];
            vk.dtoh(&by, 0, unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr().cast::<u8>(), rows * 4) }).unwrap();

            let mut w_row = vec![0f32; cols];
            for r in 0..rows {
                crate::quant::dequant_row(ty, &raw[r * rb..(r + 1) * rb], &mut w_row);
                let want: f32 = w_row.iter().zip(&xq_deq).map(|(a, b)| a * b).sum();
                let tol = 2e-3f32.max(want.abs() * 2e-4);
                assert!((got[r] - want).abs() <= tol,
                    "qw_sb {ty:?} row {r}: got {} want {} (diff {})", got[r], want, (got[r] - want).abs());
            }
        }
    }

    /// Verify Vulkan `attn_prefill_gather` matches `attn_prefill_m` across f16, q5, turbo4, turbo3, turbo2, and mixed
    /// turbo pairs. Runs each K/V pair in a child process (matching `attn_prefill_gather_matches`) because K/V layout
    /// env vars are process-wide and fixed when `Vk::new` opens the device.
    #[test]
    fn vulkan_qsa_gather_turbo_matches_masked_attention() {
        let Some(pair) = std::env::var_os("VK_GATHER_TURBO_KV") else {
            if Vk::new(0).is_err() { eprintln!("SKIP: no Vulkan device"); return; }
            for (k_name, v_name) in [
                ("f16", "f16"), ("q5", "q5"), ("turbo4", "turbo4"),
                ("turbo4", "q8"), ("q8", "turbo4"), ("turbo3", "turbo3"), ("turbo2", "turbo2"),
            ] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "vulkan::tests::vulkan_qsa_gather_turbo_matches_masked_attention", "--nocapture", "--test-threads=1"])
                    .env("VK_GATHER_TURBO_KV", format!("{k_name}-{v_name}"))
                    .env("STRATA_KV_K", k_name)
                    .env("STRATA_KV_V", v_name)
                    .env("STRATA_VK_TURBO", "1")
                    .env_remove("STRATA_KV")
                    .env_remove("STRATA_KV_Q8")
                    .output().unwrap();
                let err = String::from_utf8_lossy(&out.stderr);
                eprintln!("--- {k_name}/{v_name} ---\n{err}");
                assert!(out.status.success() && err.contains("Vulkan QSA gather vs masked"),
                    "QSA gather turbo test with {k_name}/{v_name} K/V failed");
            }
            return;
        };
        let pair = pair.to_string_lossy();
        let (k_name, v_name) = pair.split_once('-').expect("VK_GATHER_TURBO_KV must be K-V");

        const HD: usize = 256; const NH: usize = 16; const NKV: usize = 2; const T: usize = 32;
        let scale = 1.0 / (HD as f32).sqrt();
        let step0 = 127usize;
        let rows = step0 + T;
        let total = rows * NKV * HD;
        let mut seed = 0x5eed_u32;
        let mut random = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 8) as f32 / 16777216.0 - 0.5 };
        let q: Vec<f32> = (0..T * NH * HD).map(|_| random()).collect();
        let qg: Vec<f32> = (0..T * NH * 2 * HD).map(|_| 2.0 * random()).collect();
        let kv_k: Vec<f32> = (0..total).map(|_| random()).collect();
        let kv_v: Vec<f32> = (0..total).map(|_| random()).collect();

        let top = 12usize;
        let sst = 1 + top * 4 + 4;
        let mw = (rows.div_ceil(4) + 1).div_ceil(32);
        let mut sel = vec![0i32; T * sst];
        let mut mask = vec![0u32; T * mw];
        for r in 0..T {
            let pos = step0 + r;
            let complete = pos / 4;
            let chosen: Vec<usize> = (0..=complete).filter(|b| *b == 0 || b % 3 == r % 3).rev().take(top).collect();
            let mut cells = Vec::new();
            for block in chosen.into_iter().rev() {
                for key in block * 4..(block * 4 + 4).min(pos + 1) { cells.push(key); }
            }
            for key in complete * 4..=pos { cells.push(key); }
            cells.sort_unstable(); cells.dedup();
            sel[r * sst] = cells.len() as i32;
            for (i, key) in cells.iter().copied().enumerate() {
                sel[r * sst + 1 + i] = key as i32;
                mask[r * mw + (key >> 7)] |= 1u32 << ((key >> 2) & 31);
            }
        }

        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        assert!(vk.has_qsa_gather(), "Vulkan has_qsa_gather must be true for {k_name}/{v_name}");
        let g: &dyn Backend = &vk;
        let up_f = |v: &[f32]| -> Buf { let b = g.alloc(v.len() * 4).unwrap(); g.put(v, &b, 0).unwrap(); b };
        let up_i = |v: &[i32]| -> Buf { let b = g.alloc(v.len() * 4).unwrap(); g.put(v, &b, 0).unwrap(); b };
        let up_u = |v: &[u32]| -> Buf { let b = g.alloc(v.len() * 4).unwrap(); g.put(v, &b, 0).unwrap(); b };
        let (gk_in, gv_in) = (up_f(&kv_k), up_f(&kv_v));
        let (kc, vc) = (g.zeros::<u16>(g.kv_words(total, HD)).unwrap(), g.zeros::<u16>(g.kv_words_v(total, HD)).unwrap());
        let zero = up_i(&[0i32]);
        g.kv_store(gk_in.addr(), gv_in.addr(), kc.addr(), vc.addr(), NKV * HD, rows, zero.addr(), HD).unwrap();

        let (gq, gqg, gsel, gmask, gs) = (up_f(&q), up_f(&qg), up_i(&sel), up_u(&mask), up_i(&[step0 as i32]));
        let (gather_out, masked_out) = (g.zeros::<f32>(q.len()).unwrap(), g.zeros::<f32>(q.len()).unwrap());
        g.attn_prefill_gather(gq.addr(), kc.addr(), vc.addr(), gqg.addr(), gather_out.addr(), gs.addr(), T, NH, NKV, HD, scale, gsel.addr(), sst).unwrap();
        g.attn_prefill_m(gq.addr(), kc.addr(), vc.addr(), gqg.addr(), masked_out.addr(), gs.addr(), T, NH, NKV, HD, scale, gmask.addr(), mw, 0, 0).unwrap();
        g.sync().unwrap();

        let gather: Vec<f32> = g.get(&gather_out, 0, q.len()).unwrap();
        let masked: Vec<f32> = g.get(&masked_out, 0, q.len()).unwrap();
        let (mut max_abs, mut diff_sq, mut ref_sq) = (0.0f64, 0.0f64, 0.0f64);
        for (a, b) in gather.iter().zip(&masked) {
            assert!(a.is_finite() && b.is_finite(), "non-finite QSA gather result for {k_name}/{v_name}");
            let d = (*a as f64) - (*b as f64);
            max_abs = max_abs.max(d.abs()); diff_sq += d * d; ref_sq += (*b as f64) * (*b as f64);
        }
        let rel_rms = (diff_sq / ref_sq.max(1e-30)).sqrt();
        eprintln!("Vulkan QSA gather vs masked ({k_name}/{v_name}): max_abs={max_abs:.6e}, rel_rms={rel_rms:.6e}");
        assert!(rel_rms < 0.02 && max_abs < 0.01,
            "Vulkan QSA gather ({k_name}/{v_name}) diverges from masked attention: max_abs={max_abs}, rel_rms={rel_rms}");
    }
    #[test]
    fn vulkan_qsa_select_zero_top_causal_tail() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        // idx_top_k in 1..=3 passes top = idx_top_k / 4 = 0: nb == 0 stays dense, nb > 0 emits only the causal tail 4*nb..=pos.
        let top = 0usize;
        let sst = 8usize;
        for &(pos, rows) in &[(0usize, 8usize), (19usize, 8usize)] {
            let nbs = (pos + rows + 4) / 4;
            let mw = (nbs + 1).div_ceil(32).max(1);
            let scores: Vec<f32> = (0..rows * nbs).map(|i| (i % 17) as f32 + 1.0).collect();
            let score_b = vk.alloc((scores.len().max(1)) * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(scores.as_ptr().cast::<u8>(), scores.len() * 4) }, &score_b, 0).unwrap();
            let step_v = [pos as i32, 0];
            let step_b = vk.alloc(8).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(step_v.as_ptr().cast::<u8>(), 8) }, &step_b, 0).unwrap();

            // 1. Cell-list mode (mw == 0), pre-poisoned with sentinel values.
            let poison_sel = vec![0x55aa_1234i32; rows * sst];
            let sel_b = vk.alloc(poison_sel.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(poison_sel.as_ptr().cast::<u8>(), poison_sel.len() * 4) }, &sel_b, 0).unwrap();
            vk.run("qsa_select", &[], [rows, 1, 1], &[&score_b.addr(), &sel_b.addr(), &0u64, &step_b.addr(), &0i32, &(nbs as u32), &(top as u32), &(sst as u32), &0u32]).unwrap();
            let mut got_sel = vec![0i32; rows * sst];
            vk.dtoh(&sel_b, 0, unsafe { std::slice::from_raw_parts_mut(got_sel.as_mut_ptr().cast::<u8>(), got_sel.len() * 4) }).unwrap();
            for r in 0..rows {
                let rp = pos + r;
                let nb = (rp + 1) / 4;
                let row = &got_sel[r * sst..(r + 1) * sst];
                if nb == 0 {
                    assert_eq!(row[0], -1, "top=0 nb=0 dense row must write -1 (pos={pos} r={r})");
                } else {
                    let mut exp = Vec::with_capacity(5);
                    exp.push((rp + 1 - 4 * nb) as i32);
                    for q in 4 * nb..=rp { exp.push(q as i32); }
                    assert_eq!(&row[..exp.len()], &exp[..], "top=0 cell-list causal tail mismatch pos={pos} r={r}");
                }
            }

            // 2. Block-mask mode (mw > 0), pre-poisoned with sentinel bits.
            let poison_mask = vec![0xa5a5_5a5au32; rows * mw];
            let mask_b = vk.alloc(poison_mask.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(poison_mask.as_ptr().cast::<u8>(), poison_mask.len() * 4) }, &mask_b, 0).unwrap();
            vk.run("qsa_select", &[], [rows, 1, 1], &[&score_b.addr(), &0u64, &mask_b.addr(), &step_b.addr(), &0i32, &(nbs as u32), &(top as u32), &0u32, &(mw as u32)]).unwrap();
            let mut got_mask = vec![0u32; rows * mw];
            vk.dtoh(&mask_b, 0, unsafe { std::slice::from_raw_parts_mut(got_mask.as_mut_ptr().cast::<u8>(), got_mask.len() * 4) }).unwrap();
            for r in 0..rows {
                let rp = pos + r;
                let nb = (rp + 1) / 4;
                let row = &got_mask[r * mw..(r + 1) * mw];
                let mut exp = if nb == 0 { vec![!0u32; mw] } else { vec![0u32; mw] };
                if nb > 0 { exp[nb >> 5] |= 1u32 << (nb & 31); }
                assert_eq!(row, &exp[..], "top=0 block-mask causal tail mismatch pos={pos} r={r}");
            }
        }
    }

    #[test]
    fn vulkan_moe_gemv_q_bit_exact() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0xfeed_face_cafe_babeu64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        // 32 slots across 4 tokens (8 experts/token) with deliberate duplicates (nm=1, 2, 3, 4) and -1 misses.
        let ids: [i32; 32] = [
            0, 1, 2, -1, 3, 4, 5, 6,
            0, 7, 2, 8, -1, 9, 10, 11,
            0, 1, 12, 13, 14, -1, 15, 3,
            0, 2, 7, 15, 16, 17, -1, 18,
        ];
        let ids_b = vk.alloc(ids.len() * 4).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(ids.as_ptr().cast::<u8>(), ids.len() * 4) }, &ids_b, 0).unwrap();

        let n_exp = 20usize;
        for &(ty, rows, cols, xg) in &[
            (GgmlType::IQ3XXS, 256usize, 512usize, 1usize),   // down (nsb == 2 preload + SHARED_TABLES)
            (GgmlType::Q4K,    256usize, 512usize, 1usize),   // down (nsb == 2 preload + MIN == true)
            (GgmlType::IQ3XXS, 256usize, 2048usize, 8usize),  // gate/up (nsb == 8 + ballot dedup)
        ] {
            let ntok = ids.len() / xg;
            let row_bytes = (cols / ty.block_elems()) * ty.block_bytes();
            let stride = rows * row_bytes;
            let mut w_raw = vec![0u8; n_exp * stride];
            for blk in w_raw.chunks_exact_mut(ty.block_bytes()) {
                let d0 = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.05) + 0.005);
                blk[0..2].copy_from_slice(&d0.to_le_bytes());
                if ty == GgmlType::Q4K {
                    let dm = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.02) + 0.001);
                    blk[2..4].copy_from_slice(&dm.to_le_bytes());
                }
                let start = if ty == GgmlType::Q4K { 4 } else { 2 };
                for b in &mut blk[start..] { *b = (next() >> 56) as u8; }
            }
            let w_b = vk.alloc(w_raw.len()).unwrap();
            vk.htod(&w_raw, &w_b, 0).unwrap();
            let x_vals: Vec<f32> = (0..ntok * cols).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
            let x_b = vk.alloc(x_vals.len() * 4).unwrap();
            vk.htod(to_bytes(&x_vals), &x_b, 0).unwrap();
            let xq_b = vk.alloc(ntok * cols * 9 / 8).unwrap();
            vk.quant_xq(x_b.addr(), cols, cols, ntok, xq_b.addr()).unwrap();

            let y_ref = vk.alloc(ids.len() * rows * 4).unwrap();
            let y_got = vk.alloc(ids.len() * rows * 4).unwrap();
            vk.memset(&y_ref).unwrap();
            vk.memset(&y_got).unwrap();
            // Reference: max_dup = 1 (no dedup, single-slot path) vs max_dup = 4 (ballot dedup + preload2 + rpw > 1)
            vk.moe_gemv_nm(ty, rows, cols, w_b.addr(), stride, ids_b.addr(), ids.len(), x_b.addr(), cols, xg, y_ref.addr(), None, xq_b.addr(), 1, false).unwrap();
            vk.moe_gemv_nm(ty, rows, cols, w_b.addr(), stride, ids_b.addr(), ids.len(), x_b.addr(), cols, xg, y_got.addr(), None, xq_b.addr(), 4, false).unwrap();
            assert_eq!(read_f32(&vk, &y_got, ids.len() * rows), read_f32(&vk, &y_ref, ids.len() * rows),
                "moe_gemv_q mismatch ty={:?} {}x{} xg={}", ty, rows, cols, xg);
        }
    }

    #[test]
    fn vulkan_gemmi_r2_and_gemm_f_r2_match_ref() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x4242_cafe_9988_7766u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        // 1. Check LDS fits <= 16 KB for gemmi_r2 and <= 20 KB for gemm_f_r2 across key types & XM values.
        for ty in [GgmlType::IQ3XXS, GgmlType::IQ2S, GgmlType::IQ2XS, GgmlType::IQ4NL, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q2_0] {
            let sbb = (ty.block_bytes() * 256 / ty.block_elems()) as u32;
            for xm in [16u32, 32, 64] {
                let sm = spv_smem::shared_bytes("gemmi_r2", &[0, ty as u32, sbb, 0, 0, xm, 4 * xm, 0, 128], 0).unwrap();
                assert!(sm <= 16384, "gemmi_r2 {ty:?} XM={xm} needs {sm} B > 16 KB");
            }
        }
        // 2. Compare gemmi_r2 directly against gemmi_dp (bit-exact!) across odd/even/partial row counts and dense (nd=1, 13, 27, 73) + MoE tile lists (cnt=5, 16, 23, 32, 51, 95).
        for &(ty, rows, cols) in &[
            (GgmlType::IQ3XXS, 192usize, 256usize),
            (GgmlType::IQ3XXS,  65usize, 256usize),
            (GgmlType::IQ2S,   131usize, 256usize),
            (GgmlType::IQ2XS,   13usize, 256usize),
            (GgmlType::IQ4NL,  195usize, 256usize),
            (GgmlType::Q2_0,   192usize, 256usize),
            (GgmlType::IQ1M,   131usize, 256usize),
            (GgmlType::Q5K,     67usize, 256usize),
            (GgmlType::Q6K,    130usize, 256usize),
        ] {
            let rb = (cols / ty.block_elems()) * ty.block_bytes();
            let n_exp = 6usize;
            let stride = rows * rb;
            let mut w_raw = vec![0u8; n_exp * stride];
            for blk in w_raw.chunks_exact_mut(ty.block_bytes()) {
                for b in blk.iter_mut() { *b = (next() >> 56) as u8; }
                let d0 = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.04) + 0.005);
                match ty {
                    GgmlType::Q6K => blk[208..210].copy_from_slice(&d0.to_le_bytes()),
                    GgmlType::Q5K => {
                        let dm = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.02) + 0.001);
                        blk[0..2].copy_from_slice(&d0.to_le_bytes());
                        blk[2..4].copy_from_slice(&dm.to_le_bytes());
                    }
                    GgmlType::IQ1M => {
                        let bits = d0.to_bits();
                        blk[49] = (blk[49] & 0x0f) | (((bits & 0x000f) as u8) << 4);
                        blk[51] = (blk[51] & 0x0f) | ((bits & 0x00f0) as u8);
                        blk[53] = (blk[53] & 0x0f) | (((bits >> 4) & 0x00f0) as u8);
                        blk[55] = (blk[55] & 0x0f) | (((bits >> 8) & 0x00f0) as u8);
                    }
                    _ => blk[0..2].copy_from_slice(&d0.to_le_bytes()),
                }
            }
            let w_b = vk.alloc(w_raw.len()).unwrap();
            vk.htod(&w_raw, &w_b, 0).unwrap();
            let nd = 222usize; // 5 + 16 + 23 + 32 + 51 + 95 = 222
            let x_vals: Vec<f32> = (0..nd * cols).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
            let x_b = vk.alloc(x_vals.len() * 4).unwrap();
            vk.htod(to_bytes(&x_vals), &x_b, 0).unwrap();
            let xq_b = vk.alloc(nd * (cols + cols / 8 + cols / 4)).unwrap();
            vk.run("quant_q8", &[vk.0.llama], [nd, 1, 1], &[&x_b.addr(), &xq_b.addr(), &(cols as u32), &(cols as u32)]).unwrap();
            let ws = vk.wspec(ty);
            let nk = (cols / 64) as u32;
            // Dense test for nd_sub in [1, 13, 27, 73]
            for &nd_sub in &[1usize, 13, 27, 73] {
                let y_ref = vk.alloc(nd_sub * rows * 4).unwrap();
                let y_got = vk.alloc(nd_sub * rows * 4).unwrap();
                let gx = rows.div_ceil(64);
                vk.run("gemmi_dp", &ws, [gx, nd_sub.div_ceil(128), 1],
                    &[&0u64, &w_b.addr(), &xq_b.addr(), &0u64, &y_ref.addr(), &(nd_sub as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
                let xm = if nd_sub <= 16 { 16u32 } else if nd_sub <= 32 { 32u32 } else { 64u32 };
                let s_r2 = [&ws[..], &[xm, 4 * xm, 0, 128]].concat();
                vk.run("gemmi_r2", &s_r2, [gx, nd_sub.div_ceil(xm as usize), 1],
                    &[&0u64, &w_b.addr(), &xq_b.addr(), &0u64, &y_got.addr(), &(nd_sub as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
                let r = read_f32(&vk, &y_ref, nd_sub * rows);
                let g = read_f32(&vk, &y_got, nd_sub * rows);
                assert_eq!(r, g, "gemmi_r2 dense mismatch ty={ty:?} nd={nd_sub}");
            }
            // MoE tile-list test exercising cnt=5, 16, 23, 32, 51, 95 (all 3 XM buckets + m_off loop!)
            let counts = [5u64, 16, 23, 32, 51, 95];
            let mut tiles_h = Vec::with_capacity(counts.len() * 2);
            let mut m0 = 0u64;
            for (ei, &cnt) in counts.iter().enumerate() {
                tiles_h.push(w_b.addr() + (ei * stride) as u64);
                tiles_h.push(m0 | (cnt << 32));
                m0 += cnt;
            }
            let tiles_b = vk.alloc(tiles_h.len() * 8).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(tiles_h.as_ptr().cast::<u8>(), tiles_h.len() * 8) }, &tiles_b, 0).unwrap();
            let xrow_h: Vec<i32> = (0..nd).map(|i| ((i * 17) % nd) as i32).collect();
            let xrow_b = vk.alloc(nd * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(xrow_h.as_ptr().cast::<u8>(), nd * 4) }, &xrow_b, 0).unwrap();
            let y_ref = vk.alloc(nd * rows * 4).unwrap();
            let y_got = vk.alloc(nd * rows * 4).unwrap();
            let gx = rows.div_ceil(64);
            vk.run("gemmi_dp", &ws, [gx, counts.len(), 1],
                &[&tiles_b.addr(), &0u64, &xq_b.addr(), &xrow_b.addr(), &y_ref.addr(), &(nd as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
            for &(xm, lo, hi) in &[(16u32, 0u32, 16u32), (32, 16, 32), (64, 32, 128)] {
                let s_r2 = [&ws[..], &[xm, 4 * xm, lo, hi]].concat();
                vk.run("gemmi_r2", &s_r2, [gx, counts.len(), 1],
                    &[&tiles_b.addr(), &0u64, &xq_b.addr(), &xrow_b.addr(), &y_got.addr(), &(nd as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
            }
            let r = read_f32(&vk, &y_ref, nd * rows);
            let g = read_f32(&vk, &y_got, nd * rows);
            assert_eq!(r, g, "gemmi_r2 tiles mismatch ty={ty:?}");
        }
        // 3. Compare gemm_f_r2 vs gemm_f_dp on F32 and BF16 across odd/partial row counts and partial M tiles
        for &ty in &[GgmlType::F32, GgmlType::BF16] {
            for &(rows, cols, nd) in &[(13usize, 256usize, 17usize), (65, 256, 31), (131, 256, 73)] {
                let rb = (cols / ty.block_elems()) * ty.block_bytes();
                let mut w_raw = vec![0u8; rows * rb];
                if ty == GgmlType::F32 {
                    for c in w_raw.chunks_exact_mut(4) {
                        let v = ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                        c.copy_from_slice(&v.to_le_bytes());
                    }
                } else {
                    for c in w_raw.chunks_exact_mut(2) {
                        let v = ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                        c.copy_from_slice(&(v.to_bits() >> 16).to_le_bytes()[0..2]);
                    }
                }
                let w_b = vk.alloc(w_raw.len()).unwrap();
                vk.htod(&w_raw, &w_b, 0).unwrap();
                let x_vals: Vec<f32> = (0..nd * cols).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
                let x_b = vk.alloc(x_vals.len() * 4).unwrap();
                vk.htod(to_bytes(&x_vals), &x_b, 0).unwrap();
                let y_ref = vk.alloc(nd * rows * 4).unwrap();
                let y_got = vk.alloc(nd * rows * 4).unwrap();
                let ws = vk.wspec(ty);
                let gx = rows.div_ceil(64);
                let nk = (cols / 64) as u32;
                let xm = if nd <= 16 { 16u32 } else if nd <= 32 { 32u32 } else { 64u32 };
                vk.run("gemm_f_dp", &ws, [gx, nd.div_ceil(128), 1],
                    &[&0u64, &w_b.addr(), &x_b.addr(), &0u64, &y_ref.addr(), &(nd as u32), &(cols as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
                let s_r2 = [&ws[..], &[xm, 4 * xm, 0, 128]].concat();
                vk.run("gemm_f_r2", &s_r2, [gx, nd.div_ceil(xm as usize), 1],
                    &[&0u64, &w_b.addr(), &x_b.addr(), &0u64, &y_got.addr(), &(nd as u32), &(cols as u32), &(rows as u32), &(rows as u32), &nk, &0i32, &1.0f32]).unwrap();
                let r = read_f32(&vk, &y_ref, nd * rows);
                let g = read_f32(&vk, &y_got, nd * rows);
                let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_diff <= 1e-4, "gemm_f_r2 mismatch ty={ty:?} rows={rows} nd={nd} max_diff={max_diff}");
            }
        }
    }

    #[test]
    fn vulkan_attn_prefill_tile_matches_dp() {
        let mut s = 0x9182_7364_55aa_cc11u64;
        let next = |st: &mut u64| -> u64 { *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *st };
        let rf = |st: &mut u64, scale: f32| (((next(st) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale;
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        for &kv_mode in &[0u32, 1u32, 2u32, 3u32, 7u32] {
            let vk = match Vk::new_kv(0, kv_mode, kv_mode) { Ok(v) => v, Err(_) => return };
            for &(hd, nh, nkv) in &[(64usize, 4usize, 2usize), (128, 8, 2), (256, 16, 2)] {
                let (pos0, t) = (96usize, 40usize);
                let total = pos0 + t;
                let kvd = nkv * hd;
                let q_vals: Vec<f32> = (0..t * nh * hd).map(|_| rf(&mut s, 0.5)).collect();
                let k_vals: Vec<f32> = (0..total * kvd).map(|_| rf(&mut s, 0.5)).collect();
                let v_vals: Vec<f32> = (0..total * kvd).map(|_| rf(&mut s, 0.5)).collect();
                let qg_vals: Vec<f32> = (0..t * nh * 2 * hd).map(|_| rf(&mut s, 1.0)).collect();
                let sink_vals: Vec<f32> = (0..nh).map(|_| rf(&mut s, 0.5)).collect();
                let q_b = vk.alloc(q_vals.len() * 4).unwrap();
                let k_f32 = vk.alloc(k_vals.len() * 4).unwrap();
                let v_f32 = vk.alloc(v_vals.len() * 4).unwrap();
                let qg_b = vk.alloc(qg_vals.len() * 4).unwrap();
                let sink_b = vk.alloc(sink_vals.len() * 4).unwrap();
                let step0 = vk.alloc(8).unwrap();
                let step_t = vk.alloc(8).unwrap();
                vk.htod(to_bytes(&q_vals), &q_b, 0).unwrap();
                vk.htod(to_bytes(&k_vals), &k_f32, 0).unwrap();
                vk.htod(to_bytes(&v_vals), &v_f32, 0).unwrap();
                vk.htod(to_bytes(&qg_vals), &qg_b, 0).unwrap();
                vk.htod(to_bytes(&sink_vals), &sink_b, 0).unwrap();
                let s0 = [0i32, 0];
                let st = [pos0 as i32, 0];
                vk.htod(unsafe { std::slice::from_raw_parts(s0.as_ptr().cast::<u8>(), 8) }, &step0, 0).unwrap();
                vk.htod(unsafe { std::slice::from_raw_parts(st.as_ptr().cast::<u8>(), 8) }, &step_t, 0).unwrap();
                let kv_bytes = vk.kv_words(total * kvd, hd) * 2;
                let kc_b = vk.alloc(kv_bytes).unwrap();
                let vc_b = vk.alloc(kv_bytes).unwrap();
                vk.kv_store(k_f32.addr(), v_f32.addr(), kc_b.addr(), vc_b.addr(), kvd, total, step0.addr(), hd).unwrap();
                // QSA mask: 1 bit per 4 keys, mw words per query row.
                let mw = (total / 4 + 1).div_ceil(32);
                let mut qm_vals = vec![0u32; t * mw];
                for qi in 0..t {
                    for w in 0..mw {
                        let mut bits = (next(&mut s) as u32) & 0x50A5_00FFu32;
                        if qi % 3 == 0 { bits &= 0xFFFF_00FFu32; }
                        qm_vals[qi * mw + w] = bits;
                    }
                    let last_blk = (pos0 + qi) >> 2;
                    qm_vals[qi * mw + (last_blk >> 5)] |= 1u32 << (last_blk & 31);
                }
                let qm_b = vk.alloc(qm_vals.len() * 4).unwrap();
                vk.htod(unsafe { std::slice::from_raw_parts(qm_vals.as_ptr().cast::<u8>(), qm_vals.len() * 4) }, &qm_b, 0).unwrap();
                let scale = 1.0f32 / (hd as f32).sqrt();
                let g = nh / nkv;
                let hper = g.min(32);
                let bq = 32 / hper;
                let hgroups = g.div_ceil(hper);
                for &(use_qm, win, use_sink, use_qg) in &[
                    (false, 0i32, false, false),
                    (false, 48i32, true, true),
                    (true, 0i32, false, true),
                ] {
                    let qm_a = if use_qm { qm_b.addr() } else { 0u64 };
                    let mw_a = if use_qm { mw as u32 } else { 0u32 };
                    let sink_a = if use_sink { sink_b.addr() } else { 0u64 };
                    let qg_a = if use_qg { qg_b.addr() } else { 0u64 };
                    let o_ref = vk.alloc(t * nh * hd * 4).unwrap();
                    let o_got = vk.alloc(t * nh * hd * 4).unwrap();
                    vk.run("attn_prefill_dp", &[0, (hd / 32) as u32], [t.div_ceil(4), nh, 1],
                        &[&q_b.addr(), &kc_b.addr(), &vc_b.addr(), &qg_a, &o_ref.addr(), &step_t.addr(), &(t as u32), &(nh as u32), &(nkv as u32), &scale, &qm_a, &mw_a, &0u32, &sink_a, &win]).unwrap();
                    vk.run("attn_prefill_tile", &[0, hd as u32], [t.div_ceil(bq), nkv * hgroups, 1],
                        &[&q_b.addr(), &kc_b.addr(), &vc_b.addr(), &qg_a, &o_got.addr(), &step_t.addr(), &(t as u32), &(nh as u32), &(nkv as u32), &scale, &qm_a, &mw_a,
                          &(bq as u32), &(hper as u32), &(hgroups as u32), &0u32, &sink_a, &win]).unwrap();
                    let r = read_f32(&vk, &o_ref, t * nh * hd);
                    let got = read_f32(&vk, &o_got, t * nh * hd);
                    let max_diff = r.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(max_diff <= 1e-4, "attn_prefill_tile kv={kv_mode} hd={hd} qm={use_qm} win={win} max_diff={max_diff}");
                }
            }
        }
    }

    #[test]
    fn vulkan_deltanet_chunk_matches_seq() {
        let vk = match Vk::new(0) { Ok(v) => v, Err(_) => return };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let mut s = 0x55aa_1234_9988_7766u64;
        let next = |st: &mut u64| -> u64 { *st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); *st };
        let rf = |st: &mut u64, scale: f32| (((next(st) >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale;
        let (nk, nv, dk, dv) = (16usize, 32usize, 128usize, 128usize);
        let ych = 2 * nk * dk + nv * dv;
        let scale = 1.0f32 / (dk as f32).sqrt();
        for &(t, ilv, with_dtb, with_o) in &[
            (16usize, false, false, true),
            (37usize, true, true, true),
            (64usize, false, false, false),
        ] {
            let mut y_vals = vec![0.0f32; t * ych];
            for tok in 0..t {
                for h in 0..nk {
                    let mut nq = 0.0f32;
                    let mut nk_sq = 0.0f32;
                    for d in 0..dk {
                        let qv = rf(&mut s, 1.0);
                        let kv = rf(&mut s, 1.0);
                        y_vals[tok * ych + h * dk + d] = qv;
                        y_vals[tok * ych + nk * dk + h * dk + d] = kv;
                        nq += qv * qv;
                        nk_sq += kv * kv;
                    }
                    let iq = 1.0 / nq.sqrt().max(1e-6);
                    let ik = 1.0 / nk_sq.sqrt().max(1e-6);
                    for d in 0..dk {
                        y_vals[tok * ych + h * dk + d] *= iq;
                        y_vals[tok * ych + nk * dk + h * dk + d] *= ik;
                    }
                }
                for i in 0..nv * dv { y_vals[tok * ych + 2 * nk * dk + i] = rf(&mut s, 0.5); }
            }
            let beta_vals: Vec<f32> = (0..t * nv).map(|_| if with_dtb { rf(&mut s, 2.0) } else { (next(&mut s) & 0xff) as f32 / 255.0 }).collect();
            let g_vals: Vec<f32> = (0..t * nv).map(|_| if with_dtb { rf(&mut s, 1.0) } else { -((next(&mut s) & 0xff) as f32 / 128.0) }).collect();
            let dtb_vals: Vec<f32> = (0..nv).map(|_| rf(&mut s, 0.5)).collect();
            let ga_vals: Vec<f32> = (0..nv).map(|_| -0.1 - ((next(&mut s) & 0xff) as f32 / 512.0)).collect();
            let s_init: Vec<f32> = (0..nv * dv * dk).map(|_| rf(&mut s, 0.1)).collect();
            let y_b = vk.alloc(y_vals.len() * 4).unwrap();
            let beta_b = vk.alloc(beta_vals.len() * 4).unwrap();
            let g_b = vk.alloc(g_vals.len() * 4).unwrap();
            let dtb_b = vk.alloc(dtb_vals.len() * 4).unwrap();
            let ga_b = vk.alloc(ga_vals.len() * 4).unwrap();
            let s_ref = vk.alloc(s_init.len() * 4).unwrap();
            let s_got = vk.alloc(s_init.len() * 4).unwrap();
            let o_ref = vk.alloc(t * nv * dv * 4).unwrap();
            let o_got = vk.alloc(t * nv * dv * 4).unwrap();
            vk.htod(to_bytes(&y_vals), &y_b, 0).unwrap();
            vk.htod(to_bytes(&beta_vals), &beta_b, 0).unwrap();
            vk.htod(to_bytes(&g_vals), &g_b, 0).unwrap();
            vk.htod(to_bytes(&dtb_vals), &dtb_b, 0).unwrap();
            vk.htod(to_bytes(&ga_vals), &ga_b, 0).unwrap();
            vk.htod(to_bytes(&s_init), &s_ref, 0).unwrap();
            vk.htod(to_bytes(&s_init), &s_got, 0).unwrap();
            let dtb_a = if with_dtb { dtb_b.addr() } else { 0u64 };
            let ga_a = if with_dtb { ga_b.addr() } else { 0u64 };
            let or_a = if with_o { o_ref.addr() } else { 0u64 };
            let og_a = if with_o { o_got.addr() } else { 0u64 };
            let (nc, sgs, rows) = vk.delta_cfg(dk, dv).unwrap();
            let spec = vk.delta_spec(1, nc, sgs, true);
            vk.run("deltanet", &spec, [nv, dv.div_ceil(8 * rows), 1], &[
                &y_b.addr(), &s_ref.addr(), &beta_b.addr(), &g_b.addr(), &or_a, &0u64, &dtb_a, &ga_a, &0u64,
                &(nk as u32), &(nv as u32), &(ilv as u32), &(dk as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32), &0u32,
            ]).unwrap();
            vk.run("deltanet_chunk", &[], [nv, dv / 16, 1], &[
                &y_b.addr(), &s_got.addr(), &beta_b.addr(), &g_b.addr(), &og_a, &dtb_a, &ga_a,
                &(nk as u32), &(nv as u32), &(ilv as u32), &(dv as u32), &scale, &(t as u32), &(ych as u32),
            ]).unwrap();
            let sr = read_f32(&vk, &s_ref, s_init.len());
            let sg = read_f32(&vk, &s_got, s_init.len());
            let s_diff = sr.iter().zip(&sg).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(s_diff <= 1e-4, "deltanet_chunk state mismatch t={t} ilv={ilv} dtb={with_dtb} max_diff={s_diff}");
            if with_o {
                let or = read_f32(&vk, &o_ref, t * nv * dv);
                let og = read_f32(&vk, &o_got, t * nv * dv);
                let o_diff = or.iter().zip(&og).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(o_diff <= 1e-4, "deltanet_chunk out mismatch t={t} ilv={ilv} dtb={with_dtb} max_diff={o_diff}");
            }
        }
    }

    #[test]
    fn vulkan_ink_moe_ffn_compact_bit_exact() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0xcafe_babe_1234_5678u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let (n, nf, n_exp, k) = (2304usize, 1152usize, 128usize, 8usize);
        let fill_q = |ty: GgmlType, rows: usize, cols: usize, next: &mut dyn FnMut() -> u64| -> (Vec<u8>, usize) {
            let rb = (cols / ty.block_elems()) * ty.block_bytes();
            let stride = rows * rb;
            let mut raw = vec![0u8; n_exp * stride];
            for blk in raw.chunks_exact_mut(ty.block_bytes()) {
                let d0 = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.04) + 0.005);
                for b in blk.iter_mut() { *b = (next() >> 56) as u8; }
                blk[0..2].copy_from_slice(&d0.to_le_bytes());
                if ty == GgmlType::Q4K {
                    let dm = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.02) + 0.001);
                    blk[2..4].copy_from_slice(&dm.to_le_bytes());
                }
            }
            (raw, stride)
        };
        for &(gu_ty, dn_ty, nt) in &[
            (GgmlType::IQ3S, GgmlType::IQ4NL, 3usize),
            (GgmlType::IQ2S, GgmlType::Q2_0, 3usize),
            (GgmlType::IQ3XXS, GgmlType::IQ4NL, 4usize),
            (GgmlType::IQ2XS, GgmlType::IQ4NL, 2usize),
            (GgmlType::Q4_0, GgmlType::Q8_0, 3usize),
        ] {
            let np = nt * k;
            let (gu_raw, gu_stride) = fill_q(gu_ty, 2 * nf, n, &mut next);
            let (dn_raw, dn_stride) = fill_q(dn_ty, n, nf, &mut next);
            let gu_b = vk.alloc(gu_raw.len()).unwrap();
            let dn_b = vk.alloc(dn_raw.len()).unwrap();
            vk.htod(&gu_raw, &gu_b, 0).unwrap();
            vk.htod(&dn_raw, &dn_b, 0).unwrap();
            // Craft router logits with deliberate duplicate top-k experts across tokens
            let mut rlogits = vec![0f32; nt * n_exp];
            for t in 0..nt {
                for e in 0..n_exp {
                    let base = if e < 12 { 1.5 } else { -1.0 };
                    rlogits[t * n_exp + e] = base + ((next() >> 40) as f32 / (1u64 << 24) as f32);
                }
            }
            let bias: Vec<f32> = (0..n_exp).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.2 - 0.1).collect();
            let gu_sc: Vec<f32> = (0..n_exp).map(|_| 0.8 + ((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.4).collect();
            let dn_sc: Vec<f32> = (0..n_exp).map(|_| 0.8 + ((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.4).collect();
            let hn: Vec<f32> = (0..nt * n).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();

            let rl_b = vk.alloc(rlogits.len() * 4).unwrap();
            let bi_b = vk.alloc(bias.len() * 4).unwrap();
            let gsc_src = vk.alloc(gu_sc.len() * 4).unwrap();
            let dsc_src = vk.alloc(dn_sc.len() * 4).unwrap();
            let hn_b = vk.alloc(hn.len() * 4).unwrap();
            let xh_b = vk.alloc(nt * n * 9 / 8).unwrap();
            vk.htod(to_bytes(&rlogits), &rl_b, 0).unwrap();
            vk.htod(to_bytes(&bias), &bi_b, 0).unwrap();
            vk.htod(to_bytes(&gu_sc), &gsc_src, 0).unwrap();
            vk.htod(to_bytes(&dn_sc), &dsc_src, 0).unwrap();
            vk.htod(to_bytes(&hn), &hn_b, 0).unwrap();
            vk.quant_xq(hn_b.addr(), n, n, nt, xh_b.addr()).unwrap();

            let (ids_r, wts_r, gsc_r, y_r, xq_r, d_r) = (
                vk.alloc(np * 4).unwrap(), vk.alloc(np * 4).unwrap(), vk.alloc(np * 4).unwrap(),
                vk.alloc(np * 2 * nf * 4).unwrap(), vk.alloc(np * nf * 9 / 8).unwrap(), vk.alloc(np * n * 4).unwrap(),
            );
            let (ids_c, wts_c, gsc_c, y_c, xq_c, d_c) = (
                vk.alloc(np * 4).unwrap(), vk.alloc(np * 4).unwrap(), vk.alloc(np * 4).unwrap(),
                vk.alloc(np * 2 * nf * 4).unwrap(), vk.alloc(np * nf * 9 / 8).unwrap(), vk.alloc(np * n * 4).unwrap(),
            );
            // Reference unfused path
            vk.ink_route(rl_b.addr(), bi_b.addr(), ids_r.addr(), wts_r.addr(), gsc_src.addr(), dsc_src.addr(), gsc_r.addr(), n_exp, k, 8.0, nt).unwrap();
            vk.moe_gemv(gu_ty, 2 * nf, n, gu_b.addr(), gu_stride, ids_r.addr(), np, hn_b.addr(), n, k, y_r.addr(), None, xh_b.addr()).unwrap();
            vk.situ_q(y_r.addr(), nf, np, gsc_r.addr(), 4.0, 25.0, xq_r.addr()).unwrap();
            vk.moe_gemv_dup(dn_ty, n, nf, dn_b.addr(), dn_stride, ids_r.addr(), np, y_r.addr(), 2 * nf, 1, d_r.addr(), None, xq_r.addr(), nt).unwrap();

            // Compacted indirect ink_moe_ffn path
            vk.ink_moe_ffn(
                rl_b.addr(), bi_b.addr(), ids_c.addr(), wts_c.addr(), gsc_src.addr(), dsc_src.addr(), gsc_c.addr(),
                n_exp, k, 8.0, nt,
                gu_ty, 2 * nf, n, gu_b.addr(), gu_stride,
                dn_ty, n, nf, dn_b.addr(), dn_stride,
                hn_b.addr(), n, xh_b.addr(), y_c.addr(), xq_c.addr(), d_c.addr(),
                nf, 4.0, 25.0,
            ).unwrap();

            assert_eq!(read_f32(&vk, &wts_c, np), read_f32(&vk, &wts_r, np), "ink_moe_ffn wts mismatch nt={nt}");
            // Gate+up outputs match generic moe_gemv_q to fp32 reduction order (~1e-5); downstream situ_q int8 rounding
            // can step by 1 LSB when a boundary value differs by 1 ULP, so verify d_c against generic d_r within 1e-2
            // AND verify exact agreement against non-compacted moe_gemv_iq8/moe_gemv_q8 when the fast plan applies.
            let yr = read_f32(&vk, &y_r, np * 2 * nf);
            let yc = read_f32(&vk, &y_c, np * 2 * nf);
            let max_ydiff = yr.iter().zip(&yc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_ydiff <= 1e-4, "ink_moe_ffn y mismatch gu={:?} dn={:?} nt={nt} max_ydiff={max_ydiff}", gu_ty, dn_ty);
            let dr = read_f32(&vk, &d_r, np * n);
            let dc = read_f32(&vk, &d_c, np * n);
            let max_diff = dr.iter().zip(&dc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff <= 1e-2, "ink_moe_ffn d vs moe_gemv_q mismatch gu={:?} dn={:?} nt={nt} max_diff={max_diff}", gu_ty, dn_ty);
            if let (Some((gu_k, gu_spec, gu_rpw, gu_gx)), Some((dn_k, dn_spec, dn_rpw, dn_gx))) = (
                vk.ink_moe_plan(gu_ty, 2 * nf, n, nt, false),
                vk.ink_moe_plan(dn_ty, n, nf, nt, false),
            ) {
                let gu_nc = gemv_cols(vk.0.llama, gu_ty, n).unwrap();
                let dn_nc = gemv_cols(vk.0.llama, dn_ty, nf).unwrap();
                let (y_nc, xq_nc, d_nc) = (
                    vk.alloc(np * 2 * nf * 4).unwrap(),
                    vk.alloc(np * nf * 9 / 8).unwrap(),
                    vk.alloc(np * n * 4).unwrap(),
                );
                vk.run(gu_k, &gu_spec, [gu_gx, np, 1], &[&gu_b.addr(), &ids_r.addr(), &xh_b.addr(), &y_nc.addr(), &(gu_stride as u64), &0u64, &0u64, &((2 * nf) as u32), &gu_nc, &(k as u32), &(nt as u32), &(gu_rpw as u32)]).unwrap();
                vk.situ_q(y_nc.addr(), nf, np, gsc_r.addr(), 4.0, 25.0, xq_nc.addr()).unwrap();
                vk.run(dn_k, &dn_spec, [dn_gx, np, 1], &[&dn_b.addr(), &ids_r.addr(), &xq_nc.addr(), &d_nc.addr(), &(dn_stride as u64), &0u64, &0u64, &(n as u32), &dn_nc, &1u32, &(np as u32), &(dn_rpw as u32)]).unwrap();
                let dnc = read_f32(&vk, &d_nc, np * n);
                let max_exact = dnc.iter().zip(&dc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_exact <= 1e-5, "ink_moe_ffn compact vs non-compact mismatch gu={:?} dn={:?} nt={nt} max_exact={max_exact}", gu_ty, dn_ty);
            }
        }
    }

    #[test]
    fn vulkan_ink_moe_q8_iq8_matches_dequant() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x1357_9bdf_2468_ace0u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        for &(ty, rows, cols) in &[
            (GgmlType::IQ1S,   64usize, 2304usize),
            (GgmlType::IQ1M,   64usize, 2304usize),
            (GgmlType::IQ2XXS, 64usize, 2304usize),
            (GgmlType::IQ2XS,  64usize, 2304usize),
            (GgmlType::IQ2S,   64usize, 2304usize),
            (GgmlType::IQ3XXS, 64usize, 2304usize),
            (GgmlType::IQ3S,   64usize, 2304usize),
            (GgmlType::IQ4NL,  64usize, 1152usize),
            (GgmlType::Q2_0,   64usize, 1152usize),
        ] {
            let row_bytes = (cols / ty.block_elems()) * ty.block_bytes();
            let mut w_raw = vec![0u8; rows * row_bytes];
            for blk in w_raw.chunks_exact_mut(ty.block_bytes()) {
                for b in blk.iter_mut() { *b = (next() >> 56) as u8; }
                let d0 = half::f16::from_f32((((next() >> 40) as f32 / (1u64 << 24) as f32) * 0.05) + 0.005);
                if ty == GgmlType::IQ1M {
                    let bits = d0.to_bits();
                    blk[49] = (blk[49] & 0x0f) | (((bits & 0x000f) as u8) << 4);
                    blk[51] = (blk[51] & 0x0f) | ((bits & 0x00f0) as u8);
                    blk[53] = (blk[53] & 0x0f) | (((bits >> 4) & 0x00f0) as u8);
                    blk[55] = (blk[55] & 0x0f) | (((bits >> 8) & 0x00f0) as u8);
                } else {
                    blk[0..2].copy_from_slice(&d0.to_le_bytes());
                }
            }
            let w_b = vk.alloc(w_raw.len()).unwrap();
            vk.htod(&w_raw, &w_b, 0).unwrap();
            let x_vals: Vec<f32> = (0..cols).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
            let x_b = vk.alloc(cols * 4).unwrap();
            vk.htod(to_bytes(&x_vals), &x_b, 0).unwrap();
            let xq_b = vk.alloc(cols * 9 / 8).unwrap();
            vk.quant_xq(x_b.addr(), cols, cols, 1, xq_b.addr()).unwrap();
            let mut xq_raw = vec![0u8; cols * 9 / 8];
            vk.dtoh(&xq_b, 0, &mut xq_raw).unwrap();
            let mut x_deq = vec![0f32; cols];
            for sb in 0..(cols / 32) {
                let sc = f32::from_le_bytes(xq_raw[cols + sb * 4..cols + sb * 4 + 4].try_into().unwrap());
                for j in 0..32 { x_deq[sb * 32 + j] = (xq_raw[sb * 32 + j] as i8) as f32 * sc; }
            }
            // Verify nm=1 vs nm=3 with 3 distinct tokens sharing the same expert: token 0's output must be bit-exact
            // regardless of companion draft tokens (prevents future-token ULP cross-talk in verify_forward).
            let x3_vals: Vec<f32> = (0..3 * cols).map(|i| if i < cols { x_vals[i] } else { ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }).collect();
            let x3_b = vk.alloc(x3_vals.len() * 4).unwrap();
            vk.htod(to_bytes(&x3_vals), &x3_b, 0).unwrap();
            let xq3_b = vk.alloc(3 * cols * 9 / 8).unwrap();
            vk.quant_xq(x3_b.addr(), cols, cols, 3, xq3_b.addr()).unwrap();
            let ids1: [i32; 1] = [0];
            let ids3: [i32; 3] = [0, 0, 0];
            let ids1_b = vk.alloc(4).unwrap();
            let ids3_b = vk.alloc(12).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(ids1.as_ptr().cast::<u8>(), 4) }, &ids1_b, 0).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(ids3.as_ptr().cast::<u8>(), 12) }, &ids3_b, 0).unwrap();
            let nc = gemv_cols(vk.0.llama, ty, cols).unwrap();
            let stride = rows * row_bytes;
            let (k1, s1, rpw1, gx1) = vk.ink_moe_plan(ty, rows, cols, 1, false).expect("ink_moe_plan nm=1");
            let (k3, s3, rpw3, gx3) = vk.ink_moe_plan(ty, rows, cols, 3, false).expect("ink_moe_plan nm=3");
            let y1 = vk.alloc(rows * 4).unwrap();
            let y3 = vk.alloc(3 * rows * 4).unwrap();
            vk.run(k1, &s1, [gx1, 1, 1], &[&w_b.addr(), &ids1_b.addr(), &xq_b.addr(), &y1.addr(), &(stride as u64), &0u64, &0u64, &(rows as u32), &nc, &1u32, &1u32, &(rpw1 as u32)]).unwrap();
            vk.run(k3, &s3, [gx3, 3, 1], &[&w_b.addr(), &ids3_b.addr(), &xq3_b.addr(), &y3.addr(), &(stride as u64), &0u64, &0u64, &(rows as u32), &nc, &1u32, &3u32, &(rpw3 as u32)]).unwrap();
            let g1 = read_f32(&vk, &y1, rows);
            let g3 = read_f32(&vk, &y3, 3 * rows);
            for i in 0..rows {
                assert_eq!(g1[i].to_bits(), g3[i].to_bits(), "{} cols={cols} nm=1 vs nm=3 not bit-exact row={i}: g1={} g3={}", ty.name(), g1[i], g3[i]);
            }
            let mut deq_row = vec![0f32; cols];
            for r in 0..rows {
                crate::quant::dequant_row(ty, &w_raw[r * row_bytes..(r + 1) * row_bytes], &mut deq_row);
                let expected: f32 = deq_row.iter().zip(&x_deq).map(|(&a, &b)| a * b).sum();
                let diff = (g1[r] - expected).abs();
                assert!(diff <= expected.abs() * 1e-4 + 1e-3, "{} cols={cols} moe_gemv_q8/iq8 mismatch row={r}: got={} exp={expected}", ty.name(), g1[r]);
            }
        }
    }

    #[test]
    fn vulkan_dspark_attn_matches_attn_decode() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x9876_5432_10fe_dcba_u64;
        let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let (bs, nh, nkv, hd) = (8usize, 24usize, 8usize, 128usize);
        let (qd, kw, pos) = (nh * hd, nkv * hd, 300usize);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let q: Vec<f32> = (0..bs * qd).map(|_| ((next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0).collect();
        let k_f16: Vec<half::f16> = (0..(pos + 1) * kw).map(|_| half::f16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32) * 1.5 - 0.75)).collect();
        let v_f16: Vec<half::f16> = (0..(pos + 1) * kw).map(|_| half::f16::from_f32(((next() >> 40) as f32 / (1u64 << 24) as f32) * 1.5 - 0.75)).collect();
        let q_b = vk.alloc(q.len() * 4).unwrap();
        let kc_b = vk.alloc(k_f16.len() * 2).unwrap();
        let vc_b = vk.alloc(v_f16.len() * 2).unwrap();
        let step_b = vk.alloc(2 * bs * 4).unwrap();
        let sc_b = vk.alloc(bs * nh * ATT_SPLITS * (hd + 2) * 4).unwrap();
        let out_ref = vk.alloc(bs * qd * 4).unwrap();
        let out_got = vk.alloc(bs * qd * 4).unwrap();
        let xq_ref = vk.alloc(bs * qd * 9 / 8).unwrap();
        let xq_got = vk.alloc(bs * qd * 9 / 8).unwrap();
        let steps: Vec<i32> = (0..bs).flat_map(|_| [pos as i32, 0]).collect();
        vk.htod(to_bytes(&q), &q_b, 0).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(k_f16.as_ptr().cast::<u8>(), k_f16.len() * 2) }, &kc_b, 0).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(v_f16.as_ptr().cast::<u8>(), v_f16.len() * 2) }, &vc_b, 0).unwrap();
        vk.htod(unsafe { std::slice::from_raw_parts(steps.as_ptr().cast::<u8>(), steps.len() * 4) }, &step_b, 0).unwrap();
        for &win in &[0usize, 128usize] {
            vk.attn_decode_q(q_b.addr(), kc_b.addr(), vc_b.addr(), 0, out_ref.addr(), sc_b.addr(), step_b.addr(), nh, nkv, hd, scale, i32::MAX, bs, xq_ref.addr(), 0, 0, 0, win).unwrap();
            let r = read_f32(&vk, &out_ref, bs * qd);
            for &sp in &[1usize, 4usize] {
                let used = vk.dspark_attn_q(q_b.addr(), kc_b.addr(), vc_b.addr(), out_got.addr(), sc_b.addr(), step_b.addr(), nh, nkv, hd, scale, bs, xq_got.addr(), win, sp).unwrap();
                assert_eq!(used, xq_got.addr());
                let g = read_f32(&vk, &out_got, bs * qd);
                let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_diff <= 1e-4, "dspark_attn win={win} splits={sp} mismatch max_diff={max_diff}");
            }
        }
    }

    #[test]
    fn vulkan_ink_attn_verify_1p_matches_split() {
        for &(kv_mode, row_b_per_head) in &[(0u32, 256usize), (2u32, 72usize)] {
            let Ok(vk) = Vk::new_kv(0, kv_mode, kv_mode) else { eprintln!("SKIP: no Vulkan device"); return; };
            let mut s = 0x55aa_1234_9876_fedc_u64;
            let mut next = || -> u64 { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
            let rand_f32 = |n: usize, lo: f32, hi: f32, next: &mut dyn FnMut() -> u64| -> Vec<f32> {
                (0..n).map(|_| lo + ((next() >> 40) as f32 / (1u64 << 24) as f32) * (hi - lo)).collect()
            };
            let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
            let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
                let mut out = vec![0f32; n];
                let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
                vk.dtoh(b, 0, dst).unwrap();
                out
            };
            let (nt, nh, nkv, hd, nr, ext, pos0, ring) = (3usize, 24usize, 8usize, 128usize, 8usize, 256usize, 320usize, 128usize);
            let (qd, kw) = (nh * hd, nkv * hd);
            let q = rand_f32(nt * qd, -1.0, 1.0, &mut next);
            let r_in = rand_f32(nt * nh * nr, -0.5, 0.5, &mut next);
            let sink = rand_f32(nt * nh, -1.0, 1.0, &mut next);
            let gate = rand_f32(nt * qd, -2.0, 2.0, &mut next);
            let bias = rand_f32(ext * nr, -0.5, 0.5, &mut next);
            let k_raw = rand_f32((pos0 + nt) * kw, -0.75, 0.75, &mut next);
            let v_raw = rand_f32((pos0 + nt) * kw, -0.75, 0.75, &mut next);
            let q_b = vk.alloc(q.len() * 4).unwrap();
            let r_b = vk.alloc(r_in.len() * 4).unwrap();
            let sink_b = vk.alloc(sink.len() * 4).unwrap();
            let gate_b = vk.alloc(gate.len() * 4).unwrap();
            let bias_b = vk.alloc(bias.len() * 4).unwrap();
            let k_src = vk.alloc(k_raw.len() * 4).unwrap();
            let v_src = vk.alloc(v_raw.len() * 4).unwrap();
            vk.htod(to_bytes(&q), &q_b, 0).unwrap();
            vk.htod(to_bytes(&r_in), &r_b, 0).unwrap();
            vk.htod(to_bytes(&sink), &sink_b, 0).unwrap();
            vk.htod(to_bytes(&gate), &gate_b, 0).unwrap();
            vk.htod(to_bytes(&bias), &bias_b, 0).unwrap();
            vk.htod(to_bytes(&k_raw), &k_src, 0).unwrap();
            vk.htod(to_bytes(&v_raw), &v_src, 0).unwrap();
            let row_b = nkv * row_b_per_head;
            let kc_full = vk.alloc((pos0 + nt) * row_b).unwrap();
            let vc_full = vk.alloc((pos0 + nt) * row_b).unwrap();
            let steps: Vec<i32> = (0..(pos0 + nt)).flat_map(|i| [i as i32, 0]).collect();
            let step_b = vk.alloc(steps.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(steps.as_ptr().cast::<u8>(), steps.len() * 4) }, &step_b, 0).unwrap();
            vk.kv_store(k_src.addr(), v_src.addr(), kc_full.addr(), vc_full.addr(), kw, pos0 + nt, step_b.addr(), hd).unwrap();
            let mut k_ring_raw = vec![0f32; ring * kw];
            let mut v_ring_raw = vec![0f32; ring * kw];
            for pos_i in (pos0 - ring)..pos0 {
                let dst = (pos_i % ring) * kw;
                let src = pos_i * kw;
                k_ring_raw[dst..dst + kw].copy_from_slice(&k_raw[src..src + kw]);
                v_ring_raw[dst..dst + kw].copy_from_slice(&v_raw[src..src + kw]);
            }
            let k_ring_src = vk.alloc(k_ring_raw.len() * 4).unwrap();
            let v_ring_src = vk.alloc(v_ring_raw.len() * 4).unwrap();
            vk.htod(to_bytes(&k_ring_raw), &k_ring_src, 0).unwrap();
            vk.htod(to_bytes(&v_ring_raw), &v_ring_src, 0).unwrap();
            let kc_ring = vk.alloc(ring * row_b).unwrap();
            let vc_ring = vk.alloc(ring * row_b).unwrap();
            let kc_new = vk.alloc(nt * row_b).unwrap();
            let vc_new = vk.alloc(nt * row_b).unwrap();
            let zero_step = [0i32, 0i32];
            let zero_step_b = vk.alloc(8).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(zero_step.as_ptr().cast::<u8>(), 8) }, &zero_step_b, 0).unwrap();
            vk.kv_store(k_ring_src.addr(), v_ring_src.addr(), kc_ring.addr(), vc_ring.addr(), kw, ring, zero_step_b.addr(), hd).unwrap();
            vk.kv_store(k_src.addr() + (pos0 * kw * 4) as u64, v_src.addr() + (pos0 * kw * 4) as u64, kc_new.addr(), vc_new.addr(), kw, nt, zero_step_b.addr(), hd).unwrap();
            let sc_b = vk.alloc(nt * nh * 32 * (hd + 2) * 4).unwrap();
            let out_ref = vk.alloc(nt * qd * 4).unwrap();
            let out_got = vk.alloc(nt * qd * 4).unwrap();
            let xq_ref = vk.alloc(nt * qd * 9 / 8).unwrap();
            let xq_got = vk.alloc(nt * qd * 9 / 8).unwrap();
            for &(is_swa, kc_a, vc_a, kn_a, vn_a, rg, win) in &[
                (false, kc_full.addr(), vc_full.addr(), 0u64, 0u64, pos0 + nt, 0usize),
                (true, kc_ring.addr(), vc_ring.addr(), kc_new.addr(), vc_new.addr(), ring, ring),
            ] {
                for &sp in &[8usize, 32usize] {
                    vk.ink_attn_verify(
                        q_b.addr(), r_b.addr(), sink_b.addr(), gate_b.addr(), kc_a, vc_a, kn_a, vn_a,
                        bias_b.addr(), sc_b.addr(), out_ref.addr(), xq_ref.addr(), 0, pos0, nt, nh, nkv, hd, nr, ext, rg, win, sp,
                    ).unwrap().unwrap();
                    vk.ink_attn_verify(
                        q_b.addr(), r_b.addr(), sink_b.addr(), gate_b.addr(), kc_a, vc_a, kn_a, vn_a,
                        bias_b.addr(), sc_b.addr(), out_got.addr(), xq_got.addr(), 0, pos0, nt, nh, nkv, hd, nr, ext, rg, win, 1,
                    ).unwrap().unwrap();
                    let r = read_f32(&vk, &out_ref, nt * qd);
                    let g = read_f32(&vk, &out_got, nt * qd);
                    let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(max_diff <= 1e-5, "ink_attn_verify_1p kv={kv_mode} swa={is_swa} sp={sp} max_diff={max_diff}");
                    let mut xqr = vec![0u8; nt * qd * 9 / 8];
                    let mut xqg = vec![0u8; nt * qd * 9 / 8];
                    vk.dtoh(&xq_ref, 0, &mut xqr).unwrap();
                    vk.dtoh(&xq_got, 0, &mut xqg).unwrap();
                    let max_qdiff = xqr[..nt * qd].iter().zip(&xqg[..nt * qd])
                        .map(|(&a, &b)| ((a as i8) as i32 - (b as i8) as i32).abs()).max().unwrap_or(0);
                    assert!(max_qdiff <= 1, "ink_attn_verify_1p xq kv={kv_mode} swa={is_swa} sp={sp} max_qdiff={max_qdiff}");
                }
            }
            let ds_steps: Vec<i32> = (0..nt).flat_map(|_| [(pos0 + nt - 1) as i32, 0]).collect();
            let ds_step_b = vk.alloc(ds_steps.len() * 4).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(ds_steps.as_ptr().cast::<u8>(), ds_steps.len() * 4) }, &ds_step_b, 0).unwrap();
            let scale = 1.0f32 / (hd as f32).sqrt();
            for &win in &[0usize, 128usize] {
                for &sp in &[4usize, 32usize] {
                    vk.dspark_attn_q(q_b.addr(), kc_full.addr(), vc_full.addr(), out_ref.addr(), sc_b.addr(), ds_step_b.addr(), nh, nkv, hd, scale, nt, xq_ref.addr(), win, sp).unwrap();
                    vk.dspark_attn_q(q_b.addr(), kc_full.addr(), vc_full.addr(), out_got.addr(), sc_b.addr(), ds_step_b.addr(), nh, nkv, hd, scale, nt, xq_got.addr(), win, 1).unwrap();
                    let r = read_f32(&vk, &out_ref, nt * qd);
                    let g = read_f32(&vk, &out_got, nt * qd);
                    let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(max_diff <= 1e-5, "dspark_attn_1p kv={kv_mode} win={win} sp={sp} max_diff={max_diff}");
                }
            }
        }
    }

    #[test]
    fn vulkan_ink_attn_prefill_tile_matches_ref() {
        let mut s = 0x51a7_c0de_1234_9876u64;
        let next = |s: &mut u64| -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s };
        let rand_f32 = |s: &mut u64, n: usize, sc: f32| -> Vec<f32> {
            (0..n).map(|_| ((next(s) % 10001) as f32 / 5000.0 - 1.0) * sc).collect()
        };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut raw = vec![0u8; n * 4];
            vk.dtoh(b, 0, &mut raw).unwrap();
            raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
        };
        for &(kv_mode, row_b_per_head) in &[(0u32, 256usize), (2u32, 72usize), (3u32, 48usize)] {
            let Ok(vk) = Vk::new_kv(0, kv_mode, kv_mode) else { eprintln!("SKIP: no Vulkan device"); return; };
            let (nh, nkv, hd, nr, ext, ring) = (24usize, 8usize, 128usize, 16usize, 128usize, 256usize);
            let (pos0, nt) = (320usize, 73usize);
            let qd = nh * hd;
            let row_b = nkv * row_b_per_head;
            let q_v = rand_f32(&mut s, nt * qd, 0.5);
            let r_v = rand_f32(&mut s, nt * nh * nr, 0.4);
            let sink_v = rand_f32(&mut s, nt * nh, 0.3);
            let gate_v = rand_f32(&mut s, nt * qd, 1.0);
            let bias_v = rand_f32(&mut s, ext * nr, 0.2);
            let mut rand_kv = |rows: usize| -> Vec<u8> {
                let mut v = vec![0u8; rows * row_b];
                for r in 0..rows {
                    for kh in 0..nkv {
                        let base = r * row_b + kh * row_b_per_head;
                        if kv_mode == 0 {
                            for i in 0..hd {
                                let h = half::f16::from_f32(((next(&mut s) % 1001) as f32 / 500.0 - 1.0) * 0.5).to_le_bytes();
                                v[base + 2 * i] = h[0];
                                v[base + 2 * i + 1] = h[1];
                            }
                        } else if kv_mode == 2 {
                            for i in 0..64 { v[base + i] = (next(&mut s) & 0xff) as u8; }
                            for g in 0..4 {
                                let d = half::f16::from_f32(0.05 + (next(&mut s) % 10) as f32 * 0.01).to_le_bytes();
                                v[base + 64 + 2 * g] = d[0];
                                v[base + 64 + 2 * g + 1] = d[1];
                            }
                        } else {
                            for i in 0..32 { v[base + i] = (next(&mut s) & 0xff) as u8; }
                            for g in 0..4 {
                                let d = half::f16::from_f32(0.05 + (next(&mut s) % 10) as f32 * 0.01).to_le_bytes();
                                let mn = half::f16::from_f32(-0.1 + (next(&mut s) % 10) as f32 * 0.02).to_le_bytes();
                                v[base + 32 + 2 * g] = d[0];
                                v[base + 32 + 2 * g + 1] = d[1];
                                v[base + 40 + 2 * g] = mn[0];
                                v[base + 40 + 2 * g + 1] = mn[1];
                            }
                        }
                    }
                }
                v
            };
            let up = |bytes: &[u8]| -> Buf { let b = vk.alloc(bytes.len()).unwrap(); vk.htod(bytes, &b, 0).unwrap(); b };
            let q_b = up(to_bytes(&q_v));
            let r_b = up(to_bytes(&r_v));
            let sink_b = up(to_bytes(&sink_v));
            let gate_b = up(to_bytes(&gate_v));
            let bias_b = up(to_bytes(&bias_v));
            let kc_full = up(&rand_kv(pos0 + nt));
            let vc_full = up(&rand_kv(pos0 + nt));
            let kc_ring = up(&rand_kv(ring));
            let vc_ring = up(&rand_kv(ring));
            let kc_new = up(&rand_kv(nt));
            let vc_new = up(&rand_kv(nt));
            let out_ref = vk.alloc(nt * qd * 4).unwrap();
            let out_got = vk.alloc(nt * qd * 4).unwrap();
            for &(is_swa, kc_a, vc_a, kn_a, vn_a, rg, win) in &[
                (false, kc_full.addr(), vc_full.addr(), 0u64, 0u64, pos0 + nt, 0usize),
                (true, kc_ring.addr(), vc_ring.addr(), kc_new.addr(), vc_new.addr(), ring, ring),
            ] {
                vk.run("ink_attn_prefill", &[0, (hd / 32) as u32], [nt.div_ceil(4), nh, 1], &[
                    &q_b.addr(), &r_b.addr(), &sink_b.addr(), &gate_b.addr(), &kc_a, &vc_a, &kn_a, &vn_a, &bias_b.addr(), &out_ref.addr(), &0u64,
                    &(pos0 as u32), &(nt as u32), &(nh as u32), &(nkv as u32), &(nr as u32), &(ext as u32), &(rg as u32), &(win as u32),
                ]).unwrap();
                vk.ink_attn_prefill(
                    q_b.addr(), r_b.addr(), sink_b.addr(), gate_b.addr(), kc_a, vc_a, kn_a, vn_a,
                    bias_b.addr(), out_got.addr(), pos0, nt, nh, nkv, hd, nr, ext, rg, win,
                ).unwrap();
                let r = read_f32(&vk, &out_ref, nt * qd);
                let g = read_f32(&vk, &out_got, nt * qd);
                let max_diff = r.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_diff <= 1e-4, "ink_attn_prefill_tile kv={kv_mode} swa={is_swa} max_diff={max_diff}");
            }
        }
    }

    #[test]
    fn vulkan_ink_conv_clip_kv_matches_ref() {
        let Ok(vk) = Vk::new_kv(0, 2, 2) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x5151_2345_6789_abcdu64;
        let mut rf = |scale: f32| -> f32 {
            s ^= s << 13; s ^= s >> 7; s ^= s << 17;
            (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
        };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_u8 = |b: &Buf, n: usize| -> Vec<u8> { let mut o = vec![0u8; n]; vk.dtoh(b, 0, &mut o).unwrap(); o };
        let (nkv, hd, nc, nt) = (8usize, 128usize, 4usize, 3usize);
        let kw = nkv * hd;
        let kv_row_bytes = 2 * vk.kv_words(kw, hd);
        for &(which, has_taps, use_pos_ptr) in &[(0u32, true, false), (1u32, true, false), (0u32, false, true), (1u32, false, true)] {
            let cur_v: Vec<f32> = (0..nt * kw).map(|_| rf(2.0)).collect();
            let w_v: Vec<f32> = (0..kw * nc).map(|_| rf(0.5)).collect();
            let taps_v: Vec<f32> = (0..nt * nkv * nc).map(|_| rf(0.5)).collect();
            let hist_v: Vec<f32> = (0..(nc - 1) * kw).map(|_| rf(1.5)).collect();
            let cur_b = vk.alloc(cur_v.len() * 4).unwrap();
            let w_b = vk.alloc(w_v.len() * 4).unwrap();
            let taps_b = vk.alloc(taps_v.len() * 4).unwrap();
            let h_ref = vk.alloc(hist_v.len() * 4).unwrap();
            let h_got = vk.alloc(hist_v.len() * 4).unwrap();
            let log_ref = vk.alloc(nt * kw * 4).unwrap();
            let log_got = vk.alloc(nt * kw * 4).unwrap();
            let tmp_b = vk.alloc(nt * kw * 4).unwrap();
            let ring = if use_pos_ptr { 16usize } else { nt };
            let pos0 = if use_pos_ptr { 14usize } else { 0usize };
            let pos_b = vk.alloc(4).unwrap();
            vk.htod(&(pos0 as i32).to_le_bytes(), &pos_b, 0).unwrap();
            let dst_ref = vk.alloc(ring * kv_row_bytes).unwrap();
            let dst_got = vk.alloc(ring * kv_row_bytes).unwrap();
            vk.memset(&dst_ref).unwrap();
            vk.memset(&dst_got).unwrap();
            vk.htod(to_bytes(&cur_v), &cur_b, 0).unwrap();
            vk.htod(to_bytes(&w_v), &w_b, 0).unwrap();
            vk.htod(to_bytes(&taps_v), &taps_b, 0).unwrap();
            vk.htod(to_bytes(&hist_v), &h_ref, 0).unwrap();
            vk.htod(to_bytes(&hist_v), &h_got, 0).unwrap();

            let taps_a = if has_taps { taps_b.addr() } else { 0 };
            let (thr, eps) = if which == 0 { (5.0f32, 0.0f32) } else { (0.0f32, 1e-6f32) };
            vk.ink_conv_fused(cur_b.addr(), 0, w_b.addr(), taps_a, h_ref.addr(), log_ref.addr(), tmp_b.addr(), 0, kw, nc, hd, nt, 0).unwrap();
            if which == 0 {
                if use_pos_ptr {
                    vk.ink_clip_pos(tmp_b.addr(), 0, hd, nkv, nt, thr, eps, 1.0, dst_ref.addr(), ring, pos_b.addr(), 0.0, 1.0).unwrap();
                } else {
                    vk.ink_clip_n(tmp_b.addr(), 0, hd, nkv, nt, thr, eps, 1.0, dst_ref.addr(), pos0, ring, 0, 0.0, 1.0).unwrap();
                }
            } else if use_pos_ptr {
                vk.ink_clip_pos_v(tmp_b.addr(), 0, hd, nkv, nt, thr, eps, 1.0, dst_ref.addr(), ring, pos_b.addr(), 0.0, 1.0).unwrap();
            } else {
                vk.ink_clip_n_v(tmp_b.addr(), 0, hd, nkv, nt, thr, eps, 1.0, dst_ref.addr(), pos0, ring, 0, 0.0, 1.0).unwrap();
            }
            assert!(vk.ink_conv_clip_kv(
                cur_b.addr(), w_b.addr(), taps_a, h_got.addr(), log_got.addr(), dst_got.addr(),
                if use_pos_ptr { pos_b.addr() } else { 0 }, nkv, hd, nc, nt, thr, eps,
                if use_pos_ptr { 0 } else { pos0 }, ring, which,
            ).unwrap());
            assert_eq!(read_u8(&h_got, hist_v.len() * 4), read_u8(&h_ref, hist_v.len() * 4), "hist mismatch");
            assert_eq!(read_u8(&log_got, nt * kw * 4), read_u8(&log_ref, nt * kw * 4), "log mismatch");
            assert_eq!(read_u8(&dst_got, ring * kv_row_bytes), read_u8(&dst_ref, ring * kv_row_bytes),
                "kv dst mismatch which={which} taps={has_taps} pos_ptr={use_pos_ptr}");
        }
    }

    #[test]
    fn vulkan_ink_commit_verify_rollback_and_swa_wrap_exact() {
        let Ok(vk) = Vk::new_kv(0, 2, 2) else { eprintln!("SKIP: no Vulkan device"); return; };
        let to_u8 = |v: &[u32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_u32 = |b: &Buf, n: usize| -> Vec<u32> {
            let mut o = vec![0u32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(o.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            o
        };
        let (n_slot, kw, n, hm, vmax, nt, n_swa) = (2usize, 128usize, 256usize, 3usize, 16usize, 4usize, 8usize);
        let rk = 2 * vk.kv_words(kw, 128);
        let rv = 2 * vk.kv_words_v(kw, 128);
        let (rk_u32, rv_u32) = (rk / 4, rv / 4);
        let h_total = hm * (2 * kw + 2 * n);
        let log_slot = vmax * (2 * kw + 2 * n);
        let widths = [kw, kw, n, n];
        let h_offs = [0, hm * kw, 2 * hm * kw, hm * (2 * kw + n)];
        let l_offs = [0, vmax * kw, 2 * vmax * kw, vmax * (2 * kw + n)];

        for &(keep, pos0) in &[(1usize, 7usize), (2, 6), (3, 7), (4, 5)] {
            let hist0_v: Vec<u32> = (0..h_total).map(|i| 0x1000_0000 + i as u32).collect();
            let hist1_v: Vec<u32> = (0..h_total).map(|i| 0x2000_0000 + i as u32).collect();
            let h0 = vk.alloc(h_total * 4).unwrap();
            let h1 = vk.alloc(h_total * 4).unwrap();
            let k0 = vk.alloc(n_swa * rk).unwrap();
            let v0 = vk.alloc(n_swa * rv).unwrap();
            vk.htod(to_u8(&hist0_v), &h0, 0).unwrap();
            vk.htod(to_u8(&hist1_v), &h1, 0).unwrap();
            vk.memset(&k0).unwrap();
            vk.memset(&v0).unwrap();

            // Slot 0 = SWA (has k0/v0), Slot 1 = Full (k/v ptrs = 0)
            let ptrs_v: [u64; 6] = [h0.addr(), k0.addr(), v0.addr(), h1.addr(), 0, 0];
            let ptrs_b = vk.alloc(48).unwrap();
            vk.htod(unsafe { std::slice::from_raw_parts(ptrs_v.as_ptr().cast::<u8>(), 48) }, &ptrs_b, 0).unwrap();
            let hist_bak = vk.alloc(n_slot * h_total * 4).unwrap();
            let conv_log_v: Vec<u32> = (0..n_slot * log_slot).map(|i| 0x5000_0000 + i as u32).collect();
            let conv_log = vk.alloc(conv_log_v.len() * 4).unwrap();
            vk.htod(to_u8(&conv_log_v), &conv_log, 0).unwrap();
            let swa_k_v: Vec<u32> = (0..n_slot * vmax * rk_u32).map(|i| 0x7000_0000 + i as u32).collect();
            let swa_v_v: Vec<u32> = (0..n_slot * vmax * rv_u32).map(|i| 0x8000_0000 + i as u32).collect();
            let swa_k = vk.alloc(swa_k_v.len() * 4).unwrap();
            let swa_v = vk.alloc(swa_v_v.len() * 4).unwrap();
            vk.htod(to_u8(&swa_k_v), &swa_k, 0).unwrap();
            vk.htod(to_u8(&swa_v_v), &swa_v, 0).unwrap();

            // Mode 0: backup ds.hist -> hist_bak
            assert!(vk.ink_commit_verify(ptrs_b.addr(), hist_bak.addr(), conv_log.addr(), swa_k.addr(), swa_v.addr(), n_slot, kw, n, hm, vmax, 0, 0, nt, n_swa, rk, rv, 0).unwrap());
            // Clobber ds.hist as verify_forward would (with garbage from rejected tokens)
            let dirty = vec![0xdead_beefu32; h_total];
            vk.htod(to_u8(&dirty), &h0, 0).unwrap();
            vk.htod(to_u8(&dirty), &h1, 0).unwrap();
            // Mode 1: rollback ds.hist + commit SWA KV across ring wrap
            assert!(vk.ink_commit_verify(ptrs_b.addr(), hist_bak.addr(), conv_log.addr(), swa_k.addr(), swa_v.addr(), n_slot, kw, n, hm, vmax, pos0, keep, nt, n_swa, rk, rv, 1).unwrap());

            for (il, (hb, orig)) in [(&h0, &hist0_v), (&h1, &hist1_v)].into_iter().enumerate() {
                let got = read_u32(hb, h_total);
                if keep >= nt {
                    assert_eq!(got, dirty, "keep==nt should leave hist untouched");
                } else {
                    for j in 0..4 {
                        let w = widths[j];
                        let ho = h_offs[j];
                        let lo = il * log_slot + l_offs[j];
                        let mut exp = vec![0u32; hm * w];
                        if keep >= hm {
                            exp.copy_from_slice(&conv_log_v[lo + (keep - hm) * w..lo + keep * w]);
                        } else {
                            let old = (hm - keep) * w;
                            exp[..old].copy_from_slice(&orig[ho + keep * w..ho + hm * w]);
                            exp[old..].copy_from_slice(&conv_log_v[lo..lo + keep * w]);
                        }
                        assert_eq!(&got[ho..ho + hm * w], &exp[..], "hist rollback mismatch keep={keep} slot={il} conv={j}");
                    }
                }
            }
            let got_k = read_u32(&k0, n_swa * rk_u32);
            let got_v = read_u32(&v0, n_swa * rv_u32);
            for t in 0..keep {
                let row = (pos0 + t) % n_swa;
                assert_eq!(&got_k[row * rk_u32..(row + 1) * rk_u32], &swa_k_v[t * rk_u32..(t + 1) * rk_u32], "SWA K commit mismatch keep={keep} t={t}");
                assert_eq!(&got_v[row * rv_u32..(row + 1) * rv_u32], &swa_v_v[t * rv_u32..(t + 1) * rv_u32], "SWA V commit mismatch keep={keep} t={t}");
            }
        }
    }

    #[test]
    fn hc_fusion_shared_memory_fits_16kb() {
        assert!(spv_smem::shared_bytes("hc_write_norm", &[0], 0).unwrap() <= 16384);
        assert!(spv_smem::shared_bytes("hc_mix_q", &[0], 0).unwrap() <= 16384);
        for nt in 1u32..=4 {
            assert!(spv_smem::shared_bytes("hc_up_mix_q", &[0, nt], 0).unwrap() <= 16384);
        }
    }

    #[test]
    fn vulkan_hc_fusions_bit_exact() {
        let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut s_q = 0x9e37_79b9_7f4a_7c15u64;
        let mut rng_f32 = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| {
                s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                (((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * scale
            }).collect()
        };
        let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
            let mut out = vec![0f32; n];
            let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
            vk.dtoh(b, 0, dst).unwrap();
            out
        };
        let read_u8 = |vk: &Vk, b: &Buf, n: usize| -> Vec<u8> {
            let mut out = vec![0u8; n];
            vk.dtoh(b, 0, &mut out).unwrap();
            out
        };

        let (n, hc, cols, eps) = (256usize, 4usize, 256usize, 1e-6f32);
        let d = hc * n;
        for &nt in &[1usize, 4usize] {
            let r_init = rng_f32(nt * d, 1.5);
            let out_init = rng_f32(nt * n, 1.0);
            let inj_vals = rng_f32(nt * hc, 2.0);
            let w_vals = rng_f32(d, 1.2);

            let inj_b = vk.alloc(nt * hc * 4).unwrap();
            let w_b = vk.alloc(d * 4).unwrap();
            vk.htod(to_bytes(&inj_vals), &inj_b, 0).unwrap();
            vk.htod(to_bytes(&w_vals), &w_b, 0).unwrap();

            // 1. hc_write_norm (clear=true, xq!=0) vs hc_write + per-stream rms_norm + quant_xq
            let xq_bytes = nt * d * 9 / 8;
            let r_ref = vk.alloc(nt * d * 4).unwrap();
            let o_ref = vk.alloc(nt * n * 4).unwrap();
            let xn_ref = vk.alloc(nt * d * 4).unwrap();
            let xq_ref = vk.alloc(xq_bytes).unwrap();
            vk.htod(to_bytes(&r_init), &r_ref, 0).unwrap();
            vk.htod(to_bytes(&out_init), &o_ref, 0).unwrap();
            vk.hc_write(r_ref.addr(), o_ref.addr(), inj_b.addr(), n, hc, nt, true).unwrap();
            for st in 0..hc {
                let off = 4 * (st * n) as u64;
                vk.rms_norm(r_ref.addr() + off, d, w_b.addr() + off, xn_ref.addr() + off, d, n, nt, eps).unwrap();
            }
            vk.quant_xq(xn_ref.addr(), d, d, nt, xq_ref.addr()).unwrap();

            let r_f = vk.alloc(nt * d * 4).unwrap();
            let o_f = vk.alloc(nt * n * 4).unwrap();
            let xn_f = vk.alloc(nt * d * 4).unwrap();
            let xq_f = vk.alloc(xq_bytes).unwrap();
            let cnt_b = vk.alloc(nt * 4).unwrap();
            vk.memset(&cnt_b).unwrap();
            vk.htod(to_bytes(&r_init), &r_f, 0).unwrap();
            vk.htod(to_bytes(&out_init), &o_f, 0).unwrap();
            vk.hc_write_norm(r_f.addr(), o_f.addr(), inj_b.addr(), w_b.addr(), xn_f.addr(), n, hc, nt, true, eps, cnt_b.addr(), xq_f.addr()).unwrap();

            assert_eq!(read_f32(&vk, &r_f, nt * d), read_f32(&vk, &r_ref, nt * d), "hc_write_norm r mismatch nt={nt}");
            assert_eq!(read_f32(&vk, &o_f, nt * n), vec![0f32; nt * n], "hc_write_norm clear mismatch nt={nt}");
            assert_eq!(read_u8(&vk, &cnt_b, nt * 4), vec![0u8; nt * 4], "hc_write_norm cnt reset mismatch nt={nt}");
            assert_eq!(read_f32(&vk, &xn_f, nt * d), read_f32(&vk, &xn_ref, nt * d), "hc_write_norm xn mismatch nt={nt}");
            assert_eq!(read_u8(&vk, &xq_f, xq_bytes), read_u8(&vk, &xq_ref, xq_bytes), "hc_write_norm xq mismatch nt={nt}");

            // rms_norm_streams (no hc_write)
            let xn_s = vk.alloc(nt * d * 4).unwrap();
            let xq_s = vk.alloc(xq_bytes).unwrap();
            vk.rms_norm_streams(r_ref.addr(), w_b.addr(), xn_s.addr(), n, hc, nt, eps, xq_s.addr()).unwrap();
            assert_eq!(read_f32(&vk, &xn_s, nt * d), read_f32(&vk, &xn_ref, nt * d), "rms_norm_streams xn mismatch nt={nt}");
            assert_eq!(read_u8(&vk, &xq_s, xq_bytes), read_u8(&vk, &xq_ref, xq_bytes), "rms_norm_streams xq mismatch nt={nt}");

            // 2. hc_mix_q vs hc_mix + quant_xq
            let g_vals = rng_f32(nt * d, 2.0);
            let g_b = vk.alloc(nt * d * 4).unwrap();
            vk.htod(to_bytes(&g_vals), &g_b, 0).unwrap();
            let hq_bytes = nt * n * 9 / 8;
            let h_ref = vk.alloc(nt * n * 4).unwrap();
            let hq_ref = vk.alloc(hq_bytes).unwrap();
            vk.hc_mix(xn_ref.addr(), g_b.addr(), h_ref.addr(), n, hc, nt).unwrap();
            vk.quant_xq(h_ref.addr(), n, n, nt, hq_ref.addr()).unwrap();
            let h_f = vk.alloc(nt * n * 4).unwrap();
            let hq_f = vk.alloc(hq_bytes).unwrap();
            vk.hc_mix_q(xn_ref.addr(), g_b.addr(), h_f.addr(), n, hc, nt, hq_f.addr()).unwrap();
            assert_eq!(read_f32(&vk, &h_f, nt * n), read_f32(&vk, &h_ref, nt * n), "hc_mix_q out mismatch nt={nt}");
            assert_eq!(read_u8(&vk, &hq_f, hq_bytes), read_u8(&vk, &hq_ref, hq_bytes), "hc_mix_q xq mismatch nt={nt}");

            // 3. gemvq2_silu with real quantized Q8_0 weights
            let make_q8_0 = |rows: usize, cols: usize, rng: &mut u64| -> Vec<u8> {
                let nb = cols / 32;
                let mut raw = vec![0u8; rows * nb * 34];
                for blk in raw.chunks_exact_mut(34) {
                    *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17;
                    let d_f16 = half::f16::from_f32((((*rng >> 40) as f32 / (1u64 << 24) as f32) * 0.1) + 0.01);
                    blk[0..2].copy_from_slice(&d_f16.to_le_bytes());
                    for b in &mut blk[2..] {
                        *rng ^= *rng << 13; *rng ^= *rng >> 7; *rng ^= *rng << 17;
                        *b = (*rng >> 56) as u8;
                    }
                }
                raw
            };
            let wa_bytes = make_q8_0(cols, d, &mut s_q);
            let wb_bytes = make_q8_0(hc, d, &mut s_q);
            let wa_b = vk.alloc(wa_bytes.len()).unwrap();
            let wb_b = vk.alloc(wb_bytes.len()).unwrap();
            vk.htod(&wa_bytes, &wa_b, 0).unwrap();
            vk.htod(&wb_bytes, &wb_b, 0).unwrap();
            let ta = GpuTensor::new(GgmlType::Q8_0, cols, d, wa_b);
            let tb = GpuTensor::new(GgmlType::Q8_0, hc, d, wb_b);
            let ya_ref = vk.alloc(nt * cols * 4).unwrap();
            let yb_ref = vk.alloc(nt * hc * 4).unwrap();
            let ya_f = vk.alloc(nt * cols * 4).unwrap();
            let yb_f = vk.alloc(nt * hc * 4).unwrap();
            vk.gemvq2(&ta, &tb, xn_ref.addr(), d, xq_ref.addr(), ya_ref.addr(), yb_ref.addr(), nt).unwrap();
            vk.hc_silu(ya_ref.addr(), 1.0 / hc as f32, nt * cols).unwrap();
            assert!(vk.gemvq2_silu(&ta, &tb, xn_ref.addr(), xq_ref.addr(), ya_f.addr(), yb_f.addr(), 1.0 / hc as f32, nt).unwrap());
            assert_eq!(read_f32(&vk, &ya_f, nt * cols), read_f32(&vk, &ya_ref, nt * cols), "gemvq2_silu ya mismatch nt={nt}");
            assert_eq!(read_f32(&vk, &yb_f, nt * hc), read_f32(&vk, &yb_ref, nt * hc), "gemvq2_silu yb mismatch nt={nt}");

            // 4. hc_up_mix_q vs unfused gemvq + hc_mix_q
            let wup_bytes = make_q8_0(d, cols, &mut s_q);
            let wup_b = vk.alloc(wup_bytes.len()).unwrap();
            vk.htod(&wup_bytes, &wup_b, 0).unwrap();
            let tup = GpuTensor::new(GgmlType::Q8_0, d, cols, wup_b);
            let hg_ref = vk.alloc(nt * d * 4).unwrap();
            let hout_ref = vk.alloc(nt * n * 4).unwrap();
            let hout_q_ref = vk.alloc(hq_bytes).unwrap();
            let hout_f = vk.alloc(nt * n * 4).unwrap();
            let hout_q_f = vk.alloc(hq_bytes).unwrap();
            vk.gemvq(&tup, ya_ref.addr(), cols, 0, hg_ref.addr(), d, nt).unwrap();
            vk.hc_mix_q(xn_ref.addr(), hg_ref.addr(), hout_ref.addr(), n, hc, nt, hout_q_ref.addr()).unwrap();
            assert!(vk.hc_up_mix_q(&tup, ya_ref.addr(), xn_ref.addr(), hout_f.addr(), n, hc, nt, hout_q_f.addr()).unwrap());
            let got_out = read_f32(&vk, &hout_f, nt * n);
            let ref_out = read_f32(&vk, &hout_ref, nt * n);
            let nbad = got_out.iter().zip(&ref_out).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            assert_eq!(nbad, 0, "hc_up_mix_q out differs from gemvq + hc_mix_q in {nbad} of {} values (nt={nt})", nt * n);
            let got_q = read_u8(&vk, &hout_q_f, hq_bytes);
            let ref_q = read_u8(&vk, &hout_q_ref, hq_bytes);
            let q_len = nt * n;
            let max_qi = got_q[..q_len].iter().zip(&ref_q[..q_len])
                .map(|(&a, &b)| ((a as i8) as i32 - (b as i8) as i32).abs()).max().unwrap_or(0);
            assert_eq!(max_qi, 0, "hc_up_mix_q xq int8 differs from gemvq + hc_mix_q (nt={nt})");
            let got_sc: &[f32] = unsafe { std::slice::from_raw_parts(got_q[q_len..].as_ptr().cast(), (hq_bytes - q_len) / 4) };
            let ref_sc: &[f32] = unsafe { std::slice::from_raw_parts(ref_q[q_len..].as_ptr().cast(), (hq_bytes - q_len) / 4) };
            let max_sc = got_sc.iter().zip(ref_sc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert_eq!(max_sc, 0.0, "hc_up_mix_q xq scale differs from gemvq + hc_mix_q (nt={nt})");
        }
    }
}

#[test]
fn host_readback_requires_pending_work_outside_recording() {
    assert!(check_readback(false, false, false, true).is_ok());
    assert!(check_readback(false, false, false, false).is_err());
    assert!(check_readback(true, false, false, true).is_err());
    assert!(check_readback(false, true, false, true).is_err());
    assert!(check_readback(false, false, true, true).is_err());
}

/// Hold the second submission behind the unused transfer timeline. Even if the
/// waiter regresses to waiting for all work, release the gate before asserting.
#[test]
#[ignore = "requires Vulkan hardware"]
fn host_readback_waits_only_for_the_requested_submission() -> anyhow::Result<()> {
    let gpu = Vk::new(0)?;
    gpu.sync()?;
    assert!(gpu.kick_signal().is_err());
    gpu.batch(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
    gpu.graph(42, &mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
    if gpu.beside_overlaps() {
        gpu.beside(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
    }
    if gpu.copy_beside_overlaps() {
        gpu.copy_beside(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
        gpu.copy_independent(&mut || { assert!(gpu.kick_signal().is_err()); Ok(()) })?;
        gpu.copy_join()?;
    }
    let (a, pa) = gpu.host_mailbox(64)?;
    let (b, pb) = gpu.host_mailbox(64)?;
    let ones = (&gpu as &dyn Backend).zeros::<f32>(64)?;
    (&gpu as &dyn Backend).put(&[1.0f32; 64], &ones, 0)?;
    gpu.add(a.addr(), ones.addr(), 64)?;
    let first = gpu.kick_signal()?.unwrap();
    let wait = gpu.signal_waiter().unwrap();
    let foreign = HostSignal { timeline: Arc::new(()), value: first.value };
    assert!(wait(foreign).is_err());
    gpu.add(b.addr(), ones.addr(), 64)?;
    let gate = gpu.0.st().tval + 1;
    gpu.0.st().twait = gate;
    let second = gpu.kick_signal()?.unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let value = first.value();
    let worker = wait.clone();
    std::thread::spawn(move || { let _ = tx.send(worker(first)); });
    let result = rx.recv_timeout(std::time::Duration::from_secs(5));
    unsafe {
        gpu.0.dev.signal_semaphore(&vk::SemaphoreSignalInfo::default().semaphore(gpu.0.tsem).value(gate))?;
    }
    result??;
    assert!(second.value() > value && value > 0);
    for i in 0..64 { assert_eq!(unsafe { pa.cast::<f32>().add(i).read_volatile() }, 1.0); }
    drop(gpu);
    wait(second)?;
    for i in 0..64 { assert_eq!(unsafe { pb.cast::<f32>().add(i).read_volatile() }, 1.0); }
    Ok(())
}

#[test]
fn vulkan_htod_copies_from_mapped_host_memory_in_place() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let n = 3 << 20;
    let Some((home, at)) = vk.alloc_host_mapped(n).unwrap() else { eprintln!("SKIP: no mapped host memory"); return; };
    let data = unsafe { std::slice::from_raw_parts_mut(at, n) };
    for (i, b) in data.iter_mut().enumerate() { *b = (i * 7 + i / 251) as u8; }
    let data = &*data;
    let dst = vk.alloc(n).unwrap();
    let read = |off: usize, len: usize| { let mut out = vec![0u8; len]; vk.dtoh(&dst, off, &mut out).unwrap(); out };
    // On the main queue: nothing goes through `staging`, and the page advice of `cold` leaves the bytes alone.
    crate::weights::NO_FIT.set(true);
    crate::weights::cold(data);
    crate::weights::NO_FIT.set(false);
    vk.sync().unwrap();
    vk.htod(&data[256..256 + (2 << 20)], &dst, 512).unwrap();
    assert_eq!(vk.0.st().staged, 0, "the copy went through staging");
    assert!(read(512, 2 << 20) == data[256..256 + (2 << 20)]);
    // Beside the kernels (the transfer queue where there is one), at an odd offset and size.
    vk.copy_beside(&mut || vk.htod(&data[4099..4099 + 100_001], &dst, 1031)).unwrap();
    vk.copy_join().unwrap();
    assert!(read(1031, 100_001) == data[4099..4099 + 100_001]);
    vk.beside(&mut || vk.htod(&data[..n], &dst, 0)).unwrap();
    vk.beside_join().unwrap();
    assert!(read(0, n) == *data);
    // Other host memory still goes through `staging`; a dropped home is forgotten.
    let other = vec![9u8; 1 << 20];
    vk.htod(&other, &dst, 0).unwrap();
    assert!(vk.0.st().staged > 0);
    assert!(read(0, 1 << 20) == other);
    drop(home);
    assert!(vk.0.st().hosts.is_empty());
}

#[test]
fn vulkan_copy_beside_and_independent_round_trip() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    let overlaps = vk.copy_beside_overlaps();
    eprintln!("vulkan_copy_beside_and_independent_round_trip: copy_beside_overlaps={overlaps} tq={}", vk.0.tq.is_some());
    let to_bytes = |v: &[f32]| unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
    let read_f32 = |vk: &Vk, b: &Buf, n: usize| -> Vec<f32> {
        let mut out = vec![0f32; n];
        let dst = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
        vk.dtoh(b, 0, dst).unwrap();
        out
    };
    // Small (<= 64 KB, would otherwise inline via cmd_update_buffer) and large (> 64 KB, staged).
    let n_small = 1024usize;
    let n_large = 32768usize;
    let small_src: Vec<f32> = (0..n_small).map(|i| (i as f32) * 0.25 + 1.0).collect();
    let large_src: Vec<f32> = (0..n_large).map(|i| ((i % 97) as f32) * 0.5 - 10.0).collect();
    let ones_s = vec![2.0f32; n_small];
    let ones_l = vec![3.0f32; n_large];
    let dst_s = vk.alloc(n_small * 4).unwrap();
    let dst_l = vk.alloc(n_large * 4).unwrap();
    let acc_s = vk.alloc(n_small * 4).unwrap();
    let acc_l = vk.alloc(n_large * 4).unwrap();
    vk.htod(to_bytes(&ones_s), &acc_s, 0).unwrap();
    vk.htod(to_bytes(&ones_l), &acc_l, 0).unwrap();
    // 1. copy_beside orders after prior compute and routes both small (<= 64 KB) and large copies to the transfer queue.
    let t0 = vk.0.st().tval;
    vk.add(acc_s.addr(), acc_s.addr(), n_small).unwrap();
    vk.copy_beside(&mut || vk.htod(to_bytes(&small_src), &dst_s, 0)).unwrap();
    let (t1, cw1) = { let st = vk.0.st(); (st.tval, st.cwait) };
    vk.copy_beside(&mut || vk.htod(to_bytes(&large_src), &dst_l, 0)).unwrap();
    let (t2, cw2) = { let st = vk.0.st(); (st.tval, st.cwait) };
    vk.copy_join().unwrap();
    let tw1 = vk.0.st().twait;
    if overlaps {
        assert!(t1 > t0 && cw1 == t1, "small copy_beside did not submit to transfer queue: t0={t0} t1={t1} cw1={cw1}");
        assert!(t2 > t1 && cw2 == t2 && tw1 >= t2, "large copy_beside/copy_join did not arm twait: t1={t1} t2={t2} cw2={cw2} tw1={tw1}");
    }
    vk.add(acc_s.addr(), dst_s.addr(), n_small).unwrap();
    vk.add(acc_l.addr(), dst_l.addr(), n_large).unwrap();
    let got_s = read_f32(&vk, &acc_s, n_small);
    let got_l = read_f32(&vk, &acc_l, n_large);
    for i in 0..n_small { assert_eq!(got_s[i], 4.0 + small_src[i], "copy_beside small[{i}]"); }
    for i in 0..n_large { assert_eq!(got_l[i], 3.0 + large_src[i], "copy_beside large[{i}]"); }

    // 2. copy_independent overlaps independent transfers with queued compute and preserves twait across copy_join.
    let small2: Vec<f32> = (0..n_small).map(|i| (i as f32) * 0.125 - 5.0).collect();
    let large2: Vec<f32> = (0..n_large).map(|i| ((i % 53) as f32) * 0.25 + 7.0).collect();
    let t3 = vk.0.st().tval;
    vk.add(acc_s.addr(), acc_s.addr(), n_small).unwrap();
    vk.copy_independent(&mut || {
        vk.htod(to_bytes(&small2), &dst_s, 0)?;
        vk.htod(to_bytes(&large2), &dst_l, 0)
    }).unwrap();
    let (t4, cw4) = { let st = vk.0.st(); (st.tval, st.cwait) };
    vk.copy_join().unwrap();
    let tw2 = vk.0.st().twait;
    if overlaps {
        assert!(t4 > t3 && cw4 == t4 && tw2 >= t4, "copy_independent/copy_join did not arm twait: t3={t3} t4={t4} cw4={cw4} tw2={tw2}");
    }
    eprintln!("vulkan_copy_beside_and_independent_round_trip: tval={t0}->{t1}->{t2}->{t4} twait=({tw1},{tw2})");
    vk.add(acc_s.addr(), dst_s.addr(), n_small).unwrap();
    vk.add(acc_l.addr(), dst_l.addr(), n_large).unwrap();
    let got_s2 = read_f32(&vk, &acc_s, n_small);
    let got_l2 = read_f32(&vk, &acc_l, n_large);
    for i in 0..n_small { assert_eq!(got_s2[i], 2.0 * (4.0 + small_src[i]) + small2[i], "copy_independent small[{i}]"); }
    for i in 0..n_large { assert_eq!(got_l2[i], (3.0 + large_src[i]) + large2[i], "copy_independent large[{i}]"); }
}

/// Whether a `quant_xq` dispatch targets the backend-private shared `Vk.1` scratch buffer (`pc[8..16]`).
fn quant_xq_writes_scratch(name: &str, pc: &[u8], scratch_addr: u64) -> bool {
    name == "quant_xq"
        && pc.len() >= 16
        && u64::from_le_bytes(pc[8..16].try_into().unwrap()) == scratch_addr
}

#[cfg(test)]
mod label_tests {
    use super::*;
    #[test]
    fn flush_span_of_no_dispatch_is_zero() {
        assert_eq!(flush_span(&[], 0), 0);
        assert_eq!(flush_span(&[5, 9], 0), 0);
        assert_eq!(flush_span(&[3, 4, 7, 12], 2), 9);
        assert_eq!(flush_span(&[3, 4], 2), 0);
    }

    #[test]
    fn quant_xq_scratch_target_matches_only_shared_scratch() {
        const SCRATCH: u64 = 0x1234_5678_9abc_def0;
        const OTHER: u64 = 0x2234_5678_9abc_def0;
        let mut pc_scratch = Vec::with_capacity(32);
        pc_scratch.extend_from_slice(&0xdead_beefu64.to_le_bytes());
        pc_scratch.extend_from_slice(&SCRATCH.to_le_bytes());
        pc_scratch.extend_from_slice(&0u64.to_le_bytes());

        let mut pc_other = Vec::with_capacity(32);
        pc_other.extend_from_slice(&0xdead_beefu64.to_le_bytes());
        pc_other.extend_from_slice(&OTHER.to_le_bytes());
        pc_other.extend_from_slice(&0u64.to_le_bytes());

        assert!(quant_xq_writes_scratch("quant_xq", &pc_scratch, SCRATCH));
        assert!(!quant_xq_writes_scratch("quant_xq", &pc_other, SCRATCH));
        assert!(!quant_xq_writes_scratch("quant_xq", &pc_scratch[..12], SCRATCH));
        assert!(!quant_xq_writes_scratch("swiglu_q", &pc_scratch, SCRATCH));
        assert!(!quant_xq_writes_scratch("gemv_q", &pc_scratch, SCRATCH));
        assert!(!quant_xq_writes_scratch("gemv_f", &pc_scratch, SCRATCH));
    }
}

#[test]
fn vulkan_batch_quant_xq_scratch_ordering() {
    let Ok(vk) = Vk::new(0) else { eprintln!("SKIP: no Vulkan device"); return; };
    const ROWS: usize = 256;
    const COLS: usize = 1024;
    const N_ROWS_IDX: usize = 64;
    const TOP_K: usize = 4;

    let make_q4_0 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let blocks = cols / 32;
        let row_bytes = blocks * GgmlType::Q4_0.block_bytes();
        let mut out = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks {
                let blk = &mut out[r * row_bytes + b * 18..][..18];
                let scale = (1 + (r + b + seed) % 5) as f32 / 64.0;
                blk[0..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
                for j in 0..16 {
                    blk[2 + j] = (((j + b + r + seed) & 15) | (((j * 3 + r + seed) & 15) << 4)) as u8;
                }
            }
        }
        out
    };
    let make_q8_0 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let blocks = cols / 32;
        let row_bytes = blocks * GgmlType::Q8_0.block_bytes();
        let mut out = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks {
                let blk = &mut out[r * row_bytes + b * 34..][..34];
                let scale = (1 + (r * 3 + b + seed) % 7) as f32 / 128.0;
                blk[0..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
                for j in 0..32 {
                    let q = (((r * 7 + b * 13 + j * 5 + seed) % 251) as i32 - 125) as i8;
                    blk[2 + j] = q as u8;
                }
            }
        }
        out
    };
    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    let prebarriers = || vk.0.st().batch_xq_prebarriers;
    let gpu = &vk as &dyn Backend;

    let upload_q = |ty: GgmlType, rows: usize, cols: usize, raw: &[u8]| -> GpuTensor {
        let b = gpu.zeros::<u8>(raw.len()).unwrap();
        gpu.put(raw, &b, 0).unwrap();
        GpuTensor::new(ty, rows, cols, b)
    };
    let w1 = upload_q(GgmlType::Q4_0, ROWS, COLS, &make_q4_0(ROWS, COLS, 1));
    let w2 = upload_q(GgmlType::Q4_0, ROWS, COLS, &make_q4_0(ROWS, COLS, 2));
    let w3 = upload_q(GgmlType::Q8_0, ROWS, COLS, &make_q8_0(ROWS, COLS, 3));
    let wf_data: Vec<f32> = (0..ROWS * COLS).map(|i| ((i * 17 + 5) % 31) as f32 / 32.0 - 0.5).collect();
    let wf_buf = gpu.zeros::<f32>(wf_data.len()).unwrap();
    gpu.put(&wf_data, &wf_buf, 0).unwrap();
    let w_f32 = GpuTensor::new(GgmlType::F32, ROWS, COLS, wf_buf);

    // Distinct activations so any unordered overwrite of shared Vk.1 scratch produces visibly wrong values.
    let make_x = |len: usize, scale: f32, bias: f32, step: usize| -> Vec<f32> {
        (0..len).map(|i| (((i * step + 7) % 37) as f32 / 18.5 - 1.0) * scale + bias).collect()
    };
    let x1_buf = gpu.zeros::<f32>(2 * COLS).unwrap();
    let x2_buf = gpu.zeros::<f32>(COLS).unwrap();
    let x3_buf = gpu.zeros::<f32>(COLS).unwrap();
    let x4_buf = gpu.zeros::<f32>(COLS).unwrap();
    gpu.put(&make_x(2 * COLS, 1.5, 0.25, 11), &x1_buf, 0).unwrap();
    gpu.put(&make_x(COLS, -2.0, -0.75, 13), &x2_buf, 0).unwrap();
    gpu.put(&make_x(COLS, 3.0, 1.25, 19), &x3_buf, 0).unwrap();
    gpu.put(&make_x(COLS, 0.75, -0.125, 23), &x4_buf, 0).unwrap();
    let xq_ext = gpu.zeros::<u8>(COLS * 9 / 8).unwrap();

    let (y1_ref, y2_ref, y3_ref, yf_ref) = (
        gpu.zeros::<f32>(2 * ROWS).unwrap(),
        gpu.zeros::<f32>(2 * ROWS).unwrap(),
        gpu.zeros::<f32>(ROWS).unwrap(),
        gpu.zeros::<f32>(ROWS).unwrap(),
    );
    let (y1_got, y2_got, y3_got, yf_got) = (
        gpu.zeros::<f32>(2 * ROWS).unwrap(),
        gpu.zeros::<f32>(2 * ROWS).unwrap(),
        gpu.zeros::<f32>(ROWS).unwrap(),
        gpu.zeros::<f32>(ROWS).unwrap(),
    );

    // 1. Sequential baseline outside batch emits zero batch scratch pre-barriers.
    let b0 = prebarriers();
    gpu.gemv(&w1, x1_buf.addr(), y1_ref.addr()).unwrap();
    gpu.gemv(&w2, x2_buf.addr(), y2_ref.addr()).unwrap();
    gpu.gemv(&w3, x3_buf.addr(), y3_ref.addr()).unwrap();
    assert_eq!(prebarriers() - b0, 0, "unbatched GEMVs must not emit batch scratch pre-barriers");
    let ref1 = bits(&gpu.get::<f32>(&y1_ref, 0, ROWS).unwrap());
    let ref2 = bits(&gpu.get::<f32>(&y2_ref, 0, ROWS).unwrap());
    let ref3 = bits(&gpu.get::<f32>(&y3_ref, 0, ROWS).unwrap());

    // 2. Multiple GEMVs in one batch using distinct activations and shared Vk.1 scratch.
    for iter in 0..4 {
        let b0 = prebarriers();
        gpu.batch(&mut || {
            gpu.gemv(&w1, x1_buf.addr(), y1_got.addr())?;
            gpu.gemv(&w2, x2_buf.addr(), y2_got.addr())?;
            gpu.gemv(&w3, x3_buf.addr(), y3_got.addr())
        }).unwrap();
        assert_eq!(prebarriers() - b0, 2, "iter {iter}: 3 shared-scratch GEMVs require exactly 2 pre-barriers");
        assert_eq!(bits(&gpu.get::<f32>(&y1_got, 0, ROWS).unwrap()), ref1, "iter {iter}: y1 mismatch");
        assert_eq!(bits(&gpu.get::<f32>(&y2_got, 0, ROWS).unwrap()), ref2, "iter {iter}: y2 mismatch");
        assert_eq!(bits(&gpu.get::<f32>(&y3_got, 0, ROWS).unwrap()), ref3, "iter {iter}: y3 mismatch");
    }

    // 3. No extra pre-barriers for external quant_xq buffers, pre-quantized GEMVs, or float GEMVs.
    gpu.quant_xq(x4_buf.addr(), COLS, COLS, 1, xq_ext.addr()).unwrap();
    gpu.gemvq(&w2, x4_buf.addr(), COLS, xq_ext.addr(), y2_ref.addr(), ROWS, 1).unwrap();
    gpu.gemv(&w_f32, x2_buf.addr(), yf_ref.addr()).unwrap();
    let ref2_ext = bits(&gpu.get::<f32>(&y2_ref, 0, ROWS).unwrap());
    let reff = bits(&gpu.get::<f32>(&yf_ref, 0, ROWS).unwrap());
    let b0 = prebarriers();
    gpu.batch(&mut || {
        gpu.gemv(&w1, x1_buf.addr(), y1_got.addr())?;
        gpu.quant_xq(x4_buf.addr(), COLS, COLS, 1, xq_ext.addr())?;
        gpu.gemvq(&w2, x4_buf.addr(), COLS, xq_ext.addr(), y2_got.addr(), ROWS, 1)?;
        gpu.gemv(&w_f32, x2_buf.addr(), yf_got.addr())
    }).unwrap();
    assert_eq!(prebarriers() - b0, 0, "external quant_xq, pre-quantized GEMV, and float GEMV must not trigger Vk.1 pre-barriers");
    assert_eq!(bits(&gpu.get::<f32>(&y1_got, 0, ROWS).unwrap()), ref1);
    assert_eq!(bits(&gpu.get::<f32>(&y2_got, 0, ROWS).unwrap()), ref2_ext);
    assert_eq!(bits(&gpu.get::<f32>(&yf_got, 0, ROWS).unwrap()), reff);

    // 4. Mixed & paired operations in one batch: gemvq2 (nt=2), float gemv, gemv_rows_n, pre-quantized gemvq, and moe_gemv.
    let row_ids: Vec<i32> = (0..N_ROWS_IDX as i32).map(|i| (i * 3) % ROWS as i32).collect();
    let row_ids_buf = gpu.zeros::<i32>(N_ROWS_IDX).unwrap();
    gpu.put(&row_ids, &row_ids_buf, 0).unwrap();
    let y_rows_ref = gpu.zeros::<f32>(N_ROWS_IDX).unwrap();
    let y_rows_got = gpu.zeros::<f32>(N_ROWS_IDX).unwrap();

    let exp_stride = (ROWS * (COLS / 32) * GgmlType::Q4_0.block_bytes()).next_multiple_of(32);
    let mut exp_raw = vec![0u8; TOP_K * exp_stride];
    for e in 0..TOP_K {
        let m = make_q4_0(ROWS, COLS, 10 + e);
        exp_raw[e * exp_stride..][..m.len()].copy_from_slice(&m);
    }
    let exp_buf = gpu.zeros::<u8>(exp_raw.len()).unwrap();
    let exp_ids = gpu.zeros::<i32>(TOP_K).unwrap();
    gpu.put(&exp_raw, &exp_buf, 0).unwrap();
    gpu.put(&(0..TOP_K as i32).collect::<Vec<_>>(), &exp_ids, 0).unwrap();
    let ye_ref = gpu.zeros::<f32>(TOP_K * ROWS).unwrap();
    let ye_got = gpu.zeros::<f32>(TOP_K * ROWS).unwrap();
    let y_ext_ref = gpu.zeros::<f32>(ROWS).unwrap();
    let y_ext_got = gpu.zeros::<f32>(ROWS).unwrap();

    gpu.gemvq2(&w1, &w2, x1_buf.addr(), COLS, 0, y1_ref.addr(), y2_ref.addr(), 2).unwrap();
    gpu.gemv_rows_n(&w3, x3_buf.addr(), COLS, 0, row_ids_buf.addr(), N_ROWS_IDX, y_rows_ref.addr(), 1).unwrap();
    gpu.gemvq(&w1, x4_buf.addr(), COLS, xq_ext.addr(), y_ext_ref.addr(), ROWS, 1).unwrap();
    gpu.moe_gemv(GgmlType::Q4_0, ROWS, COLS, exp_buf.addr(), exp_stride, exp_ids.addr(), TOP_K, x2_buf.addr(), COLS, TOP_K, ye_ref.addr(), None, 0).unwrap();

    let b0 = prebarriers();
    gpu.batch(&mut || {
        gpu.gemvq2(&w1, &w2, x1_buf.addr(), COLS, 0, y1_got.addr(), y2_got.addr(), 2)?;
        gpu.gemv(&w_f32, x2_buf.addr(), yf_got.addr())?;
        gpu.gemv_rows_n(&w3, x3_buf.addr(), COLS, 0, row_ids_buf.addr(), N_ROWS_IDX, y_rows_got.addr(), 1)?;
        gpu.gemvq(&w1, x4_buf.addr(), COLS, xq_ext.addr(), y_ext_got.addr(), ROWS, 1)?;
        gpu.moe_gemv(GgmlType::Q4_0, ROWS, COLS, exp_buf.addr(), exp_stride, exp_ids.addr(), TOP_K, x2_buf.addr(), COLS, TOP_K, ye_got.addr(), None, 0)
    }).unwrap();
    assert_eq!(prebarriers() - b0, 2, "3 shared-scratch producers in mixed batch require exactly 2 pre-barriers");
    assert_eq!(bits(&gpu.get::<f32>(&y1_got, 0, 2 * ROWS).unwrap()), bits(&gpu.get::<f32>(&y1_ref, 0, 2 * ROWS).unwrap()));
    assert_eq!(bits(&gpu.get::<f32>(&y2_got, 0, 2 * ROWS).unwrap()), bits(&gpu.get::<f32>(&y2_ref, 0, 2 * ROWS).unwrap()));
    assert_eq!(bits(&gpu.get::<f32>(&yf_got, 0, ROWS).unwrap()), reff);
    assert_eq!(bits(&gpu.get::<f32>(&y_rows_got, 0, N_ROWS_IDX).unwrap()), bits(&gpu.get::<f32>(&y_rows_ref, 0, N_ROWS_IDX).unwrap()));
    assert_eq!(bits(&gpu.get::<f32>(&y_ext_got, 0, ROWS).unwrap()), bits(&gpu.get::<f32>(&y_ext_ref, 0, ROWS).unwrap()));
    assert_eq!(bits(&gpu.get::<f32>(&ye_got, 0, TOP_K * ROWS).unwrap()), bits(&gpu.get::<f32>(&ye_ref, 0, TOP_K * ROWS).unwrap()));

    // 5. Batch error restores state and nested batch preserves outer scratch tracking.
    let err = gpu.batch(&mut || {
        gpu.gemv(&w1, x1_buf.addr(), y1_got.addr())?;
        anyhow::bail!("injected batch error")
    });
    assert!(err.is_err());
    {
        let st = vk.0.st();
        assert!(!st.batch && !st.batch_xq_used);
    }
    let b0 = prebarriers();
    gpu.batch(&mut || gpu.gemv(&w2, x2_buf.addr(), y2_got.addr())).unwrap();
    assert_eq!(prebarriers() - b0, 0, "fresh batch after error must not carry stale batch_xq_used");

    let b0 = prebarriers();
    gpu.batch(&mut || {
        gpu.gemv(&w1, x1_buf.addr(), y1_got.addr())?;
        gpu.batch(&mut || gpu.gemv(&w2, x2_buf.addr(), y2_got.addr()))?;
        assert!(vk.0.st().batch && !vk.0.st().batch_xq_used);
        gpu.gemv(&w3, x3_buf.addr(), y3_got.addr())
    }).unwrap();
    assert_eq!(prebarriers() - b0, 1, "nested batch must barrier before overwriting outer Vk.1 scratch");
    assert_eq!(bits(&gpu.get::<f32>(&y1_got, 0, ROWS).unwrap()), ref1);
    assert_eq!(bits(&gpu.get::<f32>(&y2_got, 0, ROWS).unwrap()), ref2);
    assert_eq!(bits(&gpu.get::<f32>(&y3_got, 0, ROWS).unwrap()), ref3);

    // 6. Graph capture records the pre-barriers and replays bit-identically.
    if std::env::var_os("STRATA_NO_GRAPH").is_none() {
        const GRAPH_KEY: u64 = 0x5817_0001;
        let run_graph = || {
            gpu.graph(GRAPH_KEY, &mut || {
                gpu.batch(&mut || {
                    gpu.gemv(&w1, x1_buf.addr(), y1_got.addr())?;
                    gpu.gemv(&w2, x2_buf.addr(), y2_got.addr())?;
                    gpu.gemv(&w3, x3_buf.addr(), y3_got.addr())
                })
            })
        };
        gpu.memset(&y1_got).unwrap();
        gpu.memset(&y2_got).unwrap();
        gpu.memset(&y3_got).unwrap();
        let b0 = prebarriers();
        run_graph().unwrap();
        assert_eq!(prebarriers() - b0, 2, "graph capture must record 2 shared-scratch pre-barriers");
        assert_eq!(bits(&gpu.get::<f32>(&y1_got, 0, ROWS).unwrap()), ref1);
        assert_eq!(bits(&gpu.get::<f32>(&y2_got, 0, ROWS).unwrap()), ref2);
        assert_eq!(bits(&gpu.get::<f32>(&y3_got, 0, ROWS).unwrap()), ref3);

        for replay in 0..3 {
            gpu.memset(&y1_got).unwrap();
            gpu.memset(&y2_got).unwrap();
            gpu.memset(&y3_got).unwrap();
            let b1 = prebarriers();
            run_graph().unwrap();
            assert_eq!(prebarriers() - b1, 0, "replay {replay} must reuse recorded graph");
            assert_eq!(bits(&gpu.get::<f32>(&y1_got, 0, ROWS).unwrap()), ref1, "replay {replay}: y1 mismatch");
            assert_eq!(bits(&gpu.get::<f32>(&y2_got, 0, ROWS).unwrap()), ref2, "replay {replay}: y2 mismatch");
            assert_eq!(bits(&gpu.get::<f32>(&y3_got, 0, ROWS).unwrap()), ref3, "replay {replay}: y3 mismatch");
        }
        gpu.graph_clear().unwrap();
    }
}

#[test]
#[ignore = "requires Intel Vulkan hardware with signed integer dot products"]
fn mellum_vulkan_expert_down_dispatch() -> anyhow::Result<()> {
    const TOP_K: usize = 8;
    const ROWS: usize = 4;
    for (mellum, cols, tokens, kernel) in [
        (true, 896, 1, "moe_gemv_f"),
        (true, 896, 2, "moe_gemv_q"),
        (true, 2304, 1, "moe_gemv_q"),
        (true, 2304, 2, "moe_gemv_q"),
        (false, 896, 1, "moe_gemv_q"),
    ] {
        for resident in [TOP_K, 3] {
            let mut vk = Vk::new(0)?;
            let vendor = unsafe { vk.0.instance.get_physical_device_properties(vk.0.pd) }.vendor_id;
            ensure!(vendor == 0x8086 && vk.0.dp4, "requires Intel Vulkan with signed integer dot products");
            if mellum { vk.set_mellum_projections(); }
            let gpu = &vk as &dyn Backend;
            let routes = tokens * TOP_K;
            let stride = ROWS * (cols / 32) * 34;
            let mut weights = vec![1u8; TOP_K * stride];
            for block in weights.chunks_exact_mut(34) {
                block[..2].copy_from_slice(&half::f16::ONE.to_bits().to_le_bytes());
            }
            let input: Vec<_> = (0..routes).flat_map(|i| std::iter::repeat_n((i + 1) as f32, cols)).collect();
            let slots: Vec<_> = (0..routes).map(|i| {
                let expert = i % TOP_K;
                if expert < resident { expert as i32 } else { -1 }
            }).collect();
            let weights_buf = gpu.zeros::<u8>(weights.len())?;
            let input_buf = gpu.zeros::<f32>(input.len())?;
            let slots_buf = gpu.zeros::<i32>(routes)?;
            let expert_out = gpu.zeros::<f32>(routes * ROWS)?;
            let output = gpu.zeros::<f32>(tokens * ROWS)?;
            let routing_weights = gpu.zeros::<f32>(routes)?;
            let step = gpu.zeros::<i32>(2)?;
            gpu.put(&weights, &weights_buf, 0)?;
            gpu.put(&input, &input_buf, 0)?;
            gpu.put(&slots, &slots_buf, 0)?;
            gpu.put(&[1.0f32 / TOP_K as f32; TOP_K].repeat(tokens), &routing_weights, 0)?;

            // A fresh device's kernel cache identifies the pipeline recorded by the real dispatch.
            // Missing slots take the explicit-handoff path, where the GPU combine has no CPU mailbox.
            vk.moe_down_combine(GgmlType::Q8_0, ROWS, cols, weights_buf.addr(), stride, slots_buf.addr(), TOP_K,
                input_buf.addr(), expert_out.addr(), 0, output.addr(), routing_weights.addr(), 0, 0, 0, 0, step.addr(), tokens)?;
            let pipeline_names: Vec<_> = vk.0.st().pipes.keys()
                .filter_map(|(name, _)| matches!(*name, "moe_gemv_f" | "moe_gemv_q" | "moe_down_combine").then_some(*name))
                .collect();
            assert_eq!(pipeline_names, [kernel], "{cols} columns, {tokens} tokens, {resident} resident, Mellum={mellum}");
            let actual = gpu.get::<f32>(&expert_out, 0, routes * ROWS)?;
            for (i, rows) in actual.chunks_exact(ROWS).enumerate() {
                let expected = if slots[i] < 0 { 0.0 } else { ((i + 1) * cols) as f32 };
                assert!(rows.iter().all(|&x| (x - expected).abs() <= 0.001 * expected), "route {i}: {rows:?} vs {expected}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a physical Vulkan device"]
fn mellum_vulkan_q45_expert_down_dispatch() -> anyhow::Result<()> {
    use crate::backend::INDIRECT_STRIDE_FLAG;

    const TOP_K: usize = 8;
    const ROWS: usize = 133;
    const WEIGHT_OFFSET: usize = 32;
    let mut max_error = 0.0f32;
    let mut cases = 0;
    for ty in [GgmlType::Q4_0, GgmlType::Q5_0] {
        let code_count = if ty == GgmlType::Q4_0 { 16 } else { 32 };
        for (mellum, cols, tokens, float) in [
            (true, 896, 1, true),
            (true, 896, 2, false),
            (true, 2304, 1, false),
            (true, 2304, 2, false),
            (false, 896, 1, false),
        ] {
            let mut vk = Vk::new(0)?;
            let vendor = unsafe { vk.0.instance.get_physical_device_properties(vk.0.pd) }.vendor_id;
            ensure!(vendor == 0x8086 && vk.0.dp4, "requires Intel Vulkan with signed integer dot products");
            if mellum { vk.set_mellum_projections(); }
            let gpu = &vk as &dyn Backend;
            assert_eq!(gpu.moe_down_needs_float_input(ty, cols, tokens), float);
            assert_eq!(gpu.gemv_input(ty), crate::backend::GemvInput::Q8_32);

            let routes = tokens * TOP_K;
            let row_bytes = cols / 32 * ty.block_bytes();
            let slot_stride = (WEIGHT_OFFSET + ROWS * row_bytes).next_multiple_of(32);
            let mut weights = vec![0u8; TOP_K * slot_stride];
            let mut dequantized = vec![vec![0.0f32; cols]; TOP_K * ROWS];
            for (expert, slot) in weights.chunks_exact_mut(slot_stride).enumerate() {
                let matrix = &mut slot[WEIGHT_OFFSET..][..ROWS * row_bytes];
                for (row, bytes) in matrix.chunks_exact_mut(row_bytes).enumerate() {
                    for (b, block) in bytes.chunks_exact_mut(ty.block_bytes()).enumerate() {
                        let scale = (1 + (expert + row + b) % 7) as f32 / 64.0;
                        block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
                        let codes: [u8; 32] = std::array::from_fn(|j| ((j * 13 + b * 7 + row * 5 + expert * 3) % code_count) as u8);
                        let codes_start = if code_count == 32 {
                            let hi = codes.iter().enumerate().fold(0u32, |hi, (j, &q)| hi | (u32::from(q >> 4) << j));
                            block[2..6].copy_from_slice(&hi.to_le_bytes());
                            6
                        } else {
                            2
                        };
                        for j in 0..16 {
                            block[codes_start + j] = (codes[j] & 15) | ((codes[j + 16] & 15) << 4);
                        }
                    }
                    // GGUF block dequantization followed by an independent f64 dot is the floating reference.
                    crate::quant::dequant_row(ty, bytes, &mut dequantized[expert * ROWS + row]);
                }
            }
            let input: Vec<f32> = (0..routes * cols).map(|i| {
                let route = i / cols;
                let b = i % cols / 32;
                let j = i % 32;
                if j == 0 { return 127.0 / 64.0; }
                let q = ((j * 19 + b * 3 + route * 17) % 251) as f32 - 125.0;
                // Integer control cases are exactly Q8-representable. Float cases distinguish raw from quantized input.
                (q + if float { 0.25 } else { 0.0 }) / 64.0
            }).collect();
            let weights_buf = gpu.zeros::<u8>(weights.len())?;
            let input_buf = gpu.zeros::<f32>(input.len())?;
            let address_buf = gpu.zeros::<u64>(TOP_K)?;
            let routing_weights = gpu.zeros::<f32>(routes)?;
            let step = gpu.zeros::<i32>(2)?;
            gpu.put(&weights, &weights_buf, 0)?;
            gpu.put(&input, &input_buf, 0)?;
            let addresses: Vec<_> = (0..TOP_K).rev().map(|e| weights_buf.addr() + (e * slot_stride) as u64).collect();
            gpu.put(&addresses, &address_buf, 0)?;
            gpu.put(&[1.0f32 / TOP_K as f32; TOP_K].repeat(tokens), &routing_weights, 0)?;
            let poison_q = if float { Some(gpu.zeros::<u8>(routes * cols * 9 / 8)?) } else { None };

            for indirect in [false, true] {
                let (w, stride) = if indirect {
                    (address_buf.addr(), INDIRECT_STRIDE_FLAG | WEIGHT_OFFSET)
                } else {
                    (weights_buf.addr() + WEIGHT_OFFSET as u64, slot_stride)
                };
                for resident in [TOP_K, 3] {
                    let slots: Vec<i32> = (0..routes).map(|i| {
                        let expert = (i + i / TOP_K * 3) % TOP_K;
                        if expert >= resident { -1 }
                        else if indirect { (TOP_K - 1 - expert) as i32 }
                        else { expert as i32 }
                    }).collect();
                    let slots_buf = gpu.zeros::<i32>(routes)?;
                    let expert_out = gpu.zeros::<f32>(routes * ROWS)?;
                    let output = gpu.zeros::<f32>(tokens * ROWS)?;
                    gpu.put(&slots, &slots_buf, 0)?;
                    vk.moe_down_combine(ty, ROWS, cols, w, stride, slots_buf.addr(), TOP_K, input_buf.addr(), expert_out.addr(),
                        poison_q.as_ref().map_or(0, Buf::addr), output.addr(), routing_weights.addr(), 0, 0, 0, 0, step.addr(), tokens)?;
                    let pipes: Vec<_> = vk.0.st().pipes.keys()
                        .filter(|(name, _)| matches!(*name, "moe_gemv_f" | "moe_gemv_q" | "moe_down_combine"))
                        .cloned().collect();
                    let names: Vec<_> = pipes.iter().map(|(name, _)| *name).collect();
                    let case = (ty, cols, tokens, mellum, indirect, resident);
                    assert_eq!(names, [if float { "moe_gemv_f" } else { "moe_gemv_q" }], "{case:?}");
                    if float {
                        let (_, expected_wgs, expected_tiled, _, _) = moe_gemv_f_dispatch(
                            mellum, vk.0.moe_rpw_num, vk.0.wave64, vk.0.igpu, ROWS, cols, 1, input_buf.addr(), cols,
                        );
                        assert_eq!(&pipes[0].1[5..], &[1, expected_wgs, expected_tiled as u32], "{case:?} unexpected moe_gemv_f spec");
                    }
                    let actual = gpu.get::<f32>(&expert_out, 0, routes * ROWS)?;
                    let combined = gpu.get::<f32>(&output, 0, tokens * ROWS)?;
                    let mut expected_sum = vec![0.0; combined.len()];
                    for (route, actual) in actual.chunks_exact(ROWS).enumerate() {
                        let token = route / TOP_K;
                        let expert = (route + token * 3) % TOP_K;
                        for (row, &got) in actual.iter().enumerate() {
                            let w = &dequantized[expert * ROWS + row];
                            let x = &input[route * cols..][..cols];
                            let expected = if slots[route] < 0 { 0.0 } else {
                                w.iter().zip(x).map(|(&w, &x)| f64::from(w) * f64::from(x)).sum::<f64>() as f32
                            };
                            let error = (got - expected).abs();
                            max_error = max_error.max(error);
                            assert!(error <= 1e-4, "{case:?} route {route} row {row}: {got} vs {expected}");
                            expected_sum[token * ROWS + row] += expected / TOP_K as f32;
                        }
                    }
                    for (got, expected) in combined.into_iter().zip(expected_sum) {
                        assert!((got - expected).abs() <= 1e-4, "{case:?} combined: {got} vs {expected}");
                    }
                    cases += 1;
                }
            }
        }
    }
    // Unaligned float activation (x % 16 != 0) must fall back to scalar loads (VEC_X = 0) with identical dots.
    {
        let mut vk = Vk::new(0)?;
        vk.set_mellum_projections();
        let gpu = &vk as &dyn Backend;
        let (ty, cols) = (GgmlType::Q4_0, 896usize);
        let row_bytes = cols / 32 * ty.block_bytes();
        let slot_stride = (ROWS * row_bytes).next_multiple_of(32);
        let mut weights = vec![0u8; TOP_K * slot_stride];
        let mut deq = vec![0.0f32; cols];
        for (expert, slot) in weights.chunks_exact_mut(slot_stride).enumerate() {
            for (row, bytes) in slot[..ROWS * row_bytes].chunks_exact_mut(row_bytes).enumerate() {
                for (b, block) in bytes.chunks_exact_mut(ty.block_bytes()).enumerate() {
                    let scale = (1 + (expert + row + b) % 5) as f32 / 64.0;
                    block[..2].copy_from_slice(&half::f16::from_f32(scale).to_bits().to_le_bytes());
                    for j in 0..16 { block[2 + j] = (((j + b + row + expert) & 15) | (((j * 3 + expert) & 15) << 4)) as u8; }
                }
            }
        }
        let mut padded_in = vec![0.0f32; 1 + TOP_K * cols];
        for (i, dst) in padded_in[1..].iter_mut().enumerate() { *dst = ((i % 29) as f32 - 14.0) / 16.0; }
        let weights_buf = gpu.zeros::<u8>(weights.len())?;
        let input_buf = gpu.zeros::<f32>(padded_in.len())?;
        let slots_buf = gpu.zeros::<i32>(TOP_K)?;
        let expert_out = gpu.zeros::<f32>(TOP_K * ROWS)?;
        let output = gpu.zeros::<f32>(ROWS)?;
        let routing_weights = gpu.zeros::<f32>(TOP_K)?;
        let step = gpu.zeros::<i32>(2)?;
        gpu.put(&weights, &weights_buf, 0)?;
        gpu.put(&padded_in, &input_buf, 0)?;
        gpu.put(&(0..TOP_K as i32).collect::<Vec<_>>(), &slots_buf, 0)?;
        gpu.put(&[1.0f32 / TOP_K as f32; TOP_K], &routing_weights, 0)?;
        vk.moe_down_combine(ty, ROWS, cols, weights_buf.addr(), slot_stride, slots_buf.addr(), TOP_K,
            input_buf.addr() + 4, expert_out.addr(), 0, output.addr(), routing_weights.addr(), 0, 0, 0, 0, step.addr(), 1)?;
        let pipes: Vec<_> = vk.0.st().pipes.keys()
            .filter(|(name, _)| matches!(*name, "moe_gemv_f" | "moe_gemv_q" | "moe_down_combine"))
            .cloned().collect();
        assert_eq!(pipes.len(), 1);
        assert_eq!(pipes[0].0, "moe_gemv_f");
        let (_, expected_wgs, expected_tiled, _, _) = moe_gemv_f_dispatch(
            true, vk.0.moe_rpw_num, vk.0.wave64, vk.0.igpu, ROWS, cols, 1, input_buf.addr() + 4, cols,
        );
        assert_eq!(&pipes[0].1[5..], &[0, expected_wgs, expected_tiled as u32], "unaligned x must disable vec4 loads");
        let actual = gpu.get::<f32>(&expert_out, 0, TOP_K * ROWS)?;
        for expert in 0..TOP_K {
            let x = &padded_in[1 + expert * cols..][..cols];
            for row in 0..ROWS {
                let bytes = &weights[expert * slot_stride + row * row_bytes..][..row_bytes];
                crate::quant::dequant_row(ty, bytes, &mut deq);
                let expected = deq.iter().zip(x).map(|(&w, &x)| f64::from(w) * f64::from(x)).sum::<f64>() as f32;
                let error = (actual[expert * ROWS + row] - expected).abs();
                max_error = max_error.max(error);
                assert!(error <= 1e-4, "unaligned expert {expert} row {row}: {} vs {expected}", actual[expert * ROWS + row]);
            }
        }
        cases += 1;
    }
    eprintln!("Mellum Q4_0/Q5_0 Vulkan expert downs: {cases} cases, max dot error {max_error}");
    Ok(())
}

#[test]
fn mellum_vulkan_moe_gemv_f_dispatch_policy() {
    // Narrow per-route down (xg == 1, cols < 2048): tiled on Mellum with #427's moe_rpw_num.
    assert_eq!(moe_gemv_f_dispatch(true, 8192, false, true,  2304, 896,  1, 16, 896), (true,  64,  true,  8, 144));
    assert_eq!(moe_gemv_f_dispatch(true, 8192, false, false, 2304, 896,  1, 16, 896), (true,  256, true,  8, 36));
    assert_eq!(moe_gemv_f_dispatch(true, 8192, true,  false, 2304, 896,  1, 16, 896), (true,  256, true,  8, 36));
    // Unaligned activation address or stride disables VEC_X while preserving conservative tiling.
    assert_eq!(moe_gemv_f_dispatch(true, 8192, false, true,  2304, 896,  1, 20, 896), (false, 64,  true,  8, 144));
    assert_eq!(moe_gemv_f_dispatch(true, 8192, false, true,  2304, 896,  1, 16, 897), (false, 64,  true,  8, 144));
    // Shared activations (xg > 1) and wide projections (cols >= 2048) stay untiled (TILED = false, rpw = 1).
    assert_eq!(moe_gemv_f_dispatch(true, 8192, false, true,  640,  2560, 10, 16, 2560), (true, 32, false, 1, 640));
    assert_eq!(moe_gemv_f_dispatch(true, 8192, false, true,  512,  2048, 8,  16, 2048), (true, 32, false, 1, 512));
    assert_eq!(moe_gemv_f_dispatch(true, 8192, false, true,  2048, 2048, 1,  16, 2048), (true, 32, false, 1, 2048));
    assert_eq!(moe_gemv_f_dispatch(true, 8192, true,  false, 640,  2560, 10, 16, 2560), (true, 64, false, 1, 320));
    // STRATA_VK_MOE_RPW_NUM=0 disables tiling cleanly.
    assert_eq!(moe_gemv_f_dispatch(true, 0,    false, true,  2304, 896,  1, 16, 896), (true, 32, false, 1, 2304));
    // Non-Mellum keeps untiled execution with wave64-safe workgroup size.
    assert_eq!(moe_gemv_f_dispatch(false, 8192, false, true, 2304, 896,  1, 16, 896), (true, 32, false, 1, 2304));
    assert_eq!(moe_gemv_f_dispatch(false, 8192, true,  false, 2304, 896, 1, 16, 896), (true, 64, false, 1, 1152));
}

#[test]
fn mellum_vulkan_kquant_q8_1_dispatch() {
    use GgmlType::*;
    for ty in [Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K] {
        assert!(mellum_q8_1_input(true, ty));
        assert!(!mellum_q8_1_input(false, ty));
    }
    for ty in [Q4_0, Q4_1, Q5_0, Q5_1, IQ4NL] {
        assert!(!mellum_q8_1_input(true, ty));
        assert!(!mellum_q8_1_input(false, ty));
        assert_eq!(vk_q8_mode(true, ty), 0);
    }
    // Q2_K keeps per-16 sums (mode 1); Q4_K/Q5_K and non-MIN formats (Q8_0, Q3_K, Q6_K) share f16(sum32 * d) (mode 2).
    assert_eq!(vk_q8_mode(true, Q2K), 1);
    assert_eq!(vk_q8_mode(false, Q2K), 0);
    for ty in [Q8_0, Q3K, Q4K, Q5K, Q6K] {
        assert_eq!(vk_q8_mode(true, ty), 2);
        assert_eq!(vk_q8_mode(false, ty), 0);
    }
}

#[test]
fn mellum_vulkan_vendor_mmvq_dispatch() {
    use GgmlType::*;
    const NV: u32 = 0x10DE;
    const AMD: u32 = 0x1002;
    const INTEL: u32 = 0x8086;
    const ARM: u32 = 0x13B5;

    // Non-Mellum and ordinary Q4/Q5 never take this predicate.
    assert!(!vk_kquant_float_gemv(false, false, INTEL, true, Q2K, 2304, 1));
    assert!(!vk_kquant_float_gemv(true, false, INTEL, false, Q4_0, 896, 1));

    // No signed integer dot -> float fallback on every vendor.
    for v in [NV, AMD, INTEL, ARM] {
        for ty in [Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K] {
            assert!(vk_kquant_float_gemv(true, false, v, false, ty, 2304, 1));
            assert!(vk_kquant_float_gemv(true, false, v, false, ty, 2304, 4));
        }
    }

    // Width 2304, single token (t = 1) with dp4.
    assert!(!vk_kquant_float_gemv(true, true, NV, false, Q2K, 2304, 1));
    assert!(!vk_kquant_float_gemv(true, true, NV, false, Q3K, 2304, 1));
    assert!(vk_kquant_float_gemv(true, true, NV, false, Q4K, 2304, 1));
    assert!(vk_kquant_float_gemv(true, true, NV, false, Q5K, 2304, 1));
    assert!(vk_kquant_float_gemv(true, true, NV, false, Q6K, 2304, 1));
    assert!(vk_kquant_float_gemv(true, true, NV, false, Q8_0, 2304, 1));

    assert!(!vk_kquant_float_gemv(true, true, AMD, false, Q2K, 2304, 1));
    assert!(!vk_kquant_float_gemv(true, true, AMD, false, Q4K, 2304, 1));
    assert!(!vk_kquant_float_gemv(true, true, AMD, false, Q5K, 2304, 1));
    assert!(vk_kquant_float_gemv(true, true, AMD, false, Q6K, 2304, 1));
    assert!(vk_kquant_float_gemv(true, true, AMD, false, Q8_0, 2304, 1));

    for ty in [Q8_0, Q2K, Q3K, Q4K, Q5K, Q6K] {
        assert!(!vk_kquant_float_gemv(true, true, INTEL, false, ty, 2304, 1));
        assert!(vk_kquant_float_gemv(true, true, INTEL, false, ty, 896, 1));
        assert!(vk_kquant_float_gemv(true, true, INTEL, true, ty, 2304, 1));
    }

    // Batched (t > 1): MMVQ for all except non-Intel Q6_K and ARM.
    for ty in [Q8_0, Q2K, Q3K, Q4K, Q5K] {
        assert!(!vk_kquant_float_gemv(true, true, NV, false, ty, 2304, 2));
        assert!(!vk_kquant_float_gemv(true, true, AMD, false, ty, 2304, 2));
        assert!(!vk_kquant_float_gemv(true, true, INTEL, true, ty, 2304, 2));
    }
    assert!(vk_kquant_float_gemv(true, true, NV, false, Q6K, 2304, 2));
    assert!(vk_kquant_float_gemv(true, true, AMD, false, Q6K, 2304, 2));
    assert!(!vk_kquant_float_gemv(true, true, INTEL, false, Q6K, 2304, 2));
    assert!(vk_kquant_float_gemv(true, true, ARM, false, Q2K, 2304, 2));
}

#[test]
#[ignore = "requires a physical Vulkan device"]
fn mellum_vulkan_gemv_f_vec4_and_unaligned() -> anyhow::Result<()> {
    const ROWS: usize = 64;
    let mut max_error = 0.0f32;
    for (cols, nt, unaligned) in [
        (2304usize, 1usize, false),
        (2304, 4, false),
        (896, 1, false),
        (896, 4, false),
        (2304, 1, true),
        (896, 4, true),
    ] {
        let mut vk = Vk::new(0)?;
        vk.set_mellum_projections();
        let gpu = &vk as &dyn Backend;
        let x_off = usize::from(unaligned);
        let weights: Vec<f32> = (0..ROWS * cols).map(|i| ((i * 17 + cols) % 31) as f32 / 16.0 - 1.0).collect();
        let input: Vec<f32> = (0..x_off + nt * cols).map(|i| ((i * 13 + nt) % 29) as f32 / 16.0 - 0.875).collect();
        let w_buf = gpu.zeros::<f32>(weights.len())?;
        let x_buf = gpu.zeros::<f32>(input.len())?;
        let y_buf = gpu.zeros::<f32>(nt * ROWS)?;
        gpu.put(&weights, &w_buf, 0)?;
        gpu.put(&input, &x_buf, 0)?;
        let w = GpuTensor::new(GgmlType::F32, ROWS, cols, w_buf);
        gpu.gemvq(&w, x_buf.addr() + (4 * x_off) as u64, cols, 0, y_buf.addr(), ROWS, nt)?;
        let pipes: Vec<_> = vk.0.st().pipes.keys()
            .filter(|(name, _)| *name == "gemv_f")
            .cloned().collect();
        assert_eq!(pipes.len(), 1, "cols={cols} nt={nt} unaligned={unaligned}");
        let want_spec: &[u32] = if unaligned { &[nt as u32, 32] } else { &[nt as u32, 32, 1] };
        assert_eq!(&pipes[0].1[5..], want_spec, "cols={cols} nt={nt} unaligned={unaligned}");
        let actual = gpu.get::<f32>(&y_buf, 0, nt * ROWS)?;
        for t in 0..nt {
            let x = &input[x_off + t * cols..][..cols];
            for r in 0..ROWS {
                let wr = &weights[r * cols..][..cols];
                let expected = wr.iter().zip(x).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum::<f64>() as f32;
                let err = (actual[t * ROWS + r] - expected).abs();
                max_error = max_error.max(err);
                assert!(err <= 1e-4, "cols={cols} nt={nt} unaligned={unaligned} t={t} r={r}: {} vs {expected}", actual[t * ROWS + r]);
            }
        }
    }
    eprintln!("Mellum gemv_f vec4/unaligned: max dot error {max_error}");
    Ok(())
}

#[test]
#[ignore = "requires a physical Vulkan device"]
fn mellum_vulkan_q8_1_activation() -> anyhow::Result<()> {
    let mut vk = Vk::new(0)?;
    vk.set_mellum_projections();
    let gpu = &vk as &dyn Backend;
    for cols in [896usize, 2304] {
        let x: Vec<f32> = (0..2 * cols).map(|i| {
            let magnitude = 2.713_f32 + (i / 32 % 7) as f32 * 0.193;
            match i % 32 {
                0 => -magnitude,
                j => (j as f32 - 16.125) * magnitude / 19.0,
            }
        }).collect();
        let src = gpu.zeros::<f32>(x.len())?;
        gpu.put(&x, &src, 0)?;
        vk.quant_projection(GgmlType::Q8_0, src.addr(), cols, cols, 2)?;
        let codes = gpu.get::<u8>(&vk.1, 0, x.len())?;
        let scales = gpu.get::<f32>(&vk.1, x.len() / 4, x.len() / 32)?;
        for (i, v) in x.chunks_exact(32).enumerate() {
            let d = v[0].abs() / 127.0;
            assert_eq!(scales[i].to_bits(), half::f16::from_f32(d).to_f32().to_bits());
            let want: Vec<_> = v.iter().map(|&value| (value * (1.0 / d)).round() as i8 as u8).collect();
            assert_eq!(&codes[i * 32..][..32], want, "width {cols}, block {i}");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a physical Vulkan device"]
fn mellum_vulkan_rope_tables() -> anyhow::Result<()> {
    use crate::ops::RopeFreq;
    let vk = Vk::new(0)?;
    let gpu = &vk as &dyn Backend;
    let tables = [
        RopeFreq::neox(128, 500000.0),
        RopeFreq::yarn(128, 500000.0, 8192, 16.0, 32.0, 1.0, 1.2772589),
    ];
    let x: Vec<f32> = (0..3 * 2 * 128).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
    for table in &tables {
        let split: Vec<f32> = table.inv_freq.iter().flat_map(|&f| { let hi = f as f32; [hi, (f - hi as f64) as f32] }).collect();
        let df = gpu.zeros::<f32>(split.len())?;
        gpu.put(&split, &df, 0)?;
        for pos in [0usize, 1, 127, 1023, 1024, 8191, 8192, 32768, 131071] {
            let dx = gpu.zeros::<f32>(x.len())?;
            gpu.put(&x, &dx, 0)?;
            let step = gpu.zeros::<i32>(2)?;
            gpu.put(&[pos as i32, 0], &step, 0)?;
            gpu.rope_table(dx.addr(), 128, 6, 2, 128, step.addr(), df.addr(), table.gain)?;
            gpu.sync()?;
            let got = gpu.get::<f32>(&dx, 0, x.len())?;
            let mut want = x.clone();
            for (h, chunk) in want.chunks_exact_mut(128).enumerate() {
                table.apply(chunk, pos + h / 2);
            }
            let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(err < 2e-5, "gain={} pos={pos} max_err={err}", table.gain);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a physical Vulkan device"]
fn mellum_vulkan_router_parity() -> anyhow::Result<()> {
    let vk = Vk::new(0)?;
    let gpu = &vk as &dyn Backend;
    eprintln!("Vulkan fp64={}", vk.0.fp64);

    let expected_logits: [&[u32]; 2] = [
        &[
            0x40c4525a, 0xc07d4c86, 0x40241f89, 0xc08364e4, 0xbffacf77, 0xbf8da14d,
            0x3fca4fd4, 0xc0b31839, 0x405157e6, 0xbe87f914, 0xbf1c4c50, 0xc0d27a90,
            0x4092c01b, 0x3f8aae7f, 0x3f5b34cf, 0xc04dff43, 0xbf6d89ab,
        ],
        &[
            0xc030414e, 0x421d87a9, 0x41083fdc, 0xc181a4ae, 0x420acbf6, 0xc2825fcc,
            0x413611f7, 0x424309e1, 0xc26f66ee, 0x42795123, 0xc1836a46, 0x4238d9e1,
            0xc20c69d0, 0x3dbd7900, 0xc1c60aba, 0x42274cc5, 0xc1020620,
        ],
    ];
    // Hardware exp2 in expf_ vs AVX2 polynomial exp_nonpositive on CPU accounts for 1-5 ULP
    // (11 ULP near exp(-70) subnormals); ties and all--inf inputs must match bit-for-bit.
    let mut cases: Vec<(String, Vec<f32>, f32, u32, f32)> = Vec::new();
    for (idx, bits) in expected_logits.iter().enumerate() {
        let logits: Vec<f32> = bits.iter().map(|&b| f32::from_bits(b)).collect();
        let (ulp_tol, abs_tol) = if idx == 0 { (4, 1e-7) } else { (12, 1e-12) };
        cases.push((format!("pinned_{idx}_s0"), logits.clone(), 0.0, ulp_tol, abs_tol));
        cases.push((format!("pinned_{idx}_s0.7"), logits.clone(), 0.7, ulp_tol, abs_tol));
        cases.push((format!("pinned_{idx}_s1"), logits, 1.0, ulp_tol, abs_tol));
    }
    cases.push(("ties_64".into(), vec![0.0; 64], 0.0, 0, 0.0));
    let mut near_ties = vec![-10.0f32; 64];
    for i in 0..16 { near_ties[i * 4] = 1.0; }
    near_ties[12] = f32::from_bits(1.0f32.to_bits() + 1);
    near_ties[28] = f32::from_bits(1.0f32.to_bits() - 1);
    cases.push(("near_ties_64".into(), near_ties, 0.0, 0, 0.0));
    cases.push(("neg_inf_17".into(), vec![f32::NEG_INFINITY; 17], 0.0, 0, 0.0));

    let mut seed = 0x12345678u32;
    for r in 0..16 {
        let logits: Vec<f32> = (0..64).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 16) as i32 - 32768) as f32 / 1024.0
        }).collect();
        cases.push((format!("rand64_{r}"), logits, if r % 2 == 0 { 0.0 } else { 0.7 }, 6, 1e-7));
    }

    for (name, logits, scale, ulp_tol, abs_tol) in &cases {
        let n = logits.len();
        let k = 8usize;
        let cpu_route = crate::mellum::cpu::route_logits(logits.clone(), k, *scale);
        let cpu_ids: Vec<i32> = cpu_route.iter().map(|&(id, _)| id as i32).collect();
        let cpu_wts: Vec<f32> = cpu_route.iter().map(|&(_, w)| w).collect();

        let dp = gpu.zeros::<f32>(n)?;
        gpu.put(logits, &dp, 0)?;
        let dids = gpu.zeros::<i32>(k)?;
        let dwts = gpu.zeros::<f32>(k)?;
        gpu.router_topk_fp64(dp.addr(), n, k, *scale, dids.addr(), dwts.addr(), 1)?;

        let dtable = gpu.zeros::<i32>(n)?;
        gpu.put(&(0..n as i32).collect::<Vec<_>>(), &dtable, 0)?;
        let dids_dec = gpu.zeros::<i32>(k)?;
        let dwts_dec = gpu.zeros::<f32>(k)?;
        let dslots = gpu.zeros::<i32>(k)?;
        let dwh = gpu.zeros::<f32>(k)?;
        let dh = gpu.zeros::<f32>(16)?;
        let dstep = gpu.zeros::<i32>(2)?;
        gpu.moe_route_fp64(dp.addr(), n, k, *scale, dtable.addr(), dids_dec.addr(), dwts_dec.addr(), dslots.addr(), dwh.addr(), dh.addr(), 0, 16, 0, dstep.addr(), 1, 0, 0, 0)?;
        gpu.sync()?;

        let pf_ids = gpu.get::<i32>(&dids, 0, k)?;
        let pf_wts = gpu.get::<f32>(&dwts, 0, k)?;
        let dec_ids = gpu.get::<i32>(&dids_dec, 0, k)?;
        let dec_wts = gpu.get::<f32>(&dwts_dec, 0, k)?;

        assert_eq!(pf_ids, dec_ids, "{name}: prefill vs decode ids");
        assert_eq!(pf_wts.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), dec_wts.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), "{name}: prefill vs decode wts");
        assert_eq!(pf_ids, cpu_ids, "{name}: cpu vs gpu ids");
        let max_ulp = pf_wts.iter().zip(&cpu_wts).map(|(a, b)| a.to_bits().abs_diff(b.to_bits())).max().unwrap_or(0);
        let max_abs = pf_wts.iter().zip(&cpu_wts).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        eprintln!("ALIGNED {name}: id_ok=true max_ulp={max_ulp} max_abs={max_abs:.3e}");
        if max_ulp > *ulp_tol {
            for (i, ((id, g), c)) in pf_ids.iter().zip(&pf_wts).zip(&cpu_wts).enumerate() {
                eprintln!("  [{i}] id={id} gpu={g:.9} ({:#010x}) cpu={c:.9} ({:#010x}) ulp={}", g.to_bits(), c.to_bits(), g.to_bits().abs_diff(c.to_bits()));
            }
        }
        assert!(max_ulp <= *ulp_tol && max_abs <= *abs_tol, "{name}: max_ulp={max_ulp} (tol {ulp_tol}), max_abs={max_abs:.3e} (tol {abs_tol:.3e})");
    }
    Ok(())
}

#[test]
fn mellum_vulkan_batch_q8_1_reuse_contract() {
    const SCRATCH: u64 = 0x1_0000_0000;
    const SRC_A: u64 = 0x2_0000_0000;
    const SRC_B: u64 = 0x2_0010_0000;
    let mut state = BatchQ8_1State::default();

    // Outside batch: never records and never hits.
    let k1 = BatchQ8_1Key::new(SRC_A, 2304, 1, 2304, BATCH_XQ_FMT_Q8_1);
    state.record(false, false, false, SCRATCH, k1);
    assert_eq!(state, BatchQ8_1State::default());
    assert!(!state.is_hit(false, false, false, SCRATCH, k1));

    // Inside batch: same key hits, and single-row stride normalizes (0 == 2304).
    state.record(true, false, false, SCRATCH, k1);
    assert!(state.is_hit(true, false, false, SCRATCH, k1));
    assert!(state.is_hit(true, false, false, SCRATCH, BatchQ8_1Key::new(SRC_A, 0, 1, 2304, BATCH_XQ_FMT_Q8_1)));
    assert!(state.is_hit(true, false, false, SCRATCH, BatchQ8_1Key::new(SRC_A, 4608, 1, 2304, BATCH_XQ_FMT_Q8_1)));

    // Different-key misses: source, input rows, cols, format, scratch address.
    assert!(!state.is_hit(true, false, false, SCRATCH, BatchQ8_1Key::new(SRC_B, 2304, 1, 2304, BATCH_XQ_FMT_Q8_1)));
    assert!(!state.is_hit(true, false, false, SCRATCH, BatchQ8_1Key::new(SRC_A, 2304, 2, 2304, BATCH_XQ_FMT_Q8_1)));
    assert!(!state.is_hit(true, false, false, SCRATCH, BatchQ8_1Key::new(SRC_A, 2304, 1, 2560, BATCH_XQ_FMT_Q8_1)));
    assert!(!state.is_hit(true, false, false, SCRATCH, BatchQ8_1Key::new(SRC_A, 2304, 1, 2304, 0)));
    assert!(!state.is_hit(true, false, false, SCRATCH + 4096, k1));

    // Logical token vs expert rows: gate/up (k=8, xg=8 -> input_rows=1) must miss against down (k=8, xg=1 -> input_rows=8).
    let k_expert_down = BatchQ8_1Key::new(SRC_A, 2304, 8, 2304, BATCH_XQ_FMT_Q8_1);
    assert!(!state.is_hit(true, false, false, SCRATCH, k_expert_down));

    // Graph recording and shared Vulkan handles conservatively disable reuse.
    assert!(!state.is_hit(true, true, false, SCRATCH, k1));
    assert!(!state.is_hit(true, false, true, SCRATCH, k1));
    let mut rec_state = BatchQ8_1State::default();
    rec_state.record(true, true, false, SCRATCH, k1);
    assert_eq!(rec_state, BatchQ8_1State::default());
    rec_state.record(true, false, true, SCRATCH, k1);
    assert_eq!(rec_state, BatchQ8_1State::default());

    // Multi-row effective stride discriminates packed vs strided layouts.
    let k_packed = BatchQ8_1Key::new(SRC_A, 2304, 4, 2304, BATCH_XQ_FMT_Q8_1);
    let k_strided = BatchQ8_1Key::new(SRC_A, 4608, 4, 2304, BATCH_XQ_FMT_Q8_1);
    state.record(true, false, false, SCRATCH, k_strided);
    assert!(state.is_hit(true, false, false, SCRATCH, k_strided));
    assert!(!state.is_hit(true, false, false, SCRATCH, k_packed));
    assert_eq!(k_strided.src_bytes(), ((3 * 4608 + 2304) * 4) as u64);

    // Output-overlap invalidation: disjoint writes preserve state; source or scratch overlaps clear it.
    state.invalidate_if_overlaps(SRC_A - 4096, 4096);
    assert!(state.is_hit(true, false, false, SCRATCH, k_strided));
    state.invalidate_if_overlaps(SRC_A + k_strided.src_bytes(), 4096);
    assert!(state.is_hit(true, false, false, SCRATCH, k_strided));
    state.invalidate_if_overlaps(SCRATCH + XQ as u64, 4096);
    assert!(state.is_hit(true, false, false, SCRATCH, k_strided));

    // Overlapping last row of strided source clears state.
    state.invalidate_if_overlaps(SRC_A + k_strided.src_bytes() - 4, 64);
    assert_eq!(state, BatchQ8_1State::default());

    // Overlapping scratch clears state.
    state.record(true, false, false, SCRATCH, k1);
    state.invalidate_if_overlaps(SCRATCH + (XQ as u64) - 16, 32);
    assert_eq!(state, BatchQ8_1State::default());

    // Batch exit / error clears state.
    state.record(true, false, false, SCRATCH, k1);
    state.clear();
    assert!(!state.is_hit(true, false, false, SCRATCH, k1));
}

#[test]
#[ignore = "requires a physical Vulkan device"]
fn mellum_vulkan_batch_q8_1_reuse_and_invalidation() -> anyhow::Result<()> {
    const COLS: usize = 2304;
    const COLS2: usize = 2560;
    const ROWS: usize = 32;
    const TOP_K: usize = 8;

    let make_q2k = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let blocks = cols / 256;
        let row_bytes = blocks * GgmlType::Q2K.block_bytes();
        let mut out = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks {
                let blk = &mut out[r * row_bytes + b * 84..][..84];
                for s in 0..16 { blk[s] = (((r + b + s + seed) % 7 + 1) | (((r + b * 3 + s + seed) % 5 + 1) << 4)) as u8; }
                for q in 0..64 { blk[16 + q] = ((r * 13 + b * 7 + q * 5 + seed) & 0xFF) as u8; }
                let d = half::f16::from_f32((1 + (r + b + seed) % 5) as f32 / 64.0).to_bits().to_le_bytes();
                let dm = half::f16::from_f32((1 + (r * 3 + b + seed) % 4) as f32 / 128.0).to_bits().to_le_bytes();
                blk[80..82].copy_from_slice(&d);
                blk[82..84].copy_from_slice(&dm);
            }
        }
        out
    };
    let make_q3k = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let blocks = cols / 256;
        let row_bytes = blocks * GgmlType::Q3K.block_bytes();
        let mut out = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks {
                let blk = &mut out[r * row_bytes + b * 110..][..110];
                for i in 0..32 { blk[i] = ((r * 11 + b * 5 + i + seed) & 0xFF) as u8; }
                for i in 0..64 { blk[32 + i] = ((r * 7 + b * 13 + i * 3 + seed) & 0xFF) as u8; }
                for i in 0..12 { blk[96 + i] = ((r * 3 + b + i * 9 + seed) & 0xFF) as u8; }
                let d = half::f16::from_f32((1 + (r + b * 2 + seed) % 5) as f32 / 64.0).to_bits().to_le_bytes();
                blk[108..110].copy_from_slice(&d);
            }
        }
        out
    };
    let make_q4_0 = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
        let blocks = cols / 32;
        let row_bytes = blocks * GgmlType::Q4_0.block_bytes();
        let mut out = vec![0u8; rows * row_bytes];
        for r in 0..rows {
            for b in 0..blocks {
                let blk = &mut out[r * row_bytes + b * 18..][..18];
                let d = half::f16::from_f32((1 + (r + b + seed) % 5) as f32 / 64.0).to_bits().to_le_bytes();
                blk[0..2].copy_from_slice(&d);
                for j in 0..16 { blk[2 + j] = (((j + b + r + seed) & 15) | (((j * 3 + seed) & 15) << 4)) as u8; }
            }
        }
        out
    };
    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };

    let mut vk = Vk::new(0)?;
    vk.set_mellum_projections();
    if vk.mellum_q8_float_gemv(GgmlType::Q2K, COLS, 1) || vk.mellum_q8_float_gemv(GgmlType::Q3K, COLS, 1) {
        eprintln!("SKIP: Vulkan device uses float fallback for Mellum Q2K/Q3K at cols={COLS}");
        return Ok(());
    }
    let gpu = &vk as &dyn Backend;
    let q8_count = || vk.0.st().quant_q8_1_dispatches;

    let upload_tensor = |ty: GgmlType, rows: usize, cols: usize, raw: &[u8]| -> anyhow::Result<GpuTensor> {
        let b = gpu.zeros::<u8>(raw.len())?;
        gpu.put(raw, &b, 0)?;
        Ok(GpuTensor::new(ty, rows, cols, b))
    };
    let w_q = upload_tensor(GgmlType::Q2K, ROWS, COLS, &make_q2k(ROWS, COLS, 1))?;
    let w_k = upload_tensor(GgmlType::Q2K, ROWS, COLS, &make_q2k(ROWS, COLS, 2))?;
    let w_v = upload_tensor(GgmlType::Q3K, ROWS, COLS, &make_q3k(ROWS, COLS, 3))?;
    let w_cols2 = upload_tensor(GgmlType::Q2K, ROWS, COLS2, &make_q2k(ROWS, COLS2, 4))?;
    let w_q4_0 = upload_tensor(GgmlType::Q4_0, ROWS, COLS, &make_q4_0(ROWS, COLS, 5))?;
    let f32_w_data: Vec<f32> = (0..ROWS * COLS).map(|i| ((i * 17 + 3) % 31) as f32 / 32.0 - 0.5).collect();
    let f32_w_buf = gpu.zeros::<f32>(f32_w_data.len())?;
    gpu.put(&f32_w_data, &f32_w_buf, 0)?;
    let w_f32 = GpuTensor::new(GgmlType::F32, ROWS, COLS, f32_w_buf);

    let x_data: Vec<f32> = (0..TOP_K * COLS2).map(|i| ((i * 13 + 5) % 29) as f32 / 16.0 - 0.875).collect();
    let x2_data: Vec<f32> = (0..2 * COLS).map(|i| ((i * 19 + 11) % 31) as f32 / 16.0 - 0.9375).collect();
    let delta_data: Vec<f32> = (0..COLS).map(|i| ((i * 7 + 1) % 17) as f32 / 32.0 - 0.25).collect();
    let x_buf = gpu.zeros::<f32>(x_data.len())?;
    let x2_buf = gpu.zeros::<f32>(x2_data.len())?;
    let x_mut = gpu.zeros::<f32>(COLS)?;
    let delta_buf = gpu.zeros::<f32>(COLS)?;
    gpu.put(&x_data, &x_buf, 0)?;
    gpu.put(&x2_data, &x2_buf, 0)?;
    gpu.put(&delta_data, &delta_buf, 0)?;

    let (yq_ref, yk_ref, yv_ref, yf_ref) = (gpu.zeros::<f32>(2 * ROWS)?, gpu.zeros::<f32>(2 * ROWS)?, gpu.zeros::<f32>(2 * ROWS)?, gpu.zeros::<f32>(2 * ROWS)?);
    let (yq_got, yk_got, yv_got, yf_got) = (gpu.zeros::<f32>(2 * ROWS)?, gpu.zeros::<f32>(2 * ROWS)?, gpu.zeros::<f32>(2 * ROWS)?, gpu.zeros::<f32>(2 * ROWS)?);

    // 1. Same-key Q/K/V reuse inside batch: mv2(Q, K) + mv(V) runs quant_xq(Q8_1) once and matches unbatched bits.
    let c0 = q8_count();
    gpu.gemvq2(&w_q, &w_k, x_buf.addr(), COLS, 0, yq_ref.addr(), yk_ref.addr(), 1)?;
    gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_ref.addr(), ROWS, 1)?;
    assert_eq!(q8_count() - c0, 2, "unbatched Q/K/V must quantize twice");
    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq2(&w_q, &w_k, x_buf.addr(), COLS, 0, yq_got.addr(), yk_got.addr(), 1)?;
        gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert_eq!(q8_count() - c0, 1, "batched immutable Q/K/V must quantize once");
    assert_eq!(bits(&gpu.get::<f32>(&yq_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yq_ref, 0, ROWS)?));
    assert_eq!(bits(&gpu.get::<f32>(&yk_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yk_ref, 0, ROWS)?));
    assert_eq!(bits(&gpu.get::<f32>(&yv_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yv_ref, 0, ROWS)?));

    // 2. Mixed float (gemv_f) + Q8_1 consumers in the same batch keep reuse intact.
    gpu.gemvq(&w_f32, x_buf.addr(), COLS, 0, yf_ref.addr(), ROWS, 1)?;
    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
        gpu.gemvq(&w_f32, x_buf.addr(), COLS, 0, yf_got.addr(), ROWS, 1)?;
        gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert_eq!(q8_count() - c0, 1, "intervening float gemv_f with disjoint output must preserve Q8_1 reuse");
    assert_eq!(bits(&gpu.get::<f32>(&yq_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yq_ref, 0, ROWS)?));
    assert_eq!(bits(&gpu.get::<f32>(&yf_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yf_ref, 0, ROWS)?));
    assert_eq!(bits(&gpu.get::<f32>(&yv_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yv_ref, 0, ROWS)?));

    // 3. Different-key misses: source address, effective stride (nt=2), input_rows, cols, and format (generic Q4_0).
    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
        gpu.gemvq(&w_v, x2_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert_eq!(q8_count() - c0, 2, "different source address must miss");

    gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_ref.addr(), ROWS, 2)?;
    gpu.gemvq(&w_v, x_buf.addr(), 2 * COLS, 0, yv_ref.addr(), ROWS, 2)?;
    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 2)?;
        gpu.gemvq(&w_v, x_buf.addr(), 2 * COLS, 0, yv_got.addr(), ROWS, 2)
    })?;
    assert_eq!(q8_count() - c0, 2, "different effective stride for nt=2 must miss");
    assert_eq!(bits(&gpu.get::<f32>(&yq_got, 0, 2 * ROWS)?), bits(&gpu.get::<f32>(&yq_ref, 0, 2 * ROWS)?));
    assert_eq!(bits(&gpu.get::<f32>(&yv_got, 0, 2 * ROWS)?), bits(&gpu.get::<f32>(&yv_ref, 0, 2 * ROWS)?));

    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
        gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 2)
    })?;
    assert_eq!(q8_count() - c0, 2, "different input_rows must miss");

    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
        gpu.gemvq(&w_cols2, x_buf.addr(), COLS2, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert_eq!(q8_count() - c0, 2, "different cols must miss");

    let xq_generic = gpu.zeros::<u8>(COLS * 9 / 8)?;
    gpu.quant_xq(x_buf.addr(), COLS, COLS, 1, xq_generic.addr())?;
    gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_ref.addr(), ROWS, 1)?;
    gpu.gemvq(&w_q4_0, x_buf.addr(), COLS, xq_generic.addr(), yk_ref.addr(), ROWS, 1)?;
    gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_ref.addr(), ROWS, 1)?;
    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
        gpu.quant_xq(x_buf.addr(), COLS, COLS, 1, xq_generic.addr())?;
        gpu.gemvq(&w_q4_0, x_buf.addr(), COLS, xq_generic.addr(), yk_got.addr(), ROWS, 1)?;
        gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert_eq!(q8_count() - c0, 2, "generic quant_xq format write must invalidate Q8_1 scratch");
    assert_eq!(bits(&gpu.get::<f32>(&yq_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yq_ref, 0, ROWS)?));
    assert_eq!(bits(&gpu.get::<f32>(&yk_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yk_ref, 0, ROWS)?));
    assert_eq!(bits(&gpu.get::<f32>(&yv_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yv_ref, 0, ROWS)?));

    // 4. Batch error and nested batch clean up/restore batch flag and reuse state.
    let c0 = q8_count();
    let err = gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
        anyhow::bail!("injected batch error")
    });
    assert!(err.is_err());
    assert!(!vk.0.st().batch && vk.0.st().batch_q8_1 == BatchQ8_1State::default());
    assert_eq!(q8_count() - c0, 1);
    gpu.batch(&mut || gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1))?;
    assert_eq!(q8_count() - c0, 2, "subsequent batch must not reuse state from failed batch");

    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
        gpu.batch(&mut || {
            gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
        })?;
        assert!(vk.0.st().batch && vk.0.st().batch_q8_1 == BatchQ8_1State::default());
        gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert!(!vk.0.st().batch && vk.0.st().batch_q8_1 == BatchQ8_1State::default());
    assert_eq!(q8_count() - c0, 3, "nested batch entry and exit must clear reuse state");

    // 5. Source overwrite (non-GEMV op and in-place GEMV output) and scratch overwrite invalidate reuse.
    gpu.put(&x_data[..COLS], &x_mut, 0)?;
    gpu.add(x_mut.addr(), delta_buf.addr(), COLS)?;
    gpu.gemvq(&w_v, x_mut.addr(), COLS, 0, yv_ref.addr(), ROWS, 1)?;
    gpu.put(&x_data[..COLS], &x_mut, 0)?;
    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_mut.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
        gpu.add(x_mut.addr(), delta_buf.addr(), COLS)?;
        gpu.gemvq(&w_v, x_mut.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert_eq!(q8_count() - c0, 2, "intervening source mutation must invalidate Q8_1 reuse");
    assert_eq!(bits(&gpu.get::<f32>(&yv_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yv_ref, 0, ROWS)?));

    // In-place GEMV output aliasing source x_mut.
    gpu.put(&x_data[..COLS], &x_mut, 0)?;
    gpu.gemvq(&w_q, x_mut.addr(), COLS, 0, x_mut.addr(), ROWS, 1)?;
    gpu.gemvq(&w_v, x_mut.addr(), COLS, 0, yv_ref.addr(), ROWS, 1)?;
    gpu.put(&x_data[..COLS], &x_mut, 0)?;
    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_mut.addr(), COLS, 0, x_mut.addr(), ROWS, 1)?;
        gpu.gemvq(&w_v, x_mut.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert_eq!(q8_count() - c0, 2, "GEMV output overlapping source must invalidate Q8_1 reuse");
    assert_eq!(bits(&gpu.get::<f32>(&yv_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yv_ref, 0, ROWS)?));

    // Float GEMV output overwriting private Vk.1 scratch.
    gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_ref.addr(), ROWS, 1)?;
    let c0 = q8_count();
    gpu.batch(&mut || {
        vk.quant_projection(GgmlType::Q2K, x_buf.addr(), COLS, COLS, 1)?;
        gpu.gemvq(&w_f32, x_buf.addr(), COLS, 0, vk.1.addr(), ROWS, 1)?;
        gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert_eq!(q8_count() - c0, 2, "write overlapping Vk.1 scratch must invalidate Q8_1 reuse");
    assert_eq!(bits(&gpu.get::<f32>(&yv_got, 0, ROWS)?), bits(&gpu.get::<f32>(&yv_ref, 0, ROWS)?));

    // 6. Routed MoE gate/up reuse vs logical token count vs expert rows.
    let stride_q2k = (ROWS * (COLS / 256) * GgmlType::Q2K.block_bytes()).next_multiple_of(32);
    let stride_q3k = (ROWS * (COLS / 256) * GgmlType::Q3K.block_bytes()).next_multiple_of(32);
    let mut mg_raw = vec![0u8; TOP_K * stride_q2k];
    let mut mu_raw = vec![0u8; TOP_K * stride_q3k];
    for e in 0..TOP_K {
        let g = make_q2k(ROWS, COLS, 10 + e);
        let u = make_q3k(ROWS, COLS, 20 + e);
        mg_raw[e * stride_q2k..][..g.len()].copy_from_slice(&g);
        mu_raw[e * stride_q3k..][..u.len()].copy_from_slice(&u);
    }
    let mg_buf = gpu.zeros::<u8>(mg_raw.len())?;
    let mu_buf = gpu.zeros::<u8>(mu_raw.len())?;
    let ids_buf = gpu.zeros::<i32>(TOP_K)?;
    gpu.put(&mg_raw, &mg_buf, 0)?;
    gpu.put(&mu_raw, &mu_buf, 0)?;
    gpu.put(&(0..TOP_K as i32).collect::<Vec<_>>(), &ids_buf, 0)?;
    let (ye_g_ref, ye_u_ref, ye_d_ref) = (gpu.zeros::<f32>(TOP_K * ROWS)?, gpu.zeros::<f32>(TOP_K * ROWS)?, gpu.zeros::<f32>(TOP_K * ROWS)?);
    let (ye_g_got, ye_u_got, ye_d_got) = (gpu.zeros::<f32>(TOP_K * ROWS)?, gpu.zeros::<f32>(TOP_K * ROWS)?, gpu.zeros::<f32>(TOP_K * ROWS)?);

    gpu.moe_gemv(GgmlType::Q2K, ROWS, COLS, mg_buf.addr(), stride_q2k, ids_buf.addr(), TOP_K, x_buf.addr(), COLS, TOP_K, ye_g_ref.addr(), None, 0)?;
    gpu.moe_gemv(GgmlType::Q3K, ROWS, COLS, mu_buf.addr(), stride_q3k, ids_buf.addr(), TOP_K, x_buf.addr(), COLS, TOP_K, ye_u_ref.addr(), None, 0)?;
    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.moe_gemv(GgmlType::Q2K, ROWS, COLS, mg_buf.addr(), stride_q2k, ids_buf.addr(), TOP_K, x_buf.addr(), COLS, TOP_K, ye_g_got.addr(), None, 0)?;
        gpu.moe_gemv(GgmlType::Q3K, ROWS, COLS, mu_buf.addr(), stride_q3k, ids_buf.addr(), TOP_K, x_buf.addr(), COLS, TOP_K, ye_u_got.addr(), None, 0)
    })?;
    assert_eq!(q8_count() - c0, 1, "batched routed gate/up (input_rows=1) must quantize once");
    assert_eq!(bits(&gpu.get::<f32>(&ye_g_got, 0, TOP_K * ROWS)?), bits(&gpu.get::<f32>(&ye_g_ref, 0, TOP_K * ROWS)?));
    assert_eq!(bits(&gpu.get::<f32>(&ye_u_got, 0, TOP_K * ROWS)?), bits(&gpu.get::<f32>(&ye_u_ref, 0, TOP_K * ROWS)?));

    // Gate (k=8, xg=8 -> input_rows=1, tokens=1) followed by down-style (k=8, xg=1 -> input_rows=8, tokens=1): MUST miss!
    vk.moe_gemv_nm(GgmlType::Q3K, ROWS, COLS, mu_buf.addr(), stride_q3k, ids_buf.addr(), TOP_K, x_buf.addr(), COLS, 1, ye_d_ref.addr(), None, 0, 1, false)?;
    let c0 = q8_count();
    gpu.batch(&mut || {
        vk.moe_gemv_nm(GgmlType::Q2K, ROWS, COLS, mg_buf.addr(), stride_q2k, ids_buf.addr(), TOP_K, x_buf.addr(), COLS, TOP_K, ye_g_got.addr(), None, 0, 1, false)?;
        vk.moe_gemv_nm(GgmlType::Q3K, ROWS, COLS, mu_buf.addr(), stride_q3k, ids_buf.addr(), TOP_K, x_buf.addr(), COLS, 1, ye_d_got.addr(), None, 0, 1, false)
    })?;
    assert_eq!(q8_count() - c0, 2, "expert-row input (input_rows=8, tokens=1) must not reuse token-row Q8_1 (input_rows=1, tokens=1)");
    assert_eq!(bits(&gpu.get::<f32>(&ye_d_got, 0, TOP_K * ROWS)?), bits(&gpu.get::<f32>(&ye_d_ref, 0, TOP_K * ROWS)?));

    // 7. Graph recording and shared Vulkan handles conservatively disable reuse.
    if std::env::var_os("STRATA_NO_GRAPH").is_none() {
        let c0 = q8_count();
        gpu.graph(0x644_0001, &mut || {
            gpu.batch(&mut || {
                gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
                gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
            })
        })?;
        assert_eq!(q8_count() - c0, 2, "graph recording must disable batch Q8_1 reuse");
        gpu.graph_clear()?;
    }
    let _shared = gpu.share()?;
    let c0 = q8_count();
    gpu.batch(&mut || {
        gpu.gemvq(&w_q, x_buf.addr(), COLS, 0, yq_got.addr(), ROWS, 1)?;
        gpu.gemvq(&w_v, x_buf.addr(), COLS, 0, yv_got.addr(), ROWS, 1)
    })?;
    assert_eq!(q8_count() - c0, 2, "shared Vulkan handles must disable batch Q8_1 reuse");
    Ok(())
}

/// Whether a `quant_xq` dispatch targets the backend-private shared `Vk.1` scratch buffer (`pc[8..16]`).
fn quant_xq_writes_scratch(name: &str, pc: &[u8], scratch_addr: u64) -> bool {
    name == "quant_xq"
        && pc.len() >= 16
        && u64::from_le_bytes(pc[8..16].try_into().unwrap()) == scratch_addr
}

#[test]
fn quant_xq_scratch_target_matches_only_shared_scratch() {
    const SCRATCH: u64 = 0x1234_5678_9abc_def0;
    const OTHER: u64 = 0x0fed_cba9_8765_4321;
    let mut pc_scratch = [0u8; 24];
    pc_scratch[8..16].copy_from_slice(&SCRATCH.to_le_bytes());
    let mut pc_other = [0u8; 24];
    pc_other[8..16].copy_from_slice(&OTHER.to_le_bytes());
    assert!(quant_xq_writes_scratch("quant_xq", &pc_scratch, SCRATCH));
    assert!(!quant_xq_writes_scratch("quant_xq", &pc_other, SCRATCH));
    assert!(!quant_xq_writes_scratch("quant_xq", &pc_scratch[..12], SCRATCH));
    assert!(!quant_xq_writes_scratch("swiglu_q", &pc_scratch, SCRATCH));
    assert!(!quant_xq_writes_scratch("gemv_q", &pc_scratch, SCRATCH));
    assert!(!quant_xq_writes_scratch("gemv_f", &pc_scratch, SCRATCH));
}

#[test]
#[ignore = "requires a physical Vulkan device"]
fn mellum_vulkan_q8_1_sum32_cache_mode_reuse() -> anyhow::Result<()> {
    use crate::backend::SAME_X;
    let mut vk = match Vk::new(0) {
        Ok(v) => v,
        Err(e) if format!("{e}") == "Vulkan init" => return Ok(()),
        Err(e) => return Err(e),
    };
    if !(vk.0.coop_i8 != 0 || vk.0.dp4) {
        return Ok(());
    }
    vk.set_mellum_projections();
    let gpu: &dyn Backend = &vk;

    const ROWS: usize = 64;
    const COLS: usize = 256;
    const NT: usize = 128;

    let make_tensor = |ty: GgmlType, seed: u8| -> anyhow::Result<GpuTensor> {
        let bb = ty.block_bytes();
        let nb = COLS / ty.block_elems();
        let mut raw = vec![0u8; ROWS * nb * bb];
        for (idx, chunk) in raw.chunks_exact_mut(bb).enumerate() {
            let s = seed.wrapping_add((idx * 17) as u8);
            match ty {
                GgmlType::Q8_0 => {
                    chunk[..2].copy_from_slice(&half::f16::from_f32(0.05).to_le_bytes());
                    for (j, b) in chunk[2..].iter_mut().enumerate() {
                        *b = ((s as usize + j * 13) % 127) as u8;
                    }
                }
                GgmlType::Q2K => {
                    chunk[80..82].copy_from_slice(&half::f16::from_f32(0.08).to_le_bytes());
                    chunk[82..84].copy_from_slice(&half::f16::from_f32(0.03).to_le_bytes());
                    for (j, b) in chunk[..80].iter_mut().enumerate() {
                        *b = if j < 16 { 0x32 } else { s.wrapping_add((j * 29) as u8) };
                    }
                }
                GgmlType::Q3K => {
                    for (j, b) in chunk[..108].iter_mut().enumerate() {
                        *b = if j >= 96 { 0x25 } else { s.wrapping_add((j * 31) as u8) };
                    }
                    chunk[108..110].copy_from_slice(&half::f16::from_f32(0.06).to_le_bytes());
                }
                GgmlType::Q4K | GgmlType::Q5K => {
                    chunk[..2].copy_from_slice(&half::f16::from_f32(0.07).to_le_bytes());
                    chunk[2..4].copy_from_slice(&half::f16::from_f32(0.04).to_le_bytes());
                    for (j, b) in chunk[4..].iter_mut().enumerate() {
                        *b = if j < 12 { 0x15 } else { s.wrapping_add((j * 19) as u8) };
                    }
                }
                GgmlType::Q6K => {
                    for (j, b) in chunk[..208].iter_mut().enumerate() {
                        *b = if j >= 192 { 0x05 } else { s.wrapping_add((j * 23) as u8) };
                    }
                    chunk[208..210].copy_from_slice(&half::f16::from_f32(0.05).to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        let buf = gpu.zeros::<u8>(raw.len())?;
        gpu.put(&raw, &buf, 0)?;
        Ok(GpuTensor::new(ty, ROWS, COLS, buf))
    };

    let w_q4k = make_tensor(GgmlType::Q4K, 1)?;
    let w_q5k = make_tensor(GgmlType::Q5K, 2)?;
    let w_q6k = make_tensor(GgmlType::Q6K, 3)?;
    let w_q3k = make_tensor(GgmlType::Q3K, 4)?;
    let w_q80 = make_tensor(GgmlType::Q8_0, 5)?;
    let w_q2k = make_tensor(GgmlType::Q2K, 6)?;

    let x_data: Vec<f32> = (0..NT * COLS).map(|i| (((i * 37) % 199) as f32 - 99.0) * 0.015).collect();
    let x_buf = gpu.zeros::<f32>(x_data.len())?;
    gpu.put(&x_data, &x_buf, 0)?;
    let y_a = gpu.zeros::<f32>(NT * ROWS)?;
    let y_b = gpu.zeros::<f32>(NT * ROWS)?;
    let y_ref = gpu.zeros::<f32>(NT * ROWS)?;

    let q8_row_bytes = NT * (COLS + COLS / 8 + COLS / 4);
    let xq_mode1 = gpu.zeros::<u8>(q8_row_bytes)?;
    let xq_mode2 = gpu.zeros::<u8>(q8_row_bytes)?;
    vk.run("quant_q8", &[vk.0.llama, 1, 0], [NT, 1, 1], &[&x_buf.addr(), &xq_mode1.addr(), &(COLS as u32), &(COLS as u32)])?;
    vk.run("quant_q8", &[vk.0.llama, 1, 1], [NT, 1, 1], &[&x_buf.addr(), &xq_mode2.addr(), &(COLS as u32), &(COLS as u32)])?;

    let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits).collect::<Vec<_>>();
    let counts = || {
        let st = vk.0.st();
        (st.quant_q8_dispatches, st.gemm_q8_cache_hits, st.gemm_f_fallbacks)
    };

    // 1. Compatible mixed-format SAME_X reuse (unbatched and batched): Q4_K + {Q5_K, Q6_K, Q3_K, Q8_0}.
    for (name, w2) in [("Q5_K", &w_q5k), ("Q6_K", &w_q6k), ("Q3_K", &w_q3k), ("Q8_0", &w_q80)] {
        gpu.gemm_dense(w2, NT, x_buf.addr(), COLS, y_ref.addr(), ROWS, 0)?;
        let ref_bits = bits(gpu.get::<f32>(&y_ref, 0, NT * ROWS)?);

        vk.q8_mutex(NT, COLS).lock().unwrap().1 = None;
        let (q0, h0, f0) = counts();
        gpu.gemm_dense(&w_q4k, NT, x_buf.addr(), COLS, y_a.addr(), ROWS, 0)?;
        gpu.gemm_dense(w2, NT, x_buf.addr(), COLS, y_b.addr(), ROWS, SAME_X)?;
        let (q1, h1, f1) = counts();
        assert_eq!((q1 - q0, h1 - h0, f1 - f0), (1, 1, 0), "Q4_K+{name} unbatched must reuse mode 2 cache");
        assert_eq!(bits(gpu.get::<f32>(&y_b, 0, NT * ROWS)?), ref_bits, "Q4_K+{name} unbatched must be bit-exact");

        // Inside Vk::batch: pre-quantize with Q4_K, then SAME_X consume with w2 without F16 fallback.
        vk.q8_mutex(NT, COLS).lock().unwrap().1 = None;
        let (q0, h0, f0) = counts();
        gpu.prequant_gemm_x(&w_q4k, NT, x_buf.addr(), COLS)?;
        gpu.batch(&mut || {
            gpu.gemm_dense(&w_q4k, NT, x_buf.addr(), COLS, y_a.addr(), ROWS, SAME_X)?;
            gpu.gemm_dense(w2, NT, x_buf.addr(), COLS, y_b.addr(), ROWS, SAME_X)
        })?;
        let (q1, h1, f1) = counts();
        assert_eq!((q1 - q0, h1 - h0, f1 - f0), (1, 2, 0), "Q4_K+{name} batched must have 0 F16 fallback");
        assert_eq!(bits(gpu.get::<f32>(&y_b, 0, NT * ROWS)?), ref_bits, "Q4_K+{name} batched must be bit-exact");

        // Verify non-MIN formats produce identical output bits with mode 1 (per-16) vs mode 2 (SUM32) q8 buffers.
        if !matches!(w2.ty, GgmlType::Q5K) {
            let kernel = if vk.0.coop_i8 == 32 { "gemmi" } else if vk.0.coop_i8 == 16 { "gemmi_16" } else if vk.0.mm { "gemmi_mm" } else { "gemmi_dp" };
            let spec = vk.wspec(w2.ty);
            let grid = [ROWS.div_ceil(64), NT.div_ceil(128), 1];
            let nk = (COLS / 64) as u32;
            let y1 = gpu.zeros::<f32>(NT * ROWS)?;
            let y2 = gpu.zeros::<f32>(NT * ROWS)?;
            vk.run(kernel, &spec, grid, &[&0u64, &w2.ptr, &xq_mode1.addr(), &0u64, &y1.addr(), &(NT as u32), &(ROWS as u32), &(ROWS as u32), &nk, &0i32, &1.0f32])?;
            vk.run(kernel, &spec, grid, &[&0u64, &w2.ptr, &xq_mode2.addr(), &0u64, &y2.addr(), &(NT as u32), &(ROWS as u32), &(ROWS as u32), &nk, &0i32, &1.0f32])?;
            assert_eq!(bits(gpu.get::<f32>(&y1, 0, NT * ROWS)?), bits(gpu.get::<f32>(&y2, 0, NT * ROWS)?), "{name}: mode 1 vs mode 2 must be bit-exact");
        }
    }

    // 2. Q4_K + Q2_K isolation: incompatible xsum layout MUST miss and never reuse SUM32 for Q2_K.
    gpu.gemm_dense(&w_q2k, NT, x_buf.addr(), COLS, y_ref.addr(), ROWS, 0)?;
    let q2k_ref = bits(gpu.get::<f32>(&y_ref, 0, NT * ROWS)?);

    vk.q8_mutex(NT, COLS).lock().unwrap().1 = None;
    let (q0, h0, f0) = counts();
    gpu.gemm_dense(&w_q4k, NT, x_buf.addr(), COLS, y_a.addr(), ROWS, 0)?;
    gpu.gemm_dense(&w_q2k, NT, x_buf.addr(), COLS, y_b.addr(), ROWS, SAME_X)?;
    let (q1, h1, f1) = counts();
    assert_eq!((q1 - q0, h1 - h0, f1 - f0), (2, 0, 0), "Q4_K+Q2_K must re-quantize (cache isolation)");
    assert_eq!(bits(gpu.get::<f32>(&y_b, 0, NT * ROWS)?), q2k_ref, "Q2_K must keep exact per-16 sums");

    // Inside Vk::batch, Q4_K (mode 2) cached followed by Q2_K (mode 1) must NOT reuse mode 2 buffer.
    vk.q8_mutex(NT, COLS).lock().unwrap().1 = None;
    let (q0, h0, f0) = counts();
    gpu.prequant_gemm_x(&w_q4k, NT, x_buf.addr(), COLS)?;
    gpu.batch(&mut || {
        gpu.gemm_dense(&w_q4k, NT, x_buf.addr(), COLS, y_a.addr(), ROWS, SAME_X)?;
        gpu.gemm_dense(&w_q2k, NT, x_buf.addr(), COLS, y_b.addr(), ROWS, SAME_X)
    })?;
    let (q1, h1, f1) = counts();
    assert_eq!((q1 - q0, h1 - h0, f1 - f0), (1, 1, 1), "Q2_K in batch after Q4_K must miss and fall back rather than reuse SUM32");

    // 3. Non-Mellum handle keeps mode 0 (Generic) for every type.
    let vk_non = Vk::new(0)?;
    for ty in [GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0] {
        assert_eq!(vk_q8_mode(vk_non.6, ty), 0);
    }
    Ok(())
}
