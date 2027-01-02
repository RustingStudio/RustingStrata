#!/bin/sh
# Compile every Vulkan kernel (src/vulkan/shaders/*.comp) to SPIR-V. Usage: tools/gen_spirv.sh [absolute out dir]
# (default src/vulkan/spv, which is committed; tests/backend.rs checks that it is up to date).
# Set GLSLC to override the compiler binary (verified with Vulkan SDK 1.4.370.0 / Shaderc v2026.5-rc1, SPIRV-Tools v2026.5).
set -e
glslc=${GLSLC:-glslc}
cd "$(dirname "$0")/../src/vulkan/shaders"
out=${1:-../spv}
mkdir -p "$out"
for f in *.comp; do "$glslc" --target-env=vulkan1.3 -O -o "$out/${f%.comp}.spv" "$f"; done
# The kernels that use `double` again without it (`-DNO_FP64`, see common.glsl), for devices without shaderFloat64.
for n in attn_merge dspark_mix_norm hc_mix_q hc_up_mix_q hc_write_norm ink_attn_verify_1p ink_attn_verify_merge ink_clip ink_clip_paged ink_conv_clip_kv ink_mix_norm_q kv_store norm_gate qsa_pool quant_q8 quant_xq rms_norm rms_norm_rope_pairs rope_neox situ_q vit_rope; do
    "$glslc" --target-env=vulkan1.3 -O -DNO_FP64 -o "$out/${n}_nofp64.spv" "$n.comp"
done

# Kernels built again with -DNO_FP16 for devices without shaderFloat16.
# Kernels that also use double are built with -DNO_FP64 as well.
for n in attn_decode attn_decode_llama attn_prefill_dp attn_prefill_gather attn_prefill_llama attn_prefill_tile attn_prefill_tile_dot attn_sel dequant dspark_attn dspark_markov gemm_f_dp gemm_f_mm gemm_f_r2 gemmi_dp gemmi_mm gemmi_r2 gemv_f gemv_q hc_up_mix_q ink_attn ink_attn_paged ink_attn_prefill ink_attn_prefill_paged ink_attn_prefill_tile ink_attn_verify ink_attn_verify_1p ink_clip ink_clip_paged ink_conv_clip_kv kv_store moe_down_combine moe_gemv_f moe_gemv_iq8 moe_gemv_q moe_gemv_q8 rms_norm; do
    extra=""
    case "$n" in hc_up_mix_q|ink_attn_verify_1p|ink_clip|ink_clip_paged|ink_conv_clip_kv|kv_store|rms_norm) extra="-DNO_FP64" ;; esac
    "$glslc" --target-env=vulkan1.3 -O -DNO_FP16 $extra -o "$out/${n}_nofp16.spv" "$n.comp"
done
"$glslc" --target-env=vulkan1.3 -O -DF16_ACC -o "$out/gemm_f_mm_f16.spv" gemm_f_mm.comp
"$glslc" --target-env=vulkan1.3 -O -DSOFT -o "$out/quant_f8_soft.spv" quant_f8.comp
