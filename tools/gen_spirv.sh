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
for n in attn_merge ink_clip kv_store norm_gate qsa_pool quant_q8 quant_xq rms_norm rope_neox situ_q vit_rope; do
    "$glslc" --target-env=vulkan1.3 -O -DNO_FP64 -o "$out/${n}_nofp64.spv" "$n.comp"
done

# Kernels built again with -DNO_FP16 for devices without shaderFloat16.
# ink_clip, kv_store, and rms_norm also use double, so build them with -DNO_FP64 too.
for n in attn_decode attn_decode_llama attn_prefill_dp attn_prefill_llama attn_prefill_tile attn_sel dequant gemm_f_dp gemm_f_mm gemv_f ink_attn ink_attn_prefill ink_clip kv_store moe_gemv_f rms_norm; do
    extra=""
    case "$n" in ink_clip|kv_store|rms_norm) extra="-DNO_FP64" ;; esac
    glslc --target-env=vulkan1.3 -O -DNO_FP16 $extra -o "$out/${n}_nofp16.spv" "$n.comp"
done
