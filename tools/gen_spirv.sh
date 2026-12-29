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
for n in attn_merge dspark_mix_norm hc_mix_q hc_up_mix_q hc_write_norm ink_attn_verify_1p ink_attn_verify_merge ink_clip ink_conv_clip_kv ink_mix_norm_q kv_store norm_gate qsa_pool quant_q8 quant_xq rms_norm rope_neox situ_q vit_rope; do
    "$glslc" --target-env=vulkan1.3 -O -DNO_FP64 -o "$out/${n}_nofp64.spv" "$n.comp"
done
