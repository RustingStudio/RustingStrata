# Intel Arc (Vulkan)

Tested on an Arc A770 16 GB (DG2), Mesa 26.2.5, with `Qwen4-35B-A3B` (IQ2_S / IQ2_XXS / IQ3_XXS experts, Q4_K / Q6_K / Q8_0
dense), `--backend vulkan`, `--gpu`. NVIDIA and AMD were not run with this change; the shaders they use keep their
arithmetic (see the PR text).

| | Before | With this change |
|---|---|---|
| Prefill (1024 tokens) | 31 tok/s | ~460 tok/s |
| Decode | 9 tok/s | ~39 tok/s with `STRATA_VK_FAST_SUM=1` |

## What differs on Intel

Native subgroup sums change floating-point reduction order. Enable them with `STRATA_VK_FAST_SUM=1` on Intel. The default and `--llama-numerics` keep the original order.

- No `shaderFloat64`: the kernels that use `double` have `_nofp64` variants (float-float RoPE angles, plain division for
  the quantizer reciprocals). `tools/gen_spirv.sh` builds both; the runtime picks them when the device has no FP64.
- `gemmi_mm` / `gemm_f_mm`: llama.cpp-style tiled GEMMs (subgroup 8, no cooperative matrices). Their summation order equals
  `gemmi_dp` / `gemm_f_dp`.
- deltanet runs at subgroup size 16 with 2 chunks per lane (SIMD32 spills registers); `gemv_q` splits short matrices over
  several subgroups.
- `gemm_f_xmx` (opt-in, `STRATA_VK_XMX=1`): the f16 GEMM (the MoE expert matrices of the float-path types) runs on the XMX matrix
  units through `VK_KHR_cooperative_matrix` (8 x 8 x 16 f16, f32 accumulate, subgroup size 8). It takes `gemm_f_mm`'s push
  constants and tile lists. The hardware sums 16 products per operation, so the bits differ from `gemm_f_mm`'s fma order;
  it is therefore off by default and never used with `--llama-numerics`.
- `gemmi_xmx` (opt-in, `STRATA_VK_XMX_I8=1`, independent of `STRATA_VK_XMX`): the int8 GEMM (`gemmi_mm`'s k-quant dense matrices) on the XMX units
  (8 x 8 x 32 s8 -> s32, subgroup size 8). Same 512 invocations, 128 position x 64 row tile and q8 activations as `gemmi_mm`; the exact
  int32 sum of every scale block comes from the matrix unit and is scaled in the same order as `gemmi_mm`. Q6_K, Q8_0 and Q3_K give the
  same bits as `gemmi_mm`; the types with a min (Q4_K, Q5_K, Q2_K) differ in the last bit of ~9 % of the outputs.
- `attn_prefill_xmx` (with `STRATA_VK_XMX=1`): prefill attention on the XMX units (8 x 8 x 16 f16 cooperative matrix) for f16 KV caches and
  head_dim >= 128: `S = Q K^T` and `O += P V` on the matrix units, the online softmax one row per subgroup. Close to `attn_prefill_tile`, not
  the same bits (f16 Q and P). `STRATA_VK_NO_XMX_ATTN=1` runs `attn_prefill_tile`. Other KV types, turbo caches and `--llama-numerics` use
  the old kernels.

## Environment flags

| Flag | |
|---|---|
| `STRATA_VK_NO_FP64=1` | run the `_nofp64` kernels on a device that has FP64 (to test them) |
| `STRATA_VK_MM=0/1` | `gemmi_mm` / `gemm_f_mm` off / on (on by default on Intel) |
| `STRATA_VK_XMX=1` | `gemm_f_xmx` on the XMX units (opt-in; Intel, 8x8x16 cooperative matrix) |
| `STRATA_VK_XMX_I8=1` | `gemmi_xmx` on the XMX units (opt-in; needs the 8x8x32 int8 shape; never with `--llama-numerics`) |

Profiling: `STRATA_NO_GRAPH=1 STRATA_VK_PROF=1` prints per-kernel times; `STRATA_VK_TRACE=file` writes every dispatch
of each flush (label, microseconds, gap before it, host wall clock per flush); `STRATA_VK_HOSTTIME=1` prints the time
the host waited for the GPU and worked between flushes; `STRATA_VK_STATS=1` prints the compiler statistics of every pipeline.
