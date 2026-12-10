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

## Environment flags

| Flag | |
|---|---|
| `STRATA_VK_NO_FP64=1` | run the `_nofp64` kernels on a device that has FP64 (to test them) |
| `STRATA_VK_MM=0/1` | `gemmi_mm` / `gemm_f_mm` off / on (on by default on Intel) |

Profiling: `STRATA_NO_GRAPH=1 STRATA_VK_PROF=1` prints per-kernel times; `STRATA_VK_TRACE=file` writes every dispatch
of each flush (label, microseconds, gap before it, host wall clock per flush); `STRATA_VK_HOSTTIME=1` prints the time
the host waited for the GPU and worked between flushes; `STRATA_VK_STATS=1` prints the compiler statistics of every pipeline.

Cost of a kernel class (measurement tool): `STRATA_VK_ABL=<kernel>[:<ggml type id>]` issues every matching dispatch twice,
with `STRATA_VK_ABL_SKIP=1` it leaves them out (output is garbage, so use a fixed-length bench). The change of the
"waiting for the GPU" time (`STRATA_VK_HOSTTIME=1`) is the real wall-clock cost of that class; the per-kernel times of
`STRATA_VK_PROF` overstate it (each dispatch carries ~7 us of timestamp overhead and overlaps are not counted).
Arc A770, 27.4 ms per token: Q4_K `gemv_q` 3.5-4.4 ms, `moe_gemv_q` (all types) 4.7 ms, Q8_0 `gemv_q` >= 0.7 ms.
