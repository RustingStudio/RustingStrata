# Intel Arc (Vulkan)

Tested: Arc A770 16 GB (DG2, 512 EUs), Mesa 26.2.5 (also the system Mesa), Qwen3-class MoE `Qwen4-35B-A3B` (IQ2_S / IQ2_XXS /
IQ3_XXS experts, Q4_K / Q6_K / Q8_0 dense, every expert in VRAM), `--backend vulkan`, `--gpu`.

| | Before the Arc port | Now |
|---|---|---|
| Prefill (1024 tokens) | 31 tok/s | ~880 tok/s |
| Decode | 9 tok/s | ~39 tok/s |
| Decode after 4096 / 8192 tokens of context | 24.6 tok/s | ~36 tok/s |
| Prefill after 16k / 64k / 128k of context | | 884 / 463 / 275 tok/s |
| Decode at 128k of context (f16 KV, 4 GB for weights and state besides the experts) | | 33.4 tok/s |
| Decode with `--mtp 1` (separate head file) | | +10 % on sampled text, +29 % on repetitive text |

llama.cpp (Vulkan, same GPU and model): decode 30-34 tok/s, prefill about 400 tok/s (an earlier measurement from a server, not repeated). KL divergence of this engine against llama.cpp on 3 x 512
tokens: 0.024-0.030 (repeated runs 0.0244, 0.0265, 0.0297, each +- 0.002; `FAST_SUM` on or off gives the same within
that noise), same top token in about 92 % of positions. The sample is small, so treat the figure as a sanity check.

## What differs from the other Vulkan devices

- No `shaderFloat64`: the kernels that use `double` have `_nofp64` variants (`tools/gen_spirv.sh` builds both).
  The runtime picks them.
- `gemmi_mm` / `gemm_f_mm`: llama.cpp-style tiled GEMMs (512 invocations, 4x4 per invocation, subgroup 8). Their summation
  order equals `gemmi_dp` / `gemm_f_dp`, so results are the same.
- Subgroup sizes: the GEMMs use the smallest (8), the deltanet 16 (a SIMD32 kernel spills), `rms_norm` etc. 32.
- `gemm_f_xmx`: the f16 GEMM (the MoE expert matrices of IQ2_S / IQ2_XXS / IQ3_XXS and the other float-path types) runs on the XMX
  matrix units through `VK_KHR_cooperative_matrix` (8 x 8 x 16 f16, f32 accumulate, subgroup size 8). It takes `gemm_f_mm`'s
  push constants and tile lists, splits each position tile of up to 128 into four workgroups of 32 positions (an expert tile holds
  about 40) and 64 weight rows, dequantizes the weights with `deq8` into SLM as f16 and sums 16 products per matrix operation in
  hardware, so the bits differ slightly from `gemm_f_mm`'s fma order (KL divergence against llama.cpp unchanged:
  0.027 vs 0.024-0.030). Prefill 462 -> 692 tok/s. `STRATA_VK_XMX=0` runs the old kernel. Accumulators are 8 GRFs each, so more than
  2 x 2 per subgroup spill. The Intel accumulator layout is: component e of lane l = C[row e][column l].
- `gemmi_xmx`: the int8 GEMM (`gemmi_mm`'s k-quant dense matrices) on the XMX units (8 x 8 x 32 s8 -> s32, subgroup size 8). Same 512
  invocations, 128 position x 64 row tile and q8 activations as `gemmi_mm`; each 8 positions x 16 rows take one subgroup, the exact
  int32 sum of every scale block comes from the matrix unit and is scaled in the same order as `gemmi_mm` (`scale_add`). Q6_K, Q8_0 and
  Q3_K give the same bits as `gemmi_mm`; the types with a min (Q4_K, Q5_K, Q2_K) differ in the last bit of ~9 % of the outputs, as
  `gemmi_mm` and `gemmi_dp` already do on Intel. A one-per-16 scale type runs the 32-deep operation on the weights twice, masked.
  Prefill 692 -> 808 tok/s on top of `gemm_f_xmx` (462 before both). `STRATA_VK_XMX_I8=0` runs `gemmi_mm`.
- Decode attention: `STRATA_VK_GQA1` is on by default (the one-head-per-workgroup `attn_decode` at every position). Above 2048
  positions the engine otherwise switches to the GQA-shared kernel, which costs a constant ~12 ms per token on Arc (decode at
  4096 / 8192 tokens of context: 24.6 tok/s vs 36.3 with the one-head kernel; 38.3 at 1024). Accuracy is the same within noise
  (KL divergence against llama.cpp at 4096 context 0.0209 +- 0.0009 vs 0.0201 +- 0.0007).
- `attn_prefill_xmx`: prefill attention on the XMX units (8 x 8 x 16 f16 cooperative matrix), for f16 KV caches and head_dim >= 128. One
  workgroup (4 HD invocations, subgroup size 8) takes 32 (query, head) rows of one KV head and walks the keys in tiles of 32: `S = Q K^T`
  on the matrix units into shared memory, the online softmax one row per subgroup with native `subgroupMax` / `subgroupAdd`, `O += P V`
  on the matrix units with the accumulators in registers. K and V are read as 16-byte vectors (reading them half by half was 2x slower).
  Close to `attn_prefill_tile`, not the same bits (f16 Q and P): KL divergence against llama.cpp unchanged at 4096 context (0.0213). Prefill at
  16K of context 773 -> 884 tok/s. `STRATA_VK_NO_XMX_ATTN=1` runs `attn_prefill_tile`. Other KV types and turbo caches use the old kernel.
- Small float GEMVs (`gemv_f`: the router, the shared-expert gate, alpha / beta, ...): below 4096 rows one subgroup took a row (256 rows of
  32 invocations for the router), so the matrix used a few percent of the GPU's threads. 4 subgroups now share a row (every 4th super-block,
  the partial sums added in order through shared memory; `STRATA_VK_GF_SPLIT` 1 / 2 / 4 / 8, 4 on Intel). The sum order differs from
  the single subgroup's, the decode-path KL divergence against llama.cpp is unchanged (0.0254 vs 0.0249). Decode 26.73 -> 25.97 ms per token
  (alternating A/B, 4 pairs; 8 was 0.13 ms better but its KL divergence was within noise of worse).
- Two-token MoE steps (the MTP verify): `moe_gemv_q` takes the one-slot kernel (`max_dup` 2); the deduplicating variant it used before costs
  registers and two barriers per workgroup to save a weight read in one call of five. MTP 1 decode 47.8 -> 51.6 tok/s on repeating text.
- `warp_sum` uses the native `subgroupAdd` (spec constant `FAST_SUM`): on Intel every `subgroupShuffleXor` compiles to an
  indirect register read (~12 instructions per half subgroup), and a CUDA-order butterfly is five of them at the end of
  every GEMV row. The float sum order then differs from CUDA's by a few ulp (decode +4%). Other vendors keep the butterfly.
- The MoE down projection and combine run as two dispatches (`fuse_down` off): the fused kernel was slower here.
- The hyper-connection read norms and quantizes in one dispatch (`rms_norm_streams_xq`).

## Environment flags

| Flag | Default on Intel | |
|---|---|---|
| `STRATA_VK_FAST_SUM` | 1 | native `subgroupAdd` in `warp_sum`; 0 = CUDA butterfly order |
| `STRATA_VK_MM` / `STRATA_VK_MM_SG` | 1 / 8 | llama.cpp-style GEMMs and their subgroup size |
| `STRATA_VK_XMX_I8` | 1 | `gemmi_xmx` (needs the 8x8x32 int8 shape); 0 = `gemmi_mm` |
| `STRATA_VK_XMX` | 1 | `gemm_f_xmx` on the XMX units (Intel, 8x8x16 cooperative matrix); 0 = `gemm_f_mm` |
| `STRATA_VK_FUSE_DOWN` | 0 | fused MoE down + combine |
| `STRATA_VK_NORM_STREAMS` / `STRATA_VK_NORM_XQ` | 1 / 1 | hyper-connection norm in one dispatch / with quantization |
| `STRATA_VK_GEMV_WGS` | 128 | row splitting of short GEMVs |
| `STRATA_VK_DELTA_SG` / `STRATA_VK_DELTA_NC` | 16 / 2 | deltanet subgroup size / chunks (1, 4 and 8 were slower) |
| `STRATA_VK_SPV_DIR` | - | directory of `<kernel>.spv` that replace the built-in ones (kernel development) |

Profiling: `STRATA_NO_GRAPH=1 STRATA_VK_PROF=1` prints per-kernel times; `STRATA_VK_TRACE=file` writes every dispatch
of each flush (label, microseconds, gap before it, host wall clock per flush); `STRATA_VK_HOSTTIME=1` prints the time
the host waited for the GPU and worked between flushes; `STRATA_VK_STATS=1` prints the compiler statistics (instructions,
SENDs, spills) of every pipeline. `INTEL_DEBUG=cs MESA_SHADER_CACHE_DISABLE=true` dumps the ISA (over 100 MB).

Cost of a kernel class (measurement tool): `STRATA_VK_ABL=<kernel>[:<ggml type id>]` issues every matching dispatch twice,
with `STRATA_VK_ABL_SKIP=1` it leaves them out (output is garbage, so use a fixed-length bench). The change of the
"waiting for the GPU" time (`STRATA_VK_HOSTTIME=1`) is the real wall-clock cost of that class; the per-kernel times of
`STRATA_VK_PROF` overstate it (each dispatch carries ~7 us of timestamp overhead and overlaps are not counted).
Prefer the skip: doubling under-reports small matrices that stay in the 16 MB L2 (Q8_0: +0.7 ms doubled, -3.0 ms skipped).
Arc A770, Qwen3-MoE 35B/3B, 27.4 ms per token, skipped class -> time saved: `moe_gemv_q` 4.7 ms, Q4_K `gemv_q` 3.5 ms,
Q6_K `gemv_q` (output projection) 3.1 ms, Q8_0 `gemv_q` 3.0 ms, `deltanet` 1.8 ms, `gemv_f` 1.1 ms (together 17.2 ms);
doubled: `attn_decode` and `rms_norm` +0.0 ms at short context.

## Measured limits (do not retry)

Decode on this GPU is a chain of ~1550 small dependent dispatches per token (about 2.5 us dispatch + barrier each, 1.5 ms
in total) reading ~1.9 GB, at a third to a half of the memory bandwidth. Measured and not worth it: other row splits and
workgroup sizes of `gemv_q` (128 / 256 / 512 lanes), more rows per subgroup, the llama.cpp Q4_K layout, 16-byte header
loads, loop unrolling, shared-memory x, shuffle-free Q6_K loads, prefetching the next weights into L2 (slower), a fused
hyper-connection mix + quantization (slower), MTP draft heads (slower), n-gram speculation (no gain on non-repeating text;
70 tok/s on a repeating prompt).
With a row of 2048 columns even llama.cpp's own Q4_K shader reaches only ~236 GB/s on this GPU (295 GB/s with 14336 columns).

Known limit: `moe_mailbox_round_trip` (CPU expert mailbox) cannot work on Arc.
