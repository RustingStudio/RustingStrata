# Supported GPUs

Find your card in the first table. "Tested" means a person ran RustingStrata on that card. "Compiles" means the
source builds for that architecture but nobody has run it there.

AMD notes are in the [AMD section](#amd-gpus) below. The experimental HIP backend, brought up on an RX 9070 XT, is in [HIP.md](HIP.md).

## Tested

| GPU | Arch | Backend | Status | Tested by | Notes |
| --- | --- | --- | --- | --- | --- |
| NVIDIA RTX 5050 Laptop 8 GB | Blackwell, sm_120 | CUDA | Runs | [algabis](https://github.com/RustingStudio/RustingStrata/issues/638) | Windows 11, driver 610.71, NVRTC 13.5. Tested Qwen3.6-35B-A3B UD-Q4_K_M through 128K on 1.8.9. |
| NVIDIA RTX 3060 12 GB | Ampere, sm_86 | CUDA | Reference, full test suite passes | maintainer | Int8 tensor-core GEMM. |
| NVIDIA RTX 3060 12 GB | Ampere, sm_86 | Vulkan | Full test suite passes | maintainer | Prefill is slower than CUDA. |
| NVIDIA Tesla V100-SXM2 32 GB | Volta, sm_70 | CUDA | Runs, parity measured | TheBrutalX | Needs the CUDA 12.x NVRTC (CUDA 13 dropped sm_70). See [results/v100-results.md](results/v100-results.md). |
| NVIDIA Tesla V100-SXM2 32 GB | Volta, sm_70 | Vulkan | Runs, parity measured | TheBrutalX | No cooperative matrices. Run the kernel tests with `STRATA_VK_F16_TRUNC=1` on this driver. |
| AMD Radeon VII (Vega 20) | GCN5, wave64 | Vulkan | Runs | masanork (PR #5) | RADV Mesa 26.0.8. See the [AMD section](#amd-gpus). |
| AMD Radeon RX 9070 XT | RDNA 4 | Vulkan | Runs, known issues | user reports | Linux (RADV) and Windows (AMD driver). See the [AMD section](#amd-gpus) for the issues and what to send. |
| NVIDIA Turing card | Turing, sm_75 | CUDA | Runs | x-Pepsy (PR #6) | The GPU model was not recorded in the PR. |
| NVIDIA GeForce GTX 1660 SUPER 6 GB | Turing, sm_75 (TU116, no tensor cores) | CUDA | Runs | PedroRossi | MTP pays here but is off unless asked (`mtp 0 (default)`). With 1.8.8 (stock clocks, 125 W cap, `--ctx 32768 --kv q8`), `--mtp 1` decodes 15 to 16% faster: 51.2 to 59.6 tok/s on Qwen4-35B-A3B UD-IQ2_XXS, 42.1 to 48.4 on UD-Q2_K_XL and 61.4 to 70.9 on Qwen3.6-35B-A3B UD-Q2_K_XL. More drafts add 1% at best, and `--mtp 3` is 3% slower than none on Qwen4 UD-Q2_K_XL. With 1.8.2, `--mtp 4` was 13% slower than none on Qwen3.6 after a 28K prompt. |
| NVIDIA GeForce GTX 1660 SUPER 6 GB | Turing, sm_75 (TU116) | Vulkan | Runs | PedroRossi | No cooperative matrices. |
| NVIDIA GeForce GTX 1650 Max-Q 4 GB | Turing, sm_75 (TU117, no tensor cores) | CUDA | Runs, parity measured | keylimesoda | |
| NVIDIA A100-SXM4 80 GB | Ampere, sm_80 | CUDA | Full test suite passes | yugt | See [datacenter-nvidia-results.md](results/datacenter-nvidia-results.md). |
| NVIDIA A100-SXM4 80 GB | Ampere, sm_80 | Vulkan | Full test suite passes with `--test-threads=1`; default parallel runs can hang in `vkDestroyDevice` on this driver ([details](results/datacenter-nvidia-results.md#vulkan-parallel-tests-can-hang-in-vkdestroydevice-on-this-driver)) | yugt | |
| NVIDIA A30 24 GB | Ampere, sm_80 | CUDA | Full test suite passes | yugt | |
| NVIDIA A30 24 GB | Ampere, sm_80 | Vulkan | Full test suite passes with `--test-threads=1`; default parallel runs can hang in `vkDestroyDevice` on this driver ([details](results/datacenter-nvidia-results.md#vulkan-parallel-tests-can-hang-in-vkdestroydevice-on-this-driver)) | yugt | |
| NVIDIA L40S 48 GB | Ada, sm_89 | CUDA | Full test suite passes | yugt | |
| NVIDIA L40S 48 GB | Ada, sm_89 | Vulkan | Full test suite passes | yugt | |
| NVIDIA H100 NVL 94 GB, H100 80 GB | Hopper, sm_90 | CUDA | Full test suite passes | yugt | |
| NVIDIA H100 NVL 94 GB, H100 80 GB | Hopper, sm_90 | Vulkan | Full test suite passes | yugt | |
| NVIDIA Tesla P40 24 GB | Pascal, sm_61 (GP102) | CUDA | Runs, parity measured | szliyang | `MMA_FMA` on CUDA cores (Pascal has no `mma`) with the `__dp4a` prefill GEMM. Driver 550.120, NVRTC 12.4 (CUDA 13 dropped Pascal). See the [P40 section](#tesla-p40-24-gb). |

The tested Ampere, Ada and Hopper cards have cooperative matrices (f16 and int8) on Vulkan.

## Measured speed

`rustingstrata bench` on `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`. Compare numbers only within one row. More tables are in
[BENCHMARKS.md](BENCHMARKS.md).

| GPU | Backend | Prefill, pp 4096 (tok/s) | Decode (tok/s) | Calibrated in a later job: decode (tok/s) | Same job, `--mtp 0` |
| --- | --- | --- | --- | --- | --- |
| RTX 3060 12 GB | CUDA | ~1570 | ~108 | | |
| Tesla V100-SXM2 32 GB | CUDA | pp 512: 836 | 116 | | |
| Tesla V100-SXM2 32 GB | Vulkan | ~1400 | ~110 | | |
| A100-SXM4 80 GB | CUDA | 6203 | 174 | 280 with MTP 1 | 174 |
| A100-SXM4 80 GB | Vulkan | 5589 | 132 | 234 with MTP 2 | 118 |
| A30 24 GB | CUDA | 3544 | 132 | 193 with MTP 1 | 132 |
| A30 24 GB | Vulkan | 3326 | 104 | 162 with MTP 2 | 108 |
| L40S 48 GB | CUDA | 9030 | 213 | 407 with MTP 2 | 214 |
| L40S 48 GB | Vulkan | 8571 | 185 | 317 with MTP 2 | 197 |
| H100 NVL 94 GB | CUDA | 9131 | 246 | 498 with MTP 2 (H100 80 GB) | 265 |
| H100 NVL 94 GB | Vulkan | 6428 | 192 | 363 with MTP 2 (H100 80 GB) | 216 |
| Tesla P40 24 GB | CUDA | 857 | 36.0 | 52.5 with MTP 1 (v1.8.3) | 35.7 (v1.8.3) |

- RTX 3060: MTP on, all but ~1% of expert reads hit the GPU cache.
- V100 CUDA: the bring-up run.
- A100 CUDA: MTP off, whole model in VRAM.

### GTX 1660 SUPER 6 GB

`bench --prompt-file` on real text (prose and code), pp 4096 / 16384, GPU clocks locked at 1200 MHz. CUDA: MTP off,
`--ctx 32768`, 2,494 of 10,240 experts resident, driver 550.163.01, NVRTC 12.4.

| Backend | Path | Prefill | Decode |
| --- | --- | --- | --- |
| CUDA | `MMA_FMA` (default) | 214 / 162 tok/s | 50.0 / 44.2 tok/s |
| CUDA | `m16n8k8` | 103 / 88 tok/s | 50.0 / 44.2 tok/s |
| Vulkan | `_dp` kernels | 274 / 188 tok/s | 38.0 / 33.6 tok/s |

### GTX 1650 Max-Q 4 GB

`Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, `--ctx 131072 --kv q4 --mtp 0`, real code+docs prompt, CUDA. 35 W TDP, 29 of
10,240 experts resident, driver 620.70.06, NVRTC 13.4.

| Path | Prefill, pp 4096 / 16384 / 32768 |
| --- | --- |
| `MMA_FMA` with `__dp4a` int8 GEMM (default) | 420.1 / 332.7 / 254.9 tok/s |
| f16 `MMA_FMA` | 191.5 / 149.1 / 115.4 tok/s |
| `m16n8k8` | 113.1 / 95.7 tok/s |

Decode: 17.9 / 17.4 / 16.3 tok/s.

### Tesla P40 24 GB

`MMA_FMA` (CUDA-core FMA; Pascal has no `mma`) with the native `__dp4a` prefill GEMM, FP32 `mma16816` prefill attention
(Pascal `fma.rn.f16x2` throughput is 1/64 FP32), and 48 KB of shared memory a block (32-query / 16-key padded
`head_dim` 256 prefill tile at 64 threads; register-copy K/V decode). Driver 550.120, NVRTC 12.4 (CUDA 13 dropped
Pascal), Xeon E5-2690 v2, CUDA graphs on, measured at v1.8.4 (`--pp 512,4096 --tg 128 --reps 1`):

| Model | Prefill, pp 512 / 4096 (tok/s) | Decode (tok/s) | Notes |
| --- | --- | --- | --- |
| `Qwen3-4B-Instruct-2507-Q4_K_M` | 1183.1 / 630.0 | 37.1 / 34.1 | Perplexity 9.7214; 32-token greedy matches CPU |
| `Qwen3.5-4B-Q4_K_M` (`head_dim` 256) | 1337.2 / 914.4 | 36.1 / 35.2 | Perplexity 8.4947; 32-token greedy matches CPU |
| `Qwen3.5-4B-Q4_K_M --kv turbo3` | 1263.3 / 785.4 | 35.5 / 33.6 | `head_dim` 256 fits 48 KB (`kv_turbo` 4/4 passed) |
| `Qwen3.6-35B-A3B-UD-Q2_K_XL` | 999.7 / 857.4 | 37.2 / 36.0 | All 10,240 experts resident (`--mtp 0`) |

QSA tile-skip windowing (`su[32]`) and `--kv turbo*` on `head_dim` 256 fit inside 48 KB (`49,152 B`) with the `32×16`
tile. The diagnostic `--llama-numerics` prefill path uses the full `64×32` tile and exceeds 48 KB at `head_dim` 256
(`73,024 B` required vs `49,152 B` limit), failing explicitly with a `--chunk 0` hint.

## Compiles, not run

| GPU class | Arch | Backend | What is checked |
| --- | --- | --- | --- |
| Turing | sm_75 | CUDA | `cargo test` compiles the whole source with NVRTC for sm_75, with and without `MMA_FMA`. |
| Volta | sm_70 | CUDA | Same with an NVRTC 12.x. Skipped on CUDA 13. |
| Pascal | sm_61 | CUDA | `nvrtc_compiles_full_source_for_sm61` with an NVRTC 12.x (`MMA_FMA`, f16 and kv_q8). Skipped on CUDA 13. |

## AMD GPUs

An AMD card runs on Vulkan or on HIP. Without `--backend`, a machine without CUDA opens Vulkan.

| Backend | Flags | Needs |
|---|---|---|
| Vulkan | `--gpu --backend vulkan` | Vulkan 1.3 driver, subgroup size 32 or a fixed subgroup size 64 |
| HIP (experimental) | `--gpu --backend hip` | ROCm and an RDNA card. See [HIP.md](HIP.md). |

On an integrated GPU (Strix Halo), HIP with `STRATA_MAP_EXPERTS=1` prefills about 25% faster and Vulkan decodes faster (44 against 39 tok/s on Qwen4) but locks the experts in RAM, which HIP does not. See [Integrated GPUs](HIP.md#integrated-gpus).

Vulkan on AMD is known from user reports only: RX 9070 XT on Linux with RADV, and on Windows with AMD's driver. The
wave64 path was tested on Radeon VII (Vega 20) with RADV Mesa 26.0.8. Expect problems. Tested cards are in the table
above. The README benchmarks are from an NVIDIA RTX 3060.

`--chunk 0` prefills token by token. It is slower, and agrees more closely with the CPU reference at near ties.

### What the driver offers

`STRATA_VERBOSE=1` prints one line with what the driver has:

```
vulkan: AMD Radeon RX 9070 XT (radv Mesa 26.2.5), device-coherent memory yes, cooperative matrix f16 yes int8 yes (16x16x16), conditional rendering yes
```

- If `device-coherent memory` is `no` and some experts run on the CPU, try
  `STRATA_VK_EXPLICIT_HANDOFF=1` on a discrete GPU. Compare decode speed and
  worker stalls with and without `STRATA_VK_HOST_MAILBOX=1` on the same prompt.
- `cooperative matrix` speeds up prefill. On RADV, `int8 yes (16x16x16)` is normal on RDNA4 and `int8 no` on RDNA2 and older.
- `conditional rendering`: with `no`, a slow CPU expert worker is an error.

Current builds add `int8 dot product` and `maxComputeSharedMemorySize` to the line.

### Known issues

| Symptom | What to do |
|---|---|
| Slow decode with experts on the CPU, and hundreds of `worker stalls` at the end of the run | Look for the `no VK_AMD_device_coherent_memory` warning at start. A few stalls on a busy CPU are normal. |
| The GPU resets during a long prefill | Halve `STRATA_VK_ATTN_BUDGET`, or lower `--chunk`. amdgpu resets a job that runs past its `lockup_timeout` (2 s on recent kernels); `amdgpu.lockup_timeout=10000` on the kernel command line also helps. With `STRATA_VK_ATTN_ADAPTIVE=1` the slices are sized to the card's own probed throughput, so this should not happen; the `vk attn adaptive` journal lines show the measured rates. |
| `the forward pass produced NaN or infinite logits` | Rerun with `STRATA_NAN_TRACE=1` and attach the output. Seen once on Qwen3-Next 80B with a 15K prompt. |
| A split over two cards (`--device 0,1`) is slower than expected | amdgpu clocks a waiting card down. The command below took one report from 44 to 57 tok/s decode. |
| `note: RADV has no transfer queue here` | Set `RADV_EXPERIMENTAL=transfer_queue` (Mesa 24.0 to 26.0: `RADV_PERFTEST=transfer_queue`; Mesa calls it experimental). RADV offers the card's copy engines only with it; experts are then copied while the GPU computes. NemoChonk with `STRATA_NEMO_FAST=1 --arena` on an RX 9070 XT: prefill 3874 instead of 2190 tok/s at 8K, 3776 instead of 2095 at 64K. |
| Load fails for lack of VRAM | Lower `--ctx`, use `--kv q8`, or lower `--chunk`. |

```bash
# "device-coherent memory no": send this output
vulkaninfo | grep -i coherent
# two cards: as root, for each card ("auto" restores the default)
echo high > /sys/class/drm/cardN/device/power_dpm_force_performance_level
```

### Switches for testing

Environment variables. If one of them makes a problem go away, say which one in the issue.

| Variable | What it does |
|---|---|
| `STRATA_VK_NO_COOP` | No cooperative matrices. |
| `STRATA_VK_EXPLICIT_HANDOFF=1` | Opt into the integrated GPU's explicit MoE synchronization on discrete GPUs without AMD device-coherent memory. The CPU waits for the route submission before reading the mailbox. |
| `STRATA_VK_HOST_MAILBOX=1` | With explicit handoff, prefer host memory for the mailbox instead of the device BAR. This can reduce CPU readback costs. Both overrides default to off. |
| `STRATA_VK_ATTN_ADAPTIVE=1` | Adaptive slice sizing, opt-in. A small probe dispatch (1/8 of the fixed budget) measures the card's prefill-attention rate once per attention shape (head dim, heads, GQA ratio, QSA — a first call too small to time keeps the fixed default until a bigger call probes); every later slice is sized to `STRATA_VK_ATTN_TARGET_MS` of that rate — inside the driver's job timeout at any depth. Journal lines (`vk attn adaptive: probe ...`) give the measured rates. |
| `STRATA_VK_ATTN_TARGET_MS=T` | Slice target for adaptive sizing: milliseconds of the measured rate per dispatch, default 1000. Zero or unparseable stays at the default. Raising it packs more work per submit; keep it at or below about half the driver's job timeout (2 s on recent kernels) so throttling and a stale probe still fit. |
| `STRATA_VK_ATTN_BUDGET=N` | Query-key pairs of prefill attention per submit. Always wins over the adaptive sizing above, and setting it skips the measurement and its journal line. `0` turns slicing off. Without adaptive sizing the defaults are 268435456 with cooperative matrices and 33554432 without; Inkling 2 always uses 33554432. |
| `STRATA_VK_ATTN_DOTK=1` | int8-dot QK prefill attention on the hardware 4x8 dot products: Q is quantized per query row to int8, the K cache's own codes feed the dots losslessly — one kernel, `attn_prefill_tile_dot`, whose K-mode algebra is a spec-constant branch (the exact +8 / −16 / affine-min corrections of the q4/q5/q2 paths included) — so only Q adds noise. Needs the tiled path (no cooperative matrices), a q8/q4/q2/q5 K cache (`--kv q8/q4/q2/q5`), a non-turbo V cache and head_dim 128 or 256; anything else falls back to the f16 tile. Numeric by design (Q quantization noise the f16 path does not have), so default off; one journal line (`vk attn int8-dot`) says whether it engaged. |
| `STRATA_VK_DP_OLD` | The old per-query prefill attention fallback instead of the tiled one. |
| `STRATA_VK_QSA_GATHER=N` | Experimental Vulkan-only Qwen4 (QSA) prefill opt-in: from prompt position N on, attention reads only each token's selected cells instead of sweeping every key up to the diagonal; unset or `0` keeps the tile sweep. Flat at depth: 7.5x less attention time per chunk at 61K on an RX 9070 XT; 2.9x faster prefill at 245K. Not with a turbo K/V cache. |
| `STRATA_VK_NO_COND` | No conditional rendering. |
| `STRATA_VK_DP4=0` or `1` | Float GEMM (`0`) or int8 dot-product GEMM (`1`) on a card without int8 cooperative matrices. |
| `STRATA_VK_NO_TQ` | No separate transfer queue for expert uploads. On RADV there is one only with `RADV_EXPERIMENTAL=transfer_queue`. |
| `STRATA_VK_GFX_QUEUE` | Runs on the graphics queue family, as earlier versions did, instead of a compute-only one (AMD's async compute). On the graphics queue a long prefill dispatch holds the desktop's frames back. |
| `STRATA_VK_PRIORITY=low` | Runs the compute queue at low priority, so the desktop on the same GPU stays smooth (`medium`, `high` also work). Needs a driver with queue priorities. |
| `STRATA_VK_SMEM_LIMIT=49152` | Treats the device as allowing this much workgroup shared memory. |
| `radv_device_coherent_memory=false` | Undoes the RADV option RustingStrata sets. RADV hides device-coherent memory on RDNA4 (RX 9000) without it. |

- A card without cooperative matrices (RDNA2 and older) prints `prefill attention: tiled`.
- `STRATA_VK_DP4` defaults to int8 when the card has int8 dot products in hardware, and always on RADV. Vega 10
  (gfx900) on the AMD proprietary driver takes the float GEMM, about 11x faster there. On RADV, a Vega 64 hung in
  long agentic runs with the float GEMM.
- `STRATA_VK_SMEM_LIMIT`: the AMD proprietary driver reports 32768 on an RX 9070 XT although the card has 64 KB.
  RustingStrata raises that to 49152 itself. Never set it above what the card has.

### What to send in an issue

- GPU model, OS, driver and version (Mesa version on Linux).
- The output of `vulkaninfo --summary`.
- The full output of the failing command, including the first `vulkan:` line.
- If decode is slow, the output of this with the same model:

```bash
rustingstrata bench --model <file> --gpu --backend vulkan --pp 1024 --tg 128
```

## Intel Arc (Vulkan)

Tested on an Arc A770 16 GB (DG2), Mesa 26.2.5, with `Qwen4-35B-A3B` (IQ2_S / IQ2_XXS / IQ3_XXS experts,
Q4_K / Q6_K / Q8_0 dense), `--backend vulkan`, `--gpu`: prefill of 1024 tokens at ~460 tok/s, decode ~39 tok/s
with `STRATA_VK_FAST_SUM=1`.

### What differs on Intel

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

### Environment flags

| Flag | |
|---|---|
| `STRATA_VK_NO_FP64=1` | run the `_nofp64` kernels on a device that has FP64 (to test them) |
| `STRATA_VK_MM=0/1` | `gemmi_mm` / `gemm_f_mm` off / on (on by default on Intel) |
| `STRATA_VK_XMX=1` | `gemm_f_xmx` on the XMX units (opt-in; Intel, 8x8x16 cooperative matrix) |
| `STRATA_VK_XMX_I8=1` | `gemmi_xmx` on the XMX units (opt-in; needs the 8x8x32 int8 shape; never with `--llama-numerics`) |

Profiling: `STRATA_NO_GRAPH=1 STRATA_VK_PROF=1` prints per-kernel times; `STRATA_VK_TRACE=file` writes every dispatch
of each flush (label, microseconds, gap before it, host wall clock per flush); `STRATA_VK_HOSTTIME=1` prints the time
the host waited for the GPU and worked between flushes; `STRATA_VK_STATS=1` prints the compiler statistics of every pipeline.

## Not supported

| GPU | Why |
| --- | --- |
| NVIDIA Maxwell and older (CUDA) | The int8 prefill GEMM needs `__dp4a` (sm_61+). Pascal (sm_61) runs the CUDA-core path; see the Tested table. |
| NVIDIA Pascal (Vulkan) | The driver reports no `shaderFloat16` (NVIDIA opens it from Volta on); the kernels read f16. |
| GPUs without Vulkan 1.3 and subgroup size 32 or 64 | The Vulkan backend needs both. |

## Architecture tiers (CUDA)

| Arch | Matrix multiply | Int8 GEMM | Async copy | Shared memory per block |
| --- | --- | --- | --- | --- |
| sm_80 and newer | `mma.m16n8k16` | yes | `cp.async` | 100 KB or more |
| sm_75 with tensor cores | `mma.m16n8k8` (two steps per k16) | no | register copy | 64 KB |
| sm_75 without tensor cores (TU116/TU117) | `MMA_FMA`, with `fma.rn.f16x2` prefill attention | `__dp4a` (IQ2_XS and IQ2_S included) | register copy | 64 KB |
| sm_70 | `mma.m8n8k4` (`GEMM_TC`), or CUDA-core FMA with `STRATA_GEMM_FMA=1` | no | register copy | 96 KB opt-in |
| sm_61 | `MMA_FMA`, with FP32 `mma16816` prefill attention (no tensor cores, no `mma`) | `__dp4a` | register copy | 48 KB; 32-query / 16-key `head_dim` 256 prefill tile (64 threads) |

TU116/TU117 cards are the GTX 16 series, MX450/MX550, T400-T2000 and CMP 30HX.

| Variable | What it does |
| --- | --- |
| `STRATA_GEMM_FMA=1` | Selects the `MMA_FMA` path on any sm_75 card. |
| `STRATA_NO_DP4A=1` | Keeps f16 GEMMs. |
| `STRATA_GEMM_TC=1` | Keeps `m16n8k8`. |

## Add your GPU

Open an issue or PR that adds a row. Please send:

1. The first lines of output with `STRATA_VERBOSE=1` (`cuda device ...` or `vulkan: ...`). They name the GPU, driver
   and capabilities.
2. The model file name and the output of this command:

   ```bash
   rustingstrata bench --model <gguf> --gpu --pp 512,4096 --tg 128 --reps 3
   ```

3. The `cargo test --release` result or the failing test names. For Vulkan, also
   `rustingstrata check --backend vulkan --model <gguf>`.
4. The exact error text of anything that failed.

Mark rows "Tested" only for cards you ran yourself.
