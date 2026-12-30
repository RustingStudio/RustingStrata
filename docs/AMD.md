# AMD GPUs

An AMD card runs on Vulkan or on HIP. Without `--backend`, a machine without CUDA opens Vulkan.

| Backend | Flags | Needs |
|---|---|---|
| Vulkan | `--gpu --backend vulkan` | Vulkan 1.3 driver, subgroup size 32 or a fixed subgroup size 64 |
| HIP (experimental) | `--gpu --backend hip` | ROCm and an RDNA card. See [HIP.md](HIP.md). |

On an integrated GPU (Strix Halo), HIP with `STRATA_MAP_EXPERTS=1` prefills about 25% faster and Vulkan decodes faster (44 against 39 tok/s on Qwen4) but locks the experts in RAM, which HIP does not. See [Integrated GPUs](HIP.md#integrated-gpus).

Vulkan on AMD is known from user reports only: RX 9070 XT on Linux with RADV, and on Windows with AMD's driver. The
wave64 path was tested on Radeon VII (Vega 20) with RADV Mesa 26.0.8. Expect problems. Tested cards are in
[SUPPORTED_GPUS.md](SUPPORTED_GPUS.md). The README benchmarks are from an NVIDIA RTX 3060.

`--chunk 0` prefills token by token. It is slower, and agrees more closely with the CPU reference at near ties.

## What the driver offers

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

## Known issues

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

## Switches for testing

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

## What to send in an issue

- GPU model, OS, driver and version (Mesa version on Linux).
- The output of `vulkaninfo --summary`.
- The full output of the failing command, including the first `vulkan:` line.
- If decode is slow, the output of this with the same model:

```bash
rustingstrata bench --model <file> --gpu --backend vulkan --pp 1024 --tg 128
```
