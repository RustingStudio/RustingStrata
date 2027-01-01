# Supported GPUs

Find your card in the first table. "Tested" means a person ran RustingStrata on that card. "Compiles" means the
source builds for that architecture but nobody has run it there.

AMD notes are in the [AMD section](#amd-gpus) below. The experimental HIP backend, brought up on an RX 9070 XT, is in [HIP.md](HIP.md).

## Tested

| GPU | Arch | Backend | Status | Notes |
| --- | --- | --- | --- | --- |
| NVIDIA RTX 5050 Laptop 8 GB | Blackwell, sm_120 | CUDA | Runs | Windows 11. Tested Qwen3.6-35B-A3B UD-Q4_K_M through 128K. |
| NVIDIA RTX 3060 12 GB | Ampere, sm_86 | CUDA | Reference, full test suite passes | Int8 tensor-core GEMM. |
| NVIDIA RTX 3060 12 GB | Ampere, sm_86 | Vulkan | Full test suite passes | Prefill is slower than CUDA. |
| NVIDIA Tesla V100-SXM2 32 GB | Volta, sm_70 | CUDA | Runs, parity measured | Needs the CUDA 12.x NVRTC (CUDA 13 dropped sm_70). See [results/v100-results.md](results/v100-results.md). |
| NVIDIA Tesla V100-SXM2 32 GB | Volta, sm_70 | Vulkan | Runs, parity measured | No cooperative matrices. Run the kernel tests with `STRATA_VK_F16_TRUNC=1` on this driver. |
| AMD Radeon VII (Vega 20) | GCN5, wave64 | Vulkan | Runs | RADV Mesa 26.0.8. See the [AMD section](#amd-gpus). |
| AMD Radeon RX 9070 XT | RDNA 4 | Vulkan | Runs, known issues | Linux (RADV) and Windows (AMD driver). See the [AMD section](#amd-gpus) for the issues and what to send. |
| NVIDIA Turing card | Turing, sm_75 | CUDA | Runs | The GPU model was not recorded in the report. |
| NVIDIA GeForce GTX 1660 SUPER 6 GB | Turing, sm_75 (TU116, no tensor cores) | CUDA | Runs | MTP pays here but is off unless asked; too many drafts hurt. See [BENCHMARKS.md](BENCHMARKS.md). |
| NVIDIA GeForce GTX 1660 SUPER 6 GB | Turing, sm_75 (TU116) | Vulkan | Runs | No cooperative matrices. |
| NVIDIA GeForce GTX 1650 Max-Q 4 GB | Turing, sm_75 (TU117, no tensor cores) | CUDA | Runs, parity measured | |
| NVIDIA A100-SXM4 80 GB | Ampere, sm_80 | CUDA | Full test suite passes | See [datacenter-nvidia-results.md](results/datacenter-nvidia-results.md). |
| NVIDIA A100-SXM4 80 GB | Ampere, sm_80 | Vulkan | Full test suite passes with `--test-threads=1`; default parallel runs can hang in `vkDestroyDevice` ([details](#vulkan-tests-hang-in-vkdestroydevice)) | |
| NVIDIA A30 24 GB | Ampere, sm_80 | CUDA | Full test suite passes | |
| NVIDIA A30 24 GB | Ampere, sm_80 | Vulkan | Full test suite passes with `--test-threads=1`; default parallel runs can hang in `vkDestroyDevice` ([details](#vulkan-tests-hang-in-vkdestroydevice)) | |
| NVIDIA L40S 48 GB | Ada, sm_89 | CUDA | Full test suite passes | |
| NVIDIA L40S 48 GB | Ada, sm_89 | Vulkan | Full test suite passes | |
| NVIDIA H100 NVL 94 GB, H100 80 GB | Hopper, sm_90 | CUDA | Full test suite passes | |
| NVIDIA H100 NVL 94 GB, H100 80 GB | Hopper, sm_90 | Vulkan | Full test suite passes | |
| NVIDIA Tesla P40 24 GB | Pascal, sm_61 (GP102) | CUDA | Runs, parity measured | Driver 550.120 with NVRTC 12.4: CUDA 13 dropped Pascal. See the [P40 section](#tesla-p40-24-gb). |

Rows came from issues and pull requests; the report behind each is linked from the
commit that added it.

### Vulkan tests hang in vkDestroyDevice

On driver 615.71.09, a default-parallel `cargo test --release` on the A100 and A30
intermittently stops in `tests/kernels.rs`: a test thread that destroys its device
in `vkDestroyDevice` waits on a driver thread that spins in its thread-local
destructor and never exits, and the next tests block on the loader mutex in
`vkCreateInstance`. The hang rate is 2-3 of 15 `kernels` runs per card; every run
that finished passed. Run the tests one at a time — no hang in 30 runs:

```bash
cargo test --release -- --test-threads=1
```

The tested Ampere, Ada and Hopper cards have cooperative matrices (f16 and int8) on Vulkan.

[Compare measured GPU speeds](results/gpu-speed.md).

## Tesla P40 24 GB

`MMA_FMA` on CUDA cores (Pascal has no `mma`) with the native `__dp4a` prefill
GEMM, and 48 KB of shared memory a block. Driver 550.120, NVRTC 12.4 (CUDA 13
dropped Pascal), Xeon E5-2690 v2, CUDA graphs on:

| Model | Prefill, pp 512 / 4096 (tok/s) | Decode (tok/s) | Notes |
| --- | --- | --- | --- |
| `Qwen3-4B-Instruct-2507-Q4_K_M` | 1183.1 / 630.0 | 37.1 / 34.1 | Perplexity 9.7214; 32-token greedy matches CPU |
| `Qwen3.5-4B-Q4_K_M` (`head_dim` 256) | 1337.2 / 914.4 | 36.1 / 35.2 | Perplexity 8.4947; 32-token greedy matches CPU |
| `Qwen3.5-4B-Q4_K_M --kv turbo3` | 1263.3 / 785.4 | 35.5 / 33.6 | `head_dim` 256 fits 48 KB |
| `Qwen3.6-35B-A3B-UD-Q2_K_XL` | 999.7 / 857.4 | 37.2 / 36.0 | All 10,240 experts resident (`--mtp 0`) |

`--llama-numerics` prefill needs more shared memory than Pascal has at
`head_dim` 256, so that one path fails there with a `--chunk 0` hint.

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

[Vulkan troubleshooting variables](dev/ENV-VARS.md#amd-vulkan)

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

XMX, the matrix units, is opt-in and off by default: `STRATA_VK_XMX=1` for f16 GEMM and prefill attention,
`STRATA_VK_XMX_I8=1` for the int8 GEMM. Both sum products in a different order from the default kernels, so neither
is ever used with `--llama-numerics`.

A card with no `shaderFloat64` runs `_nofp64` variants of the kernels that use `double`, chosen at start. Which
kernel each path runs, their tile shapes and the bit-level differences per quant type are in
[dev/internals.md](dev/internals.md).

[Intel kernel options and profiling](dev/ENV-VARS.md#vulkan)

## Not supported

| GPU | Why |
| --- | --- |
| NVIDIA Maxwell and older (CUDA) | The int8 prefill GEMM needs `__dp4a` (sm_61+). Pascal (sm_61) runs the CUDA-core path; see the Tested table. |
| NVIDIA Pascal (Vulkan) | The driver reports no `shaderFloat16` (NVIDIA opens it from Volta on); the kernels read f16. |
| GPUs without Vulkan 1.3 and subgroup size 32 or 64 | The Vulkan backend needs both. |

[CUDA architecture details](dev/ENV-VARS.md#cuda)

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
