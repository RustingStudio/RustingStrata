# HIP (ROCm) backend

`--backend hip` runs RustingStrata on an AMD card through ROCm. Status: experimental. It was brought up on one card,
an RX 9070 XT (gfx1201) with ROCm 7.2.3. Every number in this file was measured on that card. The card now runs ROCm
10.2 with a patched `libamdhip64` carrying [ROCm/rocm-systems#16099](https://github.com/ROCm/rocm-systems/pull/16099)
— see the requirement below.

The Vulkan backend on AMD cards is in [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md#amd-gpus). The tested cards are in the same file.

## Requirements

- A ROCm runtime with hiprtc: `libamdhip64.so` and `libhiprtc.so`.
- A runtime carrying [ROCm/rocm-systems#16099](https://github.com/ROCm/rocm-systems/pull/16099) when it is built with
  AVX2/AVX-512 code (the 10.x distribution packages are). Without it the first stream of a process dies with a general
  protection fault from a misaligned `roc::VirtualGPU` allocation, before any work; depending on the build the same
  fault surfaces from `hipMemcpyAsync` or `hipGraphInstantiate`.
- An RDNA card (wave32, gfx10+).
- For the matrix cores: a gfx11 or gfx12 target. Other targets run the slower CUDA-core paths.

You do not need `hipcc`, ROCm headers or a C++ build step. `cargo build --release` is the whole build. hiprtc compiles
the kernels at run time. The result is cached in `$XDG_CACHE_HOME/rusting_strata/<hash>.amdgcn`.

The two libraries are found on the loader path and in the usual ROCm install folders, on Linux and on Windows. If
the load cannot find them, point `STRATA_HIP` and `STRATA_HIPRTC` at them; `STRATA_VERBOSE=1` prints the path it
tried.

| Variable | What it does |
|---|---|
| `STRATA_HIP` | Path or name of `libamdhip64.so`. Replaces the search. |
| `STRATA_HIPRTC` | Path or name of `libhiprtc.so`. Replaces the search. |
| `STRATA_HIP_ARCH` | The card's `gfx` target, for example `gfx1201`. Default: read from the driver. |

## Run

```bash
rustingstrata serve --model model.gguf --gpu --backend hip
rustingstrata bench --model model.gguf --gpu --backend hip --pp 4096 --tg 48
# measure chunk, MTP drafts and the short-prompt threshold once; later runs read strata-<model>-hip.json
rustingstrata calibrate --model model.gguf --backend hip
```

HIP is never picked on its own. Without `--backend hip`, CUDA opens when it loads, else Vulkan. The first line of
output names the card: `hip: <card> (<gfx>, wave32, <N> B shared memory a block)`. Every other flag is in
[USAGE.md](USAGE.md).

### Experts outside VRAM

When the experts do not all fit in VRAM, add `--arena`. Qwen4 and the other MoE models of the main engine then keep their
experts in RAM and the card copies them from there itself, without a detour through a staging buffer. Prompts are read faster;
the output stays the same.

- The experts stay in the mapped file, so nothing is copied at load. As many as fit are held, with 6 GB of RAM left free;
  the rest goes through the staging buffer as without the flag.
- They are locked in RAM as far as `ulimit -l` allows. The line `expert pages: registered ...` says when it does not. The
  copies are direct then too, but when RAM runs short the kernel can drop the pages, and they are read from the drive again.
- An integrated GPU has [a switch of its own](#integrated-gpus).
- `STRATA_MLOCK_EXPERTS=1` does the same without `--arena`, but only for a model that fits in RAM as a whole.

## What works and what does not

HIP runs everything the Vulkan backend runs.

- Models tried: Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B, Qwen3.5-9B (dense), Qwen3.8-27B (dense), Qwen4-35B-A3B,
  GigaChat 4 37B-A4B, Inkling 2 Mini and NemoChonk Nano (Q4_K_M and MXFP4).
- `serve`, checked on Qwen3.5-9B: `GET /v1/models`, chat completions with and without `stream: true`, and the prompt
  cache across turns (`prompt_tokens_details.cached_tokens` on a follow-up request).

Not supported:

- A model split over two cards. `--device 0,1` is refused. Use CUDA or Vulkan for a split.
- A card that reports a 64-wide wave. It is refused. Use `--backend vulkan`.
- GigaChat 4 with the default expert budget on a 16 GB card. See
  [Run GigaChat 4 on a 16 GB card](#run-gigachat-4-on-a-16-gb-card).

## Output compared with Vulkan

For a repeatable run use `--fixed-experts --mtp 0`, which gives decode bit-identical to Vulkan. Without them greedy
text can differ at a near tie, and the longer the prompt the more often.

Inkling 2 output under `--fixed-experts` must stay bit-identical to Vulkan. For that reason the flag keeps the older
kernels and the expert slabs. Without it, greedy text can differ at a near tie. See [Inkling 2](#inkling-2).

[HIP and Vulkan speed comparisons](results/hip.md)

## Qwen4-35B-A3B on a 16 GB card

`Qwen4-35B-A3B-UD-Q4_K_XL` (36 GB in two files) does not fit in VRAM; most experts run on the CPU. On the RX 9070 XT,
`--ctx 8192 --mtp 0`, prefill 4096 lands at 2494 tok/s and decode at 91.8 tok/s (two runs a row). Two things to keep:

- The dense weight arena, which the engine uses by default and `STRATA_WEIGHT_ARENA=0` turns off.
- `STRATA_KV_HOST=all` works on HIP as on CUDA ([USAGE.md](USAGE.md#kv-cache-in-host-ram)), which frees the cache's
  VRAM for experts.

`STRATA_DENSE_PREFETCH=48` (the default) reads the next layer's dense weights while the CPU finishes the experts:
+1.7 % decode after a short prompt and +2.3 % after a long one. `0` turns it off.
| 64 | +2.0 % | +2.3 % |
| 96 | +1.9 % | +2.2 % |

The expert prefetch CUDA uses (`STRATA_MOE_PREFETCH`, the next token's predicted experts) stays off on HIP: as loads
on the same stream it decoded 4.5-5.7 % slower.

## Run GigaChat 4 on a 16 GB card

```bash
STRATA_DS_GPU_EXPERTS=4 rustingstrata serve --model GigaChat4-37B-A4B-Q4_K_M.gguf --backend hip --mtp 0
```

GigaChat 4 37B-A4B Q4_K_M (23 GB) does not fit in VRAM. The plain weights and part of the experts sit on the card.
The rest of the experts are streamed to it or run on the CPU. The model is described in [MODELS.md](MODELS.md).

On HIP, cap the expert cache by hand with `STRATA_DS_GPU_EXPERTS`. The default budget (95% of free VRAM) fills the
card: the cache takes about 1.6x the bytes it counts, and about 1.6 GiB of scratch and state is outside the budget.

| `STRATA_DS_GPU_EXPERTS` | Result |
|---|---|
| unset | A 512-token prompt ran at 29.6 tok/s and decode at 15.5 (with the host-side fallback of the next table). |
| `8` | Reached 14.5 GiB of the 16 GiB within the first prompt chunk. |
| `4` | Peaks at 7.9 GiB including 1.1 GiB held by the desktop. |

`bench --backend hip --ctx 8192 --mtp 0 --pp 4096 --tg 4 --reps 1`, `STRATA_DS_GPU_EXPERTS=4` unless noted, one run
each. The last row is the default. `STRATA_MLA_SIMT=1` selects the one-wave-a-head kernel, with the same greedy output.

| | pp 4096 (tok/s) | decode after it (tok/s) |
|---|---|---|
| MLA through the host-side fallback (`mla_heads`) | 137.2 | 18.3 |
| fused MLA, one-wave-a-head kernel (`mla_qpack`) | 198.4, 200.5 | 18.9 |
| fused MLA on the matrix cores (`mla_attn_wmma`) | 338.7 | 19.9 |

Long prompts, same settings with `--ctx` set to fit. The rows "indexer grid fixed" and "`idx_score_dec`" are the
default.

| | pp 32768 | pp 65536 |
|---|---|---|
| prefill, one-wave-a-head kernel | 162.3 tok/s | - |
| prefill, `mla_attn_wmma` | 272.8 tok/s | 203.0 tok/s |
| decode after the prompt, `mla_attn_wmma` | 11.9 tok/s | 9.2 tok/s |
| prefill, indexer grid fixed | 319.4 tok/s | 274.8 tok/s |
| decode, `idx_score_dec` | 17.4 tok/s | 16.1 tok/s |
| prefill, `STRATA_IDX_WMMA=1` | 372.1 tok/s | - |
| peak VRAM, including 1.1 GiB of desktop | 8.4 GiB | 9.2 GiB |

`STRATA_IDX_WMMA=1` computes the indexer scores of a prompt on the matrix cores, with f16 products. Where scores are
close, it changes which keys a query selects. On a 3k-token prompt, 24% of the top-2048 key sets are identical to the
default f32 kernel's. The mean overlap is 99.7% and the lowest 77%. Greedy output flips at the first near-tie, so the
switch is off by default.

Fix `STRATA_DS_CPU_SHARE` for a repeatable run. By default the CPU's share of the missed experts adapts to timing,
and the CPU computes them at a different precision. Two default runs can differ after a near-tie.

### Faster prefill

- `STRATA_MLOCK_EXPERTS=1` page-locks the experts in the mapped model file at load (93 tensors, 21.2 GB, 2.0 s), if the
  model fits in RAM. `STRATA_DS_PIN=1` is the older name and does not check the size. The pages stay locked in RAM until
  the model is unloaded, so it is off by default. Greedy output does not change.
- `STRATA_DS_CHUNK` sets the prompt chunk in tokens (default 1024). With `STRATA_DS_PIN=1` and budget 4, more than
  1536 does not help: 447.2 tok/s at 2048, 448.1 at 3072 and 411.8 at 4096.

At pp 4096, `--ctx 5120`, one run each:

| | prefill (tok/s) | decode (tok/s) | peak VRAM |
|---|---|---|---|
| `STRATA_DS_GPU_EXPERTS=4`, chunk 1024 | 335.9 | 19.3 | 7.9 GiB |
| budget 4, `STRATA_DS_CHUNK=1536` | 365.8, 368.9 | 19.6, 19.4 | 8.1 GiB |
| budget 6, chunk 1024 | 338.0 | 20.7 | 11.3 GiB |
| budget 6, chunk 1536 | 383.5 | 20.8 | 11.5 GiB |
| budget 4, chunk 1536, `STRATA_DS_PIN=1` | 452.0 | 24.7 | 8.1 GiB |

## Inkling 2

Inkling 2 Mini UD-Q4_K_XL, 9070 XT, X470 (PCIe 3.0) with dual-channel DDR4 (36 GB/s read). The model and its command
are in [MODELS.md](MODELS.md).

### Expert pool

By default every layer keeps its most used experts in VRAM, and the CPU computes the rest. The routing counts are
saved as `~/.cache/rusting_strata/inkling2-profile-*.f32` when the model unloads. They place the experts of the next
load, so the first run of a model is slower.

| 12 GB weight budget, desktop holds 3 GB | pp 512 | pp 4096 | decode |
|---|---|---|---|
| slabs and hybrid layers | 443 tok/s | 438 tok/s | 39.8 / 38.9 tok/s |
| pool, no profile yet | 329 | 378 | 49.7 / 55.7 |
| pool, profile of one earlier run | 436 | 426 | 60.5 / 58.9 |

Decode is the decode after the prompt of each column. With the pool, greedy text is not bit-identical to Vulkan.
`--fixed-experts` keeps the slabs, and its text is. `STRATA_INK_SLABS=1` keeps the slabs and pools only the layers
they leave out.

A slab is a layer with all 128 experts in VRAM. The first row above is this older layout.

### Prompt chunk size

`STRATA_DS_PF_TOKENS` sets the rows of a prompt chunk (default 2048 on one card). The scratch costs about 0.55 GB of
VRAM per 1024 rows. The chunk halves when it does not fit.

9.5 GB weight budget, desktop at 2.2 GB, `bench --pp 512,4096 --tg 32`:

| rows | pp 512 | pp 4096 | decode | peak VRAM, card |
|---|---|---|---|---|
| 256 | 265 tok/s | 278 tok/s | 49.5 tok/s | 13.47 GB |
| 2048 | 387 | 767 | 48.9 | 14.61 GB |
| 4096 | 393 | 891 | 48.8 | 15.48 GB |

The code clamps `STRATA_DS_PF_TOKENS` to 2048, so this build cannot repeat the 4096 row.

`STRATA_MLOCK_EXPERTS=1` page-locks the pooled experts in the mapped file (15.8 GB in 1.8 s): pp 4096 855 tok/s, decode
51-53 (measured with `STRATA_INK_PIN=1`, the older name). That much RAM stays locked while the model is loaded, so it
is off by default.

### Faster attention kernels

By default HIP runs Inkling 2 on the faster attention and controller kernels. They sum in another order, so greedy
text can differ from the older kernels and from Vulkan at a near tie. `--fixed-experts` keeps the older kernels.
`STRATA_DS_FAST_KERNELS=0` selects the older kernels, and `1` the faster ones under `--fixed-experts` too.

On a WMMA card `STRATA_DS_ATTN_WM=1` (prompt attention on the matrix cores) and `STRATA_DS_ATTN_G3=1` (decode
attention, three query heads of a KV head in one block) both take the `q8` cache format, so `--kv q8` and `--kv
f16-q8` work with them and halve the KV memory. Turn them on for long prompts and long contexts. With both on,
`Inkling-2-Mini-GSQ-RCO-GGUF:IQ3_S` on a 7800 XT (`bench --pp 512,4096,20480 --tg 64`, means):

| | pp 512 | pp 4096 | pp 20480 |
|---|---|---|---|
| off (default) | 1256 / 58.3 | 1501 / 52.4 | 811 / 42.4 |
| both on | 1258 / 60.5 | 1693 / 57.3 | 1460 / 52.8 |

+13 % prefill and +9 % decode at 4096, +80 % and +25 % at 20480. Greedy text can differ at a near tie.

## Integrated GPUs

An integrated GPU (Strix Halo, gfx1151) has no VRAM of its own: device memory is system RAM from the GTT pool.

- Free memory is read from the GTT pool, capped by the host's available RAM. amdgpu's VRAM figure is only the BIOS
  carve-out (512 MB by default). `MemAvailable` still counts the pages of the model file this process reads, so a
  pool sized from it can over-allocate by the model's size and reclaim those pages back; leave a margin for them.
- `STRATA_MAP_EXPERTS=1` registers the expert tensors' pages of the mapped model file with the device, and the
  kernels read every expert there. The experts take no device memory and are not copied at load. The CPU and the GPU
  share the page cache. The registered pages do not count against the GTT pool.
- The model must fit in RAM (`STRATA_PRELOAD=1` overrides the check); a larger model makes the switch fall back to
  the expert pool with a message. A registration that fails does the same, and releases the ranges it had registered
  already.
- Registration does not pin the pages: amdgpu tracks them as a userptr through HMM, and `VmPin` stays at 0 with
  20.9 GB registered. The kernel may still reclaim or migrate them; the GPU would then wait while the driver
  restores the mapping (expected from how HMM works, not measured). On an idle 64 GB machine nothing moves during load or decode (no swap, reclaim scans or
  migrations). `STRATA_MLOCK_EXPERTS=1` locks them (raise `ulimit -l` first); it measured no faster there,
  36.5-37.2 against 36.3-37.1 tok/s.
- Not measured: decode while the host runs short of memory with the pages registered and not locked.

Use `STRATA_MAP_EXPERTS=1` on a machine with a strong integrated GPU, such as Strix Halo. It is not the default:
set it for every command, `calibrate` included. `STRATA_EXPERT_MB` wins over it: that variable asks for the expert
pool, and the log line says the switch is ignored.

```bash
STRATA_MAP_EXPERTS=1 rustingstrata serve --model model.gguf --gpu --backend hip
```

Qwen4-35B-A3B UD-Q4_K_XL on a Radeon 8060S (Ryzen AI Max+ PRO 395, 64 GB), HIP runtime 7.17, not calibrated,
`bench --pp 4096 --tg 32 --mtp 0 --ctx 8192 --reps 3`:

| | prefill (tok/s) | decode (tok/s) | device memory |
|---|---|---|---|
| 12 GB weight budget (`--vram-margin 8192`), 3851 of 10240 experts in the pool | 1014 | 34.6 | 12.0 GB |
| `STRATA_MAP_EXPERTS=1`, every expert in place | 1031 | 34.9 | 4.3 GB |
| the same, with the launch-count fusions | | 39 | |
| Vulkan backend, same machine and model | 20% below HIP | 44 | |

Decode on this machine is bound by the gaps between launches, not by the kernels. The fused launches cut the launch
count of a Qwen4 decode token (159 hyper-connection, 80 hc_silu, 30 DeltaNet gate and 40 SwiGLU launches fewer), and
decode went from 34.9 to 39 tok/s, still behind Vulkan's 44 tok/s. HIP keeps the better prefill (Vulkan's is 20% lower),
so on Strix Halo use Vulkan where decode speed matters most and HIP for long prompts. Vulkan locks the experts in RAM;
HIP does not, so the kernel can reclaim their pages under memory pressure and HIP is the friendlier of the two on a
desktop. Locking the pages alone does not close the gap: `STRATA_MLOCK_EXPERTS=1` on HIP measured no faster.

Perplexity of 6 chunks of 256 tokens: 4.3020 mapped (the same on two runs), 4.3314 with the pool, 4.3236 with every
expert on the CPU. With `--mtp 2 --tg 64`: 993 / 51.4 tok/s mapped, 899 / 48.2 with the pool.

## Errors

| Message or symptom | Fix |
|---|---|
| `no HIP runtime: ...` | Install the ROCm runtime, or point `STRATA_HIP` at `libamdhip64.so`. |
| `hiprtc is required to compile the kernels` | Install hiprtc, or point `STRATA_HIPRTC` at `libhiprtc.so`. |
| Startup stalls at `hipModuleLoadData` | On Windows a mixed ROCm installation can hang even with cached kernels. Check that `STRATA_HIP` and `STRATA_HIPRTC` point to DLLs from the same installation. If set, `HIP_DEVICE_LIB_PATH` should point to its device libraries. Set `STRATA_VERBOSE=1` to see the cache path. |
| `hipInit: ...` | Check that `rocminfo` lists the card and that your user can open `/dev/kfd`. |
| `cannot read the device's gfx architecture; set STRATA_HIP_ARCH (e.g. gfx1201)` | Set `STRATA_HIP_ARCH`. |
| `HIP backend needs wave32; <gfx> reports warp size 64` | Use `--backend vulkan`. |
| `HIP device N: M device(s) present` | Pass a `--device` index that exists. |
| `the hip backend runs one device: --device 0,1 needs cuda or vulkan` | Pass one index, or use CUDA or Vulkan. |
| `--kv q8/q4 does not combine with --llama-numerics (its attention reads f16 KV)` | Drop one of the two flags. |
| `hiprtc (<gfx>): ...` and a compiler log | Open an issue with the full output. |
| A fault that names no kernel | Rerun with `STRATA_HIP_SYNC=1`, or `STRATA_HIP_TRACE=1` if the process dies. |
| Output you suspect the matrix cores of | Compare with `STRATA_HIP_WMMA=0`. |
| VRAM fills with GigaChat 4 | Set `STRATA_DS_GPU_EXPERTS=4`. |

[HIP tuning and debug variables](dev/ENV-VARS.md#hip)

## Credits

The compatibility shim `src/hip/compat.h` follows the structure and several implementations of
`include/strata/hip_compat/intrinsics.hpp` from the Strata project (MIT, (c) 2025 Niko1221,
https://github.com/Niko1221/Strata).

`attn_prefill_gather_wmma` in `src/cuda/kernels.cu` follows the design of hipfire's
`indexed_attention_gathered_wmma_f16_gfx1201` (Apache-2.0, https://github.com/warpfront/hipfire).

Strata also has prompt attention on the matrix cores (`src/kernels/cuda/qsa_prompt_attn.cu`) and a chunked gated
delta-rule scan (`gdn_chunk.cu`, `gdn_tc.cuh`, `gdn_wmma12.inc`). The matrix-core attention in this backend was
written independently and matches that work in a different design. The chunked scan was measured and not ported.
