# HIP (ROCm) backend

`--backend hip` runs RustingStrata on an AMD card through ROCm. Status: experimental. It was brought up on one card,
an RX 9070 XT (gfx1201) with ROCm 7.2.3. Every number in this file was measured on that card. The card now runs ROCm
10.2 with a patched `libamdhip64` carrying [ROCm/rocm-systems#16099](https://github.com/ROCm/rocm-systems/pull/16099)
— see the requirement below.

The Vulkan backend on AMD cards is in [AMD.md](AMD.md). The tested cards are in [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md).

## Requirements

- A ROCm runtime with hiprtc: `libamdhip64.so` and `libhiprtc.so`.
- A runtime carrying [ROCm/rocm-systems#16099](https://github.com/ROCm/rocm-systems/pull/16099) when it is built with
  AVX2/AVX-512 code (the 10.x distribution packages are): `roc::VirtualGPU` has 64-byte-aligned members, but
  `ReferenceCountedObject`'s class-scope `operator new` hides C++17's aligned allocation, so the object lands on the
  16-byte heap default and the constructor's aligned vector stores fault. The first stream of a process dies with a
  general protection fault — RustingStrata creates two streams at startup, so an affected runtime stops the backend
  before any work — and depending on the build the same fault surfaces from `hipMemcpyAsync` or `hipGraphInstantiate`.
- An RDNA card (wave32, gfx10+).
- For the matrix cores: a gfx11 or gfx12 target. Other targets run the slower CUDA-core paths.

You do not need `hipcc`, ROCm headers or a C++ build step. `cargo build --release` is the whole build. hiprtc compiles
the kernels at run time. The result is cached in `$XDG_CACHE_HOME/rusting_strata/<hash>.amdgcn`.

RustingStrata looks for the two libraries on the loader path, then in `/opt/rocm/lib`, `/usr/lib/x86_64-linux-gnu`
and `/usr/local/lib`. It also tries the names that end in `.so.7` and `.so.6`.
On Windows it looks for the HIP SDK's `amdhip64_7.dll` (or `_6`) and `hiprtc0702.dll` (down to `0601`) on
`PATH`, then in the `bin` and `lib` folders of `%ROCM_PATH%`, `%HIP_PATH%`, `%ROCM_HOME%` and `%HIP_ROOT%`. A
versioned library the fixed list does not know, such as the TheRock tree's `hiprtc0717.dll`, is found by scanning
those folders for the `hiprtc*`/`amdhip64*` name. Tested on TheRock 10.2 on Windows 11 with an RX 7900 XTX.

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

For a repeatable run use `--fixed-experts --mtp 0`. With these two flags:

- Decode: greedy output is bit-identical to Vulkan on the first four models above.
- Batched prefill: output can differ at a near-tie. Of long prose prompts (64-79 tokens), 4 of 5 agree token for
  token on the 35B, 2 of 2 on the dense 9B and 1 of 2 on the dense 27B.

With the calibrated MTP drafts on, the two backends verify different batch shapes, and 1 of 7 such probes flips too.

Inkling 2 output under `--fixed-experts` must stay bit-identical to Vulkan. For that reason the flag keeps the older
kernels and the expert slabs. Without it, greedy text can differ at a near tie. See [Inkling 2](#inkling-2).

## Speed

One process each. Other backends and cards are in [BENCHMARKS.md](BENCHMARKS.md).

Short prompts: Qwen3.6-35B-A3B UD-Q4_K_XL (first two rows) and Qwen3.8-27B UD-IQ3_S, `--ctx 4096 --vram-margin 256`.
`calibrate` was run for each backend (chunk 4096; HIP picks `--mtp 3`, Vulkan `--mtp 1`).

| | HIP | Vulkan (same machine, same model) |
|---|---|---|
| Prefill, pp 1024 / 4096, calibrated | 1104 / 2993 tok/s | 1097 / 2325 tok/s |
| Decode, tg 48, calibrated | 209 / 219 tok/s | 199 / 163 tok/s |
| Qwen3.8-27B dense, pp 1024, prefill / decode | 784 / 39.1 tok/s | 508 / 35.3 tok/s |

The decode row is the decode that follows each prompt. The pp 1024 run is the first in the process, before expert
placement settles, so it understates both backends. HIP measured 1577-2072 tok/s there when it was not the first run.

Long prompts: Qwen3.6-35B-A3B UD-Q4_K_XL, `--mtp 0 --reps 1 --vram-margin 256`, KV `f16`, `--fixed-experts`. A range
is two runs.

| pp | HIP | Vulkan | HIP, everything on the CUDA cores (`STRATA_HIP_WMMA=0`) |
|---|---|---|---|
| 8192 | 2647-2666 tok/s | 2148-2152 tok/s | 1303-1308 tok/s |
| 32768 | 2026-2029 tok/s | 1661 tok/s | 776-794 tok/s |
| 131072 | 872 tok/s | 731 tok/s | (not run) |
| decode at 8k / 32k / 128k | 68-73 / 64 / 48 tok/s | 71-72 / 68 / 44 tok/s | 74 / 64-65 / - |

A 128k prompt costs more VRAM in the KV cache than a 16 GB card has left for experts, so most experts stream from
host memory. A shorter `--ctx` or `--kv q8` gives expert slots back. Token-by-token prefill (`--chunk 0`) does not
help. `--chunk dynamic` keeps the slots a prompt's buffer would take: on a 16 GB card with `--ctx 69632` it holds 6180
expert slots against 6060 with `--chunk 2048`, and its prompts prefill 15-21 % faster once past a few thousand tokens
(67153 tokens: 59.1 s against 74.0; a 485-token prompt is 6 % slower, its buffer built for the first time).

With a `--vram-margin` the arena leaves the margin free and, on top of it, room for the buffers made after it: the QSA
scratch, the int8 activation scratch the first long prompt grows (`lazy_scratch`) and the prefill buffers outside the
slab, each rounded up to the 2 MiB that `hipMalloc` hands out. Before, those buffers came out of the margin, the check
after the load refused it, and the load halved the chunk down to 256 and then failed: Qwen4-35B-A3B at `--ctx 36864
--vram-margin 3000` did not load with `--chunk dynamic`. Now it holds a 16384-token buffer. Qwen4-35B-A3B UD-Q4_K_XL,
`--mtp 2`, 3 GB margin, automatic expert budget, `STRATA_MLOCK_EXPERTS=1`, three rounds of two reps, against the
default `--chunk 4096`:

| | pp 1K | pp 16K | pp 32K |
|---|---|---|---|
| prefill | +6.2 % | +21.7 % | +26.7 % |
| decode, the 128 tokens after the prompt | -6.0 % | -2.5 % | +0.1 % |

Decode after a prompt is slower while the experts the buffer pushed out come back to the pools. The expert hit rate is
2.3 points higher, and the host copy of the pushed-out experts costs 4.7 GB of RAM. A fixed `--chunk 8192` gains about
as much prefill but decodes 8 % slower, since its buffer keeps the slots all the time.

Prefill GEMM on the int8 matrix cores: a dense integer-weight GEMM with a multiple of 128 columns quantizes the
activations to int8 (`quant_q8`) and runs the 8-bit WMMA, two 16-column steps per 32-column weight scale, folded once.
On gfx1200 and gfx1201 (RDNA4) `gemmi_r_*` runs the large ones: it unpacks each weight straight into the registers of the
matrix cores instead of through shared memory, with the same bits.
It beats the f16 GEMM on every card this is checked on. Ternary Bonsai 2 9B Q2_0, prefill 512 / 4096, `--mtp 0`:

| | pp 512 | pp 4096 |
|---|---|---|
| int8 WMMA | 3295 tok/s | 3196 tok/s |
| f16 GEMM (`STRATA_MMQ=`) | 2589 tok/s | 2338 tok/s |

Qwen4-35B-A3B UD-Q4_K_XL on the same card: 1959 / 1873 tok/s (pp 4096 / 16384) against 1839 / 1767. Decode is
unchanged (it runs the int8 GEMV-N, not this GEMM), and so are MTP and DFlash.

Two producers write the int8 rows themselves, so the GEMM after them skips `quant_q8`. The hyper-connection read's
norm (`rms_norm_streams_q8`) leaves its 8192-column output quantized for `hc_*_down_inject` and the inject GEMM after
it (`SAME_X`). The routed experts' gate and up read their input from a second q8 slot (`MOE_GATE_X`, as on CUDA),
which the down GEMMs between them do not overwrite. Both share `q8_row16` with `quant_q8`, so the rows and the output
are the same bits (perplexity 4.2083 both, `--fixed-experts`). Per Qwen4 prefill chunk the quantized elements drop by
78 % and the launches from 1366 to 795. Prefill is 2.7 % faster at pp 4096 and 2.3 % at 32768; decode is unchanged.
The 515 quantizes a chunk still runs are the routed down projections'.

`STRATA_MMQ=` (empty) forces the f16 GEMM for every type; `STRATA_MMQ=q4_k,q6_k` names the types that keep it. The
int8 path needs a multiple of 128 columns, and a card with an int8 branch: gfx11/gfx12 with `STRATA_HIP_WMMA` on
(8-bit WMMA), or gfx1030..gfx1032 with `STRATA_HIP_RDNA2=1` on the native `__dp4a` (`v_dot4_i32_i8`; `STRATA_NO_DP4A=1` keeps the f16 GEMM).

With the RDNA2 int8 path enabled the gather runs the wave32 kernel (`attn_prefill_gather_w32`, f16 or q8 cache, head_dim 256, 8 query
heads a KV head): one wave a block, a lane a selected cell, f16x2 dots for Q K and one online softmax a wave.
QSA prompt attention past `STRATA_QSA_GATHER` positions (the gather of each query's selected cells) can run on the f16
WMMA matrix cores on gfx12 with `STRATA_QSA_GATHER_WMMA=1` (off by default, the output is not bit-identical; `attn_prefill_gather_wmma`, after
hipfire's gathered WMMA kernel): the query heads of a KV head are the rows of a 16-row tile, scores and P V are WMMA over 64-cell tiles, V goes through shared memory, and the
softmax stays fp32. An f16 or q8 cache (a q8 K row is dequantized to f16 fragments in registers, a q8 V row while
staged to shared memory), head_dim 256 and up to 16 query heads a KV head take it; a q4, q2 or turbo cache keeps
the scalar fp32 gather. Qwen4-35B-A3B UD-Q4_K_XL, `--mtp 0`, three rounds against the fp32 gather: prefill
+12.1 % at pp 16384 and +13.9 % at 32768; decode after the prompt -0.8 % at 16K (hit rate 0.3 points lower) and
within noise at 32K. Qwen3.8-Flash-Next UD-IQ4_XS with `--kv q8`, chunk 8192, three rounds: prefill +14.4 % at pp 32768 and +14.3 % at 65536, decode within noise. Without the variable the fp32 gather runs.

The output is not bit-identical, so it was compared with `--fixed-experts` and both kernels from 1024 positions on.
Mean KLD per scored token (the second half of each chunk, decoded after the first half was prefilled):

| text, context | fp32 gather vs WMMA gather | llama.cpp (CPU) vs fp32 gather | llama.cpp vs WMMA gather |
|---|---|---|---|
| prose (wikitext-2), 32K, 2 chunks | 0.0151 | 0.0171 | 0.0172 |
| code (llama.cpp sources), 32K, 2 chunks | 0.0072 | 0.0080 | 0.0081 |
| prose, 64K | 0.0129 | 0.0153 | 0.0157 |
| code, 64K | 0.0059 | 0.0068 | 0.0069 |

Two runs of the fp32 gather with the same flags differ by as much as fp32 and WMMA do (0.015-0.019 on prose): the
engine is not run-to-run deterministic with the CPU computing part of the experts, while the kernel itself returns
the same bits launch after launch (`attn_prefill_gather_wmma_matches`). Against llama.cpp both kernels are equally
close. A passphrase placed at 35 % of a 32K and a 64K prompt was recalled in 3 of 3 runs with either kernel.

## Qwen4-35B-A3B on a 16 GB card

`Qwen4-35B-A3B-UD-Q4_K_XL` (36 GB in two files) does not fit in VRAM; most experts run on the CPU. On the RX 9070 XT,
`--ctx 8192 --mtp 0`, against `origin/main` of 2026-12-07 (prefill 4096, decode 64, two runs a row):

| | main | this branch |
|---|---|---|
| weights and state | 4348 MB | 3841 MB |
| experts resident | 4800 | 5051 |
| prefill, pp 4096 | 2427 tok/s | 2494 tok/s |
| decode, tg 64 | 76.2 tok/s | 91.8 tok/s |

Four changes carry the difference:

- The dense weights come from 64 MiB chunks instead of one `hipMalloc` each. `hipMalloc` rounds to 2 MiB, and Qwen4
  has 487 dense tensors under 2 MiB, so the one-each plan spent 4281 MB where Vulkan's spent 3715. The arena takes
  the tensors' own bytes; `STRATA_WEIGHT_ARENA=0` turns it off.
- The dense GEMV sizes its rows a warp by the card's CU count, about two blocks a CU, instead of fixed row thresholds.
  The old rule missed the small shapes: `hc_attn_up` 8192x256 Q8_0 runs 12.9/25.5/22.5/6.7/9.2 us at rows a warp
  1/2/4/8/16. The MoE GEMV follows the same rule, and its down projection keeps 2.
- The expert pools leave 16 MiB above `--vram-margin` for what is allocated after them (the cache's tables, the
  worker's mailbox, HIP's 2 MiB rounding of each buffer). Without it the after-load check failed by a few MB.
- `STRATA_KV_HOST=all` works on HIP as on CUDA ([USAGE.md](USAGE.md#kv-cache-in-host-ram)), which frees the cache's
  VRAM for experts. The cache is `hipHostMalloc` memory: a sparse layer only the GPU reads gets the non-coherent
  allocation (the GPU caches the pages; scattered reads cost 433-461 us a decode launch against 151-194), and a
  dense layer the CPU decodes stays coherent.

The warp reductions (`warp_sum`, `warp_max`, `warp_min` and the unsigned forms, `warp_sum_scatter`) are written out
with the xor offset as a template argument (`xor_lanes<M>` in `compat.h`): offsets 1 to 8 become a DPP `row_xmask`
move and 16 a `v_permlanex16`, where `__shfl_xor` goes through `ds_bpermute` and the LDS crossbar. Both are plain data
moves in the same order, so the output is bit-identical (also checked on gfx1151). Qwen4-35B-A3B at `--mtp 2`, three
rounds: decode +1.1 % after pp 512 and +2.0 % after pp 4096 (noise 0.4 %), prefill unchanged. The other
`__shfl_xor_sync` sites (softmax, flash attention, the `quant8` groups, top-k) still use `ds_bpermute`.

Decode with experts on the CPU leaves the GPU waiting in `moe_combine` until the worker's result is in. On gfx12 a
kernel launched before the combine reads the next layer's dense weights in that wait (its hyper-connection read, then
the mixer's projections, the first 48 MiB), one dword per 128-byte line, so they are in L2 and the 64 MB Infinity
Cache when that layer's GEMVs run. It returns at once when every expert of the token is resident and stops when the
worker's done flag shows up, so it does not delay the combine. Qwen4-35B-A3B UD-Q4_K_XL, `--mtp 2`, 6000 MB of expert
slots, three rounds, decode against no prefetch (noise 0.6 %; prefill unchanged):

| `STRATA_DENSE_PREFETCH` | decode after pp 512 | decode after pp 4096 |
|---|---|---|
| 48 (default) | +1.7 % | +2.3 % |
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

- `STRATA_DS_PIN=1` page-locks the experts in the mapped model file at load (93 tensors, 21.2 GB, 2.0 s). The pages
  stay locked in RAM until the model is unloaded, so it is off by default. Greedy output does not change.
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

A slab is a layer with all 128 experts in VRAM. The first row above is this older layout. Its decode, with
`bench --pp 512 --tg 64`, before and after changes to the expert split and the VRAM cache:

| | 18 slabs (desktop holds 3.3 GB) | 22 slabs (desktop idle) |
|---|---|---|
| before | 34.5 tok/s | 48.2 tok/s |
| after | 39.5 tok/s | 51.8 tok/s |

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

`STRATA_INK_PIN=1` page-locks the pooled experts in the mapped file (15.8 GB in 1.8 s): pp 4096 855 tok/s, decode
51-53. That much RAM stays locked while the model is loaded, so it is off by default.

### Faster kernels

By default HIP runs Inkling 2 on the faster attention and controller kernels. They sum in another order, so greedy
text can differ from the older kernels and from Vulkan at a near tie. `--fixed-experts` keeps the older kernels.
`STRATA_DS_FAST_KERNELS=0` selects the older kernels, and `1` the faster ones under `--fixed-experts` too.

On WMMA cards `STRATA_DS_ATTN_WM=1` runs the prompt attention as `ink_attn_prefill_128_wm` and
`STRATA_DS_ATTN_G3=1` the decode attention as `ink_attn_128_g3` (three query heads sharing a KV head in one block),
with the decode chunk partials merged warp-strided (`ink_attn_merge_ws`). Both run the `q8` cache format on either
side, so `--kv` pairs like `f16-q8` and `q8` work with them: q8 K rows ride through shared memory as packed 8-byte
units and are expanded there, halving the KV memory for 1038 pp / 48.1 tok/s against f16's 1200 / 50.4. The two sum
in another order than the kernels before this RDNA3 work, and the default path must not change greedy output, so
both are opt-in: unset, greedy text and speed stay as they were. With both on, `Inkling-2-Mini-GSQ-RCO-GGUF:IQ3_S`
on a 7800 XT gains with the context length (`bench --pp 512,4096,20480 --tg 64`, means; prefill / decode tok/s):

| | pp 512 | pp 4096 | pp 20480 |
|---|---|---|---|
| off (default) | 1256 / 58.3 | 1501 / 52.4 | 811 / 42.4 |
| both on | 1258 / 60.5 | 1693 / 57.3 | 1460 / 52.8 |

Turn them on for long prompts and long contexts: +13% prefill and +9% decode at 4096, +80% and +25% at 20480.

`bench --pp 512,4096 --tg 64`, alternating runs with a browser open on the desktop:

| | pp 4096 | decode |
|---|---|---|
| older kernels | 701, 908, 1001 tok/s | 51-62 tok/s |
| faster kernels | 1531, 1648, 1686 tok/s | 52-66 tok/s |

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
| the same, with the launch-count fusions of this release | | 39 | |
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

## Switches

Environment variables for tests and tuning.

| Variable | What it does |
|---|---|
| `STRATA_HIP_WMMA=0` | CUDA cores instead of matrix cores in prefill, and the f16 GEMM instead of the int8 WMMA. Prefill at pp 1024: 737 tok/s, against 1684. |
| `STRATA_HIP_RDNA2=1` | Enable int8 prefill and wave32 QSA gather on gfx1030..gfx1032. This can change greedy output. `STRATA_NO_DP4A=1` disables both. |
| `STRATA_MMQ=types` | The weight types the dense int8 prefill GEMM keeps for. Empty is the f16 GEMM for all. |
| `STRATA_Q6K_REPACK=1` | Dense Q6_K weights are repacked to int8 in a scratch of at most 34 MB before the int8 prefill GEMM. No effect on RDNA4, whose default is faster. Same output; prefill about 1.5-2.5 % faster on Qwen3.8-Flash-Next, +34 MB VRAM. |
| `STRATA_DS_ARENA=0` | DeepSeek-style models (NemoChonk, GigaChat 4, ...) on HIP: one allocation per cached expert matrix, dense matrix (those over 16 MiB always have their own) and small per-layer vector, instead of shared 64, 64 and 4 MiB chunks. Each allocation rounds up to 2 MiB. |
| `STRATA_HIP_GRAPH=0` | Runs the forward every time. By default it is captured (+5% decode). |
| `STRATA_NO_GRAPH=1` | Turns capture off for both GPU backends. |
| `STRATA_HIP_SYNC=1` | Waits after every launch, so a hardware exception names its kernel. |
| `STRATA_HIP_DPP=0` | The warp reductions shuffle through `ds_bpermute` again instead of DPP and `v_permlanex16`. Same output, decode 1-2 % slower. |
| `STRATA_DENSE_PREFETCH=N` | gfx12: MiB of the next layer's dense weights read while the combine waits for the CPU experts (default 48, `0` off). |
| `STRATA_HIP_TRACE=1` | Prints every launch before it goes out (grid, block, shared memory). |
| `STRATA_KPROF=1` | Times every launch (no capture, one wait per launch) and prints the per-kernel table at exit. |
| `STRATA_HIP_BLOCKING=1` | The host sleeps while it waits for the GPU instead of spinning one core. CPU time of a bench 18.0 s to 4.3 s, decode 0.3-0.9 tok/s slower on Strix Halo. |
| `STRATA_FIXED_EXPERTS` | Same as `--fixed-experts`. |
| `STRATA_QSA_GATHER=N` | QSA prefill: from N prompt positions on, the selected cells go through the gather kernel instead of the tile sweep (default 8K, `0` off). 1.85x at 120K, 4-5% behind at 8K. Not with a turbo K/V cache. |
| `STRATA_QSA_GATHER_WMMA=1` | The QSA prefill gather runs the WMMA kernel instead of the fp32 one (gfx12, f16 or q8 cache, head_dim 256). Prefill 12-14 % faster at 16-32K; output not bit-identical. |
| `STRATA_HIP_FP8_GEMM=1` | Prompt GEMMs of MXFP8 matrices run on the E4M3 matrix cores with the activations rounded to E4M3 (gfx12). Applies to every MXFP8 matrix; output not bit-identical. |
| `STRATA_CUDA_QSA_GATHER=N` | Experimental CUDA-only QSA gather opt-in: from prompt position N on, eligible selected cells use the gather kernel. Unset or `0` preserves masked attention. `65536` is a measured starting threshold for Qwen4 GSQ on Ampere; measure other models and GPUs before use. `auto` resolves the model's QSA `idx_top_k` times `STRATA_CUDA_QSA_GATHER_FACTOR` with checked arithmetic; a missing top-k or overflow keeps gather off. All stored KV formats, TurboQuant K/V included. |
| `STRATA_CUDA_QSA_GATHER_FACTOR=N` | The `auto` multiplier (default 50). A starting heuristic from Ampere/Qwen4 measurements, not a cross-GPU law; a numeric `STRATA_CUDA_QSA_GATHER` keeps precedence over it. |
| `STRATA_QSA_PAR=N` | QSA decode: from N positions on, a step selects its blocks with 5 short launches spread over the card instead of one block a row (default: every step whose rows select, `0` off). Same cells; the select goes from 87 us to 20 us at 229K positions. |
| `STRATA_MAP_EXPERTS=1` | Integrated GPU: the kernels read every expert in place from the mapped model file. No expert copy in device memory. A model larger than RAM falls back to the pool. See [Integrated GPUs](#integrated-gpus). |
| `STRATA_DS_GPU_EXPERTS=N` | Weight budget in GB (plain weights and expert cache). |
| `STRATA_DS_CPU_SHARE=X` | Fixes the CPU's share of the experts that miss the cache. |
| `STRATA_DS_PROF=1` | Prints timers of the forward (route, experts, attention). |
| `STRATA_DS_CHUNK=N` | GigaChat 4: prompt chunk in tokens. |
| `STRATA_DS_PIN=1` | GigaChat 4: page-locks the routed experts (about 21 GB of RAM). |
| `STRATA_MLA_SIMT=1` | GigaChat 4: MLA prompt attention on the one-wave-a-head kernel. |
| `STRATA_IDX_WMMA=1` | GigaChat 4: prompt indexer scores on the matrix cores. |
| `STRATA_GIGA_CPU_ATTN=1` | GigaChat 4: MLA attention on the CPU. Output matches the GPU until the first near-tie. |
| `STRATA_DS_FAST_KERNELS` | Inkling 2: `0` older kernels, `1` faster kernels. |
| `STRATA_CTRL_TILE=0`, `STRATA_DS_ATTN_OLD=1`, `STRATA_DS_ATTN_KP4=1` | Inkling 2: per-kernel overrides. See [USAGE.md](USAGE.md). |
| `STRATA_DS_ATTN_G3=1`, `STRATA_DS_ATTN_WM=1` | Inkling 2 on WMMA cards: GQA-combined decode and WMMA prefill attention. Off by default; the win grows with context, +80% pp / +25% decode at 20k. |
| `STRATA_INK_SLABS=1` | Inkling 2: slabs, and a pool only for the layers they leave out. |
| `STRATA_INK_PIN=1` | Inkling 2: page-locks the pooled experts. |
| `STRATA_DS_PF_TOKENS=N` | Inkling 2: rows of a prompt chunk. |
| `STRATA_RPW`, `STRATA_RPW_MOE`, `STRATA_RPW_DENSE` | GEMV rows per warp: all, MoE or dense. |
| `STRATA_GEMV_BLOCK`, `STRATA_GEMV_BLOCK_MOE`, `STRATA_GEMV_BLOCK_DENSE` | Threads per block of the integer GEMV. |
| `STRATA_GEMV_LOADW` | Load width of the GEMV kernels, `0` or `1`. |

### CUDA QSA gather numerics

The opt-in CUDA gather and the default masked/tile attention are not expected to be byte-identical. Gather retains Q
and softmax weights in FP32 and sums in a different order; the masked tensor-core path rounds those operands to
FP16 for its MMAs. This can change low-order values and eventually a greedy token choice. With
`STRATA_CUDA_QSA_GATHER` unset or zero, dispatch stays on the masked route. The CUDA test
`cuda_qsa_gather_matches_masked_attention_at_sparse_and_causal_boundaries` compares both routes at sparse-selection
and causal/chunk boundaries and currently requires relative RMS error below 0.02 and maximum absolute error below
0.01. `cuda_qsa_gather_turbo_pairs_match_masked_attention` does the same for TurboQuant K, V and K+V against the
masked route. This is a numerical tolerance check, not a claim of bitwise parity.

## Credits

The compatibility shim `src/hip/compat.h` follows the structure and several implementations of
`include/strata/hip_compat/intrinsics.hpp` from the Strata project (MIT, (c) 2025 Niko1221,
https://github.com/Niko1221/Strata).

`attn_prefill_gather_wmma` in `src/cuda/kernels.cu` follows the design of hipfire's
`indexed_attention_gathered_wmma_f16_gfx1201` (Apache-2.0, https://github.com/warpfront/hipfire).

Strata also has prompt attention on the matrix cores (`src/kernels/cuda/qsa_prompt_attn.cu`) and a chunked gated
delta-rule scan (`gdn_chunk.cu`, `gdn_tc.cuh`, `gdn_wmma12.inc`). The matrix-core attention in this backend was
written independently and matches that work in a different design. The chunked scan was measured and not ported.
