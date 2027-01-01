# HIP measurements on RX 9070 XT

See the [HIP guide](../HIP.md#requirements) for driver and runtime requirements.

## Speed

One process each. Other backends and cards are in [BENCHMARKS.md](../BENCHMARKS.md).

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

| pp | HIP | Vulkan | HIP, everything on the vector units (`STRATA_HIP_WMMA=0`) |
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
slab, each rounded up to the 2 MiB that `hipMalloc` hands out. Without that room the post-load check refuses the margin
and the load halves the chunk down to 256 and fails. Now `--chunk dynamic` holds a 16384-token buffer for Qwen4-35B-A3B
at `--ctx 36864 --vram-margin 3000`. Qwen4-35B-A3B UD-Q4_K_XL,
`--mtp 2`, 3 GB margin, automatic expert budget, `STRATA_MLOCK_EXPERTS=1`, three rounds of two reps, against the
default `--chunk 4096`:

| | pp 1K | pp 16K | pp 32K |
|---|---|---|---|
| prefill | +6.2 % | +21.7 % | +26.7 % |
| decode, the 128 tokens after the prompt | -6.0 % | -2.5 % | +0.1 % |

Decode after a prompt is slower while the experts the buffer pushed out come back to the pools. The expert hit rate is
2.3 points higher, and the host copy of the pushed-out experts costs 4.7 GB of RAM. A fixed `--chunk 8192` gains about
as much prefill but decodes 8 % slower, since its buffer keeps the slots all the time.

Prefill runs on the int8 matrix cores wherever the card has them, which beats the f16 GEMM on every card checked.
Ternary Bonsai 2 9B Q2_0, prefill 512 / 4096, `--mtp 0`:

| | pp 512 | pp 4096 |
|---|---|---|
| int8 WMMA | 3295 tok/s | 3196 tok/s |
| f16 GEMM (`STRATA_MMQ=`) | 2589 tok/s | 2338 tok/s |

Qwen4-35B-A3B UD-Q4_K_XL on the same card: 1959 / 1873 tok/s (pp 4096 / 16384) against 1839 / 1767. Decode is
unchanged (it runs the int8 GEMV-N, not this GEMM), and so are MTP and DFlash.


`STRATA_MMQ=` (empty) forces the f16 GEMM for every type; `STRATA_MMQ=q4_k,q6_k` names the types that keep it. The
int8 path needs a multiple of 128 columns, and a card with an int8 branch: gfx11/gfx12 with `STRATA_HIP_WMMA` on
(8-bit WMMA), or gfx1030..gfx1032 with `STRATA_HIP_RDNA2=1` on the native `__dp4a` (`v_dot4_i32_i8`; `STRATA_NO_DP4A=1` keeps the f16 GEMM).

`STRATA_QSA_GATHER_WMMA=1` (gfx12, an f16 or q8 K/V cache, head_dim 256, up to 16 query heads a KV head) runs the QSA
prefill gather on the f16 matrix cores instead of in fp32: about 12-14 % faster prefill at 16K-64K positions and
decode within noise. The output is not bit-identical, so it is off by default, and a q4, q2 or turbo cache keeps the
fp32 gather either way.
