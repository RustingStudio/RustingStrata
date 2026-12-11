# Paged KV streaming (`--kv-stream`)

The KV cache of a long context does not have to fit in VRAM. With `--kv-stream`, the full-attention
layers' KV lives in a VRAM-resident pool backed by a pinned host-RAM store: pages (256 tokens) move
between the two over the copy engine while compute runs, so a context far larger than VRAM runs
without OOM. Off by default — with it off, nothing about the output or the memory layout changes.

It works on the Vulkan and the HIP backend ([HIP.md](HIP.md)). The CUDA backend has the launchers for all six paged
ops (the pool store, the decode and prefill attention, and Inkling 2's clip, decode and prefill) and compiles the paged
kernels; they have not been run on an NVIDIA card yet — this repository's development box has no CUDA device.

## How it works

- **Paged layers only.** The model's full-attention layers take their KV from the pool; recurrent and
  DeltaNet layers keep their fixed state. The MTP draft head (`--mtp`) keeps its own contiguous cache by
  default — `--mtp` composes with `--kv-stream`, and the graphed head decodes faster at 450K+ context —
  but `--kv-stream-mtp` pages it into the pool as one more logical layer, saving its full-context cache
  (~512 MB at ctx 524288 q8 hd 256) for the expert cache.
- **Two model families.** `gpu_model` (the dense/MoE Qwen family) and Inkling 2 both drive the pool. Inkling 2's
  full-attention layers page on all three backends: its clip + store, decode and prefill attention. A paged
  Inkling 2 layer runs outside the execution graphs — paging the decode inside them (`ink_attn_paged_pos`) is a
  perf follow-on — and the sliding-window (SWA) layers stay contiguous, since their `kc_new`/`vc_new` staging has
  no place in the pool.
- **Stream-ins ride the copy engine.** A page the context needs but VRAM does not hold is DMA'd
  host→device into a ring slot on a side queue, ordered against compute with GPU-side event waits, so
  the transfer overlaps the kernels instead of stopping them. Two ping-pong ring banks are shared by
  the layers alternately (even layers bank 0, odd bank 1), so a layer's stream-in never writes the bank
  another layer's attention is still reading.
- **Two resident budgets.** The pool is sized to the larger of the prefill and decode budgets; prefill
  keeps the smaller of the two as its active cap. During decode, the pages the previous ubatch attended
  are promoted into the pool's free slots at placement time (selection moves slowly between steps), and
  demoted again when a prefill runs. The host store keeps every evicted page, so a re-promoted page
  comes back with its cells, not zeros.
- **QSA models qualify.** Each layer streams its selected pages into the ring slot just before its
  attention; the selection masks and the page tables drive the same kernels.
- **KV formats.** f16, q8, q4 and q2 (`--kv`); the turbo modes are not paged yet — the paged store has no
  WHT rotation on CUDA/HIP, and Vulkan's turbo is refused outright (see below).
- **Fallbacks are loud.** With `--parallel` slots, a draft model without an MTP head, host-KV layers or
  a turbo mode — or a pool that does not fit — the run says so and uses the contiguous caches. The
  per-run memory line prints the KV total and both resident caps, so the accounting is visible.

## Parameters

| Flag | Env equivalent | What it does |
|---|---|---|
| `--kv-stream` | `STRATA_KV_STREAM=1` | Turns the paged path on. Off by default. |
| `--kv-resident-mib N` | `STRATA_KV_RESIDENT_MIB=N` | VRAM MiB the pool keeps resident for prefill. `0` = auto-size from free VRAM. A nonzero value also turns `--kv-stream` on. |
| `--kv-resident-mib-decode N` | `STRATA_KV_RESIDENT_MIB_DECODE=N` | VRAM MiB kept resident for decode. The pool grows to `max(prefill, decode)`; prefill keeps the smaller active cap. Also turns `--kv-stream` on. |
| `--kv-stream-mtp` | `STRATA_KV_STREAM_MTP=1` | Pages the MTP draft head's KV into the pool too (it keeps its contiguous cache by default — faster at 450K+ context). Saves the head's full-context cache (~512 MB at ctx 524288). Also turns `--kv-stream` on. |

The budgets trade KV residency against the expert cache: every MiB the pool takes is a MiB the expert
cache does not get, and decode-time promotion traffic rides the same copy engine the expert stream-ins
use. The sweet spot depends on the model and the context — the results below are one card's view.

## Results — RX 9070 XT (gfx1201, wave32, 16 GB, ROCm 10.2)

The HIP runs need a `libamdhip64` carrying [ROCm/rocm-systems#16099](https://github.com/ROCm/rocm-systems/pull/16099):
stock runtime builds of the 10.x line compiled with AVX code allocate the over-aligned `roc::VirtualGPU` with the
16-byte heap default and take a general protection fault at the process's first stream creation — before any work —
and the backend creates two streams at startup. The card here runs a patched build (installed 2026-12-08) with that
fix; the numbers below are with it.

Correctness first: the paged store and the paged attention kernels are bit-exact against the contiguous
ones on Vulkan; on HIP they match within last-bits FMA-contraction drift (separate kernel
instantiations), and an addressing error would be orders of magnitude past that tolerance. End to end,
a whole model run produces the same prompt logits and the same greedy tokens paged or contiguous, and
`serve` stays on the paged pool for multi-turn chats, with and without `--mtp 2` — no fallback, no
panics.

Speed, clean-GPU sweeps on Qwen4-35B-A3B (q8 KV, 128 generated tokens, one rep per cell — single reps
carry roughly ±20% noise):

| Context | Prefill, HIP vs Vulkan | Decode |
|---|---|---|
| 16K | HIP wins 8/12 budgets (1641–2454 vs 1090–2023 tok/s) — the noisy end | HIP wins 7/12; with a 512 MiB decode budget it wins every length |
| 64K | HIP wins 12/12 (+17–55%; 1214–1593 vs 916–1203 tok/s) | narrow; Vulkan keeps a small edge at ≥1024 MiB decode budgets |
| 128K | HIP wins 12/12 (+40–56%; 993–1093 vs 663–727 tok/s) | mixed, mostly ties; HIP wins the small-budget corner |

At 128K Vulkan's prefill collapses to about a third of its 16K rate while the paged path holds about
half of it — that is the context the pool exists for. The 256 MiB resident / 512 MiB decode corner wins
5 of 6 cells for HIP outright (only its 16K prefill loses). The same shape shows on the IQ4_XS
quantization: HIP ahead at 64K in 8 of 9 budgets.

The stream-in machinery stays out of the way: HIP's stream-ins run about twice as fast as Vulkan's and
cost under 0.3% of the layer time at every length (128K: 213–275 ms against ~125 s of layers; Vulkan:
380–542 ms against ~190 s).

Live, the paged path serving this repository's own assistant (Qwen4-35B-A3B-GSQ-RCO-IQ3_S, ctx 524288,
`--mtp 2 --ple --kv-stream --kv-resident-mib 512 --kv-resident-mib-decode 2048 --vram-margin 1024
--chunk 2048`) decoded 47 tok/s against 31 tok/s stock — +51% — with the long-session decay curve
flattening instead of steepening.
## Not paged yet

- **TurboQuant** (`--kv turbo4`/`turbo3`/`turbo2`). The paged store keeps K/V WHT-rotated and the attention
  inverse-rotates its output; CUDA/HIP's `kv_store_paged` has no rotation, and Vulkan's turbo path is refused
  outright (`STRATA_VK_TURBO=1` opens it for tests) because it gave wrong text on Qwen3-4B and its hd 128
  prefill wants 64000 B of shared memory. `gpu_model` therefore falls back to the contiguous caches under a
  turbo mode, and says so.
- **DeepSeek MLA.** `src/deepseek` drives absorbed `mla_attn` over contiguous f16 latent rows; there is no pool
  layout or paged kernel for it.
- **Inkling 2's SWA layers and graphed decode.** Sliding-window layers keep their contiguous caches, and a paged
  layer runs outside the execution graphs.
- **llama numerics** and the tiled non-coop prefill kernel (Vulkan's `attn_prefill_dp`) reject the paged path.
- **Shapes**: multi-slot decode (`step_rows`), image/batch-row prefill, DFlash and an external draft model.
