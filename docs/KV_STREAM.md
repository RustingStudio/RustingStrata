# Paged KV streaming (`--kv-stream`)

With `--kv-stream`, full-attention layers keep a pool of 256-token pages in VRAM and move older pages to host RAM.
The pool and its transfer buffers still need to fit on the card. The option is off by default.

CUDA, Vulkan and HIP have paged kernels. Metal keeps contiguous caches. The main engine tries to pin the host
store after loading succeeds. Inkling 2 and devices that decline registration use staged copies.

## How it works

- **Paged layers only.** Full-attention layers take their KV from the pool; recurrent and DeltaNet layers keep
  their fixed state. The MTP draft head keeps its own contiguous cache by default — `--mtp` composes with
  `--kv-stream` — unless `--kv-stream-mtp` pages it too.
- **Stream-ins ride the copy engine** in the background, so copying a page in does not stall the model.
- **QSA models qualify.** Selection masks and page tables drive the same kernels.
- **KV formats** f16, q8, q4 and q2 (`--kv`); the turbo modes are not paged yet (below).
- **Fallbacks are loud.** With `--parallel` slots, a draft model without an MTP head, host-KV layers or a turbo
  mode — or a pool that does not fit — the run says so and uses the contiguous caches. The per-run memory line
  prints the KV total and both resident caps.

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

The HIP runs need a `libamdhip64` carrying [ROCm/rocm-systems#16099](https://github.com/ROCm/rocm-systems/pull/16099);
see [HIP.md](HIP.md#requirements).

Correctness first: the paged store and the paged attention kernels are bit-exact against the contiguous
ones on Vulkan; on HIP they match within last-bits FMA-contraction drift. End to end, a whole model run
produces the same prompt logits and the same greedy tokens paged or contiguous, and `serve` stays on the
paged pool for multi-turn chats, with and without `--mtp 2` — no fallback, no panics.

On this card HIP held a third to a half more prefill than Vulkan at 64K and 128K, where Vulkan's
own prefill collapses to about a third of its 16K rate; that is the depth the pool exists for. The
12-cell budget sweep behind it, with the noise floor, is in
[dev/benchmarking.md](dev/benchmarking.md#paged-kv-budget-sweep).

Live, the paged path on Qwen4-35B-A3B-GSQ-RCO-IQ3_S at `--ctx 524288` decoded 47 tok/s against 31
tok/s stock, +51%:

```bash
rustingstrata serve --model <file> --ctx 524288 --mtp 2 --ple --kv-stream \
  --kv-resident-mib 512 --kv-resident-mib-decode 2048 --vram-margin 1024 --chunk 2048
```

## Not paged yet

These fall back to the contiguous cache and say so: turbo KV modes, DeepSeek MLA, Inkling 2's
sliding-window layers and graphed decode, `--llama-numerics`, Vulkan's non-coop tiled prefill
kernel, and multi-slot or image/batch-row prefill. The kernels involved are in
[dev/internals.md](dev/internals.md).