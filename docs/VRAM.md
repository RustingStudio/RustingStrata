# Keeping VRAM free with `--vram-margin`

`--vram-margin` is the amount of VRAM, in MB, that a run leaves free on each GPU for everything else on the card: the
desktop's framebuffers, a browser, a second model. When a run takes that memory, the compositor fails to pin its
framebuffer and the display drops frames or freezes; the driver log shows `Failed to pin framebuffer`. The margin is a
floor: no allocation of the process may leave less than that much VRAM free.

```bash
rustingstrata serve --model Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --gpu --backend hip --vram-margin 3000
```

This document describes the behaviour the flag is meant to have on every engine and backend, and how far each one is
from it. "Status and the work, case by case" lists what is done and what is open.

## Choose a margin

Free VRAM is measured with the desktop and other processes already counted (see "How each backend measures free
VRAM"), so the margin does not have to hold what the desktop uses now. It holds what other programs may still
allocate while the run is going: a browser tab, a game, the compositor's buffers for a new window.

- A GPU that drives no display needs only a small margin; 256 MB keeps more experts resident than the default, and
  128 MB runs out of memory (`docs/USAGE.md`).
- A GPU that drives the desktop needs room for the desktop to grow. On the RX 9070 XT the desktop used 1.6-1.8 GB
  during the measurements below, which ran at 1024 and 3000 MB; how much growth a desktop needs has not been measured.
- The default stays 512 MB.

The margin is per device. One value applies to every device; `512,256` gives one per device in `--device` order;
`0:512,1:256` gives one per GPU index.

## What the margin covers

Every engine places two kinds of allocation on the card.

The **budget** is the memory an engine sizes to what is free: the expert cache of a MoE model, the expert pool of
Inkling 2, the weight budget of the `deepseek::mat` models. An engine fills it on purpose, so it has to subtract the
margin when it computes it.

Everything else is allocated **outside the budget**: the K/V cache and its growth, recurrent state, prompt scratch,
staging buffers, graph memory, a vision encoder's weights. Some of it is allocated before the budget is computed and is
already counted; some of it comes later, during the first long prompt or when the K/V cache grows. The part that comes
later is the **reserve**: an engine has to leave it free when it sizes the budget, in addition to the margin.

The rule has two halves:

1. Each engine computes its budget as free VRAM minus the margin minus its reserve. With a correct reserve, the run's
   peak stays below total minus margin and nothing is refused.
2. Each backend refuses an allocation of 1 MiB or more that would leave less than the margin free
   (`Backend::set_vram_margin`). The refusal is an `out of memory` error, the same one the driver returns, so every
   existing fallback handles it. This half catches whatever a reserve underestimates, including paths no budget knows
   about.

Allocations under 1 MiB are not checked: they are short-lived scratch, and each check costs a driver query.

## What happens when an allocation would cut into the margin

A refused allocation takes the path a driver out-of-memory error takes on that call site. The paths that exist today:

| where | on refusal |
|---|---|
| main engine expert cache (`expert_cache.rs`) | retries 2% smaller, or at free minus margin when that is lower, until it fits |
| main engine load (`Engine::runner`) | halves the prefill chunk down to 512 and loads again, then fails with a hint |
| `deepseek::mat` scratch, staged experts, batched matmuls | runs that operation on the CPU |
| `deepseek::mat` K/V and DeltaNet state (`rows_on`, `gdn_prompt`) | frees least recently used expert slots (`Dev::release`) and retries once |
| Inkling 2 K/V growth (`device.rs`) | frees cache entries, then the pool, then whole expert layers |
| main engine K/V growth (`kv_resize`) | fails the request: "no VRAM to grow a slot's KV cache" |
| HIP graph capture | runs the forward without a graph from then on |
| vision encoder | reports it once and runs the encoder on the CPU for the rest of the run |

A refusal on a CPU-fallback path is correct but slow. When a weight budget fills the card up to the margin, the prompt
scratch outside the budget is refused and that part of the prefill runs on the CPU. The fix is a reserve, not a smaller
margin.

## How each engine sizes its budget

The main engine (`GpuModel`, every architecture outside `config::OWN_ARCHS`) allocates the weights, the K/V cache for
`--ctx`, the recurrent state and the prompt scratch first, and sizes the expert cache to what is left minus the margin
(`gpu_model.rs`, `free1 - vram_margin`). Its reserve is therefore only what grows later: K/V growth past the initial
`--ctx` and graph memory.

The models in `config::OWN_ARCHS` (DeepSeek, GLM, Gemma 4, Hy4, Kolibri, GigaChat 4, Raon, Inkling 2) run on
`deepseek::mat::dev`. It sizes a weight budget for plain weights and the expert cache when the GPU opens, as a fraction
of free VRAM (`STRATA_DS_GPU_FRACTION`) or an absolute size (`STRATA_DS_GPU_EXPERTS`), capped at free minus margin
minus the architecture's reserve (`dev::set_reserve`, from `reserve_for(arch, ctx, chunk)` at the architecture's
entry). Its K/V, state and prompt scratch all come later: the reserve is what leaves them room. Gemma 4, Kolibri and
Raon have measured reserves ("The measured reserves"); DeepSeek, GLM, Hy4 and GigaChat 4 return 0, so the fraction
is their only reserve. Inkling 2 adds a pool sized after its state, with its own floor.

| engine | budget today | allocated outside it, later | reserve today |
|---|---|---|---|
| main engine | expert slots: free after load minus margin | K/V growth, graphs | none needed for the initial `--ctx` |
| DeepSeek | 80% of free, 95% on a card with 8 GB or more free | MLA K/V, prompt scratch, staged experts | 5 to 20% of free, plus `reserve_for`: 0 for now |
| GLM | 90% of free | K/V, prompt scratch | 10% of free, plus `reserve_for`: 0 for now |
| Gemma 4 | 90% of free | K/V, prompt scratch | 10% of free, capped by `reserve_for`: 80 MiB + 80 KiB a chunk token |
| Hy4 | 80% of free | K/V, prompt scratch | 20% of free, plus `reserve_for`: 0 for now |
| Kolibri, Raon | 80% of free | K/V, prompt scratch | 20% of free, capped by `reserve_for`: see "The measured reserves" |
| GigaChat 4 | 80% / 95% of free | MLA K/V and indexer keys, DeltaNet state, prompt scratch, indexer scores | 5% of free on a 16 GB card, about 0.8 GB, plus `reserve_for`: 0 for now; what it needs is not yet measured (see below) |
| Inkling 2 | weight budget 60% / 90% of free; pool after the state | K/V growth | pool floor of `margin + max(512 MB, state)`; `reserve_for` is 0 for it |

The reserve a `deepseek::mat` model needs depends on the chunk and the context, so a per-architecture estimate takes
the form `fixed + per_chunk_token * chunk + per_context_token * ctx`, measured as the process's own VRAM less a full
budget (`deepseek::mat::reserve_for`; "The measured reserves" gives the method and the numbers). GigaChat 4 also
has a term per chunk token per context token for its indexer scores. Its numbers are not measured yet:
#174 (GigaChat 4 prefill on the card) is merged, and it changed which scratch buffers the prefill allocates, so the
reserve has to be measured on a build that has it.

## How each backend measures free VRAM

The margin is only as good as the free figure it is compared with. Each backend measures it differently.

| backend | free VRAM | counts other processes | floor in `alloc` |
|---|---|---|---|
| HIP | `min(hipMemGetInfo, sysfs total - used + own frees of the last second)` | yes, through sysfs | yes |
| CUDA | `cuMemGetInfo` | yes | yes (not yet run on a CUDA card) |
| Vulkan | `VK_EXT_memory_budget` heap budget minus usage; without the extension, heap size minus own buffers | with the extension | yes, except on an iGPU (device-local falls back to host memory there) |

On HIP, `hipMemGetInfo` does not count the desktop, so the backend takes the smaller of it and the driver's sysfs
counter. That counter keeps a freed buffer as used for up to half a second: in a probe that freed 6 GiB, sysfs reported
the memory as used immediately after `hipFree` and as free 0.5 s later, while the process's own `fdinfo` count dropped
at once. Without a correction, a pool that frees a failed attempt and retries sees its own memory as taken; the Qwen
expert pool shrank from 7.1 GB to 2.2 GB that way. The backend therefore adds back what it freed in the last second.

Some allocations bypass `alloc` and so bypass the floor: on HIP two small buffers at start-up (32 KiB and at most
2 KiB; the `q8` regrow takes `check_floor` itself) and the device memory the runtime takes for each instantiated graph (up to `GRAPHS_MAX`, 32, kept at once); on
Vulkan the 4 MiB `XQ` buffer at start-up and the small mailbox buffers in BAR memory (its 64 MiB staging buffer is in
host memory and takes no VRAM). `dev::open` sets the margin before it allocates its 56 MB
of `deepseek::mat` scratch per device, so that scratch is checked. The vision encoder opens its own backend instance; it sets that
device's margin on it before its first allocation (item 11). On CUDA the lazily grown buffers (`xh`, `sk`, `skc`,
`gd`, the rope table, the `q8` regrow) call `stream.alloc_zeros` directly and take the same floor check themselves
(`Gpu::check_floor`); `skc` (2 KiB) is under 1 MiB and so is not checked, as `alloc` itself would skip it.

## Status and the work, case by case

Measured on an RX 9070 XT (16 GB, HIP, desktop on the same card) with the branch `vram-margin`. The limit is total
VRAM minus margin; the peak is the driver's counter, desktop included.

| run | margin | peak / limit | result |
|---|---|---|---|
| Qwen3.6-35B-A3B, pp 4096 | 3000 MB | 12.3 / 13.0 GiB | 1986 tok/s prefill, 98 decode, expert slots 7.1 GB |
| Qwen3.6-35B-A3B, pp 4096 | 1024 MB | 14.6 / 14.9 GiB | 2261 tok/s prefill, 101 decode, expert slots 8.9 GB |
| Qwen3.8-Flash-Next UD-IQ4_XS (`qwen4exp`), pp 2048, `main` | 3000 MB | 13.4 / 13.0 GiB | 176 tok/s prefill, 23.6 decode, expert slots 5.4 GB; margin not held |
| Qwen3.8-Flash-Next UD-IQ4_XS, pp 2048 | 3000 MB | 12.4 / 13.0 GiB | 184 tok/s prefill, 24.0 decode, expert slots 4.7 GB |
| Qwen3.8-Flash-Next UD-IQ4_XS, pp 2048, `main` | 1024 MB | 15.0 / 14.9 GiB | 189 tok/s prefill, 28.2 decode, expert slots 7.3 GB |
| Qwen3.8-Flash-Next UD-IQ4_XS, pp 2048 | 1024 MB | 14.2 / 14.9 GiB | 185 tok/s prefill, 25.3 decode, expert slots 6.5 GB: the 90% retry steps leave 0.7 GiB unused |
| Qwen3.8-Flash-Next UD-IQ4_XS, pp 2048, before item 7a, another run | 1024 MB | 14.8 / 14.9 GiB | 134 tok/s prefill, 14.7 decode, expert slots 6.2 GB |
| Qwen3.8-Flash-Next UD-IQ4_XS, pp 2048, item 7a, run right after | 1024 MB | 14.8 / 14.9 GiB | 136 tok/s prefill, 14.7 decode, expert slots 6.8 GB after one 2% step |
| Inkling 2 Mini UD-Q4_K_XL, pp 4096, `main` | 3000 MB | 14.1 / 13.0 GiB | 1243 tok/s prefill, 41.8 decode; margin not held |
| Inkling 2 Mini UD-Q4_K_XL, pp 4096 | 3000 MB | 12.3 / 13.0 GiB | 1233 tok/s prefill, 38.6 decode |
| Inkling 2 Mini UD-Q4_K_XL, pp 4096, `main` | 1024 MB | over 15.2 / 14.9 GiB | stopped by the watchdog at 15.2 GiB |
| Inkling 2 Mini UD-Q4_K_XL, pp 4096 | 1024 MB | 14.2 / 14.9 GiB | 1376 tok/s prefill, 47.0 decode |
| Gemma 4 26B-A4B UD-Q4_K_XL, pp 4096, `main` | 3000 MB / 1024 MB | over 15.2 GiB at both | stopped by the watchdog |
| Gemma 4 26B-A4B UD-Q4_K_XL, pp 4096, `STRATA_DS_GPU_FRACTION=0.6`, `main` | 3000 MB | 15.1 / 13.0 GiB | 72 tok/s prefill, 15.8 decode; 5 GiB outside the weight budget |
| Gemma 4 26B-A4B UD-Q4_K_XL, pp 4096, `STRATA_DS_GPU_FRACTION=0.6` | 3000 MB | 13.0 / 13.0 GiB | 71 tok/s prefill, 12.1 decode |

The two item 7a rows ran back to back while another process read the drive, so their speed is lower than the rows
above; only their difference counts. On Vulkan (RADV, Mesa 26.0), at 3000 MB:

| run | peak / limit | result |
|---|---|---|
| Qwen3.8-Flash-Next UD-IQ4_XS, pp 2048, `main` | 13.0 / 13.0 GiB | 106 tok/s prefill, 11.4 decode |
| Qwen3.8-Flash-Next UD-IQ4_XS, pp 2048 | 13.0 / 13.0 GiB | 122 tok/s prefill, 12.0 decode |
| Inkling 2 Mini UD-Q4_K_XL, pp 4096, `main` | over 15.2 / 13.0 GiB | stopped by the watchdog |
| Inkling 2 Mini UD-Q4_K_XL, pp 4096 | 13.0 / 13.0 GiB | 407 tok/s prefill, 27.1 decode |

The main engine already held the margin on Vulkan, because the memory budget there counts the desktop. Inkling 2 has
no expert pool on Vulkan: its expert layers are preloaded as slabs, which on one card kept only 384 MiB free, so the
floor refused its prompt scratch until the slabs left `margin + state` free (`device.rs`).

The Gemma 4 rows show the margin holding, not the speed it costs: Gemma 4 on the HIP backend is broken for now
(prefill slower than Qwen3.6-35B-A3B, which it should beat), as GigaChat 4 is on `main`.

The margin holds on HIP for the main engine and for Inkling 2, at the speed of `main` give or take the expert slots
they no longer take from the desktop (item 7a). Without item 6, Inkling 2 at 3000 MB ran at 64 tok/s prefill: its pool
filled the card to the margin, the first 120 MiB prompt scratch was refused, and every chunk after it took the host
path. Each item below is one change that can be reviewed on its own:

| # | case | today | change |
|---|---|---|---|
| 1 | HIP backend | no floor | floor in `alloc`, free figure corrected for sysfs lag (done on `vram-margin`) |
| 2 | `--vram-margin` for `OWN_ARCHS` | reaches Inkling 2 only | set in `Engine::own_margin` (called by `ds_env`) for every architecture (done on `vram-margin`) |
| 3 | `deepseek::mat` budget | fraction of free | `min(fraction * free, free - margin - reserve)`, reserve from each architecture (done on `vram-margin`) |
| 4 | GigaChat 4 reserve | none | the estimate above, from `--ctx` and the chunk, measured on a build with #174 (merged) |
| 5 | DeepSeek, GLM, Gemma 4, Hy4, Kolibri, Raon reserves | the fraction | measured for Gemma 4, Kolibri and Raon (done on `vram-margin`, see below); DeepSeek, GLM and Hy4 keep 0 until a model is at hand |
| 6 | Inkling 2 | the pool floor and K/V growth overlap their room with the margin | the margin on top of the room in `pool_floor`, `room` and `prepare` (done on `vram-margin`) |
| 6a | Inkling 2 prefill | one refused scratch buffer sends the rest of the run to the host chunk path | release pool entries and retry the chunk; not needed once 6 holds, and a retry has to undo the chunk's partial state first |
| 7 | main engine K/V growth | fails the request | nothing to do here: only a model without experts grows its K/V (`gpu_model.rs`, `grow`), and only such a model has no expert slots to release. The branch `kv-stage` lets an MoE grow and releases slots for it |
| 7a | main engine expert slots | a refused size retries at 90%, which can leave up to a tenth of the slots unused | after a refusal, retry 2% smaller, or at free minus margin when that is lower (done on `vram-margin`) |
| 8 | main engine load check | floor capped at 512 MB after load | drop the cap; the `alloc` floor holds the full margin (done on `vram-margin`) |
| 9 | CUDA backend | no floor | floor in `alloc`; the lazy buffers take the same check (done on `vram-margin`, not yet run on a CUDA card) |
| 10 | Vulkan backend | no floor | floor in `alloc` for device-local memory, and Inkling 2's slabs leave `margin + state` free (done on `vram-margin`) |
| 11 | vision encoder | own backend, no margin | set the margin on its backend (done) |
| 12 | web UI `/api/load` | one margin for all devices | accept the per-device forms (done) |
| 13 | main engine load, `qwen4exp` | load failed when the first prefill's lazily grown scratch no longer fit above the margin | the expert slots leave `LAZY_SCRATCH` (32 MiB) beyond the margin (done on `vram-margin`) |

Items 1 to 4 make the margin hold on the machine where it was broken; 5 to 8 make it hold without slowing any engine
down, and 6 has to land with 1 and 2, because the floor alone slows Inkling 2 at a large margin; 9 to 12 extend it to
the other backends and paths. Item 9 still needs a CUDA machine for the check, which is the run above repeated on that
backend: the peak stays under total minus margin, and the speed at the default margin matches the speed before the
change.

Item 13 was intermittent. Qwen4-35B-A3B UD-Q4_K_XL (`qwen4exp`, main engine, Vulkan) failed once to load with
`perplexity --gpu --mtp 0 --vram-margin 3072`: `out of memory: 2 MiB requested with 3071 MiB of VRAM free would cut
into the 3072 MiB --vram-margin`. The slots take free minus margin to the byte, and the allocation that refused is the
int8 activation buffer of `Vk::q8_x` (2827 KiB), made lazily at the first prefill by Qwen4's `hc_read` matmul. In a
traced run it fit by 0.3 MiB (3075 MiB free); five runs without the trace loaded. The slot budget now leaves
`LAZY_SCRATCH` (32 MiB, about 0.4% of the slots) beyond the margin. After it, Qwen4 loaded in three of three runs and
Qwen3.8-Flash-Next UD-IQ4_XS in two of two, both on Vulkan at `--vram-margin 3072`. The failure was not reproduced
without the change on demand, so the runs show that it still loads, not that the cause was the only one.

## The measured reserves

`deepseek::mat::reserve_for` holds one estimate per architecture, `fixed + per_chunk_token * chunk + per_ctx_token *
ctx`. Each was measured on Vulkan with the weight budget fixed (`STRATA_DS_GPU_EXPERTS=6`) and full, as the
process's own VRAM from its DRM fdinfo (`drm-total-vram`) less the budget; the driver's total counter moved by up to
1 GiB with the desktop during these runs and is no use for it. `bench` prints how full the budget is at the end
(`gpu: N MiB in the weight budget`).

| architecture | measured outside the budget | estimate |
|---|---|---|
| Gemma 4 26B-A4B | 83 MiB at chunk 256, 134 MiB at chunk 1024; the same at 2k, 8k and 16k tokens | 80 MiB + 80 KiB a chunk token |
| Kolibri 1.1 | 332 MiB at `--ctx` 8192, 370 MiB at 16384, chunk 1024 | 370 MiB + 6 KiB a context token |
| Raon-1 mini | 104 MiB at chunk 256, 174 MiB at chunk 1024; the same at 2k and 8k tokens | 100 MiB + 116 KiB a chunk token |

Kolibri at chunk 2048 took less VRAM than at 1024 and prefilled slower (65 against 101 tok/s): a step moves to the CPU
above 1024 tokens, so its chunk term is not measured. With these reserves and the default budget at 3000 MB, all three
stay under the limit without a refused allocation:

| Vulkan, 3000 MB, default budget | reserve | own VRAM above the budget | peak / limit |
|---|---|---|---|
| Gemma 4 26B-A4B, pp 4096 | 100 MiB | 92 MiB | 13294 / 13304 MiB |
| Kolibri 1.1, pp 4096 | 418 MiB | 363 MiB | 13243 / 13304 MiB |
| Raon-1 mini, pp 2048 | 129 MiB | 119 MiB | 13291 / 13304 MiB |

Raon prefills at 13 to 19 tok/s on Vulkan here, as slowly as Gemma 4: these runs count for VRAM, not speed.

## Questions for review

- Is a refused allocation the right signal, or should the floor only warn and let the driver decide? A refusal keeps
  the desktop responsive; a warning keeps the old speed when the reserve is wrong.
- Should the default margin rise from 512 MB on a GPU that drives a display? The backend can tell from sysfs on Linux
  (`boot_vga`, connected outputs); the default could then be 512 MB headless and 1024 MB with a display.
- Should the reserve estimates live in each architecture's module, or in one table next to `deepseek::mat`? They live
  in one function, `deepseek::mat::reserve_for`, so the numbers can be compared side by side; an architecture whose
  term is not `fixed + per_chunk_token * chunk + per_ctx_token * ctx` would move its own.
