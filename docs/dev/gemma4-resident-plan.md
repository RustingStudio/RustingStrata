# Gemma 4 resident decode: design notes

All four steps are done; this file is how the resident path is built and what the choices cost. The user-facing switch
is in [MODELS.md](../MODELS.md#run-the-whole-model-on-the-card-experimental) and the measurements are in
[results/gemma4-resident.md](../results/gemma4-resident.md).

## Where the time goes today

`src/gemma4/forward.rs` is the CPU reference forward. Matvecs go to the GPU one call at a time through
`deepseek::mat::Mat`; norms, rope, attention, router, residuals and the KV cache are on the host.

| Run | Decode |
|---|---|
| Gemma 4, Vulkan, margin 3072 | 38.5 ms/token (26 tok/s) |
| Gemma 4, HIP, margin 3072 | 34.9 ms/token (29 tok/s) |
| Gemma 4, HIP, default margin 0 | about 260 ms/token (card filled to the last MiB) |
| Qwen4-35B-A3B, HIP, margin 3072 | 68.6 tok/s, expert hit rate 81% |
| Qwen4-35B-A3B, Vulkan, margin 3072 | 33.2 tok/s, expert hit rate 82% |

Vulkan split (`STRATA_G4_PROF=1 generate`, 128 tokens, ms per token): attention 10.4 (qkv 4.3, host core 2.0,
wo 3.8), FFN 24.9 (router 2.5, card matvecs 16.2), head 2.8. `cpu_exp` is 0 on Vulkan and 3.8 on HIP, so the
CPU experts are not the cost. A token reads about 2.3 GB of weights, which is 3.6 ms at 640 GB/s; the rest is
per-call round trips.

Consequences:
- On Vulkan Gemma 4 is already within 1.3x of Qwen4. The gap to "similar to Qwen" is on HIP (2.4x) and,
  for both models, in what a resident path would give Vulkan.
- The margin-0 default is a separate bug and costs 7x. Fix it first, whatever else is done.

## Op inventory against `Backend`

| Gemma 4 step | Backend method | Status |
|---|---|---|
| RMS norm (weighted) | `rms_norm` | exists |
| Q/K per-head norm + rope | `rms_norm_rope_qk` | exists; global layers use `rope_freqs` factors and a partial rotary count: check |
| V per-head norm, no weight | none | check `rms_norm` with a ones weight, else new |
| global layer without `wv` (V = K) | none | handle by reading K as V in `kv_store` |
| KV store | `kv_store` | exists |
| decode attention, scale 1.0, SWA window | `attn_decode_gq` (`win`, `scale`) | exists; check hd 256 and 512 on Vulkan, CUDA, HIP |
| router: unweighted norm, x 1/sqrt(n), x `router_scale`, softmax top-k, renormalise | `rms_norm`, `router_topk` | exists in parts; `down_scale` folds into the weights |
| gated GELU-tanh (dense FFN and experts) | none (`swiglu` is SiLU, `situ` is Inkling's) | new kernel on three backends |
| fused `gate_up` expert tensor | `moe_gemv` | check the row layout against `expert_cache::MATS`, which has separate gate and up |
| dense FFN beside the MoE, own post norms | `gemvq`, `add` | exists |
| `out_scale` per layer, final `softcap` | `softcap` | exists |
| PLE, shared-KV layers | `ple_gate`, `ple_conv` (Inkling's) | E models only, out of scope for the first cut |

## Plan

1. Margin default: make Gemma 4 leave the same margin as the other models by default. Check `serve` too.
2. Resident layer loop for the 26B on the `Backend` trait, one batch per token (`Backend::batch` / `graph`):
   attention with the KV cache on the card, norms, rope, dense FFN, router, experts, softcap, argmax.
   The existing `forward.rs` stays as the reference.
3. Prefill: keep the chunked host prefill and upload K/V once at the end. A device prefill is a later step.
4. Expert cache: reuse `expert_cache` (hot-swap by decayed routing counts, as Qwen4) once the slot layout
   handles `gate_up`. The `STRATA_DS_NOEVICT=1` default in `gpu_defaults()` is set for every Gemma run;
   find out why before touching it.
5. Check: top-1 token per step against `forward.rs` (`STRATA_G4_TOP5`) and `~/git_extern/llama.cpp-ref`;
   Vulkan and HIP run here; the CUDA kernels get an NVRTC compile check against a local llama.cpp checkout and an
   NVRTC 12.9 toolkit, neither of which is in this repository.

## Answers to the open questions

Config of the 26B file (read from the GGUF): 30 layers, n_embd 2816, 16 query heads. Every sixth layer is full
attention (hd 512, 2 KV heads, rope base 1e6, rope factors from `rope_freqs.weight`); the rest slide (hd 256,
8 KV heads, window 1024, rope base 1e4). 128 experts, top 8, expert FFN 704, dense FFN 2112, softcap 30.

- Head dims: the Vulkan `attn_decode` takes `PER = hd / 32` as a specialisation constant, so 256 and 512 are
  accepted in principle. The query rows of a KV group are `G = nh / nkv`: 2 on the sliding layers, 8 on the
  full ones. Its shared array `sq[PER * 256]` holds `G * HD` floats, which is exactly full at G = 8, and
  `acc[G * PER]` is 128 registers a lane there. Not run on a Gemma shape yet; the first test does that. CUDA and HIP:
  same kernel source, not checked.
- Window: `win` is applied as `base = pos + 1 - win`, the same `lo` the host code uses, so the key set is equal.
- Rope: `rms_norm_rope*` and `rope_neox` take `n_rot` and `base` only, no per-pair factors. The full layers need
  the factors, so a new op that reads an inverse-frequency table is required (one buffer per layer kind).
- V norm without a weight: `rms_norm` with a ones vector.
- Eviction: `mat.rs` already has per-expert eviction of resident experts (LRU by default, `STRATA_DS_LFU` for
  LFU; a victim must be 96 uses old and of equal shape, one swap a call). Gemma sets `STRATA_DS_NOEVICT=1` since its
  first commit (ddc3569); the message gives no reason. Misses then run on the CPU.
- A fused `gate_up` tensor is `[gate; up]` per expert in one matrix, so `moe_gemv` reads it as one `2 * ff` row
  block; the activation then pairs row i with row i + ff.

## Design decision

A standalone resident decode (`src/gemma4/gpu.rs`) on the `Backend` trait, not a new architecture inside
`GpuModel`. `GpuModel` is 6300 lines shared with Qwen and its MTP/DFlash paths; Gemma differs in per-layer
head sizes, four norms, a dense FFN beside the experts, GELU and rope factors, so every change there risks
Qwen. The cost is that Gemma does not get the expert cache, prefill and serve machinery for free.

The 26B file is larger than this card, so some experts stay on the host. Per layer the GPU runs attention, the
dense FFN, the router and the resident experts in one submission; the router's ids come back in a small
readback; misses run on the CPU while the GPU works (`rayon::join`, as `ffn()` does now). A layer with every
expert resident needs no readback. Order of work: (1) the new ops on Vulkan with kernel tests, (2) the
resident layer loop against `forward.rs`, (3) HIP and CUDA kernels, (4) the expert slot pool.

## What was built

- New backend ops `geglu`, `gather_mul`, `wsum`, `add_scale`, with a case in `tests/kernels.rs`. The global layers need
  no rope op: `rope_freqs` is 1 for the first 64 pairs and 1e30 for the other 192, which is `rope_pairs` over 0..64.
- `src/gemma4/forward/gpu.rs` is the resident decode, `STRATA_G4_RESIDENT=1`. `STRATA_G4_LAYERS=N` runs only the first
  N layers on both paths, for a card smaller than the model; `STRATA_G4_DUMP=dir` writes the host forward's trace points
  from the card; `--ctx` sizes the K/V cache (4096 without it).
- The expert pool is the Qwen one, not a third: `expert_cache` takes an `ExpertSource` trait and `Model` implements it
  with the code it had. Gemma's source hands out a fused `gate_up` as a gate half and an up half, so a slot is
  gate|up|down and one `moe_gemv` of 2 * 704 rows reads both as before. Slots go last, in what is free above
  `STRATA_G4_MARGIN_MB`; `STRATA_EXPERT_MB` sets the budget (0: every expert on the CPU). The profile is
  `gemma4-profile-30x128-2816-Q4K.f32` in the cache dir, adapted every `STRATA_ADAPT_EVERY` (8) tokens as Qwen does.
- `cpu_worker`: `CpuWorker::with` takes any `HostExperts` and runs the same mailbox protocol. Qwen's `CpuWorker::new`
  is unchanged: a first version that moved its compute behind the trait cost Qwen4 on HIP from about 75 to 43 tok/s
  decode and prefill from 120 to 35 tok/s, and a generic one still cost 69 against 77. The cause was not found, so the
  generic loop (about 70 lines, on the same helpers) sits beside Qwen's. Gemma's compute is `forward.rs::cpu_experts`,
  the code `ffn()` used, factored out.
- A layer: router, `moe_route` (top-k, table lookup, mailbox), `gather_mul` of `down_scale` into the hit weights,
  `moe_gemv` on the slots, GELU, `moe_gemv`, `moe_combine` into the zeroed expert sum, which adds the worker's answer on
  a miss. No readback in a token; the routing is read from the mailboxes afterwards. Every expert in a slot and a
  backend that takes `mb = 0` needs no worker. A Vulkan combine that gives up (cold drive) reruns the whole token, which
  is idempotent because its K/V rows are written again.
- `gpu_prefill.rs` runs a prompt as one batch of `STRATA_G4_CHUNK` (256) rows per layer: resident experts read from
  their slots, the rest copied into a staging area 16 at a time in 3 rotating sections beside the GEMMs
  (`Backend::beside`), as Qwen's prefill does. Rows are packed resident first, then a staged group per range, so the
  separate in-place `geglu` touches each row once. The scratch (327 MB at 256 tokens, staging included) is allocated at
  the load before the slots; no per-call allocation. Staging costs 0.5 ms or less an expert, about 7 GB/s from the
  mapped file at any row count, against 1.0 ms at 16 rows and 1.4 ms at 22 on the CPU (`matvec_rows`, 16 threads).
- `GpuG4::step` takes up to 4 rows, whose logits have the bits of single steps, over a compaction of the sliding caches
  and after rejected rows too. The CPU worker's loop is the one Qwen uses; Gemma adds its `many`.
- `gpu_mtp.rs` runs the drafter on the target's K/V rows: its sliding layers on layer 28, its full layer on layer 29,
  every draft of a round at the position of the token it starts from, which has no key yet. One readback a draft.

Not done: `--pin` for the Gemma worker, CUDA runs, a CPU share of the missed experts in the prefill, drafts without a
readback between them (the token's embedding would have to be looked up on the card).
