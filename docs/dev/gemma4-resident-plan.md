# Gemma 4 resident decode: measurements and plan

Status: steps 2 and 4 of the plan below work (see "Progress"): the full 26B decodes resident on the 16 GB card with
the experts that do not fit computed on the CPU, at 11.5 ms/token on Vulkan and HIP, and prefills in batches on
the card at about 1850-1950 tok/s. Measured 2026-12-17 on the RX 9070 XT (16 GB), binary built 2026-12-12,
`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` (unsloth), greedy, `--vram-margin 3072`.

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
   Vulkan and HIP run here, the CUDA kernels get an NVRTC compile check only
   (`~/.local/lib/nvrtc-12.9`).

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

## Progress (2026-12-17)

Done, on Vulkan and HIP (CUDA kernels written, not compiled here):
- New backend ops `geglu`, `gather_mul`, `wsum`, `add_scale` with a case in `tests/kernels.rs`. The global layers need
  no rope op: `rope_freqs` is 1 for the first 64 pairs and 1e30 for the other 192, which is `rope_pairs` over 0..64.
- `src/gemma4/forward/gpu.rs`: the resident decode, switched on by `STRATA_G4_RESIDENT=1`. `STRATA_G4_LAYERS=N`
  runs only the first N layers on both paths (for a card smaller than the model), `STRATA_G4_DUMP=dir` writes the
  host forward's trace points from the card, `--ctx` sizes the K/V cache (4096 without it).
- Accuracy, 6 layers, 27 tokens, hidden-state relative L2 against the CPU forward: the resident path and the existing
  per-matvec GPU path are both at 2-3% (activation quantization; 5% on the expert sum), and equal to each other to
  the same digits at every layer checked, including the first full-attention layer (5).
- Speed on Vulkan, decode: 1 layer 2.0 ms, 6 layers 3.4 ms, 12 layers 5.1 ms, 18 layers 6.7 ms. That is about 1.7 ms
  fixed (embedding upload, logits matvec, softcap, 1 MB readback) and 0.28 ms a layer, about 10 ms/token for 30
  layers against 38.5 ms before, if every weight fits. The old path at 6 layers: 9.2 ms.

Expert pool (2026-12-17), shared with Qwen rather than a third pool:
- `expert_cache` takes an `ExpertSource` (a trait; `Model` implements it with the code it had). Gemma's source hands
  out the fused `gate_up` of an expert as a gate half and an up half, so a slot is gate|up|down and one `moe_gemv` of
  2 * 704 rows reads gate and up as before. The slots go last, in what is free above `STRATA_G4_MARGIN_MB`;
  `STRATA_EXPERT_MB` sets the budget (0: every expert on the CPU). Profile: `gemma4-profile-30x128-2816-Q4K.f32`
  in the cache dir, adapted every `STRATA_ADAPT_EVERY` (8) tokens as Qwen does.
- `cpu_worker`: `CpuWorker::with` takes any `HostExperts` (the compute) and runs the same mailbox protocol.
  Qwen's `CpuWorker::new` is unchanged: a first version that moved its compute behind the trait (`Box<dyn>`) cost
  Qwen4 on HIP from about 75 to 43 tok/s decode, and a generic one still 69 against 77, with prefill of a short prompt
  at 35 against 120 tok/s; the new `expert_cache.rs` alone measured as before. The cause was not found, so the
  generic loop (about 70 lines, on the same helpers) sits beside Qwen's. Gemma's compute is
  `forward.rs::cpu_experts`, the code `ffn()` used, factored out.
- A layer: router, `moe_route` (top-k, table lookup, mailbox), `gather_mul` of `down_scale` into the hit weights,
  `moe_gemv` on the slots, GELU, `moe_gemv`, `moe_combine` into the zeroed expert sum (it adds the worker's answer on a
  miss). No readback in a token; the routing is read from the mailboxes after it. Every expert in a slot and a backend
  that takes `mb = 0`: no worker. A Vulkan combine that gives up (cold drive) reruns the whole token, which is
  idempotent (its K/V rows are written again).
- Accuracy, 6 layers, 27 tokens: all experts in slots gives the bits of the whole-tensor path. 41% and 0% of the
  experts in slots: per layer at most 1.2% mean relative L2 against the all-resident path, and 1.8-2.1% against the
  CPU forward at layer 5, the same as all-resident (2.0%); Vulkan and HIP alike.
- Full model, 32 tokens teacher-forced with the old path's ids: logits 5.0% relative L2 against the CPU forward, as
  the old per-matvec path (5.0%). Top-1 agrees with the old path on 31 of 32 steps (Vulkan and HIP)
  and with the CPU forward on 32 (Vulkan) and 30 (HIP); the flips sit where the top two are within 0.9 nats, and the
  old path flips against the CPU forward on one step too.
- Decode, `generate -n 128`, margin 3072, profile from another prompt (`profile_robot`): Vulkan 11.4-11.6 ms/token
  (old path 37.6), HIP 11.3-11.6 (old path 32.6). 2730 of 3840 experts in 9.7 GB (HIP: 2601 in 9.3 GB), 98% of the
  picks in VRAM, about 100 swaps in 37 ms per run. With no profile: 13.5 (Vulkan) and 13.9 ms (HIP), 93% in VRAM,
  about 600 swaps in 0.24 s, the longest adapt 31 ms (7-9 ms with the profile). Peak VRAM in use 13.2 GB of 16.3, so
  3.1 GB stay free on both backends. One early Vulkan run measured 25.7 ms with the same setup; not reproduced.

Batched prefill with the pool (2026-12-17, branch gemma4/unscrew = expert-pool + device-prefill):
- `gpu_prefill.rs` runs the prompt through each layer as one batch of `STRATA_G4_CHUNK` (256) rows. Resident
  experts are read from their slots (`mat_addrs`); the others are copied into a staging area, 16 at a time in 3
  rotating sections, beside the GEMMs (`Backend::beside`), as Qwen's prefill does. Rows are packed resident first,
  then a staged group per range, so the separate in-place `geglu` touches each row once. The scratch (327 MB at
  256 tokens, staging included) is allocated at the load before the slots; no per-call allocation.
- Staging against the CPU: 0.5 ms or less an expert staged (about 7 GB/s from the mapped file, any row count)
  against 1.0 ms at 16 rows and 1.4 ms at 22 rows for the CPU (`matvec_rows`, 16 threads). Only staging is done.
- Accuracy: every expert staged (`STRATA_EXPERT_MB=0`) gives the bits of the default pool at all 150 trace points
  over 352 prompt rows, Vulkan and HIP. Against the one-token resident prompt the hidden states drift as the
  device-prefill branch measured (l_out 2% at layer 5, 10-15% at 17-29); top-1 of the 32 forced decode steps
  27-32 of 32.
- Speed, margin 512, full model, repeated runs: 353 tokens 1850-1975 tok/s, 2388 tokens 1830-1960 tok/s on HIP and
  Vulkan, against 104-107 tok/s for the one-token resident path. Chunk 512 (about 330 MB more scratch): 2210-2250
  on the long prompt. The first Vulkan run of a new binary measured 339 tok/s once.
- Decode, 25-token prompt, -n 128, settled profile: the scratch costs about 100 slots and 0.2-0.3 ms/token (HIP
  11.4-11.6 against 11.2-11.3 with `STRATA_G4_CHUNK=1`, Vulkan 11.8-12.0 against 11.5-11.7).

Steps of several tokens and the MTP drafter (2026-12-29):
- `GpuG4::step` takes up to 4 rows. Their logits have the bits of single steps, over a compaction of the sliding caches
  and after rejected rows too. The CPU worker's loop is the one Qwen uses; Gemma adds its `many`.
- `gpu_mtp.rs` runs the drafter on the target's K/V rows: its sliding layers on layer 28, its full layer on layer 29, every
  draft of a round at the position of the token it starts from, which has no key yet. One readback a draft: 1.15 ms on
  Vulkan, 1.4 ms on HIP, where the logits are read whole (no `topk_rows`).
- Against llama.cpp on a fixed text the first draft is the same on 97 to 98 of 100 positions, past the window on 80 of 80.
- Speed: [MODELS.md](../MODELS.md#draft-with-the-mtp-file). The prompt is slower only by the experts that lost their slot:
  at 512 tokens 1331 to 1341 experts staged ran at 506-513 tok/s, 1483 to 1494 at 456-465, and at equal slots on HIP both
  arms at 617-649.

Not done: `--pin` for the Gemma worker, CUDA runs, a CPU share of the missed experts in the prefill, drafts without a
readback between them (the token's embedding would have to be looked up on the card).
