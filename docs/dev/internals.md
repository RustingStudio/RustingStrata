# Internals

The engine parts that are not knobs: which kernel runs where, what the paged KV path does not cover, and
the numbers behind the settings the user guides quote. Nothing here changes what you pass on the command
line; read it when a fallback message, a journal line or a parity gap needs explaining.

## Source map

The command line is in `src/main.rs`, the HTTP server in `src/serve.rs`, the CPU reference forward in
`src/model.rs` and the GPU forward in `src/gpu_model.rs`. The GPU backends are `src/cuda/`, `src/vulkan/`
and `src/hip/`. The benchmark harness is `bench/`; `tools/` holds the fixture generators, the parity and
load-test scripts and the per-machine bench scripts named by the run records in [results/](../results/).
DeepSeek MLA is `src/deepseek`, paged KV is `kv_store_paged` with its attention kernels.

## Vulkan kernels by device class

| Card | What runs |
|---|---|
| No cooperative matrices (RDNA2 and older) | `prefill attention: tiled`; `STRATA_VK_DP_OLD` selects the older per-query fallback. |
| Cooperative matrices, int8 | `STRATA_VK_XMX=1` puts f16 GEMM and prefill attention on the matrix units; `STRATA_VK_XMX_I8=1` the int8 GEMM independently. |
| Intel Arc | `gemmi_mm` / `gemm_f_mm` tiled GEMMs, subgroup 8, summation order equal to `gemmi_dp` / `gemm_f_dp`; `deltanet` at subgroup 16 with 2 chunks per lane (SIMD32 spills registers); `gemv_q` splits short matrices over several subgroups. |
| No `shaderFloat64` | `_nofp64` variants of every kernel that uses `double` (float-float RoPE angles, plain division for the quantizer reciprocals). `tools/gen_spirv.sh` builds both; the device picks at start. |
| P40-class shared memory limit | QSA tile-skip windowing (`su[32]`) and `--kv turbo*` at `head_dim` 256 fit a 49,152 B limit with the `32×16` 32-query/16-key tile; the `--llama-numerics` prefill path uses the full `64×32` tile, needs 73,024 B there and fails with a `--chunk 0` hint. |

`STRATA_VK_ATTN_DOTK` (`attn_prefill_tile_dot`) is quantized on the Q side only, so its K-mode algebra is a
spec-constant branch; the exact +8 / −16 / affine-min corrections of the q4/q5/q2 paths are all in that
branch. The XMX f16 paths sum 16 products per operation, which is why they are opt-in and never used with
`--llama-numerics`.

## Paged KV: what is not paged, and why

- **TurboQuant** (`--kv turbo4`/`turbo3`/`turbo2`). The paged store keeps K/V WHT-rotated and the attention
  inverse-rotates its output; CUDA/HIP's `kv_store_paged` has no rotation, and Vulkan's turbo path is refused
  outright (`STRATA_VK_TURBO=1` opens it for tests) because it gave wrong text on Qwen3-4B and its hd 128
  prefill wants 64000 B of shared memory. `gpu_model` therefore falls back to the contiguous caches under a
  turbo mode, and says so.
- **DeepSeek MLA.** `src/deepseek` drives absorbed `mla_attn` over contiguous f16 latent rows; there is no pool
  layout or paged kernel for it.
- **Inkling 2's SWA layers and graphed decode.** Sliding-window layers keep their contiguous caches, and a paged
  layer runs outside the execution graphs.
- **llama numerics** and the tiled non-coop prefill kernel (`attn_prefill_dp`) reject the paged path.
- **Shapes**: multi-slot decode (`step_rows`), image/batch-row prefill, DFlash and an external draft model.

Streams ride a side queue ordered against compute with GPU-side event waits, and the event wait that retires
a page is ordered against the decode submission, not the copy — which is why a pool budget can read as idle
while a page is still in flight.

## Gemma 4 parity on the GPU paths

The resident and host GPU paths for Gemma 4 (`STRATA_G4_RESIDENT`) were measured against the CPU reference by
logit agreement, not by greedy equality. The measurements, the per-position spread and the debug dumps
(`STRATA_G4_DUMP`, `STRATA_G4_LOGITS_DUMP`, `STRATA_G4_LAYERS=N`) are in
[gemma4-resident-plan.md](gemma4-resident-plan.md), and the committed JSON is in
[results/parity/](../results/parity/). The shipped behavior and the flag a user sets are in
[MODELS.md](../MODELS.md).
## KV cache in host RAM: what the allocations are

`STRATA_KV_HOST` (and `--kv-host`) is documented for users in [USAGE.md](../USAGE.md#kv-cache-in-host-ram). The
implementation behind it:

- The cache is pinned memory the GPU maps, so the page cache cannot reclaim it: 1.4 GB for 262K tokens of `q4` on
  Qwen3.6-35B-A3B and on Qwen4-35B-A3B, 144 MB per attention layer. Every `--parallel` slot pins its own whole `--ctx`.
- On CUDA it asks for 2 MB huge pages and takes 4 KB pages when there are none; those cost the CPU attention about 30%
  in TLB misses. On HIP the cache is `hipHostMalloc` memory: a layer the CPU decodes is allocated coherent, a layer only
  the GPU reads (sparse) non-coherent, which makes its scattered reads ~2.5-3x cheaper and drops the requirement that
  the device address equal the host address. If the allocation fails, the load stops with the `cuMemHostRegister`
  (CUDA) or `hipHostMalloc` (HIP) error. On Vulkan the allocation is a host-visible buffer; a device with no such memory
  type fails the load.
- A dense layer decodes on the CPU on every logical core (`STRATA_HA_THREADS`) and reads its whole cache each token. A
  sparse, sliding-window or sink layer decodes on the GPU; a sink layer reads its whole cache over PCIe. That needs
  `--kv f16`, `q8` or `q4`.
- The MTP head's layer keeps its K/V in VRAM whatever `N` is, and its draft and verify rows decode on the GPU: a
  host-backed head would read its whole cache on the CPU every draft step.
- Prefill copies a layer's cache into a VRAM pair the size of one layer's K and V caches and runs the usual kernel on
  it. Without VRAM for the pair the load says so and prefill reads the cache over PCIe, as with `STRATA_HA_NO_STAGE=1`.
- On CUDA, `--llama-numerics` runs decode attention on the GPU over the mapped cache to preserve the reduction order.

GTX 1660 SUPER (6 GB) at a 1300 MHz clock lock, Ryzen 7 5700X with 32 GB of DDR4-3000, one slot, `--ctx 262144 --kv
q4`, `STRATA_HA_THREADS` unset (16 threads). Decode after a short prompt and after a 28K-token one, and the prefill of
that prompt, in tok/s:

| Model | Setting | Experts in VRAM | Decode | Decode at 28K | Prefill |
|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-IQ2_XXS | cache in VRAM | 333 | 37.6 | 34.3 | 315 |
| | `STRATA_KV_HOST=all` | 1825 | 42.7 | 38.1 | 321 |
| | `STRATA_KV_HOST=all --chunk 2048` | 2453 | 44.3 | 40.0 | 311 |
| Qwen3.6-35B-A3B UD-Q2_K_XL | cache in VRAM | 1693 | 53.1 | 39.8 | 373 |
| | `STRATA_KV_HOST=all` | 3019 | 48.6 | 17.9 | 372 |

The third row also sets `--chunk 2048`, which halves Qwen4's prefill buffers (1141 to 611 MB): that VRAM holds the
extra experts. Qwen4's sparse attention gains at every depth. Qwen3.6's dense attention loses 8% after a short prompt
and 55% at 28K: its CPU attention reads all 28K rows of each of its 10 attention layers every token.

## NemoChonk Nano GPU paths

`STRATA_NEMO_FAST=1` and its neighbours, as they run. The user-facing summary is in
[nemochonk.md](nemochonk.md#gpu-paths-fast-mode).

### Prompt and decode

- A prompt chunk (48 tokens or more, 1024 by default) runs on the GPU except for the routing and the streams. A
  recurrent layer is one device chain: the six projections, the conv, the delta-net scan over the chunk and the output
  projection, with the state staying on the GPU. The attention of a chunk runs on the GPU while the context is within
  the indexer's `top_k` (2048 keys). Beyond that it uses the CPU unless fast mode offloads sparse attention. The
  router, the latent projection and the shared expert go in one round trip. The routed experts run in groups, the ones
  not in VRAM streamed up; the staged ones that get at most `STRATA_NEMO_CPUMIN` tokens in the chunk run on the CPU
  instead, at the same time, so their weights do not cross PCIe.
- A decode token keeps the three streams, the recurrent state and the K/V on the GPU, so a mixer layer costs no round
  trip. Each MoE layer reads its router and block input back once, the experts in VRAM run as one grouped call, and the
  others on the CPU at the same time. This path holds up to 2048 tokens of context; a longer context reads the caches
  back. In fast mode it holds for any context.
- The expert cache follows the text: the most used expert that missed takes the slots of a less used one, at most one a
  layer a token. With a 14 GB budget a decode token had 57% of its experts in VRAM, against 24% without it.
- In device decode on Vulkan the cache counts every lookup, a prompt's too, and forgets within some hundred tokens. A
  missed expert takes the slot of one that was used clearly less, in the layers that miss four or more. On HIP it
  counts the lookups of the decode tokens, forgets slowly, and gives the slot of the least used expert to one that was
  missed twice and is used more. The refill after a prompt (`STRATA_NEMO_RESEED`) is off on both.
- Where the card can choose a token's experts itself, a token, or a token and its MTP drafts together, is one
  submission instead of a round trip a layer. It needs MXFP4 experts, the dense matrices in VRAM, and a card with
  conditional rendering and, on AMD, device-coherent memory, or HIP on gfx12. Elsewhere the host chooses the experts,
  and `--verbose` says at the start what is missing.
- There, on Vulkan, the start of the next token's step is submitted while the current one still runs, and waits on the
  card for its token; with an MTP head only while nothing is drafted. This needs AMD's device-coherent memory. When the
  reply ends, the card skips it.
- There each step checks as many MTP drafts as pay: by the probability the head gives them, how often such drafts held,
  and what steps with more tokens and the head itself take. The head guesses only among the first 131072 of the 262144
  tokens, the more common ones, which halves the time of its output projection. The reply can take any token.
- With `--arena` and every expert in that host memory, a prompt borrows the expert cache: each layer keeps its most
  recently used experts and the others are copied in two layers ahead; when decode resumes the cache takes its slots
  back. `RADV_EXPERIMENTAL=transfer_queue` lets those copies run beside the compute, on HIP also
  `STRATA_MLOCK_EXPERTS=1`. This needs a driver with sparse buffers. There the second matrix of each expert is stored by
  column at load: most of its inputs are zero and their columns are not read. The values are the same. On Vulkan this
  needs 8-bit float cooperative matrices too, since a prompt reads it with those.
- MXFP4 experts run on 8-bit float cooperative matrices where the driver has them (RDNA4 on RADV), else on int8 ones.
  On HIP that is the float matrix cores on gfx1200 and gfx1201, the int8 GEMM elsewhere.
- Past 2,048 keys the indexer, the key choice and the attention run on the card over K/V rows kept there, whatever
  `--kv` says: f16 K and V, and indexer rows in f16 on Vulkan and f32 on HIP. That is 11 KB a token of context on
  Vulkan and 14 KB on HIP, and an MTP head adds 1.25 KB and 1.5 KB. Those rows grow in place; when the card is full the
  least used experts leave the cache for them, and when that is not enough the request ends with an error naming the
  context the card has room for.
- Which of the two expert paths is faster for a short chunk is estimated from the chunks before: the share of experts
  they used, the copy rate and the times taken. The CPU's part follows measured times, so a short prompt read twice can
  round differently and flip near ties.
- `serve` keeps up to 8 checkpoints of a conversation in RAM (about 32 MB each), so a follow-up request reads only what
  is new, also when the client leaves the thinking out of the history.
- `serve` also keeps earlier conversations in RAM, up to `--cache-ram` MB (190-300 MB for one of 9,000-12,000 tokens,
  its checkpoints included; K/V and indexer rows in f16). Several clients that take turns go on where they were, and a new
  conversation starts behind a system prompt that another one has read. The ones unused the longest go first, also when
  less than 2 GiB of RAM is available. One whose last reply ended with a tool call goes after all others, for up to an
  hour: an agent outlasts the subagents it waits for. One that is larger than `--cache-ram` by itself is not kept, and
  the others stay. Replies are generated one after the other, unless `--parallel 2` is given.
- `serve --parallel 2` answers two requests at once, in fast mode where the card chooses the experts (Vulkan, HIP); a
  higher number counts as 2. Each step feeds one token of both replies, without MTP drafts; a reply that is alone drafts
  as usual. Two replies together came to about 80 tokens/s on HIP and 95 on Vulkan, against 65 and 75 for one at a time
  with `--mtp 3` (RX 9070 XT, MXFP8, prompts of 10,000-12,000 tokens), so each one alone is slower. A prompt that comes
  while a reply is being written is read in pieces of 4096 tokens, and the reply goes on for a second between them: its
  stream is silent for 3 to 5 s at a time, and the prompt takes a few seconds longer. A reply beside another can differ
  at near-ties from the same request run alone.
- 1.25 GiB, 272 KiB a chunk token and 13 KiB a token of `--ctx` (65,536 without one) stay free of weights: about
  4.2 GiB at the defaults, 1.1 GiB less with `--chunk 4096`. With `--arena`, `dynamic` counts 1024 tokens here and a
  larger fixed chunk 8192. On Vulkan only the dense weights keep this free: the expert cache fills the card up to
  `--vram-margin` (at least 650 MiB) and 256 MiB for a decode step, and gives room back as the context grows.
  `STRATA_DS_GPU_EXPERTS` or `STRATA_DS_GPU_FRACTION` caps it.
- The GPU attention path handles 16 heads of width 256 and four index heads of width 128, up to 32,768 keys, 1,024
  queries per chunk and 16,777,216 query-key pairs per chunk. Larger shapes or insufficient device memory use CPU
  attention; `STRATA_NEMO_NOGPUATT=1` disables it. On Vulkan chunks of 16 queries or more are scored on cooperative
  matrices.
- `tests/nemochonk_dev.rs` checks the stream, K/V, attention and prompt-chunk kernels against host code.

On HIP the same path names `idx_score`, `idx_select` (the CPU path's order and tie-break), `attn_sel_wmma` for the
prompt and `nemo_score_dec`, `idx_select`, `attn_sel_split_wmma` for decode; without the weight reserve above the
chunk's scratch or the experts' three staging slots could miss their allocation, and the experts then ran on the CPU
(about 70 tok/s).

### Tuning variables

`STRATA_NEMO_*` and the two shared with the other MoE models. Most runs need only `STRATA_NEMO_FAST` and
`STRATA_NEMO_CHUNK`, which are in [dev/ENV-VARS.md](ENV-VARS.md), and this table leaves them out.

| Variable | Default | Effect |
|---|---|---|
| `STRATA_DS_GPU_EXPERTS` | unset (a share of the free VRAM) | VRAM budget in GB for the weights and the expert cache |
| `STRATA_NEMO_WY` | unset | `1` enables the optional blocked recurrent scan and fused Q8 packing on Ampere and newer CUDA devices |
| `STRATA_NEMO_PIN_MIB` | unset | CUDA fast mode, one GPU. Maximum MiB of pinned off-card expert weights after the first grouped prompt |
| `STRATA_NEMO_CUDA_MOE` | unset | `1` enables CUDA expert fusion and grouped expert GEMMs |
| `STRATA_NEMO_GPU_MOE_MIN` | `48` | Minimum chunk size for grouped GPU experts on Vulkan or with CUDA fusion enabled |
| `STRATA_NEMO_NOADMIT` | unset | `1` keeps the expert cache as filled first |
| `STRATA_FIXED_EXPERTS` | unset | Same as `--fixed-experts` |
| `STRATA_NEMO_NODEV` | unset | `1` disables all-device stream decoding |
| `STRATA_NEMO_NOGDP` | unset | `1` runs the recurrent layers of a decode token on the CPU |
| `STRATA_NEMO_NOFUSE` | unset | `1` reads the router, the latent projection and the shared expert back in separate trips |
| `STRATA_NEMO_CPUMIN` | `24` (`4` in fast mode) | A prompt chunk runs the staged experts that get at most this many tokens on the CPU; `0` streams them all |
| `STRATA_NEMO_NOGDPCHUNK` | unset | `1` runs the recurrent layers of a prompt chunk on the CPU |
| `STRATA_NEMO_NOGPUATT` | unset | `1` uses CPU attention for prompt chunks and sparse decode |
| `STRATA_NEMO_MTP_MIN_P` | `0.7` (unset where the card chooses the experts: as many drafts as pay) | A draft the MTP head gives less than this is not checked |
| `STRATA_NEMO_MTP_MIN_CTX` | `0` | Context length below which nothing is drafted |
| `STRATA_NEMO_CHECK_MTP=1` | off | Runs every token checked with its drafts one at a time as well and prints both logits |
| `STRATA_NEMO_CHECK_GDP=1`, `STRATA_NEMO_CHECK_DEV=1` | off | Run each recurrent layer, and each decode token, on the host path too and print the difference |
| `STRATA_NEMO_RESEED=N` | on | Caps the experts copied after a prompt, 0 turns it off |

## Hy4 and Inkling 2 scheduling

The user-facing flags are in [MODELS.md](../MODELS.md#hy4-flash-iq2_siq2_xxs-85-gb). The engine side:

- Layers split by GPU memory budget; attention runs on the GPU holding the query projection. Routed experts go by
  remaining cache space, each expert's three projections stay together, and the cards' batches run concurrently. When
  every cache budget is exhausted the work is distributed evenly and the weights stream. Dense weights load first.
- Once a cache fills, each GPU looks up the oldest eligible slot of the right matrix type and shape, and the cards
  refill their slots concurrently during decode.
- CUDA and Vulkan batch routed experts and compute compressed attention with sinks. Sliding layers discard old KV rows
  in blocks, sparse layers keep their history. When K and V projections are on the attention GPU it can keep
  intermediate results there: `STRATA_HY4_CHAIN=0` compares with separate projection calls, `STRATA_HY4_ATTN=0` with
  CPU attention, `STRATA_HY4_GROUPED=0` with the previous expert kernels. Floating-point rounding can change greedy
  choices.

## Reference parity tests

Maintainer checks, run from the source tree with `--ignored`:

| What | Command |
|---|---|
| SparkV1.1 against RustingLLM's Dialog27 | `STRATA_SPARK11_DIR=<folder of the four GGUFs> cargo test --release --lib spark::tests::dialog27_reference -- --ignored` |
| SparkV1.1 CUDA parity | `cargo test --release --test spark -- --ignored` |
| SparkV1 four Chat files against native results | `STRATA_SPARK_DIR=<folder> cargo test --release --lib spark::tests::chat_reference -- --ignored` |
| SparkV1.1 chat reference | `cargo test --release --lib spark::tests::chat_reference -- --ignored` |
| Hy4 cache history | `STRATA_HY4_MODEL="$M" STRATA_DS_GPU=1 STRATA_DS_BACKEND=cuda STRATA_FIXED_EXPERTS=1 cargo test --release --test hy4_forward reset_discards_device_and_host_history -- --ignored` |
| NemoChonk device paths | `cargo test --release --test nemochonk_dev` |

MXFP4 subnormals: on Vulkan the decode matches the CPU bit for bit except for blocks with the two smallest scales (E8M0
exponent 0 or 1, values below 2^-123), whose halved scale is an f32 subnormal that a device flushing subnormals, as
RADV does, gives 0. HIP keeps them; `mxfp4_scale_exponents_match_cpu` checks the available GPU backends.

## HIP backend

The user-facing guide is [HIP.md](../HIP.md). The parts of it that are mechanism:

### Prefill GEMM on the int8 matrix cores

A dense integer-weight GEMM with a multiple of 128 columns quantizes the activations to int8 (`quant_q8`) and runs the
8-bit WMMA, two 16-column steps per 32-column weight scale, folded once. On gfx1200 and gfx1201 (RDNA4) `gemmi_r_*`
runs the large ones, unpacking each weight straight into the matrix cores' registers instead of through shared memory,
with the same bits.

Two producers write the int8 rows themselves, so the GEMM after them skips `quant_q8`: the hyper-connection read's norm
(`rms_norm_streams_q8`) leaves its 8192-column output quantized for `hc_*_down_inject` and the inject GEMM after it
(`SAME_X`), and the routed experts' gate and up read their input from a second q8 slot (`MOE_GATE_X`, as on CUDA) that
the down GEMMs between them do not overwrite. Both share `q8_row16` with `quant_q8`, so the rows and the output are the
same bits (perplexity 4.2083 both, `--fixed-experts`). Per Qwen4 prefill chunk the quantized elements drop by 78 % and
the launches from 1366 to 795; prefill is 2.7 % faster at pp 4096 and 2.3 % at 32768, decode unchanged. The 515
quantizes a chunk still runs are the routed down projections'.

### QSA prompt gather

With the RDNA2 int8 path enabled the gather runs the wave32 kernel (`attn_prefill_gather_w32`: f16 or q8 cache,
head_dim 256, 8 query heads a KV head, one wave a block, a lane a selected cell, f16x2 dots for Q K and one online
softmax a wave). `STRATA_QSA_GATHER_WMMA=1` runs `attn_prefill_gather_wmma` on gfx12 after hipfire's gathered WMMA
kernel: the query heads of a KV head are the rows of a 16-row tile, scores and P V are WMMA over 64-cell tiles, V goes
through shared memory, the softmax stays fp32. An f16 or q8 cache (a q8 K row is dequantized to f16 fragments in
registers, a q8 V row while staged to shared memory), head_dim 256 and up to 16 query heads a KV head take it.

Qwen4-35B-A3B UD-Q4_K_XL, `--mtp 0`, three rounds against the fp32 gather: prefill +12.1 % at pp 16384 and +13.9 % at
32768; decode after the prompt -0.8 % at 16K (hit rate 0.3 points lower) and within noise at 32K. Qwen3.8-Flash-Next
UD-IQ4_XS with `--kv q8`, chunk 8192: prefill +14.4 % at 32768 and +14.3 % at 65536, decode within noise.

Mean KLD per scored token, both kernels from 1024 positions on and `--fixed-experts`:

| text, context | fp32 vs WMMA gather | llama.cpp (CPU) vs fp32 | llama.cpp vs WMMA |
|---|---|---|---|
| prose (wikitext-2), 32K, 2 chunks | 0.0151 | 0.0171 | 0.0172 |
| code (llama.cpp sources), 32K, 2 chunks | 0.0072 | 0.0080 | 0.0081 |
| prose, 64K | 0.0129 | 0.0153 | 0.0157 |
| code, 64K | 0.0059 | 0.0068 | 0.0069 |

Two runs of the fp32 gather differ by as much as the two kernels do (0.015-0.019 on prose): the engine is not
run-to-run deterministic with the CPU computing part of the experts, while the kernel returns the same bits launch
after launch (`attn_prefill_gather_wmma_matches`). A passphrase at 35 % of a 32K and a 64K prompt was recalled in 3 of
3 runs with either kernel.

### Wave reductions and the dense prefetch

`warp_sum`, `warp_max`, `warp_min` and the unsigned forms, plus `warp_sum_scatter`, are written out with the xor offset
as a template argument (`xor_lanes<M>` in `compat.h`): offsets 1 to 8 become a DPP `row_xmask` move and 16 a
`v_permlanex16`, where `__shfl_xor` goes through `ds_bpermute` and the LDS crossbar. `STRATA_HIP_DPP=0` restores it, at
1-2 % decode. Both are plain data moves in the same order, so the output is bit-identical (checked on gfx1151); Qwen4
at `--mtp 2` gains +1.1 % decode after pp 512 and +2.0 % after pp 4096 (noise 0.4 %). The other `__shfl_xor_sync`
sites (softmax, flash attention, the `quant8` groups, top-k) still use `ds_bpermute`.

Decode with experts on the CPU leaves the GPU waiting in `moe_combine` until the worker's result is in. On gfx12 a
kernel launched before the combine reads the next layer's dense weights in that wait - its hyper-connection read, then
the mixer's projections, the first 48 MiB - one dword per 128-byte line, so they are in L2 and the 64 MB Infinity Cache
when that layer's GEMVs run. `STRATA_DENSE_PREFETCH` (48 MiB by default) does this; it returns at once when every
expert of the token is resident and stops when the worker's done flag shows up, so it does not delay the combine.
Qwen4-35B-A3B UD-Q4_K_XL, `--mtp 2`, 6000 MB of expert slots, three rounds: +1.7 % decode after pp 512 and +2.3 %
after pp 4096 (noise 0.6 %), prefill unchanged.

### Qwen4-35B-A3B's 16 GB allocation

Four things carry 36 GB of Q4_K_XL onto an RX 9070 XT (`--ctx 8192 --mtp 0`, 3841 MB of weights and state and 5051
resident experts, 2494 tok/s prefill at 4096 and 91.8 tok/s decode):

- The dense weights come from 64 MiB chunks instead of one `hipMalloc` each. `hipMalloc` rounds to 2 MiB and Qwen4 has
  487 dense tensors under 2 MiB, so the one-each plan spent 4281 MB where Vulkan's spent 3715. The arena takes the
  tensors' own bytes; `STRATA_WEIGHT_ARENA=0` turns it off.
- The dense GEMV sizes its rows a warp by the card's CU count, about two blocks a CU, instead of fixed row thresholds.
  The old rule missed the small shapes: `hc_attn_up` 8192x256 Q8_0 runs 12.9/25.5/22.5/6.7/9.2 us at rows a warp
  1/2/4/8/16. The MoE GEMV follows the same rule, and its down projection keeps 2.
- The expert pools leave 16 MiB above `--vram-margin` for what is allocated after them (the cache's tables, the
  worker's mailbox, HIP's 2 MiB rounding of each buffer); without it the after-load check failed by a few MB.
- `STRATA_KV_HOST=all` on HIP: the cache is `hipHostMalloc` memory, so a sparse layer only the GPU reads gets the
  non-coherent allocation and scattered reads cost 433-461 us a decode launch against 151-194 coherent.

### Parity against Vulkan

Decode is bit-identical to Vulkan on the first four models checked. Batched prefill can differ at a near tie: of long
prose prompts (64-79 tokens) 4 of 5 agree token for token on the 35B, 2 of 2 on the dense 9B and 1 of 2 on the dense
27B, and with the calibrated MTP drafts on, which verify different batch shapes, 1 of 7 such probes flips.

### Inkling 2 fast kernels

`ink_attn_prefill_128_wm` (prompt) and `ink_attn_128_g3` (decode, three query heads sharing a KV head in one block)
with the decode chunk partials merged warp-strided (`ink_attn_merge_ws`). Both run the `q8` cache format on either
side, so `--kv` pairs like `f16-q8` and `q8` work: q8 K rows ride through shared memory as packed 8-byte units and are
expanded there, halving the KV memory for 1038 pp / 48.1 tok/s against f16's 1200 / 50.4. Both sum in another order
than the default kernels and the default path must not change greedy output, so they are opt-in. On a 7800 XT with
alternating runs and a browser open: older kernels 701, 908, 1001 tok/s at pp 512-4096 and 51-62 decode; faster
kernels 1531, 1648, 1686 and 52-66.

### CUDA QSA gather numerics

The opt-in CUDA gather and the default masked/tile attention are not byte-identical. Gather retains Q and softmax
weights in FP32 and sums in a different order; the masked tensor-core path rounds those operands to FP16 for its MMAs,
which can change low-order values and eventually a greedy token choice. `cuda_qsa_gather_matches_masked_attention_at_sparse_and_causal_boundaries`
compares both routes at sparse-selection and causal/chunk boundaries and requires relative RMS error below 0.02 and
maximum absolute error below 0.01; `cuda_qsa_gather_turbo_pairs_match_masked_attention` does the same for TurboQuant K,
V and K+V. A numerical tolerance check, not a claim of bitwise parity.

## LoRA

The user-facing flags and the support matrix are in [LORA.md](../LORA.md). The rules for how a target is applied:

- With `--gpu` on CUDA, Vulkan and HIP an adapter is added at run time, y = W x + m B (A x), and the matrix keeps its
  quantization. The factors take VRAM as F32, B with the rank rounded up to 64; the load prints their size.
- A target is held as an F32 copy instead where that takes less than its factors, where it is F32 already, and where the
  GPU has no run-time step: the hyper-connections (`hc_*`), `ple_value`, and every target of a file with rotated
  inputs. So are all targets but `output.weight` on Metal, and on the CPU without `--fast-cpu`. The copies are made in
  host RAM and count toward `--max-ram`.
- With `--fast-cpu` an adapter costs almost nothing: 8.7 tok/s against 8.5 without it (Ternary Bonsai 2B, a rank-1
  adapter on 48 tensors, i5-8365U).
- The per-expert `ffn_down_exps` part runs on the GPU on CUDA, so prefill and decode keep their normal paths. On Vulkan
  and HIP an adapter with that part, and on files with rotated experts any adapter, makes prefill run token by token and
  decode slower. MTP drafts still work.


## Memory and cache behavior


- The RAM watchdog (`--watchdog`, or `rusting_strata::memory::enable_ram_guards()` when
  embedding) is opt-in and off by default. It polls available RAM every 500 ms and
  hard-exits the process with status 3 and a `*** RAM WATCHDOG TRIP [...]` line on stderr,
  to stop dirty pages spilling to the pagefile and wearing the SSD. It never trips on
  healthy high utilization, only near the floor or on detected spill, pagefile growth or a
  read storm. `STRATA_RAM_FLOOR_MB` sets the floor (default 2048, clamped 512-16384) and
  takes effect only once armed; there is no kill-switch after that, and a machine already
  below the floor trips after ~2 s by design. `STRATA_WD_READ_STORM=0` leaves only the
  read-storm sub-trips off (scattered-ops, sustained-bandwidth, decode-amplification).
  Windows also runs the working-set governor, which trims toward measured private commit
  plus file room as a soft quota, never below private + 512 MiB; `STRATA_WS_CAP_MB`
  tightens that target, never below private + 2 GiB. Linux is watchdog-only: below-floor
  and swap-pagefile trips work, the process-IO and read-storm counters do not exist there.
  Other platforms do not spawn the watchdog, since available RAM cannot be measured.
  Embedding that bypasses both `run()` and `Engine::runner` is uncovered unless the harness
  arms the guards itself.
- `STRATA_CUBIN_CACHE_DIR` moves **only** the compiled CUDA cubins, for when several runs
  or a service need to share a writable directory. It is not an alias for `XDG_CACHE_HOME`:
  routing profiles, calibration results and the HIP paths stay where that variable (or
  `%LOCALAPPDATA%`, or `~/.cache`) puts them, and an empty value is treated as unset. The
  cache key is unchanged — it hashes the generated source, the target architecture and the
  NVRTC tag (toolkit version plus `STRATA_NVRTC_OPTS`) — so a cubin is reused only for the
  same triple and the NVRTC version and architecture guards still apply. Writes are
  published by rename, so parallel processes cannot read a partial cubin.
- The paged KV copy path (`--kv-stream`): pages move on a side queue so the copy engine
  overlaps compute, and the event wait that retires a page is ordered against the decode
  submission rather than the copy, which is why a pool budget can look idle at the moment a
  page is still in flight. The user-visible contract is [KV_STREAM.md](../KV_STREAM.md).
