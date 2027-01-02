# NemoChonk Nano files, MTP, precision and GPU tuning

Start with [MODELS.md](../MODELS.md#nemochonk-nano-95b-a7b-ud-iq2_xxs-27-gb-and-ud-q8_k_xl-58-gb), which
says what to download and how to run it. Set `MODEL` to the local GGUF path before running the comparisons below.

## MXFP4 files and Gyro

The model's own precision is MXFP4: the file llama.cpp's converter
makes from Mistral's weights (MXFP4 experts, the rest BF16, the MTP head inside) runs on Vulkan, HIP and the CPU.
ggml-org's MXFP4 file has the head in a separate `mtp-*.gguf`. HIP also runs AtomicChat's MXFP4_MOE build (MXFP4
experts, the rest Q8_0). CUDA also supports MXFP4 experts. Use `STRATA_DS_GPU=0` to run on the CPU.

NemoChonk Gyro files such as Gyro-M-Fast need an input rotation that this forward does not implement.
Both `check` and model loading reject files with `prism.hadamard.version`. Use a non-Gyro GGUF.

## MTP, cache, tool calls and reasoning

- `--mtp N` drafts up to N tokens a step (at most 3) with the MTP head in the main file. A file without one takes
  `mtp-<model file name>` from its folder, or the only MTP head there; `--mtp-model PATH` names another head file and
  wins over both. Without either flag nothing is drafted.
- An accepted draft costs no step of its own, and any sampler and grammar work; a rejected one can flip a near tie.
  `timings` carry `draft_n` and `draft_n_accepted`.
  - Where the card chooses the experts itself (see [below](#gpu-paths-fast-mode)) each step checks as many drafts as
    pay, none included. Elsewhere one draft a step is checked if the head gives it at least 0.7.
    `STRATA_NEMO_MTP_MIN_P` sets such a bound for both; 0 with `--mtp N` checks N drafts in every step.
    `STRATA_NEMO_MTP_MIN_CTX` (default 0) sets a context length below which nothing is drafted.
  - `serve` measures what a draft costs on your card. `bench` and the other commands, requests with a seed and those
    without sampling use fixed proportions measured on an RX 9070 XT, so that a reply does not depend on the clock;
    `bench` can then show less than `serve` reaches.
  - `STRATA_NEMO_CHECK_MTP=1` runs every token checked with its drafts one at a time as well and prints the logits'
    relative error and argmax of both.
- After a prompt the expert cache takes the experts the prompt used most, before the first reply token.

  `STRATA_NEMO_RESEED=N` caps the experts copied, 0 turns it off, as do
  `STRATA_NEMO_NOADMIT=1` and `--fixed-experts`.
- `--vram-margin` caps the weight budget, which is `STRATA_DS_GPU_FRACTION` (default 0.8) of the free VRAM; in fast mode
  on Vulkan a prompt's buffers leave the margin free too.
  `--kv-host` has no effect: the K/V is on the card up to 2048 tokens and on the host past that, in fast mode on Vulkan
  on the card there too.
- Tool calls: the template renders `tools`, earlier calls and `tool` messages as llama.cpp does; a reply's
  `[TOOL_CALLS]name[ARGS]{...}` goes out as OpenAI `tool_calls` (finish reason `tool_calls`), and a call that does not
  parse stays in `content` as the model wrote it. `tool_choice` `none` bans the call token; `required` makes the reply
  start with a call (after the think block, if the model opens one); a named function also forces its name, and its
  arguments are held to a JSON object by a grammar (to the function's `parameters` when they have `properties`).
  `parallel_tool_calls: false` keeps the first call. Content given as a list of text parts is joined without a
  separator, as the template does.
- The engine's sampler applies (the GGUF's `general.sampling.*`, the flags, a request's sampling fields, `seed`,
  `logit_bias` and grammar); without a temperature decoding is greedy. The text between `[THINK]` and `[/THINK]`
  arrives as `reasoning_content`, the rest as `content`. `--thinking-budget` and a request's `thinking_budget` end
  the reasoning with `[/THINK]` after that many tokens.
- `reasoning_effort` takes the template's levels `low`, `high` and `max`; `none`, `off` and `minimal` give `low`,
  `medium` gives `high`, `xhigh` gives `max`, a number from 0 to 1 picks by thirds. No value is `high`, the template's
  default (`--reasoning-effort` sets another for `serve` and `chat`); `--think false` or `enable_thinking: false`
  gives `low`. The template has no level without reasoning, so thinking cannot be switched off.
- The recurrent state and the K/V cannot be cut back. In fast mode `serve` continues from a checkpoint of the
  conversation. Without it a request reuses the cache only when its prompt starts with every token fed before.

## GPU paths (fast mode)

`STRATA_NEMO_FAST=1` runs the prompt and the decode token on the card: the recurrent layers, the indexer and the
attention, and the experts that fit in VRAM, with the rest computed by the CPU at the same time. It is the path to
use on a 16 GB card. The measured speed is in
[results/nemochonk-9070xt.md](../results/nemochonk-9070xt.md), and the mechanism, the per-backend kernels and the
tuning variables are in [internals.md](internals.md#nemochonk-nano-gpu-paths).

What to set:

- `STRATA_NEMO_CHUNK` is the prompt chunk in tokens and goes before `--chunk`. With neither: 1024, or 8192 in fast
  mode. `--chunk dynamic` takes the largest size that fits.
- On a 16 GB card leave the expert cache a budget: `STRATA_DS_GPU_EXPERTS` in GB, or `--vram-margin`. A fraction of
  0.95 slowed long prompts by a third to a half and gained 2-3% of decode at most.
- `--arena` on a discrete card moves the routed experts into host RAM the GPU copies from directly. The MXFP4 file
  needs 48 GB for it, and all of them fit with 64 GB of RAM; on RADV the GTT size is a limit too. When not all of them
  fit, the load warns: leave `--arena` out then, or make room for all of them.
- `--fixed-experts` (or `STRATA_FIXED_EXPERTS=1`) keeps the experts in VRAM as they are after the first prompt, so a
  repeated prompt gives the same text. It is slower.
- On HIP cap the expert cache as on [GigaChat 4](../MODELS.md#gigachat-4-37b-a4b-q4_k_m-23-gb).

Fast mode rounds differently from the default path and can flip near ties.

## Weight precision

- A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 values an E4M3 value
  times one power of two) is repacked at load as MXFP8, 33 bytes a block instead of 64, bit-exact or not at all; a
  matrix with one block off the grid stays BF16. With `STRATA_VERBOSE=1` a line gives the count and sizes. On the CPU,
  Vulkan and HIP (CUDA has no MXFP8 kernels); `STRATA_NEMO_NOFP8=1` turns it off.
- The published BF16 weights are off that grid. `STRATA_NEMO_FP8=1` rounds the matrices for which the original
  checkpoint gives FP8 block scales (attention, indexer queries, shared experts, dense FFN, MTP projection), with the same
  scales. `STRATA_NEMO_FP8=2` also rounds the projections of the recurrent layers and the output head, for which it gives
  none: an approximation. The load prints the bytes saved. On 3 x 4096 wikitext tokens perplexity against BF16 stayed within
  0.005 (7.758); the top token agreed in 97.6 % (`1`) and 96.1 % (`2`) of the positions, 99.0 % without rounding.

## GPU execution

On CUDA, `STRATA_NEMO_CUDA_MOE=1` runs the clamped squared ReLU between the expert projections on the GPU.
It also enables grouped GPU experts for prompt chunks. GPU rounding can change the selected tokens.
The default keeps the original routing and activation behavior and skips unsupported GPU work.
CUDA attention stays on the host by default.

Set `STRATA_NEMO_FAST=1` to try the faster paths on CUDA, Vulkan or HIP. CUDA and Vulkan can keep the prompt
streams on the card. For HIP and Vulkan details see [GPU paths](internals.md#nemochonk-nano-gpu-paths). Fast mode favors prompt experts used
more than four times when filling the GPU cache. A prompt chunk's experts run in one call instead of
192 MB groups: the ones not in VRAM stream through three 64 MB slots, with the
same results. During decode, resident experts use grouped
matrix-vector products when their addresses fit the kernel. CUDA keeps prompt chunks of up to 8192 tokens on the GPU when the weights and scratch fit.
On Ampere and newer cards it uses tensor cores for the 16 query heads and splits long-context decode
attention across groups of 128 keys. The CPU can start work on missing experts during the GPU mixer.
For CUDA chunks of at least 2048 tokens the engine requests the next layer's missing expert pages
in the background unless the weights are preloaded or in the arena. Set `STRATA_DS_NOPREFETCH=1` to skip this.
Use `--chunk 1024` to leave more room for cached experts on smaller cards. `STRATA_NEMO_NOGDP=1` keeps
the recurrent state on the CPU. These changes can alter token choices. Leave fast mode unset for baseline comparisons.

On Ampere and newer CUDA devices, add `STRATA_NEMO_WY=1` to fast mode to process the recurrent
scan in 16-token blocks. The scan uses BF16 tensor cores with FP32 state and reuses the convolution
input buffer for scratch. Chunks shorter than 128 tokens keep the direct scan. This option also
combines squared ReLU and Q8 packing for eligible expert down projections. With `STRATA_CUDA_BLAS=1`
the dense IQ3_S and IQ3_XXS projections can use cuBLAS from 2048 tokens, with 128 MiB of scratch
plus library overhead. These options change rounding and can change greedy tokens.
`--llama-numerics` disables both.

For a long-running single-GPU CUDA process, `STRATA_NEMO_PIN_MIB` sets an optional budget in MiB
for a pinned copy of off-card experts. Leave it unset for short runs. In fast mode the first grouped
prompt pays the copy cost after routing has populated the GPU cache. The engine packs complete layers
up to the budget, checking for 3 GiB of available system RAM beyond each allocation. The driver can
refuse an allocation. Pinned pages stay in RAM until the model is dropped.

Once any layer is packed, the engine keeps the current GPU placement and stops promoting or reseeding
experts. An expert removed to make room for a growing context can still fall back to the file.
Packed layers group adjacent uploads and default to `STRATA_NEMO_CPUMIN=0` for prefill. CPU decode can
also read the pinned copy. This can change token choices and slow decode when later prompts use
different experts. Do not combine this option with a host arena.

Past 2,048 keys, fast mode can run Nano's indexer and sparse attention on the GPU.
Each query scores only the keys it can see. The best 2,048 positions are kept in sequence order,
with earlier positions winning ties. Each attention layer keeps a GPU copy of its key, value and
indexer rows. When decode updates the cache on the GPU, the host reads back new rows as needed.
The GPU path handles Nano's 16 attention heads of width 256 and four index heads of width 128,
up to 32,768 keys, 1,024 queries per chunk and 16,777,216 query-key pairs per chunk. Larger shapes
or insufficient device memory use CPU attention. On CUDA, Vulkan and HIP these limits apply only
outside the [prompt path on the card](#gpu-paths-fast-mode), and on Vulkan chunks of 16 queries or more are scored on
cooperative matrices. Set `STRATA_NEMO_NOGPUATT=1` to disable this path.

```bash
STRATA_NEMO_FAST=1 rustingstrata bench --backend cuda --model "$MODEL" --ctx 9216 --pp 256,2048,4096,8192 --tg 65 --reps 2 --threads 6
STRATA_NEMO_FAST=1 rustingstrata bench --backend vulkan --model "$MODEL" --ctx 9216 --pp 256,2048,4096,8192 --tg 65 --reps 2 --threads 6
```

## Quality checks

`perplexity` scores NemoChonk on the tokens `llama-perplexity` scores: BOS in front of the text and in place of each
chunk's first token. `llama-perplexity --kl-divergence --kl-divergence-base FILE` reads its `--kld-base` file and
compares llama.cpp's logits with this engine's over whole distributions.

`score` on 48 teacher-forced tokens after a 1024-token prompt gives the CPU's top token 48 times out of 48 with the
prompt-chunk path (47 of 48 with the CPU path for the recurrent layers and attention); the mean gap of the top token's
log-probability to the CPU is 0.033 against 0.028. `STRATA_NEMO_CPUMIN` moves a few experts' arithmetic from the
GPU to the CPU, which flips near-ties in greedy text (at 28 and 32 on one prompt), so a text compared across settings
is not a regression test.
