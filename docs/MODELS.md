# Models

Which GGUF files RustingStrata runs, with which command, and what is limited per model. Flags are in
[USAGE.md](USAGE.md). Speed tables are in [BENCHMARKS.md](BENCHMARKS.md).

## Architectures

| Model family | `general.architecture` | GPU | Decoding | Notes |
|---|---|---|---|---|
| Qwen3 | `qwen3`, `qwen3moe` | CUDA or Vulkan with `--gpu`, CPU without it | sampling | |
| Qwen3-Next | `qwen3next` | same | sampling | |
| Qwen3.5 / Qwen3.6, [Ternary Bonsai 2](#ternary-bonsai-2-2b-and-9b-ptq1_0) | `qwen35`, `qwen35moe` | same | sampling | |
| Qwen3.8-Flash-Next, [Qwen4-35B-A3B](#qwen4-35b-a3b-ud-q5_k_m-395-gb) | `qwen4exp` | same | sampling | pass the first shard |
| [MiniCPM5-15B-A2.5B](#minicpm5-15b-a25b) | `minicpm5_moe` | CUDA with `--gpu`, CPU without it | sampling | text; `--mtp 0` |
| SenseNova-Loop | `sensenova_loop` | same | sampling | |
| Recursive Flint | `flint` | same | sampling | |
| [Gemma 4](#gemma-4-26b-a4b-ud-q4_k_xl-17-gb) | `gemma4` | opens the GPU itself | greedy only | attention runs on the CPU |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash-iq2_xxs-249-gb) | `deepseek41` | CUDA, Vulkan | greedy only | pass the first shard |
| [GLM-5.3-Flash](#glm-53-flash-ud-q2_k_xl-119-gb) | `glm5-next` | CUDA | greedy only | pass the first shard |
| [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb) | `hy_v4_flash` | CUDA or Vulkan | greedy only | pass the first shard |
| [Kolibri 1.1](#kolibri-11-q4_k_m-434-gb) | `kolibri1` | CUDA or Vulkan | greedy only | |
| [GigaChat 4](#gigachat-4-37b-a4b-q4_k_m-23-gb) | `gigachat4` | CUDA, HIP on AMD | greedy only | MTP drafts, Vulkan untested |
| [Inkling 2 Mini](#inkling-2-mini-iq4_nl-176-gb) | `inkling2_loop`, `inkling2` | CUDA or Vulkan | sampling | |
| Raon-1 mini | `raon1` | CUDA or Vulkan | greedy only | |
| [NemoChonk Nano 95B-A7B](#nemochonk-nano-95b-a7b-iq2_m-35-gb-q4_k_m-59-gb-mxfp4-60-gb) | `nemochonk` | Vulkan tested, CUDA and HIP untested | sampling | text only, tool calls |

The rows from Gemma 4 down have their own forward:

- They open the GPU by themselves. `--gpu` is not needed.
- The experts that do not fit in VRAM run on the CPU.
- The chat page of one server loads them like the other models.
- `rustingstrata calibrate` measures their prefill chunk too, except for DeepSeek. See [CALIBRATION.md](CALIBRATION.md).

Every model runs with `chat`, `generate`, `serve` and `bench`. `score` runs the Qwen-family rows, MiniCPM5, Kolibri 1.1,
GigaChat 4, NemoChonk Nano and Inkling 2. `check` is in [USAGE.md](USAGE.md). Image input is in [VISION.md](VISION.md).

VRAM variables of these models:

| Name | Default | What it does |
|---|---|---|
| `STRATA_DS_GPU_EXPERTS` | unset | VRAM budget in GB for the weights and the expert cache |
| `STRATA_DS_GPU_FRACTION` | per model | Share of the free VRAM the weights take when no budget is set |
| `STRATA_DS_GPU` | `1` | `0` runs everything on the CPU |

`STRATA_DS_GPU_FRACTION` defaults to 0.9 for Gemma 4, GLM and Inkling 2, and to 0.95 for DeepSeek and GigaChat 4. On
a card with less than 8 GB free it is 0.6 for Inkling 2 and 0.8 for DeepSeek and GigaChat 4. A pair such as
`0.6,0.9` sets both values.

## GGUF types

| Group | Types |
|---|---|
| Float | F32, F16, BF16, F8_E4M3 |
| Legacy | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1 |
| K-quants | Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K |
| I-quants | IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL |
| Low-bit and ternary | Q1_0, Q2_0, PQ2_0, TQ1_0, TQ2_0, PTQ1_0 |
| FP4 | MXFP4, NVFP4 |
| Trellis types of agentionai's llama.cpp fork | TQ2_T, TQK6, TQK7 |

MXFP4 runs on Vulkan and the CPU; CUDA and HIP have no MXFP4 kernels. On Vulkan it matches the CPU decode bit for bit
except for blocks with the two smallest scales (E8M0 exponent 0 or 1, values below 2^-123): their halved scale is an
f32 subnormal, and a device that flushes subnormals, as RADV does, gives 0 there.

The Gyro files of agentionai load too. Their names say TQ1_0 and TQ2_0, but the experts are stored in the trellis
types.

- `Gyro-S-TQ1_0` (TQK6, TQK7) is tested on CPU, CUDA and Vulkan. `Qwen3.8-Flash-Next-Gyro-S-TQ1_0` is a 58 GB file.
- `Gyro-M-TQ2_0` (TQ2_T) has the same layout but was not run here.
- Gyro-L (TQP5 to TQP7) is not supported yet.

## MiniCPM5-15B-A2.5B

Download a GGUF from [OpenBMB](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) and start, for example:

```bash
rustingstrata serve --gpu --backend cuda --model MiniCPM5-15B-A2.5B-Q4_K_M.gguf --ctx 8192 --mtp 0
```

The current MiniCPM5 GPU implementation requires CUDA; Vulkan and HIP are not implemented for this architecture.
The model is text-only. The server processes each slot's prompt separately and interleaves individual decode steps. Speculative
decoding (MTP, n-grams or the separate DSpark draft model) is not implemented for MiniCPM5. For split GGUFs, pass the
first shard.

## Qwen models

```bash
rustingstrata chat --gpu --model <file>.gguf
```

Decode is greedy "The capital of France is" with `--gpu` (CUDA / Vulkan, second run) on an RTX 3060 12 GB with a
Ryzen 5 7600X and 32 GB RAM.

| Model | Types | Decode |
|---|---|---|
| Qwen3.5-2B (fine-tune) Q4_K_M | Q4_K, Q6_K, ... | 208 / 208 tok/s |
| Qwen3-4B-Instruct-2507 Q4_K_M (dense) | Q4_K, Q6_K | 104 / 110 tok/s |
| Qwen3.5-9B Q5_K_S | Q5_K, Q6_K, Q8_0 | 51 / 53 tok/s |
| Qwen3-30B-A3B-Instruct-2507 UD-Q2_K_XL | Q2_K to Q6_K | 114 / 123 tok/s |
| Qwen3.8-27B UD-IQ3_XXS (dense, 10.8 GB on GPU) | IQ1_S to IQ4_XS, Q2_K to Q8_0 | 20.6 / 20.5 tok/s |
| Qwen3.6-35B-A3B UD-IQ4_XS (57% of experts fit in VRAM) | IQ3_S, IQ4_XS, Q6_K, Q8_0 | 94 / 96 tok/s |
| Qwen3-Next-80B-A3B-Instruct UD-IQ1_S (most experts on the CPU) | IQ1_S to IQ4_NL, Q4_K to Q8_0, BF16 | 92 / 90 tok/s |
| Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (64 GB in two files, pass the `-00001-of-00002` one; 18% of experts fit in VRAM, and with 32 GB RAM the rest are partly read from disk) | Q2_0, IQ1_M to IQ4_XS, Q6_K, Q8_0, F16, BF16 | 22 / 20 tok/s |

## Qwen4-35B-A3B (UD-Q5_K_M, 39.5 GB)

```bash
rustingstrata chat --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
rustingstrata serve --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --parallel 4 --ctx 16384
```

- Pass the `-00001-of-00002` file. The second shard holds the 14.3 GiB n-gram table, which stays in RAM.
- The file does not fit in 12 GB of VRAM. The most used experts stay on the card. The rest run on the CPU.
- `--mtp N` drafts N tokens a step with the MTP layer of the file. See [USAGE.md](USAGE.md).
- `serve --parallel N` works.
- Splitting the layers over two GPUs is in the code but was not run on two cards.

A request's `reasoning_effort` sets the thinking level of the chat template:

| `reasoning_effort` | Level in the prompt |
|---|---|
| `xhigh`, `max` | `xhigh` |
| `high`, `medium` | `high` |
| `low`, `minimal` | `low` |
| `off`, `none` | `off`, thinking is off |
| any other value | ignored |

- Without a level, thinking on renders `high`. Thinking off (`--think false`, `enable_thinking: false`) renders `off`.
- When the level and `enable_thinking` contradict each other, thinking is off.

Quality: same top token as llama.cpp (1579b02) at 618 (CPU), 615 (CUDA) and 618 (Vulkan) of 640 steps. llama.cpp
agrees with itself at 613 of 640. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Ternary Bonsai 2 (2B and 9B, PTQ1_0)

```bash
rustingstrata chat --model Ternary-Bonsai-2-9B-PTQ1_0.gguf --gpu
```

- PrismML's files: `Ternary-Bonsai-2-2B-PTQ1_0.gguf` (429 MB) and `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (2.0 GB).
- They are Qwen3.5 dense models (`qwen35`) with every weight in PTQ1_0, 1.75 bits a weight.
- The Q2_0 files of the same models load too.

Quality: llama.cpp does not read PTQ1_0, so the reference is llama.cpp (GigaChat 4 branch at 0541e50e2) on the Q2_0
file. The PTQ1_0 file gives the same top token at 637 of 640 steps (99.5%), 2B and 9B, CUDA and Vulkan.

## Gemma 4 (26B-A4B UD-Q4_K_XL, 17 GB)

```bash
rustingstrata chat --model <file>.gguf
```

- `--kv`, `--chunk`, `--parallel` and `--cache-ram` have no effect.
- Decoding is greedy.
- Image input needs `--mmproj`. See [VISION.md](VISION.md).

Speed on the reference machine (RTX 3060 12 GB), a 595-token prompt and 64 reply tokens, warm page cache: prefill
109-114 tok/s, decode 34 ms/token (29 tok/s). llama.cpp was not run here. A user report has it well ahead on an RTX
4070 SUPER.

## Kolibri 1.1 (Q4_K_M, 43.4 GB)

The file is [Aleph-Alpha/Kolibri-1.1-GGUF](https://huggingface.co/Aleph-Alpha/Kolibri-1.1-GGUF).

```bash
rustingstrata chat --model Kolibri-1.1-Q4_K_M.gguf
rustingstrata serve --model Kolibri-1.1-Q4_K_M.gguf --addr 127.0.0.1:8080
```

- The GPU is CUDA when an NVIDIA card and driver are present, Vulkan otherwise. `--backend vulkan` or `--backend cuda`
  picks one.
- `--think` sets the "Reasoning effort" system section of the chat template.
- Decoding is greedy. The model's thinking arrives inside `content`.
- The file is larger than 30 GB RAM and 12 GB VRAM together. The experts that are not on the card are then read
  from the drive, and the first request after a start is slower.
- Vulkan was run on the RTX 3060 only, not on an AMD or Intel card.
- On Vulkan, one attention kernel needs about 35 KB of workgroup shared memory. On a card with a smaller limit that
  attention runs on the CPU.

Quality: same top token as llama.cpp at 45, 46, 44 and 46 of 48 steps after prompts of 2k, 3.8k, 16k and 32k tokens.
Two llama.cpp runs of the same file agree with each other at 40-45 of 48. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## NemoChonk Nano 95B-A7B (IQ2_M 35 GB, Q4_K_M 59 GB, MXFP4 60 GB)

A Mistral hybrid model: recurrent layers and attention layers over three residual streams, a latent MoE with 512
experts. The loader follows llama.cpp PR 35028. The model's own precision is MXFP4: the file llama.cpp's converter
makes from Mistral's weights (MXFP4 experts, the rest BF16, with the MTP block, which is not run) runs on Vulkan and on
the CPU. CUDA and HIP have no MXFP4 kernels and stop at load with that message; `STRATA_DS_GPU=0` runs it on the CPU.

```bash
rustingstrata serve --backend vulkan --model NemoChonk-Nano-IQ2_M.gguf
```

- Text only: there is no vision and no MTP head; a request with images is refused.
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
- The model card says it was trained on sequences of 2048 tokens. Longer prompts run; their quality is not measured
  here beyond one check: a number hidden in the middle of a 65397-token prompt was found.
- The recurrent state and the K/V cannot be cut back. A request reuses the cache only when its prompt starts with
  every token fed before, otherwise the prompt is read again from the start. The template leaves the thinking out of
  an earlier answer, so a second turn in `serve` usually reads the whole conversation again; `chat` keeps the
  cache and the thinking.
- Vulkan was run; CUDA and HIP were not.
- A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 values an E4M3 value
  times one power of two) is repacked at load as MXFP8, 33 bytes a block instead of 64, bit-exact or not at all; a
  matrix with one block off the grid stays BF16. With `STRATA_VERBOSE=1` a line gives the count and sizes. CPU and
  Vulkan only (CUDA and HIP have no MXFP8 kernels); `STRATA_NEMO_NOFP8=1` turns it off.

How it runs on the GPU:

- A prompt chunk (48 tokens or more, 4096 by default) runs on the GPU with its three streams and activations kept on
  the device between stages; per layer the router logits and the attention projections come back, for the expert
  choice and the attention's cache rows on the host, and the latent of a MoE layer whose rarely used experts run on
  the CPU. A recurrent layer is one device chain: the six projections, the conv, the delta-net scan over the chunk and the output
  projection, with the state staying on the GPU. The attention of a chunk runs on the GPU: while the context is within
  the indexer's `top_k` (2048 keys) as plain causal attention over all keys; beyond it the indexer scores, the top keys
  and the attention over them all come from the GPU, and only the attention output comes back. The keys are picked
  with the CPU path's order and tie-break (the GPU sums the scores in its own order, so they can differ in the last
  bits). On Vulkan devices with cooperative matrices the scores are computed on them from the f16 keys and each query
  split into two f16 halves, about as close to the CPU's as the f32 kernel's. Past `top_k` the
  K/V (f16, as the CPU path rounds them) and the indexer rows (f32) stay on the card between chunks: 12 KB a context
  token over the 8 attention layers (0.75 GB at 64K tokens, 3 GB at 256K), up to a quarter more while a buffer holds
  the room it grows into. The router, the latent projection and the shared expert go in one round trip. The routed
  experts of a chunk run in one call, the ones not in VRAM streamed through three 64 MB slots. With a transfer-only
  queue family (on RADV `RADV_EXPERIMENTAL=transfer_queue`) a slot fills while the GPU computes on the others; without
  one the copies and the GEMMs take turns. The staged experts that get at most `STRATA_NEMO_CPUMIN` tokens in the
  chunk run on the CPU instead, at the same time, so their weights do not cross PCIe. With `--arena` (Vulkan, a
  discrete GPU whose driver reports a cached host-visible heap) the experts outside VRAM are read at load into that
  host-visible memory, as many as fit with 6 GB of RAM to spare, and the GPU copies a streamed expert from there
  instead of the host copying it through the staging slots; the CPU expert paths read the same copy. The rest of the
  file stays mapped. It costs RAM for those experts (48 GB of the MXFP4 file's on a 64 GB machine) and load time
  to read them, and their pages leave the page cache, so before a later run without
  `--arena`, `cat` the file to `/dev/null`. Experts that do not fit keep the old path. With a transfer queue the copies to the card
  run at the same time as the compute, so the prompt runs faster; RADV offers it with
  `RADV_EXPERIMENTAL=transfer_queue` or the driconf option `radv_enable_transfer_queue=true`. On CUDA, HIP and a Vulkan
  device without such a heap `--arena` reads the whole file into RAM as for every model. A stage that should run on the GPU
  and cannot (a matrix not in VRAM, a shape the kernels refuse) runs on the CPU, with one warning per stage (recurrent
  layers, attention, MoE input, routed experts). The prompt-chunk kernels exist on Vulkan only. The ones added for
  this path need no more than 32 KB of shared memory; the int8 GEMMs of quantized weights need 40 KB (16-wide
  cooperative matrices) or 48 KB (32-wide): the routed experts, and in a quantized file such as Q4_K_M also the
  recurrent projections, the shared expert and the latent projection. On a device with 32 KB the routed experts run on
  the CPU (tested); the other stages were not tried there.
- With `--vram-margin`, Vulkan keeps a reserve free beyond the weight budget for this path's buffers: 512 MiB, 220 KiB
  per token of the prompt chunk and 15 KiB per token of `--ctx` (without `--ctx`, of at most 65536 tokens), about
  2.3 GiB at the default chunk and 65536 tokens. CUDA and HIP keep none.
- A decode token keeps the three streams, the recurrent state and the K/V on the GPU, so a mixer layer costs no
  round trip. Each MoE layer reads its router and block input back once, the experts in VRAM run as one grouped call,
  and the others on the CPU at the same time. This path holds for contexts up to 2048 tokens (the indexer's `top_k`);
  a longer context reads the caches back and decodes through the host path.
- The expert cache follows the text: the most used expert that missed takes the slots of a less used one, at most one
  a layer a token. With a 14 GB budget a decode token had 57% of its experts in VRAM, against 24% without it.

| Variable | Default | Effect |
|---|---|---|
| `STRATA_DS_GPU_EXPERTS` | unset (a share of the free VRAM) | VRAM budget in GB for the weights and the expert cache |
| `STRATA_NEMO_CHUNK` | `4096` | Prompt chunk in tokens |
| `STRATA_NEMO_GPU_MOE_MIN` | `48` | Chunks of at least this many tokens run their experts on the GPU |
| `STRATA_NEMO_NOADMIT` | unset | `1` keeps the expert cache as filled first |
| `STRATA_NEMO_NODEV` | unset | `1` keeps the streams and the attention on the host (the recurrent layers stay on the GPU) |
| `STRATA_NEMO_NOCHUNKDEV` | unset | `1` keeps the host chunk path: the streams of a prompt chunk on the host between stages (for comparisons) |
| `STRATA_NEMO_NOGDP` | unset | `1` runs the recurrent layers of a decode token on the CPU |
| `STRATA_NEMO_NOFUSE` | unset | `1` reads the router, the latent projection and the shared expert back in separate trips |
| `STRATA_NEMO_NOFP8` | unset | `1` keeps the BF16 matrices on an FP8 grid as BF16 instead of repacking them as MXFP8 |
| `STRATA_NEMO_CPUMIN` | `24` | A prompt chunk runs the staged experts that get at most this many tokens on the CPU; `0` streams them all |
| `STRATA_NEMO_NOGDPCHUNK` | unset | `1` runs the recurrent layers of a prompt chunk on the CPU |
| `STRATA_NEMO_NOGPUATT` | unset | `1` runs the attention of a prompt chunk on the CPU, the indexer's included |
| `STRATA_NEMO_NOGPUSEL` | unset | `1` picks the indexer's top keys of a prompt chunk on the CPU from scores read back (for comparisons) |
| `STRATA_NEMO_IDXSCORE` | unset | `f32` scores the indexer keys of a prompt chunk with the f32 kernel instead of cooperative matrices (for comparisons) |

Speed of the Q4_K_M file on an RX 9070 XT (16 GB), Vulkan, `--vram-margin 2048`, 64 tokens generated, mean of two runs,
with a 1024-token chunk whose experts ran in groups:
a prompt of 512 tokens prefills at 189 tokens/s and decodes at 21; a prompt of 2048 tokens prefills at 186 and decodes
at 15.5 (226 and 16.5 with `STRATA_VK_GFX_QUEUE=1`, the graphics queue family: on AMD the default is a compute-only
family so that a long prefill does not hold back the desktop, and this workload runs about 18% slower there). With
the recurrent layers and the attention of a chunk on the CPU, and a chunk of 256 tokens, the same prompts prefilled at
55 and 54 tokens/s. What is left of a 1024-token chunk is the experts: the ones not in VRAM stream through PCIe once a
chunk, 2 s of its 4.5 s at the link's 12 GB/s on the test machine's PCIe 3.0 x16. The MXFP4 file
(`bench --pp 512 --tg 256`, 3 runs, before the prompt chunk ran on the GPU) prefilled 55.7 tokens/s and decoded 17.0
with the default budget (12.9 GB, 3056 expert slots); its BF16 projections are larger than the Q4_K_M file's. With
the default 4096-token chunk, the attention past the top-k and the streamed experts on the GPU, the MXFP4 file
(`bench --pp 512,8192 --tg 64 --prompt-file`, a prose prompt, one run each, the build before and this one in turn,
twice) prefills 512 tokens at 141.4 and 143.0 tokens/s, against 104.6 and 102.0 before, and 8192 tokens at 296.5 and
302.6, against 113.1 and 112.0; decode after them stays within the runs' spread (14.9 and 14.7 after 512 tokens,
against 14.9 and 14.2; 13.6 and 13.6 after 8192, against 13.8 and 13.7). At 8192 tokens the 1024-token chunk gave
174.1 tokens/s and the 4096-token one 278.3 (one run each, before the experts were streamed). A 65397-token prompt in
`serve --ctx 69632` (a number hidden in the middle of German filler sentences, found) prefills at 263.9 tokens/s and
decodes at 8.8, the process peaking 2.2 GB above its weight budget of 12.5 GB (without `--vram-margin`, so no reserve:
the default budget is a share of the VRAM free at start, which was 0.6 GB less than in the 12.9 GB runs). The runs
with the 4096-token chunk used RADV without `RADV_EXPERIMENTAL=transfer_queue`, so the expert uploads did not overlap
the GEMMs. These are RustingStrata numbers only; the model has not been measured against llama.cpp yet.

Checks: the CPU forward agrees with llama.cpp to quantization noise. The GPU paths are compared with the CPU: on a
random-token input the logprob gap to the CPU run is the same (0.12 mean) for every GPU path of this engine, the older
projection-only one included, because the GPU GEMVs quantize their activations to 8 bits. `STRATA_NEMO_CHECK_GDP=1` and
`STRATA_NEMO_CHECK_DEV=1` run each recurrent layer, and each decode token, on the host path as well and print the
difference; `tests/nemochonk_dev.rs` checks the stream, K/V, attention and prompt-chunk kernels against host code
(the indexer scores, the attention over one K/V head, and the conv and expert sums past one launch's 65535
workgroups included), `tests/nemochonk_prefill.rs` the routed experts of a chunk (resident and streamed, MXFP4, Q8_0,
Q4_0 and Q4_K, an expert past 8192 uses, RADV's transfer queue, the CPU fallback under a 32 KB shared-memory limit),
and `tests/nemochonk_forward.rs` a small synthetic model's prompt path against the host path (`STRATA_NEMO_NOGDPCHUNK`,
`STRATA_NEMO_NOGPUATT`, `STRATA_NEMO_NOFUSE`): an 18000-token prompt in chunks past the top-k with the indexer
scores in two blocks, decode tokens and another chunk after them, a reset, a continuation, and two models open at
once, within 0.2% of the logit range and with no stage fallen back to the CPU, a second time with most routed experts
staged (streamed through the slots, the rarely used ones on the CPU), and a third time with those in the host-visible
arena, followed by loads without and with it that must each decide about it afresh.
`score` on 48 teacher-forced tokens after a 1024-token prompt gives the CPU's top token 48 times out of 48 with the
prompt-chunk path (47 of 48 with the CPU path for the recurrent layers and attention); the mean gap of the top token's
log-probability to the CPU is 0.033 against 0.028. `STRATA_NEMO_CPUMIN` moves a few experts' arithmetic from the
GPU to the CPU, which flips near-ties in greedy text (at 28 and 32 on one prompt), so a text compared across settings
is not a regression test. On the MXFP4 file the prompt chunk on the GPU and the host path (`STRATA_NEMO_NOGDPCHUNK=1
STRATA_NEMO_NOGPUATT=1 STRATA_NEMO_NOFUSE=1`) give the same 32 greedy tokens after a 5569-token prompt (`generate
--temp 0 -n 32`; decode then runs on the host path). On the MXFP4 file the Vulkan run and the CPU run (`STRATA_DS_GPU=0`) of `score` agree on
the Rome prompt below: top token " Rome" at log-probability -0.0077 against -0.0079, the same top 5, logits within
1.4% of the largest (prefill) and 1.6% (a decode token on the device path).

```bash
echo '{"prompt":[1,2599,9056,1398,10188,1460,13125,1046,1879,9056,1398,26048,1460,19639,1046,1879,9056,1398,36096,1460],"continuation":[1]}' > rome.json
rustingstrata score --backend vulkan --model NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf --input rome.json
STRATA_DS_GPU=0 rustingstrata score --model NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf --input rome.json
```

## GigaChat 4 (37B-A4B Q4_K_M, 23 GB)

The file is [ai-sage/GigaChat4-37B-A4B](https://huggingface.co/ai-sage/GigaChat4-37B-A4B).

```bash
rustingstrata chat --model GigaChat4-37B-A4B-Q4_K_M.gguf
rustingstrata serve --model GigaChat4-37B-A4B-Q4_K_M.gguf --addr 127.0.0.1:8080
```

- `--mtp 1` drafts one token a step with the MTP layer of the file. It is off by default.
- Thinking is on by default and arrives as `reasoning_content`. `--think false` gives an empty think block. So do
  `"think": false` and `"reasoning_effort": "none"` in a request.
- On an AMD card (`--backend hip`) cap the expert cache, for example `STRATA_DS_GPU_EXPERTS=4`, or it fills a 16 GB
  card. See [HIP.md](HIP.md).
- `serve` runs one untimed 512-token prefill at load (`warm-up: ... s` in the log), 10 to 17 s from a cold page
  cache. A request during it waits. `STRATA_WARMUP=0` skips it, but the first request then prefilled at 33 tok/s
  instead of 180 to 231.

Limits:

- Decoding is greedy.
- Only CUDA was run (RTX 3060). The Vulkan path is untested.
- MTP drafts need the GPU and no grammar. At a near tie the output with `--mtp 1` can differ from a run without it.
- The model scores every earlier key, so the cost of a token grows with the context.

Quality: same top token as llama.cpp at 625 of 640 steps (97.7%). Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## DeepSeek-V4.1-Flash (IQ2_XXS, 249 GB)

```bash
M=DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf
rustingstrata chat     --model $M [--think]
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

- Pass the first shard. The others are found next to it.
- For images use the 1214 release and its [deepseek41v projector](VISION.md).
- `STRATA_WARMUP=0` skips the 512-token server warm-up. The first request will start with a cold expert cache.
- Use `--backend vulkan --device 0,1` for two AMD cards. CUDA uses all visible devices by default.
- Set `STRATA_DS_PROF=1` to see each card's weight usage, attention layer count and expert cache hits and uploads.
  Token embeddings and the Engram lookup table stay in the memory-mapped GGUF.
- Decoding is greedy.
- Prompt plus reply is limited by the model's trained context from the GGUF (1,048,576). `STRATA_DS_CTX` lowers it.
  It was checked against llama.cpp only up to a 1425-token prompt.
- Tool calls work in `serve`, but this path was not run against the model itself.
- The experts that miss VRAM are read from the GGUF, so decode speed moves with the page cache. See
  [BENCHMARKS.md](BENCHMARKS.md).

## GLM-5.3-Flash (UD-Q2_K_XL, 119 GB)

```bash
M=GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00004.gguf
rustingstrata chat     --model $M
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

- Pass the first shard.
- It needs a CUDA card. The weights take 90% of free VRAM, about 10 GB on a 12 GB card.
- Decoding is greedy.
- Prompt plus reply is limited by the model's trained context from the GGUF (1,048,576). `STRATA_GLM_CTX` lowers it.
  The KV cache grows with the text, so RAM is the real bound.
- Long prompts were checked against llama.cpp up to 3.6k tokens.
- Short prompts cost more per token. The experts are read from the SSD once per 512-token chunk.
- Tool calls work in `serve`. The NextN/MTP layer is unused.
- The reasoning text comes back in `content` before `</think>`.

Quality: fed llama.cpp's own 64 tokens per prompt, the GPU path picks the same top token on 188 of 192 steps.
Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Hy4-flash (IQ2_S/IQ2_XXS, 85 GB)

```bash
M=Hy4-flash-AD-IQ2_S-IQ2_XXS-00001-of-00002.gguf
rustingstrata chat     --model $M
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

Pass the first shard.

| Flag or variable | What it does |
|---|---|
| `--backend vulkan`, `--backend cuda` | Picks the GPU backend. Default: CUDA with an NVIDIA card and driver, Vulkan otherwise (AMD, Intel) |
| `--device 0,1` | Spreads the expert cache over several cards |
| `--fixed-experts` | Sends every expert to the GPU. Slower here, but the same text on every run |
| `STRATA_DS_GPU=0` | Runs everything on the CPU |
| `STRATA_PRELOAD=0` | Turns off the background read of the files into the page cache |

The background read starts only when the files fit in RAM with 4 GiB to spare.

Limits:

- Decoding is greedy.
- Prompt plus reply is limited to `--ctx`. The default is the model's trained context, or 32768 when the file does
  not say.
- Without `--fixed-experts` the greedy text can differ from run to run at near-ties.
- The greedy text can leave llama.cpp's with this IQ2 quant. The first greedy token matches.
- Not measured: an AMD or Intel card (the Vulkan path was run on the RTX 3060 only), more than one card, and a
  machine whose RAM holds the whole model.

Speed on an RTX 3060 12 GB with 30 GB RAM and a Ryzen 5 7600X, `bench --pp 16,128,512 --tg 32 --reps 2`, warm page
cache:

| Backend | Prefill 16 / 128 / 512 tokens (tok/s) | Decode (tok/s) |
|---|---|---|
| CUDA | 3.0 / 8.7 / 18.1 | 4.3 / 5.1 / 4.5 |
| Vulkan (same card) | 1.3 / 8.5 / 13.5 | 2.0 / 3.6 / 3.7 |
| CPU only (`STRATA_DS_GPU=0`) | 2.5 / 3.0 / 4.1 | 2.4 / 2.2 / 1.7 |

- A 20,000-token prompt (`bench --prompt-file F --pp 20000 --tg 64 --reps 1`, one run each) prefilled at 11.6 tok/s on
  CUDA and 10.6 tok/s on Vulkan. The 64 tokens after it decoded at 3.3 and 1.9 tok/s.
- llama.cpp (CPU-only build of pull request #32517) decoded at 0.28 tok/s on the same machine, one run.

## Inkling 2 Mini (IQ4_NL, 17.6 GB)

```bash
M=Inkling-2-Mini-IQ4_NL.gguf
rustingstrata chat     --model $M
rustingstrata generate --model $M --prompt "The capital of France is" -n 64
rustingstrata serve    --model $M --addr 127.0.0.1:8080 [--api-key K]
```

Unsloth's quants from `unsloth/Inkling-2-Mini-GGUF` load too:

- The files in the `Mainline_Support` folder (`inkling2_loop`, NVFP4 experts).
- The files at the top of that repo (`inkling2`, the tensor layout of llama.cpp PR #32695).
- If a file is named `.gguf_file`, rename it to `.gguf` so the chat page lists it.

The backend and expert options are those of [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb): `--backend`,
`STRATA_DS_GPU=0` and `--fixed-experts`.

Limits:

- Prompt plus reply is limited to `--ctx`. The default is the model's trained context.
- Image input through `--mmproj` was not checked on the reference machine.
- Without `--fixed-experts` the greedy text can differ from run to run at near-ties.
- Not measured: an AMD or Intel card (the Vulkan path was run on the RTX 3060 only) and more than one card.

Quality: same top token as llama.cpp c622f62 at 24 of 24 steps on a short prompt. At most one of 48 differs on a
prompt of several hundred tokens, on CPU, CUDA and Vulkan. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Test and tuning switches

| Name | What it does |
|---|---|
| `STRATA_NEMO_CHUNK` | Prompt chunk in tokens for NemoChonk Nano, default 4096 |
| `STRATA_NEMO_NOFP8` | `1` keeps NemoChonk Nano's FP8-grid BF16 matrices as BF16 (no MXFP8 repack at load) |
| `STRATA_DS_CHUNK` | Prompt chunk in tokens: default 1024 for Hy4-flash, Kolibri 1.1 and GigaChat 4, 512 for DeepSeek. Inkling 2: 2048 on one card, 512 on several |
| `STRATA_GLM_CHUNK` | Prompt chunk for GLM, default 512 |
| `STRATA_G4_CHUNK` | Prompt chunk for Gemma 4, default 256. 1 is token by token |
| `STRATA_G4_PROF` | `1` prints the prefill and decode times of Gemma 4 |
| `STRATA_DS_PROF` | `1` prints prefill timings |
| `STRATA_DS_CPU_SHARE` | Share of the missed experts that the CPU takes. 0 sends every expert to the GPU |
| `STRATA_FIXED_EXPERTS` | Same as `--fixed-experts` |
| `STRATA_DS_DEVICE` | `0` runs a decoded token of Inkling 2 on the host |
| `STRATA_DS_LFU`, `STRATA_DS_NOEVICT` | Expert cache policy. Nothing measurable changed on Hy4-flash |
| `STRATA_KOL_CPU_ATTN` | `1` keeps the attention of a Kolibri 1.1 prompt chunk on the CPU |
| `STRATA_GIGA_CPU_ATTN` | `1` runs the attention and the indexer of GigaChat 4 on the CPU |
| `STRATA_Q4K_X8` | `0` turns off the 8-row CPU kernels for Q4_K and Q6_K experts |
| `STRATA_NO_PAGEOUT` | `1` keeps uploaded experts in the page cache |
| `STRATA_BENCH_LAYER` | Layer of the ignored test `gemm_expert_throughput` in `tests/kernels.rs` |
| `STRATA_QWEN4_TOKENIZER`, `STRATA_HY4_MODEL`, `STRATA_INKLING2_MODEL` | Files for `tests/qwen4_tokenizer.rs`, `tests/hy4_forward.rs` and `tests/inkling2_forward.rs` |
