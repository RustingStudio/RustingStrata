# Models

Which GGUF files RustingStrata runs, with which command, and what is limited per model. Flags are in
[USAGE.md](USAGE.md). Speed tables are in [BENCHMARKS.md](BENCHMARKS.md).

## Which model to pick

Each model below gives its file, the command, what it needs and what is limited. The measured ones are in
[BENCHMARKS.md](BENCHMARKS.md).

## Architectures

The `general.architecture` value is what `--verbose` prints and what a bug report needs.

| Model family | `general.architecture` | GPU | Decoding | Notes |
|---|---|---|---|---|
| Qwen3 | `qwen3`, `qwen3moe` | CUDA or Vulkan with `--gpu`, CPU without it | sampling | |
| Qwen3-Next | `qwen3next` | same | sampling | |
| Qwen3.5 / Qwen3.6, [Ternary Bonsai 2](#ternary-bonsai-2-2b-and-9b-ptq1_0) | `qwen35`, `qwen35moe` | same | sampling | |
| Qwen3.8-Flash-Next, [Qwen4-35B-A3B](#qwen4-35b-a3b-ud-q5_k_m-395-gb) | `qwen4exp` | same | sampling | pass the first shard |
| [MiniCPM-o 5.5](#minicpm-o-55) | `qwen35moe` | CUDA or Vulkan | sampling | text, images, sampled video, recorded speech and [voice mode](MINICPM_VOICE.md) |
| [MiniCPM5-15B-A2.5B](#minicpm5-15b-a25b) | `minicpm5_moe` | CUDA with `--gpu`, CPU without it | sampling | text; `--mtp 0` |
| [Mellum 2.1 Instruct](#mellum-21-12b-a25b-instruct) | `mellum` | CPU only (omit `--gpu`) | sampling | draft; Vulkan, CUDA and HIP not yet supported |
| <a name="sensenova-loop"></a>SenseNova-Loop | `sensenova_loop` | CPU or GPU | sampling | |
| <a name="recursive-flint"></a>Recursive Flint | `flint` | same | sampling | |
| [SparkV1.1 50M Chat](#sparkv11-50m-chat) | `spark11` | CPU, CUDA | sampling | Chat, text only |
| [SparkV1-10M-A7M](#sparkv1-10m-a7m) | `kazet` | CPU only | sampling | Chat, text only |
| [Gemma 4](#gemma-4-26b-a4b-ud-q4_k_xl-17-gb) | `gemma4` | opens the GPU itself | sampling | attention runs on the CPU |
| [DeepSeek-V4.1-Flash](#deepseek-v41-flash-iq2_xxs-249-gb) | `deepseek41` | CUDA, Vulkan | greedy only | pass the first shard |
| [GLM-5.3-Flash](#glm-53-flash-ud-q2_k_xl-119-gb) | `glm5-next` | CUDA | greedy only | pass the first shard |
| [Hy4.1-flash](#hy41-flash) | `hy_v4_flash` | CUDA or Vulkan | greedy only | text, pass the first shard |
| [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb) | `hy_v4_flash` | CUDA or Vulkan | greedy only | pass the first shard |
| [Kolibri 1.1](#kolibri-11-q4_k_m-434-gb) | `kolibri1` | CUDA or Vulkan | greedy only | |
| [GigaChat 4](#gigachat-4-37b-a4b-q4_k_m-23-gb) | `gigachat4` | CUDA, HIP on AMD | greedy only | MTP drafts, Vulkan untested |
| [Inkling 2 Mini](#inkling-2-mini-iq4_nl-176-gb) | `inkling2_loop`, `inkling2` | CUDA or Vulkan | sampling | |
| <a name="raon-1-mini"></a>Raon-1 mini | `raon1` | CUDA or Vulkan | greedy only | |
| [Nemotron Labs Cascade 3 30B-A3B](#nemotron-labs-cascade-3-30b-a3b) | `nemotron_h_moe` | CPU with GPU offload | greedy only | text only, 52-layer variant |
| [NemoChonk Nano 95B-A7B](#nemochonk-nano-95b-a7b-iq2_m-35-gb-q4_k_m-59-gb-mxfp4-60-gb) | `nemochonk` | Vulkan, HIP and CUDA tested | sampling | text only, tool calls |
| [Muse Glimmer 1.5 30B](#muse-glimmer-15-30b) | `muse-glimmer` | CPU with GPU offload | greedy | optional image projector and DFlash2 drafter |

The rows from Gemma 4 down have their own forward:

- They open the GPU by themselves. `--gpu` is not needed.
- The experts that do not fit in VRAM run on the CPU.
- The chat page of one server loads them like the other models.
- `rustingstrata calibrate` measures their prefill chunk too, except for DeepSeek and Cascade. See [CALIBRATION.md](CALIBRATION.md).

Every model runs with `chat`, `generate`, `serve` and `bench`. `score` runs the Qwen-family rows, MiniCPM5, Kolibri 1.1,
GigaChat 4, Cascade, NemoChonk Nano, Spark V1 and Inkling 2. `check` is in [USAGE.md](USAGE.md). Image input is in [VISION.md](VISION.md).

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

MXFP4 runs on CUDA, Vulkan, HIP and the CPU, and on Vulkan matches the CPU decode bit for bit except on RADV,
where a few blocks with the smallest scales round to 0.

The Qwen Gyro files from agentionai load too. Their names say TQ1_0 and TQ2_0, but the experts are stored in the trellis
types.

- `Gyro-S-TQ1_0` (TQK6, TQK7) is tested on CPU, CUDA and Vulkan. `Qwen3.8-Flash-Next-Gyro-S-TQ1_0` is a 58 GB file.
- `Gyro-M-TQ2_0` (TQ2_T) has the same layout but was not run here.
- Gyro-L (TQP5 to TQP7) is not supported yet.

## SparkV1.1 50M Chat

Use any of the four [SparkV1.1 Chat GGUFs](https://huggingface.co/rusting-studio/SparkV1.1-50M) from Hugging Face. F32, F8, Q6_K and Q4_K each include the tokenizer, chat template and n-gram tables.

```bash
M=SparkV1.1-50M-chat-F32.gguf
rustingstrata check --model "$M" --backend cuda
rustingstrata chat --model "$M" --gpu --temp 0
rustingstrata serve --model "$M" --gpu --addr 127.0.0.1:8080
rustingstrata bench --model "$M" --gpu --pp 32,1023,1025,2048,4096,8192 --tg 32
```

Omit `--gpu` for CPU inference. On a single CUDA device, Spark batches up to 512 prompt tokens and keeps the transformer weights and caches in FP32 on the GPU. Smaller files save disk space. Both paths look up n-gram rows on the CPU as needed.

The default context is 2,048 tokens including the reply. The local attention window covers 1,024 tokens and the global attention layers see the whole prefix. Use `--ctx` for up to 32,768 tokens. Recall beyond the training length of 2,048 is experimental.

SparkV1.1 requests worked answers by default in `chat`, `generate` and `serve`. Use `--think false` to disable the automatic `/think ` prefix. The server accepts `chat_template_kwargs.enable_thinking` to override the default per request.

```bash
rustingstrata chat --model "$M" --gpu --think false
rustingstrata generate --model "$M" --gpu --temp 0 --prompt "What is 2 + 2?"
```

Checking this model against the reference implementation is a maintainer test; see
[internals.md](dev/internals.md#reference-parity-tests).

## SparkV1-10M-A7M

Use the [Spark V1 Chat GGUF](https://huggingface.co/rusting-studio/SparkV1-10M-A7M) for interactive chat and the server. It includes the tokenizer, template and n-gram memory.

```bash
M=SparkV1-10M-A7M-chat-F32.gguf
rustingstrata check --model "$M"
rustingstrata chat --model "$M" --temp 0
rustingstrata serve --model "$M" --addr 127.0.0.1:8080
rustingstrata bench --model "$M" --pp 32,384 --tg 128
```

With F32 and greedy decoding, asking `Tell me something cool` gives `The Pacific is the largest ocean on Earth.`
Other quantizations can give different replies. The CPU forward expands the transformer weights to F32 once
and reads only the needed rows of the memory tables from the GGUF. Passing `--gpu` still runs the 10M model on the CPU.

The default context is 512 tokens including the reply. Explicit `--ctx` values can reach the checkpoint limit, up to 32,768 tokens. Recall at long lengths is experimental. The benchmark counts all requested decode steps even across end markers.

The reference-output test for the four Chat files is in
[internals.md](dev/internals.md#reference-parity-tests).

## MiniCPM-o 5.5

Download a regular language GGUF from [OpenBMB](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf).
The mixed Q3 file works with the Qwen3.5 MoE runner. The fused `LCO-` files are unsupported.
For text alone you only need the first file. Keep the optional encoders in their original directories.

```text
MiniCPM-o-5_5-mix_q3gud_im.gguf
vision/MiniCPM-o-5_5-vision-F16.gguf
audio/MiniCPM-o-5_5-audio-F16.gguf
```

```sh
rustingstrata serve --model MiniCPM-o-5_5-mix_q3gud_im.gguf --gpu --backend cuda --ctx 8192 --think false
rustingstrata chat --model MiniCPM-o-5_5-mix_q3gud_im.gguf --gpu --audio question.wav --think false
```

Use `--image` for pictures or `--video` for a video file. If you renamed the model, pass the vision file with
`--mmproj`. Each image uses one canvas, with 64 tokens for a square image. Video samples up to 64 frames
through ffmpeg. To ask about sound, supply a separate WAV. Audio input accepts 0.1 to 30 seconds of mono
16 kHz PCM16 per clip. The chat API replies in text. The separate
[`voice` command](MINICPM_VOICE.md) supports speech synthesis and experimental duplex audio.

For `/v1/chat/completions`, put the following parts in a user message's `content` array. Replace the example
data with the base64 encoding of a complete WAV file. You can also include `image_url` and `video_url` parts.

```json
[
  {"type":"input_audio","input_audio":{"format":"wav","data":"BASE64_WAV"}},
  {"type":"text","text":"Transcribe this recording."}
]
```

## MiniCPM5-15B-A2.5B

Download a GGUF from [OpenBMB](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) and start, for example:

```bash
rustingstrata serve --gpu --backend cuda --model MiniCPM5-15B-A2.5B-Q4_K_M.gguf --ctx 8192 --mtp 0
```

The current MiniCPM5 GPU implementation requires CUDA; Vulkan and HIP are not implemented for this architecture.
The model is text-only. The server processes each slot's prompt separately and interleaves individual decode steps. Speculative
decoding (MTP, n-grams or the separate DSpark draft model) is not implemented for MiniCPM5. For split GGUFs, pass the
first shard.

## Mellum 2.1 12B-A2.5B Instruct

CPU-only support for `JetBrains/Mellum2.1-12B-A2.5B-Instruct` (MoE, 28 layers, 64 experts / top-8, 3:1 sliding-window attention
with window 1024 and YaRN on full-attention layers). Run without `--gpu`, for example:

```bash
rustingstrata generate --model Mellum2.1-12B-A2.5B-Instruct-Q4_K_M.gguf --prompt "Hello" --ctx 128 --threads 4 --temp 0 -n 16
```

- Vulkan, CUDA and HIP execution are not yet supported; explicit `--gpu` requests are rejected before backend initialization
  and GPU-only servers exclude Mellum from model discovery.
- `STRATA_Q8O=1` makes CPU inference faster.
- Validated on the `Q4_K_M` Instruct checkpoint for short CPU generation. The Thinking variant and other checkpoints have not
  been validated.

## Qwen models

```bash
rustingstrata chat --gpu --model <file>.gguf
```

Decode is greedy. These files load; the numbers are in [BENCHMARKS.md](BENCHMARKS.md).

| Model | Types |
|---|---|
| Qwen3.5-2B (fine-tune) Q4_K_M | Q4_K, Q6_K, ... |
| Qwen3-4B-Instruct-2507 Q4_K_M (dense) | Q4_K, Q6_K |
| Qwen3.5-9B Q5_K_S | Q5_K, Q6_K, Q8_0 |
| Qwen3-30B-A3B-Instruct-2507 UD-Q2_K_XL | Q2_K to Q6_K |
| Qwen3.8-27B UD-IQ3_XXS (dense, 10.8 GB on GPU) | IQ1_S to IQ4_XS, Q2_K to Q8_0 |
| Qwen3.6-35B-A3B UD-IQ4_XS (57% of experts fit in VRAM) | IQ3_S, IQ4_XS, Q6_K, Q8_0 |
| Qwen3-Next-80B-A3B-Instruct UD-IQ1_S (most experts on the CPU) | IQ1_S to IQ4_NL, Q4_K to Q8_0, BF16 |
| Qwen3.8-Flash-Next GSQ-RCO IQ2_XS (64 GB in two files, pass the `-00001-of-00002` one; 18% of experts fit in VRAM, and with 32 GB RAM the rest are partly read from disk) | Q2_0, IQ1_M to IQ4_XS, Q6_K, Q8_0, F16, BF16 |

## Qwen4-35B-A3B (UD-Q5_K_M, 39.5 GB)

```bash
rustingstrata chat --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
rustingstrata serve --gpu --model Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --parallel 4 --ctx 16384
```

- Pass the `-00001-of-00002` file. The second shard holds the 14.3 GiB n-gram table, read through the page cache.
  `--ple-rows disk` reads its rows from the drive instead, which leaves the RAM to other programs. See
  [Page cache](USAGE.md#page-cache).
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

Quality: agrees with llama.cpp apart from near ties, on every backend. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

## Ternary Bonsai 2 (2B and 9B, PTQ1_0)

```bash
rustingstrata chat --model Ternary-Bonsai-2-9B-PTQ1_0.gguf --gpu
```

- PrismML's files: `Ternary-Bonsai-2-2B-PTQ1_0.gguf` (429 MB) and `Ternary-Bonsai-2-9B-PTQ1_0.gguf` (2.0 GB).
- They are Qwen3.5 dense models (`qwen35`) with every weight in PTQ1_0, 1.75 bits a weight.
- The Q2_0 files of the same models load too.

Quality: llama.cpp does not read PTQ1_0, so the reference is its run of the Q2_0 file. The PTQ1_0 file gives the
same top token at 99.5% of steps, both sizes, CUDA and Vulkan.

## Gemma 4 (26B-A4B UD-Q4_K_XL, 17 GB)

```bash
rustingstrata chat --model <file>.gguf
```

- `--kv`, `--chunk`, `--parallel` and `--cache-ram` have no effect.
- Decoding samples with `--temp`, top-k/top-p, penalties and `--seed` (greedy by default, or at the GGUF's own
  `general.sampling.*` values when it sets them).
- Image input needs `--mmproj`. See [VISION.md](VISION.md).

Speed is in [BENCHMARKS.md](BENCHMARKS.md); llama.cpp was not run on this model.

### Run the whole model on the card (experimental)

By default Gemma 4 computes the norms, rope, attention, router and KV cache on the host and sends the matrix
products to the card one call at a time. `STRATA_G4_RESIDENT=1` runs the token on the card instead, and is several
times faster on a 16 GB card. The routed experts that fit beside the weights stay in VRAM; an expert that misses is
computed by the CPU worker, and the pool follows the routing during a run and writes its profile at exit for the next
start.

```bash
STRATA_G4_RESIDENT=1 rustingstrata chat --model <file>.gguf --vram-margin 512 --ctx 8192
```

Output can differ from the host path at a near tie. What the mode measures, on which backends, and how the
resident path is built: [dev/gemma4-resident-plan.md](dev/gemma4-resident-plan.md); the numbers are in
[results/gemma4-resident.md](results/gemma4-resident.md).

- `--ctx` sizes the KV cache of the full-attention layers, allocated whole in f16; the sliding-window layers keep a
  bounded ring instead, so their cache stays a few hundred MB at any context. Without `--ctx` it reserves 4096
  positions, not the trained context, and a prompt plus reply longer than that stops the run with an error.
- `--vram-margin` is honoured and defaults to 3072 MB here. The prefill scratch and the KV cache are allocated first
  and the slots take what is left above the margin, so a larger `STRATA_G4_CHUNK` or `--ctx` leaves fewer slots.
- The prompt goes through the card in chunks of `STRATA_G4_CHUNK` tokens (default 256). `STRATA_G4_CHUNK=1` keeps it
  on the one-token path and allocates no prefill scratch.
- Rejected at load: the E models (per-layer embeddings, shared KV layers), a `rope_freqs` tensor that is not 1 for the
  first pairs and huge afterwards, and any other device than 0. `--pin` is not applied to the Gemma worker.
- With a control vector loaded the switch is ignored and the model runs as it does without it; a line in the log says so.
- Backends: Vulkan and HIP were run on an RX 9070 XT. CUDA is untested.
- `serve` uses the switch too, one request at a time as without it.

#### Draft with the MTP file

```bash
STRATA_G4_RESIDENT=1 rustingstrata serve --model gemma-4-26B-A4B-it-UD-Q4_K_M.gguf \
  --mtp-model mtp-gemma-4-26B-A4B-it-Q8_0.gguf --mtp 2
```

`--mtp-model` names the drafter, a separate 0.46 GB file (architecture `gemma4-assistant`). `generate`, `chat`, `serve` and
`bench` use it, in the resident decode only; without `STRATA_G4_RESIDENT=1` it is ignored with a warning.

- `--mtp N` drafts up to N tokens a step, at most 3. `--mtp-model` alone means 1, `--mtp 0` does not load the file.
  The file is not looked for next to the model.
- The model checks the drafts together with the token before them, and a draft that is its own greedy choice costs no
  step. The text is the one without drafts as long as the experts sit in the same place; the drafter takes the room of
  about 120 experts, and an expert that moves between card and CPU can flip a near tie.
- A run of drafts the drafter gives less than 0.7 is not checked.
- Fewer experts in VRAM also slow the prompt: 512 tokens were read 8-10% slower with the drafter loaded.
- A reply under a grammar takes no drafts. Images work. `timings` carry `draft_n` and `draft_n_accepted`.
- The drafts attend to the target's own KV cache, so the drafter adds no cache.

One draft is worth about 25% and two about 40% on the measured card, on prose, code and reasoning alike; the
per-workload table is in [results/gemma4-resident.md](results/gemma4-resident.md).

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

Quality: answers match llama.cpp apart from near ties, at every prompt length tested.

## Muse Glimmer 1.5 30B

Use the target GGUF on its own for text. The model uses a sliding window on three out of every four layers.
The remaining layers attend to the full history. Generation is greedy.

```sh
rustingstrata generate --backend cuda --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --prompt "The capital of France is" -n 8
rustingstrata serve --backend vulkan --model Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
```

On HIP, when every layer fits in VRAM, the whole model runs on the GPU. UD-Q3_K_XL (14.1 GB) does on a 16 GB card with
`--vram-margin 2000`: on an RX 9070 XT it reads a prompt at about 800 tok/s and decodes at 34 tok/s, up to 8192 tokens.
Otherwise, and on CUDA and Vulkan, the attention and its K/V cache stay on the CPU, and the log says so.

The K/V cache takes about 170 MB for the sliding-window layers plus 13 KB a token for the 13 global ones, half of that
with `--kv q8`. The global part grows with the conversation. Layers that no longer fit in VRAM move to pinned host memory,
which the GPU reads over PCIe: at 65000 tokens, with 4 of the 13 moved, decode is 21 tok/s.
`STRATA_MUSE_KV_MB=<MiB>` caps the VRAM the global layers take, and `STRATA_MUSE_DEV=0` goes back to CPU attention.

Text generation was tested on CUDA and Vulkan with the INT4-Q4_K GGUF. Image input is experimental and needs a matching `--mmproj`.
Use the chat completions endpoint for serving.

For speculative decoding, add `--draft-model dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`.
The target has no MTP head. DFlash2 starts with a block of four tokens including the anchor.
A full match doubles the block up to the drafter's limit. When most proposals miss, a wide block drops back to four. A further miss can reduce it to two.
If the single proposal at that width misses, the target generates four tokens before trying again.
Set `STRATA_DFLASH_BLOCK=4` for the previous fixed width without pauses. Omit the draft model for ordinary greedy decoding.

## Nemotron Labs Cascade 3 30B-A3B

Tested with the [bartowski Q4_K_M GGUF](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF).
This loader targets the 52-layer model with 128 routed experts, six active per token, and one shared expert.
Other Nemotron-H layouts need separate support.

```sh
M=/path/to/Nemotron-Labs-Cascade-3-30B-A3B-Q4_K_M.gguf
rustingstrata check --model "$M"
rustingstrata chat --model "$M" --backend cuda --think false
rustingstrata serve --model "$M" --backend cuda --ctx 4096
```

The GPU holds dense projections and caches expert matrices as they are selected. When the cache fills,
the CPU runs the remaining matrices from the mapped file. Start with automatic sizing. To cap the weight
budget, set `STRATA_DS_GPU_EXPERTS` in decimal GB. Set `STRATA_DS_GPU=0` for CPU inference.

By default, Cascade fills a partial GPU expert cache in token order, then processes the prompt in chunks of up to
128 tokens. Each layer groups tokens by expert and runs CPU and GPU work in parallel. Set
`STRATA_CASCADE_CHUNK` to a value from 1 to 512 to change the chunk size. Use 1 for token-by-token
prefill. Mamba state and the growing f32 attention cache stay in host RAM. Reading experts from disk
can slow down long prompts.

For faster CUDA prefill and decode, try the optional fast mode.

```bash
STRATA_CASCADE_FAST=1 rustingstrata chat --model "$M" --backend cuda --think false
```

This mode batches up to 2048 tokens by default. Set `STRATA_CASCADE_CHUNK` to 1 through 4096
to tune memory use. It runs the recurrent scan on CUDA for batches of 32 or more, streams
uncached experts through the GPU and keeps an FP16 attention cache on the GPU. Allow extra
VRAM for scratch space and the cache. The first prompt can be slow while weights load from disk.
Batched math and FP16 attention can change greedy output. Unset `STRATA_CASCADE_FAST` for the
default path.

Chat uses the embedded template. Generation is greedy and the server accepts text without tools.
CPU and GPU quantized operations can give different continuations.

## NemoChonk Nano 95B-A7B (IQ2_M 35 GB, Q4_K_M 59 GB, MXFP4 60 GB)

NemoChonk Gyro files such as Gyro-M-Fast need an input rotation that this forward does not implement.
Both `check` and model loading reject files with `prism.hadamard.version`. Use a non-Gyro GGUF.

A Mistral hybrid model: recurrent layers and attention layers over three residual streams, a latent MoE with 512
experts.

The model's own precision is MXFP4: the file llama.cpp's converter
makes from Mistral's weights (MXFP4 experts, the rest BF16, the MTP head inside) runs on Vulkan, HIP and the CPU.
ggml-org's MXFP4 file has the head in a separate `mtp-*.gguf`. HIP also runs AtomicChat's MXFP4_MOE build (MXFP4
experts, the rest Q8_0). CUDA also supports MXFP4 experts. Use `STRATA_DS_GPU=0` to run on the CPU.

```bash
rustingstrata serve --backend vulkan --model NemoChonk-Nano-IQ2_M.gguf
rustingstrata serve --backend cuda --model NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
```

- Images: with a projector (`--mmproj`), see [VISION.md](VISION.md).
- `--mtp 1` drafts one token a step with the MTP head in the main file. A file without one takes
  `mtp-<model file name>` from its folder, or the only MTP head there; `--mtp-model PATH` names another head file and
  wins over both. Without either flag nothing is drafted.
- An accepted draft costs no step of its own, and any sampler and grammar work; a rejected one can flip a near tie.
  `timings` carry `draft_n` and `draft_n_accepted`.
  - A guess the head gives less than `STRATA_NEMO_MTP_MIN_P` is not checked, since a failed check costs most of a step
    (default 0.7). Where the card chooses the experts itself (see [below](#gpu-paths-fast-mode)) a check costs less, and the default is 0.3. `STRATA_NEMO_MTP_MIN_CTX` (default 0) sets a context length below which nothing is drafted.
  - `STRATA_NEMO_CHECK_MTP=1` runs every checked pair of tokens one at a time as well and prints the logits' relative
    error and argmax of both.
- After a prompt the expert cache takes the experts the prompt used most, before the first reply token.

  `STRATA_NEMO_RESEED=N` caps the experts copied, 0 turns it off, as do
  `STRATA_NEMO_NOADMIT=1` and `--fixed-experts`.
- `--vram-margin` caps the weight budget, which is `STRATA_DS_GPU_FRACTION` (default 0.8) of the free VRAM; in fast mode
  on Vulkan a prompt's buffers leave the margin free too.
  A fraction of 0.95 on a 16 GB card slowed long prompts by a third to a half and decode gained 2-3 % at most.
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
- The model card says it was trained on sequences of 2048 tokens. Longer prompts run, but their quality is not
  measured here.
- The recurrent state and the K/V cannot be cut back. A request reuses the cache only when its prompt starts with
  every token fed before, otherwise the prompt is read again from the start. The template leaves the thinking out of
  an earlier answer, so a second turn in `serve` usually reads the whole conversation again; `chat` keeps the
  cache and the thinking.
- The UD-IQ2_XXS GGUF was tested on an RTX 3060 with CUDA and Vulkan. The Q4_K_M file was run on an RX 9070 XT with Vulkan and HIP.
- A BF16 matrix outside the routed experts whose values all lie on an FP8 grid (each block of 32 values an E4M3 value
  times one power of two) is repacked at load as MXFP8, 33 bytes a block instead of 64, bit-exact or not at all; a
  matrix with one block off the grid stays BF16. With `STRATA_VERBOSE=1` a line gives the count and sizes. On the CPU,
  Vulkan and HIP (CUDA has no MXFP8 kernels); `STRATA_NEMO_NOFP8=1` turns it off.
- The published BF16 weights are off that grid. `STRATA_NEMO_FP8=1` rounds the matrices for which the original
  checkpoint gives FP8 block scales (attention, indexer queries, shared experts, dense FFN, MTP projection), with the same
  scales. `STRATA_NEMO_FP8=2` also rounds the projections of the recurrent layers and the output head, for which it gives
  none: an approximation. The load prints the bytes saved. On 3 x 4096 wikitext tokens perplexity against BF16 stayed within
  0.005 (7.758); the top token agreed in 97.6 % (`1`) and 96.1 % (`2`) of the positions, 99.0 % without rounding.

On CUDA, `STRATA_NEMO_CUDA_MOE=1` runs the clamped squared ReLU between the expert projections on the GPU.
It also enables grouped GPU experts for prompt chunks. GPU rounding can change the selected tokens.
The default keeps the original routing and activation behavior and skips unsupported GPU work.
CUDA attention stays on the host by default.

Set `STRATA_NEMO_FAST=1` to try the faster paths on CUDA, Vulkan or HIP. CUDA and Vulkan can keep the prompt
streams on the card. For HIP and Vulkan details see [below](#gpu-paths-fast-mode). Fast mode favors prompt experts used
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

### GPU paths (fast mode)

`STRATA_NEMO_FAST=1` runs the prompt and the decode token on the card: the recurrent layers, the indexer and the
attention, and the experts that fit in VRAM, with the rest computed by the CPU at the same time. It is the path to
use on a 16 GB card. The measured speed is in
[results/nemochonk-9070xt.md](results/nemochonk-9070xt.md), and the mechanism, the per-backend kernels and the
tuning variables are in [dev/internals.md](dev/internals.md#nemochonk-nano-gpu-paths).

What to set:

- `STRATA_NEMO_CHUNK` is the prompt chunk in tokens and goes before `--chunk`. With neither: 1024, or 8192 in fast
  mode. `--chunk dynamic` takes the largest size that fits.
- On a 16 GB card leave the expert cache a budget: `STRATA_DS_GPU_EXPERTS` in GB, or `--vram-margin`. A fraction of
  0.95 slowed long prompts by a third to a half and gained 2-3% of decode at most.
- `--arena` on a discrete card moves the routed experts into host RAM the GPU copies from directly. The MXFP4 file
  needs 48 GB for it, and all of them fit with 64 GB of RAM; on RADV the GTT size is a limit too.
- `--fixed-experts` (or `STRATA_FIXED_EXPERTS=1`) keeps the experts in VRAM as they are after the first prompt, so a
  repeated prompt gives the same text. It is slower.
- On HIP cap the expert cache as on [GigaChat 4](#gigachat-4-37b-a4b-q4_k_m-23-gb).

Fast mode rounds differently from the default path and can flip near ties.

`perplexity` scores NemoChonk on the tokens `llama-perplexity` scores: BOS in front of the text and in place of each
chunk's first token. `llama-perplexity --kl-divergence --kl-divergence-base FILE` reads its `--kld-base` file and
compares llama.cpp's logits with this engine's over whole distributions.

`score` on 48 teacher-forced tokens after a 1024-token prompt gives the CPU's top token 48 times out of 48 with the
prompt-chunk path (47 of 48 with the CPU path for the recurrent layers and attention); the mean gap of the top token's
log-probability to the CPU is 0.033 against 0.028. `STRATA_NEMO_CPUMIN` moves a few experts' arithmetic from the
GPU to the CPU, which flips near-ties in greedy text (at 28 and 32 on one prompt), so a text compared across settings
is not a regression test.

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

Quality: agrees with llama.cpp apart from near ties. Speed is in [BENCHMARKS.md](BENCHMARKS.md).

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
- For repeatable comparisons use the same devices, VRAM budget and expert placement. Changing
  `STRATA_DS_GPU_FRACTION` or the number of GPUs can switch expert operations between batched
  and fallback paths. Small rounding differences can change a greedy choice even with `STRATA_DS_CPU_SHARE=0`.
- Decoding is greedy.
- Prompt plus reply is limited by the model's trained context from the GGUF (1,048,576). `STRATA_DS_CTX` lowers it.
- Tool calls work in `serve`, but this path was not run against the model itself.
- The experts that miss VRAM are read from the GGUF, so decode speed moves with the page cache. See
  [BENCHMARKS.md](BENCHMARKS.md). Several cards: `--device 0,1` and the budget variables in
  [dev/deepseek-multigpu.md](dev/deepseek-multigpu.md), which is derived from the code and not measured.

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

## Hy4.1-flash

For [Tencent Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash), use the
[AngelSlim GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF). Put both shards in one directory and pass the first one.
IQ2_CH totals about 126 GB (117 GiB) and Q4_K_M about 168 GB (157 GiB).

```bash
M=Hy4.1-flash-Q4_K_M-00001-of-00002.gguf
rustingstrata check --model "$M"
rustingstrata chat --model "$M" --backend cuda
rustingstrata serve --model "$M" --backend vulkan --addr 127.0.0.1:8080
# Short smoke test. Omit --device 0,1 for one GPU.
rustingstrata bench --model "$M" --backend cuda --device 0,1 --pp 16 --tg 8 --reps 1 --fixed-experts
```

Text only, greedy decode. Chat and serve pick the reasoning and tool markers from the tokenizer.
The vision encoder and MTP draft block are unused. `score` accepts token IDs for teacher-forced
comparisons.

The 63 GB Engram table stays memory-mapped on the host. When the main shard is too large
for automatic preload, the engine can warm just the routed experts in the background on
local storage. This starts at first prefill if available RAM covers the experts plus 6 GiB.
For IQ2_CH the experts alone take about 41 GiB. The OS can reclaim these pages.
Set `STRATA_PRELOAD=0` to skip automatic warmup.

The backend and expert options are those of [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb): `--backend`, `--device 0,1`,
`--fixed-experts`, `STRATA_DS_GPU=0`, `STRATA_DS_GPU_EXPERTS` and `STRATA_PRELOAD=0`. With two cards, layers split by
GPU memory budget and the cards' batches run concurrently; `STRATA_DS_CPU_SHARE` sets the fraction of expert cache
misses to compute on the CPU, and `STRATA_DS_PROF=1` prints per-token cache counts and phase times. How the expert
cache evicts a slot, and the projection and grouping switches, are in
[internals.md](dev/internals.md#hy4-and-inkling-2-scheduling).

Limits:

- Text only, decoding is greedy.
- `STRATA_FIXED_EXPERTS=1` for repeatable text: without it the greedy run can differ at near ties.
- For a throughput comparison use the same weights and settings with `--pp 32,511,513,2048,2049,4096,8192,8192
  --tg 32 --reps 2`, and report prefill and decode separately.

CUDA and Vulkan batch routed experts and compute compressed attention with sinks. Sliding layers
discard old KV rows in blocks. Sparse layers keep their history. When K and V projections
are on the attention GPU, it can keep intermediate results on that device. Set
`STRATA_HY4_CHAIN=0` to compare with separate projection calls. To compare with CPU attention set
`STRATA_HY4_ATTN=0`. Set `STRATA_HY4_GROUPED=0` to use the previous expert kernels. Floating-point
rounding can change greedy choices. For more options see [Hy4-flash](#hy4-flash-iq2_siq2_xxs-85-gb).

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
- The greedy text can differ from llama.cpp's with this IQ2 quant. The first greedy token matches.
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
- llama.cpp decoded the same prompt at 0.28 tok/s on the same machine, one run, on a CPU-only build.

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

Quality: agrees with llama.cpp apart from near ties, on CPU, CUDA and Vulkan. Speed is in
[BENCHMARKS.md](BENCHMARKS.md).
