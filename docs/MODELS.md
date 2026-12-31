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
| <a name="agnes-31-flash"></a>[Agnes-3.1-Flash](#agnes-31-flash) | `qwen4exp` | same | sampling | converted from `AgnesMoeForCausalLM` / `AgnesMoeForConditionalGeneration` |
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

MXFP4 runs on CUDA, Vulkan, HIP and the CPU. On Vulkan it matches the CPU decode bit for bit
except for blocks with the two smallest scales (E8M0 exponent 0 or 1, values below 2^-123): their halved scale is an
f32 subnormal, and a device that flushes subnormals, as RADV does, gives 0 there. HIP keeps those subnormals
(`mxfp4_scale_exponents_match_cpu` checks the available GPU backends).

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

To compare with RustingLLM's Dialog27 runtime, set `STRATA_SPARK11_DIR` to the folder containing the four GGUFs and run
`cargo test --release --lib spark::tests::dialog27_reference -- --ignored`. For CUDA parity run
`cargo test --release --test spark -- --ignored`.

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

To check all four Chat files against native reference results, set `STRATA_SPARK_DIR` to their folder and run
`cargo test --release --lib spark::tests::chat_reference -- --ignored`.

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
- Opt-in Q8_0 activation kernels (`STRATA_Q8O=1`) accelerate 32-element quantized projections (including 896-column expert down-projections)
  when enabled.
- Validated on the `Q4_K_M` Instruct checkpoint for short CPU generation. The Thinking variant and other checkpoints have not
  been validated.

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

## Agnes-3.1-Flash

```bash
rustingstrata chat --gpu --model agnes-3.1-flash.gguf
```

Agnes-3.1-Flash is a Qwen4Exp-family file: its DeltaNet/full-attention layers, hyper-connections, indexer and
M-RoPE are the ones above, so it loads with the same engine and the same flags.

- The GGUF has to come from a llama.cpp converter that knows the model. Stock converters stop at
  `AgnesMoeForCausalLM` and `AgnesMoeForConditionalGeneration`; with them the file either does not convert or loses
  its layer pattern, because the checkpoint names its layers `agnes_delta_attention` and `agnes_global_attention`
  rather than the linear and full attention names the converter expects. Both names have to map to the `qwen4exp`
  converter, and the second one also to its vision projector.
- Speed is not measured here; the numbers below the Qwen tables are other files.
- Images work with the Qwen3-VL projector, as for Qwen3.8 Flash-Next. See [VISION.md](VISION.md).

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
- Decoding samples with `--temp`, top-k/top-p, penalties and `--seed` (greedy by default, or at the GGUF's own
  `general.sampling.*` values when it sets them).
- Image input needs `--mmproj`. See [VISION.md](VISION.md).

Speed on the reference machine (RTX 3060 12 GB), a 595-token prompt and 64 reply tokens, warm page cache: prefill
109-114 tok/s, decode 34 ms/token (29 tok/s). llama.cpp was not run here. A user report has it well ahead on an RTX
4070 SUPER.

### Run the whole model on the card (experimental)

By default Gemma 4 computes the norms, rope, attention, router and KV cache on the host and sends the matrix
products to the card one call at a time. `STRATA_G4_RESIDENT=1` runs the token on the card instead: a chain of
backend operations with one readback of the logits, for the decode and for the prompt. The 26B file does not fit in
16 GB, so the routed experts live in the slot pool Qwen uses (`expert_cache`): as many as fit beside the other
weights sit in VRAM and the card computes those. An expert that misses is computed by the CPU worker (the same worker
loop Qwen uses) from the mapped file while the card runs the resident ones, and the layer adds its answer. The pool
adapts to the routing during a run and writes its routing profile at exit, which the next start loads.

```bash
STRATA_G4_RESIDENT=1 rustingstrata chat --model <file>.gguf --vram-margin 512 --ctx 8192
```

- `--ctx` sizes the KV cache of the full-attention layers, allocated whole in f16. The sliding-window layers keep
  only a ring of `window + chunk + 128` rows (rounded to 128, never more than `--ctx`): before a forward would pass
  that many positions from the oldest retained one, the rows still inside the window are moved down by a multiple
  of 128 and the older prefix is dropped, so their cache stays a few hundred MB at any context. Without `--ctx` it
  reserves 4096 positions, not the trained context. A prompt plus reply longer than that stops the run with an
  error.
- `--vram-margin` is honoured; the default here is 3072 MB. The prefill scratch and the KV cache are allocated first
  and the slots take what is left above the margin, so a larger `STRATA_G4_CHUNK` or `--ctx` leaves fewer slots.
- The prompt goes through the card in chunks of `STRATA_G4_CHUNK` tokens (default 256). `STRATA_G4_CHUNK=1` keeps it
  on the one-token path and allocates no prefill scratch.
- Rejected at load: the E models (per-layer embeddings, shared KV layers) and a `rope_freqs` tensor that is not 1
  for the first pairs and huge afterwards. Only device 0 is used. `--pin` is not applied to the Gemma worker.
- With a control vector loaded the switch is ignored and the model runs as it does without it; a line in the log says so.
- Backends: Vulkan and HIP were run on an RX 9070 XT. The new CUDA kernels compile with NVRTC 12.9 for sm_70, sm_75
  and sm_80 (`cargo test --lib cuda::tests::nvrtc`) and were never run on an NVIDIA card.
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

Decode on an RX 9070 XT (16 GB), UD-Q4_K_M, `--vram-margin` 3072, 320 tokens a reply (about 1000 for the code edit),
median of three runs in tok/s:

| | Vulkan: none | 1 draft | 2 drafts | HIP: none | 1 draft | 2 drafts |
|---|---|---|---|---|---|---|
| English prose | 66.7 | 85.1 | 87.2 | 64.0 | 78.3 | 82.7 |
| German prose | 70.5 | 83.4 | 92.2 | 71.5 | 78.5 | 87.2 |
| Code | 62.9 | 81.9 | 94.5 | 59.2 | 74.4 | 88.5 |
| Reasoning | 67.3 | 92.2 | 108.0 | 66.1 | 87.1 | 101.3 |
| Code edit | 75.0 | 112.1 | 135.4 | 76.8 | 106.4 | 127.1 |

#### Speed and accuracy

Measured on an RX 9070 XT (16 GB) with `--vram-margin 512` and the UD-Q4_K_M file, on Vulkan and HIP:

| | Resident | Before |
|---|---|---|
| Decode, 128 tokens | 11.4-11.7 ms/token | 32.6 ms (HIP), 37.6 ms (Vulkan), at margin 3072 |
| Prefill, 2388 tokens | 1572-1578 tok/s (HIP), 1737-1740 tok/s (Vulkan) | 104-107 tok/s one token at a time, 110-140 tok/s host chunks |
| Expert picks served from VRAM | 99.5-99.8% | |

Two runs per backend on the final code.

The GPU paths follow the CPU forward closely at short contexts: 2-3% relative L2 per layer on the hidden state,
from activation quantization. After a 2388-token prompt the logits drift on every backend. Over 48 steps against the
CPU forward the mean relative L2 of the logits was 0.225 on HIP, 0.191 on Vulkan and 0.208 on HIP with WMMA off, and
the top token agreed on 90%, 94% and 96% of the steps. One position's logits can differ by 0.06-0.34 relative L2
depending on rounding.

The sliding-window layers read only the keys inside the window of a chunk's first query, starting at a multiple of
128 rows so the attention kernel's tiles and sums stay as they were, and keep a bounded ring (above). Compared with
the build before this change (Vulkan, UD-Q4_K_M, `--vram-margin 3072`, `--ctx 16384`, two runs each):

| | Before | After |
|---|---|---|
| Prefill 8192 tokens, `STRATA_G4_LAYERS=6` (all experts resident) | 8080-8100 tok/s | 8850-8860 tok/s |
| Prefill 2048 tokens, `STRATA_G4_LAYERS=6` | 10230-10250 tok/s | 10250-10300 tok/s |
| Expert slots, full model | 1431 | 2257 |
| Prefill 2048 / 8192 tokens, full model | 526-528 / 546-548 tok/s | 931-953 / 977-983 tok/s |
| Decode, full model | 58-61 tok/s | 73-79 tok/s |

With all experts resident the logits of the new build, with and without the ring (`STRATA_G4_SWA_FULL=1`), equal
the old build's bit for bit over a 4136-token prompt (the ring shifts several times) and 8 decoded tokens. The full-model
rows differ mostly because the freed KV memory (about 1.4 GB at `--ctx` 8192, 3 GB at 16384) holds more experts.

`STRATA_G4_LAYERS=N` runs only the first N layers, on the resident and the host path, to test on a card that cannot
hold the model; the output is then not the model's. `STRATA_G4_DUMP` and `STRATA_G4_LOGITS_DUMP` write intermediate
values for comparison with the host forward.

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
experts. The loader follows llama.cpp PR 35028. The model's own precision is MXFP4: the file llama.cpp's converter
makes from Mistral's weights (MXFP4 experts, the rest BF16, the MTP head inside) runs on Vulkan, HIP and the CPU.
ggml-org's MXFP4 file has the head in a separate `mtp-*.gguf`. HIP also runs AtomicChat's MXFP4_MOE build (MXFP4
experts, the rest Q8_0). CUDA also supports MXFP4 experts. Use `STRATA_DS_GPU=0` to run on the CPU.

```bash
rustingstrata serve --backend vulkan --model NemoChonk-Nano-IQ2_M.gguf
rustingstrata serve --backend cuda --model NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf
```

- Images: with a projector (`--mmproj`), see [VISION.md](VISION.md).
- `--mtp 1` drafts with the MTP head in the main file (block `blk.40`). A file without one takes
  `mtp-<model file name>` from its folder, or the only MTP head there; `--mtp-model PATH` names another head file and
  wins over both. Without either flag nothing is drafted. The head drafts one token a step (an attention layer and a
  MoE FFN of its own, llama.cpp PR 35052). The model checks the draft together
  with the token before it, so an accepted draft costs no step of its own; the sampled token is compared with the draft,
  so any sampler and grammar work. On Vulkan and HIP the check runs on the GPU streams (`dev.rs`), and a rejected draft
  goes back to a copy of the recurrent state on the card and feeds one token. `timings` carry `draft_n` and
  `draft_n_accepted`.
  - A guess the head gives less than `STRATA_NEMO_MTP_MIN_P` is not checked, since a failed check costs most of a step
    (default 0.7). Where the card chooses the experts itself (see [below](#vulkan-fast-mode-decode)) a check costs less, and the default is 0.3. `STRATA_NEMO_MTP_MIN_CTX` (default 0) sets a context length below which nothing is drafted.
  - `STRATA_NEMO_CHECK_MTP=1` runs every checked pair of tokens one at a time as well and prints the logits' relative
    error and argmax of both.
- After a prompt the expert cache takes the experts the prompt used most, before the first reply token (0.1 to 0.9 s
  on an RX 9070 XT). `STRATA_NEMO_RESEED=N` caps the experts copied, 0 turns it off, as do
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
streams on the card. For HIP and Vulkan details see [below](#vulkan-fast-mode-prompts). Fast mode favors prompt experts used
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
outside the [prompt path on the card](#vulkan-fast-mode-prompts), and on Vulkan chunks of 16 queries or more are scored on
cooperative matrices. Set `STRATA_NEMO_NOGPUATT=1` to disable this path.

```bash
STRATA_NEMO_FAST=1 rustingstrata bench --backend cuda --model "$MODEL" --ctx 9216 --pp 256,2048,4096,8192 --tg 65 --reps 2 --threads 6
STRATA_NEMO_FAST=1 rustingstrata bench --backend vulkan --model "$MODEL" --ctx 9216 --pp 256,2048,4096,8192 --tg 65 --reps 2 --threads 6
```

### Vulkan execution

- A prompt chunk (48 tokens or more, 1024 by default) runs on the GPU except for the routing and the streams. A
  recurrent layer is one device chain: the six projections, the conv, the delta-net scan over the chunk and the
  output projection, with the state staying on the GPU. The attention of a chunk runs on the GPU while the context is
  within the indexer's `top_k` (2048 keys). Beyond that it uses the CPU unless fast mode offloads sparse attention. The router, the latent projection and the shared
  expert go in one round trip. The routed experts run in groups, the ones not in VRAM streamed up; the staged ones
  that get at most `STRATA_NEMO_CPUMIN` tokens in the chunk run on the CPU instead, at the same time, so their
  weights do not cross PCIe.
- `--arena` on a discrete card moves the routed experts at load into host memory the GPU copies from directly, layer by
  layer while 6 GB of RAM stay free and the driver has room. The MXFP4 file needs 48 GB for it, and all of them fit with
  64 GB of RAM. Only the experts take RAM, the rest of the file stays mapped. Experts without room are read from the mapped file as without the flag.
  The output does not change without fast mode. On RADV the GTT size is a limit too, half of the RAM by default
  (`ttm.pages_limit`).
- A decode token keeps the three streams, the recurrent state and the K/V on the GPU, so a mixer layer costs no
  round trip. Each MoE layer reads its router and block input back once, the experts in VRAM run as one grouped call,
  and the others on the CPU at the same time. This path holds for contexts up to 2048 tokens (the indexer's `top_k`);
  a longer context reads the caches back. In fast mode it holds for any context: the attention reads the rows the prompt
  keeps on the card, the recurrent layers use the prompt's kernels, and dense layers stay on the card.
- The expert cache follows the text: the most used expert that missed takes the slots of a less used one, at most one
  a layer a token. With a 14 GB budget a decode token had 57% of its experts in VRAM, against 24% without it.

#### Vulkan fast mode prompts

With `STRATA_NEMO_FAST=1` on Vulkan, prompt chunks keep their streams, activations and expert choice on the card.
Much of this path follows [Basalt](https://github.com/jesdga95/basalt)'s for the same model.

- The router reads the streams before a layer's mixer, so it runs first and the host prepares the expert call meanwhile.
- Past 2,048 keys the indexer, the key choice and the attention run on the card over K/V rows kept there (f16, and f32
  indexer rows, whatever `--kv` says): 12 KB a token of context. Decode tokens use the same rows.
- Those rows grow in place as the context does. When the card is full, the least used experts leave the cache for them.
  When that is not enough, the request ends with an error that names the context the card has room for.
- MXFP4 experts run on 8-bit float cooperative matrices where the driver has them (RDNA4 on RADV), else on int8 ones.
- With `--arena` and every expert in that host memory, a prompt borrows the expert cache: each layer keeps its most
  recently used experts, and the others are copied in two layers ahead. When decode resumes, the cache takes its slots
  back. `RADV_EXPERIMENTAL=transfer_queue` lets those copies run beside the compute. This needs a driver with sparse
  buffers; without them, or without `--arena`, experts stream through the three slots.
- A short chunk needs only some of those experts. There the cache stays as it is, each layer copies the experts its router
  picked, and meanwhile the CPU runs those that few tokens use. Which of the two ways is faster is estimated from the
  chunks before: the share of experts they used, the copy rate and the times taken. The CPU's part
  follows measured times, so a short prompt read twice can round differently and flip near ties; with `--fixed-experts` all of
  these experts run on the card.
- `serve` keeps up to 8 checkpoints of a conversation in RAM (about 32 MB each), so a follow-up request reads only what is
  new, also when the client leaves the thinking out of the history.
- A prompt is read in chunks of 8192 tokens. Where the card has no room for one, the chunk is halved for that prompt,
  down to 1024. `--chunk N` fixes the size: if it does not fit, the layers run one by one through host memory, with a
  warning. On CUDA stay at 1024 or less: above it sparse attention runs on the CPU. With `--chunk dynamic` each prompt takes the largest size that fits, from 16384 tokens
  (`STRATA_CHUNK_MAX`) down by halves. This is meant for `--arena`, where the prompt borrows the room from the expert cache.
- 1.25 GiB, 272 KiB a chunk token and 13 KiB a token of `--ctx` (65,536 without one) stay free of weights: about
  4.2 GiB at the defaults, 1.1 GiB less with `--chunk 4096`. With `--arena`, `dynamic` counts 1024 tokens here and a
  larger fixed chunk 8192.

On HIP fast mode runs a prompt chunk on the card too: the streams, the recurrent layers, the scores (`idx_score`), the key
choice (`idx_select`, with the CPU path's order and tie-break), the attention over the chosen rows (`attn_sel_wmma`; within
the first 2,048 keys a list of all of them) and the router. MXFP4 experts run on 8-bit float matrix cores on gfx1200 and gfx1201, elsewhere on the int8 GEMM. A prompt borrows the
expert cache with `--arena`, and also with `STRATA_MLOCK_EXPERTS=1` and a model that fits in RAM: the copies then read the
registered pages of the file. Decode tokens past 2,048 keys read the same rows (`nemo_score_dec`, `idx_select`, `attn_sel_split_wmma`). At pp 8192 on an RX 9070 XT prefill rose from 207 to 1373 tok/s (`--vram-margin 512`,
`STRATA_MLOCK_EXPERTS=1`), measured on 2026-12-20, before this path and Vulkan's fast mode were merged. The weight budget
keeps the reserve above, as on Vulkan; without it the chunk's scratch or the experts' three staging slots could miss their
allocation, and the experts then ran on the CPU (about 70 tok/s).

#### Vulkan fast mode decode

Where the card can choose a token's experts itself, a token, or a token and its MTP draft together, is one submission
instead of a round trip a layer. The card routes, runs the experts in VRAM and waits only where one is missing; the CPU runs those meanwhile, on as many threads as `--threads`
says, pinned with `--pin`. An answer that takes long, as from a cold drive, delays the token and changes nothing.

- The expert cache then counts every lookup, forgets slowly, and gives the slot of the least used expert to one that was missed
  twice and is used more. The copies run beside the next token with `--arena` and a transfer queue
  (`RADV_EXPERIMENTAL=transfer_queue`), on HIP also with `STRATA_MLOCK_EXPERTS=1`. The refill after a prompt (`STRATA_NEMO_RESEED`) is off.
- With `--arena` and every expert in that host memory, the second matrix of each expert is stored by column at load. Most of
  its inputs are zero, and their columns are not read. The values are the same. On HIP with `STRATA_MLOCK_EXPERTS=1` only these
  matrices move there, and the file gives back their RAM.
- It needs MXFP4 experts, the dense matrices in VRAM, and a card with 8-bit float cooperative matrices and conditional rendering
  (RDNA4 on RADV), or HIP on gfx12, where a late answer holds the queued step instead of splitting it. Elsewhere the host chooses the experts, and `--verbose` says at the start what is missing.

The results round differently from the default path's and can flip near ties.

| Variable | Default | Effect |
|---|---|---|
| `STRATA_DS_GPU_EXPERTS` | unset (a share of the free VRAM) | VRAM budget in GB for the weights and the expert cache |
| `STRATA_NEMO_CHUNK` | unset | Prompt chunk in tokens, before `--chunk`. Without either: `1024`, in fast mode on CUDA, Vulkan and HIP as described above |
| `STRATA_NEMO_FAST` | unset | `1` enables the experimental Nano GPU paths described above |
| `STRATA_NEMO_WY` | unset | `1` enables the optional blocked recurrent scan and fused Q8 packing on Ampere and newer CUDA devices |
| `STRATA_NEMO_PIN_MIB` | unset | CUDA fast mode, one GPU. Maximum MiB of pinned off-card expert weights after the first grouped prompt. Keeps GPU placement stable while active. |
| `STRATA_NEMO_CUDA_MOE` | unset | `1` enables CUDA expert fusion and grouped expert GEMMs for Nano |
| `STRATA_NEMO_GPU_MOE_MIN` | `48` | Minimum chunk size for grouped GPU experts on Vulkan or with CUDA fusion enabled |
| `STRATA_NEMO_NOADMIT` | unset | `1` keeps the expert cache as filled first |
| `STRATA_FIXED_EXPERTS` | unset | Same as `--fixed-experts`: the experts in VRAM stay as they are after the first prompt (the warm-up in `serve`), so a repeated prompt gives the same text |
| `STRATA_NEMO_NODEV` | unset | `1` disables all-device stream decoding. Sparse attention and recurrent layers may still run on the GPU |
| `STRATA_NEMO_NOGDP` | unset | `1` runs the recurrent layers of a decode token on the CPU |
| `STRATA_NEMO_NOFUSE` | unset | `1` reads the router, the latent projection and the shared expert back in separate trips |
| `STRATA_NEMO_NOFP8` | unset | `1` keeps the BF16 matrices on an FP8 grid as BF16 instead of repacking them as MXFP8; goes before `STRATA_NEMO_FP8` |
| `STRATA_NEMO_FP8` | unset | Round BF16 matrices off the FP8 grid to MXFP8 at load: `1` those the original checkpoint has FP8 scales for, `2` also the recurrent projections and the output head |
| `STRATA_NEMO_CPUMIN` | `24` (`4` in fast mode) | A prompt chunk runs the staged experts that get at most this many tokens on the CPU; `0` streams them all. Unset, in fast mode with `--arena` (on HIP also with `STRATA_MLOCK_EXPERTS=1`), the CPU takes those with at most 24 tokens, but no more than it gets through while the card copies the others, and none with `--fixed-experts` |
| `STRATA_NEMO_NOGDPCHUNK` | unset | `1` runs the recurrent layers of a prompt chunk on the CPU |
| `STRATA_NEMO_NOGPUATT` | unset | `1` uses CPU attention for prompt chunks and sparse decode |

Speed of the Q4_K_M file on an RX 9070 XT (16 GB), Vulkan, `--vram-margin 2048`, 64 tokens generated, mean of two runs:
a prompt of 512 tokens prefills at 189 tokens/s and decodes at 21; a prompt of 2048 tokens prefills at 186 and decodes
at 15.5 (226 and 16.5 with `STRATA_VK_GFX_QUEUE=1`, the graphics queue family: on AMD the default is a compute-only
family so that a long prefill does not hold back the desktop, and this workload runs about 18% slower there). With
the recurrent layers and the attention of a chunk on the CPU, and a chunk of 256 tokens, the same prompts prefilled at
55 and 54 tokens/s. What is left of a 1024-token chunk is the experts: the ones not in VRAM stream through PCIe once a
chunk, 2 s of its 4.5 s at the link's 12 GB/s on the test machine's PCIe 3.0 x16. These figures cover RustingStrata on the RX 9070 XT.

On the same card with `--backend hip` (`--gpu --pp 512 --tg 64 --vram-margin 3000`, the `leo-ab` run
`runs/nemochonk-hip/20261219-044627`): prefill 111 tokens/s and decode 14.85 tokens/s against Vulkan's 161.7 and 19.2.
The HIP kernels are the same shapes as the Vulkan shaders (`nemo_read`, `nemo_write`, `nemo_kv`, `nemo_attn`,
`nemo_attn_chunk`, `nemo_gdp`, `nemo_conv_chunk`, `nemo_gdp_scan`, `nemo_gdp_norm`, `relu_sqr`). The gap was the
expert budget: `hipMalloc` rounds every allocation up to 2 MiB, so HIP fitted 3658 expert slots in 11861 MiB and left
1927 MiB of the budget unused, against Vulkan's 4878 slots in 12049 MiB with 0 MiB left. A Q4_K expert matrix
(1.69 MiB) took 2 MiB, a Q6_K one (2.46 MiB) took 4 MiB, the 428 dense matrices took 2576 MiB for 2091 MiB of data, and
the ~480 small per-layer vectors of the recurrent and attention layers took ~870 MiB for 84 MiB. On HIP the expert cache, the
dense matrices and those vectors now come from shared chunks (64 MiB, 64 MiB and 4 MiB; Vulkan is unchanged, and
`STRATA_DS_ARENA=0` goes back to one allocation each on HIP). Same command with `STRATA_MLOCK_EXPERTS=1`, three reps,
arenas off then on: 4110 expert slots with 1662 MiB of the budget unused, then 4812 slots with none unused; peak VRAM
15026 then 13792 MiB; prefill 122 then 230 tokens/s and decode 19.3 then 26.5 (Vulkan, same file and flags: 186.7 and
24.5 with 5070 slots). Prefill follows the unused budget rather than the slot count: with arenas off, `--vram-margin
6000` fits only 3387 slots but prefills at 234 tokens/s, because none of the budget is left over; the cause is not
found. The arenas change nothing a kernel computes: `STRATA_NEMO_CHECK_DEV=1` gives the same logit differences with
them on and off, and the argmax of every checked token matches the host path. The MXFP4 file runs on HIP too: on AtomicChat's MXFP4_MOE build (`--gpu --pp 512 --tg 64
--vram-margin 3000`, one run each) HIP prefills 85.1 tokens/s and decodes 15.8 against Vulkan's 176.3 and 18.9;
`score` on the Rome prompt gives the same top token " Rome" on both (-0.0078 against -0.0074 and the CPU's -0.0087).
With `STRATA_MLOCK_EXPERTS=1` and a model that fits in RAM, HIP also registers NemoChonk's expert pages with the device at
load (2 s for 46 GB), so an expert is copied to the card from the mapped file and not through a host buffer. On the RX
9070 XT (ggml-org MXFP4 file with its MTP head, `STRATA_NEMO_CHUNK=2048 STRATA_NEMO_FAST=1 STRATA_NEMO_CPUMIN=24`, two texts, mean of
three runs) decode after 512 tokens rose from 26 to 28-29 tokens/s and prefill of 3000 tokens from 210-218 to 229-231.

Checks: the CPU forward agrees with llama.cpp to quantization noise. The GPU paths are compared with the CPU: on a
random-token input the logprob gap to the CPU run is the same (0.12 mean) for every GPU path of this engine, the older
projection-only one included, because the GPU GEMVs quantize their activations to 8 bits. `STRATA_NEMO_CHECK_GDP=1` and
`STRATA_NEMO_CHECK_DEV=1` run each recurrent layer, and each decode token, on the host path as well and print the
difference; `tests/nemochonk_dev.rs` checks the stream, K/V, attention and prompt-chunk kernels against host code. On the MXFP4 file
the Vulkan run and the CPU run (`STRATA_DS_GPU=0`) of `score` agree on the Rome prompt below: top token " Rome" at
log-probability -0.0077 against -0.0079, the same top 5, logits within 1.4% of the largest (prefill) and 1.6% (a decode
token on the device path).

```bash
echo '{"prompt":[1,2599,9056,1398,10188,1460,13125,1046,1879,9056,1398,26048,1460,19639,1046,1879,9056,1398,36096,1460],"continuation":[1]}' > rome.json
rustingstrata score --backend vulkan --model NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf --input rome.json
STRATA_DS_GPU=0 rustingstrata score --model NemoChonk-Nano-95B-A7B-Preview-MXFP4-BF16.gguf --input rome.json
```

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
- For repeatable comparisons use the same devices, VRAM budget and expert placement. Changing
  `STRATA_DS_GPU_FRACTION` or the number of GPUs can switch expert operations between batched
  and fallback paths. Small rounding differences can change a greedy choice even with `STRATA_DS_CPU_SHARE=0`.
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
comparisons. For a cache check with the complete weights, run the following from the source tree.

```bash
STRATA_HY4_MODEL="$M" STRATA_DS_GPU=1 STRATA_DS_BACKEND=cuda STRATA_FIXED_EXPERTS=1 \
  cargo test --release --test hy4_forward reset_discards_device_and_host_history -- --ignored
```

The 63 GB Engram table stays memory-mapped on the host. When the main shard is too large
for automatic preload, the engine can warm just the routed experts in the background on
local storage. This starts at first prefill if available RAM covers the experts plus 6 GiB.
For IQ2_CH the experts alone take about 41 GiB. The OS can reclaim these pages.
Set `STRATA_PRELOAD=0` to skip automatic warmup.

With `--device 0,1` on CUDA or Vulkan, the engine splits layers by GPU memory budget
and runs attention on the GPU holding the query projection. It distributes routed experts
by remaining cache space, keeps each expert's three projections together and runs the
cards' batches concurrently. If all cache budgets are exhausted, it distributes the work
evenly and streams weights. Dense weights load first. `STRATA_DS_GPU_EXPERTS` sets a
weight budget in decimal GB for cache placement, not a hard limit on device allocations.

Once the expert cache fills, each GPU looks up the oldest eligible slot of the right
matrix type and shape. GPUs can refill their slots concurrently during decode.
`STRATA_DS_CPU_SHARE` sets the fraction of expert cache misses to compute on the CPU.
For example, compare `0` and `0.7` with the same prompt and thread count if the weights
fit in system memory. Leave it unset for adaptive placement without `--fixed-experts`.
`STRATA_DS_PROF=1` prints per-token cache counts and phase times. The benchmark totals
also include prefill and warmup.

The short test checks that inference runs. For throughput comparisons, use the same
weights and settings with `--pp 32,511,513,2048,2049,4096,8192,8192 --tg 32 --reps 2`.
Report prefill and decode separately and note any other GPU work and disk reads.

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
| `STRATA_NEMO_NOFP8` | `1` keeps NemoChonk Nano's FP8-grid BF16 matrices as BF16 (no MXFP8 repack at load) |
| `STRATA_NEMO_FP8` | `1` or `2` rounds NemoChonk Nano's BF16 matrices to MXFP8 at load |
| `STRATA_NEMO_CHUNK` | Prompt chunk in tokens for NemoChonk Nano; goes before `--chunk` |
| `STRATA_DS_CHUNK` | Prompt chunk in tokens: default 1024 for Hy4-flash, Kolibri 1.1 and GigaChat 4, 512 for DeepSeek. Inkling 2: 2048 on one card, 512 on several |
| `STRATA_GLM_CHUNK` | Prompt chunk for GLM, default 512 |
| `STRATA_G4_CHUNK` | Prompt chunk for Gemma 4, default 256. 1 is token by token. With `STRATA_G4_RESIDENT=1` it also sizes the prefill scratch on the card |
| `STRATA_G4_PROF` | `1` prints the prefill and decode times of Gemma 4 |
| `STRATA_G4_RESIDENT` | `1` runs Gemma 4 prefill and decode on the card with an expert pool ([details](#run-the-whole-model-on-the-card-experimental)) |
| `STRATA_G4_LAYERS` | Gemma 4 runs only the first N layers, on the host and the resident path. For tests on a card that cannot hold the model |
| `STRATA_G4_DUMP` | Directory: Gemma 4 appends the per-layer hidden states (`attn_out`, `ffn_mlp`, `ffn_moe`, `l_out`, ...) there as raw f32. The host path then takes the prompt one token at a time; the resident path keeps its chunks, writes a row per token, and syncs after each point. `STRATA_G4_CHUNK=1` gives the one-token path |
| `STRATA_G4_LOGITS_DUMP` | File: Gemma 4 appends every logit row it returns as raw f32 |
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
| `STRATA_HY41_MODEL` | First AngelSlim Hy4.1-flash shard for the tokenizer and metadata test |
| `STRATA_QWEN4_TOKENIZER`, `STRATA_HY4_MODEL`, `STRATA_INKLING2_MODEL` | Files for `tests/qwen4_tokenizer.rs`, `tests/hy4_forward.rs` and `tests/inkling2_forward.rs` |
