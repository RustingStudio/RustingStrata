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

The rows from Gemma 4 down have their own forward:

- They open the GPU by themselves. `--gpu` is not needed.
- The experts that do not fit in VRAM run on the CPU.
- The chat page of one server loads them like the other models.
- `rustingstrata calibrate` measures their prefill chunk too, except for DeepSeek. See [CALIBRATION.md](CALIBRATION.md).

Every model runs with `chat`, `generate`, `serve` and `bench`. `score` runs the Qwen-family rows, MiniCPM5, Kolibri 1.1,
GigaChat 4 and Inkling 2. `check` is in [USAGE.md](USAGE.md). Image input is in [VISION.md](VISION.md).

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
- Backends: Vulkan and HIP were run on an RX 9070 XT. The new CUDA kernels compile with NVRTC 12.9 for sm_70, sm_75
  and sm_80 (`cargo test --lib cuda::tests::nvrtc`) and were never run on an NVIDIA card. `serve` was not tried.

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
| `STRATA_DS_CHUNK` | Prompt chunk in tokens: default 1024 for Hy4-flash, Kolibri 1.1 and GigaChat 4, 512 for DeepSeek. Inkling 2: 2048 on one card, 512 on several |
| `STRATA_GLM_CHUNK` | Prompt chunk for GLM, default 512 |
| `STRATA_G4_CHUNK` | Prompt chunk for Gemma 4, default 256. 1 is token by token. With `STRATA_G4_RESIDENT=1` it also sizes the prefill scratch on the card |
| `STRATA_G4_PROF` | `1` prints the prefill and decode times of Gemma 4 |
| `STRATA_G4_RESIDENT` | `1` runs Gemma 4 prefill and decode on the card with an expert pool ([details](#run-the-whole-model-on-the-card-experimental)) |
| `STRATA_G4_LAYERS` | Gemma 4 runs only the first N layers, on the host and the resident path. For tests on a card that cannot hold the model |
| `STRATA_G4_DUMP` | Directory: Gemma 4 appends the per-layer hidden states (`attn_out`, `ffn_mlp`, `ffn_moe`, `l_out`, ...) there as raw f32. Forces a prompt chunk of 1; the resident path syncs after each point |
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
| `STRATA_QWEN4_TOKENIZER`, `STRATA_HY4_MODEL`, `STRATA_INKLING2_MODEL` | Files for `tests/qwen4_tokenizer.rs`, `tests/hy4_forward.rs` and `tests/inkling2_forward.rs` |
