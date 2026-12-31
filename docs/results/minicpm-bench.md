# MiniCPM-o 5.5 on an RTX 3060

Linux, Ryzen 5 7600X, 32 GB RAM, 12 GB RTX 3060, CUDA, six CPU threads.
Release profile with native CPU instructions, LTO disabled and 16 codegen units.
The desktop shared the GPU.
Weights from [OpenBMB](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf),
`MiniCPM-o-5_5-mix_q3gud_im.gguf`, SHA256
`7354163f4b4a0bead0727d789b60d503c025357b6de007182a42f5a128bd6f66`.

## Original text benchmark with 2048-token chunks

Mean tokens per second over two runs at each length. One 128-token warmup, a reset before
each run, no prompt reuse. Fixed placement with 5260 of 10240 experts resident on GPU,
F16 KV, 66048 context, 2048 chunk, no MTP. Prompts are prefixes of a 150061-token corpus
of documentation and source code with no looping. Each decode requests 64 greedy tokens.

| Prompt tokens | Prefill | Decode |
| ---: | ---: | ---: |
| 128 | 293.1 | 46.3 |
| 512 | 753.4 | 47.1 |
| 2048 | 1545.8 | 46.4 |
| 4096 | 1518.5 | 46.0 |
| 8192 | 1465.3 | 44.0 |
| 16384 | 1367.6 | 43.3 |
| 32768 | 1221.7 | 40.6 |
| 65536 | 982.4 | 34.3 |

### Reproduce

From the repository root with `MODEL` set to the GGUF path, run

```sh
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 CARGO_PROFILE_RELEASE_DEBUG=0 cargo build --release --locked
for f in docs/USAGE.md docs/MODELS.md docs/VISION.md src/model.rs src/backend.rs
do
  git show "7473d5f2:$f"
done > target/minicpm-corpus.txt
RAYON_NUM_THREADS=6 target/release/rustingstrata bench --model "$MODEL" \
  --backend cuda --gpu --threads 6 --ctx 66048 --chunk 2048 --fixed-experts \
  --kv f16 --mtp 0 --prompt-file target/minicpm-corpus.txt \
  --pp 128,512,2048,4096,8192,16384,32768,65536 --tg 64 --reps 2 \
  --json-out target/minicpm.json
```

The corpus SHA256 is `0022f61984968ade589087e45586ed0b89bcbfa8dbc4c7d2ac089b626974b7fa`.
The [per-run JSON](minicpm-o55-3060.json) includes FNV-1a fingerprints of little-endian
32-bit prompt and output token IDs. These check repeatability within the engine.
All 16 runs generated 64 tokens. Both prompt and output fingerprints matched within each pair.
The expert hit rate was 51.2% with no swaps.

## RustingStrata vs llama.cpp

llama.cpp was faster on all eight text prompts on this machine. Its smallest prefill lead
was 3.4% at 2048 tokens. At 65536 tokens it averaged 23.5% faster prefill and 20.9% faster
decode, saving about 12.7 seconds on prefill. These are means of two runs, so small gaps
are sensitive to desktop load. This test covers the text model only.

PP is prompt processing and TG is decode, both in tokens per second. The last column compares
fingerprints of the first 64 generated tokens across engines. Each engine repeated its own
continuation at every length.

| Prompt | RustingStrata PP | llama.cpp PP | RustingStrata TG | llama.cpp TG | Same 64 tokens |
| ---: | ---: | ---: | ---: | ---: | :---: |
| 128 | 293.1 | 329.1 | 46.3 | 55.3 | yes |
| 512 | 753.4 | 791.0 | 47.1 | 53.2 | yes |
| 2048 | 1545.8 | 1597.7 | 46.4 | 52.9 | no |
| 4096 | 1518.5 | 1589.9 | 46.0 | 52.4 | yes |
| 8192 | 1465.3 | 1610.5 | 44.0 | 49.5 | no |
| 16384 | 1367.6 | 1500.4 | 43.3 | 49.4 | no |
| 32768 | 1221.7 | 1409.3 | 40.6 | 47.2 | no |
| 65536 | 982.4 | 1212.9 | 34.3 | 41.5 | no |

### Token agreement

Three of eight prompts produced identical 64-token fingerprints across engines. For the other
five prompts, a separate `score` run fed llama.cpp's preceding tokens to RustingStrata so that
one disagreement could not change the remaining input. Here are the counts of matching top
choices, each out of 64 positions.

| Prompt tokens | Matches |
| ---: | ---: |
| 2048 | 62 |
| 8192 | 64 |
| 16384 | 62 |
| 32768 | 64 |
| 65536 | 63 |

Overall, 315 of 320 choices agreed (98.4%). In all five disagreements, RustingStrata ranked
llama.cpp’s choice second.

The replay used the full-logit scoring path and had room for 5240 GPU experts, compared with
5260 during the speed test. Placement was fixed within each run. At 8192 and 32768 tokens the
replay matched all positions despite different timed continuations. The replay measures agreement
on the same histories. It cannot establish the cause of the timed differences or which answer was
better.

### Compare with llama.cpp

Use the same model and corpus as above. The comparison used the Linux CUDA 13.5 binary from
[llama.cpp b13558](https://github.com/ggml-org/llama.cpp/releases/tag/b13558) at `f8437be4f`.
Both engines ran separately on the same desktop GPU. RustingStrata used fixed expert placement.
llama.cpp used automatic placement, one slot and flash attention. The server had also processed
short setup requests before the warmup. This compares the two configurations as run.

In one shell start the local server with

```sh
llama-server -m "$MODEL" --host 127.0.0.1 --port 18655 -t 6 -tb 6 -c 66048 \
  -np 1 -cram 0 -fa on -b 2048 -ub 2048 -ctk f16 -ctv f16 --fit on
```

In another shell run

```sh
target/release/rustingstrata tokenize --model "$MODEL" --input - \
  < target/minicpm-corpus.txt > target/ids.json
python3 tools/minicpm_llama_bench.py target/minicpm.json target/ids.json > target/llama.jsonl
```

The script verifies the input fingerprint and checks that every server response reports zero cached
tokens. The server samples the first token from prefill. Requesting 65 tokens gives 64 decode steps.
The comparison uses the first 64 generated IDs and divides 64 by server decode seconds. HTTP time is
excluded. See the [per-run server measurements](minicpm-o55-llama-3060.json).

Stop the server to free GPU memory. Replay any differing continuations with the same preceding IDs
at every position. The optional scoring mode uses the CUDA, context and KV settings of this report.

```sh
RAYON_NUM_THREADS=6 python3 tools/minicpm_llama_bench.py target/minicpm.json target/ids.json \
  target/llama.jsonl target/release/rustingstrata "$MODEL" > target/disagreements.jsonl
```

## Voice

CUDA language, speech decoder and Token2Wav, device 0, 2048 context, no MTP, six threads,
`--cache-ram 0`, automatic voice reserve. See [setup and replay](../MINICPM_VOICE.md).

Two paced replays of a synthesized question, “What is the capital of France?”, returned the
first PCM bytes **3.04 s and 2.91 s** after the last active input sample. The engine read one
second of input at a time after a silent warmup second. Output lasted 2.00 s and 1.92 s.
An independent Whisper base.en transcription of each reply was “The capital of France is Paris.”
This measures the PCM pipe with recorded input. It excludes microphone and playback latency.

Three fresh processes read “The quick brown fox jumps over the lazy dog.” using `--text` and
`--output` with the same device settings. Synthesis includes speech conditioning from the
language hidden states, acoustic decoding and waveform generation. It excludes process startup,
model loading and the language forward. First PCM measures the first internal batch. WAV files
are written on completion.

| Run | First PCM (s) | Synthesis (s) | Audio (s) | Whisper base.en final word |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0.445 | 0.901 | 2.96 | dark |
| 2 | 0.590 | 1.026 | 2.64 | dock |
| 3 | 0.421 | 0.854 | 3.08 | dog |

All three were faster than real time once conditioned. The first eight words matched on all
three transcripts. The last word varied. This check alone cannot distinguish pronunciation
errors from recognition errors.

## Vulkan voice on the RTX 3060

Linux, device 0, same model and 2048 context, six threads, no MTP, fixed experts,
`--cache-ram 0 --gpu --backend vulkan --voice-device vulkan`. The [adapter](../MINICPM_VOICE.md)
was built with `-DGGML_VULKAN=ON`. The desktop shared the GPU and a build ran on the CPU.

Two fresh processes read the same fox sentence. The first took 5.608 s to synthesize
2.720 s of audio, with first PCM at 2.790 s. A repeat with warm driver caches took
0.817 s for 2.720 s of audio, with first PCM at 0.424 s. Whisper base.en recovered
the full sentence both times. These timings exclude loading and the language forward.

The paced duplex replay returned first PCM 3.228 s after the last active sample and
2.040 s of audio. Whisper base.en transcribed “The capital of France is Paris.”
This was one recorded question over PCM pipes, excluding microphone and playback latency.
