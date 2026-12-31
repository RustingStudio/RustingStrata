# MiniCPM-o 5.5 on an RTX 3060

Linux, Ryzen 5 7600X, 32 GB RAM, 12 GB RTX 3060, CUDA, six CPU threads.
Release profile with native CPU instructions, LTO disabled and 16 codegen units.
The desktop shared the GPU. No other inference job or build ran during the text benchmark.
Weights from [OpenBMB](https://huggingface.co/openbmb/MiniCPM-o-5_5-gguf),
`MiniCPM-o-5_5-mix_q3gud_im.gguf`, SHA256
`7354163f4b4a0bead0727d789b60d503c025357b6de007182a42f5a128bd6f66`.

## Text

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

## Voice

CUDA language, speech decoder and Token2Wav, device 0, 2048 context, no MTP, six threads,
`--cache-ram 0`, automatic voice reserve. See [setup and replay](MINICPM_VOICE.md).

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
