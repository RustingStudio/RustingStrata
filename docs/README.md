# Docs

Install, quick start and the headline numbers are in the [README](../README.md).

The docs are split by audience: user guides answer "how do I run it", `results/` holds
single-machine run records, `dev/` holds tuning, plans and internals. A guide carries
current behavior and knobs only — history lives in git and pull requests, raw runs in
`results/`.

## Guides

- [USAGE.md](USAGE.md): every command and flag, the chat page, the server API, prompt caching, several GPUs. Start here.
- [MODELS.md](MODELS.md): which GGUF files run, with which command, and what is limited per model.
- [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md): every GPU tried so far.
- [HIP.md](HIP.md): the HIP (ROCm) backend for AMD cards.
- [AMD.md](AMD.md): known AMD issues and what to send in a report.
- [INTEL_ARC.md](INTEL_ARC.md): notes for Intel Arc cards.
- [DEEPSEEK_L40S.md](DEEPSEEK_L40S.md): settings for DeepSeek-V4.1 on multi-GPU hosts, not yet measured on that machine.
- [HOSTING.md](HOSTING.md): running a server for other people — keys, TLS, systemd, usage log.
- [CALIBRATION.md](CALIBRATION.md): `rustingstrata calibrate` and the file it writes.
- [VISION.md](VISION.md): image input.
- [LORA.md](LORA.md): LoRA and abliteration adapters.
- [MINICPM_VOICE.md](MINICPM_VOICE.md): MiniCPM-o voice mode, speech synthesis and duplex audio.
- [RPC.md](RPC.md): when the weights do not fit one machine — run the server elsewhere.
- [KV_STREAM.md](KV_STREAM.md): when a long session's KV cache outgrows VRAM — page it to host RAM.
- [COMPARE.md](COMPARE.md): matching RustingStrata and llama.cpp commands, and how to check token agreement.

## Benchmark summary

- [BENCHMARKS.md](BENCHMARKS.md): every model against llama.cpp, and other engines where measured. The rules, the machines and the caveats are here; raw single runs are below.

## Run records (`results/`)

One machine, one campaign, numbers with their conditions. Cited from the guides above.

- [results/v100-results.md](results/v100-results.md): V100 parity and benchmarks, written by `tools/bench_v100.sh`.
- [results/datacenter-nvidia-results.md](results/datacenter-nvidia-results.md): A100, A30, L40S and H100 test runs and benchmarks.
- [results/minicpm-bench.md](results/minicpm-bench.md): MiniCPM-o 5.5 text and speech on an RTX 3060, against llama.cpp.
- [results/qwen4-long-context-results.md](results/qwen4-long-context-results.md): community run, Qwen4-35B-A3B tool calls and code from 64K to 512K context on a 12 GB RTX 4070 Ti.
- [results/parity/](results/parity/): the numerical-consistency JSON behind the parity tables.

## Developer notes (`dev/`)

- [dev/ENV-VARS.md](dev/ENV-VARS.md): the long tail of tuning and debug environment variables.
- [dev/card-comparison.md](dev/card-comparison.md): comparing two cards for long prompts and long replies.
- [dev/gemma4-resident-plan.md](dev/gemma4-resident-plan.md): the Gemma 4 resident-decode measurements and plan (the feature is in MODELS.md).