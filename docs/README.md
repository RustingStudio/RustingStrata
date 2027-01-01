# Docs

Install, quick start and the headline numbers are in the [README](../README.md).

The docs are split by audience: user guides answer "how do I run it", `results/` holds
single-machine run records, `dev/` holds tuning, plans and internals. A guide carries
current behavior and knobs only — history lives in git and pull requests, raw runs in
`results/`.

## Speed and quality

- [BENCHMARKS.md](BENCHMARKS.md): every model against llama.cpp, and other engines where measured. The rules, the
  machines and the caveats are here. This is the current comparison, not the history; the raw single runs are in
  `results/` below.

## Guides

**Before the first run**: [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md) every GPU tried so far, the AMD notes and known
issues, Intel Arc - [HIP.md](HIP.md) the HIP (ROCm) backend.

**Per model**: [MODELS.md](MODELS.md) which GGUF files run, with which command, and what is limited per model -
[VISION.md](VISION.md) image input - [LORA.md](LORA.md) LoRA and abliteration adapters -
[MINICPM_VOICE.md](MINICPM_VOICE.md) MiniCPM-o voice mode, speech synthesis and duplex audio.

**For many users**: [HOSTING.md](HOSTING.md) keys, TLS, systemd, usage log -
[RPC.md](RPC.md) when the weights do not fit one machine.

**Reference**: [USAGE.md](USAGE.md) every command and flag, the chat page, the server API, prompt caching, several
GPUs - [CALIBRATION.md](CALIBRATION.md) `rustingstrata calibrate` and the file it writes -
[KV_STREAM.md](KV_STREAM.md) a long session's KV cache paged to host RAM.

## Run records (`results/`)

One machine, one campaign, numbers with their conditions. Cited from the guides above.

- [results/host-parallel.md](results/host-parallel.md): `--parallel` on an RTX 3060: `--ctx` against the expert cache, models bigger than RAM, `--chunk` against the pause.
- [results/gemma4-resident.md](results/gemma4-resident.md): Gemma 4 with `STRATA_G4_RESIDENT=1` on an RX 9070 XT: speed, MTP drafts, parity against the CPU forward.
- [results/nemochonk-9070xt.md](results/nemochonk-9070xt.md): NemoChonk Nano fast mode on an RX 9070 XT, Vulkan and HIP, with the parity runs.
- [results/v100-results.md](results/v100-results.md): V100 parity and benchmarks, written by `tools/bench_v100.sh`.
- [results/datacenter-nvidia-results.md](results/datacenter-nvidia-results.md): A100, A30, L40S and H100 test runs and benchmarks.
- [results/minicpm-bench.md](results/minicpm-bench.md): MiniCPM-o 5.5 text and speech on an RTX 3060, against llama.cpp.
- [results/qwen38-2080s-results.md](results/qwen38-2080s-results.md): Qwen3.8-Flash-Next IQ3_XXS on an RTX 2080 SUPER, a commit-by-commit A/B and Strata 0.2.24 beside it.
- [results/qwen4-long-context-results.md](results/qwen4-long-context-results.md): community run, Qwen4-35B-A3B tool calls and code from 64K to 512K context on a 12 GB RTX 4070 Ti.
- [results/parity/](results/parity/): the numerical-consistency JSON behind the parity tables.

## Developer notes (`dev/`)

- [dev/ENV-VARS.md](dev/ENV-VARS.md): the long tail of tuning and debug environment variables.
- [dev/compare-engines.md](dev/compare-engines.md): matching a RustingStrata command with a llama.cpp one, and checking token agreement.
- [dev/card-comparison.md](dev/card-comparison.md): comparing two cards for long prompts and long replies.
- [dev/gemma4-resident-plan.md](dev/gemma4-resident-plan.md): how the Gemma 4 resident decode is built (the switch is in MODELS.md, the numbers in `results/`).
- [dev/benchmarking.md](dev/benchmarking.md): what `bench` measures, and how to match it against another engine.
- [dev/internals.md](dev/internals.md): where the code is, and the parts of the engine that are not knobs.
- [dev/deepseek-multigpu.md](dev/deepseek-multigpu.md): DeepSeek-V4.1-Flash across several cards, from the code and
  the synthetic tests rather than from a measured host.