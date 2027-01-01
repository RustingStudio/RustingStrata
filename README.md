# RustingStrata

[![Reviewed by Aletheore](https://img.shields.io/badge/Reviewed%20by-Aletheore-16140F)](https://aletheore.com)

[Quick start](#quick-start) · [Models](docs/MODELS.md#architectures) · [GPUs](docs/SUPPORTED_GPUS.md) · [All guides](docs/README.md)

RustingStrata is a pure-Rust inference engine for GGUF models, built for MoE models that do not fit in VRAM. Experts
that do not fit in VRAM run on the CPU at the same time as the GPU work. It runs on CUDA and Vulkan with no C++ build
step and no ggml for language inference. It has a chat page and an OpenAI-compatible server.
[MiniCPM-o speech output](docs/MINICPM_VOICE.md) uses an optional native Token2Wav library.

## Install

```powershell
# Windows: installs to %LOCALAPPDATA%\Programs\RustingStrata, adds it to PATH, makes a Start menu entry
irm https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.ps1 | iex
```

```bash
# Linux x86_64: installs to ~/.local/bin
curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh

# Arch Linux (AUR)
yay -S rustingstrata-bin

# From source (Rust 2024 edition; on Windows install the Visual Studio C++ Build Tools first)
cargo build --release    # the binary is target/release/rustingstrata
```

Binaries are also on the [releases page](https://github.com/RustingStudio/RustingStrata/releases).

`rustingstrata update` replaces the binary with the newest release. `rustingstrata update --check` only says whether
one is out, and `serve` prints a line at start when one is. A binary from a package manager (the AUR package) is
updated with that package manager.

### GPU requirements

`--gpu` picks CUDA when it loads, else Vulkan. `--backend cuda`, `--backend vulkan` or `--backend hip` chooses one.

| Backend | Needs |
|---|---|
| CUDA | An NVIDIA driver with the CUDA NVRTC library. Pascal (sm_61), Volta (sm_70), Turing (sm_75) and Ampere or newer (sm_80+). |
| Vulkan | A Vulkan 1.3 driver with int8/16/64 and subgroup size 32 or a fixed 64. shaderFloat64 is used where present; without it (Intel Arc) the FP64-free kernel variants run, see [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md#intel-arc-vulkan). |
| HIP | A ROCm runtime with hiprtc (`libamdhip64.so`, `libhiprtc.so`). Experimental: see [docs/HIP.md](docs/HIP.md). |

- The first CUDA run compiles the kernels (~15 s) and caches them. HIP compiles for the card's `gfx` target on first
  use.
- CUDA 13 dropped Pascal and Volta, so a P40 or a V100 needs the 12.x toolkit. Maxwell and older cards use Vulkan.
- NVRTC is found by name: `libnvrtc.so`, or `nvrtc64_130_0.dll` or `nvrtc64_120_0.dll` on Windows (on `PATH` or
  under `%CUDA_PATH%\bin`). `STRATA_NVRTC` names another file. Without NVRTC the run falls back to Vulkan.
- A Vulkan driver without one of the features is refused at start, with the list of what it lacks.

Every GPU tried so far is in [docs/SUPPORTED_GPUS.md](docs/SUPPORTED_GPUS.md).

## Quick start

Run `rustingstrata` with no arguments, or double-click `rustingstrata.exe` on Windows. It starts a server on
http://127.0.0.1:8080 and opens the chat page. The chat page downloads models from Hugging Face and switches between
the models in your models folder.

Any app that takes an OpenAI-compatible address can use `http://127.0.0.1:8080/v1` (Open WebUI, Jan, SillyTavern,
code editors).

`rustingstrata interface` asks a few questions in the terminal, prints the command they make and runs it.

With flags:

```bash
M=path/to/model.gguf

rustingstrata serve --gpu --open               # the chat page; it downloads models
rustingstrata calibrate --model $M --dry-run   # preview what calibrate will measure
rustingstrata calibrate --model $M             # once per model and machine: finds the fastest settings
rustingstrata chat --model $M --gpu            # --think false turns thinking off, --temp 0.7 samples
rustingstrata generate --model $M --gpu --prompt "Write a haiku about rivers." -n 128
rustingstrata serve --model $M --gpu --addr 127.0.0.1:8080
rustingstrata serve --model $M --gpu --pretty --graph --status-interval 250ms   # live metrics and speed graphs
rustingstrata bench --model $M --gpu --pp 512,4096 --tg 128
```

Without `--gpu` the model runs on the CPU reference, which is slow and meant for checking. On a machine without a
usable GPU, use `--fast-cpu`. DeepSeek, GLM, Hy4 and Inkling 2 open the GPU by themselves.
[SparkV1.1 50M](docs/MODELS.md#sparkv11-50m-chat) runs on CPU or CUDA with `--gpu`.
[Spark V1 10M](docs/MODELS.md#sparkv1-10m-a7m) runs on the CPU without extra flags.

## What it can do

- Chat in the terminal or in the browser, or point another app at it over the OpenAI or Anthropic API.
- Take image, audio and spoken output on the models that support them; run LoRA adapters; use tools over MCP.
- Run on an NVIDIA, AMD or Intel GPU, on Apple Silicon, or on the CPU alone; split a model over several cards in one
  machine, or over a second machine on the network; answer several requests at once.

Qwen3.6-35B-A3B on an RTX 3060 12 GB (Ryzen 5 7600X, 32 GB RAM), CUDA, greedy, against llama.cpp tuned for the same
file. Neither file fits in VRAM.

| | RustingStrata | llama.cpp |
|---|---|---|
| UD-Q5_K_M (25.2 GiB), decode after a 4K prompt | **80.5 tok/s** | 64.4 |
| UD-Q5_K_M, prefill of a 4K prompt | **1530 tok/s** | 1118-1122 |
| UD-Q2_K_XL (11.7 GiB), decode after a 4K prompt | **113.4 tok/s** | 66.5 |
| UD-Q2_K_XL, prefill of a 4K prompt | 2216 tok/s | ~2236 |

One 3090 serving the same 35B model decodes 49 tok/s for one client and 129 tok/s across 64 streamed chats at once.
Every model, every card and the method behind these numbers are in
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## What it runs

Twenty model families, from 50M to 975B parameters: the Qwen lines (Qwen3, 3-Next, 3.5, 3.6, 3.8-Flash-Next, 4),
Gemma 3 / 3n / 4, MiniCPM5 and MiniCPM-o 5.5, Inkling 2, DeepSeek-V4.1-Flash, GLM-5.3-Flash, Hy4 and Hy4.1, KoliBri
1.1, GigaChat 4, Raon, Muse Glimmer, NemoChonk Nano, Nemotron Cascade 3, Mellum, Ternary Bonsai, Recursive Flint,
SenseNova-Loop and Spark.

For each one the file to download, the memory it needs and the flags it wants:
[docs/MODELS.md](docs/MODELS.md), with the [model table](docs/MODELS.md#architectures) for GPU support and limits.

## Uninstall

Delete the binary and the data folders. The models folder can be large: keep it if other tools use the files.

```bash
rm ~/.local/bin/rustingstrata           # AUR: yay -R rustingstrata-bin
rm -r ~/.cache/rusting_strata           # kernels, calibration, expert profiles
rm -r ~/.local/share/rusting_strata     # downloaded models, usage stats
```

Windows (PowerShell):

```powershell
Remove-Item -Recurse "$env:LOCALAPPDATA\Programs\RustingStrata", "$env:LOCALAPPDATA\rusting_strata"
Remove-Item "$([Environment]::GetFolderPath('Programs'))\RustingStrata.lnk"
$d = "$env:LOCALAPPDATA\Programs\RustingStrata"
[Environment]::SetEnvironmentVariable('Path', ((([Environment]::GetEnvironmentVariable('Path','User')) -split ';') -ne $d) -join ';', 'User')
```

`XDG_CACHE_HOME`, `XDG_DATA_HOME` and `--models-dir` move these folders: delete them where you pointed them. Models
that the chat page found in the Hugging Face or llama.cpp cache stay there.

## Documentation

[Browse the guides](docs/README.md) or go straight to
[CLI flags](docs/USAGE.md#flags), [server API](docs/USAGE.md#server-api),
[hosting](docs/HOSTING.md) or [calibration](docs/CALIBRATION.md).

Want to test KVBits? [Try the experimental Qwen3-4B examples](docs/KVBITS.md)
to compare decode speed, VRAM and next-token agreement.

## Development

```bash
cargo build --release
cargo test --release      # GPU tests need the model: STRATA_MODEL=path/to/model.gguf
python3 -I tools/parity.py "$M" --extra=--gpu --tag gpu   # agreement with llama.cpp (needs llama-server once)
```

CI only builds, so run the tests before a pull request.
[Developer guides](docs/dev/README.md) · [Source map](docs/dev/internals.md#source-map) · [Benchmark records](docs/results/README.md)

## License

RustingStrata is released under the [RustingStrata License 1.0 with an additional restriction on training by Anthropic](LICENSE.md). You may use, modify and distribute it,
including for commercial services, as long as you keep the license and credit Vasyl Trefilov as the original author.
You may not sell RustingStrata itself.

[![Reviewed by Aletheore](https://img.shields.io/badge/Reviewed%20by-Aletheore-16140F)](https://aletheore.com)
