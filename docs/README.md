# RustingStrata guides

[Install RustingStrata](../README.md#install), then run `rustingstrata` to open the
chat page. If you already have a GGUF file, [start from the terminal](../README.md#quick-start).

## Run a model

| I want to… | Start here |
|---|---|
| Check my hardware | [Tested GPUs](SUPPORTED_GPUS.md#tested) · [AMD](SUPPORTED_GPUS.md#amd-gpus) · [ROCm](HIP.md) · [Intel Arc](SUPPORTED_GPUS.md#intel-arc-vulkan) |
| Pick a GGUF | [Model support and limits](MODELS.md#architectures) · [Quantization formats](MODELS.md#gguf-types) |
| Chat or generate text | [Terminal](USAGE.md#terminal) · [Chat page](USAGE.md#chat-page) · [Sampling](USAGE.md#sampling) · [Thinking](USAGE.md#thinking) |
| Use media or adapters | [Images and video](VISION.md) · [MiniCPM-o voice](MINICPM_VOICE.md) · [LoRA](LORA.md) |
| Look up a setting | [Commands](USAGE.md#commands) · [Flags](USAGE.md#flags) · [Presets](USAGE.md#presets) |

## Serve requests

- [Connect a client](USAGE.md#server-api) or check [request fields](USAGE.md#request-fields).
- [Host for other people](HOSTING.md) with [API keys](HOSTING.md#keys), [TLS](HOSTING.md#reverse-proxy-and-tls) and [request limits](HOSTING.md#limits-per-request).
- [Handle parallel requests](HOSTING.md#parallel-requests) or [route between models](USAGE.md#router-file).

## Manage speed and memory

- [Calibrate for this machine](CALIBRATION.md) or [compare measured speeds](BENCHMARKS.md).
- [Set the context size](USAGE.md#context-and-memory), [reuse a prompt](USAGE.md#prompt-caching) or [stream the KV cache to RAM](KV_STREAM.md).
- [Split a model across GPUs](USAGE.md#several-gpus) or [use another machine](RPC.md).
- [Serve Qwen4 with a smaller KV cache](QWEN4-KV-CODEC.md) using a matching codec.
- [Test KVBits with Qwen3-4B](KVBITS.md) using the experimental CPU and CUDA examples.

[Developer guides](dev/README.md) · [Benchmark records](results/README.md)
