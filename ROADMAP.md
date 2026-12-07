# Roadmap

Everything here is planned. New architectures and new models come first: when a new model comes out, it is supported
before work returns to this list.

Ideas from users are welcome. Open an issue, or comment on one, to suggest an item or to move one up.

Every change keeps single-user greedy output unchanged by default. It must match llama.cpp in `tools/parity.py`
before it ships.

## Serving

- Serving many users with MoE models on a machine with a lot of RAM and little VRAM. Continuous batching reads the
  experts of a step once for all requests. Single-request speed must not drop.
- Automatic shared prefix caching. Requests that start with the same tokens (a system prompt, a tool list, a long
  document) reuse one KV prefix.
- Tensor parallelism: split one model across GPUs by tensor, not only by layer.
- Multi-node serving: run one model across more than one machine.

## Performance

- Faster prefill on a small card with the experts in RAM. Prefill is the slowest part on low-end hardware.
- Inkling 2: faster prefill and decode, and less VRAM.
- Vulkan as fast as CUDA on the same card, for every supported model. Today Vulkan is clearly slower.
- Faster cold start from disk when a model is larger than both VRAM and RAM.

## Backends

- Apple Silicon: a Metal backend for M-series Macs with unified memory.

## Features

- Better MCP support in the chat page and the server.
- Embedding and rerank pipelines with OpenAI-compatible endpoints.
- More modalities beyond the current image input.

## Model formats

- Load Hugging Face Safetensors directly. Today the main models load only from GGUF.
- Load the common quantized formats: FP8, AWQ, GPTQ and EXL2.
