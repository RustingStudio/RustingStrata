# LoRA adapters

`--lora` applies a GGUF LoRA adapter when the model loads. The base GGUF is not changed. The main use is abliteration:
an adapter that removes the refusal direction.

## Usage

```bash
rustingstrata generate --model MODEL.gguf --lora ADAPTER.gguf --prompt "..." -n 50
rustingstrata serve --model MODEL.gguf --lora ADAPTER.gguf:0.8 --ctx 32768
```

| Flag | Default | Meaning |
|---|---|---|
| `--lora PATH[:SCALE]` | scale 1.0 | The adapter and its strength. Repeatable; adapters add up. |

- It works on the CPU and the GPU (CUDA, Vulkan, HIP and Metal), in `generate`, `chat`, `serve`, `bench`, `perplexity` and `score`.
  `calibrate` accepts the flag and ignores it.
- Windows paths with a drive letter (`C:\adapters\a.gguf`) work with and without a scale.
- Only the Qwen-family models take adapters: `qwen3`, `qwen3moe`, `qwen3next`, `qwen35`, `qwen35moe`, `qwen4exp`.
  `gemma4`, `glm5-next`, `deepseek41`, `hy_v4_flash`, `kolibri1`, `gigachat4`, `inkling2_loop`, `inkling2` and `raon1`
  do not apply `--lora`: the run warns and goes on without it. To use an adapter with them, merge it into the model
  first with llama.cpp's `llama-export-lora`.

## Adapter format

The format of llama.cpp's `convert_lora_to_gguf.py`: `NAME.lora_a` and `NAME.lora_b` for each target tensor `NAME`,
and an optional `adapter.lora.alpha`. The adapter must be made for the same base model.

```
W' = W + m * B * A      m = scale * alpha / rank, or scale when the adapter has no alpha
```

These lines on stderr mean a target is left out:

```
lora: target NAME not found, skipping
lora: target NAME is RxC, adapter is RxC; skipping
lora: target NAME has N experts, expected 1; skipping
```

The last line is for per-expert tensors other than `blk.N.ffn_down_exps.weight`, which are not supported. One expert
slice for that tensor is applied to every expert.

## Cost and limits

- With `--fast-cpu` an adapter costs almost nothing.
- With `--gpu` on CUDA, Vulkan and HIP an adapter is added at run time and the matrix keeps its quantization. The load
  prints how much VRAM the factors take.
- A target the GPU cannot take as a run-time step is held as an F32 copy instead, which counts toward `--max-ram`. That
  is the case for the hyper-connections, `ple_value`, every target of a file with rotated inputs, every target but
  `output.weight` on Metal, and every target on the CPU without `--fast-cpu`. The load prints the MB and stops with an
  error when they do not fit; on the CPU an adapter for every projection of a dense 27B model takes about 100 GB.
- On CUDA the per-expert `ffn_down_exps` part runs on the GPU, so prefill and decode keep their normal paths. On Vulkan
  and HIP an adapter with that part, and on files with rotated experts any adapter, makes prefill run token by token and
  decode slower. MTP drafts still work.

Which target is applied to the weights and which is held as a copy, down to the tensor names, is in
[internals.md](dev/internals.md#lora).
