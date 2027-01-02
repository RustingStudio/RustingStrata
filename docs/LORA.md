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
- The Qwen-family models take adapters: `qwen3`, `qwen3moe`, `qwen3next`, `qwen35`, `qwen35moe`, `qwen4exp`. So does
  `nemochonk` ([below](#nemochonk)).
  `gemma4`, `glm5-next`, `deepseek41`, `hy_v4_flash`, `kolibri1`, `gigachat4`, `inkling2_loop`, `inkling2` and `raon1`
  do not apply `--lora`: the run warns and goes on without it. To use an adapter with them, merge it into the model
  first with llama.cpp's `llama-export-lora`.

## NemoChonk

`nemochonk` adds the adapter at run time, y = W x + m B (A x), and leaves the weights as they are. It does so at every product
with an adapted matrix, on CUDA, Vulkan, HIP and the CPU, with and without `STRATA_NEMO_FAST=1`, and also for matrices that
stay in host RAM. Vulkan's kernels for long prompts on RDNA 4 copy the weights into another format for every chunk, and there
m B A goes into that copy.

```bash
rustingstrata serve --model NEMOCHONK.gguf --gpu --lora ADAPTER.gguf:1.0
```

- Every dense matrix can be a target: the projections of recurrent and attention blocks, the indexer's, the dense FFN, the router,
  the latent projections, the shared expert and the output head. The routed experts, the token embedding and the
  MTP head cannot.
- A target the model does not have or that is not of its shape, or anything in the file beside A and B (DoRA), stops the load with an
  error. No target is left out.
- Several adapters add up. Strength 0 gives the replies of the model without an adapter.
- The factors stay in VRAM as F32, with the rank rounded up to 64, and the expert cache gets that much less. The load prints the
  size.
- `tools/convert_nemochonk_lora.py ADAPTER_DIR MODEL.gguf OUT.gguf` converts a PEFT adapter, with the checkpoint's names or those of
  transformers, rsLoRA included.

## Adapter format

The format of llama.cpp's `convert_lora_to_gguf.py`: `NAME.lora_a` and `NAME.lora_b` for each target tensor `NAME`,
and an optional `adapter.lora.alpha`. The adapter must be made for the same base model.

```
W' = W + m * B * A      m = scale * alpha / rank, or scale when the adapter has no alpha
```

With the Qwen-family models these lines on stderr mean a target is left out:

```
lora: target NAME not found, skipping
lora: target NAME is RxC, adapter is RxC; skipping
lora: target NAME has N experts, expected 1; skipping
```

The last line is for per-expert tensors other than `blk.N.ffn_down_exps.weight`, which are not supported. One expert
slice for that tensor is applied to every expert.

## Cost and limits

For the Qwen-family models:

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
