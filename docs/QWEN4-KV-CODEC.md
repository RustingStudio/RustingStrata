# Serve Qwen4 with a smaller KV cache

Pick the codec for the exact Unsloth GGUF you have. Each model page links
both shards, the codec file, checksums and measurements.

| Qwen4-35B-A3B weights | Codec |
|---|---|
| UD-Q4_K_M | [qwen4-35b-a3b-ud-q4-k-m.kvb](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q4-K-M-codec) |
| UD-Q5_K_M | [qwen4-35b-a3b-ud-q5-k-m.kvb](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q5-K-M-codec) |

## Start the server

Use a [source build](../README.md#development). For AMD, pass
`--backend vulkan`. This path is experimental and needs testing on AMD hardware.
For NVIDIA, use `--backend cuda`. The example uses Q4. For Q5, change
`Q4` to `Q5` and `q4` to `q5` in the filenames.

If you already have this exact model, you only need the codec.
Keep both shards together and pass the first one to `--model`.

```bash
rustingstrata serve \
  --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --kv-codec qwen4-35b-a3b-ud-q4-k-m.kvb \
  --ctx 8192 --alias qwen4
```

Open [the chat page](http://127.0.0.1:8080) or use the
[server API](USAGE.md#server-api). Send a few pages of text. The server
logs the number of packed historical tokens and the cache size when
decode starts. Remove `--kv-codec` to return to regular serving.

## When it helps

- The full prompt must fit in F16 during prefill. The server processes
  the whole conversation on each turn. Repeated turns lose prefix reuse.
- The first four and last 128 prompt tokens stay in F16. Shorter prompts
  stay entirely in F16. New reply tokens use F16 and the cache grows
  as the answer gets longer.
- Small prompts can take more space because of the decoder weights.
  The measured memory savings apply to the KV cache during decode.
  Total VRAM also includes model weights, expert storage and recurrent state.
- Use one CUDA or Vulkan device, one slot and text requests. Keep F16 KV and
  leave speculative decoding, LoRA and KV streaming off. Only CUDA supports
  placing some prefill layers in system RAM with `--kv-host`.
  A different quantization requires its own [matching codec](https://huggingface.co/collections/rusting-studio/specific-codecs-6b380a3299d3dc65db53730f).

## Trade some of the freed memory for faster decode

For long replies on a GPU that only fits part of the model, try setting
`STRATA_CODEC_EXPERTS=1` before starting the server. Use a fixed chunk size
such as `--chunk 4096`. Look for the change in GPU expert slots in the log.

With a resizable contiguous expert cache, the server can put up to three
quarters of the freed space toward keeping more experts on the GPU. It
restores the original budget after the reply. Moving weights adds time
before and after generation. Leave this off for short replies or if
your priority is keeping VRAM free.

The [Q4 benchmark](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q4-K-M-codec/blob/main/benchmark.md)
lists prefill, packing, decode and next-token accuracy separately.
