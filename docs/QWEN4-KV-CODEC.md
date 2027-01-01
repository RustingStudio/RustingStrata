# Serve Qwen4 with a smaller KV cache

The [Qwen4 UD-Q4_K_M codec](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q4-K-M-codec)
packs older prompt tokens into 2 KiB each during decode. On an RTX 3060 at
256K, the cache went from 5,122.5 MiB to 559 MiB. Across the tested lengths,
next-token accuracy dropped 1.27 percentage points on a small sample.
Read the [measurements and limitations](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q4-K-M-codec/blob/main/benchmark.md)
before choosing it for a workload.

## Start the server

Use a [source build](../README.md#development) with CUDA. Download the
[codec](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q4-K-M-codec/resolve/main/qwen4-35b-a3b-ud-q4-k-m.kvb)
and both original Unsloth GGUF shards
([first](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf),
[second](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/e1bd2361e113c6445bcacb4f1f9c8b99e46a2dda/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf)).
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
- Use one CUDA device, one slot and text requests. Keep F16 KV and
  leave speculative decoding, LoRA, host KV and KV streaming off.
  A different quantization requires its own [matching codec](https://huggingface.co/collections/rusting-studio/specific-codecs-6b380a3299d3dc65db53730f).
