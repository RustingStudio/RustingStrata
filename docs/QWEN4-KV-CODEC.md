# Serve Qwen4 with a smaller KV cache

Pick the codec for the exact Unsloth GGUF you have. Each model page links
both shards, the codec file, checksums and measurements.

| Qwen4-35B-A3B weights | Codec |
|---|---|
| UD-Q4_K_M | [qwen4-35b-a3b-ud-q4-k-m.kvb](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q4-K-M-codec) |
| UD-Q5_K_M | [qwen4-35b-a3b-ud-q5-k-m.kvb](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q5-K-M-codec) |
| UD-Q6_K | [qwen4-35b-a3b-ud-q6-k.kvb](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q6-K-codec) |

## Start the server

Download [RustingStrata v1.9.7](https://github.com/RustingStudio/RustingStrata/releases/tag/v1.9.7) or newer.
On Linux, run `chmod +x rustingstrata-linux-x86_64` and use `./rustingstrata-linux-x86_64`
in place of `rustingstrata` below. On Windows, use `.\rustingstrata-windows-x86_64.exe`.

For AMD, pass
`--backend vulkan`. This path is experimental and needs testing on AMD hardware.
For NVIDIA, use `--backend cuda`. The example uses Q4. For Q5 or Q6, use the
first GGUF shard and matching codec from the table above. Q6 uses
`UD-Q6_K` in the shard name and `ud-q6-k` in the codec name.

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

## Split a model across local GPUs

With v1.9.7 or newer, add `--device 0,1` to split the model between two
GPUs on the same backend. By default RustingStrata uses their free VRAM
to choose the layer split. To give each GPU half the layers, run

```bash
rustingstrata serve --backend cuda --device 0,1 --split 50,50 \
  --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --kv-codec qwen4-35b-a3b-ud-q4-k-m.kvb --ctx 32768 --parallel 1
```

For Vulkan use `--backend vulkan`. This experimental path uses the same
codec on every device. Keep both shards together on the host. The server
moves partial projections through host RAM during packing. Each GPU with
attention layers keeps the shared 128-byte code per older token, its own
decoder weights and any 384-byte bands its layers need. A band spanning
a split lives on both GPUs. The server reports the combined allocation.
Allow extra space on each GPU for packing. Expert cache expansion with
`STRATA_CODEC_EXPERTS` currently applies only to single-device runs.

The split was tested using two logical stages on one NVIDIA GPU.
Performance and compatibility across physical GPUs still need testing.
Remote RPC workers and mixed backends are unsupported for this codec.

## Choose a prefill cache

The GGUF name describes model weights. The `--kv` flag independently selects
the cache used while reading the prompt. With `--kv-codec` the default is Q8.

| Prefill cache | Bytes per prompt token across ten attention layers |
|---|---:|
| `--kv q8` (default) | 10,880 |
| `--kv q4` | 5,760 |
| `--kv f16` | 20,480 |

After prefill the encoder reads those buffers directly in tiles of up to
1,024 positions. Q8 and Q4 never expand into a full F16 cache. The encoder
packs older positions into 2,048 bytes each. It copies the first four and
last 128 positions into F16 for decode. This preserves the precision of
the prefill cache, including any quantization error. Reply tokens use F16.
Prompts of 132 tokens or fewer use the selected cache without packing.

## When it helps

- Allow space for the selected prefill cache and packing workspace. The
  server processes the whole conversation on each turn without prefix reuse.
- Q4 prefill uses the least memory. Check accuracy on your own prompts,
  especially with codecs calibrated on F16 rows.
- Small prompts can take more space because of the decoder weights.
  The measured memory savings apply to the KV cache during decode.
  Total VRAM also includes model weights, expert storage and recurrent state.
- Use local CUDA or Vulkan devices, one slot and text requests. Leave
  speculative decoding, LoRA and KV streaming off. Only CUDA supports
  placing some prefill layers in system RAM with `--kv-host`.
  A different quantization requires its own [matching codec](https://huggingface.co/collections/rusting-studio/specific-codecs-6b380a3299d3dc65db53730f).

## Trade some of the freed memory for faster decode

For long replies on a single GPU that only fits part of the model, try setting
`STRATA_CODEC_EXPERTS=1` before starting the server. Use a fixed chunk size
such as `--chunk 4096`. Look for the change in GPU expert slots in the log.

With a resizable contiguous expert cache, the server can put up to three
quarters of the freed space toward keeping more experts on the GPU. It
restores the original budget after the reply. Moving weights adds time
before and after generation. Leave this off for short replies or if
your priority is keeping VRAM free.

The [Q4 benchmark](https://huggingface.co/rusting-studio/Qwen4-35B-A3B-UD-Q4-K-M-codec/blob/main/benchmark.md)
lists prefill, packing, decode and next-token accuracy separately.
