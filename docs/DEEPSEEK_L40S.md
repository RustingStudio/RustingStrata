# DeepSeek-V4.1 on 2x L40S + 1 TB RAM

**Not yet measured on L40S.** Nothing on this page comes from an L40S run. The settings follow from the code and
from the synthetic 2-layer test (`tests/deepseek_synthetic.rs`, run on one RTX 3060 listed twice). Measure on the
real host before you trust any number, and add the numbers to docs/BENCHMARKS.md with their conditions.

## Recommended command

```sh
M=/models/DeepSeek-V4.1-Flash.gguf          # the first shard of a split GGUF also works
rustingstrata serve --model $M --gpu --device 0,1 --threads <physical cores> --addr 0.0.0.0:8080
```

For a quick check, run `rustingstrata bench --model $M --gpu --device 0,1 --pp 512,4096 --tg 128` and add
`STRATA_DS_PROF=1` to see the per-token split.

Optional environment, all unset by default:

```sh
STRATA_DS_ROOM_GB=8          # plain weights per GPU before the next one takes over (see below)
STRATA_DS_GPU_FRACTION=0.9   # share of free VRAM for weights + expert cache
STRATA_DS_CHUNK=512          # prefill chunk in tokens
```

## What each knob does

- `--gpu` (`STRATA_DS_GPU=1`): runs the non-expert matrices, the attention and the expert cache on the GPU. Without
  it everything runs on the CPU reference, which is slow.
- `--device 0,1` (`STRATA_DS_DEVICES`): the GPUs to use. When the flag is absent, DeepSeek already uses every CUDA
  device. Pass it to be explicit.
- `--threads N`: the rayon pool. The CPU computes the experts that miss VRAM, and this work is memory-bound. One
  thread per physical core is the default. On a two-socket host, also try one socket's cores with `numactl`.
- `STRATA_DS_ROOM_GB`: how many GB of plain (non-expert) weights GPU 0 takes before layers move on to GPU 1. Each
  layer's matrices stay together on one GPU, and its attention (the f16 key rows and `mla_attn`) runs on that GPU,
  so no data crosses between the cards inside a layer. Without this knob, GPU 0 takes all the plain weights its room
  allows (free VRAM less the expert cache and 768 MB). To balance the two cards, set it to about half of the
  plain-weight total.
- `STRATA_DS_GPU_EXPERTS` (GB) or `STRATA_DS_GPU_FRACTION`: the weight budget (plain weights plus expert cache).
  The absolute value is split between the GPUs in proportion to their free VRAM. The default fraction is 0.8 on a
  card with less than 8 GB free and 0.95 on a larger one. On a 48 GB L40S, lower it if the KV rows or prefill scratch
  run out of memory on a long context.
- `STRATA_DS_CPU_SHARE`: the share of VRAM misses that the CPU computes (0 to 1). Unset, it adapts per layer.
- `STRATA_DS_CHUNK`: prefill tokens per layer-major chunk (default 512). Larger chunks mean fewer weight passes
  and more scratch memory.
- `STRATA_DS_CTX` or `--ctx`: prompt plus reply limit (default: the trained context).
- `STRATA_DS_CPU_ATTN=1`: attention on the CPU with f32 keys. This is for checking only.
- `STRATA_DS_PROF=1`: per-token timings and `gpu-round-trips` (host-device synchronizations per token).

## Notes

- The page cache holds the whole GGUF with 1 TB of RAM, so experts that miss VRAM are read from RAM, not from disk.
- A decode step syncs with the GPU a few times per layer: once for the attention inputs, once for wq_b, attention
  and the output projections chained on the GPU, once for the FFN mix and router, and once for the experts. On the
  synthetic 2-layer model (RTX 3060), `STRATA_DS_PROF=1` reports 11 syncs per decoded token with GPU attention on one
  GPU and 14 with the layers split over two device entries. The real model has many more layers, so the count per
  token grows with the layer count. Each sync also waits for the GPU to finish, so fewer is better on any host.
