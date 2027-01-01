# Qwen3-4B KVBits measurements

Follow the [setup guide](../KVBITS.md#get-the-files) first. Use the same shell for these commands.

## Benchmark details

To include both sides of the 132-token window, repeat 8K and compare
longer prompts with CUDA graphs enabled, run the following command.

```bash
python3 tools/bench_kvbits.py "$model" "$codec" \
  --lengths 64 128 148 2048 4096 8192 8192 16384 32704 \
  --modes kvbits keep50 keep25 q4 > target/kvbits/sweep.jsonl
```

`keep50` and `keep25` pass `--keep-percent 50` and `--keep-percent 25`
to the CUDA example. During prefill the last eight queries score the older
prompt keys. Each head normalizes over those keys. The runner sums these
probabilities across heads, layers and queries, then retains the highest
scoring rows in their original order with their original RoPE positions.
The four initial positions, the 128 recent positions and all new decode
tokens survive this selection. Dropped information may matter to later
queries. Both modes still reserve the full compressed buffer capacity.

Each line contains one fresh process and one sequence. The runner clears
inherited `STRATA_*` overrides, selects the requested KV type and sets
`STRATA_FIXED_EXPERTS=1`. Its built-in prompt cycles through the tokenized usage guide
and ends in a fixed completion request. The reference generates the continuation and
the other modes replay the same IDs. Pass `--no-graph` to disable CUDA graphs in every mode.
The reported text concatenates predictions
at those positions. Only the reference generates freely.

- `pp` counts prompt tokens per second through the first logits and cache
  compaction, excluding model and codec loading. Prefill batches up to 512 tokens.
- `tg` counts decode steps per second after two warmup steps. Each step reads
  back full logits. The default 32 steps cover two 16-row encoder flushes for
  prompts at or above 132 tokens.
- `matches` counts top-1 matches to the reference after those timed steps. It measures agreement
  on one short continuation per prompt length.
- `peak_mib` is the highest sampled process VRAM over the run.
  `decode_mib` is the median sampled during the middle of decode.
  NVML samples every 10 ms and can miss brief peaks.
- `before` and `after` count device buffer bytes for KV storage, including
  any codec weights and explicit codec scratch. The context allocation
  rounds the prompt plus decode and warmup to a multiple of 16.

## RTX 3060 measurements

Qwen3-4B Q4_K_M on a 12 GiB RTX 3060 with CUDA graphs, driver 620.85.02
and NVRTC 13.5. The GPU also drove the desktop. Graphics load varied
during the sweep, so small differences are inconclusive. VRAM covers the benchmark
process alone. Rates average two runs at 2K and 4K and three at 8K.
One 4K repeat with 25% retention had another compute process and is
excluded. All other lengths use single runs. Peak VRAM is the largest
sample across included runs. The percentages refer to older prompt rows kept.

| Prompt | KV | Prefill tok/s | Decode tok/s | Decode MiB | Peak MiB | Top-1 matches / 32 |
|---:|---|---:|---:|---:|---:|---:|
| 64 | F16 | 1053 | 99.5 | 2568 | 2568 | 32 |
| 64 | KVBits | 1519 | 70.6 | 3028 | 3038 | 31 |
| 64 | Q4 | 1514 | 93.0 | 2568 | 2568 | 27 |
| 2,048 | F16 | 1732 | 73.8 | 2888 | 2888 | 32 |
| 2,048 | KVBits | 1803 | 58.0 | 3096 | 3386 | 29 |
| 2,048 | Q4 | 1732 | 66.4 | 2696 | 2696 | 28 |
| 2,048 | KVBits 50% | 1687 | 56.4 | 3096 | 3386 | 29 |
| 2,048 | KVBits 25% | 1586 | 55.5 | 3096 | 3386 | 28 |
| 4,096 | F16 | 1638 | 63.5 | 3176 | 3176 | 32 |
| 4,096 | KVBits | 1510 | 47.3 | 3096 | 3674 | 32 |
| 4,096 | Q4 | 1570 | 61.5 | 2760 | 2760 | 29 |
| 4,096 | KVBits 50% | 1592 | 53.2 | 3096 | 3674 | 31 |
| 4,096 | KVBits 25% | 1641 | 54.9 | 3096 | 3674 | 30 |
| 8,192 | F16 | 1506 | 57.5 | 3752 | 3752 | 32 |
| 8,192 | KVBits | 1481 | 48.4 | 3096 | 4250 | 29 |
| 8,192 | Q4 | 1525 | 59.8 | 2920 | 2920 | 26 |
| 8,192 | KVBits 50% | 1544 | 54.8 | 3096 | 4250 | 29 |
| 8,192 | KVBits 25% | 1553 | 57.1 | 3096 | 4250 | 29 |
| 16,384 | F16 | 1291 | 46.2 | 4904 | 4904 | 32 |
| 16,384 | KVBits | 1229 | 36.3 | 3128 | 5434 | 27 |
| 16,384 | Q4 | 1159 | 46.0 | 3272 | 3272 | 29 |
| 16,384 | KVBits 50% | 1202 | 47.9 | 3128 | 5434 | 28 |
| 16,384 | KVBits 25% | 1192 | 51.0 | 3128 | 5434 | 28 |
| 32,704 | F16 | 870 | 31.8 | 7208 | 7208 | 32 |
| 32,704 | KVBits | 925 | 31.4 | 3160 | 7760 | 30 |
| 32,704 | Q4 | 877 | 37.7 | 3912 | 3912 | 29 |
| 32,704 | KVBits 50% | 932 | 40.9 | 3160 | 7760 | 30 |
| 32,704 | KVBits 25% | 948 | 50.7 | 3160 | 7760 | 31 |

In the paired 8K repeat, the original separate score and value passes
reached 13.5 decode tokens/s. The fused kernel with full history reached
49.3 tokens/s on the same IDs. Both used 3,096 MiB during decode. F16
reached 56.7 tokens/s in that repeat. Prompt pruning only showed a clear
decode advantage at longer lengths. Agreement on these continuations
does not measure recall of arbitrary early prompt details.

The measured release build used the repository's native target CPU with
`CARGO_PROFILE_RELEASE_LTO=false`, `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`
and `CARGO_PROFILE_RELEASE_DEBUG=0`. The sweep command above includes both
sides of the window transition and repeats the 8K case.

### Longer continuation

A second comparison used `--lengths 30720 --decode 512 --modes keep25`
on the same desktop GPU. The timed phases exclude model loading and
two warmup steps. NVML detected no other compute processes.

| KV | Prefill s | Decode s | Combined s | Decode tok/s | Decode MiB | Peak MiB | Top-1 matches / 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| F16 | 30.12 | 14.64 | 44.75 | 34.98 | 7016 | 7016 | 512 |
| KVBits 25% | 30.61 | 10.13 | 40.74 | 50.56 | 3160 | 7550 | 494 |

The 512 decode steps saved 4.51 seconds and compaction plus prefill
took 0.50 seconds longer. This is one paired run with prompt pruning.

### CUDA graph diagnostic

During development, Compute Sanitizer reported 324 potential use-after-free errors at teardown
on a 134-token test with three decode steps. The F16 control and KVBits both
showed this warning on graph launches, even after explicitly synchronizing
before dropping weights. The cause remains unresolved. The same KVBits test
with `STRATA_NO_GRAPH=1` reported zero errors. The fused kernel also passed
a graph-disabled memcheck with 148 prompt tokens, 50% retention and three
decode steps.
