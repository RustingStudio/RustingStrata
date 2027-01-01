# Try KVBits with Qwen3-4B

These are experimental examples for **one sequence on the original Qwen3-4B**.
Use the CPU example to try a completion or the CUDA example to compare speed,
VRAM and next-token predictions. The regular chat and server commands are
unchanged. You need a source checkout, a Rust toolchain from the
[build instructions](../README.md#development) and the two files below.

The [KVBits codec](https://huggingface.co/lucianbicsi/kvbits-qwen3-4b)
was trained for specific weights. Stick to the original
[Qwen3-4B GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) for comparable
results. Instruct-2507 has different RoPE settings. The examples reject
incompatible dimensions and RoPE bases but cannot detect every fine-tune.
The upstream codec and benchmarks are subject to the
[KVBits license](KVBITS-LICENSE.txt). No weights are bundled.

## Get the files

Run these Bash commands from the repository root on Linux. They download
the tested Q4_K_M weights and folded codec at pinned revisions to an ignored
directory. The SHA-256 checks should both print `OK` before conversion.

```bash
mkdir -p target/kvbits
model=target/kvbits/Qwen3-4B-Q4_K_M.gguf
checkpoint=target/kvbits/kvbits_qwen3-4b_sector1536_r4096_folded.pt
codec=target/kvbits/qwen3-4b.kvb
curl -fL --retry 3 -o "$model" https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf
curl -fL --retry 3 -o "$checkpoint" https://huggingface.co/lucianbicsi/kvbits-qwen3-4b/resolve/e9079d0346cc36db22990ec7cb5aec31fea9d110/kvbits_qwen3-4b_sector1536_r4096_folded.pt
sha256sum -c <<EOF
7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5  $model
9447fac35b192c04014261d25ac951dbc471a3a5ea7b0066284a441cff0f7465  $checkpoint
EOF
```

Convert the trusted checkpoint once. CPU PyTorch is enough even if you
plan to use CUDA. The Rust examples read the converted file directly.
Keep the same shell for the commands below.

```bash
python3 -m venv target/kvbits/venv
source target/kvbits/venv/bin/activate
python3 -m pip install numpy nvidia-ml-py
python3 -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python3 tools/convert_kvbits.py "$checkpoint" "$codec"
```

## Compare on CUDA

Use an NVIDIA GPU with compute capability 8.0 or newer, a working CUDA
driver, NVRTC and cuBLAS. The runner needs NVML on Linux. CUDA device zero
and NVML device zero must be the same physical GPU. Start with a short
comparison. These commands disable CUDA graphs because of an unresolved
[teardown warning](#cuda-graph-diagnostic).

```bash
cargo build --release --locked --example kvbits_cuda
python3 tools/bench_kvbits.py "$model" "$codec" --no-graph \
  --lengths 2048 8192 --modes kvbits keep50 keep25 q4 > target/kvbits/results.jsonl
```

The terminal shows a table while the file receives one JSON object per
run. Compare `decode` in tokens/s, `decode VRAM` in MiB and `matches` out
of 32. F16 is the reference. `kvbits` keeps all history. `keep50` and
`keep25` discard some older rows, so check whether their answers still
work for your task. Prefill initially needs space for the full F16 cache.
Try a shorter prompt if the runner reports insufficient free VRAM.

For a greedy completion on your own UTF-8 text, pass a file containing at
least 32 tokens. Use more than 132 tokens to exercise compression from the
first decode step. The example runs a fixed number of steps and prints
JSON including the predicted text. Omit `--codec` to try the F16 control.

```bash
STRATA_NO_GRAPH=1 STRATA_KV=f16 target/release/examples/kvbits_cuda "$model" \
  --codec "$codec" --prompt-file docs/USAGE.md --length 2048 --decode 32
```

With a file, `--length` takes the first N tokens. Omit it to use the whole
file. Without a file, `--length` builds the repeatable prompt described
below. The default limit is 32,768 tokens including two warmup steps and
all timed decode steps.

## Long prompts on CUDA

`--layerwise` processes the prompt one transformer layer at a time. It
keeps hidden states in host RAM and reuses a single layer's F16 KV buffer
on the GPU. Each layer sees the whole causal prefix. The code accumulator
uses 16 KiB of temporary VRAM per older token during prefill. This path
takes longer to prefill and can use several GiB of host memory.

**Above 32K this is a throughput experiment.** It extrapolates the original
RoPE without scaling. Long-range recall and output quality are unverified.
This example allows up to 262,144 tokens including decode and warmup.
It does not enable long contexts in the server.

```bash
# Use actual source text with enough tokens for all requested prefixes.
git ls-files -z 'src/*.rs' ':!**/tables.rs' | xargs -0 cat > target/kvbits/source.txt
python3 tools/bench_kvbits.py "$model" "$codec" --no-graph --layerwise \
  --prompt-file target/kvbits/source.txt --lengths 8192 65536 \
  --modes kvbits keep25 > target/kvbits/long.jsonl
```

Start at 8K to check your setup. For 128K or 256K total with the default
32 timed steps use `--lengths 131038` or `--lengths 262110`. Each mode runs
a fresh prefill, which can take many minutes. Layer-wise comparisons use
full-history KVBits as the reference and only support `kvbits`, `keep50`
and `keep25`. The earlier 256K chart used a separate offline pass that
saved caches to disk and timed source continuations. These commands
run in memory and use the reference mode's greedy continuation.

In one run of the 65,536-token source prompt on a desktop RTX 3060
with graphs off, full-history KVBits decoded at 24.4 tokens/s. `keep25`
reached 48.1 tokens/s and matched 26 of 32 next-token predictions.
Both used 3,250 MiB during decode because both reserve space for all
codes. Prefill ran at 678 and 675 tokens/s respectively. NVML reported
no other compute processes. This compares two KVBits modes on one
continuation. It says little about long-range recall.

## What to report

If you share results, include the commit (`git rev-parse --short HEAD`),
GPU, VRAM, driver, command, prompt length, prefill and decode rates, peak
and decode VRAM and top-1 matches. Mention any other GPU activity and
whether you used graphs. Include the exact checkpoint link for a model
you would like to try next. Review JSON before sharing it because it
contains token IDs and generated text.

## CPU reference

This check can take several minutes. It prints the completion and cache
counts at the end.

```bash
cargo build --release --locked --example kvbits
prompt="Mara's favorite color is green. $(printf 'The baker opened the shop and sold bread. %.0s' {1..18})Mara's favorite color is"
target/release/examples/kvbits "$model" "$codec" "$prompt" -n 19 --compare-f16
```

The optional comparison keeps another full F16 cache and feeds it the same
generated IDs. It counts top-1 agreement after each decode step. The first
prediction comes from ordinary prefill and is excluded. Look for a nonzero
coded row count. The CPU reference uses a 32,768-token limit.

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

## Memory and scope

The [KVBits method](https://arxiv.org/abs/2612.40502) shares a single packed
2,048-byte code across 36 layers per historical token. The first four and
most recent 128 positions stay in F16. Decode encodes 16 positions ahead,
moving one into compressed attention each step. Each layer reads its own
768-byte slice and merges coded and exact scores in one softmax.

The CPU example reports logical cache bytes. This excludes the 453,446,184-byte
codec file, pending codes, spare capacity and scratch. Initial prefill still
builds the whole F16 cache before compression, so the prompt must fit in RAM.
Use more than 132 tokens and decode at least one step to exercise compression.
This CPU reference uses scalar projections and exists to check correctness.
The default CUDA path uses a full F16 prefill allocation in VRAM, then releases
it after encoding. During decode it uses a 128-row ring plus four fixed rows.
The CUDA kernel loads packed codes asynchronously and uses Tensor Cores
for the query and weighted value products. Each block processes 16 heads,
reusing the decoded values across both products with an online softmax.
A reduction merges these partial results with attention over the F16 rows.
Tensor Core inputs use half precision with float accumulation.
The server and main CLI KV options are unchanged.

## Check against upstream

With the [upstream Python package](https://github.com/hashgrid-labs/kvbits)
and its dependencies installed, generate the optional parity fixture locally.
Use a trusted checkpoint because the upstream loader uses PyTorch pickle.

```bash
python3 tools/kvbits_reference.py "$checkpoint" target/kvbits/qwen3-4b.ref
STRATA_KVB_CODEC="$codec" STRATA_KVB_REFERENCE=target/kvbits/qwen3-4b.ref \
  cargo test --release --lib kvbits -- --include-ignored --nocapture
```

The CUDA test also requires a CUDA device. Filter with `model::kvbits::tests`
for CPU only. This checks packed bytes for three synthetic rows and mixed attention on
layers 0 and 35. The second layer's slice wraps around the end of the code.
The tests for packing and window transitions run without model files.
The CUDA test also checks the attention votes across a prefill chunk
boundary. For the Tensor Core path it requires a maximum absolute error
below 0.002 and a relative L2 error below 0.001 against the upstream
attention fixture. On the RTX 3060, the worst errors across the two
layers were 0.00142 absolute and 0.000251 relative (rounded up).

For a model-level check of regular and layer-wise prefill on the same
continuation, run the following in the same shell as the setup commands.

```bash
STRATA_NO_GRAPH=1 STRATA_MODEL="$model" STRATA_KVB_CODEC="$codec" \
  cargo test --release --locked --test kvbits -- --ignored --nocapture
```
