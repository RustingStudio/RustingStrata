# Try KVBits with Qwen3-4B

For Qwen4, see [Serve Qwen4 with a smaller KV cache](QWEN4-KV-CODEC.md).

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
[teardown warning](results/kvbits.md#cuda-graph-diagnostic).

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


[RTX 3060 results and methodology](results/kvbits.md) · [Implementation and parity tests](dev/kvbits.md)
