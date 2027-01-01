# KVBits implementation and parity checks

Start with the [Qwen3-4B setup](../KVBITS.md#get-the-files). Keep the same shell for the commands below.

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
