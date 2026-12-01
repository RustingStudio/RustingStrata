# Inkling 2 Q8 attention on CUDA

Two opt-in CUDA paths target Inkling 2 attention with 128 values per head and
Q8 for both K and V. The switches apply to the KV cache, independently of the
GGUF weight format. Set them before starting the process. Each CUDA context
reads the switches once. Only the value `1` enables a switch.

| Switch | Eligible operation | Kernel |
| --- | --- | --- |
| `STRATA_DS_ATTN_Q8_SHARED` | Full-attention prefill, query heads evenly grouped over KV heads, one to four query heads per group | `ink_attn_prefill_sh_128` stages a key/value tile in shared memory |
| `STRATA_DS_ATTN_Q8_HD128` | Scalar Q8 decode, including the device-position variant used with graphs | `ink_attn_q8_hd128` specializes the head stride and keeps the scale computed from the runtime head dimension |

The existing dispatch priorities still apply:

| Operation | First applicable selection |
| --- | --- |
| HD128 prefill | F16 key-parallel when fast kernels or KP4 are enabled and OLD is off (KP4 selects the four-query variant). OLD selects the legacy HD128 prefill. Eligible full attention selects shared prefill for F16 or opted-in Q8. Otherwise use the existing grouped kernel. |
| Decode | Eligible Q8 with HD128 enabled and OLD off selects specialized scalar decode. Eligible F16 with fast kernels enabled and OLD off selects the existing fast kernel. Eligible fast Q4 uses the upstream Q4 kernel. Other cases use the upstream selector. |

The shared F16 prefill at other supported head dimensions keeps its existing
dispatch. Mixed K/V formats use the original dispatch. Models routed through
the generic GPU attention backend use its own prefill and decode paths.

Run the CUDA checks on a machine with the CUDA driver and NVRTC available:

```powershell
$env:STRATA_TEST_BACKENDS = 'cuda'
cargo test --release --locked --test inkling2_q8_attention -- --nocapture --test-threads=1
cargo test --release --locked --test kernels ink_ -- --nocapture --test-threads=1
cargo test --release --locked --test inkling2_prefill -- --nocapture --test-threads=1
cargo test --release --locked --test kv_q8 q8_kv_attention_matches_f16 -- --exact --nocapture --test-threads=1
```

For a paired check, use the same packed inputs, device, compiler and driver.
Compare the original baseline, the patched binary with both switches off, and
the enabled paths in fresh processes. A successful Rust build alone covers
neither runtime kernel compilation nor numerical equivalence.

## Qualification on upstream 1.4.5

Runtime `8b3cadb40e86afd344e5de8c852940f3857bbcc1` includes upstream `a6329c4c3784f5f4c924e89357492e3bcbd63ced`. Both flags default to off. In PowerShell, set them before starting the server:

```powershell
$env:STRATA_DS_ATTN_Q8_SHARED = '1'
$env:STRATA_DS_ATTN_Q8_HD128 = '1'
```

The runtime includes upstream #137's quantized row addressing and #138's expert pool. On top of #137, the opt-in HD128 specialization increased throughput of decode attention plus merge by 53.97% at 131072 keys (five positive paired comparisons). All 144 outputs across 16 shapes, three seeds and three configurations passed the equality and guard checks. This is a kernel-level measurement.

On the ordinary adaptive server, the clean upstream and candidate produced the same responses across 22 calls each. Both exhausted 512 tokens on the changed-record request with empty visible content. The two processes had identical sets of 919 resident expert pairs before the request and again after it. The separate response-channel fix is outside this patch. On Qwen3 8B all full-vocabulary logits matched. With flags off/on the median cold decode changes versus upstream were +0.12%/+0.19%; all nine sessions qualified and the worst paired change in decode was −0.34%.

[AC-08 workflow](https://github.com/rislanov/strata-for-inkling-mini/blob/main/optimization-lab/experiments/20261201-pr1-upstream-integration/AC08.md) · [Qwen and coverage](https://github.com/rislanov/strata-for-inkling-mini/blob/main/optimization-lab/experiments/20261201-pr1-upstream-integration/QWEN.md) · [Historical qualification on the previous base](https://github.com/rislanov/strata-for-inkling-mini/blob/d95fc54/optimization-lab/experiments/20261129-pr1-upstream-readiness/ACCEPTANCE.md)

## Filled 128K throughput

Nine bare server processes completed eighteen requests at 130944 input and 128 output tokens. U is upstream, P0 is the candidate with both switches disabled, P1 enables both. Three blocks paired the same prompt and output in each comparison. Each process used one RTX 4070 Ti, one slot, Q8 K/V, 14 CPU threads, prefill chunk 256, a fixed 5 GB expert budget, and expert slabs on layers 6–11. We report the median of the three paired throughput changes.

| Comparison | Cold prefill | Cold decode | Exact-cache decode |
|---|---:|---:|---:|
| P1/U | +29.96% | +5.55% | +5.11% |
| P1/P0 | +29.88% | +5.57% | +5.34% |
| P0/U | +0.04% | −0.02% | −0.21% |

All individual P1 comparisons were positive. The lowest P1/U cached decode improvement was 4.44%; the registered 5% threshold applies to the median. [Absolute rates and all pairs](https://github.com/rislanov/strata-for-inkling-mini/blob/main/optimization-lab/experiments/20261201-pr1-upstream-integration/BENCHMARK.md)
