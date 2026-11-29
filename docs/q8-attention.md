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
| Decode | Eligible Q8 with HD128 enabled and OLD off selects specialized scalar decode. Eligible F16 with fast kernels enabled and OLD off selects the existing fast kernel. Otherwise use the original scalar kernel. |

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

## Scope and overlap with upstream work

Both switches default to off. To enable both in PowerShell before starting the server:

```powershell
$env:STRATA_DS_ATTN_Q8_SHARED = '1'
$env:STRATA_DS_ATTN_Q8_HD128 = '1'
```

[Upstream PR #137](https://github.com/RustingStudio/RustingStrata/pull/137) changes quantized addressing in decode. We tested the additional HD128 specialization on a temporary merge of that PR with upstream main. Across five alternating pairs at 131072 positions, the median throughput gain for attention plus merge was 53.92%. All 48 shape/seed comparisons were bitwise exact. This measures an isolated CUDA operation. The performance branch contains neither the unmerged commits from #137 nor changes to response-channel policy.

The earlier combined branch failed its adaptive 128K OFF gate. Historical P11 gains and the AC-15 channel fix used a different runtime. [Historical benchmark](https://github.com/rislanov/strata-for-inkling-mini/blob/ad5a6ea/optimization-lab/experiments/20261128-ac15-fixed-128k/DECISION.md) · [Profiler and expert-placement controls](https://github.com/rislanov/strata-for-inkling-mini/blob/ad5a6ea/optimization-lab/experiments/20261128-p00-causal-128k/DECISION.md) · [Separate channel fix](https://github.com/rislanov/RustingStrata/tree/fix/inkling-response-channels)

## Filled 128K benchmark

On Windows with one RTX 4070 Ti, Inkling-2-Mini-UD-Q4_K_M.gguf, Q8 K/V, ctx 131072, one slot, 14 CPU threads and chunk 256, nine unprofiled processes completed three balanced blocks. All 18 requests qualified (130944 input + 128 generated, cold then exact-cache repeat). Expert capacity was fixed at 5 GB, CPU share zero, physical full expert layers 6–11 in every arm. Model SHA-256 `78fcedcf93c5d1bfe83e225513b71392bb52259be0eaa5f8899c856a2e5834ae`.

| Paired median throughput change | Cold prefill | Cold decode | Cached decode |
|---|---:|---:|---:|
| Both flags on / upstream | +28.32% | +14.92% | +15.62% |
| Both flags on / both off | +31.76% | +18.27% | +16.36% |
| Both off / upstream | −0.07% | −0.10% | −0.56% |

[Absolute throughput by process, placement and acceptance thresholds](https://github.com/rislanov/strata-for-inkling-mini/blob/main/optimization-lab/experiments/20261129-pr1-upstream-readiness/BENCHMARK.md) · [Build, driver, hashes and fixtures](https://github.com/rislanov/strata-for-inkling-mini/blob/main/optimization-lab/experiments/20261129-pr1-upstream-readiness/manifest.json)

The short Qwen3 8B decode control exceeded its 5% single-pair slowdown limit in one block (5.60% with both flags off and on). Its full-vocabulary logits and generic CUDA trace matched. See the linked benchmark for all three blocks.

At final upstream verification, #137 had merged and upstream main had advanced to `faaf260e607e9def052d17c5c189d3ac46e77e27`. A trial merge found conflicts in both CUDA files. This qualification applies to the pinned base only. [Target delta and required retests](https://github.com/rislanov/strata-for-inkling-mini/blob/main/optimization-lab/experiments/20261129-pr1-upstream-readiness/TARGET-DELTA.md)

## Ordinary API and review status

On the historical changed-record request, both releases consumed the same history (123626 cached + 32 new input tokens) with the original 512-token limit. Upstream returned the exact visible JSON `{"middle":"DV-714-Q"}` and stopped at 394 tokens. The enabled candidate exhausted all 512, returned empty visible content and emitted no tool call. Both had full expert layers 6–15 and two partial entries. Ordinary qualification failed. This result and the Qwen decode floor block submission. The reproducible 128K throughput and raw-logit results above use the separately controlled placement profile.
