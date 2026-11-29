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

## Historical measurement before the AC-15 fix

On Windows 11 with NVRTC 13.1, Inkling 2 Mini UD-Q4_K_M, Q8 K/V, a 256-token
prefill chunk and 14 CPU threads, each fresh server processed 130,944 prompt
tokens and generated 128 tokens. A second request reused the entire prompt.
The table gives median tokens/s over three prompts with rotated run order.

| Build | Cold prefill | Cold decode | Exact-cache decode |
| --- | ---: | ---: | ---: |
| Upstream `06b5ba0` | 104.30 | 14.75 | 14.79 |
| Patched, both switches off | 104.28 | 14.73 | 14.78 |
| Patched, both switches on | 144.15 | 21.81 | 21.97 |

The ordinary server used adaptive expert placement. Its generated text varied,
including between the two controls. With a fixed 5 GB expert budget, fixed CPU
share and the same teacher-forced tokens, upstream and the patched build with both switches off or on
produced identical bits for 128 × 200,058 raw logits.
HIPRTC compiled the F16 and Q8 sources for gfx1100. Hardware execution was
tested on the NVIDIA workstation.

Both tested ordinary builds passed all six short functional checks, three
long-context tool calls and eight recall turns. Both failed the registered
changed-record response format after correctly reusing 123,626 cached tokens
and processing 32 new tokens. Upstream returned a different JSON shape. With
both switches enabled, generation reached 512 tokens without a visible answer.

## Response channels

The figures above were measured before commit `30b5925`. That commit enforces
the resolved reasoning effort and tool choice during token selection. Previously
Inkling encoded zero effort in the prompt but could still open a reasoning
block and spend the entire completion budget there.

On the same changed-record request with both attention switches enabled,
the corrected server reused all 123,626 cached prompt tokens, processed 32
new tokens and returned `{"middle":"DV-714-Q"}` in 16 of the allowed 512
completion tokens. It stopped normally with an empty reasoning channel and
zero tool calls. The original binary also returned the right JSON on a
separate replay, but spent 303 tokens and emitted 1,140 reasoning characters.
A fresh full AC-15 run produced the same request history and the same answer.
All six short checks, three long-context tool calls and eight recall turns
passed. The earlier throughput measurements apply to the earlier revision.

## 128K throughput after the AC-15 fix

Tested fork revision `23cb33fcade7e84a4570b58ea10e265c74d8be50` against upstream `06b5ba0bf2d30d08175f44cf89a17d62b070d665` on Windows 11, RTX 4070 Ti 12 GB, Inkling 2 Mini UD-Q4_K_M, Q8 KV, 256-token prefill chunks and 14 CPU threads. Nine fresh server sessions rotated through three prompts. All 18 timed requests completed 130,944 input plus 128 output tokens. Cold reuse was zero and exact-cache reuse was 130,944. P00 and P11 used the same fixed executable, with both switches off and on respectively. Rates are median tokens/s.

| Build | Cold prefill | Cold decode | Exact-cache decode |
|---|---:|---:|---:|
| U | 94.13 | 13.62 | 13.65 |
| P00 | 93.58 | 12.72 | 14.24 |
| P11 | 131.04 | 19.82 | 19.90 |

| Paired median | Cold prefill | Cold decode | Exact-cache decode |
|---|---:|---:|---:|
| P00/U | -0.52% | -7.61% | +4.33% |
| P11/U | +39.31% | +45.52% | +45.80% |
| P11/P00 | +40.03% | +54.81% | +39.75% |

The P11 benefit passed the registered threshold against both controls in all three blocks. The patched-off control failed its no-regression gate: in block 3 P00 fell 60.45% on cold prefill, 9.52% on cold decode and 9.57% on cached decode versus U. Its prefill resumed after a temporary stall and completed with the correct counts. All nine original sessions were retained. Block 1 P00 cold decode also fell 7.61%. The last P00 Nsight capture contained about 50.7 million CUDA synchronization records and no kernel events. Its final physical layer mask could not be verified. Profiler overhead and the cause of the stall remain unquantified. Adaptive expert residency differed between arms. These are end-to-end gains on this workstation. The complete performance gate failed.

| Block | Build | Cold prefill | Cold decode | Exact-cache decode |
|---:|---|---:|---:|---:|
| 1 | U | 94.06 | 13.61 | 13.63 |
| 1 | P00 | 93.58 | 12.58 | 14.25 |
| 1 | P11 | 131.04 | 19.85 | 19.80 |
| 2 | U | 94.13 | 13.62 | 13.65 |
| 2 | P00 | 98.23 | 13.64 | 14.24 |
| 2 | P11 | 130.96 | 19.82 | 19.90 |
| 3 | U | 99.02 | 14.06 | 14.08 |
| 3 | P00 | 39.16 | 12.72 | 12.74 |
| 3 | P11 | 138.74 | 19.69 | 21.04 |

### P00 follow-up at 128K

Twelve release-binary sessions used the original block 3 fixture (130944 input tokens and 128 generated), with two reversed-order comparisons and checks of actual expert placement after KV growth. P00 versus U with ten resident expert layers and no profiler measured +0.35% prefill, +1.67% cold decode and +1.37% exact-cache decode. With nine layers under Nsight the differences were +0.07%, +0.43% and +1.39%. The original adaptive OFF gate remains failed.

A separate P00 diagnostic reserved the full KV cache before placing the experts. With eleven layers, Nsight reduced prefill, cold decode and cached decode by 28.92%, 10.00% and 6.05% in the completed pair. The second attached process timed out after 1202 seconds without progress at input token 102656. Its bare counterpart finished prefill in 1547 seconds. Across two bare pairs, eleven versus ten layers improved cached decode by 10.14% and decode on the same 127 forced input IDs by 7.91% (paired medians). Prefill and cold decode changed sign between repeats. In the original slowest session the final physical mask is unknown. Its trace contained 50.2 million consecutive synchronization records for one CUDA event and lacked kernel records needed to identify the delay. These controls did not establish a fork-specific defect. The lab evidence is in `optimization-lab/experiments/20261128-p00-causal-128k/DECISION.md`.
