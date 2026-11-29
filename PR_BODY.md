# cuda: optimize Inkling Q8 prefill and HD128 decode

Proposed head `rislanov:perf/inkling-q8-attention` → base `RustingStudio/RustingStrata:main`. Baseline `06b5ba0bf2d30d08175f44cf89a17d62b070d665`.

## Changes

* Set `STRATA_DS_ATTN_Q8_SHARED=1` to enable shared-memory prefill for eligible Inkling full attention with Q8 keys and values, 128 values per head, and up to four query heads per KV head.
* Set `STRATA_DS_ATTN_Q8_HD128=1` to specialize scalar decode for HD128, including device-pointer positions. The legacy override takes priority. Both switches default to off and are read when constructing the CUDA context.
* The Inkling server now enforces zero reasoning effort and disabled tool calls during token selection. This correction applies with either attention switch setting. It preserves the prompt and the requested completion budget.

## Correctness and scope

On the unchanged AC-15 request, the corrected P11 server reused 123,626 prompt tokens, processed 32 new tokens and returned `{"middle":"DV-714-Q"}` in 16 of 512 tokens with normal termination, zero reasoning and zero tool calls. A separate full functional run passed all six short checks, three long-context tool calls and eight recall turns. The corrected release suite reported 426 passed, 0 failed and 11 ignored.

The earlier attention validation on this workstation compared 677,016 finite CUDA output values per configuration. With expert placement held fixed, full-vocabulary comparisons matched bitwise for 204,459,276 short-input logits per configuration and 25,607,424 long-input logits for upstream, patched-off and patched-on. An initial 8 GB run had unequal placement and unequal logits. The matched long comparison used 5 GB. Qwen3 8B passed its separate generic-backend regression. HIPRTC compiled the original and patched kernels for gfx1100 in F16 and Q8 modes. AMD hardware execution was unmeasured.

See [Q8 attention](docs/q8-attention.md) for dispatch priorities, CUDA test commands and measurements. The experimental protocol, frozen inputs and native request records are maintained in the paired `rislanov/strata-for-inkling-mini` laboratory checkout.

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

The paired laboratory experiment is `optimization-lab/experiments/20261128-ac15-fixed-128k`. It retains the protocol, individual request records, placement evidence and restored production profile.

### P00 follow-up

On the original 128K input, two matched bare comparisons with ten resident expert layers put P00 within 2% of U on all three paired medians (+0.35% prefill, +1.67% cold decode, +1.37% cached decode). A diagnostic with eleven resident layers reproduced a severe Nsight slowdown and a profiler-attached prefill timeout. In two bare comparisons, increasing residency from ten to eleven layers improved cached decode by 10.14% and fixed-input decode by 7.91%, with mixed effects on cold requests. The historical outlier's final placement and underlying CUDA delay remain unknown. The original gate still failed. See [the follow-up measurements](docs/q8-attention.md#p00-follow-up-at-128k).
