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

## Measured on an RTX 4070 Ti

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
