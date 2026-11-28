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
