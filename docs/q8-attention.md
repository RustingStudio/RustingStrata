# Inkling 2 Q8 attention on CUDA

For long Inkling 2 prompts with a Q8 KV cache, several query heads read the same keys and values. The shared prefill kernel loads a tile into shared memory so those heads can reuse it. During single-token decode, the HD128 kernel specializes the cache stride for the model's 128-element heads.

Both switches default to off. Set either or both to `1` before starting the server:

```sh
export STRATA_DS_ATTN_Q8_SHARED=1
export STRATA_DS_ATTN_Q8_HD128=1
```

| Switch | When it applies |
| --- | --- |
| `STRATA_DS_ATTN_Q8_SHARED` | Full-attention prefill with Q8 keys and values, head dimension 128 and one to four query heads per KV head in equal-sized groups. |
| `STRATA_DS_ATTN_Q8_HD128` | Single-token decode with Q8 keys and values and head dimension 128, including the device-position path used by CUDA graphs. |

`STRATA_DS_ATTN_OLD=1` takes precedence. Other shapes and mixed K/V formats use the existing dispatch. The switches apply to the KV cache independently of the GGUF weight format.

## CUDA test

```sh
STRATA_TEST_BACKENDS=cuda cargo test --release --locked --test inkling2_q8_attention -- --nocapture --test-threads=1
```

The test compares outputs across flag combinations and checks guard regions around the output and scratch buffers. Run it with the CUDA driver and NVRTC available.
