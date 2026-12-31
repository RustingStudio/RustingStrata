# A100, A30, L40S and H100 results

Four data-center NVIDIA cards (A100-SXM4-80GB, A30, L40S, H100 NVL / H100 80GB
HBM3) on one Slurm cluster, one GPU per job: Rocky Linux 8.10, driver
615.71.09 (Vulkan 1.4.351), NVRTC 13.0, Rust 1.99.1. A job runs on whichever
node has the GPU type free, so the host CPU can differ between jobs; numbers are
comparable within one job only. The benchmark campaign journals behind these
rows live in git history.

## Test suite

`STRATA_MODEL=$M cargo test --release --no-fail-fast -- --nocapture`: 185
passed, 0 failed, 5 ignored on each of the four cards, both backends open in
every run. The only skips are `no glslc` (`spirv_is_fresh`) and
`STRATA_TEST_BACKENDS does not select cuda`.

## Vulkan parallel tests can hang in vkDestroyDevice on this driver

With driver 615.71.09, a default-parallel `cargo test --release` run on the
A30 and A100 intermittently stops in `tests/kernels.rs`: a test thread that
destroys its device in `vkDestroyDevice` waits on a driver thread that spins in
its thread-local destructor and never exits, and the next tests block on the
loader mutex in `vkCreateInstance`. Hang rate was 2-3 of 15 `kernels` runs per
card; every run that finished passed, so results are unaffected.

Workaround — no hang in 30 runs:

```bash
cargo test --release -- --test-threads=1
```

## DeepSeek-V4.1-Flash-1017 IQ2_XXS

248.8 GB of shards plus the Engram sidecar on A100-SXM4-80GB and H100 NVL,
`STRATA_DS_GPU_EXPERTS=<GB>` expert budget, one 30-token prompt, 33 decode
steps. End-to-end decode per token = (mean wall of `-n 128` - mean wall of
`-n 1`) / 33, after a warm-up run fills the page cache (cold runs are
storage-bound: seconds to a minute per token until the experts are cached).

| Card | Budget | End-to-end decode | VRAM hit rate |
| --- | --- | ---: | ---: |
| A100 | 9 GB | 4.6 tok/s | 23 % |
| A100 | 60 GB | 6.6 tok/s | 84 % |
| H100 NVL | 9 GB | 4.5 tok/s | 23 % |
| H100 NVL | 60 GB | 8.9 tok/s | 84 % |

Caveats: one raw prompt and 33 tokens — nothing about long prompts or replies.
At the 9 GB budget the host matters (layer time 152 ms/token with 32 CPUs vs
228 ms with 16 on the H100 NVL node; 97 vs 104 ms at 60 GB). `check` reports
the model as CPU-reference-only; `generate` does use the card. Peak RSS was
34-36 GiB in the 128-token runs.