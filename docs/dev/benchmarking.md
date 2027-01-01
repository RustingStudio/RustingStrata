# Benchmarking

What `rustingstrata bench` measures, how to match it against another engine, and the sweeps behind
the numbers in the guides. Method rules for the published tables are in
[BENCHMARKS.md](../BENCHMARKS.md); the raw runs are in [results/](../results/).

## What to match when comparing with another engine

`bench` reports prefill at each `--pp` depth and decode after the prompt, mean of `--reps` with
min-max. To compare like for like:

- Same GGUF file and the same context. Quantization differs between engines, so a bf16 run against a
  Q4_K_M run is not a comparison; say which file each engine ran.
- Greedy, temperature 0, and the same prompt. A single prompt and a few dozen tokens measure nothing
  about long context; state the prompt length and the token count next to the number.
- One process per arm, clean GPU, warm-up run first: cold runs are storage-bound until the weights
  and the expert cache are in the page cache.
- Compare numbers only within one row or one campaign. A "later job" on different hardware is a
  different campaign and says so.
- Lock clocks and note the driver, NVRTC or ROCm version, and the card's host CPU when it varies
  between jobs.

## Reporting numbers from a card nobody has measured

Send, in one issue: the first `STRATA_VERBOSE=1` lines, `rustingstrata bench --model <gguf> --gpu
--pp 512,4096 --tg 128 --reps 3`, the `cargo test --release` result or the failing test names, and the
exact error text of anything that failed. [SUPPORTED_GPUS.md](../SUPPORTED_GPUS.md#add-your-gpu) lists the
same four.

## Paged KV budget sweep

`--kv-stream` on an RX 9070 XT (gfx1201, wave32, 16 GB, ROCm 10.2), Qwen4-35B-A3B with a q8 KV cache
and 128 generated tokens, one rep per cell. Single reps carry roughly ±20% noise, so cells inside that
band are ties, not wins. The guide keeps only the conclusion:
[KV_STREAM.md](../KV_STREAM.md).

| Context | Prefill, HIP vs Vulkan | Decode |
|---|---|---|
| 16K | HIP 8/12 budgets (1641–2454 vs 1090–2023 tok/s) — the noisy end | HIP 7/12; with a 512 MiB decode budget it wins every length |
| 64K | HIP 12/12 (+17–55%; 1214–1593 vs 916–1203 tok/s) | narrow; Vulkan keeps a small edge at ≥1024 MiB decode budgets |
| 128K | HIP 12/12 (+40–56%; 993–1093 vs 663–727 tok/s) | mixed, mostly ties; HIP wins the small-budget corner |

The 256 MiB resident / 512 MiB decode corner wins 5 of 6 cells for HIP outright (only its 16K prefill
loses), and the same shape shows on IQ4_XS: HIP ahead at 64K in 8 of 9 budgets.

Stream-ins cost under 0.3% of the layer time at every length, and HIP's run about twice as fast as
Vulkan's (128K: 213–275 ms against ~125 s of layers; Vulkan: 380–542 ms against ~190 s).