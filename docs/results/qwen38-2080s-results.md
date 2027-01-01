# Qwen3.8-Flash-Next IQ3_XXS on an RTX 2080 SUPER

One machine, one 74.7 GB model, a commit-by-commit A/B of RustingStrata's own decode path and a
comparison against Strata 0.2.24. The summary row is in [BENCHMARKS.md](../BENCHMARKS.md).

## Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS vs Strata

- Machine: not the reference machine. RTX 2080 SUPER 8 GB, Ryzen 9 7945HX (16 cores), 61 GB RAM, model on btrfs with
  compression.
- File: two-shard GGUF from ISTA-DASLab (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`, 44.9 + 28.8 GB).
- Strata 0.2.24 (engine 0.1.72, source commit `03bb4f4`), built from source for sm_75 by its own
  `setup.sh --build --gguf-dir`. Run with `--mtp off --low-ram off --context 8192`.
- Strata's drafting was off (`--spec 2 --suffix-draft 0 --lookup-max-t 0`). Its log shows 0 of 0 drafts accepted.
- RustingStrata: `serve --gpu --ctx 8192 --mtp 0`, at the commit and with the settings named in each row.
- Prompt: 1,801 tokens (README text plus one instruction). A unique prefix makes every request a cold prefill.
- Request: one script for both servers. Chat template with thinking off, greedy, 128 generated tokens, streaming.
- Runs: one warm-up request, then 6 to 8 measured requests per server start. Decode and prefill are the last 3.

| Configuration | Resident experts | Decode | Prefill |
|---|---:|---:|---:|
| RustingStrata `d235116` (baseline) | — | ~35.5 tok/s | ~440 tok/s |
| RustingStrata `4dd70c8`, default settings | — | ~38.5 tok/s | ~450 tok/s |
| RustingStrata `4dd70c8`, `STRATA_ARENA=1 STRATA_PIN=1 STRATA_PREFILL_CPU=1` | 1,073 | 42.56 tok/s (42.5-42.6) | 469.5 tok/s (466-472) |
| RustingStrata `155f6bc`, same + `STRATA_STAGE_GROUPS=6` | — | 41.5-41.7 tok/s | 470-473 tok/s (server's own count ~495) |
| RustingStrata `f79d72c`, `STRATA_ARENA=1 STRATA_PIN=1 STRATA_PREFILL_CPU=1` | 929 | 41.53 tok/s (41.3-41.7) | **646.4 tok/s** (642.6-651.1; server's own count 649-658) |
| RustingStrata `f79d72c`, same + `--vram-margin 272` | 1,219 | **43.07 tok/s** (43.0-43.1) | **645.7 tok/s** (642.5-647.3) |
| Strata 0.2.24 | ~40% hit rate | 43.1-43.3 tok/s | 536-549 tok/s |

The rows name the settings of the measured commits. On the current build the tuned configuration is:

```bash
rustingstrata serve --model MODEL.gguf --gpu --ctx 8192 --mtp 0 --arena --pin --prefill-cpu
```

`--arena`, `--pin`, `--prefill-cpu`, `--cpu-frac`, `--no-fused` and `--host-share` are described in
[USAGE.md](../USAGE.md#flags). `--arena` uses ~45 GB RAM, adds ~7-11 s load time and evicts the file from the page cache.
`--host-share` measured slower on this machine.

CLI `bench` on the same machine and model, warm page cache, same starting expert profile per pair. These rows are not
directly comparable to the server rows above.

```bash
rustingstrata bench --gpu --backend cuda --ctx 8192 --mtp 0 --chunk 2048 --pp 1801 --tg 128 --prompt-file README.md
```

| Comparison | Resident experts | Decode | Prefill |
|---|---:|---:|---:|
| Default (no `STRATA_*`, 5 reps): `origin/main` (`0da5d11`) | 1,008 | 32.5 tok/s | 476.5 tok/s |
| Default (no `STRATA_*`, 5 reps): `81b4654` | 1,027 | 37.6 tok/s (+16%) | 485.5 tok/s (+2%) |
| Non-AVX-512 fallback (`STRATA_NO_Z=1`, 4 reps, 40.0% hit): `origin/main`, 8 threads | 1,027 | 31.4 tok/s | 473.7 tok/s |
| Non-AVX-512 fallback (`STRATA_NO_Z=1`, 4 reps, 40.0% hit): `81b4654`, 8 threads | 1,027 | 34.6 tok/s (+10%) | 485.5 tok/s |
| Non-AVX-512 fallback (`STRATA_NO_Z=1`, 4 reps, 40.0% hit): `81b4654`, 16 threads | 1,027 | 38.4 tok/s | 485.1 tok/s |
| Matched residency A/B (tuned flags, 4 reps): pre-`f79d72c` baseline | 960 | 35.5 tok/s | 580.7 tok/s |
| Matched residency A/B (tuned flags, 4 reps): `f79d72c` | 960 | 39.7 tok/s (+12%) | 640.8 tok/s (+10%) |

Both engines run about 6 of the 10 routed experts of a layer on the CPU. Prefill is bound by staging the experts that
miss VRAM over PCIe.

Caveats:

- The `f79d72c` server rows were measured later the same day while `/usr/bin/sunshine` held ~122 MiB VRAM. Nothing
  else was on the GPU for the earlier rows.
- Resident expert counts differ across the server rows, so their decode does not isolate code changes at one cache
  size. The 960-expert CLI A/B isolates `f79d72c`.
- The opt-in rows need ~45 GB of RAM for the arena and pin threads. They were measured on this machine only.
- Strata keeps its own expert arena in RAM. RustingStrata's default reads the mapped file.
- Before each non-arena RustingStrata run the page cache held all of shard 1. An arena run drops it.
- Prompt token counts differ by 2 (1,803 for Strata, 1,801 for RustingStrata; different tokenizer files).
- Prefill gains depend on the workload. A shorter 1,217-token prompt with a fixed 10% CPU share prefilled slower on
  `f79d72c` (251 vs 366 tok/s in one run each).
- llama.cpp was not run on this machine.