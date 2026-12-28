# Calibration

`rustingstrata calibrate` measures which prefill chunk, MTP draft count, short-prompt threshold and CPU thread count are fastest for one
model on this machine. It writes them to `strata-<model>.json` in the cache folder, and later runs read that file.

```bash
rustingstrata calibrate --model model.gguf

# Live panel: percent done, samples left, ETA
rustingstrata calibrate --model model.gguf --pretty --status-interval 250ms

# Two tasks, and a trace of every sample
rustingstrata calibrate --model model.gguf --task prose --task coding --pp 128,512,2048 --tg 128 --samples 32 \
    --out ./calib-reports

# Every .gguf in a folder and its subfolders; a model that fails is reported and the rest go on
rustingstrata calibrate --model ~/models
```

One run per model, backend and device combination is enough. Every supported architecture is measured.

## Flags

| Flag | Default | Meaning |
|---|---|---|
| `--samples N` | 24 | Most samples of the search. A failed sample counts. |
| `--minutes M` | 30 | Time limit of the search, 0 = none. The best point so far is written, stop reason `time`. |
| `--timeout SECS` | 0 (none) | Time limit of one sample. |
| `--reps N` | 2 | Repetitions inside one sample. Their mean is used. |
| `--warmup N` | 0 | Extra discarded run before each sample. It loads the model a second time. |
| `--pp A,B,C` | `128,512,2048` | Prompt depths. |
| `--tg N` | 64 | Decoded tokens. |
| `--task LABEL` | `prose` | `prose` (the text of USAGE.md), `coding` (the source of calibrate) or `user:PATH` (your own prompt file). Repeatable. A file shorter than the prompt is repeated. |
| `--chunk-values A,B` | `256,512,1024,2048,4096` | Prefill chunks to search. |
| `--seed N` | 1 | The same seed gives the same search. |
| `--dry-run` | off | Print the workloads and the values to search. Load nothing. |
| `--out DIR` | none | Also write every sample to `DIR/strata-<model>-calib-report.json`. |
| `--pretty`, `--status-interval T` | off | Live panel, and how often it updates. |
| `--mtp-model`, `--draft-model` | none | Measure with that draft file. Needs a single model file. |
| `--ctx`, `--kv` | 4096, f16 | Conditions of the measurement, not searched. |
| `--k`, `--v`, `--ple`, `--threads`, `--cache-ram`, `--ram-margin`, `--max-ram`, `--arena`, `--pin`, `--prefill-cpu`, `--cpu-frac`, `--host-share` | as the other commands | Passed to every measurement. Give the ones you run the model with. |

The baseline runs first and is outside `--samples`. Calibrate then prints how long the whole budget would take.

With several GPUs (`--device 0,1`) calibrate keeps the free-VRAM layer split. `--split` is ignored with a note.

## What is searched

| Value | Searched | Applies to |
|---|---|---|
| `chunk` | `--chunk-values` | Main engine, Gemma 4, GLM, Hy4, Kolibri, NemoChonk Nano, Inkling 2 (capped at 256). DeepSeek has none. |
| `mtp` | `0,1,2,4` | Main-engine models with a draft head, otherwise `0` only. |
| `short` | 32 and one value just above each `--pp` depth (default `32,129,513,2049`) | Main engine only. |

A prompt shorter than `short` prefills one token at a time. Context length and KV format are never searched.

The CPU thread count is not part of the search. After it, with the winner's chunk, MTP count and short threshold held, each candidate (half the physical cores up to all of them; 6 cores: `3,4,5,6`; none below 3 cores) is measured once on the same workloads, all cores included. The file gets `threads` only when a candidate beats all cores by 2 % (`MIN_GAIN`), so a thread count never rides on a chunk or MTP win. Main engine only; skipped when the runs pass `--threads`. It adds one sample per candidate to the run.

AVX-VNNI is not part of the joint search either. After the thread pass, on a CPU that has AVX-VNNI and no AVX-512VL, calibrate measures the winner twice: VNNI on (`avx_vnni=1`) and the stock AVX2 path (`avx_vnni=0`, `STRATA_NO_AVXVNNI=1`). The file gets `avx_vnni`. VNNI stays on unless AVX2 beats it by 2 %. Later runs read that field and set `STRATA_NO_AVXVNNI=1` when the file says `0`. An explicit `STRATA_NO_AVXVNNI` wins over the file. The pass is skipped when that variable is already set, and on CPUs that cannot run the kernels.

Each candidate is scored against the baseline, a run without a calibration file:

```
score = sqrt((prefill / baseline_prefill) · (decode / baseline_decode))
```

- The baseline uses the default chunk, short-prompt threshold 32, the physical core count and no drafts.
- That chunk is 4096 for the main engine, 256 for Gemma 4, 512 for GLM, 1024 for Hy4 and Kolibri, 256 for NemoChonk Nano. For Inkling 2
  `calibrate` starts from 256.
- Another chunk is searched only when it splits some `--pp` prompt differently from the default chunk: below the default, the longest `--pp` must reach the default; above it, the longest must be longer. Values dropped for this, for `--ctx` or for the Inkling 2 cap are printed with the reason, and so is the default chunk when it is added.
- A candidate wins when it is more than 2% better than the baseline. If none is, the file holds the baseline's
  settings with score 1.02.
- If the baseline fails, calibrate warns and writes a file only when a point beats a neutral reference.

## Speculative decoding: `calibrate spec`

`calibrate spec` finds the best spec type and draft count for each task.

```bash
rustingstrata calibrate spec \
    --model ~/Models/Inkling2/Inkling-2-Mini-UD-Q3_K_XL.gguf \
    --draft-model ~/Models/Inkling2/dspark-Inkling-2-Mini-Q8_0.gguf \
    --tasks prose,coding --spec-types ngram-simple,ngram-mod,ngram-cache \
    --draft-max 4,8,16 --ngram-n 3,6,12 --samples 16
```

| Flag | Values |
|---|---|
| `--spec-types` | `none`, `suffix`, `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`, `ngram-mod`, `ngram-cache` |
| `--draft-max` | Drafts verified per step. |
| `--ngram-n` | Lookup key length. |

The MTP count is searched too, on the main engine only. The baseline is `none`, 16 drafts, n-gram 12, mtp 0. Each
task's winner goes under `spec` in the same calibration file. Nothing else in the file changes.

## The calibration file

The file is `~/.cache/rusting_strata/strata-<model>[-backend][-dev…].json`. `XDG_CACHE_HOME` moves the folder. The
name holds the backend that opened and the device order (`-vulkan`, `-dev0-1`).

| Field | Meaning |
|---|---|
| `schema` | 2 |
| `arch` | Architecture of the model. |
| `chunk`, `mtp`, `short`, `threads`, `avx_vnni` | The values later runs read (`threads` only when the thread pass found a gain; `avx_vnni` only when the VNNI pass ran). A DeepSeek file has none. |
| `ctx` | Context of the measurement. Later runs do not apply it. |
| `gpu`, `bytes` | First GPU name and model file size. Multi-GPU files also record `devices` and `gpus` in order. |
| `aux` | Draft file of the measurement. |
| `measured` | `prefill_tok_s` and `decode_tok_s` of the winner. |
| `best` | The winner's `chunk`, `mtp` and `short`, and `threads` / `avx_vnni` when those passes ran. |
| `search` | `samples_used`, `score`, `stop_reason`, `elapsed_ms`, `seed`. |
| `workloads` | `pp`, `tg` and `task` of each workload. |
| `spec` | Per task: `spec_type`, `draft_max`, `ngram_n`, `acceptance_pct`. |

The file has no `kv`, `threads` or `split` key.

## Run again, or ignore the file

- Run calibrate again after you change the GPU, the driver, the quant, the KV format or the draft file.
- A file measured on another GPU, or on a same-name model file of another size, is ignored with a warning.
- After a GPU disappears or changes order, rerun calibration. Older multi-GPU files with only the first GPU name are ignored. Two cards with identical names cannot be distinguished by name.
- A flag wins over the file: `--chunk`, `--mtp`, `--short`, `--threads`. `STRATA_NO_AVXVNNI` wins over `avx_vnni`.
- To go back to the defaults, delete the file.

## Environment variables

Gemma 4, GLM, Hy4, Kolibri and Inkling 2 take the calibrated chunk through these variables. A value you set yourself
wins over the file.

| Variable | Prefill chunk of |
|---|---|
| `STRATA_G4_CHUNK` | Gemma 4 |
| `STRATA_GLM_CHUNK` | GLM |
| `STRATA_DS_CHUNK` | Hy4, Kolibri, Inkling 2 |
| `STRATA_NEMO_CHUNK` | NemoChonk Nano (not in its fast mode on Vulkan or HIP, where the chunk follows the free VRAM) |

## Comparing two cards for long prompts and long replies

Use separate reports for both workloads. The second calibration replaces the active settings for this model
and device order. The margins below are examples in MiB for GPU 0 and GPU 1 respectively.

```bash
rustingstrata calibrate --model model.gguf --device 0,1 --vram-margin 768,512 --ctx 16384 --kv q8 --pp 512,2048,4096,8192 --tg 32 --out ./long-prompts
rustingstrata calibrate --model model.gguf --device 0,1 --vram-margin 768,512 --ctx 16384 --kv q8 --pp 512 --tg 512 --out ./long-replies
```

Use `bench` to compare explicit splits. For example, repeat this command with `--split 80,20`.
Keep the model, prompt file, thread count, chunk size and draft settings the same in both runs.

```bash
rustingstrata bench --model model.gguf --gpu --device 0,1 --split 75,25 --vram-margin 768,512 --ctx 16384 --kv q8 --chunk 1792 --mtp 0 --threads 4 --fixed-experts --prompt-file prompt.txt --pp 512,2048,4096,8192 --tg 128 --reps 3
```

Record each card's free memory before load, margin, weights and state, prefill buffer, expert count and
pool size separately. Compare prompt and generation rates separately and check output agreement on the same
requests. For QSA, include lengths below and above the gather threshold when context permits.

For a Qwen PLE tiling comparison, keep the split fixed and set `STRATA_EXPERT_MB` to the same conservative
integer in both runs. This is a pool budget **per card**, with the same value applied to each. Choose a value
that fits the tighter card with tiling off and on. Use a fixed chunk, keep `--fixed-experts` and the explicit
margins, and vary only `STRATA_PLE_TILE`. Verify the loaded counts on both cards and check for retries or
cache resizing. If either pool shrinks, lower the budget and repeat both runs. Dynamic chunks size their own pools.
