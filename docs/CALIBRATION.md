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

## Dense weight streaming: `--dense-stream`

Tunes `resident_layers`, `weight_stream` (`sync` / `async` with 1 or 2 buffers) and prefill `chunk` for single-GPU dense models that exceed VRAM.

```bash
rustingstrata calibrate --model model.gguf --dense-stream --ctx 256 --pp 128 --tg 64 --vram-margin 256
```

| Flag | Meaning |
|---|---|
| `--dense-stream` | Auto-derives feasible `resident_layers` from the VRAM budget and searches `sync` / `async-1` / `async-2` + `chunk`. |
| `--resident-layers N` | Fixes resident layers to `N`; tunes mode, buffers and `chunk`. |
| `--resident-layers-values A,B` | Explicit resident layer counts to search (implies `--dense-stream`). |
| `--weight-stream sync\|async` | Fixes transfer mode (implies `--dense-stream`). |

Defaults to `--chunk-values 32,64,128,256,512`, `mtp 0`, `short 2`, no thread pass; requires one GPU, `--kv f16` and no `--arena`/draft files. Results go under `dense_stream` in the same calibration file (other fields stay intact) and are picked up by later `--resident-layers N` runs unless overridden.

Calibration can measure both async buffer counts when the backend supports async. Its baseline uses sync when
available in the search. A later inference run without a mode flag uses the saved mode when present. Without a saved
mode, it uses one-buffer async on a supported backend and one-buffer sync otherwise. Explicit inference
`--weight-stream async` defaults to two buffers. See [streaming usage](USAGE.md#context-and-memory).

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
| `chunk`, `mtp`, `short`, `threads` | The values later runs read (`threads` only when the thread pass found a gain). A DeepSeek file has none. |
| `ctx` | Context of the measurement. Later runs do not apply it. |
| `gpu`, `bytes` | GPU and model file size of the measurement. |
| `aux` | Draft file of the measurement. |
| `measured` | `prefill_tok_s` and `decode_tok_s` of the winner. |
| `best` | The winner's `chunk`, `mtp` and `short`, and `threads` when the thread pass found a gain. |
| `search` | `samples_used`, `score`, `stop_reason`, `elapsed_ms`, `seed`. |
| `workloads` | `pp`, `tg` and `task` of each workload. |
| `spec` | Per task: `spec_type`, `draft_max`, `ngram_n`, `acceptance_pct`. |
| `dense_stream` | Dense weight streaming winner: `resident_layers`, `weight_stream`, `buffers`, `chunk`, `short`, `ctx`, `measured`. |

The file has no `kv`, `threads` or `split` key.

## Run again, or ignore the file

- Run calibrate again after you change the GPU, the driver, the quant, the KV format or the draft file.
- A file measured on another GPU, or on a same-name model file of another size, is ignored with a warning.
- A flag wins over the file: `--chunk`, `--mtp`, `--short`, `--threads`.
- To go back to the defaults, delete the file.

## Environment variables

Gemma 4, GLM, Hy4, Kolibri and Inkling 2 take the calibrated chunk through these variables. A value you set yourself
wins over the file.

| Variable | Prefill chunk of |
|---|---|
| `STRATA_G4_CHUNK` | Gemma 4 |
| `STRATA_GLM_CHUNK` | GLM |
| `STRATA_DS_CHUNK` | Hy4, Kolibri, Inkling 2 |
| `STRATA_NEMO_CHUNK` | NemoChonk Nano |
