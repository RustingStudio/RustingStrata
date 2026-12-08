# Benchmarks

Every model RustingStrata runs, measured against llama.cpp. Some are also measured against other engines. Raw logs and
older runs are in the [benchmark history](README.md#benchmark-history).

Rules for every entry:

- Same machine, same GGUF file, same prompt length, greedy decoding, one session. Each entry names its machine.
- llama.cpp is tuned for the file (`-ncmoe`, `-ub`, flash attention). The setting is written next to the number.
- A number that moves with the page cache, thermals or the text (MTP) is a range, with the caveat below it.
- An entry that was not measured side by side says so.

Reference machine unless stated: RTX 3060 12 GB, Ryzen 5 7600X, 32 GB RAM.

Server method, for the entries that name it: both engines run as servers and answer the same streamed
`/v1/chat/completions` request with 128 reply tokens, greedy. Prefill is the prompt tokens over the time to the first
token. Decode is the other 127 tokens over the rest. Each server first answers one request that is not counted.

## Summary

| Model (file) | Decode, RustingStrata | Decode, llama.cpp | Other engine | Entry |
|---|---|---|---|---|
| Qwen3.6-35B-A3B UD-Q5_K_M, 4241-token prompt | 80.5 tok/s (75.1-82.0) | 64.4 (58.8-66.0) | - | [below](#qwen36-35b-a3b-ud-q5_k_m) |
| Qwen3.6-35B-A3B UD-Q2_K_XL | 118.2 tok/s (113.4 after 4K) | 68.4 (66.5) | - | [below](#qwen36-35b-a3b-ud-q2_k_xl) |
| Qwen3.6-35B-A3B UD-Q3_K_M, 6474-token prompt | 83.0 tok/s (108.0 with MTP) | 67.5 (101.1 with MTP) | PolyStrata 79.2 (113.3 with MTP) | [below](#qwen36-35b-a3b-ud-q3_k_m-vs-polystrata) |
| Qwen4-35B-A3B UD-Q5_K_M (39.5 GB), 8k prompt | 67.5 tok/s (no MTP) | 43.9 (no MTP); as servers with MTP 61.1 vs 44.7 | - | [below](#qwen4-35b-a3b-ud-q5_k_m) |
| Qwen3.8-Flash-Next GSQ-RCO IQ2_XS, 1262-token prompt | 33.0 tok/s (29.3-35.8) | 25.6 (23.2-26.9) | - | [below](#qwen38-flash-next-gsq-rco-iq2_xs) |
| Qwen3.8-Flash-Next GSQ-RCO IQ3_XXS, 1.8k-token prompt (RTX 2080 SUPER) | 38.5 tok/s default, 41.5-43.1 opt-in | - | Strata 43.2 | [below](#qwen38-flash-next-gsq-rco-iq3_xxs-vs-strata) |
| GLM-5.3-Flash UD-Q2_K_XL (119 GB) | 1.35-1.57 tok/s | 0.57-0.62 | - | [below](#glm-53-flash-ud-q2_k_xl-119-gb) |
| DeepSeek-V4.1-Flash IQ2_XXS (249 GB) | 2-3.6 tok/s | 0.3-1.5 | - | [below](#deepseek-v41-flash-iq2_xxs-249-gb) |
| Inkling 2 Mini IQ4_NL (17.6 GB), 566-token prompt | 35.8 tok/s (35.6-36.1) | 31.1 (31.0-31.1) | - | [below](#inkling-2-mini-against-llamacpp-as-servers-05k-to-32k-prompts) |
| Kolibri 1.1 Q4_K_M (43.4 GB), 561-token prompt | 33.4 tok/s (32.0-35.8) | 27.0 (9.7-34.8) | - | [below](#kolibri-11-q4_k_m-434-gb) |
| GigaChat 4 37B-A4B Q4_K_M (23 GB), 0.7k prompt | 32.3 tok/s (24.0-40.2) | 37.2 (29.9-39.8) | - | [below](#gigachat-4-37b-a4b-q4_k_m) |
| Ternary Bonsai 2 9B Q2_0 (2.6 GB), 512-token prompt | 77.3 tok/s (PTQ1_0 46.1) | 98.0 (no PTQ1_0) | - | [below](#ternary-bonsai-2-ptq1_0-and-q2_0) |
| Recursive Flint 39.8B UD-Q5_K_XL, 4102-token prompt | 64.6 tok/s (63.8-65.6) | 48.6 (47.5-49.3) | - | [below](#recursive-flint-398b-ud-q5_k_xl) |

## Qwen3.6-35B-A3B UD-Q5_K_M

- File: `Qwen3.6-35B-A3B-UD-Q5_K_M.gguf`, 25.2 GiB. It does not fit in VRAM: a third of the experts are on the GPU.
- RustingStrata: commit 5a27ed1 (1.2.5).
- llama.cpp: build 12191, with the best decode flags of a 9-config sweep over `-ncmoe`, `--moe-cache-mib` and
  `--moe-cache-cpu-share`.

```bash
rustingstrata serve --gpu --ctx 8192 --mtp 0
llama-server -cmoe --moe-cache-mib 7500 -ngl 99 -fa on -t 6 -ub 2048 -b 2048
```

| | CUDA | llama.cpp |
|---|---|---|
| Decode after 4K prompt | **80.5 tok/s** (75.1-82.0) | 64.4 (58.8-66.0) |
| Prefill, 4K prompt | **1530 tok/s** (1451-1596) | 1118-1122 with `-ncmoe 27`, its best prefill flags (2 runs, one load); 793 (367-1063) with the decode flags above |

- Prompt: 4241 tokens, the same file and script for both. Greedy, thinking off, 128 tokens, no drafts.
- Two loads per engine in alternating order. A warm-up and the first 4K request of each load are thrown away.
- Decode is the mean of runs 4-8 of each load (10 runs, range in brackets). Prefill is 4 new prompts per load (8 runs).

Caveats:

- Both engines climb for the first runs after a load. Over all 16 runs decode is 78.8 (63.6-82.0) against 60.3
  (31.3-66.0).
- The replies were 128 tokens (RustingStrata) and 125 (llama.cpp, ended by itself).
- About 20 GiB of RAM was free for the 25.2 GiB file, so neither engine had the whole file in the page cache.
- Perplexity against llama.cpp was not run on this file. For UD-Q3_K_M it is
  [below](#quality-vs-llamacpp-qwen36-35b-a3b-ud-q3_k_m).

## Qwen3.6-35B-A3B UD-Q2_K_XL

- File: `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`, 11.7 GiB. It does not fit in VRAM.
- RustingStrata: mean of 3 rounds of the command below.
- llama.cpp: build 11876 (2026-10-28), `-ncmoe 12 -ub 2048 -b 2048`, flash attention. `llama-server` timings,
  4047-token prompt plus 128 tokens, 3 runs. Its 4K prefill is about 1550 with the default ubatch.

```bash
rustingstrata bench --gpu --mtp 0 --pp 512,4096,32768 --tg 128 --reps 3 --ctx 32896
```

| | CUDA | Vulkan | llama.cpp |
|---|---|---|---|
| Prefill, 4K prompt | 2216 tok/s (2169-2252) | 2154 (2140-2162) | ~2236 (2183-2310) |
| Decode after 4K prompt | 113.4 tok/s (110.9-114.8) | 113.6 | 66.5 |
| Decode, short prompt | 118.2 tok/s (117.0-118.8) | 117.3 | 68.4 |
| Decode with MTP drafts (`--mtp 1`), short / after 4K | up to 160 / 152 tok/s | 158 / 154 | its MTP is slower |
| 32K: prefill / decode | 1800 / 91.9 tok/s | 1582 / 90.7 | - |
| Greedy top-1 agreement with llama.cpp (20 prompts x 32 tokens) | 98-99% | 98-99% | 98.3% (its batch vs token-by-token modes) |

- MTP gains depend on the text. MTP on and off give identical greedy tokens.
- Agreement counts a token when it matches llama.cpp run token by token or with the context as one batch.
- The misses are near-ties. Expert placement adapts between runs, so greedy output can change there from run to run.

With less VRAM, simulated on the 3060 with `--vram-margin` (not measured on real 8 GB or 6 GB cards): ~8 GB
keeps 116 / 110 tok/s decode (short / after 4K) and 2128 tok/s 4K prefill, ~6 GB 105 / 97 and 2056.

## Qwen3.6-35B-A3B UD-Q3_K_M vs PolyStrata

- File: `Qwen3.6-35B-A3B-UD-Q3_K_M.gguf` (Unsloth, MTP layer included), 15.9 GiB. It does not fit in VRAM.
- Prompt: about 3200 words of repo docs. 6474 tokens in RustingStrata and llama.cpp, 6476 in PolyStrata.
- Request: chat template with thinking off, greedy, 128 generated tokens. One script sends it to each engine's
  OpenAI-compatible server.
- Prefill is the first request (cold). Decode is the mean of runs 2-4 on the warm server.

```bash
# RustingStrata. The MTP row uses --mtp 1.
rustingstrata serve --gpu --ctx 8192 --mtp 0
# PolyStrata with its Q3_K_M config (--tail-skip 6, expert profile)
serve/server.py --engine strata
# llama.cpp b12191. The MTP row adds --spec-type draft-mtp.
llama-server -ngl 99 -fa on -ub 2048 -b 2048 -c 8192
```

| | RustingStrata | PolyStrata | llama.cpp |
|---|---|---|---|
| Prefill | 2088 tok/s | 1780 tok/s | 1408-1742 tok/s (depends on `-ncmoe`) |
| Decode, no MTP | 83.0 tok/s | 79.2 tok/s (`--no-draft --lookup 0 --window 1`) | 67.5 tok/s (`-ncmoe 36 --moe-cache-mib 5000`); 50.4 with `-ncmoe 22`, no cache |
| Decode with MTP | 108.0 tok/s (90% of drafts accepted) | 113.3 tok/s (defaults; acceptance not read) | 101.1 tok/s (87.5% accepted) |

- PolyStrata without MTP needs `--no-draft --lookup 0 --window 1`: `--no-draft` alone leaves its n-gram guesses on.
- llama.cpp sweep (decode tok/s, warm): `-ncmoe 22` no cache 50.4; 22 + 1500 MiB 61.9; 26 + 2500 MiB + share 0.5
  65.4; 30 + 3000 + 0.5 63.4; 36 + 5000 + share 0 67.5. `-ncmoe 22` with a cache and MTP did not start.

Caveats:

- After the first request each engine serves the prompt from its prompt cache. Only the first request is a prefill
  number.
- PolyStrata's token count is 2 higher (different tokenizer files).
- With MTP, PolyStrata is ahead of RustingStrata here (113.3 against 108.0). It was not checked why.
- PolyStrata's engine for this model is built on llama.cpp's CUDA kernels. What else differs was not checked.

## Qwen4-35B-A3B UD-Q5_K_M

- File: `Qwen4-35B-A3B-UD-Q5_K_M-0000{1,2}-of-00002.gguf`, architecture `qwen4exp`, 39.5 GB in two files. It does not
  fit in VRAM.
- Machine: the reference machine, measured 2026-12-04 (RTX 3060 12 GB, Ryzen 5 7600X at 6 threads capped at 4.5 GHz,
  30 GB RAM, NVMe).
- RustingStrata: this release.
- llama.cpp: 1579b02 (b12977), CUDA build. `--n-cpu-moe` and `-ub` were swept per row and the best taken: pp512
  `-ncmoe 28 -ub 2048 -b 2048`, pp8k and pp32k `-ncmoe 30 -ub 2048`, decode `-ncmoe 26` at 512 and `-ncmoe 28` at 8k
  and 32k.

```bash
rustingstrata bench --model <file> --gpu --pp 512,8192,32768 --tg 128 --reps 2 --ctx 33024
llama-bench -fa 1 -t 6 -r 2
```

No drafts on either side in this table. tok/s:

| Context | Prefill, RustingStrata | Prefill, llama.cpp | Decode, RustingStrata | Decode, llama.cpp |
|---|---|---|---|---|
| 512 | 554-581 | 463 (±12.6) | 69.0 | 43.6 |
| 8192 | 1533 | 1082 | 67.5 | 43.9 |
| 32768 | 1287 | 1196 | 64.6 | 42.3 |

Vulkan, same card and command: prefill 444 / 1022 / 920 and decode 61.4 / 56.8 / 55.0 tok/s at 512 / 8192 / 32768.
llama.cpp's Vulkan build is not measured yet.

As servers, one streamed request:

```bash
rustingstrata serve --gpu --ctx 16384
llama-server -ngl 99 --n-cpu-moe 28 -fa on -t 6 -c 16384
```

Time to first token: 1190 vs 1367 ms for a 489-token prompt, 4956 vs 8629 ms for a 6648-token prompt.

Several clients at once (RustingStrata `--parallel 4`, llama.cpp `-np 4 -ub 512`, same 400-word prompts, 128 reply
tokens):

| Clients | TTFT, RustingStrata | TTFT, llama.cpp | Total decode, RustingStrata | Total decode, llama.cpp |
|---|---|---|---|---|
| 2 | 1.85 s | 2.57 s | 65.6 | 42.0 |
| 3 | 2.70 s | 3.21 s | 70.2 | 53.1 |
| 4 | 3.04 s | 3.70 s | 79.3 | 48.0 |

With MTP drafts, one client, warm server (3 warm-up requests, then the median of 4), 400-word prompt, 256 reply
tokens, decode tok/s:

- RustingStrata `serve --gpu --mtp 0/1/2`: 57.2 / 61.1 / 37.1.
- llama.cpp `llama-server -ngl 99 --n-cpu-moe 28 -fa on -t 6 -ub 512 -np 1 -c 16384`: no draft 28.9. With
  `--spec-type draft-mtp --spec-draft-n-max 1/2/3`: 44.7 / 39.9 / 30.0 (acceptance about 0.28 at 3).
- Best against best: 61.1 vs 44.7. Time to first token 1212 vs 1311 ms.
- RustingStrata gains only 7% from one draft, and two drafts are slower than none.

Memory, cold start (`smaps_rollup` plus `fincore` of the GGUF): RustingStrata touches 17.6-18.9 GB of the file and
holds 0.5 GB of anonymous memory, llama.cpp 24.6-25.1 GB and 0.9 GB. VRAM 11.5 vs 10.4 GB (11.3 with MTP).

Caveats:

- One session, two runs a row. The engines ran in turn, not interleaved.
- llama.cpp's pp512 moves a lot with `-ub`, `-b` and the page cache (an earlier sweep gave 224 ±34, `-ub 512` 148.7).
  The number above is its best.
- llama-server without drafts is slower here than `llama-bench` (28.9 vs 43.6).

[Community benchmark of Qwen4-35B-A3B UD-Q4_K_M on an RTX 4070 Ti 12 GB at 64K to 512K context](qwen4-long-context-results.md).

## Qwen4-35B-A3B UD-IQ2_S on RX 6800 XT (RADV/gfx1030, uncensored cvec)

- Machine: AMD Radeon RX 6800 XT 16 GB (`gfx1030`, RADV Mesa 26.3.1), Ryzen 5 5600X, 31 GB RAM; the service runs in
  `ai.slice` with 4 logical CPUs.
- File: `Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf` (13.4 GB); serving adds the uncensored vector
  `qwen4-35b-a3b-cvec-nht.gguf` in `project` mode, layers 1-39.
- Service: `--gpu --backend vulkan --ctx 131072 --kv q4 --chunk 2048 --mtp 0 --short 32 --vram-margin 512`.
  All **10,240/10,240 experts** are resident: 720 MB KV, 611 MB prefill scratch, 10,928 MB experts, 3,335 MB
  weights/state. The prefill path uses the 24 KiB single-buffer `gemmi_dp` change and the phase temperatures
  (`--think-temp 0.9 --answer-temp 0.6`).
- Fixed greedy prompts, two runs each, warm GPU: 32K prefill **1,414.8 tok/s**, decode **97.5 tok/s**; 63K prefill
  **1,197.5 tok/s**, decode **96.2 tok/s**. Idle after `auto`: ~44 W; sustained prefill: ~2,443 MHz sclk, 285-290 W,
  92-97 °C junction.
- Two slots at 64K each (same 720 MB total KV) keep all experts resident: one stream 104.5 tok/s; two concurrent
  streams 78.0-83.9 tok/s each, **135.7 tok/s aggregate**. Two slots at 96K spill 200 experts to CPU
  (10,040/10,240) and are slower: 96.3 single, 131.2 aggregate. `STRATA_KV_HOST=3|all` with
  `STRATA_HA_NO_STAGE=1` did **not** free VRAM on this Vulkan backend (10,005/10,240 experts, unchanged 16.64 GB
  used), so it is not a capacity fix here.
- Calibration with the command defaults (ctx 4096, `--kv f16`, prose, pp 128/512/2048, 30-minute budget) took 22
  samples and 198 s: baseline 1,006 prefill / 106.0 decode tok/s; best `mtp=2, short=129`, score 1.255, measured
  392.5 prefill / 180.3 decode tok/s. The chunk search contained only 4096 because the longest pp (2048) did not
  reach the default chunk, so this run does **not** compare 2048; production pins `--chunk 2048 --mtp 0 --short 32`
  and ignores those calibration fields. It is not a 128K/q4 calibration.
- Negative results: chunk 1408 (L2-fitting) lost 7-9% prefill; the register-prefetch `gemmi` variant lost ~3%
  decode; the 25.5 KiB `gemm_f` variant was flat prefill and lost ~3% decode; KV padding to 256 B was worse than the
  current 144 B rows. Decode RGP counters show 12.25% L2 hit (2.95M misses) versus 92.61% on a prefill dispatch,
  with L0 77.94%, L1 3.79%, instruction/scalar ~99.5%, and zero LDS bank conflicts: decode is weight-stream/latency
  bound, not line-alignment bound.

## Qwen3.8-Flash-Next GSQ-RCO IQ2_XS

- File: two-shard GGUF. Shard 1 is 39,225,954,592 B (SHA-256
  `92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7`). Shard 2 is 28,800,138,432 B (SHA-256
  `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113`).
- Machine: the reference machine with 30 GiB of RAM, measured 2026-11-10. Experts stream from the NVMe.
- Prompt: a fixed WikiText-2 raw test passage plus one instruction. 1,262 tokens raw, 1,273 after the chat template.
- Request: greedy, 128 generated tokens, the same OpenAI-compatible request for both engines.
- Runs: one warm request, then three measured per session. Two sessions per engine in alternating order.
- Decode is the mean of the six measured runs. Cold prefill is the first request of each session.
- llama.cpp b12191 (commit `e95426f16`): `-c 4096 -ngl 99 -fa on -b 512 -ub 512 --cpu-moe --moe-cache-mib 4000`, its
  best decode in a small sweep (`-ncmoe` 32-48, MoE cache 1500-4000 MiB).

```bash
rustingstrata serve --gpu --ctx 4096 --mtp 0
```

| Engine | Decode, no speculative | Cold prefill | Speculative/MTP |
|---|---:|---:|---|
| RustingStrata 1.2.1 | 33.0 tok/s (29.3-35.8) | 109.3 tok/s (99.9-118.8) | not available |
| llama.cpp b12191 | 25.6 tok/s (23.2-26.9) | 30.9 tok/s (29.2-32.6) | not available |

Neither engine can draft on this file:

- RustingStrata prints `--mtp 1: not supported for this model (hyper-connections): decoding without drafts`.
- llama.cpp b12191 starts with `--spec-type draft-mtp` but fails with
  `context type MTP requested but model doesn't contain MTP layers`.

### Quality vs llama.cpp (Qwen3.8-Flash-Next IQ2_XS)

Same GGUF, 36 WikiText-2 raw test chunks of 512 tokens (9,180 scored), MTP disabled. RustingStrata wrote the KLD base:

```bash
rustingstrata perplexity --model M1 --file CORPUS --ctx-len 512 --chunks 36 --gpu --mtp 0 --kld-base rusting.bin
llama-perplexity -m M1 -f CORPUS -c 512 --chunks 36 --kl-divergence --kl-divergence-base rusting.bin \
  --cpu-moe --moe-cache-mib 4000 -ngl 99 -fa on -b 512 -ub 512
```

| Metric | Result |
|---|---:|
| PPL RustingStrata / llama.cpp | 2.9212 / 2.9156 |
| PPL ratio (llama.cpp / RustingStrata, per chunk) | 0.9987 +- 0.0019 |
| Mean KLD (median) | 0.0098 (0.0016) |
| Same top token | 96.78 +- 0.18% |
| RMS Δp | 3.60 +- 0.09% |
| Correlation of log-PPL | 99.58% |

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
[USAGE.md](USAGE.md#flags). `--arena` uses ~45 GB RAM, adds ~7-11 s load time and evicts the file from the page cache.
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

## GLM-5.3-Flash UD-Q2_K_XL (119 GB)

- File: four shards, 119 GB. The machine had 30 GB RAM, so experts stream from SSD through the page cache.
- Machine: the reference machine, measured 2026-11-13.
- llama.cpp b12119: `-ngl 99 --cpu-moe -c 2048`.
- Request: `/v1/chat/completions` with streaming, 64 greedy tokens. Order: llama.cpp, RustingStrata, RustingStrata,
  llama.cpp.
- Short prompt: "Explain in two sentences why the sky is blue." (23 tokens after the chat template). Long prompt:
  `tools/prompts/bench-natural.txt` (429 tokens).
- Each prompt was sent twice per session. Decode is the mean of all runs. Prefill is the first request of each
  session, because llama.cpp's repeat hits its prompt cache.

```bash
STRATA_GLM_CTX=2048 rustingstrata serve --gpu
```

| | RustingStrata | llama.cpp |
|---|---|---|
| Decode, short prompt | 1.57 tok/s (1.48-1.70) | 0.57 (0.53-0.61) |
| Decode, 429-token prompt | 1.35 tok/s (1.23-1.46) | 0.62 (0.56-0.67) |
| First token, short prompt, cold / warm cache | 55 s / 17-19 s | 35-38 s / 6-8 s |
| First token, 429-token prompt, cold | 84-93 s | 73-76 s |
| Load until ready | 5 s | 66-73 s |

Quality vs llama.cpp, same GGUF and prompts, teacher-forced. llama.cpp b12119's own greedy tokens (32 per prompt on
the three `tools/glm_ref/p{1,2,3}` prompts) go through RustingStrata's GPU forward. The top-5 distributions are
compared at every step with the `completion_probabilities` in `tools/glm_ref/p{1,2,3}_llama.json`.

```bash
# STRATA_GLM_PRELOAD=0 was also set, to keep memory pressure down
STRATA_GLM_FORCE=<ids> STRATA_GLM_TOP5=1 rustingstrata generate -n 32
```

| Metric | Result |
|---|---|
| Same top token | 96 / 96 |
| Top-5 overlap | 91.9% |
| Mean \|dlogprob\| over shared top-5 ids | 0.230 |

Caveats:

- Everything moves with the page cache, because the model is four times the size of RAM.
- llama.cpp's repeated-prompt TTFT (8-14 s on the long prompt) is its prompt cache, not prefill.
- One repeated 429-token RustingStrata request was OOM-killed under memory pressure. It is excluded.

Previous paired run (2026-11-10, same machine, file and build): 1.25-1.40 tok/s against 0.47-0.56 on the short prompt,
1.25-1.33 against 0.53 on a 550-token prompt, first token after 17-19 s against 40-41 s, a 550-token first token after
206-209 s against 107-229 s, and 188/192 top-1 on 3 prompts x 64 tokens.

## DeepSeek-V4.1-Flash IQ2_XXS (249 GB)

| | RustingStrata | llama.cpp b12116 (`--cpu-moe`) |
|---|---|---|
| Decode | 2-3.6 tok/s | 0.3-1.5 tok/s |
| Prefill | ~2 tok/s short, ~0.5 tok/s at 1400 tokens | 0.5-0.9 tok/s |
| Top-1 agreement (teacher-forced) | 189/192 short, 21/23 on 1425 tokens | - |

Not measured side by side: the llama.cpp numbers are its first cold runs, the RustingStrata numbers are later runs.
The model files were deleted afterwards, so this entry cannot be repeated until they are downloaded again.

On data-center cards (not this machine, RustingStrata only), with the experts in the page cache:

- End-to-end decode is 4.5-4.6 tok/s at the default 9 GB VRAM expert budget on an A100 80 GB and an H100 NVL.
- At 60 GB it is 6.6 (A100) and 8.9 (H100 NVL) tok/s.
- Both on one 30-token prompt and 33 decode tokens. See
  [datacenter-nvidia-results.md](datacenter-nvidia-results.md#2026-11-10-deepseek-v41-flash-1017-iq2_xxs).

## Recursive Flint 39.8B UD-Q5_K_XL

- File: `flint-UD-Q5_K_XL.gguf`, 27.9 GiB, 39.79 B parameters, 49 layers (2 dense, 47 MoE), 256 experts, top-6.
- Machine: the reference machine, measured 2026-11-14.
- Prompt: `tools/prompts/bench-natural.txt` repeated ten times, 4102 tokens.
- Request: chat template, temperature 0, `enable_thinking: false`, 200 output tokens. The same OpenAI-compatible
  streaming request for both engines.
- Runs: one 4K request thrown away, then three measured.
- RustingStrata: default placement. The 64.6 warm run used the 1.2.1 build, which has the same placement code as 1.2.2.
- llama.cpp b12191 (commit `e95426f16`): `-ngl 99 -ncmoe 36 -fa on -t 6 -b 2048 -ub 2048 -c 8192`.

```bash
rustingstrata serve --model M --gpu --ctx 8192
```

| | RustingStrata 1.2.2 | llama.cpp b12191 |
|---|---:|---:|
| Decode, warm | 64.6 tok/s (63.8-65.6) | 48.6 (47.5-49.3) |
| Decode, first 4K request after load | 24.3 tok/s | 47.5 |
| Prefill, new 4K prompt, page cache warm | 1.14-1.30k tok/s | 0.85-1.02k |
| Expert hit rate | 54.7% | - |
| Worker busy | 12.98 ms/token | - |
| Resident experts | 3244 / 12032 (7157 MB VRAM) | - |
| Expert traffic | 622.1 MB/token | - |

Caveats:

- RustingStrata ran before llama.cpp, so llama.cpp had the warmer page cache.
- The first 4K request depends on the page cache. A second RustingStrata load decoded 55.9 and 58.8 on its first two
  measured requests and was still climbing.
- The prefill row is a new 4106-token prompt with the expert pages cached (llama.cpp mean 0.96k). The first prefill
  after a model load ranged 0.07-1.0k for both. After the first request both use their prompt cache.
- Decode follows the greedy text. A later RustingStrata run took the "However, they've pasted the same passage..."
  route and decoded at 41-46 tok/s (51.2% hit). The 64.6 tok/s row is the fast route.
- Not measured yet: a same-continuation comparison (teacher forcing) and quality (perplexity/KLD).
- The file has no MTP/draft head, so neither engine used speculative decoding.

## Quality vs llama.cpp (Qwen3.6-35B-A3B UD-Q3_K_M)

Speed does not come from lost accuracy. Same GGUF, RTX 3060, llama.cpp b12191 `-ngl 99 -ncmoe 22`.
Corpus: repo docs prose, 36 chunks x 512 tokens (9180 scored), not wikitext.

| Metric | Result |
|---|---|
| PPL RustingStrata / llama.cpp | 9.0714 / 9.0587 (ratio 0.9991 +- 0.0013) |
| Mean KLD (median) | 0.0055 (0.0025) |
| Same top token | 96.3 +- 0.2% |
| RMS dp | 1.83% |
| Correlation of log-PPL | 99.88% |

```bash
rustingstrata perplexity --model M --file F --ctx-len 512 --gpu --mtp 0 --kld-base base.bin
llama-perplexity -m M -f F -c 512 --kl-divergence --kl-divergence-base base.bin
```

llama.cpp's batch and token-by-token modes differ by about 1.7% in top-token agreement on their own.

## Inkling 2 Mini IQ4_NL (17.6 GB)

- File: `Inkling-2-Mini-IQ4_NL.gguf`, architecture `inkling2_loop`, 26.07 B parameters.
- Machine: the reference machine (30 GB RAM), measured 2026-11-21, warm page cache, one session.
- RustingStrata: the command below with `--backend cuda`, with `--backend vulkan` and with `STRATA_DS_GPU=0`. Mean of
  the two runs, the two runs in brackets.
- llama.cpp c622f62, CUDA build, with `-ngl 18` and with `-ngl 0`. `-ngl 99` runs out of VRAM. 12, 16 and 20 layers
  measured within 3% of 18 at 64 and 512 tokens.

```bash
rustingstrata bench --pp 64,512,2048 --tg 64 --reps 2
llama-bench -t 6 -r 2 -p 64,512,2048 -n 64
```

| | Prefill 64 tokens | Prefill 512 | Prefill 2048 | Decode (tok/s) |
|---|---|---|---|---|
| RustingStrata, CUDA | 120.7 (59.2, 182.2) | 259.2 (254.6, 263.9) | 220.2 (218.7, 221.8) | 34.5 / 31.2 / 31.2 after 64 / 512 / 2048 tokens |
| RustingStrata, Vulkan (same card) | 82.7 (34.5, 130.9) | 226.9 (226.6, 227.1) | 182.6 (179.0, 186.2) | 27.3 / 27.5 / 24.5 |
| RustingStrata, CPU only | 47.5 (47.1, 47.9) | 49.8 (49.7, 49.8) | 48.2 (48.2, 48.2) | 11.8 / 11.6 / 10.9 |
| llama.cpp, CUDA build, `-ngl 18` | 124.7 ± 3.6 | 383.9 ± 7.2 | 322.6 ± 1.0 | 8.7 ± 1.3 |
| llama.cpp, CUDA build, `-ngl 0` | 122.3 ± 5.0 | 377.5 ± 7.8 | 311.9 ± 4.4 | 10.5 ± 1.2 |

Quality vs llama.cpp, same GGUF, teacher-forced (`tests/inkling2_forward.rs`). llama.cpp c622f62's greedy tokens (CPU
build, `/completion` at temperature 0) go through RustingStrata's forward and the top token is compared at every step.
Short prompt: 24 of 24. Prompt of several hundred tokens: at least 47 of 48 (one near tie). The same on the CPU, CUDA
and Vulkan paths.

Caveats:

- RustingStrata prefilled at 0.6-0.7 of llama.cpp's speed from 512 tokens on in this run. Its prefill attention moved
  to the GPU after it. The
  [server comparison of 2026-11-25](#inkling-2-mini-against-llamacpp-as-servers-05k-to-32k-prompts) has the newer
  numbers.
- `llama-bench` decodes 64 tokens from an empty context, `bench` decodes them after the prompt. The decode columns
  are not the same test.
- The decode column was measured again later the same day, same command, on a newer build. A desktop app used part
  of the GPU during that run.
- The first run of the 64-token prompt is the first work of the process and is the slow one of the two.
- A CPU-only llama.cpp build was not benchmarked with `llama-bench`. Its server reported 40.4 tok/s for the prompt and
  11.0 tok/s for the reply earlier the same day (one run, not side by side).
- Vulkan was run on the RTX 3060 only.

## Inkling 2 Mini against llama.cpp as servers, 0.5k to 32k prompts

- Files: `Inkling-2-Mini-UD-IQ2_XXS.gguf`, `Inkling-2-Mini-UD-IQ3_XXS.gguf`, `Inkling-2-Mini-IQ4_NL.gguf`.
- Machine: the reference machine (RTX 3060 12 GB, 30 GB RAM), measured 2026-11-25 in one session. The two engines ran
  in turn for each file.
- Method: the server method above, no prompt cache, timed by the client.
- RustingStrata a3a6968, CUDA, no other flag.
- llama.cpp 0ce7f213b, CUDA build, with the same `-c` and the flags of its row.

```bash
rustingstrata serve --ctx 8192    # 0.5k and 3.8k
rustingstrata serve --ctx 40960   # 16k and 32k
llama-server --device CUDA0 -np 1 -t 6
```

Prefill / decode in tok/s, mean of 3 requests (0.5k, 3.8k) or 2 requests (16k, 32k):

| File | Engine and flags | 0.5k (566 tokens) | 3.8k (4132) | 16k (16604) | 32k (32675) |
|---|---|---|---|---|---|
| UD-IQ2_XXS | RustingStrata | 487.7 / 59.0 | 386.6 / 51.1 | 286.5 / 42.1 | 217.9 / 34.5 |
| | llama.cpp `-ngl 99` (`-ub 96` at 16k and 32k) | 407.9 / 43.0 | 378.3 / 39.8 | 240.0 / 36.2 | 194.2 / 31.2 |
| UD-IQ3_XXS | RustingStrata | 440.1 / 52.0 | 344.5 / 44.2 | 252.9 / 35.0 | 190.1 / 28.6 |
| | llama.cpp `-ngl 99 -ncmoe 6` | 328.6 / 33.5 | 335.9 / 31.6 | | |
| | llama.cpp `-ngl 99 -ncmoe 8 -ub 64 -b 64` (a later run of the same day) | | | 138.9 / 26.8 | 122.9 / 24.2 |
| IQ4_NL | RustingStrata | 295.5 / 35.8 | 256.5 / 31.2 | 202.7 / 27.6 | 162.9 / 23.6 |
| | llama.cpp `-ngl 99 -cmoe -ub 16 -b 16 --moe-cache-mib 8192 --moe-cache-cpu-share 0.95` (6144 at 16k and 32k) | 93.7 / 31.1 | 94.7 / 29.6 | 70.6 / 25.9 | 64.4 / 22.3 |
| | llama.cpp `-ngl 99 -cmoe -ub 256 --moe-cache-mib 1408 --moe-cache-cpu-share 0.95` | 137.9 / 23.0 | 170.5 / 22.8 | | |

Caveats:

- The runs of one cell differ by at most 5%. The prefill margin at 3.8k is small for UD-IQ2_XXS and UD-IQ3_XXS:
  llama.cpp's own server timings give it 382.9 and 339.7 tok/s there.
- The llama.cpp flags are the best found by hand for each file and context on this card, not a full search. For IQ4_NL
  one setting is best at decode and another at prefill, so both are in the table.
- The 16k and 32k prompts are the same text repeated.
- RustingStrata on UD-IQ3_XXS in the later run, from e14e8ca: 263.6 / 37.8 at 16k and 184.1 / 28.1 at 32k.
- A desktop used 389 MiB of VRAM during the session.

Top token against llama.cpp (same day, same llama.cpp build and files). llama.cpp writes 48 greedy tokens after the
prompt file sent as raw text (`/completion`). `rustingstrata score` reads the same prompt and those 48 tokens, and its
top token is counted at each step. One run a cell.

| File | 540-token prompt | 4106-token prompt |
|---|---|---|
| UD-IQ2_XXS | 47 of 48 | 48 of 48 |
| UD-IQ3_XXS | 47 of 48 | 46 of 48 |
| IQ4_NL | 47 of 48 | 48 of 48 |

At each of the five steps that differ, llama.cpp's own first and second tokens are 0.05 to 0.31 apart in log
probability.

## Kolibri 1.1 Q4_K_M (43.4 GB)

- File: `Kolibri-1.1-Q4_K_M.gguf`, architecture `kolibri1`. It does not fit in RAM plus VRAM.
- Machine: the reference machine (RTX 3060 12 GB, 30 GB RAM, NVMe), measured 2026-11-25.
- Method: the server method above. The request that is not counted has 0.5k tokens.
- RustingStrata: default flags (9.7 GB of VRAM).
- llama.cpp: the Kolibri fork at 5f4d22289, CUDA build, with `-ngl 4` (its best prefill here) and with
  `-ngl 99 -cmoe` (its best decode here).

```bash
rustingstrata serve --model <file>
llama-server -c 40000
```

Mean, the range of the runs in brackets, the number of runs after it:

| Prompt | | Prefill (tok/s) | Decode (tok/s) | Runs |
|---|---|---|---|---|
| 0.5k (561 tokens) | RustingStrata | 181.0 (156.9-199.6) | 33.4 (32.0-35.8) | 5 |
| | llama.cpp `-ngl 4` | 145.4 (93.8-165.5) | 15.5 (14.6-16.8) | 5 |
| | llama.cpp `-ngl 99 -cmoe` | 98.5 (10.7-173.7) | 27.0 (9.7-34.8) | 5 |
| 3.8k (3860) | RustingStrata | 148.7 (141.9-152.9) | 23.0 (22.4-23.4) | 3 |
| | llama.cpp `-ngl 4` | 41.3 | 5.9 | 1 |
| | llama.cpp `-ngl 99 -cmoe` | 27.9 | 10.6 | 1 |
| 16k (16163) | RustingStrata | 139.1 (130.8-147.4) | 21.0 (20.9-21.1) | 2 |
| | llama.cpp `-ngl 4` | 48.4 | 3.8 | 1 |
| | llama.cpp `-ngl 99 -cmoe` | 30.0 | 8.7 | 1 |
| 32k (31443) | RustingStrata | 158.8 (146.8-170.9) | 21.1 (20.1-22.0) | 2 |
| | llama.cpp `-ngl 4` | 34.0 | 3.3 | 1 |
| | llama.cpp `-ngl 99 -cmoe` | 32.9 | 9.3 | 1 |

Quality vs llama.cpp, same GGUF, teacher-forced. The fork's greedy tokens (`-ngl 4`, 48 tokens) go through
`rustingstrata score` and the top token is compared at every step: 45, 46, 44 and 46 of 48 after prompts of 2k, 3.8k,
16k and 32k tokens. The fork against itself (CPU against GPU layers, or `-ngl 2` against `-ngl 4`) gives 45, 45, 40
and 44 of 48. Every miss is at a step where the reference's two best tokens are close.

Caveats:

- The llama.cpp rows at 3.8k and above are one run each.
- The llama.cpp runs were made before the last RustingStrata prefill change, in the same night, not interleaved. The
  0.5k RustingStrata row before that change, run between the two llama.cpp rows, was 132.4 (110.0-148.0) / 33.2.
- The low ends of the llama.cpp ranges at 0.5k are its first runs, with the experts not yet in the page cache. Its
  later runs reach 148-166 (`-ngl 4`) and 129-174 (`-cmoe`) tok/s of prefill.
- llama.cpp counts 564 tokens for the 0.5k prompt.
- `--moe-cache-mib 5000` and `--moe-cache-mib 8000 --moe-cache-cpu-share 0.5` were also tried for llama.cpp at 3.8k.
  They were slower in decode than `-cmoe` alone (34.9 / 3.8 and 37.6 / 6.6).
- Speed on this file depends on the drive and on how much of the file the page cache holds.

Vulkan against CUDA on the same card, in a later session of 2026-11-25, after a change to how experts with no slot in
VRAM are copied. Same request and method, `serve --backend vulkan` then `serve --backend cuda`, 3 requests at 0.5k and
3.8k and 2 at 16k and 32k. No llama.cpp run in this session.

| Prompt | Vulkan prefill (tok/s) | Vulkan decode | CUDA prefill | CUDA decode |
|---|---|---|---|---|
| 0.5k (562 tokens) | 128.8 (114.3-139.2) | 26.8 (24.2-28.6) | 208.9 (178.6-231.8) | 33.7 (33.3-34.0) |
| 3.8k (3861) | 105.6 (100.3-110.7) | 19.5 (18.5-20.4) | 181.7 (172.6-188.1) | 26.4 (25.9-26.7) |
| 16k (16166) | 103.0 (98.1-107.9) | 19.1 (18.7-19.4) | 155.3 (153.7-156.8) | 20.2 (20.0-20.4) |
| 32k (31446) | 100.5 (100.4-100.5) | 19.2 (19.2-19.3) | 162.9 (159.2-166.5) | 21.6 (21.0-22.2) |

- VRAM in use: 10.2 GB with Vulkan, 9.7 GB with CUDA.
- Vulkan ran first, so CUDA had the warmer page cache. Vulkan was run on the RTX 3060 only.
- Top token against llama.cpp's greedy tokens (48 steps): 43 and 46 with Vulkan, 44 and 46 with CUDA after the 2k and
  3.8k prompts.

## GigaChat 4 37B-A4B Q4_K_M

- File: `GigaChat4-37B-A4B-Q4_K_M.gguf`, architecture `gigachat4`, 23 GB. It does not fit in VRAM.
- Machine: the reference machine (RTX 3060 12 GB, Ryzen 5 7600X, 30 GB RAM, NVMe), measured 2026-11-29.
- Method: the server method above. The request that is not counted has 0.5k tokens.
- Prompts: each is a different slice of the repository's docs with a different first line, so no prompt cache is
  reused. The length differs from run to run (the range is in the table).
- llama.cpp: the GigaChat 4 branch at 0541e50e2, CUDA build (8.6 GB of VRAM).

```bash
# RustingStrata, then the same with --mtp 1
rustingstrata serve --model <file> --gpu --ctx 8192
llama-server -ngl 99 --n-cpu-moe 24 -c 8192
```

Mean, the range of the runs in brackets:

| Prompt | | Prefill (tok/s) | Decode (tok/s) | Runs |
|---|---|---|---|---|
| 0.7k (697-765 tokens) | RustingStrata | 259.3 (233.5-317.7) | 32.3 (24.0-40.2) | 4 |
| 0.7k (545-720) | RustingStrata `--mtp 1` | 241.0 (190.3-279.5) | 33.3 (28.9-39.7) | 4 |
| 0.7k (573-715) | llama.cpp `--n-cpu-moe 24` | 281.5 (244.7-303.5) | 37.2 (29.9-39.8) | 4 |
| 3.5k (3440-3896) | RustingStrata | 301.6 (297.5-307.0) | 31.8 (29.2-33.3) | 3 |
| 3.5k (3476-3872) | RustingStrata `--mtp 1` | 279.3 (277.2-280.4) | 30.3 (26.1-37.9) | 3 |
| 3.5k (3586-4448) | llama.cpp `--n-cpu-moe 24` | 430.5 (387.4-455.5) | 39.9 (39.6-40.3) | 3 |

- llama.cpp is faster on this file: by about 9% in prefill and 15% in decode at 0.7k, and by 43% and 25% at 3.5k.
- RustingStrata's decode rises over the first requests while the expert placement adapts (24.0, 30.7, 34.3, 40.2 at
  0.7k).
- With `--mtp 1` decode is within the run-to-run spread of the run without drafts.

Quality vs llama.cpp is in [MODELS.md](MODELS.md#gigachat-4-37b-a4b-q4_k_m-23-gb): 625 of 640 top tokens agree over
20 prompts.

Caveats:

- One session, the engines in turn (RustingStrata, RustingStrata `--mtp 1`, llama.cpp), not interleaved.
- Other programs held about 11 GB of RAM, so the page cache did not keep the whole file. The first runs read experts
  from the drive.
- CUDA only.

Prefill before and after the commit that streams a chunk's missed experts (2026-12-01, same machine):

```bash
rustingstrata bench --model <file> --gpu --pp 512,3584 --tg 32 --reps 2
```

| | pp512 (tok/s) | pp3584 (tok/s) | pp3584 with `STRATA_DS_CPU_SHARE=0` |
|---|---|---|---|
| before | 150.3, 181.4 | 308.1 (275.6-359.5) | 83.3 (78.4-88.1) |
| streamed misses | 282.7, 346.2 | 374.4 (331.0-381.4) | 345.1 (321.9-368.2) |

- "before" is release 1.4.5 (a6329c4) plus the sections-scratch commit. "streamed misses" is the commit that streams
  a chunk's missed experts through three VRAM slots.
- The binaries ran in turn, twice each. Every number is the median of the per-prompt rates from `STRATA_DS_PROF`.
  pp512 is the warm second prompt of each run, so 2 values each.
- Other jobs kept the load average at 5-13 and about 20 GB of RAM free. Another server held about 3 GB of VRAM.
- Decode after the prompt did not change beyond the spread (33.3 vs 32.8 tok/s at 3.5k).
- Parity vs llama.cpp over the same 20 prompts: 620 of 640 with the streaming commit, 619 of 640 for 1.4.5 in the same
  session.

## Ternary Bonsai 2 PTQ1_0 and Q2_0

- Models: PrismML's Ternary Bonsai 2 2B and 9B, architecture `qwen35`, dense. Every weight is in PTQ1_0 or Q2_0.
- Files: 2B PTQ1_0 429 MB, 2B Q2_0 547 MB, 9B PTQ1_0 2.0 GB, 9B Q2_0 2.6 GB. Every file fits in VRAM.
- Machine: the reference machine (RTX 3060 12 GB), measured 2026-11-29.
- llama.cpp: the GigaChat 4 branch at 0541e50e2, CUDA build. It has Q2_0, not PTQ1_0.

```bash
# RustingStrata, also with --backend vulkan. Decode runs after the prompt.
rustingstrata bench --model <file> --gpu --backend cuda --pp 512,4096 --tg 64 --reps 2
# llama.cpp. Decode runs at an empty context.
llama-bench -ngl 99 -fa 1 -p 512,4096 -n 64
```

Mean of the runs, the range in brackets where it is wide:

| Model, file | Engine | pp512 (tok/s) | pp4096 (tok/s) | Decode (tok/s), after 512 / 4096 |
|---|---|---|---|---|
| 2B PTQ1_0 | RustingStrata CUDA | 3757.5 (2884.3-4630.6) | 4773.2 | 174.5 / 168.6 |
| 2B PTQ1_0 | RustingStrata Vulkan | 4246.1 | 4583.3 | 132.2 / 127.6 |
| 2B Q2_0 | RustingStrata CUDA | 4899.3 | 5048.1 | 285.8 / 272.8 |
| 2B Q2_0 | RustingStrata Vulkan | 2997.4 (1208.2-4786.5) | 4963.2 | 281.7 / 269.7 |
| 2B Q2_0 | llama.cpp CUDA | 7089 | 7207 | 288.8 (empty context) |
| 9B PTQ1_0 | RustingStrata CUDA | 1126.7 | 1141.8 | 46.1 / 46.0 |
| 9B PTQ1_0 | RustingStrata Vulkan | 1032.7 | 1083.5 | 33.8 / 33.2 |
| 9B Q2_0 | RustingStrata CUDA | 1220.3 | 1263.4 | 77.3 / 74.6 |
| 9B Q2_0 | RustingStrata Vulkan | 1150.9 | 1097.5 (1006.9-1188.1) | 75.5 / 63.4 |
| 9B Q2_0 | llama.cpp CUDA | 2001 | 1975 | 98.0 (empty context) |

- llama.cpp cannot run PTQ1_0, so on these files RustingStrata is the only one of the two.
- On Q2_0, llama.cpp prefills 1.4 to 1.6 times faster and decodes the 9B 1.27 times faster. The 2B decodes at the
  same speed.
- PTQ1_0 is 22% smaller than Q2_0 but decodes slower here.

Quality vs llama.cpp is in [MODELS.md](MODELS.md#ternary-bonsai-2-2b-and-9b-ptq1_0): 637 of 640 top tokens agree for
each file.

Caveats: two runs a cell. The first run of a cell includes warm-up, which gives the wide ranges.

## Not yet measured

- Qwen3-Next against llama.cpp in one table.
- Speculative/MTP for Qwen3.8-Flash-Next: neither RustingStrata nor llama.cpp has an MTP head for this file.
- Other GPUs: see [V100-results.md](V100-results.md) and [SUPPORTED_GPUS.md](SUPPORTED_GPUS.md).

## Adding an entry

Write one section per model and file. Give:

1. The machine.
2. The file.
3. The llama.cpp build and flags.
4. The RustingStrata command.
5. The number of runs.
6. What is not equal between the engines.

Put raw logs next to the other results in `docs/` or link them.
