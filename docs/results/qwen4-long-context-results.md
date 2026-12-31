# Qwen4-35B-A3B long-context tool and code generation on a 12 GB RTX 4070 Ti

Community run on the contributor's machine (below), not on the reference machine. llama.cpp was not run.

One client reads a deployment registry, submits three ordered checksums from the beginning, middle and end, then writes a Python function after the tool replies. The first turn starts on an empty prompt cache. The second turn reuses the same conversation. Each window is tested with three separate server processes. Trial numbers in the tables follow start time within each window.

## Controlled results

Median (min–max), three trials per row. Cold TTFT runs from HTTP request start to the first nonempty text, tool name or tool argument in the stream. Prefill and decode use the server's token counts and phase timings. Warm code TTFT uses the same client clock after the tool result. Warm code TTFT and code decode summarize replies that passed the full function check. The per-trial data retain timings for failed answers too. Loading, CUDA compilation and built-in warm-up finished before timing.

| Window | Chunk | Actual cold input | Cold TTFT (s) | Prefill (tok/s) | Warm code TTFT (s) | Code decode (tok/s) | Tool + code passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64K | 4096 | 64,226 | 38.47 (38.17–87.69) | 1679 (736–1693) | 1.17 (1.06–1.19) | 69.8 (62.2–72.2) | 3/3 |
| 128K | 4096 | 130,305 | 90.94 (89.39–91.22) | 1437 (1434–1463) | 1.31 (1.28–1.33) | 62.2 (61.4–69.0) | 3/3 |
| 256K | 4096 | 260,679 | 231.44 (229.58–232.38) | 1129 (1124–1138) | 1.75 (1.72–1.80) | 57.4 (57.0–57.8) | 3/3 |
| 512K | 2048 | 522,606 | 753.80 (753.39–757.11) | 694 (691–694) | 2.70 (2.69–2.72) | 44.8 (43.9–45.6) | 2/3 |

The registry tool returned all three requested checksums in 12/12 trials. The entire tool-and-code exchange passed in 11/12. At 64K the first cold request took 87.69 s; the other two took 38.47 and 38.17 s. All three observations are included.

At 512K the original 4096-token chunk failed three fresh server starts: the planner reported 244, 225 and 225 MiB free before expert placement against a 512 MiB reserve. With chunk 2048 the same Q8 KV and MTP 1 configuration fit. The 512K timings therefore cover both the larger context and a smaller chunk.

The second 512K follow-up contained two Python functions and explanatory prose. The first function failed on a present key; the final block passed when checked by itself. The full response failed the single-function check. Its 46.04 tok/s is retained in the raw response timings and excluded from the valid-code median.

| Window / trial | Cold TTFT (s) | Cached / total second input | Generated tokens, tool / code | MTP tool accepted / drafted | MTP code accepted / drafted | Whole follow-up (s) | Code check |
|---|---:|---:|---:|---:|---:|---:|---|
| 64K / 1 | 87.69 | 64,221 / 64,466 | 117 / 107 | 55/63 (87.3%) | 49/56 (87.5%) | 2.88 | pass |
| 64K / 2 | 38.47 | 64,221 / 64,466 | 117 / 104 | 54/61 (88.5%) | 49/55 (89.1%) | 2.47 | pass |
| 64K / 3 | 38.17 | 64,221 / 64,466 | 117 / 76 | 56/62 (90.3%) | 37/40 (92.5%) | 2.23 | pass |
| 128K / 1 | 90.94 | 130,300 / 130,545 | 117 / 83 | 52/60 (86.7%) | 35/42 (83.3%) | 2.64 | pass |
| 128K / 2 | 89.39 | 130,300 / 130,545 | 117 / 128 | 51/61 (83.6%) | 60/66 (90.9%) | 3.11 | pass |
| 128K / 3 | 91.22 | 130,300 / 130,545 | 117 / 93 | 44/56 (78.6%) | 41/49 (83.7%) | 2.80 | pass |
| 256K / 1 | 231.44 | 260,674 / 260,920 | 118 / 126 | 44/56 (78.6%) | 58/65 (89.2%) | 3.91 | pass |
| 256K / 2 | 229.58 | 260,674 / 260,920 | 118 / 113 | 50/60 (83.3%) | 54/59 (91.5%) | 3.67 | pass |
| 256K / 3 | 232.38 | 260,674 / 260,920 | 118 / 136 | 46/57 (80.7%) | 59/68 (86.8%) | 4.12 | pass |
| 512K / 1 | 757.11 | 522,601 / 522,849 | 120 / 96 | 57/63 (90.5%) | 45/52 (86.5%) | 4.86 | pass |
| 512K / 2 | 753.80 | 522,601 / 522,849 | 120 / 268 | 56/64 (87.5%) | 129/140 (92.1%) | 8.47 | fail |
| 512K / 3 | 753.39 | 522,601 / 522,849 | 120 / 159 | 57/63 (90.5%) | 76/83 (91.6%) | 6.14 | pass |

**Separate deployed-server check.** At 256K the deployed server used its existing adaptive expert profile. The 260,679-token first request had zero cached tokens, took 228.75 s to first output and processed the prompt at 1,141.83 tok/s. The code turn reused 260,674 tokens (99.998% of the original input; 99.906% of the second input), streamed its first code at 1.64 s, decoded at 56.13 tok/s and finished in 3.86 s. This observation is excluded from the three controlled trials.

## Hardware and placement

- Windows 11, NVIDIA driver 616.56, GeForce RTX 4070 Ti 12 GB (SM 8.9), Intel Core i5-14600KF, 64 GiB system RAM, one CUDA GPU. NVRTC 13.1.
- Official RustingStrata v1.5.1 Windows release, commit `90fe6c89c2b42ef4a0c8840063ae1deae265ef9b`, executable SHA-256 `f39d72fe6a6171e05ba1661c9d8c19ff22e7cb650f6b3634abe4093a26f5e538`. [Source](https://github.com/RustingStudio/RustingStrata/tree/90fe6c89c2b42ef4a0c8840063ae1deae265ef9b)
- Qwen4-35B-A3B UD-Q4_K_M, two GGUF shards (23,664,328,800 and 11,520,258,240 bytes; 35.18 GB total). SHA-256, in shard order: `e726deb276e49404c7f4c9f9b095755f658504fc7a2debd81c23f50be45f7d76`, `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`. The server reports a training context of 1,048,576. All runs used the GGUF's RoPE settings. [Pinned GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M)

| Window | Planned Q8 KV (MiB) | Resident experts / 10,496 | Peak dedicated GPU (GiB) | Peak shared GPU (GiB) | Peak process working set (GiB) |
|---|---:|---:|---:|---:|---:|
| 64K | 680 | 3116 | 10.59 | 0.18–0.33 | 13.51–13.66 |
| 128K | 1360 | 2665 | 10.59 | 0.18 | 14.64–14.88 |
| 256K | 2720 | 1773 | 10.59–10.62 | 0.18 | 16.57–17.56 |
| 512K | 5440 | 123–142 | 10.31–10.34 | 0.17 | 19.99–20.24 |

Memory columns give the range of **sampled per-process maxima** for the three trials. Windows WDDM counters and working set were sampled about every 10 s plus sampler overhead after model load. The working set includes resident mapped file pages. Short-lived peaks can fall between samples. Shared GPU bytes also include host mappings and do not by themselves establish paging.

## Workload and controls

- The client generates deterministic registry rows, then selects record 17, the midpoint and the 23rd record from the end (zero-based indices). The GGUF chat template, system message, tool schema and chat framing contribute to the actual token counts in the table. Each prompt leaves room for both output turns.
- Each trial uses one slot, a fresh server and the same [40,960-byte routing seed](../../tools/qwen4_long_context/profile-qwen4exp-40x256-912.f32) from the benchmark machine (SHA-256 `dd963dcdb0caa99cc305a782a82b619a267c9fc1bd0e9295d9f40b10b913b57f`). This resets adaptive expert placement independently of the empty prompt cache. Measured cache reuse comes only from the two turns in the same process.
- Defaults shared by all trials: Q8 for K and V, MTP 1, six CPU threads, arena, CPU prefill, 512 MiB VRAM margin. The client sets temperature 0, thinking off, tool choice `auto`, output limits 384 then 480. The server logs top-k 0, top-p 1, min-p 0, presence/frequency penalties 0 and repeat penalty 1.
- All twelve controlled trials come from this campaign. The original 128K and 256K controlled observations are preserved as historical rows and excluded from the medians. OS file caches and GPU clocks were not reset between trials. Historical runs, the deployed 256K run, startup probes and a separate 64K smoke test of the distributed runner are labeled separately in the data. Three observations on one machine show the measured spread on this task. llama.cpp was not benchmarked in this experiment.

## Reproduce

Download both GGUF shards into one directory. On Windows with Python 3.9+, PowerShell 7, `nvidia-smi` and the v1.5.1 CUDA runtime available, free the GPU for an exclusive run. From the repository root:

```powershell
python tools/qwen4_long_context/run.py --exe C:/bin/rustingstrata.exe --model C:/models/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --out results/qwen4-long
python tools/qwen4_long_context/summarize.py results/qwen4-long
```

Use a new output directory. The [runner](../../tools/qwen4_long_context/run.py) writes the launch command, server log, sampled process memory, a file-hash manifest, response timings, draft counts and both responses per trial. It starts a new process for every request pair on a dedicated loopback port, waits for the model, verifies the advertised context, restores the routing seed before each launch and exits its own server afterward. If needed, point `STRATA_NVRTC` at the installed NVRTC library. To run one size, add `--sizes 256`; to repeat the original 512K placement probe, use `--sizes 512 --chunk 4096 --reps 1`.

The equivalent server invocation for the controlled 256K row is:

```sh
rustingstrata serve --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf --alias qwen4-35b-a3b --addr 127.0.0.1:18989 --gpu --backend cuda --ctx 262144 --kv q8 --chunk 4096 --vram-margin 512 --parallel 1 --threads 6 --mtp 1 --arena --prefill-cpu
```

As a separate end-to-end check, this runner completed a fresh 64K session on the same workstation: 64,226 cold input tokens, 38.58 s TTFT, exact retrieval and a passing function. Its post-run manifest matched the executable and both shard hashes above. This smoke run is excluded from the controlled medians.

To recheck the published responses and recalculate the summary on any machine with Python:

```sh
python tools/qwen4_long_context/summarize.py tools/qwen4_long_context/results.jsonl
python -m unittest discover -s tools/qwen4_long_context
```

The [per-run records](../../tools/qwen4_long_context/results.jsonl) retain the user text's UTF-8 hash, exact assistant text and tool arguments, server timings, MTP acceptance counts and sampled peak bytes. Cold request validity requires zero cached tokens and the expected rendered prompt count. The checker validates the second-turn cache counters and requires reuse of at least 99% of the original prompt. After an exact tool call, the next turn must produce code without calling the tool again. A small AST interpreter checks the returned function on an iterable: given `mod_a=ab12`, `mod_b=cd34`, `mod_a=ef56`, keys `mod_b, mod_a, mod_b` must yield `cd34, ef56, cd34`; a missing key must raise `KeyError`. The summary checks the saved verdicts against the raw responses; use `--require-all-pass` to also return a nonzero status for a recorded model-answer failure. Code outside the supported subset is reported for inspection. This is one retrieval and coding workload.
