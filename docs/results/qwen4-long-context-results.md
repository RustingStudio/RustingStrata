# Qwen4-35B-A3B long-context tool and code generation on a 12 GB RTX 4070 Ti

Community run on the contributor's machine (below), not on the reference machine. llama.cpp was not run.

One client reads a deployment registry, submits three ordered checksums from the beginning, middle and end, then writes a Python function after the tool replies. The first turn starts on an empty prompt cache. The second turn reuses the same conversation. Each window is tested with three separate server processes. Trial numbers in the tables follow start time within each window.

## Controlled results

Median (min–max), three trials per row. Cold TTFT runs from HTTP request start to the first nonempty text, tool name or tool argument in the stream. Prefill and decode use the server's token counts and phase timings. Warm code TTFT uses the same client clock after the tool result. Warm code TTFT and code decode summarize replies that passed the full function check. Per-trial data, including failed answers, are in [results.jsonl](../../tools/qwen4_long_context/results.jsonl). Loading, CUDA compilation and built-in warm-up finished before timing.

| Window | Chunk | Actual cold input | Cold TTFT (s) | Prefill (tok/s) | Warm code TTFT (s) | Code decode (tok/s) | Tool + code passed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 64K | 4096 | 64,226 | 38.47 (38.17–87.69) | 1679 (736–1693) | 1.17 (1.06–1.19) | 69.8 (62.2–72.2) | 3/3 |
| 128K | 4096 | 130,305 | 90.94 (89.39–91.22) | 1437 (1434–1463) | 1.31 (1.28–1.33) | 62.2 (61.4–69.0) | 3/3 |
| 256K | 4096 | 260,679 | 231.44 (229.58–232.38) | 1129 (1124–1138) | 1.75 (1.72–1.80) | 57.4 (57.0–57.8) | 3/3 |
| 512K | 2048 | 522,606 | 753.80 (753.39–757.11) | 694 (691–694) | 2.70 (2.69–2.72) | 44.8 (43.9–45.6) | 2/3 |

The registry tool returned all three requested checksums in 12/12 trials. The entire tool-and-code exchange passed in 11/12. At 64K the first cold request took 87.69 s; the other two took 38.47 and 38.17 s. All three observations are included.

At 512K the original 4096-token chunk failed three fresh server starts: the planner reported 244, 225 and 225 MiB free before expert placement against a 512 MiB reserve. With chunk 2048 the same Q8 KV and MTP 1 configuration fit. The 512K timings therefore cover both the larger context and a smaller chunk.

The second 512K follow-up contained two Python functions and explanatory prose. The first function failed on a present key; the final block passed when checked by itself. The full response failed the single-function check. Its 46.04 tok/s is retained in the raw response timings and excluded from the valid-code median.

## Hardware and placement

- Windows 11, NVIDIA driver 616.56, GeForce RTX 4070 Ti 12 GB (SM 8.9), Intel Core i5-14600KF, 64 GiB system RAM, one CUDA GPU. NVRTC 13.1.
- Official RustingStrata v1.5.1 Windows release.
  [Source](https://github.com/RustingStudio/RustingStrata/tree/90fe6c89c2b42ef4a0c8840063ae1deae265ef9b)
- Qwen4-35B-A3B UD-Q4_K_M, two GGUF shards, 35.18 GB total. The server reports a training context of 1,048,576. All runs
  used the GGUF's RoPE settings. [Pinned GGUF files](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_M).
  The digests of the executable, both shards and the routing seed are in the [per-run manifest](../../tools/qwen4_long_context/results.jsonl).

| Window | Planned Q8 KV (MiB) | Resident experts / 10,496 | Peak dedicated GPU (GiB) | Peak shared GPU (GiB) | Peak process working set (GiB) |
|---|---:|---:|---:|---:|---:|
| 64K | 680 | 3116 | 10.59 | 0.18–0.33 | 13.51–13.66 |
| 128K | 1360 | 2665 | 10.59 | 0.18 | 14.64–14.88 |
| 256K | 2720 | 1773 | 10.59–10.62 | 0.18 | 16.57–17.56 |
| 512K | 5440 | 123–142 | 10.31–10.34 | 0.17 | 19.99–20.24 |

Memory columns give the range of **sampled per-process maxima** for the three trials. Windows WDDM counters and working set were sampled about every 10 s plus sampler overhead after model load. The working set includes resident mapped file pages. Short-lived peaks can fall between samples. Shared GPU bytes also include host mappings and do not by themselves establish paging.

## Workload and controls

The client generates deterministic registry rows and asks two turns about three of them, through the GGUF chat template
with a tool schema; each prompt leaves room for both output turns. Every trial is one slot on a fresh server with the
same [routing seed](../../tools/qwen4_long_context/profile-qwen4exp-40x256-912.f32), which resets adaptive expert
placement, so measured cache reuse comes only from the two turns in one process. Temperature 0, thinking off, Q8 KV,
MTP 1, six threads, arena, CPU prefill, 512 MiB VRAM margin, 384 then 480 tokens of output.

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

The [per-run records](../../tools/qwen4_long_context/results.jsonl) retain the prompt hash, the exact assistant text and
tool arguments, server timings, MTP acceptance counts and sampled peak bytes. The checker verifies that the cold request
cached nothing, that the second turn reused at least 99% of the prompt, and that the tool result was used to answer
rather than call the tool again; a small interpreter runs the returned function. Code outside the supported subset is
reported for inspection rather than judged. `--require-all-pass` also returns a nonzero status for a recorded
model-answer failure.
