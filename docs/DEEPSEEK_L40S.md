# DeepSeek-V4.1 on 2x L40S + 1 TB RAM

**Not yet measured on L40S.** Nothing on this page comes from an L40S run. The settings follow from the code and
from the synthetic 2-layer test (`tests/deepseek_synthetic.rs`, run on one RTX 3060 listed twice). Measure on the
real host before you trust any number, and add the numbers to docs/BENCHMARKS.md with their conditions.

## Recommended command

```sh
M=/models/DeepSeek-V4.1-Flash.gguf          # the first shard of a split GGUF also works
rustingstrata serve --model $M --gpu --device 0,1 --threads <physical cores> --addr 0.0.0.0:8080
```

For a quick check, run `rustingstrata bench --model $M --gpu --device 0,1 --pp 512,4096 --tg 128` and add
`STRATA_DS_PROF=1` to see the per-token split.

Optional environment, all unset by default:

```sh
STRATA_DS_ROOM_GB=8          # plain weights per GPU before the next one takes over (see below)
STRATA_DS_GPU_FRACTION=0.9   # share of free VRAM for weights + expert cache
STRATA_DS_CHUNK=512          # prefill chunk in tokens
```

## What each knob does

- `--gpu` (`STRATA_DS_GPU=1`): runs the non-expert matrices, the attention and the expert cache on the GPU. Without
  it everything runs on the CPU reference, which is slow.
- `--device 0,1` (`STRATA_DS_DEVICES`): the GPUs to use. When the flag is absent, DeepSeek already uses every CUDA
  device. Pass it to be explicit.
- `--threads N`: the rayon pool. The CPU computes the experts that miss VRAM, and this work is memory-bound. One
  thread per physical core is the default. On a two-socket host, also try one socket's cores with `numactl`.
- `STRATA_DS_ROOM_GB`: how many GB of plain (non-expert) weights GPU 0 takes before layers move on to GPU 1. Each
  layer's matrices stay together on one GPU, and its attention (the f16 key rows and `mla_attn`) runs on that GPU,
  so no data crosses between the cards inside a layer. Without this knob, GPU 0 takes all the plain weights its room
  allows (free VRAM less the expert cache and 768 MB). To balance the two cards, set it to about half of the
  plain-weight total.
- `STRATA_DS_GPU_EXPERTS` (GB) or `STRATA_DS_GPU_FRACTION`: the weight budget (plain weights plus expert cache).
  The absolute value is split between the GPUs in proportion to their free VRAM. The default fraction is 0.8 on a
  card with less than 8 GB free and 0.95 on a larger one. On a 48 GB L40S, lower it if the KV rows or prefill scratch
  run out of memory on a long context.
- `STRATA_DS_CPU_SHARE`: the share of VRAM misses that the CPU computes (0 to 1). Unset, it adapts per layer.
- `STRATA_DS_CHUNK`: prefill tokens per layer-major chunk (default 512). Larger chunks mean fewer weight passes
  and more scratch memory.
- `STRATA_DS_CTX` or `--ctx`: prompt plus reply limit (default: the trained context).
- `STRATA_DS_CPU_ATTN=1`: attention on the CPU with f32 keys. This is for checking only.
- `STRATA_DS_PROF=1`: per-token timings and `gpu-round-trips` (host-device synchronizations per token).

## Notes

- The page cache holds the whole GGUF with 1 TB of RAM, so experts that miss VRAM are read from RAM, not from disk.
- A decode step syncs with the GPU a few times per layer: once for the attention inputs, once for wq_b, attention
  and the output projections chained on the GPU, once for the FFN mix and router, and once for the experts. On the
  synthetic 2-layer model (RTX 3060), `STRATA_DS_PROF=1` reports 11 syncs per decoded token with GPU attention on one
  GPU and 14 with the layers split over two device entries. The real model has many more layers, so the count per
  token grows with the layer count. Each sync also waits for the GPU to finish, so fewer is better on any host.

## CPU tuning for a many-core host with 1 TB RAM

The routed experts that miss VRAM run on the CPU, so on this host the CPU sets much of the decode speed and most of
the prefill speed when the expert cache is small. Time the CPU expert kernels on the serving host before you pick
settings:

```sh
cargo run --release --example ds_cpu_bench -- IQ2_XXS,Q4_K <threads> 8
```

It needs no model file and no GPU. It runs random weights at DeepSeek-V4.1-Flash shapes (n_embd 4096, expert FFN 2048,
6 experts a token, 48 experts in the pool) and prints three numbers for each quant type: the one-thread dot rate, the
decode expert step (6 experts on one token), and the prefill step (48 experts with 8 tokens each). Run it once with
the physical core count and once with the logical count.

### Measured on the development machine, not on the L40S host

The numbers below come from a Ryzen 5 7600X (Zen 4, 6 cores and 12 threads, dual-channel DDR5, 30 GB RAM). During the
runs, another process used about one core (load average 4 to 5). Use them for the ratios, not for the absolute
speeds of a server.

| Quant, threads | Decode, 6 experts | Prefill, 48 experts x 8 tokens |
|---|---|---|
| IQ2_XXS, 6 threads | 1.48 ms | 38.2 ms (101.5 ms before the 4-token kernel) |
| IQ2_XXS, 12 threads | 1.28 ms | 31.7 ms |
| Q4_K, 6 threads | 1.62 ms | 35.2 ms (55.9 ms before) |
| Q4_K, 12 threads | 1.55 ms | 32.0 ms |

Decode is the fused path that the engine uses: one parallel pass for all gate and up rows, and one for all down rows.

Prefill of the other i-quants, 6 threads, 48 experts x 8 tokens (load average 2 to 8, so the ranges are wide). These
types got 4-token kernels later; the left column is the build before them:

| Quant | Before | With the 4-token kernel |
|---|---|---|
| IQ2_XS | 109-187 ms | 35-54 ms |
| IQ2_S | 82-88 ms | 41-46 ms |
| IQ3_XXS | 120-121 ms | 40-71 ms |
| IQ3_S | 141-167 ms | 45 ms |
| IQ1_S | 101-110 ms | 38 ms |
| IQ1_M | 106 ms | 41-45 ms |

The release binary is built for x86-64-v3 (AVX2), and a local build uses `-C target-cpu=native`. On a CPU with
AVX-512VL and VNNI, the release binary now picks a copy of the 4-token kernels compiled for those features at run
time. The results have the same bits. Prefill in the x86-64-v3 build, 6 threads, before and after this change:

| Quant | x86-64-v3 kernels | With the run-time AVX-512VL copy | Native build |
|---|---|---|---|
| Q2_K | 27.7-27.8 ms | 21.6-22.1 ms | 19.0-20.3 ms |
| IQ1_M | 42.0-42.4 ms | 36.0 ms | 34.9-35.0 ms |
| IQ2_XXS | 30.2-31.1 ms | 29.1-29.5 ms | 27.3-27.5 ms |
| Q4_K | 32.9-34.6 ms | 35.2-35.5 ms | 28.5-29.2 ms |

Decode does not change: it reads each expert row for one token, and the memory bandwidth limits it.

What these numbers show:

- **Threads (`--threads`).** The default for DeepSeek is one thread per physical core. On this machine, the SMT threads
  made the CPU expert step 4% to 16% faster in decode and 9% to 21% faster in prefill with the 4-token kernels.
  The default comes from the other MoE engines on a GPU, where 6 threads beat 12 on this Ryzen (see the comment in
  `src/main.rs`). The full DeepSeek model with SMT threads is not measured. On the serving host, try both counts with `rustingstrata bench ... --threads N` and
  keep the faster one.
- **IQ2_XXS is compute-bound on the CPU.** One thread decodes it at about 6 GB/s of weights, compared with 23 GB/s for
  Q4_K. More cores help IQ2_XXS in a near-linear way. Q4_K stops at the memory bandwidth.
- **The 512-bit kernels (`STRATA_AVX512=1`)** work only in a binary built with
  `-C target-feature=+avx512f,+avx512bw,...`. On Zen 4 they were not faster than the 256-bit kernels for Q4_K
  (16.9 GB/s against 23.2 GB/s for one thread) or IQ2_XXS (5.4 GB/s against 6.4 GB/s). Do not build for them on Zen 4.
  The run-time AVX-512VL copy above is a different thing: it keeps the 256-bit kernels and only lets the compiler use
  the newer instructions. Neither is measured on Intel Xeon, where the result can differ.
- **MXFP4 experts are not supported.** Use an IQ2_XXS, Q2_K, Q4_K or other GGML k-quant or i-quant GGUF.

### Weight bandwidth against llama.cpp (development machine)

These numbers check whether the CPU expert step is the cause of the 4x lead that a user reported for llama.cpp on
2x L40S with most experts on the CPU. All of them come from the Ryzen 5 7600X above, not from the L40S host.

- **Memory bandwidth.** A plain AVX2 read of a 2 GB buffer (OpenMP, best of 8) gives 64.9 GB/s with 1 thread and
  60.0-60.9 GB/s with 2, 6 or 12 threads.
- **Decode expert step** (`ds_cpu_bench`, 6 threads, fused path, 6 experts from RAM):

| Quant | Time | Weight bytes read per second | Share of the read test |
|---|---|---|---|
| Q4_K | 1.53 ms | 55.5 GB/s | about 90% |
| Q2_K | 0.94 ms | 52.8 GB/s | about 87% |
| IQ2_XXS | 1.19 ms | 32.8 GB/s | compute-bound: one thread dots 6.2 GB/s |

- **Prefill against llama.cpp's CPU `MUL_MAT_ID`.** `test-backend-ops perf -b CPU` (llama.cpp b12191, 12 threads) at
  n = 512 tokens gives 1.24 TFLOPS for q4_K and 0.90 TFLOPS for iq2_xs. `ds_cpu_bench` with 32 tokens per expert and
  12 threads gives about 0.92 TFLOPS for Q4_K and 0.82 TFLOPS for IQ2_XS. llama.cpp is about 1.35x faster on Q4_K,
  probably from its 8x8 repacked q4_K layout, and about equal on IQ2_XS. Its n = 1 rows run on weights that stay in
  the CPU caches, so they do not compare with decode.
- **Q4_K prefill, 8 rows at a time** (since this measurement). `matvec_rows` now copies each 8 Q4_K rows into an
  interleaved tile in L1 (the idea of llama.cpp's `block_q4_Kx8`, our own layout) and computes those 8 rows for all
  the tokens of an expert: one 32-byte weight load serves 8 rows, the activations are broadcast 4 bytes at a time,
  and each i32 lane collects one row (VNNI `vpdpbusd` where the build has AVX-512 VNNI, `maddubs` otherwise). The
  tile is rebuilt on every call, so it costs no resident memory and nothing to drop. The results have the same bits
  as the one-row kernel; the AVX2 one-row Q4_K kernel now adds each block in the scalar kernel's order to make that
  so. `STRATA_Q4K_X8=0` turns it off. `ds_cpu_bench Q4_K 12 <tokens>`, best of 3, two runs each, desktop idle but
  not quiet:

| Tokens per expert | Before | 8-row tile | Speed-up |
|---|---|---|---|
| 8 | 29.9-32.9 ms | 16.1-17.3 ms | 1.8-1.9x |
| 32 | 116.0-116.3 ms | 42.2-50.4 ms | 2.3-2.7x |

  At 32 tokens that is 30,500-36,400 expert-tokens per second, 1.5-1.8 TFLOPS at 50.3 MFLOP per expert-token. The
  same day `test-backend-ops perf -o MUL_MAT_ID -b CPU` (b12191) gave 1.20 TFLOPS for q4_K at n = 512 with 128
  experts, 8 used (other shapes than ours). The pre-change rate measured that day was 0.70 TFLOPS, lower than the
  0.92 above. A build for x86-64-v3 (no VNNI) gives 19.1 ms and 56.9 ms. Decode (6 threads, fused) stayed at
  1.53-1.67 ms against 1.53-1.58 ms before, within the noise of this desktop; the one-thread Q4_K dot in L2 fell from 28 to 24 GB/s,
  which decode does not reach at 6 threads.
- **8-row prefill tiles for Q6_K, Q3_K, Q2_K and Q8_0, VNNI at run time.** The Q4_K tile above now has siblings:
  Q6_K, Q3_K and Q2_K share one kernel (16 groups of 16, scale times code less an offset, Q2_K also less dmin times
  min), and Q8_0 has its own (with VNNI the weights go in as w + 128 and 128 times the activation sum comes off). All
  of them pick VNNI `vpdpbusd` at run time when the CPU has AVX-512 VL/VNNI, so the release binary (built for
  x86-64-v3) gets it too; before, only a `target-cpu=native` build did. The results have the bits of the scalar dot
  per (row, token), and so the bits of `int_dot` and `int_dot4`: the AVX2 one-row and four-token Q8_0, Q3_K and
  Q2_K kernels now add each block in the scalar kernel's order (they summed in 8 float lanes), so a chunked prefill
  gives the bits of token-by-token decode (`gemma4` `chunked_prefill_matches_token_by_token` checks this on a Q2_K
  model). Q6_K, Q3_K and Q2_K take the tile from 8 tokens per expert; below that the four-token one-row kernel is
  faster (Q6_K at 4 tokens: 30.4 ms against 43.6 ms with the tile, which had been the default).

  `ds_cpu_bench <type> 12 <tokens> 7168 2048` (DeepSeek-V3/R1 shapes: n_embd 7168, expert FFN 2048; 48 experts,
  best of 3; desktop not quiet, load average 1.5-2.5), TFLOPS at 6 x 7168 x 2048 = 88.1 MFLOP per expert-token,
  `target-cpu=native` build, before (ee7bcf2) and after:

| Quant | 4 tokens | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| Q4_K | 0.74 / 0.74 | 1.21 / 1.22 | 1.55 / 1.50 | 1.90 / 1.78 | 1.78 / 1.88 | 1.83 / 1.96 |
| Q6_K | 0.41 / 0.53 | 0.66 / 0.70 | 0.94 / 1.05 | 1.14 / 1.37 | 1.30 / 1.58 | 1.36 / 1.65 |
| Q8_0 | 0.42 / 0.41 | 0.60 / 0.79 | 0.62 / 1.31 | 0.61 / 1.59 | 0.61 / 1.73 | 0.59 / 1.67 |
| Q2_K | 0.96 / 0.97 | 1.08 / 1.15 | 1.07 / 1.48 | 1.07 / 1.66 | 1.04 / 1.77 | 0.96 / 1.67 |
| Q3_K | 0.81 / 0.82 | 0.84 / 1.03 | 0.85 / 1.44 | 0.83 / 1.66 | 0.81 / 1.79 | 0.77 / 1.69 |

  Q4_K's kernel did not change there; its spread is the noise of this desktop. The x86-64-v3 build (what a release
  binary runs), before / after:

| Quant | 4 tokens | 16 | 64 |
|---|---|---|---|
| Q4_K | 0.70 / 0.68 | 1.24 / 1.63 | 1.38 / 1.98 |
| Q6_K | 0.34 / 0.51 | 0.78 / 1.06 | 1.10 / 1.55 |
| Q8_0 | 0.44 / 0.42 | 0.61 / 1.25 | 0.62 / 1.73 |
| Q2_K | 1.02 / 1.01 | 1.00 / 1.46 | 0.99 / 1.71 |
| Q3_K | 0.79 / 0.75 | 0.81 / 1.40 | 0.79 / 1.75 |

  Against the roofline of this machine: at 4 tokens the k-quants read weights at 40-57 GB/s, 65-90% of the 60-65
  GB/s read test (Q8_0 54-57 GB/s, Q6_K 54-57 GB/s, Q4_K 52 GB/s). From 32 tokens the step is compute-bound at
  1.6-2.0 TFLOPS, about 45-50% of an int8 peak of about 3.8 TOPS. That peak is an estimate, not measured: 6 cores at
  about 5 GHz, two 256-bit `vpdpbusd` per cycle (Zen 4, uops.info). The IQ types have no tile and stay at 0.5-0.9
  TFLOPS (IQ2_XXS 0.61-0.68, IQ1_S 0.50-0.54, IQ4_XS 0.80-0.87, 4 to 128 tokens); they are now the slowest.

  Decode is unchanged within the noise (12 threads, fused, 6 experts: Q8_0 4.75-4.90 ms against 4.77-4.81 ms, Q2_K
  1.52-1.56 against 1.53-1.58, Q3_K 2.02-2.14 against 2.00-2.10). The one-thread Q8_0 dot in L2 fell from 179 to
  217 ns a row of 7168, which 12-thread decode does not reach. The four-token Q3_K kernel lost about 8% at 4 tokens
  (0.74-0.77 against 0.82-0.84 TFLOPS) for the same reason.

  Threads (Q4_K / Q8_0, 64 tokens, `taskset -c 0-(N-1)`, cores 0-5 are the 6 physical cores): 1 thread 0.34 / 0.30
  TFLOPS, 3 threads 1.00 / 0.86, 6 threads 1.82 / 1.64, 12 threads on the same 6 cores 1.83 / 1.66. That is 5.4x on
  6 cores; the 8-row groups are split into chunks of 32 rows per task, so nothing in the split runs serially. Hosts
  with 32 to 128 cores and two NUMA nodes are not measured.

  Not tried: 8 tokens per pass on the AVX-512 path (32 registers), and tiles for the IQ types.
- **Thread pool.** llama.cpp's CPU threads spin on an atomic between ops and take chunks from one counter; rayon
  parks idle threads and wakes them as work splits. A ggml-style spinning pool was built and timed with a 300 us idle
  gap before each pass (`STRATA_BENCH_GAP_US=300`, as the GPU part of a layer leaves the CPU idle), mean of 20 passes:

| Threads, quant | Rayon | Spinning pool |
|---|---|---|
| 6, Q4_K | 1.574 ms | 1.598 ms |
| 6, IQ2_XXS | 1.213 ms | 1.397 ms |
| 12, Q4_K | 1.621 ms | 1.562 ms |
| 12, IQ2_XXS | 1.181 ms | 1.286 ms |

  It was not faster, so it is not in the engine. With 6 to 12 threads, the rayon wake-up costs less than the
  noise. With 64 to 192 threads the wake-up chain is longer; that is not measured.

What this means: on this machine the CPU expert kernels read weights at 87-90% of the memory bandwidth for the
k-quants, and the Q4_K prefill kernel is now faster than llama.cpp's here (IQ2_XS about equal). A 4x gap on the L40S host must come from something
that this 6-core, one-node machine cannot show: the thread count (64 to 192), the two NUMA nodes, the GPU part of
each layer, or the CPU/GPU split. To find it, send the output of:

```sh
STRATA_DS_PROF=1 rustingstrata bench --model $M --gpu --device 0,1 --pp 512 --tg 64 --threads <N>
cargo run --release --example ds_cpu_bench -- IQ2_XXS,Q4_K <N> 8
```

with N = the physical cores of one socket, of both sockets, and the logical count. Compare the decode GB/s of
`ds_cpu_bench` with the bandwidth of one socket (from `mlc` or STREAM). Also send the llama.cpp command line and its
tokens per second, so both run the same quant and the same expert split.

### Advice that is not measured

- **NUMA.** At load, `weights::preload` reads the whole GGUF into the page cache with one reader thread per CPU,
  each taking the next 2 MB of the file. Under the default memory policy a page lands on the node of the thread that
  reads it, so the pages should spread over both sockets instead of filling the first node (where most expert reads
  by the other socket's threads would cross the socket link). This is not tested on two nodes: the scheduler decides
  where the reader threads run. On the one-node development machine an 8 GB file (NVMe, evicted first) loaded in
  1.85-1.94 s with the parallel readers against 1.88-2.92 s with one, so it costs nothing there.
  `numactl --interleave=all` remains the reliable way to spread the pages. Try `numactl --interleave=all rustingstrata serve ...` against
  `numactl --cpunodebind=0 --membind=0 ... --threads <cores of node 0>`. Choose the second only if the model fits in
  the RAM of one node. Drop the page cache (`echo 3 > /proc/sys/vm/drop_caches`) between the two runs so the second
  run reads the file again under its own policy.
- **`STRATA_DS_CHUNK`.** A larger prefill chunk gives each routed expert more tokens. The 4-token CPU kernels then
  read each weight row once for four tokens. With 384 experts and 6 used, a chunk of 512 gives each expert about 8
  tokens. A chunk of 2048 gives about 32 tokens, if the scratch memory fits.
- **`STRATA_DS_CPU_SHARE`.** Leave it unset. The engine adapts it per layer from the measured CPU and GPU times.
  Set it only to test a fixed split.
