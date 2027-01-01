# Environment variables for tests and tuning

Developer- and tuning-tier variables. Behavior-visible flags and the common variables are documented
where the feature is ([USAGE.md](../USAGE.md), [MODELS.md](../MODELS.md),
[HIP.md](../HIP.md#switches), [SUPPORTED_GPUS.md](../SUPPORTED_GPUS.md#switches-for-testing)); this page is the
long tail, and where a row also appears in a user guide it stays there too — a guide is where you look first.

| Name | What it does |
|---|---|
| `STRATA_CUDA_QSA_GATHER=N` | CUDA-only opt-in: from prompt position N on, eligible QSA selected cells use the gather kernel instead of masked attention. `65536` is a measured starting threshold for Qwen4 GSQ on Ampere; `auto` resolves the model's `idx_top_k` times `STRATA_CUDA_QSA_GATHER_FACTOR` (default 50) with checked arithmetic and keeps gather off on a missing top-k or overflow. All stored KV formats, TurboQuant included. Numerics and the two parity tests: [internals.md](internals.md#cuda-qsa-gather-numerics) |
| `STRATA_NEMO_NOFP8` | `1` keeps NemoChonk Nano's FP8-grid BF16 matrices as BF16 (no MXFP8 repack at load) |
| `STRATA_NEMO_FP8` | `1` or `2` rounds NemoChonk Nano's BF16 matrices to MXFP8 at load |
| `STRATA_NEMO_FAST` | `1` enables the experimental NemoChonk Nano GPU paths. The rest of the `STRATA_NEMO_*` variables are the mechanism inventory in [internals.md](internals.md#nemochonk-nano-gpu-paths). |
| `STRATA_NEMO_CHUNK` | Prompt chunk in tokens for NemoChonk Nano; goes before `--chunk` |
| `STRATA_DS_CHUNK` | Prompt chunk in tokens: default 1024 for Hy4-flash, Kolibri 1.1 and GigaChat 4, 512 for DeepSeek. Inkling 2: 2048 on one card, 512 on several |
| `STRATA_GLM_CHUNK` | Prompt chunk for GLM, default 512 |
| `STRATA_G4_CHUNK` | Prompt chunk for Gemma 4, default 256. 1 is token by token. With `STRATA_G4_RESIDENT=1` it also sizes the prefill scratch on the card |
| `STRATA_G4_PROF` | `1` prints the prefill and decode times of Gemma 4 |
| `STRATA_G4_RESIDENT` | `1` runs Gemma 4 prefill and decode on the card with an expert pool ([details](../MODELS.md#run-the-whole-model-on-the-card-experimental)) |
| `STRATA_G4_LAYERS` | Gemma 4 runs only the first N layers, on the host and the resident path. For tests on a card that cannot hold the model |
| `STRATA_G4_DUMP` | Directory: Gemma 4 appends the per-layer hidden states (`attn_out`, `ffn_mlp`, `ffn_moe`, `l_out`, ...) there as raw f32. The host path then takes the prompt one token at a time; the resident path keeps its chunks, writes a row per token, and syncs after each point. `STRATA_G4_CHUNK=1` gives the one-token path |
| `STRATA_G4_LOGITS_DUMP` | File: Gemma 4 appends every logit row it returns as raw f32 |
| `STRATA_DS_PROF` | `1` prints prefill timings |
| `STRATA_DS_CPU_SHARE` | Share of the missed experts that the CPU takes. 0 sends every expert to the GPU |
| `STRATA_FIXED_EXPERTS` | Same as `--fixed-experts` |
| `STRATA_DS_DEVICE` | `0` runs a decoded token of Inkling 2 on the host |
| `STRATA_DS_LFU`, `STRATA_DS_NOEVICT` | Expert cache policy, dead: nothing measurable changed on Hy4-flash. Do not tune with these. |
| `STRATA_KOL_CPU_ATTN` | `1` keeps the attention of a Kolibri 1.1 prompt chunk on the CPU |
| `STRATA_GIGA_CPU_ATTN` | `1` runs the attention and the indexer of GigaChat 4 on the CPU |
| `STRATA_Q4K_X8` | `0` turns off the 8-row CPU kernels for Q4_K and Q6_K experts |
| `STRATA_NO_PAGEOUT` | `1` keeps uploaded experts in the page cache |
| `STRATA_BENCH_LAYER` | Layer of the ignored test `gemm_expert_throughput` in `tests/kernels.rs` |
| `STRATA_HY41_MODEL` | First AngelSlim Hy4.1-flash shard for the tokenizer and metadata test |
| `STRATA_QWEN4_TOKENIZER`, `STRATA_HY4_MODEL`, `STRATA_INKLING2_MODEL` | Files for `tests/qwen4_tokenizer.rs`, `tests/hy4_forward.rs` and `tests/inkling2_forward.rs` |

The model-specific name wins if both names are set.

| Shared name | Model-specific names | Meaning |
|---|---|---|
| `STRATA_DUMP` | `STRATA_DS_DUMP`, `STRATA_GLM_DUMP`, `STRATA_G4_DUMP` | Directory for tensor dumps on models with these hooks. Dumping can change prefill chunking. |
| `STRATA_FORCE` | `STRATA_GLM_FORCE`, `STRATA_G4_FORCE` | File of comma-separated token IDs for teacher forcing. |
| `STRATA_TOP5` | `STRATA_GLM_TOP5`, `STRATA_G4_TOP5` | Print the top five log probabilities each step when set, including when set to 0. |
| `STRATA_SPEC` | `STRATA_MUSE_SPEC`, `STRATA_RAON_SPEC` | Set to 0 to disable drafting in Muse or Raon. |

| Variable | What it does |
|---|---|
| `STRATA_VK_F16_ACC=1` | Experimental FP16 partial sums for Vulkan `gemm_f_mm`. This can change logits. Disabled with `--llama-numerics` or without shaderFloat16. |
| `STRATA_CUDA_BLAS=1` | Try cuBLAS on Ampere and newer for dense prefill chunks of at least 1024 tokens (BF16) or 2048 tokens (Q4_0, Q4_K, Q5_K, Q6_K, Q8_0). Uses FP16 inputs and FP32 accumulation, which can change greedy tokens. Reserves 128 MiB of scratch per active CUDA backend plus cuBLAS overhead. Falls back to native kernels if cuBLAS or scratch is unavailable. Leave unset for parity. Disabled with `--llama-numerics`, `STRATA_MMQ` or kernel profiling. |
| `STRATA_KPREFILL=1` | Reuse packed tiles and batch short tails in supported CPU K-quant prefill kernels. |
| `STRATA_Q8O=1` | Try Q8_0 activation kernels for CPU experts. This can change greedy tokens. Leave it unset for parity checks. |
| `STRATA_VK_ATTN_ADAPTIVE=1` | Size Vulkan prefill attention slices from measured GPU timings. |
| `STRATA_VK_ATTN_DOTK=1` | Quantize queries for int8 dot products in supported Vulkan prefill kernels. This can change greedy tokens. Leave it unset for parity checks. See [SUPPORTED_GPUS.md](../SUPPORTED_GPUS.md#amd-gpus). |
| `STRATA_VK_FAST_SUM=1` | Use native subgroup sums on Intel Vulkan. This changes rounding. `--llama-numerics` disables it. |
| `STRATA_VK_F16_TRUNC=1` | Only `tests/kernels.rs` reads this. It makes the reference round f16 values toward zero for Vulkan drivers that do so. Any value enables it, including `0`. Unset it to turn it off. It has no effect on inference. |
| `STRATA_ATT_GQA_MIN=N` | GPU decode attention switches to its long-context kernel at position N (default 2048; 0 = always). A test for drivers that print garbage from about 2048 tokens on. On AMD cards with the AMD driver (not RADV) decode never switches to the long-context kernel; setting this variable turns that off. |
| `STRATA_QSA_STATS=1` | Log each QSA prefill chunk by first layer and position. `gather_layers` counts layers that invoked gather. `gather_chunks=X/Y` counts chunks with at least one such layer out of all chunks on that part since load. Take differences around a request to exclude warm-up. |
| `STRATA_CUDA_QSA_GATHER=N`, `STRATA_CUDA_QSA_GATHER=auto` | CUDA QSA prefill only: from prompt position N on, eligible selected cells go through the gather kernel instead of the tile sweep. Unset or `0` keeps masked attention. `auto` resolves the model's QSA `idx_top_k` times `STRATA_CUDA_QSA_GATHER_FACTOR`; a missing top-k or overflow keeps gather off. Experimental, measure other models and GPUs before use. |
| `STRATA_CUDA_QSA_GATHER_FACTOR=N` | The `auto` multiplier (default 50), read only when the gather threshold is `auto`. A numeric threshold keeps precedence. |
| `STRATA_CHUNK_MIN=N`, `STRATA_CHUNK_MAX=N` | `--chunk dynamic`: tokens the buffer holds at rest (default 256, at most `--ctx`) and the most it grows to for a prompt (default 16384, at most `--ctx`); values under 64 are ignored. A longer prompt is prefilled in several passes, and more of them when the host buffer caps the growth. |
| `STRATA_STAGE_EARLY=N`, `STRATA_STAGE_EARLY_SCALE=1` | Prefill (HIP): copy up to N of the next layer's predicted missed experts on a copy queue of their own while its attention or DeltaNet runs; with `_SCALE`, N is the window at a 16384-token chunk and shrinks with the chunk. `448` with `_SCALE` gave +5 % prefill on Qwen3.8-Flash-Next with `--chunk dynamic` (8K and 32K); without `_SCALE`, 448 slowed a `--chunk 4096` run by 4-6 %. Unset: no early copies on HIP. |
| `STRATA_CPU_PREFILL_CHUNK` | Tokens per `--fast-cpu` prefill chunk (default 32). |
| `STRATA_CPU_SHARED_INT=1` | `--fast-cpu`: the shared integer path also for the Q and IQ types with their own kernels. |
| `STRATA_PTQ1_REPACK=0` | Keeps the file's PTQ1_0 layout: no RAM copy, slower. |
| `STRATA_AVX512=1` | AVX-512 kernels for CPU experts, in a build for a CPU with AVX-512 VNNI and VBMI. Not in the release binaries. Greedy output can change at a near tie. |
| `STRATA_NO_AVXVNNI=1` | Stock AVX2 K-quant kernels on a CPU that has AVX-VNNI and no AVX-512VL. `calibrate` measures both and writes `avx_vnni` to the calibration file, keeping AVX-VNNI unless the stock path is more than 2% faster (the same bar a thread count has to clear). The variable wins over the file. |
| `STRATA_AVXVNNI_VARIANT=dpwssd` | Bit-exact AVX-VNNI scale path. Unset keeps the default packed path. |
| `STRATA_TQ_F32=1` | f32 kernel for the CPU experts of trellis files (Gyro TQ2_T, TQK6, TQK7). Slower, and greedy output differs. |
| `STRATA_DFLASH_Q8=1` | Writes and reads `model-dflash-q8_0.gguf` for a converted DFlash draft. |
| `STRATA_DFLASH_RECONVERT=1`, `STRATA_DFLASH_BLOCK=N` | Converts the DFlash checkpoint again. Fixes the DFlash block size. |
| `STRATA_BATCH_MIN` | Requests decoding at once from which `--parallel` uses the batched forward. |
| `STRATA_PIPE_DECODE=1` | `--parallel` on a CUDA `--device` split: the cards decode for different requests at the same time. See [Parallel requests](../USAGE.md#parallel-requests). |
| `STRATA_VISION_CPU=1` | Keeps the image encoder on the CPU with `--gpu`. See [VISION.md](../VISION.md). |
| `STRATA_IMAGE_MIN_TOKENS=N`, `STRATA_IMAGE_MAX_TOKENS=N` | Image token budget. A smaller image is scaled up to at least N tokens, a bigger one down to at most N. See [VISION.md](../VISION.md). |
| `STRATA_VERBOSE=1` | Prints the developer lines: what the driver offers, memory details, worker counters. Add them to a bug report. |
| `STRATA_WARMUP=0` | Skips the warm-up prefill of `serve`. |
| `STRATA_PRELOAD` | `1` forces the background read of the model files, `0` turns it off. |
| `STRATA_PRELOAD_PLE=1` | Reads a separate PLE n-gram table shard sequentially into the evictable OS page cache in the background when the model and the table fit in RAM with 4 GB to spare, so decode does not wait on the drive for table rows. `--ple-rows` decides instead of it: `ram` reads the table in, `disk` and `auto` do not. |
| `STRATA_PLE_RANDOM=0` | Keeps the old rule for the n-gram table: `MADV_RANDOM` only when the model does not fit in RAM. By default the table always gets it (not when `--ple-rows ram` or `STRATA_PRELOAD_PLE` reads it in), because each row fault read a read-ahead window and pushed the prompt's rows out of the page cache. |
| `STRATA_PLE_AHEAD=0` | Does not read the n-gram table rows of a whole prompt ahead of its prefill chunks. By default a background thread pulls them into the page cache while the chunks run. |
| `STRATA_PLE_TILE=N` | Qwen3.8 Flash-Next prefill: runs the PLE block N rows at a time, so its temporaries take N rows of the prefill buffer instead of the whole chunk (about 34 % less buffer per token). With `--chunk dynamic` the saved VRAM becomes expert slots. The output is bit-identical. Default 0 (off); 1024 was the value measured. |
| `STRATA_DIRECT_ROWS` | `1` reads n-gram table rows with `O_DIRECT` on any file system, `0` never. `--ple-rows` decides instead of it: `disk` as `1`, `ram` as `0`, `auto` as unset. |
| `STRATA_HUGEPAGE=1` | Asks for huge pages on the model map. |
| `STRATA_KV_HOST=all`, `STRATA_KV_HOST=N` | The KV cache in host RAM: every attention layer, or those from block N on (counted from 0). CUDA, HIP and Vulkan (GPU reads over PCIe; no CPU decode attention). The `--kv-host` flag overrides it. See [KV cache in host RAM](../USAGE.md#kv-cache-in-host-ram). |
| `STRATA_HA_THREADS=N` | Threads of the CPU decode attention over a host-RAM KV cache. Default: every logical core. |
| `STRATA_HA_NO_STAGE=1` | Prefill reads a host-RAM KV cache over PCIe instead of a VRAM copy. |
| `STRATA_HA_MAILBOX=1` | The CPU attention waits on a spinning thread instead of a stream host function (measured the same). |
| `STRATA_HA_PROF=1` | Prints the CPU attention's time per call every 320 calls. |
| `STRATA_COLD_KEEP=1` | Marks bytes copied to VRAM reclaimable instead of dropping them from the page cache. |
| `STRATA_CUBIN_CACHE_DIR` | unset: `XDG_CACHE_HOME`/`LOCALAPPDATA`/`~/.cache` + `rusting_strata` | Directory for CUDA NVRTC cubins only; an empty value is unset. It does not move calibration, routing profiles or HIP paths. The key and the NVRTC version/architecture guards are unchanged. See [Calibration](../USAGE.md#calibration). |
| `STRATA_ADAPT_EVERY`, `STRATA_ADAPT_SWAPS` | How `serve` learns the expert placement from the reply. Default: 16 swaps every 16 tokens, or 64 every 8 when `STRATA_MLOCK_EXPERTS=1` locked the experts' pages (the log says `expert pages: locked`). |
| `STRATA_PREFILL_PROTECT=0` | Lets a prompt place experts freely. By default a prompt in `serve` moves at most 10% of the expert slots. |
| `STRATA_RESET_COUNTS=1` | Turns that `serve` behaviour on for other commands. |
| `STRATA_INKLING2_MODEL` | Path to the GGUF for `tests/inkling2_forward.rs` only. |

Inkling 2:

| Variable | Default | What it does |
|---|---|---|
| `STRATA_DS_FAST_KERNELS` | `auto` | `auto`: fast kernels only with more than one device. `1` forces them on one card, `0` off on two. |
| `STRATA_DS_PLAIN_FIRST` | unset; `chat`/`serve`/`bench` set `1` | Keeps the plain weights on GPU 0. |
| `STRATA_DS_PF_TOKENS` | 2048 one card, 512 two | Tokens of one prompt chunk (at most 2048). |
| `STRATA_DS_KV_TOKENS` | `--ctx` | KV rows GPU 0 must still be able to take before it gives up a slab. |
| `STRATA_DS_PROF` | unset | Prints `inkling2: preloaded N/24 ...` and the per-chunk profile. |
| `STRATA_DS_NO_AFFINITY` | unset | Picks the GPU per expert instead of per stacked tensor. |
| `STRATA_DS_NO_SEG_GRAPH` | unset | Does not capture the segmented decode graph. |
| `STRATA_CTRL_TILE` | follows `FAST_KERNELS` | `0` forces the per-token controllers. |
| `STRATA_DS_ATTN_OLD`, `STRATA_DS_ATTN_KP4` | off | `1` selects the old, or the four-query, attention kernels. `OLD` wins over the Q8 switches. |
| `STRATA_DS_ATTN_Q8_SHARED`, `STRATA_DS_ATTN_Q8_HD128` | on | CUDA Q8 attention kernels for head dimension 128, prefill and decode. `0` turns one off. |

Moved out of the AMD and Intel sections of [SUPPORTED_GPUS.md](../SUPPORTED_GPUS.md): kernel and queue
switches nobody needs on a first run.

| Variable | What it does |
|---|---|
| `STRATA_VK_ATTN_DOTK=1` | int8-dot QK prefill attention on the hardware 4x8 dot products: Q is quantized per query row to int8, the K cache's own codes feed the dots losslessly — one kernel, `attn_prefill_tile_dot`, whose K-mode algebra is a spec-constant branch (the exact +8 / −16 / affine-min corrections of the q4/q5/q2 paths included) — so only Q adds noise. Needs the tiled path (no cooperative matrices), a q8/q4/q2/q5 K cache (`--kv q8/q4/q2/q5`), a non-turbo V cache and head_dim 128 or 256; anything else falls back to the f16 tile. Numeric by design, so default off; one journal line (`vk attn int8-dot`) says whether it engaged. On an RX 9070 XT, 7.5x less attention time per chunk at 61K on Qwen4 with `STRATA_VK_QSA_GATHER`. |
| `STRATA_VK_NO_COOP` | No cooperative matrices. |
| `STRATA_VK_DP_OLD` | The old per-query prefill attention fallback instead of the tiled one. |
| `STRATA_VK_NO_COND` | No conditional rendering. |
| `STRATA_VK_GFX_QUEUE` | Runs on the graphics queue family, as earlier versions did, instead of a compute-only one (AMD's async compute). On the graphics queue a long prefill dispatch holds the desktop's frames back. |
| `STRATA_VK_SMEM_LIMIT=49152` | Treats the device as allowing this much workgroup shared memory. The AMD proprietary driver reports 32768 on an RX 9070 XT although the card has 64 KB, and RustingStrata raises that itself; never set it above what the card has. |
| `radv_device_coherent_memory=false` | Undoes the RADV option RustingStrata sets. RADV hides device-coherent memory on RDNA4 (RX 9000) without it. |
| `STRATA_VK_NO_FP64=1` | Runs the `_nofp64` kernels on a device that has FP64, to test them. |
| `STRATA_VK_MM=0/1` | `gemmi_mm` / `gemm_f_mm` off / on (on by default on Intel). |
| `STRATA_VK_XMX=1` | `gemm_f_xmx`: the f16 GEMM (the MoE expert matrices of the float-path types) and `attn_prefill_xmx` (`S = Q K^T`, `O += P V`, online softmax one row per subgroup, f16 KV, head_dim >= 128) on the XMX units through `VK_KHR_cooperative_matrix` (8x8x16 f16, f32 accumulate, subgroup 8). The hardware sums 16 products per operation, so the bits differ from the fma order. `STRATA_VK_NO_XMX_ATTN=1` keeps `attn_prefill_tile`. |
| `STRATA_VK_XMX_I8=1` | `gemmi_xmx`: `gemmi_mm`'s k-quant dense matrices on the XMX units (8x8x32 s8 -> s32, subgroup 8, same 512 invocations and 128x64 tile). The exact int32 sum of every scale block comes from the matrix unit and is scaled in the same order as `gemmi_mm`, so Q6_K, Q8_0 and Q3_K give the same bits; the types with a min (Q4_K, Q5_K, Q2_K) differ in the last bit of ~9 % of the outputs. |

The Intel tiled GEMMs `gemmi_mm` / `gemm_f_mm` (subgroup 8, no cooperative matrices) match `gemmi_dp` /
`gemm_f_dp` in summation order; `deltanet` runs at subgroup 16 with 2 chunks per lane (SIMD32 spills
registers) and `gemv_q` splits short matrices over several subgroups. Kernels that use `double` have
`_nofp64` variants (float-float RoPE angles, plain division for the quantizer reciprocals), built by
`tools/gen_spirv.sh` and picked at start on a device without FP64.

Profiling: `STRATA_NO_GRAPH=1 STRATA_VK_PROF=1` prints per-kernel times; `STRATA_VK_TRACE=file` writes every dispatch
of each flush (label, microseconds, gap before it, host wall clock per flush); `STRATA_VK_HOSTTIME=1` prints the time
the host waited for the GPU and worked between flushes; `STRATA_VK_STATS=1` prints the compiler statistics of every pipeline.
