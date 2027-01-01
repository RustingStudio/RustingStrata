# V100 results

Tesla V100-SXM2-32GB, driver 580.178.04, Vulkan 1.4.312, NVRTC 12.9, CachyOS.
Reference model `Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf` (10240/10240 experts resident,
100 % hit rate, 0 cache swaps) unless noted. Bench protocol:
`tools/bench_v100.sh` -> `rustingstrata bench --pp 512,4096,32768 --tg 128 --reps 3 --ctx 32896`,
mean of 3 reps with min-max. This file records the final measurements and the device quirks.

## Speed

Same window, both backends, one process per arm:

| depth | CUDA | Vulkan | CUDA lead |
| --- | ---: | ---: | ---: |
| prefill 512 | 2127.5 | 766.5 (steady ~775) | 2.78x |
| prefill 4096 | 2945.7 | 1418.4 | 2.08x |
| prefill 32768 | 2369.8 | 521.7 | 4.54x |
| decode @512 | 129.4 | 124.2 | +4.2 % |
| decode @4096 | 125.1 | 118.7 | +5.4 % |
| decode @32768 | 110.6 | 95.8 | +15.4 % |

Vulkan prefill being several times slower than CUDA on this card is expected:
sm_70 has no int8 tensor cores and Vulkan has no cooperative matrices here.
Volta tensor cores (`mma.sync.m8n8k4`) carry the CUDA prefill GEMM and attention;
`STRATA_GEMM_FMA=1` selects the CUDA-core fallback.

llama.cpp reference (same card, `llama-server`, `cache_prompt: false`, temp 0):

| Model | prompt | prefill | decode |
| --- | --- | --- | --- |
| Qwen3.6-35B-A3B Q2_K_XL | 416 tok | 496 tok/s | 101.9 tok/s |
| Qwen3.6-35B-A3B Q2_K_XL | 1261 tok | 1243 tok/s | 101.9 tok/s |
| Qwen3.6-35B-A3B Q2_K_XL | 2941 tok | 1352 tok/s | 99.3 tok/s |
| Qwen3.8-27B Q4 (production logs) | 1092 / 4381 tok | 292 / 491 tok/s | ~49-53 tok/s |

Dense Qwen3.8-27B-UD-Q4_K_XL on Vulkan (no tensor cores for this shape):
prefill 317.9 tok/s @512, 291.1 @4096; decode 27.6 / 26.6 tok/s.

Long context, CUDA, `--kv q8`, Qwen3.8-27B (`--ctx 262272`, KV 8708 MB at 256k):
prefill 104.3 tok/s @32768, 79.5 @65536, 53.9 @131072 (decode 25.0 / 22.0 / 17.8).
A 256k prefill needs roughly 100-120 minutes on the FMA-era build and was never
completed on this card.

## Parity

20 prompts x 32 greedy tokens = 640 positions, `--llama-numerics --fixed-experts`,
reference llama.cpp 0.9.0-dev b12110 (CUDA build, flash attention disabled by the
build; `-fa auto` resolves to disabled on this card):

| backend | strict | either mode | llama.cpp self-agreement | verdict |
| --- | ---: | ---: | ---: | --- |
| CUDA | 630/640 = 98.44 % | 636/640 = 99.38 % | 630/640 = 98.44 % | PASS (bar: 634/640 either) |
| Vulkan | 625/640 = 97.66 % | 629/640 = 98.28 % | 630/640 = 98.44 % | documented deviation |

The Vulkan run repeats position-identical, so the gap is not placement or
scheduling noise; the cause is the Vulkan int8 GEMM, see below. Artifacts:
[parity/cuda-sm70.json](parity/cuda-sm70.json), [parity/vk-sm70.json](parity/vk-sm70.json),
summary in [parity/cross-backend.json](parity/cross-backend.json).

## Device quirks

- Chunked prefill on Vulkan once ended every run with
  `Xid 13 SKEDCHECK18_L1_CONFIG_TOO_SMALL` and a lost device; fixed by the
  shared-memory accounting (`gemmi_dp` preflight). Not an ECC failure mode —
  no Xid appears in any measurement window in this file.
- sm_80 `mma` and `cp.async` do not exist on sm_70. The CUDA backend needs its
  sm_70 port; the missing `cp.async` is the main reason decode cannot reach the
  HBM roofline (see below).
- Vulkan `maxComputeSharedMemorySize` is 49152 B and `gemmi_dp` sits exactly at
  that limit (accepted by the preflight). CUDA sm_70 opts into 98304 B (96 KiB)
  dynamic shared memory per block with no reserve.
- This driver's Vulkan f16 GEMM (`OpFConvert`) truncates f16 inputs toward
  zero, where CUDA `__float2half` rounds to nearest even: up to ~6e-4 relative
  difference on synthetic inputs. Recorded, not asserted, by `tests/kernels.rs`.
- GGUF type matrix (`tests/kernels.rs::vulkan_type_matrix`, raw native kernels):
  22/23 types pass, 0 fail; F16 is unsupported (no shader path, the loader
  uploads it as F32). Q4_0/Q5_0 upload as Q8_0 on this path.
- 22/23 types also pass on the CUDA side; sm_70 CUDA has no int8 prefill GEMM
  (`Backend::mmq` is false), so prefill runs the f16 `gemm_*` path there.

## Decode ceiling

Roofline: 2 x 877 MHz x 4096 bit / 8 = 898.0 GB/s HBM2. The per-token byte
budget of the reference model is 1731.3 MB (attention/SSM 41.2 %, routed experts
19.0 %, lm head 16.5 %), so 518.7 tok/s at 100 % and 440.9 at the 85 % target.
Measured decode is 123.7 tok/s = 214.2 GB/s = 23.9 % of roofline, and that is
structural, not a knob:

- 56-96 registers per thread pin the SM to 4x256-thread blocks (50 % occupancy)
  at any block size — a block-size sweep moved almost nothing.
- Without `cp.async`, the only in-flight bytes are 8 B per lane per super-block;
  50 % occupancy cannot hide the remaining latency.
- Even the lm head (286 MB, large enough to amortize launch cost) streams at
  ~53.6 %. Reaching 85 % needs more independent loads per lane and fewer
  per-row shuffles — a kernel restructuring, not a launch-shape knob.

## Flags and limits on sm_70

`--kv q8` halves the KV cache (341/642 MB at 32896 tokens) at equal speed
(−0.3…+0.2 % throughput, inside rep spread). `serve --parallel 4` aggregates
1.67x over one request (112.4 -> 187.2 tok/s). Partial expert residency works:
`STRATA_EXPERT_MB=6000` runs 6117/10240 resident, 98.3 % hit rate, 594 swaps,
no hang or trap.

`--mtp` on Qwen3.8-27B-UD-Q4_K_XL (the reference model has no draft head; not
comparable with the tables above), same prompt, four runs:

| drafts/step | prefill 512 | decode | accepted |
| ---: | ---: | ---: | ---: |
| 0 | 377.1 | 28.7 | — |
| 1 | 370.7 | 41.5 | 96.9 % |
| 2 | 372.9 | 47.1 | 94.4 % |
| 3 | 372.1 | 46.5 | 92.2 % |

Best k = 2, +64 % over plain decoding. Acceptance falls over longer free-running
chains (40/72 on a 64-token `generate`).

Unsupported combinations all name the flag(s); no silent fallback:

| command | behavior |
| --- | --- |
| `bench --kv q8 --llama-numerics` | exit 1: q8 attention reads f16 KV, by design |
| `serve --parallel 0` / `256` | exit 1: 1 to 255 slots |
| `serve --parallel 4 --mtp 1` | serves without MTP drafts, exit 0 |
| `generate --mtp 1` on a headless model or without `--gpu` | decodes without drafts, exit 0 |

## Dense model against llama.cpp

The file was an anonymised dense 27B-class GGUF with an MTP head, so it cannot
be re-downloaded and these two rows are a shape, not a comparison you can repeat. natural ~423-token prompt,
greedy, 128 tokens, `ctx 4096`; two consecutive runs per config:

| engine | config | prefill | decode | accepted |
| --- | --- | ---: | ---: | ---: |
| strata | MTP off | 408.6–409.4 | 30.5 | — |
| strata | MTP 2 | 402.5–403.4 | 37.7 | 55.7 % |
| strata | MTP 3 | 394.7–400.6 | 33.8 | 47.5 % |
| llama.cpp | no speculative | 481.3 | 37.3 | — |
| llama.cpp | draft-mtp + ngram | 411.9 | 52.6 | 55.8 % |

llama.cpp leads this dense model on prefill (+18 %) and decode (+22 % plain,
+39 % with both speculative modes at the same acceptance rate). This is one
card's view, not an A/B against a tuned llama.cpp build.

## Vulkan int8 GEMM parity gap

The Vulkan prefill failure and the parity gap share one root cause: the int8
GEMM (`gemmi_dp`), not attention. Forcing the f16 path (`STRATA_MMQ=`) makes
`prefill_matches_reference` pass (argmax 4938 = CPU). But a blanket f16 fallback
costs −20.7 % prefill at 4K and −43 % at 512, below the recorded Vulkan
baseline, so closing the gap needs a per-type ablation or an int8 accuracy fix.
On the CUDA side, the residual strict misses are two tensor-core summation-order
positions confirmed by the `STRATA_GEMM_FMA=1` arm.

## Numerical consistency registry

The full legitimate-difference registry (int8-vs-f16 GEMM, f16 round-vs-trunc,
summation order, no cooperative matrices, q8 KV, expert slot layout,
either-mode ambiguity) with isolating arms lives in `tools/consistency.py`;
its committed summary is [parity/cross-backend.json](parity/cross-backend.json).
Measured magnitudes on this card: 3.17e-3..4.08e-3 relative L2 int8-vs-f16 GEMM,
5.41e-4 f16 conversion, 3.0e-5..7.3e-5 cross-backend prefill attention, decode
attention bit-identical, 1.55e-3..2.06e-3 q8-vs-f16 KV. Unexplained
divergences: 0 of 640.

## Reproduce

See the [original run log](archive/V100-results.md) for historical settings.
Build the release binary and start llama-server with the same model for
[the reference pass](../dev/compare-engines.md#check-the-same-token-ids).
Run both parity commands below to generate fresh inputs. The committed
per-backend summaries omit the per-position `argmax` arrays that
`consistency.py` needs.

```sh
M=/path/to/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf
tools/bench_v100.sh "$M" cuda      # appends to docs/results/v100-runs.md
tools/bench_v100.sh "$M" vulkan
tools/knob_matrix_v100.sh --model "$M"  # flag/knob matrix, --dry-run to preview
python3 -I tools/parity.py "$M" --extra "--gpu --backend cuda   --llama-numerics --fixed-experts" --tag cuda-sm70
python3 -I tools/parity.py "$M" --extra "--gpu --backend vulkan --llama-numerics --fixed-experts" --tag vk-sm70
python3 -I tools/consistency.py --cuda target/parity-result-cuda-sm70.json \
  --vulkan target/parity-result-vk-sm70.json --cuda-tag cuda-sm70 --vulkan-tag vk-sm70 \
  --out target/cross-backend.json
```
