# Experimental Looped-Qwen4 on CUDA

Loop mode lets a Qwen4-35B-A3B GGUF spend more compute on each token without a second copy of its base weights. A local trained adapter mixes the hidden states between passes through layers 12–27. T=2 runs those layers twice and T=3 runs them three times. Each pass keeps its own attention and recurrent state. The existing CPU/GPU expert placement still applies.

This pilot compared T=1, T=2 and T=3 on 153 identical tasks per depth, for 459 scored task attempts. T=3 passed more LiveCodeBench tasks in this sample. The uncertainty interval includes zero. T=1 delivered the most successful tasks per inference hour in every suite.

## Try the experimental CUDA path

Qwen4-35B-A3B loop mode requires a single CUDA device and one slot. Both GGUF shards belong in the same directory. Download the pinned adapter and select the matching depth.

```powershell
hf download sliderforthewin/Looped-Qwen4-35B-A3B --revision 7b08957d6bf36562a825e3c248285c37f6c361b6 --include "sushi/default_t*/*" --local-dir adapters
cargo build --release --locked
$gguf = 'C:\models\Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
target/release/rustingstrata serve --model $gguf --gpu --backend cuda --parallel 1 --mtp 0 --threads 6 --ctx 4096 --kv q8 --loop-adapter adapters/sushi/default_t2 --loop-depth 2
```

For T=3, use `adapters/sushi/default_t3` and `--loop-depth 3`. For stock T=1, omit the loop options. Loop mode requires a context length divisible by four and within the model's trained limit. The server rejects calibration requests in loop mode because the calibrator measures stock inference. [Compatibility](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/compatibility.md)

## Baseline setup for the historical runs

The quality pilot and long-context measurements below used the named experimental revisions on upstream base `90be912b`. The 128K tool-call retest identifies its own engine revision. The short speed run used upstream base `e24b563c`. The follow-up verifies correctness with the reply-cache change in upstream `4ec43e1`.

All depths used Qwen4-35B-A3B UD-Q4_K_M with Q8_0 KV on a Windows workstation with an RTX 4070 Ti 12 GB. The RustingStrata build was `56176f45`, with six CPU threads, one slot, a 131,072-token context capacity, a prefill chunk size of 4,096 and MTP disabled. Each depth ran alone on the GPU. T=1 used the stock path. T=2 and T=3 used the pinned Sushi adapters for their respective depths. Generation was greedy with the same request and output budget within each suite. The published manifest records the selected IDs, pinned revisions and hashes. [Run manifest](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/results/reasoning-q8-manifest.json)

| Suite | Selection and scoring |
| --- | --- |
| MATH-500 | 30 tasks, six per difficulty level. Math-Verify compared the final boxed answer with the reference. Output cap of 2,048 tokens. |
| MuSR | 30 tasks, ten per category. Scored the final answer letter. Output cap of 1,024 tokens. |
| LiveCodeBench | 15 medium and 15 hard tasks from the January–April 2025 data shard. The pinned evaluator ran public and private tests in an isolated container. Output cap of 4,096 tokens. |
| BFCL Multi-Turn Base | 15 selected cases, evaluated with the official scorer using the RustingStrata OpenAI-compatible API. Output cap of 1,024 tokens per call. |
| RULER | 48 cases, eight each for variable tracking and multi-query retrieval at approximately 32K, 64K and 128K. The multi-query variant uses a synthetic noise haystack. A task passed when the response contained every expected value. Output cap of 128 tokens. |

## First-attempt accuracy

| Suite | T=1 | T=2 | T=3 |
| --- | ---: | ---: | ---: |
| MATH-500 | 28/30 | 28/30 | 28/30 |
| MuSR | 18/30 | 19/30 | 20/30 |
| LiveCodeBench | 6/30 | 5/30 | 9/30 |
| BFCL Multi-Turn Base | 8/15 | 8/15 | 9/15 |
| RULER | 48/48 | 48/48 | 48/48 |

Each comparison below counts gains and losses on the same items, followed by the change in accuracy and a paired 95% task-bootstrap interval in percentage points.

| Suite | T=2 vs T=1 | T=3 vs T=1 | T=3 vs T=2 |
| --- | --- | --- | --- |
| MuSR | +4 / −3, +3.3 [−13.3, +20.0] | +3 / −1, +6.7 [−6.7, +20.0] | +3 / −2, +3.3 [−10.0, +16.7] |
| LiveCodeBench | +2 / −3, −3.3 [−16.7, +10.0] | +5 / −2, +10.0 [−6.7, +26.7] | +5 / −1, +13.3 [0.0, +30.0] |
| BFCL Multi-Turn Base | 0 / 0, 0.0 [0.0, 0.0] | +2 / −1, +6.7 [−13.3, +26.7] | +2 / −1, +6.7 [−13.3, +26.7] |

All depths passed the same 28 math tasks and all RULER tasks. The RULER selection reached the accuracy ceiling at all three lengths. The observed ties apply to this sample. On the 15 hard LiveCodeBench tasks, the counts were 0, 1 and 3 at T=1, T=2 and T=3 respectively. [Per-group and paired results](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/results/reasoning-q8-t1-t2-t3.json)

## Speed and output budgets

| Suite | Inference minutes, T=1 / T=2 / T=3 | Successes per inference hour, T=1 / T=2 / T=3 | Responses ending at the token cap, T=1 / T=2 / T=3 |
| --- | ---: | ---: | ---: |
| MATH-500 | 4.4 / 5.0 / 5.6 | 382.9 / 334.6 / 298.7 | 1 / 0 / 0 |
| MuSR | 3.6 / 4.7 / 7.4 | 300.4 / 243.6 / 161.5 | 1 / 0 / 0 |
| LiveCodeBench | 8.4 / 12.2 / 13.1 | 42.7 / 24.7 / 41.3 | 4 / 5 / 2 |
| BFCL Multi-Turn Base | 4.7 / 6.1 / 8.0 | 102.3 / 78.6 / 67.4 | — |
| RULER | 38.1 / 52.5 / 73.9 | 75.6 / 54.9 / 39.0 | 8 / 11 / 13 |

Single-response suites use elapsed request time, including prefill and decode. BFCL uses the sum of model call latencies within each case. At 128K, median RULER response times across the 16 matched requests were 87.6, 120.6 and 178.3 seconds. A response could receive RULER credit at the cap if it already contained all expected values.

## Earlier speed and quality measurements

| 128K synthetic benchmark, F16 KV | Upstream T=1 | Feature T=1 | Feature T=2 | Feature T=3 |
| --- | ---: | ---: | ---: | ---: |
| Prefill, tokens/s | 1585.0 | 1624.4 | 1119.9 | 832.7 |
| Decode, tokens/s | 81.2 | 83.9 | 57.0 | 40.5 |

A separate Q8_0 streaming code test at 130,944 input tokens measured 78.0 and 54.3 decode tokens/s at T=1 and T=2, with KV allocations of 1,360 and 1,904 MiB. HumanEval+ scores for these modes were 137/164 and 139/164. T=3 with Q8_0 reached 48.6 decode tokens/s in the separate 128K synthetic run and 33.8 at 256K. Across the separate F16 HumanEval+ runs, the three depths passed 142, 140 and 141 of 164 tasks. [Speed records](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/benchmarks.md) · [Earlier quality evaluation](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/quality-evaluation.md)

## Repeated tool calls at 128K

Engine `0374b783` replayed four selected conversations from the earlier T=3 F16 stability run on the same Windows RTX 4070 Ti workstation and UD-Q4_K_M model revision `85a51187d937d87d799be9a10fa30732ee31432c`. Each replay supplied the same saved first assistant call, a successful tool result and a request to call the tool again. The input was 130,720 to 130,753 tokens. The API check required a single structured `record_marker` call with the exact marker. Each Q8_0 follow-up reused 130,654 or 130,655 input tokens and had a 128-token output cap. [Earlier stability run](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/results/stability-t3-f16.json)

| Q8_0 mode | Correct repeated calls | Median first-turn latency | Median cached follow-up latency |
| --- | ---: | ---: | ---: |
| T=1 | 0/4 | 82.30 s | 2.13 s |
| T=2 | 1/4 | 114.23 s | 1.59 s |
| T=3 | 3/4 | 150.38 s | 2.27 s |

All three modes missed the call in case 0. T=2 also passed case 11, and T=3 passed cases 5, 11 and 12. This selected sample contains two historical successes and two historical failures. The reported latencies include prefill and decode and reflect different numbers of generated tokens.

| T=3 diagnostic for case 0 | Output cap | Warm prefix, 130,654 cached | Cold prefix, zero cached |
| --- | ---: | --- | --- |
| Q8_0 | 128 | No call, end turn at 53 tokens | No call, end turn at 33 tokens |
| Q8_0 | 256 | No call, end turn at 8 tokens | No call, end turn at 58 tokens |
| F16 | 128 | No call, cap reached at 128 tokens | No call, end turn at 94 tokens |

The 130,753-token input leaves 319 output positions, so the larger Q8_0 cap was 256. The failure persisted without prefix reuse and at both KV precisions. Warm and cold requests produced different API response text in each pair. This check observes API output and leaves the cause of those differences unresolved. F16 at the larger cap was unmeasured.

## Validation and limitations

The pinned BF16 reference picked the same next token as CUDA after a 39-token input at all depths. The T=3 CUDA replay reproduced every logit after restoring a 130,654-token prefix. In the 127-minute server test at T=3 and 128K, 14 of 21 cycles missed the expected repeat tool call. The cause is unresolved. [Correctness evidence](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/correctness.md) · [Reference fixture generator](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/tools/looped_qwen4/adapter_fixtures.py)

The small selections, one greedy attempt per item and specific hardware and quantization limit generalization. The BFCL result measures these short multi-turn scenarios. The separate 128K stability run still recorded missed repeat tool calls. [Known limitations](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/known-limitations.md) · [Earlier speed runs](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/benchmarks.md)

## Implementation references

RustingStrata is by Vasyl Trefilov and the repository's distribution terms are in [LICENSE.md](../../LICENSE.md). The native adapter code follows Jason Titus's Open-Channel v4 controller and adapter export. Sushi's run of the same weights informs the compact path and per-pass cache layout. Both reference repositories carry MIT license notices. The pinned adapter model card declares MIT. The GGUF export carries Apache-2.0. Model weights and adapter files are separate downloads. [loopedqwen-next at 8288d80](https://github.com/jasontitus/loopedqwen-next/tree/8288d80a2ae6c81ce73a7fc45cfa6f6723b5f2fe) · [Sushi at 276492c](https://github.com/beamivalice/sushi/tree/276492cdd50a3ad1a683af54122ff22de1bf07fb) · [Adapter revision](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/tree/7b08957d6bf36562a825e3c248285c37f6c361b6) · [GGUF license](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/LICENSE)

## Short CUDA benchmark on upstream base `e24b563c`

This run used engine `d4142118` (upstream `e24b563c`), a locked Cargo release build (rustc 1.100.0) with the repository's native CPU flags, Windows 11, an i5-14600KF, 64 GB RAM and an RTX 4070 Ti 12 GB (driver 616.56, NVRTC 13.1). The UD-Q4_K_M GGUF revision was `85a51187d937d87d799be9a10fa30732ee31432c`. T=2 and T=3 used the corresponding Sushi bundles from the adapter revision above. Each process used one GPU, six CPU threads, Q8_0 KV, a 4,096-token context and MTP off. The built-in prose workload used 256 input tokens and generated 32 tokens. The table gives the engine's mean and range across five repetitions per depth.

| Tokens/s, mean (min–max) | T=1 | T=2 | T=3 |
| --- | ---: | ---: | ---: |
| Prefill | 958.6 (692.0–1110.0) | 881.9 (521.0–1004.1) | 673.3 (487.4–755.2) |
| Decode | 99.2 (96.6–100.6) | 75.6 (74.0–76.1) | 59.3 (57.8–59.8) |

To repeat the timing with the same model and adapters, run from the repository root after the setup above. The JSON files contain the per-depth summaries.

```powershell
foreach ($depth in 1, 2, 3) {
    $loopFlags = @()
    if ($depth -gt 1) {
        $loopFlags = @('--loop-adapter', "adapters/sushi/default_t$depth", '--loop-depth', "$depth")
    }
    target/release/rustingstrata bench --model $gguf --gpu --backend cuda --arena --prefill-cpu --threads 6 --kv q8 --mtp 0 --ctx 4096 --chunk 256 --vram-margin 512 --pp 256 --tg 32 --reps 5 --json-out "q8-t$depth.json" @loopFlags
    if ($LASTEXITCODE) { throw "Benchmark failed at T=$depth" }
}
```

**Initial CUDA correctness check on this build.** The compact T=2 and T=3 adapters matched the FP32 operator fixtures (largest absolute errors 2.86e−6 and 1.91e−6). All three depths reproduced logits exactly after checkpoint restore, reset, split prefill, cache branching and 1,024-token prefix replay. All three then failed the last assertion of the same test. A fresh 40-token prefill and a 39-token prefill followed by decode produced different logits (maximum absolute differences 0.597, 0.726 and 0.754 at T=1, T=2 and T=3). The incremental path selected token 279 at every depth, matching the archived BF16 reference for this input. The source of the full-logit difference remains open. To reproduce, set `STRATA_LOOP_GGUF` to the first GGUF shard and `STRATA_LOOP_BUNDLES` to the adapter root, then run `cargo test --release --locked --test loop_state -- checkpoint_and_reset --ignored --test-threads=1` on an exclusive CUDA device.

## Retest after upstream reply caching

The Windows 11 release build of engine `73506b6` incorporates upstream `4ec43e1`. On the same RTX 4070 Ti and UD-Q4_K_M GGUF described above, CUDA passed all six combinations of T=1/2/3 and F16/Q8_0 KV. Each case used 1,040 context positions and a 16-token prefill chunk. Checks covered reset, checkpoint restore, split prefill, prefix branching, owner isolation and eviction, and 1,024-token prefix reuse. New checks validated reuse of all fed reply tokens on the next turn and restoration of the shorter history when the reply changes. All these state comparisons were bit-for-bit against the same execution schedule. The compact T=2/T=3 operators also passed the reference fixture tests, and the loader accepted all four pinned bundles and rejected depth mismatches.

The earlier comparison of 39+1 tokens with a 40-token prefill required exact agreement across different execution paths. In the retest, feeding token 314 through the scalar path after restoring the same checkpoint matched decode bit-for-bit. A single token going through the batched prefill path from that checkpoint produced different logits, comparable to the full-prefill differences below. CUDA batched prefill uses matrix-matrix projections and decode can use matrix-vector projections. The test checks finite logits, records the differences and checks the two greedy decisions against the pinned BF16 trace (314 then 279). The 39-token prompt selected token 314 at every depth and cache format. Both routes selected 279 after feeding token 314. Full-distribution parity remains open. [BF16 trace results](https://github.com/rislanov/RustingStrata/blob/fe4ebe371eda1e7bdb6f52961b349d5a567fcff8/docs/looped-qwen4/results/bf16-scalar-40.json)

| KV cache | T=1 max absolute / RMSE | T=2 max absolute / RMSE | T=3 max absolute / RMSE |
| --- | ---: | ---: | ---: |
| F16 | 0.694900 / 0.120197 | 0.684539 / 0.129777 | 0.640801 / 0.126877 |
| Q8_0 | 0.524009 / 0.080774 | 0.530946 / 0.089746 | 0.487911 / 0.097879 |

To repeat the state tests, set `STRATA_LOOP_GGUF` to the first GGUF shard and `STRATA_LOOP_BUNDLES` to the adapter root. Set both `STRATA_KV_K` and `STRATA_KV_V` to `f16` or both to `q8`. Run `cargo test --release --locked --test loop_state -- checkpoint_and_reset --ignored --test-threads=1 --nocapture` with the CUDA device reserved for that run. The historical performance, quality, and 128K stability figures remain tied to their reported engine revisions.
