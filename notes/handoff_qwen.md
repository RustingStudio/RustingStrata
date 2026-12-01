# Handoff: Qwen3.8-Flash-Next on HIP, RustingStrata vs Strata (paused 2026-11-27)

Paused in favour of the PR #129 regressions. Nothing here is committed. Everything is relative to branch
`inkling-port` at f355499.

## Setup that was compared

Qwen3.8-Flash-Next UD-IQ4_XS v3.1 (`~/models/UD-IQ4_XS-v3.1/...-00001-of-00004.gguf`, 112 GB: 60 GB experts,
50.7 GB `per_layer_token_embd` n-gram table, ~3.9 GiB dense). Both engines: HIP, ctx 131072, int8/q8 KV, VRAM margin
2048, greedy, thinking off, no drafts. Strata no-draft config: `Strata/strata-ud-iq4_xs-nodraft-128k.json`, which
needs `--spec 2` even without a drafter. RustingStrata: `serve --gpu --backend hip --ctx 131072 --kv q8 --mtp 0
--vram-margin 2048 --think false`. Client: `handoff_qwen/harness.py PORT LABEL 500 8000 32000 64000 120000` (results in `$STRATA_HARNESS_OUT` or `./harness-out`)
(streams, times on the client; the first size is the warm-up). Run only on an idle CPU: CPU load changed
RustingStrata's numbers by 10-50%.

| Prompt | Strata prefill / decode | RustingStrata prefill / decode (tok/s) |
|---:|---|---|
| 8K | 1527 / 36.8 | 474 / 18.0 |
| 32K | 2152 / 37.3 | 425 / 20.0 |
| 64K | 2224 / 40.9 | 363 / 18.9 |
| 120K | 2114 / 38.8 | 293 / 19.4 |

## Why it is slower (measured)

Prefill at 32K, `bench --pp 32768 --chunk 4096`: 80 s against Strata's 15 s. rocprofv3 kernel stats are in
`handoff_qwen/run_kernel_stats.csv`.

1. **No copy/compute overlap on HIP.** `beside`, `beside_join`, `beside_overlaps` are not implemented in
   `src/hip/mod.rs`, so the trait defaults in `src/backend.rs:168-178` run each chunk's expert staging copies in
   order with the GEMMs. Kernels are busy only 35.6 s of the 80 s. Skipping the copies (`STRATA_PF_NOCOPY`, output
   wrong) gave 895 tok/s against 435.
2. **Copies go through one host thread.** The Qwen path does not pin the model pages. `htod_on` memcpys each
   missed expert from the mmap into the pinned ring (~5.5 GB/s), about 52 GB a 4096-token chunk. Pinning the
   144 expert tensors (60.4 GB in 6.2 s) gave 532 tok/s at chunk 4096 and 746 at 16384.
3. **Pages dropped and faulted back each chunk.** `weights::fits_ram` counts the 50.7 GB n-gram table, so the model
   "exceeds RAM" and `weights::cold` MADV_DONTNEEDs every staged expert: 5.3 M minor faults a run.
   `STRATA_COLD_KEEP=1` gave +13% (432 -> 490).
4. **Prompt attention loads masked tiles.** `attn_prefill_256` is 15.7 s of the 35.6 s and grows linearly with
   depth (21 ms/call at chunk 0, 303 at chunk 7). In `attn_prefill_t` (`src/cuda/kernels.cu` ~4657-4705), the
   quantized-KV path loads every K/V tile, then computes a per-warp `skip` that only skips the math. Strata's
   `src/kernels/cuda/qsa_prompt_attn.cu` walks only each query's selected cells ("no masking, no union").
5. **Permanent prompt scratch.** It costs 1.46 GB at chunk 4096 and 5.4 GB at 16384, so a bigger chunk costs expert
   slots. Strata borrows 7.5 GiB of its expert cache only while it reads a prompt ("Plan v0.3 P5",
   `Strata/src/program/generate.cpp` ~840 and ~9795-9870). At prompt start it takes the last slots holding
   `Prefill::bytes_needed(chunk)` and uses them as the prompt buffers. It keeps at least 128 slots and lends at most
   85-90%. `--prefill auto` picks the largest chunk whose buffers can be lent, and each request lends only what its
   prompt needs. After the prompt it refills the slots from pinned RAM with queued copies and one wait.

Decode (CPU-bound: `moe_combine` waiting on the CPU worker is the largest decode item; decode attention is 3 ms and
uses QSA):

1. **Fewer slots.** 2113 expert slots against Strata's 3698, so about 174 missed experts a token against ~120.
   About 1150 of the missing slots go to the full-context KV in VRAM (1.6 GB against Strata's 32K window) and the
   permanent prompt scratch.
2. **CPU cost per miss.** 91 us per missed expert against Strata's 70-78.
3. **serve vs bench.** `serve` decodes at 20 tok/s where `bench` does 27 at the same depth, with 14,921 cache swaps
   against ~1,000. `ExpertCache::settle` (`src/expert_cache.rs` ~235) moves prompt-hot experts in after every
   prompt. Not followed up; `STRATA_PREFILL_PROTECT=1` is the switch to try.

Open: pinning recovered less than expected because of item 1 (no overlap); recheck once `beside` exists. One pinned
run decoded at 10.8 tok/s, which needs a repeat.

## Work in progress (patches in `handoff_qwen/`)

- `fits-ram-sparse.patch`: `weights::sparse` keeps `per_layer_token_embd` out of `fits_ram`, so `cold()` stops
  dropping pages (the model without the table is ~62 GB of 94). Written by me, NOT built or tested.
- `hip-beside-UNTESTED.patch`: port of CUDA's `beside` (side stream for `htod` inside `beside`, lag event,
  `beside_join`, `beside_overlaps = true`). The agent was stopped before building. The diff reads right against
  `src/cuda/mod.rs:1116-1131`. Check: identical greedy text (`generate ... --fixed-experts --chunk 4096 --temp 0`)
  A/B, then `bench --pp 32768 --chunk 4096` (baseline ~430).
- `pf-nocopy-pin-switches.patch`: measurement switches `STRATA_PF_NOCOPY` and `STRATA_PF_PIN` (pins the expert
  tensors at load). Not for merging as is; a real version would pin when the experts fit in RAM.
- Attention tile skip: not done. The agent's first attempt was reverted. It then saw a large error from a new
  sparse-mask CPU reference test and was checking whether the unmodified kernel fails that test too (i.e. the test
  itself may be wrong). Its worktree has only the temporary tests in `src/hip/mod.rs`. Plan: decide visibility for
  the whole 64-row block before the loads (`__syncthreads_or`) and `continue` when no row sees the tile. The output
  must stay bit-identical. A gather kernel like Strata's is the bigger fix.

Suggested order: beside (largest, smallest change) -> fits_ram -> pinning when the experts fit -> attention skip ->
decode slots (KV window, borrowed scratch).

Worktrees left in place (each has uncommitted changes; remove with `git worktree remove --force PATH` when done):
`.claude/worktrees/agent-ab072f948f395aab9` (switches), `.claude/worktrees/agent-a4d41ed7edd164ea6` (beside),
`.claude/worktrees/agent-a7beebd729f174ee2` (attention test scaffolding).

## Strata quality in this configuration (audit only, not measured)

Not exact, on by default in our config:

- Hyper-connection projections: the pack dequantizes Q8_0 to BF16 (`exact: False`, max error up to 0.029, see
  `Strata-data/packs/unsloth-ud-iq4_xs/conversions.json`), and on gfx12 `STRATA_HC_Q8=1` requantizes them to Q8_0
  at load.
- `ple_value`: Q8_0 -> BF16.
- Prefill CPU share for chunks up to 1536 tokens (its log: first-token KL ~0.02 at 1K).
- Matrix-core QSA block scorer past 28,672 tokens (KL 0.002; it can change which blocks a query sees).
- int8 KV and int8 prompt activations, which RustingStrata has too.

Exact: router and other F32 -> BF16 conversions. `STRATA_ROUTE_TAIL_SKIP=0` is set in the config.

To measure: teacher-forced KL against an exact reference (RustingStrata CPU path without `--gpu`, or Strata's
`tools/quant_quality.py` with `STRATA_LOGPOS`), Strata default against `STRATA_GFX12_DEFAULTS=0 STRATA_HC_Q8=0`,
plus RustingStrata GPU.
