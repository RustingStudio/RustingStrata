# Plan: close the serve-side gap to Strata, on top of `sparse-read`

Branch base: `sparse-read` at `a0ae1ec` (pushed as `fork/sparse-read`). Written 2026-11-29, after the
paired fresh-vs-fresh bench (`plan-sparse-read.md`, "The paired serve bench"). Everything below is against
the **measured** gap, spec-off both sides, same model (Qwen3.8-Flash-Next UD-IQ4_XS), same machine:

| size | Strata prefill / decode | RS prefill / decode | prefill gap | decode gap |
|---|---|---|---|---|
| 8K | 1544 / 37.1 | 671 / 20.0 | 2.3× | 1.9× |
| 32K | 2184 / 39.0 | 575 / 21.3 | 3.8× | 1.8× |
| 64K | 2231 / 41.2 | 465 / 21.4 | 4.8× | 1.9× |
| 120K | 2117 / 35.9 | 359 / 20.2 | 5.9× | 1.8× |

Both curves are signatures, not accidents: **prefill gap grows with depth** (our per-query attention cost
grows with depth; Strata's gather is flat in depth) and **decode gap is depth-flat** (miss-rate × per-miss
cost, both depth-independent). So the plan is two work-streams with different shapes, plus one ordering
rule: nothing below ships before its own paired re-measurement.

## Stream 1 — prefill: the QSA gather kernel

**What:** replace the tile-iterating `attn_prefill_t` QSA path with a gather kernel of Strata's shape: one
block per (query, head), walking that query's selected cells through a host-precomputed `ids[]` list, no
tile loop. Reference: `Strata/src/kernels/cuda/qsa_prompt_attn.cu` (read in full during the investigation:
per-block union of 16 queries' selections, `S.row[]` indirection through the KV page table, one uint4
cooperative load per cell row, plain-warp dot products, online softmax per row; the union list is computed
host-side once per chunk — zero device mask scanning).

**Why it pays here (the corrected arithmetic, do not re-derive):** load cells per query — ours is
depth/64 amortized, theirs is union(16 rows' 512-block selections)/16 ≈ 1295, flat in depth. Crossing
~83K tokens; at 120K they load ~35% fewer bytes per query, at 256K ~3× fewer. Occupancy compounds it:
their grid is one block per query × heads (~164K blocks at chunk 4096) against our ~2.5K CTAs — the GPU is
saturated instead of idle. The two tile-skip/gather spikes' *negative* results stand (skip: measured −7%;
gather-no-go: wrong amortization) and are the reason this is a rewrite, not a patch.

**Steps:**
1. **The union list, host-side** (`gpu_model/prefill.rs`): per prefill chunk, compute per-block-of-16-queries
   the sorted union of their selected 128-key tiles from the QSA mask (`mask[i>>5]` words — the same bits
   the kernel's `vis` test reads). One `Vec<i32>` per (query-block, head) into a device buffer. This is CPU
   work per chunk, amortized over 16 queries × a head batch; measure it, budget ~1-2 ms/chunk, fold into
   `between` if needed.
2. **The kernel** (`src/cuda/kernels.cu`, env-gated `STRATA_QSA_GATHER` beside the existing path — same-binary
   A/B is the acceptance instrument): grid (query, head); 128 threads; per query, iterate `ids[]` in chunks of
   CH cells; cooperative load K/V through the page-table indirection (our KV is one slab per slot, not
   Strata's paged layout — simpler; no page table, direct row arithmetic); q8 dequant, fp32 dot products,
   online softmax in the existing accumulation order (ascending cells = ascending tiles = today's order, so
   parity can be bit-exact). 16 queries per block sharing the union is Strata's exact geometry; do the same
   (it is what makes the union small).
3. **Parity gate:** same-binary toggle, 112 GB model, ≥3148-token prompt (below ~2052 the mask is null and
   the path never runs), greedy 50 tokens — identical text; then the 4-size harness ladder against Strata's
   still-warm numbers.
4. **Expectation, stated so a miss is visible:** RS prefill should *flatten* — 8K's 671 held across depth
   (gather costs ~1295 cells/query regardless) — closing to ~2.3× at 120K, not to 1×: the residual is
   Strata's tier (their *prefill* staging also rides the 34 GiB RAM copy). If it flattens as predicted,
   the kernel commits; if it doesn't, the union/occupancy arithmetic was wrong somewhere and that is the
   report.

**Where the rest of prefill lives after the gather:** the copy path (`beside` +2% landed; the resident tier
below also feeds prefill's staging). `settle`-churn: gone on this build (serve 575 = bench 568-576 at 32K).

## Stream 2 — decode: the resident RAM tier

**What:** a host-RAM copy of exactly the experts the GPU pool does not hold, kept warm and read by the CPU
worker on misses — Strata's "RAM copy then again holds exactly the experts no core slot does" (launcher
line 540). Sized by `STRATA_RESIDENT_MB` or auto: RAM minus the mmap's resident share minus headroom (this
box: 94 GB, mlock'd experts already 57.6 GB of it — the tier overlaps what mlock pins, so the first
question is whether mlock *is* the tier on this machine and only the *worker* shape is missing).

**Why:** decode is worker-bound (busy 18.4 ms/tok ≈ the whole 21 tok/s clock). Strata's per-miss cost is
only 1.2× ours (70-78 vs 91 µs — the handoff's measurement); their decode wins on *miss count and speed*
because ~34 GiB of misses are RAM-resident, and on *pool shape*: workers pinned per physical core (the
4-6-CPU observation), not one feeder thread + rayon. A RAM tier here prices to worker ~10-12 ms/tok →
decode ~30-35 tok/s, closing most of the 1.8×.

**Steps:**
1. **Measure first (a probe, not a build):** `STRATA_RESIDENT_PIN` exists in Strata's code for a reason we
   can test cheaply — on our side, run the paired harness with `STRATA_MLOCK_EXPERTS=1` (already the
   default in the launcher) vs a run where the *worker's* reads come from a pre-warmed page cache and
   confirm the worker-busy split (18.4 ms/tok: how much is page-cache latency vs compute?). `perf stat` or
   the existing `worker busy` metric on a 32K decode-only run answers where the 18 ms goes.
2. **The pool shape** (if the probe says compute-bound rather than latency-bound is false): make
   `cpu_moe`'s expert work actually fill cores — the `cpu_worker` currently feeds a rayon pool sized to
   physical cores but the work arrives one token's misses at a time (latency-bound, ~150% CPU). Options:
   batch deeper (the worker already has `TMAX`-row jobs; check whether it runs them at full width), or pin
   the pool per core with a dedicated drain thread. Strata's own measurement (`no_host_worker` default)
   is the reference: 5 workers × 44 GB/s.
3. **The tier itself** (if latency-bound): a `Resident` buffer (host `Vec<u8>` or anon mmap — the anon-THP
   spike's infrastructure is reusable here, minus the hugepage part that measured null) holding the
   non-resident experts, filled at load in the background, read by the worker on miss, refilled by
   `swap`/`settle` when the GPU pool's contents move. `ExpertCache` already tracks exactly which experts
   are non-resident — the tier's fill list is `table == -1`.
4. **Expectation:** decode 21 → 30-35 tok/s at every depth. If step 1 shows the 18 ms is compute (GEMM),
   not latency, then the tier buys little and the pool shape is the whole story — report that and skip
   step 3.

## Measured, stream 2 step 1 (2026-11-29, the probe; card idle, spec-off, margin 3000, mlock on)

Bench `--pp 32768 --tg 256 --reps 1`, same binary as the paired bench, `STRATA_MLOCK_EXPERTS=1`:

| run | prefill / decode | worker busy | misses (hit) | swaps | faults |
|---|---|---|---|---|---|
| mlock, 6 threads (default) | 566.6 / **31.1** | 17.4 ms/tok | 49137 (60.0%) | 1451 | majflt Δ 0 |
| mlock, `--threads 12` | 571.8 / 30.8 | 17.6 ms/tok | 49298 (59.9%) | 1419 | — |
| mlock, tg 512 (utime probe) | 541.2 / 30.2 | 18.2 ms/tok | 95012 (61.3%) | 1602 | majflt Δ 0 |

A `/proc` utime-delta sampler over the decode window (probe 1's `ps` snapshot had landed in *prefill*,
so its "expert threads 0.0%" was the wrong window): main loop ~1.0 core, worker feeder ~1.0, the
`strata-experts-*` rayon pool at **~0.83 core per thread across 7 threads** — the pool runs and runs
nearly full. Per-miss arithmetic: 18.2 ms ÷ (192 misses/tok) ≈ **91-95 µs/miss**, majflt zero, expert
traffic line reads 36 GB/s. **The 18 ms is GEMM compute, not page-cache latency.** Doubling the pool to
12 threads is noise (the 6-thread pool already covers the work; the misses arrive one token at a time
but `experts`'s two `batch_rows` passes span the whole layer's misses).

**Decision per the plan's own rule: skip the resident tier (step 3).** mlock already *is* the tier on
this box (57.6 GB locked, zero fault, 36 GB/s attained); a `Resident` copy of the same bytes would buy
nothing. Strata's remaining decode edge is per-miss *efficiency* (their 70-78 µs against our 91-95)
plus pool-adaptation, not memory placement.

**The third finding: serve-vs-bench decode drift, reproduced and split.** The paired harness re-run on
this build (`rs-serve-mlock`, 8K warm-up then 32K in one process): 32K prefill 540, decode **21.23**
— yesterday's 21.3 exactly. The serve process's own counters say why: worker busy **25.5 ms/tok, hit
rate 35.8%, 6596 swaps** against the bench's 18.2 ms / 61.3% / 1602 — the 32K request decoded against a
pool still shaped by the 8K warm-up request (6596 swaps mid-decode). Prefill has no such drift (540-575
serve vs 566 bench). So of the 30→21 serve loss, the mechanism is *pool carryover between requests*,
not harness or loop overhead; the follow-up (`--pp 8000,32768` in one bench process) pins which side
dominates. Candidate fixes once confirmed: reset/park pool adaptation per request (`prefill_cached`'s
`park()` already models the shape), or make `settle` re-run on a large position jump.

**The carryover control says it is not carryover, and the follow-up isolates the reset.** Three runs:

1. `--pp 8000,32768 --tg 256` in one bench process, pool carried across both sizes exactly as in
   serve: 8K decodes **33.5** (best decode yet on this build), the 32K right after it **29.9**
   (hit 62.4%, swaps 1779) — the bench path does not lose decode speed through a size jump.
2. Serve, 32K as the *first* request of a fresh process (no 8K warm-up): decode **20.8, hit 31.8%** —
   so the low hit rate is not 8K-warmup carryover; it is intrinsic to the serve path.
3. The same 32K prompt *immediately repeated* (31,914 tokens cached, 7 new): decode **35.6, hit
   71.2%** — the fastest decode recorded on this build. Same process, same pool, same code: the
   second reply decodes at bench speed.

The mechanism, named: `set_decode_only` (main.rs:3856) makes serve call `reset_counts()` after each
prefill (prefill.rs:226) — the reply's `adapt` then starts from zeroed counters and re-derives the
pool placement during the reply itself (serve A's process total: swaps 3522 vs the bench's 1779, hit
31.8% vs 62.4%). On the *repeated* prompt the prefill is fully cached (29 tok/s of prefill, no
`settle`), so `counts` keep whatever the previous reply learned and decode runs at 35.6. The bench
never resets (`reset_counts_after_prefill` false), so its decode always starts warm — 30-33 tok/s.

**Candidate one-line fix to A/B next (serve-side, own commit):** skip the `reset_counts` when the
request decodes a fresh reply after a *long* prefill — or drop the reset entirely and let the
prompt-adapted pool serve the reply (the settle comment says the prompt's routing predicts the
reply's; the reset contradicts it). Instrument: harness 32K row on a patched serve, expecting decode
~30 and hit ~60+ on the first request; the repeated-request row should stay ~35.

## Stream 1, corrected by reading Strata's kernel (before writing ours)

The reference read in full (`Strata/src/kernels/cuda/qsa_prompt_attn.cu`, 2571 lines) corrects the plan's
own step-1 premise: **there is no host-side union of 16 queries' selections in Strata.** The kernel the
gfx12 card actually runs (`prompt_attn_wmma_kernel`, on by default on Linux gfx12, line 2236) has grid
`(token, kv_head)` — one block per *token*, that block's G=12 query heads together, walking that token's
own `ids[]` (per-token cell list, computed on device by `topk_512_step`), cells in chunks of 32, uint4
gathers through the page table, hi/lo f16 WMMA dots, online softmax per row. The "union" code at line
2317 is a `STRATA_QSA_STAT=1` *diagnostic* that measures what a 4/8/16/32-row union *would* save — it
is not on the kernel's path. The depth-flat cost and the ~83K crossing arithmetic are unaffected (they
price the per-token gather, which is the real shape); the correction removes our step-1 host union pass
entirely: our port reads its cells from `qsa_select`'s existing **cell-list mode (`mw=0`)** —
`sel[row] = [count, cells...]`, the layout `attn_decode_t` consumes today (kernels.cu:5158-5213) — so
the gather needs no new selection machinery, only:

1. `QsaBufs::sel` sized `chunk × sst` (today `TMAX × sst`, decode-only) and prefill's `qsa_select`
   called with `mw=0` per 64-row group, writing cell lists instead of mask bits — both modes already
   exist in the kernel, the mode is the `mw` argument.
2. A new `attn_prefill_gather` in `kernels.cu` beside `attn_prefill_t`, env-gated
   `STRATA_QSA_GATHER` (same-binary A/B is the acceptance instrument): grid `(T, nkv)`, 128 threads,
   per-block online softmax over that row's cells; K/V rows by direct slab arithmetic
   (`(cell * nkv + kvh) * HD`, our one-slab-per-slot layout, no page table); q8 dequant and fp32 dots
   in `attn_prefill_t`'s accumulation order (ascending cells = ascending tiles = today's order, so
   parity can be bit-exact). Shared-memory budget at HD=256/CH=32 fits the 64 KiB workgroup easily
   (Strata's wmma Smem is ~20-30 KiB; plain fp32 dots need less).
3. Prefill calls it only when `qm` would have been non-null (same `pos + t >= QSA_POOL * (top + 1)`
   gate as the mask path) and `STRATA_QSA_GATHER` is set; the mask path stays the default.

Geometry (from the GGUF, recorded so it is not re-derived): nh=24, nkv=2, hd=256, G=12, idx_top_k=2048
cells, 48 layers, chunk 2048 → grid 2048×2 = 4096 blocks against today's 768, each reading ~2052
cells × 512 B ≈ 1.05 MB instead of depth/64-tile sweeps.

## Measured, stream 1: the gather kernel built, parity-gated, A/B'd (2026-11-29)

Built by a deepseek-exec dispatch against the spec above (302 insertions over 6 files, uncommitted on
the branch): `attn_prefill_gather` (grid (T, nkv), 128 threads, G-switch 1-16, cell lists via
`qsa_select`'s mw=0 mode, `ldkv` dequant, fp32 dots, online softmax, dense-row fallback), registered
in `KERNELS`, `QsaBufs::sel` grown to `max(TMAX, chunk)` rows, `STRATA_QSA_GATHER` gate at the prefill
call site, and the Part-A serve fix beside it (`STRATA_NO_RESET_COUNTS` gates the serve
`reset_counts`).

**Parity, with the gate's shape corrected:** bit-exactness with the tile path is impossible and was
never the tile path's to give — `attn_prefill_t` rounds q and the softmax weights to f16 (its own
masked and unmasked branches disagree by the same ~1.6e-2; verified with `STRATA_HIP_WMMA=0` too, so
it is the f16 staging, not the WMMA). The gather is fp32-exact: **7.5e-9** against a same-order CPU
reference (unit test `attn_prefill_gather_matches`, runs on the card in 0.17 s; 174/174 lib tests
pass). End-to-end greedy 3148-token generation: the two paths produce **semantically identical
summaries that diverge in wording from token ~10** — the expected f16-vs-fp32 argmax divergence, the
same order Strata accepted when they moved to the wmma kernel (their KL 0.0003-0.0014). The gather is
the *more* accurate path; the gate is the unit test's 1e-4 against fp32, and the greedy check is
"same summary, plausible text", not byte identity.

**A/B, interleaved, mlock, margin 3000, tg 64** (round 1 idle; round 2 during the user's rsync
backup — both paths equally exposed, its disk+net IO sags prefill ~4-8%):

| size | mask r1 | gather r1 | mask r2 | gather r2 |
|---|---|---|---|---|
| 8K | 681.2 | 649.9 | 646.5 | 580.2 |
| 32K | 547.8 | **622.8** | 526.5 | **668.1** |

**The depth-flattening is confirmed and reproduces under load: at 32K the gather wins by +13.7%
(idle) and +26.9% (under rsync), holding ~620-670 flat where the mask path decays 681→548→527.**
At 8K it is 4-10% *behind* — exactly the priced shape (the crossing is ~83K; below it the tile sweep
is cheaper than the fixed ~1295-cell gather). Decode is unchanged (28-32 both paths — the gather is
prefill-only). Keep decision at these sizes: **keep, env-gated** — default off, so 8K-only
workloads keep the tile path; the 64K/120K rows (where mask decays to 465/359 and the gather should
hold ~600+) are the next measurement, expected to multiply the win.

Remaining on the branch before commit: the 64K/120K ladder rows (idle card), the serve-side A/B of
`STRATA_NO_RESET_COUNTS` (harness 32K row expecting decode ~30, repeated-prompt row ~35), and a
per-request-profile decision on whether the 8K regression matters for serve (real requests mix
sizes; the flat curve helps every size above 8K).

## Measured, stream 1: the deep ladder (2026-11-29 15:22-15:36, idle card, load 0.08)

Same binary, `--tg 32`, one rep per cell, no interference:

| size | mask path | gather path | gather vs mask | Strata | masked gap → gather gap |
|---|---|---|---|---|---|
| 8K | 681.2 | 649.9 | −4.6% | 1544 | 2.3× → 2.4× |
| 32K | 547.8 | 622.8 | +13.7% | 2184 | 4.0× → 3.5× |
| 64K | 458.7 | **683.1** | **+48.9%** | 2231 | 4.9× → 3.3× |
| 120K | 351.7 | **651.6** | **+85.3%** | 2117 | 6.0× → 3.2× |

**The curve is flat: 650/623/683/652 across an 8K→120K range, while the mask path loses ~19% per
doubling (681→548→459→352). At 120K the gather is 1.85× the mask path, and against Strata the gap
has narrowed from the paired bench's 5.9× to 3.2× at the same size.** The residual is the same tier
the plan named (`beside`'s +2%, the copy path), not attention any more: our prefill is flat in
depth on this model now. The 8K regression (−5%) is the priced below-crossing shape and stays behind
the env gate.

Keep decision: **keep `STRATA_QSA_GATHER`, committed default-off with the ladder as its evidence** —
or, as the next decision, default-on for models with `idx_top_k` set and serve depths above 8K (the
ladder says that is where it pays; the gate then exists only for the A/B). The parity caveat is
recorded above and unchanged.

## Measured, stream 2 closed: the 21-vs-30 decode gap was the prompt, not the path (15:47-15:57)

The serve/bench decode gap survived every path hypothesis (reset counts, adapt cadence, adapt swaps,
profiled per-step segments) and dissolved under the control that makes the input identical:

| run | prompt | decode | hit | worker busy |
|---|---|---|---|---|
| bench, prose (tg 46) | built-in river-town prose | 30.2 | 56.7% | 17.7 ms |
| bench, harness filler (tg 46, `--prompt-file`) | the harness's own 32K text | **20.1** | **20.8%** | 32.1 ms |
| generate, synthetic filler | my synthetic 32K text | 21.0 | 21.9% | 31.9 ms |
| serve, harness filler, 1st reply | the harness's own 32K text | 21.0 | 31.4% | 25.5 ms |
| serve, same text, 2nd reply | identical (pool warm) | 35.0 | 69.2% | — |

**Bench on the harness's exact prompt reads 20.1 / 20.8% — serve's signature to the digit.** There is
no serve-path defect; the earlier 30-vs-21 comparison was not like-for-like. Decode speed here is set
by how well the prompt's routing matches the pool: prose routes to experts the load-time profile
predicts (57% hit, 30 tok/s); the harness's repeated filler routes to a narrow set the profile does
not, and every first reply on it pays ~32 ms/tok until `settle` has adapted (then 35 tok/s on the
repeat). The pool's 2737 of 24576 slots cannot cover both distributions at once, which is the real,
smaller decode finding — a prompt-adaptive-placement question, not a serve bug. Both hypotheses
tested and dropped with their numbers: `STRATA_NO_RESET_COUNTS` (first reply 21.3, hit 19.7 — worse
than the reset's 31.4), adapt cadence 8/16 and 4/16 (21.0 both), adapt swaps 8/64 (21.0). The
profile-at-load is identical on every path (same file, 2737/24576 placed), so the difference is
downstream of load, in what `settle` derives from the prompt. **Next lever if this is to be chased:**
the top-`idx_top_k` selection in the QSA indexer and the router's top-10 interact — a repetitive
prompt routes to a narrow expert set that the 4x-undersized pool cannot hold; widening the resident
set (the pool cap, or a second smaller prompt-adaptive pool) is the real follow-up, not a serve
change. Stream 2's tier build stays parked per step 1's compute-bound verdict.

- **Stream 2 step 1 first** (an hour, no build): its answer decides whether stream 2 is a pool fix or a
  tier build, and it uses the card while nothing else does.
- **Stream 1 steps 1-2 next** (the gather, ~1-2 sessions): it is the larger gap and the riskier build; the
  union host-side work and the kernel can proceed while stream 2's probe runs.
- Every step re-measures with the paired harness (both engines up, spec-off, same sizes); every keep/drop
  follows the session's discipline: measured win commits, measured null reverts with the mechanism named.
- The kv-stage branch's KV-window work (32K VRAM window, RAM for the rest — how Strata fits 256K) is the
  third leg, tracked there, not here: it frees expert slots at large contexts and multiplies both streams.
- **Do not:** re-derive the gather pricing (corrected twice already); re-attempt tile-skip shapes (measured
  −7%, premise dead); re-attempt hugepage/THP anything on this kernel (compiled out / priced null).
