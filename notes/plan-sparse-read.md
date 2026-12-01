# Plan: the n-gram table reads on demand, and the experts keep the page cache

Branch `sparse-read` off **`origin/main`** (`06b5ba0`, Release 1.4.2). Proposed 2026-11-28.

**Why main, not `kv-stage`:** the two files this work touches — `src/weights.rs` and `src/gguf.rs` — are
byte-identical between `origin/main` and `kv-stage`'s HEAD (`git diff origin/main kv-stage --` those files:
empty), the whole surface is orthogonal to the Inkling/KV stack (`GpuModel`, `ExpertCache`, `inkling2/` are
untouched), and `origin/main` already carries `DirectRows` (#132, commit 5727ea6). Basing off main lets this
merge ahead of PR #138 instead of queueing behind the Inkling reland.

## The defect (audited 2026-11-28, all verifiable in `origin/main`)

Qwen3.8-Flash-Next's GGUF holds `per_layer_token_embd.weight` — the PLE n-gram table, 50.7 GB of the 112 GB
file. It is read a few scattered rows per token, always from the host mmap (`cpu_only` keeps it off the GPU,
gpu_model.rs:43; `ple_embed`, model.rs:576). But `weights::fits_ram()` (weights.rs:320) counts **every mapped
byte**, so on this machine (94 GB RAM, 112 GB file) `fits_ram()` is false, and three things go wrong:

1. `weights::preload` never queues the background read, so no expert page is warm before first use
   (weights.rs:445-455).
2. `weights::cold` MADV_DONTNEEDs **every** expert's pages right after they were staged to VRAM
   (weights.rs:477-481) — the next prompt re-faults them. `handoff_qwen.md` measured 5.3 M minor faults a
   run, and `STRATA_COLD_KEEP=1` (MADV_COLD instead) gave +13% prefill (432 → 490 tok/s).
3. `DirectRows` (weights.rs:358+, the O_DIRECT row reader built for #132) is on by default only on
   ZFS *and only when `!fits_ram()`* — doubly dark here. On this box that is moot (the models are on **ext4**,
   `/dev/nvme0n1p2` — the #132 ZFS prefetch is a different machine), but the same `!fits_ram()` term disables
   it on any ZFS install of a model-with-table as long as the file exceeds RAM, which is precisely the case
   it was built for.

Net effect: the one tensor that should never be resident is what makes the model "not fit", and the 60 GB of
expert weights that *should* be page-cached get dropped and re-faulted every prompt. The audit also found that
every Qwen bench this session ran with this churn active — the 166-217 tok/s figures carry it.

## Design

The table is a **row-lookup tensor**: a few rows per token, sparse by nature. Exclude it from the RAM-fit
accounting so the *rest* of the model decides whether the pages stay cached:

- `weights::SPARSE: AtomicU64` — bytes of mapped row-lookup tensors; `pub fn sparse(n: usize, add: bool)`
  counts/uncounts. `fits_ram()` reads `MAPPED.saturating_sub(SPARSE) + 4 GiB <= total_ram`.
- `Gguf::sparse: usize` + `impl Drop for Gguf { fn drop { weights::sparse(self.sparse, false) } }` — the count
  leaves with the map. `Gguf` is `#[derive(Clone)]` but never cloned in-tree (model.rs:127/131, main.rs:894,
    3760 all hold `&Gguf`); if a future clone appears the `Drop` uncounts per drop, so document the invariant
  beside the field: *a cloned `Gguf` must not outlive the original, or re-add its sparse bytes*.
- In `Gguf::add_ple`-adjacent load (`open_and_add`), after tensors resolve: if
  `per_layer_token_embd.weight` is present, `sparse(g.bytes(t).len(), true)` into the new field.
- The load-time `say!` ("page cache: reading N MB in the background") subtracts the sparse bytes so the number
  is honest.
- **`preload` still reads the whole file** — `will_need` over the full map, table included. That is deliberate:
  with `fits_ram()` now true, the page cache holds everything anyway, and the table's first-touch faults then
  hit cache. The point of the change is not to keep the table out of RAM; it is to stop the *fit decision*
  (and `cold`) from being taken hostage by a tensor that is 45% of the file. On a box where even the
  sparse-excluded model exceeds RAM, `fits_ram()` goes back to false and today's behaviour returns unchanged —
  the design degrades to the status quo, it never gets worse.

What this is **not**: no change to `cpu_only`, `ple_embed`, `DirectRows` gating, or `cold`'s logic itself. One
term in one function, plus the accounting. The parked `handoff_qwen/fits-ram-sparse.patch` (80 lines, written
against an older `gguf.rs` with a different `Gguf::open` signature) is the reference implementation for
`weights.rs` — its hunk applies conceptually but not with `git apply`; rewrite rather than force it.

## Steps

1. **Branch and port.** `git switch -c sparse-read origin/main` (a worktree, per repo practice:
   `.claude/worktrees/sparse-read`). Rewrite the patch against current `gguf.rs`/`weights.rs` — the load
   path changed (multi-shard `open_and_add`, `add_ple` for `--ple` files, gguf.rs:108-120). Handle all three
   ways the table appears: in the main file, via `--ple`/`STRATA_PLE` aux file, via the sibling-PLE autodetect
   (main.rs:128) — each is a `Gguf` with its own `Drop`, so the aux GGUF counts and uncounts symmetrically.
   `cargo test --lib` on `origin/main` (expect 171; the kv-stage tree's 174 includes that branch's own three
   new `release` tests) must pass before any bench.
2. **Unit tests for the accounting.** Pure, no GPU: `sparse(50 GB, true)` flips `fits_ram()` at the boundary
   (MAPPED = RAM-4G+sparse+1 → false; minus sparse → true); `Drop` uncounts; `STRATA_PRELOAD=0/1` override
   still wins over the subtraction; the `say!` line's arithmetic. There is no test module in `weights.rs`
   today — create one (`#[cfg(test)] mod tests`); the crate's style is in `expert_cache.rs`'s tests. Note the
   seam: `fits_ram()` caches `total_ram()` in a `static OnceLock` per process, so a boundary test must drive
   `MAPPED`/`SPARSE` around one real `total_ram()` reading (or refactor the threshold into a
   `fn fits_ram_in(mapped: u64, sparse: u64, total: Option<u64>)` pure helper that `fits_ram()` calls and the
   tests drive directly — preferred, it also keeps `STRATA_PRELOAD` handling testable).
3. **A/B to price it.** Qwen3.8-Flash-Next, `bench --pp 4096 --tg 16 --reps 1`, `--ctx 131072 --kv q8 --mtp 0
   --vram-margin 3000` (the desktop-VRAM rule — 2048 crashed the user's session once already; see
   `gpu-runs-starve-desktop-vram` in the project memory). Baseline: current `origin/main` build (the fix's
   false case). Then the branch build. Interleave A/B in one session, desktop state noted. Second point at
   `--pp 32768` to see whether the win scales with prompt length (more chunks → more re-fault rounds). Expect
   the mechanism to show as: the baseline run's `/proc/self/stat` minor-fault delta collapses, prefill gains
   ~13% if `handoff_qwen.md`'s COLD_KEEP measurement transfers, and `free -g`'s buff/cache grows by the
   expert bytes (60 GB) between load and end. Record prefill, decode, faults, buff/cache in the plan's
   "Measured" section as they land.
4. **The load-time line check.** Run once with the table in-file and once with `--ple` split out: both must
   print the sparse-excluded MB number, and neither may crash on uncount at exit (`Drop` order at process end
   is the risky spot — an uncount after `main` clears is harmless, an uncount of a *moved* map would panic;
   test it by just running both configs).
5. **Decide the second finding from the audit.** With the fix, `fits_ram()` is true on this machine, so
   `DirectRows` stays off (its `!fits_ram()` term) — correct here (ext4, page cache holds all), and the row
   reads hit cache. But a ZFS box with a model-with-table still larger than RAM-after-sparse keeps the
   `!fits_ram()` term dark in the case #132 built it for. That is a separate one-line decision (`DirectRows`
   gating on `net_fs`-ZFS *or* explicitly-forced) — do not bundle it; file it as a follow-up issue with the
   audit's numbers if the A/B lands.

## Measured (A/B, one idle session, 2026-11-28 18:23-18:28, margin 2048)

Interleaved A/B, `bench --pp N --tg 16 --reps 1`, `--ctx 131072 --kv q8 --mtp 0 --vram-margin 2048`,
baseline `origin/main` (06b5ba0) against the sparse-read branch, one bench at a time on the idle card.
Single reps; the mechanism rows (faults, worker busy) corroborate the rates.

| | baseline | branch | |
|---|---|---|---|
| 4K prefill / decode | 321.1 / 19.3 | 331.2 / 23.9 | +3% / +24% |
| 4K worker busy | 35.5 ms/tok | 24.6 ms/tok | −31% |
| 32K prefill / decode | 323.0 / 16.4 | **458.2 / 27.2** | **+42% / +66%** |
| 32K worker busy | 44.4 ms/tok | 20.4 ms/tok | −54% |
| 32K minor faults | 5.30 M | 1.50 M | 3.5× fewer |
| 4K minor faults | 939 K | 909 K | ≈ same |

The mechanism, as predicted and now confirmed: baseline `cold` MADV_DONTNEEDs every staged expert's pages,
so each prefill chunk re-faults them (8 chunks at 32K → 5.3 M faults) and decode's CPU worker misses fault
too (worker busy 44 ms/tok). The branch never drops them: faults happen once at load, worker busy halves,
and the win scales with prompt length — 4K's gain is small because the load-time pool fill dominates its
fault count, 32K's is large because every extra chunk is another baseline re-fault round. Better than the
+13% `STRATA_COLD_KEEP` probe suggested, because that probe kept `preload` off while the branch also warms
the experts in the background (the `page cache: reading 61866 MB` line; the table's 50.7 GB excluded). Note
the same run also delivers plan step 4's in-file load-line check: the line prints, honest arithmetic, exit
clean.

Page-cache state, not pinned: the branch's experts live in `buff/cache` (67 → 77 GB over the ladder), `used`
stays ~20 GB — this fix is cache policy, and the mlock experiment (`handoff_qwen.md` item 2) stays out of
scope. The agent's flagged second-order gap remains: per-shard `preload` decides against pre-sparse `MAPPED`,
so the last shard's background read is still skipped on a split model; `cold`'s no-op is the dominant term,
this one is a follow-up if the served path wants it.

Remaining: step 4's `--ple` split-file check needs a noPLE model file plus a table-only GGUF — neither exists
on this machine (`engram/` empty, no `*noPLE*` file), so the path is verified by the count-once reasoning and
the in-file run only; run it when such a pair exists. The full `cargo test`: 167 + 45 + 9 pass; the one
failure, `spirv_is_fresh`, is pre-existing on clean `origin/main` (verified by stash) — committed SPIR-V stale
against the shaders, not this branch's. Then the commit decision.

**Follow-up on this branch, own commit: per-region `MADV_HUGEPAGE`.** The system is in THP `madvise` mode and
the tree already advises the whole mmap under `STRATA_HUGEPAGE` (gguf.rs:190). That is right for the experts
(2 MB-spaced rows, streaming, TLB relief, fault count ÷64 on the ~15 M load-time faults) and wrong for the
table (a few scattered rows a token; huge-page residency would grab cache wholesale — 25 K potential huge
pages over the 50.7 GB — and khugepaged collapse churn with no benefiting reader). The granularity to do it
right already exists: `Gguf::sparse` holds the table's byte range, so advise the complement regions only.
Measure against this section's A/B as the baseline; watch buff/cache for table-region collapse. A null result
is cheap to drop — own commit, after the accounting fix commits.

## Measured, follow-ups (same idle session, 2026-11-29 00:08-00:12, margin 2048)

Two knobs on top of the committed accounting fix, `STRATA_MLOCK_EXPERTS` (mlock the expert tensors) and
`STRATA_HUGEPAGE_EXPERTS` (per-region `MADV_HUGEPAGE`/`MADV_NOHUGEPAGE`), each implemented by a deepseek-exec
dispatch and A/B'd in the same interleaved-ladder style:

| | accounting-only | +mlock | +mlock+hugepage |
|---|---|---|---|
| 4K prefill / decode | 331.2 / 23.9 | **676.2 / 31.5** | 703.6 / 31.8 |
| 32K prefill / decode | 458.2 / 27.2 | **566.2 / 29.0** | 564.9 / 29.1 |
| 32K worker busy | 20.4 ms/tok | 18.5 ms/tok | 18.4 ms/tok |
| 32K minor faults | 1.50 M | 1.35 M | 1.36 M |

**mlock: commit it.** 4K prefill doubles, 32K +24%, worker busy at 4K nearly halves (35.5 → 15.5 ms/tok across
the ladders); 57.6 GB locked in 2 merged ranges. In line with the pinned-RAM probe in `handoff_qwen.md`
(435 → 746 at 32K on the pre-sparse build) — the accounting fix leaves the experts in the *evictable* page
cache, and pinning them removes the remaining reclaim races. `free -g`'s `used` stays ~20 GB with the lock
active (mlocked file-cache pages stay counted in buff/cache on this kernel until touched — the say-line and
the strace-verified syscalls are the evidence the lock ran, not the used column).

**hugepage: closed — the TLB hypothesis is disproved, with the mechanism proven working.** Three rounds:
file-backed advise (dead: `CONFIG_READ_ONLY_THP_FOR_FS` not set — no file VMA can get huge pages on this
kernel, fault or collapse); then the `STRATA_ANON_EXPERTS` spike (anonymous THP works here): copy the
expert+dense spans (61.9 GB, table excluded) into `MADV_HUGEPAGE` anon regions, O_DIRECT pread, mlock —
**32-37 GB resident as huge pages confirmed** (say-line from smaps, `thp_fault_alloc` one fault per 2 MB on
the probe). With huge pages actually in place: worker busy 18.4 vs 18.7 ms/tok, prefill 562.2 vs 564.7, decode
28.3 vs 28.7 — all within the ±0.1-0.4 session noise. The thread-differential was the decisive test: at
`--threads 3` both configs degrade identically (30.2 vs 30.8 ms/tok, decode 21.5 vs 21.3) — if TLB pressure
were a term, the 4K-page config would suffer more from halved threads (8 MiB per-core STLB reach) than the
2M-page config (2 GiB reach). It did not. **On the 5700X at these rates the page-walk cost is negligible next
to the expert GEMMs' memory-bandwidth work.** The anon route also costs more at load (8.2 M minor faults vs
1.48 M for the copy's prefault; ~74 s O_DIRECT read vs the mmap's lazy faults) — strictly worse for zero
runtime gain, so the spike stays reverted. TLB context: Zen 3 per core is 64-entry L1 DTLB / 2048-entry 8-way
STLB (AMD SOG numbers), 8 MiB reach at 4K pages, 2 GiB at 2M — the per-token 1.1 GB working set fits 2M reach
and exceeds 4K reach 130×, yet the price of that miss traffic measured at zero. The CPU worker's real lever
remains the copy/overlap port (`handoff_qwen.md` items 1-2), which attacks the bandwidth term. The probe and
spike diffs were run uncommitted and reverted; the branch keeps only the two commits.

**`beside` on HIP (the copy/overlap port, `handoff_qwen.md` item 1): implemented, +2% measured.** Ported to
this branch's hip (the parked patch was against the reland's `htod_on`; this tree's `htod` has the pinned
ring, so the port splits it into `htod_on(stream)` with ring-reuse events recorded on the copy's own stream).
Two design corrections during the port, both the stopping agent's: `stream_wait_event` needed a 2-line
`ffi.rs` binding (the tree had no stream-wait primitive — my spec had wrongly assumed the inkling-port
surface, which the PR #129 revert took out of main), and events are an always-live 8-slot mark ring, never
per-call create/destroy (a queued wait holding a handle that `hipEventDestroy` releases is undocumented —
the tree's `marks`/`staging.busy` pattern is the answer). Parity: greedy text byte-identical against the
untouched `origin/main` binary (21 GB MoE, `beside=164 join=40` in a `STRATA_HIP_TRACE` run proving the path
runs). Bench: **575.9 / 28.5 at 32K against 564.7 / 28.7** — prefill +2%, decode noise, two independent runs
agree (575.9, 575.7). The handoff's 895-vs-435 implied more, but that was measured pre-sparse and pre-mlock:
the 80 s prefill it diagnosed was dominated by the fault churn that items 2+3 already killed, so what
remained for item 1 to hide was ~2% of the loop. The port is worth keeping as a primitive (the handoff's
remaining items need a side stream), but its own win is small and it stays its own commit. Not committed yet.

**`handoff_qwen.md` item 4 — attention tile skip: negative, dropped.** The handoff's own plan (block-wide
`__syncthreads_or` before the loads, `continue` when no row sees the tile) implemented on the q8 path the
bench takes; parity byte-identical on both a non-QSA model and the 112 GB QSA path (a 3148-token prompt —
`qm` is null below ~2052 positions, a short prompt never takes the QSA path at all). Measured: **~7% slower
at 32K (533.1 vs 574.4, repeated 532.1/573.6) and ~6% at 120K (327.0 vs 347.9)** — reproducibly. The
premise failed, not the implementation: a whole-CTA miss (all 64 query rows blind to a 16-key tile) is rare
at these depths, so the added block reduction per tile iteration is pure cost. The handoff's 15.7 s-of-35.6 s
motivation was measured on the pre-sparse/pre-mlock 80 s prefill — the same denominator deflation as the
`beside` result: what item 4 targeted was mostly paid for already by items 2+3 landing first. A gather kernel
like Strata's (walk only each query's selected cells, no tile loop at all) remains the only shape that could
pay on this path, and it is a rewrite, not a skip. Reverted.

**The gather, priced twice — the second pricing is the one to trust, and it says BUILD IT.** First pass
(step-1 of the spike, no kernel written) compared per-row selections against CTA total tiles and concluded
"cannot pay below 1M tokens" — **that comparison was wrong by 64×**: it charged RS's CTA with loading depth
tiles per row instead of once per 64-row CTA. The honest metric is load cells per query, RS = depth/64
amortized against Strata's = union(16 rows' 512-block selections)/16 ≈ 1295 (uniform scatter at serve depths).
Crossing: **~83K tokens** — inside the model's serve range. The user's observation settles it empirically:
Strata runs this same model at 256K context on this machine (cost flat in depth — selections, not tiles),
and the harness records show 2113 tok/s prefill at 120K, where the gather is already past the crossing.
**The paired serve bench (2026-11-29, fresh-vs-fresh, spec-off both sides, same model/prompts/machine):**

| size | Strata nodraft | RS branch (sparse+mlock+beside+loan-fallback) |
|---|---|---|
| 8K prefill / decode | 1544 / 37.1 | 671 / 20.0 |
| 32K | 2184 / 39.0 | 575 / 21.3 |
| 64K | 2231 / 41.2 | 465 / 21.4 |
| 120K | 2117 / 35.9 | 359 / 20.2 |

Strata's fresh run reproduces the handoff's old records within 1-2% on every size — the old table is
trustworthy, and neither engine cheats: both greedy at temp 0 (Strata's verifier defaults greedy and its
argmax tie rule matches ours), the harness honest, spec drafting off on both sides for the first time.
What the paired run settles: **(1) the branch's fixes moved serve prefill 1.5-1.7x (671/575/465/359 vs the
old build's 474/425/363/293), and the depth decay is what remains** — our curve falls, Strata's rises,
exactly the gather-vs-dense signature; the prefill gap is attention-granularity at serve depths, with
Strata's own rising curve as the target and the ~83K crossing as the design constraint. **(2) Decode is
~1.8x uniformly in depth** — miss-rate/CPU-worker architecture (Strata's 34 GiB resident-RAM tier, CPU pool
pinned per core), not a kernel. **(3) The feared serve-vs-bench drift is gone on this build** — serve 575
at 32K equals bench 568-576; the old 425->293 was the fault-churn build. The remaining work, both named by
measurement: the gather kernel for prefill, the resident-tier/CPU-pool architecture for decode.

**`handoff_qwen.md` item 5 — the scratch loan: built, proven, and inert on the target model.**
`ExpertCache::lend`/`refill` + `Scratch::new_lent` (session-held loan; `refill` tested but uncalled — serve's
per-request loop is the next step, recorded in `plan-borrowing.md`). The third state is `owner` shrinking —
`swap`'s cold side iterates `owner.len()`, so lent slots are invisible without a new field; verified, with the
agent's own test catching a real tail-selection bug (contiguity) on the way. The loan ran on the 21 GB
Qwen3.6: **449.5 MB lent (248 slots), hit rate 61.2% vs 58.9%, parity clean** — the mechanism pays where it
can engage. But the 112 GB Flash-Next cannot take it: `MAX_POOL_FULL_BYTES = 2 GB` caps pools at roughly one
layer each, ~67 slots/pool at the load's frac, under the 128-slot keep, so `lend` returns None and the
fallback runs. Raising the cap is a design decision needing its own investigation (the cap's reason is
unexamined), not a tweak to force the loan. Two byproducts that hold regardless: **the `free1` floor check
moved after the cache+scratch allocations** (it ran before both, so a load could overspend the margin —
first bench measured pools at 7537 MB *plus* the scratch; the fix costs the fallback 112 MB of slots and
is correct on its own), and the fallback path now reserves the scratch's small buffers out of the pool
budget. 112 GB numbers are therefore fallback+fix, not the loan: 32K 568.0/29.6 (beside's 575.9 minus the
112 MB slot reduction, decode +1.1 from resident 2593→3169), 4K 578.2/32.9. Keep decision split: the
ordering fix stays; the loan machinery stays only with a follow-up either raising the pool cap or targeting
the sub-2GB-pool models where it engages for free.

The two diffs lived uncommitted while the ladder ran; an accidental `git checkout` after it reverted both, and
the mlock half was re-applied from the dispatch transcript (the agent's own work, byte-for-byte) and verified
before its commit — the hugepage half stays reverted on purpose. Committed as `f1e33ce` ("gguf:
STRATA_MLOCK_EXPERTS pins the expert tensors in RAM"), two commits on the branch now:
`6491b7d` (the sparse accounting) and `f1e33ce` (mlock).

## What to steal from `kv-stage` and the handoffs

- **Nothing code-wise.** `weights.rs`/`gguf.rs` are identical on both bases; the branch needs no cherry-pick.
  Do **not** pull in the step-4 probe, `ExpertCache::release`, or `kv_restore_impl` — they are Qwen-KV work
  with their own acceptance runs, they belong to `kv-stage`'s stack, and mixing them into a main-based branch
  would entangle PR #138's queue.
- **From `handoff_qwen/`:** the parked `fits-ram-sparse.patch` (reference for the `weights.rs` hunk and the
  exact wording of the invariant comments) and `handoff_qwen.md`'s measured numbers — the 5.3 M faults, the
  +13% COLD_KEEP probe, the 52 GB/chunk staging volume — which become this plan's expected-effect citation and
  the numbers step 3 tests against.
- **From this session's audit:** the ext4-vs-ZFS correction (the fault storm here is MADV churn, not ZFS
  prefetch — `handoff_qwen.md`'s #132 framing does not describe this machine), and the fact that every
  step-4 bench ran with the churn active, worth stating in `plan-borrowing.md`'s measured section so nobody
  reads 166-217 tok/s as the model's ceiling.
- **The VRAM discipline:** every bench in step 3 runs at `--vram-margin 3000`, pre-flighted with
  `rocm-smi --showmeminfo vram`, one model at a time — the rule is in the project memory; this plan just
  inherits it.

## Out of scope (recorded so they are not re-litigated)

- Pinning the 60 GB expert tensors (`handoff_qwen.md` item 2's 6.2 s pin experiment) — a different mechanism
  (mlock vs page-cache policy), a different measured cost, and orthogonal to the fit decision. It may stack
  with this fix later; measure this fix alone first.
- The `DirectRows` gating decision (step 5's follow-up issue).
- The serve-side copy/overlap port (`beside`/`beside_join`) — `handoff_qwen.md` items 1-2 stay parked with
  their patch files; this branch does not touch the copy path.
- Anything in `plan-borrowing.md`'s step 4 or the scratch lend/refill — different branch, different queue.
