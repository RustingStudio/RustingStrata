# Plan: one VRAM arena whose expert slots are lent to the prompt and to the K/V

For a PR after the #129 fixes. Line numbers are against the reland branch (`reland-pool`, PR #138), not pre-revert
`main`, unless a section says otherwise.

**Status (2026-11-28):** step 1 (host-staged K/V grow) is implemented on branch `kv-stage`, commit `b7b38c5`.
Steps 2 and 3 were checks, and both closed off further Inkling work: the K/V loan is not worth writing and the
scratch loan has nothing to recover. **Step 4 (Qwen growing K/V) is measured as a large win** — 4K prefill 122.5 →
308.4 tok/s, decode 9.2 → 20.1 — and is the only open piece; its probe is `STRATA_KV_GROW_MOE=1`, with four items
listed under "Step 4, open" before the flag can default on. Each section says whether it is a record of what
shipped or still open.

## Problem

Three users compete for the VRAM left after the dense weights: the expert slots, the prompt-chunk scratch and
the K/V cache. Each has its own reservation today:

- **Inkling 2.** The pool takes what the weight budget and the free VRAM leave (`Pool::new`, `pool.rs` ~146-170).
  The prefill scratch is allocated on the first prompt (`Device::ensure_pf`, `device.rs` ~978-998), about 0.55 GB
  per 1024 rows. `prefill_rows` (`device.rs` ~1075) halves the chunk, down to 256 rows, when that does not fit.
  K/V slots grow in `Device::prepare` (`device.rs` ~549); when VRAM runs out they drop the whole pool, then whole
  layers of experts.
- **Qwen family (`GpuModel`).** The prompt scratch is reserved for the whole session (1.46 GB at chunk 4096,
  5.4 GB at 16384). K/V for the full `--ctx` is allocated up front (1.6 GB q8 at 131072 on Qwen3.8-Flash-Next;
  growing K/V is disabled for MoE models, `gpu_model.rs:735`). The expert cache gets the rest.

Results of that:

- **Inkling.** A growing K/V drops all pooled experts at once. A full pool also had room for nothing else, which
  is what the reland's `state_bytes` floor (below) now stops. The old "16k prefill after a 4k prompt: 65 tok/s"
  symptom is **gone**, checked as step 3: 16K runs at 1224.9 tok/s as the first prompt and 1222.4 after a 4K
  prompt, with the pool at 1610 slots both times.
- **Qwen.** 2113 expert slots against Strata's 3698 on the same card. The chunk can only grow by giving up
  slots: chunk 16384 leaves 385.

## What the reland already does

`state_bytes` (`device.rs` ~249) gave the pool a floor of the K/V rows to `--ctx` **twice**, the score buffer,
the prefill scratch and the decode scratch. The doubling was for the growth transient below; **step 1 removed it**
(see "Step 1, done" further down), and the floor now counts the rows once.

The old doubling: `prepare` allocated the new K/V buffer before it freed the old (`device.rs` ~607-611), so the
transient need was `old_cap + new_cap`, and caps grow geometrically (`grown`, 1.25x). With the 1024-row rounding in
`grown` the worst old cap is 60416 (from a 48001-token prompt), so the worst transient was **1.92×** kv(max_ctx).

**A static floor of `kv(max_ctx) + delta` still does not work.** At a 48K→64K growth the free VRAM would be the
reserve minus kv(48K) ≈ 0.2·max_ctx, while the growth needs kv(64K). That was the argument for a *dynamic* loan
taken at growth time — item 3 — and step 1 then removed the doubling it was meant to cover instead, so the loan is
no longer needed for this (see "Step 2, not worth it").

## What Strata does

Strata lends expert-cache slots to the prompt (default on, `--no-prefill-borrow` turns it off). See
`Strata/src/program/generate.cpp`, ~277, ~839-841 and ~9795-9870.

1. The prompt buffers (activations, staging ring) have no VRAM of their own. At the start of a prompt the engine
   computes `Prefill::bytes_needed(chunk)` and takes enough slots from the end of the expert cache. Their experts
   are evicted and the memory is used as the buffers.
2. It keeps at least 128 slots (`g_lend_keep`) and lends at most 85-90% (`kAutoLendPct`, 90 when the copies come
   from pinned RAM).
3. `--prefill auto` picks the largest chunk whose buffers can be lent (8192, 32768 on gfx12). A request lends only
   what its own prompt needs, so a short prompt keeps every slot.
4. During the prompt a lent slot's expert streams like any miss. At big chunks nearly every expert streams anyway:
   its comment measures 4096 at 791 tok/s and 8192 with 69% of the slots lent at 973.
5. After the prompt the slots are refilled from the pinned RAM arena with queued async copies and one wait.
6. Related: `--kv-grow` takes K/V VRAM as requests reach it and gives expert slots back as the context grows.
   `--prefill-head-alias` lends the output head's VRAM to the prompt buffers.

## Design for RustingStrata

**Scope after steps 1-3:** the Inkling half of this design is closed — its K/V term is 185 slots at 64K q8 and the
loans cannot safely reach that (step 2), and the scratch re-bench shows nothing left to recover (step 3). What
follows is what the **Qwen** path (step 4) still needs; the Inkling references are kept because Strata's rules were
worked out against Inkling's own pool.

**Qwen reading (before writing anything):** the K/V-growth machinery the plan asks for already exists. `kv_need` /
`kv_resize` (`gpu_model.rs` ~1395-1430) grow a slot's K/V by doubling, keep its rows, and drop the recorded graphs
(`graph_clear`); the only thing keeping MoE models out is the `grow` flag (`gpu_model.rs:735`), which a commented
`ponytail` explains as "an MoE keeps `ctx` a slot, as its expert slots take the VRAM the KV would grow into". So
step 4's K/V half is not a lend/refill build at all — it is that flag plus the question of what a growth does when
no free VRAM is left, which is exactly the `room()`-style fallback step 1 wrote for Inkling. The flaw in the current
`kv_resize` is worth naming too: it allocates every layer's new cache before freeing any old one, so it has the same
transient-doubling problem step 1 just removed from the Inkling path, and the same fix applies.

The rule for both paths: **the expert slots fill all VRAM except `--vram-margin`. Everything else borrows from
them.** The margin keeps its other minimums — the 512 MB the decode graphs cost, and the pool's own allocation —
because a loan cannot cover graph memory, which the driver allocates at capture time. Without those `max()` terms
(now in `pool_floor`, `pool.rs` ~28-30) a `--vram-margin 256` would silently under-fund the graphs.

1. **The slot arena hands out byte ranges.** Expert slots sit in one or more large buffers (Inkling: `Slots.buf`
   per layout; Qwen: `ExpertCache` pools). Add `lend(bytes) -> Option<Loan>`, which picks the least-used slots at
   the end of a buffer, marks them lent, unpins their experts (`Dev::unpin`; Qwen: table entry -1 and
   `sync_table`), and returns the contiguous device range. Add `refill(loan)`, which queues the copies of the
   hottest missing experts back and syncs the tables. Loans must be contiguous, so lend whole slots from the end
   of a buffer, as Strata does. A lent slot needs a **third state**, not "empty": `adapt` treats
   `owner[i].is_none()` as fillable (`pool.rs` ~276-291) and would refill scratch bytes mid-prompt.
2. **Prompt scratch from a loan.** `PrefillScratch` (Inkling) and `pf` (Qwen) get a constructor over a borrowed
   range instead of `alloc`. The loan must be held for every user of `self.pf`, not just the chunk path:
   `verify_forward` and the dspark `lm_head_batch_gpu` path read it too (`device.rs` ~1035, ~1223). A loan-based
   scratch must hold non-owning views: `PrefillScratch` has no `Drop` of its own — its buffers free through the
   owning `Buf::_owner` RAII (`backend.rs` ~20-27) — so a view built with `Buf::new(addr, len, ())` would free
   nothing, which is right for a loan, but any buffer left owning would free a borrowed range: the patch-3/3 bug
   class.
3. **K/V growth takes a loan, not the pool.** In `Device::prepare`, lend `new_cap` bytes, keep them permanently,
   and return `new_cap - old_cap` once the old buffer is freed. That replaces both the drop-the-pool path and a
   `2 *` static reserve. **On Inkling this is not worth writing** (step 2: 185 slots at 64K q8, and the growth
   needs the free VRAM the loan would already have spent). It stays relevant only for its second sentence: on Qwen
   the same move allows a K/V that grows with the text instead of a full `--ctx` up front, and there the reserve is
   1.6 GB at 131072 rather than a rounding term.
4. **Refill source.** Slots are refilled from the pinned host copy when there is one (Inkling `STRATA_INK_PIN`,
   Qwen pinning if that lands; see `handoff_qwen.md`), else through the staging ring. Refill runs on the copy
   stream (`htod_side`, or the `beside` port from `handoff_qwen.md`), so it overlaps the first decode steps.
   There is no `put_side` in the trait: `put` (`backend.rs` ~623) goes through main-stream `htod`, and the only
   side-stream entry is the raw `htod_side` (`backend.rs` ~149, whose default falls back to `htod`). So "the table says missing until a copy lands" needs
   either a side-stream table write or deferred per-copy table updates — decide that before writing it.

## Graph capture: what actually breaks

Lending reuses bytes **inside the same `SlabBuf`**; the buffer is never freed, so a captured decode graph's
baked-in `base`/`stride` (`device.rs` ~1966-1982) stays valid, and `table_dev` is read at replay by `ink_slots`,
not captured. So **no re-capture is needed for a lend or a refill.** The graph key already hashes the buffers
that do move (`sl.k.addr()`, `sc_buf.addr()`, `device.rs` ~687-689), so a K/V buffer moved into loaned bytes
changes the key and re-records for free. Step 1 added `sl.v.addr()` to that key as well, for the same reason: a
growth can now hand the V buffer a block whose address the K buffer already held.

The trap is the opposite of "don't touch captured memory": today a pool drop flips `all_full = false`
(`device.rs` ~582), which retires the fast graphs by construction. With lending, `all_full` stays true while the
slot bytes are scratch. Two rules follow:

- refill must copy in place, never free or realloc the slot buffer while `all_full` — the graph key does not hash
  the pool's address, so a realloc would replay a stale graph silently;
- the table must say -1 for every lent slot before the first decode step after the lend.

## Why the pinned-view risk is worse than patch 3/3, not the same

In patch 3/3 (`a174777`) the pool's VRAM was **freed**, so a stale pinned view read freed memory — a CUDA illegal
address, loud. A stale pin over a **live** loan reads scratch bytes as if they were expert weights: silent numeric
corruption, no crash. Same bug class, much lower detectability. A parity check, not a crash, is what catches it.

A second hazard, not reachable today but reachable after the Qwen port: a lent expert reached through the hybrid
path (`Dev::expert`) would **re-upload into fresh VRAM**. With a pool, `all_full` is true (`device.rs` ~489) so
the forward takes `step_fast` and never the hybrid `layer()`; the pool is also off under `cpu_share`,
`--fixed-experts` and a split (~395-397). It becomes live when the same arena serves `ExpertCache`, so the guard
— cut the budget as the pool drop does (~576-589), or refuse lending while the hybrid path is live — must be
written with that port, not with item 3.

## Host-backed K/V: the transient grow, not the resident history

**Implemented as step 1** (`b7b38c5`); see "Step 1, done" for what shipped and the measured numbers. The reasoning
that led to it is kept here.

The `2 * kv(max_ctx)` reserve existed only because `prepare` allocated the new K/V buffer before it freed the old
(`device.rs` ~607-611). Host RAM can absorb that transient: copy the old rows to host, free, allocate the new
buffer, copy back. Then the reserve is one live buffer, not two. `state_bytes` has exactly one doubled term
(`device.rs` ~253); the score buffer, the prefill and decode scratch and the 512 MB are single-counted, and the
`sc_buf` realloc (~600-603) has a transient of tens of MB that the 512 MB covers.

**The recovery path is mandatory, not optional.** With the old buffer freed, the new allocation can still fail.
`prepare`'s current error path calls `to_host` (`forward.rs` ~1103, ~1153), which reads `ds.k`/`ds.v` off the
device (`device.rs` ~657-666) — after a free-then-fail those are freed VRAM, the patch-3/3 bug class again, now on
the error path. And with `--kv q8` the host slots cannot hold the rows at all (`device.rs` ~650), so falling back
to the host is not available. The order must be:

1. host-allocate the staging buffer — its failure is the only probe needed, and it leaves the old rows intact;
2. D2H the old rows, synchronise;
3. free the old buffers, allocate the new;
4. on failure, re-allocate at the old cap (which now fits, the old bytes were just freed), copy the staged rows
   back, and return the error;
5. on success, H2D the staged rows into the new buffer.

A "probe the new allocation first" does not work: at 48K→64K the free VRAM while the old buffer is live is only
~0.1-0.3× kv(64K) plus the fixed terms, which is exactly why the growth needs the staging in the first place.
Reserving the staging buffer up front instead of allocating it per growth is also fine and cheaper (it is idle
between growths).

Keep the `room()`/pool-drop fallback (`device.rs` ~566-595) anyway: staging frees the **old** buffer, so a growth
still needs `kv(new) - kv(old)` of free VRAM, and a step at the context limit may have none.

- **Cost.** `grown` is `(need + need/4).next_multiple_of(1024).min(max_ctx)` from an initial cap of 4096
  (`device.rs` ~235, ~339), so the caps run 4096, 5120, 7168, 9216, … 57344, 65536: about **12 steps** to 64K.
  A 64K growth stages the old cap of 57344 rows — 8 full-attention runs × 57344 × 2176 B ≈ **1.0 GB** one way,
  about 2.0 GB of bus traffic. Over the whole chain, staged bytes are roughly 4.5 GB one way.
- **Payoff, as measured.** The plan estimated 254 slots at q8 64K; removing the K/V term from `state_bytes` on the
  step-1 build measured **185** more slots (1813 → 1998 in a 3.16 GB pool), and against the reland's `2 *` floor
  (1664) the whole term is 334. So the doubling at q8 64K is about 0.83 GB, not the 1.14 GB assumed above. The
  step-1 commit's own first reading was 1664 → 1849 at q8 64K; the interleaved rerun put it at 1813, the difference
  being desktop VRAM at load, so treat these as ±50 slots rather than exact.
- **It does not conflict with item 3.** Staging the grow and lending K/V bytes are independent; either can land
  first. Step 1 landed and made item 3 unnecessary on Inkling (step 2).
- **f16 doubles the reserve.** The measured runs below used the default `--kv f16`, where the doubling at 64K is
  4.56 GB and the pool is much smaller. The numbers in this section are q8; scale by 2176/1024 for f16.

**Keep resident K/V on the device.** Moving the live history to host RAM instead of only the transient is not
viable at this context. Every decode token reads the whole full-attention K/V: at 64K with q8 that is 1.14 GB a
token, and 31 tok/s makes it **~35 GB/s**, against ~14 GB/s practical on a Gen3 x16 link and ~26 GB/s on Gen4.
The conclusion holds at either link speed. At 16K it is 0.29 GB a token, so 13-15 GB/s at the rates measured
there — at the limit, not comfortably under it. The model's own context is 1M (18 GB of live K/V at q8), where
host-backed history is unavoidable but decode is hopeless: that is a sparse-attention problem, not a placement
one.

### This machine's link

`/sys/bus/pci/devices/0000:0c:00.0` reports `max=32.0 GT/s x16` **and** `current=32.0 GT/s x16`, and an X470
downstream port cannot train Gen5 at all, so `current_link_speed` is provably wrong here. Do not size anything
from it. Whether it actually trains Gen3 or Gen4 is unresolved: X470 with a Ryzen 3000/5000 is Gen4-capable on
the primary slot, and `lspci` capabilities need root on this box. **The numbers above assume Gen3 (~14 GB/s
practical); at Gen4 the staging cost halves and the resident-KV rejection narrows from 2.5× to ~1.3×.** A single
timed H2D run would settle it and should be done before step 1 is sized.

## Order of work

1. **Host-staged K/V grow** — **done**, `b7b38c5` on `kv-stage`. See "Step 1, done" below.
2. **Item 3 on Inkling** (K/V loan) — **not worth it, measured.** See "Step 2, not worth it". The plan's ~254 slots
   was written when the floor was `2 *`; measured against the reland the whole K/V term is 334 slots at 64K q8,
   step 1 already takes 149 of them, and the 185 left cannot safely be reached because the growth needs free VRAM
   the loan has already spent.
3. **Re-bench 16K-after-4K before writing the scratch step** — **done, the scratch step is dropped.** At `--ctx
   65536`, 16K as the first prompt runs 1224.9 tok/s prefill / 52.4 decode, and 16K after a 4K prompt 1222.4 / 53.1,
   with the pool at 1610 slots both times. The second prefill is at rate, so `state_bytes`' scratch reservation is
   doing its job and there is nothing for an Inkling scratch loan to recover.
4. **Qwen: the growing K/V** — **measured, and it is the payoff.** Flipping the `grow` flag for MoE models
   (`gpu_model.rs:735`, under `STRATA_KV_GROW_MOE` as a probe) starts every cache at 512 positions and doubles on
   demand. Qwen3.8-Flash-Next, `--ctx 131072 --kv q8 --mtp 0 --vram-margin 2048`, desktop holding VRAM:

   | prompt | fixed K/V | growing K/V |
   |---|---|---|
   | 4K prefill / decode | 122.5 / 9.2 | 308.4 / 20.1 |
   | 4K resident experts | 2209 | 2928 |
   | 32K prefill / decode | 253.4 / 9.1 | 300.6 / 19.7 |
   | 32K resident experts | 2209 | 3216 |

   The plan up front drops from 1.6 GB of K/V to 6 MB, and the slot line from 5175 MB to 6861-7536 MB. Unlike the
   Inkling loan this needs no lend/refill: `kv_need`/`kv_resize` already exist, keep their rows, and
   `graph_clear()`. What step 4 still owes is the safety the probe does not have — see "Step 4, open" below.
   The lend/refill API over `ExpertCache` (the original item 3 machinery, items 1-2 of "Design for
   RustingStrata") is **not** on the critical path; the scratch is a separate 1.46-5.4 GB and remains the biggest
   remaining item if it is wanted.

   Measure the rest with Flash-Next at 120K (`handoff_qwen/harness.py`) against the table in `handoff_qwen.md`.

## Step 1, done: host-staged K/V grow

`prepare` copies each growing slot's K and V rows down to host RAM, frees both buffers, allocates the new ones and
copies back. Only one K/V buffer per layer is ever live, so `state_bytes` counts the K/V rows once and the growth
margin is `n * (new_cap - cap) * row`, not `2 * n * new_cap * row`.

The failure path matters: the allocator frees the old buffers before allocating, so a failed growth must put the
staged rows back at the old cap before returning, because every caller's fallback runs `to_host` on them and with
`--kv q8` the host slots cannot hold those rows at all.

The graph key now hashes `sl.v.addr()` as well as `sl.k.addr()` (`step_fast` and `core_graph`). It hashed only `k`.
That was safe while the new buffer was allocated before the old was freed; with free-then-allocate the allocator
can hand `v` a block at an address `k` already holds, and a stale graph would replay against the wrong V rows.

Measured on RX 9070 XT, interleaved A/B in one session (browser holding VRAM, so both branches see it):

| | reland | step 1 |
|---|---|---|
| pp 4096 | 1139 / 1158 | 1217 / 1346 |
| pp 65536 | 659 / 665 | 694 / 710 |
| q8 pool slots at 64K | 1664 | 1849 |
| f16 pool slots at 64K | 1329 | 1664 |

Greedy 32-token text at `--ctx 65536` is byte-identical between the branches across repeated runs. `cargo test
--lib`, the HIP `inkling2_forward`/`inkling2_ctrl`/`inkling2_prefill`/`kv_q8`/`backend` binaries all pass.

## Step 2, not worth it: the K/V loan on Inkling

The test was the most optimistic form of item 3: delete the K/V term from `state_bytes` entirely (no loan
machinery, the whole reservation handed to the pool) and read the pool sizes.

| `--ctx`, q8 | reland (`2 *` floor) | step 1 | no K/V reserve at all |
|---|---|---|---|
| 4096 | 2033 | 1988 | 2000 |
| 16384 | 1986 | 1953 | 1999 |
| 65536 | 1664 | 1813 | 1998 |

Read it against the reland, which is where item 3 started: the whole K/V reservation is worth **334 slots** at 64K
q8, and step 1 already delivers 149 of them. Item 3's remaining half is **185 slots** in a 3.16 GB pool, 46 at
16K, 14 at 4K — and that is the ceiling with the reservation removed entirely, not the ~254 this plan predicted for
item 3 on top of step 1.

It cannot be reached in practice either. The no-reserve build at `--pp 65536 --kv q8` runs **280 tok/s prefill**
against ~700 with the reserve; at `--kv f16` it sat at 16.95 GB of 17.1 for over an hour without finishing,
re-dropping pool layers the whole time. That is the failure the reserve prevents: once the K/V has consumed the
loaned slots, the next growth has nowhere to come from, and the growth needs `n * (new_cap - cap)` free at the
moment the pool is already spent. A loan that worked would have to lend and reclaim across all ~12 growth steps,
against a measured prize of 185 slots and exactly that failure mode.

**Conclusion:** item 3's Inkling half should not be written. Its Qwen half (step 4) is a different case — there the
reserve is the full `--ctx` up front, not a doubling, and the step-4 probe measured it as a large win.

## Step 4, open: the Qwen growing K/V, and what it still owes

`STRATA_KV_GROW_MOE=1` (`gpu_model.rs:735`) proved the win: 4K prefill 122.5 → 308.4 tok/s, decode 9.2 → 20.1;
32K prefill 253.4 → 300.6, decode 9.1 → 19.7; resident experts 2209 → 2928 at 4K and 3216 at 32K; 120K growing
(prefill 217.2 vs the fixed baseline's 208.1, `--tg 8`, single reps) grows through eight doublings to 131072
rows without an OOM at `--vram-margin 2048`. What it does **not** yet have, in the order they should be fixed:

1. **Out of VRAM at a growth.** `kv_resize` (`gpu_model.rs` ~1404) allocates every layer's new cache up front and
   returns an error if any fails; there is no release of expert slots first. This is exactly what step 1's `room()`
   path does for Inkling — and the 120K run did not reach the failure: the 2048 MB margin covered every doubling
   (the last one needs 1632 MB of new caches with the old 816 MB still live). The margin is a blurry forcing
   knob — it comes off the pool budget (gpu_model.rs:1157) and the pool's 0.9-retry leaves part of that budget
   unconsumed, so real headroom is margin + unconsumed budget. `STRATA_EXPERT_MB=9000` pins the pool outright
   and leaves ~0.9 GB free, so the 64K→131K doubling fails ~5 min into prefill; that is the run that forces
   the error path, once the fix exists.
2. **`kv_resize` has the transient doubling step 1 removed on the Inkling side.** It allocates each layer's new
   cache before freeing the old one, so a growth needs `old + new` at once. Host-staging the rows per layer, as
   step 1 does, halves that; on the Qwen path it is simpler still, because `kv_rows()` already bounds what is read.
3. **Reused-prefix regrow — the read-past-rows first feared here is not in the code; the flow is untested.**
   `unpark` grows the slot before restoring it (`kv_need(self.cur, p.ids.len())`, gpu_model.rs:1920), and
   `unstash`/`restore_state` copy only the recurrent buffers — no KV bytes; the stash's KV rows are the live
   slot's own, and `reset`, the only path that drops them (the shrink), clears `sys` and `saved_ids` with them.
   What nothing covers is the serve flow the growth makes real: park at a grown cap, `reset` shrink between
   requests, the next turn's `unpark` regrow. `bench` cannot reach it (it never passes `--prompt-cache`), and
   serve's `prefill_slots_run` kv_needs the full prompt before `cache_begin`. Write that test before the flag
   defaults on.
4. **Shrink policy.** `reset` already shrinks a grown slot back to `kv0` and zeroes the new caches
   (`gpu_model.rs` ~1227), so a server gives the VRAM back between requests. That is the right behaviour; it wants
   a test, not a change.

The lend/refill API over `ExpertCache` is **not** on this path. The prompt scratch (1.46-5.4 GB) still is the
largest remaining item, and it is where Strata's lending actually pays; treat it as the next plan, not this one.

## Risks and checks

- **Pinned views (silent).** Above: parity runs are the check, not crashes. Every lent slot must be unpinned
  before its bytes are written.
- **`ts` growth.** A lend/refill cycle re-pins every expert in the loan, roughly 2 entries per slot per prompt.
  The reland's free list (`take_ts`/`give_ts`, `mat.rs` ~36-55) keeps `ts` at its high-water mark, so this is
  bounded rather than a leak, but a 130-slot loan roughly doubles the churn per prompt.
- **Numerics.** Lending changes which experts run on the GPU and which on the CPU, so output differs the way any
  placement change does. Parity runs keep `--fixed-experts`, which must disable lending or lend deterministically.
- **Two cards (`--device 0,1`).** Each part lends from its own arena. Strata's split rules are in `generate.cpp`
  ~6282-6380 and are more involved. Start with one card and refuse lending on a split.
- **No profile or a tiny cache.** Below the lend floor (128 slots in Strata), fall back to today's own-buffer
  scratch.

## Not decided

- Whether the Qwen growing K/V (step 4) lands as its own PR or with the scratch work.
- Whether `--prefill-head-alias` is worth it here. The output head is ~0.5 GB on Flash-Next and Inkling.
- The Qwen prompt-scratch lend/refill (1.46-5.4 GB): side-stream table updates or deferred per-copy updates (the
  risk list above applies; its Inkling half is closed by "Step 2, not worth it"). This is now a plan of its own.

## Measured on the reland branch (RX 9070 XT, gfx1201, 2026-11-28)

`reland-pool` runs `bench --pp 4096,65536 --tg 2048` without dropping the pool: prefill 1143 tok/s at 4K and
657 at 64K, decode 52.7 and 31.2, peak VRAM 13.6 GB of 17. Profiling changed these by under 1% (1152/659,
52.8/31.4), so `STRATA_DS_PROF=1` is usable for counts without discounting the rates.

These runs used the **default `--kv f16`**, not q8, so the reserve is about twice the q8 figures
above assume. At 64K (f16) the pool holds 1197 NVFP4 slots against 1742 at 16K, both because `2 * kv(max_ctx)` was
reserved for growth and because f16 doubles it. A q8 run at the same context holds 1246 at 64K.

Decode falls with the slot count, since the misses run on the CPU worker. Peak VRAM was 13599 MiB of 16384 MiB
(13.3 GiB of 16 GiB). The free-at-peak 2.8 GiB is not the recoverable figure: the fixed terms (score buffer,
scratch, the 512 MB reserve) stay, and the staging and loan steps recover only the doubled kv term — about
2.28 GB at q8 64K, 4.56 GB at f16.

**After step 1** (f16, `--ctx 65536`): the pool holds 1664 NVFP4 slots at 64K against the reland's 1329, and 64K
decode went 32.2 → 33.5 tok/s in the same interleaved pair. The "2.28 GB / 4.56 GB recoverable" above was the
estimate for removing the whole doubled term; step 1 removes half of it and measured 335 f16 slots, in line with
that. What remains of that estimate is what step 2 priced at 185 q8 slots and found unreachable.
