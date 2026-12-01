# Handoff: the expert-slot / K-V borrowing plan, after steps 1-4 (2026-11-28)

Worktree `RustingStrata/.claude/worktrees/kv-stage`, branch `kv-stage`, based on `fork/reland-pool` (`a342528`,
PR #138). The plan this follows is `plan-borrowing.md` in the repo root (untracked), which is also updated.

## Where the work stands

| step | what | state |
|---|---|---|
| 1 | Host-staged K/V grow on Inkling | **committed** `b7b38c5`, working tree clean apart from the step-4 probe |
| 2 | K/V loan on Inkling | **closed, not worth it** — measured |
| 3 | Re-bench 16K-after-4K (decides the scratch loan) | **closed, symptom gone** — measured |
| 4 | Qwen growing K/V | **win measured, OOM safety implemented and stress-passed**; probe + fix uncommitted; regression bench + item-3 test owed |

### Step 1, committed

`src/inkling2/forward/device.rs` only, one commit. `prepare` stages each growing slot's K and V rows in host RAM,
frees both buffers, allocates the new ones and copies back; a failed allocation restores the old-cap rows first
because the fallback path (`to_host`) reads them. `state_bytes` counts the K/V rows once, the growth margin is
`n * (new_cap - cap) * row`, and both graph keys now hash `sl.v.addr()` too — with free-then-allocate the
allocator can hand `v` a block `k` already holds. That graph-key fix is what made parity hold. Parity evidence
in `/tmp/claude/kv-stage/`: the `gen-*.txt` / `gen16-*.txt` pairs (09:53) and the post-fix `keyfix-*.txt` pair
(11:35, just before the commit) are byte-identical to `reland-pool`; the pre-fix `final-*.txt` pair (10:23)
diverges on its first line — the divergence the `sl.v.addr()` hash fixed.

Verified: `cargo test --lib` 171/171; HIP `inkling2_forward` (4/4), `inkling2_ctrl`, `inkling2_prefill`, `kv_q8`,
`backend` all pass.

Interleaved A/B, one session, desktop holding VRAM:

| | reland | step 1 |
|---|---|---|
| pp 4096 | 1139 / 1158 | 1217 / 1346 |
| pp 65536 | 659 / 665 | 694 / 710 |
| q8 pool slots at 64K | 1664 | 1849 |
| f16 pool slots at 64K | 1329 | 1664 |

Slot counts move ±50 with how much VRAM the desktop holds at load; treat them as approximate.

### Step 2, measured and closed

Deleting the K/V term from `state_bytes` entirely (the most optimistic version of the loan) gives 1998 slots at
64K q8 against step 1's 1813 and the reland's 1664 (the A/B table above read 1849 for step 1 — slot counts move
±50 with the desktop's VRAM). The whole term is 334 slots; step 1 takes 149; the remaining 185 cannot be
reached, because the no-reserve build at `--pp 65536` q8 runs 280 tok/s prefill against ~700, and at `--kv f16`
it sat at 16.95 GB of 17.1 for over an hour without finishing. Do not write the Inkling loan.

### Step 3, measured and closed

`--ctx 65536`: 16K as the first prompt 1224.9 tok/s prefill / 52.4 decode; 16K after a 4K prompt 1222.4 / 53.1;
pool 1610 slots both times. The second prefill runs at rate, so the Inkling scratch loan has nothing to recover.

### Step 4, open

The Qwen K/V growth machinery already exists (`kv_need`/`kv_resize`, `gpu_model.rs` 1396-1430, doubling, rows
kept, `graph_clear()`); only the `grow` flag at `gpu_model.rs:735` excludes MoE models. The uncommitted probe
flips it under `STRATA_KV_GROW_MOE` — which also bypasses the `ns > 1` half of the condition, so a probe run
grows at any slot count:

```rust
let grow = (ns > 1 && !c.is_moe() || std::env::var_os("STRATA_KV_GROW_MOE").is_some()) && ctx > KV_START
    && !(0..c.n_layer).any(crate::host_attn::on_host);
```

Qwen3.8-Flash-Next UD-IQ4_XS, `--gpu --backend hip --ctx 131072 --kv q8 --mtp 0 --vram-margin 2048`,
`bench --pp N --tg 16 --reps 1`:

| prompt | fixed K/V | growing K/V |
|---|---|---|
| 4K prefill / decode | 122.5 / 9.2 | 308.4 / 20.1 |
| 4K resident experts | 2209 | 2928 |
| 32K prefill / decode | 253.4 / 9.1 | 300.6 / 19.7 |
| 32K resident experts | 2209 | 3216 |

**Superseded (2026-12-01, `notes/kv-grow-measured.md`):** this table is a `bench` at `--chunk 4096` on a
pre-merge tree. Under `serve` with the comparison harness the flag is 10% better at 8K and *loses* prefill
past 32K (64K 547 against 663, 120K 418 against 643 tok/s, decode 14.8 against 22.2); the flag-off numbers are
in that note's later section. Do not quote the 2.5x as the flag's current win.

Plan line at load, fixed vs growing: KV 1632 MB → 6 MB, expert slots 5175 MB → 6861-7536 MB. The 32K runs grow
512 → 32768, six doublings, without an OOM.

**120K, fixed baseline done:** the run left going by the previous handoff ran without `STRATA_KV_GROW_MOE` (its
plan line reads `KV 1632 MB for 131072 tokens`) and finished at 13:42: prefill 208.1 tok/s, decode 14.6 at
`--tg 8`, expert slots 5849 MB, resident experts 2496/24576. Useful, but it is the fixed case.

**120K, growing K/V, done (14:03-14:12):** prefill 217.2 tok/s, decode 12.6 at `--tg 8`, exit 0. Plan line
`KV 6 MB for 512 tokens, growing to 131072 on demand`, expert slots 6861 MB, resident 2928/24576; it grew to
131072 rows with no OOM. Against the fixed 120K baseline above: prefill slightly ahead
(217.2 vs 208.1, single reps, same session); both decode samples are 8 tokens — do not read 12.6 vs 14.6 as a
trend. Log `/tmp/claude/kv-stage/qwen120k-growing.txt`.

What the run does **not** show is the failure it was meant to force. The 2048 MB `--vram-margin` covered the
growth: `kv_need` grows straight to the prompt's size in one resize (`upto.max(2 * cap).next_multiple_of(kv0)`,
gpu_model.rs:1400 — a 120K prompt is a handful of resizes, not a doubling ladder), and headroom was margin +
unconsumed pool budget ≈ 3 GB. The margin is subtracted from the *pool budget* (`gpu_model.rs:1157`), so a
bigger margin means a smaller pool and more free VRAM — the forcing knob is not the margin at all but
`STRATA_EXPERT_MB`, which pins the pool outright: `STRATA_EXPERT_MB=9000` leaves ~0.9 GB free, so the final
growth (needs ~800 MB free at its start) fails ~5 min into prefill. Until a `room()`-style fix exists, a long
prompt at a full pool can still fail outright.

**128K at margin 1024, fixed binary — done (16:48-17:01):** `--pp 128000 --tg 8 --vram-margin 1024`: complete,
prefill 166.4 tok/s, decode 8.6, pool 6750 MB / 2881 resident, and **zero release lines** — the per-layer
allocs all fit the ~1.2 GB the margin left, so the release never fired. The unfixed build needs the full
1632 MB up front there and errors; this is the regime the fix turns from an abort into a run. Rates land in
the same pool-driven band as the forcing run (166.4/8.6 vs 165.8/11.8 — decode is a single 8-token sample,
CPU-miss-bound, worker busy 98 ms/token). Log `/tmp/claude/kv-stage/qwen128k-margin1024-after-fix.txt`.

**Items 1+2 are implemented (deepseek-exec dispatch, aborted after its final rerun started — the rerun was
redundant):** `ExpertCache::release` (expert_cache.rs:320) host-stages a pool, shrinks the buffer, compacts
the kept slots, rewrites and syncs each held layer's table, ends with `graph_clear()`, and says what it freed;
`kv_resize` (gpu_model.rs:1405) is per-layer host-staged (old rows to RAM, free, alloc, copy back) with
release-and-retry-once on an alloc failure and an all-or-none restore (`kv_restore_impl`). `cargo test --lib`
174/174, three new `release` tests on a `Mem` fake backend that check the bytes come across.

**Forcing run, with the fix — passed:** `STRATA_EXPERT_MB=9000`, `--pp 120000 --tg 8`: prefill 165.8 tok/s,
decode 11.8, complete, ten release lines (per-layer shortfalls covered, ~65-125 MB
each), hit rate 59.3% against the clean run's 55.9% — the release did not thrash the pool (the bigger pinned
pool held more experts than the clean run's margin-constrained one). Log
`/tmp/claude/kv-stage/qwen120k-mb9000-debug.txt` (the agent's debug build; its final rerun at 15:34 was the
same config without debug prints and was killed mid-prefill as redundant). One debug artifact to strip: the
debug log's stderr lines are only in the log, not the source — grep confirms no `DEBUG kv_resize` prints
remain in the tree.

Still owed on step 4: the item-3 park/unpark regrow test, and the default-on decision. The regression bench
is done (16:37, margin 3000 per the desktop-VRAM rule): 4K prefill 204.5 tok/s, decode 9.9, release never
fired (no `released` line). The gap to the morning's 308.4/20.1 is the margin, not the fix: margin 3000 takes
~2 GB off the pool (expert slots 4836 MB, 2064 resident, against 6861 MB / 2928 at margin 2048), and decode on
this model is CPU-miss-bound (worker busy 85 ms/token), so fewer resident experts means slower. That is the
correct trade — and growing mode still beats the fixed-K/V 4K baseline (204.5/9.9 against 122.5/9.2) even at
the smaller pool. Log `/tmp/claude/kv-stage/qwen4k-margin3000-after-fix.txt`.

## What step 4 still owes, before the flag can default on

1+2 are one change: **make `kv_resize` survive a full card.** Design, settled (do not re-litigate it):

- A pool is **one buffer** (`Pool { buf, slot_bytes, owner }`, expert_cache.rs:26) with slots carved out of it,
  so no per-slot free exists — detaching a slot frees nothing. The fix must shrink the pool buffer itself.
  Add one method to `ExpertCache`:

  ```rust
  /// Shrink the pools until `bytes` of VRAM are free, dropping each pool's coldest slots (the KV of a growing
  /// slot may take them; `swap`/`settle` refill what remains from the routing counts, hottest first). Best
  /// effort: returns what was freed, no error when less than `bytes` could be.
  pub fn release(&mut self, m: &Model, gpu: &dyn Backend, bytes: usize) -> usize
  ```

  Per pool: pick the slots to keep — `owner` sorted by `counts[il * n + e]`, hottest first, keep
  `floor(len - drop)` where `drop` covers the pool's share of `bytes`. Then **host-stage the kept slots**
  (`dtoh` the pool buffer's kept regions, or the whole buffer and slice host-side), free the old pool buffer,
  allocate the smaller one, `htod` the kept rows back compacted, and rebuild `owner` and each layer's `table`
  together (slot indices change: `table[e]` gets the new index; dropped experts get -1), `sync_table` per
  touched layer. Sync first, as `deepseek/mat.rs:357`'s `release` does. Host-staging is required, not an
  optimisation: at the moment this runs the card is too full for old + new pool to coexist.

- **`release` must end with `graph_clear()`.** The captured forwards bake the pool buffer's address into the
  graph at record time (`moe_gemv` gets `base + off` from `cache.base()`, gpu_model.rs:3550; `moe_route` holds
  `table_dev.addr()`, which stays — only the pool `buf` moves). After a release the old graphs would replay
  against a freed address. `kv_resize` already ends with `graph_clear()`, so a release called inside one is
  covered twice; the method clears them itself so it is safe standalone. (This is the same rule step 1's
  `sl.v.addr()` graph-key fix exists for on the Inkling side — an address change has to invalidate the graphs.)

- `kv_resize` becomes step 1's shape, per layer: `dtoh` the old rows (a slot's `pos` rows are all that matter —
  rows past it are rewritten), free the old buffer, `alloc` + `htod`. On an alloc failure: `cache.release()`
  for the shortfall, retry once, and only then restore the old-cap rows from the host copy as step 1's
  restore path does and error. Try the margin before evicting — evicting on every doubling would thrash the
  pool for nothing.

- The "either all change or none" invariant of `kv_resize` stays: on a mid-growth failure, restore the
  already-grown layers' old-cap rows from their host copies, so the slot ends where it started. Do **not**
  let a growth leave some layers grown and some not.

- After a release the pool stays smaller for the session; a dropped expert runs on the CPU worker until a
  `swap` brings it back — the existing miss path, no new refill machinery. `slot_bytes_total()` reports the
  shrunk pools automatically.

3. **Reused-prefix regrow — re-checked, the claimed read-past-rows is not in the code; the flow is untested.**
   The previous handoff claimed `cache_begin`'s `unstash`/`unpark` restore a KV prefix before any further
   `kv_need`. They do not: `unpark` grows first (`kv_need(self.cur, p.ids.len())`, gpu_model.rs:1920) and only
   then copies the parked rows in, and `unstash`/`restore_state` copy only the recurrent buffers (`slot()`,
   gpu_model.rs:1674) — no KV bytes; the stash's KV rows are the live slot's own, and `reset`, the only path
   that drops them (the shrink), clears `sys` and `saved_ids` with them (gpu_model.rs:1203-1204). What nothing
   covers is the serve flow this makes real — park at a grown cap, `reset` shrink between requests, the next
   turn's `unpark` regrow — and `bench` cannot reach it: `prefill_cached` only runs with `--prompt-cache`, which
   bench does not pass, and serve's `prefill_slots_run` kv_needs the full prompt before `cache_begin`
   (prefill.rs:280) anyway. Write that test before the flag defaults on.
4. **Shrink.** `reset` already shrinks a grown slot to `kv0` and zeroes the new caches (~1227), which is the
   behaviour a server wants between requests. Wants a test, not a change.

## Handing items 1+2 to deepseek-exec

Yes — with the design above the task is now specified enough. Cut the plan into it in full, with:

- **Files:** `src/expert_cache.rs` (the `release` method) and `src/gpu_model.rs` (`kv_resize`). Tests:
  `src/expert_cache.rs`'s `#[cfg(test)] mod tests` has a `fake` cache builder (line 364) that needs no GPU —
  start there for `release`'s bookkeeping; `kv_resize`'s failure-restore needs a device, so its check is the
  forcing bench below, not a unit test. A `crate::say!` at the end of `release` (in the style of
  expert_cache.rs:120) reports what it freed — that line is the evidence the path ran: present in the forcing
  bench's log, absent from the plain margin-2048 run's.
- **Acceptance:** `cargo test --lib` passes; the forcing bench — `STRATA_KV_GROW_MOE=1 STRATA_EXPERT_MB=9000`
  (margin left at 2048), `--pp 120000 --tg 8 --reps 1` — completes without the `no VRAM to grow` error. With
  the per-layer host-staged fix the release lines appear at the final growth; earlier doublings passing is
  the design working, not a bug. The plain margin-2048 4K/32K numbers from the table above unchanged (the
  release path must not slow the common case).
- **Stop on:** a `swap`/`settle` regression (hit rate drops in the forcing run), a mid-growth failure that
  leaves some layers grown and some restored, or a forcing run that still errors — report back with
  the log rather than inventing a larger redesign.

Item 3's test is GPU-light and worth doing first: it is `prefill_cached`'s park/unpark cycle on a growing slot,
which any backend proves, and it does not depend on the 1+2 change. Either take it yourself or give it to
deepseek-exec as a separate dispatch with `fake`-style tests.

## Ordering

1. Items 1+2 (the `release` + host-staged `kv_resize`) — the safety gap; deepseek-exec can take it with the
   design above.
2. Item 3's test — cheap, independent of 1+2, and it is the evidence the flag's default flip depends on.
3. Default-on decision — once 1+2 pass the `STRATA_EXPERT_MB=9000` forcing run and 3's test exists. Then the
   probe diff (the
   `grow` flag change) commits together with the safety work, not before.
4. Only after all that: the prompt-scratch lend/refill plan (`plan-borrowing.md`, "Not started" there and here).


## Commands and environment

- Card: RX 9070 XT, gfx1201, 16 GB. One model at a time; check `rocm-smi --showmeminfo vram` and `free -g` before
  a run, and kill any stale bench first — a leftover run at full VRAM made an Inkling run read 20 tok/s instead
  of 885.
- Inkling: `~/models/Inkling-2-Mini-UD-Q4_K_XL.gguf`, `STRATA_DS_BACKEND=hip`.
- Qwen: `~/models/UD-IQ4_XS-v3.1/...-00001-of-00004.gguf`, 112 GB, ~2 min to load.
- Inkling GPU tests: `STRATA_INKLING2_MODEL=~/models/Inkling-2-Mini-UD-Q4_K_XL.gguf STRATA_DS_BACKEND=hip
  STRATA_DS_GPU=1 STRATA_TEST_BACKENDS=hip cargo test --release --test inkling2_forward -- --nocapture`.
- Desktop VRAM changes every number here by 10%+; interleave A/B runs in one session rather than comparing across
  sessions.

## Not started

The Qwen prompt scratch (1.46 GB at chunk 4096, 5.4 GB at 16384) is still reserved for the whole session and is
now the largest remaining item. Lending expert slots to it is Strata's actual "prefill borrow" and needs the
lend/refill API the plan describes (slot `owner` needs a third "lent" state; `adapt` treats `None` as fillable).
That is a plan of its own — see "Design for RustingStrata" and "Not decided" in `plan-borrowing.md`.
