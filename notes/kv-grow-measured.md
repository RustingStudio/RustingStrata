# Qwen growing K/V: measured on the merged tree, and why the flag stays off

2026-12-01, worktree `kv-stage` after the `sparse-read` + `main` merges (`6309b1e`). Qwen3.8-Flash-Next
UD-IQ4_XS, RX 9070 XT, HIP, `STRATA_MLOCK_EXPERTS=1`, `--vram-margin 3000`, non-repeating 32K filler prompt
(`/tmp/claude/qfn-resident/prompt32k.txt`), one rep a cell.

## The flag

`STRATA_KV_GROW_MOE=1`; off by default (`gpu_model.rs:740`). Nothing here flips it.

## Ladder: fixed vs growing, same session

| pp | fixed decode | growing decode | residents fixed → growing |
|---|---|---|---|
| 8000 | 35.8 | **37.7** | 3360 → 3504 |
| 32000 | 33.7 | **35.2** | 3072 → 3457 |
| 64000 | 42.3 | **44.7** | 2736 → 3456 |
| 120000 | 30.6 | 30.6 | 2112 → 3409 |

Prefill at 120K (`--tg 16`): fixed 741.7 tok/s, growing 756.0. Decode there ties at 30.6 across two runs.

Growing is never worse and is 2.6-5.2% better where KV costs most; it buys 144-1300 resident experts. The 120K
decode tie is real, not noise in the flag's favour.

## The failure, and what it means for a default

`STRATA_EXPERT_MB=9000 --pp 120000` forces the pool to take the VRAM the growth needs. At `--vram-margin 3000`
the run completes, releasing expert slots ten to sixteen times (65-183 MB each) as it goes.

At `--vram-margin 2048` the same command failed once with

```
error: no VRAM to grow a slot's KV cache to 120320 positions (lower --parallel or --ctx): hipMalloc: out of memory
```

and passed on a second run with 16 releases. The release path works; at a tight margin it can still lose the race,
because the allocation, the release and the retry are not atomic and free VRAM at the growth depends on what the
desktop and the driver held.

The fixed-KV path at the same margin and prompt completes (754.8 tok/s prefill, 31.4 decode). So growing K/V can
abort a run where the default cannot — rare, margin-dependent, and not acceptable for a default.

## Why there is no small fail-safe

The obvious fix, "keep the rows the slot has and carry on", is not safe: `kv_store` addresses absolute positions
and every "context full" guard compares against `ctx`, not the cache's cap, so a capped cache would be written
past its end. There is no cheap fallback that aborts safely into a running decode.

What makes the flag safe is a sliding window on the capped cache: keep the last `cap` positions and rebase
positions onto the window, so the attention path knows the window and the position arithmetic shifts. That is a
feature, not a clause — it is the next piece of work, and `plan-borrowing.md`'s VRAM side of it is already
scoped there.

## Verified on the way

`reset_shrinks_a_grown_slot` and `unpark_regrows_a_shrunk_slot` (gpu_model.rs tests) pass against the model with
bitwise-equal logits across a park → reset-shrink → unpark-regrow cycle; reruns are deterministic. MTP-head K/V is
allocated at `ctx` and never resized, so a shrinking reset cannot write past it; the head's rows are not zeroed on
a shrink, which is an inconsistency with the non-shrinking path and not a bug (it only reads rows it has written
since the reset).

`cargo test --lib`: 199 passed, 1 ignored, before and after the flag discussion.
