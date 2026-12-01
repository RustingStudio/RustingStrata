# Dispatch: QSA gather prefill kernel + serve reset A/B (stream 1 steps 1-2, stream 2 fix probe)

Work in `/home/hannes/git_extern/RustingStrata/.claude/worktrees/sparse-read` (branch `sparse-read`,
HEAD a0ae1ec). Read `plan-gap-to-strata.md` in the repo root first — sections "Stream 1, corrected by
reading Strata's kernel" and "Measured, stream 2 step 1" are the ground truth for what follows. Do not
re-derive the pricing or the probe results; both are settled.

Model: Qwen3.8-Flash-Next UD-IQ4_XS shard 1 (`~/models/UD-IQ4_XS-v3.1/...-00001-of-00004.gguf`), arch
`qwen4exp`, nh=24 nkv=2 hd=256 (G=12), idx_top_k=2048 cells, 48 layers, prefill chunk 4096 (no hip
calibration file; the engine defaults it). GPU: gfx1201, HIP backend, 64 KiB workgroup shared memory.

## Part A — the serve reset A/B (small, do first, it unblocks a commit)

**Superseded (2026-12-01):** this part shipped as `STRATA_NO_RESET_COUNTS`, and `main`'s #139 then replaced the
per-prompt count reset with `keep_decode_set`, which does what the flag was an A/B for. The flag and the reset are
both gone from the tree; the text below is kept as the record of the measurement, not as an instruction. Read the
code, not this section, for how serve places experts now.

`src/main.rs:3856` calls `g.set_decode_only(true)` on the serve path; that sets
`reset_counts_after_prefill` (src/gpu_model.rs:3629), and `prefill_with`
(src/gpu_model/prefill.rs:226) then calls `self.reset_counts()` after `adapt_experts()`. Measured
effect (plan doc, "Measured, stream 2 step 1"): the first serve reply decodes at 20.8 tok/s with hit
31.8% where the same binary on the bench path decodes 29.9-31.1 with hit 60-62%; the repeated-prompt
reply (no settle, counts kept) decodes 35.6 with hit 71.2%.

**Change:** gate the reset on a new env var, default *off* (i.e. serve keeps the counts):

```rust
// prefill.rs, in prefill_with, replacing the unconditional reset:
if self.reset_counts_after_prefill && std::env::var_os("STRATA_NO_RESET_COUNTS").is_none() { self.reset_counts(); }
```

Match the file's comment style: update the comment at that line (and the `set_decode_only` doc
comment, src/gpu_model.rs:3626) to say the reset is `STRATA_NO_RESET_COUNTS`-gated and why (the
measured first-reply regression). Read `std::env::var_os` once — the file reads env vars inline
elsewhere (`STRATA_PF_ADAPT` at prefill.rs:215), follow that pattern.

**Check:** `cargo test --lib` passes (the tree's own tests; 174 expected on this branch — if a count
differs, report it, do not fix silent). `cargo build --release` succeeds.

**Stop and report if:** any test fails for a reason other than the pre-existing
`spirv_is_fresh` (known stale on this tree).

## Part B — the gather kernel (the larger edit)

Reference kernel: `/home/hannes/git_extern/Strata/src/kernels/cuda/qsa_prompt_attn.cu`,
`prompt_attn_wmma_kernel` (the gfx12 path; note it is NVIDIA-WMMA-shaped — we port the *structure*,
not the WMMA; our dots are plain fp32 like `attn_decode_t`'s). Our own decode gather to mimic:
`attn_decode_t` (src/cuda/kernels.cu:4063-4230) — the `sel` cell-list consumption, `ldkv` dequant,
online softmax, PV accumulation. Our tile path being replaced (QSA case):
`attn_prefill_t` (kernels.cu:4538), called from `src/gpu_model/prefill.rs:649` via
`attn_prefill_m` (backend.rs:492, hip/mod.rs:837).

### B1. Host: cell lists in prefill (small, no kernel change yet)

Today prefill calls `qsa_select` in mask mode (`mw > 0`) per 64-row group (prefill.rs:629-632) and
passes `(mask.addr(), mw)` to `attn_prefill_m`. Cell-list mode (`mw=0`) already exists in the kernel
(kernels.cu:5162: `sel` row = `[count, cells...]`, count -1 = dense row) — it is what decode uses.

- `QsaBufs::sel` (src/gpu_model.rs:1095) is sized `TMAX * sst` today; grow it to
  `pf_chunk * sst` when `pf_chunk` is set (sst = `1 + idx_top_k + 4` — see gpu_model.rs:1092). The
  decode path uses `sel` too (gpu_model.rs:3453) — it indexes rows 0..TMAX of the same buffer, so the
  larger size is compatible; do not change decode's addressing.
- In prefill.rs:618-637, under a new env gate `STRATA_QSA_GATHER` (read it once per call like
  `STRATA_PF_ADAPT` is), call `qsa_select` with `sel = b.sel.addr() + (4 * r0 * sst)`, `mask = 0`,
  `mw = 0` — cell-list mode — and remember `(b.sel.addr(), sst)` for the attention call. Without the
  gate, the mask path runs exactly as today (the A/B instrument must be same-binary).

### B2. Kernel: `attn_prefill_gather` (the new kernel, kernels.cu)

Grid `(T, nkv)`, block 128 threads (4 warps). Per block: token `qi = blockIdx.x`, kv head
`kvh = blockIdx.y`. Read `sel` row `qi`: `int* s = sel + (size_t)qi * sst;` count `n = s[0]`
(-1 → dense: fall back to attending keys `0 ..= pos` — same as a null mask today; simplest correct
shape: treat count -1 as "mask null" and call the existing tile path from Rust, see B3). Cells
`s[1..n]` are ascending key positions.

Per block state: q rows `[G][HD]` fp32 (loaded from `q + qi * nh * HD + kvh * G * HD`), online
softmax per row (m[G], l[G], acc[G][HD/4] per thread in the layout of your choice), iterating the
cells in chunks of CH=32 like `attn_decode_t`'s C-loop:

- K/V row for cell c: `size_t r = ((size_t)c * nkv + kvh) * HD;` dequant with the file's existing
  `ldkv<K_MODE, PER, TQ_KBITS>` / `ldkv<V_MODE, PER, TQ_VBITS>` helpers at `hd = 256`, `PER = 8`
  (32 lanes × 8 dims = 256) — the same bits `attn_decode_t` uses, so a score of the same (q, k) pair
  matches the decode path's, and the accumulation order over ascending cells matches the tile path's
  ascending tiles: parity is bit-exact if the FMA sequence per pair is the same — do not re-order the
  dots (no contraction-changing transforms; `attn_decode_t` has a comment about exactly this at its
  V refill).
- Score warp reduction and online softmax exactly as `attn_decode_t` does (warp_sum_scatter, expf,
  rescale). No sink, no window on this model (pass 0s; assert or ignore otherwise — this model has
  neither).
- Output: `out + qi * nh * HD + (kvh * G + i) * HD`, normalized by `1/l` like the tile path's epilogue.

Declare it `extern "C" __global__ void __launch_bounds__(128) attn_prefill_gather(...)` with the
same leading parameter list as `attn_prefill_256` plus `const int* sel, int sst` — and add the
`DEF`-style launch only for hd=256 (this model; bail in Rust for other head dims).

**Kernel registration (easy to miss, breaks at run time not compile time):** the HIP backend loads
kernels by name from `crate::cuda::KERNELS` (`src/cuda/mod.rs:20`, a 71-entry array used by
`kernel_names()`, cuda/mod.rs:483, which hip/mod.rs:520 chains). Add `"attn_prefill_gather"` to
`KERNELS` and bump the array length, or the launch will fail with "no kernel" at first use. The
`launch!` macro in hip/mod.rs takes the name string.

### B3. Backend + prefill wiring

- backend.rs: a new trait method (default: `bail!` like `qsa_select`'s default) —
  `fn attn_prefill_gather(&self, q, kc, vc, out, step, t, nh, nkv, hd, scale, sel, sst)`.
- hip/mod.rs: launch config `cfg((t as u32, nkv as u32), 128, smem)` — smem for q + softmax state
  (`8 * hd * 4` like the decode kernel's, plus `ss[G][C]`-sized scratch if you follow the decode
  layout; compute it in the Rust launcher as the decode one does, keep it ≤ 64 KiB).
- prefill.rs:649: under the same `STRATA_QSA_GATHER` gate, call the gather; *only when the mask path
  would have run* (`qm != 0` case) — the gate reads: when the gate is set and the QSA selection is
  active for this chunk (`self.pos + t >= QSA_POOL * (top + 1)`), use `attn_prefill_gather` with the
  `sel` lists; rows whose count is -1 (dense rows) are handled inside the kernel by walking
  `0..=pos` — or, simpler and preferred: pass a flag and let the kernel's dense case iterate
  `cell(i) = i` for `i <= pos` (the `cell` lambda trick `attn_decode_t` uses; ~2052+pos cells, same
  arithmetic).
  When the gate is set but the selection is not active (short chunk), keep today's dense
  `attn_prefill_m` call — the kernel is only for the QSA regime.

Keep the diff minimal: no new buffers besides the larger `sel`, no changed defaults, both paths in
the same binary. The env gate is the A/B instrument.

**Checks (in this order):**
1. `cargo build --release` (HIP build; the tree builds kernels via `src/hip/nvrtc.rs` — confirm how
   `kernels.cu` is compiled on this tree before editing launch code: `rg nvrtc src/cuda/mod.rs`).
2. `cargo test --lib` (same expectation as Part A).
3. Unit smoke on the device, no GPU time needed beyond load: the tree has
   `attn_prefill_matches_cpu` (hip/mod.rs:1131) — add a sibling test `attn_prefill_gather_matches`
   that builds a small synthetic case (t=128 rows, a fake `sel` of a few hundred cells, q8 kv) and
   compares the gather's output against `attn_prefill_m` with the equivalent mask (build the mask
   on the host from the same cells). Both paths on the same inputs, bit-exact. This test is the
   parity gate's fast version; the 112 GB greedy run is the slow one and is NOT yours to run
   (the card is shared; report the test passing and stop).

**Stop and report if:** shared memory exceeds the workgroup limit; the parity test cannot be made
bit-exact (report where the order diverges — do not "fix" by loosening the tolerance silently); the
`sel` buffer growth breaks the decode path's addressing (decode reads `sel` rows 0..TMAX — the
grow must keep that valid); any kernel compile error you cannot resolve in two attempts.

Report: the diff summary, `cargo test` output (counts), the parity test's output, and a NOT CHECKED
line listing what you did not run (the 112 GB greedy parity, the 4-size ladder — both are the
dispatching session's, they hold the GPU).
