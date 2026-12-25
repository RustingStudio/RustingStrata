//! Opt-in blocked CPU Flash Attention (`STRATA_CPU_FLASH_ATTN=1`) for single-query GQA attention.
//!
//! # Architecture & Extractability
//!
//! This module is intentionally model-agnostic and depends only on:
//! - [`super::KvBuf`] (PR #554) for native `F32` and `F16` KV-cache storage,
//! - [`crate::ops::reductions::ReductionPolicy`] / [`ReductionPrecision`] (PR #629) for
//!   selectable `F32` / `F64` normalization-sum accumulation, and
//! - [`crate::ops::pack_heads_into`] and [`crate::ops::packed_dots`] from upstream `ops.rs`.
//!
//! Visible KV positions are supplied by the caller as logical-to-physical cell indices
//! (`cells: &[usize]`), keeping this module compatible with contiguous caches, sparse/SWA
//! windows, and wrapped ring-buffer physical layouts (such as PR #580) without importing
//! any cache-management implementation.
//!
//! # Numerical Contract
//!
//! - **No implicit F32 → F16 downcast:** `KvBuf::F32` keys and values are read directly
//!   as `f32` slices; `KvBuf::F16` keys and values are widened to `f32` per tile/row into
//!   call/worker-scoped scratch buffers. Mixed `(F32, F16)` KV pairs are supported natively.
//! - **Reduction policy:** Attention scores (`q · k * scale`) and tile exponentials
//!   (`exp(score - new_max)`) are computed in `f32`, matching `ops::reductions::softmax_fp64_inner`.
//!   - Under [`ReductionPrecision::Fp64Accum`], the per-head running partition sum, inter-tile
//!     sum rescaling (`running_sum * (alpha as f64) + tile_sum`), and final reciprocal
//!     (`(1.0f64 / running_sum) as f32`) are computed in `f64`.
//!   - Under [`ReductionPrecision::Fp32`], the running partition sum, rescaling, and final
//!     reciprocal (`1.0f32 / running_sum`) are computed in `f32`.
//! - **Weighted-value accumulator & online rescaling:** Per-head output accumulators are
//!   maintained in `f32` (matching `KvBuf::axpy_slice` and `ops::grouped_attention`). When a
//!   tile raises a head's running maximum (`new_max > old_max`), the existing `f32` output
//!   accumulator is rescaled once per tile by `alpha = (old_max - new_max).exp()` in `f32`.
//!   On `x86_64` CPUs with runtime AVX2+FMA support (unless `STRATA_SCALAR` is set),
//!   weighted-value accumulation uses `_mm256_fmadd_ps`; otherwise it uses portable `*o += w * v`.
//! - **Non-finite & fallback contract:** All validation checks execute before writing to `out`;
//!   returning `false` leaves `out` untouched for the fallback path. Inside the attention loop,
//!   all-`-inf` tiles contribute zero weight without producing `NaN`, while `NaN` or `+inf`
//!   scores propagate `NaN` consistently with standard two-pass softmax.
//! - **Equivalence:** Blocked online softmax is mathematically equivalent to ordinary two-pass
//!   attention (mirroring the `(m, l, acc)` merge invariant used by `host_attn` and GPU
//!   attention kernels) but is not bit-identical due to tile-wise rescaling and FMA order.

use std::sync::OnceLock;

use half::f16;
use rayon::prelude::*;

use super::KvBuf;
use crate::ops;
use crate::ops::reductions::{ReductionPolicy, ReductionPrecision};

/// Bounded number of visible KV rows processed per online-softmax tile.
/// Sized so a 4-head tile of scores (`4 * 64 * 4 B = 1 KiB`) stays on the stack and
/// widened `F16` key tiles (`64 * 128 * 4 B = 32 KiB`) stay L1-resident.
const TILE_KV: usize = 64;

/// Minimum visible KV length before fanning out GQA sub-groups across Rayon workers.
const PARALLEL_MIN_CELLS: usize = 32;

/// Cached opt-in gate for blocked CPU Flash Attention (`STRATA_CPU_FLASH_ATTN=1`).
/// Disabled by default so ordinary CPU attention behavior remains unchanged.
#[inline]
pub(super) fn cpu_flash_attn_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("STRATA_CPU_FLASH_ATTN").as_deref() == Ok("1"))
}

/// Resolved SIMD capabilities for one `try_attention` invocation.
///
/// Resolved once per call before processing heads or KV tiles so hot loops perform zero
/// environment lookups and zero repeated feature checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SimdCaps {
    #[cfg(target_arch = "x86_64")]
    avx: bool,
    #[cfg(target_arch = "x86_64")]
    avx2_fma: bool,
    #[cfg(target_arch = "x86_64")]
    avx_f16c: bool,
}

impl SimdCaps {
    const SCALAR: Self = Self {
        #[cfg(target_arch = "x86_64")]
        avx: false,
        #[cfg(target_arch = "x86_64")]
        avx2_fma: false,
        #[cfg(target_arch = "x86_64")]
        avx_f16c: false,
    };

    #[inline]
    fn detect() -> Self {
        if std::env::var_os("STRATA_SCALAR").is_some() {
            return Self::SCALAR;
        }
        #[cfg(target_arch = "x86_64")]
        {
            let avx = std::is_x86_feature_detected!("avx");
            Self {
                avx,
                avx2_fma: std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("fma"),
                avx_f16c: avx && std::is_x86_feature_detected!("f16c"),
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Self::SCALAR
        }
    }
}

/// Call/worker-scoped scratch buffers reused across sub-groups and tiles within one
/// `try_attention` call and dropped immediately on return (no persistent TLS retention
/// and no reentrant `RefCell` borrow hazard).
#[derive(Default)]
struct FlashScratch {
    packed4: Vec<[f32; 4]>,
    packed3: Vec<[f32; 3]>,
    packed2: Vec<[f32; 2]>,
    packed1: Vec<[f32; 1]>,
    tile_k: Vec<f32>,
    row_v: Vec<f32>,
}

/// Attempt single-query blocked CPU Flash Attention over `cells`.
///
/// Returns `true` when the opt-in path handled the call and populated `out`, or `false`
/// (without modifying `out`) when disabled or when the configuration/layout is unsupported
/// (attention sinks, invalid geometry, non-finite scale, or out-of-bounds physical cell
/// offsets), signaling the caller to fall back cleanly to the standard attention path.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_attention(
    q: &[f32],
    out: &mut [f32],
    kc: &KvBuf,
    vc: &KvBuf,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    scale: f32,
    cells: &[usize],
    has_sinks: bool,
    reduction: ReductionPolicy,
) -> bool {
    try_attention_if(
        cpu_flash_attn_enabled(),
        q,
        out,
        kc,
        vc,
        n_head,
        n_head_kv,
        head_dim,
        scale,
        cells,
        has_sinks,
        reduction,
    )
}

/// Like [`try_attention`], gated by an explicit caller flag instead of `STRATA_CPU_FLASH_ATTN`.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_attention_if(
    enabled: bool,
    q: &[f32],
    out: &mut [f32],
    kc: &KvBuf,
    vc: &KvBuf,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    scale: f32,
    cells: &[usize],
    has_sinks: bool,
    reduction: ReductionPolicy,
) -> bool {
    if !enabled {
        return false;
    }
    try_attention_with_caps(
        q,
        out,
        kc,
        vc,
        n_head,
        n_head_kv,
        head_dim,
        scale,
        cells,
        has_sinks,
        reduction,
        SimdCaps::detect(),
    )
}

#[allow(clippy::too_many_arguments)]
fn try_attention_with_caps(
    q: &[f32],
    out: &mut [f32],
    kc: &KvBuf,
    vc: &KvBuf,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    scale: f32,
    cells: &[usize],
    has_sinks: bool,
    reduction: ReductionPolicy,
    caps: SimdCaps,
) -> bool {
    // Perform every eligibility and bounds check before mutating `out`.
    if has_sinks {
        return false;
    }
    if head_dim == 0 || n_head == 0 || n_head_kv == 0 || n_head % n_head_kv != 0 {
        return false;
    }
    let Some(expected_len) = n_head.checked_mul(head_dim) else {
        return false;
    };
    if q.len() != expected_len || out.len() != expected_len || !scale.is_finite() {
        return false;
    }
    if cells.is_empty() {
        out.fill(0.0);
        return true;
    }

    // Validate all physical row offsets upfront so non-contiguous, sparse, or wrapped
    // caller-provided cell mappings cannot overflow or index out of bounds in hot loops.
    let Some(kv_stride) = n_head_kv.checked_mul(head_dim) else {
        return false;
    };
    let Some(&max_cell) = cells.iter().max() else {
        return false;
    };
    let Some(max_end) = max_cell.checked_add(1).and_then(|c| c.checked_mul(kv_stride)) else {
        return false;
    };
    if max_end > kc.len().min(vc.len()) {
        return false;
    }

    let gqa = n_head / n_head_kv;
    let precision = reduction.attn_softmax;

    if gqa % 4 == 0 {
        // Common GQA ratios (4, 8, 12, 16, ...): split into uniform 4-head sub-groups so
        // models such as 32Q/4KV expose 8 independent tasks while reusing each KV tile 4x.
        let sub_groups_per_kv = gqa / 4;
        let total_sub_groups = n_head / 4;
        let chunk_elems = 4 * head_dim;

        if total_sub_groups > 1 && cells.len() >= PARALLEL_MIN_CELLS {
            out.par_chunks_mut(chunk_elems)
                .enumerate()
                .for_each_init(FlashScratch::default, |scratch, (sg, out_chunk)| {
                    let kv_head = sg / sub_groups_per_kv;
                    let q_chunk = &q[sg * chunk_elems..(sg + 1) * chunk_elems];
                    flash_group::<4>(
                        q_chunk,
                        out_chunk,
                        kc,
                        vc,
                        kv_head,
                        n_head_kv,
                        head_dim,
                        scale,
                        cells,
                        precision,
                        caps,
                        &mut scratch.packed4,
                        &mut scratch.tile_k,
                        &mut scratch.row_v,
                    );
                });
        } else {
            let mut scratch = FlashScratch::default();
            for (sg, out_chunk) in out.chunks_exact_mut(chunk_elems).enumerate() {
                let kv_head = sg / sub_groups_per_kv;
                let q_chunk = &q[sg * chunk_elems..(sg + 1) * chunk_elems];
                flash_group::<4>(
                    q_chunk,
                    out_chunk,
                    kc,
                    vc,
                    kv_head,
                    n_head_kv,
                    head_dim,
                    scale,
                    cells,
                    precision,
                    caps,
                    &mut scratch.packed4,
                    &mut scratch.tile_k,
                    &mut scratch.row_v,
                );
            }
        }
    } else {
        // General GQA / MHA ratios (1, 2, 3, 5, 6, 7, ...): parallelize per KV head and
        // tile each KV head's queries into blocks of 4 plus a 1..=3 remainder sub-group.
        let kv_group_elems = gqa * head_dim;

        if n_head_kv > 1 && cells.len() >= PARALLEL_MIN_CELLS {
            out.par_chunks_mut(kv_group_elems)
                .enumerate()
                .for_each_init(FlashScratch::default, |scratch, (kv_head, out_kv)| {
                    let q_kv = &q[kv_head * kv_group_elems..(kv_head + 1) * kv_group_elems];
                    run_kv_head_general(
                        q_kv, out_kv, kc, vc, kv_head, n_head_kv, head_dim, gqa, scale, cells,
                        precision, caps, scratch,
                    );
                });
        } else {
            let mut scratch = FlashScratch::default();
            for (kv_head, out_kv) in out.chunks_exact_mut(kv_group_elems).enumerate() {
                let q_kv = &q[kv_head * kv_group_elems..(kv_head + 1) * kv_group_elems];
                run_kv_head_general(
                    q_kv, out_kv, kc, vc, kv_head, n_head_kv, head_dim, gqa, scale, cells,
                    precision, caps, &mut scratch,
                );
            }
        }
    }

    true
}

#[allow(clippy::too_many_arguments)]
fn run_kv_head_general(
    q_kv: &[f32],
    out_kv: &mut [f32],
    kc: &KvBuf,
    vc: &KvBuf,
    kv_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    gqa: usize,
    scale: f32,
    cells: &[usize],
    precision: ReductionPrecision,
    caps: SimdCaps,
    scratch: &mut FlashScratch,
) {
    let mut head = 0;
    while head + 4 <= gqa {
        let lo = head * head_dim;
        let hi = (head + 4) * head_dim;
        flash_group::<4>(
            &q_kv[lo..hi],
            &mut out_kv[lo..hi],
            kc,
            vc,
            kv_head,
            n_head_kv,
            head_dim,
            scale,
            cells,
            precision,
            caps,
            &mut scratch.packed4,
            &mut scratch.tile_k,
            &mut scratch.row_v,
        );
        head += 4;
    }
    let rem = gqa - head;
    if rem > 0 {
        let lo = head * head_dim;
        let hi = gqa * head_dim;
        match rem {
            3 => flash_group::<3>(
                &q_kv[lo..hi],
                &mut out_kv[lo..hi],
                kc,
                vc,
                kv_head,
                n_head_kv,
                head_dim,
                scale,
                cells,
                precision,
                caps,
                &mut scratch.packed3,
                &mut scratch.tile_k,
                &mut scratch.row_v,
            ),
            2 => flash_group::<2>(
                &q_kv[lo..hi],
                &mut out_kv[lo..hi],
                kc,
                vc,
                kv_head,
                n_head_kv,
                head_dim,
                scale,
                cells,
                precision,
                caps,
                &mut scratch.packed2,
                &mut scratch.tile_k,
                &mut scratch.row_v,
            ),
            1 => flash_group::<1>(
                &q_kv[lo..hi],
                &mut out_kv[lo..hi],
                kc,
                vc,
                kv_head,
                n_head_kv,
                head_dim,
                scale,
                cells,
                precision,
                caps,
                &mut scratch.packed1,
                &mut scratch.tile_k,
                &mut scratch.row_v,
            ),
            _ => unreachable!(),
        }
    }
}

/// Blocked online-softmax attention for `H` query heads sharing physical KV head `kv_head`.
#[allow(clippy::too_many_arguments)]
fn flash_group<const H: usize>(
    q: &[f32],
    out: &mut [f32],
    kc: &KvBuf,
    vc: &KvBuf,
    kv_head: usize,
    n_head_kv: usize,
    hd: usize,
    scale: f32,
    cells: &[usize],
    precision: ReductionPrecision,
    caps: SimdCaps,
    packed_q: &mut Vec<[f32; H]>,
    tile_k: &mut Vec<f32>,
    row_v: &mut Vec<f32>,
) {
    debug_assert_eq!(q.len(), H * hd);
    debug_assert_eq!(out.len(), H * hd);

    out.fill(0.0);
    ops::pack_heads_into::<H>(q, hd, packed_q);
    let packed: &[[f32; H]] = packed_q.as_slice();

    let mut running_max = [f32::NEG_INFINITY; H];
    let mut running_sum_f64 = [0.0f64; H];
    let mut running_sum_f32 = [0.0f32; H];
    let mut tile_scores = [[0.0f32; TILE_KV]; H];

    for tile_cells in cells.chunks(TILE_KV) {
        let len = tile_cells.len();

        // 1. Compute scaled Q·K scores for this tile across all H heads via ops::packed_dots.
        match kc {
            KvBuf::F32(keys) => {
                ops::packed_dots::<H>(
                    packed,
                    len,
                    |j| {
                        let off = (tile_cells[j] * n_head_kv + kv_head) * hd;
                        &keys[off..off + hd]
                    },
                    |j, row| {
                        for h in 0..H {
                            tile_scores[h][j] = row[h] * scale;
                        }
                    },
                );
            }
            KvBuf::F16(keys) => {
                let needed = len * hd;
                if tile_k.len() < needed {
                    tile_k.resize(needed, 0.0);
                }
                for (j, &cell) in tile_cells.iter().enumerate() {
                    let off = (cell * n_head_kv + kv_head) * hd;
                    f16_slice_to_f32(
                        &keys[off..off + hd],
                        &mut tile_k[j * hd..(j + 1) * hd],
                        caps,
                    );
                }
                let tk = &tile_k[..needed];
                ops::packed_dots::<H>(
                    packed,
                    len,
                    |j| &tk[j * hd..(j + 1) * hd],
                    |j, row| {
                        for h in 0..H {
                            tile_scores[h][j] = row[h] * scale;
                        }
                    },
                );
            }
        }

        // 2. Blocked online softmax update per head: rescale prior accumulators on max change
        //    and convert tile scores in-place into unnormalized exp weights.
        let mut any_active = false;
        for h in 0..H {
            let row = &mut tile_scores[h][..len];
            let tile_max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if tile_max == f32::NEG_INFINITY && !row.iter().any(|v| v.is_nan()) {
                row.fill(0.0);
                continue;
            }
            any_active = true;

            let old_max = running_max[h];
            let new_max = old_max.max(tile_max);
            let alpha = if old_max == f32::NEG_INFINITY {
                0.0f32
            } else if new_max > old_max {
                let a = (old_max - new_max).exp();
                scale_f32_slice(&mut out[h * hd..(h + 1) * hd], a, caps);
                a
            } else {
                1.0f32
            };

            match precision {
                ReductionPrecision::Fp64Accum => {
                    let mut tile_sum = 0.0f64;
                    for v in row.iter_mut() {
                        let w = (*v - new_max).exp();
                        *v = w;
                        tile_sum += w as f64;
                    }
                    running_sum_f64[h] = running_sum_f64[h] * (alpha as f64) + tile_sum;
                }
                ReductionPrecision::Fp32 => {
                    let mut tile_sum = 0.0f32;
                    for v in row.iter_mut() {
                        let w = (*v - new_max).exp();
                        *v = w;
                        tile_sum += w;
                    }
                    running_sum_f32[h] = running_sum_f32[h] * alpha + tile_sum;
                }
            }
            running_max[h] = new_max;
        }

        if !any_active {
            continue;
        }

        // 3. Accumulate weighted V rows, reusing each physical V row across all H heads.
        match vc {
            KvBuf::F32(values) => {
                for (j, &cell) in tile_cells.iter().enumerate() {
                    let off = (cell * n_head_kv + kv_head) * hd;
                    let v_row = &values[off..off + hd];
                    let weights = std::array::from_fn(|h| tile_scores[h][j]);
                    axpy_heads::<H>(out, hd, v_row, weights, caps);
                }
            }
            KvBuf::F16(values) => {
                if row_v.len() < hd {
                    row_v.resize(hd, 0.0);
                }
                let v_buf = &mut row_v[..hd];
                for (j, &cell) in tile_cells.iter().enumerate() {
                    let off = (cell * n_head_kv + kv_head) * hd;
                    f16_slice_to_f32(&values[off..off + hd], v_buf, caps);
                    let weights = std::array::from_fn(|h| tile_scores[h][j]);
                    axpy_heads::<H>(out, hd, v_buf, weights, caps);
                }
            }
        }
    }

    // 4. Normalize each head once after all tiles have been consumed.
    for h in 0..H {
        let inv = match precision {
            ReductionPrecision::Fp64Accum => {
                let s = running_sum_f64[h];
                if s == 0.0 { 0.0 } else { (1.0f64 / s) as f32 }
            }
            ReductionPrecision::Fp32 => {
                let s = running_sum_f32[h];
                if s == 0.0 { 0.0 } else { 1.0f32 / s }
            }
        };
        scale_f32_slice(&mut out[h * hd..(h + 1) * hd], inv, caps);
    }
}

/// Widen a slice of `f16` values into `dst`, using AVX+F16C when enabled by `caps`,
/// with a portable scalar fallback.
#[inline]
fn f16_slice_to_f32(src: &[f16], dst: &mut [f32], caps: SimdCaps) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if caps.avx_f16c {
        // Safety: `caps.avx_f16c` was verified via `is_x86_feature_detected!` in `SimdCaps::detect`.
        unsafe { f16_slice_to_f32_f16c(src, dst) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = caps;
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = s.to_f32();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx,f16c")]
unsafe fn f16_slice_to_f32_f16c(src: &[f16], dst: &mut [f32]) {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm256_cvtph_ps, _mm256_storeu_ps};

    const { assert!(std::mem::size_of::<f16>() == 2) };
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i + 8 <= n {
        unsafe {
            let h = _mm_loadu_si128(src.as_ptr().add(i).cast::<__m128i>());
            let f = _mm256_cvtph_ps(h);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), f);
        }
        i += 8;
    }
    while i < n {
        dst[i] = src[i].to_f32();
        i += 1;
    }
}

/// Multiply every element in `dst` by `factor`, using AVX when enabled by `caps`,
/// with a portable scalar fallback.
#[inline]
fn scale_f32_slice(dst: &mut [f32], factor: f32, caps: SimdCaps) {
    #[cfg(target_arch = "x86_64")]
    if caps.avx {
        // Safety: `caps.avx` was verified via `is_x86_feature_detected!` in `SimdCaps::detect`.
        unsafe { scale_f32_slice_avx(dst, factor) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = caps;
    for x in dst.iter_mut() {
        *x *= factor;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn scale_f32_slice_avx(dst: &mut [f32], factor: f32) {
    use std::arch::x86_64::{_mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps};

    let n = dst.len();
    let mut i = 0;
    unsafe {
        let vf = _mm256_set1_ps(factor);
        while i + 8 <= n {
            let ptr = dst.as_mut_ptr().add(i);
            let v = _mm256_loadu_ps(ptr);
            _mm256_storeu_ps(ptr, _mm256_mul_ps(v, vf));
            i += 8;
        }
    }
    while i < n {
        dst[i] *= factor;
        i += 1;
    }
}

/// Accumulate `out[h * hd + d] += weights[h] * v[d]` for `h in 0..H`, reusing `v` across all
/// `H` heads. Uses AVX2+FMA when enabled by `caps`, with a portable scalar fallback.
#[inline]
fn axpy_heads<const H: usize>(
    out: &mut [f32],
    hd: usize,
    v: &[f32],
    weights: [f32; H],
    caps: SimdCaps,
) {
    debug_assert_eq!(out.len(), H * hd);
    debug_assert_eq!(v.len(), hd);
    #[cfg(target_arch = "x86_64")]
    if caps.avx2_fma {
        // Safety: `caps.avx2_fma` was verified via `is_x86_feature_detected!` and bounds match.
        unsafe { axpy_heads_avx2_fma::<H>(out, hd, v, weights) };
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = caps;
    for (h, row) in out.chunks_exact_mut(hd).take(H).enumerate() {
        let w = weights[h];
        for (o, &vv) in row.iter_mut().zip(v) {
            *o += w * vv;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_heads_avx2_fma<const H: usize>(
    out: &mut [f32],
    hd: usize,
    v: &[f32],
    weights: [f32; H],
) {
    use std::arch::x86_64::{
        _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    assert!(out.len() >= H * hd && v.len() >= hd);
    let out_ptr = out.as_mut_ptr();
    let v_ptr = v.as_ptr();

    let mut i = 0;
    unsafe {
        let mut vw = [_mm256_setzero_ps(); H];
        for h in 0..H {
            vw[h] = _mm256_set1_ps(weights[h]);
        }
        while i + 8 <= hd {
            let vv = _mm256_loadu_ps(v_ptr.add(i));
            for h in 0..H {
                let dst = out_ptr.add(h * hd + i);
                let vo = _mm256_loadu_ps(dst);
                _mm256_storeu_ps(dst, _mm256_fmadd_ps(vw[h], vv, vo));
            }
            i += 8;
        }
    }
    while i < hd {
        let vv = v[i];
        for h in 0..H {
            out[h * hd + i] += weights[h] * vv;
        }
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::CpuKvPrecision;

    /// Reference two-pass CPU attention matching `Model::attn_mix`'s standard scalar path.
    fn two_pass_attention(
        q: &[f32],
        kc: &KvBuf,
        vc: &KvBuf,
        n_head: usize,
        n_head_kv: usize,
        hd: usize,
        scale: f32,
        cells: &[usize],
        reduction: ReductionPolicy,
    ) -> Vec<f32> {
        let mut out = vec![0.0f32; n_head * hd];
        let mut sc = vec![0.0f32; cells.len()];
        let gqa = n_head / n_head_kv;
        for i in 0..n_head {
            let g = i / gqa;
            let qh = &q[i * hd..(i + 1) * hd];
            for (&t, score) in cells.iter().zip(sc.iter_mut()) {
                *score = kc.dot_slice((t * n_head_kv + g) * hd, qh) * scale;
            }
            ops::reductions::softmax_sink_with(&mut sc, None, reduction.attn_softmax);
            let oh = &mut out[i * hd..(i + 1) * hd];
            for (&t, p) in cells.iter().zip(&sc) {
                vc.axpy_slice((t * n_head_kv + g) * hd, *p, oh);
            }
        }
        out
    }

    fn make_vec(len: usize, seed: u32, amp: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (((s >> 8) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn make_kv(prec: CpuKvPrecision, rows: usize, n_head_kv: usize, hd: usize, seed: u32) -> KvBuf {
        let mut buf = KvBuf::new(prec);
        let data = make_vec(rows * n_head_kv * hd, seed, 1.5);
        buf.push_f32(&data);
        buf
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn matches_two_pass_across_kv_formats_reductions_gqa_and_partial_tiles() {
        let shapes = [
            // (n_head, n_head_kv, head_dim) — covers MHA, non-%4 GQA, %4 GQA, and non-%8 head_dim tail.
            (2usize, 2usize, 12usize),
            (3, 1, 16),
            (6, 2, 32),
            (8, 2, 64),
            (16, 2, 128),
        ];
        let tile_lengths = [1usize, 17, 63, 64, 65, 130];

        for &(nh, nkv, hd) in &shapes {
            let max_rows = 140;
            let q = make_vec(nh * hd, 0x101 + nh as u32, 1.25);
            let scale = 1.0 / (hd as f32).sqrt();

            for (kp, vp) in [
                (CpuKvPrecision::F32, CpuKvPrecision::F32),
                (CpuKvPrecision::F16, CpuKvPrecision::F16),
                (CpuKvPrecision::F32, CpuKvPrecision::F16),
                (CpuKvPrecision::F16, CpuKvPrecision::F32),
            ] {
                let kc = make_kv(kp, max_rows, nkv, hd, 0x202 + kp as u32);
                let vc = make_kv(vp, max_rows, nkv, hd, 0x303 + vp as u32);

                for policy in [ReductionPolicy::FP32, ReductionPolicy::FP64_ACCUM] {
                    for &len in &tile_lengths {
                        let cells: Vec<usize> = (0..len).collect();
                        let expected = two_pass_attention(&q, &kc, &vc, nh, nkv, hd, scale, &cells, policy);

                        for caps in [SimdCaps::SCALAR, SimdCaps::detect()] {
                            let mut got = vec![-999.0f32; nh * hd];
                            let ok = try_attention_with_caps(
                                &q, &mut got, &kc, &vc, nh, nkv, hd, scale, &cells, false, policy,
                                caps,
                            );
                            assert!(ok);
                            let diff = max_abs_diff(&got, &expected);
                            assert!(
                                diff < 1e-5,
                                "mismatch nh={nh} nkv={nkv} hd={hd} len={len} kp={kp:?} vp={vp:?} policy={policy:?} caps={caps:?}: max_diff={diff}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn f32_kv_is_not_downcast_to_f16() {
        // Values that exceed F16 precision (distinguishable at ~1e-6) and F16 max (65504)
        // must remain accurate under KvBuf::F32.
        let (nh, nkv, hd) = (4, 1, 16);
        let q = vec![1.0f32; nh * hd];
        let mut kc = KvBuf::new(CpuKvPrecision::F32);
        let mut vc = KvBuf::new(CpuKvPrecision::F32);
        // Two rows: one with V = 100_000.0 (would overflow to inf in F16!), one with V = 100_000.5.
        kc.push_f32(&vec![0.0f32; hd]);
        kc.push_f32(&vec![0.0f32; hd]);
        vc.push_f32(&vec![100_000.0f32; hd]);
        vc.push_f32(&vec![100_000.5f32; hd]);

        let cells = [0usize, 1usize];
        let mut out = vec![0.0f32; nh * hd];
        let ok = try_attention_with_caps(
            &q,
            &mut out,
            &kc,
            &vc,
            nh,
            nkv,
            hd,
            1.0 / (hd as f32).sqrt(),
            &cells,
            false,
            ReductionPolicy::FP64_ACCUM,
            SimdCaps::detect(),
        );
        assert!(ok);
        for &v in &out {
            assert!(v.is_finite(), "F32 V must not overflow via F16 cast: got {v}");
            assert!((v - 100_000.25).abs() < 1e-3, "expected 100000.25, got {v}");
        }
    }

    #[test]
    fn handles_sparse_non_contiguous_and_wrapped_ring_offsets() {
        let (nh, nkv, hd, physical_cap) = (8, 2, 32, 96);
        let q = make_vec(nh * hd, 0x555, 1.0);
        let kc = make_kv(CpuKvPrecision::F32, physical_cap, nkv, hd, 0x666);
        let vc = make_kv(CpuKvPrecision::F16, physical_cap, nkv, hd, 0x777);
        let scale = 1.0 / (hd as f32).sqrt();

        // Wrapped ring order (e.g. physical slots 70..96 followed by 0..45) plus sparse duplicates.
        let mut cells: Vec<usize> = (70..physical_cap).chain(0..45).collect();
        cells.push(13);
        cells.push(95);
        assert!(cells.len() > TILE_KV);

        for policy in [ReductionPolicy::FP32, ReductionPolicy::FP64_ACCUM] {
            let expected = two_pass_attention(&q, &kc, &vc, nh, nkv, hd, scale, &cells, policy);
            let mut got = vec![0.0f32; nh * hd];
            assert!(try_attention_with_caps(
                &q,
                &mut got,
                &kc,
                &vc,
                nh,
                nkv,
                hd,
                scale,
                &cells,
                false,
                policy,
                SimdCaps::detect(),
            ));
            let diff = max_abs_diff(&got, &expected);
            assert!(diff < 1e-5, "wrapped/sparse cells max_diff={diff}");
        }
    }

    #[test]
    fn handles_empty_visibility_all_neg_inf_and_nan_propagation() {
        let (nh, nkv, hd) = (4, 1, 16);
        let scale = 1.0 / (hd as f32).sqrt();
        let kc = make_kv(CpuKvPrecision::F32, 4, nkv, hd, 0x11);
        let vc = make_kv(CpuKvPrecision::F32, 4, nkv, hd, 0x22);
        let q = make_vec(nh * hd, 0x33, 1.0);

        // Empty cells -> zero output, returns true.
        let mut out = vec![42.0f32; nh * hd];
        assert!(try_attention_with_caps(
            &q,
            &mut out,
            &kc,
            &vc,
            nh,
            nkv,
            hd,
            scale,
            &[],
            false,
            ReductionPolicy::FP64_ACCUM,
            SimdCaps::detect(),
        ));
        assert!(out.iter().all(|&x| x == 0.0));

        // All-`-inf` scores -> zero output without NaN (matching `softmax_fp64_inner`).
        let mut kc_ninf = KvBuf::new(CpuKvPrecision::F32);
        kc_ninf.push_f32(&vec![f32::NEG_INFINITY; 2 * hd]);
        let q_pos = vec![1.0f32; nh * hd];
        let mut out_ninf = vec![7.0f32; nh * hd];
        assert!(try_attention_with_caps(
            &q_pos,
            &mut out_ninf,
            &kc_ninf,
            &vc,
            nh,
            nkv,
            hd,
            scale,
            &[0, 1],
            false,
            ReductionPolicy::FP64_ACCUM,
            SimdCaps::detect(),
        ));
        assert!(out_ninf.iter().all(|&x| x == 0.0));

        // NaN in query propagates NaN (never silently zeroed).
        let mut q_nan = q.clone();
        q_nan[0] = f32::NAN;
        let mut out_nan = vec![0.0f32; nh * hd];
        assert!(try_attention_with_caps(
            &q_nan,
            &mut out_nan,
            &kc,
            &vc,
            nh,
            nkv,
            hd,
            scale,
            &[0, 1],
            false,
            ReductionPolicy::FP64_ACCUM,
            SimdCaps::detect(),
        ));
        assert!(out_nan[..hd].iter().all(|x| x.is_nan()));
        assert!(out_nan[hd..].iter().all(|x| x.is_finite()));
    }

    #[test]
    fn unsupported_cases_fall_back_without_mutating_output() {
        let (nh, nkv, hd) = (4, 1, 16);
        let q = make_vec(nh * hd, 0x99, 1.0);
        let kc = make_kv(CpuKvPrecision::F32, 4, nkv, hd, 0xaa);
        let vc = make_kv(CpuKvPrecision::F32, 4, nkv, hd, 0xbb);
        let scale = 1.0 / (hd as f32).sqrt();
        let sentinel = vec![123.5f32; nh * hd];

        // 1. Attention sinks unsupported.
        let mut out = sentinel.clone();
        assert!(!try_attention_with_caps(
            &q, &mut out, &kc, &vc, nh, nkv, hd, scale, &[0, 1], true, ReductionPolicy::FP32,
            SimdCaps::detect(),
        ));
        assert_eq!(out, sentinel);

        // 2. Non-finite scale.
        for bad_scale in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut out = sentinel.clone();
            assert!(!try_attention_with_caps(
                &q, &mut out, &kc, &vc, nh, nkv, hd, bad_scale, &[0, 1], false,
                ReductionPolicy::FP32, SimdCaps::detect(),
            ));
            assert_eq!(out, sentinel);
        }

        // 3. Out-of-bounds physical cell index.
        let mut out = sentinel.clone();
        assert!(!try_attention_with_caps(
            &q, &mut out, &kc, &vc, nh, nkv, hd, scale, &[0, 4], false, ReductionPolicy::FP32,
            SimdCaps::detect(),
        ));
        assert_eq!(out, sentinel);

        // 4. Invalid geometry (nh % nkv != 0, hd == 0).
        let mut out = sentinel.clone();
        assert!(!try_attention_with_caps(
            &q, &mut out, &kc, &vc, 5, 2, hd, scale, &[0], false, ReductionPolicy::FP32,
            SimdCaps::detect(),
        ));
        assert_eq!(out, sentinel);

        let mut out = sentinel.clone();
        assert!(!try_attention_with_caps(
            &q, &mut out, &kc, &vc, nh, nkv, 0, scale, &[0], false, ReductionPolicy::FP32,
            SimdCaps::detect(),
        ));
        assert_eq!(out, sentinel);
    }

    #[test]
    fn fp64_accum_policy_tracks_fp64_two_pass_on_peaked_and_long_tiles() {
        // Exercise multiple tile max updates (rising scores across >2 tiles) and verify
        // both Fp64Accum and Fp32 policies match their two-pass references tightly.
        let (nh, nkv, hd, len) = (8, 1, 64, 200);
        let q = make_vec(nh * hd, 0x1234, 1.0);
        let mut kc = KvBuf::new(CpuKvPrecision::F32);
        let mut vc = KvBuf::new(CpuKvPrecision::F32);
        for t in 0..len {
            // Monotonically increasing amplitude forces repeated running-max rescalings.
            let k_row = make_vec(hd, 0x2000 + t as u32, 0.2 + 0.02 * t as f32);
            let v_row = make_vec(hd, 0x4000 + t as u32, 1.0);
            kc.push_f32(&k_row);
            vc.push_f32(&v_row);
        }
        let cells: Vec<usize> = (0..len).collect();
        let scale = 1.0 / (hd as f32).sqrt();

        for policy in [ReductionPolicy::FP32, ReductionPolicy::FP64_ACCUM] {
            let expected = two_pass_attention(&q, &kc, &vc, nh, nkv, hd, scale, &cells, policy);
            let mut got = vec![0.0f32; nh * hd];
            assert!(try_attention_with_caps(
                &q,
                &mut got,
                &kc,
                &vc,
                nh,
                nkv,
                hd,
                scale,
                &cells,
                false,
                policy,
                SimdCaps::detect(),
            ));
            let diff = max_abs_diff(&got, &expected);
            assert!(diff < 1e-5, "rising-max multi-tile policy={policy:?} max_diff={diff}");
        }
    }
}
