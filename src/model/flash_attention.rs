//! Opt-in blocked CPU Flash Attention (`STRATA_CPU_FLASH_ATTN=1`) for single-query GQA attention.
//!
//! # Architecture & Extractability
//!
//! This module is intentionally model-agnostic and depends only on:
//! - [`super::KvBuf`] (PR #554) for native `F32` and `F16` KV-cache storage,
//! - [`crate::ops::reductions::ReductionPolicy`] / [`ReductionPrecision`] (PR #629) for
//!   selectable `F32` / `F64` normalization-sum accumulation, and
//! - [`crate::ops::packed_dots`] from upstream `ops.rs` for grouped query-head dot products.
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
//!   reusable thread-local scratch buffers. Mixed `(F32, F16)` KV pairs are supported natively.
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
//!   On `x86_64` CPUs with runtime AVX2+FMA support, weighted-value accumulation uses
//!   `_mm256_fmadd_ps`; other CPUs use portable `*o += w * v`.
//! - **Equivalence:** Blocked online softmax is mathematically equivalent to ordinary two-pass
//!   attention but is not bit-identical due to tile-wise rescaling and accumulation order.

use std::cell::RefCell;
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

/// Reusable per-thread scratch buffers for packed query heads and widened `F16` K/V tiles.
/// Allocated once per worker thread and reused across layers and decode steps.
#[derive(Default)]
struct FlashScratch {
    packed4: Vec<[f32; 4]>,
    packed3: Vec<[f32; 3]>,
    packed2: Vec<[f32; 2]>,
    packed1: Vec<[f32; 1]>,
    tile_k: Vec<f32>,
    row_v: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<FlashScratch> = RefCell::new(FlashScratch::default());
}

/// Attempt single-query blocked CPU Flash Attention over `cells`.
///
/// Returns `true` when the opt-in path handled the call and populated `out`, or `false`
/// when disabled or when the configuration/layout is unsupported (attention sinks, invalid
/// geometry, non-finite scale, or out-of-bounds physical cell offsets), signaling the
/// caller to fall back cleanly to the standard attention path.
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
    if !cpu_flash_attn_enabled() || has_sinks {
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
                .for_each(|(sg, out_chunk)| {
                    let kv_head = sg / sub_groups_per_kv;
                    let q_chunk = &q[sg * chunk_elems..(sg + 1) * chunk_elems];
                    run_group_4(
                        q_chunk, out_chunk, kc, vc, kv_head, n_head_kv, head_dim, scale, cells,
                        precision,
                    );
                });
        } else {
            for (sg, out_chunk) in out.chunks_exact_mut(chunk_elems).enumerate() {
                let kv_head = sg / sub_groups_per_kv;
                let q_chunk = &q[sg * chunk_elems..(sg + 1) * chunk_elems];
                run_group_4(
                    q_chunk, out_chunk, kc, vc, kv_head, n_head_kv, head_dim, scale, cells,
                    precision,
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
                .for_each(|(kv_head, out_kv)| {
                    let q_kv = &q[kv_head * kv_group_elems..(kv_head + 1) * kv_group_elems];
                    run_kv_head_general(
                        q_kv, out_kv, kc, vc, kv_head, n_head_kv, head_dim, gqa, scale, cells,
                        precision,
                    );
                });
        } else {
            for (kv_head, out_kv) in out.chunks_exact_mut(kv_group_elems).enumerate() {
                let q_kv = &q[kv_head * kv_group_elems..(kv_head + 1) * kv_group_elems];
                run_kv_head_general(
                    q_kv, out_kv, kc, vc, kv_head, n_head_kv, head_dim, gqa, scale, cells,
                    precision,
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
) {
    let mut head = 0;
    while head + 4 <= gqa {
        let lo = head * head_dim;
        let hi = (head + 4) * head_dim;
        run_group_4(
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
        );
        head += 4;
    }
    let rem = gqa - head;
    if rem > 0 {
        let lo = head * head_dim;
        let hi = gqa * head_dim;
        match rem {
            3 => run_group_3(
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
            ),
            2 => run_group_2(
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
            ),
            1 => run_group_1(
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
            ),
            _ => unreachable!(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_group_4(
    q: &[f32],
    out: &mut [f32],
    kc: &KvBuf,
    vc: &KvBuf,
    kv_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    scale: f32,
    cells: &[usize],
    precision: ReductionPrecision,
) {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let FlashScratch { packed4, tile_k, row_v, .. } = &mut *scratch;
        flash_group::<4>(
            q, out, kc, vc, kv_head, n_head_kv, head_dim, scale, cells, precision, packed4,
            tile_k, row_v,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_group_3(
    q: &[f32],
    out: &mut [f32],
    kc: &KvBuf,
    vc: &KvBuf,
    kv_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    scale: f32,
    cells: &[usize],
    precision: ReductionPrecision,
) {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let FlashScratch { packed3, tile_k, row_v, .. } = &mut *scratch;
        flash_group::<3>(
            q, out, kc, vc, kv_head, n_head_kv, head_dim, scale, cells, precision, packed3,
            tile_k, row_v,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_group_2(
    q: &[f32],
    out: &mut [f32],
    kc: &KvBuf,
    vc: &KvBuf,
    kv_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    scale: f32,
    cells: &[usize],
    precision: ReductionPrecision,
) {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let FlashScratch { packed2, tile_k, row_v, .. } = &mut *scratch;
        flash_group::<2>(
            q, out, kc, vc, kv_head, n_head_kv, head_dim, scale, cells, precision, packed2,
            tile_k, row_v,
        );
    });
}

#[allow(clippy::too_many_arguments)]
fn run_group_1(
    q: &[f32],
    out: &mut [f32],
    kc: &KvBuf,
    vc: &KvBuf,
    kv_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    scale: f32,
    cells: &[usize],
    precision: ReductionPrecision,
) {
    SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let FlashScratch { packed1, tile_k, row_v, .. } = &mut *scratch;
        flash_group::<1>(
            q, out, kc, vc, kv_head, n_head_kv, head_dim, scale, cells, precision, packed1,
            tile_k, row_v,
        );
    });
}

/// Pack `H` query heads of width `hd` into a reusable buffer with the same `[f32; H]`
/// layout as `ops::pack_heads::<H>`, avoiding per-call heap allocation.
#[inline]
fn pack_heads_into<const H: usize>(q: &[f32], hd: usize, dst: &mut Vec<[f32; H]>) {
    debug_assert_eq!(q.len(), H * hd);
    dst.clear();
    dst.reserve(hd);
    for d in 0..hd {
        dst.push(std::array::from_fn(|h| q[h * hd + d]));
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
    packed_q: &mut Vec<[f32; H]>,
    tile_k: &mut Vec<f32>,
    row_v: &mut Vec<f32>,
) {
    debug_assert_eq!(q.len(), H * hd);
    debug_assert_eq!(out.len(), H * hd);

    out.fill(0.0);
    pack_heads_into::<H>(q, hd, packed_q);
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
                    f16_slice_to_f32(&keys[off..off + hd], &mut tile_k[j * hd..(j + 1) * hd]);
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
                scale_f32_slice(&mut out[h * hd..(h + 1) * hd], a);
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
                    axpy_heads::<H>(out, hd, v_row, weights);
                }
            }
            KvBuf::F16(values) => {
                if row_v.len() < hd {
                    row_v.resize(hd, 0.0);
                }
                let v_buf = &mut row_v[..hd];
                for (j, &cell) in tile_cells.iter().enumerate() {
                    let off = (cell * n_head_kv + kv_head) * hd;
                    f16_slice_to_f32(&values[off..off + hd], v_buf);
                    let weights = std::array::from_fn(|h| tile_scores[h][j]);
                    axpy_heads::<H>(out, hd, v_buf, weights);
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
        scale_f32_slice(&mut out[h * hd..(h + 1) * hd], inv);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| std::is_x86_feature_detected!("avx"))
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2_fma() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
    })
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx_f16c() -> bool {
    static HAS: OnceLock<bool> = OnceLock::new();
    *HAS.get_or_init(|| {
        std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("f16c")
    })
}

/// Widen a slice of `f16` values into `dst`, using runtime-detected AVX+F16C on `x86_64`
/// with a portable scalar fallback.
#[inline]
fn f16_slice_to_f32(src: &[f16], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx_f16c() {
        // Safety: runtime check verified AVX and F16C support, and lengths match.
        unsafe { f16_slice_to_f32_f16c(src, dst) };
        return;
    }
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

/// Multiply every element in `dst` by `factor`, using runtime-detected AVX on `x86_64`
/// with a portable scalar fallback.
#[inline]
fn scale_f32_slice(dst: &mut [f32], factor: f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx() {
        // Safety: runtime check verified AVX support.
        unsafe { scale_f32_slice_avx(dst, factor) };
        return;
    }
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

/// Accumulate `out[h * hd + d] += weights[h] * v[d]` for `h in 0..H`, reusing `v` across all `H` heads.
#[inline]
fn axpy_heads<const H: usize>(out: &mut [f32], hd: usize, v: &[f32], weights: [f32; H]) {
    debug_assert_eq!(out.len(), H * hd);
    debug_assert_eq!(v.len(), hd);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // Safety: runtime check verified AVX2+FMA support and slice bounds match H * hd / hd.
        unsafe { axpy_heads_avx2_fma::<H>(out, hd, v, weights) };
        return;
    }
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
