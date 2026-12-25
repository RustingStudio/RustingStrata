//! AVX-VNNI (`vpdpbusd` / `vpdpwssd`, VEX) K-quant × Q8_K decode and prefill kernels.
//!
//! This module is the CPU expert path for Q4_K, Q5_K, and Q6_K on Intel CPUs that
//! have AVX-VNNI and no AVX-512VL (Core 12th–14th gen, Core Ultra, Raptor Lake,
//! Arrow Lake). Callers in `cpu_moe.rs` pick kernels through [`select_dot`],
//! [`select_dot4`], and [`select_span_dot`]. Prefill 8-row tiles live in
//! `cpu_moe.rs` (`avx2::vnni_x8::rows_x8`, `V = 2`) and use VEX `vpdpbusd` only.
//!
//! # When this path runs
//!
//! [`has_avx_vnni`] is true only when the CPU reports `avxvnni`, `STRATA_SCALAR`
//! is unset, and `STRATA_NO_AVXVNNI` is not `1`. A/B tests on the same binary
//! set `STRATA_NO_AVXVNNI=1` to force the stock AVX2 kernels.
//!
//! `STRATA_AVXVNNI_VARIANT` selects the scale path once per process:
//!
//! * unset or any value other than `dpwssd`: [`VnniVariant::Pack`] (default)
//! * `dpwssd`: [`VnniVariant::Dpwssd`], bit-exact with AVX2 including Q5_K
//!
//! # Integer range
//!
//! Q4_K codes are in `0..=15`, Q5_K in `0..=31`, and Q6_K in `0..=63`. Each
//! VNNI i32 lane is four unsigned×signed products, so:
//!
//! * Q4_K `|lane| <= 4 * 15 * 128 = 7,680 <= 32,767`
//! * Q5_K `|lane| <= 4 * 31 * 128 = 15,872 <= 32,767`
//! * Q6_K `|lane| <= 4 * 63 * 128 = 32,256 <= 32,767`
//!
//! Every lane therefore fits in a signed i16 with zero saturation, which lets
//! `_mm256_packs_epi32` feed `vpdpwssd`.
//!
//! # Pack path (default)
//!
//! For each pair of 32-weight sub-blocks `(w0, q0, s0)` and `(w1, q1, s1)`:
//!
//! * `d0 = vpdpbusd(0, w0, q0)` and `d1 = vpdpbusd(0, w1, q1)` (Port 0/1)
//! * `p16 = vpackssdw(d0, d1)` (Port 5)
//! * first pair: `sumi = vpmaddwd(p16, scv)` via [`pack_maddwd`]
//! * remaining pairs: `sumi = {vex} vpdpwssd(sumi, p16, scv)` via [`pack_dpwssd`]
//!
//! `{vex} vpdpwssd` is emitted through [`dpwssd_fused`]. LLVM's X86
//! `MachineCombiner` (D148980) otherwise splits `_mm256_dpwssd_avx_epi32` back
//! into `vpmaddwd` + `vpaddd` under `-C target-cpu=x86-64-v3`. After any kernel
//! change, confirm with `dumpbin /disasm` that the hot loops still contain
//! `vpdpwssd` and do not reintroduce `vpmaddwd` for the scale multiply.
//!
//! Q4_K and Q6_K Pack results are bit-exact with the AVX2 kernels. Q5_K Pack
//! matches the integer block sum and may differ from AVX2 only by f32 rounding
//! order; tests use `assert_q5_pack_close` for that case.
//!
//! # Span kernels
//!
//! [`select_span_dot`] returns a [`SpanDot`] that scores a whole row chunk
//! (64 gate/up rows or 128 down rows in `DecodeExpertScratch`) inside one
//! `#[target_feature]` frame. The production Pack spans walk rows sequentially
//! (`dot_span_q*_pack`) so the weight stream stays linear and Q8 loads can
//! memory-fold into `vpdpbusd`.
//!
//! # Scale expansion
//!
//! Q4_K/Q5_K scales are eight bytes packed into a `u64`. [`q4k_scale_vec`]
//! broadcasts that `u64` with `vpbroadcastq`, then [`q4k_scale_shuf`] expands
//! pair `J` with one memory-folded `vpshufb` against [`Q4K_SCALE_MASKS`].
//! Q6_K uses [`Q6K_SCALE_MASK_P0`] / [`Q6K_SCALE_MASK_P1`] the same way.
//! Do not reintroduce `vpermd` scale shuffles: they spilled YMM registers on
//! the Q5_K Pack kernels.
//!
//! # Maintenance checklist
//!
//! 1. Keep `STRATA_NO_AVXVNNI=1` as the stock AVX2 A/B switch.
//! 2. Keep runtime `has_avx_vnni()`; do not compile the VNNI path as the only
//!    option under `target-cpu=x86-64-v3`.
//! 3. After editing a Pack kernel, rebuild and check `dumpbin /disasm` for
//!    `{vex} vpdpwssd`, zero `vpermd` in the 1-row/span Pack bodies, and zero
//!    YMM stack spills in `dot_q*_1_pack` / `dot_span_q*_pack`.
//! 4. Run `cpu_moe::` with `STRATA_AVXVNNI_VARIANT=pack` and `avx_vnni::` with
//!    `STRATA_AVXVNNI_VARIANT=dpwssd`.
//! 5. Span output must stay bit-identical to the matching single-row kernel
//!    times `scale` (`avx_vnni_span_matches_single_row_even_and_odd`).

use super::Q8K;
use crate::quant::GgmlType;
use half::f16;
use std::arch::asm;
use std::arch::x86_64::*;
use std::sync::OnceLock;

/// Chunk-level row-span kernel.
///
/// Args:
///     w: Packed weight bytes for `out.len()` consecutive rows.
///     rb: Bytes in one weight row (`ty.block_bytes() * n_blocks`).
///     xq: Shared Q8_K activation blocks for the current token.
///     scale: Tensor scale applied after each row dot.
///     out: Destination slice; `out[r]` receives row `r`.
///
/// Returns:
///     Writes `out[r] = dot(w[r*rb..(r+1)*rb], xq) * scale` for every row.
pub type SpanDot = fn(&[u8], usize, &[Q8K], f32, &mut [f32]);

/// Scale path used by the AVX-VNNI K-quant kernels.
///
/// Selected once from `STRATA_AVXVNNI_VARIANT`. Unknown values fall back to
/// [`VnniVariant::Pack`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VnniVariant {
    /// Packed `vpdpbusd` + `vpackssdw` + `vpdpwssd` (default).
    Pack,
    /// `vpmaddubsw` + `vpdpwssd`, bit-exact with AVX2 including Q5_K.
    Dpwssd,
}

/// Reports whether the CPU exposes AVX-VNNI, ignoring process overrides.
///
/// Args:
///     None. Reads CPUID only.
///
/// Returns:
///     `true` when `avxvnni` is present. Callers still have to check
///     AVX-512VL, `STRATA_SCALAR`, and `STRATA_NO_AVXVNNI`.
pub(crate) fn cpu_has_avxvnni() -> bool {
    is_x86_feature_detected!("avxvnni")
}

/// Reports whether this process should run the AVX-VNNI K-quant kernels.
///
/// Args:
///     None. Reads CPUID and the process environment.
///
/// Returns:
///     `true` only when the CPU reports `avxvnni`, `STRATA_SCALAR` is unset,
///     and `STRATA_NO_AVXVNNI` is not `1`. Cached in a [`OnceLock`].
pub fn has_avx_vnni() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("STRATA_SCALAR").is_none()
            && std::env::var("STRATA_NO_AVXVNNI").as_deref() != Ok("1")
            && is_x86_feature_detected!("avxvnni")
    })
}

/// Returns the scale path for this process.
///
/// Args:
///     None. Reads `STRATA_AVXVNNI_VARIANT` on the first call.
///
/// Returns:
///     [`VnniVariant::Dpwssd`] when the environment value is `dpwssd`,
///     otherwise [`VnniVariant::Pack`]. Cached in a [`OnceLock`].
fn vnni_variant() -> VnniVariant {
    static VARIANT: OnceLock<VnniVariant> = OnceLock::new();
    *VARIANT.get_or_init(|| match std::env::var("STRATA_AVXVNNI_VARIANT").as_deref() {
        Ok("dpwssd") => VnniVariant::Dpwssd,
        _ => VnniVariant::Pack,
    })
}

/// Selects the variant-specialized single-row VNNI kernel for `ty`.
///
/// Call this once at dispatch time (`int_dot`). The returned function pointer
/// is a thin tail-call into a `#[target_feature]` body, so per-row work does
/// not re-read `OnceLock` or branch on the variant.
///
/// Args:
///     ty: Weight type of the expert tensor.
///
/// Returns:
///     `Some(kernel)` for Q4_K, Q5_K, and Q6_K; `None` for every other type.
pub fn select_dot(ty: GgmlType) -> Option<fn(&[u8], &[Q8K]) -> f32> {
    let v = vnni_variant();
    match (ty, v) {
        (GgmlType::Q4K, VnniVariant::Pack) => Some(dot_q4k_pack_entry),
        (GgmlType::Q4K, VnniVariant::Dpwssd) => Some(dot_q4k_dpwssd_entry),
        (GgmlType::Q5K, VnniVariant::Pack) => Some(dot_q5k_pack_entry),
        (GgmlType::Q5K, VnniVariant::Dpwssd) => Some(dot_q5k_dpwssd_entry),
        (GgmlType::Q6K, VnniVariant::Pack) => Some(dot_q6k_pack_entry),
        (GgmlType::Q6K, VnniVariant::Dpwssd) => Some(dot_q6k_dpwssd_entry),
        _ => None,
    }
}

/// Selects the variant-specialized 4-activation VNNI kernel for `ty`.
///
/// Used by `int_dot4` on CPUs with AVX-VNNI and without AVX-512VL. The row is
/// decoded once and scored against four Q8_K streams.
///
/// Args:
///     ty: Weight type of the expert tensor.
///
/// Returns:
///     `Some(kernel)` for Q4_K, Q5_K, and Q6_K; `None` for every other type.
pub fn select_dot4(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]> {
    let v = vnni_variant();
    match (ty, v) {
        (GgmlType::Q4K, VnniVariant::Pack) => Some(dot4_q4k_pack_entry),
        (GgmlType::Q4K, VnniVariant::Dpwssd) => Some(dot4_q4k_dpwssd_entry),
        (GgmlType::Q5K, VnniVariant::Pack) => Some(dot4_q5k_pack_entry),
        (GgmlType::Q5K, VnniVariant::Dpwssd) => Some(dot4_q5k_dpwssd_entry),
        (GgmlType::Q6K, VnniVariant::Pack) => Some(dot4_q6k_pack_entry),
        (GgmlType::Q6K, VnniVariant::Dpwssd) => Some(dot4_q6k_dpwssd_entry),
        _ => None,
    }
}

/// Selects the chunk-level sequential 1-row VNNI span kernel for `ty`.
///
/// `DecodeExpertScratch` and `MultiExpertScratch` (`gl == 1`) call this so a
/// 64- or 128-row chunk runs inside one `#[target_feature]` frame. The span is
/// offered only when `dot` is one of this module's single-row entry points, so
/// a forced AVX2 `int_dot` (`STRATA_NO_AVXVNNI=1`) keeps the per-row AVX2 path.
///
/// Args:
///     ty: Weight type of the expert tensor.
///     dot: Kernel pointer previously returned by `int_dot(ty)`.
///
/// Returns:
///     `Some(span)` when `dot` is a VNNI Q4_K/Q5_K/Q6_K entry point;
///     `None` otherwise.
pub fn select_span_dot(ty: GgmlType, dot: fn(&[u8], &[Q8K]) -> f32) -> Option<SpanDot> {
    if !is_vnni_dot(dot) {
        return None;
    }
    let v = vnni_variant();
    match (ty, v) {
        (GgmlType::Q4K, VnniVariant::Pack) => Some(dot_span_q4k_pack_entry),
        (GgmlType::Q4K, VnniVariant::Dpwssd) => Some(dot_span_q4k_dpwssd_entry),
        (GgmlType::Q5K, VnniVariant::Pack) => Some(dot_span_q5k_pack_entry),
        (GgmlType::Q5K, VnniVariant::Dpwssd) => Some(dot_span_q5k_dpwssd_entry),
        (GgmlType::Q6K, VnniVariant::Pack) => Some(dot_span_q6k_pack_entry),
        (GgmlType::Q6K, VnniVariant::Dpwssd) => Some(dot_span_q6k_dpwssd_entry),
        _ => None,
    }
}

/// Reports whether `dot` is one of this module's single-row entry points.
///
/// Args:
///     dot: Function pointer returned by `int_dot` or a direct caller.
///
/// Returns:
///     `true` when `dot` is a Pack/Dpwssd entry or the public `dot_q4k` /
///     `dot_q5k` / `dot_q6k` wrappers.
fn is_vnni_dot(dot: fn(&[u8], &[Q8K]) -> f32) -> bool {
    std::ptr::fn_addr_eq(dot, dot_q4k_pack_entry as fn(&[u8], &[Q8K]) -> f32)
        || std::ptr::fn_addr_eq(dot, dot_q4k_dpwssd_entry as fn(&[u8], &[Q8K]) -> f32)
        || std::ptr::fn_addr_eq(dot, dot_q5k_pack_entry as fn(&[u8], &[Q8K]) -> f32)
        || std::ptr::fn_addr_eq(dot, dot_q5k_dpwssd_entry as fn(&[u8], &[Q8K]) -> f32)
        || std::ptr::fn_addr_eq(dot, dot_q6k_pack_entry as fn(&[u8], &[Q8K]) -> f32)
        || std::ptr::fn_addr_eq(dot, dot_q6k_dpwssd_entry as fn(&[u8], &[Q8K]) -> f32)
        || std::ptr::fn_addr_eq(dot, dot_q4k as fn(&[u8], &[Q8K]) -> f32)
        || std::ptr::fn_addr_eq(dot, dot_q5k as fn(&[u8], &[Q8K]) -> f32)
        || std::ptr::fn_addr_eq(dot, dot_q6k as fn(&[u8], &[Q8K]) -> f32)
}

// ---------------------------------------------------------------------------
// Thin tail-callable variant entry points (scalar f32 return -> Win64 xmm0)
//
// These wrappers exist so `int_dot` / `int_dot4` / `select_span_dot` can hand
// out a plain `fn` pointer. Returning `f32` (Win64 `xmm0`) lets LLVM emit a
// one-instruction tail `jmp` into the `#[target_feature]` body. Returning
// `[f32; 1]` previously forced a Win64 hidden-pointer ABI, extra XMM spills,
// and `vzeroupper` on every row.
// ---------------------------------------------------------------------------

/// Tail-calls the Q4_K Pack single-row kernel.
///
/// Args:
///     row: Packed Q4_K bytes for one weight row.
///     xq: Q8_K activation blocks covering the same columns.
///
/// Returns:
///     Unscaled Q4_K · Q8_K dot product.
fn dot_q4k_pack_entry(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe { dot_q4k_1_pack(row, xq) }
}
/// Tail-calls the Q4_K Dpwssd single-row kernel.
///
/// Args:
///     row: Packed Q4_K bytes for one weight row.
///     xq: Q8_K activation blocks covering the same columns.
///
/// Returns:
///     Unscaled Q4_K · Q8_K dot product, bit-exact with AVX2.
fn dot_q4k_dpwssd_entry(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe { dot_q4k_1_dpwssd(row, xq) }
}
/// Tail-calls the Q5_K Pack single-row kernel.
///
/// Args:
///     row: Packed Q5_K bytes for one weight row.
///     xq: Q8_K activation blocks covering the same columns.
///
/// Returns:
///     Unscaled Q5_K · Q8_K dot product.
fn dot_q5k_pack_entry(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe { dot_q5k_1_pack(row, xq) }
}
/// Tail-calls the Q5_K Dpwssd single-row kernel.
///
/// Args:
///     row: Packed Q5_K bytes for one weight row.
///     xq: Q8_K activation blocks covering the same columns.
///
/// Returns:
///     Unscaled Q5_K · Q8_K dot product, bit-exact with AVX2.
fn dot_q5k_dpwssd_entry(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe { dot_q5k_1_dpwssd(row, xq) }
}
/// Tail-calls the Q6_K Pack single-row kernel.
///
/// Args:
///     row: Packed Q6_K bytes for one weight row.
///     xq: Q8_K activation blocks covering the same columns.
///
/// Returns:
///     Unscaled Q6_K · Q8_K dot product.
fn dot_q6k_pack_entry(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe { dot_q6k_1_pack(row, xq) }
}
/// Tail-calls the Q6_K Dpwssd single-row kernel.
///
/// Args:
///     row: Packed Q6_K bytes for one weight row.
///     xq: Q8_K activation blocks covering the same columns.
///
/// Returns:
///     Unscaled Q6_K · Q8_K dot product, bit-exact with AVX2.
fn dot_q6k_dpwssd_entry(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe { dot_q6k_1_dpwssd(row, xq) }
}

/// Tail-calls the Q4_K Pack 4-activation kernel.
///
/// Args:
///     row: Packed Q4_K bytes for one weight row.
///     xq: Four Q8_K activation streams.
///
/// Returns:
///     Four unscaled dots, one per activation.
fn dot4_q4k_pack_entry(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe { dot_q4k_n_pack::<4>(row, xq) }
}
/// Tail-calls the Q4_K Dpwssd 4-activation kernel.
///
/// Args:
///     row: Packed Q4_K bytes for one weight row.
///     xq: Four Q8_K activation streams.
///
/// Returns:
///     Four unscaled dots, bit-exact with AVX2.
fn dot4_q4k_dpwssd_entry(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe { dot_q4k_n_dpwssd::<4>(row, xq) }
}
/// Tail-calls the Q5_K Pack 4-activation kernel.
///
/// Args:
///     row: Packed Q5_K bytes for one weight row.
///     xq: Four Q8_K activation streams.
///
/// Returns:
///     Four unscaled dots, one per activation.
fn dot4_q5k_pack_entry(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe { dot_q5k_n_pack::<4>(row, xq) }
}
/// Tail-calls the Q5_K Dpwssd 4-activation kernel.
///
/// Args:
///     row: Packed Q5_K bytes for one weight row.
///     xq: Four Q8_K activation streams.
///
/// Returns:
///     Four unscaled dots, bit-exact with AVX2.
fn dot4_q5k_dpwssd_entry(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe { dot_q5k_n_dpwssd::<4>(row, xq) }
}
/// Tail-calls the Q6_K Pack 4-activation kernel.
///
/// Args:
///     row: Packed Q6_K bytes for one weight row.
///     xq: Four Q8_K activation streams.
///
/// Returns:
///     Four unscaled dots, one per activation.
fn dot4_q6k_pack_entry(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe { dot_q6k_n_pack::<4>(row, xq) }
}
/// Tail-calls the Q6_K Dpwssd 4-activation kernel.
///
/// Args:
///     row: Packed Q6_K bytes for one weight row.
///     xq: Four Q8_K activation streams.
///
/// Returns:
///     Four unscaled dots, bit-exact with AVX2.
fn dot4_q6k_dpwssd_entry(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe { dot_q6k_n_dpwssd::<4>(row, xq) }
}

/// Tail-calls the Q4_K Pack span kernel.
///
/// Args:
///     w: Packed Q4_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination dots.
///
/// Returns:
///     Writes scaled Q4_K Pack dots into `out`.
fn dot_span_q4k_pack_entry(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe { dot_span_q4k_pack(w, rb, xq, scale, out) }
}
/// Tail-calls the Q4_K Dpwssd span kernel.
///
/// Args:
///     w: Packed Q4_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination dots.
///
/// Returns:
///     Writes scaled Q4_K Dpwssd dots into `out`.
fn dot_span_q4k_dpwssd_entry(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe { dot_span_q4k_dpwssd(w, rb, xq, scale, out) }
}
/// Tail-calls the Q5_K Pack span kernel.
///
/// Args:
///     w: Packed Q5_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination dots.
///
/// Returns:
///     Writes scaled Q5_K Pack dots into `out`.
fn dot_span_q5k_pack_entry(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe { dot_span_q5k_pack(w, rb, xq, scale, out) }
}
/// Tail-calls the Q5_K Dpwssd span kernel.
///
/// Args:
///     w: Packed Q5_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination dots.
///
/// Returns:
///     Writes scaled Q5_K Dpwssd dots into `out`.
fn dot_span_q5k_dpwssd_entry(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe { dot_span_q5k_dpwssd(w, rb, xq, scale, out) }
}
/// Tail-calls the Q6_K Pack span kernel.
///
/// Args:
///     w: Packed Q6_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination dots.
///
/// Returns:
///     Writes scaled Q6_K Pack dots into `out`.
fn dot_span_q6k_pack_entry(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe { dot_span_q6k_pack(w, rb, xq, scale, out) }
}
/// Tail-calls the Q6_K Dpwssd span kernel.
///
/// Args:
///     w: Packed Q6_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination dots.
///
/// Returns:
///     Writes scaled Q6_K Dpwssd dots into `out`.
fn dot_span_q6k_dpwssd_entry(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe { dot_span_q6k_dpwssd(w, rb, xq, scale, out) }
}

// ---------------------------------------------------------------------------
// Public test entry points
// ---------------------------------------------------------------------------

/// Scores one Q4_K row against one Q8_K activation.
///
/// Args:
///     row: Packed Q4_K bytes (`144 * n_blocks`).
///     xq: Q8_K activation blocks.
///
/// Returns:
///     Unscaled dot product using the process [`VnniVariant`].
pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        match vnni_variant() {
            VnniVariant::Pack => dot_q4k_1_pack(row, xq),
            VnniVariant::Dpwssd => dot_q4k_1_dpwssd(row, xq),
        }
    }
}

/// Scores one Q4_K row against four Q8_K activations.
///
/// Args:
///     row: Packed Q4_K bytes.
///     xq: Four Q8_K activation streams.
///
/// Returns:
///     Four unscaled dots. Kept for tests; production decode uses [`select_dot4`].
#[allow(dead_code)]
pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        match vnni_variant() {
            VnniVariant::Pack => dot_q4k_n_pack::<4>(row, xq),
            VnniVariant::Dpwssd => dot_q4k_n_dpwssd::<4>(row, xq),
        }
    }
}

/// Scores one Q5_K row against one Q8_K activation.
///
/// Args:
///     row: Packed Q5_K bytes (`176 * n_blocks`).
///     xq: Q8_K activation blocks.
///
/// Returns:
///     Unscaled dot product using the process [`VnniVariant`].
pub fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        match vnni_variant() {
            VnniVariant::Pack => dot_q5k_1_pack(row, xq),
            VnniVariant::Dpwssd => dot_q5k_1_dpwssd(row, xq),
        }
    }
}

/// Scores one Q5_K row against four Q8_K activations.
///
/// Args:
///     row: Packed Q5_K bytes.
///     xq: Four Q8_K activation streams.
///
/// Returns:
///     Four unscaled dots. Kept for tests; production decode uses [`select_dot4`].
#[allow(dead_code)]
pub fn dot4_q5k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        match vnni_variant() {
            VnniVariant::Pack => dot_q5k_n_pack::<4>(row, xq),
            VnniVariant::Dpwssd => dot_q5k_n_dpwssd::<4>(row, xq),
        }
    }
}

/// Scores one Q6_K row against one Q8_K activation.
///
/// Args:
///     row: Packed Q6_K bytes (`210 * n_blocks`).
///     xq: Q8_K activation blocks.
///
/// Returns:
///     Unscaled dot product using the process [`VnniVariant`].
pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        match vnni_variant() {
            VnniVariant::Pack => dot_q6k_1_pack(row, xq),
            VnniVariant::Dpwssd => dot_q6k_1_dpwssd(row, xq),
        }
    }
}

/// Scores one Q6_K row against four Q8_K activations.
///
/// Args:
///     row: Packed Q6_K bytes.
///     xq: Four Q8_K activation streams.
///
/// Returns:
///     Four unscaled dots. Kept for tests; production decode uses [`select_dot4`].
#[allow(dead_code)]
pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        match vnni_variant() {
            VnniVariant::Pack => dot_q6k_n_pack::<4>(row, xq),
            VnniVariant::Dpwssd => dot_q6k_n_dpwssd::<4>(row, xq),
        }
    }
}

// ---------------------------------------------------------------------------
// Q4_K kernels
// ---------------------------------------------------------------------------

/// `vpshufb` masks that expand a `vpbroadcastq` of packed Q4_K/Q5_K scales.
///
/// Args:
///     Index `J` in `0..4` selects the mask for scale pair `(s_{2J}, s_{2J+1})`.
///
/// Returns:
///     A 32-byte control that turns `[s0..s7]` repeated in every 64-bit lane
///     into i16 lanes `[s_{2J} x4, s_{2J+1} x4]`. Byte `0x80` zeroes the high
///     half of each i16. One memory-folded `vpshufb` replaces `vpmovzxbw` +
///     `vpermd` and keeps the Q5_K Pack kernels spill-free.
const Q4K_SCALE_MASKS: [[u8; 32]; 4] = [
    [
        0, 0x80, 0, 0x80, 0, 0x80, 0, 0x80, 1, 0x80, 1, 0x80, 1, 0x80, 1, 0x80,
        0, 0x80, 0, 0x80, 0, 0x80, 0, 0x80, 1, 0x80, 1, 0x80, 1, 0x80, 1, 0x80,
    ],
    [
        2, 0x80, 2, 0x80, 2, 0x80, 2, 0x80, 3, 0x80, 3, 0x80, 3, 0x80, 3, 0x80,
        2, 0x80, 2, 0x80, 2, 0x80, 2, 0x80, 3, 0x80, 3, 0x80, 3, 0x80, 3, 0x80,
    ],
    [
        4, 0x80, 4, 0x80, 4, 0x80, 4, 0x80, 5, 0x80, 5, 0x80, 5, 0x80, 5, 0x80,
        4, 0x80, 4, 0x80, 4, 0x80, 4, 0x80, 5, 0x80, 5, 0x80, 5, 0x80, 5, 0x80,
    ],
    [
        6, 0x80, 6, 0x80, 6, 0x80, 6, 0x80, 7, 0x80, 7, 0x80, 7, 0x80, 7, 0x80,
        6, 0x80, 6, 0x80, 6, 0x80, 6, 0x80, 7, 0x80, 7, 0x80, 7, 0x80, 7, 0x80,
    ],
];

/// Scores `nb` Q4_K blocks of one row with the Pack path.
///
/// Args:
///     rp: Pointer to the first Q4_K block of the row.
///     nb: Number of 144-byte blocks to score.
///     xq: Q8_K activation blocks; length must be at least `nb`.
///     m4: Broadcast `0x0F` nibble mask.
///
/// Returns:
///     Unscaled Q4_K · Q8_K dot product.
///
/// Safety:
///     `rp` must address `nb` complete Q4_K blocks, `xq.len() >= nb`, and the
///     CPU must support AVX2, FMA, and AVX-VNNI.
#[inline(always)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_1_pack_raw(rp: *const u8, nb: usize, xq: &[Q8K], m4: __m256i) -> f32 {
    unsafe {
        let mut sumf = 0f32;
        for i in 0..nb {
            let b = rp.add(i * 144);
            let y = xq.get_unchecked(i);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let sc256 = q4k_scale_vec(sc);

            let bits0 = loadu(b.add(16));
            let w00 = _mm256_and_si256(bits0, m4);
            let w01 = _mm256_and_si256(_mm256_srli_epi16(bits0, 4), m4);
            let mut sum0 = pack_maddwd(w00, q8(y, 0), w01, q8(y, 32), q4k_scale_shuf::<0>(sc256));

            let bits1 = loadu(b.add(48));
            let w10 = _mm256_and_si256(bits1, m4);
            let w11 = _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4);
            let mut sum1 = pack_maddwd(w10, q8(y, 64), w11, q8(y, 96), q4k_scale_shuf::<1>(sc256));

            let bits2 = loadu(b.add(80));
            let w20 = _mm256_and_si256(bits2, m4);
            let w21 = _mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4);
            sum0 = pack_dpwssd(sum0, w20, q8(y, 128), w21, q8(y, 160), q4k_scale_shuf::<2>(sc256));

            let bits3 = loadu(b.add(112));
            let w30 = _mm256_and_si256(bits3, m4);
            let w31 = _mm256_and_si256(_mm256_srli_epi16(bits3, 4), m4);
            sum1 = pack_dpwssd(sum1, w30, q8(y, 192), w31, q8(y, 224), q4k_scale_shuf::<3>(sc256));

            let (d, dm) = d16_pair_ptr(b);
            let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
            let m = k4_min_dot_bs(mn, bs);
            let isum = hsum_i32(_mm256_add_epi32(sum0, sum1));
            sumf += d * y.d * isum as f32 - dm * y.d * m as f32;
        }
        sumf
    }
}
/// Scores one Q4_K row with the Pack path.
///
/// Args:
///     row: Packed Q4_K bytes.
///     xq: Q8_K activation blocks.
///
/// Returns:
///     Unscaled Q4_K · Q8_K dot product.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_1_pack(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let nb = xq.len().min(row.len() / 144);
        dot_q4k_1_pack_raw(row.as_ptr(), nb, xq, m4)
    }
}

/// Scores one Q4_K row with the Dpwssd path.
///
/// Args:
///     row: Packed Q4_K bytes.
///     xq: Q8_K activation blocks.
///
/// Returns:
///     Unscaled Q4_K · Q8_K dot product, bit-exact with AVX2.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_1_dpwssd(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe { dot_q4k_n_dpwssd::<1>(row, [xq])[0] }
}

/// Scores a Q4_K row chunk with sequential 1-row Pack streaming.
///
/// One `#[target_feature]` frame covers the whole chunk so each row avoids
/// Win64 XMM save/restore, `vzeroupper`, and an indirect call. Rows are walked
/// in address order to keep a linear DRAM stream and memory-folded Q8 loads.
///
/// Args:
///     w: Packed Q4_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination slice, one f32 per row.
///
/// Returns:
///     Writes `out[r] = dot(row r) * scale`.
///
/// Safety:
///     `w.len() >= out.len() * rb`, and the CPU must support AVX2, FMA, and
///     AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_span_q4k_pack(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe {
        let n_rows = out.len();
        if n_rows == 0 {
            return;
        }
        let nb = (rb / 144).min(xq.len());
        let m4 = _mm256_set1_epi8(0x0F);
        let wp = w.as_ptr();
        let op = out.as_mut_ptr();
        for r in 0..n_rows {
            *op.add(r) = dot_q4k_1_pack_raw(wp.add(r * rb), nb, xq, m4) * scale;
        }
    }
}

/// Scores a Q4_K row chunk with sequential 1-row Dpwssd streaming.
///
/// Args:
///     w: Packed Q4_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination slice, one f32 per row.
///
/// Returns:
///     Writes `out[r] = dot(row r) * scale`, bit-exact with AVX2.
///
/// Safety:
///     `w.len() >= out.len() * rb`, and the CPU must support AVX2, FMA, and
///     AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_span_q4k_dpwssd(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe {
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = dot_q4k_n_dpwssd::<1>(&w[r * rb..(r + 1) * rb], [xq])[0] * scale;
        }
    }
}

/// Scores one Q4_K row against `T` activations with the Pack path.
///
/// Args:
///     row: Packed Q4_K bytes.
///     xq: `T` Q8_K activation streams.
///
/// Returns:
///     `T` unscaled dots.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_n_pack<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 144);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 144);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let sc256 = q4k_scale_vec(sc);
            let mut sumi = [_mm256_setzero_si256(); T];
            for j in 0..4 {
                let bits = loadu(b.add(16 + 32 * j));
                let w0 = _mm256_and_si256(bits, m4);
                let w1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                let scv = match j {
                    0 => q4k_scale_shuf::<0>(sc256),
                    1 => q4k_scale_shuf::<1>(sc256),
                    2 => q4k_scale_shuf::<2>(sc256),
                    _ => q4k_scale_shuf::<3>(sc256),
                };
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    let q0 = q8(y, 64 * j);
                    let q1 = q8(y, 64 * j + 32);
                    sumi[k] = if j == 0 {
                        pack_maddwd(w0, q0, w1, q1, scv)
                    } else {
                        pack_dpwssd(sumi[k], w0, q0, w1, q1, scv)
                    };
                }
            }
            let (d, dm) = d16_pair_ptr(b);
            for k in 0..T {
                let y = xq[k].get_unchecked(i);
                let m = k4_min_dot(mn, y);
                sumf[k] += d * y.d * hsum_i32(sumi[k]) as f32 - dm * y.d * m as f32;
            }
        }
        sumf
    }
}

/// Scores one Q4_K row against `T` activations with the Dpwssd path.
///
/// Args:
///     row: Packed Q4_K bytes.
///     xq: `T` Q8_K activation streams.
///
/// Returns:
///     `T` unscaled dots, bit-exact with AVX2.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_n_dpwssd<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 144);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 144);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let mut sumi = [_mm256_setzero_si256(); T];
            for j in 0..4 {
                let bits = loadu(b.add(16 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let w0 = _mm256_and_si256(bits, m4);
                let w1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                let sv0 = _mm256_set1_epi16(s0 as i16);
                let sv1 = _mm256_set1_epi16(s1 as i16);
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = if j == 0 {
                        let first = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, q8(y, 0)), sv0);
                        dpwssd_fused(first, _mm256_maddubs_epi16(w1, q8(y, 32)), sv1)
                    } else {
                        let mid = dpwssd_fused(sumi[k], _mm256_maddubs_epi16(w0, q8(y, 64 * j)), sv0);
                        dpwssd_fused(mid, _mm256_maddubs_epi16(w1, q8(y, 64 * j + 32)), sv1)
                    };
                }
            }
            let (d, dm) = d16_pair_ptr(b);
            for k in 0..T {
                let y = xq[k].get_unchecked(i);
                let m = k4_min_dot(mn, y);
                sumf[k] += d * y.d * hsum_i32(sumi[k]) as f32 - dm * y.d * m as f32;
            }
        }
        sumf
    }
}

// ---------------------------------------------------------------------------
// Q5_K kernels
// ---------------------------------------------------------------------------

/// Scores `nb` Q5_K blocks of one row with the Pack path.
///
/// Uses one running accumulator, `{vex} vpdpwssd`, and memory-folded `vpshufb`
/// scale masks so peak live YMMs stay at or below 11 and the kernel does not
/// spill YMM registers to the stack.
///
/// Args:
///     rp: Pointer to the first Q5_K block of the row.
///     nb: Number of 176-byte blocks to score.
///     xq: Q8_K activation blocks; length must be at least `nb`.
///     m4: Broadcast `0x0F` nibble mask.
///     m16: Broadcast `16` high-bit mask.
///
/// Returns:
///     Unscaled Q5_K · Q8_K dot product.
///
/// Safety:
///     `rp` must address `nb` complete Q5_K blocks, `xq.len() >= nb`, and the
///     CPU must support AVX2, FMA, and AVX-VNNI.
#[inline(always)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_1_pack_raw(rp: *const u8, nb: usize, xq: &[Q8K], m4: __m256i, m16: __m256i) -> f32 {
    unsafe {
        let mut sumf = 0f32;
        for i in 0..nb {
            let b = rp.add(i * 176);
            let y = xq.get_unchecked(i);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let sc256 = q4k_scale_vec(sc);
            let mut qh = loadu(b.add(16));

            let bits0 = loadu(b.add(48));
            let w00 = _mm256_or_si256(_mm256_and_si256(bits0, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m16));
            let w01 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits0, 4), m4), _mm256_and_si256(_mm256_slli_epi16(qh, 3), m16));
            let mut sumi = pack_maddwd(w00, q8(y, 0), w01, q8(y, 32), q4k_scale_shuf::<0>(sc256));

            qh = _mm256_srli_epi16(qh, 2);
            let bits1 = loadu(b.add(80));
            let w10 = _mm256_or_si256(_mm256_and_si256(bits1, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m16));
            let w11 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4), _mm256_and_si256(_mm256_slli_epi16(qh, 3), m16));
            sumi = pack_dpwssd(sumi, w10, q8(y, 64), w11, q8(y, 96), q4k_scale_shuf::<1>(sc256));

            qh = _mm256_srli_epi16(qh, 2);
            let bits2 = loadu(b.add(112));
            let w20 = _mm256_or_si256(_mm256_and_si256(bits2, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m16));
            let w21 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits2, 4), m4), _mm256_and_si256(_mm256_slli_epi16(qh, 3), m16));
            sumi = pack_dpwssd(sumi, w20, q8(y, 128), w21, q8(y, 160), q4k_scale_shuf::<2>(sc256));

            qh = _mm256_srli_epi16(qh, 2);
            let bits3 = loadu(b.add(144));
            let w30 = _mm256_or_si256(_mm256_and_si256(bits3, m4), _mm256_and_si256(_mm256_slli_epi16(qh, 4), m16));
            let w31 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits3, 4), m4), _mm256_and_si256(_mm256_slli_epi16(qh, 3), m16));
            sumi = pack_dpwssd(sumi, w30, q8(y, 192), w31, q8(y, 224), q4k_scale_shuf::<3>(sc256));

            let (d, dm) = d16_pair_ptr(b);
            let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
            let m = k4_min_dot_bs(mn, bs);
            sumf += d * y.d * hsum_i32(sumi) as f32 - dm * y.d * m as f32;
        }
        sumf
    }
}
/// Scores one Q5_K row with the Pack path.
///
/// Args:
///     row: Packed Q5_K bytes.
///     xq: Q8_K activation blocks.
///
/// Returns:
///     Unscaled Q5_K · Q8_K dot product.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_1_pack(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let nb = xq.len().min(row.len() / 176);
        dot_q5k_1_pack_raw(row.as_ptr(), nb, xq, m4, m16)
    }
}

/// Scores one Q5_K row with the Dpwssd path.
///
/// Args:
///     row: Packed Q5_K bytes.
///     xq: Q8_K activation blocks.
///
/// Returns:
///     Unscaled Q5_K · Q8_K dot product, bit-exact with AVX2.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_1_dpwssd(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe { dot_q5k_n_dpwssd::<1>(row, [xq])[0] }
}

/// Scores a Q5_K row chunk with sequential 1-row Pack streaming.
///
/// Args:
///     w: Packed Q5_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination slice, one f32 per row.
///
/// Returns:
///     Writes `out[r] = dot(row r) * scale`.
///
/// Safety:
///     `w.len() >= out.len() * rb`, and the CPU must support AVX2, FMA, and
///     AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_span_q5k_pack(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe {
        let n_rows = out.len();
        if n_rows == 0 {
            return;
        }
        let nb = (rb / 176).min(xq.len());
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let wp = w.as_ptr();
        let op = out.as_mut_ptr();
        for r in 0..n_rows {
            *op.add(r) = dot_q5k_1_pack_raw(wp.add(r * rb), nb, xq, m4, m16) * scale;
        }
    }
}

/// Scores a Q5_K row chunk with sequential 1-row Dpwssd streaming.
///
/// Args:
///     w: Packed Q5_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination slice, one f32 per row.
///
/// Returns:
///     Writes `out[r] = dot(row r) * scale`, bit-exact with AVX2.
///
/// Safety:
///     `w.len() >= out.len() * rb`, and the CPU must support AVX2, FMA, and
///     AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_span_q5k_dpwssd(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe {
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = dot_q5k_n_dpwssd::<1>(&w[r * rb..(r + 1) * rb], [xq])[0] * scale;
        }
    }
}

/// Scores one Q5_K row against `T` activations with the Pack path.
///
/// Args:
///     row: Packed Q5_K bytes.
///     xq: `T` Q8_K activation streams.
///
/// Returns:
///     `T` unscaled dots.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_n_pack<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 176);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 176);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let sc256 = q4k_scale_vec(sc);
            let mut qh_s = loadu(b.add(16));
            let mut sumi = [_mm256_setzero_si256(); T];
            for j in 0..4 {
                let bits = loadu(b.add(48 + 32 * j));
                let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                let scv = match j {
                    0 => q4k_scale_shuf::<0>(sc256),
                    1 => q4k_scale_shuf::<1>(sc256),
                    2 => q4k_scale_shuf::<2>(sc256),
                    _ => q4k_scale_shuf::<3>(sc256),
                };
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    let q0 = q8(y, 64 * j);
                    let q1 = q8(y, 64 * j + 32);
                    sumi[k] = if j == 0 {
                        pack_maddwd(w0, q0, w1, q1, scv)
                    } else {
                        pack_dpwssd(sumi[k], w0, q0, w1, q1, scv)
                    };
                }
                if j < 3 {
                    qh_s = _mm256_srli_epi16(qh_s, 2);
                }
            }
            let (d, dm) = d16_pair_ptr(b);
            for k in 0..T {
                let y = xq[k].get_unchecked(i);
                let m = k4_min_dot(mn, y);
                sumf[k] += d * y.d * hsum_i32(sumi[k]) as f32 - dm * y.d * m as f32;
            }
        }
        sumf
    }
}

/// Scores one Q5_K row against `T` activations with the Dpwssd path.
///
/// Uses the AVX2 `fmadd` reduction so the result stays bit-exact with AVX2.
///
/// Args:
///     row: Packed Q5_K bytes.
///     xq: `T` Q8_K activation streams.
///
/// Returns:
///     `T` unscaled dots, bit-exact with AVX2.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_n_dpwssd<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let (mut acc, mut sumf) = ([_mm256_setzero_ps(); T], [0f32; T]);
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 176);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 176);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let mut qh_s = loadu(b.add(16));
            let mut sumi = [_mm256_setzero_si256(); T];
            for j in 0..4 {
                let bits = loadu(b.add(48 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                let sv0 = _mm256_set1_epi16(s0 as i16);
                let sv1 = _mm256_set1_epi16(s1 as i16);
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = if j == 0 {
                        let first = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, q8(y, 0)), sv0);
                        dpwssd_fused(first, _mm256_maddubs_epi16(w1, q8(y, 32)), sv1)
                    } else {
                        let mid = dpwssd_fused(sumi[k], _mm256_maddubs_epi16(w0, q8(y, 64 * j)), sv0);
                        dpwssd_fused(mid, _mm256_maddubs_epi16(w1, q8(y, 64 * j + 32)), sv1)
                    };
                }
                if j < 3 {
                    qh_s = _mm256_srli_epi16(qh_s, 2);
                }
            }
            let (d, dm) = d16_pair_ptr(b);
            for k in 0..T {
                let y = xq[k].get_unchecked(i);
                let m = k4_min_dot(mn, y);
                acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(y.d * d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
                sumf[k] -= y.d * dm * m as f32;
            }
        }
        std::array::from_fn(|k| hsum_ps(acc[k]) + sumf[k])
    }
}

// ---------------------------------------------------------------------------
// Q6_K kernels
// ---------------------------------------------------------------------------

/// `vpshufb` mask for Q6_K scale pair 0 (`s0..s3`).
///
/// Expands `[s0..s7 | s0..s7]` i16 lanes into the packed scale vector used by
/// the first 64-weight half of a 128-weight group. One memory-folded `vpshufb`
/// replaces the previous ~40-instruction scalar expansion.
const Q6K_SCALE_MASK_P0: [u8; 32] = [
    0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5, // lo: [s0×4, s2×4]
    2, 3, 2, 3, 2, 3, 2, 3, 6, 7, 6, 7, 6, 7, 6, 7, // hi: [s1×4, s3×4]
];
/// `vpshufb` mask for Q6_K scale pair 1 (`s4..s7`).
///
/// Same layout as [`Q6K_SCALE_MASK_P0`] for the second 64-weight half.
const Q6K_SCALE_MASK_P1: [u8; 32] = [
    8, 9, 8, 9, 8, 9, 8, 9, 12, 13, 12, 13, 12, 13, 12, 13, // lo: [s4×4, s6×4]
    10, 11, 10, 11, 10, 11, 10, 11, 14, 15, 14, 15, 14, 15, 14, 15, // hi: [s5×4, s7×4]
];

/// Scores `nb` Q6_K blocks of one row with the Pack path.
///
/// Uses memory-folded `vpshufb` scale masks and one accumulator so the kernel
/// does not spill YMM registers.
///
/// Args:
///     rp: Pointer to the first Q6_K block of the row.
///     nb: Number of 210-byte blocks to score.
///     xq: Q8_K activation blocks; length must be at least `nb`.
///     m4: Broadcast `0x0F` nibble mask.
///     m30: Broadcast `0x30` high-bit mask.
///
/// Returns:
///     Unscaled Q6_K · Q8_K dot product.
///
/// Safety:
///     `rp` must address `nb` complete Q6_K blocks, `xq.len() >= nb`, and the
///     CPU must support AVX2, FMA, and AVX-VNNI.
#[inline(always)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_1_pack_raw(rp: *const u8, nb: usize, xq: &[Q8K], m4: __m256i, m30: __m256i) -> f32 {
    unsafe {
        let mut sumf = 0f32;
        for i in 0..nb {
            let b = rp.add(i * 210);
            let y = xq.get_unchecked(i);
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));

            // n = 0
            let s0_256 = _mm256_permute2x128_si256::<0x00>(sc16, sc16);
            let (la0, lb0, qh0) = (loadu(b), loadu(b.add(32)), loadu(b.add(128)));
            let w00 = _mm256_or_si256(_mm256_and_si256(la0, m4), q6k_hi_bits::<0>(qh0, m30));
            let w01 = _mm256_or_si256(_mm256_and_si256(lb0, m4), q6k_hi_bits::<1>(qh0, m30));
            let mut sumi = pack_maddwd(w00, q8(y, 0), w01, q8(y, 32), q6k_scale_shuf_p0(s0_256));

            let w02 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la0, 4), m4), q6k_hi_bits::<2>(qh0, m30));
            let w03 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb0, 4), m4), q6k_hi_bits::<3>(qh0, m30));
            sumi = pack_dpwssd(sumi, w02, q8(y, 64), w03, q8(y, 96), q6k_scale_shuf_p1(s0_256));

            // n = 1
            let s1_256 = _mm256_permute2x128_si256::<0x11>(sc16, sc16);
            let (la1, lb1, qh1) = (loadu(b.add(64)), loadu(b.add(96)), loadu(b.add(160)));
            let w10 = _mm256_or_si256(_mm256_and_si256(la1, m4), q6k_hi_bits::<0>(qh1, m30));
            let w11 = _mm256_or_si256(_mm256_and_si256(lb1, m4), q6k_hi_bits::<1>(qh1, m30));
            sumi = pack_dpwssd(sumi, w10, q8(y, 128), w11, q8(y, 160), q6k_scale_shuf_p0(s1_256));

            let w12 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la1, 4), m4), q6k_hi_bits::<2>(qh1, m30));
            let w13 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb1, 4), m4), q6k_hi_bits::<3>(qh1, m30));
            sumi = pack_dpwssd(sumi, w12, q8(y, 192), w13, q8(y, 224), q6k_scale_shuf_p1(s1_256));

            let d6 = d16_ptr(b.add(208));
            let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
            let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
            sumf += d6 * y.d * (hsum_i32(sumi) - 32 * m) as f32;
        }
        sumf
    }
}
/// Scores one Q6_K row with the Pack path.
///
/// Args:
///     row: Packed Q6_K bytes.
///     xq: Q8_K activation blocks.
///
/// Returns:
///     Unscaled Q6_K · Q8_K dot product.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_1_pack(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let (m4, m30) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(0x30));
        let nb = xq.len().min(row.len() / 210);
        dot_q6k_1_pack_raw(row.as_ptr(), nb, xq, m4, m30)
    }
}

/// Scores one Q6_K row with the Dpwssd path.
///
/// Args:
///     row: Packed Q6_K bytes.
///     xq: Q8_K activation blocks.
///
/// Returns:
///     Unscaled Q6_K · Q8_K dot product, bit-exact with AVX2.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_1_dpwssd(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe { dot_q6k_n_dpwssd::<1>(row, [xq])[0] }
}

/// Scores a Q6_K row chunk with sequential 1-row Pack streaming.
///
/// Args:
///     w: Packed Q6_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination slice, one f32 per row.
///
/// Returns:
///     Writes `out[r] = dot(row r) * scale`.
///
/// Safety:
///     `w.len() >= out.len() * rb`, and the CPU must support AVX2, FMA, and
///     AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_span_q6k_pack(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe {
        let n_rows = out.len();
        if n_rows == 0 {
            return;
        }
        let nb = (rb / 210).min(xq.len());
        let (m4, m30) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(0x30));
        let wp = w.as_ptr();
        let op = out.as_mut_ptr();
        for r in 0..n_rows {
            *op.add(r) = dot_q6k_1_pack_raw(wp.add(r * rb), nb, xq, m4, m30) * scale;
        }
    }
}

/// Scores a Q6_K row chunk with sequential 1-row Dpwssd streaming.
///
/// Args:
///     w: Packed Q6_K rows.
///     rb: Bytes per row.
///     xq: Shared Q8_K activation.
///     scale: Tensor scale.
///     out: Destination slice, one f32 per row.
///
/// Returns:
///     Writes `out[r] = dot(row r) * scale`, bit-exact with AVX2.
///
/// Safety:
///     `w.len() >= out.len() * rb`, and the CPU must support AVX2, FMA, and
///     AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_span_q6k_dpwssd(w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32]) {
    unsafe {
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = dot_q6k_n_dpwssd::<1>(&w[r * rb..(r + 1) * rb], [xq])[0] * scale;
        }
    }
}

/// Scores one Q6_K row against `T` activations with the Pack path.
///
/// Streams two weight registers per pair so the kernel does not spill.
///
/// Args:
///     row: Packed Q6_K bytes.
///     xq: `T` Q8_K activation streams.
///
/// Returns:
///     `T` unscaled dots.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_n_pack<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let (m4, m30) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(0x30));
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 210);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 210);
            let mut sumi = [_mm256_setzero_si256(); T];
            for n in 0..2 {
                let sn16 = _mm_cvtepi8_epi16(_mm_loadl_epi64(b.add(192 + 8 * n) as *const __m128i));
                let sn = _mm256_set_m128i(sn16, sn16);
                // pair = 0
                let (la, lb, qh) = (loadu(b.add(64 * n)), loadu(b.add(64 * n + 32)), loadu(b.add(128 + 32 * n)));
                let w0 = _mm256_or_si256(_mm256_and_si256(la, m4), q6k_hi_bits::<0>(qh, m30));
                let w1 = _mm256_or_si256(_mm256_and_si256(lb, m4), q6k_hi_bits::<1>(qh, m30));
                let scv0 = q6k_scale_shuf_p0(sn);
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    let q0 = q8(y, 128 * n);
                    let q1 = q8(y, 128 * n + 32);
                    sumi[k] = if n == 0 {
                        pack_maddwd(w0, q0, w1, q1, scv0)
                    } else {
                        pack_dpwssd(sumi[k], w0, q0, w1, q1, scv0)
                    };
                }
                // pair = 1
                let (la, lb, qh) = (loadu(b.add(64 * n)), loadu(b.add(64 * n + 32)), loadu(b.add(128 + 32 * n)));
                let w2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), q6k_hi_bits::<2>(qh, m30));
                let w3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), q6k_hi_bits::<3>(qh, m30));
                let scv1 = q6k_scale_shuf_p1(sn);
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = pack_dpwssd(sumi[k], w2, q8(y, 128 * n + 64), w3, q8(y, 128 * n + 96), scv1);
                }
            }
            let d6 = d16_ptr(b.add(208));
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
            for k in 0..T {
                let y = xq[k].get_unchecked(i);
                let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
                let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
                sumf[k] += d6 * y.d * (hsum_i32(sumi[k]) - 32 * m) as f32;
            }
        }
        sumf
    }
}

/// Scores one Q6_K row against `T` activations with the Dpwssd path.
///
/// Args:
///     row: Packed Q6_K bytes.
///     xq: `T` Q8_K activation streams.
///
/// Returns:
///     `T` unscaled dots, bit-exact with AVX2.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_n_dpwssd<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let (m4, m30) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(0x30));
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 210);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 210);
            let sc = (b.add(192) as *const [i8; 16]).read_unaligned();
            let mut sumi = [_mm256_setzero_si256(); T];
            for n in 0..2 {
                let (la, lb, qh) = (loadu(b.add(64 * n)), loadu(b.add(64 * n + 32)), loadu(b.add(128 + 32 * n)));
                let w = [
                    _mm256_or_si256(_mm256_and_si256(la, m4), q6k_hi_bits::<0>(qh, m30)),
                    _mm256_or_si256(_mm256_and_si256(lb, m4), q6k_hi_bits::<1>(qh, m30)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), q6k_hi_bits::<2>(qh, m30)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), q6k_hi_bits::<3>(qh, m30)),
                ];
                for (kk, wk) in w.into_iter().enumerate() {
                    let g = 8 * n + 2 * kk;
                    let sv = _mm256_set_m128i(_mm_set1_epi16(sc[g + 1] as i16), _mm_set1_epi16(sc[g] as i16));
                    for k in 0..T {
                        let y = xq[k].get_unchecked(i);
                        let p = _mm256_maddubs_epi16(wk, q8(y, 128 * n + 32 * kk));
                        sumi[k] = if n == 0 && kk == 0 {
                            _mm256_madd_epi16(p, sv)
                        } else {
                            dpwssd_fused(sumi[k], p, sv)
                        };
                    }
                }
            }
            let d6 = d16_ptr(b.add(208));
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
            for k in 0..T {
                let y = xq[k].get_unchecked(i);
                let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
                let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
                sumf[k] += d6 * y.d * (hsum_i32(sumi[k]) - 32 * m) as f32;
            }
        }
        sumf
    }
}

// ---------------------------------------------------------------------------
// Low-level SIMD primitives
// ---------------------------------------------------------------------------

/// Emits VEX `vpdpwssd` as one fused instruction.
///
/// LLVM's X86 `MachineCombiner` (D148980) splits `_mm256_dpwssd_avx_epi32`
/// back into `vpmaddwd` + `vpaddd` under `-C target-cpu=x86-64-v3`. Inline
/// assembly keeps the fused form. After editing this helper, confirm the
/// generated code still contains `{vex} vpdpwssd`.
///
/// Args:
///     acc: Running i32 accumulator.
///     a: Packed i16 products (weights × activations after `vpackssdw`).
///     b: Packed i16 scales.
///
/// Returns:
///     `acc + madd(a, b)` as eight i32 lanes.
///
/// Safety:
///     The CPU must support AVX2 and AVX-VNNI.
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn dpwssd_fused(mut acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
    unsafe {
        asm!(
            "{{vex}} vpdpwssd {acc}, {a}, {b}",
            acc = inout(ymm_reg) acc,
            a = in(ymm_reg) a,
            b = in(ymm_reg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// Scores the first 64-weight pair of a block on the Pack path.
///
/// The accumulator starts at zero, so this uses `vpmaddwd` and skips a
/// zeroing `vpxor`.
///
/// Args:
///     w0: First 32 unsigned weight codes.
///     q0: Matching 32 signed Q8 activations.
///     w1: Second 32 unsigned weight codes.
///     q1: Matching 32 signed Q8 activations.
///     sc: Packed i16 scales for the pair.
///
/// Returns:
///     Eight i32 lanes of `scale * sum(weight * activation)`.
///
/// Safety:
///     The CPU must support AVX2 and AVX-VNNI. Each `vpdpbusd` lane must fit
///     in i16 so `vpackssdw` does not saturate.
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn pack_maddwd(w0: __m256i, q0: __m256i, w1: __m256i, q1: __m256i, sc: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    let d0 = _mm256_dpbusd_avx_epi32(zero, w0, q0);
    let d1 = _mm256_dpbusd_avx_epi32(zero, w1, q1);
    let p16 = _mm256_packs_epi32(d0, d1);
    _mm256_madd_epi16(p16, sc)
}

/// Accumulates a later 64-weight pair on the Pack path.
///
/// Args:
///     sumi: Running i32 accumulator from earlier pairs.
///     w0: First 32 unsigned weight codes.
///     q0: Matching 32 signed Q8 activations.
///     w1: Second 32 unsigned weight codes.
///     q1: Matching 32 signed Q8 activations.
///     sc: Packed i16 scales for the pair.
///
/// Returns:
///     `sumi` plus the scaled pair contribution.
///
/// Safety:
///     The CPU must support AVX2 and AVX-VNNI. Each `vpdpbusd` lane must fit
///     in i16 so `vpackssdw` does not saturate.
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn pack_dpwssd(sumi: __m256i, w0: __m256i, q0: __m256i, w1: __m256i, q1: __m256i, sc: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    let d0 = _mm256_dpbusd_avx_epi32(zero, w0, q0);
    let d1 = _mm256_dpbusd_avx_epi32(zero, w1, q1);
    let p16 = _mm256_packs_epi32(d0, d1);
    unsafe { dpwssd_fused(sumi, p16, sc) }
}

/// Broadcasts eight packed Q4_K/Q5_K scale bytes into a YMM.
///
/// Args:
///     sc: Packed scales, each byte in `0..=63`.
///
/// Returns:
///     `[s0..s7]` repeated in all four 64-bit lanes (`vmovq` + `vpbroadcastq`).
///     Feed the result to [`q4k_scale_shuf`].
///
/// Safety:
///     The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q4k_scale_vec(sc: u64) -> __m256i {
    _mm256_broadcastq_epi64(_mm_cvtsi64_si128(sc as i64))
}

/// Expands Q4_K/Q5_K scale pair `J` with one memory-folded `vpshufb`.
///
/// Args:
///     sc256: Broadcast scales from [`q4k_scale_vec`].
///
/// Returns:
///     i16 lanes `[s_{2J} x4, s_{2J+1} x4]` ready for `vpmaddwd` / `vpdpwssd`.
///
/// Safety:
///     `J` must be in `0..4`. The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q4k_scale_shuf<const J: usize>(sc256: __m256i) -> __m256i {
    unsafe { _mm256_shuffle_epi8(sc256, _mm256_loadu_si256(Q4K_SCALE_MASKS[J].as_ptr() as *const __m256i)) }
}

/// Expands Q6_K scales `s0..s3` with one memory-folded `vpshufb`.
///
/// Args:
///     sn: Eight i16 scales duplicated across both 128-bit lanes.
///
/// Returns:
///     Packed i16 scale vector for the first 64-weight half.
///
/// Safety:
///     The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q6k_scale_shuf_p0(sn: __m256i) -> __m256i {
    unsafe { _mm256_shuffle_epi8(sn, _mm256_loadu_si256(Q6K_SCALE_MASK_P0.as_ptr() as *const __m256i)) }
}

/// Expands Q6_K scales `s4..s7` with one memory-folded `vpshufb`.
///
/// Args:
///     sn: Eight i16 scales duplicated across both 128-bit lanes.
///
/// Returns:
///     Packed i16 scale vector for the second 64-weight half.
///
/// Safety:
///     The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q6k_scale_shuf_p1(sn: __m256i) -> __m256i {
    unsafe { _mm256_shuffle_epi8(sn, _mm256_loadu_si256(Q6K_SCALE_MASK_P1.as_ptr() as *const __m256i)) }
}

/// Builds one Q4_K/Q5_K scale pair from packed `sc`.
///
/// Test-only. Production 1-row Pack kernels prefer [`q4k_scale_vec`] +
/// [`q4k_scale_shuf`].
///
/// Args:
///     sc: Packed Q4_K/Q5_K scales.
///     j: Pair index in `0..4`.
///
/// Returns:
///     Broadcast i16 scales for pair `j`.
///
/// Safety:
///     `j` must be in `0..4`. The CPU must support AVX2.
#[cfg(test)]
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q4k_scale_pair_u64(sc: u64, j: usize) -> __m256i {
    let pair = ((sc >> (16 * j)) & 0xFFFF) as i32;
    let sc16 = _mm_cvtepu8_epi16(_mm_cvtsi32_si128(pair));
    let dup = _mm_unpacklo_epi16(sc16, sc16);
    _mm256_broadcastsi128_si256(_mm_shuffle_epi32::<0x50>(dup))
}

/// Extracts Q6_K high-bit crumb `K` already placed in bits 5..4.
///
/// Args:
///     qh: 32-byte Q6_K high-bit plane.
///     m30: Broadcast `0x30` mask.
///
/// Returns:
///     High bits in positions `5..4`, ready to OR with the low 4-bit codes.
///
/// Safety:
///     `K` must be in `0..4`. The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q6k_hi_bits<const K: i32>(qh: __m256i, m30: __m256i) -> __m256i {
    let shifted = match K {
        0 => _mm256_slli_epi16(qh, 4),
        1 => _mm256_slli_epi16(qh, 2),
        2 => qh,
        _ => _mm256_srli_epi16(qh, 2),
    };
    _mm256_and_si256(shifted, m30)
}

/// Unpacks the eight `(scale, min)` pairs of a Q4_K or Q5_K block.
///
/// Args:
///     p: Pointer to the 12 packed scale/min bytes at offset 4 of the block.
///
/// Returns:
///     `(sc, mn)` with eight 8-bit scales and eight 8-bit mins.
///
/// Safety:
///     `p` must address 12 readable bytes.
#[inline(always)]
unsafe fn unpack_k4_sm_ptr(p: *const u8) -> (u64, u64) {
    unsafe {
        let u0 = (p as *const u32).read_unaligned();
        let u1 = (p.add(4) as *const u32).read_unaligned();
        let u2 = (p.add(8) as *const u32).read_unaligned();
        const M6: u32 = 0x3F3F_3F3F;
        const M4: u32 = 0x0F0F_0F0F;
        const M2: u32 = 0x0303_0303;
        let sc = (u0 & M6) as u64 | (((u2 & M4) | ((u0 >> 2) & (M2 << 4))) as u64) << 32;
        let mn = (u1 & M6) as u64 | ((((u2 >> 4) & M4) | ((u1 >> 2) & (M2 << 4))) as u64) << 32;
        (sc, mn)
    }
}

/// Decodes one little-endian f16 at `p`.
///
/// Args:
///     p: Pointer to two little-endian f16 bytes.
///
/// Returns:
///     The value as f32.
///
/// Safety:
///     `p` must address two readable bytes.
#[inline(always)]
unsafe fn d16_ptr(p: *const u8) -> f32 {
    unsafe { f16::from_bits((p as *const u16).read_unaligned()).to_f32() }
}

/// Decodes the adjacent `(d, dmin)` f16 pair at the start of a Q4_K/Q5_K block.
///
/// Args:
///     p: Pointer to four bytes holding `d` then `dmin`.
///
/// Returns:
///     `(d, dmin)` as f32. Uses one `vcvtph2ps` when F16C is available.
///
/// Safety:
///     `p` must address four readable bytes. The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn d16_pair_ptr(p: *const u8) -> (f32, f32) {
    #[cfg(target_feature = "f16c")]
    unsafe {
        let u = (p as *const u32).read_unaligned() as i32;
        let f = _mm_cvtph_ps(_mm_cvtsi32_si128(u));
        let d = _mm_cvtss_f32(f);
        let dm = f32::from_bits(_mm_extract_ps::<1>(f) as u32);
        (d, dm)
    }
    #[cfg(not(target_feature = "f16c"))]
    unsafe {
        (d16_ptr(p), d16_ptr(p.add(2)))
    }
}

/// Computes the Q4_K/Q5_K min correction from a preloaded `bs` vector.
///
/// Args:
///     mn: Eight packed min bytes.
///     bs: Sixteen i16 group sums from the Q8_K block.
///
/// Returns:
///     `sum_j min[j] * (y.bs[2j] + y.bs[2j+1])`.
///
/// Safety:
///     The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn k4_min_dot_bs(mn: u64, bs: __m256i) -> i32 {
    let m8 = _mm_cvtsi64_si128(mn as i64);
    let dup = _mm_unpacklo_epi8(m8, m8);
    let m16 = _mm256_cvtepu8_epi16(dup);
    unsafe { hsum_i32(_mm256_madd_epi16(m16, bs)) }
}

/// Computes the Q4_K/Q5_K min correction for one Q8_K block.
///
/// Args:
///     mn: Eight packed min bytes.
///     y: Q8_K activation block whose `bs` field holds the group sums.
///
/// Returns:
///     The same integer as the AVX2 `k4_min_dot` helper.
///
/// Safety:
///     The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn k4_min_dot(mn: u64, y: &Q8K) -> i32 {
    unsafe {
        let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
        k4_min_dot_bs(mn, bs)
    }
}

/// Loads 32 Q8 activation bytes starting at index `i`.
///
/// Args:
///     y: Q8_K block.
///     i: Byte offset into `y.qs`; must be a multiple of 32 and `<= 224`.
///
/// Returns:
///     32 signed activation bytes.
///
/// Safety:
///     `i + 32 <= 256`. The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q8(y: &Q8K, i: usize) -> __m256i {
    unsafe { _mm256_loadu_si256(y.qs.as_ptr().add(i) as *const __m256i) }
}

/// Loads 32 unaligned bytes.
///
/// Args:
///     p: Source pointer.
///
/// Returns:
///     32 bytes as a YMM register.
///
/// Safety:
///     `p` must address 32 readable bytes. The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn loadu(p: *const u8) -> __m256i {
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// Horizontally sums eight i32 lanes.
///
/// Args:
///     v: Eight i32 values.
///
/// Returns:
///     The scalar sum.
///
/// Safety:
///     The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
    _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s)))
}

/// Horizontally sums eight f32 lanes.
///
/// Args:
///     v: Eight f32 values.
///
/// Returns:
///     The scalar sum.
///
/// Safety:
///     The CPU must support AVX2.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// Returns per-block Q5_K integer sums for tests.
///
/// Args:
///     row: Packed Q5_K bytes.
///     xq: Q8_K activation blocks.
///     variant: Scale path whose integer reduction is under test.
///
/// Returns:
///     One i32 integer sum per Q5_K block.
///
/// Safety:
///     The CPU must support AVX2, FMA, and AVX-VNNI.
#[cfg(test)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn q5k_block_isums(row: &[u8], xq: &[Q8K], variant: VnniVariant) -> Vec<i32> {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let nb = xq.len().min(row.len() / 176);
        let rp = row.as_ptr();
        let mut out = Vec::with_capacity(nb);
        for i in 0..nb {
            let b = rp.add(i * 176);
            let y = xq.get_unchecked(i);
            let (sc, _) = unpack_k4_sm_ptr(b.add(4));
            let mut qh_s = loadu(b.add(16));
            let mut sumi = _mm256_setzero_si256();
            for j in 0..4 {
                let bits = loadu(b.add(48 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                match variant {
                    VnniVariant::Pack => {
                        let scv = q4k_scale_pair_u64(sc, j);
                        sumi = if j == 0 {
                            pack_maddwd(w0, q8(y, 0), w1, q8(y, 32), scv)
                        } else {
                            pack_dpwssd(sumi, w0, q8(y, 64 * j), w1, q8(y, 64 * j + 32), scv)
                        };
                    }
                    VnniVariant::Dpwssd => {
                        let sv0 = _mm256_set1_epi16(s0 as i16);
                        let sv1 = _mm256_set1_epi16(s1 as i16);
                        sumi = if j == 0 {
                            dpwssd_fused(
                                _mm256_madd_epi16(_mm256_maddubs_epi16(w0, q8(y, 0)), sv0),
                                _mm256_maddubs_epi16(w1, q8(y, 32)),
                                sv1,
                            )
                        } else {
                            dpwssd_fused(
                                dpwssd_fused(sumi, _mm256_maddubs_epi16(w0, q8(y, 64 * j)), sv0),
                                _mm256_maddubs_epi16(w1, q8(y, 64 * j + 32)),
                                sv1,
                            )
                        };
                    }
                }
                if j < 3 {
                    qh_s = _mm256_srli_epi16(qh_s, 2);
                }
            }
            out.push(hsum_i32(sumi));
        }
        out
    }
}

/// Parity and microbench coverage for the AVX-VNNI K-quant kernels.
///
/// Run Pack with the default variant (or `STRATA_AVXVNNI_VARIANT=pack`) and
/// Dpwssd with `STRATA_AVXVNNI_VARIANT=dpwssd`. The ignored microbench is
/// `cargo test --release -- --ignored bench_avx_vnni_vs_avx2 --nocapture`.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use half::f16;

    type Dot1 = fn(&[u8], &[Q8K]) -> f32;
    type Dot4 = fn(&[u8], [&[Q8K]; 4]) -> [f32; 4];

    /// Reports whether the host CPU can run the AVX-VNNI kernels.
    ///
    /// Args:
    ///     None. Reads CPUID `avxvnni`.
    ///
    /// Returns:
    ///     `true` when the tests should run. Otherwise prints a skip message
    ///     and returns `false`.
    fn vnni_ready() -> bool {
        if is_x86_feature_detected!("avxvnni") {
            true
        } else {
            eprintln!("skipping AVX-VNNI kernel tests: CPU lacks avxvnni");
            false
        }
    }

    /// Draws one pseudo-random byte from a xorshift64 state.
    ///
    /// Args:
    ///     state: Mutable xorshift64 state; must be non-zero.
    ///
    /// Returns:
    ///     The next byte.
    fn rnd_u8(state: &mut u64) -> u8 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state as u8
    }

    /// Builds a Q8_K block from raw codes and a scale.
    ///
    /// Args:
    ///     qs: 256 signed activation bytes.
    ///     d: Block scale.
    ///
    /// Returns:
    ///     A Q8_K block whose `bs` field holds the 16 group sums of `qs`.
    fn q8k_from_qs(qs: [i8; 256], d: f32) -> Q8K {
        let bs = std::array::from_fn(|j| qs[j * 16..j * 16 + 16].iter().map(|&v| v as i16).sum());
        Q8K { qs, bs, d }
    }

    /// Builds `n` identical Q8_K blocks filled with one code.
    ///
    /// Args:
    ///     n: Number of blocks.
    ///     fill: Byte written to every `qs` lane.
    ///     d: Block scale.
    ///
    /// Returns:
    ///     `n` Q8_K blocks.
    fn q8k_filled(n: usize, fill: i8, d: f32) -> Vec<Q8K> {
        (0..n).map(|_| q8k_from_qs([fill; 256], d)).collect()
    }

    /// Builds `n` random Q8_K blocks.
    ///
    /// Args:
    ///     n: Number of blocks.
    ///     seed: RNG seed; bit 0 is forced on so xorshift never sticks at 0.
    ///
    /// Returns:
    ///     `n` Q8_K blocks with random `qs` and a slowly rising scale.
    fn q8k_random(n: usize, seed: u64) -> Vec<Q8K> {
        let mut state = seed | 1;
        (0..n)
            .map(|i| {
                let mut qs = [0i8; 256];
                for q in &mut qs {
                    *q = rnd_u8(&mut state) as i8;
                }
                q8k_from_qs(qs, 0.02 + (i as f32) * 0.001)
            })
            .collect()
    }

    /// Builds one packed K-quant row with random payload and fixed scales.
    ///
    /// Args:
    ///     ty: Q4_K, Q5_K, or Q6_K.
    ///     nb: Number of blocks in the row.
    ///     seed: RNG seed for the payload bytes.
    ///     scale_mode: Passed through to [`fix_row_scales`].
    ///
    /// Returns:
    ///     `nb * ty.block_bytes()` packed bytes.
    fn packed_row(ty: GgmlType, nb: usize, seed: u64, scale_mode: u8) -> Vec<u8> {
        let bb = ty.block_bytes();
        let mut state = seed | 1;
        let mut row: Vec<u8> = (0..nb * bb).map(|_| rnd_u8(&mut state)).collect();
        fix_row_scales(ty, &mut row, scale_mode);
        row
    }

    /// Rewrites the scale fields of a packed K-quant row so tests stay finite.
    ///
    /// Args:
    ///     ty: Q4_K, Q5_K, or Q6_K.
    ///     row: Packed row bytes; length must be a multiple of the block size.
    ///     scale_mode: `0` keeps random scales with a modest f16 `d`; `1` zeros
    ///         the integer scales; `2` uses negative `d`/`dmin` (Q4_K/Q5_K) or
    ///         negative Q6_K scales.
    ///
    /// Returns:
    ///     Mutates `row` in place.
    fn fix_row_scales(ty: GgmlType, row: &mut [u8], scale_mode: u8) {
        let bb = ty.block_bytes();
        for (bi, b) in row.chunks_exact_mut(bb).enumerate() {
            match ty {
                GgmlType::Q4K | GgmlType::Q5K => {
                    let d = if scale_mode == 2 { -0.015 } else { 0.01 + (bi as f32) * 0.0003 };
                    let dm = if scale_mode == 2 { -0.007 } else { 0.004 };
                    b[0..2].copy_from_slice(&f16::from_f32(d).to_le_bytes());
                    b[2..4].copy_from_slice(&f16::from_f32(dm).to_le_bytes());
                    if scale_mode == 1 {
                        b[4..16].fill(0);
                    }
                }
                GgmlType::Q6K => {
                    b[208..210].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                    if scale_mode == 1 {
                        b[192..208].fill(0);
                    } else if scale_mode == 2 {
                        for (j, s) in b[192..208].iter_mut().enumerate() {
                            *s = (-((j as i8) + 1)) as u8;
                        }
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    /// Builds a packed row whose codes are all `0xFF` (maximum magnitude).
    ///
    /// Args:
    ///     ty: Q4_K, Q5_K, or Q6_K.
    ///     nb: Number of blocks.
    ///     q6_scale: Q6_K integer scale byte (`127` or `0x80`); ignored otherwise.
    ///
    /// Returns:
    ///     A packed row used to check i16 saturation of `vpackssdw`.
    fn packed_row_max(ty: GgmlType, nb: usize, q6_scale: u8) -> Vec<u8> {
        let bb = ty.block_bytes();
        let mut row = vec![0xFFu8; nb * bb];
        for b in row.chunks_exact_mut(bb) {
            match ty {
                GgmlType::Q4K | GgmlType::Q5K => {
                    b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                    b[2..4].copy_from_slice(&f16::from_f32(0.004).to_le_bytes());
                }
                GgmlType::Q6K => {
                    b[192..208].fill(q6_scale);
                    b[208..210].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                }
                _ => unreachable!(),
            }
        }
        row
    }

    /// Asserts bit-exact agreement with AVX2 and closeness to the scalar dot.
    ///
    /// Args:
    ///     tag: Failure label.
    ///     got: VNNI result.
    ///     avx2: Matching AVX2 kernel result.
    ///     scalar: Scalar reference.
    fn assert_parity(tag: &str, got: f32, avx2: f32, scalar: f32) {
        assert_eq!(got.to_bits(), avx2.to_bits(), "{tag}: vnni {got} vs avx2 {avx2}");
        let tol = 1e-4 * scalar.abs().max(1.0);
        assert!((got - scalar).abs() <= tol, "{tag}: vnni {got} vs scalar {scalar}");
    }

    /// Asserts Q5_K Pack closeness when f32 rounding order differs from AVX2.
    ///
    /// Args:
    ///     tag: Failure label.
    ///     got: Pack-path result.
    ///     avx2: AVX2 result.
    ///     scalar: Scalar reference.
    fn assert_q5_pack_close(tag: &str, got: f32, avx2: f32, scalar: f32) {
        let close = |a: f32, b: f32| {
            let abs = (a - b).abs();
            abs <= 1e-5 || abs <= 1e-4 * b.abs().max(a.abs())
        };
        assert!(close(got, avx2), "{tag}: pack {got} vs avx2 {avx2}");
        assert!(close(got, scalar), "{tag}: pack {got} vs scalar {scalar}");
    }

    /// Scores one row with an explicit scale path, bypassing the process cache.
    ///
    /// Args:
    ///     ty: Q4_K, Q5_K, or Q6_K.
    ///     row: Packed weight row.
    ///     xq: Q8_K activation.
    ///     variant: Pack or Dpwssd.
    ///
    /// Returns:
    ///     Unscaled dot product.
    ///
    /// Safety:
    ///     The CPU must support AVX2, FMA, and AVX-VNNI.
    unsafe fn dot_variant(ty: GgmlType, row: &[u8], xq: &[Q8K], variant: VnniVariant) -> f32 {
        unsafe {
            match (ty, variant) {
                (GgmlType::Q4K, VnniVariant::Pack) => dot_q4k_1_pack(row, xq),
                (GgmlType::Q4K, VnniVariant::Dpwssd) => dot_q4k_1_dpwssd(row, xq),
                (GgmlType::Q5K, VnniVariant::Pack) => dot_q5k_1_pack(row, xq),
                (GgmlType::Q5K, VnniVariant::Dpwssd) => dot_q5k_1_dpwssd(row, xq),
                (GgmlType::Q6K, VnniVariant::Pack) => dot_q6k_1_pack(row, xq),
                (GgmlType::Q6K, VnniVariant::Dpwssd) => dot_q6k_1_dpwssd(row, xq),
                _ => unreachable!(),
            }
        }
    }

    /// Scores one row against four activations with an explicit scale path.
    ///
    /// Args:
    ///     ty: Q4_K, Q5_K, or Q6_K.
    ///     row: Packed weight row.
    ///     xq: Four Q8_K activation streams.
    ///     variant: Pack or Dpwssd.
    ///
    /// Returns:
    ///     Four unscaled dots.
    ///
    /// Safety:
    ///     The CPU must support AVX2, FMA, and AVX-VNNI.
    unsafe fn dot4_variant(ty: GgmlType, row: &[u8], xq: [&[Q8K]; 4], variant: VnniVariant) -> [f32; 4] {
        unsafe {
            match (ty, variant) {
                (GgmlType::Q4K, VnniVariant::Pack) => dot_q4k_n_pack::<4>(row, xq),
                (GgmlType::Q4K, VnniVariant::Dpwssd) => dot_q4k_n_dpwssd::<4>(row, xq),
                (GgmlType::Q5K, VnniVariant::Pack) => dot_q5k_n_pack::<4>(row, xq),
                (GgmlType::Q5K, VnniVariant::Dpwssd) => dot_q5k_n_dpwssd::<4>(row, xq),
                (GgmlType::Q6K, VnniVariant::Pack) => dot_q6k_n_pack::<4>(row, xq),
                (GgmlType::Q6K, VnniVariant::Dpwssd) => dot_q6k_n_dpwssd::<4>(row, xq),
                _ => unreachable!(),
            }
        }
    }
   /// Scores a row span with an explicit scale path.
    ///
    /// Args:
    ///     ty: Q4_K, Q5_K, or Q6_K.
    ///     w: Packed rows.
    ///     rb: Bytes per row.
    ///     xq: Shared Q8_K activation.
    ///     scale: Tensor scale.
    ///     out: Destination slice.
    ///     variant: Pack or Dpwssd.
    ///
    /// Returns:
    ///     Writes scaled dots into `out`.
    ///
    /// Safety:
    ///     The CPU must support AVX2, FMA, and AVX-VNNI.
    unsafe fn dot_span_variant(ty: GgmlType, w: &[u8], rb: usize, xq: &[Q8K], scale: f32, out: &mut [f32], variant: VnniVariant) {
        unsafe {
            match (ty, variant) {
                (GgmlType::Q4K, VnniVariant::Pack) => dot_span_q4k_pack(w, rb, xq, scale, out),
                (GgmlType::Q4K, VnniVariant::Dpwssd) => dot_span_q4k_dpwssd(w, rb, xq, scale, out),
                (GgmlType::Q5K, VnniVariant::Pack) => dot_span_q5k_pack(w, rb, xq, scale, out),
                (GgmlType::Q5K, VnniVariant::Dpwssd) => dot_span_q5k_dpwssd(w, rb, xq, scale, out),
                (GgmlType::Q6K, VnniVariant::Pack) => dot_span_q6k_pack(w, rb, xq, scale, out),
                (GgmlType::Q6K, VnniVariant::Dpwssd) => dot_span_q6k_dpwssd(w, rb, xq, scale, out),
                _ => unreachable!(),
            }
        }
    }

    /// Checks one VNNI result against AVX2 and scalar, using the Q5_K Pack tolerance when needed.
    ///
    /// Args:
    ///     tag: Failure label.
    ///     ty: Weight type under test.
    ///     variant: Scale path under test.
    ///     got: VNNI result.
    ///     avx2: AVX2 result.
    ///     scalar: Scalar reference.
    fn check_dot(tag: &str, ty: GgmlType, variant: VnniVariant, got: f32, avx2: f32, scalar: f32) {
        if ty == GgmlType::Q5K && variant == VnniVariant::Pack {
            assert_q5_pack_close(tag, got, avx2, scalar);
        } else {
            assert_parity(tag, got, avx2, scalar);
        }
    }

    /// Checks 1-row and 4-activation VNNI kernels against AVX2 and scalar.
    ///
    /// Covers Q4_K/Q5_K/Q6_K, several block counts, three scale modes, and
    /// random plus saturated Q8 streams. Uses the process [`VnniVariant`].
    #[test]
    fn avx_vnni_kquant_matches_avx2_and_scalar() {
        if !vnni_ready() {
            return;
        }
        let variant = vnni_variant();
        let cases: &[(GgmlType, Dot1, Dot1, Dot1, Dot4, Dot4)] = &[
            (
                GgmlType::Q4K,
                dot_q4k,
                super::super::avx2::dot_q4k,
                super::super::dot_q4k,
                dot4_q4k,
                super::super::avx2::dot4_q4k,
            ),
            (
                GgmlType::Q5K,
                dot_q5k,
                super::super::avx2::dot_q5k,
                super::super::dot_q5k,
                dot4_q5k,
                super::super::avx2::dot4_q5k,
            ),
            (
                GgmlType::Q6K,
                dot_q6k,
                super::super::avx2::dot_q6k,
                super::super::dot_q6k,
                dot4_q6k,
                super::super::avx2::dot4_q6k,
            ),
        ];
        for &(ty, vnni, avx2, scalar, vnni4, avx24) in cases {
            for &nb in &[1usize, 4, 16, 32] {
                for scale_mode in 0u8..3 {
                    let row = packed_row(ty, nb, 0x9E37_79B9_7F4A_7C15 ^ (nb as u64) ^ ((ty as u64) << 8) ^ scale_mode as u64, scale_mode);
                    let streams = [
                        q8k_random(nb, 0xA5A5_0001 ^ nb as u64),
                        q8k_filled(nb, 127, 0.03),
                        q8k_filled(nb, -128, 0.03),
                        q8k_filled(nb, 0, 0.0),
                    ];
                    for (si, xq) in streams.iter().enumerate() {
                        let tag = format!("{ty:?} nb={nb} mode={scale_mode} stream={si}");
                        check_dot(&tag, ty, variant, vnni(&row, xq), avx2(&row, xq), scalar(&row, xq));
                    }
                    let refs = [&streams[0][..], &streams[1][..], &streams[2][..], &streams[3][..]];
                    let got4 = vnni4(&row, refs);
                    let want4 = avx24(&row, refs);
                    for k in 0..4 {
                        let tag = format!("{ty:?} dot4 nb={nb} mode={scale_mode} k={k}");
                        check_dot(&tag, ty, variant, got4[k], want4[k], scalar(&row, refs[k]));
                        assert_eq!(got4[k].to_bits(), vnni(&row, refs[k]).to_bits(), "{tag} vs vnni1");
                    }
                }
            }
        }
    }

    /// Checks that span kernels match the matching single-row kernel times `scale`.
    ///
    /// Runs both Pack and Dpwssd for even and odd row counts, including 1, 3,
    /// 5, 16, and 17 rows, so a leftover last row cannot be skipped.
    #[test]
    fn avx_vnni_span_matches_single_row_even_and_odd() {
        if !vnni_ready() {
            return;
        }
        let scale = 1.375f32;
        for &variant in &[VnniVariant::Pack, VnniVariant::Dpwssd] {
            for &ty in &[GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
                for &nb in &[2usize, 8] {
                    let rb = nb * ty.block_bytes();
                    let xq = q8k_random(nb, 0x51A1 ^ nb as u64 ^ (ty as u64));
                    for &nrows in &[1usize, 2, 3, 5, 16, 17] {
                        let mut w = Vec::with_capacity(nrows * rb);
                        for r in 0..nrows {
                            w.extend_from_slice(&packed_row(ty, nb, 0x7777 ^ (r as u64) ^ ((ty as u64) << 10), (r % 3) as u8));
                        }
                        let mut got = vec![0f32; nrows];
                        unsafe { dot_span_variant(ty, &w, rb, &xq, scale, &mut got, variant) };
                        for r in 0..nrows {
                            let want = unsafe { dot_variant(ty, &w[r * rb..(r + 1) * rb], &xq, variant) } * scale;
                            assert_eq!(
                                got[r].to_bits(),
                                want.to_bits(),
                                "{variant:?} {ty:?} nb={nb} nrows={nrows} r={r}: span {} vs single {}",
                                got[r],
                                want
                            );
                        }
                    }
                }
            }
        }
    }

    /// Checks maximum-magnitude codes against AVX2 so `vpackssdw` does not saturate.
    ///
    /// Q6_K also covers signed scale bytes `127` and `0x80` with Q8 fills
    /// `127` and `-128`.
    #[test]
    fn avx_vnni_kquant_max_magnitude_matches_avx2() {
        if !vnni_ready() {
            return;
        }
        let variant = vnni_variant();
        let cases: &[(GgmlType, Dot1, Dot1, Dot1)] = &[
            (GgmlType::Q4K, dot_q4k, super::super::avx2::dot_q4k, super::super::dot_q4k),
            (GgmlType::Q5K, dot_q5k, super::super::avx2::dot_q5k, super::super::dot_q5k),
            (GgmlType::Q6K, dot_q6k, super::super::avx2::dot_q6k, super::super::dot_q6k),
        ];
        for &(ty, vnni, avx2, scalar) in cases {
            let q6_scales: &[u8] = if ty == GgmlType::Q6K { &[127, 0x80] } else { &[0] };
            for &q6_scale in q6_scales {
                let row = packed_row_max(ty, 4, q6_scale);
                for &fill in &[127i8, -128] {
                    let xq = q8k_filled(4, fill, 0.03);
                    let tag = format!("{ty:?} max q6_scale={q6_scale} fill={fill}");
                    check_dot(&tag, ty, variant, vnni(&row, &xq), avx2(&row, &xq), scalar(&row, &xq));
                }
            }
        }
    }

    /// Checks both Pack and Dpwssd against AVX2 regardless of the process cache.
    ///
    /// Also asserts that Q5_K Pack and Dpwssd produce the same per-block
    /// integer sums, so any f32 difference is rounding order only.
    #[test]
    fn avx_vnni_kquant_pack_and_dpwssd_match_avx2() {
        if !vnni_ready() {
            return;
        }
        let variants = [VnniVariant::Pack, VnniVariant::Dpwssd];
        for &variant in &variants {
            for &ty in &[GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
                let avx2: Dot1 = match ty {
                    GgmlType::Q4K => super::super::avx2::dot_q4k,
                    GgmlType::Q5K => super::super::avx2::dot_q5k,
                    GgmlType::Q6K => super::super::avx2::dot_q6k,
                    _ => unreachable!(),
                };
                let scalar: Dot1 = match ty {
                    GgmlType::Q4K => super::super::dot_q4k,
                    GgmlType::Q5K => super::super::dot_q5k,
                    GgmlType::Q6K => super::super::dot_q6k,
                    _ => unreachable!(),
                };
                for scale_mode in 0u8..3 {
                    let row = packed_row(ty, 4, 0xC0FFEE ^ (ty as u64) ^ scale_mode as u64, scale_mode);
                    let streams = [
                        q8k_random(4, 0xBEEF ^ scale_mode as u64),
                        q8k_filled(4, 127, 0.03),
                        q8k_filled(4, -128, 0.03),
                        q8k_filled(4, 0, 0.0),
                    ];
                    for (si, xq) in streams.iter().enumerate() {
                        let got = unsafe { dot_variant(ty, &row, xq, variant) };
                        let tag = format!("{variant:?} {ty:?} mode={scale_mode} stream={si}");
                        check_dot(&tag, ty, variant, got, avx2(&row, xq), scalar(&row, xq));
                        if ty == GgmlType::Q5K {
                            let pack_i = unsafe { q5k_block_isums(&row, xq, VnniVariant::Pack) };
                            let dpw_i = unsafe { q5k_block_isums(&row, xq, VnniVariant::Dpwssd) };
                            assert_eq!(pack_i, dpw_i, "{tag} Q5_K integer block sums");
                        }
                    }
                    let refs = [&streams[0][..], &streams[1][..], &streams[2][..], &streams[3][..]];
                    let got4 = unsafe { dot4_variant(ty, &row, refs, variant) };
                    for k in 0..4 {
                        let tag = format!("{variant:?} {ty:?} dot4 mode={scale_mode} k={k}");
                        let one = unsafe { dot_variant(ty, &row, refs[k], variant) };
                        check_dot(&tag, ty, variant, got4[k], avx2(&row, refs[k]), scalar(&row, refs[k]));
                        assert_eq!(got4[k].to_bits(), one.to_bits(), "{tag} vs vnni1");
                    }
                }
                if ty == GgmlType::Q6K {
                    for &q6_scale in &[127u8, 0x80] {
                        let row = packed_row_max(ty, 4, q6_scale);
                        for &fill in &[127i8, -128] {
                            let xq = q8k_filled(4, fill, 0.03);
                            let got = unsafe { dot_variant(ty, &row, &xq, variant) };
                            let tag = format!("{variant:?} Q6K max scale={q6_scale} fill={fill}");
                            check_dot(&tag, ty, variant, got, avx2(&row, &xq), scalar(&row, &xq));
                        }
                    }
                }
                if ty == GgmlType::Q5K {
                    let row = packed_row_max(ty, 4, 0);
                    for &fill in &[127i8, -128] {
                        let xq = q8k_filled(4, fill, 0.03);
                        let pack_i = unsafe { q5k_block_isums(&row, &xq, VnniVariant::Pack) };
                        let dpw_i = unsafe { q5k_block_isums(&row, &xq, VnniVariant::Dpwssd) };
                        assert_eq!(pack_i, dpw_i, "{variant:?} Q5K max fill={fill} integer block sums");
                    }
                }
            }
        }
    }

    /// Returns the median of `xs` after sorting it in place.
    ///
    /// Args:
    ///     xs: Non-empty sample of timings.
    ///
    /// Returns:
    ///     The middle element of the sorted slice.
    fn median(xs: &mut [f64]) -> f64 {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        xs[xs.len() / 2]
    }

    /// Returns the thread counts for the ignored microbench.
    ///
    /// Args:
    ///     None. Reads `STRATA_BENCH_THREADS` as a comma-separated list.
    ///
    /// Returns:
    ///     Parsed positive thread counts, or `[1, 8]` when the variable is
    ///     unset or empty.
    fn bench_thread_counts() -> Vec<usize> {
        match std::env::var("STRATA_BENCH_THREADS") {
            Ok(s) if !s.is_empty() => {
                let mut out: Vec<usize> = s.split(',').filter_map(|p| p.trim().parse().ok()).filter(|&n| n > 0).collect();
                if out.is_empty() {
                    out = vec![1, 8];
                }
                out
            }
            _ => vec![1, 8],
        }
    }

    /// Builds a random packed weight matrix larger than L3.
    ///
    /// Args:
    ///     ty: Q4_K, Q5_K, or Q6_K.
    ///     rb: Bytes per row.
    ///     rows: Number of rows.
    ///     seed: RNG seed.
    ///
    /// Returns:
    ///     `rows * rb` packed bytes with finite scales.
    fn cold_weight_buffer(ty: GgmlType, rb: usize, rows: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut buf = vec![0u8; rows * rb];
        for b in &mut buf {
            *b = rnd_u8(&mut state);
        }
        fix_row_scales(ty, &mut buf, 0);
        buf
    }

    /// Times VNNI 1-row, span, and 4-activation kernels against AVX2 on a cold working set.
    ///
    /// Ignored by default. Prints median ns/row, GB/s, and speedup. Working
    /// sets exceed 256 MB so the numbers reflect DRAM, matching decode.
    #[test]
    #[ignore]
    fn bench_avx_vnni_vs_avx2() {
        if !vnni_ready() {
            return;
        }
        const TARGET_BYTES: usize = 288 * 1024 * 1024;
        const REPS: usize = 7;
        let variant = vnni_variant();
        let threads = bench_thread_counts();
        eprintln!("STRATA_AVXVNNI_VARIANT path = {variant:?}; threads = {threads:?}; working set target = {TARGET_BYTES} bytes");

        let shapes: &[(GgmlType, usize)] = &[
            (GgmlType::Q4K, 2048),
            (GgmlType::Q5K, 512),
            (GgmlType::Q6K, 512),
            (GgmlType::Q4K, 4096),
            (GgmlType::Q5K, 2048),
        ];

        for &(ty, cols) in shapes {
            let nb = cols / 256;
            let rb = ty.block_bytes() * nb;
            let rows = TARGET_BYTES.div_ceil(rb).max(8);
            let weight_bytes = rows * rb;
            assert!(weight_bytes > 256 * 1024 * 1024, "working set {weight_bytes} must exceed 256 MB");
            let weights = cold_weight_buffer(ty, rb, rows, 0xC0FFEE ^ cols as u64 ^ (ty as u64));
            let x1 = q8k_random(nb, 0x1111);
            let x4 = [q8k_random(nb, 0x2001), q8k_random(nb, 0x2002), q8k_random(nb, 0x2003), q8k_random(nb, 0x2004)];
            let x4s = [&x4[0][..], &x4[1][..], &x4[2][..], &x4[3][..]];
            let vnni1 = select_dot(ty).unwrap();
            let vnni4 = select_dot4(ty).unwrap();
            let vnni_span = select_span_dot(ty, vnni1).unwrap();
            let (avx21, avx24): (Dot1, Dot4) = match ty {
                GgmlType::Q4K => (super::super::avx2::dot_q4k, super::super::avx2::dot4_q4k),
                GgmlType::Q5K => (super::super::avx2::dot_q5k, super::super::avx2::dot4_q5k),
                GgmlType::Q6K => (super::super::avx2::dot_q6k, super::super::avx2::dot4_q6k),
                _ => unreachable!(),
            };

            fn row_at(buf: &[u8], r: usize, rb: usize) -> &[u8] {
                &buf[r * rb..(r + 1) * rb]
            }

            let time_1row = |nthreads: usize, f: Dot1, start: usize| -> f64 {
                let t0 = std::time::Instant::now();
                let sink = std::sync::atomic::AtomicU32::new(0);
                std::thread::scope(|scope| {
                    let chunk = rows.div_ceil(nthreads);
                    for t in 0..nthreads {
                        let weights = &weights;
                        let x1 = &x1;
                        let sink = &sink;
                        scope.spawn(move || {
                            let mut local = 0f32;
                            let begin = t * chunk;
                            let end = (begin + chunk).min(rows);
                            for k in begin..end {
                                let r = (start + k) % rows;
                                local += f(std::hint::black_box(row_at(weights, r, rb)), std::hint::black_box(x1));
                            }
                            sink.fetch_add(local.to_bits(), std::sync::atomic::Ordering::Relaxed);
                        });
                    }
                });
                std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
                t0.elapsed().as_secs_f64() * 1e9 / rows as f64
            };

            let time_span_vnni = |nthreads: usize, start: usize| -> f64 {
                let t0 = std::time::Instant::now();
                let sink = std::sync::atomic::AtomicU32::new(0);
                std::thread::scope(|scope| {
                    let chunk = rows.div_ceil(nthreads);
                    for t in 0..nthreads {
                        let weights = &weights;
                        let x1 = &x1;
                        let sink = &sink;
                        scope.spawn(move || {
                            let mut buf = [0f32; 128];
                            let mut local = 0f32;
                            let begin = t * chunk;
                            let end = (begin + chunk).min(rows);
                            let mut k = begin;
                            while k < end {
                                let r0 = (start + k) % rows;
                                let lim = (end - k).min(rows - r0).min(128);
                                vnni_span(&weights[r0 * rb..(r0 + lim) * rb], rb, x1, 1.0, &mut buf[..lim]);
                                local += buf[0] + buf[lim - 1];
                                k += lim;
                            }
                            sink.fetch_add(local.to_bits(), std::sync::atomic::Ordering::Relaxed);
                        });
                    }
                });
                std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
                t0.elapsed().as_secs_f64() * 1e9 / rows as f64
            };

            let time_4act = |nthreads: usize, f: Dot4, start: usize| -> f64 {
                let t0 = std::time::Instant::now();
                let sink = std::sync::atomic::AtomicU32::new(0);
                std::thread::scope(|scope| {
                    let chunk = rows.div_ceil(nthreads);
                    for t in 0..nthreads {
                        let weights = &weights;
                        let sink = &sink;
                        scope.spawn(move || {
                            let mut local = 0f32;
                            let begin = t * chunk;
                            let end = (begin + chunk).min(rows);
                            for k in begin..end {
                                let r = (start + k) % rows;
                                let v = f(std::hint::black_box(row_at(weights, r, rb)), std::hint::black_box(x4s));
                                local += v[0] + v[1] + v[2] + v[3];
                            }
                            sink.fetch_add(local.to_bits(), std::sync::atomic::Ordering::Relaxed);
                        });
                    }
                });
                std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
                t0.elapsed().as_secs_f64() * 1e9 / rows as f64
            };

            let report = |label: &str, nthreads: usize, mut vnni_ns: Vec<f64>, mut avx2_ns: Vec<f64>, bytes_per_row: f64| {
                let vnni_med = median(&mut vnni_ns);
                let avx2_med = median(&mut avx2_ns);
                let vnni_min = vnni_ns.iter().copied().fold(f64::INFINITY, f64::min);
                let vnni_max = vnni_ns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let avx2_min = avx2_ns.iter().copied().fold(f64::INFINITY, f64::min);
                let avx2_max = avx2_ns.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let vnni_gbs = bytes_per_row / vnni_med;
                let avx2_gbs = bytes_per_row / avx2_med;
                eprintln!(
                    "{label} {ty:?} cols={cols} {nthreads}T rows={rows} bytes={weight_bytes}: vnni {vnni_med:.1} ns/row ({vnni_gbs:.2} GB/s, {vnni_min:.1}-{vnni_max:.1})  avx2 {avx2_med:.1} ns/row ({avx2_gbs:.2} GB/s, {avx2_min:.1}-{avx2_max:.1})  speedup {:.3}x",
                    avx2_med / vnni_med
                );
            };

            let act_bytes = (nb * std::mem::size_of::<Q8K>()) as f64;
            let bytes_1 = rb as f64 + act_bytes;
            let bytes_4act = rb as f64 + 4.0 * act_bytes;

            for &nthreads in &threads {
                let _ = time_1row(nthreads, vnni1, 0);
                let _ = time_1row(nthreads, avx21, rows / 3);
                let _ = time_span_vnni(nthreads, rows / 5);
                let _ = time_4act(nthreads, vnni4, rows / 11);
                let _ = time_4act(nthreads, avx24, rows / 13);

                let mut vnni_1 = Vec::with_capacity(REPS);
                let mut avx2_1 = Vec::with_capacity(REPS);
                let mut vnni_sp = Vec::with_capacity(REPS);
                let mut vnni_4 = Vec::with_capacity(REPS);
                let mut avx2_4 = Vec::with_capacity(REPS);
                for rep in 0..REPS {
                    let start = (rep * (rows / REPS + 17)) % rows;
                    if rep % 2 == 0 {
                        vnni_1.push(time_1row(nthreads, vnni1, start));
                        avx2_1.push(time_1row(nthreads, avx21, start + 1));
                        vnni_sp.push(time_span_vnni(nthreads, start + 2));
                        vnni_4.push(time_4act(nthreads, vnni4, start + 4));
                        avx2_4.push(time_4act(nthreads, avx24, start + 5));
                    } else {
                        avx2_1.push(time_1row(nthreads, avx21, start));
                        vnni_1.push(time_1row(nthreads, vnni1, start + 1));
                        vnni_sp.push(time_span_vnni(nthreads, start + 2));
                        avx2_4.push(time_4act(nthreads, avx24, start + 4));
                        vnni_4.push(time_4act(nthreads, vnni4, start + 5));
                    }
                }
                report("dot     ", nthreads, vnni_1, avx2_1.clone(), bytes_1);
                report("span1r  ", nthreads, vnni_sp, avx2_1, bytes_1);
                report("dot4    ", nthreads, vnni_4, avx2_4, bytes_4act);
            }
        }
    }
}
