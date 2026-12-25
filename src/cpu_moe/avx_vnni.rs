//! AVX-VNNI (`vpdpbusd` / `vpdpwssd`, VEX) K-quant × Q8_K decode kernels.
//!
//! Intel Core 12th–14th gen, Core Ultra, Raptor Lake, and Arrow Lake expose
//! AVX-VNNI without AVX-512. CPUID leaf 7 subleaf 1 EAX bit 4 (Rust target
//! feature `avxvnni`) includes **both** `vpdpbusd` (`_mm256_dpbusd_avx_epi32`)
//! and `vpdpwssd` (`_mm256_dpwssd_avx_epi32`). That is base AVX-VNNI, not
//! AVX-VNNI-INT16.
//!
//! Q4_K codes are in `0..=15`, Q5_K in `0..=31`, and Q6_K in `0..=63`. Each
//! VNNI i32 lane is four unsigned×signed products, so:
//!
//! * Q4_K `|lane| <= 4 * 15 * 128 = 7,680 <= 32,767`
//! * Q5_K `|lane| <= 4 * 31 * 128 = 15,872 <= 32,767`
//! * Q6_K `|lane| <= 4 * 63 * 128 = 32,256 <= 32,767`
//!
//! Every lane therefore fits in a signed i16 with **zero saturation**, which
//! is the bound that lets `_mm256_packs_epi32` feed `vpdpwssd`.
//!
//! The default path is [`VnniVariant::Pack`]. For each pair of 32-weight
//! sub-blocks `(w0, q0, s0)` and `(w1, q1, s1)`:
//!
//! * `d0 = vpdpbusd(0, w0, q0)` and `d1 = vpdpbusd(0, w1, q1)` (Port 0/1)
//! * `p16 = vpackssdw(d0, d1)` (Port 5 shuffle; does not touch Port 0/1)
//! * `sumi = vpdpwssd(sumi, p16, scale_pair(s0, s1))` (Port 0/1)
//!
//! `vpdpwssd` fuses the scale multiply, the adjacent-pair add, and the
//! accumulate into one instruction, so the inner loop issues **zero**
//! `vpaddd`. Per 64 weights that is 3 Port 0/1 ops + 1 Port 5 op, versus
//! AVX2's 4 Port 0/1 ops + 2 `vpaddd`.
//!
//! Q4_K and Q6_K consume only `hsum_i32(sumi)`, so packed lane order is
//! irrelevant and the float bits match AVX2. Q5_K uses the same packed
//! integer pipeline and the same scalar reduction as Q4_K
//! (`sumf += d * y.d * hsum_i32(sumi) as f32 - dm * y.d * m as f32`).
//! AVX2 `dot_q5k` instead `fmadd`s the eight i32 lanes into a `__m256` and
//! horizontally sums at the end. The integer block sum is bit-exact; the
//! `f32` result differs only by rounding order and stays inside the scalar
//! tolerance (`1e-4` relative / `1e-5` absolute).
//!
//! [`VnniVariant::Dpwssd`] (`STRATA_AVXVNNI_VARIANT=dpwssd`) keeps AVX2
//! `vpmaddubsw` and replaces `vpmaddwd`+`vpaddd` with `vpdpwssd`. That is
//! 4 Port 0/1 ops, zero `vpaddd`, and bit-exact with AVX2 including Q5_K.
//! It exists so microbenchmarks can compare against Pack.
//!
//! Multi-row decode (`dot2_rows_*`, `dot4_rows_*`) walks several weight rows
//! against one shared `&[Q8K]` activation. Activation loads are reused, the
//! independent `vpdpbusd`/`vpdpwssd` chains hide the 5-cycle VNNI latency on
//! Raptor Cove (2/cycle on Ports 0 and 1), and the next superblock of each
//! row is software-prefetched into L1.
//!
//! The kernels are compiled into x86-64-v3 binaries (`avx2`+`fma`, no
//! `avxvnni`) and selected at run time by [`has_avx_vnni`]. Set
//! `STRATA_NO_AVXVNNI=1` to keep the AVX2 kernels on the same binary.

use super::Q8K;
use half::f16;
use std::arch::x86_64::*;
use std::sync::OnceLock;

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

/// Returns whether this process should run the AVX-VNNI K-quant kernels.
///
/// The result is true only when the CPU reports `avxvnni`, `STRATA_SCALAR` is
/// unset, and `STRATA_NO_AVXVNNI` is not `1`. The CPUID / env probe is cached
/// in a [`OnceLock`] so the hot dispatch path does not re-read the environment.
///
/// # Returns
///
/// `true` if `int_dot` / `int_dot4` / `DecodeExpertScratch` may call the
/// kernels in this module.
pub fn has_avx_vnni() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("STRATA_SCALAR").is_none()
            && std::env::var("STRATA_NO_AVXVNNI").as_deref() != Ok("1")
            && is_x86_feature_detected!("avxvnni")
    })
}

/// Scale path for this process, cached after the first read of the environment.
///
/// `STRATA_AVXVNNI_VARIANT=dpwssd` selects the AVX2-exact `maddubs`+`vpdpwssd`
/// path. Any other value (including unset and `pack`) selects packed
/// `vpdpbusd`+`vpackssdw`+`vpdpwssd`.
///
/// # Returns
///
/// The [`VnniVariant`] used by the public `dot_*` entry points.
fn vnni_variant() -> VnniVariant {
    static VARIANT: OnceLock<VnniVariant> = OnceLock::new();
    *VARIANT.get_or_init(|| match std::env::var("STRATA_AVXVNNI_VARIANT").as_deref() {
        Ok("dpwssd") => VnniVariant::Dpwssd,
        _ => VnniVariant::Pack,
    })
}

/// Q4_K row · one Q8_K activation.
///
/// Default ([`VnniVariant::Pack`]): decode each 144-byte superblock, VNNI-dot
/// each pair of 32-weight groups, pack the i32 lanes to i16, and accumulate
/// the scaled pairs with `vpdpwssd`. The float reduction is the AVX2 Q4_K
/// scalar form (`d * y.d * sumi - dmin * y.d * min_dot`), so the bits match
/// [`super::avx2::dot_q4k`].
///
/// # Arguments
///
/// * `row` - Packed Q4_K bytes; length should be a multiple of 144.
/// * `xq` - Q8_K blocks covering the same 256-value superblocks as `row`.
///
/// # Returns
///
/// The `f32` dot product. Pack and Dpwssd are both bit-identical to AVX2.
///
/// # Panics
///
/// Does not panic on well-formed rows. A short last chunk is ignored, matching
/// the AVX2 kernel's `chunks_exact` walk bounded by the shorter of `row`/`xq`.
pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 {
    // SAFETY: `int_dot` and the unit tests call this only after AVX-VNNI is
    // known to be present; the inner kernel requires `avx2,fma,avxvnni`.
    unsafe { dot_q4k_dispatch::<1>(row, [xq], vnni_variant())[0] }
}

/// Q4_K row · four Q8_K activations.
///
/// The weight block is unpacked once; each activation keeps its own i32
/// accumulator so the four `vpdpwssd` chains do not wait on each other.
///
/// # Arguments
///
/// * `row` - Packed Q4_K bytes; length should be a multiple of 144.
/// * `xq` - Four Q8_K activation streams of equal superblock count.
///
/// # Returns
///
/// Four `f32` dots, each bit-identical to [`dot_q4k`] on that activation.
///
/// # Panics
///
/// Does not panic when every `xq[k]` is at least as long as the walked
/// superblock count. The AVX2 kernel uses the same `get_unchecked` contract.
pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q4k_dispatch::<4>(row, xq, vnni_variant()) }
}

/// Two Q4_K rows · one shared Q8_K activation.
///
/// Activation `q8` loads are issued once and reused by both rows. Each row
/// keeps an independent accumulator so the two VNNI chains overlap.
///
/// # Arguments
///
/// * `row0` / `row1` - Packed Q4_K rows of equal superblock count.
/// * `xq` - Shared Q8_K activation covering those superblocks.
///
/// # Returns
///
/// `[dot(row0), dot(row1)]`, each equal to [`dot_q4k`] on that row.
#[allow(dead_code)]
pub fn dot2_rows_q4k(row0: &[u8], row1: &[u8], xq: &[Q8K]) -> [f32; 2] {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q4k_rows::<2>([row0, row1], xq, vnni_variant()) }
}

/// Four Q4_K rows · one shared Q8_K activation.
///
/// On 16-YMM AVX2 / AVX-VNNI hardware, single-row [`dot_q4k`] is faster in
/// `DecodeExpertScratch` because four live rows spill the 16 YMM registers.
///
/// # Arguments
///
/// * `row0`..`row3` - Packed Q4_K rows of equal superblock count.
/// * `xq` - Shared Q8_K activation covering those superblocks.
///
/// # Returns
///
/// Four `f32` dots, each equal to [`dot_q4k`] on that row.
#[allow(dead_code)]
pub fn dot4_rows_q4k(row0: &[u8], row1: &[u8], row2: &[u8], row3: &[u8], xq: &[Q8K]) -> [f32; 4] {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q4k_rows::<4>([row0, row1, row2, row3], xq, vnni_variant()) }
}

/// Q5_K row · one Q8_K activation.
///
/// Same nibble decode as Q4_K plus the fifth bit from `qh`. Default Pack
/// uses the Q4_K integer pipeline and scalar `hsum_i32` reduction. That
/// differs from AVX2 `dot_q5k` only in `f32` rounding order: AVX2 `fmadd`s
/// eight i32 lanes per block, while Pack converts the already-reduced
/// integer block sum. The integer sum itself is bit-exact.
///
/// Dpwssd keeps the AVX2 per-lane `fmadd` and is bit-identical to AVX2.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes; length should be a multiple of 176.
/// * `xq` - Q8_K blocks covering the same 256-value superblocks as `row`.
///
/// # Returns
///
/// The `f32` dot product.
///
/// # Panics
///
/// Panics if `xq` is shorter than the number of 176-byte blocks in `row`,
/// matching the AVX2 kernel's indexed zip.
pub fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q5k_dispatch::<1>(row, [xq], vnni_variant())[0] }
}

/// Q5_K row · four Q8_K activations.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes; length should be a multiple of 176.
/// * `xq` - Four Q8_K activation streams.
///
/// # Returns
///
/// Four `f32` dots, each equal to [`dot_q5k`] on that activation.
///
/// # Panics
///
/// Panics if any `xq[k]` is shorter than the number of superblocks in `row`.
pub fn dot4_q5k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q5k_dispatch::<4>(row, xq, vnni_variant()) }
}

/// Two Q5_K rows · one shared Q8_K activation.
///
/// # Arguments
///
/// * `row0` / `row1` - Packed Q5_K rows of equal superblock count.
/// * `xq` - Shared Q8_K activation covering those superblocks.
///
/// # Returns
///
/// `[dot(row0), dot(row1)]`, each equal to [`dot_q5k`] on that row.
#[allow(dead_code)]
pub fn dot2_rows_q5k(row0: &[u8], row1: &[u8], xq: &[Q8K]) -> [f32; 2] {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q5k_rows::<2>([row0, row1], xq, vnni_variant()) }
}

/// Four Q5_K rows · one shared Q8_K activation.
///
/// On 16-YMM AVX2 / AVX-VNNI hardware, single-row [`dot_q5k`] is faster in
/// `DecodeExpertScratch` because four live rows spill the 16 YMM registers.
///
/// # Arguments
///
/// * `row0`..`row3` - Packed Q5_K rows of equal superblock count.
/// * `xq` - Shared Q8_K activation covering those superblocks.
///
/// # Returns
///
/// Four `f32` dots, each equal to [`dot_q5k`] on that row.
#[allow(dead_code)]
pub fn dot4_rows_q5k(row0: &[u8], row1: &[u8], row2: &[u8], row3: &[u8], xq: &[Q8K]) -> [f32; 4] {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q5k_rows::<4>([row0, row1, row2, row3], xq, vnni_variant()) }
}

/// Q6_K row · one Q8_K activation.
///
/// Weights stay unsigned `0..=63`; the −32 offset is applied through the Q8_K
/// group sums, exactly as in the AVX2 kernel. Each 32-weight group uses two
/// i8 scales (low 16 and high 16). `|lane| <= 32,256`, so `vpackssdw` does
/// not saturate. Only `hsum_i32` is consumed, so Pack is bit-identical to
/// AVX2.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes; length should be a multiple of 210.
/// * `xq` - Q8_K blocks covering the same 256-value superblocks as `row`.
///
/// # Returns
///
/// The `f32` dot product, bit-identical to the AVX2 Q6_K kernel.
///
/// # Panics
///
/// Stops at the shorter of `row` superblocks and `xq`, matching `zip`.
pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q6k_dispatch::<1>(row, [xq], vnni_variant())[0] }
}

/// Q6_K row · four Q8_K activations.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes; length should be a multiple of 210.
/// * `xq` - Four Q8_K activation streams.
///
/// # Returns
///
/// Four `f32` dots, each bit-identical to [`dot_q6k`] on that activation.
///
/// # Panics
///
/// Panics if any `xq[k]` is shorter than the number of superblocks in `row`.
pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q6k_dispatch::<4>(row, xq, vnni_variant()) }
}

/// Two Q6_K rows · one shared Q8_K activation.
///
/// # Arguments
///
/// * `row0` / `row1` - Packed Q6_K rows of equal superblock count.
/// * `xq` - Shared Q8_K activation covering those superblocks.
///
/// # Returns
///
/// `[dot(row0), dot(row1)]`, each equal to [`dot_q6k`] on that row.
#[allow(dead_code)]
pub fn dot2_rows_q6k(row0: &[u8], row1: &[u8], xq: &[Q8K]) -> [f32; 2] {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q6k_rows::<2>([row0, row1], xq, vnni_variant()) }
}

/// Four Q6_K rows · one shared Q8_K activation.
///
/// On 16-YMM AVX2 / AVX-VNNI hardware, single-row [`dot_q6k`] is faster in
/// `DecodeExpertScratch` because four live rows spill the 16 YMM registers.
///
/// # Arguments
///
/// * `row0`..`row3` - Packed Q6_K rows of equal superblock count.
/// * `xq` - Shared Q8_K activation covering those superblocks.
///
/// # Returns
///
/// Four `f32` dots, each equal to [`dot_q6k`] on that row.
#[allow(dead_code)]
pub fn dot4_rows_q6k(row0: &[u8], row1: &[u8], row2: &[u8], row3: &[u8], xq: &[Q8K]) -> [f32; 4] {
    // SAFETY: see [`dot_q4k`].
    unsafe { dot_q6k_rows::<4>([row0, row1, row2, row3], xq, vnni_variant()) }
}

/// Dispatches the Q4_K inner kernel for `T` activations and one scale path.
///
/// # Arguments
///
/// * `row` - Packed Q4_K bytes.
/// * `xq` - `T` Q8_K streams.
/// * `variant` - Scale path to run.
///
/// # Returns
///
/// `T` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k]` must hold
/// at least `nb` blocks, where `nb` is the walked superblock count.
#[inline(always)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_dispatch<const T: usize>(row: &[u8], xq: [&[Q8K]; T], variant: VnniVariant) -> [f32; T] {
    unsafe {
        match variant {
            VnniVariant::Pack => dot_q4k_n_pack::<T>(row, xq),
            VnniVariant::Dpwssd => dot_q4k_n_dpwssd::<T>(row, xq),
        }
    }
}

/// Dispatches the Q5_K inner kernel for `T` activations and one scale path.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes.
/// * `xq` - `T` Q8_K streams.
/// * `variant` - Scale path to run.
///
/// # Returns
///
/// `T` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k][i]` must
/// exist for every superblock index `i` walked from `row`.
#[inline(always)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_dispatch<const T: usize>(row: &[u8], xq: [&[Q8K]; T], variant: VnniVariant) -> [f32; T] {
    unsafe {
        match variant {
            VnniVariant::Pack => dot_q5k_n_pack::<T>(row, xq),
            VnniVariant::Dpwssd => dot_q5k_n_dpwssd::<T>(row, xq),
        }
    }
}

/// Dispatches the Q6_K inner kernel for `T` activations and one scale path.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes.
/// * `xq` - `T` Q8_K streams.
/// * `variant` - Scale path to run.
///
/// # Returns
///
/// `T` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k][i]` must
/// exist for every superblock index `i` walked from `row`.
#[inline(always)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_dispatch<const T: usize>(row: &[u8], xq: [&[Q8K]; T], variant: VnniVariant) -> [f32; T] {
    unsafe {
        match variant {
            VnniVariant::Pack => dot_q6k_n_pack::<T>(row, xq),
            VnniVariant::Dpwssd => dot_q6k_n_dpwssd::<T>(row, xq),
        }
    }
}

/// Inner Q4_K kernel: packed `vpdpbusd` + `vpackssdw` + `vpdpwssd`.
///
/// `|lane| <= 7,680`, so packing to i16 does not saturate. Only `hsum_i32`
/// of the accumulator is consumed. `T` is 1 or 4.
///
/// # Arguments
///
/// * `row` - Packed Q4_K bytes.
/// * `xq` - `T` Q8_K streams.
///
/// # Returns
///
/// `T` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k]` must hold
/// at least `nb` blocks, where `nb` is the walked superblock count.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_n_pack<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 144);
        let rp = row.as_ptr();
        for i in 0..nb {
            if i + 1 < nb {
                prefetch_block(rp.add((i + 1) * 144), 144);
            }
            let b = rp.add(i * 144);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let mut sumi = [_mm256_setzero_si256(); T];
            for j in 0..4 {
                let bits = loadu(b.add(16 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let w0 = _mm256_and_si256(bits, m4);
                let w1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                let scv = q4k_scale_pair(s0, s1);
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = pack_dpwssd(sumi[k], w0, q8(y, 64 * j), w1, q8(y, 64 * j + 32), scv);
                }
            }
            let (d, dm) = (d16_ptr(b), d16_ptr(b.add(2)));
            for k in 0..T {
                let y = xq[k].get_unchecked(i);
                let m = k4_min_dot(mn, y);
                sumf[k] += d * y.d * hsum_i32(sumi[k]) as f32 - dm * y.d * m as f32;
            }
        }
        sumf
    }
}

/// Inner Q4_K kernel: `vpmaddubsw` + `vpdpwssd` (AVX2-exact).
///
/// Each 32-weight group produces 16 i16 pair-sums. `vpdpwssd` multiplies
/// those by the broadcast scale, adds adjacent pairs, and accumulates,
/// matching AVX2 `vpmaddwd`+`vpaddd` bit for bit.
///
/// # Arguments
///
/// * `row` - Packed Q4_K bytes.
/// * `xq` - `T` Q8_K streams.
///
/// # Returns
///
/// `T` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k]` must hold
/// at least `nb` blocks, where `nb` is the walked superblock count.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_n_dpwssd<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 144);
        let rp = row.as_ptr();
        for i in 0..nb {
            if i + 1 < nb {
                prefetch_block(rp.add((i + 1) * 144), 144);
            }
            let b = rp.add(i * 144);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let mut sumi = [_mm256_setzero_si256(); T];
            for j in 0..4 {
                let bits = loadu(b.add(16 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let w0 = _mm256_and_si256(bits, m4);
                let w1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = maddubs_dpwssd_1(sumi[k], w0, q8(y, 64 * j), s0);
                    sumi[k] = maddubs_dpwssd_1(sumi[k], w1, q8(y, 64 * j + 32), s1);
                }
            }
            let (d, dm) = (d16_ptr(b), d16_ptr(b.add(2)));
            for k in 0..T {
                let y = xq[k].get_unchecked(i);
                let m = k4_min_dot(mn, y);
                sumf[k] += d * y.d * hsum_i32(sumi[k]) as f32 - dm * y.d * m as f32;
            }
        }
        sumf
    }
}

/// Multi-row Q4_K kernel for `R` rows against one shared activation.
///
/// # Arguments
///
/// * `rows` - `R` packed Q4_K rows.
/// * `xq` - Shared Q8_K stream.
/// * `variant` - Scale path to run.
///
/// # Returns
///
/// `R` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. `xq` must cover every
/// superblock walked from the shortest row.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_rows<const R: usize>(rows: [&[u8]; R], xq: &[Q8K], variant: VnniVariant) -> [f32; R] {
    unsafe {
        match variant {
            VnniVariant::Pack => dot_q4k_rows_pack::<R>(rows, xq),
            VnniVariant::Dpwssd => dot_q4k_rows_dpwssd::<R>(rows, xq),
        }
    }
}

/// Multi-row Q4_K Pack kernel.
///
/// Shared `q8` loads feed `R` independent packed VNNI chains. The next
/// 144-byte superblock of every row is prefetched into L1.
///
/// # Arguments
///
/// * `rows` - `R` packed Q4_K rows.
/// * `xq` - Shared Q8_K stream.
///
/// # Returns
///
/// `R` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_rows_pack<const R: usize>(rows: [&[u8]; R], xq: &[Q8K]) -> [f32; R] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; R];
        let nb = rows.iter().map(|r| r.len() / 144).min().unwrap_or(0).min(xq.len());
        for i in 0..nb {
            let y = xq.get_unchecked(i);
            if i + 1 < nb {
                for r in 0..R {
                    prefetch_block(rows[r].as_ptr().add((i + 1) * 144), 144);
                }
            }
            let mut sc = [0u64; R];
            let mut mn = [0u64; R];
            let mut d = [0f32; R];
            let mut dm = [0f32; R];
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * 144);
                let (s, m) = unpack_k4_sm_ptr(b.add(4));
                sc[r] = s;
                mn[r] = m;
                d[r] = d16_ptr(b);
                dm[r] = d16_ptr(b.add(2));
            }
            let mut sumi = [_mm256_setzero_si256(); R];
            for j in 0..4 {
                let q0 = q8(y, 64 * j);
                let q1 = q8(y, 64 * j + 32);
                for r in 0..R {
                    let bits = loadu(rows[r].as_ptr().add(i * 144 + 16 + 32 * j));
                    let s0 = ((sc[r] >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc[r] >> (16 * j + 8)) & 0xFF) as i32;
                    let w0 = _mm256_and_si256(bits, m4);
                    let w1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                    sumi[r] = pack_dpwssd(sumi[r], w0, q0, w1, q1, q4k_scale_pair(s0, s1));
                }
            }
            for r in 0..R {
                let m = k4_min_dot(mn[r], y);
                sumf[r] += d[r] * y.d * hsum_i32(sumi[r]) as f32 - dm[r] * y.d * m as f32;
            }
        }
        sumf
    }
}

/// Multi-row Q4_K Dpwssd kernel.
///
/// # Arguments
///
/// * `rows` - `R` packed Q4_K rows.
/// * `xq` - Shared Q8_K stream.
///
/// # Returns
///
/// `R` `f32` dots, bit-identical to AVX2 `dot_q4k` on each row.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q4k_rows_dpwssd<const R: usize>(rows: [&[u8]; R], xq: &[Q8K]) -> [f32; R] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; R];
        let nb = rows.iter().map(|r| r.len() / 144).min().unwrap_or(0).min(xq.len());
        for i in 0..nb {
            let y = xq.get_unchecked(i);
            if i + 1 < nb {
                for r in 0..R {
                    prefetch_block(rows[r].as_ptr().add((i + 1) * 144), 144);
                }
            }
            let mut sc = [0u64; R];
            let mut mn = [0u64; R];
            let mut d = [0f32; R];
            let mut dm = [0f32; R];
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * 144);
                let (s, m) = unpack_k4_sm_ptr(b.add(4));
                sc[r] = s;
                mn[r] = m;
                d[r] = d16_ptr(b);
                dm[r] = d16_ptr(b.add(2));
            }
            let mut sumi = [_mm256_setzero_si256(); R];
            for j in 0..4 {
                let q0 = q8(y, 64 * j);
                let q1 = q8(y, 64 * j + 32);
                for r in 0..R {
                    let bits = loadu(rows[r].as_ptr().add(i * 144 + 16 + 32 * j));
                    let s0 = ((sc[r] >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc[r] >> (16 * j + 8)) & 0xFF) as i32;
                    let w0 = _mm256_and_si256(bits, m4);
                    let w1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                    sumi[r] = maddubs_dpwssd_1(sumi[r], w0, q0, s0);
                    sumi[r] = maddubs_dpwssd_1(sumi[r], w1, q1, s1);
                }
            }
            for r in 0..R {
                let m = k4_min_dot(mn[r], y);
                sumf[r] += d[r] * y.d * hsum_i32(sumi[r]) as f32 - dm[r] * y.d * m as f32;
            }
        }
        sumf
    }
}

/// Inner Q5_K kernel: packed VNNI with the Q4_K scalar reduction.
///
/// `|lane| <= 15,872`, so `vpackssdw` does not saturate. Unlike AVX2
/// `dot_q5k`, this kernel does **not** `fmadd` the eight i32 lanes. It
/// reduces each block with `hsum_i32` and applies one scalar multiply, the
/// same float form as Q4_K. The integer block sum is identical to AVX2;
/// the `f32` result differs only by rounding order.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes.
/// * `xq` - `T` Q8_K streams.
///
/// # Returns
///
/// `T` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k][i]` must
/// exist for every superblock index `i` walked from `row`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_n_pack<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 176);
        let rp = row.as_ptr();
        for i in 0..nb {
            if i + 1 < nb {
                prefetch_block(rp.add((i + 1) * 176), 176);
            }
            let b = rp.add(i * 176);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let qh = loadu(b.add(16));
            let mut sumi = [_mm256_setzero_si256(); T];
            let mut qh_s = qh;
            for j in 0..4 {
                let bits = loadu(b.add(48 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                let scv = q4k_scale_pair(s0, s1);
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = pack_dpwssd(sumi[k], w0, q8(y, 64 * j), w1, q8(y, 64 * j + 32), scv);
                }
                if j < 3 {
                    qh_s = _mm256_srli_epi16(qh_s, 2);
                }
            }
            let (d, dm) = (d16_ptr(b), d16_ptr(b.add(2)));
            for k in 0..T {
                let y = xq[k].get_unchecked(i);
                let m = k4_min_dot(mn, y);
                sumf[k] += d * y.d * hsum_i32(sumi[k]) as f32 - dm * y.d * m as f32;
            }
        }
        sumf
    }
}

/// Inner Q5_K kernel: `vpmaddubsw` + `vpdpwssd` with the AVX2 `fmadd` reduction.
///
/// Lane order matches AVX2, so the later per-lane `fmadd` produces the same
/// bits as [`super::avx2::dot_q5k`].
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes.
/// * `xq` - `T` Q8_K streams.
///
/// # Returns
///
/// `T` `f32` dots with the AVX2 `dot_q5k` float order.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k][i]` must
/// exist for every superblock index `i` walked from `row`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_n_dpwssd<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let (mut acc, mut sumf) = ([_mm256_setzero_ps(); T], [0f32; T]);
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 176);
        let rp = row.as_ptr();
        for i in 0..nb {
            if i + 1 < nb {
                prefetch_block(rp.add((i + 1) * 176), 176);
            }
            let b = rp.add(i * 176);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let qh = loadu(b.add(16));
            let mut sumi = [_mm256_setzero_si256(); T];
            let mut qh_s = qh;
            for j in 0..4 {
                let bits = loadu(b.add(48 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = maddubs_dpwssd_1(sumi[k], w0, q8(y, 64 * j), s0);
                    sumi[k] = maddubs_dpwssd_1(sumi[k], w1, q8(y, 64 * j + 32), s1);
                }
                if j < 3 {
                    qh_s = _mm256_srli_epi16(qh_s, 2);
                }
            }
            let (d, dm) = (d16_ptr(b), d16_ptr(b.add(2)));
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

/// Multi-row Q5_K kernel for `R` rows against one shared activation.
///
/// # Arguments
///
/// * `rows` - `R` packed Q5_K rows.
/// * `xq` - Shared Q8_K stream.
/// * `variant` - Scale path to run.
///
/// # Returns
///
/// `R` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_rows<const R: usize>(rows: [&[u8]; R], xq: &[Q8K], variant: VnniVariant) -> [f32; R] {
    unsafe {
        match variant {
            VnniVariant::Pack => dot_q5k_rows_pack::<R>(rows, xq),
            VnniVariant::Dpwssd => dot_q5k_rows_dpwssd::<R>(rows, xq),
        }
    }
}

/// Multi-row Q5_K Pack kernel with the Q4_K scalar reduction.
///
/// # Arguments
///
/// * `rows` - `R` packed Q5_K rows.
/// * `xq` - Shared Q8_K stream.
///
/// # Returns
///
/// `R` `f32` dots matching [`dot_q5k`] Pack on each row.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_rows_pack<const R: usize>(rows: [&[u8]; R], xq: &[Q8K]) -> [f32; R] {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let mut sumf = [0f32; R];
        let nb = rows.iter().map(|r| r.len() / 176).min().unwrap_or(0).min(xq.len());
        for i in 0..nb {
            let y = xq.get_unchecked(i);
            if i + 1 < nb {
                for r in 0..R {
                    prefetch_block(rows[r].as_ptr().add((i + 1) * 176), 176);
                }
            }
            let mut sc = [0u64; R];
            let mut mn = [0u64; R];
            let mut d = [0f32; R];
            let mut dm = [0f32; R];
            let mut qh = [_mm256_setzero_si256(); R];
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * 176);
                let (s, m) = unpack_k4_sm_ptr(b.add(4));
                sc[r] = s;
                mn[r] = m;
                d[r] = d16_ptr(b);
                dm[r] = d16_ptr(b.add(2));
                qh[r] = loadu(b.add(16));
            }
            let mut sumi = [_mm256_setzero_si256(); R];
            for j in 0..4 {
                let q0 = q8(y, 64 * j);
                let q1 = q8(y, 64 * j + 32);
                for r in 0..R {
                    let bits = loadu(rows[r].as_ptr().add(i * 176 + 48 + 32 * j));
                    let s0 = ((sc[r] >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc[r] >> (16 * j + 8)) & 0xFF) as i32;
                    let h0 = _mm256_and_si256(_mm256_slli_epi16(qh[r], 4), m16);
                    let h1 = _mm256_and_si256(_mm256_slli_epi16(qh[r], 3), m16);
                    let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                    let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                    sumi[r] = pack_dpwssd(sumi[r], w0, q0, w1, q1, q4k_scale_pair(s0, s1));
                    if j < 3 {
                        qh[r] = _mm256_srli_epi16(qh[r], 2);
                    }
                }
            }
            for r in 0..R {
                let m = k4_min_dot(mn[r], y);
                sumf[r] += d[r] * y.d * hsum_i32(sumi[r]) as f32 - dm[r] * y.d * m as f32;
            }
        }
        sumf
    }
}

/// Multi-row Q5_K Dpwssd kernel with the AVX2 per-lane `fmadd` reduction.
///
/// # Arguments
///
/// * `rows` - `R` packed Q5_K rows.
/// * `xq` - Shared Q8_K stream.
///
/// # Returns
///
/// `R` `f32` dots, bit-identical to AVX2 `dot_q5k` on each row.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_rows_dpwssd<const R: usize>(rows: [&[u8]; R], xq: &[Q8K]) -> [f32; R] {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let (mut acc, mut sumf) = ([_mm256_setzero_ps(); R], [0f32; R]);
        let nb = rows.iter().map(|r| r.len() / 176).min().unwrap_or(0).min(xq.len());
        for i in 0..nb {
            let y = xq.get_unchecked(i);
            if i + 1 < nb {
                for r in 0..R {
                    prefetch_block(rows[r].as_ptr().add((i + 1) * 176), 176);
                }
            }
            let mut sc = [0u64; R];
            let mut mn = [0u64; R];
            let mut d = [0f32; R];
            let mut dm = [0f32; R];
            let mut qh = [_mm256_setzero_si256(); R];
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * 176);
                let (s, m) = unpack_k4_sm_ptr(b.add(4));
                sc[r] = s;
                mn[r] = m;
                d[r] = d16_ptr(b);
                dm[r] = d16_ptr(b.add(2));
                qh[r] = loadu(b.add(16));
            }
            let mut sumi = [_mm256_setzero_si256(); R];
            for j in 0..4 {
                let q0 = q8(y, 64 * j);
                let q1 = q8(y, 64 * j + 32);
                for r in 0..R {
                    let bits = loadu(rows[r].as_ptr().add(i * 176 + 48 + 32 * j));
                    let s0 = ((sc[r] >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc[r] >> (16 * j + 8)) & 0xFF) as i32;
                    let h0 = _mm256_and_si256(_mm256_slli_epi16(qh[r], 4), m16);
                    let h1 = _mm256_and_si256(_mm256_slli_epi16(qh[r], 3), m16);
                    let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                    let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                    sumi[r] = maddubs_dpwssd_1(sumi[r], w0, q0, s0);
                    sumi[r] = maddubs_dpwssd_1(sumi[r], w1, q1, s1);
                    if j < 3 {
                        qh[r] = _mm256_srli_epi16(qh[r], 2);
                    }
                }
            }
            for r in 0..R {
                let m = k4_min_dot(mn[r], y);
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(y.d * d[r]), _mm256_cvtepi32_ps(sumi[r]), acc[r]);
                sumf[r] -= y.d * dm[r] * m as f32;
            }
        }
        std::array::from_fn(|r| hsum_ps(acc[r]) + sumf[r])
    }
}

/// Inner Q6_K kernel: packed `vpdpbusd` + `vpackssdw` + `vpdpwssd`.
///
/// `|lane| <= 32,256`. Two 32-weight groups are packed; the matching scale
/// vector holds `lo`/`hi` of each group in the `vpackssdw` i16 layout.
/// Packed `vpdpwssd` multiplies i16 lanes, so a negative i8 scale is
/// sign-extended and is correct without the i32 zero-extend that a
/// lane-preserving `vpmaddwd` would need.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes.
/// * `xq` - `T` Q8_K streams.
///
/// # Returns
///
/// `T` `f32` dots, including the `−32 * scale · bs` correction.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_n_pack<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 210);
        let rp = row.as_ptr();
        for i in 0..nb {
            if i + 1 < nb {
                prefetch_block(rp.add((i + 1) * 210), 210);
            }
            let b = rp.add(i * 210);
            let sc = (b.add(192) as *const [i8; 16]).read_unaligned();
            let mut sumi = [_mm256_setzero_si256(); T];
            for n in 0..2 {
                let (la, lb, qh) = (loadu(b.add(64 * n)), loadu(b.add(64 * n + 32)), loadu(b.add(128 + 32 * n)));
                let w = [
                    _mm256_or_si256(_mm256_and_si256(la, m4), _mm256_slli_epi16(crumb_c::<0>(qh), 4)),
                    _mm256_or_si256(_mm256_and_si256(lb, m4), _mm256_slli_epi16(crumb_c::<1>(qh), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), _mm256_slli_epi16(crumb_c::<2>(qh), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), _mm256_slli_epi16(crumb_c::<3>(qh), 4)),
                ];
                for pair in 0..2 {
                    let k0 = 2 * pair;
                    let g0 = 8 * n + 2 * k0;
                    let g1 = g0 + 2;
                    let scv = q6k_scale_pair(sc[g0] as i32, sc[g0 + 1] as i32, sc[g1] as i32, sc[g1 + 1] as i32);
                    for k in 0..T {
                        let y = xq[k].get_unchecked(i);
                        sumi[k] = pack_dpwssd(
                            sumi[k],
                            w[k0],
                            q8(y, 128 * n + 32 * k0),
                            w[k0 + 1],
                            q8(y, 128 * n + 32 * (k0 + 1)),
                            scv,
                        );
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

/// Inner Q6_K kernel: `vpmaddubsw` + `vpdpwssd` (AVX2-exact).
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes.
/// * `xq` - `T` Q8_K streams.
///
/// # Returns
///
/// `T` `f32` dots with the AVX2 `dot_q6k` float order.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_n_dpwssd<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; T];
        let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 210);
        let rp = row.as_ptr();
        for i in 0..nb {
            if i + 1 < nb {
                prefetch_block(rp.add((i + 1) * 210), 210);
            }
            let b = rp.add(i * 210);
            let sc = (b.add(192) as *const [i8; 16]).read_unaligned();
            let mut sumi = [_mm256_setzero_si256(); T];
            for n in 0..2 {
                let (la, lb, qh) = (loadu(b.add(64 * n)), loadu(b.add(64 * n + 32)), loadu(b.add(128 + 32 * n)));
                let w = [
                    _mm256_or_si256(_mm256_and_si256(la, m4), _mm256_slli_epi16(crumb_c::<0>(qh), 4)),
                    _mm256_or_si256(_mm256_and_si256(lb, m4), _mm256_slli_epi16(crumb_c::<1>(qh), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), _mm256_slli_epi16(crumb_c::<2>(qh), 4)),
                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), _mm256_slli_epi16(crumb_c::<3>(qh), 4)),
                ];
                for (kk, wk) in w.into_iter().enumerate() {
                    let g = 8 * n + 2 * kk;
                    let (lo, hi) = (sc[g] as i32, sc[g + 1] as i32);
                    for k in 0..T {
                        let y = xq[k].get_unchecked(i);
                        sumi[k] = maddubs_dpwssd_q6(sumi[k], wk, q8(y, 128 * n + 32 * kk), lo, hi);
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

/// Multi-row Q6_K kernel for `R` rows against one shared activation.
///
/// # Arguments
///
/// * `rows` - `R` packed Q6_K rows.
/// * `xq` - Shared Q8_K stream.
/// * `variant` - Scale path to run.
///
/// # Returns
///
/// `R` `f32` dots.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_rows<const R: usize>(rows: [&[u8]; R], xq: &[Q8K], variant: VnniVariant) -> [f32; R] {
    unsafe {
        match variant {
            VnniVariant::Pack => dot_q6k_rows_pack::<R>(rows, xq),
            VnniVariant::Dpwssd => dot_q6k_rows_dpwssd::<R>(rows, xq),
        }
    }
}

/// Multi-row Q6_K Pack kernel.
///
/// # Arguments
///
/// * `rows` - `R` packed Q6_K rows.
/// * `xq` - Shared Q8_K stream.
///
/// # Returns
///
/// `R` `f32` dots matching [`dot_q6k`] on each row.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_rows_pack<const R: usize>(rows: [&[u8]; R], xq: &[Q8K]) -> [f32; R] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; R];
        let nb = rows.iter().map(|r| r.len() / 210).min().unwrap_or(0).min(xq.len());
        for i in 0..nb {
            let y = xq.get_unchecked(i);
            if i + 1 < nb {
                for r in 0..R {
                    prefetch_block(rows[r].as_ptr().add((i + 1) * 210), 210);
                }
            }
            let mut sc = [[0i8; 16]; R];
            let mut d6 = [0f32; R];
            let mut wrows = [[_mm256_setzero_si256(); 8]; R];
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * 210);
                sc[r] = (b.add(192) as *const [i8; 16]).read_unaligned();
                d6[r] = d16_ptr(b.add(208));
                for n in 0..2 {
                    let (la, lb, qh) = (loadu(b.add(64 * n)), loadu(b.add(64 * n + 32)), loadu(b.add(128 + 32 * n)));
                    wrows[r][4 * n] = _mm256_or_si256(_mm256_and_si256(la, m4), _mm256_slli_epi16(crumb_c::<0>(qh), 4));
                    wrows[r][4 * n + 1] = _mm256_or_si256(_mm256_and_si256(lb, m4), _mm256_slli_epi16(crumb_c::<1>(qh), 4));
                    wrows[r][4 * n + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), _mm256_slli_epi16(crumb_c::<2>(qh), 4));
                    wrows[r][4 * n + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), _mm256_slli_epi16(crumb_c::<3>(qh), 4));
                }
            }
            let mut sumi = [_mm256_setzero_si256(); R];
            for n in 0..2 {
                for pair in 0..2 {
                    let k0 = 2 * pair;
                    let q0 = q8(y, 128 * n + 32 * k0);
                    let q1 = q8(y, 128 * n + 32 * (k0 + 1));
                    for r in 0..R {
                        let g0 = 8 * n + 2 * k0;
                        let g1 = g0 + 2;
                        let scv = q6k_scale_pair(sc[r][g0] as i32, sc[r][g0 + 1] as i32, sc[r][g1] as i32, sc[r][g1 + 1] as i32);
                        sumi[r] = pack_dpwssd(sumi[r], wrows[r][4 * n + k0], q0, wrows[r][4 * n + k0 + 1], q1, scv);
                    }
                }
            }
            let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * 210);
                let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
                let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
                sumf[r] += d6[r] * y.d * (hsum_i32(sumi[r]) - 32 * m) as f32;
            }
        }
        sumf
    }
}

/// Multi-row Q6_K Dpwssd kernel.
///
/// # Arguments
///
/// * `rows` - `R` packed Q6_K rows.
/// * `xq` - Shared Q8_K stream.
///
/// # Returns
///
/// `R` `f32` dots, bit-identical to AVX2 `dot_q6k` on each row.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_rows_dpwssd<const R: usize>(rows: [&[u8]; R], xq: &[Q8K]) -> [f32; R] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; R];
        let nb = rows.iter().map(|r| r.len() / 210).min().unwrap_or(0).min(xq.len());
        for i in 0..nb {
            let y = xq.get_unchecked(i);
            if i + 1 < nb {
                for r in 0..R {
                    prefetch_block(rows[r].as_ptr().add((i + 1) * 210), 210);
                }
            }
            let mut sc = [[0i8; 16]; R];
            let mut d6 = [0f32; R];
            let mut wrows = [[_mm256_setzero_si256(); 8]; R];
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * 210);
                sc[r] = (b.add(192) as *const [i8; 16]).read_unaligned();
                d6[r] = d16_ptr(b.add(208));
                for n in 0..2 {
                    let (la, lb, qh) = (loadu(b.add(64 * n)), loadu(b.add(64 * n + 32)), loadu(b.add(128 + 32 * n)));
                    wrows[r][4 * n] = _mm256_or_si256(_mm256_and_si256(la, m4), _mm256_slli_epi16(crumb_c::<0>(qh), 4));
                    wrows[r][4 * n + 1] = _mm256_or_si256(_mm256_and_si256(lb, m4), _mm256_slli_epi16(crumb_c::<1>(qh), 4));
                    wrows[r][4 * n + 2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), _mm256_slli_epi16(crumb_c::<2>(qh), 4));
                    wrows[r][4 * n + 3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), _mm256_slli_epi16(crumb_c::<3>(qh), 4));
                }
            }
            let mut sumi = [_mm256_setzero_si256(); R];
            for n in 0..2 {
                for kk in 0..4 {
                    let q = q8(y, 128 * n + 32 * kk);
                    for r in 0..R {
                        let g = 8 * n + 2 * kk;
                        sumi[r] = maddubs_dpwssd_q6(sumi[r], wrows[r][4 * n + kk], q, sc[r][g] as i32, sc[r][g + 1] as i32);
                    }
                }
            }
            let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
            for r in 0..R {
                let b = rows[r].as_ptr().add(i * 210);
                let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
                let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
                sumf[r] += d6[r] * y.d * (hsum_i32(sumi[r]) - 32 * m) as f32;
            }
        }
        sumf
    }
}

/// Two VNNI 32-byte dots, packed to i16, scaled and accumulated by `vpdpwssd`.
///
/// `|lane| <= 32,256` for every K-quant in this module, so `_mm256_packs_epi32`
/// does not saturate. `_mm256_dpwssd_avx_epi32` then multiplies adjacent
/// packed i16 lanes by the matching scales, adds the pair, and accumulates
/// into `sumi` in one Port 0/1 instruction.
///
/// Port math per 64 weights: two `vpdpbusd` (Port 0/1) + one `vpackssdw`
/// (Port 5) + one `vpdpwssd` (Port 0/1).
///
/// # Arguments
///
/// * `sumi` - Running i32 accumulator.
/// * `w0` / `q0` - First 32-weight group and its activations.
/// * `w1` / `q1` - Second 32-weight group and its activations.
/// * `sc` - Sixteen i16 scales in packed order from [`q4k_scale_pair`] or
///   [`q6k_scale_pair`].
///
/// # Returns
///
/// Updated eight i32 lanes. The horizontal sum equals the previous sum plus
/// the two scaled dots.
///
/// # Safety
///
/// Requires `avx2` and `avxvnni`.
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn pack_dpwssd(sumi: __m256i, w0: __m256i, q0: __m256i, w1: __m256i, q1: __m256i, sc: __m256i) -> __m256i {
    let zero = _mm256_setzero_si256();
    let d0 = _mm256_dpbusd_avx_epi32(zero, w0, q0);
    let d1 = _mm256_dpbusd_avx_epi32(zero, w1, q1);
    let p16 = _mm256_packs_epi32(d0, d1);
    _mm256_dpwssd_avx_epi32(sumi, p16, sc)
}

/// One 32-weight group: `vpmaddubsw` then `vpdpwssd` with a uniform scale.
///
/// This is the AVX2 `udot32_1` sequence with `vpmaddwd`+`vpaddd` fused into
/// `vpdpwssd`. Lane order and integer values match AVX2.
///
/// # Arguments
///
/// * `sumi` - Running i32 accumulator.
/// * `w` - 32 unsigned weight bytes.
/// * `q` - 32 signed activation bytes.
/// * `s` - Uniform sub-block scale.
///
/// # Returns
///
/// Updated eight i32 lanes.
///
/// # Safety
///
/// Requires `avx2` and `avxvnni`.
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn maddubs_dpwssd_1(sumi: __m256i, w: __m256i, q: __m256i, s: i32) -> __m256i {
    let p = _mm256_maddubs_epi16(w, q);
    _mm256_dpwssd_avx_epi32(sumi, p, _mm256_set1_epi16(s as i16))
}

/// One Q6_K 32-weight group: `vpmaddubsw` then `vpdpwssd` with `lo`/`hi` scales.
///
/// Lanes 0..7 of the maddubs result are the first 16 weights (scale `lo`) and
/// lanes 8..15 the last 16 (scale `hi`), matching AVX2 `udot32`.
///
/// # Arguments
///
/// * `sumi` - Running i32 accumulator.
/// * `w` - 32 unsigned weight bytes in `0..=63`.
/// * `q` - 32 signed activation bytes.
/// * `lo` - i8 scale of the first 16 weights.
/// * `hi` - i8 scale of the last 16 weights.
///
/// # Returns
///
/// Updated eight i32 lanes in AVX2 order.
///
/// # Safety
///
/// Requires `avx2` and `avxvnni`.
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn maddubs_dpwssd_q6(sumi: __m256i, w: __m256i, q: __m256i, lo: i32, hi: i32) -> __m256i {
    let p = _mm256_maddubs_epi16(w, q);
    let sc = _mm256_set_m128i(_mm_set1_epi16(hi as i16), _mm_set1_epi16(lo as i16));
    _mm256_dpwssd_avx_epi32(sumi, p, sc)
}

/// Broadcasts Q4_K / Q5_K scales `s0` and `s1` into the `vpackssdw` i16 layout.
///
/// `_mm256_packs_epi32(g0, g1)` writes i16 lanes
/// `[g0.0..g0.3, g1.0..g1.3 | g0.4..g0.7, g1.4..g1.7]`. Q4_K uses one scale
/// per group, so the matching scale vector is `s0` four times then `s1` four
/// times in each 128-bit half. `_mm256_blend_epi16` with mask `0xF0` applies
/// that pattern to both halves.
///
/// # Arguments
///
/// * `s0` - Scale of the first packed group, `0..=63`.
/// * `s1` - Scale of the second packed group, `0..=63`.
///
/// # Returns
///
/// Sixteen i16 scales ready for `_mm256_dpwssd_avx_epi32`.
///
/// # Safety
///
/// Requires `avx2`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q4k_scale_pair(s0: i32, s1: i32) -> __m256i {
    _mm256_blend_epi16(_mm256_set1_epi16(s0 as i16), _mm256_set1_epi16(s1 as i16), 0xF0)
}

/// Builds the Q6_K scale vector for two packed 32-weight groups.
///
/// After `_mm256_packs_epi32(g0, g1)`, the low 128 bits hold the first 16
/// products of each group (scale `lo`) and the high 128 bits hold the last 16
/// (scale `hi`). Packed `vpdpwssd` multiplies i16 lanes, so a negative i8
/// scale is sign-extended to i16 and is correct.
///
/// # Arguments
///
/// * `g0_lo` / `g0_hi` - i8 scales of the first group.
/// * `g1_lo` / `g1_hi` - i8 scales of the second group.
///
/// # Returns
///
/// Sixteen i16 scales ready for `_mm256_dpwssd_avx_epi32`.
///
/// # Safety
///
/// Requires `avx2`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q6k_scale_pair(g0_lo: i32, g0_hi: i32, g1_lo: i32, g1_hi: i32) -> __m256i {
    let (a, b, c, d) = (g0_lo as i16, g1_lo as i16, g0_hi as i16, g1_hi as i16);
    let lo = _mm_setr_epi16(a, a, a, a, b, b, b, b);
    let hi = _mm_setr_epi16(c, c, c, c, d, d, d, d);
    _mm256_set_m128i(hi, lo)
}

/// Prefetches one K-quant superblock into L1 (`_MM_HINT_T0`).
///
/// Touches every 64-byte cache line covering `bytes` so a 144 / 176 / 210-byte
/// block is fully requested before the next loop iteration.
///
/// # Arguments
///
/// * `p` - Pointer to the first byte of the superblock.
/// * `bytes` - Superblock size in bytes.
///
/// # Safety
///
/// `p` must be a valid address for prefetch; the instruction does not fault
/// on unmapped pages, but the caller still passes a live row pointer.
#[inline(always)]
unsafe fn prefetch_block(p: *const u8, bytes: usize) {
    unsafe {
        let mut off = 0;
        while off < bytes {
            _mm_prefetch(p.add(off) as *const i8, _MM_HINT_T0);
            off += 64;
        }
    }
}

/// Unpacks the eight `(scale, min)` pairs of a Q4_K / Q5_K block.
///
/// Same 6-bit layout as `quant::scale_min_k4` and AVX2 `unpack_k4_sm`.
/// Loads three little-endian `u32`s from a raw pointer so the hot loop does
/// not re-check a 12-byte slice.
///
/// # Arguments
///
/// * `p` - Pointer to the 12 packed scale/min bytes at offset 4 of the superblock.
///
/// # Returns
///
/// `(scales, mins)` as two `u64`s of eight bytes each, group 0 in the low byte.
///
/// # Safety
///
/// `p` must point to at least 12 readable bytes.
#[inline(always)]
unsafe fn unpack_k4_sm_ptr(p: *const u8) -> (u64, u64) {
    unsafe {
        let u0 = (p as *const u32).read_unaligned();
        let u1 = (p.add(4) as *const u32).read_unaligned();
        let u2 = (p.add(8) as *const u32).read_unaligned();
        let (k1, k2, k3) = (0x3f3f3f3fu32, 0x0f0f0f0fu32, 0x03030303u32);
        let sc = (u0 & k1) as u64 | (((u2 & k2) | (((u0 >> 6) & k3) << 4)) as u64) << 32;
        let mn = (u1 & k1) as u64 | ((((u2 >> 4) & k2) | (((u1 >> 6) & k3) << 4)) as u64) << 32;
        (sc, mn)
    }
}

/// Loads a little-endian IEEE f16 scale from `p`.
///
/// # Arguments
///
/// * `p` - Pointer to two scale bytes.
///
/// # Returns
///
/// The scale as `f32`.
///
/// # Safety
///
/// `p` must point to at least 2 readable bytes.
#[inline(always)]
unsafe fn d16_ptr(p: *const u8) -> f32 {
    unsafe { f16::from_bits((p as *const u16).read_unaligned()).to_f32() }
}

/// `sum_j min[j] * (y.bs[2j] + y.bs[2j+1])`, matching AVX2 `k4_min_dot`.
///
/// # Arguments
///
/// * `mn` - Eight min bytes packed by [`unpack_k4_sm_ptr`].
/// * `y` - Q8_K block whose `bs` holds 16 group sums of activations.
///
/// # Returns
///
/// The integer min correction for the superblock.
///
/// # Safety
///
/// Requires `avx2`. `y.bs` must be 32-byte aligned as guaranteed by [`Q8K`].
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn k4_min_dot(mn: u64, y: &Q8K) -> i32 {
    unsafe {
        let m8 = _mm_cvtsi64_si128(mn as i64);
        let dup = _mm_unpacklo_epi8(m8, m8);
        let m16 = _mm256_cvtepu8_epi16(dup);
        let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
        hsum_i32(_mm256_madd_epi16(m16, bs))
    }
}

/// Loads 32 activation bytes at offset `i` in `y.qs`.
///
/// # Arguments
///
/// * `y` - Q8_K block.
/// * `i` - Byte offset into `qs`, multiple of 32 in these kernels.
///
/// # Returns
///
/// The 32 signed bytes as a `__m256i`.
///
/// # Safety
///
/// Requires `avx2`. `i + 32` must be `<= 256`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q8(y: &Q8K, i: usize) -> __m256i {
    unsafe { _mm256_loadu_si256(y.qs.as_ptr().add(i) as *const __m256i) }
}

/// Loads 32 weight bytes from `p`.
///
/// # Arguments
///
/// * `p` - Pointer to the 32-byte window.
///
/// # Returns
///
/// The 32 bytes as a `__m256i`.
///
/// # Safety
///
/// Requires `avx2`. `p` must point to at least 32 readable bytes.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn loadu(p: *const u8) -> __m256i {
    unsafe { _mm256_loadu_si256(p as *const __m256i) }
}

/// Crumb `K` (bits `2K` and `2K+1`) of every byte, for Q6_K high bits.
///
/// # Arguments
///
/// * `v` - 32 packed high-bit bytes.
///
/// # Returns
///
/// Each lane holds a value in `0..=3`.
///
/// # Safety
///
/// Requires `avx2`. `K` must be in `0..=3`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn crumb_c<const K: i32>(v: __m256i) -> __m256i {
    let shifted = match K {
        0 => v,
        1 => _mm256_srli_epi16(v, 2),
        2 => _mm256_srli_epi16(v, 4),
        _ => _mm256_srli_epi16(v, 6),
    };
    _mm256_and_si256(shifted, _mm256_set1_epi8(3))
}

/// Horizontal sum of eight i32 lanes, matching AVX2 `hsum_i32`.
///
/// # Arguments
///
/// * `v` - Eight packed i32 lane sums.
///
/// # Returns
///
/// The wrapping i32 sum of the eight lanes.
///
/// # Safety
///
/// Requires `avx2`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32(v: __m256i) -> i32 {
    let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
    let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
    _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s)))
}

/// Horizontal sum of eight f32 lanes, matching AVX2 `hsum`.
///
/// Used by the Q5_K Dpwssd kernels so the float reduction order stays
/// bit-identical to AVX2.
///
/// # Arguments
///
/// * `v` - Eight packed f32 partial sums.
///
/// # Returns
///
/// The scalar sum of the eight lanes in AVX2 pairwise order.
///
/// # Safety
///
/// Requires `avx2`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
}

/// Per-block Q5_K integer sums (`hsum` of the scaled i32 lanes) for tests.
///
/// Pack and Dpwssd must produce the same integers even though Pack's float
/// reduction differs from AVX2.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes.
/// * `xq` - Q8_K stream.
/// * `variant` - Scale path whose integer pipeline is measured.
///
/// # Returns
///
/// One i32 scaled sum per superblock.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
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
            let qh = loadu(b.add(16));
            let mut sumi = _mm256_setzero_si256();
            let mut qh_s = qh;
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
                        sumi = pack_dpwssd(sumi, w0, q8(y, 64 * j), w1, q8(y, 64 * j + 32), q4k_scale_pair(s0, s1));
                    }
                    VnniVariant::Dpwssd => {
                        sumi = maddubs_dpwssd_1(sumi, w0, q8(y, 64 * j), s0);
                        sumi = maddubs_dpwssd_1(sumi, w1, q8(y, 64 * j + 32), s1);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use half::f16;

    /// One-activation K-quant kernel.
    type Dot1 = fn(&[u8], &[Q8K]) -> f32;
    /// Four-activation K-quant kernel.
    type Dot4 = fn(&[u8], [&[Q8K]; 4]) -> [f32; 4];
    /// Two-row K-quant kernel.
    type Dot2Rows = fn(&[u8], &[u8], &[Q8K]) -> [f32; 2];
    /// Four-row K-quant kernel.
    type Dot4Rows = fn(&[u8], &[u8], &[u8], &[u8], &[Q8K]) -> [f32; 4];

    /// Skip note used when the host cannot execute AVX-VNNI.
    ///
    /// # Returns
    ///
    /// `true` if the tests in this module may call the VNNI kernels.
    fn vnni_ready() -> bool {
        if is_x86_feature_detected!("avxvnni") {
            true
        } else {
            eprintln!("skipping AVX-VNNI kernel tests: CPU lacks avxvnni");
            false
        }
    }

    /// Deterministic xorshift64 used to fill packed rows and activations.
    ///
    /// # Arguments
    ///
    /// * `state` - Mutable PRNG state; must be non-zero.
    ///
    /// # Returns
    ///
    /// The next 8-bit sample.
    fn rnd_u8(state: &mut u64) -> u8 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state as u8
    }

    /// Builds a Q8_K block from raw i8 activations, including the group sums
    /// the K-quant min / Q6_K offset terms read.
    ///
    /// # Arguments
    ///
    /// * `qs` - 256 activations.
    /// * `d` - Block scale.
    ///
    /// # Returns
    ///
    /// A [`Q8K`] whose `bs[j]` is the sum of `qs[16j..16j+16]`.
    fn q8k_from_qs(qs: [i8; 256], d: f32) -> Q8K {
        let bs = std::array::from_fn(|j| qs[j * 16..j * 16 + 16].iter().map(|&v| v as i16).sum());
        Q8K { qs, bs, d }
    }

    /// Fills `n` Q8_K blocks from a repeating i8 pattern (edge values).
    ///
    /// # Arguments
    ///
    /// * `n` - Superblock count.
    /// * `fill` - Activation value written to every `qs` lane.
    /// * `d` - Block scale.
    ///
    /// # Returns
    ///
    /// `n` identical Q8_K blocks.
    fn q8k_filled(n: usize, fill: i8, d: f32) -> Vec<Q8K> {
        (0..n).map(|_| q8k_from_qs([fill; 256], d)).collect()
    }

    /// Fills `n` Q8_K blocks with a deterministic mixed i8 stream.
    ///
    /// # Arguments
    ///
    /// * `n` - Superblock count.
    /// * `seed` - PRNG seed.
    ///
    /// # Returns
    ///
    /// Quantized-style blocks with `qs` in `-128..=127`.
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

    /// Packs `nb` random K-quant superblocks and writes finite f16 `d`/`dmin`.
    ///
    /// # Arguments
    ///
    /// * `ty` - `Q4K`, `Q5K`, or `Q6K`.
    /// * `nb` - Superblock count.
    /// * `seed` - PRNG seed.
    /// * `scale_mode` - `0` random scales, `1` zero scales, `2` negative Q6_K
    ///   scales (Q4_K/Q5_K scales are unsigned; mode 2 then writes a negative
    ///   `dmin` / `d`).
    ///
    /// # Returns
    ///
    /// Packed row bytes.
    fn packed_row(ty: GgmlType, nb: usize, seed: u64, scale_mode: u8) -> Vec<u8> {
        let bb = ty.block_bytes();
        let mut state = seed | 1;
        let mut row: Vec<u8> = (0..nb * bb).map(|_| rnd_u8(&mut state)).collect();
        fix_row_scales(ty, &mut row, scale_mode);
        row
    }

    /// Writes finite f16 scales into an already-filled packed row.
    ///
    /// # Arguments
    ///
    /// * `ty` - `Q4K`, `Q5K`, or `Q6K`.
    /// * `row` - Packed bytes, multiple of the type's block size.
    /// * `scale_mode` - Same encoding as [`packed_row`].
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

    /// Packs `nb` all-max K-quant superblocks for the magnitude bound.
    ///
    /// Weight payload bytes are `0xFF` (Q4_K codes 15, Q5_K/Q6_K high bits set)
    /// and scales take their type maximum (`0xFF` packed 6-bit scales, or i8
    /// `±127` / `-128` for Q6_K).
    ///
    /// # Arguments
    ///
    /// * `ty` - `Q4K`, `Q5K`, or `Q6K`.
    /// * `nb` - Superblock count.
    /// * `q6_scale` - Q6_K scale byte; ignored for Q4_K / Q5_K.
    ///
    /// # Returns
    ///
    /// Packed row bytes.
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

    /// Asserts VNNI bits match AVX2 and sit within a scalar f32 tolerance.
    ///
    /// # Arguments
    ///
    /// * `tag` - Label printed on failure.
    /// * `got` - VNNI result.
    /// * `avx2` - AVX2 reference.
    /// * `scalar` - Scalar reference.
    fn assert_parity(tag: &str, got: f32, avx2: f32, scalar: f32) {
        assert_eq!(got.to_bits(), avx2.to_bits(), "{tag}: vnni {got} vs avx2 {avx2}");
        let tol = 1e-4 * scalar.abs().max(1.0);
        assert!((got - scalar).abs() <= tol, "{tag}: vnni {got} vs scalar {scalar}");
    }

    /// Asserts Q5_K Pack is close to AVX2 / scalar without requiring identical bits.
    ///
    /// Pack reduces each block with `hsum_i32` while AVX2 `fmadd`s eight lanes,
    /// so the integer sum is exact and the float differs only by rounding.
    ///
    /// # Arguments
    ///
    /// * `tag` - Label printed on failure.
    /// * `got` - Pack result.
    /// * `avx2` - AVX2 reference.
    /// * `scalar` - Scalar reference.
    fn assert_q5_pack_close(tag: &str, got: f32, avx2: f32, scalar: f32) {
        let close = |a: f32, b: f32| {
            let abs = (a - b).abs();
            abs <= 1e-5 || abs <= 1e-4 * b.abs().max(a.abs())
        };
        assert!(close(got, avx2), "{tag}: pack {got} vs avx2 {avx2}");
        assert!(close(got, scalar), "{tag}: pack {got} vs scalar {scalar}");
    }

    /// Runs one Q4_K / Q5_K / Q6_K kernel for an explicit scale path.
    ///
    /// The public entry points cache `STRATA_AVXVNNI_VARIANT` in a `OnceLock`,
    /// so the variant tests call the inner kernels directly.
    ///
    /// # Arguments
    ///
    /// * `ty` - Weight type.
    /// * `row` - Packed row.
    /// * `xq` - One activation stream.
    /// * `variant` - Scale path.
    ///
    /// # Returns
    ///
    /// The `f32` dot.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-VNNI.
    unsafe fn dot_variant(ty: GgmlType, row: &[u8], xq: &[Q8K], variant: VnniVariant) -> f32 {
        unsafe {
            match ty {
                GgmlType::Q4K => dot_q4k_dispatch::<1>(row, [xq], variant)[0],
                GgmlType::Q5K => dot_q5k_dispatch::<1>(row, [xq], variant)[0],
                GgmlType::Q6K => dot_q6k_dispatch::<1>(row, [xq], variant)[0],
                _ => unreachable!(),
            }
        }
    }

    /// Four-activation counterpart of [`dot_variant`].
    ///
    /// # Arguments
    ///
    /// * `ty` - Weight type.
    /// * `row` - Packed row.
    /// * `xq` - Four activation streams.
    /// * `variant` - Scale path.
    ///
    /// # Returns
    ///
    /// Four `f32` dots.
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-VNNI.
    unsafe fn dot4_variant(ty: GgmlType, row: &[u8], xq: [&[Q8K]; 4], variant: VnniVariant) -> [f32; 4] {
        unsafe {
            match ty {
                GgmlType::Q4K => dot_q4k_dispatch::<4>(row, xq, variant),
                GgmlType::Q5K => dot_q5k_dispatch::<4>(row, xq, variant),
                GgmlType::Q6K => dot_q6k_dispatch::<4>(row, xq, variant),
                _ => unreachable!(),
            }
        }
    }

    /// Two-row counterpart of [`dot_variant`].
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-VNNI.
    unsafe fn dot2_rows_variant(ty: GgmlType, row0: &[u8], row1: &[u8], xq: &[Q8K], variant: VnniVariant) -> [f32; 2] {
        unsafe {
            match ty {
                GgmlType::Q4K => dot_q4k_rows::<2>([row0, row1], xq, variant),
                GgmlType::Q5K => dot_q5k_rows::<2>([row0, row1], xq, variant),
                GgmlType::Q6K => dot_q6k_rows::<2>([row0, row1], xq, variant),
                _ => unreachable!(),
            }
        }
    }

    /// Four-row counterpart of [`dot_variant`].
    ///
    /// # Safety
    ///
    /// The CPU must support AVX-VNNI.
    unsafe fn dot4_rows_variant(
        ty: GgmlType,
        rows: [&[u8]; 4],
        xq: &[Q8K],
        variant: VnniVariant,
    ) -> [f32; 4] {
        unsafe {
            match ty {
                GgmlType::Q4K => dot_q4k_rows::<4>(rows, xq, variant),
                GgmlType::Q5K => dot_q5k_rows::<4>(rows, xq, variant),
                GgmlType::Q6K => dot_q6k_rows::<4>(rows, xq, variant),
                _ => unreachable!(),
            }
        }
    }

    /// Checks one result against AVX2 / scalar for the given type and variant.
    ///
    /// Q4_K and Q6_K are bit-exact. Q5_K Dpwssd is bit-exact. Q5_K Pack is
    /// within the documented float tolerance.
    fn check_dot(tag: &str, ty: GgmlType, variant: VnniVariant, got: f32, avx2: f32, scalar: f32) {
        if ty == GgmlType::Q5K && variant == VnniVariant::Pack {
            assert_q5_pack_close(tag, got, avx2, scalar);
        } else {
            assert_parity(tag, got, avx2, scalar);
        }
    }

    /// AVX2 / scalar parity for Q4_K / Q5_K / Q6_K `dot`, `dot4`, `dot2_rows`,
    /// and `dot4_rows`.
    ///
    /// Covers 1/4/16/32 superblocks, random payloads, min/max i8 activations,
    /// zero scales, and negative scales. Public entry points use the process
    /// default (Pack unless `STRATA_AVXVNNI_VARIANT=dpwssd`).
    #[test]
    fn avx_vnni_kquant_matches_avx2_and_scalar() {
        if !vnni_ready() {
            return;
        }
        let variant = vnni_variant();
        let cases: &[(GgmlType, Dot1, Dot1, Dot1, Dot4, Dot4, Dot2Rows, Dot4Rows)] = &[
            (
                GgmlType::Q4K,
                dot_q4k,
                super::super::avx2::dot_q4k,
                super::super::dot_q4k,
                dot4_q4k,
                super::super::avx2::dot4_q4k,
                dot2_rows_q4k,
                dot4_rows_q4k,
            ),
            (
                GgmlType::Q5K,
                dot_q5k,
                super::super::avx2::dot_q5k,
                super::super::dot_q5k,
                dot4_q5k,
                super::super::avx2::dot4_q5k,
                dot2_rows_q5k,
                dot4_rows_q5k,
            ),
            (
                GgmlType::Q6K,
                dot_q6k,
                super::super::avx2::dot_q6k,
                super::super::dot_q6k,
                dot4_q6k,
                super::super::avx2::dot4_q6k,
                dot2_rows_q6k,
                dot4_rows_q6k,
            ),
        ];
        for &(ty, vnni, avx2, scalar, vnni4, avx24, vnni2r, vnni4r) in cases {
            for &nb in &[1usize, 4, 16, 32] {
                for scale_mode in 0u8..3 {
                    let rows: Vec<Vec<u8>> = (0..4)
                        .map(|r| packed_row(ty, nb, 0x9E37_79B9_7F4A_7C15 ^ (nb as u64) ^ ((ty as u64) << 8) ^ scale_mode as u64 ^ ((r as u64) << 16), scale_mode))
                        .collect();
                    let streams = [
                        q8k_random(nb, 0xA5A5_0001 ^ nb as u64),
                        q8k_filled(nb, 127, 0.03),
                        q8k_filled(nb, -128, 0.03),
                        q8k_filled(nb, 0, 0.0),
                    ];
                    for (si, xq) in streams.iter().enumerate() {
                        let tag = format!("{ty:?} nb={nb} mode={scale_mode} stream={si}");
                        check_dot(&tag, ty, variant, vnni(&rows[0], xq), avx2(&rows[0], xq), scalar(&rows[0], xq));
                        let two = vnni2r(&rows[0], &rows[1], xq);
                        check_dot(&format!("{tag} row2_0"), ty, variant, two[0], avx2(&rows[0], xq), scalar(&rows[0], xq));
                        check_dot(&format!("{tag} row2_1"), ty, variant, two[1], avx2(&rows[1], xq), scalar(&rows[1], xq));
                        assert_eq!(two[0].to_bits(), vnni(&rows[0], xq).to_bits(), "{tag} dot2 vs vnni1 row0");
                        assert_eq!(two[1].to_bits(), vnni(&rows[1], xq).to_bits(), "{tag} dot2 vs vnni1 row1");
                        let four = vnni4r(&rows[0], &rows[1], &rows[2], &rows[3], xq);
                        for r in 0..4 {
                            check_dot(&format!("{tag} row4_{r}"), ty, variant, four[r], avx2(&rows[r], xq), scalar(&rows[r], xq));
                            assert_eq!(four[r].to_bits(), vnni(&rows[r], xq).to_bits(), "{tag} dot4_rows vs vnni1 row{r}");
                        }
                    }
                    let refs = [&streams[0][..], &streams[1][..], &streams[2][..], &streams[3][..]];
                    let got4 = vnni4(&rows[0], refs);
                    let want4 = avx24(&rows[0], refs);
                    for k in 0..4 {
                        let tag = format!("{ty:?} dot4 nb={nb} mode={scale_mode} k={k}");
                        check_dot(&tag, ty, variant, got4[k], want4[k], scalar(&rows[0], refs[k]));
                        assert_eq!(got4[k].to_bits(), vnni(&rows[0], refs[k]).to_bits(), "{tag} vs vnni1");
                    }
                }
            }
        }
    }

    /// All-max codes, scales, and ±128 activations stay within the documented
    /// Q4_K / Q5_K / Q6_K bounds (`|lane| <= 32,256`).
    #[test]
    fn avx_vnni_kquant_max_magnitude_matches_avx2() {
        if !vnni_ready() {
            return;
        }
        let variant = vnni_variant();
        let cases: &[(GgmlType, Dot1, Dot1, Dot1, Dot2Rows, Dot4Rows)] = &[
            (GgmlType::Q4K, dot_q4k, super::super::avx2::dot_q4k, super::super::dot_q4k, dot2_rows_q4k, dot4_rows_q4k),
            (GgmlType::Q5K, dot_q5k, super::super::avx2::dot_q5k, super::super::dot_q5k, dot2_rows_q5k, dot4_rows_q5k),
            (GgmlType::Q6K, dot_q6k, super::super::avx2::dot_q6k, super::super::dot_q6k, dot2_rows_q6k, dot4_rows_q6k),
        ];
        for &(ty, vnni, avx2, scalar, vnni2r, vnni4r) in cases {
            let q6_scales: &[u8] = if ty == GgmlType::Q6K { &[127, 0x80] } else { &[0] };
            for &q6_scale in q6_scales {
                let rows: Vec<Vec<u8>> = (0..4).map(|_| packed_row_max(ty, 4, q6_scale)).collect();
                for &fill in &[127i8, -128] {
                    let xq = q8k_filled(4, fill, 0.03);
                    let tag = format!("{ty:?} max q6_scale={q6_scale} fill={fill}");
                    check_dot(&tag, ty, variant, vnni(&rows[0], &xq), avx2(&rows[0], &xq), scalar(&rows[0], &xq));
                    let two = vnni2r(&rows[0], &rows[1], &xq);
                    check_dot(&format!("{tag} row2"), ty, variant, two[0], avx2(&rows[0], &xq), scalar(&rows[0], &xq));
                    let four = vnni4r(&rows[0], &rows[1], &rows[2], &rows[3], &xq);
                    check_dot(&format!("{tag} row4"), ty, variant, four[0], avx2(&rows[0], &xq), scalar(&rows[0], &xq));
                }
            }
        }
    }

    /// Pack and Dpwssd stay within the documented AVX2 contract, including
    /// Q6_K negative scales against `-128` activations (the sign-extend trap)
    /// and Q5_K Pack integer block sums.
    #[test]
    fn avx_vnni_kquant_legacy_variants_match_avx2() {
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
                    let rows: Vec<Vec<u8>> = (0..4)
                        .map(|r| packed_row(ty, 4, 0xC0FFEE ^ (ty as u64) ^ scale_mode as u64 ^ ((r as u64) << 12), scale_mode))
                        .collect();
                    let streams = [
                        q8k_random(4, 0xBEEF ^ scale_mode as u64),
                        q8k_filled(4, 127, 0.03),
                        q8k_filled(4, -128, 0.03),
                        q8k_filled(4, 0, 0.0),
                    ];
                    for (si, xq) in streams.iter().enumerate() {
                        // SAFETY: `vnni_ready` checked `avxvnni`.
                        let got = unsafe { dot_variant(ty, &rows[0], xq, variant) };
                        let tag = format!("{variant:?} {ty:?} mode={scale_mode} stream={si}");
                        check_dot(&tag, ty, variant, got, avx2(&rows[0], xq), scalar(&rows[0], xq));
                        // SAFETY: `vnni_ready` checked `avxvnni`.
                        let two = unsafe { dot2_rows_variant(ty, &rows[0], &rows[1], xq, variant) };
                        check_dot(&format!("{tag} row2_0"), ty, variant, two[0], avx2(&rows[0], xq), scalar(&rows[0], xq));
                        check_dot(&format!("{tag} row2_1"), ty, variant, two[1], avx2(&rows[1], xq), scalar(&rows[1], xq));
                        assert_eq!(two[0].to_bits(), got.to_bits(), "{tag} dot2 vs vnni1");
                        // SAFETY: `vnni_ready` checked `avxvnni`.
                        let four = unsafe { dot4_rows_variant(ty, [&rows[0], &rows[1], &rows[2], &rows[3]], xq, variant) };
                        for r in 0..4 {
                            // SAFETY: `vnni_ready` checked `avxvnni`.
                            let one = unsafe { dot_variant(ty, &rows[r], xq, variant) };
                            check_dot(&format!("{tag} row4_{r}"), ty, variant, four[r], avx2(&rows[r], xq), scalar(&rows[r], xq));
                            assert_eq!(four[r].to_bits(), one.to_bits(), "{tag} dot4_rows vs vnni1 row{r}");
                        }
                        if ty == GgmlType::Q5K {
                            // SAFETY: `vnni_ready` checked `avxvnni`.
                            let pack_i = unsafe { q5k_block_isums(&rows[0], xq, VnniVariant::Pack) };
                            // SAFETY: `vnni_ready` checked `avxvnni`.
                            let dpw_i = unsafe { q5k_block_isums(&rows[0], xq, VnniVariant::Dpwssd) };
                            assert_eq!(pack_i, dpw_i, "{tag} Q5_K integer block sums");
                        }
                    }
                    let refs = [&streams[0][..], &streams[1][..], &streams[2][..], &streams[3][..]];
                    // SAFETY: `vnni_ready` checked `avxvnni`.
                    let got4 = unsafe { dot4_variant(ty, &rows[0], refs, variant) };
                    for k in 0..4 {
                        let tag = format!("{variant:?} {ty:?} dot4 mode={scale_mode} k={k}");
                        // SAFETY: `vnni_ready` checked `avxvnni`.
                        let one = unsafe { dot_variant(ty, &rows[0], refs[k], variant) };
                        check_dot(&tag, ty, variant, got4[k], avx2(&rows[0], refs[k]), scalar(&rows[0], refs[k]));
                        assert_eq!(got4[k].to_bits(), one.to_bits(), "{tag} vs vnni1");
                    }
                }
                if ty == GgmlType::Q6K {
                    for &q6_scale in &[127u8, 0x80] {
                        let row = packed_row_max(ty, 4, q6_scale);
                        for &fill in &[127i8, -128] {
                            let xq = q8k_filled(4, fill, 0.03);
                            // SAFETY: `vnni_ready` checked `avxvnni`.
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
                        // SAFETY: `vnni_ready` checked `avxvnni`.
                        let pack_i = unsafe { q5k_block_isums(&row, &xq, VnniVariant::Pack) };
                        // SAFETY: `vnni_ready` checked `avxvnni`.
                        let dpw_i = unsafe { q5k_block_isums(&row, &xq, VnniVariant::Dpwssd) };
                        assert_eq!(pack_i, dpw_i, "{variant:?} Q5K max fill={fill} integer block sums");
                    }
                }
            }
        }
    }

    /// Median of a non-empty sample. Even counts take the lower middle value
    /// after sorting, which is stable for the odd rep counts used here.
    ///
    /// # Arguments
    ///
    /// * `xs` - Sample values.
    ///
    /// # Returns
    ///
    /// The median.
    fn median(xs: &mut [f64]) -> f64 {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        xs[xs.len() / 2]
    }

    /// Thread counts for the microbenchmark.
    ///
    /// `STRATA_BENCH_THREADS` may be a single integer or a comma-separated
    /// list. Unset runs 1-thread and 8-thread.
    ///
    /// # Returns
    ///
    /// Distinct positive thread counts, in the order they will run.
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

    /// Fills a cold-DRAM working set of packed K-quant rows.
    ///
    /// # Arguments
    ///
    /// * `ty` - Weight type.
    /// * `rb` - Bytes per row.
    /// * `rows` - Row count.
    /// * `seed` - PRNG seed.
    ///
    /// # Returns
    ///
    /// Contiguous `rows * rb` packed bytes with finite f16 scales.
    fn cold_weight_buffer(ty: GgmlType, rb: usize, rows: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut buf = vec![0u8; rows * rb];
        for b in &mut buf {
            *b = rnd_u8(&mut state);
        }
        fix_row_scales(ty, &mut buf, 0);
        buf
    }

    /// Times AVX-VNNI against AVX2 on realistic MoE row shapes with a
    /// cold-DRAM working set larger than 256 MB.
    ///
    /// Prints median ns/row, median GB/s, min–max ns/row spread, and the
    /// `avx2_med / vnni_med` speedup. Ignored in the default test run; invoke
    /// with `--ignored --nocapture`. Honours `STRATA_AVXVNNI_VARIANT` and
    /// `STRATA_BENCH_THREADS` (default 1 and 8).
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
            let (vnni1, avx21, vnni4, avx24): (Dot1, Dot1, Dot4, Dot4) = match ty {
                GgmlType::Q4K => (dot_q4k, super::super::avx2::dot_q4k, dot4_q4k, super::super::avx2::dot4_q4k),
                GgmlType::Q5K => (dot_q5k, super::super::avx2::dot_q5k, dot4_q5k, super::super::avx2::dot4_q5k),
                GgmlType::Q6K => (dot_q6k, super::super::avx2::dot_q6k, dot4_q6k, super::super::avx2::dot4_q6k),
                _ => unreachable!(),
            };
            let (vnni2r, vnni4r): (Dot2Rows, Dot4Rows) = match ty {
                GgmlType::Q4K => (dot2_rows_q4k, dot4_rows_q4k),
                GgmlType::Q5K => (dot2_rows_q5k, dot4_rows_q5k),
                GgmlType::Q6K => (dot2_rows_q6k, dot4_rows_q6k),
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

            let time_multirow_vnni = |nthreads: usize, start: usize| -> f64 {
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
                            let mut k = begin;
                            while k + 4 <= end {
                                let r0 = (start + k) % rows;
                                let r1 = (start + k + 1) % rows;
                                let r2 = (start + k + 2) % rows;
                                let r3 = (start + k + 3) % rows;
                                // Keep the four rows contiguous when the wrap does not split the group.
                                if r0 + 3 == r3 {
                                    let v = vnni4r(
                                        std::hint::black_box(row_at(weights, r0, rb)),
                                        std::hint::black_box(row_at(weights, r1, rb)),
                                        std::hint::black_box(row_at(weights, r2, rb)),
                                        std::hint::black_box(row_at(weights, r3, rb)),
                                        std::hint::black_box(x1),
                                    );
                                    local += v[0] + v[1] + v[2] + v[3];
                                    k += 4;
                                } else {
                                    local += vnni1(row_at(weights, r0, rb), x1);
                                    k += 1;
                                }
                            }
                            if k + 2 <= end {
                                let r0 = (start + k) % rows;
                                let r1 = (start + k + 1) % rows;
                                if r0 + 1 == r1 {
                                    let v = vnni2r(row_at(weights, r0, rb), row_at(weights, r1, rb), x1);
                                    local += v[0] + v[1];
                                    k += 2;
                                }
                            }
                            while k < end {
                                let r = (start + k) % rows;
                                local += vnni1(row_at(weights, r, rb), x1);
                                k += 1;
                            }
                            sink.fetch_add(local.to_bits(), std::sync::atomic::Ordering::Relaxed);
                        });
                    }
                });
                std::hint::black_box(sink.load(std::sync::atomic::Ordering::Relaxed));
                t0.elapsed().as_secs_f64() * 1e9 / rows as f64
            };

            let time_multirow_avx2 = |nthreads: usize, start: usize| -> f64 {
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
                            let mut k = begin;
                            match ty {
                                GgmlType::Q4K => {
                                    while k + 2 <= end {
                                        let r0 = (start + k) % rows;
                                        let r1 = (start + k + 1) % rows;
                                        if r0 + 1 == r1 {
                                            let v = super::super::avx2::dot2_rows_q4k(
                                                std::hint::black_box(row_at(weights, r0, rb)),
                                                std::hint::black_box(row_at(weights, r1, rb)),
                                                std::hint::black_box(x1),
                                            );
                                            local += v[0] + v[1];
                                            k += 2;
                                        } else {
                                            local += avx21(row_at(weights, r0, rb), x1);
                                            k += 1;
                                        }
                                    }
                                }
                                _ => {}
                            }
                            while k < end {
                                let r = (start + k) % rows;
                                local += avx21(std::hint::black_box(row_at(weights, r, rb)), std::hint::black_box(x1));
                                k += 1;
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
            let bytes_4row = rb as f64 + act_bytes / 4.0;

            for &nthreads in &threads {
                // Warm-up sweep of the full cold buffer for every kernel pair.
                let _ = time_1row(nthreads, vnni1, 0);
                let _ = time_1row(nthreads, avx21, rows / 3);
                let _ = time_multirow_vnni(nthreads, rows / 5);
                let _ = time_multirow_avx2(nthreads, rows / 7);
                let _ = time_4act(nthreads, vnni4, rows / 11);
                let _ = time_4act(nthreads, avx24, rows / 13);

                let mut vnni_1 = Vec::with_capacity(REPS);
                let mut avx2_1 = Vec::with_capacity(REPS);
                let mut vnni_mr = Vec::with_capacity(REPS);
                let mut avx2_mr = Vec::with_capacity(REPS);
                let mut vnni_4 = Vec::with_capacity(REPS);
                let mut avx2_4 = Vec::with_capacity(REPS);
                for rep in 0..REPS {
                    let start = (rep * (rows / REPS + 17)) % rows;
                    if rep % 2 == 0 {
                        vnni_1.push(time_1row(nthreads, vnni1, start));
                        avx2_1.push(time_1row(nthreads, avx21, start + 1));
                        vnni_mr.push(time_multirow_vnni(nthreads, start + 2));
                        avx2_mr.push(time_multirow_avx2(nthreads, start + 3));
                        vnni_4.push(time_4act(nthreads, vnni4, start + 4));
                        avx2_4.push(time_4act(nthreads, avx24, start + 5));
                    } else {
                        avx2_1.push(time_1row(nthreads, avx21, start));
                        vnni_1.push(time_1row(nthreads, vnni1, start + 1));
                        avx2_mr.push(time_multirow_avx2(nthreads, start + 2));
                        vnni_mr.push(time_multirow_vnni(nthreads, start + 3));
                        avx2_4.push(time_4act(nthreads, avx24, start + 4));
                        vnni_4.push(time_4act(nthreads, vnni4, start + 5));
                    }
                }
                report("dot     ", nthreads, vnni_1, avx2_1, bytes_1);
                report("dot4rows", nthreads, vnni_mr, avx2_mr, bytes_4row);
                report("dot4    ", nthreads, vnni_4, avx2_4, bytes_4act);
            }
        }
    }
}
