//! AVX-VNNI (`vpdpbusd`, VEX) K-quant × Q8_K decode kernels.
//!
//! Intel Core 12th–14th gen, Core Ultra, Raptor Lake, and Arrow Lake expose
//! AVX-VNNI without AVX-512. On those CPUs the AVX2 kernels form each 32-byte
//! integer dot as `vpmaddubsw` + `vpmaddwd` + `vpaddd`. VEX `vpdpbusd`
//! (`_mm256_dpbusd_avx_epi32`) does the same 8×i32 accumulate in one
//! instruction. Q4_K codes are in `0..=15`, Q5_K in `0..=31`, and Q6_K in
//! `0..=63`, so `vpmaddubsw` never saturates.
//!
//! Scaling those VNNI lanes with `vpmulld` is a net loss on Intel Core: the
//! 32-bit multiply has ~10-cycle latency and 0.5–1/cycle throughput, while
//! AVX2 `vpmaddwd` is 5-cycle / 2-per-cycle. The default kernels therefore
//! apply the sub-block scales with a **lane-preserving** `vpmaddwd`:
//!
//! * Every VNNI i32 lane of these formats fits in a signed i16:
//!   Q4_K `|lane| <= 4*15*128 = 7,680`, Q5_K `<= 15,872`, Q6_K `<= 32,256`.
//! * `_mm256_madd_epi16(a, b)` writes, per 32-bit lane,
//!   `a.i16[2k]*b.i16[2k] + a.i16[2k+1]*b.i16[2k+1]`.
//! * If `b` holds the scale in the **low** i16 of each 32-bit lane and **0**
//!   in the high i16, the product is `(dots lane as i16) * scale`. The high
//!   16 bits of `dots` are 0 or sign bits and drop out because they multiply
//!   by 0. Because `|lane|` fits in i16, `dots lane as i16` equals the i32
//!   lane, so the eight scaled lanes keep the AVX2 order and values.
//! * Q4_K / Q5_K scales are `0..=63`, so `_mm256_set1_epi32(s)` already has
//!   a zero high i16. Q6_K scales are i8 and may be negative: they **must**
//!   be zero-extended into the i32 lane (`s as i16 as u16`). A raw
//!   `_mm_set1_epi32(negative_scale)` sign-extends, and a negative VNNI lane
//!   then contributes an extra `(-1)*(-1) = +1`. See [`q6k_scale_lanes`].
//!
//! Per 32-weight group that is `vpdpbusd` + scale broadcast + `vpmaddwd` +
//! `vpaddd`, versus AVX2 `vpmaddubsw` + `vpmaddwd` + `vpaddd`. Q5_K then
//! feeds the same eight i32 lanes into the AVX2 per-lane `fmadd` reduction,
//! so the float bits match. The [`add_epi32_unfused`] barrier stops LLVM
//! from rewriting `vpmaddwd`+`vpaddd` as AVX-VNNI-INT16 `vpdpwssd`, which
//! x86-64-v3 release builds cannot assume.
//!
//! Two older scale paths stay available for microbench comparison through
//! `STRATA_AVXVNNI_VARIANT=pack|fma|madd` (default `madd`):
//!
//! * **`pack`.** Q4_K / Q6_K pack two VNNI groups with `_mm256_packs_epi32`
//!   and scale the i16 pairs with `vpmaddwd`. Packed lane order differs from
//!   AVX2, which is fine because those kernels only consume `hsum_i32`.
//!   Q5_K cannot pack (the later `fmadd` is per-lane), so `pack` keeps the
//!   FMA-scaled Q5_K path.
//! * **`fma`.** Convert VNNI dots to `f32`, scale with `_mm256_fmadd_ps`,
//!   and convert back with `_mm256_cvtps_epi32`. Every partial sum stays an
//!   exact integer below `2^24`.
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
/// [`VnniVariant::Madd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VnniVariant {
    /// Lane-preserving `vpmaddwd` (default).
    Madd,
    /// Packed `vpmaddwd` for Q4_K / Q6_K; FMA-scaled Q5_K.
    Pack,
    /// FMA-scaled VNNI for every format.
    Fma,
}

/// Returns whether this process should run the AVX-VNNI K-quant kernels.
///
/// The result is true only when the CPU reports `avxvnni`, `STRATA_SCALAR` is
/// unset, and `STRATA_NO_AVXVNNI` is not `1`. The CPUID / env probe is cached
/// in a [`OnceLock`] so the hot dispatch path does not re-read the environment.
///
/// # Returns
///
/// `true` if `int_dot` / `int_dot4` may call the kernels in this module.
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
/// `STRATA_AVXVNNI_VARIANT=pack` selects the previous packed / FMA mix,
/// `fma` selects FMA-scaled VNNI for every format, and any other value
/// (including unset) selects lane-preserving `madd`.
///
/// # Returns
///
/// The [`VnniVariant`] used by the public `dot_*` entry points.
fn vnni_variant() -> VnniVariant {
    static VARIANT: OnceLock<VnniVariant> = OnceLock::new();
    *VARIANT.get_or_init(|| match std::env::var("STRATA_AVXVNNI_VARIANT").as_deref() {
        Ok("pack") => VnniVariant::Pack,
        Ok("fma") => VnniVariant::Fma,
        _ => VnniVariant::Madd,
    })
}

/// Q4_K row · one Q8_K activation, with the bits of [`super::avx2::dot_q4k`].
///
/// Default (`madd`): decode each 144-byte superblock, VNNI-dot each 32-weight
/// group, scale the eight i32 lanes with lane-preserving `vpmaddwd`, then
/// apply the AVX2 scalar float reduction
/// (`d * y.d * sumi - dmin * y.d * min_dot`).
///
/// # Arguments
///
/// * `row` - Packed Q4_K bytes; length should be a multiple of 144.
/// * `xq` - Q8_K blocks covering the same 256-value superblocks as `row`.
///
/// # Returns
///
/// The `f32` dot product, bit-identical to the AVX2 Q4_K kernel.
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

/// Q4_K row · four Q8_K activations, with the bits of [`super::avx2::dot4_q4k`].
///
/// The weight block is unpacked once; each activation keeps its own i32
/// accumulator so the four dots do not wait on each other.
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

/// Q5_K row · one Q8_K activation, with the bits of [`super::avx2::dot_q5k`].
///
/// Same nibble decode as Q4_K plus the fifth bit from `qh`. Default (`madd`)
/// writes the eight scaled i32 lanes in AVX2 order, then matches AVX2
/// `dot_q5k`: per-block `fmadd` of those lanes into a `__m256`, then a
/// horizontal sum, with the min term subtracted as a scalar.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes; length should be a multiple of 176.
/// * `xq` - Q8_K blocks covering the same 256-value superblocks as `row`.
///
/// # Returns
///
/// The `f32` dot product, bit-identical to the AVX2 Q5_K kernel.
///
/// # Panics
///
/// Panics if `xq` is shorter than the number of 176-byte blocks in `row`,
/// matching the AVX2 kernel's indexed zip.
pub fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 {
    // SAFETY: see [`dot_q4k`].
    unsafe {
        match vnni_variant() {
            VnniVariant::Madd => dot_q5k_madd(row, xq),
            VnniVariant::Pack | VnniVariant::Fma => dot_q5k_fma(row, xq),
        }
    }
}

/// Q5_K row · four Q8_K activations, with the bits of [`super::avx2::dot4_q5k`].
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes; length should be a multiple of 176.
/// * `xq` - Four Q8_K activation streams.
///
/// # Returns
///
/// Four `f32` dots, each bit-identical to [`dot_q5k`] on that activation.
///
/// # Panics
///
/// Panics if any `xq[k]` is shorter than the number of superblocks in `row`.
pub fn dot4_q5k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    // SAFETY: see [`dot_q4k`].
    unsafe {
        match vnni_variant() {
            VnniVariant::Madd => dot4_q5k_madd(row, xq),
            VnniVariant::Pack | VnniVariant::Fma => dot4_q5k_fma(row, xq),
        }
    }
}

/// Q6_K row · one Q8_K activation, with the bits of [`super::avx2::dot_q6k`].
///
/// Weights stay unsigned `0..=63`; the −32 offset is applied through the Q8_K
/// group sums, exactly as in the AVX2 kernel. Each 32-weight group uses two
/// i8 scales (low 16 and high 16). Default (`madd`) scales the eight VNNI
/// lanes in place; `|lane| <= 32,256` so the i16 view of each lane is exact.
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
    unsafe {
        match vnni_variant() {
            VnniVariant::Madd => dot_q6k_madd(row, xq),
            VnniVariant::Pack => dot_q6k_pack(row, xq),
            VnniVariant::Fma => dot_q6k_fma(row, xq),
        }
    }
}

/// Q6_K row · four Q8_K activations, with the bits of [`super::avx2::dot4_q6k`].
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
    unsafe {
        match vnni_variant() {
            VnniVariant::Madd => dot4_q6k_madd(row, xq),
            VnniVariant::Pack => dot4_q6k_pack(row, xq),
            VnniVariant::Fma => dot4_q6k_fma(row, xq),
        }
    }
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
            VnniVariant::Madd => dot_q4k_n_madd::<T>(row, xq),
            VnniVariant::Pack => dot_q4k_n_pack::<T>(row, xq),
            VnniVariant::Fma => dot_q4k_n_fma::<T>(row, xq),
        }
    }
}

/// Inner Q4_K kernel: VNNI + lane-preserving `vpmaddwd`.
///
/// Walks superblocks, unpacks scales/mins once, and for each 32-weight group
/// runs `vpdpbusd` then scales the eight i32 lanes with [`vnni_scale_1`].
/// `|lane| <= 7,680`, so the i16 view of each lane is the i32 value. Only
/// `hsum_i32` of the accumulator is consumed.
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
unsafe fn dot_q4k_n_madd<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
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
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = add_epi32_unfused(sumi[k], vnni_scale_1(w0, q8(y, 64 * j), s0));
                    sumi[k] = add_epi32_unfused(sumi[k], vnni_scale_1(w1, q8(y, 64 * j + 32), s1));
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

/// Inner Q5_K × one-activation kernel: VNNI + lane-preserving `vpmaddwd`.
///
/// Eight scaled groups accumulate into one i32 YMM, matching AVX2 `dot_q5k`.
/// Q5_K codes are in `0..=31`, so `|lane| <= 15,872` and the i16 view is
/// exact. The later per-lane `fmadd` therefore sees the same bits as AVX2.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes.
/// * `xq` - One Q8_K stream.
///
/// # Returns
///
/// The `f32` dot, reduced with the AVX2 `dot_q5k` `fmadd` + `hsum` order.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. `xq` must cover every
/// 176-byte block of `row`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_madd(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let mut acc = _mm256_setzero_ps();
        let mut sumf = 0.0;
        let nb = xq.len().min(row.len() / 176);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 176);
            let y = xq.get_unchecked(i);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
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
                sumi = add_epi32_unfused(sumi, vnni_scale_1(w0, q8(y, 64 * j), s0));
                sumi = add_epi32_unfused(sumi, vnni_scale_1(w1, q8(y, 64 * j + 32), s1));
                if j < 3 {
                    qh_s = _mm256_srli_epi16(qh_s, 2);
                }
            }
            let m = k4_min_dot(mn, y);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(y.d * d16_ptr(b)), _mm256_cvtepi32_ps(sumi), acc);
            sumf -= y.d * d16_ptr(b.add(2)) * m as f32;
        }
        hsum_ps(acc) + sumf
    }
}

/// Inner Q5_K × four-activation kernel: VNNI + lane-preserving `vpmaddwd`.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes.
/// * `xq` - Four Q8_K streams.
///
/// # Returns
///
/// Four `f32` dots with the AVX2 `dot4_q5k` float order.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k][i]` must
/// exist for every superblock index `i` walked from `row`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot4_q5k_madd(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let (mut acc, mut sumf) = ([_mm256_setzero_ps(); 4], [0f32; 4]);
        let nb = row.len() / 176;
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 176);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let qh = loadu(b.add(16));
            let mut sumi = [_mm256_setzero_si256(); 4];
            let mut qh_s = qh;
            for j in 0..4 {
                let bits = loadu(b.add(48 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                for k in 0..4 {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = add_epi32_unfused(sumi[k], vnni_scale_1(w0, q8(y, 64 * j), s0));
                    sumi[k] = add_epi32_unfused(sumi[k], vnni_scale_1(w1, q8(y, 64 * j + 32), s1));
                }
                if j < 3 {
                    qh_s = _mm256_srli_epi16(qh_s, 2);
                }
            }
            let (d, dm) = (d16_ptr(b), d16_ptr(b.add(2)));
            for k in 0..4 {
                let y = xq[k].get_unchecked(i);
                let m = k4_min_dot(mn, y);
                acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(y.d * d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
                sumf[k] -= y.d * dm * m as f32;
            }
        }
        std::array::from_fn(|k| hsum_ps(acc[k]) + sumf[k])
    }
}

/// Inner Q6_K × one-activation kernel: VNNI + lane-preserving `vpmaddwd`.
///
/// Q6_K codes are in `0..=63`, so `|lane| <= 4 * 63 * 128 = 32,256`. Each
/// group is scaled with [`vnni_scale_q6`], which puts the low-16 scale in
/// YMM lanes 0..3 and the high-16 scale in lanes 4..7.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes.
/// * `xq` - One Q8_K stream.
///
/// # Returns
///
/// The `f32` dot, including the `−32 * scale · bs` correction.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_madd(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = 0.0;
        let nb = xq.len().min(row.len() / 210);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 210);
            let y = xq.get_unchecked(i);
            let sc = (b.add(192) as *const [i8; 16]).read_unaligned();
            let mut sumi = _mm256_setzero_si256();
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
                    let scaled = vnni_scale_q6(wk, q8(y, 128 * n + 32 * kk), sc[g] as i32, sc[g + 1] as i32);
                    sumi = add_epi32_unfused(sumi, scaled);
                }
            }
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
            let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
            let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
            sumf += d16_ptr(b.add(208)) * y.d * (hsum_i32(sumi) - 32 * m) as f32;
        }
        sumf
    }
}

/// Inner Q6_K × four-activation kernel: VNNI + lane-preserving `vpmaddwd`.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes.
/// * `xq` - Four Q8_K streams.
///
/// # Returns
///
/// Four `f32` dots with the AVX2 `dot4_q6k` float order.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k][i]` must
/// exist for every superblock index `i` walked from `row`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot4_q6k_madd(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; 4];
        let nb = row.len() / 210;
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 210);
            let sc = (b.add(192) as *const [i8; 16]).read_unaligned();
            let mut sumi = [_mm256_setzero_si256(); 4];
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
                    for k in 0..4 {
                        let y = xq[k].get_unchecked(i);
                        let scaled = vnni_scale_q6(wk, q8(y, 128 * n + 32 * kk), lo, hi);
                        sumi[k] = add_epi32_unfused(sumi[k], scaled);
                    }
                }
            }
            let d6 = d16_ptr(b.add(208));
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
            for k in 0..4 {
                let y = xq[k].get_unchecked(i);
                let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
                let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
                sumf[k] += d6 * y.d * (hsum_i32(sumi[k]) - 32 * m) as f32;
            }
        }
        sumf
    }
}

/// Inner Q4_K kernel for the packed `vpmaddwd` variant (`T` is 1 or 4).
///
/// Packs two VNNI groups to i16 (`|lane| <= 7,680`) and scales with
/// `vpmaddwd`. Only `hsum_i32` of the accumulator is consumed, so the packed
/// lane order need not match AVX2. The single-activation path finishes every
/// `vpdpbusd` / pack first and applies the scales afterwards.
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
            let b = rp.add(i * 144);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let mut sumi = [_mm256_setzero_si256(); T];
            if T == 1 {
                let y = xq[0].get_unchecked(i);
                let mut packed = [_mm256_setzero_si256(); 4];
                for (j, slot) in packed.iter_mut().enumerate() {
                    let bits = loadu(b.add(16 + 32 * j));
                    let w0 = _mm256_and_si256(bits, m4);
                    let w1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                    let d0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, q8(y, 64 * j));
                    let d1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1, q8(y, 64 * j + 32));
                    *slot = _mm256_packs_epi32(d0, d1);
                }
                for (j, packed_j) in packed.iter().enumerate() {
                    let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                    let scaled = _mm256_madd_epi16(*packed_j, q4k_scale_pair(s0, s1));
                    sumi[0] = add_epi32_unfused(sumi[0], scaled);
                }
            } else {
                for j in 0..4 {
                    let bits = loadu(b.add(16 + 32 * j));
                    let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                    let w0 = _mm256_and_si256(bits, m4);
                    let w1 = _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4);
                    let scv = q4k_scale_pair(s0, s1);
                    for k in 0..T {
                        let y = xq[k].get_unchecked(i);
                        let scaled = vnni_pack_madd(w0, q8(y, 64 * j), w1, q8(y, 64 * j + 32), scv);
                        sumi[k] = add_epi32_unfused(sumi[k], scaled);
                    }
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

/// Inner Q4_K kernel for the FMA-scaled variant (`T` is 1 or 4).
///
/// Each VNNI group is converted to `f32`, scaled, and converted back to i32
/// before the integer accumulate. `|lane * sc| <= 7,680 * 63 = 483,840`, so
/// the `f32` product is exact and `_mm256_cvtps_epi32` recovers the i32.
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
unsafe fn dot_q4k_n_fma<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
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
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    sumi[k] = _mm256_add_epi32(sumi[k], vnni_fma_scale_1(w0, q8(y, 64 * j), s0));
                    sumi[k] = _mm256_add_epi32(sumi[k], vnni_fma_scale_1(w1, q8(y, 64 * j + 32), s1));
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

/// Inner Q5_K × one-activation kernel: FMA-scaled VNNI.
///
/// Eight FMA-scaled groups, split across two accumulators. Q5_K codes are in
/// `0..=31`, so `|lane| <= 4 * 31 * 128 = 15,872`, `|lane * sc| <= 999,936`,
/// four groups per accumulator `<= 3,999,744`, and the pair `<= 7,999,488 <
/// 2^24`.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes.
/// * `xq` - One Q8_K stream.
///
/// # Returns
///
/// The `f32` dot, reduced with the AVX2 `dot_q5k` `fmadd` + `hsum` order.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. `xq` must cover every
/// 176-byte block of `row`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q5k_fma(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let mut acc = _mm256_setzero_ps();
        let mut sumf = 0.0;
        let nb = xq.len().min(row.len() / 176);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 176);
            let y = xq.get_unchecked(i);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let qh = loadu(b.add(16));
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();
            let mut qh_s = qh;
            for j in 0..4 {
                let bits = loadu(b.add(48 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                acc0 = vnni_fmadd1(acc0, w0, q8(y, 64 * j), s0);
                acc1 = vnni_fmadd1(acc1, w1, q8(y, 64 * j + 32), s1);
                if j < 3 {
                    qh_s = _mm256_srli_epi16(qh_s, 2);
                }
            }
            let m = k4_min_dot(mn, y);
            let sumi = fma_lanes_to_i32(acc0, acc1);
            acc = _mm256_fmadd_ps(_mm256_set1_ps(y.d * d16_ptr(b)), _mm256_cvtepi32_ps(sumi), acc);
            sumf -= y.d * d16_ptr(b.add(2)) * m as f32;
        }
        hsum_ps(acc) + sumf
    }
}

/// Inner Q5_K × four-activation kernel: FMA-scaled VNNI.
///
/// # Arguments
///
/// * `row` - Packed Q5_K bytes.
/// * `xq` - Four Q8_K streams.
///
/// # Returns
///
/// Four `f32` dots with the AVX2 `dot4_q5k` float order.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k][i]` must
/// exist for every superblock index `i` walked from `row`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot4_q5k_fma(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        let (m4, m16) = (_mm256_set1_epi8(0x0F), _mm256_set1_epi8(16));
        let (mut acc, mut sumf) = ([_mm256_setzero_ps(); 4], [0f32; 4]);
        let nb = row.len() / 176;
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 176);
            let (sc, mn) = unpack_k4_sm_ptr(b.add(4));
            let qh = loadu(b.add(16));
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mut acc1 = [_mm256_setzero_ps(); 4];
            let mut qh_s = qh;
            for j in 0..4 {
                let bits = loadu(b.add(48 + 32 * j));
                let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                for k in 0..4 {
                    let y = xq[k].get_unchecked(i);
                    acc0[k] = vnni_fmadd1(acc0[k], w0, q8(y, 64 * j), s0);
                    acc1[k] = vnni_fmadd1(acc1[k], w1, q8(y, 64 * j + 32), s1);
                }
                if j < 3 {
                    qh_s = _mm256_srli_epi16(qh_s, 2);
                }
            }
            let (d, dm) = (d16_ptr(b), d16_ptr(b.add(2)));
            for k in 0..4 {
                let y = xq[k].get_unchecked(i);
                let m = k4_min_dot(mn, y);
                let sumi = fma_lanes_to_i32(acc0[k], acc1[k]);
                acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(y.d * d), _mm256_cvtepi32_ps(sumi), acc[k]);
                sumf[k] -= y.d * dm * m as f32;
            }
        }
        std::array::from_fn(|k| hsum_ps(acc[k]) + sumf[k])
    }
}

/// Inner Q6_K × one-activation kernel: packed `vpmaddwd`.
///
/// Q6_K codes are in `0..=63`, so `|lane| <= 4 * 63 * 128 = 32,256` and the
/// VNNI i32 lanes pack to i16 without saturation. Two groups are packed and
/// scaled with `vpmaddwd`; only `hsum_i32` of the accumulator is consumed.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes.
/// * `xq` - One Q8_K stream.
///
/// # Returns
///
/// The `f32` dot, including the `−32 * scale · bs` correction.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_pack(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = 0.0;
        let nb = xq.len().min(row.len() / 210);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 210);
            let y = xq.get_unchecked(i);
            let sc = (b.add(192) as *const [i8; 16]).read_unaligned();
            let mut packed = [_mm256_setzero_si256(); 4];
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
                    let d0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w[k0], q8(y, 128 * n + 32 * k0));
                    let d1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w[k0 + 1], q8(y, 128 * n + 32 * (k0 + 1)));
                    packed[2 * n + pair] = _mm256_packs_epi32(d0, d1);
                }
            }
            let mut sumi = _mm256_setzero_si256();
            for n in 0..2 {
                for pair in 0..2 {
                    let k0 = 2 * pair;
                    let g0 = 8 * n + 2 * k0;
                    let g1 = g0 + 2;
                    let scv = q6k_scale_pair(sc[g0] as i32, sc[g0 + 1] as i32, sc[g1] as i32, sc[g1 + 1] as i32);
                    sumi = add_epi32_unfused(sumi, _mm256_madd_epi16(packed[2 * n + pair], scv));
                }
            }
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
            let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
            let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
            sumf += d16_ptr(b.add(208)) * y.d * (hsum_i32(sumi) - 32 * m) as f32;
        }
        sumf
    }
}

/// Inner Q6_K × four-activation kernel: packed `vpmaddwd`.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes.
/// * `xq` - Four Q8_K streams.
///
/// # Returns
///
/// Four `f32` dots with the AVX2 `dot4_q6k` float order.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k][i]` must
/// exist for every superblock index `i` walked from `row`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot4_q6k_pack(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; 4];
        let nb = row.len() / 210;
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 210);
            let sc = (b.add(192) as *const [i8; 16]).read_unaligned();
            let mut sumi = [_mm256_setzero_si256(); 4];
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
                    for k in 0..4 {
                        let y = xq[k].get_unchecked(i);
                        let scaled = vnni_pack_madd(
                            w[k0],
                            q8(y, 128 * n + 32 * k0),
                            w[k0 + 1],
                            q8(y, 128 * n + 32 * (k0 + 1)),
                            scv,
                        );
                        sumi[k] = add_epi32_unfused(sumi[k], scaled);
                    }
                }
            }
            let d6 = d16_ptr(b.add(208));
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
            for k in 0..4 {
                let y = xq[k].get_unchecked(i);
                let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
                let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
                sumf[k] += d6 * y.d * (hsum_i32(sumi[k]) - 32 * m) as f32;
            }
        }
        sumf
    }
}

/// Inner Q6_K × one-activation kernel: FMA-scaled VNNI.
///
/// Each group is converted back to i32 after scaling. `|lane * sc|` is at
/// most `32,256 * 128 = 4,128,768 < 2^24`, so the per-group conversion is
/// exact. Summing eight groups in `f32` would exceed `2^24`.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes.
/// * `xq` - One Q8_K stream.
///
/// # Returns
///
/// The `f32` dot, including the `−32 * scale · bs` correction.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot_q6k_fma(row: &[u8], xq: &[Q8K]) -> f32 {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = 0.0;
        let nb = xq.len().min(row.len() / 210);
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 210);
            let y = xq.get_unchecked(i);
            let sc = (b.add(192) as *const [i8; 16]).read_unaligned();
            let mut sumi = _mm256_setzero_si256();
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
                    sumi = _mm256_add_epi32(sumi, vnni_fma_scale_q6(wk, q8(y, 128 * n + 32 * kk), sc[g] as i32, sc[g + 1] as i32));
                }
            }
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
            let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
            let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
            sumf += d16_ptr(b.add(208)) * y.d * (hsum_i32(sumi) - 32 * m) as f32;
        }
        sumf
    }
}

/// Inner Q6_K × four-activation kernel: FMA-scaled VNNI.
///
/// # Arguments
///
/// * `row` - Packed Q6_K bytes.
/// * `xq` - Four Q8_K streams.
///
/// # Returns
///
/// Four `f32` dots with the AVX2 `dot4_q6k` float order.
///
/// # Safety
///
/// The CPU must support `avx2`, `fma`, and `avxvnni`. Each `xq[k][i]` must
/// exist for every superblock index `i` walked from `row`.
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn dot4_q6k_fma(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
    unsafe {
        let m4 = _mm256_set1_epi8(0x0F);
        let mut sumf = [0f32; 4];
        let nb = row.len() / 210;
        let rp = row.as_ptr();
        for i in 0..nb {
            let b = rp.add(i * 210);
            let sc = (b.add(192) as *const [i8; 16]).read_unaligned();
            let mut sumi = [_mm256_setzero_si256(); 4];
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
                    for k in 0..4 {
                        let y = xq[k].get_unchecked(i);
                        sumi[k] = _mm256_add_epi32(sumi[k], vnni_fma_scale_q6(wk, q8(y, 128 * n + 32 * kk), lo, hi));
                    }
                }
            }
            let d6 = d16_ptr(b.add(208));
            let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
            for k in 0..4 {
                let y = xq[k].get_unchecked(i);
                let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
                let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
                sumf[k] += d6 * y.d * (hsum_i32(sumi[k]) - 32 * m) as f32;
            }
        }
        sumf
    }
}

/// 32 unsigned weights × 32 signed activations, scaled by uniform `s`.
///
/// `vpdpbusd` writes eight i32 lanes. Each lane fits in i16 for Q4_K / Q5_K
/// (`|lane| <= 15,872`). `_mm256_set1_epi32(s)` places `s` (`0..=63`) in the
/// low i16 of every 32-bit lane and 0 in the high i16, so
/// `_mm256_madd_epi16(dots, scale)` equals `lane * s` and keeps AVX2 order.
///
/// # Arguments
///
/// * `w` - 32 unsigned weight bytes.
/// * `q` - 32 signed activation bytes.
/// * `s` - Sub-block scale, `0..=63` for Q4_K / Q5_K.
///
/// # Returns
///
/// Eight i32 lanes, each equal to the VNNI dot times `s`.
///
/// # Safety
///
/// Requires `avx2` and `avxvnni`. `|lane|` must fit in i16.
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vnni_scale_1(w: __m256i, q: __m256i, s: i32) -> __m256i {
    let dots = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, q);
    _mm256_madd_epi16(dots, _mm256_set1_epi32(s))
}

/// 32 unsigned Q6_K weights × 32 signed activations, scaled by `lo` / `hi`.
///
/// Lanes 0..3 of the VNNI result are the first 16 weights (low 128 bits) and
/// lanes 4..7 the last 16. [`q6k_scale_lanes`] broadcasts those two i8 scales
/// with a zero high i16 so negative scales stay correct when a lane is also
/// negative.
///
/// # Arguments
///
/// * `w` - 32 unsigned weight bytes in `0..=63`.
/// * `q` - 32 signed activation bytes.
/// * `lo` - i8 scale of the first 16 weights.
/// * `hi` - i8 scale of the last 16 weights.
///
/// # Returns
///
/// Eight i32 lanes in AVX2 `udot32` order.
///
/// # Safety
///
/// Requires `avx2` and `avxvnni`. `|lane|` must fit in i16 (`<= 32,256`).
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vnni_scale_q6(w: __m256i, q: __m256i, lo: i32, hi: i32) -> __m256i {
    unsafe {
        let dots = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, q);
        _mm256_madd_epi16(dots, q6k_scale_lanes(lo, hi))
    }
}

/// Broadcasts Q6_K i8 scales into i32 lanes with a zero high i16.
///
/// `_mm256_set_m128i(hi, lo)` puts `lo` in YMM lanes 0..3 and `hi` in lanes
/// 4..7. Each scale is zero-extended from i16: a negative i8 such as `-5`
/// becomes `0x0000FFFB`, so the low i16 is `-5` and the high i16 is `0`.
///
/// Sign-extending with a raw `_mm_set1_epi32(-5)` would write `0xFFFFFFFB`.
/// `vpmaddwd` would then add `dots.high_i16 * (-1)`. That extra term is 0
/// when the VNNI lane is non-negative, but a negative lane has high i16
/// `-1`, and `(-1)*(-1) = +1`. Zero-extension is therefore required.
///
/// # Arguments
///
/// * `lo` - Scale of the first 16 weights, as a sign-extended i8.
/// * `hi` - Scale of the last 16 weights, as a sign-extended i8.
///
/// # Returns
///
/// Eight i32 lanes whose low i16 is the matching scale and whose high i16 is 0.
///
/// # Safety
///
/// Requires `avx2`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn q6k_scale_lanes(lo: i32, hi: i32) -> __m256i {
    let lo_z = i32::from(lo as i16 as u16);
    let hi_z = i32::from(hi as i16 as u16);
    _mm256_set_m128i(_mm_set1_epi32(hi_z), _mm_set1_epi32(lo_z))
}

/// 32 unsigned weights × 32 signed activations, FMA-scaled by uniform `s`.
///
/// VNNI writes eight i32 lanes (four products each). Those lanes match
/// `maddubs`+`madd` with a vector of ones. Converting them to `f32` is exact
/// (`|lane| <= 4 * 31 * 128 = 15,872` for Q5_K). Multiplying by an integer
/// scale and adding into `acc` with FMA stays exact while every lane of `acc`
/// remains an integer with magnitude `< 2^24` (16,777,216), the largest
/// integer that `f32` represents without rounding.
///
/// Q5_K: `|lane| <= 15,872`, scale `0..=63`, `|lane * sc| <= 999,936`. Four
/// groups in one accumulator stay `<= 3,999,744`; the pair of accumulators
/// sums to `<= 7,999,488 < 2^24`.
///
/// # Arguments
///
/// * `acc` - Eight `f32` lanes holding the running exact integer sum.
/// * `w` - 32 unsigned weight bytes.
/// * `q` - 32 signed activation bytes.
/// * `s` - Sub-block scale applied to every lane.
///
/// # Returns
///
/// `acc + cvt(dots) * s`, still eight exact integer-valued `f32` lanes.
///
/// # Safety
///
/// Requires `avx2`, `fma`, and `avxvnni`.
#[inline(always)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn vnni_fmadd1(acc: __m256, w: __m256i, q: __m256i, s: i32) -> __m256 {
    let dots = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, q);
    _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots), _mm256_set1_ps(s as f32), acc)
}

/// One VNNI group, FMA-scaled by uniform `s`, converted back to i32 lanes.
///
/// Used by the Q4_K `fma` variant. `|lane * s| <= 483,840 < 2^24`.
///
/// # Arguments
///
/// * `w` - 32 unsigned weight bytes.
/// * `q` - 32 signed activation bytes.
/// * `s` - Uniform sub-block scale.
///
/// # Returns
///
/// Eight i32 lanes equal to `dots * s`.
///
/// # Safety
///
/// Requires `avx2`, `fma`, and `avxvnni`.
#[inline(always)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn vnni_fma_scale_1(w: __m256i, q: __m256i, s: i32) -> __m256i {
    unsafe {
        let scaled = vnni_fmadd1(_mm256_setzero_ps(), w, q, s);
        _mm256_cvtps_epi32(scaled)
    }
}

/// One Q6_K VNNI group, FMA-scaled by `lo` / `hi`, converted back to i32.
///
/// `|lane * scale| <= 4,128,768 < 2^24`, so the conversion is exact.
///
/// # Arguments
///
/// * `w` - 32 unsigned weight bytes.
/// * `q` - 32 signed activation bytes.
/// * `lo` - Scale of the first 16 weights.
/// * `hi` - Scale of the last 16 weights.
///
/// # Returns
///
/// Eight i32 lanes in AVX2 order.
///
/// # Safety
///
/// Requires `avx2`, `fma`, and `avxvnni`.
#[inline(always)]
#[target_feature(enable = "avx2,fma,avxvnni")]
unsafe fn vnni_fma_scale_q6(w: __m256i, q: __m256i, lo: i32, hi: i32) -> __m256i {
    let dots = _mm256_cvtepi32_ps(_mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w, q));
    let scales = _mm256_cvtepi32_ps(_mm256_set_m128i(_mm_set1_epi32(hi), _mm_set1_epi32(lo)));
    _mm256_cvtps_epi32(_mm256_mul_ps(dots, scales))
}

/// Converts two exact integer-valued `f32` accumulators back to i32 lanes.
///
/// Each accumulator must hold values with magnitude `< 2^24`. The conversion
/// `_mm256_cvtps_epi32` is then exact, and the i32 add matches the AVX2
/// integer reduction. Used by the Q5_K FMA path, whose later float `fmadd`
/// is per-lane.
///
/// # Arguments
///
/// * `a` - First eight exact `f32` lanes.
/// * `b` - Second eight exact `f32` lanes.
///
/// # Returns
///
/// Eight i32 lane sums.
///
/// # Safety
///
/// Requires `avx2`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn fma_lanes_to_i32(a: __m256, b: __m256) -> __m256i {
    _mm256_add_epi32(_mm256_cvtps_epi32(a), _mm256_cvtps_epi32(b))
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
/// Sixteen i16 scales ready for `_mm256_madd_epi16`.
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
/// (scale `hi`). Packed `vpmaddwd` multiplies i16 lanes, so a negative i8
/// scale is sign-extended to i16 and is correct without the i32 zero-extend
/// that [`q6k_scale_lanes`] needs.
///
/// # Arguments
///
/// * `g0_lo` / `g0_hi` - i8 scales of the first group.
/// * `g1_lo` / `g1_hi` - i8 scales of the second group.
///
/// # Returns
///
/// Sixteen i16 scales ready for `_mm256_madd_epi16`.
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

/// Two VNNI 32-byte dots, packed to i16 and scaled with `vpmaddwd`.
///
/// `|lane| <= 32,256` for every K-quant in this module, so `_mm256_packs_epi32`
/// does not saturate. `vpmaddwd` then multiplies adjacent packed lanes by the
/// matching scales and writes i32. The lane order differs from AVX2, but
/// Q4_K and Q6_K only consume the horizontal sum.
///
/// # Arguments
///
/// * `w0` / `q0` - First 32-weight group and its activations.
/// * `w1` / `q1` - Second 32-weight group and its activations.
/// * `sc` - Sixteen i16 scales in packed order from [`q4k_scale_pair`] or
///   [`q6k_scale_pair`].
///
/// # Returns
///
/// Eight i32 partial sums whose horizontal sum equals the two scaled dots.
///
/// # Safety
///
/// Requires `avx2` and `avxvnni`.
#[inline(always)]
#[target_feature(enable = "avx2,avxvnni")]
unsafe fn vnni_pack_madd(w0: __m256i, q0: __m256i, w1: __m256i, q1: __m256i, sc: __m256i) -> __m256i {
    let d0 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w0, q0);
    let d1 = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w1, q1);
    _mm256_madd_epi16(_mm256_packs_epi32(d0, d1), sc)
}

/// `acc + v` as `vpaddd`, without fusing into `vpdpwssd`.
///
/// LLVM rewrites `vpaddd(acc, vpmaddwd(...))` to AVX-VNNI-INT16 `vpdpwssd`.
/// Dispatch in this module only checks `avxvnni`, so the fused form is not
/// portable. The empty asm barrier keeps the add as a separate instruction
/// and stays in a YMM register.
///
/// # Arguments
///
/// * `acc` - Running i32 accumulator.
/// * `v` - Newly scaled i32 lanes.
///
/// # Returns
///
/// Eight i32 lane sums.
///
/// # Safety
///
/// Requires `avx2`.
#[inline(always)]
#[target_feature(enable = "avx2")]
unsafe fn add_epi32_unfused(acc: __m256i, v: __m256i) -> __m256i {
    let mut out = acc;
    // SAFETY: `vpaddd` is AVX2; both operands stay in YMM registers.
    unsafe {
        core::arch::asm!(
            "vpaddd {out}, {out}, {v}",
            out = inout(ymm_reg) out,
            v = in(ymm_reg) v,
            options(pure, nomem, nostack),
        );
    }
    out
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
/// Used by the Q5_K kernels so the float reduction order stays bit-identical.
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use half::f16;

    /// One-activation K-quant kernel.
    type Dot1 = fn(&[u8], &[Q8K]) -> f32;
    /// Four-activation K-quant kernel.
    type Dot4 = fn(&[u8], [&[Q8K]; 4]) -> [f32; 4];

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
        row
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
                GgmlType::Q5K => match variant {
                    VnniVariant::Madd => dot_q5k_madd(row, xq),
                    VnniVariant::Pack | VnniVariant::Fma => dot_q5k_fma(row, xq),
                },
                GgmlType::Q6K => match variant {
                    VnniVariant::Madd => dot_q6k_madd(row, xq),
                    VnniVariant::Pack => dot_q6k_pack(row, xq),
                    VnniVariant::Fma => dot_q6k_fma(row, xq),
                },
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
                GgmlType::Q5K => match variant {
                    VnniVariant::Madd => dot4_q5k_madd(row, xq),
                    VnniVariant::Pack | VnniVariant::Fma => dot4_q5k_fma(row, xq),
                },
                GgmlType::Q6K => match variant {
                    VnniVariant::Madd => dot4_q6k_madd(row, xq),
                    VnniVariant::Pack => dot4_q6k_pack(row, xq),
                    VnniVariant::Fma => dot4_q6k_fma(row, xq),
                },
                _ => unreachable!(),
            }
        }
    }

    /// Bit-exact AVX2 parity and scalar closeness for Q4_K / Q5_K / Q6_K.
    ///
    /// Covers 1/4/16/32 superblocks, random payloads, min/max i8 activations,
    /// zero scales, and negative scales. The public entry points use the
    /// process default (`madd` unless `STRATA_AVXVNNI_VARIANT` is set).
    #[test]
    fn avx_vnni_kquant_matches_avx2_and_scalar() {
        if !vnni_ready() {
            return;
        }
        let cases: &[(GgmlType, Dot1, Dot1, Dot1, Dot4, Dot4)] = &[
            (GgmlType::Q4K, dot_q4k, super::super::avx2::dot_q4k, super::super::dot_q4k, dot4_q4k, super::super::avx2::dot4_q4k),
            (GgmlType::Q5K, dot_q5k, super::super::avx2::dot_q5k, super::super::dot_q5k, dot4_q5k, super::super::avx2::dot4_q5k),
            (GgmlType::Q6K, dot_q6k, super::super::avx2::dot_q6k, super::super::dot_q6k, dot4_q6k, super::super::avx2::dot4_q6k),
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
                        assert_parity(&tag, vnni(&row, xq), avx2(&row, xq), scalar(&row, xq));
                    }
                    let refs = [&streams[0][..], &streams[1][..], &streams[2][..], &streams[3][..]];
                    let got4 = vnni4(&row, refs);
                    let want4 = avx24(&row, refs);
                    for k in 0..4 {
                        let tag = format!("{ty:?} dot4 nb={nb} mode={scale_mode} k={k}");
                        assert_parity(&tag, got4[k], want4[k], scalar(&row, refs[k]));
                        assert_eq!(got4[k].to_bits(), vnni(&row, refs[k]).to_bits(), "{tag} vs vnni1");
                    }
                }
            }
        }
    }

    /// All-max codes, scales, and ±128 activations stay bit-exact with AVX2.
    ///
    /// This is the adversarial case for the i16 lane bound (`|lane| <= 32,256`)
    /// and for the FMA `2^24` bound on the older Q5_K path.
    #[test]
    fn avx_vnni_kquant_max_magnitude_matches_avx2() {
        if !vnni_ready() {
            return;
        }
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
                    assert_parity(&tag, vnni(&row, &xq), avx2(&row, &xq), scalar(&row, &xq));
                }
            }
        }
    }

    /// Packed and FMA variants stay bit-exact with AVX2, including Q6_K
    /// negative scales against `-128` activations (the sign-extend trap).
    #[test]
    fn avx_vnni_kquant_legacy_variants_match_avx2() {
        if !vnni_ready() {
            return;
        }
        let variants = [VnniVariant::Madd, VnniVariant::Pack, VnniVariant::Fma];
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
                        // SAFETY: `vnni_ready` checked `avxvnni`.
                        let got = unsafe { dot_variant(ty, &row, xq, variant) };
                        let tag = format!("{variant:?} {ty:?} mode={scale_mode} stream={si}");
                        assert_parity(&tag, got, avx2(&row, xq), scalar(&row, xq));
                    }
                    let refs = [&streams[0][..], &streams[1][..], &streams[2][..], &streams[3][..]];
                    // SAFETY: `vnni_ready` checked `avxvnni`.
                    let got4 = unsafe { dot4_variant(ty, &row, refs, variant) };
                    for k in 0..4 {
                        let tag = format!("{variant:?} {ty:?} dot4 mode={scale_mode} k={k}");
                        // SAFETY: `vnni_ready` checked `avxvnni`.
                        let one = unsafe { dot_variant(ty, &row, refs[k], variant) };
                        assert_parity(&tag, got4[k], avx2(&row, refs[k]), scalar(&row, refs[k]));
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
                            assert_parity(&tag, got, avx2(&row, &xq), scalar(&row, &xq));
                        }
                    }
                }
            }
        }
    }

    /// Times AVX-VNNI against AVX2 on realistic MoE row shapes.
    ///
    /// Prints ns/row, GB/s, and the VNNI/AVX2 speedup. Ignored in the default
    /// test run; invoke with `--ignored --nocapture`. Honours
    /// `STRATA_AVXVNNI_VARIANT` so pack / fma / madd can be compared, and
    /// `STRATA_BENCH_AVX2_FIRST=1` to time the AVX2 kernel first.
    #[test]
    #[ignore]
    fn bench_avx_vnni_vs_avx2() {
        if !vnni_ready() {
            return;
        }
        const ROWS: usize = 256;
        const ITERS: usize = 8;
        let variant = vnni_variant();
        eprintln!("STRATA_AVXVNNI_VARIANT path = {variant:?}");
        for &(ty, cols) in &[(GgmlType::Q4K, 2048usize), (GgmlType::Q4K, 4096), (GgmlType::Q5K, 2048), (GgmlType::Q5K, 4096), (GgmlType::Q6K, 2048), (GgmlType::Q6K, 4096)] {
            let nb = cols / 256;
            let rb = ty.block_bytes() * nb;
            let mut rows = Vec::with_capacity(ROWS);
            for r in 0..ROWS {
                rows.push(packed_row(ty, nb, 0xC0FFEE ^ (r as u64) ^ cols as u64, 0));
            }
            let x1 = q8k_random(nb, 0x1111);
            let x4 = [q8k_random(nb, 0x2001), q8k_random(nb, 0x2002), q8k_random(nb, 0x2003), q8k_random(nb, 0x2004)];
            let x4s = [&x4[0][..], &x4[1][..], &x4[2][..], &x4[3][..]];
            let (vnni1, avx21, vnni4, avx24): (Dot1, Dot1, Dot4, Dot4) = match ty {
                GgmlType::Q4K => (dot_q4k, super::super::avx2::dot_q4k, dot4_q4k, super::super::avx2::dot4_q4k),
                GgmlType::Q5K => (dot_q5k, super::super::avx2::dot_q5k, dot4_q5k, super::super::avx2::dot4_q5k),
                GgmlType::Q6K => (dot_q6k, super::super::avx2::dot_q6k, dot4_q6k, super::super::avx2::dot4_q6k),
                _ => unreachable!(),
            };

            let time1 = |f: Dot1| {
                let t0 = std::time::Instant::now();
                let mut sink = 0f32;
                for _ in 0..ITERS {
                    for row in &rows {
                        sink += f(std::hint::black_box(row), std::hint::black_box(&x1));
                    }
                }
                std::hint::black_box(sink);
                t0.elapsed()
            };
            let time4 = |f: Dot4| {
                let t0 = std::time::Instant::now();
                let mut sink = 0f32;
                for _ in 0..ITERS {
                    for row in &rows {
                        let v = f(std::hint::black_box(row), std::hint::black_box(x4s));
                        sink += v[0] + v[1] + v[2] + v[3];
                    }
                }
                std::hint::black_box(sink);
                t0.elapsed()
            };

            let report = |label: &str, vnni: std::time::Duration, avx2: std::time::Duration, acts: usize| {
                let n = (ROWS * ITERS) as f64;
                let vnni_ns = vnni.as_secs_f64() * 1e9 / n;
                let avx2_ns = avx2.as_secs_f64() * 1e9 / n;
                let bytes = (rb + acts * nb * 256) as f64;
                let vnni_gbs = bytes / vnni_ns;
                let avx2_gbs = bytes / avx2_ns;
                eprintln!(
                    "{label} {ty:?} cols={cols}: vnni {vnni_ns:.1} ns/row ({vnni_gbs:.2} GB/s)  avx2 {avx2_ns:.1} ns/row ({avx2_gbs:.2} GB/s)  speedup {:.3}x",
                    avx2_ns / vnni_ns
                );
            };

            // Warm I-cache / branch predictors before the timed loops.
            let _ = vnni1(&rows[0], &x1);
            let _ = avx21(&rows[0], &x1);
            // `STRATA_BENCH_AVX2_FIRST=1` times AVX2 before VNNI so repeated
            // runs can alternate which kernel goes first.
            if std::env::var("STRATA_BENCH_AVX2_FIRST").as_deref() == Ok("1") {
                let avx2_d = time1(avx21);
                let vnni_d = time1(vnni1);
                report("dot ", vnni_d, avx2_d, 1);
                let avx2_d4 = time4(avx24);
                let vnni_d4 = time4(vnni4);
                report("dot4", vnni_d4, avx2_d4, 4);
            } else {
                report("dot ", time1(vnni1), time1(avx21), 1);
                report("dot4", time4(vnni4), time4(avx24), 4);
            }
        }
    }
}
