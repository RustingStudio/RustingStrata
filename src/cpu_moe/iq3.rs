//! CPU experts of IQ3_XXS, IQ3_S and IQ2_XXS files on an AVX2 CPU without AVX-512 (Ryzen 1000 to 5000, Core up to the 11th
//! generation), and read-ahead of weight rows for every type. Both are off unless asked for:
//!
//! - `STRATA_IQ3_FAST=1`: the signs and scales of a 256-weight block are unpacked together in vector registers instead of
//!   one table lookup per eight weights, the codebook is read with plain loads instead of a gather (slow on AMD), and two
//!   or three tokens of a draft check that share an expert unpack its rows once. The integer sums sit in the same lanes
//!   and are added in the same order as in `avx2`, so the results are the same bits.
//! - `STRATA_ROW_PF=BYTES`: ask for a weight row this many bytes before it is needed. The experts outside VRAM are cold
//!   memory, and a row is then on its way while the rows before it are computed. Reads nothing by itself.
//!
//! The read-ahead and the byte-spread of IQ3_S's ninth index bit follow ideas of Strata (`row_prefetch.hpp`,
//! `iq_avx2.cpp`, MIT, github.com/Niko1221/Strata).

use super::Q8K;
use std::sync::OnceLock;

/// `STRATA_ROW_PF`: how far ahead weight rows are requested, in bytes (0: off).
pub(crate) fn row_ahead() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| std::env::var("STRATA_ROW_PF").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0).min(1 << 20))
}

/// Request the `len` bytes at `data[at + ahead..]`. An address past the matrix is not an error: a prefetch cannot fault.
#[inline(always)]
pub(crate) fn ahead(data: &[u8], at: usize, len: usize, ahead: usize) {
    if ahead == 0 { return; }
    #[cfg(target_arch = "x86_64")]
    {
        let p = data.as_ptr().wrapping_add(at + ahead) as usize;
        let mut line = p & !63;
        while line < p + len {
            unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(line as *const i8) };
            line += 64;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (data, at, len);
}

/// The first rows of a chunk, which no row before them has requested.
#[inline(always)]
pub(crate) fn ahead_first(data: &[u8], at: usize, rest: usize, distance: usize) {
    if distance > 0 { ahead(data, at, distance.min(rest), 1); }
}

pub(crate) type Dot<const N: usize> = fn(&[u8], [&[Q8K]; N]) -> [f32; N];

/// One weight row with the tokens that share its expert: four at a time, then three, two or one, each with one unpacking.
#[inline]
pub(crate) fn row_group<'a>(w: &[u8], xq: impl Fn(usize) -> &'a [Q8K], o: &mut [f32], scale: f32, dot: fn(&[u8], &[Q8K]) -> f32,
                            (dot2, dot3): (Dot<2>, Dot<3>), dot4: Option<Dot<4>>) {
    let mut j = 0;
    while let (Some(dot4), true) = (dot4, j + 4 <= o.len()) {
        for (o, v) in o[j..j + 4].iter_mut().zip(dot4(w, [xq(j), xq(j + 1), xq(j + 2), xq(j + 3)])) { *o = v * scale; }
        j += 4;
    }
    match o.len() - j {
        0 => {}
        1 => o[j] = dot(w, xq(j)) * scale,
        2 => for (o, v) in o[j..].iter_mut().zip(dot2(w, [xq(j), xq(j + 1)])) { *o = v * scale; },
        3 => for (o, v) in o[j..].iter_mut().zip(dot3(w, [xq(j), xq(j + 1), xq(j + 2)])) { *o = v * scale; },
        _ => for (j, o) in o.iter_mut().enumerate().skip(j) { *o = dot(w, xq(j)) * scale; },
    }
}

#[cfg(not(target_feature = "avx2"))]
mod kernels {
    use super::*;
    use crate::quant::GgmlType;
    pub(crate) fn dot(_ty: GgmlType) -> Option<fn(&[u8], &[Q8K]) -> f32> { None }
    pub(crate) fn dot4(_ty: GgmlType) -> Option<Dot<4>> { None }
    pub(crate) fn dot23(_ty: GgmlType) -> Option<(Dot<2>, Dot<3>)> { None }
}
pub(crate) use kernels::{dot, dot23, dot4};

#[cfg(target_feature = "avx2")]
mod kernels {
    use super::*;
    use crate::quant::{GgmlType, tables::*};
    use std::arch::x86_64::*;

    fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("STRATA_IQ3_FAST").as_deref() == Ok("1") && std::env::var_os("STRATA_SCALAR").is_none()
            && !super::super::avx2::has_avx512_vl())
    }

    /// AMD runs a gather as a few dozen micro-operations; IQ3_S's own kernel is built on one.
    fn amd() -> bool {
        static AMD: OnceLock<bool> = OnceLock::new();
        *AMD.get_or_init(|| {
            let id = __cpuid(0);
            [id.ebx, id.edx, id.ecx].map(u32::to_le_bytes) == [*b"Auth", *b"enti", *b"cAMD"] || std::env::var_os("STRATA_IQ3_FAST_ALL").is_some()
        })
    }

    pub(crate) fn dot(ty: GgmlType) -> Option<fn(&[u8], &[Q8K]) -> f32> {
        if !on() { return None; }
        match ty {
            GgmlType::IQ3XXS => Some(|w, x| iq3xxs(w, [x])[0]),
            GgmlType::IQ2XXS => Some(|w, x| iq2xxs(w, [x])[0]),
            GgmlType::IQ3S if amd() => Some(|w, x| iq3s(w, [x])[0]),
            _ => None,
        }
    }
    pub(crate) fn dot4(ty: GgmlType) -> Option<Dot<4>> {
        if !on() { return None; }
        match ty {
            GgmlType::IQ3XXS => Some(iq3xxs::<4>), GgmlType::IQ2XXS => Some(iq2xxs::<4>), GgmlType::IQ3S if amd() => Some(iq3s::<4>),
            _ => None,
        }
    }
    /// Two and three tokens that read the same expert (a draft check): one unpacking instead of one a token.
    pub(crate) fn dot23(ty: GgmlType) -> Option<(Dot<2>, Dot<3>)> {
        if !on() { return None; }
        match ty {
            GgmlType::IQ3XXS => Some((iq3xxs::<2>, iq3xxs::<3>)), GgmlType::IQ2XXS => Some((iq2xxs::<2>, iq2xxs::<3>)),
            GgmlType::IQ3S if amd() => Some((iq3s::<2>, iq3s::<3>)),
            _ => None,
        }
    }

    #[inline(always)]
    unsafe fn scale(b: &[u8], d: f32) -> __m256 { unsafe { _mm256_set1_ps(half::f16::from_le_bytes([b[0], b[1]]).to_f32() * d) } }
    #[inline(always)]
    unsafe fn q8(y: &Q8K, i: usize) -> __m256i { unsafe { _mm256_loadu_si256(y.qs.as_ptr().add(i) as *const __m256i) } }
    /// Byte k of a 32-byte vector picks sign byte k / 8 of a word, then `bits()` its bit k % 8.
    #[inline(always)]
    unsafe fn spread() -> __m256i { unsafe { _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3) } }
    #[inline(always)]
    unsafe fn bits() -> __m256i { unsafe { _mm256_set1_epi64x(0x8040201008040201u64 as i64) } }
    /// All ones where the word's sign bit is set.
    #[inline(always)]
    unsafe fn negative(word: i32, spread: __m256i, bits: __m256i) -> __m256i { unsafe {
        _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(word), spread), bits), bits)
    } }
    /// Keeps the compiler from replacing the reads of a small table just stored from a vector by slower lane extracts.
    #[inline(always)]
    fn settle<T>(t: &mut T) { unsafe { std::arch::asm!("/* {0} */", in(reg) t, options(nostack, preserves_flags)) } }

    /// Eight words of four 7-bit sign fields and a 4-bit scale: the 32 sign bits of each word (the eighth bit of a field
    /// is its parity) and its scale `2 s + 1` in both halves.
    #[inline(always)]
    unsafe fn signs_scales(a: __m256i) -> ([i32; 8], [i32; 8]) { unsafe {
        let m = |v: i32| _mm256_set1_epi32(v);
        let x = _mm256_or_si256(
            _mm256_or_si256(_mm256_and_si256(a, m(0x7f)), _mm256_and_si256(_mm256_add_epi32(a, a), m(0x7f00))),
            _mm256_or_si256(_mm256_and_si256(_mm256_slli_epi32::<2>(a), m(0x7f0000)), _mm256_and_si256(_mm256_slli_epi32::<3>(a), m(0x7f000000))));
        let par = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, -128, -128, 0, -128, 0, 0, -128, -128, 0, 0, -128, 0, -128, -128, 0));
        let low = _mm256_set1_epi8(15);
        let p = _mm256_xor_si256(_mm256_shuffle_epi8(par, _mm256_and_si256(x, low)),
                                 _mm256_shuffle_epi8(par, _mm256_and_si256(_mm256_srli_epi16::<4>(x), low)));
        let (mut sg, mut sc) = ([0i32; 8], [0i32; 8]);
        _mm256_storeu_si256(sg.as_mut_ptr() as *mut __m256i, _mm256_or_si256(x, p));
        let s = _mm256_srli_epi32::<28>(a);
        let s = _mm256_add_epi32(s, s);
        _mm256_storeu_si256(sc.as_mut_ptr() as *mut __m256i, _mm256_or_si256(_mm256_or_si256(s, _mm256_slli_epi32::<16>(s)), m(0x00010001)));
        (sg, sc)
    } }

    /// One sub-block of 32 weights for `N` tokens: |w| times the signed activation, times the scale.
    #[inline(always)]
    unsafe fn apply<const N: usize>(sum: &mut [__m256i; N], grid: __m256i, neg: __m256i, sc: __m256i, xq: &[&[Q8K]; N], i: usize, at: usize) { unsafe {
        let one = _mm256_or_si256(neg, _mm256_set1_epi8(1));
        for k in 0..N {
            let x = q8(&xq[k][i], at);
            // The same value either way: `sign` is one step a token where the mask was made ±1 once.
            let x = if N == 1 { _mm256_sub_epi8(_mm256_xor_si256(x, neg), neg) } else { _mm256_sign_epi8(x, one) };
            sum[k] = _mm256_add_epi32(sum[k], _mm256_madd_epi16(_mm256_maddubs_epi16(grid, x), sc));
        }
    } }

    #[inline]
    fn iq3xxs<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] { unsafe {
        let (sp, bi) = (spread(), bits());
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(98).enumerate() {
            let (mut sg, sc) = signs_scales(_mm256_loadu_si256(b.as_ptr().add(66) as *const __m256i));
            settle(&mut sg);
            let mut sum = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let q = b.as_ptr().add(2 + 8 * ib);
                let g = |k: usize| *IQ3XXS_GRID.get_unchecked(*q.add(k) as usize) as i32;
                let grid = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                apply(&mut sum, grid, negative(sg[ib], sp, bi), _mm256_set1_epi32(sc[ib]), &xq, i, 32 * ib);
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(scale(b, xq[k][i].d), _mm256_cvtepi32_ps(sum[k]), acc[k]); }
        }
        acc.map(|a| 0.25 * super::super::avx2::hsum(a))
    } }

    /// IQ2_XXS: eight pairs of words, four codebook bytes and the same sign-and-scale word as IQ3_XXS.
    #[inline]
    fn iq2xxs<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] { unsafe {
        let (sp, bi) = (spread(), bits());
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(66).enumerate() {
            let p = b.as_ptr().add(2);
            let (v0, v1) = (_mm256_loadu_ps(p as *const f32), _mm256_loadu_ps(p.add(32) as *const f32));
            let odd = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_castps_si256(_mm256_shuffle_ps::<0b11_01_11_01>(v0, v1)));
            let (mut sg, sc) = signs_scales(odd);
            settle(&mut sg);
            let mut sum = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let q = p.add(8 * ib);
                let g = |k: usize| *IQ2XXS_GRID.get_unchecked(*q.add(k) as usize) as i64;
                let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                apply(&mut sum, grid, negative(sg[ib], sp, bi), _mm256_set1_epi32(sc[ib]), &xq, i, 32 * ib);
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(scale(b, xq[k][i].d), _mm256_cvtepi32_ps(sum[k]), acc[k]); }
        }
        acc.map(|a| 0.125 * super::super::avx2::hsum(a))
    } }

    #[inline]
    fn iq3s<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] { unsafe {
        let (sp, bi) = (spread(), bits());
        let word = |b: &[u8], i: usize| i32::from_le_bytes(b[i..i + 4].try_into().unwrap());
        let mut acc = [_mm256_setzero_ps(); N];
        for (i, b) in row.chunks_exact(110).enumerate() {
            // The 64 codebook indices of the block: eight low bits each, and the ninth from one bit of `qh`.
            let mut ix = [0u16; 64];
            for h in 0..2 {
                // Quarters swapped first, so that the two unpacks give the indices in order.
                let lo = _mm256_permute4x64_epi64::<0xD8>(_mm256_loadu_si256(b.as_ptr().add(2 + 32 * h) as *const __m256i));
                let hi = _mm256_permute4x64_epi64::<0xD8>(_mm256_shuffle_epi8(_mm256_set1_epi32(word(b, 66 + 4 * h)), sp));
                let hi = _mm256_min_epu8(_mm256_and_si256(hi, bi), _mm256_set1_epi8(1));
                let p = ix.as_mut_ptr().add(32 * h) as *mut __m256i;
                _mm256_storeu_si256(p, _mm256_unpacklo_epi8(lo, hi));
                _mm256_storeu_si256(p.add(1), _mm256_unpackhi_epi8(lo, hi));
            }
            settle(&mut ix);
            let mut sum = [_mm256_setzero_si256(); N];
            for ib in 0..8 {
                let q = &ix[8 * ib..8 * ib + 8];
                let g = |k: usize| *IQ3S_GRID.get_unchecked(*q.get_unchecked(k) as usize) as i32;
                let grid = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                let ls = _mm256_set1_epi16(2 * (b[106 + ib / 2] >> (4 * (ib % 2)) & 0xF) as i16 + 1);
                apply(&mut sum, grid, negative(word(b, 74 + 4 * ib), sp, bi), ls, &xq, i, 32 * ib);
            }
            for k in 0..N { acc[k] = _mm256_fmadd_ps(scale(b, xq[k][i].d), _mm256_cvtepi32_ps(sum[k]), acc[k]); }
        }
        acc.map(|a| super::super::avx2::hsum(a))
    } }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::cpu_moe::{avx2, quantize_q8k};

        /// Random rows of each type: every kernel above gives the bits of the engine's own AVX2 kernel, for one to four tokens.
        #[test]
        fn same_bits_as_the_avx2_kernels() {
            let mut seed = 0x2545F4914F6CDD1Du64;
            let mut next = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
            for (ty, bb) in [(GgmlType::IQ3XXS, 98usize), (GgmlType::IQ2XXS, 66), (GgmlType::IQ3S, 110)] {
                for blocks in [1usize, 2, 8] {
                    for _ in 0..200 {
                        let mut row: Vec<u8> = (0..blocks * bb).map(|_| next() as u8).collect();
                        for b in row.chunks_exact_mut(bb) { b[..2].copy_from_slice(&half::f16::from_f32(0.001 + (next() % 100) as f32 * 1e-4).to_le_bytes()); }
                        let xs: Vec<Vec<Q8K>> = (0..4).map(|_| quantize_q8k(&(0..blocks * 256).map(|_| (next() % 2001) as f32 * 1e-3 - 1.0).collect::<Vec<_>>())).collect();
                        let x: [&[Q8K]; 4] = std::array::from_fn(|k| &xs[k][..]);
                        let (want, one, two, three, four): (Vec<f32>, f32, [f32; 2], [f32; 3], [f32; 4]) = match ty {
                            GgmlType::IQ3XXS => (x.iter().map(|x| avx2::dot_iq3xxs(&row, x)).collect(), iq3xxs(&row, [x[0]])[0], iq3xxs(&row, [x[0], x[1]]), iq3xxs(&row, [x[0], x[1], x[2]]), iq3xxs(&row, x)),
                            GgmlType::IQ2XXS => (x.iter().map(|x| avx2::dot_iq2xxs(&row, x)).collect(), iq2xxs(&row, [x[0]])[0], iq2xxs(&row, [x[0], x[1]]), iq2xxs(&row, [x[0], x[1], x[2]]), iq2xxs(&row, x)),
                            _ => (x.iter().map(|x| avx2::dot_iq3s(&row, x)).collect(), iq3s(&row, [x[0]])[0], iq3s(&row, [x[0], x[1]]), iq3s(&row, [x[0], x[1], x[2]]), iq3s(&row, x)),
                        };
                        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
                        assert_eq!(one.to_bits(), want[0].to_bits(), "{} one token", ty.name());
                        assert_eq!(bits(&two), bits(&want[..2]), "{} two tokens", ty.name());
                        assert_eq!(bits(&three), bits(&want[..3]), "{} three tokens", ty.name());
                        assert_eq!(bits(&four), bits(&want), "{} four tokens", ty.name());
                    }
                }
            }
        }
    }
}
