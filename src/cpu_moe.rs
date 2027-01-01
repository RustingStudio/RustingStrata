//! Fast CPU routed-expert path: activations quantized to Q8_K or Q8_0 blocks, integer dot products per weight type
//! (ported from llama.cpp `ggml_vec_dot_*_q8_K_generic`, MIT License, ggml authors). Types without an integer
//! kernel fall back to f32 dequantization.
//!
//! On Intel CPUs with AVX-VNNI and without AVX-512VL, Q4_K / Q5_K / Q6_K decode
//! and prefill use the kernels in the private `avx_vnni` module. [`int_dot`],
//! [`int_dot4`], and [`rows_x8`] pick those kernels at run time.
//! `STRATA_NO_AVXVNNI=1` forces the stock AVX2 path for A/B tests on the same
//! binary. `calibrate` measures that switch and writes `avx_vnni` to the
//! calibration file when the CPU can run the kernels.

/// Reports whether this build and CPU can run the AVX-VNNI K-quant kernels.
///
/// Args:
///     None. Reads the compile-time AVX2 feature, CPUID, and `STRATA_SCALAR`.
///
/// Returns:
///     `true` when the binary has AVX2, the CPU reports `avxvnni`, AVX-512VL
///     is absent, and `STRATA_SCALAR` is unset. Process overrides such as
///     `STRATA_NO_AVXVNNI` are not included: `calibrate` uses this to decide
///     whether the on/off pass is meaningful.
pub fn avx_vnni_supported() -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        std::env::var_os("STRATA_SCALAR").is_none()
            && avx_vnni::cpu_has_avxvnni()
            && !avx2::has_avx512_vl()
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        false
    }
}

pub mod kquant_fma;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub(crate) mod mxfp4;
mod kprefill;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx_vnni;
pub(crate) mod partial_q8k;
pub(crate) mod q8o;
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
pub(crate) mod mxfp4_cols;
pub(crate) mod iq3;

pub use kquant_fma::KQuantAccumPolicy;

use crate::model::Model;
use crate::ops;
use crate::quant::{GgmlType, KVALUES_FP4, tables::*};
use crate::weights::Tensor;
use half::f16;
pub use q8o::{Q8OScratch, matmul_q8o, matmul_q8o_packed, matmul_q8o_with_scratch};
use rayon::prelude::*;

/// `bs` holds the sums of the 16 groups of 16 `qs`, for the min terms of Q2_K and Q4_K.
#[derive(Clone)]
#[cfg_attr(target_feature = "avx2", repr(C, align(32)))]
pub struct Q8K { qs: [i8; 256], bs: [i16; 16], d: f32 }

/// Signs of IQ2/IQ3 sub-blocks as ±1 bytes, indexed by the 7-bit sign field.
static SIGNS: [[i8; 8]; 128] = {
    let mut t = [[1i8; 8]; 128];
    let mut i = 0;
    while i < 128 {
        let mut j = 0;
        while j < 8 { if KSIGNS_IQ2XS[i] & (1 << j) != 0 { t[i][j] = -1; } j += 1; }
        i += 1;
    }
    t
};

/// Quantizes `x` in blocks of 256; a short last block is zero-padded (Q2_0 rows can hold 64 * k values).
pub fn quantize_q8k(x: &[f32]) -> Vec<Q8K> {
    x.chunks(256).map(quantize_q8k_block).collect()
}

pub(crate) fn quantize_q8k_block(b: &[f32]) -> Q8K {
    let mut pad;
    let b: &[f32; 256] = if let Ok(block) = b.try_into() { block } else {
        pad = [0.0; 256];
        pad[..b.len()].copy_from_slice(b);
        &pad
    };
    // The first value of largest magnitude.
    #[cfg(target_feature = "avx2")]
    let max = avx2::signed_peak(b);
    #[cfg(not(target_feature = "avx2"))]
    let max = {
        let amax = b.iter().fold(0f32, |m, &v| m.max(v.abs()));
        if amax == 0.0 { 0.0 } else { *b.iter().find(|v| v.abs() == amax).unwrap() }
    };
    if max == 0.0 { return Q8K { d: 0.0, qs: [0; 256], bs: [0; 16] }; }
    let is = -127.0 / max;
    let mut qs = [0i8; 256];
    #[cfg(target_feature = "avx2")]
    avx2::quant_block(is, b, &mut qs);
    #[cfg(not(target_feature = "avx2"))]
    for (q, &v) in qs.iter_mut().zip(b) { *q = ((is * v).round_ties_even() as i32).min(127) as i8; }
    #[cfg(target_feature = "avx2")]
    let bs = avx2::group_sums(&qs);
    #[cfg(not(target_feature = "avx2"))]
    let bs = std::array::from_fn(|i| qs[i * 16..i * 16 + 16].iter().map(|&v| v as i16).sum());
    Q8K { d: 1.0 / is, qs, bs }
}

fn d16(b: &[u8]) -> f32 { f16::from_le_bytes([b[0], b[1]]).to_f32() }

#[inline]
fn dot8(g: [u8; 8], s: &[i8; 8], q: &[i8]) -> i32 {
    (0..8).map(|j| g[j] as i32 * s[j] as i32 * q[j] as i32).sum()
}

fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(74).zip(xq) {
        let sc = &b[66..74];
        let mut bsum = 0i32;
        for ib in 0..8 {
            let mut s = [0i32; 2];
            for l in 0..4 {
                let o = 2 + 2 * (4 * ib + l);
                let q = u16::from_le_bytes([b[o], b[o + 1]]);
                s[l / 2] += dot8(IQ2XS_GRID[(q & 511) as usize].to_le_bytes(), &SIGNS[(q >> 9) as usize], &y.qs[32 * ib + 8 * l..]);
            }
            bsum += s[0] * (2 * (sc[ib] & 0xF) as i32 + 1) + s[1] * (2 * (sc[ib] >> 4) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    0.125 * sumf
}

fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(66).zip(xq) {
        let mut bsum = 0i32;
        for ib in 0..8 {
            let aux = u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap());
            let s: i32 = (0..4).map(|l| dot8(IQ2XXS_GRID[b[2 + 8 * ib + l] as usize].to_le_bytes(), &SIGNS[((aux >> (7 * l)) & 127) as usize], &y.qs[32 * ib + 8 * l..])).sum();
            bsum += s * (2 * (aux >> 28) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    0.125 * sumf
}

fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(82).zip(xq) {
        let (qs, signs, qh, sc) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let s: [i32; 2] = std::array::from_fn(|h| (2 * h..2 * h + 2).map(|l| {
                let g = IQ2S_GRID[qs[4 * ib + l] as usize | ((qh[ib] as usize) << (8 - 2 * l) & 0x300)].to_le_bytes();
                let sg: [i8; 8] = std::array::from_fn(|j| 1 - 2 * (signs[4 * ib + l] >> j & 1) as i8);
                dot8(g, &sg, &y.qs[32 * ib + 8 * l..])
            }).sum());
            bsum += s[0] * (2 * (sc[ib] & 0xF) as i32 + 1) + s[1] * (2 * (sc[ib] >> 4) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    0.125 * sumf
}

/// Dot of 8 IQ1 grid values (-1, 0, 1) with `q`.
fn dot1(g: u64, q: &[i8]) -> i32 { g.to_le_bytes().iter().zip(&q[..8]).map(|(&a, &b)| a as i8 as i32 * b as i32).sum() }

fn dot_iq1s(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(50).zip(xq) {
        let (mut s, mut s1) = (0i32, 0i32);
        for ib in 0..8 {
            let qh = u16::from_le_bytes([b[34 + 2 * ib], b[35 + 2 * ib]]) as usize;
            let ls = 2 * ((qh >> 12) & 7) as i32 + 1;
            s += ls * (0..4).map(|l| dot1(IQ1S_GRID[b[2 + 4 * ib + l] as usize | ((qh >> (3 * l)) & 7) << 8], &y.qs[32 * ib + 8 * l..])).sum::<i32>();
            s1 += ls * if qh & 0x8000 != 0 { -1 } else { 1 } * (y.bs[2 * ib] + y.bs[2 * ib + 1]) as i32;
        }
        sumf += d16(b) * y.d * (s as f32 + 0.125 * s1 as f32);
    }
    sumf
}

/// IQ1_M block scale: the top 4 bits of the four scale words.
fn iq1m_d(b: &[u8]) -> f32 {
    let sc = |i: usize| u16::from_le_bytes([b[48 + 2 * i], b[49 + 2 * i]]);
    f16::from_bits((sc(0) >> 12) | ((sc(1) >> 8) & 0xF0) | ((sc(2) >> 4) & 0xF00) | (sc(3) & 0xF000)).to_f32()
}

/// Scale of values 16 * (2 * ib + h)..+16 of an IQ1_M block.
fn iq1m_ls(b: &[u8], ib: usize, h: usize) -> i32 {
    2 * ((u16::from_le_bytes([b[48 + ib / 2 * 2], b[49 + ib / 2 * 2]]) >> (6 * (ib % 2) + 3 * h)) & 7) as i32 + 1
}

fn dot_iq1m(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(56).zip(xq) {
        let (mut s1, mut s2) = (0i32, 0i32);
        for ib in 0..8 {
            for l in 0..4 {
                let qh = b[32 + 2 * ib + l / 2] as usize >> (4 * (l % 2));
                let q = &y.qs[32 * ib + 8 * l..32 * ib + 8 * l + 8];
                let ls = iq1m_ls(b, ib, l / 2);
                s1 += ls * dot1(IQ1S_GRID[b[4 * ib + l] as usize | (qh & 7) << 8], q);
                s2 += ls * if qh & 8 != 0 { -1 } else { 1 } * q.iter().map(|&v| v as i32).sum::<i32>();
            }
        }
        sumf += iq1m_d(b) * y.d * (s1 as f32 + 0.125 * s2 as f32);
    }
    sumf
}

fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(98).zip(xq) {
        let (qs, gas) = (&b[2..66], &b[66..98]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let aux = u32::from_le_bytes(gas[4 * ib..4 * ib + 4].try_into().unwrap());
            let mut s = 0i32;
            for l in 0..4 {
                let g1 = IQ3XXS_GRID[qs[8 * ib + 2 * l] as usize].to_le_bytes();
                let g2 = IQ3XXS_GRID[qs[8 * ib + 2 * l + 1] as usize].to_le_bytes();
                let g = [g1[0], g1[1], g1[2], g1[3], g2[0], g2[1], g2[2], g2[3]];
                s += dot8(g, &SIGNS[((aux >> (7 * l)) & 127) as usize], &y.qs[32 * ib + 8 * l..]);
            }
            bsum += s * (2 * (aux >> 28) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    0.25 * sumf
}

fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(110).zip(xq) {
        let (qs, qh, signs, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
        let mut bsum = 0i32;
        for ib in 0..8 {
            let mut s = 0i32;
            for l in 0..4 {
                let g = |k: usize, sh: usize| IQ3S_GRID[(qs[8 * ib + 2 * l + k] as usize) | ((qh[ib] as usize) << sh & 256)].to_le_bytes();
                let (g1, g2) = (g(0, 8 - 2 * l), g(1, 7 - 2 * l));
                let g = [g1[0], g1[1], g1[2], g1[3], g2[0], g2[1], g2[2], g2[3]];
                let sg: [i8; 8] = std::array::from_fn(|j| if signs[4 * ib + l] >> j & 1 != 0 { -1 } else { 1 });
                s += dot8(g, &sg, &y.qs[32 * ib + 8 * l..]);
            }
            bsum += s * (2 * (sc[ib / 2] >> (4 * (ib % 2)) & 0xF) as i32 + 1);
        }
        sumf += d16(b) * y.d * bsum as f32;
    }
    sumf
}

fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(136).zip(xq) {
        let dd = d16(b) * y.d;
        let sh = u16::from_le_bytes([b[2], b[3]]);
        let (sl, qs) = (&b[4..8], &b[8..136]);
        for ib in 0..8 {
            let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
            let q8 = &y.qs[32 * ib..32 * ib + 32];
            let s: i32 = (0..16).map(|j| {
                let q = qs[16 * ib + j];
                q8[j] as i32 * KVALUES_IQ4NL[(q & 0xF) as usize] as i32 + q8[j + 16] as i32 * KVALUES_IQ4NL[(q >> 4) as usize] as i32
            }).sum();
            sumf += dd * (ls - 32) as f32 * s as f32;
        }
    }
    sumf
}

/// IQ4_NL: 32 values d * KVALUES_IQ4NL[q] per block, eight blocks per Q8_K block.
fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 {
    row.chunks_exact(18).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 8], i % 8 * 32);
        let s: i32 = (0..16).map(|j| {
            let q = b[2 + j];
            KVALUES_IQ4NL[(q & 0xF) as usize] as i32 * y.qs[o + j] as i32 + KVALUES_IQ4NL[(q >> 4) as usize] as i32 * y.qs[o + j + 16] as i32
        }).sum();
        d16(b) * y.d * s as f32
    }).sum()
}

/// NVFP4: 64 values per block in four sub-blocks of 16, each with its own UE4M3 scale; four blocks per Q8_K block.
fn dot_nvfp4(row: &[u8], xq: &[Q8K]) -> f32 {
    row.chunks_exact(36).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 4], i % 4 * 64);
        (0..4).map(|s| {
            let q8 = &y.qs[o + 16 * s..];
            let v: i32 = (0..8).map(|j| {
                let q = b[4 + 8 * s + j];
                KVALUES_FP4[(q & 0xF) as usize] as i32 * q8[j] as i32 + KVALUES_FP4[(q >> 4) as usize] as i32 * q8[j + 8] as i32
            }).sum();
            crate::quant::ue4m3(b[s]) * y.d * v as f32
        }).sum::<f32>()
    }).sum()
}

/// Sum over the 16 groups of 16 of `sc(group) * (a · q)`, written so the compiler vectorizes it.
#[inline(always)]
fn grouped(a: &[i8; 256], q: &[i8; 256], sc: impl Fn(usize) -> i32) -> i32 {
    (0..16).map(|j| sc(j) * (16 * j..16 * j + 16).map(|i| a[i] as i32 * q[i] as i32).sum::<i32>()).sum()
}

fn dot_q2k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(84).zip(xq) {
        let sc = &b[0..16];
        let mut a = [0i8; 256];
        for i in 0..256 { a[i] = (b[16 + 32 * (i / 128) + i % 32] >> (2 * (i / 32 % 4)) & 3) as i8; }
        let s = grouped(&a, &y.qs, |j| (sc[j] & 0xF) as i32);
        let m: i32 = (0..16).map(|j| (sc[j] >> 4) as i32 * y.bs[j] as i32).sum();
        sumf += y.d * d16(&b[80..]) * s as f32 - y.d * d16(&b[82..]) * m as f32;
    }
    sumf
}

fn dot_q3k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(110).zip(xq) {
        let (hm, sc) = (&b[0..32], crate::quant::q3k_scales(b));
        let mut a = [0i8; 256];
        for i in 0..256 {
            let k = i / 32 % 4 + 4 * (i / 128);
            a[i] = (b[32 + 32 * (i / 128) + i % 32] >> (2 * (k % 4)) & 3) as i8 - if hm[i % 32] >> k & 1 != 0 { 0 } else { 4 };
        }
        sumf += d16(&b[108..]) * y.d * grouped(&a, &y.qs, |j| sc[j] as i32 - 32) as f32;
    }
    sumf
}

/// Q2_0: 64 values (q - 1) * d with q in 0..4, four to a byte; four blocks per Q8_K block.
fn dot_q2_0(row: &[u8], xq: &[Q8K]) -> f32 {
    row.chunks_exact(18).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 4], i % 4 * 64);
        let s: i32 = (0..64).map(|j| (b[2 + j / 4] >> (2 * (j % 4)) & 3) as i32 * y.qs[o + j] as i32).sum();
        let m: i32 = y.bs[o / 16..o / 16 + 4].iter().map(|&v| v as i32).sum();
        d16(b) * y.d * (s - m) as f32
    }).sum()
}

/// TQ1_0: five base-3 trits per byte in qs, four in qh; values -1, 0, 1 times d.
fn dot_tq1_0(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(54).zip(xq) {
        let trit = |v: u8, n: usize| { const POW3: [u8; 5] = [1, 3, 9, 27, 81]; ((v.wrapping_mul(POW3[n]) as u16 * 3) >> 8) as i32 - 1 };
        let mut s = 0i32;
        for n in 0..5 { for m in 0..32 { s += trit(b[m], n) * y.qs[32 * n + m] as i32; } }
        for n in 0..5 { for m in 0..16 { s += trit(b[32 + m], n) * y.qs[160 + 16 * n + m] as i32; } }
        for n in 0..4 { for j in 0..4 { s += trit(b[48 + j], n) * y.qs[240 + 4 * n + j] as i32; } }
        sumf += d16(&b[52..]) * y.d * s as f32;
    }
    sumf
}

type AffineDot<const N: usize> = fn(&[u8], [&[Q8K]; N]) -> [f32; N];

/// Layout metadata selects the coefficient group width. Each decoder writes signed
/// integer codes and one scale and offset per group, without requantizing the weights.
macro_rules! affine_layouts {
    ($uniform:ident, $grouped:ident, $ty:expr) => {
        match $ty {
            GgmlType::PTQ1_0 => $uniform!(PTQ1_0, unpack_ptq1_0),
            GgmlType::PTQ1R => $uniform!(PTQ1R, unpack_ptq1r),
            GgmlType::TQ2_0 => $uniform!(TQ2_0, unpack_tq2_0),
            GgmlType::Q1_0 => $grouped!(Q1_0, 128, unpack_q1_0),
            GgmlType::PQ2_0 => $grouped!(PQ2_0, 128, unpack_q2_0),
            GgmlType::Q8_1 => $grouped!(Q8_1, 32, unpack_q8_1),
            GgmlType::Q8K => $grouped!(Q8K, 256, unpack_q8k),
            GgmlType::MXFP4 => $grouped!(MXFP4, 32, unpack_mxfp4),
            GgmlType::TQ1_0 => $grouped!(TQ1_0, 256, unpack_tq1_0),
            GgmlType::Q2_0 => $grouped!(Q2_0, 64, unpack_q2_0),
            GgmlType::Q2K => $grouped!(Q2K, 16, unpack_q2k),
            GgmlType::Q3K => $grouped!(Q3K, 16, unpack_q3k),
            GgmlType::Q4_0 => $grouped!(Q4_0, 32, unpack_q4_0),
            GgmlType::Q4_1 => $grouped!(Q4_1, 32, unpack_q4_1),
            GgmlType::Q4K => $grouped!(Q4K, 32, unpack_q4k),
            GgmlType::Q5_0 => $grouped!(Q5_0, 32, unpack_q5_0),
            GgmlType::Q5_1 => $grouped!(Q5_1, 32, unpack_q5_1),
            GgmlType::Q5K => $grouped!(Q5K, 32, unpack_q5k),
            GgmlType::Q6K => $grouped!(Q6K, 16, unpack_q6k),
            GgmlType::Q8_0 => $grouped!(Q8_0, 32, unpack_q8_0),
            GgmlType::IQ1S => $grouped!(IQ1S, 32, unpack_iq1s),
            GgmlType::IQ1M => $grouped!(IQ1M, 8, unpack_iq1m),
            GgmlType::IQ2XXS => $grouped!(IQ2XXS, 32, unpack_iq2xxs),
            GgmlType::IQ2XS => $grouped!(IQ2XS, 16, unpack_iq2xs),
            GgmlType::IQ2S => $grouped!(IQ2S, 16, unpack_iq2s),
            GgmlType::IQ3XXS => $grouped!(IQ3XXS, 32, unpack_iq3xxs),
            GgmlType::IQ3S => $grouped!(IQ3S, 32, unpack_iq3s),
            GgmlType::IQ4NL => $grouped!(IQ4NL, 32, unpack_iq4nl),
            GgmlType::IQ4XS => $grouped!(IQ4XS, 32, unpack_iq4xs),
            GgmlType::NVFP4 => $grouped!(NVFP4, 16, unpack_nvfp4),
            _ => None,
        }
    };
}

pub(crate) fn affine_block_elems(ty: GgmlType) -> Option<usize> {
    if !shared_int_by_default(ty) && !prefer_shared_int() {
        return None;
    }
    macro_rules! size {
        ($kind:ident, $($args:tt)*) => { Some(GgmlType::$kind.block_elems()) };
    }
    affine_layouts!(size, size, ty)
}

fn affine_dot1<const SIMD: bool>(ty: GgmlType) -> Option<fn(&[u8], &[Q8K]) -> f32> {
    #[cfg(target_feature = "avx2")]
    if SIMD && ty == GgmlType::MXFP4 { return Some(|row, x| avx2::dotn_mxfp4(row, [x])[0]); }
    macro_rules! uniform {
        ($kind:ident, $unpack:ident) => {
            Some(|row, x| affine_dot::<1, { GgmlType::$kind.block_bytes() }, { GgmlType::$kind.block_elems() }, SIMD>(row, [x], crate::quant::$unpack)[0])
        };
    }
    macro_rules! grouped {
        ($kind:ident, $group:literal, $unpack:ident) => {
            Some(|row, x| grouped_affine_dot::<1, { GgmlType::$kind.block_bytes() }, { GgmlType::$kind.block_elems() }, $group, SIMD>(
                row, [x], |b, codes, coeff| crate::quant::$unpack(b, |i, q, d, m| {
                    codes[i] = q;
                    if i % $group == 0 { coeff[i / $group] = (d, m); }
                    debug_assert_eq!(coeff[i / $group].0.to_bits(), d.to_bits());
                    debug_assert_eq!(coeff[i / $group].1.to_bits(), m.to_bits());
                }),
            )[0])
        };
    }
    affine_layouts!(uniform, grouped, ty)
}

fn affine_kernel<const N: usize, const SIMD: bool>(ty: GgmlType) -> Option<AffineDot<N>> {
    #[cfg(target_feature = "avx2")]
    if SIMD && ty == GgmlType::MXFP4 { return Some(avx2::dotn_mxfp4); }
    macro_rules! uniform {
        ($kind:ident, $unpack:ident) => {
            Some(|row, xs| affine_dot::<N, { GgmlType::$kind.block_bytes() }, { GgmlType::$kind.block_elems() }, SIMD>(row, xs, crate::quant::$unpack))
        };
    }
    macro_rules! grouped {
        ($kind:ident, $group:literal, $unpack:ident) => {
            Some(|row, xs| grouped_affine_dot::<N, { GgmlType::$kind.block_bytes() }, { GgmlType::$kind.block_elems() }, $group, SIMD>(
                row, xs, |b, codes, coeff| crate::quant::$unpack(b, |i, q, d, m| {
                    codes[i] = q;
                    if i % $group == 0 { coeff[i / $group] = (d, m); }
                    debug_assert_eq!(coeff[i / $group].0.to_bits(), d.to_bits());
                    debug_assert_eq!(coeff[i / $group].1.to_bits(), m.to_bits());
                }),
            ))
        };
    }
    affine_layouts!(uniform, grouped, ty)
}

#[inline(always)]
fn grouped_affine_dot<const N: usize, const BYTES: usize, const ELEMS: usize, const GROUP: usize, const SIMD: bool>(
    row: &[u8], xs: [&[Q8K]; N], unpack: impl Fn(&[u8], &mut [i16; ELEMS], &mut [(f32, f32); 32]),
) -> [f32; N] {
    const { assert!(ELEMS > 0 && 256 % ELEMS == 0 && ELEMS % GROUP == 0 && GROUP >= 8); }
    let mut out = [0.0; N];
    let mut codes = [0; ELEMS];
    let mut coeff = [(0.0, 0.0); 32];
    for (i, block) in row.chunks_exact(BYTES).enumerate() {
        unpack(block, &mut codes, &mut coeff);
        let start = i % (256 / ELEMS) * ELEMS;
        for (sum, x) in out.iter_mut().zip(xs) {
            let x = &x[i / (256 / ELEMS)];
            let mut block_sum = 0.0;
            for (g, (w, &(scale, offset))) in codes.chunks_exact(GROUP).zip(&coeff).enumerate() {
                let first = start + g * GROUP;
                let q = &x.qs[first..first + GROUP];
                #[cfg(target_feature = "avx2")]
                let dot = if SIMD { avx2::signed_codes_dot(w, q) } else { signed_codes_dot(w, q) };
                #[cfg(not(target_feature = "avx2"))]
                let dot = signed_codes_dot(w, q);
                let bias = if offset == 0.0 {
                    0.0
                } else {
                    let sum: i32 = if GROUP % 16 == 0 {
                        x.bs[first / 16..(first + GROUP) / 16].iter().map(|&v| v as i32).sum()
                    } else {
                        q.iter().map(|&v| v as i32).sum()
                    };
                    offset * sum as f32
                };
                block_sum += scale * dot as f32 + bias;
            }
            *sum += x.d * block_sum;
        }
    }
    out
}

#[inline(always)]
fn signed_codes_dot(w: &[i16], q: &[i8]) -> i32 {
    w.iter().zip(q).map(|(&w, &q)| w as i32 * q as i32).sum()
}

#[inline(always)]
fn affine_dot<const N: usize, const BYTES: usize, const ELEMS: usize, const SIMD: bool>(
    row: &[u8], xs: [&[Q8K]; N], unpack: impl Fn(&[u8], &mut [u8; ELEMS]) -> (f32, f32),
) -> [f32; N] {
    const { assert!(ELEMS > 0 && 256 % ELEMS == 0 && ELEMS % 16 == 0); }
    let mut out = [0.0; N];
    let mut codes = [0; ELEMS];
    for (i, block) in row.chunks_exact(BYTES).enumerate() {
        let (scale, offset) = unpack(block, &mut codes);
        let start = i % (256 / ELEMS) * ELEMS;
        for (sum, x) in out.iter_mut().zip(xs) {
            let x = &x[i / (256 / ELEMS)];
            let q: &[i8; ELEMS] = x.qs[start..start + ELEMS].try_into().unwrap();
            let dot = affine_codes_dot::<ELEMS, SIMD>(&codes, q);
            let bias_sum: i32 = x.bs[start / 16..(start + ELEMS) / 16].iter().map(|&v| v as i32).sum();
            *sum += x.d * (scale * dot as f32 + offset * bias_sum as f32);
        }
    }
    out
}

#[inline(always)]
fn affine_codes_dot<const N: usize, const SIMD: bool>(codes: &[u8; N], q: &[i8; N]) -> i32 {
    #[cfg(target_feature = "avx2")]
    if SIMD && N % 32 == 0 { return avx2::affine_codes_dot(codes, q); }

    let mut sums = [0i32; 16];
    for (codes, q) in codes.chunks_exact(16).zip(q.chunks_exact(16)) {
        for i in 0..16 { sums[i] += codes[i] as i32 * q[i] as i32; }
    }
    sums.iter().sum()
}

/// Q4_0 (`T` = 2, 18 bytes), Q4_1 (3, 20), Q5_0 (6, 22), Q5_1 (7, 24): block bytes, offset of the 32 high bits
/// (0 = none) and of the 16 bytes of nibbles.
const fn q4_layout(t: u8) -> (usize, usize, usize) { match t { 2 => (18, 0, 2), 3 => (20, 0, 4), 6 => (22, 2, 6), _ => (24, 4, 8) } }
/// The block's m in value = d * q + m (q the unsigned 4- or 5-bit code): its own for Q4_1 / Q5_1, -8 d or -16 d for
/// Q4_0 / Q5_0.
fn q4_min(t: u8, b: &[u8]) -> f32 { match t { 3 | 7 => d16(&b[2..]), 2 => -8.0 * d16(b), _ => -16.0 * d16(b) } }

/// Q4_0, Q4_1, Q5_0, Q5_1 (`q4_layout`): 32 values d * q + m per block, eight blocks per Q8_K block.
fn dot_q4<const T: u8>(row: &[u8], xq: &[Q8K]) -> f32 {
    let (bb, oh, oq) = q4_layout(T);
    row.chunks_exact(bb).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 8], i % 8 * 32);
        let (qh, qs) = if oh > 0 { (u32::from_le_bytes(b[oh..oh + 4].try_into().unwrap()), &b[oq..oq + 16]) } else { (0, &b[oq..oq + 16]) };
        let s: i32 = (0..16).map(|j| {
            let (l, h) = ((qs[j] & 0xF) as i32 | ((qh >> j) & 1) as i32 * 16, (qs[j] >> 4) as i32 | ((qh >> (j + 16)) & 1) as i32 * 16);
            l * y.qs[o + j] as i32 + h * y.qs[o + j + 16] as i32
        }).sum();
        y.d * (d16(b) * s as f32 + q4_min(T, b) * (y.bs[o / 16] as i32 + y.bs[o / 16 + 1] as i32) as f32)
    }).sum()
}

/// Q8_0: 32 values d * q per block, eight blocks per Q8_K block.
fn dot_q8_0(row: &[u8], xq: &[Q8K]) -> f32 {
    row.chunks_exact(34).enumerate().map(|(i, b)| {
        let (y, o) = (&xq[i / 8], i % 8 * 32);
        let s: i32 = (0..32).map(|j| b[2 + j] as i8 as i32 * y.qs[o + j] as i32).sum();
        d16(b) * y.d * s as f32
    }).sum()
}

fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(144).zip(xq) {
        let sm: [(u8, u8); 8] = std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
        let mut a = [0i8; 256];
        for i in 0..256 { a[i] = (b[16 + 32 * (i / 64) + i % 32] >> (4 * (i / 32 % 2)) & 0xF) as i8; }
        let s = grouped(&a, &y.qs, |j| sm[j / 2].0 as i32);
        let m: i32 = (0..8).map(|j| sm[j].1 as i32 * (y.bs[2 * j] + y.bs[2 * j + 1]) as i32).sum();
        sumf += d16(b) * y.d * s as f32 - d16(&b[2..]) * y.d * m as f32;
    }
    sumf
}

/// Q5_K: Q4_K plus a fifth bit per value from `qh` (bit 2 * (i / 64) + i / 32 % 2 of byte i % 32).
fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(176).zip(xq) {
        let sm: [(u8, u8); 8] = std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
        let mut a = [0i8; 256];
        for j in 0..4 {
            for l in 0..32 {
                let (q, h) = (b[48 + 32 * j + l], b[16 + l] >> (2 * j));
                a[64 * j + l] = (q & 0xF | (h & 1) << 4) as i8;
                a[64 * j + 32 + l] = (q >> 4 | (h & 2) << 3) as i8;
            }
        }
        let s = grouped(&a, &y.qs, |j| sm[j / 2].0 as i32);
        let m: i32 = (0..8).map(|j| sm[j].1 as i32 * (y.bs[2 * j] + y.bs[2 * j + 1]) as i32).sum();
        sumf += d16(b) * y.d * s as f32 - d16(&b[2..]) * y.d * m as f32;
    }
    sumf
}

fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 {
    let mut sumf = 0.0;
    for (b, y) in row.chunks_exact(210).zip(xq) {
        let mut a = [0i8; 256];
        for n in 0..2 {
            let (ql, qh, a) = (&b[64 * n..], &b[128 + 32 * n..], &mut a[128 * n..]);
            for l in 0..32 {
                a[l] = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i8 - 32;
                a[l + 32] = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8 - 32;
                a[l + 64] = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8 - 32;
                a[l + 96] = ((ql[l + 32] >> 4) | ((qh[l] >> 6) << 4)) as i8 - 32;
            }
        }
        let s: i32 = (0..16).map(|j| b[192 + j] as i8 as i32 * (16 * j..16 * j + 16).map(|i| a[i] as i32 * y.qs[i] as i32).sum::<i32>()).sum();
        sumf += d16(&b[208..]) * y.d * s as f32;
    }
    sumf
}

/// SSSE3 versions of `dot_q4k`, `dot_q5k` and `dot_q6k` for builds without AVX2 (x86-64 CPUs from before Haswell),
/// with `N` activations per row: each block is decoded once for all of them. pmaddubsw/pmaddwd sums are exact
/// integers, and the float steps are those of the scalar kernels in their order, so every result has their bits.
/// Picked where those kernels would be (`STRATA_SCALAR` in a build without AVX2). Tests build it wherever SSSE3 is
/// enabled: `target-cpu=native` on such a CPU, and x86-64-v2 or later (so x86-64-v3 builds too).
#[cfg(all(target_arch = "x86_64", target_feature = "ssse3", any(test, not(target_feature = "avx2"))))]
mod ssse3 {
    use super::{d16, Q8K};
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn ld(b: &[u8], o: usize) -> __m128i { unsafe { _mm_loadu_si128(b[o..o + 16].as_ptr() as *const __m128i) } }
    #[inline(always)]
    unsafe fn q8(y: &Q8K, o: usize) -> __m128i { unsafe { _mm_loadu_si128(y.qs[o..o + 16].as_ptr() as *const __m128i) } }
    #[inline(always)]
    unsafe fn hsum(v: __m128i) -> i32 { unsafe {
        let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
        _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01)))
    } }
    /// 16 unsigned codes (at most 63) times 16 activations, times `sc` (i16 lanes): four i32 lanes. The pair sums of
    /// pmaddubsw stay below 2 * 63 * 128, so they never saturate.
    #[inline(always)]
    unsafe fn udot16(w: __m128i, q: __m128i, sc: __m128i) -> __m128i { unsafe { _mm_madd_epi16(_mm_maddubs_epi16(w, q), sc) } }
    /// Bits k (and k + 1 when `mask` is 3) of each byte of `qh`, moved to bit 4.
    #[inline(always)]
    unsafe fn high(qh: __m128i, k: i32, mask: __m128i) -> __m128i { unsafe {
        _mm_slli_epi16(_mm_and_si128(_mm_srl_epi16(qh, _mm_cvtsi32_si128(k)), mask), 4)
    } }

    /// Q4_K (`HIGH` false) and Q5_K (`HIGH` true): 144 or 176 bytes a block.
    #[inline(always)]
    fn dotn_q45k<const N: usize, const HIGH: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let (bb, qs) = if HIGH { (176, 48) } else { (144, 16) };
        let mut sumf = [0.0f32; N];
        unsafe {
            let (m4, one) = (_mm_set1_epi8(0xF), _mm_set1_epi8(1));
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let sm: [(u8, u8); 8] = std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
                let qh = if HIGH { [ld(b, 16), ld(b, 32)] } else { [_mm_setzero_si128(); 2] };
                let mut acc = [_mm_setzero_si128(); N];
                for j in 0..4 {
                    let (s0, s1) = (_mm_set1_epi16(sm[2 * j].0 as i16), _mm_set1_epi16(sm[2 * j + 1].0 as i16));
                    for h in 0..2 {
                        let bits = ld(b, qs + 32 * j + 16 * h);
                        let mut lo = _mm_and_si128(bits, m4);
                        let mut hi = _mm_and_si128(_mm_srli_epi16(bits, 4), m4);
                        if HIGH {
                            lo = _mm_or_si128(lo, high(qh[h], 2 * j as i32, one));
                            hi = _mm_or_si128(hi, high(qh[h], 2 * j as i32 + 1, one));
                        }
                        for (a, x) in acc.iter_mut().zip(xs) {
                            *a = _mm_add_epi32(*a, udot16(lo, q8(&x[i], 64 * j + 16 * h), s0));
                            *a = _mm_add_epi32(*a, udot16(hi, q8(&x[i], 64 * j + 32 + 16 * h), s1));
                        }
                    }
                }
                for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) {
                    let y = &x[i];
                    let s = hsum(a);
                    let m: i32 = (0..8).map(|j| sm[j].1 as i32 * (y.bs[2 * j] + y.bs[2 * j + 1]) as i32).sum();
                    *f += d16(b) * y.d * s as f32 - d16(&b[2..]) * y.d * m as f32;
                }
            }
        }
        sumf
    }

    #[inline(always)]
    fn dotn_q6k<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut sumf = [0.0f32; N];
        unsafe {
            let (m4, m2) = (_mm_set1_epi8(0xF), _mm_set1_epi8(3));
            for (i, b) in row.chunks_exact(210).enumerate() {
                let mut acc = [_mm_setzero_si128(); N];
                let mut off = [0i32; N];
                for n in 0..2 {
                    for h in 0..2 {
                        let (l0, l1, qh) = (ld(b, 64 * n + 16 * h), ld(b, 64 * n + 32 + 16 * h), ld(b, 128 + 32 * n + 16 * h));
                        // Codes 0..63 (the scalar kernel's value + 32) of values 128 n + 32 k + 16 h ..+16.
                        let w = [
                            _mm_or_si128(_mm_and_si128(l0, m4), high(qh, 0, m2)),
                            _mm_or_si128(_mm_and_si128(l1, m4), high(qh, 2, m2)),
                            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0, 4), m4), high(qh, 4, m2)),
                            _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1, 4), m4), high(qh, 6, m2)),
                        ];
                        for (k, w) in w.into_iter().enumerate() {
                            let e = 128 * n + 32 * k + 16 * h;
                            let sc = b[192 + e / 16] as i8 as i16;
                            let scv = _mm_set1_epi16(sc);
                            for ((a, o), x) in acc.iter_mut().zip(off.iter_mut()).zip(xs) {
                                *a = _mm_add_epi32(*a, udot16(w, q8(&x[i], e), scv));
                                *o += 32 * sc as i32 * x[i].bs[e / 16] as i32;
                            }
                        }
                    }
                }
                for (((f, a), o), x) in sumf.iter_mut().zip(acc).zip(off).zip(xs) {
                    *f += d16(&b[208..]) * x[i].d * (hsum(a) - o) as f32;
                }
            }
        }
        sumf
    }

    pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q45k::<1, false>(row, [xq])[0] }
    pub fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q45k::<1, true>(row, [xq])[0] }
    pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q6k::<1>(row, [xq])[0] }
    pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q45k::<4, false>(row, xq) }
    pub fn dot4_q5k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q45k::<4, true>(row, xq) }
    pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q6k::<4>(row, xq) }

    // IQ types. The products are formed as |w| times the activation with w's sign (pmaddubsw takes one unsigned
    // operand): grid values are at most 62 and |KVALUES_IQ4NL| at most 127, so the pair sums stay below 2 * 127 * 127.

    /// Sum of 16 signed weights `w` times 16 activations `q`, times `sc`, as four i32 lanes.
    #[inline(always)]
    unsafe fn sdot16(w: __m128i, q: __m128i, sc: __m128i) -> __m128i { unsafe {
        _mm_madd_epi16(_mm_maddubs_epi16(_mm_abs_epi8(w), _mm_sign_epi8(q, w)), sc)
    } }
    /// Sum of 16 unsigned grid values `g` with ±1 signs `s`, times 16 activations `q`, times `sc`.
    #[inline(always)]
    unsafe fn gdot16(g: __m128i, s: __m128i, q: __m128i, sc: __m128i) -> __m128i { unsafe {
        _mm_madd_epi16(_mm_maddubs_epi16(g, _mm_sign_epi8(q, s)), sc)
    } }
    #[inline(always)]
    fn signs8(k: usize) -> i64 { i64::from_le_bytes(super::SIGNS[k].map(|v| v as u8)) }
    #[inline(always)]
    unsafe fn pair(lo: u64, hi: u64) -> __m128i { unsafe { _mm_set_epi64x(hi as i64, lo as i64) } }

    #[inline(always)]
    fn dotn_iq4nl<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        // `dot_iq4nl` adds its blocks with `Iterator::sum`, which starts from -0.0.
        let mut sumf = [-0.0f32; N];
        unsafe {
            let (kv, m4, one) = (_mm_loadu_si128(super::KVALUES_IQ4NL.as_ptr() as *const __m128i), _mm_set1_epi8(0xF), _mm_set1_epi16(1));
            for (i, b) in row.chunks_exact(18).enumerate() {
                let bits = ld(b, 2);
                let (lo, hi) = (_mm_shuffle_epi8(kv, _mm_and_si128(bits, m4)), _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)));
                for (f, x) in sumf.iter_mut().zip(xs) {
                    let (y, o) = (&x[i / 8], i % 8 * 32);
                    let s = hsum(_mm_add_epi32(sdot16(lo, q8(y, o), one), sdot16(hi, q8(y, o + 16), one)));
                    *f += d16(b) * y.d * s as f32;
                }
            }
        }
        sumf
    }

    #[inline(always)]
    fn dotn_iq4xs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut sumf = [0.0f32; N];
        unsafe {
            let (kv, m4, one) = (_mm_loadu_si128(super::KVALUES_IQ4NL.as_ptr() as *const __m128i), _mm_set1_epi8(0xF), _mm_set1_epi16(1));
            for (i, b) in row.chunks_exact(136).enumerate() {
                let d = d16(b);
                let sh = u16::from_le_bytes([b[2], b[3]]);
                for ib in 0..8 {
                    let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let bits = ld(b, 8 + 16 * ib);
                    let (lo, hi) = (_mm_shuffle_epi8(kv, _mm_and_si128(bits, m4)), _mm_shuffle_epi8(kv, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)));
                    for (f, x) in sumf.iter_mut().zip(xs) {
                        let y = &x[i];
                        let s = hsum(_mm_add_epi32(sdot16(lo, q8(y, 32 * ib), one), sdot16(hi, q8(y, 32 * ib + 16), one)));
                        *f += d * y.d * (ls - 32) as f32 * s as f32;
                    }
                }
            }
        }
        sumf
    }

    #[inline(always)]
    fn dotn_iq2xxs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut sumf = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(66).enumerate() {
                let mut acc = [_mm_setzero_si128(); N];
                for ib in 0..8 {
                    let aux = u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap());
                    let sc = _mm_set1_epi16((2 * (aux >> 28) + 1) as i16);
                    let gs: [(__m128i, __m128i); 2] = std::array::from_fn(|h| {
                        let (l0, l1) = (2 * h, 2 * h + 1);
                        (pair(super::IQ2XXS_GRID[b[2 + 8 * ib + l0] as usize], super::IQ2XXS_GRID[b[2 + 8 * ib + l1] as usize]),
                         _mm_set_epi64x(signs8(((aux >> (7 * l1)) & 127) as usize), signs8(((aux >> (7 * l0)) & 127) as usize)))
                    });
                    for (a, x) in acc.iter_mut().zip(xs) {
                        for (h, &(g, sg)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), sc)); }
                    }
                }
                for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
            }
        }
        sumf.map(|f| 0.125 * f)
    }

    #[inline(always)]
    fn dotn_iq2xs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut sumf = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(74).enumerate() {
                let mut acc = [_mm_setzero_si128(); N];
                for ib in 0..8 {
                    let sc = b[66 + ib];
                    let gs: [(__m128i, __m128i, __m128i); 2] = std::array::from_fn(|h| {
                        let q = |l: usize| { let o = 2 + 2 * (4 * ib + l); u16::from_le_bytes([b[o], b[o + 1]]) };
                        let (q0, q1) = (q(2 * h), q(2 * h + 1));
                        (pair(super::IQ2XS_GRID[(q0 & 511) as usize], super::IQ2XS_GRID[(q1 & 511) as usize]),
                         _mm_set_epi64x(signs8((q1 >> 9) as usize), signs8((q0 >> 9) as usize)),
                         _mm_set1_epi16((2 * (if h == 0 { sc & 0xF } else { sc >> 4 }) + 1) as i16))
                    });
                    for (a, x) in acc.iter_mut().zip(xs) {
                        for (h, &(g, sg, s)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), s)); }
                    }
                }
                for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
            }
        }
        sumf.map(|f| 0.125 * f)
    }

    #[inline(always)]
    fn dotn_iq3xxs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut sumf = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(98).enumerate() {
                let (qs, gas) = (&b[2..66], &b[66..98]);
                let mut acc = [_mm_setzero_si128(); N];
                for ib in 0..8 {
                    let aux = u32::from_le_bytes(gas[4 * ib..4 * ib + 4].try_into().unwrap());
                    let sc = _mm_set1_epi16((2 * (aux >> 28) + 1) as i16);
                    let gs: [(__m128i, __m128i); 2] = std::array::from_fn(|h| {
                        let g = |k: usize| super::IQ3XXS_GRID[qs[8 * ib + 4 * h + k] as usize] as i32;
                        let (l0, l1) = (2 * h, 2 * h + 1);
                        (_mm_set_epi32(g(3), g(2), g(1), g(0)),
                         _mm_set_epi64x(signs8(((aux >> (7 * l1)) & 127) as usize), signs8(((aux >> (7 * l0)) & 127) as usize)))
                    });
                    for (a, x) in acc.iter_mut().zip(xs) {
                        for (h, &(g, sg)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), sc)); }
                    }
                }
                for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
            }
        }
        sumf.map(|f| 0.25 * f)
    }

    /// ±1 bytes from the bits of two sign bytes (bit j of `lo` for lanes 0..8, of `hi` for lanes 8..16; set is -1).
    #[inline(always)]
    unsafe fn bit_signs(lo: u8, hi: u8) -> __m128i { unsafe {
        let bits = _mm_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let v = _mm_shuffle_epi8(_mm_cvtsi32_si128(lo as i32 | (hi as i32) << 8), _mm_set_epi64x(0x0101_0101_0101_0101, 0));
        _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(v, bits), bits), _mm_set1_epi8(1))
    } }

    #[inline(always)]
    fn dotn_q2_0<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        // `dot_q2_0` adds its blocks with `Iterator::sum`, which starts from -0.0.
        let mut sumf = [-0.0f32; N];
        unsafe {
            let (m3, one) = (_mm_set1_epi8(3), _mm_set1_epi16(1));
            for (i, b) in row.chunks_exact(18).enumerate() {
                // Byte k holds values 4k..4k+4: split the four 2-bit fields, then interleave them back into order.
                let bits = ld(b, 2);
                let c: [__m128i; 4] = std::array::from_fn(|f| _mm_and_si128(_mm_srl_epi16(bits, _mm_cvtsi32_si128(2 * f as i32)), m3));
                let (a, bb) = (_mm_unpacklo_epi8(c[0], c[1]), _mm_unpacklo_epi8(c[2], c[3]));
                let (e, g) = (_mm_unpackhi_epi8(c[0], c[1]), _mm_unpackhi_epi8(c[2], c[3]));
                let w = [_mm_unpacklo_epi16(a, bb), _mm_unpackhi_epi16(a, bb), _mm_unpacklo_epi16(e, g), _mm_unpackhi_epi16(e, g)];
                for (f, x) in sumf.iter_mut().zip(xs) {
                    let (y, o) = (&x[i / 4], i % 4 * 64);
                    let mut acc = _mm_setzero_si128();
                    for (k, &w) in w.iter().enumerate() { acc = _mm_add_epi32(acc, udot16(w, q8(y, o + 16 * k), one)); }
                    let m: i32 = y.bs[o / 16..o / 16 + 4].iter().map(|&v| v as i32).sum();
                    *f += d16(b) * y.d * (hsum(acc) - m) as f32;
                }
            }
        }
        sumf
    }

    #[inline(always)]
    fn dotn_iq3s<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut sumf = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(110).enumerate() {
                let (qs, qh, signs, sc) = (&b[2..66], &b[66..74], &b[74..106], &b[106..110]);
                let mut acc = [_mm_setzero_si128(); N];
                for ib in 0..8 {
                    let scv = _mm_set1_epi16((2 * (sc[ib / 2] >> (4 * (ib % 2)) & 0xF) + 1) as i16);
                    let gs: [(__m128i, __m128i); 2] = std::array::from_fn(|h| {
                        let g = |l: usize, k: usize, sh: usize| super::IQ3S_GRID[(qs[8 * ib + 2 * l + k] as usize) | ((qh[ib] as usize) << sh & 256)] as i32;
                        let (l0, l1) = (2 * h, 2 * h + 1);
                        (_mm_set_epi32(g(l1, 1, 7 - 2 * l1), g(l1, 0, 8 - 2 * l1), g(l0, 1, 7 - 2 * l0), g(l0, 0, 8 - 2 * l0)),
                         bit_signs(signs[4 * ib + l0], signs[4 * ib + l1]))
                    });
                    for (a, x) in acc.iter_mut().zip(xs) {
                        for (h, &(g, sg)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), scv)); }
                    }
                }
                for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
            }
        }
        sumf
    }

    #[inline(always)]
    fn dotn_iq2s<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut sumf = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(82).enumerate() {
                let (qs, signs, qh, sc) = (&b[2..34], &b[34..66], &b[66..74], &b[74..82]);
                let mut acc = [_mm_setzero_si128(); N];
                for ib in 0..8 {
                    let gs: [(__m128i, __m128i, __m128i); 2] = std::array::from_fn(|h| {
                        let g = |l: usize| super::IQ2S_GRID[qs[4 * ib + l] as usize | ((qh[ib] as usize) << (8 - 2 * l) & 0x300)];
                        let (l0, l1) = (2 * h, 2 * h + 1);
                        (pair(g(l0), g(l1)), bit_signs(signs[4 * ib + l0], signs[4 * ib + l1]),
                         _mm_set1_epi16((2 * (if h == 0 { sc[ib] & 0xF } else { sc[ib] >> 4 }) + 1) as i16))
                    });
                    for (a, x) in acc.iter_mut().zip(xs) {
                        for (h, &(g, sg, s)) in gs.iter().enumerate() { *a = _mm_add_epi32(*a, gdot16(g, sg, q8(&x[i], 32 * ib + 16 * h), s)); }
                    }
                }
                for ((f, a), x) in sumf.iter_mut().zip(acc).zip(xs) { *f += d16(b) * x[i].d * hsum(a) as f32; }
            }
        }
        sumf.map(|f| 0.125 * f)
    }

    pub fn dot_q2_0(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q2_0::<1>(row, [xq])[0] }
    pub fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3s::<1>(row, [xq])[0] }
    pub fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2s::<1>(row, [xq])[0] }
    pub fn dot4_q2_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q2_0::<4>(row, xq) }
    pub fn dot4_iq3s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3s::<4>(row, xq) }
    pub fn dot4_iq2s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2s::<4>(row, xq) }
    pub fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq4nl::<1>(row, [xq])[0] }
    pub fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq4xs::<1>(row, [xq])[0] }
    pub fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xxs::<1>(row, [xq])[0] }
    pub fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xs::<1>(row, [xq])[0] }
    pub fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3xxs::<1>(row, [xq])[0] }
    pub fn dot4_iq4nl(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4nl::<4>(row, xq) }
    pub fn dot4_iq4xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4xs::<4>(row, xq) }
    pub fn dot4_iq2xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xxs::<4>(row, xq) }
    pub fn dot4_iq2xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xs::<4>(row, xq) }
    pub fn dot4_iq3xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3xxs::<4>(row, xq) }
}

/// AVX2 versions of the kernels above (llama.cpp `arch/x86/quants.c`).
#[cfg(target_feature = "avx2")]
mod avx2 {
    use super::{Q8K, SIGNS, d16, iq1m_d};
    use crate::quant::GgmlType;
    use crate::quant::tables::*;
    use std::arch::x86_64::*;

    // Decode both nibbles by shuffle once for all N tokens. Move the activation
    // sign to the weights so that -128 stays representable as unsigned 128.
    pub(super) fn dotn_mxfp4<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0; N];
        // Eight 17-byte blocks per Q8K. Each load skips the exponent byte.
        unsafe {
            let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr().cast()));
            for (i, b) in row.chunks(136).enumerate() {
                let decode = |j: usize| {
                    let packed = _mm_loadu_si128(b[j * 17 + 1..][..16].as_ptr().cast());
                    let codes = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
                    _mm256_shuffle_epi8(lut, _mm256_and_si256(codes, _mm256_set1_epi8(15)))
                };
                let dot = |w, y: &Q8K, j: usize| {
                    let q = _mm256_loadu_si256(y.qs[j * 32..][..32].as_ptr().cast());
                    let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(q), _mm256_sign_epi8(w, q));
                    _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
                };
                if b.len() < 136 {
                    for j in 0..b.len() / 17 {
                        let w = decode(j);
                        let d = crate::quant::mxfp4_scale(b[j * 17]);
                        for (sum, x) in out.iter_mut().zip(xs) {
                            *sum += x[i].d * (d * hsum_i32(dot(w, &x[i], j)) as f32);
                        }
                    }
                    break;
                }
                let w: [_; 8] = std::array::from_fn(decode);
                let scales: [_; 8] = std::array::from_fn(|j| crate::quant::mxfp4_scale(b[j * 17]));
                let d = _mm256_loadu_ps(scales.as_ptr());
                for (sum, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let dots = hsum8(std::array::from_fn(|j| dot(w[j], y, j)));
                    let v = _mm256_mul_ps(_mm256_set1_ps(y.d), _mm256_mul_ps(d, _mm256_cvtepi32_ps(dots)));
                    // Preserve the scalar order across all blocks.
                    let mut terms = [0.0; 8];
                    _mm256_storeu_ps(terms.as_mut_ptr(), v);
                    for t in terms { *sum += t; }
                }
            }
        }
        out
    }

    #[inline(always)]
    pub(super) unsafe fn hsum(v: __m256) -> f32 { unsafe {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)))
    } }
    /// Largest magnitude with the sign of the *first* matching element.
    /// The running maximum is the second MAXPS operand to ignore NaNs.
    #[inline(always)]
    pub(super) fn signed_peak(b: &[f32; 256]) -> f32 {
        unsafe {
            let sign = _mm256_set1_ps(-0.0);
            let mut acc = [_mm256_setzero_ps(); 4];
            for block in b.chunks_exact(32) {
                for j in 0..4 {
                    let a = _mm256_andnot_ps(sign, _mm256_loadu_ps(block.as_ptr().add(8 * j)));
                    acc[j] = _mm256_max_ps(a, acc[j]);
                }
            }
            let hi = _mm256_max_ps(_mm256_max_ps(acc[0], acc[1]), _mm256_max_ps(acc[2], acc[3]));
            let hi = _mm_max_ps(_mm256_castps256_ps128(hi), _mm256_extractf128_ps::<1>(hi));
            let hi = _mm_max_ps(hi, _mm_movehl_ps(hi, hi));
            let amax = _mm_cvtss_f32(_mm_max_ss(hi, _mm_movehdup_ps(hi)));
            if amax == 0.0 { return 0.0; }
            for block in b.chunks_exact(8) {
                let v = _mm256_andnot_ps(sign, _mm256_loadu_ps(block.as_ptr()));
                let matched = _mm256_cmp_ps::<_CMP_EQ_OQ>(v, _mm256_set1_ps(amax));
                let mask = _mm256_movemask_ps(matched);
                if mask != 0 { return block[mask.trailing_zeros() as usize]; }
            }
            unreachable!()
        }
    }

    /// The two 128-bit lanes hold sums of the even and odd 16-byte groups,
    /// respectively. Interleave them once after the horizontal reductions.
    #[inline(always)]
    pub(super) fn group_sums(q: &[i8; 256]) -> [i16; 16] {
        unsafe {
            let group = |i: usize| {
                let x = _mm256_loadu_si256(q.as_ptr().add(i * 32).cast());
                _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), x), _mm256_set1_epi16(1))
            };
            let four = |i: usize| _mm256_hadd_epi32(
                _mm256_hadd_epi32(group(i), group(i + 1)),
                _mm256_hadd_epi32(group(i + 2), group(i + 3)),
            );
            let packed = _mm256_packs_epi32(four(0), four(4));
            let even = _mm256_castsi256_si128(packed);
            let odd = _mm256_extracti128_si256::<1>(packed);
            let mut out = [0i16; 16];
            _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_unpacklo_epi16(even, odd));
            _mm_storeu_si128(out.as_mut_ptr().add(8).cast(), _mm_unpackhi_epi16(even, odd));
            out
        }
    }

    /// qs = round(is * b), as the scalar path (|is * b| <= 127, so the saturating packs equal its min(127)).
    pub fn quant_block(is: f32, b: &[f32], qs: &mut [i8; 256]) { unsafe {
        let s = _mm256_set1_ps(is);
        let q = |i: usize| _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(s, _mm256_loadu_ps(b[i..i + 8].as_ptr())), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for j in (0..256).step_by(32) {
            let p = _mm256_packs_epi16(_mm256_packs_epi32(q(j), q(j + 8)), _mm256_packs_epi32(q(j + 16), q(j + 24)));
            _mm256_storeu_si256(qs[j..j + 32].as_mut_ptr() as *mut __m256i, _mm256_permutevar8x32_epi32(p, perm));
        }
    } }
    #[inline(always)]
    fn sg(i: usize) -> i64 { unsafe { std::mem::transmute::<[i8; 8], i64>(SIGNS[i]) } }

    pub fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xs(row, [xq])[0] }
    #[inline(always)]
    pub fn dot4_iq2xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xs(row, xq) }
    /// `N` dots of one row (see `super::int_dot4`): each block is decoded once for all activations.
    #[inline(always)]
    fn dotn_iq2xs<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); N];
            for (i, b) in row.chunks_exact(74).enumerate() {
                let mut sumi = [_mm256_setzero_si256(); N];
                for ib in 0..8 {
                    let v = u64::from_le_bytes(b[2 + 8 * ib..10 + 8 * ib].try_into().unwrap());
                    let (q0, q1, q2, q3) = (v as u16, (v >> 16) as u16, (v >> 32) as u16, (v >> 48) as u16);
                    let g = |q: u16| IQ2XS_GRID[(q & 511) as usize] as i64;
                    let grid = _mm256_set_epi64x(g(q3), g(q2), g(q1), g(q0));
                    let signs = _mm256_set_epi64x(sg((q3 >> 9) as usize), sg((q2 >> 9) as usize), sg((q1 >> 9) as usize), sg((q0 >> 9) as usize));
                    let sc = b[66 + ib];
                    let ls = _mm256_set_m128i(_mm_set1_epi16(2 * (sc >> 4) as i16 + 1), _mm_set1_epi16(2 * (sc & 0xF) as i16 + 1));
                    for k in 0..N {
                        let dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8(&xq[k][i], 32 * ib), signs));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, ls));
                    }
                }
                for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
            }
            acc.map(|a| 0.125 * hsum(a))
        }
    }

    pub fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3xxs(row, [xq])[0] }
    #[inline(always)]
    pub fn dot4_iq3xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3xxs(row, xq) }
    #[inline(always)]
    fn dotn_iq3xxs<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); N];
            for (i, b) in row.chunks_exact(98).enumerate() {
                let (qs, gas) = (&b[2..66], &b[66..98]);
                let mut sumi = [_mm256_setzero_si256(); N];
                for ib in 0..8 {
                    let v = u64::from_le_bytes(qs[8 * ib..8 * ib + 8].try_into().unwrap());
                    let g = |i: usize| IQ3XXS_GRID[(v >> (8 * i)) as u8 as usize] as i32;
                    let grid = _mm256_set_epi32(g(7), g(6), g(5), g(4), g(3), g(2), g(1), g(0));
                    let aux = u32::from_le_bytes(gas[4 * ib..4 * ib + 4].try_into().unwrap());
                    let s = |l: u32| sg(((aux >> (7 * l)) & 127) as usize);
                    let signs = _mm256_set_epi64x(s(3), s(2), s(1), s(0));
                    let ls = _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1);
                    for k in 0..N {
                        let dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8(&xq[k][i], 32 * ib), signs));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, ls));
                    }
                }
                for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
            }
            acc.map(|a| 0.25 * hsum(a))
        }
    }

    pub fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3s(row, [xq])[0] }
    #[inline(always)]
    pub fn dot4_iq3s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3s(row, xq) }
    #[inline(always)]
    fn dotn_iq3s<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            // Byte k of a lane picks sign byte k / 8, then bit k % 8 (llama.cpp k_mask1 / k_mask2).
            let m1 = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
            let m2 = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
            let shl = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
            let mut acc = [_mm256_setzero_ps(); N];
            for (i, b) in row.chunks_exact(110).enumerate() {
                let (qs, qh) = (&b[2..66], &b[66..74]);
                let mut sumi = [_mm256_setzero_si256(); N];
                for ib in 0..8 {
                    let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs[8 * ib..].as_ptr() as *const __m128i));
                    let hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[ib] as i32), shl), _mm256_set1_epi32(256));
                    let grid = _mm256_i32gather_epi32(IQ3S_GRID.as_ptr() as *const i32, _mm256_or_si256(lo, hi), 4);
                    let sb = i32::from_le_bytes(b[74 + 4 * ib..78 + 4 * ib].try_into().unwrap());
                    let s = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(sb), m1), m2), m2);
                    let ls = _mm256_set1_epi16(2 * (b[106 + ib / 2] >> (4 * (ib % 2)) & 0xF) as i16 + 1);
                    for k in 0..N {
                        let dot = _mm256_maddubs_epi16(grid, _mm256_sub_epi8(_mm256_xor_si256(s, q8(&xq[k][i], 32 * ib)), s));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, ls));
                    }
                }
                for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
            }
            acc.map(|a| hsum(a))
        }
    }

    // Zen and Zen 2 advertise BMI2 but implement PDEP in microcode. Release
    // binaries target x86-64-v3, so a compile-time BMI2 check alone misses them.
    #[cfg(target_feature = "bmi2")]
    fn fast_pdep() -> bool {
        static FAST: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *FAST.get_or_init(|| {
            let id = __cpuid(0);
            let amd = [id.ebx, id.edx, id.ecx].map(u32::to_le_bytes) == [*b"Auth", *b"enti", *b"cAMD"];
            !amd || (__cpuid(1).eax >> 20) & 0xff >= 10 // family 19h and newer
        })
    }

    /// Unpack all 8 signed IQ4_XS sub-block scales (`ls - 32` in `-32..=31`) as `[i16; 8]`,
    /// allowing `vpbroadcastw ymm, m16` on load ports 2/3 (zero Port-5 shuffle pressure).
    #[inline(always)]
    unsafe fn iq4xs_scales_arr(b: &[u8]) -> [i16; 8] { unsafe {
        let sl = u32::from_le_bytes(b[4..8].try_into().unwrap());
        let sh = u16::from_le_bytes([b[2], b[3]]);
        #[cfg(target_feature = "bmi2")]
        let use_pdep = fast_pdep();
        #[cfg(not(target_feature = "bmi2"))]
        let use_pdep = false;
        let sc8 = if use_pdep {
            let lo = _pdep_u64(sl as u64, 0x0F0F_0F0F_0F0F_0F0F);
            let hi = _pdep_u64(sh as u64, 0x3030_3030_3030_3030);
            _mm_cvtsi64_si128((lo | hi) as i64)
        } else {
            let mut tmp = [0u8; 8];
            for ib in 0..8 {
                tmp[ib] = (((sl >> (4 * ib)) & 0xF) | (((sh as u32 >> (2 * ib)) & 3) << 4)) as u8;
            }
            _mm_loadl_epi64(tmp.as_ptr() as *const __m128i)
        };
        let sc16 = _mm_sub_epi16(_mm_cvtepu8_epi16(sc8), _mm_set1_epi16(32));
        let mut out = [0i16; 8];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, sc16);
        out
    } }

    /// Unpack all 8 signed IQ4_XS sub-block scales (`ls - 32` in `-32..=31`) into an XMM of 8 `i16` values,
    /// broadcast to both 128-bit lanes of a YMM so a single `vpshufb` selects any pair `[s_{2p} x8 | s_{2p+1} x8]`.
    #[inline(always)]
    unsafe fn iq4xs_scales(b: &[u8]) -> __m256i { unsafe {
        let arr = iq4xs_scales_arr(b);
        _mm256_broadcastsi128_si256(_mm_loadu_si128(arr.as_ptr() as *const __m128i))
    } }

    #[inline(always)]
    unsafe fn iq4xs_pair_mask(p: i8) -> __m256i { unsafe {
        let a = 4 * p;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        _mm256_setr_epi8(
            a, b, a, b, a, b, a, b, a, b, a, b, a, b, a, b,
            c, d, c, d, c, d, c, d, c, d, c, d, c, d, c, d,
        )
    } }

    /// Combine `(sumi_lo = [even_lo | odd_lo], sumi_hi = [even_hi | odd_hi])` into
    /// `[even_lo + odd_lo | even_hi + odd_hi]`, matching the per-subblock lane layout
    /// (low nibbles in lanes 0..4, high nibbles in lanes 4..8) so the float FMA + hsum is bit-exact.
    #[inline(always)]
    unsafe fn iq4xs_merge_lanes(sumi_lo: __m256i, sumi_hi: __m256i) -> __m256i { unsafe {
        let even = _mm256_permute2x128_si256::<0x20>(sumi_lo, sumi_hi);
        let odd = _mm256_permute2x128_si256::<0x31>(sumi_lo, sumi_hi);
        _mm256_add_epi32(even, odd)
    } }

    /// Pair-packed Q8_K block for `IQ4_XS`: each 64-element pair is laid out as
    /// `[ib0[0..16], ib1[0..16], ib0[16..32], ib1[16..32]]` so `q_lo` and `q_hi` are plain 256-bit loads
    /// with zero cross-lane `vinserti128` inside the hot row loop.
    #[repr(align(32))]
    pub(crate) struct Iq4XsQ8 {
        pub qs: [i8; 256],
        pub d: f32,
    }

    pub(crate) fn pack_iq4xs_q8k_into(xq: &[Q8K], dst: &mut Vec<Iq4XsQ8>) {
        dst.clear();
        dst.reserve(xq.len());
        for y in xq {
            let mut qs = [0i8; 256];
            for p in 0..4 {
                let s = 64 * p;
                qs[s..s + 16].copy_from_slice(&y.qs[s..s + 16]);
                qs[s + 16..s + 32].copy_from_slice(&y.qs[s + 32..s + 48]);
                qs[s + 32..s + 48].copy_from_slice(&y.qs[s + 16..s + 32]);
                qs[s + 48..s + 64].copy_from_slice(&y.qs[s + 48..s + 64]);
            }
            dst.push(Iq4XsQ8 { qs, d: y.d });
        }
    }

    #[cfg(test)]
    pub(crate) fn pack_iq4xs_q8k(xq: &[Q8K]) -> Vec<Iq4XsQ8> {
        let mut out = Vec::with_capacity(xq.len());
        pack_iq4xs_q8k_into(xq, &mut out);
        out
    }

    #[inline(always)]
    pub(crate) fn dot_iq4xs_packed(row: &[u8], xq: &[Iq4XsQ8]) -> f32 {
        unsafe {
            let values = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
            let m4 = _mm256_set1_epi8(0xF);
            let pm = [iq4xs_pair_mask(0), iq4xs_pair_mask(1), iq4xs_pair_mask(2), iq4xs_pair_mask(3)];
            let mut acc = _mm256_setzero_ps();
            for (b, y) in row.chunks_exact(136).zip(xq) {
                let sc_all = iq4xs_scales(b);
                let (mut sumi_lo, mut sumi_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                let qp = y.qs.as_ptr();
                for p in 0..4 {
                    let bits = _mm256_loadu_si256(b.as_ptr().add(8 + 32 * p) as *const __m256i);
                    let w_lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                    let w_hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                    let q_lo = _mm256_loadu_si256(qp.add(64 * p) as *const __m256i);
                    let q_hi = _mm256_loadu_si256(qp.add(64 * p + 32) as *const __m256i);
                    let p16_lo = _mm256_maddubs_epi16(_mm256_abs_epi8(w_lo), _mm256_sign_epi8(q_lo, w_lo));
                    let p16_hi = _mm256_maddubs_epi16(_mm256_abs_epi8(w_hi), _mm256_sign_epi8(q_hi, w_hi));
                    let sc = _mm256_shuffle_epi8(sc_all, pm[p]);
                    sumi_lo = _mm256_add_epi32(sumi_lo, _mm256_madd_epi16(p16_lo, sc));
                    sumi_hi = _mm256_add_epi32(sumi_hi, _mm256_madd_epi16(p16_hi, sc));
                }
                let sumi = iq4xs_merge_lanes(sumi_lo, sumi_hi);
                acc = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(sumi), acc);
            }
            hsum(acc)
        }
    }

    /// Two rows of `IQ4_XS` against the same pair-packed `Q8K` activation.
    #[inline(always)]
    pub(crate) fn dot2_iq4xs_packed(row0: &[u8], row1: &[u8], xq: &[Iq4XsQ8]) -> [f32; 2] {
        unsafe {
            let values = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
            let m4 = _mm256_set1_epi8(0xF);
            let pm = [iq4xs_pair_mask(0), iq4xs_pair_mask(1), iq4xs_pair_mask(2), iq4xs_pair_mask(3)];
            let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let nb = (row0.len() / 136).min(row1.len() / 136).min(xq.len());
            let (p0, p1) = (row0.as_ptr(), row1.as_ptr());
            for (bi, ((b0, b1), y)) in row0.chunks_exact(136).zip(row1.chunks_exact(136)).zip(xq).take(nb).enumerate() {
                if bi + 1 < nb {
                    let next_off = (bi + 1) * 136;
                    _mm_prefetch(p0.add(next_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p0.add(next_off + 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p1.add(next_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p1.add(next_off + 64) as *const i8, _MM_HINT_T0);
                }
                let sc0_all = iq4xs_scales(b0);
                let sc1_all = iq4xs_scales(b1);
                let (mut sumi0_lo, mut sumi0_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                let (mut sumi1_lo, mut sumi1_hi) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                let qp = y.qs.as_ptr();
                for p in 0..4 {
                    let q_lo = _mm256_loadu_si256(qp.add(64 * p) as *const __m256i);
                    let q_hi = _mm256_loadu_si256(qp.add(64 * p + 32) as *const __m256i);
                    let mask = pm[p];

                    let bits0 = _mm256_loadu_si256(b0.as_ptr().add(8 + 32 * p) as *const __m256i);
                    let w0_lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits0, m4));
                    let w0_hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits0, 4), m4));
                    let p0_lo = _mm256_maddubs_epi16(_mm256_abs_epi8(w0_lo), _mm256_sign_epi8(q_lo, w0_lo));
                    let p0_hi = _mm256_maddubs_epi16(_mm256_abs_epi8(w0_hi), _mm256_sign_epi8(q_hi, w0_hi));
                    let sc0 = _mm256_shuffle_epi8(sc0_all, mask);
                    sumi0_lo = _mm256_add_epi32(sumi0_lo, _mm256_madd_epi16(p0_lo, sc0));
                    sumi0_hi = _mm256_add_epi32(sumi0_hi, _mm256_madd_epi16(p0_hi, sc0));

                    let bits1 = _mm256_loadu_si256(b1.as_ptr().add(8 + 32 * p) as *const __m256i);
                    let w1_lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits1, m4));
                    let w1_hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4));
                    let p1_lo = _mm256_maddubs_epi16(_mm256_abs_epi8(w1_lo), _mm256_sign_epi8(q_lo, w1_lo));
                    let p1_hi = _mm256_maddubs_epi16(_mm256_abs_epi8(w1_hi), _mm256_sign_epi8(q_hi, w1_hi));
                    let sc1 = _mm256_shuffle_epi8(sc1_all, mask);
                    sumi1_lo = _mm256_add_epi32(sumi1_lo, _mm256_madd_epi16(p1_lo, sc1));
                    sumi1_hi = _mm256_add_epi32(sumi1_hi, _mm256_madd_epi16(p1_hi, sc1));
                }
                acc0 = _mm256_fmadd_ps(ds(b0, y.d), _mm256_cvtepi32_ps(iq4xs_merge_lanes(sumi0_lo, sumi0_hi)), acc0);
                acc1 = _mm256_fmadd_ps(ds(b1, y.d), _mm256_cvtepi32_ps(iq4xs_merge_lanes(sumi1_lo, sumi1_hi)), acc1);
            }
            [hsum(acc0), hsum(acc1)]
        }
    }

    /// One `IQ4_XS` row against `T` plain `Q8K` activations: decodes each 64-element pair once with 256-bit
    /// `vpshufb`, permutes `[ib0_lo | ib0_hi]` and `[ib1_lo | ib1_hi]` once across all `T` tokens so activations
    /// load as contiguous 256-bit `vmovdqu` (zero `vinserti128`, zero packing) and each token keeps a single
    /// `sumi` accumulator in `main`'s exact lane order (zero register spills up to `T = 4`, bit-identical to `main`).
    #[inline(always)]
    pub(crate) fn dot_iq4xs_n<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
        unsafe {
            let values = _mm256_broadcastsi128_si256(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
            let m4 = _mm256_set1_epi8(0xF);
            let mut acc = [_mm256_setzero_ps(); T];
            let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 136);
            let rp = row.as_ptr();
            for (i, b) in row.chunks_exact(136).take(nb).enumerate() {
                if T > 1 && i + 1 < nb {
                    let next_off = (i + 1) * 136;
                    _mm_prefetch(rp.add(next_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(rp.add(next_off + 64) as *const i8, _MM_HINT_T0);
                }
                let sc = iq4xs_scales_arr(b);
                let mut sumi = [_mm256_setzero_si256(); T];
                for p in 0..4 {
                    let bits = _mm256_loadu_si256(b.as_ptr().add(8 + 32 * p) as *const __m256i);
                    let w_lo = _mm256_shuffle_epi8(values, _mm256_and_si256(bits, m4));
                    let w_hi = _mm256_shuffle_epi8(values, _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                    let w0 = _mm256_permute2x128_si256::<0x20>(w_lo, w_hi);
                    let w1 = _mm256_permute2x128_si256::<0x31>(w_lo, w_hi);
                    {
                        let aw0 = _mm256_abs_epi8(w0);
                        let sc0 = _mm256_set1_epi16(*sc.get_unchecked(2 * p));
                        for k in 0..T {
                            let q0 = _mm256_loadu_si256(xq[k].get_unchecked(i).qs.as_ptr().add(64 * p) as *const __m256i);
                            let p16 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(q0, w0));
                            sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p16, sc0));
                        }
                    }
                    {
                        let aw1 = _mm256_abs_epi8(w1);
                        let sc1 = _mm256_set1_epi16(*sc.get_unchecked(2 * p + 1));
                        for k in 0..T {
                            let q1 = _mm256_loadu_si256(xq[k].get_unchecked(i).qs.as_ptr().add(64 * p + 32) as *const __m256i);
                            let p16 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(q1, w1));
                            sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p16, sc1));
                        }
                    }
                }
                for k in 0..T {
                    acc[k] = _mm256_fmadd_ps(ds(b, xq[k].get_unchecked(i).d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
                }
            }
            std::array::from_fn(|k| hsum(acc[k]))
        }
    }

    pub fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 {
        dot_iq4xs_n(row, [xq])[0]
    }

    /// `dot_iq4xs` of one row with four activations (see `super::int_dot4`).
    #[inline(always)]
    pub fn dot4_iq4xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        dot_iq4xs_n(row, xq)
    }

    #[inline(always)]
    pub(super) fn signed_codes_dot(w: &[i16], q: &[i8]) -> i32 {
        unsafe {
            let mut sum = _mm256_setzero_si256();
            let (mut w, mut q) = (w.chunks_exact(16), q.chunks_exact(16));
            for (w, q) in w.by_ref().zip(q.by_ref()) {
                let w = _mm256_loadu_si256(w.as_ptr().cast());
                let q = _mm256_cvtepi8_epi16(_mm_loadu_si128(q.as_ptr().cast()));
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(w, q));
            }
            hsum_i32(sum) + super::signed_codes_dot(w.remainder(), q.remainder())
        }
    }

    #[inline(always)]
    pub(super) fn affine_codes_dot<const N: usize>(codes: &[u8; N], q: &[i8; N]) -> i32 {
        unsafe {
            let ones = _mm256_set1_epi16(1);
            let mut sum = _mm256_setzero_si256();
            for (w, x) in codes.chunks_exact(32).zip(q.chunks_exact(32)) {
                let w = _mm256_loadu_si256(w.as_ptr().cast());
                let x = _mm256_loadu_si256(x.as_ptr().cast());
                // Codes <= 127 keep each signed pair within i16, even for an activation of -128.
                let pairs = _mm256_maddubs_epi16(w, x);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, ones));
            }
            hsum_i32(sum)
        }
    }

    pub fn dot_ptq1_0(row: &[u8], xq: &[Q8K]) -> f32 { ptq1_0(row, [xq])[0] }

    pub fn dot4_ptq1_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { ptq1_0(row, xq) }

    pub fn dot_ptq1r(row: &[u8], xq: &[Q8K]) -> f32 { ptq1r_tile::<1, 1>([row], [xq])[0][0] }

    pub fn dot4_ptq1r(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { ptq1r_tile::<1, 4>([row], xq)[0] }

    /// PTQ1_0R (`quant::repack_ptq1_0`) rows times activations, `R * A` <= 8 products at once. Crumb l of a block's 32
    /// code bytes is its elements 32 l.., so a group is a shift and a mask, and its codes 0..2 (value + 1) are the
    /// unsigned operand of `maddubs`; the block's activation sum (eight Q8_K sub-block sums) is taken off in i16 to
    /// remove the offset (each lane stays within 4 * 2 * 2 * 127 + 16 * 127, inside i16). Every product is the exact
    /// integer dot of each block, scaled by d * y.d and added with one fma in block order: the same bits for any
    /// tile shape, so decode (8 rows by 1), prefill (2 by 4), `int_dot` and `int_dot4` agree.
    #[inline(always)]
    pub fn ptq1r_tile<const R: usize, const A: usize>(rows: [&[u8]; R], xs: [&[Q8K]; A]) -> [[f32; A]; R] {
        unsafe {
            let (m3, ones, zero) = (_mm256_set1_epi8(3), _mm256_set1_epi16(1), _mm256_setzero_si256());
            let mut accv = _mm256_setzero_ps();
            let mut accs = [[0f32; A]; R];
            for i in 0..rows[0].len() / 34 {
                let (half, offset) = (i / 2, 128 * (i % 2));
                let mut sums = [[zero; A]; R];
                for g in 0..4 {
                    // The code bytes are loaded again for each group (from L1): eight tiles of them do not fit the
                    // registers beside the sums.
                    let w: [__m256i; R] = std::array::from_fn(|r| _mm256_and_si256(_mm256_srl_epi16(
                        _mm256_loadu_si256(rows[r].as_ptr().add(34 * i).cast()), _mm_cvtsi32_si128(2 * g as i32)), m3));
                    for a in 0..A {
                        let x = q8(&xs[a][half], offset + 32 * g);
                        for r in 0..R { sums[r][a] = _mm256_add_epi16(sums[r][a], _mm256_maddubs_epi16(w[r], x)); }
                    }
                }
                let bs: [__m256i; A] = std::array::from_fn(|a| _mm256_zextsi128_si256(_mm_loadu_si128(xs[a][half].bs.as_ptr().add(offset / 16).cast())));
                let dots: [[__m256i; A]; R] = std::array::from_fn(|r| std::array::from_fn(|a| _mm256_madd_epi16(_mm256_sub_epi16(sums[r][a], bs[a]), ones)));
                let d: [f32; R] = std::array::from_fn(|r| d16(&rows[r][34 * i + 32..]));
                if R * A == 8 {
                    let t = hsum8(std::array::from_fn(|k| dots[k / A][k % A]));
                    let sc: [f32; 8] = std::array::from_fn(|k| d[k / A] * xs[k % A][half].d);
                    let sc = _mm256_setr_ps(sc[0], sc[1], sc[2], sc[3], sc[4], sc[5], sc[6], sc[7]);
                    accv = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(t), accv);
                } else {
                    for r in 0..R {
                        for a in 0..A { accs[r][a] = (d[r] * xs[a][half].d).mul_add(hsum_i32(dots[r][a]) as f32, accs[r][a]); }
                    }
                }
            }
            if R * A == 8 {
                let mut lanes = [0f32; 8];
                _mm256_storeu_ps(lanes.as_mut_ptr(), accv);
                for (k, v) in lanes.into_iter().enumerate() { accs[k / A][k % A] = v; }
            }
            accs
        }
    }

    /// The four vectors follow the PTQ1_0 file's interleaved trit layout. Each 16-bit
    /// multiplier selects a power of three for two packed bytes. Masking after the
    /// multiply isolates the low byte, independently of the adjacent byte.
    #[inline(always)]
    fn ptq1_0<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let powers = |lo, hi| _mm256_set_m128i(_mm_set1_epi16(hi), _mm_set1_epi16(lo));
            let c0 = powers(1, 3);
            let c1 = powers(9, 27);
            let c2 = _mm256_set_m128i(_mm_set_epi64x(0x0003000300030003, 0x0001000100010001), _mm_set1_epi16(81));
            let c3 = _mm256_setr_epi16(9, 9, 9, 9, 27, 27, 27, 27, 81, 81, 81, 81, 1, 3, 9, 27);
            let tail = _mm_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11);
            let last = _mm_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13);
            let ones = _mm256_set1_epi8(1);
            let byte_mask = _mm256_set1_epi16(255);
            let trits = |packed, pow| {
                let even = _mm256_and_si256(_mm256_mullo_epi16(packed, pow), byte_mask);
                let odd = _mm256_slli_epi16::<8>(_mm256_mullo_epi16(_mm256_srli_epi16::<8>(packed), pow));
                let biased = _mm256_xor_si256(_mm256_or_si256(even, odd), _mm256_set1_epi8(-128));
                _mm256_sub_epi8(_mm256_set1_epi8(-1), _mm256_add_epi8(
                    _mm256_cmpgt_epi8(biased, _mm256_set1_epi8(-43)),
                    _mm256_cmpgt_epi8(biased, _mm256_set1_epi8(42)),
                ))
            };
            let mut acc = [_mm256_setzero_ps(); N];
            for (i, b) in row.chunks_exact(28).enumerate() {
                let head = _mm_loadu_si128(b.as_ptr().cast());
                let end = _mm_loadu_si128(b.as_ptr().add(12).cast());
                let repeated = _mm256_broadcastsi128_si256(head);
                let weights = [
                    trits(repeated, c0),
                    trits(repeated, c1),
                    trits(_mm256_set_m128i(_mm_shuffle_epi8(end, tail), head), c2),
                    trits(_mm256_set_m128i(_mm_shuffle_epi8(end, last), _mm_shuffle_epi8(end, tail)), c3),
                ];
                let d = d16(&b[26..]);
                for (acc, x) in acc.iter_mut().zip(xs) {
                    let y = &x[i / 2];
                    let offset = 128 * (i % 2);
                    let mut sum = _mm256_setzero_si256();
                    for (g, w) in weights.into_iter().enumerate() {
                        let signed = _mm256_sign_epi8(q8(y, offset + 32 * g), w);
                        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(ones, signed));
                    }
                    let dot = _mm256_madd_epi16(sum, _mm256_set1_epi16(1));
                    *acc = _mm256_fmadd_ps(_mm256_set1_ps(d * y.d), _mm256_cvtepi32_ps(dot), *acc);
                }
            }
            acc.map(|v| hsum(v))
        }
    }

    /// Ternary `TQ1_0` (54 bytes = 256 trits in `{-1, 0, +1}`, f16 `d`): unpack `u_n = trit + 1` in `{0, 1, 2}`
    /// via `(3 * (v * 3^n mod 256)) >> 8` (`> 85` and `> 170`), dot against signed `Q8K` with `_mm256_maddubs_epi16`,
    /// and subtract `y.bs` once per block to account for the `-1` offset.
    pub fn dot_tq1_0(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let flip = _mm256_set1_epi8(-128i8);
            let th1 = _mm256_set1_epi8(-43i8);
            let th2 = _mm256_set1_epi8(42i8);
            let zero = _mm256_setzero_si256();
            let ones16 = _mm256_set1_epi16(1);
            let trits_u = |q: __m256i| -> __m256i {
                let qb = _mm256_xor_si256(q, flip);
                _mm256_sub_epi8(zero, _mm256_add_epi8(_mm256_cmpgt_epi8(qb, th1), _mm256_cmpgt_epi8(qb, th2)))
            };
            let mul3 = |q: __m256i| _mm256_add_epi8(_mm256_add_epi8(q, q), q);
            let mul3_128 = |q: __m128i| _mm_add_epi8(_mm_add_epi8(q, q), q);
            let mut acc = _mm256_setzero_ps();
            for (b, y) in row.chunks_exact(54).zip(xq) {
                let mut sum16 = zero;
                let mut q0 = ld(b, 0);
                for n in 0..5 {
                    sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(trits_u(q0), q8(y, 32 * n)));
                    if n < 4 { q0 = mul3(q0); }
                }
                let q1_0 = _mm_loadu_si128(b.as_ptr().add(32) as *const __m128i);
                let p01 = _mm256_set_m128i(mul3_128(q1_0), q1_0);
                sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(trits_u(p01), q8(y, 160)));
                let p23 = mul3(mul3(p01));
                sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(trits_u(p23), q8(y, 192)));
                let q1_4 = mul3_128(_mm256_extracti128_si256::<1>(p23));
                let bm = |m: u8| u32::from_le_bytes([b[48].wrapping_mul(m), b[49].wrapping_mul(m), b[50].wrapping_mul(m), b[51].wrapping_mul(m)]) as i32;
                let qh = _mm_set_epi32(bm(27), bm(9), bm(3), bm(1));
                let p4h = _mm256_set_m128i(qh, q1_4);
                sum16 = _mm256_add_epi16(sum16, _mm256_maddubs_epi16(trits_u(p4h), q8(y, 224)));
                let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
                let sum32 = _mm256_madd_epi16(_mm256_sub_epi16(sum16, bs), ones16);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d16(&b[52..]) * y.d), _mm256_cvtepi32_ps(sum32), acc);
            }
            hsum(acc)
        }
    }

    /// NVFP4 (see `super::dot_nvfp4`): 64 values per 36-byte block across 4 sub-blocks of 16, processed two sub-blocks
    /// (32 values) per AVX2 step with `_mm_shuffle_epi8` + `_mm256_maddubs_epi16`.
    pub fn dot_nvfp4(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let values = _mm_loadu_si128(crate::quant::KVALUES_FP4.as_ptr() as *const __m128i);
            let (m4, ones) = (_mm_set1_epi8(0xF), _mm256_set1_epi16(1));
            let mut acc = _mm256_setzero_ps();
            for (i, b) in row.chunks_exact(36).enumerate() {
                let (y, o) = (&xq[i / 4], (i % 4) * 64);
                for h in 0..2 {
                    let s0 = 2 * h;
                    let bits0 = _mm_loadl_epi64(b.as_ptr().add(4 + 8 * s0) as *const __m128i);
                    let bits1 = _mm_loadl_epi64(b.as_ptr().add(12 + 8 * s0) as *const __m128i);
                    let w0 = _mm_unpacklo_epi64(
                        _mm_shuffle_epi8(values, _mm_and_si128(bits0, m4)),
                        _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits0, 4), m4)),
                    );
                    let w1 = _mm_unpacklo_epi64(
                        _mm_shuffle_epi8(values, _mm_and_si128(bits1, m4)),
                        _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits1, 4), m4)),
                    );
                    let w = _mm256_set_m128i(w1, w0);
                    let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8(y, o + 32 * h), w));
                    let p32 = _mm256_madd_epi16(p16, ones);
                    let d = _mm256_set_m128(
                        _mm_set1_ps(crate::quant::ue4m3(b[s0 + 1]) * y.d),
                        _mm_set1_ps(crate::quant::ue4m3(b[s0]) * y.d),
                    );
                    acc = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(p32), acc);
                }
            }
            hsum(acc)
        }
    }

    /// IQ4_NL (see `super::dot_iq4nl`): two 32-value blocks per step so the two lookups and FMAs overlap.
    pub fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let values = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
            let (m4, ones) = (_mm_set1_epi8(0xF), _mm256_set1_epi16(1));
            let (mut acc0, mut acc1) = (_mm256_setzero_ps(), _mm256_setzero_ps());
            let blk = |b: &[u8], y: &Q8K, o: usize| {
                let bits = _mm_loadu_si128(b.as_ptr().add(2) as *const __m128i);
                let w = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)),
                                         _mm_shuffle_epi8(values, _mm_and_si128(bits, m4)));
                let p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8(y, o), w));
                (_mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones)), ds(b, y.d))
            };
            let mut it = row.chunks_exact(36).enumerate();
            for (i, b2) in &mut it {
                let (y, o) = (&xq[2 * i / 8], 2 * i % 8 * 32);
                let (s0, d0) = blk(&b2[..18], y, o);
                let (s1, d1) = blk(&b2[18..], y, o + 32);
                acc0 = _mm256_fmadd_ps(d0, s0, acc0);
                acc1 = _mm256_fmadd_ps(d1, s1, acc1);
            }
            let n = row.len() / 18;
            if n % 2 == 1 {
                let i = n - 1;
                let (s, d) = blk(&row[18 * i..18 * i + 18], &xq[i / 8], i % 8 * 32);
                acc0 = _mm256_fmadd_ps(d, s, acc0);
            }
            hsum(_mm256_add_ps(acc0, acc1))
        }
    }

    /// `dot_iq4nl` of one row with four activations (see `super::int_dot4`).
    #[inline(always)]
    pub fn dot4_iq4nl(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4nl(row, xq) }
    #[inline(always)] pub fn dot8_iq4nl(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq4nl(row, xq) }
    #[inline(always)] pub fn dot16_iq4nl(row: &[u8], xq: [&[Q8K]; 16]) -> [f32; 16] { dotn_iq4nl(row, xq) }
    #[inline(always)]
    fn dotn_iq4nl<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let values = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
            let (m4, ones) = (_mm_set1_epi8(0xF), _mm256_set1_epi16(1));
            // Sums of the even and of the odd blocks, as the two accumulators of `dot_iq4nl`.
            let (mut even, mut odd) = ([_mm256_setzero_ps(); N], [_mm256_setzero_ps(); N]);
            let blk = |b: &[u8], i: usize, acc: &mut [__m256; N]| {
                let bits = _mm_loadu_si128(b.as_ptr().add(2) as *const __m128i);
                let w = _mm256_set_m128i(_mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4)),
                                         _mm_shuffle_epi8(values, _mm_and_si128(bits, m4)));
                let aw = _mm256_sign_epi8(w, w);
                for k in 0..N {
                    let y = &xq[k][i / 8];
                    let p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(q8(y, i % 8 * 32), w));
                    acc[k] = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(_mm256_madd_epi16(p16, ones)), acc[k]);
                }
            };
            let mut it = row.chunks_exact(36).enumerate();
            for (i, b2) in &mut it {
                blk(&b2[..18], 2 * i, &mut even);
                blk(&b2[18..], 2 * i + 1, &mut odd);
            }
            let n = row.len() / 18;
            if n % 2 == 1 { blk(&row[18 * (n - 1)..18 * n], n - 1, &mut even); }
            std::array::from_fn(|k| hsum(_mm256_add_ps(even[k], odd[k])))
        }
    }

    /// Pair sums `p` (16 i16) times `lo` (first 8, values 0..16) and `hi` (last 8), summed into 8 i32.
    #[inline(always)]
    unsafe fn udot_scale(p: __m256i, lo: i32, hi: i32) -> __m256i { unsafe {
        _mm256_madd_epi16(p, _mm256_set_m128i(_mm_set1_epi16(hi as i16), _mm_set1_epi16(lo as i16)))
    } }
    /// `(w · q8)` per 16 values times `lo` (first 16) and `hi` (last 16), for 32 weights in 0..=127.
    #[inline(always)]
    pub(super) unsafe fn udot32(w: __m256i, q8: __m256i, lo: i32, hi: i32) -> __m256i { unsafe { udot_scale(_mm256_maddubs_epi16(w, q8), lo, hi) } }
    /// `(w · q8)` times a uniform scale `s` across all 32 values.
    #[inline(always)]
    pub(super) unsafe fn udot32_1(w: __m256i, q8: __m256i, s: i32) -> __m256i { unsafe {
        _mm256_madd_epi16(_mm256_maddubs_epi16(w, q8), _mm256_set1_epi16(s as i16))
    } }
    /// Unpack the 8 (scale, min) pairs of a Q4_K / Q5_K block in 3 u32 loads (exact bits of `scale_min_k4`).
    #[inline(always)]
    pub(super) fn unpack_k4_sm(sc_bytes: &[u8]) -> (u64, u64) {
        let u0 = u32::from_le_bytes(sc_bytes[0..4].try_into().unwrap());
        let u1 = u32::from_le_bytes(sc_bytes[4..8].try_into().unwrap());
        let u2 = u32::from_le_bytes(sc_bytes[8..12].try_into().unwrap());
        let (k1, k2, k3) = (0x3f3f3f3fu32, 0x0f0f0f0fu32, 0x03030303u32);
        let sc = (u0 & k1) as u64 | (((u2 & k2) | (((u0 >> 6) & k3) << 4)) as u64) << 32;
        let mn = (u1 & k1) as u64 | ((((u2 >> 4) & k2) | (((u1 >> 6) & k3) << 4)) as u64) << 32;
        (sc, mn)
    }
    /// Exact integer sum `sum_{j=0..8} mn[j] * (y.bs[2j] + y.bs[2j+1])` via AVX2 `vpmaddwd`.
    #[inline(always)]
    unsafe fn k4_min_dot(mn: u64, y: &Q8K) -> i32 { unsafe {
        let m8 = _mm_cvtsi64_si128(mn as i64);
        let dup = _mm_unpacklo_epi8(m8, m8);
        let m16 = _mm256_cvtepu8_epi16(dup);
        let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
        hsum_i32(_mm256_madd_epi16(m16, bs))
    } }
    /// Eight copies of `d16(b) * d`, the same bits. A scalar f16 load compiles to `vpinsrw` into a register that the
    /// accumulator may hold, and then each block waits for the block before it; a broadcast has no such input.
    #[inline(always)]
    unsafe fn ds(b: &[u8], d: f32) -> __m256 { unsafe {
        #[cfg(target_feature = "f16c")]
        return _mm256_mul_ps(_mm256_cvtph_ps(_mm_set1_epi16(i16::from_le_bytes([b[0], b[1]]))), _mm256_set1_ps(d));
        #[cfg(not(target_feature = "f16c"))]
        _mm256_set1_ps(d16(b) * d)
    } }
    #[inline(always)]
    pub(super) unsafe fn q8(y: &Q8K, i: usize) -> __m256i { unsafe { _mm256_loadu_si256(y.qs.as_ptr().add(i) as *const __m256i) } }
    #[inline(always)]
    pub(super) unsafe fn ld(b: &[u8], i: usize) -> __m256i { unsafe { _mm256_loadu_si256(b[i..i + 32].as_ptr() as *const __m256i) } }
    /// Crumb `k` (bits 2k, 2k+1) of every byte.
    #[inline(always)]
    unsafe fn crumb(v: __m256i, k: usize) -> __m256i { unsafe {
        _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(2 * k as i32)), _mm256_set1_epi8(3))
    } }
    /// Compile-time immediate version of `crumb` (eliminates variable XMM shift).
    #[inline(always)]
    pub(super) unsafe fn crumb_c<const K: i32>(v: __m256i) -> __m256i { unsafe {
        let shifted = match K {
            0 => v,
            1 => _mm256_srli_epi16(v, 2),
            2 => _mm256_srli_epi16(v, 4),
            _ => _mm256_srli_epi16(v, 6),
        };
        _mm256_and_si256(shifted, _mm256_set1_epi8(3))
    } }

    pub fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let mut acc = _mm256_setzero_ps();
            for (b, y) in row.chunks_exact(66).zip(xq) {
                let mut sumi = _mm256_setzero_si256();
                for ib in 0..8 {
                    let g = |l: usize| IQ2XXS_GRID[b[2 + 8 * ib + l] as usize] as i64;
                    let aux = u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap());
                    let s = |l: u32| sg(((aux >> (7 * l)) & 127) as usize);
                    let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                    let dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8(y, 32 * ib), _mm256_set_epi64x(s(3), s(2), s(1), s(0))));
                    sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(dot, _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1)));
                }
                acc = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(sumi), acc);
            }
            0.125 * hsum(acc)
        }
    }

    /// `dot_iq2xxs` of one row with four activations (see `super::int_dot4`): the grid, signs and scale once.
    #[inline(always)]
    pub fn dot4_iq2xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xxs(row, xq) }
    /// Eight activations a row read (`super::int_dot8`), the same sums as one at a time.
    #[inline(always)] pub fn dot8_iq2xxs(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq2xxs(row, xq) }
    #[inline(always)] pub fn dot8_iq2xs(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq2xs(row, xq) }
    #[inline(always)] pub fn dot8_iq2s(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq2s(row, xq) }
    #[inline(always)] pub fn dot8_iq3xxs(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq3xxs(row, xq) }
    #[inline(always)] pub fn dot8_iq3s(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_iq3s(row, xq) }
    #[inline(always)]
    fn dotn_iq2xxs<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); N];
            for (i, b) in row.chunks_exact(66).enumerate() {
                let mut sumi = [_mm256_setzero_si256(); N];
                for ib in 0..8 {
                    let g = |l: usize| IQ2XXS_GRID[b[2 + 8 * ib + l] as usize] as i64;
                    let aux = u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap());
                    let s = |l: u32| sg(((aux >> (7 * l)) & 127) as usize);
                    let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                    let signs = _mm256_set_epi64x(s(3), s(2), s(1), s(0));
                    let sc = _mm256_set1_epi16(2 * (aux >> 28) as i16 + 1);
                    for k in 0..N {
                        let dot = _mm256_maddubs_epi16(grid, _mm256_sign_epi8(q8(&xq[k][i], 32 * ib), signs));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, sc));
                    }
                }
                for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
            }
            acc.map(|a| 0.125 * hsum(a))
        }
    }

    pub fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2s(row, [xq])[0] }
    #[inline(always)]
    pub fn dot4_iq2s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2s(row, xq) }
    #[inline(always)]
    fn dotn_iq2s<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            // As in dot_iq3s: byte k of a lane picks sign byte k / 8, then bit k % 8.
            let m1 = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
            let m2 = _mm256_set1_epi64x(0x8040201008040201u64 as i64);
            // Grid index high bits: word p of the 32 indices takes qh[p / 4] << (8 - 2 * (p % 4)) & 0x300.
            let hq0 = _mm256_set_epi64x(0x8003800380038003u64 as i64, 0x8002800280028002u64 as i64, 0x8001800180018001u64 as i64, 0x8000800080008000u64 as i64);
            let hq1 = _mm256_add_epi16(hq0, _mm256_set1_epi16(4));
            let hmul = _mm256_set1_epi64x(0x0004_0010_0040_0100);
            let h3 = _mm256_set1_epi16(0x300);
            // Scale words: the low lane takes byte 2 ib of the 16 block scales, the high lane byte 2 ib + 1.
            let sm0 = _mm256_set_epi64x(0x8001800180018001u64 as i64, 0x8001800180018001u64 as i64, 0x8000800080008000u64 as i64, 0x8000800080008000u64 as i64);
            let (sstep, n15) = (_mm256_set1_epi16(2), _mm_set1_epi8(15));
            let mut acc = [_mm256_setzero_ps(); N];
            for (i, b) in row.chunks_exact(82).enumerate() {
                let qh = _mm256_broadcastsi128_si256(_mm_loadl_epi64(b[66..74].as_ptr() as *const __m128i));
                let mut idx = [0u16; 32];
                for (h, hq) in [hq0, hq1].into_iter().enumerate() {
                    let lo = _mm256_cvtepu8_epi16(_mm_loadu_si128(b[2 + 16 * h..18 + 16 * h].as_ptr() as *const __m128i));
                    let hi = _mm256_and_si256(_mm256_mullo_epi16(_mm256_shuffle_epi8(qh, hq), hmul), h3);
                    _mm256_storeu_si256(idx[16 * h..].as_mut_ptr() as *mut __m256i, _mm256_or_si256(lo, hi));
                }
                let sc = _mm_loadl_epi64(b[74..82].as_ptr() as *const __m128i);
                let sc = _mm_unpacklo_epi8(_mm_and_si128(sc, n15), _mm_and_si128(_mm_srli_epi16(sc, 4), n15));
                let sc = _mm256_broadcastsi128_si256(_mm_add_epi8(_mm_add_epi8(sc, sc), _mm_set1_epi8(1)));
                let (mut sm, mut sumi) = (sm0, [_mm256_setzero_si256(); N]);
                for ib in 0..8 {
                    let g = |l: usize| IQ2S_GRID[idx[4 * ib + l] as usize & 1023] as i64;
                    let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                    let sb = i32::from_le_bytes(b[34 + 4 * ib..38 + 4 * ib].try_into().unwrap());
                    let s = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(sb), m1), m2), m2);
                    let ls = _mm256_shuffle_epi8(sc, sm);
                    for k in 0..N {
                        let dot = _mm256_maddubs_epi16(grid, _mm256_sub_epi8(_mm256_xor_si256(s, q8(&xq[k][i], 32 * ib)), s));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(dot, ls));
                    }
                    sm = _mm256_add_epi16(sm, sstep);
                }
                for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
            }
            acc.map(|a| 0.125 * hsum(a))
        }
    }

    pub fn dot_iq1s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq1s(row, [xq])[0] }
    #[inline(always)]
    pub fn dot4_iq1s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq1s(row, xq) }
    #[inline(always)]
    fn dotn_iq1s<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); N];
            let mut sumf = [0f32; N];
            for (i, b) in row.chunks_exact(50).enumerate() {
                let mut sumi = [_mm256_setzero_si256(); N];
                for ib in 0..8 {
                    let qh = u16::from_le_bytes([b[34 + 2 * ib], b[35 + 2 * ib]]) as usize;
                    let g = |l: usize| IQ1S_GRID[b[2 + 4 * ib + l] as usize | ((qh >> (3 * l)) & 7) << 8] as i64;
                    let ls = _mm256_set1_epi16(2 * ((qh >> 12) & 7) as i16 + 1);
                    // Grid values (-1, 0, 1) times q8 in pairs: maddubs needs an unsigned first operand, so |g| and sign(q8, g).
                    let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                    let ag = _mm256_sign_epi8(grid, grid);
                    for k in 0..N {
                        let p = _mm256_maddubs_epi16(ag, _mm256_sign_epi8(q8(&xq[k][i], 32 * ib), grid));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p, ls));
                    }
                }
                // Delta term: sum of ±scale (sign in bit 15 of qh) times each 32 values' q8 sum.
                let qh = _mm_loadu_si128(b[34..50].as_ptr() as *const __m128i);
                let ls = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12), _mm_set1_epi16(7)), 1), _mm_set1_epi16(1));
                let ls = _mm_sign_epi16(ls, _mm_or_si128(qh, _mm_set1_epi16(1)));
                let (l0, l1) = (_mm_unpacklo_epi16(ls, ls), _mm_unpackhi_epi16(ls, ls));
                for k in 0..N {
                    let y = &xq[k][i];
                    let bs = |i: usize| _mm_loadu_si128(y.bs[8 * i..].as_ptr() as *const __m128i);
                    let s = _mm_add_epi32(_mm_madd_epi16(l0, bs(0)), _mm_madd_epi16(l1, bs(1)));
                    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
                    let s1 = _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01)));
                    acc[k] = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
                    sumf[k] += d16(b) * y.d * 0.125 * s1 as f32;
                }
            }
            std::array::from_fn(|k| hsum(acc[k]) + sumf[k])
        }
    }

    /// IQ1_M weights plus 9 (8 * grid + 8, plus 2 when the delta is +1), indexed by the 8 grid bits, then 3 high grid
    /// bits and the delta sign bit (a qh nibble).
    static IQ1M_W: std::sync::LazyLock<Box<[u64; 4096]>> = std::sync::LazyLock::new(|| {
        let mut t = Box::new([0u64; 4096]);
        for (i, w) in t.iter_mut().enumerate() {
            let d = if i & 2048 != 0 { 8 } else { 10 };
            *w = u64::from_le_bytes(IQ1S_GRID[i & 2047].to_le_bytes().map(|g| (8 * g as i8 + d) as u8));
        }
        t
    });

    pub fn dot_iq1m(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq1m(row, [xq])[0] }
    #[inline(always)]
    pub fn dot4_iq1m(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq1m(row, xq) }
    #[inline(always)]
    fn dotn_iq1m<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let (t, nine) = (&**IQ1M_W, _mm256_set1_epi8(9));
            let mut acc = [_mm256_setzero_ps(); N];
            for (i, b) in row.chunks_exact(56).enumerate() {
                // Weights 8 * grid + delta (-9..=9), so one 0.125 at the end gives grid + delta / 8. The table holds
                // them plus 9 (unsigned for maddubs), taken off the pair sums again with 9 * q8.
                let sc = u64::from_le_bytes(b[48..56].try_into().unwrap());
                let ls: [i16; 16] = std::array::from_fn(|i| 2 * ((sc >> (16 * (i / 4) + 3 * (i % 4))) & 7) as i16 + 1);
                let mut sumi = [_mm256_setzero_si256(); N];
                for ib in 0..8 {
                    let lsv = _mm256_set_m128i(_mm_set1_epi16(ls[2 * ib + 1]), _mm_set1_epi16(ls[2 * ib]));
                    let qh = u16::from_le_bytes([b[32 + 2 * ib], b[33 + 2 * ib]]) as usize;
                    let g = |l: usize| t[b[4 * ib + l] as usize | ((qh >> (4 * l)) & 15) << 8] as i64;
                    let grid = _mm256_set_epi64x(g(3), g(2), g(1), g(0));
                    for k in 0..N {
                        let q = q8(&xq[k][i], 32 * ib);
                        let p = _mm256_sub_epi16(_mm256_maddubs_epi16(grid, q), _mm256_maddubs_epi16(nine, q));
                        sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p, lsv));
                    }
                }
                let d = iq1m_d(b);
                for k in 0..N { acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d * xq[k][i].d), _mm256_cvtepi32_ps(sumi[k]), acc[k]); }
            }
            acc.map(|a| 0.125 * hsum(a))
        }
    }

    pub fn dot_q2k(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let mut sumf = 0f32;
            for (b, y) in row.chunks_exact(84).zip(xq) {
                let sc = &b[0..16];
                let mut sumi = _mm256_setzero_si256();
                for n in 0..2 {
                    let bits = ld(b, 16 + 32 * n);
                    for k in 0..4 {
                        let g = 8 * n + 2 * k;
                        sumi = _mm256_add_epi32(sumi, udot32(crumb(bits, k), q8(y, 32 * (4 * n + k)), (sc[g] & 0xF) as i32, (sc[g + 1] & 0xF) as i32));
                    }
                }
                let mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128(sc.as_ptr() as *const __m128i), 4), _mm_set1_epi8(0xF)));
                let m = _mm256_madd_epi16(mins, _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i));
                sumf += y.d * d16(&b[80..]) * hsum_i32(sumi) as f32 - y.d * d16(&b[82..]) * hsum_i32(m) as f32;
            }
            sumf
        }
    }

    /// `dot_q2k` of one row with four activations (see `super::int_dot4`).
    #[inline(always)]
    pub fn dot4_q2k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        dotn_q2k(row, xq)
    }

    #[inline(always)]
    pub(super) fn dotn_q2k<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let mut sumf = [0f32; N];
            for (i, b) in row.chunks_exact(84).enumerate() {
                let sc = &b[0..16];
                let mut sumi = [_mm256_setzero_si256(); N];
                for n in 0..2 {
                    let bits = ld(b, 16 + 32 * n);
                    for kk in 0..4 {
                        let g = 8 * n + 2 * kk;
                        let w = crumb(bits, kk);
                        for k in 0..N {
                            sumi[k] = _mm256_add_epi32(sumi[k], udot32(w, q8(&xq[k][i], 32 * (4 * n + kk)), (sc[g] & 0xF) as i32, (sc[g + 1] & 0xF) as i32));
                        }
                    }
                }
                let mins = _mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(_mm_loadu_si128(sc.as_ptr() as *const __m128i), 4), _mm_set1_epi8(0xF)));
                let (d, dm) = (d16(&b[80..]), d16(&b[82..]));
                let m: [__m256i; N] = std::array::from_fn(|k| _mm256_madd_epi16(mins, _mm256_loadu_si256(xq[k][i].bs.as_ptr() as *const __m256i)));
                if N == 4 {
                    let h: [i32; 8] = std::mem::transmute(hsum8([sumi[0], sumi[1], sumi[2], sumi[3], m[0], m[1], m[2], m[3]]));
                    for k in 0..N { let y = &xq[k][i]; sumf[k] += y.d * d * h[k] as f32 - y.d * dm * h[4 + k] as f32; }
                } else {
                    for k in 0..N {
                        let y = &xq[k][i];
                        sumf[k] += y.d * d * hsum_i32(sumi[k]) as f32 - y.d * dm * hsum_i32(m[k]) as f32;
                    }
                }
            }
            sumf
        }
    }

    /// `dot_q3k` of one row with four activations (see `super::int_dot4`).
    #[inline(always)]
    pub fn dot4_q3k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        dotn_q3k(row, xq)
    }

    #[inline(always)]
    pub(super) fn dotn_q3k<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let mut sumf = [0f32; N];
            for (i, b) in row.chunks_exact(110).enumerate() {
                let (hm, sc) = (ld(b, 0), crate::quant::q3k_scales(b));
                let mut sumi = [_mm256_setzero_si256(); N];
                for n in 0..2 {
                    let bits = ld(b, 32 + 32 * n);
                    for kk4 in 0..4 {
                        let kk = 4 * n + kk4;
                        let mask = _mm256_set1_epi8(1 << kk);
                        let low = _mm256_cmpeq_epi8(_mm256_and_si256(hm, mask), _mm256_setzero_si256());
                        let w = _mm256_sub_epi8(crumb(bits, kk4), _mm256_and_si256(low, _mm256_set1_epi8(4)));
                        let aw = _mm256_sign_epi8(w, w);
                        let s = _mm256_set_m128i(_mm_set1_epi16(sc[2 * kk + 1] as i16 - 32), _mm_set1_epi16(sc[2 * kk] as i16 - 32));
                        for k in 0..N {
                            let p = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(q8(&xq[k][i], 32 * kk), w));
                            sumi[k] = _mm256_add_epi32(sumi[k], _mm256_madd_epi16(p, s));
                        }
                    }
                }
                let d = d16(&b[108..]);
                let h = if N == 4 {
                    let z = _mm256_setzero_si256();
                    let h: [i32; 8] = std::mem::transmute(hsum8([sumi[0], sumi[1], sumi[2], sumi[3], z, z, z, z]));
                    std::array::from_fn::<_, N, _>(|k| h[k])
                } else {
                    sumi.map(|v| hsum_i32(v))
                };
                for k in 0..N { sumf[k] += d * xq[k][i].d * h[k] as f32; }
            }
            sumf
        }
    }

    pub fn dot_q3k(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let mut sumf = 0f32;
            for (b, y) in row.chunks_exact(110).zip(xq) {
                let (hm, sc) = (ld(b, 0), crate::quant::q3k_scales(b));
                let mut sumi = _mm256_setzero_si256();
                for n in 0..2 {
                    let bits = ld(b, 32 + 32 * n);
                    for k in 0..4 {
                        let kk = 4 * n + k;
                        // Weight = crumb - 4 where the high bit is clear; signs moved onto q8 for maddubs.
                        let mask = _mm256_set1_epi8(1 << kk);
                        let low = _mm256_cmpeq_epi8(_mm256_and_si256(hm, mask), _mm256_setzero_si256());
                        let w = _mm256_sub_epi8(crumb(bits, k), _mm256_and_si256(low, _mm256_set1_epi8(4)));
                        let p = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8(y, 32 * kk), w));
                        let s = _mm256_set_m128i(_mm_set1_epi16(sc[2 * kk + 1] as i16 - 32), _mm_set1_epi16(sc[2 * kk] as i16 - 32));
                        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(p, s));
                    }
                }
                sumf += d16(&b[108..]) * y.d * hsum_i32(sumi) as f32;
            }
            sumf
        }
    }

    /// The 64 crumbs of a Q2_0 block in element order, as two vectors of 32 bytes.
    #[cfg(all(target_feature = "avx512vbmi", target_feature = "avx512vl"))]
    #[inline(always)]
    unsafe fn q2_0_crumbs(b: &[u8]) -> (__m256i, __m256i) { unsafe {
        // Output byte i of qword t takes bits 16 t + 2 i of the source qword: element 8 t + i of 32.
        let ctl = _mm256_set_epi64x(0x3e3c3a3836343230, 0x2e2c2a2826242220, 0x1e1c1a1816141210, 0x0e0c0a0806040200);
        let h = |o: usize| _mm256_and_si256(_mm256_multishift_epi64_epi8(ctl, _mm256_set1_epi64x(i64::from_le_bytes(b[o..o + 8].try_into().unwrap()))), _mm256_set1_epi8(3));
        (h(2), h(10))
    } }
    #[cfg(not(all(target_feature = "avx512vbmi", target_feature = "avx512vl")))]
    #[inline(always)]
    unsafe fn q2_0_crumbs(b: &[u8]) -> (__m256i, __m256i) { unsafe {
        let v = _mm_loadu_si128(b[2..18].as_ptr() as *const __m128i);
        let c = |k: i32| _mm_and_si128(_mm_srl_epi16(v, _mm_cvtsi32_si128(2 * k)), _mm_set1_epi8(3));
        let (c0, c1, c2, c3) = (c(0), c(1), c(2), c(3));
        // Re-interleave the crumbs into element order: byte k holds elements 4k..4k+3.
        let (lo01, lo23) = (_mm_unpacklo_epi8(c0, c1), _mm_unpacklo_epi8(c2, c3));
        let (hi01, hi23) = (_mm_unpackhi_epi8(c0, c1), _mm_unpackhi_epi8(c2, c3));
        (_mm256_set_m128i(_mm_unpackhi_epi16(lo01, lo23), _mm_unpacklo_epi16(lo01, lo23)),
         _mm256_set_m128i(_mm_unpackhi_epi16(hi01, hi23), _mm_unpacklo_epi16(hi01, hi23)))
    } }
    pub fn dot_q2_0(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let (mut acc, mut sumf) = (_mm256_setzero_ps(), 0f32);
            let ones = _mm256_set1_epi16(1);
            for (sb, y) in row.chunks(72).zip(xq) {
                // The sums of y over each 64 values, in lanes 0, 1, 4 and 5.
                let bs = _mm256_madd_epi16(_mm256_loadu_si256(y.bs.as_ptr() as *const __m256i), ones);
                let mut m = [0f32; 8];
                _mm256_storeu_ps(m.as_mut_ptr(), _mm256_cvtepi32_ps(_mm256_hadd_epi32(bs, bs)));
                for (j, b) in sb.chunks_exact(18).enumerate() {
                    let (w0, w1) = q2_0_crumbs(b);
                    let p = _mm256_add_epi16(_mm256_maddubs_epi16(w0, q8(y, 64 * j)), _mm256_maddubs_epi16(w1, q8(y, 64 * j + 32)));
                    let d = d16(b) * y.d;
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones)), acc);
                    sumf -= d * m[j + j / 2 * 2];
                }
            }
            hsum(acc) + sumf
        }
    }

    /// `dot_q2_0` of one row with four activations (see `super::int_dot4`): each block's crumbs are decoded once,
    /// and every lane runs `dot_q2_0`'s operations in its order.
    pub fn dot4_q2_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q2_0(row, xq) }
    #[inline(always)] pub fn dot8_q2_0(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { dotn_q2_0(row, xq) }
    #[inline(always)] pub fn dot16_q2_0(row: &[u8], xq: [&[Q8K]; 16]) -> [f32; 16] { dotn_q2_0(row, xq) }
    #[inline(always)]
    fn dotn_q2_0<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let (mut acc, mut sumf) = ([_mm256_setzero_ps(); N], [0f32; N]);
            let ones = _mm256_set1_epi16(1);
            for (i, sb) in row.chunks(72).enumerate() {
                let m: [[f32; 8]; N] = std::array::from_fn(|k| {
                    let bs = _mm256_madd_epi16(_mm256_loadu_si256(xq[k][i].bs.as_ptr() as *const __m256i), ones);
                    let mut m = [0f32; 8];
                    _mm256_storeu_ps(m.as_mut_ptr(), _mm256_cvtepi32_ps(_mm256_hadd_epi32(bs, bs)));
                    m
                });
                for (j, b) in sb.chunks_exact(18).enumerate() {
                    let (w0, w1) = q2_0_crumbs(b);
                    let db = d16(b);
                    for k in 0..N {
                        let y = &xq[k][i];
                        let p = _mm256_add_epi16(_mm256_maddubs_epi16(w0, q8(y, 64 * j)), _mm256_maddubs_epi16(w1, q8(y, 64 * j + 32)));
                        let d = db * y.d;
                        acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones)), acc[k]);
                        sumf[k] -= d * m[k][j + j / 2 * 2];
                    }
                }
            }
            std::array::from_fn(|k| hsum(acc[k]) + sumf[k])
        }
    }

    /// Q4_0, Q4_1, Q5_0, Q5_1 (scalar `dot_q4`).
    pub fn dot_q4<const T: u8>(row: &[u8], xq: &[Q8K]) -> f32 {
        let (bb, oh, oq) = super::q4_layout(T);
        unsafe {
            let (m4, ones, mut acc, mut sumf) = (_mm_set1_epi8(0xF), _mm256_set1_epi16(1), _mm256_setzero_ps(), 0f32);
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let (y, o) = (&xq[i / 8], i % 8 * 32);
                let q = _mm_loadu_si128(b[oq..oq + 16].as_ptr() as *const __m128i);
                let mut w = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q, 4), m4), _mm_and_si128(q, m4));
                if oh > 0 {  // bit j of qh as 16 in byte j (llama.cpp bytes_from_bits_32)
                    let qh = i32::from_le_bytes(b[oh..oh + 4].try_into().unwrap());
                    let sh = _mm256_shuffle_epi8(_mm256_set1_epi32(qh), _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0));
                    let set = _mm256_cmpeq_epi8(_mm256_or_si256(sh, _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe)), _mm256_set1_epi64x(-1));
                    w = _mm256_or_si256(w, _mm256_and_si256(set, _mm256_set1_epi8(16)));
                }
                let s = _mm256_madd_epi16(_mm256_maddubs_epi16(w, q8(y, o)), ones);
                acc = _mm256_fmadd_ps(ds(b, y.d), _mm256_cvtepi32_ps(s), acc);
                sumf += super::q4_min(T, b) * y.d * (y.bs[o / 16] as i32 + y.bs[o / 16 + 1] as i32) as f32;
            }
            hsum(acc) + sumf
        }
    }

    /// Horizontal sum of eight i32.
    #[inline(always)]
    unsafe fn hsum_i32(v: __m256i) -> i32 { unsafe {
        let s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
        let s = _mm_add_epi32(s, _mm_unpackhi_epi64(s, s));
        _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32::<1>(s)))
    } }

    /// Lane j: the sum of the eight i32 of `v[j]` (exact, as eight `hsum_i32`).
    #[inline(always)]
    unsafe fn hsum8(v: [__m256i; 8]) -> __m256i { unsafe {
        let a = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
        let b = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]), _mm256_hadd_epi32(v[6], v[7]));
        _mm256_add_epi32(_mm256_permute2x128_si256::<0x20>(a, b), _mm256_permute2x128_si256::<0x31>(a, b))
    } }

    /// Q8_0 times activation `y` over the blocks (up to 8, one Q8_K block) at `b`, added to `sumf` in the steps of
    /// the scalar `dot_q8_0`: d16 * y.d * sum per block, in order.
    #[inline(always)]
    unsafe fn q8_0_8(b: &[u8], y: &Q8K, sumf: &mut f32) { unsafe {
        let ones = _mm256_set1_epi16(1);
        let s = |j: usize| {
            let w = _mm256_loadu_si256(b[34 * j + 2..].as_ptr() as *const __m256i);
            _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(q8(y, 32 * j), w)), ones)
        };
        if b.len() < 272 {
            for j in 0..b.len() / 34 { *sumf += d16(&b[34 * j..]) * y.d * hsum_i32(s(j)) as f32; }
            return;
        }
        #[cfg(target_feature = "f16c")]
        let d = {
            let half = |i: usize| i16::from_le_bytes([b[i], b[i + 1]]);
            let halves = _mm_setr_epi16(half(0), half(34), half(68), half(102), half(136), half(170), half(204), half(238));
            _mm256_mul_ps(_mm256_cvtph_ps(halves), _mm256_set1_ps(y.d))
        };
        #[cfg(not(target_feature = "f16c"))]
        let d = _mm256_mul_ps(_mm256_setr_ps(d16(b), d16(&b[34..]), d16(&b[68..]), d16(&b[102..]), d16(&b[136..]), d16(&b[170..]), d16(&b[204..]), d16(&b[238..])), _mm256_set1_ps(y.d));
        for v in std::mem::transmute::<__m256, [f32; 8]>(_mm256_mul_ps(d, _mm256_cvtepi32_ps(hsum8(std::array::from_fn(s))))) { *sumf += v; }
    } }

    /// Q4_K with the integer sums of the scalar `dot_q4k` and its float steps per block in its order, so this,
    /// `dot4_q4k` and the 8-row prefill kernel `q4k_x8` give the same bits.
    pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 { dot4_q4k_n(row, [xq])[0] }

    /// Two `Q4_K` rows against the same `Q8K` activation, sharing activation loads and bit-identical to `dot_q4k`.
    #[inline(always)]
    pub(crate) fn dot2_rows_q4k(row0: &[u8], row1: &[u8], xq: &[Q8K]) -> [f32; 2] {
        unsafe {
            let m4 = _mm256_set1_epi8(0xF);
            let (mut sumf0, mut sumf1) = (0f32, 0f32);
            let nb = (row0.len() / 144).min(row1.len() / 144).min(xq.len());
            let (p0, p1) = (row0.as_ptr(), row1.as_ptr());
            for (i, ((b0, b1), y)) in row0.chunks_exact(144).zip(row1.chunks_exact(144)).zip(xq).take(nb).enumerate() {
                if i + 1 < nb {
                    let next_off = (i + 1) * 144;
                    _mm_prefetch(p0.add(next_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p0.add(next_off + 64) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p1.add(next_off) as *const i8, _MM_HINT_T0);
                    _mm_prefetch(p1.add(next_off + 64) as *const i8, _MM_HINT_T0);
                }
                let (sc0, mn0) = unpack_k4_sm(&b0[4..16]);
                let (sc1, mn1) = unpack_k4_sm(&b1[4..16]);
                let (mut sumi0, mut sumi1) = (_mm256_setzero_si256(), _mm256_setzero_si256());
                for j in 0..4 {
                    let q0 = q8(y, 64 * j);
                    let q1 = q8(y, 64 * j + 32);

                    let bits0 = ld(b0, 16 + 32 * j);
                    let s00 = ((sc0 >> (16 * j)) & 0xFF) as i32;
                    let s01 = ((sc0 >> (16 * j + 8)) & 0xFF) as i32;
                    let (w00, w01) = (_mm256_and_si256(bits0, m4), _mm256_and_si256(_mm256_srli_epi16(bits0, 4), m4));
                    sumi0 = _mm256_add_epi32(sumi0, udot32_1(w00, q0, s00));
                    sumi0 = _mm256_add_epi32(sumi0, udot32_1(w01, q1, s01));

                    let bits1 = ld(b1, 16 + 32 * j);
                    let s10 = ((sc1 >> (16 * j)) & 0xFF) as i32;
                    let s11 = ((sc1 >> (16 * j + 8)) & 0xFF) as i32;
                    let (w10, w11) = (_mm256_and_si256(bits1, m4), _mm256_and_si256(_mm256_srli_epi16(bits1, 4), m4));
                    sumi1 = _mm256_add_epi32(sumi1, udot32_1(w10, q0, s10));
                    sumi1 = _mm256_add_epi32(sumi1, udot32_1(w11, q1, s11));
                }
                let (d0, dm0) = (d16(b0), d16(&b0[2..]));
                let (d1, dm1) = (d16(b1), d16(&b1[2..]));
                sumf0 += d0 * y.d * hsum_i32(sumi0) as f32 - dm0 * y.d * k4_min_dot(mn0, y) as f32;
                sumf1 += d1 * y.d * hsum_i32(sumi1) as f32 - dm1 * y.d * k4_min_dot(mn1, y) as f32;
            }
            [sumf0, sumf1]
        }
    }

    #[inline(always)]
    pub(crate) fn dot2_q4k(row: &[u8], xq: [&[Q8K]; 2]) -> [f32; 2] { dot4_q4k_n(row, xq) }

    #[inline(always)]
    pub(crate) fn dot3_q4k(row: &[u8], xq: [&[Q8K]; 3]) -> [f32; 3] { dot4_q4k_n(row, xq) }

    /// `dot_q4k` of one row with four activations (see `super::int_dot4`).
    #[inline(always)]
    pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dot4_q4k_n(row, xq) }

    #[inline(always)]
    pub(super) fn dot4_q4k_n<const T: usize>(row: &[u8], xq: [&[Q8K]; T]) -> [f32; T] {
        unsafe {
            let m4 = _mm256_set1_epi8(0xF);
            let mut sumf = [0f32; T];
            let nb = xq.iter().map(|x| x.len()).min().unwrap_or(0).min(row.len() / 144);
            for (i, b) in row.chunks_exact(144).take(nb).enumerate() {
                let (sc, mn) = unpack_k4_sm(&b[4..16]);
                let mut sumi = [_mm256_setzero_si256(); T];
                for j in 0..4 {
                    let bits = ld(b, 16 + 32 * j);
                    let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                    let (w0, w1) = (_mm256_and_si256(bits, m4), _mm256_and_si256(_mm256_srli_epi16(bits, 4), m4));
                    for k in 0..T {
                        let y = xq[k].get_unchecked(i);
                        sumi[k] = _mm256_add_epi32(sumi[k], udot32_1(w0, q8(y, 64 * j), s0));
                        sumi[k] = _mm256_add_epi32(sumi[k], udot32_1(w1, q8(y, 64 * j + 32), s1));
                    }
                }
                let (d, dm) = (d16(b), d16(&b[2..]));
                for k in 0..T {
                    let y = xq[k].get_unchecked(i);
                    let m = k4_min_dot(mn, y);
                    sumf[k] += d * y.d * hsum_i32(sumi[k]) as f32 - dm * y.d * m as f32;
                }
            }
            sumf
        }
    }

    /// Eight bytes at `p` as eight i32 lanes.
    #[inline(always)]
    unsafe fn lanes(p: *const u8) -> __m256i { unsafe { _mm256_cvtepu8_epi32(_mm_loadl_epi64(p as *const __m128i)) } }

    /// Interleaves 8 Q4_K rows of `rb` bytes from `w` into `tile` (`super::X8_BLOCK` per block of 256 columns).
    pub fn repack_q4k_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
        let (k1, k2, k3) = (0x3f3f3f3fu32, 0x0f0f0f0fu32, 0x03030303u32);
        for (i, t) in tile.chunks_exact_mut(super::X8_BLOCK).enumerate() {
            let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 144 * i..][..144]);
            for r in 0..8 {
                t[4 * r..4 * r + 4].copy_from_slice(&d16(b[r]).to_le_bytes());
                t[32 + 4 * r..36 + 4 * r].copy_from_slice(&d16(&b[r][2..]).to_le_bytes());
                // The 8 scales and 8 mins of `scale_min_k4`, four at a time (llama.cpp's utmp masks).
                let u = |o: usize| u32::from_le_bytes(b[r][4 + o..8 + o].try_into().unwrap());
                let (u0, u1, u2) = (u(0), u(4), u(8));
                let sc = (u0 & k1) as u64 | (((u2 & k2) | ((u0 >> 6) & k3) << 4) as u64) << 32;
                let mn = (u1 & k1) as u64 | ((((u2 >> 4) & k2) | ((u1 >> 6) & k3) << 4) as u64) << 32;
                for s in 0..8 { t[64 + 8 * s + r] = (sc >> (8 * s)) as u8; t[128 + 8 * s + r] = (mn >> (8 * s)) as u8; }
            }
            // The 4-byte runs: an 8x8 transpose of 32-bit lanes per 32 bytes of the 8 rows.
            unsafe {
                for c in 0..4 { runs8(std::array::from_fn(|r| ld(b[r], 16 + 32 * c)), t.as_mut_ptr().add(192 + 256 * c)); }
            }
        }
    }

    /// 32 bytes of each of 8 rows as 8 runs of 4 bytes at `o`: run k (32 bytes at o + 32k) holds bytes 4k..4k+4 of
    /// rows 0..8 in row order (an 8x8 transpose of 32-bit lanes).
    #[inline(always)]
    unsafe fn runs8(v: [__m256i; 8], o: *mut u8) { unsafe {
        let t0: [__m256i; 4] = std::array::from_fn(|h| _mm256_unpacklo_epi32(v[2 * h], v[2 * h + 1]));
        let t1: [__m256i; 4] = std::array::from_fn(|h| _mm256_unpackhi_epi32(v[2 * h], v[2 * h + 1]));
        let u = [_mm256_unpacklo_epi64(t0[0], t0[1]), _mm256_unpackhi_epi64(t0[0], t0[1]), _mm256_unpacklo_epi64(t1[0], t1[1]), _mm256_unpackhi_epi64(t1[0], t1[1]),
            _mm256_unpacklo_epi64(t0[2], t0[3]), _mm256_unpackhi_epi64(t0[2], t0[3]), _mm256_unpacklo_epi64(t1[2], t1[3]), _mm256_unpackhi_epi64(t1[2], t1[3])];
        for k in 0..4 {
            _mm256_storeu_si256(o.add(32 * k) as *mut __m256i, _mm256_permute2x128_si256::<0x20>(u[k], u[k + 4]));
            _mm256_storeu_si256(o.add(32 * k + 128) as *mut __m256i, _mm256_permute2x128_si256::<0x31>(u[k], u[k + 4]));
        }
    } }

    /// Interleaves 8 Q6_K rows of `rb` bytes from `w` into `tile` (`super::Q6_X8_BLOCK` per block of 256 columns):
    /// d[8] as f32 (32), the 16 scales as [group][row] bytes (128), and the 256 unsigned 6-bit codes of each row in
    /// value order as 64 runs of 4 bytes, run k of rows 0..8 together (2048). A weight is d * scale * (code - 32).
    pub fn repack_q6k_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
        for (i, t) in tile.chunks_exact_mut(super::Q6_X8_BLOCK).enumerate() {
            let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 210 * i..][..210]);
            for r in 0..8 {
                t[4 * r..4 * r + 4].copy_from_slice(&d16(&b[r][208..]).to_le_bytes());
                for g in 0..16 { t[32 + 8 * g + r] = b[r][192 + g]; }
            }
            // The codes as `dot_q6k` builds them: vector 4n + k holds values 128n + 32k .. +32.
            unsafe {
                let m4 = _mm256_set1_epi8(0xF);
                for n in 0..2 {
                    for k in 0..4 {
                        let code = |r: usize| {
                            let lo = ld(b[r], 64 * n + 32 * (k % 2));
                            let lo = if k < 2 { _mm256_and_si256(lo, m4) } else { _mm256_and_si256(_mm256_srli_epi16(lo, 4), m4) };
                            _mm256_or_si256(lo, _mm256_slli_epi16(crumb(ld(b[r], 128 + 32 * n), k), 4))
                        };
                        runs8(std::array::from_fn(code), t.as_mut_ptr().add(160 + 256 * (4 * n + k)));
                    }
                }
            }
        }
    }

    /// 8 Q3_K rows in the layout of `repack_q6k_x8`: d[8], the 16 scales less 32 as signed bytes, and the codes plus
    /// 4 (0..8), so a weight is d * scale * (code - 4), as in `dot_q3k`.
    pub fn repack_q3k_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
        for (i, t) in tile.chunks_exact_mut(super::Q6_X8_BLOCK).enumerate() {
            let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 110 * i..][..110]);
            for r in 0..8 {
                t[4 * r..4 * r + 4].copy_from_slice(&d16(&b[r][108..]).to_le_bytes());
                let sc = crate::quant::q3k_scales(b[r]);
                for g in 0..16 { t[32 + 8 * g + r] = (sc[g] as i32 - 32) as i8 as u8; }
            }
            unsafe {
                for v in 0..8 {
                    // Values 32v..32v+32: crumb v % 4 of the bytes at 32 + 32(v / 4), plus 4 where bit v of the mask is set.
                    let code = |r: usize| {
                        let hi = _mm256_and_si256(_mm256_srl_epi16(ld(b[r], 0), _mm_cvtsi32_si128(v as i32)), _mm256_set1_epi8(1));
                        _mm256_or_si256(crumb(ld(b[r], 32 + 32 * (v / 4)), v % 4), _mm256_slli_epi16(hi, 2))
                    };
                    runs8(std::array::from_fn(code), t.as_mut_ptr().add(160 + 256 * v));
                }
            }
        }
    }

    /// 8 Q2_K rows in a `super::Q2_X8_BLOCK` tile: the layout of `repack_q6k_x8` with the 4-bit scales and the codes
    /// (0..4), then dmin[8] as f32 (2208) and the 16 mins as [group][row] bytes (2240), as in `dot_q2k`.
    pub fn repack_q2k_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
        for (i, t) in tile.chunks_exact_mut(super::Q2_X8_BLOCK).enumerate() {
            let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 84 * i..][..84]);
            for r in 0..8 {
                t[4 * r..4 * r + 4].copy_from_slice(&d16(&b[r][80..]).to_le_bytes());
                t[2208 + 4 * r..2212 + 4 * r].copy_from_slice(&d16(&b[r][82..]).to_le_bytes());
                for g in 0..16 { t[32 + 8 * g + r] = b[r][g] & 0xF; t[2240 + 8 * g + r] = b[r][g] >> 4; }
            }
            unsafe {
                for v in 0..8 { runs8(std::array::from_fn(|r| crumb(ld(b[r], 16 + 32 * (v / 4)), v % 4)), t.as_mut_ptr().add(160 + 256 * v)); }
            }
        }
    }

    /// The low 16 bits of the i32 lanes of `lo` and `hi` as one i16 pair a lane, for `_mm256_madd_epi16`.
    #[inline(always)]
    unsafe fn pair16(lo: __m256i, hi: __m256i) -> __m256i { unsafe { _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi32(0xFFFF)), _mm256_slli_epi32(hi, 16)) } }

    /// Scores 16-group K-quants (Q6_K, Q3_K, Q2_K) for the 8 rows of one tile.
    ///
    /// Lane `r` collects row `r`. A weight is `d * scale * (code - OFF)`, less
    /// `dmin * min` where the block holds mins (Q2_K). Per row the integer sums
    /// and float steps match the scalar dot, so the bits are the same.
    ///
    /// Args:
    ///     tile: Repacked 8-row tile (`repack_q6k_x8`, `repack_q3k_x8`, or
    ///         `repack_q2k_x8`), `BB` bytes per block.
    ///     xq: `T` Q8_K activation streams.
    ///
    /// Returns:
    ///     `T` arrays of 8 f32 row dots.
    ///
    /// `V` selects the integer product: `0` AVX2 maddubs, `1` AVX-512VL/VNNI
    /// EVEX `vpdpbusd`, `2` base AVX-VNNI VEX `vpdpbusd`.
    #[inline(always)]
    pub fn k16_x8<const T: usize, const V: u8, const OFF: i32, const BB: usize>(tile: &[u8], xq: [&[Q8K]; T]) -> [[f32; 8]; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            for (i, t) in tile.chunks_exact(BB).enumerate() {
                let p = t.as_ptr();
                let sc: [__m256i; 16] = std::array::from_fn(|g| _mm256_cvtepi8_epi32(_mm_loadl_epi64(p.add(32 + 8 * g) as *const __m128i)));
                let mut isum = [_mm256_setzero_si256(); T];
                for g in 0..16 {
                    // Group g: 16 values in 4 runs; codes <= 63 times q8 <= 128, two pairs a lane, stay within i16.
                    let w: [__m256i; 4] = std::array::from_fn(|k| _mm256_loadu_si256(p.add(160 + 32 * (4 * g + k)) as *const __m256i));
                    let s2 = pair16(sc[g], sc[g]);
                    for u in 0..T {
                        let q = xq[u][i].qs.as_ptr().add(16 * g);
                        let qb = |k: usize| _mm256_set1_epi32((q.add(4 * k) as *const i32).read_unaligned());
                        if V == 1 {
                            let mut a = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w[0], qb(0));
                            for k in 1..4 { a = _mm256_dpbusd_epi32(a, w[k], qb(k)); }
                            isum[u] = _mm256_add_epi32(isum[u], _mm256_mullo_epi32(a, sc[g]));
                        } else if V == 2 {
                            let mut a = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w[0], qb(0));
                            for k in 1..4 { a = _mm256_dpbusd_avx_epi32(a, w[k], qb(k)); }
                            isum[u] = _mm256_add_epi32(isum[u], _mm256_mullo_epi32(a, sc[g]));
                        } else {
                            let a = _mm256_add_epi16(_mm256_maddubs_epi16(w[0], qb(0)), _mm256_maddubs_epi16(w[1], qb(1)));
                            let b = _mm256_add_epi16(_mm256_maddubs_epi16(w[2], qb(2)), _mm256_maddubs_epi16(w[3], qb(3)));
                            isum[u] = _mm256_add_epi32(isum[u], _mm256_add_epi32(_mm256_madd_epi16(a, s2), _mm256_madd_epi16(b, s2)));
                        }
                    }
                }
                let d = _mm256_loadu_ps(p as *const f32);
                // Scales (and Q2_K mins) of groups 2q and 2q+1 as i16 pairs, against the pairs of activation group sums.
                let sp: [__m256i; 8] = std::array::from_fn(|q| pair16(sc[2 * q], sc[2 * q + 1]));
                let mins = BB > super::Q6_X8_BLOCK;
                let mp: [__m256i; 8] = std::array::from_fn(|q| if mins { pair16(lanes(p.add(2240 + 16 * q)), lanes(p.add(2248 + 16 * q))) } else { _mm256_setzero_si256() });
                for u in 0..T {
                    let y = &xq[u][i];
                    let bp = |q: usize| _mm256_set1_epi32(y.bs[2 * q] as u16 as i32 | (y.bs[2 * q + 1] as i32) << 16);
                    let mut s = isum[u];
                    if OFF != 0 {
                        // The -OFF offset: OFF times the sum over groups of scale times activation group sum.
                        let mut m = _mm256_setzero_si256();
                        for q in 0..8 { m = _mm256_add_epi32(m, _mm256_madd_epi16(sp[q], bp(q))); }
                        s = _mm256_sub_epi32(s, _mm256_mullo_epi32(m, _mm256_set1_epi32(OFF)));
                    }
                    let yd = _mm256_set1_ps(y.d);
                    let mut v = _mm256_mul_ps(_mm256_mul_ps(d, yd), _mm256_cvtepi32_ps(s));
                    if mins {
                        let mut m = _mm256_setzero_si256();
                        for q in 0..8 { m = _mm256_add_epi32(m, _mm256_madd_epi16(mp[q], bp(q))); }
                        v = _mm256_sub_ps(v, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(p.add(2208) as *const f32), yd), _mm256_cvtepi32_ps(m)));
                    }
                    acc[u] = _mm256_add_ps(acc[u], v);
                }
            }
            std::array::from_fn(|u| std::mem::transmute::<__m256, [f32; 8]>(acc[u]))
        }
    }

    /// Scores Q4_K for the 8 rows of one `repack_q4k_x8` tile.
    ///
    /// One 32-byte load serves 8 rows, each activation run of 4 bytes is
    /// broadcast, and i32 lane `r` collects row `r` (llama.cpp's
    /// `ggml_gemm_q4_K_8x8_q8_K` idea). Per row the integer sums and float
    /// steps match scalar `dot_q4k`, so the bits are the same.
    ///
    /// Args:
    ///     tile: Repacked 8-row Q4_K tile.
    ///     xq: `T` Q8_K activation streams.
    ///
    /// Returns:
    ///     `T` arrays of 8 f32 row dots. `V` is the same flag as in [`k16_x8`].
    #[inline(always)]
    pub fn q4k_x8<const T: usize, const V: u8>(tile: &[u8], xq: [&[Q8K]; T]) -> [[f32; 8]; T] {
        unsafe {
            let m4 = _mm256_set1_epi8(0xF);
            let mut acc = [_mm256_setzero_ps(); T];
            for (i, t) in tile.chunks_exact(super::X8_BLOCK).enumerate() {
                let p = t.as_ptr();
                let mut isum = [_mm256_setzero_si256(); T];
                for j in 0..4 {
                    // Sub-blocks 2j (low nibbles) and 2j+1 (high nibbles): 8 products of 4 a lane stay within i16.
                    let (mut a0, mut a1) = ([_mm256_setzero_si256(); T], [_mm256_setzero_si256(); T]);
                    for k in 0..8 {
                        let w = _mm256_loadu_si256(p.add(192 + 32 * (8 * j + k)) as *const __m256i);
                        let (w0, w1) = (_mm256_and_si256(w, m4), _mm256_and_si256(_mm256_srli_epi16(w, 4), m4));
                        for u in 0..T {
                            let q = xq[u][i].qs.as_ptr();
                            let q0 = _mm256_set1_epi32((q.add(64 * j + 4 * k) as *const i32).read_unaligned());
                            let q1 = _mm256_set1_epi32((q.add(64 * j + 32 + 4 * k) as *const i32).read_unaligned());
                            if V == 1 { a0[u] = _mm256_dpbusd_epi32(a0[u], w0, q0); a1[u] = _mm256_dpbusd_epi32(a1[u], w1, q1); }
                            else if V == 2 { a0[u] = _mm256_dpbusd_avx_epi32(a0[u], w0, q0); a1[u] = _mm256_dpbusd_avx_epi32(a1[u], w1, q1); }
                            else { a0[u] = _mm256_add_epi16(a0[u], _mm256_maddubs_epi16(w0, q0)); a1[u] = _mm256_add_epi16(a1[u], _mm256_maddubs_epi16(w1, q1)); }
                        }
                    }
                    let (s0, s1) = (lanes(p.add(64 + 16 * j)), lanes(p.add(72 + 16 * j)));
                    if V != 0 {
                        for u in 0..T { isum[u] = _mm256_add_epi32(isum[u], _mm256_add_epi32(_mm256_mullo_epi32(a0[u], s0), _mm256_mullo_epi32(a1[u], s1))); }
                    } else {
                        // maddubs leaves i16 pairs: each i32 lane takes the scale in both halves.
                        let (s0, s1) = (pair16(s0, s0), pair16(s1, s1));
                        for u in 0..T { isum[u] = _mm256_add_epi32(isum[u], _mm256_add_epi32(_mm256_madd_epi16(a0[u], s0), _mm256_madd_epi16(a1[u], s1))); }
                    }
                }
                let (d, dm) = (_mm256_loadu_ps(p as *const f32), _mm256_loadu_ps(p.add(32) as *const f32));
                // Lane r: the mins of sub-blocks 2q and 2q+1 as an i16 pair.
                let mp: [__m256i; 4] = std::array::from_fn(|q| _mm256_or_si256(lanes(p.add(128 + 16 * q)), _mm256_slli_epi32(lanes(p.add(136 + 16 * q)), 16)));
                for u in 0..T {
                    let y = &xq[u][i];
                    let mut ms = _mm256_setzero_si256();
                    for q in 0..4 {
                        let pr = (y.bs[4 * q] + y.bs[4 * q + 1]) as u16 as i32 | ((y.bs[4 * q + 2] + y.bs[4 * q + 3]) as i32) << 16;
                        ms = _mm256_add_epi32(ms, _mm256_madd_epi16(mp[q], _mm256_set1_epi32(pr)));
                    }
                    let yd = _mm256_set1_ps(y.d);
                    let v = _mm256_sub_ps(_mm256_mul_ps(_mm256_mul_ps(d, yd), _mm256_cvtepi32_ps(isum[u])), _mm256_mul_ps(_mm256_mul_ps(dm, yd), _mm256_cvtepi32_ps(ms)));
                    acc[u] = _mm256_add_ps(acc[u], v);
                }
            }
            std::array::from_fn(|u| std::mem::transmute::<__m256, [f32; 8]>(acc[u]))
        }
    }

    /// Interleaves 8 Q8_0 rows into `tile` (`super::Q8_X8_BLOCK` per block of 32 columns): d[8] as f32 (32) and the
    /// 32 values of each row as 8 runs of 4 bytes, run k of rows 0..8 together (256).
    pub fn repack_q8_0_x8(w: &[u8], rb: usize, tile: &mut [u8]) {
        for (i, t) in tile.chunks_exact_mut(super::Q8_X8_BLOCK).enumerate() {
            let b: [&[u8]; 8] = std::array::from_fn(|r| &w[r * rb + 34 * i..][..34]);
            for r in 0..8 { t[4 * r..4 * r + 4].copy_from_slice(&d16(b[r]).to_le_bytes()); }
            unsafe { runs8(std::array::from_fn(|r| ld(b[r], 2)), t.as_mut_ptr().add(32)); }
        }
    }

    /// Scores Q8_0 for the 8 rows of one `repack_q8_0_x8` tile.
    ///
    /// Layout matches [`q4k_x8`]. Results match scalar `dot_q8_0` per row.
    /// With VNNI the weights go in as `w + 128` (unsigned) and `128` times the
    /// activation sum comes off; maddubs takes `|w|` and moves `w`'s sign onto
    /// the activation instead.
    ///
    /// Args:
    ///     tile: Repacked 8-row Q8_0 tile.
    ///     xq: `T` Q8_K activation streams.
    ///
    /// Returns:
    ///     `T` arrays of 8 f32 row dots. `V` is the same flag as in [`k16_x8`].
    #[inline(always)]
    pub fn q8_0_x8<const T: usize, const V: u8>(tile: &[u8], xq: [&[Q8K]; T]) -> [[f32; 8]; T] {
        unsafe {
            let mut acc = [_mm256_setzero_ps(); T];
            for (i, t) in tile.chunks_exact(super::Q8_X8_BLOCK).enumerate() {
                let (p, j, o) = (t.as_ptr(), i / 8, i % 8 * 32);
                let mut s = [_mm256_setzero_si256(); T];
                for k in 0..8 {
                    let w = _mm256_loadu_si256(p.add(32 + 32 * k) as *const __m256i);
                    let qb = |u: usize| _mm256_set1_epi32((xq[u][j].qs.as_ptr().add(o + 4 * k) as *const i32).read_unaligned());
                    if V == 1 {
                        let uw = _mm256_xor_si256(w, _mm256_set1_epi8(-128));
                        for u in 0..T { s[u] = _mm256_dpbusd_epi32(s[u], uw, qb(u)); }
                    } else if V == 2 {
                        let uw = _mm256_xor_si256(w, _mm256_set1_epi8(-128));
                        for u in 0..T { s[u] = _mm256_dpbusd_avx_epi32(s[u], uw, qb(u)); }
                    } else {
                        let aw = _mm256_sign_epi8(w, w);
                        for u in 0..T { s[u] = _mm256_add_epi32(s[u], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(qb(u), w)), _mm256_set1_epi16(1))); }
                    }
                }
                let d = _mm256_loadu_ps(p as *const f32);
                for u in 0..T {
                    let y = &xq[u][j];
                    let s = if V != 0 { _mm256_sub_epi32(s[u], _mm256_set1_epi32(128 * (y.bs[o / 16] as i32 + y.bs[o / 16 + 1] as i32))) } else { s[u] };
                    acc[u] = _mm256_add_ps(acc[u], _mm256_mul_ps(_mm256_mul_ps(d, _mm256_set1_ps(y.d)), _mm256_cvtepi32_ps(s)));
                }
            }
            std::array::from_fn(|u| std::mem::transmute::<__m256, [f32; 8]>(acc[u]))
        }
    }

    /// Scores 8-row prefill tiles for Q4_K, Q6_K, Q3_K, Q2_K, and Q8_0.
    ///
    /// Args:
    ///     ty: Weight type. Other types return `false`.
    ///     w: Packed rows, `rb` bytes each; row count must be a multiple of 8.
    ///     rb: Bytes per weight row.
    ///     xq: One Q8_K stream per activation/token.
    ///     sc: Tensor scale applied to every output.
    ///     o: Destination laid out as `o[r * n + t]` with `n = xq.len()`.
    ///
    /// Returns:
    ///     `true` when `ty` has an 8-row kernel and the tile was scored;
    ///     `false` otherwise. `V` is the same flag as in [`k16_x8`]:
    ///     `0` AVX2 maddubs, `1` AVX-512VL/VNNI, `2` base AVX-VNNI.
    #[inline(always)]
    pub fn rows_x8<const V: u8>(ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32]) -> bool {
        let mut tile = Vec::new();
        rows_x8_with_tile::<V, false>(ty, w, rb, xq, sc, o, &mut tile)
    }

    /// Like `rows_x8`, reusing `tile` across calls to avoid per-chunk heap allocation.
    /// When `TAILS` is true (opt-in `STRATA_KPREFILL=1`), 2- and 3-token remainders run in one pass
    /// over `tile`; when false, preserves the original `T = 1` tail loop.
    #[inline(always)]
    pub(super) fn rows_x8_with_tile<const V: u8, const TAILS: bool>(
        ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32], tile: &mut Vec<u8>,
    ) -> bool {
        macro_rules! go { ($repack:path, $bb:expr, $tb:expr, $kern:ident $(, $g:expr)*) => {{
            let n = xq.len();
            let need = rb / $bb * $tb;
            if tile.len() < need { tile.resize(need, 0); }
            let tile = &mut tile[..need];
            for (g, o) in o.chunks_exact_mut(8 * n).enumerate() {
                $repack(&w[8 * g * rb..8 * (g + 1) * rb], rb, tile);
                let mut put = |t: usize, v: [f32; 8]| for (r, v) in v.into_iter().enumerate() { o[r * n + t] = v * sc; };
                let mut t = 0;
                while t + 4 <= n {
                    let v = $kern::<4, V $(, {$g})*>(tile, [xq[t].as_ref(), xq[t + 1].as_ref(), xq[t + 2].as_ref(), xq[t + 3].as_ref()]);
                    for (u, v) in v.into_iter().enumerate() { put(t + u, v); }
                    t += 4;
                }
                if TAILS {
                    match n - t {
                        3 => for (u, v) in $kern::<3, V $(, {$g})*>(tile, [xq[t].as_ref(), xq[t + 1].as_ref(), xq[t + 2].as_ref()]).into_iter().enumerate() { put(t + u, v); },
                        2 => for (u, v) in $kern::<2, V $(, {$g})*>(tile, [xq[t].as_ref(), xq[t + 1].as_ref()]).into_iter().enumerate() { put(t + u, v); },
                        1 => put(t, $kern::<1, V $(, {$g})*>(tile, [xq[t].as_ref()])[0]),
                        _ => {}
                    }
                } else {
                    for t in t..n { put(t, $kern::<1, V $(, {$g})*>(tile, [xq[t].as_ref()])[0]); }
                }
            }
            true
        }}; }
        use super::{Q2_X8_BLOCK, Q6_X8_BLOCK, Q8_X8_BLOCK, X8_BLOCK};
        match ty {
            GgmlType::Q4K => go!(repack_q4k_x8, 144, X8_BLOCK, q4k_x8),
            GgmlType::Q6K => go!(repack_q6k_x8, 210, Q6_X8_BLOCK, k16_x8, 32, Q6_X8_BLOCK),
            GgmlType::Q3K => go!(repack_q3k_x8, 110, Q6_X8_BLOCK, k16_x8, 4, Q6_X8_BLOCK),
            GgmlType::Q2K => go!(repack_q2k_x8, 84, Q2_X8_BLOCK, k16_x8, 0, Q2_X8_BLOCK),
            GgmlType::Q8_0 => go!(repack_q8_0_x8, 34, Q8_X8_BLOCK, q8_0_x8),
            _ => false,
        }
    }

    /// Q8_0 (scalar `dot_q8_0`): |w| times q8 with w's sign, as maddubs needs an unsigned first operand.
    pub fn dot_q8_0(row: &[u8], xq: &[Q8K]) -> f32 {
        let mut sumf = 0f32;
        for (b, y) in row.chunks(272).zip(xq) { unsafe { q8_0_8(b, y, &mut sumf) } }
        sumf
    }

    /// Each lane of the result is the exact integer dot for one 32-element
    /// Q8_0 block. Horizontal operations in AVX2 stay within 128-bit halves.
    #[inline(always)]
    unsafe fn sum_q8x4(v: [__m256i; 4]) -> __m128 {
        unsafe {
            let s = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
            _mm_cvtepi32_ps(_mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256::<1>(s)))
        }
    }

    #[inline(always)]
    unsafe fn q8_products(w: __m256i, q: __m256i) -> __m256i {
        unsafe {
            let p = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(q, w));
            _mm256_madd_epi16(p, _mm256_set1_epi16(1))
        }
    }

    /// Parallelize four independent row sums. Within each row keep the
    /// block scales, products and sequential floating-point adds unchanged.
    #[inline(always)]
    pub(crate) fn q8_rows4(w: &[u8], rb: usize, xq: &[Q8K]) -> [f32; 4] {
        assert_eq!(w.len(), 4 * rb);
        assert_eq!(rb, 272 * xq.len());
        unsafe {
            let mut acc = _mm_setzero_ps();
            for (i, y) in xq.iter().enumerate() {
                for j in 0..8 {
                    let block = w.as_ptr().add(i * 272 + j * 34);
                    let scales = |r: usize| (block.add(r * rb) as *const i16).read_unaligned();
                    #[cfg(target_feature = "f16c")]
                    let d = _mm_cvtph_ps(_mm_setr_epi16(scales(0), scales(1), scales(2), scales(3), 0, 0, 0, 0));
                    #[cfg(not(target_feature = "f16c"))]
                    let d = _mm_setr_ps(
                        half::f16::from_bits(scales(0) as u16).to_f32(), half::f16::from_bits(scales(1) as u16).to_f32(),
                        half::f16::from_bits(scales(2) as u16).to_f32(), half::f16::from_bits(scales(3) as u16).to_f32());
                    let q = q8(y, j * 32);
                    let s = sum_q8x4(std::array::from_fn(|r| {
                        q8_products(_mm256_loadu_si256(block.add(r * rb + 2).cast()), q)
                    }));
                    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_mul_ps(d, _mm_set1_ps(y.d)), s));
                }
            }
            let mut out = [0.0; 4];
            _mm_storeu_ps(out.as_mut_ptr(), acc);
            out
        }
    }

    /// `dot_q8_0` of one row with four activations (see `super::int_dot4`).
    #[inline(always)]
    pub fn dot4_q8_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        unsafe {
            let mut acc = _mm_setzero_ps();
            for (i, b) in row.chunks(272).enumerate() {
                let ys = xq.map(|x| &x[i]);
                let scales = _mm_setr_ps(ys[0].d, ys[1].d, ys[2].d, ys[3].d);
                for (j, block) in b.chunks_exact(34).enumerate() {
                    let w = _mm256_loadu_si256(block.as_ptr().add(2).cast());
                    let s = sum_q8x4(std::array::from_fn(|r| q8_products(w, q8(ys[r], j * 32))));
                    let d = _mm_mul_ps(_mm_set1_ps(d16(block)), scales);
                    acc = _mm_add_ps(acc, _mm_mul_ps(d, s));
                }
            }
            let mut out = [0.0; 4];
            _mm_storeu_ps(out.as_mut_ptr(), acc);
            out
        }
    }

    pub fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let (m4, m16) = (_mm256_set1_epi8(0xF), _mm256_set1_epi8(16));
            let mut acc = _mm256_setzero_ps();
            let mut sumf = 0.0;
            for (b, y) in row.chunks_exact(176).zip(xq) {
                let (sc, mn) = unpack_k4_sm(&b[4..16]);
                let qh = ld(b, 16);
                let mut sumi = _mm256_setzero_si256();
                let mut qh_s = qh;
                for j in 0..4 {
                    let bits = ld(b, 48 + 32 * j);
                    let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                    let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                    let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                    let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                    let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                    sumi = _mm256_add_epi32(sumi, udot32_1(w0, q8(y, 64 * j), s0));
                    sumi = _mm256_add_epi32(sumi, udot32_1(w1, q8(y, 64 * j + 32), s1));
                    if j < 3 { qh_s = _mm256_srli_epi16(qh_s, 2); }
                }
                let m = k4_min_dot(mn, y);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(y.d * d16(b)), _mm256_cvtepi32_ps(sumi), acc);
                sumf -= y.d * d16(&b[2..]) * m as f32;
            }
            hsum(acc) + sumf
        }
    }

    /// `dot_q5k` of one row with four activations (see `super::int_dot4`).
    #[inline(always)]
    pub fn dot4_q5k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        dotn_q5k(row, xq)
    }

    #[inline(always)]
    pub(super) fn dotn_q5k<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let (m4, m16) = (_mm256_set1_epi8(0xF), _mm256_set1_epi8(16));
            let (mut acc, mut sumf) = ([_mm256_setzero_ps(); N], [0f32; N]);
            for (i, b) in row.chunks_exact(176).enumerate() {
                let (sc, mn) = unpack_k4_sm(&b[4..16]);
                let qh = ld(b, 16);
                let mut sumi = [_mm256_setzero_si256(); N];
                let mut qh_s = qh;
                for j in 0..4 {
                    let bits = ld(b, 48 + 32 * j);
                    let s0 = ((sc >> (16 * j)) & 0xFF) as i32;
                    let s1 = ((sc >> (16 * j + 8)) & 0xFF) as i32;
                    let h0 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 4), m16);
                    let h1 = _mm256_and_si256(_mm256_slli_epi16(qh_s, 3), m16);
                    let w0 = _mm256_or_si256(_mm256_and_si256(bits, m4), h0);
                    let w1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(bits, 4), m4), h1);
                    for k in 0..N {
                        let y = &xq[k][i];
                        sumi[k] = _mm256_add_epi32(sumi[k], udot32_1(w0, q8(y, 64 * j), s0));
                        sumi[k] = _mm256_add_epi32(sumi[k], udot32_1(w1, q8(y, 64 * j + 32), s1));
                    }
                    if j < 3 { qh_s = _mm256_srli_epi16(qh_s, 2); }
                }
                let (d, dm) = (d16(b), d16(&b[2..]));
                for k in 0..N {
                    let y = &xq[k][i];
                    let m = k4_min_dot(mn, y);
                    acc[k] = _mm256_fmadd_ps(_mm256_set1_ps(y.d * d), _mm256_cvtepi32_ps(sumi[k]), acc[k]);
                    sumf[k] -= y.d * dm * m as f32;
                }
            }
            std::array::from_fn(|k| hsum(acc[k]) + sumf[k])
        }
    }

    /// `dot_q6k` of one row with four activations (see `super::int_dot4`).
    #[inline(always)]
    pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        dotn_q6k(row, xq)
    }

    #[inline(always)]
    pub(super) fn dotn_q6k<const N: usize>(row: &[u8], xq: [&[Q8K]; N]) -> [f32; N] {
        unsafe {
            let m4 = _mm256_set1_epi8(0xF);
            let mut sumf = [0f32; N];
            for (i, b) in row.chunks_exact(210).enumerate() {
                let sc = |g: usize| b[192 + g] as i8 as i32;
                let mut sumi = [_mm256_setzero_si256(); N];
                for n in 0..2 {
                    let (la, lb, qh) = (ld(b, 64 * n), ld(b, 64 * n + 32), ld(b, 128 + 32 * n));
                    let w = [
                        _mm256_or_si256(_mm256_and_si256(la, m4), _mm256_slli_epi16(crumb_c::<0>(qh), 4)),
                        _mm256_or_si256(_mm256_and_si256(lb, m4), _mm256_slli_epi16(crumb_c::<1>(qh), 4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), _mm256_slli_epi16(crumb_c::<2>(qh), 4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), _mm256_slli_epi16(crumb_c::<3>(qh), 4)),
                    ];
                    for (kk, w) in w.into_iter().enumerate() {
                        let g = 8 * n + 2 * kk;
                        for k in 0..N {
                            sumi[k] = _mm256_add_epi32(sumi[k], udot32(w, q8(&xq[k][i], 128 * n + 32 * kk), sc(g), sc(g + 1)));
                        }
                    }
                }
                let d6 = d16(&b[208..]);
                let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b[192..208].as_ptr() as *const __m128i));
                for k in 0..N {
                    let y = &xq[k][i];
                    let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
                    let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
                    sumf[k] += d6 * y.d * (hsum_i32(sumi[k]) - 32 * m) as f32;
                }
            }
            sumf
        }
    }

    /// Q6_K with unsigned 6-bit codes (maddubs needs an unsigned first operand); the -32 offset comes off through
    /// the Q8_K group sums. Each block is added in the scalar `dot_q6k`'s order, so this, `dot4_q6k` and the 8-row
    /// prefill kernel `q6k_x8` give the same bits.
    pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let m4 = _mm256_set1_epi8(0xF);
            let mut sumf = 0.0;
            for (b, y) in row.chunks_exact(210).zip(xq) {
                let sc = |g: usize| b[192 + g] as i8 as i32;
                let mut sumi = _mm256_setzero_si256();
                for n in 0..2 {
                    let (la, lb, qh) = (ld(b, 64 * n), ld(b, 64 * n + 32), ld(b, 128 + 32 * n));
                    let w = [
                        _mm256_or_si256(_mm256_and_si256(la, m4), _mm256_slli_epi16(crumb_c::<0>(qh), 4)),
                        _mm256_or_si256(_mm256_and_si256(lb, m4), _mm256_slli_epi16(crumb_c::<1>(qh), 4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(la, 4), m4), _mm256_slli_epi16(crumb_c::<2>(qh), 4)),
                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lb, 4), m4), _mm256_slli_epi16(crumb_c::<3>(qh), 4)),
                    ];
                    for (k, w) in w.into_iter().enumerate() {
                        let g = 8 * n + 2 * k;
                        sumi = _mm256_add_epi32(sumi, udot32(w, q8(y, 128 * n + 32 * k), sc(g), sc(g + 1)));
                    }
                }
                let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(b[192..208].as_ptr() as *const __m128i));
                let bs = _mm256_loadu_si256(y.bs.as_ptr() as *const __m256i);
                let m = hsum_i32(_mm256_madd_epi16(sc16, bs));
                sumf += d16(&b[208..]) * y.d * (hsum_i32(sumi) - 32 * m) as f32;
            }
            sumf
        }
    }

    /// A trellis row (blocks of B bytes for 128 values) times Q8_K activations: the int16 codebook of
    /// `quant::TQ_STATES_I16`, one 8-byte table row per state, `_mm256_madd_epi16` against the sign-extended
    /// activations. Two trellis blocks share one Q8_K block. Not the bits of the f32 kernel (`STRATA_TQ_F32=1` keeps that one).
    pub fn dot_tq_i<const B: usize>(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let tab = crate::quant::TQ_STATES_I16.as_ptr() as *const i64;
            let rows4 = |s: [usize; 4]| _mm256_setr_epi64x(*tab.add(s[0]), *tab.add(s[1]), *tab.add(s[2]), *tab.add(s[3]));
            let mut acc = _mm256_setzero_ps();
            for (i, b) in row.chunks_exact(B).enumerate() {
                let (qs, y) = (&b[2..B], &xq[i / 2]);
                let a = y.qs.as_ptr().add(128 * (i % 2));
                let buf = crate::quant::tq_stream(qs);
                let st = |t: usize| crate::quant::tq_state_in(&buf, qs, t);
                let mut sum = _mm256_setzero_si256();
                for m in 0..8 {
                    let w = rows4([0, 1, 2, 3].map(|k| st(4 * m + k)));
                    let x = _mm256_cvtepi8_epi16(_mm_loadu_si128(a.add(16 * m) as *const __m128i));
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(w, x));
                }
                acc = _mm256_fmadd_ps(_mm256_set1_ps(d16(b) * y.d), _mm256_cvtepi32_ps(sum), acc);
            }
            hsum(acc) * (1.0 / 8192.0)
        }
    }

    /// Byte indices and shifts of the 32 states of a TQK block of n = B - 2 stream bytes: state t is the u32 at byte
    /// off >> 3 (wrapping at n, as `tq_stream`), shifted by off & 7, with off = (31 - t) * n / 4.
    const fn tq_lanes(n: usize) -> ([[u8; 64]; 2], [[u32; 16]; 2]) {
        let (mut idx, mut sh) = ([[0u8; 64]; 2], [[0u32; 16]; 2]);
        let mut t = 0;
        while t < 32 {
            let off = (31 - t) * (n / 4);
            let mut j = 0;
            while j < 4 { idx[t / 16][4 * (t % 16) + j] = ((off / 8 + j) % n) as u8; j += 1; }
            sh[t / 16][t % 16] = (off % 8) as u32;
            t += 1;
        }
        (idx, sh)
    }

    /// `dot_tq_i` for TQK6/TQK7 (B = 26, 30) with AVX-512: a VBMI byte permute and a shift give 16 states at once,
    /// and `vpdpwssd` sums 32 products of 8 table rows. Lanes l and l + 8 of its 512-bit sum add up to lane l of
    /// `dot_tq_i`'s and the float steps are the same, so the result is the same bits. 7600X, one thread, best of 15:
    /// 16.4 -> 12.6 ns a block (TQK6), 16.3 -> 12.7 (TQK7); a gather for the 8 table rows took 12.9.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,avx512vbmi")]
    unsafe fn dot_tq_v512<const B: usize>(row: &[u8], xq: &[Q8K]) -> f32 { unsafe {
        let (idx, sh) = const { tq_lanes(B - 2) };
        let tab = crate::quant::TQ_STATES_I16.as_ptr() as *const i64;
        let (i0, i1) = (_mm512_loadu_si512(idx[0].as_ptr() as *const _), _mm512_loadu_si512(idx[1].as_ptr() as *const _));
        let (h0, h1) = (_mm512_loadu_si512(sh[0].as_ptr() as *const _), _mm512_loadu_si512(sh[1].as_ptr() as *const _));
        let (m15, keep) = (_mm512_set1_epi32(0x7fff), (1u64 << (B - 2)) - 1);
        let mut acc = _mm256_setzero_ps();
        let mut st = [0u32; 32];
        for (i, b) in row.chunks_exact(B).enumerate() {
            let y = &xq[i / 2];
            let a = y.qs.as_ptr().add(128 * (i % 2));
            let v = _mm512_maskz_loadu_epi8(keep, b.as_ptr().add(2) as *const i8);
            _mm512_storeu_si512(st.as_mut_ptr() as *mut _, _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi8(i0, v), h0), m15));
            _mm512_storeu_si512(st.as_mut_ptr().add(16) as *mut _, _mm512_and_si512(_mm512_srlv_epi32(_mm512_permutexvar_epi8(i1, v), h1), m15));
            let mut sum = _mm512_setzero_si512();
            for g in 0..4 {
                let r = |k: usize| *tab.add(st[8 * g + k] as usize);
                let w = _mm512_setr_epi64(r(0), r(1), r(2), r(3), r(4), r(5), r(6), r(7));
                let x = _mm512_cvtepi8_epi16(_mm256_loadu_si256(a.add(32 * g) as *const __m256i));
                sum = _mm512_dpwssd_epi32(sum, w, x);
            }
            let sum = _mm256_add_epi32(_mm512_castsi512_si256(sum), _mm512_extracti64x4_epi64::<1>(sum));
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d16(b) * y.d), _mm256_cvtepi32_ps(sum), acc);
        }
        hsum(acc) * (1.0 / 8192.0)
    } }

    /// `dot_tq_v512`; only for a CPU with its features (`int_dot` checks).
    pub fn dot_tq_v<const B: usize>(row: &[u8], xq: &[Q8K]) -> f32 { unsafe { dot_tq_v512::<B>(row, xq) } }

    pub fn has_avx512_tq() -> bool {
        !super::force_avx2() && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vbmi")
    }

    /// The four-activation kernels above compiled again with AVX-512VL/VNNI, picked at run time (`super::int_dot4`).
    /// The source and the order of the sums are the same, so are the bits; the compiler gets 32 vector registers,
    /// vpdpwssd and vpternlog, which makes prefill up to 1.4x faster on Zen 4 in a binary built for x86-64-v3.
    pub mod vl {
        use super::*;
        macro_rules! vl4 { ($($f:ident)*) => { $(
            pub fn $f(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
                unsafe fn k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { super::$f(row, xq) }
                unsafe { k(row, xq) }
            }
        )* } }
        macro_rules! vl8 { ($($f:ident)*) => { $(
            pub fn $f(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
                unsafe fn k(row: &[u8], xq: [&[Q8K]; 8]) -> [f32; 8] { super::$f(row, xq) }
                unsafe { k(row, xq) }
            }
        )* } }
        vl8!(dot8_iq2xxs dot8_iq2xs dot8_iq2s dot8_iq3xxs dot8_iq3s dot8_q2_0 dot8_iq4nl);
        macro_rules! vl16 { ($($f:ident)*) => { $(
            pub fn $f(row: &[u8], xq: [&[Q8K]; 16]) -> [f32; 16] {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
                unsafe fn k(row: &[u8], xq: [&[Q8K]; 16]) -> [f32; 16] { super::$f(row, xq) }
                unsafe { k(row, xq) }
            }
        )* } }
        vl16!(dot16_q2_0 dot16_iq4nl);
        vl4!(dot4_q8_0 dot4_iq4nl dot4_q5k dot4_q6k dot4_q4k dot4_q2k dot4_q3k dot4_iq2xxs dot4_iq2xs dot4_iq2s dot4_iq3xxs dot4_iq3s dot4_iq1s dot4_iq1m dot4_q2_0 dot4_iq4xs);

        /// The 8-row prefill tiles with VNNI `vpdpbusd`.
        pub fn rows_x8(ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32]) -> bool {
            let mut tile = Vec::new();
            rows_x8_with_tile::<false>(ty, w, rb, xq, sc, o, &mut tile)
        }

        /// Like `vl::rows_x8`, reusing `tile` across calls.
        pub(in crate::cpu_moe) fn rows_x8_with_tile<const TAILS: bool>(
            ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32], tile: &mut Vec<u8>,
        ) -> bool {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
            unsafe fn k<const TAILS: bool>(
                ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32], tile: &mut Vec<u8>,
            ) -> bool {
                super::rows_x8_with_tile::<1, TAILS>(ty, w, rb, xq, sc, o, tile)
            }
            unsafe { k::<TAILS>(ty, w, rb, xq, sc, o, tile) }
        }
    }

    /// 8-row prefill tiles compiled with base AVX-VNNI (VEX `vpdpbusd`).
    ///
    /// Selected by [`super::rows_x8`] when the CPU has AVX-VNNI and lacks
    /// AVX-512VL. Uses `V = 2` so the tile kernels emit `_mm256_dpbusd_avx_epi32`.
    pub mod vnni_x8 {
        use super::*;

        /// Scores 8-row prefill tiles with VEX `vpdpbusd`.
        ///
        /// Args:
        ///     ty: Q4_K, Q6_K, Q3_K, Q2_K, or Q8_0.
        ///     w: Packed rows, `rb` bytes each.
        ///     rb: Bytes per weight row.
        ///     xq: One Q8_K stream per activation.
        ///     sc: Tensor scale.
        ///     o: Destination `o[r * n + t]`.
        ///
        /// Returns:
        ///     `true` when `ty` has an 8-row kernel; `false` otherwise.
        ///
        /// Safety:
        ///     The caller must have checked `avxvnni` (`has_avx_vnni`).
        pub fn rows_x8(ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32]) -> bool {
            #[target_feature(enable = "avx2,fma,avxvnni")]
            unsafe fn k(ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32]) -> bool { super::rows_x8::<2>(ty, w, rb, xq, sc, o) }
            unsafe { k(ty, w, rb, xq, sc, o) }
        }
    }

    pub fn has_avx512_vl() -> bool {
        !super::force_avx2() && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512vnni")
    }

    /// AVX-512 single-activation dots of the grid types whose signs are a 7-bit field plus its parity (IQ2_XXS,
    /// IQ2_XS, IQ3_XXS): two sub-blocks (64 weights) per step, the grid by a gather, the signs as a byte mask made
    /// with `pdep` (KSIGNS_IQ2XS[i] is i with its parity in bit 7) instead of a table load per 8 weights, and
    /// `vpdpbusd`. Each superblock ends with the eight integer lane sums of the AVX2 kernel (lane j: bytes 4j..4j+3
    /// of every sub-block, times its scale), which then take the same float steps, so the bits are the AVX2 kernel's.
    /// Picked at run time (`super::int_dot`) where the CPU has AVX-512 VNNI and BMI2.
    pub mod z {
        use super::*;

        pub fn has() -> bool { super::has_avx512_vl() && is_x86_feature_detected!("bmi2") }

        /// Sign masks of 8-weight groups: byte l of `bits7` is the 7-bit field of group l; bit 7 becomes its parity.
        #[inline(always)]
        fn with_parity(bits7: u64) -> u64 {
            let mut p = bits7 ^ (bits7 >> 4);
            p ^= p >> 2;
            p ^= p >> 1;
            bits7 | ((p & 0x0101010101010101) << 7)
        }

        // Each pair of 32-byte groups shares the same high-bit mask. Form
        // unsigned 0..7 weights for VNNI, then remove the +4 bias with the
        // activation sums. Reduce in integers before the AVX2 float step.
        pub fn dot_q3k(row: &[u8], xq: &[Q8K]) -> f32 {
            #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
            unsafe fn run(row: &[u8], xq: &[Q8K]) -> f32 { unsafe {
                let mut sum = 0f32;
                let blocks = xq.len().min(row.len() / 110);
                for i in 0..blocks {
                    // SAFETY: blocks bounds both the Q8_K input and the complete 110-byte weight.
                    let b = row.get_unchecked(i * 110..i * 110 + 110);
                    let y = xq.get_unchecked(i);
                    let high = _mm512_broadcast_i64x4(ld(b, 0));
                    // Packed scales use eight low nibbles per word pair and four
                    // pairs of high bits per byte. Load from 92 so the 16-byte
                    // read ends at 108 even in the final block.
                    let packed = _mm_loadu_si128(b.as_ptr().add(92).cast());
                    let lo = _mm_srlv_epi32(_mm_shuffle_epi32::<0x99>(packed), _mm_setr_epi32(0, 0, 4, 4));
                    let hi = _mm_srlv_epi32(_mm_shuffle_epi32::<0xff>(packed), _mm_setr_epi32(0, 2, 4, 6));
                    let sc = _mm_or_si128(_mm_and_si128(lo, _mm_set1_epi8(15)),
                        _mm_slli_epi16::<4>(_mm_and_si128(hi, _mm_set1_epi8(3))));
                    let scales = _mm256_sub_epi16(_mm256_cvtepi8_epi16(sc), _mm256_set1_epi16(32));
                    let bias = _mm256_madd_epi16(_mm256_loadu_si256(y.bs.as_ptr().cast()), scales);
                    // Four products fit in i16. Zero the upper scale word so
                    // dpwssd ignores the sign extension of a negative dot.
                    let scales = _mm512_cvtepu16_epi32(scales);
                    let mut acc = _mm512_setzero_si512();
                    for n in 0..2 {
                        let bits = _mm512_broadcast_i64x4(ld(b, 32 + n * 32));
                        for j in 0..2 {
                            let i = n * 2 + j;
                            let shifts = _mm512_inserti64x4::<1>(_mm512_set1_epi32((4*j) as i32), _mm256_set1_epi32((4*j+2) as i32));
                            let lo = _mm512_and_si512(_mm512_srlv_epi32(bits, shifts), _mm512_set1_epi8(3));
                            let mask = _mm512_inserti64x4::<1>(_mm512_set1_epi8(1 << (2*i)), _mm256_set1_epi8(2 << (2*i)));
                            let w = _mm512_mask_add_epi8(lo, _mm512_test_epi8_mask(high, mask), lo, _mm512_set1_epi8(4));
                            let dots = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, q8z(y, i * 64));
                            let index = _mm512_add_epi32(_mm512_set1_epi32((4*i) as i32), _mm512_setr_epi32(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3));
                            acc = _mm512_dpwssd_epi32(acc, dots, _mm512_permutexvar_epi32(index, scales));
                        }
                    }
                    let dot = _mm256_sub_epi32(fold(acc), _mm256_slli_epi32::<2>(bias));
                    sum += d16(&b[108..]) * y.d * hsum_i32(dot) as f32;
                }
                sum
            } }
            // SAFETY: int_dot dispatch checks has_avx512_vl before selecting this kernel.
            unsafe { run(row, xq) }
        }

        /// The eight 32-bit lanes of the AVX2 kernel's `sumi`: lanes j and j + 8 of `v` added.
        #[inline(always)]
        unsafe fn fold(v: __m512i) -> __m256i { unsafe { _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v)) } }

        #[inline(always)]
        unsafe fn q8z(y: &Q8K, i: usize) -> __m512i { unsafe { _mm512_loadu_si512(y.qs.as_ptr().add(i) as *const _) } }

        #[inline(always)]
        fn rd32(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }

        /// Scales of two sub-blocks, one for each 32 weights (lanes 0..7, 8..15).
        #[inline(always)]
        unsafe fn ls2(a: i32, b: i32) -> __m512i { unsafe { _mm512_inserti64x4::<1>(_mm512_set1_epi32(a), _mm256_set1_epi32(b)) } }
        /// Scales of two sub-blocks, one for each 16 weights (bytes `s0`, `s1`: low then high nibble).
        #[inline(always)]
        unsafe fn ls4(s0: i32, s1: i32) -> __m512i { unsafe {
            let (a, c, e, f) = (2 * (s0 & 15) + 1, 2 * (s0 >> 4) + 1, 2 * (s1 & 15) + 1, 2 * (s1 >> 4) + 1);
            _mm512_setr_epi32(a, a, a, a, c, c, c, c, e, e, e, e, f, f, f, f)
        } }

        // Decoders: the grid bytes, the sign mask and the scales of sub-blocks ib and ib + 1 of super-block b.
        #[inline(always)]
        unsafe fn dec_iq2xxs(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
            let (a0, a1) = (rd32(b, 6 + 8 * ib), rd32(b, 14 + 8 * ib));
            // Eight table loads: measured a little faster than a gather for this type.
            let gt = |i: usize| IQ2XXS_GRID[b[2 + 8 * ib + i] as usize] as i64;
            let grid = _mm512_set_epi64(gt(11), gt(10), gt(9), gt(8), gt(3), gt(2), gt(1), gt(0));
            let m = with_parity(_pdep_u32(a0 & 0x0fff_ffff, 0x7f7f_7f7f) as u64 | (_pdep_u32(a1 & 0x0fff_ffff, 0x7f7f_7f7f) as u64) << 32);
            (grid, m, ls2(2 * (a0 >> 28) as i32 + 1, 2 * (a1 >> 28) as i32 + 1))
        } }
        #[inline(always)]
        unsafe fn dec_iq2xs(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
            // The eight u16 of sub-blocks ib and ib + 1: 9-bit grid index, 7-bit sign field.
            let v = _mm_loadu_si128(b.as_ptr().add(2 + 8 * ib) as *const __m128i);
            let grid = _mm512_i64gather_epi64::<8>(_mm512_cvtepu16_epi64(_mm_and_si128(v, _mm_set1_epi16(511))), IQ2XS_GRID.as_ptr() as *const _);
            let s7 = _mm_packus_epi16(_mm_and_si128(_mm_srli_epi16::<9>(v), _mm_set1_epi16(127)), _mm_setzero_si128());
            (grid, with_parity(_mm_cvtsi128_si64(s7) as u64), ls4(b[66 + ib] as i32, b[67 + ib] as i32))
        } }
        #[inline(always)]
        unsafe fn dec_iq3xxs(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
            let idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(b.as_ptr().add(2 + 8 * ib) as *const __m128i));
            let grid = _mm512_i32gather_epi32::<4>(idx, IQ3XXS_GRID.as_ptr() as *const _);
            let (a0, a1) = (rd32(b, 66 + 4 * ib), rd32(b, 70 + 4 * ib));
            let m = with_parity(_pdep_u32(a0 & 0x0fff_ffff, 0x7f7f_7f7f) as u64 | (_pdep_u32(a1 & 0x0fff_ffff, 0x7f7f_7f7f) as u64) << 32);
            (grid, m, ls2(2 * (a0 >> 28) as i32 + 1, 2 * (a1 >> 28) as i32 + 1))
        } }
        // IQ3_S and IQ2_S keep their sign bits as bytes: the mask is the 8 bytes of two sub-blocks as they are.
        #[inline(always)]
        unsafe fn dec_iq3s(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
            let lo = _mm512_cvtepu8_epi32(_mm_loadu_si128(b.as_ptr().add(2 + 8 * ib) as *const __m128i));
            let idx = _mm512_mask_or_epi32(lo, b[66 + ib] as u16 | (b[67 + ib] as u16) << 8, lo, _mm512_set1_epi32(256));
            let grid = _mm512_i32gather_epi32::<4>(idx, IQ3S_GRID.as_ptr() as *const _);
            let m = u64::from_le_bytes(b[74 + 4 * ib..82 + 4 * ib].try_into().unwrap());
            let sc = b[106 + ib / 2] as i32;
            (grid, m, ls2(2 * (sc & 15) + 1, 2 * (sc >> 4) + 1))
        } }
        #[inline(always)]
        unsafe fn dec_iq2s(b: &[u8], ib: usize) -> (__m512i, u64, __m512i) { unsafe {
            // Index of group l: its qs byte, plus bits 2l, 2l + 1 of its sub-block's qh byte as bits 8, 9.
            let lo = _mm512_cvtepu8_epi64(_mm_cvtsi64_si128(i64::from_le_bytes(b[2 + 4 * ib..10 + 4 * ib].try_into().unwrap())));
            let qh = _mm512_inserti64x4::<1>(_mm512_set1_epi64(b[66 + ib] as i64), _mm256_set1_epi64x(b[67 + ib] as i64));
            let hi = _mm512_and_si512(_mm512_srlv_epi64(qh, _mm512_setr_epi64(0, 2, 4, 6, 0, 2, 4, 6)), _mm512_set1_epi64(3));
            let grid = _mm512_i64gather_epi64::<8>(_mm512_or_si512(lo, _mm512_slli_epi64::<8>(hi)), IQ2S_GRID.as_ptr() as *const _);
            let m = u64::from_le_bytes(b[34 + 4 * ib..42 + 4 * ib].try_into().unwrap());
            (grid, m, ls4(b[74 + ib] as i32, b[75 + ib] as i32))
        } }

        /// N dots of one row: each pair of sub-blocks decoded once, then per activation a masked negate, `vpdpbusd`
        /// and the scales; each super-block ends with the AVX2 kernel's eight lane sums (`fold`), so its bits.
        #[inline(always)]
        unsafe fn dotn<const N: usize, const BB: usize>(row: &[u8], xq: [&[Q8K]; N], fin: f32, dec: unsafe fn(&[u8], usize) -> (__m512i, u64, __m512i)) -> [f32; N] { unsafe {
            let mut acc = [_mm256_setzero_ps(); N];
            let zero = _mm512_setzero_si512();
            for (i, b) in row.chunks_exact(BB).enumerate() {
                let mut sumi = [_mm512_setzero_si512(); N];
                for ib in (0..8).step_by(2) {
                    let (grid, m, ls) = dec(b, ib);
                    for k in 0..N {
                        let q = q8z(&xq[k][i], 32 * ib);
                        let p = _mm512_dpbusd_epi32(zero, grid, _mm512_mask_sub_epi8(q, m, zero, q));
                        sumi[k] = _mm512_add_epi32(sumi[k], _mm512_mullo_epi32(p, ls));
                    }
                }
                for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(fold(sumi[k])), acc[k]); }
            }
            acc.map(|a| fin * hsum(a))
        } }

        /// `dotn` for activations stored with 128 added (`flip`, bytes xor 0x80): the signs go into the weights once a
        /// block (`w`) instead of into every activation, and `vpdpbusd` takes the activation as its unsigned operand.
        /// The 128 * sum(w) that adds is the same for every activation, so it is made once a block and taken off: the
        /// integer sums, and so the bits, of `dotn`. One instruction fewer an activation and 64 weights.
        #[inline(always)]
        unsafe fn dotn_off<const N: usize, const BB: usize>(row: &[u8], xq: [&[Q8K]; N], fin: f32, dec: unsafe fn(&[u8], usize) -> (__m512i, u64, __m512i)) -> [f32; N] { unsafe {
            let mut acc = [_mm256_setzero_ps(); N];
            let (zero, c128) = (_mm512_setzero_si512(), _mm512_set1_epi8(-128));
            for (i, b) in row.chunks_exact(BB).enumerate() {
                let mut sumi = [_mm512_setzero_si512(); N];
                let mut corr = _mm512_setzero_si512();
                for ib in (0..8).step_by(2) {
                    let (grid, m, ls) = dec(b, ib);
                    let w = _mm512_mask_sub_epi8(grid, m, zero, grid);
                    corr = _mm512_add_epi32(corr, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, c128, w), ls));
                    for k in 0..N {
                        let p = _mm512_dpbusd_epi32(zero, q8z(&xq[k][i], 32 * ib), w);
                        sumi[k] = _mm512_add_epi32(sumi[k], _mm512_mullo_epi32(p, ls));
                    }
                }
                for k in 0..N { acc[k] = _mm256_fmadd_ps(ds(b, xq[k][i].d), _mm256_cvtepi32_ps(fold(_mm512_sub_epi32(sumi[k], corr))), acc[k]); }
            }
            acc.map(|a| fin * hsum(a))
        } }

        macro_rules! zko { ($name:ident, $n:literal, $bb:literal, $fin:literal, $dec:ident) => {
            pub fn $name(row: &[u8], xq: [&[Q8K]; $n]) -> [f32; $n] {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
                unsafe fn k(row: &[u8], xq: [&[Q8K]; $n]) -> [f32; $n] { unsafe { dotn_off::<$n, $bb>(row, xq, $fin, $dec) } }
                unsafe { k(row, xq) }
            }
        } }
        zko!(dot8o_iq2xxs, 8, 66, 0.125, dec_iq2xxs); zko!(dot8o_iq2xs, 8, 74, 0.125, dec_iq2xs); zko!(dot8o_iq3xxs, 8, 98, 0.25, dec_iq3xxs);
        zko!(dot8o_iq3s, 8, 110, 1.0, dec_iq3s); zko!(dot8o_iq2s, 8, 82, 0.125, dec_iq2s);
        zko!(dot16o_iq2xxs, 16, 66, 0.125, dec_iq2xxs); zko!(dot16o_iq2xs, 16, 74, 0.125, dec_iq2xs); zko!(dot16o_iq3xxs, 16, 98, 0.25, dec_iq3xxs);
        zko!(dot16o_iq3s, 16, 110, 1.0, dec_iq3s); zko!(dot16o_iq2s, 16, 82, 0.125, dec_iq2s);

        macro_rules! zk { ($name:ident, $n:literal, $bb:literal, $fin:literal, $dec:ident) => {
            pub fn $name(row: &[u8], xq: [&[Q8K]; $n]) -> [f32; $n] {
                #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,bmi2")]
                unsafe fn k(row: &[u8], xq: [&[Q8K]; $n]) -> [f32; $n] { unsafe { dotn::<$n, $bb>(row, xq, $fin, $dec) } }
                unsafe { k(row, xq) }
            }
        } }
        zk!(dot4_iq2xxs, 4, 66, 0.125, dec_iq2xxs); zk!(dot8_iq2xxs, 8, 66, 0.125, dec_iq2xxs);
        zk!(dot4_iq2xs, 4, 74, 0.125, dec_iq2xs); zk!(dot8_iq2xs, 8, 74, 0.125, dec_iq2xs);
        zk!(dot4_iq3xxs, 4, 98, 0.25, dec_iq3xxs); zk!(dot8_iq3xxs, 8, 98, 0.25, dec_iq3xxs);
        zk!(dot4_iq3s, 4, 110, 1.0, dec_iq3s); zk!(dot8_iq3s, 8, 110, 1.0, dec_iq3s);
        zk!(dot4_iq2s, 4, 82, 0.125, dec_iq2s); zk!(dot8_iq2s, 8, 82, 0.125, dec_iq2s);
        zk!(dot1_iq2xxs, 1, 66, 0.125, dec_iq2xxs); zk!(dot1_iq2xs, 1, 74, 0.125, dec_iq2xs); zk!(dot1_iq3xxs, 1, 98, 0.25, dec_iq3xxs);
        // Single-token IQ3_S and IQ2_S: slower than the AVX2 kernels (sign bytes are cheap there); kept for the bit test.
        #[cfg(test)] zk!(dot1_iq3s, 1, 110, 1.0, dec_iq3s);
        #[cfg(test)] zk!(dot1_iq2s, 1, 82, 0.125, dec_iq2s);
        pub fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq2xxs(row, [xq])[0] }
        pub fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq2xs(row, [xq])[0] }
        pub fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq3xxs(row, [xq])[0] }
        #[cfg(test)] pub fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq3s(row, [xq])[0] }
        #[cfg(test)] pub fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 { dot1_iq2s(row, [xq])[0] }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vnni", target_feature = "avx512vbmi"))]
mod avx512 {
    use super::{Q8K, d16};
    use crate::quant::tables::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn q8_512(y: &Q8K, i: usize) -> __m512i { unsafe { _mm512_loadu_si512(y.qs.as_ptr().add(i) as *const __m512i) } }
    #[inline(always)]
    unsafe fn mul3_512(v: __m512i) -> __m512i { unsafe { _mm512_add_epi8(_mm512_add_epi8(v, v), v) } }
    #[inline(always)]
    unsafe fn mul3_256(v: __m256i) -> __m256i { unsafe { _mm256_add_epi8(_mm256_add_epi8(v, v), v) } }
    #[inline(always)]
    unsafe fn mul3_128(v: __m128i) -> __m128i { unsafe { _mm_add_epi8(_mm_add_epi8(v, v), v) } }

    /// Q8_0 (2 blocks = 64 values per 512-bit `vpdpbusd`).
    pub fn dot_q8_0(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let zero = _mm512_setzero_si512();
            let mut acc = _mm512_setzero_ps();
            for (j, b2) in row.chunks_exact(68).enumerate() {
                let (y, o) = (&xq[j / 4], (j % 4) * 64);
                let w0 = _mm256_loadu_si256(b2[2..34].as_ptr() as *const __m256i);
                let w1 = _mm256_loadu_si256(b2[36..68].as_ptr() as *const __m256i);
                let w = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                let q = q8_512(y, o);
                let neg = _mm512_movepi8_mask(w);
                let p32 = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(w), _mm512_mask_sub_epi8(q, neg, zero, q));
                let dv = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d16(b2) * y.d), _mm512_set1_ps(d16(&b2[34..]) * y.d));
                acc = _mm512_fmadd_ps(dv, _mm512_cvtepi32_ps(p32), acc);
            }
            let mut sum = _mm512_reduce_add_ps(acc);
            let n = row.len() / 34;
            if n % 2 == 1 {
                let i = n - 1;
                let b = &row[34 * i..34 * i + 34];
                let (y, o) = (&xq[i / 8], (i % 8) * 32);
                let s: i32 = b[2..34].iter().zip(&y.qs[o..o + 32]).map(|(&w, &q)| w as i8 as i32 * q as i32).sum();
                sum += d16(b) * y.d * s as f32;
            }
            sum
        }
    }

    /// Q4_0, Q4_1, Q5_0, Q5_1: two 32-value blocks per 512-bit `vpdpbusd` + 64-bit mask high-bit expansion.
    pub fn dot_q4<const T: u8>(row: &[u8], xq: &[Q8K]) -> f32 {
        let (bb, oh, oq) = super::q4_layout(T);
        unsafe {
            let (m4, sixteen, zero) = (_mm_set1_epi8(0xF), 16i8, _mm512_setzero_si512());
            let mut acc = _mm512_setzero_ps();
            let mut sumf = 0.0f32;
            for (j, b2) in row.chunks_exact(2 * bb).enumerate() {
                let (b0, b1) = (&b2[..bb], &b2[bb..]);
                let (y, o) = (&xq[j / 4], (j % 4) * 64);
                let q0 = _mm_loadu_si128(b0[oq..oq + 16].as_ptr() as *const __m128i);
                let q1 = _mm_loadu_si128(b1[oq..oq + 16].as_ptr() as *const __m128i);
                let w0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q0, 4), m4), _mm_and_si128(q0, m4));
                let w1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(q1, 4), m4), _mm_and_si128(q1, m4));
                let mut w = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                if oh > 0 {
                    let qh0 = u32::from_le_bytes(b0[oh..oh + 4].try_into().unwrap()) as u64;
                    let qh1 = u32::from_le_bytes(b1[oh..oh + 4].try_into().unwrap()) as u64;
                    w = _mm512_or_si512(w, _mm512_maskz_set1_epi8(qh0 | (qh1 << 32), sixteen));
                }
                let p32 = _mm512_dpbusd_epi32(zero, w, q8_512(y, o));
                let dv = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d16(b0) * y.d), _mm512_set1_ps(d16(b1) * y.d));
                acc = _mm512_fmadd_ps(dv, _mm512_cvtepi32_ps(p32), acc);
                let bs0 = (y.bs[o / 16] as i32 + y.bs[o / 16 + 1] as i32) as f32;
                let bs1 = (y.bs[o / 16 + 2] as i32 + y.bs[o / 16 + 3] as i32) as f32;
                sumf += y.d * (super::q4_min(T, b0) * bs0 + super::q4_min(T, b1) * bs1);
            }
            let mut sum = _mm512_reduce_add_ps(acc) + sumf;
            let n = row.len() / bb;
            if n % 2 == 1 {
                let i = n - 1;
                let b = &row[bb * i..bb * i + bb];
                let (y, o) = (&xq[i / 8], (i % 8) * 32);
                let mut s = 0i32;
                let qh = if oh > 0 { u32::from_le_bytes(b[oh..oh + 4].try_into().unwrap()) } else { 0 };
                for l in 0..16 {
                    s += ((b[oq + l] & 0xF) as i32 | ((qh as i32 >> l) & 1) << 4) * y.qs[o + l] as i32;
                    s += ((b[oq + l] >> 4) as i32 | ((qh as i32 >> (l + 16)) & 1) << 4) * y.qs[o + 16 + l] as i32;
                }
                sum += d16(b) * y.d * s as f32 + super::q4_min(T, b) * y.d * (y.bs[o / 16] as i32 + y.bs[o / 16 + 1] as i32) as f32;
            }
            sum
        }
    }

    /// IQ4_NL: two 32-value blocks via broadcasted 512-bit `vpshufb` + `vpdpbusd`.
    pub fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let values = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
            let (m4, zero) = (_mm_set1_epi8(0xF), _mm512_setzero_si512());
            let mut acc = _mm512_setzero_ps();
            for (j, b2) in row.chunks_exact(36).enumerate() {
                let (b0, b1) = (&b2[..18], &b2[18..]);
                let (y, o) = (&xq[j / 4], (j % 4) * 64);
                let bits0 = _mm_loadu_si128(b0[2..].as_ptr() as *const __m128i);
                let bits1 = _mm_loadu_si128(b1[2..].as_ptr() as *const __m128i);
                let idx0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bits0, 4), m4), _mm_and_si128(bits0, m4));
                let idx1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bits1, 4), m4), _mm_and_si128(bits1, m4));
                let w = _mm512_shuffle_epi8(values, _mm512_inserti64x4(_mm512_castsi256_si512(idx0), idx1, 1));
                let q = q8_512(y, o);
                let neg = _mm512_movepi8_mask(w);
                let p32 = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(w), _mm512_mask_sub_epi8(q, neg, zero, q));
                let dv = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d16(b0) * y.d), _mm512_set1_ps(d16(b1) * y.d));
                acc = _mm512_fmadd_ps(dv, _mm512_cvtepi32_ps(p32), acc);
            }
            let mut sum = _mm512_reduce_add_ps(acc);
            let n = row.len() / 18;
            if n % 2 == 1 {
                let i = n - 1;
                let b = &row[18 * i..18 * i + 18];
                let (y, o) = (&xq[i / 8], (i % 8) * 32);
                let mut s = 0i32;
                for l in 0..16 {
                    s += KVALUES_IQ4NL[(b[2 + l] & 0xF) as usize] as i32 * y.qs[o + l] as i32;
                    s += KVALUES_IQ4NL[(b[2 + l] >> 4) as usize] as i32 * y.qs[o + 16 + l] as i32;
                }
                sum += d16(b) * y.d * s as f32;
            }
            sum
        }
    }

    /// IQ4_XS: 4 pairs of 32-value sub-blocks per super-block via 512-bit `vpshufb` + `vpdpbusd`.
    pub fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let values = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
            let (m4, zero) = (_mm_set1_epi8(0xF), _mm512_setzero_si512());
            let mut sumf = 0.0f32;
            for (b, y) in row.chunks_exact(136).zip(xq) {
                let sh = u16::from_le_bytes([b[2], b[3]]);
                let mut sumi = zero;
                for p in 0..4 {
                    let ib0 = 2 * p;
                    let ib1 = ib0 + 1;
                    let bits0 = _mm_loadu_si128(b.as_ptr().add(8 + 16 * ib0) as *const __m128i);
                    let bits1 = _mm_loadu_si128(b.as_ptr().add(8 + 16 * ib1) as *const __m128i);
                    let idx0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bits0, 4), m4), _mm_and_si128(bits0, m4));
                    let idx1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bits1, 4), m4), _mm_and_si128(bits1, m4));
                    let w = _mm512_shuffle_epi8(values, _mm512_inserti64x4(_mm512_castsi256_si512(idx0), idx1, 1));
                    let q = q8_512(y, 64 * p);
                    let neg = _mm512_movepi8_mask(w);
                    let d32 = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(w), _mm512_mask_sub_epi8(q, neg, zero, q));
                    let sc = |ib: usize| (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4)) - 32;
                    let sv = _mm512_mask_set1_epi32(_mm512_set1_epi32(sc(ib0)), 0xFF00, sc(ib1));
                    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(d32, sv));
                }
                sumf += d16(b) * y.d * _mm512_reduce_add_epi32(sumi) as f32;
            }
            sumf
        }
    }

    /// Q4_K: 4 x 64 weights per super-block using 512-bit `vpdpbusd`.
    pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let (m4, zero) = (_mm512_set1_epi8(0xF), _mm512_setzero_si512());
            let mut sumf = 0.0f32;
            for (b, y) in row.chunks_exact(144).zip(xq) {
                let sm: [(u8, u8); 8] = std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
                let mut sumi = zero;
                for j in 0..4 {
                    let bits256 = _mm256_loadu_si256(b[16 + 32 * j..].as_ptr() as *const __m256i);
                    let bits = _mm512_inserti64x4(_mm512_castsi256_si512(bits256), bits256, 1);
                    let hi = _mm512_srli_epi16(bits, 4);
                    let w = _mm512_and_si512(_mm512_mask_blend_epi32(0xFF00, bits, hi), m4);
                    let d32 = _mm512_dpbusd_epi32(zero, w, q8_512(y, 64 * j));
                    let sv = _mm512_mask_set1_epi32(_mm512_set1_epi32(sm[2 * j].0 as i32), 0xFF00, sm[2 * j + 1].0 as i32);
                    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(d32, sv));
                }
                let m: i32 = (0..8).map(|j| sm[j].1 as i32 * (y.bs[2 * j] + y.bs[2 * j + 1]) as i32).sum();
                sumf += y.d * d16(b) * _mm512_reduce_add_epi32(sumi) as f32 - y.d * d16(&b[2..]) * m as f32;
            }
            sumf
        }
    }

    /// Q6_K: 4 x 64 weights per super-block using 512-bit `vpdpbusd`.
    pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let (m4, m2, zero) = (_mm512_set1_epi8(0xF), _mm512_set1_epi8(3), _mm512_setzero_si512());
            let mut sumf = 0.0f32;
            for (b, y) in row.chunks_exact(210).zip(xq) {
                let sc = |g: usize| b[192 + g] as i8 as i32;
                let mut sumi = zero;
                for n in 0..2 {
                    let ql = _mm512_loadu_si512(b[64 * n..].as_ptr() as *const __m512i);
                    let qh256 = _mm256_loadu_si256(b[128 + 32 * n..].as_ptr() as *const __m256i);
                    let qh = _mm512_inserti64x4(_mm512_castsi256_si512(qh256), qh256, 1);
                    let lo_h = _mm512_and_si512(ql, m4);
                    let hi_h = _mm512_and_si512(_mm512_srli_epi16(ql, 4), m4);
                    let h0 = _mm512_slli_epi16(_mm512_and_si512(_mm512_mask_blend_epi32(0xFF00, qh, _mm512_srli_epi16(qh, 2)), m2), 4);
                    let h1 = _mm512_slli_epi16(_mm512_and_si512(_mm512_mask_blend_epi32(0xFF00, _mm512_srli_epi16(qh, 4), _mm512_srli_epi16(qh, 6)), m2), 4);
                    let g = 8 * n;
                    let s0 = _mm512_set_epi32(sc(g + 3), sc(g + 3), sc(g + 3), sc(g + 3), sc(g + 2), sc(g + 2), sc(g + 2), sc(g + 2),
                                              sc(g + 1), sc(g + 1), sc(g + 1), sc(g + 1), sc(g), sc(g), sc(g), sc(g));
                    let s1 = _mm512_set_epi32(sc(g + 7), sc(g + 7), sc(g + 7), sc(g + 7), sc(g + 6), sc(g + 6), sc(g + 6), sc(g + 6),
                                              sc(g + 5), sc(g + 5), sc(g + 5), sc(g + 5), sc(g + 4), sc(g + 4), sc(g + 4), sc(g + 4));
                    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, _mm512_or_si512(lo_h, h0), q8_512(y, 128 * n)), s0));
                    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, _mm512_or_si512(hi_h, h1), q8_512(y, 128 * n + 64)), s1));
                }
                let m: i32 = (0..16).map(|g| sc(g) * y.bs[g] as i32).sum();
                let d = y.d * d16(&b[208..]);
                sumf += d * (_mm512_reduce_add_epi32(sumi) as f32 - 32.0 * m as f32);
            }
            sumf
        }
    }

    /// Four-activation Q8_0 dot: decodes each 64-weight pair once and scores all 4 Q8_K vectors via `vpdpbusd`.
    pub fn dot4_q8_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        unsafe {
            let zero = _mm512_setzero_si512();
            let mut acc = [_mm512_setzero_ps(); 4];
            for (j, b2) in row.chunks_exact(68).enumerate() {
                let (bi, o) = (j / 4, (j % 4) * 64);
                let w0 = _mm256_loadu_si256(b2[2..34].as_ptr() as *const __m256i);
                let w1 = _mm256_loadu_si256(b2[36..68].as_ptr() as *const __m256i);
                let w = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
                let neg = _mm512_movepi8_mask(w);
                let aw = _mm512_abs_epi8(w);
                let d0 = d16(b2);
                let d1 = d16(&b2[34..]);
                for k in 0..4 {
                    let y = &xq[k][bi];
                    let q = q8_512(y, o);
                    let p32 = _mm512_dpbusd_epi32(zero, aw, _mm512_mask_sub_epi8(q, neg, zero, q));
                    let dv = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d0 * y.d), _mm512_set1_ps(d1 * y.d));
                    acc[k] = _mm512_fmadd_ps(dv, _mm512_cvtepi32_ps(p32), acc[k]);
                }
            }
            let mut out = std::array::from_fn(|k| _mm512_reduce_add_ps(acc[k]));
            let n = row.len() / 34;
            if n % 2 == 1 {
                let i = n - 1;
                let b = &row[34 * i..34 * i + 34];
                let (bi, o) = (i / 8, (i % 8) * 32);
                let d = d16(b);
                for k in 0..4 {
                    let y = &xq[k][bi];
                    let s: i32 = b[2..34].iter().zip(&y.qs[o..o + 32]).map(|(&w, &q)| w as i8 as i32 * q as i32).sum();
                    out[k] += d * y.d * s as f32;
                }
            }
            out
        }
    }

    /// Four-activation IQ4_NL dot: decodes each 64-weight pair once via 512-bit `vpshufb`.
    pub fn dot4_iq4nl(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        unsafe {
            let values = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
            let (m4, zero) = (_mm_set1_epi8(0xF), _mm512_setzero_si512());
            let mut acc = [_mm512_setzero_ps(); 4];
            for (j, b2) in row.chunks_exact(36).enumerate() {
                let (b0, b1) = (&b2[..18], &b2[18..]);
                let (bi, o) = (j / 4, (j % 4) * 64);
                let bits0 = _mm_loadu_si128(b0[2..].as_ptr() as *const __m128i);
                let bits1 = _mm_loadu_si128(b1[2..].as_ptr() as *const __m128i);
                let idx0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bits0, 4), m4), _mm_and_si128(bits0, m4));
                let idx1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bits1, 4), m4), _mm_and_si128(bits1, m4));
                let w = _mm512_shuffle_epi8(values, _mm512_inserti64x4(_mm512_castsi256_si512(idx0), idx1, 1));
                let neg = _mm512_movepi8_mask(w);
                let aw = _mm512_abs_epi8(w);
                let (d0, d1) = (d16(b0), d16(b1));
                for k in 0..4 {
                    let y = &xq[k][bi];
                    let q = q8_512(y, o);
                    let p32 = _mm512_dpbusd_epi32(zero, aw, _mm512_mask_sub_epi8(q, neg, zero, q));
                    let dv = _mm512_mask_blend_ps(0xFF00, _mm512_set1_ps(d0 * y.d), _mm512_set1_ps(d1 * y.d));
                    acc[k] = _mm512_fmadd_ps(dv, _mm512_cvtepi32_ps(p32), acc[k]);
                }
            }
            let mut out = std::array::from_fn(|k| _mm512_reduce_add_ps(acc[k]));
            let n = row.len() / 18;
            if n % 2 == 1 {
                let i = n - 1;
                let b = &row[18 * i..18 * i + 18];
                let (bi, o) = (i / 8, (i % 8) * 32);
                let d = d16(b);
                for k in 0..4 {
                    let y = &xq[k][bi];
                    let mut s = 0i32;
                    for l in 0..16 {
                        s += KVALUES_IQ4NL[(b[2 + l] & 0xF) as usize] as i32 * y.qs[o + l] as i32;
                        s += KVALUES_IQ4NL[(b[2 + l] >> 4) as usize] as i32 * y.qs[o + 16 + l] as i32;
                    }
                    out[k] += d * y.d * s as f32;
                }
            }
            out
        }
    }

    /// Four-activation IQ4_XS dot: decodes each 256-weight super-block once via 512-bit `vpshufb`.
    pub fn dot4_iq4xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        unsafe {
            let values = _mm512_broadcast_i32x4(_mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i));
            let (m4, zero) = (_mm_set1_epi8(0xF), _mm512_setzero_si512());
            let mut sumf = [0.0f32; 4];
            for (bi, b) in row.chunks_exact(136).enumerate() {
                let sh = u16::from_le_bytes([b[2], b[3]]);
                let d = d16(b);
                let mut sumi = [zero; 4];
                for p in 0..4 {
                    let (ib0, ib1) = (2 * p, 2 * p + 1);
                    let bits0 = _mm_loadu_si128(b.as_ptr().add(8 + 16 * ib0) as *const __m128i);
                    let bits1 = _mm_loadu_si128(b.as_ptr().add(8 + 16 * ib1) as *const __m128i);
                    let idx0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bits0, 4), m4), _mm_and_si128(bits0, m4));
                    let idx1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(bits1, 4), m4), _mm_and_si128(bits1, m4));
                    let w = _mm512_shuffle_epi8(values, _mm512_inserti64x4(_mm512_castsi256_si512(idx0), idx1, 1));
                    let neg = _mm512_movepi8_mask(w);
                    let aw = _mm512_abs_epi8(w);
                    let sc = |ib: usize| (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4)) - 32;
                    let sv = _mm512_mask_set1_epi32(_mm512_set1_epi32(sc(ib0)), 0xFF00, sc(ib1));
                    for k in 0..4 {
                        let q = q8_512(&xq[k][bi], 64 * p);
                        let d32 = _mm512_dpbusd_epi32(zero, aw, _mm512_mask_sub_epi8(q, neg, zero, q));
                        sumi[k] = _mm512_add_epi32(sumi[k], _mm512_mullo_epi32(d32, sv));
                    }
                }
                for k in 0..4 {
                    sumf[k] += d * xq[k][bi].d * _mm512_reduce_add_epi32(sumi[k]) as f32;
                }
            }
            sumf
        }
    }

    /// Four-activation Q6_K dot: decodes each 256-weight super-block once via 512-bit `vpdpbusd`.
    pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] {
        unsafe {
            let (m4, m2, zero) = (_mm512_set1_epi8(0xF), _mm512_set1_epi8(3), _mm512_setzero_si512());
            let mut sumf = [0.0f32; 4];
            for (bi, b) in row.chunks_exact(210).enumerate() {
                let sc = |g: usize| b[192 + g] as i8 as i32;
                let db = d16(&b[208..]);
                let mut sumi = [zero; 4];
                for n in 0..2 {
                    let ql = _mm512_loadu_si512(b[64 * n..].as_ptr() as *const __m512i);
                    let qh256 = _mm256_loadu_si256(b[128 + 32 * n..].as_ptr() as *const __m256i);
                    let qh = _mm512_inserti64x4(_mm512_castsi256_si512(qh256), qh256, 1);
                    let lo_h = _mm512_and_si512(ql, m4);
                    let hi_h = _mm512_and_si512(_mm512_srli_epi16(ql, 4), m4);
                    let h0 = _mm512_slli_epi16(_mm512_and_si512(_mm512_mask_blend_epi32(0xFF00, qh, _mm512_srli_epi16(qh, 2)), m2), 4);
                    let h1 = _mm512_slli_epi16(_mm512_and_si512(_mm512_mask_blend_epi32(0xFF00, _mm512_srli_epi16(qh, 4), _mm512_srli_epi16(qh, 6)), m2), 4);
                    let w0 = _mm512_or_si512(lo_h, h0);
                    let w1 = _mm512_or_si512(hi_h, h1);
                    let g = 8 * n;
                    let s0 = _mm512_set_epi32(sc(g + 3), sc(g + 3), sc(g + 3), sc(g + 3), sc(g + 2), sc(g + 2), sc(g + 2), sc(g + 2),
                                              sc(g + 1), sc(g + 1), sc(g + 1), sc(g + 1), sc(g), sc(g), sc(g), sc(g));
                    let s1 = _mm512_set_epi32(sc(g + 7), sc(g + 7), sc(g + 7), sc(g + 7), sc(g + 6), sc(g + 6), sc(g + 6), sc(g + 6),
                                              sc(g + 5), sc(g + 5), sc(g + 5), sc(g + 5), sc(g + 4), sc(g + 4), sc(g + 4), sc(g + 4));
                    for k in 0..4 {
                        let y = &xq[k][bi];
                        sumi[k] = _mm512_add_epi32(sumi[k], _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w0, q8_512(y, 128 * n)), s0));
                        sumi[k] = _mm512_add_epi32(sumi[k], _mm512_mullo_epi32(_mm512_dpbusd_epi32(zero, w1, q8_512(y, 128 * n + 64)), s1));
                    }
                }
                for k in 0..4 {
                    let y = &xq[k][bi];
                    let m: i32 = (0..16).map(|g| sc(g) * y.bs[g] as i32).sum();
                    sumf[k] += y.d * db * (_mm512_reduce_add_epi32(sumi[k]) as f32 - 32.0 * m as f32);
                }
            }
            sumf
        }
    }

    /// TQ1_0: all 256 trits per block evaluated in 4 512-bit `vpdpbusd` instructions.
    pub fn dot_tq1_0(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let th85 = _mm512_set1_epi8(85u8 as i8);
            let th170 = _mm512_set1_epi8(170u8 as i8);
            let (one8, zero) = (_mm512_set1_epi8(1), _mm512_setzero_si512());
            let trits_u = |q: __m512i| -> __m512i {
                let m1 = _mm512_cmpgt_epu8_mask(q, th85);
                let m2 = _mm512_cmpgt_epu8_mask(q, th170);
                let u = _mm512_maskz_set1_epi8(m1, 1);
                _mm512_mask_add_epi8(u, m2, u, one8)
            };
            let mut sumf = 0.0f32;
            for (b, y) in row.chunks_exact(54).zip(xq) {
                let b0 = _mm256_loadu_si256(b.as_ptr() as *const __m256i);
                let raw0 = _mm512_inserti64x4(_mm512_castsi256_si512(b0), mul3_256(b0), 1);
                let raw1 = mul3_512(mul3_512(raw0));
                let b0_4 = mul3_256(_mm512_extracti64x4_epi64::<1>(raw1));
                let b1_0 = _mm_loadu_si128(b.as_ptr().add(32) as *const __m128i);
                let b1_01 = _mm256_set_m128i(mul3_128(b1_0), b1_0);
                let raw2 = _mm512_inserti64x4(_mm512_castsi256_si512(b0_4), b1_01, 1);
                let b1_23 = mul3_256(mul3_256(b1_01));
                let b1_4 = mul3_128(_mm256_extracti128_si256::<1>(b1_23));
                let bm = |m: u8| u32::from_le_bytes([b[48].wrapping_mul(m), b[49].wrapping_mul(m), b[50].wrapping_mul(m), b[51].wrapping_mul(m)]) as i32;
                let qh = _mm_set_epi32(bm(27), bm(9), bm(3), bm(1));
                let b14_qh = _mm256_set_m128i(qh, b1_4);
                let raw3 = _mm512_inserti64x4(_mm512_castsi256_si512(b1_23), b14_qh, 1);

                let mut s32 = zero;
                s32 = _mm512_dpbusd_epi32(s32, trits_u(raw0), q8_512(y, 0));
                s32 = _mm512_dpbusd_epi32(s32, trits_u(raw1), q8_512(y, 64));
                s32 = _mm512_dpbusd_epi32(s32, trits_u(raw2), q8_512(y, 128));
                s32 = _mm512_dpbusd_epi32(s32, trits_u(raw3), q8_512(y, 192));
                let bs: i32 = y.bs.iter().map(|&v| v as i32).sum();
                sumf += d16(&b[52..]) * y.d * (_mm512_reduce_add_epi32(s32) - bs) as f32;
            }
            sumf
        }
    }

    /// IQ1_S: two 32-value blocks per 512-bit `vpdpbusd` + delta bs term.
    pub fn dot_iq1s(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let zero = _mm512_setzero_si512();
            let (m7, ones, lo1) = (_mm_set1_epi16(7), _mm_set1_epi16(1), _mm_set1_epi16(1));
            let mut sumf = 0.0f32;
            for (b, y) in row.chunks_exact(50).zip(xq) {
                let mut sumi = zero;
                for p in 0..4 {
                    let (ib0, ib1) = (2 * p, 2 * p + 1);
                    let qh0 = u16::from_le_bytes([b[34 + 2 * ib0], b[35 + 2 * ib0]]) as usize;
                    let qh1 = u16::from_le_bytes([b[34 + 2 * ib1], b[35 + 2 * ib1]]) as usize;
                    let g64 = |ib: usize, qh: usize, l: usize| IQ1S_GRID[b[2 + 4 * ib + l] as usize | ((qh >> (3 * l)) & 7) << 8] as i64;
                    let g0 = _mm256_set_epi64x(g64(ib0, qh0, 3), g64(ib0, qh0, 2), g64(ib0, qh0, 1), g64(ib0, qh0, 0));
                    let g1 = _mm256_set_epi64x(g64(ib1, qh1, 3), g64(ib1, qh1, 2), g64(ib1, qh1, 1), g64(ib1, qh1, 0));
                    let g = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
                    let q = q8_512(y, 64 * p);
                    let neg = _mm512_movepi8_mask(g);
                    let p32 = _mm512_dpbusd_epi32(zero, _mm512_abs_epi8(g), _mm512_mask_sub_epi8(q, neg, zero, q));
                    let ls0 = 2 * ((qh0 >> 12) & 7) as i32 + 1;
                    let ls1 = 2 * ((qh1 >> 12) & 7) as i32 + 1;
                    let sv = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls0), 0xFF00, ls1);
                    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p32, sv));
                }
                let qh = _mm_loadu_si128(b[34..50].as_ptr() as *const __m128i);
                let ls = _mm_or_si128(_mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 12), m7), 1), ones);
                let ls = _mm_sign_epi16(ls, _mm_or_si128(qh, lo1));
                let bs = |i: usize| _mm_loadu_si128(y.bs[8 * i..].as_ptr() as *const __m128i);
                let s = _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(ls, ls), bs(0)), _mm_madd_epi16(_mm_unpackhi_epi16(ls, ls), bs(1)));
                let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
                let s1 = _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01)));
                let dy = d16(b) * y.d;
                sumf += dy * _mm512_reduce_add_epi32(sumi) as f32 + dy * 0.125 * s1 as f32;
            }
            sumf
        }
    }

    /// IQ2_XXS: two 32-value blocks per 512-bit `vpdpbusd` using 64-bit sign masks from `KSIGNS_IQ2XS`.
    pub fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let zero = _mm512_setzero_si512();
            let ks = |aux: u32| -> u64 {
                (KSIGNS_IQ2XS[(aux & 127) as usize] as u64)
                    | ((KSIGNS_IQ2XS[((aux >> 7) & 127) as usize] as u64) << 8)
                    | ((KSIGNS_IQ2XS[((aux >> 14) & 127) as usize] as u64) << 16)
                    | ((KSIGNS_IQ2XS[((aux >> 21) & 127) as usize] as u64) << 24)
            };
            let mut sumf = 0.0f32;
            for (b, y) in row.chunks_exact(66).zip(xq) {
                let mut sumi = zero;
                for p in 0..4 {
                    let (ib0, ib1) = (2 * p, 2 * p + 1);
                    let g = |ib: usize, l: usize| IQ2XXS_GRID[b[2 + 8 * ib + l] as usize] as i64;
                    let g0 = _mm256_set_epi64x(g(ib0, 3), g(ib0, 2), g(ib0, 1), g(ib0, 0));
                    let g1 = _mm256_set_epi64x(g(ib1, 3), g(ib1, 2), g(ib1, 1), g(ib1, 0));
                    let grid = _mm512_inserti64x4(_mm512_castsi256_si512(g0), g1, 1);
                    let aux0 = u32::from_le_bytes(b[6 + 8 * ib0..10 + 8 * ib0].try_into().unwrap());
                    let aux1 = u32::from_le_bytes(b[6 + 8 * ib1..10 + 8 * ib1].try_into().unwrap());
                    let neg = ks(aux0) | (ks(aux1) << 32);
                    let q = q8_512(y, 64 * p);
                    let p32 = _mm512_dpbusd_epi32(zero, grid, _mm512_mask_sub_epi8(q, neg, zero, q));
                    let (ls0, ls1) = (2 * (aux0 >> 28) as i32 + 1, 2 * (aux1 >> 28) as i32 + 1);
                    let sv = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls0), 0xFF00, ls1);
                    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p32, sv));
                }
                sumf += 0.125 * d16(b) * y.d * _mm512_reduce_add_epi32(sumi) as f32;
            }
            sumf
        }
    }

    /// IQ3_S: two 32-value blocks per 512-bit `vpdpbusd` with zero-cost 64-bit sign mask.
    pub fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 {
        unsafe {
            let zero = _mm512_setzero_si512();
            let shl = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
            let h256 = _mm256_set1_epi32(256);
            let mut sumf = 0.0f32;
            for (b, y) in row.chunks_exact(110).zip(xq) {
                let (qs, qh) = (&b[2..66], &b[66..74]);
                let g256 = |ib: usize| -> __m256i {
                    let lo = _mm256_cvtepu8_epi32(_mm_loadl_epi64(qs[8 * ib..].as_ptr() as *const __m128i));
                    let hi = _mm256_and_si256(_mm256_sllv_epi32(_mm256_set1_epi32(qh[ib] as i32), shl), h256);
                    _mm256_i32gather_epi32(IQ3S_GRID.as_ptr() as *const i32, _mm256_or_si256(lo, hi), 4)
                };
                let mut sumi = zero;
                for p in 0..4 {
                    let (ib0, ib1) = (2 * p, 2 * p + 1);
                    let grid = _mm512_inserti64x4(_mm512_castsi256_si512(g256(ib0)), g256(ib1), 1);
                    let sb0 = u32::from_le_bytes(b[74 + 4 * ib0..78 + 4 * ib0].try_into().unwrap()) as u64;
                    let sb1 = u32::from_le_bytes(b[74 + 4 * ib1..78 + 4 * ib1].try_into().unwrap()) as u64;
                    let neg = sb0 | (sb1 << 32);
                    let q = q8_512(y, 64 * p);
                    let p32 = _mm512_dpbusd_epi32(zero, grid, _mm512_mask_sub_epi8(q, neg, zero, q));
                    let ls0 = 2 * ((b[106 + ib0 / 2] >> (4 * (ib0 % 2))) & 0xF) as i32 + 1;
                    let ls1 = 2 * ((b[106 + ib1 / 2] >> (4 * (ib1 % 2))) & 0xF) as i32 + 1;
                    let sv = _mm512_mask_set1_epi32(_mm512_set1_epi32(ls0), 0xFF00, ls1);
                    sumi = _mm512_add_epi32(sumi, _mm512_mullo_epi32(p32, sv));
                }
                sumf += d16(b) * y.d * _mm512_reduce_add_epi32(sumi) as f32;
            }
            sumf
        }
    }
}

/// A trellis row (blocks of B bytes for 128 values, `quant::tq_points`) times x, in f32: the codebook is not on an
/// int8 grid, so these types have no Q8_K kernel. Eight partial sums per block, where `Tensor::matvec` adds in order.
fn dot_tq<const B: usize>(row: &[u8], x: &[f32]) -> f32 {
    let (st, mut sum) = (&**crate::quant::TQ_STATES, 0f32);
    for (b, xb) in row.chunks_exact(B).zip(x.chunks_exact(128)) {
        let (qs, mut acc) = (&b[2..B], [0f32; 8]);
        for (t, xs) in xb.chunks_exact(8).enumerate() {
            let (u, v) = (&st[crate::quant::tq_state(qs, 2 * t)], &st[crate::quant::tq_state(qs, 2 * t + 1)]);
            let w = [u[0], u[1], u[2], u[3], v[0], v[1], v[2], v[3]];
            for i in 0..8 { acc[i] += w[i] * xs[i]; }
        }
        sum += d16(b) * acc.iter().sum::<f32>();
    }
    sum
}

/// Signed OCP FP8 E4M3 row times x via the 256-entry `F8_E4M3_LUT` (no intermediate dequant buffer).
fn dot_f8_e4m3(row: &[u8], x: &[f32]) -> f32 {
    let lut = &crate::quant::F8_E4M3_LUT;
    let mut acc = [0.0f32; 8];
    let mut r = row.chunks_exact(8);
    let mut xv = x.chunks_exact(8);
    for (rb, xb) in r.by_ref().zip(xv.by_ref()) {
        for i in 0..8 { acc[i] += lut[rb[i] as usize] * xb[i]; }
    }
    let mut sum: f32 = acc.iter().sum();
    for (&b, &v) in r.remainder().iter().zip(xv.remainder()) {
        sum += lut[b as usize] * v;
    }
    sum
}

/// MXFP8 row (blocks of an E8M0 scale and 32 E4M3 bytes) times x: eight partial sums a block through the E4M3 LUT,
/// then the block's power-of-two scale.
fn dot_mxfp8(row: &[u8], x: &[f32]) -> f32 {
    let lut = &crate::quant::F8_E4M3_LUT;
    let mut sum = 0f32;
    for (b, xb) in row.chunks_exact(33).zip(x.chunks_exact(32)) {
        let mut acc = [0f32; 8];
        for (q, xs) in b[1..].chunks_exact(8).zip(xb.chunks_exact(8)) {
            for i in 0..8 { acc[i] += lut[q[i] as usize] * xs[i]; }
        }
        sum += crate::quant::e8m0_to_f32(b[0]) * acc.iter().sum::<f32>();
    }
    sum
}

/// The f32 kernel of a type that has no integer one but is too slow through `Tensor::row`.
pub fn float_dot(ty: GgmlType) -> Option<fn(&[u8], &[f32]) -> f32> {
    match ty {
        GgmlType::F8E4M3 => Some(dot_f8_e4m3),
        GgmlType::MXFP8 => Some(dot_mxfp8),
        GgmlType::TQ2T => Some(dot_tq::<34>),
        GgmlType::TQK6 => Some(dot_tq::<26>),
        GgmlType::TQK7 => Some(dot_tq::<30>),
        _ => None,
    }
}

/// Read once: `int_dot` and `int_dot4` ask per matrix, on every token and layer.
/// SSSE3 versions of the shared integer path (`grouped_affine_dot`) for builds without AVX2, where that path is the
/// default. They compute what it computes, in its order: the integer codes and each group's (scale, offset) as the
/// type's `crate::quant::unpack_*` gives them, the group's integer dot (pmaddubsw/pmaddwd, exact), the bias from the
/// activation sums, `block_sum += scale * dot + bias` group by group and `sum += d * block_sum` block by block. So every
/// result has the shared path's bits, and the default output does not change.
#[cfg(all(target_arch = "x86_64", target_feature = "ssse3", any(test, not(target_feature = "avx2"))))]
mod shared_ssse3 {
    use super::{Q8K, IQ1S_GRID, IQ2XXS_GRID, IQ2XS_GRID, IQ2S_GRID, IQ3XXS_GRID, IQ3S_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
    use std::arch::x86_64::*;

    fn h(b: &[u8], o: usize) -> f32 { half::f16::from_le_bytes([b[o], b[o + 1]]).to_f32() }
    #[inline(always)]
    unsafe fn ld(b: &[u8], o: usize) -> __m128i { unsafe { _mm_loadu_si128(b[o..o + 16].as_ptr() as *const __m128i) } }
    #[inline(always)]
    unsafe fn q8(y: &Q8K, o: usize) -> __m128i { unsafe { _mm_loadu_si128(y.qs[o..o + 16].as_ptr() as *const __m128i) } }
    #[inline(always)]
    unsafe fn hsum(v: __m128i) -> i32 { unsafe {
        let v = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
        _mm_cvtsi128_si32(_mm_add_epi32(v, _mm_shuffle_epi32(v, 0b10_11_00_01)))
    } }
    /// Unsigned codes times activations, pair sums to i32 (pmaddubsw then pmaddwd with ones). Codes here are at most
    /// 128 and activations at most 127 in magnitude, so nothing saturates.
    #[inline(always)]
    unsafe fn udot(w: __m128i, q: __m128i) -> __m128i { unsafe { _mm_madd_epi16(_mm_maddubs_epi16(w, q), _mm_set1_epi16(1)) } }
    /// One group of `grouped_affine_dot`: its bias and its term, added to `block_sum` in that path's order.
    #[inline(always)]
    fn group(block_sum: &mut f32, scale: f32, offset: f32, dot: i32, xsum: i32) {
        let bias = if offset == 0.0 { 0.0 } else { offset * xsum as f32 };
        *block_sum += scale * dot as f32 + bias;
    }

    /// Q4_K (`unpack_q4k`, groups of 32): codes 0..15, scale d * s, offset -(dmin * m).
    #[inline(always)]
    fn dotn_q4k<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            let m4 = _mm_set1_epi8(0xF);
            for (i, b) in row.chunks_exact(144).enumerate() {
                let (d, min, sc) = (h(b, 0), h(b, 2), &b[4..16]);
                let mut coeff = [(0f32, 0f32); 8];
                for j in 0..4 {
                    let (s1, m1) = crate::quant::scale_min_k4(2 * j, sc);
                    let (s2, m2) = crate::quant::scale_min_k4(2 * j + 1, sc);
                    let (d1, m1, d2, m2) = (d * s1 as f32, min * m1 as f32, d * s2 as f32, min * m2 as f32);
                    coeff[2 * j] = (d1, -m1);
                    coeff[2 * j + 1] = (d2, -m2);
                }
                let codes: [[__m128i; 2]; 8] = std::array::from_fn(|g| {
                    let (j, hi) = (g / 2, g % 2 == 1);
                    let v = |k: usize| { let q = ld(b, 16 + 32 * j + 16 * k); if hi { _mm_and_si128(_mm_srli_epi16(q, 4), m4) } else { _mm_and_si128(q, m4) } };
                    [v(0), v(1)]
                });
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    for g in 0..8 {
                        let dot = hsum(_mm_add_epi32(udot(codes[g][0], q8(y, 32 * g)), udot(codes[g][1], q8(y, 32 * g + 16))));
                        group(&mut block_sum, coeff[g].0, coeff[g].1, dot, y.bs[2 * g] as i32 + y.bs[2 * g + 1] as i32);
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// IQ2_XXS (`unpack_iq2xxs`, groups of 32): codes grid * sign, scale d * (0.5 + s) * 0.25, offset 0. The grid
    /// values are unsigned; their signs go onto the activations (psignb), which keeps every product.
    #[inline(always)]
    fn dotn_iq2xxs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            let bit = _mm_set_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
            let one = _mm_set1_epi8(1);
            for (i, b) in row.chunks_exact(66).enumerate() {
                let d = h(b, 0);
                let mut grid = [[_mm_setzero_si128(); 2]; 8];
                let mut sgn = [[_mm_setzero_si128(); 2]; 8];
                let mut scale = [0f32; 8];
                for ib in 0..8 {
                    let (qs, aux) = (&b[2 + 8 * ib..6 + 8 * ib], u32::from_le_bytes(b[6 + 8 * ib..10 + 8 * ib].try_into().unwrap()));
                    scale[ib] = d * (0.5 + (aux >> 28) as f32) * 0.25;
                    for k in 0..2 {
                        let (l0, l1) = (2 * k, 2 * k + 1);
                        grid[ib][k] = _mm_set_epi64x(IQ2XXS_GRID[qs[l1] as usize] as i64, IQ2XXS_GRID[qs[l0] as usize] as i64);
                        let (s0, s1) = (KSIGNS_IQ2XS[((aux >> (7 * l0)) & 127) as usize], KSIGNS_IQ2XS[((aux >> (7 * l1)) & 127) as usize]);
                        let sb = _mm_set_epi8(s1 as i8, s1 as i8, s1 as i8, s1 as i8, s1 as i8, s1 as i8, s1 as i8, s1 as i8,
                                              s0 as i8, s0 as i8, s0 as i8, s0 as i8, s0 as i8, s0 as i8, s0 as i8, s0 as i8);
                        // -1 where the sign bit is set, else 1.
                        sgn[ib][k] = _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(sb, bit), bit), one);
                    }
                }
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    for ib in 0..8 {
                        let dot = hsum(_mm_add_epi32(udot(grid[ib][0], _mm_sign_epi8(q8(y, 32 * ib), sgn[ib][0])),
                                                     udot(grid[ib][1], _mm_sign_epi8(q8(y, 32 * ib + 16), sgn[ib][1]))));
                        group(&mut block_sum, scale[ib], 0.0, dot, 0);
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// Q8_0 (`unpack_q8_0`, one group of 32 a block, 8 blocks a Q8_K block): signed codes, scale d, offset 0.
    /// pmaddubsw takes |w| and the activations with w's sign: |w| at most 128, activations at most 127.
    #[inline(always)]
    fn dotn_q8_0<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(34).enumerate() {
                let d = h(b, 0);
                let w = [ld(b, 2), ld(b, 18)];
                let aw = [_mm_abs_epi8(w[0]), _mm_abs_epi8(w[1])];
                for (o, x) in out.iter_mut().zip(xs) {
                    let (y, start) = (&x[i / 8], i % 8 * 32);
                    let dot = hsum(_mm_add_epi32(udot(aw[0], _mm_sign_epi8(q8(y, start), w[0])), udot(aw[1], _mm_sign_epi8(q8(y, start + 16), w[1]))));
                    let mut block_sum = 0.0f32;
                    group(&mut block_sum, d, 0.0, dot, 0);
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// Sums of 16 activations times signs in {-1, 0, 1} (`g`), as four i32 lanes of four elements each.
    #[inline(always)]
    unsafe fn signed_sum4(q: __m128i, g: __m128i) -> __m128i { unsafe {
        _mm_madd_epi16(_mm_maddubs_epi16(_mm_set1_epi8(1), _mm_sign_epi8(q, g)), _mm_set1_epi16(1))
    } }

    /// IQ1_S (`unpack_iq1s`, groups of 32): codes 8 * g + delta with g in {-1, 0, 1} and one delta (±1) a group,
    /// scale d * (2 s + 1) * 0.125, offset 0. A group's dot is 8 Σ g q + delta Σ q, the same integer.
    #[inline(always)]
    fn dotn_iq1s<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(50).enumerate() {
                let d = h(b, 0);
                let (mut g, mut scale, mut delta) = ([[_mm_setzero_si128(); 2]; 8], [0f32; 8], [0i32; 8]);
                for ib in 0..8 {
                    let qh = u16::from_le_bytes([b[34 + 2 * ib], b[35 + 2 * ib]]) as usize;
                    let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                    scale[ib] = dl * 0.125;
                    delta[ib] = if qh & 0x8000 != 0 { -1 } else { 1 };
                    let gi = |l: usize| IQ1S_GRID[b[2 + 4 * ib + l] as usize | (((qh >> (3 * l)) & 7) << 8)] as i64;
                    g[ib] = [_mm_set_epi64x(gi(1), gi(0)), _mm_set_epi64x(gi(3), gi(2))];
                }
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    for ib in 0..8 {
                        let s = hsum(_mm_add_epi32(signed_sum4(q8(y, 32 * ib), g[ib][0]), signed_sum4(q8(y, 32 * ib + 16), g[ib][1])));
                        let dot = 8 * s + delta[ib] * (y.bs[2 * ib] as i32 + y.bs[2 * ib + 1] as i32);
                        group(&mut block_sum, scale[ib], 0.0, dot, 0);
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// IQ1_M (`unpack_iq1m`, groups of 8): codes 8 * g + delta with a delta (±1) a group, scale d * (2 s + 1) * 0.125
    /// (one s for each pair of groups), offset 0.
    #[inline(always)]
    fn dotn_iq1m<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(56).enumerate() {
                let sc: [usize; 4] = std::array::from_fn(|k| u16::from_le_bytes([b[48 + 2 * k], b[49 + 2 * k]]) as usize);
                let d = half::f16::from_bits(((sc[0] >> 12) | ((sc[1] >> 8) & 0xF0) | ((sc[2] >> 4) & 0xF00) | (sc[3] & 0xF000)) as u16).to_f32();
                let (mut g, mut scale, mut delta) = ([[_mm_setzero_si128(); 2]; 8], [0f32; 32], [0i32; 32]);
                for ib in 0..8 {
                    let mut gi = [0i64; 4];
                    for l in 0..4 {
                        let dl = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3 * (l / 2))) & 7) + 1) as f32;
                        let qh = b[32 + 2 * ib + l / 2] as usize >> (4 * (l % 2));
                        gi[l] = IQ1S_GRID[b[4 * ib + l] as usize | ((qh & 7) << 8)] as i64;
                        scale[4 * ib + l] = dl * 0.125;
                        delta[4 * ib + l] = if qh & 8 != 0 { -1 } else { 1 };
                    }
                    g[ib] = [_mm_set_epi64x(gi[1], gi[0]), _mm_set_epi64x(gi[3], gi[2])];
                }
                // delta as i32 lanes per group (psignd), four groups of one 32-value sub-block a vector.
                let dsg: [__m128i; 8] = std::array::from_fn(|ib| _mm_loadu_si128(delta[4 * ib..4 * ib + 4].as_ptr() as *const __m128i));
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    let one = _mm_set1_epi8(1);
                    for ib in 0..8 {
                        let (qa, qb) = (q8(y, 32 * ib), q8(y, 32 * ib + 16));
                        // Per group of 8: Σ g q and Σ q (phaddd joins the lane pairs), then 8 Σ g q + delta Σ q.
                        let s = _mm_hadd_epi32(signed_sum4(qa, g[ib][0]), signed_sum4(qb, g[ib][1]));
                        let t = _mm_hadd_epi32(signed_sum4(qa, one), signed_sum4(qb, one));
                        let dots = _mm_add_epi32(_mm_slli_epi32(s, 3), _mm_sign_epi32(t, dsg[ib]));
                        let mut dv = [0i32; 4];
                        _mm_storeu_si128(dv.as_mut_ptr() as *mut __m128i, dots);
                        for l in 0..4 { group(&mut block_sum, scale[4 * ib + l], 0.0, dv[l], 0); }
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// Signed codes `v` times activations: |v| through pmaddubsw, v's sign on the activations (|v| <= 128,
    /// activations within ±127).
    #[inline(always)]
    unsafe fn sdot(v: __m128i, q: __m128i) -> __m128i { unsafe { udot(_mm_abs_epi8(v), _mm_sign_epi8(q, v)) } }

    /// Q5_K (`unpack_q5k`, groups of 32): 5-bit codes (low nibble, high bit from qh), scale d * s, offset -(dmin * m).
    #[inline(always)]
    fn dotn_q5k<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            let (m4, v16) = (_mm_set1_epi8(0xF), _mm_set1_epi8(16));
            for (i, b) in row.chunks_exact(176).enumerate() {
                let (d, min, sc) = (h(b, 0), h(b, 2), &b[4..16]);
                let mut coeff = [(0f32, 0f32); 8];
                for j in 0..4 {
                    let (s1, m1) = crate::quant::scale_min_k4(2 * j, sc);
                    let (s2, m2) = crate::quant::scale_min_k4(2 * j + 1, sc);
                    let (d1, m1, d2, m2) = (d * s1 as f32, min * m1 as f32, d * s2 as f32, min * m2 as f32);
                    coeff[2 * j] = (d1, -m1);
                    coeff[2 * j + 1] = (d2, -m2);
                }
                let qh = [ld(b, 16), ld(b, 32)];
                let codes: [[__m128i; 2]; 8] = std::array::from_fn(|g| {
                    let (j, hi) = (g / 2, g % 2 == 1);
                    let bitv = _mm_set1_epi8((1u8 << (2 * j + hi as usize)) as i8);
                    std::array::from_fn(|k| {
                        let q = ld(b, 48 + 32 * j + 16 * k);
                        let nib = if hi { _mm_and_si128(_mm_srli_epi16(q, 4), m4) } else { _mm_and_si128(q, m4) };
                        _mm_or_si128(nib, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(qh[k], bitv), bitv), v16))
                    })
                });
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    for g in 0..8 {
                        let dot = hsum(_mm_add_epi32(udot(codes[g][0], q8(y, 32 * g)), udot(codes[g][1], q8(y, 32 * g + 16))));
                        group(&mut block_sum, coeff[g].0, coeff[g].1, dot, y.bs[2 * g] as i32 + y.bs[2 * g + 1] as i32);
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// Q6_K (`unpack_q6k`, groups of 16): codes q - 32 (q 6-bit), scale d * sc (i8), offset 0. A group's dot is
    /// Σ q x - 32 Σ x, the same integer.
    #[inline(always)]
    fn dotn_q6k<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            let (m4, m3) = (_mm_set1_epi8(0xF), _mm_set1_epi8(3));
            for (i, b) in row.chunks_exact(210).enumerate() {
                let d = h(b, 208);
                // Codes in element order, 16 a vector: half n, then the four 32-value runs (q1..q4), two vectors each.
                let mut codes = [_mm_setzero_si128(); 16];
                let mut scale = [0f32; 16];
                for n in 0..2 {
                    for k in 0..2 {
                        let (l0, l1) = (ld(b, 64 * n + 16 * k), ld(b, 64 * n + 32 + 16 * k));
                        let qh = ld(b, 128 + 32 * n + 16 * k);
                        let hb = |sh: i32| _mm_slli_epi16(_mm_and_si128(_mm_srl_epi16(qh, _mm_cvtsi32_si128(sh)), m3), 4);
                        codes[8 * n + k] = _mm_or_si128(_mm_and_si128(l0, m4), hb(0));
                        codes[8 * n + 2 + k] = _mm_or_si128(_mm_and_si128(l1, m4), hb(2));
                        codes[8 * n + 4 + k] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l0, 4), m4), hb(4));
                        codes[8 * n + 6 + k] = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(l1, 4), m4), hb(6));
                    }
                    for r in 0..4 { for k in 0..2 { scale[8 * n + 2 * r + k] = d * b[192 + 8 * n + k + 2 * r] as i8 as f32; } }
                }
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    for g in 0..16 {
                        let dot = hsum(udot(codes[g], q8(y, 16 * g))) - 32 * y.bs[g] as i32;
                        group(&mut block_sum, scale[g], 0.0, dot, 0);
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// IQ4_NL (`unpack_iq4nl`, one group of 32 a block) and IQ4_XS (`unpack_iq4xs`, groups of 32 with scale
    /// d * (ls - 32)): codes KVALUES_IQ4NL[nibble], looked up with pshufb.
    #[inline(always)]
    fn kv16(tab: __m128i, q: __m128i, hi: bool) -> __m128i { unsafe {
        let m4 = _mm_set1_epi8(0xF);
        _mm_shuffle_epi8(tab, if hi { _mm_and_si128(_mm_srli_epi16(q, 4), m4) } else { _mm_and_si128(q, m4) })
    } }
    #[inline(always)]
    fn dotn_iq4nl<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            let tab = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
            for (i, b) in row.chunks_exact(18).enumerate() {
                let (d, q) = (h(b, 0), ld(b, 2));
                let (lo, hi) = (kv16(tab, q, false), kv16(tab, q, true));
                for (o, x) in out.iter_mut().zip(xs) {
                    let (y, start) = (&x[i / 8], i % 8 * 32);
                    let dot = hsum(_mm_add_epi32(sdot(lo, q8(y, start)), sdot(hi, q8(y, start + 16))));
                    let mut block_sum = 0.0f32;
                    group(&mut block_sum, d, 0.0, dot, 0);
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }
    #[inline(always)]
    fn dotn_iq4xs<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            let tab = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
            for (i, b) in row.chunks_exact(136).enumerate() {
                let d = h(b, 0);
                let sh = u16::from_le_bytes([b[2], b[3]]);
                let scale: [f32; 8] = std::array::from_fn(|ib| {
                    let ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    d * (ls - 32) as f32
                });
                let codes: [[__m128i; 2]; 8] = std::array::from_fn(|ib| { let q = ld(b, 8 + 16 * ib); [kv16(tab, q, false), kv16(tab, q, true)] });
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    for ib in 0..8 {
                        let dot = hsum(_mm_add_epi32(sdot(codes[ib][0], q8(y, 32 * ib)), sdot(codes[ib][1], q8(y, 32 * ib + 16))));
                        group(&mut block_sum, scale[ib], 0.0, dot, 0);
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// Q4_0, Q4_1, Q5_0 and Q5_1 (`unpack_q4`, one group of 32 a block): codes q - zero (zero 8 or 16 for _0, 0 for
    /// _1), scale d, offset 0 or the block's m. The _0 dot is Σ q x - zero Σ x, the same integer.
    #[inline(always)]
    fn dotn_q4<const N: usize, const HIGH: bool, const OFFSET: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let start = if OFFSET { 4 } else { 2 };
        let bb = start + if HIGH { 4 } else { 0 } + 16;
        let zero = if OFFSET { 0 } else if HIGH { 16 } else { 8 };
        let mut out = [0.0f32; N];
        unsafe {
            let (m4, v16) = (_mm_set1_epi8(0xF), _mm_set1_epi8(16));
            let bit = _mm_set_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let d = h(b, 0);
                let offset = if OFFSET { h(b, 2) } else { 0.0 };
                let q = ld(b, bb - 16);
                let (mut lo, mut hi) = (_mm_and_si128(q, m4), _mm_and_si128(_mm_srli_epi16(q, 4), m4));
                if HIGH {
                    let qh = _mm_cvtsi32_si128(i32::from_le_bytes(b[start..start + 4].try_into().unwrap()));
                    let set = |sel: __m128i| _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qh, sel), bit), bit), v16);
                    lo = _mm_or_si128(lo, set(_mm_set_epi8(1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0)));
                    hi = _mm_or_si128(hi, set(_mm_set_epi8(3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2)));
                }
                for (o, x) in out.iter_mut().zip(xs) {
                    let (y, s0) = (&x[i / 8], i % 8 * 32);
                    let xsum = y.bs[s0 / 16] as i32 + y.bs[s0 / 16 + 1] as i32;
                    let dot = hsum(_mm_add_epi32(udot(lo, q8(y, s0)), udot(hi, q8(y, s0 + 16)))) - zero * xsum;
                    let mut block_sum = 0.0f32;
                    group(&mut block_sum, d, offset, dot, xsum);
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// Q2_0 (`unpack_q2_0`, one group of 64 a block): codes q - 1 (q 2-bit, four a byte), scale d, offset 0.
    #[inline(always)]
    fn dotn_q2_0<const N: usize>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        unsafe {
            let m3 = _mm_set1_epi8(3);
            for (i, b) in row.chunks_exact(18).enumerate() {
                let d = h(b, 0);
                let bits = ld(b, 2);
                let c: [__m128i; 4] = std::array::from_fn(|f| _mm_and_si128(_mm_srl_epi16(bits, _mm_cvtsi32_si128(2 * f as i32)), m3));
                let (a, bb) = (_mm_unpacklo_epi8(c[0], c[1]), _mm_unpacklo_epi8(c[2], c[3]));
                let (e, g) = (_mm_unpackhi_epi8(c[0], c[1]), _mm_unpackhi_epi8(c[2], c[3]));
                let w = [_mm_unpacklo_epi16(a, bb), _mm_unpackhi_epi16(a, bb), _mm_unpacklo_epi16(e, g), _mm_unpackhi_epi16(e, g)];
                for (o, x) in out.iter_mut().zip(xs) {
                    let (y, s0) = (&x[i / 4], i % 4 * 64);
                    let mut acc = _mm_setzero_si128();
                    for (k, &w) in w.iter().enumerate() { acc = _mm_add_epi32(acc, udot(w, q8(y, s0 + 16 * k))); }
                    let xsum: i32 = y.bs[s0 / 16..s0 / 16 + 4].iter().map(|&v| v as i32).sum();
                    let mut block_sum = 0.0f32;
                    group(&mut block_sum, d, 0.0, hsum(acc) - xsum, 0);
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// ±1 bytes from two sign masks: lanes 0..8 take bits 0..8 of `s0`, lanes 8..16 those of `s1` (-1 where set).
    #[inline(always)]
    unsafe fn signs(s0: u8, s1: u8) -> __m128i { unsafe {
        let bit = _mm_set_epi8(-128, 64, 32, 16, 8, 4, 2, 1, -128, 64, 32, 16, 8, 4, 2, 1);
        let v = _mm_unpacklo_epi64(_mm_set1_epi8(s0 as i8), _mm_set1_epi8(s1 as i8));
        _mm_or_si128(_mm_cmpeq_epi8(_mm_and_si128(v, bit), bit), _mm_set1_epi8(1))
    } }
    /// Grid values (unsigned) times activations carrying the codes' signs: Σ grid * sign * q.
    #[inline(always)]
    unsafe fn gdot(grid: __m128i, sg: __m128i, q: __m128i) -> __m128i { unsafe { udot(grid, _mm_sign_epi8(q, sg)) } }

    /// IQ2_XS (`unpack_iq2xs`, groups of 16) and IQ2_S (`unpack_iq2s`, groups of 16): codes grid * sign, scale
    /// d * (0.5 + s) * 0.25, offset 0.
    #[inline(always)]
    fn dotn_iq2xs<const N: usize, const S: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let bb = if S { 82 } else { 74 };
        let mut out = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let d = h(b, 0);
                let scales = if S { &b[74..82] } else { &b[66..74] };
                let mut scale = [0f32; 16];
                let (mut grid, mut sg) = ([_mm_setzero_si128(); 16], [_mm_setzero_si128(); 16]);
                for ib in 0..8 {
                    scale[2 * ib] = d * (0.5 + (scales[ib] & 0xF) as f32) * 0.25;
                    scale[2 * ib + 1] = d * (0.5 + (scales[ib] >> 4) as f32) * 0.25;
                    let mut gv = [0u64; 4];
                    let mut sv = [0u8; 4];
                    for l in 0..4 {
                        if S {
                            gv[l] = IQ2S_GRID[b[2 + 4 * ib + l] as usize | ((b[66 + ib] as usize) << (8 - 2 * l) & 0x300)];
                            sv[l] = b[34 + 4 * ib + l];
                        } else {
                            let o = 2 + 2 * (4 * ib + l);
                            let q = u16::from_le_bytes([b[o], b[o + 1]]);
                            gv[l] = IQ2XS_GRID[(q & 511) as usize];
                            sv[l] = KSIGNS_IQ2XS[(q >> 9) as usize];
                        }
                    }
                    for k in 0..2 {
                        grid[2 * ib + k] = _mm_set_epi64x(gv[2 * k + 1] as i64, gv[2 * k] as i64);
                        sg[2 * ib + k] = signs(sv[2 * k], sv[2 * k + 1]);
                    }
                }
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    for g in 0..16 {
                        group(&mut block_sum, scale[g], 0.0, hsum(gdot(grid[g], sg[g], q8(y, 16 * g))), 0);
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// IQ3_XXS (`unpack_iq3xxs`, groups of 32, scale d * (0.5 + s) * 0.5) and IQ3_S (`unpack_iq3s`, groups of 32,
    /// scale d * (1 + 2 s)): codes grid * sign, eight values a (two 4-value grid entries, one sign byte).
    #[inline(always)]
    fn dotn_iq3<const N: usize, const S: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let bb = if S { 110 } else { 98 };
        let mut out = [0.0f32; N];
        unsafe {
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let d = h(b, 0);
                let mut scale = [0f32; 8];
                let (mut grid, mut sg) = ([[_mm_setzero_si128(); 2]; 8], [[_mm_setzero_si128(); 2]; 8]);
                for ib in 0..8 {
                    let mut gv = [0u64; 4];
                    let mut sv = [0u8; 4];
                    if S {
                        scale[ib] = d * (1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32) as f32;
                        let hb = b[66 + ib] as usize;
                        for l in 0..4 {
                            let g1 = IQ3S_GRID[b[2 + 8 * ib + 2 * l] as usize | ((hb << (8 - 2 * l)) & 256)] as u64;
                            let g2 = IQ3S_GRID[b[2 + 8 * ib + 2 * l + 1] as usize | ((hb << (7 - 2 * l)) & 256)] as u64;
                            gv[l] = g1 | g2 << 32;
                            sv[l] = b[74 + 4 * ib + l];
                        }
                    } else {
                        let aux = u32::from_le_bytes(b[66 + 4 * ib..70 + 4 * ib].try_into().unwrap());
                        scale[ib] = d * (0.5 + (aux >> 28) as f32) * 0.5;
                        for l in 0..4 {
                            let g1 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l] as usize] as u64;
                            let g2 = IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + 1] as usize] as u64;
                            gv[l] = g1 | g2 << 32;
                            sv[l] = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                        }
                    }
                    for k in 0..2 {
                        grid[ib][k] = _mm_set_epi64x(gv[2 * k + 1] as i64, gv[2 * k] as i64);
                        sg[ib][k] = signs(sv[2 * k], sv[2 * k + 1]);
                    }
                }
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    for ib in 0..8 {
                        let dot = hsum(_mm_add_epi32(gdot(grid[ib][0], sg[ib][0], q8(y, 32 * ib)), gdot(grid[ib][1], sg[ib][1], q8(y, 32 * ib + 16))));
                        group(&mut block_sum, scale[ib], 0.0, dot, 0);
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    /// Q2_K (`unpack_q2k`, groups of 16): 2-bit codes, scale d * (s & 15), offset -(dmin * (s >> 4)).
    /// Q3_K (`unpack_q3k`, groups of 16): codes q2 + 4 hbit - 4, scale d * (s - 32), offset 0; the dot is
    /// Σ (q2 + 4 hbit) q - 4 Σ q, the same integer.
    #[inline(always)]
    fn dotn_q23k<const N: usize, const K3: bool>(row: &[u8], xs: [&[Q8K]; N]) -> [f32; N] {
        let bb = if K3 { 110 } else { 84 };
        let mut out = [0.0f32; N];
        unsafe {
            let (m3, v4) = (_mm_set1_epi8(3), _mm_set1_epi8(4));
            for (i, b) in row.chunks_exact(bb).enumerate() {
                let mut coeff = [(0f32, 0f32); 16];
                let mut codes = [_mm_setzero_si128(); 16];
                if K3 {
                    let (d_all, sc) = (h(b, 108), crate::quant::q3k_scales(b));
                    for (g, c) in coeff.iter_mut().enumerate() { *c = (d_all * (sc[g] as i32 - 32) as f32, 0.0); }
                } else {
                    let (d, min) = (h(b, 80), h(b, 82));
                    for (g, c) in coeff.iter_mut().enumerate() { let s = b[g]; *c = (d * (s & 0xF) as f32, -(min * (s >> 4) as f32)); }
                }
                let qo = if K3 { 32 } else { 16 };
                let hm = if K3 { [ld(b, 0), ld(b, 16)] } else { [_mm_setzero_si128(); 2] };
                for n in 0..2 {
                    for (si, shift) in [0, 2, 4, 6].into_iter().enumerate() {
                        for half in 0..2 {
                            let g = 8 * n + 2 * si + half;
                            let q = _mm_and_si128(_mm_srl_epi16(ld(b, qo + 32 * n + 16 * half), _mm_cvtsi32_si128(shift)), m3);
                            codes[g] = if K3 {
                                let mbit = _mm_set1_epi8((1u8 << (4 * n + si)) as i8);
                                _mm_or_si128(q, _mm_and_si128(_mm_cmpeq_epi8(_mm_and_si128(hm[half], mbit), mbit), v4))
                            } else { q };
                        }
                    }
                }
                for (o, x) in out.iter_mut().zip(xs) {
                    let y = &x[i];
                    let mut block_sum = 0.0f32;
                    for g in 0..16 {
                        let xs16 = y.bs[g] as i32;
                        let dot = hsum(udot(codes[g], q8(y, 16 * g))) - if K3 { 4 * xs16 } else { 0 };
                        group(&mut block_sum, coeff[g].0, coeff[g].1, dot, xs16);
                    }
                    *o += y.d * block_sum;
                }
            }
        }
        out
    }

    pub fn dot_iq2xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xs::<1, false>(row, [xq])[0] }
    pub fn dot4_iq2xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xs::<4, false>(row, xq) }
    pub fn dot_iq2s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xs::<1, true>(row, [xq])[0] }
    pub fn dot4_iq2s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xs::<4, true>(row, xq) }
    pub fn dot_iq3xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3::<1, false>(row, [xq])[0] }
    pub fn dot4_iq3xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3::<4, false>(row, xq) }
    pub fn dot_iq3s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq3::<1, true>(row, [xq])[0] }
    pub fn dot4_iq3s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq3::<4, true>(row, xq) }
    pub fn dot_q2k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q23k::<1, false>(row, [xq])[0] }
    pub fn dot4_q2k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q23k::<4, false>(row, xq) }
    pub fn dot_q3k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q23k::<1, true>(row, [xq])[0] }
    pub fn dot4_q3k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q23k::<4, true>(row, xq) }

    pub fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q5k::<1>(row, [xq])[0] }
    pub fn dot4_q5k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q5k::<4>(row, xq) }
    pub fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q6k::<1>(row, [xq])[0] }
    pub fn dot4_q6k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q6k::<4>(row, xq) }
    pub fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq4nl::<1>(row, [xq])[0] }
    pub fn dot4_iq4nl(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4nl::<4>(row, xq) }
    pub fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq4xs::<1>(row, [xq])[0] }
    pub fn dot4_iq4xs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq4xs::<4>(row, xq) }
    pub fn dot_q4<const H: bool, const O: bool>(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q4::<1, H, O>(row, [xq])[0] }
    pub fn dot4_q4<const H: bool, const O: bool>(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q4::<4, H, O>(row, xq) }
    pub fn dot_q2_0(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q2_0::<1>(row, [xq])[0] }
    pub fn dot4_q2_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q2_0::<4>(row, xq) }

    pub fn dot_iq1s(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq1s::<1>(row, [xq])[0] }
    pub fn dot4_iq1s(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq1s::<4>(row, xq) }
    pub fn dot_iq1m(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq1m::<1>(row, [xq])[0] }
    pub fn dot4_iq1m(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq1m::<4>(row, xq) }
    pub fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q4k::<1>(row, [xq])[0] }
    pub fn dot4_q4k(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q4k::<4>(row, xq) }
    pub fn dot_iq2xxs(row: &[u8], xq: &[Q8K]) -> f32 { dotn_iq2xxs::<1>(row, [xq])[0] }
    pub fn dot4_iq2xxs(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_iq2xxs::<4>(row, xq) }
    pub fn dot_q8_0(row: &[u8], xq: &[Q8K]) -> f32 { dotn_q8_0::<1>(row, [xq])[0] }
    pub fn dot4_q8_0(row: &[u8], xq: [&[Q8K]; 4]) -> [f32; 4] { dotn_q8_0::<4>(row, xq) }
}

/// `STRATA_SHARED_SSSE3=0`: the shared path's plain loop instead of its SSSE3 version (same bits; A/B and fallback).
#[allow(dead_code)]
fn shared_ssse3_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_SHARED_SSSE3").as_deref() != Ok("0"))
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{d16, Q8K};
    use crate::quant::tables::KVALUES_IQ4NL;
    use std::arch::aarch64::*;

    pub(super) fn has_dotprod() -> bool {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }

    // Inline `sdot` wrapper for Rust 1.95 MSRV (std::arch::aarch64::vdotq_s32 stabilized later).
    #[inline]
    #[target_feature(enable = "dotprod")]
    unsafe fn sdot_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        unsafe {
            std::arch::asm!(
                "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
                acc = inout(vreg) acc,
                a = in(vreg) a,
                b = in(vreg) b,
                options(pure, nomem, nostack),
            );
        }
        acc
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dotn_q8_0<const N: usize>(row: &[u8], xqs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        let zero = vdupq_n_s32(0);
        for (i, b) in row.chunks_exact(34).enumerate() {
            let db = d16(b);
            let w0 = unsafe { vld1q_s8(b.as_ptr().add(2) as *const i8) };
            let w1 = unsafe { vld1q_s8(b.as_ptr().add(18) as *const i8) };
            let bi = i / 8;
            let o = (i % 8) * 32;
            for k in 0..N {
                let y = &xqs[k][bi];
                let yp = unsafe { y.qs.as_ptr().add(o) };
                let y0 = unsafe { vld1q_s8(yp) };
                let y1 = unsafe { vld1q_s8(yp.add(16)) };
                let acc = unsafe { sdot_s32(sdot_s32(zero, w0, y0), w1, y1) };
                out[k] += db * y.d * vaddvq_s32(acc) as f32;
            }
        }
        out
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dotn_q4_0<const N: usize>(row: &[u8], xqs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        for (i, b) in row.chunks_exact(18).enumerate() {
            let db = d16(b);
            let mn = -8.0 * db;
            let q = unsafe { vld1q_u8(b.as_ptr().add(2)) };
            let wl = vreinterpretq_s8_u8(vandq_u8(q, m0f));
            let wh = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q));
            let bi = i / 8;
            let o = (i % 8) * 32;
            let bsi = o / 16;
            for k in 0..N {
                let y = &xqs[k][bi];
                let yp = unsafe { y.qs.as_ptr().add(o) };
                let y0 = unsafe { vld1q_s8(yp) };
                let y1 = unsafe { vld1q_s8(yp.add(16)) };
                let acc = unsafe { sdot_s32(sdot_s32(zero, wl, y0), wh, y1) };
                let s = vaddvq_s32(acc);
                let bsum = y.bs[bsi] as i32 + y.bs[bsi + 1] as i32;
                out[k] += y.d * (db * s as f32 + mn * bsum as f32);
            }
        }
        out
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dotn_q4k<const N: usize>(row: &[u8], xqs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        for (bi, b) in row.chunks_exact(144).enumerate() {
            let d = d16(b);
            let dm = d16(&b[2..]);
            let sm: [(u8, u8); 8] = std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
            let mut sumi = [0i32; N];
            for j in 0..4 {
                let qp = unsafe { b.as_ptr().add(16 + 32 * j) };
                let q0 = unsafe { vld1q_u8(qp) };
                let q1 = unsafe { vld1q_u8(qp.add(16)) };
                let lo0 = vreinterpretq_s8_u8(vandq_u8(q0, m0f));
                let lo1 = vreinterpretq_s8_u8(vandq_u8(q1, m0f));
                let hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0));
                let hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1));
                let s_lo = sm[2 * j].0 as i32;
                let s_hi = sm[2 * j + 1].0 as i32;
                for k in 0..N {
                    let yp = unsafe { xqs[k][bi].qs.as_ptr().add(64 * j) };
                    let a_lo = unsafe { sdot_s32(sdot_s32(zero, lo0, vld1q_s8(yp)), lo1, vld1q_s8(yp.add(16))) };
                    let a_hi = unsafe { sdot_s32(sdot_s32(zero, hi0, vld1q_s8(yp.add(32))), hi1, vld1q_s8(yp.add(48))) };
                    sumi[k] += vaddvq_s32(a_lo) * s_lo + vaddvq_s32(a_hi) * s_hi;
                }
            }
            for k in 0..N {
                let y = &xqs[k][bi];
                let m: i32 = (0..8).map(|j| sm[j].1 as i32 * (y.bs[2 * j] + y.bs[2 * j + 1]) as i32).sum();
                out[k] += d * y.d * sumi[k] as f32 - dm * y.d * m as f32;
            }
        }
        out
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dotn_q5k<const N: usize>(row: &[u8], xqs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        let bit16 = vdupq_n_u8(16);
        for (bi, b) in row.chunks_exact(176).enumerate() {
            let d = d16(b);
            let dm = d16(&b[2..]);
            let sm: [(u8, u8); 8] = std::array::from_fn(|j| crate::quant::scale_min_k4(j, &b[4..16]));
            let qh0 = unsafe { vld1q_u8(b.as_ptr().add(16)) };
            let qh1 = unsafe { vld1q_u8(b.as_ptr().add(32)) };
            let mut sumi = [0i32; N];
            for j in 0..4 {
                let qp = unsafe { b.as_ptr().add(48 + 32 * j) };
                let q0 = unsafe { vld1q_u8(qp) };
                let q1 = unsafe { vld1q_u8(qp.add(16)) };
                let m_lo = vdupq_n_u8(1u8 << (2 * j));
                let m_hi = vdupq_n_u8(1u8 << (2 * j + 1));
                let lo0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, m0f), vandq_u8(vtstq_u8(qh0, m_lo), bit16)));
                let lo1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, m0f), vandq_u8(vtstq_u8(qh1, m_lo), bit16)));
                let hi0 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q0), vandq_u8(vtstq_u8(qh0, m_hi), bit16)));
                let hi1 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(q1), vandq_u8(vtstq_u8(qh1, m_hi), bit16)));
                let s_lo = sm[2 * j].0 as i32;
                let s_hi = sm[2 * j + 1].0 as i32;
                for k in 0..N {
                    let yp = unsafe { xqs[k][bi].qs.as_ptr().add(64 * j) };
                    let a_lo = unsafe { sdot_s32(sdot_s32(zero, lo0, vld1q_s8(yp)), lo1, vld1q_s8(yp.add(16))) };
                    let a_hi = unsafe { sdot_s32(sdot_s32(zero, hi0, vld1q_s8(yp.add(32))), hi1, vld1q_s8(yp.add(48))) };
                    sumi[k] += vaddvq_s32(a_lo) * s_lo + vaddvq_s32(a_hi) * s_hi;
                }
            }
            for k in 0..N {
                let y = &xqs[k][bi];
                let m: i32 = (0..8).map(|j| sm[j].1 as i32 * (y.bs[2 * j] + y.bs[2 * j + 1]) as i32).sum();
                out[k] += d * y.d * sumi[k] as f32 - dm * y.d * m as f32;
            }
        }
        out
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dotn_q6k<const N: usize>(row: &[u8], xqs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        let m03 = vdupq_n_u8(0x03);
        let c32 = vdupq_n_s8(32);
        for (bi, b) in row.chunks_exact(210).enumerate() {
            let d = d16(&b[208..]);
            let mut sumi = [0i32; N];
            for n in 0..2 {
                let qlp = unsafe { b.as_ptr().add(64 * n) };
                let qhp = unsafe { b.as_ptr().add(128 + 32 * n) };
                let ql0 = unsafe { vld1q_u8(qlp) };
                let ql1 = unsafe { vld1q_u8(qlp.add(16)) };
                let ql2 = unsafe { vld1q_u8(qlp.add(32)) };
                let ql3 = unsafe { vld1q_u8(qlp.add(48)) };
                let qh0 = unsafe { vld1q_u8(qhp) };
                let qh1 = unsafe { vld1q_u8(qhp.add(16)) };
                let w: [int8x16_t; 8] = [
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql0, m0f), vshlq_n_u8::<4>(vandq_u8(qh0, m03)))), c32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql1, m0f), vshlq_n_u8::<4>(vandq_u8(qh1, m03)))), c32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql2, m0f), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh0), m03)))), c32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(ql3, m0f), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh1), m03)))), c32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql0), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh0), m03)))), c32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql1), vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh1), m03)))), c32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql2), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh0)))), c32),
                    vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8::<4>(ql3), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh1)))), c32),
                ];
                let sc = &b[192 + 8 * n..192 + 8 * n + 8];
                for k in 0..N {
                    let yp = unsafe { xqs[k][bi].qs.as_ptr().add(128 * n) };
                    let mut s = 0i32;
                    for g in 0..8 {
                        let acc = unsafe { sdot_s32(zero, w[g], vld1q_s8(yp.add(16 * g))) };
                        s += (sc[g] as i8 as i32) * vaddvq_s32(acc);
                    }
                    sumi[k] += s;
                }
            }
            for k in 0..N {
                out[k] += d * xqs[k][bi].d * sumi[k] as f32;
            }
        }
        out
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dotn_iq4xs<const N: usize>(row: &[u8], xqs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        let lut = unsafe { vld1q_s8(KVALUES_IQ4NL.as_ptr()) };
        for (bi, b) in row.chunks_exact(136).enumerate() {
            let db = d16(b);
            let sh = u16::from_le_bytes([b[2], b[3]]);
            let sl = &b[4..8];
            for ib in 0..8 {
                let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) as i32 | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                let lsf = (ls - 32) as f32;
                let q = unsafe { vld1q_u8(b.as_ptr().add(8 + 16 * ib)) };
                let wl = vqtbl1q_s8(lut, vandq_u8(q, m0f));
                let wh = vqtbl1q_s8(lut, vshrq_n_u8::<4>(q));
                for k in 0..N {
                    let y = &xqs[k][bi];
                    let yp = unsafe { y.qs.as_ptr().add(32 * ib) };
                    let acc = unsafe { sdot_s32(sdot_s32(zero, wl, vld1q_s8(yp)), wh, vld1q_s8(yp.add(16))) };
                    out[k] += (db * y.d) * lsf * vaddvq_s32(acc) as f32;
                }
            }
        }
        out
    }

    #[target_feature(enable = "dotprod")]
    unsafe fn dotn_iq4nl<const N: usize>(row: &[u8], xqs: [&[Q8K]; N]) -> [f32; N] {
        let mut out = [0.0f32; N];
        let zero = vdupq_n_s32(0);
        let m0f = vdupq_n_u8(0x0F);
        let lut = unsafe { vld1q_s8(KVALUES_IQ4NL.as_ptr()) };
        for (i, b) in row.chunks_exact(18).enumerate() {
            let db = d16(b);
            let q = unsafe { vld1q_u8(b.as_ptr().add(2)) };
            let wl = vqtbl1q_s8(lut, vandq_u8(q, m0f));
            let wh = vqtbl1q_s8(lut, vshrq_n_u8::<4>(q));
            let bi = i / 8;
            let o = (i % 8) * 32;
            for k in 0..N {
                let y = &xqs[k][bi];
                let yp = unsafe { y.qs.as_ptr().add(o) };
                let acc = unsafe { sdot_s32(sdot_s32(zero, wl, vld1q_s8(yp)), wh, vld1q_s8(yp.add(16))) };
                out[k] += db * y.d * vaddvq_s32(acc) as f32;
            }
        }
        out
    }

    pub(super) fn dot_q8_0(row: &[u8], xq: &[Q8K]) -> f32 { unsafe { dotn_q8_0::<1>(row, [xq])[0] } }
    pub(super) fn dot_q4_0(row: &[u8], xq: &[Q8K]) -> f32 { unsafe { dotn_q4_0::<1>(row, [xq])[0] } }
    pub(super) fn dot_q4k(row: &[u8], xq: &[Q8K]) -> f32 { unsafe { dotn_q4k::<1>(row, [xq])[0] } }
    pub(super) fn dot_q5k(row: &[u8], xq: &[Q8K]) -> f32 { unsafe { dotn_q5k::<1>(row, [xq])[0] } }
    pub(super) fn dot_q6k(row: &[u8], xq: &[Q8K]) -> f32 { unsafe { dotn_q6k::<1>(row, [xq])[0] } }
    pub(super) fn dot_iq4xs(row: &[u8], xq: &[Q8K]) -> f32 { unsafe { dotn_iq4xs::<1>(row, [xq])[0] } }
    pub(super) fn dot_iq4nl(row: &[u8], xq: &[Q8K]) -> f32 { unsafe { dotn_iq4nl::<1>(row, [xq])[0] } }

    pub(super) fn dot4_q8_0(row: &[u8], xqs: [&[Q8K]; 4]) -> [f32; 4] { unsafe { dotn_q8_0::<4>(row, xqs) } }
    pub(super) fn dot4_q4_0(row: &[u8], xqs: [&[Q8K]; 4]) -> [f32; 4] { unsafe { dotn_q4_0::<4>(row, xqs) } }
    pub(super) fn dot4_q4k(row: &[u8], xqs: [&[Q8K]; 4]) -> [f32; 4] { unsafe { dotn_q4k::<4>(row, xqs) } }
    pub(super) fn dot4_q5k(row: &[u8], xqs: [&[Q8K]; 4]) -> [f32; 4] { unsafe { dotn_q5k::<4>(row, xqs) } }
    pub(super) fn dot4_q6k(row: &[u8], xqs: [&[Q8K]; 4]) -> [f32; 4] { unsafe { dotn_q6k::<4>(row, xqs) } }
    pub(super) fn dot4_iq4xs(row: &[u8], xqs: [&[Q8K]; 4]) -> [f32; 4] { unsafe { dotn_iq4xs::<4>(row, xqs) } }
    pub(super) fn dot4_iq4nl(row: &[u8], xqs: [&[Q8K]; 4]) -> [f32; 4] { unsafe { dotn_iq4nl::<4>(row, xqs) } }
}

fn prefer_shared_int() -> bool {
    static PREFER: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *PREFER.get_or_init(|| std::env::var("STRATA_CPU_SHARED_INT").as_deref() == Ok("1")
        || (!cfg!(target_feature = "avx2") && std::env::var_os("STRATA_SCALAR").is_none()))
}

/// `STRATA_FORCE_AVX2=1` (named as in Strata): the kernels of a CPU with AVX2 but without AVX-512 and AVX-VNNI, such as
/// a Ryzen 5000, on a newer CPU, to test and time them there.
pub fn force_avx2() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("STRATA_FORCE_AVX2").as_deref() == Ok("1"))
}

/// Selects the single-row integer kernel for `ty`.
///
/// Dispatch order: shared integer path, optional AVX-512 (`STRATA_AVX512`),
/// TQ kernels, AVX-512 grid kernels, then AVX-VNNI K-quants, then AVX2.
/// AVX-VNNI is offered only when `avx_vnni::has_avx_vnni` is true, AVX-512VL
/// is absent, and `STRATA_NO_AVXVNNI` is not `1`. Q4_K and Q6_K VNNI keep the AVX2 bits.
/// Default Q5_K Pack matches the integer block sum and may differ from AVX2
/// only by f32 rounding order.
///
/// Args:
///     ty: Weight type of the expert tensor.
///
/// Returns:
///     `Some(kernel)` when `ty` has an integer Q8_K dot; `None` otherwise.
///     The caller then falls back to f32 dequantization.
pub fn int_dot(ty: GgmlType) -> Option<fn(&[u8], &[Q8K]) -> f32> {
    int_dot_with_policy(ty, kquant_fma::default_policy())
}

/// Like [`int_dot`], but selects the K-quant (`Q4_K`, `Q6_K`) accumulation policy explicitly.
pub fn int_dot_with_policy(ty: GgmlType, policy: KQuantAccumPolicy) -> Option<fn(&[u8], &[Q8K]) -> f32> {
    #[cfg(target_arch = "aarch64")]
    if std::env::var_os("STRATA_SCALAR").is_none() && neon::has_dotprod() {
        match ty {
            GgmlType::Q8_0 => return Some(neon::dot_q8_0),
            GgmlType::Q4_0 => return Some(neon::dot_q4_0),
            GgmlType::Q4K => return Some(neon::dot_q4k),
            GgmlType::Q5K => return Some(neon::dot_q5k),
            GgmlType::Q6K => return Some(neon::dot_q6k),
            GgmlType::IQ4XS => return Some(neon::dot_iq4xs),
            GgmlType::IQ4NL => return Some(neon::dot_iq4nl),
            _ => {}
        }
    }
    if prefer_shared_int() {
        #[cfg(target_feature = "avx2")]
        if std::env::var_os("STRATA_SCALAR").is_none() {
            if let Some(dot) = affine_dot1::<true>(ty) { return Some(dot); }
        }
        // The same path with SSSE3 where there is no AVX2 (its bits; `STRATA_SHARED_SSSE3=0` keeps the plain loop).
        #[cfg(all(target_arch = "x86_64", target_feature = "ssse3", not(target_feature = "avx2")))]
        if shared_ssse3_on() {
            match ty {
                GgmlType::Q4K => return Some(shared_ssse3::dot_q4k), GgmlType::IQ2XXS => return Some(shared_ssse3::dot_iq2xxs),
                GgmlType::Q8_0 => return Some(shared_ssse3::dot_q8_0),
                GgmlType::IQ1S => return Some(shared_ssse3::dot_iq1s), GgmlType::IQ1M => return Some(shared_ssse3::dot_iq1m),
                GgmlType::Q5K => return Some(shared_ssse3::dot_q5k), GgmlType::Q6K => return Some(shared_ssse3::dot_q6k),
                GgmlType::IQ4NL => return Some(shared_ssse3::dot_iq4nl), GgmlType::IQ4XS => return Some(shared_ssse3::dot_iq4xs),
                GgmlType::Q4_0 => return Some(shared_ssse3::dot_q4::<false, false>), GgmlType::Q4_1 => return Some(shared_ssse3::dot_q4::<false, true>),
                GgmlType::Q5_0 => return Some(shared_ssse3::dot_q4::<true, false>), GgmlType::Q5_1 => return Some(shared_ssse3::dot_q4::<true, true>),
                GgmlType::Q2_0 => return Some(shared_ssse3::dot_q2_0),
                GgmlType::IQ2XS => return Some(shared_ssse3::dot_iq2xs), GgmlType::IQ2S => return Some(shared_ssse3::dot_iq2s),
                GgmlType::IQ3XXS => return Some(shared_ssse3::dot_iq3xxs), GgmlType::IQ3S => return Some(shared_ssse3::dot_iq3s),
                GgmlType::Q2K => return Some(shared_ssse3::dot_q2k), GgmlType::Q3K => return Some(shared_ssse3::dot_q3k), _ => {}
            }
        }
        if let Some(dot) = affine_dot1::<false>(ty) { return Some(dot); }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vnni", target_feature = "avx512vbmi"))]
    // Opt-in: these kernels add the block sums in a different order than the AVX2 ones, so their results differ in the
    // last bits, and that is enough to make a drafted run and a plain greedy run pick different tokens at a near tie.
    if std::env::var_os("STRATA_SCALAR").is_none() && std::env::var_os("STRATA_AVX512").is_some() {
        match ty {
            GgmlType::Q8_0 => return Some(avx512::dot_q8_0),
            GgmlType::Q4_0 => return Some(avx512::dot_q4::<2>),
            GgmlType::Q4_1 => return Some(avx512::dot_q4::<3>),
            GgmlType::Q5_0 => return Some(avx512::dot_q4::<6>),
            GgmlType::Q5_1 => return Some(avx512::dot_q4::<7>),
            GgmlType::IQ4NL => return Some(avx512::dot_iq4nl),
            GgmlType::IQ4XS => return Some(avx512::dot_iq4xs),
            GgmlType::Q4K => return Some(avx512::dot_q4k),
            GgmlType::Q6K => return Some(avx512::dot_q6k),
            GgmlType::TQ1_0 => return Some(avx512::dot_tq1_0),
            GgmlType::IQ1S => return Some(avx512::dot_iq1s),
            GgmlType::IQ2XXS => return Some(avx512::dot_iq2xxs),
            GgmlType::IQ3S => return Some(avx512::dot_iq3s),
            _ => {}
        }
    }
    #[cfg(target_feature = "avx2")]
    if std::env::var_os("STRATA_SCALAR").is_none() && std::env::var_os("STRATA_TQ_F32").is_none() {
        // Same bits as dot_tq_i; picked at run time, so a binary built without AVX-512 still uses it where it exists.
        if avx2::has_avx512_tq() {
            match ty {
                GgmlType::TQK6 => return Some(avx2::dot_tq_v::<26>),
                GgmlType::TQK7 => return Some(avx2::dot_tq_v::<30>),
                _ => {}
            }
        }
        match ty {
            GgmlType::TQ2T => return Some(avx2::dot_tq_i::<34>),
            GgmlType::TQK6 => return Some(avx2::dot_tq_i::<26>),
            GgmlType::TQK7 => return Some(avx2::dot_tq_i::<30>),
            _ => {}
        }
    }
    #[cfg(target_feature = "avx2")]
    if ty == GgmlType::Q3K && avx2::has_avx512_vl() && std::env::var_os("STRATA_SCALAR").is_none() {
        return Some(avx2::z::dot_q3k);
    }
    #[cfg(target_feature = "avx2")]
    if std::env::var_os("STRATA_SCALAR").is_none() && avx2::z::has() {
        match ty {
            GgmlType::IQ2XXS => return Some(avx2::z::dot_iq2xxs),
            GgmlType::IQ2XS => return Some(avx2::z::dot_iq2xs),
            GgmlType::IQ3XXS => return Some(avx2::z::dot_iq3xxs),
            _ => {}
        }
    }
    #[cfg(target_feature = "avx2")]
    if std::env::var_os("STRATA_SCALAR").is_none() {
        #[cfg(target_arch = "x86_64")]
        if policy == KQuantAccumPolicy::SimdFma && kquant_fma::is_supported() && std::env::var_os("STRATA_AVX512").is_none() {
            let vnni = kquant_fma::vnni::enabled();
            match ty {
                GgmlType::Q4K => return Some(if vnni { kquant_fma::vnni::dot_q4k } else { kquant_fma::dot_q4k }),
                GgmlType::Q6K => return Some(if vnni { kquant_fma::vnni::dot_q6k } else { kquant_fma::dot_q6k }),
                _ => {}
            }
        }
        // AVX-VNNI K-quants, only without AVX-512VL. `select_dot` returns a
        // variant-specialized entry so the per-row call does not re-read the
        // process OnceLock. AVX-512VL machines keep the existing AVX2 / VL path.
        if !avx2::has_avx512_vl() && avx_vnni::has_avx_vnni() {
            if let Some(dot) = avx_vnni::select_dot(ty) {
                return Some(dot);
            }
        }
        if let Some(dot) = iq3::dot(ty) { return Some(dot); }
        return match ty { GgmlType::IQ2XS => Some(avx2::dot_iq2xs), GgmlType::IQ3XXS => Some(avx2::dot_iq3xxs), GgmlType::IQ4XS => Some(avx2::dot_iq4xs), GgmlType::IQ4NL => Some(avx2::dot_iq4nl), GgmlType::IQ3S => Some(avx2::dot_iq3s), GgmlType::Q6K => Some(avx2::dot_q6k), GgmlType::Q5K => Some(avx2::dot_q5k), GgmlType::Q8_0 => Some(avx2::dot_q8_0), GgmlType::IQ2XXS => Some(avx2::dot_iq2xxs), GgmlType::IQ2S => Some(avx2::dot_iq2s), GgmlType::IQ1S => Some(avx2::dot_iq1s), GgmlType::IQ1M => Some(avx2::dot_iq1m), GgmlType::Q2K => Some(avx2::dot_q2k), GgmlType::Q3K => Some(avx2::dot_q3k), GgmlType::Q4K => Some(avx2::dot_q4k), GgmlType::Q2_0 => Some(avx2::dot_q2_0), GgmlType::TQ1_0 => Some(avx2::dot_tq1_0), GgmlType::PTQ1_0 => Some(avx2::dot_ptq1_0), GgmlType::PTQ1R => Some(avx2::dot_ptq1r), GgmlType::NVFP4 => Some(avx2::dot_nvfp4), GgmlType::Q4_0 => Some(avx2::dot_q4::<2>), GgmlType::Q4_1 => Some(avx2::dot_q4::<3>), GgmlType::Q5_0 => Some(avx2::dot_q4::<6>), GgmlType::Q5_1 => Some(avx2::dot_q4::<7>), _ => affine_dot1::<true>(ty) };
    }
    let _ = policy;
    // A build without AVX2 gets here with STRATA_SCALAR: the SSSE3 kernels have the bits of the scalar ones below.
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3", not(target_feature = "avx2")))]
    match ty {
        GgmlType::Q4K => return Some(ssse3::dot_q4k), GgmlType::Q5K => return Some(ssse3::dot_q5k),
        GgmlType::Q6K => return Some(ssse3::dot_q6k), GgmlType::IQ4NL => return Some(ssse3::dot_iq4nl),
        GgmlType::IQ4XS => return Some(ssse3::dot_iq4xs), GgmlType::IQ2XXS => return Some(ssse3::dot_iq2xxs),
        GgmlType::IQ2XS => return Some(ssse3::dot_iq2xs), GgmlType::IQ3XXS => return Some(ssse3::dot_iq3xxs),
        GgmlType::IQ3S => return Some(ssse3::dot_iq3s), GgmlType::IQ2S => return Some(ssse3::dot_iq2s), GgmlType::Q2_0 => return Some(ssse3::dot_q2_0), _ => {}
    }
    match ty { GgmlType::IQ2XS => Some(dot_iq2xs), GgmlType::IQ3XXS => Some(dot_iq3xxs), GgmlType::IQ4XS => Some(dot_iq4xs), GgmlType::IQ4NL => Some(dot_iq4nl), GgmlType::IQ3S => Some(dot_iq3s), GgmlType::Q6K => Some(dot_q6k), GgmlType::Q5K => Some(dot_q5k), GgmlType::Q8_0 => Some(dot_q8_0), GgmlType::IQ2XXS => Some(dot_iq2xxs), GgmlType::IQ2S => Some(dot_iq2s), GgmlType::IQ1S => Some(dot_iq1s), GgmlType::IQ1M => Some(dot_iq1m), GgmlType::Q2K => Some(dot_q2k), GgmlType::Q3K => Some(dot_q3k), GgmlType::Q4K => Some(dot_q4k), GgmlType::Q2_0 => Some(dot_q2_0), GgmlType::TQ1_0 => Some(dot_tq1_0), GgmlType::NVFP4 => Some(dot_nvfp4), GgmlType::Q4_0 => Some(dot_q4::<2>), GgmlType::Q4_1 => Some(dot_q4::<3>), GgmlType::Q5_0 => Some(dot_q4::<6>), GgmlType::Q5_1 => Some(dot_q4::<7>), _ => affine_dot1::<false>(ty) }
}

fn shared_int_by_default(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::PTQ1_0 | GgmlType::PTQ1R | GgmlType::TQ2_0 | GgmlType::Q1_0 | GgmlType::PQ2_0 | GgmlType::Q8_1 | GgmlType::Q8K | GgmlType::MXFP4)
}

fn default_affine4<const SIMD: bool>(ty: GgmlType) -> Option<AffineDot<4>> {
    shared_int_by_default(ty).then(|| affine_kernel::<4, SIMD>(ty)).flatten()
}

/// Selects the 4-activation integer kernel for `ty`.
///
/// The row is read and decoded once; the four sums do not wait for each other.
/// On AVX-VNNI CPUs without AVX-512VL, Q4_K / Q5_K / Q6_K use
/// `avx_vnni::select_dot4`. `None` means the caller should fall back to
/// four [`int_dot`] calls.
///
/// Args:
///     ty: Weight type of the expert tensor.
///
/// Returns:
///     `Some(kernel)` when a 4-activation kernel exists; `None` otherwise.
pub fn int_dot4(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]> {
    int_dot4_with_policy(ty, kquant_fma::default_policy())
}

/// Like [`int_dot4`], but selects the K-quant (`Q4_K`, `Q6_K`) accumulation policy explicitly.
pub fn int_dot4_with_policy(ty: GgmlType, policy: KQuantAccumPolicy) -> Option<fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]> {
    #[cfg(target_arch = "aarch64")]
    if std::env::var_os("STRATA_SCALAR").is_none() && neon::has_dotprod() {
        match ty {
            GgmlType::Q8_0 => return Some(neon::dot4_q8_0),
            GgmlType::Q4_0 => return Some(neon::dot4_q4_0),
            GgmlType::Q4K => return Some(neon::dot4_q4k),
            GgmlType::Q5K => return Some(neon::dot4_q5k),
            GgmlType::Q6K => return Some(neon::dot4_q6k),
            GgmlType::IQ4XS => return Some(neon::dot4_iq4xs),
            GgmlType::IQ4NL => return Some(neon::dot4_iq4nl),
            _ => {}
        }
    }
    if prefer_shared_int() {
        #[cfg(target_feature = "avx2")]
        if std::env::var_os("STRATA_SCALAR").is_none() {
            if let Some(dot) = affine_kernel::<4, true>(ty) { return Some(dot); }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "ssse3", not(target_feature = "avx2")))]
        if shared_ssse3_on() {
            match ty {
                GgmlType::Q4K => return Some(shared_ssse3::dot4_q4k), GgmlType::IQ2XXS => return Some(shared_ssse3::dot4_iq2xxs),
                GgmlType::Q8_0 => return Some(shared_ssse3::dot4_q8_0),
                GgmlType::IQ1S => return Some(shared_ssse3::dot4_iq1s), GgmlType::IQ1M => return Some(shared_ssse3::dot4_iq1m),
                GgmlType::Q5K => return Some(shared_ssse3::dot4_q5k), GgmlType::Q6K => return Some(shared_ssse3::dot4_q6k),
                GgmlType::IQ4NL => return Some(shared_ssse3::dot4_iq4nl), GgmlType::IQ4XS => return Some(shared_ssse3::dot4_iq4xs),
                GgmlType::Q4_0 => return Some(shared_ssse3::dot4_q4::<false, false>), GgmlType::Q4_1 => return Some(shared_ssse3::dot4_q4::<false, true>),
                GgmlType::Q5_0 => return Some(shared_ssse3::dot4_q4::<true, false>), GgmlType::Q5_1 => return Some(shared_ssse3::dot4_q4::<true, true>),
                GgmlType::Q2_0 => return Some(shared_ssse3::dot4_q2_0),
                GgmlType::IQ2XS => return Some(shared_ssse3::dot4_iq2xs), GgmlType::IQ2S => return Some(shared_ssse3::dot4_iq2s),
                GgmlType::IQ3XXS => return Some(shared_ssse3::dot4_iq3xxs), GgmlType::IQ3S => return Some(shared_ssse3::dot4_iq3s),
                GgmlType::Q2K => return Some(shared_ssse3::dot4_q2k), GgmlType::Q3K => return Some(shared_ssse3::dot4_q3k), _ => {}
            }
        }
        if let Some(dot) = affine_kernel::<4, false>(ty) { return Some(dot); }
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vnni", target_feature = "avx512vbmi"))]
    if std::env::var_os("STRATA_SCALAR").is_none() && std::env::var_os("STRATA_AVX512").is_some() {
        return match ty {
            GgmlType::Q8_0 => Some(avx512::dot4_q8_0),
            GgmlType::IQ4NL => Some(avx512::dot4_iq4nl),
            GgmlType::IQ4XS => Some(avx512::dot4_iq4xs),
            GgmlType::Q6K => Some(avx512::dot4_q6k),
            GgmlType::PTQ1_0 => Some(avx2::dot4_ptq1_0), GgmlType::PTQ1R => Some(avx2::dot4_ptq1r),
            _ => default_affine4::<true>(ty),
        };
    }
    #[cfg(target_feature = "avx2")]
    if std::env::var_os("STRATA_SCALAR").is_none()
        && (std::env::var_os("STRATA_AVX512").is_none() || matches!(ty, GgmlType::PTQ1_0 | GgmlType::PTQ1R)) {
        // Same kernels with AVX-512VL/VNNI codegen where the CPU has it (a no-op in a native build that already has it).
        let vl = avx2::has_avx512_vl();
        if vl && avx2::z::has() {
            match ty {
                GgmlType::IQ2XXS => return Some(avx2::z::dot4_iq2xxs), GgmlType::IQ2XS => return Some(avx2::z::dot4_iq2xs), GgmlType::IQ2S => return Some(avx2::z::dot4_iq2s),
                GgmlType::IQ3XXS => return Some(avx2::z::dot4_iq3xxs), GgmlType::IQ3S => return Some(avx2::z::dot4_iq3s), _ => {}
            }
        }
        #[cfg(target_arch = "x86_64")]
        if policy == KQuantAccumPolicy::SimdFma && kquant_fma::is_supported() && std::env::var_os("STRATA_AVX512").is_none() {
            let vnni = kquant_fma::vnni::enabled();
            match ty {
                GgmlType::Q4K => return Some(if vl { kquant_fma::vl::dot4_q4k } else if vnni { kquant_fma::vnni::dotn_q4k::<4> } else { kquant_fma::dot4_q4k }),
                GgmlType::Q6K => return Some(if vl { kquant_fma::vl::dot4_q6k } else if vnni { kquant_fma::vnni::dot4_q6k } else { kquant_fma::dot4_q6k }),
                _ => {}
            }
        }
        // AVX-VNNI without AVX-512VL (Core 12th–14th gen, Core Ultra, Arrow Lake):
        // VEX `vpdpbusd` + `vpdpwssd`. AVX-512VL machines keep the EVEX path.
        if !vl && avx_vnni::has_avx_vnni() {
            if let Some(dot4) = avx_vnni::select_dot4(ty) {
                return Some(dot4);
            }
        }
        if let Some(dot4) = iq3::dot4(ty) { return Some(dot4); }
        macro_rules! k { ($f:ident) => { Some(if vl { avx2::vl::$f } else { avx2::$f }) } }
        return match ty { GgmlType::Q8_0 => k!(dot4_q8_0), GgmlType::IQ4NL => k!(dot4_iq4nl), GgmlType::Q5K => k!(dot4_q5k), GgmlType::Q6K => k!(dot4_q6k), GgmlType::Q4K => k!(dot4_q4k), GgmlType::Q2K => k!(dot4_q2k), GgmlType::Q3K => k!(dot4_q3k), GgmlType::IQ2XXS => k!(dot4_iq2xxs), GgmlType::IQ2XS => k!(dot4_iq2xs), GgmlType::IQ2S => k!(dot4_iq2s), GgmlType::IQ3XXS => k!(dot4_iq3xxs), GgmlType::IQ3S => k!(dot4_iq3s), GgmlType::IQ1S => k!(dot4_iq1s), GgmlType::IQ1M => k!(dot4_iq1m), GgmlType::Q2_0 => k!(dot4_q2_0), GgmlType::IQ4XS => k!(dot4_iq4xs), GgmlType::PTQ1_0 => Some(avx2::dot4_ptq1_0), GgmlType::PTQ1R => Some(avx2::dot4_ptq1r), _ => default_affine4::<true>(ty) };
    }
    let _ = policy;
    #[cfg(target_feature = "avx2")]
    if std::env::var_os("STRATA_SCALAR").is_none() {
        return default_affine4::<true>(ty);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3", not(target_feature = "avx2")))]
    match ty {
        GgmlType::Q4K => return Some(ssse3::dot4_q4k), GgmlType::Q5K => return Some(ssse3::dot4_q5k),
        GgmlType::Q6K => return Some(ssse3::dot4_q6k), GgmlType::IQ4NL => return Some(ssse3::dot4_iq4nl),
        GgmlType::IQ4XS => return Some(ssse3::dot4_iq4xs), GgmlType::IQ2XXS => return Some(ssse3::dot4_iq2xxs),
        GgmlType::IQ2XS => return Some(ssse3::dot4_iq2xs), GgmlType::IQ3XXS => return Some(ssse3::dot4_iq3xxs),
        GgmlType::IQ3S => return Some(ssse3::dot4_iq3s), GgmlType::IQ2S => return Some(ssse3::dot4_iq2s), GgmlType::Q2_0 => return Some(ssse3::dot4_q2_0), _ => {}
    }
    default_affine4::<false>(ty)
}

/// Eight dots of one row at once, with `int_dot`'s bits (see `int_dot4`): the grid types, whose decoding costs more
/// than the products, so a batch of tokens (prompt experts on the CPU) decodes each block an eighth as often. Needs
/// AVX-512VL for the registers; None elsewhere.
pub fn int_dot8(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 8]) -> [f32; 8]> {
    #[cfg(target_feature = "avx2")]
    if std::env::var_os("STRATA_SCALAR").is_none() && std::env::var_os("STRATA_AVX512").is_none() && !prefer_shared_int() && avx2::has_avx512_vl() {
        if avx2::z::has() {
            return match ty {
                GgmlType::IQ2XXS => Some(avx2::z::dot8_iq2xxs), GgmlType::IQ2XS => Some(avx2::z::dot8_iq2xs), GgmlType::IQ2S => Some(avx2::z::dot8_iq2s),
                GgmlType::IQ3XXS => Some(avx2::z::dot8_iq3xxs), GgmlType::IQ3S => Some(avx2::z::dot8_iq3s),
                GgmlType::Q2_0 => Some(avx2::vl::dot8_q2_0), GgmlType::IQ4NL => Some(avx2::vl::dot8_iq4nl), _ => None,
            };
        }
        return match ty {
            GgmlType::IQ2XXS => Some(avx2::vl::dot8_iq2xxs), GgmlType::IQ2XS => Some(avx2::vl::dot8_iq2xs), GgmlType::IQ2S => Some(avx2::vl::dot8_iq2s),
            GgmlType::IQ3XXS => Some(avx2::vl::dot8_iq3xxs), GgmlType::IQ3S => Some(avx2::vl::dot8_iq3s),
            GgmlType::Q2_0 => Some(avx2::vl::dot8_q2_0), GgmlType::IQ4NL => Some(avx2::vl::dot8_iq4nl), _ => None,
        };
    }
    let _ = ty;
    None
}

/// `int_dot8` for activations flipped by `flip` (the AVX-512 grid kernels' `dotn_off`), where there is one.
pub fn int_dot8_off(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 8]) -> [f32; 8]> {
    #[cfg(target_feature = "avx2")]
    if int_dot8(ty).is_some() && avx2::z::has() {
        return match ty {
            GgmlType::IQ2XXS => Some(avx2::z::dot8o_iq2xxs), GgmlType::IQ2XS => Some(avx2::z::dot8o_iq2xs), GgmlType::IQ2S => Some(avx2::z::dot8o_iq2s),
            GgmlType::IQ3XXS => Some(avx2::z::dot8o_iq3xxs), GgmlType::IQ3S => Some(avx2::z::dot8o_iq3s), _ => None,
        };
    }
    let _ = ty;
    None
}

/// `int_dot8_off`'s kernels for sixteen activations.
pub fn int_dot16_off(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 16]) -> [f32; 16]> {
    #[cfg(target_feature = "avx2")]
    if int_dot8_off(ty).is_some() {
        return match ty {
            GgmlType::IQ2XXS => Some(avx2::z::dot16o_iq2xxs), GgmlType::IQ2XS => Some(avx2::z::dot16o_iq2xs), GgmlType::IQ2S => Some(avx2::z::dot16o_iq2s),
            GgmlType::IQ3XXS => Some(avx2::z::dot16o_iq3xxs), GgmlType::IQ3S => Some(avx2::z::dot16o_iq3s), _ => None,
        };
    }
    let _ = ty;
    None
}

/// Sixteen activations a row read for the short down rows of Q2_0 and IQ4_NL (prompt experts on the CPU), with the
/// bits of `int_dot`.
pub fn int_dot16(ty: GgmlType) -> Option<fn(&[u8], [&[Q8K]; 16]) -> [f32; 16]> {
    #[cfg(target_feature = "avx2")]
    if int_dot8(ty).is_some() {
        return match ty { GgmlType::Q2_0 => Some(avx2::vl::dot16_q2_0), GgmlType::IQ4NL => Some(avx2::vl::dot16_iq4nl), _ => None };
    }
    let _ = ty;
    None
}

/// The activation with 128 added to each value (bytes xor 0x80), as `int_dot8_off`'s kernels read it.
pub fn flip(x: &Q8K) -> Q8K { Q8K { d: x.d, qs: x.qs.map(|q| q ^ -128), bs: x.bs } }

/// Bytes of one Q4_K block of 8 rows in a `repack_q4k_x8` tile: d[8] and dmin[8] as f32 (64), the scales and then
/// the mins as [sub-block][row] bytes (128), and the 128 quant bytes of each row as 32 runs of 4 bytes, run k of
/// rows 0..8 together (1024).
pub const X8_BLOCK: usize = 1216;

/// Bytes of one Q6_K (or Q3_K) block of 8 rows in a `repack_q6k_x8` tile: d[8] as f32 (32), the scales as
/// [group][row] (128), the codes as 64 runs of 4 bytes of the 8 rows (2048).
pub const Q6_X8_BLOCK: usize = 2208;

/// Bytes of one Q2_K block of 8 rows: the Q6_K layout, then dmin[8] as f32 (32) and the mins as [group][row] (128).
pub const Q2_X8_BLOCK: usize = 2368;

/// Bytes of one Q8_0 block (32 columns) of 8 rows: d[8] as f32 (32), the values as 8 runs of 4 bytes of the 8 rows.
pub const Q8_X8_BLOCK: usize = 288;

/// Scores 8-row prefill tiles of `w` against every activation in `xq`.
///
/// Each group of 8 rows is repacked into an L1/L2-sized tile and then read
/// once for all activations. Results match the scalar dot per `(row, activation)`,
/// which are also the bits of [`int_dot`] and [`int_dot4`] for these types.
///
/// Dispatch:
///
/// * AVX-512VL/VNNI: `avx2::vl::rows_x8` (EVEX `vpdpbusd`)
/// * AVX-VNNI without AVX-512VL: `avx2::vnni_x8::rows_x8` (VEX `vpdpbusd`)
/// * otherwise: AVX2 maddubs (`V = 0`)
///
/// Args:
///     ty: Q4_K, Q6_K, Q3_K, Q2_K, or Q8_0.
///     w: Packed rows, `rb` bytes each; row count must be a multiple of 8.
///     rb: Bytes per weight row.
///     xq: One Q8_K stream per activation/token.
///     sc: Tensor scale.
///     o: Destination `o[r * n + t]` with `n = xq.len()`.
///
/// Returns:
///     `true` when the tiles were scored. `false` when the binary has no AVX2
///     kernel, `ty` is another type, `STRATA_SCALAR` is set, `STRATA_AVX512` is
///     set, or `STRATA_Q4K_X8=0`; the caller then takes its usual path.
pub fn rows_x8(ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32]) -> bool {
    rows_x8_with_policy(ty, w, rb, xq, sc, o, kquant_fma::default_policy())
}

/// Like [`rows_x8`], respecting `policy`. Returns `false` for `Q4_K` / `Q6_K`
/// under [`KQuantAccumPolicy::SimdFma`] because the packed 8-row tiles use
/// scalar-order per-superblock accumulation; callers then use `int_dot4` / `int_dot`.
pub fn rows_x8_with_policy(ty: GgmlType, w: &[u8], rb: usize, xq: &[impl AsRef<[Q8K]>], sc: f32, o: &mut [f32], policy: KQuantAccumPolicy) -> bool {
    if policy == KQuantAccumPolicy::SimdFma && kquant_fma::supports_type(ty)
        && int_dot_with_policy(ty, policy).is_some_and(|dot| kquant_fma::policy_for_dot(ty, dot) == policy)
    {
        return false;
    }
    #[cfg(target_feature = "avx2")]
    if std::env::var_os("STRATA_SCALAR").is_none() && std::env::var_os("STRATA_AVX512").is_none() && std::env::var("STRATA_Q4K_X8").as_deref() != Ok("0") {
        return if avx2::has_avx512_vl() {
            avx2::vl::rows_x8(ty, w, rb, xq, sc, o)
        } else if avx_vnni::has_avx_vnni() {
            avx2::vnni_x8::rows_x8(ty, w, rb, xq, sc, o)
        } else {
            avx2::rows_x8::<0>(ty, w, rb, xq, sc, o)
        };
    }
    let _ = (ty, w, rb, xq, sc, o);
    false
}

/// y = t · x for every row, using the integer kernel when the type has one.
pub fn matvec(t: &Tensor, x: &[f32], y: &mut [f32]) {
    let rb = t.data.len() / t.rows;
    if let Some(dot) = float_dot(t.ty) {
        return y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
            for (k, v) in ys.iter_mut().enumerate() { let r = c * 32 + k; *v = dot(&t.data[r * rb..(r + 1) * rb], x) * t.scale; }
        });
    }
    let Some(dot) = int_dot(t.ty) else { return t.matvec(x, y) };
    matvec_q8k(t, &quantize_q8k(x), y, dot);
}

/// PTQ1_0R takes the AVX2 tiles (`avx2::ptq1r_tile`) when `int_dot` gives their kernel; they have its bits.
fn ptq1r_tiles(ty: GgmlType) -> bool {
    cfg!(target_feature = "avx2") && ty == GgmlType::PTQ1R && std::env::var_os("STRATA_SCALAR").is_none() && !prefer_shared_int()
}

/// Reports whether `int_dot` selected the exact AVX2 kernel `target`.
///
/// Fast-path dispatch (IQ4_XS packed dots, AVX2 Q4_K 2-row down) must use this
/// check so `STRATA_SCALAR`, `STRATA_CPU_SHARED_INT`, `STRATA_AVX512`, and
/// AVX-VNNI all keep their own kernels. An AVX-VNNI `int_dot` pointer is not
/// equal to `avx2::dot_q4k`, so decode then takes the VNNI span path.
///
/// Args:
///     dot: Kernel pointer returned by [`int_dot`].
///     target: AVX2 kernel to compare against.
///
/// Returns:
///     `true` when the two function pointers are the same address.
#[cfg(target_feature = "avx2")]
#[inline(always)]
fn uses_avx2_dot(dot: fn(&[u8], &[Q8K]) -> f32, target: fn(&[u8], &[Q8K]) -> f32) -> bool {
    std::ptr::fn_addr_eq(dot, target)
}

pub(crate) fn matvec_q8k(t: &Tensor, xq: &[Q8K], y: &mut [f32], dot: fn(&[u8], &[Q8K]) -> f32) {
    let rb = t.ty.row_bytes(t.cols as u64);
    #[cfg(target_feature = "avx2")]
    if t.ty == GgmlType::Q8_0 && rb == xq.len() * 272 && uses_avx2_dot(dot, avx2::dot_q8_0) {
        return y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
            let mut k = 0;
            while k + 4 <= ys.len() {
                let r = c * 32 + k;
                let v = avx2::q8_rows4(&t.data[r * rb..(r + 4) * rb], rb, xq);
                for j in 0..4 { ys[k + j] = v[j] * t.scale; }
                k += 4;
            }
            for k in k..ys.len() {
                let r = c * 32 + k;
                ys[k] = dot(&t.data[r * rb..(r + 1) * rb], xq) * t.scale;
            }
        });
    }
    #[cfg(target_feature = "avx2")]
    if ptq1r_tiles(t.ty) {
        // Eight rows a tile: the activation is read once for the eight.
        return y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
            let row = |k: usize| &t.data[(c * 32 + k) * rb..(c * 32 + k + 1) * rb];
            let mut k = 0;
            while k + 8 <= ys.len() {
                let v = avx2::ptq1r_tile::<8, 1>(std::array::from_fn(|j| row(k + j)), [xq]);
                for j in 0..8 { ys[k + j] = v[j][0] * t.scale; }
                k += 8;
            }
            for k in k..ys.len() { ys[k] = dot(row(k), xq) * t.scale; }
        });
    }
    y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
        for (k, v) in ys.iter_mut().enumerate() {
            let r = c * 32 + k;
            *v = dot(&t.data[r * rb..(r + 1) * rb], xq) * t.scale;
        }
    });
}

/// `matvec_q8k` of each activation in `xq`: out[j] = t · x_j, with its bits. Each task reads its rows once for every
/// four activations (`int_dot4` where the type has one), so a batch of tokens decodes each weight block a quarter as often.
pub(crate) fn matmul_q8k(t: &Tensor, xq: &[Vec<Q8K>], dot: fn(&[u8], &[Q8K]) -> f32) -> Vec<Vec<f32>> {
    if let Some(out) = kprefill::try_matmul_q8k(t, xq, dot) {
        return out;
    }
    matmul_q8k_with_dot4(t, xq, dot, int_dot4_with_policy(t.ty, kquant_fma::policy_for_dot(t.ty, dot)))
}

fn matmul_q8k_with_dot4(t: &Tensor, xq: &[Vec<Q8K>], dot: fn(&[u8], &[Q8K]) -> f32, dot4: Option<AffineDot<4>>) -> Vec<Vec<f32>> {
    const ROWS: usize = 32;
    let (rb, n) = (t.ty.row_bytes(t.cols as u64), xq.len());
    let mut out = vec![0f32; t.rows * n]; // [row][activation]
    #[cfg(target_feature = "avx2")]
    if ptq1r_tiles(t.ty) {
        // Tiles of 2 rows by 4 activations: each row block is unpacked once for four, each activation read once for two.
        // (Walking the columns in L1-sized slices, the sums carried between them, measured no faster on an i5-8365U.)
        out.par_chunks_mut(ROWS * n).enumerate().for_each(|(c, ys)| {
            let row = |r: usize| &t.data[(c * ROWS + r) * rb..(c * ROWS + r + 1) * rb];
            let nr = ys.len() / n;
            let mut j = 0;
            while j + 4 <= n {
                let xs = [&xq[j][..], &xq[j + 1], &xq[j + 2], &xq[j + 3]];
                let mut r = 0;
                while r + 2 <= nr {
                    let v = avx2::ptq1r_tile::<2, 4>([row(r), row(r + 1)], xs);
                    for (i, v) in v.iter().enumerate() { for k in 0..4 { ys[(r + i) * n + j + k] = v[k] * t.scale; } }
                    r += 2;
                }
                if r < nr {
                    let v = avx2::ptq1r_tile::<1, 4>([row(r)], xs);
                    for k in 0..4 { ys[r * n + j + k] = v[0][k] * t.scale; }
                }
                j += 4;
            }
            for j in j..n { for r in 0..nr { ys[r * n + j] = dot(row(r), &xq[j]) * t.scale; } }
        });
        return (0..n).map(|j| (0..t.rows).map(|r| out[r * n + j]).collect()).collect();
    }
    out.par_chunks_mut(ROWS * n).enumerate().for_each(|(c, ys)| {
        let row = |r: usize| &t.data[(c * ROWS + r) * rb..(c * ROWS + r + 1) * rb];
        let mut j = 0;
        while j < n {
            match dot4 {
                Some(d4) if j + 4 <= n => {
                    for r in 0..ys.len() / n {
                        let v = d4(row(r), [&xq[j], &xq[j + 1], &xq[j + 2], &xq[j + 3]]);
                        for k in 0..4 { ys[r * n + j + k] = v[k] * t.scale; }
                    }
                    j += 4;
                }
                _ => {
                    let nr = ys.len() / n;
                    #[cfg(target_feature = "avx2")]
                    if t.ty == GgmlType::Q8_0 && rb == xq[j].len() * 272 && uses_avx2_dot(dot, avx2::dot_q8_0) {
                        let mut r = 0;
                        while r + 4 <= nr {
                            let r0 = c * ROWS + r;
                            let v = avx2::q8_rows4(&t.data[r0 * rb..(r0 + 4) * rb], rb, &xq[j]);
                            for k in 0..4 { ys[(r + k) * n + j] = v[k] * t.scale; }
                            r += 4;
                        }
                        for r in r..nr { ys[r * n + j] = dot(row(r), &xq[j]) * t.scale; }
                        j += 1;
                        continue;
                    }
                    for r in 0..nr { ys[r * n + j] = dot(row(r), &xq[j]) * t.scale; }
                    j += 1;
                }
            }
        }
    });
    (0..n).map(|j| (0..t.rows).map(|r| out[r * n + j]).collect()).collect()
}

/// Rows `out.len()` of a batch of matrices: out[i] = mats[i / rows] row (i % rows) · x of that matrix, where
/// matrix j uses xs[j * xs.len() / mats.len()] (one x for all, or one each), so a shared x is quantized once.
fn batch_rows(mats: &[Tensor], xs: &[&[f32]], out: &mut [f32], policy: KQuantAccumPolicy) {
    let rows = out.len() / mats.len();
    let (dot, fdot) = (int_dot_with_policy(mats[0].ty, policy), float_dot(mats[0].ty));
    let xq: Vec<Vec<Q8K>> = if dot.is_some() { xs.iter().map(|x| quantize_q8k(x)).collect() } else { vec![] };
    // Q2_0 experts benefit from fewer Rayon tasks on AVX2. Keep enough chunks to occupy the pool,
    // including when only one expert misses; other formats keep their existing granularity.
    let batch = if mats[0].ty == GgmlType::Q2_0 && cfg!(target_feature = "avx2")
        && out.len() / 64 >= rayon::current_num_threads() { 64 } else { 16 };
    let row = |i: usize, buf: &mut Vec<f32>| -> f32 {
        let (t, r, x) = (&mats[i / rows], i % rows, i / rows * xs.len() / mats.len());
        let rb = t.data.len() / t.rows;
        match (dot, fdot) {
            (Some(d), _) => d(&t.data[r * rb..(r + 1) * rb], &xq[x]) * t.scale,
            (_, Some(d)) => d(&t.data[r * rb..(r + 1) * rb], xs[x]) * t.scale,
            _ => { t.row(r, buf); buf.iter().zip(xs[x]).map(|(a, b)| a * b).sum() }
        }
    };
    // Every thread of the pool takes the next chunk from one counter: the same chunks as a parallel iterator, without
    // its work stealing (crossbeam's epoch and deques took ~25% of the CPU expert time of Qwen3.8-Flash-Next decode).
    if dot.is_some() {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let (n, op) = (out.len(), SendPtr(out.as_mut_ptr()));
        let batch = batch * 4;
        on_pool(|| {
            let op = op;
            let mut buf = Vec::new();
            loop {
                let c = next.fetch_add(batch, std::sync::atomic::Ordering::Relaxed);
                if c >= n { break; }
                for i in c..(c + batch).min(n) { unsafe { *op.0.add(i) = row(i, &mut buf); } }
            }
        });
        return;
    }
    out.par_chunks_mut(batch).enumerate().for_each_init(|| if dot.is_none() { vec![0f32; mats[0].cols] } else { Vec::new() }, |buf, (c, ys)| {
        for (k, v) in ys.iter_mut().enumerate() { *v = row(c * batch + k, buf); }
    });
}

/// `batch_rows` for matrices that each read several inputs: matrix i takes inputs `xs[j]` for j in `mats[i].1`.
/// Outputs are in row order, with the inputs in group order within each row. Reusing the weight row
/// preserves the arithmetic of `batch_rows`.
fn group_rows(mats: &[(Tensor, &[usize])], xs: &[Vec<f32>], out: &mut [f32], policy: KQuantAccumPolicy) {
    let ty = mats[0].0.ty;
    let dot = int_dot_with_policy(ty, policy);
    let xq: Vec<Vec<Q8K>> = if dot.is_some() {
        xs.par_iter().map(|x| quantize_q8k(x)).collect()
    } else {
        Vec::new()
    };
    let dot4 = int_dot4_with_policy(ty, policy);
    let dot8 = int_dot8(ty);
    let fdot = float_dot(ty);
    let mut parts = Vec::with_capacity(mats.len());
    let mut rest = out;
    for (t, g) in mats {
        let (a, b) = rest.split_at_mut(t.rows * g.len());
        parts.push((t, *g, a));
        rest = b;
    }
    parts.into_par_iter().for_each(|(t, g, o)| {
        let rb = t.row_bytes();
        let Some(dot) = dot else {
            // Keep the expert row in scratch while all its routed tokens consume it.
            o.par_chunks_mut(16 * g.len()).enumerate().for_each_init(
                || if fdot.is_none() { vec![0.0; t.cols] } else { Vec::new() },
                |row, (c, outputs)| {
                    for (r, ys) in outputs.chunks_exact_mut(g.len()).enumerate() {
                        let r = c * 16 + r;
                        if let Some(fdot) = fdot {
                            let w = &t.data[r * rb..(r + 1) * rb];
                            for (y, &i) in ys.iter_mut().zip(g) { *y = fdot(w, &xs[i]) * t.scale; }
                        } else {
                            t.row(r, row);
                            for (y, &i) in ys.iter_mut().zip(g) { *y = row.iter().zip(&xs[i]).map(|(a, b)| a * b).sum(); }
                        }
                    }
                },
            );
            return;
        };
        o.par_chunks_mut(16 * g.len()).enumerate().for_each(|(c, o)| {
            for (k, o) in o.chunks_exact_mut(g.len()).enumerate() {
                let r = c * 16 + k;
                let w = &t.data[r * rb..(r + 1) * rb];
                let mut j = 0;
                if let Some(dot8) = dot8 {
                    while j + 8 <= g.len() {
                        let v = dot8(w, std::array::from_fn(|i| &xq[g[j + i]][..]));
                        for i in 0..8 { o[j + i] = v[i] * t.scale; }
                        j += 8;
                    }
                }
                if let Some(dot4) = dot4 {
                    while j + 4 <= g.len() {
                        let v = dot4(w, [&xq[g[j]], &xq[g[j + 1]], &xq[g[j + 2]], &xq[g[j + 3]]]);
                        for i in 0..4 { o[j + i] = v[i] * t.scale; }
                        j += 4;
                    }
                }
                for j in j..g.len() { o[j] = dot(w, &xq[g[j]]) * t.scale; }
            }
        });
    });
}

/// Weighted sum of the given routed experts of layer `il` applied to `h` (no router, no shared expert).
pub fn experts(m: &Model, il: usize, h: &[f32], sel: &[(usize, f32)]) -> Vec<f32> {
    if m.cfg.arch == crate::mellum::config::ARCH {
        return m.project_routed_experts(il, h, sel);
    }
    let c = &m.cfg;
    let mut y = vec![0f32; c.n_embd];
    if sel.is_empty() { return y; }
    let t = |s: &str| m.w.layer(il, s).unwrap_or_else(|e| panic!("{e:#}"));
    let (gate, up, down) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight"));
    let (n, ff, k) = (c.n_expert, c.n_ff_exp, sel.len());
    // Gate and up of every expert in one parallel pass (gate and up share a type in all supported files).
    let gu: Vec<Tensor> = sel.iter().flat_map(|&(e, _)| [gate.expert(e, n), up.expert(e, n)]).collect();
    let mut a = vec![0f32; 2 * k * ff];
    // Gyro files: the routed experts read rotated inputs (`config::Hadamard`); the LoRA delta below reads `acts`.
    let rot = c.hadamard.as_ref();
    let hr = rot.map(|r| r.rotated(h));
    let h = hr.as_deref().unwrap_or(h);
    if gate.ty == up.ty {
        batch_rows(&gu, &[h], &mut a, m.kquant_policy());
    } else {
        for (i, t) in gu.iter().enumerate() { matvec(t, h, &mut a[i * ff..(i + 1) * ff]); }
    }
    let acts: Vec<Vec<f32>> = a.chunks_exact(2 * ff).map(|g| (0..ff).map(|i| ops::silu(g[i]) * g[ff + i]).collect()).collect();
    let racts: Option<Vec<Vec<f32>>> = rot.map(|r| acts.iter().map(|a| r.rotated(a)).collect());
    let ds: Vec<Tensor> = sel.iter().map(|&(e, _)| down.expert(e, n)).collect();
    let mut o = vec![0f32; k * c.n_embd];
    batch_rows(&ds, &racts.as_ref().unwrap_or(&acts).iter().map(|v| v.as_slice()).collect::<Vec<_>>(), &mut o, m.kquant_policy());
    for (j, &(e, _)) in sel.iter().enumerate() {
        m.lora_delta(&format!("blk.{il}.ffn_down_exps.weight"), &acts[j], &mut o[j * c.n_embd..(j + 1) * c.n_embd], Some(e));
    }
    for (oj, &(_, w)) in o.chunks_exact(c.n_embd).zip(sel) {
        for (yy, oo) in y.iter_mut().zip(oj) { *yy += w * oo; }
    }
    y
}

struct SendPtr<T>(*mut T);
impl<T> Copy for SendPtr<T> {}
impl<T> Clone for SendPtr<T> { fn clone(&self) -> Self { *self } }
unsafe impl<T: Send> Send for SendPtr<T> {}
unsafe impl<T: Send> Sync for SendPtr<T> {}

type Q8KDot = fn(&[u8], &[Q8K]) -> f32;

/// Activation layout selected before choosing any row or batched kernel.
#[derive(Clone, Copy)]
pub(crate) enum Projection {
    Float,
    Q8O,
    Q8A,
    Q8K(Q8KDot),
    PartialQ8K(Q8KDot),
}

/// Mellum's verified integer contracts follow llama.cpp 7b923e6's CPU type
/// traits. A 896-column row can hold 28 Q8_0 blocks, but cannot hold whole
/// K-quant or superblock IQ weights. Keep the legacy dispatch for other models.
pub(crate) fn projection(m: &Model, t: &Tensor, q8o_opt_in: bool, legacy_partial: bool) -> Projection {
    use GgmlType::*;
    if m.cfg.arch == crate::mellum::config::ARCH {
        return match t.ty {
            // Keep the validated F32 activation path for floating weights.
            F32 | F16 | BF16 => Projection::Float,
            Q4_0 | Q5_0 | Q8_0 | IQ4NL if t.cols % 32 == 0 => Projection::Q8O,
            Q4_1 | Q5_1 if t.cols % 32 == 0 => Projection::Q8A,
            Q2K | Q3K | Q4K | Q5K | Q6K | IQ1S | IQ1M | IQ2XXS | IQ2XS | IQ2S
            | IQ3XXS | IQ3S | IQ4XS if t.cols % 256 == 0 => {
                int_dot_with_policy(t.ty, m.kquant_policy()).map_or(Projection::Float, Projection::Q8K)
            }
            _ => Projection::Float,
        };
    }
    if q8o_opt_in && t.ty != IQ4NL && q8o::ggml_uses_q8o(t) {
        return Projection::Q8O;
    }
    if legacy_partial && q8o_opt_in && partial_q8k::partial_q8k_eligible(t.ty, t.cols)
        && let Some(dot) = partial_q8k::partial_block_dot(t.ty)
    {
        return Projection::PartialQ8K(dot);
    }
    int_dot_with_policy(t.ty, m.kquant_policy()).map_or(Projection::Float, Projection::Q8K)
}

fn fused_q8k_dot(layout: Projection) -> Q8KDot {
    match layout {
        Projection::Q8K(dot) | Projection::PartialQ8K(dot) => dot,
        Projection::Q8O => |_, _| unreachable!("Q8_0 activation uses its own row kernel"),
        _ => unreachable!("fused experts require Q8_0 or Q8_K activations"),
    }
}

/// Whether the fused CPU experts support layer `il` (integer kernels for gate, up and down, no rotation).
pub fn fused_experts_supported(m: &Model, il: usize) -> bool {
    let t = |s: &str| m.w.layer(il, s).ok();
    let (Some(g), Some(u), Some(d)) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight")) else { return false };
    m.cfg.hadamard.is_none() && g.ty == u.ty && [&g, &d].into_iter().all(|t| {
        float_dot(t.ty).is_none()
            && matches!(projection(m, t, q8o::q8o_opt_in(), true), Projection::Q8O | Projection::Q8K(_) | Projection::PartialQ8K(_))
    })
}

/// Claim a chunk from any ready expert, favoring the last expert this worker visited for locality.
fn claim_down(chunks: &[std::sync::atomic::AtomicUsize], cursor: &mut usize, per_expert: usize) -> Option<(usize, usize)> {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    let mut spins = 0u32;
    loop {
        let mut pending = false;
        for expert in (*cursor..chunks.len()).chain(0..*cursor) {
            let count = &chunks[expert];
            let mut left = count.load(Acquire);
            while left != 0 && left != usize::MAX {
                match count.compare_exchange_weak(left, left - 1, Relaxed, Relaxed) {
                    Ok(_) => {
                        *cursor = expert;
                        return Some((expert, per_expert - left));
                    }
                    Err(actual) => left = actual,
                }
            }
            pending |= left == usize::MAX;
        }
        if !pending { return None; }
        // The thread finishing that expert's gate/up may have lost its core (more pool threads than free cores):
        // after a short spin, give the core back instead of holding it for a whole time slice.
        spins += 1;
        if spins < 256 { std::hint::spin_loop() } else { std::thread::yield_now() }
    }
}

/// Run `f` on the pool threads that come for it. `rayon::broadcast` waits until every pool thread has run it, so one
/// thread without a core (all logical CPUs in the pool, the thread driving the GPU spinning beside them) stalls the
/// whole layer for a time slice; here the threads that come take the work and a late one finds none left.
/// A pool with a logical CPU to spare (`--threads` below the CPU count) keeps `broadcast`: it wakes every thread at
/// once, where the parallel iterator wakes them one steal at a time and a short layer ends on fewer threads.
pub(crate) fn on_pool(f: impl Fn() + Sync) {
    static CPUS: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::thread::available_parallelism().map_or(0, |n| n.get()));
    let n = rayon::current_num_threads();
    if n < *CPUS { rayon::broadcast(|_| f()); } else { (0..n).into_par_iter().for_each(|_| f()); }
}

/// `experts` in one dispatch with no barrier between gate/up and down: the pool takes gate/up row chunks in
/// expert order from one counter; the thread that finishes an expert's last gate/up chunk makes its SwiGLU input
/// and publishes its down chunks. Workers can take those chunks while other experts finish gate/up.
/// The same dots, inputs and sums as `experts`: the same bits.
pub fn experts_fused(m: &Model, il: usize, h: &[f32], sel: &[(usize, f32)]) -> Vec<f32> {
    DecodeExpertScratch::new().run(m, il, h, sel).to_vec()
}

/// Buffers owned by one decode worker and reused across MoE layers.
///
/// [`DecodeExpertScratch::run`] is the single-token fused expert path. On
/// AVX-VNNI it scores each 64-row gate/up chunk and 128-row down chunk with
/// `avx_vnni::select_span_dot` so the whole chunk stays inside one
/// `#[target_feature]` frame.
pub struct DecodeExpertScratch {
    /// `STRATA_EXPERT_TIERING` (after Expert Tiering, arXiv 2612.15161): experts whose weights are still
    /// being read from the drive. They are computed last; the sums stay in the routed order, so the result has the same
    /// bits. Empty: as without it.
    pub late: Vec<usize>,
    gate_up: Vec<f32>,
    output: Vec<f32>,
    combined: Vec<f32>,
    input: Vec<Q8K>,
    input_q8o: Vec<q8o::Q8O>,
    #[cfg(target_feature = "avx2")]
    input_iq4xs: Vec<avx2::Iq4XsQ8>,
    activation: Vec<Q8K>,
    act_q8o: Vec<q8o::Q8O>,
    left: Vec<std::sync::atomic::AtomicUsize>,
    down_chunks: Vec<std::sync::atomic::AtomicUsize>,
}

impl DecodeExpertScratch {
    pub fn new() -> Self {
        Self {
            late: Vec::new(),
            gate_up: Vec::new(), output: Vec::new(), combined: Vec::new(),
            input: Vec::new(), input_q8o: Vec::new(),
            #[cfg(target_feature = "avx2")]
            input_iq4xs: Vec::new(),
            activation: Vec::new(), act_q8o: Vec::new(), left: Vec::new(), down_chunks: Vec::new(),
        }
    }

    /// Runs the fused single-token expert path for layer `il`.
    ///
    /// Args:
    ///     m: Loaded model.
    ///     il: Layer index.
    ///     h: Hidden state of the current token.
    ///     sel: Routed `(expert, weight)` pairs.
    ///
    /// Returns:
    ///     Combined expert output, bit-identical to [`experts_fused`].
    ///
    /// When `int_dot` selected an AVX-VNNI kernel, gate/up and down chunks use
    /// the matching span kernel. `STRATA_NO_AVXVNNI=1` keeps the per-row AVX2
    /// loop because `avx_vnni::select_span_dot` then returns `None`.
    pub fn run(&mut self, m: &Model, il: usize, h: &[f32], sel: &[(usize, f32)]) -> &[f32] {
        self.run_with_q8o(m, il, h, sel, q8o::q8o_opt_in())
    }

    fn run_with_q8o(&mut self, m: &Model, il: usize, h: &[f32], sel: &[(usize, f32)], q8o_on: bool) -> &[f32] {
        use std::sync::atomic::{AtomicUsize, Ordering::{Relaxed, Release, AcqRel}};
        let c = &m.cfg;
        let (n, ff, ne, k) = (c.n_expert, c.n_ff_exp, c.n_embd, sel.len());
        self.combined.resize(ne, 0.0);
        self.combined.fill(0.0);
        if k == 0 { return &self.combined; }
        let t = |s: &str| m.w.layer(il, s).unwrap_or_else(|e| panic!("{e:#}"));
        let (gate, up, down) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight"));
        let gate_layout = projection(m, &gate, q8o_on, true);
        let down_layout = projection(m, &down, q8o_on, true);
        let gate_q8o = matches!(gate_layout, Projection::Q8O);
        let down_q8o = matches!(down_layout, Projection::Q8O);
        let gate_partial = matches!(gate_layout, Projection::PartialQ8K(_));
        let down_partial = matches!(down_layout, Projection::PartialQ8K(_));
        let dg = fused_q8k_dot(gate_layout);
        let dd = fused_q8k_dot(down_layout);
        if gate_q8o {
            q8o::quantize_q8o_into(h, &mut self.input_q8o);
        } else {
            self.input.clear();
            self.input.extend(h.chunks(256).map(quantize_q8k_block));
        }
        let xq = &self.input;
        let xq_q8o = &self.input_q8o;
        let (gu_rows, down_rows) = (64usize, 128usize);
        let (ga, da) = ((2 * ff).div_ceil(gu_rows), ne.div_ceil(down_rows));
        let blocks = ff.div_ceil(256);
        let q8o_blocks = if down_q8o { ff / 32 } else { 0 };
        self.gate_up.resize(self.gate_up.len().max(2 * k * ff), 0.0);
        self.output.resize(self.output.len().max(k * ne), 0.0);
        if down_q8o {
            self.act_q8o.resize(self.act_q8o.len().max(k * q8o_blocks), q8o::Q8O::default());
        } else {
            self.activation.resize_with(self.activation.len().max(k * blocks), || Q8K { d: 0.0, qs: [0; 256], bs: [0; 16] });
        }
        self.left.resize_with(self.left.len().max(k), || AtomicUsize::new(0));
        self.down_chunks.resize_with(self.down_chunks.len().max(k), || AtomicUsize::new(0));
        let (left, down_chunks) = (&self.left[..k], &self.down_chunks[..k]);
        // Position in the order of work -> position in `sel`: the experts that are there first, `split` of them.
        let mut seq: Vec<usize> = (0..k).collect();
        seq.sort_by_key(|&j| self.late.contains(&sel[j].0));
        let split = seq.iter().filter(|&&j| !self.late.contains(&sel[j].0)).count();
        let seq = &seq;
        for counter in left { counter.store(ga, Relaxed); }
        for counter in down_chunks { counter.store(usize::MAX, Relaxed); }
        let (ap, op, aq, aq8o) = (
            SendPtr(self.gate_up.as_mut_ptr()),
            SendPtr(self.output.as_mut_ptr()),
            SendPtr(self.activation.as_mut_ptr()),
            SendPtr(self.act_q8o.as_mut_ptr()),
        );
        let next_a = [AtomicUsize::new(0), AtomicUsize::new(split * ga)];
        let (rbg, rbd) = (gate.row_bytes(), down.row_bytes());
        let pf = iq3::row_ahead();
        #[cfg(target_feature = "avx2")]
        let use_iq4xs = !gate_q8o && !gate_partial && gate.ty == GgmlType::IQ4XS && uses_avx2_dot(dg, avx2::dot_iq4xs);
        #[cfg(target_feature = "avx2")]
        let xq_iq4xs: Option<&[avx2::Iq4XsQ8]> = if use_iq4xs {
            avx2::pack_iq4xs_q8k_into(xq, &mut self.input_iq4xs);
            Some(&self.input_iq4xs)
        } else { None };
        #[cfg(target_feature = "avx2")]
        let q4k_down2: Option<fn(&[u8], &[u8], &[Q8K]) -> [f32; 2]> = if !down_q8o && !down_partial && down.ty == GgmlType::Q4K {
            if uses_avx2_dot(dd, avx2::dot_q4k) {
                Some(avx2::dot2_rows_q4k)
            } else {
                #[cfg(target_arch = "x86_64")]
                { uses_avx2_dot(dd, kquant_fma::dot_q4k).then_some(kquant_fma::dot2_rows_q4k as fn(&[u8], &[u8], &[Q8K]) -> [f32; 2]) }
                #[cfg(not(target_arch = "x86_64"))]
                { None }
            }
        } else { None };
        // Span kernels are offered only when `int_dot` already returned a VNNI
        // entry point, so a forced AVX2 decode keeps the per-row loop.
        #[cfg(target_feature = "avx2")]
        let vnni_gu_span = avx_vnni::select_span_dot(gate.ty, dg);
        #[cfg(target_feature = "avx2")]
        let vnni_dn_span = avx_vnni::select_span_dot(down.ty, dd);
        on_pool(|| {
            let (ap, op, aq, aq8o) = (ap, op, aq, aq8o);
            for (part, next_a) in [0..split, split..k].into_iter().zip(&next_a) {
            loop {
                let i = next_a.fetch_add(1, Relaxed);
                if i >= part.end * ga { break; }
                let (at, ch) = (i / ga, i % ga);
                let j = seq[at];
                let e = sel[j].0;
                let (ge, ue) = (gate.expert(e, n), up.expert(e, n));
                let r_start = ch * gu_rows;
                let r_end = ((ch + 1) * gu_rows).min(2 * ff);
                if gate_q8o {
                    for r in r_start..r_end {
                        let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                        unsafe { *ap.0.add(2 * j * ff + r) = q8o::dot_q8o(t.ty, &t.data[rr * rbg..(rr + 1) * rbg], xq_q8o) * t.scale; }
                    }
                } else {
                    #[cfg(target_feature = "avx2")]
                    if let Some(span) = vnni_gu_span {
                        let mut r = r_start;
                        while r < r_end {
                            let (t, rr, lim) = if r < ff { (&ge, r, r_end.min(ff) - r) } else { (&ue, r - ff, r_end - r) };
                            let dst = unsafe { std::slice::from_raw_parts_mut(ap.0.add(2 * j * ff + r), lim) };
                            span(&t.data[rr * rbg..(rr + lim) * rbg], rbg, xq, t.scale, dst);
                            r += lim;
                        }
                    } else if let Some(xqp) = xq_iq4xs {
                        let mut r = r_start;
                        while r < r_end {
                            let (t, rr, lim) = if r < ff { (&ge, r, r_end.min(ff) - r) } else { (&ue, r - ff, r_end - r) };
                            let mut k2 = 0;
                            iq3::ahead_first(t.data, rr * rbg, lim * rbg, pf);
                            while k2 + 2 <= lim {
                                let off0 = (rr + k2) * rbg;
                                let off1 = off0 + rbg;
                                iq3::ahead(t.data, off0, 2 * rbg, pf);
                                let [v0, v1] = avx2::dot2_iq4xs_packed(&t.data[off0..off0 + rbg], &t.data[off1..off1 + rbg], xqp);
                                unsafe {
                                    *ap.0.add(2 * j * ff + r + k2) = v0 * t.scale;
                                    *ap.0.add(2 * j * ff + r + k2 + 1) = v1 * t.scale;
                                }
                                k2 += 2;
                            }
                            if k2 < lim {
                                let off = (rr + k2) * rbg;
                                unsafe { *ap.0.add(2 * j * ff + r + k2) = avx2::dot_iq4xs_packed(&t.data[off..off + rbg], xqp) * t.scale; }
                            }
                            r += lim;
                        }
                    } else {
                        for r in r_start..r_end {
                            let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                            if r == r_start || r == ff { iq3::ahead_first(t.data, rr * rbg, (r_end - r) * rbg, pf); }
                            iq3::ahead(t.data, rr * rbg, rbg, pf);
                            unsafe { *ap.0.add(2 * j * ff + r) = dg(&t.data[rr * rbg..(rr + 1) * rbg], xq) * t.scale; }
                        }
                    }
                    #[cfg(not(target_feature = "avx2"))]
                    for r in r_start..r_end {
                        let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                        unsafe { *ap.0.add(2 * j * ff + r) = dg(&t.data[rr * rbg..(rr + 1) * rbg], xq) * t.scale; }
                    }
                }
                if left[at].fetch_sub(1, AcqRel) == 1 {
                    let g = unsafe { std::slice::from_raw_parts(ap.0.add(2 * j * ff), 2 * ff) };
                    let (gate, up) = g.split_at(ff);
                    if down_q8o {
                        let act = unsafe { std::slice::from_raw_parts_mut(aq8o.0.add(j * q8o_blocks), q8o_blocks) };
                        for ((gate, up), dst) in gate.chunks_exact(32).zip(up.chunks_exact(32)).zip(act) {
                            let mut values = [0.0; 32];
                            for ((v, &g), &u) in values.iter_mut().zip(gate).zip(up) { *v = ops::silu(g) * u; }
                            *dst = q8o::quantize_q8o_block(&values);
                        }
                    } else {
                        let act = unsafe { std::slice::from_raw_parts_mut(aq.0.add(j * blocks), blocks) };
                        for ((gate, up), dst) in gate.chunks(256).zip(up.chunks(256)).zip(act) {
                            let mut values = [0.0; 256];
                            for ((v, &g), &u) in values.iter_mut().zip(gate).zip(up) { *v = ops::silu(g) * u; }
                            *dst = quantize_q8k_block(&values[..gate.len()]);
                        }
                    }
                    down_chunks[at].store(da, Release);
                }
            }
            let mut cursor = 0;
            while let Some((at, ch)) = claim_down(&down_chunks[part.clone()], &mut cursor, da) {
                let j = seq[part.start + at];
                let de = down.expert(sel[j].0, n);
                let r_start = ch * down_rows;
                let r_end = ((ch + 1) * down_rows).min(ne);
                if down_q8o {
                    let x = unsafe { std::slice::from_raw_parts(aq8o.0.add(j * q8o_blocks), q8o_blocks) };
                    for r in r_start..r_end {
                        unsafe { *op.0.add(j * ne + r) = q8o::dot_q8o(de.ty, &de.data[r * rbd..(r + 1) * rbd], x) * de.scale; }
                    }
                } else {
                    let x = unsafe { std::slice::from_raw_parts(aq.0.add(j * blocks), blocks) };
                    #[cfg(target_feature = "avx2")]
                    if let Some(span) = vnni_dn_span {
                        let lim = r_end - r_start;
                        let dst = unsafe { std::slice::from_raw_parts_mut(op.0.add(j * ne + r_start), lim) };
                        span(&de.data[r_start * rbd..r_end * rbd], rbd, x, de.scale, dst);
                    } else if let Some(d2r) = q4k_down2 {
                        let mut r = r_start;
                        iq3::ahead_first(de.data, r * rbd, (r_end - r) * rbd, pf);
                        while r + 2 <= r_end {
                            let off0 = r * rbd;
                            let off1 = off0 + rbd;
                            iq3::ahead(de.data, off0, 2 * rbd, pf);
                            let [v0, v1] = d2r(&de.data[off0..off0 + rbd], &de.data[off1..off1 + rbd], x);
                            unsafe {
                                *op.0.add(j * ne + r) = v0 * de.scale;
                                *op.0.add(j * ne + r + 1) = v1 * de.scale;
                            }
                            r += 2;
                        }
                        if r < r_end {
                            unsafe { *op.0.add(j * ne + r) = dd(&de.data[r * rbd..(r + 1) * rbd], x) * de.scale; }
                        }
                    } else {
                        iq3::ahead_first(de.data, r_start * rbd, (r_end - r_start) * rbd, pf);
                        for r in r_start..r_end {
                            iq3::ahead(de.data, r * rbd, rbd, pf);
                            unsafe { *op.0.add(j * ne + r) = dd(&de.data[r * rbd..(r + 1) * rbd], x) * de.scale; }
                        }
                    }
                    #[cfg(not(target_feature = "avx2"))]
                    for r in r_start..r_end { unsafe { *op.0.add(j * ne + r) = dd(&de.data[r * rbd..(r + 1) * rbd], x) * de.scale; } }
                }
            }
            }
        });
        if !m.loras.is_empty() {
            let name = format!("blk.{il}.ffn_down_exps.weight");
            for (j, &(e, _)) in sel.iter().enumerate() {
                let g = &self.gate_up[2 * j * ff..2 * (j + 1) * ff];
                let act: Vec<f32> = (0..ff).map(|i| ops::silu(g[i]) * g[ff + i]).collect();
                m.lora_delta(&name, &act, &mut self.output[j * ne..(j + 1) * ne], Some(e));
            }
        }
        for (oj, &(_, w)) in self.output.chunks_exact(ne).zip(sel) {
            for (yy, oo) in self.combined.iter_mut().zip(oj) { *yy += w * oo; }
        }
        &self.combined
    }
}

/// Dot one weight row with `len` activations produced by `xq_at(j)`, preserving each individual dot's bits.
#[inline(always)]
fn row_group_with<'a>(
    w: &[u8], len: usize, xq_at: impl Fn(usize) -> &'a [Q8K], o: &mut [f32], scale: f32,
    dot: fn(&[u8], &[Q8K]) -> f32, dot4: Option<fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]>, dot8: Option<fn(&[u8], [&[Q8K]; 8]) -> [f32; 8]>,
    off: Option<(fn(&[u8], [&[Q8K]; 16]) -> [f32; 16], fn(&[u8], [&[Q8K]; 8]) -> [f32; 8], &[Vec<Q8K>], &[usize])>,
    d16: Option<fn(&[u8], [&[Q8K]; 16]) -> [f32; 16]>,
) {
    let mut j = 0;
    if let Some((d16o, d8o, xf, g)) = off {
        while j + 16 <= len {
            let v = d16o(w, std::array::from_fn(|i| &xf[g[j + i]][..]));
            for i in 0..16 { o[j + i] = v[i] * scale; }
            j += 16;
        }
        // A single dot is cheaper for one token. For 10–15, one padded sixteen-token call
        // decodes the weights once. Nine tokens use eight and one.
        let tail = len - j;
        if tail >= 10 {
            let v = d16o(w, std::array::from_fn(|i| &xf[g[j + i.min(tail - 1)]][..]));
            for i in 0..tail { o[j + i] = v[i] * scale; }
        } else if tail >= 2 {
            let used = tail.min(8);
            let v = d8o(w, std::array::from_fn(|i| &xf[g[j + i.min(used - 1)]][..]));
            for i in 0..used { o[j + i] = v[i] * scale; }
            j += used;
        }
        if len - j == 1 { o[j] = dot(w, xq_at(j)) * scale; }
        return;
    }
    if let Some(dot16) = d16 {
        while j + 16 <= len {
            let v = dot16(w, std::array::from_fn(|i| xq_at(j + i)));
            for i in 0..16 { o[j + i] = v[i] * scale; }
            j += 16;
        }
    }
    if let Some(dot8) = dot8 {
        while j + 8 <= len {
            let v = dot8(w, std::array::from_fn(|i| xq_at(j + i)));
            for i in 0..8 { o[j + i] = v[i] * scale; }
            j += 8;
        }
    }
    if let Some(dot4) = dot4 {
        while j + 4 <= len {
            let v = dot4(w, [xq_at(j), xq_at(j + 1), xq_at(j + 2), xq_at(j + 3)]);
            for i in 0..4 { o[j + i] = v[i] * scale; }
            j += 4;
        }
    }
    for j in j..len { o[j] = dot(w, xq_at(j)) * scale; }
}

/// Dot one weight row with the group's activations, preserving each individual dot's bits.
#[inline]
fn row_group(w: &[u8], g: &[usize], xq: &[Vec<Q8K>], o: &mut [f32], scale: f32,
             dot: fn(&[u8], &[Q8K]) -> f32, dot4: Option<fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]>, dot8: Option<fn(&[u8], [&[Q8K]; 8]) -> [f32; 8]>,
             off: Option<(fn(&[u8], [&[Q8K]; 16]) -> [f32; 16], fn(&[u8], [&[Q8K]; 8]) -> [f32; 8], &[Vec<Q8K>])>,
             d16: Option<fn(&[u8], [&[Q8K]; 16]) -> [f32; 16]>) {
    row_group_with(w, g.len(), |j| &xq[g[j]], o, scale, dot, dot4, dot8, off.map(|(a, b, xf)| (a, b, xf, g)), d16);
}

/// `expert_rows` (the grouped path, integer kernels) in one dispatch, as `experts_fused` does one token: gate/up chunks
/// of each expert's rows for all its tokens in expert order from one counter; the thread that finishes an expert's
/// last chunk makes the SwiGLU inputs of its tokens, which opens that expert's down chunks. The same kernels in the
/// same order per row as `group_rows`: the bits of `expert_rows`. None where it does not apply.
pub fn expert_rows_fused(m: &Model, il: usize, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)]) -> Option<Vec<f32>> {
    if pairs.is_empty() || !fused_experts_supported(m, il) || std::env::var_os("STRATA_PAIR_ROWS").is_some() || m.w.g.moe.no_fused {
        return None;
    }
    let mut scratch = MultiExpertScratch::new();
    scratch.run_fused_pairs(m, il, hs, pairs);
    let (ff, ne, k) = (m.cfg.n_ff_exp, m.cfg.n_embd, pairs.len());
    // Back to pair order: pair p is input j of group g, its row r at down_out[ne * at + r * gl + j].
    let mut o = vec![0f32; k * ne];
    if k <= 32 {
        for (o, &(at, gl, j)) in o.chunks_exact_mut(ne).zip(&scratch.loc[..k]) {
            for (r, v) in o.iter_mut().enumerate() { *v = scratch.down_out[ne * at + r * gl + j]; }
        }
    } else {
        let dtmp = &scratch.down_out;
        o.par_chunks_mut(ne).zip(&scratch.loc[..k]).for_each(|(o, &(at, gl, j))| {
            for (r, v) in o.iter_mut().enumerate() { *v = dtmp[ne * at + r * gl + j]; }
        });
    }
    if !m.loras.is_empty() {
        let name = format!("blk.{il}.ffn_down_exps.weight");
        for (oj, (&(at, gl, j), &(_, e, _))) in o.chunks_exact_mut(ne).zip(scratch.loc[..k].iter().zip(pairs)) {
            let act: Vec<f32> = (0..ff).map(|i| ops::silu(scratch.gate_up[2 * ff * at + i * gl + j]) * scratch.gate_up[2 * ff * at + ff * gl + i * gl + j]).collect();
            m.lora_delta(&name, &act, oj, Some(e));
        }
    }
    Some(o)
}

/// Reusable scratch buffers for multi-token verify (`nt > 1`) CPU expert execution in `CpuWorker`.
/// Shares the exact fused compute core with `expert_rows_fused` while reusing heap buffers across
/// layers and fusing the final weighted scatter into `ys` (bit-identical to `experts_multi`).
///
/// When a group has one token (`gl == 1`) and `int_dot` selected AVX-VNNI,
/// [`MultiExpertScratch::run_fused_pairs`] scores the row chunk with the VNNI
/// span kernel. Groups with `gl > 1` keep `int_dot4` / `int_dot8`.
pub struct MultiExpertScratch {
    /// `STRATA_EXPERT_TIERING` (after Expert Tiering, arXiv 2612.15161): experts whose weights are still
    /// being read from the drive. They are computed last; the sums stay in the routed order, so the result has the same
    /// bits. Empty: as without it.
    pub late: Vec<usize>,
    pairs: Vec<(usize, usize, f32)>,
    order: Vec<usize>,
    g_exp: Vec<usize>,
    g_start: Vec<usize>,
    g_len: Vec<usize>,
    toks_flat: Vec<usize>,
    loc: Vec<(usize, usize, usize)>,
    gate_up: Vec<f32>,
    down_out: Vec<f32>,
    ys: Vec<f32>,
    xq: Vec<Vec<Q8K>>,
    xqf: Vec<Vec<Q8K>>,
    inputs_q8o: Vec<Vec<q8o::Q8O>>,
    #[cfg(target_feature = "avx2")]
    xq_iq4xs: Vec<Vec<avx2::Iq4XsQ8>>,
    activation: Vec<Q8K>,
    act_q8o: Vec<q8o::Q8O>,
    left: Vec<std::sync::atomic::AtomicUsize>,
    down_chunks: Vec<std::sync::atomic::AtomicUsize>,
}

impl MultiExpertScratch {
    pub fn new() -> Self {
        Self {
            late: Vec::new(),
            pairs: Vec::new(), order: Vec::new(), g_exp: Vec::new(), g_start: Vec::new(), g_len: Vec::new(),
            toks_flat: Vec::new(), loc: Vec::new(), gate_up: Vec::new(), down_out: Vec::new(), ys: Vec::new(),
            xq: Vec::new(), xqf: Vec::new(), inputs_q8o: Vec::new(),
            #[cfg(target_feature = "avx2")]
            xq_iq4xs: Vec::new(),
            activation: Vec::new(), act_q8o: Vec::new(), left: Vec::new(), down_chunks: Vec::new(),
        }
    }

    /// Executes the grouped fused gate/up → SwiGLU+Q8K → down pass.
    ///
    /// Args:
    ///     m: Loaded model.
    ///     il: Layer index.
    ///     hs: Hidden states, one per token.
    ///     pairs: `(token, expert, weight)` routed pairs.
    ///
    /// Returns:
    ///     Writes `self.gate_up`, `self.down_out`, and `self.loc[..pairs.len()]`.
    ///     Shared by [`expert_rows_fused`] and [`MultiExpertScratch::run`].
    ///
    /// AVX-VNNI spans apply only when the expert group has `gl == 1`. Multi-token
    /// groups keep the 4-/8-activation kernels so each weight row is decoded once.
    fn run_fused_pairs(&mut self, m: &Model, il: usize, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)]) {
        self.run_fused_pairs_with_q8o(m, il, hs, pairs, q8o::q8o_opt_in());
    }

    fn run_fused_pairs_with_q8o(
        &mut self,
        m: &Model,
        il: usize,
        hs: &[Vec<f32>],
        pairs: &[(usize, usize, f32)],
        q8o_on: bool,
    ) {
        use std::sync::atomic::{AtomicUsize, Ordering::{Relaxed, Release, AcqRel}};
        let c = &m.cfg;
        let (n, ff, ne, k) = (c.n_expert, c.n_ff_exp, c.n_embd, pairs.len());
        let t = |s: &str| m.w.layer(il, s).unwrap_or_else(|e| panic!("{e:#}"));
        let (gate, up, down) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight"));

        self.order.clear();
        self.order.extend(0..k);
        self.order.sort_by_key(|&p| (self.late.contains(&pairs[p].1), pairs[p].1));

        self.g_exp.clear();
        self.g_start.clear();
        self.g_len.clear();
        self.toks_flat.clear();
        self.loc.resize(k, (0, 0, 0));
        let mut idx = 0;
        let mut at = 0;
        while idx < k {
            let exp = pairs[self.order[idx]].1;
            let mut end = idx + 1;
            while end < k && pairs[self.order[end]].1 == exp { end += 1; }
            let gl = end - idx;
            self.g_exp.push(exp);
            self.g_start.push(at);
            self.g_len.push(gl);
            for j in 0..gl {
                let p = self.order[idx + j];
                self.toks_flat.push(pairs[p].0);
                self.loc[p] = (at, gl, j);
            }
            at += gl;
            idx = end;
        }
        let ng = self.g_exp.len();
        let split = self.g_exp.iter().filter(|e| !self.late.contains(e)).count(); // the groups that are there come first

        let gate_layout = projection(m, &gate, q8o_on, true);
        let down_layout = projection(m, &down, q8o_on, true);
        let gate_q8o = matches!(gate_layout, Projection::Q8O);
        let down_q8o = matches!(down_layout, Projection::Q8O);
        let gate_partial = matches!(gate_layout, Projection::PartialQ8K(_));
        let down_partial = matches!(down_layout, Projection::PartialQ8K(_));

        if gate_q8o {
            if self.inputs_q8o.len() < hs.len() { self.inputs_q8o.resize_with(hs.len(), Vec::new); }
            for (dst, h) in self.inputs_q8o.iter_mut().zip(hs.iter()) {
                q8o::quantize_q8o_into(h, dst);
            }
        } else {
            if self.xq.len() < hs.len() { self.xq.resize_with(hs.len(), Vec::new); }
            if hs.len() <= 4 {
                for (dst, h) in self.xq.iter_mut().zip(hs.iter()) {
                    dst.clear();
                    dst.extend(h.chunks(256).map(quantize_q8k_block));
                }
            } else {
                self.xq[..hs.len()].par_iter_mut().zip(hs.par_iter()).for_each(|(dst, h)| {
                    dst.clear();
                    dst.extend(h.chunks(256).map(quantize_q8k_block));
                });
            }
        }

        let (dg, dg4, dg8) = if gate_partial {
            (fused_q8k_dot(gate_layout), partial_q8k::partial_block_dot4(gate.ty), None)
        } else {
            (fused_q8k_dot(gate_layout), int_dot4_with_policy(gate.ty, m.kquant_policy()), int_dot8(gate.ty))
        };
        let dgo = if gate_partial || gate_q8o { None } else { int_dot16_off(gate.ty).zip(int_dot8_off(gate.ty)) };
        if dgo.is_some() {
            if self.xqf.len() < hs.len() { self.xqf.resize_with(hs.len(), Vec::new); }
            if hs.len() <= 4 {
                for (dst, x) in self.xqf.iter_mut().zip(self.xq.iter().take(hs.len())) {
                    dst.clear();
                    dst.extend(x.iter().map(flip));
                }
            } else {
                self.xqf[..hs.len()].par_iter_mut().zip(self.xq[..hs.len()].par_iter()).for_each(|(dst, x)| {
                    dst.clear();
                    dst.extend(x.iter().map(flip));
                });
            }
        }
        let (dd, dd4, dd8, dd16) = if down_partial {
            (fused_q8k_dot(down_layout), partial_q8k::partial_block_dot4(down.ty), None, None)
        } else {
            (fused_q8k_dot(down_layout), int_dot4_with_policy(down.ty, m.kquant_policy()), int_dot8(down.ty), int_dot16(down.ty))
        };

        #[cfg(target_feature = "avx2")]
        let use_iq4xs = gate.ty == GgmlType::IQ4XS && uses_avx2_dot(dg, avx2::dot_iq4xs);
        #[cfg(target_feature = "avx2")]
        let pack_iq4xs = use_iq4xs && self.g_len.iter().any(|&gl| gl == 1);
        #[cfg(target_feature = "avx2")]
        if pack_iq4xs {
            if self.xq_iq4xs.len() < hs.len() { self.xq_iq4xs.resize_with(hs.len(), Vec::new); }
            for (dst, x) in self.xq_iq4xs.iter_mut().zip(self.xq.iter().take(hs.len())) {
                avx2::pack_iq4xs_q8k_into(x, dst);
            }
        }
        #[cfg(target_feature = "avx2")]
        let q4k_down = if down.ty == GgmlType::Q4K {
            if uses_avx2_dot(dd, avx2::dot_q4k) {
                Some((
                    avx2::dot2_rows_q4k as fn(&[u8], &[u8], &[Q8K]) -> [f32; 2],
                    avx2::dot2_q4k as fn(&[u8], [&[Q8K]; 2]) -> [f32; 2],
                    avx2::dot3_q4k as fn(&[u8], [&[Q8K]; 3]) -> [f32; 3],
                    avx2::dot4_q4k as fn(&[u8], [&[Q8K]; 4]) -> [f32; 4],
                ))
            } else {
                #[cfg(target_arch = "x86_64")]
                {
                    if uses_avx2_dot(dd, kquant_fma::vnni::dot_q4k) {
                        Some((
                            kquant_fma::dot2_rows_q4k as fn(&[u8], &[u8], &[Q8K]) -> [f32; 2],
                            kquant_fma::vnni::dotn_q4k::<2> as fn(&[u8], [&[Q8K]; 2]) -> [f32; 2],
                            kquant_fma::vnni::dotn_q4k::<3> as fn(&[u8], [&[Q8K]; 3]) -> [f32; 3],
                            kquant_fma::vnni::dotn_q4k::<4> as fn(&[u8], [&[Q8K]; 4]) -> [f32; 4],
                        ))
                    } else {
                        uses_avx2_dot(dd, kquant_fma::dot_q4k).then_some((
                            kquant_fma::dot2_rows_q4k as fn(&[u8], &[u8], &[Q8K]) -> [f32; 2],
                            kquant_fma::dot2_q4k as fn(&[u8], [&[Q8K]; 2]) -> [f32; 2],
                            kquant_fma::dot3_q4k as fn(&[u8], [&[Q8K]; 3]) -> [f32; 3],
                            kquant_fma::dot4_q4k as fn(&[u8], [&[Q8K]; 4]) -> [f32; 4],
                        ))
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                { None }
            }
        } else { None };
        // Single-token groups reuse the decode spans. Batched groups decode
        // each weight block once for several tokens when a matching kernel exists.
        #[cfg(target_feature = "avx2")]
        let vnni_gu_span = avx_vnni::select_span_dot(gate.ty, dg);
        #[cfg(target_feature = "avx2")]
        let vnni_dn_span = avx_vnni::select_span_dot(down.ty, dd);

        let ch_gu: usize = if hs.len() <= 4 { 64 } else { 32 };
        let ch_dn: usize = if hs.len() <= 4 { 128 } else { 32 };
        let (ga, da) = ((2 * ff).div_ceil(ch_gu), ne.div_ceil(ch_dn));
        let act_blocks = ff.div_ceil(256);
        let q8o_blocks = if down_q8o { ff / 32 } else { 0 };

        self.gate_up.resize(self.gate_up.len().max(2 * k * ff), 0.0);
        self.down_out.resize(self.down_out.len().max(k * ne), 0.0);
        if down_q8o {
            self.act_q8o.resize(self.act_q8o.len().max(k * q8o_blocks), q8o::Q8O::default());
        } else {
            self.activation.resize_with(self.activation.len().max(k * act_blocks), || Q8K { d: 0.0, qs: [0; 256], bs: [0; 16] });
        }
        self.left.resize_with(self.left.len().max(ng), || AtomicUsize::new(0));
        self.down_chunks.resize_with(self.down_chunks.len().max(ng), || AtomicUsize::new(0));
        let (left, down_chunks) = (&self.left[..ng], &self.down_chunks[..ng]);
        for c_l in left { c_l.store(ga, Relaxed); }
        for c_d in down_chunks { c_d.store(usize::MAX, Relaxed); }

        let (tp, dp, aq, aq8o) = (
            SendPtr(self.gate_up.as_mut_ptr()),
            SendPtr(self.down_out.as_mut_ptr()),
            SendPtr(self.activation.as_mut_ptr()),
            SendPtr(self.act_q8o.as_mut_ptr()),
        );
        let next_a = [AtomicUsize::new(0), AtomicUsize::new(split * ga)];
        let (rbg, rbd) = (gate.row_bytes(), down.row_bytes());
        let pf = iq3::row_ahead();
        let (dg23, dd23) = (iq3::dot23(gate.ty).filter(|_| !gate_partial && dgo.is_none()), iq3::dot23(down.ty).filter(|_| !down_partial));
        let (g_exp, g_start, g_len, toks_flat) = (&self.g_exp, &self.g_start, &self.g_len, &self.toks_flat);
        let xq = if gate_q8o { &[] } else { &self.xq[..hs.len()] };
        let inputs_q8o = if gate_q8o { &self.inputs_q8o[..hs.len()] } else { &[] };
        let xqf_slice = if dgo.is_some() { &self.xqf[..hs.len()] } else { &[] };
        #[cfg(target_feature = "avx2")]
        let xq_iq4xs = if pack_iq4xs { &self.xq_iq4xs[..hs.len()] } else { &[] };

        on_pool(|| {
            let (tp, dp, aq, aq8o) = (tp, dp, aq, aq8o);
            for (part, next_a) in [0..split, split..ng].into_iter().zip(&next_a) {
            loop {
                let i = next_a.fetch_add(1, Relaxed);
                if i >= part.end * ga { break; }
                let (gi, ch) = (i / ga, i % ga);
                let (e, at, gl) = (g_exp[gi], g_start[gi], g_len[gi]);
                let gtoks = &toks_flat[at..at + gl];
                let (ge, ue) = (gate.expert(e, n), up.expert(e, n));
                let r_start = ch * ch_gu;
                let r_end = ((ch + 1) * ch_gu).min(2 * ff);

                if gate_q8o {
                    for r in r_start..r_end {
                        let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                        let row = &t.data[rr * rbg..(rr + 1) * rbg];
                        let dst = unsafe { std::slice::from_raw_parts_mut(tp.0.add(2 * ff * at + r * gl), gl) };
                        q8o::row_group_q8o_with_mode(t.ty, row, dst, t.scale, true, |j| &inputs_q8o[gtoks[j]]);
                    }
                } else {
                    #[cfg(target_feature = "avx2")]
                if use_iq4xs && gl <= 4 {
                    if gl == 1 {
                        let x0 = &xq_iq4xs[gtoks[0]];
                        let mut r = r_start;
                        while r < r_end {
                            let (t, rr, lim) = if r < ff { (&ge, r, r_end.min(ff) - r) } else { (&ue, r - ff, r_end - r) };
                            let mut k2 = 0;
                            iq3::ahead_first(t.data, rr * rbg, lim * rbg, pf);
                            while k2 + 2 <= lim {
                                let off0 = (rr + k2) * rbg;
                                let off1 = off0 + rbg;
                                iq3::ahead(t.data, off0, 2 * rbg, pf);
                                let [v0, v1] = avx2::dot2_iq4xs_packed(&t.data[off0..off0 + rbg], &t.data[off1..off1 + rbg], x0);
                                unsafe {
                                    *tp.0.add(2 * ff * at + r + k2) = v0 * t.scale;
                                    *tp.0.add(2 * ff * at + r + k2 + 1) = v1 * t.scale;
                                }
                                k2 += 2;
                            }
                            if k2 < lim {
                                let off = (rr + k2) * rbg;
                                unsafe { *tp.0.add(2 * ff * at + r + k2) = avx2::dot_iq4xs_packed(&t.data[off..off + rbg], x0) * t.scale; }
                            }
                            r += lim;
                        }
                    } else if gl == 2 {
                        let xs = [&xq[gtoks[0]][..], &xq[gtoks[1]][..]];
                        for r in r_start..r_end {
                            let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                            let v = avx2::dot_iq4xs_n(&t.data[rr * rbg..(rr + 1) * rbg], xs);
                            unsafe {
                                let o = tp.0.add(2 * ff * at + r * 2);
                                *o = v[0] * t.scale;
                                *o.add(1) = v[1] * t.scale;
                            }
                        }
                    } else if gl == 3 {
                        let xs = [&xq[gtoks[0]][..], &xq[gtoks[1]][..], &xq[gtoks[2]][..]];
                        for r in r_start..r_end {
                            let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                            let v = avx2::dot_iq4xs_n(&t.data[rr * rbg..(rr + 1) * rbg], xs);
                            unsafe {
                                let o = tp.0.add(2 * ff * at + r * 3);
                                *o = v[0] * t.scale;
                                *o.add(1) = v[1] * t.scale;
                                *o.add(2) = v[2] * t.scale;
                            }
                        }
                    } else {
                        let xs = [&xq[gtoks[0]][..], &xq[gtoks[1]][..], &xq[gtoks[2]][..], &xq[gtoks[3]][..]];
                        for r in r_start..r_end {
                            let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                            let v = avx2::dot_iq4xs_n(&t.data[rr * rbg..(rr + 1) * rbg], xs);
                            unsafe {
                                let o = tp.0.add(2 * ff * at + r * 4);
                                for j in 0..4 { *o.add(j) = v[j] * t.scale; }
                            }
                        }
                    }
                } else if gl == 1 && vnni_gu_span.is_some() {
                    let span = vnni_gu_span.unwrap();
                    let x0 = &xq[gtoks[0]][..];
                    let mut r = r_start;
                    while r < r_end {
                        let (t, rr, lim) = if r < ff { (&ge, r, r_end.min(ff) - r) } else { (&ue, r - ff, r_end - r) };
                        let dst = unsafe { std::slice::from_raw_parts_mut(tp.0.add(2 * ff * at + r), lim) };
                        span(&t.data[rr * rbg..(rr + lim) * rbg], rbg, x0, t.scale, dst);
                        r += lim;
                    }
                } else {
                    for r in r_start..r_end {
                        let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                        let o = unsafe { std::slice::from_raw_parts_mut(tp.0.add(2 * ff * at + r * gl), gl) };
                        if r == r_start || r == ff { iq3::ahead_first(t.data, rr * rbg, (r_end - r) * rbg, pf); }
                        iq3::ahead(t.data, rr * rbg, rbg, pf);
                        if let Some(d23) = dg23 { iq3::row_group(&t.data[rr * rbg..(rr + 1) * rbg], |j| &xq[gtoks[j]][..], o, t.scale, dg, d23, dg4); continue; }
                        row_group(&t.data[rr * rbg..(rr + 1) * rbg], gtoks, xq, o, t.scale, dg, dg4, dg8, dgo.map(|(a, b)| (a, b, xqf_slice)), None);
                    }
                }
                #[cfg(not(target_feature = "avx2"))]
                for r in r_start..r_end {
                    let (t, rr) = if r < ff { (&ge, r) } else { (&ue, r - ff) };
                    let o = unsafe { std::slice::from_raw_parts_mut(tp.0.add(2 * ff * at + r * gl), gl) };
                    row_group(&t.data[rr * rbg..(rr + 1) * rbg], gtoks, xq, o, t.scale, dg, dg4, dg8, dgo.map(|(a, b)| (a, b, xqf_slice)), None);
                }
                }

                if left[gi].fetch_sub(1, AcqRel) == 1 {
                    let b = unsafe { std::slice::from_raw_parts(tp.0.add(2 * ff * at), 2 * ff * gl) };
                    if down_q8o {
                        for j in 0..gl {
                            let dst_act = unsafe { std::slice::from_raw_parts_mut(aq8o.0.add((at + j) * q8o_blocks), q8o_blocks) };
                            for (bi, dst) in dst_act.iter_mut().enumerate() {
                                let i0 = bi * 32;
                                let mut values = [0.0f32; 32];
                                for ii in 0..32 {
                                    let row_i = i0 + ii;
                                    values[ii] = ops::silu(b[row_i * gl + j]) * b[(ff + row_i) * gl + j];
                                }
                                *dst = q8o::quantize_q8o_block(&values);
                            }
                        }
                    } else {
                        for j in 0..gl {
                            let dst_act = unsafe { std::slice::from_raw_parts_mut(aq.0.add((at + j) * act_blocks), act_blocks) };
                            for (bi, dst) in dst_act.iter_mut().enumerate() {
                                let i0 = bi * 256;
                                let len = (ff - i0).min(256);
                                let mut values = [0.0f32; 256];
                                for ii in 0..len {
                                    let row_i = i0 + ii;
                                    values[ii] = ops::silu(b[row_i * gl + j]) * b[(ff + row_i) * gl + j];
                                }
                                *dst = quantize_q8k_block(&values[..len]);
                            }
                        }
                    }
                    down_chunks[gi].store(da, Release);
                }
            }
            let mut cursor = 0;
            while let Some((gi, ch)) = claim_down(&down_chunks[part.clone()], &mut cursor, da) {
                let gi = part.start + gi;
                let (e, at, gl) = (g_exp[gi], g_start[gi], g_len[gi]);
                let de = down.expert(e, n);
                let r_start = ch * ch_dn;
                let r_end = ((ch + 1) * ch_dn).min(ne);

                if down_q8o {
                    let act = unsafe { std::slice::from_raw_parts(aq8o.0.add(at * q8o_blocks), gl * q8o_blocks) };
                    for r in r_start..r_end {
                        let row = &de.data[r * rbd..(r + 1) * rbd];
                        let dst = unsafe { std::slice::from_raw_parts_mut(dp.0.add(ne * at + r * gl), gl) };
                        q8o::row_group_q8o_with_mode(de.ty, row, dst, de.scale, true, |j| &act[j * q8o_blocks..(j + 1) * q8o_blocks]);
                    }
                } else {
                    let act = unsafe { std::slice::from_raw_parts(aq.0.add(at * act_blocks), gl * act_blocks) };

                #[cfg(target_feature = "avx2")]
                if gl <= 4 && (gl != 1 || vnni_dn_span.is_none()) && let Some((d2r, d2, d3, d4)) = q4k_down {
                    if gl == 1 {
                        let x0 = &act[..act_blocks];
                        let mut r = r_start;
                        while r + 2 <= r_end {
                            let off0 = r * rbd;
                            let off1 = off0 + rbd;
                            let [v0, v1] = d2r(&de.data[off0..off0 + rbd], &de.data[off1..off1 + rbd], x0);
                            unsafe {
                                *dp.0.add(ne * at + r) = v0 * de.scale;
                                *dp.0.add(ne * at + r + 1) = v1 * de.scale;
                            }
                            r += 2;
                        }
                        if r < r_end {
                            unsafe { *dp.0.add(ne * at + r) = dd(&de.data[r * rbd..(r + 1) * rbd], x0) * de.scale; }
                        }
                    } else if gl == 2 {
                        let x2 = [&act[..act_blocks], &act[act_blocks..2 * act_blocks]];
                        for r in r_start..r_end {
                            let v = d2(&de.data[r * rbd..(r + 1) * rbd], x2);
                            unsafe {
                                let o = dp.0.add(ne * at + r * 2);
                                *o = v[0] * de.scale;
                                *o.add(1) = v[1] * de.scale;
                            }
                        }
                    } else if gl == 3 {
                        let x3 = [&act[..act_blocks], &act[act_blocks..2 * act_blocks], &act[2 * act_blocks..3 * act_blocks]];
                        for r in r_start..r_end {
                            let v = d3(&de.data[r * rbd..(r + 1) * rbd], x3);
                            unsafe {
                                let o = dp.0.add(ne * at + r * 3);
                                *o = v[0] * de.scale;
                                *o.add(1) = v[1] * de.scale;
                                *o.add(2) = v[2] * de.scale;
                            }
                        }
                    } else {
                        let x4 = [
                            &act[..act_blocks],
                            &act[act_blocks..2 * act_blocks],
                            &act[2 * act_blocks..3 * act_blocks],
                            &act[3 * act_blocks..4 * act_blocks],
                        ];
                        for r in r_start..r_end {
                            let v = d4(&de.data[r * rbd..(r + 1) * rbd], x4);
                            unsafe {
                                let o = dp.0.add(ne * at + r * 4);
                                for j in 0..4 { *o.add(j) = v[j] * de.scale; }
                            }
                        }
                    }
                } else if gl == 1 && vnni_dn_span.is_some() {
                    let span = vnni_dn_span.unwrap();
                    let x0 = &act[..act_blocks];
                    let lim = r_end - r_start;
                    let dst = unsafe { std::slice::from_raw_parts_mut(dp.0.add(ne * at + r_start), lim) };
                    span(&de.data[r_start * rbd..r_end * rbd], rbd, x0, de.scale, dst);
                } else {
                    iq3::ahead_first(de.data, r_start * rbd, (r_end - r_start) * rbd, pf);
                    for r in r_start..r_end {
                        let o = unsafe { std::slice::from_raw_parts_mut(dp.0.add(ne * at + r * gl), gl) };
                        iq3::ahead(de.data, r * rbd, rbd, pf);
                        if let Some(d23) = dd23 { iq3::row_group(&de.data[r * rbd..(r + 1) * rbd], |j| &act[j * act_blocks..(j + 1) * act_blocks], o, de.scale, dd, d23, dd4); continue; }
                        row_group_with(&de.data[r * rbd..(r + 1) * rbd], gl, |j| &act[j * act_blocks..(j + 1) * act_blocks], o, de.scale, dd, dd4, dd8, None, dd16);
                    }
                }
                #[cfg(not(target_feature = "avx2"))]
                for r in r_start..r_end {
                    let o = unsafe { std::slice::from_raw_parts_mut(dp.0.add(ne * at + r * gl), gl) };
                    row_group_with(&de.data[r * rbd..(r + 1) * rbd], gl, |j| &act[j * act_blocks..(j + 1) * act_blocks], o, de.scale, dd, dd4, dd8, None, dd16);
                }
                }
            }
            }
        });
    }

    /// Runs fused multi-token verify for layer `il`.
    ///
    /// Args:
    ///     m: Loaded model.
    ///     il: Layer index.
    ///     hs: Hidden states, one per token.
    ///     sels: Routed experts per token.
    ///
    /// Returns:
    ///     Flat `[hs.len() * n_embd]` weighted sums, or `None` when the fused
    ///     path does not apply (the caller falls back to [`experts_multi`]).
    pub fn run(&mut self, m: &Model, il: usize, hs: &[Vec<f32>], sels: &[Vec<(usize, f32)>]) -> Option<&[f32]> {
        let ne = m.cfg.n_embd;
        if hs.is_empty() || !fused_experts_supported(m, il) || !m.loras.is_empty()
            || std::env::var_os("STRATA_PAIR_ROWS").is_some() || m.w.g.moe.no_fused {
            return None;
        }
        self.ys.resize(hs.len() * ne, 0.0);
        self.ys.fill(0.0);
        let mut pairs = std::mem::take(&mut self.pairs);
        pairs.clear();
        for (t, s) in sels.iter().enumerate() {
            for &(e, w) in s { pairs.push((t, e, w)); }
        }
        let k = pairs.len();
        if k == 0 {
            self.pairs = pairs;
            return Some(&self.ys[..hs.len() * ne]);
        }
        self.run_fused_pairs(m, il, hs, &pairs);
        // Fused scatter + weighted accumulation directly into `self.ys` in exact `pairs` order (bit-exact with `experts_multi`).
        for (&(t_idx, _, w), &(at, gl, j)) in pairs.iter().zip(&self.loc[..k]) {
            let dst = &mut self.ys[t_idx * ne..(t_idx + 1) * ne];
            let src = &self.down_out[ne * at..ne * (at + gl)];
            if gl == 1 {
                for (yy, &oo) in dst.iter_mut().zip(src.iter()) { *yy += w * oo; }
            } else {
                for (r, yy) in dst.iter_mut().enumerate() { *yy += w * src[r * gl + j]; }
            }
        }
        self.pairs = pairs;
        Some(&self.ys[..hs.len() * ne])
    }
}

/// `experts` for several tokens of one layer (a verify batch): ys[t] = `experts(m, il, &hs[t], &sels[t])`, bit for bit.
/// All tokens share the two parallel passes of `experts` (gate and up, then down), so a batch costs no more passes
/// than one token: a pass per expert costs more in thread wake-ups than the experts two tokens share save.
pub fn experts_multi(m: &Model, il: usize, hs: &[Vec<f32>], sels: &[Vec<(usize, f32)>]) -> Vec<Vec<f32>> {
    let c = &m.cfg;
    let mut ys = vec![vec![0f32; c.n_embd]; hs.len()];
    // (token, expert, weight) of every routed expert, in token and router order.
    let pairs: Vec<(usize, usize, f32)> = sels.iter().enumerate().flat_map(|(t, s)| s.iter().map(move |&(e, w)| (t, e, w))).collect();
    let o = expert_rows(m, il, hs, &pairs);
    for (oj, &(t, _, w)) in o.chunks_exact(c.n_embd).zip(&pairs) {
        for (yy, oo) in ys[t].iter_mut().zip(oj.iter()) { *yy += w * oo; }
    }
    ys
}

/// The output of each (token, expert, _) pair of layer `il`, unweighted, as rows of n_embd in pair order: the experts
/// of every pair in the two parallel passes of `experts_multi`.
pub fn expert_rows(m: &Model, il: usize, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)]) -> Vec<f32> {
    if let Some(o) = expert_rows_fused(m, il, hs, pairs) { return o; }
    expert_rows_two_pass(m, il, hs, pairs)
}

pub fn expert_rows_two_pass(m: &Model, il: usize, hs: &[Vec<f32>], pairs: &[(usize, usize, f32)]) -> Vec<f32> {
    if m.cfg.arch == crate::mellum::config::ARCH {
        return pairs.par_iter().flat_map_iter(|&(t, e, _)| m.project_expert(il, e, &hs[t])).collect();
    }
    let c = &m.cfg;
    if pairs.is_empty() { return vec![]; }
    let t = |s: &str| m.w.layer(il, s).unwrap_or_else(|e| panic!("{e:#}"));
    let (gate, up, down) = (t("ffn_gate_exps.weight"), t("ffn_up_exps.weight"), t("ffn_down_exps.weight"));
    let (n, ff, k) = (c.n_expert, c.n_ff_exp, pairs.len());
    let gu: Vec<Tensor> = pairs.iter().flat_map(|&(_, e, _)| [gate.expert(e, n), up.expert(e, n)]).collect();
    // Gyro files: the routed experts read rotated inputs (`config::Hadamard`); the LoRA delta below reads `acts`.
    let rot = c.hadamard.as_ref();
    let hr: Option<Vec<Vec<f32>>> = rot.map(|r| hs.iter().map(|h| r.rotated(h)).collect());
    let hs = hr.as_deref().unwrap_or(hs);
    // The pairs of one expert share its weight rows, including formats with only a decoder.
    if gate.ty == up.ty && std::env::var_os("STRATA_PAIR_ROWS").is_none() {
        let mut order: Vec<usize> = (0..k).collect();
        order.sort_by_key(|&p| pairs[p].1);
        let groups: Vec<&[usize]> = order.chunk_by(|&a, &b| pairs[a].1 == pairs[b].1).collect();
        let toks: Vec<Vec<usize>> = groups.iter().map(|g| g.iter().map(|&p| pairs[p].0).collect()).collect();
        let gu: Vec<(Tensor, &[usize])> = groups.iter().zip(&toks).flat_map(|(g, t)| { let e = pairs[g[0]].1; [(gate.expert(e, n), t.as_slice()), (up.expert(e, n), t.as_slice())] }).collect();
        // Pair p is input j of group g: (group start in units of rows, group size, j).
        let mut loc = vec![(0, 0, 0); k];
        let mut at = 0;
        for g in &groups {
            for (j, &p) in g.iter().enumerate() { loc[p] = (at, g.len(), j); }
            at += g.len();
        }
        let mut tmp = vec![0f32; 2 * k * ff];
        group_rows(&gu, hs, &mut tmp, m.kquant_policy());
        // tmp: per group, gate then up, ff rows each of the group's inputs.
        let acts: Vec<Vec<f32>> = loc.par_iter().map(|&(at, gl, j)| {
            let (g, u) = (&tmp[2 * ff * at..], &tmp[2 * ff * at + ff * gl..]);
            (0..ff).map(|i| ops::silu(g[i * gl + j]) * u[i * gl + j]).collect()
        }).collect();
        let racts: Option<Vec<Vec<f32>>> = rot.map(|r| acts.iter().map(|a| r.rotated(a)).collect());
        let ds: Vec<(Tensor, &[usize])> = groups.iter().map(|g| (down.expert(pairs[g[0]].1, n), *g)).collect();
        let ne = c.n_embd;
        let mut tmp = vec![0f32; k * ne];
        group_rows(&ds, racts.as_ref().unwrap_or(&acts), &mut tmp, m.kquant_policy());
        let mut o = vec![0f32; k * ne];
        o.par_chunks_mut(ne).zip(&loc).for_each(|(o, &(at, gl, j))| {
            for (r, v) in o.iter_mut().enumerate() { *v = tmp[ne * at + r * gl + j]; }
        });
        for (j, (oj, &(_, e, _))) in o.chunks_exact_mut(ne).zip(pairs).enumerate() {
            m.lora_delta(&format!("blk.{il}.ffn_down_exps.weight"), &acts[j], oj, Some(e));
        }
        return o;
    }
    let xs: Vec<&[f32]> = pairs.iter().map(|&(t, ..)| hs[t].as_slice()).collect();
    let mut a = vec![0f32; 2 * k * ff];
    if gate.ty == up.ty {
        batch_rows(&gu, &xs, &mut a, m.kquant_policy());
    } else {
        for (i, t) in gu.iter().enumerate() { matvec(t, xs[i / 2], &mut a[i * ff..(i + 1) * ff]); }
    }
    let acts: Vec<Vec<f32>> = a.chunks_exact(2 * ff).map(|g| (0..ff).map(|i| ops::silu(g[i]) * g[ff + i]).collect()).collect();
    let racts: Option<Vec<Vec<f32>>> = rot.map(|r| acts.iter().map(|a| r.rotated(a)).collect());
    let ds: Vec<Tensor> = pairs.iter().map(|&(_, e, _)| down.expert(e, n)).collect();
    let mut o = vec![0f32; k * c.n_embd];
    batch_rows(&ds, &racts.as_ref().unwrap_or(&acts).iter().map(|v| v.as_slice()).collect::<Vec<_>>(), &mut o, m.kquant_policy());
    for (j, (oj, &(_, e, _))) in o.chunks_exact_mut(c.n_embd).zip(pairs).enumerate() {
        m.lora_delta(&format!("blk.{il}.ffn_down_exps.weight"), &acts[j], oj, Some(e));
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The SSSE3 shared path gives the plain shared path's bits (`affine_dot1` / `affine_kernel`, what a build without
    /// AVX2 runs by default), for one and four activations, on random blocks and on blocks of the extreme codes.
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    #[test]
    fn shared_ssse3_matches_shared_path() {
        type One = fn(&[u8], &[Q8K]) -> f32;
        type Four = fn(&[u8], [&[Q8K]; 4]) -> [f32; 4];
        let cases: [(GgmlType, One, Four); 20] = [
            (GgmlType::Q4K, shared_ssse3::dot_q4k, shared_ssse3::dot4_q4k),
            (GgmlType::IQ2XXS, shared_ssse3::dot_iq2xxs, shared_ssse3::dot4_iq2xxs),
            (GgmlType::Q8_0, shared_ssse3::dot_q8_0, shared_ssse3::dot4_q8_0),
            (GgmlType::IQ1S, shared_ssse3::dot_iq1s, shared_ssse3::dot4_iq1s),
            (GgmlType::IQ1M, shared_ssse3::dot_iq1m, shared_ssse3::dot4_iq1m),
            (GgmlType::Q5K, shared_ssse3::dot_q5k, shared_ssse3::dot4_q5k),
            (GgmlType::Q6K, shared_ssse3::dot_q6k, shared_ssse3::dot4_q6k),
            (GgmlType::IQ4NL, shared_ssse3::dot_iq4nl, shared_ssse3::dot4_iq4nl),
            (GgmlType::IQ4XS, shared_ssse3::dot_iq4xs, shared_ssse3::dot4_iq4xs),
            (GgmlType::Q4_0, shared_ssse3::dot_q4::<false, false>, shared_ssse3::dot4_q4::<false, false>),
            (GgmlType::Q4_1, shared_ssse3::dot_q4::<false, true>, shared_ssse3::dot4_q4::<false, true>),
            (GgmlType::Q5_0, shared_ssse3::dot_q4::<true, false>, shared_ssse3::dot4_q4::<true, false>),
            (GgmlType::Q5_1, shared_ssse3::dot_q4::<true, true>, shared_ssse3::dot4_q4::<true, true>),
            (GgmlType::Q2_0, shared_ssse3::dot_q2_0, shared_ssse3::dot4_q2_0),
            (GgmlType::IQ2XS, shared_ssse3::dot_iq2xs, shared_ssse3::dot4_iq2xs),
            (GgmlType::IQ2S, shared_ssse3::dot_iq2s, shared_ssse3::dot4_iq2s),
            (GgmlType::IQ3XXS, shared_ssse3::dot_iq3xxs, shared_ssse3::dot4_iq3xxs),
            (GgmlType::IQ3S, shared_ssse3::dot_iq3s, shared_ssse3::dot4_iq3s),
            (GgmlType::Q2K, shared_ssse3::dot_q2k, shared_ssse3::dot4_q2k),
            (GgmlType::Q3K, shared_ssse3::dot_q3k, shared_ssse3::dot4_q3k)];
        for (ty, one, four) in cases {
            let (plain, plain4) = (affine_dot1::<false>(ty).unwrap(), affine_kernel::<4, false>(ty).unwrap());
            for cols in [2304usize, 18432] {
                let rb = ty.row_bytes(cols as u64);
                let mut r = 0x2545_F491_4F6C_DD1Du64 ^ cols as u64;
                for rep in 0..10 {
                    let mut row: Vec<u8> = (0..rb).map(|_| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 }).collect();
                    for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                        if rep < 2 { b[2..].fill(if rep == 0 { 0xFF } else { 0 }); }
                        b[0..2].copy_from_slice(&[(i * 7) as u8, 0x2C + (i % 8) as u8 + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]);
                        // Q4_K's dmin: finite too, as in any file.
                        if matches!(ty, GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1) { b[2..4].copy_from_slice(&[(i * 13) as u8, 0x30 + (i % 4) as u8 + if (i + rep) % 2 == 0 { 0x80 } else { 0 }]); }
                        // Q2_K keeps d and dmin at 80 and 82, Q3_K its d at 108: finite ones.
                        if ty == GgmlType::Q2K { b[80..84].copy_from_slice(&[(i * 7) as u8, 0x2C, (i * 13) as u8, 0x30 + if (i + rep) % 2 == 0 { 0x80 } else { 0 }]); }
                        if ty == GgmlType::Q3K { b[108..110].copy_from_slice(&[(i * 7) as u8, 0x2C + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]); }
                        // Q6_K keeps its f16 d at 208, after the scales: a finite one too (random bits or the 0xFF fill
                        // make it NaN, and the two paths may then return different NaN payloads).
                        if ty == GgmlType::Q6K { b[208..210].copy_from_slice(&[(i * 7) as u8, 0x2C + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]); }
                        // IQ1_M keeps its f16 d in the top nibbles of its four scale words: a finite one.
                        if ty == GgmlType::IQ1M { b[55] = (b[55] & 0x0F) | if (i + rep) % 2 == 0 { 0xB0 } else { 0x30 }; }
                    }
                    let xq: Vec<_> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| {
                        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                        if (i + t) % 61 == 0 { if t % 2 == 0 { 40.0 } else { -40.0 } } else { (r % 2001) as f32 * 0.01 - 10.0 }
                    }).collect::<Vec<_>>())).collect();
                    let x4 = [&xq[0][..], &xq[1][..], &xq[2][..], &xq[3][..]];
                    let (got4, want4) = (four(&row, x4), plain4(&row, x4));
                    for (t, x) in xq.iter().enumerate() {
                        let want = plain(&row, x).to_bits();
                        assert_eq!(one(&row, x).to_bits(), want, "{ty:?} {cols} rep {rep}");
                        assert_eq!(got4[t].to_bits(), want4[t].to_bits(), "{ty:?} {cols} rep {rep} activation {t}");
                    }
                }
            }
        }
    }

    /// The SSSE3 IQ and Q2_0 kernels give the scalar kernels' bits, for one and for four activations, on random blocks (every
    /// grid index, sign pattern and scale) and on blocks of the extreme codes.
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    #[test]
    fn ssse3_iquants_match_scalar() {
        type One = fn(&[u8], &[Q8K]) -> f32;
        type Four = fn(&[u8], [&[Q8K]; 4]) -> [f32; 4];
        let cases: [(GgmlType, One, One, Four); 8] = [
            (GgmlType::IQ4NL, dot_iq4nl, ssse3::dot_iq4nl, ssse3::dot4_iq4nl),
            (GgmlType::IQ4XS, dot_iq4xs, ssse3::dot_iq4xs, ssse3::dot4_iq4xs),
            (GgmlType::IQ2XXS, dot_iq2xxs, ssse3::dot_iq2xxs, ssse3::dot4_iq2xxs),
            (GgmlType::IQ2XS, dot_iq2xs, ssse3::dot_iq2xs, ssse3::dot4_iq2xs),
            (GgmlType::IQ3XXS, dot_iq3xxs, ssse3::dot_iq3xxs, ssse3::dot4_iq3xxs),
            (GgmlType::IQ3S, dot_iq3s, ssse3::dot_iq3s, ssse3::dot4_iq3s),
            (GgmlType::IQ2S, dot_iq2s, ssse3::dot_iq2s, ssse3::dot4_iq2s),
            (GgmlType::Q2_0, dot_q2_0, ssse3::dot_q2_0, ssse3::dot4_q2_0)];
        for (ty, scalar, one, four) in cases {
            for cols in [2304usize, 18432] {
                let rb = ty.row_bytes(cols as u64);
                let mut r = 0x2545_F491_4F6C_DD1Du64 ^ cols as u64;
                for rep in 0..10 {
                    let mut row: Vec<u8> = (0..rb).map(|_| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 }).collect();
                    for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                        // rep 0: every other byte 0xFF (top codes, scales and signs); rep 1: all zero codes.
                        if rep < 2 { b[2..].fill(if rep == 0 { 0xFF } else { 0 }); }
                        b[0..2].copy_from_slice(&[(i * 7) as u8, 0x2C + (i % 8) as u8 + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]);
                    }
                    let xq: Vec<_> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| {
                        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                        if (i + t) % 61 == 0 { if t % 2 == 0 { 40.0 } else { -40.0 } } else { (r % 2001) as f32 * 0.01 - 10.0 }
                    }).collect::<Vec<_>>())).collect();
                    let got4 = four(&row, [&xq[0], &xq[1], &xq[2], &xq[3]]);
                    for (t, x) in xq.iter().enumerate() {
                        let want = scalar(&row, x).to_bits();
                        assert_eq!(one(&row, x).to_bits(), want, "{ty:?} {cols} rep {rep}");
                        assert_eq!(got4[t].to_bits(), want, "{ty:?} {cols} rep {rep} activation {t}");
                    }
                }
            }
        }
    }

    /// The SSSE3 K-quant kernels give the scalar kernels' bits, for one and for four activations (9 and 72 blocks).
    #[cfg(all(target_arch = "x86_64", target_feature = "ssse3"))]
    #[test]
    fn ssse3_k_quants_match_scalar() {
        let cases: [(GgmlType, &[usize], fn(&[u8], &[Q8K]) -> f32, fn(&[u8], &[Q8K]) -> f32, fn(&[u8], [&[Q8K]; 4]) -> [f32; 4]); 3] = [
            (GgmlType::Q4K, &[0, 2], dot_q4k, ssse3::dot_q4k, ssse3::dot4_q4k),
            (GgmlType::Q5K, &[0, 2], dot_q5k, ssse3::dot_q5k, ssse3::dot4_q5k),
            (GgmlType::Q6K, &[208], dot_q6k, ssse3::dot_q6k, ssse3::dot4_q6k)];
        for (ty, scales, scalar, one, four) in cases {
            for cols in [2304usize, 18432] {
                let rb = ty.row_bytes(cols as u64);
                let mut r = 0x9E37_79B9_7F4A_7C15u64 ^ cols as u64;
                for rep in 0..8 {
                    let mut row: Vec<u8> = (0..rb).map(|_| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 }).collect();
                    // Every byte random except the f16 scales: in range, of both signs.
                    for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                        for &o in scales { b[o..o + 2].copy_from_slice(&[(i * 7) as u8, 0x2C + (i % 8) as u8 + if (i + rep) % 3 == 0 { 0x80 } else { 0 }]); }
                    }
                    let xq: Vec<_> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| {
                        r ^= r << 13; r ^= r >> 7; r ^= r << 17;
                        // Extremes too: -127 and 127 after quantizing.
                        if (i + t) % 61 == 0 { if t % 2 == 0 { 40.0 } else { -40.0 } } else { (r % 2001) as f32 * 0.01 - 10.0 }
                    }).collect::<Vec<_>>())).collect();
                    let got4 = four(&row, [&xq[0], &xq[1], &xq[2], &xq[3]]);
                    for (t, x) in xq.iter().enumerate() {
                        let want = scalar(&row, x).to_bits();
                        assert_eq!(one(&row, x).to_bits(), want, "{ty:?} {cols} rep {rep}");
                        assert_eq!(got4[t].to_bits(), want, "{ty:?} {cols} rep {rep} activation {t}");
                    }
                }
            }
        }
    }

    /// A 4-activation kernel must give the bits of the single kernel (72 blocks, and 9: an odd count).
    #[test]
    fn dot4_matches_four_dots() {
        for ty in [GgmlType::PTQ1_0, GgmlType::PTQ1R, GgmlType::TQ2_0, GgmlType::Q8_0, GgmlType::IQ4NL, GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q4K, GgmlType::Q2K, GgmlType::Q3K, GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ3S, GgmlType::IQ1S, GgmlType::IQ1M, GgmlType::Q2_0, GgmlType::IQ4XS] {
            let (Some(dot), Some(dot4)) = (int_dot(ty), int_dot4(ty)) else { continue };
            // Offsets of the f16 scales after the first one.
            let more: &[usize] = match ty { GgmlType::PTQ1_0 => &[26], GgmlType::PTQ1R => &[32], GgmlType::TQ2_0 => &[64], GgmlType::Q2K => &[80, 82], GgmlType::Q3K => &[108], GgmlType::Q4K | GgmlType::Q5K => &[2], _ => &[] };
            for cols in [2304usize, 288, 640, 2560].into_iter().filter(|c| c % ty.block_elems() == 0) {
                let rb = ty.row_bytes(cols as u64);
                let mut row: Vec<u8> = (0..rb).map(|i| (i * 37 % 251) as u8).collect();
                // A valid f16 scale in each block (1.0, 1.5, ...).
                for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                    for &o in [0].iter().chain(more) { b[o..o + 2].copy_from_slice(&[0, 0x3C + (i % 4) as u8]); }
                    // IQ1_M keeps its f16 scale in the top nibbles of bytes 49, 51, 53, 55: 0x3C00 = 1.0.
                    if ty == GgmlType::IQ1M { b[49] &= 0x0F; b[51] &= 0x0F; b[53] = b[53] & 0x0F | 0xC0; b[55] = b[55] & 0x0F | 0x30; }
                }
                let xq: Vec<_> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| ((i * 13 + t * 29) % 97) as f32 * 0.37 - 17.0).collect::<Vec<_>>())).collect();
                let got = dot4(&row, [&xq[0], &xq[1], &xq[2], &xq[3]]);
                for (g, x) in got.iter().zip(&xq) { assert_eq!(g.to_bits(), dot(&row, x).to_bits(), "{ty:?}, {cols} values"); }
            }
        }
    }

    /// Checks that 8-row prefill tiles match the scalar, `int_dot`, and `int_dot4` bits.
    ///
    /// Runs AVX2 maddubs, AVX-512VL VNNI when present, and base AVX-VNNI
    /// (`avx2::vnni_x8`) when `has_avx_vnni` is true. Covers 6 activations
    /// (one group of 4 and two singles) and 16 rows, so a chunked prefill
    /// matches token-by-token decode.
    #[test]
    fn x8_tiles_match_dots() {
        let (cols, rows, n) = (2304usize, 16usize, 6usize);
        // Type, block bytes, offset of the f16 scale(s) to keep in range, scalar dot.
        let cases: [(GgmlType, usize, usize, fn(&[u8], &[Q8K]) -> f32); 5] = [
            (GgmlType::Q4K, 144, 0, dot_q4k), (GgmlType::Q6K, 210, 208, dot_q6k),
            (GgmlType::Q3K, 110, 108, dot_q3k), (GgmlType::Q2K, 84, 80, dot_q2k), (GgmlType::Q8_0, 34, 0, dot_q8_0)];
        let xq: Vec<_> = (0..n).map(|t| quantize_q8k(&(0..cols).map(|i| ((i * 13 + t * 29) % 97) as f32 * 0.37 - 17.0).collect::<Vec<_>>())).collect();
        for (ty, bb, at, scalar) in cases {
            let rb = ty.row_bytes(cols as u64);
            let mut w: Vec<u8> = (0..rows * rb).map(|i| (i * 37 % 251) as u8).collect();
            for (i, b) in w.chunks_exact_mut(bb).enumerate() {
                let f = [0, 0x2C + (i % 4) as u8, 0x66, 0x2E + (i % 3) as u8];
                let k = 4.min(bb - at);
                b[at..at + k].copy_from_slice(&f[..k]);
            }
            let (dot, dot4) = (int_dot(ty).unwrap(), int_dot4(ty).unwrap());
            #[allow(unused_mut)]
            let mut runs: Vec<(&str, Vec<f32>)> = vec![];
            #[cfg(target_feature = "avx2")]
            {
                let mut o = vec![0f32; rows * n];
                assert!(avx2::rows_x8::<0>(ty, &w, rb, &xq, 0.5, &mut o));
                runs.push(("maddubs", o));
                if avx2::has_avx512_vl() {
                    let mut o = vec![0f32; rows * n];
                    assert!(avx2::vl::rows_x8(ty, &w, rb, &xq, 0.5, &mut o));
                    runs.push(("vnni", o));
                }
                if avx_vnni::has_avx_vnni() {
                    let mut o = vec![0f32; rows * n];
                    assert!(avx2::vnni_x8::rows_x8(ty, &w, rb, &xq, 0.5, &mut o));
                    runs.push(("avxvnni", o));
                }
            }
            for (k, o) in &runs {
                for r in 0..rows {
                    let row = &w[r * rb..(r + 1) * rb];
                    let v4 = dot4(row, [&xq[0], &xq[1], &xq[2], &xq[3]]);
                    for t in 0..4 { assert_eq!(o[r * n + t].to_bits(), (v4[t] * 0.5).to_bits(), "{} {k}: int_dot4, row {r} token {t}", ty.name()); }
                    for t in 0..n {
                        let (got, want) = (o[r * n + t], scalar(row, &xq[t]) * 0.5);
                        assert_eq!(got.to_bits(), want.to_bits(), "{} {k}: scalar, row {r} token {t}", ty.name());
                        let id = dot(row, &xq[t]) * 0.5;
                        assert_eq!(got.to_bits(), id.to_bits(), "{} {k}: int_dot, row {r} token {t}", ty.name());
                    }
                }
            }
        }
    }

    /// `group_rows` gives the bits of separate dots, with groups of 1, 5 and 2 inputs.
    #[test]
    fn group_rows_match_single_dots() {
        let (cols, rows) = (512, 37);
        let xs: Vec<Vec<f32>> = (0..4).map(|t| (0..cols).map(|i| ((i * 13 + t * 29) % 97) as f32 * 0.37 - 17.0).collect()).collect();
        let xq: Vec<_> = xs.iter().map(|x| quantize_q8k(x)).collect();
        let groups: [&[usize]; 5] = [&[2], &[0, 1, 3, 2, 0], &[3, 1], &[1, 2, 3], &[0, 1, 2, 3, 0, 1, 2]];
        for ty in [GgmlType::F16, GgmlType::Q8_0, GgmlType::IQ4NL, GgmlType::Q2_0,
            GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ3S, GgmlType::IQ4XS] {
            let rb = ty.row_bytes(cols as u64);
            let bb = ty.block_bytes();
            let data: Vec<Vec<u8>> = (0..groups.len()).map(|m| {
                let mut v: Vec<u8> = (0..rows * rb).map(|i| ((i * 37 + m * 11) % 251) as u8).collect();
                for (i, b) in v.chunks_exact_mut(bb).enumerate() { b[..2].copy_from_slice(&[0, 0x3C + (i % 4) as u8]); }
                v
            }).collect();
            let mats: Vec<(Tensor, &[usize])> = data.iter().zip(groups).map(|(d, g)| (Tensor { ty, cols, rows, data: d, scale: 0.5 }, g)).collect();
            let mut got = vec![0f32; rows * groups.iter().map(|g| g.len()).sum::<usize>()];
            group_rows(&mats, &xs, &mut got, kquant_fma::default_policy());
            let (dot, mut at) = (int_dot(ty), 0);
            let mut row = vec![0.0; cols];
            for (t, g) in &mats {
                for r in 0..rows {
                    for &x in g.iter() {
                        let want = if let Some(dot) = dot {
                            dot(&t.data[r * rb..(r + 1) * rb], &xq[x]) * t.scale
                        } else {
                            t.row(r, &mut row);
                            row.iter().zip(&xs[x]).map(|(a, b)| a * b).sum()
                        };
                        assert_eq!(got[at].to_bits(), want.to_bits(), "{ty:?} row {r}");
                        at += 1;
                    }
                }
            }
        }
    }

    /// Batch boundaries can cross matrices; both Q2_0 and the f32 fallback must use the right input row.
    #[test]
    fn batch_rows_match_individual_matvecs() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let (cols, rows, count) = (640, 257, 3);
        let inputs: Vec<Vec<f32>> = (0..count).map(|m| (0..cols).map(|i| ((i * 13 + m * 7) % 101) as f32 / 50.0 - 1.0).collect()).collect();
        for ty in [GgmlType::Q2_0, GgmlType::F32] {
            let rb = ty.row_bytes(cols as u64);
            let data: Vec<Vec<u8>> = (0..count).map(|m| {
                let mut v = vec![0u8; rows * rb];
                if ty == GgmlType::Q2_0 {
                    for (i, b) in v.chunks_exact_mut(18).enumerate() {
                        b[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                        for (j, q) in b[2..].iter_mut().enumerate() { *q = ((i * 17 + j * 11 + m) % 256) as u8; }
                    }
                } else {
                    for (i, b) in v.chunks_exact_mut(4).enumerate() { b.copy_from_slice(&(((i + m * 3) % 113) as f32 / 57.0 - 1.0).to_le_bytes()); }
                }
                v
            }).collect();
            let mats: Vec<Tensor> = data.iter().map(|d| Tensor { ty, cols, rows, data: d, scale: 1.0 }).collect();
            let xs: Vec<&[f32]> = inputs.iter().map(Vec::as_slice).collect();
            let mut got = vec![0.0; rows * count];
            pool.install(|| batch_rows(&mats, &xs, &mut got, kquant_fma::default_policy()));
            for (i, t) in mats.iter().enumerate() {
                let xq = quantize_q8k(xs[i]);
                let dot = int_dot(ty);
                let mut decoded = vec![0.0; cols];
                for r in 0..rows {
                    let want = if let Some(d) = dot { d(&t.data[r * rb..(r + 1) * rb], &xq) }
                        else { t.row(r, &mut decoded); decoded.iter().zip(xs[i]).map(|(a, b)| a * b).sum() };
                    assert_eq!(got[i * rows + r], want, "{} matrix {i} row {r}", ty.name());
                }
            }
        }
    }

    /// Single-thread speed of the trellis kernels: `cargo test --release --lib tq_dot_speed -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn tq_dot_speed() {
        let mut r = 0x9E3779B97F4A7C15u64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        let (n, rows) = (2048, 512);
        let x: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
        for ty in [GgmlType::TQ2T, GgmlType::TQK6, GgmlType::TQK7] {
            let rb = n / 128 * ty.block_bytes();
            let mut m: Vec<u8> = (0..rows * rb).map(|_| rnd()).collect();
            for b in m.chunks_exact_mut(ty.block_bytes()) { b[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
            let dot = float_dot(ty).unwrap();
            let t = std::time::Instant::now();
            let mut s = 0f32;
            for _ in 0..20 { for row in m.chunks_exact(rb) { s += dot(row, &x); } }
            println!("{}: {:.1} ns a block ({s})", ty.name(), t.elapsed().as_nanos() as f64 / (20 * rows * n / 128) as f64);
            #[cfg(target_feature = "avx2")]
            {
                let dot = match ty { GgmlType::TQ2T => avx2::dot_tq_i::<34>, GgmlType::TQK6 => avx2::dot_tq_i::<26>, _ => avx2::dot_tq_i::<30> };
                let xq = quantize_q8k(&x);
                let t = std::time::Instant::now();
                let mut s = 0f32;
                for _ in 0..20 { for row in m.chunks_exact(rb) { s += dot(row, &xq); } }
                println!("{} int: {:.1} ns a block ({s})", ty.name(), t.elapsed().as_nanos() as f64 / (20 * rows * n / 128) as f64);
                if ty != GgmlType::TQ2T && avx2::has_avx512_tq() {
                    // Interleaved, best of 15: the box is shared.
                    let k: [(&str, fn(&[u8], &[Q8K]) -> f32); 2] = if ty == GgmlType::TQK6 { [("avx2", avx2::dot_tq_i::<26>), ("avx512", avx2::dot_tq_v::<26>)] }
                        else { [("avx2", avx2::dot_tq_i::<30>), ("avx512", avx2::dot_tq_v::<30>)] };
                    let mut best = [f64::MAX; 2];
                    for _ in 0..15 { for (j, (_, dot)) in k.iter().enumerate() {
                        let t = std::time::Instant::now();
                        let mut s = 0f32;
                        for _ in 0..4 { for row in m.chunks_exact(rb) { s += dot(row, &xq); } }
                        std::hint::black_box(s);
                        best[j] = best[j].min(t.elapsed().as_nanos() as f64 / (4 * rows * n / 128) as f64);
                    } }
                    for (j, (name, _)) in k.iter().enumerate() { println!("{} int {name}: best {:.1} ns a block", ty.name(), best[j]); }
                }
            }
        }
    }

    /// The AVX-512 trellis kernel gives the bits of the AVX2 one (rows of 640 and 2560 values, random activations).
    #[cfg(target_feature = "avx2")]
    #[test]
    fn tq_avx512_matches_avx2() {
        if !avx2::has_avx512_tq() { return eprintln!("no AVX-512 VBMI/VNNI: skipped"); }
        let mut r = 0x9E3779B97F4A7C15u64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r };
        for n in [640, 2560] {
            let x: Vec<f32> = (0..n).map(|_| (rnd() % 20001) as f32 / 10000.0 - 1.0).collect();
            let xq = quantize_q8k(&x);
            for (ty, a, b) in [(GgmlType::TQK6, avx2::dot_tq_i::<26> as fn(&[u8], &[Q8K]) -> f32, avx2::dot_tq_v::<26> as fn(&[u8], &[Q8K]) -> f32), (GgmlType::TQK7, avx2::dot_tq_i::<30>, avx2::dot_tq_v::<30>)] {
                for _ in 0..200 {
                    let mut row: Vec<u8> = (0..n / 128 * ty.block_bytes()).map(|_| rnd() as u8).collect();
                    for blk in row.chunks_exact_mut(ty.block_bytes()) { blk[..2].copy_from_slice(&f16::from_f32(0.001 + (rnd() % 100) as f32 * 1e-4).to_le_bytes()); }
                    assert_eq!(a(&row, &xq).to_bits(), b(&row, &xq).to_bits(), "{} n {n}", ty.name());
                }
            }
        }
    }

    /// The trellis kernels equal the f32 dequantized dot on random blocks.
    #[test]
    fn tq_dots_match_dequant() {
        let mut r = 0x9E3779B97F4A7C15u64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        let x: Vec<f32> = (0..640).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
        for ty in [GgmlType::TQ2T, GgmlType::TQK6, GgmlType::TQK7] {
            let mut row: Vec<u8> = (0..5 * ty.block_bytes()).map(|_| rnd()).collect();
            for b in row.chunks_exact_mut(ty.block_bytes()) { b[..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
            let mut w = vec![0f32; 640];
            crate::quant::dequant_row(ty, &row, &mut w);
            let want: f64 = w.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum();
            let got = float_dot(ty).unwrap()(&row, &x);
            assert!(((got as f64 - want) / want.abs().max(1e-3)).abs() < 1e-5, "{}: {got} vs {want}", ty.name());
            #[cfg(target_feature = "avx2")]
            {
                let dot = match ty { GgmlType::TQ2T => avx2::dot_tq_i::<34>, GgmlType::TQK6 => avx2::dot_tq_i::<26>, _ => avx2::dot_tq_i::<30> };
                let mut xp = x.clone();
                xp.resize(768, 0.0);
                let gi = dot(&row, &quantize_q8k(&xp)) as f64;
                let l1: f64 = w.iter().zip(&x).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum();
                assert!((gi - want).abs() < 1e-2 * l1, "{} int: {gi} vs {want}", ty.name());
            }
        }
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn mxfp4_extreme_activations_and_partial_q8k() {
        let mut row = [0u8; 17 * 17];
        for (i, b) in row.chunks_exact_mut(17).enumerate() {
            b[0] = if i < 2 { i as u8 } else { 120 + i as u8 };
            for j in 0..16 { b[1+j] = (16*i+j) as u8; }
        }
        let mut x = quantize_q8k(&[1.0; 544]);
        for y in &mut x {
            for (i, q) in y.qs.iter_mut().enumerate() { *q = [-128, 127, 0, -1, 23][i % 5]; }
        }
        let reference = affine_dot1::<false>(GgmlType::MXFP4).unwrap();
        for n in 1..=17 {
            let r = &row[..17*n];
            assert_eq!(avx2::dotn_mxfp4(r, [x.as_slice(); 4]), [reference(r, &x); 4]);
        }
    }

    #[test]
    fn shared_integer_layouts_match_dequant_and_batch() {
        let types = [
            GgmlType::Q1_0, GgmlType::Q2_0, GgmlType::PQ2_0, GgmlType::Q2K, GgmlType::Q3K,
            GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q4K, GgmlType::Q5_0, GgmlType::Q5_1,
            GgmlType::Q5K, GgmlType::Q6K, GgmlType::Q8_0, GgmlType::Q8_1, GgmlType::Q8K, GgmlType::MXFP4,
            GgmlType::IQ1S, GgmlType::IQ1M, GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S,
            GgmlType::IQ3XXS, GgmlType::IQ3S, GgmlType::IQ4NL, GgmlType::IQ4XS,
            GgmlType::NVFP4, GgmlType::PTQ1_0, GgmlType::TQ1_0, GgmlType::TQ2_0,
        ];
        for ty in types {
            let cols = 512 + ty.block_elems();
            let mut row: Vec<u8> = (0..ty.row_bytes(cols as u64)).map(|i| (47 * i + 19) as u8).collect();
            for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                let set = |b: &mut [u8], at, value| b[at..at + 2].copy_from_slice(&f16::from_f32(value).to_le_bytes());
                let d = if i % 2 == 0 { 0.03125 } else { -0.0234375 };
                match ty {
                    GgmlType::IQ1M => {
                        let bits = f16::from_f32(d).to_bits();
                        for j in 0..4 {
                            let at = 49 + 2 * j;
                            b[at] = b[at] & 15 | ((bits >> (j * 4)) as u8 & 15) << 4;
                        }
                    }
                    GgmlType::Q2K => { set(b, 80, d); set(b, 82, 0.015625); }
                    GgmlType::Q3K => set(b, 108, d),
                    GgmlType::Q6K => set(b, 208, d),
                    GgmlType::PTQ1_0 => set(b, 26, d),
                    GgmlType::TQ1_0 => set(b, 52, d),
                    GgmlType::TQ2_0 => set(b, 64, d),
                    GgmlType::Q8K => b[..4].copy_from_slice(&d.to_le_bytes()),
                    GgmlType::MXFP4 => b[0] = 123,
                    GgmlType::NVFP4 => b[..4].copy_from_slice(&[0x38, 0x41, 0x28, 0x39]),
                    GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1 => {
                        set(b, 0, d);
                        set(b, 2, -0.015625);
                    }
                    _ => set(b, 0, d),
                }
            }
            let xs: [Vec<Q8K>; 4] = std::array::from_fn(|t| {
                let x: Vec<_> = (0..cols).map(|i| ((i * 13 + t * 23) % 121) as f32 - 60.0).collect();
                quantize_q8k(&x)
            });
            let mut weights = vec![0.0; cols];
            crate::quant::dequant_row(ty, &row, &mut weights);
            let scalar = affine_dot1::<false>(ty).unwrap();
            let simd = affine_dot1::<true>(ty).unwrap();
            let batch = affine_kernel::<4, true>(ty).unwrap()(&row, xs.each_ref().map(Vec::as_slice));
            for (i, x) in xs.iter().enumerate() {
                let mut expected = 0.0f64;
                let mut magnitude = 0.0f64;
                for (j, &w) in weights.iter().enumerate() {
                    let p = w as f64 * x[j / 256].d as f64 * x[j / 256].qs[j % 256] as f64;
                    expected += p;
                    magnitude += p.abs();
                }
                let got = simd(&row, x);
                assert_eq!(got.to_bits(), scalar(&row, x).to_bits(), "{ty:?}");
                assert_eq!(got.to_bits(), batch[i].to_bits(), "{ty:?}");
                assert!((got as f64 - expected).abs() <= 1e-6 * magnitude.max(1.0), "{ty:?}: {got} vs {expected}");
            }
        }
        assert!(affine_dot1::<false>(GgmlType::TQK7).is_none());
        assert!(affine_dot1::<false>(GgmlType::F16).is_none());
    }

    #[test]
    #[cfg(target_feature = "avx2")]
    fn q3k_vnni_matches_avx2_bits() {
        if !avx2::has_avx512_vl() { return; }
        let mut seed = 41u32;
        let mut byte = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for blocks in [1, 2, 8, 16] {
            for mask in [Some(0), Some(255), Some(0x55), None] {
                let mut w = vec![0; 110 * blocks];
                for b in w.chunks_exact_mut(110) {
                    b.iter_mut().for_each(|v| *v = byte());
                    if let Some(m) = mask { b[..32].fill(m); }
                    b[108..].copy_from_slice(&f16::from_f32(0.03125).to_le_bytes());
                }
                let x = (0..256 * blocks).map(|_| byte() as f32 - 84.).collect::<Vec<_>>();
                let q = quantize_q8k(&x);
                assert_eq!(avx2::z::dot_q3k(&w, &q).to_bits(), avx2::dot_q3k(&w, &q).to_bits());
            }
        }
    }

    /// Every integer kernel (scalar and, when built, AVX2) equals the f32 dequantized dot on random blocks.
    #[test]
    fn int_dots_match_dequant() {
        let mut r = 0x9E3779B97F4A7C15u64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        let x: Vec<f32> = (0..1024).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
        for ty in [GgmlType::PTQ1_0, GgmlType::PTQ1R, GgmlType::TQ2_0, GgmlType::Q2_0, GgmlType::TQ1_0, GgmlType::Q4_0, GgmlType::Q4_1, GgmlType::Q5_0, GgmlType::Q5_1, GgmlType::IQ2XS, GgmlType::IQ3XXS, GgmlType::IQ3S, GgmlType::IQ4XS, GgmlType::Q6K, GgmlType::Q2K, GgmlType::Q3K, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q8_0, GgmlType::IQ2XXS, GgmlType::IQ2S, GgmlType::IQ1S, GgmlType::IQ1M, GgmlType::IQ4NL, GgmlType::NVFP4] {
            // Q2_0 at 640 values exercises the zero-padded last Q8_K block.
            let n = match ty { GgmlType::PTQ1_0 | GgmlType::PTQ1R | GgmlType::Q2_0 => 640, GgmlType::IQ4NL => 672, GgmlType::NVFP4 => 704, _ => 1024 };
            let xq = quantize_q8k(&x[..n]);
            let mut row: Vec<u8> = (0..n / ty.block_elems() * ty.block_bytes()).map(|_| rnd()).collect();
            // Offsets of the f16 scales (d, and dmin where the type has one).
            let fs: &[usize] = match ty { GgmlType::PTQ1_0 => &[26], GgmlType::PTQ1R => &[32], GgmlType::TQ2_0 => &[64], GgmlType::TQ1_0 => &[52], GgmlType::Q6K => &[208], GgmlType::Q2K => &[80, 82], GgmlType::Q3K => &[108], GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q4_1 | GgmlType::Q5_1 => &[0, 2], GgmlType::IQ1M | GgmlType::NVFP4 => &[], _ => &[0] };
            for b in row.chunks_exact_mut(ty.block_bytes()) { for &o in fs { b[o..o + 2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); } }
            if ty == GgmlType::NVFP4 {
                for b in row.chunks_exact_mut(36) { for s in 0..4 { b[s] = 0x20 + (b[s] & 0x1F); } }
            }
            // IQ1_M keeps d in the top nibbles of its four scale words.
            if ty == GgmlType::IQ1M {
                let d = f16::from_f32(0.01).to_bits();
                for b in row.chunks_exact_mut(56) { for i in 0..4 { b[49 + 2 * i] = b[49 + 2 * i] & 0xF | ((d >> (4 * i)) as u8 & 0xF) << 4; } }
            }
            let mut w = vec![0f32; n];
            crate::quant::dequant_row(ty, &row, &mut w);
            let want: f64 = w.iter().enumerate().map(|(i, &v)| v as f64 * (xq[i / 256].d * xq[i / 256].qs[i % 256] as f32) as f64).sum();
            let scalar = match ty { GgmlType::PTQ1_0 | GgmlType::PTQ1R | GgmlType::TQ2_0 => affine_dot1::<false>(ty).unwrap(), GgmlType::TQ1_0 => dot_tq1_0, GgmlType::IQ2XS => dot_iq2xs, GgmlType::IQ3XXS => dot_iq3xxs, GgmlType::IQ3S => dot_iq3s, GgmlType::Q6K => dot_q6k, GgmlType::Q2K => dot_q2k, GgmlType::Q3K => dot_q3k, GgmlType::Q4K => dot_q4k, GgmlType::Q5K => dot_q5k, GgmlType::Q8_0 => dot_q8_0, GgmlType::IQ2XXS => dot_iq2xxs, GgmlType::IQ2S => dot_iq2s, GgmlType::IQ1S => dot_iq1s, GgmlType::IQ1M => dot_iq1m, GgmlType::Q2_0 => dot_q2_0, GgmlType::Q4_0 => dot_q4::<2>, GgmlType::Q4_1 => dot_q4::<3>, GgmlType::Q5_0 => dot_q4::<6>, GgmlType::Q5_1 => dot_q4::<7>, GgmlType::IQ4NL => dot_iq4nl, GgmlType::NVFP4 => dot_nvfp4, _ => dot_iq4xs };
            for got in [scalar(&row, &xq), int_dot(ty).unwrap()(&row, &xq)] {
                assert!(((got as f64 - want) / want.abs().max(1e-3)).abs() < 1e-5, "{}: {got} vs {want}", ty.name());
            }
        }
    }

    /// The shared-kernel mode is read once, so a later change of the environment does not reach the hot path.
    #[test]
    fn prefer_shared_int_is_read_once() {
        let first = prefer_shared_int();
        let flipped = if first { "0" } else { "1" };
        unsafe { std::env::set_var("STRATA_CPU_SHARED_INT", flipped); }
        let later = prefer_shared_int();
        unsafe { std::env::remove_var("STRATA_CPU_SHARED_INT"); }
        assert_eq!(first, later);
    }

    /// Q8_K activations stay in -127..=127 (the scale maps the largest magnitude to 127), which the kernels that negate
    /// an activation with `_mm256_sign_epi8` (PTQ1_0, IQ2/IQ3) rely on: -128 would not negate.
    #[test]
    fn q8k_never_holds_minus_128() {
        let mut r = 0x9E3779B97F4A7C15u64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; (r >> 40) as f32 / (1u64 << 24) as f32 - 0.5 };
        for amax in [1e-30f32, 1e-3, 1.0, 3.7, 1e30] {
            let mut x: Vec<f32> = (0..1024).map(|_| rnd() * 2.0 * amax).collect();
            x[7] = -amax;
            x[300] = amax;
            x[600] = -amax;
            for b in quantize_q8k(&x) { assert!(b.qs.iter().all(|&q| q >= -127), "amax {amax}"); }
        }
    }

    /// The PTQ1_0R tiles of the batched and single-token paths give the bits of `int_dot` per row and activation.
    #[test]
    fn ptq1r_tiles_match_dot() {
        let (rows, cols, n) = (45usize, 640usize, 7usize);
        let rb = GgmlType::PTQ1R.row_bytes(cols as u64);
        let mut data: Vec<u8> = (0..rows * rb).map(|i| (i * 37 % 251) as u8 & 0xAA | (i * 11 % 7) as u8 & 0x55).collect();
        for (i, b) in data.chunks_exact_mut(34).enumerate() { b[32..34].copy_from_slice(&f16::from_f32(0.01 + 0.001 * (i % 13) as f32).to_le_bytes()); }
        let t = Tensor { ty: GgmlType::PTQ1R, cols, rows, data: &data, scale: 1.5 };
        let xq: Vec<Vec<Q8K>> = (0..n).map(|k| quantize_q8k(&(0..cols).map(|i| ((i * 13 + k * 29) % 97) as f32 * 0.37 - 17.0).collect::<Vec<_>>())).collect();
        let dot = int_dot(GgmlType::PTQ1R).unwrap();
        let batched = matmul_q8k(&t, &xq, dot);
        for (j, x) in xq.iter().enumerate() {
            let mut y = vec![0f32; rows];
            matvec_q8k(&t, x, &mut y, dot);
            for r in 0..rows {
                let want = dot(&data[r * rb..(r + 1) * rb], x) * t.scale;
                assert_eq!((y[r].to_bits(), batched[j][r].to_bits()), (want.to_bits(), want.to_bits()), "row {r}, activation {j}");
            }
        }
    }

    /// PTQ1_0R holds the values of the PTQ1_0 blocks it was repacked from, and its kernel the same integer dot.
    #[test]
    fn ptq1_0_repack_keeps_values() {
        let mut r = 0x2545F4914F6CDD1Du64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        let n = 1024;
        let mut src: Vec<u8> = (0..n / 128 * 28).map(|_| rnd() % 243).collect();
        for (i, b) in src.chunks_exact_mut(28).enumerate() {
            b[24] %= 81; b[25] %= 81;
            b[26..28].copy_from_slice(&f16::from_f32(0.01 * (i + 1) as f32).to_le_bytes());
        }
        let mut dst = vec![0u8; n / 128 * 34];
        crate::quant::repack_ptq1_0(&src, &mut dst);
        let (mut a, mut b) = (vec![0f32; n], vec![0f32; n]);
        crate::quant::dequant_row(GgmlType::PTQ1_0, &src, &mut a);
        crate::quant::dequant_row(GgmlType::PTQ1R, &dst, &mut b);
        assert_eq!(a, b);
        let xq = quantize_q8k(&(0..n).map(|i| ((i * 13) % 97) as f32 * 0.37 - 17.0).collect::<Vec<_>>());
        let (old, new) = (int_dot(GgmlType::PTQ1_0).unwrap()(&src, &xq), int_dot(GgmlType::PTQ1R).unwrap()(&dst, &xq));
        assert!(((old - new) / old.abs().max(1e-3)).abs() < 1e-5, "{old} vs {new}");
    }

    #[test]
    fn mxfp8_dot_and_scale_match_dequant() {
        let mut r = 0x517CC1B727220A95u64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        let (rows, cols) = (37usize, 320usize);
        let mut data: Vec<u8> = (0..rows * cols / 32 * 33).map(|_| rnd()).collect();
        for b in data.chunks_exact_mut(33) { b[0] = 117 + b[0] % 16; }
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
        let t = Tensor { ty: GgmlType::MXFP8, cols, rows, data: &data, scale: 0.5 };
        let mut got = vec![0.0f32; rows];
        matvec(&t, &x, &mut got);
        // Against an f64 sum of the dequantised row, within f32 rounding of the summed magnitudes (rows cancel).
        let mut w = vec![0f32; cols];
        for (i, &g) in got.iter().enumerate() {
            t.row(i, &mut w);
            let want: f64 = w.iter().zip(&x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>();
            let l1: f64 = w.iter().zip(&x).map(|(&a, &b)| (a as f64 * b as f64).abs()).sum::<f64>();
            assert!((g as f64 - want).abs() <= 1e-6 * l1, "row {i}: {g} vs {want} (l1 {l1})");
        }
    }

    #[test]
    fn f8_e4m3_dot_and_scale_match_dequant() {
        let mut r = 0x517CC1B727220A95u64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        let (rows, cols) = (5usize, 131usize);
        let data: Vec<u8> = (0..rows * cols).map(|_| rnd()).collect();
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
        let scale = 1.75f32;
        let t = Tensor { ty: GgmlType::F8E4M3, cols, rows, data: &data, scale };
        let (mut got, mut want) = (vec![0.0f32; rows], vec![0.0f32; rows]);
        matvec(&t, &x, &mut got);
        t.matvec(&x, &mut want);
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            assert!(((g - w) / w.abs().max(1e-3)).abs() < 1e-5, "row {i}: {g} vs {w}");
        }
    }

    #[test]
    fn ready_down_chunks_skip_pending_experts() {
        use std::sync::atomic::{AtomicUsize, Ordering::Release};

        let chunks = [AtomicUsize::new(usize::MAX), AtomicUsize::new(2)];
        let mut cursor = 0;
        assert_eq!(claim_down(&chunks, &mut cursor, 2), Some((1, 0)));
        assert_eq!(claim_down(&chunks, &mut cursor, 2), Some((1, 1)));

        chunks[0].store(2, Release);
        assert_eq!(claim_down(&chunks, &mut cursor, 2), Some((0, 0)));
        assert_eq!(claim_down(&chunks, &mut cursor, 2), Some((0, 1)));
        assert_eq!(claim_down(&chunks, &mut cursor, 2), None);
    }

    /// The full offset batches and each tail length give the bits of individual dots.
    #[test]
    fn offset_row_group_matches_single_dots() {
        let mut r = 0x5851F42D4C957F2Du64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        let xs: Vec<Vec<Q8K>> = (0..32).map(|t| quantize_q8k(&(0..2560).map(|i| ((i as f32 * 0.7548777 + t as f32 * 0.37).fract() - 0.5) * (1.0 + t as f32)).collect::<Vec<f32>>())).collect();
        let xf: Vec<Vec<Q8K>> = xs.iter().map(|x| x.iter().map(flip).collect()).collect();
        let group: Vec<_> = (0..xs.len()).rev().collect();
        for ty in [GgmlType::IQ2XXS, GgmlType::IQ2XS, GgmlType::IQ2S, GgmlType::IQ3XXS, GgmlType::IQ3S] {
            let (Some(d16), Some(d8), Some(dot)) = (int_dot16_off(ty), int_dot8_off(ty), int_dot(ty)) else { continue };
            let mut row: Vec<u8> = (0..2560 / ty.block_elems() * ty.block_bytes()).map(|_| rnd()).collect();
            for b in row.chunks_exact_mut(ty.block_bytes()) { b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
            let scale = 0.75;
            for len in 0..=group.len() {
                let mut out = vec![f32::NAN; len];
                row_group(&row, &group[..len], &xs, &mut out, scale, dot, None, None, Some((d16, d8, &xf)), None);
                for (j, (&v, &t)) in out.iter().zip(&group).enumerate() {
                    assert_eq!(v.to_bits(), (dot(&row, &xs[t]) * scale).to_bits(), "{} group of {len}, output {j}", ty.name());
                }
            }
        }
    }

    /// `int_dot8` gives `int_dot`'s bits for each of its eight activations.
    #[test]
    fn dot8_matches_single_dots() {
        let mut r = 0x2545F4914F6CDD1Du64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        for (ty, n) in [(GgmlType::IQ2XXS, 2560), (GgmlType::IQ2XS, 2560), (GgmlType::IQ2S, 2560), (GgmlType::IQ3XXS, 2560), (GgmlType::IQ3S, 2560), (GgmlType::Q2_0, 640), (GgmlType::IQ4NL, 640)] {
            let (Some(d8), Some(d1)) = (int_dot8(ty), int_dot(ty)) else { continue };
            let xs: Vec<Vec<Q8K>> = (0..8).map(|t| quantize_q8k(&(0..n).map(|i| ((i as f32 * 0.7548777 + t as f32 * 0.37).fract() - 0.5) * (1.0 + t as f32)).collect::<Vec<f32>>())).collect();
            let mut row: Vec<u8> = (0..n / ty.block_elems() * ty.block_bytes()).map(|_| rnd()).collect();
            for b in row.chunks_exact_mut(ty.block_bytes()) { b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
            let v = d8(&row, std::array::from_fn(|i| &xs[i][..]));
            for t in 0..8 { assert_eq!(v[t].to_bits(), d1(&row, &xs[t]).to_bits(), "{} activation {t}", ty.name()); }
        }
    }

    /// The AVX-512 grid kernels (`avx2::z`) give the AVX2 kernels' bits on random blocks (random scales and signs).
    #[cfg(target_feature = "avx2")]
    #[test]
    fn z_grid_dots_match_avx2() {
        if !avx2::z::has() { return; }
        let mut r = 0x9E3779B97F4A7C15u64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        for seed in 0..64 {
            let x: Vec<f32> = (0..2560).map(|i| ((i as f32 * 0.7548777 + seed as f32 * 0.31).fract() - 0.5) * (1.0 + seed as f32)).collect();
            let xq = quantize_q8k(&x);
            let z: [(GgmlType, fn(&[u8], &[Q8K]) -> f32, fn(&[u8], &[Q8K]) -> f32); 5] = [
                (GgmlType::IQ3S, avx2::z::dot_iq3s, avx2::dot_iq3s),
                (GgmlType::IQ2S, avx2::z::dot_iq2s, avx2::dot_iq2s),
                (GgmlType::IQ2XXS, avx2::z::dot_iq2xxs, avx2::dot_iq2xxs),
                (GgmlType::IQ2XS, avx2::z::dot_iq2xs, avx2::dot_iq2xs),
                (GgmlType::IQ3XXS, avx2::z::dot_iq3xxs, avx2::dot_iq3xxs),
            ];
            for (ty, zk, ak) in z {
                let mut row: Vec<u8> = (0..2560 / ty.block_elems() * ty.block_bytes()).map(|_| rnd()).collect();
                for b in row.chunks_exact_mut(ty.block_bytes()) { b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
                let (a, b) = (zk(&row, &xq), ak(&row, &xq));
                assert_eq!(a.to_bits(), b.to_bits(), "{} seed {seed}: {a} vs {b}", ty.name());
            }
        }
    }

    /// AVX-512 VNNI+VBMI kernels match AVX2 and scalar dequantized dot, including odd-block tails.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw", target_feature = "avx512vnni", target_feature = "avx512vbmi"))]
    #[test]
    fn avx512_dots_match_avx2_and_dequant() {
        let mut r = 0xD1B54A32D192ED03u64;
        let mut rnd = || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 };
        let x: Vec<f32> = (0..1024).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
        for (ty, n) in [
            (GgmlType::Q8_0, 672),
            (GgmlType::Q8_0, 1024),
            (GgmlType::Q4_0, 672),
            (GgmlType::Q4_1, 672),
            (GgmlType::Q5_0, 672),
            (GgmlType::Q5_1, 672),
            (GgmlType::IQ4NL, 672),
            (GgmlType::IQ4XS, 1024),
            (GgmlType::Q4K, 1024),
            (GgmlType::Q6K, 1024),
            (GgmlType::TQ1_0, 1024),
            (GgmlType::IQ1S, 1024),
            (GgmlType::IQ2XXS, 1024),
            (GgmlType::IQ3S, 1024),
        ] {
            let xq = quantize_q8k(&x[..n]);
            let mut row: Vec<u8> = (0..n / ty.block_elems() * ty.block_bytes()).map(|_| rnd()).collect();
            let fs: &[usize] = match ty {
                GgmlType::TQ1_0 => &[52],
                GgmlType::Q6K => &[208],
                GgmlType::Q4K | GgmlType::Q4_1 | GgmlType::Q5_1 => &[0, 2],
                _ => &[0],
            };
            for b in row.chunks_exact_mut(ty.block_bytes()) {
                for &o in fs { b[o..o + 2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()); }
            }
            let mut w = vec![0f32; n];
            crate::quant::dequant_row(ty, &row, &mut w);
            let want: f64 = w.iter().enumerate().map(|(i, &v)| v as f64 * (xq[i / 256].d * xq[i / 256].qs[i % 256] as f32) as f64).sum();
            let got512 = match ty {
                GgmlType::Q8_0 => avx512::dot_q8_0(&row, &xq),
                GgmlType::Q4_0 => avx512::dot_q4::<2>(&row, &xq),
                GgmlType::Q4_1 => avx512::dot_q4::<3>(&row, &xq),
                GgmlType::Q5_0 => avx512::dot_q4::<6>(&row, &xq),
                GgmlType::Q5_1 => avx512::dot_q4::<7>(&row, &xq),
                GgmlType::IQ4NL => avx512::dot_iq4nl(&row, &xq),
                GgmlType::IQ4XS => avx512::dot_iq4xs(&row, &xq),
                GgmlType::Q4K => avx512::dot_q4k(&row, &xq),
                GgmlType::Q6K => avx512::dot_q6k(&row, &xq),
                GgmlType::TQ1_0 => avx512::dot_tq1_0(&row, &xq),
                GgmlType::IQ1S => avx512::dot_iq1s(&row, &xq),
                GgmlType::IQ2XXS => avx512::dot_iq2xxs(&row, &xq),
                GgmlType::IQ3S => avx512::dot_iq3s(&row, &xq),
                _ => unreachable!(),
            };
            let got256 = match ty {
                GgmlType::Q8_0 => avx2::dot_q8_0(&row, &xq),
                GgmlType::Q4_0 => avx2::dot_q4::<2>(&row, &xq),
                GgmlType::Q4_1 => avx2::dot_q4::<3>(&row, &xq),
                GgmlType::Q5_0 => avx2::dot_q4::<6>(&row, &xq),
                GgmlType::Q5_1 => avx2::dot_q4::<7>(&row, &xq),
                GgmlType::IQ4NL => avx2::dot_iq4nl(&row, &xq),
                GgmlType::IQ4XS => avx2::dot_iq4xs(&row, &xq),
                GgmlType::Q4K => avx2::dot_q4k(&row, &xq),
                GgmlType::Q6K => avx2::dot_q6k(&row, &xq),
                GgmlType::TQ1_0 => avx2::dot_tq1_0(&row, &xq),
                GgmlType::IQ1S => avx2::dot_iq1s(&row, &xq),
                GgmlType::IQ2XXS => avx2::dot_iq2xxs(&row, &xq),
                GgmlType::IQ3S => avx2::dot_iq3s(&row, &xq),
                _ => unreachable!(),
            };
            assert!((got512 - got256).abs() <= 1e-5 * got256.abs().max(1.0), "{} n={n}: avx512={got512} vs avx2={got256}", ty.name());
            for got in [got512, got256] {
                assert!(((got as f64 - want) / want.abs().max(0.05)).abs() < 1e-5, "{} n={n}: {got} vs {want} (avx512={got512}, avx2={got256})", ty.name());
            }
        }
    }

    #[test]
    fn quantize_q8k_avx2_matches_scalar_reference() {
        let ref_quant = |b: &[f32]| -> Q8K {
            let mut pad = [0f32; 256];
            let b = if b.len() == 256 { b } else { pad[..b.len()].copy_from_slice(b); &pad[..] };
            let amax = b.iter().fold(0f32, |m, &v| m.max(v.abs()));
            if amax == 0.0 { return Q8K { d: 0.0, qs: [0; 256], bs: [0; 16] }; }
            let max = *b.iter().find(|v| v.abs() == amax).unwrap();
            let is = -127.0 / max;
            let mut qs = [0i8; 256];
            for (q, &v) in qs.iter_mut().zip(b) { *q = ((is * v).round_ties_even() as i32).min(127) as i8; }
            let bs = std::array::from_fn(|i| qs[i * 16..i * 16 + 16].iter().map(|&v| v as i16).sum());
            Q8K { d: 1.0 / is, qs, bs }
        };

        let mut cases: Vec<Vec<f32>> = vec![
            vec![0.0; 256],
            vec![-0.0; 256],
            vec![f32::NAN; 256],
            (0..256).map(|i| ((i * 37) % 101) as f32 * 0.13 - 6.5).collect(),
            (0..113).map(|i| ((i * 29) % 83) as f32 * 0.25 - 10.0).collect(),
            vec![1.0e-30; 256],
        ];
        let mut tie_pos_first = vec![0.25f32; 256];
        tie_pos_first[17] = 3.5;
        tie_pos_first[17 + 64] = -3.5;
        cases.push(tie_pos_first);

        let mut tie_neg_first = vec![0.25f32; 256];
        tie_neg_first[23] = -3.5;
        tie_neg_first[200] = 3.5;
        cases.push(tie_neg_first);

        for (idx, c) in cases.iter().enumerate() {
            let got = quantize_q8k_block(c);
            let want = ref_quant(c);
            assert_eq!(got.d.to_bits(), want.d.to_bits(), "case {idx} scale mismatch");
            assert_eq!(got.qs, want.qs, "case {idx} qs mismatch");
            assert_eq!(got.bs, want.bs, "case {idx} bs mismatch");
        }
        #[cfg(target_feature = "avx2")]
        {
            let mut with_nans: [f32; 256] = std::array::from_fn(|i| (i as f32 - 120.0) * 0.05);
            with_nans[0] = f32::NAN;
            with_nans[31] = f32::NAN;
            with_nans[128] = f32::NAN;
            with_nans[255] = f32::NAN;
            let amax = with_nans.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let want_peak = *with_nans.iter().find(|v| v.abs() == amax).unwrap();
            assert_eq!(avx2::signed_peak(&with_nans).to_bits(), want_peak.to_bits());
            assert_eq!(avx2::signed_peak(&[f32::NAN; 256]).to_bits(), 0.0f32.to_bits());

            let all_min = [-128i8; 256];
            assert_eq!(avx2::group_sums(&all_min), [-2048i16; 16]);
            let all_max = [127i8; 256];
            assert_eq!(avx2::group_sums(&all_max), [2032i16; 16]);
        }
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn avx2_q8_0_rows4_and_dot4_bit_exact() {
        for (rows, cols) in [(4usize, 256usize), (7, 512), (37, 256), (36, 672)] {
            let rb = GgmlType::Q8_0.row_bytes(cols as u64);
            let mut data = vec![0u8; rows * rb];
            let mut st = 0x1234_5678u32;
            let mut next = || { st = st.wrapping_mul(1664525).wrapping_add(1013904223); st };
            for r in 0..rows {
                for b in 0..rb / 34 {
                    let o = r * rb + b * 34;
                    let d = half::f16::from_f32(((next() >> 24) as f32 - 120.0) * 0.005).to_le_bytes();
                    data[o..o + 2].copy_from_slice(&d);
                    for j in 0..32 {
                        data[o + 2 + j] = if r == 0 && b == 0 && j < 4 { (-128i8) as u8 } else { (next() >> 24) as u8 };
                    }
                }
            }
            let t = Tensor { data: &data, ty: GgmlType::Q8_0, cols, rows, scale: 1.25 };
            let xq: Vec<Vec<Q8K>> = (0..5).map(|k| {
                let x: Vec<f32> = (0..cols).map(|i| ((i * 17 + k * 31) % 97) as f32 * 0.29 - 14.0).collect();
                quantize_q8k(&x)
            }).collect();

            if rb == 272 * xq[0].len() {
                for r in (0..rows).step_by(4).filter(|&r| r + 4 <= rows) {
                    let got4 = avx2::q8_rows4(&data[r * rb..(r + 4) * rb], rb, &xq[0]);
                    for j in 0..4 {
                        let want = dot_q8_0(&data[(r + j) * rb..(r + j + 1) * rb], &xq[0]);
                        assert_eq!(got4[j].to_bits(), want.to_bits(), "q8_rows4 rows={rows} cols={cols} r={}", r + j);
                    }
                }
            }
            for r in 0..rows {
                let got4 = avx2::dot4_q8_0(&data[r * rb..(r + 1) * rb], [&xq[0], &xq[1], &xq[2], &xq[3]]);
                for k in 0..4 {
                    let want = dot_q8_0(&data[r * rb..(r + 1) * rb], &xq[k]);
                    assert_eq!(got4[k].to_bits(), want.to_bits(), "dot4_q8_0 rows={rows} cols={cols} r={r} k={k}");
                }
            }

            let mut y = vec![0f32; rows];
            matvec_q8k(&t, &xq[0], &mut y, avx2::dot_q8_0);
            for r in 0..rows {
                let want = dot_q8_0(&data[r * rb..(r + 1) * rb], &xq[0]) * t.scale;
                assert_eq!(y[r].to_bits(), want.to_bits(), "matvec rows={rows} cols={cols} r={r}");
            }

            if !prefer_shared_int() {
                for n in 1..=5 {
                    let got = matmul_q8k(&t, &xq[..n], avx2::dot_q8_0);
                    for k in 0..n {
                        for r in 0..rows {
                            let want = dot_q8_0(&data[r * rb..(r + 1) * rb], &xq[k]) * t.scale;
                            assert_eq!(got[k][r].to_bits(), want.to_bits(), "matmul n={n} k={k} r={r} cols={cols}");
                        }
                    }
                }
            }
        }
    }

    /// Independent reference matching `main`'s original AVX2 `dot_iq4xs` lane order:
    /// lanes 0..4 accumulate the 16 low-nibble elements of all 8 sub-blocks, lanes 4..8 accumulate the
    /// 16 high-nibble elements, each lane FMA'd by `d16(b) * y.d` per block, then reduced in `hsum` order.
    #[cfg(target_feature = "avx2")]
    fn ref_dot_iq4xs_main_lanes(row: &[u8], xq: &[Q8K]) -> f32 {
        let mut acc = [0f32; 8];
        for (b, y) in row.chunks_exact(136).zip(xq) {
            let sh = u16::from_le_bytes([b[2], b[3]]);
            let mut sumi = [0i32; 8];
            for ib in 0..8 {
                let ls = (((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xF) as i32
                    | ((((sh >> (2 * ib)) & 3) as i32) << 4))
                    - 32;
                let qs = &b[8 + 16 * ib..8 + 16 * ib + 16];
                for lane in 0..4 {
                    let mut p_lo = 0i32;
                    let mut p_hi = 0i32;
                    for m in 0..4 {
                        let byte = qs[4 * lane + m];
                        let w_lo = KVALUES_IQ4NL[(byte & 0xF) as usize] as i32;
                        let w_hi = KVALUES_IQ4NL[(byte >> 4) as usize] as i32;
                        p_lo += w_lo * y.qs[32 * ib + 4 * lane + m] as i32;
                        p_hi += w_hi * y.qs[32 * ib + 16 + 4 * lane + m] as i32;
                    }
                    sumi[lane] += p_lo * ls;
                    sumi[4 + lane] += p_hi * ls;
                }
            }
            let d = d16(b) * y.d;
            for lane in 0..8 {
                acc[lane] = d.mul_add(sumi[lane] as f32, acc[lane]);
            }
        }
        let s0 = acc[0] + acc[4];
        let s1 = acc[1] + acc[5];
        let s2 = acc[2] + acc[6];
        let s3 = acc[3] + acc[7];
        (s0 + s2) + (s1 + s3)
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn avx2_multi_token_and_pair_row_bit_exact() {
        for cols in [512usize, 2048usize] {
            let xqs: Vec<Vec<Q8K>> = (0..4).map(|t| quantize_q8k(&(0..cols).map(|i| ((i * 17 + t * 31) % 97) as f32 * 0.29 - 14.0).collect::<Vec<_>>())).collect();
            let xqps: Vec<Vec<avx2::Iq4XsQ8>> = xqs.iter().map(|x| avx2::pack_iq4xs_q8k(x)).collect();

            // IQ4_XS: pin every variant bit-for-bit against `main`'s original lane order.
            let rb_iq = GgmlType::IQ4XS.row_bytes(cols as u64);
            let mut r0: Vec<u8> = (0..rb_iq).map(|i| ((i * 41 + 7) % 251) as u8).collect();
            let mut r1: Vec<u8> = (0..rb_iq).map(|i| ((i * 53 + 19) % 251) as u8).collect();
            for row in [&mut r0, &mut r1] {
                for (bi, b) in row.chunks_exact_mut(136).enumerate() {
                    b[0..2].copy_from_slice(&[0, 0x3C + (bi % 4) as u8]);
                }
            }
            let want0: [u32; 4] = std::array::from_fn(|k| ref_dot_iq4xs_main_lanes(&r0, &xqs[k]).to_bits());
            let want1 = ref_dot_iq4xs_main_lanes(&r1, &xqs[0]).to_bits();
            for k in 0..4 {
                assert_eq!(avx2::dot_iq4xs(&r0, &xqs[k]).to_bits(), want0[k], "dot_iq4xs cols={cols} k={k}");
                assert_eq!(avx2::dot_iq4xs_packed(&r0, &xqps[k]).to_bits(), want0[k], "dot_iq4xs_packed cols={cols} k={k}");
            }
            let d4 = avx2::dot4_iq4xs(&r0, [&xqs[0], &xqs[1], &xqs[2], &xqs[3]]);
            for k in 0..4 { assert_eq!(d4[k].to_bits(), want0[k], "dot4_iq4xs cols={cols} k={k}"); }
            let p2 = avx2::dot2_iq4xs_packed(&r0, &r1, &xqps[0]);
            assert_eq!(p2[0].to_bits(), want0[0], "dot2_iq4xs_packed r0 cols={cols}");
            assert_eq!(p2[1].to_bits(), want1, "dot2_iq4xs_packed r1 cols={cols}");
            let t2 = avx2::dot_iq4xs_n(&r0, [&xqs[0], &xqs[1]]);
            let t3 = avx2::dot_iq4xs_n(&r0, [&xqs[0], &xqs[1], &xqs[2]]);
            let t4 = avx2::dot_iq4xs_n(&r0, [&xqs[0], &xqs[1], &xqs[2], &xqs[3]]);
            for k in 0..2 { assert_eq!(t2[k].to_bits(), want0[k], "dot_iq4xs_n<2> cols={cols} k={k}"); }
            for k in 0..3 { assert_eq!(t3[k].to_bits(), want0[k], "dot_iq4xs_n<3> cols={cols} k={k}"); }
            for k in 0..4 { assert_eq!(t4[k].to_bits(), want0[k], "dot_iq4xs_n<4> cols={cols} k={k}"); }

            // Length-mismatch truncation safety (row shorter than xq, and xq[k] shorter than row).
            let short_row = &r0[..136];
            let short_p2 = avx2::dot2_iq4xs_packed(short_row, &r1, &xqps[0]);
            assert_eq!(short_p2[0].to_bits(), ref_dot_iq4xs_main_lanes(short_row, &xqs[0]).to_bits());
            assert_eq!(short_p2[1].to_bits(), ref_dot_iq4xs_main_lanes(&r1[..136], &xqs[0]).to_bits());
            let short_t2 = avx2::dot_iq4xs_n(short_row, [&xqs[0], &xqs[1]]);
            for k in 0..2 { assert_eq!(short_t2[k].to_bits(), ref_dot_iq4xs_main_lanes(short_row, &xqs[k]).to_bits()); }
            let short_xq_t2 = avx2::dot_iq4xs_n(&r0, [&xqs[0], &xqs[1][..1]]);
            for k in 0..2 { assert_eq!(short_xq_t2[k].to_bits(), ref_dot_iq4xs_main_lanes(&r0[..136], &xqs[k][..1]).to_bits()); }

            // Q4_K 2-row and 2/3-token + length-mismatch truncation
            let rb_q4 = GgmlType::Q4K.row_bytes(cols as u64);
            let mut q0: Vec<u8> = (0..rb_q4).map(|i| ((i * 29 + 11) % 251) as u8).collect();
            let mut q1: Vec<u8> = (0..rb_q4).map(|i| ((i * 61 + 23) % 251) as u8).collect();
            for row in [&mut q0, &mut q1] {
                for (bi, b) in row.chunks_exact_mut(144).enumerate() {
                    b[0..2].copy_from_slice(&[0, 0x3C + (bi % 4) as u8]);
                    b[2..4].copy_from_slice(&[0, 0x38 + (bi % 4) as u8]);
                }
            }
            let qp2 = avx2::dot2_rows_q4k(&q0, &q1, &xqs[0]);
            assert_eq!(qp2[0].to_bits(), avx2::dot_q4k(&q0, &xqs[0]).to_bits());
            assert_eq!(qp2[1].to_bits(), avx2::dot_q4k(&q1, &xqs[0]).to_bits());
            let qt2 = avx2::dot2_q4k(&q0, [&xqs[0], &xqs[1]]);
            let qt3 = avx2::dot3_q4k(&q0, [&xqs[0], &xqs[1], &xqs[2]]);
            for k in 0..2 { assert_eq!(qt2[k].to_bits(), avx2::dot_q4k(&q0, &xqs[k]).to_bits()); }
            for k in 0..3 { assert_eq!(qt3[k].to_bits(), avx2::dot_q4k(&q0, &xqs[k]).to_bits()); }
            let sqp2 = avx2::dot2_rows_q4k(&q0[..144], &q1, &xqs[0]);
            assert_eq!(sqp2[0].to_bits(), avx2::dot_q4k(&q0[..144], &xqs[0]).to_bits());
            assert_eq!(sqp2[1].to_bits(), avx2::dot_q4k(&q1[..144], &xqs[0]).to_bits());
            let sqt2 = avx2::dot2_q4k(&q0, [&xqs[0], &xqs[1][..1]]);
            for k in 0..2 { assert_eq!(sqt2[k].to_bits(), avx2::dot_q4k(&q0[..144], &xqs[k][..1]).to_bits()); }
        }
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn uses_avx2_dot_respects_overrides() {
        assert!(uses_avx2_dot(avx2::dot_iq4xs, avx2::dot_iq4xs));
        assert!(uses_avx2_dot(avx2::dot_q4k, avx2::dot_q4k));
        assert!(!uses_avx2_dot(dot_iq4xs, avx2::dot_iq4xs));
        assert!(!uses_avx2_dot(dot_q4k, avx2::dot_q4k));
        assert!(!uses_avx2_dot(affine_dot1::<true>(GgmlType::IQ4XS).unwrap(), avx2::dot_iq4xs));
        assert!(!uses_avx2_dot(affine_dot1::<true>(GgmlType::Q4K).unwrap(), avx2::dot_q4k));
        if avx_vnni::has_avx_vnni() && !avx2::has_avx512_vl() {
            assert!(!uses_avx2_dot(int_dot(GgmlType::Q4K).unwrap(), avx2::dot_q4k));
            assert!(!uses_avx2_dot(int_dot(GgmlType::Q5K).unwrap(), avx2::dot_q5k));
            assert!(!uses_avx2_dot(int_dot(GgmlType::Q6K).unwrap(), avx2::dot_q6k));
        } else if avx2::has_avx512_vl() {
            assert!(uses_avx2_dot(int_dot(GgmlType::Q4K).unwrap(), avx2::dot_q4k));
            assert!(uses_avx2_dot(int_dot(GgmlType::Q5K).unwrap(), avx2::dot_q5k));
            assert!(uses_avx2_dot(int_dot(GgmlType::Q6K).unwrap(), avx2::dot_q6k));
        }
    }

    /// Checks AVX-VNNI dispatch, span gating, and K-quant agreement with AVX2.
    ///
    /// When `has_avx_vnni` is true and AVX-512VL is absent, `int_dot` /
    /// `int_dot4` must return the VNNI kernels and `select_span_dot` must
    /// accept those pointers. An AVX2 `int_dot` pointer must not open the span
    /// path. Q4_K and Q6_K stay bit-exact with AVX2. Q5_K Pack may differ only
    /// by f32 rounding; Q5_K Dpwssd stays bit-exact.
    ///
    /// When VNNI is off (`STRATA_NO_AVXVNNI=1`, a CPU without `avxvnni`, or a
    /// CPU with AVX-512VL), `int_dot` stays on the AVX2 kernels and the span
    /// selector returns `None`.
    #[cfg(target_feature = "avx2")]
    #[test]
    fn avx_vnni_dispatch_and_kquant_agreement() {
        let q4 = int_dot_with_policy(GgmlType::Q4K, KQuantAccumPolicy::ScalarOrder).unwrap();
        let q5 = int_dot_with_policy(GgmlType::Q5K, KQuantAccumPolicy::ScalarOrder).unwrap();
        let q6 = int_dot_with_policy(GgmlType::Q6K, KQuantAccumPolicy::ScalarOrder).unwrap();
        if avx_vnni::has_avx_vnni() && !avx2::has_avx512_vl() {
            assert!(std::ptr::fn_addr_eq(q4, avx_vnni::select_dot(GgmlType::Q4K).unwrap()));
            assert!(std::ptr::fn_addr_eq(q5, avx_vnni::select_dot(GgmlType::Q5K).unwrap()));
            assert!(std::ptr::fn_addr_eq(q6, avx_vnni::select_dot(GgmlType::Q6K).unwrap()));
            assert!(int_dot4_with_policy(GgmlType::Q4K, KQuantAccumPolicy::ScalarOrder).is_some_and(|f| std::ptr::fn_addr_eq(f, avx_vnni::select_dot4(GgmlType::Q4K).unwrap())));
            assert!(avx_vnni::select_span_dot(GgmlType::Q4K, q4).is_some());
            assert!(avx_vnni::select_span_dot(GgmlType::Q5K, q5).is_some());
            assert!(avx_vnni::select_span_dot(GgmlType::Q6K, q6).is_some());
            assert!(avx_vnni::select_span_dot(GgmlType::Q4K, avx2::dot_q4k).is_none());
            assert!(avx_vnni::select_dot(GgmlType::Q8_0).is_none());
            assert!(uses_avx2_dot(int_dot(GgmlType::Q8_0).unwrap(), avx2::dot_q8_0));
        } else {
            assert!(uses_avx2_dot(q4, avx2::dot_q4k));
            assert!(uses_avx2_dot(q5, avx2::dot_q5k));
            assert!(uses_avx2_dot(q6, avx2::dot_q6k));
            assert!(avx_vnni::select_span_dot(GgmlType::Q4K, q4).is_none());
        }

        let cols = 1024usize;
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
        let xq = quantize_q8k(&x);
        let close = |a: f32, b: f32| {
            let abs = (a - b).abs();
            abs <= 1e-5 || abs <= 1e-4 * b.abs().max(a.abs())
        };
        for (ty, avx2_dot) in [
            (GgmlType::Q4K, avx2::dot_q4k as fn(&[u8], &[Q8K]) -> f32),
            (GgmlType::Q5K, avx2::dot_q5k),
            (GgmlType::Q6K, avx2::dot_q6k),
        ] {
            let rb = ty.row_bytes(cols as u64);
            let mut row: Vec<u8> = (0..rb).map(|i| (i * 37 % 251) as u8).collect();
            for (i, b) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                match ty {
                    GgmlType::Q4K | GgmlType::Q5K => {
                        b[0..2].copy_from_slice(&f16::from_f32(0.01).to_le_bytes());
                        b[2..4].copy_from_slice(&f16::from_f32(0.004 + (i as f32) * 0.0001).to_le_bytes());
                    }
                    GgmlType::Q6K => b[208..210].copy_from_slice(&f16::from_f32(0.01).to_le_bytes()),
                    _ => unreachable!(),
                }
            }
            let got = int_dot(ty).unwrap()(&row, &xq);
            let want = avx2_dot(&row, &xq);
            let pack_q5 = ty == GgmlType::Q5K
                && avx_vnni::has_avx_vnni()
                && !avx2::has_avx512_vl()
                && std::env::var("STRATA_AVXVNNI_VARIANT").as_deref() != Ok("dpwssd");
            if pack_q5 {
                assert!(close(got, want), "Q5_K int_dot {got} vs AVX2 {want}");
            } else {
                assert_eq!(got.to_bits(), want.to_bits(), "{ty:?} int_dot vs AVX2");
            }
        }
    }

    #[test]
    fn multi_expert_scratch_q8o_and_mixed_types_match_reference() {
        let dir = std::env::temp_dir().join(format!("strata-q8o-mixed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut dec_scratch = DecodeExpertScratch::new();
        for (tag, gty, gid, dty, did) in [
            ("q4_0_q8_0", GgmlType::Q4_0, 2u32, GgmlType::Q8_0, 8u32),
            ("q5_0_q4k", GgmlType::Q5_0, 6u32, GgmlType::Q4K, 12u32),
            ("q4k_q8_0", GgmlType::Q4K, 12u32, GgmlType::Q8_0, 8u32),
        ] {
            let path = dir.join(format!("{tag}.gguf"));
            make_quant_moe_gguf(&path, gty, gid, dty, did);
            let g = crate::gguf::Gguf::open(&path).unwrap();
            let m = Model::load(&g).unwrap();
            let ne = m.cfg.n_embd;
            let mut scratch = MultiExpertScratch::new();
            let hs: Vec<Vec<f32>> = (0..3)
                .map(|t| (0..ne).map(|i| ((i * 19 + t * 43 + 7) % 101) as f32 / 50.0 - 1.0).collect())
                .collect();
            let sels = vec![vec![(0, 0.6), (2, 0.4)], vec![(0, 0.3), (1, 0.7)], vec![(2, 0.5), (3, 0.5)]];
            let pairs: Vec<(usize, usize, f32)> = sels.iter().enumerate()
                .flat_map(|(t, s)| s.iter().map(move |&(e, w)| (t, e, w)))
                .collect();

            // Decode path: default matches experts(), opt-in exercises Q8O and matches > 0.99 cosine similarity.
            let want_dec = experts(&m, 0, &hs[0], &sels[0]);
            let got_dec_default = dec_scratch.run_with_q8o(&m, 0, &hs[0], &sels[0], false);
            for (r, (&gv, &wv)) in got_dec_default.iter().zip(&want_dec).enumerate() {
                assert_eq!(gv.to_bits(), wv.to_bits(), "{tag} decode default r={r}");
            }
            let calls_before = q8o::q8o_dispatch_calls();
            let got_dec_q8o = dec_scratch.run_with_q8o(&m, 0, &hs[0], &sels[0], true);
            assert!(q8o::q8o_dispatch_calls() > calls_before, "{tag} decode should dispatch Q8O");
            let dec_dot: f64 = got_dec_q8o.iter().zip(&want_dec).map(|(&g, &w)| f64::from(g) * f64::from(w)).sum();
            let dec_ng: f64 = got_dec_q8o.iter().map(|&g| f64::from(g) * f64::from(g)).sum::<f64>().sqrt();
            let dec_nw: f64 = want_dec.iter().map(|&w| f64::from(w) * f64::from(w)).sum::<f64>().sqrt();
            assert!(dec_dot / (dec_ng * dec_nw) > 0.99, "{tag} decode cosine similarity");

            // Keep the reference independent of STRATA_Q8O and the fused path under test.
            scratch.run_fused_pairs_with_q8o(&m, 0, &hs, &pairs, false);
            let mut want = vec![vec![0.0f32; ne]; hs.len()];
            let rows = expert_rows_two_pass(&m, 0, &hs, &pairs);
            for (row, &(t, _, w)) in rows.chunks_exact(ne).zip(&pairs) {
                for (y, x) in want[t].iter_mut().zip(row) { *y += w * x; }
            }
            let mut default_ys = vec![vec![0.0f32; ne]; hs.len()];
            for (p, &(t, _, w)) in pairs.iter().enumerate() {
                let (at, gl, j) = scratch.loc[p];
                for r in 0..ne {
                    default_ys[t][r] += w * scratch.down_out[ne * at + r * gl + j];
                }
            }
            for (t, (got_t, want_t)) in default_ys.iter().zip(&want).enumerate() {
                for (r, (&gv, &wv)) in got_t.iter().zip(want_t).enumerate() {
                    assert_eq!(gv.to_bits(), wv.to_bits(), "{tag} default t={t} r={r}: {gv} vs {wv}");
                }
            }

            let calls_before = q8o::q8o_dispatch_calls();
            scratch.run_fused_pairs_with_q8o(&m, 0, &hs, &pairs, true);
            assert!(q8o::q8o_dispatch_calls() > calls_before, "{tag} prefill should dispatch Q8O");
            let mut got_ys = vec![vec![0.0f32; ne]; hs.len()];
            for (p, &(t, _, w)) in pairs.iter().enumerate() {
                let (at, gl, j) = scratch.loc[p];
                for r in 0..ne {
                    got_ys[t][r] += w * scratch.down_out[ne * at + r * gl + j];
                }
            }
            for (t, (got_t, want_t)) in got_ys.iter().zip(&want).enumerate() {
                let dot: f64 = got_t.iter().zip(want_t).map(|(&g, &w)| f64::from(g) * f64::from(w)).sum();
                let ng: f64 = got_t.iter().map(|&g| f64::from(g) * f64::from(g)).sum::<f64>().sqrt();
                let nw: f64 = want_t.iter().map(|&w| f64::from(w) * f64::from(w)).sum::<f64>().sqrt();
                let cos = dot / (ng * nw);
                assert!(cos > 0.99, "{tag} q8o t={t}: cosine similarity {cos}");
            }
            let _ = std::fs::remove_file(&path);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Build a synthetic 1-layer quantized `qwen3moe` GGUF (`n_embd=256, n_ff_exp=256, n_expert=4`)
    /// so `MultiExpertScratch` and `DecodeExpertScratch` can be verified bit-for-bit against
    /// `experts_multi` and `experts` without needing an external model file.
    #[test]
    fn mellum_experts_use_the_same_contract_at_896_and_2304() {
        let path = std::env::temp_dir().join(format!("strata-mellum-expert-layout-{}.gguf", std::process::id()));
        for (gate_ty, gate_id) in [(GgmlType::Q4_0, 2), (GgmlType::Q4K, 12), (GgmlType::IQ4NL, 20)] {
            make_quant_moe_fixture(&path, (2304, 896), gate_ty, gate_id, GgmlType::Q8_0, 8);
            let g = crate::gguf::Gguf::open(&path).unwrap();
            let mut m = Model::load(&g).unwrap();
            let down = m.w.layer(0, "ffn_down_exps.weight").unwrap();
            assert!(matches!(projection(&m, &down, false, true), Projection::Q8K(_)));
            assert!(matches!(projection(&m, &down, true, true), Projection::Q8O));
            m.cfg.arch = crate::mellum::config::ARCH.into();
            let hs: Vec<Vec<f32>> = (0..2).map(|t| {
                (0..2304).map(|i| ((i * 43 + t * 19) % 131) as f32 / 130.0 - 0.5).collect()
            }).collect();
            let sels = vec![vec![(1, 0.75), (0, 0.25)], vec![(1, 0.625), (2, 0.375)]];
            assert!(fused_experts_supported(&m, 0));
            let mut single = DecodeExpertScratch::new();
            let mut multi = MultiExpertScratch::new();
            let batch = multi.run(&m, 0, &hs, &sels).unwrap();
            let pairs = [(0, 1, 0.75), (0, 0, 0.25), (1, 1, 0.625), (1, 2, 0.375)];
            let two_pass = expert_rows_two_pass(&m, 0, &hs, &pairs);
            for (t, h) in hs.iter().enumerate() {
                let expected = m.project_routed_experts(0, h, &sels[t]);
                let decode = single.run_with_q8o(&m, 0, h, &sels[t], false);
                for (i, ((&expected, &decode), &batched)) in expected.iter().zip(decode).zip(&batch[t * 2304..][..2304]).enumerate() {
                    let fallback = sels[t][0].1 * two_pass[t * 4608 + i] + sels[t][1].1 * two_pass[t * 4608 + 2304 + i];
                    let tolerance = 1e-5 * expected.abs().max(1.0);
                    assert!((expected - decode).abs() <= tolerance, "{gate_ty:?} decode {i}: {expected} vs {decode}");
                    assert!((expected - batched).abs() <= tolerance, "{gate_ty:?} batch {i}: {expected} vs {batched}");
                    assert_eq!(expected.to_bits(), fallback.to_bits());
                }
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    fn make_quant_moe_gguf(path: &std::path::Path, gate_ty: GgmlType, gate_id: u32, down_ty: GgmlType, down_id: u32) {
        make_quant_moe_fixture(path, (256, 256), gate_ty, gate_id, down_ty, down_id);
    }

    fn make_quant_moe_fixture(path: &std::path::Path, (width, ff): (usize, usize), gate_ty: GgmlType, gate_id: u32, down_ty: GgmlType, down_id: u32) {
        const N_EXPERT: usize = 4;
        let mut kvs = Vec::new();
        let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
        let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
        let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
        let u = |b: &mut Vec<u8>, k: &str, v: u32| w_kv(b, k, 4, &v.to_le_bytes());
        s(&mut kvs, "general.architecture", "qwen3moe");
        s(&mut kvs, "tokenizer.ggml.model", "gpt2");
        u(&mut kvs, "qwen3moe.block_count", 1);
        u(&mut kvs, "qwen3moe.embedding_length", width as u32);
        u(&mut kvs, "qwen3moe.feed_forward_length", width as u32);
        u(&mut kvs, "qwen3moe.attention.head_count", 4);
        u(&mut kvs, "qwen3moe.attention.head_count_kv", 2);
        u(&mut kvs, "qwen3moe.attention.key_length", 64);
        w_kv(&mut kvs, "qwen3moe.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
        u(&mut kvs, "qwen3moe.expert_count", N_EXPERT as u32);
        u(&mut kvs, "qwen3moe.expert_used_count", 2);
        u(&mut kvs, "qwen3moe.expert_feed_forward_length", ff as u32);

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut seed = 0x1234_5678u32;
        let mut next = || { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); seed };
        let (n, ff) = (width as u64, ff as u64);
        {
            let mut add_f32 = |name: &str, dims: &[u64], scale: f32| {
                let n: usize = dims.iter().map(|&d| d as usize).product();
                w_s(&mut hdr, name);
                hdr.extend((dims.len() as u32).to_le_bytes());
                for &d in dims { hdr.extend(d.to_le_bytes()); }
                hdr.extend(0u32.to_le_bytes());
                hdr.extend((body.len() as u64).to_le_bytes());
                for _ in 0..n {
                    let v = if scale == 0.0 { 1.0 } else { scale * ((next() >> 8) as f32 / 16777216.0 * 2.0 - 1.0) };
                    body.extend_from_slice(&v.to_le_bytes());
                }
                while body.len() % 32 != 0 { body.push(0); }
            };
            add_f32("token_embd.weight", &[n, 8], 0.02);
            add_f32("output_norm.weight", &[n], 0.0);
            add_f32("output.weight", &[n, 8], 0.02);
            add_f32("blk.0.attn_norm.weight", &[n], 0.0);
            add_f32("blk.0.ffn_norm.weight", &[n], 0.0);
            add_f32("blk.0.attn_q.weight", &[n, n], 0.01);
            add_f32("blk.0.attn_k.weight", &[n, 128], 0.01);
            add_f32("blk.0.attn_v.weight", &[n, 128], 0.01);
            add_f32("blk.0.attn_output.weight", &[n, n], 0.01);
            add_f32("blk.0.ffn_gate_inp.weight", &[n, N_EXPERT as u64], 0.01);
        }
        let mut add_q = |name: &str, dims: &[u64], ty: GgmlType, ty_id: u32| {
            let rows: usize = dims[1..].iter().map(|&d| d as usize).product();
            let cols = dims[0];
            let rb = ty.row_bytes(cols);
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(ty_id.to_le_bytes());
            hdr.extend((body.len() as u64).to_le_bytes());
            let mut raw = vec![0u8; rows * rb];
            for byte in &mut raw { *byte = (next() >> 16) as u8; }
            for (bi, b) in raw.chunks_exact_mut(ty.block_bytes()).enumerate() {
                let d = f16::from_f32(0.01 + 0.002 * (bi % 7) as f32).to_le_bytes();
                let dm = f16::from_f32(0.005 + 0.001 * (bi % 5) as f32).to_le_bytes();
                match ty {
                    GgmlType::Q6K => b[208..210].copy_from_slice(&d),
                    GgmlType::Q4K | GgmlType::Q5K => { b[0..2].copy_from_slice(&d); b[2..4].copy_from_slice(&dm); }
                    _ => b[0..2].copy_from_slice(&d),
                }
            }
            body.extend_from_slice(&raw);
            while body.len() % 32 != 0 { body.push(0); }
        };
        add_q("blk.0.ffn_gate_exps.weight", &[n, ff, N_EXPERT as u64], gate_ty, gate_id);
        add_q("blk.0.ffn_up_exps.weight", &[n, ff, N_EXPERT as u64], gate_ty, gate_id);
        add_q("blk.0.ffn_down_exps.weight", &[ff, n, N_EXPERT as u64], down_ty, down_id);
        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(13u64.to_le_bytes());
        gg.extend(12u64.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);
        std::fs::write(path, &gg).unwrap();
    }

    #[test]
    fn multi_expert_scratch_matches_experts_multi_bits() {
        let dir = std::env::temp_dir().join(format!("strata-multi-scratch-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (tag, gty, gid, dty, did) in [
            ("iq4xs_q4k", GgmlType::IQ4XS, 23u32, GgmlType::Q4K, 12u32),
            ("q5k_q6k", GgmlType::Q5K, 13u32, GgmlType::Q6K, 14u32),
        ] {
            let path = dir.join(format!("{tag}.gguf"));
            make_quant_moe_gguf(&path, gty, gid, dty, did);
            let g = crate::gguf::Gguf::open(&path).unwrap();
            let m = Model::load(&g).unwrap();
            let ne = m.cfg.n_embd;
            let mut dec_scratch = DecodeExpertScratch::new();
            let mut multi_scratch = MultiExpertScratch::new();
            let all_hs: Vec<Vec<f32>> = (0..5)
                .map(|t| (0..ne).map(|i| ((i * 19 + t * 43 + 7) % 101) as f32 / 50.0 - 1.0).collect())
                .collect();

            // Single-token DecodeExpertScratch matches `experts` bit-for-bit.
            let sel0 = vec![(0usize, 0.6f32), (2, 0.4)];
            let want_dec = experts(&m, 0, &all_hs[0], &sel0);
            let got_dec = dec_scratch.run(&m, 0, &all_hs[0], &sel0);
            assert_eq!(got_dec.len(), want_dec.len());
            for (i, (&a, &b)) in got_dec.iter().zip(&want_dec).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "{tag} decode[{i}]: {a} vs {b}");
            }

            // MultiExpertScratch across nt=1..=5, covering gl=1,2,3,4,5, empty token selections, and scratch reuse.
            let cases: Vec<Vec<Vec<(usize, f32)>>> = vec![
                vec![vec![(1, 0.7), (3, 0.3)]],
                vec![vec![(0, 0.5), (1, 0.5)], vec![(0, 0.4), (2, 0.6)]],
                vec![vec![(0, 0.6), (3, 0.4)], vec![], vec![(0, 0.2), (3, 0.8)]],
                vec![vec![(1, 0.3), (2, 0.7)], vec![(1, 0.4), (0, 0.6)], vec![(1, 0.5), (2, 0.5)], vec![(1, 0.8), (3, 0.2)]],
                vec![vec![(2, 0.5), (0, 0.5)], vec![(2, 0.4), (1, 0.6)], vec![(2, 0.3), (3, 0.7)], vec![(2, 0.2), (0, 0.8)], vec![(2, 0.9), (1, 0.1)]],
            ];
            // Whichever experts are still being read, the bits are the same.
            for late in [vec![0], vec![2], vec![0, 2], vec![1]] {
                dec_scratch.late = late.clone();
                let got: Vec<u32> = dec_scratch.run(&m, 0, &all_hs[0], &sel0).iter().map(|v| v.to_bits()).collect();
                assert_eq!(got, want_dec.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "{tag} decode, late {late:?}");
            }
            for (round, sels) in cases.iter().chain(&cases).chain(&cases).enumerate() {
                multi_scratch.late = [vec![], vec![0, 3], vec![0, 1, 2, 3]][round / cases.len()].clone();
                let hs = &all_hs[..sels.len()];
                let want = experts_multi(&m, 0, hs, sels);
                let got_flat = multi_scratch.run(&m, 0, hs, sels).expect("fused path supported");
                assert_eq!(got_flat.len(), hs.len() * ne);
                for (t, want_t) in want.iter().enumerate() {
                    let got_t = &got_flat[t * ne..(t + 1) * ne];
                    for (i, (&a, &b)) in got_t.iter().zip(want_t).enumerate() {
                        assert_eq!(a.to_bits(), b.to_bits(), "{tag} nt={} t={t} i={i}: {a} vs {b}", sels.len());
                    }
                }
            }
            let _ = std::fs::remove_file(&path);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_dots_match_scalar_bits() {
        if !neon::has_dotprod() { return; }
        let cols = 512usize;
        let xs: Vec<Vec<Q8K>> = (0..4).map(|k| {
            let v: Vec<f32> = (0..cols).map(|i| (((i * 13 + k * 7) % 97) as f32 - 48.0) * 0.05).collect();
            quantize_q8k(&v)
        }).collect();
        let x4: [&[Q8K]; 4] = [&xs[0], &xs[1], &xs[2], &xs[3]];
        let make_row = |bb: usize, blocks: usize, seed: u8| -> Vec<u8> {
            let mut r = vec![0u8; bb * blocks];
            for (i, b) in r.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(37) ^ (seed as usize).wrapping_mul(17)) & 0xFF) as u8;
            }
            // Write finite non-subnormal f16 scales at block scale offsets.
            let h1 = f16::from_f32(0.125).to_le_bytes();
            let h2 = f16::from_f32(0.0625).to_le_bytes();
            for blk in r.chunks_exact_mut(bb) {
                match bb {
                    34 | 18 | 136 => blk[0..2].copy_from_slice(&h1),
                    144 | 176 => { blk[0..2].copy_from_slice(&h1); blk[2..4].copy_from_slice(&h2); }
                    210 => blk[208..210].copy_from_slice(&h1),
                    _ => {}
                }
            }
            r
        };
        let cases: &[(&str, usize, usize, fn(&[u8], &[Q8K]) -> f32, fn(&[u8], &[Q8K]) -> f32, fn(&[u8], [&[Q8K]; 4]) -> [f32; 4])] = &[
            ("Q8_0", 34, cols / 32, dot_q8_0, neon::dot_q8_0, neon::dot4_q8_0),
            ("Q4_0", 18, cols / 32, dot_q4::<2>, neon::dot_q4_0, neon::dot4_q4_0),
            ("Q4K", 144, cols / 256, dot_q4k, neon::dot_q4k, neon::dot4_q4k),
            ("Q5K", 176, cols / 256, dot_q5k, neon::dot_q5k, neon::dot4_q5k),
            ("Q6K", 210, cols / 256, dot_q6k, neon::dot_q6k, neon::dot4_q6k),
            ("IQ4XS", 136, cols / 256, dot_iq4xs, neon::dot_iq4xs, neon::dot4_iq4xs),
            ("IQ4NL", 18, cols / 32, dot_iq4nl, neon::dot_iq4nl, neon::dot4_iq4nl),
        ];
        for (idx, &(name, bb, nblk, scalar, n1, n4)) in cases.iter().enumerate() {
            let row = make_row(bb, nblk, idx as u8 + 1);
            let got4 = n4(&row, x4);
            for k in 0..4 {
                let want = scalar(&row, x4[k]);
                let got1 = n1(&row, x4[k]);
                assert_eq!(got1.to_bits(), want.to_bits(), "{name} dot1[{k}]: {got1} vs {want}");
                assert_eq!(got4[k].to_bits(), want.to_bits(), "{name} dot4[{k}]: {} vs {want}", got4[k]);
            }
        }
    }
}

