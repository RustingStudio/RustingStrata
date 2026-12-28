//! Q8_0 activation quantization, reusable scratch, and scalar/AVX2 dot & packed-tiling kernels
//! for `Q4_0`, `Q5_0`, and `Q8_0` weights (GGML quantization and x86 dot order, MIT License, ggml authors).

use super::signed_codes_dot;
use crate::quant::GgmlType;
use crate::weights::Tensor;
use half::f16;
use rayon::prelude::*;

/// Q8_0 activation block: one F16 scale for 32 signed values.
#[derive(Clone, Copy, Default)]
pub struct Q8O {
    pub(crate) qs: [i8; 32],
    pub(crate) d: f16,
}

/// Reusable scratch buffer for Q8_0 activation quantization across batched matmul calls.
#[derive(Default)]
pub struct Q8OScratch {
    buf: Vec<Q8O>,
    blocks_per_input: usize,
    count: usize,
}

impl Q8OScratch {
    pub fn new() -> Self { Self::default() }

    pub fn quantize(&mut self, inputs: &[&[f32]]) {
        if inputs.is_empty() {
            self.buf.clear();
            self.blocks_per_input = 0;
            self.count = 0;
            return;
        }
        let cols = inputs[0].len();
        debug_assert_eq!(cols % 32, 0);
        debug_assert!(inputs.iter().all(|x| x.len() == cols));
        let bpi = cols / 32;
        self.buf.resize(bpi * inputs.len(), Q8O::default());
        self.blocks_per_input = bpi;
        self.count = inputs.len();
        for (dst, &x) in self.buf.chunks_exact_mut(bpi).zip(inputs) {
            for (slot, chunk) in dst.iter_mut().zip(x.chunks_exact(32)) {
                *slot = quantize_q8o_block(chunk);
            }
        }
    }

    pub fn len(&self) -> usize { self.count }

    pub fn is_empty(&self) -> bool { self.count == 0 }

    pub fn blocks(&self, i: usize) -> &[Q8O] {
        let start = i * self.blocks_per_input;
        &self.buf[start..start + self.blocks_per_input]
    }
}

pub(crate) fn q8o_simd_enabled() -> bool {
    #[cfg(target_feature = "avx2")]
    {
        return *Q8O_SIMD;
    }
    #[cfg(not(target_feature = "avx2"))]
    false
}

/// Opt-in flag for Q8_0 activation dispatch in shared CPU MoE paths (`STRATA_Q8O=1`).
pub(crate) fn q8o_opt_in() -> bool {
    *Q8O_OPT_IN
}

static Q8O_OPT_IN: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("STRATA_Q8O").as_deref() == Ok("1"));

#[cfg(test)]
static Q8O_DISPATCH_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
pub(crate) fn q8o_dispatch_calls() -> usize {
    Q8O_DISPATCH_CALLS.load(std::sync::atomic::Ordering::Relaxed)
}

#[cfg(target_feature = "avx2")]
static Q8O_SIMD: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var_os("STRATA_SCALAR").is_none());

/// Quantize 32 `f32` values into one `Q8O` block using AVX2 when enabled, else scalar.
pub(crate) fn quantize_q8o_block(x: &[f32]) -> Q8O {
    debug_assert_eq!(x.len(), 32);
    #[cfg(target_feature = "avx2")]
    if *Q8O_SIMD { return avx2::quantize_q8o_block(x.try_into().unwrap()); }
    quantize_q8o_block_scalar(x)
}

/// Quantize 32 `f32` values into one `Q8O` block using the scalar path.
///
/// Aligns with the AVX2 contract (`avx2::quantize_q8o_block`) and `llama.cpp` x86
/// `quantize_row_q8_0` (`7b923e6`, `ggml/src/ggml-cpu/arch/x86/quants.c`):
/// - Stores `d = f16::from_f32(amax / 127.0)`.
/// - Uses the direct inverse `inv = 127.0 / amax`, or `0.0` when `amax == 0.0`.
/// - Rounds `v * inv` with IEEE 754 round-to-nearest-even (`round_ties_even()`),
///   matching `_mm256_round_ps::<_MM_FROUND_TO_NEAREST_INT>`, and clamps to `[-127, 127]`.
///
/// Intentional difference from ggml's scalar reference `quantize_row_q8_0_ref`
/// (`llama.cpp` `7b923e6`, `ggml/src/ggml-quants.c`), which computes `id = 1.0f / (amax / 127.0f)`
/// and rounds with `roundf()` (half-away-from-zero).
///
/// Supported activation range: finite values with `amax == 0.0` or finite `127.0 / amax`
/// (i.e. `amax >= 127.0 / f32::MAX`, ~3.73e-37). FP16 scale `d` underflows to `0.0` below
/// `amax / 127.0 < 2^-25` and overflows to `+inf` above `amax / 127.0 > f16::MAX` (~65504.0),
/// matching `avx2::quantize_q8o_block`. For non-zero blocks with `amax < 127.0 / f32::MAX`,
/// `127.0 / amax` overflows to `+inf` (here non-zero lanes clamp to `±127` and `0.0 * inf = NaN`
/// casts to `0`, while AVX2 `cvtps_epi32` overflow saturates to `-128`); in both paths `d`
/// underflows to `0.0`.
pub(crate) fn quantize_q8o_block_scalar(x: &[f32]) -> Q8O {
    debug_assert_eq!(x.len(), 32);
    let amax = x.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    let d = amax / 127.0;
    let inv = if amax == 0.0 { 0.0 } else { 127.0 / amax };
    let mut q = Q8O { qs: [0; 32], d: f16::from_f32(d) };
    for (dst, &v) in q.qs.iter_mut().zip(x) {
        *dst = (v * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    q
}

pub(crate) fn quantize_q8o_into(x: &[f32], out: &mut Vec<Q8O>) {
    debug_assert_eq!(x.len() % 32, 0);
    out.clear();
    out.extend(x.chunks_exact(32).map(quantize_q8o_block));
}

pub(crate) fn quantize_q8o(x: &[f32]) -> Vec<Q8O> {
    let mut out = Vec::with_capacity(x.len() / 32);
    quantize_q8o_into(x, &mut out);
    out
}

pub(crate) fn dot_q8o(ty: GgmlType, row: &[u8], x: &[Q8O]) -> f32 {
    #[cfg(test)]
    Q8O_DISPATCH_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    debug_assert_eq!(row.len(), x.len() * ty.block_bytes());
    #[cfg(target_feature = "avx2")]
    if *Q8O_SIMD {
        return match ty {
            GgmlType::Q4_0 => avx2::dot_q8o::<18>(row, x),
            GgmlType::Q5_0 => avx2::dot_q8o::<22>(row, x),
            GgmlType::Q8_0 => avx2::dot_q8o::<34>(row, x),
            GgmlType::IQ4NL => avx2::dot_iq4nl(row, x),
            _ => unreachable!("unexpected weight type for Q8_0 activations"),
        };
    }
    dot_q8o_scalar(ty, row, x)
}

pub(crate) fn dot_q8o_scalar(ty: GgmlType, row: &[u8], x: &[Q8O]) -> f32 {
    let mut sum = 0.0;
    for (block, activation) in row.chunks_exact(ty.block_bytes()).zip(x) {
        let mut codes = [0i16; 32];
        let mut scale = 0.0;
        let mut put = |i, q, d, _| { codes[i] = q; scale = d; };
        match ty {
            GgmlType::Q4_0 => crate::quant::unpack_q4_0(block, &mut put),
            GgmlType::Q5_0 => crate::quant::unpack_q5_0(block, &mut put),
            GgmlType::Q8_0 => crate::quant::unpack_q8_0(block, &mut put),
            GgmlType::IQ4NL => crate::quant::unpack_iq4nl(block, &mut put),
            _ => unreachable!("unexpected weight type for Q8_0 activations"),
        }
        let dot = signed_codes_dot(&codes, &activation.qs);
        sum += (scale * activation.d.to_f32()) * dot as f32;
    }
    sum
}

pub(crate) fn row_group_q8o_with_mode<'a>(
    ty: GgmlType,
    row: &[u8],
    out: &mut [f32],
    scale: f32,
    pack_all: bool,
    activation: impl Fn(usize) -> &'a [Q8O],
) {
    #[cfg(test)]
    Q8O_DISPATCH_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    #[cfg(target_feature = "avx2")]
    if *Q8O_SIMD {
        macro_rules! tile { ($bytes:literal) => {{
            let mut start = 0;
            let mut tiles = out.chunks_exact_mut(4);
            for dst in &mut tiles {
                let values = avx2::dotn_q8o::<$bytes, 4>(row, std::array::from_fn(|i| activation(start + i)));
                for (y, value) in dst.iter_mut().zip(values) { *y = value * scale; }
                start += 4;
            }
            // Keep packed-weight reuse for short groups and the tail tile.
            match tiles.into_remainder() {
                [a, b, c] => {
                    let [u, v, w] = avx2::dotn_q8o::<$bytes, 3>(row, std::array::from_fn(|i| activation(start + i)));
                    (*a, *b, *c) = (u * scale, v * scale, w * scale);
                }
                [a, b] => {
                    let [u, v] = avx2::dotn_q8o::<$bytes, 2>(row, [activation(start), activation(start + 1)]);
                    (*a, *b) = (u * scale, v * scale);
                }
                [a] => *a = avx2::dot_q8o::<$bytes>(row, activation(start)) * scale,
                [] => {}
                _ => unreachable!(),
            }
            return;
        }}; }
        match ty {
            GgmlType::Q4_0 => tile!(18),
            GgmlType::Q5_0 if pack_all => tile!(22),
            GgmlType::Q8_0 if pack_all => tile!(34),
            _ => {}
        }
    }
    let _ = pack_all;
    for (i, y) in out.iter_mut().enumerate() {
        *y = dot_q8o(ty, row, activation(i)) * scale;
    }
}

/// True when `t` can use Q8_0 activation kernels based purely on format and width.
pub(crate) fn ggml_uses_q8o(t: &Tensor) -> bool {
    matches!(t.ty, GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 | GgmlType::IQ4NL) && t.cols % 32 == 0
}

/// `y = t · x` for a single vector using Q8_0 activation quantization.
#[cfg(test)]
pub(crate) fn matvec_q8o(t: &Tensor, x: &[f32], y: &mut [f32]) {
    assert!(ggml_uses_q8o(t));
    assert_eq!(t.cols, x.len());
    assert_eq!(t.rows, y.len());
    let xq = quantize_q8o(x);
    matvec_q8o_cached(t, &xq, y);
}

fn matvec_q8o_cached(t: &Tensor, xq: &[Q8O], y: &mut [f32]) {
    let rb = t.row_bytes();
    y.par_chunks_mut(32).enumerate().for_each(|(c, ys)| {
        let mut k = 0;
        #[cfg(target_feature = "avx2")]
        if *Q8O_SIMD && t.ty != GgmlType::IQ4NL {
            while k + 4 <= ys.len() {
                let r = c * 32 + k;
                let rows = &t.data[r * rb..(r + 4) * rb];
                let v = match t.ty {
                    GgmlType::Q4_0 => avx2::dot4_rows_q8o::<18>(rows, rb, xq),
                    GgmlType::Q5_0 => avx2::dot4_rows_q8o::<22>(rows, rb, xq),
                    GgmlType::Q8_0 => avx2::dot4_rows_q8o::<34>(rows, rb, xq),
                    _ => unreachable!("unexpected weight type for Q8_0 activations"),
                };
                for j in 0..4 { ys[k + j] = v[j] * t.scale; }
                k += 4;
            }
        }
        while k < ys.len() {
            let r = c * 32 + k;
            ys[k] = dot_q8o(t.ty, &t.data[r * rb..(r + 1) * rb], xq) * t.scale;
            k += 1;
        }
    });
}

/// The Q8_1 contract used by CPU Q4_1 and Q5_1 has the same codes as Q8_0
/// and a separate half-precision scaled sum computed before rounding the scale.
pub(crate) fn matmul_q8a(t: &Tensor, inputs: &[&[f32]]) -> Vec<Vec<f32>> {
    let packed: Vec<Vec<_>> = inputs.iter().map(|input| input.chunks_exact(32).map(|v| {
        let q = quantize_q8o_block(v);
        let max = v.iter().map(|x| x.abs()).fold(0.0, f32::max);
        let sum: i32 = q.qs.iter().map(|&x| i32::from(x)).sum();
        (q, f16::from_f32((max / 127.0) * sum as f32).to_f32())
    }).collect()).collect();

    let mut out = vec![vec![0.0; t.rows]; packed.len()];
    let rb = t.row_bytes();
    out.par_iter_mut().zip(&packed).for_each(|(out, x)| {
        out.par_iter_mut().zip(t.data.par_chunks_exact(rb)).for_each(|(y, row)| {
            let mut acc = [0.0; 8];
            let mut offset = 0.0;
            for (block, (q, sum)) in row.chunks_exact(t.ty.block_bytes()).zip(x) {
                let mut dot = [0; 8];
                let mut d = 0.0;
                let mut m = 0.0;
                let emit = |i: usize, w: i16, scale, min| {
                    dot[i / 4] += i32::from(w) * i32::from(q.qs[i]);
                    d = scale;
                    m = min;
                };
                match t.ty {
                    GgmlType::Q4_1 => crate::quant::unpack_q4_1(block, emit),
                    GgmlType::Q5_1 => crate::quant::unpack_q5_1(block, emit),
                    _ => unreachable!("Q8_1 CPU projection requires Q4_1 or Q5_1"),
                }
                let scale = d * q.d.to_f32();
                for (a, dot) in acc.iter_mut().zip(dot) {
                    *a = scale.mul_add(dot as f32, *a);
                }
                offset += m * sum;
            }
            let a: [f32; 4] = std::array::from_fn(|i| acc[i] + acc[i + 4]);
            *y = (((a[0] + a[2]) + (a[1] + a[3])) + offset) * t.scale;
        });
    });
    out
}

/// Single-token activation quantization cache for one immutable input scope (`Q8_K` and/or `Q8_0`).
///
/// # Invariant
/// Every call sharing an `MvCache` must pass the exact same unchanged input slice
/// (same pointer, width, and bit-level contents). In debug builds, a content/pointer
/// fingerprint asserts this invariant on every reuse.
#[derive(Default)]
pub(crate) struct MvCache {
    pub(crate) q8k: std::cell::OnceCell<Vec<super::Q8K>>,
    q8o: std::cell::OnceCell<Vec<Q8O>>,
    #[cfg(debug_assertions)]
    fingerprint: std::cell::OnceCell<u64>,
}

impl MvCache {
    pub(crate) fn new() -> Self { Self::default() }

    #[inline]
    pub(crate) fn debug_check_input(&self, x: &[f32]) {
        #[cfg(debug_assertions)]
        {
            let fp = input_fingerprint(&[x]);
            let stored = *self.fingerprint.get_or_init(|| fp);
            debug_assert_eq!(stored, fp, "MvCache reused with different input data");
        }
        #[cfg(not(debug_assertions))]
        let _ = x;
    }

    /// Quantize `x` into `Q8O` once per `MvCache` scope and compute `y = t · x`.
    pub(crate) fn matvec_q8o(&self, t: &Tensor, x: &[f32], y: &mut [f32]) {
        assert!(ggml_uses_q8o(t));
        assert_eq!(t.cols, x.len());
        assert_eq!(t.rows, y.len());
        self.debug_check_input(x);
        let xq = self.q8o.get_or_init(|| quantize_q8o(x));
        matvec_q8o_cached(t, xq, y);
    }

    #[cfg(test)]
    pub(crate) fn q8o_ptr(&self) -> Option<*const Q8O> {
        self.q8o.get().map(Vec::as_ptr)
    }
}

/// One output vector per input. Quantize each input once.
pub fn matmul_q8o(t: &Tensor, inputs: &[&[f32]]) -> Vec<Vec<f32>> {
    matmul_q8o_with_mode(t, inputs, false)
}

/// `matmul_q8o` with packed-weight tiling enabled for `Q5_0` and `Q8_0` as well as `Q4_0`.
pub fn matmul_q8o_packed(t: &Tensor, inputs: &[&[f32]]) -> Vec<Vec<f32>> {
    matmul_q8o_with_mode(t, inputs, true)
}

/// Per-input activation quantization cache for one forward scope (`Q8_K` and/or `Q8_0`).
/// Owned by the caller alongside one immutable input slice so it is dropped at the end of that
/// layer/chunk scope — no global caches or thread-local memory retention.
///
/// # Invariant
/// Every call sharing an `MmCache` must pass the exact same unchanged input slices
/// (same batch length, width, and bit-level contents). In debug builds, a content/pointer
/// fingerprint asserts this invariant on every reuse.
#[derive(Default)]
pub(crate) struct MmCache {
    pub(crate) q8k: std::cell::OnceCell<Vec<Vec<super::Q8K>>>,
    q8o: std::cell::OnceCell<Q8OScratch>,
    #[cfg(debug_assertions)]
    fingerprint: std::cell::OnceCell<u64>,
}

#[cfg(debug_assertions)]
fn input_fingerprint(inputs: &[&[f32]]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mix = |h: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *h ^= u64::from(b);
            *h = h.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, &inputs.len().to_le_bytes());
    for row in inputs {
        mix(&mut h, &row.len().to_le_bytes());
        mix(&mut h, &(row.as_ptr() as usize).to_le_bytes());
        for &v in *row {
            mix(&mut h, &v.to_bits().to_le_bytes());
        }
    }
    h
}

impl MmCache {
    pub(crate) fn new() -> Self { Self::default() }

    #[inline]
    pub(crate) fn debug_check_inputs(&self, inputs: &[&[f32]]) {
        #[cfg(debug_assertions)]
        {
            let fp = input_fingerprint(inputs);
            let stored = *self.fingerprint.get_or_init(|| fp);
            debug_assert_eq!(stored, fp, "MmCache reused with different input data");
        }
        #[cfg(not(debug_assertions))]
        let _ = inputs;
    }

    /// Quantize `inputs` into `Q8O` once per `MmCache` scope and reuse across every projection
    /// sharing this exact unchanged input, batch length, and width.
    pub(crate) fn matmul_q8o_packed(&self, t: &Tensor, inputs: &[&[f32]]) -> Vec<Vec<f32>> {
        assert!(ggml_uses_q8o(t));
        if inputs.is_empty() { return Vec::new(); }
        assert!(inputs.iter().all(|x| x.len() == t.cols));
        self.debug_check_inputs(inputs);
        let scratch = self.q8o.get_or_init(|| {
            let mut s = Q8OScratch::new();
            s.quantize(inputs);
            s
        });
        assert_eq!(scratch.len(), inputs.len(), "MmCache reused with different batch length");
        assert_eq!(scratch.blocks_per_input * 32, t.cols, "MmCache reused with different input width");
        matmul_q8o_cached(t, scratch, true)
    }

    #[cfg(test)]
    pub(crate) fn q8o_buf_ptr(&self) -> Option<*const Q8O> {
        self.q8o.get().map(|s| s.buf.as_ptr())
    }
}

/// `matmul_q8o` using caller-owned reusable scratch storage.
pub fn matmul_q8o_with_scratch(
    t: &Tensor,
    inputs: &[&[f32]],
    scratch: &mut Q8OScratch,
    pack_all: bool,
) -> Vec<Vec<f32>> {
    assert!(ggml_uses_q8o(t));
    if inputs.is_empty() { return Vec::new(); }
    assert!(inputs.iter().all(|x| x.len() == t.cols));
    scratch.quantize(inputs);
    matmul_q8o_cached(t, scratch, pack_all)
}

fn matmul_q8o_cached(t: &Tensor, scratch: &Q8OScratch, pack_all: bool) -> Vec<Vec<f32>> {
    let n = scratch.len();
    if n == 0 { return Vec::new(); }
    assert_eq!(scratch.blocks_per_input * 32, t.cols);
    let rb = t.row_bytes();
    let mut by_row = vec![0.0; t.rows * n];
    by_row.par_chunks_mut(n).enumerate().for_each(|(r, dst)| {
        let row = &t.data[r * rb..(r + 1) * rb];
        row_group_q8o_with_mode(t.ty, row, dst, t.scale, pack_all, |i| scratch.blocks(i));
    });
    (0..n).map(|i| by_row.chunks_exact(n).map(|row| row[i]).collect()).collect()
}

fn matmul_q8o_with_mode(t: &Tensor, inputs: &[&[f32]], pack_all: bool) -> Vec<Vec<f32>> {
    let mut scratch = Q8OScratch::new();
    matmul_q8o_with_scratch(t, inputs, &mut scratch, pack_all)
}

#[cfg(target_feature = "avx2")]
mod avx2 {
    use super::super::{avx2::hsum, d16};
    use super::Q8O;
    use half::f16;
    use std::arch::x86_64::*;

    /// GGML's x86 Q8_0 quantization (MIT License, ggml authors).
    pub(super) fn quantize_q8o_block(x: &[f32; 32]) -> Q8O {
        unsafe {
            let values: [__m256; 4] = std::array::from_fn(|i| _mm256_loadu_ps(x.as_ptr().add(i * 8)));
            let sign = _mm256_set1_ps(-0.0);
            let abs = values.map(|v| _mm256_andnot_ps(sign, v));
            let max = abs[1..].iter().fold(abs[0], |m, &v| _mm256_max_ps(m, v));
            let max = _mm_max_ps(_mm256_extractf128_ps::<1>(max), _mm256_castps256_ps128(max));
            let max = _mm_max_ps(max, _mm_movehl_ps(max, max));
            let amax = _mm_cvtss_f32(_mm_max_ss(max, _mm_movehdup_ps(max)));
            let inv = _mm256_set1_ps(if amax == 0.0 { 0.0 } else { 127.0 / amax });
            let [a, b, c, d] = values.map(|v| {
                let scaled = _mm256_mul_ps(v, inv);
                _mm256_cvtps_epi32(_mm256_round_ps::<_MM_FROUND_TO_NEAREST_INT>(scaled))
            });
            let packed = _mm256_packs_epi16(_mm256_packs_epi32(a, b), _mm256_packs_epi32(c, d));
            // The packs operate on each 128-bit half independently.
            let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
            let mut block = Q8O { qs: [0; 32], d: f16::from_f32(amax / 127.0) };
            _mm256_storeu_si256(block.qs.as_mut_ptr().cast(), _mm256_permutevar8x32_epi32(packed, order));
            block
        }
    }

    #[inline(always)]
    unsafe fn unpack_nibbles(packed: &[u8]) -> __m256i { unsafe {
        let bytes = _mm_loadu_si128(packed[..16].as_ptr().cast());
        _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16::<4>(bytes), bytes), _mm256_set1_epi8(15))
    } }

    /// Expand the packed Q5 high bits to one bit in each byte.
    #[inline(always)]
    unsafe fn q5_high_bits(packed: [u8; 4]) -> __m256i { unsafe {
        let shuf = _mm256_set_epi64x(0x0303030303030303, 0x0202020202020202, 0x0101010101010101, 0);
        let bytes = _mm256_shuffle_epi8(_mm256_set1_epi32(i32::from_le_bytes(packed)), shuf);
        let mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfe);
        let set = _mm256_cmpeq_epi8(_mm256_or_si256(bytes, mask), _mm256_set1_epi32(-1));
        _mm256_and_si256(set, _mm256_set1_epi8(16))
    } }

    /// GGML's AVX2 order: eight four-product sums per block, accumulated with FMA before reduction.
    pub(super) fn dot_q8o<const BYTES: usize>(row: &[u8], x: &[Q8O]) -> f32 {
        dotn_q8o::<BYTES, 1>(row, [x])[0]
    }

    /// IQ4_NL pairs even and odd blocks into independent FMA accumulators.
    pub(super) fn dot_iq4nl(row: &[u8], x: &[Q8O]) -> f32 {
        unsafe {
            let table = _mm_loadu_si128(crate::quant::tables::KVALUES_IQ4NL.as_ptr().cast());
            let table = _mm256_broadcastsi128_si256(table);
            let mut acc = [_mm256_setzero_ps(); 2];
            let paired = x.len() / 2 * 2;
            for (i, (block, y)) in row.chunks_exact(18).zip(x).take(paired).enumerate() {
                let w = _mm256_shuffle_epi8(table, unpack_nibbles(&block[2..]));
                let q = _mm256_loadu_si256(y.qs.as_ptr().cast());
                let dot = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(q, w)),
                    _mm256_set1_epi16(1),
                );
                let d = _mm256_set1_ps(d16(block) * y.d.to_f32());
                acc[i % 2] = _mm256_fmadd_ps(d, _mm256_cvtepi32_ps(dot), acc[i % 2]);
            }
            hsum(_mm256_add_ps(acc[0], acc[1]))
                + super::dot_q8o_scalar(crate::quant::GgmlType::IQ4NL, &row[paired * 18..], &x[paired..])
        }
    }

    /// Four weight rows against one activation: loads each activation block once across 4 rows.
    pub(super) fn dot4_rows_q8o<const BYTES: usize>(rows: &[u8], rb: usize, x: &[Q8O]) -> [f32; 4] {
        const { assert!(matches!(BYTES, 18 | 22 | 34)); }
        debug_assert_eq!(rows.len(), 4 * rb);
        debug_assert_eq!(rb, x.len() * BYTES);
        unsafe {
            let mut acc = [_mm256_setzero_ps(); 4];
            for (bi, y) in x.iter().enumerate() {
                let q = _mm256_loadu_si256(y.qs.as_ptr().cast());
                let xd = y.d.to_f32();
                for (r, sum) in acc.iter_mut().enumerate() {
                    let block = &rows[r * rb + bi * BYTES..r * rb + (bi + 1) * BYTES];
                    let w = if BYTES == 18 {
                        _mm256_sub_epi8(unpack_nibbles(&block[2..]), _mm256_set1_epi8(8))
                    } else if BYTES == 22 {
                        let low = unpack_nibbles(&block[6..]);
                        let high = q5_high_bits(block[2..6].try_into().unwrap());
                        _mm256_sub_epi8(_mm256_or_si256(low, high), _mm256_set1_epi8(16))
                    } else {
                        _mm256_loadu_si256(block[2..].as_ptr().cast())
                    };
                    let abs_w = _mm256_abs_epi8(w);
                    let signed_q = _mm256_sign_epi8(q, w);
                    #[cfg(target_feature = "avxvnni")]
                    let sums = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), abs_w, signed_q);
                    #[cfg(not(target_feature = "avxvnni"))]
                    let sums = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, signed_q), _mm256_set1_epi16(1));
                    let scale = _mm256_set1_ps(d16(block) * xd);
                    *sum = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(sums), *sum);
                }
            }
            acc.map(|v| hsum(v))
        }
    }

    /// Unpack each weight block once for the tile. Each input keeps its own
    /// activation scale and eight-lane accumulator across all blocks.
    pub(super) fn dotn_q8o<const BYTES: usize, const N: usize>(row: &[u8], xs: [&[Q8O]; N]) -> [f32; N] {
        const { assert!(matches!(BYTES, 18 | 22 | 34)); }
        debug_assert!(xs.iter().all(|x| row.len() == x.len() * BYTES));
        unsafe {
            let mut acc = [_mm256_setzero_ps(); N];
            for (bi, block) in row.chunks_exact(BYTES).enumerate() {
                let w = if BYTES == 18 {
                    _mm256_sub_epi8(unpack_nibbles(&block[2..]), _mm256_set1_epi8(8))
                } else if BYTES == 22 {
                    let low = unpack_nibbles(&block[6..]);
                    let high = q5_high_bits(block[2..6].try_into().unwrap());
                    _mm256_sub_epi8(_mm256_or_si256(low, high), _mm256_set1_epi8(16))
                } else {
                    _mm256_loadu_si256(block[2..].as_ptr().cast())
                };
                let abs_w = _mm256_abs_epi8(w);
                let weight_scale = d16(block);
                for (sum, x) in acc.iter_mut().zip(xs) {
                    let y = &x[bi];
                    let q = _mm256_loadu_si256(y.qs.as_ptr().cast());
                    let signed_q = _mm256_sign_epi8(q, w);
                    #[cfg(target_feature = "avxvnni")]
                    let sums = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), abs_w, signed_q);
                    #[cfg(not(target_feature = "avxvnni"))]
                    let sums = _mm256_madd_epi16(_mm256_maddubs_epi16(abs_w, signed_q), _mm256_set1_epi16(1));
                    let scale = _mm256_set1_ps(weight_scale * y.d.to_f32());
                    *sum = _mm256_fmadd_ps(scale, _mm256_cvtepi32_ps(sums), *sum);
                }
            }
            acc.map(|v| hsum(v))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8o_activations_and_partial_rows() {
        let mut first = [0.0; 32];
        first[0] = 1.0;
        first[1] = -1.0;
        first[2] = 0.5;
        let q = quantize_q8o_block_scalar(&first);
        assert_eq!(&q.qs[..3], &[127, -127, 64]);
        assert_eq!(q.d, f16::from_f32(1.0 / 127.0));
        let input: Vec<_> = (0..896).map(|i| ((i * 13 % 101) as f32 - 50.0) / 51.0).collect();
        let xq = quantize_q8o(&input);
        assert_eq!(xq.len(), 28);
        for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0] {
            let mut row: Vec<u8> = (0..ty.row_bytes(896)).map(|i| (i * 37 % 251) as u8).collect();
            for block in row.chunks_exact_mut(ty.block_bytes()) {
                block[..2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
            }
            let mut weights = vec![0.0; 896];
            crate::quant::dequant_row(ty, &row, &mut weights);
            let want: f64 = weights.iter().enumerate().map(|(i, &w)| {
                f64::from(w) * f64::from(xq[i / 32].d.to_f32()) * f64::from(xq[i / 32].qs[i % 32])
            }).sum();
            for got in [dot_q8o(ty, &row, &xq), dot_q8o_scalar(ty, &row, &xq)] {
                assert!((f64::from(got) - want).abs() < 1e-5 * want.abs().max(1.0));
            }
        }
    }

    #[test]
    fn row_group_q8o_q4_q5_q8_packed_tiles_match_single_dot() {
        let cols = 896usize;
        let inputs: Vec<Vec<Q8O>> = (0..5).map(|j| {
            quantize_q8o(&(0..cols).map(|i| ((i * 19 + j * 31) % 97) as f32 / 37.0 - 1.0).collect::<Vec<_>>())
        }).collect();
        let scale = 1.125;
        for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0] {
            let mut row: Vec<u8> = (0..ty.row_bytes(cols as u64)).map(|i| (i * 41 + 7) as u8).collect();
            for (i, block) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                block[..2].copy_from_slice(&f16::from_f32((i as f32 - 9.0) / 800.0).to_le_bytes());
            }
            let single: Vec<f32> = inputs.iter().map(|xq| dot_q8o(ty, &row, xq) * scale).collect();
            for count in 1..=5 {
                let mut got = vec![0.0; count];
                row_group_q8o_with_mode(ty, &row, &mut got, scale, true, |i| &inputs[i]);
                for i in 0..count {
                    assert_eq!(got[i].to_bits(), single[i].to_bits(), "{} count {count} item {i}", ty.name());
                }
            }
        }
    }

    #[test]
    fn matvec_q8o_matches_dot_q8o_bits() {
        let (rows, cols) = (9usize, 896usize);
        let x: Vec<f32> = (0..cols).map(|i| ((i * 19 + 3) % 97) as f32 / 37.0 - 1.0).collect();
        let xq = quantize_q8o(&x);
        for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0] {
            let rb = ty.row_bytes(cols as u64);
            let mut data: Vec<u8> = (0..rows * rb).map(|i| (i * 41 + 7) as u8).collect();
            for (i, block) in data.chunks_exact_mut(ty.block_bytes()).enumerate() {
                block[..2].copy_from_slice(&f16::from_f32((i as f32 - 9.0) / 800.0).to_le_bytes());
            }
            let t = Tensor { ty, cols, rows, data: &data, scale: 1.25 };
            let mut y = vec![0.0; rows];
            matvec_q8o(&t, &x, &mut y);
            for r in 0..rows {
                let want = dot_q8o(ty, &data[r * rb..(r + 1) * rb], &xq) * t.scale;
                assert_eq!(y[r].to_bits(), want.to_bits(), "{} row {r}", ty.name());
            }
        }
    }

    #[test]
    fn mv_cache_reuses_q8o_and_populates_q8k_independently() {
        let (rows, cols) = (5usize, 256usize);
        let mk_data = |ty: GgmlType| {
            let mut data: Vec<u8> = (0..rows * ty.row_bytes(cols as u64)).map(|i| (i * 41 + 7) as u8).collect();
            for block in data.chunks_exact_mut(ty.block_bytes()) {
                block[..2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
            }
            data
        };
        let d_q4 = mk_data(GgmlType::Q4_0);
        let d_q8 = mk_data(GgmlType::Q8_0);
        let t_q4 = Tensor { ty: GgmlType::Q4_0, cols, rows, data: &d_q4, scale: 1.0 };
        let t_q8 = Tensor { ty: GgmlType::Q8_0, cols, rows, data: &d_q8, scale: 1.25 };
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.13).sin()).collect();
        let mut y_q4 = vec![0.0; rows];
        let mut y_q8 = vec![0.0; rows];
        let mut ref_q4 = vec![0.0; rows];
        let mut ref_q8 = vec![0.0; rows];
        let cache = MvCache::new();
        assert!(cache.q8o_ptr().is_none() && cache.q8k.get().is_none());
        cache.matvec_q8o(&t_q4, &x, &mut y_q4);
        let ptr1 = cache.q8o_ptr().expect("q8o should be populated");
        assert!(cache.q8k.get().is_none(), "q8o must not populate q8k");
        cache.matvec_q8o(&t_q8, &x, &mut y_q8);
        assert_eq!(cache.q8o_ptr(), Some(ptr1), "q8o buffer must be reused across projections");
        matvec_q8o(&t_q4, &x, &mut ref_q4);
        matvec_q8o(&t_q8, &x, &mut ref_q8);
        assert_eq!(y_q4, ref_q4);
        assert_eq!(y_q8, ref_q8);
        let _ = cache.q8k.get_or_init(|| super::super::quantize_q8k(&x));
        assert_eq!(cache.q8o_ptr(), Some(ptr1));
        assert!(cache.q8k.get().is_some());
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "MvCache reused with different input data")]
    fn mv_cache_rejects_mutated_input_in_debug() {
        let (rows, cols) = (2usize, 64usize);
        let data = vec![0u8; rows * GgmlType::Q8_0.row_bytes(cols as u64)];
        let t = Tensor { ty: GgmlType::Q8_0, cols, rows, data: &data, scale: 1.0 };
        let mut x = vec![1.0f32; cols];
        let mut y = vec![0.0f32; rows];
        let cache = MvCache::new();
        cache.matvec_q8o(&t, &x, &mut y);
        x[0] = -1.0;
        cache.matvec_q8o(&t, &x, &mut y);
    }

    #[test]
    fn mm_cache_reuses_q8o_and_populates_q8k_independently() {
        let (rows, cols) = (4usize, 256usize);
        let mk_data = |ty: GgmlType| {
            let mut data: Vec<u8> = (0..rows * ty.row_bytes(cols as u64)).map(|i| (i * 37 + 11) as u8).collect();
            for block in data.chunks_exact_mut(ty.block_bytes()) {
                block[..2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
            }
            data
        };
        let d_q4 = mk_data(GgmlType::Q4_0);
        let d_q8 = mk_data(GgmlType::Q8_0);
        let t_q4 = Tensor { ty: GgmlType::Q4_0, cols, rows, data: &d_q4, scale: 1.0 };
        let t_q8 = Tensor { ty: GgmlType::Q8_0, cols, rows, data: &d_q8, scale: 1.25 };
        let a: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).sin()).collect();
        let b: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.07).cos()).collect();
        let refs = [a.as_slice(), b.as_slice()];

        let cache = MmCache::new();
        assert!(cache.q8o_buf_ptr().is_none() && cache.q8k.get().is_none());
        let y_q4 = cache.matmul_q8o_packed(&t_q4, &refs);
        let ptr1 = cache.q8o_buf_ptr().expect("q8o should be populated");
        assert!(cache.q8k.get().is_none(), "q8o must not populate q8k");
        let y_q8 = cache.matmul_q8o_packed(&t_q8, &refs);
        assert_eq!(cache.q8o_buf_ptr(), Some(ptr1), "q8o buffer must be reused across projections");
        assert_eq!(y_q4, matmul_q8o_packed(&t_q4, &refs));
        assert_eq!(y_q8, matmul_q8o_packed(&t_q8, &refs));

        // Mixed format: populating q8k independently on the same MmCache must leave q8o untouched.
        let _ = cache.q8k.get_or_init(|| refs.iter().map(|x| super::super::quantize_q8k(x)).collect());
        assert_eq!(cache.q8o_buf_ptr(), Some(ptr1));
        assert!(cache.q8k.get().is_some());
    }

    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "MmCache reused with different input data")]
    fn mm_cache_rejects_mutated_input_in_debug() {
        let (rows, cols) = (2usize, 64usize);
        let data = vec![0u8; rows * GgmlType::Q8_0.row_bytes(cols as u64)];
        let t = Tensor { ty: GgmlType::Q8_0, cols, rows, data: &data, scale: 1.0 };
        let mut a = vec![1.0f32; cols];
        let b = vec![2.0f32; cols];
        let cache = MmCache::new();
        let _ = cache.matmul_q8o_packed(&t, &[a.as_slice(), b.as_slice()]);
        a[0] = -1.0;
        let _ = cache.matmul_q8o_packed(&t, &[a.as_slice(), b.as_slice()]);
    }

    #[test]
    fn q8o_scratch_reuses_buffer_across_calls() {
        let (rows, cols) = (4usize, 896usize);
        let ty = GgmlType::Q4_0;
        let mut data: Vec<u8> = (0..rows * ty.row_bytes(cols as u64)).map(|i| (i * 29 + 5) as u8).collect();
        for block in data.chunks_exact_mut(ty.block_bytes()) {
            block[..2].copy_from_slice(&f16::from_f32(0.02).to_le_bytes());
        }
        let t = Tensor { ty, cols, rows, data: &data, scale: 1.0 };
        let a: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.1).sin()).collect();
        let b: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.13).cos()).collect();
        let mut scratch = Q8OScratch::new();
        let out1 = matmul_q8o_with_scratch(&t, &[&a, &b], &mut scratch, true);
        let ptr1 = scratch.buf.as_ptr();
        let out2 = matmul_q8o_with_scratch(&t, &[&a], &mut scratch, true);
        assert_eq!(scratch.buf.as_ptr(), ptr1, "scratch should reuse its allocation");
        assert_eq!(out1[0], out2[0]);
    }

    #[test]
    fn q8o_high_amplitude_activations_match_dequantized_reference() {
        let (rows, cols) = (4usize, 896usize);
        let a: Vec<f32> = (0..cols).map(|i| {
            let phase = ((i * 23) % 97) as f32 / 48.5 - 1.0;
            phase * 3.0e5
        }).collect();
        let b: Vec<f32> = (0..cols).map(|i| {
            let phase = ((i * 41 + 7) % 89) as f32 / 44.5 - 1.0;
            phase * 2.5e5
        }).collect();
        for ty in [GgmlType::Q4_0, GgmlType::Q5_0, GgmlType::Q8_0] {
            let rb = ty.row_bytes(cols as u64);
            let mut data: Vec<u8> = (0..rows * rb).map(|i| (i * 47 + 13) as u8).collect();
            for block in data.chunks_exact_mut(ty.block_bytes()) {
                block[..2].copy_from_slice(&f16::from_f32(0.025).to_le_bytes());
            }
            let t = Tensor { ty, cols, rows, data: &data, scale: 1.25 };
            let got = matmul_q8o_packed(&t, &[&a, &b]);
            for (j, act) in [&a, &b].iter().enumerate() {
                let xq = quantize_q8o(act);
                for r in 0..rows {
                    let mut w = vec![0.0; cols];
                    crate::quant::dequant_row(ty, &data[r * rb..(r + 1) * rb], &mut w);
                    // Independent f64 reference against quantized Q8_0 activation and against raw f32 activation.
                    let want_q: f64 = w.iter().enumerate().map(|(i, &wv)| {
                        f64::from(wv) * f64::from(xq[i / 32].d.to_f32()) * f64::from(xq[i / 32].qs[i % 32])
                    }).sum::<f64>() * f64::from(t.scale);
                    let want_f32: f64 = w.iter().zip(act.iter()).map(|(&wv, &xv)| f64::from(wv) * f64::from(xv)).sum::<f64>()
                        * f64::from(t.scale);
                    let l1_bound: f64 = w.iter().zip(act.iter()).map(|(&wv, &xv)| (f64::from(wv) * f64::from(xv)).abs()).sum::<f64>()
                        * f64::from(t.scale);
                    assert!((f64::from(got[j][r]) - want_q).abs() <= 1e-4 * want_q.abs().max(1.0), "{} row {r}", ty.name());
                    assert!((f64::from(got[j][r]) - want_f32).abs() <= 0.01 * l1_bound.max(1.0), "{} raw {r}", ty.name());
                }
            }
        }
    }

    #[test]
    fn q8o_scalar_rounds_to_even_and_uses_direct_inverse() {
        // Matches llama.cpp x86 quantize_row_q8_0 (7b923e6), intentionally differing from
        // ggml's scalar quantize_row_q8_0_ref (which uses 1.0f / (amax / 127.0f) and roundf).
        let mut ties = [0.0f32; 32];
        ties[..11].copy_from_slice(&[127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 4.5, -4.5]);
        let q = quantize_q8o_block_scalar(&ties);
        assert_eq!(&q.qs[..11], &[127, 0, 0, 2, -2, 2, -2, 4, -4, 4, -4]);
        assert!(q.qs[11..].iter().all(|&v| v == 0));
        assert_eq!(q.d.to_bits(), f16::ONE.to_bits());

        // 127 / amax lands exactly on 1.5 (-> 2 under ties-to-even); 1 / (amax / 127) lands just below (-> 1).
        let mut boundary = [0.0f32; 32];
        boundary[0] = f32::from_bits(0x3d8c4623);
        boundary[31] = f32::from_bits(0x3a541157);
        assert_eq!(quantize_q8o_block_scalar(&boundary).qs[31], 2);

        for zero in [[0.0f32; 32], [-0.0f32; 32]] {
            let zq = quantize_q8o_block_scalar(&zero);
            assert_eq!(zq.qs, [0; 32]);
            assert_eq!(zq.d.to_bits(), f16::ZERO.to_bits());
        }
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn q8o_avx2_rounds_to_even_and_uses_direct_inverse() {
        let mut values = std::array::from_fn(|i| i as f32 - 12.0);
        values[..5].copy_from_slice(&[127.0, 2.5, -2.5, 3.5, -3.5]);
        let q = avx2::quantize_q8o_block(&values);
        let qs = quantize_q8o_block_scalar(&values);
        assert_eq!(&q.qs[..5], &[127, 2, -2, 4, -4]);
        assert_eq!(&q.qs[5..], &values[5..].iter().map(|&v| v as i8).collect::<Vec<_>>());
        assert_eq!(q.d, f16::ONE);
        assert_eq!(qs.qs, q.qs);
        assert_eq!(qs.d.to_bits(), q.d.to_bits());

        // 127 / amax lands exactly on 1.5; 1 / (amax / 127) lands just below it.
        values.fill(0.0);
        values[0] = f32::from_bits(0x3d8c4623);
        values[31] = f32::from_bits(0x3a541157);
        assert_eq!(avx2::quantize_q8o_block(&values).qs[31], 2);
        assert_eq!(quantize_q8o_block_scalar(&values).qs[31], 2);
        let zero = avx2::quantize_q8o_block(&[0.0; 32]);
        assert_eq!(zero.qs, [0; 32]);
        assert_eq!(zero.d, f16::ZERO);
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn q8o_scalar_matches_avx2_contract() {
        let assert_same = |label: &str, block: &[f32; 32]| {
            let s = quantize_q8o_block_scalar(block);
            let v = avx2::quantize_q8o_block(block);
            assert_eq!(s.d.to_bits(), v.d.to_bits(), "{label}: FP16 scale mismatch");
            assert_eq!(s.qs, v.qs, "{label}: quantized lanes mismatch");
        };

        // Positive and negative half-integer ties.
        let mut ties = [0.0f32; 32];
        ties[..11].copy_from_slice(&[127.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 4.5, -4.5]);
        assert_same("ties", &ties);
        // Zero and negative-zero blocks.
        assert_same("pos_zero", &[0.0f32; 32]);
        assert_same("neg_zero", &[-0.0f32; 32]);

        // Mixed amplitudes across subnormal-scale, normal, high-amplitude, and overflowing-scale finite inputs.
        for amp in [1e-30f32, 1e-6, 1e-2, 1.0, 1e3, 3e5, 1e8] {
            let block: [f32; 32] = std::array::from_fn(|i| {
                (((i * 17 + 3) % 255) as f32 / 127.0 - 1.0) * amp
            });
            assert_same("mixed_amp", &block);
        }

        // 896-column input (28 blocks): zero, negative zero, ties, direct-inverse boundary, and mixed amplitudes.
        let mut input = vec![0.0f32; 896];
        input[32..64].fill(-0.0);
        input[64..75].copy_from_slice(&ties[..11]);
        input[96] = f32::from_bits(0x3d8c4623);
        input[127] = f32::from_bits(0x3a541157);
        let amps = [1e-6f32, 1e-2, 1.0, 1e3, 3e5];
        for (bi, chunk) in input[128..].chunks_exact_mut(32).enumerate() {
            let amp = amps[bi % amps.len()];
            for (i, dst) in chunk.iter_mut().enumerate() {
                let sign = if (bi + i) % 2 == 0 { 1.0 } else { -1.0 };
                *dst = sign * (((bi * 31 + i * 19 + 5) % 255) as f32 / 127.0) * amp;
            }
        }
        for (bi, chunk) in input.chunks_exact(32).enumerate() {
            let block: &[f32; 32] = chunk.try_into().unwrap();
            assert_same(&format!("cols896_b{bi}"), block);
        }
    }

    #[cfg(target_feature = "avx2")]
    #[test]
    fn q8o_avx2_matches_ggml_accumulation_order() {
        let cols = 896;
        let input: Vec<Q8O> = (0..cols as usize / 32).map(|b| Q8O {
            qs: std::array::from_fn(|i| (((i * 29 + b * 17) % 255) as i16 - 127) as i8),
            d: f16::from_f32((b as f32 + 1.0) / 700.0),
        }).collect();
        // FP32 bit patterns from llama.cpp's x86 dot kernels (build 7b923e6).
        for (ty, expected) in [(GgmlType::Q4_0, 0x3fcef0d4), (GgmlType::Q5_0, 0xc0284a74), (GgmlType::Q8_0, 0x417d1ed0)] {
            let mut row: Vec<u8> = (0..ty.row_bytes(cols)).map(|i| (i * 37 + 17) as u8).collect();
            for (i, block) in row.chunks_exact_mut(ty.block_bytes()).enumerate() {
                let d = f16::from_f32((i as f32 - 11.0) / 1200.0);
                block[..2].copy_from_slice(&d.to_le_bytes());
            }
            let got = match ty {
                GgmlType::Q4_0 => avx2::dot_q8o::<18>(&row, &input),
                GgmlType::Q5_0 => avx2::dot_q8o::<22>(&row, &input),
                GgmlType::Q8_0 => avx2::dot_q8o::<34>(&row, &input),
                _ => unreachable!(),
            };
            assert_eq!(got.to_bits(), expected, "{}", ty.name());
        }
    }
}
