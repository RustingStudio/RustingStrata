//! Decode attention on the CPU for KV caches in host RAM (`STRATA_KV_HOST`). The GPU copies the queries and
//! positions into mapped pinned memory, a stream host function runs this over the cache rows (the CPU reads RAM
//! far faster than the GPU does over PCIe), and `attn_merge` turns the one split per head into the output.
use rayon::prelude::*;

/// Pointers are host addresses of mapped pinned memory (the same as their device addresses under UVA).
pub struct HostAttn {
    pub q: usize, pub step: usize, pub part: usize, pub kc: usize, pub vc: usize,
    pub nh: usize, pub nkv: usize, pub hd: usize, pub nt: usize, pub scale: f32, pub mode: u32,
}

/// Mapped pinned ranges whose device address differs from their host one: drivers without UVA. Empty under
/// UVA, where `register_mapped` records nothing and `dev_to_host` is the identity.
static MAPPED: std::sync::Mutex<Vec<(u64, u64, usize)>> = std::sync::Mutex::new(Vec::new());

/// Record that the device address `dev` maps the host address `host` for `len` bytes.
pub fn register_mapped(dev: u64, host: u64, len: usize) {
    if dev == host { return; }
    let mut m = MAPPED.lock().unwrap();
    match m.iter_mut().find(|e| e.0 == dev) {
        Some(e) => *e = (dev, host, len),
        None => m.push((dev, host, len)),
    }
}

/// A device address of mapped pinned memory as its host address (the identity when nothing is registered).
fn dev_to_host(a: usize) -> usize {
    let m = MAPPED.lock().unwrap();
    for &(d, h, n) in m.iter() {
        if a >= d as usize && a < d as usize + n { return h as usize + (a - d as usize); }
    }
    a
}

const CHUNK: usize = 1024;

fn row_bytes(mode: u32, hd: usize) -> usize {
    match mode { 0 => 2 * hd, 1 => hd + hd / 16, _ => hd / 2 + hd / 16 }
}

/// Dequantize a cache row. q4 comes out permuted inside each 32-value block (the 16 low nibbles, then the 16
/// high ones: values 0 2 4 .. 30, then 1 3 .. 31), which keeps the unpacking contiguous; `perm` maps a value index
/// to its place, and the queries and outputs use the same order.
#[inline(always)]
fn deq(mode: u32, r: &[u8], hd: usize, out: &mut [f32]) {
    match mode {
        0 => for (o, c) in out[..hd].iter_mut().zip(r.chunks_exact(2)) { *o = half::f16::from_le_bytes([c[0], c[1]]).to_f32(); },
        1 => for b in 0..hd / 32 {
            let d = half::f16::from_le_bytes([r[hd + 2 * b], r[hd + 2 * b + 1]]).to_f32();
            let src: &[u8; 32] = r[b * 32..b * 32 + 32].try_into().unwrap();
            let dst: &mut [f32; 32] = (&mut out[b * 32..b * 32 + 32]).try_into().unwrap();
            for i in 0..32 { dst[i] = (src[i] as i8) as f32 * d; }
        },
        _ => for b in 0..hd / 32 {
            let d = half::f16::from_le_bytes([r[hd / 2 + 2 * b], r[hd / 2 + 2 * b + 1]]).to_f32();
            let src: &[u8; 16] = r[b * 16..b * 16 + 16].try_into().unwrap();
            let dst: &mut [f32; 32] = (&mut out[b * 32..b * 32 + 32]).try_into().unwrap();
            for i in 0..16 {
                dst[i] = ((src[i] & 15) as f32 - 8.0) * d;
                dst[16 + i] = ((src[i] >> 4) as f32 - 8.0) * d;
            }
        },
    }
}

#[inline(always)]
fn perm(mode: u32, i: usize) -> usize {
    if mode == 2 { let (b, w) = (i / 32, i % 32); b * 32 + if w % 2 == 0 { w / 2 } else { 16 + w / 2 } } else { i }
}

#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 64 lanes: four independent AVX-512 accumulators, so the FMAs do not wait on each other.
    let mut s = [0f32; 16];
    for (x, y) in a.chunks_exact(16).zip(b.chunks_exact(16)) { for i in 0..16 { s[i] += x[i] * y[i]; } }
    s.iter().sum()
}

/// e^x for x <= 0 (softmax weights), ~1e-7 relative error, branch-free so loops over it vectorize.
#[inline(always)]
fn fexp(x: f32) -> f32 {
    let x = x.max(-87.0);
    let t = x * std::f32::consts::LOG2_E;
    let fi = t.floor();
    let f = t - fi;
    let p = 1.0 + f * (0.693_147_2 + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * (0.001_333_355_8 + f * 0.000_154_035_3)))));
    f32::from_bits(((fi as i32 + 127) << 23) as u32) * p
}

/// Opt-in fast AVX2+FMA+F16C path for Q8 host KV (`STRATA_HA_Q8_FAST=1`): uses 8-lane FMA, tiled V
/// accumulation, and a `-88` softmax zero-cutoff (skipping DRAM V reads for zero weights), so outputs
/// can differ in the last bits from `chunk_generic`. Off by default so `STRATA_KV_HOST` stays bit-exact.
fn q8_fast_enabled() -> bool {
    std::env::var_os("STRATA_HA_Q8_FAST").is_some_and(|v| v != "0")
}

fn fast_q8_supported(a: &HostAttn) -> bool {
    #[cfg(target_arch = "x86_64")]
    return a.mode == 1 && a.hd == 256 && (1..=4).contains(&a.nt)
        && a.nkv > 0 && a.nh % a.nkv == 0 && matches!(a.nh / a.nkv, 1 | 2 | 4 | 6 | 8)
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c");
    #[cfg(not(target_arch = "x86_64"))]
    { let _ = a; false }
}

/// (max, sum, acc[nh * hd] in `perm` order) of positions `p0..p1` for one token; `q` is in `perm` order.
/// All `nt` tokens at once (each cache row is read once for all of them): `q` is [token][head][hd], token t sees
/// positions up to `lim[t]`; results are [token][head within the tile]. Only the
/// fast Q8 path takes a subset of the query heads.
fn chunk(a: &HostAttn, q: &[f32], lim: &[usize], p0: usize, p1: usize, q8_fast: bool, heads: std::ops::Range<usize>) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    #[cfg(target_arch = "x86_64")]
    if q8_fast && fast_q8_supported(a) {
        let grp = (a.nh / a.nkv).min(heads.len());
        macro_rules! go8 { ($($g:literal),*; $($t:literal),*) => { go8!(@g [$($g),*] [$($t),*]) };
            (@g [$($g:literal),*] $ts:tt) => { match grp { $( $g => go8!(@t $g $ts), )* _ => None } };
            (@t $g:literal [$($t:literal),*]) => { match lim.len() { $( $t => Some(unsafe { avx2::chunk_q8::<$g, $t>(a, q, lim, p0, p1, heads) }), )* _ => None } };
        }
        if let Some(r) = go8!(1, 2, 4, 6, 8; 1, 2, 3, 4) { return r; }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (q8_fast, heads);
    #[cfg(target_arch = "x86_64")]
    if a.mode == 2 && a.hd % 32 == 0 && std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
        let grp = a.nh / a.nkv;
        macro_rules! go { ($($g:literal),*; $($t:literal),*) => { go!(@g [$($g),*] [$($t),*]) };
            (@g [$($g:literal),*] $ts:tt) => { match grp { $( $g => go!(@t $g $ts), )* _ => None } };
            (@t $g:literal [$($t:literal),*]) => { match lim.len() { $( $t => Some(unsafe { avx512::chunk_q4::<$g, $t>(a, q, lim, p0, p1) }), )* _ => None } };
        }
        if let Some(r) = go!(1, 2, 4, 6, 8; 1, 2, 3, 4) { return r; }
    }
    chunk_generic(a, q, lim, p0, p1)
}

fn softmax_rows(sc: &mut [f32], nh: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let mut m = vec![f32::NEG_INFINITY; nh];
    let mut l = vec![0f32; nh];
    for h in 0..nh {
        let s = &mut sc[h * n..(h + 1) * n];
        m[h] = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mh = m[h];
        if mh == f32::NEG_INFINITY { s.fill(0.0); continue; }
        let mut sum = 0.0;
        for x in s.iter_mut() { *x = fexp(*x - mh); sum += *x; }
        l[h] = sum;
    }
    (m, l)
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use super::*;
    use std::arch::x86_64::*;

    /// The 32 values of q4 block `b` of row `r`, scaled: (low nibbles = even values, high = odd), as `perm` orders them.
    #[inline(always)]
    unsafe fn blk(r: *const u8, hd: usize, b: usize) -> (__m512, __m512) {
        unsafe {
            let d = _mm512_set1_ps(half::f16::from_bits((r.add(hd / 2 + 2 * b) as *const u16).read_unaligned()).to_f32());
            let x = _mm512_cvtepu8_epi32(_mm_loadu_si128(r.add(16 * b) as *const __m128i));
            let e = _mm512_set1_ps(8.0);
            let lo = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(x, _mm512_set1_epi32(15))), e);
            let hi = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32::<4>(x)), e);
            (_mm512_mul_ps(lo, d), _mm512_mul_ps(hi, d))
        }
    }

    /// K scores with int8 dot products (VNNI `vpdpbusd`, 64 products an instruction): the queries quantized to int8
    /// per 32-value block (as llama.cpp's q8_0 activations), the cache nibbles as unsigned bytes, and the -8 offset
    /// folded in through each block's query sum. head_dim 256 (8 blocks: 4 vectors of 2 blocks, 8 f16 scales).
    #[target_feature(enable = "avx512f,avx512bw,avx512vnni,f16c,avx2")]
    unsafe fn kscores_vnni<const G: usize, const T: usize>(a: &HostAttn, q: &[f32], lim: &[usize], p0: usize, p1: usize, sc: &mut [f32]) {
        let (nh, nkv, hd) = (a.nh, a.nkv, a.hd);
        let (rb, n, rows) = (hd / 2 + hd / 16, p1 - p0, T * nh);
        let mut qq = vec![0i8; rows * hd];
        let mut qs = vec![0f32; rows * 64];  // per row, 4 vectors of 16 lanes: the block scale of each lane
        let mut cl = vec![0f32; rows * 64];  // the scale times the block's int8 sum
        for r in 0..rows {
            for b in 0..8 {
                let x = &q[r * hd + 32 * b..r * hd + 32 * b + 32];
                let mx = x.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = mx / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                let mut sum = 0i32;
                for i in 0..32 { let v = (x[i] * id).round() as i32; qq[r * hd + 32 * b + i] = v as i8; sum += v; }
                for k in 0..8 { qs[r * 64 + 8 * b + k] = d; cl[r * 64 + 8 * b + k] = d * sum as f32; }
            }
        }
        unsafe {
            let m4 = _mm256_set1_epi8(15);
            let order = _mm512_setr_epi64(0, 1, 4, 5, 2, 3, 6, 7);
            let sidx: [__m512i; 4] = std::array::from_fn(|j| _mm512_setr_epi32(
                2 * j as i32, 2 * j as i32, 2 * j as i32, 2 * j as i32, 2 * j as i32, 2 * j as i32, 2 * j as i32, 2 * j as i32,
                2 * j as i32 + 1, 2 * j as i32 + 1, 2 * j as i32 + 1, 2 * j as i32 + 1, 2 * j as i32 + 1, 2 * j as i32 + 1, 2 * j as i32 + 1, 2 * j as i32 + 1));
            let kc = a.kc as *const u8;
            let (qqp, qsp, clp) = (qq.as_ptr(), qs.as_ptr(), cl.as_ptr());
            for p in p0..p1 {
                for g in 0..nkv {
                    let r = kc.add((p * nkv + g) * rb);
                    let d8 = _mm512_castps256_ps512(_mm256_cvtph_ps(_mm_loadu_si128(r.add(hd / 2) as *const __m128i)));
                    let mut z = [_mm512_setzero_si512(); 4];
                    let mut dk = [_mm512_setzero_ps(); 4];
                    for j in 0..4 {
                        let x = _mm256_loadu_si256(r.add(32 * j) as *const __m256i);
                        let lo = _mm256_and_si256(x, m4);
                        let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(x), m4);
                        z[j] = _mm512_permutexvar_epi64(order, _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi));
                        dk[j] = _mm512_permutexvar_ps(sidx[j], d8);
                    }
                    for t in 0..T {
                        if p > lim[t] { continue; }
                        for h in 0..G {
                            let row = t * nh + g * G + h;
                            let mut acc = _mm512_setzero_ps();
                            for j in 0..4 {
                                let dot = _mm512_dpbusd_epi32(_mm512_setzero_si512(), z[j], _mm512_loadu_si512(qqp.add(row * hd + 64 * j) as *const _));
                                let v = _mm512_fmsub_ps(_mm512_cvtepi32_ps(dot), _mm512_loadu_ps(qsp.add(row * 64 + 16 * j)), _mm512_loadu_ps(clp.add(row * 64 + 16 * j)));
                                acc = _mm512_fmadd_ps(v, dk[j], acc);
                            }
                            *sc.get_unchecked_mut(row * n + p - p0) = _mm512_reduce_add_ps(acc) * a.scale;
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,f16c")]
    pub unsafe fn chunk_q4<const G: usize, const T: usize>(a: &HostAttn, q: &[f32], lim: &[usize], p0: usize, p1: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (nh, nkv, hd, nt) = (a.nh, a.nkv, a.hd, T);
        let (rb, nb, n) = (hd / 2 + hd / 16, hd / 32, p1 - p0);
        let (kc, vc) = (a.kc as *const u8, a.vc as *const u8);
        let rows = nt * nh;
        let mut sc = vec![f32::NEG_INFINITY; rows * n];
        let qp = q.as_ptr();
        unsafe {
            if nb == 8 && std::is_x86_feature_detected!("avx512vnni") {
                kscores_vnni::<G, T>(a, q, lim, p0, p1, &mut sc);
            } else {
                for p in p0..p1 {
                    for g in 0..nkv {
                        let r = kc.add((p * nkv + g) * rb);
                        for t in 0..T {
                            if p > lim[t] { continue; }
                            let mut acc = [_mm512_setzero_ps(); G];
                            for b in 0..nb {
                                let (lo, hi) = blk(r, hd, b);
                                for h in 0..G {
                                    let qh = qp.add((t * nh + g * G + h) * hd + 32 * b);
                                    acc[h] = _mm512_fmadd_ps(lo, _mm512_loadu_ps(qh), acc[h]);
                                    acc[h] = _mm512_fmadd_ps(hi, _mm512_loadu_ps(qh.add(16)), acc[h]);
                                }
                            }
                            for h in 0..G { sc[(t * nh + g * G + h) * n + p - p0] = _mm512_reduce_add_ps(acc[h]) * a.scale; }
                        }
                    }
                }
            }
            let (m, l) = softmax_rows(&mut sc, rows, n);
            let mut out = vec![0f32; rows * hd];
            // V by 32-value block: the accumulators of the G heads of each token stay in registers (or L1) over all positions.
            for g in 0..nkv {
                for b in 0..nb {
                    // One token at a time: 2 G accumulators stay in registers (all T tokens' would spill).
                    for t in 0..T {
                        let mut al = [_mm512_setzero_ps(); G];
                        let mut ah = [_mm512_setzero_ps(); G];
                        let pe = p1.min(lim[t] + 1);
                        for p in p0..pe {
                            let (lo, hi) = blk(vc.add((p * nkv + g) * rb), hd, b);
                            for h in 0..G {
                                let w = _mm512_set1_ps(*sc.get_unchecked((t * nh + g * G + h) * n + p - p0));
                                al[h] = _mm512_fmadd_ps(w, lo, al[h]);
                                ah[h] = _mm512_fmadd_ps(w, hi, ah[h]);
                            }
                        }
                        for h in 0..G {
                            let o = out.as_mut_ptr().add((t * nh + g * G + h) * hd + 32 * b);
                            _mm512_storeu_ps(o, al[h]);
                            _mm512_storeu_ps(o.add(16), ah[h]);
                        }
                    }
                }
            }
            (m, l, out)
        }
    }
}

fn chunk_generic(a: &HostAttn, q: &[f32], lim: &[usize], p0: usize, p1: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let w = a.nh * a.hd;
    let (mut m, mut l, mut acc) = (vec![], vec![], vec![]);
    for (t, &lt) in lim.iter().enumerate() {
        let e = (lt + 1).min(p1).max(p0);
        let (mt, lt, at) = if e > p0 { chunk1(a, &q[t * w..(t + 1) * w], p0, e) } else { (vec![f32::NEG_INFINITY; a.nh], vec![0.0; a.nh], vec![0.0; w]) };
        m.extend(mt); l.extend(lt); acc.extend(at);
    }
    (m, l, acc)
}

fn chunk1(a: &HostAttn, q: &[f32], p0: usize, p1: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (nh, nkv, hd) = (a.nh, a.nkv, a.hd);
    let grp = nh / nkv;
    let rb = row_bytes(a.mode, hd);
    let kc = unsafe { std::slice::from_raw_parts(a.kc as *const u8, p1 * nkv * rb) };
    let vc = unsafe { std::slice::from_raw_parts(a.vc as *const u8, p1 * nkv * rb) };
    let n = p1 - p0;
    let mut sc = vec![0f32; nh * n];
    let mut row = vec![0f32; hd];
    for p in p0..p1 {
        for g in 0..nkv {
            let r = (p * nkv + g) * rb;
            deq(a.mode, &kc[r..r + rb], hd, &mut row);
            for h in g * grp..(g + 1) * grp { sc[h * n + p - p0] = dot(&q[h * hd..(h + 1) * hd], &row) * a.scale; }
        }
    }
    let mut m = vec![f32::NEG_INFINITY; nh];
    let mut l = vec![0f32; nh];
    for h in 0..nh {
        let s = &mut sc[h * n..(h + 1) * n];
        m[h] = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mh = m[h];
        if mh == f32::NEG_INFINITY { s.fill(0.0); continue; }
        let mut sum = 0.0;
        for x in s.iter_mut() { *x = fexp(*x - mh); sum += *x; }
        l[h] = sum;
    }
    let mut acc = vec![0f32; nh * hd];
    for p in p0..p1 {
        for g in 0..nkv {
            let r = (p * nkv + g) * rb;
            deq(a.mode, &vc[r..r + rb], hd, &mut row);
            for h in g * grp..(g + 1) * grp {
                let w = sc[h * n + p - p0];
                for (o, v) in acc[h * hd..(h + 1) * hd].iter_mut().zip(&row) { *o += w * v; }
            }
        }
    }
    (m, l, acc)
}

static PROF: std::sync::Mutex<(u32, f64, usize, f64)> = std::sync::Mutex::new((0, 0.0, 0, 0.0));

pub fn run(a: &HostAttn) {
    // Without UVA the mapped pinned buffers carry a device address other than their host one: the
    // caller and the GPU use the device address, this side reads and writes host memory, so
    // translate the five pointers once (the identity under UVA, where nothing is registered).
    let t = HostAttn {
        q: dev_to_host(a.q), step: dev_to_host(a.step), part: dev_to_host(a.part),
        kc: dev_to_host(a.kc), vc: dev_to_host(a.vc),
        nh: a.nh, nkv: a.nkv, hd: a.hd, nt: a.nt, scale: a.scale, mode: a.mode,
    };
    let a = &t;
    let t0 = std::time::Instant::now();
    run_inner(a, pool(), q8_fast_enabled());
    if std::env::var_os("STRATA_HA_PROF").is_some() {
        let mut p = PROF.lock().unwrap();
        p.0 += 1; p.1 += t0.elapsed().as_secs_f64(); p.2 += a.nt;
        if p.0 % 320 == 0 {
            let pos = unsafe { *(a.step as *const i32) };
            eprintln!("host_attn window: {:.2} ms/call, {:.2} tokens/call, pos {pos}", 1e3 * p.1 / p.0 as f64, p.2 as f64 / p.0 as f64);
            *p = (0, 0.0, 0, 0.0);
        }
    }
}

/// Its own pool on every logical core (`STRATA_HA_THREADS` overrides): the global one has one thread a physical
/// core for the memory-bound GPU expert work, while this int8/f32 math gains from SMT (2.8 to 2.2 ms a layer at 52K).
fn pool() -> &'static rayon::ThreadPool {
    static P: std::sync::OnceLock<rayon::ThreadPool> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let n = std::env::var("STRATA_HA_THREADS").ok().and_then(|v| v.parse().ok())
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(8, |n| n.get()));
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("host-attn-{i}")).build().unwrap()
    })
}

/// Keep the 1024-position softmax boundaries fixed. When there are too few
/// chunks to fill the pool, give each task a contiguous subset of query heads.
/// Splitting within a KV group repeats dequantization. Use whole KV groups
/// once there are enough chunks to occupy the workers, and skip splitting
/// entirely for long contexts.
fn q8_head_width(a: &HostAttn, n: usize, threads: usize) -> usize {
    if threads < 2 || n * a.nt < 64 || a.nh < 2 { return a.nh; }
    let chunks = n.div_ceil(CHUNK);
    let grp = a.nh / a.nkv;
    let max_tiles = if chunks * 2 < threads {
        8
    } else if chunks < threads {
        4
    } else if chunks < 2 * threads && chunks != threads {
        2
    } else {
        return a.nh;
    };
    let target = a.nh.div_ceil(max_tiles).max(2);
    for w in target..=a.nh {
        if a.nh % w != 0 { continue; }
        if w % grp == 0 || (grp % w == 0 && matches!(w, 2 | 4 | 6 | 8)) {
            return w;
        }
    }
    a.nh
}

fn run_inner(a: &HostAttn, workers: &rayon::ThreadPool, q8_fast: bool) {
    let (nh, hd, nt) = (a.nh, a.hd, a.nt);
    let lim: Vec<usize> = (0..nt).map(|t| unsafe { *(a.step as *const i32).add(2 * t) } as usize).collect();
    let q0 = unsafe { std::slice::from_raw_parts(a.q as *const f32, nt * nh * hd) };
    // Only Q4 changes the order of components within a head.
    let mut permuted;
    let q = if a.mode == 2 {
        permuted = vec![0f32; nt * nh * hd];
        for r in 0..nt * nh { for i in 0..hd { permuted[r * hd + perm(a.mode, i)] = q0[r * hd + i]; } }
        &permuted[..]
    } else { q0 };
    let n = lim.iter().max().unwrap() + 1;
    let nc = n.div_ceil(CHUNK);
    let width = if q8_fast && fast_q8_supported(a) {
        q8_head_width(a, n, workers.current_num_threads())
    } else { nh };
    let groups = nh / width;
    // Indexed collection keeps each head's position chunks in increasing
    // order regardless of which worker finishes first.
    let parts: Vec<_> = workers.install(|| (0..groups * nc).into_par_iter().map(|job| {
        let c = job % nc;
        let start = (job / nc) * width;
        chunk(a, q, &lim, c * CHUNK, ((c + 1) * CHUNK).min(n), q8_fast, start..start + width)
    }).collect());
    let part = unsafe { std::slice::from_raw_parts_mut(a.part as *mut f32, nt * nh * (hd + 2)) };
    for r in 0..nt * nh {
        let group = (r % nh) / width;
        let row = (r / nh) * width + r % width;
        let rows = &parts[group * nc..(group + 1) * nc];
        let mm = rows.iter().map(|p| p.0[row]).fold(f32::NEG_INFINITY, f32::max);
        let o = &mut part[r * (hd + 2)..(r + 1) * (hd + 2)];
        o.fill(0.0);
        let mut l = 0.0;
        for p in rows {
            if p.0[row] == f32::NEG_INFINITY { continue; }
            let w = (p.0[row] - mm).exp();
            l += p.1[row] * w;
            let x = &p.2[row * hd..(row + 1) * hd];
            if a.mode == 2 {
                for i in 0..hd { o[i] += x[perm(a.mode, i)] * w; }
            } else {
                for (out, &v) in o[..hd].iter_mut().zip(x) { *out += v * w; }
            }
        }
        o[hd] = mm;
        o[hd + 1] = l;
    }
}

pub unsafe extern "C" fn callback(user: *mut std::ffi::c_void) {
    run(unsafe { &*(user as *const HostAttn) });
}

// The server drains requests before switching models. Keep the current override
// separate from the process environment so an omitted flag restores the default.
static KV_HOST: std::sync::Mutex<Option<usize>> = std::sync::Mutex::new(None);

pub fn set_kv_host(value: Option<&str>) {
    *KV_HOST.lock().unwrap() = match value {
        Some("all") => Some(0),
        other => other.and_then(|v| v.parse().ok()),
    };
}

/// Whether block `il`'s KV cache lives in host RAM (`STRATA_KV_HOST=N`: blocks N and up, `all`: every one).
pub fn on_host(il: usize) -> bool {
    if let Some(first) = *KV_HOST.lock().unwrap() { return il >= first; }
    match std::env::var("STRATA_KV_HOST").ok().as_deref() {
        None | Some("") => false,
        Some("all") => true,
        Some(v) => v.parse::<usize>().is_ok_and(|n| il >= n),
    }
}

/// The CPU side of the `ha_post`/`ha_wait` mailbox at host address `mb` (u32 words: request at 0, context pointer
/// at 4-5, done at 16). Spins while requests come, naps after 2 ms without one.
pub fn start_worker(mb: usize) {
    std::thread::Builder::new().name("host-attn".into()).spawn(move || {
        let w = mb as *mut u32;
        let mut last = 0u32;
        let mut idle = std::time::Instant::now();
        loop {
            let r = unsafe { std::ptr::read_volatile(w) };
            if r != last {
                std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
                let ctx = unsafe { std::ptr::read_volatile(w.add(4) as *const u64) } as usize;
                run(unsafe { &*(ctx as *const HostAttn) });
                std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
                unsafe { std::ptr::write_volatile(w.add(16), r) };
                last = r;
                idle = std::time::Instant::now();
            } else if idle.elapsed() > std::time::Duration::from_millis(2) {
                std::thread::sleep(std::time::Duration::from_micros(50));
            } else {
                std::hint::spin_loop();
            }
        }
    }).expect("host-attn thread");
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[repr(align(32))]
    struct AlignTile<const P: usize>([[f32; 256]; P]);

    #[inline(always)]
    unsafe fn hsum256(v: __m256) -> f32 {
        unsafe {
            let hi = _mm256_extractf128_ps::<1>(v);
            let lo = _mm256_castps256_ps128(v);
            let s = _mm_add_ps(lo, hi);
            let sh = _mm_movehl_ps(s, s);
            let s2 = _mm_add_ps(s, sh);
            let sh2 = _mm_shuffle_ps::<0x55>(s2, s2);
            _mm_cvtss_f32(_mm_add_ss(s2, sh2))
        }
    }

    /// Dequantize one q8 row (hd=256: 256 i8 values + 8 f16 scales) into a 32-byte aligned buffer using AVX2+F16C.
    #[inline(always)]
    unsafe fn deq_q8_256(r: *const u8, dst: *mut f32) {
        unsafe {
            let d8 = _mm256_cvtph_ps(_mm_loadu_si128(r.add(256) as *const __m128i));
            let mut ds = [0f32; 8];
            _mm256_storeu_ps(ds.as_mut_ptr(), d8);
            for b in 0..8 {
                let d = _mm256_set1_ps(*ds.get_unchecked(b));
                let bp = r.add(b * 32);
                let v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp as *const __m128i))), d);
                let v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp.add(8) as *const __m128i))), d);
                let v2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp.add(16) as *const __m128i))), d);
                let v3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp.add(24) as *const __m128i))), d);
                let dp = dst.add(b * 32);
                _mm256_store_ps(dp, v0);
                _mm256_store_ps(dp.add(8), v1);
                _mm256_store_ps(dp.add(16), v2);
                _mm256_store_ps(dp.add(24), v3);
            }
        }
    }

    /// Keep the fast path's -88 cutoff and left-to-right sum. Computing
    /// independent weights in a separate pass lets LLVM vectorize fexp.
    #[inline(always)]
    unsafe fn softmax_q8(s: &mut [f32]) -> (f32, f32, bool) {
        unsafe {
            // MAXPS takes the second operand for unordered inputs. Putting
            // the running maximum there ignores NaNs like the scalar loop.
            let mut lanes = _mm256_set1_ps(f32::NEG_INFINITY);
            let mut blocks = s.chunks_exact(8);
            for b in &mut blocks { lanes = _mm256_max_ps(_mm256_loadu_ps(b.as_ptr()), lanes); }
            let mut maxima = [0.0; 8];
            _mm256_storeu_ps(maxima.as_mut_ptr(), lanes);
            let mut mh = f32::NEG_INFINITY;
            for &v in maxima.iter().chain(blocks.remainder()) { if v > mh { mh = v; } }
            // Among tied zeros the original loop kept the sign of the first.
            if mh == 0.0 { mh = *s.iter().find(|&&v| v == 0.0).unwrap(); }
            if mh == f32::NEG_INFINITY { s.fill(0.0); return (mh, 0.0, false); }
            let mut sparse = false;
            for x in s.iter_mut() {
                let dx = *x - mh;
                sparse |= dx < -88.0;
                *x = if dx < -88.0 { 0.0 } else { fexp(dx) };
            }
            (mh, s.iter().copied().fold(0.0, |a, x| a + x), !sparse)
        }
    }

    /// Two heads use the same 16 contiguous values. Each pass holds four
    /// YMM accumulators per head and reuses each load across both heads.
    /// `v` points to 16 aligned, dequantized rows of 256 floats. `w` and
    /// `out` span two heads at strides of n and 256 respectively.
    #[inline(always)]
    unsafe fn value_pair(v: *const f32, w: *const f32, n: usize, out: *mut f32) {
        unsafe {
            for c in (0..256).step_by(32) {
                let mut acc = [[_mm256_setzero_ps(); 4]; 2];
                for r in 0..2 {
                    for b in 0..4 { acc[r][b] = _mm256_loadu_ps(out.add(r * 256 + c + b * 8)); }
                }
                for j in 0..16 {
                    let weights = [_mm256_set1_ps(*w.add(j)), _mm256_set1_ps(*w.add(n + j))];
                    for b in 0..4 {
                        let vals = _mm256_load_ps(v.add(j * 256 + c + b * 8));
                        for r in 0..2 { acc[r][b] = _mm256_fmadd_ps(weights[r], vals, acc[r][b]); }
                    }
                }
                for r in 0..2 {
                    for b in 0..4 { _mm256_storeu_ps(out.add(r * 256 + c + b * 8), acc[r][b]); }
                }
            }
        }
    }

    /// AVX2+FMA+F16C q8 host-KV decode attention chunk for `hd == 256`.
    /// Uses 8-position K tiles (8 independent YMM accumulators hiding 4-cycle FMA latency and sharing each `q` load
    /// across 8 positions) and 16-position V tiles (8 YMM output accumulators kept in registers across all 16
    /// positions, cutting L1d output loads/stores by 16x and skipping exact-zero softmax weights). Each K/V cache
    /// row is shared across all `T` tokens and `G` query heads in this tile.
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn chunk_q8<const G: usize, const T: usize>(
        a: &HostAttn,
        q: &[f32],
        lim: &[usize],
        p0: usize,
        p1: usize,
        heads: std::ops::Range<usize>,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        // Output rows are local to this tile. The Q and KV strides always
        // come from the original layout, including for the second token.
        let (nh, nkv, hd) = (heads.len(), heads.len() / G, 256usize);
        debug_assert!(heads.end <= a.nh && heads.start % G == 0 && nh % G == 0);
        debug_assert!(heads.len() == G || G == a.nh / a.nkv);
        let kv0 = heads.start / (a.nh / a.nkv);
        let rb = hd + hd / 16; // 272 bytes
        let n = p1 - p0;
        let rows = T * nh;
        let kc = a.kc as *const u8;
        let vc = a.vc as *const u8;
        let qp = unsafe { q.as_ptr().add(heads.start * hd) };
        let min_lim = lim.iter().copied().min().unwrap_or(0);
        let max_lim = lim.iter().copied().max().unwrap_or(0);
        let pe_all = p1.min(max_lim + 1);
        // Full chunks overwrite every score. For a causal tail, initialize
        // the masked positions as well. Only expose initialized floats below.
        let mut sc = Vec::<f32>::with_capacity(rows * n);
        if p1 > min_lim + 1 { sc.resize(rows * n, f32::NEG_INFINITY); }
        let scores = sc.as_mut_ptr();

        unsafe {
            // K-scores: direct register-only loop for T==1 (zero L1 store/load overhead);
            // 8-position L1-tiled loop for T>1 (shares dequant across all T tokens and hides FMA latency).
            if T == 1 {
                let lt0 = *lim.get_unchecked(0);
                let pe0 = pe_all.min(lt0 + 1);
                for p in p0..pe0 {
                    let off = p - p0;
                    for g in 0..nkv {
                        if p + 4 < pe0 {
                            let pf = kc.add(((p + 4) * a.nkv + kv0 + g) * rb) as *const i8;
                            _mm_prefetch(pf, _MM_HINT_T0);
                            _mm_prefetch(pf.add(128), _MM_HINT_T0);
                            _mm_prefetch(pf.add(256), _MM_HINT_T0);
                        }
                        let r = kc.add((p * a.nkv + kv0 + g) * rb);
                        let d8 = _mm256_cvtph_ps(_mm_loadu_si128(r.add(256) as *const __m128i));
                        let mut ds = [0f32; 8];
                        _mm256_storeu_ps(ds.as_mut_ptr(), d8);
                        let mut acc = [_mm256_setzero_ps(); G];
                        for b in 0..8 {
                            let d = _mm256_set1_ps(*ds.get_unchecked(b));
                            let bp = r.add(b * 32);
                            let v0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp as *const __m128i))), d);
                            let v1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp.add(8) as *const __m128i))), d);
                            let v2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp.add(16) as *const __m128i))), d);
                            let v3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(bp.add(24) as *const __m128i))), d);
                            for h in 0..G {
                                let qh = qp.add((g * G + h) * 256 + b * 32);
                                let mut a_h = acc[h];
                                a_h = _mm256_fmadd_ps(v0, _mm256_loadu_ps(qh), a_h);
                                a_h = _mm256_fmadd_ps(v1, _mm256_loadu_ps(qh.add(8)), a_h);
                                a_h = _mm256_fmadd_ps(v2, _mm256_loadu_ps(qh.add(16)), a_h);
                                a_h = _mm256_fmadd_ps(v3, _mm256_loadu_ps(qh.add(24)), a_h);
                                acc[h] = a_h;
                            }
                        }
                        for h in 0..G {
                            *scores.add((g * G + h) * n + off) = hsum256(acc[h]) * a.scale;
                        }
                    }
                }
            } else {
            let mut ktile = std::mem::MaybeUninit::<AlignTile<8>>::uninit();
            let kbase = ktile.as_mut_ptr() as *mut f32;
            for g in 0..nkv {
                let mut p = p0;
                while p + 8 <= pe_all {
                    if p + 12 < pe_all {
                        let pf = kc.add(((p + 12) * a.nkv + kv0 + g) * rb) as *const i8;
                        _mm_prefetch(pf, _MM_HINT_T0);
                        _mm_prefetch(pf.add(128), _MM_HINT_T0);
                        _mm_prefetch(pf.add(256), _MM_HINT_T0);
                    }
                    for j in 0..8 {
                        deq_q8_256(kc.add(((p + j) * a.nkv + kv0 + g) * rb), kbase.add(j * 256));
                    }
                    let k0 = kbase as *const f32;
                    let k1 = kbase.add(256) as *const f32;
                    let k2 = kbase.add(512) as *const f32;
                    let k3 = kbase.add(768) as *const f32;
                    let k4 = kbase.add(1024) as *const f32;
                    let k5 = kbase.add(1280) as *const f32;
                    let k6 = kbase.add(1536) as *const f32;
                    let k7 = kbase.add(1792) as *const f32;
                    let off = p - p0;
                    for t in 0..T {
                        let lt = *lim.get_unchecked(t);
                        if p > lt { continue; }
                        for h in 0..G {
                            let row = t * nh + g * G + h;
                            let qh = qp.add((t * a.nh + g * G + h) * 256);
                            let mut a0 = _mm256_setzero_ps();
                            let mut a1 = _mm256_setzero_ps();
                            let mut a2 = _mm256_setzero_ps();
                            let mut a3 = _mm256_setzero_ps();
                            let mut a4 = _mm256_setzero_ps();
                            let mut a5 = _mm256_setzero_ps();
                            let mut a6 = _mm256_setzero_ps();
                            let mut a7 = _mm256_setzero_ps();
                            let mut c = 0usize;
                            while c < 256 {
                                let qv = _mm256_loadu_ps(qh.add(c));
                                a0 = _mm256_fmadd_ps(qv, _mm256_load_ps(k0.add(c)), a0);
                                a1 = _mm256_fmadd_ps(qv, _mm256_load_ps(k1.add(c)), a1);
                                a2 = _mm256_fmadd_ps(qv, _mm256_load_ps(k2.add(c)), a2);
                                a3 = _mm256_fmadd_ps(qv, _mm256_load_ps(k3.add(c)), a3);
                                a4 = _mm256_fmadd_ps(qv, _mm256_load_ps(k4.add(c)), a4);
                                a5 = _mm256_fmadd_ps(qv, _mm256_load_ps(k5.add(c)), a5);
                                a6 = _mm256_fmadd_ps(qv, _mm256_load_ps(k6.add(c)), a6);
                                a7 = _mm256_fmadd_ps(qv, _mm256_load_ps(k7.add(c)), a7);
                                c += 8;
                            }
                            let dst = scores.add(row * n + off);
                            let vals = [
                                hsum256(a0) * a.scale, hsum256(a1) * a.scale,
                                hsum256(a2) * a.scale, hsum256(a3) * a.scale,
                                hsum256(a4) * a.scale, hsum256(a5) * a.scale,
                                hsum256(a6) * a.scale, hsum256(a7) * a.scale,
                            ];
                            let valid = (lt + 1 - p).min(8);
                            for j in 0..valid {
                                *dst.add(j) = *vals.get_unchecked(j);
                            }
                        }
                    }
                    p += 8;
                }
                // Tail (< 8 positions)
                while p < pe_all {
                    let off = p - p0;
                    deq_q8_256(kc.add((p * a.nkv + kv0 + g) * rb), kbase);
                    let kp = kbase as *const f32;
                    for t in 0..T {
                        if p > *lim.get_unchecked(t) { continue; }
                        for h in 0..G {
                            let row = t * nh + g * G + h;
                            let qh = qp.add((t * a.nh + g * G + h) * 256);
                            let mut a0 = _mm256_setzero_ps();
                            let mut a1 = _mm256_setzero_ps();
                            let mut c = 0usize;
                            while c < 256 {
                                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(qh.add(c)), _mm256_load_ps(kp.add(c)), a0);
                                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(qh.add(c + 8)), _mm256_load_ps(kp.add(c + 8)), a1);
                                c += 16;
                            }
                            *scores.add(row * n + off) = hsum256(_mm256_add_ps(a0, a1)) * a.scale;
                        }
                    }
                    p += 1;
                }
            }
            }

            // Every row is now initialized through n positions by the T == 1
            // loop, the eight-position loop plus its tail, or the resize above.
            sc.set_len(rows * n);

            // Fast softmax cutoff at -88.0 (< 6e-39 -> 0.0) so V accumulation skips cold DRAM rows
            // (opt-in via STRATA_HA_Q8_FAST; default chunk_generic uses fexp's -87.0 clamp).
            let mut dense = true;
            let mut m = vec![f32::NEG_INFINITY; rows];
            let mut l = vec![0f32; rows];
            for r in 0..rows {
                let s = &mut sc[r * n..(r + 1) * n];
                let valid = (lim[r / nh] + 1).saturating_sub(p0).min(n);
                // Causal padding affects only the last tiles. Keep dense
                // pairs available for the prefix shared by all tokens.
                s[valid..].fill(0.0);
                let (max, sum, all_active) = softmax_q8(&mut s[..valid]);
                m[r] = max;
                l[r] = sum;
                dense &= all_active;
            }

            // V accumulation: 16-position tiles per KV group g (16 KiB L1d-resident), 8 YMM accumulators in registers.
            let mut out = vec![0f32; rows * 256];
            let outp = out.as_mut_ptr();
            let mut vtile = std::mem::MaybeUninit::<AlignTile<16>>::uninit();
            let vbase = vtile.as_mut_ptr() as *mut f32;
            let mut active_idx = [0usize; 16];
            for g in 0..nkv {
                let mut p = p0;
                while p < pe_all {
                    let p_end = (p + 16).min(pe_all);

                    // Only complete dense tiles can bypass the sparse gather.
                    if dense && G % 2 == 0 && p_end <= min_lim + 1 && p_end - p == 16 {
                        for j in 0..16 {
                            deq_q8_256(vc.add(((p + j) * a.nkv + kv0 + g) * rb), vbase.add(j * 256));
                        }
                        for t in 0..T {
                            for h in (0..G).step_by(2) {
                                let row = t * nh + g * G + h;
                                value_pair(vbase, sc.as_ptr().add(row * n + (p - p0)), n, outp.add(row * 256));
                            }
                        }
                        p = p_end;
                        continue;
                    }
                    let mut n_act = 0usize;
                    for pp in p..p_end {
                        let off = pp - p0;
                        let mut any_nz = false;
                        for t in 0..T {
                            for h in 0..G {
                                if *sc.get_unchecked((t * nh + g * G + h) * n + off) != 0.0 {
                                    any_nz = true;
                                    break;
                                }
                            }
                            if any_nz { break; }
                        }
                        if any_nz {
                            deq_q8_256(vc.add((pp * a.nkv + kv0 + g) * rb), vbase.add(n_act * 256));
                            active_idx[n_act] = off;
                            n_act += 1;
                        }
                    }
                    if n_act > 0 {
                        for t in 0..T {
                            for h in 0..G {
                                let row = t * nh + g * G + h;
                                let sp = sc.as_ptr().add(row * n);
                                let mut ws = [0f32; 16];
                                let mut row_nz = false;
                                for j in 0..n_act {
                                    let w = *sp.add(*active_idx.get_unchecked(j));
                                    ws[j] = w;
                                    if w != 0.0 { row_nz = true; }
                                }
                                if !row_nz { continue; }
                                let op = outp.add(row * 256);
                                // 4 passes of 64 floats (8 YMM accumulators kept in registers across all active positions!)
                                for blk in 0..4 {
                                    let c = blk * 64;
                                    let mut o0 = _mm256_loadu_ps(op.add(c));
                                    let mut o1 = _mm256_loadu_ps(op.add(c + 8));
                                    let mut o2 = _mm256_loadu_ps(op.add(c + 16));
                                    let mut o3 = _mm256_loadu_ps(op.add(c + 24));
                                    let mut o4 = _mm256_loadu_ps(op.add(c + 32));
                                    let mut o5 = _mm256_loadu_ps(op.add(c + 40));
                                    let mut o6 = _mm256_loadu_ps(op.add(c + 48));
                                    let mut o7 = _mm256_loadu_ps(op.add(c + 56));
                                    for j in 0..n_act {
                                        let w = *ws.get_unchecked(j);
                                        if w == 0.0 { continue; }
                                        let wv = _mm256_set1_ps(w);
                                        let vp = (vbase.add(j * 256 + c)) as *const f32;
                                        o0 = _mm256_fmadd_ps(wv, _mm256_load_ps(vp), o0);
                                        o1 = _mm256_fmadd_ps(wv, _mm256_load_ps(vp.add(8)), o1);
                                        o2 = _mm256_fmadd_ps(wv, _mm256_load_ps(vp.add(16)), o2);
                                        o3 = _mm256_fmadd_ps(wv, _mm256_load_ps(vp.add(24)), o3);
                                        o4 = _mm256_fmadd_ps(wv, _mm256_load_ps(vp.add(32)), o4);
                                        o5 = _mm256_fmadd_ps(wv, _mm256_load_ps(vp.add(40)), o5);
                                        o6 = _mm256_fmadd_ps(wv, _mm256_load_ps(vp.add(48)), o6);
                                        o7 = _mm256_fmadd_ps(wv, _mm256_load_ps(vp.add(56)), o7);
                                    }
                                    _mm256_storeu_ps(op.add(c), o0);
                                    _mm256_storeu_ps(op.add(c + 8), o1);
                                    _mm256_storeu_ps(op.add(c + 16), o2);
                                    _mm256_storeu_ps(op.add(c + 24), o3);
                                    _mm256_storeu_ps(op.add(c + 32), o4);
                                    _mm256_storeu_ps(op.add(c + 40), o5);
                                    _mm256_storeu_ps(op.add(c + 48), o6);
                                    _mm256_storeu_ps(op.add(c + 56), o7);
                                }
                            }
                        }
                    }
                    p = p_end;
                }
            }
            (m, l, out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_q8_cache(pos: usize, nkv: usize, hd: usize, seed: u64) -> Vec<u8> {
        let rb = hd + hd / 16;
        let mut buf = vec![0u8; pos * nkv * rb];
        let mut s = seed;
        let mut next = || -> u32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };
        for p in 0..pos {
            for g in 0..nkv {
                let row = &mut buf[(p * nkv + g) * rb..(p * nkv + g + 1) * rb];
                for i in 0..hd {
                    row[i] = ((next() % 201) as i32 - 100) as i8 as u8;
                }
                for b in 0..hd / 32 {
                    let scale = 0.002 + ((next() % 100) as f32) * 0.0001;
                    let bits = half::f16::from_f32(scale).to_le_bytes();
                    row[hd + 2 * b] = bits[0];
                    row[hd + 2 * b + 1] = bits[1];
                }
            }
        }
        buf
    }

    #[test]
    fn q8_head_tiles_preserve_all_rows_and_chunk_order() {
        let (nh, nkv, hd, n) = (16, 2, 256, 2 * CHUNK + 11);
        let kc = make_q8_cache(n, nkv, hd, 983);
        let vc = make_q8_cache(n, nkv, hd, 449);
        let pool = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let one = pool(1);
        for (nt, gain) in [(1, 0.03), (3, 0.03), (4, 4.0)] {
            let q: Vec<f32> = (0..nt * nh * hd).map(|i| ((i * 73 % 127) as f32 - 63.0) * gain).collect();
            // Some tokens end in the previous chunk. Exercise the case where
            // the entire last chunk of a particular row is masked.
            let step: Vec<i32> = (0..nt).flat_map(|t| [(n - 1 - 17 * (nt - t - 1)) as i32, 0]).collect();
            let mut out = vec![0f32; nt * nh * (hd + 2)];
            let a = HostAttn {
                q: q.as_ptr() as usize, step: step.as_ptr() as usize, part: out.as_mut_ptr() as usize,
                kc: kc.as_ptr() as usize, vc: vc.as_ptr() as usize,
                nh, nkv, hd, nt, scale: 1.0 / 16.0, mode: 1,
            };
            if !fast_q8_supported(&a) { return; }
            run_inner(&a, &one, true);
            let reference: Vec<u32> = out.iter().map(|x| x.to_bits()).collect();
            for (threads, width) in [(2, 8), (4, 4), (8, 2)] {
                assert_eq!(q8_head_width(&a, n, threads), width);
                out.fill(f32::NAN);
                run_inner(&a, &pool(threads), true);
                for (row, (actual, &expected)) in out.iter().zip(&reference).enumerate() {
                    assert_eq!(actual.to_bits(), expected, "nt={nt}, width={width}, index={row}");
                }
            }
        }
        // Also verify generalized head tiling on (32, 8) and (24, 4) GQA shapes.
        for (nh, nkv, exp_widths) in [(32usize, 8usize, [(2usize, 16usize), (4, 8), (8, 4)]), (24, 4, [(2, 12), (4, 6), (8, 6)])] {
            let kc = make_q8_cache(n, nkv, hd, 313);
            let vc = make_q8_cache(n, nkv, hd, 719);
            let q: Vec<f32> = (0..3 * nh * hd).map(|i| ((i * 53 % 113) as f32 - 56.0) * 0.03).collect();
            let step: Vec<i32> = (0..3).flat_map(|t| [(n - 1 - 11 * (2 - t)) as i32, 0]).collect();
            let mut out = vec![0f32; 3 * nh * (hd + 2)];
            let a = HostAttn {
                q: q.as_ptr() as usize, step: step.as_ptr() as usize, part: out.as_mut_ptr() as usize,
                kc: kc.as_ptr() as usize, vc: vc.as_ptr() as usize,
                nh, nkv, hd, nt: 3, scale: 1.0 / 16.0, mode: 1,
            };
            run_inner(&a, &one, true);
            let reference: Vec<u32> = out.iter().map(|x| x.to_bits()).collect();
            for (threads, width) in exp_widths {
                assert_eq!(q8_head_width(&a, n, threads), width, "nh={nh} nkv={nkv} threads={threads}");
                out.fill(f32::NAN);
                run_inner(&a, &pool(threads), true);
                for (row, (actual, &expected)) in out.iter().zip(&reference).enumerate() {
                    assert_eq!(actual.to_bits(), expected, "nh={nh} nkv={nkv} width={width} index={row}");
                }
            }
        }
    }

    #[test]
    fn avx2_q8_matches_generic_all_t() {
        #[cfg(target_arch = "x86_64")]
        if !(std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") && std::is_x86_feature_detected!("f16c")) {
            return;
        }
        let (nh, nkv, hd, n) = (16usize, 2usize, 256usize, 300usize);
        let kc = make_q8_cache(n, nkv, hd, 12345);
        let vc = make_q8_cache(n, nkv, hd, 67890);
        for nt in [1usize, 2, 3, 4] {
            let mut q = vec![0f32; nt * nh * hd];
            for (i, x) in q.iter_mut().enumerate() {
                *x = (((i * 37 + 13) % 97) as f32 - 48.0) * 0.03;
            }
            let lim: Vec<usize> = (0..nt).map(|t| n - nt + t).collect();
            let a = HostAttn {
                q: q.as_ptr() as usize, step: 0, part: 0,
                kc: kc.as_ptr() as usize, vc: vc.as_ptr() as usize,
                nh, nkv, hd, nt, scale: 1.0 / (hd as f32).sqrt(), mode: 1,
            };
            let (m0, l0, o0) = chunk_generic(&a, &q, &lim, 0, n);
            // Default (`q8_fast = false`) stays bit-exact with `chunk_generic`.
            let (m_def, l_def, o_def) = chunk(&a, &q, &lim, 0, n, false, 0..a.nh);
            assert_eq!(m0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), m_def.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!(l0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), l_def.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            assert_eq!(o0.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), o_def.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
            // Opt-in fast AVX2 path (`q8_fast = true`) matches within FP rounding on both full and partial chunks.
            for (p0, p1) in [(0usize, 128usize), (0, n)] {
                let (m0, l0, o0) = chunk_generic(&a, &q, &lim, p0, p1);
                let (m1, l1, o1) = chunk(&a, &q, &lim, p0, p1, true, 0..a.nh);
                assert_eq!(m0.len(), m1.len());
                assert_eq!(l0.len(), l1.len());
                assert_eq!(o0.len(), o1.len());
                let md_m = m0.iter().zip(&m1).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
                let md_l = l0.iter().zip(&l1).map(|(x, y)| (x - y).abs() / x.abs().max(1e-6)).fold(0f32, f32::max);
                let md_o = o0.iter().zip(&o1).map(|(x, y)| (x - y).abs() / (x.abs().max(1.0))).fold(0f32, f32::max);
                assert!(md_m < 1e-5, "nt={nt} [{p0}..{p1}] max m diff {md_m}");
                assert!(md_l < 1e-5, "nt={nt} [{p0}..{p1}] max rel l diff {md_l}");
                assert!(md_o < 1e-5, "nt={nt} [{p0}..{p1}] max rel o diff {md_o}");
            }
        }
    }

    #[test]
    #[ignore]
    fn host_attn_q8_128k_bench() {
        let (nh, nkv, hd, n) = (16usize, 2usize, 256usize, 129_051usize);
        let kc = make_q8_cache(n, nkv, hd, 12345);
        let vc = make_q8_cache(n, nkv, hd, 67890);
        for nt in [1usize, 3] {
            let q = vec![0.1f32; nt * nh * hd];
            let step: Vec<i32> = (0..nt).flat_map(|t| [(n - nt + t) as i32, 0]).collect();
            let mut part = vec![0f32; nt * nh * (hd + 2)];
            let a = HostAttn {
                q: q.as_ptr() as usize, step: step.as_ptr() as usize, part: part.as_mut_ptr() as usize,
                kc: kc.as_ptr() as usize, vc: vc.as_ptr() as usize,
                nh, nkv, hd, nt, scale: 1.0 / (hd as f32).sqrt(), mode: 1,
            };
            let lim: Vec<usize> = (0..nt).map(|t| n - nt + t).collect();
            // Warm
            let _ = pool().install(|| (0..n.div_ceil(CHUNK)).into_par_iter().map(|c| chunk_generic(&a, &q, &lim, c * CHUNK, ((c + 1) * CHUNK).min(n))).collect::<Vec<_>>());
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                let _ = pool().install(|| (0..n.div_ceil(CHUNK)).into_par_iter().map(|c| chunk_generic(&a, &q, &lim, c * CHUNK, ((c + 1) * CHUNK).min(n))).collect::<Vec<_>>());
            }
            let ms_gen = t0.elapsed().as_secs_f64() * 1e3 / 5.0;

            let _ = pool().install(|| (0..n.div_ceil(CHUNK)).into_par_iter().map(|c| chunk(&a, &q, &lim, c * CHUNK, ((c + 1) * CHUNK).min(n), true, 0..a.nh)).collect::<Vec<_>>());
            let t1 = std::time::Instant::now();
            for _ in 0..5 {
                let _ = pool().install(|| (0..n.div_ceil(CHUNK)).into_par_iter().map(|c| chunk(&a, &q, &lim, c * CHUNK, ((c + 1) * CHUNK).min(n), true, 0..a.nh)).collect::<Vec<_>>());
            }
            let ms_avx = t1.elapsed().as_secs_f64() * 1e3 / 5.0;
            println!("host_attn q8 129K nt={nt}: generic={ms_gen:.2} ms | avx2={ms_avx:.2} ms | speedup={:.2}x", ms_gen / ms_avx);
        }
    }
}
