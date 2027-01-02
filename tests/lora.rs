//! LoRA adapters beside the weights (`GpuTensor::adapter`): every product function of every backend against the same product without the
//! adapter plus B (A x) from the CPU, and what cannot add the step says so.
use rusting_strata::backend::{Adapter, BATCHED, Backend, Buf, Factors, GpuTensor, SAME_X};
use rusting_strata::cpu_worker::TMAX;
use rusting_strata::quant::GgmlType;
use rusting_strata::weights::Tensor;

mod common;
use common::{backends, down, up};

fn rnd(n: usize, seed: u64, size: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E3779B97F4A7C15) | 1;
    (0..n).map(|_| { s ^= s << 13; s ^= s >> 7; s ^= s << 17; ((s >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * size }).collect()
}

/// A matrix of `ty` with random values about 0.05, by row.
fn matrix(ty: GgmlType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let v = rnd(rows * cols, seed, 0.1);
    match ty {
        GgmlType::F32 => v.iter().flat_map(|v| v.to_le_bytes()).collect(),
        GgmlType::BF16 => v.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect(),
        // Blocks of an f16 scale and 32 int8.
        GgmlType::Q8_0 => v.chunks_exact(32).flat_map(|b| {
            let d = 0.1 / 127.0;
            half::f16::from_f32(d).to_le_bytes().into_iter().chain(b.iter().map(move |v| (v / d).round() as i8 as u8).collect::<Vec<_>>())
        }).collect(),
        // Blocks of a power of two and 32 E4M3 values of 1/8 to 2.
        GgmlType::MXFP8 => v.chunks_exact(32).flat_map(|b| std::iter::once(122u8).chain(b.iter().map(|v| 32 + (v.abs() * 319.0) as u8 | ((*v < 0.0) as u8) << 7)).collect::<Vec<_>>()).collect(),
        // 256 values in 192 bytes of codes, 16 scales, an f16 scale.
        GgmlType::Q6K => v.chunks_exact(256).flat_map(|b| b.iter().take(192).map(|v| (v.to_bits() >> 9) as u8).chain([32u8; 16]).chain(half::f16::from_f32(1e-4).to_le_bytes()).collect::<Vec<_>>()).collect(),
        _ => unreachable!(),
    }
}

/// Matrices of one type on the device with adapters, and the factors on the host.
struct Case { w: Vec<GpuTensor>, f: Vec<Factors> }

/// Matrices of `cols` columns: the first two with one A of rank 5, the third with its own of rank 70, a fourth of rank 20, which is as wide
/// as rank 5 on the device. The values of B are far below the f16 range, as a real adapter's can be.
fn case(g: &dyn Backend, ty: GgmlType, rows: &[usize], cols: usize) -> Case {
    let small = |rank: usize, rows: usize, seed: u64| Factors::new(rank, rnd(rank * cols, seed, 3.0), rnd(rows * rank, seed + 1, 2e-3)).unwrap();
    let first = small(5, rows[0], 11);
    let second = Factors { a: first.a.clone(), ..small(5, rows[1], 21) };
    let mut f = vec![first, second, small(70, rows[2], 31)];
    if let Some(&r) = rows.get(3) { f.push(small(20, r, 41)); }
    let list: Vec<_> = rows.iter().zip(&f).map(|(&r, f)| (r, cols, f)).collect();
    let (on, bytes) = Adapter::upload(g, &list).unwrap();
    assert!(bytes > 4 * f.iter().map(|f| f.b.len()).sum::<usize>());
    let w = rows.iter().zip(on).enumerate().map(|(i, (&rows, a))| {
        let data = matrix(ty, rows, cols, 50 + i as u64);
        g.upload(&Tensor { ty, cols, rows, data: &data, scale: 1.0 }).unwrap().with_adapter(Some(a))
    }).collect();
    Case { w, f }
}

/// The output rows of `nt` tokens, `ys` floats apart, that the products leave from a y of 7s.
fn sevens(g: &dyn Backend, nt: usize, ys: usize) -> Buf { up(g, &vec![7f32; nt * ys]) }

/// `got` (with the adapter) is `plain` (without) plus `by` times B (A x), and the floats between the rows are untouched.
#[allow(clippy::too_many_arguments)]
fn check(what: &str, by: f32, f: &Factors, rows: usize, x: &[f32], xs: usize, cols: usize, got: &[f32], plain: &[f32], ys: usize) {
    let nt = got.len() / ys;
    let (mut most, mut err) = (0f32, 0f32);
    for t in 0..nt {
        let mut want = vec![0f32; rows];
        f.add(&x[t * xs..t * xs + cols], &mut want);
        for w in &mut want { *w *= by; }
        for r in 0..rows {
            let d = got[t * ys + r] - plain[t * ys + r];
            (most, err) = (most.max(want[r].abs()), err.max((d - want[r]).abs()));
        }
        assert!(got[t * ys + rows..(t + 1) * ys].iter().all(|v| *v == 7.0), "{what}: token {t} wrote past its row");
    }
    assert!(most > 0.05 && err < 4e-3 * most, "{what}: off by {err:.2e}, the step is up to {most:.2e}");
}

#[test]
fn products_add_the_adapter() {
    let _gpu = common::gpu_lock();
    for (name, g) in backends() {
        let g = &*g;
        assert!(g.adapter_steps().is_some() && rusting_strata::backend::adds_adapters(Some(name)), "{name}");
        // 448 columns are too few for the int8 GEMM's blocks: the f16 kernel takes such a matrix, or hipBLAS.
        // MXFP8 also in NemoChonk's fast mode: a backend may have GEMVs of its own for it, and these add the adapter too.
        for (ty, cols, fast) in [(GgmlType::F32, 512, false), (GgmlType::BF16, 512, false), (GgmlType::Q8_0, 512, false), (GgmlType::Q8_0, 448, false), (GgmlType::MXFP8, 512, false), (GgmlType::MXFP8, 512, true)] {
            if !ty.gpu(g.name()) { continue; }
            // SAFETY: only NemoChonk's paths read it, and the tests of this file that multiply on a GPU hold its lock.
            unsafe { if fast { std::env::set_var("STRATA_NEMO_FAST", "1") } else { std::env::remove_var("STRATA_NEMO_FAST") } }
            let name = if fast { format!("{name}, fast mode") } else { name.to_string() };
            let rows = [320, 96, 2112];
            let c = case(g, ty, &rows, cols);
            let plain: Vec<GpuTensor> = c.w.iter().map(|w| w.clone().with_adapter(None)).collect();
            // GEMVs: one row, the most a launch takes, the most a call takes; rows of x and y with a gap.
            for (nt, gap) in [(1, 0), (3, 0), (4, 32), (TMAX, 0), (TMAX, 64)] {
                let xs = cols + gap;
                let xv = rnd(nt * xs, 3, 1.0);
                let x = up(g, &xv);
                for i in 0..3 {
                    let ys = rows[i] + gap;
                    let out = |w: &GpuTensor| { let y = sevens(g, nt, ys); g.gemvn(w, x.addr(), xs, y.addr(), ys, nt).unwrap(); down::<f32>(g, &y) };
                    check(&format!("{name} {ty:?} x {cols}: gemvn {nt} rows, gap {gap}, matrix {i}"), 1.0, &c.f[i], rows[i], &xv, xs, cols, &out(&c.w[i]), &out(&plain[i]), ys);
                    if nt == 1 {
                        let out = |w: &GpuTensor| { let y = sevens(g, 1, ys); g.gemv(w, x.addr(), y.addr()).unwrap(); down::<f32>(g, &y) };
                        check(&format!("{name} {ty:?} x {cols}: gemv, matrix {i}"), 1.0, &c.f[i], rows[i], &xv, xs, cols, &out(&c.w[i]), &out(&plain[i]), ys);
                    }
                }
                if gap == 0 {
                    // The pair, once with x already quantized.
                    let xq = g.zeros::<u8>(nt * (cols + cols / 8)).unwrap();
                    g.quant_xq(x.addr(), cols, cols, nt, xq.addr()).unwrap();
                    for xq in [0, xq.addr()] {
                        let out = |w: &[GpuTensor]| {
                            let (a, b) = (sevens(g, nt, rows[0]), sevens(g, nt, rows[1]));
                            g.gemvq2(&w[0], &w[1], x.addr(), cols, xq, a.addr(), b.addr(), nt).unwrap();
                            [down::<f32>(g, &a), down::<f32>(g, &b)]
                        };
                        let (got, want) = (out(&c.w), out(&plain));
                        for i in 0..2 { check(&format!("{name} {ty:?} x {cols}: gemvq2 {nt} rows, matrix {i}"), 1.0, &c.f[i], rows[i], &xv, cols, cols, &got[i], &want[i], rows[i]); }
                    }
                }
            }
            // GEMMs: few rows, past one tile, past two, past what a step takes at once with a rest for a GEMV or a GEMM; stored and added.
            for (n, gap) in [(5, 0), (TMAX + 1, 0), (150, 64), (600, 0), (2048 + 3, 0), (2 * 2048 + 40, 64)] {
                let xs = cols + gap;
                let xv = rnd(n * xs, 5, 1.0);
                let x = up(g, &xv);
                for (i, act) in if n > 600 { &[(0, 0), (1, 2)][..] } else { &[(0, 0), (1, 2), (2, 0), (2, 2), (0, BATCHED), (0, SAME_X)][..] } {
                    let (i, act) = (*i, *act);
                    let ys = rows[i] + gap;
                    let out = |w: &GpuTensor| { let y = sevens(g, n, ys); g.gemm_dense(w, n, x.addr(), xs, y.addr(), ys, act).unwrap(); down::<f32>(g, &y) };
                    check(&format!("{name} {ty:?} x {cols}: gemm of {n} rows, gap {gap}, act {act}, matrix {i}"), 1.0, &c.f[i], rows[i], &xv, xs, cols, &out(&c.w[i]), &out(&plain[i]), ys);
                }
                // The SwiGLU on a gate of 7s, alone and beside another product: silu(7) (W x + B (A x)).
                for (how, act) in [(0, 1), (1, 1 | SAME_X)] {
                    let out = |w: &[GpuTensor]| {
                        let (y, other) = (sevens(g, n, rows[0]), sevens(g, n, rows[1]));
                        let mut f = || { g.gemm_dense(&w[1], n, x.addr(), xs, other.addr(), rows[1], 0)?; g.gemm_dense(&w[0], n, x.addr(), xs, y.addr(), rows[0], act) };
                        if how == 0 { f().unwrap() } else { g.batch(&mut f).unwrap() }
                        [down::<f32>(g, &y), down::<f32>(g, &other)]
                    };
                    let (got, want) = (out(&c.w), out(&plain));
                    for (i, by) in [(0, 7.0 / (1.0 + (-7f32).exp())), (1, 1.0)] { check(&format!("{name} {ty:?} x {cols}: SwiGLU gemm of {n} rows, way {how}, matrix {i}"), by, &c.f[i], rows[i], &xv, xs, cols, &got[i], &want[i], rows[i]); }
                }
            }
        }
    }
}

/// The MXFP8 matrices that Vulkan's fast mode stores as tiles or by column have GEMVs and a GEMM of their own, and so has
/// the prompt's GEMM of a Q8_0 or BF16 matrix with `GpuTensor::i8x`.
#[test]
fn products_of_tiles_and_columns_add_the_adapter() {
    let _gpu = common::gpu_lock();
    let (rows, cols) = (256, 4096);
    for (name, g) in backends() {
        let g = &*g;
        for (ty, i8x) in [(GgmlType::MXFP8Tiles, None), (GgmlType::MXFP8Cols, None), (GgmlType::Q8_0, Some(false)), (GgmlType::Q8_0, Some(true)), (GgmlType::BF16, Some(false)), (GgmlType::BF16, Some(true))] {
            let by_col = i8x.unwrap_or(ty == GgmlType::MXFP8Cols);
            if !(if by_col { g.mxfp8_cols_ok() } else { g.mxfp8_tiles_ok() }) { eprintln!("SKIP: {name} has no kernels for {ty:?}, i8x {i8x:?}"); continue; }
            let data = if i8x.is_some() {
                matrix(ty, rows, cols, 50)
            } else {
                let mut t = rusting_strata::quant::mxfp8_tiles(&matrix(GgmlType::MXFP8, rows, cols, 50), rows, cols);
                if by_col { rusting_strata::quant::mxfp8_cols(&mut t, rows, cols); }
                t
            };
            let f = Factors::new(5, rnd(5 * cols, 11, 3.0), rnd(rows * 5, 12, 2e-3)).unwrap();
            let mut plain = g.upload(&Tensor { ty, cols, rows, data: &data, scale: 1.0 }).unwrap();
            plain.i8x = i8x;
            let w = plain.clone().with_adapter(Adapter::upload(g, &[(rows, cols, &f)]).unwrap().0.pop());
            for n in [1, TMAX, 300] {
                let xv = rnd(n * cols, 3, 1.0);
                let x = up(g, &xv);
                let out = |w: &GpuTensor| {
                    let y = sevens(g, n, rows);
                    if n <= TMAX { g.gemvn(w, x.addr(), cols, y.addr(), rows, n).unwrap() } else { g.gemm_dense(w, n, x.addr(), cols, y.addr(), rows, 0).unwrap() }
                    down::<f32>(g, &y)
                };
                check(&format!("{name} {ty:?}, i8x {i8x:?}: {n} rows"), 1.0, &f, rows, &xv, cols, cols, &out(&w), &out(&plain), rows);
            }
        }
    }
}

/// In a batch and in `adapters_after` the steps come behind all the products: two matrices share A and x, and the A of the first also
/// has another input, which needs its own A x. A recorded graph replays them.
#[test]
fn grouped_products_add_their_adapters() {
    let _gpu = common::gpu_lock();  // HIP: no copy in one thread while another records a graph
    for (name, g) in backends() {
        let g = &*g;
        let (rows, cols) = ([320, 96, 2112, 64], 512);
        let c = case(g, GgmlType::BF16, &rows, cols);
        let plain: Vec<GpuTensor> = c.w.iter().map(|w| w.clone().with_adapter(None)).collect();
        for nt in [1, 4, 40] {
            let (av, bv) = (rnd(nt * cols, 7, 1.0), rnd(nt * cols, 8, 1.0));
            let (a, b) = (up(g, &av), up(g, &bv));
            let jobs = [(0, &a, &av), (1, &a, &av), (2, &a, &av), (3, &a, &av), (0, &b, &bv)];
            let run = |w: &[GpuTensor], how: usize| -> Vec<Vec<f32>> {
                let ys: Vec<Buf> = jobs.iter().map(|j| sevens(g, nt, rows[j.0])).collect();
                let mut f = || jobs.iter().zip(&ys).try_for_each(|(&(i, x, _), y)| {
                    if nt <= 4 { g.gemvn(&w[i], x.addr(), cols, y.addr(), rows[i], nt) } else { g.gemm_dense(&w[i], nt, x.addr(), cols, y.addr(), rows[i], 0) }
                });
                match how {
                    0 => f().unwrap(),
                    1 => g.batch(&mut f).unwrap(),
                    2 => g.adapters_after(&mut f).unwrap(),
                    3 => g.adapters_after(&mut || g.batch(&mut f)).unwrap(),
                    _ => {
                        for _ in 0..2 {
                            for y in &ys { g.put(&vec![0f32; y.len() / 4], y, 0).unwrap(); }
                            g.graph(77, &mut f).unwrap();
                        }
                        g.sync().unwrap();
                        g.graph_drop(77).unwrap();
                    }
                }
                ys.iter().map(|y| down::<f32>(g, y)).collect()
            };
            let want = run(&plain, 0);
            for how in 0..if nt <= 4 { 5 } else { 4 } {
                let got = run(&c.w, how);
                for (j, &(i, _, x)) in jobs.iter().enumerate() {
                    check(&format!("{name}, {nt} rows, way {how}, product {j}"), 1.0, &c.f[i], rows[i], x, cols, cols, &got[j], &want[j], rows[i]);
                }
            }
            // A group that fails leaves no step behind for the next product.
            let lost = sevens(g, nt, rows[0]);
            assert!(g.batch(&mut || { g.gemvn(&c.w[0], a.addr(), cols, lost.addr(), rows[0], 1)?; anyhow::bail!("no") }).is_err());
            let (was, other) = (down::<f32>(g, &lost), sevens(g, 1, rows[1]));
            g.gemvn(&c.w[1], b.addr(), cols, other.addr(), rows[1], 1).unwrap();
            assert_eq!(down::<f32>(g, &lost), was, "{name}");
        }
    }
}

/// What fuses a product with something else must not take a matrix with an adapter in silence.
#[test]
fn fused_products_refuse_an_adapter() {
    let _gpu = common::gpu_lock();
    for (name, g) in backends() {
        let g = &*g;
        let cols = 512;
        let c = case(g, GgmlType::Q8_0, &[2048, 96, 64], cols);
        let (x, y, z) = (up(g, &rnd(8 * cols, 3, 1.0)), sevens(g, 8, 2048), sevens(g, 8, 2048));
        let ids = up(g, &[3i32, 1]);
        assert!(g.gemm_dense(&c.w[2], 8, x.addr(), cols, y.addr(), 2048, 1).is_err(), "{name}: SwiGLU in the GEMM, rows of y with a gap");
        assert!(g.gemv_rows(&c.w[0], x.addr(), ids.addr(), 2, y.addr()).is_err(), "{name}: rows of a matrix");
        assert!(g.gemv_rows_n(&c.w[0], x.addr(), cols, 0, ids.addr(), 2, y.addr(), 2).is_err(), "{name}: rows of a matrix");
        for (a, b) in [(&c.w[0], &c.w[1].clone().with_adapter(None)), (&c.w[0].clone().with_adapter(None), &c.w[1])] {
            assert!(!g.gemvq2_silu(a, b, x.addr(), 0, y.addr(), z.addr(), 0.25, 1).unwrap(), "{name}: silu in the GEMV");
        }
        assert!(!g.hc_up_mix_q(&c.w[0], x.addr(), x.addr(), y.addr(), cols, 4, 1, z.addr()).unwrap(), "{name}: the mix in the GEMV");
        assert!(down::<f32>(g, &y).iter().chain(&down::<f32>(g, &z)).all(|v| *v == 7.0), "{name}: something ran");
    }
}

/// The kernels of a prompt chunk in fast mode (`Backend::set_chunk_kernels`) multiply with weights that took the adapter when they were turned for it: they are as
/// far from W x + B (A x) on the CPU as the same kernels are with W + B A for their weights, for every format and with rows of floats and of halves.
#[test]
fn prompt_kernels_take_the_adapter_into_the_weights() {
    use rusting_strata::vulkan::nemo_chunk::{HALF_X, HALF_Y, KEEP_W};
    use rayon::prelude::*;
    let _gpu = common::gpu_lock();
    let Some((_, g)) = backends().into_iter().find(|b| b.0 == "vulkan") else { return eprintln!("SKIP: no Vulkan device") };
    let g = &*g;
    g.set_chunk_kernels(true);
    if !g.nemo_halves_ok(3072) { return eprintln!("SKIP: the card does not take the kernels"); }
    // 300 positions: a full tile of each kernel and a part of one.
    const N: usize = 300;
    struct M { ty: GgmlType, on: GpuTensor, plain: GpuTensor, sum: GpuTensor, v: Vec<f32>, f: Factors }
    // Its adapter moves the products about as much as W makes them.
    let make = |ty: GgmlType, i8x: Option<bool>, rows: usize, cols: usize, rank: usize, seed: u64| {
        let from = if matches!(ty, GgmlType::MXFP8Tiles | GgmlType::MXFP8Cols) { GgmlType::MXFP8 } else { ty };
        let mut data = matrix(from, rows, cols, seed);
        let mut v = vec![0f32; rows * cols];
        v.par_chunks_exact_mut(cols).zip(data.par_chunks_exact(data.len() / rows)).for_each(|(v, d)| rusting_strata::quant::dequant_row(from, d, v));
        if from != ty {
            data = rusting_strata::quant::mxfp8_tiles(&data, rows, cols);
            if ty == GgmlType::MXFP8Cols { rusting_strata::quant::mxfp8_cols(&mut data, rows, cols); }
        }
        let f = Factors::new(rank, rnd(rank * cols, seed + 1, 1.0), rnd(rows * rank, seed + 2, 0.1 / (rank as f32).sqrt())).unwrap();
        let mut plain = g.upload(&Tensor { ty, cols, rows, data: &data, scale: 0.75 }).unwrap();
        plain.i8x = i8x;
        let on = plain.clone().with_adapter(Adapter::upload(g, &[(rows, cols, &f)]).unwrap().0.pop());
        v.iter_mut().for_each(|v| *v *= 0.75);
        // W + B A as a matrix of its own, for the same kernel: BF16 for the int8 ones, F32 for those of halves.
        let mut sum = v.clone();
        sum.par_chunks_exact_mut(cols).zip(f.b.par_chunks_exact(rank)).for_each(|(w, b)| for (b, a) in b.iter().zip(f.a.chunks_exact(cols)) { for (w, a) in w.iter_mut().zip(a) { *w += b * a; } });
        let int8 = i8x.or(match ty { GgmlType::MXFP8Tiles => Some(false), GgmlType::MXFP8Cols => Some(true), _ => None });
        let (ty_sum, data): (_, Vec<u8>) = if int8.is_some() { (GgmlType::BF16, sum.iter().flat_map(|v| half::bf16::from_f32(*v).to_le_bytes()).collect()) } else { (GgmlType::F32, sum.iter().flat_map(|v| v.to_le_bytes()).collect()) };
        let mut sum = g.upload(&Tensor { ty: ty_sum, cols, rows, data: &data, scale: 1.0 }).unwrap();
        sum.i8x = int8;
        M { ty, on, plain, sum, v, f }
    };
    // The product on the CPU, with and without the adapter.
    let cpu = |m: &M, x: &[f32], with: bool| -> Vec<f32> {
        let (rows, cols) = (m.on.rows, m.on.cols);
        let mut y = vec![0f32; N * rows];
        y.par_chunks_exact_mut(rows).zip(x.par_chunks_exact(cols)).for_each(|(y, x)| {
            for (y, w) in y.iter_mut().zip(m.v.chunks_exact(cols)) { *y = rusting_strata::weights::dot(w, x); }
            if with { m.f.add(x, y); }
        });
        y
    };
    let off = |got: &[f32], want: &[f32]| {
        let sq = |v: &mut dyn Iterator<Item = f32>| v.map(|v| v as f64 * v as f64).sum::<f64>();
        (sq(&mut got.iter().zip(want).map(|(a, b)| a - b)) / sq(&mut want.iter().copied())).sqrt()
    };
    let halves = |b: &Buf| -> Vec<f32> { down::<u16>(g, b).into_iter().map(|v| half::f16::from_bits(v).to_f32()).collect() };
    let held = |what: String, got: [&[f32]; 2], want: [&[f32]; 2]| {
        let (with, sum, step) = (off(got[0], want[0]), off(got[1], want[0]), off(want[1], want[0]));
        eprintln!("adapters: {what}: {with:.1e} from the CPU, the kernel with the sum for its weights {sum:.1e}, the adapter itself {step:.2}");
        assert!(got[0].iter().all(|v| v.is_finite()) && with < 1.2 * sum + 2e-4 && step > 0.2 && sum < 0.03, "{what}: {with:.2e}, the sum {sum:.2e}");
    };
    let cases = [(GgmlType::MXFP8Tiles, None, 512, 2048, 70), (GgmlType::MXFP8Cols, None, 256, 4096, 64), (GgmlType::Q8_0, Some(false), 256, 2048, 3), (GgmlType::Q8_0, Some(true), 256, 4096, 20),
        (GgmlType::BF16, Some(false), 256, 1024, 64), (GgmlType::BF16, Some(true), 256, 4096, 5), (GgmlType::MXFP8, None, 512, 768, 64), (GgmlType::BF16, None, 768, 384, 130), (GgmlType::F32, None, 512, 384, 7),
        (GgmlType::Q8_0, None, 512, 384, 64), (GgmlType::Q8_0, None, 768, 1536, 5)];
    for (i, (ty, i8x, rows, cols, rank)) in cases.into_iter().enumerate() {
        let m = make(ty, i8x, rows, cols, rank, 100 + 10 * i as u64);
        let by_col = i8x.unwrap_or(ty == GgmlType::MXFP8Cols);
        // By column the kernel takes the squares of a ReLU, never below zero. As halves, so that both forms of x hold the same.
        let xv: Vec<f32> = rnd(N * cols, 3, 1.0).into_iter().map(|v| half::f16::from_f32(if by_col { v.abs() } else { v }).to_f32()).collect();
        let xh: Vec<u16> = xv.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        let (x, xh, want) = (up(g, &xv), up(g, &xh), [cpu(&m, &xv, true), cpu(&m, &xv, false)]);
        // Q8_0 outside int8 has a kernel of these only for rows of halves.
        for flags in if by_col { &[0, HALF_Y, HALF_X | HALF_Y][..] } else if ty == GgmlType::Q8_0 && i8x.is_none() { &[HALF_Y][..] } else { &[0, HALF_Y][..] } {
            let [on, sum, plain] = [&m.on, &m.sum, &m.plain].map(|w| {
                let y = g.zeros::<f32>(N * rows).unwrap();
                g.gemm_dense(w, N, if flags & HALF_X != 0 { xh.addr() } else { x.addr() }, cols, y.addr(), rows, *flags).unwrap();
                if flags & HALF_Y != 0 { halves(&y)[..N * rows].to_vec() } else { down::<f32>(g, &y) }
            });
            held(format!("{ty:?}, i8x {i8x:?}, rank {rank}, flags {flags:x}"), [&on, &sum], [&want[0], &want[1]]);
            let (plain, sum) = (off(&plain, &want[1]), off(&sum, &want[0]));
            assert!(plain < 1.2 * sum + 2e-4, "{ty:?}, i8x {i8x:?}, flags {flags:x}, no adapter: {plain:.2e}, the sum {sum:.2e}");
        }
        if by_col || i8x.is_none() && ty != GgmlType::MXFP8Tiles { continue; }
        // The squared ReLU belongs behind the adapter.
        let act = |y: &[f32]| y.iter().map(|y| (40.0 * (y / 40.0).tanh()).max(0.0).powi(2)).collect::<Vec<f32>>();
        for half in [false, true] {
            let got = [&m.on, &m.sum].map(|w| {
                let y = g.zeros::<f32>(N * rows).unwrap();
                assert!(g.gemm_relu_sqr(w, N, x.addr(), cols, y.addr(), rows, 40.0, half).unwrap(), "{ty:?}: no squared ReLU");
                if half { halves(&y)[..N * rows].to_vec() } else { down::<f32>(g, &y) }
            });
            held(format!("{ty:?}, i8x {i8x:?}, squared ReLU, halves {half}"), [&got[0], &got[1]], [&act(&want[0]), &act(&want[1])]);
        }
    }
    // A mixer's six projections side by side, alpha and beta (few rows, a step of their own behind the product) among them: an adapter on all, or on some. Then the
    // same once more on the weights that lie there, and without the adapters: what was turned with them must not be taken for the plain ones.
    let cols = 1024;
    let ms: Vec<M> = [(GgmlType::MXFP8Tiles, 256), (GgmlType::MXFP8Tiles, 512), (GgmlType::MXFP8Tiles, 256), (GgmlType::BF16, 24), (GgmlType::BF16, 72), (GgmlType::MXFP8Tiles, 256)].into_iter().enumerate()
        .map(|(i, (ty, rows))| make(ty, None, rows, cols, 16, 300 + 10 * i as u64)).collect();
    let xv = rnd(N * cols, 4, 1.0);
    let x = up(g, &xv);
    let want: Vec<[Vec<f32>; 2]> = ms.iter().map(|m| [cpu(m, &xv, true), cpu(m, &xv, false)]).collect();
    for (half, again, on) in [(true, false, [true; 6]), (true, true, [true; 6]), (true, true, [false; 6]), (false, false, [false, true, false, true, false, true]), (false, true, [true, false, true, false, true, false])] {
        let ws: [&GpuTensor; 6] = std::array::from_fn(|i| if on[i] { &ms[i].on } else { &ms[i].plain });
        let ys: Vec<Buf> = ms.iter().map(|m| g.zeros::<f32>(N * m.on.rows).unwrap()).collect();
        assert!(g.nemo_mixer_chunk(&ws, N, x.addr(), cols, &std::array::from_fn(|i| (ys[i].addr(), ms[i].on.rows)), again, half).unwrap(), "no mixer");
        for (i, m) in ms.iter().enumerate() {
            let got = if half && i < 3 { halves(&ys[i])[..N * m.on.rows].to_vec() } else { down::<f32>(g, &ys[i]) };
            let (at, other) = (off(&got, &want[i][!on[i] as usize]), off(&got, &want[i][on[i] as usize]));
            assert!(at < 0.03 && other > 0.2, "mixer, halves {half}, again {again}, adapters {on:?}: matrix {i} ({:?}) is {at:.2e} off, {other:.2e} from the product {} its adapter", m.ty, if on[i] { "without" } else { "with" });
        }
    }
    // `gemm_writes_halves`, by which a model decides on halves, says what `gemm_dense` then does.
    for (ty, i8x, rows, cols, there) in [(GgmlType::BF16, None, 512, 1536, true), (GgmlType::MXFP8Tiles, None, 512, 1024, true), (GgmlType::Q8_0, Some(false), 512, 1024, true), (GgmlType::BF16, None, 256, 1024, false),
        (GgmlType::Q8_0, None, 512, 1536, true), (GgmlType::Q6K, None, 512, 1536, false)] {
        let m = make(ty, i8x, rows, cols, 4, 500);
        let (x, y) = (g.zeros::<f32>(N * cols).unwrap(), g.zeros::<f32>(N * rows).unwrap());
        for w in [&m.on, &m.plain] {
            assert_eq!((g.gemm_writes_halves(w, false), g.gemm_dense(w, N, x.addr(), cols, y.addr(), rows, HALF_Y).is_ok()), (there, there), "{ty:?}, i8x {i8x:?}, {rows} x {cols}");
        }
    }
    // Weights that stay from one chunk part to the next.
    let (a, y) = (&ms[0], g.zeros::<f32>(N * 256).unwrap());
    for (w, k) in [(&a.on, 0), (&a.plain, 1), (&a.on, 0)] {
        g.gemm_dense(w, N, x.addr(), cols, y.addr(), 256, KEEP_W | rusting_strata::backend::SAME_W).unwrap();
        assert!(off(&down::<f32>(g, &y), &want[0][k]) < 0.03, "weights that lay there from another product");
    }
}
