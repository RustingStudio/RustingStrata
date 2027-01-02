//! `GgmlType::MXFP8Tiles` against the MXFP8 kernels: the GEMV up to rounding, the GEMM as far off as the
//! rounding of both factors to 8-bit integers makes it.
use rusting_strata::{backend::{Backend, Buf}, quant::{GgmlType, mxfp8_tiles}, weights::Tensor};
mod common;

/// The values of an MXFP8 matrix.
fn values(mx: &[u8]) -> Vec<f32> {
    mx.chunks_exact(33).flat_map(|b| b[1..].iter().map(|&q| {
        let (e, m) = ((q >> 3 & 15) as i32, (q & 7) as f32);
        let v = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
        v * 2f32.powi(b[0] as i32 - 127) * if q & 0x80 != 0 { -1.0 } else { 1.0 }
    })).collect()
}

/// Per row the largest |value| and the mean square, with `turn` of the row's values through the Hadamard matrix, each 1024 of them.
fn rows_of(v: &[f32], cols: usize, turn: bool) -> Vec<(f64, f64)> {
    v.chunks_exact(cols).map(|r| {
        let mut r = r.to_vec();
        if turn { for b in r.chunks_exact_mut(1024) { let mut s = 1; while s < 1024 { for i in 0..1024 { if i & s == 0 { let (p, q) = (b[i], b[i + s]); (b[i], b[i + s]) = (p + q, p - q); } } s *= 2; } for v in b { *v /= 32.0; } } }
        (r.iter().fold(0f64, |m, v| m.max(v.abs() as f64)), r.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / cols as f64)
    }).collect()
}

/// How far off the products of all rows are, root mean square, when x is rounded in steps of a row's largest value over `end` and W in steps
/// of a row's largest over 127, each error spread evenly over a step. A zero of x stays one.
fn rounding(w: &[(f64, f64)], x: &[(f64, f64)], used: &[usize], cols: usize, end: f64) -> f64 {
    let (n, m) = (x.len() as f64, w.len() as f64);
    let of_x = x.iter().zip(used).map(|(x, &u)| (x.0 / end).powi(2) * u as f64).sum::<f64>() / n * w.iter().map(|w| w.1).sum::<f64>() / m;
    let of_w = w.iter().map(|w| (w.0 / 127.0).powi(2)).sum::<f64>() / m * x.iter().map(|x| x.1).sum::<f64>() / n * cols as f64;
    ((of_x + of_w) / 12.0).sqrt()
}

#[test]
fn tiles_match_the_rows() {
    let _gpu = common::gpu_lock();
    let Ok(vk) = rusting_strata::vulkan::Vk::new(0) else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    if !g.mxfp8_tiles_ok() { return eprintln!("SKIP: no uint8 cooperative matrices"); }
    let mut s = 7u64; let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    for (rows, cols) in [(256usize, 3072usize), (4096, 3072), (3072, 8192), (128, 1024)] {
        let mut mx = vec![0u8; rows * cols / 32 * 33];
        for b in mx.chunks_exact_mut(33) { b[0] = 112 + (rnd() % 4) as u8; for q in &mut b[1..] { *q = (rnd() % 120) as u8 | (rnd() as u8 & 0x80); } }
        let wr = rows_of(&values(&mx), cols, true);
        let a = g.upload(&Tensor { ty: GgmlType::MXFP8, cols, rows, data: &mx, scale: 1.0 }).unwrap();
        let b = g.upload(&Tensor { ty: GgmlType::MXFP8Tiles, cols, rows, data: &mxfp8_tiles(&mx, rows, cols), scale: 1.0 }).unwrap();
        for n in [1usize, 4, 5, 300, 3000] {
            // Two inputs in the same buffer one after the other, then a second matrix call on the same: the kept rows of x.
            let x = g.alloc(4 * n * cols).unwrap();
            let run = |t, y: &Buf| if n <= 4 { g.gemvn(t, x.addr(), cols, y.addr(), rows, n).unwrap() } else { g.gemm_dense(t, n, x.addr(), cols, y.addr(), rows, 0).unwrap() };
            for pass in 0..2 {
                let xv: Vec<f32> = (0..n * cols).map(|_| (0..4).map(|_| (rnd() % 1001) as f32 / 500.0 - 1.0).sum::<f32>()).collect();
                g.put(&xv, &x, 0).unwrap();
                let (ya, yb, yc) = (g.alloc(4 * n * rows).unwrap(), g.alloc(4 * n * rows).unwrap(), g.alloc(4 * n * rows).unwrap());
                run(&a, &ya); run(&b, &yb); run(&b, &yc);
                let get = |y: &Buf| g.get::<f32>(y, 0, n * rows).unwrap();
                let (va, vb) = (get(&ya), get(&yb));
                assert!(vb.iter().all(|v| v.is_finite()) && vb == get(&yc), "{rows} x {cols}, {n}: second call");
                let e = (va.iter().zip(&vb).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>() / va.iter().map(|p| (*p as f64).powi(2)).sum::<f64>()).sqrt();
                let rms = (va.iter().map(|p| (*p as f64).powi(2)).sum::<f64>() / va.len() as f64).sqrt();
                let most = if n <= 4 { 2e-3 } else { 1.15 * rounding(&wr, &rows_of(&xv, cols, true), &vec![cols; n], cols, 127.0) / rms };
                println!("{rows} x {cols}, {n} rows, pass {pass}: {e:.2e}, at most {most:.2e}");
                assert!(e < most, "{rows} x {cols}, {n} rows, pass {pass}: {e:.2e}, at most {most:.2e}");
            }
        }
    }
}

/// `GgmlType::MXFP8Cols` gives the bits of `GgmlType::MXFP8Tiles`, whatever share of x is zero, for one input and a few. A prompt's products,
/// in 8-bit integers and for an x without a value below 0, are within their rounding of the same.
#[test]
fn columns_match_the_tiles() {
    let _gpu = common::gpu_lock();
    let Ok(vk) = rusting_strata::vulkan::Vk::new(0) else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    if !g.mxfp8_cols_ok() { return eprintln!("SKIP: no kernels for MXFP8 by column"); }
    let mut s = 11u64; let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    for (rows, cols) in [(256usize, 4096usize), (3072, 4096), (3072, 12288), (1024, 8192), (2048, 4096), (4096, 4096)] {
        let mut mx = vec![0u8; rows * cols / 32 * 33];
        for b in mx.chunks_exact_mut(33) { b[0] = 112 + (rnd() % 4) as u8; for q in &mut b[1..] { *q = (rnd() % 120) as u8 | (rnd() as u8 & 0x80); } }
        let mut t = mxfp8_tiles(&mx, rows, cols);
        let wr = rows_of(&values(&mx), cols, false);
        let a = g.upload(&Tensor { ty: GgmlType::MXFP8Tiles, cols, rows, data: &t, scale: 0.75 }).unwrap();
        rusting_strata::quant::mxfp8_cols(&mut t, rows, cols);
        let b = g.upload(&Tensor { ty: GgmlType::MXFP8Cols, cols, rows, data: &t, scale: 0.75 }).unwrap();
        for n in [1usize, 2, 4, 5, 129, 300, 3000] { for keep in [0u64, 3, 49, 100] {
            let xv: Vec<f32> = (0..n * cols).map(|_| if rnd() % 100 < keep { let v = (rnd() % 100003 + 1) as f32 / 40000.0; if n <= 4 && rnd() % 4 == 0 { -v } else { v * v } } else { 0.0 }).collect();
            let (x, ya, yb) = (g.alloc(4 * n * cols).unwrap(), g.alloc(4 * n * rows).unwrap(), g.alloc(4 * n * rows).unwrap());
            g.put(&xv, &x, 0).unwrap();
            for at in (0..n).step_by(4) { g.gemvn(&a, x.addr() + (4 * at * cols) as u64, cols, ya.addr() + (4 * at * rows) as u64, rows, 4.min(n - at)).unwrap(); }
            if n <= 4 { g.gemvn(&b, x.addr(), cols, yb.addr(), rows, n).unwrap() } else { g.gemm_dense(&b, n, x.addr(), cols, yb.addr(), rows, 0).unwrap() }
            let (va, vb): (Vec<f32>, Vec<f32>) = (g.get(&ya, 0, n * rows).unwrap(), g.get(&yb, 0, n * rows).unwrap());
            assert!(keep == 0 || va.iter().any(|v| *v != 0.0), "{rows} x {cols}, {n} inputs, {keep} % not zero: all products are zero");
            if n <= 4 {
                let d = va.iter().zip(&vb).filter(|(p, q)| p.to_bits() != q.to_bits()).count();
                assert!(d == 0, "{rows} x {cols}, {n} inputs, {keep} % not zero: {d} of {} values differ", va.len());
            } else {
                let e = (va.iter().zip(&vb).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>() / va.len() as f64).sqrt();
                let used: Vec<usize> = xv.chunks_exact(cols).map(|r| r.iter().filter(|v| **v != 0.0).count()).collect();
                let most = 1.15 * 0.75 * rounding(&wr, &rows_of(&xv, cols, false), &used, cols, 255.0);
                println!("{rows} x {cols}, {n} inputs, {keep} % not zero: {e:.2e}, at most {most:.2e}");
                assert!(e <= most, "{rows} x {cols}, {n} inputs, {keep} % not zero: {e:.2e} off, at most {most:.2e}");
            }
        } }
    }
}

/// A prompt's products of a Q8_0 or BF16 matrix with `GpuTensor::i8x`, in tiles and by column, against the CPU's: within the rounding to one
/// factor a row. Every value of W is its own, so a block, row or run out of place shows.
#[test]
fn q8_0_and_bf16_products_match_the_cpu() {
    use rayon::prelude::*;
    let _gpu = common::gpu_lock();
    let Ok(vk) = rusting_strata::vulkan::Vk::new(0) else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    if !g.mxfp8_cols_ok() { return eprintln!("SKIP: no kernels for int8 products by column"); }
    let mut s = 5u64; let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    for (rows, cols, by_col) in [(4096usize, 3072usize, false), (128, 1024, false), (3072, 4096, true), (3072, 12288, true)] { for bf16 in [false, true] {
        let mut w = vec![0u8; rows * cols / 32 * 34];
        // Factors of 2^-7 to 2^-10 times 1 to 2.
        for b in w.chunks_exact_mut(34) { b[..2].copy_from_slice(&((5 + rnd() % 4) as u16 * 1024 + (rnd() % 1024) as u16).to_le_bytes()); for q in &mut b[2..] { *q = (rnd() % 255) as u8 ^ 0x80; } }
        let mut v: Vec<f32> = w.chunks_exact(34).flat_map(|b| {
            let h = u16::from_le_bytes([b[0], b[1]]);
            let d = (1.0 + (h & 1023) as f32 / 1024.0) * 2f32.powi((h >> 10) as i32 - 15);
            b[2..].iter().map(move |&q| q as i8 as f32 * d).collect::<Vec<_>>()
        }).collect();
        if bf16 {
            for v in &mut v { *v = f32::from_bits(v.to_bits() & 0xFFFF0000); }
            w = v.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        }
        let ty = if bf16 { GgmlType::BF16 } else { GgmlType::Q8_0 };
        let mut t = g.upload(&Tensor { ty, cols, rows, data: &w, scale: 0.75 }).unwrap();
        t.i8x = Some(by_col);
        let (n, end) = (300usize, if by_col { 255.0 } else { 127.0 });
        let xv: Vec<f32> = (0..n * cols).map(|_| { let a = (rnd() % 1001) as f32 / 500.0 - 1.0; if by_col { a.max(0.0).powi(2) } else { a } }).collect();
        let (x, y) = (g.alloc(4 * n * cols).unwrap(), g.alloc(4 * n * rows).unwrap());
        g.put(&xv, &x, 0).unwrap();
        g.gemm_dense(&t, n, x.addr(), cols, y.addr(), rows, 0).unwrap();
        let got = g.get::<f32>(&y, 0, n * rows).unwrap();
        let want: Vec<f32> = (0..n * rows).into_par_iter().map(|i| 0.75 * xv[i / rows * cols..][..cols].iter().zip(&v[i % rows * cols..][..cols]).map(|(a, b)| a * b).sum::<f32>()).collect();
        let e = (want.iter().zip(&got).map(|(p, q)| ((p - q) as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        let rms = (want.iter().map(|p| (*p as f64).powi(2)).sum::<f64>() / want.len() as f64).sqrt();
        let used: Vec<usize> = xv.chunks_exact(cols).map(|r| r.iter().filter(|v| **v != 0.0).count()).collect();
        let most = 1.15 * 0.75 * rounding(&rows_of(&v, cols, !by_col), &rows_of(&xv, cols, !by_col), &used, cols, end);
        println!("{} {rows} x {cols}, by column {by_col}: {:.2e} of the products, at most {:.2e}", ty.name(), e / rms, most / rms);
        assert!(e <= most, "{rows} x {cols}, by column {by_col}: {:.2e} of the products off, at most {:.2e}", e / rms, most / rms);
    } }
}

/// Products that may use the int8 weights of an earlier call (`SAME_W`) give the bits of products that turn W again: matrices that fit beside each
/// other, as in a recurrent layer, and ones of which the second takes the place of the first.
#[test]
fn kept_weights_give_the_same_bits() {
    use rusting_strata::backend::{SAME_W, SAME_X};
    let _gpu = common::gpu_lock();
    let Ok(vk) = rusting_strata::vulkan::Vk::new(0) else { return eprintln!("SKIP: no Vulkan device") };
    let g: &dyn Backend = &vk;
    if !g.mxfp8_tiles_ok() { return eprintln!("SKIP: no uint8 cooperative matrices"); }
    let (mut s, cols, n) = (13u64, 3072usize, 300usize);
    let mut rnd = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    for rows in [&[3072usize, 9216, 4608, 1536][..], &[12288, 9216]] {
        let ts: Vec<_> = rows.iter().map(|&rows| {
            let w: Vec<u8> = (0..rows * cols).flat_map(|_| (0x3C00 + (rnd() % 256) as u16 | (rnd() as u16 & 0x8000)).to_le_bytes()).collect();
            let mut t = g.upload(&Tensor { ty: GgmlType::BF16, cols, rows, data: &w, scale: 1.0 }).unwrap();
            t.i8x = Some(false);
            t
        }).collect();
        let x = g.alloc(4 * n * cols).unwrap();
        for run in 0..3 {
            g.put(&(0..n * cols).map(|_| (rnd() % 1001) as f32 / 500.0 - 1.0).collect::<Vec<f32>>(), &x, 0).unwrap();
            let products = |same_w: i32| -> Vec<Vec<f32>> {
                let ys: Vec<Buf> = ts.iter().map(|t| g.alloc(4 * n * t.rows).unwrap()).collect();
                for (i, (t, y)) in ts.iter().zip(&ys).enumerate() { g.gemm_dense(t, n, x.addr(), cols, y.addr(), t.rows, if i == 0 { 0 } else { SAME_X } | same_w).unwrap(); }
                ts.iter().zip(&ys).map(|(t, y)| g.get(y, 0, n * t.rows).unwrap()).collect()
            };
            // The first flagged run reads what the run before left.
            let kept = products(if run == 0 { 0 } else { SAME_W });
            assert!(kept.iter().all(|y| y.iter().any(|v| *v != 0.0)) && kept == products(0), "{rows:?}, run {run}");
        }
    }
}
