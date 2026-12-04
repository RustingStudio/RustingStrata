//! Trellis (TQK6/TQK7) kernel probe at the Qwen3.8-Flash-Next (Gyro-S) shapes: output digests (bitwise A/B across
//! kernel builds) and timings. Run with --ignored --nocapture.
mod common;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::backend::GpuTensor;
use rusting_strata::quant::GgmlType;

fn data(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    let mut rnd = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    let (bb, n) = (ty.block_bytes(), rows * cols / 128);
    (0..n).flat_map(|_| {
        let mut b: Vec<u8> = (0..bb).map(|_| rnd() as u8).collect();
        b[0..2].copy_from_slice(&half::f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4).to_le_bytes());
        b
    }).collect()
}
fn xs(n: usize) -> Vec<f32> { (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect() }
fn digest(v: &[f32]) -> u64 { v.iter().fold(0xcbf29ce484222325u64, |h, f| (h ^ f.to_bits() as u64).wrapping_mul(0x100000001b3)) }
fn time(gpu: &dyn Backend, mut f: impl FnMut()) -> f64 {
    for _ in 0..20 { f(); }
    gpu.sync().unwrap();
    let mut v: Vec<f64> = (0..7).map(|_| {
        let t0 = std::time::Instant::now();
        for _ in 0..100 { f(); }
        gpu.sync().unwrap();
        t0.elapsed().as_secs_f64() / 100.0 * 1e6
    }).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[3]
}

#[test]
#[ignore]
fn tq_probe() {
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        let ne = 16;
        for (ty, rows, cols) in [(GgmlType::TQK6, 640, 2560), (GgmlType::TQK7, 2560, 640)] {
            let d = data(ty, ne * rows, cols, cols as u32);
            let dw = gpu.alloc(d.len()).unwrap();
            gpu.htod(&d, &dw, 0).unwrap();
            let eb = d.len() / ne;
            // Decode MoE GEMV: 10 experts; gate/up share one x (xg = 10) and run as a pair, down one x per slot.
            let ids: Vec<i32> = (0..10).map(|i| (i * 7 % ne) as i32).collect();
            let di = up(gpu, &ids);
            let x = xs(10 * cols);
            let dx = up(gpu, &x);
            let gu = ty == GgmlType::TQK6;
            let dy = gpu.zeros::<f32>(2 * 10 * rows).unwrap();
            let xg = if gu { 10 } else { 1 };
            let pair = if gu { Some(((eb / 2) as i64, (10 * rows * 4) as i64)) } else { None };
            let run = || gpu.moe_gemv(ty, rows, cols, dw.addr(), eb, di.addr(), 10, dx.addr(), cols, xg, dy.addr(), pair, 0).unwrap();
            let us = time(gpu, run);
            run();
            eprintln!("{bk} {} moe_gemv {rows}x{cols} k10{}: {us:8.2} us digest {:016x}", ty.name(), if gu { " pair" } else { "" }, digest(&down::<f32>(gpu, &dy)));
            // Dense GEMV (shared expert shape) and gemvn of 3 tokens.
            let b = gpu.alloc(eb).unwrap();
            gpu.htod(&d[..eb], &b, 0).unwrap();
            let t = GpuTensor::new(ty, rows, cols, b);
            let run = || gpu.gemv(&t, dx.addr(), dy.addr()).unwrap();
            let us = time(gpu, run);
            run();
            eprintln!("{bk} {} gemv {rows}x{cols}: {us:8.2} us digest {:016x}", ty.name(), digest(&down::<f32>(gpu, &dy)[..rows]));
            let run = || gpu.gemvn(&t, dx.addr(), cols, dy.addr(), rows, 3).unwrap();
            let us = time(gpu, run);
            run();
            eprintln!("{bk} {} gemvn3 {rows}x{cols}: {us:8.2} us digest {:016x}", ty.name(), digest(&down::<f32>(gpu, &dy)[..3 * rows]));
            // Prefill expert GEMM: every expert with c positions.
            for c in [8usize, 32, 64, 128] {
                let m = ne * c;
                let tiles: Vec<u64> = (0..ne).flat_map(|e| [dw.addr() + (e * eb) as u64, (c * e) as u64 | (c as u64) << 32]).collect();
                let (dtl, dxm) = (up(gpu, &tiles), up(gpu, &xs(m * cols)));
                let dym = gpu.zeros::<f32>(m * rows).unwrap();
                let run = || gpu.gemm(ty, rows, cols, dtl.addr(), ne, dxm.addr(), cols, m, 0, dym.addr(), rows, 0).unwrap();
                let us = time(gpu, run);
                run();
                eprintln!("{bk} {} gemm {ne}x{rows}x{cols} c{c:3}: {us:8.2} us digest {:016x}", ty.name(), digest(&down::<f32>(gpu, &dym)));
            }
        }
    }
}
