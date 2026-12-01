//! CPU routed-expert microbenchmark at DeepSeek-V4.1-Flash shapes (n_embd 4096, expert FFN 2048, 6 used), on random
//! weights in RAM (larger than the CPU caches). No GPU, no model file. Run it on the host that will serve the model
//! to pick `--threads`:
//!     cargo run --release --example ds_cpu_bench -- [types, default Q4_K,IQ2_XXS] [threads, default all] [tokens per expert, default 8] [n_embd, default 4096] [expert FFN, default 2048]
//! Prints, per quant type: one-thread dot rate, the decode expert step (6 experts on one token) as three separate
//! matvecs per expert and as two fused passes, and the prefill step (every expert of a chunk on its tokens).
//! Set STRATA_AVX512=1 to time the AVX-512 kernels of a binary built with them.
//! Set STRATA_BENCH_GAP_US=300 to idle 300 us before each timed run (the GPU part of a layer) and print the mean.
use rusting_strata::deepseek::mat::{Mat, matvec_many_cpu, matvec_many_cpu_shared, matvec_rows};
use rusting_strata::quant::GgmlType;
use std::time::Instant;

const USED: usize = 6;
const POOL: usize = 48;

fn mat(data: &[u8], ty: GgmlType, rows: usize, cols: usize) -> Mat<'_> {
    Mat { data, ty, rows, cols, cpu: true, gpu: None, scale: 1.0 }
}

/// Best of `reps` timed runs. STRATA_BENCH_GAP_US=N idles the calling thread N us before each run, as the GPU part
/// of a layer does in the engine, so the pool threads go to sleep in between; the mean is then the number to read.
fn best(reps: usize, mut f: impl FnMut()) -> f64 {
    let gap = std::env::var("STRATA_BENCH_GAP_US").ok().and_then(|v| v.parse().ok()).map(std::time::Duration::from_micros);
    f();
    let ts: Vec<f64> = (0..reps).map(|_| {
        if let Some(g) = gap { std::thread::sleep(g); }
        let t = Instant::now(); f(); t.elapsed().as_secs_f64()
    }).collect();
    if gap.is_some() { println!("  (gap {gap:?}: mean {:.3} ms of {reps})", ts.iter().sum::<f64>() / reps as f64 * 1e3); }
    ts.into_iter().fold(f64::MAX, f64::min)
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let types: Vec<GgmlType> = a.get(1).map_or("Q4_K,IQ2_XXS", |s| s.as_str()).split(',').map(|n| {
        (0..200).filter_map(|i| GgmlType::from_u32(i).ok()).find(|t| t.name() == n).unwrap_or_else(|| panic!("type {n}"))
    }).collect();
    if let Some(t) = a.get(2).and_then(|s| s.parse().ok()) { rayon::ThreadPoolBuilder::new().num_threads(t).build_global().unwrap(); }
    let per: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    // DeepSeek-V3/R1 shapes: 7168 2048.
    let nn: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(4096);
    let ff: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(2048);
    println!("threads {} avx512 {}", rayon::current_num_threads(), std::env::var_os("STRATA_AVX512").is_some());
    let mut r = 0x9E3779B97F4A7C15u64;
    let x: Vec<f32> = (0..nn).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect();
    for ty in types {
        let (gb, db) = (ff * ty.row_bytes(nn as u64), nn * ty.row_bytes(ff as u64));
        // Random bytes with every f16 scale field set to a small number: rates do not depend on the values.
        let mut buf = |len: usize| -> Vec<u8> {
            let mut v: Vec<u8> = (0..len).map(|_| { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r as u8 }).collect();
            for b in v.chunks_exact_mut(ty.block_bytes()) { if b.len() >= 2 { b[0] = 0x1f; b[1] = 0x20; } }
            v
        };
        let (g, u, d) = (buf(POOL * gb), buf(POOL * gb), buf(POOL * db));
        let ex = |e: usize| [mat(&g[e * gb..(e + 1) * gb], ty, ff, nn), mat(&u[e * gb..(e + 1) * gb], ty, ff, nn), mat(&d[e * db..(e + 1) * db], ty, nn, ff)];
        let bytes = USED as f64 * (2 * gb + db) as f64;

        // One thread, one matrix in L2: the kernel's own rate.
        let xq = rusting_strata::cpu_moe::quantize_q8k(&x);
        let dot = rusting_strata::cpu_moe::int_dot(ty).expect("no integer dot");
        let rb = ty.row_bytes(nn as u64);
        let rows = 256;
        let t = best(20, || { let mut s = 0f32; for i in 0..rows { s += dot(&g[i * rb..(i + 1) * rb], &xq); } std::hint::black_box(s); });
        println!("{}: 1-thread dot {:.2} GB/s ({:.0} ns/row of {nn})", ty.name(), (rows * rb) as f64 / t / 1e9, t / rows as f64 * 1e9);
        if let Some(dot4) = rusting_strata::cpu_moe::int_dot4(ty) {
            let t = best(20, || { let mut s = 0f32; for i in 0..rows { s += dot4(&g[i * rb..(i + 1) * rb], [&xq, &xq, &xq, &xq])[3]; } std::hint::black_box(s); });
            println!("{}: 1-thread dot4 {:.0} ns/row (4 activations)", ty.name(), t / rows as f64 * 1e9);
        }

        // Decode: 6 experts of one token, a different set every rep so the weights come from RAM.
        let mut set = 0;
        let mut pick = || { set = (set + USED) % (POOL - USED); (set..set + USED).collect::<Vec<_>>() };
        let sep = best(20, || {
            let (mut gy, mut uy, mut dy, mut mix) = (vec![0f32; ff], vec![0f32; ff], vec![0f32; nn], vec![0f32; nn]);
            for e in pick() {
                let [gm, um, dm] = ex(e);
                gm.matvec(&x, &mut gy);
                um.matvec(&x, &mut uy);
                for (g, u) in gy.iter_mut().zip(&uy) { *g = *g / (1.0 + (-*g).exp()) * u; }
                dm.matvec(&gy, &mut dy);
                for j in 0..nn { mix[j] += dy[j]; }
            }
            std::hint::black_box(mix);
        });
        let fused = best(20, || {
            let es = pick();
            let gu: Vec<Mat> = es.iter().flat_map(|&e| { let [g, u, _] = ex(e); [g, u] }).collect();
            let y = matvec_many_cpu_shared(&gu, &x).unwrap();
            let acts: Vec<Vec<f32>> = y.chunks_exact(2 * ff).map(|c| c[..ff].iter().zip(&c[ff..]).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect()).collect();
            let downs: Vec<Mat> = es.iter().map(|&e| ex(e)[2]).collect();
            let dy = matvec_many_cpu(&downs, &acts.iter().map(|a| a.as_slice()).collect::<Vec<_>>()).unwrap();
            let mut mix = vec![0f32; nn];
            for d in dy.chunks_exact(nn) { for j in 0..nn { mix[j] += d[j]; } }
            std::hint::black_box(mix);
        });
        println!("{}: decode 6 experts: separate matvecs {:.2} ms ({:.1} GB/s), fused {:.2} ms ({:.1} GB/s)",
            ty.name(), sep * 1e3, bytes / sep / 1e9, fused * 1e3, bytes / fused / 1e9);

        // Prefill: POOL experts, `per` tokens each (each weight row read once for its tokens).
        let xs: Vec<Vec<f32>> = (0..per).map(|t| x.iter().map(|v| v * (1.0 + t as f32 * 0.01)).collect()).collect();
        let xr: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();
        let pre = best(3, || {
            use rayon::prelude::*;
            let out: Vec<Vec<f32>> = (0..POOL).into_par_iter().map(|e| {
                let [gm, um, dm] = ex(e);
                let (gy, uy) = (matvec_rows(&gm, &xr), matvec_rows(&um, &xr));
                let act: Vec<f32> = gy.iter().zip(&uy).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
                matvec_rows(&dm, &act.chunks_exact(ff).collect::<Vec<_>>())
            }).collect();
            std::hint::black_box(out);
        });
        println!("{}: prefill {POOL} experts x {per} tokens: {:.1} ms, {:.0} token-experts/s ({:.1} GB/s of weights, {:.2} TFLOPS)",
            ty.name(), pre * 1e3, (POOL * per) as f64 / pre, POOL as f64 * (2 * gb + db) as f64 / pre / 1e9,
            (POOL * per * 6 * nn * ff) as f64 / pre / 1e12);
    }
}
