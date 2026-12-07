//! MoE decode GEMV probe at the Qwen4-35B-A3B shapes (8 of 256 experts, gate/up 512x2048 as a pair, down 2048x512):
//! time per launch, the bandwidth it reaches, and an output digest for a bitwise A/B across kernel builds.
//! `cargo test --release --test moe_probe -- --ignored --nocapture`. `STRATA_RPW_MOE` / `STRATA_GEMV_BLOCK_MOE` apply.
mod common;
use common::{down, up};
use rusting_strata::backend::{Backend, GpuTensor};
use rusting_strata::quant::GgmlType;

fn data(ty: GgmlType, rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2654435761) | 1;
    let mut rnd = move || { s ^= s << 13; s ^= s >> 17; s ^= s << 5; s };
    let (bb, n) = (ty.block_bytes(), rows * cols / ty.block_elems());
    (0..n).flat_map(|_| {
        let mut b: Vec<u8> = (0..bb).map(|_| rnd() as u8).collect();
        // Every K-quant here has its f16 super-scale(s) in the first or last bytes; keep both small and finite.
        let h = half::f16::from_f32(0.01 + (rnd() % 100) as f32 * 1e-4).to_le_bytes();
        b[0..2].copy_from_slice(&h);
        b[2..4].copy_from_slice(&h);
        let l = bb - 2;
        b[l..].copy_from_slice(&h);
        b
    }).collect()
}
fn xs(n: usize) -> Vec<f32> { (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect() }
fn digest(v: &[f32]) -> u64 { v.iter().fold(0xcbf29ce484222325u64, |h, f| (h ^ f.to_bits() as u64).wrapping_mul(0x100000001b3)) }
fn time(gpu: &dyn Backend, mut f: impl FnMut()) -> f64 {
    for _ in 0..20 { f(); }
    gpu.sync().unwrap();
    let mut v: Vec<f64> = (0..9).map(|_| {
        let t0 = std::time::Instant::now();
        for _ in 0..200 { f(); }
        gpu.sync().unwrap();
        t0.elapsed().as_secs_f64() / 200.0 * 1e6
    }).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[4]
}

#[test]
#[ignore]
fn moe_probe() {
    let (ne, k) = (256usize, 8usize);
    for (bk, gpu) in common::backends() {
        let gpu = &*gpu;
        // (type, rows, cols, gate/up pair). The pair shares one x; down takes one x per slot.
        // `PROBE_Q8=1` runs only the dense Q8_0 shapes below.
        let only_q8 = std::env::var_os("PROBE_Q8").is_some();
        let moe: &[(GgmlType, usize, usize, bool)] = if only_q8 { &[] } else {
            &[(GgmlType::Q4K, 512, 2048, true), (GgmlType::Q5K, 2048, 512, false), (GgmlType::Q6K, 2048, 512, false), (GgmlType::Q5K, 512, 2048, true)]
        };
        for &(ty, rows, cols, pair) in moe {
            let mats = if pair { 2 } else { 1 };
            let d = data(ty, mats * ne * rows, cols, (rows ^ cols) as u32 + ty as u32);
            let dw = gpu.alloc(d.len()).unwrap();
            gpu.htod(&d, &dw, 0).unwrap();
            let eb = d.len() / mats / ne;
            // 32 id sets that cover all 256 experts: consecutive calls read different weights, as decode does, so
            // the timing is DRAM and not the 32 MB MALL (8 experts of one set fit in it). Set 0 gives the digest.
            let ids: Vec<i32> = (0..32 * k).map(|i| ((i * 37 + 11) % ne) as i32).collect();
            let di = up(gpu, &ids);
            let set = std::cell::Cell::new(0usize);
            let nx = if pair { 1 } else { k };
            let dx = up(gpu, &xs(nx * cols));
            let xq = gpu.zeros::<u8>(nx * cols * 9 / 8).unwrap();
            gpu.quant_xq(dx.addr(), cols, cols, nx, xq.addr()).unwrap();
            let dy = gpu.zeros::<f32>(mats * k * rows).unwrap();
            let xg = if pair { k } else { 1 };
            let pr = pair.then_some(((ne * eb) as i64, (k * rows * 4) as i64));
            let run = || {
                let i = set.get();
                set.set((i + 1) % 32);
                gpu.moe_gemv(ty, rows, cols, dw.addr(), eb, di.addr() + (4 * k * i) as u64, k, 0, 0, xg, dy.addr(), pr, xq.addr()).unwrap();
            };
            let us = time(gpu, run);
            set.set(0);
            run();
            gpu.sync().unwrap();
            let gbs = (mats * k * eb) as f64 / us / 1e3;
            eprintln!("{bk} {:5} moe_gemv {rows:4}x{cols:4} k{k}{}: {us:7.2} us {gbs:6.1} GB/s digest {:016x}",
                      ty.name(), if pair { " pair" } else { "     " }, digest(&down::<f32>(gpu, &dy)));
        }
        // Reference: dense GEMVs of about the same bytes, cold too (32 matrices in turn).
        // The Q8_0 ones are Qwen4's dense decode shapes: DeltaNet qkv and z, ssm_out / attn_output, attn_q, the
        // hyper-connection up and down-inject, the shared expert's gate/up and down.
        let dense = [(GgmlType::Q8_0, 8192, 2048), (GgmlType::Q8_0, 4096, 2048), (GgmlType::Q8_0, 2048, 4096),
                     (GgmlType::Q8_0, 8192, 256), (GgmlType::Q8_0, 260, 8192), (GgmlType::Q8_0, 512, 2048),
                     (GgmlType::Q8_0, 2048, 512), (GgmlType::Q4K, 8192, 2048), (GgmlType::Q5K, 8192, 2048),
                     (GgmlType::Q6K, 8192, 2048), (GgmlType::Q6K, 248320, 2048)];
        for (ty, rows, cols) in dense.into_iter().filter(|d| !only_q8 || d.0 == GgmlType::Q8_0) {
            let nm = if rows * cols > 1 << 26 { 2 } else { 32 };
            let ts: Vec<GpuTensor> = (0..nm).map(|i| {
                let d = data(ty, rows, cols, i as u32 + 7);
                let b = gpu.alloc(d.len()).unwrap();
                gpu.htod(&d, &b, 0).unwrap();
                GpuTensor::new(ty, rows, cols, b)
            }).collect();
            let bytes = rows * cols / ty.block_elems() * ty.block_bytes();
            let dx = up(gpu, &xs(cols));
            let xq = gpu.zeros::<u8>(cols * 9 / 8).unwrap();
            gpu.quant_xq(dx.addr(), cols, cols, 1, xq.addr()).unwrap();
            let dy = gpu.zeros::<f32>(rows).unwrap();
            let set = std::cell::Cell::new(0usize);
            let run = || { let i = set.get(); set.set((i + 1) % nm); gpu.gemvq(&ts[i], 0, 0, xq.addr(), dy.addr(), rows, 1).unwrap(); };
            let us = time(gpu, run);
            set.set(0);
            run();
            gpu.sync().unwrap();
            eprintln!("{bk} {:5} dense    {rows:4}x{cols:4}         : {us:7.2} us {:6.1} GB/s digest {:016x}", ty.name(),
                      bytes as f64 / us / 1e3, digest(&down::<f32>(gpu, &dy)));
        }
    }
}
