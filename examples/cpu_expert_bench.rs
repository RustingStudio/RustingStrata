//! Speed of the CPU experts on synthetic data (no model needed): one 2048x512 expert (gate, up) and its 512x2048 down,
//! as Qwen4-35B-A3B has them. Prints GB/s of weights per thread for data in L2/L3 and for data in RAM.
use rusting_strata::cpu_moe::{int_dot, int_dot4, quantize_q8k, Q8K};
use rusting_strata::quant::GgmlType;
use std::time::Instant;

fn fill(buf: &mut [u8], ty: GgmlType, mut seed: u64) {
    for c in buf.chunks_mut(8) {
        seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
        let n = c.len();
        c.copy_from_slice(&seed.to_le_bytes()[..n]);
    }
    let d = half::f16::from_f32(0.0123).to_le_bytes();
    for b in buf.chunks_exact_mut(ty.block_bytes()) {
        match ty {
            GgmlType::Q6K => b[208..210].copy_from_slice(&d),
            GgmlType::Q4K | GgmlType::Q5K => { b[0..2].copy_from_slice(&d); b[2..4].copy_from_slice(&d); }
            _ => b[0..2].copy_from_slice(&d),
        }
    }
}

fn main() {
    let threads: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(1);
    let only = std::env::args().nth(2).unwrap_or_default();
    // Rows requested ahead, as the engine's own loops do it with STRATA_ROW_PF.
    let ahead: usize = std::env::var("STRATA_ROW_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    for (ty, name) in [(GgmlType::IQ3XXS, "IQ3_XXS"), (GgmlType::IQ3S, "IQ3_S"), (GgmlType::IQ4XS, "IQ4_XS"), (GgmlType::Q4K, "Q4_K"), (GgmlType::IQ2XXS, "IQ2_XXS"), (GgmlType::Q8_0, "Q8_0")] {
        if !only.is_empty() && !only.split(',').any(|o| o == name) { continue; }
        for (what, cols, rows) in [("gate/up", 2048usize, 1024usize), ("down", 512, 2048)] {
            let rb = ty.row_bytes(cols as u64);
            for (place, n_exp) in [("cache", 1usize), ("ram", 400)] {
                let mut data = vec![0u8; rb * rows * n_exp];
                fill(&mut data, ty, 0x9E3779B97F4A7C15);
                let x: Vec<f32> = (0..cols).map(|i| ((i * 31 + 7) % 97) as f32 * 0.01 - 0.5).collect();
                let xq: Vec<Q8K> = quantize_q8k(&x);
                let x4: Vec<Vec<Q8K>> = (0..4).map(|k| quantize_q8k(&x.iter().map(|v| v + k as f32 * 0.01).collect::<Vec<_>>())).collect();
                let d1 = int_dot(ty).unwrap();
                let d4 = int_dot4(ty);
                let run = |four: bool| -> f64 {
                    let reps = if n_exp == 1 { 60 } else { 1 };
                    let t0 = Instant::now();
                    std::thread::scope(|s| {
                        for t in 0..threads {
                            let (data, xq, x4) = (&data, &xq, &x4);
                            s.spawn(move || {
                                let mut acc = 0f32;
                                for _ in 0..reps {
                                    for e in 0..n_exp {
                                        let base = e * rows * rb;
                                        let (a, b) = (rows * t / threads, rows * (t + 1) / threads);
                                        for r in a..b {
                                            let row = &data[base + r * rb..base + (r + 1) * rb];
                                            #[cfg(target_arch = "x86_64")]
                                            if ahead > 0 {
                                                for l in (0..rb).step_by(64) {
                                                    unsafe { std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(row.as_ptr().wrapping_add(ahead + l) as *const i8) };
                                                }
                                            }
                                            if four { acc += d4.unwrap()(row, [&x4[0], &x4[1], &x4[2], &x4[3]])[1]; } else { acc += d1(row, xq); }
                                        }
                                    }
                                }
                                std::hint::black_box(acc);
                            });
                        }
                    });
                    (reps * n_exp * rows * rb) as f64 / t0.elapsed().as_secs_f64() / 1e9
                };
                run(false);
                let g1 = (0..3).map(|_| run(false)).fold(0.0, f64::max);
                let g4 = if d4.is_some() { (0..3).map(|_| run(true)).fold(0.0, f64::max) } else { 0.0 };
                println!("{name:8} {what:8} {place:6} 1 token {g1:6.2} GB/s   4 tokens at once {g4:6.2} GB/s of weights ({:.2} per token)", g4 * 4.0);
            }
        }
    }
}
