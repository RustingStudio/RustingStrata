//! CPU routed-expert step on a real GGUF: `cpu_moe::experts` for `k` random experts of every MoE layer in turn (the
//! decode worker's work for one token), timed per token with the bytes it read. Picks new experts every call, so the
//! weights come from RAM (or the page cache), not from the CPU caches.
//!     cargo run --release --example moe_cpu_layer_bench -- MODEL.gguf [experts per layer, default 6] [tokens, default 64]
//! Set RAYON_NUM_THREADS to try other thread counts, and STRATA_BENCH_GAP_US=N to idle N us between layers (the GPU part).
use rusting_strata::gguf::Gguf;
use rusting_strata::model::Model;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    let g = Gguf::open(std::path::Path::new(&a[1]))?;
    let m = Model::load(&g)?;
    let k: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let toks: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(64);
    let gap = std::env::var("STRATA_BENCH_GAP_US").ok().and_then(|v| v.parse().ok()).map(std::time::Duration::from_micros);
    let c = &m.cfg;
    anyhow::ensure!(k <= c.n_expert, "requested {k} experts per layer, but model has only {}", c.n_expert);
    let layers: Vec<usize> = (0..c.n_layer).filter(|&il| m.w.layer(il, "ffn_gate_exps.weight").is_ok()).collect();
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut next = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; rng };
    let h: Vec<f32> = (0..c.n_embd).map(|i| ((i * 7919 % 1000) as f32 / 1000.0 - 0.5) * 0.1).collect();
    let bytes_of = |il: usize, e: usize| -> usize {
        ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter()
            .map(|s| m.w.layer(il, s).unwrap().expert(e, c.n_expert).data.len()).sum()
    };
    // Touch every expert once so the page cache holds them (as a warm server's would).
    let t = Instant::now();
    let mut sum = 0u64;
    for &il in &layers { for e in 0..c.n_expert { for s in ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"] {
        let d = m.w.layer(il, s).unwrap().expert(e, c.n_expert).data; let mut i = 0; while i < d.len() { sum += d[i] as u64; i += 4096; }
    } } }
    eprintln!("touched all experts in {:.1} s ({sum})", t.elapsed().as_secs_f64());
    let mut per_layer = vec![(0u128, 0usize); c.n_layer];
    let mut per_tok = Vec::new();
    let mut total_bytes = 0usize;
    for tk in 0..toks + 4 {
        let mut ns = 0u128; let mut by = 0usize;
        for &il in &layers {
            let mut sel: Vec<(usize, f32)> = Vec::new();
            while sel.len() < k { let e = (next() % c.n_expert as u64) as usize; if !sel.iter().any(|s| s.0 == e) { sel.push((e, 0.1)); } }
            by += sel.iter().map(|s| bytes_of(il, s.0)).sum::<usize>();
            if let Some(gp) = gap { std::thread::sleep(gp); }
            if std::env::var_os("BENCH_WARM").is_some() { std::hint::black_box(rusting_strata::cpu_moe::experts(&m, il, &h, &sel)); }
            let t = Instant::now();
            let ntok: usize = std::env::var("BENCH_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            let fused = std::env::var_os("BENCH_FUSED").is_some();
            let y = if ntok > 1 {
                let hs: Vec<Vec<f32>> = (0..ntok).map(|t| h.iter().map(|v| v * (1.0 + t as f32 * 0.01)).collect()).collect();
                let pairs: Vec<(usize, usize, f32)> = sel.iter().flat_map(|&(e, _)| (0..ntok).map(move |t| (t, e, 0.0))).collect();
                rusting_strata::cpu_moe::expert_rows(&m, il, &hs, &pairs)
            } else if fused { rusting_strata::cpu_moe::experts_fused(&m, il, &h, &sel) } else { rusting_strata::cpu_moe::experts(&m, il, &h, &sel) };
            if std::env::var_os("BENCH_CHECK").is_some() {
                let r = if ntok > 1 {
                    let hs: Vec<Vec<f32>> = (0..ntok).map(|t| h.iter().map(|v| v * (1.0 + t as f32 * 0.01)).collect()).collect();
                    let pairs: Vec<(usize, usize, f32)> = sel.iter().flat_map(|&(e, _)| (0..ntok).map(move |t| (t, e, 0.0))).collect();
                    unsafe { std::env::set_var("STRATA_ROWS_FUSED_OFF", "1") };
                    let r = rusting_strata::cpu_moe::expert_rows(&m, il, &hs, &pairs);
                    unsafe { std::env::remove_var("STRATA_ROWS_FUSED_OFF") };
                    r
                } else if fused { rusting_strata::cpu_moe::experts(&m, il, &h, &sel) } else { rusting_strata::cpu_moe::experts_fused(&m, il, &h, &sel) };
                assert!(y.len() == r.len() && y.iter().zip(&r).all(|(a, b)| a.to_bits() == b.to_bits()), "layer {il}: fused differs");
            }
            let dt = t.elapsed().as_nanos(); ns += dt;
            if tk >= 4 { per_layer[il].0 += dt; per_layer[il].1 += sel.iter().map(|s| bytes_of(il, s.0)).sum::<usize>(); }
            std::hint::black_box(y);
        }
        if tk >= 4 { per_tok.push(ns as f64 / 1e6); total_bytes += by; }
    }
    if std::env::var_os("BENCH_LAYERS").is_some() {
        let mut groups: std::collections::BTreeMap<String, (u128, usize)> = Default::default();
        for &il in &layers {
            let ty = |s: &str| m.w.layer(il, s).unwrap().ty.name();
            let key = format!("{}/{}", ty("ffn_gate_exps.weight"), ty("ffn_down_exps.weight"));
            let e = groups.entry(key).or_default(); e.0 += per_layer[il].0; e.1 += per_layer[il].1;
        }
        for (k, (ns, by)) in groups { println!("  {k:20} {:6.2} ms/token {:5.1} GB/s", ns as f64 / 1e6 / toks as f64, by as f64 / ns as f64); }
    }
    let mean = per_tok.iter().sum::<f64>() / per_tok.len() as f64;
    let mut s = per_tok.clone(); s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!("{k} experts x {} layers: {:.2} ms/token (median {:.2}), {:.1} MB/token, {:.1} GB/s, threads {}",
             layers.len(), mean, s[s.len() / 2], total_bytes as f64 / toks as f64 / 1e6,
             total_bytes as f64 / (mean * 1e-3 * toks as f64) / 1e9, rayon::current_num_threads());
    Ok(())
}
