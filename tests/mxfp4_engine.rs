//! The main engine with MXFP4 routed experts: a tiny synthetic Qwen3-MoE GGUF (2 layers, 8 experts, 2 used, the rest
//! F32) through `GpuModel` on every backend that reports MXFP4, against the CPU forward of the same file; a backend
//! without MXFP4 kernels must refuse the file at load. `gpu()` enables MXFP4 for the main engine's loader and preflight
//! on Vulkan, so this covers the load, the expert placement (resident and with no expert budget) and the MoE dispatch,
//! not only the kernels.
mod common;
use rusting_strata::{gguf::Gguf, gpu_model::GpuModel, model::{Model, State}, ops, quant::GgmlType};

const EMBD: usize = 256;
const HEADS: usize = 4;
const KV: usize = 2;
const HD: usize = 64;
const FF: usize = 256;
const EXPERTS: usize = 8;
const VOCAB: usize = 256;
const LAYERS: usize = 2;

fn write_model(ty: GgmlType) -> std::path::PathBuf {
    let s = |b: &mut Vec<u8>, v: &str| { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); };
    let (mut kv, mut n_kv) = (Vec::new(), 0u64);
    let mut put = |k: &str, t: u32, p: Vec<u8>| { s(&mut kv, k); kv.extend(t.to_le_bytes()); kv.extend(p); n_kv += 1; };
    let u = |v: u32| v.to_le_bytes().to_vec();
    let mut arch = Vec::new();
    s(&mut arch, "qwen3moe");
    put("general.architecture", 8, arch);
    for (k, v) in [("block_count", LAYERS), ("context_length", 4096), ("embedding_length", EMBD), ("attention.head_count", HEADS),
                   ("attention.head_count_kv", KV), ("attention.key_length", HD), ("attention.value_length", HD),
                   ("expert_count", EXPERTS), ("expert_used_count", 2), ("expert_feed_forward_length", FF)] {
        put(&format!("qwen3moe.{k}"), 4, u(v as u32));
    }
    put("qwen3moe.rope.freq_base", 6, 1e6f32.to_le_bytes().to_vec());
    put("qwen3moe.attention.layer_norm_rms_epsilon", 6, 1e-6f32.to_le_bytes().to_vec());
    let mut seed = 7u64;
    let mut rnd = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); seed >> 33 };
    // (name, dims (ggml order), type, data)
    let mut ts: Vec<(String, Vec<u64>, u32, Vec<u8>)> = Vec::new();
    let mut f32t = |name: String, dims: Vec<u64>, scale: f32, base: f32, rnd: &mut dyn FnMut() -> u64| {
        let n: u64 = dims.iter().product();
        let data = (0..n).flat_map(|_| (base + scale * ((rnd() % 2001) as f32 / 1000.0 - 1.0)).to_le_bytes()).collect();
        ts.push((name, dims, 0, data));
    };
    let e = EMBD as u64;
    f32t("token_embd.weight".into(), vec![e, VOCAB as u64], 1.0, 0.0, &mut rnd);
    f32t("output_norm.weight".into(), vec![e], 0.1, 1.0, &mut rnd);
    f32t("output.weight".into(), vec![e, VOCAB as u64], 0.1, 0.0, &mut rnd);
    for il in 0..LAYERS {
        let b = |n: &str| format!("blk.{il}.{n}.weight");
        f32t(b("attn_norm"), vec![e], 0.1, 1.0, &mut rnd);
        f32t(b("attn_q"), vec![e, (HEADS * HD) as u64], 0.06, 0.0, &mut rnd);
        f32t(b("attn_k"), vec![e, (KV * HD) as u64], 0.06, 0.0, &mut rnd);
        f32t(b("attn_v"), vec![e, (KV * HD) as u64], 0.06, 0.0, &mut rnd);
        f32t(b("attn_output"), vec![(HEADS * HD) as u64, e], 0.06, 0.0, &mut rnd);
        f32t(b("attn_q_norm"), vec![HD as u64], 0.1, 1.0, &mut rnd);
        f32t(b("attn_k_norm"), vec![HD as u64], 0.1, 1.0, &mut rnd);
        f32t(b("ffn_norm"), vec![e], 0.1, 1.0, &mut rnd);
        f32t(b("ffn_gate_inp"), vec![e, EXPERTS as u64], 3.0, 0.0, &mut rnd);
    }
    // The experts in MXFP4 (block scales 2^-6 to 2^-3, exponents 121 to 124) or, as the yardstick, Q4_0 (f16 scales
    // 2^-6 to 2^-3, the same integer path on the GPU); random codes.
    for il in 0..LAYERS {
        for (n, cols, rows) in [("ffn_gate_exps", EMBD, FF), ("ffn_up_exps", EMBD, FF), ("ffn_down_exps", FF, EMBD)] {
            let blocks = cols / 32 * rows * EXPERTS;
            let (id, data) = match ty {
                GgmlType::MXFP4 => (39, (0..blocks).flat_map(|_| { let mut b = vec![121 + (rnd() % 4) as u8]; b.extend((0..16).map(|_| rnd() as u8)); b }).collect()),
                _ => (2, (0..blocks).flat_map(|_| { let mut b = (0x2400u16 + 0x400 * (rnd() % 4) as u16).to_le_bytes().to_vec(); b.extend((0..16).map(|_| rnd() as u8)); b }).collect()),
            };
            ts.push((format!("blk.{il}.{n}.weight"), vec![cols as u64, rows as u64, EXPERTS as u64], id, data));
        }
    }
    let mut g = b"GGUF".to_vec();
    g.extend(3u32.to_le_bytes());
    g.extend((ts.len() as u64).to_le_bytes());
    g.extend(n_kv.to_le_bytes());
    g.extend(kv);
    let mut off = 0u64;
    for (name, dims, ty, data) in &ts {
        s(&mut g, name);
        g.extend((dims.len() as u32).to_le_bytes());
        for d in dims { g.extend(d.to_le_bytes()); }
        g.extend(ty.to_le_bytes());
        g.extend(off.to_le_bytes());
        off += (data.len() as u64).next_multiple_of(32);
    }
    while g.len() % 32 != 0 { g.push(0); }
    for (_, _, _, data) in &ts { g.extend(data); while g.len() % 32 != 0 { g.push(0); } }
    let p = std::env::temp_dir().join(format!("strata-mxfp4-engine-{}-{}.gguf", ty.name(), std::process::id()));
    std::fs::write(&p, g).unwrap();
    p
}

#[test]
fn mxfp4_experts_run_on_the_main_engine() {
    let _gpu = common::gpu_lock();
    // Q4_0 experts take the same integer GPU paths: their error is the yardstick (max 3.4%, mean 1.2% of the logit
    // range here; MXFP4 5.9% and 1.3%). The router weights are large so that near-ties, which flip an expert and move
    // a position by tens of percent on either type, stay out.
    for ty in [GgmlType::Q4_0, GgmlType::MXFP4] {
        let rel = run(ty);
        let (max, mean) = (rel.iter().fold(0f32, |a, &b| a.max(b)), rel.iter().sum::<f32>() / rel.len().max(1) as f32);
        eprintln!("{} experts: max |dlogit| {:.1}% of the range, mean {:.1}%", ty.name(), 100.0 * max, 100.0 * mean);
        assert!(max <= 0.1 && mean <= 0.025, "{} experts: max {max}, mean {mean} of the logit range", ty.name());
    }
}

fn run(ty: GgmlType) -> Vec<f32> {
    let p = write_model(ty);
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    assert_eq!(m.w.get("blk.0.ffn_up_exps.weight").unwrap().ty, ty);
    let mut rel = vec![];
    let ids: Vec<u32> = (0..12).map(|i| (i * 37 % VOCAB) as u32).collect();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    let mut ran = 0;
    // All experts in VRAM, then none (a margin larger than the card leaves no expert budget: CPU experts).
    for (margin, (bk, gpu)) in [0usize, usize::MAX / 2].into_iter().flat_map(|mg| common::backends().into_iter().map(move |b| (mg, b))) {
        if !ty.gpu(bk) {
            // The preflight refuses the file on a backend without kernels for the type instead of losing the device.
            let Err(e) = GpuModel::load(&m, gpu, 256, 0, margin, 0) else { panic!("{bk} loaded {} experts without kernels", ty.name()) };
            assert!(e.to_string().contains(ty.name()), "{bk}: {e}");
            continue;
        }
        let mut gm = GpuModel::load(&m, gpu, 256, 0, margin, 0).unwrap();
        for (i, (&t, w)) in ids.iter().zip(&want).enumerate() {
            let got = gm.step(t).unwrap();
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = got.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            assert!(got.iter().all(|x| x.is_finite()), "{bk} margin {margin} pos {i}: non-finite logits");
            rel.push(diff / range);
            let (ga, wa) = (ops::argmax(&got), ops::argmax(w));
            assert!(ga == wa || w[ga] >= w[wa] - 2.0 * diff, "{bk} margin {margin} pos {i}: argmax {ga} vs CPU {wa}");
        }
        eprintln!("{bk} margin {margin}: {} tokens match the CPU, expert hits {} misses {}", ids.len(), gm.hits, gm.misses);
        ran += 1;
    }
    std::fs::remove_file(&p).ok();
    if ran == 0 { eprintln!("SKIP: no backend with {} kernels", ty.name()); }
    rel
}
