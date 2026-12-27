//! `--kv q8`: the KV cache stores q8_0 blocks. Its own process, since the kernel module is compiled per KV format.
mod common;
#[path = "../src/testutil.rs"]
#[allow(dead_code)]
mod testutil;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::cuda::{ATT_GQA_MIN, ATT_SPLITS, Gpu};

fn xs(n: usize) -> Vec<f32> {
    (0..n).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 2.0).collect()
}

fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
    let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
    let den: f32 = b.iter().map(|y| y * y).sum();
    (num / den.max(1e-30)).sqrt()
}

fn set_kv_mode(kv: Option<&str>) {
    match kv {
        Some("q8") => {
            unsafe { std::env::set_var("STRATA_KV", "q8") };
            unsafe { std::env::set_var("STRATA_KV_Q8", "1") };
        }
        Some(m) => {
            unsafe { std::env::set_var("STRATA_KV", m) };
            unsafe { std::env::remove_var("STRATA_KV_Q8") };
        }
        None => {
            unsafe { std::env::remove_var("STRATA_KV") };
            unsafe { std::env::remove_var("STRATA_KV_Q8") };
        }
    }
}

/// Prefill and decode attention over a cache filled by kv_store: q8 vs f16 within q8 rounding, q8 prefill vs q8
/// decode as close as with f16, q8 batched decode bit-identical to single-token decode, and Vulkan q8 bit-identical
/// to CUDA q8 (cache bytes, decode, and prefill with cooperative matrices).
#[test]
fn q8_kv_attention_matches_f16() {
    let _gpu = common::gpu_lock();
    let mk = |q8: bool| {
        set_kv_mode(q8.then_some("q8"));
        match Gpu::new(0) {
            Ok(g) => Some(g),
            Err(e) if format!("{e}") == "CUDA init" => { eprintln!("SKIP: no GPU: {e:#}"); None }
            Err(e) => panic!("{e:#}"),
        }
    };
    let Some(g8) = mk(true) else { set_kv_mode(None); return };
    let vk8 = match rusting_strata::vulkan::Vk::new(0) {
        Ok(v) => Some(v),
        Err(e) if format!("{e}") == "Vulkan init" => { eprintln!("SKIP: vulkan: {e:#}"); None }
        Err(e) => panic!("{e:#}"),
    };
    let gf = mk(false).unwrap();
    assert_eq!((g8.kv_words(64, 64), gf.kv_words(64, 64)), (34, 64));
    let (pos0, t) = (5, 100);
    for (nh, nkv, hd) in [(4, 2, 64), (4, 2, 128), (16, 2, 256), (8, 8, 128)] {
        let n = (pos0 + t) * nkv * hd;
        let (k, v) = (xs(n), xs(n + 5)[5..].iter().map(|x| 3.0 * x).collect::<Vec<_>>());
        let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
        let qg = xs(t * nh * 2 * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        // (prefill, decode) outputs of all t query tokens, and the K cache.
        let run = |g: &dyn Backend| {
            let cache = g.kv_words(n, hd);
            let (dk, dv) = (up(g, &k), up(g, &v));
            let (kc, vc) = (g.zeros::<u16>(cache).unwrap(), g.zeros::<u16>(cache).unwrap());
            let zero = up(g, &[0i32]);
            g.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
            let (dq, dg) = (up(g, &q), up(g, &qg));
            let step = up(g, &[pos0 as i32]);
            let dout = g.zeros::<f32>(t * nh * hd).unwrap();
            g.attn_prefill(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dout.addr(), step.addr(), t, nh, nkv, hd, scale).unwrap();
            let mut dec = vec![];
            for gq_min in [ATT_GQA_MIN, 0] {
                let steps: Vec<i32> = (0..t).flat_map(|i| [(pos0 + i) as i32, 0]).collect();
                let ds = up(g, &steps);
                let (dd, part) = (g.zeros::<f32>(t * nh * hd).unwrap(), g.zeros::<f32>(t * nh * ATT_SPLITS * (hd + 2)).unwrap());
                g.attn_decode_gq(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dd.addr(), part.addr(), ds.addr(),
                                 nh, nkv, hd, scale, gq_min, t, 0, 0).unwrap();
                let batched = down::<f32>(g, &dd);
                // Last token alone gives the same bits as in the batch.
                let i = t - 1;
                let s = up(g, &[(pos0 + i) as i32, 0]);
                let off = |p: u64, per: usize| p + (i * per * 4) as u64;
                g.attn_decode_gq(off(dq.addr(), nh * hd), kc.addr(), vc.addr(), off(dg.addr(), nh * 2 * hd),
                                 off(dd.addr(), nh * hd), part.addr(), s.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0).unwrap();
                assert_eq!(down::<f32>(g, &dd), batched, "batched decode nh {nh} nkv {nkv} hd {hd} gq_min {gq_min}");
                dec.push(batched);
            }
            (down::<f32>(g, &dout), dec, down::<u16>(g, &kc))
        };
        let (pf, df, _) = run(&gf);
        let (p8, d8, c8) = run(&g8);
        for (j, (a, b)) in d8.iter().zip(&df).enumerate() {
            let e = rel_l2(a, b);
            eprintln!("nh {nh} nkv {nkv} hd {hd} kernel {j}: q8 vs f16 decode {e:.2e}, q8 prefill vs decode {:.2e}", rel_l2(&p8, a));
            assert!(e < 1e-2, "q8 vs f16 decode nh {nh} nkv {nkv} hd {hd}: {e}");
            assert!(rel_l2(&p8, a) <= 5e-4, "q8 prefill vs decode nh {nh} nkv {nkv} hd {hd}");
        }
        assert!(rel_l2(&p8, &pf) < 1e-2);
        if let Some(vk) = &vk8 {
            let (pv, dv, cv) = run(vk);
            assert!(cv == c8, "vulkan q8 cache nh {nh} nkv {nkv} hd {hd}");
            // attn_prefill_dp (no cooperative matrices) is not bit-identical to CUDA's prefill, f16 cache or not.
            assert!(pv == p8 || rel_l2(&pv, &dv[0]) <= 5e-4, "vulkan q8 prefill nh {nh} nkv {nkv} hd {hd}");
            assert!(dv == d8, "vulkan q8 decode nh {nh} nkv {nkv} hd {hd}");
        }
    }
    set_kv_mode(None);
}

fn assert_quant_kv(kv: &str, max_rel_l2: f32, want_words_64: (usize, usize)) {
    let _gpu = common::gpu_lock();
    let open_vk = |mode: Option<&str>| {
        set_kv_mode(mode);
        match rusting_strata::vulkan::Vk::new(0) {
            Ok(v) => Some(v),
            // A mode Vulkan refuses on purpose (the turbo modes) skips the Vulkan pair like no device does.
            Err(e) if format!("{e}") == "Vulkan init" || format!("{e}").contains("not ready on Vulkan") => { eprintln!("SKIP: vulkan: {e:#}"); None }
            Err(e) => panic!("{e:#}"),
        }
    };
    let open_cu = |mode: Option<&str>| {
        set_kv_mode(mode);
        match Gpu::new(0) {
            Ok(g) => Some(g),
            Err(e) if format!("{e}") == "CUDA init" => None,
            Err(e) => panic!("{e:#}"),
        }
    };
    let mut pairs: Vec<(Box<dyn Backend>, Box<dyn Backend>, &str)> = Vec::new();
    if let (Some(gq), Some(f16)) = (open_vk(Some(kv)), open_vk(None)) {
        pairs.push((Box::new(gq), Box::new(f16), "vulkan"));
    }
    if let (Some(gq), Some(f16)) = (open_cu(Some(kv)), open_cu(None)) {
        pairs.push((Box::new(gq), Box::new(f16), "cuda"));
    }
    set_kv_mode(None);
    if pairs.is_empty() { eprintln!("SKIP: no Vulkan or CUDA backend"); return; }
    let (pos0, t) = (5, 100);
    for (gq, gf, label) in &pairs {
        assert_eq!((gq.kv_words(64, 64), gq.kv_words_v(64, 64)), want_words_64, "{label}: {kv} kv_words");
        for (nh, nkv, hd) in [(4, 2, 64), (4, 2, 128), (16, 2, 256), (8, 8, 128)] {
            let n = (pos0 + t) * nkv * hd;
            let (k, v) = (xs(n), xs(n + 5)[5..].iter().map(|x| 3.0 * x).collect::<Vec<_>>());
            let q: Vec<f32> = xs(t * nh * hd + 3)[3..].iter().map(|v| 4.0 * v).collect();
            let qg = xs(t * nh * 2 * hd);
            let scale = 1.0 / (hd as f32).sqrt();
            let run = |g: &dyn Backend| {
                let (k_words, v_words) = (g.kv_words(n, hd), g.kv_words_v(n, hd));
                let (dk, dv) = (up(g, &k), up(g, &v));
                let (kc, vc) = (g.zeros::<u16>(k_words).unwrap(), g.zeros::<u16>(v_words).unwrap());
                let zero = up(g, &[0i32]);
                g.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), nkv * hd, pos0 + t, zero.addr(), hd).unwrap();
                let (dq, dg) = (up(g, &q), up(g, &qg));
                let step = up(g, &[pos0 as i32]);
                let dout = g.zeros::<f32>(t * nh * hd).unwrap();
                g.attn_prefill(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dout.addr(), step.addr(), t, nh, nkv, hd, scale).unwrap();
                let mut dec = vec![];
                for gq_min in [ATT_GQA_MIN, 0] {
                    let steps: Vec<i32> = (0..t).flat_map(|i| [(pos0 + i) as i32, 0]).collect();
                    let ds = up(g, &steps);
                    let (dd, part) = (g.zeros::<f32>(t * nh * hd).unwrap(), g.zeros::<f32>(t * nh * ATT_SPLITS * (hd + 2)).unwrap());
                    g.attn_decode_gq(dq.addr(), kc.addr(), vc.addr(), dg.addr(), dd.addr(), part.addr(), ds.addr(),
                                     nh, nkv, hd, scale, gq_min, t, 0, 0).unwrap();
                    let batched = down::<f32>(g, &dd);
                    let i = t - 1;
                    let s = up(g, &[(pos0 + i) as i32, 0]);
                    let off = |p: u64, per: usize| p + (i * per * 4) as u64;
                    g.attn_decode_gq(off(dq.addr(), nh * hd), kc.addr(), vc.addr(), off(dg.addr(), nh * 2 * hd),
                                     off(dd.addr(), nh * hd), part.addr(), s.addr(), nh, nkv, hd, scale, gq_min, 1, 0, 0).unwrap();
                    assert_eq!(down::<f32>(g, &dd), batched, "{label} {kv} batched decode nh {nh} nkv {nkv} hd {hd} gq_min {gq_min}");
                    dec.push(batched);
                }
                (down::<f32>(g, &dout), dec)
            };
            let (pf, df) = run(gf.as_ref());
            let (pq, dq) = run(gq.as_ref());
            for (j, (a, b)) in dq.iter().zip(&df).enumerate() {
                let e = rel_l2(a, b);
                let pd = rel_l2(&pq, a);
                eprintln!("{label} nh {nh} nkv {nkv} hd {hd} kernel {j}: {kv} vs f16 decode {e:.2e}, {kv} prefill vs decode {pd:.2e}");
                assert!(e < max_rel_l2, "{label} {kv} vs f16 decode nh {nh} nkv {nkv} hd {hd}: {e}");
                assert!(pd <= 5e-4, "{label} {kv} prefill vs decode nh {nh} nkv {nkv} hd {hd}: {pd}");
            }
            let pe = rel_l2(&pq, &pf);
            assert!(pe < max_rel_l2, "{label} {kv} prefill vs f16 prefill nh {nh} nkv {nkv} hd {hd}: {pe}");
        }
    }
}

/// `--kv q4`: q4_0 KV cache on Vulkan (and CUDA when present): quarter memory vs f16 (`kv_words(64) == 18`),
/// decode/prefill stay within q4_0 quantization error against f16, prefill matches decode, and batched decode is
/// bit-identical to single-token decode.
#[test]
fn q4_kv_attention_matches_f16() { assert_quant_kv("q4", 0.08, (18, 18)); }

/// `--kv q2`: 2-bit affine KV cache (`kv_words(64) == 12`, 5.33x smaller than f16 for 512K-1M ctx).
#[test]
fn q2_kv_attention_matches_f16() { assert_quant_kv("q2", 0.35, (12, 12)); }

/// `--kv q5`: Q5_0 KV cache on Vulkan and CUDA: a 32-value block of one f16 scale and 5-bit codes
/// (`kv_words(64) == 22`), decode/prefill stay within the q5 quantization error against f16, prefill matches decode,
/// and batched decode is bit-identical to single-token decode. The bound is q4's margin: q5's 5-bit codes are
/// twice as fine (Vulkan measures 1.6-2.2e-2 vs f16, q4 3.7-4.8e-2), so the true error sits well under it
/// (tighten once measured on CUDA hardware).
#[test]
fn q5_kv_attention_matches_f16() { assert_quant_kv("q5", 0.08, (22, 22)); }

#[test]
fn mixed_q5_kv_attention_matches_f16() {
    assert_quant_kv("q5-q8", 0.08, (22, 34));
    assert_quant_kv("q8-q5", 0.08, (34, 22));
}

/// `serve --parallel` with `--kv q8`: the three slots each get a q8_0-sized KV cache, and one batched decode forward
/// over all of them gives the same logits, bit for bit, as decoding each slot alone. The per-slot `kc`/`vc` are
/// allocated with `Backend::kv_words`, so a slot wrongly sized for f16 would fail or corrupt the rows here.
#[test]
fn q8_multi_slot_matches_single() {
    use rusting_strata::{gguf::Gguf, gpu_model::GpuModel, model::Model, ops, tokenizer::Tokenizer};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    set_kv_mode(Some("q8"));
    let gpu = match Gpu::new(0) {
        Ok(g) => g,
        Err(e) if format!("{e}") == "CUDA init" => { set_kv_mode(None); eprintln!("SKIP: no GPU: {e:#}"); return }
        Err(e) => { set_kv_mode(None); panic!("{e:#}"); }
    };
    set_kv_mode(None);
    assert_eq!(gpu.kv_words(64, 64), 34);
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village"]
        .iter().map(|s| tok.encode(s).unwrap()).collect();
    let mut gm = GpuModel::load_slots(&m, Box::new(gpu), 256, 4, 512 << 20, 3).unwrap();
    assert_eq!(gm.slots(), 3);
    gm.adapt_every = 0;
    // Reference: each prompt alone in slot 0, greedy, three steps.
    let (mut want, mut toks) = (vec![], vec![]);
    for ids in &prompts {
        gm.use_slot(0);
        gm.reset().unwrap();
        let mut l = vec![gm.prefill(ids).unwrap()];
        let mut ts = vec![];
        for _ in 0..3 {
            let t = ops::argmax(l.last().unwrap()) as u32;
            ts.push(t);
            l.push(gm.step(t).unwrap());
        }
        want.push(l);
        toks.push(ts);
    }
    // Batched: prefill each slot, then one `step_rows` forward over all three per step.
    for (s, ids) in prompts.iter().enumerate() {
        gm.use_slot(s);
        gm.reset().unwrap();
        gm.prefill(ids).unwrap();
    }
    let mut got: Vec<Vec<Vec<f32>>> = vec![vec![]; 3];
    for k in 0..3 {
        let rows: Vec<(usize, u32, bool)> = (0..3).map(|s| (s, toks[s][k], true)).collect();
        for (s, (t, l)) in gm.step_rows(&rows).unwrap().into_iter().enumerate() {
            // `t` is the argmax after the fed token: the next reference token, when there is one.
            if let Some(&next) = toks[s].get(k + 1) { assert_eq!(t, next, "slot {s} step {k}: greedy token"); }
            got[s].push(l);
        }
    }
    for s in 0..3 {
        for (k, (g, w)) in got[s].iter().zip(want[s].iter().skip(1)).enumerate() {
            assert_eq!(g, w, "q8 slot {s} step {k}");
        }
    }
}

/// `STRATA_KV_HOST` with K and V of different types (`--k f16 --v q8` and the reverse): prefill copies each cache with
/// its own row size, so a prompt that nearly fills the context gives the logits of the same caches in VRAM.
#[test]
fn host_kv_prefill_with_split_types_matches_vram() {
    use rusting_strata::{gguf::Gguf, gpu_model::GpuModel, model::Model};
    let gpu = common::gpu_lock();
    let path = std::env::temp_dir().join(format!("strata_kv_host_split_{}.gguf", std::process::id()));
    testutil::make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    let ids: Vec<u32> = (0..1900).map(|i| i * 5 % 7 + 1).collect();
    for (k, v) in [("f16", "q8"), ("q8", "f16")] {
        let _k = common::EnvVar::set(&gpu, "STRATA_KV_K", k);
        let _v = common::EnvVar::set(&gpu, "STRATA_KV_V", v);
        let run = |host: &str| -> Vec<(&'static str, Vec<f32>)> {
            let _h = common::EnvVar::set(&gpu, "STRATA_KV_HOST", host);
            common::backends().into_iter().map(|(bk, dev)| {
                let mut gm = GpuModel::load(&m, dev, 2048, 256, 0, 0).unwrap();
                gm.short = 0;
                (bk, gm.prefill(&ids).unwrap_or_else(|e| panic!("{bk}, K {k}, V {v}, host KV {host:?}: {e:#}")))
            }).collect()
        };
        let want = run("");
        for ((bk, got), (_, want)) in run("all").into_iter().zip(want) { assert_eq!(got, want, "{bk}: K {k}, V {v}"); }
    }
    std::fs::remove_file(&path).ok();
}

#[test]
fn cuda_host_kv_decode_matches_vram() {
    use rusting_strata::{gguf::Gguf, gpu_model::GpuModel, model::Model};
    let lock = common::gpu_lock();
    let path = std::env::temp_dir().join(format!("strata_host_decode_{}.gguf", std::process::id()));
    testutil::make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    let ids: Vec<u32> = (0..256).map(|i| i % 7 + 1).collect();
    let run = |host: &str| {
        common::backends().into_iter().find(|(bk, _)| *bk == "cuda").map(|(_, dev)| {
            let _h = common::EnvVar::set(&lock, "STRATA_KV_HOST", host);
            let mut gm = GpuModel::load(&m, dev, 512, 128, 0, 0).unwrap();
            gm.prefill(&ids).unwrap();
            gm.step(1).unwrap()
        })
    };
    if let Some(want) = run("") {
        let got = run("all").unwrap();
        assert_eq!(want.len(), got.len());
        for (a, b) in want.iter().zip(got) {
            assert!((a - b).abs() < 1e-3, "VRAM {a}, host KV {b}");
        }
    }
    drop(m);
    drop(g);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn shared_system_prompt_parks_kept_replies() {
    use rusting_strata::{gguf::Gguf, gpu_model::GpuModel, model::Model};
    let _lock = common::gpu_lock();
    let path = std::env::temp_dir().join(format!("strata_park_reply_{}.gguf", std::process::id()));
    testutil::make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    for (bk, dev) in common::backends() {
        let mut gm = GpuModel::load(&m, dev, 512, 128, 0, 0).unwrap();
        gm.cache_ram = 1 << 20;
        // A and B have one owner and a common system prompt. Save a reply
        // to each, then alternate again and reuse the whole rendered reply.
        for (i, branch) in [3, 4].into_iter().enumerate() {
            let (_, reused) = gm.prefill_cached(&[1, 2, branch, 5], 2, 2).unwrap();
            assert_eq!(reused, 2 * i, "{bk}");
            gm.step(6).unwrap();
            gm.keep_reply(&[6], 0, 0).unwrap();
        }
        for branch in [3, 4] {
            let (_, reused) = gm.prefill_cached(&[1, 2, branch, 5, 6, 7], 2, 5).unwrap();
            assert_eq!(reused, 5, "{bk}: branch {branch}");
        }
    }
    drop(m);
    drop(g);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn greedy_penalties_match_with_and_without_ngram_drafts() {
    use rusting_strata::{gguf::Gguf, gpu_model::GpuModel, model::Model, ops::{Sampler, argmax},
        ngram::{NgramConfig, NgramDrafter, SpecType}};
    let _lock = common::gpu_lock();
    let path = std::env::temp_dir().join(format!("strata_penalties_{}.gguf", std::process::id()));
    testutil::make_qwen3(&path, 0);
    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    for (bk, dev) in common::backends() {
        let mut gm = GpuModel::load(&m, dev, 128, 0, 0, 0).unwrap();
        let prompt = [0, 1, 2, 3, 4, 5, 1];
        gm.prefill(&prompt).unwrap();
        let logits = gm.step(2).unwrap();
        // Force a different choice from both raw argmax and the proposed 3.
        let target = (0..8).find(|&t| t != argmax(&logits) && t != 3).unwrap();
        let sampler = || Sampler { presence: 1000., hist: (0..8).filter(|&t| t != target).collect(), ..Sampler::greedy() };
        let mut plain = sampler();
        let expected = plain.pick(&logits).unwrap();
        assert_eq!(expected, target);
        for draft in [false, true] {
            gm.reset().unwrap();
            if draft {
                gm.ngram = Some(NgramDrafter::new(NgramConfig {
                    types: vec![SpecType::NgramSimple], size_n: 2, size_m: 2, draft_max: 2,
                    n_vocab: 8, ..Default::default()
                }, None).unwrap());
            }
            gm.prefill(&prompt).unwrap();
            let mut s = sampler();
            let (accepted, next) = gm.ngram_spec_step(2, &mut s).unwrap();
            assert_eq!(accepted, [2], "{bk}");
            assert_eq!(next as usize, expected, "{bk}");
            assert_eq!(s.hist, plain.hist);
            assert_eq!(gm.drafts.0 > 0, draft);
        }
    }
    drop(m);
    drop(g);
    std::fs::remove_file(path).unwrap();
}
