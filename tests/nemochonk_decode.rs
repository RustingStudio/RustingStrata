//! NemoChonk's decode steps with the experts chosen on the card (`STRATA_NEMO_DEVROUTE=1`) against the split path, where the
//! host chooses them, on synthetic GGUFs: after papillon's tests of the same name. `NEMO_TEST_BACKEND=hip|vulkan`
//! (default vulkan); skipped where the backend lacks the kernels (`Backend::nemo_dev_route_ok`).
//! Every case runs in a child process: the expert budget and most switches are fixed when the GPU path opens.
use rusting_strata::gguf::Gguf;
use rusting_strata::nemochonk::forward::{NemoModel, devroute_copies, devroute_drafts, devroute_layers, devroute_long, devroute_picks, devroute_stalls, picks_at, trace_picks};
use rusting_strata::ops::argmax;
use std::io::Write;

const N: usize = 256;
const VOCAB: usize = 96;
/// Recurrent layers: heads, state width, value width (the shapes the loader insists on).
const NH_GDP: usize = 2;
const DK: usize = 128;
const DV: usize = 64;
/// Attention: query heads of `HD` on one K/V head; indexer heads of `ID`, top-k.
const NH: usize = 16;
const HD: usize = 256;
const IH: usize = 4;
const ID: usize = 128;
const TOP: usize = 2048;
/// The dense FFN width.
const NF: usize = 512;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}


/// MXFP4 bytes of `vals`: per 32-value block the E8M0 exponent `e`, then 16 bytes with codes j (low) and j + 16 (high)
/// of the E2M1 grid times 2^(e - 127).
fn mxfp4(vals: &[f32]) -> Vec<u8> {
    let grid = [0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mut out = Vec::with_capacity(vals.len() / 32 * 17);
    for blk in vals.chunks_exact(32) {
        let mx = blk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let e = (if mx == 0.0 { 0 } else { (mx / 6.0).log2().ceil() as i32 + 127 }).clamp(1, 254) as u32;
        let d = 2f32.powi(e as i32 - 127);
        out.push(e as u8);
        let mut b = [0u8; 16];
        for (i, &v) in blk.iter().enumerate() {
            let a = (v.abs() / d).min(6.0);
            let mut best = 0usize;
            for j in 1..8 { if (grid[j] - a).abs() < (grid[best] - a).abs() { best = j; } }
            let code = best as u8 | if v < 0.0 { 8 } else { 0 };
            if i < 16 { b[i] |= code; } else { b[i - 16] |= code << 4; }
        }
        out.extend_from_slice(&b);
    }
    out
}

/// A small NemoChonk with MXFP4 experts and a fifth block after the trunk as its MTP head.
/// `plain`: the same expert values stored as F32.
fn build(path: &std::path::Path, ne: usize, nused: usize, lat: usize, nfe: usize, plain: bool) { build_seed(path, ne, nused, lat, nfe, plain, 7) }

fn build_seed(path: &std::path::Path, ne: usize, nused: usize, lat: usize, nfe: usize, plain: bool, mut seed: u64) {
    let (mut kv, mut n_kv) = (Vec::new(), 0u64);
    let mut key = |buf: &mut Vec<u8>, k: &str, ty: u32| { write_str(buf, &format!("nemochonk.{k}")); buf.extend_from_slice(&ty.to_le_bytes()); n_kv += 1; };
    let n_block = 5;
    write_str(&mut kv, "general.architecture");
    kv.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut kv, "nemochonk");
    let mut n_kv0 = 1u64;
    for (k, v) in [("block_count", n_block as u32), ("context_length", 32768), ("embedding_length", N as u32), ("attention.head_count", NH as u32),
                   ("attention.key_length", HD as u32), ("expert_count", ne as u32), ("expert_used_count", nused as u32),
                   ("expert_shared_count", 1), ("expert_gating_func", 2), ("expert_weights_norm", 1), ("moe_latent_size", lat as u32),
                   ("attention.indexer.head_count", IH as u32), ("attention.indexer.key_length", ID as u32), ("attention.indexer.top_k", TOP as u32),
                   ("ssm.group_count", NH_GDP as u32), ("ssm.state_size", DK as u32), ("ssm.inner_size", (NH_GDP * DV) as u32),
                   ("ssm.conv_kernel", 4), ("ssm.time_step_rank", NH_GDP as u32), ("hyper_connection.count", 3)] {
        key(&mut kv, k, 4);
        kv.extend_from_slice(&v.to_le_bytes());
    }
    key(&mut kv, "nextn_predict_layers", 4);
    kv.extend_from_slice(&1u32.to_le_bytes());
    for (k, v) in [("attention.layer_norm_rms_epsilon", 1e-5f32), ("attention.layer_norm_epsilon", 1e-6), ("expert_weights_scale", 2.5)] {
        key(&mut kv, k, 6);
        kv.extend_from_slice(&v.to_le_bytes());
    }
    let kv_layers = vec![0u32, 1, 0, 1, 1];
    let ff_layers = vec![NF as u32, 0, 0, 0, 0];
    let fe_layers = vec![0u32, nfe as u32, nfe as u32, nfe as u32, nfe as u32];
    for (k, v) in [("attention.head_count_kv", kv_layers), ("feed_forward_length", ff_layers), ("expert_feed_forward_length", fe_layers)] {
        key(&mut kv, k, 9);
        kv.extend_from_slice(&(n_block as u32).to_le_bytes());
        kv.extend_from_slice(&(n_block as u64).to_le_bytes());
        for x in v { kv.extend_from_slice(&x.to_le_bytes()); }
    }
    key(&mut kv, "router_bias_space", 8);
    write_str(&mut kv, "score");
    n_kv0 += n_kv;

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    // Uniform values of `scale` around `bias`.
    let mut t = |name: String, dims: &[usize], scale: f32, bias: f32| {
        let len: usize = dims.iter().product();
        let vals = (0..len).map(|_| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            bias + scale * ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0)
        }).collect();
        tensors.push((name, dims.iter().map(|&d| d as u64).collect(), vals));
    };
    let w = |fan_in: usize| 1.7 / (fan_in as f32).sqrt();
    t("token_embd.weight".into(), &[N, VOCAB], 1.0, 0.0);
    t("output_norm.weight".into(), &[N], 0.1, 1.0);
    t("output.weight".into(), &[N, VOCAB], w(N), 0.0);
    t("hc_head_read.weight".into(), &[3], 1.0, 0.0);
    for il in 0..n_block {
        let b = |n: &str| format!("blk.{il}.{n}");
        let draft = il == 4;
        t(b("attn_norm.weight"), &[N], 0.1, 1.0);
        t(b("ffn_norm.weight"), &[N], 0.1, 1.0);
        if !draft {
            for site in ["attn", "ffn"] {
                t(b(&format!("hc_{site}_read.weight")), &[3], 1.0, 0.0);
                t(b(&format!("hc_{site}_write.weight")), &[3], 1.0, 0.0);
                t(b(&format!("hc_{site}_mix.weight")), &[3, 3], 0.5, 0.3);
            }
        }
        if draft || il % 2 == 1 {
            t(b("attn_q.weight"), &[N, NH * HD], w(N), 0.0);
            t(b("attn_k.weight"), &[N, HD], w(N), 0.0);
            t(b("attn_v.weight"), &[N, HD], w(N), 0.0);
            t(b("attn_output.weight"), &[NH * HD, N], w(NH * HD), 0.0);
            t(b("indexer.attn_k.weight"), &[N, ID], w(N), 0.0);
            t(b("indexer.attn_q_b.weight"), &[N, IH * ID], w(N), 0.0);
            t(b("indexer.proj.weight"), &[N, IH], w(N), 0.0);
            t(b("indexer.q_norm.weight"), &[N], 0.1, 1.0);
            t(b("indexer.q_norm.bias"), &[N], 0.1, 0.0);
            t(b("indexer.k_norm.weight"), &[ID], 0.1, 1.0);
            t(b("indexer.k_norm.bias"), &[ID], 0.1, 0.0);
        } else {
            // Block 2's q and k projections are so small that the conv's q and k have a norm of about 1e-3.
            let qk = if il == 2 { 1e-5 } else { w(N) };
            let ch = NH_GDP * (DK + 3 * (DK + DV));
            t(b("attn_q.weight"), &[N, NH_GDP * DK], qk, 0.0);
            t(b("attn_k.weight"), &[N, 3 * NH_GDP * DK], qk, 0.0);
            t(b("attn_v.weight"), &[N, 3 * NH_GDP * DV], w(N), 0.0);
            t(b("attn_gate.weight"), &[N, NH_GDP * DV], w(N), 0.0);
            t(b("attn_output.weight"), &[NH_GDP * DV, N], w(NH_GDP * DV), 0.0);
            t(b("ssm_alpha.weight"), &[N, NH_GDP], w(N), 0.0);
            t(b("ssm_beta.weight"), &[N, 3 * NH_GDP], w(N), 0.0);
            t(b("ssm_conv1d.weight"), &[4, ch], 0.5, 0.0);
            t(b("ssm_a.weight"), &[NH_GDP], 0.3, -1.0);
            t(b("ssm_dt.bias"), &[NH_GDP], 0.5, -2.0);
            t(b("ssm_norm.weight"), &[NH_GDP * DV], 0.1, 1.0);
        }
        if il == 0 {
            t(b("ffn_up.weight"), &[N, NF], w(N), 0.0);
            t(b("ffn_down.weight"), &[NF, N], w(NF), 0.0);
        } else {
            if !draft { t(b("hc_moe_read.weight"), &[3], 1.0, 0.0); }
            t(b("ffn_pre_exp_norm.weight"), &[N], 0.1, 1.0);
            t(b("ffn_gate_inp.weight"), &[N, ne], 3.0 * w(N), 0.0);
            t(b("exp_probs_b.bias"), &[ne], 0.05, 0.0);
            t(b("ffn_latent_down.weight"), &[N, lat], w(N), 0.0);
            t(b("ffn_latent_up.weight"), &[lat, N], w(lat), 0.0);
            t(b("ffn_routed_norm.weight"), &[lat], 0.1, 1.0);
            t(b("ffn_up_exps.weight"), &[lat, nfe, ne], w(lat), 0.0);
            t(b("ffn_down_exps.weight"), &[nfe, lat, ne], w(nfe), 0.0);
            t(b("ffn_up_shexp.weight"), &[N, nfe], w(N), 0.0);
            t(b("ffn_down_shexp.weight"), &[nfe, N], w(nfe), 0.0);
        }
    }
    {
        let b = |n: &str| format!("blk.4.{n}");
        t(b("nextn.eh_proj.weight"), &[2 * N, N], w(2 * N), 0.0);
        t(b("nextn.enorm.weight"), &[N], 0.1, 1.0);
        t(b("nextn.hnorm.weight"), &[N], 0.1, 1.0);
        t(b("nextn.shared_head_norm.weight"), &[N], 0.1, 1.0);
    }
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv0.to_le_bytes());
    hdr.extend_from_slice(&kv);
    let mut data = Vec::new();
    for (name, dims, vals) in &tensors {
        data.resize(data.len().next_multiple_of(32), 0);
        write_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
        let (ty, raw): (u32, Vec<u8>) = if name.contains("_exps") && plain {
            let q = mxfp4(vals);
            let (cols, mut row) = (dims[0] as usize, vec![0f32; dims[0] as usize]);
            (0, q.chunks_exact(cols / 32 * 17).flat_map(|b| {
                rusting_strata::quant::dequant_row(rusting_strata::quant::GgmlType::MXFP4, b, &mut row);
                row.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()
            }).collect())
        } else if name.contains("_exps") { (39, mxfp4(vals)) } else { (0, vals.iter().flat_map(|v| v.to_le_bytes()).collect()) };
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(&raw);
    }
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

fn toks(n: usize, seed: usize) -> Vec<u32> { (0..n).map(|i| ((i * 37 + seed * 11 + i / 7) % VOCAB) as u32).collect() }

fn set(k: &str, v: Option<&str>) {
    // SAFETY: a child process runs one test on one thread, and no other thread reads the environment meanwhile.
    unsafe { match v { Some(v) => std::env::set_var(k, v), None => std::env::remove_var(k) } }
}

/// The largest difference of two logit rows over the range of the second.
fn apart(a: &[f32], b: &[f32]) -> f32 {
    assert!(a.len() == b.len() && a.iter().all(|v| v.is_finite()), "logits: {} of {}", a.len(), b.len());
    let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range
}

/// The reference is the split path on F32 experts (`exact`), whose activations are not quantized. The split path's int8
/// products and the CPU worker's lie up to 1 % from it on these weights, the card's E4M3 ones 0.2 %.
const TOL: f32 = 0.01;

/// What `f` gets from a model with F32 experts on the split path, alone on the device.
fn exact<R>(p: &Gguf, f: impl FnOnce(&mut NemoModel) -> R) -> R {
    rusting_strata::deepseek::mat::dev_free();
    let mut m = NemoModel::new(p).unwrap();
    route(false);
    let r = f(&mut m);
    drop(m);
    rusting_strata::deepseek::mat::dev_free();
    r
}

/// A step's logits and the experts each layer picked for its last token.
type Step = (Vec<f32>, Vec<Vec<usize>>);

/// `l` with the picks of the last token `m` has read.
fn at(m: &NemoModel, l: Vec<f32>) -> Step { let p = picks_at(m.toks.len() - 1); (l, p) }

/// Every step within `TOL` of the reference, but those where a router's near tie fell the other way in another rounding: there
/// the picks differ, by one expert a layer, in at most one step of eight. Returns the largest distance of the others.
fn close(what: &str, got: &[Step], want: &[Step]) -> f32 {
    assert_eq!(got.len(), want.len());
    let (mut worst, mut ties, mut far) = (0f32, 0, vec![]);
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(g.1.len() == 3 && w.1.len() == 3, "{what}: step {i}: picks of {} and {} layers", g.1.len(), w.1.len());
        let d = apart(&g.0, &w.0);
        let other: Vec<usize> = g.1.iter().zip(&w.1).map(|(a, b)| a.iter().filter(|e| !b.contains(e)).count()).collect();
        if other.iter().any(|&n| n > 0) {
            ties += 1;
            // A layer after a tie reads other streams: its picks may move too.
            assert!(other.iter().find(|&&n| n > 0) == Some(&1), "{what}: step {i} picks {:?}, not {:?}", g.1, w.1);
            continue;
        }
        worst = worst.max(d);
        if d > TOL { far.push((i, d)); }
    }
    eprintln!("{what}: {} steps, at most {worst:.5} of the logit range apart, {ties} with a tie", got.len());
    assert!(far.is_empty() && ties <= got.len().div_ceil(8), "{what}: {ties} ties, too far (step, distance): {far:?}");
    worst
}

/// Runs `body` with a model file in a child process that has `env` set: 12 experts of the real model's shapes (latent 768, width
/// 1024), of which a token takes 10, or with `tight` 32 small ones of which it takes 4. The second file holds the same weights with the experts as F32, for
/// `exact`. `tight`: room for the dense weights and half the experts.
fn child(name: &str, env: &[(&str, &str)], tight: bool, body: impl FnOnce(&Gguf, &Gguf)) -> String {
    if std::env::var_os("NEMO_TEST_CHILD").is_none() {
        // One child at a time: each sizes its expert cache by the VRAM it finds free.
        static ONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _one = ONE.lock().unwrap_or_else(|e| e.into_inner());
        let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture", "--test-threads", "1"])
            .env("NEMO_TEST_CHILD", "1").envs(env.iter().copied()).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        eprintln!("{name} {env:?}\n{err}");
        assert!(out.status.success() && (err.contains("child: done") || err.contains("SKIP")), "{name} {env:?} failed");
        return err.into_owned();
    }
    let bk = if std::env::var("NEMO_TEST_BACKEND").as_deref() == Ok("hip") { "hip" } else { "vulkan" };
    match rusting_strata::backend::open(Some(bk), 0) {
        Err(e) => { eprintln!("SKIP: {bk}: {e:#}"); return String::new() }
        Ok(b) if !b.nemo_dev_route_ok() => { eprintln!("SKIP: {bk} has no kernels for the device route"); return String::new() }
        Ok(_) => {}
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_route_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    // Few picks of many experts, so that some are looked up more than others and the admission has something to do.
    let (ne, used, lat, wide) = if tight { (32, 4, 256, 512) } else { (12, 10, 768, 1024) };
    build(&path, ne, used, lat, wide, false);
    let g = Gguf::open(&path).unwrap();
    let path = dir.join("plain.gguf");
    build(&path, ne, used, lat, wide, true);
    let plain_g = Gguf::open(&path).unwrap();
    for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", bk), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_CHUNK", "1024"), ("STRATA_NEMO_MTP_MIN_P", "0")] { set(k, Some(v)); }
    let (mut plain, mut exps) = (0usize, 0usize);
    for t in g.tensors.values() {
        if t.name.contains("_exps") { exps += g.bytes(t).len() } else if t.dims.len() == 2 && t.name != "token_embd.weight" { plain += g.bytes(t).len() }
    }
    if tight {
        // On HIP the dense matrices take whole chunks of 2 MiB and more, which the budget counts.
        let more = if bk == "hip" { 22_000_000 } else { 0 };
        set("STRATA_DS_GPU_EXPERTS", Some(&format!("{}", (plain + exps / 2 + more) as f64 / 1e9)));
    }
    trace_picks(true);
    body(&g, &plain_g);
    let _ = std::fs::remove_dir_all(&dir);
    eprintln!("child: done");
    String::new()
}

/// A model loaded with the route asked for: with `STRATA_MLOCK_EXPERTS=1` on HIP its down experts lie by column then.
fn open(g: &Gguf) -> NemoModel<'_> {
    route(true);
    let m = NemoModel::new(g).unwrap();
    let cols = std::env::var("STRATA_MLOCK_EXPERTS").as_deref() == Ok("1") && std::env::var("NEMO_TEST_BACKEND").as_deref() == Ok("hip") && std::env::var_os("STRATA_NEMO_DOWN_ROWS").is_none();
    assert_eq!(m.down_by_column(), cols && cfg!(target_feature = "avx2"));
    m
}

/// Switches the route. The split path runs without admission, so that it leaves the cache alone.
fn route(on: bool) {
    set("STRATA_NEMO_DEVROUTE", on.then_some("1"));
    set("STRATA_NEMO_NOADMIT", (!on).then_some("1"));
}

/// The prompt lengths to decode after: on the device caches, and past the indexer's top-k where the route goes there.
fn lengths() -> Vec<usize> {
    if devroute_long() { vec![300, 2045, 2300] } else { eprintln!("the attention past {TOP} keys is not on the card here: short contexts only"); vec![300, 2000] }
}

/// Logits of `n` steps after a fresh prompt.
fn steps(m: &mut NemoModel, on: bool, prompt: usize, n: usize) -> Vec<Step> {
    route(on);
    m.reset();
    m.prefill(&toks(prompt, 5)).unwrap();
    let before = devroute_layers();
    let out = (0..n).map(|t| {
        // The text changes every 30 tokens, and with it the experts it uses.
        let l = m.step(([11, 23, 47][t % 3] + 17 * (t as u32 / 30)) % VOCAB as u32).unwrap();
        if on { m.check_route().unwrap(); }
        at(m, l)
    }).collect();
    assert_eq!(devroute_layers() - before, if on { 3 * n as u64 } else { 0 }, "MoE layers on the route");
    out
}

/// Every expert in VRAM: no pick reaches the CPU worker. The route is no further from the
/// reference than the split path is.
#[test]
fn resident_experts_match_the_split_path() {
    child("resident_experts_match_the_split_path", &[], false, |g, p| {
        let want = exact(p, |m| lengths().into_iter().map(|n| steps(m, false, n, 8)).collect::<Vec<_>>());
        let mut m = open(g);
        for (n, want) in lengths().into_iter().zip(&want) {
            let split = steps(&mut m, false, n, 8);
            let p = devroute_picks();
            let got = steps(&mut m, true, n, 8);
            let q = devroute_picks();
            assert_eq!((q.0 - p.0, q.1 - p.1), (0, 8 * 3 * 10), "picks (on the CPU, all)");
            let s = close(&format!("split path, after {n} tokens"), &split, want);
            let r = close(&format!("route, resident, after {n} tokens"), &got, want);
            assert!(r <= s + 0.001);
        }
    });
}

/// Room for half the experts: the worker runs the others, and the admission changes slots between tokens, across layers. A
/// table entry that points at a slot's next owner shows in the logits. Copied through the staging ring between two tokens, and
/// from registered pages while the next token runs. The latter also with `STRATA_HIP_SYNC=1`, which runs one kernel at a time:
/// the same bits, so no copy reached a slot before its last reader was through.
#[test]
fn a_tight_cache_is_shared_with_the_cpu_worker() {
    let mut bits = vec![];
    for (pin, sync) in [("0", None), ("1", None), ("1", Some("1"))] {
        // A fixed share of the prompt's experts on the CPU: by default it follows measured times, and the two round differently.
        let mut env = vec![("STRATA_MLOCK_EXPERTS", pin), ("STRATA_NEMO_CPUMIN", "24")];
        env.extend(sync.map(|s| ("STRATA_HIP_SYNC", s)));
        let err = child("a_tight_cache_is_shared_with_the_cpu_worker", &env, true, |g, p| {
            let want = exact(p, |m| lengths().into_iter().map(|n| steps(m, false, n, 120)).collect::<Vec<_>>());
            for (n, want) in lengths().into_iter().zip(&want) {
                // An empty cache for every length: one that has settled admits little.
                rusting_strata::deepseek::mat::dev_free();
                let mut m = open(g);
                let (p, c) = (devroute_picks(), devroute_copies());
                let got = steps(&mut m, true, n, 120);
                let (q, e) = (devroute_picks(), devroute_copies());
                let (cpu, all) = (q.0 - p.0, q.1 - p.1);
                eprintln!("{cpu} of {all} picks on the CPU; matrices copied beside a step {}, between steps {}", e.0 - c.0, e.1 - c.1);
                // Where the rows on the card grow, as at the first step past the top-k, the planned copies go first. Not at every step.
                if std::env::var("STRATA_MLOCK_EXPERTS").as_deref() == Ok("1") { assert!(e.0 - c.0 >= 10 && e.0 - c.0 > e.1 - c.1, "too few copies ran beside a step"); }
                assert!(cpu > 0 && cpu < all);
                close(&format!("tight, after {n} tokens"), &got, want);
                let h = got.iter().flat_map(|s| &s.0).fold(0xcbf29ce484222325u64, |h, x| (h ^ x.to_bits() as u64).wrapping_mul(0x100000001b3));
                eprintln!("BITS after {n}: {h:016x}");
            }
        });
        if std::env::var_os("NEMO_TEST_CHILD").is_some() { return; }
        bits.push(err.lines().filter(|l| l.starts_with("BITS")).map(str::to_string).collect::<Vec<_>>());
    }
    assert_eq!(bits[1], bits[2], "the copies beside a step change its result");
}

/// Prompts of both kinds between the tokens of the route (a chunk on the card and a few tokens on the host's path), steps of the
/// split path among them, and a reset: each reads or changes the expert cache while the route has copies planned.
#[test]
fn prompts_between_tokens_see_a_settled_cache() {
    for pin in ["0", "1"] {
        child("prompts_between_tokens_see_a_settled_cache", &[("STRATA_MLOCK_EXPERTS", pin)], true, |g, p| {
            let run = |m: &mut NemoModel, on: bool, n: usize| {
                let n = if n == 2000 { 1500 } else { n };
                route(on);
                m.reset();
                let l = m.prefill(&toks(n, 5)).unwrap();
                let mut out = vec![at(m, l)];
                for round in 0..4 {
                    for t in 0..6 { let l = m.step((3 + 7 * t + round) % VOCAB as u32).unwrap(); out.push(at(m, l)); if on { m.check_route().unwrap(); } }
                    let l = m.prefill(&toks(if round % 2 == 0 { 60 } else { 5 }, 9 + round as usize)).unwrap();
                    out.push(at(m, l));
                    route(on && round != 1);
                    for t in 0..3 { let l = m.step((50 + t) % VOCAB as u32).unwrap(); out.push(at(m, l)); }
                    route(on);
                }
                out
            };
            let want = exact(p, |m| lengths().into_iter().map(|n| run(m, false, n)).collect::<Vec<_>>());
            let mut m = open(g);
            for (n, want) in lengths().into_iter().zip(&want) {
                let before = devroute_layers();
                let got = run(&mut m, true, n);
                assert!(devroute_layers() > before);
                close(&format!("with prompts between, from {n} tokens"), &got, want);
            }
        });
        if std::env::var_os("NEMO_TEST_CHILD").is_some() { return; }
    }
}

/// `--fixed-experts`: the route runs and admits nothing, so the same tokens miss the same picks every time.
#[test]
fn fixed_experts_keep_the_split() {
    child("fixed_experts_keep_the_split", &[("STRATA_FIXED_EXPERTS", "1"), ("STRATA_MLOCK_EXPERTS", "1")], true, |g, _| {
        let mut m = open(g);
        let mut runs = vec![];
        for _ in 0..3 {
            let p = devroute_picks();
            let out = steps(&mut m, true, 300, 20);
            let q = devroute_picks();
            runs.push((q.0 - p.0, q.1 - p.1, out));
        }
        eprintln!("{} of {} picks on the CPU", runs[0].0, runs[0].1);
        assert!(runs[0].0 > 0 && runs[0].0 < runs[0].1);
        for r in &runs[1..] {
            assert_eq!((r.0, r.1), (runs[0].0, runs[0].1), "the split changed");
            assert!(r.2 == runs[0].2, "the same split gives the same bits");
        }
    });
}

/// The down experts by column against by row, half the experts in VRAM and none admitted, every reader of the columns used:
/// prompts through the slots, prompts that borrow the cache and a short one whose rare experts run on the CPU bit for bit.
/// Tokens and drafts to a rounding: `nemo_down_col_q8` adds the same products in another order. The step after a dead worker
/// takes the host's path, whose card side is another GEMM by column (E4M3 for int8): close.
#[test]
fn down_experts_by_column_match_the_rows() {
    child("down_experts_by_column_match_the_rows", &[("STRATA_MLOCK_EXPERTS", "1"), ("STRATA_NEMO_CPUMIN", "24")], true, |g, _| {
        use rusting_strata::deepseek::mat::{BY_COL, dev_free};
        let count = || BY_COL.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
        let lent = rusting_strata::nemochonk::forward::dev_chunk_lent;
        let run = |rows: bool| {
            dev_free();
            set("STRATA_NEMO_DOWN_ROWS", rows.then_some("1"));
            let mut m = open(g);
            m.attach_mtp(g).unwrap();
            set("STRATA_NEMO_NOADMIT", Some("1"));
            let mut out = vec![];
            for (n, lend) in [(300, "4096"), (2300, "4096"), (2300, "512"), (60, "4096")] {
                set("STRATA_NEMO_LEND_MIN", Some(lend));
                let before = lent();
                m.reset();
                out.push((true, m.prefill(&toks(n, 5)).unwrap()));
                assert_eq!(lent() > before, lend == "512", "a prompt that borrows the cache");
                for t in 11..19 { out.push((false, m.step(t).unwrap())); }
                let mut next = argmax(&out.last().unwrap().1) as u32;
                for i in 0..6 {
                    let d = m.draft(next).unwrap();
                    let (a, b) = m.verify(next, d).unwrap();
                    let top = argmax(&a) as u32;
                    out.push((false, a));
                    if top == d && i % 2 == 0 { m.accept(); next = argmax(&b) as u32; } else { out.push((false, m.rollback(Some(top)).unwrap())); next = argmax(&out.last().unwrap().1) as u32; }
                }
            }
            assert!(m.end_route_worker(true));
            let host = m.step(7).unwrap();
            (out, host)
        };
        let (a, ha) = run(true);
        assert_eq!(count(), [0; 4], "rows asked for");
        let (b, hb) = run(false);
        let c = count();
        eprintln!("by column: {} units of prompt chunks, {} decode calls on the card, {} experts of the CPU worker, {} other matrices", c[0], c[1], c[2], c[3]);
        assert!(c.iter().all(|&n| n > 0), "a path did not run by column: {c:?}");
        assert_eq!(a.len(), b.len());
        let mut worst = 0f32;
        for (i, ((prompt, x), (_, y))) in a.iter().zip(&b).enumerate() {
            let n = x.iter().zip(y).filter(|(x, y)| x.to_bits() != y.to_bits()).count();
            let d = apart(x, y);
            if *prompt { assert_eq!(n, 0, "output {i}, a prompt: {n} of {} logits differ, by {d:e} of the range", x.len()); } else { worst = worst.max(d); }
        }
        assert!(worst <= 1e-5, "decode: {worst:e} of the logit range apart");
        let d = apart(&hb, &ha);
        eprintln!("by column: the prompts' bits, {} outputs at most {worst:e} of the logit range apart; the host's step {d:.5} of the logit range apart", a.len());
        assert!(d <= TOL);
    });
}

/// Two models in turn on one open device: the memory of the columns goes with a model, and the other one gets the same
/// addresses for other weights, under which the card's cache must not find what the last one left there.
#[test]
fn a_second_model_does_not_find_the_first_ones_experts() {
    child("a_second_model_does_not_find_the_first_ones_experts", &[("STRATA_MLOCK_EXPERTS", "1")], true, |g, _| {
        let path = std::env::temp_dir().join(format!("strata_nemochonk_route_{}", std::process::id())).join("other.gguf");
        build_seed(&path, 32, 4, 256, 512, false, 1234567);
        let other = Gguf::open(&path).unwrap();
        let mut later = 0;
        for i in 0..6 {
            let mut m = open(if i % 2 == 0 { g } else { &other });
            m.prefill(&toks(300, 5 + i)).unwrap();
            let mut named = 0;
            for t in 0..60 {
                m.step(([11, 23, 47][t % 3] + 17 * (t as u32 / 30)) % VOCAB as u32).unwrap();
                named = m.check_route().unwrap_or_else(|e| panic!("model {i}, step {t}: {e:#}"));
            }
            eprintln!("model {i}: the tables name {named} experts");
            if i > 0 { later += named; }
        }
        assert!(later > 0, "no expert of a later model came into the cache");
    });
}

/// The CPU worker is gone, without a word or with its abort word up: the step gives up, runs again with the host's choice from
/// the state before it, and the next step has a new worker. After three of them the model stays on the split path.
#[test]
fn a_dead_worker_costs_one_step() {
    child("a_dead_worker_costs_one_step", &[("STRATA_MLOCK_EXPERTS", "1")], true, |g, p| {
        let want = exact(p, |m| lengths().into_iter().map(|n| steps(m, false, n, 24)).collect::<Vec<_>>());
        for (n, want) in lengths().into_iter().zip(&want) {
            let mut m = open(g);
            route(true);
            m.reset();
            m.prefill(&toks(n, 5)).unwrap();
            let (mut got, before) = (vec![], devroute_stalls());
            for t in 0..24 {
                if t % 6 == 3 { m.end_route_worker(t % 12 == 3); }
                let t0 = std::time::Instant::now();
                let l = m.step([11, 23, 47][t % 3]).unwrap();
                got.push(at(&m, l));
                if t % 6 == 3 { eprintln!("step {t} without its worker: {:.0} ms, {} stalls", t0.elapsed().as_secs_f64() * 1e3, devroute_stalls() - before); }
            }
            assert_eq!(devroute_stalls() - before, 3);
            let layers = devroute_layers();
            m.step(1).unwrap();
            assert_eq!(devroute_layers(), layers, "after three stalls the host chooses");
            close(&format!("dead workers, after {n} tokens"), &got, want);
        }
    });
}

/// A token and its MTP draft in one step of two rows, drafts taken and drafts rejected, against single steps of the split
/// path on the same tokens. The head runs between the steps, on the same expert cache.
#[test]
fn a_draft_pair_runs_on_the_route() {
    for pin in ["0", "1"] {
        child("a_draft_pair_runs_on_the_route", &[("STRATA_MLOCK_EXPERTS", pin)], true, |g, p| {
            let mut m = open(g);
            m.attach_mtp(g).unwrap();
            let mut runs = vec![];
            for n in lengths() {
                let n = if n == 2000 { 1900 } else { n };
                route(true);
                m.reset();
                let mut next = argmax(&m.prefill(&toks(n, 5)).unwrap()) as u32;
                let (mut fed, mut got) = (vec![], vec![]);
                let (before, picks) = (devroute_layers(), devroute_picks());
                for i in 0..20 {
                    // The head of a random model is seldom right: every other draft is the token the trunk will pick.
                    let ck = m.checkpoint();
                    let guess = m.draft(next).unwrap();
                    m.restore(&ck);
                    let right = argmax(&m.step(next).unwrap()) as u32;
                    m.restore(&ck);
                    assert_eq!(guess, m.draft(next).unwrap(), "the draft after a restore");
                    let d = if i % 2 == 0 { right } else { (right + 1) % VOCAB as u32 };
                    let (a, b) = m.verify(next, d).unwrap();
                    fed.push(next);
                    let top = argmax(&a) as u32;
                    let end = m.toks.len();
                    got.push((a, picks_at(end - 2)));
                    assert!(m.check_route().unwrap() > 0);
                    if top == d {
                        m.accept();
                        fed.push(d);
                        next = argmax(&b) as u32;
                        got.push((b, picks_at(end - 1)));
                    } else {
                        let l = m.rollback(Some(top)).unwrap();
                        fed.push(top);
                        next = argmax(&l) as u32;
                        got.push(at(&m, l));
                    }
                }
                let q = devroute_picks();
                eprintln!("{} layers on the route, {} of {} picks on the CPU, drafts {:?}", devroute_layers() - before, q.0 - picks.0, q.1 - picks.1, m.drafts());
                assert!(devroute_layers() - before >= 3 * 20 && m.drafts().1 > 0 && m.drafts().1 < m.drafts().0);
                assert_eq!(m.toks.len(), n + fed.len());
                runs.push((n, fed, got));
            }
            drop(m);
            exact(p, |m| for (n, fed, got) in &runs {
                m.reset();
                m.prefill(&toks(*n, 5)).unwrap();
                let want: Vec<Step> = fed.iter().map(|&t| { let l = m.step(t).unwrap(); at(m, l) }).collect();
                close(&format!("pairs, after {n} tokens"), got, &want);
            });
        });
        if std::env::var_os("NEMO_TEST_CHILD").is_some() { return; }
    }
}

/// The MTP head's guesses from the card against its host path, on the same tokens: drafts taken, drafts rejected, tokens fed
/// without a draft, then a stretch on the host after the card's rows and a draft whose CPU worker is gone. On random weights the
/// logits lie close together, so one guess in eight may fall the other way in another rounding.
#[test]
fn drafts_on_the_card_follow_the_host() {
    for (tight, pin) in [(false, "1"), (true, "1"), (true, "0")] {
        child("drafts_on_the_card_follow_the_host", &[("STRATA_MLOCK_EXPERTS", pin), ("NEMO_TEST_TIGHT", if tight { "1" } else { "0" })], std::env::var("NEMO_TEST_TIGHT").as_deref() == Ok("1"), |g, _| {
            // The child goes through this loop's first round, whichever case it was started for.
            let tight = std::env::var("NEMO_TEST_TIGHT").as_deref() == Ok("1");
            route(true);
            let run = |n: usize, host: bool| {
                set("STRATA_NEMO_MTP_HOST", host.then_some("1"));
                // A model of its own: three lost workers end the route for good.
                let mut m = NemoModel::new(g).unwrap();
                m.attach_mtp(g).unwrap();
                m.prefill(&toks(n, 5)).unwrap();
                let (before, stalls, mut lost, mut out) = (devroute_drafts(), devroute_stalls(), 0, vec![]);
                for i in 0..40u32 {
                    let (a, b, c) = ((3 + 7 * i) % VOCAB as u32, (50 + 11 * i) % VOCAB as u32, (20 + 13 * i) % VOCAB as u32);
                    // Three drafts in the middle on the host: it needs the rows the card's drafts left there.
                    set("STRATA_NEMO_MTP_HOST", (host || (20..23).contains(&i)).then_some("1"));
                    if !host && i == 30 { assert!(m.end_route_worker(false)); }
                    out.push(m.draft(a).unwrap());
                    // A guess whose experts all lie in VRAM does not ask for the worker.
                    if i == 30 { lost = devroute_stalls() - stalls; }
                    match i % 4 {
                        3 => { m.step(a).unwrap(); }
                        r => {
                            m.verify(a, b).unwrap();
                            if r == 1 { m.rollback(Some(c)).unwrap(); } else { m.accept(); }
                        }
                    }
                }
                assert_eq!(devroute_drafts() - before, if host { 0 } else { 37 - lost }, "drafts on the card");
                assert!(lost <= (tight && !host) as u64);
                (out, lost)
            };
            let mut lost = 0;
            for n in lengths() {
                // The pairs stay on one side of the 2048 keys where the trunk's attention changes caches.
                let n = if n == 2045 { 1900 } else { n };
                let ((card, gone), (host, _)) = (run(n, false), run(n, true));
                lost += gone;
                let off = card.iter().zip(&host).filter(|(a, b)| a != b).count();
                eprintln!("after {n} tokens: {off} of {} guesses differ", card.len());
                assert!(off <= card.len() / 8, "after {n} tokens: {card:?} and on the host {host:?}");
            }
            assert_eq!(lost > 0, tight, "drafts that waited for a worker that was gone");
        });
        if std::env::var_os("NEMO_TEST_CHILD").is_some() { return; }
    }
}

/// A checkpoint, steps whose rows only the card takes, a restore, and a continuation short enough to run on the host: the next
/// step must read the continuation's rows, not the dropped ones at the same positions. Against the same pieces read afresh.
#[test]
fn a_restore_drops_the_rows_of_the_route() {
    child("a_restore_drops_the_rows_of_the_route", &[("STRATA_MLOCK_EXPERTS", "1")], false, |g, _| {
        let mut m = open(g);
        for n in lengths() {
            let n = if n == 2000 { 1900 } else { n };
            route(true);
            m.reset();
            m.prefill(&toks(n, 5)).unwrap();
            let ck = m.checkpoint();
            for t in 0..44u32 { m.step((40 + 5 * t) % VOCAB as u32).unwrap(); }
            m.restore(&ck);
            m.prefill(&toks(40, 9)).unwrap();
            let got = [11, 12].map(|t| { let l = m.step(t).unwrap(); at(&m, l) });
            m.reset();
            m.prefill(&toks(n, 5)).unwrap();
            m.prefill(&toks(40, 9)).unwrap();
            let fresh = [11, 12].map(|t| { let l = m.step(t).unwrap(); at(&m, l) });
            close(&format!("restored at {n} tokens"), &got, &fresh);
        }
    });
}
