//! NemoChonk's prompt path on the GPU with IQ2_XXS routed experts (the weight type of the reported quantized model)
//! against the host, on a synthetic GGUF built in memory: 4 blocks (recurrent + dense FFN, attention + MoE, recurrent
//! + MoE with q and k of norm about 1e-3, attention + MoE), 16 query heads on one K/V head, an indexer top-k of 16,
//! the real expert shapes (latent 768, expert width 1024, 12 experts, 10 picks).
//! Its own test binary: it opens the process-wide GPU path and switches variables between runs.
//! The tests set process-wide environment variables: run them one at a time.
use rusting_strata::gguf::Gguf;
use rusting_strata::nemochonk::forward::NemoModel;
use std::io::Write;

const N: usize = 256;
const VOCAB: usize = 96;
/// Recurrent layers: heads, state width, value width (the shapes the loader insists on).
const NH_GDP: usize = 2;
const DK: usize = 128;
const DV: usize = 64;
/// Attention: query heads of `HD` on one K/V head; indexer heads of `ID`, top-k.
const NH: usize = 16;
const HD: usize = 64;
const IH: usize = 4;
const ID: usize = 32;
const TOP: usize = 16;
/// The dense FFN width.
const NF: usize = 512;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// IQ2_XXS routed experts with the real NemoChonk shapes: latent 768, expert width 1024, 12 experts, 10 picks.
fn build_iq2xxs_wide(path: &std::path::Path) { build_impl(path, 12, 10, 768, 1024) }

/// IQ2_XXS bytes of `vals`: per 256-value block the f16 scale from the values' RMS, then 64 random bytes (grid
/// indexes, sign bits and per-sub-block scales; every grid point is finite).
fn iq2xxs(vals: &[f32]) -> Vec<u8> {
    let rms = (vals.iter().map(|v| v * v).sum::<f32>() / vals.len() as f32).sqrt().max(1e-2);
    let d = half::f16::from_f32(rms / 32.0).to_le_bytes();
    let mut s = 0x9e3779b97f4a7c15u64;
    (0..vals.len() / 256).flat_map(|_| {
        let mut b = [0u8; 66];
        b[0..2].copy_from_slice(&d);
        for x in &mut b[2..] { s ^= s << 13; s ^= s >> 7; s ^= s << 17; *x = s as u8; }
        b
    }).collect()
}

fn build_impl(path: &std::path::Path, ne: usize, nused: usize, lat: usize, nfe: usize) {
    let (mut kv, mut n_kv) = (Vec::new(), 0u64);
    let mut key = |buf: &mut Vec<u8>, k: &str, ty: u32| { write_str(buf, &format!("nemochonk.{k}")); buf.extend_from_slice(&ty.to_le_bytes()); n_kv += 1; };
    write_str(&mut kv, "general.architecture");
    kv.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut kv, "nemochonk");
    let mut n_kv0 = 1u64;
    for (k, v) in [("block_count", 4u32), ("context_length", 32768), ("embedding_length", N as u32), ("attention.head_count", NH as u32),
                   ("attention.key_length", HD as u32), ("expert_count", ne as u32), ("expert_used_count", nused as u32),
                   ("expert_shared_count", 1), ("expert_gating_func", 2), ("expert_weights_norm", 1), ("moe_latent_size", lat as u32),
                   ("attention.indexer.head_count", IH as u32), ("attention.indexer.key_length", ID as u32), ("attention.indexer.top_k", TOP as u32),
                   ("ssm.group_count", NH_GDP as u32), ("ssm.state_size", DK as u32), ("ssm.inner_size", (NH_GDP * DV) as u32),
                   ("ssm.conv_kernel", 4), ("ssm.time_step_rank", NH_GDP as u32), ("hyper_connection.count", 3)] {
        key(&mut kv, k, 4);
        kv.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [("attention.layer_norm_rms_epsilon", 1e-5f32), ("attention.layer_norm_epsilon", 1e-6), ("expert_weights_scale", 2.5)] {
        key(&mut kv, k, 6);
        kv.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [("attention.head_count_kv", [0u32, 1, 0, 1]), ("feed_forward_length", [NF as u32, 0, 0, 0]), ("expert_feed_forward_length", [0, nfe as u32, nfe as u32, nfe as u32])] {
        key(&mut kv, k, 9);
        kv.extend_from_slice(&4u32.to_le_bytes());
        kv.extend_from_slice(&4u64.to_le_bytes());
        for x in v { kv.extend_from_slice(&x.to_le_bytes()); }
    }
    key(&mut kv, "router_bias_space", 8);
    write_str(&mut kv, "score");
    n_kv0 += n_kv;

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut seed = 7u64;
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
    for il in 0..4 {
        let b = |n: &str| format!("blk.{il}.{n}");
        t(b("attn_norm.weight"), &[N], 0.1, 1.0);
        t(b("ffn_norm.weight"), &[N], 0.1, 1.0);
        for site in ["attn", "ffn"] {
            t(b(&format!("hc_{site}_read.weight")), &[3], 1.0, 0.0);
            t(b(&format!("hc_{site}_write.weight")), &[3], 1.0, 0.0);
            t(b(&format!("hc_{site}_mix.weight")), &[3, 3], 0.5, 0.3);
        }
        if il % 2 == 0 {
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
        } else {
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
        }
        if il == 0 {
            t(b("ffn_up.weight"), &[N, NF], w(N), 0.0);
            t(b("ffn_down.weight"), &[NF, N], w(NF), 0.0);
        } else {
            t(b("hc_moe_read.weight"), &[3], 1.0, 0.0);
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
        let (ty, raw): (u32, Vec<u8>) = if name.contains("_exps") { (16, iq2xxs(vals)) } else { (0, vals.iter().flat_map(|v| v.to_le_bytes()).collect()) };
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(&raw);
    }
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

/// The tests set process-wide environment variables: run them one at a time.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn backend_name() -> &'static str {
    match std::env::var("NEMO_TEST_BACKEND").as_deref() {
        Ok("hip") => "hip",
        Ok("cuda") => "cuda",
        _ => "vulkan",
    }
}

fn backend_open() -> bool {
    let bk = backend_name();
    if let Err(e) = rusting_strata::backend::open(Some(bk), 0) { eprintln!("SKIP: {bk}: {e:#}"); return false; }
    true
}

/// The prompt path on the card with IQ2_XXS routed experts against the host: the wide shapes (latent 768, expert
/// width 1024, 12 experts, 10 picks) and a 2176-token prompt in chunks of 1024 (10240 pairs a chunk, so more than one
/// unit), once with every expert resident and once with a budget that keeps a quarter of them in VRAM and streams the
/// rest through the staging slots. Each mode runs in a child process: the expert budget is fixed when the GPU path
/// opens.
#[test]
fn iq2xxs_prompt_path_matches_host() {
    if std::env::var_os("NEMO_TEST_IQ2XXS").is_none() {
        if !backend_open() { return; }
        for mode in ["all", "staged"] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "iq2xxs_prompt_path_matches_host", "--nocapture"])
                .env("NEMO_TEST_IQ2XXS", mode).env("NEMO_TEST_BACKEND", backend_name()).output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("{err}");
            assert!(out.status.success() && err.contains("IQ2XXS"), "the IQ2XXS run ({mode}) failed");
        }
        return;
    }
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !backend_open() { return; }
    let mode = std::env::var("NEMO_TEST_IQ2XXS").unwrap();
    let staged = mode == "staged";
    let bk = backend_name();
    // SAFETY: this child runs only this test; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk);
        std::env::set_var("STRATA_NEMO_CHUNK", "1024");
        std::env::set_var("STRATA_NEMO_CPUMIN", "0");
        std::env::set_var("STRATA_NEMO_FAST", "1");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_iq2xxs_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_iq2xxs.gguf");
    build_iq2xxs_wide(&path);
    let g = Gguf::open(&path).unwrap();
    assert_eq!(g.tensors["blk.1.ffn_up_exps.weight"].ty, 16, "the experts are stored IQ2_XXS");
    if staged {
        let (mut plain, mut exps) = (0usize, 0usize);
        for t in g.tensors.values() { if t.name.contains("_exps") { exps += g.bytes(t).len() } else { plain += g.bytes(t).len() } }
        eprintln!("IQ2XXS wide: plain {plain} bytes, experts {exps} bytes; budget {}", plain + exps / 4);
        // SAFETY: before the GPU path opens.
        unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9)) };
    }
    let mut m = NemoModel::new(&g).unwrap();
    let prompt: Vec<u32> = (0..2176).map(|i| ((400 + i % 31) % VOCAB) as u32).collect();
    m.reset();
    let gpu = m.prefill(&prompt);
    let fell = rusting_strata::nemochonk::forward::cpu_fallbacks();
    assert!(fell.is_empty(), "the IQ2XXS GPU session ran {fell:?} on the CPU");
    const HOST: [&str; 3] = ["STRATA_NEMO_NOGDPCHUNK", "STRATA_NEMO_NOGPUATT", "STRATA_NEMO_NOFUSE"];
    for v in HOST { unsafe { std::env::set_var(v, "1") } }
    m.reset();
    let host = m.prefill(&prompt);
    for v in HOST { unsafe { std::env::remove_var(v) } }
    assert!(gpu.len() == VOCAB && gpu.iter().all(|x| x.is_finite()), "logits {gpu:?}");
    let range = host.iter().cloned().fold(f32::MIN, f32::max) - host.iter().cloned().fold(f32::MAX, f32::min);
    let max = gpu.iter().zip(&host).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let (ta, tb) = (rusting_strata::ops::argmax(&gpu), rusting_strata::ops::argmax(&host));
    eprintln!("IQ2XXS ({mode}) prefill: max diff {max:.4} of range {range:.3}, top {ta} vs {tb}");
    assert!(max <= 0.01 * range, "IQ2XXS prefill: GPU and host differ by {max} (range {range})");
    drop(m); drop(g);
    let _ = std::fs::remove_dir_all(&dir);
}
