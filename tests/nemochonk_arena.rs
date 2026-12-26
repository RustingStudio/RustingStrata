//! NemoChonk with `--arena` on Vulkan: the routed experts in host memory the GPU copies from, against the mapped file,
//! on a small synthetic model (4 blocks, F32) whose experts do not fit the VRAM budget. Every logit must be the same bit
//! for bit with no home, with room for one expert tensor only (host-visible memory that runs out) and with all of them.
//! Its own test binary: it opens the process-wide GPU path through the environment.
use rusting_strata::gguf::{Gguf, MoeOptions};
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

fn build(path: &std::path::Path) {
    let (ne, nused, lat, nfe) = (16usize, 4usize, 256usize, 512usize);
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
        let (ty, raw): (u32, Vec<u8>) = (0, vals.iter().flat_map(|v| v.to_le_bytes()).collect());
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(&raw);
    }
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

#[test]
fn arena_keeps_every_bit() {
    let Ok(be) = rusting_strata::backend::open(Some("vulkan"), 0) else { return eprintln!("SKIP: no Vulkan device") };
    if !matches!(be.alloc_host_mapped(1 << 20), Ok(Some(_))) { return eprintln!("SKIP: no host memory the device copies from in place") }
    drop(be);
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_arena_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    build(&path);
    let g = Gguf::open(&path).unwrap();
    let (mut plain, mut exps, mut one) = (0usize, 0usize, 0usize);
    for t in g.tensors.values() {
        let n = g.bytes(t).len();
        if t.name.contains("_exps") { (exps, one) = (exps + n, n); } else { plain += n; }
    }
    // SAFETY: the only test of this binary; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
        // A quarter of the experts fit in VRAM.
        std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9));
        std::env::set_var("STRATA_NEMO_CPUMIN", "24");
    }
    // Two chunks, the second one with experts used by few tokens (on the CPU), then decode, which swaps cache slots.
    let prompt: Vec<u32> = (0..1100u32).map(|i| (i * i + 7 * i) % VOCAB as u32).collect();
    let run = |g: &Gguf, arena: Option<usize>| -> (usize, Vec<u32>) {
        let mut m = arena.map_or_else(|| NemoModel::new(g), |cap| NemoModel::with_arena(g, cap)).unwrap();
        let homes = m.arena_tensors();
        let mut bits: Vec<u32> = m.prefill(&prompt).unwrap().iter().map(|v| v.to_bits()).collect();
        for t in 0..24 { bits.extend(m.step(t * 5 % VOCAB as u32).unwrap().iter().map(|v| v.to_bits())); }
        drop(m);
        rusting_strata::deepseek::mat::dev_free();
        (homes, bits)
    };
    let (n, want) = run(&g, None);
    assert_eq!(n, 0, "no --arena, no homes");
    assert!(want.iter().all(|&b| f32::from_bits(b).is_finite()));
    for (cap, homes) in [(one - 1, 0), (one * 3 / 2, 1), (usize::MAX, 6)] {
        let (n, got) = run(&g, Some(cap));
        assert_eq!(n, homes, "expert tensors in host memory with a cap of {cap} bytes");
        assert!(got == want, "cap {cap}: the logits differ from the mapped file's");
    }
    // `--arena` with the file in anonymous memory first, and as the engine opens it for such a card, the file only mapped. It
    // stays readable after the experts left it.
    for arena_moves in [false, true] {
        let ga = Gguf::open_with_moe_options(&path, MoeOptions { arena: true, arena_moves, ..Default::default() }).unwrap();
        if arena_moves { assert!(ga.anon_spans().is_empty(), "the file was read into RAM"); }
        let (n, got) = run(&ga, None);
        if arena_moves || cfg!(target_os = "linux") { assert_eq!(n, 6); }
        assert!(got == want, "--arena, arena_moves {arena_moves}: the logits differ from the mapped file's");
        for t in g.tensors.values() { assert!(g.bytes(t) == ga.bytes(&ga.tensors[&t.name]), "{}", t.name); }
    }
    drop(g);
    let _ = std::fs::remove_dir_all(&dir);
}
