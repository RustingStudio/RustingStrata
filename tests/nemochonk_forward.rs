//! NemoChonk's prompt path on the GPU (the chunk's rows on the card) against the same model with the recurrent layers,
//! the attention and the MoE inputs of a chunk on the host (`STRATA_NEMO_NOGDPCHUNK`, `STRATA_NEMO_NOGPUATT`,
//! `STRATA_NEMO_NOFUSE`, `STRATA_NEMO_NOCHUNKDEV`),
//! on a synthetic GGUF built in memory: 4 blocks (recurrent + dense FFN, attention + MoE, recurrent + MoE with q and k
//! of norm about 1e-3, attention + MoE), 16 query heads on one K/V head, an indexer top-k of 16.
//! Its own test binary: it opens the process-wide GPU path and switches variables between runs. The test runs itself
//! again in child processes with a VRAM budget that leaves most routed experts staged (`NEMO_TEST_STAGED`), so the
//! chunks stream them through the slots and run the rarely used ones on the CPU: once from the mapped file, once with
//! the host-visible expert arena (`--arena`), which then also checks that every load decides about the arena afresh.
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
/// Experts, used a token, expert width, latent width; the dense FFN width.
const NE: usize = 8;
const NUSED: usize = 2;
const NFE: usize = 128;
const LAT: usize = 64;
const NF: usize = 512;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

/// The GGUF, all tensors F32.
fn build(path: &std::path::Path) { build_seeded(path, 7) }

/// `build` with other weights for another `seed`.
fn build_seeded(path: &std::path::Path, seed0: u64) {
    let (mut kv, mut n_kv) = (Vec::new(), 0u64);
    let mut key = |buf: &mut Vec<u8>, k: &str, ty: u32| { write_str(buf, &format!("nemochonk.{k}")); buf.extend_from_slice(&ty.to_le_bytes()); n_kv += 1; };
    write_str(&mut kv, "general.architecture");
    kv.extend_from_slice(&8u32.to_le_bytes());
    write_str(&mut kv, "nemochonk");
    let mut n_kv0 = 1u64;
    for (k, v) in [("block_count", 4u32), ("context_length", 32768), ("embedding_length", N as u32), ("attention.head_count", NH as u32),
                   ("attention.key_length", HD as u32), ("expert_count", NE as u32), ("expert_used_count", NUSED as u32),
                   ("expert_shared_count", 1), ("expert_gating_func", 2), ("expert_weights_norm", 1), ("moe_latent_size", LAT as u32),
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
    for (k, v) in [("attention.head_count_kv", [0u32, 1, 0, 1]), ("feed_forward_length", [NF as u32, 0, 0, 0]), ("expert_feed_forward_length", [0, NFE as u32, NFE as u32, NFE as u32])] {
        key(&mut kv, k, 9);
        kv.extend_from_slice(&4u32.to_le_bytes());
        kv.extend_from_slice(&4u64.to_le_bytes());
        for x in v { kv.extend_from_slice(&x.to_le_bytes()); }
    }
    key(&mut kv, "router_bias_space", 8);
    write_str(&mut kv, "score");
    n_kv0 += n_kv;

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut seed = seed0;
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
            t(b("ffn_gate_inp.weight"), &[N, NE], 3.0 * w(N), 0.0);
            t(b("exp_probs_b.bias"), &[NE], 0.05, 0.0);
            t(b("ffn_latent_down.weight"), &[N, LAT], w(N), 0.0);
            t(b("ffn_latent_up.weight"), &[LAT, N], w(LAT), 0.0);
            t(b("ffn_routed_norm.weight"), &[LAT], 0.1, 1.0);
            t(b("ffn_up_exps.weight"), &[LAT, NFE, NE], w(LAT), 0.0);
            t(b("ffn_down_exps.weight"), &[NFE, LAT, NE], w(NFE), 0.0);
            t(b("ffn_up_shexp.weight"), &[N, NFE], w(N), 0.0);
            t(b("ffn_down_shexp.weight"), &[NFE, N], w(NFE), 0.0);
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
        hdr.extend_from_slice(&0u32.to_le_bytes());
        hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
        for &v in vals { data.extend_from_slice(&v.to_le_bytes()); }
    }
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

fn toks(n: usize, seed: usize) -> Vec<u32> { (0..n).map(|i| ((i * 37 + seed * 11 + i / 7) % VOCAB) as u32).collect() }

/// The logits after each step of one session: a prompt of 18000 tokens in chunks of 2100 (each over a `dev::PIECE`
/// border, far more keys than the top-k; from the eighth chunk on, at p0 14700, the indexer scores of a chunk no
/// longer fit one 128 MB block, so they go in two), a continuation of 60, two decode tokens, a continuation of 100
/// without a reset (the chat case: the decode tokens' rows go up with the chunk's) and one more token; then a reset, a
/// prompt of 10 (within the top-k: the plain causal attention, which keeps no rows on the card, so the card's rows of the
/// session before must not count) and a continuation of 100 at p0 10 (the indexer path, which puts all the rows up).
/// Then two models side by side: the first's continuation must read its own rows on the card, not the second's.
fn session(g: &Gguf, m: &mut NemoModel) -> Vec<Vec<f32>> {
    // SAFETY: this binary's only test; nothing else reads the environment meanwhile.
    unsafe { std::env::set_var("STRATA_NEMO_CHUNK", "2100") };
    m.reset();
    let mut out = vec![m.prefill(&toks(18000, 1)), m.prefill(&toks(60, 2))];
    out.push(m.step(5));
    out.push(m.step(9));
    out.push(m.prefill(&toks(100, 8)));
    out.push(m.step(3));
    m.reset();
    out.push(m.prefill(&toks(10, 3)));
    out.push(m.prefill(&toks(100, 4)));
    m.reset();
    out.push(m.prefill(&toks(300, 5)));
    let mut other = NemoModel::new(g).unwrap();
    out.push(other.prefill(&toks(300, 6)));
    out.push(m.prefill(&toks(100, 7)));
    out
}

#[test]
fn gpu_prompt_path_matches_host() {
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    // SAFETY: set before the GPU path opens; this binary has no other test.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", "vulkan");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_nemochonk.gguf");
    build(&path);
    let mode = std::env::var("NEMO_TEST_STAGED").ok();
    let (staged, with_arena) = (mode.is_some(), mode.as_deref() == Some("arena"));
    let open = |p: &std::path::Path, arena: bool| Gguf::open_with_moe_options(p,
        rusting_strata::gguf::MoeOptions { arena, vk_arena: arena, ..Default::default() }).unwrap();
    let g = open(&path, with_arena);
    if staged {
        // The plain weights and about a quarter of the routed experts fit the budget; the rest are staged.
        let (mut plain, mut exps) = (0usize, 0usize);
        for t in g.tensors.values() { if t.name.contains("_exps") { exps += g.bytes(t).len() } else { plain += g.bytes(t).len() } }
        // SAFETY: before the GPU path opens; this binary has no other test.
        unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 4) as f64 / 1e9)) };
    }
    let mut m = NemoModel::new(&g).unwrap();
    let gpu = session(&g, &mut m);
    let (slots, cpu) = rusting_strata::nemochonk::forward::dev_chunk_staged();
    eprintln!("staged experts of on-card chunks: {slots} through the slots, {cpu} on the CPU");
    if staged { assert!(slots > 0 && cpu > 0, "staged experts: {slots} through the slots, {cpu} on the CPU"); }
    if with_arena { eprintln!("arena: {:?} (experts, bytes, cap)", rusting_strata::deepseek::mat::arena_stats()); }
    // A stage that fell back to the CPU would make the comparison host against host.
    let fell = rusting_strata::nemochonk::forward::cpu_fallbacks();
    assert!(fell.is_empty(), "the GPU session ran {fell:?} on the CPU");
    // The prompt chunks ran with their rows on the card, no stage of them through the host (`STRATA_NEMO_NODEV`
    // keeps the streams on the host: then none may).
    let chunks = rusting_strata::nemochonk::forward::dev_chunks();
    if std::env::var_os("STRATA_NEMO_NODEV").is_some() { assert_eq!(chunks, 0, "prompt chunks ran on the card under STRATA_NEMO_NODEV"); }
    else { assert!(chunks >= 10, "only {chunks} prompt chunks ran on the card"); }
    let fell = rusting_strata::nemochonk::forward::dev_chunk_fallbacks();
    assert!(fell.is_empty(), "the on-card chunks ran {fell:?} through the host");
    const HOST: [&str; 4] = ["STRATA_NEMO_NOGDPCHUNK", "STRATA_NEMO_NOGPUATT", "STRATA_NEMO_NOFUSE", "STRATA_NEMO_NOCHUNKDEV"];
    for v in HOST { unsafe { std::env::set_var(v, "1") } }
    let host = session(&g, &mut m);
    for v in HOST { unsafe { std::env::remove_var(v) } }
    for (i, (a, b)) in gpu.iter().zip(&host).enumerate() {
        assert!(a.len() == VOCAB && a.iter().all(|x| x.is_finite()), "step {i}: logits {a:?}");
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let max = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("step {i}: max diff {max:.4} of a logit range {range:.3}");
        assert!(max <= 0.002 * range, "step {i}: GPU prompt path and host differ by {max} (range {range})");
    }
    drop(m);
    if with_arena { arena_loads(&g, &dir, open); }
    drop(g);
    let _ = std::fs::remove_dir_all(&dir);
    if !staged {
        for mode in ["1", "arena"] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "gpu_prompt_path_matches_host", "--nocapture"]).env("NEMO_TEST_STAGED", mode).output().unwrap();
            let err = String::from_utf8_lossy(&out.stderr);
            eprintln!("{err}");
            assert!(out.status.success() && err.contains("staged experts of on-card chunks"), "the run with staged experts ({mode}) failed");
        }
    }
}

/// After the session with the arena (`g1`, its model dropped): a load without the arena uses none, and a load of
/// another file with it gets homes of its own bytes. The files stay open, so no mapping reuses an address the GPU
/// path's expert cache knows from an earlier one.
fn arena_loads(g1: &Gguf, dir: &std::path::Path, open: impl Fn(&std::path::Path, bool) -> Gguf) {
    use rusting_strata::deepseek::mat::{STAGE_BYTES, arena_stats};
    use std::sync::atomic::Ordering::Relaxed;
    let (n1, _, _) = arena_stats();
    let from_arena = STAGE_BYTES[0].load(Relaxed);
    assert!(n1 > 0 && from_arena > 0, "the session with the arena: {n1} experts in it, {from_arena} bytes staged from it");
    let p2 = dir.join("tiny_nemochonk_2.gguf");
    build_seeded(&p2, 11);
    let run = |g: &Gguf| { let mut m = NemoModel::new(g).unwrap(); let n = arena_stats().0; (m.prefill(&toks(300, 5)), n) };
    // The other file without the arena, after a model that had one: none.
    let g2 = open(&p2, false);
    let (want, n) = run(&g2);
    assert_eq!(n, 0, "a load without the arena kept {n} experts in it");
    assert_eq!(STAGE_BYTES[0].load(Relaxed), from_arena, "a load without the arena staged experts from it");
    // The same file with the arena: homes of its bytes, the same logits.
    let g2a = open(&p2, true);
    let (got, n) = run(&g2a);
    assert!(n > 0, "the second load with the arena placed no expert in it");
    let (one, _) = run(g1);
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let diff = |a: &[f32]| a.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    eprintln!("second file: with the arena {:.4}, the first file {:.4} off its logits without (range {range:.3})", diff(&got), diff(&one));
    assert!(diff(&got) <= 0.002 * range && diff(&one) > 0.05 * range, "the second file's logits with the arena are not its own");
}
