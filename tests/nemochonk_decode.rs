//! NemoChonk's routed experts of a decode token on the card, on synthetic GGUFs built in memory with MXFP4 experts and BF16
//! dense matrices, chosen on the card, also for a token and its MTP draft together. The prompt path has its tests in
//! `nemochonk_forward.rs`.
//! The tests set process-wide environment variables: run them one at a time.
#[path = "common/nemo_lora.rs"]
mod nemo_lora;
use rusting_strata::gguf::Gguf;
use rusting_strata::nemochonk::forward::{Logits, NemoModel, answer_late, dev_chunks, routed};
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
const ID: usize = 128;
const TOP: usize = 2048;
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

/// A small model whose routed experts are MXFP4 (`nemo_experts_1_f8`'s weight type).
fn build_mxfp4(path: &std::path::Path) { build(path, 7, NE, NUSED, LAT, NFE, false) }

/// The same with an MTP head.
fn build_mtp(path: &std::path::Path) { build(path, 7, NE, NUSED, LAT, NFE, true) }

/// MXFP4 experts with the real NemoChonk shapes: latent 768, expert width 1024, 12 experts, 10 picks, with an MTP head or not. Only
/// these are stored by column.
fn build_wide(path: &std::path::Path, mtp: bool) { build(path, 7, 12, 10, 768, 1024, mtp) }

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

fn build(path: &std::path::Path, seed0: u64, ne: usize, nused: usize, lat: usize, nfe: usize, mtp: bool) {
    let (mut kv, mut n_kv) = (Vec::new(), 0u64);
    let mut key = |buf: &mut Vec<u8>, k: &str, ty: u32| { write_str(buf, &format!("nemochonk.{k}")); buf.extend_from_slice(&ty.to_le_bytes()); n_kv += 1; };
    let n_block = 4;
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
    for (k, v) in [("attention.layer_norm_rms_epsilon", 1e-5f32), ("attention.layer_norm_epsilon", 1e-6), ("expert_weights_scale", 2.5)] {
        key(&mut kv, k, 6);
        kv.extend_from_slice(&v.to_le_bytes());
    }
    for (k, v) in [("attention.head_count_kv", [0u32, 1, 0, 1]), ("feed_forward_length", [NF as u32, 0, 0, 0]),
                   ("expert_feed_forward_length", [0, nfe as u32, nfe as u32, nfe as u32])] {
        key(&mut kv, k, 9);
        kv.extend_from_slice(&(n_block as u32).to_le_bytes());
        kv.extend_from_slice(&(n_block as u64).to_le_bytes());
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
    // Block 4 is the MTP head: an attention layer and a MoE FFN without stream weights.
    for il in 0..n_block + mtp as usize {
        let head = il == n_block;
        let b = |n: &str| format!("blk.{il}.{n}");
        t(b("attn_norm.weight"), &[N], 0.1, 1.0);
        t(b("ffn_norm.weight"), &[N], 0.1, 1.0);
        if head {
            t(b("nextn.eh_proj.weight"), &[2 * N, N], w(2 * N), 0.0);
            for n in ["enorm", "hnorm", "shared_head_norm"] { t(b(&format!("nextn.{n}.weight")), &[N], 0.1, 1.0); }
        }
        for site in if head { &[][..] } else { &["attn", "ffn"][..] } {
            t(b(&format!("hc_{site}_read.weight")), &[3], 1.0, 0.0);
            t(b(&format!("hc_{site}_write.weight")), &[3], 1.0, 0.0);
            t(b(&format!("hc_{site}_mix.weight")), &[3, 3], 0.5, 0.3);
        }
        if head || il % 2 == 1 {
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
            if !head { t(b("hc_moe_read.weight"), &[3], 1.0, 0.0); }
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
        let (ty, raw): (u32, Vec<u8>) = if name.contains("_exps") {
            (39, mxfp4(vals))
        } else if dims.len() == 2 && dims[0] >= 64 {
            (30, vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect())
        } else {
            (0, vals.iter().flat_map(|v| v.to_le_bytes()).collect())
        };
        hdr.extend_from_slice(&ty.to_le_bytes());
        hdr.extend_from_slice(&(data.len() as u64).to_le_bytes());
        data.extend_from_slice(&raw);
    }
    hdr.resize(hdr.len().next_multiple_of(32), 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

/// The tests set process-wide environment variables and size the expert cache by the card's free memory: one at a time, those
/// that only start child processes included.
static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The backend under test: `NEMO_TEST_BACKEND=hip`, else Vulkan.
fn bk() -> &'static str { if std::env::var("NEMO_TEST_BACKEND").as_deref() == Ok("hip") { "hip" } else { "vulkan" } }

/// Whether its first device chooses experts on the card; says why a test skips itself where not.
fn route_ok() -> bool {
    // HIP's chunks for several matrices would leave the experts little of the small budgets here.
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    if bk() == "hip" { unsafe { std::env::set_var("STRATA_DS_ARENA", "0") } }
    match rusting_strata::backend::open(Some(bk()), 0) {
        Err(e) => { eprintln!("SKIP: no {} device: {e:#}", bk()); false }
        Ok(g) if !g.nemo_dev_route_ok() => { eprintln!("SKIP: this device does not choose experts on the card"); false }
        Ok(_) => true,
    }
}

/// Whether the load stores the down experts by column in fast mode: only where a prompt can read them so.
fn columns_ok() -> bool { rusting_strata::backend::open(Some(bk()), 0).is_ok_and(|g| g.moe_f8_cols_ok()) }

/// Whether the experts of a token run on the same kernels whoever chooses them.
fn tiles_round_alike() -> bool {
    rusting_strata::backend::open(Some(bk()), 0).is_ok_and(|g| g.moe_f8_ok())
}

/// Runs test `name` of this binary in a child process with `var` = `mode`: the budget of the expert cache is fixed when the GPU
/// path opens. It must print `said`, or skip itself.
fn child(name: &str, var: &str, mode: &str, said: &str) {
    let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", name, "--nocapture"]).env(var, mode)
        // Left behind by the tests before this one, in whatever order they ran.
        .env_remove("STRATA_NEMO_NOADMIT").env_remove("STRATA_NEMO_MTP_MIN_P").output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    eprintln!("{err}");
    assert!(out.status.success() && (err.contains(said) || err.contains("SKIP")), "the run in the child process ({mode}) failed: {}", String::from_utf8_lossy(&out.stdout));
}

/// The bytes of a file's dense matrices and of its experts.
fn sizes(g: &Gguf) -> (usize, usize) {
    g.tensors.values().fold((0, 0), |(plain, exps), t| {
        let n = g.bytes(t).len();
        if t.name.contains("_exps") { (plain, exps + n) } else if t.dims.len() == 2 && t.name != "token_embd.weight" { (plain + n, exps) } else { (plain, exps) }
    })
}

/// The block of the MTP head, the last one of a file that has it.
fn mtp_layer(g: &Gguf) -> usize { g.tensors.keys().filter_map(|n| n.strip_prefix("blk.")?.split('.').next()?.parse().ok()).max().unwrap() }

fn toks(n: usize, seed: usize) -> Vec<u32> { (0..n).map(|i| ((i * 37 + seed * 11 + i / 7) % VOCAB) as u32).collect() }

/// The MXFP4 decode experts chosen on the card against the same token with the host's choice through
/// `moe_f8` tiles: the logits must agree.
#[test]
fn mxfp4_experts_match_tiles() {
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if !route_ok() { return; }
    // SAFETY: this binary's tests take ENV_LOCK; set before the GPU path opens.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk());
        std::env::set_var("STRATA_NEMO_FAST", "1");
        std::env::set_var("STRATA_NEMO_NOADMIT", "1");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_mx_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_mxfp4.gguf");
    build_mxfp4(&path);
    let g = Gguf::open(&path).unwrap();
    let inner = std::env::var_os("NEMO_TEST_MIXED").is_some();
    if inner {
        // A tight expert budget (half the experts' bytes): some picks are resident, the others go through the mailbox
        // to the CPU worker, and the admission between tokens swaps slots and patches the tables.
        let (plain, exps) = sizes(&g);
        eprintln!("tiny MXFP4: plain 2D {plain} bytes, experts {exps} bytes, budget {}", plain + exps / 2);
        // SAFETY: before the GPU path opens.
        unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9)) };
    }
    let mut m = NemoModel::new(&g).unwrap();
    let steps = |m: &mut NemoModel, dev: bool| {
        // In the child: budget and device set before the first model; the parent's model ran with the plain budget.
        unsafe {
            if dev { std::env::remove_var("STRATA_NEMO_NOADMIT"); } else { std::env::set_var("STRATA_NEMO_NOADMIT", "1"); }
        }
        m.hold_route(!dev);
        m.reset();
        m.prefill(&toks(2300, 5)).unwrap();
        [m.step(11).unwrap(), m.step(12).unwrap(), m.step(13).unwrap(), m.step(14).unwrap()]
    };
    if !inner {
        let step = |m: &mut NemoModel, dev: bool| {
            m.hold_route(!dev);
            m.reset();
            m.prefill(&toks(2300, 5)).unwrap();
            m.step(11).unwrap()
        };
        let tiles = step(&mut m, false);
        let range = tiles.iter().cloned().fold(f32::MIN, f32::max) - tiles.iter().cloned().fold(f32::MAX, f32::min);
        let before = routed().layers;
        let dev = step(&mut m, true);
        let layers = routed().layers - before;
        assert!(layers > 0, "the device-route layers did not run");
        let diff = dev.iter().zip(&tiles).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("MXFP4 decode experts: device route against tiles max diff {diff:.8} of a logit range {range:.3} ({layers} layers)");
        // Without 8-bit float matrices the host's choice runs on kernels that round otherwise than the route's.
        let near = if tiles_round_alike() { 0.002 } else { 0.01 };
        assert!(diff <= near * range, "device route and tile paths differ by {diff} (range {range})");
        // The mixed case in a child process (the budget is fixed when the GPU path opens).
        child("mxfp4_experts_match_tiles", "NEMO_TEST_MIXED", "1", "mixed");
    } else {
        let tiles = steps(&mut m, false);
        let before = routed();
        let dev = steps(&mut m, true);
        let after = routed();
        let (layers, cpu, all) = (after.layers - before.layers, after.on_cpu - before.on_cpu, after.picks - before.picks);
        eprintln!("MXFP4 decode experts: mixed device route: {layers} layers, {cpu} of {all} picks on the CPU");
        assert!(layers > 0 && all > 0, "the device route did not run");
        assert!(cpu > 0 && cpu < all, "the mixed run had {cpu} of {all} picks on the CPU");
        for (i, (a, b)) in dev.iter().zip(&tiles).enumerate() {
            let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
            let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
            eprintln!("MXFP4 decode experts: mixed device route token {i}: max diff {diff:.8} of {range:.3}");
            assert!(diff <= if tiles_round_alike() { 0.002 } else { 0.01 } * range, "mixed device route and tiles differ on token {i} by {diff} (range {range})");
        }
        unsafe { std::env::set_var("STRATA_NEMO_NOADMIT", "1"); }
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The device route with the real NemoChonk expert shapes (latent 768, expert width 1024, 12 experts, 10 picks) on the
/// small MXFP4 model, in a child process (its own expert budget): a mixed residency with the CPU worker and the
/// admission between tokens, against the `moe_f8` tile path.
#[test]
fn mxfp4_devroute_wide_shapes() {
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("NEMO_TEST_WIDE").is_none() {
        for mode in ["all", "tight", "columns", "pinned"] {
            if mode == "pinned" && bk() != "hip" { continue; }
            if mode == "columns" && !columns_ok() { eprintln!("SKIP: {} reads no experts by column", bk()); continue; }
            child("mxfp4_devroute_wide_shapes", "NEMO_TEST_WIDE", mode, "wide shapes");
        }
        return;
    }
    if !route_ok() { return; }
    let mode = std::env::var("NEMO_TEST_WIDE").unwrap();
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe {
        std::env::set_var("STRATA_DS_GPU", "1");
        std::env::set_var("STRATA_DS_BACKEND", bk());
        std::env::set_var("STRATA_NEMO_FAST", "1");
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_wide_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_wide.gguf");
    build_wide(&path, false);
    let tight = mode != "all";
    // The tight runs use the host-visible arena (`--arena`), so the decode admission copies experts from their arena
    // homes (`dtod`) instead of through the staging ring. `pinned` (HIP): from the registered pages of the file, the down experts by
    // column in memory of their own.
    // SAFETY: as above.
    if mode == "pinned" { unsafe { std::env::set_var("STRATA_MLOCK_EXPERTS", "1") } }
    let g = if tight && mode != "pinned" {
        Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap()
    } else { Gguf::open(&path).unwrap() };
    let (plain, exps) = sizes(&g);
    // SAFETY: before the GPU path opens.
    if tight { unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9)) } }
    // In fast mode the load stores the down experts in the arena by column.
    // SAFETY: as above.
    if mode == "tight" { unsafe { std::env::remove_var("STRATA_NEMO_FAST") } }
    let mut m = NemoModel::new(&g).unwrap();
    unsafe { std::env::set_var("STRATA_NEMO_FAST", "1") };
    if tight {
        let n = m.arena_tensors();
        eprintln!("wide shapes: arena holds {n} expert matrices");
        assert!(n > 0, "the arena holds no expert matrices");
    }
    let run = |m: &mut NemoModel, dev: bool| {
        unsafe {
            if dev { std::env::remove_var("STRATA_NEMO_NOADMIT"); } else { std::env::set_var("STRATA_NEMO_NOADMIT", "1"); }
        }
        m.hold_route(!dev);
        m.reset();
        m.prefill(&toks(2300, 5)).unwrap();
        // Enough tokens that admissions evict experts of other layers (slots are shared across layers by shape) and
        // pick them again: a table entry left pointing at a new owner would show up here.
        (11..23u32).map(|t| m.step(t).unwrap()).collect::<Vec<_>>()
    };
    let tiles = run(&mut m, false);
    let before = routed();
    let dev = run(&mut m, true);
    let after = routed();
    let (layers, cpu, all) = (after.layers - before.layers, after.on_cpu - before.on_cpu, after.picks - before.picks);
    eprintln!("wide shapes ({}): plain 2D {plain} bytes, experts {exps} bytes; {layers} layers, {cpu} of {all} picks on the CPU",
        if tight { mode.as_str() } else { "all resident" });
    assert!(layers > 0 && all > 0, "wide shapes: {layers} layers, {cpu} of {all} picks on the CPU");
    if tight { assert!(cpu > 0 && cpu < all, "wide shapes: {layers} layers, {cpu} of {all} picks on the CPU"); }
    let by_col = rusting_strata::deepseek::mat::BY_COL.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    eprintln!("wide shapes ({mode}): runs by column {by_col:?}");
    assert_eq!(by_col[1] > 0 && by_col[2] > 0, matches!(mode.as_str(), "columns" | "pinned") && columns_ok() && cfg!(all(target_arch = "x86_64", target_feature = "avx2")));
    // An expert of the CPU worker rounds differently from the tiles, which moves these logits by up to 0.6 % at this prompt.
    for (i, (a, b)) in dev.iter().zip(&tiles).enumerate() {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        let diff = a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("wide shapes token {i}: max diff {diff:.8} of {range:.3}");
        assert!(diff <= 0.01 * range, "wide shapes token {i}: the device route and tiles differ by {diff} (range {range})");
    }
    unsafe { std::env::set_var("STRATA_NEMO_NOADMIT", "1"); }
    let _ = std::fs::remove_dir_all(&dir);
}

/// The few tokens of a follow-up question, and a token and its draft where the pair is not on the route: with the down experts
/// stored by column those in VRAM run on the card, as by row, and with the same logits.
#[test]
fn a_few_tokens_run_the_experts_by_column_on_the_card() {
    const NAME: &str = "a_few_tokens_run_the_experts_by_column_on_the_card";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("NEMO_TEST_FEW").is_none() { return child(NAME, "NEMO_TEST_FEW", "1", "a few tokens"); }
    if !route_ok() { return; }
    if !columns_ok() { return eprintln!("SKIP: {} reads no experts by column", bk()); }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe { for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", bk()), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_MTP_MIN_P", "0"), ("STRATA_FIXED_EXPERTS", "1")] { std::env::set_var(k, v); } }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_few_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_few.gguf");
    build_wide(&path, true);
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let by_col = || rusting_strata::deepseek::mat::BY_COL.each_ref().map(|c| c.load(std::sync::atomic::Ordering::Relaxed));
    let run = |columns: bool| {
        rusting_strata::deepseek::mat::dev_free();
        // In fast mode the load stores the down experts in the arena by column.
        // SAFETY: as above.
        if !columns { unsafe { std::env::remove_var("STRATA_NEMO_FAST") } }
        let mut m = NemoModel::new(&g).unwrap();
        unsafe { std::env::set_var("STRATA_NEMO_FAST", "1") };
        m.attach_mtp(&g).unwrap();
        // The pair goes its other way with the route off from here on.
        m.hold_route(true);
        m.prefill(&toks(300, 5)).unwrap();
        let before = by_col();
        let mut out: Vec<Vec<f32>> = [2, 5, 30, 47].iter().map(|&n| m.prefill(&toks(n, n)).unwrap()).collect();
        m.draft(9);
        let (a, b) = m.verify(9, 16).unwrap();
        m.accept();
        out.extend([a, b]);
        let after = by_col();
        (out, std::array::from_fn::<u64, 4, _>(|i| after[i] - before[i]))
    };
    let ((want, rows), (got, cols)) = (run(false), run(true));
    let far: Vec<f32> = got.iter().zip(&want).map(|(a, b)| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range
    }).collect();
    eprintln!("a few tokens: runs by column {cols:?}, by row {rows:?}; the logits differ by {far:.5?} of the range");
    assert_eq!(rows, [0; 4]);
    if cfg!(all(target_arch = "x86_64", target_feature = "avx2")) {
        // Three MoE layers a call, all experts in VRAM: no expert of the trunk on the CPU.
        assert!(cols[0] >= 15 && cols[3] == 0, "{cols:?}");
    }
    assert!(far.iter().all(|&d| d <= 0.01), "{far:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Pairs of a token and its MTP draft with their experts chosen on the card, between single tokens, in one conversation
/// before, across and past the indexer's top-k: accepted and rejected drafts, replies that end with one pending, a checkpoint
/// restored. Fed as pairs, the logits and the drafts must be those of the same tokens one at a time on that route (`checkpoint`
/// and `restore` for a rejected draft), bit for bit where no expert runs on the CPU (which experts do depends on the steps so far, and the
/// CPU rounds differently): K/V rows and the recurrent states after the first token are right. Then against the
/// host's choice (`hold_route`), whose kernels round differently: a router's near tie may flip a row here and there. With all
/// experts in VRAM, and with half of them and slots changing hands. In child processes: the budget is fixed when the GPU path
/// opens.
#[test]
fn devroute_draft_pairs_match_single_tokens() {
    const NAME: &str = "devroute_draft_pairs_match_single_tokens";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(mode) = std::env::var("NEMO_TEST_PAIRS") else {
        for mode in ["all", "wide", "tight", "columns"] {
            if mode == "columns" && !columns_ok() { eprintln!("SKIP: {} reads no experts by column", bk()); continue; }
            child(NAME, "NEMO_TEST_PAIRS", mode, "pairs off the route");
        }
        return;
    };
    if !route_ok() { return; }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe { for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", bk()), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_MTP_MIN_P", "0")] { std::env::set_var(k, v); } }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_pairs_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_pairs.gguf");
    if matches!(&mode[..], "wide" | "columns") { build_wide(&path, true) } else { build_mtp(&path) }
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let (plain, exps) = sizes(&g);
    let tight = matches!(&mode[..], "tight" | "columns");
    // SAFETY: before the GPU path opens.
    if tight { unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9)) } }
    let mut m = NemoModel::new(&g).unwrap();
    m.attach_mtp(&g).unwrap();
    let run = |m: &mut NemoModel, route: bool, pairs: bool| {
        m.hold_route(!route);
        let (mut out, mut drafts, from) = (vec![], vec![], routed());
        for (len, seed) in [(300, 5), (2030, 3)] {
            m.reset();
            out.push(m.prefill(&toks(len, seed)).unwrap());
            let at = m.checkpoint();
            for round in 0..2 {
                for (i, &t) in toks(36, seed + 1 + round).iter().enumerate() {
                    if i % 6 < 3 { out.push(m.step(t).unwrap()); continue; }
                    let (d, then) = ((t + 7) % VOCAB as u32, (t + 11) % VOCAB as u32);
                    drafts.push(m.draft(t).unwrap());
                    if pairs {
                        let (a, b) = m.verify(t, d).unwrap();
                        out.extend([a, b]);
                        match i % 6 {
                            3 => m.accept(),
                            4 => out.push(m.rollback(Some(then)).unwrap()),
                            _ => { m.rollback(None).unwrap(); }
                        }
                    } else {
                        out.push(m.step(t).unwrap());
                        let after = m.checkpoint();
                        out.push(m.step(d).unwrap());
                        if i % 6 > 3 { m.restore(&after); }
                        if i % 6 == 4 { out.push(m.step(then).unwrap()); }
                    }
                }
                if round == 0 { m.restore(&at); }
            }
        }
        let to = routed();
        (out, drafts, to.layers - from.layers, to.on_cpu - from.on_cpu, to.picks - from.picks)
    };
    let far = |got: &[Vec<f32>], want: &[Vec<f32>]| -> Vec<f32> {
        got.iter().zip(want).map(|(a, b)| {
            let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
            a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range
        }).collect()
    };
    let (before, cpu0) = (routed().head_drafts, routed().head_on_cpu);
    let (got, drafts, layers, cpu, all) = run(&mut m, true, true);
    // The head's experts come to the card as the trunk's do.
    let (n, head) = (routed().head_drafts - before, routed().head_on_cpu - cpu0);
    let k = if matches!(&mode[..], "wide" | "columns") { 10 } else { NUSED as u64 };
    eprintln!("{mode}: {head} of the head's {} picks on the CPU", n * k);
    // With half the room: a layer admits from four missed experts on, more than a token of the small shapes takes, and in these short replies the
    // head is asked too seldom.
    let most = if tight { n * k } else { k * 6 };
    assert!(head <= most, "{mode}: {head} of the head's {} picks on the CPU", n * k);
    // The first draft after a prompt that borrowed the expert cache takes the other way.
    assert!((routed().head_drafts - before) as usize + 6 >= drafts.len(), "{} of {} drafts on the card", routed().head_drafts - before, drafts.len());
    // Three layers a step: per block of six tokens three alone, three pairs and the token after a rejected draft.
    assert_eq!(layers, 3 * 2 * 2 * 6 * 7, "a step left the route");
    assert_eq!(cpu > 0, tight, "{cpu} of {all} picks on the CPU");
    for (what, route, pairs) in [("single tokens on the route", true, false), ("pairs off the route", false, true)] {
        let (want, drafted, ..) = run(&mut m, route, pairs);
        assert_eq!(got.len(), want.len());
        let far = far(&got, &want);
        let mut sorted = far.clone();
        sorted.sort_by(f32::total_cmp);
        let flipped: Vec<_> = far.iter().enumerate().filter(|x| *x.1 > 0.01).collect();
        eprintln!("{mode}: {cpu} of {all} picks on the CPU; against {what}: {} rows, median {:.5} of the range apart, over 0.01: {flipped:?}", far.len(), sorted[far.len() / 2]);
        // Off the route the experts run on kernels that round otherwise, further apart without 8-bit float matrices.
        assert!(sorted[far.len() / 2] <= if tiles_round_alike() { 0.005 } else { 0.01 } && flipped.len() <= if route && !tight { 0 } else { far.len() / 50 }, "{mode}: the pairs differ from {what}");
        let same = drafts.iter().zip(&drafted).filter(|(a, b)| a == b).count();
        if route && !tight {
            let other: Vec<_> = got.iter().zip(&want).enumerate().filter(|(_, (a, b))| a.iter().zip(*b).any(|(a, b)| a.to_bits() != b.to_bits())).map(|x| x.0).collect();
            assert!(other.is_empty() && same == drafts.len(), "{mode}: rows {other:?} of {} and {} of {} drafts are not those of {what}", got.len(), drafts.len() - same, drafts.len());
        }
        // The head's two best tokens are now and then as close as its rounding, more often where many experts change between the card and
        // the CPU, which round differently.
        assert!(same + if cpu > all / 10 { 8 } else { 3 } >= drafts.len(), "{mode}: {same} of {} drafts as with {what}", drafts.len());
    }
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}

/// With room for half the experts, many more than a token takes: in a long reply that asks the head in every step its experts earn slots against the
/// trunk's, and the next prompt, which says nothing about them, does not take them away. In a child process, as above.
#[test]
fn the_heads_experts_earn_slots_and_keep_them() {
    const NAME: &str = "the_heads_experts_earn_slots_and_keep_them";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("NEMO_TEST_SLOTS").is_none() { return child(NAME, "NEMO_TEST_SLOTS", "1", "after the next prompt"); }
    if !route_ok() { return; }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe { for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_MTP_MIN_P", "0")] { std::env::set_var(k, v); } }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_slots_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_slots.gguf");
    build(&path, 7, 40, 10, 768, 1024, true);
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let (plain, exps) = sizes(&g);
    // SAFETY: as above.
    unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9)) };
    let mut m = NemoModel::new(&g).unwrap();
    m.attach_mtp(&g).unwrap();
    // The share of the head's picks the CPU runs over `n` steps.
    let left = |m: &mut NemoModel, n: usize| {
        let from = (routed().head_drafts, routed().head_on_cpu);
        for t in toks(n, 2) { m.draft(t).unwrap(); m.step(t).unwrap(); }
        (routed().head_on_cpu - from.1) as f64 / ((routed().head_drafts - from.0) * 10) as f64
    };
    m.prefill(&toks(300, 9)).unwrap();
    left(&mut m, 240);
    let then = left(&mut m, 40);
    m.reset();
    m.prefill(&toks(2300, 11)).unwrap();
    let after = left(&mut m, 20);
    eprintln!("{then:.2} of the head's picks on the CPU after 240 tokens, {after:.2} after the next prompt");
    assert!(then < 0.6 && after < 0.6, "{then} and {after}");
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A token with one to three drafts in one step against the same tokens one at a time, bit for bit: every number of drafts that hold, replies that end with
/// some pending, before, across and past the indexer's top-k. A chain of the head's guesses starts with its guess for one draft and leaves the head as it
/// was. With all experts in VRAM; with half of them, where a prompt borrows the cache and the host makes the guess after it, only as closely as
/// the CPU's experts allow. In child processes, as above.
#[test]
fn several_drafts_match_single_tokens() {
    const NAME: &str = "several_drafts_match_single_tokens";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(mode) = std::env::var("NEMO_TEST_DRAFTS") else {
        for mode in ["small", "wide", "tight"] { child(NAME, "NEMO_TEST_DRAFTS", mode, "rows equal"); }
        return;
    };
    if !route_ok() { return; }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe { for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_MTP_MIN_P", "0")] { std::env::set_var(k, v); } }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_drafts_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_drafts.gguf");
    if mode == "wide" { build_wide(&path, true) } else { build_mtp(&path) }
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let ((plain, exps), tight) = (sizes(&g), mode == "tight");
    // SAFETY: before the GPU path opens.
    if tight { unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9)) } }
    let mut m = NemoModel::new(&g).unwrap();
    m.attach_mtp(&g).unwrap();
    m.reset();
    m.prefill(&toks(300, 5)).unwrap();
    m.step(3).unwrap();
    if m.most_drafts() < 3 { return eprintln!("SKIP: this device takes {} drafts a step", m.most_drafts()); }
    let mut run = |together: bool| {
        let (mut out, mut drafts, mut short) = (vec![], vec![], 0);
        for (len, seed) in [(300, 5), (2030, 3), (2300, 4)] {
            m.reset();
            out.push(m.prefill(&toks(len, seed)).unwrap());
            for (i, &t) in toks(30, seed + 1).iter().enumerate() {
                // Three first: after a prompt that borrowed the expert cache the host makes the first guess, and no chain goes on from it.
                // Steps without a draft leave the head rows to catch up on.
                if i % 7 == 6 { for t in 5..7 { out.push(m.step(t).unwrap()); } }
                let k = (3 - i % 3).min(m.most_drafts());
                if k == 0 { out.push(m.step(t).unwrap()); continue; }
                let hold = i / 3 % (k + 1);
                let ds: Vec<u32> = (0..k as u32).map(|j| (t + 7 + 5 * j) % VOCAB as u32).collect();
                drafts.push(if together { let c = m.draft_chain(t, |ps| ps.len() < k); assert!(c.len() == k || i == 0 && !c.is_empty(), "{} guesses of {k}", c.len()); short += (c.len() < k) as usize; c[0].0 } else { m.draft(t).unwrap() });
                if together {
                    let rows = m.verify_all(t, &ds, None, &mut || ()).unwrap();
                    out.extend(rows.into_iter().take(1 + hold).map(|l| match l { Logits::Row(l) => l, Logits::Best(..) => panic!("a whole row was asked for") }));
                    for _ in 0..hold { m.accept(); }
                    if hold < k { let then = i % 2 == 0; let l = m.rollback(then.then_some(1)).unwrap(); if then { out.push(l); } }
                } else {
                    for &t in [&[t][..], &ds[..hold]].concat().iter() { out.push(m.step(t).unwrap()); }
                    if hold < k && i % 2 == 0 { out.push(m.step(1).unwrap()); }
                }
            }
        }
        (out, drafts, short)
    };
    let (got, chained, short) = run(true);
    let (want, single, _) = run(false);
    assert_eq!((got.len(), chained.len()), (want.len(), single.len()));
    if tight {
        assert!(short > 0, "the card made the guess after every prompt");
        let far = got.iter().zip(&want).filter(|(a, b)| {
            let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
            a.iter().zip(*b).any(|(x, y)| (x - y).abs() > 0.02 * range)
        }).count();
        assert!(far <= got.len() / 50, "{far} of {} rows are not those of single tokens", got.len());
        return eprintln!("{mode}: {} rows equal or close, {short} chains cut short after a prompt", got.len());
    }
    let other: Vec<_> = got.iter().zip(&want).enumerate().filter(|(_, (a, b))| a.iter().zip(*b).any(|(a, b)| a.to_bits() != b.to_bits())).map(|x| x.0).collect();
    assert!(other.is_empty(), "{mode}: rows {other:?} of {} are not those of single tokens", got.len());
    assert_eq!(chained, single, "{mode}: the first guess of a chain");
    eprintln!("{mode}: {} rows equal", got.len());
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A reply with an MTP head whose guesses do not hold: the steps ask it for a while and then go without, and those begin before their token is known. The
/// best logits of every step against the same tokens fed one by one without drafts, bit for bit, past the indexer's top-k too.
#[test]
fn steps_without_a_draft_begin_ahead_beside_a_head() {
    const NAME: &str = "steps_without_a_draft_begin_ahead_beside_a_head";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("NEMO_TEST_PLAIN").is_none() { return child(NAME, "NEMO_TEST_PLAIN", "1", "steps equal"); }
    if !route_ok() { return; }
    let can = {
        use rusting_strata::backend::Backend;
        rusting_strata::vulkan::Vk::new(0).unwrap().nemo_ahead_ok()
    };
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe { for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_NEMO_FAST", "1")] { std::env::set_var(k, v); } }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_plain_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_plain.gguf");
    build_mtp(&path);
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let mut m = NemoModel::new(&g).unwrap();
    m.attach_mtp(&g).unwrap();
    let (mut asked, from) = (0, routed());
    for (len, seed) in [(300, 5), (1990, 3), (2300, 4)] {
        let seq = toks(260, seed + 1);
        m.reset();
        m.prefill(&toks(len, seed)).unwrap();
        let mut got = vec![];
        for (i, &t) in seq.iter().enumerate() {
            // What the host does beside a step, with drafts or without, runs once and leaves it alone.
            let mut ran = 0;
            let (l, drafts) = m.step_drafts(t, seq.len() - i, Some(0.0), &mut || { ran += 1; if i % 16 == 1 { std::thread::sleep(std::time::Duration::from_millis(3)); } }).unwrap();
            assert_eq!(ran, 1, "prompt of {len}, step {i}");
            got.push(match l { Logits::Best(b, _) => b[0], Logits::Row(r) => { let i = (0..r.len()).rev().max_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap(); (i as u32, r[i]) } });
            if !drafts.is_empty() { asked += 1; m.draft_failed(); m.rollback(None).unwrap(); }
        }
        m.ahead_end();
        m.reset();
        m.prefill(&toks(len, seed)).unwrap();
        for (i, (&t, g)) in seq.iter().zip(&got).enumerate() {
            let r = m.step(t).unwrap();
            assert!(r[g.0 as usize].to_bits() == g.1.to_bits() && r.iter().all(|x| *x <= g.1), "prompt of {len}, step {i}: {g:?}");
        }
    }
    let ahead = routed().ahead - from.ahead;
    eprintln!("780 steps equal, {asked} with a draft, {ahead} begun ahead");
    if can { assert!(ahead > 200, "{ahead} steps began ahead of their token"); } else { eprintln!("this device does not begin a step before its token"); }
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A prompt chunk on the card right after steps without a draft, whose trunk rows still wait there for the MTP head: the logits and the
/// head's next guess are those of the same conversation with the rows on the host before the chunk.
#[test]
fn a_prompt_after_steps_takes_the_rows_waiting_for_the_head() {
    const NAME: &str = "a_prompt_after_steps_takes_the_rows_waiting_for_the_head";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("NEMO_TEST_WAITING").is_none() { return child(NAME, "NEMO_TEST_WAITING", "1", "prompts equal"); }
    if !route_ok() { return; }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe {
        for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_NOADMIT", "1"), ("STRATA_NEMO_MTP_MIN_P", "0")] {
            std::env::set_var(k, v);
        }
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_waiting_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_waiting.gguf");
    build_mtp(&path);
    let g = Gguf::open(&path).unwrap();
    let mut m = NemoModel::new(&g).unwrap();
    m.attach_mtp(&g).unwrap();
    let mut n = 0;
    for len in [300, 1500, 2300] {
        for steps in [1usize, 7, 60] {
            let mut run = |down: bool| {
                m.reset();
                m.prefill(&toks(len, 5)).unwrap();
                for &t in &toks(steps, 3) { m.step(t).unwrap(); }
                if down { let c = m.checkpoint(); m.restore(&c); }
                // The case itself: the rows wait on the card, and the prompt runs there.
                assert_eq!(m.head_rows_waiting(), if down { 0 } else { steps }, "{len} tokens, {steps} steps: rows waiting on the card");
                let chunks = dev_chunks();
                let l = m.prefill(&toks(64, 9)).unwrap();
                assert_eq!(dev_chunks() - chunks, 1, "{len} tokens, {steps} steps: chunks on the card");
                (l, m.draft(11))
            };
            let (got, want) = (run(false), run(true));
            assert!(got.0.iter().zip(&want.0).all(|(a, b)| a.to_bits() == b.to_bits()), "{len} tokens, {steps} steps: the logits differ");
            assert_eq!(got.1, want.1, "{len} tokens, {steps} steps: the head's guess");
            n += 1;
        }
    }
    eprintln!("{n} prompts equal");
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A card without room for a pair on the route: `verify` fails and leaves the model and its head as before the draft, which
/// ran on the card; the token goes in alone, and what follows is what a model that always had the room gives. In a child
/// process, as the tests above.
#[test]
fn no_room_for_a_draft_on_the_route_leaves_the_model_and_its_head() {
    const NAME: &str = "no_room_for_a_draft_on_the_route_leaves_the_model_and_its_head";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(mode) = std::env::var("NEMO_TEST_FULL") else {
        for mode in ["rows", "columns"] { child(NAME, "NEMO_TEST_FULL", mode, "fed again"); }
        return;
    };
    if !route_ok() { return; }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe {
        for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", bk()), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_CHUNK", "2100"),
                       ("STRATA_NEMO_MTP_MIN_P", "0"), ("STRATA_NEMO_NOADMIT", "1")] { std::env::set_var(k, v); }
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_route_full_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_full.gguf");
    if mode == "columns" { build_wide(&path, true) } else { build_mtp(&path) }
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: mode == "columns", ..Default::default() }).unwrap();
    let full = |on: bool| rusting_strata::deepseek::mat::dev_set_margin(&[(on as usize) << 40]);
    // The memory under the rows carries 16384 tokens.
    let fed = || {
        let mut m = NemoModel::new(&g).unwrap();
        m.attach_mtp(&g).unwrap();
        m.prefill(&toks(16380, 1)).unwrap();
        m.draft(5).unwrap();
        m.verify(5, 16).unwrap();
        m.accept();
        m.step(27).unwrap();
        m
    };
    let mut r = fed();
    let first = r.draft(38);
    r.step(38).unwrap();
    let second = r.draft(49);
    let want = r.step(49).unwrap();
    let after = r.draft(60);
    drop(r);
    let mut m = fed();
    full(true);
    let before = routed();
    assert_eq!(m.draft(38), first);
    assert!(m.verify(38, 49).unwrap_err().to_string().contains("no room"));
    assert_eq!(m.toks.len(), 16383);
    assert_eq!(m.draft(38), first, "the head after a pair without room");
    m.step(38).unwrap();
    assert_eq!(m.draft(49), second);
    assert!(m.step(49).is_err());
    assert_eq!(m.toks.len(), 16384);
    full(false);
    assert_eq!(m.draft(49), second, "the head after a token without room");
    let got = m.step(49).unwrap();
    let range = want.iter().cloned().fold(f32::MIN, f32::max) - want.iter().cloned().fold(f32::MAX, f32::min);
    let d = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / range;
    eprintln!("the token fed again: {d:.6} of the range apart, {} drafts on the card", routed().head_drafts - before.head_drafts);
    assert!(d <= 0.01);
    assert!(routed().layers > before.layers && routed().head_drafts >= before.head_drafts + 2);
    assert_eq!(m.draft(60), after);
    drop(m);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A CPU worker that takes longer than the card waits (`answer_late`), as with experts read from a cold drive: the
/// combine gives up, nothing after it runs, and the step goes on from it with the answer. Single tokens, pairs with a draft
/// taken, one taken back, across and past the indexer's top-k. With the experts where they are the logits and drafts are to the
/// bit those of a worker in time; with slots changing hands an expert may run on the other side, which rounds differently.
#[test]
fn a_slow_cpu_worker_delays_a_step_and_changes_nothing() {
    const NAME: &str = "a_slow_cpu_worker_delays_a_step_and_changes_nothing";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(mode) = std::env::var("NEMO_TEST_SLOW") else {
        // Side by side: most of each is the wait for the late answers.
        std::thread::scope(|s| for mode in ["fixed", "moving", "columns", "lora"] { s.spawn(move || child(NAME, "NEMO_TEST_SLOW", mode, "a slow worker")); });
        return;
    };
    if !route_ok() { return; }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe { for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", bk()), ("STRATA_NEMO_FAST", "1"), ("STRATA_NEMO_MTP_MIN_P", "0")] { std::env::set_var(k, v); } }
    // Without it a short prompt runs some experts on the CPU or on the card, as measured times say.
    let fixed = mode == "fixed" || mode == "lora";
    if fixed { unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") } }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_slow_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_slow.gguf");
    if mode == "columns" { build_wide(&path, true) } else { build_mtp(&path) }
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let (plain, exps) = sizes(&g);
    // SAFETY: before the GPU path opens.
    unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9)) };
    // With adapters on what a layer runs around its combine: their steps may not be among what is skipped when that gives up.
    if mode == "lora" {
        let names: Vec<String> = g.tensors.keys().filter(|n| ["ffn_up_shexp.", "ffn_down_shexp.", "ffn_latent_up.", "ffn_gate_inp.", "attn_q."].iter().any(|s| n.contains(s)) && n.ends_with(".weight") && !n.contains("indexer") && !n.starts_with(&format!("blk.{}.", mtp_layer(&g)))).cloned().collect();
        let file = dir.join("slow.lora");
        nemo_lora::write_lora(&file, &g, &names, 3, 0.5, 5);
        rusting_strata::nemochonk::lora::set_loras(vec![(file.to_str().unwrap().into(), 1.0)]);
    }
    let resumed = || routed().resumed;
    // `late`: after the first prompt an answer comes late in one of the single tokens and in one of those after a rejected draft, after the
    // second in one of the tokens with a draft. Not every step asks the worker: the first of its kind that does.
    let run = |late: bool| {
        // The expert cache knows an expert by its address in host memory, which the arena of the next model has again.
        rusting_strata::deepseek::mat::dev_free();
        let mut m = NemoModel::new(&g).unwrap();
        m.attach_mtp(&g).unwrap();
        let (mut out, mut drafts, mut hits) = (vec![], vec![], [[0u64; 3]; 2]);
        for (p, (len, seed)) in [(300, 5), (2040, 3)].into_iter().enumerate() {
            m.reset();
            m.prefill(&toks(len, seed)).unwrap();
            let hits = &mut hits[p];
            let mut held = |kind: usize, m: &mut NemoModel, step: &mut dyn FnMut(&mut NemoModel)| {
                let from = resumed();
                answer_late((late && hits[kind] == 0 && (kind == 0) == (p == 1)) as u32);
                step(m);
                answer_late(0);
                hits[kind] += resumed() - from;
            };
            for (i, &t) in toks(24, seed + 1).iter().enumerate() {
                if i % 3 == 0 { held(1, &mut m, &mut |m| out.push(m.step(t).unwrap())); continue; }
                drafts.push(m.draft(t));
                held(0, &mut m, &mut |m| { let (a, b) = m.verify(t, (t + 7) % VOCAB as u32).unwrap(); out.extend([a, b]); });
                if i % 3 == 1 { m.accept(); continue; }
                held(2, &mut m, &mut |m| out.push(m.rollback(Some((t + 11) % VOCAB as u32)).unwrap()));
            }
        }
        (out, drafts, hits)
    };
    let (want, drafted, none) = run(false);
    assert_eq!(none, [[0; 3]; 2], "a worker in time was waited for");
    let (got, drafts, hits) = run(true);
    let far = got.iter().zip(&want).map(|(a, b)| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range
    });
    let over = far.clone().filter(|&d| d > 0.01).count();
    eprintln!("a slow worker ({mode}): steps that went on after waiting, with a draft, alone and after a rejected draft: {hits:?}; {} rows, at most {:.6} of the range apart, {over} over 0.01", got.len(), far.fold(0f32, f32::max));
    // Those after a rejected draft read the states from their copy, also in the layers that were skipped and run again.
    assert_eq!(hits, [[0, 1, 1], [1, 0, 0]], "steps that waited for the worker");
    if fixed { assert!(got == want && drafts == drafted, "a late answer changed the logits"); }
    assert!(over <= got.len() / 50, "{over} of {} rows differ", got.len());
    let _ = std::fs::remove_dir_all(&dir);
}

/// A CPU worker that ends in the middle of a conversation: the token whose experts it had to run gets them from the host, to the bit the
/// same logits, and the tokens after it have their experts chosen by the host.
#[test]
fn a_dead_cpu_worker_ends_the_route_and_not_the_conversation() {
    const NAME: &str = "a_dead_cpu_worker_ends_the_route_and_not_the_conversation";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("NEMO_TEST_DEAD").is_none() { return child(NAME, "NEMO_TEST_DEAD", "1", "a dead worker"); }
    if !route_ok() { return; }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe { for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", bk()), ("STRATA_NEMO_FAST", "1"), ("STRATA_FIXED_EXPERTS", "1")] { std::env::set_var(k, v); } }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_dead_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_dead.gguf");
    build_mxfp4(&path);
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let (plain, exps) = sizes(&g);
    // SAFETY: before the GPU path opens. Half of the experts in VRAM.
    unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", (plain + exps / 2) as f64 / 1e9)) };
    // `dies`: the worker ends before the fifth token; `held`: the host chooses the experts after it, as it does then.
    let run = |dies: bool, held: bool| {
        rusting_strata::deepseek::mat::dev_free();
        let mut m = NemoModel::new(&g).unwrap();
        m.prefill(&toks(300, 5)).unwrap();
        let mut out: Vec<Vec<f32>> = (11..15u32).map(|t| m.step(t).unwrap()).collect();
        if dies { assert!(m.end_route_worker(), "no worker ran"); }
        let before = routed();
        let mut ran = vec![];
        for t in 15..23u32 { out.push(m.step(t).unwrap()); ran.push(routed().layers - before.layers); m.hold_route(held); }
        (out, ran, routed().resumed - before.resumed)
    };
    let (want, all, none) = run(false, false);
    let (got, ran, late) = run(true, false);
    let (host, ..) = run(false, true);
    let far: Vec<f32> = got.iter().zip(&want).map(|(a, b)| {
        let range = b.iter().cloned().fold(f32::MIN, f32::max) - b.iter().cloned().fold(f32::MAX, f32::min);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / range
    }).collect();
    eprintln!("a dead worker: {late} layers of the host, layers on the route {ran:?} instead of {all:?}, apart {far:.6?}");
    assert!(none == 0 && late > 0, "{none}, {late}");
    assert!(got[..5] == want[..5], "the token without its worker differs");
    assert!(ran.iter().all(|&n| n == ran[0]) && all[7] > all[0], "the route went on without its worker: {ran:?}, {all:?}");
    assert!(got == host, "the tokens after it are not those of a host that chooses the experts");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The best logits of a step (`step_best`) against the whole row of the same step (`step`), with the experts chosen on the card and by the
/// host: the same tokens and bits, the whole row still on the card, and the steps after it the same.
#[test]
fn the_best_logits_of_a_step_are_those_of_its_row() {
    const NAME: &str = "the_best_logits_of_a_step_are_those_of_its_row";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(mode) = std::env::var("NEMO_TEST_BEST") else {
        for mode in ["fast", "plain"] { child(NAME, "NEMO_TEST_BEST", mode, "the best logits"); }
        return;
    };
    if rusting_strata::vulkan::Vk::new(0).is_err() { return eprintln!("SKIP: no Vulkan device"); }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe {
        for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_FIXED_EXPERTS", "1")] { std::env::set_var(k, v); }
        if mode == "fast" { std::env::set_var("STRATA_NEMO_FAST", "1") } else { std::env::remove_var("STRATA_NEMO_FAST") }
    }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_best_{mode}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_best.gguf");
    build_mxfp4(&path);
    let g = Gguf::open(&path).unwrap();
    let mut m = NemoModel::new(&g).unwrap();
    let feed: Vec<u32> = (11..23).collect();
    let (mut picked, mut most) = (0, 0);
    for n in [300usize, 2040, 2300] {
        m.reset();
        m.prefill(&toks(n, 5)).unwrap();
        let want: Vec<Vec<f32>> = feed.iter().map(|&t| m.step(t).unwrap()).collect();
        m.reset();
        m.prefill(&toks(n, 5)).unwrap();
        for (i, &t) in feed.iter().enumerate() {
            let range = [0.0, 0.5, 2.0, 1e9][i % 4];
            match m.step_best(t, Some(range), false).unwrap() {
                Logits::Row(l) => assert!(l == want[i], "prompt {n}, token {i}: the row"),
                Logits::Best(b, floor) => {
                    let mut near: Vec<(u32, f32)> = want[i].iter().enumerate().filter(|x| *x.1 >= floor).map(|(t, &x)| (t as u32, x)).collect();
                    near.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    assert_eq!(b, near, "prompt {n}, token {i}: the logits within {range} of the best");
                    assert!(m.last_row() == want[i], "prompt {n}, token {i}: the row behind them");
                    (picked, most) = (picked + 1, most.max(b.len()));
                }
            }
        }
    }
    eprintln!("the best logits ({mode}): {picked} of {} steps, at most {most} logits, {} layers with the experts chosen on the card", 3 * feed.len(), routed().layers);
    assert!(picked > 0, "the card picked none");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Decode steps begun before their token is known (`step_best`) against one after the other (`step`), every expert where it was: the same
/// bits, also where the step that waits is given up for the whole row, a checkpoint, a restore, the end of the reply or another
/// prompt, where the token comes too late for the host, and where it comes after the card has given up on it.
#[test]
fn steps_begun_before_their_token_match() {
    const NAME: &str = "steps_begun_before_their_token_match";
    let _env = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let Ok(mode) = std::env::var("NEMO_TEST_AHEAD") else {
        for mode in ["card", "half"] { child(NAME, "NEMO_TEST_AHEAD", mode, "steps ahead"); }
        return;
    };
    if !route_ok() { return; }
    {
        use rusting_strata::backend::Backend;
        if !rusting_strata::vulkan::Vk::new(0).unwrap().nemo_ahead_ok() { return eprintln!("SKIP: this device does not begin a step before its token"); }
    }
    // SAFETY: before the GPU path opens; this process runs only this test.
    unsafe { for (k, v) in [("STRATA_DS_GPU", "1"), ("STRATA_DS_BACKEND", "vulkan"), ("STRATA_NEMO_FAST", "1"), ("STRATA_FIXED_EXPERTS", "1")] { std::env::set_var(k, v); } }
    let dir = std::env::temp_dir().join(format!("strata_nemochonk_ahead_{mode}_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_ahead.gguf");
    build_wide(&path, false);
    let g = Gguf::open_with_moe_options(&path, rusting_strata::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
    let (plain, exps) = sizes(&g);
    // Room for all experts, or for half of them: the CPU worker answers in every step. Not all the card has, which the driver would take long to
    // give back after a prompt that borrowed it.
    let room = plain + if mode == "card" { 2 * exps } else { exps / 2 };
    // SAFETY: before the GPU path opens.
    unsafe { std::env::set_var("STRATA_DS_GPU_EXPERTS", format!("{}", room as f64 / 1e9)) }
    let ms = |n| std::thread::sleep(std::time::Duration::from_millis(n));
    let feed: Vec<u32> = (11..41).collect();
    // Short of the indexer's top-k, across it, and past it.
    let prompts = [900usize, 2030, 2300];
    let mut m = NemoModel::new(&g).unwrap();
    let want: Vec<Vec<Vec<f32>>> = prompts.iter().map(|&n| {
        m.reset();
        m.prefill(&toks(n, 5)).unwrap();
        feed.iter().map(|&t| m.step(t).unwrap()).collect()
    }).collect();
    drop(m);
    let mut m = NemoModel::new(&g).unwrap();
    let from = routed();
    for (want, n) in want.iter().zip(prompts) {
        m.reset();
        m.prefill(&toks(n, 5)).unwrap();
        // No step begins ahead while the driver gives back what the prompt had borrowed: the first prompt's steps start in that time.
        if n != prompts[0] { ms(200); }
        // What waits for a clock does so after one prompt, the longest.
        let waits = n == prompts[2];
        let (mut kept, mut i, mut went_back) = (None, 0, false);
        while i < feed.len() {
            // Some answers of the worker outlast the wait of the combine: the step behind it was begun by then and is skipped with the rest.
            if mode == "half" && waits && [4, 11, 26].contains(&i) { answer_late(1); }
            // What the host does beside a step runs once, whatever becomes of the step, and leaves it alone.
            let mut ran = 0;
            let best = m.step_best_while(feed[i], Some(2.0), true, &mut || { ran += 1; if i % 4 == 1 { ms(3); } }).unwrap();
            assert_eq!(ran, 1, "prompt {n}, token {i}");
            match best {
                Logits::Row(l) => assert!(l == want[i], "prompt {n}, token {i}: the row"),
                Logits::Best(b, floor) => {
                    let mut near: Vec<(u32, f32)> = want[i].iter().enumerate().filter(|x| *x.1 >= floor).map(|(t, &x)| (t as u32, x)).collect();
                    near.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    assert_eq!(b, near, "prompt {n}, token {i}: the logits near the best");
                    if i % 5 == 2 { assert!(m.last_row() == want[i], "prompt {n}, token {i}: the whole row"); }
                }
            }
            match i {
                9 if !went_back => kept = Some(m.checkpoint()),
                // The host has taken the wait back by the time the token comes, or just now.
                13 if waits => ms(150),
                14 if waits => ms(101),
                // The card gives up by itself, and the token comes after that.
                16 if waits => { m.hold_token_wait(); ms(1200); }
                19 if !went_back => { m.restore(kept.as_ref().unwrap()); (i, went_back) = (9, true); }
                21 => m.ahead_end(),
                23 => { i += 1; assert!(m.step(feed[i]).unwrap() == want[i], "prompt {n}, token {i}: a plain step after one that was begun"); }
                _ => {}
            }
            i += 1;
        }
        // The reply ends with a step begun: the next request follows at once, a prompt read on from here or a new one.
        let on = m.prefill(&toks(40, 9)).unwrap();
        m.reset();
        m.prefill(&toks(n, 5)).unwrap();
        for &t in &feed { m.step(t).unwrap(); }
        assert!(m.prefill(&toks(40, 9)).unwrap() == on, "prompt {n}: the next prompt after a step that was given up");
    }
    // A model dropped with a step begun.
    m.step_best(3, Some(0.0), true).unwrap();
    drop(m);
    let r = routed();
    let (ahead, again, late) = (r.ahead - from.ahead, r.again - from.again, r.resumed - from.resumed);
    eprintln!("steps ahead ({mode}): {ahead} begun before their token, {again} begun again, {late} went on after waiting for the CPU");
    assert!(ahead > 60 && again > 0 && (mode != "half" || late >= 3), "{ahead} steps ahead, {again} again, {late} late");
    let _ = std::fs::remove_dir_all(&dir);
}
