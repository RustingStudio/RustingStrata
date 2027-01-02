//! Fixtures shared by the unit tests: a tiny GGUF that both the CPU reference and a GPU forward can run, so tests
//! that need a whole model build one in a temp file instead of needing `STRATA_MODEL`.

use std::path::Path;

/// Write a tiny dense qwen3 (1 block, 64 wide, 1 head, vocab 8) to `path`: the smallest model that loads through
/// `Model::load` and runs on a GPU backend. `seed_off` varies the weights, so two such files differ.
pub(crate) fn make_qwen3(path: &Path, seed_off: usize) { qwen3_file(path, 1, seed_off, None) }

/// `make_qwen3` with `layers` dense transformer blocks.
pub(crate) fn make_qwen3_layers(path: &Path, layers: usize, seed_off: usize) { qwen3_file(path, layers, seed_off, None) }

/// `make_qwen3` with an all-zero Q8_0 `per_layer_token_embd.weight` of `rows` rows of 32 values: 34 bytes a row, so
/// rows straddle 4096-byte pages. The file has no `ple` metadata; a test sets `Model::ple` itself.
pub(crate) fn make_qwen3_ple_table(path: &Path, rows: u64) { qwen3_file(path, 1, 0, Some(rows)) }

fn qwen3_file(path: &Path, layers: usize, seed_off: usize, ple_rows: Option<u64>) {
    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    s(&mut kvs, "general.architecture", "qwen3");
    w_kv(&mut kvs, "qwen3.block_count", 4, &(layers as u32).to_le_bytes());
    w_kv(&mut kvs, "qwen3.embedding_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.key_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 1 + seed_off;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 { 1.0f32 } else { (((seed * 29 + i * 13 + 3) % 89) as f32 - 44.0) * scale };
            body.extend_from_slice(&v.to_le_bytes());
        }
        seed += 1;
        while body.len() % 32 != 0 { body.push(0); }
    };
    add_t("token_embd.weight", &[64, 8], 0.02);
    add_t("output_norm.weight", &[64], 0.0);
    add_t("output.weight", &[64, 8], 0.02);
    for l in 0..layers {
        add_t(&format!("blk.{l}.attn_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{l}.ffn_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{l}.attn_q_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{l}.attn_k_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{l}.attn_q.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{l}.attn_k.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{l}.attn_v.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{l}.attn_output.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{l}.ffn_gate.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{l}.ffn_up.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{l}.ffn_down.weight"), &[64, 64], 0.01);
    }
    if let Some(rows) = ple_rows {
        w_s(&mut hdr, "per_layer_token_embd.weight");
        hdr.extend(2u32.to_le_bytes());
        for d in [32, rows] { hdr.extend(d.to_le_bytes()); }
        hdr.extend(8u32.to_le_bytes());  // Q8_0
        hdr.extend((body.len() as u64).to_le_bytes());
        body.resize(body.len() + 34 * rows as usize, 0);
        while body.len() % 32 != 0 { body.push(0); }
    }
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(((3 + 11 * layers) as u64 + ple_rows.is_some() as u64).to_le_bytes());
    gg.extend(8u64.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}

/// Write a tiny `qwen3moe` (1 block, 64 wide, 4 experts, every tensor F32) to `path`: the smallest MoE that loads
/// through `Model::load`, so the expert cache can be built over it without a device.
pub(crate) fn make_qwen3moe(path: &Path) { make_qwen3moe_sized(path, 1, 4) }

/// `make_qwen3moe` with `layers` MoE blocks of `n_expert` experts each.
pub(crate) fn make_qwen3moe_sized(path: &Path, layers: usize, n_expert: usize) {
    const N: usize = 64;
    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    let u = |b: &mut Vec<u8>, k: &str, v: u32| w_kv(b, k, 4, &v.to_le_bytes());
    s(&mut kvs, "general.architecture", "qwen3moe");
    s(&mut kvs, "tokenizer.ggml.model", "gpt2");
    u(&mut kvs, "qwen3moe.block_count", layers as u32);
    u(&mut kvs, "qwen3moe.embedding_length", N as u32);
    u(&mut kvs, "qwen3moe.feed_forward_length", N as u32);
    u(&mut kvs, "qwen3moe.attention.head_count", 1);
    u(&mut kvs, "qwen3moe.attention.head_count_kv", 1);
    u(&mut kvs, "qwen3moe.attention.key_length", N as u32);
    w_kv(&mut kvs, "qwen3moe.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
    u(&mut kvs, "qwen3moe.expert_count", n_expert as u32);
    u(&mut kvs, "qwen3moe.expert_used_count", 2);
    u(&mut kvs, "qwen3moe.expert_feed_forward_length", N as u32);

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut seed = 5u32;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        let n: usize = dims.iter().map(|&d| d as usize).product();
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());  // F32
        hdr.extend((body.len() as u64).to_le_bytes());
        for _ in 0..n {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = if scale == 0.0 { 1.0 } else { scale * ((seed >> 8) as f32 / 16777216.0 * 2.0 - 1.0) };
            body.extend_from_slice(&v.to_le_bytes());
        }
        while body.len() % 32 != 0 { body.push(0); }
    };
    let n = N as u64;
    add_t("token_embd.weight", &[n, 8], 0.02);
    add_t("output_norm.weight", &[n], 0.0);
    add_t("output.weight", &[n, 8], 0.02);
    for l in 0..layers {
        add_t(&format!("blk.{l}.attn_norm.weight"), &[n], 0.0);
        add_t(&format!("blk.{l}.ffn_norm.weight"), &[n], 0.0);
        add_t(&format!("blk.{l}.attn_q_norm.weight"), &[n], 0.0);
        add_t(&format!("blk.{l}.attn_k_norm.weight"), &[n], 0.0);
        add_t(&format!("blk.{l}.attn_q.weight"), &[n, n], 0.01);
        add_t(&format!("blk.{l}.attn_k.weight"), &[n, n], 0.01);
        add_t(&format!("blk.{l}.attn_v.weight"), &[n, n], 0.01);
        add_t(&format!("blk.{l}.attn_output.weight"), &[n, n], 0.01);
        add_t(&format!("blk.{l}.ffn_gate_inp.weight"), &[n, n_expert as u64], 0.01);
        add_t(&format!("blk.{l}.ffn_gate_exps.weight"), &[n, n, n_expert as u64], 0.01);
        add_t(&format!("blk.{l}.ffn_up_exps.weight"), &[n, n, n_expert as u64], 0.01);
        // A dense tensor of at least two OS pages splits their mapped pages into separate ranges, as a real file's do.
        let page = {
            #[cfg(unix)]
            {
                const SC_PAGESIZE: std::ffi::c_int = if cfg!(target_os = "macos") { 29 } else { 30 };
                unsafe extern "C" { fn sysconf(name: std::ffi::c_int) -> std::ffi::c_long; }
                let p = unsafe { sysconf(SC_PAGESIZE) };
                if p > 0 && (p as usize).is_power_of_two() { p as usize } else { 4096 }
            }
            #[cfg(not(unix))]
            { 4096usize }
        };
        let sep_rows = ((2 * page).div_ceil(4 * N) as u64).max(n * 2);
        add_t(&format!("blk.{l}.ffn_norm_dense.weight"), &[n, sep_rows], 0.01);
        add_t(&format!("blk.{l}.ffn_down_exps.weight"), &[n, n, n_expert as u64], 0.01);
    }
    let n_tensors = 3 + 13 * layers as u64;
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(n_tensors.to_le_bytes());
    gg.extend(12u64.to_le_bytes());  // architecture, tokenizer, 10 numbers
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}
