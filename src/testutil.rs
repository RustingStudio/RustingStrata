//! Fixtures shared by the unit tests: a tiny GGUF that both the CPU reference and a GPU forward can run, so tests
//! that need a whole model build one in a temp file instead of needing `STRATA_MODEL`.

use std::path::Path;

/// Write a tiny dense qwen3 (1 block, 64 wide, 1 head, vocab 8) to `path`: the smallest model that loads through
/// `Model::load` and runs on a GPU backend. `seed_off` varies the weights, so two such files differ.
pub(crate) fn make_qwen3(path: &Path, seed_off: usize) {
    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
    s(&mut kvs, "general.architecture", "qwen3");
    w_kv(&mut kvs, "qwen3.block_count", 4, &1u32.to_le_bytes());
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
    add_t("blk.0.attn_norm.weight", &[64], 0.0);
    add_t("blk.0.ffn_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_q_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_k_norm.weight", &[64], 0.0);
    add_t("blk.0.attn_q.weight", &[64, 64], 0.01);
    add_t("blk.0.attn_k.weight", &[64, 64], 0.01);
    add_t("blk.0.attn_v.weight", &[64, 64], 0.01);
    add_t("blk.0.attn_output.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_gate.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_up.weight", &[64, 64], 0.01);
    add_t("blk.0.ffn_down.weight", &[64, 64], 0.01);
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(14u64.to_le_bytes());
    gg.extend(8u64.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(path, &gg).unwrap();
}
