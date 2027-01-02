//! The GGUF writer of the synthetic DeepSeek-V4.1 (`tests/deepseek_synthetic.rs`). Also a module of the tests in
//! `src/deepseek/forward/exact.rs`; the parent brings `DsConfig` and `Gguf`.
use super::{DsConfig, Gguf};
use std::io::Write;

fn write_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}
fn kv_u32(buf: &mut Vec<u8>, k: &str, v: u32) {
    write_str(buf, k);
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn kv_f32(buf: &mut Vec<u8>, k: &str, v: f32) {
    write_str(buf, k);
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&v.to_le_bytes());
}
fn kv_str(buf: &mut Vec<u8>, k: &str, v: &str) {
    write_str(buf, k);
    buf.extend_from_slice(&8u32.to_le_bytes());
    write_str(buf, v);
}
fn kv_u32_arr(buf: &mut Vec<u8>, k: &str, vs: &[u32]) {
    write_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&4u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs { buf.extend_from_slice(&v.to_le_bytes()); }
}
fn kv_f32_arr(buf: &mut Vec<u8>, k: &str, vs: &[f32]) {
    write_str(buf, k);
    buf.extend_from_slice(&9u32.to_le_bytes());
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&(vs.len() as u64).to_le_bytes());
    for &v in vs { buf.extend_from_slice(&v.to_le_bytes()); }
}

pub const N_EMBD: usize = 256;
/// `cuda_full_chunks`'s wide model: 512 lets its chunk fit the resident scratch (`wide_model_fits_the_resident_scratch`).
pub const N_EMBD_WIDE: usize = 512;
pub const N_FF: usize = 256;
pub const N_VOCAB: usize = 64;
pub const N_EXPERT: usize = 8;
/// `cuda_grouped_chunks`'s model: with 8 experts every chunk uses all of them, so no slot ever goes 96 lookups unused
/// and nothing is evicted.
pub const N_EXPERT_GROUP: usize = 64;

fn metadata(wide: bool, experts: usize) -> (Vec<u8>, u64) {
    let mut kv = Vec::new();
    let mut n = 0u64;
    macro_rules! add { ($f:ident, $k:expr, $v:expr) => { $f(&mut kv, &format!("deepseek41.{}", $k), $v); n += 1; }; }
    kv_str(&mut kv, "general.architecture", "deepseek41");
    n += 1;
    add!(kv_u32, "block_count", 2);
    add!(kv_u32, "context_length", 8192);
    add!(kv_u32_arr, "attention.compress_ratios", &[0, 2]);
    add!(kv_u32_arr, "attention.kv_source_layers", &[1]);
    add!(kv_u32_arr, "attention.indexer.source_layers", &[1]);
    add!(kv_u32, "embedding_length", (if wide { N_EMBD_WIDE } else { N_EMBD }) as u32);
    add!(kv_u32, "attention.head_count", if wide { 64 } else { 4 });
    add!(kv_u32, "attention.key_length", if wide { 512 } else { 32 });
    add!(kv_u32, "rope.dimension_count", if wide { 64 } else { 16 });
    add!(kv_u32, "attention.q_lora_rank", if wide { 128 } else { 32 });
    add!(kv_u32, "attention.output_group_count", if wide { 8 } else { 2 });
    add!(kv_u32, "attention.output_lora_rank", if wide { 64 } else { 16 });
    add!(kv_f32, "attention.layer_norm_rms_epsilon", 1e-6);
    add!(kv_u32, "attention.sliding_window", if wide { 128 } else { 4 });
    add!(kv_u32, "hyper_connection.count", 4);
    add!(kv_f32, "hyper_connection.epsilon", 1e-6);
    add!(kv_u32, "hyper_connection.sinkhorn_iterations", 20);
    add!(kv_u32, "expert_count", experts as u32);
    add!(kv_u32, "expert_used_count", 2);
    add!(kv_u32, "expert_feed_forward_length", N_FF as u32);
    add!(kv_u32, "expert_shared_count", 1);
    add!(kv_u32, "expert_gating_func", 3);
    add!(kv_u32, "expert_weights_norm", 1);
    add!(kv_f32, "expert_weights_scale", 1.5);
    add!(kv_f32_arr, "swiglu_clamp_exp", &[10.0, 0.0]);
    add!(kv_f32_arr, "swiglu_clamp_shexp", &[10.0, 0.0]);
    add!(kv_f32, "rope.freq_base", 10000.0);
    add!(kv_f32, "attention.compress_rope_freq_base", 160000.0);
    add!(kv_f32, "rope.scaling.factor", 4.0);
    add!(kv_u32, "rope.scaling.original_context_length", 64);
    add!(kv_f32, "rope.scaling.yarn_beta_fast", 32.0);
    add!(kv_f32, "rope.scaling.yarn_beta_slow", 1.0);
    add!(kv_u32, "attention.indexer.head_count", 2);
    add!(kv_u32, "attention.indexer.key_length", 16);
    add!(kv_u32, "attention.indexer.top_k", 8);
    // Engram on layer 0: 3-grams, 2 heads per n-gram, 4 hashed columns of 8 floats.
    add!(kv_u32_arr, "ple.layers", &[0]);
    add!(kv_u32, "ple.ngram_size", 3);
    add!(kv_u32, "ple.heads_per_ngram", 2);
    add!(kv_u32_arr, "ple.layer_multipliers", &[3, 5, 7]);
    add!(kv_u32_arr, "ple.head_offsets", &[0, 7, 18, 31]);
    add!(kv_u32_arr, "ple.head_vocab_sizes", &[7, 11, 13, 17]);
    add!(kv_u32_arr, "engram.token_map", &(0..N_VOCAB as u32).map(|t| t % 40).collect::<Vec<_>>());
    add!(kv_u32, "engram.pad_token_id", 0);
    add!(kv_u32, "embedding_length_per_layer_input", 8);
    (kv, n)
}

/// Write the GGUF: every tensor F32 except the routed experts, which are Q8_0 when `q8`.
fn write(path: &std::path::Path, tensors: &[(String, Vec<u64>)], q8: bool, wide: bool, experts: usize) {
    let (kv, n_kv) = metadata(wide, experts);
    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv);
    let mut data = Vec::new();
    let mut seed = 7u32;
    for (name, dims) in tensors {
        let len: usize = dims.iter().map(|&d| d as usize).product();
        // Norm weights near 1, everything else small: the hyper-connection mix stays well conditioned.
        let (scale, bias) = if name.ends_with("norm.weight") { (0.05, 1.0) } else if name.contains("hc_") { (0.1, 0.0) } else { (0.08, 0.0) };
        let vals: Vec<f32> = (0..len).map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            bias + scale * (((seed >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0)
        }).collect();
        let pad = (32 - data.len() % 32) % 32;
        data.resize(data.len() + pad, 0);
        let off = data.len() as u64;
        write_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
        let quant = q8 && name.contains("_exps");
        hdr.extend_from_slice(&(if quant { 8u32 } else { 0 }).to_le_bytes());
        hdr.extend_from_slice(&off.to_le_bytes());
        if quant {
            for b in vals.chunks_exact(32) {
                let d = b.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
                data.extend_from_slice(&half::f16::from_f32(d).to_le_bytes());
                data.extend(b.iter().map(|v| (if d == 0.0 { 0.0 } else { (v / d).round() }) as i8 as u8));
            }
        } else {
            for v in vals { data.extend_from_slice(&v.to_le_bytes()); }
        }
    }
    let pad = (32 - hdr.len() % 32) % 32;
    hdr.resize(hdr.len() + pad, 0);
    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data).unwrap();
}

/// The model's file: the metadata alone fixes the tensor table (`DsConfig::expected_tensors`), so a first file with
/// only `token_embd` (and the Engram table) gives the config that lists the rest.
pub fn build(path: &std::path::Path, q8: bool) { build_model(path, q8, false, N_EXPERT); }

pub fn build_model(path: &std::path::Path, q8: bool, wide: bool, experts: usize) {
    // The Engram table too: a file with Engram metadata and no table does not open.
    let n = if wide { N_EMBD_WIDE } else { N_EMBD } as u64;
    write(path, &[("token_embd.weight".into(), vec![n, N_VOCAB as u64]), ("per_layer_token_embd.weight".into(), vec![8, 48])], false, wide, experts);
    let cfg = DsConfig::from_gguf(&Gguf::open(path).unwrap()).unwrap();
    let mut tensors = cfg.expected_tensors();
    for i in 0..cfg.n_layer { tensors.push((format!("blk.{i}.exp_probs_b_vl.bias"), vec![experts as u64])); }
    write(path, &tensors, q8, wide, experts);
    let g = Gguf::open(path).unwrap();
    DsConfig::from_gguf(&g).unwrap().validate(&g).unwrap();
}
