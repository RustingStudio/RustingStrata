mod common;

use std::io::Write;
use rusting_strata::{gguf::Gguf, gpu_model::GpuModel, model::{Model, State}, ops};

fn write_str(b: &mut Vec<u8>, s: &str) {
    b.extend_from_slice(&(s.len() as u64).to_le_bytes());
    b.extend_from_slice(s.as_bytes());
}

fn build_synthetic_dense_hc_qwen4(path: &std::path::Path, qsa: bool) {
    let n_vocab = 32usize;
    let n_embd = 64usize;
    let n_ff = 128usize;
    let n_layer = 2usize;
    let n_head = if qsa { 16usize } else { 4 };
    let n_head_kv = 2usize;
    let head_dim = 64usize;
    let rope_dim = 64usize;
    let hc = 4usize;
    let hc_rank = 64usize;
    let ssm_d_inner = 128usize;
    let ssm_d_state = 64usize;
    let ssm_n_group = 2usize;
    let ssm_dt_rank = 2usize;
    let ssm_conv = 4usize;
    let channels = ssm_d_inner + 2 * ssm_n_group * ssm_d_state;

    let mut kv = Vec::new();
    let mut n_kv = 0u64;
    macro_rules! kv_u32 {
        ($k:expr, $v:expr) => {{
            write_str(&mut kv, $k);
            kv.extend_from_slice(&4u32.to_le_bytes());
            kv.extend_from_slice(&($v as u32).to_le_bytes());
            n_kv += 1;
        }};
    }
    macro_rules! kv_f32 {
        ($k:expr, $v:expr) => {{
            write_str(&mut kv, $k);
            kv.extend_from_slice(&6u32.to_le_bytes());
            kv.extend_from_slice(&($v as f32).to_le_bytes());
            n_kv += 1;
        }};
    }
    macro_rules! kv_str {
        ($k:expr, $v:expr) => {{
            write_str(&mut kv, $k);
            kv.extend_from_slice(&8u32.to_le_bytes());
            write_str(&mut kv, $v);
            n_kv += 1;
        }};
    }

    kv_str!("general.architecture", "qwen4exp");
    kv_u32!("qwen4exp.block_count", n_layer);
    kv_u32!("qwen4exp.context_length", 128);
    kv_u32!("qwen4exp.embedding_length", n_embd);
    kv_u32!("qwen4exp.feed_forward_length", n_ff);
    kv_u32!("qwen4exp.attention.head_count", n_head);
    kv_u32!("qwen4exp.attention.head_count_kv", n_head_kv);
    kv_u32!("qwen4exp.attention.key_length", head_dim);
    kv_u32!("qwen4exp.rope.dimension_count", rope_dim);
    kv_f32!("qwen4exp.rope.freq_base", 10000.0);
    kv_f32!("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    kv_u32!("qwen4exp.full_attention_interval", 2);
    kv_u32!("qwen4exp.ssm.inner_size", ssm_d_inner);
    kv_u32!("qwen4exp.ssm.state_size", ssm_d_state);
    kv_u32!("qwen4exp.ssm.group_count", ssm_n_group);
    kv_u32!("qwen4exp.ssm.time_step_rank", ssm_dt_rank);
    kv_u32!("qwen4exp.ssm.conv_kernel", ssm_conv);
    kv_u32!("qwen4exp.hyper_connection.count", hc);
    kv_u32!("qwen4exp.hyper_connection.low_rank", hc_rank);

    if qsa {
        kv_u32!("qwen4exp.attention.indexer.head_count", 4);
        kv_u32!("qwen4exp.attention.indexer.key_length", 128);
        kv_u32!("qwen4exp.attention.indexer.top_k", 64);
    }

    let mut tensors: Vec<(String, Vec<u64>, Vec<f32>)> = Vec::new();
    let mut seed = 42u32;
    let mut add_t = |name: String, dims: Vec<u64>, scale: f32, bias: f32| {
        let len: usize = dims.iter().map(|&d| d as usize).product();
        let vals: Vec<f32> = (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let u = ((seed >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
                bias + scale * u
            })
            .collect();
        tensors.push((name, dims, vals));
    };

    add_t("token_embd.weight".into(), vec![n_embd as u64, n_vocab as u64], 0.25, 0.0);
    add_t("output_norm.weight".into(), vec![n_embd as u64], 0.05, 1.0);
    add_t("output.weight".into(), vec![n_embd as u64, n_vocab as u64], 0.2, 0.0);
    add_t("output_hc_norm.weight".into(), vec![(hc * n_embd) as u64], 0.05, 1.0);
    add_t("output_hc_down.weight".into(), vec![(hc * n_embd) as u64, hc_rank as u64], 0.08, 0.0);
    add_t("output_hc_up.weight".into(), vec![hc_rank as u64, (hc * n_embd) as u64], 0.08, 0.0);

    for il in 0..n_layer {
        for site in ["hc_attn", "hc_ffn"] {
            add_t(format!("blk.{il}.{site}_norm.weight"), vec![(hc * n_embd) as u64], 0.05, 1.0);
            add_t(format!("blk.{il}.{site}_down.weight"), vec![(hc * n_embd) as u64, hc_rank as u64], 0.08, 0.0);
            add_t(format!("blk.{il}.{site}_up.weight"), vec![hc_rank as u64, (hc * n_embd) as u64], 0.08, 0.0);
            add_t(format!("blk.{il}.{site}_inject.weight"), vec![(hc * n_embd) as u64, hc as u64], 0.08, 0.0);
        }
        if il == 0 {
            // DeltaNet mixer
            add_t(format!("blk.{il}.attn_qkv.weight"), vec![n_embd as u64, channels as u64], 0.1, 0.0);
            add_t(format!("blk.{il}.attn_gate.weight"), vec![n_embd as u64, ssm_d_inner as u64], 0.1, 0.0);
            add_t(format!("blk.{il}.ssm_alpha.weight"), vec![n_embd as u64, ssm_dt_rank as u64], 0.1, 0.0);
            add_t(format!("blk.{il}.ssm_beta.weight"), vec![n_embd as u64, ssm_dt_rank as u64], 0.1, 0.0);
            add_t(format!("blk.{il}.ssm_conv1d.weight"), vec![ssm_conv as u64, channels as u64], 0.15, 0.0);
            add_t(format!("blk.{il}.ssm_dt.bias"), vec![ssm_dt_rank as u64], 0.1, 0.0);
            add_t(format!("blk.{il}.ssm_a"), vec![ssm_dt_rank as u64], 0.1, -0.5);
            add_t(format!("blk.{il}.ssm_norm.weight"), vec![ssm_d_state as u64], 0.05, 1.0);
            add_t(format!("blk.{il}.ssm_out.weight"), vec![ssm_d_inner as u64, n_embd as u64], 0.1, 0.0);
        } else {
            if qsa {
                add_t(format!("blk.{il}.indexer.k_proj.weight"), vec![n_embd as u64, 128], 0.1, 0.0);
                add_t(format!("blk.{il}.indexer.q_proj.weight"), vec![n_embd as u64, 512], 0.1, 0.0);
                for name in ["k_norm", "q_norm"] {
                    add_t(format!("blk.{il}.indexer.{name}.weight"), vec![128], 0.05, 1.0);
                }
            }
            // Full attention mixer (q_gate: 2 * n_head * head_dim)
            add_t(format!("blk.{il}.attn_q.weight"), vec![n_embd as u64, (2 * n_head * head_dim) as u64], 0.1, 0.0);
            add_t(format!("blk.{il}.attn_k.weight"), vec![n_embd as u64, (n_head_kv * head_dim) as u64], 0.1, 0.0);
            add_t(format!("blk.{il}.attn_v.weight"), vec![n_embd as u64, (n_head_kv * head_dim) as u64], 0.1, 0.0);
            add_t(format!("blk.{il}.attn_q_norm.weight"), vec![head_dim as u64], 0.05, 1.0);
            add_t(format!("blk.{il}.attn_k_norm.weight"), vec![head_dim as u64], 0.05, 1.0);
            add_t(format!("blk.{il}.attn_output.weight"), vec![(n_head * head_dim) as u64, n_embd as u64], 0.1, 0.0);
        }
        // Dense FFN (no MoE)
        add_t(format!("blk.{il}.ffn_gate.weight"), vec![n_embd as u64, n_ff as u64], 0.1, 0.0);
        add_t(format!("blk.{il}.ffn_up.weight"), vec![n_embd as u64, n_ff as u64], 0.1, 0.0);
        add_t(format!("blk.{il}.ffn_down.weight"), vec![n_ff as u64, n_embd as u64], 0.1, 0.0);
    }

    let mut hdr = Vec::new();
    hdr.extend_from_slice(b"GGUF");
    hdr.extend_from_slice(&3u32.to_le_bytes());
    hdr.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&n_kv.to_le_bytes());
    hdr.extend_from_slice(&kv);

    let mut data_buf = Vec::new();
    for (name, dims, vals) in &tensors {
        let pad = (32 - (data_buf.len() % 32)) % 32;
        data_buf.resize(data_buf.len() + pad, 0);
        let off = data_buf.len() as u64;
        write_str(&mut hdr, name);
        hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend_from_slice(&d.to_le_bytes()); }
        hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
        hdr.extend_from_slice(&off.to_le_bytes());
        for &v in vals { data_buf.extend_from_slice(&v.to_le_bytes()); }
    }
    let pad = (32 - (hdr.len() % 32)) % 32;
    hdr.resize(hdr.len() + pad, 0);

    let mut f = std::fs::File::create(path).unwrap();
    f.write_all(&hdr).unwrap();
    f.write_all(&data_buf).unwrap();
}

#[test]
fn qwen4_cpu_qsa_survives_partial_prefill_blocks() {
    let path = std::env::temp_dir().join(format!("strata_qsa_{}.gguf", std::process::id()));
    build_synthetic_dense_hc_qwen4(&path, true);
    {
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        assert_eq!(m.cfg.idx_top_k, 64);
        let mut single = State::new(&m.cfg);
        let mut batch = State::new(&m.cfg);
        let ids: Vec<u32> = (0..101).map(|i| (i * 7 + 3) % 32).collect();
        // Grouped scoring starts at 64 tokens and sparse selection at 68. Cross both with a single
        // step, then alternate batched and single updates to partial blocks.
        let mut start = 0;
        for end in [5, 11, 12, 59, 63, 64, 67, 68, 99, 100, 101] {
            let chunk = &ids[start..end];
            let mut want = Vec::new();
            for &id in chunk { want = m.step(&mut single, id); }
            let got = m.prefill(&mut batch, chunk, &mut |_| {});
            assert_eq!(got, want, "after {end} tokens");
            start = end;
        }
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn dense_qwen4exp_hc_gpu_matches_cpu() {
    check_qwen4_hc(false, 40, 64);
}

#[test]
fn qwen4exp_grouped_qsa_gpu_matches_cpu() {
    check_qwen4_hc(true, 101, 128);
}

fn check_qwen4_hc(qsa: bool, prompt: usize, ctx: usize) {
    let _gpu = common::gpu_lock();
    let path = std::env::temp_dir().join(format!("strata_dense_hc_{}.gguf", std::process::id()));
    build_synthetic_dense_hc_qwen4(&path, qsa);
    struct Rm(std::path::PathBuf);
    impl Drop for Rm { fn drop(&mut self) { let _ = std::fs::remove_file(&self.0); } }
    let _rm = Rm(path.clone());

    let g = Gguf::open(&path).unwrap();
    let m = Model::load(&g).unwrap();
    assert!(m.cfg.hc_n == 4 && !m.cfg.is_moe());

    let ids: Vec<u32> = vec![1, 5, 12, 3, 27, 8, 19, 4, 30, 11];
    let prefill_ids: Vec<u32> = (0..prompt).map(|i| ((i * 7 + 3) % 32) as u32).collect();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    let next = ops::argmax(want.last().unwrap()) as u32;
    let want_next = m.step(&mut st, next);

    let mut st_pf = State::new(&m.cfg);
    let mut want_pf = Vec::new();
    for &t in &prefill_ids { want_pf = m.step(&mut st_pf, t); }

    let after_id = ops::argmax(&want_pf) as u32;
    let want_after = m.step(&mut st_pf, after_id);
    let max_abs = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |acc, (x, y)| acc.max((x - y).abs()));
    let backends = common::backends();
    if backends.is_empty() {
        eprintln!("SKIP: no GPU backend available");
        return;
    }

    for (bk, gpu) in backends {
        let mut gm = GpuModel::load(&m, gpu, ctx, 16, 64 << 20, 0).unwrap();
        for (i, (&t, w)) in ids.iter().zip(&want).enumerate() {
            let got = gm.step(t).unwrap();
            let diff = max_abs(&got, w);
            eprintln!("[{bk}] decode pos {i}: argmax {} vs {}, max |dlogit| {diff:.6}", ops::argmax(&got), ops::argmax(w));
            assert_eq!(ops::argmax(&got), ops::argmax(w), "[{bk}] decode pos {i} argmax mismatch");
            assert!(diff < 1e-2, "[{bk}] decode pos {i} max |dlogit| = {diff}");
        }
        let got_next = gm.step(next).unwrap();
        let diff_next = max_abs(&got_next, &want_next);
        eprintln!("[{bk}] decode next: argmax {} vs {}, max |dlogit| {diff_next:.6}", ops::argmax(&got_next), ops::argmax(&want_next));
        assert!(diff_next < 1e-2, "[{bk}] decode next max |dlogit| = {diff_next}");

        gm.reset().unwrap();
        let pre = gm.prefill(&prefill_ids).unwrap();
        let diff_pre = max_abs(&pre, &want_pf);
        eprintln!("[{bk}] prefill({prompt}, chunk=16) last: argmax {} vs {}, max |dlogit| {diff_pre:.6}", ops::argmax(&pre), ops::argmax(&want_pf));
        assert_eq!(ops::argmax(&pre), ops::argmax(&want_pf), "[{bk}] prefill argmax mismatch");
        assert!(diff_pre < 1e-2, "[{bk}] prefill max |dlogit| = {diff_pre}");
        let after = gm.step(after_id).unwrap();
        let diff = max_abs(&after, &want_after);
        assert_eq!(ops::argmax(&after), ops::argmax(&want_after), "[{bk}] decode after prefill");
        assert!(diff < 1e-2, "[{bk}] decode after prefill max |dlogit| = {diff}");
    }
}
