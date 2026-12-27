//! Run with cargo test --lib mellum::gguf. Set MELLUM_TINY_OUT to retain the generated GGUF.
use crate::gguf::{Gguf, TensorInfo, Value, push_gguf_kv, push_gguf_str, write_gguf_file};
use std::path::Path;
use crate::config::{LayerKind, ModelConfig};
use crate::model::{LayerState, Model, State};
use std::borrow::Cow;

fn make_mellum_tiny(path: &Path) {
    let (mut kv, mut count) = (vec![], 0);
    let mut put = |key: &str, ty, bytes: &[u8]| push_gguf_kv(&mut kv, &mut count, key, ty, bytes);
    for (key, value) in [("general.architecture", "mellum"), ("mellum.rope.scaling.type", "yarn")] {
        let mut bytes = vec![];
        push_gguf_str(&mut bytes, value);
        put(key, 8, &bytes);
    }
    for (key, value) in [
        ("block_count", 4u32), ("context_length", 4096), ("embedding_length", 128),
        ("attention.head_count", 4), ("attention.head_count_kv", 2),
        ("attention.key_length", 64), ("attention.value_length", 64),
        ("attention.sliding_window", 32), ("rope.scaling.original_context_length", 256),
        ("expert_count", 8), ("expert_used_count", 2), ("expert_feed_forward_length", 64),
        ("feed_forward_length", 128),
    ] {
        put(&format!("mellum.{key}"), 4, &value.to_le_bytes());
    }
    for (key, value) in [
        ("attention.layer_norm_rms_epsilon", 1e-6f32), ("rope.freq_base", 500000.0),
        ("rope.freq_base_swa", 500000.0), ("rope.scaling.factor", 16.0),
        ("rope.scaling.yarn_beta_fast", 32.0), ("rope.scaling.yarn_beta_slow", 1.0),
        ("rope.scaling.yarn_attn_factor", 1.2772589),
    ] {
        put(&format!("mellum.{key}"), 6, &value.to_le_bytes());
    }
    let mut pattern = 7u32.to_le_bytes().to_vec(); // GGUF BOOL array
    pattern.extend(4u64.to_le_bytes());
    pattern.extend([1, 1, 1, 0]);
    put("mellum.attention.sliding_window_pattern", 9, &pattern);
    put("mellum.expert_weights_norm", 7, &[1]);

    // Minimal 256-token byte-level GPT-2 / mellum2 tokenizer so exported Mellum-Tiny GGUFs
    // can be loaded directly by `rustingstrata` CLI commands and `llama.cpp`.
    for (key, value) in [("tokenizer.ggml.model", "gpt2"), ("tokenizer.ggml.pre", "mellum2")] {
        let mut bytes = vec![];
        push_gguf_str(&mut bytes, value);
        put(key, 8, &bytes);
    }
    let printable = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut non_printable = 0u32;
    let mut tok_arr = 8u32.to_le_bytes().to_vec(); // GGUF STRING array
    tok_arr.extend(256u64.to_le_bytes());
    for b in 0..256u32 {
        let ch = if printable(b) {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + non_printable).unwrap();
            non_printable += 1;
            c
        };
        let mut s = [0u8; 4];
        push_gguf_str(&mut tok_arr, ch.encode_utf8(&mut s));
    }
    put("tokenizer.ggml.tokens", 9, &tok_arr);
    let mut types_arr = 5u32.to_le_bytes().to_vec(); // GGUF INT32 array
    types_arr.extend(256u64.to_le_bytes());
    for _ in 0..256 { types_arr.extend(1i32.to_le_bytes()); }
    put("tokenizer.ggml.token_type", 9, &types_arr);
    let mut merges_arr = 8u32.to_le_bytes().to_vec(); // empty GGUF STRING array
    merges_arr.extend(0u64.to_le_bytes());
    put("tokenizer.ggml.merges", 9, &merges_arr);
    put("tokenizer.ggml.bos_token_id", 4, &0u32.to_le_bytes());
    put("tokenizer.ggml.eos_token_id", 4, &0u32.to_le_bytes());
    put("tokenizer.ggml.add_bos_token", 7, &[0]);

    // Same deterministic LCG as testutil::make_qwen3moe. Keep routers and norms F32 like the official BF16 file.
    let mut seed = 5u32;
    let mut tensors = vec![];
    let mut add = |name: String, dims: &[u64]| {
        let norm = name.ends_with("_norm.weight");
        let f32_weight = norm || name.ends_with("ffn_gate_inp.weight");
        let mut data = vec![];
        for _ in 0..dims.iter().product::<u64>() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let v = if norm { 1.0 } else { (seed >> 8) as f32 / 134217728.0 - 0.0625 };
            if f32_weight { data.extend(v.to_le_bytes()); }
            else { data.extend(half::bf16::from_f32(v).to_le_bytes()); }
        }
        tensors.push((name, dims.to_vec(), if f32_weight { 0 } else { 30 }, Cow::Owned(data)));
    };
    add("token_embd.weight".into(), &[128, 256]);
    add("output.weight".into(), &[128, 256]);
    add("output_norm.weight".into(), &[128]);
    for i in 0..4 {
        let mut block = |suffix: &str, dims: &[u64]| add(format!("blk.{i}.{suffix}.weight"), dims);
        for s in ["attn_norm", "ffn_norm"] { block(s, &[128]); }
        for s in ["attn_q_norm", "attn_k_norm"] { block(s, &[64]); }
        block("attn_q", &[128, 256]);
        block("attn_k", &[128, 128]);
        block("attn_v", &[128, 128]);
        block("attn_output", &[256, 128]);
        block("ffn_gate_inp", &[128, 8]);
        block("ffn_gate_exps", &[128, 64, 8]);
        block("ffn_up_exps", &[128, 64, 8]);
        block("ffn_down_exps", &[64, 128, 8]);
    }
    write_gguf_file(path, &kv, count, &tensors).unwrap();
}

pub(crate) fn tiny(label: &str) -> Gguf {
    let path = std::env::temp_dir().join(format!("strata-mellum-{}-{label}.gguf", std::process::id()));
    make_mellum_tiny(&path);
    let g = Gguf::open(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    g
}

#[test]
fn tiny_layout() {
    let g = tiny("layout");
    let c = ModelConfig::from_gguf(&g).unwrap();
    assert_eq!(c.arch, "mellum");
    assert_eq!(c.layers, [LayerKind::Attn; 4]);
    assert_eq!(c.swa, [true, true, true, false]);
    assert_eq!(c.rope_layer, [true; 4]);
    assert_eq!((c.n_swa, c.head_dim, c.n_rot, c.n_head, c.n_head_kv), (32, 64, 64, 4, 2));
    assert_eq!((c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff_shexp), (8, 2, 64, 0));
    assert!(!c.q_gate && !c.router_sigmoid && !c.attn_sinks && (0..4).all(|i| c.is_moe_layer(i)));
    let r = c.mellum_rope.unwrap();
    assert_eq!((r.local_base, c.rope_base, r.factor, r.context, r.original_context), (500000., 500000., 16., 4096, 256));
    assert_eq!((r.beta_fast, r.beta_slow, r.attention_factor), (32., 1., 1.2772589));
    assert_eq!(g.tensors.len(), 51);
    assert_eq!(g.tensors.values().filter(|t| t.ty == 30).count(), 30);
    let weights = g.bytes(&g.tensors["blk.0.ffn_up_exps.weight"]);
    let mut experts = weights.chunks_exact(weights.len() / 8);
    let first = experts.next().unwrap();
    assert!(first.iter().any(|&x| x != 0) && experts.all(|other| other != first));
    for t in g.tensors.values() {
        let fp32 = t.name.ends_with("_norm.weight") || t.name.ends_with("ffn_gate_inp.weight");
        assert_eq!(t.ty, if fp32 { 0 } else { 30 });
        assert_eq!(t.offset % 32, 0);
        assert_eq!(g.bytes(t).len() as u64, t.dims.iter().product::<u64>() * if fp32 { 4 } else { 2 });
    }
    crate::model::Model::load(&g).unwrap();
}

#[test]
fn reproducible() {
    let path = std::env::temp_dir().join(format!("strata-mellum-{}-repeat.gguf", std::process::id()));
    make_mellum_tiny(&path);
    let bytes = std::fs::read(&path).unwrap();
    make_mellum_tiny(&path);
    assert!(bytes == std::fs::read(&path).unwrap(), "Mellum-Tiny output changed between runs");
    if let Some(out) = std::env::var_os("MELLUM_TINY_OUT") {
        std::fs::copy(&path, out).unwrap();
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn tiny_tokenizer_roundtrip() {
    let g = tiny("tokenizer");
    let tok = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let text = "fn main() { println!(\"Mellum 2.1 — привет 12345\"); }\n";
    let ids = tok.encode(text).unwrap();
    assert_eq!(ids.len(), text.len());
    assert!(ids.iter().all(|&id| id < 256));
    assert_eq!(tok.decode(&ids).unwrap(), text);
}

#[test]
fn malformed_metadata() {
    let mut g = tiny("metadata");
    for (key, bad) in [
        ("attention.head_count", Value::U32(0)), ("attention.head_count_kv", Value::U32(3)),
        ("expert_used_count", Value::Bool(true)), ("expert_count", Value::U32(0)), ("expert_used_count", Value::U32(0)),
        ("attention.sliding_window", Value::U32(0)), ("expert_gating_func", Value::U32(2)),
        ("attention.value_length", Value::U32(32)), ("expert_used_count", Value::U32(9)),
        ("expert_weights_norm", Value::Bool(false)), ("rope.scaling.factor", Value::F32(f32::NAN)),
        ("attention.sliding_window_pattern", Value::Arr(vec![Value::Bool(true); 4])),
        ("rope.scaling.type", Value::Str("linear".into())), ("nextn_predict_layers", Value::U32(5)),
    ] {
        let k = format!("mellum.{key}");
        let old = g.meta.insert(k.clone(), bad);
        assert!(ModelConfig::from_gguf(&g).is_err(), "{key}");
        g.meta.remove(&k);
        if let Some(value) = old { g.meta.insert(k, value); }
    }
    g.meta.remove("mellum.rope.freq_base_swa");
    assert!(ModelConfig::from_gguf(&g).is_err());
}

#[test]
fn malformed_shapes() {
    let mut g = tiny("shapes");
    for name in g.tensors.keys().cloned().collect::<Vec<_>>() {
        let t = g.tensors.remove(&name).unwrap();
        assert!(ModelConfig::from_gguf(&g).is_err(), "missing {name}");
        g.tensors.insert(name.clone(), t);
        g.tensors.get_mut(&name).unwrap().dims[0] += 1;
        assert!(ModelConfig::from_gguf(&g).is_err(), "wrong shape {name}");
        g.tensors.get_mut(&name).unwrap().dims[0] -= 1;
    }
}

#[test]
fn production_headers() {
    // Replace only the directory and metadata. Never dereference these production-sized tensors.
    let mut g = tiny("production");
    g.meta.retain(|k, _| k == "general.architecture");
    g.tensors.clear();
    let fixture: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/mellum-layout.json")).unwrap();
    for (key, v) in fixture["meta"].as_object().unwrap() {
        let value = match v {
            serde_json::Value::Bool(b) => Value::Bool(*b),
            serde_json::Value::String(s) => Value::Str(s.clone()),
            serde_json::Value::Array(a) => Value::Arr(a.iter().map(|b| Value::Bool(b.as_bool().unwrap())).collect()),
            _ if v.is_u64() => Value::U32(v.as_u64().unwrap() as u32),
            _ => Value::F32(v.as_f64().unwrap() as f32),
        };
        g.meta.insert(key.clone(), value);
    }
    for (key, shape) in fixture["dims"].as_object().unwrap() {
        let layers = if key.starts_with("blk.") { 28 } else { 1 };
        for i in 0..layers {
            let name = key.replace("blk.0.", &format!("blk.{i}."));
            let dims = serde_json::from_value(shape.clone()).unwrap();
            let ty = if name.ends_with("_norm.weight") || name.ends_with("ffn_gate_inp.weight") { 0 } else { 30 };
            g.tensors.insert(name.clone(), TensorInfo { name, dims, ty, offset: 0, file: 0 });
        }
    }
    assert_eq!(g.tensors.len(), 339);
    for has_norm_key in [true, false] {
        if !has_norm_key { g.meta.remove("mellum.expert_weights_norm"); } // Mellum 2 omits the key
        let c = ModelConfig::from_gguf(&g).unwrap();
        assert_eq!((c.n_layer, c.n_embd, c.n_vocab, c.n_swa), (28, 2304, 98304, 1024));
        assert_eq!((c.head_dim, c.n_head, c.n_head_kv), (128, 32, 4));
        assert_eq!((c.n_expert, c.n_expert_used, c.n_ff_exp, c.n_ff), (64, 8, 896, 7168));
        assert_eq!(c.swa.iter().filter(|&&b| b).count(), 21);
        let rope = c.mellum_rope.unwrap();
        assert_eq!((rope.context, rope.original_context, rope.factor), (131072, 8192, 16.0));
    }
}

// JetBrains Instruct tokenizer.json, Mellum 2 @273d9c1c6882ac8e1562e5b7e043857d35a787b6
// and 2.1 @f9626ec67e04619c0a7af7db7ee6c4aa576440a2. Both use the same 98,304-token vocabulary.
// Sparse GGUF vocabulary slice: all byte symbols, special tokens and merges whose
// result occurs in a fixture input, in original rank order. Keep original token IDs.
fn native_tokenizer() -> crate::tokenizer::Tokenizer {
    let mut g = tiny("bpe");
    let subset: serde_json::Value = serde_json::from_str(include_str!("../../tests/fixtures/mellum-bpe.json")).unwrap();
    let mut tokens: Vec<_> = (0..98304).map(|i| Value::Str(format!("<unused-{i}>"))).collect();
    for (id, piece) in subset["tokens"].as_object().unwrap() {
        tokens[id.parse::<usize>().unwrap()] = Value::Str(piece.as_str().unwrap().into());
    }
    let mut types: Vec<_> = subset["types"].as_array().unwrap().iter().map(|v| Value::I32(v.as_i64().unwrap() as i32)).collect();
    types.resize(tokens.len(), Value::I32(1));
    let merges = subset["merges"].as_array().unwrap().iter().map(|v| Value::Str(v.as_str().unwrap().into())).collect();
    for (key, value) in [
        ("model", Value::Str("gpt2".into())), ("pre", Value::Str("mellum2".into())),
        ("tokens", Value::Arr(tokens)), ("token_type", Value::Arr(types)), ("merges", Value::Arr(merges)),
        ("bos_token_id", Value::U32(0)), ("eos_token_id", Value::U32(28)), ("add_bos_token", Value::Bool(false)),
    ] { g.meta.insert(format!("tokenizer.ggml.{key}"), value); }
    crate::tokenizer::Tokenizer::from_gguf(&g).unwrap()
}

#[test]
fn tokenizer_reference() {
    let cases: Vec<serde_json::Value> = serde_json::from_str(include_str!("../../tests/fixtures/tokens-mellum2.json")).unwrap();
    let reference = std::env::var_os("STRATA_MELLUM_TOKENIZER")
        .map(|path| tokenizers::Tokenizer::from_file(path).unwrap());
    let native = native_tokenizer();
    assert!(native.eos_ids().contains(&28));
    let mut special = vec![];
    for case in cases {
        let text = case["text"].as_str().unwrap();
        let ids: Vec<u32> = serde_json::from_value(case["ids"].clone()).unwrap();
        assert!(!ids.is_empty() && ids.iter().all(|&id| id < 98304));
        assert_eq!(native.encode_special(text, true).unwrap(), ids, "{text}");
        assert_eq!(native.decode(&ids).unwrap(), text);
        if let Some(tok) = &reference {
            assert_eq!(tok.encode(text, false).unwrap().get_ids(), ids, "{text}");
            assert_eq!(tok.decode(&ids, false).unwrap(), text);
        }
        special.extend(ids.into_iter().filter(|&id| id < 35));
    }
    assert_eq!(special, [8, 10, 9, 1, 2, 0, 28, 25, 26, 23, 24]);
}

#[test]
fn yarn_scalar_fixtures() {
    // Independent complex arithmetic: (0.75 - 0.5i) * exp(i * position * frequency)
    // times 1 + ln(16)/10. Correction pair limits are [0,10] and [18,35].
    for (dim, ctx, pos, i, re, im) in [
        (64, 256, 0, 0, 0.957944154, -0.638629436),
        (64, 256, 33, 0, 0.625854765, 0.966338643),
        (64, 256, 257, 5, -0.336838477, -1.100928880),
        (64, 256, 257, 10, 1.092133338, -0.364347818),
        (128, 8192, 33, 18, 1.119520067, 0.268662204),
        (128, 8192, 257, 26, 1.144718311, 0.122981900),
        (128, 8192, 8193, 35, 1.129142492, -0.224815016),
        (128, 8192, 131071, 63, 0.970593892, -0.619235057),
    ] {
        let mut x = vec![0.0; dim];
        x[i] = 0.75;
        x[i + dim / 2] = -0.5;
        crate::ops::RopeFreq::yarn(dim, 500000., ctx, 16., 32., 1., 1.2772589).apply(&mut x, pos);
        assert!((x[i] - re).abs() < 2e-6 && (x[i + dim / 2] - im).abs() < 2e-6, "{dim} {pos} {i}");
    }
}

#[test]
fn top_two_softmax() {
    let g = tiny("routing");
    let m = Model::load(&g).unwrap();
    let mut h = [0.; 128];
    h[7] = 16.; // independent router scores from one column
    for il in 0..4 {
        let weights = m.w.layer(il, "ffn_gate_inp.weight").unwrap().to_f32();
        let mut scores: Vec<_> = weights.chunks_exact(128).enumerate().map(|(e, row)| (e, 16. * row[7])).collect();
        scores.sort_by(|a, b| b.1.total_cmp(&a.1));
        let route = m.route(il, &h);
        assert_eq!(route.len(), 2);
        assert_eq!((route[0].0, route[1].0), (scores[0].0, scores[1].0));
        let want = 1.0 / (1.0 + (scores[1].1 - scores[0].1).exp());
        assert!((route[0].1 - want).abs() < 1e-6);
        assert!((route[0].1 + route[1].1 - 1.).abs() < 1e-6);
    }
}

#[test]
fn layer_rope_and_windows() {
    let g = tiny("windows");
    let m = Model::load(&g).unwrap();
    let mut st = State::new(&m.cfg);
    m.step(&mut st, 7);
    for (il, layer) in st.layers.iter().enumerate() {
        let LayerState::Attn { k, .. } = layer else { unreachable!() };
        let k_vals = k.row_to_f32(0, k.len());
        let rms = (k_vals.iter().map(|x| x * x).sum::<f32>() / k_vals.len() as f32).sqrt();
        let gain = if il == 3 { 1.2772589 } else { 1. };
        assert!((rms - gain).abs() < 0.001, "layer {il}: {rms}");
    }
    // Change one cached V row at a time. An evicted row must have no effect at all.
    for pos in [31, 32, 33] {
        let step = |change: Option<(usize, usize)>| {
            let mut st = State::new(&m.cfg);
            st.pos = pos;
            st.rope_pos = [pos as i32; 4];
            for (il, layer) in st.layers.iter_mut().enumerate() {
                let LayerState::Attn { k, v, .. } = layer else { unreachable!() };
                k.resize_zero(pos * 128);
                v.resize_zero(pos * 128);
                if let Some((l, row)) = change && il == l { v.set_f32(row * 128, 32.); }
            }
            m.step(&mut st, 7)
        };
        let baseline = step(None);
        let start = (pos + 1) - 32;
        for il in 0..3 {
            if start > 0 { assert!(baseline == step(Some((il, start - 1)))); }
            assert!(baseline != step(Some((il, start))));
        }
        assert!(baseline != step(Some((3, 0))));
    }
}

#[test]
fn cpu_logits() {
    let g = tiny("logits");
    let ids: Vec<_> = (0..35).map(|i| (i * 17 + 3) % 256).collect();
    // Independent float64 matrix calculation from the tiny BF16 rows: causal 35x35
    // attention, complex rotations, and softmax over the two largest router logits.
    let reference: Vec<f64> = serde_json::from_str(include_str!("../../tests/fixtures/mellum-tiny-logits.json")).unwrap();
    assert_eq!(reference.len(), 256);
    for fast in [false, true] {
        let m = Model::load_with_matvec(&g, None, &[], fast).unwrap();
        let mut seq = State::new(&m.cfg);
        let mut batch = State::new(&m.cfg);
        let mut last = vec![];
        for &id in &ids {
            last = m.step(&mut seq, id);
            assert_eq!(last.len(), 256);
            assert!(last.iter().all(|x| x.is_finite()));
        }
        let error = last.iter().zip(&reference).map(|(&v, &r)| (f64::from(v) - r).abs()).fold(0.0, f64::max);
        eprintln!("Mellum-Tiny fast={fast} max absolute logit error={error:.3e}");
        assert!(error < 2e-5);
        assert_eq!(crate::ops::argmax(&last), 235);
        let out = m.prefill(&mut batch, &ids, &mut |_| {});
        assert_eq!(batch.pos, ids.len());
        assert!(last == out, "prefill differs, fast={fast}");
        assert!(m.step(&mut seq, 29) == m.step(&mut batch, 29));
        assert!(out == m.prefill(&mut State::new(&m.cfg), &ids, &mut |_| {}));
    }
}

#[test]
fn swa_boundary_and_kv_precision_self_parity() {
    use crate::model::{CpuKvPrecision, LayerState};

    let g = tiny("swa_parity");
    let mut m = Model::load_with_matvec(&g, None, &[], false).unwrap();
    // Exercise the production 1024-token SWA boundary across positions 1023..=1025.
    m.cfg.n_swa = 1024;
    let ids: Vec<u32> = (0..1026u32).map(|i| (i * 17 + 3) % 256).collect();

    // Verify default CPU KV precision is F32.
    let default_st = State::new(&m.cfg);
    match &default_st.layers[0] {
        LayerState::Attn { k, v, .. } => {
            assert_eq!(k.precision(), CpuKvPrecision::F32);
            assert_eq!(v.precision(), CpuKvPrecision::F32);
        }
        _ => panic!("expected attention layer"),
    }

    let mut f32_final = Vec::new();
    let mut f16_final = Vec::new();
    for kv in [CpuKvPrecision::F32, CpuKvPrecision::F16] {
        let mut seq = State::new_with_kv(&m.cfg, kv);
        let mut batch = State::new_with_kv(&m.cfg, kv);
        // Batched prefill through 1023 tokens matches sequential stepping.
        let mut seq_1023 = Vec::new();
        for &id in &ids[..1023] {
            seq_1023 = m.step(&mut seq, id);
        }
        let batch_1023 = m.prefill(&mut batch, &ids[..1023], &mut |_| {});
        assert_eq!(batch.pos, 1023);
        let diff_1023 = seq_1023.iter().zip(&batch_1023).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff_1023 < 1e-5, "kv={kv:?} pos=1022 max_diff={diff_1023}");

        // Cross the 1024-token SWA boundary (positions 1023, 1024, 1025).
        for pos in 1023..=1025 {
            let ls = m.step(&mut seq, ids[pos]);
            let lb = m.step(&mut batch, ids[pos]);
            let diff = ls.iter().zip(&lb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-5, "kv={kv:?} pos={pos} max_diff={diff}");
            if pos == 1025 {
                if kv == CpuKvPrecision::F32 { f32_final = lb; } else { f16_final = lb; }
            }
        }

        // Full batched prefill over 0..=1025 agrees with sequential stepping at pos=1025.
        let mut full_batch = State::new_with_kv(&m.cfg, kv);
        let full_out = m.prefill(&mut full_batch, &ids, &mut |_| {});
        assert_eq!(full_batch.pos, 1026);
        let target = if kv == CpuKvPrecision::F32 { &f32_final } else { &f16_final };
        let full_diff = full_out.iter().zip(target).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(full_diff < 1e-5, "kv={kv:?} full prefill vs step max_diff={full_diff}");
    }

    // F16 KV stays close to F32 KV across the SWA boundary.
    assert!(f32_final.iter().all(|x| x.is_finite()) && f16_final.iter().all(|x| x.is_finite()));
    let kv_diff = f32_final.iter().zip(&f16_final).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(kv_diff < 2e-2, "F32 vs F16 KV max_diff={kv_diff}");
}

#[test]
fn instruct_chat() {
    use crate::chat::{Call, Jinja, Json, Msg, Template};
    // JetBrains Mellum2.1 Instruct GGUF @a7b59537ac5f9405d641b1dbef6ba3a6ba8c0ab1 (Apache-2.0).
    let src = include_str!("../../tests/fixtures/chat/mellum-instruct.jinja");
    let tpl = Template::detect(Some(src));
    let jinja = Jinja::new("mellum", src.into(), "", "<|im_end|>", false).unwrap();
    assert_eq!(tpl, Template::MellumInstruct);
    let msgs = [Msg::new("system", "Code"), Msg::new("user", "Hi"),
        Msg::new("assistant", "<think>hidden</think>\n\nHello"), Msg::new("user", "Next")];
    let expected = "<|im_start|>system\nCode<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n<|im_start|>user\nNext<|im_end|>\n<|im_start|>assistant\n";
    for think in [false, true] {
        assert_eq!(tpl.render(&msgs, &[], think, true, true), expected);
    }
    assert_eq!(tpl.render_open(&msgs[2..3], &[], false, false).unwrap(), "<|im_start|>assistant\nHello");
    let mut call = Msg::new("assistant", "<think>hidden</think>");
    call.calls.push(Call { name: "read".into(), args: Json::Obj(vec![("path".into(), Json::Str("lib.rs".into()))]) });
    let history = [msgs[0].clone(), msgs[1].clone(), call, Msg::new("tool", "a"), Msg::new("tool", "b")];
    let tools = [Json::Obj(vec![("name".into(), Json::Str("read".into()))])];
    for (turns, defs) in [(&msgs[..], &[][..]), (&history[..], &tools[..])] {
        for generate in [false, true] {
            let want = jinja.render(turns, defs, false, false, None, generate).unwrap();
            assert_eq!(tpl.render(turns, defs, false, false, generate), want);
        }
    }
}

#[test]
fn yarn_log_multiplier_policy() {
    let mut g = tiny("yarn-log-mul");
    let baseline = ModelConfig::from_gguf(&g).unwrap().mellum_rope.unwrap();
    // Neutral zero values preserve the exact attention_factor from yarn_attn_factor.
    for neutral in [Value::F32(0.0), Value::F32(-0.0), Value::F64(0.0), Value::U32(0), Value::I32(0)] {
        g.meta.insert("mellum.rope.scaling.yarn_log_multiplier".into(), neutral);
        let parsed = ModelConfig::from_gguf(&g).unwrap().mellum_rope.unwrap();
        assert_eq!(parsed.attention_factor, baseline.attention_factor);
    }
    // Non-neutral or invalid values must be rejected explicitly (no silent ignoring or double-scaling).
    for bad in [
        Value::F32(0.1), Value::F32(1.0), Value::F32(-0.1), Value::F64(0.05), Value::U32(1),
        Value::F32(f32::NAN), Value::F32(f32::INFINITY), Value::F32(f32::NEG_INFINITY),
        Value::Bool(false), Value::Bool(true), Value::Str("0".into()),
    ] {
        g.meta.insert("mellum.rope.scaling.yarn_log_multiplier".into(), bad);
        let err = ModelConfig::from_gguf(&g).unwrap_err();
        assert!(format!("{err:#}").contains("yarn_log_multiplier"), "{err:#}");
    }
}

#[test]
fn backend_admission_and_discovery() {
    use crate::config::{is_supported_arch, is_supported_arch_for, supports_gpu_arch, supports_gpu_arch_on};
    assert!(is_supported_arch("mellum"));
    assert!(supports_gpu_arch("mellum"));
    assert!(is_supported_arch_for("mellum", false));
    assert!(is_supported_arch_for("mellum", true));
    for backend in ["cuda", "vulkan", "hip"] {
        assert!(supports_gpu_arch_on("mellum", backend), "mellum on {backend}");
    }
    assert!(!supports_gpu_arch_on("mellum", "generic"));
    for arch in ["qwen3", "qwen3moe", "flint"] {
        assert!(is_supported_arch_for(arch, false), "{arch} cpu");
        assert!(is_supported_arch_for(arch, true), "{arch} gpu");
    }

    let g = tiny("admission");
    let cfg = ModelConfig::from_gguf(&g).unwrap();
    assert!(cfg.supports_gpu());
    for backend in ["cuda", "vulkan", "hip"] {
        assert!(cfg.ensure_gpu_supported_on(backend).is_ok(), "mellum on {backend}");
    }
    let err = cfg.ensure_gpu_supported_on("unknown").unwrap_err();
    assert!(format!("{err:#}").contains("CUDA, Vulkan, and HIP"), "{err:#}");

    // Server discovery exposes Mellum on CPU and on every admitted GPU backend (CUDA, Vulkan, HIP),
    // while hiding it for an unknown backend name and keeping non-Mellum models visible everywhere.
    let dir = std::env::temp_dir().join(format!("strata-mellum-discover-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mellum_path = dir.join("mellum-tiny.gguf");
    make_mellum_tiny(&mellum_path);
    let qwen_path = dir.join("qwen3-tiny.gguf");
    crate::testutil::make_qwen3(&qwen_path, 1);

    let all_ids: Vec<String> = crate::serve::list_models_on(&dir, None).into_iter().map(|m| m.0).collect();
    let qwen_only: Vec<String> = vec!["qwen3-tiny.gguf".into()];
    assert_eq!(all_ids, ["mellum-tiny.gguf", "qwen3-tiny.gguf"]);
    for backend in ["cuda", "vulkan", "hip"] {
        let ids: Vec<_> = crate::serve::list_models_on(&dir, Some(backend)).into_iter().map(|m| m.0).collect();
        assert_eq!(ids, all_ids, "{backend}");
    }
    let unknown_ids: Vec<_> = crate::serve::list_models_on(&dir, Some("generic")).into_iter().map(|m| m.0).collect();
    assert_eq!(unknown_ids, qwen_only);
    let _ = std::fs::remove_dir_all(&dir);
}
