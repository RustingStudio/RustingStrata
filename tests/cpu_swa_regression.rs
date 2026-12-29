use rusting_strata::{gguf::Gguf, model::{CpuKvPrecision, LayerState, Model, State}, tokenizer::Tokenizer};

/// Optional real-model complement to the synthetic mixed SWA/full-attention fixtures.
#[test]
fn qwen_non_swa_retains_full_history() {
    let Ok(path) = std::env::var("STRATA_QWEN_MODEL") else { return };
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let m = Model::load(&g).unwrap();
    assert!(!m.cfg.swa.iter().any(|&s| s), "this regression requires a non-SWA Qwen");
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is").unwrap();
    for precision in [CpuKvPrecision::F32, CpuKvPrecision::F16] {
        let mut state = State::new_with_kv(&m.cfg, precision);
        let mut logits = Vec::new();
        for &id in &ids { logits = m.step(&mut state, id); }
        for layer in &state.layers {
            let LayerState::Attn { k, v, window, .. } = layer else { panic!("Qwen attention") };
            assert_eq!(*window, 0);
            assert_eq!(k.len(), ids.len() * m.cfg.n_head_kv * m.cfg.head_dim);
            assert_eq!(v.len(), k.len());
        }
        eprintln!("non-SWA Qwen {precision:?}: T={} layers={} KV logical={}B allocated={}B", ids.len(), m.cfg.n_layer, state.kv_logical_bytes(), state.kv_allocated_bytes());
        state.reset(&m.cfg);
        assert_eq!(state.kv_logical_bytes(), 0);
        assert_eq!(m.prefill(&mut state, &ids, &mut |_| {}), logits);
    }
}
