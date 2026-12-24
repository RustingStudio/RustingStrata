//! Gated by STRATA_HY4_MODEL (path to shard 1 of Hy4-flash). Skips when unset.
mod common;
use rusting_strata::{gguf::Gguf, hy4::forward::Hy4Model, tokenizer::Tokenizer};

#[test]
fn first_token_after_france_prompt_is_paris() {
    let Ok(p) = std::env::var("STRATA_HY4_MODEL") else { eprintln!("STRATA_HY4_MODEL unset, skipping"); return };
    let g = Gguf::open(std::path::Path::new(&p)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = Hy4Model::new(&g).unwrap();
    let logits = m.prefill(&tok.encode("The capital of France is").unwrap());
    let top = logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
    assert_eq!(tok.decode(&[top]).unwrap(), " Paris", "llama.cpp greedy picks ' Paris'");
}

/// The CPU path (STRATA_DS_GPU unset) runs the same kernels either way, so the logits agree closely.
#[test]
fn chunked_prefill_matches_token_by_token() {
    let Ok(p) = std::env::var("STRATA_HY4_MODEL") else { eprintln!("STRATA_HY4_MODEL unset, skipping"); return };
    let g = Gguf::open(std::path::Path::new(&p)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    // More tokens than the widest layer has heads, so a chunk's per-head projections run too.
    let toks = tok.encode(&"The capital of France is Paris. ".repeat(12)).unwrap();
    assert!(toks.len() > 65, "{} tokens", toks.len());
    let (mut a, mut b) = (Hy4Model::new(&g).unwrap(), Hy4Model::new(&g).unwrap());
    let chunked = a.prefill(&toks);
    let mut stepped = vec![];
    for &t in &toks { stepped = b.step(t); }
    let worst = chunked.iter().zip(&stepped).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    assert!(worst < 1e-3, "chunked prefill logits differ by {worst}");
}

/// Replay a prompt after a different conversation has compacted its sliding
/// windows and populated the sparse index. Use fixed placement on GPU.
#[test]
#[ignore = "requires Hy4 weights and enough memory for a 2049-token prompt"]
fn reset_discards_device_and_host_history() {
    let _guard = common::gpu_lock();
    let path = std::env::var("STRATA_HY4_MODEL").expect("path to shard 1");
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = Hy4Model::new(&g).unwrap();
    let short = tok.encode(&"The capital of France is Paris. ".repeat(150)).unwrap();
    let long = tok.encode(&"One two three four five six seven eight. ".repeat(500)).unwrap();
    let first = m.prefill(&short[..513]);
    m.reset();
    let long_logits = m.prefill(&long[..2049]);
    assert!(long_logits.iter().all(|v| v.is_finite()));
    m.reset();
    let replay = m.prefill(&short[..513]);
    assert_eq!(first.len(), m.cfg.n_vocab);
    assert_eq!(first.len(), replay.len());
    assert!(first.iter().zip(replay).all(|(&x, y)| (x - y).abs() < 1e-3));
}
