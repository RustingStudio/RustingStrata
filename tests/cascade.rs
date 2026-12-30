//! Optional end-to-end check with bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF, Q4_K_M.
//! Set STRATA_CASCADE_MODEL to the GGUF. For a split run also set STRATA_DS_GPU=1,
//! STRATA_DS_BACKEND=cuda and STRATA_DS_GPU_EXPERTS=2.2 (GB including dense weights).
mod common;

use rusting_strata::{cascade::Cascade, gguf::Gguf, ops, tokenizer::Tokenizer};

#[test]
fn cascade_tekken_and_recurrent_reset() {
    let Some(path) = std::env::var_os("STRATA_CASCADE_MODEL") else {
        eprintln!("SKIP: set STRATA_CASCADE_MODEL to the Cascade 3 30B Q4_K_M GGUF");
        return;
    };
    let _lock = common::gpu_lock();
    let g = Gguf::open(path.as_ref()).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    // llama.cpp /tokenize, with special tokens and BOS.
    assert_eq!(
        tok.encode_special("123456789 123456 Hello 世界", true).unwrap(),
        [
            1, 1049, 1050, 1051, 1052, 1053, 1054, 1055, 1056, 1057, 1032, 1049, 1050, 1051, 1052, 1053, 1054, 45383,
            1032, 29659
        ]
    );
    let ids = tok.encode_special("The capital of France is", true).unwrap();
    assert_eq!(ids, [1, 1784, 8961, 1307, 5498, 1395]);
    let mut m = Cascade::new(&g).unwrap();
    let first = m.prefill(&ids);
    assert_eq!(ops::argmax(&first), 6993); // Paris
    assert!(first.iter().all(|v| v.is_finite()));
    m.reset();
    let (&last, prefix) = ids.split_last().unwrap();
    m.prefill(prefix);
    let fast = std::env::var("STRATA_CASCADE_FAST").as_deref() == Ok("1")
        && rusting_strata::deepseek::mat::dev_info().is_some_and(|(backend, _, _)| backend == "cuda");
    let last_logits = m.step(last);
    if fast {
        assert_eq!(ops::argmax(&last_logits), 6993);
    } else {
        assert_eq!(first, last_logits);
    }
    assert_eq!(m.toks, ids);

    // Cross the default chunk boundary and exercise attention with a cached prefix.
    let prompt = ids.repeat(23);
    m.reset();
    let batch = m.prefill(&prompt);
    let next = m.step(6993);
    m.reset();
    if fast {
        // CUDA scan and FP16 attention have different reduction orders than
        // single-token decode. Compare identical batches after resetting.
        assert!(batch.iter().chain(&next).all(|x| x.is_finite()));
        assert!(batch == m.prefill(&prompt), "reset changed CUDA prefill");
        assert!(next == m.step(6993), "reset changed CUDA decode");
        return;
    }
    m.prefill(&prompt[..7]);
    let split = m.prefill(&prompt[7..]);
    assert!(batch == split, "split prompt changed Cascade logits");
    assert!(next == m.step(6993), "split prompt changed recurrent state");
    m.reset();
    let mut single = Vec::new();
    for &id in &prompt {
        single = m.step(id);
    }
    assert!(batch == single, "batched prefill differs from decode");
}
