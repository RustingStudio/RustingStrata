//! `--fixed-experts` on a real NemoChonk Nano: the same prompt gives the same logits, whatever ran in between.
//! Skips unless `STRATA_NEMOCHONK_MODEL` names a GGUF. `STRATA_DS_BACKEND` picks the backend. Without the flag this fails:
//! decode swaps experts between VRAM and the CPU, and the two round differently.
use rusting_strata::{deepseek::mat, gguf::{Gguf, MoeOptions}, nemochonk::{chat, forward::NemoModel}, ops::argmax, tokenizer::Tokenizer};

/// Logit bits after the prompt and after each of `n` greedy tokens.
fn run(m: &mut NemoModel, ids: &[u32], n: usize) -> Vec<Vec<u32>> {
    m.reset();
    let mut logits = m.prefill(ids).unwrap();
    let mut out = vec![];
    for _ in 0..n {
        let next = argmax(&logits) as u32;
        out.push(logits.iter().map(|x| x.to_bits()).collect());
        logits = m.step(next).unwrap();
    }
    out.push(logits.iter().map(|x| x.to_bits()).collect());
    out
}

#[test]
fn a_repeated_prompt_gives_the_same_logits_with_fixed_experts() {
    let Some(path) = std::env::var_os("STRATA_NEMOCHONK_MODEL") else {
        eprintln!("SKIPPED: set STRATA_NEMOCHONK_MODEL to a NemoChonk Nano GGUF");
        return;
    };
    // SAFETY: the only test of this binary, before any thread reads the environment.
    unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    mat::dev_set_margin_mb(&[3000]);
    // As `--ctx 16384`: in fast mode the K/V rows of the whole context come before the experts.
    rusting_strata::CTX.store(16384, std::sync::atomic::Ordering::Relaxed);
    chat::gpu_defaults();
    // With STRATA_NEMO_FAST=1 on Vulkan also as `--arena`: a prompt then borrows the experts' slots and gives them back.
    let arena = std::env::var("STRATA_NEMO_FAST").as_deref() == Ok("1");
    let g = Gguf::open_with_moe_options(std::path::Path::new(&path), MoeOptions { arena, arena_moves: arena, ..Default::default() }).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = NemoModel::new(&g).unwrap();
    // As `serve` with STRATA_WARMUP=0: no prompt has filled the cache.
    m.hold_experts();
    let slots = mat::dev_info().map(|d| d.1);
    eprintln!("device: {:?}", mat::dev_info());
    // One prompt below the chunk path's 48 tokens and one above, and another text between the repeats.
    let short = tok.encode("Why is the sky blue?").unwrap();
    let long = tok.encode(&"The harbour master lists the repairs in order of cost, and the keeper writes down the weather. ".repeat(12)).unwrap();
    let other = tok.encode("Schreibe ein kurzes Gedicht über den Winter in Hamburg.").unwrap();
    assert!(short.len() < 48 && long.len() >= 48);
    let first = [run(&mut m, &short, 48), run(&mut m, &long, 48)];
    // Fast mode's K/V rows on the card grow with a prompt past the indexer's 2,048 keys: that must not cost an expert its slot.
    let grown: Vec<u32> = long.iter().copied().cycle().take(12_000).collect();
    for round in 0..2 {
        run(&mut m, if round == 1 && arena { &grown } else { &other }, 48);
        for (ids, want) in [&short, &long].into_iter().zip(&first) {
            let got = run(&mut m, ids, 48);
            let at = got.iter().zip(want).position(|(a, b)| a != b);
            assert_eq!(at, None, "round {round}, {} prompt tokens: the logits differ from this step on", ids.len());
        }
    }
    assert_eq!(mat::dev_info().map(|d| d.1), slots, "an expert was uploaded after the placement was settled");
}
