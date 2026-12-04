//! Gated by STRATA_GIGACHAT4_MODEL (path to a GigaChat 4 GGUF with its MTP block) and a GPU. Skips when unset.
use rusting_strata::{gguf::Gguf, gigachat4, tokenizer::Tokenizer};

/// Greedy tokens with MTP drafts (accepted ones and rolled-back ones) match plain steps on the same model.
#[test]
fn mtp_decode_matches_plain_steps() {
    let Ok(p) = std::env::var("STRATA_GIGACHAT4_MODEL") else { eprintln!("STRATA_GIGACHAT4_MODEL unset, skipping"); return };
    unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") };
    rusting_strata::deepseek::chat::gpu_defaults();
    gigachat4::MTP.store(true, std::sync::atomic::Ordering::Relaxed);
    let g = Gguf::open(std::path::Path::new(&p)).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let mut m = gigachat4::forward::GigaChat4Model::new(&g).unwrap();
    if !m.mtp_ready() { eprintln!("no MTP block or DeltaNet matrices not in VRAM, skipping"); return; }
    let ids = tok.encode("The history of the printing press began in").unwrap();
    let n = 48;
    let mut with = vec![];
    let l = m.prefill(&ids);
    gigachat4::chat::greedy_run(&mut m, &mut None, l, &[], n, |t| { with.push(t); true });
    assert!(m.mtp_ready(), "a draft could not be rolled back");
    m.reset();
    let mut l = m.prefill(&ids);
    let mut plain = vec![];
    for i in 0..n {
        let t = rusting_strata::grammar::greedy(&mut None, &mut l);
        plain.push(t);
        if i + 1 < n { l = m.step(t); }
    }
    eprintln!("drafts accepted {}/{}", m.drafts.1, m.drafts.0);
    assert!(m.drafts.1 > 0, "no draft accepted");
    // The two-token check rounds differently from one token; allow a near-tie split late in the text.
    let same = with.iter().zip(&plain).take_while(|(a, b)| a == b).count();
    assert!(same >= 32, "MTP tokens differ from plain steps at {same}:\n{}\n---\n{}", tok.decode(&with).unwrap(), tok.decode(&plain).unwrap());
}
