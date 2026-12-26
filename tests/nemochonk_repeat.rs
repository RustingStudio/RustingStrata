//! `--fixed-experts` on a real NemoChonk Nano: the same prompt gives the same logits, whatever ran in between, without
//! and with MTP drafts. Skips unless `STRATA_NEMOCHONK_MODEL` names a GGUF; the head is the one in that file, else
//! `mtp-<file name>` next to it, and without either only the runs without drafts are made. `STRATA_DS_BACKEND` picks the
//! backend. Without the flag this fails: experts move between VRAM and the CPU, and the two round differently.
use rusting_strata::{deepseek::mat, gguf::{Gguf, MoeOptions}, nemochonk::{chat, forward::NemoModel}, ops::argmax, tokenizer::Tokenizer};

/// Logit bits after the prompt and after each of `n` greedy tokens, drafting when the model has a head (the steps of
/// `chat::decode_greedy`).
fn run(m: &mut NemoModel, ids: &[u32], n: usize) -> Vec<Vec<u32>> {
    m.reset();
    let mut logits = m.prefill(ids).unwrap();
    let (mut out, mut carry) = (vec![], None::<(u32, Vec<f32>)>);
    for _ in 0..n {
        let next = argmax(&logits) as u32;
        out.push(logits.iter().map(|x| x.to_bits()).collect());
        logits = match carry.take() {
            Some((d, after)) if d == next => { m.accept(); after }
            Some(_) => m.rollback(Some(next)).unwrap(),
            None => match m.draft(next) {
                Some(d) => { let (now, after) = m.verify(next, d).unwrap(); carry = Some((d, after)); now }
                None => m.step(next).unwrap(),
            },
        };
    }
    out.push(logits.iter().map(|x| x.to_bits()).collect());
    if carry.is_some() { m.rollback(None).unwrap(); }
    out
}

fn fast() -> bool { std::env::var("STRATA_NEMO_FAST").as_deref() == Ok("1") }

fn repeats(g: &Gguf, head: Option<&Gguf>) {
    mat::dev_set_margin_mb(&[3000]);
    // As `--ctx 16384`: in fast mode the K/V rows of the whole context come before the experts.
    rusting_strata::CTX.store(16384, std::sync::atomic::Ordering::Relaxed);
    let tok = Tokenizer::from_gguf(g).unwrap();
    let mut m = NemoModel::new(g).unwrap();
    if let Some(h) = head { m.attach_mtp(h).unwrap(); }
    // As `serve` with STRATA_WARMUP=0: no prompt has filled the cache.
    m.hold_experts();
    let slots = mat::dev_info().map(|d| d.1);
    eprintln!("device: {:?}, drafts: {}", mat::dev_info(), head.is_some());
    // One prompt below the chunk path's 48 tokens, one above, one past the 2048 keys of the device's attention caches,
    // and another text between the repeats.
    let text = "The harbour master lists the repairs in order of cost, and the keeper writes down the weather. ";
    let short = tok.encode("Why is the sky blue?").unwrap();
    let long = tok.encode(&text.repeat(12)).unwrap();
    let past = tok.encode(&text.repeat(130)).unwrap();
    let other = tok.encode("Schreibe ein kurzes Gedicht über den Winter in Hamburg.").unwrap();
    assert!(short.len() < 48 && long.len() >= 48 && past.len() > 2048);
    let prompts = [&short, &long, &past];
    let first = prompts.map(|ids| run(&mut m, ids, 48));
    // Fast mode's K/V rows on the card grow with a prompt past the indexer's 2,048 keys: that must not cost an expert its slot.
    let grown: Vec<u32> = long.iter().copied().cycle().take(12_000).collect();
    for round in 0..2 {
        run(&mut m, if round == 1 && fast() { &grown } else { &other }, 48);
        for (ids, want) in prompts.into_iter().zip(&first) {
            let got = run(&mut m, ids, 48);
            let at = got.iter().zip(want).position(|(a, b)| a != b);
            assert_eq!(at, None, "round {round}, {} prompt tokens: the logits differ from this step on", ids.len());
        }
    }
    assert_eq!(mat::dev_info().map(|d| d.1), slots, "an expert was uploaded after the placement was settled");
    if head.is_some() {
        let (n, ok) = m.drafts();
        eprintln!("drafts accepted {ok}/{n}");
        assert!(ok > 0 && ok < n, "the runs must cover accepted and rejected drafts: {ok} of {n}");
    }
}

#[test]
fn a_repeated_prompt_gives_the_same_logits_with_fixed_experts() {
    let Some(path) = std::env::var_os("STRATA_NEMOCHONK_MODEL").map(std::path::PathBuf::from) else {
        eprintln!("SKIPPED: set STRATA_NEMOCHONK_MODEL to a NemoChonk Nano GGUF");
        return;
    };
    // SAFETY: the only test of this binary, before any thread reads the environment.
    unsafe {
        std::env::set_var("STRATA_FIXED_EXPERTS", "1");
        // Every guess of the head is a draft here, however unsure, so that some are rejected.
        std::env::set_var("STRATA_NEMO_MTP_MIN_P", "0");
    }
    chat::gpu_defaults();
    // With STRATA_NEMO_FAST=1 on Vulkan also as `--arena`: a prompt then borrows the experts' slots and gives them back. The
    // arena takes the experts out of the file, so each model opens it anew.
    let open = || Gguf::open_with_moe_options(&path, MoeOptions { arena: fast(), arena_moves: fast(), ..Default::default() }).unwrap();
    repeats(&open(), None);
    mat::dev_free();
    let g = open();
    let beside = path.with_file_name(format!("mtp-{}", path.file_name().unwrap().to_str().unwrap()));
    if g.tensors.keys().any(|k| k.ends_with(".nextn.eh_proj.weight")) {
        repeats(&g, Some(&g));
    } else if beside.exists() {
        repeats(&g, Some(&Gguf::open(&beside).unwrap()));
    } else {
        eprintln!("SKIPPED the runs with drafts: no MTP head in {} and no {}", path.display(), beside.display());
    }
}
