//! NemoChonk MTP drafting: a model that drafted, was rejected and rolled back, or stopped with a draft
//! pending, must give the logits of a model that never drafted. On a real model, the GGUF
//! `STRATA_NEMOCHONK_GGUF` names; skipped without it. The head is the one in that file, else `mtp-<file name>` next to it.
use rusting_strata::gguf::Gguf;
use rusting_strata::nemochonk::forward::NemoModel;
use rusting_strata::ops::argmax;
use rusting_strata::tokenizer::Tokenizer;

const TEXT: &str = "The capital of Germany is Berlin. The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is";

/// The model, and its head file when the model does not hold the head itself (as `--mtp 1` looks for it).
fn files() -> Option<(Gguf, Option<Gguf>)> {
    let Some(main) = std::env::var_os("STRATA_NEMOCHONK_GGUF").map(std::path::PathBuf::from) else { eprintln!("SKIP: STRATA_NEMOCHONK_GGUF is unset"); return None };
    let g = Gguf::open(&main).unwrap();
    if g.tensors.keys().any(|k| k.ends_with(".nextn.eh_proj.weight")) { eprintln!("the head is in the main file"); return Some((g, None)); }
    let head = main.with_file_name(format!("mtp-{}", main.file_name().unwrap().to_str().unwrap()));
    assert!(head.exists(), "no MTP head in {} and no {}", main.display(), head.display());
    eprintln!("the head is in {}", head.display());
    Some((g, Some(Gguf::open(&head).unwrap())))
}

/// `STRATA_DS_GPU=1 STRATA_DS_BACKEND=vulkan` runs the model on the card (VRAM margin `STRATA_TEST_MARGIN_MB`, 3000
/// by default); otherwise it runs on the host, where the comparison is exact. Returns the tolerance for the logits: the card's own rounding (a chunk against single steps is about 5%), or 1e-5.
fn setup() -> f64 {
    // Every guess of the head is a draft here, however unsure.
    unsafe { std::env::set_var("STRATA_NEMO_MTP_MIN_P", "0") };
    if std::env::var_os("STRATA_DS_GPU").is_some_and(|v| v != "0") {
        let mb = std::env::var("STRATA_TEST_MARGIN_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(3000);
        rusting_strata::deepseek::mat::dev_set_margin_mb(&[mb]);
        0.1
    } else { 1e-5 }
}

fn rel(a: &[f32], b: &[f32]) -> f64 {
    let (n, d) = a.iter().zip(b).fold((0f64, 0f64), |(n, d), (x, y)| (n + ((x - y) as f64).powi(2), d + (*y as f64).powi(2)));
    (n / d.max(1e-30)).sqrt()
}

/// A model with the head attached, fed `ids`: its logits after the last one.
fn fed<'a>(g: &'a Gguf, h: &'a Gguf, ids: &[u32]) -> (NemoModel<'a>, Vec<f32>) {
    let mut m = NemoModel::new(g).unwrap();
    m.attach_mtp(h).unwrap();
    let l = m.prefill(ids).unwrap();
    (m, l)
}

/// The draft is forced wrong (a token that is not the model's pick), `verify` runs the trunk over `first` and it, and
/// `rollback(Some(then))` feeds `then` instead. The logits after `then`, and what the model does after (the next draft
/// and `DECODE` ordinary steps), must be those of a model fed `first` and `then` and never asked to draft.
#[test]
fn forced_rejection_then_a_token_matches_a_run_without_drafting() {
    let Some((g, head)) = files() else { return };
    let h = head.as_ref().unwrap_or(&g);
    let tol = setup();
    let text = Tokenizer::from_gguf(&g).unwrap().encode_special(TEXT, true).unwrap();
    // On the card also around the 2048 keys where the attention leaves the device caches: the pair just before, across
    // and after it. The host has one path for all lengths, and takes minutes for these.
    let long: &[usize] = if tol > 1e-5 { &[2046, 2047, 2300] } else { &[] };
    for n in std::iter::once(text.len()).chain(long.iter().copied()) {
        eprintln!("prompt of {n} tokens");
        // The start of the text is cut, not its end, so that every length asks the same question.
        let ids: Vec<u32> = text.iter().copied().cycle().take(n.next_multiple_of(text.len())).skip(n.next_multiple_of(text.len()) - n).collect();
        forced_rejection(&g, h, &ids, tol);
    }
}

/// Tokens decoded without the head after the rejection.
const DECODE: usize = 8;

fn forced_rejection(g: &Gguf, h: &Gguf, ids: &[u32], tol: f64) {
    let (mut a, la) = fed(g, h, ids);
    let first = argmax(&la) as u32;
    let real = a.draft(first).unwrap();
    let wrong = (real + 1) % a.cfg.n_vocab as u32;
    let (after_first, _after_wrong) = a.verify(first, wrong).unwrap();
    let then = argmax(&after_first) as u32;
    assert_ne!(then, wrong, "pick another forced draft: the model's own pick is the one forced");
    let got = a.rollback(Some(then)).unwrap();
    assert_eq!(a.toks.len(), ids.len() + 2);
    assert_eq!(&a.toks[ids.len()..], &[first, then]);

    // The reference: the same two tokens as one chunk (what `rollback` feeds), and one at a time.
    let (mut b, _) = fed(g, h, ids);
    let want = b.prefill(&[first, then]).unwrap();
    let (mut c, _) = fed(g, h, ids);
    c.step(first).unwrap();
    let want1 = c.step(then).unwrap();
    let (e, e1, base) = (rel(&got, &want), rel(&got, &want1), rel(&want, &want1));
    eprintln!("after the rollback: rel err {e:.2e} against the chunk, {e1:.2e} against two steps (the chunk against the two steps: {base:.2e}); argmax {} / {} / {}", argmax(&got), argmax(&want), argmax(&want1));
    assert!(e < tol.max(2.0 * base), "logits after the rollback differ from the run without drafting: {e} (baseline {base})");
    assert_eq!(argmax(&got), argmax(&want));

    // The head's cache must have gone back too: the next draft agrees. Then ordinary decode, several tokens with no
    // draft in between: an error the rollback left in a recurrent state would carry on from token to token.
    let mut x = argmax(&got) as u32;
    let (da, db) = (a.draft(x).unwrap(), b.draft(x).unwrap());
    assert_eq!(da, db, "the draft after the rollback differs from the draft of the run without drafting");
    for k in 1..=DECODE {
        let (sa, sb, sc) = (a.step(x).unwrap(), b.step(x).unwrap(), c.step(x).unwrap());
        // `b` took the two tokens as a chunk and `c` one at a time: neither drafted before them, so their distance is
        // the rounding at this token.
        let (e, base) = (rel(&sa, &sb), rel(&sb, &sc));
        eprintln!("decode step {k}: rel err {e:.2e} (the chunk against the two steps: {base:.2e}), draft {da} / {db}, argmax {} / {}", argmax(&sa), argmax(&sb));
        assert!(e < tol.max(2.0 * base), "decode step {k} after the rollback differs: {e} (baseline {base})");
        x = argmax(&sb) as u32;
    }
    assert_eq!(a.toks, b.toks);
}

/// The reply ends while a draft is pending (`rollback(None)`): the cache holds the prompt and `first`, and the next
/// request, which starts with those tokens, prefills only what follows. Its logits and its first draft must be those
/// of a fresh model prefilled with the whole request.
#[test]
fn stopping_with_a_draft_pending_then_reusing_the_prefix() {
    let Some((g, head)) = files() else { return };
    let h = head.as_ref().unwrap_or(&g);
    let tol = setup();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode_special(TEXT, true).unwrap();
    let more = tok.encode_special(" Madrid. The capital of Portugal is", false).unwrap();

    let (mut a, la) = fed(&g, h, &ids);
    let first = argmax(&la) as u32;
    let d = a.draft(first).unwrap();
    a.verify(first, d).unwrap();
    a.rollback(None).unwrap();
    assert_eq!(a.toks, [ids.clone(), vec![first]].concat(), "the cache after a stop holds the prompt and the last token fed");

    let next: Vec<u32> = [vec![first], more].concat();
    let full: Vec<u32> = [ids.clone(), next.clone()].concat();
    let keep = a.toks.len();
    assert!(full.starts_with(&a.toks));
    let got = a.prefill(&full[keep..]).unwrap();

    let (mut b, want) = fed(&g, h, &full);
    let e = rel(&got, &want);
    eprintln!("reused prefix of {keep} of {}: rel err {e:.2e}, argmax {} / {}", full.len(), argmax(&got), argmax(&want));
    assert!(e < tol.max(1e-4), "logits after reusing the prefix differ from a fresh prefill: {e}");
    assert_eq!(argmax(&got), argmax(&want));
    let x = argmax(&got) as u32;
    assert_eq!(a.draft(x).unwrap(), b.draft(x).unwrap(), "first draft after the reuse differs");
}

/// A server goes back to a checkpoint with a prompt that parts from the last reply there: the head must go back with the
/// trunk. What follows must match a model that never read past the checkpoint.
#[test]
fn a_restored_checkpoint_takes_the_head_back_too() {
    let Some((g, head)) = files() else { return };
    let h = head.as_ref().unwrap_or(&g);
    let tol = setup();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let text = tok.encode_special(TEXT, true).unwrap();
    let more = tok.encode_special(" a country in the south of Europe. Its capital is", false).unwrap();
    // On the card also where its attention rows are in use.
    let long: &[usize] = if tol > 1e-5 { &[2300] } else { &[] };
    for n in std::iter::once(text.len()).chain(long.iter().copied()) {
        let ids: Vec<u32> = text.iter().copied().cycle().take(n).collect();
        let (mut a, la) = fed(&g, h, &ids);
        let at = a.checkpoint();
        let first = argmax(&la) as u32;
        let (mut x, mut drafts) = (first, vec![]);
        for _ in 0..3 {
            let d = a.draft(x).unwrap();
            drafts.push(d);
            let (now, _) = a.verify(x, d).unwrap();
            a.rollback(None).unwrap();
            x = argmax(&now) as u32;
        }
        // The reply ends right after an accepted draft: the head has two rows to catch up with.
        let d = a.draft(x).unwrap();
        a.verify(x, d).unwrap();
        a.accept();
        assert_eq!(a.toks.len(), n + 5);

        a.restore(&at);
        let got = a.prefill(&more).unwrap();
        let (mut b, _) = fed(&g, h, &ids);
        let want = b.prefill(&more).unwrap();
        let e = rel(&got, &want);
        eprintln!("restored at {n}: rel err {e:.2e}, argmax {} / {}", argmax(&got), argmax(&want));
        assert!(e < tol, "logits after the restore differ from a run without the reply: {e}");
        assert_eq!(argmax(&got), argmax(&want));
        let y = argmax(&got) as u32;
        assert_eq!(a.draft(y).unwrap(), b.draft(y).unwrap(), "the draft after the restore differs");

        // The checkpoint's own logits: a draft with nothing read in between.
        a.restore(&at);
        assert_eq!(a.draft(first).unwrap(), drafts[0], "the first draft after the restore differs");
    }
}

/// A model that has run takes no head, and is left without one. After `reset` too on the card: its buffers are open by
/// then, with room for one token.
#[test]
fn a_model_that_has_run_refuses_the_head() {
    let Some((g, head)) = files() else { return };
    let h = head.as_ref().unwrap_or(&g);
    let on_card = setup() > 1e-5;
    let mut m = NemoModel::new(&g).unwrap();
    m.step(1).unwrap();
    assert!(m.attach_mtp(h).is_err());
    assert!(!m.has_mtp());
    m.reset();
    assert_eq!(m.attach_mtp(h).is_err(), on_card);
    assert_eq!(m.has_mtp(), !on_card);
}
