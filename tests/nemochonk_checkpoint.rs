//! NemoChonk Nano's `checkpoint` and `restore` (the prompt cache of `serve`) on the real model, gated by
//! STRATA_NEMOCHONK_MODEL (path to the GGUF); skips when unset. Runs on the GPU path when it opens (`STRATA_DS_GPU=1`,
//! `STRATA_DS_BACKEND=vulkan`; `STRATA_NEMO_ARENA=1` loads with the host-visible expert arena, as `--arena`).
//! A prompt, a checkpoint, decode tokens, a restore and a continuation must give the logits of the continuation read
//! on from the checkpoint directly and the ones of the same pieces read afresh, bit for bit; the prompt read whole is
//! reported beside it. The expert cache stays as filled first (`STRATA_NEMO_NOADMIT`, see `restore_continues_as_afresh`).
use rusting_strata::{gguf::Gguf, nemochonk::forward::NemoModel};

fn argmax(v: &[f32]) -> usize { v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 }

/// Ordinary text tokens of a fixed pattern.
fn toks(n: usize, seed: usize) -> Vec<u32> { (0..n).map(|i| (1000 + (i * 7919 + seed * 104729 + i / 13) % 60000) as u32).collect() }

/// After `a` (and one decode token when `step`), a checkpoint and `b` read on from there; then a restore, 16 greedy
/// decode tokens, a restore again and `b`; then `a`, (the token,) `b` afresh in the same pieces, and read whole.
/// Returns the logits after `b` those four ways: restored, read on, afresh, whole.
fn round(m: &mut NemoModel, a: &[u32], step: bool, b: &[u32]) -> [Vec<f32>; 4] {
    m.reset();
    let mut l = m.prefill(a).unwrap();
    let mut first = vec![];
    if step { first.push(argmax(&l) as u32); l = m.step(first[0]).unwrap(); }
    let t = std::time::Instant::now();
    let ck = m.checkpoint();
    eprintln!("checkpoint after {} tokens: {:.1} ms", ck.toks.len(), t.elapsed().as_secs_f64() * 1e3);
    let on = m.prefill(b).unwrap();
    m.restore(&ck);
    for _ in 0..16 { l = m.step(argmax(&l) as u32).unwrap(); }
    let t = std::time::Instant::now();
    m.restore(&ck);
    eprintln!("restore: {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
    let got = m.prefill(b).unwrap();
    m.reset();
    m.prefill(a).unwrap();
    if step { m.step(first[0]).unwrap(); }
    let fresh = m.prefill(b).unwrap();
    m.reset();
    let whole = m.prefill(&[a, &first, b].concat()).unwrap();
    [got, on, fresh, whole]
}

#[test]
fn restore_continues_as_afresh() {
    let Ok(p) = std::env::var("STRATA_NEMOCHONK_MODEL") else { return eprintln!("STRATA_NEMOCHONK_MODEL unset, skipping") };
    // Without the borrowed expert cache (no `--arena`), a prompt chunk's experts in VRAM, those streamed through the
    // slots and those on the CPU add up in an order that follows the expert cache, and decode tokens admit experts to
    // it: the same tokens read twice from the same state then differ in the last bits, with or without a restore
    // between them, and a decode token's routed experts run on the card or the CPU as the cache has them. Held as
    // filled first, the cache leaves only the restore to compare.
    unsafe { std::env::set_var("STRATA_NEMO_NOADMIT", "1") };
    let arena = std::env::var_os("STRATA_NEMO_ARENA").is_some();
    // With it a short chunk splits the experts it misses between the card and the CPU by the times it measured, so the
    // same chunk read twice rounds differently as well: all of them on the card.
    if arena { unsafe { std::env::set_var("STRATA_NEMO_CPUMIN", "0") }; }
    let g = Gguf::open_with_moe_options(std::path::Path::new(&p), rusting_strata::gguf::MoeOptions { arena, ..Default::default() }).unwrap();
    rusting_strata::nemochonk::chat::gpu_defaults();
    let mut m = NemoModel::new(&g).unwrap();
    // Decode within the device caches (under 2048 keys), past them on the host path, and a checkpoint taken after a
    // decode token (the rows then in the device caches, not the host's).
    for (name, a, step) in [("1500", toks(1500, 1), false), ("3000", toks(3000, 2), false), ("1500+step", toks(1500, 3), true)] {
        let b = toks(300, 9);
        let [got, on, fresh, whole] = round(&mut m, &a, step, &b);
        let diff = |x: &[f32], y: &[f32]| (x.iter().zip(y).filter(|(a, b)| a.to_bits() != b.to_bits()).count(), x.iter().zip(y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max));
        let range = whole.iter().cloned().fold(f32::MIN, f32::max) - whole.iter().cloned().fold(f32::MAX, f32::min);
        eprintln!("{name}: (differing logits, max diff) restored vs read on {:?}, vs afresh {:?}, read on vs afresh {:?}, restored vs read whole {:?} of a range {range:.2}; argmax {} {} {}",
            diff(&got, &on), diff(&got, &fresh), diff(&on, &fresh), diff(&got, &whole), argmax(&got), argmax(&fresh), argmax(&whole));
        assert!(got.iter().all(|x| x.is_finite()), "{name}: logits not finite");
        assert_eq!(diff(&got, &on).0, 0, "{name}: the restored continuation differs from the one read on from the checkpoint");
        assert_eq!(diff(&got, &fresh).0, 0, "{name}: the restored continuation differs from the one read afresh");
    }
}
