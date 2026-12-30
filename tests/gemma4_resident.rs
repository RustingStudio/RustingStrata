//! Gemma 4 resident decode (`STRATA_G4_RESIDENT=1`) against the host forward on the same tokens.
mod common;

use rusting_strata::gemma4::forward::Gemma4Model;
use rusting_strata::gguf::Gguf;

/// The 26B-A4B file `STRATA_GEMMA4_26B` names; skipped without it.
fn gemma4_path() -> Option<std::path::PathBuf> {
    let p = std::env::var_os("STRATA_GEMMA4_26B").map(std::path::PathBuf::from).filter(|p| p.exists());
    if p.is_none() { eprintln!("SKIP: STRATA_GEMMA4_26B names no Gemma 4 26B file"); }
    p
}

fn top(l: &[f32], k: usize) -> Vec<usize> {
    let mut i: Vec<usize> = (0..l.len()).collect();
    i.sort_unstable_by(|&a, &b| l[b].total_cmp(&l[a]));
    i.truncate(k);
    i
}

/// A fixed text: the host forward gives the logits of every position one token at a time; the resident model takes
/// all but the last 4 tokens as a batched prefill (or one token at a time) and the rest one token at a time. The
/// two are different arithmetic (host: CPU dots; resident: int8 and f16 kernels), so the logits are compared by
/// cosine (>= 0.99; 0.995 and up on the 26B) and not by argmax, which flips at near ties, or by the largest
/// difference, which sits on the soft-capped tail. The numbers are printed.
#[test]
fn resident_logits_match_host_on_a_fixed_sequence() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let g = Gguf::open(&path).unwrap();
    // All layers by default; `STRATA_G4_TEST_LAYERS` runs fewer on a card that cannot hold them.
    let _layers = std::env::var("STRATA_G4_TEST_LAYERS").ok().map(|l| common::EnvVar::set(&lock, "STRATA_G4_LAYERS", Box::leak(l.into_boxed_str())));
    let text = std::env::var("STRATA_G4_TEST_TEXT").unwrap_or("The capital of Germany is Berlin. The capital of France is Paris. The capital of Italy is".into());
    let toks = rusting_strata::tokenizer::Tokenizer::from_gguf(&g).unwrap().encode_special(&text, true).unwrap();
    assert!(toks.len() >= 5, "STRATA_G4_TEST_TEXT needs at least five tokens for prefill and four decode steps");
    let np = toks.len() - 4;
    eprintln!("tokens: {toks:?}");

    let host: Vec<Vec<f32>> = {
        let mut m = Gemma4Model::new(&g).unwrap();
        toks.iter().map(|&t| m.step(t)).collect()
    };
    // Resident: all but the last 4 tokens as one batched prefill (`chunked`), or every token on the one-token path.
    let resident = |chunked: bool| -> Vec<Vec<f32>> {
        let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
        let _ck = common::EnvVar::set(&lock, "STRATA_G4_CHUNK", if chunked { "256" } else { "1" });
        let mut m = Gemma4Model::new(&g).unwrap();
        let mut out = vec![m.prefill(&toks[..np])];
        out.extend(toks[np..].iter().map(|&t| m.step(t)));
        out
    };
    let mut bad = vec![];
    for (name, res) in [("batched prefill", resident(true)), ("token by token", resident(false))] {
        // `res[i]` is the logits at position np - 1 + i.
        for (i, r) in res.iter().enumerate() {
            let h = &host[np - 1 + i];
            assert_eq!(h.len(), r.len());
            let scale = h.iter().fold(0f32, |m, v| m.max(v.abs()));
            let diff = h.iter().zip(r).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            let (th, tr) = (top(h, 5), top(r, 5));
            let n = h.len() as f32;
            let mean = h.iter().zip(r).map(|(a, b)| (a - b).abs()).sum::<f32>() / n;
            let (dot, nh, nr) = h.iter().zip(r).fold((0f64, 0f64, 0f64), |(d, a2, b2), (&a, &b)| (d + (a * b) as f64, a2 + (a * a) as f64, b2 + (b * b) as f64));
            let rank = r.iter().filter(|&&v| v > r[th[0]]).count();
            let cos = dot / (nh.sqrt() * nr.sqrt());
            eprintln!("{name}, pos {}: max |dlogit| {diff:.4} mean {mean:.4} cos {cos:.5} (scale {scale:.2}), host argmax is resident rank {rank}, top5 host {th:?} resident {tr:?}", np - 1 + i);
            if cos < 0.99 { bad.push(format!("{name}, pos {}: cosine {cos:.5}, max |dlogit| {diff} at scale {scale}", np - 1 + i)); }
        }
    }
    assert!(bad.is_empty(), "resident logits differ from the host:\n{}", bad.join("\n"));
}

/// (cosine, relative L2) of `b` against `a`.
fn near(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let (dot, na, nb, dd) = a.iter().zip(b).fold((0f64, 0f64, 0f64, 0f64), |(d, x, y, e), (&a, &b)| {
        let (a, b) = (a as f64, b as f64);
        (d + a * b, x + a * a, y + b * b, e + (a - b) * (a - b))
    });
    (dot / (na.sqrt() * nb.sqrt()), (dd / na).sqrt())
}

/// Prints how far the rows `got` are from the single steps `want` and fails below the cosine the other tests use.
fn check_rows(name: &str, want: &[Vec<f32>], got: &[Vec<f32>]) {
    assert_eq!(want.len(), got.len());
    let d: Vec<_> = want.iter().zip(got).map(|(a, b)| near(a, b)).collect();
    let same = want.iter().zip(got).filter(|(a, b)| top(a, 1) == top(b, 1)).count();
    let bits = want.iter().zip(got).filter(|(a, b)| a == b).count();
    let (cos, l2) = d.iter().fold((1f64, 0f64), |(c, l), d| (c.min(d.0), l.max(d.1)));
    let mean = d.iter().map(|d| d.1).sum::<f64>() / d.len() as f64;
    eprintln!("{name}: {} rows, min cos {cos:.6}, relative L2 mean {mean:.5} max {l2:.5}, top-1 equal {same}, bits equal {bits}", d.len());
    assert!(cos >= 0.99, "{name}: cosine {cos:.5}");
}

/// Text of the repository, long enough to pass the sliding window.
fn long_text(g: &Gguf, n: usize) -> Vec<u32> {
    let mut t = rusting_strata::tokenizer::Tokenizer::from_gguf(g).unwrap().encode_special(include_str!("../README.md"), true).unwrap();
    assert!(t.len() >= n, "README.md is only {} tokens", t.len());
    t.truncate(n);
    t
}

/// The placements (layers, MB of expert slots) the multi-row tests run on: every expert of 12 layers in VRAM, most of
/// them on the CPU, and the whole model with about a fifth of them in VRAM.
const PLACEMENTS: [(&str, &str, &str); 3] = [("all in VRAM", "12", "8000"), ("mostly CPU", "12", "400"), ("whole model", "30", "3000")];

/// Steps of 2, 3 and 4 rows give the logits of the same tokens fed one at a time, and a row does not see the rows
/// after it: another last token leaves the rows before it bit for bit.
#[test]
fn rows_of_a_step_match_single_steps() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let g = Gguf::open(&path).unwrap();
    let toks = long_text(&g, 64 + 24);
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    let _swaps = common::EnvVar::set(&lock, "STRATA_ADAPT_SWAPS", "0");
    for (name, layers, mb) in PLACEMENTS {
        let _layers = common::EnvVar::set(&lock, "STRATA_G4_LAYERS", layers);
        let _mb = common::EnvVar::set(&lock, "STRATA_EXPERT_MB", mb);
        let mut m = Gemma4Model::new(&g).unwrap();
        let mut run = |t: usize| -> Vec<Vec<f32>> {
            m.reset();
            m.prefill(&toks[..64]);
            toks[64..].chunks(t).flat_map(|c| if t == 1 { vec![m.step(c[0])] } else { m.step_rows(c) }).collect()
        };
        let single = run(1);
        for t in [2, 3, 4] { check_rows(&format!("{name}, {t} rows"), &single, &run(t)); }
        m.reset();
        m.prefill(&toks[..64]);
        let a = m.step_rows(&toks[64..67]);
        m.rewind(3);
        let b = m.step_rows(&[toks[64], toks[65], toks[80]]);
        assert!(a[0] == b[0] && a[1] == b[1], "{name}: a row saw the row after it");
        assert!(a[2] != b[2], "{name}: the last row ignores its token");
        let [hits, misses, _] = m.resident_stats().unwrap();
        // with every expert in a slot there is no worker, and nothing is counted
        eprintln!("{name}: {hits} picks in VRAM, {misses} on the CPU");
        assert_eq!(misses > 0, name != "all in VRAM", "{name}: {misses} picks on the CPU");
    }
}

/// Steps of three rows whose last two are wrong, rewound, give the logits of single steps, also when the rejected
/// step is the one that compacts the sliding-window caches (1408 rows at the default prefill chunk).
#[test]
fn rejected_rows_leave_no_trace_across_a_compaction() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let g = Gguf::open(&path).unwrap();
    let (np, n) = (1400, 1424);
    let toks = long_text(&g, n);
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    let _swaps = common::EnvVar::set(&lock, "STRATA_ADAPT_SWAPS", "0");
    for (name, layers, mb) in PLACEMENTS {
        let _layers = common::EnvVar::set(&lock, "STRATA_G4_LAYERS", layers);
        let _mb = common::EnvVar::set(&lock, "STRATA_EXPERT_MB", mb);
        let mut m = Gemma4Model::new(&g).unwrap();
        m.prefill(&toks[..np]);
        let single: Vec<_> = toks[np..].iter().map(|&t| m.step(t)).collect();
        m.reset();
        m.prefill(&toks[..np]);
        let kept: Vec<_> = toks[np..].chunks(3).flat_map(|c| m.step_rows(c)).collect();
        check_rows(&format!("{name}, 3 rows over the compaction"), &single, &kept);
        m.reset();
        m.prefill(&toks[..np]);
        let mut rejected = vec![];
        for &t in &toks[np..] {
            rejected.push(m.step_rows(&[t, toks[5], toks[9]]).swap_remove(0));
            m.rewind(2);
        }
        check_rows(&format!("{name}, 2 of 3 rows rejected each step"), &single, &rejected);
    }
}

/// A combine that gives up waiting for the CPU worker (Vulkan) reruns the whole step: the logits keep their bits.
#[test]
fn a_rerun_step_keeps_its_bits() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let g = Gguf::open(&path).unwrap();
    let toks = long_text(&g, 32 + 24);
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    let _swaps = common::EnvVar::set(&lock, "STRATA_ADAPT_SWAPS", "0");
    let _layers = common::EnvVar::set(&lock, "STRATA_G4_LAYERS", "6");
    let _mb = common::EnvVar::set(&lock, "STRATA_EXPERT_MB", "200");
    // Both models before either runs: one that ends saves its expert profile, which would move the other's experts.
    let quick = Gemma4Model::new(&g).unwrap();
    let _delay = common::EnvVar::set(&lock, "STRATA_TEST_WORKER_DELAY", "1500");
    let slow = Gemma4Model::new(&g).unwrap();
    let run = |mut m: Gemma4Model| {
        m.prefill(&toks[..32]);
        let out: Vec<_> = toks[32..].chunks(3).flat_map(|c| m.step_rows(c)).collect();
        (out, m.resident_stats().unwrap()[2], m.resident_backend())
    };
    let (want, none, _) = run(quick);
    assert_eq!(none, 0, "a step reran without a delay");
    let (got, reruns, backend) = run(slow);
    eprintln!("{reruns} reruns on {backend:?}");
    if backend == Some("vulkan") { assert!(reruns > 0, "no combine gave up"); }
    assert!(want == got, "a rerun step changed its logits");
}

/// The MTP drafter next to the target file, or None (skipped).
fn drafter(target: &std::path::Path) -> Option<Gguf> {
    let p = target.with_file_name("mtp-gemma-4-26B-A4B-it-Q8_0.gguf");
    if !p.exists() { eprintln!("SKIP: no {} next to the Gemma 4 26B file", p.display()); return None; }
    Some(Gguf::open(&p).unwrap())
}

/// The drafts at every position of two fixed texts against llama.cpp's (`fixtures/gemma4_mtp.txt`). The target's K/V and
/// output row differ from llama.cpp's by the few percent the resident decode does, so the first draft is compared by
/// its agreement and its probability, not by bits; the second only where both chains start with the same draft. The
/// second text passes the sliding window and its compaction.
#[test]
fn drafts_match_llama_cpp() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let Some(dg) = drafter(&path) else { return };
    let g = Gguf::open(&path).unwrap();
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    let _swaps = common::EnvVar::set(&lock, "STRATA_ADAPT_SWAPS", "0");
    let _mb = common::EnvVar::set(&lock, "STRATA_EXPERT_MB", "5000");
    let mut m = Gemma4Model::with_mtp(&g, Some((&dg, 2))).unwrap();
    for text in include_str!("fixtures/gemma4_mtp.txt").split("\ntext ").skip(1) {
        let mut lines = text.lines();
        let (name, np) = lines.next().unwrap().split_once(' ').unwrap();
        let np: usize = np.parse().unwrap();
        let ids: Vec<u32> = lines.next().unwrap().split(' ').skip(1).map(|t| t.parse().unwrap()).collect();
        let want: Vec<Vec<(u32, f32)>> = lines.map(|l| l.split(' ').skip(3).map(|t| {
            let (i, v) = t.split_once(':').unwrap();
            (i.parse().unwrap(), v.parse().unwrap())
        }).collect()).collect();
        m.reset();
        m.prefill(&ids[..np]);
        // per draft of the chain: compared, same top 1, and the summed and largest difference in probability
        let mut s = [(0usize, 0usize, 0f32, 0f32); 2];
        let mut dl = (0f64, 0usize);
        for (w, &id) in want.chunks(2).zip(&ids[np..]) {
            let got = m.draft(id, 2, &mut |_, _| true);
            assert_eq!(got.len(), 2);
            for (k, (w, got)) in w.iter().zip(&got).enumerate() {
                let d = (Gemma4Model::draft_prob(w) - Gemma4Model::draft_prob(got)).abs();
                s[k] = (s[k].0 + 1, s[k].1 + (w[0].0 == got[0].0) as usize, s[k].2 + d, s[k].3.max(d));
                for a in w { if let Some(b) = got.iter().find(|b| b.0 == a.0) { dl = (dl.0 + (a.1 - b.1).abs() as f64, dl.1 + 1); } }
                if w[0].0 != got[0].0 { break; }
            }
            m.step(id);
        }
        for (k, (n, same, sum, max)) in s.iter().enumerate() {
            eprintln!("{name}, draft {}: top 1 as llama.cpp's {same}/{n}, |dp| mean {:.4} max {max:.4}", k + 1, sum / *n as f32);
            assert!(*same as f32 >= 0.9 * *n as f32, "{name}, draft {}: only {same} of {n} agree", k + 1);
            assert!(sum / (*n as f32) < 0.05, "{name}, draft {}: mean |dp| {}", k + 1, sum / *n as f32);
        }
        eprintln!("{name}: mean |dlogit| of the shared top-10 candidates {:.4}", dl.0 / dl.1 as f64);
    }
}

/// Greedy text with 1, 2 and 3 drafts a step is the text without drafts, for a reply that ends by itself, one cut in
/// the middle of a run of drafts, and one that starts next to the sliding-window compaction; the model has been fed the
/// same tokens after it.
#[test]
fn drafts_leave_the_greedy_text() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let Some(dg) = drafter(&path) else { return };
    let g = Gguf::open(&path).unwrap();
    let tok = rusting_strata::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let stop = [tok.token_id("<turn|>").unwrap()];
    let chat = |p: &str| tok.encode_special(&rusting_strata::gemma4::chat_prompt(&[("user", p)], false), true).unwrap();
    let cases = [
        ("ends by itself", chat("Name the three primary colours, one per line."), 100),
        ("cut", chat("Write a Python function that reverses a linked list, with a docstring."), 67),
        ("compaction", long_text(&g, 1400), 40),
    ];
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    let _swaps = common::EnvVar::set(&lock, "STRATA_ADAPT_SWAPS", "0");
    let _mb = common::EnvVar::set(&lock, "STRATA_EXPERT_MB", "3000");
    // One model for all: its experts stay where they are.
    let mut m = Gemma4Model::with_mtp(&g, Some((&dg, 3))).unwrap();
    let mut run = |k: usize| -> Vec<(Vec<u32>, &str, Vec<u32>)> {
        m.set_mtp(k);
        cases.iter().map(|(name, ids, n)| {
            m.reset();
            let d0 = m.drafts();
            let logits = m.prefill(ids);
            let mut out = vec![];
            let done = rusting_strata::gemma4::greedy_run(&mut m, &mut None, logits, &stop, *n, &mut |t| { out.push(t); true });
            let d = m.drafts();
            eprintln!("{name}, {k} drafts: {} tokens, {done}, accepted {}/{}", out.len(), d.1 - d0.1, d.0 - d0.0);
            (out, done, m.toks.clone())
        }).collect()
    };
    let want = run(0);
    assert_eq!((want[0].1, want[1].1), ("stop", "length"));
    for k in 1..=3 {
        for ((name, ..), (w, got)) in cases.iter().zip(want.iter().zip(run(k))) {
            assert!(w.0 == got.0, "{name}, {k} drafts: another text, from token {:?} on", w.0.iter().zip(&got.0).position(|(a, b)| a != b));
            assert!(w.1 == got.1 && w.2 == got.2, "{name}, {k} drafts: the model was fed other tokens");
        }
    }
}

/// temp 0 through `decode_turn` — the sampler path `generate` and `chat` decode with — is the text of the run without
/// drafts also with 1, 2 and 3 drafts a step, and the model has been fed the same tokens after it.
#[test]
fn temp0_is_the_text_with_drafts_on_and_off() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let Some(dg) = drafter(&path) else { return };
    let g = Gguf::open(&path).unwrap();
    let tok = rusting_strata::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let stop = [tok.token_id("<turn|>").unwrap()];
    let chat = |p: &str| tok.encode_special(&rusting_strata::gemma4::chat_prompt(&[("user", p)], false), true).unwrap();
    let cases = [
        ("ends by itself", chat("Name the three primary colours, one per line."), 64),
        ("cut", chat("Write a Python function that reverses a linked list, with a docstring."), 48),
    ];
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    let _swaps = common::EnvVar::set(&lock, "STRATA_ADAPT_SWAPS", "0");
    let _mb = common::EnvVar::set(&lock, "STRATA_EXPERT_MB", "3000");
    // One model for all: its experts stay where they are.
    let mut m = Gemma4Model::with_mtp(&g, Some((&dg, 3))).unwrap();
    let mut run = |k: usize| -> Vec<(Vec<u32>, &str, Vec<u32>)> {
        m.set_mtp(k);
        cases.iter().map(|(name, ids, n)| {
            m.reset();
            let logits = m.prefill(ids);
            let mut smp = rusting_strata::ops::Sampler::greedy();
            let (out, done) = rusting_strata::gemma4::decode_turn(&tok, &mut m, &stop, &mut smp, logits, *n, &mut |_| true);
            eprintln!("{name}, {k} drafts: {} tokens, {done}", out.len());
            (out, done, m.toks.clone())
        }).collect()
    };
    let want = run(0);
    assert_eq!((want[0].1, want[1].1), ("stop", "length"));
    for k in 1..=3 {
        for ((name, ..), (w, got)) in cases.iter().zip(want.iter().zip(run(k))) {
            assert!(w.0 == got.0, "{name}, {k} drafts: another text, from token {:?} on", w.0.iter().zip(&got.0).position(|(a, b)| a != b));
            assert!(w.1 == got.1 && w.2 == got.2, "{name}, {k} drafts: the model was fed other tokens");
        }
    }
}

/// A sampled reply replays: with the seed fixed, a second run after `reset` gives the tokens of the first also with
/// the drafts off, and another seed another text.
#[test]
fn a_seed_reproduces_a_sampled_reply() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let Some(dg) = drafter(&path) else { return };
    let g = Gguf::open(&path).unwrap();
    let tok = rusting_strata::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let stop = [tok.token_id("<turn|>").unwrap()];
    let ids = tok.encode_special(&rusting_strata::gemma4::chat_prompt(&[("user", "Write a short poem about the sea.")], false), true).unwrap();
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    let _swaps = common::EnvVar::set(&lock, "STRATA_ADAPT_SWAPS", "0");
    let _mb = common::EnvVar::set(&lock, "STRATA_EXPERT_MB", "3000");
    let mut m = Gemma4Model::with_mtp(&g, Some((&dg, 2))).unwrap();
    let mut run = |k: usize, seed: u64| -> Vec<u32> {
        m.set_mtp(k);
        m.reset();
        let logits = m.prefill(&ids);
        let mut smp = rusting_strata::ops::Sampler { temp: 0.9, top_k: 40, top_p: 0.95,
            rng: rusting_strata::ops::seed(Some(seed)), ..rusting_strata::ops::Sampler::greedy() };
        let (out, done) = rusting_strata::gemma4::decode_turn(&tok, &mut m, &stop, &mut smp, logits, 64, &mut |_| true);
        eprintln!("drafts {k}, seed {seed}: {} tokens, {done}", out.len());
        out
    };
    let want = run(2, 2026);
    assert_eq!(run(2, 2026), want, "the same seed gave another text after a reset");
    let off = run(0, 2026);
    eprintln!("drafts off shares {} tokens with the run of drafts", want.iter().zip(&off).take_while(|(a, b)| a == b).count());
    assert_ne!(run(2, 7), want, "another seed gave the same text");
}

/// Rejected rows do not reach the drafter: after steps whose drafts were wrong, over the compaction of the sliding-window
/// caches, its candidates have the bits of a run that never fed them.
#[test]
fn a_rejection_leaves_the_next_draft() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let Some(dg) = drafter(&path) else { return };
    let g = Gguf::open(&path).unwrap();
    let toks = long_text(&g, 1424);
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    let _swaps = common::EnvVar::set(&lock, "STRATA_ADAPT_SWAPS", "0");
    let _mb = common::EnvVar::set(&lock, "STRATA_EXPERT_MB", "3000");
    let mut m = Gemma4Model::with_mtp(&g, Some((&dg, 2))).unwrap();
    let mut run = |wrong: bool| -> Vec<Vec<Vec<(u32, f32)>>> {
        m.reset();
        m.prefill(&toks[..1400]);
        toks[1400..].iter().map(|&t| {
            let d = m.draft(t, 2, &mut |_, _| true);
            if wrong { m.step_rows(&[t, toks[5], toks[9]]); m.rewind(2); } else { m.step(t); }
            d
        }).collect()
    };
    let (want, got) = (run(false), run(true));
    assert!(want.iter().all(|d| d.len() == 2));
    assert!(want == got, "a rejected row changed a draft");
}

/// Greedy decode speed without drafts and with 1 and 2 a step on six prompts, three rounds of one load an arm in rotated
/// order. The arm without drafts does not load the drafter, so the others pay for it with expert slots. The expert
/// profile must be write-protected, so that every load starts on the same one. Prints a line a reply.
#[test]
#[ignore = "a measurement, run by hand on an idle card"]
fn time_drafts() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let Some(dg) = drafter(&path) else { return };
    let g = Gguf::open(&path).unwrap();
    let tok = rusting_strata::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let stop = [tok.token_id("<turn|>").unwrap()];
    let src: Vec<&str> = include_str!("../src/ngram.rs").split('\n').take(75).collect();
    let prompts = [
        ("prose", "Explain how a sourdough starter works and why it can fail, in about 300 words.".to_string(), 320),
        ("german", "Schreibe eine kurze Geschichte ueber einen Leuchtturmwaerter, der ein fremdes Signal empfaengt. Etwa 300 Woerter.".into(), 320),
        ("code", "Write a Python class implementing an LRU cache with a TTL per entry, with type hints and docstrings, plus three pytest tests.".into(), 320),
        ("reason", "A tank fills through pipe A in 6 hours and pipe B in 4 hours, while drain C empties it in 12 hours. All are open. How long until it is full? Then discuss what changes if C opens only after one hour.".into(), 320),
        ("edit", format!("Repeat this Rust code exactly, but rename every local variable called `n` to `count`. Output only the code.\n\n{}", src.join("\n")), 1024),
        ("reemit", format!("Repeat this Rust code exactly, adding one comment line at the very top. Output only the code.\n\n{}", src.join("\n")), 1024),
    ];
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    let mut first: Vec<Vec<u32>> = vec![];
    for round in 0..3 {
        for j in 0..3 {
            let k = (round + j) % 3;
            let mut m = Gemma4Model::with_mtp(&g, (k > 0).then_some((&dg, k))).unwrap();
            // the first use of a row count makes its pipelines
            m.prefill(&[2, 818, 5279, 529]);
            for t in 1..=k + 1 { m.step_rows(&[9405, 563, 15687][..t]); }
            m.draft(818, k, &mut |_, _| true);
            for (i, (name, p, n)) in prompts.iter().enumerate() {
                let ids = tok.encode_special(&rusting_strata::gemma4::chat_prompt(&[("user", p.as_str())], false), true).unwrap();
                m.reset();
                let logits = m.prefill(&ids);
                let ([h0, m0, _], d0) = (m.resident_stats().unwrap(), m.drafts());
                let mut out = vec![];
                let t0 = std::time::Instant::now();
                rusting_strata::gemma4::greedy_run(&mut m, &mut None, logits, &stop, *n, &mut |t| { out.push(t); true });
                let s = t0.elapsed().as_secs_f64();
                let ([h, mi, _], d) = (m.resident_stats().unwrap(), m.drafts());
                if first.len() <= i { first.push(out.clone()); }
                let same = first[i].iter().zip(&out).take_while(|(a, b)| a == b).count();
                eprintln!("TIME round {round} drafts {k} {name}: {:.2} tok/s over {} tokens, accepted {}/{}, {:.2}% of the picks in VRAM, text as the first run's for {same} tokens",
                    out.len() as f64 / s, out.len(), d.1 - d0.1, d.0 - d0.0, 100.0 * (h - h0) as f64 / (h - h0 + mi - m0).max(1) as f64);
            }
        }
    }
}

/// Milliseconds a step at 1, 2 and 3 rows of real text (`STRATA_G4_TEST_TEXT`), the same span each pass, in rotated
/// order. Every pass loads the model again: with the expert profile write-protected all of them start on the same
/// placement, which then follows the text as in a decode. Prints a line a pass.
#[test]
#[ignore = "a measurement, run by hand on an idle card"]
fn time_steps_of_1_2_and_3_rows() {
    let lock = common::gpu_lock();
    let Some(path) = gemma4_path() else { return };
    let g = Gguf::open(&path).unwrap();
    let text = std::env::var("STRATA_G4_TEST_TEXT").expect("STRATA_G4_TEST_TEXT holds the text");
    let toks = rusting_strata::tokenizer::Tokenizer::from_gguf(&g).unwrap().encode_special(&text, true).unwrap();
    let np = 48;
    let span = &toks[np..np + (toks.len() - np) / 6 * 6];
    let _on = common::EnvVar::set(&lock, "STRATA_G4_RESIDENT", "1");
    for pass in 0..5 {
        for j in 0..3 {
            let t = (pass + j) % 3 + 1;
            let mut m = Gemma4Model::new(&g).unwrap();
            m.prefill(&toks[..np]);
            // the first use of a row count makes its pipelines
            m.step_rows(&span[..t]);
            m.rewind(t);
            let [h0, m0, r0] = m.resident_stats().unwrap();
            let t0 = std::time::Instant::now();
            for c in span.chunks(t) { std::hint::black_box(m.step_rows(c)); }
            let ms = t0.elapsed().as_secs_f64() * 1e3;
            let [h, mi, r] = m.resident_stats().unwrap();
            let steps = span.len() / t;
            eprintln!("TIME pass {pass} t {t}: {:.3} ms a step over {steps} steps, {:.2}% of the picks in VRAM, {} reruns",
                ms / steps as f64, 100.0 * (h - h0) as f64 / (h - h0 + mi - m0).max(1) as f64, r - r0);
        }
    }
}
