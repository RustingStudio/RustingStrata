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
    let run = || {
        let mut m = Gemma4Model::new(&g).unwrap();
        m.prefill(&toks[..32]);
        let out: Vec<_> = toks[32..].chunks(3).flat_map(|c| m.step_rows(c)).collect();
        (out, m.resident_stats().unwrap()[2], m.resident_backend())
    };
    let (want, none, _) = run();
    assert_eq!(none, 0, "a step reran without a delay");
    let _delay = common::EnvVar::set(&lock, "STRATA_TEST_WORKER_DELAY", "1500");
    let (got, reruns, backend) = run();
    eprintln!("{reruns} reruns on {backend:?}");
    if backend == Some("vulkan") { assert!(reruns > 0, "no combine gave up"); }
    assert!(want == got, "a rerun step changed its logits");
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
