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
