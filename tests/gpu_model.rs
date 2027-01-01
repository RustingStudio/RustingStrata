mod common;
use rusting_strata::{gguf::Gguf, gpu_model::GpuModel, model::{Model, State}, ops, tokenizer::Tokenizer};

/// GPU forward matches the CPU reference per position, with all routed experts on the CPU and with the default placement.
#[test]
fn gpu_forward_matches_cpu_reference() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is").unwrap();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    // The bound is set for the default model. The 30B with its Q2_K experts on the CPU lands 12% of the logit range
    // off at the first token (3% with the experts on the GPU); the argmax still agrees.
    let tol = if common::is_default_model(&p) { 0.05 } else { 0.15 };

    for (margin, (bk, gpu)) in [usize::MAX / 2, 512 << 20].into_iter().flat_map(|mg| common::backends().into_iter().map(move |b| (mg, b))) {
        eprintln!("backend {bk}, margin {margin}");
        let explicit = gpu.moe_explicit_handoff() && m.cfg.is_moe();
        let mut gm = GpuModel::load(&m, gpu, 256, 0, margin, 0).unwrap();
        let fast = gm.expert_fast_path();
        let t0 = std::time::Instant::now();
        for (i, (&t, w)) in ids.iter().zip(&want).enumerate() {
            let got = gm.step(t).unwrap();
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = got.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("pos {i}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(&got), ops::argmax(w));
            // A different argmax is allowed only where the CPU scores the GPU's choice within its own error of the
            // CPU's: Qwen4's first token is a near-tie (CPU gap 0.0004) that HIP and Vulkan resolve differently.
            let (ga, wa) = (ops::argmax(&got), ops::argmax(w));
            assert!(ga == wa || w[ga] >= w[wa] - 2.0 * diff, "pos {i}: argmax {ga} vs CPU {wa} too far in CPU logits");
            assert!(diff <= tol * range, "pos {i}: {diff} vs range {range}");
        }
        if explicit {
            assert_eq!(gm.mailbox_writes.get() == 0, fast, "resident experts bypass the mailbox");
            assert_eq!(gm.mailbox_reads.get() == 0, fast, "partial placement consumes the routes");
            if fast { assert_eq!(gm.misses, 0); }
        }
        eprintln!("{} tokens in {:?} (CPU {:?}), expert hits {} misses {}", ids.len(), t0.elapsed(), gm.cpu_time, gm.hits, gm.misses);
    }
    assert_eq!(tok.decode(&[ops::argmax(want.last().unwrap()) as u32]).unwrap().trim(), "Paris");
}

/// Chunked prefill (several chunks, tail chunk shorter) matches the CPU f32 reference at the last prompt token and at
/// the decode step after it. Token-by-token GPU decode is the yardstick for the error it may have: its int8
/// activations drift further from f32 over a long prompt than the f16 prefill GEMMs do.
#[test]
fn prefill_matches_reference() {
    let _gpu = common::gpu_lock();
    // Place experts in layer order, not from the routing profile that every earlier run rewrites (with it the
    // decode yardstick, and so this test's outcome, depended on what ran before).
    unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let text = "Rust is a multi-paradigm, general-purpose programming language that emphasizes performance, type safety, \
                and concurrency. It enforces memory safety, meaning that all references point to valid memory, without \
                a garbage collector. To simultaneously enforce memory safety and prevent data races, its borrow checker \
                tracks the object lifetime of all references in a program during compilation. Rust was influenced by";
    let ids = tok.encode(text).unwrap();
    assert!(ids.len() > 64, "{} tokens", ids.len());
    let mut st = State::new(&m.cfg);
    let mut cpu = Vec::new();
    for &t in &ids { cpu = m.step(&mut st, t); }
    let next = ops::argmax(&cpu) as u32;
    let cpu2 = m.step(&mut st, next);
    let chunk = std::env::var("CHUNK").map_or(48, |v| v.parse().unwrap());
    // The default model's int8 prefill GEMMs stay within 1.5x its decode error; low-bit models add their own noise.
    let slack = if common::is_default_model(&p) { 1.5 } else { 3.0 };
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        // TU11x's dp4a path also takes IQ2_XS to the int8 GEMM, which int8 tensor cores keep on f16: on a GTX 1660 SUPER
        // the next step's prefill error is 1.64x its decode error (2.20 against 1.34), 1.45x with IQ2_XS on f16 and 1.12x
        // with no int8 GEMM, with the experts in layer order.
        let slack = if gpu.mmq(rusting_strata::quant::GgmlType::IQ2XS) { f32::max(slack, 2.0) } else { slack };
        let mut gm = GpuModel::load(&m, gpu, 512, chunk, 512 << 20, 0).unwrap();
        // Fixed expert placement: adaptive moves change the decode yardstick from run to run (it differed inside the
        // full suite and failed once).
        gm.adapt_every = 0;
        let t0 = std::time::Instant::now();
        let pre = gm.prefill(&ids).unwrap();
        eprintln!("prefill {} tokens in {:?}", ids.len(), t0.elapsed());
        let pre2 = gm.step(next).unwrap();
        gm.reset().unwrap();
        let mut dec = Vec::new();
        for &t in &ids { dec = gm.step(t).unwrap(); }
        let dec2 = gm.step(next).unwrap();
        let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));
        for (name, pf, dc, want) in [("last prompt token", &pre, &dec, &cpu), ("next step", &pre2, &dec2, &cpu2)] {
            let (dp, dd) = (diff(pf, want), diff(dc, want));
            eprintln!("{name}: argmax prefill {} decode {} CPU {}, max |dlogit| prefill {dp:.4} decode {dd:.4}",
                      ops::argmax(pf), ops::argmax(dc), ops::argmax(want));
            // A different argmax is allowed only where the CPU scores the GPU's choice within its own error of
            // the CPU's: low-bit models leave near-ties (seen on IQ1 Flint's next-step logits).
            let best = ops::argmax(want);
            for (g, d) in [(pf, dp), (dc, dd)] {
                if ops::argmax(g) != best {
                    assert!(want[ops::argmax(g)] >= want[best] - 2.0 * d,
                            "{name}: argmax {} vs CPU {best} too far in CPU logits", ops::argmax(g));
                }
            }
            // int8 MMQ prefill GEMMs (3754e65) quantize activations, decode does not: allow 1.5x (seen 1.17x).
            assert!(dp <= (slack * dd).max(0.5), "{name}: prefill error {dp} above {slack}x decode error {dd}");
        }
    }
}

/// GPU MTP draft head matches `Model::mtp_step` per position (prompt plus a few greedy tokens). Both get the GPU's
/// hidden state, so the check covers the head alone, not the main model's drift. One position may miss: a near-tie in
/// the head's expert routing sometimes picks a different expert on the two sides (|dlogit| ~1.1, seen on 0991789 too).
/// No experts resident: with a VRAM margin, which experts run on the GPU depends on free VRAM (the second backend sees
/// less while the first one's context lives), so the hidden states and the near-ties moved between backends and runs.
#[test]
fn mtp_draft_matches_reference() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    draft_matches_reference(&m, &Tokenizer::from_gguf(&g).unwrap());
}

fn draft_matches_reference(m: &Model, tok: &Tokenizer) {
    use rusting_strata::model::Mtp;
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(m, gpu, 256, 0, usize::MAX / 2, 1).unwrap();
        let mut ids = tok.encode("The capital of France is").unwrap();
        let (mut st, mut mtp) = (State::new(&m.cfg), Mtp::default());
        let mut bad = 0;
        for i in 0..ids.len() + 4 {
            let logits = m.step(&mut st, ids[i]);
            gm.step(ids[i]).unwrap();
            if i + 1 == ids.len() { ids.push(ops::argmax(&logits) as u32); }
            let want = m.mtp_step(&mut mtp, &gm.hidden().unwrap(), ids[i + 1]).0;
            let got = gm.mtp_draft(ids[i + 1], 0).unwrap();
            let range = want.iter().fold(f32::MIN, |a, &b| a.max(b)) - want.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("pos {i}: draft {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(&got), ops::argmax(&want));
            if ops::argmax(&got) != ops::argmax(&want) || diff > 0.05 * range { bad += 1; }
        }
        assert!(bad <= 1, "{bad} positions differ");
    }
}

/// The draft after a batched prefill matches `Model::mtp_step` stepped over the same prompt: the prefill fills the
/// draft block's K/V itself (plain in a rotated dense file, see `config::Hadamard`). The CPU side pairs each prompt
/// token with its own hidden state before it, and the final draft gets the GPU's last hidden state.
#[test]
fn mtp_draft_after_prefill_matches_reference() {
    use rusting_strata::model::Mtp;
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let ids = Tokenizer::from_gguf(&g).unwrap().encode("The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is").unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 64, usize::MAX / 2, 1).unwrap();
        gm.short = 0; // the chunked prefill, not `step_all`
        let next = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let hid = gm.hidden().unwrap();
        let got = gm.mtp_draft(next, 0).unwrap();
        let (mut st, mut mtp, mut prev) = (State::new(&m.cfg), Mtp::default(), None);
        for &t in &ids {
            let (_, x) = m.step_h(&mut st, t);
            if let Some(h) = prev.replace(x) { m.mtp_step(&mut mtp, &h, t); }
        }
        let want = m.mtp_step(&mut mtp, &hid, next).0;
        let range = want.iter().fold(f32::MIN, |a, &b| a.max(b)) - want.iter().fold(f32::MAX, |a, &b| a.min(b));
        let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("{bk}: {} prompt tokens, draft {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ids.len(), ops::argmax(&got), ops::argmax(&want));
        assert!(ops::argmax(&got) == ops::argmax(&want) && diff <= 0.05 * range, "{bk}: the draft after prefill differs");
    }
}

/// `verify` on several tokens matches the same tokens stepped one by one after `restore_state`, and the restored
/// state replays bit for bit (rollback for rejected drafts).
#[test]
fn verify_matches_steps() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 0).unwrap();
        let ids = tok.encode("The capital of France is Paris, and the capital of Spain is").unwrap();
        let (pre, rest) = ids.split_at(ids.len() - 4);
        for &t in pre { gm.step(t).unwrap(); }
        gm.save_state().unwrap();
        let mut seq = vec![];
        for &t in rest { seq.push(gm.step(t).unwrap()); }
        gm.restore_state().unwrap();
        assert_eq!(gm.step(rest[0]).unwrap(), seq[0], "replay after restore");
        for nt in [4, 2] {
            gm.restore_state().unwrap();
            let got = gm.verify(&rest[..nt]).unwrap();
            for (t, (g, w)) in got.iter().zip(&seq).enumerate() {
                let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
                let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("nt {nt} token {t}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(g), ops::argmax(w));
                assert_eq!(ops::argmax(g), ops::argmax(w), "nt {nt} token {t}");
                assert!(diff <= 0.01 * range, "nt {nt} token {t}: {diff} vs range {range}");
            }
            assert_eq!(gm.pos, pre.len() + nt);
            // State after verify continues like the stepped one.
            let next = gm.step(rest.get(nt).copied().unwrap_or(rest[0])).unwrap();
            if nt < rest.len() {
                let diff = next.iter().zip(&seq[nt]).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("nt {nt} next step max |dlogit| {diff:.4}");
                assert_eq!(ops::argmax(&next), ops::argmax(&seq[nt]));
            }
        }
    }
}

/// `verify` rows are bit for bit the same however the tokens are cut into forwards (one at a time, 4 at a time, all
/// at once), so prefill and drafts may use any row count without changing greedy output.
#[test]
fn verify_rows_any_chunking() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is Paris, the capital of Spain is Madrid, and the capital of Italy is Rome.").unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        let ids = &ids[..ids.len().min(2 * gm.tmax())];
        let mut runs = vec![];
        for n in [1, 4, gm.tmax()] {
            gm.reset().unwrap();
            runs.push(ids.chunks(n).flat_map(|ch| gm.verify(ch).unwrap()).collect::<Vec<_>>());
        }
        eprintln!("{bk}: {} tokens, tmax {}", ids.len(), gm.tmax());
        assert!(runs[1] == runs[0] && runs[2] == runs[0], "{bk}: verify rows depend on the chunking");
    }
}

/// Greedy decoding with MTP speculation (`spec_step`, k = 1 to 3) gives the same tokens as plain steps. Same instance and fixed
/// expert placement, so both runs see the same numerics.
#[test]
fn mtp_spec_matches_greedy() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    spec_matches_greedy(&m, &Tokenizer::from_gguf(&g).unwrap());
}

/// Flash-Next (hyper-connections, PLE, QSA with top_k lowered so that it selects) with its companion draft head: the
/// GPU draft matches the CPU one, and drafted decode gives the plain greedy tokens (rollback of the PLE context and
/// the QSA key ring after rejected drafts).
#[test]
fn qwen4exp_mtp_matches() {
    let _gpu = common::gpu_lock();
    let d = std::path::Path::new("/mnt/ollama/qwen4exp");
    let (p, a) = (d.join("Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf"), d.join("mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf"));
    if !p.exists() || !a.exists() { return }
    let (g, ag) = (Gguf::open(&p).unwrap(), Gguf::open(&a).unwrap());
    let mut m = Model::load_with_aux(&g, Some(&ag), &[]).unwrap();
    m.cfg.idx_top_k = 8;
    let tok = Tokenizer::from_gguf(&g).unwrap();
    draft_matches_reference(&m, &tok);
    spec_matches_greedy(&m, &tok);
}

/// Released Qwen4-35B-A3B with its in-file MTP block: GPU logits match the CPU reference (steps, verify, chunked
/// prefill), and drafted decode gives the plain greedy tokens.
#[test]
fn qwen4_gpu_matches_cpu() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is Paris. The capital of").unwrap();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 4, 512 << 20, 0).unwrap();
        let mut got: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
        gm.reset().unwrap();
        let n = ids.len().min(gm.tmax());
        got.extend(gm.verify(&ids[..n]).unwrap());
        gm.reset().unwrap();
        gm.short = 0;
        got.push(gm.prefill(&ids).unwrap());
        for (i, (g, w)) in got.iter().zip(want.iter().chain(&want[..n]).chain(want.last())).enumerate() {
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("{bk} row {i}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(g), ops::argmax(w));
            assert!(w[ops::argmax(g)] >= w[ops::argmax(w)] - 2.0 * diff, "row {i}");
            assert!(diff <= 0.1 * range, "row {i}: {diff} vs range {range}");
        }
    }
    spec_matches_greedy(&m, &tok);
}

/// An image prompt drops the MTP head. The states the prompt cache kept with it (a parked system prompt, the stash)
/// hold the head's buffers, so they must not come back after that: a prompt that starts with such a system prompt
/// failed with "saved state does not fit". The image prompt (here without images) gets the logits of a fresh prefill.
#[test]
fn qwen4_image_prompt_after_cached_system_prompts() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let enc = |s: &str| tok.encode(s).unwrap();
    let (a, b) = (enc("<|im_start|>system\nYou are a tutor.<|im_end|>\n"), enc("<|im_start|>system\nYou are a pirate.<|im_end|>\n"));
    let user = enc("<|im_start|>user\nSay hi.<|im_end|>\n<|im_start|>assistant\n");
    let qa = [&a[..], &user].concat();
    let prompt = rusting_strata::vision::Prompt { ids: qa.clone(), positions: (0..qa.len() as i32).map(|i| [i; 4]).collect(),
        images: vec![], next_position: qa.len() as i32 };
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 16, 512 << 20, 1).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 1 << 30;
        for s in [&a, &b] { gm.prefill_cached(&[&s[..], &user].concat(), s.len(), s.len()).unwrap(); }
        let (got, _) = gm.prefill_image_with(&prompt, &[], &[], a.len(), &mut |_| Ok(())).unwrap();
        gm.reset().unwrap();
        let want = gm.prefill_image(&prompt, &[]).unwrap();
        let diff = got.iter().zip(&want).fold(0f32, |d, (x, y)| d.max((x - y).abs()));
        eprintln!("{bk}: max |dlogit| {diff}");
        assert_eq!(ops::argmax(&got), ops::argmax(&want), "{bk}");
        assert!(diff < 1e-2, "{bk}: {diff}");
        gm.prefill_cached(&[&b[..], &user].concat(), b.len(), b.len()).unwrap();
    }
}

/// An image prompt sets the MTP head aside while its rows run. That drops the states whose buffers the head's
/// absence changes, but it used to drop **every parked state in the process**, so one conversation sending an image
/// emptied the prefix cache of every other conversation on the server. A state whose buffers no longer fit is now
/// skipped rather than chosen and restored, and stays parked for the text prompt whose shape does fit: the prompt
/// that follows an image reuses the prefix its own conversation parked before it.
#[test]
fn qwen4_an_image_prompt_keeps_another_conversations_parked_state() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let enc = |s: &str| tok.encode(s).unwrap();
    let sys = enc("<|im_start|>system\nYou are a tutor.<|im_end|>\n");
    let ask_a = enc("<|im_start|>user\nTell me about rivers.<|im_end|>\n<|im_start|>assistant\n");
    let ask_b = enc("<|im_start|>user\nTell me about mountains.<|im_end|>\n<|im_start|>assistant\n");
    let more = enc("<|im_start|>user\nAnd one line more.<|im_end|>\n<|im_start|>assistant\n");
    // Conversation A's parked prefix, and the turn that parks it.
    let a_keep = [&sys[..], &ask_a[..]].concat();
    let a_tokens = [&a_keep[..], &more[..]].concat();
    let b_keep = [&sys[..], &ask_b[..]].concat();
    let b_tokens = [&b_keep[..], &more[..]].concat();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 16, 512 << 20, 1).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 1 << 30;
        // A saves its prefix, then a different prompt parks it (`cache_begin` parks the state it does not continue).
        gm.prefill_cached(&a_tokens, sys.len(), a_keep.len()).unwrap();
        gm.prefill_cached(&b_tokens, sys.len(), b_keep.len()).unwrap();
        // Another conversation sends an image: the head goes aside for its rows.
        let prompt = rusting_strata::vision::Prompt { ids: b_tokens.clone(), positions: (0..b_tokens.len() as i32).map(|i| [i; 4]).collect(),
            images: vec![], next_position: b_tokens.len() as i32 };
        gm.prefill_image_with(&prompt, &[], &[], b_keep.len(), &mut |_| Ok(())).unwrap();
        // A's next turn takes the head back and reuses A's prefix: the image dropped nothing of A's.
        let (_, reused) = gm.prefill_cached(&a_tokens, sys.len(), a_keep.len()).unwrap();
        eprintln!("{bk}: reused {reused} of {} after another conversation's image prompt", a_keep.len());
        assert_eq!(reused, a_keep.len(), "{bk}: the parked prefix survived another conversation's image prompt");
    }
}

/// With `STRATA_IMAGE_MTP=1` the draft head takes the rows of an image prompt, one row a forward (chunk 0) or batched. Text
/// passed as an "image" shows that both ways give it the right entry: with the text's own embeddings and positions the
/// rows are the same rows, so the logits and the draft after them must be those of the plain text prompt. With
/// another id in their place, as the placeholder of a real image, the two ways must still agree: the head reads the
/// rows' embeddings, not the placeholder's.
#[test]
fn qwen4_image_rows_fill_the_mtp_head_as_text_does() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let _env = [ common::EnvVar::set(&_gpu, "STRATA_FIXED_EXPERTS", "1"), common::EnvVar::set(&_gpu, "STRATA_IMAGE_MTP", "1")];
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let ids = Tokenizer::from_gguf(&g).unwrap().encode(CAPITALS).unwrap();
    let (n, mut exact, mut worst) = (ids.len(), 0f32, 0f32);
    for (a, w) in [(5, 1), (5, 2), (5, n - 10), (1, n - 2)] {
        let mut drafts: Vec<Vec<f32>> = vec![];
        let prompt = rusting_strata::vision::Prompt { ids: ids.clone(), positions: (0..n as i32).map(|i| [i; 4]).collect(),
            images: vec![rusting_strata::vision::ImageSpan { start: a, width: w, height: 1 }], next_position: n as i32 };
        let mut placeholder = prompt.clone();
        placeholder.ids[a..a + w].fill(ids[0]);
        let rows: Vec<Vec<f32>> = ids[a..a + w].iter().map(|&t| m.embed(t)).collect();
        for (split, chunk, bk) in image_mtp_cases() {
            let mut gm = load_image_mtp(&m, bk, split, chunk);
            // The text in the runs an image prompt makes of it (an image's last row always runs alone), so that both
            // take the same kernels and any difference is the head's input or its positions.
            let mut text = vec![];
            for r in [0..a, a..a + w - 1, a + w - 1..a + w, a + w..n] {
                if !r.is_empty() { text = gm.prefill(&ids[r]).unwrap(); }
            }
            let next = ops::argmax(&text) as u32;
            let want = gm.mtp_draft(next, 0).unwrap();
            let image = gm.prefill_image(&prompt, &[rows.clone()]).unwrap();
            let got = gm.mtp_draft(next, 0).unwrap();
            let what = format!("{bk} split {split} chunk {chunk}, rows {a}..{}", a + w);
            let (dl, dd) = (max_diff(&image, &text) / spread(&text), max_diff(&got, &want) / spread(&want));
            eprintln!("{what}: logits {:.2}% and draft {:.2}% of the range off", 100.0 * dl, 100.0 * dd);
            exact = exact.max(dl).max(dd);
            gm.prefill_image(&placeholder, &[rows.clone()]).unwrap();
            drafts.push(gm.mtp_draft(next, 0).unwrap());
        }
        for d in &drafts[1..] {
            let dd = max_diff(d, &drafts[0]) / spread(&drafts[0]);
            eprintln!("rows {a}..{} with a placeholder id: {:.2}% of the range apart", a + w, 100.0 * dd);
            worst = worst.max(dd);
        }
    }
    assert!(exact <= 0.002, "image rows and the same text: {:.2}% of the range off", 100.0 * exact);
    assert!(worst <= 0.1, "one row a forward and batched rows: {:.1}% of the range off", 100.0 * worst);
}

/// After an image the text goes on at a RoPE position that is not its K/V row, for the draft head as for the layers.
/// The text after it prefilled with the prompt (the head takes several rows at once, or a chunk) and the same text
/// decoded (one row a draft) must end in the same draft: nearly bit for bit when the prefill takes the decode kernels
/// (chunk 0), within the batched kernels' own error otherwise.
#[test]
fn qwen4_mtp_drafts_after_an_image_as_its_prefill_does() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let _env = [ common::EnvVar::set(&_gpu, "STRATA_FIXED_EXPERTS", "1"), common::EnvVar::set(&_gpu, "STRATA_IMAGE_MTP", "1")];
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let ids = Tokenizer::from_gguf(&g).unwrap().encode(CAPITALS).unwrap();
    // Rows 5..11 are the image; the text after it starts 100 positions later.
    let (n, a, w, jump) = (ids.len(), 5, 6, 100);
    let upto = |n: usize| rusting_strata::vision::Prompt { ids: ids[..n].to_vec(),
        positions: (0..n).map(|i| [(i + if i < a + w { 0 } else { jump }) as i32; 4]).collect(),
        images: vec![rusting_strata::vision::ImageSpan { start: a, width: w, height: 1 }], next_position: (n + jump) as i32 };
    let rows: Vec<Vec<f32>> = ids[a..a + w].iter().map(|&t| m.embed(t)).collect();
    let mut worst = [0f32; 2];
    for (split, chunk, bk) in image_mtp_cases() {
        let mut gm = load_image_mtp(&m, bk, split, chunk);
        let next = ops::argmax(&gm.prefill_image(&upto(n), &[rows.clone()]).unwrap()) as u32;
        let want = gm.mtp_draft(next, 0).unwrap();
        for from in [a + w + 1, a + w + 4, n - 1] {
            gm.prefill_image(&upto(from), &[rows.clone()]).unwrap();
            for &t in &ids[from..] {
                gm.mtp_draft(t, 0).unwrap();
                gm.step(t).unwrap();
            }
            let d = max_diff(&gm.mtp_draft(next, 0).unwrap(), &want) / spread(&want);
            eprintln!("{bk} split {split} chunk {chunk}, decoded from {from} of {n}: {:.2}% of the range off", 100.0 * d);
            worst[(chunk > 0) as usize] = d.max(worst[(chunk > 0) as usize]);
        }
    }
    assert!(worst[0] <= 0.002, "chunk 0: {:.2}% of the range off", 100.0 * worst[0]);
    assert!(worst[1] <= 0.1, "chunk 16: {:.1}% of the range off", 100.0 * worst[1]);
}

/// The next turn of a conversation with an image finds the image's rows in the cache while the draft head is loaded:
/// `cached_image_prefix` says so, which spares `serve` encoding the image again, and the prompt then runs without the
/// image's embeddings. Logits and draft must be those of the whole prompt run as a fresh sequence.
#[test]
fn qwen4_image_mtp_reuses_a_cached_image() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let _env = [ common::EnvVar::set(&_gpu, "STRATA_FIXED_EXPERTS", "1"), common::EnvVar::set(&_gpu, "STRATA_IMAGE_MTP", "1")];
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let ids = Tokenizer::from_gguf(&g).unwrap().encode(CAPITALS).unwrap();
    let (n, a, w, keep) = (ids.len(), 5, 6, 15);
    let upto = |n: usize| rusting_strata::vision::Prompt { ids: ids[..n].to_vec(), positions: (0..n as i32).map(|i| [i; 4]).collect(),
        images: vec![rusting_strata::vision::ImageSpan { start: a, width: w, height: 1 }], next_position: n as i32 };
    let rows: Vec<Vec<f32>> = ids[a..a + w].iter().map(|&t| m.embed(t)).collect();
    for (split, chunk, bk) in image_mtp_cases() {
        let mut gm = load_image_mtp(&m, bk, split, chunk);
        let keys = upto(n).cache_keys(&[7]);
        assert_eq!(gm.cached_image_prefix(&keys, keep), 0, "nothing is cached yet");
        gm.prefill_image_with(&upto(keep + 2), &[rows.clone()], &[7], keep, &mut |_| Ok(())).unwrap();
        assert_eq!(gm.cached_image_prefix(&keys, keep), keep, "{bk} split {split} chunk {chunk}");
        assert_eq!(gm.cached_image_prefix(&upto(n).cache_keys(&[8]), keep), 0, "another image in its place");
        let (got, reused) = gm.prefill_image_with(&upto(n), &[vec![]], &[7], keep, &mut |_| Ok(())).unwrap();
        assert_eq!(reused, keep);
        let next = ops::argmax(&got) as u32;
        let draft = gm.mtp_draft(next, 0).unwrap();
        gm.reset().unwrap();
        // The same runs as above, so that both take the same kernels.
        let want = gm.prefill_image_with(&upto(n), &[rows.clone()], &[9], keep, &mut |_| Ok(())).unwrap().0;
        let fresh = gm.mtp_draft(next, 0).unwrap();
        let (dl, dd) = (max_diff(&got, &want) / spread(&want), max_diff(&draft, &fresh) / spread(&fresh));
        eprintln!("{bk} split {split} chunk {chunk}: logits {:.2}% and draft {:.2}% of the range off", 100.0 * dl, 100.0 * dd);
        assert!(dl.max(dd) <= 0.002, "{bk} split {split} chunk {chunk}");
    }
}

/// One device and the layers split in two parts (the draft head is on the last), one row a forward and batched.
fn image_mtp_cases() -> Vec<(bool, usize, &'static str)> {
    let names: Vec<_> = common::backends().iter().map(|b| b.0).collect();
    [false, true].into_iter().flat_map(|s| [0, 16].map(|c| (s, c))).flat_map(|(s, c)| names.iter().map(move |&b| (s, c, b)).collect::<Vec<_>>()).collect()
}

/// `m` (with `STRATA_IMAGE_MTP=1` set), the experts where they are and runs of 2 tokens up in the chunked prefill.
fn load_image_mtp<'a>(m: &'a Model<'a>, bk: &str, split: bool, chunk: usize) -> GpuModel<'a> {
    let gpu = || common::backends().into_iter().find(|b| b.0 == bk).unwrap().1;
    let mut gm = if split {
        // Both parts are on one GPU here: the first must not fill it with experts.
        // SAFETY: the GPU lock serializes every test that loads a model, the only readers of this variable.
        unsafe { std::env::set_var("STRATA_EXPERT_MB", "1024") };
        let gm = GpuModel::load_split(m, vec![gpu(), gpu()], 256, chunk, 512 << 20, 1, 1);
        unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
        gm.unwrap()
    } else {
        GpuModel::load(m, gpu(), 256, chunk, 512 << 20, 1).unwrap()
    };
    (gm.adapt_every, gm.short) = (0, 2);
    gm
}

const CAPITALS: &str = "The capital of France is Paris. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of";

/// The range of some logits, the scale for a difference between two of them.
fn spread(l: &[f32]) -> f32 { l.iter().fold(f32::MIN, |a, &b| a.max(b)) - l.iter().fold(f32::MAX, |a, &b| a.min(b)) }

/// Qwen4 (hyper-connections, PLE, QSA) in `--parallel` slots: `step_rows` over three slots gives each slot the tokens
/// and logits it gets alone in one slot. Slot 2's prompt passes 2052 positions, where QSA starts selecting blocks, so
/// each row's PLE ring, QSA ring and pooled keys must be its own slot's. Also with the layers split in two parts.
#[test]
fn qwen4_slots_match_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let long = "The river bends twice before the old mill, where the miller keeps a ledger of every sack of grain. ".repeat(110);
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", long.as_str()].iter().map(|s| tok.encode(s).unwrap()).collect();
    assert!(prompts[2].len() > 2100, "long prompt: {} tokens", prompts[2].len());
    let plan: [&[usize]; 5] = [&[0, 1, 2], &[0, 1, 2], &[0, 2], &[1, 2], &[0, 1, 2]];
    // One device, then the layers split in two parts on the same GPU: each part hands the next every row's
    // hyper-connection streams and PLE input.
    for (split, (bk, gpu)) in [false, true].into_iter().flat_map(|sp| common::backends().into_iter().map(move |b| (sp, b))) {
        let mut gm = if split {
            let second = common::backends().into_iter().find(|b| b.0 == bk).unwrap().1;
            // SAFETY: the GPU lock serializes every test that loads a model, the only readers of this variable.
            unsafe { std::env::set_var("STRATA_EXPERT_MB", "1024") };
            let gm = GpuModel::load_split(&m, vec![gpu, second], 4096, 512, 512 << 20, 0, 3);
            unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
            gm.unwrap()
        } else {
            GpuModel::load_slots(&m, gpu, 4096, 512, 512 << 20, 3).unwrap()
        };
        let bk = if split { format!("{bk} split {:?}", gm.part_layers()) } else { bk.to_string() };
        assert_eq!(gm.slots(), 3, "{bk}: slots that fit");
        gm.adapt_every = 0;
        let mut want: Vec<Vec<Vec<f32>>> = vec![];
        let mut toks: Vec<Vec<u32>> = vec![];
        for (s, ids) in prompts.iter().enumerate() {
            gm.reset().unwrap();
            let mut l = vec![gm.prefill(ids).unwrap()];
            let mut t = vec![];
            for _ in plan.iter().filter(|r| r.contains(&s)) {
                t.push(ops::argmax(l.last().unwrap()) as u32);
                l.push(gm.step(*t.last().unwrap()).unwrap());
            }
            want.push(l);
            toks.push(t);
        }
        let mut got: Vec<Vec<Vec<f32>>> = vec![vec![]; 3];
        for (s, ids) in prompts.iter().enumerate() {
            gm.use_slot(s);
            gm.reset().unwrap();
            got[s].push(gm.prefill(ids).unwrap());
        }
        for rows in plan {
            let rl: Vec<(usize, u32, bool)> = rows.iter().map(|&s| (s, toks[s][got[s].len() - 1], true)).collect();
            for (&(s, ..), (t, l)) in rl.iter().zip(gm.step_rows(&rl).unwrap()) {
                let w = &want[s][got[s].len()];
                let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
                let diff = l.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{bk} slot {s} step {}: token {t}, max |dlogit| {diff:.4} (range {range:.2})", got[s].len());
                assert_eq!(t, ops::argmax(w) as u32, "{bk} slot {s}: greedy token");
                assert!(diff <= 0.02 * range, "{bk} slot {s}: {diff} vs range {range}");
                got[s].push(l);
            }
        }
    }
}

/// `step_rows` with as many rows as it takes (`step_rows_max`, more than the three above): each row's tokens and
/// logits are those of its prompt alone in one slot.
#[test]
fn qwen4_max_rows_match_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let n = rusting_strata::gpu_model::step_rows_max();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village", "2 + 2 =",
                                  "The quick brown fox", "import numpy as np\n", "Water boils at", "My favourite colour is"]
        .iter().cycle().take(n).enumerate().map(|(i, s)| tok.encode(&format!("{i}. {s}")).unwrap()).collect();
    const STEPS: usize = 4;
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load_slots(&m, gpu, 512, 512, 512 << 20, n).unwrap();
        assert_eq!(gm.slots(), n, "{bk}: slots that fit");
        gm.adapt_every = 0;
        let mut want: Vec<Vec<Vec<f32>>> = vec![];
        for ids in &prompts {
            gm.reset().unwrap();
            let mut l = vec![gm.prefill(ids).unwrap()];
            for _ in 0..STEPS { let t = ops::argmax(l.last().unwrap()) as u32; l.push(gm.step(t).unwrap()); }
            want.push(l);
        }
        for (s, ids) in prompts.iter().enumerate() {
            gm.use_slot(s);
            gm.reset().unwrap();
            gm.prefill(ids).unwrap();
        }
        for i in 0..STEPS {
            let rl: Vec<(usize, u32, bool)> = (0..n).map(|s| (s, ops::argmax(&want[s][i]) as u32, true)).collect();
            for (&(s, ..), (t, l)) in rl.iter().zip(gm.step_rows(&rl).unwrap()) {
                let w = &want[s][i + 1];
                let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
                let diff = l.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{bk} {n} rows, slot {s} step {i}: token {t}, max |dlogit| {diff:.4} (range {range:.2})");
                assert_eq!(t, ops::argmax(w) as u32, "{bk} slot {s} step {i}: greedy token");
                assert!(diff <= 0.02 * range, "{bk} slot {s} step {i}: {diff} vs range {range}");
            }
        }
    }
}

fn spec_matches_greedy(m: &Model, tok: &Tokenizer) {
    // One device, then the layers split in two parts (on the same GPU): the draft head is on the last part.
    for (split, (bk, gpu)) in [false, true].into_iter().flat_map(|sp| common::backends().into_iter().map(move |b| (sp, b))) {
        eprintln!("backend {bk}, split {split}");
        let mut gm = if split {
            let second = common::backends().into_iter().find(|b| b.0 == bk).unwrap().1;
            // Both parts are on one GPU here: the first must not fill it with experts.
            // SAFETY: the GPU lock serializes every test that loads a model, the only readers of this variable.
            unsafe { std::env::set_var("STRATA_EXPERT_MB", "1024") };
            let gm = GpuModel::load_split(m, vec![gpu, second], 512, 16, 512 << 20, 3, 1);
            unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
            gm.unwrap()
        } else {
            GpuModel::load(m, gpu, 512, 16, 512 << 20, 3).unwrap()
        };
        assert_eq!((gm.k, gm.parts().count()), (3, 1 + split as usize));
        gm.adapt_every = 0;
        let ids = tok.encode("Write a short story about a dragon.").unwrap();
        let n = 64;
        let short = gm.short;
        let mut run = |k: usize, short: usize| -> (Vec<u32>, (usize, usize)) {
            (gm.k, gm.drafts, gm.short) = (k.max(1), (0, 0), short);
            gm.reset().unwrap();
            let mut t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
            let (mut out, mut row) = (vec![], 0);
            while out.len() < n {
                if k > 0 {
                    let (toks, nx, r) = gm.spec_step(t, row, &mut ops::Sampler::greedy()).unwrap();
                    (t, row) = (nx, r);
                    out.extend(toks);
                } else {
                    out.push(t);
                    t = ops::argmax(&gm.step(t).unwrap()) as u32;
                }
            }
            out.truncate(n);
            (out, gm.drafts)
        };
        // The prompt through `step`, then through the chunked prefill (short = 1).
        for short in [short, 1] {
            let plain = run(0, short).0;
            for k in [1, 2, 3] {
                let (spec, (made, ok)) = run(k, short);
                eprintln!("short {short} k {k}: drafts accepted {ok}/{made}");
                assert_eq!(spec, plain, "short {short} k {k}");
                // A broken head drafts near 0%. A weak one lands near 50%, where near-tie drafts move it between
                // backends (a Qwen4-35B finetune: 37/64 drafts right on the CPU reference, 12/25 accepted on Vulkan).
                if k == 1 && short > 1 { assert!(3 * ok >= made, "acceptance {ok}/{made}"); }
            }
        }
    }
}

/// Hybrid speculative decoding (`hybrid_spec_step`, combining N-gram bursts and MTP/EAGLE3 drafting)
/// matches plain greedy token sequences bit-for-bit across both N-gram hits and MTP fallbacks.
#[test]
fn hybrid_spec_matches_greedy() {
    use rusting_strata::ngram::{NgramConfig, NgramDrafter, SpecType};
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 512, 0, 512 << 20, 1).unwrap();
        gm.adapt_every = 0;
        let ids = tok.encode(
            "Repeat verbatim: fn alpha(x: i32) -> i32 { x + 1 }\nRepeat verbatim: fn alpha(x: i32) -> i32 {"
        ).unwrap();
        let n = 64;
        gm.reset().unwrap();
        let mut t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let mut plain = vec![];
        while plain.len() < n {
            plain.push(t);
            t = ops::argmax(&gm.step(t).unwrap()) as u32;
        }
        plain.truncate(n);

        gm.ngram = Some(NgramDrafter::new(
            NgramConfig {
                types: vec![SpecType::NgramSimple],
                draft_max: 8,
                size_n: 4,
                size_m: 16,
                n_vocab: m.cfg.n_vocab,
                ..NgramConfig::default()
            },
            Some(&tok),
        ).unwrap());
        gm.drafts = (0, 0);
        gm.reset().unwrap();
        let mut t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let (mut hybrid, mut row) = (vec![], 0);
        while hybrid.len() < n {
            let (toks, nx, r) = gm.hybrid_spec_step(t, row, &mut ops::Sampler::greedy()).unwrap();
            (t, row) = (nx, r);
            hybrid.extend(toks);
        }
        hybrid.truncate(n);
        assert_eq!(hybrid, plain, "hybrid_spec_step greedy parity ({bk})");
    }
}

/// `rollback` to the first token of a 2-token verify leaves the same state as stepping that token alone.
#[test]
fn rollback_matches_step() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.n_nextn == 0 { eprintln!("SKIP: no nextn layer"); return }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 1).unwrap();
        gm.adapt_every = 0;
        let ids = tok.encode("The capital of France is Paris, and the capital of Spain is").unwrap();
        let (pre, rest) = ids.split_at(ids.len() - 3);
        for &t in pre { gm.step(t).unwrap(); }
        gm.save_state().unwrap();
        gm.step(rest[0]).unwrap();
        let want = gm.step(rest[2]).unwrap();
        gm.restore_state().unwrap();
        let start = gm.pos;
        gm.verify(&rest[..2]).unwrap();
        gm.rollback(start, 1).unwrap();
        assert_eq!(gm.pos, start + 1);
        assert_eq!(gm.step(rest[2]).unwrap(), want, "step after rollback");
    }
}

/// `prefill_cached` restarts from the saved history state: the logits equal a fresh run split at the same points,
/// with decode steps in between that must not leak into the next prompt.
#[test]
fn prefill_cached_reuses_history() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 512, 128, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.cache_ram = 0;
        let enc = |s: &str| tok.encode(s).unwrap();
        let h1 = enc("<|im_start|>user\nTell me about rivers, the ways they carve valleys over thousands of years, and why towns grow on their banks.<|im_end|>\n");
        let h2 = [h1.clone(), enc("<|im_start|>assistant\nRivers move water and sediment downhill.<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n")].concat();
        let tail = enc("<|im_start|>assistant\n");
        let fresh = |gm: &mut GpuModel, parts: &[&[u32]]| {
            gm.reset().unwrap();
            parts.iter().map(|p| gm.prefill(p).unwrap()).last().unwrap()
        };

        let p1 = [&h1[..], &tail].concat();
        let want1 = fresh(&mut gm, &[&h1, &tail]);
        let (got1, r1) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r1, &got1), (0, &want1));
        for t in [11u32, 22, 33] { gm.step(t).unwrap(); } // a reply that the next prompt does not contain

        let p2 = [&h2[..], &tail].concat();
        let (got2, r2) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!(r2, h1.len());
        // A prompt that does not extend the saved history (now h2) starts over.
        let (got3, r3) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r3, &got3), (0, &want1));
        let want3 = want1.clone();
        let want2 = fresh(&mut gm, &[&h1, &h2[h1.len()..], &tail]);
        assert_eq!(got2, want2, "reused prefix");
        let want_h2 = want2;

        // With a system prompt: a request whose history rewrites the earlier one (a compacted conversation) restarts
        // from the state after the system prompt, also after decode steps and a history hit in between.
        let sys = enc("<|im_start|>system\nYou are a geography tutor. Answer in two sentences.<|im_end|>\n");
        let s1 = [&sys[..], &h1].concat();
        let s2 = [&sys[..], &enc("<|im_start|>user\nSummary: we talked about rivers.<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n")].concat();
        let q1 = [&s1[..], &tail].concat();
        let q2 = [&s2[..], &tail].concat();
        let want1 = fresh(&mut gm, &[&sys, &h1, &tail]);
        let want2 = fresh(&mut gm, &[&sys, &s2[sys.len()..], &tail]);
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (0, &want1));
        for t in [11u32, 22, 33] { gm.step(t).unwrap(); }
        let (got, r) = gm.prefill_cached(&q2, sys.len(), s2.len()).unwrap();
        assert_eq!((r, &got), (sys.len(), &want2), "restart after the system prompt");
        let (got, r) = gm.prefill_cached(&q2, sys.len(), s2.len()).unwrap();
        assert_eq!((r, &got), (s2.len(), &want2), "history hit");
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (sys.len(), &want1), "back to the first history");
        // Another system prompt starts over and replaces the stash.
        let (got, r) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r, &got), (0, &want3));
        let (_, r) = gm.prefill_cached(&q2, sys.len(), s2.len()).unwrap();
        assert_eq!(r, 0, "stash dropped once its KV was rewritten");

        // With host memory for replaced states, a side request with another prompt in between costs nothing.
        // Room for a few states: a Qwen4-35B one is just over 64 MB.
        gm.cache_ram = 256 << 20;
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (sys.len(), &want1));
        for t in [11u32, 22, 33] { gm.step(t).unwrap(); }
        let (got, r) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!((r, &got), (0, &want3), "side request");
        let (got, r) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!((r, &got), (h1.len(), &want_h2), "side request continued");
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (s1.len(), &want1), "parked conversation");
        for t in [11u32, 22, 33] { gm.step(t).unwrap(); }
        let (got, r) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!((r, &got), (h2.len(), &want_h2), "parked side request");

        // Another owner (API key) reuses nothing of owner 0, not even the system prompt; owner 0 still finds its own.
        gm.owner = 7;
        let (got, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!((r, &got), (0, &want1), "other owner");
        let (_, r) = gm.prefill_cached(&q1, sys.len(), s1.len()).unwrap();
        assert_eq!(r, s1.len(), "other owner, its own history");
        gm.owner = 0;
        let (got, r) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!((r, &got), (h2.len(), &want_h2), "owner 0 parked");

        // Two system prompts in turn (issue #213): a new conversation restarts after its own system prompt, though the
        // slot's stash holds the other one.
        let (c, d) = (enc("<|im_start|>system\nYou are a history tutor. Answer in one sentence.<|im_end|>\n"),
                      enc("<|im_start|>system\nYou are a chemistry tutor. Answer in three sentences.<|im_end|>\n"));
        let lakes = enc("<|im_start|>user\nAnd lakes?<|im_end|>\n");
        gm.cache_ram = 512 << 20; // room for both system prompts next to the conversations parked above
        let turn = |s: &[u32], h: &[u32]| ([s, h].concat(), [s, h, &tail[..]].concat());
        let ((c1, qc1), (d1, qd1), (c2, qc2), (d2, qd2)) = (turn(&c, &h1), turn(&d, &h1), turn(&c, &lakes), turn(&d, &lakes));
        let (want_c, want_d) = (fresh(&mut gm, &[&c, &lakes, &tail]), fresh(&mut gm, &[&d, &lakes, &tail]));
        assert_eq!(gm.prefill_cached(&qc1, c.len(), c1.len()).unwrap().1, 0);
        assert_eq!(gm.prefill_cached(&qd1, d.len(), d1.len()).unwrap().1, 0);
        let (got, r) = gm.prefill_cached(&qc2, c.len(), c2.len()).unwrap();
        assert_eq!((r, &got), (c.len(), &want_c), "first system prompt again");
        let (got, r) = gm.prefill_cached(&qd2, d.len(), d2.len()).unwrap();
        assert_eq!((r, &got), (d.len(), &want_d), "second system prompt again");
    }
}

/// `keep_reply` keeps the state after a reply: the next turn, whose history holds the reply, prefills only the new
/// message, with the logits of feeding it right after the reply (the reply's rows come from decode, not from a
/// prefill: as close to the CPU reference, measured, but a near-tie can go the other way). A history that renders
/// the reply differently restarts from the end of the earlier history, with the logits of a fresh run split there.
#[test]
fn reply_kept_for_next_turn() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    for (bk, gpu) in common::backends() {
        eprintln!("backend {bk}");
        let mut gm = GpuModel::load(&m, gpu, 1024, 128, 512 << 20, 3).unwrap();
        (gm.adapt_every, gm.cache_ram) = (0, 0);
        let enc = |s: &str| tok.encode(s).unwrap();
        let h1 = enc("<|im_start|>user\nTell me about rivers, the ways they carve valleys over thousands of years, and why towns grow on their banks.<|im_end|>\n");
        let tail = enc("<|im_start|>assistant\n");
        let next = enc("<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n");
        let p1 = [&h1[..], &tail].concat();
        // Greedy decode as `decode` runs it: the tokens fed and the hidden row of the last one.
        // `n` < 0: at least -n tokens, then on to a step whose verify kept a draft (`row` > 0), if one comes soon.
        let reply = |gm: &mut GpuModel, logits: &[f32], n: isize| {
            let (mut t, mut row, mut fed) = (ops::argmax(logits) as u32, 0, vec![]);
            while fed.len() < n.unsigned_abs() || n < 0 && row == 0 && fed.len() < 96 {
                let (toks, nx, r) = gm.spec_step(t, row, &mut ops::Sampler::greedy()).unwrap();
                (t, row) = (nx, r);
                fed.extend(toks);
            }
            (fed, row)
        };

        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        let (fed, row) = reply(&mut gm, &l1, 24);
        gm.keep_reply(&fed, row, 0).unwrap();
        let h2 = [&p1[..], &fed, &next].concat();
        let p2 = [&h2[..], &tail].concat();
        let (l2, r2) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!(r2, p1.len() + fed.len(), "{bk}: the reply is reused");
        let got = reply(&mut gm, &l2, 32).0;
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!(reply(&mut gm, &l1, 24).0, fed);
        gm.prefill(&next).unwrap();
        let want = gm.prefill(&tail).unwrap();
        assert_eq!(l2, want, "{bk}: turn 2 after the kept reply");
        assert_eq!(got[..32], reply(&mut gm, &want, 32).0[..32], "{bk}: its reply");

        // The next history drops the reply (as templates drop past reasoning): back to the end of h1.
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        let (fed, row) = reply(&mut gm, &l1, 24);
        gm.keep_reply(&fed, row, 0).unwrap();
        let h3 = [&h1[..], &enc("<|im_start|>assistant\nRivers carve valleys."), &next].concat();
        let (l3, r3) = gm.prefill_cached(&[&h3[..], &tail].concat(), 0, h3.len()).unwrap();
        assert_eq!(r3, h1.len(), "{bk}: restart after the earlier history");
        gm.reset().unwrap();
        gm.prefill(&h1).unwrap();
        gm.prefill(&h3[h1.len()..]).unwrap();
        assert_eq!(l3, gm.prefill(&tail).unwrap(), "{bk}: restart logits");

        // The next history trims the reply's last token (trailing whitespace): with MTP the state goes back before it
        // (`rollback`), and turn 2 has the logits of a run that rolls back the same way and prefills the rest.
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        let (fed, row) = reply(&mut gm, &l1, -24);
        gm.keep_reply(&fed, row, 1).unwrap();
        let h4 = [&p1[..], &fed[..fed.len() - 1], &next].concat();
        let (l4, r4) = gm.prefill_cached(&[&h4[..], &tail].concat(), 0, h4.len()).unwrap();
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        assert_eq!(reply(&mut gm, &l1, -24), (fed.clone(), row));
        eprintln!("{bk}: trimmed reply, row {row}, reused {r4}");
        if row > 0 {
            assert_eq!(r4, p1.len() + fed.len() - 1, "{bk}: the trimmed reply is reused");
            gm.rollback(gm.pos - row - 1, row).unwrap();
            gm.prefill(&next).unwrap();
        } else {
            // A last plain step (no MTP) leaves no snapshot: the whole reply was kept, so back to the end of h1.
            assert_eq!(r4, h1.len(), "{bk}: restart after the earlier history");
            gm.reset().unwrap();
            gm.prefill(&h1).unwrap();
            gm.prefill(&h4[h1.len()..]).unwrap();
        }
        assert_eq!(l4, gm.prefill(&tail).unwrap(), "{bk}: turn 2 after the trimmed reply");

        // The trailing whitespace began before the last step (decode fed it first, with no draft kept after it):
        // the state `mark_reply` saved before it is kept, and turn 2 has the logits of the first case.
        gm.reset().unwrap();
        let (l1, _) = gm.prefill_cached(&p1, 0, h1.len()).unwrap();
        let (fed, row) = reply(&mut gm, &l1, 24);
        gm.mark_reply(fed.len(), row).unwrap();
        let ws = enc("\n\n");
        let k = std::mem::replace(&mut gm.k, 0);
        let (mut fed5, mut row5) = (fed.clone(), row);
        for &w in &ws {
            let (toks, _, r) = gm.spec_step(w, row5, &mut ops::Sampler::greedy()).unwrap();
            fed5.extend(toks);
            row5 = r;
        }
        gm.k = k;
        gm.keep_reply(&fed5, row5, ws.len()).unwrap();
        let (l5, r5) = gm.prefill_cached(&p2, 0, h2.len()).unwrap();
        assert_eq!(r5, p1.len() + fed.len(), "{bk}: the reply before its whitespace is reused");
        assert_eq!(l5, l2, "{bk}: turn 2 after the reply before its whitespace");
    }
}

/// `--prompt-cache FILE` (issue #98): the conversations one model cached come back in a new model that reads the
/// file, the parked one and the last one, with the logits of a run without the file. With a draft head loaded, its own
/// cache comes back too: the drafted reply is the plain greedy one, with the drafts a fresh prefill gets.
#[test]
fn prompt_cache_file_survives_a_reload() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let enc = |s: &str| tok.encode(s).unwrap();
    let a = enc("<|im_start|>user\nTell me about rivers, the ways they carve valleys over thousands of years, and why towns grow on their banks.<|im_end|>\n");
    let a2 = enc("<|im_start|>assistant\nRivers move water and sediment downhill.<|im_end|>\n<|im_start|>user\nAnd lakes?<|im_end|>\n");
    let b = enc("<|im_start|>user\nGive this chat a title of four words.<|im_end|>\n");
    let tail = enc("<|im_start|>assistant\n");
    let (qa, qb, qa2) = ([&a[..], &tail].concat(), [&b[..], &tail].concat(), [&a[..], &a2, &tail].concat());
    let file = |bk: &str| std::env::temp_dir().join(format!("strata-prompt-cache-{}-{bk}.bin", std::process::id()));
    let load = |gpu, bk: &str, k: usize| {
        let mut gm = GpuModel::load(&m, gpu, 512, 128, 512 << 20, k).unwrap();
        (gm.adapt_every, gm.cache_ram) = (0, 1 << 30);
        gm.load_prompt_cache(&file(bk)).unwrap();
        gm
    };
    // 32 greedy tokens after `logits`, drafted or plain, and the drafts made and accepted.
    let reply = |gm: &mut GpuModel, logits: &[f32], drafted: bool| {
        let (mut t, mut row, mut out) = (ops::argmax(logits) as u32, 0, vec![]);
        gm.drafts = (0, 0);
        while out.len() < 32 {
            if drafted {
                let (toks, next, r) = gm.spec_step(t, row, &mut ops::Sampler::greedy()).unwrap();
                (t, row) = (next, r);
                out.extend(toks);
            } else {
                out.push(t);
                t = ops::argmax(&gm.step(t).unwrap()) as u32;
            }
        }
        out.truncate(32);
        (out, gm.drafts)
    };
    for k in 0..=m.cfg.n_nextn.min(1) {
        // The first model: conversation A, then a side request B that parks A. Both are in the file then.
        for (bk, gpu) in common::backends() {
            let _ = std::fs::remove_file(file(bk));
            let mut gm = load(gpu, bk, k);
            gm.prefill_cached(&qa, 0, a.len()).unwrap();
            gm.prefill_cached(&qb, 0, b.len()).unwrap();
            assert!(file(bk).exists(), "{bk}: no prompt cache file");
        }
        // A new model takes both back from the file.
        for (bk, gpu) in common::backends() {
            let mut gm = load(gpu, bk, k);
            let (got_a, ra) = gm.prefill_cached(&qa2, 0, a.len() + a2.len()).unwrap();
            let reply_a = reply(&mut gm, &got_a, k > 0);
            let (got_b, rb) = gm.prefill_cached(&qb, 0, b.len()).unwrap();
            let _ = std::fs::remove_file(file(bk));
            assert_eq!((ra, rb), (a.len(), b.len()), "{bk} k {k}: tokens reused from the file");
            (gm.prompt_cache_path, gm.cache_ram) = (None, 0);
            let fresh = |gm: &mut GpuModel, parts: &[&[u32]]| {
                gm.reset().unwrap();
                parts.iter().map(|p| gm.prefill(p).unwrap()).last().unwrap()
            };
            assert_eq!(got_a, fresh(&mut gm, &[&a, &a2, &tail]), "{bk} k {k}: conversation A from the file");
            eprintln!("{bk} k {k}: drafts accepted after the file {}/{}", reply_a.1.1, reply_a.1.0);
            assert_eq!(reply_a, reply(&mut gm, &got_a, k > 0), "{bk} k {k}: the reply to A from the file");
            fresh(&mut gm, &[&a, &a2, &tail]);
            assert_eq!(reply_a.0, reply(&mut gm, &got_a, false).0, "{bk} k {k}: the plain greedy reply");
            assert_eq!(got_b, fresh(&mut gm, &[&b, &tail]), "{bk} k {k}: conversation B from the file");
        }
    }
}

/// qwen4exp (hyper-connections, PLE) on the GPU against the CPU reference: token by token, then the same prompt as one
/// batched forward after `reset`, then as a chunked prefill (last logits only).
#[test]
fn qwen4exp_gpu_matches_cpu() {
    let _gpu = common::gpu_lock();
    let p = std::path::Path::new("/mnt/ollama/qwen4exp/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf");
    if !p.exists() { return }
    let g = Gguf::open(p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is Paris. The capital of").unwrap();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    for (bk, gpu) in common::backends() {
        // Prefill chunks of 4 tokens: several chunks carry the recurrent, KV and PLE state between them.
        let mut gm = GpuModel::load(&m, gpu, 256, 4, 512 << 20, 0).unwrap();
        let mut got: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
        gm.reset().unwrap();
        let n = ids.len().min(gm.tmax());
        got.extend(gm.verify(&ids[..n]).unwrap());
        gm.reset().unwrap();
        gm.short = 0;
        got.push(gm.prefill(&ids).unwrap());
        for (i, (g, w)) in got.iter().zip(want.iter().chain(&want[..n]).chain(want.last())).enumerate() {
            let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
            let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("{bk} row {i}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(g), ops::argmax(w));
            // A different argmax only on a near tie (the first token's logits are flat).
            assert!(w[ops::argmax(g)] >= w[ops::argmax(w)] - 2.0 * diff, "row {i}");
            assert!(diff <= 0.1 * range, "row {i}: {diff} vs range {range}");
        }
    }
}

/// A model split over two devices (here the same GPU opened twice) gives the same logits as one device: steps, a
/// batched verify and a chunked prefill. No expert slots, so both runs compute every expert on the CPU.
#[test]
fn split_matches_single() {
    let _gpu = common::gpu_lock();
    let models = [
        common::model_path(),
        Some("/home/vasylt/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf".into()),
        Some("/mnt/ollama/qwen4exp/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf".into()),
    ];
    // SAFETY: the GPU lock serializes every test that loads a model, the only readers of this variable.
    unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") };
    for p in models.into_iter().flatten().filter(|p: &std::path::PathBuf| p.exists()) {
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let ids = tok.encode("The capital of France is Paris, and the capital of Spain is").unwrap();
        for bk in ["cuda", "vulkan"] {
            let open = || -> Option<Box<dyn rusting_strata::backend::Backend>> {
                Some(match bk { "cuda" => Box::new(rusting_strata::cuda::Gpu::new(0).ok()?), _ => Box::new(rusting_strata::vulkan::Vk::new(0).ok()?) })
            };
            let Some(one) = open() else { continue };
            let run = |gm: &mut GpuModel| -> Vec<Vec<f32>> {
                gm.adapt_every = 0;
                let n = ids.len().min(gm.tmax());
                let mut out: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
                gm.reset().unwrap();
                out.extend(gm.verify(&ids[..n]).unwrap());
                gm.reset().unwrap();
                gm.short = 0;
                out.push(gm.prefill(&ids).unwrap());
                // prefill_cached: a fresh prompt with a system prefix, decode steps, then the same prompt again, which
                // restores the stashed history on every part.
                gm.reset().unwrap();
                let h = ids.len() - 2;
                for _ in 0..2 {
                    out.push(gm.prefill_cached(&ids, 3, h).unwrap().0);
                    for t in [11u32, 22] { out.push(gm.step(t).unwrap()); }
                }
                // Parked states: prompt A, an unrelated prompt B, then A again must come back from host memory.
                gm.reset().unwrap();
                gm.cache_ram = 2 << 30;
                let b: Vec<u32> = ids.iter().rev().copied().collect();
                let mut last = 0;
                for q in [&ids, &b, &ids] {
                    let (l, reused) = gm.prefill_cached(q, 0, q.len() - 2).unwrap();
                    out.push(l);
                    for t in [11u32, 22] { out.push(gm.step(t).unwrap()); }
                    eprintln!("parked run: reused {reused}");
                    last = reused;
                }
                assert_eq!(last, ids.len() - 2, "prompt A did not come back from the parked state");
                gm.cache_ram = 0;
                out
            };
            let want = run(&mut GpuModel::load(&m, one, 256, 4, 512 << 20, 0).unwrap());
            let mut gm = GpuModel::load_split(&m, vec![open().unwrap(), open().unwrap()], 256, 4, 512 << 20, 0, 1).unwrap();
            assert_eq!(gm.parts().count(), 2);
            let got = run(&mut gm);
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{} {bk} row {i}: argmax {} vs {}, max |dlogit| {diff}", p.display(), ops::argmax(g), ops::argmax(w));
                assert_eq!(g, w, "row {i}");
            }
        }
    }
    unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
}

/// QSA sparse attention on the GPU (top_k lowered to 8 cells so a short prompt runs sparse) against the CPU reference:
/// token by token, a prefill in chunks of 4 (the incomplete block crosses chunks) and in one chunk, each followed by
/// a 4-row verify. Near-tied block scores can pick differently, so the bound is on the mean error: 0.037 of the logit
/// range on CUDA, against 0.039 for dense attention (top_k 0) on the same prompt.
#[test]
fn qwen4exp_qsa_gpu_matches_cpu() {
    let _gpu = common::gpu_lock();
    let p = std::path::Path::new("/mnt/ollama/qwen4exp/Qwen3.8-Flash-Next-UD-IQ2_XS-00001-of-00003.gguf");
    if !p.exists() { return }
    let g = Gguf::open(p).unwrap();
    let mut m = Model::load(&g).unwrap();
    m.cfg.idx_top_k = 8;
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. \
        Once upon a time, in a small village").unwrap();
    let mut st = State::new(&m.cfg);
    let want: Vec<Vec<f32>> = ids.iter().map(|&t| m.step(&mut st, t)).collect();
    let (k, n) = (ids.len() - 4, ids.len());
    for chunk in [4, 64] {
        for (bk, gpu) in common::backends() {
            let mut gm = GpuModel::load(&m, gpu, 256, chunk, 512 << 20, 0).unwrap();
            let mut got: Vec<Vec<f32>> = ids.iter().map(|&t| gm.step(t).unwrap()).collect();
            let mut rows: Vec<usize> = (0..n).collect();
            gm.reset().unwrap();
            gm.short = 0;
            got.push(gm.prefill(&ids[..k]).unwrap());
            got.extend(gm.verify(&ids[k..]).unwrap());
            rows.extend(k - 1..n);
            let mut err = 0f32;
            for (i, (g, &r)) in got.iter().zip(&rows).enumerate() {
                let w = &want[r];
                let range = w.iter().fold(f32::MIN, |a, &b| a.max(b)) - w.iter().fold(f32::MAX, |a, &b| a.min(b));
                let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{bk} chunk {chunk} row {i} (pos {r}): argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})",
                          ops::argmax(g), ops::argmax(w));
                assert!(diff <= 0.2 * range, "row {i}: {diff} vs range {range}");
                err += diff / range / got.len() as f32;
            }
            assert!(err < 0.05, "{bk} chunk {chunk}: mean relative error {err}");
        }
    }
}

/// `step_rows` over several slots matches each sequence run alone in one slot: prefill per slot, then decode steps with
/// all slots in one forward, with a subset of the slots, and with one slot through `step`. Each row of the batched
/// forward does the same arithmetic as a single token, so the logits match bit for bit.
#[test]
fn slots_match_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village by the sea, there"]
        .iter().map(|s| tok.encode(s).unwrap()).collect();
    // Which slots decode at each step; the last one decodes slot 1 alone through `step`.
    let plan: [&[usize]; 6] = [&[0, 1, 2], &[0, 1, 2], &[0, 2], &[1, 2], &[0, 1, 2], &[1]];
    let open = |bk: &str| -> Option<Box<dyn rusting_strata::backend::Backend>> {
        match bk {
            "cuda" => rusting_strata::cuda::Gpu::new(0).ok().map(|g| Box::new(g) as _),
            _ => rusting_strata::vulkan::Vk::new(0).ok().map(|g| Box::new(g) as _),
        }
    };
    // All experts on the CPU, then the default placement, then the layers split in two parts (on the same GPU).
    for (cpu, bk, split) in [(true, false), (false, false), (false, true)].into_iter().flat_map(|(c, sp)| ["cuda", "vulkan"].map(move |b| (c, b, sp))) {
        // SAFETY: the GPU lock serializes every test that loads a model, the only readers of this variable.
        if cpu { unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") } } else { unsafe { std::env::remove_var("STRATA_EXPERT_MB") } }
        let Some(gpu) = open(bk) else { continue };
        let mut gm = if split {
            // Two parts on one card: a big file (BF16) leaves the second part too little VRAM for the slots.
            match GpuModel::load_split(&m, vec![gpu, open(bk).unwrap()], 256, 4, 512 << 20, 0, 3) {
                Ok(g) => g,
                Err(e) => { eprintln!("slots_match_single {bk} split: skipped ({e})"); continue; }
            }
        } else {
            GpuModel::load_slots(&m, gpu, 256, 4, 512 << 20, 3).unwrap()
        };
        gm.adapt_every = 0;
        // Reference: each prompt alone in slot 0, greedy, as many steps as the plan gives its slot. The placement is
        // fixed (no adaptation), so only the batching differs.
        let mut want: Vec<Vec<Vec<f32>>> = vec![];
        let mut toks: Vec<Vec<u32>> = vec![];
        for (s, ids) in prompts.iter().enumerate() {
            gm.reset().unwrap();
            let mut l = vec![gm.prefill(ids).unwrap()];
            let mut t = vec![];
            for _ in plan.iter().filter(|r| r.contains(&s)) {
                t.push(ops::argmax(l.last().unwrap()) as u32);
                l.push(gm.step(*t.last().unwrap()).unwrap());
            }
            want.push(l);
            toks.push(t);
        }
        let mut got: Vec<Vec<Vec<f32>>> = vec![vec![]; 3];
        for (s, ids) in prompts.iter().enumerate() {
            gm.use_slot(s);
            gm.reset().unwrap();
            got[s].push(gm.prefill(ids).unwrap());
        }
        for (i, rows) in plan.iter().enumerate() {
            let rt: Vec<(usize, u32)> = rows.iter().map(|&s| (s, toks[s][got[s].len() - 1])).collect();
            if i == plan.len() - 1 {
                gm.use_slot(rows[0]);
                got[rows[0]].push(gm.step(rt[0].1).unwrap());
            } else {
                // Every other row asks for its logits; all rows return their argmax.
                let rl: Vec<(usize, u32, bool)> = rt.iter().enumerate().map(|(i, &(s, t))| (s, t, i % 2 == 0)).collect();
                let out = gm.step_rows(&rl).unwrap();
                for (&(s, _, wl), (t, l)) in rl.iter().zip(out) {
                    let w = &want[s][got[s].len()];
                    assert_eq!(t, ops::argmax(w) as u32, "{bk} cpu experts {cpu} split {split} slot {s}: greedy token");
                    got[s].push(if wl { l } else { assert!(l.is_empty()); w.clone() });
                }
            }
        }
        // Decode steps of slot 0 between the prefill chunks of slot 1 (`serve --parallel`) change neither.
        gm.short = 1;
        let run = |gm: &mut GpuModel, inter: bool| {
            gm.use_slot(0);
            gm.reset().unwrap();
            let mut t = ops::argmax(&gm.prefill(&prompts[0]).unwrap()) as u32;
            gm.use_slot(1);
            gm.reset().unwrap();
            let mut l0 = vec![];
            let mut dec = |g: &mut GpuModel| -> anyhow::Result<()> {
                // As `serve` does before a batched step: the decoding slot becomes current (issue #195).
                g.use_slot(0);
                let l = g.step_rows(&[(0, t, true)])?.pop().unwrap().1;
                t = ops::argmax(&l) as u32;
                l0.push(l);
                Ok(())
            };
            let l1 = if inter { gm.prefill_with(&prompts[2], &mut dec).unwrap() } else {
                for _ in 0..prompts[2].len().div_ceil(4) - 1 { dec(gm).unwrap(); }
                gm.use_slot(1);
                gm.prefill(&prompts[2]).unwrap()
            };
            (l0, l1)
        };
        let (want0, want1) = run(&mut gm, false);
        let (got0, got1) = run(&mut gm, true);
        assert!(want0.len() >= 2, "{bk}: prompt fits one chunk");
        assert!(got0 == want0 && got1 == want1, "{bk} cpu experts {cpu} split {split}: decode between prefill chunks");
        gm.short = 32;
        // A conversation parked in slot 0 continues in slot 2, which never saved a state (split models do not park).
        if !split {
            gm.cache_ram = 1 << 30;
            gm.use_slot(0);
            let (a, b) = (&prompts[2], &prompts[1]);
            let long: Vec<u32> = a.iter().chain(b).copied().collect();
            gm.prefill_cached(a, 0, a.len() - 1).unwrap();
            gm.prefill_cached(b, 0, b.len() - 1).unwrap();
            gm.use_slot(2);
            let (l, reused) = gm.prefill_cached(&long, 0, long.len() - 1).unwrap();
            assert_eq!(reused, a.len() - 1, "{bk}: parked state not taken back");
            gm.reset().unwrap();
            assert_eq!(l, gm.prefill(&long).unwrap(), "{bk}: unparked state");
        }
        for s in 0..3 {
            assert_eq!(got[s].len(), want[s].len());
            for (i, (g, w)) in got[s].iter().zip(&want[s]).enumerate() {
                let diff = g.iter().zip(w).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
                eprintln!("{bk} cpu experts {cpu} split {split} slot {s} row {i}: argmax {} vs {}, max |dlogit| {diff}", ops::argmax(g), ops::argmax(w));
                assert_eq!(g, w, "{bk} cpu experts {cpu} split {split} slot {s} row {i}");
            }
        }
    }
    unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
}

/// An image prompt prefilled on the CPU, uploaded into the GPU, and decoded there: the logits match the CPU prefill,
/// the RoPE position after the image is decoupled from the KV row, and greedy decoding names the image color.
#[test]
fn gpu_image_prefill_matches_cpu() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let Some(mm) = common::mmproj_path() else { return };
    // Place experts in layer order, as prefill_matches_reference does: from the routing profile that earlier runs
    // write, this test's error depended on what ran before (on a card that holds part of the experts, one commit
    // measured 4.9% or 7.25% of the range). Put back when the test ends, so later tests keep their own placement.
    let _fixed = common::EnvVar::set(&_gpu, "STRATA_FIXED_EXPERTS", "1");
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let proj = rusting_strata::vision::VisionProjector::open(&mm).unwrap();
    let img = image::RgbImage::from_pixel(128, 128, image::Rgb([200, 0, 0]));
    let pre = proj.preprocess(&img).unwrap();
    let (nx, ny) = proj.count_tokens(pre.width, pre.height).unwrap();
    let feats = proj.encode(&pre).unwrap();
    let prompt = "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>\nWhat is the main color of this image? Answer with one word.<|im_end|>\n<|im_start|>assistant\n";
    let ids = tok.encode(prompt).unwrap();
    let (start, end, pad) = (
        tok.token_id("<|vision_start|>").unwrap(),
        tok.token_id("<|vision_end|>").unwrap(),
        tok.token_id("<|image_pad|>").unwrap(),
    );
    let p = rusting_strata::vision::expand_images(&ids, start, end, pad, &[(nx, ny)]).unwrap();
    let mut st = State::new(&m.cfg);
    let want = rusting_strata::vision::feed_prompt(&m, &mut st, &p, &[feats.clone()]).unwrap();
    assert_eq!(st.pos, p.ids.len());
    assert_eq!(st.rope_pos, [p.next_position; 4]);

    // Chunk 0: one token per forward; 16: text runs and image rows in batched forwards.
    for ((bk, gpu), chunk) in [0, 16].into_iter().flat_map(|c| common::backends().into_iter().map(move |b| (b, c))) {
        let bk = format!("{bk} chunk {chunk}");
        eprintln!("backend {bk}");
        let lax = gpu.volta();
        let mut gm = GpuModel::load(&m, gpu, 256, chunk, 512 << 20, 0).unwrap();
        gm.adapt_every = 0;
        let got = gm.prefill_image(&p, &[feats.clone()]).unwrap();
        assert_eq!(gm.pos, p.ids.len(), "backend {bk}: KV rows");
        let range = want.iter().fold(f32::MIN, |a, &b| a.max(b)) - want.iter().fold(f32::MAX, |a, &b| a.min(b));
        let diff = got.iter().zip(&want).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
        eprintln!("backend {bk}: argmax {} vs {}, max |dlogit| {diff:.4} (range {range:.2})", ops::argmax(&got), ops::argmax(&want));
        assert_eq!(ops::argmax(&got), ops::argmax(&want), "backend {bk}");
        // qwen4exp (hyper-connections, PLE) drifts further from the CPU; qwen4exp_gpu_matches_cpu allows 10% too. So do
        // GPUs below sm_80 (`volta`): with the experts in layer order the default model is off by 5.5% of the range at
        // one token a forward and 6.4% batched on a GTX 1660 SUPER, and by 8.0% and 7.0% on a T4.
        let tol = if m.cfg.hc_n > 0 || lax { 0.1 } else { 0.05 };
        assert!(diff <= tol * range, "backend {bk}: {diff} vs range {range}");

        let mut next = ops::argmax(&got) as u32;
        let mut text = String::new();
        for _ in 0..64 {
            text.push_str(&tok.decode(&[next]).unwrap());
            if text.to_ascii_lowercase().contains("red") { break; }
            // The image prompt dropped the draft head: drafted decode must fall back to plain steps.
            next = gm.spec_step(next, 0, &mut ops::Sampler::greedy()).unwrap().1;
        }
        eprintln!("backend {bk}: generated {text:?}");
        assert!(text.to_ascii_lowercase().contains("red"), "backend {bk}: {text:?}");
    }
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) }

/// CPU reference logits of `ids` at its last token, then after each of `toks`.
fn cpu_logits(m: &Model, ids: &[u32], toks: &[u32]) -> Vec<Vec<f32>> {
    let mut st = State::new(&m.cfg);
    let mut l = vec![ids.iter().map(|&t| m.step(&mut st, t)).last().unwrap()];
    for &t in toks { l.push(m.step(&mut st, t)); }
    l
}

/// Checks the logits of a batched path against single decode. A dense model must stay within 0.5 of it. A MoE model's
/// two paths each lie 1 to 2 off the CPU reference (a routing near-tie sends a token to other experts), so there the
/// batched path's mean distance to the CPU must stay near single decode's: `gaps` holds (batched - CPU, single - CPU,
/// batched - single) a row. Returns the largest batched - single difference.
fn check_gaps(what: &str, moe: bool, gaps: &[(f32, f32, f32)]) -> f32 {
    let mean = |f: fn(&(f32, f32, f32)) -> f32| gaps.iter().map(f).sum::<f32>() / gaps.len() as f32;
    let worst = gaps.iter().map(|g| g.2).fold(0f32, f32::max);
    let (b, s) = (mean(|g| g.0), mean(|g| g.1));
    eprintln!("{what}: largest logit difference {worst}, mean distance to the CPU {b} (single {s})");
    if moe { assert!(b <= 1.5 * s + 0.1, "{what}: batched rows {b} from the CPU on average, single decode {s}"); }
    else { assert!(worst < 0.5, "{what}: logits differ by {worst}"); }
    worst
}

/// `step_batch` (decode of more than `STEP_ROWS` slots on the GEMM kernels) against each prompt decoded alone through
/// `step`, teacher-forced with the tokens of the single run. The two paths round differently, so the logits are
/// compared as `check_gaps` does and the greedy token only where the single run's top two are further apart than that.
#[test]
fn batch_matches_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village by the sea, there",
                                  "2 + 2 =", "The quick brown fox", "import numpy as np\n"].iter().map(|s| tok.encode(s).unwrap()).collect();
    // 64 slots: a step of 64 rows takes gemmd's full-tile path, the last step (63 rows) its other wide one.
    let prompts: Vec<Vec<u32>> = prompts.iter().cycle().take(64).cloned().collect();
    for (bk, gpu) in common::backends() {
    let mut gm = GpuModel::load_slots(&m, gpu, 256, 64, 512 << 20, prompts.len()).unwrap();
    if gm.batch_cap() == 0 { eprintln!("batch_matches_single {bk}: no step_batch for this model, skipped"); continue; }
    let prompts = prompts[..gm.slots()].to_vec();  // fewer when the state of all does not fit in VRAM
    const STEPS: usize = 6;
    let mut want: Vec<Vec<Vec<f32>>> = vec![];
    for ids in &prompts {
        gm.reset().unwrap();
        let mut l = vec![gm.prefill(ids).unwrap()];
        for _ in 0..STEPS { let t = ops::argmax(l.last().unwrap()) as u32; l.push(gm.step(t).unwrap()); }
        want.push(l);
    }
    // The CPU reference of each distinct prompt, teacher-forced with the single run's tokens.
    let cpu: Vec<Vec<Vec<f32>>> = (0..6).map(|p| {
        let toks: Vec<u32> = want[p][..STEPS].iter().map(|l| ops::argmax(l) as u32).collect();
        cpu_logits(&m, &prompts[p], &toks)
    }).collect();
    for (s, ids) in prompts.iter().enumerate() {
        gm.use_slot(s);
        gm.reset().unwrap();
        gm.prefill(ids).unwrap();
    }
    let (mut gaps, mut flips) = (vec![], vec![]);
    for i in 0..STEPS {
        // The last step leaves slot 2 out: rows need not be all the slots.
        let rows: Vec<(usize, u32, bool)> = (0..prompts.len()).filter(|&s| i + 1 < STEPS || s != 2)
            .map(|s| (s, ops::argmax(&want[s][i]) as u32, s % 2 == 0)).collect();
        let got = gm.step_batch(&rows).unwrap();
        for (&(s, _, logits), (t, l)) in rows.iter().zip(&got) {
            let w = &want[s][i + 1];
            let top = ops::argmax(w);
            let second = w.iter().enumerate().filter(|&(j, _)| j != top).map(|(_, &v)| v).fold(f32::MIN, f32::max);
            if *t as usize != top { flips.push((s, i, w[top] - second)); }
            assert_eq!(l.is_empty(), !logits);
            if logits { let c = &cpu[s % 6][i + 1]; gaps.push((max_diff(l, c), max_diff(w, c), max_diff(l, w))); }
        }
    }
    let worst = check_gaps(&format!("batch_matches_single {bk}"), gm.is_moe(), &gaps);
    // Logits that far apart can swap two tokens closer than twice that.
    for (s, i, margin) in flips { assert!(margin < 2.0 * worst.max(0.25), "{bk} slot {s} step {i}: other token at margin {margin}"); }
    }
}

/// Time of one `step_batch` forward at 16 to 128 rows (no logits read back). A speed check, not a test:
/// `cargo test --release --test gpu_model batch_speed -- --ignored --nocapture`.
#[test]
#[ignore]
fn batch_speed() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load_slots(&m, gpu, 4096, 128, 512 << 20, 128).unwrap();
        if gm.batch_cap() == 0 { continue; }
        for s in 0..gm.slots() { gm.use_slot(s); gm.reset().unwrap(); gm.prefill(&[1, 2, 3, 4]).unwrap(); }
        let most = gm.batch_cap().min(gm.slots());
        for n in std::env::var("STRATA_BATCH_N").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect::<Vec<usize>>()).unwrap_or(vec![16, 32, 48, 64, 128]).into_iter().filter(|&n| n <= most) {
            // Distinct tokens: a MoE routes them to different experts, as in real serving.
            let rows: Vec<(usize, u32, bool)> = (0..n).map(|s| (s, 1000 + 131 * s as u32, false)).collect();
            gm.step_batch(&rows).unwrap();
            let t = std::time::Instant::now();
            for _ in 0..20 { gm.step_batch(&rows).unwrap(); }
            let ms = t.elapsed().as_secs_f64() * 1e3 / 20.0;
            eprintln!("batch_speed {bk}: {n} rows {ms:.2} ms a step, {:.0} tok/s", n as f64 * 1e3 / ms);
            if n <= rusting_strata::gpu_model::STEP_ROWS {
                gm.step_rows(&rows).unwrap();
                let t = std::time::Instant::now();
                for _ in 0..20 { gm.step_rows(&rows).unwrap(); }
                let ms = t.elapsed().as_secs_f64() * 1e3 / 20.0;
                eprintln!("batch_speed {bk}: {n} rows step_rows {ms:.2} ms a step");
            }
        }
    }
}

/// Slots of a model without experts start with a small KV cache and grow it on demand: a prompt past the start size
/// and decode steps across a doubling give the logits of a model whose cache holds the whole context, and a reset
/// slot (whose cache shrinks back) does too.
#[test]
fn slot_kv_grows() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.is_moe() { return eprintln!("SKIP: MoE slots keep the whole context"); }
    // Slot 0 grows to 1024 in its prefill and to 2048 while decoding; slot 1 grows to 1024 while decoding.
    let ids = |n: usize, k: u32| -> Vec<u32> { (0..n as u32).map(|i| 100 + (i * 7919 + k) % 20000).collect() };
    let prompts = [ids(1000, 0), ids(500, 3)];
    let steps = 40;
    for (bk, _) in common::backends() {
        let run = |gm: &mut GpuModel, s: usize, ids: &[u32]| -> Vec<Vec<f32>> {
            gm.use_slot(s);
            gm.reset().unwrap();
            vec![gm.prefill(ids).unwrap()]
        };
        let open = || common::backends().into_iter().find(|b| b.0 == bk).unwrap().1;
        let mut one = GpuModel::load(&m, open(), 2048, 256, 512 << 20, 0).unwrap();
        let mut want = vec![];
        for p in &prompts {
            let mut l = run(&mut one, 0, p);
            for _ in 0..steps { let t = ops::argmax(l.last().unwrap()) as u32; l.push(one.step(t).unwrap()); }
            want.push(l);
        }
        drop(one);
        let mut gm = GpuModel::load_slots(&m, open(), 2048, 256, 512 << 20, 2).unwrap();
        let mut got: Vec<Vec<Vec<f32>>> = prompts.iter().enumerate().map(|(s, p)| run(&mut gm, s, p)).collect();
        for _ in 0..steps {
            let rows: Vec<(usize, u32, bool)> = (0..2).map(|s| (s, ops::argmax(got[s].last().unwrap()) as u32, true)).collect();
            for (s, (_, l)) in gm.step_rows(&rows).unwrap().into_iter().enumerate() { got[s].push(l); }
        }
        for s in 0..2 { assert_eq!(got[s], want[s], "{bk} slot {s}"); }
        assert_eq!(run(&mut gm, 0, &prompts[1])[0], want[1][0], "{bk}: slot 0 after its reset");
    }
}

/// `step_batch` on a model split over two devices (the same GPU opened twice) gives the bits of one device, and one
/// device gives the same bits twice (two CUDA streams raced in the batched DeltaNet GEMMs). No expert slots and a fixed
/// CPU share: half the missed experts run on the CPU, half are staged.
#[test]
fn split_batch_matches_one_part() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open_with_moe_options(&p, rusting_strata::gguf::MoeOptions { cpu_frac: Some(0.5), ..Default::default() }).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village by the sea, there",
                                  "2 + 2 =", "The quick brown fox", "import numpy as np\n"].iter().map(|s| tok.encode(s).unwrap()).collect();
    // SAFETY: the GPU lock serializes every test that loads a model, the only readers of these variables.
    unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") };
    for bk in ["cuda", "vulkan"] {
        let open = || -> Option<Box<dyn rusting_strata::backend::Backend>> {
            Some(match bk { "cuda" => Box::new(rusting_strata::cuda::Gpu::new(0).ok()?), _ => Box::new(rusting_strata::vulkan::Vk::new(0).ok()?) })
        };
        let Some(one) = open() else { continue };
        let run = |gm: &mut GpuModel| -> Vec<(u32, Vec<f32>)> {
            gm.adapt_every = 0;
            let mut out = vec![];
            // The prompts one at a time, then all in shared forwards (`prefill_slots`, as serve does), each followed
            // by batched steps.
            for shared in [false, true] {
                for s in 0..prompts.len() { gm.use_slot(s); gm.reset().unwrap(); }
                if shared {
                    let jobs: Vec<_> = prompts.iter().enumerate().map(|(s, ids)| (s, 0u64, &ids[..], 0, ids.len() - 1)).collect();
                    out.extend(gm.prefill_slots(&jobs, &mut |_| Ok(())).unwrap().into_iter().map(|(l, _)| (0, l)));
                } else {
                    for (s, ids) in prompts.iter().enumerate() { gm.use_slot(s); out.push((0, gm.prefill(ids).unwrap())); }
                }
                let mut toks: Vec<u32> = vec![11; prompts.len()];
                for _ in 0..4 {
                    let rows: Vec<(usize, u32, bool)> = toks.iter().enumerate().map(|(s, &t)| (s, t, true)).collect();
                    let got = gm.step_batch(&rows).unwrap();
                    toks = got.iter().map(|r| r.0).collect();
                    out.extend(got);
                }
            }
            out
        };
        let mut gm = GpuModel::load_slots(&m, one, 256, 16, 512 << 20, prompts.len()).unwrap();
        if gm.batch_cap() == 0 { eprintln!("split_batch_matches_one_part {bk}: no step_batch for this model, skipped"); continue; }
        if !gm.is_moe() { eprintln!("split_batch_matches_one_part {bk}: a dense model batches in one part only, skipped"); continue; }
        let want = run(&mut gm);
        assert!(run(&mut gm) == want, "{bk}: two runs of step_batch on one part differ");
        drop(gm);
        let mut sp = GpuModel::load_split(&m, vec![open().unwrap(), open().unwrap()], 256, 16, 512 << 20, 0, prompts.len()).unwrap();
        assert!(sp.batch_cap() > 0, "{bk}: no step_batch on the split model");
        let got = run(&mut sp);
        assert!(got == want, "{bk}: split step_batch differs from one part");
    }
    unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
}

/// `prefill_slots` (several prompts in shared forwards, one of them continuing a saved state) against `prefill_cached`
/// of each prompt alone, compared as `check_gaps` does.
#[test]
fn prefill_slots_matches_single() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompts: Vec<Vec<u32>> = ["The capital of France is", "def fib(n):\n    return", "Once upon a time, in a small village by the sea, there lived",
                                  "2 + 2 ="].iter().map(|s| tok.encode(s).unwrap()).collect();
    for (bk, gpu) in common::backends() {
    // Chunk 16: the 4 prompts take more than one forward (and more rows than the 6 slots of attention partials).
    let mut gm = GpuModel::load_slots(&m, gpu, 256, 16, 512 << 20, 6).unwrap();
    if gm.batch_cap() == 0 { eprintln!("prefill_slots_matches_single {bk}: no step_batch for this model, skipped"); continue; }
    let want: Vec<Vec<f32>> = prompts.iter().map(|ids| { gm.reset().unwrap(); gm.prefill(ids).unwrap() }).collect();
    gm.reset().unwrap();
    // Slot 1 holds the first 3 tokens of prompt 2 as its saved state.
    gm.use_slot(1);
    gm.prefill_cached(&prompts[2][..4], 0, 3).unwrap();
    let jobs: Vec<(usize, u64, &[u32], usize, usize)> = prompts.iter().enumerate()
        .map(|(i, ids)| ([3, 0, 1, 5][i], 0, &ids[..], if i == 0 { 2 } else { 0 }, ids.len() - 1)).collect();
    let mut calls = 0;
    let got = gm.prefill_slots(&jobs, &mut |_| { calls += 1; Ok(()) }).unwrap();
    assert!(calls > 0, "one forward took every row");
    let cpu: Vec<Vec<Vec<f32>>> = prompts.iter().zip(&want).map(|(ids, w)| cpu_logits(&m, ids, &[ops::argmax(w) as u32])).collect();
    let mut gaps = vec![];
    for (i, ((l, reused), w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(*reused, if i == 2 { 3 } else { 0 }, "{bk} prompt {i}");
        gaps.push((max_diff(l, &cpu[i][0]), max_diff(w, &cpu[i][0]), max_diff(l, w)));
    }
    // Decode goes on from the prefilled slots.
    let rows: Vec<(usize, u32, bool)> = jobs.iter().zip(&want).map(|(j, w)| (j.0, ops::argmax(w) as u32, true)).collect();
    let next = gm.step_batch(&rows).unwrap();
    for (i, ids) in prompts.iter().enumerate() {
        gm.use_slot(2);
        gm.reset().unwrap();
        gm.prefill(ids).unwrap();
        let w = gm.step(ops::argmax(&want[i]) as u32).unwrap();
        gaps.push((max_diff(&next[i].1, &cpu[i][1]), max_diff(&w, &cpu[i][1]), max_diff(&next[i].1, &w)));
    }
    check_gaps(&format!("prefill_slots_matches_single {bk}"), gm.is_moe(), &gaps);
    }
}

fn argmaxes(gm: &mut GpuModel, ids: &[u32]) -> Vec<usize> {
    gm.reset().unwrap();
    ids.iter().map(|&t| ops::argmax(&gm.step(t).unwrap())).collect()
}

/// `vram_reserve` gives expert slots back and takes them again: the shrunk cache answers with its experts on the
/// CPU, and growing back restores every slot (and, where the card held every expert, the tokens of before).
#[test]
fn vram_reserve_shrinks_and_regrows_the_expert_cache() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if !m.cfg.is_moe() { return eprintln!("SKIP: not a MoE model"); }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("The capital of France is").unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 0, 512 << 20, 0).unwrap();
        let (full, all_in) = gm.cache.as_ref().map(|c| (c.slots(), c.fully_resident())).unwrap();
        let before = argmaxes(&mut gm, &ids);
        let v = gm.vram_reserve(Some(usize::MAX / 2)).unwrap();
        let small = gm.cache.as_ref().unwrap().slots();
        assert!(small < full, "{bk}: {small} of {full} slots after the shrink: {v}");
        let mib = |k: &str| v[k].as_u64().unwrap();
        assert!(mib("vram_free_mib") * 10 >= (mib("expert_cache_full_mib") - mib("expert_cache_mib")) * 9, "{bk}: the freed slots are not free VRAM yet: {v}");
        let misses = gm.misses;
        let shrunk = argmaxes(&mut gm, &ids);
        assert!(gm.misses > misses, "{bk}: the shrunk cache runs experts on the CPU");
        assert_eq!(tok.decode(&[*shrunk.last().unwrap() as u32]).unwrap().trim(), "Paris", "{bk}");
        let v = gm.vram_reserve(None).unwrap();
        // The engine takes more VRAM after the load, out of the margin, so a full card gets a few slots less back.
        let back = gm.cache.as_ref().unwrap().slots();
        assert!(if all_in { back == full } else { back * 20 >= full * 19 }, "{bk}: regrown: {v}");
        if all_in { assert_eq!(argmaxes(&mut gm, &ids), before, "{bk}: every expert back in VRAM"); }
    }
}

/// A LoRA GGUF (F32, llama.cpp names `<target>.lora_a` / `.lora_b`) with `adapter.lora.alpha` = rank, so m = scale.
/// Each target is (name, in_dim, out_dim, n_expert); the factors are small random values.
fn lora_file(targets: &[(String, usize, usize, usize)], rank: usize, sa: f32, sb: f32) -> std::path::PathBuf {
    let mut seed = 0x2545_f491_4f6c_dd1du64;
    let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; (seed >> 40) as f32 / (1u64 << 23) as f32 - 1.0 };
    let s = |b: &mut Vec<u8>, v: &str| { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); };
    let (mut b, mut data, mut off) = (Vec::new(), Vec::new(), 0u64);
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((2 * targets.len() as u64).to_le_bytes());
    b.extend(1u64.to_le_bytes());
    s(&mut b, "adapter.lora.alpha");
    b.extend(6u32.to_le_bytes());
    b.extend((rank as f32).to_le_bytes());
    for (name, in_dim, out_dim, ne) in targets {
        for (suf, dims, sc) in [("lora_a", [*in_dim, rank, *ne], sa), ("lora_b", [rank, *out_dim, *ne], sb)] {
            s(&mut b, &format!("{name}.{suf}"));
            let nd = if *ne > 1 { 3 } else { 2 };
            b.extend((nd as u32).to_le_bytes());
            for d in &dims[..nd] { b.extend((*d as u64).to_le_bytes()); }
            b.extend(0u32.to_le_bytes());
            b.extend(off.to_le_bytes());
            let n: usize = dims.iter().product();
            for _ in 0..n { data.extend((rnd() * sc).to_le_bytes()); }
            while data.len() % 32 != 0 { data.push(0); }
            off = data.len() as u64;
        }
    }
    while b.len() % 32 != 0 { b.push(0); }
    b.extend(data);
    let p = std::env::temp_dir().join(format!("strata-gpu-lora-{}.gguf", std::process::id()));
    std::fs::write(&p, &b).unwrap();
    p
}

/// GPU with a LoRA on the last layer's routed `ffn_down_exps` (per expert, run time): decode matches the old path (host
/// deltas), and decode and chunked prefill add the same delta as the CPU, with experts on the GPU and on the CPU
/// worker. The last layer only: on an earlier one the delta moves near-tie routes after it, and a sum in another order
/// is then a different token.
#[test]
fn gpu_lora_matches_cpu_reference() {
    let _gpu = common::gpu_lock();
    unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") }
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    let c = &m.cfg;
    let Some(name) = (0..c.n_layer).rev().map(|i| format!("blk.{i}.ffn_down_exps.weight")).find(|n| m.w.get(n).is_ok()) else {
        eprintln!("SKIP: no routed experts");
        return;
    };
    let lp = lora_file(&[(name, c.n_ff_exp, c.n_embd, c.n_expert)], 4, 0.05, 3.0);
    let ml = Model::load_with_lora(&g, &[(lp.to_str().unwrap().to_string(), 1.0)]);
    std::fs::remove_file(&lp).ok();
    let ml = ml.unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("Rust is a multi-paradigm, general-purpose programming language that emphasizes performance, type \
                          safety, and concurrency. It enforces memory safety without a garbage collector.").unwrap();
    // Past `short` (32), so `prefill` takes the chunked path.
    assert!(ids.len() > 32, "{} tokens", ids.len());
    let cpu = |m: &Model| { let mut st = State::new(&m.cfg); let mut l = vec![]; for &t in &ids { l = m.step(&mut st, t); } l };
    let (cb, cl) = (cpu(&m), cpu(&ml));
    let diff = |a: &[f32], b: &[f32]| a.iter().zip(b).fold(0f32, |x, (p, q)| x.max((p - q).abs()));
    let sub = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(p, q)| p - q).collect::<Vec<f32>>();
    let effect = diff(&cb, &cl);
    eprintln!("CPU LoRA effect max |dlogit| {effect:.4}");
    assert!(effect > 0.5, "the adapter must change the logits: {effect}");
    for margin in [usize::MAX / 2, 512 << 20] {
        // (backend, prefill logits, last decode logits); `host`: the deltas added on the host as on the old path.
        let run = |mm: &Model, host: bool| -> Vec<(&'static str, Vec<f32>, Vec<f32>)> {
            unsafe { for v in ["STRATA_LORA_HOST", "STRATA_NO_GRAPH"] { if host { std::env::set_var(v, "1") } else { std::env::remove_var(v) } } }
            let r = common::backends().into_iter().map(|(bk, gpu)| {
                let mut gm = GpuModel::load(mm, gpu, 256, 16, margin, 0).unwrap();
                gm.adapt_every = 0;
                // Decode first: the prefill's CPU share follows timing and leaves its experts in the cache.
                let mut dec = vec![];
                for &t in &ids { dec = gm.step(t).unwrap(); }
                gm.reset().unwrap();
                let pre = gm.prefill(&ids).unwrap();
                (bk, pre, dec)
            }).collect();
            unsafe { for v in ["STRATA_LORA_HOST", "STRATA_NO_GRAPH"] { std::env::remove_var(v) } }
            r
        };
        let (base, lora, old) = (run(&m, false), run(&ml, false), run(&ml, true));
        for (((bk, bp, bd), (_, lp, ld)), (_, _, od)) in base.into_iter().zip(lora).zip(old) {
            let eo = diff(&ld, &od);
            eprintln!("{bk}, margin {margin}: decode against the old path {eo:.5}");
            assert!(eo < 0.01 * effect, "{bk}: decode {eo} off the old path, effect {effect}");
            for (what, b, l) in [("prefill", &bp, &lp), ("decode", &bd, &ld)] {
                // The delta on the GPU against the delta on the CPU: a missing or doubled one is off by the whole effect.
                let (eb, el, ed) = (diff(b, &cb), diff(l, &cl), diff(&sub(l, b), &sub(&cl, &cb)));
                eprintln!("{bk}, margin {margin}, {what}: error base {eb:.4} LoRA {el:.4}, delta error {ed:.4}");
                assert!(el <= 1.5 * eb + 0.05 * effect, "{bk} {what}: LoRA error {el} against {eb} without");
                assert!(ed < 0.35 * effect, "{bk} {what}: delta off by {ed}, effect {effect}");
            }
        }
    }
}

/// STRATA_QWEN4_DFLASH2 points to the converted companion GGUF.
#[test]
fn qwen4_dflash2_matches_greedy() {
    let _gpu = common::gpu_lock();
    let Some(path) = std::env::var_os("STRATA_QWEN4_DFLASH2") else { return };
    let Some(p) = common::qwen4_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let aux = Gguf::open(std::path::Path::new(&path)).unwrap();
    let m = Model::load_with_aux(&g, Some(&aux), &[]).unwrap();
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let ids = tok.encode("Write a Rust function that sorts an array of integers.\n```rust\nfn sort").unwrap();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 16, 1024 << 20, 3).unwrap();
        assert!(gm.has_dflash());
        gm.adapt_every = 0;
        gm.short = 0;
        let mut t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let mut plain = Vec::new();
        for _ in 0..48 {
            plain.push(t);
            t = gm.step_greedy(t).unwrap();
        }
        gm.reset().unwrap();
        t = ops::argmax(&gm.prefill(&ids).unwrap()) as u32;
        let mut spec = Vec::new();
        while spec.len() < plain.len() {
            let (block, next, _) = gm.dflash_spec_step(t, &mut ops::Sampler::greedy()).unwrap();
            spec.extend(block);
            t = next;
        }
        eprintln!("{bk} DFlash2 accepted {}/{}", gm.drafts.1, gm.drafts.0);
        assert!(gm.drafts.1 > 0);
        assert_eq!(&spec[..plain.len()], plain, "{bk}");
    }
}

/// `step_rows` across two slots with opposite `cvec` settings, then swapped on the next step (replaying the same
/// graph key), on both a single device (`load_slots`) and a 2-part split (`load_split`, steered layer on part 1).
#[cfg(feature = "cvec")]
#[test]
fn cvec_step_rows_opposite_slots_and_swap() {
    use rusting_strata::cvec::{CvecHost, CvecMode};
    let _gpu = common::gpu_lock();

    let dir = std::env::temp_dir().join(format!("strata_cvec_swap_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny_2l.gguf");

    let mut kvs = Vec::new();
    let w_s = |b: &mut Vec<u8>, s: &str| { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); };
    let w_kv = |b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]| { w_s(b, k); b.extend(t.to_le_bytes()); b.extend(p); };
    let mut arch_v = Vec::new(); w_s(&mut arch_v, "qwen3");
    w_kv(&mut kvs, "general.architecture", 8, &arch_v);
    w_kv(&mut kvs, "qwen3.block_count", 4, &2u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.embedding_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &1u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.key_length", 4, &64u32.to_le_bytes());
    w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

    let mut hdr = Vec::new();
    let mut body = Vec::new();
    let mut n_tensors = 0u64;
    let mut seed = 1usize;
    let mut add_t = |name: &str, dims: &[u64], scale: f32| {
        w_s(&mut hdr, name);
        hdr.extend((dims.len() as u32).to_le_bytes());
        for &d in dims { hdr.extend(d.to_le_bytes()); }
        hdr.extend(0u32.to_le_bytes());
        hdr.extend((body.len() as u64).to_le_bytes());
        let n: usize = dims.iter().product::<u64>() as usize;
        for i in 0..n {
            let v = if scale == 0.0 { 1.0f32 } else { (((seed * 29 + i * 13 + 3) % 89) as f32 - 44.0) * scale };
            body.extend_from_slice(&v.to_le_bytes());
        }
        seed += 1;
        while body.len() % 32 != 0 { body.push(0); }
        n_tensors += 1;
    };
    add_t("token_embd.weight", &[64, 8], 0.02);
    add_t("output_norm.weight", &[64], 0.0);
    add_t("output.weight", &[64, 8], 0.02);
    for il in 0..2 {
        add_t(&format!("blk.{il}.attn_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.ffn_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.attn_q_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.attn_k_norm.weight"), &[64], 0.0);
        add_t(&format!("blk.{il}.attn_q.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.attn_k.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.attn_v.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.attn_output.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.ffn_gate.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.ffn_up.weight"), &[64, 64], 0.01);
        add_t(&format!("blk.{il}.ffn_down.weight"), &[64, 64], 0.01);
    }
    let mut gg = Vec::new();
    gg.extend(b"GGUF");
    gg.extend(3u32.to_le_bytes());
    gg.extend(n_tensors.to_le_bytes());
    gg.extend(8u64.to_le_bytes());
    gg.extend(kvs);
    gg.extend(hdr);
    while gg.len() % 32 != 0 { gg.push(0); }
    gg.extend(body);
    std::fs::write(&path, &gg).unwrap();

    let g = Gguf::open(&path).unwrap();
    let mut m = Model::load(&g).unwrap();
    let mut dir_v = vec![0.0f32; 2 * 64];
    for i in 0..64 { dir_v[64 + i] = if i % 2 == 0 { 2.0 } else { -2.0 }; }
    let host = CvecHost {
        dir: dir_v,
        s: vec![0.0, 1.0],
        steered: vec![false, true],
        mode: CvecMode::Add,
        first: 1,
        last: 1,
        n_embd: 64,
        default_on: true,
        digest: 42,
        summary: "add:1-1 (1 steered)".to_string(),
    };
    m.set_cvec(host.clone());

    let schedule: [(u32, (bool, bool)); 3] = [
        (1, (true, false)),
        (2, (false, true)),
        (3, (true, false)),
    ];
    let mut st0 = State::new(&m.cfg);
    let mut st1 = State::new(&m.cfg);
    let mut cpu_ref = Vec::with_capacity(schedule.len());
    for (step_idx, &(tok, (s0_on, s1_on))) in schedule.iter().enumerate() {
        m.set_cvec_enabled(s0_on);
        let l0 = m.step(&mut st0, tok);
        m.set_cvec_enabled(s1_on);
        let l1 = m.step(&mut st1, tok);
        let slot_gap = max_diff(&l0, &l1);
        assert!(slot_gap > 0.1, "CPU step {step_idx}: slots must differ (gap={slot_gap})");
        cpu_ref.push([l0, l1]);
    }

    let run_and_check = |label: &str, gm: &mut GpuModel| {
        gm.set_cvec(&host).unwrap();
        // Capture single-slot GPU baselines for each slot's exact toggle schedule.
        let mut gpu_ref = [[Vec::new(), Vec::new()], [Vec::new(), Vec::new()], [Vec::new(), Vec::new()]];
        for s in 0..2 {
            gm.use_slot(0);
            gm.reset().unwrap();
            for (step_idx, &(tok, pair)) in schedule.iter().enumerate() {
                let on = if s == 0 { pair.0 } else { pair.1 };
                gm.set_slot_cvec(0, on).unwrap();
                gpu_ref[step_idx][s] = gm.step(tok).unwrap();
            }
        }
        // Reset both slots and run batched `step_rows` with opposite settings, swapping on subsequent steps.
        gm.use_slot(0);
        gm.reset().unwrap();
        gm.use_slot(1);
        gm.reset().unwrap();
        for (step_idx, &(tok, (s0_on, s1_on))) in schedule.iter().enumerate() {
            gm.set_slot_cvec(0, s0_on).unwrap();
            gm.set_slot_cvec(1, s1_on).unwrap();
            let out = gm.step_rows(&[(0, tok, true), (1, tok, true)]).unwrap();
            assert_eq!(out.len(), 2, "{label} step {step_idx}");
            let (mut cpu_d, mut gpu_d) = ([0.0f32; 2], [0.0f32; 2]);
            for s in 0..2 {
                let want_tok = ops::argmax(&cpu_ref[step_idx][s]);
                assert_eq!(out[s].0 as usize, want_tok, "{label} step {step_idx} slot {s} argmax");
                cpu_d[s] = max_diff(&out[s].1, &cpu_ref[step_idx][s]);
                gpu_d[s] = max_diff(&out[s].1, &gpu_ref[step_idx][s]);
                assert!(gpu_d[s] < 1e-4, "{label} step {step_idx} slot {s}: vs single GPU max_diff={}", gpu_d[s]);
                assert!(cpu_d[s] < 1e-2, "{label} step {step_idx} slot {s}: vs CPU max_diff={}", cpu_d[s]);
            }
            let slot_gap = max_diff(&out[0].1, &out[1].1);
            assert!(slot_gap > 0.1, "{label} step {step_idx}: slots must differ (gap={slot_gap})");
            eprintln!(
                "{label} step {step_idx} ({s0_on}/{s1_on}): tok=({}, {}) vs_gpu=({:.2e}, {:.2e}) vs_cpu=({:.2e}, {:.2e}) slot_gap={slot_gap:.3}",
                out[0].0, out[1].0, gpu_d[0], gpu_d[1], cpu_d[0], cpu_d[1]
            );
        }
    };

    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load_slots(&m, gpu, 64, 0, 0, 2).unwrap();
        run_and_check(&format!("{bk} 1-part"), &mut gm);
        drop(gm);

        let open = || -> Option<Box<dyn rusting_strata::backend::Backend>> {
            Some(match bk {
                "cuda" => Box::new(rusting_strata::cuda::Gpu::new(0).ok()?),
                "vulkan" => Box::new(rusting_strata::vulkan::Vk::new(0).ok()?),
                "hip" => Box::new(rusting_strata::hip::Gpu::new(0).ok()?),
                _ => return None,
            })
        };
        if let (Some(g0), Some(g1)) = (open(), open()) {
            let mut sp = GpuModel::load_split(&m, vec![g0, g1], 64, 0, 0, 0, 2).unwrap();
            assert_eq!(sp.part_layers(), vec![1, 1], "{bk}: expected 1 layer per part");
            run_and_check(&format!("{bk} 2-part"), &mut sp);
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn head_input_matches_final_norm() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if m.cfg.hc_n > 0 || m.cfg.hadamard.is_some() { return; }
    let norm = m.w.get("output_norm.weight").unwrap().to_f32();
    for (bk, gpu) in common::backends() {
        let mut gm = GpuModel::load(&m, gpu, 256, 4, 512 << 20, 0).unwrap();
        assert!(gm.last_head_input().is_err());
        gm.short = 0;
        for token in [1, 2, 3] {
            let logits = if token == 1 { gm.prefill(&[4, 5, 6, 7, token]).unwrap() } else { gm.step(token).unwrap() };
            let input = gm.last_head_input().unwrap();
            assert_eq!(logits.len(), m.cfg.n_vocab);
            assert_eq!(input.len(), m.cfg.n_embd);
            let mut expected = vec![0.; input.len()];
            ops::rms_norm(&gm.hidden().unwrap(), &norm, m.cfg.eps, &mut expected);
            assert!(input.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-4 * (1. + b.abs())), "{bk} token {token}");
        }
        let (logits, rows) = gm.verify_with_head_inputs(&[8, 9, 10]).unwrap();
        assert_eq!((logits.len(), rows.len()), (3, 3));
        assert_eq!(gm.last_head_input().unwrap(), rows[2]);
        let head = m.w.get("output.weight").or_else(|_| m.w.get("token_embd.weight")).unwrap();
        for (row, want) in rows.iter().zip(logits) {
            let mut projected = vec![0.; want.len()];
            head.matvec(row, &mut projected);
            let error: f32 = projected.iter().zip(&want).map(|(x, y)| (x - y).powi(2)).sum();
            let scale: f32 = want.iter().map(|x| x * x).sum();
            assert!(error < 0.01 * scale, "{bk} head projection error {error}, scale {scale}");
        }
        gm.reset().unwrap();
        assert!(gm.last_head_input().is_err());
    }
}

/// Incremental segmented expert cache shrink/grow and numerical parity on a real MoE model.
#[test]
fn segmented_expert_cache_incremental_resize_and_parity() {
    let _gpu = common::gpu_lock();
    let Some(p) = common::model_path() else { return };
    let g = Gguf::open(&p).unwrap();
    let m = Model::load(&g).unwrap();
    if !m.cfg.is_moe() { eprintln!("SKIP: segmented resize requires a MoE model"); return; }
    let tok = Tokenizer::from_gguf(&g).unwrap();
    let prompt = tok.encode("The capital of France is Paris, and the capital of Germany is").unwrap();

    for (bk, gpu) in common::backends() {
        if !gpu.moe_indirect_supported() { eprintln!("SKIP: {bk} lacks indirect MoE addressing"); continue; }
        let _addr = common::EnvVar::set(&_gpu, "STRATA_EXPERT_ADDRESSING", "indirect");
        let mut gm = GpuModel::load(&m, gpu, 256, 32, 256 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.short = 0;
        let cache = gm.cache.as_ref().expect("MoE cache");
        assert!(cache.indirect());
        assert!(cache.fully_resident());
        let total = cache.total_experts();
        let strides = (0..m.cfg.n_layer).filter_map(|il| cache.layer(il))
            .map(|lx| (lx.mats[2].off + lx.mats[2].bytes).next_multiple_of(16));
        let min_stride = strides.clone().min().unwrap();
        let max_stride = strides.max().unwrap();
        let full_budget = cache.slot_bytes_total();
        let partial_budget = full_budget * 2 / 5;
        let smaller_budget = full_budget / 5;
        let sub_seg_budget = 4 * max_stride;
        let check_shrink = |t: rusting_strata::expert_cache::ResizeTelemetry| {
            assert!(t.actual_allocated_bytes <= t.effective_budget_bytes, "{bk}: {t:?}");
            let relocated = t.relocated_experts as u64;
            assert!((relocated * min_stride as u64..=relocated * max_stride as u64).contains(&t.dtod_bytes), "{bk}: {t:?}");
            if t.admitted_experts > 0 {
                assert!(t.weight_htod_bytes > 0);
                assert!(t.weight_htod_bytes <= t.admitted_experts as u64 * max_stride as u64);
            } else {
                assert_eq!(t.weight_htod_bytes, 0);
            }
        };

        // Baseline full-residency logits.
        let ref_pre = gm.prefill(&prompt).unwrap();
        let tok0 = ops::argmax(&ref_pre) as u32;
        let ref_dec = gm.step(tok0).unwrap();

        gm.cache.as_mut().unwrap().resize(&m, gm.gpu.as_ref(), partial_budget).unwrap();
        check_shrink(gm.cache.as_ref().unwrap().last_resize_telemetry());

        // Partial -> Smaller Partial -> Sub-segment (< 1 preferred segment) -> Full.
        gm.cache.as_mut().unwrap().resize(&m, gm.gpu.as_ref(), smaller_budget).unwrap();
        let t_p2 = gm.cache.as_ref().unwrap().last_resize_telemetry();
        check_shrink(t_p2);

        gm.cache.as_mut().unwrap().resize(&m, gm.gpu.as_ref(), sub_seg_budget).unwrap();
        let t_sub = gm.cache.as_ref().unwrap().last_resize_telemetry();
        check_shrink(t_sub);
        eprintln!("{bk}: sub-segment shrink {t_sub:?}");

        gm.cache.as_mut().unwrap().resize(&m, gm.gpu.as_ref(), full_budget).unwrap();
        assert_eq!(gm.cache.as_ref().unwrap().resident_count(), total);
        assert!(gm.cache.as_ref().unwrap().fully_resident());

        // Exercise the runtime reserve path and check that its ledger follows the live segments.
        let before = gm.ledger_snapshots().remove(0);
        assert_eq!(before.budget.expert_cache_bytes, full_budget);
        let free = gm.gpu.mem_info().unwrap().0;
        gm.vram_reserve(Some(free + full_budget - partial_budget)).unwrap();
        let shrunk = gm.ledger_snapshots().remove(0);
        let cache = gm.cache.as_ref().unwrap();
        assert!(cache.slot_bytes_total() < full_budget, "{bk}: runtime reserve did not reclaim any segments");
        assert_eq!(shrunk.budget.expert_cache_bytes + shrunk.budget.expert_segment_slack_bytes, cache.slot_bytes_total());
        assert_eq!(shrunk.budget.expert_metadata_bytes, before.budget.expert_metadata_bytes);
        gm.vram_reserve(Some(0)).unwrap();
        let restored = gm.ledger_snapshots().remove(0);
        assert_eq!(restored.budget.expert_cache_bytes, full_budget);
        assert_eq!(restored.budget.expert_segment_slack_bytes, 0);
        assert_eq!(restored.pending_peak_bytes, 0);
        assert!(gm.cache.as_ref().unwrap().fully_resident());

        // Post-cycle numerical parity must be bit-exact against pre-resize full-residency logits.
        gm.reset().unwrap();
        let post_pre = gm.prefill(&prompt).unwrap();
        let post_dec = gm.step(tok0).unwrap();
        assert_eq!(max_diff(&ref_pre, &post_pre), 0.0, "{bk}: prefill parity after resize cycles");
        assert_eq!(max_diff(&ref_dec, &post_dec), 0.0, "{bk}: decode parity after resize cycles");
        drop(gm);
        drop(_addr);
        let _addr = common::EnvVar::set(&_gpu, "STRATA_EXPERT_ADDRESSING", "contiguous");

        let Some((_, gpu_c)) = common::backends().into_iter().find(|(b, _)| *b == bk) else { continue };
        let mut gm_c = GpuModel::load(&m, gpu_c, 256, 32, 256 << 20, 0).unwrap();
        gm_c.adapt_every = 0;
        gm_c.short = 0;
        assert!(!gm_c.cache.as_ref().unwrap().indirect());
        gm_c.reset().unwrap();
        assert_eq!(max_diff(&ref_pre, &gm_c.prefill(&prompt).unwrap()), 0.0, "{bk}: contiguous prefill parity");
        assert_eq!(max_diff(&ref_dec, &gm_c.step(tok0).unwrap()), 0.0, "{bk}: contiguous decode parity");
    }
}
