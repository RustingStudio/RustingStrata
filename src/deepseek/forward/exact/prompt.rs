//! Whole prompts with `STRATA_DS_REPRODUCIBLE` on simulated cards, against one card with room for everything and the switch off: main's batch.
use super::*;
use crate::deepseek::mat::dev::exact::{chunk::CHUNKS, rows::LAUNCHED};

const M: usize = 1 << 20;
/// A layer's plain weights, and an expert.
const PLAIN: usize = 2 * M;
const EXPERT: usize = 3 * 4 * 256 * 256;
const ROOMY: [(usize, usize); 1] = [(1 << 30, 1 << 30)];
fn text(seed: u64, n: usize) -> Vec<u32> { let mut below = chunk::random(seed); (0..n).map(|_| below(64) as u32).collect() }
/// `model`, its shared expert in the routed ones' batch or, with a clamp of its own, apart.
fn either(g: &'static Gguf, budgets: &[(usize, usize)], exact: bool, joins: bool) -> (DsModel<'static>, Vec<Arc<RowsGpu>>, Log) {
    let (mut m, c, log) = model(g, budgets, false);
    if !joins { m.cfg.clamp_shexp = vec![1.5; 2]; }
    assert_eq!(m.joins(1), joins);
    if exact { m.set_exact().unwrap(); }
    log.lock().unwrap().clear();
    (m, c, log)
}
/// The logits of a prompt that goes on from what the model has read, and of `steps` forced tokens after it.
fn reply(m: &mut DsModel, prompt: &[u32], steps: u32) -> Result<Vec<Vec<u32>>> {
    let mut y = vec![bits(&m.prefill_images(prompt, &[])?)];
    for i in 0..steps { y.push(bits(&m.try_step((i * 7 + 5) % 64)?)); }
    Ok(y)
}
/// Cards with room for the layers' plain weights, split between the first two, and for about so many experts.
fn split(n: usize, slots: usize) -> Vec<(usize, usize)> { (0..n).map(|i| (PLAIN * 2 + EXPERT * (slots + 2 * i), if i == 0 && n > 1 { PLAIN } else { 1 << 30 })).collect() }

/// Prompts of these lengths on these (cards, slots), one after another with the cache as it is left, the shared expert in the batch and apart.
/// The last token is a step; before it come whole chunks of 512 and a rest. What ran is returned: `CHUNKS`, then `LAUNCHED`.
fn prompts(g: &'static Gguf, lengths: &[usize], on: &[(usize, usize)]) -> ([u64; 15], [u64; 4]) {
    let (mut chunks, mut launched) = ([0; 15], [0; 4]);
    for joins in [true, false] {
        let (mut one, c, _) = either(g, &ROOMY, false, joins);
        let want: Vec<_> = lengths.iter().map(|&n| { one.reset(); reply(&mut one, &text(n as u64, n), 3).unwrap() }).collect();
        assert!(c[0].asked.lock().unwrap().iter().all(|a| a.1), "the reference was refused nothing");
        drop(one);
        for &(n, slots) in on {
            let (mut m, c, _) = either(g, &split(n, slots), true, joins);
            for a in CHUNKS.iter().chain(&LAUNCHED) { a.store(0, SeqCst); }
            for (&len, want) in lengths.iter().zip(&want) { m.reset(); assert_eq!(&reply(&mut m, &text(len as u64, len), 3).unwrap(), want, "{len} tokens, {n} cards, {slots} slots, shared expert joins: {joins}"); }
            assert!(idle(&c));
            for (a, c) in chunks.iter_mut().zip(&CHUNKS).chain(launched.iter_mut().zip(&LAUNCHED)) { *a += c.load(SeqCst); }
        }
    }
    println!("experts, rows, waves, moved, staged, cheaper, places, sizes {chunks:?}; projections cut, pieces, short GEMMs, gemvn {launched:?}");
    // Every place, every size, cut projections and both kernels for few rows. Only the shared expert, which is never split, has so many rows here
    // that its matrices would be smaller (`chunks[5]`).
    assert!(chunks.iter().enumerate().all(|(i, &v)| v > 0 || i == 5) && launched.iter().all(|&v| v > 0));
    (chunks, launched)
}

/// A decode step alone, two to five rows, a tile and a rest of two, a chunk of 512 and five rows, and 512 with 259: two tiles and three rows.
#[test]
fn prompts_are_one_cards_on_a_split_and_a_small_budget() {
    if !alone("prompt::prompts_are_one_cards_on_a_split_and_a_small_budget") { return; }
    let g = synthetic();
    prompts(g, &[1, 3, 5, 6, 131, 518, 772], &[(1, 5), (2, 5), (4, 20)]);
    // With the switch off a split computes something else, or this would say nothing.
    let (y, n) = (|b: &[(usize, usize)], exact| reply(&mut either(g, b, exact, true).0, &text(131, 131), 3).unwrap(), split(4, 20));
    assert_eq!(y(&n, true), y(&ROOMY, false));
    assert_ne!(y(&n, false), y(&ROOMY, false));
    println!("STUB CARDS done");
}

/// The same over more lengths, 1 to 4 cards and three budgets.
#[test]
#[ignore = "takes minutes"]
fn prompts_are_one_cards_on_every_split_and_budget() {
    if !alone("prompt::prompts_are_one_cards_on_every_split_and_budget") { return; }
    let g = synthetic();
    let all: Vec<_> = (1..=4).flat_map(|n| [200, 20, 5].map(|slots| (n, slots))).collect();
    prompts(g, &[1, 2, 3, 4, 5, 6, 7, 127, 128, 129, 130, 131, 513, 514, 515, 516, 517, 518, 519, 769, 772], &all);
    println!("STUB CARDS done");
}

/// A chat: turn after turn goes on from the keys of the one before, its reply's made by steps. And the same after other text.
fn chats(g: &'static Gguf, turns: &[usize], on: &[(usize, usize)], steer: impl Fn(&mut DsModel)) -> Vec<Vec<Vec<u32>>> {
    let chat = |m: &mut DsModel| -> Vec<Vec<Vec<u32>>> { turns.iter().map(|&n| reply(m, &text(n as u64 + 9, n), 5).unwrap()).collect() };
    let mut said = vec![];
    for joins in [true, false] {
        let (mut one, ..) = either(g, &ROOMY, false, joins);
        steer(&mut one);
        let want = chat(&mut one);
        drop(one);
        // Read at once, the same text has other keys: what was a reply is then a prompt.
        let (mut m, ..) = either(g, &ROOMY, true, joins);
        steer(&mut m);
        let whole: Vec<u32> = turns[..2].iter().flat_map(|&n| text(n as u64 + 9, n).into_iter().chain((0..5).map(|i| (i * 7 + 5) % 64))).collect();
        assert_ne!(reply(&mut m, &whole[..whole.len() - 5], 5).unwrap(), want[1]);
        drop(m);
        for &(n, slots) in on {
            let (mut m, ..) = either(g, &split(n, slots), true, joins);
            steer(&mut m);
            assert_eq!(chat(&mut m), want, "{n} cards, {slots} slots");
            m.reset();
            reply(&mut m, &text(77, 150), 9).unwrap();
            m.reset();
            assert_eq!(chat(&mut m), want, "{n} cards, {slots} slots, after other text");
        }
        said.extend(want);
    }
    said
}
#[test]
fn a_chat_goes_on_alike_on_any_cards() {
    if !alone("prompt::a_chat_goes_on_alike_on_any_cards") { return; }
    chats(synthetic(), &[140, 3, 1, 6], &[(1, 5), (3, 5)], |_| ());
    println!("STUB CARDS done");
}
#[test]
#[ignore = "takes minutes"]
fn a_long_chat_goes_on_alike_on_any_cards() {
    if !alone("prompt::a_long_chat_goes_on_alike_on_any_cards") { return; }
    chats(synthetic(), &[140, 3, 1, 6, 259, 2, 517], &[(1, 200), (1, 5), (2, 20), (3, 5), (4, 20)], |_| ());
    println!("STUB CARDS done");
}

/// A control vector is added on the host: with one, other logits, and the same on any cards; switched off, those of no vector.
#[cfg(feature = "cvec")]
#[test]
fn a_control_vector_is_the_same_on_any_cards() {
    if !alone("prompt::a_control_vector_is_the_same_on_any_cards") { return; }
    use crate::cvec::{CvecHost, CvecMode};
    let g = synthetic();
    let (n, turns, on) = (256, [20, 3], [(2, 5), (4, 20)]);
    let plain = chats(g, &turns, &on, |_| ());
    for mode in [CvecMode::Add, CvecMode::Project] {
        let host = || {
            let mut dir: Vec<f32> = (0..2 * n).map(|i| ((i * 37 % 101) as f32 / 101.0 - 0.5) * 0.02).collect();
            if matches!(mode, CvecMode::Project) { for v in dir.chunks_mut(n) { let l = v.iter().map(|v| v * v).sum::<f32>().sqrt(); v.iter_mut().for_each(|v| *v /= l); } }
            CvecHost { dir, s: vec![0.7; 2], steered: vec![true; 2], mode, first: 0, last: 1, n_embd: n, default_on: true, digest: 1, summary: String::new() }
        };
        let steered = chats(g, &turns, &on, |m| m.set_cvec(host()));
        assert!(steered.iter().zip(&plain).all(|(a, b)| a != b), "the vector shows");
        // On for one chat, then off: a server forgets the sequence at the change.
        let back = chats(g, &turns, &on, |m| { m.set_cvec(host()); reply(m, &text(1, 30), 2).unwrap(); m.reset(); m.set_cvec_enabled(false); });
        assert_eq!(back, plain);
    }
    println!("STUB CARDS done");
}

/// What was checked at load holds for the model's life: set otherwise afterwards, each variable changes neither a launch nor a bit, or, where the
/// backend reads it itself, the prompt is refused.
#[test]
fn what_is_set_after_the_load_changes_nothing() {
    if !alone("prompt::what_is_set_after_the_load_changes_nothing") { return; }
    let g = synthetic();
    let dir = std::env::temp_dir().join(format!("strata_exact_set_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // Other experts for any position, as `STRATA_DS_FORCE_TOPK` reads them.
    for il in 0..2 { std::fs::write(dir.join(format!("ffn_moe_topk-{il}.f32")), (0..6000u32).flat_map(|i| (i % 6 + 50).to_le_bytes()).collect::<Vec<u8>>()).unwrap(); }
    let at = dir.to_str().unwrap();
    let vars = [("STRATA_DS_CHUNK", "3"), ("STRATA_DS_PREFILL_GROUP", "4"), ("STRATA_DS_PREFILL_HOST", "1"), ("STRATA_DS_PREFILL_RESIDENT", "1"), ("STRATA_DS_PREFILL_CHAIN", "1"), ("STRATA_DS_FORCE_TOPK", at),
        ("STRATA_DS_DUMP", at), ("STRATA_DUMP", at), ("STRATA_DS_TRACE", "1"), ("STRATA_DS_CPU_SHARE", "1"), ("STRATA_DS_CPU_ATTN", "1"), ("STRATA_DS_BATCH", "0"), ("STRATA_DS_NOPREFETCH", "1")];
    // SAFETY: this process runs this test alone.
    let set = |k: &str, v: Option<&str>| unsafe { match v { Some(v) => std::env::set_var(k, v), None => std::env::remove_var(k) } };
    let run = |m: &mut DsModel, log: &Log| { m.reset(); log.lock().unwrap().clear(); let y = reply(m, &text(8, 600), 3).unwrap(); (y, std::mem::take(&mut *log.lock().unwrap())) };
    let (mut m, _c, log) = either(g, &split(2, 200), true, false);
    run(&mut m, &log);
    let want = run(&mut m, &log);
    for (k, v) in vars {
        set(k, Some(v));
        assert_eq!(run(&mut m, &log), want, "{k}={v}");
        // These cards refuse the reused buffers before a launch, so only the choice itself shows.
        assert!(!m.reuses_buffers(40), "{k}={v}");
        set(k, None);
    }
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2, "nothing was dumped");
    for k in super::super::KNOBS {
        set(k, Some("1"));
        log.lock().unwrap().clear();
        let why = [m.prefill_images(&text(8, 6), &[]).unwrap_err().to_string(), m.try_step(1).unwrap_err().to_string()];
        assert!(why.iter().all(|w| w.contains(&format!("{k} changed after the load"))) && log.lock().unwrap().is_empty() && m.toks.is_empty(), "{why:?}");
        set(k, None);
        assert_eq!(run(&mut m, &log), want, "after {k}");
    }
    drop(m);
    // The ordinary mode still reads them at each prompt.
    let (mut m, _c, log) = either(g, &ROOMY, false, false);
    let want = run(&mut m, &log);
    for (k, v) in [vars[0], vars[5]] { set(k, Some(v)); assert_ne!(run(&mut m, &log), want, "{k}"); set(k, None); }
    set(vars[2].0, Some("1"));
    assert!(m.reuses_buffers(40));
    set(vars[2].0, None);
    std::fs::remove_dir_all(&dir).unwrap();
    println!("STUB CARDS done");
}

/// `STRATA_DS_BATCH` changed between the load and the first projection, in a process that has asked for it nowhere else.
#[test]
fn batching_is_fixed_at_the_load() {
    if !alone("prompt::batching_is_fixed_at_the_load") { return; }
    let (mut m, _c, log) = either(synthetic(), &split(2, 200), true, false);
    // SAFETY: this process runs this test alone.
    unsafe { std::env::set_var("STRATA_DS_BATCH", "0") };
    let run = |m: &mut DsModel| { m.reset(); log.lock().unwrap().clear(); let y = reply(m, &text(8, 6), 3).unwrap(); (y, log.lock().unwrap().len()) };
    let changed = run(&mut m);
    unsafe { std::env::remove_var("STRATA_DS_BATCH") };
    assert_eq!(changed.0, run(&mut m).0);
    assert!(changed.1 > 0);
    println!("STUB CARDS done");
}

/// Memory refused again and again: the attention is asked twice, slots are given up once in between, for everything it lacks, and the prompt or
/// step ends. Refused once, it goes on.
#[test]
fn a_refused_attention_takes_slots_once() {
    if !alone("prompt::a_refused_attention_takes_slots_once") { return; }
    let g = synthetic();
    for step in [false, true] { for forever in [true, false] {
        let (mut m, c, log) = either(g, &[(8 * M, 2 * M), (8 * M, 1 << 30)], true, false);
        let go = |m: &mut DsModel| if step { m.try_step(9).map(|y| bits(&y)) } else { m.prefill_images(&text(4, 40), &[]).map(|y| bits(&y)) };
        reply(&mut m, &text(3, 130), 2).unwrap();
        let want = go(&mut m).unwrap();
        m.reset();
        reply(&mut m, &text(3, 130), 2).unwrap();
        // Neither the key rows nor the scratch is there any more.
        crate::deepseek::mat::forget_rows(&m.gkv.iter().map(|g| &**g as *const Gkv as usize).collect::<Vec<_>>());
        dev::get().unwrap().lock().unwrap().forget_scratch(0);
        for c in &c { c.asked.lock().unwrap().clear(); c.waited.store(0, SeqCst); }
        if forever { c[0].deny.store(true, SeqCst); } else { c[0].left.store(0, SeqCst); c[0].late.store(0, SeqCst); }
        let slots = crate::deepseek::mat::dev_info().unwrap().1;
        let y = go(&mut m);
        let refused = c[0].asked.lock().unwrap().iter().filter(|a| !a.1).count();
        let given = slots - crate::deepseek::mat::dev_info().unwrap().1;
        println!("step {step}, forever {forever}: {refused} refusals, {given} slots given up, card 1 waited for {} times", c[1].waited.load(SeqCst));
        assert!(given > 0);
        if forever {
            assert!(y.unwrap_err().to_string().contains("refused the attention of layer 0"));
            // Asked, slots given up once (every card waited for), asked again, and the end (every card waited for).
            assert_eq!((refused, c[1].waited.load(SeqCst)), (2, 2));
            assert_eq!(log.lock().unwrap().last().unwrap().1, 'r', "nothing was launched after the projections before it");
        } else {
            // One refusal, and room for the key rows and the scratch together.
            assert_eq!((y.unwrap(), refused, c[1].waited.load(SeqCst)), (want, 1, 1));
        }
    } }
    println!("STUB CARDS done");
}

/// Each projection, the attention and the experts of a prompt refused once, by the kernel that long and short prompts use for it: the prompt
/// is an error, nothing runs after it, the sequence is forgotten, and the next prompt is right.
#[test]
fn a_refused_projection_ends_the_prompt() {
    if !alone("prompt::a_refused_projection_ends_the_prompt") { return; }
    let g = synthetic();
    for joins in [true, false] {
        let (mut m, c, log) = either(g, &split(2, 20), true, joins);
        let (many, few) = (text(1, 140), text(2, 4));
        let want = [reply(&mut m, &many, 2).unwrap(), { m.reset(); reply(&mut m, &few, 2).unwrap() }];
        let (l, og) = (&m.layers, m.cfg.o_groups);
        let comp = l.iter().filter_map(|l| l.comp.as_ref()).next().unwrap();
        let mut places = vec![("hyper-connections of the attention", l[0].hc_attn.f), ("q_a", l[1].wq_a), ("kv", l[0].wkv), ("compressor", comp.kv), ("q_b", l[1].wq_b), ("output_a", l[0].wo_a.group(0, og)), ("output_a, last group", l[1].wo_a.group(og - 1, og)),
            ("output_b", l[1].wo_b), ("hyper-connections of the experts", l[1].hc_ffn.f), ("router", l[0].gate_inp), ("Engram", l[0].engram.as_ref().unwrap().0)];
        places.extend(comp.gate.map(|g| ("compressor's gate", g)));
        if !joins { places.extend([("shared gate", l[0].gsh), ("shared up", l[1].ush), ("shared down", l[1].dsh)]); }
        let mut places: Vec<(&str, u64)> = places.into_iter().map(|(what, m)| (what, dev::exact::address(&m))).collect();
        // A tile GEMM of the experts, whichever comes first.
        places.push(("experts", 0));
        for (what, at) in places { for (prompt, want, kernel) in [(&many, &want[0], "gemm"), (&few, &want[1], if at == 0 { "gemm" } else { "gemvn" })] {
            m.reset();
            for c in &c { c.refuse.lock().unwrap().push((kernel, at)); }
            log.lock().unwrap().clear();
            let e = m.prefill_images(prompt, &[]).expect_err(what);
            assert_eq!(after_the_failure(&log), Some(0), "{what}: {e:#}");
            assert!(m.toks.is_empty() && m.cache.iter().all(|c| c.raw.is_empty() && c.comp.is_empty()) && idle(&c) && dev::exact::broken().is_none(), "{what}");
            for c in &c { c.refuse.lock().unwrap().clear(); }
            assert_eq!(&reply(&mut m, prompt, 2).unwrap(), want, "after {what}");
        } }
        // The attention is asked twice, with expert slots given up in between.
        for (n, fine) in [(1, true), (2, false)] {
            m.reset();
            for _ in 0..n { c[0].refuse.lock().unwrap().push(("mla_attn", 0)); }
            log.lock().unwrap().clear();
            let y = reply(&mut m, &many, 2);
            assert_eq!(y.is_ok(), fine);
            if fine { assert_eq!(y.unwrap(), want[0]); } else { assert_eq!(after_the_failure(&log), Some(0)); }
        }
    }
    println!("STUB CARDS done");
}

/// Every launch, copy and readback of a prompt fails in turn, on each card, with a cache too small for it.
#[test]
fn whatever_fails_in_a_prompt_the_next_one_is_right() {
    if !alone("prompt::whatever_fails_in_a_prompt_the_next_one_is_right") { return; }
    let g = synthetic();
    let fresh = || either(g, &[(4 * M + 3 * EXPERT, 2 * M), (4 * M + 4 * EXPERT, 1 << 30)], true, false);
    let (mut m, mut c, mut log) = fresh();
    let (prompt, other) = (text(5, 9), text(6, 12));
    let want = reply(&mut m, &prompt, 2).unwrap();
    let full = crate::deepseek::mat::dev_info().unwrap().1;
    for what in ['l', 'u', 'U', 'r'] { for card in 0..2 {
        let (mut errors, mut fine, mut last) = (0, 0, String::new());
        for nth in 0.. {
            // A refused attention gives its card's slots up for good: start again with a full cache.
            if crate::deepseek::mat::dev_info().unwrap().1 < full { (m, c, log) = fresh(); m.prefill_images(&prompt, &[]).unwrap(); }
            m.reset();
            m.prefill_images(&other, &[]).unwrap();
            m.reset();
            c[card].faults.lock().unwrap().push((what, nth));
            log.lock().unwrap().clear();
            let y = m.prefill_images(&prompt, &[]);
            if !std::mem::take(&mut *c[card].faults.lock().unwrap()).is_empty() { assert_eq!(bits(&y.unwrap()), want[0]); break; }
            match y {
                Ok(y) => { assert_eq!(bits(&y), want[0], "{what} {nth} on card {card}"); fine += 1; }
                Err(e) => {
                    assert_eq!(after_the_failure(&log), Some(0), "{what} {nth} on card {card}: {e:#}");
                    assert!(m.toks.is_empty() && idle(&c));
                    (errors, last) = (errors + 1, format!("{e:#}"));
                }
            }
            m.reset();
            assert_eq!(reply(&mut m, &prompt, 2).unwrap(), want, "after {what} {nth} on card {card}");
        }
        println!("{what} on card {card}: {errors} errors (the last: {last}), {fine} made good");
        assert!(errors > 0);
    } }
    println!("STUB CARDS done");
}

/// The key rows of a prompt find no room: slots make it, once every card has finished, before any expert of the layer is looked up; the rows go
/// up again from the first. A card that cannot say it has finished ends the prompt and every later request, with nothing asked of any card.
#[test]
fn a_prompts_key_rows_take_slots_before_experts_are_looked_up() {
    if !alone("prompt::a_prompts_key_rows_take_slots_before_experts_are_looked_up") { return; }
    let g = synthetic();
    let (first, next) = (text(3, 130), text(4, 40));
    for stuck in [None, Some(0), Some(1)] {
        let (mut m, c, log) = either(g, &[(8 * M, 2 * M), (8 * M, 1 << 30)], true, false);
        let want = [reply(&mut m, &first, 2).unwrap(), reply(&mut m, &next, 2).unwrap()];
        m.reset();
        assert_eq!(reply(&mut m, &first, 2).unwrap(), want[0]);
        // The buffer is gone and card 0 has nothing left: all rows so far have to go up again.
        crate::deepseek::mat::forget_rows(&m.gkv.iter().map(|g| &**g as *const Gkv as usize).collect::<Vec<_>>());
        c[0].left.store(0, SeqCst);
        c[0].late.store(0, SeqCst);
        let slots = crate::deepseek::mat::dev_info().unwrap().1;
        if let Some(i) = stuck { c[i].stuck.store(true, SeqCst); }
        for c in &c { c.asked.lock().unwrap().clear(); }
        log.lock().unwrap().clear();
        let y = reply(&mut m, &next, 2);
        let now = crate::deepseek::mat::dev_info().unwrap().1;
        if stuck.is_none() {
            assert_eq!(y.unwrap(), want[1]);
            assert!(now < slots, "slots made the room");
            assert!(c[0].asked.lock().unwrap().iter().any(|a| !a.1));
            continue;
        }
        println!("card {stuck:?} stuck: {:#}", y.unwrap_err());
        assert_eq!(now, slots, "no slot was given up");
        given_up(&c, &log, || dev::get().unwrap().lock().unwrap().rows_exact(&m.layers[0].wq_a, &[&[0.0; 256][..]; 2]).map(|_| ()));
        for c in &c { c.stuck.store(false, SeqCst); }
        log.lock().unwrap().clear();
        assert!(m.prefill_images(&first, &[]).is_err() && m.try_step(1).is_err() && m.toks.is_empty() && log.lock().unwrap().is_empty());
    }
    println!("STUB CARDS done");
}
