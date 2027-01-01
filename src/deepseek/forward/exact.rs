//! `STRATA_DS_REPRODUCIBLE` on simulated cards of one kind, whose activation rounds otherwise than the host's.
use super::*;
use crate::deepseek::mat::dev::{self, STAGED, stub_cards};
use crate::expert_cache::tests::RowsGpu;
use std::sync::{Arc, Mutex, atomic::Ordering::SeqCst};

mod chunk;
mod projection;
mod prompt;
#[path = "../../../tests/common/ds_gguf.rs"]
#[allow(dead_code)]
mod ds_gguf;

type Log = Arc<Mutex<Vec<(usize, char)>>>;
fn bits(v: &[f32]) -> Vec<u32> { v.iter().map(|v| v.to_bits()).collect() }

/// Run the test `name` of this file in a process of its own: the cards are the process's. True in that process.
fn alone(name: &str) -> bool {
    if std::env::var("STUB_CARDS").as_deref() == Ok(name) { return true; }
    let out = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", &format!("deepseek::forward::exact::{name}"), "--nocapture", "--include-ignored"])
        .env("STUB_CARDS", name).env_remove("STRATA_DS_REPRODUCIBLE").env_remove("STRATA_DS_CPU_SHARE").output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr) + String::from_utf8_lossy(&out.stdout);
    println!("{log}");
    assert!(out.status.success() && log.contains("STUB CARDS done"), "{name}");
    false
}

const N: usize = 24;
const NF: usize = 8;
/// Where a matrix lies: a card, or none.
const NONE: usize = 9;

struct Token { heap: Vec<[Vec<f32>; 3]>, x: Vec<f32>, w: Vec<f32> }
impl Token {
    fn new(experts: usize, mut seed: u64) -> Token {
        let mut rnd = move || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 40) as f32 / 16777216.0 * 4.0 - 2.0 };
        Token { heap: (0..experts).map(|_| [(); 3].map(|_| (0..N * NF).map(|_| rnd()).collect())).collect(), x: (0..N).map(|_| rnd()).collect(), w: (0..experts).map(|_| rnd()).collect() }
    }
    /// Put the matrices on the open cards; `home[e][k]` is that of matrix k of expert e.
    fn place(&self, home: &[[usize; 3]]) -> Vec<[Mat<'static>; 3]> {
        let mut d = dev::get().unwrap().lock().unwrap();
        self.heap.iter().zip(home).map(|(h, on)| [0, 1, 2].map(|k| {
            // SAFETY: the bytes live as long as the test.
            let data: &'static [u8] = unsafe { std::slice::from_raw_parts(h[k].as_ptr().cast(), 4 * N * NF) };
            let (rows, cols) = if k < 2 { (NF, N) } else { (N, NF) };
            let gpu = if on[k] == NONE { STAGED } else { d.upload_on(on[k], data, crate::quant::GgmlType::F32, rows, cols, 1.0).unwrap() };
            Mat { data, ty: crate::quant::GgmlType::F32, rows, cols, cpu: true, gpu: Some(gpu), scale: 1.0 }
        })).collect()
    }
}

fn run(e: &[[Mat; 3]], x: &[f32]) -> Result<Vec<f32>> { let y = dev::get().unwrap().lock().unwrap().experts_exact(e, x, 10.0); y }
fn cards(n: usize) -> (Vec<Arc<RowsGpu>>, Log) { let log = Log::default(); (stub_cards(&vec![(1 << 30, 1 << 30); n], 1 << 14, false, &log), log) }
/// No kernel is still to run on a card (copies of weights nobody has asked for yet may be).
fn idle(g: &[Arc<RowsGpu>]) -> bool { g.iter().all(|g| g.queue.lock().unwrap().iter().all(|q| matches!(q, crate::expert_cache::tests::Queued::Copy(..)))) }

#[test]
fn a_tokens_experts_do_not_depend_on_where_they_lie() {
    if !alone("a_tokens_experts_do_not_depend_on_where_they_lie") { return; }
    let t = Token::new(7, 5);
    // One card, today's batch.
    let _c = cards(1);
    let e = t.place(&[[0; 3]; 7]);
    let col = |e: &[[Mat<'static>; 3]], k: usize| e.iter().map(|m| m[k]).collect::<Vec<_>>();
    let want = crate::deepseek::mat::swiglu_experts(&col(&e, 0), &col(&e, 1), &col(&e, 2), &t.x, 1, 10.0).unwrap();
    assert_eq!(bits(&want), bits(&run(&e, &t.x).unwrap()));
    // What a split does today: the host's activation. It has to differ, or equal bits below would say nothing.
    let list: Vec<_> = e.iter().zip(&t.w).map(|(m, w)| (m[0], m[1], m[2], *w)).collect();
    let mut sum = vec![0f32; N];
    for (d, w) in want.chunks_exact(N).zip(&t.w) { for (o, v) in sum.iter_mut().zip(d) { *o += w * v; } }
    assert_ne!(bits(&sum), bits(&crate::hy4::forward::run_experts(&list, &t.x, 10.0, N)));

    let on = |v: [usize; 3]| vec![v; 7];
    let mut mixed = on([0, 1, 2]);
    (mixed[1], mixed[2], mixed[3], mixed[4], mixed[6]) = ([1, 1, NONE], [2, NONE, NONE], [NONE; 3], [3; 3], [2; 3]);
    let shared_apart = [vec![[0; 3]; 6], vec![[3; 3]]].concat();
    let mut cases = vec![on([0, 1, 2]), on([1, 1, NONE]), on([3, NONE, NONE]), on([NONE; 3]), on([2; 3]), mixed, shared_apart];
    let mut seed = 11u64;
    let mut below = |n: usize| { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (seed >> 33) as usize % n };
    for _ in 0..200 { cases.push((0..7).map(|_| [(); 3].map(|_| [0, 1, 2, 3, NONE][below(5)])).collect()); }
    let other = Token::new(7, 99);
    let (mut waits, mut two_phases, mut seen) = (0, 0, [0usize; 5]);
    for (i, home) in cases.iter().enumerate() {
        let (g, log) = cards(4);
        let e = t.place(home);
        for r in &dev::exact::RAN { r.store(0, SeqCst); }
        log.lock().unwrap().clear();
        assert_eq!(bits(&want), bits(&run(&e, &t.x).unwrap()), "case {i}: {home:?}");
        // Every card has its work of a phase before the first is waited for. A second phase only where rows have to move.
        let l = std::mem::take(&mut *log.lock().unwrap());
        let mut phases: String = l.iter().map(|l| if l.1 == 'r' { 'R' } else { 'W' }).collect();
        while phases.contains("WW") || phases.contains("RR") { phases = phases.replace("WW", "W").replace("RR", "R"); }
        let places = dev::exact::places_of(&e);
        let rows: usize = places.iter().map(|&[g, u, d]| if g == u { (d != g) as usize } else { (g != d) as usize + (u != d) as usize }).sum();
        assert_eq!(phases, if rows > 0 { "WRWR" } else { "WR" }, "case {i}: {l:?}");
        two_phases += (rows > 0) as usize;
        waits += l.iter().filter(|l| l.1 == 'r').count();
        // What a card holds is never copied up again, and a matrix runs where it lies.
        for (h, at) in home.iter().zip(&places) { assert!(h.iter().zip(at).all(|(&h, &at)| h == NONE || h == at), "case {i}"); }
        for &[g, u, d] in &places { seen[if g == u { (d != g) as usize } else if d == g { 2 } else if d == u { 3 } else { 4 }] += 1; }
        // What was counted is what was placed.
        let ran = dev::exact::RAN.each_ref().map(|r| r.load(SeqCst));
        let (staged, size) = (home.iter().flatten().filter(|&&h| h == NONE).count() as u64, 4 * (N * NF) as u64);
        let split = home.iter().filter(|h| { let mut on: Vec<_> = h.iter().filter(|&&h| h != NONE).collect(); on.sort(); on.dedup(); on.len() > 1 }).count() as u64;
        assert_eq!((ran[0], ran[1], ran[3], ran[4], ran[5]), (7, split, (rows * 4 * NF) as u64, (21 - staged) * size, staged * size), "case {i}");
        let uploads = |c: usize| l.iter().filter(|l| **l == (c, 'u')).count();
        // One copy of the input a card, one list of ids a launch, the staged matrices, and at most four blocks of rows from elsewhere.
        for c in 0..4 { assert!(uploads(c) <= 1 + 9 + 4 + places.iter().zip(home).flat_map(|(p, h)| p.iter().zip(h)).filter(|(p, h)| **p == c && **h == NONE).count(), "case {i}"); }
        // The same room again for another token's experts, and back.
        let e2 = other.place(&cases[(i + 1) % cases.len()]);
        let y2 = run(&e2, &other.x).unwrap();
        assert_eq!(bits(&want), bits(&run(&e, &t.x).unwrap()), "case {i} again");
        assert_eq!(bits(&y2), bits(&run(&e2, &other.x).unwrap()));
        assert!(idle(&g));
    }
    println!("{} placements, {two_phases} in two phases, {waits} waits; experts together, down apart, up apart, gate apart, all apart: {seen:?}", cases.len());
    assert!(seen.iter().all(|&n| n > 20));

    // Whole experts on one card: the launches and copies of a single batch, whether the token is on one card or two. Input, ids, gates with
    // ups, activation, ids, downs, results.
    for home in [vec![[0; 3]; 7], [vec![[0; 3]; 4], vec![[1; 3]; 3]].concat()] {
        let (_g, log) = cards(2);
        let e = t.place(&home);
        log.lock().unwrap().clear();
        run(&e, &t.x).unwrap();
        let l = log.lock().unwrap();
        for c in 0..=home[6][0] { assert_eq!(l.iter().filter(|l| l.0 == c).map(|l| l.1).collect::<String>(), "uullulr"); }
    }

    // A matrix runs where it lies; one that lies nowhere, where the fewest rows move for it.
    let _g = cards(4);
    let e = t.place(&[[3, 1, 1], [2, 3, NONE], [0, 1, 2], [NONE; 3], [1; 3], [1; 3], [1; 3]]);
    assert_eq!(dev::exact::places_of(&e), [[3, 1, 1], [2, 3, 2], [0, 1, 2], [0; 3], [1; 3], [1; 3], [1; 3]]);

    // A matrix that is not what its slot says is refused, whatever else is right.
    let id = e[4][2].gpu.unwrap();
    dev::exact::set_pending(Some(id));
    assert!(run(&e, &t.x).unwrap_err().to_string().contains("never ended"));
    dev::exact::set_pending(None);
    let mut bad = e.clone();
    bad[4][2].scale = 2.0;
    assert!(run(&bad, &t.x).unwrap_err().to_string().contains("another form"));
    bad[4][2] = Mat { gpu: None, ..e[4][2] };
    assert!(run(&bad, &t.x).unwrap_err().to_string().contains("on the host"));
    assert!(run(&e, &t.x).is_ok());
    println!("STUB CARDS done");
}

#[test]
fn a_refused_card_ends_the_step_and_a_stuck_one_ends_them_all() {
    if !alone("a_refused_card_ends_the_step_and_a_stuck_one_ends_them_all") { return; }
    let t = Token::new(7, 5);
    // Every way an expert can lie, so rows go both ways between the cards and there are two phases.
    let home = [[0; 3], [1, 1, 2], [2, 0, 2], [0, 1, 1], [0, 1, 2], [1, NONE, 0], [2, 1, 0]];
    let _c = cards(1);
    let want = bits(&run(&t.place(&[[0; 3]; 7]), &t.x).unwrap());
    let mut seen = 0;
    for card in 0..3 {
        // Each launch, copy and readback in turn, until none is left to refuse.
        for what in ["l", "u", "U", "r"] {
            for nth in 0.. {
                let (g, log) = cards(3);
                let e = t.place(&home);
                log.lock().unwrap().clear();
                g[card].faults.lock().unwrap().push((what.chars().next().unwrap(), nth));
                let y = run(&e, &t.x);
                if !g[card].faults.lock().unwrap().is_empty() { assert_eq!(bits(&y.unwrap()), want); break; }
                assert!(y.is_err(), "card {card} {what} {nth}");
                assert_eq!(after_the_failure(&log), Some(0), "card {card} {what} {nth}");
                // The cards before it had their work already; it has ended.
                let submitted = log.lock().unwrap().iter().filter(|l| l.1 == 'l' && l.0 < card).count();
                assert!(card == 0 || submitted > 0, "card {card} {what} {nth}");
                assert!(idle(&g) && dev::exact::broken().is_none());
                assert_eq!(bits(&run(&e, &t.x).unwrap()), want, "the next step after card {card} {what} {nth}");
                seen += 1;
            }
        }
    }
    println!("{seen} refusals");
    assert!(seen > 60);
    let (g, log) = cards(3);
    let e = t.place(&home);
    g[1].refuse.lock().unwrap().push(("swiglu_clamp", 0));
    g[0].stuck.store(true, SeqCst);
    assert!(run(&e, &t.x).is_err());
    assert!(dev::exact::broken().unwrap().contains("GPU 0 did not finish"));
    given_up(&g, &log, || run(&e, &t.x).map(|_| ()));
    println!("STUB CARDS done");
}
/// After a card was given up on, `again` is the same error and asks nothing of any card: no launch, copy, readback, memory or waiting, also
/// when the card would answer by now.
fn given_up(g: &[Arc<RowsGpu>], log: &Log, again: impl Fn() -> Result<()>) {
    for stuck in [true, false] {
        for g in g { if !stuck { g.stuck.store(false, SeqCst); } g.asked.lock().unwrap().clear(); g.waited.store(0, SeqCst); }
        let left: Vec<usize> = g.iter().map(|g| g.queue.lock().unwrap().len()).collect();
        log.lock().unwrap().clear();
        assert!(again().unwrap_err().to_string().contains("did not finish its work"));
        dev::exact::fail("again".into());
        assert!(log.lock().unwrap().is_empty() && g.iter().all(|g| g.asked.lock().unwrap().is_empty() && g.waited.load(SeqCst) == 0));
        assert_eq!(left, g.iter().map(|g| g.queue.lock().unwrap().len()).collect::<Vec<_>>());
    }
}

/// Where `moe_gemv` and `gemv` round differently, the whole token decides between them, for gates with ups and for downs apart. A card that
/// holds only matrices of one form still runs `gemv` when the token's other matrices ask for it.
#[test]
fn the_whole_token_chooses_the_kernel() {
    if !alone("the_whole_token_chooses_the_kernel") { return; }
    let t = Token::new(4, 21);
    let mut seen = vec![];
    for odd in [None, Some(0), Some(2)] {
        let go = |home: &[[usize; 3]]| {
            let log = Log::default();
            let _g = stub_cards(&[(1 << 30, 1 << 30); 3], 1 << 14, true, &log);
            let mut e = t.place(home);
            // The last expert, the shared one, has a matrix of another form: here another scale.
            if let Some(k) = odd { e[3][k] = dev::exact::upload(home[3][k], &Mat { scale: 0.5, ..e[3][k] }); }
            bits(&run(&e, &t.x).unwrap())
        };
        let one = go(&[[0; 3]; 4]);
        for home in [[[0; 3], [0; 3], [0; 3], [1; 3]], [[0; 3], [1; 3], [2; 3], [2; 3]], [[0, 1, 2], [1, 1, 0], [2; 3], [1; 3]]] { assert_eq!(go(&home), one, "{odd:?} {home:?}"); }
        seen.push(one[..3 * N].to_vec());
    }
    // The first three experts' rows do depend on the fourth's form.
    assert!(seen[0] != seen[1] && seen[0] != seen[2] && seen[1] != seen[2]);
    println!("STUB CARDS done");
}

/// The table of addresses gives what the common step gives.
#[test]
fn far_matrices_go_through_a_table() {
    if !alone("far_matrices_go_through_a_table") { return; }
    let t = Token::new(5, 3);
    let _c = cards(1);
    let e = t.place(&[[0; 3]; 5]);
    assert!(dev::exact::table_matches(&e.iter().map(|e| e[0]).collect::<Vec<_>>(), &t.x));
    println!("STUB CARDS done");
}

const PROMPT: u32 = 3;
const STEPS: u32 = 24;
/// The logits of a prompt of one token and of the forced ones after it.
fn decode(m: &mut DsModel) -> Result<Vec<Vec<u32>>> {
    let mut y = vec![bits(&m.prefill_images(&[PROMPT], &[])?)];
    for i in 1..STEPS { y.push(bits(&m.try_step((i * 7 + 5) % 64)?)); }
    Ok(y)
}

fn synthetic() -> &'static Gguf {
    let dir = std::env::temp_dir().join(format!("strata_exact_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("tiny.gguf");
    ds_gguf::build_model(&path, false, false, ds_gguf::N_EXPERT_GROUP);
    let g = Box::leak(Box::new(Gguf::open(&path).unwrap()));
    std::fs::remove_dir_all(&dir).unwrap();
    g
}

/// The synthetic model on cards of these budgets, its second layer with a clamp too.
fn model(g: &'static Gguf, budgets: &[(usize, usize)], exact: bool) -> (DsModel<'static>, Vec<Arc<RowsGpu>>, Log) {
    let log = Log::default();
    let c = stub_cards(budgets, 1 << 18, false, &log);
    let mut m = DsModel::new(g).unwrap();
    (m.cfg.clamp_exp, m.cfg.clamp_shexp) = (vec![10.0; 2], vec![10.0; 2]);
    if exact { m.set_exact().unwrap(); }
    (m, c, log)
}

#[test]
fn decode_steps_are_one_cards_on_every_split_and_budget() {
    if !alone("decode_steps_are_one_cards_on_every_split_and_budget") { return; }
    // SAFETY: this process runs this test alone.
    unsafe { std::env::set_var("STRATA_DS_CPU_SHARE", "0") };
    let g = synthetic();
    const M: usize = 1 << 20;
    // A layer's plain weights, and an expert.
    let (plain, expert) = (2 * M, 3 * 4 * 256 * 256);
    let want = decode(&mut model(g, &[(1 << 30, 1 << 30)], false).0).unwrap();
    assert_eq!(want.len(), STEPS as usize);
    assert!(want.windows(2).all(|w| w[0] != w[1]), "the steps differ from each other");
    let mut seen = [0u64; 6];
    let mut off_differs = 0;
    for n in 1..=4 {
        for slots in [200, 40, 9, 3] {
            let b: Vec<(usize, usize)> = (0..n).map(|i| (plain * 2 + expert * (slots + 2 * i), if i == 0 && n > 1 { plain } else { 1 << 30 })).collect();
            for r in &dev::exact::RAN { r.store(0, SeqCst); }
            let (mut m, c, _) = model(g, &b, true);
            assert_eq!(decode(&mut m).unwrap(), want, "{n} cards, {slots} slots");
            assert!(idle(&c));
            // The same again with the cache as the first run left it.
            m.reset();
            assert_eq!(decode(&mut m).unwrap(), want, "{n} cards, {slots} slots, second time");
            let ran = dev::exact::RAN.each_ref().map(|r| r.load(SeqCst));
            println!("{n} cards {slots} slots: experts {} split {} cards {} bytes of rows {} held {} staged {}", ran[0], ran[1], ran[2], ran[3], ran[4], ran[5]);
            for (s, r) in seen.iter_mut().zip(ran) { *s += r; }
            drop(m);
            off_differs += (decode(&mut model(g, &b, false).0).unwrap() != want) as usize;
        }
    }
    println!("switched off, {off_differs} of 16 differ from one card");
    assert!(seen.iter().all(|&v| v > 0), "split, staged and resident experts all occurred: {seen:?}");
    assert!(off_differs > 0, "the comparison sees the host's activation");
    println!("STUB CARDS done");
}

/// What the cards did after the last thing that failed: launches, copies and readbacks.
fn after_the_failure(log: &Log) -> Option<usize> { let l = log.lock().unwrap(); l.iter().rposition(|l| l.1 == 'x').map(|i| l.len() - i - 1) }

#[test]
fn a_failed_step_is_an_error_and_forgets_the_sequence() {
    if !alone("a_failed_step_is_an_error_and_forgets_the_sequence") { return; }
    let g = synthetic();
    let (mut m, c, log) = model(g, &[(8 << 20, 2 << 20), (8 << 20, 1 << 30)], true);
    let want = decode(&mut m).unwrap();
    // The projections between the experts, by the address of a matrix: none of them may let the step go on. A prompt of one token, of two
    // in single rows, and a step.
    let l = &m.layers;
    let places = [("hc of the attention", l[0].hc_attn.f), ("q of the attention", l[1].wq_a), ("hc of the experts", l[1].hc_ffn.f), ("router", l[0].gate_inp), ("Engram", l[0].engram.as_ref().unwrap().0), ("head", m.out_w)];
    for (what, w) in places {
        let w = dev::exact::address(&w);
        for start in 0..3 {
            m.reset();
            if start == 2 { m.prefill_images(&[PROMPT], &[]).unwrap(); }
            for c in &c { c.refuse.lock().unwrap().push(("gemv", w)); }
            log.lock().unwrap().clear();
            m.exact.as_mut().unwrap().chunk = 1;
            let e = match start { 0 => m.prefill_images(&[PROMPT], &[]), 1 => m.prefill_images(&[PROMPT, 5, 6], &[]), _ => m.try_step(12) }.unwrap_err();
            m.exact.as_mut().unwrap().chunk = 512;
            assert_eq!(after_the_failure(&log), Some(0), "{what}: {e:#}");
            assert!(m.toks.is_empty() && m.cache.iter().all(|c| c.raw.is_empty() && c.comp.is_empty()) && idle(&c), "{what}");
            for c in &c { c.refuse.lock().unwrap().clear(); }
            assert_eq!(decode(&mut m).unwrap(), want, "after {what}");
        }
    }
    // The attention is asked twice, with expert slots given up in between: once refused, it gives the same bits.
    for (n, fine) in [(1, true), (2, false)] {
        m.reset();
        for _ in 0..n { c[0].refuse.lock().unwrap().push(("mla_attn", 0)); }
        log.lock().unwrap().clear();
        let y = decode(&mut m);
        assert_eq!(y.is_ok(), fine);
        if fine { assert_eq!(y.unwrap(), want); } else { assert_eq!(after_the_failure(&log), Some(0)); }
    }
    println!("STUB CARDS done");
}

/// Every launch, copy and readback of a step fails in turn, on each card, with a cache that changes at every step: the step is an error and
/// nothing runs after it, or it is right (a copy into a slot, done again beside the cache). What comes next is right either way, so no slot
/// was left with bytes that are not its matrix's.
#[test]
fn whatever_fails_in_a_step_the_next_request_is_right() {
    if !alone("whatever_fails_in_a_step_the_next_request_is_right") { return; }
    let g = synthetic();
    let (plain, expert) = (4 << 20, 3 * 4 * 256 * 256);
    let fresh = || model(g, &[(plain + 3 * expert, 2 << 20), (plain + 4 * expert, 1 << 30)], true);
    let (mut m, mut c, mut log) = fresh();
    let want = decode(&mut m).unwrap();
    let full = crate::deepseek::mat::dev_info().unwrap().1;
    let mut slots = [0; 2];
    let mut usual = 0;
    for what in ['l', 'u', 'U', 'r'] {
        for card in 0..2 {
            let (mut errors, mut fine, mut last) = (0, 0, String::new());
            for nth in 0.. {
                // A refused attention gives its card's slots up for good: start again with a full cache.
                if crate::deepseek::mat::dev_info().unwrap().1 < full { (m, c, log) = fresh(); }
                // Other tokens' experts take the slots, so the step has copies into slots to make.
                m.reset();
                m.prefill_images(&[7], &[]).unwrap();
                for i in 0..12 { m.try_step((i * 11 + 20) % 64).unwrap(); }
                m.reset();
                m.prefill_images(&[PROMPT], &[]).unwrap();
                c[card].faults.lock().unwrap().push((what, nth));
                log.lock().unwrap().clear();
                dev::exact::RAN[5].store(0, SeqCst);
                let y = m.try_step(12);
                // A matrix whose copy into a slot failed was copied beside the cache instead.
                let beside = dev::exact::RAN[5].load(SeqCst);
                if !std::mem::take(&mut *c[card].faults.lock().unwrap()).is_empty() { assert_eq!(bits(&y.unwrap()), want[1]); usual = beside; break; }
                match y {
                    Ok(y) => { assert_eq!(bits(&y), want[1], "{what} {nth} on card {card}"); fine += 1; slots[(what == 'U') as usize] += (what != 'l' && beside > usual) as usize; }
                    Err(e) => {
                        assert_eq!(after_the_failure(&log), Some(0), "{what} {nth} on card {card}: {e:#}");
                        assert!(m.toks.is_empty() && idle(&c));
                        (errors, last) = (errors + 1, format!("{e:#}"));
                    }
                }
                m.reset();
                let y: Vec<_> = std::iter::once(m.prefill_images(&[PROMPT], &[])).chain((1..6).map(|i| m.try_step((i * 7 + 5) % 64))).map(|y| bits(&y.unwrap())).collect();
                assert_eq!(y, want[..6], "after {what} {nth} on card {card}");
            }
            println!("{what} on card {card}: {errors} errors (the last: {last}), {fine} made good");
            assert!(errors > 0);
        }
    }
    println!("copies into a slot that failed: {slots:?}");
    assert!(slots.iter().all(|&n| n > 0));
    println!("STUB CARDS done");
}

#[test]
fn a_card_that_cannot_say_it_has_finished_gets_nothing_more() {
    if !alone("a_card_that_cannot_say_it_has_finished_gets_nothing_more") { return; }
    let g = synthetic();
    // At an expert, at the attention (no slots are given up then) and at the head's readback.
    for (what, nth) in [("swiglu_clamp", 0), ("mla_attn", 0), ("r", usize::MAX)] {
        let (mut m, c, log) = model(g, &[(8 << 20, 2 << 20), (8 << 20, 1 << 30)], true);
        m.prefill_images(&[PROMPT], &[]).unwrap();
        if what == "r" {
            // The head is the last of a step's readbacks on its card.
            let head = dev::gpu_of(m.out_w.gpu.unwrap());
            log.lock().unwrap().clear();
            m.try_step(12).unwrap();
            let n = log.lock().unwrap().iter().filter(|&&l| l == (head, 'r')).count();
            m.reset();
            m.prefill_images(&[PROMPT], &[]).unwrap();
            c[head].faults.lock().unwrap().push(('r', nth.min(n - 1)));
        } else { c[0].refuse.lock().unwrap().push((what, nth as u64)); }
        let slots = crate::deepseek::mat::dev_info().unwrap().1;
        c[0].stuck.store(true, SeqCst);
        log.lock().unwrap().clear();
        let first = m.try_step(12).unwrap_err();
        assert_eq!(after_the_failure(&log), Some(0), "{what}");
        assert!(crate::deepseek::mat::dev_info().unwrap().1 >= slots, "{what}: no slot was given up");
        c[0].stuck.store(false, SeqCst);
        log.lock().unwrap().clear();
        let next = [m.try_step(1).unwrap_err().to_string(), m.prefill_images(&[PROMPT], &[]).unwrap_err().to_string(), m.takes(0).unwrap_err().to_string()];
        println!("{what}: {first:#}; then {}", next[0]);
        assert!(next.iter().all(|n| n == &next[0]) && next[0].contains("GPU 0 did not finish") && m.toks.is_empty());
        let quiet = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| m.prefill(&[PROMPT])));
        assert!(quiet.is_err());
        assert!(crate::deepseek::mat::dev_stats().is_none() && dev::live_vram().is_none() && crate::deepseek::mat::dev_full_margin() == 0);
        assert!(log.lock().unwrap().is_empty(), "{what}: nothing reaches a card");
        // Another model gets the same cards as long as they are open: it is refused before anything is asked of them, and so is any other
        // family's first matrix. Opened anew they work.
        for c in &c { c.asked.lock().unwrap().clear(); c.waited.store(0, SeqCst); }
        drop(m);
        let mut others = vec![DsModel::new(g).err().unwrap(), Mat::load(g, "output.weight").err().unwrap(), Mat::load_on(g, "output.weight", 1).err().unwrap(), Mat::load_groups(g, "blk.0.attn_output_a.weight", 2).err().unwrap()];
        {
            let mut d = dev::get().unwrap().lock().unwrap();
            others.extend([d.reserve_staging(1 << 20).unwrap_err(), d.reserve_chunk(512, &[], &[], &[]).unwrap_err()]);
        }
        assert!(others.iter().all(|e| e.to_string().contains("GPU 0 did not finish")), "{others:?}");
        assert!(log.lock().unwrap().is_empty() && c.iter().all(|c| c.asked.lock().unwrap().is_empty() && c.waited.load(SeqCst) == 0));
        crate::deepseek::mat::dev_free();
        let (mut m, ..) = model(g, &[(8 << 20, 2 << 20), (8 << 20, 1 << 30)], true);
        m.prefill_images(&[PROMPT], &[]).unwrap();
    }
    println!("STUB CARDS done");
}

/// The key rows find no room: slots are given up for them, but only once every card has said its work has ended.
#[test]
fn key_rows_without_room_take_slots_only_from_cards_that_have_finished() {
    if !alone("key_rows_without_room_take_slots_only_from_cards_that_have_finished") { return; }
    let g = synthetic();
    for stuck in [None, Some(0), Some(1)] {
        let (mut m, c, log) = model(g, &[(8 << 20, 2 << 20), (8 << 20, 1 << 30)], true);
        let want = decode(&mut m).unwrap();
        // Card 0 has nothing left, and the next attention has to allocate its rows anew.
        m.reset();
        crate::deepseek::mat::forget_rows(&m.gkv.iter().map(|g| &**g as *const Gkv as usize).collect::<Vec<_>>());
        c[0].left.store(0, SeqCst);
        c[0].late.store(0, SeqCst);
        let slots = crate::deepseek::mat::dev_info().unwrap().1;
        if let Some(i) = stuck { c[i].stuck.store(true, SeqCst); }
        for c in &c { c.asked.lock().unwrap().clear(); }
        log.lock().unwrap().clear();
        let y = decode(&mut m);
        let now = crate::deepseek::mat::dev_info().unwrap().1;
        if stuck.is_none() {
            assert_eq!(y.unwrap(), want);
            assert!(now < slots, "slots made the room");
            continue;
        }
        println!("card {stuck:?} stuck: {:#}", y.unwrap_err());
        assert_eq!(now, slots, "no slot was given up");
        // One refused request for memory, and after it no second one, no launch and no copy on any card.
        let asked: Vec<Vec<bool>> = c.iter().map(|c| c.asked.lock().unwrap().iter().map(|a| a.1).collect()).collect();
        assert_eq!(asked, [vec![false], vec![]]);
        // Before it the step had its first projections, read back.
        assert_eq!(log.lock().unwrap().last().unwrap().1, 'r');
        assert!(dev::exact::broken().is_some() && m.toks.is_empty());
        log.lock().unwrap().clear();
        for c in &c { c.stuck.store(false, SeqCst); }
        assert!(m.prefill_images(&[PROMPT], &[]).is_err() && m.try_step(1).is_err() && log.lock().unwrap().is_empty());
    }
    println!("STUB CARDS done");
}

#[test]
fn what_cannot_be_exact_is_refused_at_load() {
    if !alone("what_cannot_be_exact_is_refused_at_load") { return; }
    let g = synthetic();
    let big = [(1 << 30, 1 << 30)];
    let why = |m: &mut DsModel| m.set_exact().unwrap_err().to_string();
    let (mut m, ..) = model(g, &big, false);
    m.cfg.clamp_exp[1] = 0.0;
    assert_eq!(why(&mut m), "layer 1 has no activation clamp");
    m.cfg.clamp_exp[1] = 10.0;
    for (k, v) in [("STRATA_DS_DUMP", "x"), ("STRATA_DS_TRACE", "1"), ("STRATA_DS_FORCE_TOPK", "x"), ("STRATA_DS_CPU_SHARE", "0.5"), ("STRATA_DS_BATCH", "0"),
        ("STRATA_DS_PREFILL_CHAIN", "1"), ("STRATA_DS_PREFILL_RESIDENT", "1"), ("STRATA_DS_PREFILL_HOST", "1"), ("STRATA_DS_PREFILL_GROUP", "2"), ("STRATA_DS_CHUNK", "1024"), ("STRATA_CUDA_BLAS", "1")] {
        // SAFETY: this process runs this test alone.
        unsafe { std::env::set_var(k, v) };
        let e = why(&mut m);
        unsafe { std::env::remove_var(k) };
        assert!(e.contains(k), "{e}");
    }
    let gate = m.layers[1].gate_inp.gpu.take();
    assert_eq!(why(&mut m), "blk.1.ffn_gate_inp did not fit in VRAM");
    m.layers[1].gate_inp.gpu = gate;
    m.layers[0].gsh.gpu = Some(STAGED);
    assert_eq!(why(&mut m), "blk.0.ffn_gate_shexp did not fit in VRAM");
    // What a prompt would find missing: the attention's scratch, then the staging area; and a scale in the tile GEMMs.
    let (mut m, c, _) = model(g, &big, false);
    for scales in [[0.5, 1.0], [1.0, 0.5], [1.0, 1.0]] {
        (m.layers[1].uexps.scale, m.layers[0].dsh.scale) = (scales[0], scales[1]);
        if scales != [1.0; 2] { assert!(why(&mut m).contains("has scaled experts")); }
    }
    c[0].left.store(1000, SeqCst);
    assert!(why(&mut m).contains("MiB for the attention of 512 tokens"));
    c[0].left.store((4 * 512 * 4 * (36 + 32 + 32) + 4 * 512 * 520) * 2, SeqCst);
    assert!(why(&mut m).contains("MiB for expert matrices"));
    assert!(m.exact.is_none());
    c[0].left.store(1 << 40, SeqCst);
    m.set_exact().unwrap();
    assert!(m.prefill_images(&[PROMPT, IMAGE], &[vec![0.0; 256]]).is_err());
    // Asked before an image is loaded or projected.
    assert!(m.takes(1).is_err() && m.takes(0).is_ok());
    println!("STUB CARDS done");
}
