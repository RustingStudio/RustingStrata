//! `Sched` over the stand-in cards of `gpu_model::pipe::tests`: real `Client`s on their own threads send their steps, and the
//! scheduler decides what runs. Prompts are fed directly, since those cards have the kernels of one token only.

#[path = "gpu_model/pipe/tests/mem.rs"]
mod mem;

use super::{Client, Job, Runner, Sched, gave_up, gpu_model_stats};
use mem::{Ctl, bits, feed, forced, model_file, prompt};
use rusting_strata as lib;
use rusting_strata::gguf::Gguf;
use rusting_strata::gpu_model::GpuModel;
use rusting_strata::model::Model;
use rusting_strata::serve::Stats;
use std::sync::atomic::Ordering::SeqCst;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type Reply = anyhow::Result<Vec<Vec<u32>>>;

struct Rig<'m> { g: GpuModel<'m>, ctl: Vec<Arc<Ctl>>, s: Sched, jobs: Receiver<Job>, tx: Sender<Job>, stats: Mutex<Stats> }

impl<'m> Rig<'m> {
    fn new(m: &'m Model<'m>, ns: usize, ctx: usize) -> Rig<'m> {
        let (g, ctl) = mem::load(m, 4, ns, ctx);
        assert!(g.pipe_fits());
        let (tx, jobs) = channel();
        let stats = Mutex::new(Stats { slot_list: (0..ns).map(|i| super::idle_slot(&g, i)).collect(), ..Default::default() });
        Rig { g, ctl, s: Sched { held: vec![false; ns], freed: vec![0; ns], who: vec![0; ns], piped: true, ..Default::default() }, jobs, tx, stats }
    }
    /// Slot `s` takes prompt `id`, as an admitted chat does.
    fn admit(&mut self, s: usize, id: usize, n: usize) {
        self.g.use_slot(s);
        self.g.reset().unwrap();
        feed(&mut self.g, &prompt(id, n));
        self.g.use_slot(0);
        self.s.held[s] = true;
    }
    /// A client on slot `s`: `n` steps of reply `id` after `wait`, then it leaves.
    fn client(&self, s: usize, id: usize, n: usize, wait: Duration) -> std::thread::JoinHandle<Reply> {
        let mut c = Client { tx: self.tx.clone(), lost: self.g.reload_flag(), failing: self.g.failing_flag(), slot: Some(s), owner: 0, #[cfg(feature = "cvec")] cvec: false, conn: None, started: None };
        std::thread::spawn(move || {
            std::thread::sleep(wait);
            (0..n).map(|i| c.step(forced(id, i), true).map(|(t, l)| { assert_eq!(t as usize, lib::ops::argmax(&l)); bits(&l) })).collect()
        })
    }
    fn dispatch(&mut self) { self.s.take(&self.jobs, self.s.wait(), &self.g, &self.stats); self.s.dispatch(&mut self.g, &self.jobs, &self.tx, &self.stats, None, &mut || {}); }
    fn until_idle(&mut self) { while self.s.decoding() > 0 { self.dispatch(); } }
    fn ops(&self) -> usize { self.ctl.iter().map(|c| c.ops.load(SeqCst)).sum() }
    fn wide(&self) -> usize { self.ctl.iter().map(|c| c.wide.load(SeqCst)).sum() }
}

/// What reply `id` of `n` steps gives alone in a model with one slot.
fn alone(m: &Model, ctx: usize, id: usize, len: usize, n: usize) -> Vec<Vec<u32>> {
    let mut g = mem::load(m, 4, 1, ctx).0;
    feed(&mut g, &prompt(id, len));
    (0..n).map(|i| bits(&g.step(forced(id, i)).unwrap())).collect()
}

macro_rules! model { ($m:ident, $moe:expr) => { let f = model_file(false, $moe); let g = Gguf::open(&f.0).unwrap(); let $m = Model::load(&g).unwrap(); } }
const SOON: Duration = Duration::from_millis(1);

/// Steps that arrive only after the scheduler looked, in the middle of a prompt's share. They went to `step_rows` there.
#[test]
fn steps_that_come_late_between_two_chunks_do_not_share_a_forward() {
    model!(m, true);
    for piped in [true, false] {
        let mut r = Rig::new(&m, 3, 256);
        r.s.piped = piped;
        for s in 0..3 { r.admit(s, s, 9 + s); }
        let c: Vec<_> = (0..3).map(|s| r.client(s, s, 12, Duration::from_millis(30))).collect();
        assert!(r.s.steps.is_empty());
        // Shares as short as a few steps: they end with steps under way and steps not yet taken.
        while r.s.decoding() > 0 { let end = Instant::now() + Duration::from_millis(40); r.s.between(&mut r.g, &r.jobs, &r.tx, &r.stats, end).unwrap(); }
        for (s, c) in c.into_iter().enumerate() {
            let got = c.join().unwrap().unwrap();
            if piped { assert_eq!(got, alone(&m, 256, s, 9 + s, 12), "slot {s}"); }
        }
        // The dispatch without sessions does share, so the counter tells.
        assert_eq!(r.wide() > 0, !piped);
    }
}

#[test]
fn a_client_that_leaves_and_the_next_one_in_its_slot() {
    model!(m, true);
    let mut r = Rig::new(&m, 3, 256);
    for s in 0..3 { r.admit(s, s, 7); }
    let c: Vec<_> = [40, 5, 40].into_iter().enumerate().map(|(s, n)| r.client(s, s, n, SOON)).collect();
    while r.s.held[1] { r.dispatch(); }
    r.admit(1, 9, 11);
    let next = r.client(1, 9, 25, SOON);
    r.until_idle();
    let got: Vec<_> = c.into_iter().map(|c| c.join().unwrap().unwrap()).collect();
    for (s, n) in [40, 5, 40].into_iter().enumerate() { assert_eq!(got[s], alone(&m, 256, s, 7, n), "slot {s}"); }
    assert_eq!(next.join().unwrap().unwrap(), alone(&m, 256, 9, 11, 25));
    assert!(r.stats.lock().unwrap().slot_list.iter().all(|s| !s.is_processing));
    assert_eq!(r.wide(), 0);
}

/// A client whose connection is gone while its step is under way. It leaves once that step is answered (`Client::step` waits
/// for it), a prompt takes the free slot while the others decode, and all of them get their own replies.
#[test]
fn a_prompt_in_the_slot_of_a_client_that_went_away() {
    model!(m, true);
    let mut r = Rig::new(&m, 3, 256);
    for s in 0..3 { r.admit(s, s, 7); }
    let c: Vec<_> = [0, 2].into_iter().map(|s| r.client(s, s, 60, SOON)).collect();
    let (gone, tx) = (r.client(1, 1, 6, SOON), r.tx.clone());
    let next = std::thread::spawn(move || { let got = gone.join().unwrap(); chat(&tx); got });
    // The session goes on without it until the prompt comes.
    while r.s.chats.is_empty() { r.dispatch(); }
    r.s.chats.clear();
    assert!(!r.s.held[1] && r.s.steps.iter().all(|b| b.0 != 1), "its slot is free and none of its steps waits");
    assert_eq!(next.join().unwrap().unwrap(), alone(&m, 256, 1, 7, 6));
    r.admit(1, 9, 11);
    let next = r.client(1, 9, 25, SOON);
    r.until_idle();
    for (s, c) in [0, 2].into_iter().zip(c) { assert!(c.join().unwrap().unwrap() == alone(&m, 256, s, 7, 60), "slot {s}"); }
    assert!(next.join().unwrap().unwrap() == alone(&m, 256, 9, 11, 25), "the slot's next request");
    assert_eq!(r.wide(), 0);
}

/// Replies of very different lengths over prompts of different lengths, one that joins later, down to a single one.
#[test]
fn uneven_replies_that_join_and_leave() {
    model!(m, true);
    let mut r = Rig::new(&m, 4, 256);
    let of = [(5, 3), (90, 150), (30, 40)];
    for (s, (len, _)) in of.into_iter().enumerate() { r.admit(s, s, len); }
    let c: Vec<_> = of.into_iter().enumerate().map(|(s, (_, n))| r.client(s, s, n, SOON)).collect();
    while r.s.held[0] { r.dispatch(); }
    r.admit(3, 7, 60);
    let late = r.client(3, 7, 80, SOON);
    r.until_idle();
    for ((s, (len, n)), c) in of.into_iter().enumerate().zip(c) { assert_eq!(c.join().unwrap().unwrap(), alone(&m, 256, s, len, n), "slot {s}, {n} tokens"); }
    assert_eq!(late.join().unwrap().unwrap(), alone(&m, 256, 7, 60, 80), "the one that joined");
    assert_eq!(r.wide(), 0);
}

#[test]
fn idle_prefill_needs_one_request_and_no_pending_work() {
    let chat = || Job::Chat { ids: vec![1, 2, 3], sys: 0, keep: 2, owner: 0,
        #[cfg(feature = "cvec")] cvec: false, gone: Default::default(), back: channel().0 };
    let mut s = Sched { held: vec![false; 2], ..Default::default() };
    let one = [(0, chat())];
    assert!(s.solo_text(1, &one));
    assert!(!s.solo_text(2, &one));
    assert!(!s.solo_text(1, &[]));
    assert!(!s.solo_text(1, &[(0, chat()), (1, chat())]));
    s.held[1] = true;
    assert!(!s.solo_text(1, &one));
    s.held[1] = false;
    s.chats.push_back(chat());
    assert!(!s.solo_text(1, &one));
    s.chats.clear();
    s.steps.push((1, 0, false, channel().0));
    assert!(!s.solo_text(1, &one));
}

fn chat(tx: &Sender<Job>) {
    let (back, r) = channel();
    std::mem::forget(r);
    tx.send(Job::Chat { ids: vec![1, 2, 3], sys: 0, keep: 2, owner: 0, #[cfg(feature = "cvec")] cvec: false, gone: Default::default(), back }).unwrap();
}

/// A prompt that has a free slot ends the session, steps under way and all; one that has none waits without ending it.
#[test]
fn a_prompt_ends_the_session_only_when_a_slot_is_free() {
    model!(m, true);
    for free in [true, false] {
        let mut r = Rig::new(&m, if free { 4 } else { 3 }, 256);
        for s in 0..3 { r.admit(s, s, 6); }
        let c: Vec<_> = (0..3).map(|s| r.client(s, s, 60, SOON)).collect();
        let tx = r.tx.clone();
        // Inject the prompt from the first session poll. With a fixed sleep
        // all replies can finish before the prompt thread gets scheduled.
        let mut sent = false;
        while r.s.chats.is_empty() {
            r.s.take(&r.jobs, r.s.wait(), &r.g, &r.stats);
            r.s.dispatch(&mut r.g, &r.jobs, &r.tx, &r.stats, None, &mut || {
                if !sent { chat(&tx); sent = true; }
            });
            assert!(r.s.decoding() > 0 || !r.s.chats.is_empty());
        }
        // The session that took the prompt in: over at once, or only when a reply had ended and left its slot.
        assert_eq!(r.s.decoding() == 3, free, "a prompt with a free slot is not kept waiting, one without does not end the session");
        r.s.chats.clear();
        r.until_idle();
        for (s, c) in c.into_iter().enumerate() { assert_eq!(c.join().unwrap().unwrap(), alone(&m, 256, s, 6, 60), "slot {s}"); }
        assert_eq!(r.wide(), 0);
    }
}

/// A model switch, an unload or a stop lets the replies that run finish: `poll` sees the request, and nothing else changes.
#[test]
fn replies_finish_when_a_switch_or_a_stop_is_asked_for() {
    model!(m, true);
    let mut r = Rig::new(&m, 2, 256);
    for s in 0..2 { r.admit(s, s, 6); }
    let c: Vec<_> = (0..2).map(|s| r.client(s, s, 40, SOON)).collect();
    let mut asked = 0;
    while r.s.decoding() > 0 {
        r.s.take(&r.jobs, r.s.wait(), &r.g, &r.stats);
        r.s.dispatch(&mut r.g, &r.jobs, &r.tx, &r.stats, None, &mut || asked += 1);
    }
    assert!(asked > 10, "requests are taken in during a session");
    for (s, c) in c.into_iter().enumerate() { assert_eq!(c.join().unwrap().unwrap(), alone(&m, 256, s, 6, 40)); }
    assert!(r.s.steps.is_empty() && !r.g.must_reload());
}

/// K/V that grows ends the session and goes on; K/V that cannot grow fails its own slot only. (Slots grow only without
/// experts, so on the dense model.)
#[test]
fn kv_growth_and_a_refused_growth() {
    model!(m, false);
    let want: Vec<_> = [(0, 505), (1, 30), (2, 498)].map(|(id, len)| alone(&m, 1200, id, len, 24)).into();
    for refuse in [false, true] {
        let mut r = Rig::new(&m, 3, 1200);
        for (s, len) in [505, 30, 498].into_iter().enumerate() { r.admit(s, s, len); }
        // The first growth asks for memory on card 0 first.
        if refuse { *r.ctl[0].fault.lock().unwrap() = Some(("alloc", 0, false)); }
        let c: Vec<_> = (0..3).map(|s| r.client(s, s, 24, SOON)).collect();
        r.until_idle();
        let got: Vec<_> = c.into_iter().map(|c| c.join().unwrap()).collect();
        let failed: Vec<usize> = (0..3).filter(|&s| got[s].is_err()).collect();
        assert_eq!(failed.len(), usize::from(refuse), "{failed:?}");
        for s in (0..3).filter(|s| !failed.contains(s)) { assert_eq!(*got[s].as_ref().unwrap(), want[s], "slot {s}"); }
        for s in failed { assert!(format!("{:#}", got[s].as_ref().unwrap_err()).contains("no VRAM to grow"), "slot {s}"); }
        assert_eq!(r.wide(), 0);
        assert!(!r.g.must_reload());
    }
}

/// A slot at the end of its context gets the usual error alone; the others step one by one meanwhile.
#[test]
fn a_full_slot_fails_alone() {
    model!(m, true);
    let mut r = Rig::new(&m, 3, 64);
    for (s, n) in [60, 6, 8].into_iter().enumerate() { r.admit(s, s, n); }
    let c: Vec<_> = (0..3).map(|s| r.client(s, s, 20, SOON)).collect();
    r.until_idle();
    let got: Vec<_> = c.into_iter().map(|c| c.join().unwrap()).collect();
    assert!(format!("{:#}", got[0].as_ref().unwrap_err()).contains("context full"));
    assert_eq!((got[1].as_ref().unwrap(), got[2].as_ref().unwrap()), (&alone(&m, 64, 1, 6, 20), &alone(&m, 64, 2, 8, 20)));
    assert_eq!(r.wide(), 0);
}

/// One client on a server with several slots: the forwards of `--parallel 1`.
#[test]
fn one_client_on_several_slots() {
    model!(m, true);
    let mut r = Rig::new(&m, 4, 256);
    r.admit(2, 5, 12);
    let c = r.client(2, 5, 30, SOON);
    r.until_idle();
    assert_eq!(c.join().unwrap().unwrap(), alone(&m, 256, 5, 12, 30));
    assert_eq!(r.wide(), 0);
}

/// A failure that can be cleared, and one that cannot: then every request gets its error, also the ones that come
/// later, and the server is to end.
#[test]
fn a_failed_card_under_the_scheduler() {
    model!(m, true);
    for clears in [true, false] {
        let mut r = Rig::new(&m, 3, 256);
        for s in 0..3 { r.admit(s, s, 6); }
        *r.ctl[2].fault.lock().unwrap() = Some(("combine", 20, false));
        r.ctl[2].fail_sync_freed.store(!clears, SeqCst);
        let c: Vec<_> = (0..3).map(|s| r.client(s, s, 30, SOON)).collect();
        r.until_idle();
        let bad = c.into_iter().enumerate().filter(|(s, _)| *s < 3).map(|(_, c)| c.join().unwrap()).filter(|x| x.is_err()).count();
        assert!(bad > 0 && (clears || bad == 3), "{bad} of 3 got an error");
        assert_eq!(r.g.must_reload(), !clears);
        if clears {
            for s in 0..3 { r.admit(s, s + 3, 8); }
            let c: Vec<_> = (0..3).map(|s| r.client(s, s + 3, 15, SOON)).collect();
            r.until_idle();
            for (s, c) in c.into_iter().enumerate() { assert_eq!(c.join().unwrap().unwrap(), alone(&m, 256, s + 3, 8, 15)); }
        } else {
            r.s.held[0] = true;
            let c = r.client(0, 0, 1, SOON);
            r.until_idle();
            assert!(c.join().unwrap().is_err());
        }
    }
    let now = Instant::now();
    assert!(!gave_up(now, 1) && gave_up(now, 0) && gave_up(now - Duration::from_secs(11), 1));
}

/// An image of `n` rows that is the whole prompt, and its embeddings. Its positions run ahead of the rows, so the slot
/// is `slot_shifted` after it.
fn image(id: usize, n: usize) -> (lib::vision::Prompt, Vec<Vec<Vec<f32>>>) {
    let positions = (0..n).map(|i| [3 + (i / 8) as i32, (i % 8) as i32, 5, 1]).collect();
    let p = lib::vision::Prompt { ids: prompt(id, n), positions, images: vec![lib::vision::ImageSpan { start: 0, width: n, height: 1 }], next_position: n as i32 + 9 };
    (p, vec![(0..n).map(|i| (0..64).map(|d| ((i * 31 + d * 7 + id) % 97) as f32 / 97.0 - 0.5).collect()).collect()])
}

/// While an image slot is held the others step one by one, with the bits they have alone; so does the image slot.
#[test]
fn an_image_slot_beside_text_slots() {
    model!(m, true);
    let (p, e) = image(1, 20);
    let mut g = mem::load(&m, 4, 1, 256).0;
    g.prefill_image(&p, &e).unwrap();
    assert!(g.slot_shifted(0));
    let want: Vec<_> = (0..25).map(|i| bits(&g.step(forced(1, i)).unwrap())).collect();
    let mut r = Rig::new(&m, 3, 256);
    for s in [0, 2] { r.admit(s, s, 8 + s); }
    r.g.use_slot(1);
    r.g.prefill_image(&p, &e).unwrap();
    r.s.held[1] = true;
    assert!(r.g.pipe_fits() && r.g.slot_shifted(1));
    // The image reply ends first: the text slots then go on in sessions.
    let c = [(0, 40), (1, 25), (2, 40)].map(|(s, n)| r.client(s, s, n, SOON));
    r.until_idle();
    let got = c.map(|c| c.join().unwrap().unwrap());
    assert_eq!(got[1], want);
    for s in [0, 2] { assert_eq!(got[s], alone(&m, 256, s, 8 + s, 40), "slot {s}"); }
    assert_eq!(r.wide(), 0);
}

/// Experts that lose their VRAM while the server runs (`/v1/vram`): the slots step one by one, the CPU worker computes the
/// missing ones, and the bits are those of the same steps without the scheduler. With the VRAM back, sessions run again.
#[test]
fn experts_out_of_vram_for_a_while() {
    model!(m, true);
    let mut r = Rig::new(&m, 3, 256);
    r.g.adapt_every = 0;
    r.g.vram_reserve(Some((4 << 30) + (300 << 10))).unwrap();
    assert!(!r.g.pipe_fits(), "some experts are out of VRAM");
    let mut want = vec![];
    for s in 0..3 {
        r.admit(s, s, 7);
        r.g.use_slot(s);
        want.push((0..20).map(|i| bits(&r.g.step(forced(s, i)).unwrap())).collect::<Vec<_>>());
    }
    assert!(r.g.parts().map(|p| p.misses).sum::<usize>() > 0, "the CPU worker had experts to compute");
    for s in 0..3 { r.admit(s, s, 7); }
    let c: Vec<_> = (0..3).map(|s| r.client(s, s, 20, SOON)).collect();
    r.until_idle();
    for (s, c) in c.into_iter().enumerate() { assert_eq!(c.join().unwrap().unwrap(), want[s], "slot {s}"); }
    assert_eq!(r.wide(), 0);
    r.g.vram_reserve(None).unwrap();
    assert!(r.g.pipe_fits());
    for s in 0..3 { r.admit(s, s, 7); }
    let c: Vec<_> = (0..3).map(|s| r.client(s, s, 20, SOON)).collect();
    r.until_idle();
    for (s, c) in c.into_iter().enumerate() { assert_eq!(c.join().unwrap().unwrap(), alone(&m, 256, s, 7, 20), "slot {s}, VRAM back"); }
}

/// `POST /v1/vram` while three replies run: the session ends, the experts leave, decode goes on slot after slot without an
/// error, and sessions come back with the experts.
#[test]
fn experts_that_leave_and_return_while_replies_run() {
    model!(m, true);
    let mut r = Rig::new(&m, 3, 256);
    r.g.adapt_every = 0;
    for s in 0..3 { r.admit(s, s, 7); }
    let c: Vec<_> = (0..3).map(|s| r.client(s, s, 200, SOON)).collect();
    let (tx, (back, answers)) = (r.tx.clone(), channel());
    let ask = |reserve| tx.send(Job::Vram { reserve, back: back.clone() }).unwrap();
    let (mut fits, mut polls, mut serial, mut again) = (vec![], 0, 0, 0);
    while r.s.decoding() > 0 {
        r.s.take(&r.jobs, r.s.wait(), &r.g, &r.stats);
        // Asked for by the replies' progress: early in the first session, and back after some steps without the experts.
        r.s.dispatch(&mut r.g, &r.jobs, &r.tx, &r.stats, None, &mut || { polls += 1; if polls == 20 { ask(Some((4 << 30) + (300 << 10))); } });
        match fits.len() { 1 => { serial += 1; if serial == 10 { ask(None); } } 2 => again += 1, _ => {} }
        // As the model thread does between two dispatches.
        for j in std::mem::take(&mut r.s.slot_jobs) {
            let Job::Vram { reserve, back } = j else { unreachable!() };
            back.send(r.g.vram_reserve(reserve)).unwrap();
            fits.push(r.g.pipe_fits());
        }
    }
    for _ in 0..2 { answers.recv().unwrap().unwrap(); }
    assert_eq!(fits, [false, true], "out of VRAM, then back");
    assert!(serial >= 10 && again > 0, "steps ran in both states: {serial}, {again}");
    assert!(r.g.parts().map(|p| p.misses).sum::<usize>() > 0, "the CPU worker had experts to compute");
    for (s, c) in c.into_iter().enumerate() { assert_eq!(c.join().unwrap().unwrap().len(), 200, "slot {s} had no error"); }
    assert_eq!(r.wide(), 0);
    // What comes after it is what an undisturbed model gives.
    for s in 0..3 { r.admit(s, s, 7); }
    let c: Vec<_> = (0..3).map(|s| r.client(s, s, 20, SOON)).collect();
    r.until_idle();
    for (s, c) in c.into_iter().enumerate() { assert_eq!(c.join().unwrap().unwrap(), alone(&m, 256, s, 7, 20), "slot {s} afterwards"); }
}

/// A card fails for good while the decoding slots have their share of a prompt, text or image: the prompt ends there, and
/// from then on nothing reaches a card. That covers the statistics, waiting and new requests, and a request's own thread.
#[test]
fn a_card_that_fails_for_good_ends_the_prompt_that_runs() {
    model!(m, true);
    for img in [false, true] {
        let mut r = Rig::new(&m, 3, 256);
        for s in 0..2 { r.admit(s, s, 6); }
        gpu_model_stats(&r.g, &mut r.stats.lock().unwrap());
        assert!(r.stats.lock().unwrap().vram.is_some());
        let c: Vec<_> = (0..2).map(|s| r.client(s, s, 200, SOON)).collect();
        for x in &r.ctl { x.chunks.store(true, SeqCst); }
        r.g.use_slot(2);
        let (mut calls, mut at) = (0, 0);
        let Rig { g, ctl, s, jobs, tx, stats } = &mut r;
        // As the server's: it passes the error on. Only the second share fails, so the prompt has gone on once.
        let mut between = |g: &mut GpuModel| {
            calls += 1;
            if calls == 2 { *ctl[1].fault.lock().unwrap() = Some(("combine", 9, false)); ctl[1].fail_sync_freed.store(true, SeqCst); }
            let r = s.between(g, jobs, tx, stats, Instant::now() + Duration::from_millis(if calls == 1 { 60 } else { 20_000 }));
            at = ctl.iter().map(|c| c.ops.load(SeqCst)).sum();
            r
        };
        let e = if img {
            let (p, e) = image(2, 230);
            g.prefill_image_cached_with(&p, &e, &[7], 0, 200, &mut between).map(|_| ())
        } else {
            g.short = 1;
            g.prefill_cached_with(&prompt(2, 120), 0, 100, &mut between).map(|_| ())
        }.unwrap_err();
        assert!(format!("{e:#}").contains("load the model again"), "{e:#}");
        assert!(r.g.must_reload());
        assert_eq!(calls, 2, "the prompt did not go on");
        assert_eq!(r.ops(), at, "image {img}: the prompt reached a card after the failure");
        // As the server's loop goes on: statistics, then only refusals.
        gpu_model_stats(&r.g, &mut r.stats.lock().unwrap());
        assert!(r.stats.lock().unwrap().vram.is_none());
        let (back, chat) = channel();
        r.tx.send(Job::Chat { ids: vec![1, 2, 3], sys: 0, keep: 2, owner: 0, #[cfg(feature = "cvec")] cvec: false, gone: Default::default(), back }).unwrap();
        let (back, pic) = channel();
        let (p, embs) = image(3, 9);
        r.tx.send(Job::Image { p, embs, hashes: vec![1], sys: 0, keep: 2, owner: 0, #[cfg(feature = "cvec")] cvec: false, gone: Default::default(), back }).unwrap();
        let (back, vram) = channel();
        r.tx.send(Job::Vram { reserve: None, back }).unwrap();
        let (back, slot) = channel();
        r.tx.send(Job::Slot { slot: 0, action: "erase".into(), file: None, owner: 0, back }).unwrap();
        while r.s.decoding() > 0 { r.s.refuse(&r.g, &r.jobs, &r.stats); }
        r.s.refuse(&r.g, &r.jobs, &r.stats);
        for c in c { assert!(c.join().unwrap().is_err(), "a reply that ran gets an error"); }
        assert!(chat.recv().unwrap().is_err() && pic.recv().unwrap().is_err() && vram.recv().unwrap().is_err() && slot.recv().unwrap().is_err());
        // A request that comes after it: refused on its own thread, before the image encoder runs and before it is queued.
        let mut late = Client { tx: r.tx.clone(), lost: r.g.reload_flag(), failing: r.g.failing_flag(), slot: None, owner: 0, #[cfg(feature = "cvec")] cvec: false, conn: None, started: None };
        assert!(late.chat(&[1, 2], 0, 1).is_err());
        let mut encoded = false;
        assert!(Runner::Slot(late).with_vram_room(0, || { encoded = true; Ok(()) }).is_err() && !encoded);
        assert!(r.jobs.try_recv().is_err());
        assert_eq!(r.ops(), at, "image {img}: something reached a card after the failure");
    }
}

/// A card fails while the scheduler waits for jobs and a request waits to be taken in. No request is taken in after that
/// before the failure is cleared, or at all if it cannot be, and one that runs does not start the image encoder. Once it is
/// cleared the request that waited is served as ever.
#[test]
fn no_request_is_taken_in_while_a_failure_is_handled() {
    model!(m, true);
    for clears in [true, false] {
        let mut r = Rig::new(&m, 3, 256);
        for s in 0..2 { r.admit(s, s, 6); }
        *r.ctl[1].fault.lock().unwrap() = Some(("combine", 15, false));
        r.ctl[1].hold.store(1, SeqCst);
        r.ctl[1].fail_sync_freed.store(!clears, SeqCst);
        let c: Vec<_> = (0..2).map(|s| r.client(s, s, 60, SOON)).collect();
        let mut picture = Runner::Slot(Client { tx: r.tx.clone(), lost: r.g.reload_flag(), failing: r.g.failing_flag(), slot: None, owner: 0, #[cfg(feature = "cvec")] cvec: false, conn: None, started: None });
        let (ctl, failing) = (r.ctl[1].clone(), r.g.failing_flag());
        // The failure is held back until the other slot's step waits behind it too. Then nothing but its own answers ends the
        // scheduler's wait, and by those the failure is known.
        let (mut held, mut let_go, mut late, mut encoded_late) = (0, false, 0, false);
        while !let_go {
            r.s.take(&r.jobs, r.s.wait(), &r.g, &r.stats);
            r.s.dispatch(&mut r.g, &r.jobs, &r.tx, &r.stats, None, &mut || {
                if failing.load(SeqCst) { late += 1; encoded_late |= picture.with_vram_room(0, || Ok(())).is_ok(); }
                held += usize::from(ctl.hold.load(SeqCst) == 2);
                if held == 8 && !let_go { let_go = true; ctl.hold.store(3, SeqCst); }
            });
        }
        assert_eq!((late, encoded_late), (0, false), "clears {clears}: a request was taken in after the failure");
        assert_eq!((r.g.must_reload(), failing.load(SeqCst)), (!clears, !clears));
        let mut encoded = false;
        assert_eq!(picture.with_vram_room(0, || { encoded = true; Ok(()) }).is_ok(), clears);
        assert_eq!(encoded, clears);
        if clears {
            // Served now: a text request in the free slot beside the replies that go on, and an image after them.
            r.admit(2, 7, 9);
            let next = r.client(2, 7, 30, SOON);
            r.until_idle();
            assert_eq!(next.join().unwrap().unwrap(), alone(&m, 256, 7, 9, 30));
            let (p, e) = image(1, 20);
            r.g.use_slot(1);
            let first = bits(&r.g.prefill_image(&p, &e).unwrap());
            assert_eq!(first, bits(&mem::load(&m, 4, 1, 256).0.prefill_image(&p, &e).unwrap()));
            // Between the failure and its end, on a request's own thread.
            failing.store(true, SeqCst);
            assert!(picture.with_vram_room(0, || Ok(())).unwrap_err().to_string().contains("being cleared"));
        } else {
            while r.s.decoding() > 0 { r.s.refuse(&r.g, &r.jobs, &r.stats); }
        }
        let failed = c.into_iter().map(|c| c.join().unwrap()).filter(|x| x.is_err()).count();
        assert!(failed > 0 && (clears || failed == 2));
    }
}
