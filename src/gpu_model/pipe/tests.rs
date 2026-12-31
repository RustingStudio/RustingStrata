//! The small model and `Mem`, the cards of the CPU tests: tests/mem.rs. The `cuda_` tests run the same model and checks on
//! real cards: STRATA_PIPE_TEST_CARDS=4 cargo test --release --lib pipe::tests::cuda_ -- --ignored --test-threads=1

mod mem;

use super::{PipeAnswer, PipeSeat};
use crate as lib;
use crate::backend::Backend;
use crate::gguf::Gguf;
use crate::gpu_model::{GpuModel, Mixer};
use crate::model::Model;
use crate::ops::{Sampler, argmax};
use mem::{LAYERS, Mem, bits, feed, forced, model_file, prompt};
use std::sync::Arc;
use std::sync::atomic::Ordering::SeqCst;

fn load<'a>(m: &'a Model<'a>, cards: usize, ns: usize) -> (GpuModel<'a>, Vec<Arc<mem::Ctl>>) { mem::load(m, cards, ns, 256) }

type Logits = Vec<Vec<Vec<u32>>>;

fn prefill_slots(gm: &mut GpuModel, prompts: &[usize]) -> Logits {
    prompts.iter().enumerate().map(|(s, &n)| {
        gm.use_slot(s);
        gm.reset().unwrap();
        vec![bits(&feed(gm, &prompt(s, n)))]
    }).collect()
}

/// Every slot's logits, prompt and `replies[s]` forced steps, the slots taking turns step by step.
fn serial(gm: &mut GpuModel, prompts: &[usize], replies: &[usize]) -> Logits {
    let mut out = prefill_slots(gm, prompts);
    for i in 0..*replies.iter().max().unwrap() {
        for s in (0..prompts.len()).filter(|&s| i < replies[s]) {
            gm.use_slot(s);
            out[s].push(bits(&gm.step(forced(s, i)).unwrap()));
        }
    }
    out
}

/// Slot `s` alone in a model with one slot. `id`: which prompt and forced tokens.
fn alone(gm: &mut GpuModel, id: usize, prompt_len: usize, reply: usize) -> Vec<Vec<u32>> {
    gm.reset().unwrap();
    let mut out = vec![bits(&feed(gm, &prompt(id, prompt_len)))];
    for i in 0..reply { out.push(bits(&gm.step(forced(id, i)).unwrap())); }
    out
}

/// Sessions until every slot has its steps `from[s]..to[s]`, each next step pushed as soon as the one before it is
/// answered; a session ends after `most` answers. Answers go to `out`; an error is returned with the slots that got one.
fn piped(gm: &mut GpuModel, from: &[usize], to: &[usize], most: usize, out: &mut Logits) -> Result<(), (String, Vec<usize>)> {
    let mut at = from.to_vec();
    while (0..at.len()).any(|s| at[s] < to[s]) {
        let (tx, rx) = std::sync::mpsc::channel::<(usize, PipeSeat, PipeAnswer)>();
        let done = |slot: usize, seat: PipeSeat, a: PipeAnswer| { assert_eq!(slot, seat.slot); tx.send((slot, seat, a)).unwrap(); };
        let (mut errs, mut answers) = (vec![], 0);
        let mut take = |at: &mut Vec<usize>, errs: &mut Vec<usize>, (s, _, a): (usize, PipeSeat, PipeAnswer)| match a {
            Ok((t, l)) => { assert_eq!(t as usize, argmax(&l)); out[s].push(bits(&l)); at[s] += 1; }
            Err(_) => errs.push(s),
        };
        let cur = gm.cur;
        let r = gm.pipe_session(&done, |line| {
            let mut sent = at.clone();
            loop {
                for s in 0..at.len() {
                    if sent[s] < to[s] && sent[s] == at[s] && answers < most && !line.failed() && line.takes(s) { line.push(s, forced(s, at[s]), true, s).unwrap(); sent[s] += 1; }
                }
                if line.under_way() == 0 || answers >= most { break; }
                let a = rx.recv().unwrap();
                assert!(line.landed(a.1));
                assert!(!line.landed(a.1), "a step lands once");
                answers += 1;
                take(&mut at, &mut errs, a);
            }
        });
        assert!(gm.parts().all(|p| p.cur == cur), "every part has the slot current that was before");
        // Those that finished while the session drained.
        for a in rx.try_iter() { take(&mut at, &mut errs, a); }
        if let Err(e) = r { errs.sort_unstable(); return Err((format!("{e:#}"), errs)); }
        assert!(errs.is_empty());
    }
    Ok(())
}

const PROMPTS: [usize; 4] = [21, 5, 34, 13];
const REPLIES: [usize; 4] = [17, 40, 9, 26];

#[test]
fn every_logit_equals_the_slot_alone_and_the_serial_steps() {
    for q8 in [false, true] {
        let f = model_file(q8, true);
        let g = Gguf::open(&f.0).unwrap();
        let m = Model::load(&g).unwrap();
        let mut one = load(&m, 1, 1).0;
        let want: Logits = (0..4).map(|s| alone(&mut one, s, PROMPTS[s], REPLIES[s])).collect();
        assert!(want[0][3] != want[1][3] && want[1][5] != want[1][6], "the logits tell slots and positions apart");
        for cards in [2, 4] {
            for ns in 2..=4 {
                let (mut gm, ctl) = load(&m, cards, ns);
                assert!(gm.pipe_fits());
                assert_eq!(serial(&mut gm, &PROMPTS[..ns], &REPLIES[..ns]), want[..ns], "{cards} cards, {ns} slots, serial");
                ctl.iter().for_each(|c| c.slow_us.store(100, SeqCst));
                ctl[0].at_once.1.store(0, SeqCst);
                // One long session, and many short ones that end with steps under way.
                for most in [usize::MAX, 7] {
                    let mut got = prefill_slots(&mut gm, &PROMPTS[..ns]);
                    piped(&mut gm, &vec![0; ns], &REPLIES[..ns], most, &mut got).unwrap();
                    assert_eq!(got, want[..ns], "{cards} cards, {ns} slots, sessions of {most}");
                }
                assert!(ctl[0].at_once.1.load(SeqCst) >= 2, "{cards} cards, {ns} slots: no two cards worked at once");
                assert_eq!(gm.part_layers().len(), cards);
            }
        }
    }
}

#[test]
fn a_state_saved_between_sessions_comes_back() {
    let f = model_file(false, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    let mut gm = load(&m, 4, 3).0;
    let want = serial(&mut gm, &PROMPTS[..3], &[12; 3]);
    let mut got = prefill_slots(&mut gm, &PROMPTS[..3]);
    piped(&mut gm, &[0; 3], &[4; 3], usize::MAX, &mut got).unwrap();
    gm.use_slot(1);
    gm.save_state().unwrap();
    for _ in 0..3 {
        // Slot 1 goes on from the saved state each time; the others just go on or stand still.
        piped(&mut gm, &[4, 4, 4], &[4, 12, 4], 5, &mut got).unwrap();
        assert_eq!(got[1][5..], want[1][5..]);
        got[1].truncate(5);
        gm.use_slot(1);
        gm.restore_state().unwrap();
    }
    piped(&mut gm, &[4; 3], &[12; 3], usize::MAX, &mut got).unwrap();
    assert_eq!(got, want);
}

#[test]
fn restored_experts_forget_partial_residency_prefixes_in_every_slot() {
    let f = model_file(false, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    let mut gm = load(&m, 4, 3).0;
    gm.cache_ram = 32 << 20;
    gm.vram_reserve(Some((4 << 30) + (300 << 10))).unwrap();
    assert!(!gm.pipe_fits());
    for slot in 0..3 {
        gm.use_slot(slot);
        let ids = prompt(slot, 7);
        feed(&mut gm, &ids);
        gm.stash(&ids).unwrap();
    }
    assert!(!gm.parked.is_empty());
    assert!(gm.sys().is_some());
    gm.vram_reserve(None).unwrap();
    assert!(gm.pipe_fits());
    assert!(gm.parked.is_empty());
    for slot in 0..3 {
        gm.use_slot(slot);
        assert!(gm.parts().all(|p| p.saved_ids.is_empty() && p.checkpoints.is_empty()));
        assert_eq!(gm.pos, 7);
        assert_eq!(gm.cache_begin(&prompt(slot, 8), 7).unwrap(), 0);
    }
    gm.reset().unwrap();
    let ids = prompt(2, 7);
    feed(&mut gm, &ids);
    gm.stash(&ids).unwrap();
    gm.vram_reserve(None).unwrap();
    assert_eq!(gm.saved_ids, ids, "no-op reserve must preserve the prefix");
}

/// What an image prompt leaves on the later cards (`pass` hands both on with the next step) does not reach a session.
#[test]
fn leftovers_of_an_image_prompt_on_later_cards() {
    let f = model_file(false, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    let mut gm = load(&m, 4, 2).0;
    let want = serial(&mut gm, &PROMPTS[..2], &[8, 8]);
    let mut got = prefill_slots(&mut gm, &PROMPTS[..2]);
    let mut p = gm.next.as_deref_mut();
    while let Some(q) = p {
        (q.mrope, q.rope_offset) = (true, 5);
        for s in &mut q.seqs { s.rope = 5; }
        p = q.next.as_deref_mut();
    }
    piped(&mut gm, &[0; 2], &[8; 2], usize::MAX, &mut got).unwrap();
    assert_eq!(got, want);
}

/// Context checkpoints (`--ctx-checkpoints`): one taken before a session is good after it, a slot that failed loses its
/// own with its state, and the other slots keep theirs.
#[test]
fn checkpoints_outlive_sessions_and_go_with_a_failed_slot() {
    let f = model_file(false, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    let mut one = load(&m, 1, 1).0;
    let want: Logits = (0..3).map(|s| alone(&mut one, s, 10, 8)).collect();
    let (mut gm, ctl) = load(&m, 4, 3);
    gm.cache_ram = 1 << 30;
    gm.set_ctx_checkpoints(4, 8);
    for s in 0..3 {
        gm.use_slot(s);
        feed(&mut gm, &prompt(s, 10));
        gm.checkpoint(&prompt(s, 10)).unwrap();
        for t in 0..6 { gm.step(t).unwrap(); }
    }
    let kept = |gm: &GpuModel, s: usize| if s == gm.cur { gm.checkpoints.len() } else { gm.seqs[s].checkpoints.len() };
    // Back to the checkpoint, and on from there.
    let back = |gm: &mut GpuModel, s: usize| {
        gm.use_slot(s);
        gm.restore_checkpoint(0).unwrap();
        assert!(gm.parts().all(|p| p.pos == 10));
        for i in 0..8 { assert_eq!(bits(&gm.step(forced(s, i)).unwrap()), want[s][i + 1], "slot {s}, step {i}"); }
    };
    let mut got: Logits = vec![vec![]; 3];
    piped(&mut gm, &[0; 3], &[9, 7, 8], 6, &mut got).unwrap();
    assert_eq!([0, 1, 2].map(|s| kept(&gm, s)), [1; 3]);
    back(&mut gm, 1);
    // Slot 2 has no step under way when a card fails.
    *ctl[1].fault.lock().unwrap() = Some(("combine", 3, false));
    let (_, failed) = piped(&mut gm, &[0; 3], &[9, 9, 0], usize::MAX, &mut got).unwrap_err();
    assert!(!failed.is_empty() && !failed.contains(&2));
    for s in 0..3 {
        assert_eq!(kept(&gm, s), usize::from(!failed.contains(&s)), "slot {s}, failed {failed:?}");
        if failed.contains(&s) { assert_eq!((gm.slot_saved(s).0.len(), gm.slot_position(s)), (0, 0)); } else { back(&mut gm, s); }
    }
}

/// A failure after each kind of kernel, on each card. Every slot with a step under way gets an error and starts
/// over; the others go on; and what comes next has the bits of a model that never failed.
#[test]
fn a_failed_card_leaves_nothing_behind() {
    let f = model_file(false, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    let mut one = load(&m, 1, 1).0;
    let want: Logits = (0..4).map(|s| alone(&mut one, s, PROMPTS[s], 12)).collect();
    let mut hit_mo = 0;
    for op in ["combine", "hc_write", "route", "attn", "kv_store", "conv", "deltanet", "ple", "htod", "dtoh", "sync", "argmax"] {
        for card in 0..4 {
            if op == "ple" && card > 0 || op == "argmax" && card < 3 || op == "sync" && card == 3 { continue; }
            let (mut gm, ctl) = load(&m, 4, 4);
            let mut got = prefill_slots(&mut gm, &PROMPTS);
            piped(&mut gm, &[0; 4], &[3; 4], usize::MAX, &mut got).unwrap();
            // Slot 3 has no step under way when the card fails: it goes on where it was.
            *ctl[card].fault.lock().unwrap() = Some((op, 5, false));
            let (e, failed) = piped(&mut gm, &[3, 3, 3, 3], &[12, 12, 12, 3], usize::MAX, &mut got).unwrap_err();
            assert!(e.contains("injected failure"), "{e}");
            assert!(!failed.is_empty() && failed.iter().all(|&s| s < 3), "{op} on card {card}: {failed:?}");
            assert_eq!(gm.part_layers(), [2; 4]);
            let mut p = Some(&gm);
            while let Some(q) = p {
                assert!(q.gpu.get::<f32>(&q.bufs["mo"], 0, q.bufs["mo"].len() / 4).unwrap().iter().all(|&x| x == 0.0), "{op} on card {card}: `mo` is not clear");
                assert_eq!((q.hc_pend.get(), q.hc_defer.get()), (0, false));
                p = q.next.as_deref();
            }
            hit_mo += usize::from(op == "combine");
            for s in 0..4 { assert_eq!(got[s], want[s][..got[s].len()], "{op} on card {card}, slot {s}: answered before the failure"); }
            // The failed slots answer their prompt again, the others go on.
            for &s in &failed {
                gm.use_slot(s);
                assert_eq!(gm.pos, 0);
                got[s] = vec![bits(&feed(&mut gm, &prompt(s, PROMPTS[s])))];
            }
            let at: Vec<usize> = got.iter().map(|g| g.len() - 1).collect();
            piped(&mut gm, &at, &[12; 4], usize::MAX, &mut got).unwrap();
            assert_eq!(got, want, "{op} on card {card}: after the failure");
        }
    }
    assert_eq!(hit_mo, 4);
}

#[test]
fn an_unknown_state_refuses_work_until_the_model_is_loaded_again() {
    let file = std::env::temp_dir().join(format!("strata_pipe_slot_{}", std::process::id()));
    let f = model_file(false, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    for panics in [true, false] {
        for card in 0..4 {
            let (mut gm, ctl) = load(&m, 4, 3);
            let mut got = prefill_slots(&mut gm, &PROMPTS[..3]);
            // A saved state and a slot file, so that every entry has something to work on.
            gm.use_slot(0);
            gm.save_state().unwrap();
            (gm.saved_ids, gm.reply_base) = (prompt(0, PROMPTS[0]), prompt(0, PROMPTS[0]));
            gm.save_slot(0, &file).unwrap();
            *ctl[card].fault.lock().unwrap() = Some(("combine", 3, panics));
            ctl[card].fail_sync_freed.store(!panics, SeqCst);
            let (e, failed) = piped(&mut gm, &[0; 3], &[9; 3], usize::MAX, &mut got).unwrap_err();
            assert!(e.contains("load the model again"), "{e}");
            assert!(!failed.is_empty());
            assert_eq!(gm.part_layers(), [2; 4], "the parts are joined");
            ctl[card].fail_sync_freed.store(false, SeqCst);
            assert!(!gm.pipe_fits());
            assert!(gm.must_reload());
            every_entry_refuses(&mut gm, &ctl, &file);
        }
    }
    let _ = std::fs::remove_file(&file);
}

/// Every public entry that could reach a card gives an error, and no card sees an operation.
fn every_entry_refuses(gm: &mut GpuModel, ctl: &[Arc<mem::Ctl>], file: &std::path::Path) {
    type Entry = (&'static str, fn(&mut GpuModel, &std::path::Path) -> anyhow::Result<()>);
    let entries: &[Entry] = &[
        ("step", |g, _| g.step(1).map(|_| ())),
        ("step_greedy", |g, _| g.step_greedy(1).map(|_| ())),
        ("verify", |g, _| g.verify(&[1, 2]).map(|_| ())),
        ("verify_with_head_inputs", |g, _| g.verify_with_head_inputs(&[1, 2]).map(|_| ())),
        ("step_rows", |g, _| g.step_rows(&[(0, 1, false), (1, 1, true)]).map(|_| ())),
        ("step_batch", |g, _| g.step_batch(&[(0, 1, false), (1, 1, true)]).map(|_| ())),
        ("kv_step", |g, _| g.kv_step(1)),
        ("prefill", |g, _| g.prefill(&[1, 2, 3]).map(|_| ())),
        ("prefill_with", |g, _| g.prefill_with(&[1, 2, 3], &mut |_| Ok(())).map(|_| ())),
        ("prefill_cached", |g, _| g.prefill_cached(&[1, 2, 3], 1, 2).map(|_| ())),
        ("prefill_slots", |g, _| g.prefill_slots(&[(0, 0, &[1, 2, 3], 1, 2)], &mut |_| Ok(())).map(|_| ())),
        ("prefill_image", |g, _| {
            let p = crate::vision::Prompt { ids: vec![1, 2, 3], positions: (0..3).map(|i| [i; 4]).collect(), images: vec![], next_position: 3 };
            g.prefill_image(&p, &[]).map(|_| ())
        }),
        ("pf_end", |g, _| g.pf_end().map(|_| ())),
        ("reset", |g, _| g.reset()),
        ("save_state", |g, _| g.save_state()),
        ("restore_state", |g, _| g.restore_state()),
        ("stash", |g, _| g.stash(&[1, 2])),
        ("unstash", |g, _| g.unstash()),
        ("rollback", |g, _| g.rollback(0, 1)),
        ("rollback_tokens", |g, _| g.rollback_tokens(0, 1, &[1, 2])),
        ("keep_reply", |g, _| g.keep_reply(&[1, 2], 0, 0)),
        ("mark_reply", |g, _| g.mark_reply(1, 0)),
        ("force_tokens", |g, _| g.force_tokens(&[1, 2], &mut 0).map(|_| ())),
        ("spec_step", |g, _| g.spec_step(1, 0, &mut Sampler::greedy()).map(|_| ())),
        ("hybrid_spec_step", |g, _| g.hybrid_spec_step(1, 0, &mut Sampler::greedy()).map(|_| ())),
        ("ngram_spec_step", |g, _| g.ngram_spec_step(1, &mut Sampler::greedy()).map(|_| ())),
        ("dflash_spec_step", |g, _| g.dflash_spec_step(1, &mut Sampler::greedy()).map(|_| ())),
        ("ext_draft_spec_step", |g, _| g.ext_draft_spec_step(1, &mut Sampler::greedy()).map(|_| ())),
        ("mtp_draft", |g, _| g.mtp_draft(1, 0).map(|_| ())),
        ("vram_reserve", |g, _| g.vram_reserve(None).map(|_| ())),
        ("with_vram_room", |g, _| g.with_vram_room(1 << 20, || Ok(()))),
        ("shrink_for_warmup", |g, _| g.shrink_for_warmup().map(|_| ())),
        ("save_slot", |g, f| g.save_slot(0, &f.with_extension("other")).map(|_| ())),
        ("restore_slot", |g, f| g.restore_slot(1, f, 0).map(|_| ())),
        ("erase_slot", |g, _| g.erase_slot(1).map(|_| ())),
        ("sync_saved_to_prompt_cache", |g, _| g.sync_saved_to_prompt_cache()),
        ("hidden", |g, _| g.hidden().map(|_| ())),
        ("last_head_input", |g, _| g.last_head_input().map(|_| ())),
        #[cfg(feature = "cvec")]
        ("set_cvec_enabled", |g, _| g.set_cvec_enabled(true)),
        #[cfg(feature = "cvec")]
        ("set_slot_cvec", |g, _| g.set_slot_cvec(1, true)),
        ("pipe_session", |g, _| g.pipe_session(&|_: (), _, _| {}, |_| {})),
    ];
    let ops = || ctl.iter().map(|c| c.ops.load(SeqCst)).sum::<usize>();
    for (name, f) in entries {
        let before = ops();
        let r = f(gm, file);
        assert_eq!(ops(), before, "{name} reached a card");
        let e = format!("{:#}", r.expect_err(name));
        assert!(e.contains("load the model again") || *name == "pipe_session", "{name}: {e}");
    }
    // What the scheduler calls that cannot fail.
    let before = ops();
    gm.use_slot(1);
    gm.use_slot(0);
    let _ = (gm.pipe_fits(), gm.slot_position(1), gm.slot_saved(0), gm.slot_shifted(1), gm.slot_match(0, &[1, 2, 3], 2, 0, false));
    assert!(gm.reload_flag().load(SeqCst));
    assert_eq!(ops(), before);
}

#[test]
fn a_panic_on_the_models_thread_still_joins_the_parts() {
    let f = model_file(false, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    let mut gm = load(&m, 4, 2).0;
    let want = serial(&mut gm, &PROMPTS[..2], &[3, 3]);
    let mut got = prefill_slots(&mut gm, &PROMPTS[..2]);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = gm.pipe_session(&|_: (), _, _| {}, |_| panic!("scheduler"));
    }));
    assert!(r.is_err());
    assert_eq!(gm.part_layers(), [2; 4]);
    piped(&mut gm, &[0; 2], &[3; 2], usize::MAX, &mut got).unwrap();
    assert_eq!(got, want);
}

#[test]
fn the_gate_and_the_line_hold_steps_back() {
    let f = model_file(false, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    assert!(!load(&m, 1, 3).0.pipe_fits(), "one card");
    assert!(!load(&m, 4, 1).0.pipe_fits(), "one slot");
    let twice = |id| Box::new(Mem::new(id, Default::default())) as Box<dyn Backend>;
    assert!(!GpuModel::load_split(&m, vec![twice(3), twice(3)], 256, 16, 0, 0, 2).unwrap().pipe_fits(), "one card twice");
    let mut gm = load(&m, 2, 2).0;
    // Paged K/V on any card: its pages move during a forward and are kept for one slot only.
    let later = gm.next.as_mut().unwrap();
    later.kvrt = Some(crate::kv_runtime::KvRuntime::new(&*later.gpu, 1, 1, 1, 1, 2, 256, 64, 64, 1, 64).unwrap());
    assert!(!gm.pipe_fits(), "paged K/V");
    gm.next.as_mut().unwrap().kvrt = None;
    assert!(gm.pipe_fits());
    // Experts read in place from host memory (`STRATA_MAP_EXPERTS`) on any card: each has its table entry, none is in VRAM.
    let set = |gm: &mut GpuModel, on| gm.next.as_mut().unwrap().cache.as_mut().unwrap().set_mapped(on);
    set(&mut gm, true);
    assert!(gm.parts().all(|p| p.expert_fast_path()) && !gm.pipe_fits(), "mapped experts");
    set(&mut gm, false);
    assert!(gm.pipe_fits());
    gm.use_slot(0);
    feed(&mut gm, &prompt(0, 255));
    gm.use_slot(1);
    feed(&mut gm, &prompt(1, 4));
    let (tx, rx) = std::sync::mpsc::channel();
    gm.pipe_session(&|_: (), seat, a: PipeAnswer| tx.send((seat, a)).unwrap(), |line| {
        assert!(line.takes(0) && line.takes(1));
        line.push(0, 1, false, ()).unwrap();
        assert!(!line.takes(0), "one step of a slot at a time");
        assert!(line.push(0, 1, false, ()).is_err());
        let (seat, a) = rx.recv().unwrap();
        assert!(a.unwrap().1.is_empty(), "logits only when asked for");
        assert!(!line.landed(PipeSeat { slot: 0, seq: seat.seq + 1 }), "another step's answer");
        assert!(line.landed(seat));
        assert!(!line.takes(0), "the context is full");
        assert!(line.takes(1));
    }).unwrap();
    assert!(gm.layers.iter().any(|l| matches!(l.mixer, Mixer::Delta { .. })));
}

/// A failure right after each layer's forward, where a MoE's output waits in `mo` for the stream write that clears it.
fn fail_after_each_layer(gm: &mut GpuModel) {
    let want = serial(gm, &PROMPTS[..3], &[12; 3]);
    for il in 0..LAYERS {
        let mut got = prefill_slots(gm, &PROMPTS[..3]);
        piped(gm, &[0; 3], &[3; 3], usize::MAX, &mut got).unwrap();
        let mut p = Some(&*gm);
        while let Some(q) = p { q.fail_after_layer.set((q.first..q.first + q.layers.len()).contains(&il).then_some(il)); p = q.next.as_deref(); }
        let (e, failed) = piped(gm, &[3; 3], &[12; 3], usize::MAX, &mut got).unwrap_err();
        assert!(e.contains("injected failure after layer"), "{e}");
        for &s in &failed { gm.use_slot(s); got[s] = vec![bits(&feed(gm, &prompt(s, PROMPTS[s])))]; }
        let at: Vec<usize> = got.iter().map(|g| g.len() - 1).collect();
        piped(gm, &at, &[12; 3], usize::MAX, &mut got).unwrap();
        assert!(equal(&format!("after a failure at layer {il}"), &got, &want));
    }
}

#[test]
fn a_failure_before_the_deferred_write_leaves_nothing_behind() {
    let f = model_file(false, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    for cards in [2, 4] { fail_after_each_layer(&mut load(&m, cards, 3).0); }
}

/// Cards for the `cuda_` tests: STRATA_PIPE_TEST_CARDS, at least 2.
fn cards() -> usize { std::env::var("STRATA_PIPE_TEST_CARDS").ok().and_then(|v| v.parse().ok()).expect("STRATA_PIPE_TEST_CARDS=2..4") }

fn load_cuda<'a>(m: &'a Model<'a>, n: usize, ctx: usize, ns: usize) -> GpuModel<'a> {
    let gpus = (0..n).map(|i| Box::new(crate::cuda::Gpu::new(i).unwrap()) as Box<dyn Backend>).collect();
    let gm = GpuModel::load_split_margins(m, gpus, ctx, 256, &vec![512 << 20; n], Some(&vec![1.0; n]), 0, ns).unwrap();
    assert!(gm.parts().all(|p| p.cache.as_ref().unwrap().fully_resident()));
    gm
}

/// The first place two sets of logits differ: slot, step, how many values, the largest difference.
fn first_diff(a: &Logits, b: &Logits) -> Option<(usize, usize, usize, f32)> {
    a.iter().zip(b).enumerate().find_map(|(s, (a, b))| a.iter().zip(b).enumerate().find(|(_, (a, b))| a != b).map(|(i, (a, b))| {
        let d = a.iter().zip(b).filter(|(x, y)| x != y).map(|(x, y)| (f32::from_bits(*x) - f32::from_bits(*y)).abs());
        (s, i, d.clone().count(), d.fold(0.0, f32::max))
    }))
}

/// Whether `got` equals its reference bit for bit; prints the first difference.
fn equal(what: &str, got: &Logits, want: &Logits) -> bool {
    let d = first_diff(got, want);
    if got != want { println!("{what}: differs, first at (slot, step, values, largest) {d:?}"); }
    got == want
}

/// Real cards, every logit bit for bit. Sessions against the same split's serial steps, and against one slot on the split
/// (`--parallel 1`): a difference fails. The split against one card, serial steps against one slot, and `step_rows`
/// against serial steps run without a session: a difference there is only printed.
#[test]
#[ignore = "needs 2 or more CUDA cards"]
fn cuda_sessions_match_serial_steps() {
    let top = cards();
    // Slot 0 passes the positions where QSA starts to select (2048 + 4).
    let (prompts, replies) = ([2030usize, 37, 300, 5], [60usize, 90, 25, 140]);
    let mut bad = vec![];
    for q8 in [false, true] {
        let f = model_file(q8, true);
        let g = Gguf::open(&f.0).unwrap();
        let m = Model::load(&g).unwrap();
        let mut one = load_cuda(&m, 1, 2304, 1);
        let want: Logits = (0..4).map(|s| alone(&mut one, s, prompts[s], replies[s])).collect();
        drop(one);
        for n in (2..=top).step_by(2) {
            let mut single = load_cuda(&m, n, 2304, 1);
            let split: Logits = (0..4).map(|s| alone(&mut single, s, prompts[s], replies[s])).collect();
            drop(single);
            equal(&format!("no session: split against one card, q8={q8} cards={n}"), &split, &want);
            for ns in 2..=4 {
                let mut gm = load_cuda(&m, n, 2304, ns);
                assert!(gm.pipe_fits(), "{n} cards, {ns} slots");
                let at = format!("q8={q8} cards={n} slots={ns}");
                let turns = serial(&mut gm, &prompts[..ns], &replies[..ns]);
                let split = split[..ns].to_vec();
                let same = equal(&format!("no session: serial steps against one slot, {at}"), &turns, &split);
                for most in [usize::MAX, 9] {
                    let mut got = prefill_slots(&mut gm, &prompts[..ns]);
                    piped(&mut gm, &vec![0; ns], &replies[..ns], most, &mut got).unwrap();
                    let at = format!("{at} session={}", if most == 9 { "short" } else { "long" });
                    if !equal(&format!("session against serial steps, {at}"), &got, &turns) { bad.push(format!("{at} serial")); }
                    // Only where the serial steps have these bits.
                    if same && !equal(&format!("session against one slot, {at}"), &got, &split) { bad.push(format!("{at} split")); }
                }
                let mut rows = prefill_slots(&mut gm, &prompts[..ns]);
                for i in 0..*replies[..ns].iter().max().unwrap() {
                    let r: Vec<_> = (0..ns).filter(|&s| i < replies[s]).map(|s| (s, forced(s, i), true)).collect();
                    gm.use_slot(r[0].0);
                    for (&(s, ..), (_, l)) in r.iter().zip(gm.step_rows(&r).unwrap()) { rows[s].push(bits(&l)); }
                }
                equal(&format!("no session: step_rows against serial steps, {at}"), &rows, &turns);
            }
        }
    }
    assert!(bad.is_empty(), "{bad:?}");
}

/// Real cards: more forwards than a card keeps graphs for (32). The ones past the limit run unrecorded, with the same
/// bits.
#[test]
#[ignore = "needs 2 or more CUDA cards"]
fn cuda_forwards_past_the_graph_limit_have_the_same_bits() {
    let n = cards();
    let f = model_file(true, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    // Two forwards a slot, below and from the positions where the decode attention changes.
    let (ns, before) = (20usize, crate::backend::att_gqa_min() as usize - 6);
    let ctx = before + 64;
    let mut one = load_cuda(&m, n, ctx, 1);
    let want: Logits = (0..ns).map(|s| alone(&mut one, s, before, 12)).collect();
    drop(one);
    let mut gm = load_cuda(&m, n, ctx, ns);
    let mut got = prefill_slots(&mut gm, &vec![before; ns]);
    let counts = |gm: &GpuModel| gm.parts().map(|p| p.gpu.graph_counts()).collect::<Vec<_>>();
    let start = counts(&gm);
    piped(&mut gm, &vec![0; ns], &vec![12; ns], usize::MAX, &mut got).unwrap();
    let end = counts(&gm);
    // Counted as past the limit only while the card keeps all the graphs it may.
    let max = crate::cuda::GRAPHS_MAX as u64;
    assert!(start.iter().zip(&end).all(|(a, b)| b[0] == max && b[1] > a[1] && b[2] > a[2]), "every card replays, keeps {max} graphs and runs past that without one");
    assert!(equal("past the graph limit", &got, &want));
}

/// Real cards, forwards uncaptured (a failed capture runs nothing): a failure after a MoE's output is in `mo` and
/// before the stream write that clears it.
#[test]
#[ignore = "needs 2 or more CUDA cards and STRATA_NO_GRAPH=1"]
fn cuda_a_failure_before_the_deferred_write_leaves_nothing_behind() {
    assert!(std::env::var_os("STRATA_NO_GRAPH").is_some(), "run with STRATA_NO_GRAPH=1");
    let n = cards();
    let f = model_file(true, true);
    let g = Gguf::open(&f.0).unwrap();
    let m = Model::load(&g).unwrap();
    fail_after_each_layer(&mut load_cuda(&m, n, 512, 3));
}
