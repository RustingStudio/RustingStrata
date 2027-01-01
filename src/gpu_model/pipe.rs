//! Decode of several slots at once over a `--device` split: while one card runs one slot's layers, the next card runs
//! another slot's. Each step is the forward its slot would run alone (`GpuModel::run` of one token), part by part.
//!
//! A session (`pipe_session`) lends each part of the split to a thread of its own, as `prefill_pipelined` does. A step
//! passes through the parts in order, and each part takes the steps in the order they come. Outside a session the model
//! is whole and nothing here is in use: prefill, K/V growth, slot files and resizes only ever see an idle, whole model.

use super::{GpuModel, HC_CNT, gq_min};
use anyhow::ensure;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SendError, Sender, channel};

/// What everything answers once a failure could not be cleared.
pub const RELOAD: &str = "an earlier GPU failure left the model in an unknown state: load the model again";

/// A slot's greedy next token and, if asked for, its logits.
pub type PipeAnswer = anyhow::Result<(u32, Vec<f32>)>;

/// Which step an answer belongs to: the slot and the number of its step in this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipeSeat { pub slot: usize, pub seq: u64 }

/// One step of one slot on its way over the parts.
struct Step<T> {
    seat: PipeSeat, token: u32, want: bool, tag: T,
    /// What a part hands the next, as `pass` does: the rows of `x` (every residual stream) and the PLE input.
    x: Vec<f32>, pe: Vec<f32>,
}

/// What the parts' threads share during a session.
#[derive(Default)]
struct Shared {
    /// `GpuModel::failing`. Set by the first failure: from then on no part starts a forward, and every step is answered with
    /// an error.
    failed: std::sync::Arc<AtomicBool>,
    /// Its text, for the steps that failed because of it.
    why: Mutex<String>,
    /// A thread panicked inside a forward: its backend's state is unknown.
    panicked: AtomicBool,
    /// Slots whose step did not come through every part: the parts disagree about their state.
    torn: Mutex<Vec<usize>>,
}

impl Shared {
    fn why(&self) -> String { self.why.lock().unwrap_or_else(|e| e.into_inner()).clone() }
}

/// The model thread's end of a session.
pub struct PipeLine<'l, T> {
    tx: Sender<Step<T>>,
    shared: &'l Shared,
    /// Each slot's position after the steps pushed so far, the positions its K/V has room for, and its step under way.
    pos: Vec<usize>, room: Vec<usize>, busy: Vec<Option<u64>>,
    seq: &'l AtomicU64,
}

impl<T> PipeLine<'_, T> {
    /// Whether slot `s` may take a step now: none of its is under way, and its K/V has room. K/V grows only between
    /// sessions, so a slot without room ends the session.
    pub fn takes(&self, s: usize) -> bool { self.busy[s].is_none() && self.pos[s] < self.room[s] }

    /// Queue slot `s`'s step behind the others on the first card. Only after `takes`.
    pub fn push(&mut self, s: usize, token: u32, want: bool, tag: T) -> anyhow::Result<()> {
        ensure!(self.takes(s), "pipe: slot {s} cannot take a step");
        let seq = self.seq.fetch_add(1, Relaxed);
        (self.busy[s], self.pos[s]) = (Some(seq), self.pos[s] + 1);
        // The threads end only once this sender is gone, so the first one is there.
        let step = Step { seat: PipeSeat { slot: s, seq }, token, want, tag, x: vec![], pe: vec![] };
        self.tx.send(step).map_err(|_| anyhow::anyhow!("pipe: the first card's thread is gone"))
    }

    /// A step was answered. False (and nothing changes) when it is not the slot's step under way.
    pub fn landed(&mut self, seat: PipeSeat) -> bool {
        if self.busy.get(seat.slot) != Some(&Some(seat.seq)) { return false; }
        self.busy[seat.slot] = None;
        true
    }

    /// Steps under way.
    pub fn under_way(&self) -> usize { self.busy.iter().flatten().count() }

    /// A card failed: push nothing more and end the session.
    pub fn failed(&self) -> bool { self.shared.failed.load(Relaxed) }
}

impl GpuModel<'_> {
    /// Whether a session can run now: a CUDA split over distinct cards, several slots, every expert in VRAM on every
    /// part, and none of the paths that keep state between the parts or work on the host. Can change after a resize.
    pub fn pipe_fits(&self) -> bool {
        self.next.is_some() && self.slots() > 1 && !self.paged_kv() && !self.must_reload() && self.rpc.is_empty() && self.ngram.is_none() && self.pf_mrope.is_none() && !self.mrope
            && self.parts().all(|p| p.gpu.name() == "cuda" && p.stream.is_none() && p.mtp.is_none() && p.dflash.is_none() && p.ext_draft.is_none()
                && !p.lora_host_deltas && p.lora_down.is_empty() && p.host_exp.is_none() && p.dense_pf.is_none()
                && (p.worker.is_none() || p.expert_fast_path())
                // Mapped experts count as resident, but lie in host memory.
                && p.cache.as_ref().is_none_or(|c| !c.mapped())
                && !(p.first..p.first + p.layers.len()).any(crate::host_attn::on_host)
                && p.no_cvec())
            && self.distinct_cards()
    }

    fn no_cvec(&self) -> bool {
        #[cfg(feature = "cvec")]
        return self.cvec.is_none();
        #[cfg(not(feature = "cvec"))]
        true
    }

    fn distinct_cards(&self) -> bool {
        let Some(mut ids) = self.parts().map(|p| p.card).collect::<Option<Vec<_>>>() else { return false };
        let n = ids.len();
        ids.sort_unstable();
        ids.dedup();
        ids.len() == n
    }

    /// Run a session: `drive` pushes steps into the line (on this thread) and returns to end it. The steps under way then
    /// finish and the parts are joined again, whatever happened. `done` gets each step's tag and answer, once, on a
    /// part's thread. Ok: every step pushed was answered with its result. An error: a card failed. Every step that did not
    /// come through got an error, its slot was reset, and the model goes on; if the cards could not be brought back
    /// to a known state the model refuses all work until it is loaded again.
    pub fn pipe_session<T: Send>(&mut self, done: &(dyn Fn(T, PipeSeat, PipeAnswer) + Sync), drive: impl FnOnce(&mut PipeLine<T>)) -> anyhow::Result<()> {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        ensure!(self.pipe_fits(), "pipe: this model or its state does not decode over the split at once");
        let (cur, ns) = (self.cur, self.slots());
        let pos = (0..ns).map(|s| self.slot_position(s)).collect();
        let room = (0..ns).map(|s| self.parts().map(|p| p.kv_cap.get(s).copied().unwrap_or(p.ctx)).min().unwrap_or(0).min(self.ctx)).collect();
        let mut rest: Vec<Box<Self>> = Vec::new();
        let mut nx = self.next.take();
        while let Some(mut b) = nx { nx = b.next.take(); rest.push(b); }
        let shared = Shared { failed: self.failing.clone(), ..Default::default() };
        // A panic in `drive` must not skip the joining below.
        let r = catch_unwind(AssertUnwindSafe(|| std::thread::scope(|sc| {
            let (tx, rx) = channel::<Step<T>>();
            let n = rest.len() + 1;
            let mut from = Some(rx);
            for (i, part) in std::iter::once(&mut *self).chain(rest.iter_mut().map(|b| &mut **b)).enumerate() {
                let rx: Receiver<Step<T>> = from.take().unwrap();
                let to = if i + 1 < n { let (tx, rx) = channel(); from = Some(rx); Some(tx) } else { None };
                let shared = &shared;
                // Ends when the sender before it is gone and its queue is empty.
                sc.spawn(move || for step in rx { part.pipe_step(i, step, to.as_ref(), shared, done); });
            }
            let mut line = PipeLine { tx, shared: &shared, pos, room, busy: vec![None; ns], seq: &SEQ };
            drive(&mut line);
        })));
        let mut acc = None;
        for mut b in rest.into_iter().rev() { b.next = acc; acc = Some(b); }
        self.next = acc;
        // Every part ran the last step's slot; the caller goes on with the one it had.
        self.use_slot(cur);
        let failed = shared.failed.load(Relaxed);
        if failed {
            let torn = std::mem::take(&mut *shared.torn.lock().unwrap_or_else(|e| e.into_inner()));
            let ok = self.pipe_recover(&torn, shared.panicked.load(Relaxed));
            self.use_slot(cur);
            if ok.is_ok() { self.failing.store(false, Relaxed); }
            if let Err(e) = ok {
                self.refuse_until_reload();
                if let Err(p) = r { std::panic::resume_unwind(p) }
                return Err(e.context(format!("a card failed ({}) and its state could not be cleared: load the model again", shared.why())));
            }
        }
        if let Err(p) = r { std::panic::resume_unwind(p) }
        ensure!(!failed, "a card failed while several slots decoded: {}", shared.why());
        Ok(())
    }

    /// Part `i`'s share of a step, then the next part's queue or the answer.
    fn pipe_step<T: Send>(&mut self, i: usize, mut step: Step<T>, to: Option<&Sender<Step<T>>>, shared: &Shared, done: &(dyn Fn(T, PipeSeat, PipeAnswer) + Sync)) {
        let mut own = None;
        if !shared.failed.load(Relaxed) {
            match catch_unwind(AssertUnwindSafe(|| self.pipe_forward(i, &mut step))) {
                Ok(Ok(Some(a))) => return done(step.tag, step.seat, Ok(a)),
                Ok(Ok(None)) => match to.expect("only the last part answers").send(step) {
                    Ok(()) => return,
                    Err(SendError(s)) => { step = s; own = Some(anyhow::anyhow!("pipe: the next card's thread is gone")); }
                },
                Ok(Err(e)) => own = Some(e),
                Err(_) => { shared.panicked.store(true, Relaxed); own = Some(anyhow::anyhow!("pipe: device {i}'s thread panicked")); }
            }
        }
        if let Some(e) = &own {
            let mut why = shared.why.lock().unwrap_or_else(|e| e.into_inner());
            if why.is_empty() { *why = format!("{e:#}"); }
        }
        shared.torn.lock().unwrap_or_else(|e| e.into_inner()).push(step.seat.slot);
        shared.failed.store(true, Relaxed);
        let e = own.unwrap_or_else(|| anyhow::anyhow!("not run: a card failed ({})", shared.why()));
        done(step.tag, step.seat, Err(e));
    }

    /// The forward of one token through this part alone: what `verify_greedy` and `pass` do for it. The answer on the
    /// last part.
    fn pipe_forward<T>(&mut self, i: usize, step: &mut Step<T>) -> PipeForward {
        debug_assert!(self.next.is_none(), "the parts are apart during a session");
        self.use_slot(step.seat.slot);
        // As `pass`: a later part takes both from the first, whose are 0 and false here (`pipe_fits`, no shifted slot). Its own can
        // be left from an image prompt.
        if i > 0 { (self.rope_offset, self.mrope) = (0, false); }
        ensure!(self.pos < self.kv_rows() && self.rope_offset == 0, "pipe: slot {} has no room or shifted positions", step.seat.slot);
        let seq = self.begin_seq();
        if i == 0 { self.put_embed(&[step.token])?; } else {
            self.gpu.put(&step.x, &self.x, 0)?;
            if !step.pe.is_empty() { self.gpu.put(&step.pe, &self.bufs["emb"], 0)?; }
        }
        self.gpu.put(&[self.kv_row(self.pos) as i32, seq as i32], &self.step_buf, 0)?;
        self.gpu.put(&[self.pos as i32 + self.rope_offset, seq as i32], &self.rope_buf, 0)?;
        self.run(1)?;
        let c = &self.m.cfg;
        let gq = gq_min(self.pos, 1);
        let mut out = None;
        if self.output.is_none() {
            self.gpu.sync()?;
            self.finish(1, gq, None)?;
            step.x = self.gpu.get::<f32>(&self.x, 0, c.hc_n.max(1) * c.n_embd)?;
            step.pe = match self.bufs.get("emb") { Some(e) => self.gpu.get::<f32>(e, 0, c.n_embd)?, None => vec![] };
        } else {
            let g = &self.gpu;
            g.argmax_rows(self.logits.addr(), c.n_vocab, 1, self.amax.addr())?;
            let mut t = g.get::<i32>(&self.amax, 0, 1)?[0] as u32;
            if self.finish(1, gq, None)? {
                g.argmax_rows(self.logits.addr(), c.n_vocab, 1, self.amax.addr())?;
                t = g.get::<i32>(&self.amax, 0, 1)?[0] as u32;
            }
            out = Some((t, if step.want { g.get::<f32>(&self.logits, 0, c.n_vocab)? } else { vec![] }));
        }
        self.after_forward(1)?;
        Ok(out)
    }

    /// After a failure, with the parts joined: wait for every card, clear what an interrupted forward leaves in shared
    /// scratch, and reset the slots in `torn` on every part.
    /// A hyper-connection model collects a MoE's output in `mo`, which is zero between forwards: the stream write that
    /// clears it can be left to the next layer (`hc_pend`), and a forward that stops before it leaves its rows there.
    fn pipe_recover(&mut self, torn: &[usize], panicked: bool) -> anyhow::Result<()> {
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.gpu.sync_freed()?;
            q.hc_pend.set(0);
            q.hc_defer.set(false);
            if q.m.cfg.hc_n > 0 {
                q.gpu.memset(&q.bufs["mo"])?;
                if let Some(c) = &q.hc_cnt { debug_assert_eq!(c.len(), 4 * HC_CNT); q.gpu.memset(c)?; }
                if let Some(pf) = &q.pf { pf.clear_hc_output(&*q.gpu)?; }
            }
            p = q.next.as_deref_mut();
        }
        ensure!(!panicked, "a card's thread panicked inside a forward");
        for &s in torn {
            self.use_slot(s);
            self.reset()?;
        }
        for q in self.parts() { q.gpu.sync()?; }
        Ok(())
    }

    /// Refuse every forward and reset from now on, on every part, and keep the other threads that use a card off it: the
    /// image encoder and the one that registers expert pages.
    pub(super) fn refuse_until_reload(&mut self) {
        self.needs_reload.store(true, Relaxed);
        crate::vision::close_gpu();
        for p in self.parts() { if let Some(r) = &p._expert_reg { r.stop.store(true, Relaxed); } }
    }

    /// Whether a failure left the model refusing all work (`check_reload`).
    pub fn must_reload(&self) -> bool { self.needs_reload.load(Relaxed) }

    /// `must_reload` for other threads.
    pub fn reload_flag(&self) -> std::sync::Arc<AtomicBool> { self.needs_reload.clone() }

    /// For other threads that would use a card: a failure is not cleared yet, or never will be.
    pub fn failing_flag(&self) -> std::sync::Arc<AtomicBool> { self.failing.clone() }

    /// An error once `refuse_until_reload` was called. First in every entry that reaches a card.
    pub(super) fn check_reload(&self) -> anyhow::Result<()> {
        ensure!(!self.must_reload(), RELOAD);
        Ok(())
    }
}

type PipeForward = anyhow::Result<Option<(u32, Vec<f32>)>>;

#[cfg(test)]
mod tests;
