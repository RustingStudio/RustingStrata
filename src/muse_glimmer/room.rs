//! The model of `rustingstrata serve`, shared by the threads of the requests it answers: one seat for each conversation that may run at
//! once (`--parallel`, at most two; `MuseModel::open_second`). A thread holds the lock while the model works for it, and renders, samples
//! and writes without it. While two replies are being written, the thread that brings the second token feeds both in one step.
use super::dflash::{DfState, MuseDFlash};
use super::forward::{MuseModel, prompt_chunk, talk::Lot};
use crate::vision::VisionProjector;
use anyhow::Result;
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How long a reply's token waits for the other reply's to share its step.
const GATHER: Duration = Duration::from_millis(2);
/// While a reply is being written, a prompt is read in pieces of about this many tokens, and the reply goes on for `PAUSE` between them.
const PIECE: usize = 2048;
const PAUSE: Duration = Duration::from_secs(1);
/// Target features that wait for the drafter while two replies go on without drafts.
const FEATS: usize = 256;

/// What a fed token gave: how many tokens were drafted after it, those accepted, and the logits after them.
pub(super) type Fed = (usize, Vec<u32>, Vec<f32>);

/// What feeds a reply's tokens to the model (`decode_tokens`).
pub(super) trait Feed {
    /// The drafter's widest block; None without one.
    fn block(&self) -> Option<usize>;
    /// The reply begins; `drafts`: with the drafter.
    fn start(&mut self, drafts: bool);
    /// Feeds `next` and up to `k` drafted tokens after it.
    fn feed(&mut self, next: u32, k: usize, eos: &[u32]) -> Fed;
}

fn start(m: &mut MuseModel, drafts: bool) {
    m.mute = !drafts;
    if !drafts { m.take_pending_feats(); }
}

fn feed(m: &mut MuseModel, df: Option<&mut MuseDFlash>, next: u32, k: usize, eos: &[u32]) -> Fed {
    if k > 0 && let Some(d) = df {
        let feats = m.take_pending_feats();
        d.commit_ctx(&feats);
        let draft = d.draft_block(next, m, k);
        if !draft.is_empty() {
            let (accepted, logits) = m.verify_greedy(next, &draft, eos);
            return (draft.len(), accepted, logits);
        }
    }
    (0, vec![], m.step(next))
}

/// A model with one conversation, as `generate` and `chat` have it.
pub(super) struct Alone<'m, 'a> { pub m: &'m mut MuseModel<'a>, pub df: Option<&'m mut MuseDFlash<'a>> }

impl Feed for Alone<'_, '_> {
    fn block(&self) -> Option<usize> { self.df.as_ref().map(|d| d.block_size) }
    fn start(&mut self, drafts: bool) { start(self.m, drafts); }
    fn feed(&mut self, next: u32, k: usize, eos: &[u32]) -> Fed { feed(self.m, self.df.as_deref_mut(), next, k, eos) }
}

#[derive(Default)]
struct Seat {
    /// A request has it; its reply has begun.
    busy: bool,
    decoding: bool,
    /// The reply's next token, while it waits for the other's, and the logits after it once the other thread has fed both.
    offer: Option<u32>,
    answer: Option<Vec<f32>>,
    /// When it was last left.
    used: u64,
}

pub(super) struct Floor<'a> {
    pub m: MuseModel<'a>,
    pub df: Option<MuseDFlash<'a>>,
    pub projector: Option<VisionProjector>,
    pub lot: Lot,
    /// The drafter's context for the seat that is not at work.
    aside: Option<DfState>,
    seats: Vec<Seat>,
    /// The seat whose conversation is in the model's own fields.
    now: usize,
    /// The requests that wait for a seat, in the order they came.
    queue: VecDeque<u64>,
    tick: u64,
}

impl Floor<'_> {
    pub fn sit(&mut self, i: usize) {
        if self.now == i { return; }
        self.m.swap_seats();
        if let (Some(d), Some(s)) = (&mut self.df, &mut self.aside) { d.swap(s); }
        self.now = i;
    }

    /// How many of `ids` the conversation in seat `i` saves `owner`.
    fn saves(&mut self, i: usize, ids: &[u32], owner: u64) -> usize {
        self.sit(i);
        self.m.saves(&self.lot, ids, owner, &self.df).0
    }

    /// The free seat for the prompt `ids`: the one that saves the most of it, unless a parked conversation saves more, which then takes the
    /// seat unused the longest.
    fn pick(&mut self, ids: &[u32], owner: u64) -> Option<usize> {
        let free: Vec<usize> = (0..self.seats.len()).filter(|&i| !self.seats[i].busy).collect();
        let most = free.iter().map(|&i| (self.saves(i, ids, owner), i)).max()?;
        if most.0 > 0 && most.0 >= self.m.saves(&self.lot, ids, owner, &self.df).1 { return Some(most.1); }
        free.into_iter().min_by_key(|&i| self.seats[i].used)
    }

    /// `MuseModel::turn_to` in seat `i`. A long beginning that only the conversation at work in the other seat has is copied from there.
    pub fn begin(&mut self, i: usize, ids: &[u32], owner: u64) -> usize {
        if self.seats.get(1 - i).is_some_and(|s| s.busy) && self.lot.room > 0 {
            let there = self.saves(1 - i, ids, owner);
            let here = self.saves(i, ids, owner).max(self.m.saves(&self.lot, ids, owner, &self.df).1);
            if there >= here + 2 * prompt_chunk() {
                self.sit(1 - i);
                self.m.lend(&mut self.lot, &mut self.df);
            }
        }
        self.sit(i);
        self.m.turn_to(&mut self.lot, ids, owner, &mut self.df)
    }

    /// The prompt in seat `i` has no text that could be kept (images).
    pub fn begin_bare(&mut self, i: usize) {
        self.sit(i);
        self.m.leave(&mut self.lot, &mut self.df);
    }

    /// The prompt in seat `i` is read.
    pub fn reply(&mut self, i: usize) { self.seats[i].decoding = true; }

    /// The tokens that the prompt in seat `i` reads before the other seat's reply has a turn (`Room::pause`), of `left`: all of them where
    /// no reply waits. Whole chunks, so that a prompt is read in the same ones either way.
    pub fn piece(&self, i: usize, left: usize) -> usize {
        let n = PIECE.next_multiple_of(prompt_chunk());
        if self.both(i) && left >= n + n / 4 { n } else { left }
    }

    /// Whether the other seat's reply is being written too.
    fn both(&self, i: usize) -> bool { self.seats.len() == 2 && self.seats[1 - i].decoding }

    /// One step for the token of seat `i` and that of the other.
    fn step_both(&mut self, i: usize, mine: u32, other: u32) -> [Vec<f32>; 2] {
        for s in [1 - i, i] {
            self.sit(s);
            if self.m.feats() >= FEATS { self.m.feed_drafter(&mut self.df); }
        }
        self.m.step_both(mine, other)
    }
}

pub(super) struct Room<'a> { floor: Mutex<Floor<'a>>, turn: Condvar }

impl<'a> Room<'a> {
    /// `seats`: one, or two after `MuseModel::open_second`. `cache_ram`: bytes for the conversations that wait.
    pub fn new(m: MuseModel<'a>, df: Option<MuseDFlash<'a>>, projector: Option<VisionProjector>, seats: usize, cache_ram: usize) -> Self {
        let aside = df.as_ref().map(MuseDFlash::blank);
        let seats = (0..seats).map(|_| Seat::default()).collect();
        Room { floor: Mutex::new(Floor { m, df, projector, lot: Lot::new(cache_ram), aside, seats, now: 0, queue: VecDeque::new(), tick: 0 }), turn: Condvar::new() }
    }

    pub fn lock(&self) -> MutexGuard<'_, Floor<'a>> { self.floor.lock().unwrap() }

    /// Between two pieces of the prompt in seat `i`: the other seat's reply goes on for a while.
    pub fn pause<'r>(&'r self, mut f: MutexGuard<'r, Floor<'a>>, i: usize) -> MutexGuard<'r, Floor<'a>> {
        let end = Instant::now() + PAUSE;
        while f.both(i) {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() { break; }
            f = self.turn.wait_timeout(f, left).unwrap().0;
        }
        f.sit(i);
        f
    }

    /// A seat for the prompt `ids`, once one is free and the requests before this one have theirs. An error when the client leaves.
    /// The guard goes before the chair, whose end takes the lock.
    pub fn take_seat(&self, ids: &[u32], owner: u64) -> Result<(Chair<'_, 'a>, MutexGuard<'_, Floor<'a>>)> {
        let mut f = self.lock();
        f.tick += 1;
        let me = f.tick;
        f.queue.push_back(me);
        loop {
            if let Err(e) = crate::serve::check_prefill() {
                f.queue.retain(|&x| x != me);
                self.turn.notify_all();
                return Err(e);
            }
            if f.queue.front() == Some(&me) && let Some(i) = f.pick(ids, owner) {
                f.queue.pop_front();
                f.seats[i].busy = true;
                self.turn.notify_all();
                let block = f.df.as_ref().map(|d| d.block_size);
                return Ok((Chair { room: self, i, block }, f));
            }
            f = self.turn.wait_timeout(f, Duration::from_millis(250)).unwrap().0;
        }
    }
}

/// A request's hold on its seat, which is free again when this goes.
pub(super) struct Chair<'r, 'a> { room: &'r Room<'a>, pub i: usize, block: Option<usize> }

impl Feed for Chair<'_, '_> {
    fn block(&self) -> Option<usize> { self.block }

    fn start(&mut self, drafts: bool) {
        let mut f = self.room.lock();
        f.sit(self.i);
        start(&mut f.m, drafts);
    }

    fn feed(&mut self, next: u32, k: usize, eos: &[u32]) -> Fed {
        let i = self.i;
        let mut f = self.room.lock();
        if !f.both(i) {
            f.sit(i);
            let f = &mut *f;
            return feed(&mut f.m, f.df.as_mut(), next, k, eos);
        }
        // Two replies go on without drafts.
        if let Some(other) = f.seats[1 - i].offer.take() {
            let [mine, theirs] = f.step_both(i, next, other);
            f.seats[1 - i].answer = Some(theirs);
            self.room.turn.notify_all();
            return (0, vec![], mine);
        }
        f.seats[i].offer = Some(next);
        let end = Instant::now() + GATHER;
        loop {
            if let Some(a) = f.seats[i].answer.take() { return (0, vec![], a); }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() || !f.both(i) {
                f.seats[i].offer = None;
                f.sit(i);
                return (0, vec![], f.m.step(next));
            }
            f = self.room.turn.wait_timeout(f, left).unwrap().0;
        }
    }
}

impl Drop for Chair<'_, '_> {
    fn drop(&mut self) {
        // After a panic in the model the process ends.
        let Ok(mut f) = self.room.floor.lock() else { return };
        f.tick += 1;
        let used = f.tick;
        let s = &mut f.seats[self.i];
        (s.busy, s.decoding, s.offer, s.answer, s.used) = (false, false, None, None, used);
        self.room.turn.notify_all();
    }
}
