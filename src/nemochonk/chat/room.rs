//! The model of `rustingstrata serve`, shared by the threads of the requests it answers: one seat for each conversation that may run at
//! once (`--parallel`, at most two; `NemoModel::open_second`). A thread holds the lock while the model works for it, and renders, samples
//! and writes without it. While two replies are being written, the thread that brings the second token feeds both in one step.

use super::*;
use std::collections::VecDeque;
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// How long a reply's token waits for the other reply's to share its step.
const GATHER: Duration = Duration::from_millis(2);
/// While a reply is being written, a prompt is read in pieces of this many tokens, and the reply goes on for `PAUSE` between them. On an
/// RX 9070 XT a prompt of 10,000 tokens then stops the reply for 3 s at a time instead of 7.5 s, and takes 2.5 s longer; 2048 tokens
/// and half a second: 2 s at a time, 4 s longer.
const PIECE: usize = 4096;
const PAUSE: Duration = Duration::from_secs(1);

/// What feeds a reply's tokens to the model (`decode`).
pub(super) trait Feed {
    /// `feed`.
    fn feed(&mut self, next: u32, left: usize, carry: &mut Carry, range: Option<f32>, work: &mut dyn FnMut()) -> Result<Logits>;
    /// The drafts being checked are not part of the reply.
    fn back(&mut self) -> Result<()>;
    /// `NemoModel::last_row`.
    fn last_row(&mut self) -> Vec<f32>;
    /// No token follows: `NemoModel::ahead_end`.
    fn ahead_end(&mut self);
}

impl Feed for NemoModel<'_> {
    fn feed(&mut self, next: u32, left: usize, carry: &mut Carry, range: Option<f32>, work: &mut dyn FnMut()) -> Result<Logits> { super::feed(self, next, left, carry, range, work) }
    fn back(&mut self) -> Result<()> { self.rollback(None).map(|_| ()) }
    fn last_row(&mut self) -> Vec<f32> { NemoModel::last_row(self) }
    fn ahead_end(&mut self) { NemoModel::ahead_end(self) }
}

#[derive(Default)]
struct Seat {
    talk: Talk,
    /// A request has it; its reply has begun.
    busy: bool,
    decoding: bool,
    /// The reply's next token, while it waits for the other's, with the range its sampler reads, and the logits after it once the other thread
    /// has fed both.
    offer: Option<(u32, Option<f32>)>,
    answer: Option<Result<Logits>>,
    /// When it was last left.
    used: u64,
}

pub(super) struct Floor<'a> {
    pub m: NemoModel<'a>,
    pub images: Images,
    lot: Lot,
    seats: Vec<Seat>,
    /// The seat whose conversation is in the model's own fields.
    now: usize,
    /// The requests that wait for a seat, in the order they came.
    queue: VecDeque<u64>,
    tick: u64,
}

impl Floor<'_> {
    fn sit(&mut self, i: usize) {
        if self.now != i { self.m.swap_seats(); self.now = i; }
    }

    /// How many of `ids` seat `i` keeps for `owner`.
    fn kept(&self, i: usize, ids: &[u32], owner: u64) -> usize {
        let s = &self.seats[i].talk;
        if s.owner == owner { goes_on(if i == self.now { &self.m.toks } else { self.m.other_toks() }, &s.ckpts, ids).0 } else { 0 }
    }

    /// The free seat for the prompt `ids`: the one that keeps the most of it, unless a parked conversation or the other seat has more, which then
    /// takes the seat unused the longest.
    fn pick(&self, ids: &[u32], owner: u64) -> Option<usize> {
        let free = || (0..self.seats.len()).filter(|&i| !self.seats[i].busy);
        let most = free().map(|i| (self.kept(i, ids, owner), i)).max()?;
        let other = self.lot.best(ids, owner).map_or(0, |x| x.1).max(self.beside(most.1, ids, owner).map_or(0, |x| x.1));
        if most.0 > 0 && most.0 >= other { Some(most.1) } else { free().min_by_key(|&i| self.seats[i].used) }
    }

    /// The checkpoint of the conversation at work in the seat beside `i` that `ids` starts with, and its tokens.
    fn beside(&self, i: usize, ids: &[u32], owner: u64) -> Option<(usize, usize)> {
        let t = &self.seats.get(1 - i).filter(|s| s.busy && s.talk.owner == owner && self.lot.room > 0)?.talk;
        t.ckpts.best(ids).map(|c| (c, t.ckpts.0[c].0.toks.len())).filter(|x| x.1 >= LOT_MIN)
    }

    /// `Talk::turn_to` in seat `i`. A beginning that only the conversation at work in the other seat has is copied from there.
    pub fn begin(&mut self, i: usize, ids: &[u32], owner: u64) -> (usize, Option<Vec<f32>>) {
        if let Some((c, n)) = self.beside(i, ids, owner) && n > self.kept(i, ids, owner).max(self.lot.best(ids, owner).map_or(0, |x| x.1)) {
            self.sit(1 - i);
            let ckpts = self.seats[1 - i].talk.ckpts.first(c + 1);
            let s = self.m.copy_at(&ckpts.0[c].0);
            self.lot.push(s, ckpts, owner, None);
        }
        self.sit(i);
        self.seats[i].talk.turn_to(&mut self.m, &mut self.lot, ids, owner)
    }

    pub fn ckpts(&mut self, i: usize) -> &mut Ckpts { &mut self.seats[i].talk.ckpts }

    /// The prompt in seat `i` is read.
    pub fn reply(&mut self, i: usize) { self.seats[i].decoding = true; }

    /// The tokens that the prompt in seat `i` reads before the other seat's reply has a turn (`Room::pause`), of `left`: all of them
    /// where no reply waits.
    pub fn piece(&self, i: usize, left: usize) -> usize { if self.both(i) && left >= PIECE + PIECE / 4 { PIECE } else { left } }

    /// Whether the other seat's reply is being written too.
    fn both(&self, i: usize) -> bool { self.seats.len() == 2 && self.seats[1 - i].decoding }

    /// One step for the token of seat `i` and that of the other. Where the card does not take both, or has no room for one, each goes alone.
    fn step_both(&mut self, i: usize, mine: (u32, Option<f32>), other: (u32, Option<f32>)) -> [Result<Logits>; 2] {
        self.sit(i);
        // The wider range serves both samplers.
        let range = mine.1.zip(other.1).map(|(a, b)| a.max(b));
        if let Ok(Some([a, b])) = self.m.step_both(mine.0, other.0, range) { return [Ok(a), Ok(b)]; }
        let a = self.alone(i, mine);
        [a, self.alone(1 - i, other)]
    }

    /// A step of seat `i` while the other waits.
    fn alone(&mut self, i: usize, (tok, range): (u32, Option<f32>)) -> Result<Logits> {
        self.sit(i);
        self.m.step_best(tok, range, false)
    }

    /// Whether another request has a seat.
    fn shared(&self, i: usize) -> bool { self.seats.get(1 - i).is_some_and(|s| s.busy) || !self.queue.is_empty() }
}

pub(super) struct Room<'a> { floor: Mutex<Floor<'a>>, turn: Condvar }

impl<'a> Room<'a> {
    /// `seats`: one, or two after `NemoModel::open_second`.
    pub fn new(m: NemoModel<'a>, images: Images, seats: usize, room: usize) -> Self {
        let floor = Floor { m, images, lot: Lot { parked: vec![], room }, seats: (0..seats).map(|_| Seat::default()).collect(), now: 0, queue: VecDeque::new(), tick: 0 };
        Room { floor: Mutex::new(floor), turn: Condvar::new() }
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
                return Ok((Chair { room: self, i }, f));
            }
            f = self.turn.wait_timeout(f, Duration::from_millis(250)).unwrap().0;
        }
    }
}

/// A request's hold on its seat, which is free again when this goes.
pub(super) struct Chair<'r, 'a> { room: &'r Room<'a>, pub i: usize }

impl Chair<'_, '_> {
    /// The drafts checked and accepted in this seat, and the tokens in it.
    pub fn counts(&self) -> ((usize, usize), usize) {
        let mut f = self.room.lock();
        f.sit(self.i);
        (f.m.drafts(), f.m.toks.len())
    }

    /// The reply ended with a tool call (`Talk::waits`).
    pub fn waits(&self) { self.room.lock().seats[self.i].talk.waits = Some(Instant::now()); }
}

impl Feed for Chair<'_, '_> {
    fn feed(&mut self, next: u32, left: usize, carry: &mut Carry, range: Option<f32>, work: &mut dyn FnMut()) -> Result<Logits> {
        let i = self.i;
        let mut f = self.room.lock();
        if f.shared(i) {
            // A client that reads slowly does not hold up the other request.
            drop(f);
            work();
            f = self.room.lock();
        }
        if !f.both(i) {
            f.sit(i);
            return f.m.feed(next, left, carry, range, work);
        }
        // Two replies go on without drafts.
        if let Some((d, after)) = carry.pop_front() {
            f.sit(i);
            if d == next { f.m.accept(); return Ok(after); }
            carry.clear();
            f.m.draft_failed();
            f.m.rollback(None)?;
        }
        if let Some(other) = f.seats[1 - i].offer.take() {
            let [mine, theirs] = f.step_both(i, (next, range), other);
            f.seats[1 - i].answer = Some(theirs);
            self.room.turn.notify_all();
            return mine;
        }
        f.seats[i].offer = Some((next, range));
        let end = Instant::now() + GATHER;
        loop {
            if let Some(a) = f.seats[i].answer.take() { return a; }
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() || !f.both(i) {
                f.seats[i].offer = None;
                return f.alone(i, (next, range));
            }
            f = self.room.turn.wait_timeout(f, left).unwrap().0;
        }
    }

    fn back(&mut self) -> Result<()> {
        let mut f = self.room.lock();
        f.sit(self.i);
        f.m.back()
    }

    fn last_row(&mut self) -> Vec<f32> {
        let mut f = self.room.lock();
        f.sit(self.i);
        f.m.last_row()
    }

    fn ahead_end(&mut self) {
        let mut f = self.room.lock();
        // Else it ended as the seats changed.
        if f.now == self.i { f.m.ahead_end(); }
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
