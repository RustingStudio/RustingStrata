//! Conversations of `serve` beside the one the model holds: their K/V rows wait in host memory (`--cache-ram`) and go back to where
//! the model keeps them. A conversation goes on from any point whose rows are all there: the global layers have every row, the
//! sliding-window ones only the last few thousand, so the rows a later turn needs are copied before they are given up (`Mark`).
use super::MuseModel;
use crate::deepseek::mat::dev;
use crate::muse_glimmer::dflash::{DfState, MuseDFlash};
use std::sync::Arc;

/// The next turn may leave the last one a few tokens before the end of its prompt, where the reply's header begins.
const SLACK: usize = 64;
/// A beginning of a prompt worth a mark of its own (the tests' model is slow on the CPU), and the marks a conversation keeps.
const LONG: usize = if cfg!(test) { 512 } else { 2048 };
const MARKS: usize = 3;
/// A shorter conversation is read again sooner than it is copied.
const LOT_MIN: usize = 512;
/// RAM that stays available beside the parked conversations.
const SPARE: u64 = 2 << 30;

/// K/V rows of a layer from position `at` on, as the model stores them (floats on the CPU).
struct Rows { at: usize, k: Vec<u8>, v: Vec<u8> }

impl Rows {
    fn bytes(&self) -> usize { self.k.len() + self.v.len() }
}

/// The sliding-window layers' rows for a conversation that goes on at `n` or a little before, by layer (the others empty).
#[derive(Clone)]
pub(super) struct Mark { n: usize, rows: Arc<Vec<Rows>> }

/// What stays of `marks` for a conversation whose first `n` tokens stay, in order.
fn cut_marks(marks: &mut Vec<Mark>, n: usize, window: usize, swa: usize) {
    marks.retain_mut(|m| { m.n = m.n.min(n); enough(m.rows[swa].at, window, m.n) });
    marks.sort_by_key(|m| m.n);
    marks.dedup_by_key(|m| m.n);
}

fn bytes_of(v: &[f32]) -> Vec<u8> {
    // SAFETY: the bytes of initialized floats.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), size_of_val(v)) }.to_vec()
}

fn floats(b: &[u8]) -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_ne_bytes(c.try_into().unwrap())).collect() }

/// The first position whose row the sliding-window layers have, as far as going on at `n` needs to know.
fn enough(at: usize, window: usize, n: usize) -> bool { at == 0 || n >= at + window }

/// Where a conversation whose window rows begin at `at` goes on for a prompt with which it shares `lcp` tokens, and by which mark (none: its
/// own rows do).
fn goes_on(at: usize, window: usize, marks: &[Mark], swa: usize, lcp: usize) -> (usize, Option<usize>) {
    if lcp > 0 && enough(at, window, lcp) { return (lcp, None); }
    marks.iter().enumerate().map(|(i, m)| (m.n.min(lcp), i)).filter(|&(n, i)| n > 0 && enough(marks[i].rows[swa].at, window, n)).max().map_or((0, None), |(n, i)| (n, Some(i)))
}

fn shared(a: &[u32], b: &[u32]) -> usize { a.iter().zip(b).take_while(|(a, b)| a == b).count() }

/// A conversation in host memory.
pub(super) struct Session { toks: Vec<u32>, end: usize, owner: u64, at: usize, rows: Vec<Rows>, marks: Vec<Mark>, df: Option<DfState> }

impl Session {
    fn bytes(&self) -> usize {
        self.rows.iter().chain(self.marks.iter().flat_map(|m| m.rows.iter())).map(Rows::bytes).sum::<usize>() + self.df.as_ref().map_or(0, DfState::bytes)
    }
}

/// What `serve` keeps of earlier conversations, the one unused the longest first, in at most `room` bytes.
pub struct Lot { parked: Vec<Session>, pub room: usize }

impl Lot {
    pub fn new(room: usize) -> Self { Self { parked: vec![], room } }


    fn push(&mut self, s: Session) {
        self.parked.push(s);
        while !self.parked.is_empty() && (self.parked.iter().map(Session::bytes).sum::<usize>() > self.room || crate::memory::available_ram().is_some_and(|r| r < SPARE)) { self.parked.remove(0); }
    }
    /// Where the parked conversation that has the most of `ids` for `owner` goes on, and its index. `window`, `swa`: as for `goes_on`.
    fn best(&self, ids: &[u32], owner: u64, window: usize, swa: usize) -> Option<((usize, Option<usize>), usize)> {
        self.parked.iter().enumerate().filter(|x| x.1.owner == owner).map(|(i, s)| {
            (goes_on(s.at, window, &s.marks, swa, shared(&s.toks, ids).min(s.df.as_ref().map_or(usize::MAX, |d| d.rows()))), i)
        }).max_by_key(|x| x.0.0).filter(|x| x.0.0 > 0)
    }

    #[cfg(test)]
    pub fn len(&self) -> usize { self.parked.len() }
}

impl MuseModel<'_> {
    /// The first sliding-window layer; any layer without one.
    fn swa_layer(&self) -> usize { self.cfg.swa.iter().position(|&s| s).unwrap_or(0) }

    /// The position of the first row that the sliding-window layers hold.
    fn swa_at(&self) -> usize { self.dev.as_ref().map_or_else(|| self.cfg.swa.iter().zip(&self.cache_base).filter(|x| *x.0).map(|x| *x.1).max().unwrap_or(0), |d| d.swa_base()) }

    /// Rows `from..to` of every layer that `which` takes, the others empty.
    fn rows(&self, from: usize, to: usize, which: impl Fn(usize) -> bool) -> Vec<Rows> {
        let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
        (0..self.cfg.n_layer).map(|il| {
            if !which(il) { return Rows { at: 0, k: vec![], v: vec![] }; }
            let at = if self.cfg.swa[il] { from.max(self.swa_at()) } else { 0 };
            let (k, v) = match &self.dev {
                Some(m) => m.read(&dev::get().unwrap().lock().unwrap(), &self.cfg, il, at, to).expect("Muse Glimmer: read K/V rows"),
                None => {
                    let cut = |c: &[f32]| { let b = self.cache_base[il]; bytes_of(&c[(at - b) * kvw..(to - b) * kvw]) };
                    (cut(&self.k_cache[il]), cut(&self.v_cache[il]))
                }
            };
            Rows { at, k, v }
        }).collect()
    }

    /// Puts `window`'s rows of the sliding-window layers, which start together, into the model, and `all`'s of the others, cut to position `n`.
    fn put_rows(&mut self, window: &[Rows], all: Option<&[Rows]>, n: usize) {
        let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
        if let Some(d) = &mut self.dev { d.set_swa_base(self.cfg.swa.iter().position(|&s| s).map_or(0, |il| window[il].at)); }
        for il in 0..self.cfg.n_layer {
            let r = if self.cfg.swa[il] { &window[il] } else if let Some(a) = all { &a[il] } else { continue };
            match &mut self.dev {
                Some(m) => m.write(&dev::get().unwrap().lock().unwrap(), &self.cfg, il, r.at, n, &r.k, &r.v).expect("Muse Glimmer: write K/V rows"),
                None => {
                    let cut = |b: &[u8]| floats(&b[..4 * (n - r.at) * kvw]);
                    (self.k_cache[il], self.v_cache[il], self.cache_base[il]) = (cut(&r.k), cut(&r.v), r.at);
                }
            }
        }
    }

    /// Keeps the rows with which the conversation can go on at `n` or a little before, unless it has them or they are gone.
    pub(super) fn mark(&mut self, n: usize) {
        let from = n.saturating_sub(self.cfg.window + SLACK);
        if n == 0 || self.marks.iter().any(|m| m.n == n) || !self.cfg.swa.contains(&true) || !enough(self.swa_at(), self.cfg.window, n) { return; }
        let rows = self.rows(from, n, |il| self.cfg.swa[il]);
        self.marks.push(Mark { n, rows: Arc::new(rows) });
        // The first one may be a beginning that others share.
        if self.marks.len() > MARKS { self.marks.remove(1); }
    }

    /// Before the sliding-window layers give rows up: those at the end of the prompt are kept.
    pub(super) fn mark_end(&mut self) { if self.keeps && self.end > 0 { self.mark(self.end); } }

    /// The conversation's first `n` tokens stay, by `mark` where its own rows do not reach back.
    fn back_to(&mut self, n: usize, mark: Option<usize>) {
        if let Some(i) = mark {
            let rows = self.marks[i].rows.clone();
            self.put_rows(&rows, None, n);
            self.cut_global(n);
            self.toks.truncate(n);
            self.pending_feats.clear();
        } else {
            let kept = self.rewind(n);
            debug_assert!(kept, "the window rows before {n} are gone");
        }
        let swa = self.swa_layer();
        cut_marks(&mut self.marks, n, self.cfg.window, swa);
    }

    fn cut_global(&mut self, n: usize) {
        let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
        for il in (0..self.cfg.n_layer).filter(|&il| !self.cfg.swa[il]) {
            self.k_cache[il].truncate(n * kvw);
            self.v_cache[il].truncate(n * kvw);
        }
    }

    /// Where this conversation goes on for the prompt `ids` of `owner`: as `goes_on`.
    fn held(&self, ids: &[u32], owner: u64, df: &Option<MuseDFlash>) -> (usize, Option<usize>) {
        if !self.keeps || self.owner != owner { return (0, None); }
        // The drafter lacks the rows of a reply that was written without it.
        let rows = df.as_ref().map_or(usize::MAX, |d| d.rows() + self.pending_feats.len());
        goes_on(self.swa_at(), self.cfg.window, &self.marks, self.swa_layer(), shared(&self.toks, &ids[..ids.len().saturating_sub(1)]).min(rows))
    }

    /// How many tokens of `ids` this conversation saves `owner`, and how many a parked one does.
    pub fn saves(&self, lot: &Lot, ids: &[u32], owner: u64, df: &Option<MuseDFlash>) -> (usize, usize) {
        let parked = lot.best(&ids[..ids.len().saturating_sub(1)], owner, self.cfg.window, self.swa_layer());
        (self.held(ids, owner, df).0, parked.map_or(0, |x| x.0.0))
    }

    /// The features not seen yet go to the drafter.
    pub fn feed_drafter(&mut self, df: &mut Option<MuseDFlash>) {
        let feats = self.take_pending_feats();
        if let Some(d) = df { d.commit_ctx(&feats); }
    }

    /// A copy of this conversation waits in `lot`, for another one with the same beginning.
    pub fn lend(&mut self, lot: &mut Lot, df: &mut Option<MuseDFlash>) {
        self.feed_drafter(df);
        let s = self.park(df);
        lot.push(s);
    }

    fn park(&self, df: &Option<MuseDFlash>) -> Session {
        let n = self.toks.len();
        let rows = self.rows(0, n, |_| true);
        Session { toks: self.toks.clone(), end: self.end, owner: self.owner, at: self.swa_at(), rows, marks: self.marks.clone(), df: df.as_ref().map(|d| d.state()) }
    }

    /// The first `n` tokens of `s` in place of the conversation the model holds.
    fn resume(&mut self, s: &Session, n: usize, mark: Option<usize>, df: &mut Option<MuseDFlash>) {
        self.reset();
        self.put_rows(mark.map_or(&s.rows[..], |i| &s.marks[i].rows[..]), Some(&s.rows), n);
        self.toks.extend_from_slice(&s.toks[..n]);
        self.marks.clone_from(&s.marks);
        let swa = self.swa_layer();
        cut_marks(&mut self.marks, n, self.cfg.window, swa);
        if let (Some(d), Some(at)) = (df, &s.df) { d.set_state(at, n); }
    }

    /// Makes the conversation that has the most of the prompt `ids` of `owner` the model's, and returns how many tokens of it that keeps, at
    /// least one less than the prompt has. The one before it waits in `lot`. Without room there, as with `--cache-ram 0`, only the
    /// conversation the model holds can go on.
    pub fn turn_to(&mut self, lot: &mut Lot, ids: &[u32], owner: u64, df: &mut Option<MuseDFlash>) -> usize {
        if !std::mem::replace(&mut self.keeps, true) {
            self.reset();
            if let Some(d) = df { d.reset(); }
        }
        self.feed_drafter(df);
        self.mute = false;
        let held = self.held(ids, owner, df);
        let best = lot.best(&ids[..ids.len().saturating_sub(1)], owner, self.cfg.window, self.swa_layer()).filter(|x| x.0.0 > held.0);
        // A turn of the same conversation goes on near the end of its last prompt, or repeats it.
        let same = |n: usize, end: usize| n + SLACK >= end;
        let keep = match best {
            None if held.0 > 0 && (same(held.0, self.end) || lot.room == 0 || self.toks.len() < LOT_MIN) => {
                self.back_to(held.0, held.1);
                if let Some(d) = df { d.cut(held.0); }
                held.0
            }
            None => {
                let park = lot.room > 0 && self.toks.len() >= LOT_MIN;
                let s = if park { Some(self.park(df)) } else { None };
                match &s { Some(s) if held.0 > 0 => self.resume(s, held.0, held.1, df), _ => { self.reset(); if let Some(d) = df { d.reset(); } } }
                if let Some(s) = s { lot.push(s); }
                held.0
            }
            Some(((n, mark), i)) => {
                let s = lot.parked.remove(i);
                let old = if self.toks.len() >= LOT_MIN { Some(self.park(df)) } else { None };
                self.resume(&s, n, mark, df);
                if !same(n, s.end) { lot.push(s); }
                if let Some(old) = old { lot.push(old); }
                n
            }
        };
        (self.owner, self.end) = (owner, 0);
        keep
    }

    /// The model's conversation waits in `lot`, and the model is empty: what comes cannot be kept (images).
    pub fn leave(&mut self, lot: &mut Lot, df: &mut Option<MuseDFlash>) {
        self.feed_drafter(df);
        if lot.room > 0 && self.keeps && self.toks.len() >= LOT_MIN { let s = self.park(df); lot.push(s); }
        self.reset();
        self.keeps = false;
        if let Some(d) = df { d.reset(); }
    }

    /// The position of the mark to make while a prompt of `n` tokens is read past the first `keep`: before `start`, where a long beginning ends
    /// that other conversations may share, and between two chunks.
    pub fn mark_at(&self, keep: usize, start: Option<usize>, n: usize) -> Option<usize> {
        let chunk = super::prompt_chunk();
        start.filter(|&s| s >= keep + LONG && s < n).map(|s| keep + (s - keep) / chunk * chunk)
    }

    /// The prompt is read: the next turn goes on from here, whatever the client sends back of the reply.
    pub fn prompt_read(&mut self) { self.end = self.toks.len(); }
}
