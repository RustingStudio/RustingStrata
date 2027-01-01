//! Two conversations in one model. Each has a seat: its tokens, recurrent states, attention rows, images and the MTP head's place.
//! The model works on the seat in its own fields, `swap_seats` exchanges them with the other's, and `step_both` feeds one token
//! of each in one pass over the weights. The weights, the expert cache and the work buffers are shared.

use super::*;
use crate::deepseek::mat::dev::{self, NemoGdp};
use std::sync::atomic::Ordering::Relaxed;

pub(super) struct Seat {
    toks: Vec<u32>,
    rec: Vec<Rec>,
    pub(super) kv: Vec<Kv>,
    pub(super) gdev: Vec<Option<NemoGdp>>,
    on_device: bool,
    /// Its rows on the card have keys of their own (`card_key`).
    pub(super) id: usize,
    seq: usize,
    kv_card: bool,
    card_rows: usize,
    prompt_end: usize,
    prompt_total: usize,
    chunk_found: (usize, usize),
    pub(super) embd_images: std::collections::BTreeMap<u32, std::sync::Arc<Vec<Vec<f32>>>>,
    rows: Vec<super::super::dev::Row>,
    at_row: usize,
    near: (usize, usize),
    near_rows: Vec<Vec<f32>>,
    head: mtp::HeadSeat,
}

impl NemoModel<'_> {
    /// A second conversation beside the one the model holds, empty until `swap_seats` and a prompt. Attention then always runs over
    /// the card's growing caches, which each conversation has for itself; the small decode caches exist once. False where the card
    /// does not choose the experts itself or its indexer attention does not take the model: two conversations then take turns.
    pub fn open_second(&mut self) -> bool {
        if self.other.is_some() { return true; }
        if !fast() || self.route_off || !self.card_decode() { return false; }
        self.flush_route();
        self.lend_end();
        self.kv_to_host();
        // The layers' work space holds one token without an MTP head.
        if self.mtp.is_none() {
            self.rec_to_host();
            self.gdev.clear();
            self.ndev = None;
        }
        let mut rec = self.rec.clone();
        for r in &mut rec { r.conv.fill(0.0); r.state.fill(0.0); }
        self.other = Some(Box::new(Seat {
            toks: vec![], rec, kv: vec![Kv::default(); self.kv.len()], gdev: vec![], on_device: false, id: MODELS.fetch_add(1, Relaxed), seq: 0, kv_card: false, card_rows: 0,
            prompt_end: 0, prompt_total: 0, chunk_found: (0, 0), embd_images: Default::default(), rows: vec![],
            at_row: 0, near: (0, 0), near_rows: vec![], head: Default::default(),
        }));
        true
    }

    /// The tokens of the other conversation.
    pub fn other_toks(&self) -> &[u32] { self.other.as_ref().map_or(&[], |o| &o.toks) }

    /// The other conversation takes the place of this one, also with a draft not yet accepted or rolled back. Nothing without `open_second`.
    pub fn swap_seats(&mut self) {
        if self.other.is_none() { return; }
        // A step begun ahead of its token is this conversation's.
        self.ahead_end();
        self.rows_down();
        self.swap_places();
    }

    /// What of this conversation lies where the next step of any conversation writes comes to the host: the logits of the last step that
    /// `last_row` may still be asked for, and the rows the MTP head has not run.
    fn rows_down(&mut self) {
        if self.near.1 > 0 {
            let d = dev::get().unwrap().lock().unwrap();
            let nd = self.ndev.as_ref().unwrap();
            self.near_rows = (0..self.near.1).map(|t| nd.head_read(&d, &self.out_w, self.near.0 + t, 1).expect("nemochonk: logits")).collect();
            self.near = (0, 0);
        }
        self.head_rows_down();
    }

    /// `rows_down` of the other conversation, before this one goes on by itself.
    pub(super) fn other_down(&mut self) {
        if !self.other.as_ref().is_some_and(|o| o.near.1 > 0 || o.head.on_card()) { return; }
        self.ahead_end();
        self.swap_places();
        self.rows_down();
        self.swap_places();
    }

    fn swap_places(&mut self) {
        use std::mem::swap;
        debug_assert!(!self.kv_dev && self.ahead.is_none());
        let Some(o) = &mut self.other else { return };
        swap(&mut self.toks, &mut o.toks);
        swap(&mut self.rec, &mut o.rec);
        swap(&mut self.kv, &mut o.kv);
        swap(&mut self.gdev, &mut o.gdev);
        swap(&mut self.on_device, &mut o.on_device);
        swap(&mut self.id, &mut o.id);
        swap(&mut self.seq, &mut o.seq);
        swap(&mut self.kv_card, &mut o.kv_card);
        swap(&mut self.card_rows, &mut o.card_rows);
        swap(&mut self.prompt_end, &mut o.prompt_end);
        swap(&mut self.prompt_total, &mut o.prompt_total);
        swap(&mut self.chunk_found, &mut o.chunk_found);
        swap(&mut self.tok_embd.images, &mut o.embd_images);
        swap(&mut self.rows, &mut o.rows);
        swap(&mut self.at_row, &mut o.at_row);
        swap(&mut self.near, &mut o.near);
        swap(&mut self.near_rows, &mut o.near_rows);
        if let Some(h) = &mut self.mtp { h.swap(&mut o.head); }
    }

    /// Feed `mine` to this conversation and `other` to the other one together. Returns the logits after each, where the card picks those within
    /// `range` of the best as `step_best` does (`last_row` has the rest, for the other one once the seats are swapped). None, with both as they were,
    /// where the card does not take the pair: `step` each then. An error when the card has no room for a row; both are as they were.
    pub fn step_both(&mut self, mine: u32, other: u32, range: Option<f32>) -> Result<Option<[Logits; 2]>> {
        let t0 = std::time::Instant::now();
        if self.other.is_none() || self.toks.is_empty() || self.other.as_ref().is_some_and(|o| o.toks.is_empty()) || !self.card_decode() { return Ok(None); }
        self.ahead_end();
        self.lend_end();
        // All that can be refused comes before either conversation changes. Both have taken their last logits.
        let mut ready = [Ok(false), Ok(false)];
        for r in &mut ready {
            (self.near, self.near_rows, self.at_row) = ((0, 0), vec![], 0);
            self.head_make_room();
            *r = self.seat_ready();
            self.swap_places();
        }
        let [first, second] = ready;
        if !(first? && second? && self.can_route(2)) { return Ok(None); }
        self.best_range = range;
        let logits = self.forward_both([mine, other], t0);
        let (range, bests) = (self.best_range.take(), std::mem::take(&mut self.bests));
        let Some(logits) = logits else { return Ok(None) };
        let (mut rows, mut bests) = (logits.chunks_exact(self.out_w.rows), bests.into_iter());
        let out = [0, 1].map(|t| {
            self.head_take_rows();
            let l = match bests.next() {
                Some(b) => { self.near = (t, 1); self.near_or_row(0, b, range.unwrap()) }
                None => Logits::Row(rows.next().expect("nemochonk: logits of both").to_vec()),
            };
            self.swap_places();
            l
        });
        Ok(Some(out))
    }

    /// The states and memory for the next row of this seat are on the card. False where its recurrent layers do not run there.
    fn seat_ready(&mut self) -> Result<bool> {
        self.open_gdev();
        if self.gdev.is_empty() || self.ndev.is_none() { return Ok(false); }
        self.ensure_positions(self.toks.len() + 1, 1)?;
        self.chunk_found.1 = 0;
        self.rec_to_device();
        Ok(true)
    }

    /// The recurrent layers' states of a second seat, where the first has its own.
    pub(super) fn gdev_beside(&self, d: &dev::Dev) -> Option<Vec<Option<NemoGdp>>> {
        let o = self.other.as_ref().filter(|o| !o.gdev.is_empty())?;
        o.gdev.iter().map(|g| match g { Some(g) => d.nemo_gdp_beside(g).map(Some), None => Some(None) }).collect()
    }

    /// The keys of the other seat's rows on the card.
    pub(super) fn other_keys(&mut self) -> Vec<usize> {
        if self.other.is_none() { return vec![]; }
        self.swap_places();
        let keys = self.card_keys();
        self.swap_places();
        keys
    }
}

impl Seat {
    /// The position of its next token.
    pub(super) fn next(&self) -> usize { self.toks.len() }
    /// `tok` was fed: its row is in the card's caches, `row` is the MTP head's input.
    pub(super) fn fed(&mut self, tok: u32, row: Vec<super::super::dev::Row>) {
        self.toks.push(tok);
        (self.kv_card, self.card_rows, self.rows) = (true, self.toks.len(), row);
    }
}
