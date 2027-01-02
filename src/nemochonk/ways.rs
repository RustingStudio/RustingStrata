//! Which way the experts that are not in VRAM reach the card in a prompt chunk, where all of them lie in host memory the
//! card copies from (`--arena`). Ahead: the prompt borrows the expert cache and every layer's off-card experts are
//! copied two layers before their use, whatever the router picks (`Lend`); the copies overlap the compute, and a chunk
//! of 50 tokens costs what one of 1000 does. After the routing: a layer copies only the experts its router picked, never
//! more bytes than ahead, but the compute waits for them. The choice comes before the routing, so it rests on what the
//! chunks before it measured (`Ways`): the way with the shorter expected time runs.

/// What the chunks so far measured. The times of both ways are computed from the same few numbers and corrected by what
/// each really took; the correction of the way that does not run fades, so it gets another chance.
#[derive(Clone, Debug)]
pub(super) struct Ways {
    /// Bytes a second of the copies, the most seen; 0 before the first chunk, which goes ahead and measures it.
    rate: f64,
    /// A chunk of n tokens uses 1 - exp(-`need` sqrt(n)) of the experts off the card.
    need: f64,
    /// Of the experts it misses, `cpu` / sqrt(n) run on the CPU (the ones few tokens use).
    cpu: f64,
    /// The time taken over the time computed, after the routing and ahead of it.
    after: f64,
    ahead: f64,
    /// Seconds to borrow the expert cache and to give it back, and the bytes a chunk copied with it.
    loan: f64,
    sweep: f64,
    /// CPU seconds for one token through a byte of expert weights.
    host: f64,
}

/// A chunk as it ran.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Ran {
    /// Tokens, and seconds.
    pub nt: usize,
    pub secs: f64,
    /// The prompt had its loan before the chunk was planned.
    pub lent: bool,
    /// What the way after the routing misses, whichever ran: the experts off the card without the loan this chunk took (of a
    /// chunk that had one: with it), those of them the router picked, and those of these that run on the CPU.
    pub off: usize,
    pub missed: usize,
    pub on_cpu: usize,
    /// Bytes copied to the card.
    pub copied: usize,
    /// The CPU's seconds, and its bytes of weights times tokens.
    pub host_secs: f64,
    pub host_bytes: f64,
}

/// The way of a chunk and the seconds either is expected to take (0: not known yet).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Plan { pub routed: bool, pub after: f64, pub ahead: f64 }

/// The seconds of a chunk of `nt` tokens beside its copies, on an RX 9070 XT; `Ways::after` corrects it.
fn compute(nt: usize) -> f64 { 0.13 + 0.3e-3 * nt as f64 }

/// The weight of a new measurement: one outlier does not turn the choice, a few alike do. And how far the correction of
/// the other way fades a chunk.
const NEW: f64 = 0.3;
const FADE: f64 = 0.15;

fn towards(x: &mut f64, to: f64, by: f64) { *x += by * (to - *x); }

impl Default for Ways {
    fn default() -> Self { Ways { rate: 0.0, need: 0.045, cpu: 5.0, after: 1.0, ahead: 1.0, loan: 0.0, sweep: 0.0, host: 1.0 / 50e9 } }
}

impl Ways {
    /// The way for a chunk of `nt` tokens with `off` bytes of experts off the card; `lent`: the prompt has the loan already.
    pub fn plan(&self, nt: usize, off: usize, lent: bool) -> Plan {
        if self.rate == 0.0 { return Plan::default(); }
        let n = (nt as f64).sqrt();
        // A loan's first chunk may have copied experts that stayed: what is left is what goes ahead.
        let ahead = self.ahead * (if lent { off as f64 } else { self.sweep } / self.rate).max(compute(nt)) + if lent { 0.0 } else { self.loan };
        let cpu = if lent { 0.0 } else { (self.cpu / n).min(0.75) };
        let after = self.after * (compute(nt) + (1.0 - (-self.need * n).exp()) * (1.0 - cpu) * off as f64 / self.rate);
        Plan { routed: after < ahead, after, ahead }
    }

    /// What the router picked counts alike whichever way ran.
    fn learn_picks(&mut self, r: &Ran) {
        if r.off == 0 { return; }
        let n = (r.nt as f64).sqrt();
        let mut share = 1.0 - (-self.need * n).exp();
        towards(&mut share, r.missed as f64 / r.off as f64, 0.5);
        self.need = -(1.0 - share.min(0.99)).ln() / n;
        if !r.lent && r.missed > 0 { towards(&mut self.cpu, r.on_cpu as f64 / r.missed as f64 * n, NEW); }
    }

    /// A chunk whose copies went ahead.
    pub fn ran_ahead(&mut self, r: &Ran) {
        self.learn_picks(r);
        let (secs, first) = (r.secs.max(1e-6), self.rate == 0.0);
        self.rate = self.rate.max(r.copied as f64 / secs);
        self.sweep = r.copied as f64;
        if self.rate > 0.0 {
            let ratio = secs / (self.sweep / self.rate).max(compute(r.nt));
            towards(&mut self.ahead, ratio, if first { 1.0 } else { NEW });
        }
        towards(&mut self.after, 1.0, FADE);
    }

    /// A chunk whose copies followed the routing.
    pub fn ran_after(&mut self, r: &Ran) {
        self.learn_picks(r);
        // Within bounds, so that a pause of the machine does not keep the CPU out for many chunks.
        if r.host_bytes > 0.0 { towards(&mut self.host, (r.host_secs / r.host_bytes).clamp(1e-13, 1e-9), NEW); }
        if self.rate == 0.0 { return; }
        self.rate = self.rate.max(r.copied as f64 / r.secs.max(1e-6));
        towards(&mut self.after, r.secs / (compute(r.nt) + r.copied as f64 / self.rate), NEW);
        towards(&mut self.ahead, 1.0, FADE);
    }

    /// A loan ended that took `secs` to plan and to give back.
    pub fn loan_took(&mut self, secs: f64) { if self.loan == 0.0 { self.loan = secs } else { towards(&mut self.loan, secs, NEW) } }

    /// How many of a layer's missed experts (their tokens, ascending) the CPU runs while the card copies the others: as
    /// many as it is through with before the copies end, and none with more than `most` tokens. `bytes`: an expert's.
    pub fn on_cpu(&self, uses: &[usize], bytes: usize, most: usize) -> usize {
        let copy = bytes as f64 / if self.rate > 0.0 { self.rate } else { 25e9 };
        let mut cpu = 0.0;
        for (i, &u) in uses.iter().enumerate() {
            cpu += self.host * (u * bytes) as f64;
            if u > most || cpu > copy * (uses.len() - i - 1) as f64 { return i; }
        }
        uses.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EXPERT: usize = 3_340_000;
    const OFF: usize = 12_000;
    /// A chunk after the routing on a card that copies `rate` bytes a second and takes `slow` times the computed time, of a
    /// text that uses `share` of the experts off the card.
    fn after(nt: usize, share: f64, rate: f64, slow: f64) -> Ran {
        let missed = (share * OFF as f64) as usize;
        let on_cpu = (missed as f64 * (5.0 / (nt as f64).sqrt()).min(0.75)) as usize;
        let copied = (missed - on_cpu) * EXPERT;
        Ran { nt, secs: slow * (compute(nt) + copied as f64 / rate), off: OFF, missed, on_cpu, copied, ..Default::default() }
    }
    fn ahead(nt: usize, share: f64, rate: f64) -> Ran {
        Ran { secs: (OFF * EXPERT) as f64 / rate, copied: OFF * EXPERT, ..after(nt, share, rate, 1.0) }
    }
    fn warm() -> Ways {
        let mut w = Ways::default();
        w.ran_ahead(&ahead(512, 0.6, 25e9));
        w.loan_took(0.15);
        w
    }
    fn routed(w: &Ways, nt: usize) -> bool { w.plan(nt, OFF * EXPERT, false).routed }

    #[test]
    fn first_chunk_goes_ahead_then_short_ones_follow_the_routing() {
        assert!(!routed(&Ways::default(), 50), "nothing is measured yet");
        let w = warm();
        for nt in [50, 100, 200, 500, 1000] { assert!(routed(&w, nt), "{nt}"); }
        assert!(w.plan(100, OFF * EXPERT, true).routed, "the short end of a long prompt");
        for nt in [4096, 8192] { assert!(!routed(&w, nt) && !w.plan(nt, OFF * EXPERT, true).routed, "{nt}"); }
    }

    /// A loan whose first chunk copied more than the later ones have to: the choice is the same as if it had copied as much as they do.
    #[test]
    fn experts_that_stayed_count_for_neither_way() {
        let w = warm();
        let left = Ways { sweep: 0.5 * w.sweep, ..w.clone() };
        for nt in [100, 1000, 2000, 4096] { assert_eq!(w.plan(nt, OFF * EXPERT / 2, true), left.plan(nt, OFF * EXPERT / 2, true), "{nt}"); }
    }

    /// The way after the routing takes three times the computed time: the choice turns after a few chunks, not after one,
    /// and once chunks went ahead it is tried again.
    #[test]
    fn a_slow_way_is_left_and_tried_again() {
        let mut w = warm();
        w.ran_after(&after(500, 0.6, 25e9, 3.0));
        assert!(routed(&w, 500), "one outlier");
        let mut slow = 1;
        while routed(&w, 500) { w.ran_after(&after(500, 0.6, 25e9, 3.0)); slow += 1; }
        assert!(slow <= 5, "left after {slow} slow chunks");
        let mut n = 0;
        while !routed(&w, 500) { w.ran_ahead(&ahead(500, 0.6, 25e9)); n += 1; assert!(n < 20, "never tried again"); }
        assert!(n >= 1);
    }

    /// The way ahead ran, and the text used fewer experts than expected: by the real counts the other would have been
    /// faster, and its estimate falls at once although it did not run.
    #[test]
    fn picks_are_learned_on_either_way() {
        let mut w = warm();
        for _ in 0..4 { w.ran_ahead(&ahead(2500, 0.99, 25e9)); }
        assert!(!routed(&w, 2500));
        let (was, few) = (w.plan(2500, OFF * EXPERT, false).after, ahead(2500, 0.3, 25e9));
        w.ran_ahead(&few);
        assert!(w.plan(2500, OFF * EXPERT, false).after < 0.9 * was);
        w.ran_ahead(&few);
        assert!(routed(&w, 2500), "{w:?}");
    }

    #[test]
    fn follows_a_change_of_topic_and_a_cold_start() {
        let near = |w: &Ways, r: Ran| (w.plan(r.nt, OFF * EXPERT, false).after / r.secs - 1.0).abs();
        let mut w = warm();
        for _ in 0..6 { w.ran_after(&after(200, 0.3, 25e9, 1.0)); }
        assert!(near(&w, after(200, 0.3, 25e9, 1.0)) < 0.1);
        let new = after(200, 0.65, 25e9, 1.0);
        assert!(near(&w, new) > 0.2);
        for _ in 0..3 { w.ran_after(&new); }
        assert!(near(&w, new) < 0.1, "{w:?}");
        // The first chunk took five times as long as its copies need.
        let mut w = Ways::default();
        w.ran_ahead(&ahead(512, 0.6, 5e9));
        for _ in 0..8 { w.ran_after(&after(500, 0.6, 25e9, 1.0)); }
        assert!(near(&w, after(500, 0.6, 25e9, 1.0)) < 0.15, "{w:?}");
    }

    #[test]
    fn the_cpu_takes_what_it_ends_with_the_copies() {
        let w = warm();
        // One token of an expert on the CPU takes half as long as its copy.
        let ones = [1; 30];
        assert_eq!(w.on_cpu(&ones, EXPERT, 24), 19);
        assert_eq!(w.on_cpu(&ones, EXPERT, 0), 0, "none asked for");
        assert_eq!(w.on_cpu(&[1, 1, 2, 30, 30, 30, 30, 30], EXPERT, 24), 3);
        assert_eq!(w.on_cpu(&[], EXPERT, 24), 0);
        // One chunk whose CPU part stood still for a minute: a few as usual later it has its share again.
        let mut w = warm();
        let ran = |secs: f64| Ran { host_secs: secs, host_bytes: 2e9, ..after(200, 0.6, 25e9, 1.0) };
        for _ in 0..10 { w.ran_after(&ran(0.04)); }
        let usual = w.on_cpu(&ones, EXPERT, 24);
        w.ran_after(&ran(60.0));
        assert!(w.on_cpu(&ones, EXPERT, 24) < usual);
        for _ in 0..12 { w.ran_after(&ran(0.04)); }
        assert!(usual > 10 && w.on_cpu(&ones, EXPERT, 24) + 2 >= usual, "{usual}, {w:?}");
    }
}
