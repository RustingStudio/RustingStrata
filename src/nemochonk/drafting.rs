//! How many of the MTP head's guesses a decode step checks, none included, after Basalt's `DraftPolicy` (`spec/draft_policy.hpp`).
//!
//! A checked draft that holds saves a step; one that does not has cost its experts, most of them on the CPU where RAM holds many. The head's own
//! probability of a guess says well which it will be: of guesses it gives at least 0.9 nine in ten hold, of those below 0.7 four in ten. So the
//! drafts are chosen once their chances are known, by what they bring at the going rate of tokens per millisecond: `m` drafts are worth
//! `1 + q1 + q1 q2 + ...` tokens less the tokens the step's time is worth. The same measure says whether another guess on top is worth a run of
//! the head. Whether to ask the head at all is weighed on whole steps: the tokens per millisecond of those that did, over the last hundred or so,
//! against a plain step. Where it does not pay, steps go without for a stretch, twice as long each time, and then try again for a few.
//!
//! What a plain step takes is measured too, in one step now and then where every other has a draft: only against that can drafts be known to pay.
//!
//! Times are measured, or with `by_clock` off taken in fixed proportions: which drafts are checked decides which experts are in VRAM, the CPU rounds
//! otherwise than the card, and a reply with a seed must not depend on the clock.
use super::dev::ROWS;

/// Upper ends of the bins of stated probability, and the share of drafts that held in each on four texts (German chat and prose, code, JSON).
const BINS: [(f32, f64); 7] = [(0.3, 0.16), (0.5, 0.28), (0.7, 0.42), (0.8, 0.55), (0.9, 0.65), (0.97, 0.82), (1.01, 0.95)];
/// Time of a step with 1 to 4 tokens and of a run of the head, a plain step being 1 (RX 9070 XT, a quarter of the experts on the CPU).
const STEP: [f64; ROWS] = [1.0, 1.29, 1.65, 2.05];
const HEAD: f64 = 0.12;
/// What the priors above weigh against drafts seen, and how fast those fade.
const PRIOR: f64 = 12.0;
const FADE: f64 = 0.98;
/// The first stretch of steps without the head, and the longest; the steps that then ask it before it is weighed again.
const STRETCH: (u32, u32) = (16, 256);
const TRY: u32 = 12;
/// How fast the rate of the steps that ask the head forgets.
const SLOW: f64 = 0.98;
/// Steps after which a plain one is measured again, and after which any measured time is out of date.
const PLAIN: u32 = 128;
const OLD: u32 = 512;

fn bin(p: f32) -> usize { BINS.iter().position(|b| p < b.0).unwrap_or(0) }

pub(super) struct Drafting {
    by_clock: bool,
    /// The first step after a prompt also brings the experts back: its time says nothing.
    first: bool,
    /// Per bin the drafts checked and those that held, and the guesses made, all fading.
    held: [(f64, f64); BINS.len()],
    seen: [f64; BINS.len()],
    /// Times in ms (`by_clock`) or in plain steps: of a step by its tokens with how often it was measured and at which step last, of a run of the head.
    step: [(f64, u32, u32); ROWS],
    now: u32,
    head: f64,
    /// Tokens and time of the steps that asked the head, fading, and whether the last step did.
    rate: (f64, f64),
    asked: bool,
    /// Steps to go without the head, the length of the next such stretch, and steps that ask it whatever the rate says.
    pause: u32,
    stretch: u32,
    tries: u32,
}

impl Default for Drafting {
    fn default() -> Self {
        Drafting { by_clock: false, first: true, held: [(0.0, 0.0); BINS.len()], seen: BINS.map(|_| 1.0), step: STEP.map(|t| (t, 0, 0)), now: 0, head: HEAD, rate: (0.0, 0.0), asked: false, pause: 0, stretch: STRETCH.0, tries: 2 * TRY }
    }
}

impl Drafting {
    /// For the reply that begins: whether the clock may decide. What was seen of the drafts stays, times measured do not mix with fixed ones.
    pub fn begin(&mut self, by_clock: bool) {
        self.first = true;
        if by_clock == self.by_clock { return; }
        let Drafting { held, seen, .. } = std::mem::take(self);
        *self = Drafting { by_clock, held, seen, ..Default::default() };
    }

    fn holds(&self, p: f32) -> f64 { let b = bin(p); (PRIOR * BINS[b].1 + self.held[b].1) / (PRIOR + self.held[b].0) }

    /// Tokens a unit of time is worth: what the steps with the head make of it, no less than a plain one.
    fn worth(&self) -> f64 { (if self.rate.1 > 0.0 { self.rate.0 / self.rate.1 } else { 0.0 }).max(1.0 / self.time(1)) }

    /// The time of a step of `n` tokens; one not measured yet in proportion to those that were.
    fn time(&self, n: usize) -> f64 {
        let known = |k: usize| self.step[k - 1].1 > 0 && self.now - self.step[k - 1].2 < OLD;
        if !self.by_clock || known(n) { return self.step[n - 1].0; }
        let near = (1..=ROWS).filter(|&k| known(k)).min_by_key(|&k| k.abs_diff(n));
        STEP[n - 1] * near.map_or(1.0, |k| self.step[k - 1].0 / STEP[k - 1])
    }

    /// What checking the first `m` drafts of chances `ps` is worth, in tokens, against a step without any.
    fn gain(&self, ps: &[f32], m: usize) -> f64 {
        let (mut all, mut sum) = (1.0, 0.0);
        for &p in &ps[..m] { all *= self.holds(p); sum += all; }
        sum - self.worth() * (self.time(1 + m) - self.time(1))
    }

    /// How many of the drafts with chances `ps` to check.
    pub fn check(&self, ps: &[f32]) -> usize {
        (0..=ps.len()).map(|m| (m, self.gain(ps, m))).fold((0, 0.0), |a, b| if b.1 > a.1 { b } else { a }).0
    }

    /// What one more guess after those with chances `ps` can be expected to bring beyond them, less the head's time, by how sure its guesses were lately.
    fn another(&self, ps: &[f32]) -> f64 {
        let all: f64 = self.seen.iter().sum();
        let now = self.gain(ps, self.check(ps));
        let mut with = [ps, &[0.0]].concat();
        let then: f64 = BINS.iter().zip(&self.seen).map(|(b, s)| { with[ps.len()] = b.0 - 0.02; s / all * (self.gain(&with, with.len()) - now).max(0.0) }).sum();
        then - self.worth() * self.head
    }

    /// Whether the head should guess on after guesses with chances `ps`.
    pub fn go_on(&self, ps: &[f32]) -> bool { ps.len() + 1 < ROWS && self.another(ps) > 0.0 }

    /// Whether this step asks the head. Once a step.
    pub fn ask(&mut self) -> bool {
        self.asked = false;
        if self.by_clock && (self.step[0].1 == 0 || self.now - self.step[0].2 >= PLAIN) { return false; }
        if self.pause > 0 { self.pause -= 1; return false; }
        if self.tries > 0 { self.tries -= 1; } else if self.rate.0 * self.time(1) < self.rate.1 {
            (self.pause, self.tries, self.rate) = (self.stretch, TRY, (0.0, 0.0));
            self.stretch = (2 * self.stretch).min(STRETCH.1);
            return false;
        } else { self.stretch = STRETCH.0; }
        self.asked = true;
        true
    }

    /// Whether the next step surely goes without the head: it can begin before its token is known.
    pub fn plain_next(&self) -> bool { self.pause > 0 }

    /// A step's guesses with their chances, of which the first `m` were checked, and the milliseconds of the head and of the step.
    pub fn stepped(&mut self, ps: &[f32], m: usize, head: f64, step: f64) {
        if !ps.is_empty() { for s in &mut self.seen { *s *= FADE; } }
        for &p in ps { self.seen[bin(p)] += 1.0; }
        if std::mem::take(&mut self.first) { return; }
        self.now += 1;
        if self.by_clock {
            // The first time measured gives the unit of all the others.
            if self.step.iter().all(|s| s.1 == 0) { self.head = HEAD * step / STEP[m]; }
            let mean = |old: f64, n: u32, x: f64| if n == 0 { x } else { old + (x - old) * (1.0 / (n + 1) as f64).max(0.1) };
            // A stall, as for an expert from a cold drive, is no step's price.
            let (t, n, at) = self.step[m];
            let n = if self.now - at < OLD { n } else { 0 };
            if n < 4 || step < 3.0 * t { self.step[m] = (mean(t, n, step), n + 1, self.now); }
            if !ps.is_empty() { self.head = mean(self.head, 9, (head / ps.len() as f64).min(4.0 * self.head)); }
        }
        if self.asked { self.rate = (self.rate.0 * SLOW + 1.0, self.rate.1 * SLOW + self.time(1 + m) + ps.len() as f64 * self.head); }
    }

    /// The next draft checked, with chance `p`, held or did not.
    pub fn outcome(&mut self, p: f32, held: bool) {
        let (n, k) = &mut self.held[bin(p)];
        (*n, *k) = (*n * FADE + 1.0, *k * FADE + held as u32 as f64);
        if held { self.rate.0 += 1.0; }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plays steps in which each guess has chance `p` and holds at the rate `q`: the mean drafts checked and the share of steps that asked the head.
    fn play(d: &mut Drafting, p: f32, q: f64, step: [f64; ROWS], head: f64) -> (f64, f64) {
        let (mut rng, mut checked, mut asked) = (7u64, 0, 0);
        let mut rand = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; (rng >> 11) as f64 / (1u64 << 53) as f64 };
        for _ in 0..600 {
            let mut ps = vec![];
            if d.ask() { asked += 1; loop { ps.push(p); if !d.go_on(&ps) { break; } } }
            let m = d.check(&ps);
            checked += m;
            d.stepped(&ps, m, head * ps.len() as f64, step[m]);
            for &p in &ps[..m] { let held = rand() < q; d.outcome(p, held); if !held { break; } }
        }
        (checked as f64 / 600.0, asked as f64 / 600.0)
    }

    #[test]
    fn sure_guesses_are_checked_in_chains_and_unsure_ones_not() {
        let mut d = Drafting::default();
        assert_eq!((d.check(&[0.99]), d.check(&[0.4]), d.check(&[])), (1, 0, 0));
        assert_eq!(d.check(&[0.99, 0.2, 0.99]), 1);
        assert!(play(&mut d, 0.99, 0.97, STEP, HEAD).0 > 2.0);
    }

    #[test]
    fn a_head_that_never_pays_is_asked_now_and_then() {
        let (checked, asked) = play(&mut Drafting::default(), 0.2, 0.1, STEP, HEAD);
        assert!(checked < 0.05 && asked < 0.2 && asked > 0.0, "{checked} {asked}");
    }

    #[test]
    fn measured_times_decide_where_the_clock_may() {
        // Drafts hold nine times in ten, but a second token costs almost another step here.
        let mut d = Drafting::default();
        d.begin(true);
        let (checked, _) = play(&mut d, 0.95, 0.9, [10.0, 19.5, 29.0, 38.0], 1.5);
        assert!(checked < 0.15, "{checked}");
        // And hardly anything on a card that holds every expert.
        let mut d = Drafting::default();
        d.begin(true);
        assert!(play(&mut d, 0.95, 0.9, [10.0, 11.0, 12.0, 13.0], 1.0).0 > 2.0);
    }
}
