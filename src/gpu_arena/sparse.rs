//! Sparse virtual address range (`Backend::Portions`) free-range tracking, trimming, and compaction.
//!
//! Extracted from `deepseek::mat::SlotArena`.

use crate::backend::Portions;

/// Default alignment for expert arena slots (matches `SlotArena`).
pub const SLOT_ALIGN: usize = 256;
/// Default portion size for sparse virtual address ranges (64 MiB).
pub const DEFAULT_PORTION: usize = 64 << 20;

/// Sorted, coalesced free device-address ranges for `SlotArena` and portion-backed pools.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FreeRanges {
    ranges: Vec<(u64, usize)>,
    align: usize,
}

impl FreeRanges {
    pub fn new(align: usize) -> Self {
        Self { ranges: Vec::new(), align: align.max(1) }
    }

    pub fn with_initial(base: u64, len: usize, align: usize) -> Self {
        let mut s = Self::new(align);
        if len > 0 {
            s.ranges.push((base, len));
        }
        s
    }

    pub fn ranges(&self) -> &[(u64, usize)] {
        &self.ranges
    }

    pub fn align(&self) -> usize {
        self.align
    }

    pub fn fits(&self, n: usize) -> bool {
        let n = n.max(1).next_multiple_of(self.align);
        self.ranges.iter().any(|r| r.1 >= n)
    }

    pub fn free_bytes(&self) -> usize {
        self.ranges.iter().map(|r| r.1).sum()
    }

    /// Take `n` bytes (aligned) from the lowest free range, below address `below` if given.
    pub fn take(&mut self, n: usize, below: Option<u64>) -> Option<u64> {
        let n = n.max(1).next_multiple_of(self.align);
        let i = self.ranges.iter().position(|r| r.1 >= n && below.is_none_or(|b| r.0 < b))?;
        let r = &mut self.ranges[i];
        let a = r.0;
        *r = (r.0 + n as u64, r.1 - n);
        if r.1 == 0 {
            self.ranges.remove(i);
        }
        Some(a)
    }

    /// Return `(a, n)` (aligned) to the free list, coalescing adjacent ranges.
    pub fn give(&mut self, a: u64, n: usize) {
        let n = n.max(1).next_multiple_of(self.align);
        let i = self.ranges.partition_point(|r| r.0 < a);
        self.ranges.insert(i, (a, n));
        if i + 1 < self.ranges.len() && a + n as u64 == self.ranges[i + 1].0 {
            self.ranges[i].1 += self.ranges[i + 1].1;
            self.ranges.remove(i + 1);
        }
        if i > 0 && self.ranges[i - 1].0 + self.ranges[i - 1].1 as u64 == a {
            self.ranges[i - 1].1 += self.ranges[i].1;
            self.ranges.remove(i);
        }
    }

    /// If the highest free range touches `base + bound`, return its offset relative to `base`.
    pub fn tail_offset(&self, base: u64, bound: usize) -> Option<usize> {
        let &(a, n) = self.ranges.last()?;
        let tail = (a - base) as usize;
        (tail + n == bound).then_some(tail)
    }

    /// Clamp the trailing free range after `unbind_from` reduced `bound`.
    pub fn trim_tail(&mut self, tail: usize, new_bound: usize) {
        let left = new_bound.saturating_sub(tail);
        if left == 0 {
            self.ranges.pop();
        } else if let Some(last) = self.ranges.last_mut() {
            last.1 = left;
        }
    }
}

/// Where a `Portions` range's bound part ends once its last portions (`want` bytes or more) are gone,
/// never dropping below `floor`.
pub fn end_without_portions(bound: usize, portion: usize, want: usize, floor: usize) -> usize {
    if portion == 0 {
        return bound;
    }
    let mut to = bound;
    while bound - to < want && to > 0 {
        let start = (to - 1) / portion * portion;
        if start < floor {
            break;
        }
        to = start;
    }
    to
}

/// Live bytes that must leave a `Portions` range before `want` bytes of trailing portions can be unbound.
pub fn over_by_bytes(bound: usize, free_bytes: usize, portion: usize, want: usize) -> usize {
    bound.saturating_sub(free_bytes).saturating_sub(end_without_portions(bound, portion, want, 0))
}

/// The kernel driver's count of the card's free bytes, None where there is none, and what of this process's own
/// frees it still lacks (`Backend::free_now`, `Backend::returning`).
pub struct Count<F: Fn() -> Option<usize>, R: Fn() -> usize> {
    pub free: F,
    pub returning: R,
}

impl<F: Fn() -> Option<usize>, R: Fn() -> usize> Count<F, R> {
    /// The driver's free bytes, waited for only while this process's own frees can still bring them to `need`.
    pub fn settled(&self, need: usize) -> Option<usize> {
        loop {
            // Asked before `free`: what comes in between counts twice, and the other way round it would be missed.
            let returning = (self.returning)();
            let f = (self.free)()?;
            if f >= need || f.saturating_add(returning) < need {
                return Some(f);
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Bind portions at the end of `range` while this process's count `room` and the driver's have them beside `leave`
/// and, for the driver's, `keep` bytes. With `wait`, what this process freed itself is waited for.
pub fn grow_portions(
    range: &dyn Portions,
    room: impl Fn() -> usize,
    count: &Count<impl Fn() -> Option<usize>, impl Fn() -> usize>,
    leave: usize,
    keep: usize,
    wait: bool,
) -> (usize, anyhow::Result<()>) {
    let from = range.bound();
    let res = range.bind_while(&mut |n| {
        let need = n + leave + keep;
        room() >= n + leave && if wait { count.settled(need) } else { (count.free)() }.is_none_or(|f| f >= need)
    });
    (from, res)
}

/// The room for `need` bytes that something has to have: this process's count `own`, and the driver's beside `keep`
/// bytes, which is waited for where only it lacks them and this process's own frees can still bring them.
pub fn settled_room(need: usize, own: usize, keep: usize, count: &Count<impl Fn() -> Option<usize>, impl Fn() -> usize>) -> usize {
    let free = if own < need { (count.free)() } else { count.settled(need + keep) };
    free.map_or(own, |f| own.min(f.saturating_sub(keep)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_ranges_allocate_coalesce_and_trim_tail() {
        let unit = 1024usize;
        let base = 0x10_0000u64;
        let mut free = FreeRanges::with_initial(base, 6 * unit, 256);
        let a0 = free.take(unit, None).unwrap();
        let a1 = free.take(unit, None).unwrap();
        let a2 = free.take(unit, None).unwrap();
        assert_eq!([a0, a1, a2], [base, base + unit as u64, base + 2 * unit as u64]);
        free.give(a1, unit);
        assert_eq!(free.free_bytes(), 4 * unit);
        // Simulate moving a2 down into hole a1 below a2, as `Dev::compact` does.
        let to = free.take(unit, Some(a2)).unwrap();
        assert_eq!(to, a1);
        free.give(a2, unit);
        assert_eq!(free.tail_offset(base, 6 * unit), Some(2 * unit));
        assert_eq!(end_without_portions(6 * unit, 2 * unit, 4 * unit, 2 * unit), 2 * unit);
        free.trim_tail(2 * unit, 2 * unit);
        assert!(free.ranges().is_empty());
    }

    use crate::backend::{Returning, FREE_SETTLE};
    use std::cell::Cell;
    use std::time::{Duration, Instant};
    const MIB: usize = 1 << 20;
    const PORTION: usize = 64 * MIB;
    /// What stays free of the card.
    const KEEP: usize = 650 * MIB;

    /// A card whose driver counts what was freed as free only `late` after the free, and what other programs hold.
    struct Card {
        size: usize,
        used: Cell<usize>,
        others: Cell<usize>,
        late: Cell<Duration>,
        freed: Cell<(Option<Instant>, usize)>,
        back: Returning,
        asked: Cell<usize>,
    }
    impl Card {
        fn new(size: usize) -> Card {
            Card { size, used: 0.into(), others: 0.into(), late: Cell::new(Duration::ZERO), freed: Cell::new((None, 0)), back: Returning::default(), asked: 0.into() }
        }
        fn free(&self) -> usize {
            self.asked.set(self.asked.get() + 1);
            let (at, n) = self.freed.get();
            let out = if at.is_some_and(|t| t.elapsed() < self.late.get()) { n } else { 0 };
            self.size.saturating_sub(self.used.get() + self.others.get() + out)
        }
        fn give(&self, n: usize) {
            self.back.free(|| self.free() + self.used.get());
            self.used.set(self.used.get() - n);
            let (at, had) = self.freed.get();
            let had = if at.is_some_and(|t| t.elapsed() < self.late.get()) { had } else { 0 };
            self.freed.set((Some(Instant::now()), had + n));
        }
        fn returning(&self) -> usize { self.back.out(|| self.free() + self.used.get()) }
        fn own(&self) -> usize { (self.size - self.used.get()).saturating_sub(KEEP) }
        fn needed(&self, need: usize) -> usize {
            settled_room(need, self.own(), KEEP, &Count { free: || Some(self.free()), returning: || self.returning() })
        }
    }
    /// The expert cache's range on it.
    struct Range<'a> {
        card: &'a Card,
        len: usize,
        bound: Cell<usize>,
    }
    // SAFETY: each test uses its card and range on its own thread only.
    unsafe impl Send for Range<'_> {}
    unsafe impl Sync for Range<'_> {}
    impl Portions for Range<'_> {
        fn addr(&self) -> u64 { 0 }
        fn len(&self) -> usize { self.len }
        fn portion(&self) -> usize { PORTION }
        fn bound(&self) -> usize { self.bound.get() }
        fn bind_while(&self, room: &mut dyn FnMut(usize) -> bool) -> anyhow::Result<()> {
            while self.bound.get() < self.len && room(PORTION) { self.bound.set(self.bound.get() + PORTION); self.card.used.set(self.card.used.get() + PORTION); }
            Ok(())
        }
        fn bind_to(&self, _: usize) -> anyhow::Result<()> { unreachable!() }
        fn unbind_from(&self, keep: usize) -> anyhow::Result<()> { self.card.give(self.bound.get() - keep); self.bound.set(keep); Ok(()) }
    }
    impl Range<'_> {
        /// The range grows; the time it took.
        fn grow(&self, wait: bool) -> Duration {
            let (c, t) = (self.card, Instant::now());
            grow_portions(self, || c.own(), &Count { free: || Some(c.free()), returning: || c.returning() }, 0, KEEP, wait).1.unwrap();
            t.elapsed()
        }
        fn lacks(&self) -> usize { self.len - self.bound.get() }
    }
    /// A card that is full with 16 portions and what stays free.
    fn full() -> Card { Card::new(KEEP + 16 * PORTION) }
    fn ms(n: u64) -> Duration { Duration::from_millis(n) }

    #[test]
    fn nothing_waits_for_what_another_program_holds() {
        for held in [22 * MIB, 500 * MIB] {
            let card = full();
            let r = Range { card: &card, len: 16 * PORTION, bound: 0.into() };
            r.grow(false);
            assert_eq!(r.lacks(), 0);
            // The browser comes, a prompt borrows eight portions and gives them back, again and again.
            card.others.set(held);
            for prompt in 0..5 {
                r.unbind_from(8 * PORTION).unwrap();
                for wait in [false, true] { assert!(r.grow(wait) < ms(100), "prompt {prompt}, {wait}"); }
                assert_eq!(r.lacks(), held.next_multiple_of(PORTION), "what fits beside it, and no less later");
                // Rows that do not fit beside it are told so at once.
                let t = Instant::now();
                assert!(card.needed(card.own()) < card.own() && t.elapsed() < ms(100));
            }
        }
    }

    #[test]
    fn what_a_slow_driver_owes_comes_with_the_next_tokens_or_is_waited_for() {
        let card = full();
        let r = Range { card: &card, len: 16 * PORTION, bound: 0.into() };
        r.grow(false);
        card.others.set(22 * MIB);
        card.late.set(ms(60));
        r.unbind_from(4 * PORTION).unwrap();
        // The cache takes what is there, here nothing, and has all but the browser's portion some tokens later.
        assert!(r.grow(false) < ms(30));
        assert_eq!(r.lacks(), 12 * PORTION);
        let t = Instant::now();
        while card.returning() > 0 { assert!(r.grow(false) < ms(30)); std::thread::sleep(ms(5)); }
        r.grow(false);
        assert!(r.lacks() == PORTION && t.elapsed() < ms(300), "{} MiB after {:?}", r.lacks() / MIB, t.elapsed());
        // With `wait`, and for rows, however little is missing.
        r.unbind_from(4 * PORTION).unwrap();
        let took = r.grow(true);
        assert!(r.lacks() == PORTION && took >= ms(50) && took < ms(300), "{took:?}");
        r.unbind_from(14 * PORTION).unwrap();
        let t = Instant::now();
        assert!(card.needed(PORTION) >= PORTION);
        assert!(t.elapsed() >= ms(50) && t.elapsed() < ms(300));
    }

    #[test]
    fn frees_add_up_and_takes_in_between_do_not_count_as_owed() {
        let card = Card::new(4 << 30);
        card.used.set(2 << 30);
        card.late.set(ms(80));
        card.give(300 * MIB);
        assert_eq!(card.returning(), 300 * MIB);
        card.used.set(card.used.get() + 100 * MIB);
        card.give(200 * MIB);
        assert_eq!(card.returning(), 500 * MIB);
        std::thread::sleep(ms(90));
        assert_eq!(card.returning(), 0);
    }

    #[test]
    fn a_program_that_takes_the_room_meanwhile_costs_one_wait() {
        let card = full();
        let r = Range { card: &card, len: 16 * PORTION, bound: 0.into() };
        r.grow(false);
        r.unbind_from(8 * PORTION).unwrap();
        card.others.set(8 * PORTION);
        let t = Instant::now();
        assert_eq!(card.needed(8 * PORTION), 0);
        assert!(t.elapsed() >= FREE_SETTLE - ms(20) && t.elapsed() < FREE_SETTLE + ms(200), "{:?}", t.elapsed());
        // Now and after the next free it is known, and once nothing is owed the driver is asked once.
        let t = Instant::now();
        assert_eq!(card.needed(8 * PORTION), 0);
        r.unbind_from(7 * PORTION).unwrap();
        r.grow(true);
        assert!(r.lacks() == 8 * PORTION && t.elapsed() < ms(100), "{:?}", t.elapsed());
        let asked = card.asked.get();
        card.back.out(|| unreachable!());
        assert_eq!(card.asked.get(), asked);
    }
}
