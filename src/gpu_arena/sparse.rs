//! Sparse virtual address range (`Backend::Portions`) free-range tracking, trimming, and compaction.
//!
//! Extracted from `deepseek::mat::SlotArena`.

use crate::backend::{Backend, Portions, FREE_SETTLE};
use std::time::{Duration, Instant};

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

/// Bind portions at the end of `range` while `room_fn` allows it, waiting up to `FREE_SETTLE`
/// when only the kernel driver's `free_now()` counter lags behind recent frees.
pub fn grow_portions(
    range: &dyn Portions,
    be: &dyn Backend,
    room_fn: impl Fn(&dyn Backend) -> usize,
    leave: usize,
    keep: usize,
) -> (usize, anyhow::Result<()>) {
    let from = range.bound();
    let t = Instant::now();
    let res = range.bind_while(&mut |n| loop {
        if room_fn(be) < n + leave {
            return false;
        }
        if be.free_now().is_none_or(|f| f >= n + leave + keep) {
            return true;
        }
        if t.elapsed() > FREE_SETTLE {
            return false;
        }
        std::thread::sleep(Duration::from_millis(1));
    });
    (from, res)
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
}
