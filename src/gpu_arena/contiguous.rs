//! Contiguous pool sizing, retry backoff, and bump-slab offset coalescing.
//!
//! Extracted from `expert_cache::ExpertCache` (`pool_slots`, `retry_frac`, `Evicted`).

/// The 2% a refused expert slot set gives up per retry when `--vram-margin` is active.
pub const RETRY_STEP: f64 = 0.98;
/// Maximum number of free offset fragments before [`FreeOffsets`] coalesces eagerly.
const COALESCE_THRESHOLD: usize = 32;

/// Slots for `frac` of a pool's `k` experts, at least `min` and at most `k`.
#[inline]
pub fn pool_slots(frac: f64, k: usize, min: usize) -> usize {
    ((frac * k as f64) as usize).max(min).min(k)
}

/// Share of pools a slot set of `total` bytes asks for after a failed attempt at `failed`.
pub fn retry_frac(failed: f64, free: Option<usize>, margin: usize, total: usize) -> f64 {
    let step = failed * RETRY_STEP;
    let sized = free.map_or(step, |f| f.saturating_sub(margin) as f64 / total.max(1) as f64);
    if sized < step { sized } else { step }
}

/// First-fit coalescing offset allocator for bump-grown slabs such as `ExpertCache::Evicted`.
#[derive(Clone, Debug, Default)]
pub struct FreeOffsets {
    cap: usize,
    used: usize,
    blocks: Vec<(usize, usize)>,
}

impl FreeOffsets {
    pub fn new(cap: usize) -> Self {
        Self { cap, used: 0, blocks: Vec::new() }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn used(&self) -> usize {
        self.used
    }

    pub fn live(&self) -> usize {
        self.used.saturating_sub(self.blocks.iter().map(|b| b.1).sum::<usize>())
    }

    pub fn room(&mut self, len: usize) -> Option<usize> {
        if let Some(off) = self.take(len) {
            return Some(off);
        }
        self.coalesce();
        self.take(len)
    }

    pub fn take(&mut self, len: usize) -> Option<usize> {
        if let Some(i) = self.blocks.iter().position(|&(_, b)| b >= len) {
            let (off, block) = self.blocks.swap_remove(i);
            if block > len {
                self.blocks.push((off + len, block - len));
            }
            return Some(off);
        }
        if self.used.checked_add(len)? > self.cap {
            return None;
        }
        let off = self.used;
        self.used += len;
        Some(off)
    }

    pub fn give(&mut self, off: usize, len: usize) {
        self.blocks.push((off, len));
        if self.blocks.len() >= COALESCE_THRESHOLD {
            self.coalesce();
        }
    }

    pub fn coalesce(&mut self) {
        if self.blocks.len() < 2 {
            return;
        }
        self.blocks.sort_unstable();
        let mut w = 0;
        for r in 1..self.blocks.len() {
            if self.blocks[w].0 + self.blocks[w].1 == self.blocks[r].0 {
                self.blocks[w].1 += self.blocks[r].1;
            } else {
                w += 1;
                self.blocks[w] = self.blocks[r];
            }
        }
        self.blocks.truncate(w + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn free_offsets_reuse_and_coalesce() {
        let mut slab = FreeOffsets::new(1024);
        let (a, b) = (slab.room(400).unwrap(), slab.room(400).unwrap());
        assert_eq!((a, b), (0, 400));
        assert_eq!(slab.room(400), None);
        slab.give(a, 400);
        assert_eq!(slab.live(), 400);
        assert_eq!(slab.room(200), Some(0));
        assert_eq!(slab.room(200), Some(200));
        assert_eq!(slab.live(), 800);

        let mut slab2 = FreeOffsets::new(4096);
        slab2.give(0, 200);
        slab2.give(200, 200);
        assert_eq!(slab2.room(400), Some(0));
    }

    #[test]
    fn pool_slots_and_retry_helpers_match_existing_contracts() {
        assert_eq!(pool_slots(0.0, 256, 1), 1);
        assert_eq!(pool_slots(0.0, 256, 0), 0);
        assert_eq!(pool_slots(0.5, 255, 1), 127);
        assert_eq!(pool_slots(2.0, 256, 1), 256);

        let total = 8 << 30;
        assert!((retry_frac(0.9, Some(6 << 30), 1 << 30, total) - 5.0 / 8.0).abs() < 1e-9);
        assert_eq!(retry_frac(0.5, Some(1 << 29), 1 << 30, total), 0.0);
        assert!((retry_frac(0.5, Some(8 << 30), 1 << 30, total) - 0.49).abs() < 1e-9);
        assert!((retry_frac(0.5, None, 1 << 30, total) - 0.49).abs() < 1e-9);
    }
}
