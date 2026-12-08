//! Paged KV cache streaming ‒ host-side pool bookkeeping (Phase 0+1 scaffold).
//!
//! Ports the host half of the adaptive-kv-stream design from the `achyudh/llama.cpp` fork
//! (`feature/adaptive-kv-stream-rocm`, `src/llama-kv-stream.h`) to RustingStrata's HIP backend. The KV rows of
//! one sequence are kept in pages of `PAGE_SIZE` cells. A device pool of `n_slots` pages holds the resident
//! pages; pinned host memory holds the pages that left the pool. Pages are assigned to pool slots on demand:
//! the pages a ubatch writes are always resident, free slots are filled, and the oldest page is evicted when a
//! written page needs a slot. A page is written back to the host when evicted and read back if it gets a slot
//! again.
//!
//! The device pool tensors, one ring slot per layer, the copy-engine moves and the
//! copier/publisher threads land in Phase 2; the paged HIP attention kernels in Phase 3. This module is the
//! pure host-side bookkeeping those later phases hang off, so it is unit-testable without a GPU.

/// Cells per page (the fork's `page_size`).
pub const PAGE_SIZE: usize = 256;
/// Ubatches up to this many tokens take the paged decode kernel; larger ones take chunked paged prefill.
pub const DECODE_MAX_TOKENS: usize = 96;

/// A run of logical pages held by consecutive pool slots (the fork's `run`).
#[derive(Clone, Copy)]
pub struct Run {
    /// First logical page of the run.
    pub page: u32,
    /// First pool slot of the run.
    pub slot: u32,
    /// How many consecutive pages the run holds.
    pub n: u32,
}

/// Host-side bookkeeping of the paged KV pool: which page sits in which pool slot, which page is resident, and
/// the LRU state used to pick eviction victims. Mirrors the host half of `llama_kv_stream`.
pub struct KvStream {
    /// Cells per page.
    pub page_size: usize,
    /// Resident pool slots (the prefill budget).
    pub n_slots: usize,
    /// Decode-budget slots (0 = no separate decode budget).
    pub n_slots_decode: usize,
    /// Bytes one cell row takes (K or V of one layer), for `slots_for`.
    pub kv_size: usize,
    /// Total pages of the context.
    n_pages: usize,
    /// [n_pages] pool slot of a page, -1 when not resident.
    page_slot: Vec<i32>,
    /// [n_slots] page held by a slot, -1 when free.
    slot_page: Vec<i32>,
    /// [n_pages] resident page written since it was loaded (a write-back is queued when it is evicted).
    dirty: Vec<u8>,
    /// [n_pages] the host store holds the page (it was evicted after a write, or loaded from the host).
    saved: Vec<u8>,
    /// [n_pages] last ubatch tick that touched the page, for LRU eviction.
    last_use: Vec<u64>,
    /// Monotonic ubatch tick, bumped by `prepare`.
    tick: u64,
    /// Changes whenever a page moves, so graphs built around the layout are not reused across moves.
    layout_id: u64,
}

impl KvStream {
    /// Pool pages that fit in `bytes` when each cell takes `bytes_per_cell` (K and V of every layer).
    pub fn slots_for(bytes: usize, bytes_per_cell: usize) -> usize {
        if bytes_per_cell == 0 { return 0; }
        bytes / (bytes_per_cell * PAGE_SIZE)
    }

    /// New bookkeeping for a context of `n_pages` pages and `n_slots` resident pool slots.
    pub fn new(page_size: usize, n_pages: usize, n_slots: usize, n_slots_decode: usize, kv_size: usize) -> Self {
        Self {
            page_size,
            n_slots,
            n_slots_decode,
            kv_size,
            n_pages,
            page_slot: vec![-1i32; n_pages],
            slot_page: vec![-1i32; n_slots],
            dirty: vec![0u8; n_pages],
            saved: vec![0u8; n_pages],
            last_use: vec![0u64; n_pages],
            tick: 0,
            layout_id: 0,
        }
    }

    /// The page a cell belongs to.
    pub fn page_of(&self, cell: usize) -> usize { cell / self.page_size }

    /// Whether a page is resident in the pool.
    pub fn is_resident(&self, page: usize) -> bool { self.page_slot[page] >= 0 }

    /// Total pages of the context.
    pub fn n_pages(&self) -> usize { self.n_pages }

    /// The pool slot a resident page sits in, -1 when not resident.
    pub fn slot_of(&self, page: usize) -> i32 { self.page_slot[page] }

    /// Whether the host store holds this page's KV (it was evicted after a write, or loaded from the host). An evicted
    /// page needs its write-back (device pool -> host store) only when this holds ‒ it was dirty since it was loaded,
    /// so its pool-slot rows are the page's current KV + must reach the host store before its slot is reused.
    pub fn is_saved(&self, page: usize) -> bool { self.saved[page] != 0 }

    /// Pool row of a cell whose page is resident, else -1.
    pub fn row(&self, cell: usize) -> i64 {
        let page = self.page_of(cell);
        let slot = self.page_slot[page];
        if slot < 0 { return -1; }
        (slot as usize * self.page_size + cell % self.page_size) as i64
    }

    /// Place `page` in the free pool slot `slot`.
    fn assign(&mut self, page: usize, slot: usize) {
        self.slot_page[slot] = page as i32;
        self.page_slot[page] = slot as i32;
        self.dirty[page] = 0;
        self.saved[page] = 0;
        self.layout_id += 1;
    }

    /// Evict `page`: a dirty page is written back to the host store before its slot is freed (the write-back
    /// copy is queued on the compute stream in Phase 2); a clean page is just dropped. Frees the slot.
    fn evict(&mut self, page: usize) {
        let slot = self.page_slot[page];
        if slot < 0 { return; }
        if self.dirty[page] != 0 { self.saved[page] = 1; }
        self.slot_page[slot as usize] = -1;
        self.page_slot[page] = -1;
        self.layout_id += 1;
    }

    /// Make every page that `written` cells touch resident. Free slots are filled; when none is free, the LRU
    /// victim (the resident page least recently touched, never one written this ubatch) is evicted to make room.
    /// Returns the `(page, slot)` pairs evicted to make room, in eviction order ‒ the slot the page held before it
    /// left, so the write-back of its K/V to the host store can find it before a written page overwrites the slot ‒
    /// + the `(page, slot)` pairs newly placed that the host store already holds (`saved` before this placement):
    /// those re-promoted pages need their prior K/V loaded back into the slot (host -> pool), else the cells this
    /// ubatch does not rewrite would hold the previous occupant's stale rows. Captured before `assign` clears `saved`.
    pub fn prepare(&mut self, written: &[usize]) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        self.tick += 1;
        let mut victims: Vec<(usize, usize)> = Vec::new();
        let mut reloades: Vec<(usize, usize)> = Vec::new();
        // Distinct pages touched, in first-touch order.
        let mut touched: Vec<usize> = Vec::new();
        for &cell in written {
            let page = self.page_of(cell);
            self.last_use[page] = self.tick;
            if !touched.contains(&page) { touched.push(page); }
        }
        for &page in touched.iter() {
            if self.is_resident(page) { continue; }
            // Need a slot: take a free one, else evict the LRU victim.
            let mut slot: Option<usize> = None;
            for s in 0..self.n_slots {
                if self.slot_page[s] < 0 { slot = Some(s); break; }
            }
            if slot.is_none() {
                // No free slot: evict the LRU victim and reuse the slot it vacates, instead of re-scanning all
                // slots for a free one (the victim's old slot is the one we want; the re-scan would cost
                // O(n_slots) per placement at large n_slots).
                let mut victim: Option<usize> = None;
                let mut best = u64::MAX;
                for p in 0..self.n_pages {
                    if !self.is_resident(p) { continue; }
                    if touched.contains(&p) { continue; } // never evict a page written this ubatch
                    if self.last_use[p] < best { best = self.last_use[p]; victim = Some(p); }
                }
                match victim {
                    Some(v) => {
                        let vslot = self.page_slot[v] as usize; // capture before evict clears it
                        self.evict(v);
                        victims.push((v, vslot));
                        slot = Some(vslot);
                    }
                    None => continue, // no victim and no free slot: the page stays out (Phase 2 streams it)
                }
            }
            match slot {
                Some(s) => {
                    // A page the host store already holds (saved: evicted after a write) that is re-promoted into a
                    // pool slot needs its prior K/V loaded back (host -> slot); capture it before `assign` clears
                    // `saved`. A first-time page is not saved, so its cells are written fresh, no load needed.
                    if self.is_saved(page) { reloades.push((page, s)); }
                    self.assign(page, s);
                }
                None => {} // could not place; leave it out
            }
        }
        // Mark the written pages dirty **after** placement (the fork's order): `assign` clears dirty (a freshly loaded
        // page is clean), so marking it in the loop above would lose the mark for a page written + newly placed in this
        // ubatch ‒ it would evict clean later + skip its write-back, losing its KV. Marking here marks every written
        // page dirty, whether it was already resident or just placed.
        for &page in touched.iter() { self.dirty[page] = 1; }
        (victims, reloades)
    }

    /// Runs of the resident pages in `[0, n_kv)`: each run is a span of consecutive logical pages held by
    /// consecutive pool slots. Pages that are not resident break a run.
    pub fn page_runs(&self, n_kv: usize) -> Vec<Run> {
        let n_pages = (n_kv + self.page_size - 1) / self.page_size;
        let mut out: Vec<Run> = Vec::new();
        let mut p = 0;
        while p < n_pages {
            if !self.is_resident(p) { p += 1; continue; }
            let start_slot = self.page_slot[p] as u32;
            let mut n = 1;
            while p + n < n_pages && self.is_resident(p + n) && self.page_slot[p + n] as usize == start_slot as usize + n {
                n += 1;
            }
            out.push(Run { page: p as u32, slot: start_slot, n: n as u32 });
            p += n;
        }
        out
    }

    /// Forget every page (the cache was cleared): all pages leave the pool, slots go free.
    pub fn clear(&mut self) {
        for p in 0..self.n_pages {
            self.page_slot[p] = -1;
            self.dirty[p] = 0;
            self.saved[p] = 0;
            self.last_use[p] = 0;
        }
        for s in 0..self.n_slots { self.slot_page[s] = -1; }
        self.tick = 0;
        self.layout_id += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_for_fits_pages() {
        // 1024 bytes, 128 bytes per cell, 256 cells per page => 1024 / (128*256) = 0 (too small for one page)
        assert_eq!(KvStream::slots_for(1024, 128), 0);
        // one full page: 128*256 = 32768 bytes
        assert_eq!(KvStream::slots_for(32768, 128), 1);
        // two pages plus a bit
        assert_eq!(KvStream::slots_for(32768 * 2 + 100, 128), 2);
        // zero bytes per cell is guarded
        assert_eq!(KvStream::slots_for(1_000_000, 0), 0);
    }

    #[test]
    fn assign_and_evict_roundtrip() {
        let mut kv = KvStream::new(PAGE_SIZE, 4, 2, 0, 128);
        assert!(!kv.is_resident(0));
        // place page 0 in slot 0 by hand through prepare (one written cell in page 0)
        let (victims, _) = kv.prepare(&[0]);
        assert!(victims.is_empty());
        assert!(kv.is_resident(0));
        let row0 = kv.row(0);
        assert!(row0 >= 0);
        // page 0's row within its slot is cell 0 of the page
        assert_eq!(row0 % PAGE_SIZE as i64, 0);
    }

    #[test]
    fn prepare_fills_free_slots_then_evicts_lru() {
        // 2 pages resident, 2 slots: writing a third page must evict the LRU victim.
        let mut kv = KvStream::new(PAGE_SIZE, 4, 2, 0, 128);
        kv.prepare(&[0]);          // page 0 -> some slot
        kv.prepare(&[PAGE_SIZE]);  // page 1 -> other slot (both resident now)
        assert!(kv.is_resident(0));
        assert!(kv.is_resident(1));
        // page 0 was touched in tick 1, page 1 in tick 2; touching page 0 again makes page 1 the LRU victim
        kv.prepare(&[0]);
        let (victims, _) = kv.prepare(&[2 * PAGE_SIZE]); // page 2 needs a slot; page 1 is LRU
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].0, 1);
        assert!(!kv.is_resident(1));
        assert!(kv.is_resident(2));
        assert!(kv.is_resident(0));
    }

    #[test]
    fn prepare_never_evicts_a_written_page() {
        let mut kv = KvStream::new(PAGE_SIZE, 3, 2, 0, 128);
        kv.prepare(&[0]);
        kv.prepare(&[PAGE_SIZE]);
        // write pages 0 and 2 together: only 2 slots, but page 0 must not be evicted for page 2
        let (victims, _) = kv.prepare(&[0, 2 * PAGE_SIZE]);
        // page 0 was resident; page 2 needs a slot; the only non-written resident is page 1, so page 1 goes
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].0, 1);
        assert!(kv.is_resident(0));
        assert!(kv.is_resident(2));
    }

    #[test]
    fn row_is_minus_one_when_not_resident() {
        let kv = KvStream::new(PAGE_SIZE, 4, 2, 0, 128);
        assert_eq!(kv.row(0), -1);
        assert_eq!(kv.row(PAGE_SIZE * 3 + 5), -1);
    }

    #[test]
    fn page_runs_groups_consecutive_slots() {
        let mut kv = KvStream::new(PAGE_SIZE, 6, 4, 0, 128);
        // write pages 0,1,2,3 in order; they should land in slots 0,1,2,3 (free-slot-first policy)
        kv.prepare(&[0]);
        kv.prepare(&[PAGE_SIZE]);
        kv.prepare(&[2 * PAGE_SIZE]);
        kv.prepare(&[3 * PAGE_SIZE]);
        let runs = kv.page_runs(4 * PAGE_SIZE);
        // one run of 4 pages at slot 0
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].page, 0);
        assert_eq!(runs[0].slot, 0);
        assert_eq!(runs[0].n, 4);
    }

    #[test]
    fn page_runs_break_at_an_evicted_gap() {
        // 4 slots; write pages 0,1,2,3 to fill them, then page 4 evicts the LRU victim (page 0), leaving a gap.
        let mut kv = KvStream::new(PAGE_SIZE, 5, 4, 0, 128);
        kv.prepare(&[0]);
        kv.prepare(&[PAGE_SIZE]);
        kv.prepare(&[2 * PAGE_SIZE]);
        kv.prepare(&[3 * PAGE_SIZE]);
        let (victims, _) = kv.prepare(&[4 * PAGE_SIZE]);
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].0, 0);       // page 0 was the LRU victim
        assert!(!kv.is_resident(0));     // and is now evicted, leaving a gap at page 0
        // resident: pages 1,2,3 in slots 1,2,3 and page 4 in the freed slot 0
        let runs = kv.page_runs(5 * PAGE_SIZE);
        // page 0 is a gap; pages 1-3 are one run; page 4 (slot 0) is not consecutive with page 3 (slot 3)
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].page, 1);
        assert_eq!(runs[0].slot, 1);
        assert_eq!(runs[0].n, 3);
        assert_eq!(runs[1].page, 4);
        assert_eq!(runs[1].slot, 0);
        assert_eq!(runs[1].n, 1);
    }

    #[test]
    fn clear_resets_everything() {
        let mut kv = KvStream::new(PAGE_SIZE, 4, 2, 0, 128);
        kv.prepare(&[0]);
        kv.prepare(&[PAGE_SIZE]);
        kv.clear();
        assert!(!kv.is_resident(0));
        assert!(!kv.is_resident(1));
        assert_eq!(kv.row(0), -1);
        assert!(kv.page_runs(2 * PAGE_SIZE).is_empty());
    }

    #[test]
    fn written_page_is_dirty_after_assign_so_evict_saves_it() {
        // The dirty mark must be set **after** placement: `assign` clears dirty (a freshly loaded page is clean), so a
        // page written + newly placed in this ubatch would otherwise evict clean later + skip its write-back, losing
        // its KV. 2 pages, 1 slot: write page 0 (assigned, freshly placed), then write page 1 (evicts page 0).
        let mut kv = KvStream::new(PAGE_SIZE, 2, 1, 0, 128);
        kv.prepare(&[0]);
        assert!(kv.dirty[0] != 0, "a page written + newly placed this ubatch must be dirty (assign must not clear it)");
        let (victims, _) = kv.prepare(&[PAGE_SIZE]); // page 1 needs the slot -> evicts page 0 (the LRU victim)
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].0, 0);
        assert!(kv.saved[0] != 0, "evicting a dirty page marks it saved, so its write-back is queued");
        assert!(kv.is_saved(0));
    }

    #[test]
    fn re_promoted_saved_page_is_a_reload() {
        // A page evicted after a write (saved) + re-promoted into a pool slot is returned as a reload, so its prior K/V
        // is loaded back from the host store (else the cells a ubatch does not rewrite would hold the previous
        // occupant's stale rows). 2 pages, 1 slot: write page 0, write page 1 (evicts page 0, saving it), write page 0
        // again (re-promoted -> a reload).
        let mut kv = KvStream::new(PAGE_SIZE, 2, 1, 0, 128);
        let (victims0, reloads0) = kv.prepare(&[0]);           // page 0 -> slot 0
        assert!(victims0.is_empty());
        assert!(reloads0.is_empty(), "page 0 is first-time: not a reload");
        let (victims1, reloads1) = kv.prepare(&[PAGE_SIZE]);   // page 1 evicts page 0 (dirty -> saved)
        assert_eq!(victims1.len(), 1);
        assert!(reloads1.is_empty(), "the evicted page is a victim, not a reload");
        assert!(kv.is_saved(0), "evicted page 0 is saved");
        let (victims2, reloads2) = kv.prepare(&[0]);           // page 0 re-promoted -> a reload (evicting page 1)
        assert_eq!(victims2.len(), 1);
        assert_eq!(victims2[0].0, 1, "page 1 is evicted to make room for the re-promoted page 0");
        assert_eq!(reloads2.len(), 1);
        assert_eq!(reloads2[0].0, 0, "the re-promoted saved page is the reload");
        assert!(!kv.is_saved(0), "assign cleared saved after capturing the reload");
    }
}