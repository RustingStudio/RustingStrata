//! Paged KV cache streaming ‒ host-side pool bookkeeping (Phase 0+1 scaffold).
//!
//! Ports the host half of the adaptive-kv-stream design from the `achyudh/llama.cpp` fork
//! (`feature/adaptive-kv-stream-rocm`, `src/llama-kv-stream.h`) to RustingStrata's HIP backend. The KV rows of
//! one sequence are kept in pages of `PAGE_SIZE` cells. A device pool of `n_slots` pages holds the resident
//! pages; pinned host memory holds the pages that left the pool. Pages are assigned to pool slots on demand:
//! the pages a ubatch writes are always resident, free slots are filled, and the oldest page is evicted when a
//! written page needs a slot. A page is written back to the host when evicted and read back if it gets a slot
//! again. Two resident budgets: the prefill cap (small ‒ early eviction keeps prefill's streaming predictable)
//! and the decode cap (the pool's full size ‒ a decode ubatch promotes its attended cold pages into the extra
//! slots instead of re-streaming them over PCIe every token); `set_mode` switches between them and
//! `demote_above` returns the warm-up pages to the host store when a prefill begins again.
//!
//! The device pool tensors, the shared ring slab, the copy-engine moves and the
//! copier/publisher threads land in Phase 2; the paged HIP attention kernels in Phase 3. This module is the
//! pure host-side bookkeeping those later phases hang off, so it is unit-testable without a GPU.

/// Cells per page (the fork's `page_size`).
pub const PAGE_SIZE: usize = 256;
/// Ubatches up to this many tokens take the paged decode kernel; larger ones take chunked paged prefill.
pub const DECODE_MAX_TOKENS: usize = 96;

/// Whether a `STRATA_KV_STREAM` value turns paging on: unset or a falsy value (`""`, `0`, `false`, `off`, `no`,
/// case-insensitive) keeps the contiguous caches. Shared by the main GPU model and Inkling 2.
pub fn stream_flag_on(v: &str) -> bool {
    !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "0" | "false" | "off" | "no")
}

/// Whether the paged KV stream is enabled in the environment (`STRATA_KV_STREAM=1`), not merely present.
pub fn enabled() -> bool {
    std::env::var("STRATA_KV_STREAM").map(|v| stream_flag_on(&v)).unwrap_or(false)
}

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
    /// Physical pool slots (the allocation: the larger of the two budgets).
    pub n_slots: usize,
    /// Resident slots allowed while prefilling (the smaller budget ‒ early eviction, predictable streaming).
    pub cap_prefill: usize,
    /// Resident slots allowed while decoding (the pool's full size ‒ attended cold pages promote into it).
    pub cap_decode: usize,
    /// The active resident cap: `cap_prefill` or `cap_decode`, per the current phase (`set_mode`).
    cap: usize,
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
    /// [n_pages] the host store holds a valid copy of the page (it was evicted after a write, or loaded from the host
    /// and not overwritten since).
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

    /// New bookkeeping for a context of `n_pages` pages: `n_slots` resident slots for prefill, `n_slots_decode`
    /// for decode (0 = the same budget; the pool is sized to the larger of the two). The active cap starts at the
    /// prefill budget ‒ a run begins with a prefill.
    pub fn new(page_size: usize, n_pages: usize, n_slots: usize, n_slots_decode: usize, kv_size: usize) -> Self {
        let physical = n_slots.max(n_slots_decode).max(1);
        let cap_decode = if n_slots_decode > 0 { n_slots_decode.min(physical) } else { n_slots.max(1) };
        Self {
            page_size,
            n_slots: physical,
            cap_prefill: n_slots.max(1),
            cap_decode,
            cap: n_slots.max(1),
            kv_size,
            n_pages,
            page_slot: vec![-1i32; n_pages],
            slot_page: vec![-1i32; physical],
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

    /// The active resident cap (the phase's budget).
    pub fn active_cap(&self) -> usize { self.cap }

    /// How many pages the pool holds resident now.
    pub fn resident_count(&self) -> usize { self.page_slot.iter().filter(|&&sv| sv >= 0).count() }

    /// Switch the active cap to the phase's budget: prefill's smaller cap, or decode's full-pool cap. The caller
    /// demotes the pages a decode warm-up left above a shrinking cap with `demote_above` (their write-backs ride
    /// the returned victims), and a growing cap needs no demotion.
    pub fn set_mode(&mut self, decode: bool) {
        self.cap = if decode { self.cap_decode } else { self.cap_prefill };
        self.layout_id += 1;
    }

    /// Evict the resident pages sitting in slots at or above `cap` that `keep`'s cells do not write (the decode ->
    /// prefill demotion: the warm-up's extra slots go back to the free list under the prefill cap, and a dirty
    /// page's write-back rides the returned `(page, slot)` victims). A page `keep` writes stays ‒ the ubatch
    /// rewrites its cells anyway, and evicting it would only cost a pointless reload.
    pub fn demote_above(&mut self, cap: usize, keep: &[usize]) -> Vec<(usize, usize)> {
        let keep_page: Vec<usize> = keep.iter().map(|&c| self.page_of(c)).collect();
        let mut out: Vec<(usize, usize)> = Vec::new();
        for p in 0..self.n_pages {
            if !self.is_resident(p) || keep_page.contains(&p) { continue; }
            let sv = self.page_slot[p] as usize;
            if sv >= cap { self.evict(p); out.push((p, sv)); }
        }
        out
    }

    /// Promote the cold pages of `pages` into the free pool slots under the active cap (the decode warm-up: an
    /// attended page the host store holds moves from the ring stream to a pool slot, so later tokens read it
    /// resident instead of copying it over PCIe). Only pages the host store holds (`saved`: evicted after a write)
    /// promote ‒ an unknown page has no valid bytes anywhere. Returns the `(page, slot)` pairs whose K/V must load
    /// back host->pool; pages that do not fit stay cold (the caller streams them as before).
    pub fn promote(&mut self, pages: &[usize]) -> Vec<(usize, usize)> {
        let mut reloades: Vec<(usize, usize)> = Vec::new();
        let mut cursor = 0usize;
        for &p in pages {
            if p >= self.n_pages || self.is_resident(p) || !self.is_saved(p) { continue; }
            while cursor < self.cap && self.slot_page[cursor] >= 0 { cursor += 1; }
            if cursor >= self.cap { break; }
            reloades.push((p, cursor));
            self.assign(p, cursor);
            self.last_use[p] = self.tick;
            cursor += 1;
        }
        reloades
    }

    /// Total pages of the context.
    pub fn n_pages(&self) -> usize { self.n_pages }

    /// The pool slot a resident page sits in, -1 when not resident.
    pub fn slot_of(&self, page: usize) -> i32 { self.page_slot[page] }

    /// Whether the host store holds this page's KV (it was evicted after a write, or loaded from the host). A clean
    /// eviction keeps this set so the page can be promoted/reloaded again; a dirty eviction sets it before the
    /// write-back.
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
        // `saved` stays set: the host store still holds the page's valid copy after a reload, so a later clean
        // eviction keeps that copy promotable without a write-back.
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

    /// Validate the `written` cells for a ubatch placing under a resident cap of `cap` slots: every cell is in the
    /// context and the distinct pages it writes fit in the cap (the paged store resolves each written cell through a
    /// resident pool slot). Does not mutate any placement state.
    pub fn check_written(&self, written: &[usize], cap: usize) -> anyhow::Result<()> {
        let mut touched: Vec<usize> = Vec::new();
        for &cell in written {
            let page = self.page_of(cell);
            anyhow::ensure!(page < self.n_pages,
                "written cell {cell} is past the context ({} pages of {} cells)", self.n_pages, self.page_size);
            if !touched.contains(&page) { touched.push(page); }
        }
        anyhow::ensure!(touched.len() <= cap,
            "written cells span {} pages but the KV pool holds {} resident slot(s); raise --kv-resident-mib or shrink the chunk",
            touched.len(), cap);
        Ok(())
    }

    /// Make every page that `written` cells touch resident. Free slots are filled; when none is free, the LRU
    /// victim (the resident page least recently touched, never one written this ubatch) is evicted to make room.
    /// Returns the `(page, slot)` pairs evicted to make room, in eviction order ‒ the slot the page held before it
    /// left, so the write-back of its K/V to the host store can find it before a written page overwrites the slot ‒
    /// + the `(page, slot)` pairs newly placed that the host store already holds (`saved` before this placement):
    /// those re-promoted pages need their prior K/V loaded back into the slot (host -> pool), else the cells this
    /// ubatch does not rewrite would hold the previous occupant's stale rows. `assign` keeps `saved` (the host copy
    /// stays valid).
    ///
    /// Errors without changing the placement state when the ubatch writes more distinct pages than the active cap
    /// holds resident slots: every written page must be resident for the paged store to land its rows.
    pub fn prepare(&mut self, written: &[usize]) -> anyhow::Result<(Vec<(usize, usize)>, Vec<(usize, usize)>)> {
        // Distinct pages touched, in first-touch order. Validate before mutating state (tick, last_use, placement).
        self.check_written(written, self.cap)?;
        let mut touched: Vec<usize> = Vec::new();
        for &cell in written {
            let page = self.page_of(cell);
            if !touched.contains(&page) { touched.push(page); }
        }
        self.tick += 1;
        let mut victims: Vec<(usize, usize)> = Vec::new();
        let mut reloades: Vec<(usize, usize)> = Vec::new();
        let tick = self.tick;
        for &cell in written { let page = self.page_of(cell); self.last_use[page] = tick; }
        for &page in touched.iter() {
            if self.is_resident(page) { continue; }
            // Need a slot: take a free one, else evict the LRU victim.
            let mut slot: Option<usize> = None;
            for s in 0..self.cap {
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
                    None => unreachable!("a written page always fits after the touched <= cap check"),
                }
            }
            match slot {
                Some(s) => {
                    // A page the host store already holds (saved: evicted after a write) that is re-promoted into a
                    // pool slot needs its prior K/V loaded back (host -> slot); `assign` keeps `saved` since the host
                    // copy stays valid. A first-time page is not saved, so its cells are written fresh.
                    if self.is_saved(page) { reloades.push((page, s)); }
                    self.assign(page, s);
                }
                None => unreachable!("a written page always fits after the touched <= cap check"),
            }
        }
        // Mark the written pages dirty **after** placement (the fork's order): `assign` clears dirty (a freshly loaded
        // page is clean), so marking it in the loop above would lose the mark for a page written + newly placed in this
        // ubatch ‒ it would evict clean later + skip its write-back, losing its KV. Marking here marks every written
        // page dirty, whether it was already resident or just placed.
        for &page in touched.iter() { self.dirty[page] = 1; }
        Ok((victims, reloades))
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
        let (victims, _) = kv.prepare(&[0]).unwrap();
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
        kv.prepare(&[0]).unwrap();          // page 0 -> some slot
        kv.prepare(&[PAGE_SIZE]).unwrap();  // page 1 -> other slot (both resident now)
        assert!(kv.is_resident(0));
        assert!(kv.is_resident(1));
        // page 0 was touched in tick 1, page 1 in tick 2; touching page 0 again makes page 1 the LRU victim
        kv.prepare(&[0]).unwrap();
        let (victims, _) = kv.prepare(&[2 * PAGE_SIZE]).unwrap(); // page 2 needs a slot; page 1 is LRU
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].0, 1);
        assert!(!kv.is_resident(1));
        assert!(kv.is_resident(2));
        assert!(kv.is_resident(0));
    }

    #[test]
    fn prepare_never_evicts_a_written_page() {
        let mut kv = KvStream::new(PAGE_SIZE, 3, 2, 0, 128);
        kv.prepare(&[0]).unwrap();
        kv.prepare(&[PAGE_SIZE]).unwrap();
        // write pages 0 and 2 together: only 2 slots, but page 0 must not be evicted for page 2
        let (victims, _) = kv.prepare(&[0, 2 * PAGE_SIZE]).unwrap();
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
        kv.prepare(&[0]).unwrap();
        kv.prepare(&[PAGE_SIZE]).unwrap();
        kv.prepare(&[2 * PAGE_SIZE]).unwrap();
        kv.prepare(&[3 * PAGE_SIZE]).unwrap();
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
        kv.prepare(&[0]).unwrap();
        kv.prepare(&[PAGE_SIZE]).unwrap();
        kv.prepare(&[2 * PAGE_SIZE]).unwrap();
        kv.prepare(&[3 * PAGE_SIZE]).unwrap();
        let (victims, _) = kv.prepare(&[4 * PAGE_SIZE]).unwrap();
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
        kv.prepare(&[0]).unwrap();
        kv.prepare(&[PAGE_SIZE]).unwrap();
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
        kv.prepare(&[0]).unwrap();
        assert!(kv.dirty[0] != 0, "a page written + newly placed this ubatch must be dirty (assign must not clear it)");
        let (victims, _) = kv.prepare(&[PAGE_SIZE]).unwrap(); // page 1 needs the slot -> evicts page 0 (the LRU victim)
        assert_eq!(victims.len(), 1);
        assert_eq!(victims[0].0, 0);
        assert!(kv.saved[0] != 0, "evicting a dirty page marks it saved, so its write-back is queued");
        assert!(kv.is_saved(0));
    }

    #[test]
    fn prefill_cap_holds_and_decode_mode_expands() {
        // Prefill budget 2, decode budget 5: prefilling keeps 2 resident; decode mode lifts the cap to 5.
        let mut kv = KvStream::new(PAGE_SIZE, 8, 2, 5, 128);
        assert_eq!(kv.n_slots, 5, "the pool is sized to the larger budget");
        assert_eq!(kv.active_cap(), 2, "the active cap starts at the prefill budget");
        for pg in 0..4 { kv.prepare(&[pg * PAGE_SIZE]).unwrap(); }
        assert_eq!(kv.resident_count(), 2, "prefill never exceeds its cap");
        kv.set_mode(true);
        assert_eq!(kv.active_cap(), 5);
        // The written pages re-place into the extra slots (the evicted ones were saved -> reloads).
        for pg in 0..4 { kv.prepare(&[pg * PAGE_SIZE]).unwrap(); }
        assert_eq!(kv.resident_count(), 4, "decode fills up to what it attends + writes");
        kv.set_mode(false);
        assert_eq!(kv.active_cap(), 2);
    }

    #[test]
    fn demote_above_returns_high_slots_and_keeps_written() {
        // Fill 5 slots in decode mode, then prefill: the pages in slots >= 2 demote; a page the next ubatch
        // writes stays (it is rewritten anyway).
        let mut kv = KvStream::new(PAGE_SIZE, 6, 2, 5, 128);
        kv.set_mode(true);
        for pg in 0..5 { kv.prepare(&[pg * PAGE_SIZE]).unwrap(); }
        assert_eq!(kv.resident_count(), 5);
        let slots: Vec<usize> = (0..5).map(|pg| kv.slot_of(pg) as usize).collect();
        // Page 3's cell is written by the coming prefill ubatch; keep it.
        let victims = kv.demote_above(2, &[3 * PAGE_SIZE]);
        let demoted: Vec<usize> = victims.iter().map(|&(p, _)| p).collect();
        assert!(!demoted.contains(&3), "a page the ubatch writes is not demoted");
        assert_eq!(demoted, vec![2, 4], "the pages beyond the prefill cap (minus the written one) demote");
        for &p in &demoted { assert!(!kv.is_resident(p)); }
        assert!(kv.is_resident(3));
        assert!(victims.iter().all(|&(p, sv)| slots[p] == sv), "the victim carries the slot it held");
        assert_eq!(kv.resident_count(), 3, "the two low-slot pages + the written page stay");
    }

    #[test]
    fn promote_fills_free_slots_under_the_cap() {
        // Prefill cap 1, decode cap 4: prefilling pages 0..3 one by one leaves page 3 resident and pages 0..2
        // saved (evicted after a write). Decode promotion loads the saved pages into the free slots under the
        // cap; a page beyond the cap stays cold, and an unsaved page never promotes.
        let mut kv = KvStream::new(PAGE_SIZE, 6, 1, 4, 128);
        for pg in 0..4 { kv.prepare(&[pg * PAGE_SIZE]).unwrap(); }   // each evicts the previous (dirty -> saved)
        assert!(kv.is_resident(3) && kv.is_saved(0) && kv.is_saved(1) && kv.is_saved(2));
        kv.set_mode(true);
        let reloades = kv.promote(&[0, 1, 2, 3]);
        assert_eq!(reloades.len(), 3, "the three saved pages promote into the free slots under the cap");
        assert!(kv.is_resident(0) && kv.is_resident(1) && kv.is_resident(2));
        assert!(kv.is_saved(0), "the host store still holds the re-promoted page's copy");
        // A page beyond the cap stays cold (with a decode cap of 4 the four fit; shrink the cap to exclude one).
        let mut kv2 = KvStream::new(PAGE_SIZE, 6, 1, 2, 128);
        for pg in 0..3 { kv2.prepare(&[pg * PAGE_SIZE]).unwrap(); }
        kv2.set_mode(true);
        assert_eq!(kv2.promote(&[0, 1, 2]).len(), 1, "only the pages that fit under the cap promote");
        // An unsaved page does not promote (no valid bytes anywhere to load).
        let mut kv3 = KvStream::new(PAGE_SIZE, 4, 1, 3, 128);
        assert!(kv3.promote(&[0]).is_empty(), "an unknown page does not promote");
    }

    #[test]
    fn re_promoted_saved_page_is_a_reload() {
        // A page evicted after a write (saved) + re-promoted into a pool slot is returned as a reload, so its prior K/V
        // is loaded back from the host store (else the cells a ubatch does not rewrite would hold the previous
        // occupant's stale rows). 2 pages, 1 slot: write page 0, write page 1 (evicts page 0, saving it), write page 0
        // again (re-promoted -> a reload).
        let mut kv = KvStream::new(PAGE_SIZE, 2, 1, 0, 128);
        let (victims0, reloads0) = kv.prepare(&[0]).unwrap();           // page 0 -> slot 0
        assert!(victims0.is_empty());
        assert!(reloads0.is_empty(), "page 0 is first-time: not a reload");
        let (victims1, reloads1) = kv.prepare(&[PAGE_SIZE]).unwrap();   // page 1 evicts page 0 (dirty -> saved)
        assert_eq!(victims1.len(), 1);
        assert!(reloads1.is_empty(), "the evicted page is a victim, not a reload");
        assert!(kv.is_saved(0), "evicted page 0 is saved");
        let (victims2, reloads2) = kv.prepare(&[0]).unwrap();           // page 0 re-promoted -> a reload (evicting page 1)
        assert_eq!(victims2.len(), 1);
        assert_eq!(victims2[0].0, 1, "page 1 is evicted to make room for the re-promoted page 0");
        assert_eq!(reloads2.len(), 1);
        assert_eq!(reloads2[0].0, 0, "the re-promoted saved page is the reload");
        assert!(kv.is_saved(0), "the host store still holds the re-promoted page's copy");
    }

    #[test]
    fn stream_flag_is_truthy_only_for_nonzero_values() {
        for v in ["", "0", " 0 ", "false", "FALSE", "off", "Off", "no", "NO"] {
            assert!(!super::stream_flag_on(v), "STRATA_KV_STREAM={v:?} must keep the contiguous caches");
        }
        for v in ["1", " true ", "on", "yes", "2"] {
            assert!(super::stream_flag_on(v), "STRATA_KV_STREAM={v:?} must enable the paged pool");
        }
    }

    #[test]
    fn prepare_errors_when_written_pages_exceed_the_cap() {
        let mut kv = KvStream::new(PAGE_SIZE, 2, 1, 0, 128);
        let err = kv.prepare(&[0, PAGE_SIZE]).unwrap_err();
        assert!(err.to_string().contains("written cells span 2 pages"), "unexpected error: {err:#}");
        assert_eq!(kv.resident_count(), 0, "a rejected prepare must not mutate placement state");
        assert!(!kv.is_resident(0) && !kv.is_resident(1));
        let err = kv.prepare(&[2 * PAGE_SIZE]).unwrap_err();
        assert!(err.to_string().contains("past the context"), "unexpected error: {err:#}");
        assert_eq!(kv.resident_count(), 0);
    }

    #[test]
    fn clean_eviction_keeps_the_saved_host_copy() {
        // A saved page promoted back into a slot and evicted again without being written still has its valid host
        // copy; a later re-promotion as a written page must emit a reload, or its untouched cells read stale rows.
        let mut kv = KvStream::new(PAGE_SIZE, 3, 2, 0, 128);
        let _ = kv.prepare(&[0]).unwrap();                  // page 0 in slot 0 (dirty)
        let _ = kv.prepare(&[PAGE_SIZE]).unwrap();          // page 1 in slot 1 (dirty)
        let (victims, _) = kv.prepare(&[2 * PAGE_SIZE]).unwrap(); // page 2 evicts page 0 (dirty -> saved)
        assert_eq!(victims[0].0, 0);
        assert!(kv.is_saved(0));
        // Demote page 1 (slot 1) to free its slot, then promote saved page 0 into it.
        let demoted = kv.demote_above(1, &[]);
        assert_eq!(demoted.len(), 1);
        let reloads = kv.promote(&[0]);
        assert_eq!(reloads.len(), 1);
        assert_eq!(reloads[0].0, 0);
        assert!(kv.is_saved(0), "a promoted page still has its host copy");
        // Evict the clean promoted page without a write: its host copy must still be known.
        let evicted = kv.demote_above(0, &[]);
        assert!(evicted.iter().any(|&(p, _)| p == 0), "page 0 was evicted while resident");
        assert!(!kv.is_resident(0));
        assert!(kv.is_saved(0), "a clean eviction keeps the saved host copy");
        // Re-promote it as a written page: saw saved, so prepare emits a reload.
        let (_, reloads2) = kv.prepare(&[0]).unwrap();
        assert_eq!(reloads2.len(), 1);
        assert_eq!(reloads2[0].0, 0);
    }

}