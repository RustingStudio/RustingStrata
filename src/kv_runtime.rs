//! The paged KV streaming runtime (Phase 2c GPU half): ties the host-side bookkeeping ‒ `KvStream`'s pool placement,
//! `KvBus`'s ring state and ready/consumed flags, `KvCopier`'s job queue ‒ and the device pool (`KvPool`) into the
//! per-ubatch streaming sequence the forward pass drives.
//!
//! Mirrors the fork's `llama_kv_stream` (`achyudh/llama.cpp`, `feature/adaptive-kv-stream-rocm`,
//! `src/llama-kv-stream.{h,cpp}`): before a ubatch, place the pages it writes resident and find the attended pages that
//! are not resident (they stream); assign their packed ring indices and queue the copy job; stream them host->device
//! into each layer's ring slot on the backend's copy queue; expose the page table the paged attention
//! (`ink_attn_paged` / `ink_attn_prefill_paged`) reads; and coordinate the ready/consumed flags so the attention waits
//! for the copies and releases each slot after it reads.
//!
//! The fork runs a spawned copier thread (queues each layer's copies once its slot's previous reader released it) and
//! a publisher thread (sets ready once the copies land), overlapping the copies with the host's sampling between decode
//! ubatches + prefetching the next ubatch's first two layers. This driver runs the same sequence from the calling
//! thread on the backend's copy queue; the spawned threads, the cross-ubatch prefetch and the write-back/load of
//! evicted pages land after this. The host-side scheduling they drive (`KvBus`/`KvCopier`/`KvStream`) is already here
//! and unit-tested; this is the device-side driver that puts them on a Backend.

use std::cell::{Cell, RefCell};

use crate::backend::Backend;
use crate::kv_bus::{KvBus, KvCopier};
use crate::kv_pool::KvPool;
use crate::kv_stream::{KvStream, DECODE_MAX_TOKENS};

/// The paged KV streaming runtime: one sequence's pool bookkeeping, ring state, copier queue and device pool, driven
/// per ubatch.
pub struct KvRuntime {
    /// Pool placement: which page is in which slot, resident or not, LRU eviction state.
    pub stream: KvStream,
    /// Ring-bus state: the current ubatch's streamed pages + the per-layer ready/consumed flags.
    pub bus: KvBus,
    /// The copier job queue (the ubatches' `(page, ring)` copy jobs, in order).
    pub copier: KvCopier,
    /// The device pool + the shared ring slab + the pinned host store.
    pub pool: KvPool,
    /// Whether the current ubatch is a decode ubatch (`place` set it from the ubatch's token count): a decode
    /// ubatch promotes the previous ubatch's attended pages into the pool's extra resident slots; a prefill keeps
    /// its smaller active cap and predictable streaming.
    decode: bool,
    /// The cells the last ubatch's layers attended (the union across layers, as pages). QSA's selection moves
    /// slowly between adjacent tokens, so the last token's attended pages predict this token's: `place` promotes
    /// them into the decode budget's free slots and drains this. A `RefCell` because the layer loop records under
    /// `&self` (the paged forward runs inside the `&self` graph-recording `forward`).
    pub prev_attended: RefCell<Vec<usize>>,
    /// Reusable per-page scratch bitset for O(1) deduplication of `prev_attended` in `layer_table()` and
    /// `place()` while preserving exact first-attended page order. Rebuilt from `prev_attended` on each
    /// call so external mutations to the public field can never desynchronize it.
    prev_seen: RefCell<Vec<u64>>,
    /// Ring-copy jobs the last `layer_table` queued (0 once the layer's attended pages are all resident ‒ the
    /// decode warm-up's goal; tests read this). A `Cell`: the layer loop sets it under `&self`.
    pub last_jobs: Cell<usize>,
    /// Pages the last `place` promoted into pool slots (host->pool loads).
    pub last_promotes: usize,
}

impl KvRuntime {
    /// New runtime: allocate the device pool over `n_layers` layers ‒ `n_slots` pool pages for prefill,
    /// `n_slots_decode` for decode (0 = the same budget; the pool is sized to the larger), `n_ring` shared ring pages,
    /// `page_size` cells per page, `k_row`/`v_row` bytes per K/V cell row, `n_pages` context pages ‒ with the pool
    /// bookkeeping, ring state and copier queue to go with it. `kv_size` is the bytes-per-cell figure `KvStream` keeps
    /// for `slots_for`.
    /// for `slots_for`. `n_banks` is the number of ring banks the layers share: 2 (the ping-pong) is what the
    /// interleaved callers use (`gpu_model`, Inkling 2) — each layer streams its pages just before its own attention,
    /// so a bank's next writer is two layers back, queued after that read. A caller that queues every layer's
    /// stream-ins at once (`stream_copies`) must pass `n_layers` and give each layer its own bank, or same-parity
    /// layers overwrite each other's pages.
    pub fn new(gpu: &dyn Backend, n_layers: usize, n_slots: usize, n_slots_decode: usize, n_ring: usize,
                n_banks: usize, page_size: usize, k_row: usize, v_row: usize, n_pages: usize, kv_size: usize) -> anyhow::Result<KvRuntime> {
        let physical = n_slots.max(n_slots_decode).max(1);
        let pool = KvPool::new(gpu, n_layers, physical, n_ring, n_banks.max(1), page_size, k_row, v_row, n_pages)?;
        let stream = KvStream::new(page_size, n_pages, n_slots, n_slots_decode, kv_size);
        let bus = KvBus::new(n_pages, n_layers, n_ring);
        let copier = KvCopier::new();
        let prev_seen = RefCell::new(vec![0u64; n_pages.div_ceil(64)]);
        Ok(KvRuntime { stream, bus, copier, pool, decode: false, prev_attended: RefCell::new(Vec::new()), prev_seen, last_jobs: Cell::new(0), last_promotes: 0 })
    }

    /// Whether every KV page covering `[0, n_kv)` currently sits in a resident pool slot.
    pub fn all_resident(&self, n_kv: usize) -> bool {
        let n_pages = n_kv.div_ceil(self.stream.page_size);
        n_pages <= self.stream.n_pages() && (0..n_pages).all(|p| self.stream.is_resident(p))
    }

    /// Whether a main-model prefill layer can bypass per-layer mask readback and `layer_table()`
    /// without altering page tables or subsequent decode promotion:
    /// - `il < n_layer` (excludes the MTP draft head, whose `pos_end` can differ).
    /// - `!kv_debug` (preserves per-layer `STRATA_KV_DEBUG` diagnostics).
    /// - `cap_decode >= cap_prefill` (always true in `GpuModel`, checked defensively for direct
    ///   `KvStream::new()` callers), so skipping `prev_attended` append cannot change decode promotion.
    /// - Every page covering `[0, n_kv)` is resident (so `placement_table(n_kv)` already equals
    ///   `layer_table()` with zero streamed pages).
    pub fn can_bypass_prefill_layer(&self, il: usize, n_layer: usize, kv_debug: bool, n_kv: usize) -> bool {
        il < n_layer && !kv_debug && self.stream.cap_decode >= self.stream.cap_prefill && self.all_resident(n_kv)
    }

    /// Before a ubatch that writes `written` cells and attends `attended` (both in `[0, n_kv)`): place the written
    /// pages resident (free slots first, evicting the LRU victim when none is free), find the attended pages that are
    /// not resident (they stream this ubatch), assign their packed ring indices, and queue the copy job when any page
    /// streams. Returns the `(page, slot)` pairs evicted to make room (their K/V write-back to the host store hangs off
    /// the slot, before a written page overwrites it), the `(page, slot)` pairs newly placed that the host store
    /// already holds (re-promoted pages whose prior K/V must be loaded back, via `load_page`), + whether this ubatch
    /// streams. Mirrors `llama_kv_stream::prepare`'s placement + job queue.
    pub fn prepare(&mut self, written: &[usize], attended: &[usize]) -> anyhow::Result<(Vec<(usize, usize)>, Vec<(usize, usize)>, bool)> {
        // Validate both `written` and `attended` before mutating pool state: a cell past the context (>= n_pages *
        // page_size) would error in stream_pages or write out of bounds, but prepare() already evicted/placed pages,
        // leaving the runtime in an inconsistent state if we bail then.
        let bound = self.stream.n_pages() * self.stream.page_size;
        for &cell in written.iter().chain(attended.iter()) {
            anyhow::ensure!(cell < bound,
                "cell {cell} is past the context ({} pages x {} cells/page = {} cells): the ubatch cannot be prepared",
                self.stream.n_pages(), self.stream.page_size, bound);
        }
        let (victims, reloades) = self.stream.prepare(written)?;
        let stream_pages = self.bus.stream_pages(&self.stream, attended)?;
        let jobs = self.bus.assign_ring(&stream_pages)?;
        let streamed = !jobs.is_empty();
        if streamed {
            // A decode ubatch (up to DECODE_MAX_TOKENS written cells) would have the copier prefetch the next one's
            // first layers; that prefetch lands with the threads, so `small` is only recorded here.
            let small = written.len() <= DECODE_MAX_TOKENS;
            self.copier.queue(jobs, small);
        }
        Ok((victims, reloades, streamed))
    }

    /// Write back the evicted victims' K+V from the pool slots into the host store (the eviction write-back), so a
    /// later stream-in of an evicted-and-attended page reads correct bytes instead of zeroed ones. Only the victims the
    /// host store should hold (`saved`: written since they were loaded) are copied ‒ a clean page's slot rows are not
    /// its KV. The synchronous `dtoh` lands them before `stream_copies` queues the stream-ins ‒ the
    /// write-back-before-stream-in ordering the fork gets with the job's `wb` event on the compute stream (a page can be
    /// both evicted + attended in the same ubatch, so its write-back must reach the host store before the stream-in
    /// reads that page). Call between `prepare` (which returns the victims) + `stream_copies`.
    pub fn write_back(&mut self, gpu: &dyn Backend, victims: &[(usize, usize)]) -> anyhow::Result<()> {
        let mut saved: Vec<(usize, usize)> = Vec::new();
        for &(page, slot) in victims {
            if self.stream.is_saved(page) { saved.push((page, slot)); }
        }
        self.pool.write_back(gpu, &saved)
    }

    /// Load the re-promoted pages' KV from the host store back into their pool slots (the counterpart of `write_back`):
    /// a page evicted after a write + re-assigned a pool slot gets its prior K/V restored, so the cells this ubatch
    /// does not rewrite are not the previous occupant's stale rows. The `reloades` list (from `prepare`) already holds
    /// only the saved pages, so this just drives the pool's copy. Call after `write_back` + before the paged attention.
    pub fn load_page(&mut self, gpu: &dyn Backend, reloades: &[(usize, usize)]) -> anyhow::Result<()> {
        self.pool.load_page(gpu, reloades)
    }

    /// Execute the queud copy job(s) on the backend's copy queue: for each layer whose ring slot is free (its previous
    /// reader released it), stream the job's `(page, ring)` pairs host->device into that layer's ring slot; then join
    /// the copy queue so the paged attention, dispatched after this, reads landed data; mark every streamed layer ready.
    /// Mirrors the fork's copier (queue each layer's copies once its slot is released) + publisher (set ready once the
    /// copies land), driven here from the calling thread. Call after `prepare` and before the attention; `release` each
    /// layer after the attention reads its slot.
    ///
    /// The bulk mode: every layer's stream-ins queue at once and the attentions run afterwards, so it overwrites
    /// same-parity layers' pages unless the runtime was built with one bank per layer (`n_layers`). The production
    /// paths (`gpu_model`, Inkling 2) interleave instead — `place` + per-layer `layer_table` with the ping-pong pair —
    /// and this remains for callers that queue whole-ubatch streams up front.
    pub fn stream_copies(&mut self, gpu: &dyn Backend) -> anyhow::Result<()> {
        while let Some(job) = self.copier.next_job() {
            let n_layers = self.bus.n_layers();
            for layer in 0..n_layers {
                if self.copier.can_queue_layer(&self.bus, layer) {
                    self.pool.stream_in(gpu, layer, &job.copies)?;
                    self.bus.set_ready(layer);
                }
            }
            // The copies above are on the copy queue; ops after this see them (GPU-side wait on the copy queue), so the attention
            // reads landed pages without the CPU blocking.
            gpu.copy_join()?;
        }
        Ok(())
    }

    /// Stage C ubatch placement: make the written cells' pages resident (the one residency every layer shares ‒ its
    /// pool slots hold the same pages for all layers), with no streaming of its own. Returns the `(page, slot)` victims
    /// to write back + the `(page, slot)` saved pages to reload; the caller drives `write_back` + `load_page` right
    /// after (before any layer's stream-in reads the host store). This is `prepare` with the attended set = the written
    /// set: nothing streams at placement, the layers' selections stream (or promote) per layer (`layer_table`).
    ///
    /// `decode` picks the resident budget: a decode ubatch (up to `DECODE_MAX_TOKENS` tokens) lifts the active cap
    /// to the decode budget and promotes the previous ubatch's attended cold pages into the extra slots (QSA's
    /// selection moves slowly, so the last token's attended pages are this token's hot set ‒ a page that does not
    /// promote streams through the ring as before, so a selection that jumps stays correct); a prefill keeps the
    /// smaller prefill cap, and the pages a decode warm-up left above it demote here (their write-backs ride the
    /// returned victims), so prefill's residency and streaming stay predictable.
    pub fn place(&mut self, written: &[usize], decode: bool) -> anyhow::Result<(Vec<(usize, usize)>, Vec<(usize, usize)>)> {
        let cap = if decode { self.stream.cap_decode } else { self.stream.cap_prefill };
        // Validate before mutating: a ubatch whose written pages do not fit must not demote or evict anything.
        self.stream.check_written(written, cap)?;
        self.decode = decode;
        self.stream.set_mode(decode);
        let mut victims = self.stream.demote_above(cap, written);
        self.last_promotes = 0;
        // Place the ubatch's written pages first, so a promoted read-warm page can never be chosen as a written
        // page's victim: its reload (host -> slot) would otherwise land in the slot now assigned to another page
        // and its write-back would overwrite the host store before that load.
        let (v2, mut reloades) = self.stream.prepare(written)?;
        victims.extend(v2);
        if decode {
            // Promote the previous ubatch's attended pages into the free slots under the decode cap (drained; the
            // layer loop records this ubatch's fresh cells). Deduplicate in O(1) via `prev_seen` while preserving
            // first-attended page order (also handles callers/tests that populate `prev_attended` directly).
            let prev = std::mem::take(&mut *self.prev_attended.borrow_mut());
            let mut seen = self.prev_seen.borrow_mut();
            seen.fill(0);
            let mut cold: Vec<usize> = Vec::new();
            let n_pages = self.stream.n_pages();
            for &cell in &prev {
                let pg = self.stream.page_of(cell);
                if pg < n_pages {
                    let w = pg >> 6;
                    let bit = 1u64 << (pg & 63);
                    if (seen[w] & bit) == 0 {
                        seen[w] |= bit;
                        cold.push(pg);
                    }
                }
            }
            seen.fill(0);
            drop(seen);
            if !cold.is_empty() {
                let promoted = self.stream.promote(&cold);
                self.last_promotes = promoted.len();
                reloades.extend(promoted);
            }
        } else {
            self.prev_attended.borrow_mut().clear();
            self.prev_seen.borrow_mut().fill(0);
        }
        Ok((victims, reloades))
    }

    /// The placement-only page table: the resident pages' pool slots, every other page absent (`i32::MIN`). What a
    /// layer's `kv_store` reads before its selection streams anything: the store writes only the ubatch's cells, whose
    /// pages `place` made resident, so their entries are current slots here (the previous ubatch's table could carry
    /// stale slots). The layer's attention reads the full table (`layer_table`) uploaded after its selection.
    pub fn placement_table(&self, n_kv: usize) -> Vec<i32> {
        let n_pages = (n_kv + self.stream.page_size - 1) / self.stream.page_size;
        (0..n_pages).map(|p| if self.stream.is_resident(p) { self.stream.slot_of(p) } else { i32::MIN }).collect()
    }

    /// Stage C per-layer coordination: the pages of `attended` (the layer's selected cells, the written cells, the
    /// window tail) that are not resident stream host->device into the shared ring slab at indices packed from 0 for
    /// this layer's own stream set (the previous layer's attention has read the slab by the time these copies land), and
    /// the page table that layer's attention reads is returned: a resident page's entry is its pool slot (>= 0), one of
    /// this layer's streamed pages `-1 - ring` (< 0), a page neither `i32::MIN`. The copies queue on the backend's copy
    /// queue and are joined, so the attention dispatched after this reads landed pages. Errors when more pages need to
    /// stream than the ring slot holds. `n_kv` sizes the table (pages `[0, n_kv)`). Read-only bookkeeping (the
    /// placement landed in `place`), so the layer loops call it from `&self`; it records the attended cells for
    /// the next `place`'s decode promotion.
    pub fn layer_table(&self, gpu: &dyn Backend, pl: usize, attended: &[usize], n_kv: usize) -> anyhow::Result<Vec<i32>> {
        let page_size = self.stream.page_size;
        let n_pages = n_kv.div_ceil(page_size);
        let max_pages = self.stream.n_pages();
        // Record this ubatch's attended pages for the next `place`'s decode promotion (the deduplicated union
        // across layers as representative cells `p * page_size`, preserving exact first-attended page order),
        // and collect this layer's non-resident streamed pages at packed ring indices in the same single pass.
        let mut prev = self.prev_attended.borrow_mut();
        let mut seen = self.prev_seen.borrow_mut();
        // Rebuild the transient scratch bitmap from the compact `prev_attended` list so any external
        // mutation to the public field (including same-length element replacement) cannot desynchronize it.
        seen.fill(0);
        for &cell in prev.iter() {
            let p = self.stream.page_of(cell);
            if p < max_pages {
                seen[p >> 6] |= 1u64 << (p & 63);
            }
        }
        let mut ring_of: Vec<i32> = vec![-1; n_pages];
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        for &cell in attended {
            let p = self.stream.page_of(cell);
            if p < max_pages {
                let w = p >> 6;
                let bit = 1u64 << (p & 63);
                if (seen[w] & bit) == 0 {
                    seen[w] |= bit;
                    prev.push(p * page_size);
                }
            }
            if p < n_pages && !self.stream.is_resident(p) && ring_of[p] < 0 {
                let idx = jobs.len();
                ring_of[p] = idx as i32;
                jobs.push((p, idx));
            }
        }
        drop(seen);
        drop(prev);
        anyhow::ensure!(jobs.len() <= self.pool.layout.n_ring,
            "layer {pl} streams {} pages but the shared ring holds {}: raise --kv-resident-mib or narrow the selection",
            jobs.len(), self.pool.layout.n_ring);
        self.last_jobs.set(jobs.len());
        if !jobs.is_empty() { self.pool.stream_in(gpu, pl, &jobs)?; }
        // GPU-side wait: this layer's attention (dispatched after this) sees the copies when it runs, and the host
        // proceeds to the next layer's dispatches meanwhile ‒ no CPU stall between the stream-in and the attention.
        // With no jobs queued, leave any unrelated copy queue work alone.
        if !jobs.is_empty() { gpu.copy_join()?; }
        let mut table: Vec<i32> = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            table.push(if self.stream.is_resident(p) { self.stream.slot_of(p) } else if ring_of[p] >= 0 { -1 - ring_of[p] } else { i32::MIN });
        }
        if std::env::var_os("STRATA_KV_DEBUG").is_some() {
            let resident = table.iter().filter(|&&e| e >= 0).count();
            let absent = table.iter().filter(|&&e| e == i32::MIN).count();
            // Every attended cell's page must resolve (resident or streamed): a MIN entry under an attended cell
            // would clamp to ring page 0 in kv_resolve and read the wrong rows.
            let uncovered = attended.iter().filter(|&&c| (c as usize) < n_kv && table[c / self.stream.page_size] == i32::MIN).count();
            crate::say!("kvdbg layer {pl}: attended {} cells, streamed {} pages, table: {resident} resident, {absent} absent, {uncovered} uncovered, head {:?}",
                attended.len(), jobs.len(), &table[..table.len().min(8)]);
            debug_assert_eq!(uncovered, 0, "an attended cell's page is absent from layer {pl}'s table");
        }
        Ok(table)
    }

    /// The page table the paged kernels read: one I32 per page in `[0, n_kv)`. A resident page's entry is its pool slot
    /// (>= 0); a streamed page's is `-1 - ring` (< 0); a page that is neither (not attended, not resident) is
    /// `i32::MIN`. The same table serves every layer (the fork's `set_input_pages` copies it across layers).
    pub fn page_table(&self, n_kv: usize) -> Vec<i32> {
        self.bus.page_table(&self.stream, n_kv)
    }

    /// Release `layer`'s ring slot after the attention read it: the slot is free (consumed) for the copier to refill
    /// for a later ubatch.
    pub fn release(&mut self, layer: usize) { self.bus.set_consumed(layer); }

    /// Whether the current ubatch attends pages that stream (its attention waits for `stream_copies`).
    pub fn synced(&self) -> bool { self.bus.synced() }

    /// Forget every page + the ring state (the cache was cleared): the pool empties, every slot is free, no page streams.
    pub fn clear(&mut self) {
        self.stream.clear();
        self.bus.clear();
        self.copier.clear();
        self.prev_attended.borrow_mut().clear();
        self.prev_seen.borrow_mut().fill(0);
        self.last_jobs.set(0);
        self.last_promotes = 0;
        self.decode = false;
    }
}

/// Extract distinct attended KV pages in `[0, n_kv)` as representative cells (`page * page_size`)
/// in exact `(row, word, bit)` first-attended order from a QSA prefill block mask (`QSA_POOL = 4`
/// cells per bit, 32 bits = 128 cells per `u32` word), followed by the written chunk `[pos, n_kv)`
/// and optional sliding-window tail `[n_kv.saturating_sub(win), n_kv)`.
pub(crate) fn qsa_mask_attended_pages(
    raw: &[u8],
    t: usize,
    mw: usize,
    pos: usize,
    n_kv: usize,
    win: usize,
    page_size: usize,
) -> Vec<usize> {
    if n_kv == 0 || page_size == 0 {
        return Vec::new();
    }
    let n_pages = n_kv.div_ceil(page_size);
    let mut seen = vec![0u64; n_pages.div_ceil(64)];
    let mut out = Vec::with_capacity(n_pages.min(256));
    #[inline]
    fn mark(p: usize, n_pages: usize, page_size: usize, seen: &mut [u64], out: &mut Vec<usize>) -> bool {
        if p < n_pages {
            let w = p >> 6;
            let bit = 1u64 << (p & 63);
            if (seen[w] & bit) == 0 {
                seen[w] |= bit;
                out.push(p * page_size);
                return out.len() == n_pages;
            }
        }
        false
    }

    // Each QSA mask bit covers 4 cells (QSA_POOL = 4), so each u32 word covers 128 cells.
    // Words at or past `n_kv.div_ceil(128)` have `4 * blk >= n_kv` and yield no cells.
    let n_valid_blks = n_kv.div_ceil(4);
    let active_mw = mw.min(n_valid_blks.div_ceil(32));
    if active_mw > 0 {
        let last_w = active_mw - 1;
        let last_rem = n_valid_blks.saturating_sub(last_w * 32);
        let last_mask: u32 = if last_rem >= 32 { u32::MAX } else { (1u32 << last_rem) - 1 };
        if page_size % 128 == 0 {
            let words_per_page = page_size / 128;
            'rows_aligned: for r in 0..t {
                let row_off = 4 * r * mw;
                for w in 0..active_mw {
                    let at = row_off + 4 * w;
                    let mut word = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
                    if w == last_w {
                        word &= last_mask;
                    }
                    if word != 0 && mark(w / words_per_page, n_pages, page_size, &mut seen, &mut out) {
                        break 'rows_aligned;
                    }
                }
            }
        } else {
            'rows_general: for r in 0..t {
                let row_off = 4 * r * mw;
                for w in 0..active_mw {
                    let at = row_off + 4 * w;
                    let mut word = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
                    if w == last_w {
                        word &= last_mask;
                    }
                    while word != 0 {
                        let blk = w * 32 + word.trailing_zeros() as usize;
                        word &= word - 1;
                        let c0 = 4 * blk;
                        let c1 = (c0 + 4).min(n_kv);
                        for p in (c0 / page_size)..=((c1 - 1) / page_size) {
                            if mark(p, n_pages, page_size, &mut seen, &mut out) {
                                break 'rows_general;
                            }
                        }
                    }
                }
            }
        }
    }

    if out.len() < n_pages && pos < n_kv {
        for p in (pos / page_size)..=((n_kv - 1) / page_size) {
            if mark(p, n_pages, page_size, &mut seen, &mut out) {
                break;
            }
        }
    }
    if out.len() < n_pages && win > 0 {
        let w0 = n_kv.saturating_sub(win);
        for p in (w0 / page_size)..=((n_kv - 1) / page_size) {
            if mark(p, n_pages, page_size, &mut seen, &mut out) {
                break;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Buf, GpuTensor};
    use crate::quant::GgmlType;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    /// Minimal CPU-only Backend stub recording pool/ring transfers for deterministic KvRuntime unit tests.
    struct StubKvBackend {
        next_addr: AtomicU64,
        htod_ops: Mutex<Vec<(u64, usize)>>,
        dtoh_ops: Mutex<Vec<(u64, usize)>>,
        copy_joins: AtomicU64,
    }

    impl StubKvBackend {
        fn new() -> Self {
            Self {
                next_addr: AtomicU64::new(0x10000),
                htod_ops: Mutex::new(Vec::new()),
                dtoh_ops: Mutex::new(Vec::new()),
                copy_joins: AtomicU64::new(0),
            }
        }
        fn take_joins(&self) -> u64 {
            self.copy_joins.swap(0, Ordering::Relaxed)
        }
        fn take_htod(&self) -> Vec<(u64, usize)> {
            std::mem::take(&mut *self.htod_ops.lock().unwrap())
        }
    }

    impl Backend for StubKvBackend {
        fn name(&self) -> &'static str { "stub_kv" }
        fn device(&self) -> String { "stub_kv".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            let addr = self.next_addr.fetch_add((len as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok(Buf::new(addr, len, ()))
        }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            self.htod_ops.lock().unwrap().push((dst.addr() + off as u64, src.len()));
            Ok(())
        }
        fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
            dst.fill(0);
            self.dtoh_ops.lock().unwrap().push((src.addr() + off as u64, dst.len()));
            Ok(())
        }
        fn dtod(&self, _src: &Buf, _src_off: usize, _dst: &Buf, _dst_off: usize, _bytes: usize) -> anyhow::Result<()> { Ok(()) }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((4 << 30, 8 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn copy_beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn copy_join(&self) -> anyhow::Result<()> {
            self.copy_joins.fetch_add(1, Ordering::Relaxed);
            Ok(())
        }
        fn graph(&self, _key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let mut v = vec![0u32; words.max(1)].into_boxed_slice();
            let ptr = v.as_mut_ptr();
            let addr = self.next_addr.fetch_add(((words.max(1) * 4) as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok((Buf::new(addr, words.max(1) * 4, v), ptr))
        }
        fn kv_words(&self, n: usize, _hd: usize) -> usize { n }
        fn kv_rows(&self) -> bool { true }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemv(&self, _w: &GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    /// Reference implementation of the original `prefill.rs` QSA mask bit-loop + page deduplication.
    fn reference_qsa_pages(raw: &[u8], t: usize, mw: usize, pos: usize, n_kv: usize, win: usize, page_size: usize) -> Vec<usize> {
        let mut attended: Vec<usize> = Vec::new();
        for r in 0..t {
            for w in 0..mw {
                let at = 4 * (r * mw + w);
                let mut word = u32::from_le_bytes(raw[at..at + 4].try_into().unwrap());
                while word != 0 {
                    let blk = w * 32 + word.trailing_zeros() as usize;
                    word &= word - 1;
                    attended.extend(4 * blk..(4 * blk + 4).min(n_kv));
                }
            }
        }
        attended.extend(pos..n_kv);
        if win > 0 {
            attended.extend(n_kv.saturating_sub(win)..n_kv);
        }
        let mut pages = Vec::new();
        for cell in attended {
            let p = cell / page_size;
            if !pages.contains(&p) {
                pages.push(p);
            }
        }
        pages
    }

    /// Reference model of upstream `KvRuntime` before PR A (unoptimized `extend_from_slice` + `Vec::contains`).
    struct RefRuntime {
        stream: KvStream,
        prev_attended: Vec<usize>,
        last_jobs: usize,
        last_promotes: usize,
    }

    impl RefRuntime {
        fn new(page_size: usize, n_pages: usize, cap_prefill: usize, cap_decode: usize) -> Self {
            Self {
                stream: KvStream::new(page_size, n_pages, cap_prefill, cap_decode, 128),
                prev_attended: Vec::new(),
                last_jobs: 0,
                last_promotes: 0,
            }
        }
        fn place(&mut self, written: &[usize], decode: bool) -> anyhow::Result<(Vec<(usize, usize)>, Vec<(usize, usize)>)> {
            let cap = if decode { self.stream.cap_decode } else { self.stream.cap_prefill };
            self.stream.check_written(written, cap)?;
            self.stream.set_mode(decode);
            let mut victims = self.stream.demote_above(cap, written);
            self.last_promotes = 0;
            let (v2, mut reloades) = self.stream.prepare(written)?;
            victims.extend(v2);
            if decode {
                let prev = std::mem::take(&mut self.prev_attended);
                let mut cold = Vec::new();
                let n_pages = self.stream.n_pages();
                for &cell in &prev {
                    let pg = self.stream.page_of(cell);
                    if pg < n_pages && !cold.contains(&pg) {
                        cold.push(pg);
                    }
                }
                if !cold.is_empty() {
                    let promoted = self.stream.promote(&cold);
                    self.last_promotes = promoted.len();
                    reloades.extend(promoted);
                }
            } else {
                self.prev_attended.clear();
            }
            Ok((victims, reloades))
        }
        fn layer_table(&mut self, attended: &[usize], n_kv: usize) -> (Vec<i32>, Vec<(usize, usize)>) {
            let n_pages = n_kv.div_ceil(self.stream.page_size);
            self.prev_attended.extend_from_slice(attended);
            let mut ring_of = vec![-1i32; n_pages];
            let mut jobs = Vec::new();
            for &cell in attended {
                let p = self.stream.page_of(cell);
                if p < n_pages && !self.stream.is_resident(p) && ring_of[p] < 0 {
                    let idx = jobs.len();
                    ring_of[p] = idx as i32;
                    jobs.push((p, idx));
                }
            }
            self.last_jobs = jobs.len();
            let table = (0..n_pages)
                .map(|p| if self.stream.is_resident(p) { self.stream.slot_of(p) } else if ring_of[p] >= 0 { -1 - ring_of[p] } else { i32::MIN })
                .collect();
            (table, jobs)
        }
        fn clear(&mut self) {
            self.stream.clear();
            self.prev_attended.clear();
            self.last_jobs = 0;
            self.last_promotes = 0;
        }
    }

    fn lcg(state: &mut u64) -> u64 {
        *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *state
    }

    #[test]
    fn qsa_mask_attended_pages_matches_reference_on_boundaries_and_random_masks() {
        // Explicit boundary context lengths around 128-cell word and 256-cell page boundaries,
        // including masks with trailing out-of-range bits set to 1 in the last active word AND inactive words.
        for &page_size in &[1usize, 3, 4, 32, 64, 128, 192, 256, 300, 512] {
            for &n_kv in &[1usize, 4, 127, 128, 129, 255, 256, 257, 511, 512, 513] {
                let mw = n_kv.div_ceil(128) + 3; // extra trailing words past n_kv
                for &(t, pos, win) in &[
                    (1, n_kv.saturating_sub(1), 0),
                    (3, n_kv.saturating_sub(2), 0),
                    (4, 0, 64),
                    (2, n_kv.saturating_sub(1), n_kv + 50),
                ] {
                    // Case A: only trailing out-of-range bits set in last active word & beyond (must yield 0 mask pages)
                    let mut raw_trail = vec![0u8; 4 * t * mw];
                    let n_valid_blks = n_kv.div_ceil(4);
                    let active_mw = n_valid_blks.div_ceil(32);
                    let last_w = active_mw - 1;
                    let rem = n_valid_blks - last_w * 32;
                    let invalid_bits: u32 = if rem >= 32 { 0 } else { !((1u32 << rem) - 1) };
                    for r in 0..t {
                        raw_trail[4 * (r * mw + last_w)..4 * (r * mw + last_w) + 4]
                            .copy_from_slice(&invalid_bits.to_le_bytes());
                        for w in active_mw..mw {
                            raw_trail[4 * (r * mw + w)..4 * (r * mw + w) + 4]
                                .copy_from_slice(&u32::MAX.to_le_bytes());
                        }
                    }
                    let got = qsa_mask_attended_pages(&raw_trail, t, mw, pos, n_kv, win, page_size);
                    let got_pages: Vec<usize> = got.iter().map(|&c| c / page_size).collect();
                    let want_pages = reference_qsa_pages(&raw_trail, t, mw, pos, n_kv, win, page_size);
                    assert_eq!(got_pages, want_pages, "trailing-bits mismatch ps={page_size} n_kv={n_kv} pos={pos} win={win}");
                    assert!(got.iter().all(|&c| c < n_kv && c % page_size == 0));

                    // Case B: dense all-ones mask (triggers early-exit saturation)
                    let raw_all = vec![0xFFu8; 4 * t * mw];
                    let got2 = qsa_mask_attended_pages(&raw_all, t, mw, pos, n_kv, win, page_size);
                    let got2_pages: Vec<usize> = got2.iter().map(|&c| c / page_size).collect();
                    let want2_pages = reference_qsa_pages(&raw_all, t, mw, pos, n_kv, win, page_size);
                    assert_eq!(got2_pages, want2_pages, "dense mismatch ps={page_size} n_kv={n_kv}");
                }
            }
        }

        // Randomized sparse/mixed order-preservation checks (including reverse visitation order across rows)
        let mut seed = 0x5EED_CAFE_1234_5678u64;
        for case in 0..160 {
            let page_size = if case % 3 == 0 { 256 } else if case % 3 == 1 { 128 } else { 192 };
            let n_kv = 1 + (lcg(&mut seed) as usize % 2048);
            let t = 1 + (lcg(&mut seed) as usize % 12);
            let mw = n_kv.div_ceil(128) + (lcg(&mut seed) as usize % 5);
            let pos = lcg(&mut seed) as usize % n_kv;
            let win = if case % 4 == 0 { 1 + (lcg(&mut seed) as usize % (n_kv + 300)) } else { 0 };
            let mut raw = vec![0u8; 4 * t * mw];
            for r in 0..t {
                for w in 0..mw {
                    let v = lcg(&mut seed);
                    // Sparse ~12% non-zero words so rows visit distinct pages in non-trivial order
                    let word: u32 = if (v & 7) == 0 { (v >> 16) as u32 } else { 0 };
                    raw[4 * (r * mw + w)..4 * (r * mw + w) + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
            let got = qsa_mask_attended_pages(&raw, t, mw, pos, n_kv, win, page_size);
            let got_pages: Vec<usize> = got.iter().map(|&c| c / page_size).collect();
            let want_pages = reference_qsa_pages(&raw, t, mw, pos, n_kv, win, page_size);
            assert_eq!(got_pages, want_pages, "random case {case} ps={page_size} n_kv={n_kv} mw={mw} pos={pos} win={win}");
        }
    }

    #[test]
    fn prev_attended_dedup_preserves_order_bounds_size_and_handles_external_mutation() {
        let gpu = StubKvBackend::new();
        let page_size = 256;
        let n_pages = 8;
        let mut rt = KvRuntime::new(&gpu, 3, 2, 6, 8, 2, page_size, 64, 64, n_pages, 128).unwrap();
        // Place pages 0..2 resident, then evict pages 0, 1 by writing pages 2, 3 (so 0, 1 are saved on host)
        let _ = rt.place(&(0..2 * page_size).collect::<Vec<_>>(), false).unwrap();
        let _ = rt.place(&(2 * page_size..4 * page_size).collect::<Vec<_>>(), false).unwrap();
        assert!(!rt.stream.is_resident(0) && !rt.stream.is_resident(1));
        assert!(rt.stream.is_saved(0) && rt.stream.is_saved(1));

        // Layer 0 attends page 1 (many duplicate cells), then page 2; Layer 1 attends page 1, page 0 (duplicates), page 3.
        let l0_att: Vec<usize> = (256..512).chain(512..768).chain(256..300).collect();
        let l1_att: Vec<usize> = (300..400).chain(0..256).chain(768..1024).collect();
        let t0 = rt.layer_table(&gpu, 0, &l0_att, 4 * page_size).unwrap();
        let t1 = rt.layer_table(&gpu, 1, &l1_att, 4 * page_size).unwrap();
        assert!(t0[1] < 0 && t0[0] == i32::MIN);
        assert!(t1[1] < 0 && t1[0] < 0 && t1[1] == -1 && t1[0] == -2);

        // prev_attended is deduplicated across layers in exact first-attended order: [page 1, page 2, page 0, page 3]
        let recorded_pages: Vec<usize> = rt.prev_attended.borrow().iter().map(|&c| c / page_size).collect();
        assert_eq!(recorded_pages, vec![1, 2, 0, 3]);
        assert!(rt.prev_attended.borrow().len() <= n_pages);

        // External clear, truncate, and same-length replacement followed by layer_table must never desync
        rt.prev_attended.borrow_mut().clear();
        let _ = rt.layer_table(&gpu, 2, &[0, 5, 256, 260], 4 * page_size).unwrap();
        let after_ext_clear: Vec<usize> = rt.prev_attended.borrow().iter().map(|&c| c / page_size).collect();
        assert_eq!(after_ext_clear, vec![0, 1]);
        rt.prev_attended.borrow_mut().truncate(1);
        let _ = rt.layer_table(&gpu, 2, &[260, 0], 4 * page_size).unwrap();
        let after_ext_trunc: Vec<usize> = rt.prev_attended.borrow().iter().map(|&c| c / page_size).collect();
        assert_eq!(after_ext_trunc, vec![0, 1]);

        // Same-length external replacement: layer records page 0 -> [0], caller replaces element 0 with
        // page 1 (256), next layer attends page 0 again -> must record [256, 0] and promote [1, 0].
        rt.prev_attended.borrow_mut().clear();
        let _ = rt.layer_table(&gpu, 0, &[0], 4 * page_size).unwrap();
        assert_eq!(*rt.prev_attended.borrow(), vec![0]);
        rt.prev_attended.borrow_mut()[0] = page_size;
        let _ = rt.layer_table(&gpu, 1, &[0], 4 * page_size).unwrap();
        let after_same_len: Vec<usize> = rt.prev_attended.borrow().iter().map(|&c| c / page_size).collect();
        assert_eq!(after_same_len, vec![1, 0]);

        // Decode promotion must promote page 1 before page 0 (matching recorded order after replacement)
        let (_, reloades) = rt.place(&[2 * page_size], true).unwrap();
        assert_eq!(rt.last_promotes, 2);
        assert_eq!(reloades.iter().map(|&(p, _)| p).collect::<Vec<_>>(), vec![1, 0]);

        // External direct write with duplicates into pub prev_attended still deduplicates in O(1) in place()
        let _ = rt.place(&(4 * page_size..6 * page_size).collect::<Vec<_>>(), false).unwrap();
        *rt.prev_attended.borrow_mut() = vec![300, 301, 10, 11, 302, 12]; // pages 1, 0 with duplicates
        let (_, rel2) = rt.place(&[4 * page_size], true).unwrap();
        assert_eq!(rel2.iter().map(|&(p, _)| p).collect::<Vec<_>>(), vec![1, 0]);
    }

    #[test]
    fn equal_budget_resident_bypass_crossing_first_eviction_matches_reference() {
        let gpu = StubKvBackend::new();
        let page_size = 256;
        let n_pages = 10;
        let n_layers = 2;
        let mut rt = KvRuntime::new(&gpu, n_layers, 4, 4, 10, 2, page_size, 64, 64, n_pages, 128).unwrap();
        let mut rr = RefRuntime::new(page_size, n_pages, 4, 4);

        // Prefill chunks of 512 tokens (2 pages each):
        // Chunk 0 (0..512, 2 pages): resident bypass
        // Chunk 1 (512..1024, 4 pages): resident bypass (pool now full at 4/4)
        // Chunk 2 (1024..1536, 6 pages): crosses first eviction! (pages 0, 1 evicted -> non-resident path)
        for chunk in 0..3 {
            let pos = chunk * 512;
            let n_kv = pos + 512;
            let written: Vec<usize> = (pos..n_kv).collect();
            let (v_got, r_got) = rt.place(&written, false).unwrap();
            let (v_ref, r_ref) = rr.place(&written, false).unwrap();
            assert_eq!(v_got, v_ref, "chunk {chunk} victims");
            assert_eq!(r_got, r_ref, "chunk {chunk} reloades");
            rt.write_back(&gpu, &v_got).unwrap();
            rt.load_page(&gpu, &r_got).unwrap();

            let bypass = rt.can_bypass_prefill_layer(0, n_layers, false, n_kv);
            assert_eq!(bypass, chunk < 2, "chunk {chunk} bypass eligibility");
            for pl in 0..n_layers {
                // Sparse pattern hitting earlier pages in non-trivial order
                let raw_att: Vec<usize> = if pl == 0 {
                    (0..16).chain(256..272).chain(pos..n_kv).collect()
                } else {
                    (256..272).chain(0..16).chain(pos..n_kv).collect()
                };
                let (tbl_ref, _jobs_ref) = rr.layer_table(&raw_att, n_kv);
                let tbl_got = if bypass {
                    rt.last_jobs.set(0);
                    rt.placement_table(n_kv)
                } else {
                    rt.layer_table(&gpu, pl, &raw_att, n_kv).unwrap()
                };
                assert_eq!(tbl_got, tbl_ref, "chunk {chunk} layer {pl} page table");
                assert_eq!(rt.last_jobs.get(), rr.last_jobs, "chunk {chunk} layer {pl} last_jobs");
            }
            if bypass {
                assert_eq!(gpu.take_joins(), 0, "bypassed chunk must not touch copy queue");
                assert!(gpu.take_htod().is_empty());
            } else {
                assert_eq!(gpu.take_joins(), n_layers as u64);
                let _ = gpu.take_htod();
            }
        }

        // Transition into decode steps right after crossing eviction
        for step in 0..3 {
            let pos = 1536 + step;
            let n_kv = pos + 1;
            let (v_got, r_got) = rt.place(&[pos], true).unwrap();
            let (v_ref, r_ref) = rr.place(&[pos], true).unwrap();
            assert_eq!(v_got, v_ref, "decode step {step} victims");
            assert_eq!(r_got, r_ref, "decode step {step} reloades");
            assert_eq!(rt.last_promotes, rr.last_promotes);
            for pl in 0..n_layers {
                let att: Vec<usize> = vec![10, 260, pos];
                let (tbl_ref, _) = rr.layer_table(&att, n_kv);
                let tbl_got = rt.layer_table(&gpu, pl, &att, n_kv).unwrap();
                assert_eq!(tbl_got, tbl_ref, "decode step {step} layer {pl} table");
                assert_eq!(rt.last_jobs.get(), rr.last_jobs);
            }
        }
    }

    #[test]
    fn larger_decode_budget_promotion_and_prefill_demotion_matches_reference() {
        let gpu = StubKvBackend::new();
        let page_size = 256;
        let n_pages = 10;
        let n_layers = 2;
        // Prefill cap = 3 slots, decode cap = 5 slots (2 extra warm-up slots during decode)
        let mut rt = KvRuntime::new(&gpu, n_layers, 3, 5, 10, 2, page_size, 64, 64, n_pages, 128).unwrap();
        let mut rr = RefRuntime::new(page_size, n_pages, 3, 5);

        // Chunk 0 (0..768, 3 pages): fully resident bypass
        let w0: Vec<usize> = (0..768).collect();
        assert_eq!(rt.place(&w0, false).unwrap(), rr.place(&w0, false).unwrap());
        assert!(rt.can_bypass_prefill_layer(0, n_layers, false, 768));
        for _pl in 0..n_layers {
            let (tref, _) = rr.layer_table(&w0, 768);
            rt.last_jobs.set(0);
            assert_eq!(rt.placement_table(768), tref);
        }

        // Chunk 1 (768..1280, pages 3,4): evicts pages 0, 1 under cap_prefill=3 -> non-resident path
        let w1: Vec<usize> = (768..1280).collect();
        let (v1, r1) = rt.place(&w1, false).unwrap();
        let (v1r, r1r) = rr.place(&w1, false).unwrap();
        assert_eq!((v1, r1), (v1r, r1r));
        assert!(!rt.can_bypass_prefill_layer(0, n_layers, false, 1280));
        // Layer 0 attends page 1 before page 0; Layer 1 attends page 0 before page 1
        // First-attended order across layers must be [1, 0, ...]
        let att0: Vec<usize> = (256..270).chain(0..16).chain(768..1280).collect();
        let att1: Vec<usize> = (0..16).chain(256..270).chain(768..1280).collect();
        for (pl, att) in [(0, &att0), (1, &att1)] {
            let (tref, _) = rr.layer_table(att, 1280);
            let tgot = rt.layer_table(&gpu, pl, att, 1280).unwrap();
            assert_eq!(tgot, tref);
            assert_eq!(rt.last_jobs.get(), rr.last_jobs);
        }

        // Decode step 0 (writes cell 1279 in resident page 4): cap_decode=5 promotes pages [1, 0] into slots 3, 4!
        let (vd, rd) = rt.place(&[1279], true).unwrap();
        let (vdr, rdr) = rr.place(&[1279], true).unwrap();
        assert_eq!(vd, vdr);
        assert_eq!(rd, rdr);
        assert_eq!(rt.last_promotes, 2);
        assert_eq!(rd.iter().map(|&(p, _)| p).collect::<Vec<_>>(), vec![1, 0]);
        for p in 0..5 {
            assert_eq!(rt.stream.slot_of(p), rr.stream.slot_of(p));
        }

        // Next turn prefill (writes cells 1280..1536, page 5): cap shrinks 5 -> 3, demoting warm-up slots 3, 4!
        let w2: Vec<usize> = (1280..1536).collect();
        let (v2, r2) = rt.place(&w2, false).unwrap();
        let (v2r, r2r) = rr.place(&w2, false).unwrap();
        assert_eq!(v2, v2r, "demotion + eviction victims must match reference exactly");
        assert_eq!(r2, r2r);
        assert!(v2.len() >= 2, "must demote the two decode warm-up slots above cap_prefill");
        for p in 0..6 {
            assert_eq!(rt.stream.slot_of(p), rr.stream.slot_of(p));
        }
    }

    #[test]
    fn mixed_card_residency_conservative_budget_and_mtp_exclusion() {
        let gpu = StubKvBackend::new();
        let page_size = 256;
        // Card 0 has 8 resident slots (fully resident at 1024 tok); Card 1 has 2 slots (evicts at 1024 tok).
        let mut card0 = KvRuntime::new(&gpu, 2, 8, 8, 8, 2, page_size, 64, 64, 8, 128).unwrap();
        let mut card1 = KvRuntime::new(&gpu, 3, 2, 2, 8, 2, page_size, 64, 64, 8, 128).unwrap();
        let written: Vec<usize> = (0..512).collect();
        card0.place(&written, false).unwrap();
        card1.place(&written, false).unwrap();
        let n_layer = 40usize;
        assert!(card0.can_bypass_prefill_layer(0, n_layer, false, 512));
        assert!(card1.can_bypass_prefill_layer(0, n_layer, false, 512));

        let written2: Vec<usize> = (512..1024).collect();
        let (v0, _) = card0.place(&written2, false).unwrap();
        let (v1, _) = card1.place(&written2, false).unwrap();
        assert!(v0.is_empty() && !v1.is_empty());
        assert!(card0.can_bypass_prefill_layer(0, n_layer, false, 1024), "card 0 stays fully resident and eligible for bypass");
        assert!(!card1.can_bypass_prefill_layer(0, n_layer, false, 1024), "card 1 evicted pages and must NOT bypass");

        // Conservative guard: if a low-level caller constructs cap_decode < cap_prefill, bypass is refused.
        let mut shrunk = KvRuntime::new(&gpu, 1, 4, 2, 4, 2, page_size, 64, 64, 8, 128).unwrap();
        shrunk.place(&(0..512).collect::<Vec<_>>(), false).unwrap();
        assert!(shrunk.all_resident(512));
        assert!(!shrunk.can_bypass_prefill_layer(0, n_layer, false, 512), "cap_decode < cap_prefill must not bypass");

        // Production MTP and STRATA_KV_DEBUG exclusion checks via `can_bypass_prefill_layer` directly.
        assert!(card0.can_bypass_prefill_layer(0, n_layer, false, 1024));
        assert!(card0.can_bypass_prefill_layer(n_layer - 1, n_layer, false, 1024));
        assert!(!card0.can_bypass_prefill_layer(n_layer, n_layer, false, 1024), "MTP head layer must not bypass");
        assert!(!card0.can_bypass_prefill_layer(0, n_layer, true, 1024), "STRATA_KV_DEBUG must disable bypass");
    }

    #[test]
    fn inkling2_full_attention_pattern_and_reset_reused_conversation() {
        // Inkling 2 calls `layer_table(be, pl, &(0..n_pages).map(|p| p * page_size).collect(), n_kv)`
        // across all full-attention layers during prefill and decode. Verify exact parity + clear() reset.
        let gpu = StubKvBackend::new();
        let page_size = 256;
        let n_pages = 8;
        let n_layers = 4;
        let mut rt = KvRuntime::new(&gpu, n_layers, 3, 4, 8, 2, page_size, 64, 64, n_pages, 128).unwrap();
        let mut rr = RefRuntime::new(page_size, n_pages, 3, 4);

        // Conversation 1: prefill 5 pages (evicts 0, 1; leaves page 4 partially filled) + decode
        for chunk in [0..512usize, 512..1024, 1024..1270] {
            let n_kv = chunk.end;
            let w: Vec<usize> = chunk.collect();
            assert_eq!(rt.place(&w, false).unwrap(), rr.place(&w, false).unwrap());
            let att: Vec<usize> = (0..n_kv.div_ceil(page_size)).map(|p| p * page_size).collect();
            for pl in 0..n_layers {
                let (tref, _) = rr.layer_table(&att, n_kv);
                let tgot = rt.layer_table(&gpu, pl, &att, n_kv).unwrap();
                assert_eq!(tgot, tref);
            }
            assert_eq!(rt.prev_attended.borrow().len(), n_kv.div_ceil(page_size));
        }
        // Decode step writes cell 1270 on already-resident page 4, leaving slot 3 free to promote page 0.
        let (vd, rd) = rt.place(&[1270], true).unwrap();
        let (vdr, rdr) = rr.place(&[1270], true).unwrap();
        assert_eq!((vd, rd), (vdr, rdr));
        assert_eq!(rt.last_promotes, 1);
        assert_eq!(rt.last_promotes, rr.last_promotes);

        // Reset and run a shorter conversation (2 pages): no stale pages or stale prev_seen bits
        rt.clear();
        rr.clear();
        assert!(rt.prev_attended.borrow().is_empty());
        assert!(!rt.all_resident(512));
        let w_short: Vec<usize> = (0..512).collect();
        assert_eq!(rt.place(&w_short, false).unwrap(), rr.place(&w_short, false).unwrap());
        assert!(rt.all_resident(512));
        let att_short: Vec<usize> = (0..2).map(|p| p * page_size).collect();
        for pl in 0..n_layers {
            let (tref, _) = rr.layer_table(&att_short, 512);
            let tgot = rt.layer_table(&gpu, pl, &att_short, 512).unwrap();
            assert_eq!(tgot, tref);
        }
        assert_eq!(rt.prev_attended.borrow().len(), 2);
        let (vd2, rd2) = rt.place(&[512], true).unwrap();
        let (vdr2, rdr2) = rr.place(&[512], true).unwrap();
        assert_eq!((vd2, rd2), (vdr2, rdr2));
        assert_eq!(rt.last_promotes, 0);
    }
}
