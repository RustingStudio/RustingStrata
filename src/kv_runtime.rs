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
        Ok(KvRuntime { stream, bus, copier, pool, decode: false, prev_attended: RefCell::new(Vec::new()), last_jobs: Cell::new(0), last_promotes: 0 })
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
            // layer loop records this ubatch's fresh cells).
            let prev = std::mem::take(&mut *self.prev_attended.borrow_mut());
            let mut cold: Vec<usize> = Vec::new();
            let n_pages = self.stream.n_pages();
            for &cell in &prev {
                let pg = self.stream.page_of(cell);
                if pg < n_pages && !cold.contains(&pg) { cold.push(pg); }
            }
            if !cold.is_empty() {
                let promoted = self.stream.promote(&cold);
                self.last_promotes = promoted.len();
                reloades.extend(promoted);
            }
        } else {
            self.prev_attended.borrow_mut().clear();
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
        let n_pages = (n_kv + self.stream.page_size - 1) / self.stream.page_size;
        // Record this ubatch's attended cells for the next `place`'s decode promotion (the union across layers).
        self.prev_attended.borrow_mut().extend_from_slice(attended);
        // The layer's streamed pages at packed ring indices, distinct in first-attended order.
        let mut ring_of: Vec<i32> = vec![-1; n_pages];
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        for &cell in attended {
            let p = self.stream.page_of(cell);
            if p < n_pages && !self.stream.is_resident(p) && ring_of[p] < 0 {
                let idx = jobs.len();
                ring_of[p] = idx as i32;
                jobs.push((p, idx));
            }
        }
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
        self.last_jobs.set(0);
        self.last_promotes = 0;
        self.decode = false;
    }
}