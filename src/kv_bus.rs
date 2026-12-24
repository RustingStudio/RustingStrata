//! The ring-bus streaming state machine for the paged KV cache (Phase 2a).
//!
//! Host half of the fork's `llama_kv_stream` ring state (`achyudh/llama.cpp`, `feature/adaptive-kv-stream-rocm`,
//! `src/llama-kv-stream.h`): which attended pages stream in a ubatch, their packed ring indices, and the per-layer
//! ready/consumed flag protocol that orders the copier thread and the attention. The device ring-slot buffers, the
//! copy-engine moves over the HIP `side` stream (`Backend::copy_beside`/`beside`, `pin_host`, the `staging` ring) and
//! the copier/publisher threads land in Phase 2b/2c; this module is the scheduling brain they execute, so it is
//! unit-testable without a GPU.

use crate::kv_stream::KvStream;
use std::collections::VecDeque;

/// The ring-bus state of one paged KV cache: ring assignment for the current ubatch and the per-layer flag protocol.
pub struct KvBus {
    /// Attention (KV) layers (the ring slab is shared; the flags order each layer's stream-in after its attention).
    n_layers: usize,
    /// Pages each ring slot holds (streamed pages pack at the start of the slot).
    n_ring: usize,
    /// [n_pages] ring index of a page that streams in the current ubatch, -1 otherwise.
    page_ring: Vec<i32>,
    /// Pages streamed in the current ubatch.
    n_streamed: usize,
    /// [n_layers] the layer's ring-slot copies have landed (the publisher sets it).
    ready: Vec<bool>,
    /// [n_layers] the attention has released the layer's ring slot (the copier may refill it again).
    consumed: Vec<bool>,
}

impl KvBus {
    /// New ring-bus state for `n_pages` logical pages, `n_layers` KV layers and `n_ring` pages a ring slot holds.
    pub fn new(n_pages: usize, n_layers: usize, n_ring: usize) -> Self {
        Self {
            n_layers,
            n_ring,
            page_ring: vec![-1i32; n_pages],
            n_streamed: 0,
            ready: vec![false; n_layers],
            consumed: vec![true; n_layers],
        }
    }

    /// The attended pages that are not resident in `pool`: these stream in this ubatch (the fork's "attended pages
    /// that are not resident stream in every ubatch"). Distinct, in first-attended order. A `seen` bitmap of
    /// `n_pages` keeps the distinct check O(1) per page; an `out.contains` scan was O(n_streamed^2) when most of a
    /// large context is non-resident. Errors on an attended cell past the context: it cannot name a page, and
    /// silently skipping it would leave the attention reading stale pool rows under that page's table entry.
    pub fn stream_pages(&self, pool: &KvStream, attended: &[usize]) -> anyhow::Result<Vec<usize>> {
        let mut seen = vec![false; pool.n_pages()];
        let mut out: Vec<usize> = Vec::new();
        for &cell in attended {
            let page = pool.page_of(cell);
            anyhow::ensure!(page < pool.n_pages(),
                "attended cell {cell} is past the context ({} pages of {} cells): the caller attended a cell that was never written",
                pool.n_pages(), pool.n_pages() * pool.page_size);
            if pool.is_resident(page) || seen[page] { continue; }
            seen[page] = true;
            out.push(page);
        }
        Ok(out)
    }

    /// Assign packed ring indices to `stream` pages (the fork packs streamed pages at the start of the slot) and
    /// record them in `page_ring`. Returns `(page, ring)` pairs in stream order ‒ the copy jobs a Phase 2b executor
    /// runs per layer (host store page ‑ ring-slot page). Errors when more pages need to stream than the ring slot
    /// holds (`n_ring`): the indices would overflow the slot and Phase 2b would write out of bounds. The state is
    /// left untouched on that error.
    pub fn assign_ring(&mut self, stream: &[usize]) -> anyhow::Result<Vec<(usize, usize)>> {
        anyhow::ensure!(stream.len() <= self.n_ring,
            "ring slot holds {} pages but {} need to stream: raise the decode resident budget", self.n_ring, stream.len());
        for p in 0..self.page_ring.len() { self.page_ring[p] = -1; }
        let mut out: Vec<(usize, usize)> = Vec::new();
        for (i, &page) in stream.iter().enumerate() {
            self.page_ring[page] = i as i32;
            out.push((page, i));
        }
        self.n_streamed = stream.len();
        Ok(out)
    }

    /// Whether the current ubatch streams any page (the attention must wait for the copy engine).
    pub fn synced(&self) -> bool { self.n_streamed > 0 }

    /// The ring index a page streams at in the current ubatch, -1 if it does not stream.
    pub fn ring_of(&self, page: usize) -> i32 { self.page_ring[page] }

    /// The page table the paged kernels read: one I32 per page in `[0, n_kv)`. A resident page's entry is its pool
    /// slot (>= 0); a streamed page's is `-1 - ring_index` (< 0), matching the fork's "slots of resident pages,
    /// -1 - ring index of streamed ones". A page that is neither (not attended and not resident) gets `i32::MIN`.
    pub fn page_table(&self, pool: &KvStream, n_kv: usize) -> Vec<i32> {
        let n_pages = (n_kv + pool.page_size - 1) / pool.page_size;
        // The table never describes a page the pool does not have: a `n_kv` past the context would otherwise index
        // `is_resident`/`slot_of`/`page_ring` past their length.
        let n_pages = n_pages.min(pool.n_pages());
        let mut out: Vec<i32> = Vec::with_capacity(n_pages);
        for p in 0..n_pages {
            if pool.is_resident(p) {
                out.push(pool.slot_of(p));
            } else if self.page_ring[p] >= 0 {
                out.push(-1 - self.page_ring[p]);
            } else {
                out.push(i32::MIN);
            }
        }
        out
    }

    /// Pages each ring slot holds.
    pub fn n_ring(&self) -> usize { self.n_ring }

    /// The number of attention (KV) layers.
    pub fn n_layers(&self) -> usize { self.n_layers }

    /// Mark a layer's ring-slot copies as landed (the publisher thread sets this when the copy engine finishes):
    /// the slot now has unread data and is no longer free.
    pub fn set_ready(&mut self, layer: usize) { self.ready[layer] = true; self.consumed[layer] = false; }
    /// Mark a layer's ring slot as released by the attention (the copier may refill it for a later ubatch): the
    /// data is consumed and the slot is free again, so `ready` clears.
    pub fn set_consumed(&mut self, layer: usize) { self.consumed[layer] = true; self.ready[layer] = false; }
    /// Whether a layer's ring slot has landed copies the attention can read.
    pub fn is_ready(&self, layer: usize) -> bool { self.ready[layer] }
    /// Whether a layer's ring slot is released (free for the copier to refill).
    pub fn is_consumed(&self, layer: usize) -> bool { self.consumed[layer] }

    /// Forget the ring state (the cache was cleared): no page streams, every layer's slot is free.
    pub fn clear(&mut self) {
        for p in 0..self.page_ring.len() { self.page_ring[p] = -1; }
        self.n_streamed = 0;
        for l in 0..self.n_layers { self.ready[l] = false; self.consumed[l] = true; }
    }
}

/// Whether two ubatches stream exactly the same `(page, ring)` copies. A prefetch is only valid when the next
/// ubatch streams what was prefetched (the fork publishes a prefetch "only when the next ubatch streams exactly
/// the same copies"); otherwise the prefetched data is copied over again.
pub fn prefetch_matches(a: &[(usize, usize)], b: &[(usize, usize)]) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x == y)
}

/// A queued per-ubatch copy job: the `(page, ring)` pairs to stream for one ubatch. The actual per-layer host/device
/// addressing is `KvPool`'s; this is the scheduling unit the copier thread pops and executes.
#[derive(Clone)]
pub struct Job {
    /// Monotonic tag of the ubatch that queued it.
    pub tag: u32,
    /// The `(page, ring)` pairs to stream into the ring slot.
    pub copies: Vec<(usize, usize)>,
    /// A decode ubatch (up to `DECODE_MAX_TOKENS`): the copier prefetches the next one's first layers after it.
    pub small: bool,
}

/// The prefetched copies of the next ubatch's first layers (one per ring slot), kept valid only while the next
/// ubatch streams exactly the same copies.
#[derive(Clone)]
struct Prefetch {
    /// The ubatch this prefetch was copied for.
    ubatch: u64,
    /// The `(page, ring)` copies prefetched.
    copies: Vec<(usize, usize)>,
}

/// The copier/publisher scheduling state: the job queue and the prefetch slot. Mirrors the fork's `llama_kv_stream`
/// job queue + `copier_main`/`publisher_main` coordination. The actual side-stream execution (`KvPool::stream_in` on
/// a Backend) and the spawned threads land with the GPU work; this is the testable scheduling state machine.
pub struct KvCopier {
    /// Queued jobs, in order, for the copier thread to pop and execute.
    jobs: VecDeque<Job>,
    /// The prefetched copies of the next ubatch's first layers, if any.
    prefetch: Option<Prefetch>,
    /// Monotonic job tag counter.
    next_tag: u32,
}

impl KvCopier {
    /// New empty copier state.
    pub fn new() -> Self { Self { jobs: VecDeque::new(), prefetch: None, next_tag: 0 } }

    /// Queue a job for `copies` (the ubatch's streamed `(page, ring)` pairs). Returns its tag. `small` marks a
    /// decode ubatch (the copier prefetches the next one's first layers after it).
    pub fn queue(&mut self, copies: Vec<(usize, usize)>, small: bool) -> u32 {
        let tag = self.next_tag;
        self.next_tag += 1;
        self.jobs.push_back(Job { tag, copies, small });
        tag
    }

    /// Pop the next job for the copier thread to execute, if any.
    pub fn next_job(&mut self) -> Option<Job> { self.jobs.pop_front() }

    /// How many jobs are queud and not yet popped.
    pub fn pending(&self) -> usize { self.jobs.len() }

    /// Whether layer `layer`'s ring slot is free to fill (the attention has released it, so `consumed`), so the
    /// copier may queue this layer's copies. `set_ready`/`set_consumed` keep `ready` and `consumed` exclusive, so a
    /// slot is free again right after the attention reads it.
    pub fn can_queue_layer(&self, bus: &KvBus, layer: usize) -> bool { bus.is_consumed(layer) }

    /// Record a prefetch of `copies` for ubatch `ubatch` (the next one after a decode job).
    pub fn set_prefetch(&mut self, ubatch: u64, copies: Vec<(usize, usize)>) {
        self.prefetch = Some(Prefetch { ubatch, copies });
    }

    /// Whether the recorded prefetch is still valid for ubatch `ubatch`'s `copies` (it must be the same ubatch
    /// streaming exactly the same copies); otherwise the prefetched data is copied over again. Consumed or discarded
    /// either way (a prefetch serves one ubatch).
    pub fn prefetch_valid_for(&mut self, ubatch: u64, copies: &[(usize, usize)]) -> bool {
        let valid = match &self.prefetch {
            Some(p) if p.ubatch == ubatch && prefetch_matches(&p.copies, copies) => true,
            _ => false,
        };
        self.prefetch = None;
        valid
    }

    /// Drop any recorded prefetch (the cache was cleared, or the layout moved).
    pub fn clear_prefetch(&mut self) { self.prefetch = None; }

    /// Forget every queued job and prefetched copies (the cache was cleared for a new conversation).
    pub fn clear(&mut self) { self.jobs.clear(); self.prefetch = None; }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_stream::{KvStream, PAGE_SIZE};

    #[test]
    fn stream_pages_finds_the_non_resident() {
        // pool: 4 pages, 2 slots. Make pages 0 and 1 resident.
        let mut pool = KvStream::new(PAGE_SIZE, 4, 2, 0, 128);
        pool.prepare(&[0]).unwrap();
        pool.prepare(&[PAGE_SIZE]).unwrap();
        let bus = KvBus::new(4, 1, 8);
        // attend pages 0 (resident), 2 (not), 3 (not), 2 again (distinct)
        let stream = bus.stream_pages(&pool, &[0, 2 * PAGE_SIZE, 3 * PAGE_SIZE, 2 * PAGE_SIZE]).unwrap();
        assert_eq!(stream.len(), 2);
        assert_eq!(stream[0], 2);
        assert_eq!(stream[1], 3);
    }

    #[test]
    fn stream_pages_errors_on_a_cell_past_the_context() {
        // An attended cell past the context cannot name a page: failing loudly beats silently skipping it (the
        // attention would read stale pool rows under that page's table entry).
        let mut pool = KvStream::new(PAGE_SIZE, 4, 2, 0, 128);
        pool.prepare(&[0]).unwrap();
        let bus = KvBus::new(4, 1, 8);
        let err = bus.stream_pages(&pool, &[4 * PAGE_SIZE]).unwrap_err();
        assert!(err.to_string().contains("past the context"), "unexpected error: {err:#}");
    }

    #[test]
    fn assign_ring_packs_indices() {
        let mut bus = KvBus::new(6, 2, 8);
        assert!(!bus.synced());
        let jobs = bus.assign_ring(&[1, 3, 5]).unwrap();
        assert_eq!(jobs.len(), 3);
        assert!(bus.synced());
        assert_eq!(bus.ring_of(1), 0);
        assert_eq!(bus.ring_of(3), 1);
        assert_eq!(bus.ring_of(5), 2);
        assert_eq!(bus.ring_of(0), -1); // not streamed
    }

    #[test]
    fn assign_ring_clears_the_previous() {
        let mut bus = KvBus::new(4, 1, 8);
        bus.assign_ring(&[1, 2]).unwrap();
        let jobs = bus.assign_ring(&[0]).unwrap();
        assert_eq!(jobs.len(), 1);
        assert_eq!(bus.ring_of(1), -1);
        assert_eq!(bus.ring_of(2), -1);
        assert_eq!(bus.ring_of(0), 0);
    }

    #[test]
    fn assign_ring_rejects_more_than_the_slot_holds() {
        // ring slot holds 2 pages; 3 need to stream: must reject, not overflow the slot.
        let mut bus = KvBus::new(6, 1, 2);
        let r = bus.assign_ring(&[1, 3, 5]);
        assert!(r.is_err());
        // the state is left untouched on rejection
        assert!(!bus.synced());
        assert_eq!(bus.ring_of(1), -1);
        assert_eq!(bus.ring_of(3), -1);
    }

    #[test]
    fn prefetch_matches_only_identical_streams() {
        let a = [(1usize, 0), (3, 1)];
        let b = [(1usize, 0), (3, 1)];
        let c = [(1usize, 0), (4, 1)];
        let d = [(1usize, 0)];
        assert!(prefetch_matches(&a, &b));
        assert!(!prefetch_matches(&a, &c));
        assert!(!prefetch_matches(&a, &d));
    }

    #[test]
    fn ready_consumed_flags_per_layer() {
        let mut bus = KvBus::new(4, 3, 8);
        // slots start free: not ready, consumed (free to fill)
        assert!(!bus.is_ready(0));
        assert!(bus.is_consumed(0));
        // copies landed: ready, no longer free
        bus.set_ready(1);
        assert!(bus.is_ready(1));
        assert!(!bus.is_consumed(1));
        // other layer untouched
        assert!(!bus.is_ready(0));
        assert!(bus.is_consumed(0));
        // attention released layer 2 after it had data: consumed, ready cleared
        bus.set_ready(2);
        assert!(bus.is_ready(2));
        bus.set_consumed(2);
        assert!(!bus.is_ready(2));
        assert!(bus.is_consumed(2));
    }

    #[test]
    fn clear_resets_the_ring() {
        let mut bus = KvBus::new(4, 2, 8);
        bus.assign_ring(&[1, 2]).unwrap();
        bus.set_ready(0);
        bus.set_consumed(1);
        bus.clear();
        assert!(!bus.synced());
        assert_eq!(bus.ring_of(1), -1);
        assert!(!bus.is_ready(0));
        assert!(bus.is_consumed(1)); // cleared: free to fill again
    }

    #[test]
    fn page_table_encodes_resident_and_streamed() {
        // pool: 4 pages, 2 slots. Page 0 -> slot 0, page 1 -> slot 1 (free-slot-first).
        let mut pool = KvStream::new(PAGE_SIZE, 4, 2, 0, 128);
        pool.prepare(&[0]).unwrap();
        pool.prepare(&[PAGE_SIZE]).unwrap();
        let mut bus = KvBus::new(4, 1, 8);
        // pages 2 and 3 attend but are not resident: they stream, ring indices 0 and 1
        bus.assign_ring(&[2, 3]).unwrap();
        let table = bus.page_table(&pool, 4 * PAGE_SIZE);
        assert_eq!(table.len(), 4);
        assert_eq!(table[0], 0);   // page 0 resident at slot 0
        assert_eq!(table[1], 1);   // page 1 resident at slot 1
        assert_eq!(table[2], -1);  // page 2 streamed at ring 0 => -1 - 0
        assert_eq!(table[3], -2);  // page 3 streamed at ring 1 => -1 - 1
    }

    #[test]
    fn page_table_marks_absent_pages_min() {
        let pool = KvStream::new(PAGE_SIZE, 4, 2, 0, 128);
        let bus = KvBus::new(4, 1, 8);
        // nothing resident, nothing streamed: every page is i32::MIN
        let table = bus.page_table(&pool, 2 * PAGE_SIZE);
        assert_eq!(table.len(), 2);
        assert_eq!(table[0], i32::MIN);
        assert_eq!(table[1], i32::MIN);
    }

    #[test]
    fn copier_queue_and_pop_in_order() {
        let mut c = KvCopier::new();
        assert_eq!(c.pending(), 0);
        let t0 = c.queue(vec![(1usize, 0), (3, 1)], false);
        let t1 = c.queue(vec![(2usize, 0)], true);
        assert_eq!(c.pending(), 2);
        let j0 = c.next_job().unwrap();
        assert_eq!(j0.tag, t0);
        assert_eq!(j0.copies.len(), 2);
        assert!(!j0.small);
        let j1 = c.next_job().unwrap();
        assert_eq!(j1.tag, t1);
        assert!(j1.small);
        assert_eq!(c.pending(), 0);
        assert!(c.next_job().is_none());
    }

    #[test]
    fn copier_can_queue_layer_tracks_slot_free_state() {
        let mut bus = KvBus::new(4, 2, 8);
        let c = KvCopier::new();
        // slot starts free (consumed): can queue
        assert!(c.can_queue_layer(&bus, 0));
        // copies landed: ready, not free
        bus.set_ready(0);
        assert!(!c.can_queue_layer(&bus, 0));
        // attention released: free again (set_consumed cleared ready)
        bus.set_consumed(0);
        assert!(c.can_queue_layer(&bus, 0));
        // other layer untouched
        assert!(c.can_queue_layer(&bus, 1));
    }

    #[test]
    fn copier_prefetch_valid_only_for_same_ubatch_and_copies() {
        let mut c = KvCopier::new();
        let copies = vec![(1usize, 0), (3, 1)];
        c.set_prefetch(5, copies.clone());
        // same ubatch + same copies: valid (and consumed)
        assert!(c.prefetch_valid_for(5, &copies));
        // a prefetch serves one ubatch: a second check is invalid
        assert!(!c.prefetch_valid_for(5, &copies));
    }

    #[test]
    fn copier_prefetch_invalid_when_copies_or_ubatch_differ() {
        let mut c = KvCopier::new();
        c.set_prefetch(5, vec![(1usize, 0), (3, 1)]);
        // different copies: invalid
        assert!(!c.prefetch_valid_for(5, &[(1usize, 0), (4, 1)]));
        // different ubatch: invalid
        c.set_prefetch(5, vec![(1usize, 0)]);
        assert!(!c.prefetch_valid_for(6, &[(1usize, 0)]));
    }

    #[test]
    fn copier_clear_prefetch_drops_it() {
        let mut c = KvCopier::new();
        c.set_prefetch(5, vec![(1usize, 0)]);
        c.clear_prefetch();
        assert!(!c.prefetch_valid_for(5, &[(1usize, 0)]));
    }

    #[test]
    fn copier_clear_drops_queued_jobs_and_prefetch() {
        let mut c = KvCopier::new();
        c.queue(vec![(1usize, 0)], false);
        c.set_prefetch(5, vec![(1usize, 0)]);
        assert_eq!(c.pending(), 1);
        c.clear();
        assert_eq!(c.pending(), 0);
        assert!(!c.prefetch_valid_for(5, &[(1usize, 0)]));
    }
}
