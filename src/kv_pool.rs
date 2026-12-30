//! The device-side paged KV pool (Phase 2b): the VRAM-resident pool tensors, two ping-pong ring banks shared by the
//! layers alternately (even layers stream into bank 0, odd into bank 1, so layer pl+1's DMA writes the bank layer
//! pl is not reading; a bank's previous reader is two layers back, and each stream-in is queued after the submitted
//! compute — which includes that read — so the bank is never overwritten under an unread attention), and the pinned
//! host store that pages stream between, with the async
//! RAM<->VRAM copies over the backend's copy queue (`Backend::copy_beside`/`htod_side`, `pin_host`). Mirrors the device half of the fork's
//! `llama_kv_stream` (`achyudh/llama.cpp`, `feature/adaptive-kv-stream-rocm`). The paged HIP attention kernels that
//! read these buffers land in Phase 2c/3; this module allocates them, addresses them and moves pages between host
//! and VRAM. `KvLayout` is the pure addressing math (unit-testable without a GPU); `KvPool` owns the device buffers
//! and the host store and executes the copies.

use anyhow::Context;
use crate::backend::{Backend, Buf};
use memmap2::{MmapMut, MmapOptions};

/// One computed page move: `bytes` from `src_off` to `dst_off` (a host-store offset or a device address).
#[derive(Clone, Copy)]
pub struct CopyOp {
    /// Source offset (host-store byte offset for a stream-in, a device address for a write-back).
    pub src_off: u64,
    /// Destination offset (device address for a stream-in, host-store byte offset for a write-back).
    pub dst_off: u64,
    /// Bytes moved.
    pub bytes: usize,
}

/// The pure addressing layout of the paged KV pool: where each layer's pool slots, ring slots and host-store pages
/// live. Holds the base device addresses (set at allocation) so the addressing is computable without a GPU.
pub struct KvLayout {
    pub n_layers: usize,
    pub n_slots: usize,
    pub n_ring: usize,
    pub page_size: usize,
    /// Bytes one K cell row takes.
    pub k_row: usize,
    /// Bytes one V cell row takes.
    pub v_row: usize,
    /// Total pages of the context.
    pub n_pages: usize,
    /// [n_layers] base device address of each layer's K pool tensor.
    pub pool_k_base: Vec<u64>,
    /// [n_layers] base device address of each layer's V pool tensor.
    pub pool_v_base: Vec<u64>,
    /// [n_layers] base device address of each layer's K ring pages ‒ the ping-pong banks: even layers' is bank 0's,
    /// odd layers' bank 1's (the banks live in the one allocation; a layer's ring indices are within its bank).
    pub ring_k_base: Vec<u64>,
    /// [n_layers] base device address of each layer's V ring pages ‒ the banks likewise.
    pub ring_v_base: Vec<u64>,
    /// [n_layers] byte offset of each layer's K pages in the host store.
    pub host_base: Vec<usize>,
}

impl KvLayout {
    /// New layout with `n_layers` layers, `n_slots` pool pages, `n_ring` ring-slot pages, `page_size` cells per page,
    /// `k_row`/`v_row` bytes per K/V cell row and `n_pages` context pages. Base addresses start at 0 (set at alloc).
    pub fn new(n_layers: usize, n_slots: usize, n_ring: usize, page_size: usize, k_row: usize, v_row: usize, n_pages: usize) -> Self {
        let k_pages = n_pages * page_size * k_row;
        let v_pages = n_pages * page_size * v_row;
        Self {
            n_layers,
            n_slots,
            n_ring,
            page_size,
            k_row,
            v_row,
            n_pages,
            pool_k_base: vec![0u64; n_layers],
            pool_v_base: vec![0u64; n_layers],
            ring_k_base: vec![0u64; n_layers],
            ring_v_base: vec![0u64; n_layers],
            host_base: (0..n_layers).map(|l| l * (k_pages + v_pages)).collect::<Vec<_>>(),
        }
    }

    /// Bytes one K (or V) cell row takes.
    pub fn row_size(&self, is_v: bool) -> usize { if is_v { self.v_row } else { self.k_row } }

    /// Byte offset of `page`'s K (or V) rows in the host store, for `layer`.
    pub fn host_off(&self, layer: usize, is_v: bool, page: usize) -> usize {
        let base = self.host_base[layer];
        let kv = if is_v { self.n_pages * self.page_size * self.k_row } else { 0 };
        base + kv + page * self.page_size * self.row_size(is_v)
    }

    /// Device address of `layer`'s pool slot `slot`, K (or V) rows.
    pub fn pool_addr(&self, layer: usize, slot: usize, is_v: bool) -> u64 {
        let base = if is_v { self.pool_v_base[layer] } else { self.pool_k_base[layer] };
        base + (slot * self.page_size * self.row_size(is_v)) as u64
    }

    /// Device address of `layer`'s ring slot at ring page `ring`, K (or V) rows.
    pub fn ring_addr(&self, layer: usize, ring: usize, is_v: bool) -> u64 {
        let base = if is_v { self.ring_v_base[layer] } else { self.ring_k_base[layer] };
        base + (ring * self.page_size * self.row_size(is_v)) as u64
    }

    /// The copy plan for streaming `jobs` (page, ring) pairs of `layer` into the ring slot: K and V rows of each
    /// host-store page to the ring-slot page. Pure ‒ `KvPool::stream_in` executes it on the copy queue.
    pub fn stream_plan(&self, layer: usize, jobs: &[(usize, usize)]) -> Vec<CopyOp> {
        let mut out: Vec<CopyOp> = Vec::new();
        for &(page, ring) in jobs {
            for is_v in [false, true] {
                out.push(CopyOp {
                    src_off: self.host_off(layer, is_v, page) as u64,
                    dst_off: self.ring_addr(layer, ring, is_v),
                    bytes: self.page_size * self.row_size(is_v),
                });
            }
        }
        out
    }

    /// Total host-store bytes (every layer's K then V pages).
    pub fn host_bytes(&self) -> usize {
        self.n_layers * (self.n_pages * self.page_size * (self.k_row + self.v_row))
    }
}

/// The device-side paged KV pool: a `KvLayout`, the device pool + ring-slot buffers, and the pinned host store.
pub struct KvPool {
    /// The pure addressing layout.
    pub layout: KvLayout,
    pool_k: Vec<Buf>,
    pool_v: Vec<Buf>,
    /// The ping-pong ring banks (one K allocation holding both; `ring_k[l]` is the same handle for every layer).
    ring_k: Vec<Buf>,
    /// The V banks likewise.
    ring_v: Vec<Buf>,
    /// The page-aligned host store: per layer, K pages then V pages, in page order.
    host: MmapMut,
    /// Byte length the layout addresses inside `host` (the mapping is rounded up to a 4 KiB page).
    host_len: usize,
    /// Whether `host` is still registered with the backend (`pin_host_rw` above succeeded).
    host_pinned: bool,
}

impl KvPool {
    /// Allocate the pool + ring-slot buffers and the host store on `gpu`, and fill the layout's base addresses.
    pub fn new(gpu: &dyn Backend, n_layers: usize, n_slots: usize, n_ring: usize, n_banks: usize, page_size: usize,
               k_row: usize, v_row: usize, n_pages: usize) -> anyhow::Result<KvPool> {
        let mut layout = KvLayout::new(n_layers, n_slots, n_ring, page_size, k_row, v_row, n_pages);
        let mut pool_k = Vec::with_capacity(n_layers);
        let mut pool_v = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let bk = gpu.alloc(n_slots * page_size * k_row)?;
            let bv = gpu.alloc(n_slots * page_size * v_row)?;
            layout.pool_k_base[l] = bk.addr();
            layout.pool_v_base[l] = bv.addr();
            pool_k.push(bk);
            pool_v.push(bv);
        }
        // The ring banks the layers stream into, `n_banks` of them: layer `l` uses bank `l % n_banks`. Two banks
        // ping-pong and are correct for a caller that streams a layer immediately before that layer's attention
        // (`gpu_model`'s `paged_table_for`, Inkling 2's per-layer `layer_table`) — a bank's next writer is two layers
        // back, and each stream-in is queued after the submitted compute that includes that read. A caller that
        // queues every layer's stream-ins at once (the bulk `stream_copies` mode, whose attentions all run afterwards)
        // would have same-parity layers overwrite each other's pages, so it passes `n_layers` and gives every layer
        // its own bank.
        let banks = n_banks.max(1);
        let mut ring_k = Vec::with_capacity(n_layers);
        let mut ring_v = Vec::with_capacity(n_layers);
        let rk = gpu.alloc(banks * n_ring * page_size * k_row)?;
        let rv = gpu.alloc(banks * n_ring * page_size * v_row)?;
        for l in 0..n_layers {
            layout.ring_k_base[l] = rk.addr() + (l % banks) as u64 * (n_ring * page_size * k_row) as u64;
            layout.ring_v_base[l] = rv.addr() + (l % banks) as u64 * (n_ring * page_size * v_row) as u64;
            ring_k.push(rk.clone());
            ring_v.push(rv.clone());
        }
        // `pin_host_rw` page-registers outward to 4 KiB boundaries, so the store must start and end on page
        // boundaries: an anonymous `Vec<u8>` can begin mid-page and registration would extend over the allocator's
        // neighbour. An anonymous mmap is empty-page-backed, page-aligned, and rounded whole in length.
        let host_len = layout.host_bytes();
        let host = MmapOptions::new().len(host_len.max(1)).map_anon().context("kv_pool: map the host store")?;
        let mut host_pinned = match gpu.pin_host_rw(&host[..host_len]) {
            Ok(pinned) => pinned,
            Err(e) => {
                crate::say!("kv_pool: the host store is not pinned ({e:#}); the paged KV stream-ins copy through the ring, slower");
                false
            }
        };
        if !host_pinned {
            crate::say!("kv_pool: the host store is not pinned; the paged KV stream-ins copy through the ring, slower");
        }
        Ok(KvPool { layout, pool_k, pool_v, ring_k, ring_v, host, host_len, host_pinned })
    }

    /// Unpin the host store after the caller drained the backend queues. Calling it without a drain could unpin
    /// memory an in-flight DMA still reads or writes.
    pub fn is_pinned(&self) -> bool { self.host_pinned }

    pub fn unpin(&mut self, gpu: &dyn Backend) {
        if self.host_pinned {
            gpu.unpin_host(&self.host[..self.host_len]);
            self.host_pinned = false;
        }
    }

    /// `layer`'s K pool buffer (the VRAM-resident pool tensor); the paged kernels read it by address in Phase 2c/3.
    pub fn pool_k_buf(&self, layer: usize) -> &Buf { &self.pool_k[layer] }
    /// `layer`'s V pool buffer.
    pub fn pool_v_buf(&self, layer: usize) -> &Buf { &self.pool_v[layer] }
    /// `layer`'s K ring-slot buffer (its own slot).
    pub fn ring_k_buf(&self, layer: usize) -> &Buf { &self.ring_k[layer] }
    /// `layer`'s V ring-slot buffer.
    pub fn ring_v_buf(&self, layer: usize) -> &Buf { &self.ring_v[layer] }

    /// Stream `jobs` (page, ring) pairs of `layer` into the shared ring slab on the backend's copy queue, beside the
    /// compute stream: K and V rows of each host-store page to the ring-slot page.
    ///
    /// The destination is a fresh `Buf::new(dst_off, bytes, ())` view at the ring-slot page's device address, not
    /// the stored ring buffer: `Backend::htod_side`/`htod_on` read only `dst.addr()` and `dst.len()` (the bounds
    /// check and the DMA pointer), never `Buf`'s `_owner` or a stream handle, so an address+len view is all the copy
    /// needs. The ring-slot memory itself stays alive through `KvPool`'s stored `ring_k`/`ring_v` buffers (the ones
    /// `gpu.alloc` returned, with their real owners); this view is a transient carrier for the call, and the async
    /// `memcpy_async` captures the raw pointer at queue time. The same pattern inkling2's `Pool::upload_on` uses.
    ///
    /// The queued DMAs run on the backend's copy queue, so they must be joined (`Backend::copy_join`, as
    /// `KvRuntime::stream_copies` does right after queueing a ubatch's copies) before this pool ‒ + its host store +
    /// ring buffers ‒ is dropped, else a still-in-flight DMA would read or write freed memory. The driver joins each
    /// ubatch's copies before it returns, so none is in flight between ubatches or when the pool drops; a caller that
    /// queues copies itself must join them before the pool's lifetime ends.
    pub fn stream_in(&self, gpu: &dyn Backend, layer: usize, jobs: &[(usize, usize)]) -> anyhow::Result<()> {
        let plan = self.layout.stream_plan(layer, jobs);
        let host = &self.host;
        gpu.copy_beside(&mut || {
            for op in plan.iter() {
                // address+len view at the ring-slot page; htod_side reads only .addr()/.len(), and KvPool keeps the
                // ring memory alive (see the doc above).
                let dst = Buf::new(op.dst_off, op.bytes, ());
                // `htod` follows the current copy/beside context (copy queue when active, side stream otherwise),
                // whereas `htod_side` always uses the compute stream and races the paged attention elsewhere.
                gpu.htod(&host[op.src_off as usize..op.src_off as usize + op.bytes], &dst, 0)?;
            }
            Ok(())
        })
    }

    /// Bytes one page's K (or V) rows hold: `page_size` cell rows.
    pub fn page_bytes(&self, is_v: bool) -> usize { self.layout.page_size * self.layout.row_size(is_v) }

    /// Copy `data` into the host store at `layer`'s K (or V) rows of `page`. The host store starts zeroed; this stages
    /// a page's bytes (a test filling known patterns, or loading a page the host store should hold). The write-back of
    /// an evicted dirty page (device pool slot -> host store) and the load of a page back into the pool are the
    /// eviction copies that land with the device wiring; this is the host-store side of them.
    pub fn write_host(&mut self, layer: usize, is_v: bool, page: usize, data: &[u8]) -> anyhow::Result<()> {
        let off = self.layout.host_off(layer, is_v, page);
        let bytes = self.page_bytes(is_v);
        anyhow::ensure!(data.len() <= bytes, "write_host: {} bytes pass the {} of one {} page", data.len(), bytes, if is_v { "V" } else { "K" });
        self.host[off..off + data.len()].copy_from_slice(data);
        Ok(())
    }

    /// Copy `layer`'s K (or V) rows of `page` out of the host store into `out` (the read side of `write_host`, for a
    /// test checking what streamed or for a state save).
    pub fn read_host(&self, layer: usize, is_v: bool, page: usize, out: &mut [u8]) -> anyhow::Result<()> {
        let off = self.layout.host_off(layer, is_v, page);
        let bytes = self.page_bytes(is_v);
        anyhow::ensure!(out.len() >= bytes, "read_host: {} bytes for a {}-byte {} page", out.len(), bytes, if is_v { "V" } else { "K" });
        out[..bytes].copy_from_slice(&self.host[off..off + bytes]);
        Ok(())
    }

    /// Write back the evicted `(page, slot)` victims' K+V from the device pool slots into the host store (the eviction
    /// write-back). Each victim's slot rows are copied device->host for every layer's K + V, so the host store holds
    /// the page + a later stream-in (host->ring) of it reads correct bytes instead of zeroed ones. The copies are
    /// synchronous (`Backend::dtoh` blocks: HIP waits its stream then memcpys, Vulkan flushes its command buffer +
    /// copies out of staging), so they land before the caller's `stream_copies` queues the stream-ins ‒ the
    /// write-back-before-stream-in ordering the fork gets with the job's `wb` event recorded on the compute stream.
    /// A victim's slot may be reused by a page written this ubatch, but that page's KV is written by the attention
    /// **after** this, so the slot still holds the victim's rows here. Call between `KvStream::prepare` (which returns
    /// the victims) + `KvRuntime::stream_copies`.
    pub fn write_back(&mut self, gpu: &dyn Backend, victims: &[(usize, usize)]) -> anyhow::Result<()> {
        let n_layers = self.layout.n_layers;
        for &(page, slot) in victims {
            for l in 0..n_layers {
                for is_v in [false, true] {
                    let off = slot * self.layout.page_size * self.layout.row_size(is_v);
                    let bytes = self.page_bytes(is_v);
                    let at = self.layout.host_off(l, is_v, page);
                    let src: &Buf = if is_v { &self.pool_v[l] } else { &self.pool_k[l] };
                    gpu.dtoh(src, off, &mut self.host[at..at + bytes])?;
                }
            }
        }
        Ok(())
    }

    /// Load the `(page, slot)` pairs the host store holds back into their pool slots (the counterpart of `write_back`,
    /// in the re-promotion direction): a page that was evicted after a write + is re-assigned a pool slot gets its K/V
    /// copied host -> device pool, restoring the cells this ubatch does not rewrite (else they hold the previous
    /// occupant's stale rows). The synchronous `htod` lands them before the caller's attention writes the new cells.
    /// Call after `write_back` (so any victim evicted this ubatch is safely in the host store before its slot is
    /// reused) + before the paged attention.
    pub fn load_page(&self, gpu: &dyn Backend, reloads: &[(usize, usize)]) -> anyhow::Result<()> {
        let n_layers = self.layout.n_layers;
        for &(page, slot) in reloads {
            for l in 0..n_layers {
                for is_v in [false, true] {
                    let off = slot * self.layout.page_size * self.layout.row_size(is_v);
                    let bytes = self.page_bytes(is_v);
                    let at = self.layout.host_off(l, is_v, page);
                    let dst: &Buf = if is_v { &self.pool_v[l] } else { &self.pool_k[l] };
                    gpu.htod(&self.host[at..at + bytes], dst, off)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A layout with fake base addresses, to test the addressing math without a GPU.
    fn fake_layout() -> KvLayout {
        let mut l = KvLayout::new(2, 4, 8, 256, 128, 64, 6);
        // fake bases: pool K at 0x1000_0000, pool V at 0x2000_0000, ring K at 0x3000_0000, ring V at 0x4000_0000
        for i in 0..2 {
            l.pool_k_base[i] = 0x1000_0000 + (i * 0x1_0000) as u64;
            l.pool_v_base[i] = 0x2000_0000 + (i * 0x1_0000) as u64;
        }
        l.ring_k_base[0] = 0x3000_0000;
        l.ring_k_base[1] = 0x3100_0000;
        l.ring_v_base[0] = 0x4000_0000;
        l.ring_v_base[1] = 0x4100_0000;
        l
    }

    #[test]
    fn row_size_picks_k_or_v() {
        let l = fake_layout();
        assert_eq!(l.row_size(false), 128);
        assert_eq!(l.row_size(true), 64);
    }

    #[test]
    fn host_off_lays_out_layers_k_then_v() {
        let l = fake_layout();
        // layer 0 K page 0 at offset 0; layer 0 V page 0 after n_pages*page_size*k_row = 6*256*128
        assert_eq!(l.host_off(0, false, 0), 0);
        assert_eq!(l.host_off(0, true, 0), 6 * 256 * 128);
        // layer 1 starts after layer 0's K+V pages: 6*256*(128+64)
        assert_eq!(l.host_off(1, false, 0), 6 * 256 * (128 + 64));
        // layer 0 K page 2 at 2*256*128
        assert_eq!(l.host_off(0, false, 2), 2 * 256 * 128);
    }

    #[test]
    fn pool_addr_offsets_within_a_layer() {
        let l = fake_layout();
        // layer 0 pool K slot 0 at base 0x1000_0000; slot 2 at base + 2*256*128
        assert_eq!(l.pool_addr(0, 0, false), 0x1000_0000);
        assert_eq!(l.pool_addr(0, 2, false), 0x1000_0000 + (2 * 256 * 128) as u64);
        // layer 1 pool V slot 1 at its base + 1*256*64
        assert_eq!(l.pool_addr(1, 1, true), 0x2000_0000 + 0x1_0000 + (1 * 256 * 64) as u64);
    }

    #[test]
    fn ring_addr_is_per_layer() {
        let l = fake_layout();
        // distinct bases (the shared allocator gives every layer the same base): addressing is per-layer either way
        assert_eq!(l.ring_addr(0, 0, false), 0x3000_0000);
        assert_eq!(l.ring_addr(0, 3, false), 0x3000_0000 + (3 * 256 * 128) as u64);
        assert_eq!(l.ring_addr(1, 0, false), 0x3100_0000);
        assert_eq!(l.ring_addr(1, 2, true), 0x4100_0000 + (2 * 256 * 64) as u64);
    }

    #[test]
    fn stream_plan_emits_k_and_v_per_job() {
        let l = fake_layout();
        let plan = l.stream_plan(0, &[(1, 0), (3, 2)]);
        // two jobs, each K and V => 4 ops
        assert_eq!(plan.len(), 4);
        // job (page 1, ring 0) K: src = host_off(0,false,1) = 1*256*128; dst = ring_addr(0,0,false) = 0x3000_0000
        assert_eq!(plan[0].src_off, (1 * 256 * 128) as u64);
        assert_eq!(plan[0].dst_off, 0x3000_0000);
        assert_eq!(plan[0].bytes, 256 * 128);
        // then V: src = host_off(0,true,1) = 6*256*128 + 1*256*64; dst = ring_addr(0,0,true) = 0x4000_0000
        assert_eq!(plan[1].src_off, (6 * 256 * 128 + 1 * 256 * 64) as u64);
        assert_eq!(plan[1].dst_off, 0x4000_0000);
        assert_eq!(plan[1].bytes, 256 * 64);
    }

    #[test]
    fn host_bytes_sums_layers_k_plus_v() {
        let l = fake_layout();
        assert_eq!(l.host_bytes(), 2 * 6 * 256 * (128 + 64));
    }
}