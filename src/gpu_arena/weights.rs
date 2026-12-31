//! Dense model weights carved from 64 MiB chunks, on HIP.
//!
//! hipMalloc rounds every allocation up to 2 MiB (see docs/HIP.md). `GpuModel::load_part` uploads every dense
//! (non-expert) tensor through `Backend::upload`, which allocates it on its own; Qwen4 has 487 dense tensors under
//! 2 MiB, and on HIP the load plan then reads `weights+state+scratch 4281 MB` against 3715 MB on Vulkan for the same
//! model, so the expert cache gets about 400 fewer resident experts. A tensor carved from a 64 MiB chunk takes its
//! own bytes instead of a 2 MiB multiple of them.
//!
//! Enabled on the HIP backend only; Vulkan and CUDA keep `Backend::upload`. `STRATA_WEIGHT_ARENA=0` restores one
//! allocation per tensor on HIP too.

use crate::backend::{upload_type, Backend, Buf, GpuTensor};
use crate::weights::Tensor;
use std::cell::RefCell;
use std::collections::HashMap;

/// Default chunk size for dense weight arena sub-allocation (64 MiB).
pub const WEIGHT_CHUNK: usize = 64 << 20;
/// Offset alignment of a dense tensor carved from a [`WEIGHT_CHUNK`].
pub const WEIGHT_CHUNK_ALIGN: usize = 256;
/// Alias preserved for callers importing `CHUNK` from `gpu_arena::weights`.
pub const CHUNK: usize = WEIGHT_CHUNK;
/// Alias preserved for callers importing `CHUNK_ALIGN` from `gpu_arena::weights`.
pub const CHUNK_ALIGN: usize = WEIGHT_CHUNK_ALIGN;

/// HIP `hipMalloc` rounds standalone allocations up to 2 MiB.
pub const HIP_ALLOC_GRANULARITY: usize = 2 << 20;

/// Actual device allocation size for a single standalone `gpu.alloc(bytes)` on `gpu_name`.
#[inline]
pub fn standalone_alloc_bytes(bytes: usize, gpu_name: &str) -> usize {
    if bytes == 0 {
        return 0;
    }
    match gpu_name {
        "hip" => bytes.next_multiple_of(HIP_ALLOC_GRANULARITY),
        _ => bytes.next_multiple_of(CHUNK_ALIGN),
    }
}

/// Offset a tensor of `len` bytes takes in a linear chunk of `chunk` bytes with `used` taken,
/// or `None` when a new chunk is needed.
#[inline]
pub fn offset_in_chunk(chunk: usize, used: usize, len: usize) -> Option<usize> {
    used.checked_add(len).filter(|&end| end <= chunk).map(|_| used)
}

/// Tracks unique owned GPU allocations by `Buf::owner_key()` so shared clones
/// are counted once and non-owning `Buf::view` aliases are excluded.
#[derive(Default)]
pub struct OwnedAllocTracker {
    allocs: HashMap<usize, usize>,
    bytes: usize,
}

impl OwnedAllocTracker {
    /// Record an owned allocation's charged byte size. Returns `true` if counted,
    /// or `false` if `buf` is a non-owning view or shares an already-counted owner.
    pub fn record(&mut self, buf: &Buf, charged_bytes: usize) -> bool {
        if buf.is_view() {
            return false;
        }
        if let std::collections::hash_map::Entry::Vacant(e) = self.allocs.entry(buf.owner_key()) {
            e.insert(charged_bytes);
            self.bytes = self.bytes.saturating_add(charged_bytes);
            true
        } else {
            false
        }
    }

    /// Remove a previously recorded owned allocation after confirmed release.
    /// Returns the removed charged byte count, or `None` if `buf` is a view or not tracked.
    pub fn remove(&mut self, buf: &Buf) -> Option<usize> {
        if buf.is_view() {
            return None;
        }
        let removed = self.allocs.remove(&buf.owner_key())?;
        self.bytes = self.bytes.saturating_sub(removed);
        Some(removed)
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// The dense weights of one device, carved from [`CHUNK`] chunks.
/// `STRATA_WEIGHT_ARENA=0` restores one allocation per tensor.
pub struct WeightArena {
    on: bool,
    /// Chunks with the bytes used of each; a tensor takes the first with room. A `Buf::view`
    /// shares the chunk owner, so the chunks may drop with this struct after the load.
    chunks: RefCell<Vec<(Buf, usize)>>,
    /// Unique owned allocations (packed chunks and standalone uploads), excluding `Buf::view` aliases.
    owned: RefCell<OwnedAllocTracker>,
}

impl WeightArena {
    /// Whether `WeightArena` 64 MiB chunk packing is enabled for `gpu_name` (`STRATA_WEIGHT_ARENA=0` disables it).
    pub(crate) fn enabled_for(gpu_name: &str) -> bool {
        gpu_name == "hip" && std::env::var("STRATA_WEIGHT_ARENA").map_or(true, |v| v != "0")
    }

    /// Whether a tensor of source type `ty` and upload byte length `bytes` is eligible for chunk packing.
    pub(crate) fn can_pack(ty: crate::quant::GgmlType, bytes: usize) -> bool {
        upload_type(ty) == ty && bytes < CHUNK / 2
    }

    /// Estimate allocator-charged device bytes for a sequence of `(bytes, arena_eligible)` dense tensors,
    /// mirroring [`WeightArena::upload`]'s first-fit 64 MiB chunk packing on HIP.
    pub fn packed_alloc_bytes(
        tensors: &[(usize, bool)],
        gpu_name: &str,
        arena_on: bool,
    ) -> anyhow::Result<usize> {
        use anyhow::Context;
        if gpu_name != "hip" || !arena_on {
            let mut total = 0usize;
            for &(bytes, _) in tensors {
                total = total
                    .checked_add(standalone_alloc_bytes(bytes, gpu_name))
                    .context("persistent allocation byte overflow")?;
            }
            return Ok(total);
        }
        let mut chunks: Vec<usize> = Vec::new();
        let mut standalone = 0usize;
        for &(bytes, in_arena) in tensors {
            if bytes == 0 {
                continue;
            }
            if in_arena && bytes < CHUNK / 2 {
                let aligned = bytes.next_multiple_of(CHUNK_ALIGN);
                if let Some(used) = chunks.iter_mut().find(|u| offset_in_chunk(CHUNK, **u, aligned).is_some()) {
                    *used += aligned;
                } else {
                    chunks.push(aligned);
                }
            } else {
                standalone = standalone
                    .checked_add(standalone_alloc_bytes(bytes, gpu_name))
                    .context("HIP standalone allocation byte overflow")?;
            }
        }
        chunks
            .len()
            .checked_mul(CHUNK)
            .and_then(|c| c.checked_add(standalone))
            .context("HIP arena allocation byte overflow")
    }

    pub(crate) fn new(gpu: &dyn Backend) -> WeightArena {
        let on = Self::enabled_for(gpu.name());
        WeightArena {
            on,
            chunks: RefCell::new(vec![]),
            owned: RefCell::new(OwnedAllocTracker::default()),
        }
    }

    /// Record a standalone owned dense buffer allocated outside [`WeightArena::upload`].
    pub(crate) fn record_owned(&self, buf: &Buf, gpu_name: &str) {
        self.owned.borrow_mut().record(buf, standalone_alloc_bytes(buf.len(), gpu_name));
    }

    /// Total unique owned dense bytes allocated through this arena (packed chunks + standalone uploads).
    pub(crate) fn allocated_bytes(&self) -> usize {
        self.owned.borrow().bytes()
    }

    /// The number of chunks and the bytes of them used, for the load log; None when the arena is off or unused.
    pub(crate) fn summary(&self) -> Option<(usize, usize)> {
        let chunks = self.chunks.borrow();
        if chunks.is_empty() { return None; }
        Some((chunks.len(), chunks.iter().map(|(_, used)| used).sum()))
    }

    /// `Backend::upload_with_use`, except that a tensor that fits goes in a slice of the current chunk on HIP. A type
    /// the backend converts (F16 to F32) and a tensor of at least half a chunk fall back to `Backend::upload_with_use`.
    pub(crate) fn upload_with_use(&self, gpu: &dyn Backend, t: &Tensor, usage: crate::backend::WeightUse) -> anyhow::Result<GpuTensor> {
        if !self.on || gpu.weight_storage_type(t.ty, usage) != t.ty || t.data.len() >= CHUNK / 2 {
            let gt = gpu.upload_with_use(t, usage)?;
            self.record_owned(gt.buf(), gpu.name());
            return Ok(gt);
        }
        let len = t.data.len().next_multiple_of(CHUNK_ALIGN);
        let mut chunks = self.chunks.borrow_mut();
        // First fit over every chunk: filling only the last one left 346 of 2240 MB in chunk tails on Qwen4, whose
        // dense tensors run from 1 KB to 30 MB.
        let (i, off) = match chunks.iter().enumerate().find_map(|(i, (b, used))| offset_in_chunk(b.len(), *used, len).map(|o| (i, o))) {
            Some(f) => f,
            None => {
                let chunk = gpu.alloc(CHUNK)?;
                self.owned.borrow_mut().record(&chunk, chunk.len());
                chunks.push((chunk, 0));
                (chunks.len() - 1, 0)
            }
        };
        let (chunk, used) = &mut chunks[i];
        // The slice keeps the chunk alive: it is freed once this view and every other one drops.
        let view = chunk.view(off, t.data.len())?;
        *used = off + len;
        gpu.htod(t.data, &view, 0)?;
        Ok(GpuTensor::new(t.ty, t.rows, t.cols, view).with_scale(t.scale))
    }
}

#[test]
fn a_tensor_fits_in_the_rest_of_a_chunk() {
    assert_eq!(offset_in_chunk(CHUNK, 0, 1000), Some(0));
    assert_eq!(offset_in_chunk(CHUNK, 1 << 20, 3 << 20), Some(1 << 20));
    assert_eq!(offset_in_chunk(CHUNK, CHUNK - CHUNK_ALIGN, CHUNK_ALIGN), Some(CHUNK - CHUNK_ALIGN));
    assert_eq!(offset_in_chunk(CHUNK, CHUNK - CHUNK_ALIGN, CHUNK_ALIGN + 1), None);
    assert_eq!(offset_in_chunk(CHUNK, CHUNK, 1), None);
}

#[test]
fn owned_alloc_tracker_deduplicates_clones_and_excludes_views() {
    let mut tracker = OwnedAllocTracker::default();
    let chunk = Buf::new(0x1000, CHUNK, ());
    let chunk_clone = chunk.clone();
    let v1 = chunk.view(0, 4096).unwrap();
    let v2 = v1.view(256, 512).unwrap();
    let standalone = Buf::new(0x5000_0000, 1024, ());

    assert!(tracker.record(&chunk, chunk.len()));
    assert!(!tracker.record(&chunk_clone, chunk_clone.len()));
    assert!(!tracker.record(&v1, v1.len()));
    assert!(!tracker.record(&v2, v2.len()));
    assert!(tracker.record(&standalone, standalone_alloc_bytes(standalone.len(), "hip")));
    assert_eq!(tracker.bytes(), CHUNK + HIP_ALLOC_GRANULARITY);
}
