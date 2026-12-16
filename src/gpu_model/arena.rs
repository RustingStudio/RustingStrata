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

use crate::backend::{Backend, Buf, GpuTensor};
use crate::weights::Tensor;
use std::cell::RefCell;

/// Bytes of one arena chunk.
pub const CHUNK: usize = 64 << 20;
/// Offset alignment of a tensor in its chunk.
pub const CHUNK_ALIGN: usize = 256;

/// The offset a tensor of `len` bytes takes in a chunk of `chunk` bytes with `used` taken, or None when it needs a
/// new chunk.
fn offset_in(chunk: usize, used: usize, len: usize) -> Option<usize> {
    (used + len <= chunk).then_some(used)
}

/// The dense weights of one device, carved from [`CHUNK`] chunks (the reason is in the module comment).
/// `STRATA_WEIGHT_ARENA=0` restores one allocation per tensor.
pub(crate) struct WeightArena {
    on: bool,
    /// Chunks with the bytes used of each; a tensor takes the first with room. A view keeps its chunk alive: `Buf::new`
    /// holds the owner (`chunk.clone()`) in an `Arc`, so the chunks may drop with this struct after the load.
    chunks: RefCell<Vec<(Buf, usize)>>,
}

impl WeightArena {
    pub(crate) fn new(gpu: &dyn Backend) -> WeightArena {
        let on = gpu.name() == "hip" && std::env::var("STRATA_WEIGHT_ARENA").map_or(true, |v| v != "0");
        WeightArena { on, chunks: RefCell::new(vec![]) }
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
            return gpu.upload_with_use(t, usage);
        }
        let len = t.data.len().next_multiple_of(CHUNK_ALIGN);
        let mut chunks = self.chunks.borrow_mut();
        // First fit over every chunk: filling only the last one left 346 of 2240 MB in chunk tails on Qwen4, whose
        // dense tensors run from 1 KB to 30 MB.
        let (i, off) = match chunks.iter().enumerate().find_map(|(i, (b, used))| offset_in(b.len(), *used, len).map(|o| (i, o))) {
            Some(f) => f,
            None => {
                chunks.push((gpu.alloc(CHUNK)?, 0));
                (chunks.len() - 1, 0)
            }
        };
        let (chunk, used) = &mut chunks[i];
        // The slice keeps the chunk alive: it is freed once this view and every other one drops.
        let view = Buf::new(chunk.addr() + off as u64, t.data.len(), chunk.clone());
        *used = off + len;
        gpu.htod(t.data, &view, 0)?;
        Ok(GpuTensor::new(t.ty, t.rows, t.cols, view).with_scale(t.scale))
    }

    pub(crate) fn upload(&self, gpu: &dyn Backend, t: &Tensor) -> anyhow::Result<GpuTensor> {
        let usage = if t.rows == 1 { crate::backend::WeightUse::Other } else { crate::backend::WeightUse::Matrix };
        self.upload_with_use(gpu, t, usage)
    }
}

#[test]
fn a_tensor_fits_in_the_rest_of_a_chunk() {
    assert_eq!(offset_in(CHUNK, 0, 1000), Some(0));
    assert_eq!(offset_in(CHUNK, 1 << 20, 3 << 20), Some(1 << 20));
    assert_eq!(offset_in(CHUNK, CHUNK - CHUNK_ALIGN, CHUNK_ALIGN), Some(CHUNK - CHUNK_ALIGN));
    assert_eq!(offset_in(CHUNK, CHUNK - CHUNK_ALIGN, CHUNK_ALIGN + 1), None);
    assert_eq!(offset_in(CHUNK, CHUNK, 1), None);
}
