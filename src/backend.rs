//! Backend seam: device memory as `Buf` (an address plus whatever keeps the memory alive) and the kernel ops the
//! model runs. Every op takes device addresses, so model code never sees backend types. `cuda` and `vulkan` implement it.

use crate::quant::GgmlType;
use crate::weights::Tensor;
use std::any::Any;

mod adapter;
pub use adapter::{Adapter, AdapterSteps, Factors};

/// Blocks per head in decode attention (positions split across them). Scratch sizes depend on it.
pub const ATT_SPLITS: usize = 32;
/// Splits of the one-head-per-block decode attention used below ATT_GQA_MIN positions.
pub const ATT_SPLITS_1: usize = 16;
/// Positions from which decode attention shares K/V loads across a GQA group (break-even measured near 2K).
pub const ATT_GQA_MIN: i32 = 2048;
/// ATT_GQA_MIN, or STRATA_ATT_GQA_MIN when set (a test knob for drivers that get one of the two kernels wrong).
pub fn att_gqa_min() -> i32 {
    static M: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("STRATA_ATT_GQA_MIN").ok().and_then(|v| v.parse().ok()).filter(|&v: &i32| v >= 0).unwrap_or(ATT_GQA_MIN))
}
const _: () = assert!(ATT_SPLITS <= 256); // attn_merge keeps one weight per split in a 256-thread block
/// Positions per GEMM tile. Prefill cuts its tile lists at this size.
pub const GEMM_BM: usize = 128;
/// High bit of `stride` in `moe_gemv` / `moe_down_combine`: when set, `w` is a device pointer to a `u64`
/// per-slot base-address table (`slot_addrs_dev`) and the lower 63 bits of `stride` are the byte offset
/// of the matrix within each expert's allocation. A zero entry in `slot_addrs_dev` is skipped safely.
pub const INDIRECT_STRIDE_FLAG: usize = 1usize << 63;

/// `len` bytes of device memory at device address `addr`, freed when the last clone drops.
#[derive(Clone)]
pub struct Buf {
    addr: u64,
    len: usize,
    is_view: bool,
    _owner: std::sync::Arc<dyn Any + Send + Sync>,
}

impl Buf {
    pub fn new(addr: u64, len: usize, owner: impl Any + Send + Sync) -> Buf {
        Buf { addr, len, is_view: false, _owner: std::sync::Arc::new(owner) }
    }
    /// Share the original allocation directly, even for a view of another view.
    pub(crate) fn view(&self, offset: usize, len: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(offset <= self.len && len <= self.len - offset, "device buffer view out of bounds");
        let addr = self.addr.checked_add(offset as u64).ok_or_else(|| anyhow::anyhow!("device address overflow"))?;
        Ok(Self { addr, len, is_view: true, _owner: self._owner.clone() })
    }
    /// Unique identifier for the underlying allocation owner, shared across clones and views.
    pub(crate) fn owner_key(&self) -> usize {
        std::sync::Arc::as_ptr(&self._owner) as *const () as usize
    }
    /// Whether this buffer is a non-owning sub-range alias created by [`Buf::view`].
    pub(crate) fn is_view(&self) -> bool { self.is_view }
    pub(crate) fn owner<T: Any>(&self) -> Option<&T> { self._owner.downcast_ref() }
    pub fn addr(&self) -> u64 { self.addr }
    pub fn len(&self) -> usize { self.len }
}

#[derive(Clone)]
pub struct GpuTensor {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub ptr: u64,
    pub scale: f32,
    /// LoRA factors whose step every product with this matrix adds (`Backend::adapter_steps`).
    pub adapter: Option<std::sync::Arc<Adapter>>,
    /// A Q8_0 or BF16 matrix whose prompt products run in int8 with one factor a row, like those of a `GgmlType::MXFP8Tiles` (false) or
    /// `MXFP8Cols` (true) one. It stays in VRAM as the file has it. None for MXFP8 too: its type says which.
    pub i8x: Option<bool>,
    _buf: Buf,
}

impl GpuTensor {
    /// `rows` x `cols` of `ty` stored in `buf` from its start.
    pub fn new(ty: GgmlType, rows: usize, cols: usize, buf: Buf) -> GpuTensor { GpuTensor { ty, rows, cols, ptr: buf.addr, scale: 1.0, adapter: None, i8x: None, _buf: buf } }
    pub fn with_scale(mut self, scale: f32) -> GpuTensor { self.scale = scale; self }
    pub fn with_adapter(mut self, adapter: Option<std::sync::Arc<Adapter>>) -> GpuTensor { self.adapter = adapter; self }
    /// The buffer that holds the tensor.
    pub fn buf(&self) -> &Buf { &self._buf }
    pub fn bytes(&self) -> usize { self.ty.row_bytes(self.cols as u64) * self.rows }
}

/// Values copied to and from device memory as raw bytes.
/// Safety: no padding bytes, and every bit pattern is a valid value.
pub unsafe trait Plain: Copy + Default + 'static {}
unsafe impl Plain for f32 {}
unsafe impl Plain for i32 {}
unsafe impl Plain for u32 {}
unsafe impl Plain for u16 {}
unsafe impl Plain for u8 {}
unsafe impl Plain for u64 {}

/// Device memory, recorded graphs and kernel ops. Host copies are synchronous; device work runs in queue order.
/// Pointer arguments are device addresses; strides are in floats unless named otherwise.
/// The backend `kind` ("cuda", "vulkan" or "hip") on GPU `device`; with no kind, CUDA if it loads, else Vulkan.
/// Refuses a `--device` list with several indices on the HIP backend: `hip::Gpu` opens one device per process
/// (`hipSetDevice` is per-thread, so every thread that calls into a `Gpu` reselects its card), so a split over two
/// cards would run both layers on the first one.
pub fn check_devices(kind: Option<&str>, devices: &[usize]) -> anyhow::Result<()> {
    if kind == Some("hip") && devices.len() > 1 {
        anyhow::bail!("the hip backend runs one device: --device {} needs cuda or vulkan", devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","));
    }
    Ok(())
}

/// Opens every device of a `--device` list, after the check above. Callers open a list through this, not one device at a time.
pub fn open_all(kind: Option<&str>, devices: &[usize]) -> anyhow::Result<Vec<Box<dyn Backend>>> {
    check_devices(kind, devices)?;
    devices.iter().map(|&d| open(kind, d)).collect()
}

pub fn open(kind: Option<&str>, device: usize) -> anyhow::Result<Box<dyn Backend>> {
    match kind {
        Some("cuda") => Ok(Box::new(crate::cuda::Gpu::new(device)?)),
        Some("vulkan") => Ok(Box::new(crate::vulkan::Vk::new(device)?)),
        Some("hip") => Ok(Box::new(crate::hip::Gpu::new(device)?)),
        Some("metal") => {
            #[cfg(target_os = "macos")]
            {
                Ok(Box::new(crate::metal::Metal::new(device)?))
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = device;
                anyhow::bail!("metal backend is only supported on macOS")
            }
        }
        Some(k) => anyhow::bail!("unknown backend {k:?} (cuda, vulkan, hip or metal)"),
        None => {
            #[cfg(target_os = "macos")]
            {
                return Ok(Box::new(crate::metal::Metal::new(device)?));
            }
            #[cfg(not(target_os = "macos"))]
            match crate::cuda::Gpu::new(device) {
                Ok(g) => Ok(Box::new(g)),
                Err(c) if format!("{c}") == "CUDA init" => {
                    let v = crate::vulkan::Vk::new(device).map_err(|v| anyhow::anyhow!("no GPU backend loads: CUDA: {c:#}; Vulkan: {v:#}"))?;
                    crate::say!("CUDA unavailable ({c:#}), using Vulkan");
                    Ok(Box::new(v))
                }
                Err(c) => Err(c),
            }
        }
    }
}

/// Whether the backend `open` takes for `kind` adds LoRA adapters beside the matrices (`Backend::adapter_steps`), which a model has to know
/// before one is open. Metal has no such step.
pub fn adds_adapters(kind: Option<&str>) -> bool { !(kind == Some("metal") || kind.is_none() && cfg!(target_os = "macos")) }

/// Which usable Vulkan device each GPU index opens, so that an index is the same card on both backends. `cuda` is the
/// identifier of every CUDA device in CUDA's order (`None`: the driver gives none), `vk` the one of every usable
/// Vulkan device in the order Vulkan alone would count them. Index i is the position in `vk` of CUDA device i's
/// identifier, `None` when no usable Vulkan device has it. A CUDA device without identifier takes the next Vulkan
/// device that no CUDA device names, and the rest of those follow the CUDA devices: with no CUDA device, or none
/// that Vulkan knows, the order is `vk`'s own.
pub fn device_order<T: PartialEq>(cuda: &[Option<T>], vk: &[T]) -> Vec<Option<usize>> {
    let mut rest = (0..vk.len()).filter(|&i| !cuda.iter().flatten().any(|c| *c == vk[i]));
    let mut order: Vec<_> = cuda.iter().map(|c| match c { Some(c) => vk.iter().position(|v| v == c), None => rest.next() }).collect();
    order.extend(rest.map(Some));
    order
}

/// `gemm` `act` flag: x is unchanged since the previous gemm call, which read the same x, so its int8 copy is reused.
pub const SAME_X: i32 = 4;
/// `gemm_dense` `act` flag: the call is a step of a batch of requests (`step_batch`), so the backend may take a kernel
/// that sums the products in another order than the prefill GEMM. Paths of a single request leave it clear: their bits
/// do not change.
pub const BATCHED: i32 = 8;
/// Cache a MoE layer's gate/up input separately from the staged down projections on CUDA.
pub const MOE_GATE_X: i32 = 16;
/// `gemm_dense` `act` flag: W is unchanged since an earlier call on it in the same sequence of launches, so a backend that turned its weights into
/// another format for that call may still use them.
pub const SAME_W: i32 = 32;
/// What `Backend::nemo_scan_chunk` reads and writes, as in `nemo_conv_chunk` and `nemo_gdp_wy`; ws lies behind what the convolution of one run writes to `mixed`.
pub struct NemoScan { pub qkv: u64, pub conv: u64, pub conv_w: u64, pub mixed: u64, pub al: u64, pub be: u64, pub gt: u64, pub dtb: u64, pub a: u64, pub norm: u64, pub state: u64, pub o: u64, pub ws: u64 }

/// Runs of `pos` (M-RoPE positions, one a token) in which each section stays or moves by one a token: (first token,
/// tokens, whether section s moves). One row of an image grid is one run.
pub fn mrope_segments(pos: &[[i32; 4]]) -> Vec<(usize, usize, [bool; 4])> {
    let (mut segs, mut a, n) = (vec![], 0, pos.len());
    while a < n {
        let inc: [bool; 4] = std::array::from_fn(|s| a + 1 < n && pos[a + 1][s] - pos[a][s] == 1);
        let fits = |r: usize| (0..4).all(|s| pos[a + r][s] == pos[a][s] + if inc[s] { r as i32 } else { 0 });
        let len = (1..n - a).take_while(|&r| fits(r)).count() + 1;
        segs.push((a, len, inc));
        a += len;
    }
    segs
}

/// `rope_mrope` of many tokens (`per` heads each, `stride` floats apart) at `x`, run by `segs` (`mrope_segments`):
/// `pos` holds each segment's first positions as four [position, 0] pairs. A section that moves turns token by token,
/// one that stays turns the segment's tokens as one.
pub fn rope_mrope_segments(g: &dyn Backend, x: u64, stride: usize, per: usize, segs: &[(usize, usize, [bool; 4])], pos: u64,
                           n_rot: usize, base: f32, sections: [usize; 4]) -> anyhow::Result<()> {
    for (k, &(a, len, inc)) in segs.iter().enumerate() {
        let xa = x + (4 * a * per * stride) as u64;
        g.rope_interleaved(xa, stride, len * per, per, n_rot, pos + 32 * k as u64, base, sections, inc)?;
    }
    Ok(())
}

/// Activation representation consumed by a backend's integer-quantized GEMV path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GemvInput {
    F32,
    Q8_32,
}

/// Intended role of an uploaded tensor, used by backends to decide native storage precision (e.g. native F16 matrices on Metal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightUse {
    Matrix,
    Embedding,
    Norm,
    Bias,
    Expert,
    Other,
}

/// The weight type `Backend::upload` stores a tensor of type `ty` as: F16 as F32 (no F16 kernels; F32 holds every F16
/// value exactly). Expert tensors are copied raw by `GpuModel::load_part`, not through `upload`.
/// `n` F16 values of `data` as f32, converted on every core (the chunks are independent, so the result is the same as
/// one `dequant_row` over all of `data`).
pub(crate) fn f16_to_f32(data: &[u8], n: usize) -> Vec<f32> {
    use rayon::prelude::*;
    const CH: usize = 1 << 16;
    let mut f = vec![0f32; n];
    f.par_chunks_mut(CH).enumerate().for_each(|(i, o)| crate::quant::dequant_row(GgmlType::F16, &data[2 * i * CH..2 * (i * CH + o.len())], o));
    f
}
#[cfg(test)]
mod f16_upload_tests {
    use super::*;
    #[test]
    fn parallel_f16_conversion_matches_one_pass() {
        // Sizes around the chunk boundary, and a tail that is not a whole chunk.
        for n in [1usize, 7, 65535, 65536, 65537, 3 * 65536 + 17] {
            let data: Vec<u8> = (0..2 * n).map(|i| (i * 31 % 251) as u8 & if i % 2 == 1 { 0x3f } else { 0xff }).collect();
            let mut want = vec![0f32; n];
            crate::quant::dequant_row(GgmlType::F16, &data, &mut want);
            let got = f16_to_f32(&data, n);
            assert!(want.iter().zip(&got).all(|(a, b)| a.to_bits() == b.to_bits()), "n = {n}");
        }
    }
}
pub fn upload_type(ty: GgmlType) -> GgmlType { if ty == GgmlType::F16 { GgmlType::F32 } else { ty } }

pub trait PrefillRead {
    fn rows(&self) -> anyhow::Result<&[f32]>;
}

/// Page-locked host memory that every device may copy from and to directly (the prefill hand-off between the parts
/// of a `--device` split). Freed on drop.
pub trait SharedHost: Send {
    fn f32s(&mut self) -> &mut [f32];
}

/// Immutable host storage registered for direct weight uploads.
pub trait PinnedWeights: Send + Sync {
    fn bytes(&self) -> &[u8];
}

pub trait DeviceTimer {
    fn stop(&mut self) -> anyhow::Result<()>;
    fn elapsed(&self) -> anyhow::Result<std::time::Duration>;
}

/// Bytes copied on a second queue beside the kernels (Vulkan's transfer queue inside `beside`), for `STRATA_DS_PROF`.
pub static SIDE_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Explicit asynchronous H2D transfer capability for dense weight streaming (`--weight-stream async`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AsyncCopyCapability {
    /// Backend does not provide GPU-ordered asynchronous weight streaming (rejected when `async` is requested).
    #[default]
    Unsupported,
    /// Backend submits non-blocking GPU-ordered copies without per-layer CPU sync, but shares one hardware queue
    /// with compute (e.g. Vulkan devices without a dedicated transfer-only queue family).
    SingleQueueGpuAsync,
    /// Backend provides an independent asynchronous copy queue/stream with GPU-side event/semaphore ordering
    /// (`copy_beside` / `copy_independent` / `copy_join` / `copy_waits` / `main_mark`).
    DedicatedCopyQueue,
}

impl AsyncCopyCapability {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unsupported => "unsupported",
            Self::SingleQueueGpuAsync => "single_queue_gpu_async",
            Self::DedicatedCopyQueue => "dedicated_copy_queue",
        }
    }

    pub fn is_supported(self) -> bool {
        !matches!(self, Self::Unsupported)
    }

    pub fn has_copy_queue_overlap(self) -> bool {
        matches!(self, Self::DedicatedCopyQueue)
    }
}

/// Optional GPU<->CPU event synchronization for backends whose command buffers signal and wait
/// asynchronously on per-layer MoE mailbox handoffs without spinning on the GPU.
pub trait MoeSync: Send + Sync {
    /// Compute the strictly monotonic 64-bit event value for generation `ev_gen` and 0-based active MoE layer `ord`.
    fn make_ev_64(&self, ev_gen: u64, ord: u32) -> u64 {
        (ev_gen << 16) | (u64::from(ord) + 1)
    }
    /// Wait until the GPU has signaled `val` (or `stop` becomes true, or the signaled value reaches `abort_val`).
    /// Returns `true` when `val` was reached without aborting or stopping.
    fn wait_gpu(&self, val: u64, abort_val: u64, stop: &std::sync::atomic::AtomicBool) -> bool;
    /// Signal the GPU that the CPU side for `val` has finished (or had no misses).
    fn signal_gpu(&self, val: u64);
    /// Detach this synchronization pair on worker drop, releasing any pending waits.
    fn detach(&self);
}

static MARGIN_FLOOR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// Whether `--vram-margin` is a floor for every allocation (the default), or only the margin the expert slots leave,
/// as it was before the floor existed. The command line turns it off when the flag is not given, so a run that never
/// asked for a margin loads the slots and budgets it always did; a margin the user gave is held everywhere.
pub fn set_margin_floor(on: bool) { MARGIN_FLOOR.store(on, std::sync::atomic::Ordering::Relaxed) }

/// See `set_margin_floor`.
pub fn margin_floor() -> bool { MARGIN_FLOOR.load(std::sync::atomic::Ordering::Relaxed) }

thread_local! {
    static STRICT_MARGIN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// RAII guard for placement allocations (`ExpertCache::alloc_pools`): while active on this thread, `check_margin`
/// enforces the full `--vram-margin` rather than letting placement eat into the half-margin cushion reserved for
/// later buffers.
pub struct StrictMargin(std::marker::PhantomData<*const ()>);

impl Drop for StrictMargin {
    fn drop(&mut self) { STRICT_MARGIN.with(|d| d.set(d.get() - 1)); }
}

/// Enforce the full `--vram-margin` on the current thread for the lifetime of the returned guard.
pub fn strict_margin() -> StrictMargin {
    STRICT_MARGIN.with(|d| d.set(d.get() + 1));
    StrictMargin(std::marker::PhantomData)
}

/// The `--vram-margin` floor check the backends share. The placement aims to keep the whole margin free (enforced via
/// `strict_margin`); a buffer the engine makes later (scratch, K/V growth) may take up to half of it, with one
/// warning, so a few MiB short of the margin does not fail a request. Past half the margin the allocation is refused
/// as out of memory.
pub fn check_margin(bytes: usize, free: usize, margin: usize) -> anyhow::Result<()> {
    if bytes + margin <= free { return Ok(()) }
    let strict = STRICT_MARGIN.with(|d| d.get() > 0);
    anyhow::ensure!(!strict && bytes + margin / 2 <= free, "out of memory: {} MiB requested with {} MiB of VRAM free would cut into \
        the {} MiB --vram-margin", bytes >> 20, free >> 20, margin >> 20);
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| crate::say!("VRAM: a {} MiB buffer uses part of the {} MiB --vram-margin ({} MiB free)", bytes >> 20, margin >> 20, free >> 20));
    Ok(())
}

/// Proof of a submitted host-read dependency. Only the issuing backend can mint it.
#[derive(Clone, Debug)]
pub struct HostSignal {
    pub(crate) timeline: std::sync::Arc<()>,
    pub(crate) value: std::num::NonZeroU64,
}

impl HostSignal {
    pub fn value(&self) -> u64 { self.value.get() }
}

pub type SignalWaiter = std::sync::Arc<dyn Fn(HostSignal) -> anyhow::Result<()> + Send + Sync>;

/// How long to wait for the kernel driver to count freed VRAM as free (amdgpu took 40 to 46 ms after the free on an
/// RX 9070 XT). Memory asked for before that can land in system memory without an error.
pub const FREE_SETTLE: std::time::Duration = std::time::Duration::from_millis(500);

/// The VRAM this process freed that the driver does not count as free yet. The driver's free bytes and this process's own
/// use have one sum whatever the process takes or frees, since its own use falls at once. What the sum lacks against its
/// value before the free is still to come, and what other programs held by then is not in it.
#[derive(Default)]
pub struct Returning(std::sync::Mutex<Option<(std::time::Instant, usize)>>);

impl Returning {
    /// Called before a free, with the sum of the driver's free bytes and this process's use. While an earlier free is still
    /// to come, the sum before that one stays.
    pub fn free(&self, sum: impl Fn() -> usize) {
        let (mut last, now) = (self.0.lock().unwrap(), sum());
        let before = last.filter(|x| x.0.elapsed() < FREE_SETTLE && x.1 > now).map_or(now, |x| x.1);
        *last = Some((std::time::Instant::now(), before));
    }
    /// The bytes still to come. None any more `FREE_SETTLE` after the last free: another program took them.
    pub fn out(&self, sum: impl Fn() -> usize) -> usize {
        let mut last = self.0.lock().unwrap();
        let out = last.filter(|x| x.0.elapsed() < FREE_SETTLE).map_or(0, |x| x.1.saturating_sub(sum()));
        if out == 0 { *last = None; }
        out
    }
}

/// An address range with memory bound under it from its start, in portions (`Backend::portions`).
/// An address past `bound` has no memory. The range and its memory go when the last clone drops.
pub trait Portions: Send + Sync {
    fn addr(&self) -> u64;
    fn len(&self) -> usize;
    /// The bytes of a portion (`bind_while`) and the step `bind_to` rounds its end up to; the last one is as long as the
    /// rest of the range.
    fn portion(&self) -> usize;
    /// The bytes from the range's start that have memory.
    fn bound(&self) -> usize;
    /// Bind the next portions until the range is full or `room`, asked with the bytes of each before it is taken, says
    /// no: the driver takes a portion the card has no room for all the same and keeps it in system memory.
    fn bind_while(&self, room: &mut dyn FnMut(usize) -> bool) -> anyhow::Result<()>;
    /// Bind all that is missing before `end` as one piece, whatever its size, `end` rounded up to a whole portion
    /// (Basalt's `ElasticArray::ensure`). The caller has counted the room.
    fn bind_to(&self, end: usize) -> anyhow::Result<()>;
    /// Take the memory of every piece that starts at `keep` bytes or behind away and give it back to the driver, after
    /// the queued work, and wait until the card counts it as free (at most `FREE_SETTLE`). On an error `bound` says
    /// what is left.
    fn unbind_from(&self, keep: usize) -> anyhow::Result<()>;
}

/// Most logits `Backend::logits_near` returns (`logits_near.comp`).
pub const LOGITS_NEAR: usize = 256;

pub trait Backend: Send {
    /// Direct CUDA stream access for the Qwen4 cache codec.
    fn cuda_device(&self) -> Option<&crate::cuda::Gpu> { None }
    fn vulkan_device(&self) -> Option<&crate::vulkan::Vk> { None }
    /// "cuda", "vulkan", "hip" or "metal".
    fn name(&self) -> &'static str;
    /// Activation representation expected by `gemvq`/`moe_gemv` when `xq == 0` for weight type `ty`.
    fn gemv_input(&self, ty: GgmlType) -> GemvInput {
        if ty.float_x() { GemvInput::F32 } else { GemvInput::Q8_32 }
    }
    /// Target device storage type for a tensor of type `ty` and semantic role `usage`.
    fn weight_storage_type(&self, ty: GgmlType, _usage: WeightUse) -> GgmlType {
        upload_type(ty)
    }
    /// The GPU's name as the driver reports it.
    fn device(&self) -> String;
    /// Tells physical cards apart: equal for two backends on one card. None when the driver does not say.
    fn card_id(&self) -> Option<[u8; 16]> { None }
    /// Create a lightweight handle sharing the same underlying GPU device/context for an auxiliary draft model.
    fn share(&self) -> anyhow::Result<Box<dyn Backend>> {
        anyhow::bail!("backend {} does not support device sharing", self.name())
    }
    /// Zeroed buffer of `bytes` (at least 1).
    fn alloc(&self, bytes: usize) -> anyhow::Result<Buf>;
    /// The step in which memory is best bound under an address range (`portions`), as the driver recommends it; 0 where
    /// there are none.
    fn bind_granule(&self) -> usize { 0 }
    /// An address range of `bytes` whose memory comes and goes in portions of `portion` bytes, none bound yet: device
    /// memory, or with `host` memory of the host that the device reads and writes; None where
    /// the device or its driver has no such memory.
    fn portions(&self, _bytes: usize, _portion: usize, _host: bool) -> anyhow::Result<Option<std::sync::Arc<dyn Portions>>> { Ok(None) }
    /// Keep `bytes` of this device's VRAM free (`--vram-margin`): an `alloc` of 1 MiB or more that would leave less
    /// fails as out of memory, so the caller's fallback runs instead of the desktop losing its framebuffer. 0, the
    /// default, sets no floor. Backends that do not check it ignore it.
    fn set_vram_margin(&self, _bytes: usize) {}
    /// Whether a prompt chunk may run on the kernels of `vulkan::nemo_chunk`, where the card takes them: off until a model asks.
    fn set_chunk_kernels(&self, _on: bool) {}
    /// Pre-allocate the growable int8 activation scratch for `bytes` at load time so the first full-chunk prompt
    /// does not hit `--vram-margin` after other processes lower free VRAM while idle. Returns `true` if reserved.
    fn reserve_q8(&self, _bytes: usize) -> anyhow::Result<bool> { Ok(false) }
    /// The VRAM this backend has yet to take for its own scratch, made at first use, when a prompt chunk of `rows` tokens multiplies
    /// matrices of up to `cols` columns: a plan that fills the card leaves that much.
    fn chunk_scratch_left(&self, _rows: usize, _cols: usize) -> usize { 0 }
    /// Zeroed buffer of `bytes` in host RAM the device reads over PCIe (CUDA: mapped pinned memory). Backends
    /// without it fall back to device memory.
    fn alloc_host(&self, bytes: usize) -> anyhow::Result<Buf> { self.alloc(bytes) }
    /// `alloc_host` for a cache only the GPU reads (a sparse layer's K/V): the CPU attention never touches it, so
    /// the memory need not be coherent with the CPU. HIP allocates it non-coherent here, which is measurably cheaper
    /// to read from the GPU; the default is `alloc_host`.
    fn alloc_host_gpu_reads(&self, bytes: usize) -> anyhow::Result<Buf> { self.alloc_host(bytes) }
    /// `bytes` of host RAM, with its host address, that the host reads at full speed and that a `htod` copies from in
    /// place, without the staging buffer: a home for experts outside VRAM (`--arena`). Not zeroed. Its bytes must not
    /// change while a copy from it may be queued. Ok(None): the backend has no such memory (the default) or no room.
    fn alloc_host_mapped(&self, _bytes: usize) -> anyhow::Result<Option<(Buf, *mut u8)>> { Ok(None) }
    /// Whether all of `data` lies in `alloc_host_mapped` memory of this device, so that `htod` and `htod_side_many`
    /// copy it in place.
    fn in_host_mapped(&self, _data: &[u8]) -> bool { false }
    /// Decode attention of `nt` tokens over a host-RAM cache (`alloc_host`) computed on the CPU, written to `out`
    /// with the output gate `qg` applied. Ok(false): not supported here, use `attn_decode_q`.
    fn attn_host(&self, _q: u64, _kc: &Buf, _vc: &Buf, _qg: u64, _out: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize) -> anyhow::Result<bool> { Ok(false) }
    fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()>;
    fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()>;
    /// Queue the read of `dst` instead of waiting for it, on the queue `beside` uses when there is one: the caller
    /// syncs before it reads `dst`. Backends without a second queue copy in place, as `dtoh` does.
    fn dtoh_async(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> { self.dtoh(src, off, dst) }
    /// Queue a read of immutable prefill activations beside routing, when supported.
    fn begin_prefill_read(&self, _src: &Buf, _offset: usize, _count: usize) -> anyhow::Result<Option<Box<dyn PrefillRead + '_>>> {
        Ok(None)
    }
    fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()>;
    /// Zero all of `dst`.
    fn memset(&self, dst: &Buf) -> anyhow::Result<()>;
    /// Free and total device memory in bytes.
    fn mem_info(&self) -> anyhow::Result<(usize, usize)>;
    /// This process's device memory in use, as the driver counts it; None when unknown.
    fn mem_used(&self) -> Option<usize> { None }
    /// Whether this device uses Unified Memory Architecture (host-backed allocations share physical
    /// memory with device allocations). Discrete GPUs return `false`.
    fn is_uma(&self) -> bool { false }
    /// Device-local bytes the driver's budget still counts as used although they were freed recently and the device
    /// has been synchronised since.
    fn freed_recent(&self) -> usize { 0 }
    /// Free device memory as the kernel driver counts it now, memory freed a moment ago still in use; None when unknown.
    fn free_now(&self) -> Option<usize> { None }
    /// The VRAM this process freed that `free_now` does not count yet (`Returning`).
    fn returning(&self) -> usize { 0 }
    /// Dump and reset per-kernel GPU profiling timestamps if enabled (`STRATA_VK_PROF=1`).
    fn dump_prof(&self) {}
    /// Wait for all queued device work.
    fn sync(&self) -> anyhow::Result<()>;
    /// `sync`, and the memory of dropped buffers is free for other programs after it.
    fn sync_freed(&self) -> anyhow::Result<()> { self.sync() }
    /// Time work queued on the main stream. Record a stop after joining any dependent streams.
    fn device_timer(&self) -> anyhow::Result<Option<Box<dyn DeviceTimer>>> { Ok(None) }
    /// A second queue for host-to-device copies, so they run beside the kernels (a prompt chunk's expert staging).
    /// `htod_side` queues a copy there; `side_mark`/`main_mark` record the point each queue has reached, and
    /// `main_waits`/`side_waits` hold the other queue there. A backend with one queue copies in order with its
    /// kernels, so these defaults are already correct.
    fn htod_side(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> { self.htod(src, dst, off) }
    /// Page-lock `data` (host memory that outlives this backend, such as the mapped model file), so `htod` from it
    /// is a DMA without a copy through a staging buffer. False when the backend does not do that.
    fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
        // SAFETY: the range is the borrowed slice.
        unsafe { self.pin_host_at(data.as_ptr() as usize, data.len()) }
    }
    /// `pin_host` for the `len` bytes at host address `addr`, for a range rounded out to whole pages: its edges can lie
    /// outside the tensors it covers, so no slice may be made of it.
    ///
    /// # Safety
    /// Every page the range touches is mapped, and stays mapped until `unpin_host_at` or the end of this backend. The
    /// backend may replace the whole pages inside the range by private copies of the same bytes (CUDA), so those must
    /// belong to a mapping that nothing writes to.
    unsafe fn pin_host_at(&self, _addr: usize, _len: usize) -> anyhow::Result<bool> { Ok(false) }
    /// The same as `pin_host` for pages the host writes into too (a prefill buffer evicted to RAM). False unless the backend can
    /// register those for writes: `pin_host` may have registered them read-only, and a copy into them would fail.
    fn pin_host_rw(&self, _data: &[u8]) -> anyhow::Result<bool> { Ok(false) }
    /// Release what `pin_host` registered over `data`, so the pages are evictable again. Backends that register
    /// nothing need nothing; a partial overlap with a registration fails silently.
    fn unpin_host(&self, data: &[u8]) { self.unpin_host_at(data.as_ptr() as usize, data.len()) }
    /// `unpin_host` for the `len` bytes at host address `addr`. Only looks the range up among the registered ones.
    fn unpin_host_at(&self, _addr: usize, _len: usize) {}
    /// Whether `pin_host` should be given only the experts that can stage (layers with experts outside the slots):
    /// true where registering may copy the pages into RAM (CUDA's fallback for a read-only mapping).
    fn pin_cold_only(&self) -> bool { false }
    /// Whether `--arena` keeps the experts in the mapped file, held in RAM and registered with the card (`weights::HeldPages`), so that a
    /// copy reads them there: HIP on a card with its own memory.
    fn copies_from_file(&self) -> bool { false }
    /// `pin_host` for a thread of its own, so the load does not wait for the expert pages' registration
    /// (`STRATA_MLOCK_EXPERTS`): a `htod` from pages registered meanwhile goes through the staging buffer until then.
    /// None where the backend registers on the loading thread only.
    fn pin_host_bg(&self) -> Option<Box<dyn Fn(&[u8]) -> anyhow::Result<bool> + Send>> { None }
    /// Copies (host bytes in `alloc_host_mapped` memory, device address) queued as `htod_side` queues one, in as few
    /// commands as they take: the experts a prompt stages for a layer. Their bytes must not change until the copies ran.
    fn htod_side_many(&self, copies: &[(&[u8], u64)]) -> anyhow::Result<()> {
        for &(s, d) in copies { self.htod_side(s, &Buf::new(d, s.len(), ()), 0)?; }
        Ok(())
    }
    /// Whether `data` lies in `alloc_host_mapped` memory, on HIP also in registered pages (`pin_host`), which the card copies from in place
    /// (`htod`, `htod_side_many`).
    fn copies_in_place(&self, _data: &[u8]) -> bool { false }
    /// `htod_side_many` after the main queue's mark `after`; returns the mark of the copies' end for `main_waits`.
    fn stage_many(&self, copies: &[(&[u8], u64)], after: usize) -> anyhow::Result<usize> {
        self.side_waits(after)?;
        self.htod_side_many(copies)?;
        self.side_mark()
    }
    /// Explicit asynchronous weight-streaming transfer capability for this backend/device.
    fn async_copy_capability(&self) -> AsyncCopyCapability { AsyncCopyCapability::Unsupported }
    /// Enable the copy path for asynchronous weight streaming on this model-owned backend.
    fn enable_stream_copy(&self) {}
    /// Order the next `copy_independent` transfer after a previously recorded `main_mark` on the compute queue,
    /// GPU-side, so a reused staging slot is never overwritten before its previous reader completes.
    fn copy_waits(&self, _main_mark: usize) -> anyhow::Result<()> { Ok(()) }
    /// Whether MoE layer streaming supports a partial GPU expert cache (CPU expert miss recovery).
    /// Backends whose MoE combines can stall and resume via conditional rendering (Vulkan) require
    /// every routed expert to remain resident in VRAM while layer streaming is active.
    fn moe_stream_partial_cache_supported(&self) -> bool { false }
    fn side_mark(&self) -> anyhow::Result<usize> { Ok(0) }
    fn main_waits(&self, _side_mark: usize) -> anyhow::Result<()> { Ok(()) }
    fn main_mark(&self) -> anyhow::Result<usize> { Ok(0) }
    fn side_waits(&self, _main_mark: usize) -> anyhow::Result<()> { Ok(()) }
    /// Run the ops `f` queues as the graph recorded under `key`, recording it on first use. `f` runs only when
    /// recording, so its ops must read per-call values from device memory.
    fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()>;
    /// Graphs kept now, and calls of `graph` so far that replayed one, and that ran `f` because no more are kept.
    #[cfg(test)]
    fn graph_counts(&self) -> [u64; 3] { [0; 3] }
    /// Free the graph recorded under `key`, if there is one. For a caller whose keys change as it runs (a graph holds
    /// device memory, and CUDA stops recording at a fixed number of them).
    fn graph_drop(&self, _key: u64) -> anyhow::Result<()> { Ok(()) }
    /// Whether the stream is recording a graph right now: no synchronous call may be issued inside one.
    fn capturing(&self) -> bool { false }
    /// Free every recorded graph, after buffers they use were replaced (a slot's KV cache grew).
    fn graph_clear(&self) -> anyhow::Result<()> { Ok(()) }
    /// Queue the ops of `f`, none of which reads what another writes, with no ordering among them (Vulkan: no
    /// barriers between them); ops after the batch see all their results.
    fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    /// Whether the ops of a `batch` run beside each other (CUDA: two streams, Vulkan: no barriers). Where they do not,
    /// the forward may merge a batched GEMV into an earlier launch instead.
    fn batch_overlaps(&self) -> bool { false }
    /// Queue the ops of `f` in order, its host copies beside its other ops (CUDA: on a side stream), so none of
    /// those ops may read what a copy writes. The copies see the ops before `f`. Ops after `f` see the copies of the
    /// `beside` before this one, not yet these: they run on beside the next `beside` too (`beside_join` waits).
    fn beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    /// Ops after this see the copies of every `beside` so far.
    fn beside_join(&self) -> anyhow::Result<()> { Ok(()) }
    /// The host copies of `f` on a stream of their own (CUDA), after the ops queued before and beside every op queued
    /// after, until `copy_join`. Unlike `beside`, the kernels `batch` puts on its second stream do not wait for them.
    fn copy_beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    /// Whether `copy_beside` puts its copies on a queue of their own, beside the ops queued after them.
    fn copy_beside_overlaps(&self) -> bool { false }
    /// Like `copy_beside`, for transfers whose buffers are already safe to write beside outstanding work.
    fn copy_independent(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
    /// Ops after this see the copies of the last `copy_beside` or `copy_independent`.
    fn copy_join(&self) -> anyhow::Result<()> { Ok(()) }
    /// Inside `copy_beside`: a mark after the copies queued so far, for `copy_wait`.
    fn copy_mark(&self) -> anyhow::Result<usize> { Ok(0) }
    /// Ops after this see the copies before mark `m` (where the backend has no marks: all of them, as `copy_join`).
    fn copy_wait(&self, _m: usize) -> anyhow::Result<()> { self.copy_join() }
    /// Submit the ops queued so far without waiting. Long prefills call it per layer: amdgpu resets the GPU when one
    /// submission runs over its timeout (10 s).
    fn kick(&self) -> anyhow::Result<()> { Ok(()) }
    /// Submit pending compute writes for host readback. Unsupported backends kick and return None.
    /// On Vulkan this requires pending work outside graph, batch and side recording.
    ///
    /// A router such as NemoChonk can overlap independent work with readback:
    /// ```ignore
    /// let wait = gpu.signal_waiter().context("no host readback")?;
    /// dispatch_router(gpu, mapped.addr())?;
    /// let ready = gpu.kick_signal()?.context("no completion")?;
    /// queue_independent_work(gpu)?;
    /// wait(ready)?;
    /// read_router_results(&mapped)?;
    /// ```
    fn kick_signal(&self) -> anyhow::Result<Option<HostSignal>> { self.kick()?; Ok(None) }
    /// Wait on this backend's host-read signal from any thread. Keep the coherent mapping alive
    /// and free of later writes through the read. A failed wait never authorizes a read.
    fn signal_waiter(&self) -> Option<SignalWaiter> { None }
    /// Whether `beside` really overlaps its copies with its other ops (else it queues them in order).
    fn beside_overlaps(&self) -> bool { false }
    /// Whether a block that splits the queues is running (`beside`, `batch`, a backend's own copy block): work outside
    /// it does not order against its copies, so a caller that needs every queue to meet must not run inside one.
    fn beside_active(&self) -> bool { false }
    /// Whether a MoE combine gave up waiting for the CPU worker since the last call (checked after a wait). Its layer
    /// added nothing and the rest of that submission was skipped: the caller waits for the worker and runs the
    /// forward again from that combine. Clears the flag. Backends whose combines never give up return false.
    fn stalled(&self) -> bool { false }
    /// Whether the prefill GEMM for `ty` runs on int8 tensor cores on this backend: the type policy of `Gpu::mmq`,
    /// gated on the device. Tests build their reference math from this, since the CUDA launcher takes the f16
    /// `gemm_*` path where the arch has no int8 tensor cores (sm_70) even for an int8 type.
    fn mmq(&self, ty: GgmlType) -> bool { crate::cuda::Gpu::mmq(ty) }
    /// Whether this backend runs the Volta (sm_70) CUDA fallbacks, whose kernels sum the same f16 products in
    /// another order than `mma.sync`. A cross-backend comparison against or from such a backend is by tolerance.
    fn volta(&self) -> bool { false }
    /// Zeroed host memory of `words` u32 that kernels read and write at the `Buf` address. The host pointer is
    /// valid while the `Buf` lives.
    fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)>;
    /// `host_mailbox` that the host reads far more of than the kernels do, one of whose invocations polls at a time.
    fn host_mailbox_read(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> { self.host_mailbox(words) }
    /// Register an optional async GPU<->CPU event pair covering the host mailbox `[mb_addr, mb_addr + bytes)`.
    fn moe_sync_for(&self, _mb_addr: u64, _bytes: usize) -> Option<std::sync::Arc<dyn MoeSync>> { None }
    /// Host memory of `bytes` that `dtod`, `get` and `put` reach, for state the device copies in and out rarely (the
    /// saved state of each `--parallel` slot), so that it takes RAM instead of VRAM. `None` where the backend has
    /// none; the caller then allocates VRAM.
    fn host_buf(&self, _bytes: usize) -> anyhow::Result<Option<Buf>> { Ok(None) }

    /// Refuse, before any weight is uploaded, if a pipeline these weight types (`GpuModel`'s upload types) need would
    /// exceed the device's shared-memory limit; `verbose` also lists each checked (kernel, specialization) pair.
    /// Vulkan computes it from the committed SPIR-V and the specialization constants; backends without a Workgroup
    /// shared-memory limit have nothing to check.
    fn preflight(&self, _types: &[GgmlType], _verbose: bool) -> anyhow::Result<()> { Ok(()) }

    fn upload_with_use(&self, t: &Tensor, usage: WeightUse) -> anyhow::Result<GpuTensor> {
        let gt = match self.weight_storage_type(t.ty, usage) {
            GgmlType::F32 if t.ty == GgmlType::F16 => {
                let f = f16_to_f32(t.data, t.rows * t.cols);
                let b = self.alloc(4 * f.len())?;
                // SAFETY: f32 has no padding or invalid byte patterns; hosts are little-endian (x86, aarch64).
                debug_assert!(cfg!(target_endian = "little"));
                self.htod(unsafe { std::slice::from_raw_parts(f.as_ptr().cast::<u8>(), 4 * f.len()) }, &b, 0)?;
                GpuTensor::new(GgmlType::F32, t.rows, t.cols, b)
            }
            ty => {
                let b = self.alloc(t.data.len())?;
                self.htod(t.data, &b, 0)?;
                GpuTensor::new(ty, t.rows, t.cols, b)
            }
        };
        Ok(gt.with_scale(t.scale))
    }

    fn upload(&self, t: &Tensor) -> anyhow::Result<GpuTensor> {
        self.upload_with_use(t, WeightUse::Other)
    }

    fn upload_raw(&self, t: &Tensor) -> anyhow::Result<GpuTensor> {
        let b = self.alloc(t.data.len())?;
        self.htod(t.data, &b, 0)?;
        Ok(GpuTensor::new(t.ty, t.rows, t.cols, b).with_scale(t.scale))
    }

    /// u16 words of a KV cache buffer for `n` values at head width `hd` in the K format (and, separately, the V
    /// format). `kv_row_words` is the size of one K buffer plus one V buffer.
    fn kv_words(&self, n: usize, hd: usize) -> usize;
    fn kv_words_v(&self, n: usize, hd: usize) -> usize { self.kv_words(n, hd) }
    fn kv_row_words(&self, n: usize, hd: usize) -> usize { self.kv_words(n, hd) + self.kv_words_v(n, hd) }
    /// GEMM over a tile list: for each tile, positions m0 .. m0 + cnt get y[m, 0..rows] = W_tile x[xrow[m]] (x row m
    /// when `xrow` is 0). `tiles` is a device array of [w, m0 | cnt << 32]. `act`: 0 stores, 1 computes
    /// y = silu(y) * result (SwiGLU with the gate already in y), 2 adds to y; `| SAME_X` as below. `n_x`: rows of x
    /// the tiles read.
    fn gemm(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()>;
    /// Whether `gemm` and `gemm_dense` run on int8 tensor cores for `ty` (the alternative is f16 products), so tests
    /// and callers build their reference the way this backend will.
    fn int8_gemm(&self, ty: GgmlType) -> bool;
    /// y[m] (op) W x[m] for positions m < n, x and y rows `x_stride` / `y_stride` floats apart.
    fn gemm_dense(&self, w: &GpuTensor, n: usize, x: u64, x_stride: usize, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()>;
    /// Whether `gemvn` (1 to 4 rows) or `gemm_dense` with `act` 0 takes `n` rows of `cols` floats on a matrix of type `ty` as the
    /// backend's own buffers are now, without growing one. The launch can still fail. False where that is not known.
    fn rows_ready(&self, _ty: GgmlType, _cols: usize, _n: usize) -> bool { false }
    fn prequant_gemm_x(&self, _w: &GpuTensor, _n: usize, _x: u64, _x_stride: usize) -> anyhow::Result<()> { Ok(()) }
    /// Only the memory `gemm_dense` keeps for `n` quantized rows of `w`'s input, where it quantizes them.
    fn reserve_gemm_x(&self, _w: &GpuTensor, _n: usize) -> anyhow::Result<()> { Ok(()) }
    /// y = W x (all rows of `w`).
    fn gemv(&self, w: &GpuTensor, x: u64, y: u64) -> anyhow::Result<()>;
    /// Touch `bytes` at device address `addr` (16-byte aligned) to pull them into the card's cache; `sink`: 4 bytes of scratch.
    fn prefetch(&self, _addr: u64, _bytes: usize, _sink: u64) -> anyhow::Result<()> { Ok(()) }
    /// y[t] = W x[t] for t < nt (1 to 4; x[t] at x + 4 * t * x_stride bytes, y[t] at y + 4 * t * y_stride); each
    /// weight block is read once for all nt.
    fn gemvn(&self, w: &GpuTensor, x: u64, x_stride: usize, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()>;
    /// `gemvn` that reads x pre-quantized by `quant_xq` at `xq` (0 = quantize x itself; float weights read x).
    fn gemvq(&self, w: &GpuTensor, x: u64, x_stride: usize, xq: u64, y: u64, y_stride: usize, nt: usize) -> anyhow::Result<()>;
    /// `gemvq` of `a` into `ya` and of `b` into `yb` on the same x (columns alike; output rows `a.rows` / `b.rows` apart).
    /// `gemvq2` of `nt` tokens (x rows `a.cols` apart, pre-quantized at `xq` when not 0) and then
    /// `hc_silu(ya, sc, nt * a.rows)`, in one launch where the backend can (false: nothing was run, the caller runs
    /// the two).
    fn gemvq2_silu(&self, _a: &GpuTensor, _b: &GpuTensor, _x: u64, _xq: u64, _ya: u64, _yb: u64, _sc: f32, _nt: usize) -> anyhow::Result<bool> { Ok(false) }
    fn gemvq2(&self, a: &GpuTensor, b: &GpuTensor, x: u64, x_stride: usize, xq: u64, ya: u64, yb: u64, nt: usize) -> anyhow::Result<()> {
        self.gemvq(a, x, x_stride, xq, ya, a.rows, nt)?;
        self.gemvq(b, x, x_stride, xq, yb, b.rows, nt)
    }
    /// Whether this backend supports indexed-row GEMV (`gemv_rows`).
    fn supports_gemv_rows(&self) -> bool { false }
    /// `y[i] = W[ids[i]] x` for `i < n_rows` (indexed subset of rows of `w`).
    fn gemv_rows(&self, _w: &GpuTensor, _x: u64, _ids: u64, _n_rows: usize, _y: u64) -> anyhow::Result<()> {
        anyhow::bail!("gemv_rows unsupported on this backend")
    }
    /// `y[t * n_rows + i] = W[ids[i]] x[t]` for `t < nt`, `i < n_rows`.
    fn gemv_rows_n(&self, w: &GpuTensor, x: u64, x_stride: usize, _xq: u64, ids: u64, n_rows: usize, y: u64, nt: usize) -> anyhow::Result<()> {
        for t in 0..nt {
            self.gemv_rows(w, x + (t * x_stride * 4) as u64, ids, n_rows, y + (t * n_rows * 4) as u64)?;
        }
        Ok(())
    }
    /// For j < k with ids[j] >= 0: y[j] = W_j x[j / xg], where W_j is the `rows` x `cols` matrix at w + ids[j] * stride
    /// bytes. `pair` = (w2, y2) also computes the same product for the matrices at byte offset w2 into the output at
    /// byte offset y2. `xq` (not 0): x pre-quantized by `quant_xq` (k / xg rows), read in place of x.
    fn moe_gemv(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64) -> anyhow::Result<()>;
    /// `moe_gemv` with an explicit upper bound `max_dup` on how many slots in `0..k` can share the same expert ID.
    #[allow(clippy::too_many_arguments)]
    fn moe_gemv_dup(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, max_dup: usize) -> anyhow::Result<()> {
        let _ = max_dup;
        self.moe_gemv(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq)
    }
    /// `moe_gemv` in about `blocks` thread blocks (more rows a warp): for weights read over PCIe (the host share),
    /// whose blocks wait on the link and would otherwise hold SMs the VRAM GEMVs beside them need.
    fn moe_gemv_blocks(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, ids: u64, k: usize, x: u64, x_stride: usize, xg: usize, y: u64, pair: Option<(i64, i64)>, xq: u64, blocks: usize) -> anyhow::Result<()> {
        let _ = blocks;
        self.moe_gemv(ty, rows, cols, w, stride, ids, k, x, x_stride, xg, y, pair, xq)
    }
    /// out = the first `rows` rows of `w` as floats (a test helper).
    fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> anyhow::Result<()>;
    /// Quantize `nt` rows of n floats (row t at x + 4 * t * x_stride bytes) for `gemvq` / `moe_gemv` into `out`:
    /// the nt rows of n int8 values, then their f32 scales (one per 32 values), nt * (n + n / 8) bytes in all.
    fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()>;
    /// `rows` rows: out[r] = rmsnorm(x[r]) * w.
    fn rms_norm(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32) -> anyhow::Result<()>;
    /// `rms_norm` that also writes its output quantized as `quant_xq` does to `xq` (when not 0), and first adds `res`
    /// (rows `x_stride` apart, when not 0) into x in place.
    fn rms_norm_q(&self, x: u64, x_stride: usize, w: u64, out: u64, out_stride: usize, n: usize, rows: usize, eps: f32, xq: u64, res: u64) -> anyhow::Result<()>;
    /// `rms_norm_streams` that also leaves `out` (rows of hc * n) quantized for the int8 GEMM, so the next GEMM with
    /// `SAME_X` on it need not. False (and nothing done, not even the norm) when the backend or the shape does not.
    fn rms_norm_streams_q8(&self, _x: u64, _w: u64, _out: u64, _n: usize, _hc: usize, _nt: usize, _eps: f32) -> anyhow::Result<bool> { Ok(false) }
    /// Per-stream RMSNorm of nt stacks of hc rows of n (contiguous) with the hc x n gamma `w`. `xq` not 0: the output
    /// also goes there as `quant_xq` writes nt rows of hc * n.
    fn rms_norm_streams(&self, x: u64, w: u64, out: u64, n: usize, hc: usize, nt: usize, eps: f32, xq: u64) -> anyhow::Result<()> {
        for s in 0..hc {
            let o = 4 * (s * n) as u64;
            self.rms_norm(x + o, hc * n, w + o, out + o, hc * n, n, nt, eps)?;
        }
        if xq != 0 { self.quant_xq(out, hc * n, hc * n, nt, xq)?; }
        Ok(())
    }
    /// out[r] = argmax of row r of x (`rows` rows of n floats), first index on ties.
    fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> anyhow::Result<()>;
    /// The logits of the row `x` within `range` of the best, queued without a readback: the device address of their number and, up to
    /// `LOGITS_NEAR` of them, the pairs (value bits, index) in no order, there until the next op that takes quantized-x scratch. None without it.
    fn logits_near(&self, _x: u64, _n: usize, _range: f32) -> anyhow::Result<Option<u64>> { Ok(None) }
    /// The greatest of the `n` logits at `x`, the first of equals, and its probability, queued: the address of its index and the probability (a
    /// u32, an f32) in the backend's scratch. None where it has no such kernel.
    fn nemo_guess(&self, _x: u64, _n: usize) -> anyhow::Result<Option<u64>> { Ok(None) }
    /// Top-`k` `(index, value)` pairs per row (descending; first index on ties) from `rows` contiguous rows of `n`
    /// f32s at `x`. Returns `Ok(None)` when unsupported or outside device kernel bounds so callers fall back to CPU.
    fn topk_rows(&self, _x: u64, _n: usize, _rows: usize, _k: usize) -> anyhow::Result<Option<Vec<(u32, f32)>>> {
        Ok(None)
    }
    /// Row r: vector r % per (n floats) of token r / per, tokens `stride` floats apart.
    fn l2_norm(&self, x: u64, n: usize, per: usize, stride: usize, rows: usize, eps: f32) -> anyhow::Result<()>;
    /// `heads` rows of `stride` floats, `per` per token; token t is at position step[0] + t.
    fn rope_neox(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rope_pairs(x, stride, heads, per, n_rot, step, base, 0, n_rot / 2)
    }
    /// Optional single-token projections of one quantized row into Q, K, V and gate.
    fn minicpm5_qkvg(&self, _w: [&GpuTensor; 4], _xq: u64, _out: [u64; 4]) -> anyhow::Result<bool> { Ok(false) }
    /// Rotate Q/K in place. True means the gate was also packed into the second half
    /// of each 2*hd head of packed, ready for the attention merge.
    fn minicpm5_rope(&self, q: u64, k: u64, _gate: u64, _packed: u64, hd: usize, nh: usize, nkv: usize, nt: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<bool> {
        self.rope_neox(q, hd, nt * nh, nh, n_rot, step, base)?;
        self.rope_neox(k, hd, nt * nkv, nkv, n_rot, step, base)?;
        Ok(false)
    }
    /// `rope_neox` of pairs `lo..hi` only.
    fn rope_pairs(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, step: u64, base: f32, lo: usize, hi: usize) -> anyhow::Result<()>;
    /// One position per axis, stored as four [position, _] pairs.
    fn rope_mrope(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, pos: u64, base: f32, sections: [usize; 4]) -> anyhow::Result<()> {
        self.rope_interleaved(x, stride, heads, per, n_rot, pos, base, sections, [true; 4])
    }
    /// Rotate a segment. Only axes marked in inc advance between tokens.
    fn rope_interleaved(&self, x: u64, stride: usize, heads: usize, per: usize, n_rot: usize, pos: u64, base: f32, sections: [usize; 4], inc: [bool; 4]) -> anyhow::Result<()> {
        for i in 0..n_rot / 2 {
            let axis = crate::ops::imrope_axis(i, sections);
            self.rope_pairs(x, stride, heads, if inc[axis] { per } else { heads }, n_rot, pos + 8 * axis as u64, base, i, i + 1)?;
        }
        Ok(())
    }
    /// `rms_norm` of `rows` heads of n (output rows of n), then `rope_neox` on them.
    fn rms_norm_rope(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32) -> anyhow::Result<()> {
        self.rms_norm(x, x_stride, w, out, n, n, rows, eps)?;
        self.rope_neox(out, n, rows, per, n_rot, step, base)
    }
    /// `rms_norm_rope` of the k heads (`per` per token), then `kv_store` of them and v (rows of n, like out).
    fn rms_norm_rope_kv(&self, x: u64, x_stride: usize, w: u64, out: u64, n: usize, rows: usize, eps: f32, per: usize, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()>;
    /// `rms_norm_rope` of the q heads (`qrows` rows, `qper` per token), then `rms_norm_rope_kv` of the k heads (rows of n).
    fn rms_norm_rope_qk(&self, q: u64, q_stride: usize, qw: u64, qo: u64, qrows: usize, qper: usize, k: u64, kw: u64, ko: u64, krows: usize, kper: usize,
                        n: usize, eps: f32, n_rot: usize, step: u64, base: f32, v: u64, kc: u64, vc: u64) -> anyhow::Result<()> {
        self.rms_norm_rope(q, q_stride, qw, qo, n, qrows, eps, qper, n_rot, step, base)?;
        self.rms_norm_rope_kv(k, n, kw, ko, n, krows, eps, kper, n_rot, step, base, v, kc, vc)
    }
    /// Whether `rms_norm_rope_pairs`, `sigmoid_mul` and the attention kernels run here (Muse Glimmer's device forward).
    fn has_rope_pairs(&self) -> bool { false }
    /// `rms_norm` in place of `rows` heads of `n` (`per` a token, the first token at position `pos`), then RoPE on
    /// neighbouring values (2i, 2i + 1), where `rope_neox` pairs i with i + n / 2. `base` 0: no rotation.
    fn rms_norm_rope_pairs(&self, _x: u64, _w: u64, _n: usize, _rows: usize, _per: usize, _eps: f32, _pos: usize, _base: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: RoPE on neighbouring pairs is not implemented", self.name())
    }
    /// x += y.
    fn add(&self, x: u64, y: u64, n: usize) -> anyhow::Result<()>;
    /// g = silu(g) * u.
    fn swiglu(&self, g: u64, u: u64, n: usize) -> anyhow::Result<()>;
    /// w[j] *= table[ids[j]] for j < k (Gemma 4: the per-expert down scale folded into the routing weights).
    fn gather_mul(&self, _w: u64, _ids: u64, _table: u64, _k: usize) -> anyhow::Result<()> { anyhow::bail!("{}: gather_mul not implemented", self.name()) }
    /// y[i] = sum over j < k of w[j] * ye[j * n + i], for i < n (overwrites y).
    fn wsum(&self, _y: u64, _ye: u64, _w: u64, _k: usize, _n: usize) -> anyhow::Result<()> { anyhow::bail!("{}: wsum not implemented", self.name()) }
    /// x[i] = (x[i] + y[i]) * s for i < n.
    fn add_scale(&self, _x: u64, _y: u64, _n: usize, _s: f32) -> anyhow::Result<()> { anyhow::bail!("{}: add_scale not implemented", self.name()) }
    /// For `rows` rows of `n`: g[r * gs + i] = gelu_tanh(g[r * gs + i]) * u[r * us + i] (Gemma 4's gated FFN; a fused
    /// gate/up row of 2n floats is `g` = y, `u` = y + n, both strides 2n).
    fn geglu(&self, _g: u64, _gs: usize, _u: u64, _us: usize, _n: usize, _rows: usize) -> anyhow::Result<()> { anyhow::bail!("{}: geglu not implemented", self.name()) }
    /// g = silu(min(g, lim)) * clamp(u, -lim, lim).
    /// NemoChonk recurrent layer, one token, after the conv: `mixed` (q, then r updates of k, then r of v), the raw
    /// `al` (h), `be` (r * h) and `gt` (h * dv) projections; updates the state `s` (h * dv rows of dk) and writes the
    /// gated, normed read `o` (h * dv). `dmin`: clamp of the log decay.
    #[allow(clippy::too_many_arguments)]
    fn nemo_gdp(&self, _mixed: u64, _al: u64, _be: u64, _gt: u64, _dtb: u64, _a: u64, _norm: u64, _s: u64, _o: u64,
                _h: usize, _dk: usize, _dv: usize, _r: usize, _scale: f32, _eps: f32, _dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_gdp not implemented", self.name())
    }
    /// NemoChonk recurrent layer, a chunk of `nt` tokens: the causal conv (4 taps) and SiLU of `qkv` [nt][ch] over the conv state
    /// `st` [3][ch] into `y`, with the first `nn` groups of 128 channels l2-normalized. `st` is not touched.
    fn nemo_conv_chunk(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _nt: usize, _nn: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_conv_chunk not implemented", self.name())
    }
    /// After `nemo_conv_chunk`: the conv state `st` becomes the last three rows of [state, qkv].
    fn nemo_conv_state(&self, _qkv: u64, _st: u64, _ch: usize, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_conv_state not implemented", self.name())
    }
    /// `nemo_gdp` for `nt` tokens in one launch: `mixed` [nt][ch] (conv output, q and k normalized), `al` [nt][h], `be` [nt][r * h],
    /// `gt` [nt][h * dv]; the state `s` goes through all the tokens; `o` is [nt][h * dv].
    #[allow(clippy::too_many_arguments)]
    fn nemo_gdp_scan(&self, _mixed: u64, _al: u64, _be: u64, _gt: u64, _dtb: u64, _a: u64, _norm: u64, _s: u64, _o: u64,
                     _h: usize, _dk: usize, _dv: usize, _r: usize, _nt: usize, _ch: usize, _scale: f32, _eps: f32, _dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_gdp_scan not implemented", self.name())
    }
    /// Optional Nano prompt scan. The caller lends the spent convolution input
    /// as workspace (nt * h * 704 floats). False leaves state and output untouched.
    #[allow(clippy::too_many_arguments)]
    fn nemo_gdp_wy(&self, _mixed: u64, _al: u64, _be: u64, _gt: u64, _dtb: u64, _a: u64, _norm: u64, _s: u64, _o: u64,
                   _scratch: u64, _h: usize, _nt: usize, _eps: f32, _dmin: Option<f32>) -> anyhow::Result<bool> { Ok(false) }
    /// Tokens `nemo_gdp_wy` wants at a time in a long chunk, with the convolution before it. 0: the whole chunk, or no blocked scan.
    fn nemo_gdp_wy_rows(&self) -> usize { 0 }

    /// `nemo_gdp_scan` with each token's decay, betas and inner products of the keys and the query computed ahead of the
    /// serial steps, into `rec` [nt][h][16] (scratch). Rounds differently from `nemo_gdp_scan`. `mid` (0: none): the state
    /// after the first token goes there, for a draft that may be taken back.
    #[allow(clippy::too_many_arguments)]
    fn nemo_gdp_ring(&self, _mixed: u64, _al: u64, _be: u64, _gt: u64, _dtb: u64, _a: u64, _norm: u64, _s: u64, _o: u64, _rec: u64, _mid: u64,
                     _h: usize, _dk: usize, _dv: usize, _r: usize, _nt: usize, _ch: usize, _scale: f32, _eps: f32, _dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_gdp_ring not implemented", self.name())
    }
    /// `nemo_conv_chunk`, `nemo_conv_state` and `nemo_gdp_ring` for `nt` tokens (1 to 4) in one launch (their bits: `nemo_gdp_token_exact`): projections `qkv`, conv state
    /// `conv` and weights `w`, the rest as there. No scratch. The conv state and the state after each token but the last go to `snaps`, one
    /// after another; `from` are the states before the first token, `conv` and `s` or among `snaps`.
    #[allow(clippy::too_many_arguments)]
    fn nemo_gdp_token(&self, _qkv: u64, _conv: u64, _w: u64, _al: u64, _be: u64, _gt: u64, _dtb: u64, _a: u64, _norm: u64, _s: u64, _o: u64, _snaps: (u64, u64), _from: (u64, u64),
                      _h: usize, _nt: usize, _scale: f32, _eps: f32, _dmin: Option<f32>) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_gdp_token not implemented", self.name())
    }
    /// Whether `nemo_gdp_token` has the bits of the kernels it stands for; everywhere it has the same for a token alone and among others.
    fn nemo_gdp_token_exact(&self) -> bool { false }
    /// Whether `nemo_gdp_token` runs, for heads of this shape.
    fn nemo_gdp_token_ok(&self, _dk: usize, _dv: usize, _r: usize) -> bool { false }
    /// NemoChonk block input of one token: `o = rms_norm(w[0] x[0] + w[1] x[1] + w[2] x[2]) * norm` over the three streams `x`
    /// (`n` floats each).
    fn nemo_read(&self, _x: u64, _w: u64, _norm: u64, _o: u64, _n: usize, _eps: f32) -> anyhow::Result<()> { anyhow::bail!("{}: nemo_read not implemented", self.name()) }
    /// NemoChonk block output of one token: the three streams `x` become `mix x + wr u` (`mix` 3x3 row-major).
    fn nemo_write(&self, _x: u64, _mix: u64, _wr: u64, _u: u64, _n: usize) -> anyhow::Result<()> { anyhow::bail!("{}: nemo_write not implemented", self.name()) }
    /// The stream write and the reads after it in one launch, the same bits: `add` (0: none) into `u` as `add` does, though `u` itself stays,
    /// `nemo_write` with it, then `nemo_read` for each of `reads` (weights, norm, output, floats from one token's output to the next), one or two.
    /// For `rows` tokens as `nemo_write_rows`.
    #[allow(clippy::too_many_arguments)]
    fn nemo_streams(&self, _x: u64, _mix: u64, _wr: u64, _u: u64, _add: u64, _reads: &[(u64, u64, u64, usize)], _n: usize, _eps: f32, _rows: usize) -> anyhow::Result<()> { anyhow::bail!("{}: nemo_streams not implemented", self.name()) }
    /// NemoChonk's Q, K, V, alpha, beta and gate of a prompt chunk of `n` rows side by side, their adapters in the weights. `again`: the weights of the call before;
    /// `half`: Q, K and V as rows of halves (`nemo_halves_ok`). False: nothing done.
    fn nemo_mixer_chunk(&self, _ws: &[&GpuTensor; 6], _n: usize, _x: u64, _xs: usize, _outs: &[(u64, usize); 6], _again: bool, _half: bool) -> anyhow::Result<bool> { Ok(false) }
    /// `gemm_dense` and `relu_sqr` on its result in one launch, with `half` into rows of halves. False: nothing done.
    #[allow(clippy::too_many_arguments)]
    fn gemm_relu_sqr(&self, _w: &GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _lim: f32, _half: bool) -> anyhow::Result<bool> { Ok(false) }
    /// `nemo_streams` with one read, which leaves only as the int8 rows of the product with `up` that comes next, its floats nowhere. False: nothing done.
    #[allow(clippy::too_many_arguments)]
    fn nemo_streams_i8(&self, _x: u64, _mix: u64, _wr: u64, _u: u64, _read: (u64, u64, u64, usize), _n: usize, _eps: f32, _rows: usize, _up: &GpuTensor, _half: bool) -> anyhow::Result<bool> { Ok(false) }
    /// Convolution and blocked scan of a recurrent mixer's `nt` tokens, `run` at a time; `half`: Q, K and V are halves. False: nothing done.
    #[allow(clippy::too_many_arguments)]
    fn nemo_scan_chunk(&self, _at: &NemoScan, _half: bool, _h: usize, _nt: usize, _run: usize, _eps: f32, _dmin: Option<f32>) -> anyhow::Result<bool> { Ok(false) }
    /// Whether the streams and block outputs of a prompt chunk, `n` floats wide, can be rows of halves (f16): then the three kernels below and `half` above run.
    fn nemo_halves_ok(&self, _n: usize) -> bool { false }
    /// Whether `gemm_dense` of `w` over a prompt chunk can write rows of halves, with `x` from rows of them too.
    fn gemm_writes_halves(&self, _w: &GpuTensor, _x: bool) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    fn nemo_streams_f16(&self, _x: u64, _mix: u64, _wr: u64, _u: u64, _uf: bool, _add: u64, _reads: &[(u64, u64, u64, usize)], _n: usize, _eps: f32, _rows: usize) -> anyhow::Result<()> { anyhow::bail!("{}: no streams of halves", self.name()) }
    #[allow(clippy::too_many_arguments)]
    fn nemo_read_f16(&self, _x: u64, _w: u64, _norm: u64, _o: u64, _n: usize, _eps: f32, _keep: bool, _rows: usize) -> anyhow::Result<()> { anyhow::bail!("{}: no streams of halves", self.name()) }
    #[allow(clippy::too_many_arguments)]
    fn nemo_conv_chunk_f16(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _nt: usize, _nn: usize) -> anyhow::Result<()> { anyhow::bail!("{}: no streams of halves", self.name()) }
    /// Whether `nemo_streams` runs.
    fn nemo_streams_ok(&self) -> bool { false }
    /// `nemo_read` on `rows` tokens: token r reads the streams at `x + r * 3n` and writes `o + r * n`.
    #[allow(clippy::too_many_arguments)]
    fn nemo_read_rows(&self, _x: u64, _w: u64, _norm: u64, _o: u64, _n: usize, _eps: f32, _rows: usize) -> anyhow::Result<()> { anyhow::bail!("{}: nemo_read_rows not implemented", self.name()) }
    /// `nemo_write` on `rows` tokens: token r updates the streams at `x + r * 3n` from `u + r * n`.
    fn nemo_write_rows(&self, _x: u64, _mix: u64, _wr: u64, _u: u64, _n: usize, _rows: usize) -> anyhow::Result<()> { anyhow::bail!("{}: nemo_write_rows not implemented", self.name()) }
    /// NemoChonk attention layer, one token: row `pos` of the K, V (f16-rounded) and indexer-key (layer-normed with `nw`, `nb`) caches.
    #[allow(clippy::too_many_arguments)]
    fn nemo_kv(&self, _k: u64, _v: u64, _ik: u64, _nw: u64, _nb: u64, _kc: u64, _vc: u64, _ic: u64, _pos: usize, _hd: usize, _id: usize, _eps: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_kv not implemented", self.name())
    }
    /// Bytes of a value of the indexer keys `nemo_select` reads and `nemo_kv_rows` writes: 4 (f32) or 2 (f16; the keys
    /// are f16 values, so both hold the same).
    fn idx_key_bytes(&self) -> usize { 4 }
    /// Nano's four 128-wide index heads. Write the best min(2048, nk-nt+t+1)
    /// causal key positions in ascending order to ids[t][2048]. Scratch is nt*nk words.
    #[allow(clippy::too_many_arguments)]
    fn nemo_select(&self, _q: u64, _w: u64, _k: u64, _scratch: u64, _ids: u64, _nt: usize, _nk: usize, _scale: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: Nano key selection unavailable", self.name())
    }
    /// Nano attention using nemo_select's position lists. Q and output are
    /// [nt][nh][256], K and V are [p0+nt][256], all f32.
    #[allow(clippy::too_many_arguments)]
    fn nemo_attend(&self, _q: u64, _k: u64, _v: u64, _ids: u64, _out: u64, _p0: usize, _nt: usize, _nh: usize, _scale: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: Nano sparse attention unavailable", self.name())
    }
    /// Can an indexed decode step append cache rows and attend without a host fallback?
    fn nemo_indexed_decode(&self, _nh: usize, _hd: usize) -> bool { false }

    /// NemoChonk attention layer, `nt` tokens of a prompt chunk: token t's K and V rows (`hd` floats at `k`, `v` + t hd)
    /// into the f16 caches `kc`, `vc` (row t, as `nemo_kv` rounds them) and its indexer key (`id` floats, layer-normed
    /// with `nw`, `nb`) into the cache `ic` (`idx_key_bytes`); with `hk` nonzero the same rounded values as f32 to `hk`, `hv`, `hi`
    /// as well. The `ih` indexer weights a token at `wi` go to `wo` times `ws`.
    #[allow(clippy::too_many_arguments)]
    fn nemo_kv_rows(&self, _k: u64, _v: u64, _ik: u64, _nw: u64, _nb: u64, _kc: u64, _vc: u64, _ic: u64, _wi: u64, _wo: u64, _hk: [u64; 3],
                    _nt: usize, _hd: usize, _id: usize, _ih: usize, _eps: f32, _ws: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_kv_rows not implemented", self.name())
    }
    /// NemoChonk attention, one token: `nh` query heads over one K/V head, softmax over the first `n` (<= 2048) cached keys.
    #[allow(clippy::too_many_arguments)]
    fn nemo_attn(&self, _q: u64, _kc: u64, _vc: u64, _o: u64, _n: usize, _hd: usize, _nh: usize, _scale: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_attn not implemented", self.name())
    }
    /// NemoChonk attention, a chunk of `nt` queries from position `p0`, plain causal over the `p0 + nt` (<= 2048) cached keys.
    #[allow(clippy::too_many_arguments)]
    fn nemo_attn_chunk(&self, _q: u64, _kc: u64, _vc: u64, _o: u64, _p0: usize, _nt: usize, _nh: usize, _hd: usize, _scale: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_attn_chunk not implemented", self.name())
    }
    /// Nemo prompt experts with the CPU Q8_K reduction order. Each tile holds a weight
    /// address, a first output row and a count of up to four input rows.
    fn nemo_iq(&self, _ty: GgmlType, _tiles: u64, _ntiles: usize, _ids: u64, _x: u64, _q: u64,
               _out: u64, _rows: usize, _cols: usize, _nx: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_iq not implemented", self.name())
    }
    /// Cascade 3 30B convolution and recurrent scan. Scratch and state are private to the call.
    fn cascade_scan(&self, _proj: u64, _params: u64, _hist: u64, _new_hist: u64, _xbc: u64, _state: u64, _out: u64, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("Cascade scan unavailable")
    }
    /// x = relu(lim * tanh(x / lim))^2 (`lim` <= 0: no clamp).
    fn relu_sqr(&self, _x: u64, _n: usize, _lim: f32) -> anyhow::Result<()> { anyhow::bail!("{}: relu_sqr not implemented", self.name()) }

    /// Nano expert down projection. The intermediate x is disposable.
    fn nemo_down(&self, ty: GgmlType, rows: usize, cols: usize, tiles: u64, n_tiles: usize, x: u64, n: usize, y: u64, lim: f32) -> anyhow::Result<()> {
        self.relu_sqr(x, n * cols, lim)?;
        self.gemm(ty, rows, cols, tiles, n_tiles, x, cols, n, 0, y, rows, 0)
    }
    /// The most tokens a decode step of NemoChonk takes on kernels that give each the bits it has alone (`k` picks of a latent of `nl`).
    fn nemo_step_rows(&self, k: usize, _nl: usize) -> usize { if 2 * k <= 32 { 2 } else { 1 } }
    /// Whether NemoChonk's decode token with the experts chosen on the card runs here (`nemo_moe_route`,
    /// `nemo_experts_1_f8_dev`, `nemo_moe_combine`).
    fn nemo_dev_route_ok(&self) -> bool { false }
    /// NemoChonk's router of a decode token, or of a token and its drafts (`rows`; every buffer holds them one after
    /// another), and the lookup of its picks, in one launch: the top `k` of `n_expert` experts
    /// as `ink_route` picks them (`ids`, `wts`), each with its resident flag from `res` (`slots`, -1 for the CPU) and its
    /// weight for the card's sum (`wh`, 0 for the CPU's picks). The picks go into the layer's mailbox `mb` too; when one
    /// missed, the latent `lat` (`nl` floats) goes there at word `h_off`, `miss` (n_expert counters) counts it, and REQ is
    /// raised with `seq`.
    #[allow(clippy::too_many_arguments)]
    fn nemo_moe_route(&self, _logits: u64, _bias: u64, _res: u64, _ids: u64, _wts: u64, _slots: u64, _wh: u64, _lat: u64, _mb: u64, _miss: u64,
                      _k: usize, _n_expert: usize, _nl: usize, _h_off: usize, _seq: u32, _rows: usize, _scale: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_moe_route not implemented", self.name())
    }
    /// NemoChonk's routed experts of a decode token with the picks on the device: k picks (workgroup y), the expert id
    /// at `ids[j]`, its address from the layer's table `tab[2 * id + side]` (side 0 in the up table, 1 the down one),
    /// skipped when `slots[j] < 0` (CPU). `x`: the E4M3 rows of `quant_f8` (hi then lo, `2 * cols` bytes a row), pick j's own when
    /// `per_slot`, else row 0, with its scale at `s`. `act` writes the clamped squared ReLU (`lim`) as halves into `y` (`k` x
    /// `rows`), else floats. The picks are those of `nt` tokens, `k / nt` each: the bits of a pick do not depend on `nt`.
    #[allow(clippy::too_many_arguments)]
    fn nemo_experts_1_f8_dev(&self, _rows: usize, _cols: usize, _tab: u64, _ids: u64, _slots: u64, _k: usize, _nt: usize, _x: u64, _s: u64, _y: u64,
                             _side: u32, _act: bool, _per_slot: bool, _lim: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_experts_1_f8_dev not implemented", self.name())
    }
    /// NemoChonk's MoE combine of a decode token with the picks on the device: `x` = `rms_norm` (weights `rnorm`, `eps`) of
    /// sum_j `wh[j]` * `ye[j]` plus the CPU worker's sum from `mb` (`y_off` words on) when a pick has `slots[j] < 0`; waits for the worker's DONE
    /// (`seq`) only then, raising the error word when the worker aborted (`abort` word).
    #[allow(clippy::too_many_arguments)]
    fn nemo_moe_combine(&self, _x: u64, _ye: u64, _wh: u64, _slots: u64, _mb: u64, _abort: u64, _k: usize, _nl: usize, _y_off: usize, _seq: u32, _rows: usize, _rnorm: u64, _eps: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_moe_combine not implemented", self.name())
    }
    /// Whether `nemo_report` and `nemo_table` work here, in memory the card does not cache.
    fn nemo_report_ok(&self) -> bool { false }
    /// `n` words from `src` into the mailbox `mb` at word `at`, then `seq` into its word `flag`: how far a decode step is, for the
    /// host to see while the card goes on.
    fn nemo_report(&self, _mb: u64, _flag: usize, _src: u64, _at: usize, _n: usize, _seq: u32) -> anyhow::Result<()> { anyhow::bail!("{}: nemo_report not implemented", self.name()) }
    /// The `n` changed entries listed in the mailbox `mb` from word `at` on into the expert tables at `tab` (`nemo_table.comp`).
    fn nemo_table(&self, _mb: u64, _at: usize, _n: usize, _tab: u64) -> anyhow::Result<()> { anyhow::bail!("{}: nemo_table not implemented", self.name()) }
    /// Whether a decode step can be submitted before its token is known (`nemo_token_wait`).
    fn nemo_ahead_ok(&self) -> bool { false }
    /// Queue a wait for the host to put `n` floats (the token's embedding) into the mailbox `mb` at word `at` and then `id` into its
    /// word `go`; they go into the three streams at `x`. The ops queued after it, up to `nemo_token_end`, are skipped when no token comes:
    /// the host raises `stop`, which its next wait for the card does by itself, and the kernel leaves `id` in word `left`. `words`: `go`,
    /// `stop`, `left` and `at`; `host`: the mailbox in host memory.
    #[allow(clippy::too_many_arguments)]
    fn nemo_token_wait(&self, _mb: u64, _host: usize, _words: [usize; 4], _x: u64, _n: usize, _id: u32) -> anyhow::Result<()> { anyhow::bail!("{}: nemo_token_wait not implemented", self.name()) }
    /// What is queued from here on runs whether the token comes or not.
    fn nemo_token_end(&self) {}
    /// The token comes (the caller raises `go` next), and what is queued from here on is the rest of its step: skipped where the kernel gave
    /// up a moment before (`stalled`). False when the wait was given up.
    fn nemo_token_go(&self) -> anyhow::Result<bool> { Ok(false) }
    /// A decode step is queued and the next one follows without a wait for the card: submit, and use the command buffers of the step before
    /// the one just queued, which the card is done with, again.
    fn step_turn(&self) -> anyhow::Result<()> { Ok(()) }
    /// Whether a kernel gave up waiting (`stalled`) in work the host has not waited for yet.
    fn gave_up(&self) -> bool { false }
    /// Hy4 flash attention with compressed KV (512+64), rotated queries (192+64)
    /// and one sink per head. idx holds nt+1 absolute offsets followed by row
    /// numbers, between 1 and 2048 per token. Output is [nt, nh, 512].
    #[allow(unused_variables)]
    fn hy4_attn(&self, qn: u64, q: u64, kv: u64, sink: u64, idx: u64, out: u64, nh: usize, nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("Hy4 attention unavailable")
    }
    fn swiglu_clamp(&self, _g: u64, _u: u64, _n: usize, _lim: f32) -> anyhow::Result<()> { anyhow::bail!("{}: swiglu_clamp not implemented", self.name()) }
    /// Whether `moe_f8` runs (E4M3 x E5M2 cooperative matrices). `quant_f8` runs without them on Vulkan.
    fn moe_f8_ok(&self) -> bool { false }
    /// `n` rows of `cols` floats (or halves, `f16`) to E4M3 rows (row r at q + qs r bytes): output row r from input row
    /// idx[r] (idx 0: r) at x + xs idx[r] values, scaled by a power of two that brings its largest |value| into
    /// [128, 256); s[r] gets the factor that undoes it. What the rounding left, rounded to E4M3 too, goes `cols`
    /// bytes further on in the row (qs at least 2 cols). `cols` and `xs` multiples of 4.
    #[allow(clippy::too_many_arguments)]
    fn quant_f8(&self, _x: u64, _xs: usize, _f16: bool, _idx: u64, _cols: usize, _n: usize, _q: u64, _qs: usize, _s: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: quant_f8 not implemented", self.name())
    }
    /// The routed experts' GEMM on 8-bit float cooperative matrices over a tile list as `gemm`'s (tiles of up to 128
    /// rows, or 256 with `big`): MXFP4 weights (`rows` x
    /// `cols`, cols a multiple of 64) times `quant_f8` rows (x, `xs` bytes apart, scales s; tile row r reads row
    /// xrow[first + r], or first + r for xrow 0; both parts of the rows multiplied in) into rows of y (`ys`
    /// values apart, rows and ys multiples of 8): floats, or with `lim` Some the squared ReLU of `relu_sqr` applied and
    /// stored as halves.
    #[allow(clippy::too_many_arguments)]
    fn moe_f8(&self, _tiles: u64, _n_tiles: usize, _big: bool, _rows: usize, _cols: usize, _x: u64, _xs: usize, _s: u64, _xrow: u64, _y: u64, _ys: usize, _lim: Option<f32>) -> anyhow::Result<()> {
        anyhow::bail!("{}: moe_f8 not implemented", self.name())
    }
    /// Whether `moe_f8_cols` and `nemo_down_cols` run.
    fn moe_f8_cols_ok(&self) -> bool { false }
    /// `moe_f8` without the activation for weights stored by column (`GgmlType::MXFP4Cols`), `rows` a multiple of 128: the
    /// same bits.
    #[allow(clippy::too_many_arguments)]
    fn moe_f8_cols(&self, _tiles: u64, _n_tiles: usize, _big: bool, _rows: usize, _cols: usize, _x: u64, _xs: usize, _s: u64, _xrow: u64, _y: u64, _ys: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: moe_f8_cols not implemented", self.name())
    }
    /// Whether `quant_i8`, `moe_i8_up` and `moe_i8_down` run: a prompt chunk's routed experts in fast mode, in 8-bit integers in place
    /// of `quant_f8` and `moe_f8`.
    fn moe_i8_ok(&self) -> bool { false }
    /// `quant_f8` to int8: each row over a factor of its own that brings its largest |value| to 127, to s.
    #[allow(clippy::too_many_arguments)]
    fn quant_i8(&self, _x: u64, _xs: usize, _idx: u64, _cols: usize, _n: usize, _q: u64, _qs: usize, _s: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: quant_i8 not implemented", self.name())
    }
    /// `moe_f8` with the squared ReLU of `lim` for `moe_i8_rows` rows, tiles of up to 256 rows, or 512 with `big`: [weights, first x row (a multiple
    /// of 16) | rows << 16 | first y row of the down << 32]: y in uint8 in tile order, `ys` bytes a row, each 64 values over a power of two of
    /// their own, whose exponent goes to `e` (rows / 64 bytes a row). `rows` a multiple of 128.
    #[allow(clippy::too_many_arguments)]
    fn moe_i8_up(&self, _tiles: u64, _n_tiles: usize, _big: bool, _rows: usize, _cols: usize, _x: u64, _xs: usize, _s: u64, _y: u64, _ys: usize, _e: u64, _lim: f32) -> anyhow::Result<()> {
        anyhow::bail!("{}: moe_i8_up not implemented", self.name())
    }
    /// The rows of `moe_i8_up` for tokens `idx`: from `nt` rows of `xs` bytes that `quant_i8` rounded with their factors right behind them, in tile
    /// order (16 rows x 16 bytes), the factors to s.
    #[allow(clippy::too_many_arguments)]
    fn moe_i8_rows(&self, _x: u64, _idx: u64, _q: u64, _s: u64, _xs: usize, _nt: usize, _rows: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: moe_i8_rows not implemented", self.name())
    }
    /// `moe_combine_seq` without a shared expert for the f16 rows of `moe_i8_down`, n a multiple of 256.
    #[allow(clippy::too_many_arguments)]
    fn moe_combine_f16(&self, _x: u64, _ye: u64, _wts: u64, _inv: u64, _k: usize, _n: usize, _t: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: moe_combine_f16 not implemented", self.name())
    }
    /// `moe_f8_cols` for the rows and exponents `moe_i8_up` stored, y in f16 or (`y32`) f32.
    #[allow(clippy::too_many_arguments)]
    fn moe_i8_down(&self, _tiles: u64, _n_tiles: usize, _big: bool, _rows: usize, _cols: usize, _x: u64, _xs: usize, _e: u64, _y: u64, _ys: usize, _y32: bool) -> anyhow::Result<()> {
        anyhow::bail!("{}: moe_i8_down not implemented", self.name())
    }
    /// The down side (`side` 1, an x row a pick, no activation) of `nemo_experts_1_f8_dev` for weights stored by column
    /// (`GgmlType::MXFP4Cols`), at most 4096 columns: the columns of a zero in x are not read: the
    /// same bits.
    #[allow(clippy::too_many_arguments)]
    fn nemo_down_cols(&self, _rows: usize, _cols: usize, _tab: u64, _ids: u64, _slots: u64, _k: usize, _nt: usize, _x: u64, _s: u64, _y: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: nemo_down_cols not implemented", self.name())
    }
    /// Whether `gemm_dense` and `gemvn` take `GgmlType::MXFP8Tiles`. `gemm_dense` multiplies in 8-bit integers, both factors rounded,
    /// and does so for Q8_0 and BF16 with `GpuTensor::i8x` too.
    fn mxfp8_tiles_ok(&self) -> bool { false }
    /// The same for `GgmlType::MXFP8Cols`: `gemvn` does not read the columns whose x is zero, `gemm_dense` takes an x without a value below 0.
    fn mxfp8_cols_ok(&self) -> bool { false }
    /// DeepSeek-V4.1 query (or de-roped output) rows for `mla_attn`: x rows (hd, `xs` apart) times `scale` into y rows
    /// (`ow` wide, `ys` apart), the last `n_rot` dims rotated in adjacent pairs by `cs` (cos, sin a pair; `inverse`
    /// de-ropes); dims hd..ow are zero but `sink + row % nh`, which is 1 (`sink` 0: none).
    fn ds_rope(&self, _x: u64, _xs: usize, _y: u64, _ys: usize, _rows: usize, _nh: usize, _hd: usize, _ow: usize, _n_rot: usize, _cs: u64, _inverse: bool, _scale: f32, _sink: usize) -> anyhow::Result<()> { anyhow::bail!("{}: ds_rope not implemented", self.name()) }
    /// Batched ds_rope reads one coefficient row per token. ds_transpose swaps
    /// the first two axes of an [outer, inner, width] array of 32-bit words.
    fn ds_prefill_chain(&self) -> bool { false }
    /// Make the buffer that `mla_attn` keeps for such a call, if it needs one.
    fn mla_reserve(&self, _nt: usize, _nh: usize, _hd: usize, _vd: usize, _nmax: usize) -> anyhow::Result<()> { Ok(()) }
    fn ds_transpose(&self, _x: u64, _y: u64, _outer: usize, _inner: usize, _width: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: ds_transpose not implemented", self.name())
    }
    /// Whether the kernels of DeepSeek-V4.1's hyper-connections (`ops::hc_collapse`, `rms_norm`, `rms_norm_w` and
    /// `hc_post`, to the bit) are loaded: `rows` tokens of four streams of `n` at `xs`, 24 coefficients a token at `c`.
    fn ds_hc(&self) -> bool { false }
    fn ds_hc_collapse(&self, _xs: u64, _c: u64, _y: u64, _rows: usize, _n: usize) -> anyhow::Result<()> { anyhow::bail!("{}: ds_hc_collapse not implemented", self.name()) }
    /// `w` (0: none) scales the columns after the norm.
    fn ds_hc_rms(&self, _x: u64, _w: u64, _y: u64, _rows: usize, _n: usize, _eps: f32) -> anyhow::Result<()> { anyhow::bail!("{}: ds_hc_rms not implemented", self.name()) }
    /// In place: `xs` takes the streams mixed with the sublayer's output `f`.
    fn ds_hc_post(&self, _xs: u64, _f: u64, _c: u64, _rows: usize, _n: usize) -> anyhow::Result<()> { anyhow::bail!("{}: ds_hc_post not implemented", self.name()) }
    /// Beta*tanh(gate/beta) * sigmoid(gate) * lb*tanh(up/lb) as in `situ`, directly quantized as `quant_xq` into `xq`.
    fn situ_q(&self, _y: u64, _n: usize, _rows: usize, _scale: u64, _beta: f32, _lb: f32, _xq: u64) -> anyhow::Result<()> { anyhow::bail!("{}: situ_q not implemented", self.name()) }
    /// `x[i] = cap * tanh(x[i] / cap)` for `i < n`.
    fn softcap(&self, _x: u64, _n: usize, _cap: f32) -> anyhow::Result<()> { anyhow::bail!("{}: softcap not implemented", self.name()) }
    /// Inkling's activation on `rows` rows of 2n floats at `y`, n gates then n ups: each gate becomes
    /// beta*tanh(gate/beta) * sigmoid(gate) * lb*tanh(up/lb) (`lb` not above 0: times the up as it is).
    fn situ(&self, _y: u64, _n: usize, _rows: usize, _scale: u64, _beta: f32, _lb: f32) -> anyhow::Result<()> { anyhow::bail!("{}: SITU not implemented", self.name()) }
    // Inkling 2's decode token and batched prefill on the device (`inkling2::device`); the host math is in `inkling2::forward`.
    /// Depth mix: `out[j]` (n floats each, j < nq) = the softmax-weighted sum of the RMS-normed states, scored by
    /// query row j of `q`. The states are the `nb` rows of `blocks` (the newest last) and `cur`.
    fn ink_mix(&self, blocks: u64, nb: usize, cur: u64, q: u64, nq: usize, out: u64, n: usize) -> anyhow::Result<()> {
        self.ink_mix_n(blocks, nb, cur, q, nq, out, n, 1)
    }
    /// Batched depth mix across `nt` tokens: `blocks` `[nb][nt][n]`, `cur` `[nt][n]`, `q` `[nq][n]`, `out` `[nq][nt][n]`.
    fn ink_mix_n(&self, _blocks: u64, _nb: usize, _cur: u64, _q: u64, _nq: usize, _out: u64, _n: usize, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// `count` loop controllers: `out[j] = cur_j - tanh(forget)*cur_j + tanh(gain)*msg[j]`, `cur_j` row
    /// `min(j, nins - 1)` of `cur`. `down` (`[rank][2n]`), `gain` and `forget` (`[rank][n]`) are f16, a controller
    /// after another. `gate`: `count * rank` floats of scratch.
    fn ink_ctrl(&self, down: u64, gain: u64, forget: u64, cur: u64, nins: usize, msg: u64, gate: u64, out: u64, n: usize, rank: usize, count: usize) -> anyhow::Result<()> {
        self.ink_ctrl_n(down, gain, forget, cur, nins, msg, gate, out, n, rank, count, 1)
    }
    /// Batched loop controllers across `nt` tokens: `cur` `[min(nins, count)][nt][n]`, `msg`/`out` `[count][nt][n]`,
    /// `gate` `[nt][count][rank]`.
    fn ink_ctrl_n(&self, _down: u64, _gain: u64, _forget: u64, _cur: u64, _nins: usize, _msg: u64, _gate: u64, _out: u64, _n: usize, _rank: usize, _count: usize, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// Short causal convolution with a residual, `out` may be `cur`: weights `w` `[channel][lag]`, the last
    /// `n_conv - 1` inputs in `hist` (advanced by `cur`), and input-dependent `taps` `[channel / per][lag]` or 0.
    fn ink_conv(&self, _cur: u64, _w: u64, _taps: u64, _hist: u64, _out: u64, _n: usize, _n_conv: usize, _per: usize) -> anyhow::Result<()> { anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name()) }
    /// Batched short causal convolution with a residual over `nt` tokens: `cur` and `out` (`[nt][n]`) must not alias;
    /// `taps` (`[nt][n / per][n_conv]`) may be 0. Advances `hist` by the last `n_conv - 1` inputs across `hist + cur`.
    fn ink_conv_batch(&self, _cur: u64, _w: u64, _taps: u64, _hist: u64, _out: u64, _n: usize, _n_conv: usize, _per: usize, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 batched conv not implemented", self.name())
    }
    /// `rows` rows of `w` (at most 128) floats at `x`, in place: times `scale` (per value, or 0), then each row
    /// scaled to an L2 norm of at most `thr`, or with `thr` 0 to an RMS of 1 (`eps`); then times `mul`. `dst` not 0:
    /// the result also goes there in the active KV layout.
    fn ink_clip(&self, x: u64, scale: u64, w: usize, rows: usize, thr: f32, eps: f32, mul: f32, dst: u64) -> anyhow::Result<()> {
        self.ink_clip_n(x, scale, w, rows, 1, thr, eps, mul, dst, 0, 1, 0, 0.0, 1.0)
    }
    /// Like `ink_clip`, for a V cache.
    fn ink_clip_v(&self, x: u64, scale: u64, w: usize, rows: usize, thr: f32, eps: f32, mul: f32, dst: u64) -> anyhow::Result<()> {
        self.ink_clip_n_v(x, scale, w, rows, 1, thr, eps, mul, dst, 0, 1, 0, 0.0, 1.0)
    }
    /// Batched `ink_clip` over `nt` tokens of `rows` rows each (`x`: `[nt][rows][w]`, `scale`: `[rows][w]` or 0).
    /// When `dst != 0`, stores token `tok` at KV row `(dst_at0 + tok) % dst_ring`. When `log_alpha != 0.0`,
    /// scales `mul` by `1 + log_alpha * ln(max((pos0 + tok + 1) / log_floor, 1))`.
    fn ink_clip_n(
        &self, _x: u64, _scale: u64, _w: usize, _rows: usize, _nt: usize,
        _thr: f32, _eps: f32, _mul: f32,
        _dst: u64, _dst_at0: usize, _dst_ring: usize,
        _pos0: usize, _log_alpha: f32, _log_floor: f32,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// Like `ink_clip_n`, for a V cache. Backends with one format for both halves treat it identically.
    fn ink_clip_n_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_at0: usize, dst_ring: usize,
        pos0: usize, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        self.ink_clip_n(x, scale, w, rows, nt, thr, eps, mul, dst, dst_at0, dst_ring, pos0, log_alpha, log_floor)
    }
    /// Graph-capturable `ink_clip_n`: reads `pos0` from device `i32` pointer `pos_ptr` (`dst_at0 = pos0 % dst_ring`).
    fn ink_clip_pos(
        &self, _x: u64, _scale: u64, _w: usize, _rows: usize, _nt: usize,
        _thr: f32, _eps: f32, _mul: f32,
        _dst: u64, _dst_ring: usize,
        _pos_ptr: u64, _log_alpha: f32, _log_floor: f32,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// Like `ink_clip_pos`, for a V cache.
    fn ink_clip_pos_v(
        &self, x: u64, scale: u64, w: usize, rows: usize, nt: usize,
        thr: f32, eps: f32, mul: f32,
        dst: u64, dst_ring: usize,
        pos_ptr: u64, log_alpha: f32, log_floor: f32,
    ) -> anyhow::Result<()> {
        self.ink_clip_pos(x, scale, w, rows, nt, thr, eps, mul, dst, dst_ring, pos_ptr, log_alpha, log_floor)
    }
    /// Fused K/V short causal convolution (`nc == 4`, `hd == 128`, `ne == 0`) + clip/RMSNorm + KV cache store
    /// over `nt` tokens in one dispatch (eliminates intermediate `k2`/`v2` DRAM round-trip and barrier).
    /// Returns `Ok(true)` if handled, `Ok(false)` to fall back to `ink_conv_fused` + `ink_clip_*`.
    #[allow(clippy::too_many_arguments)]
    fn ink_conv_clip_kv(
        &self, _cur: u64, _w: u64, _taps: u64, _hist: u64, _conv_log: u64, _dst: u64, _pos_ptr: u64,
        _nkv: usize, _hd: usize, _nc: usize, _nt: usize, _thr: f32, _eps: f32,
        _dst_at0: usize, _dst_ring: usize, _which: u32,
    ) -> anyhow::Result<bool> {
        Ok(false)
    }
    /// Paged clip + store: the paged half of `ink_clip`. Clips + scales the K/V value (the block-sum norm + the
    /// log-alpha position scaling), writes the clipped value back in place, then stores it quantized into the paged
    /// pool at the row the page table resolves for the cell `pos0 + tok` (the written cells' pages are resident by
    /// `prepare`), as `(phys * rows + row) * w + t` with `phys = slot * page_size + within` ‒ the same offset the
    /// paged attention kernels read, so `kv_put` writes the bytes `ldkv` reads back. `dst` is the layer's pool K (or
    /// V) base, `which` the K (0) or V (1) cache format, `page_table` the I32 page table. Supports KV_MODE 0/1/2/3;
    /// the turbo modes are not in yet.
    fn ink_clip_paged(
        &self, _x: u64, _scale: u64, _w: usize, _rows: usize, _nt: usize,
        _thr: f32, _eps: f32, _mul: f32, _dst: u64, _page_table: u64,
        _pos0: usize, _log_alpha: f32, _log_floor: f32, _which: u32, _page_size: usize,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: paged KV clip+store not implemented", self.name())
    }
    /// Attention of one token over `rows` key and value rows (`nkv * hd` wide in active KV format; the token's own row is `at`, the
    /// row before it `at - 1` modulo `rows`). Logit: q.k / sqrt(hd) + r.bias[distance] (distance < `ext`) - sink, a
    /// softmax with one more logit of 0, times sigmoid(gate). `hd` divides 128. `sc`: `nh * rows.div_ceil(64) * (hd + 2)`
    /// floats of scratch.
    fn ink_attn(&self, _q: u64, _r: u64, _sink: u64, _gate: u64, _k: u64, _v: u64, _bias: u64, _sc: u64, _out: u64, _rows: usize, _at: usize, _nh: usize, _nkv: usize, _hd: usize, _nr: usize, _ext: usize) -> anyhow::Result<()> { anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name()) }
    /// Graph-capturable `ink_attn`: reads `pos` from device `i32` pointer `pos_ptr`, sets `rows = min(pos + 1, ring)` and `at = pos % ring`,
    /// dispatching `max_rows.div_ceil(64)` chunks.
    fn ink_attn_pos(&self, _q: u64, _r: u64, _sink: u64, _gate: u64, _k: u64, _v: u64, _bias: u64, _sc: u64, _out: u64, _max_rows: usize, _ring: usize, _pos_ptr: u64, _nh: usize, _nkv: usize, _hd: usize, _nr: usize, _ext: usize) -> anyhow::Result<()> { anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name()) }
    /// Paged decode attention over the paged KV pool: one query token per head over `rows` key positions whose K/V rows
    /// are resolved through `page_table` (`page_table[logical / page_size]`: >= 0 a device-pool slot, `< 0` `-1 - ring`
    /// a ring-slot page) instead of a contiguous ring. `pool_k`/`pool_v`/`ring_k`/`ring_v` are the layer's pool and ring
    /// slot bases, `k_row`/`v_row` the mode's bytes per K/V row. Partials land in `sc` as `ink_attn`'s
    /// (`nh * rows.div_ceil(64) * (hd + 2)` floats); like `ink_attn`, the wrapper combines them with `gate` into `out`
    /// via `ink_attn_merge`. The decode half of the paged KV stream.
    fn ink_attn_paged(&self, _q: u64, _r: u64, _sink: u64, _gate: u64, _pool_k: u64, _pool_v: u64, _ring_k: u64, _ring_v: u64,
                      _page_table: u64, _bias: u64, _sc: u64, _out: u64, _rows: usize, _pos: usize, _nh: usize, _nkv: usize,
                      _hd: usize, _nr: usize, _ext: usize, _page_size: usize, _k_row: usize, _v_row: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: paged KV decode attention not implemented", self.name())
    }
    /// Batched causal Inkling 2 attention over `nt` query tokens starting at position `pos` (`hd` 32/64/128).
    /// When `kc_new != 0`, keys/values for `kp >= pos` read row `kp - pos` of `kc_new`/`vc_new` so SWA history `< pos` in `kc`/`vc` is preserved.
    /// `q`/`gate`/`out`: `[nt][nh][hd]`, `r`: `[nt][nh][nr]`, `sink`: `[nt][nh]`, `bias`: `[ext][nr]`.
    fn ink_attn_prefill(
        &self, _q: u64, _r: u64, _sink: u64, _gate: u64, _kc: u64, _vc: u64, _kc_new: u64, _vc_new: u64, _bias: u64, _out: u64,
        _pos: usize, _nt: usize, _nh: usize, _nkv: usize, _hd: usize, _nr: usize, _ext: usize, _ring: usize, _win: usize,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 prefill attention not implemented", self.name())
    }
    /// Graph-capturable `ink_attn_prefill`: reads `pos` from device `i32` pointer `pos_ptr`.
    #[allow(clippy::too_many_arguments)]
    fn ink_attn_prefill_pos(
        &self, _q: u64, _r: u64, _sink: u64, _gate: u64, _kc: u64, _vc: u64, _kc_new: u64, _vc_new: u64, _bias: u64, _out: u64,
        _pos_ptr: u64, _nt: usize, _nh: usize, _nkv: usize, _hd: usize, _nr: usize, _ext: usize, _ring: usize, _win: usize,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 graphable prefill attention not implemented", self.name())
    }
    /// Whether Inkling 2 GPU DSpark kernels (`dspark_mix_norm`, `dspark_markov`) are available on this backend.
    fn has_dspark_gpu(&self) -> bool { false }
    /// Fuse 4 target hidden states `[4][nt][n]` into `n_layer` normed+quantized draft layer inputs + 1 committed ctx row.
    #[allow(clippy::too_many_arguments)]
    fn dspark_mix_norm(
        &self, _feats: u64, _fuse_sm: u64, _norms: u64, _out_layers: u64, _xq_layers: u64, _ctx_cache: u64,
        _nt: usize, _keep: usize, _n: usize, _n_layer: usize, _pos0: usize, _xq_layer_stride: usize, _eps: f32,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: dspark_mix_norm not implemented", self.name())
    }
    /// Inkling 2 DSpark chained Markov RNN head glue op (mode 0 build_joint_in, 1 gru_update, 2 add2_logits).
    #[allow(clippy::too_many_arguments)]
    fn dspark_markov(
        &self, _w1: u64, _state: u64, _hidden: u64, _ctx_cache: u64, _joint_in: u64, _joint: u64, _bias: u64,
        _latent: u64, _drafts: u64, _pos_anchor: u64, _r: usize, _n: usize, _step: usize, _nv: usize, _vrows: usize,
        _mode: u32, _w1_ty: u32,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: dspark_markov not implemented", self.name())
    }
    /// Wave32 Split-K + GQA + Multi-Token Inkling 2 verify attention with fused `att_xq` output quantization.
    /// Returns `Ok(Some(att_xq_used))` if handled, `Ok(None)` to fall back to `ink_attn_prefill_pos`.
    #[allow(clippy::too_many_arguments)]
    fn ink_attn_verify(
        &self, _q: u64, _r: u64, _sink: u64, _gate: u64, _kc: u64, _vc: u64, _kc_new: u64, _vc_new: u64,
        _bias: u64, _sc: u64, _out: u64, _att_xq: u64, _pos_ptr: u64, _pos: usize, _nt: usize,
        _nh: usize, _nkv: usize, _hd: usize, _nr: usize, _ext: usize, _ring: usize, _win: usize, _splits: usize,
    ) -> anyhow::Result<Option<u64>> {
        Ok(None)
    }
    /// Single-dispatch fused short causal convolution over `nt` tokens with optional MoE sum (`ne > 0`),
    /// rollback `conv_log`, and residual `add_res`.
    #[allow(clippy::too_many_arguments)]
    fn ink_conv_fused(
        &self, _cur: u64, _wts: u64, _w: u64, _taps: u64, _hist: u64, _conv_log: u64, _o: u64, _add_res: u64,
        _n: usize, _nc: usize, _per: usize, _nt: usize, _ne: usize,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: ink_conv_fused not implemented", self.name())
    }
    /// Single-dispatch Inkling 2 verify hist backup (`mode = 0`) and hist rollback + SWA KV commit (`mode = 1`).
    #[allow(clippy::too_many_arguments)]
    fn ink_commit_verify(
        &self, _ptrs: u64, _hist_bak: u64, _conv_log: u64, _swa_kc_log: u64, _swa_vc_log: u64,
        _n_slot: usize, _kw: usize, _n: usize, _hm: usize, _verify_max: usize,
        _pos0: usize, _keep: usize, _nt: usize, _n_swa: usize, _rk: usize, _rv: usize, _mode: u32,
    ) -> anyhow::Result<bool> {
        Ok(false)
    }
    /// Fused depth mix + RMSNorm + optional `quant_x`.
    #[allow(clippy::too_many_arguments)]
    fn ink_mix_norm_q(
        &self, _blocks: u64, _nb: usize, _cur: u64, _q: u64, _nw: u64, _o: u64, _xq: u64,
        _n: usize, _nt: usize, _n_in: usize, _n_w: usize, _n_n: usize, _xq_stride_bytes: usize, _eps: f32,
    ) -> anyhow::Result<()> {
        anyhow::bail!("{}: ink_mix_norm_q not implemented", self.name())
    }
    /// Paged causal prefill attention over the paged KV pool: `nt` query tokens at positions `pos .. pos + nt - 1`,
    /// each attending to keys 0 .. its own position, with the K/V rows resolved through `page_table`
    /// (`page_table[key / page_size]`: >= 0 a device-pool slot, `< 0` `-1 - ring` a ring-slot page) instead of a
    /// contiguous cache. `pool_k`/`pool_v`/`ring_k`/`ring_v` are the layer's pool and ring slot bases. The online
    /// softmax (virtual sink logit 0), rel-pos bias and gate-sigmoid output as `ink_attn_prefill`'s. The prefill half
    /// of the paged KV stream.
    fn ink_attn_prefill_paged(&self, _q: u64, _r: u64, _sink: u64, _gate: u64, _pool_k: u64, _pool_v: u64,
                              _ring_k: u64, _ring_v: u64, _page_table: u64, _bias: u64, _out: u64, _pos: usize,
                              _nt: usize, _nh: usize, _nkv: usize, _hd: usize, _nr: usize, _ext: usize,
                              _page_size: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: paged KV prefill attention not implemented", self.name())
    }
    /// `acc[c] = (cpu ? cpu[c] : 0) + sum over e < ne of wts[e] * d[e * n + c]`.
    fn ink_ffn_sum(&self, acc: u64, d: u64, wts: u64, ne: usize, n: usize, cpu: u64) -> anyhow::Result<()> {
        self.ink_ffn_sum_n(acc, d, wts, ne, n, 1, cpu)
    }
    /// Batched `ink_ffn_sum` over `nt` tokens (`acc`/`cpu`: `[nt][n]`, `d`: `[nt][ne][n]`, `wts`: `[nt][ne]`).
    fn ink_ffn_sum_n(&self, _acc: u64, _d: u64, _wts: u64, _ne: usize, _n: usize, _nt: usize, _cpu: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: Inkling 2 device decode not implemented", self.name())
    }
    /// Inkling 2 sigmoid top-k router for `rows` tokens: picks top `k` from `logits` (`[rows, n_expert]`) using
    /// `sigmoid(logit) + bias`, writes indices `[rows, k]` to `ids`, normalized unbiased probs * `exp_scale` (* `dn_sc[id]`
    /// if non-null) to `wts`, and optional `gu_sc[id]` (or `1.0`) to `gsc_out`.
    /// Attention of `nt` queries, each over its own key list: row t of `idx` (`ns` u32 positions, the first `cnt[t]`
    /// valid) names the rows of the f16 caches `kc`/`vc` (`[(pos * nkv + g) * hd]`) that query t attends. `q` and
    /// `out` are f32 `[t][head][hd]`. Kolibri's sparse layers and NemoChonk's attention. Every query needs at least
    /// one key (each sees its own position): with `cnt[t]` 0 its output is undefined (Vulkan's one-K/V-head kernel
    /// writes 0, the general one divides by a zero sum).
    fn attn_sel(&self, _q: u64, _kc: u64, _vc: u64, _idx: u64, _cnt: u64, _out: u64, _nt: usize, _nh: usize, _nkv: usize, _hd: usize, _ns: usize, _scale: f32) -> anyhow::Result<()> { anyhow::bail!("{}: attention over key lists not implemented", self.name()) }
    /// `attn_sel` for a few queries (decode), the key lists split in chunks of `chunk` keys that run side by side and are
    /// merged after (Basalt's decode attention): `part` is scratch of `attn_sel_split_bytes`. Errors (nothing queued)
    /// where the backend lacks it for the shape; `attn_sel` then does it unsplit.
    #[allow(clippy::too_many_arguments)]
    fn attn_sel_split(&self, _q: u64, _kc: u64, _vc: u64, _idx: u64, _cnt: u64, _out: u64, _part: u64, _nt: usize, _nh: usize, _nkv: usize, _hd: usize, _ns: usize, _scale: f32, _chunk: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: split attention over key lists not implemented", self.name())
    }
    /// Lightning-indexer scores: out[t][j] = sum over heads h of max(q[t][h] . k[j], 0) * w[t][h]; q f32
    /// [nt][nh][hd], w f32 [nt][nh], k f32 [nk][hd]. The queries are the last nt of the nk positions; only the scores
    /// up to each query's own position (j <= nk - nt + t) are defined.
    fn idx_score(&self, _q: u64, _w: u64, _k: u64, _out: u64, _nt: usize, _nk: usize, _nh: usize, _hd: usize) -> anyhow::Result<()> { anyhow::bail!("{}: indexer scores not implemented", self.name()) }
    /// Absorbed MLA attention: `nh` heads of pre-scaled f32 queries (hd) over f16 latent rows `kc` (hd, V their first
    /// vd); query t sees `cnt[t]` keys, positions `idx[t * ns..]` or 0.. when `idx` is 0. `out`: f32 [t][head][vd].
    /// `qp` (not 0): the query dims from vd on are read there (rows `qps` apart) and `q` holds only the first vd
    /// (rows vd apart); all dims are scaled by `qsc`.
    fn mla_attn(&self, _q: u64, _kc: u64, _idx: u64, _cnt: u64, _out: u64, _nt: usize, _nh: usize, _hd: usize, _vd: usize, _ns: usize, _nmax: usize, _qp: u64, _qps: usize, _qsc: f32) -> anyhow::Result<()> { anyhow::bail!("{}: MLA attention not implemented", self.name()) }
    /// Attention of a vision encoder: each of the `n` rows of `q` sees all `n` keys (no mask). `q`, `k`, `v` and `out`
    /// are f32 `[n][nh][hd]`.
    /// Layer norm with bias of `rows` rows of `n` (vision encoder): out = (x - mean) / sqrt(var + eps) * w + b.
    fn vit_norm(&self, _x: u64, _out: u64, _w: u64, _b: u64, _rows: usize, _n: usize, _eps: f32) -> anyhow::Result<()> { anyhow::bail!("{}: vit_norm not implemented", self.name()) }
    /// y[r][c] = act(y[r][c] + bias[c]), rows `stride` floats apart; act 0 none, 1 GELU (tanh), 2 GELU (erf), 3 quick
    /// GELU, 4 SiLU. rows <= 65535.
    fn vit_bias(&self, _y: u64, _stride: usize, _bias: u64, _rows: usize, _cols: usize, _act: i32) -> anyhow::Result<()> { anyhow::bail!("{}: vit_bias not implemented", self.name()) }
    /// `ops::rope_vision` of Qwen3-VL tokens in 2x2 merge order (`m` the merge size, `mx` merged blocks a row), x
    /// [n][nh][hd]. n <= 65535.
    fn vit_rope(&self, _x: u64, _n: usize, _nh: usize, _hd: usize, _m: usize, _mx: usize, _base: f32) -> anyhow::Result<()> { anyhow::bail!("{}: vit_rope not implemented", self.name()) }
    /// Whether `gemm_x16` takes `w` (an F16 matrix).
    fn gemm_x16_ok(&self, _w: &GpuTensor) -> bool { false }
    /// The floats x[0, n) rounded to f16 at `out`, for `gemm_x16`; with `rest` (not 0) also what the rounding leaves of them, times
    /// 2048, as f16 there, for a second product where f16 is not enough. n even, |x| < 65504.
    fn to_f16(&self, _x: u64, _out: u64, _rest: u64, _n: usize) -> anyhow::Result<()> { anyhow::bail!("{}: to_f16 not implemented", self.name()) }
    /// y[m] = W x[m] for m < n like `gemm_dense` of an F16 matrix, the rows of x f16 too, `xs` halves apart: several products with
    /// one x, and matrices of thousands of rows, read x many times.
    fn gemm_x16(&self, _w: &GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize) -> anyhow::Result<()> { anyhow::bail!("{}: gemm_x16 not implemented", self.name()) }
    /// For `rows` rows of 2n floats side by side, a gate and its input: out = silu(x[0, n)) * x[n, 2n) * s, n values a row, with
    /// `rest` as `to_f16`. n a multiple of 512.
    fn swiglu_f16(&self, _x: u64, _out: u64, _rest: u64, _n: usize, _rows: usize, _s: f32) -> anyhow::Result<()> { anyhow::bail!("{}: swiglu_f16 not implemented", self.name()) }
    /// The neighbouring pairs (2i, 2i + 1) of every head of row t of `x` (f32 `[nh][hd]`, rows `xs` apart) turned by that row's
    /// angles, `tab` f32 `[n][hd / 2][cos, sin]`, into `out` `[n][nh][hd]` as f16: a 2-D RoPE whose angles the host worked out.
    /// n <= 65535.
    fn vit_rope_tab(&self, _x: u64, _xs: usize, _tab: u64, _out: u64, _n: usize, _nh: usize, _hd: usize) -> anyhow::Result<()> { anyhow::bail!("{}: vit_rope_tab not implemented", self.name()) }
    /// For `rows` rows of n side by side: x += y, then out = x / sqrt(mean(x^2) + eps) * w as f16 (the end of one part of a
    /// block and the norm of the next, for `gemm_x16`). n a multiple of 8, at most 4096.
    fn add_norm_f16(&self, _x: u64, _y: u64, _w: u64, _out: u64, _n: usize, _rows: usize, _eps: f32) -> anyhow::Result<()> { anyhow::bail!("{}: add_norm_f16 not implemented", self.name()) }
    /// The V of `vit_attn_x16` from f32 `[nh][hd]`, rows `vs` apart: f16 in tiles of 64 keys, each transposed,
    /// `[n / 64][nh][hd][64]`, the last one filled up with zeros.
    fn vit_v_tiles(&self, _v: u64, _vs: usize, _out: u64, _n: usize, _nh: usize, _hd: usize) -> anyhow::Result<()> { anyhow::bail!("{}: vit_v_tiles not implemented", self.name()) }
    /// Whether `vit_attn_x16` takes heads of `hd`.
    fn vit_x16_ok(&self, _hd: usize) -> bool { false }
    /// `vit_attn` for thousands of rows: `q` and `k` in f16, `v` as `vit_v_tiles` leaves it; the output is f32, with `half` f16.
    #[allow(clippy::too_many_arguments)]
    fn vit_attn_x16(&self, _q: u64, _k: u64, _v: u64, _out: u64, _half: bool, _n: usize, _nh: usize, _hd: usize, _scale: f32) -> anyhow::Result<()> { anyhow::bail!("{}: vit_attn_x16 not implemented", self.name()) }
    fn vit_attn(&self, _q: u64, _k: u64, _v: u64, _out: u64, _n: usize, _nh: usize, _hd: usize, _scale: f32) -> anyhow::Result<()> { anyhow::bail!("{}: vision attention not implemented", self.name()) }
    /// Whether `ink_slots` and `ink_ffn_sum_mb` exist here.
    fn ink_pool(&self) -> bool { false }
    /// Inkling 2 decode with an expert pool: the lookup of `ink_route`'s experts in `table` (`slots`, `wh`), the
    /// routing and on a miss `h` (nh floats, at word `h_off`) written to the CPU worker's mailbox `mb`.
    fn ink_slots(&self, _ids: u64, _wts: u64, _table: u64, _slots: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _h_off: usize, _step: u64, _k: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: no Inkling 2 expert pool kernels", self.name())
    }
    /// `ink_ffn_sum` of the pool's experts, plus the CPU worker's answer at word `y_off` of `mb` when one missed.
    fn ink_ffn_sum_mb(&self, _acc: u64, _d: u64, _wh: u64, _k: usize, _n: usize, _mb: u64, _y_off: usize, _step: u64, _slots: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: no Inkling 2 expert pool kernels", self.name())
    }
    fn ink_route(&self, _logits: u64, _bias: u64, _ids: u64, _wts: u64, _gu_sc: u64, _dn_sc: u64, _gsc_out: u64, _n_expert: usize, _k: usize, _exp_scale: f32, _rows: usize) -> anyhow::Result<()> { anyhow::bail!("{}: Inkling 2 router not implemented", self.name()) }
    /// Fused Inkling 2 MoE FFN (`ink_route` + `gate_up` + `situ_q` + `down`): backends may compact unique experts and
    /// launch `gate_up` and `down` via indirect dispatch so zero duplicate expert workgroups run.
    #[allow(clippy::too_many_arguments)]
    fn ink_moe_ffn(
        &self,
        rlogits: u64, bias: u64, ids: u64, wts: u64, gu_sc: u64, dn_sc: u64, gsc_out: u64,
        n_expert: usize, k: usize, exp_scale: f32, nt: usize,
        gu_ty: GgmlType, gu_rows: usize, gu_cols: usize, gu_w: u64, gu_stride: usize,
        dn_ty: GgmlType, dn_rows: usize, dn_cols: usize, dn_w: u64, dn_stride: usize,
        hn: u64, n: usize, xh: u64, y: u64, xq: u64, d: u64,
        nf: usize, beta: f32, lin_beta: f32,
    ) -> anyhow::Result<()> {
        let np = nt * k;
        self.ink_route(rlogits, bias, ids, wts, gu_sc, dn_sc, gsc_out, n_expert, k, exp_scale, nt)?;
        self.moe_gemv(gu_ty, gu_rows, gu_cols, gu_w, gu_stride, ids, np, hn, n, k, y, None, xh)?;
        if dn_ty.float_x() || nf % 32 != 0 {
            self.situ(y, nf, np, gsc_out, beta, lin_beta)?;
            self.moe_gemv_dup(dn_ty, dn_rows, dn_cols, dn_w, dn_stride, ids, np, y, 2 * nf, 1, d, None, 0, nt)
        } else {
            self.situ_q(y, nf, np, gsc_out, beta, lin_beta, xq)?;
            self.moe_gemv_dup(dn_ty, dn_rows, dn_cols, dn_w, dn_stride, ids, np, y, 2 * nf, 1, d, None, xq, nt)
        }
    }
    /// Rotated files (`config::Hadamard`): each of `rows` rows of n floats at `x` (times silu(x) * u first when `u` is
    /// not 0) becomes H (s x) per `block` values, written to `out`. `s`: the row's n signs as floats. With `perm` (n u32
    /// indices, not 0) value c of a row is x[perm[c]] of that row and `out` must not be `x`; otherwise `out` may be `x`.
    fn hadamard(&self, _x: u64, _u: u64, _s: u64, _perm: u64, _out: u64, _n: usize, _block: usize, _rows: usize) -> anyhow::Result<()> {
        anyhow::bail!("this file rotates its matrix inputs (prism.hadamard), which the {} backend does not do", self.name())
    }
    /// The SwiGLU of `rows` rows of n for a GEMV with quantized weights: either g = silu(g) * u (returns 0), or
    /// silu(g) * u quantized into `xq` as `quant_xq` does (returns xq, for the GEMV's xq; g is then left as is).
    fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, _xq: u64) -> anyhow::Result<u64> {
        self.swiglu(g, u, rows * n)?;
        Ok(0)
    }
    /// `swiglu_q` of two (g, u, n, rows, xq) sets into their xq in one launch where the backend can (true); false:
    /// nothing ran. Only for a backend whose `swiglu_q` quantizes (returns its xq).
    fn swiglu_q2(&self, _a: (u64, u64, usize, usize, u64), _b: (u64, u64, usize, usize, u64)) -> anyhow::Result<bool> { Ok(false) }
    fn ssm_gates(&self, beta: u64, g: u64, dt_bias: u64, a: u64, n: usize, nv: usize) -> anyhow::Result<()>;
    /// One token's causal conv and SiLU; then the first `nn` groups of 128 channels are l2-normalized as `l2_norm` does.
    fn conv_silu(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, nn: usize, eps: f32) -> anyhow::Result<()>;
    /// Scan `t` tokens (rows of y `ych` floats apart) through the DeltaNet state `s`.
    /// `snap`: room for `nsnap` states; the state after each of the first min(nsnap, t - 1) tokens is kept there.
    /// `interleave`: value head h reads key head h / (nv / nk), else h % nk.
    /// `dt_bias` not 0: beta and g are raw, and the kernel applies `ssm_gates` (with `dt_bias` and `a`) as it reads them.
    fn deltanet(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()>;
    /// `conv_silu` (no norm) of rows r = 0..states.len(), `ch` floats apart in qkv and y, each with its conv state
    /// states[r]; `tab` is a device table that holds states[r] at tab[2r], for a backend that does all rows in one launch.
    fn conv_silu_rows(&self, qkv: u64, tab: u64, states: &[u64], w: u64, y: u64, ch: usize, kw: usize, eps: f32) -> anyhow::Result<()> {
        let _ = tab;
        for (r, &s) in states.iter().enumerate() {
            let o = (4 * r * ch) as u64;
            self.conv_silu(qkv + o, s, w, y + o, ch, kw, 0, eps)?;
        }
        Ok(())
    }
    /// `deltanet` of one token a row (gates applied), row r at token r's place in y, beta, g and o, with its state
    /// states[r]; `tab` holds states[r] at tab[2r + 1] (as in `conv_silu_rows`).
    fn deltanet_rows(&self, y: u64, tab: u64, states: &[u64], beta: u64, g: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, ych: usize) -> anyhow::Result<()> {
        let _ = tab;
        for (r, &s) in states.iter().enumerate() {
            self.deltanet(y + (4 * r * ych) as u64, s, beta + (4 * r * nv) as u64, g + (4 * r * nv) as u64, 0, 0, o + (4 * r * nv * dv) as u64,
                          nk, nv, interleave, dk, dv, scale, 1, ych, 0, 0)?;
        }
        Ok(())
    }
    /// Stride (in tokens) between saved DeltaNet checkpoints in `snap` (`1` saves every token, `4` saves every 4th token).
    fn delta_snap_stride(&self) -> usize { 1 }
    fn deltanet_strided(&self, y: u64, s: u64, beta: u64, g: u64, dt_bias: u64, a: u64, o: u64, nk: usize, nv: usize, interleave: bool, dk: usize, dv: usize, scale: f32, t: usize, ych: usize, snap: u64, nsnap: usize, _snap_stride: usize) -> anyhow::Result<()> {
        self.deltanet(y, s, beta, g, dt_bias, a, o, nk, nv, interleave, dk, dv, scale, t, ych, snap, nsnap)
    }
    /// Causal conv + SiLU over `t` tokens of `ch` channels, then roll the conv state forward (snapshots as in `deltanet`).
    fn conv_seq(&self, qkv: u64, state: u64, w: u64, y: u64, ch: usize, kw: usize, t: usize, snap: u64, nsnap: usize) -> anyhow::Result<()>;
    /// Store one DFlash target layer at [token, layer, channel]. For hyper-connections,
    /// collapse streams with the same constant gate as decode. Scratch holds one tile.
    fn dflash_capture(&self, x: &Buf, out: &Buf, gate: &Buf, scratch: &Buf, n: usize, hc: usize, nt: usize, layer: usize, layers: usize) -> anyhow::Result<()> {
        let tile = if hc == 0 { nt } else { scratch.len() / (4 * n) };
        for start in (0..nt).step_by(tile) {
            let rows = tile.min(nt - start);
            let (src, base) = if hc > 0 {
                self.hc_mix(x.addr() + (4 * start * hc * n) as u64, gate.addr(), scratch.addr(), n, hc, rows)?;
                (scratch, 0)
            } else { (x, start) };
            self.batch(&mut || {
                for r in 0..rows {
                    self.dtod(src, 4 * (base + r) * n, out, 4 * ((start + r) * layers + layer) * n, 4 * n)?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }
    /// Grouped dynamic causal convolution for DFlash2 (`part = 0` prepare, `part = 1` finish).
    fn dflash2_conv(&self, x: u64, dyn_w: u64, base: u64, out: u64, h: usize, gs: usize, k: usize, t: usize, part: usize) -> anyhow::Result<()>;
    /// `qg` 0: no output gate.
    fn attn_prefill(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32) -> anyhow::Result<()> {
        self.attn_prefill_m(q, kc, vc, qg, out, step, t, nh, nkv, hd, scale, 0, 0, 0, 0)
    }
    /// `attn_prefill` where query row i sees only the keys whose 4-cell block has its bit set in row i of `qm` (`mw`
    /// words a row, rows up to `t` rounded up to 64; see `qsa_select`). `qm` 0: no mask. `sink` (0 = none): per-head
    /// attention-sink logits. `win` (0 = none): sliding-window width.
    fn attn_prefill_m(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize, scale: f32, qm: u64, mw: usize, sink: u64, win: usize) -> anyhow::Result<()>;
    fn gemm_grouped(&self, ty: GgmlType, rows: usize, cols: usize, tiles_dev: u64, tiles_host: &[u64],
                    x: u64, x_stride: usize, n_x: usize, xrow: u64, y: u64, y_stride: usize, act: i32) -> anyhow::Result<()> {
        self.gemm(ty, rows, cols, tiles_dev, tiles_host.len() / 2, x, x_stride, n_x, xrow, y, y_stride, act)
    }
    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_m_at(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, step: u64, t: usize, nh: usize, nkv: usize, hd: usize,
                         scale: f32, qm: u64, mw: usize, sink: u64, win: usize, _pos: usize) -> anyhow::Result<()> {
        self.attn_prefill_m(q, kc, vc, qg, out, step, t, nh, nkv, hd, scale, qm, mw, sink, win)
    }
    /// QSA gather prefill (head_dim 256): query row i attends only its `sel` row — the cell lists of `qsa_select`'s
    /// `mw` 0 mode, rows of `sst` ints (`[count, cells...]`; count -1: dense, keys 0 ..= step[0] + i). Same `q`, `qg`,
    /// `out` and scale as `attn_prefill_m`; no sink and no window. fp32 dots in the cell order (the tile path rounds
    /// q and the softmax weights to f16, so the two agree only to that rounding).
    fn attn_prefill_gather(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _step: u64, _t: usize, _nh: usize, _nkv: usize,
                           _hd: usize, _scale: f32, _sel: u64, _sst: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: QSA gather prefill not implemented", self.name())
    }
    /// `attn_prefill_gather` is available: prefill may hand eligible QSA rows to it at depth. False keeps the tile
    /// sweep for unsupported KV layouts or backends without a gather implementation.
    fn has_qsa_gather(&self) -> bool { false }
    /// First prompt position eligible for QSA gather: `idx_top_k` is the model's QSA selection width (`Model::qsa`;
    /// 0 when the model has no QSA). Backends may keep this experimental and disabled by default; HIP keeps its
    /// existing STRATA_QSA_GATHER policy and default.
    fn qsa_gather_min(&self, _idx_top_k: usize) -> Option<usize> {
        self.has_qsa_gather().then(|| std::env::var("STRATA_QSA_GATHER").ok()
            .and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(8 * 1024)).filter(|&n| n > 0)
    }
    /// QSA indexer keys (see `Model::qsa`): pool the blocks of 4 positions that the `t` raw keys (rows of 128) at
    /// positions step[0] .. complete into `pool` (rows of 128 per block: mean, rms norm with `w`, NEOX rope at the
    /// block's first position). `ring`: 4 rows of 128, the raw keys of the incomplete block (row = position % 4).
    /// `off`: positions a sliding K/V window dropped (step[0] is then a cache row, RoPE turns by row + off).
    fn qsa_pool(&self, _ik: u64, _ring: u64, _pool: u64, _w: u64, _step: u64, _t: usize, _n_rot: usize, _base: f32, _eps: f32, _off: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: QSA sparse attention not implemented", self.name())
    }
    /// QSA block selection for `rows` query rows at positions step[0] + r0 + i (rows of 4 normed, roped heads of 128 in
    /// `q`): scores into `score` (rows of `nbs`), then either cell lists into `sel` (rows of `sst` ints, `mw` 0) for
    /// `attn_decode_q`, or block masks into `mask` (rows of `mw` words) for `attn_prefill_m`. `top`: blocks kept.
    /// `win` > 0: a sliding K/V window (`kv_reserve`); only the blocks inside a row's last `win` positions compete. An SWA
    /// layer's window is not passed: selection ignores it, as before the K/V window existed.
    /// `par` (see `qsa_par_min`): the backend may select with its multi-block kernels. The output is the same either
    /// way; the launches are not, so a caller that records a graph keys it by `par`.
    fn qsa_select(&self, _q: u64, _pool: u64, _score: u64, _sel: u64, _mask: u64, _step: u64, _r0: usize, _rows: usize, _nbs: usize, _top: usize, _sst: usize, _mw: usize, _win: usize, _par: bool) -> anyhow::Result<()> {
        anyhow::bail!("{}: QSA sparse attention not implemented", self.name())
    }
    /// Positions from which a decode or verify step whose rows select may pass `par` to `qsa_select`.
    /// `usize::MAX`: never (the backend has only the one-block kernel).
    fn qsa_par_min(&self) -> usize { usize::MAX }
    fn moe_combine_seq(&self, x: u64, ye: u64, wts: u64, inv: u64, k: usize, sh: u64, sg: u64, n: usize, t: usize) -> anyhow::Result<()>;
    fn norm_gate(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32) -> anyhow::Result<()>;
    /// `norm_gate`, then either returns 0, or also writes o (all heads of a token as one row) quantized as `quant_xq`
    /// does to `xq` and returns xq, for the GEMV's xq.
    fn norm_gate_q(&self, o: u64, w: u64, z: u64, n: usize, heads: usize, eps: f32, _xq: u64) -> anyhow::Result<u64> {
        self.norm_gate(o, w, z, n, heads, eps)?;
        Ok(0)
    }
    /// `norm_gate_q` gating with sigmoid(z) in place of silu(z) (qwen4exp).
    fn norm_gate_sig(&self, _o: u64, _w: u64, _z: u64, _n: usize, _heads: usize, _eps: f32, _xq: u64) -> anyhow::Result<u64> {
        anyhow::bail!("{}: sigmoid-gated norm not implemented", self.name())
    }
    // qwen4exp hyper-connections (see `Model::hc_read`); the residual of a token is hc rows of n.
    /// x = silu(x * sc) over n values.
    fn hc_silu(&self, _x: u64, _sc: f32, _n: usize) -> anyhow::Result<()> { anyhow::bail!("{}: hyper-connections not implemented", self.name()) }
    /// out[t] = sum over streams c of xn[t][c] * sigmoid(g[t][c]) / hc, for t < nt.
    fn hc_mix(&self, _xn: u64, _g: u64, _out: u64, _n: usize, _hc: usize, _nt: usize) -> anyhow::Result<()> { anyhow::bail!("{}: hyper-connections not implemented", self.name()) }
    /// `hc_write` and then `rms_norm_streams` of the streams it wrote (into `xn`), in one launch where the backend can.
    /// `cnt`: `nt` zeroed u32 the fused kernel uses (and leaves zero) to clear `out` after every stream read it.
    /// `xq`: as in `rms_norm_streams`.
    fn hc_write_norm(&self, r: u64, out: u64, inj: u64, w: u64, xn: u64, n: usize, hc: usize, nt: usize, clear: bool, eps: f32, cnt: u64, xq: u64) -> anyhow::Result<()> {
        let _ = cnt;
        self.hc_write(r, out, inj, n, hc, nt, clear)?;
        self.rms_norm_streams(r, w, xn, n, hc, nt, eps, xq)
    }
    /// Whether `rms_norm_streams` and `hc_write_norm` write `xq` inside their own launch and `gemvq2_silu` reads it:
    /// the hyper-connection read then asks the norm for it. `n`: the stream width (n_embd).
    fn hc_norm_xq(&self, _n: usize) -> bool { false }
    /// `gemvn(up, lo, ..)` (x rows `up.cols` apart) into a scratch g and then `hc_mix_q(xn, g, out, n, hc, nt, xq)`, in
    /// one launch where the backend can (false: nothing was run, the caller runs the two). The scratch is not written.
    fn hc_up_mix_q(&self, _up: &GpuTensor, _lo: u64, _xn: u64, _out: u64, _n: usize, _hc: usize, _nt: usize, _xq: u64) -> anyhow::Result<bool> { Ok(false) }
    /// `hc_mix`, then `quant_xq` of its output into `xq` when `xq` is not 0, in one launch where the backend can.
    fn hc_mix_q(&self, xn: u64, g: u64, out: u64, n: usize, hc: usize, nt: usize, xq: u64) -> anyhow::Result<()> {
        self.hc_mix(xn, g, out, n, hc, nt)?;
        if xq != 0 { self.quant_xq(out, n, n, nt, xq)?; }
        Ok(())
    }
    /// Stream c of r[t] += out[t] * 2 sigmoid(inj[t][c] / hc), for t < nt; `clear`: zero out afterwards.
    fn hc_write(&self, _r: u64, _out: u64, _inj: u64, _n: usize, _hc: usize, _nt: usize, _clear: bool) -> anyhow::Result<()> { anyhow::bail!("{}: hyper-connections not implemented", self.name()) }
    /// Apply a loaded control vector to `nt` tokens of `hc` residual streams (`r`).
    /// `on_stride == 0` broadcasts `on[0]`; `on_stride == 1` reads `on[t]` per token row.
    #[cfg(feature = "cvec")]
    fn cvec_apply(&self, _r: u64, _dir: u64, _s: u64, _on: u64, _mode: i32, _layer: i32, _n: usize, _hc: usize, _nt: usize, _on_stride: i32) -> anyhow::Result<()> {
        anyhow::bail!("{}: control vector not implemented", self.name())
    }
    /// PLE gate (see `Model::ple`): key and query rows of hc * n per token, value rows of n.
    fn ple_gate(&self, _key: u64, _query: u64, _value: u64, _gated: u64, _n: usize, _hc: usize, _nt: usize) -> anyhow::Result<()> { anyhow::bail!("{}: PLE not implemented", self.name()) }
    /// PLE conv and residual add for nt tokens at positions step[0] .. (rows of d); `ring`: 16 rows of d.
    fn ple_conv(&self, _r: u64, _gated: u64, _norm: u64, _kw: u64, _ring: u64, _step: u64, _d: usize, _nt: usize) -> anyhow::Result<()> { anyhow::bail!("{}: PLE not implemented", self.name()) }
    /// Store `t` tokens of `n` values at positions step[0] ...
    fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> anyhow::Result<()>;
    /// Decode attention for `nt` query tokens, token t over positions 0 ..= step[2 t] (rows of q, qg, out and step per
    /// token, `part` holds `nh * ATT_SPLITS * (hd + 2)` floats per token). `qg` 0: no output gate.
    fn attn_decode(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, nt: usize) -> anyhow::Result<()> {
        self.attn_decode_gq(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, att_gqa_min(), nt, 0, 0)
    }
    /// `attn_decode_gq`, also writing `out` quantized for `gemvq` into `xq` where supported; returns the xq to use (0: none).
    /// `sel` not 0: QSA cell lists from `qsa_select` (rows of `sst` ints per token). `sink` (0 = none): per-head
    /// attention-sink logits. `win` (0 = none): sliding-window width.
    fn attn_decode_q(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, _xq: u64, sel: u64, _sst: usize, sink: u64, win: usize) -> anyhow::Result<u64> {
        anyhow::ensure!(sel == 0, "{}: QSA sparse attention not implemented", self.name());
        self.attn_decode_gq(q, kc, vc, qg, out, part, step, nh, nkv, hd, scale, gq_min, nt, sink, win)?;
        Ok(0)
    }
    /// Non-causal multi-token GQA attention + fused `quant_xq` for DSpark (`bs <= 8`, `hd == 128`, `G = nh / nkv`).
    #[allow(clippy::too_many_arguments)]
    fn dspark_attn_q(&self, q: u64, kc: u64, vc: u64, out: u64, scratch: u64, step_full: u64,
        nh: usize, nkv: usize, hd: usize, scale: f32, bs: usize, xq: u64, win: usize, _splits: usize) -> anyhow::Result<u64> {
        self.attn_decode_q(q, kc, vc, 0, out, scratch, step_full, nh, nkv, hd, scale, i32::MAX, bs, xq, 0, 0, 0, win)
    }
    /// `kv_store` into the layer's paged pool: each written token's cell resolves through `page_table` (the written
    /// pages are resident by `prepare`, so their entries are pool slots) and the K/V rows land at the pool's physical
    /// rows, position-major like the contiguous cache. `pool_k`/`pool_v` the layer's K/V pool bases. Supports
    /// KV_MODE 0..3; the turbo modes are not in yet (written pages never stream, so no ring side).
    fn kv_store_paged(&self, _k: u64, _v: u64, _pool_k: u64, _pool_v: u64, _page_table: u64, _n: usize, _t: usize,
                      _step: u64, _hd: usize, _page_size: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: paged KV store not implemented", self.name())
    }
    /// `attn_decode_q` over the paged KV pool: `pool_k`/`pool_v` the layer's K/V pool bases, a streamed page's rows
    /// read from the ring slot bases `ring_k`/`ring_v`, and each key position resolves through `page_table`
    /// (`page_table[key / page_size]`: >= 0 a pool slot, < 0 `-1 - ring` a ring-slot page). The query rows, gate,
    /// partials, QSA cell lists, sink and window are as `attn_decode_q`'s; `attn_merge` combines the partials as there.
    fn attn_decode_q_paged(&self, _q: u64, _pool_k: u64, _pool_v: u64, _ring_k: u64, _ring_v: u64, _page_table: u64,
                           _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize,
                           _scale: f32, _gq_min: i32, _nt: usize, _page_size: usize, _xq: u64, _sel: u64,
                           _sst: usize, _sink: u64, _win: usize) -> anyhow::Result<u64> {
        anyhow::bail!("{}: paged decode attention not implemented", self.name())
    }
    /// `attn_prefill_m` over the paged KV pool: `nt` query tokens at positions `step[0] .. step[0] + t - 1`, each
    /// attending its causal keys through `page_table` (as `attn_decode_q_paged` resolves them). The QSA mask
    /// (`qm`/`mw`), sink and window are as `attn_prefill_m`'s.
    fn attn_prefill_m_paged(&self, _q: u64, _pool_k: u64, _pool_v: u64, _ring_k: u64, _ring_v: u64, _page_table: u64,
                            _qg: u64, _out: u64, _step: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize,
                            _scale: f32, _page_size: usize, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: paged prefill attention not implemented", self.name())
    }
    /// Whether `rms_norm_rope_qk_rows` and `attn_rows` exist here (`GpuModel::step_batch` needs them).
    fn kv_rows(&self) -> bool { false }
    /// `rms_norm_rope_qk` for `nt` tokens of different sequences: token t is at position `step[2t]` and stores its K
    /// and V in the caches whose addresses are `kvt[2t]` and `kvt[2t + 1]` (u64 each).
    fn rms_norm_rope_qk_rows(&self, _q: u64, _q_stride: usize, _qw: u64, _qo: u64, _nh: usize, _k: u64, _kw: u64, _ko: u64, _nkv: usize, _hd: usize, _eps: f32, _n_rot: usize,
                             _step: u64, _base: f32, _v: u64, _kvt: u64, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: no per-row KV kernels", self.name())
    }
    /// `attn_decode_gq` with `gq_min` 0 for `nt` tokens of different sequences, with the caches of
    /// `rms_norm_rope_qk_rows`; `part` holds `nt` rows of the split partials. `splits` (1 ..= ATT_SPLITS): blocks a
    /// head group; many short rows run faster with few.
    fn attn_rows(&self, _q: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize, _sink: u64, _win: usize, _kvt: u64,
                 _splits: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: no per-row KV kernels", self.name())
    }
    /// `attn_decode` that shares K/V loads across a GQA group from `gq_min` positions on (tests use 0 to force it).
    fn attn_decode_gq(&self, q: u64, kc: u64, vc: u64, qg: u64, out: u64, part: u64, step: u64, nh: usize, nkv: usize, hd: usize, scale: f32, gq_min: i32, nt: usize, sink: u64, win: usize) -> anyhow::Result<()>;
    /// Route `t` tokens (logit rows of n, ids / wts rows of k). `sigmoid` selects sigmoid scores instead of softmax.
    fn router_topk(&self, p: u64, n: usize, k: usize, extra_scale: f32, ids: u64, wts: u64, t: usize, sigmoid: bool) -> anyhow::Result<()>;
    /// MiniCPM5's biased selection and unbiased normalized weights for prefill rows.
    fn minicpm5_router_topk(&self, _p: u64, _bias: u64, _n: usize, _k: usize, _extra_scale: f32, _ids: u64, _wts: u64, _t: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: MiniCPM5 routing is not implemented", self.name())
    }
    /// MiniCPM5 selects sigmoid router scores plus bias, but weights the chosen experts with the unbiased scores.
    fn minicpm5_moe_route(&self, _p: u64, _bias: u64, _n: usize, _k: usize, _extra_scale: f32, _table: u64, _ids: u64, _wts: u64, _slots: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _h_off: usize, _step: u64, _t: usize, _pid: u64, _hid: u64, _hmin: i32) -> anyhow::Result<()> {
        anyhow::bail!("{}: MiniCPM5 routing is not implemented", self.name())
    }
    /// Multiply an attention output by the sigmoid of a separate, equally sized gate.
    fn sigmoid_mul(&self, _x: u64, _gate: u64, _n: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: MiniCPM5 attention gate is not implemented", self.name())
    }
    /// Decode routing: `router_topk`, the expert cache lookup (slots[j] = table[ids[j]], -1 = not resident; wh[j] =
    /// wts[j] on a hit, else 0), then the routing and (on a miss) `h` (rows of nh) written to the layer mailbox at
    /// `mb` and its request flag raised. `mb` = 0 skips every mailbox store where `moe_mailbox_optional` holds. `pid`
    /// (0 = none) receives the last token's ids, the prediction the next token's prefetch uses.
    /// `hid`, `hmin`: the host share (see moe_route in kernels.cu); 0, 0 without one. Only CUDA takes it
    /// (`host_share`); the others leave every missed expert to the CPU.
    fn moe_route(&self, p: u64, n: usize, k: usize, extra_scale: f32, table: u64, ids: u64, wts: u64, slots: u64, wh: u64, h: u64, mb: u64, nh: usize, h_off: usize, step: u64, t: usize, pid: u64, sigmoid: bool, hid: u64, hmin: i32) -> anyhow::Result<()>;
    /// `mb` = 0: no CPU part. Otherwise adds the CPU result at word `y_off` of the mailbox once its done flag is `seq`.
    fn moe_combine(&self, x: u64, ye: u64, w: u64, k: usize, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, slots: u64, n: usize, t: usize) -> anyhow::Result<()>;
    /// Whether `moe_route`/`moe_combine` accept `mb = 0`, i.e. a fully resident expert cache costs the CPU worker
    /// nothing (no mailbox traffic at all). False where the kernels read the mailbox unconditionally (Vulkan).
    /// Most tokens of one `gemvn`/verify forward: 4 unless the backend's kernels take `cpu_worker::TMAX`.
    fn verify_rows(&self) -> usize { 4 }
    /// Whether `moe_route` takes a host share and `host_register` can make host memory readable by kernels.
    fn host_share(&self) -> bool { false }

    /// Pack immutable weights into one pinned block, in the supplied order.
    fn pin_weights(&self, _rows: &[&[u8]]) -> anyhow::Result<Option<Box<dyn PinnedWeights>>> { Ok(None) }

    /// Whether this range is already registered for direct host-to-device DMA.
    fn host_is_pinned(&self, _data: &[u8]) -> bool { false }

    /// Pins `len` bytes at host address `p` and maps them for kernels; returns the device address of `p` (on Windows it
    /// can differ from `p`), or None when either step fails.
    /// The backend releases the registration on drop.
    fn host_register(&self, _p: usize, _len: usize) -> anyhow::Result<Option<u64>> { Ok(None) }
    /// The device address at which kernels read `data` in place over the bus, when `pin_host` registered the pages
    /// under it; None otherwise (CUDA, Vulkan, or bytes outside every registered range).
    fn host_ptr(&self, _data: &[u8]) -> Option<u64> { None }

    /// `n` f32 of `SharedHost` memory, or None where the backend has none (the hand-off then copies through `Vec`s).
    fn alloc_shared_host(&self, _n: usize) -> anyhow::Result<Option<Box<dyn SharedHost>>> { Ok(None) }

    /// Whether `moe_gemv` and `moe_down_combine` accept `INDIRECT_STRIDE_FLAG` in `stride`.
    fn moe_indirect_supported(&self) -> bool { false }
    fn moe_mailbox_optional(&self) -> bool { false }

    /// Submit each partial-cache route and accumulate CPU misses separately from the GPU combine.
    fn moe_explicit_handoff(&self) -> bool { false }

    /// The steps of the products with adapters (`GpuTensor::adapter`): `gemv`, `gemvn`, `gemvq`, `gemvq2` and `gemm_dense` add them,
    /// from x itself, also where `xq` is given; what else fuses a product with more refuses such a matrix. None: no adapters here.
    fn adapter_steps(&self) -> Option<&AdapterSteps> { None }
    /// The products of `f` in order, the steps of their adapters together behind them: nothing in `f` may read a product's output.
    fn adapters_after(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        match self.adapter_steps() { Some(s) => s.held(self, f), None => f() }
    }
    /// y[t] += B z[t] for t < nt (1 to `TMAX`), B [rows][cols] in F32 with only its first `rank` columns in use, the rows of z `b.cols` floats
    /// apart. `live`: nt zeros on the device.
    #[allow(clippy::too_many_arguments)]
    fn adapter_add(&self, _b: &GpuTensor, _rank: usize, _z: u64, _live: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> {
        anyhow::bail!("{}: adapter_add not implemented", self.name())
    }

    /// Whether `lora_rows` runs here (CUDA); elsewhere the model adds the expert LoRA deltas on the host.
    fn has_lora_rows(&self) -> bool { false }
    /// LoRA delta of `rows` expert rows: y[d] += mult * sum over rows r of group d (r = d * group ..) of wts[r] *
    /// B_e (A_e x[r]), where e = ids[r] (0 when `nexp` is 1) and rows with gate[r] < 0 are skipped (wts 0: weight 1).
    /// A is nexp x rank x n, B nexp x ne x rank (f32). x rows of n floats, or with xq != 0 the `quant_xq` int8 rows of
    /// all `rows`. tmp: rows * rank floats. y rows are ne apart.
    fn lora_rows(&self, _a: u64, _b: u64, _rank: usize, _n: usize, _ne: usize, _nexp: usize, _x: u64, _xq: u64, _rows: usize,
                 _ids: u64, _gate: u64, _wts: u64, _mult: f32, _tmp: u64, _group: usize, _y: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: lora_rows not implemented", self.name())
    }
    /// Whether `lora_rows_subset` runs here (indexed output rows of `B`, for shortlisted vocabulary heads).
    fn supports_lora_rows_subset(&self) -> bool { false }
    /// Like `lora_rows`, but `B` has `b_rows` rows per expert and only output rows `row_ids[0..n_out]` are added into
    /// `y` (rows `n_out` apart).
    #[allow(clippy::too_many_arguments)]
    fn lora_rows_subset(&self, _a: u64, _b: u64, _rank: usize, _n: usize, _b_rows: usize, _nexp: usize, _x: u64, _xq: u64, _rows: usize,
                        _ids: u64, _gate: u64, _wts: u64, _mult: f32, _tmp: u64, _group: usize, _row_ids: u64, _n_out: usize, _y: u64) -> anyhow::Result<()> {
        anyhow::bail!("{}: lora_rows_subset not implemented", self.name())
    }

    /// Whether `moe_prefetch` does anything here (CUDA: yes; Vulkan: no kernel, the knob is ignored).
    fn moe_prefetch_supported(&self) -> bool { false }

    /// Hint into L2 the cached slots of the experts `ids` of a layer (`table` maps expert to slot, -1 = on the CPU):
    /// `STRATA_MOE_PREFETCH`, a performance knob only. A no-op where `moe_prefetch_supported` is false.
    fn moe_prefetch(&self, ids: u64, k: usize, table: u64, base: u64, stride: usize, bytes: usize) -> anyhow::Result<()> {
        let _ = (ids, k, table, base, stride, bytes);
        Ok(())
    }

    /// Whether `dense_prefetch` does anything here (HIP on gfx12 only).
    fn dense_prefetch_supported(&self) -> bool { false }

    /// While the CPU worker computes this layer's missed experts, read the next layer's dense weights into L2 / the
    /// Infinity Cache. `ranges`: `nr` pairs (address, bytes) of `u64` on the device. Returns at once when none of
    /// the `kt` `slots` missed, and stops when the worker's done flag in `mb` shows `step[1]`. `STRATA_DENSE_PREFETCH`,
    /// a performance knob only. A no-op where `dense_prefetch_supported` is false.
    fn dense_prefetch(&self, mb: u64, slots: u64, kt: usize, step: u64, ranges: u64, nr: usize) -> anyhow::Result<()> {
        let _ = (mb, slots, kt, step, ranges, nr);
        Ok(())
    }

    /// Fused MoE gate + up GEMV and SwiGLU into `ge` when the backend supports it without `xq` output.
    /// Returning `Ok(false)` falls back to `moe_gemv` + `swiglu`.
    #[allow(clippy::too_many_arguments)]
    fn moe_gate_up_swiglu(&self, _ty: GgmlType, _rows: usize, _cols: usize, _wg: u64, _wu: u64, _stride: usize,
                          _ids: u64, _n_slots: usize, _x: u64, _x_stride: usize, _xg: usize, _ge: u64) -> anyhow::Result<bool> {
        Ok(false)
    }

    /// `moe_gemv` of the down experts (`k` slots per token, x pre-quantized at `xq` when not 0) into `ye`, then
    /// `moe_combine` of ye into x.
    fn moe_down_combine(&self, ty: GgmlType, rows: usize, cols: usize, w: u64, stride: usize, slots: u64, k: usize, h: u64, ye: u64, xq: u64,
                        x: u64, wh: u64, sh: u64, sg: u64, mb: u64, y_off: usize, step: u64, t: usize) -> anyhow::Result<()> {
        self.moe_gemv(ty, rows, cols, w, stride, slots, t * k, h, cols, 1, ye, None, xq)?;
        self.moe_combine(x, ye, wh, k, sh, sg, mb, y_off, step, slots, rows, t)
    }
}

/// Typed copies. Positions and counts are in elements of `T`.
impl<'a> dyn Backend + 'a {
    /// Zeroed buffer of `n` values of `T`.
    pub fn zeros<T: Plain>(&self, n: usize) -> anyhow::Result<Buf> { self.alloc(n * size_of::<T>()) }

    /// Copy `src` into `dst` from element `at` on.
    pub fn put<T: Plain>(&self, src: &[T], dst: &Buf, at: usize) -> anyhow::Result<()> {
        let b = unsafe { std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), size_of_val(src)) };
        self.htod(b, dst, at * size_of::<T>())
    }

    /// `n` values of `T` from `src`, starting at element `at`.
    pub fn get<T: Plain>(&self, src: &Buf, at: usize, n: usize) -> anyhow::Result<Vec<T>> {
        let mut v = vec![T::default(); n];
        let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr().cast::<u8>(), n * size_of::<T>()) };
        self.dtoh(src, at * size_of::<T>(), b)?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::{check_devices, check_margin, device_order};

    /// Issue 340: 22 MiB with 751 MiB free under a 768 MiB margin passes; past half the margin it is refused.
    #[test]
    fn margin_floor_lets_small_buffers_dip_into_half_the_margin() {
        const M: usize = 1 << 20;
        assert!(check_margin(22 * M, 751 * M, 768 * M).is_ok());
        assert!(check_margin(100 * M, 900 * M, 768 * M).is_ok());
        assert!(check_margin(400 * M, 751 * M, 768 * M).is_err());
        assert!(check_margin(0, 383 * M, 768 * M).is_err());
    }

    #[test]
    fn strict_margin_refuses_dipping_into_margin_during_placement() {
        const M: usize = 1 << 20;
        let _g = super::strict_margin();
        assert!(check_margin(100 * M, 900 * M, 768 * M).is_ok());
        assert!(check_margin(22 * M, 751 * M, 768 * M).is_err());
        assert!(check_margin(176 * M, 1197 * M, 1024 * M).is_err());
    }

    #[test]
    fn strict_margin_nested_guards_keep_strict_mode_until_outer_drops() {
        const M: usize = 1 << 20;
        let outer = super::strict_margin();
        {
            let _inner = super::strict_margin();
            assert!(check_margin(22 * M, 751 * M, 768 * M).is_err());
        }
        assert!(check_margin(22 * M, 751 * M, 768 * M).is_err());
        drop(outer);
        assert!(check_margin(22 * M, 751 * M, 768 * M).is_ok());
    }

    #[test]
    fn buf_view_checks_bounds_and_shares_ownership() {
        let base = super::Buf::new(0x1000, 1024, 42u32);
        let v1 = base.view(256, 512).unwrap();
        assert_eq!((v1.addr(), v1.len()), (0x1100, 512));
        let v2 = v1.view(128, 256).unwrap();
        assert_eq!((v2.addr(), v2.len()), (0x1180, 256));
        assert!(std::sync::Arc::ptr_eq(&base._owner, &v2._owner));
        assert!(base.view(1025, 0).is_err());
        assert!(base.view(512, 513).is_err());
        assert!(super::Buf::new(u64::MAX - 4, 16, ()).view(8, 1).is_err());
    }

    #[test]
    fn hip_refuses_a_device_split_and_nothing_else() {
        assert!(check_devices(Some("hip"), &[0, 1]).is_err());
        assert!(check_devices(Some("hip"), &[0]).is_ok());
        assert!(check_devices(Some("cuda"), &[0, 1]).is_ok());
        assert!(check_devices(None, &[0, 1]).is_ok());
    }

    /// Identifiers are letters here. Two cards of one model have one name and two identifiers, so names play no part.
    #[test]
    fn a_gpu_index_is_the_same_card_on_cuda_and_vulkan() {
        // CUDA counts the faster card first, Vulkan in bus order (the 5060 Ti and 3060 of the report).
        assert_eq!(device_order(&[Some('T'), Some('S')], &['S', 'T']), [Some(1), Some(0)]);
        // Two cards of the same model, and an integrated GPU that CUDA does not know: it follows the CUDA devices.
        assert_eq!(device_order(&[Some('B'), Some('A')], &['A', 'I', 'B']), [Some(2), Some(0), Some(1)]);
        // CUDA device 0 is not usable on Vulkan (filtered out): index 0 fails, index 1 is still CUDA's card 1.
        assert_eq!(device_order(&[Some('A'), Some('B')], &['B']), [None, Some(0)]);
        // A CUDA device without identifier takes the first Vulkan device that no CUDA device names.
        assert_eq!(device_order(&[None, Some('B')], &['B', 'A']), [Some(1), Some(0)]);
        // No CUDA (AMD, Intel, llvmpipe), or no identifier at all: Vulkan's own order, as before.
        assert_eq!(device_order(&[], &['A', 'B']), [Some(0), Some(1)]);
        assert_eq!(device_order(&[None, None], &['A', 'B']), [Some(0), Some(1)]);
        assert_eq!(device_order::<char>(&[Some('A')], &[]), [None]);
    }
}
