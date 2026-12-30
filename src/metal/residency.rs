//! Metal buffer ownership, `MTLResidencySet` tracking, deferred reclamation, and page-aligned NoCopy mapping.

use crate::backend::Buf;
use crate::gguf::sys_page_size;
use anyhow::{Context, ensure};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLAllocation, MTLBinaryArchive, MTLBuffer, MTLCommandBuffer, MTLCommandQueue,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLEvent, MTLFence, MTLLibrary,
    MTLResidencySet, MTLResidencySetDescriptor, MTLResourceOptions, MTLSharedEvent,
};
use std::any::Any;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

macro_rules! metal_handle {
    ($(#[$meta:meta])* $name:ident, $proto:path) => {
        $(#[$meta])*
        #[derive(Clone)]
        pub(crate) struct $name(pub(crate) Retained<ProtocolObject<dyn $proto>>);
        // SAFETY: The wrapped Objective-C Metal protocol object is either documented thread-safe
        // by Apple Metal (e.g. MTLDevice, MTLComputePipelineState, MTLCommandQueue, MTLEvent,
        // MTLSharedEvent) or strictly serialized under an internal Mutex before any mutation.
        unsafe impl Send for $name {}
        unsafe impl Sync for $name {}
    };
}

metal_handle!(/// Thread-safe `MTLDevice` handle.
    MetalDevice, MTLDevice);
metal_handle!(/// `MTLBuffer` handle (immutable metadata; host accesses serialized via scheduler sync + `host_io_lock`).
    MetalBuffer, MTLBuffer);
metal_handle!(/// `MTLResidencySet` handle guarded by `ResidencyManager::inner`.
    MetalResidencySet, MTLResidencySet);
metal_handle!(/// Immutable compiled `MTLLibrary` handle guarded by `PipelineManager::state`.
    MetalLibrary, MTLLibrary);
metal_handle!(/// Thread-safe immutable `MTLComputePipelineState` handle.
    MetalComputePipelineState, MTLComputePipelineState);
metal_handle!(/// `MTLBinaryArchive` handle guarded by `PipelineManager::state` and `ARCHIVE_IO_LOCK`.
    MetalBinaryArchive, MTLBinaryArchive);
metal_handle!(/// `MTLCommandQueue` handle (creation/commit serialized by `CommandScheduler::state`).
    MetalCommandQueue, MTLCommandQueue);
metal_handle!(/// `MTLCommandBuffer` handle exclusively owned by `CommandScheduler::state` until wait.
    MetalCommandBuffer, MTLCommandBuffer);
metal_handle!(/// `MTLComputeCommandEncoder` handle exclusively owned by `CommandScheduler::state`.
    MetalComputeEncoder, MTLComputeCommandEncoder);
metal_handle!(/// Thread-safe `MTLEvent` handle.
    MetalEvent, MTLEvent);
metal_handle!(/// Thread-safe `MTLSharedEvent` handle.
    MetalSharedEvent, MTLSharedEvent);
metal_handle!(/// `MTLFence` handle exclusively owned by `CommandScheduler::state`.
    MetalFence, MTLFence);

/// Explicit pinning guard for host pages borrowed via `MTLDevice::newBufferWithBytesNoCopy`.
///
/// # Safety Contract
/// The host virtual memory span `[host_start, host_end)` MUST remain mapped and valid for the
/// entire lifetime of this guard. On final `unpin_host()`, ownership of this guard moves together
/// with the borrowed `MetalBuffer` into `RetiredAllocation`, where it is only dropped after
/// `ResidencyManager::completed_watermark >= last_submission` and the allocation has been removed
/// from `MTLResidencySet`.
struct HostNoCopyGuard {
    host_start: usize,
    host_end: usize,
}

/// Shared buffer resources: `MTLBuffer` kept alive until all GPU submissions up to `last_submission` complete.
/// For NoCopy host mappings, `pin_guard` tracks the borrowed host page span until GPU completion.
struct RetiredAllocation {
    last_submission: u64,
    buf: MetalBuffer,
    _pin_guard: Option<HostNoCopyGuard>,
}

#[derive(Clone)]
pub(crate) struct ActiveBuffer {
    pub(crate) buf: Arc<MetalBuffer>,
    pub(crate) len: usize,
    pub(crate) host_ptr: usize,
}

/// Retained, bounds- and alignment-verified host `u32` view backed by a live `MTLBuffer`.
/// Keeps the underlying `MTLBuffer` allocation alive across recorded graph replays.
#[derive(Clone)]
pub(crate) struct RetainedHostU32View {
    _buf: Arc<MetalBuffer>,
    host_ptr: usize,
    word_count: usize,
}

impl RetainedHostU32View {
    #[inline]
    pub(crate) fn read_volatile(&self, word_idx: usize) -> anyhow::Result<u32> {
        ensure!(
            word_idx < self.word_count,
            "metal: host u32 view index {word_idx} out of bounds (len {})",
            self.word_count
        );
        debug_assert_eq!(self.host_ptr % std::mem::align_of::<u32>(), 0);
        // SAFETY: Constructor verified `host_ptr` is non-null, 4-byte aligned, within the retained
        // `_buf` shared memory allocation, and `word_idx < word_count`.
        Ok(unsafe { (self.host_ptr as *const u32).add(word_idx).read_volatile() })
    }
}

struct MappedRegion {
    guard: HostNoCopyGuard,
    gpu_start: u64,
    buf: MetalBuffer,
    refs: usize,
}

struct ResidencyInner {
    residency_set: MetalResidencySet,
    active: BTreeMap<u64, ActiveBuffer>,
    retired: VecDeque<RetiredAllocation>,
    mapped: Vec<MappedRegion>,
    pool_bytes: usize,
    completed_watermark: u64,
    pending_done: BTreeSet<u64>,
}

/// Manages `MTLResidencySet`, active buffer lookup, consecutive-watermark deferred reclamation,
/// shared VRAM margin enforcement, cross-handle graph invalidation epochs, and refcounted zero-copy `mmap` mappings.
pub(crate) struct ResidencyManager {
    device: MetalDevice,
    latest_submission: AtomicU64,
    graph_epoch: Arc<AtomicU64>,
    margin: AtomicUsize,
    alloc_lock: Mutex<()>,
    host_io_lock: Mutex<()>,
    inner: Mutex<ResidencyInner>,
}

/// Owner stored inside `crate::backend::Buf`; retires the underlying `MTLBuffer` without blocking on drop.
struct MetalBufOwner {
    mgr: Arc<ResidencyManager>,
    base_addr: u64,
    buf: Arc<MetalBuffer>,
    len: usize,
    counted_in_pool: bool,
}

impl Drop for MetalBufOwner {
    fn drop(&mut self) {
        self.mgr.retire_buffer(self.base_addr, &self.buf, self.len, self.counted_in_pool);
    }
}

impl ResidencyManager {
    pub(crate) fn new(device: Retained<ProtocolObject<dyn MTLDevice>>) -> anyhow::Result<Arc<Self>> {
        let set = autoreleasepool(|_| {
            let desc = MTLResidencySetDescriptor::new();
            unsafe { desc.setInitialCapacity(256) };
            let set = device
                .newResidencySetWithDescriptor_error(&desc)
                .map_err(|e| anyhow::anyhow!("Metal MTLResidencySet creation failed (requires macOS 15+): {e:?}"))?;
            set.commit();
            Ok::<_, anyhow::Error>(set)
        })?;
        Ok(Arc::new(Self {
            device: MetalDevice(device),
            latest_submission: AtomicU64::new(0),
            graph_epoch: Arc::new(AtomicU64::new(0)),
            margin: AtomicUsize::new(0),
            alloc_lock: Mutex::new(()),
            host_io_lock: Mutex::new(()),
            inner: Mutex::new(ResidencyInner {
                residency_set: MetalResidencySet(set),
                active: BTreeMap::new(),
                retired: VecDeque::new(),
                mapped: Vec::new(),
                pool_bytes: 0,
                completed_watermark: 0,
                pending_done: BTreeSet::new(),
            }),
        }))
    }

    pub(crate) fn residency_set(&self) -> Retained<ProtocolObject<dyn MTLResidencySet>> {
        self.inner.lock().unwrap().residency_set.0.clone()
    }

    pub(crate) fn host_io_lock(&self) -> MutexGuard<'_, ()> {
        self.host_io_lock.lock().unwrap()
    }

    pub(crate) fn set_vram_margin(&self, bytes: usize) {
        self.margin.store(bytes, Ordering::Relaxed);
    }

    pub(crate) fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
        let total_gpu = self.device.0.recommendedMaxWorkingSetSize() as usize;
        let used_gpu = self.device.0.currentAllocatedSize().max(self.pool_bytes());
        let h_gpu = total_gpu.saturating_sub(used_gpu);
        let h_sys = crate::memory::available_ram().map_or(h_gpu, |r| r as usize);
        let reserve = std::env::var("STRATA_METAL_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map_or(0, |mb| mb.checked_mul(1usize << 20).unwrap_or(usize::MAX));
        // `recommendedMaxWorkingSetSize` already excludes macOS's OS reserve and `available_ram`
        // excludes active/wired/compressed memory; `GpuModel` applies `--vram-margin` and scratch
        // headroom on top, matching Vulkan UMA iGPU budgeting without subtracting an extra fixed reserve.
        let free = h_gpu.min(h_sys).saturating_sub(reserve);
        let total = crate::memory::total_ram().map_or(total_gpu, |r| (r as usize).min(total_gpu));
        Ok((free.min(total), total))
    }

    pub(crate) fn next_submission_id(&self) -> u64 {
        self.latest_submission.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub(crate) fn current_submission_id(&self) -> u64 {
        self.latest_submission.load(Ordering::Acquire)
    }

    pub(crate) fn graph_epoch(&self) -> u64 {
        self.graph_epoch.load(Ordering::Acquire)
    }

    pub(crate) fn graph_epoch_arc(&self) -> Arc<AtomicU64> {
        self.graph_epoch.clone()
    }

    pub(crate) fn bump_graph_epoch(&self) -> u64 {
        self.graph_epoch.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub(crate) fn completed_watermark(&self) -> u64 {
        self.inner.lock().unwrap().completed_watermark
    }

    /// Record completion of `submission_id` and advance the consecutive watermark only as
    /// contiguous submission IDs complete, preventing out-of-order completion from prematurely
    /// reclaiming resources belonging to an earlier still-running submission.
    pub(crate) fn mark_completed(&self, submission_id: u64) {
        if submission_id == 0 {
            return;
        }
        let mut inner = self.inner.lock().unwrap();
        if submission_id > inner.completed_watermark {
            inner.pending_done.insert(submission_id);
            loop {
                let next = inner.completed_watermark + 1;
                if inner.pending_done.remove(&next) {
                    inner.completed_watermark = next;
                } else {
                    break;
                }
            }
        }
        Self::reclaim_completed_locked(&mut inner);
    }

    pub(crate) fn pool_bytes(&self) -> usize {
        self.inner.lock().unwrap().pool_bytes
    }

    /// Standard Metal options for unified memory buffers managed via explicit encoder barriers.
    pub(crate) fn shared_untracked_options() -> MTLResourceOptions {
        MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked
    }

    pub(crate) fn alloc_shared(self: &Arc<Self>, bytes: usize) -> anyhow::Result<Buf> {
        let len = bytes.max(1);
        let max_len = self.device.0.maxBufferLength() as usize;
        ensure!(len <= max_len, "metal: requested buffer {len} B exceeds maxBufferLength {max_len} B");
        let _alloc_guard = self.alloc_lock.lock().unwrap();
        let margin = self.margin.load(Ordering::Relaxed);
        if len >= (1 << 20) && margin > 0 {
            let (free, _) = self.mem_info()?;
            crate::backend::check_margin(len, free, margin)?;
        }
        let buf = autoreleasepool(|_| {
            self.device
                .0
                .newBufferWithLength_options(len, Self::shared_untracked_options())
                .with_context(|| format!("metal: buffer allocation failed for {len} B"))
        })?;
        unsafe {
            std::ptr::write_bytes(buf.contents().as_ptr().cast::<u8>(), 0, len);
        }
        Ok(self.register_buffer(buf, len, true))
    }

    pub(crate) fn alloc_raw_retained(self: &Arc<Self>, bytes: usize) -> anyhow::Result<(Buf, *mut u8)> {
        let b = self.alloc_shared(bytes)?;
        let (active, _) = self.find(b.addr(), bytes.max(1))?;
        Ok((b, active.host_ptr as *mut u8))
    }

    fn register_buffer(
        self: &Arc<Self>,
        buf: Retained<ProtocolObject<dyn MTLBuffer>>,
        len: usize,
        counted_in_pool: bool,
    ) -> Buf {
        let gpu_addr = buf.gpuAddress();
        let host_ptr = buf.contents().as_ptr() as usize;
        let shared = Arc::new(MetalBuffer(buf));
        {
            let mut inner = self.inner.lock().unwrap();
            let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*shared.0);
            inner.residency_set.0.addAllocation(alloc_ref);
            inner.residency_set.0.commit();
            inner.active.insert(
                gpu_addr,
                ActiveBuffer {
                    buf: shared.clone(),
                    len,
                    host_ptr,
                },
            );
            if counted_in_pool {
                inner.pool_bytes += len;
            }
        }
        let owner = MetalBufOwner {
            mgr: self.clone(),
            base_addr: gpu_addr,
            buf: shared,
            len,
            counted_in_pool,
        };
        Buf::new(gpu_addr, len, owner)
    }

    fn retire_buffer(
        &self,
        base_addr: u64,
        buf: &Arc<MetalBuffer>,
        len: usize,
        counted_in_pool: bool,
    ) {
        let sub = self.current_submission_id();
        let mut inner = self.inner.lock().unwrap();
        inner.active.remove(&base_addr);
        if counted_in_pool {
            inner.pool_bytes = inner.pool_bytes.saturating_sub(len);
        }
        if sub <= inner.completed_watermark {
            let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*buf.0);
            inner.residency_set.0.removeAllocation(alloc_ref);
            inner.residency_set.0.commit();
        } else {
            inner.retired.push_back(RetiredAllocation {
                last_submission: sub,
                buf: MetalBuffer(buf.0.clone()),
                _pin_guard: None,
            });
        }
    }

    fn reclaim_completed_locked(inner: &mut ResidencyInner) {
        let done = inner.completed_watermark;
        let mut removed = false;
        while let Some(front) = inner.retired.front() {
            if front.last_submission > done {
                break;
            }
            let item = inner.retired.pop_front().unwrap();
            debug_assert!(item.last_submission <= done);
            let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*item.buf.0);
            inner.residency_set.0.removeAllocation(alloc_ref);
            removed = true;
            // `item` (including its `MetalBuffer` and optional `HostNoCopyGuard`) drops only after
            // `item.last_submission <= completed_watermark` and removal from `MTLResidencySet`.
        }
        if removed {
            inner.residency_set.0.commit();
        }
    }

    pub(crate) fn reclaim_completed(&self) {
        let mut inner = self.inner.lock().unwrap();
        Self::reclaim_completed_locked(&mut inner);
    }

    pub(crate) fn active_count(&self) -> usize {
        self.inner.lock().unwrap().active.len()
    }

    pub(crate) fn retired_count(&self) -> usize {
        self.inner.lock().unwrap().retired.len()
    }

    /// Look up the live `MTLBuffer` and offset covering `[addr, addr + bytes)`.
    pub(crate) fn find(&self, addr: u64, bytes: usize) -> anyhow::Result<(ActiveBuffer, usize)> {
        let inner = self.inner.lock().unwrap();
        let Some((&base, info)) = inner.active.range(..=addr).next_back() else {
            anyhow::bail!("metal: address {addr:#x} not found in active buffers");
        };
        let off = (addr - base) as usize;
        ensure!(
            off.checked_add(bytes).is_some_and(|end| end <= info.len),
            "metal: buffer range {addr:#x} + {bytes} exceeds allocation {base:#x} + {}",
            info.len
        );
        Ok((info.clone(), off))
    }

    /// Register a host slice (such as an mmapped GGUF region) with `newBufferWithBytesNoCopy`.
    /// Splits large spans along page boundaries when needed, returning `Ok(false)` if any region fails.
    ///
    /// # Lifetime Safety
    /// Metal `newBufferWithBytesNoCopy` borrows the host virtual memory pages without taking ownership.
    /// The caller MUST guarantee that the backing host memory remains mapped and valid until after the
    /// matching `unpin_host()` call AND all GPU submissions referencing the mapping have completed
    /// (e.g. via `sync_freed()` or `sync()`).
    pub(crate) fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
        if data.is_empty() {
            return Ok(true);
        }
        let page = sys_page_size();
        let mask = page - 1;
        let ptr = data.as_ptr() as usize;
        let start = ptr & !mask;
        let end = ptr
            .checked_add(data.len())
            .and_then(|v| v.checked_add(mask))
            .context("metal: pin_host address overflow")?
            & !mask;
        let max_buf = (self.device.0.maxBufferLength() as usize) & !mask;
        ensure!(max_buf >= page, "metal: invalid maxBufferLength {max_buf}");

        let mut inner = self.inner.lock().unwrap();
        // Identify all existing mapped regions overlapping [start, end) and compute uncovered page-aligned gaps.
        let mut overlap_indices: Vec<usize> = Vec::new();
        let mut covered: Vec<(usize, usize)> = Vec::new();
        for (idx, r) in inner.mapped.iter().enumerate() {
            if r.guard.host_start < end && start < r.guard.host_end {
                overlap_indices.push(idx);
                covered.push((r.guard.host_start.max(start), r.guard.host_end.min(end)));
            }
        }
        covered.sort_unstable_by_key(|&(s, _)| s);
        let mut gaps: Vec<(usize, usize)> = Vec::new();
        let mut cursor = start;
        for (cs, ce) in covered {
            if cs > cursor {
                gaps.push((cursor, cs));
            }
            if ce > cursor {
                cursor = ce;
            }
        }
        if cursor < end {
            gaps.push((cursor, end));
        }

        if gaps.is_empty() {
            for idx in overlap_indices {
                inner.mapped[idx].refs += 1;
            }
            return Ok(true);
        }

        let mut added: Vec<MappedRegion> = Vec::new();
        let ok = autoreleasepool(|_| {
            for (g_start, g_end) in gaps {
                let mut cur = g_start;
                while cur < g_end {
                    let chunk_len = (g_end - cur).min(max_buf);
                    let Some(non_null) = NonNull::new(cur as *mut std::ffi::c_void) else {
                        return false;
                    };
                    let buf = unsafe {
                        self.device.0.newBufferWithBytesNoCopy_length_options_deallocator(
                            non_null,
                            chunk_len,
                            Self::shared_untracked_options(),
                            None,
                        )
                    };
                    let Some(buf) = buf else {
                        return false;
                    };
                    let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*buf);
                    inner.residency_set.0.addAllocation(alloc_ref);
                    let gpu_start = buf.gpuAddress();
                    added.push(MappedRegion {
                        guard: HostNoCopyGuard {
                            host_start: cur,
                            host_end: cur + chunk_len,
                        },
                        gpu_start,
                        buf: MetalBuffer(buf),
                        refs: 1,
                    });
                    cur += chunk_len;
                }
            }
            true
        });

        if !ok {
            for r in added {
                let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*r.buf.0);
                inner.residency_set.0.removeAllocation(alloc_ref);
            }
            inner.residency_set.0.commit();
            return Ok(false);
        }

        for idx in overlap_indices {
            inner.mapped[idx].refs += 1;
        }
        inner.residency_set.0.commit();
        inner.mapped.extend(added);
        Ok(true)
    }

    /// Release one reference to any host NoCopy regions overlapping `data`.
    /// When a region's reference count reaches zero, its `MTLBuffer` is retired through the
    /// completion-aware `RetiredAllocation` queue rather than dropped while GPU work may be in flight.
    /// Returns `true` if at least one region was released.
    pub(crate) fn unpin_host(&self, data: &[u8]) -> bool {
        if data.is_empty() {
            return false;
        }
        let page = sys_page_size();
        let mask = page - 1;
        let ptr = data.as_ptr() as usize;
        let start = ptr & !mask;
        let Some(end) = ptr.checked_add(data.len()).and_then(|v| v.checked_add(mask)).map(|v| v & !mask) else {
            return false;
        };
        let sub = self.current_submission_id();
        let mut inner = self.inner.lock().unwrap();
        let mut i = 0;
        let mut removed_immediate = false;
        let mut released_any = false;
        while i < inner.mapped.len() {
            if inner.mapped[i].guard.host_start < end && start < inner.mapped[i].guard.host_end {
                inner.mapped[i].refs = inner.mapped[i].refs.saturating_sub(1);
                if inner.mapped[i].refs == 0 {
                    let r = inner.mapped.swap_remove(i);
                    released_any = true;
                    if sub <= inner.completed_watermark {
                        let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*r.buf.0);
                        inner.residency_set.0.removeAllocation(alloc_ref);
                        removed_immediate = true;
                        // Safe to drop `r.buf` and `r.guard` here: no submission > completed_watermark
                        // can reference this region.
                    } else {
                        inner.retired.push_back(RetiredAllocation {
                            last_submission: sub,
                            buf: r.buf,
                            _pin_guard: Some(r.guard),
                        });
                    }
                    continue;
                }
            }
            i += 1;
        }
        if released_any {
            // Bump the shared graph epoch before releasing the residency lock so every handle
            // immediately invalidates any cached graphs that may reference the unpinned mapping.
            self.bump_graph_epoch();
        }
        if removed_immediate {
            inner.residency_set.0.commit();
        }
        released_any
    }

    /// Translate a host slice within a single registered NoCopy region into its GPU address.
    pub(crate) fn host_ptr(&self, data: &[u8]) -> Option<u64> {
        if data.is_empty() {
            return None;
        }
        let ptr = data.as_ptr() as usize;
        let end = ptr.checked_add(data.len())?;
        let inner = self.inner.lock().unwrap();
        inner
            .mapped
            .iter()
            .find(|r| r.guard.host_start <= ptr && end <= r.guard.host_end)
            .map(|r| r.gpu_start + (ptr - r.guard.host_start) as u64)
    }

    pub(crate) fn drain_all(&self) {
        let mut inner = self.inner.lock().unwrap();
        self.bump_graph_epoch();
        inner.retired.clear();
        inner.mapped.clear();
        inner.active.clear();
        inner.pool_bytes = 0;
        inner.pending_done.clear();
        inner.completed_watermark = self.latest_submission.load(Ordering::Acquire);
        inner.residency_set.0.removeAllAllocations();
        inner.residency_set.0.commit();
    }
}

impl ResidencyManager {
    /// Allocate a buffer keeping an extra keepalive `Any` owner (reserved for sub-buffer views).
    #[allow(dead_code)]
    pub(crate) fn make_view(addr: u64, len: usize, owner: Arc<dyn Any + Send + Sync>) -> Buf {
        Buf::new(addr, len, owner)
    }
}

impl ResidencyManager {
    pub(crate) fn active_find_ref(&self, addr: u64, bytes: usize) -> anyhow::Result<(Retained<ProtocolObject<dyn MTLBuffer>>, usize, usize)> {
        let (active, off) = self.find(addr, bytes)?;
        Ok((active.buf.0.clone(), off, active.host_ptr))
    }

    /// Resolve an active Metal buffer covering at least `min_words` `u32` values at device `addr`,
    /// validating non-null 4-byte alignment and retaining the `MTLBuffer` owner.
    pub(crate) fn retain_u32_view(&self, addr: u64, min_words: usize) -> anyhow::Result<RetainedHostU32View> {
        let min_bytes = min_words
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| anyhow::anyhow!("metal: u32 view size overflow ({min_words} words)"))?;
        let (active, off) = self.find(addr, min_bytes)?;
        let host_ptr = active
            .host_ptr
            .checked_add(off)
            .ok_or_else(|| anyhow::anyhow!("metal: host u32 view pointer overflow"))?;
        ensure!(
            host_ptr != 0 && host_ptr % std::mem::align_of::<u32>() == 0,
            "metal: host u32 pointer {host_ptr:#x} for device addr {addr:#x} is null or not 4-byte aligned"
        );
        let word_count = (active.len - off) / std::mem::size_of::<u32>();
        ensure!(
            word_count >= min_words,
            "metal: host u32 view has {word_count} words, need at least {min_words}"
        );
        Ok(RetainedHostU32View {
            _buf: active.buf,
            host_ptr,
            word_count,
        })
    }
}
