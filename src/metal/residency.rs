//! Metal buffer ownership, `MTLResidencySet` tracking, deferred reclamation, and page-aligned NoCopy mapping.

use crate::backend::Buf;
use crate::gguf::sys_page_size;
use anyhow::{Context, ensure};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLAllocation, MTLBuffer, MTLDevice, MTLResidencySet, MTLResidencySetDescriptor,
    MTLResourceOptions,
};
use std::any::Any;
use std::collections::{BTreeMap, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Wrapper asserting `Send + Sync` for thread-safe Metal handles guarded by `Mutex` or immutable after creation.
#[derive(Clone)]
pub(crate) struct SendSync<T>(pub(crate) T);
unsafe impl<T> Send for SendSync<T> {}
unsafe impl<T> Sync for SendSync<T> {}

/// Shared buffer resources: `MTLBuffer` and optional host `Mmap`/`Arc` owner kept alive until GPU work completes.
struct RetiredAllocation {
    last_submission: u64,
    buf: SendSync<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

#[derive(Clone)]
pub(crate) struct ActiveBuffer {
    pub(crate) buf: Arc<SendSync<Retained<ProtocolObject<dyn MTLBuffer>>>>,
    pub(crate) len: usize,
    pub(crate) host_ptr: usize,
}

struct MappedRegion {
    host_start: usize,
    host_end: usize,
    gpu_start: u64,
    buf: SendSync<Retained<ProtocolObject<dyn MTLBuffer>>>,
}

struct ResidencyInner {
    residency_set: SendSync<Retained<ProtocolObject<dyn MTLResidencySet>>>,
    active: BTreeMap<u64, ActiveBuffer>,
    retired: VecDeque<RetiredAllocation>,
    mapped: Vec<MappedRegion>,
    pool_bytes: usize,
}

/// Manages `MTLResidencySet`, active buffer lookup, deferred reclamation, and zero-copy `mmap` mappings.
pub(crate) struct ResidencyManager {
    device: SendSync<Retained<ProtocolObject<dyn MTLDevice>>>,
    latest_submission: AtomicU64,
    completed_submission: AtomicU64,
    inner: Mutex<ResidencyInner>,
}

/// Owner stored inside `crate::backend::Buf`; retires the underlying `MTLBuffer` without blocking on drop.
struct MetalBufOwner {
    mgr: Arc<ResidencyManager>,
    base_addr: u64,
    buf: Arc<SendSync<Retained<ProtocolObject<dyn MTLBuffer>>>>,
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
        let desc = MTLResidencySetDescriptor::new();
        unsafe { desc.setInitialCapacity(256) };
        let set = device
            .newResidencySetWithDescriptor_error(&desc)
            .map_err(|e| anyhow::anyhow!("Metal MTLResidencySet creation failed (requires macOS 15+): {e:?}"))?;
        set.commit();
        Ok(Arc::new(Self {
            device: SendSync(device),
            latest_submission: AtomicU64::new(0),
            completed_submission: AtomicU64::new(0),
            inner: Mutex::new(ResidencyInner {
                residency_set: SendSync(set),
                active: BTreeMap::new(),
                retired: VecDeque::new(),
                mapped: Vec::new(),
                pool_bytes: 0,
            }),
        }))
    }

    pub(crate) fn residency_set(&self) -> Retained<ProtocolObject<dyn MTLResidencySet>> {
        self.inner.lock().unwrap().residency_set.0.clone()
    }

    pub(crate) fn next_submission_id(&self) -> u64 {
        self.latest_submission.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub(crate) fn current_submission_id(&self) -> u64 {
        self.latest_submission.load(Ordering::Acquire)
    }

    pub(crate) fn mark_completed(&self, submission_id: u64) {
        self.completed_submission.fetch_max(submission_id, Ordering::AcqRel);
        self.reclaim_completed();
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
        let buf = self
            .device
            .0
            .newBufferWithLength_options(len, Self::shared_untracked_options())
            .with_context(|| format!("metal: buffer allocation failed for {len} B"))?;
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
        let shared = Arc::new(SendSync(buf));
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
        buf: &Arc<SendSync<Retained<ProtocolObject<dyn MTLBuffer>>>>,
        len: usize,
        counted_in_pool: bool,
    ) {
        let sub = self.current_submission_id();
        let mut inner = self.inner.lock().unwrap();
        inner.active.remove(&base_addr);
        if counted_in_pool {
            inner.pool_bytes = inner.pool_bytes.saturating_sub(len);
        }
        if sub <= self.completed_submission.load(Ordering::Acquire) {
            let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*buf.0);
            inner.residency_set.0.removeAllocation(alloc_ref);
            inner.residency_set.0.commit();
        } else {
            inner.retired.push_back(RetiredAllocation {
                last_submission: sub,
                buf: SendSync(buf.0.clone()),
            });
        }
    }

    pub(crate) fn reclaim_completed(&self) {
        let done = self.completed_submission.load(Ordering::Acquire);
        let mut inner = self.inner.lock().unwrap();
        let mut removed = false;
        while let Some(front) = inner.retired.front() {
            if front.last_submission > done {
                break;
            }
            let item = inner.retired.pop_front().unwrap();
            let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*item.buf.0);
            inner.residency_set.0.removeAllocation(alloc_ref);
            removed = true;
        }
        if removed {
            inner.residency_set.0.commit();
        }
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
        if inner.mapped.iter().any(|r| r.host_start <= ptr && ptr + data.len() <= r.host_end) {
            return Ok(true);
        }

        let mut added: Vec<MappedRegion> = Vec::new();
        let mut cur = start;
        while cur < end {
            let chunk_len = (end - cur).min(max_buf);
            let Some(non_null) = NonNull::new(cur as *mut std::ffi::c_void) else {
                for r in added {
                    let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*r.buf.0);
                    inner.residency_set.0.removeAllocation(alloc_ref);
                }
                inner.residency_set.0.commit();
                return Ok(false);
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
                for r in added {
                    let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*r.buf.0);
                    inner.residency_set.0.removeAllocation(alloc_ref);
                }
                inner.residency_set.0.commit();
                return Ok(false);
            };
            let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*buf);
            inner.residency_set.0.addAllocation(alloc_ref);
            let gpu_start = buf.gpuAddress();
            added.push(MappedRegion {
                host_start: cur,
                host_end: cur + chunk_len,
                gpu_start,
                buf: SendSync(buf),
            });
            cur += chunk_len;
        }
        inner.residency_set.0.commit();
        inner.mapped.extend(added);
        Ok(true)
    }

    pub(crate) fn unpin_host(&self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let page = sys_page_size();
        let mask = page - 1;
        let start = (data.as_ptr() as usize) & !mask;
        let end = (data.as_ptr() as usize).saturating_add(data.len()).saturating_add(mask) & !mask;
        let mut inner = self.inner.lock().unwrap();
        let mut i = 0;
        let mut removed = false;
        while i < inner.mapped.len() {
            let r = &inner.mapped[i];
            if r.host_start >= start && r.host_end <= end {
                let r = inner.mapped.swap_remove(i);
                let alloc_ref: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(&*r.buf.0);
                inner.residency_set.0.removeAllocation(alloc_ref);
                removed = true;
            } else {
                i += 1;
            }
        }
        if removed {
            inner.residency_set.0.commit();
        }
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
            .find(|r| r.host_start <= ptr && end <= r.host_end)
            .map(|r| r.gpu_start + (ptr - r.host_start) as u64)
    }

    pub(crate) fn drain_all(&self) {
        let mut inner = self.inner.lock().unwrap();
        inner.retired.clear();
        inner.mapped.clear();
        inner.active.clear();
        inner.pool_bytes = 0;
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
}
