//! Metal command encoding, explicit `MTLBarrierScopeBuffers`, per-handle `Vec<RecordedStep>` graph replay,
//! monotonic 64-bit `MTLSharedEvent` timeline synchronization, and ordered command-buffer tracking.

use crate::backend::{Buf, MoeSync};
use crate::metal::pipeline::CompiledPipeline;
use crate::metal::residency::{
    MetalBuffer, MetalCommandBuffer, MetalCommandQueue, MetalComputeEncoder, MetalEvent,
    MetalFence, MetalSharedEvent, ResidencyManager, RetainedHostU32View,
};
use anyhow::ensure;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLDevice, MTLDispatchType,
    MTLEvent, MTLFence, MTLSharedEvent, MTLSize,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ops::Bound;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, RwLock, RwLockWriteGuard};

struct MoeTimeline {
    last_seq: u32,
    ev_gen: u64,
    next_ord: u32,
}

impl MoeTimeline {
    fn step_delta(prev: u32, seq: u32) -> u64 {
        if prev == 0 {
            u64::from(seq)
        } else if seq > prev {
            u64::from(seq - prev)
        } else if seq < prev {
            u64::from(u32::MAX - prev) + u64::from(seq)
        } else {
            0
        }
    }
}

/// Per-`CpuWorker` async GPU<->CPU `MTLSharedEvent` synchronization pair for partial-resident MoE.
/// Uses a strictly monotonic 64-bit timeline `(ev_gen << 16) | (ord + 1)` across 32-bit `seq` wraparound.
pub(crate) struct MetalMoeSync {
    pub(crate) gpu_ev: MetalSharedEvent,
    pub(crate) cpu_ev: MetalSharedEvent,
    pub(crate) mb_start: u64,
    pub(crate) mb_end: u64,
    graph_epoch: Arc<AtomicU64>,
    detached: AtomicBool,
    timeline: Mutex<MoeTimeline>,
}

impl MetalMoeSync {
    pub(crate) fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        mb_addr: u64,
        bytes: usize,
        graph_epoch: Arc<AtomicU64>,
    ) -> anyhow::Result<Self> {
        let (gpu_ev, cpu_ev) = autoreleasepool(|_| {
            let gpu_ev = device
                .newSharedEvent()
                .ok_or_else(|| anyhow::anyhow!("metal: failed to create MoE GPU MTLSharedEvent"))?;
            let cpu_ev = device
                .newSharedEvent()
                .ok_or_else(|| anyhow::anyhow!("metal: failed to create MoE CPU MTLSharedEvent"))?;
            gpu_ev.setSignaledValue(0);
            cpu_ev.setSignaledValue(0);
            Ok::<_, anyhow::Error>((gpu_ev, cpu_ev))
        })?;
        Ok(Self {
            gpu_ev: MetalSharedEvent(gpu_ev),
            cpu_ev: MetalSharedEvent(cpu_ev),
            mb_start: mb_addr,
            mb_end: mb_addr.saturating_add(bytes as u64),
            graph_epoch,
            detached: AtomicBool::new(false),
            timeline: Mutex::new(MoeTimeline {
                last_seq: 0,
                ev_gen: 0,
                next_ord: 0,
            }),
        })
    }

    pub(crate) fn next_signal_ev(&self, seq: u32) -> anyhow::Result<u64> {
        let mut tl = self.timeline.lock().unwrap();
        if seq != tl.last_seq {
            let delta = MoeTimeline::step_delta(tl.last_seq, seq);
            let next_gen = tl
                .ev_gen
                .checked_add(delta)
                .ok_or_else(|| anyhow::anyhow!("metal: MoE event generation overflow"))?;
            ensure!(
                next_gen <= (u64::MAX >> 16),
                "metal: MoE event generation {next_gen} exceeds 48-bit timeline space"
            );
            tl.ev_gen = next_gen;
            tl.last_seq = seq;
            tl.next_ord = 1;
            Ok((tl.ev_gen << 16) | 1)
        } else {
            let o = tl.next_ord;
            ensure!(
                o < 65535,
                "metal: MoE layer ordinal {o} would overflow 16-bit timeline lane (max 65534)"
            );
            tl.next_ord = o + 1;
            Ok((tl.ev_gen << 16) | (u64::from(o) + 1))
        }
    }

    pub(crate) fn cur_wait_ev(&self, seq: u32) -> anyhow::Result<u64> {
        let tl = self.timeline.lock().unwrap();
        let (ev_gen, ord) = if seq == tl.last_seq {
            (tl.ev_gen, tl.next_ord.saturating_sub(1))
        } else {
            let delta = MoeTimeline::step_delta(tl.last_seq, seq);
            let next_gen = tl
                .ev_gen
                .checked_add(delta)
                .ok_or_else(|| anyhow::anyhow!("metal: MoE event generation overflow"))?;
            (next_gen, 0)
        };
        ensure!(
            ev_gen <= (u64::MAX >> 16),
            "metal: MoE event generation {ev_gen} exceeds 48-bit timeline space"
        );
        ensure!(
            ord < 65535,
            "metal: MoE layer ordinal {ord} would overflow 16-bit timeline lane (max 65534)"
        );
        Ok((ev_gen << 16) | (u64::from(ord) + 1))
    }

    pub(crate) fn is_detached(&self) -> bool {
        self.detached.load(Ordering::Acquire)
    }

    pub(crate) fn contains(&self, addr: u64) -> bool {
        !self.is_detached() && addr >= self.mb_start && addr < self.mb_end
    }
}

impl MoeSync for MetalMoeSync {
    fn wait_gpu(&self, val: u64, abort_val: u64, stop: &AtomicBool) -> bool {
        let mut spins = 0u32;
        loop {
            let cur = self.gpu_ev.0.signaledValue();
            if self.detached.load(Ordering::Acquire) || stop.load(Ordering::Relaxed) {
                return false;
            }
            if cur >= abort_val {
                return false;
            }
            if cur >= val {
                return true;
            }
            spins = spins.wrapping_add(1);
            if spins < 2048 {
                std::hint::spin_loop();
            } else {
                let _ = self.gpu_ev.0.waitUntilSignaledValue_timeoutMS(val, 1);
            }
        }
    }

    fn signal_gpu(&self, val: u64) {
        self.cpu_ev.0.setSignaledValue(val);
    }

    fn detach(&self) {
        self.detached.store(true, Ordering::Release);
        self.graph_epoch.fetch_add(1, Ordering::AcqRel);
        self.gpu_ev.0.setSignaledValue(u64::MAX >> 1);
        self.cpu_ev.0.setSignaledValue(u64::MAX >> 1);
    }
}

/// `STRATA_METAL_SYNC=1`: use serial dispatch and commit/wait after every kernel dispatch for debugging.
static SYNC_EACH: LazyLock<bool> = LazyLock::new(|| std::env::var_os("STRATA_METAL_SYNC").is_some());

/// `STRATA_METAL_CONCURRENT=1`: opt into `MTLDispatchType::Concurrent` with explicit `memoryBarrierWithScope(Buffers)`.
/// Default uses `MTLDispatchType::Serial` which avoids per-dispatch full-buffer L1 flushes on Apple Silicon.
static USE_SERIAL: LazyLock<bool> = LazyLock::new(|| std::env::var_os("STRATA_METAL_CONCURRENT").is_none());

/// `STRATA_KPROF=1`: measure hardware GPU time (`GPUEndTime - GPUStartTime`) of every kernel dispatch.
pub(crate) static KPROF: LazyLock<bool> = LazyLock::new(|| std::env::var_os("STRATA_KPROF").is_some());
static KPROF_MAP: LazyLock<Mutex<HashMap<String, (f64, u64)>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

pub(crate) fn kprof_dump() {
    let mut v: Vec<(String, (f64, u64))> = KPROF_MAP.lock().unwrap().drain().collect();
    if v.is_empty() {
        return;
    }
    v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0));
    let tot: f64 = v.iter().map(|e| e.1.0).sum();
    eprintln!("kprof: {:<56} {:>10} {:>8} {:>9} {:>6}", "kernel", "total ms", "calls", "avg us", "%");
    for (n, (ms, c)) in &v {
        eprintln!("kprof: {:<56} {:>10.2} {:>8} {:>9.2} {:>5.1}%", n, ms, c, ms * 1000.0 / *c as f64, 100.0 * ms / tot.max(1e-9));
    }
    eprintln!("kprof: all kernels {:.2} ms over {} launches", tot, v.iter().map(|e| e.1.1).sum::<u64>());
}

#[derive(Clone)]
pub(crate) struct RecordedOp {
    pub(crate) pipeline: CompiledPipeline,
    pub(crate) args: Vec<u8>,
    pub(crate) grid: [usize; 3],
    pub(crate) threads: [usize; 3],
    pub(crate) dynamic_smem: usize,
    pub(crate) barrier_before: bool,
}

#[derive(Clone)]
pub(crate) enum RecordedStep {
    Dispatch(RecordedOp),
    Blit {
        src: MetalBuffer,
        src_off: usize,
        dst: MetalBuffer,
        dst_off: usize,
        bytes: usize,
    },
    Kick,
    WaitMailbox {
        mb_view: RetainedHostU32View,
        step_view: RetainedHostU32View,
    },
    MoeSignal {
        sync: Arc<MetalMoeSync>,
        step_view: RetainedHostU32View,
    },
    MoeWait {
        sync: Arc<MetalMoeSync>,
        step_view: RetainedHostU32View,
    },
}

#[derive(Clone)]
pub(crate) struct RecordedGraph {
    pub(crate) steps: Vec<RecordedStep>,
    /// Keeps scratch/staging/copy `Buf` owners alive for the lifetime of this recorded graph.
    pub(crate) _retained_bufs: Vec<Buf>,
}

struct RecordingInProgress {
    start_epoch: u64,
    steps: Vec<RecordedStep>,
    retained_bufs: Vec<Buf>,
}

static NEXT_HANDLE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_THREAD_UID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static THREAD_UID: u64 = NEXT_THREAD_UID.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn current_thread_uid() -> u64 {
    THREAD_UID.with(|&id| id)
}

/// Fast re-entrant per-handle lock serializing concurrent mutable operations on the SAME `Metal`
/// handle (e.g. concurrent threads racing on recording, batching, or scratch replacement) while
/// permitting re-entrant calls from inside `batch()` / `graph()` closures on the same thread.
pub(crate) struct ReentrantHandleLock {
    owner: AtomicU64,
    depth: AtomicU32,
    waiters: AtomicUsize,
    wait_mu: Mutex<()>,
    wait_cv: Condvar,
}

impl ReentrantHandleLock {
    fn new() -> Self {
        Self {
            owner: AtomicU64::new(0),
            depth: AtomicU32::new(0),
            waiters: AtomicUsize::new(0),
            wait_mu: Mutex::new(()),
            wait_cv: Condvar::new(),
        }
    }

    pub(crate) fn lock(&self) -> HandleExecGuard<'_> {
        let tid = current_thread_uid();
        if self.owner.load(Ordering::Relaxed) == tid {
            let d = self.depth.load(Ordering::Relaxed);
            self.depth.store(d + 1, Ordering::Relaxed);
            return HandleExecGuard { lock: self };
        }
        if self
            .owner
            .compare_exchange(0, tid, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            self.depth.store(1, Ordering::Relaxed);
            return HandleExecGuard { lock: self };
        }
        let mut guard = self.wait_mu.lock().unwrap();
        self.waiters.fetch_add(1, Ordering::SeqCst);
        loop {
            if self
                .owner
                .compare_exchange(0, tid, Ordering::SeqCst, Ordering::SeqCst)
                .is_ok()
            {
                self.waiters.fetch_sub(1, Ordering::SeqCst);
                self.depth.store(1, Ordering::Relaxed);
                return HandleExecGuard { lock: self };
            }
            guard = self.wait_cv.wait(guard).unwrap();
        }
    }
}

pub(crate) struct HandleExecGuard<'a> {
    lock: &'a ReentrantHandleLock,
}

impl Drop for HandleExecGuard<'_> {
    fn drop(&mut self) {
        let d = self.lock.depth.load(Ordering::Relaxed);
        if d > 1 {
            self.lock.depth.store(d - 1, Ordering::Relaxed);
        } else {
            self.lock.depth.store(0, Ordering::Relaxed);
            self.lock.owner.store(0, Ordering::SeqCst);
            if self.lock.waiters.load(Ordering::SeqCst) > 0 {
                let _g = self.lock.wait_mu.lock().unwrap();
                self.lock.wait_cv.notify_all();
            }
        }
    }
}

/// Per-`Metal` handle recording, batching, barrier, and graph-cache state.
/// Kept separate from the shared `CommandScheduler` so `Backend::share()` handles never interfere.
pub(crate) struct GraphState {
    observed_epoch: u64,
    in_batch: bool,
    batch_had_op: bool,
    batch_entry_barrier: bool,
    needs_barrier: bool,
    recording: Option<RecordingInProgress>,
    graphs: HashMap<u64, RecordedGraph>,
}

impl GraphState {
    fn new(observed_epoch: u64) -> Self {
        Self {
            observed_epoch,
            in_batch: false,
            batch_had_op: false,
            batch_entry_barrier: false,
            needs_barrier: false,
            recording: None,
            graphs: HashMap::new(),
        }
    }

    fn sync_epoch(&mut self, current_epoch: u64) {
        if self.observed_epoch != current_epoch {
            self.graphs.clear();
            self.observed_epoch = current_epoch;
        }
    }
}

/// Handle-local wrapper combining a monotonic `handle_id`, same-handle re-entrant execution
/// serialization (`exec_lock`), and per-handle `GraphState`.
pub(crate) struct HandleGraphState {
    handle_id: u64,
    exec_lock: ReentrantHandleLock,
    inner: Mutex<GraphState>,
}

impl HandleGraphState {
    pub(crate) fn new(observed_epoch: u64) -> Self {
        Self {
            handle_id: NEXT_HANDLE_ID.fetch_add(1, Ordering::Relaxed),
            exec_lock: ReentrantHandleLock::new(),
            inner: Mutex::new(GraphState::new(observed_epoch)),
        }
    }

    pub(crate) fn handle_id(&self) -> u64 {
        self.handle_id
    }

    pub(crate) fn lock_exec(&self) -> HandleExecGuard<'_> {
        self.exec_lock.lock()
    }

    pub(crate) fn retain_if_recording(&self, buf: Buf) {
        let mut gs = self.inner.lock().unwrap();
        if let Some(rec) = &mut gs.recording {
            rec.retained_bufs.push(buf);
        }
    }

    pub(crate) fn graph_drop(&self, key: u64, current_epoch: u64) {
        let _exec = self.lock_exec();
        let mut gs = self.inner.lock().unwrap();
        gs.sync_epoch(current_epoch);
        gs.graphs.remove(&key);
    }

    pub(crate) fn graph_clear(&self, current_epoch: u64) {
        let _exec = self.lock_exec();
        let mut gs = self.inner.lock().unwrap();
        gs.observed_epoch = current_epoch;
        gs.graphs.clear();
    }

    #[cfg(test)]
    pub(crate) fn graph_count(&self, current_epoch: u64) -> usize {
        let mut gs = self.inner.lock().unwrap();
        gs.sync_epoch(current_epoch);
        gs.graphs.len()
    }

    #[cfg(test)]
    pub(crate) fn needs_barrier(&self) -> bool {
        let gs = self.inner.lock().unwrap();
        if gs.in_batch {
            gs.batch_entry_barrier
        } else {
            gs.needs_barrier
        }
    }
}

struct BatchGuard<'a> {
    gs: &'a Mutex<GraphState>,
    prev_in_batch: bool,
    prev_had_op: bool,
}

impl Drop for BatchGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut gs) = self.gs.lock() {
            let had = gs.batch_had_op;
            gs.in_batch = self.prev_in_batch;
            gs.batch_had_op = self.prev_had_op || had;
            if !gs.in_batch {
                if had {
                    gs.needs_barrier = true;
                    gs.batch_entry_barrier = false;
                } else if std::mem::take(&mut gs.batch_entry_barrier) {
                    gs.needs_barrier = true;
                }
            }
        }
    }
}

struct RecordGuard<'a> {
    gs: &'a Mutex<GraphState>,
    saved_needs_barrier: bool,
    saved_batch_entry_barrier: bool,
    committed: bool,
}

impl Drop for RecordGuard<'_> {
    fn drop(&mut self) {
        if !self.committed {
            if let Ok(mut gs) = self.gs.lock() {
                gs.recording = None;
                gs.needs_barrier = self.saved_needs_barrier;
                gs.batch_entry_barrier = self.saved_batch_entry_barrier;
            }
        }
    }
}

/// Preserves incoming pending barriers across empty or failed graph replays, only advancing
/// exit barrier state if at least one effective GPU op was encoded.
struct ReplayBarrierGuard<'a> {
    gs: &'a Mutex<GraphState>,
    had_op: bool,
}

impl Drop for ReplayBarrierGuard<'_> {
    fn drop(&mut self) {
        if self.had_op {
            if let Ok(mut gs) = self.gs.lock() {
                if gs.in_batch {
                    gs.batch_entry_barrier = false;
                    gs.batch_had_op = true;
                } else {
                    gs.needs_barrier = true;
                }
            }
        }
    }
}

const MAX_ASYNC_ERRORS: usize = 64;

struct HandleErrorCursor {
    watermark_seen: u64,
    above_seen: BTreeSet<u64>,
}

/// Tracks async command-buffer errors by submission ID and per-handle observation cursors
/// so one handle syncing or dropping can never erase an unobserved error for another live handle.
struct AsyncErrorState {
    active_handles: HashMap<u64, HandleErrorCursor>,
    errors: BTreeMap<u64, String>,
}

impl AsyncErrorState {
    fn new() -> Self {
        Self {
            active_handles: HashMap::new(),
            errors: BTreeMap::new(),
        }
    }

    fn register(&mut self, handle_id: u64, init_seen: u64) {
        self.active_handles.insert(
            handle_id,
            HandleErrorCursor {
                watermark_seen: init_seen,
                above_seen: BTreeSet::new(),
            },
        );
    }

    fn unregister(&mut self, handle_id: u64) {
        self.active_handles.remove(&handle_id);
        self.prune();
    }

    fn record(&mut self, sub_id: u64, msg: String) {
        if self.active_handles.is_empty() {
            return;
        }
        self.errors.entry(sub_id).or_insert(msg);
        self.prune();
        let mut trimmed = false;
        while self.errors.len() > MAX_ASYNC_ERRORS {
            let _ = self.errors.pop_first();
            trimmed = true;
        }
        if trimmed {
            let errors = &self.errors;
            for cursor in self.active_handles.values_mut() {
                cursor.above_seen.retain(|id| errors.contains_key(id));
            }
        }
    }

    fn take_for_handle(&mut self, handle_id: u64, watermark: u64) -> anyhow::Result<()> {
        let first_unseen = if let Some(cursor) = self.active_handles.get(&handle_id) {
            self.errors
                .range((Bound::Excluded(cursor.watermark_seen), Bound::Unbounded))
                .find(|(id, _)| !cursor.above_seen.contains(id))
                .map(|(&id, msg)| (id, msg.clone()))
        } else {
            self.errors.iter().next().map(|(&id, msg)| (id, msg.clone()))
        };
        let max_le_wm = self.errors.range(..=watermark).next_back().map(|(&id, _)| id);
        if let Some(cursor) = self.active_handles.get_mut(&handle_id) {
            if let Some(max_id) = max_le_wm {
                if max_id > cursor.watermark_seen {
                    cursor.watermark_seen = max_id;
                }
            }
            if let Some((unseen_id, _)) = &first_unseen {
                if *unseen_id > watermark {
                    cursor.above_seen.insert(*unseen_id);
                }
            }
            let wm_seen = cursor.watermark_seen;
            cursor.above_seen.retain(|&id| id > wm_seen);
        }
        self.prune();
        if let Some((_, msg)) = first_unseen {
            anyhow::bail!("{msg}");
        }
        Ok(())
    }

    fn prune(&mut self) {
        if self.active_handles.is_empty() {
            self.errors.clear();
            return;
        }
        let min_cursor = self
            .active_handles
            .values()
            .map(|c| c.watermark_seen)
            .min()
            .unwrap_or(0);
        while self
            .errors
            .first_key_value()
            .is_some_and(|(&id, _)| id <= min_cursor)
        {
            let _ = self.errors.pop_first();
        }
    }
}

struct QueueState {
    cb: Option<MetalCommandBuffer>,
    cb_sub_id: u64,
    enc: Option<MetalComputeEncoder>,
    last_encoder_handle: Option<u64>,
    encoder_has_dispatches: bool,
    fence_pending: bool,
    chain_seq: u64,
    chain_pending: bool,
    pending_cbs: VecDeque<(u64, MetalCommandBuffer)>,
}

pub(crate) struct CommandScheduler {
    queue: MetalCommandQueue,
    residency: Arc<ResidencyManager>,
    shared_event: MetalSharedEvent,
    chain_event: MetalEvent,
    fence: MetalFence,
    use_serial: AtomicBool,
    /// Shared read lock held by GPU encode/commit paths; exclusive write lock held by host
    /// unified-memory access (`htod`, `dtoh`, `err_buf` check, `unpin_host`) to exclude concurrent
    /// GPU submissions during host reads/writes.
    host_access_gate: RwLock<()>,
    event_seq: Mutex<u64>,
    async_errors: Mutex<AsyncErrorState>,
    state: Mutex<QueueState>,
    #[cfg(test)]
    concurrent_barriers: AtomicU64,
    #[cfg(test)]
    cross_handle_barriers: AtomicU64,
}

impl CommandScheduler {
    pub(crate) fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        residency: Arc<ResidencyManager>,
    ) -> anyhow::Result<Self> {
        let (queue, shared_event, chain_event, fence) = autoreleasepool(|_| {
            let queue = device
                .newCommandQueue()
                .ok_or_else(|| anyhow::anyhow!("metal: failed to create MTLCommandQueue"))?;
            let rset = residency.residency_set();
            queue.addResidencySet(&rset);
            let shared_event = device
                .newSharedEvent()
                .ok_or_else(|| anyhow::anyhow!("metal: failed to create MTLSharedEvent"))?;
            let chain_event = device
                .newEvent()
                .ok_or_else(|| anyhow::anyhow!("metal: failed to create MTLEvent"))?;
            let fence = device
                .newFence()
                .ok_or_else(|| anyhow::anyhow!("metal: failed to create MTLFence"))?;
            Ok::<_, anyhow::Error>((queue, shared_event, chain_event, fence))
        })?;
        Ok(Self {
            queue: MetalCommandQueue(queue),
            residency,
            shared_event: MetalSharedEvent(shared_event),
            chain_event: MetalEvent(chain_event),
            fence: MetalFence(fence),
            use_serial: AtomicBool::new(*USE_SERIAL),
            host_access_gate: RwLock::new(()),
            event_seq: Mutex::new(0),
            async_errors: Mutex::new(AsyncErrorState::new()),
            state: Mutex::new(QueueState {
                cb: None,
                cb_sub_id: 0,
                enc: None,
                last_encoder_handle: None,
                encoder_has_dispatches: false,
                fence_pending: false,
                chain_seq: 0,
                chain_pending: false,
                pending_cbs: VecDeque::new(),
            }),
            #[cfg(test)]
            concurrent_barriers: AtomicU64::new(0),
            #[cfg(test)]
            cross_handle_barriers: AtomicU64::new(0),
        })
    }

    pub(crate) fn register_handle(&self, handle_id: u64) {
        let mut errs = self.async_errors.lock().unwrap();
        let init_seen = self.residency.completed_watermark();
        errs.register(handle_id, init_seen);
    }

    pub(crate) fn unregister_handle(&self, handle_id: u64) {
        let mut errs = self.async_errors.lock().unwrap();
        errs.unregister(handle_id);
    }

    #[cfg(test)]
    pub(crate) fn set_concurrent_for_test(&self, concurrent: bool) {
        self.use_serial.store(!concurrent, Ordering::Release);
    }

    #[cfg(test)]
    pub(crate) fn cross_handle_barrier_count(&self) -> u64 {
        self.cross_handle_barriers.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn concurrent_barrier_count(&self) -> u64 {
        self.concurrent_barriers.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn inject_async_error_for_test(&self, sub_id: u64, msg: &str) {
        self.async_errors.lock().unwrap().record(sub_id, msg.to_owned());
    }

    #[cfg(test)]
    pub(crate) fn take_async_error_for_test(&self, handle_id: u64, watermark: u64) -> anyhow::Result<()> {
        self.async_errors.lock().unwrap().take_for_handle(handle_id, watermark)
    }

    #[cfg(test)]
    pub(crate) fn async_error_count_for_test(&self) -> usize {
        self.async_errors.lock().unwrap().errors.len()
    }

    pub(crate) fn shared_event(&self) -> Retained<ProtocolObject<dyn MTLSharedEvent>> {
        self.shared_event.0.clone()
    }

    pub(crate) fn next_event_value(&self) -> u64 {
        let mut seq = self.event_seq.lock().unwrap();
        *seq += 1;
        *seq
    }

    /// Acquire exclusive host-access gate, drain all GPU work via `sync`, and execute `f`
    /// while preventing any concurrent GPU submission across all shared handles.
    pub(crate) fn with_exclusive_host_access<R>(
        &self,
        handle_id: u64,
        f: impl FnOnce() -> anyhow::Result<R>,
    ) -> anyhow::Result<R> {
        let _gate = self.host_access_gate.write().unwrap();
        self.sync_for_handle(handle_id)?;
        f()
    }

    /// Acquire the exclusive host-access write gate directly (e.g. for `unpin_host()`).
    pub(crate) fn host_access_gate_write(&self) -> RwLockWriteGuard<'_, ()> {
        self.host_access_gate.write().unwrap()
    }

    fn record_async_error(&self, sub_id: u64, err: anyhow::Error) {
        let mut errs = self.async_errors.lock().unwrap();
        errs.record(sub_id, format!("{err:#}"));
    }

    fn take_async_error_for_handle(&self, handle_id: u64) -> anyhow::Result<()> {
        let watermark = self.residency.completed_watermark();
        self.async_errors
            .lock()
            .unwrap()
            .take_for_handle(handle_id, watermark)
    }

    /// Reap any already-completed async command buffers so errors are captured and
    /// `residency.mark_completed(sub_id)` fires promptly.
    fn poll_pending_cbs_locked(&self, st: &mut QueueState) {
        let mut i = 0;
        while i < st.pending_cbs.len() {
            let status = st.pending_cbs[i].1.0.status();
            if status == MTLCommandBufferStatus::Completed || status == MTLCommandBufferStatus::Error {
                let (sub_id, cb) = st.pending_cbs.remove(i).unwrap();
                let res = Self::check_cb(&cb.0);
                self.residency.mark_completed(sub_id);
                if let Err(e) = res {
                    self.record_async_error(sub_id, e);
                }
            } else {
                i += 1;
            }
        }
    }

    /// Commit `st.cb` (if present) WHILE holding `st` lock, chaining `chain_event` and tracking it in `pending_cbs`.
    fn commit_async_cb_locked(&self, st: &mut QueueState) {
        Self::end_compute_encoder(None, st);
        st.fence_pending = false;
        if let Some(cb) = st.cb.take() {
            let sub_id = std::mem::take(&mut st.cb_sub_id);
            st.chain_seq += 1;
            st.chain_pending = true;
            cb.0.encodeSignalEvent_value(&self.chain_event.0, st.chain_seq);
            cb.0.commit();
            st.pending_cbs.push_back((sub_id, cb));
            self.poll_pending_cbs_locked(st);
        }
    }

    fn ensure_cb<'a>(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        residency: &ResidencyManager,
        chain_event: &ProtocolObject<dyn MTLEvent>,
        st: &'a mut QueueState,
    ) -> anyhow::Result<&'a ProtocolObject<dyn MTLCommandBuffer>> {
        if st.cb.is_none() {
            let cb = autoreleasepool(|_| {
                queue
                    .commandBuffer()
                    .ok_or_else(|| anyhow::anyhow!("metal: commandBuffer allocation failed"))
            })?;
            if std::mem::take(&mut st.chain_pending) {
                cb.encodeWaitForEvent_value(chain_event, st.chain_seq);
            }
            st.cb_sub_id = residency.next_submission_id();
            st.fence_pending = false;
            st.cb = Some(MetalCommandBuffer(cb));
        }
        Ok(&st.cb.as_ref().unwrap().0)
    }

    fn ensure_compute_encoder<'a>(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        residency: &ResidencyManager,
        chain_event: &ProtocolObject<dyn MTLEvent>,
        fence: &ProtocolObject<dyn MTLFence>,
        use_serial: bool,
        st: &'a mut QueueState,
    ) -> anyhow::Result<&'a ProtocolObject<dyn MTLComputeCommandEncoder>> {
        Self::ensure_cb(queue, residency, chain_event, st)?;
        if st.enc.is_none() {
            let dtype = if *SYNC_EACH || use_serial {
                MTLDispatchType::Serial
            } else {
                MTLDispatchType::Concurrent
            };
            let enc = autoreleasepool(|_| {
                st.cb
                    .as_ref()
                    .unwrap()
                    .0
                    .computeCommandEncoderWithDispatchType(dtype)
                    .ok_or_else(|| anyhow::anyhow!("metal: computeCommandEncoder creation failed"))
            })?;
            if std::mem::take(&mut st.fence_pending) {
                enc.waitForFence(fence);
            }
            st.last_encoder_handle = None;
            st.encoder_has_dispatches = false;
            st.enc = Some(MetalComputeEncoder(enc));
        }
        Ok(&st.enc.as_ref().unwrap().0)
    }

    fn end_compute_encoder(fence: Option<&ProtocolObject<dyn MTLFence>>, st: &mut QueueState) {
        if let Some(enc) = st.enc.take() {
            if let Some(f) = fence {
                enc.0.updateFence(f);
                st.fence_pending = true;
            }
            enc.0.endEncoding();
        }
        st.last_encoder_handle = None;
        st.encoder_has_dispatches = false;
    }

    fn encode_blit(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        residency: &ResidencyManager,
        chain_event: &ProtocolObject<dyn MTLEvent>,
        fence: &ProtocolObject<dyn MTLFence>,
        st: &mut QueueState,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        bytes: usize,
    ) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        Self::end_compute_encoder(Some(fence), st);
        Self::ensure_cb(queue, residency, chain_event, st)?;
        autoreleasepool(|_| {
            let cb = &st.cb.as_ref().unwrap().0;
            let blit = cb
                .blitCommandEncoder()
                .ok_or_else(|| anyhow::anyhow!("metal: blitCommandEncoder creation failed"))?;
            if std::mem::take(&mut st.fence_pending) {
                blit.waitForFence(fence);
            }
            unsafe {
                blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                    src, src_off, dst, dst_off, bytes,
                );
            }
            blit.updateFence(fence);
            blit.endEncoding();
            st.fence_pending = true;
            Ok(())
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_one(
        &self,
        st: &mut QueueState,
        handle_id: u64,
        pipe: &CompiledPipeline,
        args: &[u8],
        grid: [usize; 3],
        threads: [usize; 3],
        dynamic_smem: usize,
        explicit_barrier: bool,
    ) -> anyhow::Result<()> {
        if grid.contains(&0) || threads.contains(&0) {
            return Ok(());
        }
        ensure!(args.len() <= 4096, "metal: setBytes args {} B exceeds 4096 B limit", args.len());
        if *KPROF {
            // Flush any previously queued work before measuring this dispatch in isolation.
            Self::end_compute_encoder(None, st);
            st.fence_pending = false;
            if let Some(prev) = st.cb.take() {
                let prev_sub = std::mem::take(&mut st.cb_sub_id);
                prev.0.commit();
                prev.0.waitUntilCompleted();
                let res = Self::check_cb(&prev.0);
                self.residency.mark_completed(prev_sub);
                res?;
            }
            let (gpu_ms, wall_ms) = autoreleasepool(|_| {
                let cb = self
                    .queue
                    .0
                    .commandBuffer()
                    .ok_or_else(|| anyhow::anyhow!("metal: kprof commandBuffer failed"))?;
                let had_chain = st.chain_pending;
                if had_chain {
                    cb.encodeWaitForEvent_value(&self.chain_event.0, st.chain_seq);
                }
                let enc = cb
                    .computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
                    .ok_or_else(|| anyhow::anyhow!("metal: kprof computeCommandEncoder failed"))?;
                if had_chain {
                    st.chain_pending = false;
                }
                enc.setComputePipelineState(&pipe.pso.0);
                if !args.is_empty() {
                    unsafe {
                        let ptr = NonNull::new(args.as_ptr() as *mut std::ffi::c_void).unwrap();
                        enc.setBytes_length_atIndex(ptr, args.len(), 0);
                    }
                }
                if dynamic_smem > 0 {
                    let aligned = dynamic_smem.next_multiple_of(16);
                    unsafe { enc.setThreadgroupMemoryLength_atIndex(aligned, 0) };
                }
                let tg_count = MTLSize { width: grid[0], height: grid[1], depth: grid[2] };
                let tg_size = MTLSize { width: threads[0], height: threads[1], depth: threads[2] };
                enc.dispatchThreadgroups_threadsPerThreadgroup(tg_count, tg_size);
                enc.endEncoding();
                // Allocate submission ID only after all fallible setup succeeds and right before commit.
                let sub_id = self.residency.next_submission_id();
                let t0 = std::time::Instant::now();
                cb.commit();
                cb.waitUntilCompleted();
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let check_res = Self::check_cb(&cb);
                self.residency.mark_completed(sub_id);
                check_res?;
                let gs = cb.GPUStartTime();
                let ge = cb.GPUEndTime();
                let gpu_ms = if ge > gs && gs > 0.0 { (ge - gs) * 1000.0 } else { wall_ms };
                Ok::<_, anyhow::Error>((gpu_ms, wall_ms))
            })?;
            let _ = wall_ms;
            let key = format!("{} g={}x{}x{} t={}", pipe.label, grid[0], grid[1], grid[2], threads[0]);
            let mut m = KPROF_MAP.lock().unwrap();
            let e = m.entry(key).or_insert((0.0, 0));
            e.0 += gpu_ms;
            e.1 += 1;
            return Ok(());
        }
        let use_serial = self.use_serial.load(Ordering::Relaxed);
        let cross_handle_barrier = st.encoder_has_dispatches && st.last_encoder_handle != Some(handle_id);
        let enc = Self::ensure_compute_encoder(
            &self.queue.0,
            &self.residency,
            &self.chain_event.0,
            &self.fence.0,
            use_serial,
            st,
        )?;
        if !use_serial && (explicit_barrier || cross_handle_barrier) {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            #[cfg(test)]
            {
                self.concurrent_barriers.fetch_add(1, Ordering::Relaxed);
                if cross_handle_barrier {
                    self.cross_handle_barriers.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        enc.setComputePipelineState(&pipe.pso.0);
        if !args.is_empty() {
            unsafe {
                let ptr = NonNull::new(args.as_ptr() as *mut std::ffi::c_void).unwrap();
                enc.setBytes_length_atIndex(ptr, args.len(), 0);
            }
        }
        if dynamic_smem > 0 {
            let aligned = dynamic_smem.next_multiple_of(16);
            unsafe { enc.setThreadgroupMemoryLength_atIndex(aligned, 0) };
        }
        let tg_count = MTLSize { width: grid[0], height: grid[1], depth: grid[2] };
        let tg_size = MTLSize { width: threads[0], height: threads[1], depth: threads[2] };
        enc.dispatchThreadgroups_threadsPerThreadgroup(tg_count, tg_size);
        st.last_encoder_handle = Some(handle_id);
        st.encoder_has_dispatches = true;
        Ok(())
    }

    /// Queue (or record into active graph) a compute kernel with `args` passed via `setBytes(..., index = 0)`.
    pub(crate) fn dispatch(
        &self,
        graph_state: &HandleGraphState,
        pipe: &CompiledPipeline,
        args: &[u8],
        grid: [usize; 3],
        threads: [usize; 3],
        dynamic_smem: usize,
    ) -> anyhow::Result<()> {
        pipe.validate_launch(threads, dynamic_smem)?;
        ensure!(args.len() <= 4096, "metal: setBytes args {} B exceeds 4096 B limit", args.len());
        for (dim, &g) in grid.iter().enumerate() {
            ensure!(
                u32::try_from(g).is_ok(),
                "metal: '{}' grid dim {dim} size {g} exceeds u32::MAX",
                pipe.label
            );
        }
        if grid.contains(&0) || threads.contains(&0) {
            return Ok(());
        }
        let _exec = graph_state.lock_exec();
        let handle_id = graph_state.handle_id();
        let barrier_before = {
            let mut gs = graph_state.inner.lock().unwrap();
            let barrier_before = if gs.in_batch {
                std::mem::take(&mut gs.batch_entry_barrier)
            } else {
                std::mem::take(&mut gs.needs_barrier)
            };
            if let Some(rec) = &mut gs.recording {
                rec.steps.push(RecordedStep::Dispatch(RecordedOp {
                    pipeline: pipe.clone(),
                    args: args.to_vec(),
                    grid,
                    threads,
                    dynamic_smem,
                    barrier_before,
                }));
                if gs.in_batch {
                    gs.batch_had_op = true;
                } else {
                    gs.needs_barrier = true;
                }
                return Ok(());
            }
            if gs.in_batch {
                gs.batch_had_op = true;
            } else {
                gs.needs_barrier = true;
            }
            barrier_before
        };
        {
            let _gpu_guard = self.host_access_gate.read().unwrap();
            let mut st = self.state.lock().unwrap();
            self.encode_one(
                &mut st,
                handle_id,
                pipe,
                args,
                grid,
                threads,
                dynamic_smem,
                barrier_before,
            )?;
        }
        if *SYNC_EACH {
            self.sync_for_handle(handle_id)?;
        }
        Ok(())
    }

    /// Force a buffer barrier before the next dispatch, even when inside `batch()`.
    pub(crate) fn barrier_next(&self, graph_state: &HandleGraphState) {
        let _exec = graph_state.lock_exec();
        let mut gs = graph_state.inner.lock().unwrap();
        if gs.in_batch {
            gs.batch_entry_barrier = true;
        } else {
            gs.needs_barrier = true;
        }
    }

    /// Execute `f` without barriers between ops queued inside `f`, while preserving barrier ordering before and after.
    /// Restores batch state cleanly even on error or panic.
    pub(crate) fn batch(
        &self,
        graph_state: &HandleGraphState,
        f: &mut dyn FnMut() -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let _exec = graph_state.lock_exec();
        let (prev_in_batch, prev_had_op) = {
            let mut gs = graph_state.inner.lock().unwrap();
            let prev = (gs.in_batch, gs.batch_had_op);
            if !gs.in_batch && gs.needs_barrier {
                gs.batch_entry_barrier = true;
                gs.needs_barrier = false;
            }
            gs.in_batch = true;
            gs.batch_had_op = false;
            prev
        };
        let _guard = BatchGuard {
            gs: &graph_state.inner,
            prev_in_batch,
            prev_had_op,
        };
        f()
    }

    /// Record ops into `Vec<RecordedStep>` on first use under `key`, or replay cached graph into active encoder.
    /// Preserves incoming barrier state on cold capture, inlines cached nested graphs during active recording,
    /// invalidates automatically on shared `graph_epoch` changes, and restores cleanly on error or panic.
    pub(crate) fn graph(
        &self,
        graph_state: &HandleGraphState,
        key: u64,
        f: &mut dyn FnMut() -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let _exec = graph_state.lock_exec();
        if *SYNC_EACH || std::env::var_os("STRATA_NO_GRAPH").is_some() {
            return f();
        }
        let cur_epoch = self.residency.graph_epoch();
        enum GraphAction {
            Replay(RecordedGraph),
            RunNestedUnrecorded,
            StartRecording {
                start_epoch: u64,
                saved_needs_barrier: bool,
                saved_batch_entry_barrier: bool,
            },
            DoneInlined,
        }
        let action = {
            let mut gs = graph_state.inner.lock().unwrap();
            gs.sync_epoch(cur_epoch);
            if gs.recording.is_some() {
                if let Some(inner_graph) = gs.graphs.get(&key).cloned() {
                    // Inline cached inner graph into active outer recording so it never executes
                    // out-of-order ahead of earlier outer steps.
                    let entry_barrier = if gs.in_batch {
                        gs.batch_entry_barrier
                    } else {
                        gs.needs_barrier
                    };
                    let rec = gs.recording.as_mut().unwrap();
                    let mut entry_consumed = false;
                    let mut had_op = false;
                    for step in inner_graph.steps {
                        match step {
                            RecordedStep::Dispatch(mut op) => {
                                if !op.grid.contains(&0) && !op.threads.contains(&0) {
                                    if !entry_consumed {
                                        op.barrier_before = op.barrier_before || entry_barrier;
                                        entry_consumed = true;
                                    }
                                    had_op = true;
                                }
                                rec.steps.push(RecordedStep::Dispatch(op));
                            }
                            RecordedStep::Blit { src, src_off, dst, dst_off, bytes } => {
                                if bytes > 0 {
                                    entry_consumed = true;
                                    had_op = true;
                                }
                                rec.steps.push(RecordedStep::Blit { src, src_off, dst, dst_off, bytes });
                            }
                            other => rec.steps.push(other),
                        }
                    }
                    rec.retained_bufs.extend(inner_graph._retained_bufs);
                    if had_op {
                        if gs.in_batch {
                            gs.batch_entry_barrier = false;
                            gs.batch_had_op = true;
                        } else {
                            gs.needs_barrier = true;
                        }
                    }
                    GraphAction::DoneInlined
                } else {
                    GraphAction::RunNestedUnrecorded
                }
            } else if let Some(g) = gs.graphs.get(&key).cloned() {
                GraphAction::Replay(g)
            } else {
                let saved = (gs.needs_barrier, gs.batch_entry_barrier);
                gs.recording = Some(RecordingInProgress {
                    start_epoch: cur_epoch,
                    steps: Vec::new(),
                    retained_bufs: Vec::new(),
                });
                gs.needs_barrier = false;
                gs.batch_entry_barrier = false;
                GraphAction::StartRecording {
                    start_epoch: cur_epoch,
                    saved_needs_barrier: saved.0,
                    saved_batch_entry_barrier: saved.1,
                }
            }
        };

        let (start_epoch, saved_needs_barrier, saved_batch_entry_barrier) = match action {
            GraphAction::DoneInlined => return Ok(()),
            GraphAction::RunNestedUnrecorded => return f(),
            GraphAction::Replay(g) => return self.replay_graph(graph_state, &g),
            GraphAction::StartRecording {
                start_epoch,
                saved_needs_barrier,
                saved_batch_entry_barrier,
            } => (start_epoch, saved_needs_barrier, saved_batch_entry_barrier),
        };

        let mut guard = RecordGuard {
            gs: &graph_state.inner,
            saved_needs_barrier,
            saved_batch_entry_barrier,
            committed: false,
        };
        let res = f();
        let rec = {
            let mut gs = graph_state.inner.lock().unwrap();
            gs.needs_barrier = saved_needs_barrier;
            gs.batch_entry_barrier = saved_batch_entry_barrier;
            guard.committed = true;
            gs.recording.take()
        };
        res?;
        let rec = rec.unwrap_or(RecordingInProgress {
            start_epoch,
            steps: Vec::new(),
            retained_bufs: Vec::new(),
        });
        let g = RecordedGraph {
            steps: rec.steps,
            _retained_bufs: rec.retained_bufs,
        };
        self.replay_graph(graph_state, &g)?;
        let post_epoch = self.residency.graph_epoch();
        let mut gs = graph_state.inner.lock().unwrap();
        gs.sync_epoch(post_epoch);
        if post_epoch == rec.start_epoch {
            gs.graphs.insert(key, g);
        }
        Ok(())
    }

    fn host_wait_mailbox(mb_view: &RetainedHostU32View, step_view: &RetainedHostU32View) -> anyhow::Result<()> {
        let seq = step_view.read_volatile(1)?;
        let mut spins = 0u32;
        loop {
            let skip = mb_view.read_volatile(2)?;
            let done = mb_view.read_volatile(16)?;
            if skip == seq || done == seq {
                break;
            }
            spins = spins.wrapping_add(1);
            if spins < 4096 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        Ok(())
    }

    /// Always emit the GPU shared-event signal, even when `st.cb` is `None` (e.g. under `KPROF` / `STRATA_METAL_SYNC`),
    /// by allocating an ordered command buffer when needed.
    fn exec_moe_signal(
        &self,
        st: &mut QueueState,
        sync: &MetalMoeSync,
        step_view: &RetainedHostU32View,
    ) -> anyhow::Result<()> {
        ensure!(!sync.is_detached(), "metal: MoE sync handle has been detached");
        let seq = step_view.read_volatile(1)?;
        let ev_val = sync.next_signal_ev(seq)?;
        autoreleasepool(|_| {
            Self::end_compute_encoder(None, st);
            st.fence_pending = false;
            Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, st)?;
            let cb = st.cb.take().unwrap();
            let sub_id = std::mem::take(&mut st.cb_sub_id);
            st.chain_seq += 1;
            st.chain_pending = true;
            let gpu_ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*sync.gpu_ev.0);
            cb.0.encodeSignalEvent_value(gpu_ev, ev_val);
            cb.0.encodeSignalEvent_value(&self.chain_event.0, st.chain_seq);
            cb.0.commit();
            st.pending_cbs.push_back((sub_id, cb));
            self.poll_pending_cbs_locked(st);
            Ok(())
        })
    }

    fn exec_moe_wait(
        &self,
        st: &mut QueueState,
        sync: &MetalMoeSync,
        step_view: &RetainedHostU32View,
    ) -> anyhow::Result<()> {
        ensure!(!sync.is_detached(), "metal: MoE sync handle has been detached");
        let seq = step_view.read_volatile(1)?;
        let ev_val = sync.cur_wait_ev(seq)?;
        autoreleasepool(|_| {
            self.commit_async_cb_locked(st);
            let cb = Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, st)?;
            let cpu_ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*sync.cpu_ev.0);
            cb.encodeWaitForEvent_value(cpu_ev, ev_val);
            Ok(())
        })
    }

    pub(crate) fn moe_signal(
        &self,
        graph_state: &HandleGraphState,
        sync: Arc<MetalMoeSync>,
        step_view: RetainedHostU32View,
    ) -> anyhow::Result<()> {
        let _exec = graph_state.lock_exec();
        ensure!(!sync.is_detached(), "metal: MoE sync handle has been detached");
        {
            let mut gs = graph_state.inner.lock().unwrap();
            if let Some(rec) = gs.recording.as_mut() {
                rec.steps.push(RecordedStep::MoeSignal { sync, step_view });
                return Ok(());
            }
        }
        let _gpu_guard = self.host_access_gate.read().unwrap();
        let mut st = self.state.lock().unwrap();
        self.exec_moe_signal(&mut st, &sync, &step_view)
    }

    pub(crate) fn moe_wait(
        &self,
        graph_state: &HandleGraphState,
        sync: Arc<MetalMoeSync>,
        step_view: RetainedHostU32View,
    ) -> anyhow::Result<()> {
        let _exec = graph_state.lock_exec();
        ensure!(!sync.is_detached(), "metal: MoE sync handle has been detached");
        {
            let mut gs = graph_state.inner.lock().unwrap();
            if let Some(rec) = gs.recording.as_mut() {
                rec.steps.push(RecordedStep::MoeWait { sync, step_view });
                return Ok(());
            }
        }
        let _gpu_guard = self.host_access_gate.read().unwrap();
        let mut st = self.state.lock().unwrap();
        self.exec_moe_wait(&mut st, &sync, &step_view)
    }

    pub(crate) fn wait_mailbox(
        &self,
        graph_state: &HandleGraphState,
        mb_view: RetainedHostU32View,
        step_view: RetainedHostU32View,
    ) -> anyhow::Result<()> {
        let _exec = graph_state.lock_exec();
        {
            let mut gs = graph_state.inner.lock().unwrap();
            if let Some(rec) = gs.recording.as_mut() {
                rec.steps.push(RecordedStep::WaitMailbox { mb_view, step_view });
                return Ok(());
            }
        }
        self.kick(graph_state)?;
        Self::host_wait_mailbox(&mb_view, &step_view)
    }

    fn replay_graph(&self, graph_state: &HandleGraphState, g: &RecordedGraph) -> anyhow::Result<()> {
        let handle_id = graph_state.handle_id();
        let entry_barrier = {
            let gs = graph_state.inner.lock().unwrap();
            if gs.in_batch {
                gs.batch_entry_barrier
            } else {
                gs.needs_barrier
            }
        };
        let mut barrier_guard = ReplayBarrierGuard {
            gs: &graph_state.inner,
            had_op: false,
        };
        autoreleasepool(|_| {
            let mut gpu_guard = Some(self.host_access_gate.read().unwrap());
            let mut st = Some(self.state.lock().unwrap());
            let mut entry_consumed = false;
            for step in &g.steps {
                match step {
                    RecordedStep::Dispatch(op) => {
                        if op.grid.contains(&0) || op.threads.contains(&0) {
                            continue;
                        }
                        let b = if !entry_consumed {
                            entry_barrier || op.barrier_before
                        } else {
                            op.barrier_before
                        };
                        self.encode_one(
                            st.as_mut().unwrap(),
                            handle_id,
                            &op.pipeline,
                            &op.args,
                            op.grid,
                            op.threads,
                            op.dynamic_smem,
                            b,
                        )?;
                        entry_consumed = true;
                        barrier_guard.had_op = true;
                    }
                    RecordedStep::Blit { src, src_off, dst, dst_off, bytes } => {
                        if *bytes == 0 {
                            continue;
                        }
                        Self::encode_blit(
                            &self.queue.0,
                            &self.residency,
                            &self.chain_event.0,
                            &self.fence.0,
                            st.as_mut().unwrap(),
                            &src.0,
                            *src_off,
                            &dst.0,
                            *dst_off,
                            *bytes,
                        )?;
                        entry_consumed = true;
                        barrier_guard.had_op = true;
                    }
                    RecordedStep::Kick => {
                        self.commit_async_cb_locked(st.as_mut().unwrap());
                    }
                    RecordedStep::WaitMailbox { mb_view, step_view } => {
                        self.commit_async_cb_locked(st.as_mut().unwrap());
                        drop(st.take());
                        drop(gpu_guard.take());
                        Self::host_wait_mailbox(mb_view, step_view)?;
                        gpu_guard = Some(self.host_access_gate.read().unwrap());
                        st = Some(self.state.lock().unwrap());
                    }
                    RecordedStep::MoeSignal { sync, step_view } => {
                        self.exec_moe_signal(st.as_mut().unwrap(), sync, step_view)?;
                    }
                    RecordedStep::MoeWait { sync, step_view } => {
                        self.exec_moe_wait(st.as_mut().unwrap(), sync, step_view)?;
                    }
                }
            }
            drop(st);
            drop(gpu_guard);
            Ok(())
        })
    }

    #[allow(dead_code)]
    pub(crate) fn dtod(
        &self,
        graph_state: &HandleGraphState,
        src: Retained<ProtocolObject<dyn MTLBuffer>>,
        src_off: usize,
        dst: Retained<ProtocolObject<dyn MTLBuffer>>,
        dst_off: usize,
        bytes: usize,
    ) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _exec = graph_state.lock_exec();
        {
            let mut gs = graph_state.inner.lock().unwrap();
            if let Some(rec) = gs.recording.as_mut() {
                rec.steps.push(RecordedStep::Blit {
                    src: MetalBuffer(src),
                    src_off,
                    dst: MetalBuffer(dst),
                    dst_off,
                    bytes,
                });
                if gs.in_batch {
                    gs.batch_had_op = true;
                } else {
                    gs.needs_barrier = true;
                }
                return Ok(());
            }
        }
        let _gpu_guard = self.host_access_gate.read().unwrap();
        let mut st = self.state.lock().unwrap();
        Self::encode_blit(
            &self.queue.0,
            &self.residency,
            &self.chain_event.0,
            &self.fence.0,
            &mut st,
            &src,
            src_off,
            &dst,
            dst_off,
            bytes,
        )
    }

    #[allow(dead_code)]
    pub(crate) fn memset(&self, dst: &ProtocolObject<dyn MTLBuffer>, bytes: usize) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let _gpu_guard = self.host_access_gate.read().unwrap();
        let mut st = self.state.lock().unwrap();
        Self::end_compute_encoder(Some(&self.fence.0), &mut st);
        Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, &mut st)?;
        autoreleasepool(|_| {
            let cb = &st.cb.as_ref().unwrap().0;
            let blit = cb
                .blitCommandEncoder()
                .ok_or_else(|| anyhow::anyhow!("metal: blitCommandEncoder creation failed"))?;
            if std::mem::take(&mut st.fence_pending) {
                blit.waitForFence(&self.fence.0);
            }
            blit.fillBuffer_range_value(dst, NSRange::new(0, bytes), 0);
            blit.updateFence(&self.fence.0);
            blit.endEncoding();
            st.fence_pending = true;
            Ok(())
        })
    }

    /// Encode a `MTLSharedEvent` signal on a command-buffer boundary and commit immediately under the scheduler lock.
    pub(crate) fn commit_and_signal_event(
        &self,
        graph_state: &HandleGraphState,
        value: u64,
    ) -> anyhow::Result<()> {
        let _exec = graph_state.lock_exec();
        {
            let gs = graph_state.inner.lock().unwrap();
            ensure!(
                gs.recording.is_none(),
                "metal: commit_and_signal_event cannot be called during graph() capture"
            );
        }
        let _gpu_guard = self.host_access_gate.read().unwrap();
        autoreleasepool(|_| {
            let mut st = self.state.lock().unwrap();
            Self::end_compute_encoder(None, &mut st);
            st.fence_pending = false;
            Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, &mut st)?;
            let cb = st.cb.take().unwrap();
            let sub_id = std::mem::take(&mut st.cb_sub_id);
            st.chain_seq += 1;
            st.chain_pending = true;
            let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.shared_event.0);
            cb.0.encodeSignalEvent_value(ev, value);
            cb.0.encodeSignalEvent_value(&self.chain_event.0, st.chain_seq);
            cb.0.commit();
            st.pending_cbs.push_back((sub_id, cb));
            self.poll_pending_cbs_locked(&mut st);
            Ok(())
        })
    }

    /// Encode a `MTLSharedEvent` wait at the start of a fresh command buffer.
    pub(crate) fn encode_wait_event(
        &self,
        graph_state: &HandleGraphState,
        value: u64,
    ) -> anyhow::Result<()> {
        let _exec = graph_state.lock_exec();
        {
            let gs = graph_state.inner.lock().unwrap();
            ensure!(
                gs.recording.is_none(),
                "metal: encode_wait_event cannot be called during graph() capture"
            );
        }
        let _gpu_guard = self.host_access_gate.read().unwrap();
        autoreleasepool(|_| {
            let mut st = self.state.lock().unwrap();
            if st.cb.is_some() {
                self.commit_async_cb_locked(&mut st);
            }
            let cb = Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, &mut st)?;
            let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.shared_event.0);
            cb.encodeWaitForEvent_value(ev, value);
            Ok(())
        })
    }

    /// Flush without waiting (`kick`), chaining GPU execution order to the next command buffer via `MTLEvent`.
    pub(crate) fn kick(&self, graph_state: &HandleGraphState) -> anyhow::Result<()> {
        let _exec = graph_state.lock_exec();
        {
            let mut gs = graph_state.inner.lock().unwrap();
            if let Some(rec) = gs.recording.as_mut() {
                rec.steps.push(RecordedStep::Kick);
                return Ok(());
            }
        }
        let _gpu_guard = self.host_access_gate.read().unwrap();
        autoreleasepool(|_| {
            let mut st = self.state.lock().unwrap();
            self.commit_async_cb_locked(&mut st);
            Ok(())
        })
    }

    fn sync_drain_inner(&self) -> anyhow::Result<(Option<std::time::Duration>, Option<anyhow::Error>)> {
        let (pending, target_cb, target_sub_id, timed) = autoreleasepool(|_| {
            let mut st = self.state.lock().unwrap();
            Self::end_compute_encoder(None, &mut st);
            st.fence_pending = false;
            self.poll_pending_cbs_locked(&mut st);
            if st.cb.is_some() {
                let cb = st.cb.take().unwrap();
                let sub_id = std::mem::take(&mut st.cb_sub_id);
                let pending: Vec<(u64, MetalCommandBuffer)> = st.pending_cbs.drain(..).collect();
                // Commit BEFORE releasing `st` lock so submission IDs and queue enqueue order match!
                cb.0.commit();
                Ok::<_, anyhow::Error>((pending, cb, sub_id, true))
            } else {
                // Allocate the empty sync command buffer BEFORE draining `pending_cbs` or clearing
                // `chain_pending` so an allocation failure never drops pending completion IDs or errors.
                let empty_cb = self
                    .queue
                    .0
                    .commandBuffer()
                    .ok_or_else(|| anyhow::anyhow!("metal: empty sync commandBuffer failed"))?;
                if std::mem::take(&mut st.chain_pending) {
                    empty_cb.encodeWaitForEvent_value(&self.chain_event.0, st.chain_seq);
                }
                let pending: Vec<(u64, MetalCommandBuffer)> = st.pending_cbs.drain(..).collect();
                let sub_id = self.residency.next_submission_id();
                // Commit BEFORE releasing `st` lock!
                empty_cb.commit();
                Ok((pending, MetalCommandBuffer(empty_cb), sub_id, false))
            }
        })?;

        // Wait outside the scheduler lock so other threads can enqueue while GPU completes.
        let mut first_err: Option<anyhow::Error> = None;
        for (sub_id, cb) in pending {
            let status = cb.0.status();
            if status != MTLCommandBufferStatus::Completed && status != MTLCommandBufferStatus::Error {
                cb.0.waitUntilCompleted();
            }
            let res = Self::check_cb(&cb.0);
            self.residency.mark_completed(sub_id);
            if let Err(e) = res {
                let msg = format!("{e:#}");
                self.record_async_error(sub_id, anyhow::anyhow!("{msg}"));
                if first_err.is_none() {
                    first_err = Some(anyhow::anyhow!("{msg}"));
                }
            }
        }

        target_cb.0.waitUntilCompleted();
        let target_res = Self::check_cb(&target_cb.0);
        self.residency.mark_completed(target_sub_id);
        if let Err(e) = target_res {
            let msg = format!("{e:#}");
            self.record_async_error(target_sub_id, anyhow::anyhow!("{msg}"));
            if first_err.is_none() {
                first_err = Some(anyhow::anyhow!("{msg}"));
            }
        }

        let dur = if timed {
            let start = target_cb.0.GPUStartTime();
            let end = target_cb.0.GPUEndTime();
            if end > start && start > 0.0 {
                Some(std::time::Duration::from_secs_f64(end - start))
            } else {
                None
            }
        } else {
            None
        };
        Ok((dur, first_err))
    }

    /// Commit pending work under the scheduler lock and wait until completion outside the lock.
    /// Surfaces any async command-buffer error unobserved by `handle_id` without erasing errors
    /// needed by other live shared handles, and returns GPU execution duration if available.
    pub(crate) fn sync_timed_for_handle(
        &self,
        handle_id: u64,
    ) -> anyhow::Result<Option<std::time::Duration>> {
        let (dur, first_err) = self.sync_drain_inner()?;
        // Advance this handle's cursor through all recorded errors and surface the first unseen one.
        let handle_err = self.take_async_error_for_handle(handle_id);
        if let Err(e) = handle_err {
            return Err(e);
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(dur)
    }

    pub(crate) fn sync_for_handle(&self, handle_id: u64) -> anyhow::Result<()> {
        let _ = self.sync_timed_for_handle(handle_id)?;
        Ok(())
    }

    /// Drain in-flight GPU work during `Metal::drop()` WITHOUT consuming unobserved async errors
    /// needed by other live shared handles.
    pub(crate) fn sync_for_drop(&self) {
        let _ = self.sync_drain_inner();
    }

    fn check_cb(cb: &ProtocolObject<dyn MTLCommandBuffer>) -> anyhow::Result<()> {
        let status = cb.status();
        if status == MTLCommandBufferStatus::Completed {
            return Ok(());
        }
        if let Some(err) = cb.error() {
            anyhow::bail!("metal: command buffer failed (status {:?}): {:?}", status, err);
        }
        anyhow::bail!("metal: command buffer ended with unexpected status {:?}", status);
    }
}
