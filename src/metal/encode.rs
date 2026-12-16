//! Metal command encoding, explicit `MTLBarrierScopeBuffers`, per-handle `Vec<RecordedStep>` graph replay,
//! monotonic 64-bit `MTLSharedEvent` timeline synchronization, and ordered command-buffer tracking.

use crate::backend::{Buf, MoeSync};
use crate::metal::pipeline::CompiledPipeline;
use crate::metal::residency::{
    MetalBuffer, MetalCommandBuffer, MetalCommandQueue, MetalComputeEncoder, MetalEvent,
    MetalFence, MetalSharedEvent, ResidencyManager,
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
use std::collections::{HashMap, VecDeque};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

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
    detached: AtomicBool,
    timeline: Mutex<MoeTimeline>,
}

impl MetalMoeSync {
    pub(crate) fn new(device: &ProtocolObject<dyn MTLDevice>, mb_addr: u64, bytes: usize) -> anyhow::Result<Self> {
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
            detached: AtomicBool::new(false),
            timeline: Mutex::new(MoeTimeline {
                last_seq: 0,
                ev_gen: 0,
                next_ord: 0,
            }),
        })
    }

    pub(crate) fn next_signal_ev(&self, seq: u32) -> u64 {
        let mut tl = self.timeline.lock().unwrap();
        let ord = if seq != tl.last_seq {
            let delta = MoeTimeline::step_delta(tl.last_seq, seq);
            tl.ev_gen = tl.ev_gen.saturating_add(delta);
            tl.last_seq = seq;
            tl.next_ord = 1;
            0
        } else {
            let o = tl.next_ord;
            tl.next_ord = o.wrapping_add(1);
            o
        };
        (tl.ev_gen << 16) | (u64::from(ord) + 1)
    }

    pub(crate) fn cur_wait_ev(&self, seq: u32) -> u64 {
        let tl = self.timeline.lock().unwrap();
        let (ev_gen, ord) = if seq == tl.last_seq {
            (tl.ev_gen, tl.next_ord.saturating_sub(1))
        } else {
            let delta = MoeTimeline::step_delta(tl.last_seq, seq);
            (tl.ev_gen.saturating_add(delta), 0)
        };
        (ev_gen << 16) | (u64::from(ord) + 1)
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
    WaitMailbox { mb_host: usize, step_host: usize },
    MoeSignal { sync: Arc<MetalMoeSync>, step_host: usize },
    MoeWait { sync: Arc<MetalMoeSync>, step_host: usize },
}

#[derive(Clone)]
pub(crate) struct RecordedGraph {
    pub(crate) steps: Vec<RecordedStep>,
    /// Keeps scratch/staging `Buf` owners alive for the lifetime of this recorded graph.
    pub(crate) _retained_bufs: Vec<Buf>,
}

struct RecordingInProgress {
    steps: Vec<RecordedStep>,
    retained_bufs: Vec<Buf>,
}

/// Per-`Metal` handle recording, batching, barrier, and graph-cache state.
/// Kept separate from the shared `CommandScheduler` so `Backend::share()` handles never interfere.
#[derive(Default)]
pub(crate) struct GraphState {
    in_batch: bool,
    batch_had_op: bool,
    batch_entry_barrier: bool,
    needs_barrier: bool,
    recording: Option<RecordingInProgress>,
    graphs: HashMap<u64, RecordedGraph>,
}

impl GraphState {
    pub(crate) fn retain_if_recording(&mut self, buf: Buf) {
        if let Some(rec) = &mut self.recording {
            rec.retained_bufs.push(buf);
        }
    }

    pub(crate) fn graph_drop(&mut self, key: u64) {
        self.graphs.remove(&key);
    }

    pub(crate) fn graph_clear(&mut self) {
        self.graphs.clear();
    }

    #[cfg(test)]
    pub(crate) fn graph_count(&self) -> usize {
        self.graphs.len()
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

struct QueueState {
    cb: Option<MetalCommandBuffer>,
    cb_sub_id: u64,
    enc: Option<MetalComputeEncoder>,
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
    event_seq: Mutex<u64>,
    async_error: Mutex<Option<String>>,
    state: Mutex<QueueState>,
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
            event_seq: Mutex::new(0),
            async_error: Mutex::new(None),
            state: Mutex::new(QueueState {
                cb: None,
                cb_sub_id: 0,
                enc: None,
                fence_pending: false,
                chain_seq: 0,
                chain_pending: false,
                pending_cbs: VecDeque::new(),
            }),
        })
    }

    pub(crate) fn shared_event(&self) -> Retained<ProtocolObject<dyn MTLSharedEvent>> {
        self.shared_event.0.clone()
    }

    pub(crate) fn next_event_value(&self) -> u64 {
        let mut seq = self.event_seq.lock().unwrap();
        *seq += 1;
        *seq
    }

    fn record_async_error(&self, err: anyhow::Error) {
        let mut slot = self.async_error.lock().unwrap();
        if slot.is_none() {
            *slot = Some(format!("{err:#}"));
        }
    }

    fn take_async_error(&self) -> anyhow::Result<()> {
        if let Some(msg) = self.async_error.lock().unwrap().take() {
            anyhow::bail!("{msg}");
        }
        Ok(())
    }

    /// Reap any already-completed async command buffers so errors are captured and
    /// `residency.mark_completed(sub_id)` fires promptly.
    fn poll_pending_cbs_locked(&self, st: &mut QueueState) {
        let mut i = 0;
        while i < st.pending_cbs.len() {
            let status = st.pending_cbs[i].1.0.status();
            if status == MTLCommandBufferStatus::Completed || status == MTLCommandBufferStatus::Error {
                let (sub_id, cb) = st.pending_cbs.remove(i).unwrap();
                if let Err(e) = Self::check_cb(&cb.0) {
                    self.record_async_error(e);
                }
                self.residency.mark_completed(sub_id);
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
        st: &'a mut QueueState,
    ) -> anyhow::Result<&'a ProtocolObject<dyn MTLComputeCommandEncoder>> {
        Self::ensure_cb(queue, residency, chain_event, st)?;
        if st.enc.is_none() {
            let dtype = if *SYNC_EACH || *USE_SERIAL {
                MTLDispatchType::Serial
            } else {
                MTLDispatchType::Concurrent
            };
            let enc = st
                .cb
                .as_ref()
                .unwrap()
                .0
                .computeCommandEncoderWithDispatchType(dtype)
                .ok_or_else(|| anyhow::anyhow!("metal: computeCommandEncoder creation failed"))?;
            if std::mem::take(&mut st.fence_pending) {
                enc.waitForFence(fence);
            }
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

    fn encode_one(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        residency: &ResidencyManager,
        chain_event: &ProtocolObject<dyn MTLEvent>,
        fence: &ProtocolObject<dyn MTLFence>,
        st: &mut QueueState,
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
        if *KPROF {
            // Flush any previously queued work before measuring this dispatch in isolation.
            Self::end_compute_encoder(None, st);
            st.fence_pending = false;
            if let Some(prev) = st.cb.take() {
                let prev_sub = std::mem::take(&mut st.cb_sub_id);
                prev.0.commit();
                prev.0.waitUntilCompleted();
                Self::check_cb(&prev.0)?;
                residency.mark_completed(prev_sub);
            }
            let (gpu_ms, wall_ms) = autoreleasepool(|_| {
                let cb = queue
                    .commandBuffer()
                    .ok_or_else(|| anyhow::anyhow!("metal: kprof commandBuffer failed"))?;
                if std::mem::take(&mut st.chain_pending) {
                    cb.encodeWaitForEvent_value(chain_event, st.chain_seq);
                }
                let sub_id = residency.next_submission_id();
                let enc = cb
                    .computeCommandEncoderWithDispatchType(MTLDispatchType::Serial)
                    .ok_or_else(|| anyhow::anyhow!("metal: kprof computeCommandEncoder failed"))?;
                enc.setComputePipelineState(&pipe.pso.0);
                if !args.is_empty() {
                    ensure!(args.len() <= 4096, "metal: setBytes args {} B exceeds 4096 B limit", args.len());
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
                let t0 = std::time::Instant::now();
                cb.commit();
                cb.waitUntilCompleted();
                let wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
                Self::check_cb(&cb)?;
                residency.mark_completed(sub_id);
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
        let enc = Self::ensure_compute_encoder(queue, residency, chain_event, fence, st)?;
        if explicit_barrier && !*USE_SERIAL {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        enc.setComputePipelineState(&pipe.pso.0);
        if !args.is_empty() {
            ensure!(args.len() <= 4096, "metal: setBytes args {} B exceeds 4096 B limit", args.len());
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
        Ok(())
    }

    /// Queue (or record into active graph) a compute kernel with `args` passed via `setBytes(..., index = 0)`.
    pub(crate) fn dispatch(
        &self,
        graph_state: &Mutex<GraphState>,
        pipe: &CompiledPipeline,
        args: &[u8],
        grid: [usize; 3],
        threads: [usize; 3],
        dynamic_smem: usize,
    ) -> anyhow::Result<()> {
        pipe.validate_launch(threads, dynamic_smem)?;
        let barrier_before = {
            let mut gs = graph_state.lock().unwrap();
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
            let mut st = self.state.lock().unwrap();
            Self::encode_one(
                &self.queue.0,
                &self.residency,
                &self.chain_event.0,
                &self.fence.0,
                &mut st,
                pipe,
                args,
                grid,
                threads,
                dynamic_smem,
                barrier_before,
            )?;
        }
        if *SYNC_EACH {
            self.sync()?;
        }
        Ok(())
    }

    /// Force a buffer barrier before the next dispatch, even when inside `batch()`.
    pub(crate) fn barrier_next(&self, graph_state: &Mutex<GraphState>) {
        let mut gs = graph_state.lock().unwrap();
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
        graph_state: &Mutex<GraphState>,
        f: &mut dyn FnMut() -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        let (prev_in_batch, prev_had_op) = {
            let mut gs = graph_state.lock().unwrap();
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
            gs: graph_state,
            prev_in_batch,
            prev_had_op,
        };
        f()
    }

    /// Record ops into `Vec<RecordedStep>` on first use under `key`, or replay cached graph into active encoder.
    /// Preserves incoming barrier state on cold capture and restores cleanly on error or panic.
    pub(crate) fn graph(
        &self,
        graph_state: &Mutex<GraphState>,
        key: u64,
        f: &mut dyn FnMut() -> anyhow::Result<()>,
    ) -> anyhow::Result<()> {
        if *SYNC_EACH || std::env::var_os("STRATA_NO_GRAPH").is_some() {
            return f();
        }
        let cached = {
            let gs = graph_state.lock().unwrap();
            gs.graphs.get(&key).cloned()
        };
        if let Some(g) = cached {
            return self.replay_graph(graph_state, &g);
        }
        let (saved_needs_barrier, saved_batch_entry_barrier) = {
            let mut gs = graph_state.lock().unwrap();
            if gs.recording.is_some() {
                drop(gs);
                return f();
            }
            let saved = (gs.needs_barrier, gs.batch_entry_barrier);
            gs.recording = Some(RecordingInProgress {
                steps: Vec::new(),
                retained_bufs: Vec::new(),
            });
            gs.needs_barrier = false;
            gs.batch_entry_barrier = false;
            saved
        };
        let mut guard = RecordGuard {
            gs: graph_state,
            saved_needs_barrier,
            saved_batch_entry_barrier,
            committed: false,
        };
        let res = f();
        let rec = {
            let mut gs = graph_state.lock().unwrap();
            gs.needs_barrier = saved_needs_barrier;
            gs.batch_entry_barrier = saved_batch_entry_barrier;
            guard.committed = true;
            gs.recording.take()
        };
        res?;
        let rec = rec.unwrap_or(RecordingInProgress {
            steps: Vec::new(),
            retained_bufs: Vec::new(),
        });
        let g = RecordedGraph {
            steps: rec.steps,
            _retained_bufs: rec.retained_bufs,
        };
        self.replay_graph(graph_state, &g)?;
        graph_state.lock().unwrap().graphs.insert(key, g);
        Ok(())
    }

    fn host_wait_mailbox(mb_host: usize, step_host: usize) {
        let step_p = step_host as *const u32;
        let mb_p = mb_host as *const u32;
        let seq = unsafe { step_p.add(1).read_volatile() };
        let mut spins = 0u32;
        loop {
            let skip = unsafe { mb_p.add(2).read_volatile() };
            let done = unsafe { mb_p.add(16).read_volatile() };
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
    }

    /// Always emit the GPU shared-event signal, even when `st.cb` is `None` (e.g. under `KPROF` / `STRATA_METAL_SYNC`),
    /// by allocating an ordered command buffer when needed.
    fn exec_moe_signal(&self, st: &mut QueueState, sync: &MetalMoeSync, step_host: usize) -> anyhow::Result<()> {
        let seq = unsafe { (step_host as *const u32).add(1).read_volatile() };
        let ev_val = sync.next_signal_ev(seq);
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
    }

    fn exec_moe_wait(&self, st: &mut QueueState, sync: &MetalMoeSync, step_host: usize) -> anyhow::Result<()> {
        let seq = unsafe { (step_host as *const u32).add(1).read_volatile() };
        let ev_val = sync.cur_wait_ev(seq);
        self.commit_async_cb_locked(st);
        let cb = Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, st)?;
        let cpu_ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*sync.cpu_ev.0);
        cb.encodeWaitForEvent_value(cpu_ev, ev_val);
        Ok(())
    }

    pub(crate) fn moe_signal(
        &self,
        graph_state: &Mutex<GraphState>,
        sync: Arc<MetalMoeSync>,
        step_host: usize,
    ) -> anyhow::Result<()> {
        {
            let mut gs = graph_state.lock().unwrap();
            if let Some(rec) = gs.recording.as_mut() {
                rec.steps.push(RecordedStep::MoeSignal { sync, step_host });
                return Ok(());
            }
        }
        let mut st = self.state.lock().unwrap();
        self.exec_moe_signal(&mut st, &sync, step_host)
    }

    pub(crate) fn moe_wait(
        &self,
        graph_state: &Mutex<GraphState>,
        sync: Arc<MetalMoeSync>,
        step_host: usize,
    ) -> anyhow::Result<()> {
        {
            let mut gs = graph_state.lock().unwrap();
            if let Some(rec) = gs.recording.as_mut() {
                rec.steps.push(RecordedStep::MoeWait { sync, step_host });
                return Ok(());
            }
        }
        let mut st = self.state.lock().unwrap();
        self.exec_moe_wait(&mut st, &sync, step_host)
    }

    pub(crate) fn wait_mailbox(
        &self,
        graph_state: &Mutex<GraphState>,
        mb_host: usize,
        step_host: usize,
    ) -> anyhow::Result<()> {
        {
            let mut gs = graph_state.lock().unwrap();
            if let Some(rec) = gs.recording.as_mut() {
                rec.steps.push(RecordedStep::WaitMailbox { mb_host, step_host });
                return Ok(());
            }
        }
        self.kick(graph_state)?;
        Self::host_wait_mailbox(mb_host, step_host);
        Ok(())
    }

    fn replay_graph(&self, graph_state: &Mutex<GraphState>, g: &RecordedGraph) -> anyhow::Result<()> {
        let entry_barrier = {
            let mut gs = graph_state.lock().unwrap();
            if gs.in_batch {
                std::mem::take(&mut gs.batch_entry_barrier)
            } else {
                std::mem::take(&mut gs.needs_barrier)
            }
        };
        let mut st = self.state.lock().unwrap();
        let mut first_dispatch = true;
        let mut had_op = false;
        for step in &g.steps {
            match step {
                RecordedStep::Dispatch(op) => {
                    let b = if first_dispatch {
                        entry_barrier || op.barrier_before
                    } else {
                        op.barrier_before
                    };
                    first_dispatch = false;
                    had_op = true;
                    Self::encode_one(
                        &self.queue.0,
                        &self.residency,
                        &self.chain_event.0,
                        &self.fence.0,
                        &mut st,
                        &op.pipeline,
                        &op.args,
                        op.grid,
                        op.threads,
                        op.dynamic_smem,
                        b,
                    )?;
                }
                RecordedStep::Blit { src, src_off, dst, dst_off, bytes } => {
                    first_dispatch = false;
                    had_op = true;
                    Self::encode_blit(
                        &self.queue.0,
                        &self.residency,
                        &self.chain_event.0,
                        &self.fence.0,
                        &mut st,
                        &src.0,
                        *src_off,
                        &dst.0,
                        *dst_off,
                        *bytes,
                    )?;
                }
                RecordedStep::Kick => {
                    self.commit_async_cb_locked(&mut st);
                }
                RecordedStep::WaitMailbox { mb_host, step_host } => {
                    self.commit_async_cb_locked(&mut st);
                    drop(st);
                    Self::host_wait_mailbox(*mb_host, *step_host);
                    st = self.state.lock().unwrap();
                }
                RecordedStep::MoeSignal { sync, step_host } => {
                    self.exec_moe_signal(&mut st, sync, *step_host)?;
                }
                RecordedStep::MoeWait { sync, step_host } => {
                    self.exec_moe_wait(&mut st, sync, *step_host)?;
                }
            }
        }
        drop(st);
        if had_op {
            let mut gs = graph_state.lock().unwrap();
            if gs.in_batch {
                gs.batch_had_op = true;
            } else {
                gs.needs_barrier = true;
            }
        }
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn dtod(
        &self,
        graph_state: &Mutex<GraphState>,
        src: Retained<ProtocolObject<dyn MTLBuffer>>,
        src_off: usize,
        dst: Retained<ProtocolObject<dyn MTLBuffer>>,
        dst_off: usize,
        bytes: usize,
    ) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        {
            let mut gs = graph_state.lock().unwrap();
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
    pub(crate) fn commit_and_signal_event(&self, value: u64) -> anyhow::Result<()> {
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
    }

    /// Encode a `MTLSharedEvent` wait at the start of a fresh command buffer.
    pub(crate) fn encode_wait_event(&self, value: u64) -> anyhow::Result<()> {
        let mut st = self.state.lock().unwrap();
        if st.cb.is_some() {
            self.commit_async_cb_locked(&mut st);
        }
        let cb = Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, &mut st)?;
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.shared_event.0);
        cb.encodeWaitForEvent_value(ev, value);
        Ok(())
    }

    /// Flush without waiting (`kick`), chaining GPU execution order to the next command buffer via `MTLEvent`.
    pub(crate) fn kick(&self, graph_state: &Mutex<GraphState>) -> anyhow::Result<()> {
        {
            let mut gs = graph_state.lock().unwrap();
            if let Some(rec) = gs.recording.as_mut() {
                rec.steps.push(RecordedStep::Kick);
                return Ok(());
            }
        }
        autoreleasepool(|_| {
            let mut st = self.state.lock().unwrap();
            self.commit_async_cb_locked(&mut st);
            Ok(())
        })
    }

    /// Commit pending work under the scheduler lock and wait until completion outside the lock.
    /// Surfaces any async command-buffer error and returns GPU execution duration if available.
    pub(crate) fn sync_timed(&self) -> anyhow::Result<Option<std::time::Duration>> {
        let (pending, target_cb, target_sub_id, timed) = autoreleasepool(|_| {
            let mut st = self.state.lock().unwrap();
            Self::end_compute_encoder(None, &mut st);
            st.fence_pending = false;
            self.poll_pending_cbs_locked(&mut st);
            let pending: Vec<(u64, MetalCommandBuffer)> = st.pending_cbs.drain(..).collect();
            if let Some(cb) = st.cb.take() {
                let sub_id = std::mem::take(&mut st.cb_sub_id);
                // Commit BEFORE releasing `st` lock so submission IDs and queue enqueue order match!
                cb.0.commit();
                Ok::<_, anyhow::Error>((pending, cb, sub_id, true))
            } else {
                let wait_chain = if std::mem::take(&mut st.chain_pending) {
                    Some(st.chain_seq)
                } else {
                    None
                };
                let empty_cb = self
                    .queue
                    .0
                    .commandBuffer()
                    .ok_or_else(|| anyhow::anyhow!("metal: empty sync commandBuffer failed"))?;
                if let Some(seq) = wait_chain {
                    empty_cb.encodeWaitForEvent_value(&self.chain_event.0, seq);
                }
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
            if let Err(e) = Self::check_cb(&cb.0) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            self.residency.mark_completed(sub_id);
        }

        target_cb.0.waitUntilCompleted();
        if let Err(e) = Self::check_cb(&target_cb.0) {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
        self.residency.mark_completed(target_sub_id);

        if let Err(e) = self.take_async_error() {
            if first_err.is_none() {
                first_err = Some(e);
            }
        }
        if let Some(e) = first_err {
            return Err(e);
        }

        if timed {
            let start = target_cb.0.GPUStartTime();
            let end = target_cb.0.GPUEndTime();
            if end > start && start > 0.0 {
                return Ok(Some(std::time::Duration::from_secs_f64(end - start)));
            }
        }
        Ok(None)
    }

    pub(crate) fn sync(&self) -> anyhow::Result<()> {
        let _ = self.sync_timed()?;
        Ok(())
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
