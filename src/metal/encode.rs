//! Metal command encoding, explicit `MTLBarrierScopeBuffers`, `Vec<RecordedOp>` graph replay,
//! `MTLSharedEvent` timeline synchronization, and command-buffer submission tracking.

use crate::backend::MoeSync;
use crate::metal::pipeline::CompiledPipeline;
use crate::metal::residency::{ResidencyManager, SendSync};
use anyhow::ensure;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBarrierScope, MTLBlitCommandEncoder, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus,
    MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder, MTLDevice, MTLDispatchType,
    MTLEvent, MTLFence, MTLSharedEvent, MTLSize,
};
use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

/// Per-`CpuWorker` async GPU<->CPU `MTLSharedEvent` synchronization pair for partial-resident MoE.
pub(crate) struct MetalMoeSync {
    pub(crate) gpu_ev: SendSync<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    pub(crate) cpu_ev: SendSync<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    pub(crate) mb_start: u64,
    pub(crate) mb_end: u64,
    detached: AtomicBool,
    last_seq: AtomicU32,
    next_ord: AtomicU32,
}

impl MetalMoeSync {
    pub(crate) fn new(device: &ProtocolObject<dyn MTLDevice>, mb_addr: u64, bytes: usize) -> anyhow::Result<Self> {
        let gpu_ev = device
            .newSharedEvent()
            .ok_or_else(|| anyhow::anyhow!("metal: failed to create MoE GPU MTLSharedEvent"))?;
        let cpu_ev = device
            .newSharedEvent()
            .ok_or_else(|| anyhow::anyhow!("metal: failed to create MoE CPU MTLSharedEvent"))?;
        gpu_ev.setSignaledValue(0);
        cpu_ev.setSignaledValue(0);
        Ok(Self {
            gpu_ev: SendSync(gpu_ev),
            cpu_ev: SendSync(cpu_ev),
            mb_start: mb_addr,
            mb_end: mb_addr.saturating_add(bytes as u64),
            detached: AtomicBool::new(false),
            last_seq: AtomicU32::new(0),
            next_ord: AtomicU32::new(0),
        })
    }

    pub(crate) fn next_signal_ev(&self, seq: u32) -> u64 {
        let prev = self.last_seq.load(Ordering::Relaxed);
        let ord = if seq != prev {
            self.last_seq.store(seq, Ordering::Relaxed);
            self.next_ord.store(1, Ordering::Relaxed);
            0
        } else {
            self.next_ord.fetch_add(1, Ordering::Relaxed)
        };
        self.make_ev(seq, ord)
    }

    pub(crate) fn cur_wait_ev(&self, seq: u32) -> u64 {
        let ord = self.next_ord.load(Ordering::Relaxed).saturating_sub(1);
        self.make_ev(seq, ord)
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
    Kick,
    WaitMailbox { mb_host: usize, step_host: usize },
    MoeSignal { sync: Arc<MetalMoeSync>, step_host: usize },
    MoeWait { sync: Arc<MetalMoeSync>, step_host: usize },
}

#[derive(Clone)]
pub(crate) struct RecordedGraph {
    pub(crate) steps: Vec<RecordedStep>,
}

struct EncoderState {
    cb: Option<SendSync<Retained<ProtocolObject<dyn MTLCommandBuffer>>>>,
    cb_sub_id: u64,
    enc: Option<SendSync<Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>>>,
    needs_barrier: bool,
    fence_pending: bool,
    chain_seq: u64,
    chain_pending: bool,
    in_batch: bool,
    batch_had_op: bool,
    batch_entry_barrier: bool,
    recording: Option<Vec<RecordedStep>>,
    graphs: HashMap<u64, RecordedGraph>,
}

pub(crate) struct CommandScheduler {
    queue: SendSync<Retained<ProtocolObject<dyn MTLCommandQueue>>>,
    residency: Arc<ResidencyManager>,
    shared_event: SendSync<Retained<ProtocolObject<dyn MTLSharedEvent>>>,
    chain_event: SendSync<Retained<ProtocolObject<dyn MTLEvent>>>,
    fence: SendSync<Retained<ProtocolObject<dyn MTLFence>>>,
    event_seq: Mutex<u64>,
    state: Mutex<EncoderState>,
}

impl CommandScheduler {
    pub(crate) fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        residency: Arc<ResidencyManager>,
    ) -> anyhow::Result<Self> {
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
        Ok(Self {
            queue: SendSync(queue),
            residency,
            shared_event: SendSync(shared_event),
            chain_event: SendSync(chain_event),
            fence: SendSync(fence),
            event_seq: Mutex::new(0),
            state: Mutex::new(EncoderState {
                cb: None,
                cb_sub_id: 0,
                enc: None,
                needs_barrier: false,
                fence_pending: false,
                chain_seq: 0,
                chain_pending: false,
                in_batch: false,
                batch_had_op: false,
                batch_entry_barrier: false,
                recording: None,
                graphs: HashMap::new(),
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

    fn ensure_cb<'a>(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        residency: &ResidencyManager,
        chain_event: &ProtocolObject<dyn MTLEvent>,
        st: &'a mut EncoderState,
    ) -> anyhow::Result<&'a ProtocolObject<dyn MTLCommandBuffer>> {
        if st.cb.is_none() {
            let cb = queue
                .commandBuffer()
                .ok_or_else(|| anyhow::anyhow!("metal: commandBuffer allocation failed"))?;
            if std::mem::take(&mut st.chain_pending) {
                cb.encodeWaitForEvent_value(chain_event, st.chain_seq);
            }
            st.cb_sub_id = residency.next_submission_id();
            st.fence_pending = false;
            st.cb = Some(SendSync(cb));
        }
        Ok(&st.cb.as_ref().unwrap().0)
    }

    fn ensure_compute_encoder<'a>(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        residency: &ResidencyManager,
        chain_event: &ProtocolObject<dyn MTLEvent>,
        fence: &ProtocolObject<dyn MTLFence>,
        st: &'a mut EncoderState,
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
            st.enc = Some(SendSync(enc));
            st.needs_barrier = false;
        }
        Ok(&st.enc.as_ref().unwrap().0)
    }

    fn end_compute_encoder(fence: Option<&ProtocolObject<dyn MTLFence>>, st: &mut EncoderState) {
        if let Some(enc) = st.enc.take() {
            if let Some(f) = fence {
                enc.0.updateFence(f);
                st.fence_pending = true;
            }
            enc.0.endEncoding();
            st.needs_barrier = false;
        }
    }

    fn encode_one(
        queue: &ProtocolObject<dyn MTLCommandQueue>,
        residency: &ResidencyManager,
        chain_event: &ProtocolObject<dyn MTLEvent>,
        fence: &ProtocolObject<dyn MTLFence>,
        st: &mut EncoderState,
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
                let prev_sub = st.cb_sub_id;
                st.cb_sub_id = 0;
                prev.0.commit();
                prev.0.waitUntilCompleted();
                Self::check_cb(&prev.0)?;
                residency.mark_completed(prev_sub);
            }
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
        pipe: &CompiledPipeline,
        args: &[u8],
        grid: [usize; 3],
        threads: [usize; 3],
        dynamic_smem: usize,
    ) -> anyhow::Result<()> {
        let mut st = self.state.lock().unwrap();
        let barrier_before = if st.in_batch {
            std::mem::take(&mut st.batch_entry_barrier)
        } else {
            std::mem::take(&mut st.needs_barrier)
        };
        if let Some(rec) = &mut st.recording {
            rec.push(RecordedStep::Dispatch(RecordedOp {
                pipeline: pipe.clone(),
                args: args.to_vec(),
                grid,
                threads,
                dynamic_smem,
                barrier_before,
            }));
            if st.in_batch {
                st.batch_had_op = true;
            } else {
                st.needs_barrier = true;
            }
            return Ok(());
        }
        Self::encode_one(&self.queue.0, &self.residency, &self.chain_event.0, &self.fence.0, &mut st, pipe, args, grid, threads, dynamic_smem, barrier_before)?;
        if st.in_batch {
            st.batch_had_op = true;
        } else {
            st.needs_barrier = true;
        }
        if *SYNC_EACH {
            drop(st);
            self.sync()?;
        }
        Ok(())
    }

    /// Force a buffer barrier before the next dispatch, even when inside `batch()`.
    pub(crate) fn barrier_next(&self) {
        let mut st = self.state.lock().unwrap();
        if st.in_batch {
            st.batch_entry_barrier = true;
        } else {
            st.needs_barrier = true;
        }
    }

    /// Execute `f` without barriers between ops queued inside `f`, while preserving barrier ordering before and after.
    pub(crate) fn batch(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        let prev = {
            let mut st = self.state.lock().unwrap();
            let prev = (st.in_batch, st.batch_had_op);
            if !st.in_batch && st.needs_barrier {
                st.batch_entry_barrier = true;
                st.needs_barrier = false;
            }
            st.in_batch = true;
            st.batch_had_op = false;
            prev
        };
        let res = f();
        {
            let mut st = self.state.lock().unwrap();
            let had = st.batch_had_op;
            st.in_batch = prev.0;
            st.batch_had_op = prev.1 || had;
            if !st.in_batch {
                if had {
                    st.needs_barrier = true;
                    st.batch_entry_barrier = false;
                } else if std::mem::take(&mut st.batch_entry_barrier) {
                    st.needs_barrier = true;
                }
            }
        }
        res
    }

    /// Record ops into `Vec<RecordedOp>` on first use under `key`, or replay cached graph into active encoder.
    pub(crate) fn graph(&self, key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
        if *SYNC_EACH || std::env::var_os("STRATA_NO_GRAPH").is_some() {
            return f();
        }
        let cached = {
            let st = self.state.lock().unwrap();
            st.graphs.get(&key).cloned()
        };
        if let Some(g) = cached {
            return self.replay_graph(&g);
        }
        {
            let mut st = self.state.lock().unwrap();
            if st.recording.is_some() {
                drop(st);
                return f();
            }
            st.recording = Some(Vec::new());
            st.needs_barrier = false;
            st.batch_entry_barrier = false;
        }
        let res = f();
        let steps = {
            let mut st = self.state.lock().unwrap();
            st.needs_barrier = false;
            st.batch_entry_barrier = false;
            st.recording.take().unwrap_or_default()
        };
        res?;
        let g = RecordedGraph { steps };
        self.replay_graph(&g)?;
        self.state.lock().unwrap().graphs.insert(key, g);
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

    fn exec_moe_signal(&self, st: &mut EncoderState, sync: &MetalMoeSync, step_host: usize) {
        let seq = unsafe { (step_host as *const u32).add(1).read_volatile() };
        let ev_val = sync.next_signal_ev(seq);
        Self::end_compute_encoder(None, st);
        st.fence_pending = false;
        st.cb_sub_id = 0;
        if let Some(cb) = st.cb.take() {
            st.chain_seq += 1;
            st.chain_pending = true;
            let gpu_ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*sync.gpu_ev.0);
            cb.0.encodeSignalEvent_value(gpu_ev, ev_val);
            cb.0.encodeSignalEvent_value(&self.chain_event.0, st.chain_seq);
            cb.0.commit();
        }
    }

    fn exec_moe_wait(&self, st: &mut EncoderState, sync: &MetalMoeSync, step_host: usize) -> anyhow::Result<()> {
        let seq = unsafe { (step_host as *const u32).add(1).read_volatile() };
        let ev_val = sync.cur_wait_ev(seq);
        Self::end_compute_encoder(None, st);
        st.fence_pending = false;
        st.cb_sub_id = 0;
        if let Some(cb) = st.cb.take() {
            st.chain_seq += 1;
            st.chain_pending = true;
            cb.0.encodeSignalEvent_value(&self.chain_event.0, st.chain_seq);
            cb.0.commit();
        }
        let cb = Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, st)?;
        let cpu_ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*sync.cpu_ev.0);
        cb.encodeWaitForEvent_value(cpu_ev, ev_val);
        Ok(())
    }

    pub(crate) fn moe_signal(&self, sync: Arc<MetalMoeSync>, step_host: usize) -> anyhow::Result<()> {
        let mut st = self.state.lock().unwrap();
        if let Some(rec) = st.recording.as_mut() {
            rec.push(RecordedStep::MoeSignal { sync, step_host });
            return Ok(());
        }
        self.exec_moe_signal(&mut st, &sync, step_host);
        Ok(())
    }

    pub(crate) fn moe_wait(&self, sync: Arc<MetalMoeSync>, step_host: usize) -> anyhow::Result<()> {
        let mut st = self.state.lock().unwrap();
        if let Some(rec) = st.recording.as_mut() {
            rec.push(RecordedStep::MoeWait { sync, step_host });
            return Ok(());
        }
        self.exec_moe_wait(&mut st, &sync, step_host)
    }

    pub(crate) fn wait_mailbox(&self, mb_host: usize, step_host: usize) -> anyhow::Result<()> {
        {
            let mut st = self.state.lock().unwrap();
            if let Some(rec) = st.recording.as_mut() {
                rec.push(RecordedStep::WaitMailbox { mb_host, step_host });
                return Ok(());
            }
        }
        self.kick()?;
        Self::host_wait_mailbox(mb_host, step_host);
        Ok(())
    }

    fn replay_graph(&self, g: &RecordedGraph) -> anyhow::Result<()> {
        let mut st = self.state.lock().unwrap();
        let entry_barrier = st.needs_barrier;
        let mut first_dispatch = true;
        let mut had_dispatch = false;
        for step in &g.steps {
            match step {
                RecordedStep::Dispatch(op) => {
                    let b = if first_dispatch { entry_barrier } else { op.barrier_before };
                    first_dispatch = false;
                    had_dispatch = true;
                    Self::encode_one(&self.queue.0, &self.residency, &self.chain_event.0, &self.fence.0, &mut st, &op.pipeline, &op.args, op.grid, op.threads, op.dynamic_smem, b)?;
                }
                RecordedStep::Kick => {
                    Self::end_compute_encoder(None, &mut st);
                    st.fence_pending = false;
                    st.cb_sub_id = 0;
                    if let Some(cb) = st.cb.take() {
                        st.chain_seq += 1;
                        st.chain_pending = true;
                        cb.0.encodeSignalEvent_value(&self.chain_event.0, st.chain_seq);
                        cb.0.commit();
                    }
                }
                RecordedStep::WaitMailbox { mb_host, step_host } => {
                    Self::end_compute_encoder(None, &mut st);
                    st.fence_pending = false;
                    st.cb_sub_id = 0;
                    if let Some(cb) = st.cb.take() {
                        st.chain_seq += 1;
                        st.chain_pending = true;
                        cb.0.encodeSignalEvent_value(&self.chain_event.0, st.chain_seq);
                        cb.0.commit();
                    }
                    drop(st);
                    Self::host_wait_mailbox(*mb_host, *step_host);
                    st = self.state.lock().unwrap();
                }
                RecordedStep::MoeSignal { sync, step_host } => {
                    self.exec_moe_signal(&mut st, sync, *step_host);
                }
                RecordedStep::MoeWait { sync, step_host } => {
                    self.exec_moe_wait(&mut st, sync, *step_host)?;
                }
            }
        }
        if had_dispatch {
            st.needs_barrier = true;
        }
        Ok(())
    }

    pub(crate) fn graph_drop(&self, key: u64) {
        self.state.lock().unwrap().graphs.remove(&key);
    }

    pub(crate) fn graph_clear(&self) {
        self.state.lock().unwrap().graphs.clear();
    }

    pub(crate) fn dtod(
        &self,
        src: &ProtocolObject<dyn MTLBuffer>,
        src_off: usize,
        dst: &ProtocolObject<dyn MTLBuffer>,
        dst_off: usize,
        bytes: usize,
    ) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap();
        Self::end_compute_encoder(Some(&self.fence.0), &mut st);
        let cb = Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, &mut st)?;
        let blit = cb
            .blitCommandEncoder()
            .ok_or_else(|| anyhow::anyhow!("metal: blitCommandEncoder creation failed"))?;
        if std::mem::take(&mut st.fence_pending) {
            blit.waitForFence(&self.fence.0);
        }
        unsafe { blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(src, src_off, dst, dst_off, bytes) };
        blit.updateFence(&self.fence.0);
        blit.endEncoding();
        st.fence_pending = true;
        Ok(())
    }

    #[allow(dead_code)]
    pub(crate) fn memset(&self, dst: &ProtocolObject<dyn MTLBuffer>, bytes: usize) -> anyhow::Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        let mut st = self.state.lock().unwrap();
        Self::end_compute_encoder(Some(&self.fence.0), &mut st);
        let cb = Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, &mut st)?;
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
    }

    /// Encode a `MTLSharedEvent` signal on a command-buffer boundary and commit immediately.
    pub(crate) fn commit_and_signal_event(&self, value: u64) -> anyhow::Result<()> {
        let (cb, chain_seq) = {
            let mut st = self.state.lock().unwrap();
            Self::end_compute_encoder(None, &mut st);
            st.fence_pending = false;
            Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, &mut st)?;
            st.cb_sub_id = 0;
            st.chain_seq += 1;
            st.chain_pending = true;
            (st.cb.take().unwrap().0, st.chain_seq)
        };
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.shared_event.0);
        cb.encodeSignalEvent_value(ev, value);
        cb.encodeSignalEvent_value(&self.chain_event.0, chain_seq);
        cb.commit();
        Ok(())
    }

    /// Encode a `MTLSharedEvent` wait at the start of a fresh command buffer.
    pub(crate) fn encode_wait_event(&self, value: u64) -> anyhow::Result<()> {
        let mut st = self.state.lock().unwrap();
        if st.cb.is_some() {
            Self::end_compute_encoder(None, &mut st);
            st.fence_pending = false;
            if let Some(cb) = st.cb.take() {
                st.cb_sub_id = 0;
                st.chain_seq += 1;
                st.chain_pending = true;
                cb.0.encodeSignalEvent_value(&self.chain_event.0, st.chain_seq);
                cb.0.commit();
            }
        }
        let cb = Self::ensure_cb(&self.queue.0, &self.residency, &self.chain_event.0, &mut st)?;
        let ev: &ProtocolObject<dyn MTLEvent> = ProtocolObject::from_ref(&*self.shared_event.0);
        cb.encodeWaitForEvent_value(ev, value);
        Ok(())
    }

    /// Flush without waiting (`kick`), chaining GPU execution order to the next command buffer via `MTLEvent`.
    pub(crate) fn kick(&self) -> anyhow::Result<()> {
        let (cb, chain_seq) = {
            let mut st = self.state.lock().unwrap();
            if let Some(rec) = st.recording.as_mut() {
                rec.push(RecordedStep::Kick);
                return Ok(());
            }
            Self::end_compute_encoder(None, &mut st);
            st.fence_pending = false;
            st.cb_sub_id = 0;
            match st.cb.take() {
                Some(cb) => {
                    st.chain_seq += 1;
                    st.chain_pending = true;
                    (Some(cb), st.chain_seq)
                }
                None => (None, 0),
            }
        };
        if let Some(cb) = cb {
            cb.0.encodeSignalEvent_value(&self.chain_event.0, chain_seq);
            cb.0.commit();
        }
        Ok(())
    }

    /// Commit pending work and wait until completion. Returns GPU execution duration if available.
    pub(crate) fn sync_timed(&self) -> anyhow::Result<Option<std::time::Duration>> {
        let (cb, cb_sub_id, wait_chain) = {
            let mut st = self.state.lock().unwrap();
            Self::end_compute_encoder(None, &mut st);
            st.fence_pending = false;
            let sub_id = st.cb_sub_id;
            st.cb_sub_id = 0;
            let cb = st.cb.take();
            let wait_chain = if cb.is_none() && std::mem::take(&mut st.chain_pending) {
                Some(st.chain_seq)
            } else {
                None
            };
            (cb, sub_id, wait_chain)
        };
        let Some(cb) = cb else {
            let empty_cb = self
                .queue
                .0
                .commandBuffer()
                .ok_or_else(|| anyhow::anyhow!("metal: empty sync commandBuffer failed"))?;
            if let Some(seq) = wait_chain {
                empty_cb.encodeWaitForEvent_value(&self.chain_event.0, seq);
            }
            let sub_id = self.residency.next_submission_id();
            empty_cb.commit();
            empty_cb.waitUntilCompleted();
            Self::check_cb(&empty_cb)?;
            self.residency.mark_completed(sub_id);
            return Ok(None);
        };
        cb.0.commit();
        cb.0.waitUntilCompleted();
        Self::check_cb(&cb.0)?;
        self.residency.mark_completed(cb_sub_id);
        let start = cb.0.GPUStartTime();
        let end = cb.0.GPUEndTime();
        if end > start && start > 0.0 {
            Ok(Some(std::time::Duration::from_secs_f64(end - start)))
        } else {
            Ok(None)
        }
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
