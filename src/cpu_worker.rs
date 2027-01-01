//! CPU side of the expert split, without per-layer stream syncs. For each MoE layer the GPU writes routing ids,
//! weights, cache slots and (when some expert missed) the normed activation into host-mapped pinned memory, then
//! raises the layer's request flag (on CUDA a layer with no miss raises only its skip flag). This worker spins on the
//! flag, computes the missed experts with `cpu_moe`, writes their weighted sum back and raises the done flag, which the
//! GPU combine kernel waits on only if the layer missed. With explicit handoff the worker instead waits for
//! a host-published submission before reading the mailbox, and the host adds the CPU result after DONE.

use crate::model::Model;
use crate::backend::{Backend, Buf, HostSignal, MoeSync};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};
use std::sync::{Arc, Mutex, mpsc};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Word offsets inside one layer's mailbox. Flags sit on separate cache lines.
pub const REQ: usize = 0;
/// Tokens in the request (1 for decode, up to `TMAX` for a multi-token verify).
pub const NTOK: usize = 1;
/// Raised instead of REQ, with no data, when no expert of the layer missed (CUDA only; Vulkan raises REQ).
pub const SKIP: usize = 2;
/// Vulkan: the combine's verdict on its wait (0 open, 1 the worker answered, 2 gave up; see mb_wait.glsl).
pub const VERDICT: usize = 8;
pub const DONE: usize = 16;
pub const IDS: usize = 32;

/// Most tokens one request may carry (1 current + up to 16 speculative draft tokens).
pub const TMAX: usize = 17;

/// `--tail-skip R`, 0 = off: a CPU expert that every token of a request ranks at R or lower is neither read nor
/// computed, and its weight is dropped (the other weights are not rescaled), as PolyStrata's route tail skip. Experts
/// in VRAM always run. Process-wide, like `crate::ctx_limit`: set before the model loads.
static TAIL_SKIP: AtomicUsize = AtomicUsize::new(0);
/// CPU expert picks the workers saw while `--tail-skip` was on, and how many of them they dropped.
static TAIL_PICKS: AtomicU64 = AtomicU64::new(0);
static TAIL_DROPPED: AtomicU64 = AtomicU64::new(0);

pub fn set_tail_skip(rank: usize) { TAIL_SKIP.store(rank, Ordering::Relaxed); }

/// Which picks of a request run. `v` is a mailbox's ids, weight bits and slots, `kt` words each, for tokens of `k`
/// picks (token t at t * k); slot -1 is an expert on the CPU (-2: the GPU reads it from host memory). A CPU pick is
/// dropped when its expert's best rank over the request's tokens is `rank` or lower (0-based within the token, by
/// weight, ties by position): in a verify window an expert one token needs runs for all of them. GPU picks, and every
/// pick at `rank` 0, are kept.
pub fn tail_keep(v: &[u32], kt: usize, k: usize, rank: usize) -> Vec<bool> {
    let mut keep = vec![true; kt];
    if rank == 0 { return keep; }
    let w = |j: usize| f32::from_bits(v[kt + j]);
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    let rank_of = |j: usize| { let t0 = j / k * k; (t0..t0 + k).filter(|&i| w(i) > w(j) || (w(i) == w(j) && i < j)).count() };
    let mut best = std::collections::HashMap::<u32, usize>::new();
    for j in (0..kt).filter(|&j| cpu(j)) {
        let r = rank_of(j);
        best.entry(v[j]).and_modify(|b| *b = (*b).min(r)).or_insert(r);
    }
    for j in (0..kt).filter(|&j| cpu(j)) { keep[j] = best[&v[j]] < rank; }
    keep
}

/// `tail_keep` with the rank in effect, counting the CPU picks it sees and drops.
pub(crate) fn tail_select(v: &[u32], kt: usize, k: usize) -> Vec<bool> {
    let rank = TAIL_SKIP.load(Ordering::Relaxed);
    let keep = tail_keep(v, kt, k, rank);
    if rank > 0 {
        let cpu = (0..kt).filter(|&j| v[2 * kt + j] as i32 == -1);
        let (picks, dropped) = cpu.fold((0, 0), |(p, d), j| (p + 1, d + u64::from(!keep[j])));
        TAIL_PICKS.fetch_add(picks, Ordering::Relaxed);
        TAIL_DROPPED.fetch_add(dropped, Ordering::Relaxed);
    }
    keep
}

/// Token `t`'s CPU picks that run, as (expert, weight), and whether it had any CPU pick at all. A token whose CPU
/// picks were all dropped still needs its result written, as zeros: the combine adds it whenever a slot missed.
fn cpu_picks(v: &[u32], kt: usize, k: usize, t: usize, keep: &[bool]) -> (Vec<(usize, f32)>, bool) {
    let cpu = |j: usize| v[2 * kt + j] as i32 == -1;
    let sel = (t * k..(t + 1) * k).filter(|&j| cpu(j) && keep[j]).map(|j| (v[j] as usize, f32::from_bits(v[kt + j]))).collect();
    (sel, (t * k..(t + 1) * k).any(cpu))
}

/// The end-of-run line for `--tail-skip`, when it was on and the CPU had experts to run.
pub fn tail_skip_report() -> Option<String> {
    let (picks, dropped) = (TAIL_PICKS.load(Ordering::Relaxed), TAIL_DROPPED.load(Ordering::Relaxed));
    (picks > 0).then(|| format!("tail skip: {dropped} of {picks} CPU expert picks dropped ({:.1}%)", 100.0 * dropped as f64 / picks as f64))
}

/// Upper bound on configured MoE layers (strictly `< 65535`) matching the 16-bit MoE event ordinal
/// field in [`MoeSync::make_ev_64`].
const MAX_CONFIGURED_LAYERS: usize = 65535;

/// Per layer: ids, weights and slots for up to TMAX tokens of `k` entries (token t at t * k; the three arrays are
/// each NTOK * k long), then TMAX activations of `n` floats at `h` and TMAX results at `y`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mailbox {
    k: usize,
    n: usize,
    h: usize,
    y: usize,
    stride: usize,
}

impl Mailbox {
    pub fn try_new(k: usize, n: usize) -> anyhow::Result<Mailbox> {
        let route_words = 3usize
            .checked_mul(TMAX)
            .and_then(|v| v.checked_mul(k))
            .and_then(|v| IDS.checked_add(v))
            .ok_or_else(|| anyhow::anyhow!("mailbox layout overflow: routing words (k={k})"))?;
        let h = route_words
            .checked_next_multiple_of(16)
            .ok_or_else(|| anyhow::anyhow!("mailbox layout overflow: h alignment (k={k})"))?;
        let act_words = TMAX
            .checked_mul(n)
            .ok_or_else(|| anyhow::anyhow!("mailbox layout overflow: activation words (n={n})"))?;
        let y = h
            .checked_add(act_words)
            .ok_or_else(|| anyhow::anyhow!("mailbox layout overflow: y offset (k={k}, n={n})"))?;
        let end = y
            .checked_add(act_words)
            .ok_or_else(|| anyhow::anyhow!("mailbox layout overflow: total words (k={k}, n={n})"))?;
        let stride = end
            .checked_next_multiple_of(16)
            .ok_or_else(|| anyhow::anyhow!("mailbox layout overflow: stride alignment (k={k}, n={n})"))?;
        stride
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| anyhow::anyhow!("mailbox layout overflow: stride bytes (stride={stride})"))?;
        Ok(Mailbox { k, n, h, y, stride })
    }

    pub fn new(k: usize, n: usize) -> Mailbox {
        Self::try_new(k, n).expect("mailbox layout overflow")
    }

    pub fn k(&self) -> usize { self.k }
    pub fn n(&self) -> usize { self.n }
    pub fn h(&self) -> usize { self.h }
    pub fn y(&self) -> usize { self.y }
    pub fn stride(&self) -> usize { self.stride }

    pub(crate) fn layer_word_offset(&self, il: usize) -> anyhow::Result<usize> {
        il.checked_mul(self.stride)
            .ok_or_else(|| anyhow::anyhow!("mailbox word offset overflow for layer {il} (stride={})", self.stride))
    }

    pub(crate) fn layer_byte_offset(&self, il: usize) -> anyhow::Result<usize> {
        self.layer_word_offset(il)?
            .checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| anyhow::anyhow!("mailbox byte offset overflow for layer {il} (stride={})", self.stride))
    }
}

/// `STRATA_CPU_PREFETCH`, for the thread that asks the drive for a layer's missed experts. `1`: it starts before the
/// worker's pool is built, so with `--pin` it does not inherit the core of an expert thread, and it also runs when the
/// model is taken to fit in RAM (other programs may have pushed it out). `0`: no such thread. Unset or anything else:
/// it starts on a pool thread, and only when the model does not fit. Idea and name: helton-godoy/RustingStrata, commit
/// 3f899655.
fn reader_asked(v: Option<&str>) -> Option<bool> { match v { Some("1") => Some(true), Some("0") => Some(false), _ => None } }

/// What a worker computes, on its thread: the weighted sum of a layer's missed experts. `new` runs Qwen's experts
/// (`cpu_moe`), `with` those of a model `cpu_moe` does not know (Gemma 4).
pub trait HostExperts {
    /// (address, bytes) of the matrices of `experts` of layer `il`, in the order they are read: read ahead when the
    /// model does not fit in RAM.
    fn ranges(&self, il: usize, experts: &[usize]) -> Vec<(usize, usize)>;
    /// Sum over `sel` (expert, routed weight) of weight times the expert's output on `h`.
    fn one(&mut self, il: usize, h: &[f32], sel: &[(usize, f32)]) -> &[f32];
    /// `one` for each token of a request at once (flat, a row of `n` each), reading each expert's weights once for
    /// all of them; None: the worker runs `one` per token.
    fn many(&mut self, _il: usize, _hs: &[Vec<f32>], _sels: &[Vec<(usize, f32)>]) -> Option<&[f32]> { None }
    /// The experts of the next call whose weights are still being read, to be computed last. The result must
    /// have the same bits.
    fn late(&mut self, _experts: &[usize]) {}
}

/// Qwen's experts through `cpu_moe`. `'static`: the worker is joined before the model drops (see `CpuWorker::new`).
struct ModelExperts {
    m: &'static Model<'static>,
    fused: Vec<bool>,
    one: crate::cpu_moe::DecodeExpertScratch,
    multi: crate::cpu_moe::MultiExpertScratch,
    owned: Vec<f32>,
}

impl HostExperts for ModelExperts {
    fn ranges(&self, il: usize, experts: &[usize]) -> Vec<(usize, usize)> {
        let m = self.m;
        // Gate and up first: they are read first.
        ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter()
            .filter_map(|s| m.w.layer(il, s).ok())
            .flat_map(|t| experts.iter().map(move |&e| { let d = t.expert(e, m.cfg.n_expert).data; (d.as_ptr() as usize, d.len()) }).collect::<Vec<_>>())
            .collect()
    }

    fn late(&mut self, experts: &[usize]) {
        experts.clone_into(&mut self.one.late);
        experts.clone_into(&mut self.multi.late);
    }

    fn one(&mut self, il: usize, h: &[f32], sel: &[(usize, f32)]) -> &[f32] {
        if self.fused[il] { return self.one.run(self.m, il, h, sel); }
        self.owned = crate::cpu_moe::experts(self.m, il, h, sel);
        &self.owned
    }

    fn many(&mut self, il: usize, hs: &[Vec<f32>], sels: &[Vec<(usize, f32)>]) -> Option<&[f32]> {
        let ModelExperts { m, fused, multi, owned, .. } = self;
        if fused[il] && let Some(ys) = multi.run(m, il, hs, sels) { return Some(ys); }
        owned.clear();
        for y in crate::cpu_moe::experts_multi(m, il, hs, sels) { owned.extend(y); }
        Some(owned)
    }
}

pub struct CpuWorker {
    _mem: Buf,
    host: usize,
    /// Device address of the mailboxes (layer `il` at `dev + 4 * il * layout.stride()`).
    dev: u64,
    layout: Mailbox,
    seq: u32,
    timeout: Duration,
    ev_gen: u64,
    layers: Vec<usize>,
    tx: Option<mpsc::Sender<(u32, u64, Vec<usize>)>>,
    moe_sync: Option<Arc<dyn MoeSync>>,
    latest_gen: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
    busy_ns: Arc<AtomicU64>,
    route_seq: Arc<Vec<AtomicU32>>,
    // Explicit handoff consumes one layer before dispatching the next. After an error
    // the worker may still be using the mailbox, so refuse reuse until completion.
    route_pending: AtomicBool,
    route_signal: Arc<Mutex<Option<HostSignal>>>,
    wait_error: Arc<Mutex<Option<anyhow::Error>>>,
    thread: Option<JoinHandle<()>>,
}

fn validate_configured_layers(moe_layers: &[usize], max_layers: usize) -> anyhow::Result<()> {
    anyhow::ensure!(
        moe_layers.len() < MAX_CONFIGURED_LAYERS,
        "CpuWorker: {} configured MoE layers exceeds the 16-bit event ordinal limit (< {MAX_CONFIGURED_LAYERS})",
        moe_layers.len()
    );
    anyhow::ensure!(
        moe_layers.windows(2).all(|w| w[0] < w[1]),
        "CpuWorker: configured MoE layers {moe_layers:?} must be strictly ascending without duplicates"
    );
    for &il in moe_layers {
        anyhow::ensure!(
            il < max_layers,
            "CpuWorker: configured MoE layer {il} is out of bounds (must be < {max_layers})"
        );
    }
    Ok(())
}

fn validate_active_layers(configured: &[usize], active: &[usize]) -> bool {
    active.windows(2).all(|w| w[0] < w[1])
        && active.iter().all(|il| configured.binary_search(il).is_ok())
}

impl CpuWorker {
    /// Mailboxes cover layers up to the largest of `moe_layers`.
    ///
    /// # Safety
    /// The spawned worker thread stores a raw pointer to `*m` and dereferences it until `CpuWorker`
    /// is dropped (which signals stop and joins the thread). Callers must keep `*m` alive and
    /// pinned at a stable memory address for the entire lifetime of the returned `CpuWorker`, and
    /// must drop the `CpuWorker` (never leak it via `mem::forget`) before `*m` is moved or dropped.
    pub(crate) unsafe fn new(m: &Model, gpu: &dyn Backend, moe_layers: Vec<usize>) -> anyhow::Result<CpuWorker> {
        let max_layers = m.cfg.n_layer.checked_add(1)
            .ok_or_else(|| anyhow::anyhow!("CpuWorker: n_layer overflow ({})", m.cfg.n_layer))?;
        let mp = m as *const Model as usize;
        let top = moe_layers.iter().copied().max().unwrap_or(0);
        Self::spawn(gpu, m.cfg.n_expert_used, m.cfg.n_embd, moe_layers, max_layers, m.w.g.moe.pin, Box::new(move || -> Box<dyn HostExperts> {
            let m = unsafe { &*(mp as *const Model<'static>) };
            let fused_enabled = !m.w.g.moe.no_fused;
            let fused = (0..=top).map(|il| fused_enabled && crate::cpu_moe::fused_experts_supported(m, il)).collect();
            Box::new(ModelExperts { m, fused, one: crate::cpu_moe::DecodeExpertScratch::new(), multi: crate::cpu_moe::MultiExpertScratch::new(), owned: Vec::new() })
        }))
    }

    /// `new` for experts computed by what `make` returns (on the worker's thread), `k` a token on rows of `n`.
    pub fn with<E: HostExperts + 'static>(gpu: &dyn Backend, k: usize, n: usize, moe_layers: Vec<usize>, make: impl FnOnce() -> E + Send + 'static)
        -> anyhow::Result<CpuWorker> {
        let max_layers = moe_layers.iter().copied().max().and_then(|il| il.checked_add(1))
            .unwrap_or(0);
        Self::spawn(gpu, k, n, moe_layers, max_layers, false, Box::new(move || Box::new(make()) as Box<dyn HostExperts>))
    }

    // `dyn`, not generic: generic over the experts, this loop decoded Qwen4-35B-A3B on Vulkan (--mtp 0) at 54 instead
    // of 88 tok/s, and through `dyn` it matches the old Qwen-only loop. The cause is not known; A/B that case again
    // after changing the loop.
    fn spawn(gpu: &dyn Backend, k: usize, n: usize, moe_layers: Vec<usize>, max_layers: usize, pin: bool, make: Box<dyn FnOnce() -> Box<dyn HostExperts> + Send>)
        -> anyhow::Result<CpuWorker> {
        validate_configured_layers(&moe_layers, max_layers)?;
        let layout = Mailbox::try_new(k, n)?;
        let n_slots = moe_layers.last().map_or(0, |&il| il + 1);
        let len = layout.stride.checked_mul(n_slots)
            .ok_or_else(|| anyhow::anyhow!("CpuWorker: mailbox word count overflow (stride={}, slots={n_slots})", layout.stride))?;
        let total_bytes = len.checked_mul(std::mem::size_of::<u32>())
            .ok_or_else(|| anyhow::anyhow!("CpuWorker: mailbox byte size overflow (words={len})"))?;
        let (mem, host) = gpu.host_mailbox(len)?;
        anyhow::ensure!(
            mem.len() >= total_bytes,
            "CpuWorker: backend returned {} byte mailbox, need at least {total_bytes}",
            mem.len()
        );
        let (host, dev) = (host as usize, mem.addr());
        anyhow::ensure!(
            host != 0 && host % 16 == 0,
            "CpuWorker: mailbox host pointer {host:#x} must be non-null and 16-byte aligned"
        );
        anyhow::ensure!(
            host.checked_add(total_bytes).is_some(),
            "CpuWorker: mailbox host address range overflow"
        );
        anyhow::ensure!(
            dev.checked_add(total_bytes as u64).is_some(),
            "CpuWorker: mailbox device address range overflow"
        );
        struct DetachOnDrop(Option<Arc<dyn MoeSync>>);
        impl Drop for DetachOnDrop {
            fn drop(&mut self) {
                if let Some(sync) = &self.0 {
                    sync.detach();
                }
            }
        }
        let mut moe_sync_guard = DetachOnDrop(gpu.moe_sync_for(dev, mem.len()));

        let (tx, rx) = mpsc::channel::<(u32, u64, Vec<usize>)>();
        let (stop, busy_ns, latest_gen) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
        let (st, bn, lg) = (stop.clone(), busy_ns.clone(), latest_gen.clone());
        let route_waiter = if gpu.moe_explicit_handoff() {
            Some(gpu.signal_waiter().ok_or_else(|| anyhow::anyhow!("missing route signal waiter"))?)
        } else { None };
        let max_layer = if route_waiter.is_some() { len / layout.stride } else { 0 };
        let route_seq = Arc::new((0..max_layer).map(|_| AtomicU32::new(0)).collect::<Vec<_>>());
        let route_signal = Arc::new(Mutex::new(None));
        let wait_error = Arc::new(Mutex::new(None));
        let (rseq_w, signal_w, error_w) = (route_seq.clone(), route_signal.clone(), wait_error.clone());
        let sync_w = moe_sync_guard.0.clone();
        let lay = layout;
        let layers = moe_layers.clone();
        // STRATA_TEST_WORKER_DELAY=ms: answer some requests (layer and seq picked by a hash) that much later, as a
        // worker reading experts from a cold drive would (tests the combines that give up).
        let delay = std::env::var("STRATA_TEST_WORKER_DELAY").ok().and_then(|v| v.parse::<u64>().ok()).map(Duration::from_millis);
        // The loop runs on a thread of its own pool, so the expert passes start on it at once and it takes part
        // in them instead of sleeping until a woken pool finishes (~12 us less per layer).
        let asked = reader_asked(std::env::var("STRATA_CPU_PREFETCH").ok().as_deref());
        let reader = (asked == Some(true)).then(crate::weights::Prefetch::start);
        let pool = worker_pool("strata-experts", pin)?;
        let thread = std::thread::Builder::new().name("strata-cpu-experts".into()).spawn(move || pool.install(move || {
            let mut ex = make();
            // Missed experts not in the page cache are read from the drive: reading all of a layer's ahead keeps
            // the reads in flight together instead of one page fault at a time per compute thread.
            // Not when the model fits in RAM (the preload keeps it in the page cache): the thread's madvise calls then
            // only take CPU time from the expert threads, a core of the pinned pool (it inherits a pool thread's pin).
            let pre = reader.or_else(|| (asked.is_none() && !crate::weights::fits_ram()).then(crate::weights::Prefetch::start));
            // Compute the experts that are in RAM while the drive reads the others.
            let tiering = std::env::var_os("STRATA_EXPERT_TIERING").is_some_and(|v| v == "1");
            let mut route_words = Vec::new();
            let mut selected = Vec::new();
            let mut hidden_words = vec![0; n.next_multiple_of(4)];
            let mut hidden = vec![0.0; n];
            let mut multi_hs: Vec<Vec<f32>> = Vec::with_capacity(TMAX);
            let mut multi_sels: Vec<Vec<(usize, f32)>> = Vec::with_capacity(TMAX);
            let mut multi_rows: Vec<usize> = Vec::with_capacity(TMAX);
            let w = |i: usize| {
                let byte_off = i.checked_mul(std::mem::size_of::<u32>()).expect("mailbox byte offset overflow");
                host.checked_add(byte_off).expect("mailbox host address overflow")
            };
            // Every forward raises the first MoE layer first: a newer seq there means the GPU started the next token.
            while let Ok((seq, ev_gen, active_layers)) = rx.recv() {
                let first_il = active_layers.first().copied().unwrap_or(0);
                let first = active_layers.first().map_or(0, |&il| lay.layer_word_offset(il).expect("mailbox layer offset overflow"));
                for (ord, &il) in active_layers.iter().enumerate() {
                    let b = lay.layer_word_offset(il).expect("mailbox layer offset overflow");
                    let at = |o: usize| (w(b.checked_add(o).expect("mailbox field offset overflow"))) as *mut u32;
                    let mut ev_val = 0u64;
                    if let Some(sync) = &sync_w {
                        ev_val = sync.make_ev_64(ev_gen, ord as u32);
                        let abort_val = sync.make_ev_64(ev_gen + 1, 0);
                        if !sync.wait_gpu(ev_val, abort_val, &st) {
                            if st.load(Ordering::Relaxed) { return; }
                            break;
                        }
                        fence(Ordering::Acquire);
                        if unsafe { at(REQ).read_volatile() } != seq {
                            sync.signal_gpu(ev_val);
                            continue;
                        }
                    } else if let Some(waiter) = &route_waiter {
                        let req = || rseq_w[il].load(Ordering::Acquire);
                        let skip = || skip_word(seq, 0, rseq_w[first_il].load(Ordering::Acquire), 0);
                        let Some(r) = wait_req_hot(seq, req, skip, &st) else { return };
                        if r != seq { continue; }
                        let signal = signal_w.lock().unwrap().take().expect("published route");
                        if let Err(e) = waiter(signal) {
                            *error_w.lock().unwrap() = Some(e);
                            return;
                        }
                        fence(Ordering::SeqCst);
                    } else {
                        if lg.load(Ordering::Acquire) > ev_gen { break; }
                        // Skip the layer on its skip flag, on a newer seq on it or on the first MoE layer, or when a
                        // newer forward generation was started (recovering even if `first` dropped out of the new
                        // active subset).
                        let req = || unsafe { at(REQ).read_volatile() };
                        let skip = || unsafe {
                            let f = |o: usize| (w(first + o) as *mut u32).read_volatile();
                            skip_word_gen(seq, ev_gen, &lg, at(SKIP).read_volatile(), f(REQ), f(SKIP))
                        };
                        let Some(r) = wait_req_hot(seq, req, skip, &st) else { return };
                        if r != seq {
                            if lg.load(Ordering::Acquire) > ev_gen { break; }
                            continue;
                        }
                        // mfence: loads of write-combining memory (the Vulkan BAR mailbox) are weakly ordered, so an
                        // acquire fence (no instruction on x86) would not keep them after the REQ load.
                        fence(Ordering::SeqCst);
                    }
                    let t0 = Instant::now();
                    let rd = |o: usize| unsafe { at(o).read_volatile() };
                    let nt = (rd(NTOK) as usize).clamp(1, TMAX);
                    let kt = k * nt;
                    // Bulk streaming reads, as in `routing`: plain loads of the Vulkan BAR mailbox are each an
                    // uncached read (~130 us for one activation).
                    route_words.resize((3 * kt).next_multiple_of(4), 0);
                    unsafe { read_wc(at(IDS), &mut route_words) };
                    let v = &route_words;
                    let keep = tail_select(v, kt, k);
                    // Slot -1: the CPU's (-2: the GPU reads it from host memory, the host share; >= 0: in VRAM).
                    if pre.is_some() || tiering {
                        let mut missed: Vec<_> = (0..kt).filter(|&j| v[2 * kt + j] as i32 == -1 && keep[j]).map(|j| v[j] as usize).collect();
                        missed.sort_unstable();
                        missed.dedup();
                        if tiering {
                            let late: Vec<_> = missed.iter().copied()
                                .filter(|&e| !ex.ranges(il, &[e]).into_iter().all(|(p, n)| crate::weights::cached(p, n)))
                                .collect();
                            ex.late(&late);
                            // With the reader thread, all missed experts are asked for, as without tiering. Without it,
                            // only those still on the drive.
                            if pre.is_none() { missed = late; }
                        }
                        let rs = ex.ranges(il, &missed);
                        // A verify of more than two tokens reads many experts: queueing all their reads before the
                        // compute threads fault on them reads a cold drive about twice as fast as racing them (the
                        // calls cost ~1 us per 128 KB when the pages are cached, too much for every decode token).
                        // Not on Windows: there each PrefetchVirtualMemory call stalls the worker even when the pages
                        // are in RAM, and MTP 2/3 decode lost 25-30% with it.
                        match &pre {
                            Some(pre) if nt <= 2 || cfg!(windows) => if !rs.is_empty() { pre.send(rs) },
                            _ if !cfg!(windows) => for (p, n) in rs { crate::weights::will_need(p, n) },
                            _ => {}
                        }
                    }
                    let zero = |t: usize| unsafe { std::ptr::write_bytes(at(lay.y + t * n) as *mut f32, 0, n) };
                    if nt > 1 {
                        // A verify batch: one pass over each missed expert's weights for all of its tokens.
                        multi_sels.clear();
                        multi_rows.clear();
                        let mut active = 0usize;
                        for t in 0..nt {
                            let (sel, any) = cpu_picks(v, kt, k, t, &keep);
                            if sel.is_empty() { if any { zero(t) } continue; }
                            if multi_hs.len() <= active { multi_hs.push(vec![0.0; n]); }
                            unsafe { read_wc(at(lay.h + t * n), &mut hidden_words) };
                            for (dst, &word) in multi_hs[active].iter_mut().zip(&hidden_words) { *dst = f32::from_bits(word); }
                            multi_sels.push(sel);
                            multi_rows.push(t);
                            active += 1;
                        }
                        if active > 0 {
                            if let Some(ys_flat) = ex.many(il, &multi_hs[..active], &multi_sels) {
                                for (i, &t) in multi_rows.iter().enumerate() {
                                    unsafe { std::ptr::copy_nonoverlapping(ys_flat.as_ptr().add(i * n), at(lay.y + t * n) as *mut f32, n) };
                                }
                            } else {
                                for (i, &t) in multi_rows.iter().enumerate() {
                                    let y = ex.one(il, &multi_hs[i], &multi_sels[i]);
                                    unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), at(lay.y + t * n) as *mut f32, n) };
                                }
                            }
                        }
                    } else {
                        selected.clear();
                        selected.extend((0..k).filter(|&j| v[2 * kt + j] as i32 == -1 && keep[j])
                            .map(|j| (v[j] as usize, f32::from_bits(v[kt + j]))));
                        if selected.is_empty() {
                            // Every CPU pick dropped: the combine still adds the result.
                            if (0..k).any(|j| v[2 * kt + j] as i32 == -1) { zero(0) }
                        } else {
                            unsafe { read_wc(at(lay.h), &mut hidden_words) };
                            for (h, &word) in hidden.iter_mut().zip(&hidden_words) { *h = f32::from_bits(word); }
                            let y = ex.one(il, &hidden, &selected);
                            unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), at(lay.y) as *mut f32, n) };
                        }
                    }
                    // SeqCst fences (mfence on x86) also order and flush write-combining stores (Vulkan maps the
                    // mailbox through the BAR): y before DONE, and DONE out now.
                    if let Some(d) = delay { if (seq as usize * 31 + il) % 17 == 0 { std::thread::sleep(d) } }
                    fence(Ordering::SeqCst);
                    unsafe { AtomicU32::from_ptr(at(DONE)) }.store(seq, Ordering::Release);
                    fence(Ordering::SeqCst);
                    if let Some(sync) = &sync_w {
                        sync.signal_gpu(ev_val);
                    }
                    bn.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);

                }
            }
        }))?;
        let timeout = if gpu.moe_explicit_handoff() { wait_timeout() } else { Duration::MAX };
        let moe_sync = moe_sync_guard.0.take();
        Ok(CpuWorker {
            _mem: mem, host, dev, layout, seq: 0, timeout, ev_gen: 0, layers, tx: Some(tx), moe_sync, latest_gen, stop, busy_ns,
            route_seq, route_pending: AtomicBool::new(false), route_signal, wait_error, thread: Some(thread),
        })
    }

    pub(crate) fn check_route_idle(&self) -> anyhow::Result<()> {
        anyhow::ensure!(!self.route_pending.load(Ordering::Relaxed), "previous CPU expert handoff did not complete");
        Ok(())
    }

    /// Publish the Vulkan submission completion token for layer `il` of the current sequence so
    /// `CpuWorker` waits on `vkWaitSemaphores` before reading the host-mapped mailbox payload.
    pub(crate) fn publish_route(&self, il: usize, signal: HostSignal) -> anyhow::Result<()> {
        anyhow::ensure!(self.seq != 0 && il < self.route_seq.len(), "invalid route publication");
        self.route_pending.store(true, Ordering::Relaxed);
        *self.route_signal.lock().unwrap() = Some(signal);
        self.route_seq[il].store(self.seq, Ordering::Release);
        Ok(())
    }

    /// Read-only mailbox geometry allocated for this worker.
    pub fn layout(&self) -> &Mailbox { &self.layout }

    /// Base device address of the worker's mailbox allocation.
    pub fn dev(&self) -> u64 { self.dev }

    /// Device address of layer `il`'s mailbox.
    pub fn mb(&self, il: usize) -> u64 {
        assert!(
            self.layers.binary_search(&il).is_ok(),
            "CpuWorker::mb: layer {il} is not in configured layers {:?}",
            self.layers
        );
        let byte_off = self.layout.layer_byte_offset(il).expect("CpuWorker::mb: mailbox byte offset overflow");
        self.dev.checked_add(byte_off as u64).expect("CpuWorker::mb: device address overflow")
    }

    /// Start a new token across all configured MoE layers: returns the sequence number the GPU must publish with.
    pub fn begin(&mut self) -> u32 {
        let layers = self.layers.clone();
        self.begin_layers(layers)
    }

    /// Start a new token for a specific subset of active (partially resident) MoE layers.
    pub(crate) fn begin_layers(&mut self, active_layers: Vec<usize>) -> u32 {
        assert!(
            validate_active_layers(&self.layers, &active_layers),
            "CpuWorker::begin_layers: active_layers {active_layers:?} must be strictly ascending and a subset of {:?}",
            self.layers
        );
        self.seq = self.seq.wrapping_add(1).max(1);
        self.ev_gen += 1;
        self.latest_gen.store(self.ev_gen, Ordering::Release);
        let _ = self.tx.as_ref().unwrap().send((self.seq, self.ev_gen, active_layers));
        self.seq
    }

    /// Routing of layer `il` from the last finished request, all its tokens: (expert id, routed weight, slot or -1).
    pub fn routing(&self, il: usize) -> Vec<(i32, f32, i32)> {
        assert!(
            self.layers.binary_search(&il).is_ok(),
            "CpuWorker::routing: layer {il} is not in configured layers {:?}",
            self.layers
        );
        let b = self.layout.layer_word_offset(il).expect("CpuWorker::routing: mailbox offset overflow");
        let rd = |o: usize| unsafe { (self.host as *const u32).add(b + o).read_volatile() };
        let k = self.layout.k * (rd(NTOK) as usize).clamp(1, TMAX);
        // One bulk read: on Vulkan the mailbox is BAR memory, where each host read is a slow uncached access.
        let mut v = vec![0u32; (3 * k).next_multiple_of(4)];
        unsafe { read_wc((self.host as *const u32).add(b + IDS), &mut v) };
        (0..k).map(|j| (v[j] as i32, f32::from_bits(v[k + j]), v[2 * k + j] as i32)).collect()
    }

    /// The first layer whose combine gave up waiting (verdict 2) in the last request: the layers before it ran.
    pub fn stalled_layer(&self) -> Option<usize> {
        self.layers.iter().copied().find(|&il| {
            let b = self.layout.layer_word_offset(il).expect("CpuWorker::stalled_layer: mailbox offset overflow");
            unsafe { (self.host as *const u32).add(b + VERDICT).read_volatile() == 2 }
        })
    }

    /// Wait until the worker has answered layer `il` of the current request, then reopen the layer's verdict so its
    /// combine can run again. Fails cleanly if the worker stops or exceeds the bounded wait timeout.
    pub fn wait_done(&self, il: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.layers.binary_search(&il).is_ok(),
            "CpuWorker::wait_done: layer {il} is not in configured layers {:?}",
            self.layers
        );
        wait_done_with_timeout(
            self.host as *mut u32,
            &self.layout,
            il,
            self.seq,
            self.timeout,
            || self.thread.as_ref().is_some_and(|t| t.is_finished()),
        )
    }

    /// Wait for layer `il` of the current request and, if any token had a CPU-missed expert (`slot == -1`),
    /// copy each token's CPU output (`nt * n` floats, zeroed for tokens without misses) into `out`.
    /// Reuses `route_words` and `out` to avoid per-layer heap allocations.
    pub(crate) fn read_missed_y(&self, il: usize, nt: usize, route_words: &mut Vec<u32>, out: &mut Vec<f32>) -> anyhow::Result<bool> {
        anyhow::ensure!((1..=TMAX).contains(&nt) && self.layers.contains(&il), "invalid handoff layer {il} or token count {nt}");
        if let Err(e) = self.wait_done(il) {
            return Err(self.wait_error.lock().unwrap().take().unwrap_or(e));
        }
        self.route_pending.store(false, Ordering::Relaxed);
        Ok(read_missed_y_from_host(self.host as *const u32, &self.layout, il, nt, route_words, out))
    }

    /// Total time the worker spent computing experts.
    pub fn busy(&self) -> Duration { Duration::from_nanos(self.busy_ns.load(Ordering::Relaxed)) }
}

// Bounded-wait failure contract is architecturally inspired by `window_wait.hpp` by `@Niko1221`
// in `https://github.com/simplexai-labs/PolyStrata/commit/bba1a0e9` (fail cleanly rather than
// clearing `VERDICT` or consuming stale data); implemented natively with no PolyStrata source reuse.
fn wait_done_with_timeout(
    host: *mut u32,
    layout: &Mailbox,
    il: usize,
    seq: u32,
    timeout: Duration,
    worker_stopped: impl Fn() -> bool,
) -> anyhow::Result<()> {
    let at = |o: usize| unsafe { host.add(il * layout.stride + o) };
    let t0 = Instant::now();
    while unsafe { AtomicU32::from_ptr(at(DONE)) }.load(Ordering::Acquire) != seq {
        anyhow::ensure!(!worker_stopped(), "the CPU expert worker stopped");
        let elapsed = t0.elapsed();
        anyhow::ensure!(
            elapsed < timeout,
            "CPU expert worker timed out at layer {il} (seq {seq}) after {elapsed:?}"
        );
        if timeout != Duration::MAX && elapsed < Duration::from_micros(500) {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
    unsafe { at(VERDICT).write_volatile(0) };
    fence(Ordering::SeqCst);
    Ok(())
}

fn read_missed_y_from_host(
    host: *const u32,
    layout: &Mailbox,
    il: usize,
    nt: usize,
    route_words: &mut Vec<u32>,
    out: &mut Vec<f32>,
) -> bool {
    let b = il * layout.stride;
    let (k, kt, n) = (layout.k, layout.k * nt, layout.n);
    route_words.resize((3 * kt).next_multiple_of(4), 0);
    unsafe { read_wc(host.add(b + IDS), route_words) };
    if !(0..kt).any(|j| route_words[2 * kt + j] as i32 == -1) {
        return false;
    }
    out.resize(nt * n, 0.0);
    for t in 0..nt {
        let dst = &mut out[t * n..(t + 1) * n];
        if !(t * k..(t + 1) * k).any(|j| route_words[2 * kt + j] as i32 == -1) {
            dst.fill(0.0);
            continue;
        }
        let src = unsafe { host.add(b + layout.y + t * n) };
        if n.is_multiple_of(4) {
            let dst_words = unsafe { std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u32, n) };
            unsafe { read_wc(src, dst_words) };
        } else {
            unsafe { std::ptr::copy_nonoverlapping(src as *const f32, dst.as_mut_ptr(), n) };
        }
    }
    true
}

fn wait_timeout() -> Duration {
    const DEFAULT_MS: u64 = 30_000;
    let ms = std::env::var("STRATA_CPU_WAIT_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_MS);
    Duration::from_millis(ms)
}

/// Wait for the GPU to raise `seq` in a layer's request word: returns the word then, or as soon as it or the skip
/// word holds a newer seq (the GPU moved on without asking); None on `stop`. Spins for 2 ms, then naps 50 us a
/// check, so a request the GPU never sends costs no core (#141).
fn n_cores() -> usize { pin_cores(1).map_or(0, |_| (0..1024).take_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists()).filter(|&c| first_sibling(c) == Some(c)).count()) }

/// The pool of a CPU expert worker: as many threads as the calling thread's (`--threads`). `pin` (`--pin`): one a physical core
/// but the first, which the calling thread, the one that drives the GPU, takes.
pub(crate) fn worker_pool(name: &'static str, pin: bool) -> anyhow::Result<rayon::ThreadPool> {
    let mut threads = rayon::current_num_threads();
    let cores = if pin { pin_cores(threads.min(n_cores().saturating_sub(1)).max(1)) } else { None };
    if let Some(c) = &cores { threads = c.len(); pin_host(); }
    Ok(rayon::ThreadPoolBuilder::new().num_threads(threads)
        .thread_name(move |i| format!("{name}-{i}"))
        .start_handler(move |i| if let Some(c) = cores.as_ref().and_then(|c| c.get(i)) { pin_to(*c) })
        .build()?)
}

fn first_sibling(cpu: usize) -> Option<usize> {
    std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")).ok()?
        .trim().split([',', '-']).next()?.parse().ok()
}

/// One logical CPU on each physical core (the first of its SMT siblings) but the first core: `n` of them, from sysfs.
fn pin_cores(n: usize) -> Option<Vec<usize>> {
    if !cfg!(target_os = "linux") { return None; }
    let cores: Vec<usize> = (0..1024).take_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists())
        .filter(|&c| first_sibling(c) == Some(c)).collect();
    (cores.len() > n).then(|| cores[1..=n].to_vec())
}

fn set_affinity(cpus: &[usize]) {
    #[cfg(target_os = "linux")]
    unsafe {
        unsafe extern "C" { fn sched_setaffinity(pid: i32, size: usize, mask: *const u64) -> i32; }
        let mut set = [0u64; 16];
        for &c in cpus { if c < 1024 { set[c / 64] |= 1 << (c % 64); } }
        sched_setaffinity(0, 128, set.as_ptr());
    }
    #[cfg(not(target_os = "linux"))]
    let _ = cpus;
}

fn pin_to(cpu: usize) { set_affinity(&[cpu]); }

/// The calling thread (it drives the GPU and spins in CUDA's waits) to the first physical core and its siblings.
fn pin_host() {
    let sib = std::fs::read_to_string("/sys/devices/system/cpu/cpu0/topology/thread_siblings_list").unwrap_or_default();
    let cpus: Vec<usize> = sib.trim().split(',').filter_map(|x| x.split('-').next()?.parse().ok()).collect();
    if !cpus.is_empty() { set_affinity(&cpus); }
}

/// The skip word a layer's wait reads for `seq`: a newer seq the GPU raised on the first MoE layer (`first_req`,
/// `first_skip`), else the layer's own (`own`).
fn skip_word(seq: u32, own: u32, first_req: u32, first_skip: u32) -> u32 {
    let newer = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) > 0;
    if newer(first_req) { first_req } else if newer(first_skip) { first_skip } else { own }
}

/// Like [`skip_word`], also aborting immediately when a newer forward generation (`latest_gen > ev_gen`) has been
/// queued — even if the abandoned forward's first active layer is no longer in the next forward's active subset.
fn skip_word_gen(seq: u32, ev_gen: u64, latest_gen: &AtomicU64, own: u32, first_req: u32, first_skip: u32) -> u32 {
    if latest_gen.load(Ordering::Acquire) > ev_gen {
        return seq.wrapping_add(1).max(1);
    }
    skip_word(seq, own, first_req, first_skip)
}

fn wait_req(seq: u32, req: impl Fn() -> u32, skip: impl Fn() -> u32, stop: &AtomicBool) -> Option<u32> {
    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
    let t0 = Instant::now();
    loop {
        let r = req();
        if r == seq || ahead(r) || ahead(skip()) { return Some(r); }
        if stop.load(Ordering::Relaxed) { return None; }
        if t0.elapsed() < Duration::from_millis(2) { std::hint::spin_loop(); } else { std::thread::sleep(Duration::from_micros(50)); }
    }
}

/// `wait_req` on one thread of the current pool while the others spin until it returns (2 ms at most each), so the
/// expert passes that follow start on awake threads instead of waking a sleeping pool on the critical path. On the
/// Qwen3.8-Flash-Next Gyro file (RTX 3060, 6 threads) worker time went from ~10.4 to ~9.1 ms a token. A request
/// already there skips the broadcast: the threads are still awake from the last layer.
fn wait_req_hot(seq: u32, req: impl Fn() -> u32 + Sync, skip: impl Fn() -> u32 + Sync, stop: &AtomicBool) -> Option<u32> {
    let ahead = |v: u32| v != 0 && (v.wrapping_sub(seq) as i32) >= 0;
    let r = req();
    if r == seq || ahead(r) || ahead(skip()) || rayon::current_num_threads() < 2 { return wait_req(seq, req, skip, stop); }
    let (done, out) = (AtomicBool::new(false), std::sync::Mutex::new(None));
    rayon::broadcast(|ctx| {
        if ctx.index() == 0 {
            *out.lock().unwrap() = wait_req(seq, &req, &skip, stop);
            done.store(true, Ordering::Release);
        } else {
            let t0 = Instant::now();
            while !done.load(Ordering::Acquire) && t0.elapsed() < Duration::from_millis(2) { std::hint::spin_loop(); }
        }
    });
    out.into_inner().unwrap()
}

/// Copies `out.len()` (a multiple of 4) words from 16-byte aligned `p`. On write-combining memory (the Vulkan BAR
/// mailbox) streaming loads fetch a whole 64-byte line per read instead of one uncached read per load.
pub(crate) unsafe fn read_wc(p: *const u32, out: &mut [u32]) {
    #[cfg(target_feature = "sse4.1")]
    for (i, c) in out.chunks_exact_mut(4).enumerate() {
        use std::arch::x86_64::*;
        unsafe { _mm_storeu_si128(c.as_mut_ptr() as *mut __m128i, _mm_stream_load_si128(p.add(4 * i) as *const __m128i)) };
    }
    #[cfg(not(target_feature = "sse4.1"))]
    unsafe { std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len()) };
}

impl Drop for CpuWorker {
    fn drop(&mut self) {
        self.latest_gen.fetch_add(1, Ordering::Release);
        self.stop.store(true, Ordering::Relaxed);
        if let Some(sync) = &self.moe_sync {
            sync.detach();
        }
        self.tx = None;
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicUsize};

    #[test]
    fn the_reader_thread_is_as_before_unless_asked() {
        assert_eq!([None, Some("1"), Some("0"), Some("x")].map(reader_asked), [None, Some(true), Some(false), None]);
    }

    /// A request that never comes (#141): after 2 ms of spinning the wait naps, so it checks the word a few
    /// thousand times a second instead of millions.
    #[test]
    fn a_wait_for_a_request_that_never_comes_naps() {
        let (stop, checks) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let (st, ch) = (stop.clone(), checks.clone());
        let t = std::thread::spawn(move || wait_req(5, || { ch.fetch_add(1, Ordering::Relaxed); 4 }, || 0, &st));
        std::thread::sleep(Duration::from_millis(30));
        let a = checks.load(Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(100));
        let b = checks.load(Ordering::Relaxed);
        stop.store(true, Ordering::Relaxed);
        assert_eq!(t.join().unwrap(), None, "stop ends the wait");
        assert!(b - a < 10_000, "{} checks in 100 ms: still spinning", b - a);
    }

    /// The hot wait sees a request that comes while the pool spins, one that comes after the spin, and a skip.
    #[test]
    fn a_hot_wait_sees_its_request() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let stop = AtomicBool::new(false);
        pool.install(|| {
            assert_eq!(wait_req_hot(5, || 5, || 0, &stop), Some(5));
            assert_eq!(wait_req_hot(5, || 4, || 5, &stop), Some(4), "the layer was skipped");
            for ms in [1, 10] {
                let req = AtomicU32::new(4);
                std::thread::scope(|s| {
                    s.spawn(|| { std::thread::sleep(Duration::from_millis(ms)); req.store(5, Ordering::Relaxed); });
                    assert_eq!(wait_req_hot(5, || req.load(Ordering::Relaxed), || 0, &stop), Some(5), "request after {ms} ms");
                });
            }
        });
    }

    #[test]
    fn a_wait_ends_on_its_seq_or_a_newer_one() {
        let stop = AtomicBool::new(false);
        assert_eq!(wait_req(5, || 5, || 0, &stop), Some(5));
        assert_eq!(wait_req(5, || 6, || 0, &stop), Some(6), "the GPU moved on");
        assert_eq!(wait_req(5, || 4, || 5, &stop), Some(4), "the layer was skipped");
        let req = AtomicU32::new(4);
        std::thread::scope(|s| {
            s.spawn(|| { std::thread::sleep(Duration::from_millis(10)); req.store(5, Ordering::Relaxed); });
            assert_eq!(wait_req(5, || req.load(Ordering::Relaxed), || 0, &stop), Some(5), "a request after the spin is still seen");
        });
    }

    /// A forward that failed after `begin` raised none of its layers: the next token's seq on the first MoE layer
    /// ends the wait for the old one, so the worker gets to the layer the GPU waits on.
    #[test]
    fn a_newer_seq_on_the_first_layer_ends_the_old_token() {
        let stop = AtomicBool::new(false);
        assert_eq!(skip_word(7, 3, 8, 0), 8);
        assert_eq!(skip_word(7, 3, 0, 8), 8);
        assert_eq!(skip_word(7, 3, 7, 0), 3, "seq 7 on the first layer is this token's own");
        assert_eq!(skip_word(7, 3, 0, 7), 3);
        assert_eq!(skip_word(u32::MAX, 0, 1, 0), 1, "seq 1 follows u32::MAX");
        assert_eq!(wait_req(7, || 6, || skip_word(7, 0, 8, 0), &stop), Some(6), "the layer is left");
    }

    /// Mailbox words for a request's (expert, weight, slot) picks.
    fn words(picks: &[(u32, f32, i32)]) -> Vec<u32> {
        let kt = picks.len();
        let mut v = vec![0u32; 3 * kt];
        for (j, &(e, w, s)) in picks.iter().enumerate() { (v[j], v[kt + j], v[2 * kt + j]) = (e, w.to_bits(), s as u32); }
        v
    }

    #[test]
    fn tail_keep_drops_low_ranked_cpu_picks_only() {
        // One token of 4 picks, out of weight order: ranks 2, 0, 3, 1; expert 11 is in VRAM.
        let v = words(&[(10, 0.2, -1), (11, 0.4, 3), (12, 0.1, -1), (13, 0.3, -1)]);
        assert_eq!(tail_keep(&v, 4, 4, 0), [true; 4]);
        assert_eq!(tail_keep(&v, 4, 4, 2), [false, true, false, true]);
        assert_eq!(tail_keep(&v, 4, 4, 1), [false, true, false, false]);
        assert_eq!(tail_keep(&v, 4, 4, 4), [true; 4]);
    }

    #[test]
    fn tail_keep_runs_an_expert_any_token_of_a_window_ranks_high() {
        // Expert 7 is rank 2 in token 0 and rank 0 in token 1; expert 8 is rank 2 in token 1 only.
        let v = words(&[(5, 0.5, 0), (6, 0.3, -1), (7, 0.2, -1), (7, 0.6, -1), (9, 0.3, 2), (8, 0.1, -1)]);
        assert_eq!(tail_keep(&v, 6, 3, 2), [true, true, true, true, true, false]);
    }

    #[test]
    fn tail_keep_breaks_weight_ties_by_position() {
        let v = words(&[(1, 0.25, -1), (2, 0.25, -1), (3, 0.25, -1), (4, 0.25, -1)]);
        assert_eq!(tail_keep(&v, 4, 4, 2), [true, true, false, false]);
    }

    #[test]
    fn a_token_whose_cpu_picks_were_all_dropped_is_still_answered() {
        // Token 0: its one CPU pick is dropped; token 1: GPU picks only; token 2: its CPU pick runs.
        let v = words(&[(1, 0.9, 0), (2, 0.1, -1), (3, 0.6, 1), (4, 0.4, 2), (5, 0.7, -1), (6, 0.3, 4)]);
        let keep = tail_keep(&v, 6, 2, 1);
        assert_eq!(cpu_picks(&v, 6, 2, 0, &keep), (vec![], true));
        assert_eq!(cpu_picks(&v, 6, 2, 1, &keep), (vec![], false));
        assert_eq!(cpu_picks(&v, 6, 2, 2, &keep), (vec![(5, 0.7)], true));
    }

    #[test]
    fn stopped_worker_preserves_verdict_and_ignores_old_completion() {
        let layout = Mailbox::new(2, 4);
        let mut buf = vec![0u32; layout.stride];
        buf[DONE] = 41;
        buf[VERDICT] = 2;
        let err = wait_done_with_timeout(buf.as_mut_ptr(), &layout, 0, 42, Duration::ZERO, || true).unwrap_err();
        assert!(err.to_string().contains("worker stopped"));
        assert_eq!(buf[VERDICT], 2);
    }

    #[test]
    fn bounded_wait_done_times_out_cleanly() {
        let layout = Mailbox::new(2, 4);
        let mut buf = vec![0u32; layout.stride * 2];
        buf[layout.stride + VERDICT] = 2;
        let err = wait_done_with_timeout(
            buf.as_mut_ptr(),
            &layout,
            1,
            42,
            Duration::from_millis(5),
            || false,
        )
        .unwrap_err();
        assert!(err.to_string().contains("timed out at layer 1 (seq 42)"), "unexpected error: {err:#}");
        // Verdict must not be cleared when the wait failed.
        assert_eq!(buf[layout.stride + VERDICT], 2);

        // Once DONE matches seq, wait_done succeeds and resets VERDICT to 0.
        buf[layout.stride + DONE] = 42;
        wait_done_with_timeout(
            buf.as_mut_ptr(),
            &layout,
            1,
            42,
            Duration::from_millis(50),
            || false,
        )
        .unwrap();
        assert_eq!(buf[layout.stride + VERDICT], 0);
    }

    #[test]
    fn read_missed_y_reuses_buffers_and_zeroes_non_missed_tokens() {
        #[repr(align(16))]
        struct Aligned([u32; 512]);
        let layout = Mailbox::new(2, 4);
        assert!(layout.stride <= 512);
        let mut mem = Aligned([0u32; 512]);

        // 2 tokens, k = 2 (kt = 4): token 0 has all hits (slots 1, 2), token 1 has a CPU miss (slot -1).
        let w = words(&[(10, 0.5, 1), (11, 0.5, 2), (12, 0.6, -1), (13, 0.4, 3)]);
        mem.0[IDS..IDS + w.len()].copy_from_slice(&w);
        for i in 0..4 {
            mem.0[layout.y + i] = 999.0f32.to_bits(); // stale data for non-missed token 0 must be zeroed
            mem.0[layout.y + 4 + i] = ((i + 1) as f32).to_bits();
        }

        let mut route_words = Vec::new();
        let mut out = Vec::new();
        assert!(read_missed_y_from_host(mem.0.as_ptr(), &layout, 0, 2, &mut route_words, &mut out));
        assert_eq!(out, vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0]);

        let cap_route = route_words.capacity();
        let cap_out = out.capacity();
        let ptr_route = route_words.as_ptr();
        let ptr_out = out.as_ptr();

        // Second call with no misses returns false without reallocating either scratch buffer.
        let hits = words(&[(10, 0.5, 1), (11, 0.5, 2), (12, 0.6, 0), (13, 0.4, 3)]);
        mem.0[IDS..IDS + hits.len()].copy_from_slice(&hits);
        assert!(!read_missed_y_from_host(mem.0.as_ptr(), &layout, 0, 2, &mut route_words, &mut out));
        assert_eq!(route_words.capacity(), cap_route);
        assert_eq!(out.capacity(), cap_out);
        assert_eq!(route_words.as_ptr(), ptr_route);
        assert_eq!(out.as_ptr(), ptr_out);
    }

    #[test]
    fn validate_active_layers_enforces_strict_ascending_subset() {
        let cfg = [1, 3, 5, 9];
        assert!(validate_active_layers(&cfg, &[]));
        assert!(validate_active_layers(&cfg, &[3]));
        assert!(validate_active_layers(&cfg, &[1, 5, 9]));
        assert!(!validate_active_layers(&cfg, &[3, 3]), "duplicates rejected");
        assert!(!validate_active_layers(&cfg, &[5, 1]), "unsorted rejected");
        assert!(!validate_active_layers(&cfg, &[1, 4]), "unconfigured layer rejected");
        assert!(!validate_active_layers(&cfg, &[10]), "out-of-range layer rejected");
    }

    #[test]
    fn abandoned_forward_recovers_when_active_layers_change() {
        // Forward gen=1 waited on layer 1 (which never got raised); forward gen=2 only activates layer 3.
        // Advancing `latest_gen` wakes `wait_req` immediately even though layer 1's mailbox words stay 0.
        let stop = AtomicBool::new(false);
        let latest_gen = Arc::new(AtomicU64::new(1));
        let lg = latest_gen.clone();
        let res = std::thread::scope(|s| {
            let h = s.spawn(|| {
                wait_req(7, || 0, || skip_word_gen(7, 1, &lg, 0, 0, 0), &stop)
            });
            std::thread::sleep(Duration::from_millis(5));
            latest_gen.store(2, Ordering::Release);
            h.join().unwrap()
        });
        assert_eq!(res, Some(0), "abandoned forward wakes immediately without matching seq");
    }

    #[test]
    fn moe_sync_ev_gen_is_monotonic_across_u32_rollover() {
        struct DummySync;
        impl MoeSync for DummySync {
            fn wait_gpu(&self, _: u64, _: u64, _: &AtomicBool) -> bool { true }
            fn signal_gpu(&self, _: u64) {}
            fn detach(&self) {}
        }
        let sync = DummySync;
        let gen_before = u64::from(u32::MAX);
        let gen_after = gen_before + 1;
        let ev_before = sync.make_ev_64(gen_before, 7);
        let abort_before = sync.make_ev_64(gen_before + 1, 0);
        let ev_after = sync.make_ev_64(gen_after, 0);
        assert!(ev_before < abort_before, "abort_val must exceed all ords of gen_before");
        assert_eq!(abort_before, ev_after, "next gen ord 0 matches previous gen abort_val");
        assert!(ev_after > ev_before, "64-bit event value stays strictly monotonic past u32::MAX");
    }

    #[test]
    fn mailbox_try_new_checks_arithmetic_overflow() {
        let lay = Mailbox::try_new(8, 2048).unwrap();
        assert_eq!((lay.k(), lay.n()), (8, 2048));
        assert!(lay.h() >= IDS + 3 * TMAX * 8 && lay.h() % 16 == 0);
        assert_eq!(lay.y(), lay.h() + TMAX * 2048);
        assert!(lay.stride() >= lay.y() + TMAX * 2048 && lay.stride() % 16 == 0);
        assert!(Mailbox::try_new(usize::MAX, 16).is_err(), "k overflow rejected");
        assert!(Mailbox::try_new(8, usize::MAX).is_err(), "n overflow rejected");
        assert!(Mailbox::try_new(8, usize::MAX / (2 * TMAX)).is_err(), "stride*4 byte overflow rejected");
    }

    #[test]
    fn validate_configured_layers_enforces_bounds_order_and_ordinal_limit() {
        // n_layer = 4 -> max_layers = 5 (covers main 0..4 and MTP layer 4).
        assert!(validate_configured_layers(&[], 5).is_ok());
        assert!(validate_configured_layers(&[0, 2, 4], 5).is_ok());
        assert!(validate_configured_layers(&[4], 5).is_ok());
        assert!(validate_configured_layers(&[5], 5).is_err(), "layer == n_layer + 1 rejected");
        assert!(validate_configured_layers(&[2, 2], 5).is_err(), "duplicate layer rejected");
        assert!(validate_configured_layers(&[3, 1], 5).is_err(), "unsorted layers rejected");
        let too_many: Vec<usize> = (0..MAX_CONFIGURED_LAYERS).collect();
        assert!(validate_configured_layers(&too_many, MAX_CONFIGURED_LAYERS + 1).is_err(), "65535 layers rejected");
        assert!(validate_configured_layers(&too_many[..MAX_CONFIGURED_LAYERS - 1], MAX_CONFIGURED_LAYERS + 1).is_ok());
    }
}
