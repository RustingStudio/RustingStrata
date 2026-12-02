//! CPU side of the expert split, without per-layer stream syncs. For each MoE layer the GPU writes routing ids,
//! weights, cache slots and (when some expert missed) the normed activation into host-mapped pinned memory, then
//! raises the layer's request flag (on CUDA a layer with no miss raises only its skip flag). This worker spins on the
//! flag, computes the missed experts with `cpu_moe`, writes their weighted sum back and raises the done flag, which the
//! GPU combine kernel waits on only if the layer missed.

use crate::model::Model;
use crate::backend::{Backend, Buf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::sync::{Arc, mpsc};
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

/// Per layer: ids, weights and slots for up to TMAX tokens of `k` entries (token t at t * k; the three arrays are
/// each NTOK * k long), then TMAX activations of `n` floats at `h` and TMAX results at `y`.
pub struct Mailbox { pub k: usize, pub n: usize, pub h: usize, pub y: usize, pub stride: usize }

impl Mailbox {
    pub fn new(k: usize, n: usize) -> Mailbox {
        let h = (IDS + 3 * TMAX * k).next_multiple_of(16);
        Mailbox { k, n, h, y: h + TMAX * n, stride: (h + 2 * TMAX * n).next_multiple_of(16) }
    }
}

pub struct CpuWorker {
    _mem: Buf,
    host: usize,
    /// Device address of the mailboxes (layer `il` at `dev + 4 * il * layout.stride`).
    pub dev: u64,
    pub layout: Mailbox,
    seq: u32,
    layers: Vec<usize>,
    tx: Option<mpsc::Sender<u32>>,
    stop: Arc<AtomicBool>,
    busy_ns: Arc<AtomicU64>,
    thread: Option<JoinHandle<()>>,
}

impl CpuWorker {
    /// Mailboxes cover layers up to the largest of `moe_layers`. Safety: `m` must outlive the worker (it is joined on drop).
    pub fn new(m: &Model, gpu: &dyn Backend, moe_layers: Vec<usize>) -> anyhow::Result<CpuWorker> {
        let c = &m.cfg;
        let layout = Mailbox::new(c.n_expert_used, c.n_embd);
        let len = layout.stride * moe_layers.iter().max().map_or(0, |&il| il + 1);
        let (mem, host) = gpu.host_mailbox(len)?;
        let (host, dev) = (host as usize, mem.addr());

        let (tx, rx) = mpsc::channel::<u32>();
        let (stop, busy_ns) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicU64::new(0)));
        let (st, bn) = (stop.clone(), busy_ns.clone());
        let mp = m as *const Model as usize;
        let lay = Mailbox::new(c.n_expert_used, c.n_embd);
        let layers = moe_layers.clone();
        // STRATA_TEST_WORKER_DELAY=ms: answer some requests (layer and seq picked by a hash) that much later, as a
        // worker reading experts from a cold drive would (tests the combines that give up).
        let delay = std::env::var("STRATA_TEST_WORKER_DELAY").ok().and_then(|v| v.parse::<u64>().ok()).map(Duration::from_millis);
        // The loop runs on a thread of its own pool, so the expert passes start on it at once and it takes part
        // in them instead of sleeping until a woken pool finishes (~12 us less per layer).
        // STRATA_PIN=1: one pool thread a physical core but the first, which the thread driving the GPU takes.
        let mut threads = rayon::current_num_threads();
        let cores = if std::env::var("STRATA_PIN").ok().as_deref() == Some("1") { pin_cores(threads.min(n_cores().saturating_sub(1)).max(1)) } else { None };
        if let Some(c) = &cores { threads = c.len(); pin_host(); }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads)
            .thread_name(|i| format!("strata-experts-{i}"))
            .start_handler(move |i| if let Some(c) = cores.as_ref().and_then(|c| c.get(i)) { pin_to(*c) })
            .build()?;
        let thread = std::thread::Builder::new().name("strata-cpu-experts".into()).spawn(move || pool.install(move || {
            let m = unsafe { &*(mp as *const Model) };
            // Missed experts not in the page cache are read from the drive: reading all of a layer's ahead keeps
            // the reads in flight together instead of one page fault at a time per compute thread.
            // Not when the model fits in RAM (the preload keeps it in the page cache): the thread's madvise calls then
            // only take CPU time from the expert threads, a core of the pinned pool (it inherits a pool thread's pin).
            let pre = (!crate::weights::fits_ram()).then(crate::weights::Prefetch::start);
            let fixed_on = std::env::var("STRATA_STATIC").ok().as_deref() == Some("1");
            let fits: Vec<bool> = (0..=moe_layers.iter().copied().max().unwrap_or(0)).map(|il| crate::cpu_moe::static_ok(m, il)).collect();
            let fixed: Vec<bool> = fits.iter().map(|&f| fixed_on && f).collect();
            // One dispatch a layer, no barrier between gate/up and down (`experts_fused`); STRATA_FUSED=0 for two.
            let fused: Vec<bool> = fits.iter().map(|&f| f && std::env::var("STRATA_FUSED").ok().as_deref() != Some("0")).collect();
            let mut decode_scratch = crate::cpu_moe::DecodeExpertScratch::new();
            let mut route_words = Vec::new();
            let mut selected = Vec::new();
            let mut hidden_words = vec![0; m.cfg.n_embd];
            let mut hidden = vec![0.0; m.cfg.n_embd];
            let mut next_pf = NextPrefetch::new(m, &moe_layers);
            let w = |i: usize| host as *mut u32 as usize + 4 * i;
            while let Ok(seq) = rx.recv() {
                for (li, &il) in moe_layers.iter().enumerate() {
                    let b = il * lay.stride;
                    let at = |o: usize| (w(b + o)) as *mut u32;
                    // Skip the layer on its skip flag, or on a newer seq anywhere (the GPU already moved on to the
                    // next token, so it did not wait for this one). Waiting for the old seq would hang.
                    let req = || unsafe { at(REQ).read_volatile() };
                    let skip = || unsafe { at(SKIP).read_volatile() };
                    let Some(r) = wait_req_hot(seq, req, skip, &st) else { return };
                    if r != seq { continue; }
                    // mfence: loads of write-combining memory (the Vulkan BAR mailbox) are weakly ordered, so an
                    // acquire fence (no instruction on x86) would not keep them after the REQ load.
                    fence(Ordering::SeqCst);
                    let t0 = Instant::now();
                    let rd = |o: usize| unsafe { at(o).read_volatile() };
                    let nt = (rd(NTOK) as usize).clamp(1, TMAX);
                    let (k, kt, n) = (lay.k, lay.k * nt, lay.n);
                    // Bulk streaming reads, as in `routing`: plain loads of the Vulkan BAR mailbox are each an
                    // uncached read (~130 us for one activation).
                    route_words.resize((3 * kt).next_multiple_of(4), 0);
                    unsafe { read_wc(at(IDS), &mut route_words) };
                    let v = &route_words;
                    // Slot -1: the CPU's (-2: the GPU reads it from host memory, the host share; >= 0: in VRAM).
                    next_pf.learn(il, &v[..kt], &v[2 * kt..3 * kt]);
                    let mut have_hidden = false;
                    if let Some(pre) = &pre {
                        let missed: Vec<_> = (0..kt).filter(|&j| v[2 * kt + j] as i32 == -1).map(|j| v[j] as usize).collect();
                        // Gate and up first: they are read first.
                        if !missed.is_empty() { pre.send(["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"].iter()
                            .filter_map(|s| m.w.layer(il, s).ok())
                            .flat_map(|t| missed.iter().map(move |&e| { let d = t.expert(e, m.cfg.n_expert).data; (d.as_ptr() as usize, d.len()) }).collect::<Vec<_>>())
                            .collect()); }
                    }
                    if nt > 1 {
                        // A verify batch: one pass over each missed expert's weights for all of its tokens.
                        let (mut hs, mut sels, mut rows) = (Vec::new(), Vec::new(), Vec::new());
                        for t in 0..nt {
                            let sel: Vec<(usize, f32)> = (t * k..(t + 1) * k).filter(|&j| v[2 * kt + j] as i32 == -1)
                                .map(|j| (v[j] as usize, f32::from_bits(v[kt + j]))).collect();
                            if sel.is_empty() { continue; }
                            let mut h = vec![0u32; n];
                            unsafe { read_wc(at(lay.h + t * n), &mut h) };
                            hs.push(h.into_iter().map(f32::from_bits).collect::<Vec<f32>>());
                            sels.push(sel);
                            rows.push(t);
                        }
                        if !hs.is_empty() {
                            let ys = crate::cpu_moe::experts_multi(m, il, &hs, &sels);
                            for (y, &t) in ys.iter().zip(&rows) {
                                unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), at(lay.y + t * n) as *mut f32, n) };
                            }
                        }
                    } else {
                        selected.clear();
                        selected.extend((0..k).filter(|&j| v[2 * kt + j] as i32 == -1)
                            .map(|j| (v[j] as usize, f32::from_bits(v[kt + j]))));
                        if !selected.is_empty() {
                            unsafe { read_wc(at(lay.h), &mut hidden_words) };
                            for (h, &word) in hidden.iter_mut().zip(&hidden_words) { *h = f32::from_bits(word); }
                            let owned;
                            let y = if fused[il] && !fixed[il] {
                                decode_scratch.run(m, il, &hidden, &selected)
                            } else {
                                owned = if fixed[il] { crate::cpu_moe::experts_static(m, il, &hidden, &selected) }
                                    else { crate::cpu_moe::experts(m, il, &hidden, &selected) };
                                &owned
                            };
                            unsafe { std::ptr::copy_nonoverlapping(y.as_ptr(), at(lay.y) as *mut f32, n) };
                            have_hidden = true;
                        }
                    }
                    // SeqCst fences (mfence on x86) also order and flush write-combining stores (Vulkan maps the
                    // mailbox through the BAR): y before DONE, and DONE out now.
                    if let Some(d) = delay { if (seq as usize * 31 + il) % 17 == 0 { std::thread::sleep(d) } }
                    fence(Ordering::SeqCst);
                    unsafe { at(DONE).write_volatile(seq) };
                    fence(Ordering::SeqCst);
                    bn.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    // While the GPU runs the next layer up to its routing, read the experts its router picks for this
                    // layer's input and that are not in VRAM (`NextPrefetch`).
                    if let (true, Some(&nl)) = (have_hidden, moe_layers.get(li + 1)) {
                        if (fixed[nl] || fused[nl]) && next_pf.top > 0 {
                            // The next layer's request (or skip) flag: its words are read by every pool thread.
                            let nb = nl * lay.stride;
                            let (rq, sk) = (w(nb + REQ) as usize, w(nb + SKIP) as usize);
                            let came = move || unsafe { (rq as *const u32).read_volatile() == seq || (sk as *const u32).read_volatile() == seq };
                            next_pf.run(m, nl, &hidden, &came);
                        }
                    }
                }
            }
        }))?;
        Ok(CpuWorker { _mem: mem, host, dev, layout, seq: 0, layers, tx: Some(tx), stop, busy_ns, thread: Some(thread) })
    }

    /// Start a new token: returns the sequence number the GPU must publish with.
    pub fn begin(&mut self) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        let _ = self.tx.as_ref().unwrap().send(self.seq);
        self.seq
    }

    /// Routing of layer `il` from the last finished request, all its tokens: (expert id, routed weight, slot or -1).
    pub fn routing(&self, il: usize) -> Vec<(i32, f32, i32)> {
        let b = il * self.layout.stride;
        let rd = |o: usize| unsafe { (self.host as *const u32).add(b + o).read_volatile() };
        let k = self.layout.k * (rd(NTOK) as usize).clamp(1, TMAX);
        // One bulk read: on Vulkan the mailbox is BAR memory, where each host read is a slow uncached access.
        let mut v = vec![0u32; (3 * k).next_multiple_of(4)];
        unsafe { read_wc((self.host as *const u32).add(b + IDS), &mut v) };
        (0..k).map(|j| (v[j] as i32, f32::from_bits(v[k + j]), v[2 * k + j] as i32)).collect()
    }

    /// The first layer whose combine gave up waiting (verdict 2) in the last request: the layers before it ran.
    pub fn stalled_layer(&self) -> Option<usize> {
        self.layers.iter().copied().find(|&il| unsafe { (self.host as *const u32).add(il * self.layout.stride + VERDICT).read_volatile() } == 2)
    }

    /// Wait until the worker has answered layer `il` of the current request, then reopen the layer's verdict so its
    /// combine can run again.
    pub fn wait_done(&self, il: usize) -> anyhow::Result<()> {
        let at = |o: usize| unsafe { (self.host as *mut u32).add(il * self.layout.stride + o) };
        while unsafe { at(DONE).read_volatile() } != self.seq {
            anyhow::ensure!(!self.thread.as_ref().is_some_and(|t| t.is_finished()), "the CPU expert worker stopped");
            std::thread::sleep(Duration::from_micros(50));
        }
        unsafe { at(VERDICT).write_volatile(0) };
        fence(Ordering::SeqCst);
        Ok(())
    }

    /// Total time the worker spent computing experts.
    pub fn busy(&self) -> Duration { Duration::from_nanos(self.busy_ns.load(Ordering::Relaxed)) }
}

/// Wait for the GPU to raise `seq` in a layer's request word: returns the word then, or as soon as it or the skip
/// word holds a newer seq (the GPU moved on without asking); None on `stop`. Spins for 2 ms, then naps 50 us a
/// check, so a request the GPU never sends costs no core (#141).
fn n_cores() -> usize { pin_cores(1).map_or(0, |_| (0..1024).take_while(|c| std::path::Path::new(&format!("/sys/devices/system/cpu/cpu{c}")).exists()).filter(|&c| first_sibling(c) == Some(c)).count()) }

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

/// Next-layer read-ahead: after answering layer l, the worker runs layer l + 1's router on layer l's input (the
/// residual changes little from one layer to the next: its top 10 held ~61% of the CPU's experts of layer l + 1 on
/// Qwen3.8-Flash-Next) and has each thread read its share of those not in VRAM (`prefetch_experts`), while the GPU
/// runs layer l + 1 up to its routing. Which experts are in VRAM is learned from the slots of the requests.
/// `STRATA_NEXT_PREFETCH=N` takes the top N (0 off).
struct NextPrefetch<'a> { top: usize, routers: Vec<Option<crate::weights::Tensor<'a>>>, vram: Vec<Vec<bool>> }

impl<'a> NextPrefetch<'a> {
    fn new(m: &'a Model<'a>, layers: &[usize]) -> NextPrefetch<'a> {
        let top = std::env::var("STRATA_NEXT_PREFETCH").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let nl = layers.iter().copied().max().map_or(0, |l| l + 1);
        let routers = (0..nl).map(|il| m.w.layer(il, "ffn_gate_inp.weight").ok().filter(|t| t.rows == m.cfg.n_expert)).collect();
        NextPrefetch { top, routers, vram: vec![vec![false; m.cfg.n_expert]; nl] }
    }

    fn learn(&mut self, il: usize, ids: &[u32], slots: &[u32]) {
        let Some(v) = self.vram.get_mut(il) else { return };
        for (&e, &s) in ids.iter().zip(slots) { if let Some(x) = v.get_mut(e as usize) { *x = s as i32 >= 0; } }
    }

    fn run(&self, m: &Model, il: usize, h: &[f32], stop: &(dyn Fn() -> bool + Sync)) {
        let Some(Some(r)) = self.routers.get(il) else { return };
        let mut lg = vec![0f32; r.rows];
        if r.ty == crate::quant::GgmlType::BF16 { bf16_matvec(r.data, r.cols, h, &mut lg); } else { crate::cpu_moe::matvec(r, h, &mut lg); }
        let mut ord: Vec<usize> = (0..lg.len()).collect();
        let top = self.top.min(ord.len());
        ord.select_nth_unstable_by(top - 1, |&a, &b| lg[b].total_cmp(&lg[a]));
        let es: Vec<usize> = ord[..top].iter().copied().filter(|&e| !self.vram[il][e]).collect();
        crate::cpu_moe::prefetch_experts(m, il, &es, stop);
    }
}

/// y = W h for a BF16 W of `cols` columns, 16 rows a task, in 16 lanes that the compiler vectorizes (a ranking of
/// router logits: the sum order need not match any other kernel's).
fn bf16_matvec(w: &[u8], cols: usize, h: &[f32], y: &mut [f32]) {
    use rayon::prelude::*;
    y.par_chunks_mut(16).enumerate().for_each(|(c, ys)| {
        for (k, v) in ys.iter_mut().enumerate() {
            let row = &w[(c * 16 + k) * 2 * cols..(c * 16 + k + 1) * 2 * cols];
            let mut acc = [0f32; 16];
            for (wb, hb) in row.chunks_exact(32).zip(h.chunks_exact(16)) {
                for i in 0..16 { acc[i] += f32::from_bits((u16::from_le_bytes([wb[2 * i], wb[2 * i + 1]]) as u32) << 16) * hb[i]; }
            }
            *v = acc.iter().sum();
        }
    });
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
        self.stop.store(true, Ordering::Relaxed);
        self.tx = None;
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicUsize};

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
}
