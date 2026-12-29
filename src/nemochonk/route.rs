//! NemoChonk's decode token with the experts chosen on the card (`STRATA_NEMO_DEVROUTE`), after Basalt's decode path
//! (`src/models/mistral5`: `moe_route`/`decode_send`, `moe_ring.cu`, `experts.cpp`, `session_forward.cpp`) and the
//! mailbox Qwen4 uses for its CPU experts: the router (`ink_route`) and the latent run
//! on the card, a lookup shader fills the picks' slots and weights from the layer's expert table and raises the CPU
//! worker's mailbox on a miss, the card's experts run as one GEMV a side over the table, and the combine waits for
//! the worker's sum only when a pick missed. Missed experts are admitted to the cache between tokens with the policy
//! of Basalt's Mistral5 tier (`Dev::note_device_picks`, `Dev::admit_basalt`: lookup counts of every pick, capped and
//! halved every 256 tokens, two-miss admission, a margin of two lookups over the victim, the victim with the fewest
//! lookups and the oldest lookup among equals); since slots are shared across layers by shape, an admission can evict
//! an expert of another layer, so the tables of every touched layer are patched.
//! Ported from papillon's `later` branch. New here: experts are copied from any memory the device reads in place (the arena on Vulkan,
//! the mapped file registered with `STRATA_MLOCK_EXPERTS=1` on HIP), the token's results come back by a kernel and a flag
//! where the backend has `nemo_copy`, and a step whose worker does not answer reports it (`Finish`) instead of a panic.
use super::{NemoConfig, RELU_CLAMP};
use crate::backend::{Backend, Buf};
use crate::deepseek::mat::{Mat, dev::{Dev, DeferredCopy, TierVictims}};
use crate::quant::GgmlType;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::sync::mpsc;
use anyhow::Context;

/// Mailbox word offsets (shared with `nemo_moe_route.comp`, `nemo_moe_combine.comp` and the worker), as in the
/// Qwen4 worker's `Mailbox`: flags on separate cache lines, then k ids, k weight bits, k slots, then the latent and
/// the CPU sum (each `nl` words).
const REQ: usize = 0;
const NTOK: usize = 1;
const DONE: usize = 16;
const IDS: usize = 32;
/// Most rows one route step carries: a token and its MTP draft.
const MAX_ROWS: usize = super::dev::ROWS;
/// How long the host waits for a step's results before it tells the combines still to run to give up as well.
const GIVE_UP: std::time::Duration = std::time::Duration::from_secs(2);

/// Expert matrices whose copy was queued inside a step, behind the last reader of the slot, and between two steps.
pub(super) static COPIES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[derive(Clone, Copy)]
struct Layout { k: usize, nl: usize, h: usize, y: usize, stride: usize, abort: usize, words: usize }

impl Layout {
    fn new(k: usize, nl: usize, layers: usize) -> Layout {
        // Per layer: up to `MAX_ROWS` rows of k ids, k weight bits and k slots, then the rows' latents and sums.
        let h = (IDS + 3 * k * MAX_ROWS).next_multiple_of(4);
        let y = (h + MAX_ROWS * nl).next_multiple_of(4);
        let stride = (y + MAX_ROWS * nl).next_multiple_of(4);
        Layout { k, nl, h, y, stride, abort: layers * stride, words: layers * stride + 4 }
    }
}

/// An expert matrix on the host (the mapped file or its home in the arena), kept as its address: the model's weights
/// and the arena outlive the route worker (`DevRoute::drop` joins it before they go).
#[derive(Clone, Copy)]
struct HMat { ptr: usize, len: usize, ty: GgmlType, rows: usize, cols: usize, cpu: bool, scale: f32 }

impl HMat {
    fn of(m: &Mat) -> HMat { HMat { ptr: m.data.as_ptr() as usize, len: m.data.len(), ty: m.ty, rows: m.rows, cols: m.cols, cpu: m.cpu, scale: m.scale } }
    /// SAFETY: the matrix lives as long as the model (or the arena) the route was built from, and the worker is joined
    /// in `DevRoute::drop`.
    fn mat<'a>(&self) -> Mat<'a> {
        Mat { data: unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }, ty: self.ty, rows: self.rows, cols: self.cols, cpu: self.cpu, gpu: None, scale: self.scale }
    }
}

/// The device address of the expert matrix on the first GPU, when it is resident there (both its matrices must be, and
/// the scale must be 1: an expert with one matrix in VRAM runs on the CPU, as in the early path).
fn resident(d: &Dev, hm: &HMat) -> Option<u64> {
    if hm.scale != 1.0 { return None; }
    let m = hm.mat();
    d.slot_of(&m.data).map(|x| x.1)
}

fn relu_sqr(x: f32) -> f32 {
    // A non-positive value clamps to zero before the square and never calls tanh; same bits as the full form.
    if x <= 0.0 { return 0.0; }
    let y = (RELU_CLAMP * (x / RELU_CLAMP).tanh()).max(0.0);
    y * y
}

/// SAFETY: `p` points to `n` coherent u32 words (a mailbox region), read once into `out` (padded to a multiple of
/// 4 words); `read_wc` streams 16-byte lines from uncached memory, else plain volatile loads.
unsafe fn read_words(p: usize, n: usize, out: &mut Vec<u32>) {
    out.resize(n.next_multiple_of(4), 0);
    if n > 0 {
        if p % 16 == 0 {
            unsafe { crate::cpu_worker::read_wc(p as *const u32, out) };
        } else {
            for i in 0..n { out[i] = unsafe { (p as *const u32).add(i).read_volatile() }; }
        }
    }
}

/// SAFETY: as `read_words`, into a fresh buffer of `n` words.
unsafe fn rd_words(p: usize, n: usize) -> Vec<u32> {
    let mut v = Vec::new();
    unsafe { read_words(p, n, &mut v) };
    v.truncate(n);
    v
}

/// One token's deferred admissions (Basalt's copy schedule): the copies per victim owner layer, whether each layer's
/// copies were queued (during the next token, behind that layer's compute mark), and the table entries the batch
/// changes (written after the next token, behind the copies' last `mark`).
/// `early`: the copies went out at once (`Backend::stage_now`), the entries they change taken off the tables before the
/// next token, and the host writes the new ones between two tokens once the copies are done.
struct PendingAdmit { copies: Vec<Vec<DeferredCopy>>, issued: Vec<bool>, changed: Vec<(usize, usize)>, mark: Option<usize>, early: bool }

/// Mapped host memory a step's results are copied into by `Backend::nemo_copy`, so that they do not wait behind the
/// expert copies: a flag on a cache line of its own, then the miss counters, the trunk rows and the logits.
struct Reply { buf: Buf, host: usize, rows: usize, logits: usize, n: usize, vocab: usize }

impl Reply {
    const MISS: usize = 16;
    fn new(be: &dyn Backend, miss: usize, n: usize, vocab: usize) -> Option<Reply> {
        be.nemo_copy(0, 0, 0, None).ok()?;
        let rows = (Self::MISS + miss).next_multiple_of(4);
        let logits = (rows + MAX_ROWS * n).next_multiple_of(4);
        let (buf, host) = be.host_mailbox(logits + MAX_ROWS * vocab).ok()?;
        Some(Reply { buf, host: host as usize, rows, logits, n, vocab })
    }
    fn at(&self, word: usize) -> u64 { self.buf.addr() + 4 * word as u64 }
    /// SAFETY: the flag of the step that wrote the words is up, and no later step has begun.
    unsafe fn floats(&self, word: usize, n: usize) -> Vec<f32> { unsafe { std::slice::from_raw_parts((self.host + 4 * word) as *const f32, n) }.to_vec() }
}

/// What a step gives back: the logits asked for and, for an MTP head, the normed trunk row of every token. `Stalled`: the
/// CPU worker did not answer a combine in time, so nothing the step computed counts.
pub(super) enum Finish { Done(Vec<f32>, Vec<Vec<f32>>), Stalled }

pub(super) struct DevRoute {
    /// MoE layer index of each layer (in model order).
    moe: Vec<usize>,
    k: usize,
    ne: usize,
    nl: usize,
    ur: usize,
    /// Per-layer expert tables: `2 * ne` u64 addresses, then `ne` resident flags (i32), 16-byte aligned.
    tabs: Buf,
    tab_layer: usize,
    tab_res: usize,
    /// Layer mailboxes (host-mapped, `MAILBOX_AMD` on AMD) with a global abort word after them.
    mbox: Buf,
    mbox_host: usize,
    layout: Layout,
    /// Mail slot of each route layer (one slot a layer, the draft block first, then the trunk layers in model order).
    slot_of: Vec<usize>,
    /// Route layer of the draft block, kept out of the admission: its experts run on the CPU, so the trunk keeps its
    /// slots (Basalt's tier would give the draft layer a share of its own).
    mtp_m: Option<usize>,
    /// Rows run per route layer in the current step (0: the layer did not run).
    active: Vec<usize>,
    /// Per-token scratch on the card: router logits, ids, weight bits, slots, weights, latent, quantized latent and
    /// scales, the up activation (halves and its E4M3 rows and scales), the down outputs, the miss counters and their
    /// host-mapped mirror.
    logits: Buf,
    ids: Buf,
    wts: Buf,
    slots: Buf,
    wh: Buf,
    lat: Buf,
    qx: Buf,
    qxs: Buf,
    up: Buf,
    upq: Buf,
    upqs: Buf,
    ye: Buf,
    /// The down experts lie by column (`GgmlType::MXFP4Cols`).
    by_col: bool,
    /// Per pick of a step: the row index its latent comes from (`0` k times, then `1` k times), for `quant_f8`'s idx.
    xrow: Buf,
    miss: Buf,
    /// The counters' mirror where there is no `reply` (Vulkan).
    miss_host: Option<Buf>,
    miss_host_ptr: usize,
    /// Where the step's results come back; None on a backend that reads them back (`dtoh`).
    reply: Option<Reply>,
    /// Every expert lies in memory the device copies from in place, and its copies overlap the kernels.
    delayed: bool,
    /// Per MoE layer and expert: the up and the down matrix on the host.
    exps: Vec<Vec<(HMat, HMat)>>,
    /// The stacked tensors' `(address, bytes)` as `Dev::expert_grouped` keys them (the mapped file, not the arena view).
    up_groups: Vec<(usize, usize)>,
    down_groups: Vec<(usize, usize)>,
    /// Host matrix address -> (MoE layer, expert) in `exps`, to name the evicted expert in a changed table entry.
    expert_of: std::collections::HashMap<usize, (usize, usize)>,
    tx: Option<mpsc::Sender<u32>>,
    stop: std::sync::Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    seq: u32,
    synced_gen: u64,
    pending: std::sync::Mutex<Option<PendingAdmit>>,
    busy_ns: std::sync::Arc<AtomicU64>,
    /// Victim index of the tier admission, kept across tokens so its lists reuse their capacity.
    victims: TierVictims,
}

impl DevRoute {
    /// Whether `layers`' experts have the shapes the kernels take (MXFP4, a multiple of 64 columns and 8 rows).
    pub(super) fn can(cfg: &NemoConfig, layers: &[(usize, Mat<'_>, Mat<'_>)]) -> bool {
        let ne = cfg.n_expert;
        let nl = cfg.latent;
        if layers.is_empty() || ne == 0 || ne > 512 || cfg.n_used == 0 || cfg.n_used * MAX_ROWS > MAX_PICKS || nl % 64 != 0 { return false; }
        // One pair of kernels runs every layer, with the first one's shapes.
        let (ur, dt) = (layers[0].1.rows, layers[0].2.ty);
        layers.iter().all(|(_, up, dn)| {
            up.rows == ur &&
            up.ty == GgmlType::MXFP4 && dn.ty == dt && matches!(dt, GgmlType::MXFP4 | GgmlType::MXFP4Cols) && up.cols == nl && dn.rows / ne == nl
                && up.rows / ne == dn.cols && up.rows % ne == 0 && dn.rows % ne == 0
                && (up.rows / ne) % 64 == 0 && up.scale == 1.0 && dn.scale == 1.0
        })
    }

    /// Build the tables and buffers on the card and start the CPU worker; None when an allocation or the mailbox
    /// fails. SAFETY: the expert slices of `layers` must outlive the route (the worker reads them).
    pub(super) fn new(cfg: &NemoConfig, layers: &[(usize, Mat<'_>, Mat<'_>)], d: &Dev) -> Option<DevRoute> {
        if !Self::can(cfg, layers) { return None; }
        let p = d.parts.first()?;
        let be = &*p.be;
        let (k, ne, nl) = (cfg.n_used, cfg.n_expert, cfg.latent);
        let ur = layers[0].1.rows / ne;
        let nl_count = layers.len();
        let (mut moe, mut exps, mut up_groups, mut down_groups) = (vec![], vec![], vec![], vec![]);
        for (il, up, dn) in layers {
            moe.push(*il);
            up_groups.push((up.data.as_ptr() as usize, up.data.len()));
            down_groups.push((dn.data.as_ptr() as usize, dn.data.len()));
            let mut v = Vec::with_capacity(ne);
            for e in 0..ne { v.push((HMat::of(&up.expert_host(e, ne)), HMat::of(&dn.expert_host(e, ne)))); }
            exps.push(v);
        }
        let mut expert_of = std::collections::HashMap::with_capacity(nl_count * ne * 2);
        for (m, v) in exps.iter().enumerate() {
            for (e, (up, dn)) in v.iter().enumerate() {
                expert_of.insert(up.ptr, (m, e)); expert_of.insert(dn.ptr, (m, e));
            }
        }
        // Mail slots: the draft block (last route layer, at `cfg.n_layer`) first, then the trunk layers in model
        // order; the worker answers slots in increasing order, which is the order the card raises them.
        let mtp_m = layers.iter().position(|(il, ..)| *il == cfg.n_layer);
        let mut order: Vec<usize> = mtp_m.into_iter().collect();
        order.extend((0..nl_count).filter(|&m| Some(m) != mtp_m));
        let mut slot_of = vec![0usize; nl_count];
        for (o, &m) in order.iter().enumerate() { slot_of[m] = o; }
        let layout = Layout::new(k, nl, nl_count);
        let alloc = |n: usize| be.alloc(n.max(4)).ok();
        let tab_res = (8 * 2 * ne).next_multiple_of(16);
        let tab_layer = tab_res + (4 * ne).next_multiple_of(16);
        let tabs = alloc(tab_layer * nl_count)?;
        let logits = alloc(4 * ne * MAX_ROWS)?;
        let ids = alloc(4 * k * MAX_ROWS)?;
        let wts = alloc(4 * k * MAX_ROWS)?;
        let slots = alloc(4 * k * MAX_ROWS)?;
        let wh = alloc(4 * k * MAX_ROWS)?;
        let lat = alloc(4 * nl * MAX_ROWS)?;
        let qx = alloc(2 * nl * k * MAX_ROWS)?;
        let qxs = alloc(16 * k * MAX_ROWS)?;
        let up = alloc(2 * ur * k * MAX_ROWS)?;
        let upq = alloc(2 * ur * k * MAX_ROWS)?;
        let upqs = alloc(16 * k * MAX_ROWS)?;
        let ye = alloc(4 * nl * k * MAX_ROWS)?;
        let xrow = alloc(4 * k * MAX_ROWS)?;
        let xrow_v: Vec<u32> = (0..MAX_ROWS).flat_map(|r| (0..k).map(move |_| r as u32)).collect();
        let xrow_b = unsafe { std::slice::from_raw_parts(xrow_v.as_ptr() as *const u8, xrow_v.len() * 4) };
        be.htod(xrow_b, &xrow, 0).ok()?;
        let miss = alloc(4 * ne * nl_count)?;
        let reply = Reply::new(be, ne * nl_count, cfg.n_embd, cfg.n_vocab);
        let (miss_host, miss_host_ptr) = match &reply {
            Some(r) => (None, r.host + 4 * Reply::MISS),
            None => { let (b, p) = be.alloc_host_mapped(4 * ne * nl_count).ok().flatten()?; (Some(b), p as usize) }
        };
        let delayed = be.beside_overlaps() && exps.iter().flatten().all(|(up, dn)| d.homed(up.mat().data) && d.homed(dn.mat().data));
        let (mbox, mbox_host) = be.host_mailbox(layout.words).ok()?;
        let (tx, rx) = mpsc::channel::<u32>();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let busy_ns = std::sync::Arc::new(AtomicU64::new(0));
        let ex: Vec<Vec<(HMat, HMat)>> = order.iter().map(|&m| exps[m].clone()).collect();
        let (lay, host_ptr) = (layout, mbox_host as usize);
        let (st, bn) = (stop.clone(), busy_ns.clone());
        // The worker runs in a pool of its own, one thread a physical core (the memory-bound expert work gains
        // nothing from SMT siblings), so the single dispatch of `cpu_picks_layer` starts on it at once and it takes
        // part in it (as the Qwen4 `cpu_worker` does). One physical core stays free for the host thread that drives the
        // card; on a machine whose cores cannot be told apart the pool keeps `n_cores()` unpinned threads.
        let n = crate::cpu_worker::n_cores().max(1);
        let cores = crate::cpu_worker::pin_cores(n.saturating_sub(1).max(1));
        let threads = cores.as_ref().map_or(n, |c| c.len());
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads)
            .thread_name(|i| format!("strata-nemochonk-experts-{i}"))
            .start_handler(move |i| if let Some(c) = cores.as_ref().and_then(|c| c.get(i)) { crate::cpu_worker::pin_to(*c) })
            .build().ok()?;
        let thread = std::thread::Builder::new().name("strata-nemochonk-experts".into()).spawn(move || pool.install(move || {
            let abort = (host_ptr + 4 * lay.abort) as *mut u32;
            let run = std::panic::AssertUnwindSafe(|| worker_loop(&ex, lay, host_ptr, rx, &st, &bn));
            if std::panic::catch_unwind(run).is_err() {
                // SAFETY: `mbox` lives in the model that owns the route, whose drop joins this thread.
                unsafe { abort.write_volatile(1) };
                fence(Ordering::SeqCst);
            }
        })).ok()?;
        let mut r = DevRoute { moe, k, ne, nl, ur, tabs, tab_layer, tab_res, mbox, mbox_host: host_ptr, layout, slot_of, mtp_m, active: vec![0; nl_count], 
            logits, ids, wts, slots, wh, lat, qx, qxs, up, upq, upqs, ye, by_col: layers[0].2.ty == GgmlType::MXFP4Cols, xrow, miss, miss_host, miss_host_ptr, reply, delayed,
            exps, up_groups, down_groups, expert_of, tx: Some(tx), stop, thread: Some(thread), seq: 0, synced_gen: u64::MAX, pending: std::sync::Mutex::new(None), busy_ns, victims: TierVictims::default() };
        // The first tables: every resident expert of every MoE layer at the model's current state.
        for m in 0..r.moe.len() {
            let bytes = r.build_layer_table(d, m);
            be.htod(&bytes, &r.tabs, m * r.tab_layer).ok()?;
        }
        r.synced_gen = d.res_gen;
        Some(r)
    }

    fn addr_tab(&self, m: usize) -> u64 { self.tabs.addr() + (m * self.tab_layer) as u64 }
    fn addr_res(&self, m: usize) -> u64 { self.tabs.addr() + (m * self.tab_layer + self.tab_res) as u64 }
    fn slot_index(&self, m: usize) -> usize { self.slot_of[m] }
    fn addr_mb(&self, m: usize) -> u64 { self.mbox.addr() + 4 * (self.slot_index(m) * self.layout.stride) as u64 }
    fn addr_miss(&self, m: usize) -> u64 { self.miss.addr() + 4 * (m * self.ne) as u64 }
    fn addr_abort(&self) -> u64 { self.mbox.addr() + 4 * self.layout.abort as u64 }

    /// The table of layer `m` from the cache's residency. An expert of a pending admission is left out: the cache counts it
    /// as resident, its bytes are still to come (and the one it pushes out goes to the CPU for that token).
    fn build_layer_table(&self, d: &Dev, m: usize) -> Vec<u8> {
        let mut v = vec![0u8; self.tab_layer];
        let pending = self.pending.lock().unwrap();
        for e in 0..self.ne {
            if pending.as_ref().is_some_and(|p| p.changed.binary_search(&(m, e)).is_ok()) { continue; }
            let (up, dn) = self.exps[m][e];
            if let (Some(pu), Some(pd)) = (resident(d, &up), resident(d, &dn)) {
                v[16 * e..16 * e + 8].copy_from_slice(&pu.to_le_bytes());
                v[16 * e + 8..16 * e + 16].copy_from_slice(&pd.to_le_bytes());
                v[self.tab_res + 4 * e..self.tab_res + 4 * e + 4].copy_from_slice(&1i32.to_le_bytes());
            }
        }
        v
    }

    /// Rebuild the tables when the cache's residency changed outside this route (a prompt chunk, its lending and
    /// restore, another path's admission), and queue the copies.
    pub(super) fn sync_tables(&mut self, d: &Dev) -> Option<()> {
        if self.synced_gen == d.res_gen { return Some(()); }
        let be = &*d.parts.first()?.be;
        for m in 0..self.moe.len() {
            let bytes = self.build_layer_table(d, m);
            be.htod(&bytes, &self.tabs, m * self.tab_layer).ok()?;
        }
        self.synced_gen = d.res_gen;
        Some(())
    }

    /// Start a step: a new sequence number for the worker, the miss counters zeroed on the card and the rows of every
    /// layer marked as not run (the caller marks each layer it runs with `set_rows`).
    pub(super) fn begin_step(&mut self, d: &Dev) -> u32 {
        self.seq = self.seq.wrapping_add(1).max(1);
        if let Some(tx) = &self.tx { let _ = tx.send(self.seq); }
        if let Some(p) = d.parts.first() { p.be.memset(&self.miss).expect("nemochonk: zero the miss counters"); }
        self.active.fill(0);
        self.seq
    }

    /// The rows route layer `m` runs in the current step (the admission after the step reads that many mail slots).
    pub(super) fn set_rows(&mut self, m: usize, rows: usize) { self.active[m] = rows; }
    /// End the step without an admission: the next one gets its own number, without which the worker answers no layer again.
    pub(super) fn end_step(&mut self) { self.active.fill(0); }

    /// The router logits and the latent of `rows` rows from the pre-mixer router inputs at `xr`, `xs` floats apart, queued
    /// without a readback.
    pub(super) fn route_gemvs_rows(&self, d: &Dev, gate: &Mat<'_>, lat: &Mat<'_>, xr: u64, xs: usize, rows: usize) -> Option<()> {
        let p = d.parts.first()?;
        let (owned, ts) = d.tensors(p, &[&[*gate, *lat][..]])?;
        for (t, y, ys) in [(&ts[0], &self.logits, self.ne), (&ts[1], &self.lat, self.nl)] {
            if rows == 1 { p.be.gemv(t, xr, y.addr()).ok()?; } else { p.be.gemvn(t, xr, xs, y.addr(), ys, rows).ok()?; }
        }
        drop(owned);
        Some(())
    }

    /// `ink_route` (all rows at once) and the layer's table lookup for `rows` rows: fills `slots` and `wh` and raises
    /// the worker's request in the layer's mail slot when any pick of any row is on the CPU.
    pub(super) fn lookup_rows(&self, d: &Dev, m: usize, rows: usize, bias: u64, scale: f32, seq: u32) -> Option<()> {
        let p = d.parts.first()?;
        let be = &*p.be;
        let (k, ne, nl) = (self.k, self.ne, self.nl);
        be.nemo_moe_route(self.logits.addr(), bias, self.addr_tab(m), self.addr_res(m), self.ids.addr(), self.wts.addr(),
            self.slots.addr(), self.wh.addr(), self.lat.addr(), self.addr_mb(m), self.addr_miss(m),
            k, ne, nl, self.layout.h, self.layout.y, seq, rows, scale).ok()
    }

    /// The `rows` rows' routed experts on the card: the rows' latents quantized per pick (`xrow` selects the row) into
    /// the up GEMV, the activation rows into the down GEMV, the picks' slots read from the layer's table, CPU picks
    /// skipped.
    pub(super) fn experts_rows(&self, d: &Dev, m: usize, rows: usize, lim: f32) -> Option<()> {
        let p = d.parts.first()?;
        let be = &*p.be;
        let (nl, ur, k) = (self.nl, self.ur, self.k);
        let kt = k * rows;
        // The int8 pair where the backend prefers it: its up side leaves the quantized activation rows in `up`.
        let q8 = be.nemo_experts_1_q8_dev(ur, nl, self.addr_tab(m), self.ids.addr(), self.slots.addr(), kt, k, self.lat.addr(), nl, false, self.up.addr(), 0, Some(lim), false).ok()?
            && be.nemo_experts_1_q8_dev(nl, ur, self.addr_tab(m), self.ids.addr(), self.slots.addr(), kt, 1, self.up.addr(), ur, true, self.ye.addr(), 1, None, self.by_col).ok()?;
        if q8 {
            if self.by_col { crate::deepseek::mat::BY_COL[1].fetch_add(1, Ordering::Relaxed); }
            return Some(());
        }
        be.quant_f8(self.lat.addr(), nl, false, self.xrow.addr(), nl, kt, self.qx.addr(), 2 * nl, self.qxs.addr()).ok()?;
        be.nemo_experts_1_f8_dev(ur, nl, self.addr_tab(m), self.ids.addr(), self.slots.addr(), kt,
            self.qx.addr(), self.qxs.addr(), self.up.addr(), 0, true, true, lim).ok()?;
        be.quant_f8(self.up.addr(), ur, true, 0, ur, kt, self.upq.addr(), 2 * ur, self.upqs.addr()).ok()?;
        if self.by_col {
            crate::deepseek::mat::BY_COL[1].fetch_add(1, Ordering::Relaxed);
            return be.nemo_down_cols(nl, ur, self.addr_tab(m), self.ids.addr(), self.slots.addr(), kt, self.upq.addr(), self.upqs.addr(), self.ye.addr()).ok();
        }
        be.nemo_experts_1_f8_dev(nl, ur, self.addr_tab(m), self.ids.addr(), self.slots.addr(), kt,
            self.upq.addr(), self.upqs.addr(), self.ye.addr(), 1, false, true, lim).ok()
    }

    /// The rows' picks' weighted sums into `sums` (`rows` rows of `nl` floats), each waiting for the worker's CPU sum
    /// only when a pick of that row missed.
    pub(super) fn combine_rows(&self, d: &Dev, sums: u64, m: usize, rows: usize, seq: u32) -> Option<()> {
        d.parts.first()?.be.nemo_moe_combine(sums, self.ye.addr(), self.wh.addr(), self.slots.addr(), self.addr_mb(m), self.addr_abort(),
            self.k, self.nl, self.layout.y, seq, rows, 0, 0, 0.0).ok()
    }

    /// The end of a step: the miss counters, the logits of the last `want` tokens at `logits` (rows of the vocabulary) and,
    /// with `rows` > 0, that many trunk rows at `cur` come to the host, which then waits for the step. An error is the
    /// device's.
    pub(super) fn finish(&self, d: &Dev, seq: u32, logits: &Buf, want: usize, vocab: usize, cur: &Buf, rows: usize, n: usize) -> anyhow::Result<Finish> {
        let be = &*d.parts.first().context("no device")?.be;
        crate::deepseek::mat::TRIPS.fetch_add(1, Ordering::Relaxed);
        let (mut y, mut hs) = (vec![], vec![]);
        if let Some(r) = &self.reply {
            anyhow::ensure!(n <= r.n && vocab <= r.vocab && want.max(rows) <= MAX_ROWS, "nemochonk: a reply of {want} x {vocab} and {rows} x {n}");
            be.nemo_copy(self.miss.addr(), r.at(Reply::MISS), self.miss.len() / 4, None)?;
            be.nemo_copy(cur.addr(), r.at(r.rows), rows * n, None)?;
            be.nemo_copy(logits.addr(), r.at(r.logits), want * vocab, Some((r.at(0), seq)))?;
            self.wait_flag(r, seq);
            // The flag is the fast way to know. A device error, or a flag that never came, shows here.
            be.settle()?;
            anyhow::ensure!(unsafe { (r.host as *const u32).read_volatile() } == seq, "nemochonk: the card finished a token without its results");
            if !be.stalled() {
                fence(Ordering::Acquire);
                // SAFETY: the flag is up, and the next step begins after this one's rows are copied out.
                unsafe { (y, hs) = (r.floats(r.logits, want * vocab), r.floats(r.rows, rows * n)); }
                return Ok(Finish::Done(y, hs.chunks_exact(n).map(|c| c.to_vec()).collect()));
            }
        } else {
            let to = self.miss_host.as_ref().context("no miss counters")?;
            be.dtod(&self.miss, 0, to, 0, self.miss.len())?;
            if rows > 0 { hs = be.get::<f32>(cur, 0, rows * n)?; }
            if want > 0 { y = be.get::<f32>(logits, 0, want * vocab)?; }
            if want + rows == 0 { be.settle()?; }
            if !be.stalled() { return Ok(Finish::Done(y, hs.chunks_exact(n).map(|c| c.to_vec()).collect())); }
        }
        Ok(Finish::Stalled)
    }

    /// `finish` for a step that drafted: the head's guess and its probability from `pick` (`nemo_draft_pick`), or, without it, its
    /// logits at `logits`. None when the worker did not answer in time.
    pub(super) fn finish_draft(&self, d: &Dev, seq: u32, pick: Option<&Buf>, logits: &Buf, vocab: usize) -> anyhow::Result<Option<Vec<f32>>> {
        let be = &*d.parts.first().context("no device")?.be;
        crate::deepseek::mat::TRIPS.fetch_add(1, Ordering::Relaxed);
        // The guess is two words; `nemo_copy` takes any count, the buffer holds four.
        let (from, n) = pick.map_or((logits, vocab), |p| (p, 2));
        if let Some(r) = &self.reply {
            anyhow::ensure!(n <= MAX_ROWS * r.vocab, "nemochonk: a reply of {n} words");
            be.nemo_copy(self.miss.addr(), r.at(Reply::MISS), self.miss.len() / 4, None)?;
            be.nemo_copy(from.addr(), r.at(r.logits), n, Some((r.at(0), seq)))?;
            self.wait_flag(r, seq);
            be.settle()?;
            anyhow::ensure!(unsafe { (r.host as *const u32).read_volatile() } == seq, "nemochonk: the card finished a draft without its results");
            if be.stalled() { return Ok(None); }
            fence(Ordering::Acquire);
            // SAFETY: as in `finish`.
            return Ok(Some(unsafe { r.floats(r.logits, n) }));
        }
        be.dtod(&self.miss, 0, self.miss_host.as_ref().context("no miss counters")?, 0, self.miss.len())?;
        let y = be.get::<f32>(from, 0, n)?;
        Ok((!be.stalled()).then_some(y))
    }

    /// Spin until the step's flag is up. After `GIVE_UP` the abort word stops the combines that still wait for a worker, a
    /// second later the wait ends and leaves the verdict to `Backend::settle`.
    fn wait_flag(&self, r: &Reply, seq: u32) {
        let (t0, mut n, mut told) = (std::time::Instant::now(), 0u32, false);
        // SAFETY: the mapping lives as long as `reply`, the abort word as long as `mbox`.
        while unsafe { (r.host as *const u32).read_volatile() } != seq {
            std::hint::spin_loop();
            n = n.wrapping_add(1);
            if n % (1 << 12) != 0 { continue; }
            if !told && t0.elapsed() > GIVE_UP { told = true; self.set_abort(1); }
            if t0.elapsed() > GIVE_UP + std::time::Duration::from_secs(1) { return; }
        }
        // A slow step, not a lost worker: the next step's combines may wait again.
        if told && self.thread.as_ref().is_some_and(|t| !t.is_finished()) { self.set_abort(0); }
    }

    /// While the abort word is 1 every combine that waits for the worker gives up.
    fn set_abort(&self, v: u32) {
        // SAFETY: a word of `mbox`, which lives as long as this route.
        unsafe { ((self.mbox_host + 4 * self.layout.abort) as *mut u32).write_volatile(v) };
        fence(Ordering::SeqCst);
    }

    /// For tests: end the CPU worker, as a crash of it would (`abort`: with the abort word its panic handler raises).
    pub(super) fn end_worker(&mut self, abort: bool) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() { let _ = t.join(); }
        if abort { self.set_abort(1); }
    }

    /// Write the device table entries of `changed` from the current residency.
    fn patch_entries(&self, d: &Dev, changed: &[(usize, usize)]) -> Option<()> {
        if changed.is_empty() { return Some(()); }
        let be = &*d.parts.first()?.be;
        let mut changed = changed.to_vec();
        changed.sort_unstable();
        changed.dedup();
        for (mm, e) in changed {
            let (up, dn) = self.exps[mm][e];
            let (pu, pd) = (resident(d, &up), resident(d, &dn));
            let mut ent = [0u8; 16];
            let mut resv = [0u8; 4];
            if let (Some(a), Some(b)) = (pu, pd) {
                ent[..8].copy_from_slice(&a.to_le_bytes());
                ent[8..].copy_from_slice(&b.to_le_bytes());
                resv.copy_from_slice(&1i32.to_le_bytes());
            }
            be.htod(&ent, &self.tabs, mm * self.tab_layer + 16 * e).ok()?;
            be.htod(&resv, &self.tabs, mm * self.tab_layer + self.tab_res + 4 * e).ok()?;
        }
        Some(())
    }

    /// Queue the pending copies whose victim slot belongs to MoE layer `m`, after the layer's reads in this token:
    /// on the queue of `Backend::stage_many`, behind the layer's compute mark. Called
    /// after the layer's GPU experts are queued, before its combine (whose CPU wait must not hold the copies back).
    pub(super) fn issue_pending(&self, d: &Dev, m: usize) {
        let mut guard = self.pending.lock().unwrap();
        let Some(p) = guard.as_mut() else { return };
        if m >= p.copies.len() || p.copies[m].is_empty() || p.issued[m] { return; }
        let be = &*d.parts.first().expect("nemochonk: pending expert copies").be;
        let after = be.main_mark().expect("nemochonk: expert copy mark");
        let list: Vec<(&[u8], u64)> = p.copies[m].iter().map(|c| c.bytes()).collect();
        p.mark = Some(be.stage_many(&list, after).expect("nemochonk: expert copies on the transfer queue"));
        COPIES[0].fetch_add(list.len() as u64, Ordering::Relaxed);
        p.issued[m] = true;
    }

    /// Finish the pending admission of the previous token: queue any copies not yet issued and write the changed table
    /// entries behind all of them. The main queue waits for the copies, the host only with `wait`: for a caller that goes on
    /// to move slots or to read them from another queue.
    pub(super) fn settle_pending(&mut self, d: &mut Dev, wait: bool) -> Option<()> {
        let Some(mut p) = self.pending.lock().unwrap().take() else { return Some(()) };
        let be = &*d.parts.first()?.be;
        if p.early { p.mark = None; }
        let list: Vec<(&[u8], u64)> = p.copies.iter().zip(&p.issued).filter(|(_, issued)| !**issued)
            .flat_map(|(cs, _)| cs.iter().map(|c| c.bytes())).collect();
        COPIES[1].fetch_add(list.len() as u64, Ordering::Relaxed);
        if !list.is_empty() { p.mark = Some(be.stage_many(&list, be.main_mark().ok()?).ok()?); }
        if let Some(m) = p.mark { be.main_waits(m).ok()?; }
        if wait { be.sync().ok()?; }
        // The tables the changed entries go into must be the ones of the residency they were planned on.
        if self.synced_gen == d.res_gen { self.patch_entries(d, &p.changed)?; }
        Some(())
    }

    /// Settle a pending admission before a path that uses the expert cache outside the device route (a prompt chunk,
    /// another decode path, a reset or the model's drop).
    pub(super) fn flush_pending(&mut self, d: &mut Dev) -> Option<()> { self.settle_pending(d, true) }

    /// Between tokens: admit the token's missed experts (free room first, then `Dev::admit_basalt`, Basalt's Mistral5
    /// policy, up to `claims_per_row` copies a window), patching the device table entries of the admitted and the
    /// evicted experts in every layer (slots are shared across layers). Returns (CPU picks, all picks, admitted). The
    /// caller has waited for the token (the miss mirror is readable, the mailbox holds the picks and the queue is
    /// idle).
    pub(super) fn admit_after_token(&mut self, d: &mut Dev) -> (u64, u64, usize) {
        // Copies still under way keep their entries off the tables, and no second batch is planned beside them.
        let busy = {
            let p = self.pending.lock().unwrap();
            p.as_ref().filter(|p| p.early).and_then(|p| p.mark).is_some_and(|m| !d.parts[0].be.stage_done(m).expect("nemochonk: expert copies"))
        };
        if !busy { self.settle_pending(d, false).expect("nemochonk: settle the previous expert admission"); }
        let delayed = self.delayed;
        let l = self.moe.len();
        let ne = self.ne;
        let counts = unsafe { std::slice::from_raw_parts(self.miss_host_ptr as *const u32, l * ne) };
        // Basalt's Mistral5 tier policy: every pick of the token (hits too) counts as a lookup for the victim choice
        // and the admission margin, entries halve every 256 tokens.
        {
            let (lay, k) = (self.layout, self.k);
            let mut ptrs = Vec::with_capacity(l * k * 2);
            for m in 0..l {
                if Some(m) == self.mtp_m || self.active[m] == 0 { continue; }
                let sl = self.slot_index(m);
                let ids = unsafe { rd_words(self.mbox_host + 4 * (sl * lay.stride + IDS), k * self.active[m]) };
                for &id in &ids {
                    let id = id as usize;
                    if id < self.exps[m].len() { let (up, dn) = self.exps[m][id]; ptrs.push(up.ptr); ptrs.push(dn.ptr); }
                }
            }
            d.note_device_picks(&ptrs, 1);
        }
        let (mut misses, mut picks, mut admits) = (0u64, 0u64, 0usize);
        if busy {
            for m in (0..l).filter(|&m| self.active[m] > 0) {
                picks += (self.k * self.active[m]) as u64;
                if Some(m) != self.mtp_m { misses += counts[m * ne..(m + 1) * ne].iter().map(|&c| c as u64).sum::<u64>(); }
            }
            return (misses, picks, 0);
        }
        // Basalt's tier claims at most `claims_per_row` (128) copies a window; slots are shared across the layers, so
        // an evicted expert can belong to another layer than the candidate, and every layer's table is patched.
        let mut claims = 0usize;
        let mut changed: Vec<(usize, usize)> = vec![];
        let mut copies: Vec<Vec<DeferredCopy>> = (0..l).map(|_| vec![]).collect();
        let evicted_at = |old: usize| self.expert_of.get(&old).copied();
        // Free room under the budget is what `expert_grouped` fills; with the budget full it cannot take a matrix and
        // every miss would only pay for the failed attempt.
        let free_room = d.budget_left() > 0;
        for m in 0..l {
            picks += self.k as u64 * self.active[m] as u64;
            if Some(m) == self.mtp_m { continue; }
            let base = m * ne;
            let miss_list: Vec<usize> = (0..ne).filter(|&e| counts[base + e] > 0).collect();
            if miss_list.is_empty() { continue; }
            for &e in &miss_list { misses += counts[base + e] as u64; }
            let mut cands: Vec<[(&[u8], GgmlType, usize, usize, f32); 2]> = vec![];
            let mut earn: Vec<bool> = vec![];
            let mut cand_e: Vec<usize> = vec![];
            for &e in &miss_list {
                let (up, dn) = self.exps[m][e];
                if resident(d, &up).is_some() && resident(d, &dn).is_some() { continue; }
                let (upm, dnm) = (up.mat(), dn.mat());
                // Free room under the budget fills the expert directly (`expert_opt(e, ne, false)`'s path).
                let (gu, gd) = (self.up_groups[m], self.down_groups[m]);
                if free_room {
                    let ok = d.expert_grouped(gu, &upm.data, upm.ty, upm.rows, upm.cols, upm.scale, false).is_some()
                        && d.expert_grouped(gd, &dnm.data, dnm.ty, dnm.rows, dnm.cols, dnm.scale, false).is_some()
                        && resident(d, &up).is_some() && resident(d, &dn).is_some();
                    if ok {
                        changed.push((m, e));
                        continue;
                    }
                }
                cand_e.push(e);
                earn.push(d.miss_earns_slot(up.ptr));
                cands.push([(upm.data, upm.ty, upm.rows, upm.cols, upm.scale), (dnm.data, dnm.ty, dnm.rows, dnm.cols, dnm.scale)]);
            }
            while claims < 128 && !cands.is_empty() {
                let (i, evicted, cps) = if delayed {
                    let Some((i, ev, cs)) = d.admit_basalt_delayed(&cands, &earn, &mut self.victims) else { break; };
                    (i, ev, Some(cs))
                } else {
                    let Some((i, ev)) = d.admit_basalt(&cands, &earn, &mut self.victims) else { break; };
                    (i, ev, None)
                };
                earn[i] = false;
                if !delayed { COPIES[1].fetch_add(evicted.len() as u64, Ordering::Relaxed); }
                admits += 1;
                claims += 1;
                changed.push((m, cand_e[i]));
                for old in evicted { if let Some(x) = evicted_at(old) { changed.push(x); } }
                if let Some(cs) = cps {
                    for c in cs {
                        // An expert of no layer here (the MTP head's, another model's) is read by nothing in this route.
                        copies[evicted_at(c.old).map_or(0, |x| x.0)].push(c);
                    }
                }
            }
        }
        changed.sort_unstable();
        changed.dedup();
        if delayed && !changed.is_empty() {
            let be = &*d.parts[0].be;
            let now: Vec<(&[u8], u64)> = copies.iter().flatten().map(|c| c.bytes()).collect();
            // The token is through, so nothing on the card reads the slots, and nothing will: the pushed-out experts leave
            // the tables ahead of the next token.
            let mark = be.stage_now(&now).expect("nemochonk: expert copies on the transfer queue");
            if mark.is_some() {
                for &(m, e) in &changed {
                    be.htod(&0i32.to_le_bytes(), &self.tabs, m * self.tab_layer + self.tab_res + 4 * e).expect("nemochonk: expert table entry");
                }
                COPIES[0].fetch_add(now.len() as u64, Ordering::Relaxed);
            }
            drop(now);
            let early = mark.is_some();
            *self.pending.lock().unwrap() = Some(PendingAdmit { copies, issued: vec![early; l], changed, mark, early });
        } else {
            self.patch_entries(d, &changed).expect("nemochonk: expert table entry");
        }
        // Every residency change of this admission is either patched above or recorded for the next token's settle.
        self.synced_gen = d.res_gen;
        (misses, picks, admits)
    }

    /// For tests, between two steps: every expert the tables on the card name must lie at its two addresses, compared by the first
    /// and last 4 KB of each matrix. Returns how many they name.
    pub(super) fn check(&self, d: &Dev) -> anyhow::Result<usize> {
        let be = &*d.parts.first().context("no device")?.be;
        let mut named = 0;
        for (m, exps) in self.exps.iter().enumerate() {
            let at = be.get::<u64>(&self.tabs, m * self.tab_layer / 8, 2 * self.ne)?;
            let res = be.get::<i32>(&self.tabs, (m * self.tab_layer + self.tab_res) / 4, self.ne)?;
            for (e, (up, dn)) in exps.iter().enumerate() {
                if res[e] == 0 { continue; }
                named += 1;
                for (hm, a) in [(up, at[2 * e]), (dn, at[2 * e + 1])] {
                    let (want, n) = (hm.mat().data, hm.len.min(4096));
                    for off in [0, hm.len - n] {
                        let got = be.get::<u8>(&Buf::new(a, hm.len, ()), off, n)?;
                        anyhow::ensure!(got[..] == want[off..off + n], "layer {m}, expert {e}: another matrix lies at {a:#x}");
                    }
                }
            }
        }
        Ok(named)
    }

    /// The experts row `row` of layer `m` picked in the step that ended last (before `end_step`).
    pub(super) fn picks(&self, m: usize, row: usize) -> Vec<usize> {
        let at = self.mbox_host + 4 * (self.slot_index(m) * self.layout.stride + IDS + row * self.k);
        // SAFETY: words of the mailbox, which lives as long as this route; the card is done with them.
        unsafe { rd_words(at, self.k) }.into_iter().map(|x| x as usize).collect()
    }

    /// The step's picks without an admission: (run by the CPU worker, all).
    pub(super) fn count_picks(&self) -> (u64, u64) {
        // SAFETY: the mirror of the miss counters, written before the step ended.
        let miss = unsafe { std::slice::from_raw_parts(self.miss_host_ptr as *const u32, self.moe.len() * self.ne) };
        (miss.iter().map(|&n| n as u64).sum(), self.active.iter().map(|&r| (self.k * r) as u64).sum())
    }

    pub(super) fn busy_ns(&self) -> u64 { self.busy_ns.load(Ordering::Relaxed) }
    pub(super) fn layer_of(&self, il: usize) -> Option<usize> { self.moe.binary_search(&il).ok() }
}

impl Drop for DevRoute {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.tx = None;
        if let Some(t) = self.thread.take() { let _ = t.join(); }
        if std::env::var_os("STRATA_DS_PROF").is_some() {
            let c = crate::deepseek::mat::BY_COL.each_ref().map(|c| c.load(Ordering::Relaxed));
            eprintln!("device route: CPU worker busy {:.1} ms; down experts by column: {} prompt units and {} decode calls on the card, {} experts of the worker, {} other",
                self.busy_ns.load(Ordering::Relaxed) as f64 / 1e6, c[0], c[1], c[2], c[3]);
        }
    }
}

/// Host buffers reused across layers by the worker's CPU picks, so the layer path allocates nothing.
struct WorkerScratch {
    route: Vec<u32>,
    words: Vec<u32>,
    latents: Vec<f32>,
    xq_rows: Vec<crate::cpu_moe::Q8K>,
    up: Vec<f32>,
    yq: Vec<crate::cpu_moe::Q8K>,
    y: Vec<f32>,
    /// Per pick, the columns its down rows read (downs by column).
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    act: Vec<crate::cpu_moe::mxfp4_cols::Active>,
    sum_rows: Vec<f32>,
    zero: crate::cpu_moe::Q8K,
    left: [std::sync::atomic::AtomicUsize; MAX_PICKS],
    ready: [std::sync::atomic::AtomicBool; MAX_PICKS],
    down_next: [std::sync::atomic::AtomicUsize; MAX_PICKS],
    done_down: std::sync::atomic::AtomicUsize,
}

/// Most CPU picks of one layer, over all rows of a step (`DevRoute::can`).
const MAX_PICKS: usize = 32;

impl WorkerScratch {
    fn new() -> WorkerScratch {
        WorkerScratch {
            route: Vec::new(), words: Vec::new(), latents: Vec::new(), xq_rows: Vec::new(),
            up: Vec::new(), yq: Vec::new(), y: Vec::new(), sum_rows: Vec::new(),
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            act: std::iter::repeat_with(Default::default).take(MAX_PICKS).collect(),
            zero: crate::cpu_moe::quantize_q8k_block(&[0.0; 256]),
            left: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0)),
            ready: std::array::from_fn(|_| std::sync::atomic::AtomicBool::new(false)),
            down_next: std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0)),
            done_down: std::sync::atomic::AtomicUsize::new(0),
        }
    }
}

/// The CPU worker: waits for a layer's request (REQ == seq) of the current step, computes its CPU picks for all rows of
/// the request in one pooled dispatch (an expert several rows routed to is read once for them), writes the rows' weighted
/// sums to the mailbox and raises DONE with the step's sequence number. Layers are answered in model order; a newer
/// step skips the rest of the old one.
fn worker_loop(exps: &[Vec<(HMat, HMat)>], lay: Layout, host_ptr: usize, rx: mpsc::Receiver<u32>, stop: &AtomicBool, busy: &AtomicU64) {
    let l = exps.len();
    let at = |m: usize, o: usize| host_ptr + 4 * (m * lay.stride + o);
    let req = |m: usize, seq: u32| unsafe { (at(m, REQ) as *const u32).read_volatile() } == seq;
    let mut seq = match rx.recv() { Ok(s) => s, Err(_) => return };
    let mut next = 0usize;
    let mut sc = WorkerScratch::new();
    let mut last = std::time::Instant::now();
    loop {
        match rx.try_recv() {
            Ok(s) => { (seq, next, last) = (s, 0, std::time::Instant::now()); }
            Err(mpsc::TryRecvError::Disconnected) => return,
            Err(mpsc::TryRecvError::Empty) => {}
        }
        if stop.load(Ordering::Relaxed) { return; }
        if let Some(sl) = (next..l).find(|&sl| req(sl, seq)) {
            process_layer(exps, lay, at(sl, 0), sl, seq, busy, &mut sc);
            (next, last) = (sl + 1, std::time::Instant::now());
            continue;
        }
        // Nothing pending: spin for a millisecond after the last work, then nap; a new step's number ends the nap at once. After
        // a second without a step only the stop flag is left to look at.
        let idle = last.elapsed();
        if idle < std::time::Duration::from_millis(1) { std::hint::spin_loop(); continue; }
        let nap = if idle < std::time::Duration::from_secs(1) { std::time::Duration::from_micros(50) } else { std::time::Duration::from_millis(1) };
        match rx.recv_timeout(nap) {
            Ok(s) => { (seq, next, last) = (s, 0, std::time::Instant::now()); }
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => return,
        }
    }
}

fn process_layer(exps: &[Vec<(HMat, HMat)>], lay: Layout, base: usize, m: usize, seq: u32, busy: &AtomicU64, sc: &mut WorkerScratch) {
    let t0 = std::time::Instant::now();
    let (k, nl) = (lay.k, lay.nl);
    // The clearing of the mailbox stores the GPU made before raising REQ must be visible here (acquire fence; the
    // mailbox is coherent host memory on AMD).
    fence(Ordering::SeqCst);
    let nt = unsafe { (base as *const u32).add(NTOK).read_volatile() } as usize;
    let nt = nt.clamp(1, MAX_ROWS);
    let kt = k * nt;
    unsafe { read_words(base + 4 * IDS, 3 * kt, &mut sc.route) };
    let route = &sc.route;
    let slots = &route[2 * kt..3 * kt];
    if slots.iter().any(|&s| (s as i32) < 0) {
        unsafe { read_words(base + 4 * lay.h, nt * nl, &mut sc.words) };
        sc.latents.clear();
        sc.latents.resize(nt * nl, 0.0);
        for t in 0..nt {
            if (0..k).any(|j| (slots[t * k + j] as i32) < 0) {
                for i in 0..nl {
                    sc.latents[t * nl + i] = f32::from_bits(sc.words[t * nl + i]);
                }
            }
        }
        let mut ids = [0usize; MAX_PICKS];
        let mut rows = [0usize; MAX_PICKS];
        let mut wts = [0f32; MAX_PICKS];
        let mut np = 0usize;
        for t in 0..nt {
            for j in 0..k {
                let idx = t * k + j;
                if (slots[idx] as i32) < 0 {
                    let id = route[idx] as usize;
                    if id < exps[m].len() && np < MAX_PICKS {
                        ids[np] = id;
                        rows[np] = t;
                        wts[np] = f32::from_bits(route[kt + idx]);
                        np += 1;
                    }
                }
            }
        }
        sc.sum_rows.clear();
        sc.sum_rows.resize(nt * nl, 0.0);
        if np > 0 {
            cpu_picks_rows(exps, m, &ids[..np], &rows[..np], &wts[..np], nt, sc);
        }
        for t in 0..nt {
            for i in 0..nl {
                let v = sc.sum_rows[t * nl + i];
                unsafe { ((base + 4 * (lay.y + t * nl + i)) as *mut u32).write_volatile(v.to_bits()) };
            }
        }
    }
    fence(Ordering::SeqCst);
    unsafe { ((base + 4 * DONE) as *mut u32).write_volatile(seq) };
    fence(Ordering::SeqCst);
    busy.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// The CPU picks of one layer as `matvec_rows` computes them (same `int_dot` kernel and Q8_K input), in one parallel
/// dispatch over the pool for all rows of the request: picks are grouped by expert, each weight row is computed against
/// every row that routed to that expert (the weight row stays in the cache between them), the thread that finishes an
/// expert's last up chunk applies the squared ReLU and quantizes its activations, then publishes its down chunks. The
/// per-row weighted sums are accumulated in router order, so the bits match the per-token path.
fn cpu_picks_rows(exps: &[Vec<(HMat, HMat)>], m: usize, ids: &[usize], rows: &[usize], wts: &[f32], nt: usize, sc: &mut WorkerScratch) {
    use std::sync::atomic::Ordering::{Acquire, AcqRel, Relaxed, Release};
    let np = ids.len();
    if np == 0 { return; }
    debug_assert!(np <= MAX_PICKS);
    let ex = &exps[m];
    let dot = crate::cpu_moe::int_dot(ex[ids[0]].0.ty).expect("nemochonk: no CPU dot for the expert type");
    let (hu0, hd0) = (ex[ids[0]].0, ex[ids[0]].1);
    // Down experts by column run in tiles of 128 rows that skip the columns the squared ReLU left zero: the same bits.
    let by_col = hd0.ty == GgmlType::MXFP4Cols;
    let ddot = crate::cpu_moe::int_dot(if by_col { hu0.ty } else { hd0.ty }).expect("nemochonk: no CPU dot for the expert type");
    let (ur, nl) = (hu0.rows, hd0.rows);
    let (rbu, rbd) = (hu0.len / hu0.rows, hd0.len / hd0.rows);
    let (nlbl, urbl) = (nl.div_ceil(256), ur.div_ceil(256));
    // Quantized latents, one row each.
    sc.xq_rows.resize(nt * nlbl, sc.zero.clone());
    for t in 0..nt {
        if !rows.contains(&t) { continue; }
        for j in 0..nlbl {
            let b = &sc.latents[t * nl + (j * 256).min(nl)..t * nl + (j * 256 + 256).min(nl)];
            sc.xq_rows[t * nlbl + j] = crate::cpu_moe::quantize_q8k_block(b);
        }
    }
    // Group the picks by expert; a group's picks are contiguous in `g_row`/`pos_of`.
    let mut ue_id = [0usize; MAX_PICKS];
    let mut ue_cnt = 0usize;
    let mut ue_of = [0usize; MAX_PICKS];
    for p in 0..np {
        let id = ids[p];
        let u = match (0..ue_cnt).find(|&u| ue_id[u] == id) {
            Some(u) => u,
            None => { ue_id[ue_cnt] = id; ue_cnt += 1; ue_cnt - 1 }
        };
        ue_of[p] = u;
    }
    let mut start = [0usize; MAX_PICKS];
    let mut cnt = [0usize; MAX_PICKS];
    for p in 0..np { cnt[ue_of[p]] += 1; }
    let mut acc = 0usize;
    for u in 0..ue_cnt { start[u] = acc; acc += cnt[u]; }
    let mut pos_of = [0usize; MAX_PICKS];
    let mut g_row = [0usize; MAX_PICKS];
    let mut fill = [0usize; MAX_PICKS];
    for p in 0..np {
        let u = ue_of[p];
        let pos = start[u] + fill[u];
        fill[u] += 1;
        pos_of[p] = pos;
        g_row[pos] = rows[p];
    }
    let (cu, cd) = (64usize, if by_col { 128 } else { 32usize });
    let (ga, da) = (ur.div_ceil(cu), nl.div_ceil(cd));
    sc.up.resize(np * ur, 0.0);
    sc.yq.resize(np * urbl, sc.zero.clone());
    sc.y.resize(np * nl, 0.0);
    for u in 0..ue_cnt {
        sc.left[u].store(ga, Release);
        sc.ready[u].store(false, Release);
        sc.down_next[u].store(0, Release);
    }
    sc.done_down.store(0, Release);
    let (upp, yqp, yp, xqp) = (sc.up.as_mut_ptr() as usize, sc.yq.as_mut_ptr() as usize, sc.y.as_mut_ptr() as usize, sc.xq_rows.as_ptr() as usize);
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let actp = sc.act.as_mut_ptr() as usize;
    if by_col { crate::deepseek::mat::BY_COL[2].fetch_add(ue_cnt as u64, Relaxed); }
    let (left, ready, down_next, done_down) = (&sc.left, &sc.ready, &sc.down_next, &sc.done_down);
    let next_up = std::sync::atomic::AtomicUsize::new(0);
    let total_down = ue_cnt * da;
    crate::cpu_moe::on_pool(|| {
        let xq_base = xqp as *const crate::cpu_moe::Q8K;
        let mut spins = 0u32;
        loop {
            let i = next_up.fetch_add(1, Relaxed);
            if i < ue_cnt * ga {
                let (u, ch) = (i / ga, i % ga);
                let r0 = ch * cu;
                let r1 = (r0 + cu).min(ur);
                let hu = ex[ue_id[u]].0;
                let data = unsafe { std::slice::from_raw_parts(hu.ptr as *const u8, hu.len) };
                for pp in start[u]..start[u] + cnt[u] {
                    let row = g_row[pp];
                    let xqs = unsafe { std::slice::from_raw_parts(xq_base.add(row * nlbl), nlbl) };
                    let out = unsafe { (upp as *mut f32).add(pp * ur) };
                    for r in r0..r1 {
                        let v = dot(&data[r * rbu..(r + 1) * rbu], xqs) * hu.scale;
                        unsafe { *out.add(r) = v };
                    }
                }
                if left[u].fetch_sub(1, AcqRel) == 1 {
                    for pp in start[u]..start[u] + cnt[u] {
                        let out = unsafe { (upp as *mut f32).add(pp * ur) };
                        let row = unsafe { std::slice::from_raw_parts_mut(out, ur) };
                        for v in row.iter_mut() { *v = relu_sqr(*v); }
                        for j in 0..urbl {
                            let b = &row[(j * 256).min(ur)..(j * 256 + 256).min(ur)];
                            unsafe { *(yqp as *mut crate::cpu_moe::Q8K).add(pp * urbl + j) = crate::cpu_moe::quantize_q8k_block(b) };
                        }
                        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                        if by_col {
                            // SAFETY: only this thread has the expert's rows and lists until `ready`.
                            let yq = unsafe { std::slice::from_raw_parts((yqp as *const crate::cpu_moe::Q8K).add(pp * urbl), urbl) };
                            unsafe { (*(actp as *mut crate::cpu_moe::mxfp4_cols::Active).add(pp)).of(yq, ur) };
                        }
                    }
                    ready[u].store(true, Release);
                }
                spins = 0;
                continue;
            }
            let mut got = false;
            for u in 0..ue_cnt {
                if ready[u].load(Acquire) {
                    let j = down_next[u].fetch_add(1, Relaxed);
                    if j < da {
                        let r0 = j * cd;
                        let r1 = (r0 + cd).min(nl);
                        let hd = ex[ue_id[u]].1;
                        let data = unsafe { std::slice::from_raw_parts(hd.ptr as *const u8, hd.len) };
                        for pp in start[u]..start[u] + cnt[u] {
                            let yq_p = unsafe { std::slice::from_raw_parts((yqp as *const crate::cpu_moe::Q8K).add(pp * urbl), urbl) };
                            let out = unsafe { (yp as *mut f32).add(pp * nl) };
                            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
                            if by_col {
                                // SAFETY: the lists are written before `ready`; each tile's rows belong to one thread.
                                let (act, o) = unsafe { (&*(actp as *const crate::cpu_moe::mxfp4_cols::Active).add(pp), std::slice::from_raw_parts_mut(out.add(r0), r1 - r0)) };
                                crate::cpu_moe::mxfp4_cols::rows128(&data[r0 * rbd..r1 * rbd], yq_p, act, o);
                                continue;
                            }
                            for r in r0..r1 {
                                let v = ddot(&data[r * rbd..(r + 1) * rbd], yq_p) * hd.scale;
                                unsafe { *out.add(r) = v };
                            }
                        }
                        done_down.fetch_add(1, Relaxed);
                        got = true;
                        break;
                    }
                }
            }
            if got { spins = 0; continue; }
            if done_down.load(Relaxed) >= total_down { break; }
            spins += 1;
            if spins < 64 { std::hint::spin_loop(); } else { std::thread::yield_now(); }
        }
    });
    for p in 0..np {
        let row = rows[p];
        let pos = pos_of[p];
        let w = wts[p];
        let yrow = &sc.y[pos * nl..(pos + 1) * nl];
        let dst = &mut sc.sum_rows[row * nl..(row + 1) * nl];
        for i in 0..nl { dst[i] += w * yrow[i]; }
    }
}
