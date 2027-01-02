//! NemoChonk's decode token with the experts chosen on the card (in fast mode), after Basalt's decode path
//! (`src/models/mistral5`: `moe_route`/`decode_send`, `moe_ring.cu`, `experts.cpp`, `session_forward.cpp`) and the
//! mailbox Qwen4 uses for its CPU experts: the router (`ink_route`) and the latent run
//! on the card, a lookup shader fills the picks' slots and weights from the layer's expert table and raises the CPU
//! worker's mailbox on a miss, the card's experts run as one GEMV a side over the table, and the combine waits for
//! the worker's sum only when a pick missed. Missed experts are admitted to the cache between tokens in the manner
//! of Basalt's Mistral5 tier (`Dev::note_device_picks`, `Dev::admit_basalt`: lookup counts of every pick, the victim with
//! the fewest lookups and the oldest lookup among equals), but the counts follow the text: those of a prompt go in too
//! (`Dev::note_prompt_picks`), and all fade by a tenth every 8 tokens. The first miss may take a slot, from a victim with
//! three lookups less, and only in a layer that missed `ADMIT_FROM` experts. Since slots are shared across layers by
//! shape, an admission can evict an expert of another layer, so the tables of every touched layer are patched. On HIP
//! the counts and the two misses that earn a slot stay as before (`Dev::follows_text`).
use super::{NemoConfig, RELU_CLAMP};
use crate::backend::{Buf, LOGITS_NEAR};
use crate::deepseek::mat::{Mat, dev::{Dev, DeferredCopy, TierVictims}};
use crate::quant::GgmlType;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};
use std::sync::mpsc;

/// The missed experts a step from which a layer admits: fewer are done on the CPU before the card needs their sum.
const ADMIT_FROM: usize = 4;
/// Mailbox word offsets (shared with `nemo_moe_route.comp`, `nemo_moe_combine.comp` and the worker), as in the
/// Qwen4 worker's `Mailbox`: flags on separate cache lines, then k ids, k weight bits, k slots, then the latent and
/// the CPU sum (each `nl` words).
const REQ: usize = 0;
const NTOK: usize = 1;
/// The step whose combine of this layer gave up waiting for DONE (`DevRoute::resume`).
const GAVE_UP: usize = 8;
const DONE: usize = 16;
const IDS: usize = 32;
/// Most rows a step carries: a token and its MTP drafts.
const MAX_ROWS: usize = super::dev::ROWS;

#[derive(Clone, Copy)]
struct Layout { k: usize, nl: usize, h: usize, y: usize, stride: usize, abort: usize, step: usize, list: usize, words: usize }

/// Words of the step's own block in the mailbox (`Layout::step`), flags on cache lines of their own: the step's number once every layer's
/// experts are done (`PICKS`), and once its best logits are (`LOGITS`), at `TOP` as `Backend::logits_near` leaves them.
pub(super) const PICKS: usize = 0;
pub(super) const LOGITS: usize = 16;
/// The number of a step's wait for its token (`wait_token`): from the host once the token's embedding is at `EMB` (`GO`) or when the step is
/// given up (`STOP`), from the card when it goes on without the token (`LEFT`).
const GO: usize = 32;
const STOP: usize = 48;
const LEFT: usize = 64;
/// The number of an MTP head's step once its guess, the token and its probability, is at `GUESS_AT`.
pub(super) const GUESS: usize = 80;
const GUESS_AT: usize = 84;
/// A flag nobody waits for.
const NOBODY: usize = 88;
/// A row's best logits, `NEAR` words each.
const TOP: usize = 96;
const NEAR: usize = 1 + 2 * LOGITS_NEAR;
const EMB: usize = TOP + (MAX_ROWS * NEAR).next_multiple_of(16);
/// Most changed table entries in a list behind that block (`Layout::list`, two in turn), 8 words each (`nemo_table.comp`).
const LIST: usize = 512;

impl Layout {
    fn new(k: usize, nl: usize, layers: usize, n: usize) -> Layout {
        // Per layer: up to `MAX_ROWS` rows of k ids, k weight bits and k slots, then the rows' latents and sums.
        let h = (IDS + 3 * k * MAX_ROWS).next_multiple_of(4);
        let y = (h + MAX_ROWS * nl).next_multiple_of(4);
        let stride = (y + MAX_ROWS * nl).next_multiple_of(4);
        let step = (layers * stride + 4).next_multiple_of(16);
        let list = step + (EMB + n).next_multiple_of(16);
        Layout { k, nl, h, y, stride, abort: layers * stride, step, list, words: list + 2 * 8 * LIST }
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
/// changes (written after the next token, when the copies have landed).
struct PendingAdmit { copies: Vec<Vec<DeferredCopy>>, issued: Vec<bool>, changed: Vec<(usize, usize)> }

/// A step's wait for its token, between the host that brings it and the CPU worker, which gives the wait up after `TOKEN_WAIT`: the card must not
/// sit in a kernel for as long as a client reads slowly. Whoever takes it first has it.
struct TokenWait { open: AtomicU32, since: AtomicU64, base: std::time::Instant }
const TOKEN_WAIT: u64 = 100;

impl TokenWait {
    fn open(&self, id: u32) {
        self.since.store(self.base.elapsed().as_millis() as u64, Ordering::Relaxed);
        self.open.store(id, Ordering::Release);
    }
    fn take(&self, id: u32) -> bool { self.open.compare_exchange(id, 0, Ordering::AcqRel, Ordering::Relaxed).is_ok() }
    /// The wait that has lasted too long, taken.
    fn late(&self) -> Option<u32> {
        let id = self.open.load(Ordering::Acquire);
        (id != 0 && (self.base.elapsed().as_millis() as u64).saturating_sub(self.since.load(Ordering::Relaxed)) > TOKEN_WAIT && self.take(id)).then_some(id)
    }
}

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
    /// Layer mailboxes (`Backend::host_mailbox_read`) with a global abort word after them.
    mbox: Buf,
    mbox_host: usize,
    layout: Layout,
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
    /// Per MoE layer, whether its down experts lie by column (`GgmlType::MXFP4Cols`); an MTP head's lie by row.
    by_col: Vec<bool>,
    /// Per pick of a step of two rows the row its latent comes from (k times 0, k times 1), for `quant_f8`.
    xrow: Buf,
    /// Where `prefetch` would write (it never does).
    sink: Buf,
    miss: Buf,
    miss_host: Buf,
    miss_host_ptr: usize,
    /// Per MoE layer and expert: the up and the down matrix on the host.
    exps: std::sync::Arc<Vec<Vec<(HMat, HMat)>>>,
    /// The stacked tensors' `(address, bytes)` as `Dev::expert_grouped` keys them (the mapped file, not the arena view).
    up_groups: Vec<(usize, usize)>,
    down_groups: Vec<(usize, usize)>,
    /// Host matrix address -> (MoE layer, expert) in `exps`, to name the evicted expert in a changed table entry.
    expert_of: std::collections::HashMap<usize, (usize, usize)>,
    tx: Option<mpsc::Sender<u32>>,
    stop: std::sync::Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
    seq: u32,
    /// The rows of the running step.
    rows: usize,
    /// The route layer of the MTP head, the last one, when it has one: its drafts are steps of their own, admitted with the trunk's step after them.
    head: Option<usize>,
    /// The experts of its drafts since the last admission, and whether each ran on the CPU.
    head_picks: Vec<(usize, bool)>,
    synced_gen: u64,
    pending: std::sync::Mutex<Option<PendingAdmit>>,
    busy_ns: std::sync::Arc<AtomicU64>,
    /// The half of the list of changed table entries used last.
    half: usize,
    /// The last step's wait for its token, and its number.
    token: std::sync::Arc<TokenWait>,
    waits: u32,
    /// Victim index of the tier admission, kept across tokens so its lists reuse their capacity.
    victims: TierVictims,
}

impl DevRoute {
    /// Whether `layers`' experts have the shapes the kernels take (MXFP4, a multiple of 64 columns and 8 rows).
    pub(super) fn can(cfg: &NemoConfig, layers: &[(usize, Mat<'_>, Mat<'_>)]) -> bool {
        let ne = cfg.n_expert;
        let nl = cfg.latent;
        if layers.is_empty() || ne == 0 || ne > 512 || cfg.n_used == 0 || cfg.n_used > 32 || nl % 64 != 0 || nl > 1024 { return false; }
        // The buffers and the kernels take the first layer's shapes for every layer.
        let ur = layers[0].1.rows;
        layers.iter().all(|(_, up, dn)| {
            up.rows == ur && up.ty == GgmlType::MXFP4 && matches!(dn.ty, GgmlType::MXFP4 | GgmlType::MXFP4Cols) && up.cols == nl && dn.rows / ne == nl
                && up.rows / ne == dn.cols && up.rows % ne == 0 && dn.rows % ne == 0
                && (up.rows / ne) % 64 == 0 && up.rows / ne % 8 == 0 && up.scale == 1.0 && dn.scale == 1.0
        })
    }

    /// Build the tables and buffers on the card and start the CPU worker; None when an allocation or the mailbox
    /// fails. SAFETY: the expert slices of `layers` must outlive the route (the worker reads them).
    pub(super) fn new(cfg: &NemoConfig, layers: &[(usize, Mat<'_>, Mat<'_>)], pin: bool, d: &Dev) -> Option<DevRoute> {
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
        let layout = Layout::new(k, nl, nl_count, cfg.n_embd);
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
        be.put(&(0..MAX_ROWS as u32).flat_map(|r| vec![r; k]).collect::<Vec<u32>>(), &xrow, 0).ok()?;
        let sink = alloc(4)?;
        let miss = alloc(4 * ne * nl_count)?;
        let (miss_host, miss_host_ptr) = be.alloc_host_mapped(4 * ne * nl_count).ok().flatten()?;
        let miss_host_ptr = miss_host_ptr as usize;
        let (mbox, mbox_host) = be.host_mailbox_read(layout.words).ok()?;
        let (tx, rx) = mpsc::channel::<u32>();
        let stop = std::sync::Arc::new(AtomicBool::new(false));
        let busy_ns = std::sync::Arc::new(AtomicU64::new(0));
        let exps = std::sync::Arc::new(exps);
        let (lay, host_ptr) = (layout, mbox_host as usize);
        let (st, bn, ex) = (stop.clone(), busy_ns.clone(), exps.clone());
        let token = std::sync::Arc::new(TokenWait { open: AtomicU32::new(0), since: AtomicU64::new(0), base: std::time::Instant::now() });
        let tk = token.clone();
        // The worker runs in a pool of its own, so the single dispatch of `cpu_picks_rows` starts on it at once and it takes part
        // in it (as the Qwen4 `cpu_worker` does).
        let pool = crate::cpu_worker::worker_pool("strata-nemochonk-experts", pin).ok()?;
        let thread = std::thread::Builder::new().name("strata-nemochonk-experts".into()).spawn(move || pool.install(move || {
            let abort = (host_ptr + 4 * lay.abort) as *mut u32;
            let run = std::panic::AssertUnwindSafe(|| worker_loop(&ex, lay, host_ptr, rx, &st, &bn, &tk));
            if std::panic::catch_unwind(run).is_err() {
                // SAFETY: `mbox` lives in the model that owns the route, whose drop joins this thread.
                unsafe { abort.write_volatile(1) };
                fence(Ordering::SeqCst);
            }
        })).ok()?;
        let mut r = DevRoute { moe, k, ne, nl, ur, tabs, tab_layer, tab_res, mbox, mbox_host: host_ptr, layout,
            logits, ids, wts, slots, wh, lat, qx, qxs, up, upq, upqs, ye, by_col: layers.iter().map(|x| x.2.ty == GgmlType::MXFP4Cols).collect(), xrow, sink, miss, miss_host, miss_host_ptr,
            exps, up_groups, down_groups, expert_of, tx: Some(tx), stop, thread: Some(thread), seq: 0, rows: 0, head: layers.iter().position(|x| x.0 == cfg.n_layer), head_picks: vec![], synced_gen: u64::MAX, pending: std::sync::Mutex::new(None), busy_ns, half: 0, token, waits: 0, victims: TierVictims::default() };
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
    fn addr_mb(&self, m: usize) -> u64 { self.mbox.addr() + 4 * (m * self.layout.stride) as u64 }
    fn addr_miss(&self, m: usize) -> u64 { self.miss.addr() + 4 * (m * self.ne) as u64 }
    fn addr_abort(&self) -> u64 { self.mbox.addr() + 4 * self.layout.abort as u64 }

    fn build_layer_table(&self, d: &Dev, m: usize) -> Vec<u8> {
        let mut v = vec![0u8; self.tab_layer];
        for e in 0..self.ne {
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

    /// Start a step of `rows` rows (a token, or a token and its draft): a new sequence number for the worker and the miss
    /// counters zeroed on the card.
    pub(super) fn begin_step(&mut self, d: &Dev, rows: usize) -> u32 {
        self.rows = rows;
        self.seq = self.seq.wrapping_add(1).max(1);
        if let Some(tx) = &self.tx { let _ = tx.send(self.seq); }
        if let Some(p) = d.parts.first() { p.be.memset(&self.miss).expect("nemochonk: zero the miss counters"); }
        self.seq
    }

    /// The router logits and the latents from the pre-mixer router inputs at `xr` (rows `xs` floats apart), queued without a
    /// readback and without ordering between the two (in a `batch`).
    pub(super) fn route_gemvs(&self, d: &Dev, gate: &Mat<'_>, lat: &Mat<'_>, xr: u64, xs: usize) -> Option<()> {
        let p = d.parts.first()?;
        let (ne, nl, rows) = (self.ne, self.nl, self.rows);
        let (owned, ts) = d.tensors(p, &[&[*gate, *lat][..]])?;
        p.be.gemvn(&ts[0], xr, xs, self.logits.addr(), ne, rows).ok()?;
        p.be.gemvn(&ts[1], xr, xs, self.lat.addr(), nl, rows).ok()?;
        drop(owned);
        Some(())
    }

    /// The router's choice for every row and the layer's table lookup: fills `slots` and `wh` and raises the worker's
    /// request in the layer's mailbox when any pick of any row is on the CPU.
    pub(super) fn route(&self, d: &Dev, m: usize, bias: u64, scale: f32, seq: u32) -> Option<()> {
        d.parts.first()?.be.nemo_moe_route(self.logits.addr(), bias, self.addr_res(m), self.ids.addr(), self.wts.addr(),
            self.slots.addr(), self.wh.addr(), self.lat.addr(), self.addr_mb(m), self.addr_miss(m),
            self.k, self.ne, self.nl, self.layout.h, seq, self.rows, scale).ok()
    }

    /// The routed experts on the card: the quantized latents into the up GEMV, the activation rows into the down GEMV,
    /// the picks' addresses read from the layer's table, CPU picks skipped. Of two rows every pick reads a latent of its own
    /// (`xrow`).
    ///
    /// Step `step` of four, each of which reads what the one before wrote. The first one reads only the latents, not the choice.
    pub(super) fn experts(&self, d: &Dev, m: usize, step: usize, lim: f32) -> Option<()> {
        let be = &*d.parts.first()?.be;
        let (nl, ur, two) = (self.nl, self.ur, self.rows > 1);
        let k = self.k * self.rows;
        match step {
            0 => be.quant_f8(self.lat.addr(), nl, false, if two { self.xrow.addr() } else { 0 }, nl, if two { k } else { 1 }, self.qx.addr(), 2 * nl, self.qxs.addr()),
            1 => be.nemo_experts_1_f8_dev(ur, nl, self.addr_tab(m), self.ids.addr(), self.slots.addr(), k, self.rows,
                self.qx.addr(), self.qxs.addr(), self.up.addr(), 0, true, two, lim),
            2 => be.quant_f8(self.up.addr(), ur, true, 0, ur, k, self.upq.addr(), 2 * ur, self.upqs.addr()),
            _ if self.by_col[m] => {
                crate::deepseek::mat::BY_COL[1].fetch_add(1, Ordering::Relaxed);
                be.nemo_down_cols(nl, ur, self.addr_tab(m), self.ids.addr(), self.slots.addr(), k, self.rows, self.upq.addr(), self.upqs.addr(), self.ye.addr())
            }
            _ => be.nemo_experts_1_f8_dev(nl, ur, self.addr_tab(m), self.ids.addr(), self.slots.addr(), k, self.rows,
                self.upq.addr(), self.upqs.addr(), self.ye.addr(), 1, false, true, lim),
        }.ok()
    }

    /// The weighted sum of each row's picks into `sums`, normalized with the weights at `rnorm`, waiting for the worker's CPU sum
    /// only when a pick of the row missed.
    pub(super) fn combine(&self, d: &Dev, sums: u64, m: usize, seq: u32, rnorm: u64, eps: f32) -> Option<()> {
        d.parts.first()?.be.nemo_moe_combine(sums, self.ye.addr(), self.wh.addr(), self.slots.addr(), self.addr_mb(m), self.addr_abort(),
            self.k, self.nl, self.layout.y, seq, self.rows, rnorm, eps).ok()
    }

    /// Reads the weights `next` runs on, those right behind this layer's combine, into the card's cache while it waits for the CPU
    /// anyway.
    pub(super) fn prefetch(&self, d: &Dev, next: &[&Mat<'_>]) -> Option<()> {
        let be = &*d.parts.first()?.be;
        for (at, n) in next.iter().filter_map(|m| d.mat_ptr(m)) { be.prefetch(at, n, self.sink.addr()).ok()?; }
        Some(())
    }

    /// Whether the card can tell the host how far a step is (`report`).
    pub(super) fn reports(&self, d: &Dev) -> bool { d.parts.first().is_some_and(|p| p.be.nemo_report_ok()) }
    fn addr_step(&self) -> u64 { self.mbox.addr() + 4 * self.layout.step as u64 }
    fn step_word(&self, w: usize) -> *mut u32 { (self.mbox_host + 4 * (self.layout.step + w)) as *mut u32 }
    /// Queue `flag` of the step's block with the step's number: everything queued before is done.
    pub(super) fn report(&self, d: &Dev, flag: usize) -> Option<()> { d.parts.first()?.be.nemo_report(self.addr_step(), flag, 0, 0, 0, self.seq).ok() }
    /// Queue the logits within `range` of the best of each of the `rows` rows of `n` at `x` into the step's block, then `LOGITS`.
    pub(super) fn report_near(&self, d: &Dev, x: u64, n: usize, rows: usize, range: f32) -> Option<()> {
        let be = &*d.parts.first()?.be;
        for t in 0..rows {
            let near = be.logits_near(x + 4 * (t * n) as u64, n, range).ok()??;
            be.nemo_report(self.addr_step(), if t + 1 == rows { LOGITS } else { NOBODY }, near, TOP + t * NEAR, NEAR, self.seq).ok()?;
        }
        Some(())
    }
    /// Those of row `t` of the step that raised `LOGITS` (`dev::near`).
    // SAFETY: the step's block of the mapped mailbox, written before the flag.
    pub(super) fn near(&self, t: usize) -> Vec<(u32, f32)> { super::dev::near(&unsafe { rd_words(self.step_word(TOP + t * NEAR) as usize, NEAR) }) }
    /// Queue the guess from the MTP head's `n` logits at `x` into the step's block, then `GUESS`.
    pub(super) fn report_guess(&self, d: &Dev, x: u64, n: usize) -> Option<()> {
        let be = &*d.parts.first()?.be;
        let guess = be.nemo_guess(x, n).ok()??;
        be.nemo_report(self.addr_step(), GUESS, guess, GUESS_AT, 2, self.seq).ok()
    }
    /// The guess of the step that raised `GUESS`: the token and its probability.
    // SAFETY: the step's block of the mapped mailbox, written before the flag.
    pub(super) fn guess(&self) -> (u32, f32) { let w = unsafe { rd_words(self.step_word(GUESS_AT) as usize, 2) }; (w[0], f32::from_bits(w[1])) }

    /// Queue a step's wait for its token, whose embedding (`n` floats) goes into the streams at `x`. Returns the wait's number.
    pub(super) fn wait_token(&mut self, d: &Dev, x: u64, n: usize) -> Option<u32> {
        self.waits = self.waits.wrapping_add(1).max(1);
        d.parts.first()?.be.nemo_token_wait(self.addr_step(), self.step_word(0) as usize, [GO, STOP, LEFT, EMB], x, n, self.waits).ok()?;
        self.token.open(self.waits);
        Some(self.waits)
    }
    /// The token of wait `id`: its embedding, then the card goes on. False, and nothing done, where the wait was given up.
    pub(super) fn token(&self, d: &Dev, id: u32, emb: &[f32]) -> bool {
        if !self.token.take(id) || !d.parts[0].be.nemo_token_go().expect("nemochonk: go on with a step") { return false; }
        assert!(self.layout.step + EMB + emb.len() <= self.layout.list);
        // SAFETY: the step's block of the mapped mailbox; the card reads the embedding only once `GO` is up.
        unsafe {
            std::ptr::copy_nonoverlapping(emb.as_ptr(), self.step_word(EMB).cast::<f32>(), emb.len());
            fence(Ordering::SeqCst);
            self.step_word(GO).write_volatile(id);
        }
        fence(Ordering::SeqCst);
        true
    }
    /// Whether the card went on without the token of wait `id`: nothing of its step has run.
    // SAFETY: a word of the mapped mailbox.
    pub(super) fn token_left(&self, id: u32) -> bool { unsafe { self.step_word(LEFT).read_volatile() == id } }
    /// For tests: the worker does not give up the open wait, the card does.
    pub(super) fn hold_token_wait(&self) { self.token.since.store(u64::MAX, Ordering::Relaxed); }

    fn reported(&self, flag: usize) -> bool {
        // SAFETY: a word of the mapped mailbox, which lives as long as the route.
        let up = unsafe { self.step_word(flag).read_volatile() } == self.seq;
        if up { fence(Ordering::SeqCst); }
        up
    }
    /// Wait for the card to raise `flag` for this step, asleep between looks with `nap`. False where a kernel gave up waiting or the
    /// step takes long: the caller waits for the queue, which bounds the wait and says what happened (`Backend::stalled`).
    pub(super) fn wait_report(&self, d: &Dev, flag: usize, nap: bool) -> bool {
        let t0 = std::time::Instant::now();
        loop {
            // The word of a kernel that gave up is behind the flags of what ran before it.
            let gone = d.parts[0].be.gave_up() || t0.elapsed() > std::time::Duration::from_secs(1);
            if self.reported(flag) { return true; }
            if gone { return false; }
            if nap { std::thread::sleep(std::time::Duration::from_micros(50)); } else { std::hint::spin_loop(); }
        }
    }

    /// Queue the copy of the miss counters into host-visible memory (read after the token's readback).
    pub(super) fn copy_miss(&self, d: &Dev) -> Option<()> {
        let be = &*d.parts.first()?.be;
        be.dtod(&self.miss, 0, &self.miss_host, 0, self.miss.len()).ok()
    }

    /// Whether admissions use Basalt's delayed schedule: copies on the transfer queue behind the victim layer's
    /// compute mark in the next token, tables one token later. Needs the arena as copy source and a transfer queue;
    /// without either, copies are queued synchronously on the compute queue between tokens.
    fn admit_delayed(&self, d: &Dev) -> bool {
        d.parts.first().is_some_and(|p| p.be.beside_overlaps()) && self.exps.first().and_then(|l| l.first()).is_some_and(|e| d.homed(e.0.mat().data))
    }

    /// Write the device table entries of `changed` from the current residency.
    fn patch_entries(&mut self, d: &Dev, changed: &[(usize, usize)]) -> Option<()> {
        if changed.is_empty() { return Some(()); }
        let be = &*d.parts.first()?.be;
        let mut changed = changed.to_vec();
        changed.sort_unstable();
        changed.dedup();
        // One kernel for the whole list: written one by one, each entry waits for the one before.
        self.half ^= 1;
        let at_list = self.layout.list + self.half * 8 * LIST;
        let list = (be.nemo_report_ok() && changed.len() <= LIST).then_some((self.mbox_host + 4 * at_list) as *mut u32);
        let n = changed.len();
        for (i, (mm, e)) in changed.into_iter().enumerate() {
            let (up, dn) = self.exps[mm][e];
            let (pu, pd) = (resident(d, &up), resident(d, &dn));
            let mut ent = [0u8; 16];
            let mut resv = [0u8; 4];
            if let (Some(a), Some(b)) = (pu, pd) {
                ent[..8].copy_from_slice(&a.to_le_bytes());
                ent[8..].copy_from_slice(&b.to_le_bytes());
                resv.copy_from_slice(&1i32.to_le_bytes());
            }
            let (at, res_at) = (mm * self.tab_layer + 16 * e, mm * self.tab_layer + self.tab_res + 4 * e);
            if let Some(p) = list {
                let mut w = [at as u32 / 4, res_at as u32 / 4, 0, 0, 0, 0, u32::from_le_bytes(resv), 0];
                for j in 0..4 { w[2 + j] = u32::from_le_bytes(ent[4 * j..4 * j + 4].try_into().unwrap()); }
                // SAFETY: the mapped mailbox has room for `LIST` entries in each half. The card has read what was in this one: that
                // was two lists ago, and a step it has finished was queued since.
                for (j, x) in w.into_iter().enumerate() { unsafe { p.add(8 * i + j).write_volatile(x) }; }
                continue;
            }
            be.htod(&ent, &self.tabs, at).ok()?;
            be.htod(&resv, &self.tabs, res_at).ok()?;
        }
        if list.is_some() {
            fence(Ordering::SeqCst);
            be.nemo_table(self.mbox.addr(), at_list, n, self.tabs.addr()).ok()?;
        }
        Some(())
    }

    /// Queue the pending copies whose victim slot belongs to MoE layer `m`, after the layer's reads in this token:
    /// right in the compute queue (`main`) or on the transfer queue behind the layer's compute mark (`tq`). Called
    /// after the layer's GPU experts are queued, before its combine (whose CPU wait must not hold the copies back).
    pub(super) fn issue_pending(&self, d: &Dev, m: usize) {
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = guard.as_mut() else { return };
        if m >= p.copies.len() || p.copies[m].is_empty() || p.issued[m] { return; }
        let be = &*d.parts.first().expect("nemochonk: pending expert copies").be;
        let after = be.main_mark().expect("nemochonk: expert copy mark");
        let list: Vec<(&[u8], u64)> = p.copies[m].iter().map(|c| c.bytes()).collect();
        be.stage_many(&list, after).expect("nemochonk: expert copies on the transfer queue");
        p.issued[m] = true;
    }

    /// The MTP head's step is done: its experts count at the next admission, as the trunk's.
    pub(super) fn note_head(&mut self) {
        let Some(m) = self.head else { return };
        // Nothing takes them where no step admits (`--fixed-experts`).
        if self.head_picks.len() > 64 * self.k { self.head_picks.clear(); }
        // SAFETY: the layer's block of the mailbox, written before the step's end that the caller saw.
        let w = unsafe { rd_words(self.mbox_host + 4 * (m * self.layout.stride + IDS), 3 * self.k) };
        super::forward::count(|r| r.head_on_cpu += (0..self.k).filter(|&j| (w[2 * self.k + j] as i32) < 0).count() as u64);
        self.head_picks.extend((0..self.k).filter(|&j| (w[j] as usize) < self.ne).map(|j| (w[j] as usize, (w[2 * self.k + j] as i32) < 0)));
    }
    /// The head's drafts for this step are done, and it reads its slots only after the next admission: the copies that wait for them start.
    pub(super) fn copies_behind_head(&self, d: &Dev) {
        let Some(m) = self.head else { return };
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = guard.as_mut().filter(|p| !p.copies[m].is_empty() && !p.issued[m]) else { return };
        let list: Vec<(&[u8], u64)> = p.copies[m].iter().map(|c| c.bytes()).collect();
        let be = &*d.parts[0].be;
        be.stage_many(&list, be.main_mark().expect("nemochonk: expert copy mark")).expect("nemochonk: expert copies on the transfer queue");
        p.issued[m] = true;
    }

    /// Whether copies were queued for slots of layer `m`'s experts whose table entries still stand: the layer cannot run
    /// again before they are settled.
    pub(super) fn overwritten(&self, m: usize) -> bool { self.pending.lock().unwrap_or_else(|e| e.into_inner()).as_ref().is_some_and(|p| p.issued[m]) }

    /// Finish the pending admission of the previous token: queue any copies not yet issued, wait for them before the
    /// tables expose them, and write the changed entries. `wait` forces a wait even when every copy was already
    /// issued during the token (the caller outside the token's end readback has not waited for them).
    pub(super) fn settle_pending(&mut self, d: &mut Dev, wait: bool) -> Option<()> {
        let mut guard = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = guard.as_ref() else { return Some(()) };
        let need = p.copies.iter().enumerate().any(|(m, cs)| !cs.is_empty() && !p.issued[m]);
        if need {
            let be = &*d.parts.first()?.be;
            let list: Vec<(&[u8], u64)> = p.copies.iter().enumerate()
                .filter(|(m, cs)| !cs.is_empty() && !p.issued[*m])
                .flat_map(|(_, cs)| cs.iter().map(|c| c.bytes())).collect();
            be.stage_many(&list, be.main_mark().ok()?).ok()?;
        }
        if need || wait { d.parts.first()?.be.sync().ok()?; }
        let p = guard.take().unwrap();
        drop(guard);
        // The host has waited for the copies. That makes them visible to the host, not to the compute queue: its next submission waits for them too.
        let be = &*d.parts.first()?.be;
        be.main_waits(be.side_mark().ok()?).ok()?;
        self.patch_entries(d, &p.changed)?;
        self.synced_gen = d.res_gen;
        Some(())
    }

    /// `settle_pending` while the card still works on the step (its experts are done): nothing waits here, the next compute submit,
    /// which carries the changed entries, waits for the copies.
    fn settle_beside(&mut self, d: &mut Dev) -> Option<()> {
        let Some(p) = self.pending.lock().unwrap_or_else(|e| e.into_inner()).take() else { return Some(()) };
        let be = &*d.parts.first()?.be;
        let list: Vec<(&[u8], u64)> = p.copies.iter().zip(&p.issued).filter(|(_, issued)| !**issued).flat_map(|(cs, _)| cs.iter().map(|c| c.bytes())).collect();
        if !list.is_empty() { be.stage_many(&list, be.main_mark().ok()?).ok()?; }
        be.kick().ok()?;
        be.main_waits(be.side_mark().ok()?).ok()?;
        self.patch_entries(d, &p.changed)?;
        self.synced_gen = d.res_gen;
        Some(())
    }

    /// Settle a pending admission before a path that uses the expert cache outside the device route (a prompt chunk,
    /// another decode path, a reset or the model's drop).
    pub(super) fn flush_pending(&mut self, d: &mut Dev) -> Option<()> { self.settle_pending(d, true) }

    /// Between tokens: admit the token's missed experts (free room first, then `Dev::admit_basalt`, Basalt's Mistral5
    /// policy, up to `claims_per_row` copies a window), patching the device table entries of the admitted and the
    /// evicted experts in every layer (slots are shared across layers). Returns (CPU picks, all picks, admitted). The
    /// caller has waited for the token (the miss mirror is readable, the mailbox holds the picks and the queue is
    /// idle). `beside`: only the step's experts are done (`PICKS`), its output projection still runs; the misses are then
    /// counted from the mailbox, which holds every layer's picks and where they ran.
    pub(super) fn admit_after_token(&mut self, d: &mut Dev, beside: bool) -> (u64, u64, usize) {
        if beside { self.settle_beside(d) } else { self.settle_pending(d, false) }.expect("nemochonk: settle the previous expert admission");
        let delayed = self.admit_delayed(d);
        let l = self.moe.len();
        let ne = self.ne;
        let mut counted = vec![];
        if beside {
            let kt = self.k * self.rows;
            counted.resize(l * ne, 0u32);
            for m in (0..l).filter(|&m| Some(m) != self.head) {
                // SAFETY: the layer's block of the mailbox, written before the card raised `PICKS`.
                let w = unsafe { rd_words(self.mbox_host + 4 * (m * self.layout.stride + IDS), 3 * kt) };
                for j in 0..kt { if (w[2 * kt + j] as i32) < 0 && (w[j] as usize) < ne { counted[m * ne + w[j] as usize] += 1; } }
            }
        }
        // SAFETY: the mirror of the counters, which the card has written.
        if !beside { counted = unsafe { std::slice::from_raw_parts(self.miss_host_ptr as *const u32, l * ne) }.to_vec(); }
        let head_picks = std::mem::take(&mut self.head_picks);
        let head_runs = head_picks.len().div_ceil(self.k);
        if let Some(h) = self.head {
            counted[h * ne..(h + 1) * ne].fill(0);
            for &(e, cpu) in &head_picks { counted[h * ne + e] += cpu as u32; }
        }
        let counts = &counted[..];
        // Basalt's Mistral5 tier policy: every pick of the token (hits too) counts as a lookup for the victim choice
        // and the admission margin.
        {
            let (lay, k) = (self.layout, self.k);
            let mut ptrs = Vec::with_capacity(l * k * 2);
            for m in (0..l).filter(|&m| Some(m) != self.head) {
                let ids = unsafe { rd_words(self.mbox_host + 4 * (m * lay.stride + IDS), k * self.rows) };
                for &id in &ids {
                    let id = id as usize;
                    if id < self.exps[m].len() { let (up, dn) = self.exps[m][id]; ptrs.push(up.ptr); ptrs.push(dn.ptr); }
                }
            }
            if let Some(h) = self.head { for &(e, _) in &head_picks { let (up, dn) = self.exps[h][e]; ptrs.push(up.ptr); ptrs.push(dn.ptr); } }
            d.note_device_picks(&ptrs, self.rows as u64);
        }
        let (mut misses, mut picks, mut admits) = (0u64, 0u64, 0usize);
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
            let trunk = Some(m) != self.head;
            if trunk { picks += (self.k * self.rows) as u64; }
            let base = m * ne;
            let miss_list: Vec<usize> = (0..ne).filter(|&e| counts[base + e] > 0).collect();
            if miss_list.is_empty() { continue; }
            if trunk { misses += miss_list.iter().map(|&e| counts[base + e] as u64).sum::<u64>(); }
            // The CPU is through with a few experts before the card needs them: only a layer that misses more waits, so only its experts move. It
            // reads an expert once for all rows of the step, and more rows leave it hardly more time; the head's picks are those of several runs.
            let many = miss_list.len() >= ADMIT_FROM * if trunk { 1 } else { head_runs };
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
                earn.push(if d.follows_text() { many } else { d.miss_earns_slot(up.ptr) });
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
                admits += 1;
                claims += 1;
                changed.push((m, cand_e[i]));
                for old in evicted { if let Some(x) = evicted_at(old) { changed.push(x); } }
                if let Some(cs) = cps {
                    // An expert that is none of these layers' (an MTP head's off the route) is read by no token on it: its
                    // slot can be written from the first layer on.
                    for c in cs { copies[evicted_at(c.old).map_or(0, |x| x.0)].push(c); }
                }
            }
        }
        changed.sort_unstable();
        changed.dedup();
        if delayed && !changed.is_empty() {
            let issued = vec![false; l];
            *self.pending.lock().unwrap_or_else(|e| e.into_inner()) = Some(PendingAdmit { copies, issued, changed });
        } else {
            self.patch_entries(d, &changed).expect("nemochonk: expert table entry");
        }
        // Every residency change of this admission is either patched above or recorded for the next token's settle.
        self.synced_gen = d.res_gen;
        (misses, picks, admits)
    }

    /// After a step's wait with `Backend::stalled`: the MoE layer whose combine gave up waiting for the CPU, once its answer is
    /// there. The layers before it are done and nothing after that combine has run, so the step goes on from it.
    pub(super) fn resume(&mut self, d: &mut Dev) -> usize {
        // The copies planned for the expert cache are not skipped with the rest: the tables must name what the slots hold now.
        self.flush_pending(d).expect("nemochonk: settle pending expert admission");
        let word = |m: usize, o: usize| (self.mbox_host + 4 * (m * self.layout.stride + o)) as *mut u32;
        // SAFETY: words of the mailbox, which lives as long as `self`; no combine runs.
        let m = (0..self.moe.len()).find(|&m| unsafe { word(m, GAVE_UP).read_volatile() } == self.seq).expect("nemochonk: a MoE combine gave up waiting, but no layer says so");
        while unsafe { word(m, DONE).read_volatile() } != self.seq {
            if self.dead() {
                // The worker panicked: the card's request is still in the mailbox.
                process_layer(&self.exps, self.layout, word(m, 0) as usize, m, self.seq, &self.busy_ns, &mut WorkerScratch::new());
                break;
            }
            std::thread::sleep(std::time::Duration::from_micros(50));
        }
        unsafe { word(m, GAVE_UP).write_volatile(0) };
        fence(Ordering::SeqCst);
        super::forward::count(|r| r.resumed += 1);
        m
    }
    /// For tests: end the CPU worker as a panic in it does.
    pub(super) fn end_worker(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() { let _ = t.join(); }
        // SAFETY: a word of the mailbox, which lives as long as `self`.
        unsafe { ((self.mbox_host + 4 * self.layout.abort) as *mut u32).write_volatile(1) };
        fence(Ordering::SeqCst);
    }
    /// Whether the CPU worker has ended (it panicked): the combines give up at once, and `resume` answers them.
    pub(super) fn dead(&self) -> bool { self.thread.as_ref().is_none_or(|t| t.is_finished()) }
    /// Layer `m` of the route in the model.
    pub(super) fn layer_at(&self, m: usize) -> usize { self.moe[m] }

    pub(super) fn busy_ns(&self) -> u64 { self.busy_ns.load(Ordering::Relaxed) }
    pub(super) fn layer_of(&self, il: usize) -> Option<usize> { self.moe.binary_search(&il).ok() }
}

impl Drop for DevRoute {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        self.tx = None;
        if let Some(t) = self.thread.take() { let _ = t.join(); }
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

/// Most CPU picks of one layer: `DevRoute::can` limits `n_used` to 32.
const MAX_PICKS: usize = 32 * MAX_ROWS;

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

static LATE: AtomicU32 = AtomicU32::new(0);
/// For tests: the worker answers the `n`th request from now later than the card waits, as with experts read from a cold drive.
#[doc(hidden)]
pub fn answer_late(n: u32) { LATE.store(n, Ordering::Relaxed); }

/// The CPU worker: waits for a layer's request (REQ == seq) of the current step, computes its CPU picks for all rows of
/// the request in one pooled dispatch (an expert both rows routed to is read once for them), writes the rows' weighted
/// sums to the mailbox and raises DONE with the step's sequence number. Layers are answered in model order; a newer
/// step skips the rest of the old one. It also gives up a step that has waited too long for its token (`TokenWait`).
fn worker_loop(exps: &[Vec<(HMat, HMat)>], lay: Layout, host_ptr: usize, rx: mpsc::Receiver<u32>, stop: &AtomicBool, busy: &AtomicU64, token: &TokenWait) {
    let l = exps.len();
    let at = |m: usize, o: usize| host_ptr + 4 * (m * lay.stride + o);
    let req = |m: usize, seq: u32| unsafe { (at(m, REQ) as *const u32).read_volatile() } == seq;
    let mut seq = match rx.recv() { Ok(s) => s, Err(_) => return };
    let mut next = 0usize;
    let mut sc = WorkerScratch::new();
    // When the last request or token came: between answers of a server that is minutes ago.
    let mut last = std::time::Instant::now();
    loop {
        match rx.try_recv() {
            Ok(s) => { seq = s; next = 0; last = std::time::Instant::now(); }
            Err(mpsc::TryRecvError::Disconnected) => return,
            Err(mpsc::TryRecvError::Empty) => {}
        }
        if stop.load(Ordering::Relaxed) { return; }
        // SAFETY: a word of the mailbox, as the layers' above.
        if let Some(id) = token.late() { unsafe { ((host_ptr + 4 * (lay.step + STOP)) as *mut u32).write_volatile(id) }; fence(Ordering::SeqCst); }
        if let Some(sl) = (next..l).find(|&sl| req(sl, seq)) {
            if LATE.load(Ordering::Relaxed) > 0 && LATE.fetch_sub(1, Ordering::Relaxed) == 1 { std::thread::sleep(std::time::Duration::from_millis(700)) }
            process_layer(exps, lay, at(sl, 0), sl, seq, busy, &mut sc);
            next = sl + 1;
            last = std::time::Instant::now();
            continue;
        }
        // Nothing for 20 ms: no token is running. Wait for the next one, which `begin_step` announces and so wakes the
        // thread at once; the look at the mailbox every now and then is for a token the card is unusually slow with.
        let quiet = last.elapsed();
        if quiet > std::time::Duration::from_millis(20) {
            let nap = std::time::Duration::from_millis(if quiet < std::time::Duration::from_secs(1) { 1 } else { 20 });
            match rx.recv_timeout(nap) {
                Ok(s) => { seq = s; next = 0; last = std::time::Instant::now(); }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            }
            continue;
        }
        // Nothing pending: spin for a while, then nap until a new token's sequence arrives.
        let t0 = std::time::Instant::now();
        let mut woke = false;
        while t0.elapsed() < std::time::Duration::from_millis(1) {
            match rx.try_recv() {
                Ok(s) => { seq = s; next = 0; woke = true; last = std::time::Instant::now(); break; }
                Err(mpsc::TryRecvError::Disconnected) => return,
                Err(mpsc::TryRecvError::Empty) => {}
            }
            if stop.load(Ordering::Relaxed) { return; }
            if (next..l).any(|sl| req(sl, seq)) { woke = true; break; }
            std::hint::spin_loop();
        }
        if woke { continue; }
        match rx.recv_timeout(std::time::Duration::from_micros(50)) {
            Ok(s) => { seq = s; next = 0; last = std::time::Instant::now(); }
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
    // Down experts by column run by 128 rows and skip the columns the squared ReLU left zero: the same bits.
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
                                // SAFETY: the lists are written before `ready`; 128 rows belong to one thread.
                                let (act, o) = unsafe { (&*(actp as *const crate::cpu_moe::mxfp4_cols::Active).add(pp), std::slice::from_raw_parts_mut(out.add(r0), r1 - r0)) };
                                crate::cpu_moe::mxfp4_cols::rows128(data, nl, j, yq_p, act, o);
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
