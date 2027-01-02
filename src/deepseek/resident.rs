// The hyper-connection residuals of a prompt's full chunks kept on the GPUs of a split (`STRATA_DS_PREFILL_RESIDENT`):
// one chunk, or every full chunk of a grouped prefill, parked in pinned host memory between its chunk's turns.
use super::*;
use crate::backend::{SAME_X, SharedHost};
use crate::deepseek::{host_prefill::read_into, ops::Hc};

const NT: usize = 512;
/// The coefficient words of a chunk: `pre`, `post` and `comb` of each token.
const COEFF: usize = 24 * NT;

/// The most chunks one forward keeps resident: 16 × 40 MiB of pinned host memory at DeepSeek V4.1's width, beside
/// the host rows. A larger group (`STRATA_DS_PREFILL_GROUP` has no limit) takes the host path.
pub(in crate::deepseek) const MAX_CHUNKS: usize = 16;

/// Bytes of a chunk's four residual streams, and of them with the small per-token inputs behind them.
const fn sizes(n: usize) -> (usize, usize) { (16 * NT * n, 16 * NT * n + 4 * (COEFF + n)) }

/// Where a chunk's residuals go in a scratch of `len` bytes, behind the mix rows of `side`; None when it is too small.
fn place(n: usize, len: usize) -> Option<usize> { (sizes(n).0.checked_add(sizes(n).1)? <= len).then_some(sizes(n).0) }

/// Where a chunk's current residuals are: the host rows, its slot of the pinned slab, a buffer of their own on GPU `d`,
/// or that GPU's attention scratch.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Loc { Rows, Slab, Gpu(usize), Scratch(usize) }

/// One forward's residuals, for `group` full chunks. A single chunk stays on its GPU from layer to layer; it goes to
/// the slab between two GPUs and to the host rows around an Engram layer. With several chunks (a grouped prefill,
/// which runs every chunk of a layer before the next layer) each chunk is parked in its slot of the slab after each of
/// its layers, so one residual buffer per GPU serves them all: up to the end of a layer's attention, which needs the whole
/// scratch. Then they wait in the scratch and give it back (`settle`), so the experts find the memory they have without this.
pub(in crate::deepseek) struct Body {
    n: usize,
    cards: Vec<Option<Buf>>,
    group: usize,
    loc: Vec<Loc>,
    /// The chunk the next `input`, `side`, `post` and `park` act on (`leave`).
    cur: usize,
    slab: Slab,
}

/// The pinned memory, and the GPU whose copy from or to it was queued without a wait that succeeded since. While one
/// is named nothing touches the memory, neither another copy nor the host, and it is not given back, also when a panic
/// unwinds: that GPU may still read or write it. A wait fails only on a GPU fault.
struct Slab { mem: std::mem::ManuallyDrop<Box<dyn SharedHost>>, busy: Option<usize> }
impl Slab {
    /// `at` of the memory for the host, once an earlier copy has ended: only after one whose wait failed is there another wait here.
    fn open(&mut self, dev: Option<&Dev>, at: std::ops::Range<usize>) -> Option<&mut [f32]> {
        if let Some(d) = self.busy {
            dev?.parts[d].be.sync_freed().ok()?;
            self.busy = None;
        }
        Some(&mut self.mem.f32s()[at])
    }

    /// A copy between GPU `d` and `at` of the memory, `copy`, that has waited for its end when it returns Some.
    fn with<T>(&mut self, dev: &Dev, d: usize, at: std::ops::Range<usize>, copy: impl FnOnce(&mut [f32]) -> Option<T>) -> Option<T> {
        self.open(Some(dev), 0..0)?;
        self.busy = Some(d);
        let done = copy(&mut self.mem.f32s()[at])?;
        self.busy = None;
        Some(done)
    }
}
impl Drop for Slab {
    fn drop(&mut self) {
        if self.busy.is_some() { KEPT.store(true, std::sync::atomic::Ordering::Relaxed); return; }
        // SAFETY: dropped once, here, and not used after.
        unsafe { std::mem::ManuallyDrop::drop(&mut self.mem) }
    }
}
/// A slab was kept (`Slab`). No other is made in this process then (`DsModel::resident`), so that further prompts, one
/// after the other, don't pile them up.
static KEPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub(in crate::deepseek) fn slab_kept() -> bool { KEPT.load(std::sync::atomic::Ordering::Relaxed) }

/// Where `side` puts its outputs in the shared output buffer, in f32 words after the mix rows. The normed rows come
/// last, so that one read brings them to the host with the projections.
struct Layout { projections: Vec<std::ops::Range<usize>>, norm: std::ops::Range<usize> }

impl Layout {
    fn new(widths: impl Iterator<Item = usize>, norm: usize, capacity: usize) -> Option<Layout> {
        let mut end = COEFF;
        let mut next = |width: usize| {
            let start = end;
            end = start.checked_add(NT.checked_mul(width)?)?;
            Some(start..end)
        };
        let mut projections = vec![];
        for w in widths { projections.push(next(w).filter(|r| !r.is_empty())?); }
        let norm = next(norm)?;
        (norm.end <= capacity && !projections.is_empty()).then_some(Layout { projections, norm })
    }
}

#[derive(Debug, PartialEq)]
enum Step { Stay, Refresh, Move }

/// What a layer on GPU `new` needs after one on GPU `old`. Engram changes the rows on the host.
fn step(old: usize, new: usize, engram: bool) -> Step {
    if old != new { Step::Move } else if engram { Step::Refresh } else { Step::Stay }
}

fn encode(coeff: &[Hc]) -> Vec<f32> {
    coeff.iter().flat_map(|h| h.pre.iter().chain(&h.post).chain(&h.comb).copied()).collect()
}

/// The second Q8_0 projection of the same rows takes the first one's quantized input.
fn same_x(i: usize, ms: &[Mat]) -> i32 {
    if i == 1 && ms[0].ty == GgmlType::Q8_0 && ms[1].ty == ms[0].ty && ms[0].cols == ms[1].cols { SAME_X } else { 0 }
}

impl Body {
    /// Whether the outputs of a layer's two `side` calls fit the buffers: `first` its attention projections, `router`
    /// the rows of its router; and the residuals the scratch of its chain, `chain` as `activations`'.
    pub(in crate::deepseek) fn fits(n: usize, first: &[Mat], router: usize, chain: ([&Mat; 3], [usize; 3])) -> bool {
        let capacity = SCRATCH.min(4 * NT * n);
        Layout::new(first.iter().map(|m| m.rows), 0, capacity).is_some()
            && Layout::new([router].into_iter(), n, capacity).is_some() && place(n, prefill_chain::activations(chain.0, chain.1)).is_some()
    }

    /// The pinned slab for `group` full chunks: None leaves the caller on the host path with no layer run. None on one GPU.
    pub(in crate::deepseek) fn new(n: usize, group: usize) -> Option<Body> { Self::new_on(&*get()?.lock().ok()?, n, group) }

    /// Floats of the pinned slab: one chunk's residuals per chunk, and with several chunks a separate area for
    /// `side`'s readback (with one chunk the readback shares its slot, as nothing is parked across a `side`).
    fn slab_len(n: usize, group: usize) -> usize {
        let slot = 4 * NT * n;
        group * slot + if group > 1 { SCRATCH.min(slot) } else { 0 }
    }

    fn new_on(dev: &Dev, n: usize, group: usize) -> Option<Body> {
        if dev.parts.len() < 2 || n == 0 || n > SCRATCH / NT || group == 0 || group > MAX_CHUNKS || dev.parts.iter().any(|p| !p.be.ds_hc()) { return None; }
        let slab = Slab { mem: std::mem::ManuallyDrop::new(dev.parts[0].be.alloc_shared_host(Self::slab_len(n, group)).ok()??), busy: None };
        Some(Body { n, cards: dev.parts.iter().map(|_| None).collect(), group, loc: vec![Loc::Rows; group], cur: 0, slab })
    }

    /// Chunks of this forward.
    pub(in crate::deepseek) fn group(&self) -> usize { self.group }

    /// Chunk `k`'s slot of the slab, for the host (`Slab::open`).
    fn slot(&mut self, dev: Option<&Dev>, k: usize) -> Option<&mut [f32]> {
        let len = 4 * NT * self.n;
        self.slab.open(dev, k * len..(k + 1) * len)
    }

    /// The GPU chunk `k` is on, the buffer there and its residuals' offset.
    fn at(&self, dev: &Dev, k: usize) -> Option<(usize, Buf, usize)> {
        match self.loc[k] {
            Loc::Gpu(d) => Some((d, self.cards[d].clone()?, 0)),
            Loc::Scratch(d) => { let scr = dev.parts[d].scr.lock().ok()?.clone(); place(self.n, scr.len()).map(|at| (d, scr, at)) }
            Loc::Rows | Loc::Slab => None,
        }
    }

    /// Chunk `k`'s residuals from a GPU to its slot. None when the GPU's copy can't be read.
    fn fetch(&mut self, dev: &Dev, k: usize) -> Option<()> {
        if matches!(self.loc[k], Loc::Rows | Loc::Slab) { return Some(()); }
        let ((d, buf, at), len) = (self.at(dev, k)?, 4 * NT * self.n);
        self.slab.with(dev, d, k * len..(k + 1) * len, |out| read_into(&*dev.parts[d].be, &buf, at / 4, len, out))?;
        self.loc[k] = Loc::Slab;
        Some(())
    }

    /// Before chunk `k`'s layer on GPU `d`: bring its residuals back where this layer needs them, into the host rows
    /// `xs` for Engram and into its slot alone for a plain move.
    pub(in crate::deepseek) fn leave(&mut self, k: usize, d: usize, engram: bool, xs: &mut [Vec<f32>]) -> Option<()> {
        // The device lock only when a GPU's copy has to come back or to end: none while a chunk stays on its GPU.
        if self.slab.busy.is_some() || matches!(self.loc[k], Loc::Scratch(old) if step(old, d, engram) != Step::Stay) {
            return self.leave_on(Some(&*get()?.lock().ok()?), k, d, engram, xs);
        }
        self.leave_on(None, k, d, engram, xs)
    }

    fn leave_on(&mut self, dev: Option<&Dev>, k: usize, d: usize, engram: bool, xs: &mut [Vec<f32>]) -> Option<()> {
        self.cur = k;
        if let Loc::Scratch(old) = self.loc[k] {
            if step(old, d, engram) == Step::Stay { return Some(()); }
            self.fetch(dev?, k)?;
        }
        if engram && self.loc[k] == Loc::Slab {
            let n = self.n;
            for (x, v) in xs.iter_mut().zip(self.slot(dev, k)?.chunks_exact(4 * n)) { x.copy_from_slice(v); }
            self.loc[k] = Loc::Rows;
        }
        Some(())
    }

    /// The current chunk's residuals in a new buffer on GPU `d`, from its scratch (after `leave`), their slot or their host
    /// rows, where they still are when it is refused.
    pub(in crate::deepseek) fn input(&mut self, d: usize, xs: &[Vec<f32>]) -> Option<()> { self.input_on(&*get()?.lock().ok()?, d, xs) }

    fn input_on(&mut self, dev: &Dev, d: usize, xs: &[Vec<f32>]) -> Option<()> {
        let k = self.cur;
        if self.loc[k] == Loc::Rows { let n = self.n; for (v, x) in self.slot(Some(dev), k)?.chunks_exact_mut(4 * n).zip(xs) { v.copy_from_slice(x); } }
        // Another chunk on this GPU must have been parked: its buffer is about to be overwritten.
        if (0..self.group).any(|j| self.loc[j] == Loc::Gpu(d) || j != k && self.loc[j] == Loc::Scratch(d)) { return None; }
        let (be, t) = (&dev.parts[d].be, std::time::Instant::now());
        let len = 4 * NT * self.n;
        let buf = be.alloc(sizes(self.n).1).ok()?;
        self.cards[d] = Some(buf.clone());
        moved(0, t.elapsed().as_micros());
        match self.loc[k] {
            Loc::Scratch(s) => {
                // The only current copy: when it can't be read there is no other to go on with.
                let (_, scr, at) = self.at(dev, k).filter(|_| s == d)?;
                be.dtod(&scr, at, &buf, 0, sizes(self.n).0).ok()?;
            }
            Loc::Rows | Loc::Slab => {
                // The slab is reused: the copy from it must be done.
                self.slab.with(dev, d, k * len..(k + 1) * len, |xs| be.put(xs, &buf, 0).and_then(|_| be.sync()).ok())?;
            }
            // In a buffer on another GPU (`leave` was not called): the slab holds older residuals.
            Loc::Gpu(_) => return None,
        }
        self.loc[k] = Loc::Gpu(d);
        Some(())
    }

    /// After a layer's attention: the current chunk's residuals into the scratch, and their buffer back to the driver before
    /// the experts allocate. None when the scratch is too small, after a chain that failed, or when the wait for it fails.
    pub(in crate::deepseek) fn settle(&mut self) -> Option<()> { self.settle_on(&*get()?.lock().ok()?) }

    fn settle_on(&mut self, dev: &Dev) -> Option<()> {
        let (d, buf, _) = self.at(dev, self.cur)?;
        let (be, scr, t) = (&dev.parts[d].be, dev.parts[d].scr.lock().ok()?.clone(), std::time::Instant::now());
        be.dtod(&buf, 0, &scr, place(self.n, scr.len())?, sizes(self.n).0).ok()?;
        moved(1, t.elapsed().as_micros());
        (self.loc[self.cur], self.cards[d]) = (Loc::Scratch(d), None);
        drop(buf);
        let t = std::time::Instant::now();
        // Stream-ordered: only after this wait can the next allocation have the memory.
        if let Err(e) = be.sync_freed() { cleanup_failed(d, &e); return None; }
        moved(2, t.elapsed().as_micros());
        moved(3, 1);
        Some(())
    }

    /// After the current chunk's layer, with several chunks: its residuals to its slot, so the next chunk can use the
    /// GPU's buffer. Nothing with one chunk. None when the GPU's copy can't be read (a GPU fault: the layer has run).
    pub(in crate::deepseek) fn park(&mut self) -> Option<()> {
        if self.group == 1 { return Some(()); }
        self.fetch(&*get()?.lock().ok()?, self.cur)
    }

    /// Every chunk to its slot, before a short chunk's layer uses a GPU's scratch.
    pub(in crate::deepseek) fn shed(&mut self) -> Option<()> { get()?.lock().ok().and_then(|dev| (0..self.group).try_for_each(|k| self.fetch(&dev, k))) }

    /// Where `Dev::prefill_chain` leaves the attention output for `post`.
    pub(in crate::deepseek) fn output(&self) -> Option<Buf> {
        get()?.lock().ok().and_then(|dev| Some(dev.parts[self.at(&dev, self.cur)?.0].y.clone()))
    }

    /// `DsModel::hc_mix` with the collapse and the norm before it: the mix rows, each of `ms` on the normed rows, and
    /// with `rows` the normed rows themselves, which stay in the slab until the next call.
    pub(in crate::deepseek) fn side(&mut self, pre: &[[f32; 4]], w: &[f32], eps: f32, mix: Mat, ms: &[Mat], rows: bool)
        -> Option<(Vec<f32>, Vec<Vec<f32>>, &[f32])> {
        let dev = get()?.lock().ok()?;
        let (n, (d, buf, at)) = (self.n, self.at(&dev, self.cur)?);
        let (p, xs, aux) = (&dev.parts[d], buf.addr() + at as u64, at + sizes(n).0);
        let be = &*p.be;
        let l = Layout::new(ms.iter().map(|m| m.rows), if rows { n } else { 0 }, SCRATCH.min(4 * NT * n))?;
        // A failed attention chain may have given the scratch back (`prefill_chain::reserve`): check it before any launch.
        let scr = p.scr.lock().ok().filter(|s| s.len() >= sizes(n).0)?;
        let mut words = vec![0f32; COEFF];
        for (row, pre) in words.chunks_exact_mut(24).zip(pre) { row[..4].copy_from_slice(pre); }
        be.put(&words, &buf, aux / 4).ok()?;
        be.put(w, &buf, aux / 4 + COEFF).ok()?;
        let aux = buf.addr() + aux as u64;
        // The normed rows: read back after the projections, or only their input.
        let nrm = if rows { p.y.addr() + 4 * l.norm.start as u64 } else { p.x.addr() };
        be.ds_hc_collapse(xs, aux, p.x.addr(), NT, n).ok()?;
        be.ds_hc_rms(p.x.addr(), aux + 4 * COEFF as u64, nrm, NT, n, eps).ok()?;
        be.ds_hc_rms(xs, 0, scr.addr(), NT, 4 * n, eps).ok()?;
        be.gemm_dense(dev.tensor(mix.gpu?), NT, scr.addr(), 4 * n, p.y.addr(), mix.rows, 0).ok()?;
        for (i, (m, r)) in ms.iter().zip(&l.projections).enumerate() {
            be.gemm_dense(dev.tensor(m.gpu?), NT, nrm, n, p.y.addr() + 4 * r.start as u64, m.rows, same_x(i, ms)).ok()?;
        }
        trip();
        // The readback area: the chunk's own slot with one chunk, a separate area after the slots with several.
        let at = if self.group > 1 { self.group * 4 * NT * n } else { 0 };
        self.slab.with(&dev, d, at..at + l.norm.end, |out| read_into(be, &p.y, 0, out.len(), out))?;
        let out = &*self.slab.open(None, at..at + l.norm.end)?;
        Some((out[..COEFF].to_vec(), l.projections.iter().map(|r| out[r.clone()].to_vec()).collect(), &out[l.norm]))
    }

    /// `ops::hc_post` on every row in place: `y` the sublayer's output, already in `output` where None.
    pub(in crate::deepseek) fn post(&mut self, coeff: &[Hc], y: Option<&[f32]>) -> Option<()> {
        let dev = get()?.lock().ok()?;
        let (d, buf, at) = self.at(&dev, self.cur)?;
        let (p, aux) = (&dev.parts[d], at + sizes(self.n).0);
        if let Some(y) = y { p.be.put(y, &p.y, 0).ok()?; }
        p.be.put(&encode(coeff), &buf, aux / 4).ok()?;
        p.be.ds_hc_post(buf.addr() + at as u64, p.y.addr(), buf.addr() + aux as u64, NT, self.n).ok()
    }

    /// Bring every chunk's residuals to its host rows from wherever they are now (`rows[k]` are chunk k's rows), then
    /// free the buffers (`finish`): the host path takes over from here. None when a GPU's copy can't be read.
    pub(in crate::deepseek) fn drain(self, rows: &mut [&mut [Vec<f32>]]) -> Option<()> {
        let dev = get()?.lock().ok()?;
        self.drain_on(&dev, rows)
    }

    fn drain_on(mut self, dev: &Dev, rows: &mut [&mut [Vec<f32>]]) -> Option<()> {
        let n = self.n;
        for k in 0..self.group {
            if self.loc[k] == Loc::Rows { continue; }
            self.fetch(dev, k)?;
            for (x, v) in rows[k].iter_mut().zip(self.slot(Some(dev), k)?.chunks_exact(4 * n)) { x.copy_from_slice(v); }
            self.loc[k] = Loc::Rows;
        }
        self.finish_on(dev);
        Some(())
    }

    /// Free the buffers, then the pinned slab, before anything else allocates; a failed free is reported once.
    pub(in crate::deepseek) fn finish(self) {
        if let Some(Ok(dev)) = get().map(|d| d.lock()) { self.finish_on(&dev); }
    }

    /// `finish` on `dev`: true when every card's frees completed.
    fn finish_on(self, dev: &Dev) -> bool {
        let Body { cards, mut slab, .. } = self;
        let used: Vec<usize> = (0..cards.len()).filter(|&d| cards[d].is_some() || slab.busy == Some(d)).collect();
        drop(cards);
        let mut ok = true;
        // The slab goes last: a copy may still use it until the wait. After a failed one nobody knows, so it is kept (`Slab`).
        for d in used {
            match dev.parts[d].be.sync_freed() {
                Ok(()) => if slab.busy == Some(d) { slab.busy = None; }
                Err(e) => { cleanup_failed(d, &e); slab.busy = Some(d); ok = false; }
            }
        }
        ok
    }
}

/// A failed free of the resident buffers (a stream-ordered free that did not complete), reported once per process.
fn cleanup_failed(d: usize, e: &anyhow::Error) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| crate::say!("warning: DeepSeek resident prefill: freeing GPU {d}'s buffers failed: {e:#}"));
}

/// Whether the GEMM of hyper-connection matrix `m` quantizes its rows. The host path then holds its copy of them beside the
/// quantized ones, `side` does not: short of memory only one of the two would be refused, and round differently.
pub(in crate::deepseek) fn quantizes(m: &Mat) -> bool { get().and_then(|dev| dev.lock().ok()).is_some_and(|dev| quantizes_on(&dev, m)) }
fn quantizes_on(dev: &Dev, m: &Mat) -> bool { m.cols.is_multiple_of(128) && dev.part_of(m).is_some_and(|d| dev.parts[d].be.int8_gemm(m.ty)) }

/// Before a chunk's attention on GPU `d`: make what it will allocate, in the same order, so that a refusal leaves what the host
/// path would have by then. The key rows under `key` grow for `rows` rows as in `Dev::rows_on`, which then uploads all of them,
/// but without taking expert slots; then the scratch, and what the chain's kernels keep as they run (`Dev::prefill_chain`): the
/// quantized input of the query projection, on a large GPU the rows of a split attention, the quantized input of the output
/// projections. False when one is refused: the host path asks again without the residual buffer. `nr`: rope dimensions; `ns`:
/// the longest key list.
pub(in crate::deepseek) fn room_for_attention(d: usize, key: usize, rows: usize, chain: ([&Mat; 3], [usize; 3]), nr: usize, ns: usize) -> bool {
    get().and_then(|dev| dev.lock().ok()).is_some_and(|mut dev| room_on(&mut dev, d, key, rows, chain, nr, ns))
}
fn room_on(dev: &mut Dev, d: usize, key: usize, rows: usize, (ms, dims): ([&Mat; 3], [usize; 3]), nr: usize, ns: usize) -> bool {
    if dev.kv.get(&key).is_none_or(|(b, _)| b.len() < 2 * dims[1] * rows) {
        dev.kv.remove(&key);
        // The old buffer's memory is free for a larger one only after this wait.
        let be = &dev.parts[d].be;
        let Some(b) = be.sync_freed().ok().and_then(|_| be.alloc(2 * dims[1] * (rows + rows / 4).max(4096)).ok()) else { return false };
        dev.kv.insert(key, (b, 0));
        moved(4, 1);
    }
    let p = &dev.parts[d];
    let Ok(mut scr) = p.scr.lock() else { return false };
    let need = prefill_chain::layout([prefill_chain::activations(ms, dims), 0, 4 * NT * ns, 4 * NT, 4 * NT * nr], scr.len(), p.x.len()).0;
    let [q, a, out] = ms;
    let quantized = |m: &Mat| p.be.reserve_gemm_x(dev.tensor(m.gpu.unwrap()), NT).is_ok();
    prefill_chain::grow(p, &mut scr, need).is_some() && quantized(q)
        && p.be.mla_reserve(NT, dims[0], dims[1], dims[2], ns).is_ok()
        && quantized(a) && quantized(out)
}

/// `STRATA_DS_PROF`: microseconds of making the buffers in `input`, of queueing the copies in `settle` and of its waits; the
/// chunks that settled and the key rows that got a new buffer.
pub(in crate::deepseek) static MOVED: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
fn moved(i: usize, v: u128) { MOVED[i].fetch_add(v as u64, std::sync::atomic::Ordering::Relaxed); }

/// Per GPU: the expert slots (of the whole device), its attention scratch bytes and its free memory, before and after a
/// forward that kept its residuals on the GPUs (`STRATA_DS_PROF`). The scratch may have grown, and is kept. Fewer slots
/// mean that the key cache took their memory (`Dev::release`).
pub(in crate::deepseek) fn held() -> Vec<(usize, usize, usize)> {
    let Some(Ok(dev)) = get().map(|d| d.lock()) else { return vec![] };
    dev.parts.iter().map(|p| (dev.exs.len(), p.scr.lock().map_or(0, |s| s.len()), p.be.mem_info().map_or(0, |m| m.0))).collect()
}

#[cfg(test)]
#[path = "../../tests/common/ballast.rs"]
mod ballast;
#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek::ops::{hc_coeffs, hc_post};

    /// The widths `tests/deepseek_synthetic.rs::wide_model_fits_the_resident_scratch` reads from the wide synthetic
    /// model (q_a 128, kv 512, compressor kv and gate 512; 8 experts): at n_embd 512 both layers fit, at 256 the
    /// compressor layer does not, so `cuda_full_chunks` could never see a resident record. With 4 heads its attention
    /// scratch is too small for the residuals.
    #[test]
    fn synthetic_wide_model_fits() {
        let m = |rows, cols| Mat { data: &[], ty: GgmlType::F32, rows, cols, cpu: false, gpu: Some(0), scale: 1.0 };
        let (plain, compressor) = ([m(128, 512), m(512, 512)], [m(128, 512), m(512, 512), m(512, 512), m(512, 512)]);
        let (q, a, out) = (m(64 * 512, 128), m(512, 4096), m(512, 512));
        let fits = |n, first: &[Mat], heads| Body::fits(n, first, 8, ([&q, &a, &out], [heads, 576, 512]));
        assert!(fits(512, &plain, 64) && fits(512, &compressor, 64) && !fits(512, &plain, 3));
        assert!(fits(256, &plain, 64) && !fits(256, &compressor, 64));
    }

    /// `side`'s mix rows, the residuals and their inputs lie one after another in the scratch, up to its last byte; one byte
    /// less is refused.
    #[test]
    fn the_scratch_holds_the_mix_rows_and_the_residuals_apart() {
        for n in [N, W, 512, 5120, SCRATCH / NT] {
            let (xs, all) = sizes(n);
            assert_eq!((xs, all), (4 * NT * 4 * n, 4 * NT * 4 * n + 4 * (24 * NT + n)));
            assert_eq!((place(n, xs + all), place(n, xs + all - 1), place(n, usize::MAX), place(n, 0)), (Some(xs), None, Some(xs), None));
        }
        assert_eq!(sizes(5120), (41_943_040, 42_012_672));
        assert_eq!(place(usize::MAX / (32 * NT), usize::MAX), None, "no wrap");
    }

    #[test]
    fn quantized_input_is_reused_only_by_the_next_q8_projection() {
        let q = Mat { data: &[], ty: GgmlType::Q8_0, rows: 1280, cols: 5120, cpu: false, gpu: Some(0), scale: 1.0 };
        let kv = Mat { rows: 512, ..q };
        assert_eq!((same_x(0, &[q, kv]), same_x(1, &[q, kv]), same_x(2, &[q, kv, kv])), (0, SAME_X, 0));
        assert_eq!(same_x(1, &[q, Mat { cols: 2560, ..kv }]), 0);
        assert_eq!(same_x(1, &[q, Mat { ty: GgmlType::BF16, ..kv }]), 0);
    }

    #[test]
    fn coefficients_are_laid_out_as_the_kernels_read_them() {
        let hc: Vec<_> = (0..NT).map(|t| hc_coeffs(&[t as f32 * 0.01; 24], &[0.5; 3],
            &std::array::from_fn::<_, 24, _>(|j| j as f32 * 0.1 - 1.0), 1e-6, 20)).collect();
        let words = encode(&hc);
        assert_eq!(words.len(), COEFF);
        for (h, c) in hc.iter().zip(words.chunks_exact(24)) {
            // `ds_hc_post`: each column read whole, then written in place.
            let n = 65;
            let mut x: Vec<f32> = (0..4 * n).map(|i| i as f32 * 0.03 - 2.0).collect();
            let mut want = vec![0f32; 4 * n];
            hc_post(&vec![0.33; n], &x, h, &mut want);
            for j in 0..n {
                let old: [f32; 4] = std::array::from_fn(|s| x[s * n + j]);
                for d in 0..4 { x[d * n + j] = (0..4).fold(0.33 * c[4 + d], |v, s| v + old[s] * c[8 + d + 4 * s]); }
            }
            assert_eq!(h.pre, c[..4]);
            assert!(x.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn outputs_are_packed_and_checked_against_the_buffer() {
        for (widths, n) in [(vec![1280, 512], 0), (vec![1280, 512, 512, 512], 0), (vec![384], 5120)] {
            let total = NT * (24 + widths.iter().sum::<usize>() + n);
            assert!(total <= SCRATCH && Layout::new(widths.iter().copied(), n, total - 1).is_none());
            let l = Layout::new(widths.iter().copied(), n, total).unwrap();
            let mut at = COEFF;
            for (r, w) in l.projections.iter().zip(widths) {
                assert_eq!(*r, at..at + NT * w);
                at = r.end;
            }
            assert_eq!(l.norm, at..total);
        }
        for w in [0, usize::MAX, usize::MAX / NT] { assert!(Layout::new([w].into_iter(), 0, usize::MAX).is_none()); }
        assert!(Layout::new([384].into_iter(), usize::MAX, SCRATCH).is_none());
        assert!(Layout::new(std::iter::empty(), 0, SCRATCH).is_none());
    }

    fn part(index: usize, be: Box<dyn crate::backend::Backend>) -> Part {
        let empty = || Buf::new(0, 0, ());
        Part { index, be, ts: vec![], x: empty(), y: empty(), stage: empty(), bytes: 0, budget: 0, room: 0, device: 0, hits: 0,
            fills: 0, scr: std::sync::Mutex::new(empty()), slots: std::sync::Mutex::new(empty()), free_ts: Default::default(),
            arena: vec![], dense: None, acct: PartAcct::default() }
    }

    /// Three GPUs whose buffers keep what is copied in and out (`mem_stub`), their memory, their controls (GPU 0
    /// allocates the pinned slab) and the `sync_freed` counters.
    fn mem_dev() -> (Dev, Vec<crate::expert_cache::tests::Mem>, Vec<crate::expert_cache::tests::MemCtl>, Vec<std::sync::Arc<std::sync::atomic::AtomicUsize>>) {
        let freed: Vec<_> = (0..3).map(|_| std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0))).collect();
        let (mut parts, mut mems, mut ctls) = (vec![], vec![], vec![]);
        for f in &freed {
            let (be, mem, ctl) = crate::expert_cache::tests::mem_stub(f.clone());
            parts.push(part(parts.len(), be));
            mems.push(mem);
            ctls.push(ctl);
        }
        (Dev { parts, ..Dev::default() }, mems, ctls, freed)
    }

    /// A split short of memory: the GPU of each of its two layers and of their experts; the full chunks of the prompt, one
    /// with a short chunk after it; the key rows before it; which buffers are there already: the whole scratch or less, the
    /// staging slots, the quantized input; the rows a split attention keeps; the expert matrices each GPU has slots for, the
    /// layer visits before the prompt (0: the slots are still empty), the experts of a token, and whether each layer has a
    /// shared expert on its GPU that joins their batch.
    #[derive(Clone, Copy, Debug)]
    struct Rig { cards: [usize; 2], experts: [usize; 2], group: usize, keys: usize, scratch: bool, staging: bool, quantized: bool, split: usize,
        slots: [usize; 2], before: usize, k: usize, shared: bool }

    /// What a prompt did: for each layer and chunk whether it had the mix of its attention on the GPU, its key rows, its
    /// scratch, what the kernels keep, the mix of its experts' half, its experts in one batch and its experts on the GPUs at all; the slots lost, whether the replay ran, and the slots. And
    /// the bytes not in use on each GPU as each layer's experts begin.
    #[derive(Debug, PartialEq)]
    struct Outcome { had: Vec<bool>, lost: usize, replayed: bool, slots: Vec<(u32, usize, u64, f32)>, free: Vec<[usize; 2]> }

    /// Without the buffers, with them, and as they were first: held through the experts and nothing checked (the control).
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Run { Host, Resident, Unchecked }

    /// Experts a layer, the embedding and expert width, heads, the words of a key row; an expert matrix.
    const NE: usize = 16;
    const W: usize = 32;
    const HEADS: usize = 8;
    const ROW: usize = W + HEADS;
    const EX: usize = 4 * W * W;
    /// Bytes by which 3500 key rows' buffer grows when a second chunk of a layer comes (`Dev::rows_on`).
    const GROWN: usize = 2 * ROW * ((3500 + 2 * NT) * 5 / 4 - 3500 * 5 / 4);

    fn fill(mem: &crate::expert_cache::tests::Mem, buf: &Buf, at: std::ops::Range<usize>, v: u8) { mem.lock().unwrap().get_mut(&buf.addr()).unwrap()[at].fill(v); }
    fn bytes_at(mem: &crate::expert_cache::tests::Mem, buf: &Buf, at: std::ops::Range<usize>) -> Vec<u8> { mem.lock().unwrap()[&buf.addr()][at].to_vec() }

    /// A group of chunks through two layers in `forward`'s order, with `free[d]` bytes left on GPU `d`. The key rows, the
    /// scratch, the expert slots and the expert batch are asked of the functions a forward asks. Attention overwrites the
    /// whole scratch and `side` its mix rows. Each half of a layer adds 1 to its chunk's residuals, on the GPU or on the
    /// host. Also where the residuals left the GPUs and what was refused.
    fn prompt(rig: Rig, data: &[u8], free: [usize; 2], run: Run) -> (Outcome, Option<([usize; 2], &'static str)>) {
        use std::sync::atomic::Ordering::SeqCst;
        let stack = |i: usize| Mat { data: &data[i * NE * EX..(i + 1) * NE * EX], ty: GgmlType::F32, rows: NE * W, cols: W, cpu: false, gpu: None, scale: 1.0 };
        let layers = [[stack(0), stack(1), stack(2)], [stack(3), stack(4), stack(5)]];
        let (mut dev, mems, ctls, _) = mem_dev();
        dev.parts.truncate(2);
        dev.deepseek = true;
        for d in 0..2 {
            for (rows, cols, ty) in [(HEADS * W, W, GgmlType::Q8_0), (2 * W, 4 * W, GgmlType::Q8_0), (W, 2 * W, GgmlType::Q8_0), (24, 4 * W, GgmlType::F32)] { dev.parts[d].ts.push(GpuTensor::new(ty, rows, cols, Buf::new(0, 0, ()))); }
        }
        let dense = |d: usize, i: usize, rows, cols| Mat { data: &[], ty: GgmlType::F32, rows, cols, cpu: false, gpu: Some((d as u32) << SHIFT | i as u32), scale: 1.0 };
        let chain = |d: usize| [dense(d, 0, HEADS * W, W), dense(d, 1, 2 * W, 4 * W), dense(d, 2, W, 2 * W)];
        // The chain's own allocations after its key rows, in the order of `Dev::prefill_chain`: whether it had its scratch, and
        // what its kernels keep: the input of its query projection, the split attention's rows, the input of its output ones.
        let attention = |dev: &Dev, d: usize| {
            let p = &dev.parts[d];
            let mut scr = p.scr.lock().unwrap();
            let need = prefill_chain::layout([prefill_chain::activations(chain(d).each_ref(), [HEADS, ROW, W]), 0, 4 * NT * 100, 4 * NT, 4 * NT * 16], scr.len(), p.x.len()).0;
            let had = prefill_chain::grow(p, &mut scr, need).is_some();
            if had { fill(&mems[d], &scr, 0..scr.len(), 0x5A); }
            let [q, a, out] = chain(d).map(|m| m.gpu.unwrap());
            let gemm = |id| p.be.gemm_dense(dev.tensor(id), NT, 0, 0, 0, 0, 0).is_ok();
            [had, had && gemm(q) && p.be.mla_attn(0, 0, 0, 0, 0, NT, HEADS, ROW, W, 100, 100, 0, 0, 1.0).is_ok() && gemm(a) && gemm(out)]
        };
        for d in 0..2 {
            dev.parts[d].budget = rig.slots[d] * EX;
            // The shared input holds the experts' rows but not those of the hyper-connection mix, as at DeepSeek V4.1's width.
            let (x, y) = (dev.parts[d].be.alloc(1 << 17).unwrap(), dev.parts[d].be.alloc(1 << 20).unwrap());
            (dev.parts[d].x, dev.parts[d].y) = (x, y);
            ctls[d].split.store(rig.split, SeqCst);
            let p = &dev.parts[d];
            if rig.scratch && rig.quantized { assert_eq!(attention(&dev, d), [true; 2]); }
            else { *p.scr.lock().unwrap() = p.be.alloc(if rig.scratch { 4 * NT * HEADS * (ROW + W) } else { 1 << 19 }).unwrap(); }
            if rig.staging { *p.slots.lock().unwrap() = p.be.alloc(3 * SLOT).unwrap(); }
        }
        for (l, &d) in layers.iter().zip(&rig.experts) { dev.aff.insert(l[0].data.as_ptr() as usize, d); }
        let shared = rig.cards.map(|d| rig.shared.then(|| [0, 1, 2].map(|_| {
            dev.parts[d].budget += EX;
            Mat { gpu: dev.upload_on(d, &data[..EX], GgmlType::F32, W, W, 1.0), ..stack(0).expert_host(0, NE) }
        })));
        // Ten experts from `first` on, looked up as `routed` does: a refused upload once more, then staged.
        let visit = |dev: &mut Dev, il: usize, first: usize| -> Vec<[Mat; 3]> {
            let (before, mut victims) = (dev.now, Some(Victims::default()));
            (first..first + 10).map(|e| layers[il].map(|t| {
                let mut m = t.expert_host(e % NE, NE);
                for _ in 0..2 {
                    if m.gpu.is_some() { break; }
                    dev.group = Some((layers[il][0].data.as_ptr() as usize, 3 * NE * EX));
                    m.gpu = dev.expert_before(m.data, m.ty, m.rows, m.cols, 1.0, true, before, victims.as_mut(), false);
                }
                m.gpu.get_or_insert(STAGED);
                m
            })).collect()
        };
        for step in 0..rig.before { visit(&mut dev, step % 2, step); }
        // Every key row differs from the others.
        let kv: Vec<u8> = (0..(rig.keys + 4 * NT) * ROW).flat_map(|i| ((i * 40503 + i / ROW) as u16 | 1).to_le_bytes()).collect();
        for d in 0..2 { dev.rows_on(d, d, 0, &kv[..rig.keys * 2 * ROW], 2 * ROW).unwrap(); }
        for (p, (c, f)) in dev.parts.iter().zip(ctls.iter().zip(free)) { p.be.sync_freed().unwrap(); c.left.store(f, SeqCst); }

        let (saved, slots) = (Snapshot { slots: dev.exs.clone(), now: dev.now, lookups: dev.lookups }, dev.exs.len());
        let start = |k: usize| (0..NT).map(|t| (0..4 * W).map(|j| (k * 100_000 + t * 128 + j) as f32).collect()).collect::<Vec<Vec<f32>>>();
        let mut xs: Vec<Vec<Vec<f32>>> = (0..rig.group).map(start).collect();
        let mut body = if run == Run::Host { None } else { Body::new_on(&dev, W, rig.group) };
        let (mut left, mut had, mut free_at) = (None, vec![], vec![]);
        let (mut keys, mut order) = ([rig.keys; 2], vec![vec![]; 2 * rig.group]);
        let (all, tail) = (sizes(W).1, 2 * sizes(W).0 + 4 * (COEFF + W));
        for (il, k) in [0, 1].into_iter().flat_map(|il| (0..rig.group).map(move |k| (il, k))) {
            let d = rig.cards[il];
            let refused = body.as_mut().and_then(|b| {
                b.leave_on(Some(&dev), k, d, false, &mut xs[k]).unwrap();
                // The control's one buffer per GPU serves chunk after chunk.
                if b.cards[d].take().is_some() { dev.parts[d].be.sync_freed().unwrap(); }
                if b.input_on(&dev, d, &xs[k]).is_none() { return Some("buffer"); }
                let (slots, ok) = (dev.exs.len(), run == Run::Unchecked || room_on(&mut dev, d, d, keys[d] + NT, (chain(d).each_ref(), [HEADS, ROW, W]), 16, 100));
                assert_eq!(dev.exs.len(), slots, "no expert slot goes while the buffer is held");
                (!ok).then(|| if !dev.kv.contains_key(&d) { "key rows" } else if dev.parts[d].scr.lock().unwrap().len() == 0 { "scratch" } else { "kept by the kernels" })
            });
            if let Some(why) = refused {
                left = Some(([il, k], why));
                body.take().unwrap().drain_on(&dev, &mut xs.iter_mut().map(|x| x.as_mut_slice()).collect::<Vec<_>>()).unwrap();
            }
            // `hc_mix` of the host path: 512 rows of the four streams in, 24 values a row out, in buffers of its own. `side`
            // makes none.
            let mix = |dev: &Dev| dev.rows(&dense(d, 3, 24, 4 * W), &[&[0.0; 4 * W][..]; NT]).is_some();
            had.push(body.is_some() || mix(&dev));
            keys[d] += NT;
            let rows = &kv[..keys[d] * 2 * ROW];
            had.push(dev.rows_on(d, d, keys[d] - NT, rows, 2 * ROW).is_some_and(|at| mems[d].lock().unwrap()[&at][..rows.len()] == *rows));
            had.extend(attention(&dev, d));
            // The residuals: attention's half on their own buffer, then in the scratch behind the mix rows of `side`.
            let grow = |b: &Body, x: &mut [Vec<f32>]| match b.at(&dev, k) {
                Some((d, buf, at)) => layer_on(&mems[d], &buf, at, W),
                None => for v in x.iter_mut().flatten() { *v += 1.0; }
            };
            match &mut body {
                Some(b) => {
                    grow(b, &mut xs[k]);
                    if run == Run::Resident {
                        b.settle_on(&dev).expect("the chain ran, so the scratch is large enough");
                        assert!(b.cards.iter().all(|c| c.is_none()) && ctls[d].late.load(SeqCst) == 0, "all of it is back with the driver");
                        fill(&mems[d], &dev.parts[d].scr.lock().unwrap(), 0..sizes(W).0, 0xA5);
                    }
                }
                None => for v in xs[k].iter_mut().flatten() { *v += 1.0; }
            }
            had.push(body.is_some() || mix(&dev));
            free_at.push([0, 1].map(|d| ctls[d].left.load(SeqCst) + ctls[d].late.load(SeqCst)));
            let scr = dev.parts[d].scr.lock().unwrap().clone();
            let around = (scr.len() > tail).then(|| bytes_at(&mems[d], &scr, tail..scr.len()));
            let first = 6 + 3 * k;
            order[2 * k + il] = (first..first + 10).map(|e| e % NE).collect();
            let mut mats = visit(&mut dev, il, first);
            mats.extend(shared[il]);
            let col = |i: usize| mats.iter().map(|m| m[i]).collect::<Vec<_>>();
            let mut pairs: Vec<Vec<_>> = (0..10).map(|e| (0..NT).flat_map(|t| (0..rig.k).filter(move |s| (t + s) % 10 == e).map(move |s| (t, s, 0.5))).collect()).collect();
            if rig.shared { pairs.push((0..NT).map(|t| (t, rig.k, 1.0)).collect()); }
            let batch = dev.swiglu_chunk(&col(0), &col(1), &col(2), &pairs, &vec![0.0; NT * W], rig.k + usize::from(rig.shared), 1.0).is_some();
            // Else, as when copies are on both GPUs, one matrix at a time (`swiglu_rows`).
            had.extend([batch, batch || mats.iter().flatten().all(|m| dev.rows(m, &[&[0.0; W][..]; 8]).is_some())]);
            match &mut body {
                Some(b) => {
                    let (d, buf, at) = b.at(&dev, k).unwrap();
                    layer_on(&mems[d], &buf, at, W);
                    if run == Run::Resident { assert_eq!(around, (scr.len() > tail).then(|| bytes_at(&mems[d], &scr, tail..scr.len())), "nothing written behind the residuals"); }
                    // With several chunks each is parked; a single one leaves the GPU only for a short chunk's layer.
                    if rig.group > 1 || run == Run::Unchecked { b.fetch(&dev, k).unwrap(); }
                }
                None => for v in xs[k].iter_mut().flatten() { *v += 1.0; }
            }
            if rig.group == 1 && il == 0 && rig.keys > 0 && let Some(b) = &mut body {
                b.fetch(&dev, 0).unwrap();
                attention(&dev, d);
            }
            assert!(run != Run::Resident || all <= tail);
        }
        if let Some(b) = body { b.drain_on(&dev, &mut xs.iter_mut().map(|x| x.as_mut_slice()).collect::<Vec<_>>()).unwrap(); }
        for (k, x) in xs.iter().enumerate() {
            assert!(x.iter().flatten().zip(start(k).iter().flatten()).all(|(a, b)| *a == b + 4.0), "chunk {k} went through both halves of both layers once");
        }
        let lost = slots.saturating_sub(dev.exs.len());
        let replayed = replay_order(&mut dev, saved, &layers, NE, &order);
        if replayed { materialize(&mut dev, &layers, NE); }
        assert!(dev.pending.is_empty());
        for &(id, key, ..) in &dev.exs {
            let i = (key - data.as_ptr() as usize) / EX;
            assert!(mems[gpu_of(id)].lock().unwrap()[&dev.tensor(id).ptr].iter().all(|&b| b == i as u8 + 1), "slot {id:#x} holds expert matrix {i}");
        }
        (Outcome { had, lost, replayed, slots: dev.exs.clone(), free: free_at }, left)
    }

    /// What a chunk's attention makes, against the real `Dev::rows` and `Dev::prefill_chain` at DeepSeek V4.1's shapes, with the
    /// attention split on one GPU and not on the other: cold, or after a warm-up of 511 rows. At every amount of free memory a
    /// chunk that asked first (`room_on`) and was refused ends as one that never asked: its first projection, its chain, the
    /// attention that takes over when the chain is refused, and the bytes left.
    #[test]
    fn what_attention_makes_follows_the_real_chain() {
        use std::sync::atomic::Ordering::SeqCst;
        const MB: usize = 1 << 20;
        let (n, heads, hd, nr, ql, groups, rank) = (5120, 64, 512, 64, 1280, 8, 1024);
        let (w, ns) = (hd + heads, 256);
        let (split, wide) = (|rows: usize| 2 * rows * heads * (hd + 2) * 4, |rows: usize| rows * rank * groups * 11 / 8);
        let run = |asks: bool, d: usize, ty: GgmlType, warm: bool, free: usize| {
            let (mut dev, _, ctl, _) = mem_dev();
            let p = &mut dev.parts[d];
            let mut tensor = |rows, cols| {
                p.ts.push(GpuTensor::new(ty, rows, cols, Buf::new(1, 0, ())));
                Mat { data: &[], ty, rows, cols, cpu: false, gpu: Some((d as u32) << SHIFT | (p.ts.len() - 1) as u32), scale: 1.0 }
            };
            let (first, q, a, out) = (tensor(ql, n), tensor(heads * hd, ql), tensor(rank, heads * hd / groups), tensor(n, rank * groups));
            let chain = ([&q, &a, &out], [heads, w, hd]);
            (p.x, p.y) = (p.be.alloc(4 * NT * n).unwrap(), p.be.alloc(4 * NT * n).unwrap());
            *p.scr.lock().unwrap() = p.be.alloc(prefill_chain::activations(chain.0, chain.1)).unwrap();
            let kv = vec![0u16; NT * w];
            dev.rows_on(d, 9, 0, bytes_of(&kv), 2 * w).unwrap();
            let be = |dev: &Dev, rows: usize| {
                ctl[d].split.store(if d == 0 { split(rows) } else { 0 }, SeqCst);
                dev.parts[d].be.mla_attn(0, 0, 0, 0, 0, rows, heads, w, hd, ns, ns, 0, 0, 1.0).is_ok()
            };
            if warm { assert!(be(&dev, NT - 1) && dev.parts[d].be.gemm_dense(dev.tensor(out.gpu.unwrap()), NT - 1, 0, 0, 0, 0, 0).is_ok()); }
            dev.parts[d].be.sync_freed().unwrap();
            ctl[d].split.store(if d == 0 { split(NT) } else { 0 }, SeqCst);
            ctl[d].left.store(free, SeqCst);
            let stays = asks && dev.parts[d].be.alloc(sizes(n).1).is_ok_and(|held| {
                let stays = room_on(&mut dev, d, 9, NT, chain, nr, ns);
                drop(held);
                dev.parts[d].be.sync_freed().unwrap();
                stays
            });
            let qr = dev.rows(&first, &vec![&[0.0; 5120][..]; NT]);
            let ok = qr.as_ref().is_some_and(|qr| dev.prefill_chain(d, 9, NT, &kv, &vec![0; NT * ns], ns, &vec![ns as i32; NT], qr, q, &vec![a; groups], out,
                &vec![0.0; NT * nr], nr, heads, hd, w, hd, None).is_some());
            let took_over = ok || be(&dev, NT);
            (stays, (qr.is_some(), ok, took_over, ctl[d].left.load(SeqCst) + ctl[d].late.load(SeqCst)))
        };
        let (mut kept, mut refused, mut outcomes) = (0, 0, std::collections::BTreeSet::new());
        for (d, ty, warm) in [(0, GgmlType::Q5K), (0, GgmlType::F32), (1, GgmlType::Q5K)].into_iter().flat_map(|(d, ty)| [(d, ty, false), (d, ty, true)]) {
            // Around what the split rows and the widest input need, alone, together and beside the old ones; and 133 MiB, which holds
            // the split rows with the first projection's input but not with the widest.
            let mut frees = std::collections::BTreeSet::from([0, 133 * MB, 200 * MB, 400 * MB]);
            for base in [split(NT), split(NT) + wide(NT), split(NT) + wide(NT) - wide(NT - 1), split(NT) + NT * n * 11 / 8, wide(NT), sizes(n).1] {
                for more in [0, sizes(n).1] { frees.extend([base + more - 1, base + more, base + more + MB]); }
            }
            for free in frees {
                let ((_, host), (stays, asked)) = (run(false, d, ty, warm, free), run(true, d, ty, warm, free));
                assert_eq!(asked, host, "part {d}, {ty:?}, warm {warm}, {free} bytes free: first projection, chain, attention on the GPU, bytes left");
                if stays { kept += 1; assert!(host.1, "stays where the chain runs"); } else { refused += 1; }
                outcomes.insert((host.0, host.1, host.2));
            }
        }
        eprintln!("asked and stayed {kept}, asked and refused {refused}; first projection, chain, attention on the GPU: {outcomes:?}");
        assert!(kept > 0 && refused > 0 && outcomes.len() >= 3, "{kept} {refused} {outcomes:?}");
    }

    /// A chunk in the scratch whose scratch is gone, or is another GPU's, is on no GPU and in no slot: `input` refuses rather than
    /// take the old rows in its slot, and `drain`, which has nothing to give back, says so.
    #[test]
    fn a_lost_scratch_is_never_replaced_by_the_old_slot() {
        for elsewhere in [false, true] {
            let (dev, mems, ctls) = small_dev(1 << 20);
            let mut body = Body::new_on(&dev, N, 1).unwrap();
            let mut x = rows(0);
            one(&mut body, &dev, &mems, &ctls, &mut x, 0, 0, Stop::Scratch);
            assert_eq!(body.loc[0], Loc::Scratch(0));
            if !elsewhere { *dev.parts[0].scr.lock().unwrap() = Buf::new(0, 0, ()); }
            assert!(body.input_on(&dev, usize::from(elsewhere), &x).is_none() && body.loc[0] == Loc::Scratch(0));
            assert_eq!(body.drain_on(&dev, &mut [x.as_mut_slice()]).is_some(), elsewhere);
            // From the right GPU it comes back as it was: one layer on.
            if elsewhere { assert!(x.iter().flatten().zip(rows(0).iter().flatten()).all(|(a, b)| *a == b + 1.0)); }
        }
    }

    fn experts_data() -> Vec<u8> { (0..6 * NE * EX).map(|i| (i / EX) as u8 + 1).collect() }
    const FULL: Rig = Rig { cards: [0, 1], experts: [0, 1], group: 2, keys: 3500, scratch: true, staging: true, quantized: true, split: 0, slots: [12; 2], before: 6, k: 1, shared: false };

    /// Whatever is free, on one GPU, the other or both: a prompt with the residuals on the GPUs has every buffer, slot and
    /// replay that it has without them, and as many bytes are free when each layer's experts begin. The key rows grow in the
    /// middle of the group, or the scratch, what the kernels keep, the staging slots or the expert slots are made in it, on
    /// the layer's GPU or on the one that has its experts. The control goes wrong in each case.
    #[test]
    fn short_of_memory_the_residuals_cost_nothing() {
        let data = experts_data();
        let (keys, new_keys) = (GROWN, 2 * ROW * ((3500 + 2 * NT) * 5 / 4));
        // As at DeepSeek V4.1's width on a large GPU, the split attention needs more than the residuals' buffer: else a refusal
        // always comes before what the order of the two could change.
        let (scratch, quantized, split) = (4 * NT * HEADS * (ROW + W), NT * 4 * W * 11 / 8, 2 * sizes(W).1);
        let mut reached = std::collections::BTreeSet::new();
        for (name, rig, sizes_in_play) in [
            ("key rows", FULL, &[keys, new_keys][..]),
            ("one chunk, then a short one", Rig { group: 1, keys: 4000, ..FULL }, &[keys, new_keys]),
            ("one chunk that stays", Rig { group: 1, keys: 0, cards: [1, 1], ..FULL }, &[]),
            ("scratch, larger results", Rig { keys: 0, scratch: false, k: 2, ..FULL }, &[scratch, scratch - (1 << 19), quantized]),
            ("quantized input", Rig { keys: 0, quantized: false, ..FULL }, &[quantized]),
            ("split attention", Rig { keys: 0, quantized: false, split, ..FULL }, &[quantized, split]),
            ("staging slots, experts cached on GPU 1", Rig { keys: 0, staging: false, slots: [0, 12], ..FULL }, &[3 * SLOT]),
            ("empty expert slots", Rig { keys: 0, before: 0, ..FULL }, &[12 * EX]),
            ("expert slots that never fill", Rig { keys: 0, before: 0, slots: [6 * NE; 2], ..FULL }, &[30 * EX]),
            ("all of them", Rig { scratch: false, staging: false, quantized: false, split, before: 0, ..FULL }, &[keys, scratch, quantized, split]),
            ("all experts on GPU 0", Rig { experts: [0, 0], slots: [12, 0], ..FULL }, &[keys]),
            ("both layers on GPU 0, experts on GPU 1", Rig { cards: [0, 0], experts: [1, 1], ..FULL }, &[keys]),
            ("shared experts, all on GPU 1", Rig { cards: [1, 1], experts: [1, 1], slots: [0, 12], shared: true, ..FULL }, &[keys]),
        ] {
            let t = std::time::Instant::now();
            let result = 4 * (NT * W + NT * (rig.k + usize::from(rig.shared)) * 3 * W);
            // Every sum of the sizes in play and one byte less, then even steps past all of them. The residuals' buffer also
            // ends inside its last part, the per-token inputs.
            let sums: Vec<usize> = [sizes(W).1, result].iter().chain(sizes_in_play).copied().collect();
            let mut frees = std::collections::BTreeSet::from([sizes(W).1 - 2 * COEFF, sizes(W).0]);
            for pick in 0..1usize << sums.len() {
                let sum: usize = sums.iter().enumerate().filter(|(i, _)| pick >> i & 1 == 1).map(|(_, n)| n).sum();
                frees.extend([sum.saturating_sub(1), sum]);
            }
            let top: usize = sums.iter().filter(|&&n| n < SLOT).sum();
            for base in [0, 3 * SLOT] { if base == 0 || !rig.staging { frees.extend((0..top + top / 8).step_by(top / 10).map(|f| base + f)); } }
            let (mut stayed, mut left, mut wrong) = (0, 0, 0);
            let (plenty, at) = prompt(rig, &data, [usize::MAX / 2; 2], Run::Resident);
            assert!(plenty.had.chunks(7).all(|h| h[..5].iter().all(|&h| h) && h[6]) && plenty.had.chunks(7).any(|h| h[5]) && plenty.replayed == (rig.before > 0) && at.is_none(), "{name}: {plenty:?}");
            for &f in &frees {
                for free in [[f, usize::MAX / 2], [usize::MAX / 2, f], [f, f]] {
                    let (host, _) = prompt(rig, &data, free, Run::Host);
                    let (resident, at) = prompt(rig, &data, free, Run::Resident);
                    assert_eq!(resident, host, "{name}: {free:?} bytes free, the residuals left at {at:?}");
                    match at { None => stayed += 1, Some((at, why)) => { left += 1; reached.insert((why, at)); } }
                    let (control, _) = prompt(rig, &data, free, Run::Unchecked);
                    wrong += usize::from((control.had, control.lost, control.replayed) != (host.had, host.lost, host.replayed));
                }
            }
            eprintln!("{name}: {:.1?} {} amounts of free memory; the residuals stayed in {stayed} prompts and left in {left}; the control differs in {wrong}", t.elapsed(), frees.len());
            assert!(stayed > 0 && left > 0 && wrong > 0, "{name}: {stayed} {left} {wrong}");
        }
        eprintln!("left at {reached:?}");
        for why in ["buffer", "key rows", "scratch", "kept by the kernels"] { assert!(reached.iter().any(|r| r.0 == why), "{why}: {reached:?}"); }
        for at in [[0, 0], [0, 1], [1, 0], [1, 1]] { assert!(reached.iter().any(|r| r.1 == at), "{at:?}: {reached:?}"); }
    }

    /// The case that held the change back: one byte less than the residuals' buffer and the grown key rows need together.
    #[test]
    fn a_byte_short_of_both_the_key_rows_win() {
        let data = experts_data();
        let run = |r| prompt(FULL, &data, [sizes(W).1 + GROWN - 1, usize::MAX / 2], r);
        let ((host, _), (resident, at), (control, _)) = (run(Run::Host), run(Run::Resident), run(Run::Unchecked));
        assert!(host.replayed && host.lost == 0 && resident == host && at.is_some());
        assert!(!control.replayed && control.lost > 0);
    }

    /// Key rows whose new buffer is refused leave no entry, and the old buffer is gone. The next `rows_on` uploads every row;
    /// the one after it only what was added. One that is had here is recorded with no row uploaded.
    #[test]
    fn refused_key_rows_start_over_and_then_append() {
        use std::sync::atomic::Ordering::SeqCst;
        let (mut dev, mems, ctls, _) = mem_dev();
        for (rows, cols) in [(8, 4), (4, 8), (4, 8)] { dev.parts[0].ts.push(GpuTensor::new(GgmlType::F32, rows, cols, Buf::new(0, 0, ()))); }
        let dense = |i, rows, cols| Mat { data: &[], ty: GgmlType::F32, rows, cols, cpu: false, gpu: Some(i), scale: 1.0 };
        let (q, a, out) = (dense(0, 8, 4), dense(1, 4, 8), dense(2, 4, 8));
        let kv: Vec<u8> = (0..7000 * 8u32).map(|i| (i % 251) as u8 + 1).collect();
        let room = |dev: &mut Dev, rows| room_on(dev, 0, 9, rows, ([&q, &a, &out], [1, 4, 4]), 2, 1);
        let on_card = |dev: &Dev, rows: usize| { let (b, sent) = &dev.kv[&9]; (bytes_at(&mems[0], b, 0..8 * rows) == kv[..8 * rows], *sent) };
        dev.rows_on(0, 9, 0, &kv[..8 * 4000], 8).unwrap();
        assert!(room(&mut dev, 4400) && on_card(&dev, 4000) == (true, 4000), "room in the buffer: nothing is touched");
        dev.parts[0].be.sync_freed().unwrap();
        ctls[0].left.store(8 * 1000, SeqCst);
        assert!(!room(&mut dev, 5001) && !dev.kv.contains_key(&9), "refused");
        assert_eq!(ctls[0].left.load(SeqCst), 8 * 1000 + 8 * 5000, "the old buffer is back");
        ctls[0].left.store(1 << 20, SeqCst);
        dev.rows_on(0, 9, 4000, &kv[..8 * 5001], 8).unwrap();
        assert_eq!(on_card(&dev, 5001), (true, 5001), "every row again, not only those from 4000 on");
        let b = dev.kv[&9].0.clone();
        fill(&mems[0], &b, 0..8 * 5001, 0);
        dev.rows_on(0, 9, 5001, &kv[..8 * 5100], 8).unwrap();
        assert!(bytes_at(&mems[0], &b, 0..8 * 5001).iter().all(|&v| v == 0) && bytes_at(&mems[0], &b, 8 * 5001..8 * 5100) == kv[8 * 5001..8 * 5100], "only the new rows");
        assert!(room(&mut dev, 6900) && dev.kv[&9].1 == 0, "a new buffer has no rows yet");
        dev.rows_on(0, 9, 5100, &kv[..8 * 6900], 8).unwrap();
        assert_eq!(on_card(&dev, 6900), (true, 6900));
    }

    /// Stand-in for a layer's GPU work: every residual of a chunk of width `n` at `at` in `buf` grows by 1.
    fn layer_on(mem: &crate::expert_cache::tests::Mem, buf: &Buf, at: usize, n: usize) {
        let mut m = mem.lock().unwrap();
        for w in m.get_mut(&buf.addr()).unwrap()[at..at + sizes(n).0].chunks_exact_mut(4) {
            let v = f32::from_le_bytes(w.try_into().unwrap()) + 1.0;
            w.copy_from_slice(&v.to_le_bytes());
        }
    }

    const N: usize = 4;
    /// Layers' GPUs as a split puts them (each GPU's layers in a row) and the Engram layers.
    const CARDS: [usize; 6] = [0, 0, 1, 1, 2, 2];
    const ENGRAM: [bool; 6] = [false, false, true, false, false, true];

    fn rows(k: usize) -> Vec<Vec<f32>> {
        (0..NT).map(|t| (0..4 * N).map(|j| (k * 100_000 + t * 16 + j) as f32).collect()).collect()
    }

    /// Three GPUs whose scratch is exactly as large as the residuals need, with nothing else left but `free` bytes.
    fn small_dev(free: usize) -> (Dev, Vec<crate::expert_cache::tests::Mem>, Vec<crate::expert_cache::tests::MemCtl>) {
        let (dev, mems, ctls, _) = mem_dev();
        for (p, c) in dev.parts.iter().zip(&ctls) {
            *p.scr.lock().unwrap() = p.be.alloc(sizes(N).0 + sizes(N).1).unwrap();
            c.left.store(free, std::sync::atomic::Ordering::SeqCst);
        }
        (dev, mems, ctls)
    }

    /// How far a chunk's layer goes: its buffer refused; in its buffer, before the attention; after it, with a scratch that
    /// is a byte too small; in the scratch; done.
    #[derive(Clone, Copy, Debug, PartialEq, PartialOrd)]
    enum Stop { Refused, Input, After, Scratch, Done }

    /// Chunk `k`'s layer `il` as `forward` runs it, up to `stop`: Engram adds 0.5 on the host rows; the layer adds 1 on the
    /// GPU, attention overwrites the scratch and `side` its mix rows; with several chunks each is parked after its layer.
    fn one(body: &mut Body, dev: &Dev, mems: &[crate::expert_cache::tests::Mem], ctls: &[crate::expert_cache::tests::MemCtl], x: &mut [Vec<f32>], il: usize, k: usize, stop: Stop) {
        use std::sync::atomic::Ordering::SeqCst;
        let (d, p) = (CARDS[il], &dev.parts[CARDS[il]]);
        body.leave_on(Some(dev), k, d, ENGRAM[il], x).unwrap();
        if ENGRAM[il] {
            assert_eq!(body.loc[k], Loc::Rows, "Engram works on the host rows");
            for v in x.iter_mut().flatten() { *v += 0.5; }
        }
        if stop == Stop::Refused { ctls[d].left.store(sizes(N).1 - 1, SeqCst); }
        assert_eq!(body.input_on(dev, d, x).is_some(), stop != Stop::Refused);
        if stop <= Stop::Input { return; }
        let scr = p.scr.lock().unwrap().clone();
        fill(&mems[d], &scr, 0..scr.len(), 0x5A);
        let (_, buf, at) = body.at(dev, k).unwrap();
        layer_on(&mems[d], &buf, at, N);
        drop(buf);
        if stop == Stop::After { *p.scr.lock().unwrap() = p.be.alloc(scr.len() - 1).unwrap(); }
        assert_eq!(body.settle_on(dev).is_some(), stop != Stop::After);
        if stop == Stop::After { return; }
        assert!(ctls.iter().all(|c| (c.left.load(SeqCst), c.late.load(SeqCst)) == (1 << 20, 0)), "nothing held on any GPU while the experts run");
        fill(&mems[d], &scr, 0..sizes(N).0, 0xA5);
        if stop == Stop::Done && body.group > 1 { body.fetch(dev, k).unwrap(); }
    }

    /// One, two, four and eight chunks through six layers on three GPUs with two Engram layers: each chunk comes back
    /// with its own values plus exactly its six layers and two Engram additions, so no slot, GPU buffer or `side`
    /// readback area was shared by two chunks. With the smallest scratch that is enough.
    #[test]
    fn group_chunks_round_trip_through_their_own_slots() {
        for group in [1, 2, 4, 8] {
            let (dev, mems, ctls) = small_dev(1 << 20);
            let mut body = Body::new_on(&dev, N, group).unwrap();
            assert_eq!(body.slab.mem.f32s().len(), Body::slab_len(N, group));
            let mut xs: Vec<_> = (0..group).map(rows).collect();
            for il in 0..CARDS.len() { for (k, x) in xs.iter_mut().enumerate() { one(&mut body, &dev, &mems, &ctls, x, il, k, Stop::Done); } }
            // With one chunk it is still on the last GPU; with several each is parked.
            assert!(body.loc.iter().all(|&l| l == if group == 1 { Loc::Scratch(2) } else { Loc::Slab }));
            let mut rs: Vec<&mut [Vec<f32>]> = xs.iter_mut().map(|x| x.as_mut_slice()).collect();
            assert!(body.drain_on(&dev, &mut rs).is_some());
            for (k, x) in xs.iter().enumerate() {
                for (a, b) in x.iter().flatten().zip(rows(k).iter().flatten()) { assert_eq!(*a, *b + 6.0 + 2.0 * 0.5, "group {group} chunk {k}"); }
            }
        }
    }

    /// A refusal partway through a group, in every layer (the first, those after a change of GPU, the last) and at the first,
    /// a middle and the last chunk: the buffer, before it moved anything (`Short::Layer`); what the attention needs, after;
    /// the move into the scratch, after the attention; or a step after that (`Short::Ffn`). Every chunk drains from its own
    /// current copy: earlier chunks have finished the layer, later ones the layer before.
    #[test]
    fn a_refusal_mid_group_drains_every_chunk_from_its_own_copy() {
        use std::sync::atomic::Ordering::SeqCst;
        let stops = [Stop::Refused, Stop::Input, Stop::After, Stop::Scratch];
        for (group, layer, stop) in [1, 2, 4, 8].into_iter().flat_map(|g| (0..6).flat_map(move |l| stops.map(|s| (g, l, s)))) {
            for last in [0, group / 2, group - 1] {
                let (dev, mems, ctls) = small_dev(1 << 20);
                let mut body = Body::new_on(&dev, N, group).unwrap();
                let mut xs: Vec<_> = (0..group).map(rows).collect();
                for il in 0..layer { for (k, x) in xs.iter_mut().enumerate() { one(&mut body, &dev, &mems, &ctls, x, il, k, Stop::Done); } }
                for (k, x) in xs.iter_mut().enumerate().take(last) { one(&mut body, &dev, &mems, &ctls, x, layer, k, Stop::Done); }
                one(&mut body, &dev, &mems, &ctls, &mut xs[last], layer, last, stop);
                let mut rs: Vec<&mut [Vec<f32>]> = xs.iter_mut().map(|x| x.as_mut_slice()).collect();
                assert!(body.drain_on(&dev, &mut rs).is_some());
                assert!(ctls.iter().all(|c| c.late.load(SeqCst) == 0), "waited for");
                for (k, x) in xs.iter().enumerate() {
                    let engrams = ENGRAM[..layer + usize::from(k <= last)].iter().filter(|&&e| e).count();
                    let want = (layer + usize::from(k < last || (k == last && stop >= Stop::After))) as f32 + 0.5 * engrams as f32;
                    for (a, b) in x.iter().flatten().zip(rows(k).iter().flatten()) {
                        assert_eq!(*a, *b + want, "group {group} {stop:?} at layer {layer} chunk {last}: chunk {k}");
                    }
                }
            }
        }
    }

    /// A group with a short last chunk behind it, handed over in the middle: the short chunk's rows, one more slice than the
    /// group has chunks, stay as they are, and every full chunk is back in its own.
    #[test]
    fn a_hand_over_leaves_a_short_last_chunk_alone() {
        for (group, at, stop) in [(2, 1, Stop::Refused), (4, 2, Stop::Input), (8, 5, Stop::After), (8, 7, Stop::Scratch)] {
            let (dev, mems, ctls) = small_dev(1 << 20);
            let mut body = Body::new_on(&dev, N, group).unwrap();
            let mut xs: Vec<_> = (0..group).map(rows).collect();
            for (k, x) in xs.iter_mut().enumerate().take(at) { one(&mut body, &dev, &mems, &ctls, x, 0, k, Stop::Done); }
            one(&mut body, &dev, &mems, &ctls, &mut xs[at], 0, at, stop);
            xs.push(rows(group)[..100].to_vec());
            let tail = xs[group].clone();
            // `forward` cuts the host rows of the whole batch in chunks of 512: the last is the short one.
            let mut all: Vec<Vec<f32>> = xs.into_iter().flatten().collect();
            assert!(body.drain_on(&dev, &mut all.chunks_mut(NT).collect::<Vec<_>>()).is_some());
            assert_eq!(all[group * NT..], tail);
            for k in 0..group {
                let want = f32::from(u8::from(k < at || k == at && stop >= Stop::After));
                assert!(all[k * NT..][..NT].iter().flatten().zip(rows(k).iter().flatten()).all(|(a, b)| *a == b + want), "group {group} {stop:?}: chunk {k}");
            }
        }
    }

    /// The pinned slab: refused, so no GPU buffer is allocated and the host path runs; and given back by `finish` and
    /// by `drain` (before the caller replays the expert order or decodes).
    #[test]
    fn the_group_slab_is_refused_cleanly_and_freed_by_finish() {
        use std::sync::atomic::Ordering::SeqCst;
        let (dev, _, ctl) = small_dev(1 << 20);
        ctl[0].slab_fail.store(true, SeqCst);
        assert!(Body::new_on(&dev, N, 8).is_none());
        ctl[0].slab_fail.store(false, SeqCst);
        let mut body = Body::new_on(&dev, N, 8).unwrap();
        assert_eq!(ctl[0].slabs_dropped.load(SeqCst), 0);
        body.input_on(&dev, 1, &rows(0)).unwrap();
        assert!(ctl[1].left.load(SeqCst) < 1 << 20 && body.finish_on(&dev));
        assert_eq!((ctl[0].slabs_dropped.load(SeqCst), ctl[1].left.load(SeqCst)), (1, 1 << 20), "finish gives the slab and a buffer back");
        let body = Body::new_on(&dev, N, 8).unwrap();
        let mut xs: Vec<_> = (0..8).map(rows).collect();
        let mut rs: Vec<&mut [Vec<f32>]> = xs.iter_mut().map(|x| x.as_mut_slice()).collect();
        assert!(body.drain_on(&dev, &mut rs).is_some());
        assert_eq!(ctl[0].slabs_dropped.load(SeqCst), 2, "drain gives the slab back too");
    }

    /// At most `MAX_CHUNKS` chunks: 16 are had, 17 take the host path.
    #[test]
    fn a_group_over_sixteen_chunks_is_refused() {
        use std::sync::atomic::Ordering::SeqCst;
        let (dev, _, ctl, _) = mem_dev();
        assert_eq!(MAX_CHUNKS, 16);
        let mut body = Body::new_on(&dev, N, 16).expect("sixteen chunks");
        assert_eq!(body.slab.mem.f32s().len(), 16 * 4 * NT * N + SCRATCH.min(4 * NT * N));
        assert!(body.finish_on(&dev));
        assert!(Body::new_on(&dev, N, 17).is_none());
        assert_eq!(ctl[0].slabs_dropped.load(SeqCst), 1, "no slab for seventeen");
    }

    /// A wait that fails after the move: not settled, and the residuals are read from the scratch.
    #[test]
    fn a_failed_wait_hands_over_from_the_scratch() {
        use std::sync::atomic::Ordering::SeqCst;
        for group in [1, 4] {
            let (dev, mems, ctls) = small_dev(1 << 20);
            let mut body = Body::new_on(&dev, N, group).unwrap();
            let mut xs: Vec<_> = (0..group).map(rows).collect();
            body.leave_on(None, group - 1, 0, false, &mut xs[group - 1]).unwrap();
            body.input_on(&dev, 0, &xs[group - 1]).unwrap();
            let (_, buf, at) = body.at(&dev, group - 1).unwrap();
            layer_on(&mems[0], &buf, at, N);
            drop(buf);
            ctls[0].sync_fail.store(true, SeqCst);
            assert!(body.settle_on(&dev).is_none() && body.loc[group - 1] == Loc::Scratch(0) && body.cards[0].is_none());
            assert!(body.drain_on(&dev, &mut xs.iter_mut().map(|x| x.as_mut_slice()).collect::<Vec<_>>()).is_some());
            for (k, x) in xs.iter().enumerate() {
                for (a, b) in x.iter().flatten().zip(rows(k).iter().flatten()) { assert_eq!(*a, *b + if k == group - 1 { 1.0 } else { 0.0 }, "group {group} chunk {k}"); }
            }
        }
    }

    /// The pinned slab goes after the GPUs' buffers, and stays when the wait for them fails: a copy may still use it.
    #[test]
    fn the_slab_outlives_a_failed_wait() {
        use std::sync::atomic::Ordering::SeqCst;
        for fail in [false, true] {
            let (dev, _, ctls) = small_dev(1 << 20);
            let mut body = Body::new_on(&dev, N, 1).unwrap();
            body.input_on(&dev, 1, &rows(0)).unwrap();
            ctls[1].sync_fail.store(fail, SeqCst);
            assert_eq!((body.finish_on(&dev), ctls[0].slabs_dropped.load(SeqCst)), (!fail, usize::from(!fail)));
        }
    }

    /// A wait that fails after an upload from the slab or a read into it: the slab goes back only once a later wait for
    /// that GPU has succeeded, and never while a panic unwinds or when `drain_on` cannot confirm completion.
    #[test]
    fn the_slab_is_kept_while_a_copy_may_use_it() {
        use std::sync::atomic::Ordering::SeqCst;
        for (upload, later) in [(true, false), (true, true), (false, false), (false, true)] {
            for unwinds in [false, true] {
                let (dev, _, ctls) = small_dev(1 << 20);
                let mut body = Body::new_on(&dev, N, 4).unwrap();
                if !upload {
                    body.input_on(&dev, 1, &rows(0)).unwrap();
                    // In the scratch: none of the buffers says that GPU 1 is in use.
                    body.settle_on(&dev).unwrap();
                }
                assert!(body.slab.busy.is_none());
                ctls[1].wait_fail.store(true, SeqCst);
                assert!(if upload { body.input_on(&dev, 1, &rows(0)) } else { body.fetch(&dev, 0) }.is_none());
                assert_eq!(body.slab.busy, Some(1));
                // Nothing touches the slab before that copy has ended, not even another GPU's copy that would end well
                // or fail too: only a wait for GPU 1 opens it again.
                ctls[1].sync_fail.store(true, SeqCst);
                let mut ran = false;
                assert!(body.slab.with(&dev, 0, 0..1, |_| { ran = true; Some(()) }).is_none());
                assert!(!ran && body.slab.busy == Some(1));
                assert!(body.slot(Some(&dev), 0).is_none() && body.leave_on(Some(&dev), 1, 0, false, &mut rows(1)).is_some(),
                    "the host's access waits too, a chunk whose rows are on the host needs none");
                assert!(body.input_on(&dev, 0, &rows(1)).is_none() && body.slab.busy == Some(1));
                ctls[0].wait_fail.store(true, SeqCst);
                assert!(body.input_on(&dev, 0, &rows(1)).is_none() && body.slab.busy == Some(1), "GPU 0 failing too does not hide GPU 1");
                ctls[0].wait_fail.store(false, SeqCst);
                ctls[1].sync_fail.store(!later, SeqCst);
                if unwinds {
                    assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { let _body = body; panic!("a lost copy") })).is_err());
                } else {
                    assert_eq!(body.finish_on(&dev), later);
                }
                assert_eq!(ctls[0].slabs_dropped.load(SeqCst), usize::from(later && !unwinds),
                    "upload {upload}, a later wait ends well {later}, unwinds {unwinds}");
            }
        }
        // `drain_on` after an unresolved upload on GPU 1 while chunk 0 waits in GPU 0's scratch must not read or drop
        // the slab when GPU 1's drain fails; it must keep the slab and latch `slab_kept()`.
        let (dev, _, ctls) = small_dev(1 << 20);
        let mut body = Body::new_on(&dev, N, 2).unwrap();
        let mut xs: Vec<_> = (0..2).map(rows).collect();
        body.leave_on(None, 0, 0, false, &mut xs[0]).unwrap();
        body.input_on(&dev, 0, &xs[0]).unwrap();
        body.settle_on(&dev).unwrap();
        body.leave_on(None, 1, 1, false, &mut xs[1]).unwrap();
        ctls[1].wait_fail.store(true, SeqCst);
        assert!(body.input_on(&dev, 1, &xs[1]).is_none() && body.slab.busy == Some(1));
        ctls[1].sync_fail.store(true, SeqCst);
        let mut rs: Vec<&mut [Vec<f32>]> = xs.iter_mut().map(|x| x.as_mut_slice()).collect();
        assert!(body.drain_on(&dev, &mut rs).is_none());
        assert_eq!(ctls[0].slabs_dropped.load(SeqCst), 0, "drain_on must keep the unresolved slab");
        assert!(slab_kept(), "no other slab in this process (`DsModel::resident`)");
    }

    /// Residuals left in another GPU's buffer are not replaced by the older ones of the slab.
    #[test]
    fn a_buffer_left_on_another_gpu_is_not_passed_over() {
        let (dev, _, _) = small_dev(1 << 20);
        let (mut body, xs) = (Body::new_on(&dev, N, 1).unwrap(), rows(0));
        body.input_on(&dev, 0, &xs).unwrap();
        assert!(body.input_on(&dev, 1, &xs).is_none());
        assert!(body.loc[0] == Loc::Gpu(0));
    }

    /// A model whose hyper-connection matrices are of a type with a quantized input keeps the host path; F32 ones, as in
    /// DeepSeek V4.1's files, and shapes that input does not take do not. And where F32 ones have to fit: this chunk's buffer
    /// is never smaller than the two of the host path's mix.
    #[test]
    fn quantized_hyper_connections_keep_the_host_path() {
        let (dev, _, _, _) = mem_dev();
        let f = |ty, cols, d: u32| quantizes_on(&dev, &Mat { data: &[], ty, rows: 24, cols, cpu: false, gpu: Some(d << SHIFT), scale: 1.0 });
        assert!(f(GgmlType::Q8_0, 4 * 5120, 0) && f(GgmlType::Q8_0, 4 * 512, 2));
        assert!(!f(GgmlType::F32, 4 * 5120, 0) && !f(GgmlType::Q8_0, 4 * 5120 + 64, 1));
        for n in [N, W, 512, 5120] { assert_eq!(sizes(n).1 - 4 * NT * (4 * n + 24), 4 * n); }
    }

    /// With several chunks, a chunk is refused a GPU still holding another chunk that was not parked, in its buffer or in
    /// its scratch.
    #[test]
    fn a_gpu_holding_an_unparked_chunk_is_not_overwritten() {
        for settled in [false, true] {
            let (dev, _, _) = small_dev(1 << 20);
            let mut body = Body::new_on(&dev, N, 2).unwrap();
            let mut xs: Vec<_> = (0..2).map(rows).collect();
            body.leave_on(None, 0, 0, false, &mut xs[0]).unwrap();
            body.input_on(&dev, 0, &xs[0]).unwrap();
            if settled { body.settle_on(&dev).unwrap(); }
            body.leave_on(None, 1, 0, false, &mut xs[1]).unwrap();
            assert!(body.input_on(&dev, 0, &xs[1]).is_none());
        }
    }

    /// The ballast on a GPU whose free memory lies in pieces: one buffer cannot have all of it, one block is left all the
    /// same. A target out of reach, or memory that turns up later, is an error.
    #[test]
    fn ballast_leaves_one_block_of_memory_in_pieces() {
        use std::{cell::Cell, rc::Rc};
        struct Held(Rc<Vec<Cell<usize>>>, usize, usize);
        impl Drop for Held { fn drop(&mut self) { self.0[self.1].set(self.0[self.1].get() + self.2); } }
        const MB: usize = 1 << 20;
        let gpu = |pieces: &[usize]| Rc::new(pieces.iter().map(|&p| Cell::new(p)).collect::<Vec<_>>());
        let refused = || anyhow::Error::new(cudarc::driver::DriverError(cudarc::driver::sys::CUresult::CUDA_ERROR_OUT_OF_MEMORY));
        let alloc = |g: &Rc<Vec<Cell<usize>>>, bytes: usize| g.iter().position(|p| p.get() >= bytes).map(|i| { g[i].set(g[i].get() - bytes); Held(g.clone(), i, bytes) }).ok_or_else(refused);
        for pieces in [vec![11_000 * MB + 12_345, 40 * MB, 300 * MB, 3 * MB], vec![40 * MB, 9_000 * MB], vec![100 * MB]] {
            let g = gpu(&pieces);
            let all = || g.iter().map(Cell::get).sum::<usize>();
            assert!(pieces.len() == 1 || alloc(&g, all()).is_err());
            let others = ballast::ballast(100 * MB, |b| alloc(&g, b), || {}).unwrap();
            assert!(all() >= 100 * MB && all() < 100 * MB + 2 * MB * pieces.len(), "{} left", all());
            assert!(alloc(&g, 100 * MB).is_ok() && alloc(&g, 100 * MB + ballast::SLACK).is_err());
            drop(others);
            assert_eq!(all(), pieces.iter().sum::<usize>());
        }
        let g = gpu(&[60 * MB, 60 * MB]);
        assert!(ballast::ballast(100 * MB, |b| alloc(&g, b), || {}).err().unwrap().starts_with("no block of"));
        // Another process gives memory back meanwhile, or takes the block.
        for (then, block, more) in [(500 * MB, true, true), (0, false, false)] {
            let (g, syncs) = (gpu(&[200 * MB]), Cell::new(0));
            let e = ballast::ballast(100 * MB, |b| alloc(&g, b), || { syncs.set(syncs.get() + 1); if syncs.get() == 2 { g[0].set(then); } }).err().unwrap();
            assert!(e.contains(&format!("fits: {block}, ")) && e.ends_with(&format!("more: {more}")), "{e}");
        }
        // Another error is not a refusal, whichever of the 16 allocations meets it: the block's (0), a piece's, and at the end
        // the block's again (14) and the larger one's (15), which has to be refused.
        for at in [16, 0, 1, 5, 14, 15] {
            let (g, calls) = (gpu(&[200 * MB]), Cell::new(0));
            let alloc = |b| { calls.set(calls.get() + 1); if calls.get() == at + 1 { anyhow::bail!("the device is lost") } alloc(&g, b) };
            let run = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ballast::ballast(100 * MB, alloc, || {}).unwrap().len()));
            assert_eq!(calls.get(), 16.min(at + 1));
            match run {
                Ok(n) => assert_eq!((at, n), (16, 3)),
                Err(text) => assert!(text.downcast_ref::<String>().unwrap().contains("the device is lost"), "call {at}"),
            }
        }
    }

    /// On a real GPU (the second of two): the residuals' buffer is back with the driver once they are in the scratch, after a
    /// refused buffer and after refused key rows; and they come back from the scratch word for word. Run with
    /// STRATA_DS_PREFILL_CHAIN=1 STRATA_DS_PREFILL_RESIDENT=1 cargo test --release --lib -- --ignored
    /// resident::tests::cuda_fallbacks_give_vram_back --test-threads=1
    #[test]
    #[ignore = "requires two CUDA GPUs with STRATA_DS_PREFILL_CHAIN=1 and STRATA_DS_PREFILL_RESIDENT=1"]
    fn cuda_fallbacks_give_vram_back() {
        use ballast::fit;
        let mut dev = Dev { parts: (0..2).map(|d| part(d, Box::new(crate::cuda::Gpu::new(d).unwrap()))).collect(), ..Dev::default() };
        assert!(dev.parts.iter().all(|p| p.be.ds_hc()), "set STRATA_DS_PREFILL_CHAIN=1 and STRATA_DS_PREFILL_RESIDENT=1");
        // DeepSeek V4.1's shapes; 12 MiB covers allocator granularity, and a residual buffer left behind (40 MiB) is still caught.
        let (n, slack) = (5120, 12 << 20);
        for (rows, cols) in [(32768, 1280), (8192, 4096), (n, 8192)] { dev.parts[1].ts.push(GpuTensor::new(GgmlType::F32, rows, cols, Buf::new(0, 0, ()))); }
        let dense = |i: u32, rows, cols| Mat { data: &[], ty: GgmlType::F32, rows, cols, cpu: false, gpu: Some(1 << SHIFT | i), scale: 1.0 };
        let (q, a, out) = (dense(0, 32768, 1280), dense(1, 8192, 4096), dense(2, n, 8192));
        let room = |dev: &mut Dev, rows| room_on(dev, 1, 7, rows, ([&q, &a, &out], [64, 576, 512]), 64, 4000);
        let free = |dev: &Dev| { dev.parts[1].be.sync_freed().unwrap(); dev.parts[1].be.mem_info().unwrap().0 };
        assert!(room(&mut dev, 40_000), "the key rows and the scratch, with all the memory there is");
        let before = free(&dev);
        let xs: Vec<Vec<f32>> = (0..NT).map(|t| (0..4 * n).map(|j| (t * 4 * n + j) as f32).collect()).collect();
        let mut body = Body::new_on(&dev, n, 8).expect("the slab of eight chunks");
        assert_eq!(Body::slab_len(n, 8), 8 * 4 * NT * n + SCRATCH);
        body.input_on(&dev, 1, &xs).unwrap();
        assert!(free(&dev) + sizes(n).0 <= before, "the buffer is there");
        body.settle_on(&dev).unwrap();
        assert!(free(&dev) + slack >= before, "in the scratch: {} vs {before}", free(&dev));
        body.fetch(&dev, 0).unwrap();
        assert!(body.slot(None, 0).unwrap().iter().zip(xs.iter().flatten()).all(|(a, b)| a.to_bits() == b.to_bits()), "word for word");
        // Other buffers leave one block. `mem_info` adds what the driver's pool holds to what the driver has free.
        let ctx = cudarc::driver::CudaContext::new(1).unwrap();
        let figures = |dev: &Dev| { let (all, own) = (free(dev), ctx.mem_get_info().unwrap().0); format!("{own} bytes free and {} in the pool", all.saturating_sub(own)) };
        let leave = |dev: &Dev, what: &str, bytes: usize| {
            let (be, was) = (&dev.parts[1].be, figures(dev));
            let others = ballast::ballast(bytes, |b| be.alloc(b), || be.sync_freed().unwrap()).unwrap_or_else(|e| panic!("\nsetup: {what}: {e}; {was} before, {} now", figures(dev)));
            eprintln!("{what}: one block of {bytes} bytes left by {} other buffers; {was} before, {} now", others.len(), figures(dev));
            others
        };
        let others = leave(&dev, "too little for the residuals", sizes(n).0 / 2);
        let short = free(&dev);
        assert!(fit(dev.parts[1].be.alloc(sizes(n).1)).is_none(), "the residuals' buffer fits");
        assert!(body.input_on(&dev, 1, &xs).is_none() && free(&dev) + slack >= short, "refused: {} vs {short}", free(&dev));
        drop(others);
        let others = leave(&dev, "too little for larger key rows", 2 * sizes(n).0);
        let (short, old) = (free(&dev), dev.kv[&7].0.len());
        body.input_on(&dev, 1, &xs).unwrap();
        assert!(fit(dev.parts[1].be.alloc(1152 * 250_000 - old)).is_none(), "the larger key rows fit");
        assert!(!room(&mut dev, 200_000) && !dev.kv.contains_key(&7), "no room for the key rows");
        assert!(body.finish_on(&dev), "every free completed");
        assert!(free(&dev) + slack >= short + old, "all of it is back: {} vs {short} + {old}", free(&dev));
        eprintln!("free {before} bytes at first; {} with the others gone and the old key rows, {old}, given up", { drop(others); free(&dev) });
        // `Dev::rows_on` drops the old key rows and asks for larger ones without waiting for that free. Whether the driver then
        // has their memory, where the new ones fit only with it: 300,000 rows and one more than their buffer holds.
        let be = &dev.parts[1].be;
        let [old, new] = [300_000, 375_001].map(|n| 1152 * (n + n / 4));
        let keys = be.alloc(old).unwrap();
        be.memset(&keys).unwrap();
        let _others = leave(&dev, "too little for the new key rows beside the old", new - old / 2);
        assert!(fit(be.alloc(new)).is_none(), "they fit beside the old ones");
        drop(keys);
        let had = fit(be.alloc(new)).is_some();
        be.sync_freed().unwrap();
        let answer = if fit(be.alloc(new)).is_none() { "no answer, refused after the wait too" } else if had { "accepted" } else { "refused" };
        eprintln!("key rows: {old} bytes given up, {new} asked for");
        eprintln!("larger key rows without waiting for the old ones' free: {answer}");
    }

    #[test]
    fn residuals_move_only_between_gpus_and_around_engram() {
        assert_eq!([step(1, 1, false), step(1, 1, true), step(0, 1, false), step(0, 1, true)],
            [Step::Stay, Step::Refresh, Step::Move, Step::Move]);
    }
}
