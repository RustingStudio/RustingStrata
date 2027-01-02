//! Experts and projections with the arithmetic of one card, wherever their matrices lie (`STRATA_DS_REPRODUCIBLE`). Here a token's, in `chunk`
//! and `rows` a prompt's.
//! Placement decides where a launch runs. The token's whole batch decides which kernels run.

use super::*;
use crate::backend::GEMM_BM;
use anyhow::{Context, Result, ensure};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
pub(in crate::deepseek) mod chunk;
mod load;
pub(in crate::deepseek) mod rows;

/// What the decode steps since the last `STRATA_DS_PROF` line ran: experts, experts whose matrices lay on several cards, cards that had
/// work, summed over the layers, the bytes of rows that went from one card to another, of matrices a card held, and of matrices copied up
/// because none did.
pub(in crate::deepseek) static RAN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// `y + j * rows = W_j x[j / xg]` for a card's part of a batch: one `moe_gemv` where the whole batch takes it, else a `gemv` each.
/// Matrices too far apart for `moe_gemv`'s offsets go through a table of addresses, which gives the same launch.
fn products(p: &Part, ws: &[&GpuTensor], together: bool, x: u64, xs: usize, xg: usize, y: u64) -> Result<()> {
    if !together {
        for (j, w) in ws.iter().enumerate() { p.be.gemv(w, x + 4 * (j / xg * xs) as u64, y + 4 * (j * w.rows) as u64)?; }
        return Ok(());
    }
    let (w, at) = (ws[0], p.y.len() / 4 - IDS);
    let ids = p.y.addr() + 4 * at as u64;
    if let Some((base, step, off)) = expert_offsets(&ws.iter().map(|w| w.ptr).collect::<Vec<_>>()) {
        p.be.put(&off, &p.y, at)?;
        return p.be.moe_gemv(w.ty, w.rows, w.cols, base, step, ids, ws.len(), x, xs, xg, y, None, 0);
    }
    by_address(p, ws, x, xs, xg, y)
}

/// `products` in one launch through a table of the matrices' addresses.
pub(super) fn by_address(p: &Part, ws: &[&GpuTensor], x: u64, xs: usize, xg: usize, y: u64) -> Result<()> {
    ensure!(p.be.moe_indirect_supported(), "the expert matrices lie too far apart for one launch");
    // The kernel skips a zero address and would leave that matrix's rows as they were.
    ensure!(ws.iter().all(|w| w.ptr != 0), "an expert matrix without an address");
    let table: Vec<u32> = ws.iter().flat_map(|w| [w.ptr as u32, (w.ptr >> 32) as u32]).chain(0..ws.len() as u32).collect();
    let (w, at) = (ws[0], (p.y.len() / 4 - IDS).next_multiple_of(2));
    ensure!(at + table.len() <= p.y.len() / 4, "{} matrices in one launch", ws.len());
    p.be.put(&table, &p.y, at)?;
    let t = p.y.addr() + 4 * at as u64;
    p.be.moe_gemv(w.ty, w.rows, w.cols, t, crate::backend::INDIRECT_STRIDE_FLAG, t + 8 * ws.len() as u64, ws.len(), x, xs, xg, y, None, 0)
}

/// The rows that move between cards for an expert whose gate, up and down run on these. The activation runs beside gate and up when they
/// are together, else beside down.
fn moves([g, u, d]: &[usize; 3]) -> usize { if g == u { (d != g) as usize } else { (g != d) as usize + (u != d) as usize } }

/// Where each expert's gate, up and down run, from the cards that hold them and their bytes: each where it lies, and one that no card holds
/// where the fewest rows have to move for it, then where the fewest bytes are to be copied up, then on the first card.
fn plan(held: &[[Option<usize>; 3]], bytes: &[[usize; 3]], cards: usize) -> Vec<[usize; 3]> {
    let mut load = vec![0usize; cards];
    held.iter().zip(bytes).map(|(on, bytes)| {
        let on_or_any = |k: usize| match on[k] { Some(c) => c..c + 1, None => 0..cards };
        let mut best: Option<((usize, usize), [usize; 3])> = None;
        for g in on_or_any(0) { for u in on_or_any(1) { for d in on_or_any(2) {
            let at = [g, u, d];
            let cost = (moves(&at), (0..3).filter(|&k| on[k].is_none()).map(|k| load[at[k]]).sum());
            if best.is_none_or(|b| cost < b.0) { best = Some((cost, at)); }
        } } }
        let at = best.unwrap().1;
        for k in 0..3 { if on[k].is_none() { load[at[k]] += bytes[k]; } }
        at
    }).collect()
}

/// How a batch runs its matrices. The whole batch decides it, never a card's part of it.
#[derive(Clone, Copy)]
enum Kernels<'a> {
    /// A token: one launch for the gates with the ups and one for the downs, where each may be one, else a `gemv` each.
    Token([bool; 2]),
    /// Rows of a prompt chunk: tile GEMMs, however few rows an expert has. Per expert the rows of the chunk it reads, of `.1` there are.
    Chunk(&'a [Vec<i32>], usize),
}

/// A card's part of a batch of experts, by expert number, and where it lies in the output scratch, in floats:
/// [gates of `near`][rows to send][ups of `near`][activations of `far`][ups of `far`][down rows of `near` that end here, of `far`].
/// Nothing in it is written again before what reads it has run: a card's launches and copies keep their order, and the rows to send have
/// been read when the first row of another card comes in.
struct Card {
    /// Gate and up here: those whose down is here too, then those whose activation goes to another card.
    near: Vec<usize>,
    whole: usize,
    /// Gates (0) and ups (1) whose other half or down is elsewhere, activated beside the down.
    send: Vec<(usize, usize)>,
    /// Down here, activation or its input from elsewhere: [activation comes][gate here, up comes][up here, gate comes][both come].
    far: [Vec<usize>; 4],
    /// Rows of each expert, this card's or not.
    rows: Vec<usize>,
    nf: usize,
    nl: usize,
    /// The card's matrices by expert and side, and the copied-up ones' memory, kept until the results are read.
    ts: std::collections::HashMap<(usize, usize), GpuTensor>,
    owned: Option<Buf>,
}

/// Rows on their way: (expert, side), side 2 an activation.
type Rows = std::collections::HashMap<(usize, usize), Vec<f32>>;

impl Card {
    fn new(c: usize, at: &[[usize; 3]], rows: Vec<usize>, nf: usize, nl: usize) -> Card {
        let of = |f: &dyn Fn(&[usize; 3]) -> bool| (0..at.len()).filter(|&i| f(&at[i])).collect::<Vec<_>>();
        let mut near = of(&|&[g, u, d]| g == c && u == c && d == c);
        let whole = near.len();
        near.extend(of(&|&[g, u, d]| g == c && u == c && d != c));
        let send = [0, 1].into_iter().flat_map(|k| of(&|p| p[0] != p[1] && p[k] == c && p[2] != c).into_iter().map(move |i| (i, k))).collect();
        let far = [of(&|&[g, u, d]| d == c && g == u && g != c), of(&|&[g, u, d]| d == c && g == c && u != c), of(&|&[g, u, d]| d == c && g != c && u == c), of(&|&[g, u, d]| d == c && g != c && u != c && g != u)];
        Card { near, whole, send, far, rows, nf, nl, ts: Default::default(), owned: None }
    }
    fn runs(&self) -> bool { self.near.len() + self.send.len() + self.away() > 0 }
    /// Rows whose down waits for another card.
    fn away(&self) -> usize { self.far.iter().map(|f| self.span(f)).sum() }
    fn span(&self, ids: &[usize]) -> usize { ids.iter().map(|&i| self.rows[i]).sum() }
    fn sent(&self) -> usize { self.send.iter().map(|s| self.rows[s.0]).sum() }
    /// Where these begin: rows to send, ups of `near`, activations of `far`, ups of `far`, down rows; and the end.
    fn layout(&self) -> [usize; 6] {
        let (nf, n, f) = (self.nf, self.span(&self.near), self.away());
        let send = n * nf;
        let ups = send + self.sent() * nf;
        let act = ups + n * nf;
        let up = act + f * nf;
        let out = up + (f - self.span(&self.far[0])) * nf;
        [send, ups, act, up, out, out + (self.span(&self.near[..self.whole]) + f) * self.nl]
    }
    fn of(&self, ids: impl IntoIterator<Item = (usize, usize)>) -> Vec<&GpuTensor> { ids.into_iter().map(|k| &self.ts[&k]).collect() }
    /// Queue the products of these matrices: their rows in the output scratch from float `y` on, their input there from `x` on, or the
    /// batch's own for the gates and ups.
    fn products(&self, p: &Part, how: Kernels, ids: &[(usize, usize)], x: Option<usize>, y: usize) -> Result<()> {
        if ids.is_empty() { return Ok(()); }
        let at = |i: usize| p.y.addr() + 4 * i as u64;
        let tokens = match how {
            Kernels::Token([gates_ups, downs]) => {
                let ws = self.of(ids.iter().copied());
                return match x { None => products(p, &ws, gates_ups, p.x.addr(), 0, ws.len(), at(y)), Some(x) => products(p, &ws, downs, at(x), self.nf, 1, at(y)) };
            }
            Kernels::Chunk(tokens, _) => tokens,
        };
        let (nt, meta) = (if let Kernels::Chunk(_, nt) = how { nt } else { 1 }, self.layout()[5].next_multiple_of(2));
        let mut done = 0;
        // Gates and ups may be of two types: a launch each.
        for run in ids.chunk_by(|a, b| { let (a, b) = (&self.ts[a], &self.ts[b]); (a.ty, a.rows, a.cols) == (b.ty, b.rows, b.cols) }) {
            let (w, mut tiles, mut n) = (&self.ts[&run[0]], vec![], 0);
            for id in run {
                let (a, rows) = (self.ts[id].ptr, self.rows[id.0]);
                for from in (0..rows).step_by(GEMM_BM) { tiles.extend([a as u32, (a >> 32) as u32, (n + from) as u32, GEMM_BM.min(rows - from) as u32]); }
                n += rows;
            }
            let (n_tiles, from) = (tiles.len() / 4, tiles.len());
            if x.is_none() { tiles.extend(run.iter().flat_map(|id| &tokens[id.0]).map(|&t| t as u32)); }
            ensure!(meta + tiles.len() <= p.y.len() / 4, "the tiles of {n} rows do not fit the scratch");
            p.be.put(&tiles, &p.y, meta)?;
            let (from_x, stride, n_x, xrow) = match x { None => (p.x.addr(), w.cols, nt, at(meta + from)), Some(x) => (at(x + done * self.nf), self.nf, n, 0) };
            p.be.gemm(w.ty, w.rows, w.cols, at(meta), n_tiles, from_x, stride, n_x, xrow, at(y + done * w.rows), w.rows, 0)?;
            done += n;
        }
        Ok(())
    }
    /// Everything that needs no other card: queued, not waited for. `x`: the input, unless the card has it already.
    fn start(&mut self, d: &Dev, p: &Part, experts: &[[Mat; 3]], x: Option<&[f32]>, lim: f32, how: Kernels) -> Result<()> {
        let (nf, n) = (self.nf, self.span(&self.near));
        let [send, ups, act, up, out, end] = self.layout();
        ensure!(x.is_none_or(|x| x.len() <= p.x.len() / 4) && end + if matches!(how, Kernels::Token(_)) { IDS } else { 0 } <= p.y.len() / 4, "{} experts do not fit the scratch", n + self.away());
        let side = |ids: &[usize], k: usize| ids.iter().map(|&i| (i, k)).collect::<Vec<_>>();
        let [come, gate, upper, both] = &self.far;
        let all: Vec<(usize, usize)> = [side(&self.near, 0), side(&self.near, 1), side(&self.near[..self.whole], 2), self.send.clone(), side(gate, 0), side(upper, 1),
            side(come, 2), side(gate, 2), side(upper, 2), side(both, 2)].concat();
        let ms: Vec<Mat> = all.iter().map(|&(i, k)| experts[i][k]).collect();
        debug_assert!(ms.iter().all(|m| m.gpu == Some(STAGED) || d.part_of(m) == Some(p.index)));
        if let Some(x) = x && !all.iter().all(|k| k.1 == 2) { p.be.put(x, &p.x, 0)?; }
        let bytes = Dev::stage_bytes(&[&ms]);
        let owned = {
            let mut s = p.slots.lock().unwrap();
            if s.len() < bytes { *s = p.be.alloc(bytes)?; }
            s.clone()
        };
        let ptrs = Dev::stage_weights_on(p, &[&ms], &owned, 0).context("a copy of expert matrices failed")?;
        self.ts = all.into_iter().zip(Dev::as_tensors(&p.ts, &[&ms], ptrs)).collect();
        self.owned = Some(owned);
        let y = |i: usize| p.y.addr() + 4 * i as u64;
        let first = |ids: Vec<(usize, usize)>, to: usize| self.products(p, how, &ids, None, to);
        // One launch where the gates and ups lie together, as on one card.
        let (g, u) = (side(&self.near, 0), side(&self.near, 1));
        if self.send.is_empty() { first([g, u].concat(), 0)?; } else { first(g, 0)?; first(self.send.clone(), send)?; first(u, ups)?; }
        first(side(gate, 0), act + self.span(come) * nf)?;
        first(side(upper, 1), up + self.span(gate) * nf)?;
        if n > 0 { p.be.swiglu_clamp(y(0), y(ups), n * nf, lim)?; }
        self.products(p, how, &side(&self.near[..self.whole], 2), Some(0), out)
    }
    /// Read the rows other cards wait for, in one copy.
    fn send(&self, p: &Part, rows: &mut Rows) -> Result<()> {
        let ids: Vec<(usize, usize)> = self.near[self.whole..].iter().map(|&i| (i, 2)).chain(self.send.iter().copied()).collect();
        if ids.is_empty() { return Ok(()); }
        trip();
        let n = self.span(&self.near[self.whole..]) + self.sent();
        let r: Vec<f32> = p.be.get(&p.y, self.span(&self.near[..self.whole]) * self.nf, n * self.nf)?;
        let mut r = &r[..];
        for id in ids { let (a, b) = r.split_at(self.rows[id.0] * self.nf); rows.insert(id, a.to_vec()); r = b; }
        Ok(())
    }
    /// Put the other cards' rows in their places and queue what waited for them.
    fn finish(&self, p: &Part, rows: &Rows, lim: f32, how: Kernels) -> Result<()> {
        if self.away() == 0 { return Ok(()); }
        let (nf, [_, _, act, up, out, _], [come, gate, upper, both]) = (self.nf, self.layout(), &self.far);
        let put = |ids: Vec<(usize, usize)>, to: usize| -> Result<()> {
            if ids.is_empty() { return Ok(()); }
            let v: Vec<f32> = ids.iter().map(|id| rows.get(id).map(Vec::as_slice).context("a row that no card sent")).collect::<Result<Vec<_>>>()?.concat();
            p.be.put(&v, &p.y, to)
        };
        let side = |ids: &[usize], k: usize| ids.iter().map(|&i| (i, k)).collect::<Vec<_>>();
        put(side(come, 2), act)?;
        put([side(upper, 0), side(both, 0)].concat(), act + (self.span(come) + self.span(gate)) * nf)?;
        put(side(gate, 1), up)?;
        put(side(both, 1), up + (self.span(gate) + self.span(upper)) * nf)?;
        let y = |i: usize| p.y.addr() + 4 * i as u64;
        let n = self.away() - self.span(come);
        if n > 0 { p.be.swiglu_clamp(y(act + self.span(come) * nf), y(up), n * nf, lim)?; }
        self.products(p, how, &self.far.iter().flatten().map(|&i| (i, 2)).collect::<Vec<_>>(), Some(act), out + self.span(&self.near[..self.whole]) * self.nl)
    }
    /// Wait for the card: the experts whose downs ran here, and their down rows, one expert's after another's.
    fn results(&self, p: &Part) -> Result<(Vec<usize>, Vec<f32>)> {
        let ids: Vec<usize> = self.near[..self.whole].iter().chain(self.far.iter().flatten()).copied().collect();
        if ids.is_empty() { return Ok((ids, vec![])); }
        trip();
        let r = p.be.get(&p.y, self.layout()[4], self.span(&ids) * self.nl)?;
        Ok((ids, r))
    }
}

impl Dev {
    /// Whether every GPU is a CUDA card of one kind.
    pub(in crate::deepseek) fn equal_cuda_cards(&self) -> bool {
        self.parts.iter().all(|p| p.be.name() == "cuda" && p.be.device() == self.parts[0].be.device())
    }
    /// Room on each card to copy up `bytes` of expert matrices, taken once at load.
    pub(in crate::deepseek) fn reserve_staging(&mut self, bytes: usize) -> Result<()> {
        self.whole()?;
        for p in &self.parts {
            let mut s = p.slots.lock().unwrap();
            if s.len() < bytes { *s = p.be.alloc(bytes).with_context(|| format!("GPU {}: {} MiB for expert matrices", p.device, bytes >> 20))?; }
        }
        self.confirmed = true;
        Ok(())
    }
    /// Wait for everything queued, on every card. One that cannot say its work has ended gets none again: later requests are refused.
    pub(in crate::deepseek) fn drain(&mut self) {
        if self.broken.is_some() { return; }
        for d in 0..self.parts.len() { if let Err(e) = self.parts[d].be.sync_freed() { self.give_up(d, e); } }
    }
    fn give_up(&mut self, d: usize, e: anyhow::Error) {
        let device = self.parts[d].device;
        self.broken.get_or_insert_with(|| format!("GPU {device} did not finish its work ({e:#}); reload the model"));
    }
    /// An error, and nothing asked of any card, once one was given up on: what it runs may still use the buffers.
    fn whole(&self) -> Result<()> { self.broken.as_ref().map_or(Ok(()), |why| Err(anyhow::anyhow!("{why}"))) }
    /// Bytes that the attention on card `d` still has to allocate: for `rows` key rows of `per` bytes under `key`, as `rows_room` asks for them,
    /// and for `scratch` bytes side by side.
    pub(in crate::deepseek) fn attention_lacks(&self, d: usize, key: usize, rows: usize, per: usize, scratch: usize) -> usize {
        let keys = if self.kv.get(&key).is_some_and(|k| k.0.len() >= rows * per) { 0 } else { Self::rows_bytes(rows, per) };
        keys + if self.parts[d].scr.lock().unwrap().len() >= scratch { 0 } else { scratch }
    }
    /// Whether a card was given up on.
    pub(in crate::deepseek) fn given_up(&self) -> bool { self.broken.is_some() }
    /// Wait for everything, then give up expert slots of GPU `d` for `bytes`. False, and nothing given up, when a card cannot say its
    /// work has ended.
    pub(in crate::deepseek) fn give_up_slots(&mut self, d: usize, bytes: usize) -> bool {
        if self.broken.is_none() { self.drain(); }
        if self.broken.is_none() {
            self.release(d, bytes);
            // Freed memory is there again once the card has been waited for.
            if let Err(e) = self.parts[d].be.sync_freed() { self.give_up(d, e); }
        }
        self.broken.is_none()
    }
    /// Where each expert's gate, up and down run (`plan`). Placement, ages and counters stay as the lookups left them.
    fn places(&self, experts: &[[Mat; 3]]) -> Result<Vec<[usize; 3]>> {
        let mut held = vec![];
        for e in experts {
            let mut on = [None; 3];
            for (m, on) in e.iter().zip(&mut on) {
                let id = m.gpu.context("an expert matrix is on the host")?;
                if id == STAGED { continue; }
                let t = self.tensor(id);
                ensure!(!self.pending.contains(&id), "an expert matrix whose copy never ended");
                ensure!((t.ty, t.rows, t.cols, t.scale.to_bits()) == (m.ty, m.rows, m.cols, m.scale.to_bits()), "a {} matrix has another form on the card", m.ty.name());
                *on = Some(gpu_of(id));
            }
            held.push(on);
        }
        Ok(plan(&held, &experts.iter().map(|e| [0, 1, 2].map(|k| e[k].data.len())).collect::<Vec<_>>(), self.parts.len()))
    }
    /// The down rows of a token's experts (gate, up, down), one after another in their order. Every card gets its work before the first is
    /// waited for. After an error nothing is left running on a card that can still say so (`drain`), and no result may be used.
    pub(in crate::deepseek) fn experts_exact(&mut self, experts: &[[Mat; 3]], x: &[f32], lim: f32) -> Result<Vec<f32>> {
        self.whole()?;
        let y = self.experts_on_cards(experts, x, lim);
        if y.is_err() { self.drain(); }
        y
    }
    fn experts_on_cards(&self, experts: &[[Mat; 3]], x: &[f32], lim: f32) -> Result<Vec<f32>> {
        let [g, u, d] = experts.first().context("no experts")?;
        let (nf, nl) = (g.rows, d.rows);
        ensure!(lim > 0.0 && g.cols == x.len() && (u.rows, u.cols, d.cols) == (nf, x.len(), nf), "experts of shapes that do not fit");
        ensure!(experts.iter().all(|e| e.iter().zip([g, u, d]).all(|(m, f)| (m.rows, m.cols) == (f.rows, f.cols))), "experts of several shapes");
        let at = self.places(experts)?;
        // One launch for a half of the batch as `gemv_many_on` decides it, but for the whole token: a card's part has no say in it.
        let alike = |ms: &[&Mat]| ms.len() <= IDS / 4 && ms.iter().all(|m| (m.ty, m.rows, m.cols) == (ms[0].ty, ms[0].rows, ms[0].cols) && m.scale == 1.0);
        let gates_ups = alike(&experts.iter().flat_map(|e| [&e[0], &e[1]]).collect::<Vec<_>>());
        let downs = alike(&experts.iter().map(|e| &e[2]).collect::<Vec<_>>());
        let (mut y, mut cards) = (vec![0f32; experts.len() * nl], 0);
        let moved = self.run_batch(experts, &at, vec![1; experts.len()], |_| Some(x), lim, Kernels::Token([gates_ups, downs]), &mut |ids, r| {
            cards += 1;
            for (i, r) in ids.into_iter().zip(r.chunks_exact(nl)) { y[i * nl..(i + 1) * nl].copy_from_slice(r); }
        })?;
        let mut ran = [experts.len() as u64, 0, cards, moved as u64, 0, 0];
        for e in experts {
            let on: Vec<usize> = e.iter().filter_map(|m| m.gpu.filter(|&i| i != STAGED).map(gpu_of)).collect();
            ran[1] += on.iter().any(|&c| c != on[0]) as u64;
            for m in e { ran[if m.gpu == Some(STAGED) { 5 } else { 4 }] += m.data.len() as u64; }
        }
        for (a, n) in RAN.iter().zip(ran) { a.fetch_add(n, Relaxed); }
        Ok(y)
    }
    /// Run a batch: expert i with `rows[i]` rows, its matrices on the cards `at[i]`. `done` gets every card's experts with their down rows,
    /// once all of its work has ended. `input`: what a card still has to be given of it. Returns the bytes of rows that went to another card.
    fn run_batch<'x>(&self, experts: &[[Mat; 3]], at: &[[usize; 3]], rows: Vec<usize>, input: impl Fn(usize) -> Option<&'x [f32]>, lim: f32, how: Kernels, done: &mut dyn FnMut(Vec<usize>, Vec<f32>)) -> Result<usize> {
        let (nf, nl) = (experts[0][0].rows, experts[0][2].rows);
        let mut cards: Vec<(&Part, Card)> = self.parts.iter().enumerate().map(|(c, p)| (p, Card::new(c, at, rows.clone(), nf, nl))).filter(|(_, c)| c.runs()).collect();
        // Every card's gates, ups, activations and downs that need nothing from another card.
        for (p, c) in &mut cards { c.start(self, p, experts, input(p.index), lim, how).with_context(|| format!("GPU {}: experts", p.device))?; }
        // The rows that another card needs, then the rest.
        let mut rows = Rows::new();
        for (p, c) in &cards { c.send(p, &mut rows).with_context(|| format!("GPU {}: expert rows", p.device))?; }
        for (p, c) in &cards { c.finish(p, &rows, lim, how).with_context(|| format!("GPU {}: experts of several cards", p.device))?; }
        for (p, c) in &cards { let (ids, r) = c.results(p).with_context(|| format!("GPU {}: expert results", p.device))?; done(ids, r); }
        Ok(rows.values().map(|r| 4 * r.len()).sum())
    }
}

/// End this prompt or step without a result, with nothing left running: `why` goes to the client, once.
pub(in crate::deepseek) fn fail(why: String) {
    if let Some(d) = get() {
        let mut d = d.lock().unwrap();
        d.drain();
        d.lost.get_or_insert(why);
    }
}
/// An error if these GPUs were given up on. A model that is loaded while they are still open would get them again (`dev::get`): only
/// `dev::free` ends that.
pub(in crate::deepseek) fn usable() -> Result<()> { broken().map_or(Ok(()), |why| Err(anyhow::anyhow!("{why}"))) }
/// Why the GPUs take no more work, if so.
pub(in crate::deepseek) fn broken() -> Option<String> { opened().and_then(|d| d.lock().unwrap_or_else(|e| e.into_inner()).broken.clone()) }

/// Where a resident matrix lies.
#[cfg(test)]
pub(in crate::deepseek) fn address(m: &Mat) -> u64 { get().unwrap().lock().unwrap().tensor(m.gpu.unwrap()).ptr }

#[test]
fn rows_move_as_little_as_the_places_allow() {
    let (b, n) = ([10usize; 3], None);
    let one = |on: [Option<usize>; 3]| plan(&[on], &[b], 4)[0];
    let s = Some;
    // Held matrices stay where they are, whatever that costs.
    for (on, want) in [([s(2), s(2), s(2)], 0), ([s(1), s(1), s(0)], 1), ([s(1), s(0), s(1)], 1), ([s(0), s(1), s(1)], 1), ([s(0), s(1), s(2)], 2)] {
        let at = one(on);
        assert_eq!((at.map(Some), moves(&at)), (on, want));
    }
    // One that no card holds joins another of its expert: no row moves for it, and of two that lie apart the first card takes it.
    assert_eq!([one([s(3), s(3), n]), one([s(3), n, s(3)]), one([n, s(3), n]), one([n, n, n])], [[3; 3], [3; 3], [3; 3], [0; 3]]);
    assert_eq!([one([s(2), s(1), n]), one([n, s(2), s(1)]), one([s(2), n, s(1)])], [[2, 1, 1], [1, 2, 1], [2, 1, 1]]);
    // Experts that no card holds spread over the cards by the bytes they bring.
    assert_eq!(plan(&[[n; 3], [n; 3], [n; 3], [n; 3]], &[[30; 3], [10; 3], [10; 3], [10; 3]], 3), [[0; 3], [1; 3], [2; 3], [1; 3]]);
}

/// The cards of each expert's gate, up and down.
#[cfg(test)]
pub(in crate::deepseek) fn places_of(experts: &[[Mat; 3]]) -> Vec<[usize; 3]> { get().unwrap().lock().unwrap().places(experts).unwrap() }

/// `m` with its form uploaded to a card.
#[cfg(test)]
pub(in crate::deepseek) fn upload<'a>(card: usize, m: &Mat<'a>) -> Mat<'a> {
    Mat { gpu: get().unwrap().lock().unwrap().upload_on(card, m.data, m.ty, m.rows, m.cols, m.scale), ..*m }
}

/// Say that the copy into slot `id` never ended, or that all have.
#[cfg(test)]
pub(in crate::deepseek) fn set_pending(id: Option<u32>) {
    let mut d = get().unwrap().lock().unwrap();
    match id { Some(id) => { d.pending.insert(id); } None => d.pending.clear() }
}

/// Whether `by_address` gives the rows of a `gemv` each.
#[cfg(test)]
pub(in crate::deepseek) fn table_matches(ms: &[Mat], x: &[f32]) -> bool {
    let d = get().unwrap().lock().unwrap();
    let (p, n) = (&d.parts[0], ms.len() * ms[0].rows);
    let ws: Vec<&GpuTensor> = ms.iter().map(|m| d.tensor(m.gpu.unwrap())).collect();
    p.be.put(x, &p.x, 0).unwrap();
    let run = |far: bool| -> Vec<u32> {
        if far { by_address(p, &ws, p.x.addr(), 0, ws.len(), p.y.addr()).unwrap() } else { products(p, &ws, false, p.x.addr(), 0, ws.len(), p.y.addr()).unwrap() }
        p.be.get::<f32>(&p.y, 0, n).unwrap().iter().map(|v| v.to_bits()).collect()
    };
    let (a, b) = (run(false), run(true));
    a == b && a.iter().any(|&v| v != 0)
}
#[cfg(test)]
impl Dev {
    /// The attention's scratch of card `d` is gone.
    pub(in crate::deepseek) fn forget_scratch(&self, d: usize) { *self.parts[d].scr.lock().unwrap() = Buf::new(0, 0, ()); }
}
