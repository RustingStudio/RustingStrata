//! Per-expert VRAM cache for routed experts. Experts of equal byte size share a pool of slots; each slot holds one
//! expert's gate, up and down matrices back to back. A per-layer table maps expert id to slot (-1 = on the CPU).
//! Routing counts decay over time; `adapt` swaps the coldest resident experts for the hottest missed ones.

use crate::backend::{Backend, Buf};
use crate::model::Model;
use crate::quant::GgmlType;
use std::path::PathBuf;

/// Share of each count kept per `adapt` (every 8 tokens by default): `counts` and `long`.
const KEEP: f32 = 0.95;
const LONG_KEEP: f32 = 0.999;

pub const MATS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

#[derive(Clone, Copy)]
pub struct Mat { pub ty: GgmlType, pub rows: usize, pub cols: usize, pub off: usize, pub bytes: usize }

pub struct LayerExperts {
    pub pool: usize,
    pub mats: [Mat; 3],
    table: Vec<i32>,
    pub table_dev: Buf,
    /// Mapped mode: the device address of each matrix's tensor in the registered model file.
    host: Option<[u64; 3]>,
}

/// `home`: the slots the pool had when it was made; `fit_below` gives a pool back up to it, never past.
struct Pool { buf: Buf, slot_bytes: usize, owner: Vec<Option<(usize, usize)>>, home: usize }

#[derive(Clone, Copy, PartialEq)]
enum Pages { Drop, Cold }

fn place_in(layers: &mut [Option<LayerExperts>], pools: &mut [Pool], n_expert: usize, m: &Model, gpu: &dyn Backend,
            il: usize, e: usize, slot: usize, pages: Pages) -> anyhow::Result<()> {
    let lx = layers[il].as_mut().unwrap();
    let mats = lx.mats;
    let pool = &mut pools[lx.pool];
    for (name, mat) in MATS.iter().zip(&mats) {
        let t = m.w.layer(il, name)?.expert(e, n_expert);
        let o = slot * pool.slot_bytes + mat.off;
        debug_assert_eq!(t.data.len(), mat.bytes);
        gpu.htod(t.data, &pool.buf, o)?;
        match pages {
            Pages::Drop => crate::weights::drop_cached(t.data),
            Pages::Cold => crate::weights::cold(t.data),
        }
    }
    lx.table[e] = slot as i32;
    Ok(())
}

fn sync_table_at(layers: &[Option<LayerExperts>], gpu: &dyn Backend, il: usize) -> anyhow::Result<()> {
    if let Some(lx) = layers[il].as_ref() { gpu.put(&lx.table, &lx.table_dev, 0)?; }
    Ok(())
}

fn rate(bytes: u64, secs: f64) -> f64 { bytes as f64 / secs.max(1e-6) / 1e9 }

/// Slots for `frac` of a pool's `k` experts, at least `min` and at most `k`.
fn pool_slots(frac: f64, k: usize, min: usize) -> usize { ((frac * k as f64) as usize).max(min).min(k) }

/// Pools for `frac` of each spec's experts, at least `min` slots each. The budget comes from the driver's free-memory
/// estimate, which can be more than it will allocate (AMD's Windows driver), and the backend refuses a pool that would
/// cut into `margin`, the `--vram-margin`. A failed attempt drops its pools (each `Pool` owns its buffer), which frees
/// the room it took before the next attempt. The refusal came before hipMalloc, so one retry costs no VRAM work, and a
/// flat tenth off the old size left up to a tenth of the room unused (0.7 GiB at --vram-margin 1024): each retry now
/// shrinks by 2%, when `--vram-margin` is given (without it the step stays a tenth). Using the free figure alone does not work here: after the drop HIP reports roughly the old free
/// again, so free minus margin came back at the failed size and a rule that must shrink steps twice would still stop
/// after one. The figure is used only when it is more than 2% below the failed size, which is the case where it has
/// something to say.
fn alloc_pools(gpu: &dyn Backend, specs: &[(usize, usize)], mut frac: f64, min: usize, margin: usize) -> anyhow::Result<Vec<Pool>> {
    let total: usize = specs.iter().map(|(b, k)| b * k).sum();
    loop {
        let r = specs.iter().map(|&(slot_bytes, k)| {
            let slots = pool_slots(frac, k, min);
            Ok(Pool { buf: gpu.zeros::<u8>(slots * slot_bytes)?, slot_bytes, owner: Vec::with_capacity(slots), home: slots })
        }).collect::<anyhow::Result<Vec<_>>>();
        match r {
            Ok(p) => return Ok(p),
            Err(e) if frac > 0.01 => {
                // Without `--vram-margin` the retry is the old flat tenth, so a run without the flag sizes as before.
                frac = if crate::backend::margin_floor() { retry_frac(frac, gpu.mem_info().ok().map(|(free, _)| free), margin, total) } else { frac * 0.9 };
                crate::say!("expert slots: {e:#}; trying {:.0} MB", frac * total as f64 / 1048576.0);
            }
            Err(e) => return Err(e),
        }
    }
}

struct Evicted { buf: Vec<u8>, pinned: bool, cap: usize, used: usize, blocks: Vec<(usize, usize)>, at: std::collections::HashMap<(usize, usize), (usize, usize)> }

impl Evicted {
    fn room(&mut self, len: usize) -> Option<usize> {
        if let Some(off) = self.take(len) { return Some(off) }
        self.coalesce();
        self.take(len)
    }

    fn take(&mut self, len: usize) -> Option<usize> {
        if let Some(i) = self.blocks.iter().position(|&(_, b)| b >= len) {
            let (off, block) = self.blocks.swap_remove(i);
            if block > len { self.blocks.push((off + len, block - len)); }
            return Some(off);
        }
        if self.used + len > self.buf.len() { return None }
        let off = self.used;
        self.used += len;
        Some(off)
    }

    fn live(&self) -> usize { self.used.saturating_sub(self.blocks.iter().map(|b| b.1).sum::<usize>()) }

    fn give(&mut self, off: usize, len: usize) {
        self.blocks.push((off, len));
        if self.blocks.len() < 32 { return }
        self.coalesce();
    }

    fn coalesce(&mut self) {
        self.blocks.sort_unstable();
        let mut w = 0;
        for r in 1..self.blocks.len() {
            if self.blocks[w].0 + self.blocks[w].1 == self.blocks[r].0 {
                self.blocks[w].1 += self.blocks[r].1;
            } else {
                w += 1;
                self.blocks[w] = self.blocks[r];
            }
        }
        self.blocks.truncate(w + 1);
    }
}

pub struct ExpertCache {
    pools: Vec<Pool>,
    /// (slot bytes, experts) of each pool, to allocate it again in `resize`.
    specs: Vec<(usize, usize)>,
    /// The `--vram-margin` of the device, which `resize` keeps free as the load did.
    margin: usize,
    /// Bytes and slots of the pools at the load: `resize` never grows past them.
    full: (usize, usize),
    layers: Vec<Option<LayerExperts>>,
    n_expert: usize,
    evict: Option<Evicted>,
    /// Decayed routing counts, [layer * n_expert + expert]: they forget in a few hundred tokens, for `adapt`.
    counts: Vec<f32>,
    /// The same counts with a memory of some ten thousand tokens: the saved profile and the initial placement. A
    /// profile of the last reply alone made the next run's placement fit that reply only, and where the placement
    /// changes the greedy text (CPU and GPU experts round differently), runs alternated between two placements.
    long: Vec<f32>,
    /// Routing of the prompt being prefilled, until `settle` folds it into `counts`. Not part of `long`: a prompt has
    /// thousands of tokens for a reply's hundreds, and a profile made of prompts placed the prompt's experts while
    /// decode, the only phase that pays for a miss, routed elsewhere (issue #44).
    prompt: Vec<f32>,
    /// Sum of one layer's `counts` in steady state (k experts per token, an adapt every 8 tokens).
    steady: f32,
    /// None under `STRATA_FIXED_EXPERTS`: placement ignores and keeps the saved profile and never adapts.
    profile: Option<PathBuf>,
    /// Whether `record` ran since the load: a fully resident run records nothing and must not rewrite the profile.
    recorded: bool,
    pub swaps: usize,
    /// The experts are read in place from the mapped model file (`map_experts`): no pools, every expert resident.
    mapped: bool,
    /// Host `(ptr, len)` ranges registered via `gpu.pin_host` in `map_experts`, released by `unpin_mapped`.
    mapped_ranges: Vec<(usize, usize)>,
    arena: bool,
    /// Set when a device table sync fails after VRAM slot weights were modified, so host/device tables
    /// may disagree; subsequent swaps are refused and residency queries report false.
    poisoned: bool,
}

/// Where routing profiles and calibration files live: `$XDG_CACHE_HOME`, `%LOCALAPPDATA%` on Windows, else
/// `~/.cache`.
pub fn cache_dir() -> PathBuf {
    // An empty variable is unset, not the working folder.
    let env = |k| std::env::var_os(k).filter(|v| !v.is_empty());
    env("XDG_CACHE_HOME").or_else(|| env("LOCALAPPDATA")).map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env("HOME").unwrap_or_default()).join(".cache"))
        .join("rusting_strata")
}

fn profile_path(m: &Model) -> PathBuf {
    let (c, n) = (&m.cfg, m.w.g.tensors.len());
    cache_dir().join(format!("profile-{}-{}x{}-{n}.f32", c.arch, c.n_layer, c.n_expert))
}

/// `STRATA_MAP_EXPERTS=1`, for an integrated GPU (unified memory): register the expert tensors' pages of the mapped
/// model file with the device and return, per layer, the device address of each of its three tensors. The kernels
/// then read every expert in place: no copy into device memory, and the CPU and the GPU share the page cache.
/// None (the pools are used) when the model does not fit RAM (registered pages cannot be reclaimed, so nothing else
/// can use the room), the backend registers no host memory, or a tensor is not readable in place. A registration
/// that fails partway, or a tensor lookup after all of them, releases what it took.
fn map_experts(m: &Model, gpu: &dyn Backend, layers: &[Option<(usize, [Mat; 3])>], fits_ram: bool) -> anyhow::Result<Option<(Vec<[u64; 3]>, Vec<(usize, usize)>)>> {
    if !fits_ram {
        crate::say!("expert pages: the model does not fit in RAM, and its expert pages could not be reclaimed once the GPU holds them; the experts go to device memory (STRATA_MAP_EXPERTS)");
        return Ok(None);
    }
    // CUDA registers a read-only mapping by copying its pages into RAM, and reads nothing in place.
    if gpu.pin_cold_only() {
        crate::say!("expert pages: this backend cannot read the mapped file in place, the experts go to device memory (STRATA_MAP_EXPERTS)");
        return Ok(None);
    }
    let t0 = std::time::Instant::now();
    // Whole merged ranges: the page-rounded ranges of two neighbouring tensors share a page, and the runtime refuses
    // a range that overlaps a registered one. A `--device` split registers the whole expert region on each part.
    let ranges = m.w.g.expert_ranges();
    let unregistered = std::cell::Cell::new(0usize);
    let give_back = || for &(_, start, len) in &ranges[..unregistered.get()] { gpu.unpin_host(unsafe { std::slice::from_raw_parts(start as *const u8, len) }) };
    let mut bytes = 0;
    for (i, &(_, start, len)) in ranges.iter().enumerate() {
        let slice = unsafe { std::slice::from_raw_parts(start as *const u8, len) };
        match gpu.pin_host(slice) {
            Ok(true) => { bytes += len; unregistered.set(i + 1); }
            Ok(false) => {
                give_back();
                crate::say!("expert pages: this backend maps no host memory, the experts go to device memory (STRATA_MAP_EXPERTS)");
                return Ok(None);
            }
            Err(e) => {
                give_back();
                crate::say!("expert pages: registering the mapped file failed ({e:#}); the experts go to device memory (STRATA_MAP_EXPERTS)");
                return Ok(None);
            }
        }
    }
    let mut out = vec![[0u64; 3]; layers.len()];
    for (il, l) in layers.iter().enumerate() {
        let Some((_, mats)) = l else { continue };
        for (i, name) in MATS.iter().enumerate() {
            let Ok(w) = m.w.layer(il, name) else {
                give_back();
                crate::say!("expert pages: layer {il} has no {name} tensor to read in place, the experts go to device memory (STRATA_MAP_EXPERTS)");
                return Ok(None);
            };
            // A slot starts on an 8-byte word and is a whole number of them; F32 and BF16 rows are read as 16-byte
            // vectors, so the GEMV of such a tensor needs 16. Q4_K checks its own 16-byte load.
            let align = if matches!(w.ty, GgmlType::F32 | GgmlType::BF16) { 16 } else { 8 };
            let ok = w.data.len() == mats[i].bytes * m.cfg.n_expert && mats[i].bytes % align == 0;
            match gpu.host_ptr(w.data).filter(|a| ok && a % align as u64 == 0) {
                Some(a) => out[il][i] = a,
                None => {
                    give_back();
                    crate::say!("expert pages: layer {il} {name} cannot be read in place, the experts go to device memory (STRATA_MAP_EXPERTS)");
                    return Ok(None);
                }
            }
        }
    }
    let pinned_ranges: Vec<(usize, usize)> = ranges.iter().map(|&(_, start, len)| (start, len)).collect();
    crate::say!("expert pages: {} MB of the model file mapped for the GPU in {:.1} s, every expert is read in place (STRATA_MAP_EXPERTS)", bytes >> 20, t0.elapsed().as_secs_f64());
    Ok(Some((out, pinned_ranges)))
}

struct MappedRangesGuard<'g> {
    gpu: &'g dyn Backend,
    ranges: Vec<(usize, usize)>,
}

impl Drop for MappedRangesGuard<'_> {
    fn drop(&mut self) {
        for (start, len) in self.ranges.drain(..) {
            self.gpu.unpin_host(unsafe { std::slice::from_raw_parts(start as *const u8, len) });
        }
    }
}

/// Whether the experts are read in place: `STRATA_MAP_EXPERTS=1`, unless a LoRA rewrites the weights after the load
/// or `STRATA_EXPERT_MB` asks for the pools with an explicit slot budget.
pub(crate) fn map_wanted(m: &Model) -> bool {
    let lora_blocks_map = !m.loras.is_empty()
        && m.loras.iter().any(|l| l.entries.is_empty() || l.entries.keys().any(|n| n.contains("_exps.")));
    if !std::env::var_os("STRATA_MAP_EXPERTS").is_some_and(|v| v != "0") || lora_blocks_map { return false; }
    if std::env::var_os("STRATA_EXPERT_MB").is_some() {
        crate::say!("expert pages: STRATA_EXPERT_MB sets an explicit slot budget, so the experts go to the pools (STRATA_MAP_EXPERTS ignored)");
        return false;
    }
    true
}

impl ExpertCache {
    /// Allocate slots worth at most `budget` bytes for the layers in `range` (up to n_layer, or n_layer + 1 with the
    /// MTP layer) and fill them from the saved routing profile, or in layer order. `margin` is the `--vram-margin` of
    /// this device: the budget is built from free VRAM minus it, and a retry after a failed allocation sizes the
    /// slots the same way again. `arena`: `(allocation, bytes)` the one pool lives in instead, at its start
    /// (`--chunk dynamic` shares that allocation with the prefill buffer).
    pub fn new(m: &Model, gpu: &dyn Backend, budget: usize, margin: usize, range: std::ops::Range<usize>) -> anyhow::Result<ExpertCache> {
        Self::new_in(m, gpu, budget, margin, range, None)
    }

    pub fn new_in(m: &Model, gpu: &dyn Backend, budget: usize, margin: usize, range: std::ops::Range<usize>, arena: Option<(&Buf, usize)>)
        -> anyhow::Result<ExpertCache> {
        let n_layers = range.end;
        let c = &m.cfg;
        let n = c.n_expert;
        const MAX_POOL_FULL_BYTES: usize = 2048 << 20;
        let mut layers: Vec<Option<(usize, [Mat; 3])>> = Vec::new();
        let mut pool_specs: Vec<(usize, usize)> = Vec::new(); // (slot_bytes, experts in pool)
        for il in 0..n_layers {
            if !c.is_moe_layer(il) || !range.contains(&il) { layers.push(None); continue; }
            let mut off = 0;
            let mut mats = [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 0 }; 3];
            for (i, name) in MATS.iter().enumerate() {
                let t = m.w.layer(il, name)?.expert(0, n);
                mats[i] = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off, bytes: t.data.len() };
                off = (off + t.data.len()).next_multiple_of(16);  // GEMV kernels read 8-byte words
            }
            let pid = pool_specs
                .iter()
                .position(|&(sb, cnt)| sb == off && (cnt + n) * off <= MAX_POOL_FULL_BYTES)
                .unwrap_or_else(|| {
                    pool_specs.push((off, 0));
                    pool_specs.len() - 1
                });
            pool_specs[pid].1 += n;
            layers.push(Some((pid, mats)));
        }
        let total: usize = pool_specs.iter().map(|(b, k)| b * k).sum();
        let frac = (budget as f64 / total.max(1) as f64).min(1.0);
        let profile = std::env::var_os("STRATA_FIXED_EXPERTS").is_none().then(|| profile_path(m));
        let counts = profile.as_ref().and_then(|p| std::fs::read(p).ok())
            .filter(|b| b.len() >= 4 * c.n_layer * n)
            .map(|b| b.chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<_>>())
            .unwrap_or_default();
        if let Some(p) = profile.as_ref().filter(|_| frac < 1.0) {
            crate::say!("expert profile: {}{}", p.display(), if counts.is_empty() { " (none yet: written when the run ends)" } else { "" });
        }
        let mut long = counts;
        long.resize(n_layers * n, 0.0);
        // `counts` start from the profile at the size routing gives them in steady state (k experts per token, an
        // adapt every 8 tokens), so the first tokens of a run do not move the placement more than later ones.
        let steady = (c.n_expert_used * 8) as f32 / (1.0 - KEEP);
        let counts: Vec<f32> = long.chunks(n.max(1)).flat_map(|l| { let s = l.iter().sum::<f32>(); l.iter().map(move |x| if s > 0.0 { x * steady / s } else { 0.0 }) }).collect();

        let (host, mut mapped_guard) = match if map_wanted(m) { map_experts(m, gpu, &layers, crate::weights::fits_ram())? } else { None } {
            Some((h, r)) => (Some(h), MappedRangesGuard { gpu, ranges: r }),
            None => (None, MappedRangesGuard { gpu, ranges: Vec::new() }),
        };
        let mapped = host.is_some();
        if mapped { pool_specs.clear(); }
        let pools = match arena.filter(|_| !mapped) {
            Some((a, bytes)) => {
                let bytes = bytes.min(a.len());
                let total: usize = pool_specs.iter().map(|&(b, k)| b * k).sum();
                let frac = (bytes as f64 / total.max(1) as f64).min(1.0);
                let mut at = a.addr();
                let mut left = bytes;
                let mut out = Vec::with_capacity(pool_specs.len());
                for &(stride, k) in &pool_specs {
                    let cap = left / stride.max(1);
                    let slots = pool_slots(frac, k, 1).min(cap).max((cap > 0) as usize);
                    left -= slots * stride;
                    out.push(Pool { buf: Buf::new(at, slots * stride, a.clone()), slot_bytes: stride, owner: Vec::with_capacity(slots), home: slots });
                    at += (slots * stride) as u64;
                }
                out
            }
            None => alloc_pools(gpu, &pool_specs, frac, 0, margin)?,
        };
        let mut out: Vec<Option<LayerExperts>> = Vec::new();
        for (il, l) in layers.iter().enumerate() {
            out.push(match l {
                None => None,
                Some((pid, mats)) => {
                    // Mapped: slot = expert id, in the file's own layout.
                    let table: Vec<i32> = if mapped { (0..n as i32).collect() } else { vec![-1; n] };
                    let table_dev = { let b = gpu.zeros::<i32>(n)?; gpu.put(&table, &b, 0)?; b };
                    Some(LayerExperts { pool: *pid, mats: *mats, table, table_dev, host: host.as_ref().map(|h| h[il]) })
                }
            });
        }
        let prompt = vec![0.0; counts.len()];
        let mapped_ranges = std::mem::take(&mut mapped_guard.ranges);
        drop(mapped_guard);
        let mut cache = ExpertCache { pools, specs: pool_specs, margin, full: (0, 0), layers: out, n_expert: n, evict: None, counts, long, prompt, steady, profile, recorded: false, swaps: 0, mapped,
            mapped_ranges, arena: arena.is_some() && !mapped, poisoned: false };
        if mapped { return Ok(cache); }
        cache.fill(m, gpu, true)?;
        cache.full = (cache.slot_bytes_total(), cache.slots());
        Ok(cache)
    }

    /// Fill the empty pools, hottest expert first by `counts` (the profile at the load); ties (and no profile) keep
    fn fill(&mut self, m: &Model, gpu: &dyn Backend, load: bool) -> anyhow::Result<()> {
        debug_assert!(!self.mapped, "a mapped cache has no pools to fill");
        let n = self.n_expert;
        let mut order: Vec<usize> = (0..self.layers.len() * n).filter(|&i| self.layers[i / n].is_some()).collect();
        order.sort_by(|&a, &b| self.counts[b].total_cmp(&self.counts[a]).then(a.cmp(&b)));
        // The experts that fit, read ahead in upload order.
        let mut room: Vec<usize> = self.pools.iter().map(|p| p.buf.len() / p.slot_bytes).collect();
        let order: Vec<usize> = order.into_iter().filter(|&i| { let r = &mut room[self.layers[i / n].as_ref().unwrap().pool]; *r > 0 && { *r -= 1; true } }).collect();
        let pre = crate::weights::Prefetch::start();
        let mut rs = Vec::new();
        for &i in &order {
            for name in MATS { let t = m.w.layer(i / n, name)?.expert(i % n, n); rs.push((t.data.as_ptr() as usize, t.data.len())); }
        }
        pre.send(rs);
        // The hottest two thirds leave the page cache once on the card (`drop_cached`): loading a model larger than
        // RAM otherwise pushes out the experts the last prompt read, and the next prompt reads them from disk again.
        // The coldest third stays cached, since `swap` moves those off the card and decode then misses on them.
        // Gyro-S 54.5 GB, 30 GB RAM, second process after a cold one: first pp512 5.5 s -> 1.6 s, decode unchanged.
        let hot = order.len() * 2 / 3;
        for (k, i) in order.into_iter().enumerate() {
            let p = self.layers[i / n].as_ref().unwrap().pool;
            let slot = self.pools[p].owner.len();
            self.pools[p].owner.push(None);
            self.place(m, gpu, i / n, i % n, slot, false, if load && k < hot { Pages::Drop } else { Pages::Cold })?;
            self.pools[p].owner[slot] = Some((i / n, i % n));
        }
        for il in 0..self.layers.len() { self.sync_table(gpu, il)?; }
        Ok(())
    }

    /// Give the pools `budget` bytes, between one slot a pool and their size at the load, and fill them again with
    /// the hottest experts by the routing counts; the others run on the CPU. The old pools are freed before the new
    /// ones are allocated, so another program can have their VRAM. Graphs captured before hold the old addresses: the
    /// caller clears them. Returns whether the slots changed.
    pub fn resize(&mut self, m: &Model, gpu: &dyn Backend, budget: usize) -> anyhow::Result<bool> {
        if self.mapped || self.arena { return Ok(false); }
        let total: usize = self.specs.iter().map(|(b, k)| b * k).sum();
        let frac = (budget.min(self.full.0) as f64 / total.max(1) as f64).min(1.0);
        let want: Vec<usize> = self.specs.iter().map(|&(_, k)| pool_slots(frac, k, 1)).collect();
        if !self.poisoned && want.iter().zip(&self.pools).all(|(&w, p)| w == p.buf.len() / p.slot_bytes) { return Ok(false); }
        self.poisoned = true;
        for l in self.layers.iter_mut().flatten() { l.table.fill(-1); }
        self.pools.clear();
        // Queued work may still read the old pools; the backend frees them for good at this sync.
        gpu.sync_freed()?;
        self.pools = alloc_pools(gpu, &self.specs, frac, 1, self.margin)?;
        self.fill(m, gpu, false)?;
        self.poisoned = false;
        Ok(true)
    }

    /// Slots in the pools now, and their bytes and slots at the load.
    pub fn slots(&self) -> usize { self.pools.iter().map(|p| p.buf.len() / p.slot_bytes).sum() }
    pub fn full(&self) -> (usize, usize) { self.full }

    pub fn keep_evicted(&mut self, gpu: &dyn Backend, bytes: usize) -> bool {
        debug_assert!(self.arena && !self.mapped, "a host cache belongs to the pools of one arena");
        if self.evict.is_some() {
            crate::say!("prefill host cache: already reserved; the second request for {bytes} MB is ignored");
            return false;
        }
        if bytes == 0 { return false }
        let t = std::time::Instant::now();
        let mut buf = Vec::new();
        if buf.try_reserve_exact(bytes).is_err() { return false }
        buf.resize(bytes, 0);
        let pinned = match gpu.pin_host_rw(&buf) {
            Ok(p) => p,
            Err(e) => { crate::say!("prefill host cache: {e:#}; the copies stay through pageable memory"); false }
        };
        crate::say!("prefill host cache: {} MB of RAM reserved{p} ({:.1} s)", bytes >> 20, t.elapsed().as_secs_f64(),
            p = if pinned { ", page-locked" } else { "" });
        self.evict = Some(Evicted { buf, pinned, cap: bytes, used: 0, blocks: Vec::new(), at: std::collections::HashMap::new() });
        true
    }

    /// Release any host ranges registered with `gpu` (`map_experts` or `keep_evicted`).
    /// Call before `gpu` drops and while the mapped model file is still alive.
    pub fn unpin_mapped(&mut self, gpu: &dyn Backend) {
        for (start, len) in self.mapped_ranges.drain(..) {
            gpu.unpin_host(unsafe { std::slice::from_raw_parts(start as *const u8, len) });
        }
        if let Some(ev) = self.evict.as_mut() {
            if ev.pinned {
                gpu.unpin_host(&ev.buf);
                ev.pinned = false;
            }
        }
    }

    /// The end of the highest pool that holds a slot (the pools lie in index order in the arena; one that is not back
    /// to its `home` leaves a gap before the next).
    fn pools_end(&self) -> u64 {
        let first = self.pools.first().map_or(0, |p| p.buf.addr());
        self.pools.iter().filter(|p| p.buf.len() > 0).map(|p| p.buf.addr() + p.buf.len() as u64).max().unwrap_or(first)
    }

    pub(crate) fn fit_below(&mut self, m: &Model, gpu: &dyn Backend, limit: u64) -> anyhow::Result<(u64, bool)> {
        anyhow::ensure!(!gpu.beside_active(), "fit_below runs outside a block that splits the queues (beside, batch, a copy block), so its copies share one");
        anyhow::ensure!(self.arena, "fit_below moves the pools of one arena, not separately allocated ones");
        if self.pools.is_empty() { return Ok((limit, false)) }
        let mut changed = false;
        let (mut out, mut back) = (0, 0);
        let (mut out_bytes, mut back_bytes) = (0u64, 0u64);
        let mut dirty = vec![false; self.layers.len()];
        gpu.sync()?;
        let t = std::time::Instant::now();
        let mut guard: usize = self.pools.iter().map(|p| p.owner.len()).sum::<usize>() + 1;
        let mut out_why = "the slab is covered";
        while self.pools_end() > limit && guard > 0 {
            guard -= 1;
            let Some(p) = self.pools.iter().rposition(|q| !q.owner.is_empty()) else { out_why = "no pool with slots"; break };
            let stride = self.pools[p].slot_bytes;
            let last = self.pools[p].owner.len() - 1;
            let victim = self.coldest_slot(p).unwrap_or(last);
            let victim_owner = self.pools[p].owner[victim];
            if let Some((il, e)) = victim_owner {
                let put = match self.evict_put(gpu, p, il, e, victim) {
                    Ok(v) => v,
                    Err(err) => { let _ = gpu.sync(); self.sync_dirty(gpu, &dirty)?; return Err(err) }
                };
                if !put {
                    out_why = "host memory full";
                    break;
                }
            }
            let mut moved = None;
            if victim != last {
                if let Some((tl, te)) = self.pools[p].owner[last] {
                    if let Err(err) = gpu.dtod(&self.pools[p].buf, last * stride, &self.pools[p].buf, victim * stride, stride) {
                        if let Some((il, e)) = victim_owner {
                            if let Some(ev) = self.evict.as_mut() {
                                if let Some((o, b)) = ev.at.remove(&(il, e)) { ev.give(o, b); }
                            }
                        }
                        let _ = gpu.sync();
                        self.sync_dirty(gpu, &dirty)?;
                        return Err(err);
                    }
                    self.pools[p].owner[victim] = Some((tl, te));
                    self.layers[tl].as_mut().unwrap().table[te] = victim as i32;
                    moved = Some(tl);
                } else {
                    self.pools[p].owner[victim] = None;
                }
            }
            if let Some((il, e)) = victim_owner {
                self.layers[il].as_mut().unwrap().table[e] = -1;
                dirty[il] = true;
            }
            self.pools[p].owner.pop();
            let base = self.pools[p].buf.addr();
            let view = Buf::new(base, last * stride, self.pools[p].buf.clone());
            self.pools[p].buf = view;
            if let Some(tl) = moved { dirty[tl] = true; }
            changed = true;
            out += 1;
            out_bytes += stride as u64;
            out_why = "the slab is covered";
        }
        gpu.sync()?;
        let out_time = t.elapsed().as_secs_f64();
        let t = std::time::Instant::now();
        // Each pool goes back up to its `home` slots (never past the next pool or `limit`): first the experts it parked
        // for the buffer, then, where those ran out, the hottest of its experts that are off the card. A decode step
        // while the buffer is grown (the prompt's last tokens in `prefill_cached_body`) can swap parked experts in for
        // others, so a pool can have fewer parked experts than empty slots; stopping there left every pool after it
        // empty until the process ended.
        let mut back_why = "the pool strip is full";
        let mut fresh = 0;
        for p in 0..self.pools.len() {
            let stride = self.pools[p].slot_bytes;
            let addr = self.pools[p].buf.addr();
            let next = self.pools.get(p + 1).map_or(limit, |q| q.buf.addr().min(limit));
            let cap = next.min(addr + (self.pools[p].home * stride) as u64);
            while addr + (self.pools[p].buf.len() + stride) as u64 <= cap {
                let restored = match self.restore_slot(m, gpu, p, stride) {
                    Ok(v) => v,
                    Err(e) => { let _ = gpu.sync(); self.sync_dirty(gpu, &dirty)?; return Err(e) }
                };
                let Some((il, parked)) = restored else { back_why = "a pool has all its experts on the card"; break };
                dirty[il] = true;
                back += 1;
                fresh += !parked as usize;
                back_bytes += stride as u64;
                changed = true;
            }
        }
        self.release_parked();
        gpu.sync()?;
        let back_time = t.elapsed().as_secs_f64();
        for il in 0..dirty.len() {
            if dirty[il] { self.sync_table(gpu, il)?; }
        }
        let left = self.evict.as_ref().map_or((0, 0), |e| (e.live() >> 20, e.cap >> 20));
        if out + back > 0 {
            let fresh = if fresh > 0 { format!(", {fresh} of them read from the model") } else { String::new() };
            crate::say!("expert slots for the prefill buffer: {out} out ({out_why}) at {:.1} GB/s, {back} back ({back_why}{fresh}) at {:.1} GB/s; {} of {} MB of host copies in use; pools end {} MB {} the slab",
                rate(out_bytes, out_time), rate(back_bytes, back_time),
                left.0, left.1, self.pools_end().abs_diff(limit) >> 20, if self.pools_end() > limit { "above" } else { "below" });
        }
        Ok((self.pools_end(), changed))
    }

    fn coldest_slot(&self, p: usize) -> Option<usize> {
        let n = self.n_expert;
        let score = |s: usize| match self.pools[p].owner[s] {
            Some((il, e)) => self.counts[il * n + e] + 0.01 * self.long[il * n + e],
            None => f32::NEG_INFINITY,
        };
        (0..self.pools[p].owner.len()).min_by(|&a, &b| score(a).total_cmp(&score(b)))
    }

    fn evict_put(&mut self, gpu: &dyn Backend, p: usize, il: usize, e: usize, slot: usize) -> anyhow::Result<bool> {
        let Some(ev) = self.evict.as_mut() else { return Ok(false) };
        let stride = self.pools[p].slot_bytes;
        let Some(off) = ev.room(stride) else { return Ok(false) };
        if let Err(e) = gpu.dtoh_async(&self.pools[p].buf, slot * stride, &mut ev.buf[off..off + stride]) {
            ev.give(off, stride);
            return Err(e);
        }
        if let Some((o, b)) = ev.at.insert((il, e), (off, stride)) { ev.give(o, b); }
        Ok(true)
    }

    /// One more slot at the end of pool `p`: the hottest of the pool's experts with a host copy, else the hottest of
    /// its experts that are off the card, from the model. Returns its layer and whether it had a host copy; None when
    /// every expert of the pool is on the card.
    fn restore_slot(&mut self, m: &Model, gpu: &dyn Backend, p: usize, stride: usize)
        -> anyhow::Result<Option<(usize, bool)>> {
        let n = self.n_expert;
        let layers = &self.layers;
        let off_card = |il: usize, e: usize| layers[il].as_ref().is_some_and(|l| l.pool == p && l.table[e] < 0);
        let hot = |il: usize, e: usize| self.counts[il * n + e] + 0.01 * self.long[il * n + e];
        let best = |it: &mut dyn Iterator<Item = (usize, usize)>| it.filter(|&(il, e)| off_card(il, e))
            .max_by(|a, b| hot(a.0, a.1).total_cmp(&hot(b.0, b.1)).then(b.cmp(a)));
        let parked = self.evict.as_ref().and_then(|ev| best(&mut ev.at.keys().copied()));
        let mine = (0..layers.len()).filter(|&il| layers[il].as_ref().is_some_and(|l| l.pool == p));
        let pick = parked.or_else(|| best(&mut mine.flat_map(|il| (0..n).map(move |e| (il, e)))));
        let Some((il, e)) = pick else { return Ok(None) };
        let at = self.pools[p].buf.len();
        let view = Buf::new(self.pools[p].buf.addr(), at + stride, self.pools[p].buf.clone());
        let old = std::mem::replace(&mut self.pools[p].buf, view);
        let r = match parked.and_then(|k| self.evict.as_ref()?.at.get(&k).copied()) {
            Some((off, len)) => {
                let r = gpu.htod(&self.evict.as_ref().unwrap().buf[off..off + len], &self.pools[p].buf, at);
                if r.is_ok() {
                    let ev = self.evict.as_mut().unwrap();
                    ev.at.remove(&(il, e));
                    ev.give(off, len);
                    self.layers[il].as_mut().unwrap().table[e] = (at / stride) as i32;
                }
                r
            }
            None => place_in(&mut self.layers, &mut self.pools, n, m, gpu, il, e, at / stride, Pages::Cold),
        };
        if let Err(err) = r { self.pools[p].buf = old; return Err(err) }
        self.pools[p].owner.push(Some((il, e)));
        Ok(Some((il, parked.is_some())))
    }

    /// Host copies that no slot waits for any more: those of experts back on the card by another way (a decode swap
    /// placed them), and all of a pool that is back at its `home` size. Leftovers of one prompt would otherwise keep
    /// their room in the host cache for good.
    fn release_parked(&mut self) {
        let Some(ev) = self.evict.as_mut() else { return };
        let (layers, pools) = (&self.layers, &self.pools);
        let gone: Vec<_> = ev.at.keys().copied().filter(|&(il, e)| !layers[il].as_ref().is_some_and(|l| {
            l.table[e] < 0 && pools[l.pool].buf.len() / pools[l.pool].slot_bytes < pools[l.pool].home
        })).collect();
        for k in gone { if let Some((o, len)) = ev.at.remove(&k) { ev.give(o, len); } }
    }

    pub fn uncap(&mut self) {
        self.full = (self.specs.iter().map(|&(b, k)| b * k).sum(), self.specs.iter().map(|&(_, k)| k).sum());
    }

    /// Copy expert `e` of layer `il` into `slot` of its pool and point the table at it.
    fn place(&mut self, m: &Model, gpu: &dyn Backend, il: usize, e: usize, slot: usize, sync: bool, pages: Pages) -> anyhow::Result<()> {
        debug_assert!(!self.mapped, "a mapped cache reads every expert in place");
        if let Some(ev) = self.evict.as_mut() {
            if let Some(&(off, len)) = ev.at.get(&(il, e)) {
                let p = self.layers[il].as_ref().unwrap().pool;
                let stride = self.pools[p].slot_bytes;
                gpu.htod(&ev.buf[off..off + len], &self.pools[p].buf, slot * stride)?;
                self.layers[il].as_mut().unwrap().table[e] = slot as i32;
                ev.at.remove(&(il, e));
                ev.give(off, len);
                if sync { self.sync_table(gpu, il)?; }
                return Ok(());
            }
        }
        let n = self.n_expert;
        place_in(&mut self.layers, &mut self.pools, n, m, gpu, il, e, slot, pages)?;
        if sync { self.sync_table(gpu, il)?; }
        Ok(())
    }

    fn sync_table(&mut self, gpu: &dyn Backend, il: usize) -> anyhow::Result<()> { sync_table_at(&self.layers, gpu, il) }

    fn sync_dirty(&mut self, gpu: &dyn Backend, dirty: &[bool]) -> anyhow::Result<()> {
        for il in 0..dirty.len() {
            if dirty[il] { self.sync_table(gpu, il)?; }
        }
        Ok(())
    }

    // A part of a --device split holds layers up to the end of its range only; later layers have no experts here.
    pub fn layer(&self, il: usize) -> Option<&LayerExperts> { self.layers.get(il)?.as_ref() }
    /// (address of slot 0, bytes from one slot to the next) of the gate, up and down matrices of a layer. In a pool
    /// the three share the slot stride. Mapped, each is its tensor in the model file with that tensor's own stride.
    pub fn mat_addrs(&self, lx: &LayerExperts) -> [(u64, usize); 3] {
        match lx.host {
            Some(h) => [0, 1, 2].map(|i| (h[i], lx.mats[i].bytes)),
            None => { let p = &self.pools[lx.pool]; lx.mats.map(|m| (p.buf.addr() + m.off as u64, p.slot_bytes)) }
        }
    }
    pub fn mapped(&self) -> bool { self.mapped }
    /// Bytes the mapped experts hold in the model file: every expert's three tensors, in place. 0 with pools.
    pub fn mapped_bytes(&self) -> usize {
        if self.mapped { self.layers.iter().flatten().map(|l| l.mats.iter().map(|m| m.bytes).sum::<usize>()).sum::<usize>() * self.n_expert } else { 0 }
    }
    /// Cache slot of expert `e` in layer `il`, or -1.
    pub fn slot(&self, il: usize, e: usize) -> i32 { self.layers[il].as_ref().map_or(-1, |l| l.table[e]) }
    pub fn resident(&self, il: usize, e: usize) -> bool { self.layers[il].as_ref().is_some_and(|l| l.table[e] >= 0) }
    pub fn poisoned(&self) -> bool { self.poisoned }
    pub fn resident_count(&self) -> usize {
        if self.mapped {
            self.total_experts()
        } else {
            self.pools.iter().map(|p| p.owner.iter().filter(|o| o.is_some()).count()).sum()
        }
    }
    pub fn slot_bytes_total(&self) -> usize { self.pools.iter().map(|p| p.buf.len()).sum() }
    pub fn total_experts(&self) -> usize { self.layers.iter().flatten().count() * self.n_expert }

    /// Every expert of every layer of this cache is in VRAM: no routing can miss, so the CPU worker, the mailbox and
    /// `adapt` can all be skipped (the fast path of issue #34 R2).
    pub fn fully_resident(&self) -> bool { !self.poisoned && self.total_experts() > 0 && self.resident_count() == self.total_experts() }

    /// Whether every routed expert of MoE layer `il` is resident on the GPU.
    pub fn layer_fully_resident(&self, il: usize) -> bool {
        !self.poisoned
            && (self.mapped || self.layers.get(il).and_then(|l| l.as_ref()).is_some_and(|lx| lx.table.iter().all(|&s| s >= 0)))
    }

    /// Layers this cache holds (the model's, up to the MTP layer with a draft head).
    pub fn layers_len(&self) -> usize { self.layers.len() }

    fn residency_snapshot(&self) -> Vec<bool> {
        (0..self.layers.len()).map(|il| self.layer_fully_resident(il)).collect()
    }

    fn residency_changed(&self, prev: &[bool]) -> bool {
        prev.len() != self.layers.len()
            || (0..self.layers.len()).any(|il| self.layer_fully_resident(il) != prev[il])
    }

    /// Bytes the active experts of layer `il` read per token (`k` slots of the layer's pool): the layer's working
    /// set, logged at load and against `L2` in the prefetch decision.
    pub fn active_set_bytes(&self, il: usize, k: usize) -> usize {
        self.layers.get(il).and_then(|l| l.as_ref()).map_or(0, |l| k * if self.mapped { l.mats.iter().map(|m| m.bytes).sum() } else { self.pools[l.pool].slot_bytes })
    }

    /// Bytes one token reads from its routed experts: `active_set_bytes` over the layers of this cache.
    pub fn token_bytes(&self, k: usize) -> usize { (0..self.layers.len()).map(|il| self.active_set_bytes(il, k)).sum() }

    /// (expert table, slot base, slot stride, slot bytes) of layer `il`, for the prefetch kernel.
    pub fn prefetch_geom(&self, il: usize) -> Option<(u64, u64, usize, usize)> {
        let lx = self.layer(il).filter(|_| !self.mapped)?;
        let p = &self.pools[lx.pool];
        Some((lx.table_dev.addr(), p.buf.addr(), p.slot_bytes, p.slot_bytes))
    }

    pub fn record(&mut self, il: usize, ids: &[i32]) {
        self.recorded = true;
        for &e in ids {
            self.counts[il * self.n_expert + e as usize] += 1.0;
            self.long[il * self.n_expert + e as usize] += 1.0;
        }
    }

    /// Routing of a prefill chunk, for `settle`.
    pub fn record_prompt(&mut self, il: usize, ids: &[i32]) {
        for &e in ids { self.prompt[il * self.n_expert + e as usize] += 1.0; }
    }

    /// After a prefill: the prompt's routing joins `counts`, scaled back to steady-state size, and the placement
    /// follows. A long prompt still decides the placement the reply starts with.
    ///
    /// `keep_decode` (serve): the prompt blends in gently (25% of steady state) and swaps at most 10% of each pool's
    /// slots, then `counts` go back to what decode had learned, so a turn's tool output neither flushes the last
    /// reply's hot set nor erases its counts (#139). `STRATA_PREFILL_PROTECT=1` turns the gentle blend on elsewhere,
    /// `=0` off, `strict` swaps nothing. Not the default outside serve: on Qwen3.6-35B-A3B (8k prompt, 128-token
    /// reply, cold start) it lowered the reply's expert hit rate from 83% to 76%.
    /// Returns whether any layer's full-residency status changed (callers must clear captured graphs when `true`).
    pub fn settle(&mut self, m: &Model, gpu: &dyn Backend, keep_decode: bool) -> anyhow::Result<bool> {
        if self.mapped { self.prompt.fill(0.0); return Ok(false); }
        anyhow::ensure!(!self.poisoned, "expert cache is poisoned after a failed device table sync");
        let mut changed = false;
        let mode = std::env::var("STRATA_PREFILL_PROTECT").unwrap_or_default();
        if self.profile.is_some() && !mode.eq_ignore_ascii_case("strict") {
            let protect = if mode.is_empty() { keep_decode } else { mode != "0" };
            let kept = keep_decode.then(|| self.counts.clone());
            self.blend_prompt(protect);
            let max_swaps = if protect {
                let min_pool = self.pools.iter().map(|p| p.owner.len()).filter(|&l| l > 0).min().unwrap_or(0);
                (min_pool / 10).max(1)
            } else {
                usize::MAX
            };
            let res = self.swap(m, gpu, max_swaps);
            if let Some(k) = kept { self.counts = k; }
            self.prompt.fill(0.0);
            changed = res?;
            return Ok(changed);
        }
        self.prompt.fill(0.0);
        Ok(changed)
    }

    /// `settle`'s blend: per layer, add the prompt's routing (capped at 25% of steady state when `protect`) to
    /// `counts` and scale the layer back to steady-state size.
    fn blend_prompt(&mut self, protect: bool) {
        let n = self.n_expert;
        let prompt_cap = if protect { 0.25 * self.steady } else { f32::INFINITY };
        for il in 0..self.layers.len() {
            let r = il * n..(il + 1) * n;
            let psum: f32 = self.prompt[r.clone()].iter().sum();
            let pscale = if psum > prompt_cap { prompt_cap / psum } else { 1.0 };
            for i in r.clone() { self.counts[i] += self.prompt[i] * pscale; }
            let sum = self.counts[r.clone()].iter().sum::<f32>();
            if sum > self.steady { for i in r { self.counts[i] *= self.steady / sum; } }
        }
    }

    pub fn cold_experts(&self, il: usize) -> Vec<usize> {
        let Some(lx) = self.layer(il) else { return Vec::new(); };
        let base = il * self.n_expert;
        let score = |e: usize| self.counts[base + e] + 0.01 * self.long[base + e];
        let mut ids: Vec<_> = (0..self.n_expert).filter(|&e| lx.table[e] < 0).collect();
        ids.sort_unstable_by(|&a, &b| score(b).total_cmp(&score(a)).then(a.cmp(&b)));
        ids
    }

    /// Top `top_k` hottest non-resident experts of `next_il` (by short-term `counts`, falling back to `long`),
    /// returned as `(ptr, len)` mmap byte ranges for asynchronous NVMe read-ahead (`Prefetch::send`) while layer
    /// `il` computes on the GPU.
    pub fn cold_ranges_for_next(&self, m: &Model, next_il: usize, top_k: usize) -> Vec<(usize, usize)> {
        let Some(lx) = self.layers.get(next_il).and_then(|l| l.as_ref()) else { return Vec::new() };
        let n = self.n_expert;
        let base = next_il * n;
        let mut cands: Vec<usize> = (0..n).filter(|&e| lx.table[e] < 0).collect();
        if cands.is_empty() { return Vec::new(); }
        let score = |e: usize| self.counts[base + e] + 0.01 * self.long[base + e];
        smallest(&mut cands, top_k, |&a, &b| score(b).total_cmp(&score(a)));
        let mut rs = Vec::with_capacity(cands.len() * 3);
        for (name, mat) in MATS.iter().zip(&lx.mats) {
            let Ok(w) = m.w.layer(next_il, name) else { continue };
            for &e in &cands {
                rs.push((w.data.as_ptr() as usize + e * mat.bytes, mat.bytes));
            }
        }
        rs
    }

    /// Decay counts, then per pool swap up to `max_swaps` cold residents for clearly hotter missed experts.
    /// Returns whether any layer's full-residency status changed (callers must clear captured graphs when `true`).
    pub fn adapt(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<bool> {
        if self.mapped { return Ok(false); }
        if self.profile.is_none() { return Ok(false); }
        anyhow::ensure!(!self.poisoned, "expert cache is poisoned after a failed device table sync");
        for c in &mut self.counts { *c *= KEEP; }
        for c in &mut self.long { *c *= LONG_KEEP; }
        self.swap(m, gpu, max_swaps)
    }

    fn swap(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<bool> {
        anyhow::ensure!(!self.poisoned, "expert cache is poisoned after a failed device table sync");
        let prev = self.residency_snapshot();
        let n = self.n_expert;
        for p in 0..self.pools.len() {
            let mut hot: Vec<usize> = (0..self.counts.len())
                .filter(|&i| self.layers[i / n].as_ref().is_some_and(|l| l.pool == p && l.table[i % n] < 0)).collect();
            smallest(&mut hot, max_swaps, |&a, &b| self.counts[b].total_cmp(&self.counts[a]));
            let mut cold: Vec<usize> = (0..self.pools[p].owner.len()).collect();
            let cnt = |s: usize, me: &Self| match me.pools[p].owner[s] {
                Some((il, e)) => me.counts[il * n + e],
                None => f32::NEG_INFINITY,
            };
            smallest(&mut cold, max_swaps, |&a, &b| cnt(a, self).total_cmp(&cnt(b, self)));
            let mut touched = Vec::new();
            let mut failed: Option<anyhow::Error> = None;
            for (&h, &slot) in hot.iter().zip(&cold).take(max_swaps) {
                if self.pools[p].owner[slot].is_some() && self.counts[h] < 1.5 * cnt(slot, self) + 2.0 { break; }
                let old = self.pools[p].owner[slot];
                let (nil, ne) = (h / n, h % n);
                // Evict the old owner before writing into `slot`: if `place` fails midway, the
                // slot's device memory may be partially overwritten, so the old expert must remain
                // unmapped (-1) and `slot` stays unassigned (`None`).
                if let Some((oil, oe)) = old {
                    self.layers[oil].as_mut().unwrap().table[oe] = -1;
                    touched.push(oil);
                }
                self.pools[p].owner[slot] = None;
                match self.place(m, gpu, nil, ne, slot, false, Pages::Cold) {
                    Ok(()) => {
                        self.pools[p].owner[slot] = Some((nil, ne));
                        touched.push(nil);
                        self.swaps += 1;
                    }
                    Err(err) => {
                        // Ensure the incomplete target remains unmapped in the host table as well.
                        self.layers[nil].as_mut().unwrap().table[ne] = -1;
                        touched.push(nil);
                        failed = Some(err);
                        break;
                    }
                }
            }
            touched.sort_unstable();
            touched.dedup();
            let mut sync_err: Option<anyhow::Error> = None;
            for il in touched {
                if let Err(err) = self.sync_table(gpu, il) {
                    // Device table for `il` may still point at partially overwritten slots: poison
                    // the cache and clear host metadata for `il` so stale slots are never trusted.
                    self.poisoned = true;
                    if let Some(lx) = self.layers[il].as_mut() {
                        lx.table.fill(-1);
                    }
                    for pool in &mut self.pools {
                        for slot_owner in &mut pool.owner {
                            if slot_owner.is_some_and(|(l, _)| l == il) {
                                *slot_owner = None;
                            }
                        }
                    }
                    if sync_err.is_none() { sync_err = Some(err); }
                }
            }
            match (failed, sync_err) {
                (Some(place_err), Some(s_err)) => {
                    return Err(place_err.context(format!("expert swap failed and device table sync also failed: {s_err:#}")));
                }
                (Some(err), None) | (None, Some(err)) => return Err(err),
                (None, None) => {}
            }
        }
        Ok(self.residency_changed(&prev))
    }

    pub fn save_profile(&self) -> anyhow::Result<()> {
        let Some(profile) = &self.profile else { return Ok(()) };
        // A run that recorded nothing (a fully resident cache skips `record`) leaves the saved profile alone: writing
        // it back would at best repeat what was loaded and, on a first run without one, replace it with zeros (R2b).
        if !self.recorded { return Ok(()); }
        std::fs::create_dir_all(profile.parent().unwrap())?;
        // Layers of other caches (a model split over devices) keep the counts their caches saved.
        let existing: Vec<f32> = std::fs::read(profile).unwrap_or_default().chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        let moe: Vec<bool> = self.layers.iter().map(|l| l.is_some()).collect();
        let all = profile_update(&existing, self.n_expert, &self.long, &moe);
        std::fs::write(profile, all.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>())?;
        Ok(())
    }
}

/// The counts to save: `existing` (the file's, other caches' layers included) with every layer this cache holds
/// replaced by its `long` counts. Pure, so the "do not clobber the profile" rule is tested without a device.
fn profile_update(existing: &[f32], n_expert: usize, long: &[f32], moe: &[bool]) -> Vec<f32> {
    let mut all = existing.to_vec();
    all.resize(all.len().max(long.len()), 0.0);
    for (il, &held) in moe.iter().enumerate() {
        if held { all[il * n_expert..(il + 1) * n_expert].copy_from_slice(&long[il * n_expert..(il + 1) * n_expert]); }
    }
    all
}

/// The 2% a refused slot set gives up per retry. Small enough to leave a few percent of the room unused at worst, and
/// the refusal comes before any allocation, so the retries cost no VRAM work.
const RETRY_STEP: f64 = 0.98;

/// Share of the pools one slot set of `total` bytes asks for, from a failed attempt at `failed`, the backend's free
/// VRAM now (`free`) and `margin`, the `--vram-margin` the budget leaves free. The step is `RETRY_STEP` unless the
/// free figure is more than that below the failed size, which is where it adds something. Pure, so the retry rule is
/// tested without a device.
fn retry_frac(failed: f64, free: Option<usize>, margin: usize, total: usize) -> f64 {
    let step = failed * RETRY_STEP;
    let sized = free.map_or(step, |f| f.saturating_sub(margin) as f64 / total.max(1) as f64);
    // The freed pools leave more room than the failed attempt had, so a size above the step is the free figure lagging
    // our own frees (HIP adds recent frees back to sysfs) or another process taking the room: the step still shrinks.
    if sized < step { sized } else { step }
}

/// Keeps the `k` first elements of `v` in the order a stable sort by `cmp` gives, without sorting all of `v`.
fn smallest(v: &mut Vec<usize>, k: usize, cmp: impl Fn(&usize, &usize) -> std::cmp::Ordering) {
    let cmp = |a: &usize, b: &usize| cmp(a, b).then(a.cmp(b));
    if k < v.len() {
        v.select_nth_unstable_by(k, cmp);
        v.truncate(k);
    }
    v.sort_by(cmp);
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[test]
    fn the_host_cache_hands_out_its_blocks_and_takes_them_back() {
        let mut ev = Evicted { buf: vec![0; 1024], pinned: false, cap: 1024, used: 0, blocks: Vec::new(), at: Default::default() };
        let (a, b) = (ev.room(400).unwrap(), ev.room(400).unwrap());
        assert_eq!((a, b), (0, 400), "two live blocks, back to back");
        assert_eq!(ev.room(400), None, "the buffer is full");
        ev.give(a, 400);
        assert_eq!(ev.live(), 400, "the given block is free again");
        assert_eq!(ev.room(200), Some(0), "a smaller block takes the free room");
        assert_eq!(ev.room(200), Some(200), "and gives back what it does not need");
        assert_eq!(ev.live(), 800, "both halves are handed out, nothing is free");
        let mut ev = Evicted { buf: vec![0; 4096], pinned: false, cap: 4096, used: 0, blocks: Vec::new(), at: Default::default() };
        ev.give(0, 200);
        ev.give(200, 200);
        assert_eq!(ev.room(400), Some(0), "the free list is merged before it refuses");
    }

    /// A backend that only records what `map_experts` asks of it: `pin` says how each `pin_host` call answers, and
    /// `under` maps a host pointer to the device address `host_ptr` hands out (a `None` hides the range).
    struct StubPin {
        copy: Option<Box<dyn Fn(&[u8], u64) -> anyhow::Result<()> + Send + Sync>>,
        pin: Box<dyn Fn(usize) -> anyhow::Result<bool> + Send + Sync>,
        under: Vec<(usize, usize, u64)>,
        pinned: std::sync::Mutex<Vec<(usize, usize)>>,
        unpinned: std::sync::Mutex<usize>,
    }
    impl StubPin {
        fn new(pin: impl Fn(usize) -> anyhow::Result<bool> + Send + Sync + 'static, under: Vec<(usize, usize, u64)>) -> StubPin {
            StubPin { copy: None, pin: Box::new(pin), under, pinned: Default::default(), unpinned: Default::default() }
        }
        fn left_pinned(&self) -> usize { self.pinned.lock().unwrap().len() - *self.unpinned.lock().unwrap() }
    }
    pub(crate) fn copy_stub(copy: impl Fn(&[u8], u64) -> anyhow::Result<()> + Send + Sync + 'static) -> Box<dyn Backend> {
        let mut stub = StubPin::new(|_| Ok(false), vec![]);
        stub.copy = Some(Box::new(copy));
        Box::new(stub)
    }
    impl Backend for StubPin {
        fn name(&self) -> &'static str { "stub-pin" }
        fn device(&self) -> String { "stub pin".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(Buf::new(0x1000, bytes.max(1), ())) }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            self.copy.as_ref().map_or(Ok(()), |copy| copy(src, dst.addr() + off as u64))
        }
        fn dtoh(&self, _src: &Buf, _off: usize, _dst: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
        fn dtod(&self, _a: &Buf, _b: usize, _c: &Buf, _d: usize, _e: usize) -> anyhow::Result<()> { Ok(()) }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let v = vec![0u32; words.max(1)].into_boxed_slice();
            Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
        }
        fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
        fn kv_rows(&self) -> bool { true }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
            let ok = (self.pin)(data.as_ptr() as usize)?;
            if ok { self.pinned.lock().unwrap().push((data.as_ptr() as usize, data.len())); }
            Ok(ok)
        }
        fn pin_host_rw(&self, data: &[u8]) -> anyhow::Result<bool> {
            self.pin_host(data)
        }
        fn unpin_host(&self, data: &[u8]) {
            let mut u = self.unpinned.lock().unwrap();
            *u += self.pinned.lock().unwrap().iter().filter(|&&(s, n)| s == data.as_ptr() as usize && n == data.len()).count();
        }
        fn host_ptr(&self, data: &[u8]) -> Option<u64> {
            let (a, b) = (data.as_ptr() as usize, data.as_ptr() as usize + data.len());
            self.under.iter().find(|&&(s, e, _)| s <= a && b <= e).map(|&(s, _, d)| d + (a - s) as u64)
        }
        // The kernels this stub never runs.
        fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &crate::backend::GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemv(&self, _w: &crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &crate::backend::GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, y: u64, s: u64, b: u64, g: u64, d: u64, a: u64, o: u64, nk: usize, nv: usize, i: bool, dk: usize, dv: usize, sc: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
            let _ = (y, s, b, g, d, a, o, nk, nv, i, dk, dv, sc, t, ych, snap, nsnap);
            Ok(())
        }
        fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    /// Every way `map_experts` gives up ends in the pools and not in a half-registered file: no host mapping, a
    /// register error, a register that fails partway, and a model that does not fit in RAM. A success returns the
    /// tensors' device addresses. The switch and the fit answer are parameters, so no process-wide state moves here.
    #[test]
    fn map_experts_falls_back_cleanly() {
        let p = std::env::temp_dir().join(format!("strata-{}-map-experts.gguf", std::process::id()));
        crate::testutil::make_qwen3moe(&p);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();
        let mut layers = vec![None; m.cfg.n_layer];
        for (il, slot) in layers.iter_mut().enumerate() {
            if !m.cfg.is_moe_layer(il) { continue }
            let mut off = 0;
            let mut mats = [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 0 }; 3];
            for (i, name) in MATS.iter().enumerate() {
                let t = m.w.layer(il, name).unwrap().expert(0, m.cfg.n_expert);
                mats[i] = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off, bytes: t.data.len() };
                off = (off + t.data.len()).next_multiple_of(16);
            }
            *slot = Some((0, mats));
        }
        let under: Vec<(usize, usize, u64)> = g.expert_ranges().iter().map(|&(_, s, l)| (s, s + l, 0x1_0000_0000 + s as u64)).collect();

        let no_map = StubPin::new(|_| Ok(false), under.clone());
        assert!(map_experts(&m, &no_map, &layers, true).unwrap().is_none(), "a backend without mapped host memory falls back");
        assert_eq!(no_map.left_pinned(), 0);

        let err = StubPin::new(|_| Err(anyhow::anyhow!("hipHostRegister: out of resources")), under.clone());
        assert!(map_experts(&m, &err, &layers, true).unwrap().is_none(), "a register error falls back instead of ending the load");

        let big = StubPin::new(|_| Ok(true), under.clone());
        assert!(map_experts(&m, &big, &layers, false).unwrap().is_none(), "a model that does not fit RAM is not pinned");
        assert_eq!(big.left_pinned(), 0, "nothing is registered when the fit check fails");

        let ok = StubPin::new(|_| Ok(true), under.clone());
        let (addr, pinned_ranges) = map_experts(&m, &ok, &layers, true).unwrap().expect("every tensor is readable in place");
        let lx = layers.iter().position(Option::is_some).unwrap();
        let w = m.w.layer(lx, MATS[0]).unwrap();
        assert_eq!(addr[lx][0], ok.host_ptr(w.data).unwrap());
        assert_eq!(pinned_ranges.len(), ok.pinned.lock().unwrap().len());
        assert_eq!(ok.left_pinned(), pinned_ranges.len(), "a mapped file stays registered");
        let mut mapped_cache = fake(0, m.cfg.n_expert, 0, None);
        mapped_cache.mapped = true;
        mapped_cache.mapped_ranges = pinned_ranges;
        mapped_cache.unpin_mapped(&ok);
        assert_eq!(ok.left_pinned(), 0, "unpin_mapped releases every pinned expert range");
        assert!(mapped_cache.mapped_ranges.is_empty());

        // A register that fails partway releases what it took: the second range fails here.
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let half = StubPin::new(move |_| Ok(calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0), under.clone());
        assert!(map_experts(&m, &half, &layers, true).unwrap().is_none());
        assert_eq!(half.left_pinned(), 0, "the range the failed attempt registered is released again");

        // A layer past the model's tensors: the lookup fails, and the fallback releases what it registered.
        let mut gone = layers.clone();
        gone.push(gone.iter().find(|l| l.is_some()).unwrap().clone());
        let no_tensor = StubPin::new(|_| Ok(true), under.clone());
        assert!(map_experts(&m, &no_tensor, &gone, true).unwrap().is_none(), "a missing tensor cannot be read in place");
        assert_eq!(no_tensor.left_pinned(), 0, "the layers registered before the lookup are released");

        std::fs::remove_file(&p).ok();
    }

    /// `STRATA_EXPERT_MB` is an explicit choice of the pools, so it wins over the switch; a LoRA rewrites the
    /// weights after the load, so mapping them would read the file instead of the adapter.
    #[test]
    fn the_switch_yields_to_an_explicit_budget_and_to_lora() {
        let p = std::env::temp_dir().join(format!("strata-{}-map-wanted.gguf", std::process::id()));
        crate::testutil::make_qwen3moe(&p);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        let mut m = Model::load(&g).unwrap();
        let had = (std::env::var_os("STRATA_MAP_EXPERTS"), std::env::var_os("STRATA_EXPERT_MB"));
        unsafe {
            std::env::set_var("STRATA_MAP_EXPERTS", "1");
            std::env::remove_var("STRATA_EXPERT_MB");
        }
        assert!(map_wanted(&m));
        unsafe { std::env::set_var("STRATA_EXPERT_MB", "0") };
        assert!(!map_wanted(&m), "STRATA_EXPERT_MB=0 asks for every expert on the CPU");
        unsafe { std::env::remove_var("STRATA_EXPERT_MB") };
        m.loras.push(crate::model::Lora { scale: 1.0, alpha: 1.0, entries: Default::default() });
        assert!(!map_wanted(&m), "a LoRA's weights are not in the file");
        unsafe {
            match had.0 { Some(v) => std::env::set_var("STRATA_MAP_EXPERTS", v), None => std::env::remove_var("STRATA_MAP_EXPERTS") }
            if let Some(v) = had.1 { std::env::set_var("STRATA_EXPERT_MB", v) }
        }
        std::fs::remove_file(&p).ok();
    }

    /// `resize` keeps one slot a pool however small the budget (`min` 1), and the load never goes past a pool's
    /// experts; `new` (`min` 0) rounds down as before.
    /// A cache in one arena over `m`: pool `i` holds `slots[i]` experts of layer `layers[i]`, the pools back to back as
    /// `new_in` lays them out.
    fn arena_cache(m: &Model, layers: &[usize], slots: &[usize]) -> ExpertCache {
        let n = m.cfg.n_expert;
        let mut mats = [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 0 }; 3];
        let mut stride = 0;
        for (i, name) in MATS.iter().enumerate() {
            let t = m.w.layer(0, name).unwrap().expert(0, n);
            mats[i] = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off: stride, bytes: t.data.len() };
            stride = (stride + t.data.len()).next_multiple_of(16);
        }
        let mut at = 0x10_0000u64;
        let mut pools = Vec::new();
        let mut ls: Vec<Option<LayerExperts>> = (0..m.cfg.n_layer).map(|_| None).collect();
        for (p, (&il, &k)) in layers.iter().zip(slots).enumerate() {
            let mut table = vec![-1; n];
            for e in 0..k { table[e] = e as i32; }
            ls[il] = Some(LayerExperts { pool: p, mats, table, table_dev: Buf::new(0, 4 * n, ()), host: None });
            let owner = (0..k).map(|e| Some((il, e))).collect();
            pools.push(Pool { buf: Buf::new(at, k * stride, ()), slot_bytes: stride, owner, home: k });
            at += (k * stride) as u64;
        }
        let nl = m.cfg.n_layer;
        ExpertCache { pools, specs: vec![], margin: 0, full: (0, 0), layers: ls, n_expert: n, evict: None,
            counts: vec![0.0; nl * n], long: vec![0.0; nl * n], prompt: vec![0.0; nl * n], steady: 1.0, profile: None,
            recorded: false, swaps: 0, mapped: false, mapped_ranges: vec![], arena: true, poisoned: false }
    }

    /// A decode step while the buffer was grown swapped a parked expert in for a resident one, its pool had one host
    /// copy fewer than empty slots, and the shrink stopped there with every later pool empty.
    #[test]
    fn fit_below_gives_every_pool_its_slots_back_after_a_swap_took_a_parked_expert() {
        let path = std::env::temp_dir().join(format!("strata-{}-fit-below.gguf", std::process::id()));
        crate::testutil::make_qwen3moe_sized(&path, 3, 8);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let gpu = StubPin::new(|_| Ok(false), vec![]);
        let mut c = arena_cache(&m, &[0, 1, 2], &[6, 6, 6]);
        let stride = c.pools[0].slot_bytes;
        assert!(c.keep_evicted(&gpu, 64 * stride));
        let rest = c.pools_end();
        for round in 0..3 {
            // The buffer covers pool 2 and half of pool 1.
            let limit = rest - (9 * stride) as u64;
            let (end, _) = c.fit_below(&m, &gpu, limit).unwrap();
            assert!(end <= limit && c.slots() == 9, "grow {round}");
            // A decode swap (`swap`): a parked expert of pool 1 takes slot 0 from a resident one, and `place` uses up
            // its host copy.
            let e = (0..8).find(|&e| !c.resident(1, e)).unwrap();
            let (oil, oe) = c.pools[1].owner[0].unwrap();
            c.layers[oil].as_mut().unwrap().table[oe] = -1;
            c.pools[1].owner[0] = Some((1, e));
            c.layers[1].as_mut().unwrap().table[e] = 0;
            let ev = c.evict.as_mut().unwrap();
            if let Some((o, len)) = ev.at.remove(&(1, e)) { ev.give(o, len); }
            c.fit_below(&m, &gpu, rest).unwrap();
            for (p, pool) in c.pools.iter().enumerate() {
                assert_eq!(pool.owner.len(), pool.home, "shrink {round}: pool {p} is back at its load size");
                assert_eq!(pool.buf.len(), pool.home * stride, "shrink {round}: pool {p} spans its slots");
                for (s, &entry) in pool.owner.iter().enumerate() {
                    let (il, e) = entry.unwrap();
                    assert_eq!(c.slot(il, e), s as i32, "shrink {round}: table of ({il}, {e})");
                }
            }
            let resident: usize = (0..3).map(|il| (0..8).filter(|&e| c.resident(il, e)).count()).sum();
            assert_eq!(resident, 18, "shrink {round}: one table entry per slot");
            assert_eq!(c.evict.as_ref().unwrap().live(), 0, "shrink {round}: no host copy is left over");
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn pool_slots_keep_the_floor_and_the_ceiling() {
        assert_eq!(pool_slots(0.0, 256, 1), 1);
        assert_eq!(pool_slots(0.0, 256, 0), 0);
        assert_eq!(pool_slots(0.5, 255, 1), 127);
        assert_eq!(pool_slots(1.0, 256, 1), 256);
        assert_eq!(pool_slots(2.0, 256, 1), 256);
    }

    /// A cache over `layers` MoE layers of `n` experts with one pool of `layers * n` slots of 128 bytes; the first
    /// `resident` experts of every layer are placed. No model and no device: the placement flags are the whole state
    /// the fast path and `save_profile` read.
    fn fake(layers: usize, n: usize, resident: usize, profile: Option<PathBuf>) -> ExpertCache {
        let pool = Pool { buf: Buf::new(0, layers * n * 128, ()), slot_bytes: 128, owner: Vec::new(), home: layers * n };
        let ls = (0..layers).map(|_| Some(LayerExperts {
            pool: 0,
            mats: [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 128 }; 3],
            table: vec![-1; n],
            table_dev: Buf::new(0, 4 * n, ()),
            host: None,
        })).collect();
        let mut c = ExpertCache { pools: vec![pool], specs: vec![(128, layers * n)], margin: 0, full: (layers * n * 128, layers * n), layers: ls, n_expert: n, evict: None, counts: vec![0.0; layers * n],
            long: vec![0.0; layers * n], prompt: vec![0.0; layers * n], steady: 1.0, profile, recorded: false, swaps: 0, mapped: false, mapped_ranges: Vec::new(), arena: false, poisoned: false };
        for il in 0..layers {
            for e in 0..resident {
                c.pools[0].owner.push(Some((il, e)));
                c.layers[il].as_mut().unwrap().table[e] = e as i32;
            }
        }
        c
    }

    /// R2: the fast path needs *every* slot used; one expert left on the CPU keeps the mailbox path on.
    #[test]
    fn fully_resident_only_when_every_expert_is_placed() {
        assert!(fake(2, 4, 4, None).fully_resident());
        assert!(!fake(2, 4, 3, None).fully_resident());
        let empty = fake(0, 4, 0, None);
        assert_eq!(empty.total_experts(), 0);
        assert!(!empty.fully_resident(), "a cache without layers has nothing to be resident");
    }

    /// `STRATA_MAP_EXPERTS`: every expert resident, the table is the expert id, the matrices' addresses are the
    /// file's own tensors with their own strides, there is no prefetch geometry, and nothing can be resized.
    #[test]
    fn mapped_cache_has_no_pools_and_reads_each_tensor_where_it_lies() {
        let hosts = [[0x10000u64, 0x20000, 0x30000], [0x40000, 0x50000, 0x60000]];
        let layers = hosts.iter().map(|h| Some(LayerExperts {
            pool: 0,
            mats: [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 128 }; 3],
            table: (0..4).collect(),
            table_dev: Buf::new(0, 16, ()),
            host: Some(*h),
        })).collect();
        let mut c = ExpertCache {
            pools: vec![], specs: vec![], margin: 0, full: (0, 0), layers, n_expert: 4, counts: vec![0.0; 8], long: vec![0.0; 8],
            prompt: vec![0.0; 8], steady: 1.0, profile: None, recorded: false, swaps: 0, mapped: true, mapped_ranges: Vec::new(), evict: None, arena: false, poisoned: false,
        };
        assert!(c.mapped());
        assert!(c.fully_resident());
        assert_eq!(c.resident_count(), 8);
        assert_eq!(c.slot_bytes_total(), 0);
        assert_eq!(c.mapped_bytes(), 2 * 3 * 4 * 128);
        // Each matrix keeps its tensor's stride: 4 experts of 128 bytes.
        let lx = c.layer(1).unwrap();
        assert_eq!(c.mat_addrs(lx), [(0x40000, 128), (0x50000, 128), (0x60000, 128)]);
        assert_eq!(c.slot(1, 3), 3);
        assert_eq!(c.prefetch_geom(0), None, "nothing to prefetch into L2");
        assert_eq!(c.active_set_bytes(0, 2), 2 * 3 * 128);
        assert_eq!(c.token_bytes(2), 2 * 2 * 3 * 128);
        // No expert is ever cold, so nothing is prefetched or swapped.
        c.record_prompt(0, &[1, 1]);
        assert_eq!(c.cold_experts(0), Vec::<usize>::new(), "every expert is already read in place");
    }

    /// R1/R3: the working set logged at load is `k` slots per layer, summed per token.
    #[test]
    fn active_set_is_k_slots_per_layer() {
        let c = fake(3, 4, 2, None);
        assert_eq!(c.active_set_bytes(0, 8), 8 * 128);
        assert_eq!(c.active_set_bytes(9, 8), 0, "a layer outside the cache reads nothing");
        assert_eq!(c.token_bytes(8), 3 * 8 * 128);
    }

    /// R2b: a fully resident run records nothing, so `save_profile` must leave the file as it was (no zeroing of a
    /// saved profile, no creation of one).
    #[test]
    fn full_residency_does_not_clobber_the_saved_profile() {
        let d = std::env::temp_dir().join(format!("strata_profile_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("profile.f32");
        let before: Vec<u8> = [1.0f32; 8].iter().flat_map(|c| c.to_le_bytes()).collect();
        std::fs::write(&f, &before).unwrap();

        // Two layers in the file, one held by this cache: the other one is another device's.
        let mut c = fake(1, 4, 4, Some(f.clone()));
        assert!(c.fully_resident());
        c.save_profile().unwrap();
        assert_eq!(std::fs::read(&f).unwrap(), before, "a run without a record must not rewrite the profile");

        // A run that did record does write, and only for the layers this cache holds.
        c.record(0, &[1, 3]);
        c.save_profile().unwrap();
        let after: Vec<f32> = std::fs::read(&f).unwrap().chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        assert_eq!(&after[..4], &[0.0, 1.0, 0.0, 1.0]);
        assert_eq!(&after[4..], &[1.0; 4], "the other layer still holds its saved counts");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// R2b: the merge keeps the counts of layers owned by another cache (a model split over devices).
    #[test]
    fn profile_update_keeps_other_caches_layers() {
        let existing = [9.0f32; 8];
        let long = [1.0f32; 8];
        let all = profile_update(&existing, 4, &long, &[true, false]);
        assert_eq!(&all[..4], &[1.0; 4]);
        assert_eq!(&all[4..], &[9.0; 4]);
        let longer = profile_update(&existing, 4, &[1.0; 12], &[true, false, true]);
        assert_eq!(longer.len(), 12, "a longer profile grows without losing the file's counts");
    }

    /// A refused slot set gives up 2% per retry, and uses the free figure only when it is clearly lower. The run
    /// that measured the first version: after the drop HIP reports the old free again, so the figure says the failed
    /// size still fits and a rule that must shrink would stop after one 10% step, 0.7 GiB unused at margin 1024.
    #[test]
    fn retry_frac_steps_two_percent_unless_free_is_lower() {
        let total = 8 << 30;
        // 6 GiB free with a 1 GiB margin: 5/8 of the pool fits, further below the 2% step of 0.882.
        assert!((retry_frac(0.9, Some(6 << 30), 1 << 30, total) - 5.0 / 8.0).abs() < 1e-9);
        // Free below the margin asks for nothing.
        assert_eq!(retry_frac(0.5, Some(1 << 29), 1 << 30, total), 0.0);
        // A free figure that would grow the size, or only shrink it inside the 2% step, still gives up 2%.
        assert!((retry_frac(0.5, Some(8 << 30), 1 << 30, total) - 0.49).abs() < 1e-9);
        assert!((retry_frac(0.5, Some(5 << 30), 1 << 30, total) - 0.49).abs() < 1e-9);
        // No figure from the backend: the 2% step.
        assert!((retry_frac(0.5, None, 1 << 30, total) - 0.49).abs() < 1e-9);
    }

    #[test]
    fn prefill_protect_blends_gently_and_preserves_hot_decode_counts() {
        let mut c = fake(1, 4, 2, None);
        // Hot decode experts 0 and 1, then a huge prompt hitting cold experts 2 and 3.
        c.counts = vec![40.0, 40.0, 0.0, 0.0];
        c.steady = 80.0;
        c.record_prompt(0, &[2, 2, 2, 2, 3, 3, 3, 3]);
        // Protected, the prompt adds at most 0.25 * steady; the layer is scaled back to steady, the decode set stays hotter.
        c.blend_prompt(true);
        let s: f32 = c.counts.iter().sum();
        assert!((s - 80.0).abs() < 1e-3 && c.counts[0] > 8.0 * c.counts[2] && c.counts[2] > 0.0, "{:?}", c.counts);
    }

    /// Fault-injecting backend for `ExpertCache::swap` / `settle` tests: stores written bytes per
    /// allocated buffer so tests can inspect the device `table_dev`, can fail the Nth `htod` to a
    /// pool buffer (mid-expert partial overwrite), can fail `sync_table` writes to a specific
    /// `table_dev` address, and counts `graph_clear` calls.
    struct FaultBackend {
        next_addr: std::sync::atomic::AtomicU64,
        mem: std::sync::Mutex<std::collections::HashMap<u64, Vec<u8>>>,
        pool_addrs: std::sync::Mutex<std::collections::HashSet<u64>>,
        pool_htod_count: std::sync::atomic::AtomicUsize,
        fail_pool_htod_at: std::sync::atomic::AtomicUsize,
        fail_addr: std::sync::atomic::AtomicU64,
        graph_clears: std::sync::atomic::AtomicUsize,
    }
    impl FaultBackend {
        fn new() -> Self {
            Self {
                next_addr: std::sync::atomic::AtomicU64::new(0x1_0000),
                mem: Default::default(),
                pool_addrs: Default::default(),
                pool_htod_count: std::sync::atomic::AtomicUsize::new(0),
                fail_pool_htod_at: std::sync::atomic::AtomicUsize::new(usize::MAX),
                fail_addr: std::sync::atomic::AtomicU64::new(0),
                graph_clears: std::sync::atomic::AtomicUsize::new(0),
            }
        }
        fn track_pools(&self, cache: &ExpertCache) {
            let mut set = self.pool_addrs.lock().unwrap();
            set.clear();
            for p in &cache.pools {
                set.insert(p.buf.addr());
            }
            self.pool_htod_count.store(0, std::sync::atomic::Ordering::Relaxed);
        }
        fn read_table(&self, lx: &LayerExperts) -> Vec<i32> {
            let guard = self.mem.lock().unwrap();
            let bytes = guard.get(&lx.table_dev.addr()).expect("table_dev allocated");
            bytes.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect()
        }
    }
    impl Backend for FaultBackend {
        fn name(&self) -> &'static str { "fault-stub" }
        fn device(&self) -> String { "fault stub".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            let addr = self.next_addr.fetch_add(((len as u64).next_multiple_of(4096)).max(4096), std::sync::atomic::Ordering::Relaxed);
            self.mem.lock().unwrap().insert(addr, vec![0u8; len]);
            Ok(Buf::new(addr, len, ()))
        }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            let addr = dst.addr();
            if self.fail_addr.load(std::sync::atomic::Ordering::Relaxed) == addr {
                anyhow::bail!("injected sync_table failure at {addr:#x}");
            }
            if self.pool_addrs.lock().unwrap().contains(&addr) {
                let n = self.pool_htod_count.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if n == self.fail_pool_htod_at.load(std::sync::atomic::Ordering::Relaxed) {
                    anyhow::bail!("injected mid-expert htod failure #{n}");
                }
            }
            let mut guard = self.mem.lock().unwrap();
            let buf = guard.get_mut(&addr).expect("buffer exists");
            buf[off..off + src.len()].copy_from_slice(src);
            Ok(())
        }
        fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
            let guard = self.mem.lock().unwrap();
            let buf = guard.get(&src.addr()).expect("buffer exists");
            dst.copy_from_slice(&buf[off..off + dst.len()]);
            Ok(())
        }
        fn dtod(&self, a: &Buf, ao: usize, c: &Buf, co: usize, n: usize) -> anyhow::Result<()> {
            let mut guard = self.mem.lock().unwrap();
            let tmp = guard.get(&a.addr()).unwrap()[ao..ao + n].to_vec();
            guard.get_mut(&c.addr()).unwrap()[co..co + n].copy_from_slice(&tmp);
            Ok(())
        }
        fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
            if let Some(buf) = self.mem.lock().unwrap().get_mut(&dst.addr()) { buf.fill(0); }
            Ok(())
        }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn graph_clear(&self) -> anyhow::Result<()> {
            self.graph_clears.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let v = vec![0u32; words.max(1)].into_boxed_slice();
            Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
        }
        fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
        fn kv_rows(&self) -> bool { true }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &crate::backend::GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemv(&self, _w: &crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &crate::backend::GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_q(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _os: usize, _n: usize, _r: usize, _e: f32, _xq: u64, _res: u64) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _o: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _st: u64, _b: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _o: u64, _n: usize, _r: usize, _e: f32, _p: usize, _nr: usize, _st: u64, _b: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _q: u64, _s: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, y: u64, s: u64, b: u64, g: u64, d: u64, a: u64, o: u64, nk: usize, nv: usize, i: bool, dk: usize, dv: usize, sc: f32, t: usize, ych: usize, snap: u64, nsnap: usize) -> anyhow::Result<()> {
            let _ = (y, s, b, g, d, a, o, nk, nv, i, dk, dv, sc, t, ych, snap, nsnap);
            Ok(())
        }
        fn conv_seq(&self, _q: u64, _s: u64, _w: u64, _y: u64, _c: usize, _k: usize, _t: usize, _snap: u64, _ns: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _b: u64, _o: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _p: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _st: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wt: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _e: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _st: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _o: u64, _p: u64, _st: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wt: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wt: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _st: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _st: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
    }

    fn make_partial_moe_cache(tag: &str) -> (PathBuf, crate::gguf::Gguf, FaultBackend) {
        let p = std::env::temp_dir().join(format!("strata-{}-{tag}.gguf", std::process::id()));
        crate::testutil::make_qwen3moe(&p);
        let g = crate::gguf::Gguf::open(&p).unwrap();
        (p, g, FaultBackend::new())
    }

    /// Mid-swap `htod` failure (e.g., 2nd matrix of 3 fails after gate matrix already overwrote
    /// the slot) must leave BOTH the old partially-overwritten expert and the incomplete new
    /// expert unmapped (-1) in host and device tables, keep the slot unassigned (`None`), and
    /// remain recoverable on a subsequent healthy swap.
    #[test]
    fn swap_mid_htod_failure_unmaps_old_and_new_on_host_and_device() {
        let (p, g, stub) = make_partial_moe_cache("swap-htod-fail");
        let m = Model::load(&g).unwrap();
        // Size budget for half the experts so we have both resident and cold experts.
        let one_slot: usize = MATS.iter().map(|name| m.w.layer(0, name).unwrap().expert(0, m.cfg.n_expert).data.len()).sum::<usize>().next_multiple_of(16);
        let half = (m.cfg.n_layer * m.cfg.n_expert / 2).max(2);
        let mut cache = ExpertCache::new(&m, &stub, half * one_slot, 0, 0..m.cfg.n_layer).unwrap();
        cache.profile = Some(p.with_extension("profile"));
        let n = m.cfg.n_expert;
        let (oil, oe) = cache.pools[0].owner[0].expect("slot 0 initially occupied");
        let (nil, ne) = (0..m.cfg.n_layer)
            .flat_map(|il| (0..n).map(move |e| (il, e)))
            .find(|&(il, e)| cache.layer(il).is_some() && cache.slot(il, e) < 0)
            .expect("at least one cold expert");
        let prev_res = cache.resident_count();
        cache.counts.fill(10.0);
        cache.counts[oil * n + oe] = 0.0;
        cache.counts[nil * n + ne] = 100.0;

        // Fail the 2nd htod into the pool (matrix 0 already overwrote slot 0 in VRAM!).
        stub.track_pools(&cache);
        stub.fail_pool_htod_at.store(2, std::sync::atomic::Ordering::Relaxed);
        let err = cache.adapt(&m, &stub, 1).unwrap_err();
        assert!(err.to_string().contains("injected mid-expert htod failure"), "{err:#}");
        assert!(!cache.poisoned(), "device table sync succeeded so cache is consistent");
        assert_eq!(cache.slot(oil, oe), -1, "partially overwritten old expert must be unmapped in host table");
        assert_eq!(cache.slot(nil, ne), -1, "incomplete new expert must stay unmapped in host table");
        assert_eq!(stub.read_table(cache.layer(oil).unwrap())[oe], -1, "old expert must be -1 in device table");
        assert_eq!(stub.read_table(cache.layer(nil).unwrap())[ne], -1, "new expert must be -1 in device table");
        assert_eq!(cache.pools[0].owner[0], None, "failed slot must stay unassigned");
        assert_eq!(cache.resident_count(), prev_res - 1);
        assert!(!cache.layer_fully_resident(oil));

        // Subsequent healthy swap refills the unassigned slot cleanly.
        stub.fail_pool_htod_at.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
        cache.adapt(&m, &stub, 1).unwrap();
        assert_eq!(cache.slot(nil, ne), 0, "hot expert refills the empty slot");
        assert_eq!(stub.read_table(cache.layer(nil).unwrap())[ne], 0);
        assert_eq!(cache.pools[0].owner[0], Some((nil, ne)));
        assert_eq!(cache.resident_count(), prev_res);
        std::fs::remove_file(&p).ok();
    }

    /// When a multi-swap batch completes swap #0 and fails mid-`htod` on swap #1, swap #0 is
    /// synced cleanly while swap #1 leaves both its old and new experts at -1 on host and device.
    #[test]
    fn swap_second_htod_failure_commits_first_and_unmaps_second() {
        let (p, g, stub) = make_partial_moe_cache("swap-second-fail");
        let m = Model::load(&g).unwrap();
        let one_slot: usize = MATS.iter().map(|name| m.w.layer(0, name).unwrap().expert(0, m.cfg.n_expert).data.len()).sum::<usize>().next_multiple_of(16);
        let half = (m.cfg.n_layer * m.cfg.n_expert / 2).max(2);
        let mut cache = ExpertCache::new(&m, &stub, half * one_slot, 0, 0..m.cfg.n_layer).unwrap();
        cache.profile = Some(p.with_extension("profile"));
        let n = m.cfg.n_expert;
        let (oil0, oe0) = cache.pools[0].owner[0].unwrap();
        let (oil1, oe1) = cache.pools[0].owner[1].unwrap();
        let cold: Vec<(usize, usize)> = (0..m.cfg.n_layer)
            .flat_map(|il| (0..n).map(move |e| (il, e)))
            .filter(|&(il, e)| cache.layer(il).is_some() && cache.slot(il, e) < 0)
            .take(2)
            .collect();
        assert_eq!(cold.len(), 2);
        let ((nil0, ne0), (nil1, ne1)) = (cold[0], cold[1]);

        cache.counts.fill(10.0);
        cache.counts[oil0 * n + oe0] = 0.0;
        cache.counts[oil1 * n + oe1] = 1.0;
        cache.counts[nil0 * n + ne0] = 200.0;
        cache.counts[nil1 * n + ne1] = 150.0;

        // 3 matrices for swap #0 succeed; 2nd matrix of swap #1 (5th pool htod) fails.
        stub.track_pools(&cache);
        stub.fail_pool_htod_at.store(5, std::sync::atomic::Ordering::Relaxed);
        assert!(cache.adapt(&m, &stub, 2).is_err());

        // Swap #0 committed cleanly on host and device.
        assert_eq!(cache.slot(oil0, oe0), -1);
        assert_eq!(stub.read_table(cache.layer(oil0).unwrap())[oe0], -1);
        assert_eq!(cache.slot(nil0, ne0), 0);
        assert_eq!(stub.read_table(cache.layer(nil0).unwrap())[ne0], 0);
        // Swap #1 unmapped both old and new on host and device.
        assert_eq!(cache.slot(oil1, oe1), -1);
        assert_eq!(stub.read_table(cache.layer(oil1).unwrap())[oe1], -1);
        assert_eq!(cache.slot(nil1, ne1), -1);
        assert_eq!(stub.read_table(cache.layer(nil1).unwrap())[ne1], -1);
        assert_eq!(cache.pools[0].owner[1], None);
        std::fs::remove_file(&p).ok();
    }

    /// When `sync_table` fails, the cache must mark itself poisoned, clear host mappings for the
    /// unsynced layer, report non-residency, and reject subsequent `adapt`/`settle` calls.
    #[test]
    fn swap_sync_table_failure_poisons_cache_and_clears_layer() {
        let (p, g, stub) = make_partial_moe_cache("swap-sync-fail");
        let m = Model::load(&g).unwrap();
        let one_slot: usize = MATS.iter().map(|name| m.w.layer(0, name).unwrap().expert(0, m.cfg.n_expert).data.len()).sum::<usize>().next_multiple_of(16);
        let half = (m.cfg.n_layer * m.cfg.n_expert / 2).max(2);
        let mut cache = ExpertCache::new(&m, &stub, half * one_slot, 0, 0..m.cfg.n_layer).unwrap();
        cache.profile = Some(p.with_extension("profile"));
        let n = m.cfg.n_expert;
        let (oil, oe) = cache.pools[0].owner[0].unwrap();
        let (nil, ne) = (0..m.cfg.n_layer)
            .flat_map(|il| (0..n).map(move |e| (il, e)))
            .find(|&(il, e)| cache.layer(il).is_some() && cache.slot(il, e) < 0)
            .unwrap();
        cache.counts.fill(10.0);
        cache.counts[oil * n + oe] = 0.0;
        cache.counts[nil * n + ne] = 100.0;

        stub.track_pools(&cache);
        let fail_tbl = cache.layer(oil).unwrap().table_dev.addr();
        stub.fail_addr.store(fail_tbl, std::sync::atomic::Ordering::Relaxed);
        let err = cache.adapt(&m, &stub, 1).unwrap_err();
        assert!(err.to_string().contains("injected sync_table failure"), "{err:#}");
        assert!(cache.poisoned(), "failed table sync must poison the cache");
        assert!(!cache.layer_fully_resident(oil));
        assert!(!cache.fully_resident());
        assert_eq!(cache.slot(oil, oe), -1, "old expert must not remain mapped");
        for e in 0..n {
            assert_eq!(cache.slot(oil, e), -1, "all host entries of failed layer must be cleared");
        }
        // Subsequent adapt and settle calls are rejected once poisoned.
        stub.fail_addr.store(0, std::sync::atomic::Ordering::Relaxed);
        assert!(cache.adapt(&m, &stub, 1).is_err());
        assert!(cache.settle(&m, &stub, true).is_err());
        std::fs::remove_file(&p).ok();
    }

    /// `settle(..., keep_decode=true)` restores decode `counts` and clears `prompt` even when `swap` fails.
    #[test]
    fn settle_failure_restores_decode_counts_and_clears_prompt() {
        let (p, g, stub) = make_partial_moe_cache("settle-fail");
        let m = Model::load(&g).unwrap();
        let one_slot: usize = MATS.iter().map(|name| m.w.layer(0, name).unwrap().expert(0, m.cfg.n_expert).data.len()).sum::<usize>().next_multiple_of(16);
        let half = (m.cfg.n_layer * m.cfg.n_expert / 2).max(2);
        let mut cache = ExpertCache::new(&m, &stub, half * one_slot, 0, 0..m.cfg.n_layer).unwrap();
        cache.profile = Some(p.with_extension("profile"));
        let n = m.cfg.n_expert;
        let (oil, oe) = cache.pools[0].owner[0].unwrap();
        let (nil, ne) = (0..m.cfg.n_layer)
            .flat_map(|il| (0..n).map(move |e| (il, e)))
            .find(|&(il, e)| cache.layer(il).is_some() && cache.slot(il, e) < 0)
            .unwrap();
        cache.counts.fill(10.0);
        cache.counts[oil * n + oe] = 0.0;
        let saved_counts = cache.counts.clone();
        cache.steady = 1000.0;
        cache.record_prompt(nil, &[ne as i32; 64]);

        stub.track_pools(&cache);
        stub.fail_pool_htod_at.store(1, std::sync::atomic::Ordering::Relaxed);
        assert!(cache.settle(&m, &stub, true).is_err());
        assert_eq!(cache.counts, saved_counts, "keep_decode counts must be restored on settle error");
        assert!(cache.prompt.iter().all(|&x| x == 0.0), "prompt counts must be cleared on settle error");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn unpin_mapped_releases_evicted_host_cache_pin() {
        let stub = StubPin::new(|_| Ok(true), Vec::new());
        let mut c = fake(1, 4, 2, None);
        c.arena = true;
        assert!(c.keep_evicted(&stub, 4096));
        assert_eq!(stub.left_pinned(), 1, "keep_evicted pinned the host buffer");
        c.unpin_mapped(&stub);
        assert_eq!(stub.left_pinned(), 0, "unpin_mapped must release the pinned host cache buffer");
        // Idempotent second call must not double-unpin.
        c.unpin_mapped(&stub);
        assert_eq!(stub.left_pinned(), 0);
    }
}
