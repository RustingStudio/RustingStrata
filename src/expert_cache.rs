//! Per-expert VRAM cache for routed experts. Experts of equal byte size share a pool of slots; each slot holds one
//! expert's gate, up and down matrices back to back. A per-layer table maps expert id to slot (-1 = on the CPU).
//! Routing counts decay over time; `adapt` swaps the coldest resident experts for the hottest missed ones.

use crate::backend::{Backend, Buf, INDIRECT_STRIDE_FLAG};
use crate::model::Model;
use crate::quant::GgmlType;
use std::path::PathBuf;

/// Addressing mode for routed experts in `ExpertCache`.
/// - `Contiguous` (default): all slots of a pool occupy one contiguous GPU buffer (`base + slot * slot_bytes`).
/// - `Indirect` (opt-in via `STRATA_EXPERT_ADDRESSING=indirect`): slots of a pool may reside across multiple
///   independent GPU allocations (`Segment`s), resolved via a device `u64` address table (`slot_addrs_dev`).
///   Architectural reference: independent per-expert device addressing in PolyStrata (`proto/hip-segmented-expert-cache`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertAddressing {
    Contiguous,
    Indirect,
}

impl ExpertAddressing {
    pub fn parse(raw: Option<&str>) -> Self {
        match raw.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("indirect") => Self::Indirect,
            _ => Self::Contiguous,
        }
    }

    pub fn from_env() -> Self {
        Self::parse(std::env::var("STRATA_EXPERT_ADDRESSING").ok().as_deref())
    }
}

/// Target segment size in bytes for indirect expert addressing (`STRATA_EXPERT_SEGMENT_MB`, default 64 MiB, [1, 512]).
fn indirect_segment_bytes() -> usize {
    let mb = std::env::var("STRATA_EXPERT_SEGMENT_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(64)
        .clamp(1, 512);
    mb << 20
}

/// Per-resize telemetry recorded by `ExpertCache::resize()` for budget verification and benchmarking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResizeTelemetry {
    pub requested_budget_bytes: u64,
    pub effective_budget_bytes: u64,
    pub actual_allocated_bytes: u64,
    pub weight_htod_bytes: u64,
    pub metadata_htod_bytes: u64,
    pub dtod_bytes: u64,
    pub retained_weight_bytes: u64,
    pub released_gpu_bytes: u64,
    pub allocated_gpu_bytes: u64,
    pub evicted_experts: usize,
    pub relocated_experts: usize,
    pub admitted_experts: usize,
    pub reused_logical_slots: usize,
}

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

struct Segment {
    buf: Buf,
    slots: usize,
}

/// `home`: the slots the pool had when it was made; `fit_below` gives a pool back up to it, never past.
struct Pool {
    buf: Buf,
    segments: Vec<Segment>,
    slot_bytes: usize,
    capacity: usize,
    owner: Vec<Option<(usize, usize)>>,
    slot_locs: Vec<Option<(usize, usize)>>,
    slot_addrs: Vec<u64>,
    slot_addrs_dev: Option<Buf>,
    home: usize,
}

impl Pool {
    fn contiguous(buf: Buf, slot_bytes: usize, slots: usize) -> Self {
        Self {
            buf,
            segments: Vec::new(),
            slot_bytes,
            capacity: slots,
            owner: Vec::with_capacity(slots),
            slot_locs: Vec::new(),
            slot_addrs: Vec::new(),
            slot_addrs_dev: None,
            home: slots,
        }
    }

    fn is_indirect(&self) -> bool { self.slot_addrs_dev.is_some() }

    fn slot_cap(&self) -> usize {
        if self.is_indirect() { self.segments.iter().map(|s| s.slots).sum() } else { self.buf.len() / self.slot_bytes }
    }

    fn resident_count(&self) -> usize {
        self.owner.iter().filter(|x| x.is_some()).count()
    }

    fn total_bytes(&self) -> usize {
        if self.is_indirect() { self.segments.iter().map(|s| s.buf.len()).sum() } else { self.buf.len() }
    }

    fn slot_buf_and_off(&self, slot: usize) -> anyhow::Result<(&Buf, usize)> {
        if self.is_indirect() {
            let Some((seg_idx, off)) = self.slot_locs.get(slot).and_then(|x| *x) else {
                anyhow::bail!("indirect expert slot {slot} has no backing segment");
            };
            let seg = self.segments.get(seg_idx).ok_or_else(|| anyhow::anyhow!("indirect segment {seg_idx} out of range"))?;
            Ok((&seg.buf, off))
        } else {
            Ok((&self.buf, slot * self.slot_bytes))
        }
    }

    fn slot_addr(&self, slot: usize) -> u64 {
        if self.is_indirect() {
            self.slot_addrs.get(slot).copied().unwrap_or(0)
        } else {
            self.buf.addr() + (slot * self.slot_bytes) as u64
        }
    }

    fn alloc_logical_slot(&mut self) -> Option<(usize, bool)> {
        if let Some(s) = self.owner.iter().position(|o| o.is_none()) {
            return Some((s, true));
        }
        if self.owner.len() < self.capacity {
            let s = self.owner.len();
            self.owner.push(None);
            return Some((s, false));
        }
        None
    }

    fn vacant_physical_slots(&self, max_seg_exclusive: usize) -> Vec<(usize, usize)> {
        let mut occupied = std::collections::HashSet::new();
        for loc in self.slot_locs.iter().flatten() { occupied.insert(*loc); }
        let mut out = Vec::new();
        for (si, seg) in self.segments.iter().enumerate().take(max_seg_exclusive) {
            for k in 0..seg.slots {
                let key = (si, k * self.slot_bytes);
                if !occupied.contains(&key) { out.push(key); }
            }
        }
        out
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Pages { Drop, Cold }

fn place_in(layers: &mut [Option<LayerExperts>], pools: &mut [Pool], n_expert: usize, m: &Model, gpu: &dyn Backend,
            il: usize, e: usize, slot: usize, pages: Pages, weight_htod: &mut u64) -> anyhow::Result<()> {
    let lx = layers[il].as_mut().unwrap();
    let mats = lx.mats;
    let pool = &mut pools[lx.pool];
    let buf_addr = {
        let (buf, base_off) = pool.slot_buf_and_off(slot)?;
        for (name, mat) in MATS.iter().zip(&mats) {
            let t = m.w.layer(il, name)?.expert(e, n_expert);
            let o = base_off + mat.off;
            debug_assert_eq!(t.data.len(), mat.bytes);
            gpu.htod(t.data, buf, o)?;
            *weight_htod += t.data.len() as u64;
            match pages {
                Pages::Drop => crate::weights::drop_cached(t.data),
                Pages::Cold => crate::weights::cold(t.data),
            }
        }
        buf.addr() + base_off as u64
    };
    if pool.is_indirect() {
        pool.slot_addrs[slot] = buf_addr;
    }
    lx.table[e] = slot as i32;
    Ok(())
}

fn sync_table_at(layers: &[Option<LayerExperts>], gpu: &dyn Backend, il: usize, meta_htod: &mut u64) -> anyhow::Result<()> {
    if let Some(lx) = layers[il].as_ref() {
        gpu.put(&lx.table, &lx.table_dev, 0)?;
        *meta_htod += (lx.table.len() * std::mem::size_of::<i32>()) as u64;
    }
    Ok(())
}

fn sync_table_entry(layers: &[Option<LayerExperts>], gpu: &dyn Backend, il: usize, e: usize, meta_htod: &mut u64) -> anyhow::Result<()> {
    if let Some(lx) = layers[il].as_ref() {
        let v = lx.table[e];
        gpu.put(&[v], &lx.table_dev, e)?;
        *meta_htod += std::mem::size_of::<i32>() as u64;
    }
    Ok(())
}

fn sync_addr_table_at(pools: &[Pool], gpu: &dyn Backend, p: usize, meta_htod: &mut u64) -> anyhow::Result<()> {
    if let Some(dev) = pools.get(p).and_then(|pool| pool.slot_addrs_dev.as_ref()) {
        let addrs = &pools[p].slot_addrs;
        gpu.put(addrs, dev, 0)?;
        *meta_htod += (addrs.len() * std::mem::size_of::<u64>()) as u64;
    }
    Ok(())
}

fn sync_addr_entry(pools: &[Pool], gpu: &dyn Backend, p: usize, slot: usize, meta_htod: &mut u64) -> anyhow::Result<()> {
    if let Some(dev) = pools.get(p).and_then(|pool| pool.slot_addrs_dev.as_ref()) {
        let addr = pools[p].slot_addrs[slot];
        gpu.put(&[addr], dev, slot)?;
        *meta_htod += std::mem::size_of::<u64>() as u64;
    }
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
fn alloc_pools(gpu: &dyn Backend, specs: &[(usize, usize)], mut frac: f64, min: usize, margin: usize, addressing: ExpertAddressing) -> anyhow::Result<Vec<Pool>> {
    let total: usize = specs.iter().map(|(b, k)| b * k).sum();
    let seg_target = indirect_segment_bytes();
    loop {
        let r = specs.iter().map(|&(slot_bytes, k)| {
            let slots = pool_slots(frac, k, min);
            if addressing == ExpertAddressing::Indirect && slots > 0 {
                let mut per_seg = (seg_target / slot_bytes.max(1)).max(1);
                if slots >= 2 && per_seg >= slots {
                    per_seg = (slots / 2).max(1);
                }
                let mut segments = Vec::new();
                let max_slots = k.max(slots);
                let mut slot_locs = vec![None; max_slots];
                let mut next_slot = 0usize;
                let mut left = slots;
                while left > 0 {
                    let take = left.min(per_seg);
                    let buf = gpu.zeros::<u8>(take * slot_bytes)?;
                    let seg_idx = segments.len();
                    for s in 0..take {
                        slot_locs[next_slot] = Some((seg_idx, s * slot_bytes));
                        next_slot += 1;
                    }
                    segments.push(Segment { buf, slots: take });
                    left -= take;
                }
                let slot_addrs_dev = gpu.zeros::<u64>(max_slots)?;
                Ok(Pool {
                    buf: Buf::new(0, 0, ()),
                    segments,
                    slot_bytes,
                    capacity: max_slots,
                    owner: vec![None; max_slots],
                    slot_locs,
                    slot_addrs: vec![0u64; max_slots],
                    slot_addrs_dev: Some(slot_addrs_dev),
                    home: slots,
                })
            } else {
                Ok(Pool::contiguous(gpu.zeros::<u8>(slots * slot_bytes)?, slot_bytes, slots))
            }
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

struct Evicted { buf: Vec<u8>, cap: usize, used: usize, blocks: Vec<(usize, usize)>, at: std::collections::HashMap<(usize, usize), (usize, usize)> }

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
    arena: bool,
    addressing: ExpertAddressing,
    poisoned: bool,
    weight_htod_bytes: u64,
    metadata_htod_bytes: u64,
    dtod_bytes: u64,
    last_resize: ResizeTelemetry,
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
fn map_experts(m: &Model, gpu: &dyn Backend, layers: &[Option<(usize, [Mat; 3])>], fits_ram: bool) -> anyhow::Result<Option<Vec<[u64; 3]>>> {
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
    crate::say!("expert pages: {} MB of the model file mapped for the GPU in {:.1} s, every expert is read in place (STRATA_MAP_EXPERTS)", bytes >> 20, t0.elapsed().as_secs_f64());
    Ok(Some(out))
}

/// Whether the experts are read in place: `STRATA_MAP_EXPERTS=1`, unless a LoRA rewrites the weights after the load
/// or `STRATA_EXPERT_MB` asks for the pools with an explicit slot budget.
pub(crate) fn map_wanted(m: &Model) -> bool {
    if !std::env::var_os("STRATA_MAP_EXPERTS").is_some_and(|v| v != "0") || !m.loras.is_empty() { return false; }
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
        Self::new_with_addressing(m, gpu, budget, margin, range, arena, ExpertAddressing::from_env())
    }

    fn new_with_addressing(m: &Model, gpu: &dyn Backend, budget: usize, margin: usize, range: std::ops::Range<usize>,
                           arena: Option<(&Buf, usize)>, requested_addr: ExpertAddressing) -> anyhow::Result<Self> {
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

        let host = if map_wanted(m) { map_experts(m, gpu, &layers, crate::weights::fits_ram())? } else { None };
        let mapped = host.is_some();
        if mapped { pool_specs.clear(); }
        let addressing = if requested_addr == ExpertAddressing::Indirect {
            if mapped || arena.is_some() {
                crate::say!("expert addressing: indirect mode is not used with mapped or arena-backed caches; keeping contiguous");
                ExpertAddressing::Contiguous
            } else if !gpu.moe_indirect_supported() {
                crate::say!("expert addressing: backend {} does not support indirect MoE addressing; keeping contiguous", gpu.name());
                ExpertAddressing::Contiguous
            } else {
                ExpertAddressing::Indirect
            }
        } else {
            ExpertAddressing::Contiguous
        };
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
                    out.push(Pool::contiguous(Buf::new(at, slots * stride, a.clone()), stride, slots));
                    at += (slots * stride) as u64;
                }
                out
            }
            None => alloc_pools(gpu, &pool_specs, frac, 0, margin, addressing)?,
        };
        let mut out: Vec<Option<LayerExperts>> = Vec::new();
        let mut metadata_htod_bytes = 0u64;
        for (il, l) in layers.iter().enumerate() {
            out.push(match l {
                None => None,
                Some((pid, mats)) => {
                    // Mapped: slot = expert id, in the file's own layout.
                    let table: Vec<i32> = if mapped { (0..n as i32).collect() } else { vec![-1; n] };
                    let table_dev = { let b = gpu.zeros::<i32>(n)?; gpu.put(&table, &b, 0)?; b };
                    metadata_htod_bytes += (table.len() * std::mem::size_of::<i32>()) as u64;
                    Some(LayerExperts { pool: *pid, mats: *mats, table, table_dev, host: host.as_ref().map(|h| h[il]) })
                }
            });
        }
        let prompt = vec![0.0; counts.len()];
        let mut cache = ExpertCache { pools, specs: pool_specs, margin, full: (0, 0), layers: out, n_expert: n, evict: None, counts, long, prompt, steady, profile, recorded: false, swaps: 0, mapped,
            arena: arena.is_some() && !mapped, addressing, poisoned: false, weight_htod_bytes: 0, metadata_htod_bytes, dtod_bytes: 0, last_resize: ResizeTelemetry::default() };
        if mapped { return Ok(cache); }
        cache.fill(m, gpu, true)?;
        cache.full = (cache.slot_bytes_total(), cache.slots());
        if cache.indirect() {
            crate::say!("expert addressing: indirect ({} segments across {} pools, address table {} bytes)",
                cache.segment_count(), cache.pools.len(), cache.address_table_bytes());
        }
        Ok(cache)
    }

    /// Fill the empty pools, hottest expert first by `counts` (the profile at the load); ties (and no profile) keep
    fn fill(&mut self, m: &Model, gpu: &dyn Backend, load: bool) -> anyhow::Result<()> {
        debug_assert!(!self.mapped, "a mapped cache has no pools to fill");
        let n = self.n_expert;
        let mut order: Vec<usize> = (0..self.layers.len() * n).filter(|&i| self.layers[i / n].is_some()).collect();
        order.sort_by(|&a, &b| self.counts[b].total_cmp(&self.counts[a]).then(a.cmp(&b)));
        // The experts that fit, read ahead in upload order.
        let mut room: Vec<usize> = self.pools.iter().map(|p| p.slot_cap()).collect();
        let order: Vec<usize> = order.into_iter().filter(|&i| { let r = &mut room[self.layers[i / n].as_ref().unwrap().pool]; *r > 0 && { *r -= 1; true } }).collect();
        let pre = crate::weights::Prefetch::start();
        let mut rs = Vec::new();
        for &i in &order {
            for name in MATS { let t = m.w.layer(i / n, name)?.expert(i % n, n); rs.push((t.data.as_ptr() as usize, t.data.len())); }
        }
        pre.send(rs);
        let hot = order.len() * 2 / 3;
        let mut next_slot = vec![0usize; self.pools.len()];
        for (k, i) in order.into_iter().enumerate() {
            let p = self.layers[i / n].as_ref().unwrap().pool;
            let slot = next_slot[p];
            next_slot[p] += 1;
            if self.pools[p].is_indirect() {
                self.pools[p].owner[slot] = Some((i / n, i % n));
            } else {
                self.pools[p].owner.push(Some((i / n, i % n)));
            }
            self.place(m, gpu, i / n, i % n, slot, false, if load && k < hot { Pages::Drop } else { Pages::Cold })?;
        }
        for p in 0..self.pools.len() { sync_addr_table_at(&self.pools, gpu, p, &mut self.metadata_htod_bytes)?; }
        for il in 0..self.layers.len() { self.sync_table(gpu, il)?; }
        Ok(())
    }

    /// Disable inference before attempting cleanup. Keep ownership of all allocations even if cleanup fails.
    fn quarantine(&mut self, gpu: &dyn Backend, cause: anyhow::Error) -> anyhow::Error {
        self.poisoned = true;
        let mut failures = Vec::new();
        for il in 0..self.layers.len() {
            if let Some(lx) = self.layers[il].as_mut() {
                lx.table.fill(-1);
                if let Err(err) = self.sync_table(gpu, il) {
                    failures.push(format!("clearing layer {il} expert table: {err:#}"));
                }
            }
        }
        for p in 0..self.pools.len() {
            self.pools[p].owner.fill(None);
            self.pools[p].slot_addrs.fill(0);
            if let Err(err) = sync_addr_table_at(&self.pools, gpu, p, &mut self.metadata_htod_bytes) {
                failures.push(format!("clearing pool {p} slot addresses: {err:#}"));
            }
        }
        if let Err(err) = gpu.graph_clear() {
            failures.push(format!("invalidating GPU graphs: {err:#}"));
        }
        let mut context = String::from("expert cache quarantined");
        if !failures.is_empty() {
            context.push_str(" (");
            context.push_str(&failures.join(", "));
            context.push(')');
        }
        cause.context(context)
    }

    pub fn is_poisoned(&self) -> bool { self.poisoned }

    pub(crate) fn ensure_available(&self) -> anyhow::Result<()> {
        anyhow::ensure!(!self.poisoned, "expert cache is quarantined after an unrecoverable GPU cache error");
        Ok(())
    }

    fn rollback(&mut self, gpu: &dyn Backend, err: anyhow::Error, restored: anyhow::Result<()>) -> anyhow::Error {
        match restored {
            Ok(()) => err,
            Err(rollback) => self.quarantine(gpu, err.context(format!("expert metadata rollback failed: {rollback:#}"))),
        }
    }

    /// Give the pools `budget` bytes, between one slot a pool and their size at the load.
    /// - Contiguous (default): full rebuild (existing upstream behavior).
    /// - Indirect (`STRATA_EXPERT_ADDRESSING=indirect`): incremental O(delta) segmented shrink/grow with strict
    ///   budget enforcement (never silently exceeding `effective_budget`), transactional metadata updates, and
    ///   graph invalidation on any partial mutation.
    pub fn resize(&mut self, m: &Model, gpu: &dyn Backend, budget: usize) -> anyhow::Result<bool> {
        self.ensure_available()?;
        if self.mapped || self.arena { return Ok(false); }
        if self.indirect() {
            return self.resize_indirect(m, gpu, budget);
        }
        let total: usize = self.specs.iter().map(|(b, k)| b * k).sum();
        let eff_budget = budget.min(self.full.0);
        let frac = (eff_budget as f64 / total.max(1) as f64).min(1.0);
        let want: Vec<usize> = self.specs.iter().map(|&(_, k)| pool_slots(frac, k, 1)).collect();
        if want.iter().zip(&self.pools).all(|(&w, p)| w == p.slot_cap()) { return Ok(false); }
        let (w0, m0, d0) = (self.weight_htod_bytes, self.metadata_htod_bytes, self.dtod_bytes);
        let released: u64 = self.pools.iter().map(|p| p.total_bytes() as u64).sum();
        gpu.sync_freed()?;
        for l in self.layers.iter_mut().flatten() { l.table.fill(-1); }
        for p in &mut self.pools { p.slot_addrs.fill(0); }
        self.pools.clear();
        gpu.sync_freed()?;
        self.pools = alloc_pools(gpu, &self.specs, frac, 1, self.margin, self.addressing)?;
        self.fill(m, gpu, false)?;
        let alloc_b: u64 = self.pools.iter().map(|p| p.total_bytes() as u64).sum();
        self.last_resize = ResizeTelemetry {
            requested_budget_bytes: budget as u64,
            effective_budget_bytes: eff_budget as u64,
            actual_allocated_bytes: alloc_b,
            weight_htod_bytes: self.weight_htod_bytes - w0,
            metadata_htod_bytes: self.metadata_htod_bytes - m0,
            dtod_bytes: self.dtod_bytes - d0,
            retained_weight_bytes: 0,
            released_gpu_bytes: released,
            allocated_gpu_bytes: alloc_b,
            evicted_experts: 0,
            relocated_experts: 0,
            admitted_experts: self.resident_count(),
            reused_logical_slots: 0,
        };
        Ok(true)
    }

    fn expert_score(&self, il: usize, e: usize) -> f32 {
        let idx = il * self.n_expert + e;
        self.counts[idx] + 0.01 * self.long[idx]
    }

    fn resize_indirect(&mut self, m: &Model, gpu: &dyn Backend, budget: usize) -> anyhow::Result<bool> {
        let mut changed = false;
        let res = self.resize_indirect_inner(m, gpu, budget, &mut changed);
        if changed && !self.poisoned {
            if let Err(err) = gpu.graph_clear() {
                let err = err.context("invalidating GPU graphs after expert resize");
                let cause = match res {
                    Ok(_) => err,
                    Err(resize) => resize.context(format!("{err:#}")),
                };
                return Err(self.quarantine(gpu, cause));
            }
        }
        res
    }

    fn resize_indirect_inner(&mut self, m: &Model, gpu: &dyn Backend, budget: usize, changed: &mut bool) -> anyhow::Result<bool> {
        let total: usize = self.specs.iter().map(|(b, k)| b * k).sum();
        let minimum: usize = self.specs.iter().map(|&(stride, _)| stride).sum();
        let eff_budget = budget.min(self.full.0).max(minimum);
        // Size each pool from its share of the budget left after reserving its one-slot floor.
        let available = eff_budget - minimum;
        let surplus = total - minimum;
        let want: Vec<usize> = self.specs.iter().map(|&(_, k)| {
            1 + ((available as u128 * (k - 1) as u128) / surplus.max(1) as u128) as usize
        }).collect();
        let (w0, m0, d0) = (self.weight_htod_bytes, self.metadata_htod_bytes, self.dtod_bytes);
        let mut tel = ResizeTelemetry {
            requested_budget_bytes: budget as u64,
            effective_budget_bytes: eff_budget as u64,
            ..Default::default()
        };
        let seg_target = indirect_segment_bytes();

        for p in 0..self.pools.len() {
            let target_slots = want[p];
            let stride = self.pools[p].slot_bytes;
            let cur_cap = self.pools[p].slot_cap();
            let cur_res = self.pools[p].resident_count();

            if target_slots < cur_cap && !self.pools[p].segments.is_empty() {
                let mut keep_segs = 0usize;
                let mut kept_slots = 0usize;
                for seg in &self.pools[p].segments {
                    if kept_slots + seg.slots <= target_slots {
                        kept_slots += seg.slots;
                        keep_segs += 1;
                    } else {
                        break;
                    }
                }

                // Budget below one preferred segment: compact the `target_slots` hottest experts into a
                // right-sized segment (`target_slots * stride`) so we never silently exceed the requested budget.
                if keep_segs == 0 && target_slots > 0 {
                    let mut all_live: Vec<(usize, usize, usize)> = Vec::new();
                    for s in 0..self.pools[p].owner.len() {
                        if let Some((il, e)) = self.pools[p].owner[s] {
                            if self.pools[p].slot_locs[s].is_some() { all_live.push((s, il, e)); }
                        }
                    }
                    all_live.sort_by(|a, b| self.expert_score(b.1, b.2).total_cmp(&self.expert_score(a.1, a.2)).then(a.0.cmp(&b.0)));
                    let keep_n = target_slots.min(all_live.len());
                    if let Ok(compact_buf) = gpu.zeros::<u8>(target_slots * stride) {
                        let new_seg_idx = self.pools[p].segments.len();
                        tel.allocated_gpu_bytes += compact_buf.len() as u64;
                        self.pools[p].segments.push(Segment { buf: compact_buf, slots: target_slots });
                        gpu.sync()?;
                        for (k, &(slot, _, _)) in all_live.iter().take(keep_n).enumerate() {
                            let (src_seg, src_off) = self.pools[p].slot_locs[slot].unwrap();
                            let dst_off = k * stride;
                            gpu.dtod(&self.pools[p].segments[src_seg].buf, src_off,
                                     &self.pools[p].segments[new_seg_idx].buf, dst_off, stride)?;
                            gpu.sync()?;
                            self.dtod_bytes += stride as u64;
                            let new_addr = self.pools[p].segments[new_seg_idx].buf.addr() + dst_off as u64;
                            let old_addr = self.pools[p].slot_addrs[slot];
                            self.pools[p].slot_locs[slot] = Some((new_seg_idx, dst_off));
                            self.pools[p].slot_addrs[slot] = new_addr;
                            if let Err(err) = sync_addr_entry(&self.pools, gpu, p, slot, &mut self.metadata_htod_bytes) {
                                self.pools[p].slot_locs[slot] = Some((src_seg, src_off));
                                self.pools[p].slot_addrs[slot] = old_addr;
                                let restored = sync_addr_entry(&self.pools, gpu, p, slot, &mut self.metadata_htod_bytes);
                                return Err(self.rollback(gpu, err, restored));
                            }
                            tel.relocated_experts += 1;
                            *changed = true;
                        }
                        for &(slot, _, _) in all_live.iter().skip(keep_n) {
                            self.invalidate_slot(gpu, p, slot)?;
                            tel.evicted_experts += 1;
                            *changed = true;
                        }
                        let freed = self.retire_unreferenced_segments(gpu)?;
                        tel.released_gpu_bytes += freed as u64;
                        if freed > 0 { *changed = true; }
                    } else {
                        // Tight VRAM fallback: retire oversized segments first, then allocate exact compact segment.
                        let hot_keep: Vec<(usize, usize)> = all_live.iter().take(keep_n).map(|&(_, il, e)| (il, e)).collect();
                        for &(slot, _, _) in &all_live {
                            self.invalidate_slot(gpu, p, slot)?;
                            tel.evicted_experts += 1;
                            *changed = true;
                        }
                        let freed = self.retire_unreferenced_segments(gpu)?;
                        tel.released_gpu_bytes += freed as u64;
                        let compact_buf = gpu.zeros::<u8>(target_slots * stride)?;
                        tel.allocated_gpu_bytes += compact_buf.len() as u64;
                        let seg_idx = self.pools[p].segments.len();
                        self.pools[p].segments.push(Segment { buf: compact_buf, slots: target_slots });
                        for (k, (il, e)) in hot_keep.into_iter().enumerate() {
                            let Some((slot, reused)) = self.pools[p].alloc_logical_slot() else { break };
                            self.pools[p].slot_locs[slot] = Some((seg_idx, k * stride));
                            self.pools[p].owner[slot] = Some((il, e));
                            self.admit_indirect_slot(m, gpu, p, il, e, slot)?;
                            tel.admitted_experts += 1;
                            if reused { tel.reused_logical_slots += 1; }
                            *changed = true;
                        }
                    }
                    continue;
                }

                if keep_segs < self.pools[p].segments.len() {
                    let mut past: Vec<(usize, usize, usize)> = Vec::new();
                    let mut low: Vec<(usize, usize, usize)> = Vec::new();
                    for s in 0..self.pools[p].owner.len() {
                        let Some((il, e)) = self.pools[p].owner[s] else { continue };
                        let Some((si, _)) = self.pools[p].slot_locs[s] else { continue };
                        if si >= keep_segs { past.push((s, il, e)); } else { low.push((s, il, e)); }
                    }
                    past.sort_by(|a, b| self.expert_score(b.1, b.2).total_cmp(&self.expert_score(a.1, a.2)).then(a.0.cmp(&b.0)));
                    low.sort_by(|a, b| self.expert_score(a.1, a.2).total_cmp(&self.expert_score(b.1, b.2)).then(a.0.cmp(&b.0)));

                    let mut vacant_phys = self.pools[p].vacant_physical_slots(keep_segs);
                    let mut low_idx = 0usize;
                    if !past.is_empty() { gpu.sync()?; }

                    for (past_slot, pil, pe) in past {
                        let Some((src_seg, src_off)) = self.pools[p].slot_locs[past_slot] else { continue };
                        if let Some((dst_seg, dst_off)) = vacant_phys.pop() {
                            gpu.dtod(&self.pools[p].segments[src_seg].buf, src_off,
                                     &self.pools[p].segments[dst_seg].buf, dst_off, stride)?;
                            gpu.sync()?;
                            self.dtod_bytes += stride as u64;
                            let new_addr = self.pools[p].segments[dst_seg].buf.addr() + dst_off as u64;
                            let old_addr = self.pools[p].slot_addrs[past_slot];
                            self.pools[p].slot_locs[past_slot] = Some((dst_seg, dst_off));
                            self.pools[p].slot_addrs[past_slot] = new_addr;
                            if let Err(err) = sync_addr_entry(&self.pools, gpu, p, past_slot, &mut self.metadata_htod_bytes) {
                                self.pools[p].slot_locs[past_slot] = Some((src_seg, src_off));
                                self.pools[p].slot_addrs[past_slot] = old_addr;
                                let restored = sync_addr_entry(&self.pools, gpu, p, past_slot, &mut self.metadata_htod_bytes);
                                return Err(self.rollback(gpu, err, restored));
                            }
                            tel.relocated_experts += 1;
                            *changed = true;
                        } else if low_idx < low.len()
                            && self.expert_score(pil, pe) > self.expert_score(low[low_idx].1, low[low_idx].2)
                        {
                            let (cold_slot, _, _) = low[low_idx];
                            low_idx += 1;
                            let (dst_seg, dst_off) = self.pools[p].slot_locs[cold_slot].unwrap();
                            self.invalidate_slot(gpu, p, cold_slot)?;
                            *changed = true;
                            gpu.sync()?;
                            gpu.dtod(&self.pools[p].segments[src_seg].buf, src_off,
                                     &self.pools[p].segments[dst_seg].buf, dst_off, stride)?;
                            gpu.sync()?;
                            self.dtod_bytes += stride as u64;
                            let new_addr = self.pools[p].segments[dst_seg].buf.addr() + dst_off as u64;
                            let old_addr = self.pools[p].slot_addrs[past_slot];
                            self.pools[p].slot_locs[past_slot] = Some((dst_seg, dst_off));
                            self.pools[p].slot_addrs[past_slot] = new_addr;
                            if let Err(err) = sync_addr_entry(&self.pools, gpu, p, past_slot, &mut self.metadata_htod_bytes) {
                                self.pools[p].slot_locs[past_slot] = Some((src_seg, src_off));
                                self.pools[p].slot_addrs[past_slot] = old_addr;
                                let restored = sync_addr_entry(&self.pools, gpu, p, past_slot, &mut self.metadata_htod_bytes);
                                return Err(self.rollback(gpu, err, restored));
                            }
                            tel.evicted_experts += 1;
                            tel.relocated_experts += 1;
                            *changed = true;
                        } else {
                            self.invalidate_slot(gpu, p, past_slot)?;
                            tel.evicted_experts += 1;
                            *changed = true;
                        }
                    }

                    let freed = self.retire_unreferenced_segments(gpu)?;
                    tel.released_gpu_bytes += freed as u64;
                    if freed > 0 { *changed = true; }
                }
            } else if target_slots > cur_res {
                let n = self.n_expert;
                let mut cands: Vec<(usize, usize)> = Vec::new();
                for (il, lopt) in self.layers.iter().enumerate() {
                    let Some(lx) = lopt.as_ref() else { continue };
                    if lx.pool != p { continue; }
                    for e in 0..n {
                        if lx.table[e] < 0 { cands.push((il, e)); }
                    }
                }
                cands.sort_by(|a, b| self.expert_score(b.0, b.1).total_cmp(&self.expert_score(a.0, a.1)).then(a.cmp(b)));
                let mut cand_iter = cands.into_iter();
                let mut res_now = cur_res;

                let vacant_phys = self.pools[p].vacant_physical_slots(self.pools[p].segments.len());
                for (seg_idx, off) in vacant_phys {
                    if res_now >= target_slots { break; }
                    let Some((il, e)) = cand_iter.next() else { break };
                    let Some((slot, reused)) = self.pools[p].alloc_logical_slot() else { break };
                    self.pools[p].slot_locs[slot] = Some((seg_idx, off));
                    self.pools[p].owner[slot] = Some((il, e));
                    self.admit_indirect_slot(m, gpu, p, il, e, slot)?;
                    res_now += 1;
                    tel.admitted_experts += 1;
                    if reused { tel.reused_logical_slots += 1; }
                    *changed = true;
                }

                let mut need_slots = target_slots.saturating_sub(res_now);
                let mut per_seg = (seg_target / stride.max(1)).max(1);
                if need_slots >= 2 && per_seg >= need_slots && self.pools[p].segments.is_empty() {
                    per_seg = (need_slots / 2).max(1);
                }
                while need_slots > 0 {
                    let take = need_slots.min(per_seg);
                    let buf = match gpu.zeros::<u8>(take * stride) {
                        Ok(b) => b,
                        Err(err) => {
                            crate::say!("expert grow: segment allocation of {} MB failed ({err:#}); keeping {} resident experts",
                                (take * stride) >> 20, self.resident_count());
                            break;
                        }
                    };
                    tel.allocated_gpu_bytes += buf.len() as u64;
                    let seg_idx = self.pools[p].segments.len();
                    self.pools[p].segments.push(Segment { buf, slots: take });
                    let mut filled_in_seg = 0usize;
                    for k in 0..take {
                        let Some((il, e)) = cand_iter.next() else { break };
                        let Some((slot, reused)) = self.pools[p].alloc_logical_slot() else { break };
                        self.pools[p].slot_locs[slot] = Some((seg_idx, k * stride));
                        self.pools[p].owner[slot] = Some((il, e));
                        self.admit_indirect_slot(m, gpu, p, il, e, slot)?;
                        filled_in_seg += 1;
                        tel.admitted_experts += 1;
                        if reused { tel.reused_logical_slots += 1; }
                        *changed = true;
                    }
                    if filled_in_seg == 0 {
                        self.retire_unreferenced_segments(gpu)?;
                        break;
                    }
                    need_slots = need_slots.saturating_sub(filled_in_seg);
                }
            }
        }

        let actual_alloc: u64 = self.pools.iter().map(|p| p.total_bytes() as u64).sum();
        let live_bytes: u64 = self.pools.iter().map(|p| (p.resident_count() * p.slot_bytes) as u64).sum();
        let w_delta = self.weight_htod_bytes - w0;
        anyhow::ensure!(actual_alloc <= tel.effective_budget_bytes,
            "expert resize budget exceeded: allocated {actual_alloc} bytes, budget {}", tel.effective_budget_bytes);
        tel.actual_allocated_bytes = actual_alloc;
        tel.weight_htod_bytes = w_delta;
        tel.metadata_htod_bytes = self.metadata_htod_bytes - m0;
        tel.dtod_bytes = self.dtod_bytes - d0;
        tel.retained_weight_bytes = live_bytes.saturating_sub(w_delta);
        self.last_resize = tel;
        Ok(*changed)
    }

    fn admit_indirect_slot(&mut self, m: &Model, gpu: &dyn Backend, p: usize, il: usize, e: usize, slot: usize) -> anyhow::Result<()> {
        let n = self.n_expert;
        let update = place_in(&mut self.layers, &mut self.pools, n, m, gpu, il, e, slot, Pages::Cold, &mut self.weight_htod_bytes)
            .and_then(|_| sync_addr_entry(&self.pools, gpu, p, slot, &mut self.metadata_htod_bytes))
            .and_then(|_| sync_table_entry(&self.layers, gpu, il, e, &mut self.metadata_htod_bytes));
        if let Err(err) = update {
            self.layers[il].as_mut().unwrap().table[e] = -1;
            self.pools[p].slot_addrs[slot] = 0;
            let table = sync_table_entry(&self.layers, gpu, il, e, &mut self.metadata_htod_bytes);
            let addr = sync_addr_entry(&self.pools, gpu, p, slot, &mut self.metadata_htod_bytes);
            let err = self.rollback(gpu, err, table.and(addr));
            if self.poisoned {
                return Err(err);
            }
            self.pools[p].slot_locs[slot] = None;
            self.pools[p].owner[slot] = None;
            if let Err(retire) = self.retire_unreferenced_segments(gpu) {
                return Err(err.context(format!("retiring unused expert segments: {retire:#}")));
            }
            return Err(err);
        }
        Ok(())
    }

    /// Slots in the pools now, and their bytes and slots at the load.
    pub fn slots(&self) -> usize { self.pools.iter().map(|p| p.slot_cap()).sum() }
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
        self.evict = Some(Evicted { buf, cap: bytes, used: 0, blocks: Vec::new(), at: std::collections::HashMap::new() });
        true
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
            let Some((il, e)) = self.pools[p].owner[victim] else { break };
            let put = match self.evict_put(gpu, p, il, e, victim) {
                Ok(v) => v,
                Err(err) => { let _ = gpu.sync(); self.sync_dirty(gpu, &dirty)?; return Err(err) }
            };
            if !put {
                out_why = "host memory full";
                break;
            }
            let mut moved = None;
            if victim != last {
                let (tl, te) = self.pools[p].owner[last].unwrap();
                if let Err(err) = gpu.dtod(&self.pools[p].buf, last * stride, &self.pools[p].buf, victim * stride, stride) {
                    if let Some(ev) = self.evict.as_mut() {
                        if let Some((o, b)) = ev.at.remove(&(il, e)) { ev.give(o, b); }
                    }
                    let _ = gpu.sync();
                    self.sync_dirty(gpu, &dirty)?;
                    return Err(err);
                }
                self.pools[p].owner[victim] = Some((tl, te));
                self.layers[tl].as_mut().unwrap().table[te] = victim as i32;
                moved = Some(tl);
            }
            self.layers[il].as_mut().unwrap().table[e] = -1;
            self.pools[p].owner.pop();
            let base = self.pools[p].buf.addr();
            let view = Buf::new(base, last * stride, self.pools[p].buf.clone());
            self.pools[p].buf = view;
            dirty[il] = true;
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
        let score = |s: usize| { let (il, e) = self.pools[p].owner[s].unwrap(); self.counts[il * n + e] + 0.01 * self.long[il * n + e] };
        (0..self.pools[p].owner.len()).filter(|&s| self.pools[p].owner[s].is_some()).min_by(|&a, &b| score(a).total_cmp(&score(b)))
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
            None => place_in(&mut self.layers, &mut self.pools, n, m, gpu, il, e, at / stride, Pages::Cold, &mut self.weight_htod_bytes),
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
        place_in(&mut self.layers, &mut self.pools, n, m, gpu, il, e, slot, pages, &mut self.weight_htod_bytes)?;
        if sync {
            let p = self.layers[il].as_ref().unwrap().pool;
            sync_addr_entry(&self.pools, gpu, p, slot, &mut self.metadata_htod_bytes)?;
            self.sync_table(gpu, il)?;
        }
        Ok(())
    }

    fn sync_table(&mut self, gpu: &dyn Backend, il: usize) -> anyhow::Result<()> {
        sync_table_at(&self.layers, gpu, il, &mut self.metadata_htod_bytes)
    }

    fn sync_dirty(&mut self, gpu: &dyn Backend, dirty: &[bool]) -> anyhow::Result<()> {
        for il in 0..dirty.len() {
            if dirty[il] { self.sync_table(gpu, il)?; }
        }
        Ok(())
    }

    // A part of a --device split holds layers up to the end of its range only; later layers have no experts here.
    pub fn layer(&self, il: usize) -> Option<&LayerExperts> { self.layers.get(il)?.as_ref() }
    pub fn addressing(&self) -> ExpertAddressing { self.addressing }
    pub fn indirect(&self) -> bool { self.addressing == ExpertAddressing::Indirect }
    pub fn segment_count(&self) -> usize {
        if self.indirect() { self.pools.iter().map(|p| p.segments.len()).sum() } else { self.pools.len() }
    }
    pub fn address_table_bytes(&self) -> usize {
        self.pools.iter().filter_map(|p| p.slot_addrs_dev.as_ref().map(|b| b.len())).sum()
    }
    pub fn weight_htod_bytes(&self) -> u64 { self.weight_htod_bytes }
    pub fn metadata_htod_bytes(&self) -> u64 { self.metadata_htod_bytes }
    pub fn dtod_bytes(&self) -> u64 { self.dtod_bytes }
    pub fn last_resize_telemetry(&self) -> ResizeTelemetry { self.last_resize }

    /// Per-expert device addresses `[gate, up, down]` for `(il, e)`, or `None` if uncached, invalid, or quarantined.
    pub fn expert_mat_addrs(&self, il: usize, e: usize) -> Option<[u64; 3]> {
        if self.poisoned { return None; }
        let lx = self.layer(il)?;
        let s = lx.table[e];
        if s < 0 { return None; }
        match lx.host {
            Some(h) => Some([0, 1, 2].map(|i| h[i] + (s as usize * lx.mats[i].bytes) as u64)),
            None => {
                let p = &self.pools[lx.pool];
                let base = p.slot_addr(s as usize);
                if base == 0 { return None; }
                Some(lx.mats.map(|m| base + m.off as u64))
            }
        }
    }

    pub fn mat_addrs(&self, lx: &LayerExperts) -> [(u64, usize); 3] {
        match lx.host {
            Some(h) => [0, 1, 2].map(|i| (h[i], lx.mats[i].bytes)),
            None => {
                let p = &self.pools[lx.pool];
                if let Some(dev) = &p.slot_addrs_dev {
                    lx.mats.map(|m| (dev.addr(), INDIRECT_STRIDE_FLAG | m.off))
                } else {
                    lx.mats.map(|m| (p.buf.addr() + m.off as u64, p.slot_bytes))
                }
            }
        }
    }
    pub fn mapped(&self) -> bool { self.mapped }
    pub fn mapped_bytes(&self) -> usize {
        if self.mapped { self.layers.iter().flatten().map(|l| l.mats.iter().map(|m| m.bytes).sum::<usize>()).sum::<usize>() * self.n_expert } else { 0 }
    }
    pub fn slot(&self, il: usize, e: usize) -> i32 { self.layers[il].as_ref().map_or(-1, |l| l.table[e]) }
    pub fn resident(&self, il: usize, e: usize) -> bool { self.layers[il].as_ref().is_some_and(|l| l.table[e] >= 0) }
    pub fn resident_count(&self) -> usize {
        if self.mapped { self.total_experts() } else { self.pools.iter().map(|p| p.resident_count()).sum() }
    }
    pub fn slot_bytes_total(&self) -> usize { self.pools.iter().map(|p| p.total_bytes()).sum() }
    pub fn total_experts(&self) -> usize { self.layers.iter().flatten().count() * self.n_expert }

    /// Relocate logical `slot` of indirect pool `pool_idx` into a newly allocated independent GPU segment via D2D
    /// copy, updating `slot_addrs` and `slot_addrs_dev` WITHOUT changing the logical slot ID in `lx.table`.
    pub fn relocate_slot_to_new_segment(&mut self, gpu: &dyn Backend, pool_idx: usize, slot: usize) -> anyhow::Result<u64> {
        anyhow::ensure!(!self.poisoned, "expert cache is quarantined");
        anyhow::ensure!(self.indirect(), "relocate_slot_to_new_segment requires indirect addressing");
        let stride = self.pools[pool_idx].slot_bytes;
        anyhow::ensure!(slot < self.pools[pool_idx].capacity, "slot {slot} out of range");
        let (src_seg, src_off) = self.pools[pool_idx].slot_locs[slot]
            .ok_or_else(|| anyhow::anyhow!("slot {slot} has no backing segment to relocate"))?;
        let new_buf = gpu.zeros::<u8>(stride)?;
        let new_addr = new_buf.addr();
        let new_seg_idx = self.pools[pool_idx].segments.len();
        self.pools[pool_idx].segments.push(Segment { buf: new_buf, slots: 1 });
        let segments = &self.pools[pool_idx].segments;
        let copy = gpu.dtod(&segments[src_seg].buf, src_off, &segments[new_seg_idx].buf, 0, stride)
            .and_then(|_| gpu.sync());
        if let Err(err) = copy {
            if let Err(retire) = self.retire_unreferenced_segments(gpu) {
                return Err(err.context(format!("retiring unused expert segments: {retire:#}")));
            }
            return Err(err);
        }
        self.dtod_bytes += stride as u64;
        let old_addr = self.pools[pool_idx].slot_addrs[slot];
        self.pools[pool_idx].slot_locs[slot] = Some((new_seg_idx, 0));
        self.pools[pool_idx].slot_addrs[slot] = new_addr;
        if let Err(e) = sync_addr_entry(&self.pools, gpu, pool_idx, slot, &mut self.metadata_htod_bytes) {
            self.pools[pool_idx].slot_locs[slot] = Some((src_seg, src_off));
            self.pools[pool_idx].slot_addrs[slot] = old_addr;
            let restored = sync_addr_entry(&self.pools, gpu, pool_idx, slot, &mut self.metadata_htod_bytes);
            let err = self.rollback(gpu, e, restored);
            if !self.poisoned {
                if let Err(retire) = self.retire_unreferenced_segments(gpu) {
                    return Err(err.context(format!("retiring unused expert segments: {retire:#}")));
                }
            }
            return Err(err);
        }
        Ok(new_addr)
    }

    /// Transactionally invalidate a logical slot in indirect mode.
    /// If rollback also fails after a partial device update, quarantines the cache so no stale address can be read.
    pub fn invalidate_slot(&mut self, gpu: &dyn Backend, pool_idx: usize, slot: usize) -> anyhow::Result<()> {
        anyhow::ensure!(!self.poisoned, "expert cache is quarantined");
        anyhow::ensure!(self.indirect(), "invalidate_slot requires indirect addressing");
        anyhow::ensure!(slot < self.pools[pool_idx].capacity, "slot {slot} out of range");
        let old_owner = self.pools[pool_idx].owner.get(slot).copied().flatten();
        let old_addr = self.pools[pool_idx].slot_addrs[slot];
        let mut old_table_entry = None;

        if let Some((il, e)) = old_owner {
            if let Some(lx) = self.layers[il].as_mut() {
                if lx.table[e] == slot as i32 {
                    old_table_entry = Some((il, e, lx.table[e]));
                    lx.table[e] = -1;
                    if let Err(err) = sync_table_entry(&self.layers, gpu, il, e, &mut self.metadata_htod_bytes) {
                        self.layers[il].as_mut().unwrap().table[e] = slot as i32;
                        let restored = sync_table_entry(&self.layers, gpu, il, e, &mut self.metadata_htod_bytes);
                        return Err(self.rollback(gpu, err, restored));
                    }
                }
            }
        }

        self.pools[pool_idx].slot_addrs[slot] = 0;
        if let Err(err) = sync_addr_entry(&self.pools, gpu, pool_idx, slot, &mut self.metadata_htod_bytes) {
            self.pools[pool_idx].slot_addrs[slot] = old_addr;
            let addr = sync_addr_entry(&self.pools, gpu, pool_idx, slot, &mut self.metadata_htod_bytes);
            let table = if let Some((il, e, prev)) = old_table_entry {
                self.layers[il].as_mut().unwrap().table[e] = prev;
                sync_table_entry(&self.layers, gpu, il, e, &mut self.metadata_htod_bytes)
            } else { Ok(()) };
            return Err(self.rollback(gpu, err, addr.and(table)));
        }

        if let Some(o) = self.pools[pool_idx].owner.get_mut(slot) { *o = None; }
        self.pools[pool_idx].slot_locs[slot] = None;
        Ok(())
    }

    /// Retire all unreferenced segments across indirect pools.
    /// Safety: `gpu.sync_freed()?` MUST succeed BEFORE detaching or dropping any `Segment.buf`, and post-drop
    /// `gpu.sync_freed()?` errors are propagated rather than ignored.
    pub fn retire_unreferenced_segments(&mut self, gpu: &dyn Backend) -> anyhow::Result<usize> {
        self.ensure_available()?;
        if !self.indirect() { return Ok(0); }
        let mut any_unreferenced = false;
        for pool in &self.pools {
            let mut used = vec![false; pool.segments.len()];
            for loc in pool.slot_locs.iter().flatten() { used[loc.0] = true; }
            if !used.iter().all(|&u| u) { any_unreferenced = true; break; }
        }
        if !any_unreferenced { return Ok(0); }

        gpu.sync_freed()?;

        let mut to_drop: Vec<Buf> = Vec::new();
        let mut freed = 0usize;
        for pool in &mut self.pools {
            let mut used = vec![false; pool.segments.len()];
            for loc in pool.slot_locs.iter().flatten() { used[loc.0] = true; }
            if used.iter().all(|&u| u) { continue; }
            let mut remap = vec![usize::MAX; pool.segments.len()];
            let mut kept = Vec::with_capacity(pool.segments.len());
            for (old_i, seg) in pool.segments.drain(..).enumerate() {
                if used[old_i] {
                    remap[old_i] = kept.len();
                    kept.push(seg);
                } else {
                    freed += seg.buf.len();
                    to_drop.push(seg.buf);
                }
            }
            pool.segments = kept;
            for loc in pool.slot_locs.iter_mut().flatten() { loc.0 = remap[loc.0]; }
        }
        drop(to_drop);
        gpu.sync_freed()?;
        Ok(freed)
    }

    /// Every expert of every layer of this cache is in VRAM: no routing can miss, so the CPU worker, the mailbox and
    /// `adapt` can all be skipped (the fast path of issue #34 R2).
    pub fn fully_resident(&self) -> bool { self.total_experts() > 0 && self.resident_count() == self.total_experts() }

    /// Layers this cache holds (the model's, up to the MTP layer with a draft head).
    pub fn layers_len(&self) -> usize { self.layers.len() }

    /// Bytes the active experts of layer `il` read per token (`k` slots of the layer's pool): the layer's working
    /// set, logged at load and against `L2` in the prefetch decision.
    pub fn active_set_bytes(&self, il: usize, k: usize) -> usize {
        self.layers.get(il).and_then(|l| l.as_ref()).map_or(0, |l| k * if self.mapped { l.mats.iter().map(|m| m.bytes).sum() } else { self.pools[l.pool].slot_bytes })
    }

    /// Bytes one token reads from its routed experts: `active_set_bytes` over the layers of this cache.
    pub fn token_bytes(&self, k: usize) -> usize { (0..self.layers.len()).map(|il| self.active_set_bytes(il, k)).sum() }

    /// (expert table, slot base, slot stride, slot bytes) of layer `il`, for the prefetch kernel.
    pub fn prefetch_geom(&self, il: usize) -> Option<(u64, u64, usize, usize)> {
        let lx = self.layer(il).filter(|_| !self.mapped && !self.indirect())?;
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
    pub fn settle(&mut self, m: &Model, gpu: &dyn Backend, keep_decode: bool) -> anyhow::Result<()> {
        self.ensure_available()?;
        if self.mapped { self.prompt.fill(0.0); return Ok(()); }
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
            self.swap(m, gpu, max_swaps)?;
            if let Some(k) = kept { self.counts = k; }
        }
        self.prompt.fill(0.0);
        Ok(())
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
    pub fn adapt(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<()> {
        self.ensure_available()?;
        if self.mapped { return Ok(()); }
        if self.profile.is_none() { return Ok(()); }
        for c in &mut self.counts { *c *= KEEP; }
        for c in &mut self.long { *c *= LONG_KEEP; }
        self.swap(m, gpu, max_swaps)
    }

    fn swap(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<()> {
        let result = self.swap_inner(m, gpu, max_swaps);
        if self.indirect() {
            return result.map_err(|err| self.quarantine(gpu, err.context("swapping resident experts")));
        }
        result
    }

    fn swap_inner(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<()> {
        let n = self.n_expert;
        for p in 0..self.pools.len() {
            let mut hot: Vec<usize> = (0..self.counts.len())
                .filter(|&i| self.layers[i / n].as_ref().is_some_and(|l| l.pool == p && l.table[i % n] < 0)).collect();
            smallest(&mut hot, max_swaps, |&a, &b| self.counts[b].total_cmp(&self.counts[a]));
            let mut cold: Vec<usize> = (0..self.pools[p].owner.len()).filter(|&s| self.pools[p].owner[s].is_some()).collect();
            let cnt = |s: usize, me: &Self| { let (il, e) = me.pools[p].owner[s].unwrap(); me.counts[il * n + e] };
            smallest(&mut cold, max_swaps, |&a, &b| cnt(a, self).total_cmp(&cnt(b, self)));
            let mut touched = Vec::new();
            for (&h, &slot) in hot.iter().zip(&cold).take(max_swaps) {
                if self.counts[h] < 1.5 * cnt(slot, self) + 2.0 { break; }
                let (oil, oe) = self.pools[p].owner[slot].unwrap();
                self.layers[oil].as_mut().unwrap().table[oe] = -1;
                self.pools[p].owner[slot] = Some((h / n, h % n));
                self.place(m, gpu, h / n, h % n, slot, false, Pages::Cold)?;
                touched.extend([oil, h / n]);
                self.swaps += 1;
            }
            touched.sort();
            touched.dedup();
            for il in touched { self.sync_table(gpu, il)?; }
        }
        Ok(())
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
        let mut ev = Evicted { buf: vec![0; 1024], cap: 1024, used: 0, blocks: Vec::new(), at: Default::default() };
        let (a, b) = (ev.room(400).unwrap(), ev.room(400).unwrap());
        assert_eq!((a, b), (0, 400), "two live blocks, back to back");
        assert_eq!(ev.room(400), None, "the buffer is full");
        ev.give(a, 400);
        assert_eq!(ev.live(), 400, "the given block is free again");
        assert_eq!(ev.room(200), Some(0), "a smaller block takes the free room");
        assert_eq!(ev.room(200), Some(200), "and gives back what it does not need");
        assert_eq!(ev.live(), 800, "both halves are handed out, nothing is free");
        let mut ev = Evicted { buf: vec![0; 4096], cap: 4096, used: 0, blocks: Vec::new(), at: Default::default() };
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
        let addr = map_experts(&m, &ok, &layers, true).unwrap().expect("every tensor is readable in place");
        let lx = layers.iter().position(Option::is_some).unwrap();
        let w = m.w.layer(lx, MATS[0]).unwrap();
        assert_eq!(addr[lx][0], ok.host_ptr(w.data).unwrap());
        assert_eq!(ok.left_pinned(), ok.pinned.lock().unwrap().len(), "a mapped file stays registered");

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
            let mut pool = Pool::contiguous(Buf::new(at, k * stride, ()), stride, k);
            pool.owner = (0..k).map(|e| Some((il, e))).collect();
            pools.push(pool);
            at += (k * stride) as u64;
        }
        let nl = m.cfg.n_layer;
        ExpertCache { pools, specs: vec![], margin: 0, full: (0, 0), layers: ls, n_expert: n, evict: None,
            counts: vec![0.0; nl * n], long: vec![0.0; nl * n], prompt: vec![0.0; nl * n], steady: 1.0, profile: None,
            recorded: false, swaps: 0, mapped: false, arena: true, addressing: ExpertAddressing::Contiguous, poisoned: false,
            weight_htod_bytes: 0, metadata_htod_bytes: 0, dtod_bytes: 0, last_resize: ResizeTelemetry::default() }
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
                for (s, owner) in pool.owner.iter().enumerate() {
                    let (il, e) = owner.unwrap();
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
        let pool = Pool::contiguous(Buf::new(0, layers * n * 128, ()), 128, layers * n);
        let ls = (0..layers).map(|_| Some(LayerExperts {
            pool: 0,
            mats: [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 128 }; 3],
            table: vec![-1; n],
            table_dev: Buf::new(0, 4 * n, ()),
            host: None,
        })).collect();
        let mut c = ExpertCache { pools: vec![pool], specs: vec![(128, layers * n)], margin: 0, full: (layers * n * 128, layers * n), layers: ls, n_expert: n, evict: None, counts: vec![0.0; layers * n],
            long: vec![0.0; layers * n], prompt: vec![0.0; layers * n], steady: 1.0, profile, recorded: false, swaps: 0, mapped: false, arena: false,
            addressing: ExpertAddressing::Contiguous, poisoned: false, weight_htod_bytes: 0, metadata_htod_bytes: 0, dtod_bytes: 0, last_resize: ResizeTelemetry::default() };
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
            prompt: vec![0.0; 8], steady: 1.0, profile: None, recorded: false, swaps: 0, mapped: true, evict: None, arena: false,
            addressing: ExpertAddressing::Contiguous, poisoned: false, weight_htod_bytes: 0, metadata_htod_bytes: 0, dtod_bytes: 0, last_resize: ResizeTelemetry::default(),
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

    struct FaultState {
        next_addr: u64,
        allocations: std::collections::HashMap<u64, Vec<u8>>,
        fail_alloc_on: Option<usize>,
        alloc_calls: usize,
        fail_htod_on: Vec<usize>,
        htod_calls: usize,
        fail_dtod_on: Option<usize>,
        dtod_calls: usize,
        fail_sync_freed_on: Option<usize>,
        sync_freed_calls: usize,
        graph_clears: usize,
        fail_graph_clear: bool,
        captured_graph: bool,
        graph_replays: usize,
        expert_launches: usize,
        free_bytes: Option<usize>,
    }

    #[derive(Clone)]
    struct FaultBackend {
        state: std::sync::Arc<std::sync::Mutex<FaultState>>,
    }

    struct FaultAllocation(FaultBackend, u64);

    impl Drop for FaultAllocation {
        fn drop(&mut self) {
            self.0.state.lock().unwrap().allocations.remove(&self.1);
        }
    }

    impl FaultBackend {
        fn new() -> Self {
            Self {
                state: std::sync::Arc::new(std::sync::Mutex::new(FaultState {
                    next_addr: 0x1000_0000,
                    allocations: Default::default(),
                    fail_alloc_on: None,
                    alloc_calls: 0,
                    fail_htod_on: Vec::new(),
                    htod_calls: 0,
                    fail_dtod_on: None,
                    dtod_calls: 0,
                    fail_sync_freed_on: None,
                    sync_freed_calls: 0,
                    graph_clears: 0,
                    fail_graph_clear: false,
                    captured_graph: false,
                    graph_replays: 0,
                    expert_launches: 0,
                    free_bytes: Some(512 << 20),
                })),
            }
        }
    }

    impl Backend for FaultBackend {
        fn name(&self) -> &'static str { "fault-stub" }
        fn device(&self) -> String { "fault-stub".into() }
        fn moe_indirect_supported(&self) -> bool { true }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let mut st = self.state.lock().unwrap();
            st.alloc_calls += 1;
            if st.fail_alloc_on == Some(st.alloc_calls) {
                anyhow::bail!("injected alloc failure on call {}", st.alloc_calls);
            }
            let addr = st.next_addr;
            st.next_addr += bytes.max(64).next_multiple_of(64) as u64;
            st.allocations.insert(addr, vec![0; bytes.max(1)]);
            Ok(Buf::new(addr, bytes.max(1), FaultAllocation(self.clone(), addr)))
        }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            let mut st = self.state.lock().unwrap();
            st.htod_calls += 1;
            let failed = st.fail_htod_on.contains(&st.htod_calls);
            // A failed entry update may have reached the device. A failed table cleanup may leave stale entries.
            if !failed || src.len() <= size_of::<u64>() {
                st.allocations.get_mut(&dst.addr()).unwrap()[off..off + src.len()].copy_from_slice(src);
            }
            if failed {
                anyhow::bail!("injected htod failure on call {}", st.htod_calls);
            }
            Ok(())
        }
        fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
            let st = self.state.lock().unwrap();
            dst.copy_from_slice(&st.allocations[&src.addr()][off..off + dst.len()]);
            Ok(())
        }
        fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
            let mut st = self.state.lock().unwrap();
            st.dtod_calls += 1;
            if st.fail_dtod_on == Some(st.dtod_calls) {
                anyhow::bail!("injected dtod failure on call {}", st.dtod_calls);
            }
            let bytes = st.allocations[&src.addr()][src_off..src_off + bytes].to_vec();
            st.allocations.get_mut(&dst.addr()).unwrap()[dst_off..dst_off + bytes.len()].copy_from_slice(&bytes);
            Ok(())
        }
        fn memset(&self, _dst: &Buf) -> anyhow::Result<()> { Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
            let free = self.state.lock().unwrap().free_bytes.unwrap_or(512 << 20);
            Ok((free, 1 << 30))
        }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn sync_freed(&self) -> anyhow::Result<()> {
            let mut st = self.state.lock().unwrap();
            st.sync_freed_calls += 1;
            if st.fail_sync_freed_on == Some(st.sync_freed_calls) {
                anyhow::bail!("injected sync_freed failure on call {}", st.sync_freed_calls);
            }
            Ok(())
        }
        fn graph_clear(&self) -> anyhow::Result<()> {
            let mut st = self.state.lock().unwrap();
            st.graph_clears += 1;
            anyhow::ensure!(!st.fail_graph_clear, "injected graph invalidation failure");
            st.captured_graph = false;
            Ok(())
        }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let v = vec![0u32; words.max(1)].into_boxed_slice();
            Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
        }
        fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
        fn kv_rows(&self) -> bool { true }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn graph(&self, _k: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
            {
                let mut st = self.state.lock().unwrap();
                if st.captured_graph {
                    st.graph_replays += 1;
                    return Ok(());
                }
            }
            f()
        }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemm_dense(&self, _w: &crate::backend::GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _a: i32) -> anyhow::Result<()> { Ok(()) }
        fn gemv(&self, _w: &crate::backend::GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> { Ok(()) }
        fn gemvn(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemvq(&self, _w: &crate::backend::GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> {
            self.state.lock().unwrap().expert_launches += 1;
            Ok(())
        }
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

    fn build_indirect_cache(m: &Model, gpu: &FaultBackend) -> ExpertCache {
        let mut cache = ExpertCache::new_with_addressing(m, gpu, 256 << 20, 0, 0..m.cfg.n_layer,
                                                         None, ExpertAddressing::Indirect).unwrap();
        cache.counts.fill(0.0);
        cache.long.fill(0.0);
        cache.profile = Some(PathBuf::new()); // Enable native adaptation without using a saved profile.
        assert!(cache.indirect());
        assert!(!cache.is_poisoned());
        cache
    }

    #[test]
    fn indirect_addressing_env_defaults_to_contiguous_and_parses_opt_in() {
        assert_eq!(ExpertAddressing::parse(None), ExpertAddressing::Contiguous);
        assert_eq!(ExpertAddressing::parse(Some("")), ExpertAddressing::Contiguous);
        assert_eq!(ExpertAddressing::parse(Some("contiguous")), ExpertAddressing::Contiguous);
        assert_eq!(ExpertAddressing::parse(Some("indirect")), ExpertAddressing::Indirect);
        assert_eq!(ExpertAddressing::parse(Some("INDIRECT")), ExpertAddressing::Indirect);
        assert_eq!(ExpertAddressing::parse(Some("  indirect  ")), ExpertAddressing::Indirect);
        assert_eq!(ExpertAddressing::parse(Some("1")), ExpertAddressing::Contiguous);
        assert_eq!(ExpertAddressing::parse(Some("bogus")), ExpertAddressing::Contiguous);
    }

    #[test]
    fn indirect_multi_segment_lookup_relocation_retirement_and_fault_recovery() {
        let path = std::env::temp_dir().join(format!("strata-{}-indirect-reloc.gguf", std::process::id()));
        crate::testutil::make_qwen3moe_sized(&path, 2, 6);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let gpu = FaultBackend::new();

        // 2 layers * 6 experts = 12 slots split across 2 independent segments (6 slots each).
        let mut cache = build_indirect_cache(&m, &gpu);
        assert_eq!(cache.resident_count(), 12);
        assert!(cache.fully_resident());
        assert_eq!(cache.segment_count(), 2);
        assert_eq!(cache.address_table_bytes(), 12 * 8);

        let lx = cache.layer(0).unwrap();
        let addrs = cache.mat_addrs(lx);
        for &(base, stride) in &addrs {
            assert_eq!(stride & crate::backend::INDIRECT_STRIDE_FLAG, crate::backend::INDIRECT_STRIDE_FLAG);
            assert!(base >= 0x1000_0000);
        }

        // Relocate slot 0 into a fresh segment; logical slot ID stays unchanged while device address moves.
        let (il0, e0) = cache.pools[0].owner[0].unwrap();
        let old_slot = cache.slot(il0, e0);
        let old_addr = cache.expert_mat_addrs(il0, e0).unwrap()[0];
        let new_addr = cache.relocate_slot_to_new_segment(&gpu, 0, 0).unwrap();
        assert_ne!(new_addr, old_addr);
        assert_eq!(cache.slot(il0, e0), old_slot);
        assert_eq!(cache.expert_mat_addrs(il0, e0).unwrap()[0], new_addr);

        // Failed D2D relocation must leave the old address untouched.
        let (il1, e1) = cache.pools[0].owner[1].unwrap();
        let addr1_before = cache.expert_mat_addrs(il1, e1).unwrap()[0];
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_dtod_on = Some(st.dtod_calls + 1);
        }
        assert!(cache.relocate_slot_to_new_segment(&gpu, 0, 1).is_err());
        assert_eq!(cache.expert_mat_addrs(il1, e1).unwrap()[0], addr1_before);
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_dtod_on = None;
        }

        // Relocate all remaining slots of segment 0 out, then retire segment 0.
        let seg0_slots: Vec<usize> = cache.pools[0].slot_locs.iter().enumerate()
            .filter_map(|(s, loc)| (loc.map(|(seg, _)| seg) == Some(0)).then_some(s))
            .collect();
        for s in seg0_slots {
            cache.relocate_slot_to_new_segment(&gpu, 0, s).unwrap();
        }
        let segs_before = cache.segment_count();
        let stride = cache.pools[0].slot_bytes;
        let retired = cache.retire_unreferenced_segments(&gpu).unwrap();
        assert_eq!(retired, 6 * stride);
        assert_eq!(cache.segment_count(), segs_before - 1);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn indirect_lifecycle_safety_transactional_invalidation_poison_and_sync_freed() {
        let path = std::env::temp_dir().join(format!("strata-{}-indirect-safety.gguf", std::process::id()));
        crate::testutil::make_qwen3moe_sized(&path, 2, 4);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let gpu = FaultBackend::new();
        let mut cache = build_indirect_cache(&m, &gpu); // 8 slots across 2 segments (4 slots each)
        assert_eq!(cache.resident_count(), 8);
        assert!(cache.fully_resident());

        // 1. First htod failure in invalidate_slot must roll back cleanly (not poisoned).
        let (il0, e0) = cache.pools[0].owner[0].unwrap();
        let addr0 = cache.expert_mat_addrs(il0, e0).unwrap()[0];
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_htod_on = vec![st.htod_calls + 1];
        }
        assert!(cache.invalidate_slot(&gpu, 0, 0).is_err());
        assert!(!cache.is_poisoned(), "single htod failure rolls back cleanly");
        assert_eq!(cache.slot(il0, e0), 0);
        assert_eq!(cache.expert_mat_addrs(il0, e0).unwrap()[0], addr0);
        assert_eq!(cache.resident_count(), 8);
        assert_mapping(&cache, &gpu);

        // 2. Successful invalidate_slot decrements resident_count and flips fully_resident to false.
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_htod_on.clear();
        }
        cache.invalidate_slot(&gpu, 0, 0).unwrap();
        assert_eq!(cache.slot(il0, e0), -1);
        assert_eq!(cache.resident_count(), 7);
        assert!(!cache.fully_resident());

        // 3. Invalidate remaining slots in segment 0; sync_freed() failure during retire must preserve ownership.
        let rest_seg0: Vec<usize> = cache.pools[0].slot_locs.iter().enumerate()
            .filter_map(|(s, loc)| (loc.map(|(seg, _)| seg) == Some(0)).then_some(s))
            .collect();
        for s in rest_seg0 {
            cache.invalidate_slot(&gpu, 0, s).unwrap();
        }
        let segs_before = cache.segment_count();
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_sync_freed_on = Some(st.sync_freed_calls + 1);
        }
        let allocs = gpu.state.lock().unwrap().allocations.len();
        assert!(cache.retire_unreferenced_segments(&gpu).is_err());
        assert_eq!(gpu.state.lock().unwrap().allocations.len(), allocs);
        assert_eq!(cache.segment_count(), segs_before, "segment ownership preserved on sync_freed error");
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_sync_freed_on = None;
        }
        let stride = cache.pools[0].slot_bytes;
        assert_eq!(cache.retire_unreferenced_segments(&gpu).unwrap(), 4 * stride);
        assert_eq!(cache.segment_count(), segs_before - 1);

        // 4. Partial-resize error must still invalidate GPU graphs via graph_clear().
        let clears_before = gpu.state.lock().unwrap().graph_clears;
        {
            let mut st = gpu.state.lock().unwrap();
            // 1st expert admission takes 5 htod calls (3 matrices + 2 metadata); fail during the 2nd expert.
            st.fail_htod_on = vec![st.htod_calls + 8];
        }
        let _ = cache.resize(&m, &gpu, 8 * stride);
        assert!(gpu.state.lock().unwrap().graph_clears > clears_before, "graph_clear must fire after partial mutation");
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_htod_on.clear();
        }

        // 5. Double htod failure (metadata update + rollback both fail) must quarantine/poison the cache.
        let live_slot = cache.pools[0].owner.iter().position(Option::is_some).unwrap();
        {
            let mut st = gpu.state.lock().unwrap();
            let base = st.htod_calls;
            // Fail the address invalidation and its rollback.
            st.fail_htod_on = vec![base + 2, base + 3];
        }
        assert!(cache.invalidate_slot(&gpu, 0, live_slot).is_err());
        assert!(cache.is_poisoned(), "failed rollback must quarantine the cache");
        assert_eq!(cache.resident_count(), 0, "quarantined cache marks all slots non-resident");
        assert!(cache.resize(&m, &gpu, 8 * stride).is_err(), "quarantined cache rejects further resizes");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn poisoned_expert_cache_blocks_forward_and_graph_replay() {
        let path = std::env::temp_dir().join(format!("strata-{}-poison-forward.gguf", std::process::id()));
        write_standalone_qwen3moe_gguf(&path, 2, 4);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        for cleanup_failure in ["device table", "graph invalidation"] {
            let gpu = FaultBackend::new();
            let mut gm = crate::gpu_model::GpuModel::load(&m, Box::new(gpu.clone()), 32, 8, 0, 0).unwrap();
            gm.short = 0;
            gm.cache = Some(build_indirect_cache(&m, &gpu));
            gpu.state.lock().unwrap().captured_graph = true;
            gm.run_test_graph().unwrap();
            {
                let mut st = gpu.state.lock().unwrap();
                let base = st.htod_calls;
                st.fail_htod_on = vec![base + 2, base + 3];
                if cleanup_failure == "device table" {
                    st.fail_htod_on.push(base + 5);
                } else {
                    st.fail_graph_clear = true;
                }
            }
            let cache = gm.cache.as_mut().unwrap();
            let segments = cache.segment_count();
            let err = cache.invalidate_slot(&gpu, 0, 0).unwrap_err();
            let message = format!("{err:#}");
            assert!(message.contains("rollback failed"), "{message}");
            let expected = if cleanup_failure == "device table" { "clearing layer 0 expert table" }
                           else { "invalidating GPU graphs" };
            assert!(message.contains(expected), "{message}");
            assert!(cache.is_poisoned());
            assert!(cache.retire_unreferenced_segments(&gpu).is_err());
            assert_eq!(cache.segment_count(), segments);
            if cleanup_failure == "device table" {
                let layer = cache.layers[0].as_ref().unwrap();
                let table: Vec<i32> = (&gpu as &dyn Backend).get(&layer.table_dev, 0, layer.table.len()).unwrap();
                assert!(table.iter().any(|&slot| slot >= 0), "failed cleanup leaves a device slot reachable");
            }
            assert!(cache.resize(&m, &gpu, 1 << 20).unwrap_err().to_string().contains("quarantined"));

            assert!(gm.prefill(&[1, 2, 3]).unwrap_err().to_string().contains("quarantined"));
            assert!(gm.step(4).unwrap_err().to_string().contains("quarantined"));
            assert!(gm.run_test_graph().unwrap_err().to_string().contains("quarantined"));
            let st = gpu.state.lock().unwrap();
            assert_eq!(st.graph_replays, 1);
            assert_eq!(st.expert_launches, 0);
            assert_eq!(st.captured_graph, cleanup_failure == "graph invalidation");
        }
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn sub_segment_fallback_reuploads_only_retained_experts() {
        let path = std::env::temp_dir().join(format!("strata-{}-indirect-fallback.gguf", std::process::id()));
        crate::testutil::make_qwen3moe_sized(&path, 2, 6);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let gpu = FaultBackend::new();
        let mut cache = build_indirect_cache(&m, &gpu);
        let stride = cache.pools[0].slot_bytes;
        for _ in 0..32 { cache.record(1, &[5]); }
        let allocs_before = gpu.state.lock().unwrap().allocations.len();
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_alloc_on = Some(st.alloc_calls + 1);
        }
        cache.resize(&m, &gpu, 2 * stride).unwrap();
        let shrink = cache.last_resize_telemetry();
        assert_segments(&cache, stride, &[2]);
        assert_eq!(shrink.actual_allocated_bytes, shrink.effective_budget_bytes);
        assert_eq!(gpu.state.lock().unwrap().allocations.len(), allocs_before - 1);
        assert!(cache.resident(1, 5));
        assert_eq!(shrink.weight_htod_bytes, (2 * stride) as u64);
        assert_eq!(shrink.dtod_bytes, 0);
        assert_eq!(shrink.metadata_htod_bytes, (12 + 2) * 12);
        assert_eq!(shrink.released_gpu_bytes, (12 * stride) as u64);
        assert_mapping(&cache, &gpu);
        eprintln!("mock tight-budget fallback: {shrink:?}");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn indirect_incremental_shrink_grow_reuse_and_sub_segment_budget() {
        let path = std::env::temp_dir().join(format!("strata-{}-indirect-budget.gguf", std::process::id()));
        crate::testutil::make_qwen3moe_sized(&path, 2, 6);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let gpu = FaultBackend::new();

        // 12 experts across 2 segments (6 slots each).
        let mut cache = build_indirect_cache(&m, &gpu);
        let stride = cache.pools[0].slot_bytes;
        assert_eq!(cache.slot_bytes_total(), 12 * stride);

        // Full(12) -> Partial(6): 0 weight H2D, 1 segment retired.
        cache.resize(&m, &gpu, 6 * stride).unwrap();
        let t_shrink = cache.last_resize_telemetry();
        assert_eq!(cache.resident_count(), 6);
        assert_eq!(cache.segment_count(), 1);
        assert_eq!(t_shrink.weight_htod_bytes, 0);
        assert_eq!(t_shrink.retained_weight_bytes, 6 * stride as u64);
        assert_eq!(t_shrink.released_gpu_bytes, 6 * stride as u64);
        assert!(t_shrink.actual_allocated_bytes <= t_shrink.effective_budget_bytes);

        // OOM during grow leaves surviving experts intact and stops cleanly without poisoning.
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_alloc_on = Some(st.alloc_calls + 1);
        }
        cache.resize(&m, &gpu, 12 * stride).unwrap();
        assert_eq!(cache.resident_count(), 6, "surviving experts intact after OOM on grow");
        assert!(!cache.is_poisoned());

        // Repeated shrink/grow cycles do not leak segments or bloat logical slots.
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_alloc_on = None;
        }
        for _ in 0..4 {
            cache.resize(&m, &gpu, 12 * stride).unwrap();
            assert_eq!(cache.resident_count(), 12);
            assert_eq!(cache.slot_bytes_total(), 12 * stride);
            assert_eq!(cache.pools[0].owner.len(), 12);
            cache.resize(&m, &gpu, 6 * stride).unwrap();
            assert_eq!(cache.resident_count(), 6);
            assert_eq!(cache.slot_bytes_total(), 6 * stride);
        }

        // Partial(6) -> Sub-segment Partial(2) (budget < 1 preferred segment of 6 slots):
        // Must NOT exceed effective_budget_bytes!
        cache.resize(&m, &gpu, 2 * stride).unwrap();
        let t_sub = cache.last_resize_telemetry();
        assert_eq!(cache.resident_count(), 2);
        assert_eq!(cache.segment_count(), 1);
        assert_eq!(cache.slot_bytes_total(), 2 * stride);
        assert_eq!(t_sub.weight_htod_bytes, 0, "sub-segment compaction uses D2D, zero H2D");
        assert!(t_sub.actual_allocated_bytes <= t_sub.effective_budget_bytes,
            "actual {} must not exceed effective budget {}", t_sub.actual_allocated_bytes, t_sub.effective_budget_bytes);

        // Sub-segment Partial(2) -> Full(12): uploads only the 10 missing experts, reuses vacant logical slots.
        cache.resize(&m, &gpu, 12 * stride).unwrap();
        let t_grow = cache.last_resize_telemetry();
        assert_eq!(cache.resident_count(), 12);
        assert!(cache.fully_resident());
        assert_eq!(t_grow.weight_htod_bytes, 10 * stride as u64);
        assert_eq!(t_grow.reused_logical_slots, 10);
        assert_eq!(cache.pools[0].owner.len(), 12, "no logical slot bloat after reuse");

        // Shrink back to 6 after non-uniform segments [2, 6, 4]: must still never exceed budget.
        cache.resize(&m, &gpu, 6 * stride).unwrap();
        let t_post = cache.last_resize_telemetry();
        assert!(t_post.actual_allocated_bytes <= t_post.effective_budget_bytes);
        assert!(cache.resident_count() >= 2 && cache.resident_count() <= 6);

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn indirect_native_expert_adaptation_with_incremental_resize() {
        let path = std::env::temp_dir().join(format!("strata-{}-indirect-adapt.gguf", std::process::id()));
        crate::testutil::make_qwen3moe_sized(&path, 2, 6);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let gpu = FaultBackend::new();

        // 12 experts across 2 segments (6 slots each).
        let mut cache = build_indirect_cache(&m, &gpu);
        let stride = cache.pools[0].slot_bytes;

        // 1. Shrink to 6 slots -> record hot non-resident experts -> adapt() -> verify swap into live slot -> grow back.
        cache.resize(&m, &gpu, 6 * stride).unwrap();
        assert_eq!(cache.resident_count(), 6);
        let cold: Vec<(usize, usize)> = (0..2)
            .flat_map(|il| (0..6).map(move |e| (il, e)))
            .filter(|&(il, e)| !cache.resident(il, e))
            .collect();
        assert_eq!(cold.len(), 6);
        let (hot_il, hot_e) = cold[0];
        for _ in 0..32 {
            cache.record(hot_il, &[hot_e as i32]);
        }
        let swaps_before = cache.swaps;
        cache.adapt(&m, &gpu, 4).unwrap();
        assert!(cache.swaps > swaps_before, "native adapt() should promote hot non-resident expert");
        assert!(cache.resident(hot_il, hot_e), "hot expert must now be resident");
        assert_eq!(cache.resident_count(), 6, "adapt() preserves resident count");
        // Verify invalidated slots were not overwritten by adapt() (vacant slots remain None).
        let vacant = cache.pools[0].owner.iter().filter(|o| o.is_none()).count();
        assert_eq!(vacant, 6, "adapt() swaps only live occupied slots, leaving invalidated slots vacant");

        // Grow back to 12: hot_e stays at its exact address, vacant slots are reused.
        let hot_addr_before = cache.expert_mat_addrs(hot_il, hot_e).unwrap()[0];
        cache.resize(&m, &gpu, 12 * stride).unwrap();
        assert_eq!(cache.resident_count(), 12);
        assert_eq!(cache.expert_mat_addrs(hot_il, hot_e).unwrap()[0], hot_addr_before);

        // 2. Grow -> make a tail-segment expert hot -> shrink: hot expert must be relocated via D2D and survive!
        let tail_seg = cache.pools[0].segments.len() - 1;
        let tail_slot = cache.pools[0].slot_locs.iter().position(|loc| loc.map(|(s, _)| s) == Some(tail_seg)).unwrap();
        let (tail_il, tail_e) = cache.pools[0].owner[tail_slot].unwrap();
        for _ in 0..64 {
            cache.record(tail_il, &[tail_e as i32]);
        }
        cache.resize(&m, &gpu, 6 * stride).unwrap();
        assert_eq!(cache.resident_count(), 6);
        assert!(cache.resident(tail_il, tail_e), "hot expert in retired tail segment must survive via D2D relocation");
        assert!(cache.last_resize_telemetry().dtod_bytes >= stride as u64, "D2D relocation must be accounted in telemetry");

        let _ = std::fs::remove_file(&path);
    }

    /// Self-contained synthetic `qwen3moe` GGUF with `attn_q_norm`/`attn_k_norm` so Vulkan `GpuModel::load`
    /// runs completely independently of `dense_stream.rs`.
    fn write_standalone_qwen3moe_gguf(path: &std::path::Path, layers: usize, n_expert: usize) {
        const N: usize = 256;
        fn w_s(b: &mut Vec<u8>, s: &str) { b.extend((s.len() as u64).to_le_bytes()); b.extend(s.as_bytes()); }
        fn w_kv(b: &mut Vec<u8>, k: &str, ty: u32, v: &[u8]) { w_s(b, k); b.extend(ty.to_le_bytes()); b.extend(v); }
        let mut kvs = Vec::new();
        let s = |b: &mut Vec<u8>, k: &str, v: &str| { let mut p = Vec::new(); w_s(&mut p, v); w_kv(b, k, 8, &p); };
        let u = |b: &mut Vec<u8>, k: &str, v: u32| w_kv(b, k, 4, &v.to_le_bytes());
        s(&mut kvs, "general.architecture", "qwen3moe");
        s(&mut kvs, "tokenizer.ggml.model", "gpt2");
        u(&mut kvs, "qwen3moe.block_count", layers as u32);
        u(&mut kvs, "qwen3moe.embedding_length", N as u32);
        u(&mut kvs, "qwen3moe.feed_forward_length", N as u32);
        u(&mut kvs, "qwen3moe.attention.head_count", 1);
        u(&mut kvs, "qwen3moe.attention.head_count_kv", 1);
        u(&mut kvs, "qwen3moe.attention.key_length", N as u32);
        w_kv(&mut kvs, "qwen3moe.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
        u(&mut kvs, "qwen3moe.expert_count", n_expert as u32);
        u(&mut kvs, "qwen3moe.expert_used_count", 2);
        u(&mut kvs, "qwen3moe.expert_feed_forward_length", N as u32);

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut seed = 17u32;
        let mut add_t = |name: &str, dims: &[u64], scale: f32| {
            let cnt: usize = dims.iter().map(|&d| d as usize).product();
            w_s(&mut hdr, name);
            hdr.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { hdr.extend(d.to_le_bytes()); }
            hdr.extend(0u32.to_le_bytes()); // F32
            hdr.extend((body.len() as u64).to_le_bytes());
            for _ in 0..cnt {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = if scale == 0.0 { 1.0 } else { scale * ((seed >> 8) as f32 / 16777216.0 * 2.0 - 1.0) };
                body.extend_from_slice(&v.to_le_bytes());
            }
            while body.len() % 32 != 0 { body.push(0); }
        };
        let n = N as u64;
        add_t("token_embd.weight", &[n, 8], 0.05);
        add_t("output_norm.weight", &[n], 0.0);
        add_t("output.weight", &[n, 8], 0.05);
        for l in 0..layers {
            add_t(&format!("blk.{l}.attn_norm.weight"), &[n], 0.0);
            add_t(&format!("blk.{l}.ffn_norm.weight"), &[n], 0.0);
            add_t(&format!("blk.{l}.attn_q_norm.weight"), &[n], 0.0);
            add_t(&format!("blk.{l}.attn_k_norm.weight"), &[n], 0.0);
            add_t(&format!("blk.{l}.attn_q.weight"), &[n, n], 0.03);
            add_t(&format!("blk.{l}.attn_k.weight"), &[n, n], 0.03);
            add_t(&format!("blk.{l}.attn_v.weight"), &[n, n], 0.03);
            add_t(&format!("blk.{l}.attn_output.weight"), &[n, n], 0.03);
            add_t(&format!("blk.{l}.ffn_gate_inp.weight"), &[n, n_expert as u64], 0.05);
            add_t(&format!("blk.{l}.ffn_gate_exps.weight"), &[n, n, n_expert as u64], 0.03);
            add_t(&format!("blk.{l}.ffn_up_exps.weight"), &[n, n, n_expert as u64], 0.03);
            add_t(&format!("blk.{l}.ffn_down_exps.weight"), &[n, n, n_expert as u64], 0.03);
        }
        let n_tensors = 3 + 12 * layers as u64;
        let mut gg = Vec::new();
        gg.extend(b"GGUF");
        gg.extend(3u32.to_le_bytes());
        gg.extend(n_tensors.to_le_bytes());
        gg.extend(12u64.to_le_bytes());
        gg.extend(kvs);
        gg.extend(hdr);
        while gg.len() % 32 != 0 { gg.push(0); }
        gg.extend(body);
        std::fs::write(path, &gg).unwrap();
    }

    #[test]
    fn vulkan_synthetic_moe_indirect_parity_and_relocation() {
        // Each addressing mode gets its own process. The parent environment stays intact even if a child fails.
        let dir = std::env::temp_dir().join(format!("strata-{}-segmented-parity", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        struct RemoveDir(PathBuf);
        impl Drop for RemoveDir {
            fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
        }
        let _cleanup = RemoveDir(dir.clone());
        write_standalone_qwen3moe_gguf(&dir.join("model.gguf"), 2, 4);
        for mode in ["contiguous", "indirect"] {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--ignored", "--exact", "expert_cache::tests::synthetic_moe_segmented_child", "--nocapture"])
                .env("STRATA_TEST_SEGMENTED_DIR", &dir)
                .env("XDG_CACHE_HOME", &dir)
                .env("STRATA_EXPERT_ADDRESSING", mode)
                .env("STRATA_EXPERT_SEGMENT_MB", "3")
                .env_remove("STRATA_MAP_EXPERTS")
                .env_remove("STRATA_EXPERT_MB")
                .env_remove("STRATA_FIXED_EXPERTS")
                .status().unwrap();
            assert!(status.success(), "{mode} synthetic inference failed: {status}");
            if mode == "contiguous" {
                if dir.join("skipped").exists() { return; }
                assert!(dir.join("logits").is_file(), "contiguous child did not produce logits");
            } else {
                assert!(dir.join("verified").is_file(), "indirect child did not verify parity");
            }
        }
    }

    #[test]
    #[ignore = "run by vulkan_synthetic_moe_indirect_parity_and_relocation with an isolated environment"]
    fn synthetic_moe_segmented_child() {
        let Some(dir) = std::env::var_os("STRATA_TEST_SEGMENTED_DIR").map(PathBuf::from) else { return };
        let cuda = std::env::var("STRATA_TEST_BACKENDS").as_deref() == Ok("cuda");
        let gpu: anyhow::Result<Box<dyn Backend>> = if cuda {
            crate::cuda::Gpu::new(0).map(|g| Box::new(g) as Box<dyn Backend>)
        } else {
            crate::vulkan::Vk::new(0).map(|g| Box::new(g) as Box<dyn Backend>)
        };
        let indirect = ExpertAddressing::from_env() == ExpertAddressing::Indirect;
        let gpu = match gpu {
            Ok(gpu) if gpu.moe_indirect_supported() => gpu,
            Ok(gpu) if !indirect => {
                eprintln!("SKIP: {} lacks indirect MoE addressing", gpu.device());
                std::fs::write(dir.join("skipped"), []).unwrap();
                return;
            }
            Err(err) if !indirect && matches!(err.to_string().as_str(), "Vulkan init" | "CUDA init") => {
                eprintln!("SKIP: {err:#}");
                std::fs::write(dir.join("skipped"), []).unwrap();
                return;
            }
            Ok(_) => panic!("indirect addressing became unavailable after the contiguous run"),
            Err(err) => panic!("{err:#}"),
        };
        eprintln!("synthetic segmented fixture: {} ({})", gpu.device(), gpu.name());
        let g = crate::gguf::Gguf::open(&dir.join("model.gguf")).unwrap();
        let m = Model::load(&g).unwrap();
        let mut gm = crate::gpu_model::GpuModel::load(&m, gpu, 32, 8, 64 << 20, 0).unwrap();
        gm.adapt_every = 0;
        gm.short = 0;
        assert_eq!(gm.cache.as_ref().unwrap().indirect(), indirect);
        assert!(gm.cache.as_ref().unwrap().fully_resident());

        let logits = |gm: &mut crate::gpu_model::GpuModel<'_>| {
            gm.reset().unwrap();
            let prefill = gm.prefill(&[1, 2, 3]).unwrap();
            let decode = gm.step(4).unwrap();
            assert_eq!((prefill.len(), decode.len()), (8, 8));
            assert!(prefill.iter().chain(&decode).all(|x| x.is_finite()));
            assert_ne!(prefill, decode);
            [prefill, decode].concat()
        };
        let first = logits(&mut gm);
        let reference = dir.join("logits");
        if !indirect {
            std::fs::write(reference, first.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>()).unwrap();
            return;
        }
        let reference: Vec<_> = std::fs::read(reference).unwrap().chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        let check_parity = |actual: &[f32]| {
            assert_eq!(reference.len(), actual.len());
            for (stage, (expected, got)) in ["prefill", "decode"].iter().zip(reference.chunks(8).zip(actual.chunks(8))) {
                let diff = expected.iter().zip(got).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert!(diff < 1e-5, "{stage} parity: max difference {diff}");
            }
        };
        check_parity(&first);

        let stride = 3 * 256 * 256 * size_of::<f32>();
        let gpu = gm.gpu.as_ref();
        let cache = gm.cache.as_mut().unwrap();
        assert_segments(cache, stride, &[4, 4]);
        // Promote an expert in the segment that shrink is about to retire.
        let tail = cache.pools[0].owner[4].unwrap();
        let before = cache.expert_mat_addrs(tail.0, tail.1).unwrap();
        for _ in 0..32 { cache.record(tail.0, &[tail.1 as i32]); }
        cache.resize(&m, gpu, 4 * stride).unwrap();
        let shrink = cache.last_resize_telemetry();
        assert_segments(cache, stride, &[4]);
        assert_eq!(cache.slot(tail.0, tail.1), 4);
        assert_ne!(cache.expert_mat_addrs(tail.0, tail.1).unwrap(), before);
        assert_eq!(shrink.relocated_experts, 1);
        assert_eq!(shrink.released_gpu_bytes, (4 * stride) as u64);
        assert_eq!(shrink.dtod_bytes, stride as u64);
        assert_eq!(shrink.weight_htod_bytes, 0);
        cache.resize(&m, gpu, 8 * stride).unwrap();

        for cycle in 0..3 {
            let cache = gm.cache.as_mut().unwrap();
            let gpu = gm.gpu.as_ref();
            cache.counts.fill(0.0);
            cache.long.fill(0.0);
            cache.resize(&m, gpu, 2 * stride).unwrap();
            let shrink = cache.last_resize_telemetry();
            assert_segments(cache, stride, &[2]);
            assert_eq!(shrink.actual_allocated_bytes, shrink.effective_budget_bytes);
            assert_eq!(shrink.released_gpu_bytes, (if cycle == 0 { 8 } else { 6 } * stride) as u64);
            if cycle == 0 && shrink.admitted_experts > 0 {
                assert_eq!(shrink.admitted_experts, 2);
                assert_eq!(shrink.weight_htod_bytes, (2 * stride) as u64);
                assert_eq!(shrink.dtod_bytes, 0);
                assert_eq!(shrink.metadata_htod_bytes, 120);
            } else {
                assert_eq!(shrink.weight_htod_bytes, 0);
                assert_eq!(shrink.dtod_bytes, (if cycle == 0 { 2 } else { 0 } * stride) as u64);
                assert_eq!(shrink.metadata_htod_bytes, if cycle == 0 { 88 } else { 72 });
            }
            assert_mapping(cache, gpu);

            let live: Vec<_> = cache.pools[0].owner.iter().flatten().copied().collect();
            let protected = live[0];
            let replaced = live[1];
            let addr = |c: &ExpertCache, (il, e)| c.expert_mat_addrs(il, e).unwrap();
            let protected_addr = addr(cache, protected);
            let reused_addr = addr(cache, replaced);
            let reused_slot = cache.slot(replaced.0, replaced.1);
            let hot = (0..2).flat_map(|il| (0..4).map(move |e| (il, e)))
                .find(|&(il, e)| il != replaced.0 && !cache.resident(il, e)).unwrap();
            for _ in 0..32 { cache.record(protected.0, &[protected.1 as i32]); }
            for _ in 0..64 { cache.record(hot.0, &[hot.1 as i32]); }
            let (w0, m0, d0) = (cache.weight_htod_bytes, cache.metadata_htod_bytes, cache.dtod_bytes);
            let swaps = cache.swaps;
            cache.adapt(&m, gpu, 1).unwrap();
            assert_eq!(cache.swaps, swaps + 1);
            assert_eq!(cache.slot(hot.0, hot.1), reused_slot);
            assert!(!cache.resident(replaced.0, replaced.1));
            assert_eq!(addr(cache, hot), reused_addr);
            assert_eq!(addr(cache, protected), protected_addr);
            assert_eq!(cache.resident_count(), 2);
            assert_eq!(cache.weight_htod_bytes - w0, stride as u64);
            assert_eq!(cache.metadata_htod_bytes - m0, 32);
            assert_eq!(cache.dtod_bytes - d0, 0);
            assert_mapping(cache, gpu);

            cache.resize(&m, gpu, 8 * stride).unwrap();
            let grow = cache.last_resize_telemetry();
            assert_segments(cache, stride, &[2, 4, 2]);
            assert_eq!(grow.actual_allocated_bytes, grow.effective_budget_bytes);
            assert_eq!(grow.reused_logical_slots, 6);
            assert_eq!(grow.weight_htod_bytes, (6 * stride) as u64);
            assert_eq!(grow.metadata_htod_bytes, 72);
            assert_eq!(grow.dtod_bytes, 0);
            assert!(cache.fully_resident());
            assert_eq!(addr(cache, hot), reused_addr);
            assert_eq!(addr(cache, protected), protected_addr);
            assert_mapping(cache, gpu);
            eprintln!("cycle {cycle}: shrink {shrink:?}; swap H2D={stride} metadata=32 D2D=0; grow {grow:?}");
            check_parity(&logits(&mut gm));
        }
        std::fs::write(dir.join("verified"), []).unwrap();
    }

    fn assert_segments(cache: &ExpertCache, stride: usize, slots: &[usize]) {
        assert_eq!(cache.pools.len(), 1);
        let pool = &cache.pools[0];
        assert_eq!(pool.slot_bytes, stride);
        assert_eq!(pool.segments.iter().map(|s| (s.slots, s.buf.len())).collect::<Vec<_>>(),
                   slots.iter().map(|&n| (n, n * stride)).collect::<Vec<_>>());
    }

    fn assert_mapping(cache: &ExpertCache, gpu: &dyn Backend) {
        let pool = &cache.pools[0];
        let device: Vec<u64> = gpu.get(pool.slot_addrs_dev.as_ref().unwrap(), 0, pool.capacity).unwrap();
        assert_eq!(device, pool.slot_addrs);
        let mut occupied = std::collections::HashSet::new();
        for (slot, (&owner, &loc)) in pool.owner.iter().zip(&pool.slot_locs).enumerate() {
            if let Some((il, e)) = owner {
                let (seg, offset) = loc.unwrap();
                assert_eq!(cache.slot(il, e), slot as i32);
                let buf = &pool.segments[seg].buf;
                assert!(offset + pool.slot_bytes <= buf.len());
                assert_eq!(device[slot], buf.addr() + offset as u64);
                assert!(occupied.insert(device[slot]));
            } else {
                assert_eq!(loc, None);
                assert_eq!(device[slot], 0);
            }
        }
        for layer in cache.layers.iter().flatten() {
            let device: Vec<i32> = gpu.get(&layer.table_dev, 0, layer.table.len()).unwrap();
            assert_eq!(device, layer.table);
        }
    }
}
