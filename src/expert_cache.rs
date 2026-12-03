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

/// Slots a loan must leave in each pool it takes from (Strata's `g_lend_keep`): a pool that would fall below this
/// lends nothing from its tail.
pub const LEND_KEEP: usize = 128;

/// Most a pool holds at full size (slots of one size share it): 2 GB, one allocation the drivers all accept.
const MAX_POOL_FULL_BYTES: usize = 2048 << 20;

pub const MATS: [&str; 3] = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"];

#[derive(Clone, Copy)]
pub struct Mat { pub ty: GgmlType, pub rows: usize, pub cols: usize, pub off: usize, pub bytes: usize }

pub struct LayerExperts {
    pub pool: usize,
    pub mats: [Mat; 3],
    table: Vec<i32>,
    pub table_dev: Buf,
}

struct Pool {
    buf: Buf,
    slot_bytes: usize,
    owner: Vec<(usize, usize)>,
    /// A `release` shrank this pool and then failed a table sync: its device table may point at slots that no longer
    /// hold the experts it names, so no forward may use it again. Set only on that path; `lend`/`refill` roll back.
    broken: bool,
    /// Slots at the tail lent to a caller (`lend`): their bytes are not the pool's until `refill`. `owner` is already
    /// shorter than `buf.len() / slot_bytes` by this much; `release` and a second `lend` both need to know.
    lent: usize,
}

pub struct ExpertCache {
    pools: Vec<Pool>,
    layers: Vec<Option<LayerExperts>>,
    n_expert: usize,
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

/// The pools a cache over `range` creates, before any budget: `(slot_bytes, experts in pool)` per pool.
fn pool_specs(m: &Model, range: std::ops::Range<usize>) -> Vec<(usize, usize)> {
    let c = &m.cfg;
    let n = c.n_expert;
    let mut pool_specs: Vec<(usize, usize)> = Vec::new();
    for il in range.clone() {
        if !c.is_moe_layer(il) { continue; }
        let mut off = 0;
        for name in MATS {
            let Ok(t) = m.w.layer(il, name) else { continue };
            off = (off + t.expert(0, n).data.len()).next_multiple_of(16);  // GEMV kernels read 8-byte words
        }
        let pid = pool_specs
            .iter()
            .position(|&(sb, cnt)| sb == off && (cnt + n) * off <= MAX_POOL_FULL_BYTES)
            .unwrap_or_else(|| {
                pool_specs.push((off, 0));
                pool_specs.len() - 1
            });
        pool_specs[pid].1 += n;
    }
    pool_specs
}

impl ExpertCache {
    /// Allocate slots worth at most `budget` bytes for the layers in `range` (up to n_layer, or n_layer + 1 with the
    /// MTP layer) and fill them from the saved routing profile, or in layer order.
    pub fn new(m: &Model, gpu: &dyn Backend, budget: usize, range: std::ops::Range<usize>) -> anyhow::Result<ExpertCache> {
        let n_layers = range.end;
        let c = &m.cfg;
        let n = c.n_expert;
        let specs = pool_specs(m, range.clone());
        // The pool each layer joins: the first pool of its slot size with room for `n` more experts.
        let mut filled = vec![0usize; specs.len()];
        let mut layers: Vec<Option<(usize, [Mat; 3])>> = Vec::new();
        for il in 0..n_layers {
            if !c.is_moe_layer(il) || !range.contains(&il) { layers.push(None); continue; }
            let mut off = 0;
            let mut mats = [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 0 }; 3];
            for (i, name) in MATS.iter().enumerate() {
                let t = m.w.layer(il, name)?.expert(0, n);
                mats[i] = Mat { ty: t.ty, rows: t.rows, cols: t.cols, off, bytes: t.data.len() };
                off = (off + t.data.len()).next_multiple_of(16);  // GEMV kernels read 8-byte words
            }
            let pid = (0..specs.len())
                .find(|&p| specs[p].0 == off && (filled[p] + n) * off <= MAX_POOL_FULL_BYTES)
                .expect("pool_specs joins every layer to a pool");
            filled[pid] += n;
            layers.push(Some((pid, mats)));
        }
        let total: usize = specs.iter().map(|(b, k)| b * k).sum();
        let mut frac = (budget as f64 / total.max(1) as f64).min(1.0);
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

        // The budget comes from the driver's free-memory estimate, which can be more than it will allocate (AMD's
        // Windows driver): on a failed allocation, free the pools and try a tenth less.
        let pools = loop {
            let r = specs.iter().map(|&(slot_bytes, k)| {
                let slots = (frac * k as f64) as usize;
                Ok(Pool { buf: gpu.zeros::<u8>(slots * slot_bytes)?, slot_bytes, owner: Vec::with_capacity(slots), lent: 0, broken: false })
            }).collect::<anyhow::Result<Vec<_>>>();
            match r {
                Ok(p) => break p,
                Err(e) if frac > 0.01 => {
                    crate::say!("expert slots: {e:#}; trying {:.0} MB", 0.9 * frac * total as f64 / 1048576.0);
                    frac *= 0.9;
                }
                Err(e) => return Err(e),
            }
        };
        let mut out: Vec<Option<LayerExperts>> = Vec::new();
        for l in &layers {
            out.push(match l {
                None => None,
                Some((pid, mats)) => Some(LayerExperts {
                    pool: *pid, mats: *mats, table: vec![-1; n],
                    table_dev: { let b = gpu.zeros::<i32>(n)?; gpu.put(&vec![-1i32; n], &b, 0)?; b },
                }),
            });
        }
        let prompt = vec![0.0; counts.len()];
        let mut cache = ExpertCache { pools, layers: out, n_expert: n, counts, long, prompt, steady, profile, recorded: false, swaps: 0 };
        // Initial fill: hottest first by profile; ties (and no profile) keep layer order.
        let mut order: Vec<usize> = (0..n_layers * n).filter(|&i| cache.layers[i / n].is_some()).collect();
        order.sort_by(|&a, &b| cache.counts[b].total_cmp(&cache.counts[a]).then(a.cmp(&b)));
        // The experts that fit, read ahead in upload order.
        let mut room: Vec<usize> = cache.pools.iter().map(|p| p.buf.len() / p.slot_bytes).collect();
        let order: Vec<usize> = order.into_iter().filter(|&i| { let r = &mut room[cache.layers[i / n].as_ref().unwrap().pool]; *r > 0 && { *r -= 1; true } }).collect();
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
            let p = cache.layers[i / n].as_ref().unwrap().pool;
            let slot = cache.pools[p].owner.len();
            cache.pools[p].owner.push((i / n, i % n));
            cache.place(m, gpu, i / n, i % n, slot, false, k < hot)?;
        }
        for il in 0..cache.layers.len() { cache.sync_table(gpu, il)?; }
        Ok(cache)
    }

    /// Copy expert `e` of layer `il` into `slot` of its pool and point the table at it.
    fn place(&mut self, m: &Model, gpu: &dyn Backend, il: usize, e: usize, slot: usize, sync: bool, drop: bool) -> anyhow::Result<()> {
        let lx = self.layers[il].as_mut().unwrap();
        let pool = &mut self.pools[lx.pool];
        for (name, mat) in MATS.iter().zip(&lx.mats) {
            let t = m.w.layer(il, name)?.expert(e, self.n_expert);
            let o = slot * pool.slot_bytes + mat.off;
            debug_assert_eq!(t.data.len(), mat.bytes);
            gpu.htod(t.data, &pool.buf, o)?;
            if drop { crate::weights::drop_cached(t.data) } else { crate::weights::cold(t.data) }
        }
        lx.table[e] = slot as i32;
        if sync { self.sync_table(gpu, il)?; }
        Ok(())
    }

    fn sync_table(&mut self, gpu: &dyn Backend, il: usize) -> anyhow::Result<()> {
        if let Some(lx) = self.layers[il].as_ref() { gpu.put(&lx.table, &lx.table_dev, 0)?; }
        Ok(())
    }

    // A part of a --device split holds layers up to the end of its range only; later layers have no experts here.
    pub fn layer(&self, il: usize) -> Option<&LayerExperts> { self.layers.get(il)?.as_ref() }
    pub fn base(&self, lx: &LayerExperts) -> (u64, usize) {
        let p = &self.pools[lx.pool];
        (p.buf.addr(), p.slot_bytes)
    }
    /// Whether any pool was left with its device table out of step by a failed `release`: the model must not run a
    /// forward against this cache, since a lookup could read the wrong expert.
    pub fn unusable(&self) -> bool { self.pools.iter().any(|p| p.broken) }
    /// Cache slot of expert `e` in layer `il`, or -1.
    pub fn slot(&self, il: usize, e: usize) -> i32 { self.layers[il].as_ref().map_or(-1, |l| l.table[e]) }
    pub fn resident(&self, il: usize, e: usize) -> bool { self.layers[il].as_ref().is_some_and(|l| l.table[e] >= 0) }
    pub fn resident_count(&self) -> usize { self.pools.iter().map(|p| p.owner.len()).sum() }
    pub fn slot_bytes_total(&self) -> usize { self.pools.iter().map(|p| p.buf.len()).sum() }
    pub fn total_experts(&self) -> usize { self.layers.iter().flatten().count() * self.n_expert }

    /// Every expert of every layer of this cache is in VRAM: no routing can miss, so the CPU worker, the mailbox and
    /// `adapt` can all be skipped (the fast path of issue #34 R2).
    pub fn fully_resident(&self) -> bool { self.total_experts() > 0 && self.resident_count() == self.total_experts() }

    /// Layers this cache holds (the model's, up to the MTP layer with a draft head).
    pub fn layers_len(&self) -> usize { self.layers.len() }

    /// Bytes the active experts of layer `il` read per token (`k` slots of the layer's pool): the layer's working
    /// set, logged at load and against `L2` in the prefetch decision.
    pub fn active_set_bytes(&self, il: usize, k: usize) -> usize {
        self.layers.get(il).and_then(|l| l.as_ref()).map_or(0, |l| k * self.pools[l.pool].slot_bytes)
    }

    /// Bytes one token reads from its routed experts: `active_set_bytes` over the layers of this cache.
    pub fn token_bytes(&self, k: usize) -> usize { (0..self.layers.len()).map(|il| self.active_set_bytes(il, k)).sum() }

    /// (expert table, slot base, slot stride, slot bytes) of layer `il`, for the prefetch kernel.
    pub fn prefetch_geom(&self, il: usize) -> Option<(u64, u64, usize, usize)> {
        let lx = self.layer(il)?;
        let (base, stride) = self.base(lx);
        Some((lx.table_dev.addr(), base, stride, self.pools[lx.pool].slot_bytes))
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

    /// Lend `bytes` of VRAM from the end of the pool that can spare them (the largest first): its tail slots are
    /// evicted — their table entries say -1 — and their bytes belong to the caller until `refill` gives the range
    /// back. Returns `(device address, bytes, slots)` or `None` when no pool can hold it while keeping [`LEND_KEEP`]
    /// slots.
    ///
    /// The loan is one contiguous range because its user (the prefill slab) reads it as a single base, so the slots it
    /// takes are the last `bytes / slot_bytes` of the pool — the coldest set, since `new` fills `owner` hottest-first
    /// (`order` is sorted by count). The lent slots drop out of `owner`, whose length is what `swap` and `adapt` use to
    /// pick cold sides and place hot experts — so a lent slot is invisible to both and never holds an expert again
    /// until it is given back. The caller holds the range as a `Buf::new(addr, len, ())` view, which frees nothing
    /// (backend.rs:26-30).
    ///
    /// The loan is held for a session today: `refill` exists for a serve loop that gives the range back between
    /// requests, and is called nowhere yet.
    pub fn lend(&mut self, gpu: &dyn Backend, bytes: usize) -> anyhow::Result<Option<(u64, usize, usize)>> {
        let mut order: Vec<usize> = (0..self.pools.len()).collect();
        order.sort_by(|&a, &b| self.pools[b].buf.len().cmp(&self.pools[a].buf.len()).then(a.cmp(&b)));
        let Some(p) = order.iter().copied().find(|&p| {
            let pool = &self.pools[p];
            // The pool's own slots end where the last loan begins: a second loan must not hand out bytes the first
            // one holds (`lent`), and `owner` already stops there.
            let have = pool.owner.len();
            have > LEND_KEEP && (have - LEND_KEEP) * pool.slot_bytes >= bytes
        }) else { return Ok(None) };
        let pool = &self.pools[p];
        let n = bytes.div_ceil(pool.slot_bytes);
        let (addr, len) = (pool.buf.addr(), n * pool.slot_bytes);
        // The loan is the last `n` slots of `owner`, not the buffer's tail: the tail may be a previous loan.
        let end = addr + ((pool.owner.len() - n) * pool.slot_bytes) as u64;
        self.lend_pool(gpu, p, n)?;
        Ok(Some((end, len, n)))
    }

    /// Evict the last `n` slots of pool `p`. `owner` shrinks by `n`, which is what makes the slots unfillable (see
    /// `lend`); each one's table entry is set to -1 and the layers are synced.
    fn lend_pool(&mut self, gpu: &dyn Backend, p: usize, n: usize) -> anyhow::Result<()> {
        let cnt = self.pools[p].owner.len();
        let tail: Vec<(usize, usize)> = self.pools[p].owner[cnt - n..].to_vec();
        // The slot each expert's table held, so a failed sync can put everything back: the caller gets no handle on an
        // error, so a loan it never hears of must not stay out (`release` would then skip the pool for good).
        let mut old: Vec<(usize, usize, i32)> = Vec::with_capacity(n);
        for &(il, e) in &tail {
            let t = &mut self.layers[il].as_mut().unwrap().table;
            old.push((il, e, t[e]));
            t[e] = -1;
        }
        self.pools[p].lent += n;
        // A table that still points at a lent slot reads scratch bytes as expert weights: report the failure rather
        // than leave it to the next forward, after putting the tables and the loan back.
        let mut touched: Vec<usize> = tail.iter().map(|&(il, _)| il).collect();
        touched.sort();
        touched.dedup();
        for &il in &touched {
            if let Err(e) = self.sync_table(gpu, il) {
                for &(il, e, t) in &old { self.layers[il].as_mut().unwrap().table[e] = t; }
                self.pools[p].lent -= n;
                // The host tables are back; the device may still hold the -1s where this fails too. Try every layer,
                // and report the first failure rather than let the two views disagree silently.
                let mut again: Option<anyhow::Error> = None;
                for il in touched {
                    if let Err(e2) = self.sync_table(gpu, il) { again.get_or_insert(e2.context(format!("layer {il}"))); }
                }
                return Err(match again {
                    None => e,
                    Some(e2) => e.context(format!("and putting the tables back failed: {e2:#}")),
                });
            }
        }
        self.pools[p].owner.truncate(cnt - n);
        Ok(())
    }

    /// Give a loan back: the `(address, bytes)` range's slots are theirs again, empty (table -1), and the next
    /// `adapt`/`settle` refills them hot-first.
    ///
    /// Not called in this tree: the loan is held for the session (see `lend`). Kept for a serve loop that lends to
    /// a prompt and gives the range back after it.
    pub fn refill(&mut self, loaned: (u64, usize)) -> anyhow::Result<()> {
        let (addr, bytes) = loaned;
        let Some(p) = (0..self.pools.len()).find(|&p| {
            let pool = &self.pools[p];
            bytes % pool.slot_bytes == 0 && bytes > 0
                && addr >= pool.buf.addr()
                && addr + bytes as u64 <= pool.buf.addr() + pool.buf.len() as u64
        }) else { anyhow::bail!("refill: {bytes} bytes at {addr:#x} are not a slot range of any pool") };
        let n = bytes / self.pools[p].slot_bytes;
        // Loans are given out in order and must come back in the reverse one: a loan returned while a later one is
        // still out would grow `owner` over that loan's bytes, which are still the caller's.
        let own_end = self.pools[p].buf.addr() + (self.pools[p].owner.len() * self.pools[p].slot_bytes) as u64;
        anyhow::ensure!(addr == own_end, "refill: the loan at {addr:#x} is not the pool's last one out (owner ends at {own_end:#x})");
        // The slots were truncated off `owner`; re-add them unowned, which is `owner`'s "empty" state (a swap writes
        // the (layer, expert) pair before `place` copies anything there). The next `adapt` or `settle` fills them
        // hot-first through the existing swap path — no new code.
        anyhow::ensure!(self.pools[p].lent >= n, "refill: the pool has {} slots out, not {n}", self.pools[p].lent);
        let len = self.pools[p].owner.len();
        self.pools[p].owner.resize(len + n, (0, 0));
        self.pools[p].lent -= n;
        Ok(())
    }

    /// Whether a pool the budget will create can hold `bytes` at its tail while keeping [`LEND_KEEP`] slots in it:
    /// the test `lend` applies once the pools exist. Pure, so the load sizes its budget before allocating anything.
    /// False when every expert fits in `budget` beside a private slab of `bytes`: a loan would only evict experts.
    pub fn can_lend(m: &Model, range: std::ops::Range<usize>, budget: usize, bytes: usize) -> bool {
        let specs = pool_specs(m, range);
        let total: usize = specs.iter().map(|(b, k)| b * k).sum();
        if total + bytes <= budget { return false; }
        let frac = (budget as f64 / total.max(1) as f64).min(1.0);
        specs.iter().any(|&(b, k)| {
            let slots = (frac * k as f64) as usize;
            slots > LEND_KEEP && (slots - LEND_KEEP) * b >= bytes
        })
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
        if self.profile.is_none() { return Ok(()); }
        for c in &mut self.counts { *c *= KEEP; }
        for c in &mut self.long { *c *= LONG_KEEP; }
        self.swap(m, gpu, max_swaps)
    }

    fn swap(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<()> {
        let n = self.n_expert;
        for p in 0..self.pools.len() {
            let mut hot: Vec<usize> = (0..self.counts.len())
                .filter(|&i| self.layers[i / n].as_ref().is_some_and(|l| l.pool == p && l.table[i % n] < 0)).collect();
            smallest(&mut hot, max_swaps, |&a, &b| self.counts[b].total_cmp(&self.counts[a]));
            let mut cold: Vec<usize> = (0..self.pools[p].owner.len()).collect();
            let cnt = |s: usize, me: &Self| { let (il, e) = me.pools[p].owner[s]; me.counts[il * n + e] };
            smallest(&mut cold, max_swaps, |&a, &b| cnt(a, self).total_cmp(&cnt(b, self)));
            let mut touched = Vec::new();
            for (&h, &slot) in hot.iter().zip(&cold).take(max_swaps) {
                if self.counts[h] < 1.5 * cnt(slot, self) + 2.0 { break; }
                let (oil, oe) = self.pools[p].owner[slot];
                self.layers[oil].as_mut().unwrap().table[oe] = -1;
                self.pools[p].owner[slot] = (h / n, h % n);
                self.place(m, gpu, h / n, h % n, slot, false, false)?;
                touched.extend([oil, h / n]);
                self.swaps += 1;
            }
            touched.sort();
            touched.dedup();
            for il in touched { self.sync_table(gpu, il)?; }
        }
        Ok(())
    }

    /// Shrink the pools until `bytes` of VRAM are free, dropping each pool's coldest slots (the KV of a growing
    /// slot may take them; `swap`/`settle` refill what remains from the routing counts, hottest first). Best
    /// effort: returns what was freed, no error when less than `bytes` could be.
    pub fn release(&mut self, gpu: &dyn Backend, bytes: usize) -> (usize, anyhow::Result<()>) {
        if let Err(e) = gpu.sync() { return (0, Err(e)); }
        let n = self.n_expert;
        let (mut freed, mut dropped, mut left) = (0, 0, bytes);
        // A table sync that fails after a pool has already shrunk leaves the device table stale. The slots are gone
        // either way, so `freed` must still reach the caller that is retrying an allocation: collect the first error
        // and report it with the count at the end.
        let mut err: Option<anyhow::Error> = None;
        for p in 0..self.pools.len() {
            if left == 0 { break; }
            // A pool with a loan outstanding is not ours to move: `lend` hands the prefill slab a view of these bytes
            // for the session (`Buf::new(addr, len, ())`), and reallocating the pool frees it under that view. The
            // other pools shrink instead, and a growth that finds nothing takes the sliding window.
            if self.pools[p].lent > 0 { continue; }
            let slot_bytes = self.pools[p].slot_bytes;
            let len = self.pools[p].owner.len();
            let drop = left.div_ceil(slot_bytes.max(1)).min(len);
            if drop == 0 { continue; }
            // The slots to keep: the hottest by the decayed routing counts, ties to the lower slot. A pool is one
            // buffer with slots carved out of it, so detaching a slot frees nothing: the buffer itself shrinks.
            let mut keep: Vec<usize> = (0..len).collect();
            let cnt = |s: usize| { let (il, e) = self.pools[p].owner[s]; self.counts[il * n + e] };
            smallest(&mut keep, len - drop, |&a, &b| cnt(b).total_cmp(&cnt(a)));
            keep.sort_unstable();
            // Staged in host RAM first: the card is too full here for the old and the new pool to coexist.
            let old_len = self.pools[p].buf.len();
            let mut host = vec![0u8; old_len];
            let staged = gpu.dtoh(&self.pools[p].buf, 0, &mut host).is_ok()
                && keep.iter().enumerate().all(|(j, &s)| {
                    host.copy_within(s * slot_bytes..(s + 1) * slot_bytes, j * slot_bytes);
                    true
                });
            if !staged { continue; }
            host.truncate(keep.len() * slot_bytes);
            let old_owner = std::mem::take(&mut self.pools[p].owner);
            self.pools[p].buf = Buf::new(0, 0, ());
            let nb = if host.is_empty() { Ok(Buf::new(0, 0, ())) } else {
                gpu.alloc(host.len()).and_then(|b| gpu.htod(&host, &b, 0).map(|_| b))
            };
            // Best effort: if the smaller pool cannot be made, put a full-size pool back with the kept slots in their
            // compacted places (its bytes were just freed, so that size fits again); if even that fails, the pool is
            // gone and every expert of it runs on the CPU until a `swap` refills it.
            let (buf, kept, got) = match nb {
                Ok(b) => { let got = old_len - b.len(); (b, keep.len(), got) }
                Err(_) => match gpu.alloc(old_len).and_then(|b| gpu.htod(&host, &b, 0).map(|_| b)) {
                    Ok(b) => (b, keep.len(), 0),
                    Err(_) => (Buf::new(0, 0, ()), 0, old_len),
                },
            };
            self.pools[p].buf = buf;
            // Slot indices change: the kept experts get 0..k, the dropped ones -1, and each held layer's table is
            // rewritten from the same map and synced.
            let mut map = vec![usize::MAX; len];
            for (j, &s) in keep.iter().enumerate().take(kept) { map[s] = j; }
            let touched: Vec<usize> = (0..self.layers.len()).filter(|&il| self.layers[il].as_ref().is_some_and(|l| l.pool == p)).collect();
            let mut broken = false;
            for il in touched {
                let lx = self.layers[il].as_mut().unwrap();
                for t in lx.table.iter_mut() {
                    *t = if *t >= 0 { map.get(*t as usize).copied().filter(|&j| j != usize::MAX).map_or(-1, |j| j as i32) } else { -1 };
                }
                if let Err(e) = self.sync_table(gpu, il) { err.get_or_insert(e); broken = true; }
            }
            self.pools[p].owner = keep.iter().take(kept).map(|&s| old_owner[s]).collect();
            self.pools[p].broken = broken;
            freed += got;
            dropped += len - kept;
            left = left.saturating_sub(got);
        }
        // The captured forwards hold the pools' addresses (`moe_gemv` is given `base + off` at record time): old
        // graphs would replay against a freed buffer.
        let _ = gpu.graph_clear();
        if freed > 0 {
            crate::say!("expert slots: released {} MB ({dropped} slots) for a KV growth", freed >> 20);
        }
        (freed, match err {
            None => Ok(()),
            Some(e) => Err(e.context(format!("expert slots: released {freed} bytes, then a table sync failed"))),
        })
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
mod tests {
    use super::*;
    use crate::backend::GpuTensor;

    /// A backend whose device memory is a map of host buffers, so `release`'s copies run for real: the pool's bytes
    /// are checked where the shrunk buffer holds them. Every kernel is unimplemented; `release` calls none.
    struct Mem {
        data: std::sync::Mutex<std::collections::HashMap<u64, Vec<u8>>>,
        next: std::sync::atomic::AtomicU64,
        /// When set, `dtoh` fails, as it does on a card that has lost the device.
        fail_dtoh: bool,
        /// When set, `put` fails, as a device does when a table copy cannot be made.
        fail_put: bool,
    }

    impl Mem {
        fn new() -> Mem { Mem { data: Default::default(), next: 0x1000.into(), fail_dtoh: false, fail_put: false } }
        fn store(&self, b: &Buf, f: impl FnOnce(&mut Vec<u8>)) {
            let mut g = self.data.lock().unwrap();
            f(g.entry(b.addr()).or_insert_with(|| vec![0; b.len()]));
        }
        fn bytes(&self, b: &Buf) -> Vec<u8> { self.data.lock().unwrap()[&b.addr()].clone() }
    }

    impl Backend for Mem {
        fn name(&self) -> &'static str { "mem" }
        fn device(&self) -> String { "mem".into() }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let addr = self.next.fetch_add(0x10_0000, std::sync::atomic::Ordering::Relaxed);
            let b = Buf::new(addr, bytes.max(1), ());
            self.data.lock().unwrap().insert(addr, vec![0; bytes.max(1)]);
            Ok(b)
        }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            anyhow::ensure!(!self.fail_put, "htod failed");
            anyhow::ensure!(off + src.len() <= dst.len(), "htod out of range");
            self.store(dst, |v| v[off..off + src.len()].copy_from_slice(src));
            Ok(())
        }
        fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
            anyhow::ensure!(!self.fail_dtoh, "dtoh failed");
            anyhow::ensure!(off + dst.len() <= src.len(), "dtoh out of range");
            let mut got = None;
            self.store(src, |v| got = Some(v[off..off + dst.len()].to_vec()));
            dst.copy_from_slice(&got.unwrap());
            Ok(())
        }
        fn dtod(&self, _: &Buf, _: usize, _: &Buf, _: usize, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn memset(&self, dst: &Buf) -> anyhow::Result<()> { self.store(dst, |v| v.fill(0)); Ok(()) }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> { unimplemented!() }
        fn sync(&self) -> anyhow::Result<()> { Ok(()) }
        fn graph(&self, _: u64, _: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { unimplemented!() }
        fn host_mailbox(&self, _: usize) -> anyhow::Result<(Buf, *mut u32)> { unimplemented!() }
        fn kv_words(&self, n: usize) -> usize { n }
        fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> anyhow::Result<()> { unimplemented!() }
        fn int8_gemm(&self, _: GgmlType) -> bool { false }
        fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> anyhow::Result<()> { unimplemented!() }
        fn gemv(&self, _: &GpuTensor, _: u64, _: u64) -> anyhow::Result<()> { unimplemented!() }
        fn gemvn(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: usize, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn gemvq(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn moe_gemv(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: Option<(i64, i64)>, _: u64) -> anyhow::Result<()> { unimplemented!() }
        fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> anyhow::Result<()> { unimplemented!() }
        fn quant_xq(&self, _: u64, _: usize, _: usize, _: usize, _: u64) -> anyhow::Result<()> { unimplemented!() }
        fn rms_norm(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { unimplemented!() }
        fn rms_norm_q(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: u64, _: u64) -> anyhow::Result<()> { unimplemented!() }
        fn argmax_rows(&self, _: u64, _: usize, _: usize, _: u64) -> anyhow::Result<()> { unimplemented!() }
        fn l2_norm(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { unimplemented!() }
        fn rope_pairs(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: f32, _: usize, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn rms_norm_rope_kv(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: f32, _: u64, _: u64, _: u64) -> anyhow::Result<()> { unimplemented!() }
        fn add(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn swiglu(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn conv_silu(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { unimplemented!() }
        fn deltanet(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: bool, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn norm_gate(&self, _: u64, _: u64, _: u64, _: usize, _: usize, _: f32) -> anyhow::Result<()> { unimplemented!() }
        fn kv_store(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn attn_decode_gq(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: i32, _: usize, _: u64, _: usize) -> anyhow::Result<()> { unimplemented!() }
        fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> anyhow::Result<()> { unimplemented!() }
        fn moe_route(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize, _: u64, _: bool) -> anyhow::Result<()> { unimplemented!() }
        fn moe_combine(&self, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { unimplemented!() }
    }

    /// A cache over `layers` MoE layers of `n` experts with one pool of `layers * n` slots of 128 bytes; the first
    /// `resident` experts of every layer are placed. No model and no device: the placement flags are the whole state
    /// the fast path and `save_profile` read.
    /// A cache over pools of the given slot counts (one pool each, 128-byte slots), every slot filled in order, no
    /// device: the lend and release tests' whole state.
    fn fake_pools(slots: &[usize], n: usize) -> ExpertCache {
        let total: usize = slots.iter().sum();
        let mut c = ExpertCache { pools: vec![], layers: (0..total / n).map(|_| None).collect(), n_expert: n,
            counts: vec![1.0; total / n * n], long: vec![1.0; total / n * n], prompt: vec![0.0; total / n * n],
            steady: 1.0, profile: None, recorded: false, swaps: 0 };
        for (p, &slots) in slots.iter().enumerate() {
            let addr = 0x1_0000 * (p as u64 + 1);
            c.pools.push(Pool { buf: Buf::new(addr, slots * 128, ()), slot_bytes: 128, owner: Vec::new(), lent: 0, broken: false });
            for s in 0..slots {
                let (il, e) = (s / n, s % n);
                c.pools[p].owner.push((il, e));
                c.layers[il].get_or_insert_with(|| LayerExperts {
                    pool: p, mats: [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 128 }; 3],
                    table: vec![-1; n], table_dev: Buf::new(0, 4 * n, ()),
                }).table[e] = (c.pools[p].owner.len() - 1) as i32;
            }
        }
        c
    }

    fn fake(layers: usize, n: usize, resident: usize, profile: Option<PathBuf>) -> ExpertCache {
        let pool = Pool { buf: Buf::new(0, layers * n * 128, ()), slot_bytes: 128, owner: Vec::new(), lent: 0, broken: false };
        let ls = (0..layers).map(|il| Some(LayerExperts {
            pool: 0,
            mats: [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 128 }; 3],
            table: vec![-1; n],
            // A buffer of its own, so a sync does not overwrite the pool's bytes in `Mem`'s store.
            table_dev: Buf::new(0x4000_0000 + il as u64 * 0x1000, 4 * n, ()),
        })).collect();
        let mut c = ExpertCache { pools: vec![pool], layers: ls, n_expert: n, counts: vec![0.0; layers * n],
            long: vec![0.0; layers * n], prompt: vec![0.0; layers * n], steady: 1.0, profile, recorded: false, swaps: 0 };
        for il in 0..layers {
            for e in 0..resident {
                let slot = c.pools[0].owner.len();
                c.pools[0].owner.push((il, e));
                c.layers[il].as_mut().unwrap().table[e] = slot as i32;
            }
        }
        c
    }

    /// `release` shrinks the pool by the slot bytes it drops, drops the coldest experts (first in `owner` order on a
    /// tie), and rewrites every table to the compacted slot indices, `-1` for the dropped ones.
    #[test]
    fn release_drops_the_coldest_and_reindexes_the_tables() {
        let d = Mem::new();
        let mut c = fake(2, 4, 4, None);
        // The same cache with routing counts: expert 1 of layer 0 is the coldest, expert 3 of layer 1 the hottest, so
        // the drop follows the counts and not the slot order. Slots 0..8 hold (0,0)..(0,3), (1,0)..(1,3).
        c.counts = [10.0, 1.0, 2.0, 10.0, 10.0, 10.0, 10.0, 20.0].to_vec();
        // Give each slot's start a byte that names its owner, so the copy can be checked.
        let pool = c.pools[0].buf.clone();
        d.store(&pool, |v| for s in 0..8 { v[s * 128] = s as u8 + 1 });
        let (freed, r) = c.release(&d, 2 * 128); r.unwrap();
        assert_eq!(freed, 2 * 128);
        assert_eq!(c.resident_count(), 6);
        assert_eq!(c.slot_bytes_total(), 6 * 128);
        assert_eq!(c.slot(0, 1), -1, "the coldest expert went");
        assert_eq!(c.slot(0, 2), -1, "and the next coldest");
        // Kept experts, compacted in slot order: (0,0) (0,3) (1,0) (1,1) (1,2) (1,3).
        let kept = [(0usize, 0usize), (0, 3), (1, 0), (1, 1), (1, 2), (1, 3)];
        for (j, &(il, e)) in kept.iter().enumerate() {
            assert_eq!(c.slot(il, e), j as i32, "layer {il} expert {e}");
        }
        // The pool's bytes came across: the kept slot that was slot 3 of the old buffer now starts the 6-slot one with
        // its old marker, compacted in the keep order ((0,0), (0,3), (1,0), (1,1), 1,2, 1,3 = old slots 0,3,4,5,6,7).
        let bytes = d.bytes(&c.pools[0].buf);
        assert_eq!(bytes.len(), 6 * 128);
        assert_eq!(bytes[0], 1);
        assert_eq!(bytes[128], 4);
        assert_eq!(bytes[5 * 128], 8);
    }

    /// `release` takes only what `bytes` needs, and nothing when the cache is already small enough: the common case
    /// (an alloc that fits) never reaches it, and a growth that needs less than a slot takes a whole slot.
    #[test]
    fn release_frees_enough_and_no_more() {
        let d = Mem::new();
        let mut c = fake(2, 4, 4, None);
        assert_eq!(c.release(&d, 0).0, 0);
        assert_eq!(c.resident_count(), 8);
        let (freed, r) = c.release(&d, 129); r.unwrap();
        assert_eq!(freed, 2 * 128, "129 bytes take two 128-byte slots");
        assert_eq!(c.resident_count(), 6);
        // More than the pool holds: everything goes, and the pool is empty rather than gone.
        let (freed, r) = c.release(&d, 1 << 40); r.unwrap();
        assert_eq!(freed, 6 * 128);
        assert_eq!(c.resident_count(), 0);
        assert_eq!(c.slot_bytes_total(), 0);
        assert!((0..2).all(|il| (0..4).all(|e| c.slot(il, e) == -1)));
    }

    /// A failed host stage leaves the pool as it was: `release` is best effort, not a partial teardown.
    #[test]
    fn a_failed_stage_leaves_the_pool_alone() {
        let mut d = Mem::new();
        d.fail_dtoh = true;
        let mut c = fake(2, 4, 4, None);
        let before = (c.resident_count(), c.slot_bytes_total(), c.slot(0, 0));
        assert_eq!(c.release(&d, 4 * 128).0, 0);
        assert_eq!((c.resident_count(), c.slot_bytes_total(), c.slot(0, 0)), before);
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

    #[test]
    fn lend_takes_whole_slots_off_the_end_of_a_pool() {
        let g = Mem::new();
        let mut c = fake_pools(&[300], 4);
        let cnt = c.pools[0].owner.len();
        let gone_experts: Vec<(usize, usize)> = c.pools[0].owner[cnt - 3..].to_vec();
        let (addr, len, slots) = c.lend(&g, 3 * 128).unwrap().expect("a 300-slot pool lends 3 slots");
        assert_eq!((slots, len), (3, 3 * 128));
        assert_eq!(addr, c.pools[0].buf.addr() + ((cnt - 3) * 128) as u64, "the loan starts where `owner` now ends");
        assert_eq!(c.pools[0].owner.len(), cnt - 3, "the lent slots left `owner`");
        for (il, e) in gone_experts {
            assert_eq!(c.layers[il].as_ref().unwrap().table[e], -1, "a lent expert's table says -1");
        }
        // The bytes are the caller's: whatever writes them is not a slot any more.
        let loan_from = (c.pools[0].buf.len() - len) as usize / 128;
        assert!(c.pools[0].owner.len() <= loan_from);
    }

    /// A second loan starts above the first, never over it: `owner` is the boundary, not the buffer's end.
    #[test]
    fn a_second_loan_does_not_overlap_the_first() {
        let g = Mem::new();
        let mut c = fake_pools(&[300], 4);
        let (a1, _, _) = c.lend(&g, 10 * 128).unwrap().unwrap();
        let (a2, l2, _) = c.lend(&g, 10 * 128).unwrap().unwrap();
        assert!(a2 + l2 as u64 <= a1, "the second loan lies below the first, not over it");
        assert_eq!(c.pools[0].lent, 20, "the pool knows both loans are out");
    }

    /// A loan whose table sync fails is put back: the caller never gets the handle, so nothing could ever refill it,
    /// and a pool stuck at `lent > 0` is skipped by `release` for the rest of the process.
    #[test]
    fn a_failed_lend_puts_the_pool_back() {
        let mut g = Mem::new();
        let mut c = fake_pools(&[300], 4);
        let before: Vec<(usize, usize)> = c.pools[0].owner.clone();
        let tables: Vec<Vec<i32>> = c.layers.iter().map(|l| l.as_ref().unwrap().table.clone()).collect();
        g.fail_put = true;
        assert!(c.lend(&g, 3 * 128).is_err(), "the sync failure reaches the caller");
        g.fail_put = false;
        assert_eq!(c.pools[0].owner, before, "the slots are owner again");
        assert_eq!(c.pools[0].lent, 0, "no loan is out");
        for (il, l) in c.layers.iter().enumerate() { assert_eq!(l.as_ref().unwrap().table, tables[il], "layer {il}'s table is back"); }
    }

    /// `refill` only takes back the last loan out: returning one while a later one is still out would grow `owner`
    /// over that loan's bytes.
    #[test]
    fn refill_takes_the_loans_back_in_order() {
        let g = Mem::new();
        let mut c = fake_pools(&[300], 4);
        let first = c.lend(&g, 5 * 128).unwrap().unwrap();
        let second = c.lend(&g, 5 * 128).unwrap().unwrap();
        assert!(c.refill((first.0, first.1)).is_err(), "the first loan cannot come back before the second");
        assert_eq!(c.pools[0].lent, 10, "nothing came back");
        c.refill((second.0, second.1)).unwrap();
        assert_eq!(c.pools[0].lent, 5);
        c.refill((first.0, first.1)).unwrap();
        assert_eq!(c.pools[0].lent, 0);
        assert_eq!(c.pools[0].owner.len(), 300, "every slot is owner again");
    }

    /// `release` that shrinks a pool and then fails a table sync still reports the bytes it freed: the caller is
    /// retrying an allocation with them.
    #[test]
    fn release_reports_what_it_freed_before_a_sync_failure() {
        let mut g = Mem::new();
        let mut c = fake_pools(&[300], 4);
        g.fail_put = true;
        let (freed, r) = c.release(&g, 4 * 128);
        let e = r.expect_err("the table sync fails");
        assert!(freed > 0, "the freed count is a value, not just a message: {freed}");
        assert!(format!("{e:#}").contains("released"), "{e:#}");
        assert!(c.pools[0].buf.len() < 300 * 128, "the pool shrank before the failure");
    }

    /// A `release` whose table sync failed marks its pool unusable, so no forward can route through the stale device
    /// table; a `release` that syncs cleanly does not.
    #[test]
    fn a_release_that_cannot_sync_marks_the_cache_unusable() {
        let mut g = Mem::new();
        let mut c = fake_pools(&[300], 4);
        assert!(!c.unusable());
        g.fail_put = true;
        let (freed, r) = c.release(&g, 4 * 128);
        assert!(r.is_err() && freed > 0, "the release freed bytes and then failed");
        assert!(c.unusable(), "a stale device table must stop the next forward");
        let g2 = Mem::new();
        let mut c2 = fake_pools(&[300], 4);
        let (_, r) = c2.release(&g2, 4 * 128);
        r.unwrap();
        assert!(!c2.unusable(), "a clean release leaves the cache usable");
    }

    /// `release` leaves a pool with a loan outstanding alone: the prefill scratch holds a view of those bytes for the
    /// session, and reallocating the pool would free it under the scratch. With one pool it frees nothing; with a
    /// second, un-lent pool the shortfall comes from that one.
    #[test]
    fn release_does_not_shrink_a_lent_pool() {
        let g = Mem::new();
        let mut c = fake_pools(&[300, 300], 4);
        let before: Vec<u64> = c.pools.iter().map(|p| p.buf.addr()).collect();
        let (addr, len, _) = c.lend(&g, 10 * 128).unwrap().unwrap();
        let p = c.pools.iter().position(|p| addr >= p.buf.addr() && addr < p.buf.addr() + p.buf.len() as u64).unwrap();
        let (freed, r) = c.release(&g, 1 << 20); r.unwrap();
        assert!(freed > 0, "the other pool freed its slots");
        assert_eq!(c.pools[p].buf.addr(), before[p], "the lent pool's buffer did not move");
        assert_eq!(c.pools[p].buf.len(), 300 * 128, "nor shrink");
        assert_eq!(c.pools[p].lent, 10, "its loan is still out");
        assert_eq!(c.pools[1 - p].buf.len(), 0, "the other pool gave everything");
        c.refill((addr, len)).unwrap();
    }

    /// A lent slot cannot be filled again: `swap` (and so `adapt`) builds its cold side and writes its placements
    /// only over `0..owner.len()`, which the lend shrank, so no index it can choose falls in the loan. `refill` grows
    /// `owner` back and the next `swap`/`settle` fills the slots through the existing path.
    #[test]
    fn lent_slots_are_invisible_to_swap_and_refill_restores_them() {
        let g = Mem::new();
        let mut c = fake_pools(&[300], 4);
        let full = c.pools[0].owner.len();
        let (addr, len, slots) = c.lend(&g, 5 * 128).unwrap().unwrap();
        let loan_from = c.pools[0].owner.len();
        assert_eq!(loan_from, full - slots, "swap's cold side stops below the loan");
        c.refill((addr, len)).unwrap();
        assert_eq!(c.pools[0].owner.len(), full, "the slots are owner again");
        assert_eq!(c.pools[0].lent, 0, "the pool has no loan out");
    }

    /// A pool that cannot keep `LEND_KEEP` slots after the loan lends nothing, and no pool lends past its keep.
    #[test]
    fn a_pool_below_lend_keep_lends_nothing() {
        let g = Mem::new();
        let mut c = fake_pools(&[LEND_KEEP + 2], 2);
        assert!(c.lend(&g, 3 * 128).unwrap().is_none(), "128 kept out of 130 leaves 2 slots: no 3-slot loan");
        assert_eq!(c.lend(&g, 128).unwrap().map(|r| r.2), Some(1), "a one-slot loan leaves exactly the keep");
        // A small pool is skipped; the large one lends. Nothing lends past its own keep.
        let mut c = fake_pools(&[50, 300], 2);
        assert_eq!(c.lend(&g, 4 * 128).unwrap().map(|r| r.2), Some(4));
        assert_eq!(c.lend(&g, 300 * 128).unwrap(), None, "no pool can lend past its keep");
    }
}
