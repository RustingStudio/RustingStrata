//! Rows kept on a GPU (K/V, indexer keys) and the memory they grow into.

use super::*;
use crate::backend::Buf;

/// What of this process's frees the driver still lacks, for a wait that started at `since` (`Backend::returning`). HIP
/// keeps no such account: there the wait is for whatever lacks, `FREE_SETTLE` in all.
pub(super) fn returning(be: &dyn crate::backend::Backend, since: std::time::Instant) -> usize {
    if be.name() != "hip" { return be.returning(); }
    if since.elapsed() <= crate::backend::FREE_SETTLE { usize::MAX } else { 0 }
}

impl Dev {
    /// The address of rows (`rb` bytes each) that stay on the first GPU under `key`: the rows from `new` on (and
    /// any not yet uploaded) go up, the ones before are taken as unchanged since the last call.
    pub(super) fn rows_on_card(&mut self, key: usize, new: usize, data: &[u8], rb: usize) -> Option<u64> {
        self.rows_on(0, key, new, data, rb)
    }
    /// `rows_on_card` on GPU `d` (a `key` stays on one GPU).
    pub(super) fn rows_on(&mut self, d: usize, key: usize, new: usize, data: &[u8], rb: usize) -> Option<u64> {
        let n = data.len() / rb;
        let from = self.rows_room(d, key, new, n, rb)?;
        let be = &self.parts[d].be;
        let (b, f) = self.kv.get_mut(&key)?;
        if from < n { be.htod(&data[from * rb..], b, from * rb).ok()?; }
        *f = n;
        Some(b.addr())
    }
    /// The buffer under `key` on GPU `d` for `n` rows of `per` bytes: kept when it holds them, else allocated anew.
    /// Returns the first row to upload: `new`, or an earlier one not yet up, or 0 for a new buffer. The rows from
    /// there on count as stale until the caller's copy is through. None too for rows in an address range that lacks
    /// the memory: `rows_ensure` binds it.
    pub(super) fn rows_room(&mut self, d: usize, key: usize, new: usize, n: usize, per: usize) -> Option<usize> {
        let from = match self.kv.get(&key) {
            Some((b, f)) if b.len() >= n * per => (*f).min(new),
            _ if self.ranges.contains_key(&key) => return None,
            _ => {
                // Room for a quarter more rows (at least 4096): doubling overshot --ctx by up to 2x and ran a long
                // prompt out of VRAM. Short of VRAM, give back expert slots first.
                self.kv.remove(&key);
                let bytes = per * (n + n / 4).max(4096);
                let b = match self.parts.get(d)?.be.alloc(bytes) {
                    Ok(b) => b,
                    Err(_) => { self.release(d, bytes); self.parts[d].be.alloc(bytes).ok()? }
                };
                self.kv.insert(key, (b, 0));
                0
            }
        };
        self.kv.get_mut(&key)?.1 = from;
        Some(from)
    }
    /// `release` for experts whose slots go back to the arena and not to the driver, so the budget stays: what the
    /// cache can hold is what the arena has free (`expert_fits`).
    pub(super) fn evict_to_arena(&mut self, bytes: usize) -> usize {
        let budget = self.parts[0].budget;
        let freed = self.release(0, bytes);
        self.parts[0].budget = budget;
        freed
    }
    /// Memory for `rows` and `scr` bytes of the part's scratch, before a prompt chunk or a decode step uses them,
    /// after Basalt's `ensure_positions`: each has an address range as long as the context of `ctx` tokens, and what
    /// is missing before its last row is bound in one piece, rounded up to the driver's granule
    /// (`Backend::bind_granule`), so nothing held moves. Where the card lacks the room, the planned copies are
    /// settled (`settle`) and the least used experts leave the cache, as many as it takes.
    /// While a prompt borrows the cache none leaves, its plan holds their addresses. An error when the room is not
    /// there (the driver itself would report none): nothing stays bound that was not before, and the cache takes
    /// its room back. Ok(false), and nothing done, on a device without memory in portions, or where these rows get no address
    /// ranges: they then stay without (`moving`), since a range later on would lack what they hold.
    pub fn rows_ensure(&mut self, rows: &[RowsAt], ctx: usize, scr: usize, settle: &mut dyn FnMut(&mut Dev) -> Option<()>) -> anyhow::Result<bool> {
        if self.parts.is_empty() || rows.iter().any(|r| self.moving.contains(&r.0)) { return Ok(false); }
        let mut new = vec![];
        for &(key, per, host, _) in rows {
            if self.ranges.contains_key(&key) { continue; }
            let step = self.parts[0].be.bind_granule();
            match self.parts[0].be.portions((ctx * per).next_multiple_of(step.max(1)), step, host) {
                Ok(Some(r)) => new.push((key, r)),
                Ok(None) => return Ok(false),
                Err(e) if rows.iter().any(|r| self.ranges.contains_key(&r.0)) => return Err(e),
                Err(_) => { self.moving.extend(rows.iter().map(|r| r.0)); return Ok(false); }
            }
        }
        for (key, r) in new {
            self.kv.insert(key, (Buf::new(r.addr(), 0, r.clone()), 0));
            self.ranges.insert(key, r);
        }
        anyhow::ensure!(rows.iter().all(|r| r.3 * r.1 <= self.ranges[&r.0].len()), "the context of {ctx} tokens is full");
        let had: Vec<usize> = rows.iter().map(|r| self.ranges[&r.0].bound()).collect();
        let scr = if self.parts[0].scr.lock().unwrap().len() < scr { scr } else { 0 };
        let (need, budget) = (self.rows_growth(rows) + scr, self.parts[0].budget);
        let done = (|| {
            if need > 0 { self.make_room(need, rows, scr, settle)?; }
            for r in rows { self.ranges[&r.0].bind_to(r.3 * r.1)?; }
            if scr > 0 {
                // The calls that use the scratch read their results back before they return: it is idle here.
                let b = self.parts[0].be.alloc(scr)?;
                *self.parts[0].scr.lock().unwrap() = b;
            }
            Ok(true)
        })();
        if done.is_err() {
            for (r, &had) in rows.iter().zip(&had) { let _ = self.ranges[&r.0].unbind_from(had); }
            self.parts[0].budget = budget;
            self.tier_grow(false);
        }
        for (key, ..) in rows {
            let r = &self.ranges[key];
            let x = self.kv.get_mut(key).unwrap();
            if x.0.len() != r.bound() { x.0 = Buf::new(r.addr(), r.bound(), r.clone()); }
        }
        done
    }
    /// Room on the card for the `need` bytes that `rows` and `scr` bytes of scratch or of a prompt chunk's buffers take
    /// (`rows_ensure`, `chunk_ensure`).
    pub(super) fn make_room(&mut self, need: usize, rows: &[RowsAt], scr: usize, settle: &mut dyn FnMut(&mut Dev) -> Option<()>) -> anyhow::Result<()> {
        let n = rows.iter().map(|r| r.3).max().unwrap_or(0);
        let (mut short, had) = (self.short_of(need), self.exs.len());
        if short > 0 && !self.lending {
            settle(self).ok_or_else(|| anyhow::anyhow!("the planned expert copies did not settle"))?;
            // What is still short after a round, such as what other programs hold of the room that stays free, leaves
            // in the next. All the rest only where a round freed nothing.
            let mut all = false;
            while short > 0 {
                let want = if all { usize::MAX } else { short };
                let gone = if let Some(t) = tier() {
                    let over = t.lock().unwrap_or_else(|e| e.into_inner()).over_by(want);
                    if over > 0 { self.evict_to_arena(over); }
                    self.compact();
                    self.tier_give_back(want)
                } else {
                    let n = self.release(0, want);
                    let _ = self.parts[0].be.sync_freed();
                    n
                };
                short = self.short_of(need);
                if all { break; }
                all = gone == 0;
            }
        }
        let room = if short > 0 { self.room_for(need) } else { need };
        if room < need {
            // What `n` tokens take grows with `n`: the first count without room, by bisection.
            let takes = |n: usize| self.rows_growth(&rows.iter().map(|r| (r.0, r.1, r.2, r.3.min(n))).collect::<Vec<_>>()) + scr;
            let (mut fits, mut over) = (0, n);
            while over - fits > 1 { let m = fits.midpoint(over); if takes(m) <= room { fits = m } else { over = m } }
            return Err(NoRoom { fits, tokens: n, need, room }.into());
        }
        if self.exs.len() < had {
            let what = if n > 0 { format!("the context of {n} tokens") } else { format!("a prompt chunk with {} MiB of buffers", need >> 20) };
            let line = format!("{what} takes room from the expert cache, which now holds {} expert matrices in VRAM", self.exs.len());
            // A cache that fills the card (`arena_limit`) gives way like this as a matter of course.
            if self.follows_text() && TIER_LENDS.load(std::sync::atomic::Ordering::Relaxed) { crate::detail!("{line}"); } else { crate::say!("warning: {line}"); }
        }
        Ok(())
    }
    /// The bytes the card has for `need` more: this process's count, which sees a free at once, and the kernel
    /// driver's, which sees it a moment later and is waited for where only it lacks them (`settled_room`).
    pub(super) fn room_for(&self, need: usize) -> usize {
        let (be, t) = (&self.parts[0].be, std::time::Instant::now());
        crate::gpu_arena::settled_room(need, self.room_left(), self.room_kept(), &crate::gpu_arena::Count { free: || be.free_now(), returning: || returning(&**be, t) })
    }
    /// What the card lacks for `need` bytes beside what stays free (`room_kept`), by this process's count and by the
    /// kernel driver's: not capped at `need`, since other programs may hold some of what stays free.
    pub(super) fn lacks(&self, need: usize) -> (usize, usize) {
        let (be, want) = (&self.parts[0].be, need + self.room_kept());
        let own = be.mem_used().map_or_else(|| need.saturating_sub(self.room_left()), |u| (want + u.saturating_sub(self.used0)).saturating_sub(self.free0));
        (own, be.free_now().map_or(0, |f| want.saturating_sub(f)))
    }
    /// What must leave the card for `need` more bytes: what this process's count lacks, and where it lacks nothing what
    /// the kernel driver's still does after the wait of `room_for`.
    fn short_of(&self, need: usize) -> usize {
        let t = std::time::Instant::now();
        loop {
            // Asked first, as in `Count::settled`.
            let returning = returning(&*self.parts[0].be, t);
            let (own, card) = self.lacks(need);
            if own > 0 { return own; }
            if card == 0 || returning < card { return card; }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    /// The VRAM the address ranges of `rows` take on (`rows_ensure`).
    pub fn rows_growth(&self, rows: &[RowsAt]) -> usize {
        rows.iter().filter(|r| !r.2).map(|&(key, per, _, n)| {
            let (step, bound) = self.ranges.get(&key).map_or_else(|| (self.parts[0].be.bind_granule().max(1), 0), |r| (r.portion(), r.bound()));
            (n * per).next_multiple_of(step).saturating_sub(bound)
        }).sum()
    }
    /// Whether a buffer under one of `rows` is short of its rows.
    pub fn rows_short(&self, rows: &[RowsAt]) -> bool { rows.iter().any(|&(key, per, _, n)| self.rows_cap(key, per) < n) }
    /// Buffers for `rows` on a device without memory in portions (`rows_room`); a new one holds no row yet. Between
    /// two tokens: it may take slots from the expert cache.
    pub fn rows_renew(&mut self, rows: &[RowsAt]) -> Option<()> {
        for &(key, per, host, n) in rows {
            if host && self.rows_cap(key, per) < n && !self.ranges.contains_key(&key)
                && let Ok(Some((b, _))) = self.parts.first()?.be.alloc_host_mapped(per * (n + n / 4).max(4096)) {
                self.kv.insert(key, (b, 0));
            }
            self.rows_room(0, key, usize::MAX, n, per)?;
        }
        Some(())
    }
    /// The f16 copies of K and V rows (`hd` f32 values a row, already on the f16 grid, so the copy is exact) that stay
    /// on the first GPU, K under `key` and V under `v_key`. The rows from `new` on (and any not yet uploaded) go up,
    /// the ones before are taken as unchanged since the last call. Returns the addresses of the K and the V rows.
    pub(super) fn kv_rows_f16(&mut self, key: usize, new: usize, k: &[f32], v: &[f32], hd: usize) -> Option<(u64, u64)> {
        if hd == 0 || v.len() != k.len() || k.len() % hd != 0 { return None; }
        let n = k.len() / hd;
        Some((self.rows_up(key, new, n, n, k, hd, true)?, self.rows_up(v_key(key), new, n, n, v, hd, true)?))
    }
    /// Room for `n` rows of `w` values of `x` under `key` (as f16 or f32), with those from `new` on, and any not yet
    /// up, uploaded as far as row `to`. Returns the rows' address.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rows_up(&mut self, key: usize, new: usize, to: usize, n: usize, x: &[f32], w: usize, f16: bool) -> Option<u64> {
        let per = if f16 { 2 * w } else { 4 * w };
        let from = self.rows_room(0, key, new, n, per)?;
        let be = &self.parts[0].be;
        let (b, f) = self.kv.get_mut(&key)?;
        if from < to {
            let x = x.get(from * w..to * w)?;
            if f16 {
                let half: Vec<u16> = x.iter().map(|&x| half::f16::from_f32(x).to_bits()).collect();
                be.htod(bytes_of(&half), b, from * per).ok()?;
            } else { be.htod(bytes_of(x), b, from * per).ok()?; }
        }
        *f = to;
        Some(b.addr())
    }
    /// Forget the rows kept on the card under `keys` (`rows_on`, `kv_rows_f16`) and free their VRAM: their owner was
    /// reset or dropped.
    pub fn forget_rows(&mut self, keys: &[usize]) {
        for k in keys { self.kv.remove(k); self.ranges.remove(k); self.moving.remove(k); }
    }
    /// The card address of the buffer under `key`; None without one.
    pub fn rows_addr(&self, key: usize) -> Option<u64> { self.kv.get(&key).map(|x| x.0.addr()) }
    /// The rows of `per` bytes the buffer under `key` has room for; 0 without one.
    pub fn rows_cap(&self, key: usize, per: usize) -> usize { self.kv.get(&key).map_or(0, |x| x.0.len() / per.max(1)) }
    /// Count at most `n` rows as up under each of `keys`: their owner dropped the rows past them (a checkpoint
    /// restored), and what it writes there next comes up from its host copy.
    pub fn rows_cut(&mut self, keys: &[usize], n: usize) {
        for k in keys { if let Some(x) = self.kv.get_mut(k) { x.1 = x.1.min(n); } }
    }
    /// The rows that are up under `key` (`rows_on`, `kv_rows_f16`, `idx_attn_card`); 0 without a buffer.
    pub fn rows_held(&self, key: usize) -> usize { self.kv.get(&key).map_or(0, |x| x.1) }
}
