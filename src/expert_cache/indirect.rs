//! Segmented storage, slot metadata, and transactional resizing for indirect expert addressing.

use super::{place_in, ExpertCache, ExpertSource, LayerExperts, Pages, Pool, ResizeTelemetry, Segment};
use crate::backend::{Backend, Buf};
use crate::gpu_arena::DeviceLedger;

/// Target segment size in bytes for indirect expert addressing (`STRATA_EXPERT_SEGMENT_MB`, default 64 MiB, [1, 512]).
pub(super) fn indirect_segment_bytes() -> usize {
    let mb = std::env::var("STRATA_EXPERT_SEGMENT_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(crate::gpu_arena::segmented::DEFAULT_SEGMENT >> 20)
        .clamp(1, 512);
    mb << 20
}

impl Pool {
    pub(super) fn indirect(gpu: &dyn Backend, slot_bytes: usize, k: usize, slots: usize, seg_target: usize) -> anyhow::Result<Self> {
        let plan = crate::gpu_arena::segmented::SegmentPlan::build(slot_bytes, k, slots, seg_target);
        let max_slots = plan.address_table_bytes / std::mem::size_of::<u64>();
        let mut segments = Vec::with_capacity(plan.segment_slots.len());
        let mut slot_locs = vec![None; max_slots];
        let mut next_slot = 0;
        for take in plan.segment_slots {
            let buf = gpu.zeros::<u8>(take * slot_bytes)?;
            let seg_idx = segments.len();
            for s in 0..take {
                slot_locs[next_slot] = Some((seg_idx, s * slot_bytes));
                next_slot += 1;
            }
            segments.push(Segment { buf, slots: take });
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

fn sync_table_entry(layers: &[Option<LayerExperts>], gpu: &dyn Backend, il: usize, e: usize, meta_htod: &mut u64) -> anyhow::Result<()> {
    if let Some(lx) = layers[il].as_ref() {
        let v = lx.table[e];
        gpu.put(&[v], &lx.table_dev, e)?;
        *meta_htod += std::mem::size_of::<i32>() as u64;
    }
    Ok(())
}

pub(super) fn sync_addr_table_at(pools: &[Pool], gpu: &dyn Backend, p: usize, meta_htod: &mut u64) -> anyhow::Result<()> {
    if let Some(dev) = pools.get(p).and_then(|pool| pool.slot_addrs_dev.as_ref()) {
        let addrs = &pools[p].slot_addrs;
        gpu.put(addrs, dev, 0)?;
        *meta_htod += (addrs.len() * std::mem::size_of::<u64>()) as u64;
    }
    Ok(())
}

pub(super) fn sync_addr_entry(pools: &[Pool], gpu: &dyn Backend, p: usize, slot: usize, meta_htod: &mut u64) -> anyhow::Result<()> {
    if let Some(dev) = pools.get(p).and_then(|pool| pool.slot_addrs_dev.as_ref()) {
        let addr = pools[p].slot_addrs[slot];
        gpu.put(&[addr], dev, slot)?;
        *meta_htod += std::mem::size_of::<u64>() as u64;
    }
    Ok(())
}

impl ExpertCache {
    /// Disable inference before attempting cleanup. Keep ownership of all allocations even if cleanup fails.
    pub(super) fn quarantine(&mut self, gpu: &dyn Backend, cause: anyhow::Error) -> anyhow::Error {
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

    fn rollback(&mut self, gpu: &dyn Backend, err: anyhow::Error, restored: anyhow::Result<()>) -> anyhow::Error {
        match restored {
            Ok(()) => err,
            Err(rollback) => self.quarantine(gpu, err.context(format!("expert metadata rollback failed: {rollback:#}"))),
        }
    }

    fn expert_score(&self, il: usize, e: usize) -> f32 {
        let idx = il * self.n_expert + e;
        self.counts[idx] + 0.01 * self.long[idx]
    }

    pub(super) fn resize_indirect(&mut self, m: &dyn ExpertSource, gpu: &dyn Backend, budget: usize, ledger: Option<&mut DeviceLedger>) -> anyhow::Result<bool> {
        self.resize_indirect_inner(m, gpu, budget, ledger)
    }

    fn copy_slot(&mut self, gpu: &dyn Backend, pool: usize, from: (usize, usize), to: (usize, usize)) -> anyhow::Result<()> {
        let p = &self.pools[pool];
        let bytes = p.slot_bytes;
        let copy = gpu.dtod(&p.segments[from.0].buf, from.1, &p.segments[to.0].buf, to.1, bytes)
            .and_then(|_| gpu.sync());
        if let Err(err) = copy {
            // A failed submission or wait can still leave a queued write to the destination.
            if let Err(drain) = self.sync_storage(gpu) {
                return Err(self.quarantine(gpu, err.context(format!("draining a failed expert copy: {drain:#}"))));
            }
            return Err(err);
        }
        self.dtod_bytes += bytes as u64;
        Ok(())
    }

    fn alloc_and_push_segment(
        &mut self,
        gpu: &dyn Backend,
        pool_idx: usize,
        slots: usize,
        bytes: usize,
        ledger: Option<&mut DeviceLedger>,
    ) -> anyhow::Result<usize> {
        use crate::gpu_arena::{BudgetCategory, ReservationError};

        let Some(ledger) = ledger else {
            let buf = gpu.zeros::<u8>(bytes)?;
            let len = buf.len();
            self.pools[pool_idx].segments.push(Segment { buf, slots });
            return Ok(len);
        };
        self.commit_budget(ledger)?;
        ledger.reconcile(gpu.mem_info()?.0);
        match ledger.begin_reservation(BudgetCategory::ExpertCache, bytes, false) {
            Ok(()) => {}
            Err(ReservationError::InsufficientHeadroom { shortfall }) => {
                anyhow::bail!("expert resize peak is {shortfall} bytes short");
            }
            Err(ReservationError::ActiveReservation(r)) => {
                anyhow::bail!(
                    "expert resize blocked by active reservation ({} bytes {:?})",
                    r.allocated_bytes.max(r.reserved_bytes),
                    r.state
                );
            }
            Err(ReservationError::NoActiveReservation) => {
                anyhow::bail!("expert resize reservation state missing");
            }
        }
        match gpu.zeros::<u8>(bytes) {
            Ok(buf) => {
                let len = buf.len();
                let _ = ledger.record_reservation_alloc(len);
                self.pools[pool_idx].segments.push(Segment { buf, slots });
                let res = self.budget_reservation(0)?;
                ledger.commit_expert_reservation(
                    res.target_bytes,
                    res.metadata_bytes,
                    res.segment_slack_bytes,
                    res.strategy,
                );
                Ok(len)
            }
            Err(e) => {
                if gpu.sync().is_ok() && gpu.sync_freed().is_ok() {
                    ledger.abort_reservation();
                    Err(e)
                } else {
                    // Device memory release is unconfirmed: keep the reserved bytes accounted for
                    // as Retained and quarantine the cache to block unsafe inference/retries.
                    let _ = ledger.record_reservation_alloc(bytes);
                    ledger.retain_reservation();
                    Err(self.quarantine(gpu, e.context("failed to confirm GPU release after expert segment allocation error")))
                }
            }
        }
    }

    fn resize_indirect_inner(&mut self, m: &dyn ExpertSource, gpu: &dyn Backend, budget: usize, mut ledger: Option<&mut DeviceLedger>) -> anyhow::Result<bool> {
        let total: usize = self.specs.iter().map(|(b, k)| b * k).sum();
        let minimum: usize = self.specs.iter().map(|&(stride, _)| stride).sum();
        let eff_budget = budget.min(self.full.0).max(minimum);
        // Size each pool from its share of the budget left after reserving its one-slot floor.
        let available = eff_budget - minimum;
        let surplus = total - minimum;
        let want: Vec<usize> = self.specs.iter().map(|&(_, k)| {
            1 + ((available as u128 * (k - 1) as u128) / surplus.max(1) as u128) as usize
        }).collect();
        let mut changed = false;
        if self.pools.iter().zip(&want).any(|(pool, &target)| target < pool.slot_cap() || target > pool.resident_count()) {
            // Drain transfers and discard recorded physical addresses before touching slots.
            self.sync_storage(gpu)?;
            gpu.graph_clear()?;
        }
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
                    let new_seg_idx = self.pools[p].segments.len();
                    match self.alloc_and_push_segment(gpu, p, target_slots, target_slots * stride, ledger.as_deref_mut()) {
                        Ok(alloc_len) => {
                            tel.allocated_gpu_bytes += alloc_len as u64;
                            for (k, &(slot, _, _)) in all_live.iter().take(keep_n).enumerate() {
                                let (src_seg, src_off) = self.pools[p].slot_locs[slot].unwrap();
                                let dst_off = k * stride;
                                self.copy_slot(gpu, p, (src_seg, src_off), (new_seg_idx, dst_off))?;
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
                                changed = true;
                            }
                            for &(slot, _, _) in all_live.iter().skip(keep_n) {
                                self.invalidate_slot(gpu, p, slot)?;
                                tel.evicted_experts += 1;
                                changed = true;
                            }
                            let freed = self.retire_unreferenced_segments(gpu)?;
                            tel.released_gpu_bytes += freed as u64;
                            if freed > 0 { changed = true; }
                        }
                        Err(err) if self.poisoned => return Err(err),
                        Err(_) => {
                            // Tight VRAM fallback: retire oversized segments first, then allocate exact compact segment.
                            let hot_keep: Vec<(usize, usize)> = all_live.iter().take(keep_n).map(|&(_, il, e)| (il, e)).collect();
                            for &(slot, _, _) in &all_live {
                                self.invalidate_slot(gpu, p, slot)?;
                                tel.evicted_experts += 1;
                                changed = true;
                            }
                            let freed = self.retire_unreferenced_segments(gpu)?;
                            tel.released_gpu_bytes += freed as u64;
                            let seg_idx = self.pools[p].segments.len();
                            let alloc_len = self.alloc_and_push_segment(gpu, p, target_slots, target_slots * stride, ledger.as_deref_mut())?;
                            tel.allocated_gpu_bytes += alloc_len as u64;
                            for (k, (il, e)) in hot_keep.into_iter().enumerate() {
                                let Some((slot, reused)) = self.pools[p].alloc_logical_slot() else { break };
                                self.pools[p].slot_locs[slot] = Some((seg_idx, k * stride));
                                self.pools[p].owner[slot] = Some((il, e));
                                self.admit_indirect_slot(m, gpu, p, il, e, slot)?;
                                tel.admitted_experts += 1;
                                if reused { tel.reused_logical_slots += 1; }
                                changed = true;
                            }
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

                    for (past_slot, pil, pe) in past {
                        let Some((src_seg, src_off)) = self.pools[p].slot_locs[past_slot] else { continue };
                        if let Some((dst_seg, dst_off)) = vacant_phys.pop() {
                            self.copy_slot(gpu, p, (src_seg, src_off), (dst_seg, dst_off))?;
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
                            changed = true;
                        } else if low_idx < low.len()
                            && self.expert_score(pil, pe) > self.expert_score(low[low_idx].1, low[low_idx].2)
                        {
                            let (cold_slot, _, _) = low[low_idx];
                            low_idx += 1;
                            let (dst_seg, dst_off) = self.pools[p].slot_locs[cold_slot].unwrap();
                            self.invalidate_slot(gpu, p, cold_slot)?;
                            gpu.sync()?;
                            self.copy_slot(gpu, p, (src_seg, src_off), (dst_seg, dst_off))?;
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
                            changed = true;
                        } else {
                            self.invalidate_slot(gpu, p, past_slot)?;
                            tel.evicted_experts += 1;
                            changed = true;
                        }
                    }

                    let freed = self.retire_unreferenced_segments(gpu)?;
                    tel.released_gpu_bytes += freed as u64;
                    if freed > 0 { changed = true; }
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
                    changed = true;
                }

                let mut need_slots = target_slots.saturating_sub(res_now);
                let mut per_seg = (seg_target / stride.max(1)).max(1);
                if need_slots >= 2 && per_seg >= need_slots && self.pools[p].segments.is_empty() {
                    per_seg = (need_slots / 2).max(1);
                }
                while need_slots > 0 {
                    let take = need_slots.min(per_seg);
                    let seg_idx = self.pools[p].segments.len();
                    let alloc_len = match self.alloc_and_push_segment(gpu, p, take, take * stride, ledger.as_deref_mut()) {
                        Ok(len) => len,
                        Err(err) if self.poisoned => return Err(err),
                        Err(err) => {
                            crate::say!("expert grow: segment allocation of {} MB failed ({err:#}); keeping {} resident experts",
                                (take * stride) >> 20, self.resident_count());
                            break;
                        }
                    };
                    tel.allocated_gpu_bytes += alloc_len as u64;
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
                        changed = true;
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
        Ok(changed)
    }

    fn admit_indirect_slot(&mut self, m: &dyn ExpertSource, gpu: &dyn Backend, p: usize, il: usize, e: usize, slot: usize) -> anyhow::Result<()> {
        let update = place_in(&mut self.layers, &mut self.pools, m, gpu, il, e, slot, Pages::Cold, &mut self.weight_htod_bytes)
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
    /// Relocate logical `slot` of indirect pool `pool_idx` into a newly allocated independent GPU segment via D2D
    /// copy, updating `slot_addrs` and `slot_addrs_dev` WITHOUT changing the logical slot ID in `lx.table`.
    pub(super) fn relocate_slot_to_new_segment_indirect(&mut self, gpu: &dyn Backend, pool_idx: usize, slot: usize) -> anyhow::Result<u64> {
        anyhow::ensure!(!self.poisoned, "expert cache is quarantined");
        anyhow::ensure!(self.indirect(), "relocate_slot_to_new_segment requires indirect addressing");
        let stride = self.pools[pool_idx].slot_bytes;
        anyhow::ensure!(slot < self.pools[pool_idx].capacity, "slot {slot} out of range");
        let (src_seg, src_off) = self.pools[pool_idx].slot_locs[slot]
            .ok_or_else(|| anyhow::anyhow!("slot {slot} has no backing segment to relocate"))?;
        self.sync_storage(gpu)?;
        gpu.graph_clear()?;
        let new_buf = gpu.zeros::<u8>(stride)?;
        let new_addr = new_buf.addr();
        let new_seg_idx = self.pools[pool_idx].segments.len();
        self.pools[pool_idx].segments.push(Segment { buf: new_buf, slots: 1 });
        if let Err(err) = self.copy_slot(gpu, pool_idx, (src_seg, src_off), (new_seg_idx, 0)) {
            if !self.poisoned && let Err(retire) = self.retire_unreferenced_segments(gpu) {
                return Err(err.context(format!("retiring unused expert segments: {retire:#}")));
            }
            return Err(err);
        }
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
    pub(super) fn invalidate_slot_indirect(&mut self, gpu: &dyn Backend, pool_idx: usize, slot: usize) -> anyhow::Result<()> {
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
    pub(super) fn retire_unreferenced_segments_indirect(&mut self, gpu: &dyn Backend) -> anyhow::Result<usize> {
        self.ensure_available()?;
        if !self.indirect() { return Ok(0); }
        let mut any_unreferenced = false;
        for pool in &self.pools {
            let mut used = vec![false; pool.segments.len()];
            for loc in pool.slot_locs.iter().flatten() { used[loc.0] = true; }
            if !used.iter().all(|&u| u) { any_unreferenced = true; break; }
        }
        if !any_unreferenced { return Ok(0); }

        self.sync_storage(gpu)?;
        gpu.graph_clear()?;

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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Model;
    use crate::expert_cache::ExpertAddressing;
    use crate::quant::GgmlType;
    use std::path::PathBuf;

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
    fn fused_expert_source_restores_segment_budget() {
        struct FusedExperts {
            gate_up: [[u8; 32]; 8],
            down: [[u8; 16]; 8],
        }

        impl ExpertSource for FusedExperts {
            fn n_layer(&self) -> usize { 1 }
            fn n_expert(&self) -> usize { self.down.len() }
            fn n_used(&self) -> usize { 1 }
            fn is_moe(&self, il: usize) -> bool { il == 0 }
            fn expert(&self, il: usize, e: usize) -> anyhow::Result<[crate::weights::Tensor<'_>; 3]> {
                assert_eq!(il, 0);
                let (gate, up) = self.gate_up[e].split_at(16);
                Ok([gate, up, self.down[e].as_slice()].map(|data| crate::weights::Tensor {
                    ty: crate::quant::GgmlType::F32, rows: 1, cols: 4, data, scale: 1.0,
                }))
            }
            fn profile_path(&self) -> PathBuf { PathBuf::new() }
        }

        let source = FusedExperts {
            gate_up: std::array::from_fn(|e| std::array::from_fn(|i| (32 * e + i) as u8)),
            down: std::array::from_fn(|e| [e as u8; 16]),
        };
        let gpu = FaultBackend::new();
        let mut cache = ExpertCache::new_with_addressing(&source, &gpu, 8 * 48, 0, 0..1, None, ExpertAddressing::Indirect).unwrap();
        let mut ledger = DeviceLedger::new(512 << 20, 512 << 20, 0, false, cache.storage_strategy());
        for slots in [2, 8] {
            assert!(cache.resize_accounted(&source, &gpu, slots * 48, &mut ledger).unwrap());
            assert_eq!(cache.resident_count(), slots);
            assert_eq!(cache.slot_bytes_total(), slots * 48);
            assert_eq!(ledger.budget.expert_cache_bytes, slots * 48);
            assert_eq!(ledger.budget.expert_segment_slack_bytes, 0);
            assert_eq!(ledger.budget.expert_metadata_bytes, 8 * (4 + 8));
            assert_eq!(ledger.pending_peak_bytes, 0);
            assert_mapping(&cache, &gpu);
        }
        for e in 0..8 {
            let addrs = cache.expert_mat_addrs(0, e).unwrap();
            assert_eq!((addrs[1] - addrs[0], addrs[2] - addrs[0]), (16, 32));
            let slot = cache.slot(0, e) as usize;
            let (buf, off) = cache.pools[0].slot_buf_and_off(slot).unwrap();
            let mut data = [0; 48];
            gpu.dtoh(buf, off, &mut data).unwrap();
            assert_eq!(&data[..32], &source.gate_up[e]);
            assert_eq!(&data[32..], &source.down[e]);
        }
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
    fn fit_below_rejects_indirect_cache_without_changes() {
        let path = std::env::temp_dir().join(format!("strata-{}-indirect-fit-below.gguf", std::process::id()));
        crate::testutil::make_qwen3moe_sized(&path, 2, 6);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let gpu = FaultBackend::new();
        let mut cache = build_indirect_cache(&m, &gpu);
        assert_eq!(cache.resident_count(), 12);
        assert!(cache.segment_count() > 1);

        let addresses = |cache: &ExpertCache| {
            (0..cache.layers_len()).flat_map(|il| {
                (0..cache.n_expert).map(move |e| cache.expert_mat_addrs(il, e))
            }).collect::<Vec<_>>()
        };
        let before_addresses = addresses(&cache);
        let before_bytes = cache.slot_bytes_total();
        let before_resident = cache.resident_count();
        // Capture device weights and metadata, along with each allocation's address and size.
        let (before_allocations, before_calls) = {
            let state = gpu.state.lock().unwrap();
            (state.allocations.clone(), (state.alloc_calls, state.htod_calls, state.dtod_calls))
        };

        let err = cache.fit_below(&m, &gpu, 0).unwrap_err();
        assert_eq!(err.to_string(), "fit_below does not support indirect expert addressing");
        assert_eq!(addresses(&cache), before_addresses);
        assert_eq!(cache.slot_bytes_total(), before_bytes);
        assert_eq!(cache.resident_count(), before_resident);
        {
            let state = gpu.state.lock().unwrap();
            assert!(state.allocations == before_allocations, "device allocations or contents changed");
            assert_eq!((state.alloc_calls, state.htod_calls, state.dtod_calls), before_calls);
        }
        std::fs::remove_file(&path).unwrap();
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
        {
            let mut st = gpu.state.lock().unwrap();
            st.captured_graph = true;
            st.fail_graph_clear = true;
        }
        assert!(cache.retire_unreferenced_segments(&gpu).is_err());
        assert_eq!(cache.segment_count(), segs_before, "graph invalidation failed before freeing");
        gpu.state.lock().unwrap().fail_graph_clear = false;
        let retired = cache.retire_unreferenced_segments(&gpu).unwrap();
        assert_eq!(retired, 6 * stride);
        assert_eq!(cache.segment_count(), segs_before - 1);
        assert!(!gpu.state.lock().unwrap().captured_graph);

        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_dtod_on = Some(st.dtod_calls + 1);
            st.fail_sync_freed_on = Some(st.sync_freed_calls + 2);
        }
        let err = cache.relocate_slot_to_new_segment(&gpu, 0, 1).unwrap_err();
        assert!(format!("{err:#}").contains("draining a failed expert copy"));
        assert!(cache.is_poisoned());
        assert_eq!(cache.segment_count(), segs_before, "quarantine retains the possible DMA destination");
        assert!(cache.retire_unreferenced_segments(&gpu).is_err());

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

        // 4. A partial resize must have discarded graphs before mutating addresses.
        let clears_before = gpu.state.lock().unwrap().graph_clears;
        {
            let mut st = gpu.state.lock().unwrap();
            // 1st expert admission takes 5 htod calls (3 matrices + 2 metadata); fail during the 2nd expert.
            st.fail_htod_on = vec![st.htod_calls + 8];
        }
        let _ = cache.resize(&m, &gpu, 8 * stride);
        assert!(gpu.state.lock().unwrap().graph_clears > clears_before, "graph_clear must fire before cache mutation");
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
    fn synthetic_moe_indirect_parity_and_relocation() {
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
                .args(["--ignored", "--exact", "expert_cache::indirect::tests::synthetic_moe_segmented_child", "--nocapture"])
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
    #[ignore = "run by synthetic_moe_indirect_parity_and_relocation with an isolated environment"]
    fn synthetic_moe_segmented_child() {
        let Some(dir) = std::env::var_os("STRATA_TEST_SEGMENTED_DIR").map(PathBuf::from) else { return };
        let backend = std::env::var("STRATA_TEST_BACKENDS").unwrap_or_else(|_| "vulkan".into());
        let gpu: anyhow::Result<Box<dyn Backend>> = match backend.as_str() {
            "cuda" => crate::cuda::Gpu::new(0).map(|g| Box::new(g) as Box<dyn Backend>),
            "hip" => crate::hip::Gpu::new(0).map(|g| Box::new(g) as Box<dyn Backend>),
            "vulkan" => crate::vulkan::Vk::new(0).map(|g| Box::new(g) as Box<dyn Backend>),
            _ => panic!("synthetic segmented test requires one backend: cuda, hip, or vulkan"),
        };
        let indirect = ExpertAddressing::from_env() == ExpertAddressing::Indirect;
        let gpu = match gpu {
            Ok(gpu) if gpu.moe_indirect_supported() => gpu,
            Ok(gpu) if !indirect && backend != "hip" => {
                eprintln!("SKIP: {} lacks indirect MoE addressing", gpu.device());
                std::fs::write(dir.join("skipped"), []).unwrap();
                return;
            }
            Err(err) if !indirect && matches!(err.to_string().as_str(), "Vulkan init" | "CUDA init") => {
                eprintln!("SKIP: {err:#}");
                std::fs::write(dir.join("skipped"), []).unwrap();
                return;
            }
            Ok(_) => panic!("{backend} does not support indirect MoE addressing"),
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

        let report_residency = |stage, cache: &ExpertCache| {
            eprintln!("{backend} {stage}: resident={}/{} allocated_weight_bytes={} address_table_bytes={}",
                      cache.resident_count(), cache.total_experts(), cache.slot_bytes_total(), cache.address_table_bytes());
        };
        report_residency(if indirect { "indirect initial" } else { "contiguous initial" }, gm.cache.as_ref().unwrap());

        let logits = |gm: &mut crate::gpu_model::GpuModel<'_>| {
            gm.reset().unwrap();
            let prefill = gm.prefill(&[1, 2, 3]).unwrap();
            let decode = gm.step(crate::ops::argmax(&prefill) as u32).unwrap();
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
                let expected_token = crate::ops::argmax(expected);
                let actual_token = crate::ops::argmax(got);
                assert_eq!(actual_token, expected_token, "{stage} greedy token");
                eprintln!("{backend} {stage}: contiguous greedy={expected_token} indirect greedy={actual_token}");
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
            report_residency("indirect after shrink", cache);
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
            report_residency("indirect after grow", cache);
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
        let before_staging = logits(&mut gm);
        check_staging_reclamation(&mut gm, &m, stride);
        assert_eq!(logits(&mut gm), before_staging, "prefill and decode logits after staging release");
        eprintln!("{backend}: staging reservation, full-residency refusal, shrink and restoration preserved all logits");
        std::fs::write(dir.join("verified"), []).unwrap();
    }

    /// Bound the planning ledger to one spare slot without using up the test card's real VRAM.
    fn check_staging_reclamation(gm: &mut crate::gpu_model::GpuModel<'_>, source: &dyn ExpertSource, stride: usize) {
        use crate::gpu_arena::{BudgetCategory, ReclamationTarget};

        let mut ledger = gm.ledger_snapshots().remove(0);
        let reserve = ledger.budget.reserve_bytes;
        let original_allocated = ledger.allocated_bytes();
        ledger.free_at_open = original_allocated + reserve + stride;
        let gpu = gm.gpu.as_ref();
        let cache = gm.cache.as_mut().unwrap();
        let (full_bytes, full_slots) = cache.full();
        let metadata = cache.budget_reservation(0).unwrap().metadata_bytes;
        assert!(cache.fully_resident());
        assert_eq!(cache.slot_bytes_total(), full_bytes);
        assert_eq!(metadata, full_slots * (size_of::<i32>() + size_of::<u64>()));
        assert_eq!(ledger.budget.expert_metadata_bytes, metadata);

        let stage_bytes = 5 * stride;
        ledger.reconcile(gpu.mem_info().unwrap().0);
        let shortfall = ledger.check_replacement_peak(stage_bytes, false).unwrap_err();
        assert_eq!(shortfall, stage_bytes - stride);
        assert_eq!(ledger.budget.staging_bytes, 0);
        assert_eq!(ledger.pending_peak_bytes, 0);

        // A caller that cannot recover CPU misses may require full residency even on a shared backend.
        let before = ledger.clone();
        let telemetry = cache.last_resize_telemetry();
        let transfers = (cache.weight_htod_bytes, cache.metadata_htod_bytes, cache.dtod_bytes);
        let err = cache.reclaim(source, gpu, ReclamationTarget::BytesWithFullResidency(shortfall), &mut ledger).unwrap_err();
        assert!(err.to_string().contains("fully resident expert cache"));
        assert_eq!(ledger, before);
        assert_eq!(cache.last_resize_telemetry(), telemetry);
        assert_eq!((cache.weight_htod_bytes, cache.metadata_htod_bytes, cache.dtod_bytes), transfers);
        assert_eq!(cache.resident_count(), full_slots);
        assert_eq!(cache.slot_bytes_total(), full_bytes);

        let (remaining, changed) = cache.reclaim(source, gpu, ReclamationTarget::Bytes(shortfall), &mut ledger).unwrap();
        assert!(changed);
        assert!(cache.resident_count() < full_slots);
        assert_eq!(remaining as usize, cache.slot_bytes_total());
        assert!(full_bytes - remaining as usize >= shortfall);
        assert_eq!(ledger.budget.expert_cache_bytes + ledger.budget.expert_segment_slack_bytes, remaining as usize);
        assert_eq!(ledger.budget.expert_metadata_bytes, metadata);
        assert_eq!(ledger.allocated_bytes(), original_allocated - (full_bytes - remaining as usize));

        ledger.reconcile(gpu.mem_info().unwrap().0);
        ledger.check_replacement_peak(stage_bytes, false).unwrap();
        assert_eq!(ledger.pending_peak_bytes, stage_bytes);
        let stage = gpu.alloc(stage_bytes);
        ledger.clear_pending_peak();
        let stage = stage.unwrap();
        ledger.set_category(BudgetCategory::Staging, stage.len());
        assert!(ledger.budget.check_invariants());
        assert!(ledger.budget.available_bytes - ledger.allocated_bytes() >= reserve);

        // The staging owner drains queued consumers before freeing its buffer.
        gpu.copy_join().unwrap();
        gpu.sync_freed().unwrap();
        drop(stage);
        gpu.sync_freed().unwrap();
        ledger.set_category(BudgetCategory::Staging, 0);
        let (budget, clamped) = ledger.plan_expert_budget(
            gpu.mem_info().unwrap().0, 0, metadata, 0, cache.storage_strategy(), Some(full_bytes),
        );
        assert!(!clamped);
        assert_eq!(budget, full_bytes);
        assert!(cache.resize_accounted(source, gpu, budget, &mut ledger).unwrap());

        assert!(cache.fully_resident());
        assert_eq!(cache.resident_count(), full_slots);
        assert_eq!(cache.slot_bytes_total(), full_bytes);
        assert_eq!(cache.budget_reservation(0).unwrap().metadata_bytes, metadata);
        assert_eq!(ledger.budget.expert_metadata_bytes, metadata);
        assert_eq!(ledger.budget.staging_bytes, 0);
        assert_eq!(ledger.pending_peak_bytes, 0);
        assert_eq!(ledger.allocated_bytes(), original_allocated);
        assert!(ledger.budget.check_invariants());
        assert_eq!(cache.reclaim(source, gpu, ReclamationTarget::BytesWithFullResidency(0), &mut ledger).unwrap(), (full_bytes as u64, false));
        assert!(!cache.resize_accounted(source, gpu, full_bytes + stride, &mut ledger).unwrap());
        assert_eq!(cache.slot_bytes_total(), full_bytes);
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

    #[test]
    fn expert_segment_reservation_transfers_atomically_and_quarantines_on_unconfirmed_failure() {
        use crate::gpu_arena::{DeviceLedger, ReservationError, ReservationState, StorageStrategy};

        let path = std::env::temp_dir().join(format!("strata-{}-expert-res-tx.gguf", std::process::id()));
        crate::testutil::make_qwen3moe_sized(&path, 2, 6);
        let g = crate::gguf::Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let gpu = FaultBackend::new();
        let mut cache = build_indirect_cache(&m, &gpu);
        let stride = cache.pools[0].slot_bytes;
        let initial_bytes = cache.slot_bytes_total();

        let total = 2usize << 30;
        let mut ledger = DeviceLedger::new(total, total, 256 << 20, false, StorageStrategy::Segmented);
        cache.commit_budget(&mut ledger).unwrap();
        assert_eq!(ledger.budget.expert_cache_bytes, initial_bytes);
        assert_eq!(ledger.budget.kv_cache_bytes, 0);

        // 1. Multiple segment allocations transfer atomically into `expert_segment_slack_bytes`
        //    (vacant slots) while `expert_cache_bytes` tracks occupied slots: zero undercount or double counting.
        let len1 = cache.alloc_and_push_segment(&gpu, 0, 2, 2 * stride, Some(&mut ledger)).unwrap();
        assert_eq!(len1, 2 * stride);
        assert_eq!(ledger.budget.expert_cache_bytes, initial_bytes);
        assert_eq!(ledger.budget.expert_segment_slack_bytes, 2 * stride);
        assert_eq!(ledger.budget.expert_cache_bytes + ledger.budget.expert_segment_slack_bytes, initial_bytes + 2 * stride);
        assert_eq!(ledger.budget.kv_cache_bytes, 0);
        assert_eq!(ledger.active_reservation, None);
        assert_eq!(ledger.pending_peak_bytes, 0);

        let len2 = cache.alloc_and_push_segment(&gpu, 0, 1, stride, Some(&mut ledger)).unwrap();
        assert_eq!(len2, stride);
        assert_eq!(ledger.budget.expert_cache_bytes, initial_bytes);
        assert_eq!(ledger.budget.expert_segment_slack_bytes, 3 * stride);
        assert_eq!(ledger.budget.expert_cache_bytes + ledger.budget.expert_segment_slack_bytes, initial_bytes + 3 * stride);
        assert_eq!(ledger.budget.kv_cache_bytes, 0);
        assert_eq!(ledger.active_reservation, None);
        assert_eq!(ledger.pending_peak_bytes, 0);
        assert_eq!(ledger.expert_restored_bytes, 0);

        // 2. Partial allocation failure with confirmed sync_freed() aborts cleanly (not poisoned, retryable).
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_alloc_on = Some(st.alloc_calls + 1);
        }
        assert!(cache.alloc_and_push_segment(&gpu, 0, 2, 2 * stride, Some(&mut ledger)).is_err());
        assert!(!cache.is_poisoned());
        assert_eq!(ledger.active_reservation, None);
        assert_eq!(ledger.retained_bytes(), 0);
        assert_eq!(ledger.pending_peak_bytes, 0);
        assert_eq!(ledger.budget.expert_cache_bytes + ledger.budget.expert_segment_slack_bytes, initial_bytes + 3 * stride);

        // Clean retry succeeds immediately.
        let len3 = cache.alloc_and_push_segment(&gpu, 0, 1, stride, Some(&mut ledger)).unwrap();
        assert_eq!(len3, stride);
        assert_eq!(ledger.budget.expert_cache_bytes, initial_bytes);
        assert_eq!(ledger.budget.expert_segment_slack_bytes, 4 * stride);
        assert_eq!(ledger.budget.expert_cache_bytes + ledger.budget.expert_segment_slack_bytes, initial_bytes + 4 * stride);
        assert_eq!(ledger.active_reservation, None);

        // 3. Allocation failure with FAILED sync_freed() retains accounting and quarantines the cache.
        {
            let mut st = gpu.state.lock().unwrap();
            st.fail_alloc_on = Some(st.alloc_calls + 1);
            st.fail_sync_freed_on = Some(st.sync_freed_calls + 1);
        }
        let err = cache.alloc_and_push_segment(&gpu, 0, 2, 2 * stride, Some(&mut ledger)).unwrap_err();
        assert!(err.to_string().contains("quarantined"));
        assert!(cache.is_poisoned());
        assert_eq!(ledger.retained_bytes(), 2 * stride);
        assert_eq!(ledger.pending_peak_bytes, 2 * stride);
        assert_eq!(ledger.budget.kv_cache_bytes, 0);
        assert!(matches!(
            ledger.active_reservation,
            Some(r) if r.state == ReservationState::Retained && r.allocated_bytes == 2 * stride
        ));
        // Conflicting reservation is rejected while Retained.
        assert!(matches!(
            ledger.begin_reservation(crate::gpu_arena::BudgetCategory::ExpertCache, stride, false),
            Err(ReservationError::ActiveReservation(r)) if r.state == ReservationState::Retained
        ));
        // Unsafe inference/retry blocked by quarantine.
        assert!(cache.ensure_available().unwrap_err().to_string().contains("quarantined"));
        assert!(cache.resize(&m, &gpu, initial_bytes).unwrap_err().to_string().contains("quarantined"));
        std::fs::remove_file(path).unwrap();
    }
}
