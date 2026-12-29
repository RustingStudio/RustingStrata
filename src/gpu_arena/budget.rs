//! Per-device VRAM budget, reserve sizing, and expert cache reservation contracts.

use super::StorageStrategy;

/// Minimum device-dependent reserve on constrained GPUs (64 MiB).
pub const MIN_DEVICE_RESERVE: usize = 64 << 20;
/// Empirically measured reserve floor on large discrete GPUs (RX 9070 XT kept 673 MiB unresident).
pub const DISCRETE_RESERVE_FLOOR: usize = 650 << 20;
/// VRAM threshold from which the full [`DISCRETE_RESERVE_FLOOR`] applies automatically (12 GiB).
pub const LARGE_GPU_THRESHOLD: usize = 12 << 30;
/// Upper bound of the dynamic tier headroom reserve on large discrete GPUs (2.5 GiB, legacy `5 << 29`).
pub const MAX_TIER_HEADROOM: usize = 5 << 29;
/// Minimum tier headroom reserve when VRAM size is known and constrained (128 MiB).
pub const MIN_TIER_HEADROOM: usize = 128 << 20;

/// Compute a device-dependent VRAM reserve instead of reserving a fixed large amount on small GPUs.
///
/// - An explicit user `--vram-margin` always wins as a floor.
/// - On unknown (`total_vram == 0`) or large discrete GPUs (`>= 12 GiB`), keeps [`DISCRETE_RESERVE_FLOOR`]
///   (650 MiB, preserving measured RX 9070 XT behavior).
/// - On smaller GPUs (e.g. 2–4 GiB GTX 1050, 8 GiB laptop cards, shared Iris Xe), scales to
///   `total_vram / 16`, clamped to `[64 MiB, 650 MiB]`.
pub fn device_reserve_bytes(total_vram: usize, explicit_margin: usize) -> usize {
    let base = if total_vram == 0 || total_vram >= LARGE_GPU_THRESHOLD {
        DISCRETE_RESERVE_FLOOR
    } else {
        (total_vram / 16).clamp(MIN_DEVICE_RESERVE, DISCRETE_RESERVE_FLOOR)
    };
    base.max(explicit_margin)
}

/// Compute the headroom left outside a sparse expert tier when opening it (`Dev::tier_open`).
///
/// Replaces the fixed `5 << 29` (2.5 GiB) reservation with a device-dependent reserve:
/// - Large discrete GPUs (`>= 12 GiB`) keep up to 2.5 GiB (`total_vram / 6` clamped at 2.5 GiB).
/// - Smaller GPUs scale to `total_vram / 8`, clamped to `[128 MiB, 1024 MiB]`.
/// - Always keeps at least `reserve`.
pub fn tier_headroom_bytes(total_vram: usize, reserve: usize) -> usize {
    let scaled = if total_vram == 0 {
        MAX_TIER_HEADROOM
    } else if total_vram >= LARGE_GPU_THRESHOLD {
        (total_vram / 6).clamp(DISCRETE_RESERVE_FLOOR, MAX_TIER_HEADROOM)
    } else {
        (total_vram / 8).clamp(MIN_TIER_HEADROOM, 1024 << 20)
    };
    scaled.max(reserve)
}

/// Compute the bytes this process may still take on a device from its baseline free/used readings.
/// Extracted from `deepseek::mat::Dev::room_from_usage`.
#[inline]
pub fn room_from_usage(free0: usize, opened_used: usize, used_now: usize, reserve: usize) -> usize {
    free0.saturating_sub(used_now.saturating_sub(opened_used).saturating_add(reserve))
}

/// Platform-specific WDDM slack reserved on Windows or when `STRATA_WDDM_SLACK_MB` is set.
pub fn wddm_slack_bytes() -> usize {
    std::env::var("STRATA_WDDM_SLACK_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(if cfg!(target_os = "windows") { 64 } else { 0 })
        << 20
}

/// Shared memory-budget reservation describing routed-expert cache requirements without coupling
/// dense placement (`DenseStream`) to internal `ExpertCache` pool or segment structures.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertBudgetReservation {
    /// Minimum bytes that must stay protected even under extreme VRAM pressure.
    pub min_protected_bytes: usize,
    /// Target routed-expert bytes to keep protected from dense promotion/streaming expansion.
    pub target_bytes: usize,
    /// Device metadata bytes required by expert lookup/addressing tables (`table_dev` + `slot_addrs_dev`).
    pub metadata_bytes: usize,
    /// Segment rounding/alignment slack beyond live expert weight bytes (0 for contiguous/mapped).
    pub segment_slack_bytes: usize,
    /// Granularity of one expert slot in bytes (used to estimate slots gained when VRAM is freed).
    pub slot_granularity_bytes: usize,
    /// Storage strategy used by the expert cache.
    pub strategy: StorageStrategy,
}

impl ExpertBudgetReservation {
    pub fn contiguous(min_protected_bytes: usize, target_bytes: usize, slot_granularity_bytes: usize) -> Self {
        Self {
            min_protected_bytes,
            target_bytes,
            metadata_bytes: 0,
            segment_slack_bytes: 0,
            slot_granularity_bytes,
            strategy: StorageStrategy::Contiguous,
        }
    }

    pub fn segmented(
        min_protected_bytes: usize,
        target_bytes: usize,
        segment_slack_bytes: usize,
        metadata_bytes: usize,
        slot_granularity_bytes: usize,
    ) -> anyhow::Result<Self> {
        let _ = segment_slack_bytes
            .checked_add(metadata_bytes)
            .ok_or_else(|| anyhow::anyhow!("segmented expert cache overhead overflow"))?;
        Ok(Self {
            min_protected_bytes,
            target_bytes,
            metadata_bytes,
            segment_slack_bytes,
            slot_granularity_bytes,
            strategy: StorageStrategy::Segmented,
        })
    }

    pub fn mapped() -> Self {
        Self {
            min_protected_bytes: 0,
            target_bytes: 0,
            metadata_bytes: 0,
            segment_slack_bytes: 0,
            slot_granularity_bytes: 0,
            strategy: StorageStrategy::Mapped,
        }
    }

    pub fn with_metadata_bytes(mut self, metadata_bytes: usize) -> anyhow::Result<Self> {
        self.metadata_bytes = self
            .metadata_bytes
            .checked_add(metadata_bytes)
            .ok_or_else(|| anyhow::anyhow!("expert metadata bytes overflow"))?;
        let _ = self.addressing_overhead_bytes()?;
        Ok(self)
    }

    pub fn addressing_overhead_bytes(&self) -> anyhow::Result<usize> {
        self.metadata_bytes
            .checked_add(self.segment_slack_bytes)
            .ok_or_else(|| anyhow::anyhow!("expert addressing overhead overflow"))
    }

    pub fn effective_protected_bytes(&self) -> anyhow::Result<usize> {
        self.min_protected_bytes
            .max(self.target_bytes)
            .checked_add(self.addressing_overhead_bytes()?)
            .ok_or_else(|| anyhow::anyhow!("protected expert cache budget overflow"))
    }
}

/// Separate per-device VRAM budget components passed to [`DeviceBudget`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceBudgetParts {
    pub available_bytes: usize,
    pub resident_dense_bytes: usize,
    pub staging_bytes: usize,
    pub kv_cache_bytes: usize,
    pub saved_state_bytes: usize,
    pub prefill_scratch_bytes: usize,
    pub after_pools_bytes: usize,
    pub expert_cache_bytes: usize,
    pub expert_metadata_bytes: usize,
    pub expert_segment_slack_bytes: usize,
    pub reserve_bytes: usize,
    pub strategy: StorageStrategy,
}

/// Unified per-device VRAM budget accounting shared across dense weights, async staging buffers,
/// KV cache, saved recurrent state, prefill/Q8 scratch, after-pool runtime buffers, routed experts,
/// expert metadata, segment slack, and explicit VRAM margin/reserve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceBudget {
    pub available_bytes: usize,
    pub resident_dense_bytes: usize,
    pub staging_bytes: usize,
    pub kv_cache_bytes: usize,
    pub saved_state_bytes: usize,
    pub prefill_scratch_bytes: usize,
    pub after_pools_bytes: usize,
    pub expert_cache_bytes: usize,
    pub expert_metadata_bytes: usize,
    pub expert_segment_slack_bytes: usize,
    pub reserve_bytes: usize,
    pub uncommitted_bytes: usize,
    pub strategy: StorageStrategy,
}

impl DeviceBudget {
    pub fn build(parts: DeviceBudgetParts) -> anyhow::Result<Self> {
        let committed = parts
            .resident_dense_bytes
            .checked_add(parts.staging_bytes)
            .and_then(|v| v.checked_add(parts.kv_cache_bytes))
            .and_then(|v| v.checked_add(parts.saved_state_bytes))
            .and_then(|v| v.checked_add(parts.prefill_scratch_bytes))
            .and_then(|v| v.checked_add(parts.after_pools_bytes))
            .and_then(|v| v.checked_add(parts.expert_cache_bytes))
            .and_then(|v| v.checked_add(parts.expert_metadata_bytes))
            .and_then(|v| v.checked_add(parts.expert_segment_slack_bytes))
            .and_then(|v| v.checked_add(parts.reserve_bytes))
            .ok_or_else(|| anyhow::anyhow!("device budget sum overflow"))?;
        anyhow::ensure!(
            committed <= parts.available_bytes,
            "device budget exceeded: {} MiB committed > {} MiB available (dense={} MiB, staging={} MiB, kv={} MiB, saved={} MiB, scratch={} MiB, runtime={} MiB, experts={} MiB, meta={} MiB, slack={} MiB, reserve={} MiB)",
            committed >> 20,
            parts.available_bytes >> 20,
            parts.resident_dense_bytes >> 20,
            parts.staging_bytes >> 20,
            parts.kv_cache_bytes >> 20,
            parts.saved_state_bytes >> 20,
            parts.prefill_scratch_bytes >> 20,
            parts.after_pools_bytes >> 20,
            parts.expert_cache_bytes >> 20,
            parts.expert_metadata_bytes >> 20,
            parts.expert_segment_slack_bytes >> 20,
            parts.reserve_bytes >> 20,
        );
        Ok(Self {
            available_bytes: parts.available_bytes,
            resident_dense_bytes: parts.resident_dense_bytes,
            staging_bytes: parts.staging_bytes,
            kv_cache_bytes: parts.kv_cache_bytes,
            saved_state_bytes: parts.saved_state_bytes,
            prefill_scratch_bytes: parts.prefill_scratch_bytes,
            after_pools_bytes: parts.after_pools_bytes,
            expert_cache_bytes: parts.expert_cache_bytes,
            expert_metadata_bytes: parts.expert_metadata_bytes,
            expert_segment_slack_bytes: parts.expert_segment_slack_bytes,
            reserve_bytes: parts.reserve_bytes,
            uncommitted_bytes: parts.available_bytes - committed,
            strategy: parts.strategy,
        })
    }

    /// Authoritative post-load expert pool sizing: charges every non-expert category (resident weights,
    /// staging, KV, saved state, prefill/Q8 scratch, after-pool runtime buffers, expert metadata,
    /// segment slack, and explicit reserve) before granting remaining headroom to expert slots.
    /// An explicit override (such as `STRATA_EXPERT_MB`) is clamped to the remaining headroom so it
    /// can never bypass the budget or erode the explicit VRAM margin.
    pub fn plan_expert_budget(parts: DeviceBudgetParts, requested_override: Option<usize>) -> (Self, bool) {
        let non_expert = parts
            .resident_dense_bytes
            .saturating_add(parts.staging_bytes)
            .saturating_add(parts.kv_cache_bytes)
            .saturating_add(parts.saved_state_bytes)
            .saturating_add(parts.prefill_scratch_bytes)
            .saturating_add(parts.after_pools_bytes)
            .saturating_add(parts.expert_metadata_bytes)
            .saturating_add(parts.expert_segment_slack_bytes)
            .saturating_add(parts.reserve_bytes);
        let headroom = parts.available_bytes.saturating_sub(non_expert);
        let (expert_cache_bytes, clamped) = match requested_override {
            Some(req) => (req.min(headroom), req > headroom),
            None => (headroom, false),
        };
        let committed = non_expert.saturating_add(expert_cache_bytes);
        let budget = Self {
            available_bytes: parts.available_bytes,
            resident_dense_bytes: parts.resident_dense_bytes,
            staging_bytes: parts.staging_bytes,
            kv_cache_bytes: parts.kv_cache_bytes,
            saved_state_bytes: parts.saved_state_bytes,
            prefill_scratch_bytes: parts.prefill_scratch_bytes,
            after_pools_bytes: parts.after_pools_bytes,
            expert_cache_bytes,
            expert_metadata_bytes: parts.expert_metadata_bytes,
            expert_segment_slack_bytes: parts.expert_segment_slack_bytes,
            reserve_bytes: parts.reserve_bytes,
            uncommitted_bytes: parts.available_bytes.saturating_sub(committed),
            strategy: parts.strategy,
        };
        (budget, clamped)
    }

    /// Authoritative reclamation size for dynamic KV growth (`GpuModel::kv_resize`): ensures the
    /// replacement KV buffers fit alongside the configured VRAM reserve and allocation slack.
    pub fn reclaim_for_growth(need_bytes: usize, free_bytes: usize, reserve_bytes: usize, slack_bytes: usize) -> usize {
        need_bytes
            .saturating_add(reserve_bytes)
            .saturating_sub(free_bytes)
            .saturating_add(slack_bytes)
    }

    /// Authoritative expert slot target for runtime reclamation (`GpuModel::vram_reserve`):
    /// accounts for live expert slots, expert metadata, segment slack, and explicit VRAM reserve.
    pub fn target_expert_bytes(
        current_expert_bytes: usize,
        expert_metadata_bytes: usize,
        expert_segment_slack_bytes: usize,
        free_bytes: usize,
        reserve_bytes: usize,
    ) -> usize {
        current_expert_bytes
            .saturating_add(free_bytes)
            .saturating_sub(reserve_bytes)
            .saturating_sub(expert_metadata_bytes)
            .saturating_sub(expert_segment_slack_bytes)
    }

    pub fn committed_bytes(&self) -> usize {
        self.available_bytes.saturating_sub(self.uncommitted_bytes)
    }

    pub fn check_invariants(&self) -> bool {
        self.resident_dense_bytes
            .checked_add(self.staging_bytes)
            .and_then(|v| v.checked_add(self.kv_cache_bytes))
            .and_then(|v| v.checked_add(self.saved_state_bytes))
            .and_then(|v| v.checked_add(self.prefill_scratch_bytes))
            .and_then(|v| v.checked_add(self.after_pools_bytes))
            .and_then(|v| v.checked_add(self.expert_cache_bytes))
            .and_then(|v| v.checked_add(self.expert_metadata_bytes))
            .and_then(|v| v.checked_add(self.expert_segment_slack_bytes))
            .and_then(|v| v.checked_add(self.reserve_bytes))
            .and_then(|v| v.checked_add(self.uncommitted_bytes))
            == Some(self.available_bytes)
    }
}

/// Authoritative consumer category tracked by [`DeviceLedger`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetCategory {
    ResidentDense,
    Staging,
    KvCache,
    SavedState,
    PrefillScratch,
    AfterPools,
    ExpertCache,
}

/// Lifecycle state of a single outstanding GPU allocation reservation on [`DeviceLedger`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservationState {
    /// Approved peak headroom reserved; no replacement buffers recorded yet.
    Reserved,
    /// One or more replacement buffers are allocated and live under this reservation.
    Allocated,
    /// The operation failed while allocated buffers could not yet be safely freed (e.g. failed sync).
    /// Buffers remain owned by the caller and accounted for here until [`DeviceLedger::release_retained`].
    Retained,
}

/// Active transactional GPU allocation reservation tracked by [`DeviceLedger`].
///
/// Explicitly separates reserved headroom, bytes successfully allocated under the reservation,
/// and retained allocations after a failure until safe release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AllocationReservation {
    pub category: BudgetCategory,
    pub reserved_bytes: usize,
    pub allocated_bytes: usize,
    pub allow_half_margin: bool,
    pub state: ReservationState,
}

/// Error returned when a transactional reservation cannot be acquired or advanced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReservationError {
    /// Another reservation is still active or retains unreleased buffers after a failure.
    ActiveReservation(AllocationReservation),
    /// No active reservation exists (or it is already in `Retained` state).
    NoActiveReservation,
    /// Available headroom (respecting strict or half margin) is short by `shortfall` bytes.
    InsufficientHeadroom { shortfall: usize },
}

/// Live, per-device VRAM and host-memory budget ledger owned by `GpuModel` (one per GPU part).
///
/// Tracks:
/// - **Physical device allocations** per consumer category (never double-counted on `reconcile`).
/// - **Unified Memory Architecture (UMA)** mode (`uma = true` on iGPUs), keeping host-backed
///   allocations and device-visible allocations reconciled against one shared pool.
/// - **Sparse virtual ranges** (`sparse_reserved_bytes` / `sparse_bound_bytes`) separately from
///   contiguous physical allocations.
/// - **Host RAM** (`host_pinned_bytes` / `host_mapped_bytes`) separately from discrete VRAM.
/// - **Pending peak bytes** for replacement allocations (e.g. old + new KV buffers during `kv_resize`).
/// - **External pressure** measured via `reconcile(free_now)` without double-counting our own allocations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceLedger {
    pub budget: DeviceBudget,
    pub total_vram_bytes: usize,
    pub free_at_open: usize,
    pub external_pressure_bytes: usize,
    pub pending_peak_bytes: usize,
    pub active_reservation: Option<AllocationReservation>,
    pub sparse_reserved_bytes: usize,
    pub sparse_bound_bytes: usize,
    pub host_pinned_bytes: usize,
    pub host_mapped_bytes: usize,
    pub expert_evicted_bytes: u64,
    pub expert_restored_bytes: u64,
    pub uma: bool,
}

impl DeviceLedger {
    pub fn new(
        total_vram_bytes: usize,
        free_now: usize,
        reserve_bytes: usize,
        uma: bool,
        strategy: StorageStrategy,
    ) -> Self {
        let initial_available = free_now;
        let budget = DeviceBudget {
            available_bytes: initial_available,
            resident_dense_bytes: 0,
            staging_bytes: 0,
            kv_cache_bytes: 0,
            saved_state_bytes: 0,
            prefill_scratch_bytes: 0,
            after_pools_bytes: 0,
            expert_cache_bytes: 0,
            expert_metadata_bytes: 0,
            expert_segment_slack_bytes: 0,
            reserve_bytes,
            uncommitted_bytes: initial_available.saturating_sub(reserve_bytes),
            strategy,
        };
        Self {
            budget,
            total_vram_bytes,
            free_at_open: free_now,
            external_pressure_bytes: 0,
            pending_peak_bytes: 0,
            active_reservation: None,
            sparse_reserved_bytes: 0,
            sparse_bound_bytes: 0,
            host_pinned_bytes: 0,
            host_mapped_bytes: 0,
            expert_evicted_bytes: 0,
            expert_restored_bytes: 0,
            uma,
        }
    }

    /// Bytes committed to device allocations (excluding reserve and uncommitted headroom).
    pub fn allocated_bytes(&self) -> usize {
        self.budget
            .resident_dense_bytes
            .saturating_add(self.budget.staging_bytes)
            .saturating_add(self.budget.kv_cache_bytes)
            .saturating_add(self.budget.saved_state_bytes)
            .saturating_add(self.budget.prefill_scratch_bytes)
            .saturating_add(self.budget.after_pools_bytes)
            .saturating_add(self.budget.expert_cache_bytes)
            .saturating_add(self.budget.expert_metadata_bytes)
            .saturating_add(self.budget.expert_segment_slack_bytes)
    }

    fn recompute_uncommitted(&mut self) {
        let live_res = self.active_reservation.map_or(0, |r| r.allocated_bytes);
        let committed = self
            .allocated_bytes()
            .saturating_add(live_res)
            .saturating_add(self.budget.reserve_bytes);
        self.budget.uncommitted_bytes = self.budget.available_bytes.saturating_sub(committed);
    }

    /// Update a consumer category's live committed byte count after a successful allocation or release.
    pub fn set_category(&mut self, cat: BudgetCategory, bytes: usize) {
        match cat {
            BudgetCategory::ResidentDense => self.budget.resident_dense_bytes = bytes,
            BudgetCategory::Staging => self.budget.staging_bytes = bytes,
            BudgetCategory::KvCache => self.budget.kv_cache_bytes = bytes,
            BudgetCategory::SavedState => self.budget.saved_state_bytes = bytes,
            BudgetCategory::PrefillScratch => self.budget.prefill_scratch_bytes = bytes,
            BudgetCategory::AfterPools => self.budget.after_pools_bytes = bytes,
            BudgetCategory::ExpertCache => self.budget.expert_cache_bytes = bytes,
        }
        self.recompute_uncommitted();
    }

    /// Commit live expert pool bytes, lookup/addressing metadata, and segment slack after a successful
    /// load, resize, shrink, or grow operation.
    pub fn commit_expert_cache(
        &mut self,
        slot_bytes: usize,
        metadata_bytes: usize,
        segment_slack_bytes: usize,
        strategy: StorageStrategy,
    ) {
        let prev = self.budget.expert_cache_bytes;
        if slot_bytes < prev {
            self.expert_evicted_bytes = self.expert_evicted_bytes.saturating_add((prev - slot_bytes) as u64);
        } else if prev > 0 && slot_bytes > prev {
            self.expert_restored_bytes = self.expert_restored_bytes.saturating_add((slot_bytes - prev) as u64);
        }
        self.budget.expert_cache_bytes = slot_bytes;
        self.budget.expert_metadata_bytes = metadata_bytes;
        self.budget.expert_segment_slack_bytes = segment_slack_bytes;
        self.budget.strategy = strategy;
        self.recompute_uncommitted();
    }

    /// Record host RAM pinned or mapped for this device separately from discrete VRAM.
    /// On UMA (`uma = true`), host-mapped/pinned buffers share physical memory with the GPU, so
    /// external pressure reconciliation naturally reflects any OS/driver reduction in `free_now`.
    pub fn record_host_memory(&mut self, pinned_bytes: usize, mapped_bytes: usize) {
        self.host_pinned_bytes = pinned_bytes;
        self.host_mapped_bytes = mapped_bytes;
    }

    /// Update one subsystem's contribution to the host pinned and mapped counters without
    /// overwriting bytes recorded by other subsystems (e.g. host KV alongside dense streaming).
    pub fn update_host_memory(
        &mut self,
        prev_pinned: usize,
        new_pinned: usize,
        prev_mapped: usize,
        new_mapped: usize,
    ) {
        self.host_pinned_bytes = self
            .host_pinned_bytes
            .saturating_sub(prev_pinned)
            .saturating_add(new_pinned);
        self.host_mapped_bytes = self
            .host_mapped_bytes
            .saturating_sub(prev_mapped)
            .saturating_add(new_mapped);
    }

    /// Reconcile the ledger against live backend `free_now` without double-counting our own
    /// committed allocations:
    /// - `expected_free = free_at_open.saturating_sub(allocated_bytes)`
    /// - If `free_now < expected_free`, the difference is external memory pressure (another process,
    ///   driver overhead, or UMA host RAM consumption).
    /// - Discrete cards keep the opening limit. Shared heaps can grow as host pages are reclaimed.
    pub fn reconcile(&mut self, free_now: usize) {
        self.reconcile_pending(free_now, 0);
    }

    fn reconcile_pending(&mut self, free_now: usize, pending: usize) {
        // A pending reservation still shows up in driver free memory until allocated;
        // buffers already allocated under an active or retained reservation no longer do.
        let live_res = self.active_reservation.map_or(0, |r| r.allocated_bytes);
        let allocated = self
            .allocated_bytes()
            .saturating_add(live_res)
            .saturating_sub(pending);
        let expected_free = self.free_at_open.saturating_sub(allocated);
        self.external_pressure_bytes = expected_free.saturating_sub(free_now);
        // On UMA the opening sample may include reclaimable host pages. Count only live
        // allocations beside current free space. Pending buffers still come out of that space.
        self.budget.available_bytes = if self.uma {
            allocated.saturating_add(free_now).min(self.total_vram_bytes)
        } else {
            self.free_at_open.saturating_sub(self.external_pressure_bytes)
        };
        self.recompute_uncommitted();
    }

    /// Plan the expert pool budget from the current ledger state, honoring `reserve_bytes` and clamping
    /// any explicit `requested_override` (`STRATA_EXPERT_MB`) to the available headroom.
    pub fn plan_expert_budget(
        &mut self,
        free_now: usize,
        pending: usize,
        metadata_bytes: usize,
        segment_slack_bytes: usize,
        strategy: StorageStrategy,
        requested_override: Option<usize>,
    ) -> (usize, bool) {
        self.reconcile_pending(free_now, pending);
        let parts = DeviceBudgetParts {
            available_bytes: self.budget.available_bytes,
            resident_dense_bytes: self.budget.resident_dense_bytes,
            staging_bytes: self.budget.staging_bytes,
            kv_cache_bytes: self.budget.kv_cache_bytes,
            saved_state_bytes: self.budget.saved_state_bytes,
            prefill_scratch_bytes: self.budget.prefill_scratch_bytes,
            after_pools_bytes: self.budget.after_pools_bytes,
            expert_cache_bytes: 0,
            expert_metadata_bytes: metadata_bytes,
            expert_segment_slack_bytes: segment_slack_bytes,
            reserve_bytes: self.budget.reserve_bytes,
            strategy,
        };
        let prev_committed = self.budget.expert_cache_bytes;
        let (planned, clamped) = DeviceBudget::plan_expert_budget(parts, requested_override);
        let planned_bytes = planned.expert_cache_bytes;
        self.budget = planned;
        self.budget.expert_cache_bytes = prev_committed;
        self.recompute_uncommitted();
        (planned_bytes, clamped)
    }

    /// Begin a single outstanding transactional replacement reservation against `category`.
    ///
    /// Rejects conflicting reservations explicitly if another reservation is active or retains
    /// unreleased buffers after a failure. Computes exact shortfall (including any existing
    /// deficit below the strict or half-margin floor).
    pub fn begin_reservation(
        &mut self,
        category: BudgetCategory,
        reserved_bytes: usize,
        allow_half_margin: bool,
    ) -> Result<(), ReservationError> {
        if let Some(active) = self.active_reservation {
            return Err(ReservationError::ActiveReservation(active));
        }
        let margin = self.budget.reserve_bytes;
        let floor = if allow_half_margin { margin / 2 } else { margin };
        let available = self.budget.available_bytes;
        let committed = self.allocated_bytes().saturating_add(floor);
        let room = available.saturating_sub(committed);
        let deficit = committed.saturating_sub(available);
        let shortfall = reserved_bytes.saturating_sub(room).saturating_add(deficit);
        if shortfall > 0 {
            return Err(ReservationError::InsufficientHeadroom { shortfall });
        }
        self.active_reservation = Some(AllocationReservation {
            category,
            reserved_bytes,
            allocated_bytes: 0,
            allow_half_margin,
            state: ReservationState::Reserved,
        });
        self.pending_peak_bytes = reserved_bytes;
        Ok(())
    }

    /// Record `bytes` of a successfully allocated buffer under the active reservation.
    pub fn record_reservation_alloc(&mut self, bytes: usize) -> Result<usize, ReservationError> {
        let Some(res) = self.active_reservation.as_mut() else {
            return Err(ReservationError::NoActiveReservation);
        };
        if res.state == ReservationState::Retained {
            return Err(ReservationError::ActiveReservation(*res));
        }
        res.allocated_bytes = res.allocated_bytes.saturating_add(bytes);
        res.state = ReservationState::Allocated;
        let allocated = res.allocated_bytes;
        self.pending_peak_bytes = res.reserved_bytes.max(allocated);
        self.recompute_uncommitted();
        Ok(allocated)
    }

    /// Commit the active reservation, updating its owning `BudgetCategory` to `new_category_bytes`
    /// and clearing the pending peak.
    pub fn commit_reservation(&mut self, new_category_bytes: usize) -> Option<AllocationReservation> {
        let res = self.active_reservation.take()?;
        self.pending_peak_bytes = 0;
        self.set_category(res.category, new_category_bytes);
        Some(res)
    }

    /// Atomically commit an active `ExpertCache` reservation into the expert cache fields,
    /// preserving `expert_evicted_bytes` / `expert_restored_bytes` telemetry with no temporary
    /// undercount or double counting.
    pub fn commit_expert_reservation(
        &mut self,
        slot_bytes: usize,
        metadata_bytes: usize,
        segment_slack_bytes: usize,
        strategy: StorageStrategy,
    ) -> Option<AllocationReservation> {
        let res = self.active_reservation.take()?;
        self.pending_peak_bytes = 0;
        self.commit_expert_cache(slot_bytes, metadata_bytes, segment_slack_bytes, strategy);
        Some(res)
    }

    /// Mark the active reservation's allocated buffers as retained after a failure where
    /// synchronization did not complete safely. Keeps the bytes accounted for and blocks new
    /// conflicting reservations until [`Self::release_retained`] is called.
    pub fn retain_reservation(&mut self) -> Option<AllocationReservation> {
        let res = self.active_reservation.as_mut()?;
        if res.allocated_bytes == 0 {
            let taken = self.active_reservation.take();
            self.pending_peak_bytes = 0;
            return taken;
        }
        res.state = ReservationState::Retained;
        self.pending_peak_bytes = res.allocated_bytes;
        Some(*res)
    }

    /// Release retained buffers ONLY after the caller has synchronized and dropped them.
    pub fn release_retained(&mut self) -> Option<AllocationReservation> {
        let res = self.active_reservation.take()?;
        self.pending_peak_bytes = 0;
        self.recompute_uncommitted();
        Some(res)
    }

    /// Abort an active reservation after the caller has safely synchronized and dropped any
    /// partial allocations. Never discards a `Retained` reservation (use [`Self::release_retained`]).
    pub fn abort_reservation(&mut self) -> Option<AllocationReservation> {
        if matches!(self.active_reservation, Some(r) if r.state == ReservationState::Retained) {
            return None;
        }
        let res = self.active_reservation.take()?;
        self.pending_peak_bytes = 0;
        self.recompute_uncommitted();
        Some(res)
    }

    /// Bytes currently retained after a failed replacement that could not yet be safely freed.
    pub fn retained_bytes(&self) -> usize {
        match self.active_reservation {
            Some(r) if r.state == ReservationState::Retained => r.allocated_bytes,
            _ => 0,
        }
    }

    /// Check whether a replacement allocation peaking at `peak_additional` extra bytes fits
    /// without eroding `reserve_bytes` (or half of `reserve_bytes` when `allow_half_margin` is set).
    /// Returns `Ok(())` and records `pending_peak_bytes`, or `Err(shortfall)` indicating how many
    /// bytes must be reclaimed from elastic consumers (e.g. `ExpertCache`) first.
    pub fn check_replacement_peak(&mut self, peak_additional: usize, allow_half_margin: bool) -> Result<(), usize> {
        match self.begin_reservation(BudgetCategory::KvCache, peak_additional, allow_half_margin) {
            Ok(()) => Ok(()),
            Err(ReservationError::InsufficientHeadroom { shortfall }) => Err(shortfall),
            Err(ReservationError::ActiveReservation(r)) => Err(r.reserved_bytes.max(r.allocated_bytes)),
            Err(ReservationError::NoActiveReservation) => Err(peak_additional),
        }
    }

    /// Clear a non-retained pending peak reservation. Does not discard `Retained` allocations
    /// whose buffers are still live after a failed sync.
    pub fn clear_pending_peak(&mut self) {
        if self.retained_bytes() == 0 {
            self.active_reservation = None;
            self.pending_peak_bytes = 0;
            self.recompute_uncommitted();
        }
    }

    /// Format a compact single-line read-only snapshot for `--verbose` / `detail!` reporting.
    pub fn detail_summary(&self) -> String {
        let retained = self.retained_bytes();
        let retained_s = if retained > 0 {
            format!(", retained={} MiB", retained >> 20)
        } else {
            String::new()
        };
        format!(
            "arena ledger ({}): dense={} MiB, staging={} MiB, kv={} MiB, saved={} MiB, scratch={} MiB, runtime={} MiB, experts={} MiB (meta={} MiB, slack={} MiB, evicted={} MiB, restored={} MiB), reserve={} MiB, ext_pressure={} MiB, remaining={} MiB, host_pinned={} MiB, host_mapped={} MiB{retained_s}",
            if self.uma { "UMA" } else { "discrete" },
            self.budget.resident_dense_bytes >> 20,
            self.budget.staging_bytes >> 20,
            self.budget.kv_cache_bytes >> 20,
            self.budget.saved_state_bytes >> 20,
            self.budget.prefill_scratch_bytes >> 20,
            self.budget.after_pools_bytes >> 20,
            self.budget.expert_cache_bytes >> 20,
            self.budget.expert_metadata_bytes >> 20,
            self.budget.expert_segment_slack_bytes >> 20,
            self.expert_evicted_bytes >> 20,
            self.expert_restored_bytes >> 20,
            self.budget.reserve_bytes >> 20,
            self.external_pressure_bytes >> 20,
            self.budget.uncommitted_bytes >> 20,
            self.host_pinned_bytes >> 20,
            self.host_mapped_bytes >> 20,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_runtime_buffers_do_not_hide_external_pressure() {
        let mut ledger = DeviceLedger::new(1024 << 20, 1024 << 20, 128 << 20, false, StorageStrategy::Contiguous);
        ledger.set_category(BudgetCategory::ResidentDense, 512 << 20);
        ledger.set_category(BudgetCategory::AfterPools, 64 << 20);
        // Another process took 128 MiB. The runtime still needs 64 MiB after the pool.
        let (pool, clamped) = ledger.plan_expert_budget(
            384 << 20, 64 << 20, 0, 0, StorageStrategy::Contiguous, Some(256 << 20),
        );
        assert!(clamped);
        assert_eq!(pool, 192 << 20);
        assert_eq!(ledger.external_pressure_bytes, 128 << 20);
    }

    #[test]
    fn device_reserve_scales_with_vram_and_respects_explicit_margin() {
        assert_eq!(device_reserve_bytes(16 << 30, 0), DISCRETE_RESERVE_FLOOR);
        assert_eq!(device_reserve_bytes(24 << 30, 1 << 30), 1 << 30);
        assert_eq!(device_reserve_bytes(0, 0), DISCRETE_RESERVE_FLOOR);
        // 2 GiB GTX 1050, 4 GiB GTX 1050 Ti, 8 GiB laptop / Iris Xe
        assert_eq!(device_reserve_bytes(2 << 30, 0), 128 << 20);
        assert_eq!(device_reserve_bytes(4 << 30, 0), 256 << 20);
        assert_eq!(device_reserve_bytes(8 << 30, 0), 512 << 20);
        assert_eq!(device_reserve_bytes(512 << 20, 0), MIN_DEVICE_RESERVE);
        assert_eq!(device_reserve_bytes(4 << 30, 512 << 20), 512 << 20);

        assert_eq!(tier_headroom_bytes(24 << 30, DISCRETE_RESERVE_FLOOR), MAX_TIER_HEADROOM);
        assert_eq!(tier_headroom_bytes(16 << 30, DISCRETE_RESERVE_FLOOR), MAX_TIER_HEADROOM);
        assert_eq!(tier_headroom_bytes(2 << 30, 128 << 20), 256 << 20);
        assert_eq!(tier_headroom_bytes(4 << 30, 256 << 20), 512 << 20);
        assert_eq!(tier_headroom_bytes(8 << 30, 512 << 20), 1024 << 20);
        assert_eq!(tier_headroom_bytes(512 << 20, 64 << 20), MIN_TIER_HEADROOM);
        assert_eq!(tier_headroom_bytes(0, DISCRETE_RESERVE_FLOOR), MAX_TIER_HEADROOM);
    }

    #[test]
    fn device_budget_enforces_exact_accounting_and_fail_closed_overflow() {
        let contig = ExpertBudgetReservation::contiguous(16 << 20, 64 << 20, 1 << 20);
        let seg = ExpertBudgetReservation::segmented(16 << 20, 64 << 20, 2 << 20, 4096, 1 << 20).unwrap();
        assert_eq!(seg.effective_protected_bytes().unwrap() - contig.effective_protected_bytes().unwrap(), (2 << 20) + 4096);

        let b = DeviceBudget::build(DeviceBudgetParts {
            available_bytes: 1024 << 20,
            resident_dense_bytes: 256 << 20,
            staging_bytes: 32 << 20,
            kv_cache_bytes: 128 << 20,
            saved_state_bytes: 16 << 20,
            prefill_scratch_bytes: 64 << 20,
            after_pools_bytes: 16 << 20,
            expert_cache_bytes: 64 << 20,
            expert_metadata_bytes: 4096,
            expert_segment_slack_bytes: 2 << 20,
            reserve_bytes: 256 << 20,
            strategy: StorageStrategy::Segmented,
        })
        .unwrap();
        assert!(b.check_invariants());
        assert_eq!(b.uncommitted_bytes, (190 << 20) - 4096);

        let err = DeviceBudget::build(DeviceBudgetParts {
            available_bytes: 512 << 20,
            resident_dense_bytes: 256 << 20,
            staging_bytes: 32 << 20,
            kv_cache_bytes: 128 << 20,
            saved_state_bytes: 16 << 20,
            prefill_scratch_bytes: 64 << 20,
            after_pools_bytes: 16 << 20,
            expert_cache_bytes: 64 << 20,
            expert_metadata_bytes: 4096,
            expert_segment_slack_bytes: 2 << 20,
            reserve_bytes: 256 << 20,
            strategy: StorageStrategy::Segmented,
        });
        assert!(err.is_err());

        // Override (`STRATA_EXPERT_MB`) is clamped to remaining headroom and cannot bypass reserve/metadata.
        let (planned, clamped) = DeviceBudget::plan_expert_budget(
            DeviceBudgetParts {
                available_bytes: 512 << 20,
                resident_dense_bytes: 0,
                staging_bytes: 0,
                kv_cache_bytes: 0,
                saved_state_bytes: 32 << 20,
                prefill_scratch_bytes: 48 << 20,
                after_pools_bytes: 16 << 20,
                expert_cache_bytes: 0,
                expert_metadata_bytes: 4 << 20,
                expert_segment_slack_bytes: 12 << 20,
                reserve_bytes: 256 << 20,
                strategy: StorageStrategy::Segmented,
            },
            Some(300 << 20),
        );
        assert!(clamped);
        assert_eq!(planned.expert_cache_bytes, 144 << 20);
        assert!(planned.check_invariants());
    }

    #[test]
    fn two_gib_device_budget_explicit_margin_and_reclamation_accounting() {
        // Simulated 2 GiB GTX 1050 (CUDA) with explicit 256 MiB margin, DeltaNet saved state,
        // first-prefill Q8 scratch, indirect expert metadata, and segment slack.
        let total_2g = 2usize << 30;
        let explicit_margin = 256 << 20;
        assert_eq!(device_reserve_bytes(total_2g, 0), 128 << 20);
        assert_eq!(device_reserve_bytes(total_2g, explicit_margin), explicit_margin);

        let parts = DeviceBudgetParts {
            available_bytes: total_2g,
            resident_dense_bytes: 768 << 20,
            staging_bytes: 64 << 20,
            kv_cache_bytes: 128 << 20,
            saved_state_bytes: 64 << 20,
            prefill_scratch_bytes: 192 << 20,
            after_pools_bytes: 16 << 20,
            expert_cache_bytes: 0,
            expert_metadata_bytes: 8 << 20,
            expert_segment_slack_bytes: 24 << 20,
            reserve_bytes: explicit_margin,
            strategy: StorageStrategy::Segmented,
        };
        // Non-expert sum = 768+64+128+64+192+16+8+24+256 = 1520 MiB -> headroom = 528 MiB.
        let (auto_plan, auto_clamped) = DeviceBudget::plan_expert_budget(parts, None);
        assert!(!auto_clamped);
        assert_eq!(auto_plan.expert_cache_bytes, 528 << 20);
        assert_eq!(auto_plan.uncommitted_bytes, 0);
        assert!(auto_plan.check_invariants());

        // STRATA_EXPERT_MB=1024 cannot bypass the 2 GiB budget or erode explicit margin / saved state / scratch.
        let (override_plan, clamped) = DeviceBudget::plan_expert_budget(parts, Some(1024 << 20));
        assert!(clamped);
        assert_eq!(override_plan.expert_cache_bytes, 528 << 20);
        assert_eq!(override_plan.reserve_bytes, explicit_margin);
        assert!(override_plan.check_invariants());

        // Smaller explicit override (e.g. STRATA_EXPERT_MB=256) is honored cleanly without clamping.
        let (small_plan, small_clamped) = DeviceBudget::plan_expert_budget(parts, Some(256 << 20));
        assert!(!small_clamped);
        assert_eq!(small_plan.expert_cache_bytes, 256 << 20);
        assert_eq!(small_plan.uncommitted_bytes, 272 << 20);
        assert!(small_plan.check_invariants());

        // Runtime reclamation accounts for explicit reserve, metadata, and segment slack.
        let target = DeviceBudget::target_expert_bytes(528 << 20, 8 << 20, 24 << 20, 64 << 20, explicit_margin);
        assert_eq!(target, 304 << 20);
        assert_eq!(DeviceBudget::reclaim_for_growth(128 << 20, 64 << 20, explicit_margin, 64 << 20), 384 << 20);
    }

    #[test]
    fn shared_heap_can_recover_room_without_counting_pending_buffers_twice() {
        let mib = 1usize << 20;
        for uma in [false, true] {
            let mut l = DeviceLedger::new(2048 * mib, 1200 * mib, 100 * mib, uma, StorageStrategy::Contiguous);
            l.set_category(BudgetCategory::ResidentDense, 600 * mib);
            l.set_category(BudgetCategory::PrefillScratch, 200 * mib);
            l.reconcile_pending(1000 * mib, 200 * mib);
            assert_eq!(l.budget.available_bytes, if uma { 1600 } else { 1200 } * mib);
            assert_eq!(l.budget.uncommitted_bytes, if uma { 700 } else { 300 } * mib);
            l.reconcile_pending(usize::MAX, 200 * mib);
            assert_eq!(l.budget.available_bytes, if uma { 2048 } else { 1200 } * mib);
            l.reconcile_pending(400 * mib, 200 * mib);
            assert_eq!(l.budget.uncommitted_bytes, 100 * mib);
            assert!(l.budget.check_invariants());
        }
    }

    #[test]
    fn device_ledger_uma_external_pressure_and_replacement_peak() {
        let mut ledger = DeviceLedger::new(2 << 30, 1800 << 20, 256 << 20, true, StorageStrategy::Contiguous);
        assert!(ledger.uma);
        ledger.set_category(BudgetCategory::ResidentDense, 400 << 20);
        ledger.set_category(BudgetCategory::KvCache, 100 << 20);
        ledger.set_category(BudgetCategory::SavedState, 44 << 20);
        ledger.set_category(BudgetCategory::PrefillScratch, 100 << 20);
        ledger.commit_expert_cache(500 << 20, 16 << 20, 0, StorageStrategy::Contiguous);
        ledger.record_host_memory(128 << 20, 256 << 20);
        assert_eq!(ledger.allocated_bytes(), 1160 << 20);
        assert_eq!(ledger.host_pinned_bytes, 128 << 20);
        assert_eq!(ledger.host_mapped_bytes, 256 << 20);
        assert!(ledger.budget.check_invariants());

        // No external pressure: free_now matches free_at_open - allocated_bytes = 640 MiB (no double counting).
        ledger.reconcile(640 << 20);
        assert_eq!(ledger.external_pressure_bytes, 0);
        assert_eq!(ledger.budget.uncommitted_bytes, 384 << 20);

        // External process takes 200 MiB (free_now drops to 440 MiB): uncommitted drops by 200 MiB.
        ledger.reconcile(440 << 20);
        assert_eq!(ledger.external_pressure_bytes, 200 << 20);
        assert_eq!(ledger.budget.uncommitted_bytes, 184 << 20);
        assert!(ledger.budget.check_invariants());

        // KV replacement peak: 256 MiB fails strict check (shortfall 72 MiB) but fits with half-margin cushion (128 MiB).
        assert_eq!(ledger.check_replacement_peak(256 << 20, false), Err(72 << 20));
        assert_eq!(ledger.check_replacement_peak(256 << 20, true), Ok(()));
        assert_eq!(ledger.pending_peak_bytes, 256 << 20);
        ledger.clear_pending_peak();
        assert_eq!(ledger.pending_peak_bytes, 0);

        let summary = ledger.detail_summary();
        assert!(summary.contains("UMA"));
        assert!(summary.contains("ext_pressure=200 MiB"));
        assert!(summary.contains("host_pinned=128 MiB"));
        assert!(summary.contains("evicted=0 MiB"));
        assert!(summary.contains("restored=0 MiB"));
        assert!(summary.contains("remaining=184 MiB"));
    }

    #[test]
    fn replacement_peak_respects_half_margin_below_full_reserve() {
        let mut ledger = DeviceLedger::new(1024 << 20, 1024 << 20, 128 << 20, false, StorageStrategy::Contiguous);
        ledger.reconcile(80 << 20);
        assert_eq!(ledger.check_replacement_peak(32 << 20, true), Err(16 << 20));
        assert_eq!(ledger.pending_peak_bytes, 0);

        ledger.reconcile(48 << 20);
        assert_eq!(ledger.check_replacement_peak(32 << 20, true), Err(48 << 20));
        assert_eq!(ledger.pending_peak_bytes, 0);
    }

    #[test]
    fn device_ledger_expert_eviction_and_restoration_after_kv_and_prefill_release() {
        let mut ledger = DeviceLedger::new(2 << 30, 2 << 30, 256 << 20, false, StorageStrategy::Segmented);
        ledger.set_category(BudgetCategory::ResidentDense, 512 << 20);
        ledger.set_category(BudgetCategory::KvCache, 128 << 20);
        ledger.set_category(BudgetCategory::SavedState, 64 << 20);
        ledger.set_category(BudgetCategory::PrefillScratch, 128 << 20);
        ledger.set_category(BudgetCategory::AfterPools, 16 << 20);
        ledger.commit_expert_cache(800 << 20, 16 << 20, 32 << 20, StorageStrategy::Segmented);
        assert_eq!(ledger.allocated_bytes(), 1696 << 20);
        assert_eq!(ledger.budget.uncommitted_bytes, 96 << 20);
        assert!(ledger.budget.check_invariants());

        // 1. KV grows by +192 MiB (replacement peak = 320 MiB while old+new live).
        let shortfall = ledger.check_replacement_peak(320 << 20, false).unwrap_err();
        assert_eq!(shortfall, 224 << 20);
        // Evict 224 MiB of experts (slack drops to 16 MiB as segments retire).
        ledger.commit_expert_cache(576 << 20, 16 << 20, 16 << 20, StorageStrategy::Segmented);
        assert!(ledger.budget.check_invariants());
        assert_eq!(ledger.check_replacement_peak(320 << 20, false), Ok(()));
        // Commit new KV (320 MiB) and clear pending peak.
        ledger.set_category(BudgetCategory::KvCache, 320 << 20);
        ledger.clear_pending_peak();
        assert_eq!(ledger.budget.kv_cache_bytes, 320 << 20);
        assert_eq!(ledger.budget.expert_cache_bytes, 576 << 20);
        assert!(ledger.budget.check_invariants());

        // 2. Prefill scratch expands by +128 MiB -> evict 128 MiB more experts.
        ledger.commit_expert_cache(448 << 20, 16 << 20, 0, StorageStrategy::Segmented);
        ledger.set_category(BudgetCategory::PrefillScratch, 256 << 20);
        assert!(ledger.budget.check_invariants());
        let free_pressure = (2usize << 30) - ledger.allocated_bytes();
        ledger.reconcile(free_pressure);
        assert_eq!(ledger.external_pressure_bytes, 0);

        // 3. Release KV back to 128 MiB and prefill scratch back to 128 MiB.
        ledger.set_category(BudgetCategory::KvCache, 128 << 20);
        ledger.set_category(BudgetCategory::PrefillScratch, 128 << 20);
        let free_after_release = (2usize << 30) - ledger.allocated_bytes();
        ledger.reconcile(free_after_release);
        assert_eq!(ledger.external_pressure_bytes, 0);

        // Restore experts up to target_expert_bytes, clamped to load-time capacity (`full = 800 MiB`).
        let target = DeviceBudget::target_expert_bytes(
            ledger.budget.expert_cache_bytes,
            ledger.budget.expert_metadata_bytes,
            32 << 20,
            free_after_release,
            ledger.budget.reserve_bytes,
        );
        assert_eq!(target, 880 << 20);
        let restored = target.min(800 << 20);
        ledger.commit_expert_cache(restored, 16 << 20, 32 << 20, StorageStrategy::Segmented);
        assert_eq!(ledger.allocated_bytes(), 1696 << 20);
        assert_eq!(ledger.budget.uncommitted_bytes, 96 << 20);
        assert_eq!(ledger.expert_evicted_bytes, 352 << 20);
        assert_eq!(ledger.expert_restored_bytes, 352 << 20);
        assert!(ledger.budget.check_invariants());
        let summary = ledger.detail_summary();
        assert!(summary.contains("evicted=352 MiB"));
        assert!(summary.contains("restored=352 MiB"));
    }

    #[test]
    fn device_ledger_preserves_owned_categories_under_coarse_driver_reports() {
        // Simulate an Iris Xe-style UMA device where driver free-memory drops by less than
        // (kv + scratch) even though resident dense weights actually occupy 300 MiB.
        let total = 8usize << 30;
        let free_at_open = 7usize << 30;
        let mut ledger = DeviceLedger::new(
            total,
            free_at_open,
            512 << 20,
            true,
            StorageStrategy::Contiguous,
        );
        ledger.set_category(BudgetCategory::ResidentDense, 300 << 20);
        ledger.set_category(BudgetCategory::KvCache, 112 << 20);
        ledger.set_category(BudgetCategory::PrefillScratch, 332 << 20);
        assert_eq!(ledger.allocated_bytes(), 744 << 20);

        // Coarse driver report claims only 200 MiB disappeared (less than kv + scratch).
        // Owned categories must stay exact; free_now only informs headroom / pressure.
        let coarse_free_now = free_at_open - (200 << 20);
        ledger.reconcile(coarse_free_now);
        assert_eq!(ledger.budget.resident_dense_bytes, 300 << 20);
        assert_eq!(ledger.budget.kv_cache_bytes, 112 << 20);
        assert_eq!(ledger.budget.prefill_scratch_bytes, 332 << 20);
        assert_eq!(ledger.external_pressure_bytes, 0);
        assert_eq!(ledger.allocated_bytes(), 744 << 20);
        assert!(ledger.budget.check_invariants());

        // Plan expert budget with the same coarse report: unused headroom must not be
        // recorded as evicted when ExpertCache commits a smaller resident pool.
        let (planned, clamped) = ledger.plan_expert_budget(
            coarse_free_now,
            0,
            0,
            0,
            StorageStrategy::Contiguous,
            None,
        );
        assert!(!clamped);
        assert!(planned > (305 << 20));
        assert_eq!(ledger.budget.resident_dense_bytes, 300 << 20);
        assert_eq!(ledger.budget.expert_cache_bytes, 0);
        ledger.commit_expert_cache(305 << 20, 0, 0, StorageStrategy::Contiguous);
        assert_eq!(ledger.expert_evicted_bytes, 0);
        assert_eq!(ledger.expert_restored_bytes, 0);
        assert_eq!(ledger.budget.expert_cache_bytes, 305 << 20);
        assert!(ledger.budget.check_invariants());

        // A later drop in driver free memory below expected is charged as external pressure
        // without altering any owned category.
        let pressured_free = free_at_open - ledger.allocated_bytes() - (256 << 20);
        ledger.reconcile(pressured_free);
        assert_eq!(ledger.external_pressure_bytes, 256 << 20);
        assert_eq!(ledger.budget.resident_dense_bytes, 300 << 20);
        assert_eq!(ledger.budget.expert_cache_bytes, 305 << 20);
        assert!(ledger.budget.check_invariants());
    }

    #[test]
    fn transactional_reservation_success_and_commit() {
        let mut ledger = DeviceLedger::new(2 << 30, 2 << 30, 256 << 20, false, StorageStrategy::Segmented);
        ledger.set_category(BudgetCategory::ResidentDense, 512 << 20);
        ledger.set_category(BudgetCategory::KvCache, 128 << 20);

        ledger.begin_reservation(BudgetCategory::KvCache, 256 << 20, false).unwrap();
        let active = ledger.active_reservation.unwrap();
        assert_eq!(active.state, ReservationState::Reserved);
        assert_eq!(active.reserved_bytes, 256 << 20);
        assert_eq!(active.allocated_bytes, 0);
        assert_eq!(ledger.pending_peak_bytes, 256 << 20);
        assert_eq!(ledger.retained_bytes(), 0);

        assert_eq!(ledger.record_reservation_alloc(100 << 20).unwrap(), 100 << 20);
        assert_eq!(ledger.record_reservation_alloc(156 << 20).unwrap(), 256 << 20);
        let active = ledger.active_reservation.unwrap();
        assert_eq!(active.state, ReservationState::Allocated);
        assert_eq!(active.allocated_bytes, 256 << 20);

        let committed = ledger.commit_reservation(256 << 20).unwrap();
        assert_eq!(committed.allocated_bytes, 256 << 20);
        assert_eq!(ledger.active_reservation, None);
        assert_eq!(ledger.pending_peak_bytes, 0);
        assert_eq!(ledger.retained_bytes(), 0);
        assert_eq!(ledger.budget.kv_cache_bytes, 256 << 20);
        assert!(ledger.budget.check_invariants());
    }

    #[test]
    fn transactional_reservation_rejects_conflicts_and_protects_retained() {
        let mut ledger = DeviceLedger::new(2 << 30, 2 << 30, 256 << 20, false, StorageStrategy::Contiguous);
        ledger.set_category(BudgetCategory::KvCache, 128 << 20);

        // Start a reservation; a second one must fail explicitly without overwriting.
        ledger.begin_reservation(BudgetCategory::KvCache, 200 << 20, false).unwrap();
        let err = ledger.begin_reservation(BudgetCategory::Staging, 16 << 20, false).unwrap_err();
        assert!(matches!(err, ReservationError::ActiveReservation(r) if r.reserved_bytes == 200 << 20 && r.state == ReservationState::Reserved));
        assert_eq!(ledger.pending_peak_bytes, 200 << 20);

        // Partial allocation followed by failed sync retains the allocated bytes.
        ledger.record_reservation_alloc(96 << 20).unwrap();
        let retained = ledger.retain_reservation().unwrap();
        assert_eq!(retained.state, ReservationState::Retained);
        assert_eq!(ledger.retained_bytes(), 96 << 20);
        assert_eq!(ledger.pending_peak_bytes, 96 << 20);
        assert!(ledger.detail_summary().contains("retained=96 MiB"));

        // Neither clear_pending_peak nor abort_reservation may erase retained buffers.
        ledger.clear_pending_peak();
        assert!(ledger.abort_reservation().is_none());
        assert_eq!(ledger.retained_bytes(), 96 << 20);
        assert_eq!(ledger.pending_peak_bytes, 96 << 20);

        // Conflicting reservation and further allocs are rejected while Retained.
        assert!(matches!(
            ledger.begin_reservation(BudgetCategory::KvCache, 16 << 20, true),
            Err(ReservationError::ActiveReservation(r)) if r.state == ReservationState::Retained && r.allocated_bytes == 96 << 20
        ));
        assert!(matches!(
            ledger.record_reservation_alloc(16 << 20),
            Err(ReservationError::ActiveReservation(r)) if r.state == ReservationState::Retained
        ));

        // Explicit release after sync+drop clears retained state and allows retry.
        let released = ledger.release_retained().unwrap();
        assert_eq!(released.allocated_bytes, 96 << 20);
        assert_eq!(ledger.retained_bytes(), 0);
        assert_eq!(ledger.pending_peak_bytes, 0);
        assert_eq!(ledger.active_reservation, None);

        ledger.begin_reservation(BudgetCategory::KvCache, 256 << 20, false).unwrap();
        assert_eq!(ledger.abort_reservation().unwrap().state, ReservationState::Reserved);
        assert_eq!(ledger.active_reservation, None);
        assert_eq!(ledger.pending_peak_bytes, 0);
    }

    #[test]
    fn transactional_reservation_partial_alloc_abort_and_strict_margin_deficit() {
        let mut ledger = DeviceLedger::new(1024 << 20, 1024 << 20, 128 << 20, false, StorageStrategy::Contiguous);

        // Exact deficit when allocated + floor already exceeds available_bytes.
        ledger.reconcile(48 << 20);
        // Half-margin floor = 64 MiB -> deficit 16 MiB + requested 32 MiB = 48 MiB shortfall.
        assert_eq!(
            ledger.begin_reservation(BudgetCategory::KvCache, 32 << 20, true),
            Err(ReservationError::InsufficientHeadroom { shortfall: 48 << 20 })
        );
        // Strict margin floor = 128 MiB -> deficit 80 MiB + requested 32 MiB = 112 MiB shortfall.
        assert_eq!(
            ledger.begin_reservation(BudgetCategory::KvCache, 32 << 20, false),
            Err(ReservationError::InsufficientHeadroom { shortfall: 112 << 20 })
        );
        assert_eq!(ledger.active_reservation, None);

        // When headroom is sufficient, partial alloc + clean abort leaves ledger ready for retry.
        ledger.reconcile(512 << 20);
        ledger.begin_reservation(BudgetCategory::KvCache, 256 << 20, false).unwrap();
        ledger.record_reservation_alloc(64 << 20).unwrap();
        let aborted = ledger.abort_reservation().unwrap();
        assert_eq!(aborted.allocated_bytes, 64 << 20);
        assert_eq!(aborted.state, ReservationState::Allocated);
        assert_eq!(ledger.active_reservation, None);
        assert_eq!(ledger.pending_peak_bytes, 0);
    }

    #[test]
    fn retained_buffers_reconcile_without_false_external_pressure_and_retry_on_sync_recovery() {
        let total = 2usize << 30;
        let reserve = 256usize << 20;
        let mut ledger = DeviceLedger::new(total, total, reserve, false, StorageStrategy::Segmented);
        ledger.set_category(BudgetCategory::ResidentDense, 512 << 20);
        ledger.set_category(BudgetCategory::KvCache, 128 << 20);
        assert_eq!(ledger.allocated_bytes(), 640 << 20);
        assert_eq!(ledger.budget.uncommitted_bytes, (2048 - 640 - 256) << 20);

        // Begin a 256 MiB replacement; driver free memory has not dropped yet.
        ledger.begin_reservation(BudgetCategory::KvCache, 256 << 20, false).unwrap();
        ledger.reconcile(total - (640 << 20));
        assert_eq!(ledger.external_pressure_bytes, 0);

        // Allocate 160 MiB of partial replacement buffers; driver free memory drops by 160 MiB.
        ledger.record_reservation_alloc(160 << 20).unwrap();
        ledger.reconcile(total - (800 << 20));
        assert_eq!(ledger.external_pressure_bytes, 0);
        assert_eq!(ledger.budget.uncommitted_bytes, (2048 - 800 - 256) << 20);

        // Simulated failing sync() -> buffers stay retained and owned by caller.
        let mut retained_bufs: Vec<usize> = vec![160 << 20];
        let sync_ok = false;
        if sync_ok {
            retained_bufs.clear();
            ledger.abort_reservation();
        } else {
            ledger.retain_reservation();
        }
        assert_eq!(retained_bufs.len(), 1);
        assert_eq!(ledger.retained_bytes(), 160 << 20);
        assert_eq!(ledger.pending_peak_bytes, 160 << 20);

        // Reconciliation while Retained must NOT charge retained buffers as external pressure
        // or double-count them.
        ledger.reconcile(total - (800 << 20));
        assert_eq!(ledger.external_pressure_bytes, 0);
        assert_eq!(ledger.budget.available_bytes, total);
        assert_eq!(ledger.budget.uncommitted_bytes, (2048 - 800 - 256) << 20);

        // Real external pressure (50 MiB) on top of retained buffers is still detected accurately.
        ledger.reconcile(total - (850 << 20));
        assert_eq!(ledger.external_pressure_bytes, 50 << 20);

        // A second attempt whose sync_freed() fails MUST keep buffers retained and accounted for.
        let mut retry_sync_ok = true;
        let retry_sync_freed_ok = false;
        if retry_sync_ok && retry_sync_freed_ok {
            retained_bufs.clear();
            ledger.release_retained();
        }
        assert_eq!(ledger.retained_bytes(), 160 << 20);
        assert!(matches!(
            ledger.begin_reservation(BudgetCategory::KvCache, 64 << 20, false),
            Err(ReservationError::ActiveReservation(r)) if r.state == ReservationState::Retained
        ));

        // Recovery: sync() and sync_freed() both succeed -> buffers freed and released.
        retry_sync_ok = true;
        let retry_sync_freed_ok = true;
        if retry_sync_ok && retry_sync_freed_ok {
            retained_bufs.clear();
            ledger.release_retained();
        }
        assert!(retained_bufs.is_empty());
        assert_eq!(ledger.retained_bytes(), 0);
        assert_eq!(ledger.pending_peak_bytes, 0);
        ledger.reconcile(total - (690 << 20)); // 640 committed + 50 real external pressure
        assert_eq!(ledger.external_pressure_bytes, 50 << 20);
        assert_eq!(ledger.budget.uncommitted_bytes, (2048 - 690 - 256) << 20);

        // Subsequent replacement succeeds and commits cleanly without double-counting.
        ledger.begin_reservation(BudgetCategory::KvCache, 256 << 20, false).unwrap();
        ledger.record_reservation_alloc(256 << 20).unwrap();
        ledger.commit_reservation(256 << 20).unwrap();
        ledger.reconcile(total - (640 - 128 + 256 + 50 << 20));
        assert_eq!(ledger.external_pressure_bytes, 50 << 20);
        assert_eq!(ledger.budget.kv_cache_bytes, 256 << 20);
        assert_eq!(ledger.retained_bytes(), 0);
    }

    #[test]
    fn device_ledger_update_host_memory_composes_with_other_subsystems() {
        let mut ledger = DeviceLedger::new(8 << 30, 8 << 30, 512 << 20, false, StorageStrategy::Contiguous);

        // Dense streaming (#472) registers pinned + mapped host memory first.
        ledger.update_host_memory(0, 64 << 20, 0, 128 << 20);
        assert_eq!(ledger.host_pinned_bytes, 64 << 20);
        assert_eq!(ledger.host_mapped_bytes, 128 << 20);

        // Host KV adds its mapped allocation without overwriting dense streaming.
        ledger.update_host_memory(0, 0, 0, 512 << 20);
        assert_eq!(ledger.host_pinned_bytes, 64 << 20);
        assert_eq!(ledger.host_mapped_bytes, 640 << 20);

        // Host KV resizes downward; dense streaming's pinned and mapped bytes remain intact.
        ledger.update_host_memory(0, 0, 512 << 20, 256 << 20);
        assert_eq!(ledger.host_pinned_bytes, 64 << 20);
        assert_eq!(ledger.host_mapped_bytes, 384 << 20);

        // Dense streaming updates its pinned/mapped share; host KV's 256 MiB remains intact.
        ledger.update_host_memory(64 << 20, 32 << 20, 128 << 20, 0);
        assert_eq!(ledger.host_pinned_bytes, 32 << 20);
        assert_eq!(ledger.host_mapped_bytes, 256 << 20);

        // Releasing dense streaming leaves only host KV.
        ledger.update_host_memory(32 << 20, 0, 0, 0);
        assert_eq!(ledger.host_pinned_bytes, 0);
        assert_eq!(ledger.host_mapped_bytes, 256 << 20);
        assert_eq!(ledger.allocated_bytes(), 0);
    }
}
