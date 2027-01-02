//! Shared per-device GPU memory management contract.
//!
//! Organizes reusable allocation, compaction, segment planning, weight chunk packing,
//! and budget/reserve accounting across `SlotArena`, `Backend::Portions`, `ExpertCache`,
//! `WeightArena`, and `DenseStream` without introducing another independent allocator.

pub mod adaptive;
pub mod budget;
pub mod contiguous;
pub mod layer_desc;
pub mod layer_placement;
pub mod migration;
pub mod segmented;
pub mod sparse;
pub mod weights;

pub use adaptive::{
    effective_placement_controls, select_adaptive_placement, set_process_placement_controls,
    OutputHeadPolicy, PlacementControls, PlacementDiagnostics, PlacementStrategy,
};
pub use budget::{
    device_reserve_bytes, room_from_usage, tier_headroom_bytes, wddm_slack_bytes,
    AllocationReservation, BudgetCategory, DeviceBudget, DeviceBudgetParts, DeviceLedger,
    ExpertBudgetReservation, ReservationError, ReservationState, DISCRETE_RESERVE_FLOOR,
    LARGE_GPU_THRESHOLD, MAX_TIER_HEADROOM, MIN_DEVICE_RESERVE, MIN_TIER_HEADROOM,
};
pub use contiguous::{pool_slots, retry_frac, FreeOffsets, RETRY_STEP};
pub use layer_desc::{
    deduplicated_weight_alloc_bytes, is_software_device_name, DeviceCapabilityDesc, DeviceSupport,
    ExecDevice, HeadResourceDesc, LayerOwnership, LayerResourceDesc, LayerTensorSpec,
    ModelPlacementDesc,
};
pub use layer_placement::{
    effective_budget_envelope, evaluate_prefix_placement, plan_layer_placement, ExecutionMode,
    LayerPlacementPlan, PlacementRequest,
};
pub use migration::{
    sync_ledger_to_plan, MigrationDirection, MigrationError, MigrationHysteresis, MigrationRecord,
    MigrationStep, MigrationTransaction, MigrationTrigger,
};
pub use segmented::{SegmentPlan, DEFAULT_SEGMENT};
pub use sparse::{
    end_without_portions, grow_portions, over_by_bytes, FreeRanges, DEFAULT_PORTION, SLOT_ALIGN,
};
pub use weights::{offset_in_chunk, WEIGHT_CHUNK, WEIGHT_CHUNK_ALIGN};

use crate::backend::Backend;

/// Backing storage strategy selected for a device's expert cache / elastic pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StorageStrategy {
    /// Upstream sparse virtual address range bound/unbound via `Backend::Portions`.
    SparsePortions,
    /// Independently allocated device memory segments (PR #525) for CUDA, HIP, and non-sparse Vulkan.
    Segmented,
    /// Single contiguous pool allocation per size class (upstream default).
    Contiguous,
    /// Host-mapped model file read in place (`STRATA_MAP_EXPERTS`): zero pool VRAM.
    Mapped,
}

impl StorageStrategy {
    /// Choose the storage strategy from backend capability and requested addressing mode.
    /// HIP binds portions for the models on `deepseek::mat::dev` only.
    pub fn select(gpu: &dyn Backend, prefer_indirect: bool, mapped: bool) -> Self {
        Self::select_for_capability(gpu.bind_granule() > 0 && gpu.name() != "hip", prefer_indirect, mapped)
    }

    /// Choose the storage strategy from an explicit runtime `portions()` probe result.
    pub fn select_for_capability(has_portions: bool, prefer_indirect: bool, mapped: bool) -> Self {
        if mapped {
            return Self::Mapped;
        }
        if prefer_indirect {
            return Self::Segmented;
        }
        if has_portions {
            return Self::SparsePortions;
        }
        Self::Contiguous
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SparsePortions => "sparse_portions",
            Self::Segmented => "segmented",
            Self::Contiguous => "contiguous",
            Self::Mapped => "mapped",
        }
    }
}

/// What a caller asks an expert cache / arena to reclaim to satisfy a memory request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclamationTarget {
    /// Request `bytes` of VRAM. The caller rechecks available headroom after reclamation.
    Bytes(usize),
    /// Require a fully resident device cache and reject any request that needs to shrink it.
    BytesWithFullResidency(usize),
    /// Shrink trailing pools so no occupied slot extends past `limit` (`ExpertCache::fit_below`).
    BelowAddress(u64),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn storage_strategy_selects_expected_modes() {
        let portions = crate::expert_cache::tests::portions_stub(16 << 20, |_, _| Ok(()), |_, _, _| (), |_, _| ());
        assert_eq!(StorageStrategy::select(&*portions, false, false), StorageStrategy::SparsePortions);
        assert_eq!(StorageStrategy::select(&*portions, true, false), StorageStrategy::Segmented);
        assert_eq!(StorageStrategy::select(&*portions, false, true), StorageStrategy::Mapped);

        let plain = crate::expert_cache::tests::vulkan_stub(0, |_, _| Ok(()));
        assert_eq!(StorageStrategy::select(&*plain, false, false), StorageStrategy::Contiguous);
        assert_eq!(StorageStrategy::select(&*plain, true, false), StorageStrategy::Segmented);
        assert_eq!(StorageStrategy::Segmented.as_str(), "segmented");
    }
}
