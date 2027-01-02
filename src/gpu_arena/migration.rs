//! Transactional complete-layer migration coordinator and hysteresis policy.
//!
//! Enforces the 8-step migration sequence across `MuseModel` and `MixedGpuModel`:
//! 1. Calculate replacement placement
//! 2. Validate temporary peak memory requirements
//! 3. Reserve destination resources (`DeviceLedger::begin_reservation`)
//! 4. Prepare destination allocations
//! 5. Transfer or reconstruct weights and KV state
//! 6. Complete outstanding synchronization
//! 7. Commit replacement execution state
//! 8. Release previous resources safely

use std::fmt;

use super::adaptive::OutputHeadPolicy;
use super::budget::{BudgetCategory, DeviceLedger, ReservationError};
use super::layer_desc::{DeviceCapabilityDesc, ModelPlacementDesc};
use super::layer_placement::{
    evaluate_prefix_placement, plan_layer_placement, ExecutionMode, LayerPlacementPlan,
    PlacementRequest,
};

/// Step in the required 8-step transactional migration protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MigrationStep {
    CalculatePlacement,
    ValidatePeakMemory,
    ReserveDestination,
    PrepareAllocations,
    TransferWeightsAndKv,
    Synchronize,
    CommitState,
    ReleasePrevious,
}

impl MigrationStep {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CalculatePlacement => "calculate_placement",
            Self::ValidatePeakMemory => "validate_peak_memory",
            Self::ReserveDestination => "reserve_destination",
            Self::PrepareAllocations => "prepare_allocations",
            Self::TransferWeightsAndKv => "transfer_weights_and_kv",
            Self::Synchronize => "synchronize",
            Self::CommitState => "commit_state",
            Self::ReleasePrevious => "release_previous",
        }
    }
}

/// Direction of a layer-boundary change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MigrationDirection {
    NoChange { gpu_layers: usize },
    Promote { from: usize, to: usize },
    Demote { from: usize, to: usize },
}

impl MigrationDirection {
    pub fn between(from: usize, to: usize) -> Self {
        if to > from {
            Self::Promote { from, to }
        } else if to < from {
            Self::Demote { from, to }
        } else {
            Self::NoChange { gpu_layers: from }
        }
    }
}

/// Reason a migration check was initiated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MigrationTrigger {
    /// Explicit caller / test migration request (bypasses hysteresis cooldown).
    ExplicitRequest,
    /// Memory budget update (`--gpu-budget-mb` / runtime pressure change).
    BudgetUpdate,
    /// Periodic adaptive policy check at a safe step boundary.
    AdaptiveRebalance,
}

impl MigrationTrigger {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExplicitRequest => "explicit",
            Self::BudgetUpdate => "budget_update",
            Self::AdaptiveRebalance => "adaptive_rebalance",
        }
    }
}

/// Controlled failure modes of a transactional layer migration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MigrationError {
    /// Rejected during steps 1–3 before any destination allocation or model state mutation.
    /// Previous model state remains 100% usable.
    RejectedBeforeMutation {
        step: MigrationStep,
        reason: String,
    },
    /// Failed during steps 4–5, synchronized cleanly, dropped temporary destination buffers,
    /// and aborted the ledger reservation. Previous model state remains 100% usable.
    RolledBackCleanly {
        step: MigrationStep,
        reason: String,
    },
    /// Synchronization failed after allocating destination buffers (or model state was poisoned).
    /// Retained bytes stay locked in `DeviceLedger` and further inference MUST fail closed.
    RetainedPoisoned {
        step: MigrationStep,
        retained_bytes: usize,
        reason: String,
    },
}

impl MigrationError {
    /// Whether the previous model execution state was preserved intact and remains safe to run.
    pub fn previous_state_usable(&self) -> bool {
        matches!(
            self,
            Self::RejectedBeforeMutation { .. } | Self::RolledBackCleanly { .. }
        )
    }
}

impl fmt::Display for MigrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RejectedBeforeMutation { step, reason } => {
                write!(f, "migration rejected at {}: {reason}", step.as_str())
            }
            Self::RolledBackCleanly { step, reason } => {
                write!(f, "migration rolled back cleanly at {}: {reason}", step.as_str())
            }
            Self::RetainedPoisoned {
                step,
                retained_bytes,
                reason,
            } => write!(
                f,
                "migration poisoned at {} (retained {} B): {reason}",
                step.as_str(),
                retained_bytes
            ),
        }
    }
}

impl std::error::Error for MigrationError {}

/// Recorded outcome of a completed or suppressed migration attempt.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MigrationRecord {
    pub trigger: MigrationTrigger,
    pub direction: MigrationDirection,
    pub from_gpu_layers: usize,
    pub to_gpu_layers: usize,
    pub from_head_on_gpu: bool,
    pub head_on_gpu: bool,
    pub head_changed: bool,
    pub peak_reserved_bytes: usize,
    pub kv_transferred_bytes: usize,
    pub token_pos: usize,
}

/// Anti-oscillation hysteresis state for automatic budget/adaptive migrations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MigrationHysteresis {
    /// Minimum forward steps required between automatic promotions.
    pub cooldown_steps: usize,
    /// Extra uncommitted headroom required before an automatic promotion triggers.
    pub promote_headroom_bytes: usize,
    /// Minimum layer delta required for an automatic promotion unless reaching `FullGpu`.
    pub min_promote_delta: usize,
    pub steps_since_migration: usize,
    pub suppressed_promotions: u64,
}

impl Default for MigrationHysteresis {
    fn default() -> Self {
        Self {
            cooldown_steps: 8,
            promote_headroom_bytes: 16 << 20,
            min_promote_delta: 1,
            steps_since_migration: 8,
            suppressed_promotions: 0,
        }
    }
}

impl MigrationHysteresis {
    pub fn new(cooldown_steps: usize, promote_headroom_bytes: usize) -> Self {
        Self {
            cooldown_steps,
            promote_headroom_bytes,
            min_promote_delta: 1,
            steps_since_migration: cooldown_steps,
            suppressed_promotions: 0,
        }
    }

    /// Whether at least `cooldown_steps` forward steps have elapsed since the last migration.
    pub fn cooldown_elapsed(&self) -> bool {
        self.steps_since_migration >= self.cooldown_steps
    }

    /// Record one completed forward step at a safe boundary.
    pub fn tick_step(&mut self) {
        self.steps_since_migration = self.steps_since_migration.saturating_add(1);
    }

    /// Reset cooldown after a committed migration.
    pub fn note_migrated(&mut self) {
        self.steps_since_migration = 0;
    }

    /// Decide whether to execute a transition from `current_plan` to `candidate_plan`.
    ///
    /// - `ExplicitRequest`: always allowed when `target != current` or head residency changes.
    /// - Demotion (`candidate.gpu_layers < current.gpu_layers`): always allowed immediately so
    ///   memory pressure is relieved without waiting for cooldown.
    /// - Promotion (`candidate.gpu_layers > current.gpu_layers`): requires `steps_since_migration >= cooldown_steps`,
    ///   `delta >= min_promote_delta` (or reaching `FullGpu`), and `uncommitted_bytes >= promote_headroom_bytes`.
    pub fn should_migrate(
        &mut self,
        current: &LayerPlacementPlan,
        candidate: &LayerPlacementPlan,
        trigger: MigrationTrigger,
    ) -> bool {
        if current.gpu_layers == candidate.gpu_layers && current.head_device == candidate.head_device
        {
            return false;
        }
        if trigger == MigrationTrigger::ExplicitRequest {
            return true;
        }
        if candidate.gpu_layers < current.gpu_layers
            || (candidate.gpu_layers == current.gpu_layers && !candidate.head_device.is_gpu())
        {
            return true;
        }
        let delta = candidate.gpu_layers.saturating_sub(current.gpu_layers);
        let reaches_full = candidate.mode == ExecutionMode::FullGpu;
        if self.steps_since_migration < self.cooldown_steps
            || (!reaches_full && delta < self.min_promote_delta)
            || candidate.planned_budget.uncommitted_bytes < self.promote_headroom_bytes
        {
            self.suppressed_promotions = self.suppressed_promotions.saturating_add(1);
            return false;
        }
        true
    }
}

/// Active transactional migration handle covering Steps 1–3 (`begin`) and Steps 4–8 (`record_alloc`,
/// `commit`, `rollback`).
#[derive(Debug)]
pub struct MigrationTransaction {
    pub trigger: MigrationTrigger,
    pub direction: MigrationDirection,
    pub replacement_plan: LayerPlacementPlan,
    pub peak_additional_gpu_bytes: usize,
    from_head_on_gpu: bool,
    reserved_in_ledger: bool,
    prev_available_bytes: usize,
    prev_reserve_bytes: usize,
}

/// Compute exact temporary peak additional GPU bytes required while both `current_plan`
/// and newly staged destination resources coexist prior to Step 7 commit.
///
/// Sums per-category positive deltas (rather than net total delta) so a simultaneous shrink
/// in one category never hides a real allocation spike in another before old buffers are freed.
pub fn migration_peak_additional_bytes(
    current: &LayerPlacementPlan,
    replacement: &LayerPlacementPlan,
    uma: bool,
) -> usize {
    let old_kv = if uma {
        current
            .planned_kv_device_bytes
            .saturating_add(current.planned_kv_host_bytes)
    } else {
        current.planned_kv_device_bytes
    };
    let new_kv = if uma {
        replacement
            .planned_kv_device_bytes
            .saturating_add(replacement.planned_kv_host_bytes)
    } else {
        replacement.planned_kv_device_bytes
    };
    replacement
        .planned_weight_bytes
        .saturating_sub(current.planned_weight_bytes)
        .saturating_add(new_kv.saturating_sub(old_kv))
        .saturating_add(
            replacement
                .planned_saved_state_bytes
                .saturating_sub(current.planned_saved_state_bytes),
        )
        .saturating_add(
            replacement
                .planned_scratch_bytes
                .saturating_sub(current.planned_scratch_bytes),
        )
        .saturating_add(
            replacement
                .planned_staging_bytes
                .saturating_sub(current.planned_staging_bytes),
        )
        .saturating_add(
            replacement
                .planned_aux_bytes
                .saturating_sub(current.planned_aux_bytes),
        )
}

impl MigrationTransaction {
    /// Steps 1–3: Calculate replacement placement (for an explicit `target_gpu_layers` or automatic
    /// `req`), validate temporary peak coexistence bytes while `current_plan` stays live, and acquire
    /// a `DeviceLedger` reservation.
    pub fn begin(
        desc: &ModelPlacementDesc,
        dev: &DeviceCapabilityDesc,
        req: &PlacementRequest,
        current_plan: &LayerPlacementPlan,
        ledger: &mut DeviceLedger,
        target_gpu_layers: Option<usize>,
        trigger: MigrationTrigger,
    ) -> Result<Self, MigrationError> {
        Self::begin_with_head(desc, dev, req, current_plan, ledger, target_gpu_layers, None, trigger)
    }

    /// Steps 1–3 with explicit optional `target_head_on_gpu` for independent output-head migration.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_with_head(
        desc: &ModelPlacementDesc,
        dev: &DeviceCapabilityDesc,
        req: &PlacementRequest,
        current_plan: &LayerPlacementPlan,
        ledger: &mut DeviceLedger,
        target_gpu_layers: Option<usize>,
        target_head_on_gpu: Option<bool>,
        trigger: MigrationTrigger,
    ) -> Result<Self, MigrationError> {
        // Step 0: Reject immediately if a conflicting active or retained reservation exists,
        // before mutating any ledger budget fields.
        if let Some(active) = ledger.active_reservation {
            return Err(MigrationError::RejectedBeforeMutation {
                step: MigrationStep::ReserveDestination,
                reason: format!(
                    "conflicting active/retained GPU reservation ({:?}, {} B)",
                    active.state, active.allocated_bytes
                ),
            });
        }

        // Step 1: Calculate replacement placement.
        let replacement_plan = match (target_gpu_layers, target_head_on_gpu) {
            (Some(target), Some(head_gpu)) => {
                if target > desc.n_layer {
                    return Err(MigrationError::RejectedBeforeMutation {
                        step: MigrationStep::CalculatePlacement,
                        reason: format!(
                            "target gpu_layers={target} exceeds n_layer={}",
                            desc.n_layer
                        ),
                    });
                }
                evaluate_prefix_placement(desc, dev, req, target, head_gpu).map_err(|e| {
                    MigrationError::RejectedBeforeMutation {
                        step: MigrationStep::CalculatePlacement,
                        reason: e.to_string(),
                    }
                })?
            }
            (Some(target), None) => {
                if target > desc.n_layer {
                    return Err(MigrationError::RejectedBeforeMutation {
                        step: MigrationStep::CalculatePlacement,
                        reason: format!(
                            "target gpu_layers={target} exceeds n_layer={}",
                            desc.n_layer
                        ),
                    });
                }
                match req.output_head_policy {
                    OutputHeadPolicy::Gpu => {
                        evaluate_prefix_placement(desc, dev, req, target, true).map_err(|e| {
                            MigrationError::RejectedBeforeMutation {
                                step: MigrationStep::CalculatePlacement,
                                reason: e.to_string(),
                            }
                        })?
                    }
                    OutputHeadPolicy::Cpu => {
                        evaluate_prefix_placement(desc, dev, req, target, false).map_err(|e| {
                            MigrationError::RejectedBeforeMutation {
                                step: MigrationStep::CalculatePlacement,
                                reason: e.to_string(),
                            }
                        })?
                    }
                    OutputHeadPolicy::Auto => {
                        let try_gpu_head = target == desc.n_layer
                            && !req.force_cpu
                            && desc.head.support.allows_gpu()
                            && dev.supports_head_kernels;
                        if try_gpu_head {
                            evaluate_prefix_placement(desc, dev, req, target, true)
                                .or_else(|e| {
                                    if req.require_full_gpu {
                                        Err(e)
                                    } else {
                                        evaluate_prefix_placement(desc, dev, req, target, false)
                                    }
                                })
                                .map_err(|e| MigrationError::RejectedBeforeMutation {
                                    step: MigrationStep::CalculatePlacement,
                                    reason: e.to_string(),
                                })?
                        } else {
                            evaluate_prefix_placement(desc, dev, req, target, false).map_err(|e| {
                                MigrationError::RejectedBeforeMutation {
                                    step: MigrationStep::CalculatePlacement,
                                    reason: e.to_string(),
                                }
                            })?
                        }
                    }
                }
            }
            (None, Some(head_gpu)) => {
                let target = current_plan.gpu_layers;
                evaluate_prefix_placement(desc, dev, req, target, head_gpu).map_err(|e| {
                    MigrationError::RejectedBeforeMutation {
                        step: MigrationStep::CalculatePlacement,
                        reason: e.to_string(),
                    }
                })?
            }
            (None, None) => plan_layer_placement(desc, Some(dev), req).map_err(|e| {
                MigrationError::RejectedBeforeMutation {
                    step: MigrationStep::CalculatePlacement,
                    reason: e.to_string(),
                }
            })?,
        };

        // Step 2: Validate temporary peak memory requirements.
        // Sum per-category positive growth so temporary coexistence of old and replacement
        // resources is never underestimated by an unrelated category shrinking after commit.
        let peak_additional_gpu_bytes =
            migration_peak_additional_bytes(current_plan, &replacement_plan, ledger.uma);

        // Preserve previous ledger envelope so rejection or rollback restores exact accounting.
        let prev_available_bytes = ledger.budget.available_bytes;
        let prev_reserve_bytes = ledger.budget.reserve_bytes;

        // First synchronize committed allocation categories to `current_plan` (preserving expert
        // reservations), THEN apply the replacement budget envelope for admission.
        sync_ledger_categories_to_plan(ledger, current_plan);
        apply_ledger_envelope(
            ledger,
            replacement_plan.planned_budget.available_bytes,
            replacement_plan.effective_reserve_bytes,
        );

        // Step 3: Reserve destination resources in `DeviceLedger`.
        // Pure demotion (`peak_additional_gpu_bytes == 0`) requires no additional GPU allocation
        // and must remain permitted under reduced memory availability whenever Step 1 confirmed
        // the final replacement placement fits.
        let reserved_in_ledger = if peak_additional_gpu_bytes > 0 {
            match ledger.begin_reservation(
                BudgetCategory::ResidentDense,
                peak_additional_gpu_bytes,
                false,
            ) {
                Ok(()) => true,
                Err(ReservationError::InsufficientHeadroom { shortfall }) => {
                    apply_ledger_envelope(ledger, prev_available_bytes, prev_reserve_bytes);
                    return Err(MigrationError::RejectedBeforeMutation {
                        step: MigrationStep::ReserveDestination,
                        reason: format!(
                            "insufficient GPU headroom for migration peak (+{} B needed, shortfall {} B)",
                            peak_additional_gpu_bytes, shortfall
                        ),
                    });
                }
                Err(ReservationError::ActiveReservation(active)) => {
                    apply_ledger_envelope(ledger, prev_available_bytes, prev_reserve_bytes);
                    return Err(MigrationError::RejectedBeforeMutation {
                        step: MigrationStep::ReserveDestination,
                        reason: format!(
                            "conflicting active/retained GPU reservation ({:?}, {} B)",
                            active.state, active.allocated_bytes
                        ),
                    });
                }
                Err(ReservationError::NoActiveReservation) => {
                    apply_ledger_envelope(ledger, prev_available_bytes, prev_reserve_bytes);
                    return Err(MigrationError::RejectedBeforeMutation {
                        step: MigrationStep::ReserveDestination,
                        reason: "unexpected reservation state".to_string(),
                    });
                }
            }
        } else {
            false
        };

        let direction =
            MigrationDirection::between(current_plan.gpu_layers, replacement_plan.gpu_layers);
        Ok(Self {
            trigger,
            direction,
            replacement_plan,
            peak_additional_gpu_bytes,
            from_head_on_gpu: current_plan.head_device.is_gpu(),
            reserved_in_ledger,
            prev_available_bytes,
            prev_reserve_bytes,
        })
    }

    /// Step 4 helper: record `bytes` allocated on the destination GPU under the active reservation.
    pub fn record_alloc(&self, ledger: &mut DeviceLedger, bytes: usize) -> Result<(), MigrationError> {
        if self.reserved_in_ledger && bytes > 0 {
            ledger.record_reservation_alloc(bytes).map_err(|e| {
                MigrationError::RejectedBeforeMutation {
                    step: MigrationStep::PrepareAllocations,
                    reason: format!("failed recording reservation alloc: {e:?}"),
                }
            })?;
        }
        Ok(())
    }

    /// Abort and roll back after a Step 4–6 failure.
    /// Caller MUST attempt device synchronization and drop temporary allocations ONLY when `sync_ok == true`.
    pub fn rollback(
        mut self,
        ledger: &mut DeviceLedger,
        step: MigrationStep,
        reason: impl Into<String>,
        sync_ok: bool,
    ) -> MigrationError {
        let reason = reason.into();
        if self.reserved_in_ledger {
            self.reserved_in_ledger = false;
            if sync_ok {
                let _ = ledger.abort_reservation();
                apply_ledger_envelope(ledger, self.prev_available_bytes, self.prev_reserve_bytes);
                return MigrationError::RolledBackCleanly { step, reason };
            }
            let retained = ledger
                .retain_reservation()
                .map_or(0, |r| r.allocated_bytes);
            return MigrationError::RetainedPoisoned {
                step,
                retained_bytes: retained,
                reason,
            };
        }
        if sync_ok {
            apply_ledger_envelope(ledger, self.prev_available_bytes, self.prev_reserve_bytes);
            MigrationError::RolledBackCleanly { step, reason }
        } else {
            MigrationError::RetainedPoisoned {
                step,
                retained_bytes: 0,
                reason,
            }
        }
    }

    /// Step 7: Commit the replacement placement into `ledger` and return the new [`LayerPlacementPlan`]
    /// together with a [`MigrationRecord`].
    pub fn commit(
        mut self,
        ledger: &mut DeviceLedger,
        from_gpu_layers: usize,
        kv_transferred_bytes: usize,
        token_pos: usize,
    ) -> (LayerPlacementPlan, MigrationRecord) {
        if self.reserved_in_ledger {
            self.reserved_in_ledger = false;
            let _ = ledger.commit_reservation(self.replacement_plan.planned_weight_bytes);
        }
        sync_ledger_to_plan(ledger, &self.replacement_plan);
        let head_on_gpu = self.replacement_plan.head_device.is_gpu();
        let record = MigrationRecord {
            trigger: self.trigger,
            direction: self.direction,
            from_gpu_layers,
            to_gpu_layers: self.replacement_plan.gpu_layers,
            from_head_on_gpu: self.from_head_on_gpu,
            head_on_gpu,
            head_changed: self.from_head_on_gpu != head_on_gpu,
            peak_reserved_bytes: self.peak_additional_gpu_bytes,
            kv_transferred_bytes,
            token_pos,
        };
        (self.replacement_plan, record)
    }
}

fn apply_ledger_envelope(ledger: &mut DeviceLedger, available_bytes: usize, reserve_bytes: usize) {
    ledger.budget.available_bytes = available_bytes;
    ledger.budget.reserve_bytes = reserve_bytes;
    // Trigger `DeviceLedger`'s internal uncommitted recomputation without mutating categories.
    let dense = ledger.budget.resident_dense_bytes;
    ledger.set_category(BudgetCategory::ResidentDense, dense);
}

/// Synchronize only the committed allocation categories of `ledger` to match `plan`,
/// without modifying `available_bytes` or `reserve_bytes`.
pub fn sync_ledger_categories_to_plan(ledger: &mut DeviceLedger, plan: &LayerPlacementPlan) {
    ledger.set_category(BudgetCategory::ResidentDense, plan.planned_weight_bytes);
    ledger.set_category(BudgetCategory::Staging, plan.planned_staging_bytes);
    let kv_cat = if ledger.uma {
        plan.planned_kv_device_bytes
            .saturating_add(plan.planned_kv_host_bytes)
    } else {
        plan.planned_kv_device_bytes
    };
    ledger.set_category(BudgetCategory::KvCache, kv_cat);
    if !ledger.uma {
        ledger.record_host_memory(plan.planned_kv_host_bytes, 0);
    }
    ledger.set_category(BudgetCategory::SavedState, plan.planned_saved_state_bytes);
    ledger.set_category(BudgetCategory::PrefillScratch, plan.planned_scratch_bytes);
    ledger.set_category(BudgetCategory::AfterPools, plan.planned_aux_bytes);
    ledger.budget.expert_cache_bytes = plan.planned_budget.expert_cache_bytes;
    ledger.budget.expert_metadata_bytes = plan.planned_budget.expert_metadata_bytes;
    ledger.budget.expert_segment_slack_bytes = plan.planned_budget.expert_segment_slack_bytes;
    ledger.budget.strategy = plan.planned_budget.strategy;
    // Recompute uncommitted after updating expert categories.
    let dense = ledger.budget.resident_dense_bytes;
    ledger.set_category(BudgetCategory::ResidentDense, dense);
}

/// Synchronize `DeviceLedger` envelope and category totals to match an authoritative committed [`LayerPlacementPlan`].
pub fn sync_ledger_to_plan(ledger: &mut DeviceLedger, plan: &LayerPlacementPlan) {
    sync_ledger_categories_to_plan(ledger, plan);
    apply_ledger_envelope(
        ledger,
        plan.planned_budget.available_bytes,
        plan.effective_reserve_bytes,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_arena::layer_desc::{
        DeviceSupport, HeadResourceDesc, LayerOwnership, LayerResourceDesc, LayerTensorSpec,
    };
    use crate::gpu_arena::{evaluate_prefix_placement, plan_layer_placement, StorageStrategy};

    fn make_desc(n_layer: usize, layer_w: usize, kv: usize, scratch: usize) -> ModelPlacementDesc {
        let layers = (0..n_layer)
            .map(|il| LayerResourceDesc {
                layer_index: il,
                phys_layer: il,
                tensors: vec![LayerTensorSpec::new(None, layer_w, layer_w, false)],
                aux_device_bytes: 0,
                kv_device_bytes: kv,
                kv_host_bytes: 0,
                cpu_kv_bytes: kv * 2,
                saved_state_bytes: 0,
                scratch_peak_bytes: scratch,
                staging_peak_bytes: 0,
                support: DeviceSupport::CpuAndGpu,
                ownership: LayerOwnership::ExclusiveModel,
            })
            .collect();
        ModelPlacementDesc {
            arch: "synthetic".to_string(),
            n_layer,
            n_embd: 128,
            ctx: 256,
            chunk: 32,
            fixed_scratch_bytes: scratch,
            fixed_aux_bytes: 0,
            owned_host_only_bytes: 0,
            layers,
            head: HeadResourceDesc {
                tensors: vec![LayerTensorSpec::new(None, layer_w, layer_w, false)],
                weight_quant: "F32".to_string(),
                norm_device_bytes: 512,
                hidden_input_bytes: 512,
                argmax_bytes: 256,
                aux_device_bytes: 0,
                logits_scratch_bytes: 1 << 20,
                support: DeviceSupport::CpuAndGpu,
                ownership: LayerOwnership::ExclusiveModel,
            },
        }
    }

    fn make_dev(free_bytes: usize) -> DeviceCapabilityDesc {
        DeviceCapabilityDesc {
            device_index: 0,
            backend_name: "vulkan".to_string(),
            device_name: "Intel(R) Iris(R) Xe Graphics".to_string(),
            total_bytes: free_bytes,
            free_bytes,
            existing_reserved_bytes: 0,
            vram_margin_bytes: 4 << 20,
            uma: false,
            arena_packing: false,
            supports_layer_kernels: true,
            supports_head_kernels: true,
            supports_gpu_argmax: true,
        }
    }

    #[test]
    fn migration_budget_increase_reduce_rollback_demotion_and_conflict() {
        let desc = make_desc(4, 16 << 20, 2 << 20, 4 << 20);
        let dev = make_dev(128 << 20);

        // Start with artificial budget of 44 MiB (4 MiB margin -> 40 MiB usable -> 2 layers: 32+4+4=40 MiB).
        let mut req = PlacementRequest::adaptive_default();
        req.artificial_budget_bytes = Some(44 << 20);
        let plan_2 = plan_layer_placement(&desc, Some(&dev), &req).unwrap();
        assert_eq!(plan_2.gpu_layers, 2);

        let mut ledger = DeviceLedger::new(
            dev.total_bytes,
            plan_2.planned_budget.available_bytes,
            plan_2.effective_reserve_bytes,
            dev.uma,
            StorageStrategy::Contiguous,
        );
        sync_ledger_to_plan(&mut ledger, &plan_2);

        // 1. Insufficient promotion headroom (promoting 2 -> 3 under 44 MiB budget must reject cleanly
        //    and leave ledger envelope unchanged).
        let err = MigrationTransaction::begin(
            &desc,
            &dev,
            &req,
            &plan_2,
            &mut ledger,
            Some(3),
            MigrationTrigger::ExplicitRequest,
        )
        .unwrap_err();
        assert!(matches!(err, MigrationError::RejectedBeforeMutation { .. }));
        assert_eq!(ledger.budget.available_bytes, 44 << 20);
        assert!(ledger.active_reservation.is_none());

        // 2. Increased budget (80 MiB): promotion 2 -> 3 succeeds and commits the new 80 MiB envelope.
        req.artificial_budget_bytes = Some(80 << 20);
        let tx = MigrationTransaction::begin(
            &desc,
            &dev,
            &req,
            &plan_2,
            &mut ledger,
            Some(3),
            MigrationTrigger::BudgetUpdate,
        )
        .unwrap();
        assert_eq!(tx.direction, MigrationDirection::Promote { from: 2, to: 3 });
        assert_eq!(tx.peak_additional_gpu_bytes, 18 << 20); // +16 MiB weight + 2 MiB KV
        tx.record_alloc(&mut ledger, 16 << 20).unwrap();
        let (plan_3, rec) = tx.commit(&mut ledger, 2, 2 << 20, 10);
        assert_eq!(plan_3.gpu_layers, 3);
        assert_eq!(rec.to_gpu_layers, 3);
        assert_eq!(ledger.budget.available_bytes, 80 << 20);
        assert!(ledger.active_reservation.is_none());

        // 3. Failed promotion clean rollback (3 -> 4 under 128 MiB budget) restores previous 80 MiB envelope.
        req.artificial_budget_bytes = Some(128 << 20);
        let tx_fail = MigrationTransaction::begin(
            &desc,
            &dev,
            &req,
            &plan_3,
            &mut ledger,
            Some(4),
            MigrationTrigger::ExplicitRequest,
        )
        .unwrap();
        tx_fail.record_alloc(&mut ledger, 16 << 20).unwrap();
        let rb = tx_fail.rollback(
            &mut ledger,
            MigrationStep::PrepareAllocations,
            "simulated upload failure",
            true,
        );
        assert!(matches!(rb, MigrationError::RolledBackCleanly { .. }));
        assert_eq!(ledger.budget.available_bytes, 80 << 20);
        assert!(ledger.active_reservation.is_none());

        // 4. Demotion under severely reduced memory availability (budget drops to 26 MiB while 3 layers
        //    currently occupy 58 MiB -> 1 layer fits in 22 MiB usable, peak_additional == 0 -> MUST SUCCEED!).
        req.artificial_budget_bytes = Some(26 << 20);
        let tx_demote = MigrationTransaction::begin(
            &desc,
            &dev,
            &req,
            &plan_3,
            &mut ledger,
            None,
            MigrationTrigger::BudgetUpdate,
        )
        .unwrap();
        assert_eq!(tx_demote.direction, MigrationDirection::Demote { from: 3, to: 1 });
        assert_eq!(tx_demote.peak_additional_gpu_bytes, 0);
        let (plan_1, _) = tx_demote.commit(&mut ledger, 3, 4 << 20, 12);
        assert_eq!(plan_1.gpu_layers, 1);
        assert_eq!(ledger.budget.available_bytes, 26 << 20);

        // 5. Unconfirmed sync failure retains reservation and blocks any subsequent migration.
        req.artificial_budget_bytes = Some(80 << 20);
        let tx_poison = MigrationTransaction::begin(
            &desc,
            &dev,
            &req,
            &plan_1,
            &mut ledger,
            Some(2),
            MigrationTrigger::ExplicitRequest,
        )
        .unwrap();
        tx_poison.record_alloc(&mut ledger, 16 << 20).unwrap();
        let poisoned = tx_poison.rollback(
            &mut ledger,
            MigrationStep::Synchronize,
            "simulated sync failure",
            false,
        );
        assert!(matches!(
            poisoned,
            MigrationError::RetainedPoisoned { retained_bytes: 16_777_216, .. }
        ));
        assert!(ledger.active_reservation.is_some());

        let conflict = MigrationTransaction::begin(
            &desc,
            &dev,
            &req,
            &plan_1,
            &mut ledger,
            Some(0),
            MigrationTrigger::ExplicitRequest,
        )
        .unwrap_err();
        assert!(matches!(
            conflict,
            MigrationError::RejectedBeforeMutation {
                step: MigrationStep::ReserveDestination,
                ..
            }
        ));
    }

    #[test]
    fn peak_additional_bytes_accounts_for_per_category_coexistence() {
        let desc = make_desc(2, 16 << 20, 2 << 20, 4 << 20);
        let dev = make_dev(128 << 20);
        let req = PlacementRequest::adaptive_default();
        let mut p_old = evaluate_prefix_placement(&desc, &dev, &req, 1, false).unwrap();
        let mut p_new = evaluate_prefix_placement(&desc, &dev, &req, 1, false).unwrap();
        // Simulate weights shrinking by 8 MiB while KV grows by 6 MiB:
        // net total shrinks by 2 MiB, yet temporary peak requires +6 MiB while old & new coexist.
        p_old.planned_weight_bytes = 24 << 20;
        p_new.planned_weight_bytes = 16 << 20;
        p_old.planned_kv_device_bytes = 2 << 20;
        p_new.planned_kv_device_bytes = 8 << 20;
        assert_eq!(migration_peak_additional_bytes(&p_old, &p_new, false), 6 << 20);
    }

    #[test]
    fn independent_head_migration_and_pinned_gpu_head_demotion() {
        let desc = make_desc(4, 16 << 20, 2 << 20, 4 << 20);
        let dev = make_dev(128 << 20);

        let mut req = PlacementRequest::adaptive_default();
        req.output_head_policy = OutputHeadPolicy::Gpu;
        req.artificial_budget_bytes = Some(80 << 20);
        // 80 - 4 margin = 76 MiB usable. Head takes 16+1=17 MiB; 2 layers take 36+4=40 MiB -> total 57 MiB <= 76 MiB;
        // 3 layers take 54+4+17=75 MiB <= 76 MiB.
        let plan_start = plan_layer_placement(&desc, Some(&dev), &req).unwrap();
        assert!(plan_start.head_device.is_gpu());
        assert!(plan_start.gpu_layers >= 2);

        let mut ledger = DeviceLedger::new(
            dev.total_bytes,
            plan_start.planned_budget.available_bytes,
            plan_start.effective_reserve_bytes,
            dev.uma,
            StorageStrategy::Contiguous,
        );
        sync_ledger_to_plan(&mut ledger, &plan_start);

        // Adaptive demotion under tight 26 MiB budget (22 MiB usable): must demote to 0 GPU layers
        // while preserving mandatory GPU output head (~17 MiB)!
        req.artificial_budget_bytes = Some(26 << 20);
        let tx = MigrationTransaction::begin_with_head(
            &desc,
            &dev,
            &req,
            &plan_start,
            &mut ledger,
            None,
            None,
            MigrationTrigger::BudgetUpdate,
        )
        .unwrap();
        assert_eq!(tx.replacement_plan.gpu_layers, 0);
        assert!(tx.replacement_plan.head_device.is_gpu());
        let (plan_0g, rec_0g) = tx.commit(&mut ledger, plan_start.gpu_layers, 0, 5);
        assert!(!rec_0g.head_changed);

        // Explicit head-only demotion (0, GPU) -> (0, CPU) without changing layer count.
        req.output_head_policy = OutputHeadPolicy::Cpu;
        let tx_hc = MigrationTransaction::begin_with_head(
            &desc,
            &dev,
            &req,
            &plan_0g,
            &mut ledger,
            Some(0),
            Some(false),
            MigrationTrigger::ExplicitRequest,
        )
        .unwrap();
        let (plan_0c, rec_hc) = tx_hc.commit(&mut ledger, 0, 0, 6);
        assert!(!plan_0c.head_device.is_gpu());
        assert!(rec_hc.head_changed);
        assert!(rec_hc.from_head_on_gpu && !rec_hc.head_on_gpu);

        // Explicit head-only promotion (0, CPU) -> (0, GPU).
        req.output_head_policy = OutputHeadPolicy::Gpu;
        let tx_hg = MigrationTransaction::begin_with_head(
            &desc,
            &dev,
            &req,
            &plan_0c,
            &mut ledger,
            Some(0),
            Some(true),
            MigrationTrigger::ExplicitRequest,
        )
        .unwrap();
        let (plan_0g2, rec_hg) = tx_hg.commit(&mut ledger, 0, 0, 7);
        assert!(plan_0g2.head_device.is_gpu());
        assert!(rec_hg.head_changed);
        assert!(!rec_hg.from_head_on_gpu && rec_hg.head_on_gpu);
    }
}
