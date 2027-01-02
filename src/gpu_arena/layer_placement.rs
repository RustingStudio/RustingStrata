//! Memory-aware complete-layer GPU/CPU placement planner.
//!
//! Computes contiguous GPU-prefix + CPU-tail (or full-GPU / CPU-only) complete-layer placement
//! plans using [`DeviceBudget`] without model-specific branching.

use anyhow::{ensure, Result};

use super::adaptive::OutputHeadPolicy;
use super::budget::{
    device_reserve_bytes, DeviceBudget, DeviceBudgetParts, ExpertBudgetReservation,
};
use super::layer_desc::{
    deduplicated_weight_alloc_bytes, DeviceCapabilityDesc, ExecDevice, LayerTensorSpec,
    ModelPlacementDesc,
};
use super::StorageStrategy;

/// High-level complete-layer execution topology selected by the planner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    /// All layers and output head execute on the CPU (`gpu_layers == 0`).
    CpuOnly,
    /// All layers (`0..n_layer`) and output head execute on the GPU (`0` host activation bounces).
    FullGpu,
    /// Contiguous GPU prefix (`0..gpu_layers`) followed by CPU tail (`gpu_layers..n_layer` + head).
    MixedCpuGpu,
}

impl ExecutionMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CpuOnly => "cpu_only",
            Self::FullGpu => "full_gpu",
            Self::MixedCpuGpu => "mixed_cpu_gpu",
        }
    }
}

/// Caller constraints passed to [`plan_layer_placement`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlacementRequest {
    /// Force pure CPU placement regardless of GPU availability.
    pub force_cpu: bool,
    /// Require full GPU residency (fail closed if `FullGpu` does not fit).
    pub require_full_gpu: bool,
    /// Whether mixed `0..K` GPU + `K..N` CPU execution is permitted.
    pub allow_mixed: bool,
    /// Optional deterministic manual GPU layer target/cap (`0..=n_layer`).
    pub manual_gpu_layers: Option<usize>,
    /// When `true`, fail with an error if `manual_gpu_layers` cannot fit instead of clamping down.
    pub strict_manual: bool,
    /// Optional deterministic artificial GPU budget ceiling (in bytes) for testing and caps.
    pub artificial_budget_bytes: Option<usize>,
    /// Additional UMA host-side reserve (e.g. OS/page-cache working-set protection on shared RAM).
    pub uma_extra_reserve_bytes: usize,
    /// Reject software Vulkan adapters (`llvmpipe`/`lavapipe`) for GPU layer placement.
    pub reject_software_adapter: bool,
    /// Optional protected routed-expert cache reservation (PR #525 / #670 / #472).
    /// Dense-only models leave this `None` (zero expert overhead).
    pub expert_reservation: Option<ExpertBudgetReservation>,
    /// Independent output projection (`lm_head`) placement policy (`auto`, `cpu`, `gpu`).
    pub output_head_policy: OutputHeadPolicy,
}

impl PlacementRequest {
    pub fn adaptive_default() -> Self {
        Self {
            force_cpu: false,
            require_full_gpu: false,
            allow_mixed: true,
            manual_gpu_layers: None,
            strict_manual: false,
            artificial_budget_bytes: None,
            uma_extra_reserve_bytes: 0,
            reject_software_adapter: true,
            expert_reservation: None,
            output_head_policy: OutputHeadPolicy::Auto,
        }
    }
}

/// Authoritative complete-layer placement plan produced by [`plan_layer_placement`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerPlacementPlan {
    pub mode: ExecutionMode,
    pub n_layer: usize,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub layer_devices: Vec<ExecDevice>,
    pub output_head_policy: OutputHeadPolicy,
    pub head_device: ExecDevice,
    pub head_weight_quant: String,
    pub planned_head_weight_bytes: usize,
    pub planned_head_norm_bytes: usize,
    pub planned_head_workspace_bytes: usize,
    pub planned_budget: DeviceBudget,
    pub planned_weight_bytes: usize,
    pub planned_logical_weight_bytes: usize,
    pub planned_kv_device_bytes: usize,
    pub planned_kv_host_bytes: usize,
    pub planned_cpu_tail_kv_bytes: usize,
    pub planned_saved_state_bytes: usize,
    pub planned_scratch_bytes: usize,
    pub planned_staging_bytes: usize,
    pub planned_aux_bytes: usize,
    pub effective_reserve_bytes: usize,
    pub artificial_budget_bytes: Option<usize>,
    /// Bytes of hidden activation transferred across GPU<->CPU per token at segment boundaries.
    pub activation_handoff_bytes_per_token: usize,
    pub fallback_reason: Option<String>,
    pub head_fallback_reason: Option<String>,
}

impl LayerPlacementPlan {
    /// Count of device transitions along `[layer_0, ..., layer_{N-1}, head]`.
    pub fn device_transitions(&self) -> usize {
        if self.layer_devices.is_empty() {
            return 0;
        }
        let mut transitions = 0usize;
        let mut prev = self.layer_devices[0];
        for &dev in &self.layer_devices[1..] {
            if dev != prev {
                transitions += 1;
                prev = dev;
            }
        }
        if self.head_device != prev {
            transitions += 1;
        }
        transitions
    }
}

/// Compute effective `(available_bytes, base_reserve_bytes)` for `dev` and `req`.
pub fn effective_budget_envelope(
    dev: &DeviceCapabilityDesc,
    req: &PlacementRequest,
) -> (usize, usize) {
    let live_free = dev.free_bytes.saturating_sub(dev.existing_reserved_bytes);
    match req.artificial_budget_bytes {
        Some(cap) => {
            // An explicit artificial budget represents the caller's exact budget ceiling for this model;
            // honor any explicit `--vram-margin` without silently subtracting the 650 MiB discrete floor.
            let avail = cap.min(live_free);
            let reserve = dev.vram_margin_bytes.min(avail);
            (avail, reserve)
        }
        None => {
            let reserve = device_reserve_bytes(dev.total_bytes, dev.vram_margin_bytes)
                .saturating_add(if dev.uma { req.uma_extra_reserve_bytes } else { 0 });
            (live_free, reserve)
        }
    }
}

/// Evaluate an exact contiguous prefix candidate: layers `0..gpu_layers` on `dev`,
/// layers `gpu_layers..n_layer` on CPU, and `head_on_gpu` for the output projection.
pub fn evaluate_prefix_placement(
    desc: &ModelPlacementDesc,
    dev: &DeviceCapabilityDesc,
    req: &PlacementRequest,
    gpu_layers: usize,
    head_on_gpu: bool,
) -> Result<LayerPlacementPlan> {
    ensure!(
        desc.layers.len() == desc.n_layer,
        "placement descriptor has {} layers for n_layer={}",
        desc.layers.len(),
        desc.n_layer
    );
    ensure!(
        gpu_layers <= desc.n_layer,
        "requested gpu_layers={gpu_layers} exceeds n_layer={}",
        desc.n_layer
    );
    let cpu_layers = desc.n_layer - gpu_layers;
    let (available_bytes, base_reserve) = effective_budget_envelope(dev, req);

    let (expert_cache_bytes, expert_metadata_bytes, expert_segment_slack_bytes, strategy) =
        match req.expert_reservation {
            Some(ex) => {
                // Validate overflow via `effective_protected_bytes()` (protects max(min, target) + metadata + slack).
                let _ = ex.effective_protected_bytes()?;
                (
                    ex.min_protected_bytes.max(ex.target_bytes),
                    ex.metadata_bytes,
                    ex.segment_slack_bytes,
                    ex.strategy,
                )
            }
            None => (0, 0, 0, StorageStrategy::Contiguous),
        };

    if gpu_layers == 0 && !head_on_gpu {
        for l in &desc.layers {
            ensure!(
                l.support.allows_cpu(),
                "layer {} does not support CPU execution",
                l.layer_index
            );
        }
        ensure!(desc.head.support.allows_cpu(), "output head does not support CPU execution");
        let cpu_tail_kv: usize = desc.layers.iter().map(|l| l.cpu_kv_bytes).sum();
        let expert_total = expert_cache_bytes
            .saturating_add(expert_metadata_bytes)
            .saturating_add(expert_segment_slack_bytes);
        let (ex_c, ex_m, ex_s, ex_strat) = if available_bytes >= expert_total {
            (expert_cache_bytes, expert_metadata_bytes, expert_segment_slack_bytes, strategy)
        } else {
            (0, 0, 0, StorageStrategy::Contiguous)
        };
        let reserve_bytes = base_reserve.min(available_bytes.saturating_sub(ex_c + ex_m + ex_s));
        let budget = DeviceBudget::build(DeviceBudgetParts {
            available_bytes,
            resident_dense_bytes: 0,
            staging_bytes: 0,
            kv_cache_bytes: 0,
            saved_state_bytes: 0,
            prefill_scratch_bytes: 0,
            after_pools_bytes: 0,
            expert_cache_bytes: ex_c,
            expert_metadata_bytes: ex_m,
            expert_segment_slack_bytes: ex_s,
            reserve_bytes,
            strategy: ex_strat,
        })?;
        return Ok(LayerPlacementPlan {
            mode: ExecutionMode::CpuOnly,
            n_layer: desc.n_layer,
            gpu_layers: 0,
            cpu_layers: desc.n_layer,
            layer_devices: vec![ExecDevice::Cpu; desc.n_layer],
            output_head_policy: req.output_head_policy,
            head_device: ExecDevice::Cpu,
            head_weight_quant: desc.head.weight_quant.clone(),
            planned_head_weight_bytes: 0,
            planned_head_norm_bytes: 0,
            planned_head_workspace_bytes: 0,
            planned_budget: budget,
            planned_weight_bytes: 0,
            planned_logical_weight_bytes: 0,
            planned_kv_device_bytes: 0,
            planned_kv_host_bytes: 0,
            planned_cpu_tail_kv_bytes: cpu_tail_kv,
            planned_saved_state_bytes: 0,
            planned_scratch_bytes: 0,
            planned_staging_bytes: 0,
            planned_aux_bytes: 0,
            effective_reserve_bytes: reserve_bytes,
            artificial_budget_bytes: req.artificial_budget_bytes,
            activation_handoff_bytes_per_token: 0,
            fallback_reason: None,
            head_fallback_reason: None,
        });
    }

    if gpu_layers > 0 {
        ensure!(
            dev.supports_layer_kernels,
            "backend '{}' ({}) lacks required layer kernels for '{}' GPU placement",
            dev.backend_name,
            dev.device_name,
            desc.arch
        );
    }
    if head_on_gpu {
        ensure!(
            dev.supports_head_kernels,
            "backend '{}' ({}) lacks required output-head kernels for '{}' GPU head placement",
            dev.backend_name,
            dev.device_name,
            desc.arch
        );
    }
    if req.reject_software_adapter {
        ensure!(
            !dev.is_software_adapter(),
            "refusing GPU placement on software Vulkan adapter '{}'",
            dev.device_name
        );
    }

    for il in 0..gpu_layers {
        ensure!(
            desc.layers[il].support.allows_gpu(),
            "layer {il} does not support GPU execution"
        );
    }
    for il in gpu_layers..desc.n_layer {
        ensure!(
            desc.layers[il].support.allows_cpu(),
            "layer {il} does not support CPU tail execution"
        );
    }
    if head_on_gpu {
        ensure!(desc.head.support.allows_gpu(), "output head does not support GPU execution");
    } else {
        ensure!(desc.head.support.allows_cpu(), "output head does not support CPU execution");
    }

    let mut tensor_specs: Vec<&LayerTensorSpec> = desc.layers[..gpu_layers]
        .iter()
        .flat_map(|l| l.tensors.iter())
        .collect();
    if head_on_gpu {
        tensor_specs.extend(desc.head.tensors.iter());
    }
    let (weight_bytes, logical_weight_bytes) =
        deduplicated_weight_alloc_bytes(tensor_specs, &dev.backend_name, dev.arena_packing)?;
    let (planned_head_weight_bytes, _) = if head_on_gpu {
        deduplicated_weight_alloc_bytes(desc.head.tensors.iter(), &dev.backend_name, dev.arena_packing)?
    } else {
        (0, 0)
    };
    let planned_head_norm_bytes = if head_on_gpu { desc.head.norm_device_bytes } else { 0 };
    let planned_head_workspace_bytes = if head_on_gpu {
        desc.head
            .logits_scratch_bytes
            .saturating_add(desc.head.hidden_input_bytes)
            .saturating_add(desc.head.argmax_bytes)
            .saturating_add(desc.head.aux_device_bytes)
    } else {
        0
    };

    let mut kv_device_bytes = 0usize;
    let mut kv_host_bytes = 0usize;
    let mut saved_state_bytes = 0usize;
    let mut max_layer_scratch = 0usize;
    let mut max_layer_staging = 0usize;
    // Only charge full-layer fixed auxiliary buffers when GPU transformer layers are active.
    let mut aux_bytes = if gpu_layers > 0 { desc.fixed_aux_bytes } else { 0 };

    for l in &desc.layers[..gpu_layers] {
        kv_device_bytes = kv_device_bytes
            .checked_add(l.kv_device_bytes)
            .ok_or_else(|| anyhow::anyhow!("GPU KV byte sum overflow"))?;
        kv_host_bytes = kv_host_bytes
            .checked_add(l.kv_host_bytes)
            .ok_or_else(|| anyhow::anyhow!("host KV byte sum overflow"))?;
        saved_state_bytes = saved_state_bytes
            .checked_add(l.saved_state_bytes)
            .ok_or_else(|| anyhow::anyhow!("saved state byte sum overflow"))?;
        aux_bytes = aux_bytes
            .checked_add(l.aux_device_bytes)
            .ok_or_else(|| anyhow::anyhow!("auxiliary byte sum overflow"))?;
        max_layer_scratch = max_layer_scratch.max(l.scratch_peak_bytes);
        max_layer_staging = max_layer_staging.max(l.staging_peak_bytes);
    }

    let mut scratch_bytes = if gpu_layers > 0 {
        desc.fixed_scratch_bytes.max(max_layer_scratch)
    } else {
        0
    };
    if head_on_gpu {
        aux_bytes = aux_bytes
            .checked_add(desc.head.aux_device_bytes)
            .and_then(|v| v.checked_add(desc.head.norm_device_bytes))
            .and_then(|v| v.checked_add(desc.head.hidden_input_bytes))
            .and_then(|v| v.checked_add(desc.head.argmax_bytes))
            .ok_or_else(|| anyhow::anyhow!("head aux byte overflow"))?;
        scratch_bytes = scratch_bytes
            .checked_add(desc.head.logits_scratch_bytes)
            .ok_or_else(|| anyhow::anyhow!("head logits scratch overflow"))?;
    }

    let mut cpu_tail_kv_bytes = 0usize;
    for l in &desc.layers[gpu_layers..] {
        cpu_tail_kv_bytes = cpu_tail_kv_bytes
            .checked_add(l.cpu_kv_bytes)
            .ok_or_else(|| anyhow::anyhow!("CPU tail KV byte overflow"))?;
    }

    // On UMA, host-backed GPU KV, owned host-only buffers, and CPU-tail KV caches come from the
    // same physical memory pool as GPU allocations. Charge host-backed GPU KV in `kv_cache_bytes`
    // and reserve CPU-tail KV + owned host buffers in `reserve_bytes` when using live UMA memory
    // (avoiding double-charging mmap weights).
    let effective_kv_bytes = if dev.uma {
        kv_device_bytes
            .checked_add(kv_host_bytes)
            .ok_or_else(|| anyhow::anyhow!("UMA KV byte overflow"))?
    } else {
        kv_device_bytes
    };
    let uma_shared_host_need = if dev.uma && req.artificial_budget_bytes.is_none() {
        cpu_tail_kv_bytes.saturating_add(desc.owned_host_only_bytes)
    } else {
        0
    };
    let effective_reserve = base_reserve.saturating_add(uma_shared_host_need);

    let budget = DeviceBudget::build(DeviceBudgetParts {
        available_bytes,
        resident_dense_bytes: weight_bytes,
        staging_bytes: max_layer_staging,
        kv_cache_bytes: effective_kv_bytes,
        saved_state_bytes,
        prefill_scratch_bytes: scratch_bytes,
        after_pools_bytes: aux_bytes,
        expert_cache_bytes,
        expert_metadata_bytes,
        expert_segment_slack_bytes,
        reserve_bytes: effective_reserve,
        strategy,
    })?;

    let gpu_dev = ExecDevice::Gpu(dev.device_index);
    let mut layer_devices = Vec::with_capacity(desc.n_layer);
    layer_devices.resize(gpu_layers, gpu_dev);
    layer_devices.resize(desc.n_layer, ExecDevice::Cpu);
    let head_device = if head_on_gpu { gpu_dev } else { ExecDevice::Cpu };

    let mode = if gpu_layers == desc.n_layer && head_on_gpu {
        ExecutionMode::FullGpu
    } else {
        ExecutionMode::MixedCpuGpu
    };

    let mut plan = LayerPlacementPlan {
        mode,
        n_layer: desc.n_layer,
        gpu_layers,
        cpu_layers,
        layer_devices,
        output_head_policy: req.output_head_policy,
        head_device,
        head_weight_quant: desc.head.weight_quant.clone(),
        planned_head_weight_bytes,
        planned_head_norm_bytes,
        planned_head_workspace_bytes,
        planned_budget: budget,
        planned_weight_bytes: weight_bytes,
        planned_logical_weight_bytes: logical_weight_bytes,
        planned_kv_device_bytes: kv_device_bytes,
        planned_kv_host_bytes: kv_host_bytes,
        planned_cpu_tail_kv_bytes: cpu_tail_kv_bytes,
        planned_saved_state_bytes: saved_state_bytes,
        planned_scratch_bytes: scratch_bytes,
        planned_staging_bytes: max_layer_staging,
        planned_aux_bytes: aux_bytes,
        effective_reserve_bytes: effective_reserve,
        artificial_budget_bytes: req.artificial_budget_bytes,
        activation_handoff_bytes_per_token: 0,
        fallback_reason: None,
        head_fallback_reason: None,
    };
    let transitions = plan.device_transitions();
    plan.activation_handoff_bytes_per_token = transitions * desc.n_embd * std::mem::size_of::<f32>();
    Ok(plan)
}

/// Select the optimal contiguous complete-layer placement satisfying `req` and `dev` memory limits.
///
/// Prefers `FullGpu` (0 device transitions) when all `n_layer` layers + output head fit within budget;
/// otherwise selects the largest contiguous GPU prefix `0..K` (`K <= manual_gpu_layers`) with a CPU
/// tail `K..n_layer` + CPU head (1 device transition), or `CpuOnly` (`0` transitions) if no GPU prefix fits.
pub fn plan_layer_placement(
    desc: &ModelPlacementDesc,
    dev: Option<&DeviceCapabilityDesc>,
    req: &PlacementRequest,
) -> Result<LayerPlacementPlan> {
    ensure!(
        desc.layers.len() == desc.n_layer,
        "placement descriptor has {} layers for n_layer={}",
        desc.layers.len(),
        desc.n_layer
    );
    if let Some(manual) = req.manual_gpu_layers {
        ensure!(
            manual <= desc.n_layer,
            "requested gpu_layers={manual} exceeds model n_layer={}",
            desc.n_layer
        );
    }

    let cpu_fallback_dev = DeviceCapabilityDesc {
        device_index: 0,
        backend_name: "cpu".to_string(),
        device_name: "CPU".to_string(),
        total_bytes: 0,
        free_bytes: 0,
        existing_reserved_bytes: 0,
        vram_margin_bytes: 0,
        uma: true,
        arena_packing: false,
        supports_layer_kernels: false,
        supports_head_kernels: false,
        supports_gpu_argmax: false,
    };

    ensure!(
        !(req.force_cpu && req.output_head_policy == OutputHeadPolicy::Gpu),
        "conflicting placement configuration: --layer-placement cpu cannot be combined with --output-head gpu (use --layer-placement mixed --gpu-layers 0 --output-head gpu)"
    );
    ensure!(
        !(req.require_full_gpu && req.output_head_policy == OutputHeadPolicy::Cpu),
        "conflicting placement configuration: --layer-placement gpu requires GPU head when --output-head cpu is forbidden"
    );

    if req.force_cpu || (req.manual_gpu_layers == Some(0) && req.output_head_policy != OutputHeadPolicy::Gpu) {
        let d = dev.unwrap_or(&cpu_fallback_dev);
        let mut plan = evaluate_prefix_placement(desc, d, req, 0, false)?;
        if req.force_cpu {
            plan.fallback_reason = Some("explicit CPU-only placement requested".to_string());
        }
        return Ok(plan);
    }

    let head_mandatory_gpu = req.output_head_policy == OutputHeadPolicy::Gpu;
    let head_forced_cpu = req.output_head_policy == OutputHeadPolicy::Cpu;

    let Some(dev) = dev else {
        ensure!(
            !req.require_full_gpu && !req.strict_manual && !head_mandatory_gpu,
            "GPU placement or --output-head gpu requested, but no GPU backend is open"
        );
        let mut plan = evaluate_prefix_placement(desc, &cpu_fallback_dev, req, 0, false)?;
        plan.fallback_reason = Some("no GPU backend available".to_string());
        return Ok(plan);
    };

    if req.reject_software_adapter && dev.is_software_adapter() {
        ensure!(
            !req.require_full_gpu && !req.strict_manual && !head_mandatory_gpu,
            "refusing required GPU placement on software Vulkan adapter '{}'",
            dev.device_name
        );
        let mut plan = evaluate_prefix_placement(desc, dev, req, 0, false)?;
        plan.fallback_reason = Some(format!(
            "software Vulkan adapter '{}' rejected for GPU acceleration",
            dev.device_name
        ));
        return Ok(plan);
    }

    let cap_layers = req.manual_gpu_layers.unwrap_or(desc.n_layer);

    // === Mandatory GPU output head (`--output-head gpu`) ===
    // Reserve sufficient GPU memory for the output head FIRST, then fit as many transformer layers
    // as permitted by `cap_layers` and remaining budget. Never silently fall back to CPU head.
    if head_mandatory_gpu {
        ensure!(
            dev.supports_head_kernels,
            "backend '{}' ({}) lacks required GPU output-head kernels for '{}'",
            dev.backend_name,
            dev.device_name,
            desc.arch
        );
        ensure!(
            desc.head.support.allows_gpu(),
            "model '{}' output head does not support GPU execution",
            desc.arch
        );
        if cap_layers == 0 {
            return evaluate_prefix_placement(desc, dev, req, 0, true);
        }
        if !dev.supports_layer_kernels {
            ensure!(
                !req.require_full_gpu && !req.strict_manual,
                "backend '{}' ({}) lacks required layer kernels for '{}' ({cap_layers} GPU layers requested)",
                dev.backend_name,
                dev.device_name,
                desc.arch
            );
            let mut plan = evaluate_prefix_placement(desc, dev, req, 0, true)?;
            plan.fallback_reason = Some(format!(
                "backend '{}' lacks full-layer GPU kernels for '{}'; running CPU layers with GPU output head",
                dev.backend_name, desc.arch
            ));
            return Ok(plan);
        }
        if req.require_full_gpu {
            return evaluate_prefix_placement(desc, dev, req, desc.n_layer, true);
        }
        if req.strict_manual
            && let Some(target) = req.manual_gpu_layers
        {
            return evaluate_prefix_placement(desc, dev, req, target, true);
        }
        let mut last_err = None;
        for k in (0..=cap_layers).rev() {
            match evaluate_prefix_placement(desc, dev, req, k, true) {
                Ok(mut plan) => {
                    if k < cap_layers {
                        plan.fallback_reason = Some(format!(
                            "clamped GPU layers from {cap_layers} to {k} while preserving mandatory GPU output head"
                        ));
                    }
                    return Ok(plan);
                }
                Err(e) => {
                    if last_err.is_none() {
                        last_err = Some(e);
                    }
                }
            }
        }
        return Err(last_err.unwrap_or_else(|| {
            anyhow::anyhow!("mandatory --output-head gpu does not fit within GPU memory budget")
        }));
    }

    if !dev.supports_layer_kernels {
        ensure!(
            !req.require_full_gpu && !req.strict_manual,
            "backend '{}' ({}) lacks required layer kernels for '{}'",
            dev.backend_name,
            dev.device_name,
            desc.arch
        );
        let mut plan = evaluate_prefix_placement(desc, dev, req, 0, false)?;
        plan.fallback_reason = Some(format!(
            "backend '{}' lacks full-layer GPU kernels for '{}'",
            dev.backend_name, desc.arch
        ));
        return Ok(plan);
    }

    // 1. Try FullGpu (all layers + GPU head, 0 device transitions) whenever cap_layers == n_layer
    //    and CPU head was not explicitly forced.
    if !head_forced_cpu && cap_layers == desc.n_layer && desc.head.support.allows_gpu() && dev.supports_head_kernels {
        match evaluate_prefix_placement(desc, dev, req, desc.n_layer, true) {
            Ok(plan) => return Ok(plan),
            Err(e) if req.require_full_gpu => return Err(e),
            Err(_) => {}
        }
    } else if req.require_full_gpu {
        anyhow::bail!(
            "full GPU residency required, but manual_gpu_layers={:?} or head GPU support={} prevents it",
            req.manual_gpu_layers,
            desc.head.support.allows_gpu() && dev.supports_head_kernels
        );
    }

    // 2. If manual_gpu_layers is strict, evaluate that exact prefix with CPU head.
    if req.strict_manual
        && let Some(target) = req.manual_gpu_layers
    {
        return evaluate_prefix_placement(desc, dev, req, target, false);
    }

    // 3. When mixed CPU/GPU execution is disallowed, fall back cleanly to CpuOnly.
    if !req.allow_mixed {
        let mut plan = evaluate_prefix_placement(desc, dev, req, 0, false)?;
        plan.fallback_reason =
            Some("full GPU residency exceeded budget and mixed execution is disabled".to_string());
        return Ok(plan);
    }

    // 4. Search highest fitting contiguous GPU prefix `k` in `1..=cap_layers` with CPU head
    //    (keeps segments strictly contiguous: `[0..k on GPU] -> [k..N + head on CPU]`, 1 transition).
    let mut last_err = None;
    for k in (1..=cap_layers).rev() {
        match evaluate_prefix_placement(desc, dev, req, k, false) {
            Ok(mut plan) => {
                if k < cap_layers {
                    plan.fallback_reason = Some(format!(
                        "clamped GPU layers from {cap_layers} to {k} to fit device memory budget"
                    ));
                }
                return Ok(plan);
            }
            Err(e) => {
                if last_err.is_none() {
                    last_err = Some(e);
                }
            }
        }
    }

    let mut cpu_plan = evaluate_prefix_placement(desc, dev, req, 0, false)?;
    cpu_plan.fallback_reason = Some(match last_err {
        Some(e) => format!("no GPU layer prefix fits within budget ({e})"),
        None => "0 GPU layers requested".to_string(),
    });
    Ok(cpu_plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_arena::layer_desc::{
        DeviceSupport, HeadResourceDesc, LayerOwnership, LayerResourceDesc, LayerTensorSpec,
    };

    fn make_synthetic_desc(n_layer: usize, layer_weight_bytes: usize, shared_head: bool) -> ModelPlacementDesc {
        let mut layers = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            layers.push(LayerResourceDesc {
                layer_index: il,
                phys_layer: il,
                tensors: vec![LayerTensorSpec::new(
                    if shared_head && il == 0 { Some(0xDEAD_BEEF) } else { None },
                    layer_weight_bytes,
                    layer_weight_bytes,
                    false,
                )],
                aux_device_bytes: 0,
                kv_device_bytes: 1 << 20,
                kv_host_bytes: 0,
                cpu_kv_bytes: 2 << 20,
                saved_state_bytes: 0,
                scratch_peak_bytes: 4 << 20,
                staging_peak_bytes: 0,
                support: DeviceSupport::CpuAndGpu,
                ownership: LayerOwnership::ExclusiveModel,
            });
        }
        ModelPlacementDesc {
            arch: "synthetic".to_string(),
            n_layer,
            n_embd: 128,
            ctx: 256,
            chunk: 32,
            fixed_scratch_bytes: 4 << 20,
            fixed_aux_bytes: 0,
            owned_host_only_bytes: 0,
            layers,
            head: HeadResourceDesc {
                tensors: vec![LayerTensorSpec::new(
                    if shared_head { Some(0xDEAD_BEEF) } else { None },
                    layer_weight_bytes,
                    layer_weight_bytes,
                    false,
                )],
                weight_quant: "F32".to_string(),
                norm_device_bytes: 512,
                hidden_input_bytes: 512,
                argmax_bytes: 256,
                aux_device_bytes: 0,
                logits_scratch_bytes: 1 << 20,
                support: DeviceSupport::CpuAndGpu,
                ownership: if shared_head {
                    LayerOwnership::TiedWithEmbedding
                } else {
                    LayerOwnership::ExclusiveModel
                },
            },
        }
    }

    fn make_dev(free_bytes: usize, name: &str, uma: bool) -> DeviceCapabilityDesc {
        DeviceCapabilityDesc {
            device_index: 0,
            backend_name: "vulkan".to_string(),
            device_name: name.to_string(),
            total_bytes: free_bytes,
            free_bytes,
            existing_reserved_bytes: 0,
            vram_margin_bytes: 4 << 20,
            uma,
            arena_packing: false,
            supports_layer_kernels: true,
            supports_head_kernels: true,
            supports_gpu_argmax: true,
        }
    }

    #[test]
    fn expert_reservation_is_protected_contiguous_and_segmented() {
        let desc = make_synthetic_desc(4, 16 << 20, false); // 4 layers * (16 MiB w + 1 MiB KV) + 4 MiB scratch
        let dev = make_dev(128 << 20, "Intel(R) Iris(R) Xe Graphics", false);

        let mut base_req = PlacementRequest::adaptive_default();
        base_req.artificial_budget_bytes = Some(128 << 20);

        // 1. No expert reservation: zero expert overhead, all 4 layers + head fit (80 MiB w + 4 MiB KV + 5 MiB scr + 4 MiB margin = 93 MiB <= 128 MiB).
        let plan_none = plan_layer_placement(&desc, Some(&dev), &base_req).unwrap();
        assert_eq!(plan_none.gpu_layers, 4);
        assert_eq!(plan_none.planned_budget.expert_cache_bytes, 0);
        assert_eq!(plan_none.planned_budget.expert_metadata_bytes, 0);
        assert_eq!(plan_none.planned_budget.expert_segment_slack_bytes, 0);

        // 2. Contiguous expert reservation protecting 64 MiB: leaves 128 - 4 margin - 64 expert = 60 MiB.
        //    3 layers need 3*17 + 4 = 55 MiB <= 60 MiB; 4 layers need 68 + 4 = 72 MiB > 60 MiB.
        let mut req_contig = base_req.clone();
        req_contig.expert_reservation = Some(ExpertBudgetReservation::contiguous(64 << 20, 64 << 20, 1 << 20));
        let plan_contig = plan_layer_placement(&desc, Some(&dev), &req_contig).unwrap();
        assert_eq!(plan_contig.gpu_layers, 3);
        assert_eq!(plan_contig.planned_budget.expert_cache_bytes, 64 << 20);
        assert_eq!(plan_contig.planned_budget.strategy, StorageStrategy::Contiguous);

        // 3. Segmented expert reservation with non-zero segment slack (8 MiB) + metadata (2 MiB) + 64 MiB cache = 74 MiB protected.
        //    Remaining = 128 - 4 - 74 = 50 MiB -> 2 layers (34 + 4 = 38 MiB) fit; 3 layers (55 MiB) do not.
        let mut req_seg = base_req.clone();
        req_seg.expert_reservation = Some(
            ExpertBudgetReservation::segmented(64 << 20, 64 << 20, 8 << 20, 2 << 20, 1 << 20).unwrap(),
        );
        let plan_seg = plan_layer_placement(&desc, Some(&dev), &req_seg).unwrap();
        assert_eq!(plan_seg.gpu_layers, 2);
        assert_eq!(plan_seg.planned_budget.expert_cache_bytes, 64 << 20);
        assert_eq!(plan_seg.planned_budget.expert_metadata_bytes, 2 << 20);
        assert_eq!(plan_seg.planned_budget.expert_segment_slack_bytes, 8 << 20);
        assert_eq!(plan_seg.planned_budget.strategy, StorageStrategy::Segmented);

        // 4. Insufficient remaining capacity (expert reservation consumes almost all VRAM): falls back to 0 GPU layers.
        let mut req_tight = base_req;
        req_tight.expert_reservation = Some(
            ExpertBudgetReservation::segmented(116 << 20, 116 << 20, 2 << 20, 2 << 20, 1 << 20).unwrap(),
        );
        let plan_tight = plan_layer_placement(&desc, Some(&dev), &req_tight).unwrap();
        assert_eq!(plan_tight.gpu_layers, 0);
        assert_eq!(plan_tight.mode, ExecutionMode::CpuOnly);
    }

    #[test]
    fn software_adapter_rejected_and_shared_alloc_key_counted_once() {
        let desc = make_synthetic_desc(2, 16 << 20, true);
        let sw_dev = make_dev(256 << 20, "llvmpipe (LLVM 19.1.0, 256 bits)", true);
        let mut req_strict = PlacementRequest::adaptive_default();
        req_strict.require_full_gpu = true;
        assert!(plan_layer_placement(&desc, Some(&sw_dev), &req_strict).is_err());

        let plan_sw_adapt = plan_layer_placement(&desc, Some(&sw_dev), &PlacementRequest::adaptive_default()).unwrap();
        assert_eq!(plan_sw_adapt.gpu_layers, 0);
        assert!(plan_sw_adapt.fallback_reason.as_deref().unwrap_or("").contains("software Vulkan adapter"));

        // Shared alloc_key between layer 0 and output.weight must be counted once (32 MiB total, not 48 MiB).
        let hw_dev = make_dev(256 << 20, "Intel(R) Iris(R) Xe Graphics", false);
        let plan_hw = plan_layer_placement(&desc, Some(&hw_dev), &PlacementRequest::adaptive_default()).unwrap();
        assert_eq!(plan_hw.gpu_layers, 2);
        assert!(plan_hw.head_device.is_gpu());
        assert_eq!(plan_hw.planned_weight_bytes, 32 << 20);
    }

    #[test]
    fn independent_output_head_policies_and_head_only_capability() {
        let desc = make_synthetic_desc(4, 16 << 20, false);
        let dev = make_dev(256 << 20, "Intel(R) Iris(R) Xe Graphics", false);

        // 1. Conflicting --layer-placement cpu + --output-head gpu must fail explicitly.
        let mut conflict = PlacementRequest::adaptive_default();
        conflict.force_cpu = true;
        conflict.output_head_policy = OutputHeadPolicy::Gpu;
        assert!(plan_layer_placement(&desc, Some(&dev), &conflict).is_err());

        // 2. 0 GPU layers + GPU output head: valid MixedCpuGpu with 0 KV and 1 device transition.
        let mut head_only = PlacementRequest::adaptive_default();
        head_only.manual_gpu_layers = Some(0);
        head_only.output_head_policy = OutputHeadPolicy::Gpu;
        let p0g = plan_layer_placement(&desc, Some(&dev), &head_only).unwrap();
        assert_eq!(p0g.gpu_layers, 0);
        assert_eq!(p0g.cpu_layers, 4);
        assert!(p0g.head_device.is_gpu());
        assert_eq!(p0g.mode, ExecutionMode::MixedCpuGpu);
        assert_eq!(p0g.planned_kv_device_bytes, 0);
        assert_eq!(p0g.device_transitions(), 1);

        // 3. Backend with head kernels ONLY (`supports_layer_kernels = false`) must still allow (0, GPU).
        let mut head_only_dev = dev.clone();
        head_only_dev.supports_layer_kernels = false;
        head_only_dev.supports_head_kernels = true;
        let mut adapt_gpu_head = PlacementRequest::adaptive_default();
        adapt_gpu_head.output_head_policy = OutputHeadPolicy::Gpu;
        let p_cap = plan_layer_placement(&desc, Some(&head_only_dev), &adapt_gpu_head).unwrap();
        assert_eq!(p_cap.gpu_layers, 0);
        assert!(p_cap.head_device.is_gpu());

        // 4. All GPU layers + forced CPU head: MixedCpuGpu with 1 transition.
        let mut all_cpu_head = PlacementRequest::adaptive_default();
        all_cpu_head.manual_gpu_layers = Some(4);
        all_cpu_head.strict_manual = true;
        all_cpu_head.output_head_policy = OutputHeadPolicy::Cpu;
        let p4c = plan_layer_placement(&desc, Some(&dev), &all_cpu_head).unwrap();
        assert_eq!(p4c.gpu_layers, 4);
        assert!(!p4c.head_device.is_gpu());
        assert_eq!(p4c.mode, ExecutionMode::MixedCpuGpu);
        assert_eq!(p4c.device_transitions(), 1);

        // 5. Partial GPU layers + GPU head: 2 transitions (GPU->CPU and CPU->GPU).
        let mut part_gpu_head = PlacementRequest::adaptive_default();
        part_gpu_head.manual_gpu_layers = Some(2);
        part_gpu_head.strict_manual = true;
        part_gpu_head.output_head_policy = OutputHeadPolicy::Gpu;
        let p2g = plan_layer_placement(&desc, Some(&dev), &part_gpu_head).unwrap();
        assert_eq!(p2g.gpu_layers, 2);
        assert!(p2g.head_device.is_gpu());
        assert_eq!(p2g.device_transitions(), 2);

        // 6. Mandatory GPU head reserves head first; fails closed when budget < head requirement.
        let mut tight_gpu_head = PlacementRequest::adaptive_default();
        tight_gpu_head.output_head_policy = OutputHeadPolicy::Gpu;
        tight_gpu_head.artificial_budget_bytes = Some(10 << 20); // head needs >17 MiB
        assert!(plan_layer_placement(&desc, Some(&dev), &tight_gpu_head).is_err());
    }
}
