//! Conservative deterministic adaptive placement policy, opt-in runtime controls, and diagnostics.
//!
//! Keeps `--resident-layers` and `--weight-stream` owned exclusively by Dense Streaming while
//! providing minimal opt-in controls (`--layer-placement`, `--gpu-layers`, `--gpu-budget-mb`,
//! `--placement-diag` and matching `STRATA_*` environment variables) for complete-layer placement.

use std::sync::{LazyLock, Mutex};

use anyhow::{bail, Context, Result};

use super::layer_desc::{DeviceCapabilityDesc, ModelPlacementDesc};
use super::layer_placement::{plan_layer_placement, ExecutionMode, LayerPlacementPlan, PlacementRequest};
use super::migration::{MigrationDirection, MigrationRecord};

/// Opt-in complete-layer placement strategy (`--layer-placement` / `STRATA_LAYER_PLACEMENT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlacementStrategy {
    /// Force all layers onto the CPU (`0` GPU layers).
    Cpu,
    /// Require full GPU residency (`n_layer` GPU layers + GPU head; fail closed if budget exceeded).
    Gpu,
    /// Mixed complete-layer GPU prefix + CPU tail (uses `--gpu-layers` cap or maximum fitting prefix).
    Mixed,
    /// Conservative deterministic automatic placement accounting for memory, `ctx`/KV growth, and UMA.
    Adaptive,
}

impl PlacementStrategy {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "cpu" | "cpu-only" | "cpu_only" => Ok(Self::Cpu),
            "gpu" | "full" | "full-gpu" | "full_gpu" => Ok(Self::Gpu),
            "mixed" | "hybrid" => Ok(Self::Mixed),
            "adaptive" | "auto" => Ok(Self::Adaptive),
            other => bail!(
                "unsupported --layer-placement {other:?} (expected cpu, gpu, mixed, or adaptive)"
            ),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
            Self::Mixed => "mixed",
            Self::Adaptive => "adaptive",
        }
    }
}

/// Opt-in independent output projection (`lm_head`) placement policy (`--output-head` / `STRATA_OUTPUT_HEAD`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputHeadPolicy {
    /// Conservative automatic policy: GPU head when full GPU residency fits, else CPU head.
    #[default]
    Auto,
    /// Force final output projection onto CPU regardless of GPU transformer layer count.
    Cpu,
    /// Require final output projection on GPU regardless of GPU transformer layer count (including 0 GPU layers).
    Gpu,
}

impl OutputHeadPolicy {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" => Ok(Self::Cpu),
            "gpu" => Ok(Self::Gpu),
            other => bail!("unsupported --output-head {other:?} (expected auto, cpu, or gpu)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::Gpu => "gpu",
        }
    }
}

/// Opt-in user/test controls for complete-layer placement and artificial budget testing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlacementControls {
    pub strategy: Option<PlacementStrategy>,
    pub gpu_layers: Option<usize>,
    pub gpu_budget_bytes: Option<usize>,
    pub output_head: Option<OutputHeadPolicy>,
    pub diagnostics: bool,
}

static PROCESS_CONTROLS: LazyLock<Mutex<Option<PlacementControls>>> =
    LazyLock::new(|| Mutex::new(None));

/// Install or clear process-level placement controls configured by CLI flags in `main.rs`.
pub fn set_process_placement_controls(controls: Option<PlacementControls>) {
    *PROCESS_CONTROLS
        .lock()
        .unwrap_or_else(|e| e.into_inner()) = controls;
}

/// Read currently installed process-level CLI controls, merged with `STRATA_*` environment variables
/// (explicit CLI fields take precedence over environment fallbacks).
pub fn effective_placement_controls() -> Result<PlacementControls> {
    let env_c = PlacementControls::from_env()?;
    let proc_c = PROCESS_CONTROLS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    Ok(match proc_c {
        Some(p) => PlacementControls {
            strategy: p.strategy.or(env_c.strategy),
            gpu_layers: p.gpu_layers.or(env_c.gpu_layers),
            gpu_budget_bytes: p.gpu_budget_bytes.or(env_c.gpu_budget_bytes),
            output_head: p.output_head.or(env_c.output_head),
            diagnostics: p.diagnostics || env_c.diagnostics,
        },
        None => env_c,
    })
}

impl PlacementControls {
    /// Returns `true` only when the user or test explicitly opted into shared layer placement.
    /// When `false`, existing default execution paths remain 100% unchanged.
    pub fn is_active(&self) -> bool {
        self.strategy.is_some()
            || self.gpu_layers.is_some()
            || self.gpu_budget_bytes.is_some()
            || self.output_head.is_some()
    }

    pub fn resolved_output_head(&self) -> OutputHeadPolicy {
        self.output_head.unwrap_or(OutputHeadPolicy::Auto)
    }

    /// Resolve controls from environment variables:
    /// - `STRATA_LAYER_PLACEMENT=cpu|gpu|mixed|adaptive`
    /// - `STRATA_GPU_LAYERS=N`
    /// - `STRATA_GPU_BUDGET_BYTES=B` or `STRATA_GPU_BUDGET_MB=MB`
    /// - `STRATA_PLACEMENT_DIAG=1`
    pub fn from_env() -> Result<Self> {
        let strategy = match std::env::var("STRATA_LAYER_PLACEMENT") {
            Ok(v) if !v.trim().is_empty() => Some(PlacementStrategy::parse(&v)?),
            _ => None,
        };
        let gpu_layers = match std::env::var("STRATA_GPU_LAYERS") {
            Ok(v) if !v.trim().is_empty() => Some(
                v.trim()
                    .parse::<usize>()
                    .with_context(|| format!("invalid STRATA_GPU_LAYERS={v:?}"))?,
            ),
            _ => None,
        };
        let gpu_budget_bytes = match std::env::var("STRATA_GPU_BUDGET_BYTES") {
            Ok(v) if !v.trim().is_empty() => Some(
                v.trim()
                    .parse::<usize>()
                    .with_context(|| format!("invalid STRATA_GPU_BUDGET_BYTES={v:?}"))?,
            ),
            _ => match std::env::var("STRATA_GPU_BUDGET_MB") {
                Ok(v) if !v.trim().is_empty() => {
                    let mb = v
                        .trim()
                        .parse::<usize>()
                        .with_context(|| format!("invalid STRATA_GPU_BUDGET_MB={v:?}"))?;
                    Some(
                        mb.checked_shl(20)
                            .ok_or_else(|| anyhow::anyhow!("STRATA_GPU_BUDGET_MB overflow"))?,
                    )
                }
                _ => None,
            },
        };
        let output_head = match std::env::var("STRATA_OUTPUT_HEAD") {
            Ok(v) if !v.trim().is_empty() => Some(OutputHeadPolicy::parse(&v)?),
            _ => None,
        };
        let diagnostics = std::env::var("STRATA_PLACEMENT_DIAG")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE" | "yes"));
        Ok(Self {
            strategy,
            gpu_layers,
            gpu_budget_bytes,
            output_head,
            diagnostics,
        })
    }

    /// Resolved strategy when active: explicit `strategy`, else `Mixed` when `gpu_layers` is set
    /// (unless `gpu_layers == Some(0)` with CPU/Auto head -> `Cpu`, whereas `gpu_layers == Some(0)`
    /// with `OutputHeadPolicy::Gpu` -> `Mixed`), else `Adaptive`.
    pub fn resolved_strategy(&self) -> PlacementStrategy {
        if let Some(s) = self.strategy {
            return s;
        }
        if self.gpu_layers == Some(0) {
            return if self.resolved_output_head() == OutputHeadPolicy::Gpu {
                PlacementStrategy::Mixed
            } else {
                PlacementStrategy::Cpu
            };
        }
        if self.gpu_layers.is_some() {
            return PlacementStrategy::Mixed;
        }
        PlacementStrategy::Adaptive
    }

    /// Convert user controls and device characteristics into a deterministic [`PlacementRequest`].
    pub fn to_placement_request(&self, dev: Option<&DeviceCapabilityDesc>) -> PlacementRequest {
        let strat = self.resolved_strategy();
        let output_head_policy = self.resolved_output_head();
        // On UMA hosts without an artificial test budget, Adaptive policy keeps a conservative
        // working-set safety reserve (1/8 of shared pool, clamped to [128 MiB, 1536 MiB]) so
        // OS + mmap page cache + CPU worker threads never thrash swap.
        let uma_extra = match (strat, dev, self.gpu_budget_bytes) {
            (PlacementStrategy::Adaptive, Some(d), None) if d.uma && d.total_bytes > 0 => {
                (d.total_bytes / 8).clamp(128 << 20, 1536 << 20)
            }
            _ => 0,
        };
        match strat {
            PlacementStrategy::Cpu => PlacementRequest {
                force_cpu: true,
                require_full_gpu: false,
                allow_mixed: false,
                manual_gpu_layers: Some(0),
                strict_manual: false,
                artificial_budget_bytes: self.gpu_budget_bytes,
                uma_extra_reserve_bytes: 0,
                reject_software_adapter: true,
                expert_reservation: None,
                output_head_policy,
            },
            PlacementStrategy::Gpu => PlacementRequest {
                force_cpu: false,
                require_full_gpu: output_head_policy != OutputHeadPolicy::Cpu,
                allow_mixed: output_head_policy == OutputHeadPolicy::Cpu,
                manual_gpu_layers: self.gpu_layers,
                strict_manual: true,
                artificial_budget_bytes: self.gpu_budget_bytes,
                uma_extra_reserve_bytes: 0,
                reject_software_adapter: true,
                expert_reservation: None,
                output_head_policy,
            },
            PlacementStrategy::Mixed => PlacementRequest {
                force_cpu: false,
                require_full_gpu: false,
                allow_mixed: true,
                manual_gpu_layers: self.gpu_layers,
                // Explicit `--gpu-layers N` without an artificial budget cap requests exact N (or fails
                // if N cannot fit); when combined with `--gpu-budget-mb`, acts as an upper bound.
                strict_manual: self.gpu_layers.is_some() && self.gpu_budget_bytes.is_none(),
                artificial_budget_bytes: self.gpu_budget_bytes,
                uma_extra_reserve_bytes: 0,
                reject_software_adapter: true,
                expert_reservation: None,
                output_head_policy,
            },
            PlacementStrategy::Adaptive => PlacementRequest {
                force_cpu: false,
                require_full_gpu: false,
                allow_mixed: true,
                manual_gpu_layers: self.gpu_layers,
                strict_manual: false,
                artificial_budget_bytes: self.gpu_budget_bytes,
                uma_extra_reserve_bytes: uma_extra,
                reject_software_adapter: true,
                expert_reservation: None,
                output_head_policy,
            },
        }
    }
}

/// Evaluate the conservative deterministic adaptive/configured placement policy.
pub fn select_adaptive_placement(
    desc: &ModelPlacementDesc,
    dev: Option<&DeviceCapabilityDesc>,
    controls: &PlacementControls,
) -> Result<(PlacementRequest, LayerPlacementPlan)> {
    let req = controls.to_placement_request(dev);
    let plan = plan_layer_placement(desc, dev, &req)?;
    Ok((req, plan))
}

/// Runtime telemetry and diagnostic snapshot for mixed/adaptive layer placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacementDiagnostics {
    pub arch: String,
    pub strategy: PlacementStrategy,
    pub mode: ExecutionMode,
    pub backend: String,
    pub device_name: String,
    pub uma: bool,
    pub software_adapter: bool,
    pub n_layer: usize,
    pub gpu_layers: usize,
    pub cpu_layers: usize,
    pub output_head_policy: OutputHeadPolicy,
    pub head_on_gpu: bool,
    pub head_weight_quant: String,
    pub head_weight_bytes: usize,
    pub head_norm_bytes: usize,
    pub head_workspace_bytes: usize,
    pub planned_weight_bytes: usize,
    pub planned_kv_device_bytes: usize,
    pub planned_kv_host_bytes: usize,
    pub planned_cpu_tail_kv_bytes: usize,
    pub planned_scratch_bytes: usize,
    pub planned_staging_bytes: usize,
    pub planned_aux_bytes: usize,
    pub effective_reserve_bytes: usize,
    pub available_bytes: usize,
    pub artificial_budget_bytes: Option<usize>,
    pub tracked_allocated_bytes: Option<usize>,
    pub activation_transfer_bytes: u64,
    pub activation_transfers: u64,
    pub head_transfers: u64,
    pub head_hidden_transfer_bytes: u64,
    pub logits_readback_bytes: u64,
    pub argmax_readback_bytes: u64,
    pub promotions: u64,
    pub demotions: u64,
    pub head_migrations: u64,
    pub rollbacks: u64,
    pub hysteresis_suppressed: u64,
    pub fallback_reason: Option<String>,
    pub head_fallback_reason: Option<String>,
}

impl PlacementDiagnostics {
    pub fn from_plan(
        arch: &str,
        strategy: PlacementStrategy,
        dev: Option<&DeviceCapabilityDesc>,
        plan: &LayerPlacementPlan,
        tracked_allocated_bytes: Option<usize>,
    ) -> Self {
        let (backend, device_name, uma, software_adapter) = match dev {
            Some(d) => (
                d.backend_name.clone(),
                d.device_name.clone(),
                d.uma,
                d.is_software_adapter(),
            ),
            None => ("cpu".to_string(), "CPU".to_string(), true, false),
        };
        Self {
            arch: arch.to_string(),
            strategy,
            mode: plan.mode,
            backend,
            device_name,
            uma,
            software_adapter,
            n_layer: plan.n_layer,
            gpu_layers: plan.gpu_layers,
            cpu_layers: plan.cpu_layers,
            output_head_policy: plan.output_head_policy,
            head_on_gpu: plan.head_device.is_gpu(),
            head_weight_quant: plan.head_weight_quant.clone(),
            head_weight_bytes: plan.planned_head_weight_bytes,
            head_norm_bytes: plan.planned_head_norm_bytes,
            head_workspace_bytes: plan.planned_head_workspace_bytes,
            planned_weight_bytes: plan.planned_weight_bytes,
            planned_kv_device_bytes: plan.planned_kv_device_bytes,
            planned_kv_host_bytes: plan.planned_kv_host_bytes,
            planned_cpu_tail_kv_bytes: plan.planned_cpu_tail_kv_bytes,
            planned_scratch_bytes: plan.planned_scratch_bytes,
            planned_staging_bytes: plan.planned_staging_bytes,
            planned_aux_bytes: plan.planned_aux_bytes,
            effective_reserve_bytes: plan.effective_reserve_bytes,
            available_bytes: plan.planned_budget.available_bytes,
            artificial_budget_bytes: plan.artificial_budget_bytes,
            tracked_allocated_bytes,
            activation_transfer_bytes: 0,
            activation_transfers: 0,
            head_transfers: 0,
            head_hidden_transfer_bytes: 0,
            logits_readback_bytes: 0,
            argmax_readback_bytes: 0,
            promotions: 0,
            demotions: 0,
            head_migrations: 0,
            rollbacks: 0,
            hysteresis_suppressed: 0,
            fallback_reason: plan.fallback_reason.clone(),
            head_fallback_reason: plan.head_fallback_reason.clone(),
        }
    }

    pub fn update_from_plan(
        &mut self,
        plan: &LayerPlacementPlan,
        tracked_allocated_bytes: Option<usize>,
    ) {
        self.mode = plan.mode;
        self.gpu_layers = plan.gpu_layers;
        self.cpu_layers = plan.cpu_layers;
        self.output_head_policy = plan.output_head_policy;
        self.head_on_gpu = plan.head_device.is_gpu();
        self.head_weight_quant = plan.head_weight_quant.clone();
        self.head_weight_bytes = plan.planned_head_weight_bytes;
        self.head_norm_bytes = plan.planned_head_norm_bytes;
        self.head_workspace_bytes = plan.planned_head_workspace_bytes;
        self.planned_weight_bytes = plan.planned_weight_bytes;
        self.planned_kv_device_bytes = plan.planned_kv_device_bytes;
        self.planned_kv_host_bytes = plan.planned_kv_host_bytes;
        self.planned_cpu_tail_kv_bytes = plan.planned_cpu_tail_kv_bytes;
        self.planned_scratch_bytes = plan.planned_scratch_bytes;
        self.planned_staging_bytes = plan.planned_staging_bytes;
        self.planned_aux_bytes = plan.planned_aux_bytes;
        self.effective_reserve_bytes = plan.effective_reserve_bytes;
        self.available_bytes = plan.planned_budget.available_bytes;
        self.artificial_budget_bytes = plan.artificial_budget_bytes;
        self.tracked_allocated_bytes = tracked_allocated_bytes;
        if plan.fallback_reason.is_some() {
            self.fallback_reason = plan.fallback_reason.clone();
        }
        if plan.head_fallback_reason.is_some() {
            self.head_fallback_reason = plan.head_fallback_reason.clone();
        }
    }

    pub fn record_handoff(&mut self, bytes: usize) {
        if bytes > 0 {
            self.activation_transfer_bytes =
                self.activation_transfer_bytes.saturating_add(bytes as u64);
            self.activation_transfers = self.activation_transfers.saturating_add(1);
        }
    }

    pub fn record_head_hidden_transfer(&mut self, bytes: usize) {
        if bytes > 0 {
            self.head_hidden_transfer_bytes =
                self.head_hidden_transfer_bytes.saturating_add(bytes as u64);
            self.head_transfers = self.head_transfers.saturating_add(1);
            self.record_handoff(bytes);
        }
    }

    pub fn record_logits_readback(&mut self, bytes: usize) {
        if bytes > 0 {
            self.logits_readback_bytes = self.logits_readback_bytes.saturating_add(bytes as u64);
        }
    }

    pub fn record_argmax_readback(&mut self, bytes: usize) {
        if bytes > 0 {
            self.argmax_readback_bytes = self.argmax_readback_bytes.saturating_add(bytes as u64);
        }
    }

    pub fn record_migration(&mut self, rec: &MigrationRecord) {
        match rec.direction {
            MigrationDirection::Promote { .. } => {
                self.promotions = self.promotions.saturating_add(1);
            }
            MigrationDirection::Demote { .. } => {
                self.demotions = self.demotions.saturating_add(1);
            }
            MigrationDirection::NoChange { .. } => {}
        }
        if rec.head_changed {
            self.head_migrations = self.head_migrations.saturating_add(1);
        }
    }

    pub fn record_rollback(&mut self) {
        self.rollbacks = self.rollbacks.saturating_add(1);
    }

    pub fn summary_line(&self) -> String {
        let tracked = self
            .tracked_allocated_bytes
            .map_or_else(|| "n/a".to_string(), |b| format!("{:.2} MiB", b as f64 / 1048576.0));
        let budget_cap = self
            .artificial_budget_bytes
            .map_or_else(|| "live".to_string(), |b| format!("{:.2} MiB", b as f64 / 1048576.0));
        let fb = self
            .fallback_reason
            .as_deref()
            .map_or_else(String::new, |r| format!(", fallback={r:?}"));
        let hfb = self
            .head_fallback_reason
            .as_deref()
            .map_or_else(String::new, |r| format!(", head_fallback={r:?}"));
        format!(
            "placement[{}]: strategy={} mode={} device={}:{} (uma={}, sw_adapter={}) gpu_layers={}/{} cpu_layers={} output_head={} (policy={}, quant={}, head_w={:.2} MiB, head_norm={:.2} MiB, head_ws={:.2} MiB) | planned: weights={:.2} MiB kv_dev={:.2} MiB kv_cpu={:.2} MiB scratch={:.2} MiB aux={:.2} MiB reserve={:.2} MiB avail={:.2} MiB (cap={budget_cap}) | tracked={tracked} | handoff={} B ({} xfers), head_in={} B ({} xfers), logits_d2h={} B, argmax_d2h={} B | migrations: +{} -{} head={} rollbacks={} suppressed={}{fb}{hfb}",
            self.arch,
            self.strategy.as_str(),
            self.mode.as_str(),
            self.backend,
            self.device_name,
            self.uma,
            self.software_adapter,
            self.gpu_layers,
            self.n_layer,
            self.cpu_layers,
            if self.head_on_gpu { "gpu" } else { "cpu" },
            self.output_head_policy.as_str(),
            self.head_weight_quant,
            self.head_weight_bytes as f64 / 1048576.0,
            self.head_norm_bytes as f64 / 1048576.0,
            self.head_workspace_bytes as f64 / 1048576.0,
            self.planned_weight_bytes as f64 / 1048576.0,
            self.planned_kv_device_bytes as f64 / 1048576.0,
            self.planned_cpu_tail_kv_bytes as f64 / 1048576.0,
            self.planned_scratch_bytes as f64 / 1048576.0,
            self.planned_aux_bytes as f64 / 1048576.0,
            self.effective_reserve_bytes as f64 / 1048576.0,
            self.available_bytes as f64 / 1048576.0,
            self.activation_transfer_bytes,
            self.activation_transfers,
            self.head_hidden_transfer_bytes,
            self.head_transfers,
            self.logits_readback_bytes,
            self.argmax_readback_bytes,
            self.promotions,
            self.demotions,
            self.head_migrations,
            self.rollbacks,
            self.hysteresis_suppressed,
        )
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::json!({
            "arch": self.arch,
            "strategy": self.strategy.as_str(),
            "mode": self.mode.as_str(),
            "backend": self.backend,
            "device_name": self.device_name,
            "uma": self.uma,
            "software_adapter": self.software_adapter,
            "n_layer": self.n_layer,
            "gpu_layers": self.gpu_layers,
            "cpu_layers": self.cpu_layers,
            "output_head_policy": self.output_head_policy.as_str(),
            "output_head": if self.head_on_gpu { "gpu" } else { "cpu" },
            "head_on_gpu": self.head_on_gpu,
            "head_weight_quant": self.head_weight_quant,
            "head_weight_bytes": self.head_weight_bytes,
            "head_norm_bytes": self.head_norm_bytes,
            "head_workspace_bytes": self.head_workspace_bytes,
            "planned_weight_bytes": self.planned_weight_bytes,
            "planned_kv_device_bytes": self.planned_kv_device_bytes,
            "planned_kv_host_bytes": self.planned_kv_host_bytes,
            "planned_cpu_tail_kv_bytes": self.planned_cpu_tail_kv_bytes,
            "planned_scratch_bytes": self.planned_scratch_bytes,
            "planned_staging_bytes": self.planned_staging_bytes,
            "planned_aux_bytes": self.planned_aux_bytes,
            "effective_reserve_bytes": self.effective_reserve_bytes,
            "available_bytes": self.available_bytes,
            "artificial_budget_bytes": self.artificial_budget_bytes,
            "tracked_allocated_bytes": self.tracked_allocated_bytes,
            "activation_transfer_bytes": self.activation_transfer_bytes,
            "activation_transfers": self.activation_transfers,
            "head_transfers": self.head_transfers,
            "head_hidden_transfer_bytes": self.head_hidden_transfer_bytes,
            "logits_readback_bytes": self.logits_readback_bytes,
            "argmax_readback_bytes": self.argmax_readback_bytes,
            "promotions": self.promotions,
            "demotions": self.demotions,
            "head_migrations": self.head_migrations,
            "rollbacks": self.rollbacks,
            "hysteresis_suppressed": self.hysteresis_suppressed,
            "fallback_reason": self.fallback_reason,
            "head_fallback_reason": self.head_fallback_reason,
        })
    }
}
