//! Shared complete-layer GPU/CPU placement, mixed execution, and transactional layer migration
//! adapter for dense `Model` / `GpuModel` architectures (primary integration: Qwen3 Dense).
//!
//! Reuses `gpu_arena` (`ModelPlacementDesc`, `LayerPlacementPlan`, `MigrationTransaction`,
//! `MigrationHysteresis`, `PlacementControls`, `PlacementDiagnostics`), `GpuModel` for the
//! contiguous `0..gpu_layers` GPU prefix, and `Model` + `State` for the `gpu_layers..n_layer`
//! CPU tail and output projection without duplicating transformer math.

use std::collections::HashMap;

use anyhow::{bail, ensure, Context, Result};

use crate::backend::{Backend, Buf, GpuTensor, WeightUse};
use crate::config::LayerKind;
use crate::cpu_worker::TMAX;
use crate::gpu_arena::weights::{standalone_alloc_bytes, WeightArena};
use crate::gpu_arena::{
    plan_layer_placement, select_adaptive_placement, sync_ledger_to_plan, DeviceCapabilityDesc,
    DeviceLedger, DeviceSupport, HeadResourceDesc, LayerOwnership, LayerPlacementPlan,
    LayerResourceDesc, LayerTensorSpec, MigrationError, MigrationHysteresis, MigrationRecord,
    MigrationStep, MigrationTransaction, MigrationTrigger, ModelPlacementDesc,
    PlacementControls, PlacementDiagnostics, PlacementRequest, PlacementStrategy,
};
use crate::model::{CpuKvPrecision, KvBuf, LayerState, Model, State};

use super::{
    adapters, decode_sizes, f32_up, prefill, q8_prefill_bytes, upload_f32_operand, Ffn, GpuModel,
    Layer, Mixer,
};

const DENSE_ARENA_ELIGIBLE_MAX: usize = 16 << 20;

/// Fault injection hook for deterministic transactional migration rollback tests.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum QwenMigrationFault {
    WeightUpload(usize),
    KvTransfer(usize),
    SyncFail,
}

fn tensor_spec_for<'a>(name: &str, t: &crate::weights::Tensor<'a>) -> LayerTensorSpec {
    let logical = t.data.len();
    let compute = if f32_up(name, t.ty) {
        t.rows
            .saturating_mul(t.cols)
            .saturating_mul(std::mem::size_of::<f32>())
    } else {
        logical
    };
    let arena_eligible = !f32_up(name, t.ty) && compute <= DENSE_ARENA_ELIGIBLE_MAX;
    LayerTensorSpec::new(
        Some(t.data.as_ptr() as usize),
        logical,
        compute,
        arena_eligible,
    )
}

/// Validate that `m` is a dense pure-attention model supported by [`MixedGpuModel`].
pub fn ensure_dense_mixed_supported(m: &Model<'_>) -> Result<()> {
    let c = &m.cfg;
    ensure!(
        !c.is_moe(),
        "shared dense layer placement supports dense models only ('{}' is MoE; use ExpertCache)",
        c.arch
    );
    ensure!(
        c.hc_n == 0 && c.mhc_streams == 0 && c.n_embd_ple == 0,
        "shared dense layer placement does not support multi-stream HC/mHC or PLE models ('{}')",
        c.arch
    );
    ensure!(
        c.idx_top_k == 0,
        "shared dense layer placement does not support QSA sparse-indexer layers ('{}')",
        c.arch
    );
    ensure!(
        c.layers.iter().all(|&k| k == LayerKind::Attn),
        "shared dense layer placement currently requires pure attention layers ('{}' has recurrent layers)",
        c.arch
    );
    ensure!(
        c.dflash.is_none() && c.eagle3.is_none() && m.draft_model.is_none(),
        "shared dense layer placement does not combine with speculative draft models"
    );
    Ok(())
}

/// Build a [`DeviceCapabilityDesc`] snapshot from an open GPU backend for `m`.
pub fn device_capability_from_backend(
    gpu: &dyn Backend,
    device_index: usize,
    vram_margin_bytes: usize,
    m: &Model<'_>,
) -> Result<DeviceCapabilityDesc> {
    let (free_bytes, total_bytes) = gpu.mem_info()?;
    let backend_name = gpu.name().to_string();
    let device_name = gpu.device();
    let supports_quants = m.w.g.tensors.values().all(|t| {
        super::cpu_only(&t.name)
            || crate::quant::GgmlType::from_u32(t.ty)
                .is_ok_and(|ty| ty.gpu(&backend_name) || f32_up(&t.name, ty))
    });
    let out_name = if m.w.get("output.weight").is_ok() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let supports_head_kernels = m.w.g.tensors.get(out_name).is_some_and(|t| {
        crate::quant::GgmlType::from_u32(t.ty)
            .is_ok_and(|ty| ty.gpu(&backend_name) || f32_up(&t.name, ty))
    }) && m.cfg.hadamard.is_none();
    let supports_arch = m.cfg.arch != "minicpm5_moe" || backend_name == "cuda";
    Ok(DeviceCapabilityDesc {
        device_index,
        arena_packing: backend_name == "hip",
        backend_name,
        device_name,
        total_bytes,
        free_bytes,
        existing_reserved_bytes: 0,
        vram_margin_bytes,
        uma: gpu.is_uma(),
        supports_layer_kernels: supports_quants && supports_arch,
        supports_head_kernels,
        supports_gpu_argmax: supports_head_kernels,
    })
}

/// Construct an architecture-independent [`ModelPlacementDesc`] for a dense `Model` (such as Qwen3 Dense).
pub fn build_qwen3_placement_desc(
    m: &Model<'_>,
    dev_cap: Option<&DeviceCapabilityDesc>,
    ctx: usize,
    chunk: usize,
    cpu_kv: CpuKvPrecision,
) -> Result<ModelPlacementDesc> {
    ensure_dense_mixed_supported(m)?;
    let c = &m.cfg;
    let gpu_name = dev_cap.map_or("vulkan", |d| d.backend_name.as_str());
    let kvw = c.n_head_kv * c.head_dim;

    let mat_suffixes: &[&str] = if c.arch == "minicpm5_moe" {
        &[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_gate.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ]
    } else {
        &[
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ]
    };

    let mut layers = Vec::with_capacity(c.n_layer);
    for il in 0..c.n_layer {
        let phys_layer = c.phys_layer.get(il).copied().unwrap_or(il);
        let ownership = if phys_layer != il
            || c.phys_layer
                .iter()
                .enumerate()
                .any(|(jl, &p)| jl != il && p == phys_layer)
        {
            LayerOwnership::SharedPhysicalBlock(phys_layer)
        } else {
            LayerOwnership::ExclusiveModel
        };

        let mut tensors = Vec::with_capacity(mat_suffixes.len());
        for &suf in mat_suffixes {
            let full_name = format!("blk.{il}.{suf}");
            let t = m.w.layer(il, suf)?;
            tensors.push(tensor_spec_for(&full_name, &t));
        }

        let mut aux_bytes = 0usize;
        for suf in ["attn_norm.weight", "post_attention_norm.weight"] {
            let t = m.w.layer(il, suf)?;
            aux_bytes = aux_bytes.saturating_add(standalone_alloc_bytes(
                t.rows * t.cols * std::mem::size_of::<f32>(),
                gpu_name,
            ));
        }
        if c.arch != "minicpm5_moe" {
            for suf in ["attn_q_norm.weight", "attn_k_norm.weight"] {
                let t = m.w.layer(il, suf)?;
                aux_bytes = aux_bytes.saturating_add(standalone_alloc_bytes(
                    t.rows * t.cols * std::mem::size_of::<f32>(),
                    gpu_name,
                ));
            }
        }
        if c.attn_sinks {
            let t = m.w.layer(il, "attn_sinks.weight")?;
            aux_bytes = aux_bytes.saturating_add(standalone_alloc_bytes(
                t.rows * t.cols * std::mem::size_of::<f32>(),
                gpu_name,
            ));
        }

        let kv_half_bytes = standalone_alloc_bytes(ctx * kvw * 2, gpu_name);
        let kv_device_bytes = kv_half_bytes.saturating_mul(2);

        let is_swa = c.swa.get(il).copied().unwrap_or(false) && c.n_swa > 0;
        let cpu_rows = if is_swa { c.n_swa.min(ctx) } else { ctx };
        let cpu_kv_bytes = 2 * cpu_rows * kvw * cpu_kv.elem_bytes();

        layers.push(LayerResourceDesc {
            layer_index: il,
            phys_layer,
            tensors,
            aux_device_bytes: aux_bytes,
            kv_device_bytes,
            kv_host_bytes: 0,
            cpu_kv_bytes,
            saved_state_bytes: 0,
            scratch_peak_bytes: 0,
            staging_peak_bytes: 0,
            support: DeviceSupport::CpuAndGpu,
            ownership,
        });
    }

    let emb_t = m.w.get("token_embd.weight")?;
    let (out_name, out_t, head_ownership) = match m.w.get("output.weight") {
        Ok(t) => {
            let tied = std::ptr::eq(t.data.as_ptr(), emb_t.data.as_ptr());
            (
                "output.weight",
                t,
                if tied {
                    LayerOwnership::TiedWithEmbedding
                } else {
                    LayerOwnership::ExclusiveModel
                },
            )
        }
        Err(_) => (
            "token_embd.weight",
            emb_t,
            LayerOwnership::TiedWithEmbedding,
        ),
    };
    let out_norm_t = m.w.get("output_norm.weight")?;
    let norm_device_bytes = standalone_alloc_bytes(
        out_norm_t.rows * out_norm_t.cols * std::mem::size_of::<f32>(),
        gpu_name,
    );
    let hidden_input_bytes = standalone_alloc_bytes(c.n_embd * 4, gpu_name)
        .saturating_add(standalone_alloc_bytes(c.n_embd * 4, gpu_name));
    let hq_aux_bytes = standalone_alloc_bytes(c.n_embd.div_ceil(32) * 36, gpu_name);
    let argmax_bytes = standalone_alloc_bytes(4, gpu_name);
    let logits_scratch_bytes = standalone_alloc_bytes(c.n_vocab * 4, gpu_name);
    let head = HeadResourceDesc {
        tensors: vec![tensor_spec_for(out_name, &out_t)],
        weight_quant: format!("{:?}", out_t.ty),
        norm_device_bytes,
        hidden_input_bytes,
        argmax_bytes,
        aux_device_bytes: hq_aux_bytes,
        logits_scratch_bytes,
        support: if m.cfg.hadamard.is_none() {
            DeviceSupport::CpuAndGpu
        } else {
            DeviceSupport::CpuOnly
        },
        ownership: head_ownership,
    };

    let pf_chunk = chunk.min(ctx);
    let fixed_scratch_bytes = if pf_chunk > 0 {
        standalone_alloc_bytes(prefill::Scratch::bytes_for(m, pf_chunk), gpu_name)
            .saturating_add(standalone_alloc_bytes(q8_prefill_bytes(c, pf_chunk), gpu_name))
    } else {
        0
    };

    let mut fixed_aux_bytes = 0usize;
    for (_, n) in decode_sizes(c, 1, false) {
        if n > 0 {
            fixed_aux_bytes = fixed_aux_bytes
                .saturating_add(standalone_alloc_bytes(TMAX * n * 4, gpu_name));
        }
    }
    for bytes in [
        TMAX * c.n_embd * 4,  // x
        TMAX * c.n_vocab * 4, // logits
        TMAX * 4,             // ids
        TMAX * 4,             // amax
        TMAX * 4,             // slots
        2 * TMAX * 4,         // step_buf
        2 * 4,                // ple_step
        2 * TMAX * 4,         // rope_buf
        8 * 4,                // gpu_mrope
    ] {
        fixed_aux_bytes =
            fixed_aux_bytes.saturating_add(standalone_alloc_bytes(bytes, gpu_name));
    }
    if let Some(r) = &c.hadamard {
        let extra_w = if r.dense {
            super::dense_hadamard_extra_width(c)?
        } else {
            c.n_embd
        };
        fixed_aux_bytes = fixed_aux_bytes
            .saturating_add(standalone_alloc_bytes(
                TMAX * extra_w.max(c.n_embd) * 4,
                gpu_name,
            ))
            .saturating_add(standalone_alloc_bytes(c.n_embd * 4, gpu_name))
            .saturating_add(standalone_alloc_bytes(c.n_ff * 4, gpu_name))
            .saturating_add(standalone_alloc_bytes(extra_w * 4, gpu_name));
    }

    Ok(ModelPlacementDesc {
        arch: c.arch.clone(),
        n_layer: c.n_layer,
        n_embd: c.n_embd,
        ctx,
        chunk: pf_chunk,
        fixed_scratch_bytes,
        fixed_aux_bytes,
        owned_host_only_bytes: m.ram_estimate(),
        layers,
        head,
    })
}

/// Independently resident GPU output head (`output_norm` + `output.weight` + 1-row workspace)
/// used when `head_on_gpu == true` and `gpu_layers < n_layer` (including `gpu_layers == 0`).
/// Allocates zero GPU transformer layers and zero GPU KV caches.
struct StandaloneGpuHead {
    output_norm: GpuTensor,
    output: GpuTensor,
    x_buf: Buf,
    h_buf: Buf,
    hq_buf: Option<Buf>,
    logits: Buf,
    amax: Buf,
    allocated_bytes: usize,
}

impl StandaloneGpuHead {
    fn load(m: &Model<'_>, gpu: &dyn Backend) -> Result<Self> {
        let c = &m.cfg;
        ensure!(
            m.cfg.hadamard.is_none(),
            "independent GPU output head does not yet support Hadamard-rotated heads"
        );
        ensure!(
            m.loras.is_empty(),
            "independent GPU output head does not yet support runtime output LoRA adapters"
        );
        let gpu_name = gpu.name();
        let norm_t = m.w.get("output_norm.weight")?;
        let arena = WeightArena::new(gpu);
        let output_norm = upload_f32_operand(gpu, &arena, &norm_t)?;
        let (out_name, out_t) = match m.w.get("output.weight") {
            Ok(t) => ("output.weight", t),
            Err(_) => ("token_embd.weight", m.w.get("token_embd.weight")?),
        };
        let output = gpu
            .upload(&out_t)
            .with_context(|| format!("failed uploading {out_name} for independent GPU output head"))?;

        let x_buf = gpu.alloc(c.n_embd * 4)?;
        let h_buf = gpu.alloc(c.n_embd * 4)?;
        let use_xq = gpu.gemv_input(output.ty) == crate::backend::GemvInput::Q8_32;
        let hq_buf = if use_xq {
            Some(gpu.alloc(c.n_embd.div_ceil(32) * 36)?)
        } else {
            None
        };
        let logits = gpu.alloc(c.n_vocab * 4)?;
        let amax = gpu.alloc(4)?;

        let mut allocated_bytes = standalone_alloc_bytes(output_norm.bytes(), gpu_name)
            .saturating_add(standalone_alloc_bytes(output.bytes(), gpu_name))
            .saturating_add(standalone_alloc_bytes(x_buf.len(), gpu_name))
            .saturating_add(standalone_alloc_bytes(h_buf.len(), gpu_name))
            .saturating_add(standalone_alloc_bytes(logits.len(), gpu_name))
            .saturating_add(standalone_alloc_bytes(amax.len(), gpu_name));
        if let Some(ref hq) = hq_buf {
            allocated_bytes = allocated_bytes.saturating_add(standalone_alloc_bytes(hq.len(), gpu_name));
        }

        Ok(Self {
            output_norm,
            output,
            x_buf,
            h_buf,
            hq_buf,
            logits,
            amax,
            allocated_bytes,
        })
    }

    fn run_projection(&self, gpu: &dyn Backend, m: &Model<'_>, x: &[f32]) -> Result<()> {
        let c = &m.cfg;
        let ne = c.n_embd;
        ensure!(x.len() == ne, "hidden width mismatch ({} != {ne})", x.len());
        gpu.put(x, &self.x_buf, 0)?;
        let hq = self.hq_buf.as_ref().map_or(0, Buf::addr);
        gpu.rms_norm_q(
            self.x_buf.addr(),
            ne,
            self.output_norm.ptr,
            self.h_buf.addr(),
            ne,
            ne,
            1,
            c.eps,
            hq,
            0,
        )?;
        gpu.gemvq(
            &self.output,
            self.h_buf.addr(),
            ne,
            hq,
            self.logits.addr(),
            c.n_vocab,
            1,
        )?;
        Ok(())
    }

    fn project_logits(&self, gpu: &dyn Backend, m: &Model<'_>, x: &[f32]) -> Result<Vec<f32>> {
        self.run_projection(gpu, m, x)?;
        gpu.get::<f32>(&self.logits, 0, m.cfg.n_vocab)
    }

    fn project_greedy(&self, gpu: &dyn Backend, m: &Model<'_>, x: &[f32]) -> Result<u32> {
        self.run_projection(gpu, m, x)?;
        gpu.argmax_rows(self.logits.addr(), m.cfg.n_vocab, 1, self.amax.addr())?;
        let id = gpu.get::<u32>(&self.amax, 0, 1)?;
        Ok(id[0])
    }
}

/// Complete-layer mixed CPU/GPU execution and transactional migration engine for dense `Model`s.
pub struct MixedGpuModel<'a> {
    m: &'a Model<'a>,
    gpu_part: Option<Box<GpuModel<'a>>>,
    standalone_head: Option<StandaloneGpuHead>,
    idle_gpu: Option<Box<dyn Backend>>,
    reopen_spec: Option<(Option<String>, usize)>,
    cpu_state: State,
    ctx: usize,
    chunk: usize,
    short: usize,
    vram_margin: usize,
    desc: ModelPlacementDesc,
    dev_cap: Option<DeviceCapabilityDesc>,
    controls: PlacementControls,
    req: PlacementRequest,
    plan: LayerPlacementPlan,
    ledger: DeviceLedger,
    hysteresis: MigrationHysteresis,
    diag: PlacementDiagnostics,
    history: Vec<MigrationRecord>,
    poisoned: bool,
    #[cfg(test)]
    migration_fault: Option<QwenMigrationFault>,
}

impl<'a> MixedGpuModel<'a> {
    /// Initialize a `MixedGpuModel` using the shared placement planner and opt-in [`PlacementControls`].
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        m: &'a Model<'a>,
        mut gpu: Option<Box<dyn Backend>>,
        reopen_spec: Option<(Option<String>, usize)>,
        ctx: usize,
        chunk: usize,
        short: usize,
        vram_margin: usize,
        cpu_kv: CpuKvPrecision,
        controls: PlacementControls,
    ) -> Result<Self> {
        ensure_dense_mixed_supported(m)?;
        ensure!(ctx > 0, "context length must be positive");
        if gpu.is_some() {
            ensure!(
                crate::cuda::kv_k_mode() == 0 && crate::cuda::kv_v_mode() == 0,
                "mixed/adaptive GPU layer placement requires symmetric f16 KV cache (--kv f16)"
            );
            ensure!(
                !(0..m.cfg.n_layer).any(crate::host_attn::on_host),
                "mixed/adaptive GPU layer placement cannot be combined with --kv-host"
            );
            ensure!(
                !crate::kv_stream::enabled(),
                "mixed/adaptive GPU layer placement cannot be combined with --kv-stream"
            );
        }

        let dev_cap = match gpu.as_deref() {
            Some(g) => Some(device_capability_from_backend(g, 0, vram_margin, m)?),
            None => None,
        };
        let desc = build_qwen3_placement_desc(m, dev_cap.as_ref(), ctx, chunk, cpu_kv)?;
        let (req, plan) = select_adaptive_placement(&desc, dev_cap.as_ref(), &controls)?;

        let (total_vram, free_vram, uma) = dev_cap
            .as_ref()
            .map_or((0, 0, true), |dc| (dc.total_bytes, dc.free_bytes, dc.uma));
        let mut ledger = DeviceLedger::new(
            total_vram,
            free_vram,
            plan.effective_reserve_bytes,
            uma,
            plan.planned_budget.strategy,
        );
        sync_ledger_to_plan(&mut ledger, &plan);

        let mut tracked_allocated = None;
        let mut standalone_head = None;
        let gpu_part = if plan.gpu_layers > 0 {
            let g = gpu
                .take()
                .context("internal error: planner selected GPU layers without an open backend")?;
            let free_before = g.mem_info().ok().map(|(f, _)| f);
            let mut gp = GpuModel::load_part_snap(
                m,
                g,
                ctx,
                chunk,
                vram_margin,
                0,
                0..plan.gpu_layers,
                1,
                None,
                false,
            )?;
            if plan.gpu_layers == m.cfg.n_layer && !plan.head_device.is_gpu() {
                gp.gpu.sync()?;
                gp.output = None;
                gp.output_norm = None;
                gp.gpu.sync_freed()?;
            } else if plan.gpu_layers < m.cfg.n_layer && plan.head_device.is_gpu() {
                standalone_head = Some(StandaloneGpuHead::load(m, gp.gpu.as_ref())?);
            }
            gp.short = short;
            if let (Some(f0), Ok((f1, _))) = (free_before, gp.gpu.mem_info()) {
                tracked_allocated = Some(f0.saturating_sub(f1));
            }
            Some(Box::new(gp))
        } else {
            if plan.head_device.is_gpu() {
                let g = gpu
                    .as_deref()
                    .context("internal error: planner selected GPU output head without an open backend")?;
                let sh = StandaloneGpuHead::load(m, g)?;
                tracked_allocated = Some(sh.allocated_bytes);
                standalone_head = Some(sh);
            }
            None
        };

        let strategy = controls.resolved_strategy();
        let diag = PlacementDiagnostics::from_plan(
            &m.cfg.arch,
            strategy,
            dev_cap.as_ref(),
            &plan,
            tracked_allocated,
        );
        if controls.diagnostics {
            crate::say!("{}", diag.summary_line());
        } else {
            crate::detail!("{}", diag.summary_line());
        }

        Ok(Self {
            m,
            gpu_part,
            standalone_head,
            idle_gpu: gpu,
            reopen_spec,
            cpu_state: State::new_with_kv(&m.cfg, cpu_kv),
            ctx,
            chunk,
            short,
            vram_margin,
            desc,
            dev_cap,
            controls,
            req,
            plan,
            ledger,
            hysteresis: MigrationHysteresis::default(),
            diag,
            history: Vec::new(),
            poisoned: false,
            #[cfg(test)]
            migration_fault: None,
        })
    }

    pub fn model(&self) -> &'a Model<'a> {
        self.m
    }

    pub fn gpu_layers(&self) -> usize {
        self.plan.gpu_layers
    }

    pub fn cpu_layers(&self) -> usize {
        self.plan.cpu_layers
    }

    pub fn head_on_gpu(&self) -> bool {
        self.plan.head_device.is_gpu()
    }

    pub fn pos(&self) -> usize {
        self.cpu_state.pos
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    pub fn diagnostics_enabled(&self) -> bool {
        self.controls.diagnostics
    }

    pub fn placement_plan(&self) -> &LayerPlacementPlan {
        &self.plan
    }

    pub fn placement_diagnostics(&self) -> &PlacementDiagnostics {
        &self.diag
    }

    pub fn migration_history(&self) -> &[MigrationRecord] {
        &self.history
    }

    pub fn ledger(&self) -> &DeviceLedger {
        &self.ledger
    }

    pub fn backend_name(&self) -> &'static str {
        if let Some(gp) = &self.gpu_part {
            gp.gpu.name()
        } else {
            "cpu"
        }
    }

    pub fn device_name(&self) -> Option<&str> {
        self.dev_cap.as_ref().map(|d| d.device_name.as_str())
    }

    fn ensure_usable(&self) -> Result<()> {
        ensure!(
            !self.poisoned,
            "MixedGpuModel state was poisoned by an unrecoverable GPU synchronization failure during migration"
        );
        Ok(())
    }

    /// Clear all GPU and CPU KV caches and reset sequence positions to 0.
    pub fn reset(&mut self) -> Result<()> {
        self.ensure_usable()?;
        if let Some(gp) = self.gpu_part.as_mut() {
            gp.reset()?;
        }
        self.cpu_state.reset(&self.m.cfg);
        Ok(())
    }

    /// Safe-boundary opt-in adaptive check. Only probes live device memory when running in
    /// `PlacementStrategy::Adaptive` without a pinned artificial budget, and only once per
    /// `hysteresis.cooldown_steps` steps (never per token, never via background threads).
    fn maybe_rebalance_adaptive(&mut self) -> Result<()> {
        if self.poisoned
            || self.controls.resolved_strategy() != PlacementStrategy::Adaptive
            || self.controls.gpu_budget_bytes.is_some()
            || self.hysteresis.steps_since_migration < self.hysteresis.cooldown_steps
        {
            return Ok(());
        }
        let live_free = if let Some(gp) = self.gpu_part.as_ref() {
            gp.gpu.mem_info().ok().map(|(f, _)| f)
        } else if let Some(ig) = self.idle_gpu.as_ref() {
            ig.mem_info().ok().map(|(f, _)| f)
        } else {
            None
        };
        let Some(free_now) = live_free else {
            return Ok(());
        };
        if let Some(dc) = self.dev_cap.as_mut() {
            let committed_gpu = self.ledger.allocated_bytes();
            // Account for our own resident allocations so we do not double-subtract them.
            dc.free_bytes = free_now.saturating_add(committed_gpu).min(dc.total_bytes);
        }
        match self.update_gpu_budget_bytes(None, MigrationTrigger::AdaptiveRebalance) {
            Ok(_) => Ok(()),
            Err(e) if e.previous_state_usable() => {
                crate::detail!("adaptive rebalance skipped: {e}");
                Ok(())
            }
            Err(e) => Err(anyhow::Error::new(e)),
        }
    }

    fn project_head_logits(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        if let Some(ref sh) = self.standalone_head {
            let gpu: &dyn Backend = if let Some(ref gp) = self.gpu_part {
                gp.gpu.as_ref()
            } else {
                self.idle_gpu
                    .as_deref()
                    .context("missing GPU backend for standalone GPU output head")?
            };
            let logits = sh.project_logits(gpu, self.m, x)?;
            self.diag
                .record_head_hidden_transfer(x.len() * std::mem::size_of::<f32>());
            self.diag
                .record_logits_readback(logits.len() * std::mem::size_of::<f32>());
            return Ok(logits);
        }
        Ok(self.m.run_cpu_head(x))
    }

    fn project_head_greedy(&mut self, x: &[f32]) -> Result<u32> {
        if let Some(ref sh) = self.standalone_head {
            let gpu: &dyn Backend = if let Some(ref gp) = self.gpu_part {
                gp.gpu.as_ref()
            } else {
                self.idle_gpu
                    .as_deref()
                    .context("missing GPU backend for standalone GPU output head")?
            };
            let id = sh.project_greedy(gpu, self.m, x)?;
            self.diag
                .record_head_hidden_transfer(x.len() * std::mem::size_of::<f32>());
            self.diag.record_argmax_readback(std::mem::size_of::<u32>());
            return Ok(id);
        }
        let logits = self.m.run_cpu_head(x);
        Ok(crate::ops::argmax(&logits) as u32)
    }

    /// Prefill `tokens` across the active GPU prefix and CPU tail, returning last-token logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>> {
        self.ensure_usable()?;
        ensure!(!tokens.is_empty(), "empty prompt");
        ensure!(
            self.cpu_state.pos + tokens.len() <= self.ctx,
            "context full ({} tokens; raise --ctx)",
            self.ctx
        );

        let n_layer = self.m.cfg.n_layer;
        let gpu_layers = self.plan.gpu_layers;
        if gpu_layers == 0 && !self.plan.head_device.is_gpu() {
            let logits = self
                .m
                .prefill(&mut self.cpu_state, tokens, &mut crate::term::prefilled);
            self.hysteresis.tick_step();
            self.maybe_rebalance_adaptive()?;
            return Ok(logits);
        }
        if gpu_layers == n_layer && self.plan.head_device.is_gpu() {
            let gp = self
                .gpu_part
                .as_mut()
                .context("missing GPU model in FullGpu mode")?;
            let logits = gp.prefill(tokens)?;
            self.diag
                .record_logits_readback(logits.len() * std::mem::size_of::<f32>());
            self.cpu_state.pos = gp.pos;
            self.cpu_state.rope_pos = [gp.pos as i32; 4];
            self.hysteresis.tick_step();
            self.maybe_rebalance_adaptive()?;
            return Ok(logits);
        }

        let ne = self.m.cfg.n_embd;
        let eff_chunk = if self.chunk > 0 {
            self.chunk.min(self.ctx).max(1)
        } else {
            1
        };
        let short_thresh = self.short.max(2);
        let mut last_x = Vec::new();

        for ts in tokens.chunks(eff_chunk) {
            let pos0 = self.cpu_state.pos;
            let rope: Vec<[i32; 4]> = (0..ts.len() as i32)
                .map(|i| {
                    if i == 0 {
                        self.cpu_state.rope_pos
                    } else {
                        [self.cpu_state.rope_pos[0] + i; 4]
                    }
                })
                .collect();

            let mut xs: Vec<Vec<f32>> = if gpu_layers == 0 {
                ts.iter().map(|&tk| self.m.embed(tk)).collect()
            } else {
                let gp = self
                    .gpu_part
                    .as_mut()
                    .context("missing GPU prefix model in mixed mode")?;
                if gp.pf.is_some() && ts.len() >= short_thresh {
                    gp.kv_room(ts.len())?;
                    let mut out = prefill::HandOut::default();
                    gp.prefill_chunk_to(ts, None, None, Some(&mut out))?;
                    ensure!(
                        out.xs.len() == ts.len() * ne,
                        "GPU prefix prefill returned {} floats for {}x{} chunk",
                        out.xs.len(),
                        ts.len(),
                        ne
                    );
                    self.diag
                        .record_handoff(out.xs.len() * std::mem::size_of::<f32>());
                    out.xs.chunks_exact(ne).map(|r| r.to_vec()).collect()
                } else {
                    let mut rows = Vec::with_capacity(ts.len());
                    for (ti, &tk) in ts.iter().enumerate() {
                        let emb = self.m.embed(tk);
                        let row = gp.rpc_step(pos0 + ti, 1, &emb)?;
                        self.diag
                            .record_handoff(row.len() * std::mem::size_of::<f32>());
                        rows.push(row);
                    }
                    rows
                }
            };

            for il in gpu_layers..n_layer {
                if xs.len() >= 2 {
                    self.m.run_cpu_layer_batch(
                        il,
                        &mut xs,
                        &mut self.cpu_state.layers[il],
                        pos0,
                        &rope,
                    );
                } else {
                    self.m.run_cpu_layer_step(
                        il,
                        &mut xs[0],
                        &mut self.cpu_state.layers[il],
                        pos0,
                        rope[0],
                    );
                }
            }

            self.cpu_state.pos = pos0 + ts.len();
            self.cpu_state.rope_pos = [rope[ts.len() - 1][0] + 1; 4];
            if let Some(gp) = self.gpu_part.as_ref() {
                debug_assert_eq!(gp.pos, self.cpu_state.pos);
            }
            last_x = xs.pop().unwrap();
            crate::term::prefilled(ts.len());
        }

        let logits = self.project_head_logits(&last_x)?;
        self.hysteresis.tick_step();
        self.maybe_rebalance_adaptive()?;
        Ok(logits)
    }

    /// Decode a single token across the active GPU prefix and CPU tail, returning logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        self.ensure_usable()?;
        ensure!(
            self.cpu_state.pos + 1 <= self.ctx,
            "context full ({} tokens; raise --ctx)",
            self.ctx
        );

        let n_layer = self.m.cfg.n_layer;
        let gpu_layers = self.plan.gpu_layers;
        if gpu_layers == 0 && !self.plan.head_device.is_gpu() {
            let logits = self.m.step(&mut self.cpu_state, token);
            self.hysteresis.tick_step();
            self.maybe_rebalance_adaptive()?;
            return Ok(logits);
        }
        if gpu_layers == n_layer && self.plan.head_device.is_gpu() {
            let gp = self
                .gpu_part
                .as_mut()
                .context("missing GPU model in FullGpu mode")?;
            let logits = gp.step(token)?;
            self.diag
                .record_logits_readback(logits.len() * std::mem::size_of::<f32>());
            self.cpu_state.pos = gp.pos;
            self.cpu_state.rope_pos = [gp.pos as i32; 4];
            self.hysteresis.tick_step();
            self.maybe_rebalance_adaptive()?;
            return Ok(logits);
        }

        let pos0 = self.cpu_state.pos;
        let rope0 = self.cpu_state.rope_pos;
        let emb = self.m.embed(token);
        let mut x = if gpu_layers == 0 {
            emb
        } else {
            let row = self
                .gpu_part
                .as_mut()
                .context("missing GPU prefix model in mixed mode")?
                .rpc_step(pos0, 1, &emb)?;
            self.diag
                .record_handoff(row.len() * std::mem::size_of::<f32>());
            row
        };

        for il in gpu_layers..n_layer {
            self.m
                .run_cpu_layer_step(il, &mut x, &mut self.cpu_state.layers[il], pos0, rope0);
        }
        self.cpu_state.pos = pos0 + 1;
        self.cpu_state.rope_pos = [rope0[0] + 1; 4];
        let logits = self.project_head_logits(&x)?;
        self.hysteresis.tick_step();
        self.maybe_rebalance_adaptive()?;
        Ok(logits)
    }

    /// Eligible unconstrained greedy decode step returning only the argmax token ID.
    /// Uses GPU `argmax_rows` (4 B D2H instead of full logits readback) whenever the output head is on GPU.
    pub fn step_greedy(&mut self, token: u32) -> Result<u32> {
        self.ensure_usable()?;
        ensure!(
            self.cpu_state.pos + 1 <= self.ctx,
            "context full ({} tokens; raise --ctx)",
            self.ctx
        );
        let n_layer = self.m.cfg.n_layer;
        let gpu_layers = self.plan.gpu_layers;
        if gpu_layers == 0 && !self.plan.head_device.is_gpu() {
            let logits = self.m.step(&mut self.cpu_state, token);
            self.hysteresis.tick_step();
            self.maybe_rebalance_adaptive()?;
            return Ok(crate::ops::argmax(&logits) as u32);
        }
        if gpu_layers == n_layer && self.plan.head_device.is_gpu() {
            let gp = self
                .gpu_part
                .as_mut()
                .context("missing GPU model in FullGpu mode")?;
            let id = gp.step_greedy(token)?;
            self.diag.record_argmax_readback(std::mem::size_of::<u32>());
            self.cpu_state.pos = gp.pos;
            self.cpu_state.rope_pos = [gp.pos as i32; 4];
            self.hysteresis.tick_step();
            self.maybe_rebalance_adaptive()?;
            return Ok(id);
        }

        let pos0 = self.cpu_state.pos;
        let rope0 = self.cpu_state.rope_pos;
        let emb = self.m.embed(token);
        let mut x = if gpu_layers == 0 {
            emb
        } else {
            let row = self
                .gpu_part
                .as_mut()
                .context("missing GPU prefix model in mixed mode")?
                .rpc_step(pos0, 1, &emb)?;
            self.diag
                .record_handoff(row.len() * std::mem::size_of::<f32>());
            row
        };

        for il in gpu_layers..n_layer {
            self.m
                .run_cpu_layer_step(il, &mut x, &mut self.cpu_state.layers[il], pos0, rope0);
        }
        self.cpu_state.pos = pos0 + 1;
        self.cpu_state.rope_pos = [rope0[0] + 1; 4];
        let id = self.project_head_greedy(&x)?;
        self.hysteresis.tick_step();
        self.maybe_rebalance_adaptive()?;
        Ok(id)
    }

    /// Explicitly promote or demote complete layers to `target_gpu_layers` at a safe step boundary.
    pub fn migrate_to_gpu_layers(
        &mut self,
        target_gpu_layers: usize,
    ) -> std::result::Result<MigrationRecord, MigrationError> {
        self.execute_migration(Some(target_gpu_layers), None, MigrationTrigger::ExplicitRequest)
    }

    /// Explicitly migrate the output projection (`lm_head`) between CPU and GPU without changing
    /// the number of GPU-resident transformer layers.
    pub fn migrate_output_head(
        &mut self,
        head_on_gpu: bool,
    ) -> std::result::Result<MigrationRecord, MigrationError> {
        self.execute_migration(
            Some(self.plan.gpu_layers),
            Some(head_on_gpu),
            MigrationTrigger::ExplicitRequest,
        )
    }

    /// Explicitly migrate both transformer layer boundary and output head residency transactionally.
    pub fn migrate_placement(
        &mut self,
        target_gpu_layers: Option<usize>,
        target_head_on_gpu: Option<bool>,
    ) -> std::result::Result<MigrationRecord, MigrationError> {
        self.execute_migration(
            target_gpu_layers,
            target_head_on_gpu,
            MigrationTrigger::ExplicitRequest,
        )
    }

    /// Update the artificial/available GPU memory budget and rebalance layer placement if hysteresis permits.
    pub fn update_gpu_budget_bytes(
        &mut self,
        new_budget_bytes: Option<usize>,
        trigger: MigrationTrigger,
    ) -> std::result::Result<Option<MigrationRecord>, MigrationError> {
        if self.poisoned {
            return Err(MigrationError::RetainedPoisoned {
                step: MigrationStep::CalculatePlacement,
                retained_bytes: self.ledger.retained_bytes(),
                reason: "model is poisoned after an earlier failed GPU synchronization".to_string(),
            });
        }
        let Some(dev) = self.dev_cap.as_ref() else {
            return Ok(None);
        };
        let mut next_controls = self.controls.clone();
        next_controls.gpu_budget_bytes = new_budget_bytes;
        if matches!(
            next_controls.strategy,
            None | Some(PlacementStrategy::Cpu)
        ) {
            next_controls.strategy = Some(PlacementStrategy::Adaptive);
        }
        let mut next_req = next_controls.to_placement_request(Some(dev));
        next_req.manual_gpu_layers = None;
        next_req.strict_manual = false;

        let candidate = plan_layer_placement(&self.desc, Some(dev), &next_req).map_err(|e| {
            MigrationError::RejectedBeforeMutation {
                step: MigrationStep::CalculatePlacement,
                reason: e.to_string(),
            }
        })?;

        self.controls = next_controls;
        self.req = next_req;
        self.diag.artificial_budget_bytes = new_budget_bytes;

        if !self.hysteresis.should_migrate(&self.plan, &candidate, trigger) {
            self.diag.hysteresis_suppressed = self.hysteresis.suppressed_promotions;
            return Ok(None);
        }
        self.execute_migration(
            Some(candidate.gpu_layers),
            Some(candidate.head_device.is_gpu()),
            trigger,
        )
        .map(Some)
    }

    fn take_or_reopen_idle_gpu(&mut self) -> Result<Box<dyn Backend>> {
        if let Some(g) = self.idle_gpu.take() {
            return Ok(g);
        }
        if let Some((ref kind, idx)) = self.reopen_spec {
            let b = crate::backend::open(kind.as_deref(), idx)?;
            let types = super::gpu_weight_types(&self.m.w.g);
            b.preflight(&types, false)?;
            return Ok(b);
        }
        if let Some(d) = &self.dev_cap {
            let b = crate::backend::open(Some(&d.backend_name), d.device_index)?;
            let types = super::gpu_weight_types(&self.m.w.g);
            b.preflight(&types, false)?;
            return Ok(b);
        }
        bail!("no GPU backend available for layer promotion")
    }

    fn restore_idle_gpu_best_effort(&mut self) {
        if self.idle_gpu.is_none() && self.gpu_part.is_none() {
            if let Some((ref kind, idx)) = self.reopen_spec {
                self.idle_gpu = crate::backend::open(kind.as_deref(), idx).ok();
            } else if let Some(d) = &self.dev_cap {
                self.idle_gpu = crate::backend::open(Some(&d.backend_name), d.device_index).ok();
            }
        }
    }

    fn cpu_layer_kv_to_u16(&self, il: usize, pos: usize) -> Result<(Vec<u16>, Vec<u16>)> {
        let kvw = self.m.cfg.n_head_kv * self.m.cfg.head_dim;
        let LayerState::Attn { k, v, window, .. } = &self.cpu_state.layers[il] else {
            bail!("layer {il} is not an attention layer");
        };
        if pos == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let win = *window;
        if win == 0 {
            let expected = pos * kvw;
            ensure!(
                k.len() >= expected && v.len() >= expected,
                "CPU KV cache for layer {il} has {}/{} elems, expected at least {expected} at pos={pos}",
                k.len(),
                v.len(),
            );
            let to_u16 = |buf: &KvBuf| -> Vec<u16> {
                match buf {
                    KvBuf::F16(vals) => vals[..expected].iter().map(|h| h.to_bits()).collect(),
                    KvBuf::F32(vals) => vals[..expected]
                        .iter()
                        .map(|&x| half::f16::from_f32(x).to_bits())
                        .collect(),
                }
            };
            return Ok((to_u16(k), to_u16(v)));
        }

        let start = pos.saturating_sub(win);
        let mut kw = vec![0u16; pos * kvw];
        let mut vw = vec![0u16; pos * kvw];
        for t in start..pos {
            let slot = t % win;
            let k_row = k.row_to_f32(slot * kvw, kvw);
            let v_row = v.row_to_f32(slot * kvw, kvw);
            for (dst, &x) in kw[t * kvw..(t + 1) * kvw].iter_mut().zip(&k_row) {
                *dst = half::f16::from_f32(x).to_bits();
            }
            for (dst, &x) in vw[t * kvw..(t + 1) * kvw].iter_mut().zip(&v_row) {
                *dst = half::f16::from_f32(x).to_bits();
            }
        }
        Ok((kw, vw))
    }

    fn u16_to_cpu_layer_kv(
        &self,
        il: usize,
        pos: usize,
        k_words: &[u16],
        v_words: &[u16],
    ) -> Result<(KvBuf, KvBuf)> {
        let kvw = self.m.cfg.n_head_kv * self.m.cfg.head_dim;
        let prec = self.cpu_state.kv_precision;
        let LayerState::Attn { window, .. } = &self.cpu_state.layers[il] else {
            bail!("layer {il} is not an attention layer");
        };
        let win = *window;
        if pos == 0 {
            return Ok((KvBuf::new(prec), KvBuf::new(prec)));
        }
        ensure!(
            k_words.len() == pos * kvw && v_words.len() == pos * kvw,
            "GPU KV export for layer {il} had {}/{} words, expected {}",
            k_words.len(),
            v_words.len(),
            pos * kvw
        );
        if win == 0 {
            let build = |words: &[u16]| -> KvBuf {
                match prec {
                    CpuKvPrecision::F16 => {
                        KvBuf::F16(words.iter().map(|&b| half::f16::from_bits(b)).collect())
                    }
                    CpuKvPrecision::F32 => KvBuf::F32(
                        words
                            .iter()
                            .map(|&b| half::f16::from_bits(b).to_f32())
                            .collect(),
                    ),
                }
            };
            return Ok((build(k_words), build(v_words)));
        }

        let mut kb = KvBuf::new(prec);
        let mut vb = KvBuf::new(prec);
        let start = pos.saturating_sub(win);
        let mut row = vec![0.0f32; kvw];
        for t in start..pos {
            for (dst, &b) in row.iter_mut().zip(&k_words[t * kvw..(t + 1) * kvw]) {
                *dst = half::f16::from_bits(b).to_f32();
            }
            kb.write_row(t, &row, win);
            for (dst, &b) in row.iter_mut().zip(&v_words[t * kvw..(t + 1) * kvw]) {
                *dst = half::f16::from_bits(b).to_f32();
            }
            vb.write_row(t, &row, win);
        }
        Ok((kb, vb))
    }

    fn execute_migration(
        &mut self,
        target_gpu_layers: Option<usize>,
        target_head_on_gpu: Option<bool>,
        trigger: MigrationTrigger,
    ) -> std::result::Result<MigrationRecord, MigrationError> {
        if self.poisoned {
            return Err(MigrationError::RetainedPoisoned {
                step: MigrationStep::CalculatePlacement,
                retained_bytes: self.ledger.retained_bytes(),
                reason: "model is poisoned after an earlier failed GPU synchronization".to_string(),
            });
        }
        let Some(dev) = self.dev_cap.clone() else {
            return Err(MigrationError::RejectedBeforeMutation {
                step: MigrationStep::CalculatePlacement,
                reason: "no GPU backend available for layer migration".to_string(),
            });
        };

        // Steps 1–3: Calculate replacement placement, validate peak memory, and reserve in DeviceLedger.
        let tx = MigrationTransaction::begin_with_head(
            &self.desc,
            &dev,
            &self.req,
            &self.plan,
            &mut self.ledger,
            target_gpu_layers,
            target_head_on_gpu,
            trigger,
        )?;

        let old_k = self.plan.gpu_layers;
        let new_k = tx.replacement_plan.gpu_layers;
        let old_head_gpu = self.plan.head_device.is_gpu();
        let new_head_gpu = tx.replacement_plan.head_device.is_gpu();
        let pos = self.cpu_state.pos;
        let kvw = self.m.cfg.n_head_kv * self.m.cfg.head_dim;

        if old_k == new_k && old_head_gpu == new_head_gpu {
            let (new_plan, rec) = tx.commit(&mut self.ledger, old_k, 0, pos);
            self.plan = new_plan;
            self.diag
                .update_from_plan(&self.plan, self.diag.tracked_allocated_bytes);
            return Ok(rec);
        }

        // === Head-only migration (no transformer layer count change, `old_k == new_k`, `old_k < n_layer`) ===
        if old_k == new_k && old_k < self.m.cfg.n_layer {
            if new_head_gpu && !old_head_gpu {
                // Promote CPU head -> standalone GPU head (works for both `old_k == 0` and `0 < old_k < n_layer`).
                if self.gpu_part.is_none() && self.idle_gpu.is_none() {
                    match self.take_or_reopen_idle_gpu() {
                        Ok(b) => self.idle_gpu = Some(b),
                        Err(e) => {
                            self.diag.record_rollback();
                            return Err(tx.rollback(
                                &mut self.ledger,
                                MigrationStep::PrepareAllocations,
                                format!("failed opening GPU for standalone head: {e:#}"),
                                true,
                            ));
                        }
                    }
                }
                let sh_res = {
                    let gpu: &dyn Backend = if let Some(ref gp) = self.gpu_part {
                        gp.gpu.as_ref()
                    } else {
                        self.idle_gpu.as_deref().unwrap()
                    };
                    StandaloneGpuHead::load(self.m, gpu)
                };
                let sh = match sh_res {
                    Ok(sh) => sh,
                    Err(e) => {
                        self.diag.record_rollback();
                        return Err(tx.rollback(
                            &mut self.ledger,
                            MigrationStep::PrepareAllocations,
                            format!("failed loading standalone GPU head: {e:#}"),
                            true,
                        ));
                    }
                };
                if let Err(e) = tx.record_alloc(&mut self.ledger, sh.allocated_bytes) {
                    let sync_ok = self
                        .gpu_part
                        .as_ref()
                        .map(|gp| gp.gpu.sync().is_ok())
                        .or_else(|| self.idle_gpu.as_ref().map(|g| g.sync().is_ok()))
                        .unwrap_or(true);
                    if !sync_ok {
                        std::mem::forget(sh);
                        self.poisoned = true;
                    }
                    self.diag.record_rollback();
                    return Err(tx.rollback(
                        &mut self.ledger,
                        MigrationStep::PrepareAllocations,
                        e.to_string(),
                        sync_ok,
                    ));
                }
                let sync_res = if let Some(ref gp) = self.gpu_part {
                    gp.gpu.sync()
                } else {
                    self.idle_gpu.as_ref().unwrap().sync()
                };
                if let Err(e) = sync_res {
                    std::mem::forget(sh);
                    self.poisoned = true;
                    self.diag.record_rollback();
                    return Err(tx.rollback(
                        &mut self.ledger,
                        MigrationStep::Synchronize,
                        e.to_string(),
                        false,
                    ));
                }
                let tracked = Some(
                    self.diag
                        .tracked_allocated_bytes
                        .unwrap_or(0)
                        .saturating_add(sh.allocated_bytes),
                );
                self.standalone_head = Some(sh);
                let (new_plan, rec) = tx.commit(&mut self.ledger, old_k, 0, pos);
                self.plan = new_plan;
                self.hysteresis.note_migrated();
                self.diag.update_from_plan(&self.plan, tracked);
                self.diag.record_migration(&rec);
                if self.controls.diagnostics {
                    crate::say!("{}", self.diag.summary_line());
                } else {
                    crate::detail!("{}", self.diag.summary_line());
                }
                self.history.push(rec.clone());
                return Ok(rec);
            } else {
                // Demote standalone GPU head -> CPU head (preserve all transformer layers & KV).
                let sync_res = if let Some(ref gp) = self.gpu_part {
                    gp.gpu.sync()
                } else if let Some(ref g) = self.idle_gpu {
                    g.sync()
                } else {
                    Ok(())
                };
                if let Err(e) = sync_res {
                    self.poisoned = true;
                    self.diag.record_rollback();
                    return Err(tx.rollback(
                        &mut self.ledger,
                        MigrationStep::Synchronize,
                        e.to_string(),
                        false,
                    ));
                }
                let freed = self
                    .standalone_head
                    .take()
                    .map_or(0, |sh| sh.allocated_bytes);
                if let Some(ref gp) = self.gpu_part {
                    let _ = gp.gpu.sync_freed();
                } else if let Some(ref g) = self.idle_gpu {
                    let _ = g.sync_freed();
                }
                let tracked = if old_k == 0 {
                    Some(0)
                } else {
                    self.diag
                        .tracked_allocated_bytes
                        .map(|t| t.saturating_sub(freed))
                };
                let (new_plan, rec) = tx.commit(&mut self.ledger, old_k, 0, pos);
                self.plan = new_plan;
                self.hysteresis.note_migrated();
                self.diag.update_from_plan(&self.plan, tracked);
                self.diag.record_migration(&rec);
                if self.controls.diagnostics {
                    crate::say!("{}", self.diag.summary_line());
                } else {
                    crate::detail!("{}", self.diag.summary_line());
                }
                self.history.push(rec.clone());
                return Ok(rec);
            }
        }

        if new_k < old_k || (new_k == old_k && old_head_gpu && !new_head_gpu) {
            // === GPU -> CPU Demotion (`0 <= new_k <= old_k`) ===
            let mut exported_kv: Vec<(usize, KvBuf, KvBuf)> =
                Vec::with_capacity(old_k.saturating_sub(new_k));
            let mut kv_bytes = 0usize;

            let Some(gp) = self.gpu_part.as_ref() else {
                self.diag.record_rollback();
                return Err(tx.rollback(
                    &mut self.ledger,
                    MigrationStep::PrepareAllocations,
                    "internal error: missing GPU prefix during demotion",
                    true,
                ));
            };

            // Step 5: Export active KV state (`new_k..old_k`) before mutating `gp` or `cpu_state`.
            let mut export_err: Option<String> = None;
            let mut raw_kv: Vec<(usize, Vec<u16>, Vec<u16>)> =
                Vec::with_capacity(old_k.saturating_sub(new_k));
            for il in new_k..old_k {
                #[cfg(test)]
                if self.migration_fault == Some(QwenMigrationFault::KvTransfer(il)) {
                    export_err = Some(format!("injected KV export fault at layer {il}"));
                    break;
                }
                let (kw, vw) = if pos > 0 {
                    let Mixer::Attn { kc, vc, .. } = &gp.layers[il].mixer else {
                        export_err = Some(format!("layer {il} is not contiguous Attn on GPU"));
                        break;
                    };
                    let words = pos * kvw;
                    let kw = match gp.gpu.get::<u16>(&kc[0], 0, words) {
                        Ok(w) => w,
                        Err(e) => {
                            export_err = Some(e.to_string());
                            break;
                        }
                    };
                    let vw = match gp.gpu.get::<u16>(&vc[0], 0, words) {
                        Ok(w) => w,
                        Err(e) => {
                            export_err = Some(e.to_string());
                            break;
                        }
                    };
                    kv_bytes = kv_bytes.saturating_add(words * 4);
                    (kw, vw)
                } else {
                    (Vec::new(), Vec::new())
                };
                raw_kv.push((il, kw, vw));
            }
            #[cfg(test)]
            if export_err.is_some()
                && matches!(self.migration_fault, Some(QwenMigrationFault::KvTransfer(_)))
            {
                self.migration_fault = None;
            }
            if export_err.is_none() {
                for (il, kw, vw) in raw_kv {
                    match self.u16_to_cpu_layer_kv(il, pos, &kw, &vw) {
                        Ok((kb, vb)) => exported_kv.push((il, kb, vb)),
                        Err(e) => {
                            export_err = Some(e.to_string());
                            break;
                        }
                    }
                }
            }
            if let Some(reason) = export_err {
                let sync_ok = self
                    .gpu_part
                    .as_ref()
                    .is_none_or(|gp| gp.gpu.sync().is_ok());
                self.diag.record_rollback();
                if !sync_ok {
                    self.poisoned = true;
                }
                return Err(tx.rollback(
                    &mut self.ledger,
                    MigrationStep::TransferWeightsAndKv,
                    reason,
                    sync_ok,
                ));
            }

            // Step 6: Complete outstanding GPU synchronization and invalidate captured graphs.
            #[cfg(test)]
            if self.migration_fault == Some(QwenMigrationFault::SyncFail) {
                self.migration_fault = None;
                self.diag.record_rollback();
                self.poisoned = true;
                return Err(tx.rollback(
                    &mut self.ledger,
                    MigrationStep::Synchronize,
                    "injected synchronization failure during Qwen3 demotion",
                    false,
                ));
            }
            if let Some(gp) = self.gpu_part.as_mut()
                && let Err(e) = gp.gpu.sync().and_then(|()| gp.gpu.graph_clear())
            {
                self.diag.record_rollback();
                self.poisoned = true;
                return Err(tx.rollback(
                    &mut self.ledger,
                    MigrationStep::Synchronize,
                    e.to_string(),
                    false,
                ));
            }

            // Step 7: Commit replacement CPU KV state and execution plan.
            for (il, kb, vb) in exported_kv {
                if let LayerState::Attn { k, v, .. } = &mut self.cpu_state.layers[il] {
                    *k = kb;
                    *v = vb;
                }
            }

            // Step 8: Release demoted GPU layer/head buffers safely.
            let mut tracked = None;
            if new_k == 0 {
                self.standalone_head = None;
                drop(self.gpu_part.take());
                self.restore_idle_gpu_best_effort();
                if new_head_gpu {
                    if let Some(g) = self.idle_gpu.as_deref() {
                        match StandaloneGpuHead::load(self.m, g) {
                            Ok(sh) => {
                                tracked = Some(sh.allocated_bytes);
                                self.standalone_head = Some(sh);
                            }
                            Err(e) => {
                                self.poisoned = true;
                                self.diag.record_rollback();
                                return Err(tx.rollback(
                                    &mut self.ledger,
                                    MigrationStep::CommitState,
                                    format!("failed retaining GPU output head at 0 GPU layers: {e:#}"),
                                    false,
                                ));
                            }
                        }
                    }
                } else {
                    tracked = Some(0);
                }
            } else if let Some(gp) = self.gpu_part.as_mut() {
                gp.layers.truncate(new_k);
                if !new_head_gpu {
                    gp.output = None;
                    gp.output_norm = None;
                    self.standalone_head = None;
                } else if new_k < self.m.cfg.n_layer && self.standalone_head.is_none() {
                    gp.output = None;
                    gp.output_norm = None;
                    if let Ok(sh) = StandaloneGpuHead::load(self.m, gp.gpu.as_ref()) {
                        self.standalone_head = Some(sh);
                    }
                }
                if let Err(e) = gp.gpu.sync_freed() {
                    self.diag.record_rollback();
                    self.poisoned = true;
                    return Err(tx.rollback(
                        &mut self.ledger,
                        MigrationStep::ReleasePrevious,
                        format!("sync_freed failed after demotion: {e:#}"),
                        false,
                    ));
                }
            }

            let (new_plan, rec) = tx.commit(&mut self.ledger, old_k, kv_bytes, pos);
            self.plan = new_plan;
            self.hysteresis.note_migrated();
            self.diag
                .update_from_plan(&self.plan, tracked.or(self.diag.tracked_allocated_bytes));
            self.diag.record_migration(&rec);
            if self.controls.diagnostics {
                crate::say!("{}", self.diag.summary_line());
            } else {
                crate::detail!("{}", self.diag.summary_line());
            }
            self.history.push(rec.clone());
            return Ok(rec);
        }

        // === CPU -> GPU Promotion (`old_k -> new_k`, `new_k > old_k` or head promoted to GPU) ===
        if old_k == 0 {
            #[cfg(test)]
            if let Some(fault) = self.migration_fault.take() {
                match fault {
                    QwenMigrationFault::WeightUpload(il) if il < new_k => {
                        self.diag.record_rollback();
                        return Err(tx.rollback(
                            &mut self.ledger,
                            MigrationStep::PrepareAllocations,
                            format!("injected weight upload fault at layer {il}"),
                            true,
                        ));
                    }
                    QwenMigrationFault::KvTransfer(il) if il < new_k => {
                        self.diag.record_rollback();
                        return Err(tx.rollback(
                            &mut self.ledger,
                            MigrationStep::TransferWeightsAndKv,
                            format!("injected KV transfer fault at layer {il}"),
                            true,
                        ));
                    }
                    other => self.migration_fault = Some(other),
                }
            }

            let had_standalone_head = self.standalone_head.is_some();
            if had_standalone_head {
                if let Some(ref g) = self.idle_gpu {
                    let _ = g.sync();
                }
                self.standalone_head = None;
                if let Some(ref g) = self.idle_gpu {
                    let _ = g.sync_freed();
                }
            }
            let gpu = match self.take_or_reopen_idle_gpu() {
                Ok(g) => g,
                Err(e) => {
                    self.diag.record_rollback();
                    return Err(tx.rollback(
                        &mut self.ledger,
                        MigrationStep::PrepareAllocations,
                        e.to_string(),
                        true,
                    ));
                }
            };
            let free_before = gpu.mem_info().ok().map(|(f, _)| f);
            if let Err(e) = tx.record_alloc(&mut self.ledger, tx.peak_additional_gpu_bytes) {
                self.idle_gpu = Some(gpu);
                self.diag.record_rollback();
                return Err(tx.rollback(
                    &mut self.ledger,
                    MigrationStep::PrepareAllocations,
                    e.to_string(),
                    true,
                ));
            }
            let mut gp = match GpuModel::load_part_snap(
                self.m,
                gpu,
                self.ctx,
                self.chunk,
                self.vram_margin,
                0,
                0..new_k,
                1,
                None,
                false,
            ) {
                Ok(gp) => gp,
                Err(e) => {
                    self.restore_idle_gpu_best_effort();
                    self.diag.record_rollback();
                    return Err(tx.rollback(
                        &mut self.ledger,
                        MigrationStep::PrepareAllocations,
                        e.to_string(),
                        true,
                    ));
                }
            };
            if new_k == self.m.cfg.n_layer && !new_head_gpu {
                gp.output = None;
                gp.output_norm = None;
            }
            let staged_sh = if new_k < self.m.cfg.n_layer && new_head_gpu {
                match StandaloneGpuHead::load(self.m, gp.gpu.as_ref()) {
                    Ok(sh) => Some(sh),
                    Err(e) => {
                        let sync_ok = gp.gpu.sync().is_ok();
                        if sync_ok {
                            drop(gp);
                            self.restore_idle_gpu_best_effort();
                            if had_standalone_head
                                && let Some(g) = self.idle_gpu.as_deref()
                            {
                                self.standalone_head = StandaloneGpuHead::load(self.m, g).ok();
                            }
                        } else {
                            self.poisoned = true;
                        }
                        self.diag.record_rollback();
                        return Err(tx.rollback(
                            &mut self.ledger,
                            MigrationStep::PrepareAllocations,
                            format!("failed loading standalone GPU head after 0->N promotion: {e:#}"),
                            sync_ok,
                        ));
                    }
                }
            } else {
                None
            };
            gp.short = self.short;

            // Step 5: Upload active CPU KV rows `0..pos` into `gp.layers[0..new_k]`.
            let mut kv_bytes = 0usize;
            if pos > 0 {
                for il in 0..new_k {
                    let (kw, vw) = match self.cpu_layer_kv_to_u16(il, pos) {
                        Ok(pair) => pair,
                        Err(e) => {
                            let sync_ok = gp.gpu.sync().is_ok();
                            if sync_ok {
                                drop(gp);
                                self.restore_idle_gpu_best_effort();
                            } else {
                                self.poisoned = true;
                            }
                            self.diag.record_rollback();
                            return Err(tx.rollback(
                                &mut self.ledger,
                                MigrationStep::TransferWeightsAndKv,
                                e.to_string(),
                                sync_ok,
                            ));
                        }
                    };
                    let Mixer::Attn { kc, vc, .. } = &gp.layers[il].mixer else {
                        let sync_ok = gp.gpu.sync().is_ok();
                        if sync_ok {
                            drop(gp);
                            self.restore_idle_gpu_best_effort();
                        } else {
                            self.poisoned = true;
                        }
                        self.diag.record_rollback();
                        return Err(tx.rollback(
                            &mut self.ledger,
                            MigrationStep::TransferWeightsAndKv,
                            format!("layer {il} is not contiguous Attn on GPU"),
                            sync_ok,
                        ));
                    };
                    if let Err(e) = gp
                        .gpu
                        .put(&kw, &kc[0], 0)
                        .and_then(|()| gp.gpu.put(&vw, &vc[0], 0))
                    {
                        let sync_ok = gp.gpu.sync().is_ok();
                        if sync_ok {
                            drop(gp);
                            self.restore_idle_gpu_best_effort();
                        } else {
                            self.poisoned = true;
                        }
                        self.diag.record_rollback();
                        return Err(tx.rollback(
                            &mut self.ledger,
                            MigrationStep::TransferWeightsAndKv,
                            e.to_string(),
                            sync_ok,
                        ));
                    }
                    kv_bytes = kv_bytes.saturating_add((kw.len() + vw.len()) * 2);
                }
            }
            gp.pos = pos;

            // Step 6: Synchronize GPU before committing.
            #[cfg(test)]
            if self.migration_fault == Some(QwenMigrationFault::SyncFail) {
                self.migration_fault = None;
                self.diag.record_rollback();
                self.poisoned = true;
                return Err(tx.rollback(
                    &mut self.ledger,
                    MigrationStep::Synchronize,
                    "injected synchronization failure during Qwen3 0->K promotion",
                    false,
                ));
            }
            if let Err(e) = gp.gpu.sync().and_then(|()| gp.gpu.graph_clear()) {
                self.diag.record_rollback();
                self.poisoned = true;
                return Err(tx.rollback(
                    &mut self.ledger,
                    MigrationStep::Synchronize,
                    e.to_string(),
                    false,
                ));
            }

            let tracked = match (free_before, gp.gpu.mem_info()) {
                (Some(f0), Ok((f1, _))) => Some(f0.saturating_sub(f1)),
                _ => None,
            };

            // Steps 7–8: Commit `gpu_part` and release promoted CPU KV buffers.
            self.standalone_head = staged_sh;
            self.gpu_part = Some(Box::new(gp));
            let prec = self.cpu_state.kv_precision;
            for il in 0..new_k {
                if let LayerState::Attn { k, v, .. } = &mut self.cpu_state.layers[il] {
                    *k = KvBuf::new(prec);
                    *v = KvBuf::new(prec);
                }
            }
            let (new_plan, rec) = tx.commit(&mut self.ledger, old_k, kv_bytes, pos);
            self.plan = new_plan;
            self.hysteresis.note_migrated();
            self.diag.update_from_plan(&self.plan, tracked);
            self.diag.record_migration(&rec);
            if self.controls.diagnostics {
                crate::say!("{}", self.diag.summary_line());
            } else {
                crate::detail!("{}", self.diag.summary_line());
            }
            self.history.push(rec.clone());
            return Ok(rec);
        }

        // Incremental promotion (`0 < old_k <= new_k`): keep `gp.layers[0..old_k]` intact while
        // staging `old_k..new_k` (and optional GPU head) in temporary vectors.
        let staged_kv_pairs: Vec<(usize, Vec<u16>, Vec<u16>)> = {
            let mut pairs = Vec::with_capacity(new_k.saturating_sub(old_k));
            for il in old_k..new_k {
                match self.cpu_layer_kv_to_u16(il, pos) {
                    Ok((kw, vw)) => pairs.push((il, kw, vw)),
                    Err(e) => {
                        self.diag.record_rollback();
                        return Err(tx.rollback(
                            &mut self.ledger,
                            MigrationStep::TransferWeightsAndKv,
                            e.to_string(),
                            true,
                        ));
                    }
                }
            }
            pairs
        };

        let mut kv_bytes = 0usize;
        let Some(gp) = self.gpu_part.as_mut() else {
            self.diag.record_rollback();
            return Err(tx.rollback(
                &mut self.ledger,
                MigrationStep::PrepareAllocations,
                "internal error: missing GPU prefix during incremental promotion",
                true,
            ));
        };

        let c = &self.m.cfg;
        let gpu_name = gp.gpu.name().to_string();
        let arena = WeightArena::new(&*gp.gpu);
        let pf_chunk = self.chunk.min(self.ctx);
        let loras = match adapters::Adapters::upload(
            self.m,
            &*gp.gpu,
            old_k..new_k,
            new_head_gpu && !old_head_gpu,
            pf_chunk,
        ) {
            Ok(l) => l,
            Err(e) => {
                let sync_ok = gp.gpu.sync().is_ok();
                self.diag.record_rollback();
                if !sync_ok {
                    self.poisoned = true;
                }
                return Err(tx.rollback(
                    &mut self.ledger,
                    MigrationStep::PrepareAllocations,
                    e.to_string(),
                    sync_ok,
                ));
            }
        };

        let mut staged_layers: Vec<Layer> = Vec::with_capacity(new_k.saturating_sub(old_k));
        let mut staged_norm: Option<GpuTensor> = None;
        let mut staged_out: Option<GpuTensor> = None;
        let mut lt_cache: HashMap<(usize, String), GpuTensor> = HashMap::new();

        let stage_result: Result<()> = (|| {
            for (offset, il) in (old_k..new_k).enumerate() {
                #[cfg(test)]
                if self.migration_fault == Some(QwenMigrationFault::WeightUpload(il)) {
                    self.migration_fault = None;
                    bail!("injected weight upload fault at layer {il}");
                }
                let mut lt_use = |s: &str, usage: WeightUse| -> Result<GpuTensor> {
                    let p = c.phys_layer.get(il).copied().unwrap_or(il);
                    if p != il
                        && !self.m.w.g.tensors.contains_key(&format!("blk.{il}.{s}"))
                        && let Some(cached) = lt_cache.get(&(p, s.to_string()))
                    {
                        return Ok(cached.clone());
                    }
                    let t = self.m.w.layer(il, s)?;
                    let gt = loras.beside(&t, arena.upload_with_use(&*gp.gpu, &t, usage)?)?;
                    tx.record_alloc(
                        &mut self.ledger,
                        standalone_alloc_bytes(gt.buf().len(), &gpu_name),
                    )
                    .map_err(anyhow::Error::new)?;
                    lt_cache.insert((p, s.to_string()), gt.clone());
                    Ok(gt)
                };

                let q = lt_use("attn_q.weight", WeightUse::Matrix)?;
                let k = lt_use("attn_k.weight", WeightUse::Matrix)?;
                let v = lt_use("attn_v.weight", WeightUse::Matrix)?;
                let qn = if c.arch == "minicpm5_moe" {
                    None
                } else {
                    Some(lt_use("attn_q_norm.weight", WeightUse::Other)?)
                };
                let kn = if c.arch == "minicpm5_moe" {
                    None
                } else {
                    Some(lt_use("attn_k_norm.weight", WeightUse::Other)?)
                };
                let gate = if c.arch == "minicpm5_moe" {
                    Some(lt_use("attn_gate.weight", WeightUse::Matrix)?)
                } else {
                    None
                };
                let o = lt_use("attn_output.weight", WeightUse::Matrix)?;
                let sink = if c.attn_sinks {
                    Some(lt_use("attn_sinks.weight", WeightUse::Other)?)
                } else {
                    None
                };

                let ffn_gate = lt_use("ffn_gate.weight", WeightUse::Matrix)?;
                let ffn_up = lt_use("ffn_up.weight", WeightUse::Matrix)?;
                let ffn_down = lt_use("ffn_down.weight", WeightUse::Matrix)?;
                let attn_norm = Some(lt_use("attn_norm.weight", WeightUse::Other)?);
                let post_norm = Some(lt_use("post_attention_norm.weight", WeightUse::Other)?);
                drop(lt_use);

                let kc_buf = gp
                    .gpu
                    .alloc(gp.gpu.kv_words(self.ctx * kvw, c.head_dim) * 2)?;
                tx.record_alloc(
                    &mut self.ledger,
                    standalone_alloc_bytes(kc_buf.len(), &gpu_name),
                )
                .map_err(anyhow::Error::new)?;
                let vc_buf = gp
                    .gpu
                    .alloc(gp.gpu.kv_words_v(self.ctx * kvw, c.head_dim) * 2)?;
                tx.record_alloc(
                    &mut self.ledger,
                    standalone_alloc_bytes(vc_buf.len(), &gpu_name),
                )
                .map_err(anyhow::Error::new)?;

                #[cfg(test)]
                if self.migration_fault == Some(QwenMigrationFault::KvTransfer(il)) {
                    self.migration_fault = None;
                    bail!("injected KV transfer fault at layer {il}");
                }
                let (_, ref kw, ref vw) = staged_kv_pairs[offset];
                if !kw.is_empty() {
                    gp.gpu.put(kw, &kc_buf, 0)?;
                    gp.gpu.put(vw, &vc_buf, 0)?;
                    kv_bytes = kv_bytes.saturating_add((kw.len() + vw.len()) * 2);
                }

                staged_layers.push(Layer {
                    attn_norm,
                    post_norm,
                    hc: None,
                    mhc: None,
                    ple: None,
                    mixer: Mixer::Attn {
                        q,
                        k,
                        v,
                        qn,
                        kn,
                        gate,
                        o,
                        kc: vec![kc_buf],
                        vc: vec![vc_buf],
                        qsa: None,
                        sink,
                    },
                    ffn: Ffn::Dense {
                        gate: ffn_gate,
                        up: ffn_up,
                        down: ffn_down,
                    },
                });
            }

            if new_head_gpu && !old_head_gpu {
                let norm_t = self.m.w.get("output_norm.weight")?;
                let norm_gt = upload_f32_operand(&*gp.gpu, &arena, &norm_t)?;
                tx.record_alloc(
                    &mut self.ledger,
                    standalone_alloc_bytes(norm_gt.buf().len(), &gpu_name),
                )
                .map_err(anyhow::Error::new)?;
                staged_norm = Some(norm_gt);

                let (out_t, usage) = match self.m.w.get("output.weight") {
                    Ok(t) => (t, WeightUse::Matrix),
                    Err(_) => (self.m.w.get("token_embd.weight")?, WeightUse::Embedding),
                };
                let out_gt =
                    loras.beside(&out_t, arena.upload_with_use(&*gp.gpu, &out_t, usage)?)?;
                tx.record_alloc(
                    &mut self.ledger,
                    standalone_alloc_bytes(out_gt.buf().len(), &gpu_name),
                )
                .map_err(anyhow::Error::new)?;
                staged_out = Some(out_gt);
            }
            Ok(())
        })();

        if let Err(e) = stage_result {
            let sync_ok = gp.gpu.sync().is_ok();
            if sync_ok {
                drop(staged_out);
                drop(staged_norm);
                drop(staged_layers);
                let _ = gp.gpu.sync_freed();
            } else {
                // Keep staged buffers alive until device teardown if sync failed; prevent further use.
                std::mem::forget(staged_out);
                std::mem::forget(staged_norm);
                std::mem::forget(staged_layers);
                self.poisoned = true;
            }
            self.diag.record_rollback();
            return Err(tx.rollback(
                &mut self.ledger,
                MigrationStep::TransferWeightsAndKv,
                e.to_string(),
                sync_ok,
            ));
        }

        // Step 6: Synchronize GPU and clear captured graphs before committing.
        #[cfg(test)]
        if self.migration_fault == Some(QwenMigrationFault::SyncFail) {
            self.migration_fault = None;
            std::mem::forget(staged_out);
            std::mem::forget(staged_norm);
            std::mem::forget(staged_layers);
            self.diag.record_rollback();
            self.poisoned = true;
            return Err(tx.rollback(
                &mut self.ledger,
                MigrationStep::Synchronize,
                "injected synchronization failure during Qwen3 incremental promotion",
                false,
            ));
        }
        if let Err(e) = gp.gpu.sync().and_then(|()| gp.gpu.graph_clear()) {
            std::mem::forget(staged_out);
            std::mem::forget(staged_norm);
            std::mem::forget(staged_layers);
            self.diag.record_rollback();
            self.poisoned = true;
            return Err(tx.rollback(
                &mut self.ledger,
                MigrationStep::Synchronize,
                e.to_string(),
                false,
            ));
        }

        // If promoting from 0 GPU layers while holding a standalone GPU head, release the
        // standalone head first so `idle_gpu` can transfer cleanly into `GpuModel::load_part_snap`.
        if old_k == 0 && self.standalone_head.is_some() {
            if let Some(ref g) = self.idle_gpu {
                let _ = g.sync();
            }
            self.standalone_head = None;
            if let Some(ref g) = self.idle_gpu {
                let _ = g.sync_freed();
            }
        }
        // Step 7: Commit newly promoted layers and optional head onto `gp`.
        gp.layers.extend(staged_layers);
        if let Some(on) = staged_norm {
            gp.output_norm = Some(on);
        }
        if let Some(out) = staged_out {
            gp.output = Some(out);
        }
        if new_k == self.m.cfg.n_layer && new_head_gpu {
            self.standalone_head = None;
        } else if new_k < self.m.cfg.n_layer && new_head_gpu && self.standalone_head.is_none() {
            if let Ok(sh) = StandaloneGpuHead::load(self.m, gp.gpu.as_ref()) {
                self.standalone_head = Some(sh);
            }
        }
        gp.pos = pos;

        // Step 8: Release promoted CPU KV caches and commit ledger reservation.
        let prec = self.cpu_state.kv_precision;
        for il in old_k..new_k {
            if let LayerState::Attn { k, v, .. } = &mut self.cpu_state.layers[il] {
                *k = KvBuf::new(prec);
                *v = KvBuf::new(prec);
            }
        }
        let (new_plan, rec) = tx.commit(&mut self.ledger, old_k, kv_bytes, pos);
        self.plan = new_plan;
        self.hysteresis.note_migrated();
        self.diag
            .update_from_plan(&self.plan, self.diag.tracked_allocated_bytes);
        self.diag.record_migration(&rec);
        if self.controls.diagnostics {
            crate::say!("{}", self.diag.summary_line());
        } else {
            crate::detail!("{}", self.diag.summary_line());
        }
        self.history.push(rec.clone());
        Ok(rec)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_arena::{ExecutionMode, OutputHeadPolicy};
    use crate::gguf::Gguf;
    use crate::gpu_arena::MigrationDirection;
    use crate::ops::argmax;
    use crate::testutil::make_qwen3_layers;

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    fn selected_gpu_backend() -> Option<Box<dyn Backend>> {
        let filter = std::env::var("STRATA_TEST_BACKENDS").ok();
        let wanted: Vec<String> = filter
            .as_deref()
            .map(|s| {
                s.split(',')
                    .map(|x| x.trim().to_ascii_lowercase())
                    .filter(|x| !x.is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let candidates = if wanted.is_empty() {
            vec![None]
        } else {
            wanted.into_iter().map(Some).collect()
        };
        for kind in candidates {
            if let Ok(b) = crate::backend::open(kind.as_deref(), 0) {
                if crate::gpu_arena::is_software_device_name(&b.device()) {
                    eprintln!(
                        "skipping software Vulkan adapter '{}' (physical GPU required)",
                        b.device()
                    );
                    continue;
                }
                return Some(b);
            }
        }
        None
    }

    #[test]
    fn qwen3_cpu_placement_and_descriptor_dedup_tied_head() {
        let path = std::env::temp_dir()
            .join(format!("strata_qwen3_mixed_cpu_{}.gguf", std::process::id()));
        make_qwen3_layers(&path, 2, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        let desc = build_qwen3_placement_desc(&m, None, 64, 16, CpuKvPrecision::F16).unwrap();
        assert_eq!(desc.arch, "qwen3");
        assert_eq!(desc.n_layer, 2);

        let controls = PlacementControls {
            strategy: Some(PlacementStrategy::Cpu),
            gpu_layers: Some(0),
            gpu_budget_bytes: None,
            output_head: None,
            diagnostics: true,
        };
        let mut mixed =
            MixedGpuModel::new(&m, None, None, 64, 16, 2, 0, CpuKvPrecision::F16, controls)
                .unwrap();
        assert_eq!(mixed.gpu_layers(), 0);
        assert_eq!(mixed.cpu_layers(), 2);
        assert_eq!(mixed.placement_plan().mode, ExecutionMode::CpuOnly);

        let mut ref_st = State::new_with_kv(&m.cfg, CpuKvPrecision::F16);
        let prompt = [1u32, 3, 5, 2];
        let want_pf = m.prefill(&mut ref_st, &prompt, &mut |_| {});
        let got_pf = mixed.prefill(&prompt).unwrap();
        assert_eq!(want_pf, got_pf);

        for &tok in &[4u32, 6, 1] {
            let want = m.step(&mut ref_st, tok);
            let got = mixed.step(tok).unwrap();
            assert_eq!(want, got);
        }
        drop(mixed);
        drop(m);
        drop(g);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn qwen3_mixed_boundaries_migration_and_rollback_on_physical_gpu() {
        if crate::cuda::kv_k_mode() != 0 || crate::cuda::kv_v_mode() != 0 {
            eprintln!("skipping: mixed placement requires symmetric f16 KV mode");
            return;
        }
        let Some(probe_gpu) = selected_gpu_backend() else {
            eprintln!("skipping GPU mixed Qwen3 test: no physical GPU backend available");
            return;
        };
        let backend_kind = probe_gpu.name().to_string();
        let dev_name = probe_gpu.device();
        eprintln!("running Qwen3 mixed placement + migration on {backend_kind} ({dev_name})");
        assert!(
            !crate::gpu_arena::is_software_device_name(&dev_name),
            "software adapter '{dev_name}' must never be accepted as physical GPU validation"
        );
        drop(probe_gpu);

        let path = std::env::temp_dir()
            .join(format!("strata_qwen3_mixed_gpu_{}.gguf", std::process::id()));
        make_qwen3_layers(&path, 2, 7);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let n_layer = m.cfg.n_layer;
        assert_eq!(n_layer, 2);

        let mut ref_st = State::new_with_kv(&m.cfg, CpuKvPrecision::F16);
        let prompt = [1u32, 2, 4, 3, 5];
        let ref_pf = m.prefill(&mut ref_st, &prompt, &mut |_| {});
        let mut ref_steps = Vec::new();
        for &t in &[2u32, 6, 1, 3] {
            ref_steps.push(m.step(&mut ref_st, t));
        }

        // 1. Static complete-layer boundaries: 0/2, 1/2, 2/2.
        for gpu_layers in 0..=n_layer {
            let bk = crate::backend::open(Some(&backend_kind), 0).unwrap();
            let controls = PlacementControls {
                strategy: Some(if gpu_layers == 0 {
                    PlacementStrategy::Cpu
                } else if gpu_layers == n_layer {
                    PlacementStrategy::Gpu
                } else {
                    PlacementStrategy::Mixed
                }),
                gpu_layers: Some(gpu_layers),
                gpu_budget_bytes: None,
                output_head: None,
                diagnostics: true,
            };
            let mut mixed = MixedGpuModel::new(
                &m,
                Some(bk),
                Some((Some(backend_kind.clone()), 0)),
                64,
                4,
                2,
                0,
                CpuKvPrecision::F16,
                controls,
            )
            .unwrap();
            assert_eq!(mixed.gpu_layers(), gpu_layers);
            assert_eq!(mixed.cpu_layers(), n_layer - gpu_layers);

            let pf = mixed.prefill(&prompt).unwrap();
            let diff_pf = max_abs_diff(&ref_pf, &pf);
            assert!(
                diff_pf < 2e-2 && argmax(&ref_pf) == argmax(&pf),
                "boundary gpu_layers={gpu_layers}: prefill diff={diff_pf}"
            );
            for (si, &t) in [2u32, 6, 1, 3].iter().enumerate() {
                let st = mixed.step(t).unwrap();
                let diff = max_abs_diff(&ref_steps[si], &st);
                assert!(
                    diff < 2e-2 && argmax(&ref_steps[si]) == argmax(&st),
                    "boundary gpu_layers={gpu_layers} step={si}: diff={diff}"
                );
            }
            if gpu_layers > 0 && gpu_layers < n_layer {
                assert!(mixed.placement_diagnostics().activation_transfer_bytes > 0);
            }
        }

        // 2. Dynamic promotion (0 -> 1 -> 2), injected fault rollback, and demotion (2 -> 1 -> 0) mid-generation.
        let bk = crate::backend::open(Some(&backend_kind), 0).unwrap();
        let mut mixed = MixedGpuModel::new(
            &m,
            Some(bk),
            Some((Some(backend_kind.clone()), 0)),
            64,
            4,
            2,
            0,
            CpuKvPrecision::F16,
            PlacementControls {
                strategy: Some(PlacementStrategy::Mixed),
                gpu_layers: Some(0),
                gpu_budget_bytes: None,
                output_head: None,
                diagnostics: true,
            },
        )
        .unwrap();
        assert_eq!(mixed.gpu_layers(), 0);

        let pf = mixed.prefill(&prompt).unwrap();
        assert!(max_abs_diff(&ref_pf, &pf) < 2e-2);

        // Promote 0 -> 1 after prefill and decode token 0.
        let rec01 = mixed.migrate_to_gpu_layers(1).unwrap();
        assert_eq!(
            rec01.direction,
            MigrationDirection::Promote { from: 0, to: 1 }
        );
        assert_eq!(mixed.gpu_layers(), 1);
        let s0 = mixed.step(2).unwrap();
        assert!(max_abs_diff(&ref_steps[0], &s0) < 2e-2);

        // Inject weight-upload fault during 1 -> 2 promotion: must roll back cleanly to 1/2 and stay usable!
        mixed.migration_fault = Some(QwenMigrationFault::WeightUpload(1));
        let err = mixed.migrate_to_gpu_layers(2).unwrap_err();
        assert!(err.previous_state_usable(), "expected clean rollback: {err}");
        assert_eq!(mixed.gpu_layers(), 1);
        assert_eq!(mixed.ledger().active_reservation, None);

        // Decode token 1 on the preserved 1/2 state to prove KV continuity after rollback.
        let s1 = mixed.step(6).unwrap();
        assert!(max_abs_diff(&ref_steps[1], &s1) < 2e-2);

        // Promote 1 -> 2 (FullGpu) and decode token 2.
        let rec12 = mixed.migrate_to_gpu_layers(2).unwrap();
        assert_eq!(
            rec12.direction,
            MigrationDirection::Promote { from: 1, to: 2 }
        );
        assert_eq!(mixed.gpu_layers(), 2);
        assert!(mixed.head_on_gpu());
        let s2 = mixed.step(1).unwrap();
        assert!(max_abs_diff(&ref_steps[2], &s2) < 2e-2);

        // Demote 2 -> 1 -> 0 and decode token 3 on pure CPU!
        let rec21 = mixed.migrate_to_gpu_layers(1).unwrap();
        assert_eq!(
            rec21.direction,
            MigrationDirection::Demote { from: 2, to: 1 }
        );
        assert_eq!(mixed.gpu_layers(), 1);
        let rec10 = mixed.migrate_to_gpu_layers(0).unwrap();
        assert_eq!(
            rec10.direction,
            MigrationDirection::Demote { from: 1, to: 0 }
        );
        assert_eq!(mixed.gpu_layers(), 0);
        let s3 = mixed.step(3).unwrap();
        assert!(max_abs_diff(&ref_steps[3], &s3) < 2e-2);
        assert_eq!(mixed.placement_diagnostics().promotions, 2);
        assert_eq!(mixed.placement_diagnostics().demotions, 2);
        assert_eq!(mixed.placement_diagnostics().rollbacks, 1);

        // 3. Inject sync failure during promotion: must poison state and reject further inference/migration.
        let bk2 = crate::backend::open(Some(&backend_kind), 0).unwrap();
        let mut poisoned_m = MixedGpuModel::new(
            &m,
            Some(bk2),
            Some((Some(backend_kind.clone()), 0)),
            64,
            4,
            2,
            0,
            CpuKvPrecision::F16,
            PlacementControls {
                strategy: Some(PlacementStrategy::Mixed),
                gpu_layers: Some(1),
                gpu_budget_bytes: None,
                output_head: None,
                diagnostics: false,
            },
        )
        .unwrap();
        poisoned_m.prefill(&[1, 2]).unwrap();
        poisoned_m.migration_fault = Some(QwenMigrationFault::SyncFail);
        let sync_err = poisoned_m.migrate_to_gpu_layers(2).unwrap_err();
        assert!(
            matches!(sync_err, MigrationError::RetainedPoisoned { .. }),
            "expected RetainedPoisoned, got {sync_err:?}"
        );
        assert!(!sync_err.previous_state_usable());
        assert!(poisoned_m.is_poisoned());
        assert!(poisoned_m.step(3).is_err(), "poisoned model must refuse further inference");
        assert!(
            poisoned_m.migrate_to_gpu_layers(0).is_err(),
            "poisoned model must refuse further migration"
        );

        drop(poisoned_m);
        drop(mixed);
        drop(m);
        drop(g);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn qwen3_independent_gpu_head_migration_and_greedy_argmax_on_physical_gpu() {
        if crate::cuda::kv_k_mode() != 0 || crate::cuda::kv_v_mode() != 0 {
            return;
        }
        let Some(probe_gpu) = selected_gpu_backend() else {
            return;
        };
        let backend_kind = probe_gpu.name().to_string();
        drop(probe_gpu);

        let path = std::env::temp_dir().join(format!(
            "strata_qwen3_indep_head_{}.gguf",
            std::process::id()
        ));
        make_qwen3_layers(&path, 2, 11);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        let mut ref_st = State::new_with_kv(&m.cfg, CpuKvPrecision::F16);
        let prompt = [1u32, 3, 2, 5];
        let ref_pf = m.prefill(&mut ref_st, &prompt, &mut |_| {});
        let mut ref_steps = Vec::new();
        for &t in &[4u32, 1, 6, 2] {
            ref_steps.push(m.step(&mut ref_st, t));
        }

        // 1. Validate (0, GPU), (1, GPU), (2, CPU), (2, GPU) + GPU greedy argmax.
        for (gpu_layers, head_policy) in [
            (0usize, OutputHeadPolicy::Gpu),
            (1, OutputHeadPolicy::Gpu),
            (2, OutputHeadPolicy::Cpu),
            (2, OutputHeadPolicy::Gpu),
        ] {
            let bk = crate::backend::open(Some(&backend_kind), 0).unwrap();
            let controls = PlacementControls {
                strategy: Some(PlacementStrategy::Mixed),
                gpu_layers: Some(gpu_layers),
                gpu_budget_bytes: None,
                output_head: Some(head_policy),
                diagnostics: true,
            };
            let mut mixed = MixedGpuModel::new(
                &m,
                Some(bk),
                Some((Some(backend_kind.clone()), 0)),
                64,
                4,
                2,
                0,
                CpuKvPrecision::F16,
                controls,
            )
            .unwrap();
            assert_eq!(mixed.gpu_layers(), gpu_layers);
            assert_eq!(mixed.head_on_gpu(), head_policy == OutputHeadPolicy::Gpu);
            if gpu_layers == 0 {
                assert_eq!(mixed.placement_plan().planned_kv_device_bytes, 0);
            }
            let pf = mixed.prefill(&prompt).unwrap();
            assert!(max_abs_diff(&ref_pf, &pf) < 2e-2 && argmax(&ref_pf) == argmax(&pf));
            let s0 = mixed.step(4).unwrap();
            assert!(max_abs_diff(&ref_steps[0], &s0) < 2e-2 && argmax(&ref_steps[0]) == argmax(&s0));
            let g1 = mixed.step_greedy(1).unwrap();
            assert_eq!(g1 as usize, argmax(&ref_steps[1]));
            if head_policy == OutputHeadPolicy::Gpu {
                assert!(mixed.placement_diagnostics().argmax_readback_bytes >= 4);
            }
        }

        // 2. Independent head migration: (0, CPU) -> (0, GPU) -> (1, GPU) -> (0, GPU) -> (0, CPU).
        let bk = crate::backend::open(Some(&backend_kind), 0).unwrap();
        let mut mixed = MixedGpuModel::new(
            &m,
            Some(bk),
            Some((Some(backend_kind.clone()), 0)),
            64,
            4,
            2,
            0,
            CpuKvPrecision::F16,
            PlacementControls {
                strategy: Some(PlacementStrategy::Mixed),
                gpu_layers: Some(0),
                gpu_budget_bytes: None,
                output_head: Some(OutputHeadPolicy::Cpu),
                diagnostics: true,
            },
        )
        .unwrap();
        let pf = mixed.prefill(&prompt).unwrap();
        assert!(max_abs_diff(&ref_pf, &pf) < 2e-2);

        let r1 = mixed.migrate_output_head(true).unwrap();
        assert!(r1.head_changed && mixed.gpu_layers() == 0 && mixed.head_on_gpu());
        let s0 = mixed.step(4).unwrap();
        assert!(max_abs_diff(&ref_steps[0], &s0) < 2e-2);

        let _ = mixed.migrate_placement(Some(1), Some(true)).unwrap();
        assert!(mixed.gpu_layers() == 1 && mixed.head_on_gpu());
        let s1 = mixed.step(1).unwrap();
        assert!(max_abs_diff(&ref_steps[1], &s1) < 2e-2);

        let _ = mixed.migrate_placement(Some(0), Some(true)).unwrap();
        assert!(mixed.gpu_layers() == 0 && mixed.head_on_gpu());
        let s2 = mixed.step(6).unwrap();
        assert!(max_abs_diff(&ref_steps[2], &s2) < 2e-2);

        let r4 = mixed.migrate_output_head(false).unwrap();
        assert!(r4.head_changed && mixed.gpu_layers() == 0 && !mixed.head_on_gpu());
        let s3 = mixed.step(2).unwrap();
        assert!(max_abs_diff(&ref_steps[3], &s3) < 2e-2);

        drop(mixed);
        drop(m);
        drop(g);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    #[ignore = "requires local /opt/models/Qwen3-0.6B-IQ3_XXS.gguf and physical Vulkan GPU"]
    fn qwen3_iq3_xxs_teacher_forced_parity_diagnostic() {
        let model_path = std::path::Path::new("/opt/models/Qwen3-0.6B-IQ3_XXS.gguf");
        let g = Gguf::open(model_path).unwrap();
        let m = Model::load(&g).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        let prompt_text = "The quick brown fox jumps over the lazy dog. In computer architecture, memory hierarchy balances latency and bandwidth across caches, main memory, and accelerators. ".repeat(4);
        let mut ids = tok.encode(&prompt_text).unwrap();
        ids.truncate(32);

        // CPU 0/28 reference: prefill 32 tokens + greedy generate 8 tokens.
        let mut cpu_st = State::new_with_kv(&m.cfg, CpuKvPrecision::F16);
        let mut ref_logits = Vec::new();
        let mut ref_toks = Vec::new();
        let l0 = m.prefill(&mut cpu_st, &ids, &mut |_| {});
        let mut next = argmax(&l0) as u32;
        ref_logits.push(l0);
        ref_toks.push(next);
        for _ in 1..8 {
            let l = m.step(&mut cpu_st, next);
            next = argmax(&l) as u32;
            ref_logits.push(l);
            ref_toks.push(next);
        }

        let top2 = |v: &[f32]| -> (usize, f32, usize, f32) {
            let mut b1 = (0usize, f32::NEG_INFINITY);
            let mut b2 = (0usize, f32::NEG_INFINITY);
            for (i, &x) in v.iter().enumerate() {
                if x > b1.1 { b2 = b1; b1 = (i, x); } else if x > b2.1 { b2 = (i, x); }
            }
            (b1.0, b1.1, b2.0, b2.1)
        };

        for (label, gpu_layers, head_policy) in [
            ("0/28_gpu_head", 0usize, OutputHeadPolicy::Gpu),
            ("7/28_cpu_head", 7, OutputHeadPolicy::Cpu),
            ("7/28_gpu_head", 7, OutputHeadPolicy::Gpu),
            ("28/28_cpu_head", 28, OutputHeadPolicy::Cpu),
            ("28/28_gpu_head", 28, OutputHeadPolicy::Gpu),
        ] {
            let bk = crate::backend::open(Some("vulkan"), 0).unwrap();
            let mut mixed = MixedGpuModel::new(
                &m,
                Some(bk),
                Some((Some("vulkan".into()), 0)),
                256,
                32,
                0,
                0,
                CpuKvPrecision::F16,
                PlacementControls {
                    strategy: Some(PlacementStrategy::Mixed),
                    gpu_layers: Some(gpu_layers),
                    gpu_budget_bytes: None,
                    output_head: Some(head_policy),
                    diagnostics: false,
                },
            )
            .unwrap();
            // Teacher-forced comparison on exact CPU reference tokens.
            let mut first_div = None;
            let mut max_diff_all = 0.0f32;
            for step_i in 0..8 {
                let got = if step_i == 0 {
                    mixed.prefill(&ids).unwrap()
                } else {
                    mixed.step(ref_toks[step_i - 1]).unwrap()
                };
                let diff = max_abs_diff(&ref_logits[step_i], &got);
                max_diff_all = max_diff_all.max(diff);
                let (c1, cv1, c2, cv2) = top2(&ref_logits[step_i]);
                let (g1, gv1, g2, gv2) = top2(&got);
                if c1 != g1 && first_div.is_none() {
                    first_div = Some((step_i, c1, cv1 - cv2, g1, gv1 - gv2, diff, c2, g2));
                }
            }
            eprintln!("PARITY[{label}]: max_abs_diff={max_diff_all:.6} first_div={first_div:?}");
        }
    }
}
