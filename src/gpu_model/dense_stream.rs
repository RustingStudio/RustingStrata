//! Backend-independent dense layer streaming (`--resident-layers N`, `--weight-stream sync|async`).
//!
//! Keeps the first `resident_layers` transformer blocks resident in VRAM, packs the remaining
//! `resident_layers..n_layer` layers into a 4096-byte page-aligned host RAM slab (with F16->F32
//! conversion performed once at pack time), and streams layers into one or two reusable GPU
//! staging buffers with independent per-slot tensor views:
//! - `sync` (1 buffer, prefetch 0): synchronous reference baseline (`gpu.sync()` before
//!   overwrite and after H2D).
//! - `async` (1 or 2 buffers, prefetch 0 or 1): native asynchronous copy-queue transfers with
//!   GPU-side ready/consumed event dependencies (`copy_beside` / `copy_independent` / `copy_join` /
//!   `copy_waits` / `main_mark`), optional 1-layer lookahead on dedicated copy queues, and zero
//!   per-layer global CPU-GPU sync.

use super::{arena, prefill, LayerKind};
use crate::backend::{upload_type, AsyncCopyCapability, Backend, Buf, GpuTensor};
use crate::config::ModelConfig;
use crate::cpu_worker::TMAX;
use crate::model::Model;
use crate::quant::{dequant_row, GgmlType};
use anyhow::{ensure, Context};
use memmap2::MmapMut;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::mem::size_of;
use std::time::Instant;

pub(super) const STREAM_ALIGN: usize = arena::CHUNK_ALIGN;
pub(super) const HOST_PAGE_ALIGN: usize = 4096;

/// Dense weight streaming transfer mode (`--weight-stream sync|async`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightStreamMode {
    Sync,
    Async,
}

impl WeightStreamMode {
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "sync" => Ok(Self::Sync),
            "async" => Ok(Self::Async),
            other => anyhow::bail!("unsupported --weight-stream {other:?} (expected sync or async)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Sync => "sync",
            Self::Async => "async",
        }
    }
}

/// Validated dense weight streaming execution parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WeightStreamConfig {
    pub mode: WeightStreamMode,
    pub buffers: usize,
    pub prefetch: usize,
}

impl Default for WeightStreamConfig {
    fn default() -> Self {
        Self::sync()
    }
}

impl WeightStreamConfig {
    pub const fn sync() -> Self {
        Self {
            mode: WeightStreamMode::Sync,
            buffers: 1,
            prefetch: 0,
        }
    }

    pub const fn async_single() -> Self {
        Self {
            mode: WeightStreamMode::Async,
            buffers: 1,
            prefetch: 0,
        }
    }

    pub const fn async_double() -> Self {
        Self {
            mode: WeightStreamMode::Async,
            buffers: 2,
            prefetch: 0,
        }
    }

    pub const fn async_double_prefetch() -> Self {
        Self {
            mode: WeightStreamMode::Async,
            buffers: 2,
            prefetch: 1,
        }
    }

    pub(crate) fn new(mode: WeightStreamMode, buffers: usize, prefetch: usize) -> anyhow::Result<Self> {
        let cfg = Self {
            mode,
            buffers,
            prefetch,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Resolve streaming parameters from CLI mode and optional environment variable strings
    /// (`STRATA_WEIGHT_BUFFERS=1|2`, `STRATA_WEIGHT_PREFETCH=0|1`).
    pub fn resolve(
        mode: WeightStreamMode,
        buffers_env: Option<&str>,
        prefetch_env: Option<&str>,
    ) -> anyhow::Result<Self> {
        let buffers = match buffers_env.map(str::trim) {
            None => match mode {
                WeightStreamMode::Sync => 1,
                WeightStreamMode::Async => 2,
            },
            Some(s) => s.parse::<usize>().with_context(|| {
                format!("invalid STRATA_WEIGHT_BUFFERS={s:?} (expected 1 or 2)")
            })?,
        };
        let prefetch = match prefetch_env.map(str::trim) {
            None => 0,
            Some(s) => s.parse::<usize>().with_context(|| {
                format!("invalid STRATA_WEIGHT_PREFETCH={s:?} (expected 0 or 1)")
            })?,
        };
        Self::new(mode, buffers, prefetch)
    }

    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        ensure!(
            self.buffers == 1 || self.buffers == 2,
            "invalid STRATA_WEIGHT_BUFFERS={} (expected 1 or 2)",
            self.buffers
        );
        ensure!(
            self.prefetch <= 1,
            "unsupported STRATA_WEIGHT_PREFETCH={} (expected 0 or 1)",
            self.prefetch
        );
        if self.mode == WeightStreamMode::Sync {
            ensure!(
                self.buffers == 1,
                "--weight-stream sync requires STRATA_WEIGHT_BUFFERS=1 (got {}); use --weight-stream async for double buffering",
                self.buffers
            );
            ensure!(
                self.prefetch == 0,
                "--weight-stream sync requires STRATA_WEIGHT_PREFETCH=0 (got {}); use --weight-stream async for lookahead",
                self.prefetch
            );
        }
        if self.prefetch > 0 {
            ensure!(
                self.buffers == 2,
                "STRATA_WEIGHT_PREFETCH={} requires STRATA_WEIGHT_BUFFERS=2 (got {})",
                self.prefetch,
                self.buffers
            );
        }
        Ok(())
    }
}

/// Verify that `gpu` explicitly supports the requested dense weight streaming configuration.
pub(crate) fn validate_backend_capability(
    gpu: &dyn Backend,
    config: WeightStreamConfig,
) -> anyhow::Result<AsyncCopyCapability> {
    config.validate()?;
    let cap = gpu.async_copy_capability();
    if config.mode == WeightStreamMode::Async {
        ensure!(
            cap.is_supported(),
            "backend '{}' ({}) does not support --weight-stream async (capability: {}); refusing silent fallback to sync",
            gpu.name(),
            gpu.device(),
            cap.as_str()
        );
    }
    Ok(cap)
}

/// Sequence health state for streamed dense execution.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum StreamHealth {
    Ready,
    ResetRequired,
    ReloadRequired,
}

/// Per-slot staging lifecycle state (ready/consumed ownership guard).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum SlotState {
    Idle,
    /// Dedicated-queue transfer submitted ahead of consumption; `copy_join()` pending.
    Prefetching(usize),
    InUse(usize),
    /// Single slot, previous reader on the main queue.
    Consumed,
    /// Double buffering, wait only for this slot's reader.
    Marked(usize),
}

pub(super) struct StagingSlot {
    pub(super) buf: Buf,
    pub(super) state: Cell<SlotState>,
}

impl StagingSlot {
    fn new(buf: Buf) -> Self {
        Self { buf, state: Cell::new(SlotState::Idle) }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum StreamFault {
    BeforeCopyJoin(usize),
    AfterUpload(usize),
    AfterRecurrent(usize),
    BetweenLayers(usize),
    ReadLogits,
    FinalSync,
    ResetSync,
}

/// Byte slice description of one tensor within a packed streamed-layer staging buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WeightLayout {
    pub(super) ty: GgmlType,
    pub(super) bytes: usize,
    pub(super) offset: usize,
}

impl WeightLayout {
    pub(super) fn place(&mut self, end: &mut usize) -> anyhow::Result<()> {
        self.offset = end
            .checked_next_multiple_of(STREAM_ALIGN)
            .context("dense stream offset overflow")?;
        *end = self
            .offset
            .checked_add(self.bytes)
            .context("dense stream extent overflow")?;
        Ok(())
    }

    pub(super) fn view(&self, buf: &Buf) -> anyhow::Result<Buf> {
        let view = buf.view(self.offset, self.bytes)?;
        ensure!(view.addr().is_multiple_of(STREAM_ALIGN as u64), "misaligned dense stream tensor view");
        Ok(view)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PackedStreamSpec {
    pub(super) il: usize,
    pub(super) name: &'static str,
    pub(super) source_ty: GgmlType,
    pub(super) compute: WeightLayout,
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) scale: f32,
}

/// Explicit per-tensor static placement plan for dense weight streaming.
///
/// Decouples resident vs. streamed placement from a contiguous `0..resident_layers` prefix so
/// individual complete tensors, indivisible fused groups, or whole layers anywhere in the model
/// can be statically resident while remaining tensors stream through compact per-layer packages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DensePlacementPlan {
    pub total_layers: usize,
    /// Resident tensors identified by `(physical_layer, canonical_tensor_suffix)`.
    pub resident_tensors: HashSet<(usize, &'static str)>,
}

impl DensePlacementPlan {
    /// Standard contiguous prefix placement: layers `0..resident_layers` fully resident,
    /// layers `resident_layers..n_layer` fully streamed.
    pub fn prefix(m: &Model<'_>, resident_layers: usize) -> anyhow::Result<Self> {
        validate_resident_layers(m, resident_layers)?;
        let mut resident_tensors = HashSet::new();
        for il in 0..resident_layers {
            for name in layer_dense_tensor_names(m, il) {
                resident_tensors.insert((il, name));
            }
        }
        Ok(Self {
            total_layers: m.cfg.n_layer,
            resident_tensors,
        })
    }

    /// Fully resident dense placement (no streamed dense tensors).
    pub fn full_resident(m: &Model<'_>) -> anyhow::Result<Self> {
        Self::prefix(m, m.cfg.n_layer)
    }

    /// Prefix placement plus explicit additional resident tensors (expanding fused GGUF tensor
    /// groups atomically so split views from one fused tensor are promoted together).
    pub fn with_promoted(
        m: &Model<'_>,
        resident_layers: usize,
        promoted: &[(usize, &'static str)],
    ) -> anyhow::Result<Self> {
        let mut plan = Self::prefix(m, resident_layers)?;
        for &(il, name) in promoted {
            ensure!(il < m.cfg.n_layer, "promoted layer {il} out of bounds (0..{})", m.cfg.n_layer);
            for member in indivisible_tensor_group(m, il, name) {
                plan.resident_tensors.insert((il, member));
            }
        }
        Ok(plan)
    }

    pub fn is_resident(&self, il: usize, name: &str) -> bool {
        self.resident_tensors.contains(&(il, name))
    }

    /// Number of layers that have zero streamed dense tensors (fully resident).
    pub fn fully_resident_layer_count(&self, m: &Model<'_>) -> usize {
        (0..self.total_layers)
            .filter(|&il| layer_dense_tensor_names(m, il).into_iter().all(|name| self.is_resident(il, name)))
            .count()
    }
}

/// All dense tensor suffixes belonging to layer `il` (including optional QSA, PLE, and shared experts).
pub(super) fn layer_dense_tensor_names(m: &Model<'_>, il: usize) -> Vec<&'static str> {
    let mut names = stream_layer_tensors(&m.cfg, il);
    if m.cfg.layers[il] != LayerKind::Delta
        && m.cfg.idx_top_k > 0
        && m.w.layer(il, "indexer.k_proj.weight").is_ok()
    {
        names.extend([
            "indexer.k_proj.weight",
            "indexer.q_proj.weight",
            "indexer.k_norm.weight",
            "indexer.q_norm.weight",
        ]);
    }
    if m.w.layer(il, "ple_key.weight").is_ok() {
        names.extend([
            "ple_key.weight",
            "ple_value.weight",
            "ple_norm_key.weight",
            "ple_norm_query.weight",
            "ple_norm_conv.weight",
            "ple_conv1d.weight",
        ]);
    }
    if m.cfg.is_moe_layer(il) && m.w.layer(il, "ffn_up_shexp.weight").is_ok() {
        names.extend(["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"]);
        if m.w.layer(il, "ffn_gate_inp_shexp.weight").is_ok() {
            names.push("ffn_gate_inp_shexp.weight");
        }
    }
    names
}

/// Return the indivisible tensor group containing `(il, name)`: when the GGUF stores a fused
/// tensor split into canonical views by `Weights::new_with_aux`, keep its member views together.
pub(super) fn indivisible_tensor_group(m: &Model<'_>, il: usize, name: &'static str) -> Vec<&'static str> {
    let has_raw = |suffix: &str| m.w.g.tensors.contains_key(&format!("blk.{il}.{suffix}"));
    match name {
        "attn_qkv.weight" | "attn_gate.weight" if has_raw("attn_qkv_gate.weight") => {
            vec!["attn_qkv.weight", "attn_gate.weight"]
        }
        "ssm_beta.weight" | "ssm_alpha.weight"
            if has_raw("ssm_beta_alpha.weight") || has_raw("ssm_ba.weight") =>
        {
            vec!["ssm_beta.weight", "ssm_alpha.weight"]
        }
        "hc_attn_down.weight" | "hc_attn_inject.weight" if has_raw("hc_attn_down_inject.weight") => {
            vec!["hc_attn_down.weight", "hc_attn_inject.weight"]
        }
        "hc_ffn_down.weight" | "hc_ffn_inject.weight" if has_raw("hc_ffn_down_inject.weight") => {
            vec!["hc_ffn_down.weight", "hc_ffn_inject.weight"]
        }
        _ => vec![name],
    }
}

/// A validated metadata-only description shared by budget checks and packing.
pub(super) struct DenseStreamLayout {
    pub(super) resident_layers: usize,
    pub(super) placement: DensePlacementPlan,
    pub(super) streamed_layers: Vec<usize>,
    pub(super) layer_to_stream_idx: Vec<Option<usize>>,
    max_bytes: usize,
    total_bytes: usize,
    layer_ranges: Vec<(usize, usize)>,
    specs: Vec<PackedStreamSpec>,
}

impl DenseStreamLayout {
    /// Compute the required GPU staging capacity (in bytes) for each slot under
    /// `slot_index = stream_index % buffer_count`.
    pub(super) fn slot_capacities(&self, buffers: usize) -> Vec<usize> {
        slot_capacities_for_ranges(&self.layer_ranges, buffers)
    }

    pub(super) fn has_streamed_layers(&self) -> bool {
        !self.streamed_layers.is_empty()
    }
}

pub(super) struct PackedDenseStream {
    pub(super) resident_layers: usize,
    pub(super) streamed_layers: Vec<usize>,
    pub(super) layer_to_stream_idx: Vec<Option<usize>>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) max_bytes: usize,
    pub(super) host_slab: MmapMut,
    pub(super) layer_ranges: Vec<(usize, usize)>,
    pub(super) specs: Vec<PackedStreamSpec>,
}

impl PackedDenseStream {
    pub(super) fn slot_capacities(&self, buffers: usize) -> Vec<usize> {
        slot_capacities_for_ranges(&self.layer_ranges, buffers)
    }
}

fn slot_capacities_for_ranges(layer_ranges: &[(usize, usize)], buffers: usize) -> Vec<usize> {
    if layer_ranges.is_empty() || buffers == 0 {
        return Vec::new();
    }
    let mut caps = vec![0usize; buffers];
    for (stream_idx, &(start, end)) in layer_ranges.iter().enumerate() {
        let slot_idx = stream_idx % buffers;
        caps[slot_idx] = caps[slot_idx].max(end - start);
    }
    caps
}

/// Measured runtime process RSS / HWM snapshot (`(VmRSS, VmHWM)` in bytes) on Linux.
pub(crate) fn process_memory_bytes() -> (Option<u64>, Option<u64>) {
    #[cfg(target_os = "linux")]
    {
        let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
            return (None, None);
        };
        let parse_kb = |prefix: &str| {
            status.lines().find_map(|line| {
                line.strip_prefix(prefix)?
                    .trim()
                    .strip_suffix("kB")?
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .map(|kb| kb << 10)
            })
        };
        (parse_kb("VmRSS:"), parse_kb("VmHWM:"))
    }
    #[cfg(not(target_os = "linux"))]
    {
        (None, None)
    }
}

/// Detailed dense streaming configuration, H2D accounting, synchronization, and timing telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseStreamStats {
    pub resident_layers: usize,
    pub total_layers: usize,
    pub mode: WeightStreamMode,
    pub buffers: usize,
    pub prefetch: usize,
    pub capability: AsyncCopyCapability,
    pub copy_queue_overlap: bool,
    pub staging_slot_bytes: usize,
    pub staging_total_bytes: usize,
    pub staging_slot_capacities: [usize; 2],
    pub packed_host_bytes: usize,
    pub host_slab_bytes: usize,
    pub host_pinned: bool,
    pub pinned_host_bytes: usize,
    pub htod_bytes: u64,
    pub htod_transfers: u64,
    pub per_layer_host_syncs: u64,
    pub consumed_waits: u64,
    pub ready_waits: u64,
    pub slot_transfers: [u64; 2],
    /// Transfers submitted on a dedicated copy queue while the alternate staging slot had pending
    /// or active compute work (schedule overlap opportunity, not measured GPU timestamp overlap).
    pub overlap_opportunities: u64,
    pub ping_pong_switches: u64,
    pub transfer_submit_ns: u64,
    pub sync_wait_ns: u64,
    pub layer_compute_dispatch_ns: u64,
    pub op_wall_ns: u64,
    pub device_op_ns: u64,
    pub device_op_samples: u64,
    pub measured_rss_bytes: Option<u64>,
    pub measured_hwm_bytes: Option<u64>,
}

/// Runtime state for synchronous and asynchronous dense layer streaming.
pub(super) struct DenseStream {
    pub(super) resident_layers: usize,
    pub(super) streamed_layers: Vec<usize>,
    pub(super) layer_to_stream_idx: Vec<Option<usize>>,
    pub(super) config: WeightStreamConfig,
    pub(super) capability: AsyncCopyCapability,
    pub(super) copy_queue_overlap: bool,
    pub(super) slots: Vec<StagingSlot>,
    pub(super) slot_bytes: usize,
    pub(super) host_slab: MmapMut,
    pub(super) layer_ranges: Vec<(usize, usize)>,
    pub(super) host_pinned: bool,
    pub(super) htod_bytes: Cell<u64>,
    pub(super) htod_transfers: Cell<u64>,
    pub(super) per_layer_host_syncs: Cell<u64>,
    pub(super) consumed_waits: Cell<u64>,
    pub(super) ready_waits: Cell<u64>,
    pub(super) slot_transfers: [Cell<u64>; 2],
    pub(super) overlap_opportunities: Cell<u64>,
    pub(super) ping_pong_switches: Cell<u64>,
    pub(super) transfer_submit_ns: Cell<u64>,
    pub(super) sync_wait_ns: Cell<u64>,
    pub(super) layer_compute_dispatch_ns: Cell<u64>,
    pub(super) op_wall_ns: Cell<u64>,
    pub(super) device_op_ns: Cell<u64>,
    pub(super) device_op_samples: Cell<u64>,
    pub(super) last_slot: Cell<Option<usize>>,
    pub(super) active_layer_start: Cell<Option<Instant>>,
    pub(super) health: StreamHealth,
    pub(super) saved_valid: bool,
    pub(super) in_operation: bool,
    #[cfg(test)]
    pub(super) fault: Cell<Option<StreamFault>>,
}

impl DenseStream {
    /// Register only after all fallible load steps. GpuModel drains DMA before unregistering on drop.
    pub(super) fn pin_slab(&mut self, gpu: &dyn Backend) {
        if self.config.mode != WeightStreamMode::Async || self.host_slab.is_empty()
            || !matches!(gpu.name(), "cuda" | "hip") { return; }
        match gpu.pin_host_rw(&self.host_slab) {
            Ok(true) => self.host_pinned = true,
            Ok(false) => crate::say!("dense streaming: {} could not pin host slab, using the staging ring", gpu.name()),
            Err(e) => crate::say!("dense streaming: {} host registration failed ({e:#}), using the staging ring", gpu.name()),
        }
    }

    pub(super) fn stream_idx_for_layer(&self, il: usize) -> Option<usize> {
        self.layer_to_stream_idx.get(il).copied().flatten()
    }

    /// Locate the next physical layer after `after_il` that requires streaming (non-contiguous
    /// schedule support used by RS25-B lookahead).
    pub(super) fn next_streamed_layer(&self, after_il: usize) -> Option<usize> {
        let pos = self.streamed_layers.partition_point(|&il| il <= after_il);
        self.streamed_layers.get(pos).copied()
    }

    pub(super) fn slot_for_stream_idx(&self, idx: usize) -> usize {
        idx % self.slots.len()
    }

    pub(super) fn layer_slice(&self, idx: usize) -> anyhow::Result<&[u8]> {
        let &(start, end) = self
            .layer_ranges
            .get(idx)
            .with_context(|| format!("dense stream missing packed layer offset for index {idx}"))?;
        let slab = self.host_slab.as_ref();
        ensure!(
            end <= slab.len() && start <= end,
            "dense stream layer range [{start}..{end}) out of host slab bounds ({})",
            slab.len()
        );
        Ok(&slab[start..end])
    }

    pub(super) fn mark_all_slots_idle(&self) {
        for slot in &self.slots {
            slot.state.set(SlotState::Idle);
        }
        self.last_slot.set(None);
        self.active_layer_start.set(None);
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn record_transfer(
        &self,
        slot_idx: usize,
        bytes: usize,
        submit_ns: u64,
        wait_ns: u64,
        host_syncs: u64,
        consumed_waits: u64,
        ready_waits: u64,
        overlap_opportunity: bool,
        ping_pong_switch: bool,
    ) -> anyhow::Result<()> {
        self.htod_bytes.set(
            self.htod_bytes
                .get()
                .checked_add(u64::try_from(bytes)?)
                .context("dense stream H2D byte counter overflow")?,
        );
        self.htod_transfers.set(
            self.htod_transfers
                .get()
                .checked_add(1)
                .context("dense stream H2D transfer counter overflow")?,
        );
        self.per_layer_host_syncs
            .set(self.per_layer_host_syncs.get().saturating_add(host_syncs));
        self.consumed_waits
            .set(self.consumed_waits.get().saturating_add(consumed_waits));
        self.ready_waits
            .set(self.ready_waits.get().saturating_add(ready_waits));
        if let Some(counter) = self.slot_transfers.get(slot_idx) {
            counter.set(counter.get().saturating_add(1));
        }
        if overlap_opportunity {
            self.overlap_opportunities
                .set(self.overlap_opportunities.get().saturating_add(1));
        }
        if ping_pong_switch {
            self.ping_pong_switches
                .set(self.ping_pong_switches.get().saturating_add(1));
        }
        self.transfer_submit_ns
            .set(self.transfer_submit_ns.get().saturating_add(submit_ns));
        self.sync_wait_ns
            .set(self.sync_wait_ns.get().saturating_add(wait_ns));
        Ok(())
    }

    pub(super) fn lookahead_enabled(&self) -> bool {
        self.config.mode == WeightStreamMode::Async
            && self.config.prefetch > 0
            && self.copy_queue_overlap
            && !self.slots.is_empty()
            && (self.slots.len() >= 2 || self.resident_layers > 0)
    }

    pub(super) fn effective_prefetch(&self) -> usize {
        if self.lookahead_enabled() {
            self.config.prefetch
        } else {
            0
        }
    }

    pub(super) fn record_ready_wait(&self, wait_ns: u64) {
        self.ready_waits.set(self.ready_waits.get().saturating_add(1));
        self.sync_wait_ns.set(self.sync_wait_ns.get().saturating_add(wait_ns));
    }

    pub(super) fn record_sync_wait(&self, ns: u64) {
        self.sync_wait_ns.set(self.sync_wait_ns.get().saturating_add(ns));
    }

    pub(super) fn record_op_timing(&self, wall_ns: u64, device_ns: Option<u64>) {
        self.op_wall_ns.set(self.op_wall_ns.get().saturating_add(wall_ns));
        if let Some(d_ns) = device_ns {
            self.device_op_ns.set(self.device_op_ns.get().saturating_add(d_ns));
            self.device_op_samples
                .set(self.device_op_samples.get().saturating_add(1));
        }
    }

    pub(super) fn staging_total_bytes(&self) -> usize {
        self.slots.iter().map(|s| s.buf.len()).sum()
    }

    pub(super) fn stats(&self, total_layers: usize) -> DenseStreamStats {
        let (rss, hwm) = process_memory_bytes();
        let mut staging_slot_capacities = [0usize; 2];
        for (dst, slot) in staging_slot_capacities.iter_mut().zip(&self.slots) {
            *dst = slot.buf.len();
        }
        DenseStreamStats {
            resident_layers: self.resident_layers,
            total_layers,
            mode: self.config.mode,
            buffers: self.slots.len(),
            prefetch: self.effective_prefetch(),
            capability: self.capability,
            copy_queue_overlap: self.copy_queue_overlap,
            staging_slot_bytes: self.slot_bytes,
            staging_total_bytes: self.staging_total_bytes(),
            staging_slot_capacities,
            packed_host_bytes: self.layer_ranges.last().map_or(0, |&(_, end)| end),
            host_slab_bytes: self.host_slab.len(),
            host_pinned: self.host_pinned,
            pinned_host_bytes: if self.host_pinned { self.host_slab.len() } else { 0 },
            htod_bytes: self.htod_bytes.get(),
            htod_transfers: self.htod_transfers.get(),
            per_layer_host_syncs: self.per_layer_host_syncs.get(),
            consumed_waits: self.consumed_waits.get(),
            ready_waits: self.ready_waits.get(),
            slot_transfers: [self.slot_transfers[0].get(), self.slot_transfers[1].get()],
            overlap_opportunities: self.overlap_opportunities.get(),
            ping_pong_switches: self.ping_pong_switches.get(),
            transfer_submit_ns: self.transfer_submit_ns.get(),
            sync_wait_ns: self.sync_wait_ns.get(),
            layer_compute_dispatch_ns: self.layer_compute_dispatch_ns.get(),
            op_wall_ns: self.op_wall_ns.get(),
            device_op_ns: self.device_op_ns.get(),
            device_op_samples: self.device_op_samples.get(),
            measured_rss_bytes: rss,
            measured_hwm_bytes: hwm,
        }
    }
}

/// Estimated VRAM and owned host RAM budget for a dense load with `resident_layers` resident layers.
/// These values are geometry-derived estimates (not measured runtime peaks).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseStreamBudget {
    pub(super) resident_layers: usize,
    pub(super) n_layer: usize,
    pub(super) mode: WeightStreamMode,
    pub(super) staging_buffers: usize,
    pub(super) prefetch: usize,
    pub(super) resident_weights: usize,
    pub(super) resident_dense_alloc_bytes: usize,
    pub(super) arena_enabled: bool,
    pub(super) lm_head: usize,
    pub(super) required_experts: usize,
    pub(super) staging_slot: usize,
    pub(super) staging: usize,
    pub(super) staging_alloc_bytes: usize,
    pub(super) staging_slot_capacities: [usize; 2],
    pub(super) packed_host: usize,
    pub(super) host_slab_bytes: usize,
    pub(super) pinned_host_target: usize,
    pub(super) mapped_host: usize,
    pub(super) host_scratch: usize,
    pub(super) kv: usize,
    pub(super) recurrent: usize,
    pub(super) scratch: usize,
    pub(super) runtime_reserve: usize,
    pub(super) margin: usize,
}

impl DenseStreamBudget {
    /// Pinned transfer staging ring held in host memory by GPU backends that maintain one.
    pub(super) fn pinned_ring_bytes(backend_name: &str) -> usize {
        match backend_name {
            "cuda" | "hip" | "vulkan" => 64 << 20,
            _ => 0,
        }
    }

    /// Estimated total page-locked (pinned) host memory required: backend transfer ring plus
    /// direct-DMA pinned weight slab when async mode registers the host slab (CUDA/HIP).
    pub(super) fn estimated_pinned_host_bytes(&self, backend_name: &str) -> anyhow::Result<usize> {
        Self::pinned_ring_bytes(backend_name)
            .checked_add(self.pinned_host_target)
            .context("dense stream pinned host RAM budget overflow")
    }

    /// Estimated owned host RAM required by dense streaming (`host_slab_bytes` + backend transfer ring
    /// + host scratch + saved recurrent copies). Note that `pinned_host_target` locks `host_slab_bytes`
    /// in place (it is not a second host allocation). Excludes OS-evictable mmapped GGUF pages (`mapped_host`).
    pub(super) fn host_bytes(&self, backend_name: &str) -> anyhow::Result<usize> {
        let mut total = self.host_slab_bytes;
        for bytes in [
            Self::pinned_ring_bytes(backend_name),
            self.host_scratch,
            self.recurrent,
            self.recurrent,
        ] {
            total = total
                .checked_add(bytes)
                .context("dense stream host RAM budget overflow")?;
        }
        Ok(total)
    }

    /// Estimated minimum owned host RAM for this load, before optional prompt-cache storage.
    /// The GGUF mapping remains separate because its pages are evictable.
    pub fn total_host_bytes(&self, model_owned: usize, backend_name: &str) -> anyhow::Result<usize> {
        model_owned
            .checked_add(self.host_bytes(backend_name)?)
            .context("dense stream total owned host RAM budget overflow")
    }

    /// State and scratch still to be allocated, excluding reserves held by the caller.
    pub(super) fn pending_bytes(&self, saved_allocated: bool, scratch_reserved: bool) -> anyhow::Result<usize> {
        let saved = if saved_allocated { 0 } else { self.recurrent };
        let scratch = if scratch_reserved { 0 } else { self.runtime_reserve };
        saved.checked_add(scratch).context("dense stream runtime VRAM reserve overflow")
    }

    pub(super) fn post_load_reserve(&self, saved_allocated: bool) -> anyhow::Result<usize> {
        self.margin
            .checked_add(self.pending_bytes(saved_allocated, false)?)
            .context("dense stream runtime VRAM reserve overflow")
    }

    /// Estimated free VRAM required before allocations begin for `resident_layers` + state + all staging buffers.
    /// Uses allocator-charged bytes (`resident_dense_alloc_bytes`, `staging_alloc_bytes`) so pre-load validation
    /// matches `evaluate_placement()` and `assess_avoidable_staging()` exactly.
    pub fn required_vram(&self) -> anyhow::Result<usize> {
        let mut total = self.post_load_reserve(false)?;
        for bytes in [
            self.resident_dense_alloc_bytes,
            self.lm_head,
            self.required_experts,
            self.staging_alloc_bytes,
            self.kv,
            self.recurrent,
            self.scratch,
        ] {
            total = total
                .checked_add(bytes)
                .context("dense stream VRAM budget overflow")?;
        }
        Ok(total)
    }

    pub(super) fn log(&self, model_owned: usize, backend_name: &str, free: usize, total: usize) {
        let host = self.host_bytes(backend_name).unwrap_or(usize::MAX);
        let min_owned = self.total_host_bytes(model_owned, backend_name).unwrap_or(usize::MAX);
        let pinned_est = self
            .estimated_pinned_host_bytes(backend_name)
            .unwrap_or(usize::MAX);
        let slot_caps = &self.staging_slot_capacities[..self.staging_buffers.min(self.staging_slot_capacities.len())];
        crate::say!(
            "dense stream VRAM estimate ({}/{} resident, mode {}, {}x staging, prefetch {}): weights+norm {}, LM head {}, required expert slots {}, staging {} (slots {:?}, max {}), KV {}, recurrent {} (+{} saved), scratch {}, runtime reserve {}, margin {}; estimated required {:.1} MiB vs {:.1} MiB free / {:.1} MiB total",
            self.resident_layers,
            self.n_layer,
            self.mode.as_str(),
            self.staging_buffers,
            self.prefetch,
            self.resident_weights,
            self.lm_head,
            self.required_experts,
            self.staging,
            slot_caps,
            self.staging_slot,
            self.kv,
            self.recurrent,
            self.recurrent,
            self.scratch,
            self.runtime_reserve,
            self.margin,
            self.required_vram().unwrap_or(usize::MAX) as f64 / 1048576.0,
            free as f64 / 1048576.0,
            total as f64 / 1048576.0,
        );
        crate::say!(
            "dense stream host estimate ({backend_name}): model owned {}, packed slab {} (payload {}, target pinned {}), pinned ring {}, estimated total pinned {:.1} MiB, host scratch {}, saved reserve 2 x {}, streaming reserve {:.1} MiB, minimum total owned {:.1} MiB before cache (mmapped GGUF {:.1} MiB)",
            model_owned,
            self.host_slab_bytes,
            self.packed_host,
            self.pinned_host_target,
            Self::pinned_ring_bytes(backend_name),
            pinned_est as f64 / 1048576.0,
            self.host_scratch,
            self.recurrent,
            host as f64 / 1048576.0,
            min_owned as f64 / 1048576.0,
            self.mapped_host as f64 / 1048576.0,
        );
    }
}

pub(super) fn check_vram_budget(
    free: usize,
    total: usize,
    required_free: usize,
    ctx: usize,
    chunk: usize,
    resident: usize,
    n_layer: usize,
    phase: &str,
) -> anyhow::Result<()> {
    ensure!(
        free >= required_free,
        "dense streaming VRAM budget exceeded ({phase}, resident {resident}/{n_layer}, ctx {ctx}, chunk {chunk}): {} MiB free < {} MiB required (total {} MiB)",
        free >> 20,
        required_free >> 20,
        total >> 20
    );
    Ok(())
}

/// Validate explicit `--resident-layers` count and non-streaming configuration invariants.
pub(crate) fn validate_resident_layers(m: &Model<'_>, resident_layers: usize) -> anyhow::Result<()> {
    let c = &m.cfg;
    ensure!(
        resident_layers <= c.n_layer,
        "--resident-layers {resident_layers} exceeds model layer count {}",
        c.n_layer
    );
    ensure!(
        c.is_moe() || (c.n_expert_used == 0 && c.n_ff_exp == 0 && c.n_ff_shexp == 0),
        "layer streaming: inconsistent expert metadata"
    );
    Ok(())
}

/// Validate that `m` can execute cleanly under dense streaming (`range`, `ns`, speculative/adapter features, and layer layout).
pub(crate) fn validate_streaming_config(
    m: &Model<'_>,
    range: std::ops::Range<usize>,
    ns: usize,
    k: usize,
    snap: bool,
    resident_layers: usize,
) -> anyhow::Result<()> {
    validate_resident_layers(m, resident_layers)?;
    let c = &m.cfg;
    ensure!(
        range == (0..c.n_layer),
        "dense layer streaming requires single-GPU full-layer placement (got {range:?} of 0..{})",
        c.n_layer
    );
    ensure!(
        ns == 1,
        "dense layer streaming requires single-slot execution (--parallel 1, got {ns})"
    );
    ensure!(
        c.eps.is_finite() && c.eps > 0.0,
        "dense layer streaming: invalid RMSNorm epsilon {}",
        c.eps
    );
    if resident_layers == c.n_layer {
        return Ok(());
    }
    ensure!(
        c.phys_layer.iter().copied().eq(0..c.n_layer),
        "dense layer streaming does not support looped physical layers"
    );
    ensure!(
        c.mhc_streams == 0,
        "dense layer streaming does not support mHC layers"
    );
    ensure!(
        c.hc_n == 0 || c.is_moe(),
        "hyper-connections without MoE are not supported on the GPU"
    );
    let qsa_on = c.idx_top_k > 0 && (0..c.n_layer).any(|il| m.w.layer(il, "indexer.k_proj.weight").is_ok());
    if qsa_on {
        ensure!(
            c.idx_head_dim == super::QSA_D && c.idx_n_head == super::QSA_H,
            "QSA indexer: {} heads of {} (the GPU kernels take {} of {})",
            c.idx_n_head,
            c.idx_head_dim,
            super::QSA_H,
            super::QSA_D
        );
    }
    ensure!(
        k == 0 && !snap && c.dflash.is_none() && m.draft_model.is_none(),
        "dense layer streaming does not support speculative drafting or rollback (--mtp 0 required)"
    );
    ensure!(
        m.loras.is_empty(),
        "dense layer streaming does not support runtime LoRA adapters"
    );
    ensure!(
        !(0..c.n_layer).any(crate::host_attn::on_host)
            && ["STRATA_KV_GROW_MOE", "STRATA_KV_WINDOW"]
                .into_iter()
                .all(|key| !std::env::var_os(key).is_some_and(|v| v != "0")),
        "dense layer streaming does not support host KV attention, growing KV, or sliding KV windows"
    );
    Ok(())
}

/// Ordered layer tensor suffixes read during forward for a layer `il`.
pub(super) fn stream_layer_tensors(c: &ModelConfig, il: usize) -> Vec<&'static str> {
    let mut names = if c.hc_n > 0 {
        vec![
            "hc_attn_norm.weight",
            "hc_attn_down.weight",
            "hc_attn_up.weight",
            "hc_attn_inject.weight",
            "hc_ffn_norm.weight",
            "hc_ffn_down.weight",
            "hc_ffn_up.weight",
            "hc_ffn_inject.weight",
        ]
    } else {
        vec!["attn_norm.weight", "post_attention_norm.weight"]
    };
    if c.layers[il] == LayerKind::Delta {
        names.extend([
            "attn_qkv.weight",
            "attn_gate.weight",
            "ssm_beta.weight",
            "ssm_alpha.weight",
            "ssm_dt.bias",
            "ssm_a",
            "ssm_conv1d.weight",
            "ssm_norm.weight",
            "ssm_out.weight",
        ]);
    } else {
        names.extend(["attn_q.weight", "attn_k.weight", "attn_v.weight"]);
        if c.arch == "minicpm5_moe" {
            names.push("attn_gate.weight");
        } else {
            names.extend(["attn_q_norm.weight", "attn_k_norm.weight"]);
        }
        names.push("attn_output.weight");
        if c.attn_sinks {
            names.push("attn_sinks.weight");
        }
    }
    if c.is_moe_layer(il) {
        names.push("ffn_gate_inp.weight");
        if c.arch == "minicpm5_moe" { names.push("exp_probs_b.bias"); }
    } else {
        names.extend(["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"]);
    }
    names
}

pub(super) fn tensor_upload_layout(
    t: crate::weights::Tensor<'_>,
    gpu_name: &str,
    tensor_name: &str,
) -> anyhow::Result<(GgmlType, WeightLayout)> {
    tensor_upload_layout_mode(t, gpu_name, tensor_name, false)
}

fn tensor_upload_layout_mode(
    t: crate::weights::Tensor<'_>,
    gpu_name: &str,
    tensor_name: &str,
    force_f32: bool,
) -> anyhow::Result<(GgmlType, WeightLayout)> {
    ensure!(
        force_f32 || t.ty.gpu(gpu_name) || t.ty == GgmlType::F16,
        "tensor {tensor_name} has type {}, which the {gpu_name} backend does not support",
        t.ty.name()
    );
    ensure!(
        t.cols > 0 && t.rows > 0 && t.cols.is_multiple_of(t.ty.block_elems()),
        "invalid {} shape {} x {} for {tensor_name}",
        t.ty.name(),
        t.cols,
        t.rows
    );
    let source_bytes = t
        .row_bytes()
        .checked_mul(t.rows)
        .context("tensor byte count overflow")?;
    ensure!(
        source_bytes == t.data.len(),
        "tensor {tensor_name} byte length mismatch: expected {source_bytes}, got {}",
        t.data.len()
    );
    let compute_ty = if force_f32 { GgmlType::F32 } else { upload_type(t.ty) };
    let compute_bytes = if compute_ty != t.ty {
        // Backend::upload widens F16 to F32 on device, and `ple_conv1d.weight` is always converted
        // to F32. Convert once at pack time so streamed layer transfers remain one bulk H2D per layer.
        ensure!(
            force_f32 || (t.ty == GgmlType::F16 && compute_ty == GgmlType::F32),
            "unexpected upload type conversion {} -> {} for {tensor_name}",
            t.ty.name(),
            compute_ty.name()
        );
        t.rows
            .checked_mul(t.cols)
            .and_then(|elems| elems.checked_mul(size_of::<f32>()))
            .context("F32 upload byte count overflow")?
    } else {
        source_bytes
    };
    Ok((
        t.ty,
        WeightLayout {
            ty: compute_ty,
            bytes: compute_bytes,
            offset: 0,
        },
    ))
}

/// Ensure the GGUF block does not contain unexpected weight tensors outside `expected` (or their arch aliases
/// and upstream fused-weight equivalents) for streamed layer `il`.
fn verify_no_unexpected_layer_tensors(
    m: &Model<'_>,
    il: usize,
    expected: &[&'static str],
) -> anyhow::Result<()> {
    let prefix = format!("blk.{il}.");
    let mut allowed: HashSet<&str> = expected.iter().copied().collect();
    for &(canon, alias) in m.cfg.aliases {
        if allowed.contains(canon) {
            allowed.insert(alias);
        }
    }
    // Upstream `Weights::new_with_aux` splits these fused GGUF tensors into their canonical names.
    if allowed.contains("attn_qkv.weight") && allowed.contains("attn_gate.weight") {
        allowed.insert("attn_qkv_gate.weight");
    }
    if allowed.contains("ssm_beta.weight") && allowed.contains("ssm_alpha.weight") {
        allowed.insert("ssm_beta_alpha.weight");
        allowed.insert("ssm_ba.weight");
    }
    if allowed.contains("hc_attn_down.weight") {
        allowed.insert("hc_attn_down_inject.weight");
    }
    if allowed.contains("hc_ffn_down.weight") {
        allowed.insert("hc_ffn_down_inject.weight");
    }
    for name in m.w.g.tensors.keys() {
        let Some(suffix) = name.strip_prefix(&prefix) else { continue };
        let base = suffix.strip_suffix(".scale").unwrap_or(suffix);
        if base != suffix && allowed.contains(format!("{base}.weight").as_str()) { continue; }
        if m.cfg.is_moe_layer(il) && ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"].contains(&base) {
            continue;
        }
        ensure!(
            allowed.contains(base),
            "dense layer streaming: unexpected tensor {name} in layer {il}"
        );
    }
    Ok(())
}

#[cfg(test)]
pub(super) fn stream_layer_layout(
    m: &Model<'_>,
    il: usize,
    gpu_name: &str,
) -> anyhow::Result<(Vec<PackedStreamSpec>, usize)> {
    stream_layer_layout_filtered(m, il, gpu_name, None)
}

fn stream_layer_layout_filtered(
    m: &Model<'_>,
    il: usize,
    gpu_name: &str,
    resident_tensors: Option<&HashSet<(usize, &'static str)>>,
) -> anyhow::Result<(Vec<PackedStreamSpec>, usize)> {
    let names = layer_dense_tensor_names(m, il);
    verify_no_unexpected_layer_tensors(m, il, &names)?;
    let mut end = 0usize;
    let mut specs = Vec::with_capacity(names.len());
    for name in names {
        if resident_tensors.is_some_and(|set| set.contains(&(il, name))) {
            continue;
        }
        let t = m.w.layer(il, name)?;
        let full_name = format!("blk.{il}.{name}");
        let force_f32 = name == "ple_conv1d.weight";
        let (source_ty, mut compute) = tensor_upload_layout_mode(t, gpu_name, &full_name, force_f32)?;
        compute.place(&mut end)?;
        specs.push(PackedStreamSpec {
            il,
            name,
            source_ty,
            compute,
            rows: t.rows,
            cols: t.cols,
            scale: if force_f32 { 1.0 } else { t.scale },
        });
    }
    let layer_bytes = end
        .checked_next_multiple_of(STREAM_ALIGN)
        .context("dense stream padded layer size overflow")?;
    Ok((specs, layer_bytes))
}

fn slab_bytes(payload: usize) -> anyhow::Result<usize> {
    payload.checked_next_multiple_of(HOST_PAGE_ALIGN).context("dense stream aligned host slab overflow")
}

/// Plan streamed layer offsets and sizes before allocating host or device weight storage.
pub(super) fn plan_dense_stream_layers(
    m: &Model<'_>,
    resident_layers: usize,
    gpu_name: &str,
) -> anyhow::Result<DenseStreamLayout> {
    let placement = DensePlacementPlan::prefix(m, resident_layers)?;
    plan_dense_stream_for_placement(m, placement, gpu_name)
}

/// Plan streamed layer offsets, explicit non-contiguous schedule, and slot capacities for an
/// arbitrary `DensePlacementPlan` (partial layers, non-contiguous streamed layers, or empty stream).
pub(super) fn plan_dense_stream_for_placement(
    m: &Model<'_>,
    placement: DensePlacementPlan,
    gpu_name: &str,
) -> anyhow::Result<DenseStreamLayout> {
    ensure!(
        placement.total_layers == m.cfg.n_layer,
        "dense placement layer count {} does not match model layer count {}",
        placement.total_layers,
        m.cfg.n_layer
    );
    let mut streamed_layers = Vec::new();
    let mut layer_to_stream_idx = vec![None; m.cfg.n_layer];
    let mut layer_ranges = Vec::new();
    let mut specs = Vec::new();
    let mut max_bytes = 0usize;
    let mut total_bytes = 0usize;
    for il in 0..m.cfg.n_layer {
        let (layout, layer_bytes) = stream_layer_layout_filtered(m, il, gpu_name, Some(&placement.resident_tensors))?;
        if layout.is_empty() {
            continue;
        }
        let stream_idx = streamed_layers.len();
        streamed_layers.push(il);
        layer_to_stream_idx[il] = Some(stream_idx);
        let start = total_bytes;
        total_bytes = start.checked_add(layer_bytes).context("dense stream total host slab size overflow")?;
        layer_ranges.push((start, total_bytes));
        specs.extend(layout);
        max_bytes = max_bytes.max(layer_bytes);
    }
    let resident_layers = m.cfg.n_layer - streamed_layers.len();
    Ok(DenseStreamLayout {
        resident_layers,
        placement,
        streamed_layers,
        layer_to_stream_idx,
        max_bytes,
        total_bytes,
        layer_ranges,
        specs,
    })
}

/// Materialize the already validated layout after the pre-load budget check.
fn pack_dense_stream_layout(
    m: &Model<'_>,
    layout: DenseStreamLayout,
) -> anyhow::Result<PackedDenseStream> {
    let DenseStreamLayout {
        resident_layers,
        streamed_layers,
        layer_to_stream_idx,
        max_bytes,
        total_bytes,
        layer_ranges,
        specs,
        ..
    } = layout;
    // Like GGUF anonymous reads, use a stable, zero-filled mapping. Register only whole pages.
    let mut host_slab = MmapMut::map_anon(slab_bytes(total_bytes)?)?;
    ensure!(host_slab.is_empty() || (host_slab.as_ptr() as usize).is_multiple_of(HOST_PAGE_ALIGN),
        "unaligned dense stream host mapping");
    for spec in &specs {
        let t = m.w.layer(spec.il, spec.name)?;
        let stream_idx = layer_to_stream_idx[spec.il]
            .with_context(|| format!("dense stream missing schedule index for layer {}", spec.il))?;
        let (start, end) = layer_ranges[stream_idx];
        let dst = &mut host_slab[start..end][spec.compute.offset..][..spec.compute.bytes];
        // ple_conv consumes a raw pointer, so bake in its scale as resident to_f32 does.
        let conv = spec.name == "ple_conv1d.weight";
        if spec.source_ty == spec.compute.ty && !conv {
            dst.copy_from_slice(t.data);
        } else {
            // SAFETY: all bit patterns are valid f32, and we exclusively own the mapped bytes.
            let (head, floats, tail) = unsafe { dst.align_to_mut::<f32>() };
            ensure!(head.is_empty() && tail.is_empty(), "unaligned dense F32 tensor");
            let rb = t.row_bytes();
            for (r, out_row) in floats.chunks_exact_mut(t.cols).enumerate() {
                if conv {
                    t.row(r, out_row);
                } else {
                    dequant_row(spec.source_ty, &t.data[r * rb..(r + 1) * rb], out_row);
                }
            }
            #[cfg(target_endian = "big")]
            for f in floats { *f = f32::from_bits(f.to_bits().to_le()); }
        }
    }
    Ok(PackedDenseStream {
        resident_layers,
        streamed_layers,
        layer_to_stream_idx,
        max_bytes,
        host_slab,
        layer_ranges,
        specs,
    })
}

#[cfg(test)]
fn pack_dense_stream_layers(
    m: &Model<'_>,
    resident_layers: usize,
    gpu_name: &str,
) -> anyhow::Result<PackedDenseStream> {
    pack_dense_stream_layout(m, plan_dense_stream_layers(m, resident_layers, gpu_name)?)
}

/// Allocate `config.buffers` reusable GPU staging buffers, verify alignment and non-overlap,
/// and establish independent per-slot device tensor views.
pub(super) fn build_dense_stream(
    m: &Model<'_>,
    gpu: &dyn Backend,
    layout: DenseStreamLayout,
    config: WeightStreamConfig,
) -> anyhow::Result<(DenseStream, HashMap<(usize, &'static str), GpuTensor>)> {
    let capability = validate_backend_capability(gpu, config)?;
    let packed = pack_dense_stream_layout(m, layout)?;
    let slot_caps = packed.slot_capacities(config.buffers);
    let max_slot_bytes = slot_caps.iter().copied().max().unwrap_or(0);
    let mut slots = Vec::with_capacity(slot_caps.iter().filter(|&&c| c > 0).count());
    if max_slot_bytes > 0 {
        for (slot_idx, &cap) in slot_caps.iter().enumerate() {
            if cap == 0 {
                continue;
            }
            let b = gpu.alloc(cap)?;
            ensure!(
                b.addr().is_multiple_of(STREAM_ALIGN as u64),
                "dense stream staging slot {slot_idx} address {:#x} is not {STREAM_ALIGN}-byte aligned",
                b.addr()
            );
            slots.push(StagingSlot::new(b));
        }
        // alloc can enqueue zero fills on the compute queue. The first independent
        // upload has no consumed mark yet, so finish those writes once at load.
        if config.mode == WeightStreamMode::Async && capability.has_copy_queue_overlap() {
            gpu.sync()?;
        }
        // Verify all staging slots occupy strictly disjoint device address ranges.
        for i in 0..slots.len() {
            let a0 = slots[i].buf.addr();
            let a1 = a0
                .checked_add(u64::try_from(slots[i].buf.len())?)
                .context("dense stream staging slot end overflow")?;
            for j in (i + 1)..slots.len() {
                let b0 = slots[j].buf.addr();
                let b1 = b0
                    .checked_add(u64::try_from(slots[j].buf.len())?)
                    .context("dense stream staging slot end overflow")?;
                ensure!(
                    a1 <= b0 || b1 <= a0,
                    "dense stream staging slots {i} ([{a0:#x}..{a1:#x})) and {j} ([{b0:#x}..{b1:#x})) overlap"
                );
            }
        }
    }
    let mut map = HashMap::with_capacity(packed.specs.len());
    for s in packed.specs {
        let stream_idx = packed.layer_to_stream_idx[s.il]
            .with_context(|| format!("dense stream missing schedule index for layer {}", s.il))?;
        let slot_idx = stream_idx % slots.len();
        let backing = &slots[slot_idx].buf;
        let view = s.compute.view(backing)?;
        let gt = GpuTensor::new(s.compute.ty, s.rows, s.cols, view).with_scale(s.scale);
        map.insert((s.il, s.name), gt);
    }

    let copy_queue_overlap =
        config.mode == WeightStreamMode::Async && capability.has_copy_queue_overlap();

    Ok((
        DenseStream {
            resident_layers: packed.resident_layers,
            streamed_layers: packed.streamed_layers,
            layer_to_stream_idx: packed.layer_to_stream_idx,
            config,
            capability,
            copy_queue_overlap,
            slots,
            slot_bytes: max_slot_bytes,
            host_slab: packed.host_slab,
            layer_ranges: packed.layer_ranges,
            host_pinned: false,
            htod_bytes: Cell::new(0),
            htod_transfers: Cell::new(0),
            per_layer_host_syncs: Cell::new(0),
            consumed_waits: Cell::new(0),
            ready_waits: Cell::new(0),
            slot_transfers: [Cell::new(0), Cell::new(0)],
            overlap_opportunities: Cell::new(0),
            ping_pong_switches: Cell::new(0),
            transfer_submit_ns: Cell::new(0),
            sync_wait_ns: Cell::new(0),
            layer_compute_dispatch_ns: Cell::new(0),
            op_wall_ns: Cell::new(0),
            device_op_ns: Cell::new(0),
            device_op_samples: Cell::new(0),
            last_slot: Cell::new(None),
            active_layer_start: Cell::new(None),
            health: StreamHealth::Ready,
            saved_valid: false,
            in_operation: false,
            #[cfg(test)]
            fault: Cell::new(None),
        },
        map,
    ))
}

/// HIP `hipMalloc` rounds standalone allocations up to 2 MiB.
pub(super) const HIP_ALLOC_GRANULARITY: usize = 2 << 20;

/// Actual device allocation size for a single standalone `gpu.alloc(bytes)` on `gpu_name`.
pub(super) fn standalone_alloc_bytes(bytes: usize, gpu_name: &str) -> usize {
    if bytes == 0 {
        return 0;
    }
    match gpu_name {
        "hip" => bytes.next_multiple_of(HIP_ALLOC_GRANULARITY),
        _ => bytes.next_multiple_of(STREAM_ALIGN),
    }
}

/// Estimate actual device allocation bytes with an explicit `arena_on` flag (mirrors `WeightArena`
/// 64 MiB first-fit chunks on HIP when enabled, or 2 MiB standalone `hipMalloc` rounding when disabled).
pub(super) fn persistent_alloc_bytes_with_arena(
    tensors: &[(usize, bool)],
    gpu_name: &str,
    arena_on: bool,
) -> anyhow::Result<usize> {
    if gpu_name != "hip" {
        let mut total = 0usize;
        for &(bytes, _) in tensors {
            total = total
                .checked_add(standalone_alloc_bytes(bytes, gpu_name))
                .context("persistent allocation byte overflow")?;
        }
        return Ok(total);
    }
    if !arena_on {
        let mut total = 0usize;
        for &(bytes, _) in tensors {
            total = total
                .checked_add(standalone_alloc_bytes(bytes, gpu_name))
                .context("HIP standalone allocation byte overflow")?;
        }
        return Ok(total);
    }
    // Mirror `WeightArena` first-fit packing into 64 MiB chunks on HIP.
    let mut chunks: Vec<usize> = Vec::new();
    let mut standalone = 0usize;
    for &(bytes, in_arena) in tensors {
        if bytes == 0 {
            continue;
        }
        if in_arena && bytes < arena::CHUNK / 2 {
            let aligned = bytes.next_multiple_of(arena::CHUNK_ALIGN);
            if let Some(used) = chunks.iter_mut().find(|u| **u + aligned <= arena::CHUNK) {
                *used += aligned;
            } else {
                chunks.push(aligned);
            }
        } else {
            standalone = standalone
                .checked_add(standalone_alloc_bytes(bytes, gpu_name))
                .context("HIP standalone allocation byte overflow")?;
        }
    }
    chunks
        .len()
        .checked_mul(arena::CHUNK)
        .and_then(|c| c.checked_add(standalone))
        .context("HIP arena allocation byte overflow")
}

/// Comparison of a streaming placement against the existing upstream fully-resident dense path
/// under the complete VRAM budget (`resident_dense + staging + expert_cache + remaining_runtime`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AvoidableStagingAssessment {
    pub baseline_resident_layers: usize,
    pub total_layers: usize,
    pub baseline_dense_alloc_bytes: usize,
    pub baseline_staging_alloc_bytes: usize,
    pub full_dense_alloc_bytes: usize,
    pub preserved_expert_cache_bytes: usize,
    pub baseline_complete_vram: usize,
    pub full_resident_complete_vram: usize,
    pub full_residency_feasible: bool,
}

/// Collect `(compute_bytes, arena_eligible)` for all resident dense tensors in `placement`
/// plus output norm / `output_hc_*`.
pub(super) fn placement_resident_alloc_entries(
    m: &Model<'_>,
    placement: &DensePlacementPlan,
    gpu_name: &str,
) -> anyhow::Result<Vec<(usize, bool)>> {
    let c = &m.cfg;
    let mut entries = Vec::new();
    let mut seen_phys: HashSet<(usize, &'static str)> = HashSet::new();
    for il in 0..c.n_layer {
        let phys = c.phys_layer.get(il).copied().unwrap_or(il);
        for name in layer_dense_tensor_names(m, il) {
            if !placement.is_resident(il, name) {
                continue;
            }
            if !seen_phys.insert((phys, name)) {
                continue;
            }
            let force_f32 = name == "ple_conv1d.weight";
            let (src_ty, layout) = tensor_upload_layout_mode(
                m.w.layer(il, name)?,
                gpu_name,
                &format!("blk.{il}.{name}"),
                force_f32,
            )?;
            let in_arena = !force_f32 && arena::WeightArena::can_pack(src_ty, layout.bytes);
            entries.push((layout.bytes, in_arena));
        }
    }
    if c.hc_n > 0 {
        for s in ["norm", "down", "up", "inject"] {
            let name = format!("output_hc_{s}.weight");
            let t = if s == "inject" {
                let Some(t) = super::optional_hc_inject(m, &name)? else { continue };
                t
            } else { m.w.get(&name)? };
            let (src_ty, layout) = tensor_upload_layout(t, gpu_name, &name)?;
            let in_arena = arena::WeightArena::can_pack(src_ty, layout.bytes);
            entries.push((layout.bytes, in_arena));
        }
    } else {
        let (src_ty, norm_layout) = tensor_upload_layout(
            m.w.get("output_norm.weight")?,
            gpu_name,
            "output_norm.weight",
        )?;
        let in_arena = arena::WeightArena::can_pack(src_ty, norm_layout.bytes);
        entries.push((norm_layout.bytes, in_arena));
    }
    Ok(entries)
}

/// Complete VRAM and transfer evaluation of a `DensePlacementPlan` under
/// `total_vram = resident_dense_alloc + staging_alloc + expert_cache + remaining_runtime`.
///
/// Distinguishes logical tensor bytes from allocator-charged bytes, and distinguishes
/// mandatory minimum expert-cache bytes (`mandatory_expert_cache_bytes`, zero on CUDA/HIP
/// partial-cache backends) from the protected expert-cache reservation (`preserved_expert_cache_bytes`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlacementEvaluation {
    pub plan: DensePlacementPlan,
    pub resident_dense_logical_bytes: usize,
    pub resident_dense_alloc_bytes: usize,
    pub staging_logical_bytes: usize,
    pub staging_alloc_bytes: usize,
    pub staging_slot_capacities: [usize; 2],
    pub staging_buffers: usize,
    pub mandatory_expert_cache_bytes: usize,
    pub preserved_expert_cache_bytes: usize,
    pub remaining_runtime_bytes: usize,
    pub total_vram_bytes: usize,
    pub streamed_layers: Vec<usize>,
    pub packed_h2d_bytes_per_pass: usize,
    pub arena_enabled: bool,
}

/// Result of deterministic Stage C3 budget-aware placement optimization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OptimizedPlacement {
    pub baseline: PlacementEvaluation,
    pub selected: PlacementEvaluation,
    pub promoted_full_residency: bool,
    pub promoted_layers: Vec<usize>,
    pub promoted_tensors: Vec<(usize, &'static str)>,
}

/// Evaluate a candidate `DensePlacementPlan` under the complete allocation budget.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_placement(
    m: &Model<'_>,
    gpu: &dyn Backend,
    ctx: usize,
    chunk: usize,
    margin: usize,
    config: WeightStreamConfig,
    plan: DensePlacementPlan,
    expert_cache_bytes: usize,
) -> anyhow::Result<PlacementEvaluation> {
    let gpu_name = gpu.name();
    let layout = plan_dense_stream_for_placement(m, plan, gpu_name)?;
    let budget = compute_budget_for_layout(m, gpu, ctx, chunk, margin, config, &layout)?;
    let mandatory_expert_cache_bytes = budget.required_experts;
    // Never treat mandatory == 0 (CUDA/HIP partial cache) as absence of a routed-expert cache:
    // preserve the caller-supplied target/allocated expert cache bytes verbatim when larger.
    let preserved_expert_cache_bytes = expert_cache_bytes.max(mandatory_expert_cache_bytes);
    let remaining_runtime_bytes = budget
        .post_load_reserve(false)?
        .checked_add(budget.lm_head)
        .and_then(|n| n.checked_add(budget.kv))
        .and_then(|n| n.checked_add(budget.recurrent))
        .and_then(|n| n.checked_add(budget.scratch))
        .context("placement evaluation runtime VRAM overflow")?;
    let total_vram_bytes = budget
        .required_vram()?
        .checked_add(preserved_expert_cache_bytes.saturating_sub(mandatory_expert_cache_bytes))
        .context("placement evaluation total VRAM overflow")?;
    Ok(PlacementEvaluation {
        plan: layout.placement,
        resident_dense_logical_bytes: budget.resident_weights,
        resident_dense_alloc_bytes: budget.resident_dense_alloc_bytes,
        staging_logical_bytes: budget.staging,
        staging_alloc_bytes: budget.staging_alloc_bytes,
        staging_slot_capacities: budget.staging_slot_capacities,
        staging_buffers: budget.staging_buffers,
        mandatory_expert_cache_bytes,
        preserved_expert_cache_bytes,
        remaining_runtime_bytes,
        total_vram_bytes,
        streamed_layers: layout.streamed_layers,
        packed_h2d_bytes_per_pass: layout.total_bytes,
        arena_enabled: budget.arena_enabled,
    })
}

/// Deterministic budget-aware placement optimizer (Stage C3).
///
/// Optimizes `resident_dense + staging + expert_cache + remaining_runtime` subject to `vram_cap`
/// (defaulting to `baseline.total_vram_bytes` when `None`), preserving `expert_cache_bytes`:
/// 1. Eliminate all dense streaming when full residency fits within `vram_cap`.
/// 2. Eliminate complete streamed layers (recomputing compacted slot assignments each step).
/// 3. Promote indivisible tensor groups in staging-slot bottleneck layers (unique or tied maxima).
/// 4. Promote remaining indivisible tensor groups to reduce repeated H2D bytes within remaining headroom.
/// 5. Fall back to the baseline prefix plan if no strictly better feasible candidate exists.
#[allow(clippy::too_many_arguments)]
pub(crate) fn optimize_dense_placement(
    m: &Model<'_>,
    gpu: &dyn Backend,
    ctx: usize,
    chunk: usize,
    resident_layers: usize,
    margin: usize,
    config: WeightStreamConfig,
    expert_cache_bytes: usize,
    vram_cap: Option<usize>,
) -> anyhow::Result<OptimizedPlacement> {
    let base_plan = DensePlacementPlan::prefix(m, resident_layers)?;
    let baseline = evaluate_placement(m, gpu, ctx, chunk, margin, config, base_plan, expert_cache_bytes)?;
    let cap = vram_cap.unwrap_or(baseline.total_vram_bytes);
    let preserved_experts = baseline.preserved_expert_cache_bytes;

    let build_result = |selected: PlacementEvaluation| -> OptimizedPlacement {
        let promoted_full_residency = !baseline.streamed_layers.is_empty() && selected.streamed_layers.is_empty();
        let mut promoted_layers: Vec<usize> = baseline
            .streamed_layers
            .iter()
            .copied()
            .filter(|il| !selected.streamed_layers.contains(il))
            .collect();
        promoted_layers.sort_unstable();
        let mut promoted_tensors: Vec<(usize, &'static str)> = selected
            .plan
            .resident_tensors
            .iter()
            .copied()
            .filter(|t| !baseline.plan.resident_tensors.contains(t))
            .collect();
        promoted_tensors.sort_unstable();
        OptimizedPlacement {
            baseline: baseline.clone(),
            selected,
            promoted_full_residency,
            promoted_layers,
            promoted_tensors,
        }
    };

    let finalize = |selected: PlacementEvaluation| -> anyhow::Result<OptimizedPlacement> {
        if let Some(explicit_cap) = vram_cap {
            ensure!(
                selected.total_vram_bytes <= explicit_cap,
                "placement search did not find a feasible dense placement within VRAM cap: required {} MiB > cap {} MiB (protected expert cache {} MiB)",
                selected.total_vram_bytes >> 20,
                explicit_cap >> 20,
                preserved_experts >> 20,
            );
        }
        Ok(build_result(selected))
    };

    if baseline.streamed_layers.is_empty() {
        return finalize(baseline.clone());
    }

    // Priority 1: eliminate all dense streaming if full residency fits within `cap`.
    let full_eval = evaluate_placement(
        m,
        gpu,
        ctx,
        chunk,
        margin,
        config,
        DensePlacementPlan::full_resident(m)?,
        preserved_experts,
    )?;
    if full_eval.total_vram_bytes <= cap {
        return finalize(full_eval);
    }

    let mut current = baseline.clone();

    // Priority 2: eliminate complete streamed layers (recomputing slot assignments after each removal).
    loop {
        if current.streamed_layers.is_empty() {
            break;
        }
        let mut best: Option<(usize, PlacementEvaluation)> = None;
        for &il in &current.streamed_layers {
            let mut cand_plan = current.plan.clone();
            for name in layer_dense_tensor_names(m, il) {
                cand_plan.resident_tensors.insert((il, name));
            }
            let eval = evaluate_placement(m, gpu, ctx, chunk, margin, config, cand_plan, preserved_experts)?;
            if eval.total_vram_bytes > cap {
                continue;
            }
            let h2d_saved = current.packed_h2d_bytes_per_pass.saturating_sub(eval.packed_h2d_bytes_per_pass);
            let better = match &best {
                None => h2d_saved > 0,
                Some((best_il, best_eval)) => {
                    let best_saved = current.packed_h2d_bytes_per_pass.saturating_sub(best_eval.packed_h2d_bytes_per_pass);
                    (h2d_saved, std::cmp::Reverse(eval.total_vram_bytes), std::cmp::Reverse(il))
                        > (best_saved, std::cmp::Reverse(best_eval.total_vram_bytes), std::cmp::Reverse(*best_il))
                }
            };
            if better {
                best = Some((il, eval));
            }
        }
        match best {
            Some((_, next)) => current = next,
            None => break,
        }
    }

    // Priority 3 & 4: promote indivisible tensor groups in bottleneck layers (unique or tied slot maxima)
    // and then any remaining streamed tensor groups that strictly reduce H2D bytes within `cap`.
    let max_tensor_steps = 64usize;
    for _ in 0..max_tensor_steps {
        if current.streamed_layers.is_empty() {
            break;
        }
        let cur_layout = plan_dense_stream_for_placement(m, current.plan.clone(), gpu.name())?;
        let buffers = config.buffers.max(1);
        let slot_caps = cur_layout.slot_capacities(buffers);
        let mut bottleneck_layers: Vec<usize> = Vec::new();
        for (stream_idx, &(start, end)) in cur_layout.layer_ranges.iter().enumerate() {
            let slot = stream_idx % buffers;
            if end - start == slot_caps[slot] {
                bottleneck_layers.push(cur_layout.streamed_layers[stream_idx]);
            }
        }

        // Collect unique candidate groups: first individual groups in bottleneck layers, then
        // tied-bottleneck same-suffix groups (to break ties across multiple max-sized layers),
        // then remaining streamed groups.
        let mut candidates: Vec<Vec<(usize, &'static str)>> = Vec::new();
        let mut seen_keys: HashSet<Vec<(usize, &'static str)>> = HashSet::new();
        let mut push_cand = |mut grp: Vec<(usize, &'static str)>| {
            grp.sort_unstable();
            grp.dedup();
            if !grp.is_empty() && seen_keys.insert(grp.clone()) {
                candidates.push(grp);
            }
        };

        for &il in &bottleneck_layers {
            for name in layer_dense_tensor_names(m, il) {
                if !current.plan.is_resident(il, name) {
                    let grp: Vec<_> = indivisible_tensor_group(m, il, name).into_iter().map(|n| (il, n)).collect();
                    push_cand(grp);
                }
            }
        }
        if bottleneck_layers.len() > 1 {
            let first_il = bottleneck_layers[0];
            for name in layer_dense_tensor_names(m, first_il) {
                if current.plan.is_resident(first_il, name) {
                    continue;
                }
                let mut tied_grp = Vec::new();
                for &il in &bottleneck_layers {
                    if !current.plan.is_resident(il, name) && m.w.layer(il, name).is_ok() {
                        for member in indivisible_tensor_group(m, il, name) {
                            tied_grp.push((il, member));
                        }
                    }
                }
                if tied_grp.len() > indivisible_tensor_group(m, first_il, name).len() {
                    push_cand(tied_grp);
                }
            }
        }
        for &il in &current.streamed_layers {
            if bottleneck_layers.contains(&il) {
                continue;
            }
            for name in layer_dense_tensor_names(m, il) {
                if !current.plan.is_resident(il, name) {
                    let grp: Vec<_> = indivisible_tensor_group(m, il, name).into_iter().map(|n| (il, n)).collect();
                    push_cand(grp);
                }
            }
        }

        let mut best: Option<(Vec<(usize, &'static str)>, PlacementEvaluation)> = None;
        for grp in candidates {
            let mut cand_plan = current.plan.clone();
            for &(il, name) in &grp {
                cand_plan.resident_tensors.insert((il, name));
            }
            let eval = evaluate_placement(m, gpu, ctx, chunk, margin, config, cand_plan, preserved_experts)?;
            if eval.total_vram_bytes > cap {
                continue;
            }
            let h2d_saved = current.packed_h2d_bytes_per_pass.saturating_sub(eval.packed_h2d_bytes_per_pass);
            let staging_saved = current.staging_alloc_bytes.saturating_sub(eval.staging_alloc_bytes);
            if h2d_saved == 0 && staging_saved == 0 {
                continue;
            }
            let layers_removed = current.streamed_layers.len().saturating_sub(eval.streamed_layers.len());
            let score = (
                layers_removed,
                staging_saved > 0,
                h2d_saved,
                std::cmp::Reverse(eval.total_vram_bytes),
            );
            let better = match &best {
                None => true,
                Some((best_grp, best_eval)) => {
                    let best_layers = current.streamed_layers.len().saturating_sub(best_eval.streamed_layers.len());
                    let best_h2d = current.packed_h2d_bytes_per_pass.saturating_sub(best_eval.packed_h2d_bytes_per_pass);
                    let best_stg = current.staging_alloc_bytes.saturating_sub(best_eval.staging_alloc_bytes);
                    let best_score = (
                        best_layers,
                        best_stg > 0,
                        best_h2d,
                        std::cmp::Reverse(best_eval.total_vram_bytes),
                    );
                    score > best_score || (score == best_score && grp < *best_grp)
                }
            };
            if better {
                best = Some((grp, eval));
            }
        }
        match best {
            Some((_, next)) => current = next,
            None => break,
        }
    }

    // Fallback check: keep baseline only if it satisfies the explicit VRAM cap.
    let improved = current.streamed_layers.len() < baseline.streamed_layers.len()
        || current.packed_h2d_bytes_per_pass < baseline.packed_h2d_bytes_per_pass
        || current.staging_alloc_bytes < baseline.staging_alloc_bytes;
    let selected = if improved && current.total_vram_bytes <= cap {
        current
    } else {
        baseline.clone()
    };
    finalize(selected)
}

/// Evaluate whether the remaining streamed dense layers can become permanently resident using
/// the VRAM released by eliminating their staging buffers, preserving `expert_cache_bytes`.
/// Delegates to `evaluate_placement()` so planning and promotion share one accounting contract.
#[allow(clippy::too_many_arguments)]
pub(crate) fn assess_avoidable_staging(
    m: &Model<'_>,
    gpu: &dyn Backend,
    ctx: usize,
    chunk: usize,
    resident_layers: usize,
    margin: usize,
    config: WeightStreamConfig,
    expert_cache_bytes: usize,
) -> anyhow::Result<AvoidableStagingAssessment> {
    let base_eval = evaluate_placement(
        m,
        gpu,
        ctx,
        chunk,
        margin,
        config,
        DensePlacementPlan::prefix(m, resident_layers)?,
        expert_cache_bytes,
    )?;
    let full_eval = evaluate_placement(
        m,
        gpu,
        ctx,
        chunk,
        margin,
        config,
        DensePlacementPlan::full_resident(m)?,
        base_eval.preserved_expert_cache_bytes,
    )?;

    Ok(AvoidableStagingAssessment {
        baseline_resident_layers: resident_layers,
        total_layers: m.cfg.n_layer,
        baseline_dense_alloc_bytes: base_eval.resident_dense_alloc_bytes,
        baseline_staging_alloc_bytes: base_eval.staging_alloc_bytes,
        full_dense_alloc_bytes: full_eval.resident_dense_alloc_bytes,
        preserved_expert_cache_bytes: base_eval.preserved_expert_cache_bytes,
        baseline_complete_vram: base_eval.total_vram_bytes,
        full_resident_complete_vram: full_eval.total_vram_bytes,
        full_residency_feasible: resident_layers < m.cfg.n_layer
            && full_eval.total_vram_bytes <= base_eval.total_vram_bytes,
    })
}

/// Estimate VRAM and owned host RAM budget for dense layer streaming under `config`.
pub(crate) fn compute_budget(
    m: &Model<'_>,
    gpu: &dyn Backend,
    ctx: usize,
    chunk: usize,
    resident_layers: usize,
    margin: usize,
    config: WeightStreamConfig,
) -> anyhow::Result<DenseStreamBudget> {
    let layout = plan_dense_stream_layers(m, resident_layers, gpu.name())?;
    compute_budget_for_layout(m, gpu, ctx, chunk, margin, config, &layout)
}

pub(super) fn compute_budget_for_layout(
    m: &Model<'_>,
    gpu: &dyn Backend,
    ctx: usize,
    chunk: usize,
    margin: usize,
    config: WeightStreamConfig,
    layout: &DenseStreamLayout,
) -> anyhow::Result<DenseStreamBudget> {
    config.validate()?;
    let c = &m.cfg;
    let gpu_name = gpu.name();
    let resident_layers = layout.resident_layers;
    let resident_entries = placement_resident_alloc_entries(m, &layout.placement, gpu_name)?;
    let arena_enabled = arena::WeightArena::enabled_for(gpu_name);
    let resident_weights = resident_entries.iter().try_fold(0usize, |acc, &(b, _)| {
        acc.checked_add(b).context("dense resident weight budget overflow")
    })?;
    let resident_dense_alloc_bytes =
        persistent_alloc_bytes_with_arena(&resident_entries, gpu_name, arena_enabled)?;
    let slot_caps = layout.slot_capacities(config.buffers);
    let staging_slot = slot_caps.iter().copied().max().unwrap_or(0);
    let packed_host = layout.total_bytes;
    let staging_buffers = slot_caps.iter().filter(|&&c| c > 0).count();
    let mut staging_slot_capacities = [0usize; 2];
    let mut staging = 0usize;
    let mut staging_alloc_bytes = 0usize;
    for (idx, &cap) in slot_caps.iter().filter(|&&c| c > 0).enumerate() {
        if let Some(dst) = staging_slot_capacities.get_mut(idx) {
            *dst = cap;
        }
        staging = staging
            .checked_add(cap)
            .context("dense stream total staging VRAM overflow")?;
        staging_alloc_bytes = staging_alloc_bytes
            .checked_add(standalone_alloc_bytes(cap, gpu_name))
            .context("dense stream total staging allocation overflow")?;
    }
    let host_slab_bytes = slab_bytes(packed_host)?;
    let pinned_host_target = if config.mode == WeightStreamMode::Async
        && host_slab_bytes > 0
        && matches!(gpu_name, "cuda" | "hip")
    {
        host_slab_bytes
    } else {
        0
    };

    let head_name = if m.w.g.tensors.contains_key("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let (_, head_layout) = tensor_upload_layout(m.w.get(head_name)?, gpu_name, head_name)?;

    let attn_layers = c.layers.iter().filter(|&&k| k == LayerKind::Attn).count();
    let kv_elems = c.n_head_kv * c.head_dim;
    let per_attn_kv = (gpu.kv_words(ctx * kv_elems, c.head_dim)
        + gpu.kv_words_v(ctx * kv_elems, c.head_dim))
        * 2;
    let kv = attn_layers
        .checked_mul(per_attn_kv)
        .context("dense KV cache budget overflow")?;

    let delta_layers = c.layers.iter().filter(|&&k| k == LayerKind::Delta).count();
    let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
    let conv_elems = c.ssm_conv.saturating_sub(1) * channels;
    let state_elems = c.ssm_dt_rank * c.ssm_dv() * c.ssm_d_state;
    let per_delta = (conv_elems + state_elems) * size_of::<f32>();
    let recurrent = delta_layers
        .checked_mul(per_delta)
        .context("dense recurrent state budget overflow")?;

    let hcn = c.hc_n.max(1);
    let qsa_layers = if c.idx_top_k > 0 {
        (0..c.n_layer)
            .filter(|&il| c.layers[il] != LayerKind::Delta && m.w.layer(il, "indexer.k_proj.weight").is_ok())
            .count()
    } else {
        0
    };
    let qsa_on = qsa_layers > 0;
    let ke = c.n_expert_used.max(1);
    let mut decode_sizes = super::decode_sizes(c, ke);
    if qsa_on {
        decode_sizes.extend([
            ("ik", super::QSA_D),
            ("iq", super::QSA_H * super::QSA_D),
            ("iqn", super::QSA_H * super::QSA_D),
        ]);
    }
    if c.hc_n > 0 {
        let d = c.hc_n * c.n_embd;
        decode_sizes.extend([
            ("xn", d),
            ("xnq", d * 9 / 32),
            ("lo", c.hc_rank),
            ("hg", d),
            ("inj", c.hc_n),
            ("mo", c.n_embd),
            ("pk", d),
            ("pq", d),
            ("pg", d),
            ("pn", d),
            ("pv", c.n_embd),
            ("emb", c.n_embd),
        ]);
    }
    let mut decode_bytes = decode_sizes
        .into_iter()
        .map(|(_, width)| (size_of::<f32>() * width * TMAX).max(1))
        .sum::<usize>();
    if c.hadamard.is_some() {
        let w = super::dense_hadamard_extra_width(c)?;
        decode_bytes += (size_of::<f32>() * TMAX * w.max(c.n_embd)).max(1);
    }
    let sign_bytes = if let Some(r) = c.hadamard.as_ref() {
        if r.dense {
            let w = super::dense_hadamard_extra_width(c)?;
            size_of::<f32>() * (c.n_embd + c.n_ff + w)
        } else {
            size_of::<f32>() * (c.n_embd + c.n_ff_exp + c.n_embd)
        }
    } else {
        0
    };
    let perm_bytes = c
        .hadamard
        .as_ref()
        .filter(|r| r.dense)
        .and_then(|r| r.ssm_out_perm(c.ssm_d_inner, c.ssm_n_group, c.ssm_dt_rank))
        .map_or(0, |p| p.len() * size_of::<u32>());
    let ple_ring_bytes = if c.n_embd_ple > 0 {
        2 * 16 * hcn * c.n_embd * size_of::<f32>()
    } else {
        0
    };
    let hc_cnt_bytes = if c.hc_n > 0 {
        super::HC_CNT * size_of::<u32>()
    } else {
        0
    };

    // `x`, `logits`, `amax`, `ids`, `slots`, `step_buf`, `rope_buf`, `gpu_mrope`
    let pf_rows = chunk.min(ctx);
    let qsa_bytes = if qsa_on {
        let nbs = ctx / super::QSA_POOL;
        let sst = 1 + c.idx_top_k + super::QSA_POOL;
        let mw = (nbs + 1).div_ceil(32);
        let rows = pf_rows.next_multiple_of(64);
        let sel_rows = TMAX.max(pf_rows);
        let per_layer_pool = (ctx * super::QSA_D / super::QSA_POOL) * size_of::<f32>();
        let pools = qsa_layers.checked_mul(per_layer_pool).context("dense QSA pool budget overflow")?;
        let bufs = size_of::<f32>() * (2 * c.n_layer * super::QSA_RING + super::QSA_ROWS.max(TMAX) * nbs)
            + size_of::<i32>() * (sel_rows * sst)
            + size_of::<u32>() * (rows * mw).max(1);
        pools.checked_add(bufs).context("dense QSA budget overflow")?
    } else {
        0
    };
    let fixed_bytes = size_of::<f32>() * (TMAX * hcn * c.n_embd + TMAX * c.n_vocab)
        + size_of::<i32>() * (TMAX + TMAX * ke + TMAX * ke + 2 * TMAX + 2 * TMAX + 8)
        + sign_bytes
        + perm_bytes
        + ple_ring_bytes
        + hc_cnt_bytes
        + qsa_bytes;
    let pf_bytes = if pf_rows > 0 {
        prefill::Scratch::bytes_for(m, pf_rows)
    } else {
        0
    };
    let scratch = decode_bytes
        .checked_add(fixed_bytes)
        .and_then(|n| n.checked_add(pf_bytes))
        .context("dense scratch budget overflow")?;

    let runtime_reserve = match gpu_name {
        "cuda" | "hip" => super::lazy_scratch(c, pf_rows.max(TMAX)),
        "vulkan" => super::lazy_scratch(c, pf_rows.max(TMAX)).saturating_sub(super::LAZY_FIXED / 2),
        _ => 0,
    };

    let effective_prefetch = if config.mode == WeightStreamMode::Async
        && gpu.async_copy_capability().has_copy_queue_overlap()
        && (staging_buffers >= 2 || (staging_buffers == 1 && resident_layers > 0))
    {
        config.prefetch
    } else {
        0
    };

    Ok(DenseStreamBudget {
        resident_layers,
        n_layer: c.n_layer,
        mode: config.mode,
        staging_buffers,
        prefetch: effective_prefetch,
        resident_weights,
        resident_dense_alloc_bytes,
        arena_enabled,
        lm_head: head_layout.bytes,
        // Only an active stream without CPU miss recovery requires every routed expert.
        required_experts: if resident_layers < c.n_layer && c.is_moe() && !gpu.moe_stream_partial_cache_supported() {
            crate::expert_cache::full_cache_bytes(m)?
        } else {
            0
        },
        staging_slot,
        staging,
        staging_alloc_bytes,
        staging_slot_capacities,
        packed_host,
        host_slab_bytes,
        pinned_host_target,
        mapped_host: m.w.g.mapped_len(),
        host_scratch: size_of::<f32>() * (pf_rows * hcn * c.n_embd + c.n_vocab + hcn * c.n_embd + c.n_ff),
        kv,
        recurrent,
        scratch,
        runtime_reserve,
        margin,
    })
}

/// Identify fatal device/context errors that cannot be recovered by `reset()` alone.
pub(super) fn driver_context_lost(error: &anyhow::Error) -> bool {
    {
        use cudarc::driver::{result::DriverError, sys::CUresult::*};
        if error
            .chain()
            .filter_map(|cause| cause.downcast_ref::<DriverError>())
            .any(|err| {
                matches!(
                    err.0,
                    CUDA_ERROR_ECC_UNCORRECTABLE
                        | CUDA_ERROR_ILLEGAL_ADDRESS
                        | CUDA_ERROR_LAUNCH_TIMEOUT
                        | CUDA_ERROR_CONTEXT_IS_DESTROYED
                        | CUDA_ERROR_ASSERT
                        | CUDA_ERROR_HARDWARE_STACK_ERROR
                        | CUDA_ERROR_ILLEGAL_INSTRUCTION
                        | CUDA_ERROR_MISALIGNED_ADDRESS
                        | CUDA_ERROR_INVALID_ADDRESS_SPACE
                        | CUDA_ERROR_INVALID_PC
                        | CUDA_ERROR_LAUNCH_FAILED
                        | CUDA_ERROR_NVLINK_UNCORRECTABLE
                )
            })
        {
            return true;
        }
    }
    let msg = format!("{error:#}").to_lowercase();
    [
        "error_device_lost",
        "device lost",
        "context is destroyed",
        "illegal memory access",
        "unspecified launch failure",
    ]
    .iter()
    .any(|needle| msg.contains(needle))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, Buf, GpuTensor};
    use crate::gguf::{Gguf, MoeOptions};
    use crate::gpu_model::GpuModel;
    use crate::model::{Model, State};
    use crate::quant::GgmlType;
    use half::f16;
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "strata_dense_stream_{tag}_{}_{id}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct Qwen35Opts {
        layers: usize,
        embed: usize,
        ff: usize,
        vocab: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        ssm_nv: usize,
        ssm_nk: usize,
        ssm_dk: usize,
        hadamard_block: usize,
        separate_head: bool,
        q2_weights: bool,
        f16_norm: bool,
        populate: bool,
        extra_stream_tensor: Option<String>,
        loop_second_layer: bool,
        moe: bool,
    }

    impl Default for Qwen35Opts {
        fn default() -> Self {
            Self {
                layers: 4,
                embed: 64,
                ff: 128,
                vocab: 16,
                nh: 2,
                nkv: 1,
                hd: 128,
                ssm_nv: 2,
                ssm_nk: 1,
                ssm_dk: 128,
                hadamard_block: 64,
                separate_head: false,
                q2_weights: true,
                f16_norm: false,
                populate: true,
                extra_stream_tensor: None,
                loop_second_layer: false,
                moe: false,
            }
        }
    }

    fn q2_encode_f32(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity((vals.len() / 64) * 18);
        for chunk in vals.chunks_exact(64) {
            let max = chunk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let scale = if max == 0.0 { 1.0 } else { max };
            let d = f16::from_f32(scale);
            out.extend_from_slice(&d.to_le_bytes());
            let mut qs = [0u8; 16];
            let inv = 1.0 / d.to_f32().max(1e-12);
            for (i, &v) in chunk.iter().enumerate() {
                let code = ((v * inv).round().clamp(-1.0, 2.0) + 1.0) as u8;
                qs[i / 4] |= (code & 3) << (2 * (i % 4));
            }
            out.extend_from_slice(&qs);
        }
        out
    }

    fn write_qwen35_gguf(path: &Path, opts: &Qwen35Opts) {
        fn push_s(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
            push_s(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_s(b, v);
        }
        fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
            push_s(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
            push_s(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_bool(b: &mut Vec<u8>, k: &str, v: bool) {
            push_s(b, k);
            b.extend_from_slice(&7u32.to_le_bytes());
            b.push(u8::from(v));
        }
        fn kv_arr_u32(b: &mut Vec<u8>, k: &str, vals: &[u32]) {
            push_s(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        fn kv_arr_i32(b: &mut Vec<u8>, k: &str, vals: &[i32]) {
            push_s(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&5u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        fn kv_arr_str(b: &mut Vec<u8>, k: &str, vals: &[&str]) {
            push_s(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&8u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                push_s(b, v);
            }
        }

        let inner = opts.ssm_nv * 128;
        let q = opts.nh * opts.hd;
        let kv = opts.nkv * opts.hd;
        let channels = inner + 2 * opts.ssm_nk * opts.ssm_dk;
        let w_ty = if opts.q2_weights { GgmlType::Q2_0 } else { GgmlType::F32 };
        let norm_ty = if opts.f16_norm { GgmlType::F16 } else { GgmlType::F32 };

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut offset = 0usize;
        let mut n_tensors = 0u64;
        let mut rotated = Vec::new();
        let mut seed = 17usize;
        let mut push_t = |name: String, dims: &[u64], ty: GgmlType, is_norm: bool, rot: bool| {
            if rot {
                rotated.push(name.clone());
            }
            push_s(&mut hdr, &name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            let tid = match ty {
                GgmlType::F32 => 0u32,
                GgmlType::F16 => 1u32,
                GgmlType::Q2_0 => 42u32,
                _ => unreachable!(),
            };
            hdr.extend_from_slice(&tid.to_le_bytes());
            hdr.extend_from_slice(&(offset as u64).to_le_bytes());
            let elems: usize = dims.iter().product::<u64>() as usize;
            let nbytes = (dims[0] as usize / ty.block_elems()) * ty.block_bytes() * (elems / dims[0] as usize);
            if opts.populate {
                let mut vals = Vec::with_capacity(elems);
                for i in 0..elems {
                    seed = seed.wrapping_mul(1103515245).wrapping_add(12345 + i);
                    let v = if is_norm {
                        0.9 + ((seed >> 16) % 21) as f32 * 0.01
                    } else if name.ends_with("ssm_conv1d.weight") {
                        0.15 + ((seed >> 16) % 7) as f32 * 0.02
                    } else if name.ends_with("ssm_a") {
                        -0.25 - ((seed >> 16) % 5) as f32 * 0.05
                    } else {
                        (((seed >> 16) % 37) as f32 - 18.0) * 0.008
                    };
                    vals.push(v);
                }
                match ty {
                    GgmlType::F32 => {
                        for v in vals {
                            body.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    GgmlType::F16 => {
                        for v in vals {
                            body.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                        }
                    }
                    GgmlType::Q2_0 => {
                        body.extend_from_slice(&q2_encode_f32(&vals));
                    }
                    _ => unreachable!(),
                }
                while body.len() % 32 != 0 {
                    body.push(0);
                }
                offset = body.len();
            } else {
                offset = (offset + nbytes).next_multiple_of(32);
            }
            n_tensors += 1;
        };

        let (e, f, v, h) = (opts.embed as u64, opts.ff as u64, opts.vocab as u64, opts.hd as u64);
        push_t("token_embd.weight".into(), &[e, v], w_ty, false, false);
        push_t("output_norm.weight".into(), &[e], GgmlType::F32, true, false);
        if opts.separate_head {
            push_t("output.weight".into(), &[e, v], w_ty, false, true);
        }
        for il in 0..opts.layers {
            if opts.loop_second_layer && il == 1 {
                continue;
            }
            push_t(format!("blk.{il}.attn_norm.weight"), &[e], norm_ty, true, false);
            push_t(format!("blk.{il}.post_attention_norm.weight"), &[e], norm_ty, true, false);
            if opts.moe {
                push_t(format!("blk.{il}.ffn_gate_inp.weight"), &[e, 2], GgmlType::F32, false, false);
                push_t(format!("blk.{il}.ffn_gate_inp_shexp.weight"), &[e, 1], GgmlType::F32, false, false);
                for name in ["gate", "up"] {
                    push_t(format!("blk.{il}.ffn_{name}_exps.weight"), &[e, f, 2], w_ty, false, false);
                    push_t(format!("blk.{il}.ffn_{name}_shexp.weight"), &[e, f], w_ty, false, false);
                }
                push_t(format!("blk.{il}.ffn_down_exps.weight"), &[f, e, 2], w_ty, false, false);
                push_t(format!("blk.{il}.ffn_down_shexp.weight"), &[f, e], w_ty, false, false);
            } else {
                push_t(format!("blk.{il}.ffn_gate.weight"), &[e, f], w_ty, false, true);
                push_t(format!("blk.{il}.ffn_up.weight"), &[e, f], w_ty, false, true);
                push_t(format!("blk.{il}.ffn_down.weight"), &[f, e], w_ty, false, true);
            }
            let is_attn = (il + 1) % 4 == 0 || (opts.layers < 4 && il + 1 == opts.layers);
            if is_attn {
                push_t(format!("blk.{il}.attn_q.weight"), &[e, (2 * q) as u64], w_ty, false, true);
                push_t(format!("blk.{il}.attn_k.weight"), &[e, kv as u64], w_ty, false, true);
                push_t(format!("blk.{il}.attn_v.weight"), &[e, kv as u64], w_ty, false, true);
                push_t(format!("blk.{il}.attn_q_norm.weight"), &[h], GgmlType::F32, true, false);
                push_t(format!("blk.{il}.attn_k_norm.weight"), &[h], GgmlType::F32, true, false);
                push_t(format!("blk.{il}.attn_output.weight"), &[q as u64, e], w_ty, false, true);
            } else {
                push_t(format!("blk.{il}.attn_qkv.weight"), &[e, channels as u64], w_ty, false, true);
                push_t(format!("blk.{il}.attn_gate.weight"), &[e, inner as u64], w_ty, false, true);
                push_t(format!("blk.{il}.ssm_beta.weight"), &[e, opts.ssm_nv as u64], GgmlType::F32, false, false);
                push_t(format!("blk.{il}.ssm_alpha.weight"), &[e, opts.ssm_nv as u64], GgmlType::F32, false, false);
                push_t(format!("blk.{il}.ssm_dt.bias"), &[opts.ssm_nv as u64], GgmlType::F32, true, false);
                push_t(format!("blk.{il}.ssm_a"), &[opts.ssm_nv as u64], GgmlType::F32, false, false);
                push_t(format!("blk.{il}.ssm_conv1d.weight"), &[4, channels as u64], GgmlType::F32, false, false);
                push_t(format!("blk.{il}.ssm_norm.weight"), &[128], GgmlType::F32, true, false);
                push_t(format!("blk.{il}.ssm_out.weight"), &[inner as u64, e], w_ty, false, true);
            }
            if let Some(extra) = &opts.extra_stream_tensor
                && il + 1 == opts.layers
            {
                push_t(format!("blk.{il}.{extra}"), &[e], GgmlType::F32, false, false);
            }
        }

        let mut sw = vec![opts.embed, opts.ff];
        if q != opts.embed && (opts.layers >= 4 || opts.layers < 4) {
            sw.push(q);
        }
        if inner != opts.embed && inner != q {
            sw.push(inner);
        }
        sw.sort_unstable();
        sw.dedup();
        let sv: Vec<i32> = sw
            .iter()
            .flat_map(|&w| (0..w).map(|i| if i % 3 == 0 { -1 } else { 1 }))
            .collect();

        let recurrent_flags: Vec<u32> = (0..opts.layers)
            .map(|il| {
                let is_attn = (il + 1) % 4 == 0 || (opts.layers < 4 && il + 1 == opts.layers);
                u32::from(!is_attn)
            })
            .collect();

        let mut kvs = Vec::new();
        let mut kv_count = 0u64;
        macro_rules! mkv {
            ($k:expr, $f:expr, $v:expr) => {{
                $f(&mut kvs, $k, $v);
                kv_count += 1;
            }};
        }
        let arch = if opts.loop_second_layer { "sensenova_loop" } else if opts.moe { "qwen35moe" } else { "qwen35" };
        mkv!("general.architecture", kv_str, arch);
        mkv!(&format!("{arch}.block_count"), kv_u32, opts.layers as u32);
        mkv!(&format!("{arch}.embedding_length"), kv_u32, opts.embed as u32);
        mkv!(&format!("{arch}.feed_forward_length"), kv_u32, opts.ff as u32);
        if opts.moe {
            mkv!(&format!("{arch}.expert_count"), kv_u32, 2);
            mkv!(&format!("{arch}.expert_used_count"), kv_u32, 1);
            mkv!(&format!("{arch}.expert_feed_forward_length"), kv_u32, opts.ff as u32);
            mkv!(&format!("{arch}.expert_shared_feed_forward_length"), kv_u32, opts.ff as u32);
        }
        mkv!(&format!("{arch}.attention.head_count"), kv_u32, opts.nh as u32);
        mkv!(&format!("{arch}.attention.head_count_kv"), kv_u32, opts.nkv as u32);
        mkv!(&format!("{arch}.attention.key_length"), kv_u32, opts.hd as u32);
        mkv!(&format!("{arch}.attention.value_length"), kv_u32, opts.hd as u32);
        mkv!(&format!("{arch}.attention.layer_norm_rms_epsilon"), kv_f32, 1e-6);
        mkv!(&format!("{arch}.full_attention_interval"), kv_u32, 4);
        mkv!(&format!("{arch}.attention.recurrent_layers"), kv_arr_u32, &recurrent_flags);
        mkv!(&format!("{arch}.ssm.conv_kernel"), kv_u32, 4);
        mkv!(&format!("{arch}.ssm.state_size"), kv_u32, opts.ssm_dk as u32);
        mkv!(&format!("{arch}.ssm.group_count"), kv_u32, opts.ssm_nk as u32);
        mkv!(&format!("{arch}.ssm.time_step_rank"), kv_u32, opts.ssm_nv as u32);
        mkv!(&format!("{arch}.ssm.inner_size"), kv_u32, inner as u32);
        mkv!(&format!("{arch}.rope.dimension_count"), kv_u32, (opts.hd / 4).max(8) as u32);
        mkv!(&format!("{arch}.rope.freq_base"), kv_f32, 10_000_000.0);
        if opts.loop_second_layer {
            mkv!("sensenova_loop.loop.start", kv_u32, 0);
            mkv!("sensenova_loop.loop.end", kv_u32, 1);
            mkv!("sensenova_loop.loop.count", kv_u32, opts.layers as u32);
        } else if !opts.moe {
            mkv!("prism.hadamard.version", kv_u32, if opts.separate_head { 1 } else { 2 });
            mkv!("prism.hadamard.tied_output", kv_bool, !opts.separate_head);
            mkv!("prism.hadamard.transform", kv_str, "normalized-sylvester-walsh-hadamard");
            mkv!("prism.hadamard.axis", kv_str, "input-last-dimension");
            mkv!("prism.hadamard.block_size", kv_u32, opts.hadamard_block as u32);
            mkv!("prism.hadamard.sign_mode", kv_str, "explicit");
            mkv!("prism.hadamard.gdn_v_grouped", kv_bool, true);
            let rot_refs: Vec<&str> = rotated.iter().map(String::as_str).collect();
            mkv!("prism.hadamard.weight_names", kv_arr_str, &rot_refs);
            mkv!("prism.hadamard.inverse_weight_names", kv_arr_str, &["token_embd.weight"]);
            let sw_u32: Vec<u32> = sw.iter().map(|&n| n as u32).collect();
            mkv!("prism.hadamard.sign_widths", kv_arr_u32, &sw_u32);
            mkv!("prism.hadamard.sign_values", kv_arr_i32, &sv);
        }

        let mut head = Vec::new();
        head.extend_from_slice(b"GGUF");
        head.extend_from_slice(&3u32.to_le_bytes());
        head.extend_from_slice(&n_tensors.to_le_bytes());
        head.extend_from_slice(&kv_count.to_le_bytes());
        head.extend_from_slice(&kvs);
        head.extend_from_slice(&hdr);
        while head.len() % 32 != 0 {
            head.push(0);
        }
        if opts.populate {
            head.extend_from_slice(&body);
            std::fs::write(path, head).unwrap();
        } else {
            use std::io::Write;
            let mut f = std::fs::File::create(path).unwrap();
            f.write_all(&head).unwrap();
            f.set_len((head.len() + offset) as u64).unwrap();
        }
    }

    fn write_multilayer_qwen3(path: &Path, layers: usize, f16_norm: bool) {
        write_multilayer_qwen3_sized(path, layers, 64, 64, f16_norm);
    }

    fn write_multilayer_qwen3_sized(path: &Path, layers: usize, embed: usize, ff: usize, f16_norm: bool) {
        fn w_s(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        fn w_kv(b: &mut Vec<u8>, k: &str, t: u32, p: &[u8]) {
            w_s(b, k);
            b.extend_from_slice(&t.to_le_bytes());
            b.extend_from_slice(p);
        }
        fn ks(b: &mut Vec<u8>, k: &str, v: &str) {
            let mut p = Vec::new();
            w_s(&mut p, v);
            w_kv(b, k, 8, &p);
        }
        let nh = (embed / 64).max(1);
        let hd = 64usize;
        let q = nh * hd;
        let mut kvs = Vec::new();
        ks(&mut kvs, "general.architecture", "qwen3");
        w_kv(&mut kvs, "qwen3.block_count", 4, &(layers as u32).to_le_bytes());
        w_kv(&mut kvs, "qwen3.embedding_length", 4, &(embed as u32).to_le_bytes());
        w_kv(&mut kvs, "qwen3.feed_forward_length", 4, &(ff as u32).to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count", 4, &(nh as u32).to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.head_count_kv", 4, &(nh as u32).to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.key_length", 4, &(hd as u32).to_le_bytes());
        w_kv(&mut kvs, "qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut seed = 31usize;
        let mut n_tensors = 0u64;
        let mut add_t = |name: &str, dims: &[u64], scale: f32, as_f16: bool| {
            w_s(&mut hdr, name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&(u32::from(as_f16)).to_le_bytes());
            hdr.extend_from_slice(&(body.len() as u64).to_le_bytes());
            let n: usize = dims.iter().product::<u64>() as usize;
            for i in 0..n {
                let v = if scale == 0.0 {
                    1.0f32 + ((seed + i) % 5) as f32 * 0.05
                } else {
                    (((seed * 29 + i * 13 + 3) % 89) as f32 - 44.0) * scale
                };
                if as_f16 {
                    body.extend_from_slice(&f16::from_f32(v).to_le_bytes());
                } else {
                    body.extend_from_slice(&v.to_le_bytes());
                }
            }
            seed += 1;
            while body.len() % 32 != 0 {
                body.push(0);
            }
            n_tensors += 1;
        };
        let (e, f, q64, h64) = (embed as u64, ff as u64, q as u64, hd as u64);
        add_t("token_embd.weight", &[e, 8], 0.02, false);
        add_t("output_norm.weight", &[e], 0.0, false);
        add_t("output.weight", &[e, 8], 0.02, false);
        for il in 0..layers {
            add_t(&format!("blk.{il}.attn_norm.weight"), &[e], 0.0, f16_norm);
            add_t(&format!("blk.{il}.ffn_norm.weight"), &[e], 0.0, f16_norm);
            add_t(&format!("blk.{il}.attn_q_norm.weight"), &[h64], 0.0, false);
            add_t(&format!("blk.{il}.attn_k_norm.weight"), &[h64], 0.0, false);
            add_t(&format!("blk.{il}.attn_q.weight"), &[e, q64], 0.01, false);
            add_t(&format!("blk.{il}.attn_k.weight"), &[e, q64], 0.01, false);
            add_t(&format!("blk.{il}.attn_v.weight"), &[e, q64], 0.01, false);
            add_t(&format!("blk.{il}.attn_output.weight"), &[q64, e], 0.01, false);
            add_t(&format!("blk.{il}.ffn_gate.weight"), &[e, f], 0.01, false);
            add_t(&format!("blk.{il}.ffn_up.weight"), &[e, f], 0.01, false);
            add_t(&format!("blk.{il}.ffn_down.weight"), &[f, e], 0.01, false);
        }
        let mut gg = Vec::new();
        gg.extend_from_slice(b"GGUF");
        gg.extend_from_slice(&3u32.to_le_bytes());
        gg.extend_from_slice(&n_tensors.to_le_bytes());
        gg.extend_from_slice(&8u64.to_le_bytes());
        gg.extend_from_slice(&kvs);
        gg.extend_from_slice(&hdr);
        while gg.len() % 32 != 0 {
            gg.push(0);
        }
        gg.extend_from_slice(&body);
        std::fs::write(path, gg).unwrap();
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum MockEvent {
        Zero(u64, usize),
        PinHostRw { addr: usize, len: usize },
        UnpinHost { addr: usize, len: usize },
        CopyWaits(usize),
        CopyBesideStart,
        CopyBesideEnd,
        CopyIndependentStart,
        CopyIndependentEnd,
        Htod {
            in_copy: bool,
            src_addr: usize,
            src_len: usize,
            dst_addr: u64,
            dst_len: usize,
            src_pinned: bool,
        },
        CopyJoin,
        MainMark(usize),
        ComputeWeightRead { weight_addr: u64 },
        Sync,
        SyncFreed,
    }

    struct MockGpu {
        name: &'static str,
        capability: AsyncCopyCapability,
        next_addr: AtomicU64,
        total_vram: usize,
        free_vram: AtomicUsize,
        alloc_align: u64,
        htod_calls: AtomicUsize,
        htod_bytes: AtomicU64,
        graph_calls: AtomicUsize,
        sync_calls: AtomicUsize,
        sync_freed_calls: AtomicUsize,
        in_copy: AtomicBool,
        next_mark: AtomicUsize,
        pinned: Mutex<Vec<(usize, usize)>>,
        events: Mutex<Vec<MockEvent>>,
        allocs: Mutex<Vec<usize>>,
        staging_uploads: Mutex<Vec<Vec<u8>>>,
        capturing: AtomicBool,
        beside_forced: AtomicBool,
        fail_upload_addr: AtomicUsize,
        fail_sync: Mutex<Option<String>>,
        fail_copy_join: Mutex<Option<String>>,
        fail_sync_freed: Mutex<Option<String>>,
    }

    impl MockGpu {
        fn new(name: &'static str, free_vram: usize, total_vram: usize) -> Arc<Self> {
            let cap = match name {
                "cuda" | "hip" => AsyncCopyCapability::DedicatedCopyQueue,
                "vulkan" => AsyncCopyCapability::DedicatedCopyQueue,
                _ => AsyncCopyCapability::Unsupported,
            };
            Self::with_capability(name, free_vram, total_vram, cap)
        }

        fn with_capability(
            name: &'static str,
            free_vram: usize,
            total_vram: usize,
            capability: AsyncCopyCapability,
        ) -> Arc<Self> {
            Arc::new(Self {
                name,
                capability,
                next_addr: AtomicU64::new(0x10000),
                total_vram,
                free_vram: AtomicUsize::new(free_vram),
                alloc_align: STREAM_ALIGN as u64,
                htod_calls: AtomicUsize::new(0),
                htod_bytes: AtomicU64::new(0),
                graph_calls: AtomicUsize::new(0),
                sync_calls: AtomicUsize::new(0),
                sync_freed_calls: AtomicUsize::new(0),
                in_copy: AtomicBool::new(false),
                next_mark: AtomicUsize::new(1),
                pinned: Mutex::new(Vec::new()),
                events: Mutex::new(Vec::new()),
                allocs: Mutex::new(Vec::new()),
                staging_uploads: Mutex::new(Vec::new()),
                capturing: AtomicBool::new(false),
                beside_forced: AtomicBool::new(false),
                fail_upload_addr: AtomicUsize::new(0),
                fail_sync: Mutex::new(None),
                fail_copy_join: Mutex::new(None),
                fail_sync_freed: Mutex::new(None),
            })
        }

        fn take_events(&self) -> Vec<MockEvent> {
            std::mem::take(&mut *self.events.lock().unwrap())
        }

        fn record(&self, ev: MockEvent) {
            self.events.lock().unwrap().push(ev);
        }

        fn is_range_pinned(&self, addr: usize, len: usize) -> bool {
            let end = addr.saturating_add(len);
            self.pinned
                .lock()
                .unwrap()
                .iter()
                .any(|&(s, n)| s <= addr && end <= s.saturating_add(n))
        }
    }

    struct MockHandle(Arc<MockGpu>);

    impl Backend for MockHandle {
        fn name(&self) -> &'static str {
            self.0.name
        }
        fn device(&self) -> String {
            format!("mock-{}", self.0.name)
        }
        fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
            let len = bytes.max(1);
            loop {
                let cur = self.0.free_vram.load(Ordering::Relaxed);
                anyhow::ensure!(cur >= len, "out of memory: {len} > {cur}");
                if self
                    .0
                    .free_vram
                    .compare_exchange_weak(cur, cur - len, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok()
                {
                    break;
                }
            }
            let step = (len as u64).next_multiple_of(STREAM_ALIGN as u64);
            let base = self.0.next_addr.fetch_add(step + self.0.alloc_align, Ordering::Relaxed);
            let addr = base.next_multiple_of(self.0.alloc_align.max(1));
            self.0.allocs.lock().unwrap().push(len);
            Ok(Buf::new(addr, len, ()))
        }
        fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
            anyhow::ensure!(off + src.len() <= dst.len(), "htod out of bounds");
            let src_addr = src.as_ptr() as usize;
            anyhow::ensure!(self.0.fail_upload_addr.load(Ordering::Relaxed) != src_addr, "injected upload failure");
            let src_pinned = self.0.is_range_pinned(src_addr, src.len());
            self.0.htod_calls.fetch_add(1, Ordering::Relaxed);
            self.0.htod_bytes.fetch_add(src.len() as u64, Ordering::Relaxed);
            if src.len() >= 1024 && off == 0 {
                self.0.staging_uploads.lock().unwrap().push(src.to_vec());
            }
            self.0.record(MockEvent::Htod {
                in_copy: self.0.in_copy.load(Ordering::Relaxed),
                src_addr,
                src_len: src.len(),
                dst_addr: dst.addr() + off as u64,
                dst_len: dst.len(),
                src_pinned,
            });
            Ok(())
        }
        fn dtoh(&self, _src: &Buf, _off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
            dst.fill(0);
            Ok(())
        }
        fn dtod(&self, src: &Buf, src_off: usize, dst: &Buf, dst_off: usize, bytes: usize) -> anyhow::Result<()> {
            anyhow::ensure!(src_off + bytes <= src.len() && dst_off + bytes <= dst.len(), "dtod oob");
            Ok(())
        }
        fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
            self.0.record(MockEvent::Zero(dst.addr(), dst.len()));
            Ok(())
        }
        fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
            Ok((self.0.free_vram.load(Ordering::Relaxed), self.0.total_vram))
        }
        fn sync(&self) -> anyhow::Result<()> {
            self.0.sync_calls.fetch_add(1, Ordering::Relaxed);
            self.0.record(MockEvent::Sync);
            if let Some(msg) = self.0.fail_sync.lock().unwrap().take() {
                anyhow::bail!("{msg}");
            }
            Ok(())
        }
        fn sync_freed(&self) -> anyhow::Result<()> {
            self.0.sync_freed_calls.fetch_add(1, Ordering::Relaxed);
            self.0.record(MockEvent::SyncFreed);
            if let Some(msg) = self.0.fail_sync_freed.lock().unwrap().take() {
                anyhow::bail!("{msg}");
            }
            Ok(())
        }
        fn pin_host_rw(&self, data: &[u8]) -> anyhow::Result<bool> {
            if !matches!(self.0.name, "cuda" | "hip") {
                return Ok(false);
            }
            let addr = data.as_ptr() as usize;
            let len = data.len();
            self.0.pinned.lock().unwrap().push((addr, len));
            self.0.record(MockEvent::PinHostRw { addr, len });
            Ok(true)
        }
        fn unpin_host(&self, data: &[u8]) {
            if let Some(path) = std::env::var_os("STRATA_TEST_UNPIN_SENTINEL") {
                std::fs::write(path, b"unpin reached").unwrap();
            }
            let addr = data.as_ptr() as usize;
            let len = data.len();
            self.0.pinned.lock().unwrap().retain(|&(a, l)| !(a == addr && l == len));
            self.0.record(MockEvent::UnpinHost { addr, len });
        }
        fn host_is_pinned(&self, data: &[u8]) -> bool {
            self.0.is_range_pinned(data.as_ptr() as usize, data.len())
        }
        fn async_copy_capability(&self) -> AsyncCopyCapability {
            self.0.capability
        }
        fn copy_beside_overlaps(&self) -> bool {
            self.0.capability.has_copy_queue_overlap()
        }
        fn beside_active(&self) -> bool {
            self.0.in_copy.load(Ordering::Relaxed) || self.0.beside_forced.load(Ordering::Relaxed)
        }
        fn moe_stream_partial_cache_supported(&self) -> bool {
            matches!(self.0.name, "cuda" | "hip")
        }
        fn main_mark(&self) -> anyhow::Result<usize> {
            let id = self.0.next_mark.fetch_add(1, Ordering::Relaxed);
            self.0.record(MockEvent::MainMark(id));
            Ok(id)
        }
        fn copy_waits(&self, main_mark: usize) -> anyhow::Result<()> {
            self.0.record(MockEvent::CopyWaits(main_mark));
            Ok(())
        }
        fn copy_beside(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
            self.0.record(MockEvent::CopyBesideStart);
            self.0.in_copy.store(true, Ordering::Relaxed);
            let r = f();
            self.0.in_copy.store(false, Ordering::Relaxed);
            self.0.record(MockEvent::CopyBesideEnd);
            r
        }
        fn copy_independent(&self, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
            self.0.record(MockEvent::CopyIndependentStart);
            self.0.in_copy.store(true, Ordering::Relaxed);
            let r = f();
            self.0.in_copy.store(false, Ordering::Relaxed);
            self.0.record(MockEvent::CopyIndependentEnd);
            r
        }
        fn copy_join(&self) -> anyhow::Result<()> {
            self.0.record(MockEvent::CopyJoin);
            if let Some(msg) = self.0.fail_copy_join.lock().unwrap().take() {
                anyhow::bail!("{msg}");
            }
            Ok(())
        }
        fn graph(&self, _key: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> {
            self.0.graph_calls.fetch_add(1, Ordering::Relaxed);
            f()
        }
        fn capturing(&self) -> bool {
            self.0.capturing.load(Ordering::Relaxed)
        }
        fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
            let mut v = vec![0u32; words.max(1)].into_boxed_slice();
            let ptr = v.as_mut_ptr();
            let addr = self.0.next_addr.fetch_add(((words.max(1) * 4) as u64).next_multiple_of(256), Ordering::Relaxed);
            Ok((Buf::new(addr, words.max(1) * 4, v), ptr))
        }
        fn kv_words(&self, n: usize, _hd: usize) -> usize {
            n
        }
        fn kv_rows(&self) -> bool {
            true
        }
        fn rms_norm_rope_qk_rows(&self, _q: u64, _qs: usize, _qw: u64, _qo: u64, _nh: usize, _k: u64, _kw: u64, _ko: u64, _nkv: usize, _hd: usize, _eps: f32, _nr: usize, _step: u64, _base: f32, _v: u64, _kvt: u64, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_rows(&self, _q: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _scale: f32, _nt: usize, _sink: u64, _win: usize, _kvt: u64, _splits: usize) -> anyhow::Result<()> { Ok(()) }
        fn gemm(&self, _ty: GgmlType, _r: usize, _c: usize, _t: u64, _nt: usize, _x: u64, _xs: usize, _nx: usize, _xr: u64, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> { Ok(()) }
        fn int8_gemm(&self, _ty: GgmlType) -> bool { false }
        fn gemm_dense(&self, w: &GpuTensor, _n: usize, _x: u64, _xs: usize, _y: u64, _ys: usize, _act: i32) -> anyhow::Result<()> {
            self.0.record(MockEvent::ComputeWeightRead { weight_addr: w.ptr });
            Ok(())
        }
        fn gemv(&self, w: &GpuTensor, _x: u64, _y: u64) -> anyhow::Result<()> {
            self.0.record(MockEvent::ComputeWeightRead { weight_addr: w.ptr });
            Ok(())
        }
        fn gemvn(&self, w: &GpuTensor, _x: u64, _xs: usize, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> {
            self.0.record(MockEvent::ComputeWeightRead { weight_addr: w.ptr });
            Ok(())
        }
        fn gemvq(&self, w: &GpuTensor, _x: u64, _xs: usize, _xq: u64, _y: u64, _ys: usize, _nt: usize) -> anyhow::Result<()> {
            self.0.record(MockEvent::ComputeWeightRead { weight_addr: w.ptr });
            Ok(())
        }
        fn moe_gemv(&self, _ty: GgmlType, _r: usize, _c: usize, _w: u64, _s: usize, _ids: u64, _k: usize, _x: u64, _xs: usize, _xg: usize, _y: u64, _pair: Option<(i64, i64)>, _xq: u64) -> anyhow::Result<()> { Ok(()) }
        fn dequant(&self, _w: &GpuTensor, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn quant_xq(&self, _x: u64, _xs: usize, _n: usize, _nt: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm(&self, _x: u64, _xs: usize, w: u64, _out: u64, _os: usize, _n: usize, _r: usize, _eps: f32) -> anyhow::Result<()> {
            self.0.record(MockEvent::ComputeWeightRead { weight_addr: w });
            Ok(())
        }
        fn rms_norm_q(&self, _x: u64, _xs: usize, w: u64, _out: u64, _os: usize, _n: usize, _r: usize, _eps: f32, _xq: u64, _res: u64) -> anyhow::Result<()> {
            self.0.record(MockEvent::ComputeWeightRead { weight_addr: w });
            Ok(())
        }
        fn hc_silu(&self, _x: u64, _sc: f32, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn hc_mix(&self, _xn: u64, _g: u64, _out: u64, _n: usize, _hc: usize, _nt: usize) -> anyhow::Result<()> { Ok(()) }
        fn hc_write(&self, _r: u64, _out: u64, _inj: u64, _n: usize, _hc: usize, _nt: usize, _clear: bool) -> anyhow::Result<()> { Ok(()) }
        fn argmax_rows(&self, _x: u64, _n: usize, _r: usize, _out: u64) -> anyhow::Result<()> { Ok(()) }
        fn l2_norm(&self, _x: u64, _n: usize, _p: usize, _s: usize, _r: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn rope_pairs(&self, _x: u64, _s: usize, _h: usize, _p: usize, _nr: usize, _step: u64, _base: f32, _lo: usize, _hi: usize) -> anyhow::Result<()> { Ok(()) }
        fn rms_norm_rope_kv(&self, _x: u64, _xs: usize, _w: u64, _out: u64, _n: usize, _r: usize, _eps: f32, _p: usize, _nr: usize, _step: u64, _base: f32, _v: u64, _kc: u64, _vc: u64) -> anyhow::Result<()> { Ok(()) }
        fn add(&self, _x: u64, _y: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn swiglu(&self, _g: u64, _u: u64, _n: usize) -> anyhow::Result<()> { Ok(()) }
        fn ssm_gates(&self, _b: u64, _g: u64, _d: u64, _a: u64, _n: usize, _nv: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_silu(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _nn: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn deltanet(&self, _y: u64, _s: u64, _b: u64, _g: u64, _d: u64, _a: u64, _o: u64, _nk: usize, _nv: usize, _i: bool, _dk: usize, _dv: usize, _sc: f32, _t: usize, _ych: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn conv_seq(&self, _qkv: u64, _st: u64, _w: u64, _y: u64, _ch: usize, _kw: usize, _t: usize, _snap: u64, _nsnap: usize) -> anyhow::Result<()> { Ok(()) }
        fn dflash2_conv(&self, _x: u64, _dw: u64, _base: u64, _out: u64, _h: usize, _gs: usize, _k: usize, _t: usize, _part: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_prefill_m(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _step: u64, _t: usize, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _qm: u64, _mw: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine_seq(&self, _x: u64, _ye: u64, _wts: u64, _inv: u64, _k: usize, _sh: u64, _sg: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn norm_gate(&self, _o: u64, _w: u64, _z: u64, _n: usize, _h: usize, _eps: f32) -> anyhow::Result<()> { Ok(()) }
        fn kv_store(&self, _k: u64, _v: u64, _kc: u64, _vc: u64, _n: usize, _t: usize, _step: u64, _hd: usize) -> anyhow::Result<()> { Ok(()) }
        fn attn_decode_gq(&self, _q: u64, _kc: u64, _vc: u64, _qg: u64, _out: u64, _part: u64, _step: u64, _nh: usize, _nkv: usize, _hd: usize, _sc: f32, _gq: i32, _nt: usize, _sink: u64, _win: usize) -> anyhow::Result<()> { Ok(()) }
        fn router_topk(&self, _p: u64, _n: usize, _k: usize, _es: f32, _ids: u64, _wts: u64, _t: usize, _sig: bool) -> anyhow::Result<()> { Ok(()) }
        fn moe_route(&self, _p: u64, _n: usize, _k: usize, _es: f32, _tbl: u64, _ids: u64, _wts: u64, _sl: u64, _wh: u64, _h: u64, _mb: u64, _nh: usize, _ho: usize, _step: u64, _t: usize, _pid: u64, _sig: bool, _hid: u64, _hmin: i32) -> anyhow::Result<()> { Ok(()) }
        fn moe_combine(&self, _x: u64, _ye: u64, _w: u64, _k: usize, _sh: u64, _sg: u64, _mb: u64, _yo: usize, _step: u64, _sl: u64, _n: usize, _t: usize) -> anyhow::Result<()> { Ok(()) }
        fn hadamard(&self, _x: u64, _u: u64, _s: u64, _perm: u64, _out: u64, _n: usize, _block: usize, _rows: usize) -> anyhow::Result<()> { Ok(()) }
    }

    fn compare_logits(label: &str, got: &[f32], want: &[f32], rel_tol: f64, abs_tol: f64) -> (f64, f64) {
        assert_eq!(got.len(), want.len(), "{label}: length mismatch");
        let (mut sq, mut norm, mut max_abs) = (0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in got.iter().zip(want) {
            assert!(a.is_finite() && b.is_finite(), "{label}: non-finite value {a} vs {b}");
            let (a, b) = (f64::from(a), f64::from(b));
            sq += (a - b).powi(2);
            norm += b * b;
            max_abs = max_abs.max((a - b).abs());
        }
        let rel = (sq / norm.max(1e-30)).sqrt();
        assert!(
            rel <= rel_tol && max_abs <= abs_tol,
            "{label}: rel L2 {rel:.6e} (limit {rel_tol:.6e}), max abs {max_abs:.6e} (limit {abs_tol:.6e})"
        );
        (rel, max_abs)
    }

    #[test]
    fn resident_layer_count_validation() {
        let dir = TempDir::new("count");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        for valid in 0..=m.cfg.n_layer {
            validate_resident_layers(&m, valid).unwrap();
        }
        let err = validate_resident_layers(&m, m.cfg.n_layer + 1).unwrap_err().to_string();
        assert!(err.contains("--resident-layers 5 exceeds model layer count 4"), "{err}");
    }

    #[test]
    fn weight_stream_config_validation_and_env_resolution() {
        assert_eq!(WeightStreamMode::parse("sync").unwrap(), WeightStreamMode::Sync);
        assert_eq!(WeightStreamMode::parse("ASYNC").unwrap(), WeightStreamMode::Async);
        assert!(WeightStreamMode::parse("prefetch").is_err());

        assert_eq!(
            WeightStreamConfig::resolve(WeightStreamMode::Sync, None, None).unwrap(),
            WeightStreamConfig::sync()
        );
        assert_eq!(
            WeightStreamConfig::resolve(WeightStreamMode::Sync, Some("1"), Some("0")).unwrap(),
            WeightStreamConfig::sync()
        );
        assert_eq!(
            WeightStreamConfig::resolve(WeightStreamMode::Async, None, None).unwrap(),
            WeightStreamConfig::async_double()
        );
        assert_eq!(
            WeightStreamConfig::resolve(WeightStreamMode::Async, Some("1"), None).unwrap(),
            WeightStreamConfig::async_single()
        );
        assert_eq!(
            WeightStreamConfig::resolve(WeightStreamMode::Async, Some("1"), Some("0")).unwrap(),
            WeightStreamConfig::async_single()
        );
        assert_eq!(
            WeightStreamConfig::resolve(WeightStreamMode::Async, Some("2"), Some("0")).unwrap(),
            WeightStreamConfig::async_double()
        );
        assert_eq!(
            WeightStreamConfig::resolve(WeightStreamMode::Async, Some("2"), Some("1")).unwrap(),
            WeightStreamConfig::async_double_prefetch()
        );

        // Invalid combinations must fail closed.
        for (mode, buf, pf, needle) in [
            (WeightStreamMode::Sync, Some("2"), None, "requires STRATA_WEIGHT_BUFFERS=1"),
            (WeightStreamMode::Async, Some("0"), None, "expected 1 or 2"),
            (WeightStreamMode::Async, Some("3"), None, "expected 1 or 2"),
            (WeightStreamMode::Async, Some("two"), None, "invalid STRATA_WEIGHT_BUFFERS"),
            (WeightStreamMode::Sync, Some("1"), Some("1"), "requires STRATA_WEIGHT_PREFETCH=0"),
            (WeightStreamMode::Async, Some("1"), Some("1"), "requires STRATA_WEIGHT_BUFFERS=2"),
            (WeightStreamMode::Async, Some("2"), Some("2"), "expected 0 or 1"),
            (WeightStreamMode::Async, Some("2"), Some("yes"), "invalid STRATA_WEIGHT_PREFETCH"),
        ] {
            let err = WeightStreamConfig::resolve(mode, buf, pf).unwrap_err().to_string();
            assert!(err.contains(needle), "expected {needle:?} in {err:?}");
        }
    }

    #[test]
    fn packing_alignment_bounds_and_f16_widening() {
        let dir = TempDir::new("pack_f16");
        let path = dir.path().join("q3_f16.gguf");
        write_multilayer_qwen3(&path, 5, true);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let packed = pack_dense_stream_layers(&m, 1, "vulkan").unwrap();
        assert_eq!(packed.layer_ranges.len(), 4);
        assert!(packed.max_bytes.is_multiple_of(STREAM_ALIGN));
        let slab = packed.host_slab.as_ref();
        assert_eq!(slab.as_ptr() as usize % HOST_PAGE_ALIGN, 0, "host slab must be 4096-byte page aligned");
        assert_eq!(slab.len() % HOST_PAGE_ALIGN, 0, "host slab allocation must be page-sized");
        for &(start, end) in &packed.layer_ranges {
            let len = end - start;
            assert_eq!(start % STREAM_ALIGN, 0);
            assert!(len.is_multiple_of(STREAM_ALIGN));
            assert!(len <= packed.max_bytes);
        }

        // Verify non-overlap, 256-byte alignment, and exact F16->F32 widening for norm tensors.
        let mut by_layer: HashMap<usize, Vec<&PackedStreamSpec>> = HashMap::new();
        for s in &packed.specs {
            assert_eq!(s.compute.offset % STREAM_ALIGN, 0);
            if s.source_ty == GgmlType::F16 {
                assert_eq!(s.compute.ty, GgmlType::F32);
                assert_eq!(s.compute.bytes, s.rows * s.cols * 4);
                let orig = m.w.layer(s.il, s.name).unwrap();
                let mut want = vec![0f32; s.rows * s.cols];
                dequant_row(GgmlType::F16, orig.data, &mut want);
                let (lstart, lend) = packed.layer_ranges[s.il - 1];
                let layer_slice = &slab[lstart..lend];
                let packed_bytes = &layer_slice[s.compute.offset..s.compute.offset + s.compute.bytes];
                let got: Vec<f32> = packed_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect();
                assert_eq!(got, want, "F16->F32 pack mismatch on blk.{}.{}", s.il, s.name);
            }
            by_layer.entry(s.il).or_default().push(s);
        }
        for (il, mut list) in by_layer {
            list.sort_by_key(|s| s.compute.offset);
            for w in list.windows(2) {
                assert!(
                    w[0].compute.offset + w[0].compute.bytes <= w[1].compute.offset,
                    "overlap in layer {il}"
                );
            }
        }

        // Verify independent tensor views across two disjoint staging slots.
        let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let layout = plan_dense_stream_layers(&m, 1, "cuda").unwrap();
        let cfg = WeightStreamConfig::async_double();
        let budget = compute_budget_for_layout(&m, &MockHandle(mock.clone()), 64, 16, 0, cfg, &layout).unwrap();
        let (ds, map) = build_dense_stream(&m, &MockHandle(mock.clone()), layout, cfg).unwrap();
        assert_eq!(budget.staging, ds.staging_total_bytes());
        assert_eq!(budget.staging_slot, ds.slot_bytes);
        assert_eq!(budget.host_slab_bytes, ds.host_slab.len());
        assert_eq!(budget.packed_host, ds.layer_ranges.last().unwrap().1);
        assert_eq!(ds.host_slab.as_ref(), packed.host_slab.as_ref());
        assert_eq!(ds.layer_ranges, packed.layer_ranges);
        assert_eq!(ds.slots.len(), 2);
        let s0_lo = ds.slots[0].buf.addr();
        let s0_hi = s0_lo + ds.slots[0].buf.len() as u64;
        let s1_lo = ds.slots[1].buf.addr();
        let s1_hi = s1_lo + ds.slots[1].buf.len() as u64;
        assert!(s0_hi <= s1_lo || s1_hi <= s0_lo, "staging slots must not overlap");
        for (&(il, _), gt) in &map {
            let slot_idx = (il - 1) % 2;
            let (lo, hi) = if slot_idx == 0 { (s0_lo, s0_hi) } else { (s1_lo, s1_hi) };
            let end = gt.ptr + gt.bytes() as u64;
            assert!(
                gt.ptr >= lo && end <= hi,
                "layer {il} (slot {slot_idx}) view [{:#x}..{:#x}) outside slot [{lo:#x}..{hi:#x})",
                gt.ptr,
                end
            );
            assert_eq!(gt.ptr % STREAM_ALIGN as u64, 0);
        }

        // Verify staging bounds & alignment checks on WeightLayout::view.
        let good_buf = Buf::new(0x1000, packed.max_bytes, ());
        for s in &packed.specs {
            let v = s.compute.view(&good_buf).unwrap();
            assert_eq!(v.len(), s.compute.bytes);
            assert_eq!(v.addr() % STREAM_ALIGN as u64, 0);
        }
        let tiny_buf = Buf::new(0x1000, packed.max_bytes - 1, ());
        assert!(packed.specs.iter().any(|s| s.compute.view(&tiny_buf).is_err()));
        let unaligned_buf = Buf::new(0x1004, packed.max_bytes, ());
        assert!(packed.specs[0].compute.view(&unaligned_buf).is_err());
    }

    #[test]
    fn bonsai_2b_and_9b_profiles_and_budget_enforcement() {
        let dir = TempDir::new("bonsai_budgets");
        let configs = [
            ("sync-1", WeightStreamConfig::sync()),
            ("async-1", WeightStreamConfig::async_single()),
            ("async-2", WeightStreamConfig::async_double()),
        ];

        // Ternary-Bonsai-2-2B-Q2_0 geometry: 24 layers (18 DeltaNet, 6 Attn), hidden 2048, ff 6144, tied head.
        let p2 = dir.path().join("bonsai_2b_q2.gguf");
        write_qwen35_gguf(
            &p2,
            &Qwen35Opts {
                layers: 24,
                embed: 2048,
                ff: 6144,
                vocab: 248320,
                nh: 8,
                nkv: 2,
                hd: 256,
                ssm_nv: 16,
                ssm_nk: 16,
                ssm_dk: 128,
                hadamard_block: 512,
                separate_head: false,
                q2_weights: true,
                f16_norm: false,
                populate: false,
                extra_stream_tensor: None,
                loop_second_layer: false,
                moe: false,
            },
        );
        let g2 = Gguf::open_with_moe_options(&p2, MoeOptions { defer_preload: true, ..Default::default() }).unwrap();
        let m2 = Model::load(&g2).unwrap();
        let cuda_mock = MockGpu::new("cuda", 1800 << 20, 2048 << 20);
        for (ctx, chunk) in [(256usize, 32usize), (4096, 256)] {
            for res in [24usize, 12, 0] {
                for &(label, cfg) in &configs {
                    let b = compute_budget(&m2, &MockHandle(cuda_mock.clone()), ctx, chunk, res, 256 << 20, cfg).unwrap();
                    let req_mib = b.required_vram().unwrap() as f64 / 1048576.0;
                    let host_mib = b.host_bytes("cuda").unwrap() as f64 / 1048576.0;
                    let pinned_mib = b.estimated_pinned_host_bytes("cuda").unwrap() as f64 / 1048576.0;
                    let h2d_mib = b.packed_host as f64 / 1048576.0;
                    eprintln!(
                        "Bonsai 2B Q2_0 [{label}] resident {res}/24 (ctx={ctx},chunk={chunk},margin=256M): est VRAM {req_mib:.2} MiB, staging {}x{:.2}={:.2} MiB, H2D/pass {h2d_mib:.2} MiB, host reserve {host_mib:.2} MiB, est pinned {pinned_mib:.2} MiB",
                        b.staging_buffers,
                        b.staging_slot as f64 / 1048576.0,
                        b.staging as f64 / 1048576.0,
                    );
                }
            }
        }
        let b2_full = compute_budget(&m2, &MockHandle(cuda_mock.clone()), 256, 32, 24, 256 << 20, WeightStreamConfig::sync()).unwrap();
        let b2_sync1 = compute_budget(&m2, &MockHandle(cuda_mock.clone()), 256, 32, 12, 256 << 20, WeightStreamConfig::sync()).unwrap();
        let b2_async1 = compute_budget(&m2, &MockHandle(cuda_mock.clone()), 256, 32, 12, 256 << 20, WeightStreamConfig::async_single()).unwrap();
        let b2_async2 = compute_budget(&m2, &MockHandle(cuda_mock.clone()), 256, 32, 12, 256 << 20, WeightStreamConfig::async_double()).unwrap();
        let model_owned = 73 << 20;
        assert_eq!(b2_sync1.total_host_bytes(model_owned, "cuda").unwrap(), model_owned + b2_sync1.host_bytes("cuda").unwrap());
        assert!(b2_sync1.total_host_bytes(usize::MAX, "cuda").is_err());
        assert_eq!(b2_full.staging, 0);
        assert_eq!(b2_full.staging_buffers, 0);
        assert_eq!(b2_sync1.staging, b2_sync1.staging_slot);
        assert_eq!(b2_async1.staging, b2_sync1.staging_slot);
        assert_eq!(
            b2_async2.staging,
            b2_async2.staging_slot_capacities[0] + b2_async2.staging_slot_capacities[1]
        );
        assert!(b2_async2.staging <= 2 * b2_sync1.staging_slot);
        assert_eq!(
            b2_async2.required_vram().unwrap() - b2_async1.required_vram().unwrap(),
            b2_async2.staging - b2_async1.staging
        );
        assert_eq!(b2_sync1.pinned_host_target, 0);
        assert_eq!(b2_async1.pinned_host_target, b2_async1.host_slab_bytes);
        assert_eq!(b2_async2.pinned_host_target, b2_async2.host_slab_bytes);
        assert_eq!(
            b2_async2.estimated_pinned_host_bytes("cuda").unwrap(),
            DenseStreamBudget::pinned_ring_bytes("cuda") + b2_async2.host_slab_bytes
        );
        assert_eq!(b2_async2.host_bytes("cuda").unwrap(), b2_sync1.host_bytes("cuda").unwrap());

        // Ternary-Bonsai-2-9B-Q2_0 geometry: 32 layers (24 DeltaNet, 8 Attn), hidden 4096, ff 12288, separate output.weight.
        let p9 = dir.path().join("bonsai_9b_q2.gguf");
        write_qwen35_gguf(
            &p9,
            &Qwen35Opts {
                layers: 32,
                embed: 4096,
                ff: 12288,
                vocab: 248320,
                nh: 16,
                nkv: 4,
                hd: 256,
                ssm_nv: 32,
                ssm_nk: 16,
                ssm_dk: 128,
                hadamard_block: 4096,
                separate_head: true,
                q2_weights: true,
                f16_norm: false,
                populate: false,
                extra_stream_tensor: None,
                loop_second_layer: false,
                moe: false,
            },
        );
        let g9 = Gguf::open_with_moe_options(&p9, MoeOptions { defer_preload: true, ..Default::default() }).unwrap();
        let m9 = Model::load(&g9).unwrap();
        for res in [0usize, 8, 12, 16, 20, 32] {
            for &(label, cfg) in &configs {
                let b = compute_budget(&m9, &MockHandle(cuda_mock.clone()), 256, 32, res, 256 << 20, cfg).unwrap();
                let req_mib = b.required_vram().unwrap() as f64 / 1048576.0;
                let host_mib = b.host_bytes("cuda").unwrap() as f64 / 1048576.0;
                let pinned_mib = b.estimated_pinned_host_bytes("cuda").unwrap() as f64 / 1048576.0;
                let h2d_mib = b.packed_host as f64 / 1048576.0;
                eprintln!(
                    "Bonsai 9B Q2_0 [{label}] resident {res}/32 (ctx=256,chunk=32,margin=256M): est VRAM {req_mib:.2} MiB, staging {}x{:.2}={:.2} MiB, H2D/pass {h2d_mib:.2} MiB, host reserve {host_mib:.2} MiB, est pinned {pinned_mib:.2} MiB",
                    b.staging_buffers,
                    b.staging_slot as f64 / 1048576.0,
                    b.staging as f64 / 1048576.0,
                );
                if res == 32 {
                    assert_eq!(b.staging, 0);
                    assert!(b.required_vram().unwrap() > (2048 << 20), "full 9B must exceed 2 GiB VRAM");
                }
                if res == 20 {
                    assert!(b.required_vram().unwrap() > (1850 << 20), "20/12 on 9B exceeds GTX 1050 free VRAM");
                    assert!(check_vram_budget(1900 << 20, 2048 << 20, b.required_vram().unwrap(), 256, 32, res, 32, "pre-load").is_err());
                }
                if res == 12 {
                    assert!(b.required_vram().unwrap() < (1600 << 20), "12/20 on 9B ({label}) should stay under 1600 MiB");
                }
            }
        }
        for (ctx, chunk, res) in [(4096usize, 32usize, 12usize), (4096, 32, 16)] {
            for &(label, cfg) in &configs {
                let b = compute_budget(&m9, &MockHandle(cuda_mock.clone()), ctx, chunk, res, 256 << 20, cfg).unwrap();
                eprintln!(
                    "Bonsai 9B Q2_0 [{label}] resident {res}/32 (ctx={ctx},chunk={chunk},margin=256M): est VRAM {:.2} MiB, staging {:.2} MiB, host reserve {:.2} MiB, est pinned {:.2} MiB",
                    b.required_vram().unwrap() as f64 / 1048576.0,
                    b.staging as f64 / 1048576.0,
                    b.host_bytes("cuda").unwrap() as f64 / 1048576.0,
                    b.estimated_pinned_host_bytes("cuda").unwrap() as f64 / 1048576.0,
                );
            }
        }

        // Verify double-buffer VRAM budget boundary: fits async-1 but rejects async-2!
        let p_small = dir.path().join("small_q35.gguf");
        write_qwen35_gguf(&p_small, &Qwen35Opts::default());
        let gs = Gguf::open(&p_small).unwrap();
        let ms = Model::load(&gs).unwrap();
        let probe = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let b1 = compute_budget(&ms, &MockHandle(probe.clone()), 64, 16, 1, 0, WeightStreamConfig::async_single()).unwrap();
        let b2 = compute_budget(&ms, &MockHandle(probe.clone()), 64, 16, 1, 0, WeightStreamConfig::async_double()).unwrap();
        let extra_slot = b2.staging - b1.staging;
        assert!(extra_slot > 0);
        assert_eq!(b2.required_vram().unwrap() - b1.required_vram().unwrap(), extra_slot);
        // Pick free VRAM right between b1 and b2 requirements: async-1 fits, async-2 fails pre-load VRAM check!
        let between_vram = b1.required_vram().unwrap() + (extra_slot / 2);
        assert!(between_vram < b2.required_vram().unwrap());
        let vram_fit_1 = MockGpu::new("cuda", between_vram, 1024 << 20);
        let _gm1 = GpuModel::load_with_stream_config(&ms, Box::new(MockHandle(vram_fit_1)), 64, 16, 0, 0, 1, WeightStreamConfig::async_single(), None).unwrap();
        let vram_reject_2 = MockGpu::new("cuda", between_vram, 1024 << 20);
        let err2 = GpuModel::load_with_stream_config(&ms, Box::new(MockHandle(vram_reject_2)), 64, 16, 0, 0, 1, WeightStreamConfig::async_double(), None)
            .err().unwrap().to_string();
        assert!(err2.contains("VRAM budget exceeded"), "{err2}");

        // Unified host RAM cap enforcement under both sync and async.
        let ok_vram = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let small_budget = compute_budget(&ms, &MockHandle(ok_vram.clone()), 64, 16, 1, 0, WeightStreamConfig::async_double()).unwrap();
        let minimum = small_budget.total_host_bytes(ms.ram_estimate(), "cuda").unwrap();
        let below_minimum = GpuModel::load_with_stream_config(&ms, Box::new(MockHandle(ok_vram.clone())), 64, 16, 0, 0, 1, WeightStreamConfig::async_double(), Some((minimum - 1) as u64))
            .err().unwrap().to_string();
        assert!(below_minimum.contains("RAM cap"), "{below_minimum}");
        let exact_minimum = GpuModel::load_with_stream_config(&ms, Box::new(MockHandle(ok_vram)), 64, 16, 0, 0, 1, WeightStreamConfig::async_double(), Some(minimum as u64));
        assert!(exact_minimum.is_ok(), "exact minimum host RAM cap should be accepted: {:?}", exact_minimum.err());
    }

    #[test]
    fn unsupported_configurations_are_rejected() {
        let dir = TempDir::new("rejections");

        // 1. Qwen3 MoE may stream, but unexpected layer tensors must still be rejected.
        let p_moe = dir.path().join("moe.gguf");
        crate::testutil::make_qwen3moe(&p_moe);
        let g_moe = Gguf::open(&p_moe).unwrap();
        let m_moe = Model::load(&g_moe).unwrap();
        let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        assert!(validate_resident_layers(&m_moe, 0).is_ok());
        let names = stream_layer_tensors(&m_moe.cfg, 0);
        assert!(names.contains(&"ffn_gate_inp.weight"));
        assert!(!names.contains(&"ffn_gate_exps.weight"));
        let err = stream_layer_layout(&m_moe, 0, "vulkan").err().unwrap().to_string();
        assert!(err.contains("unexpected tensor"), "{err}");

        // 2. Looped physical layers rejection when streaming (< n_layer)
        let p_loop = dir.path().join("loop.gguf");
        write_qwen35_gguf(&p_loop, &Qwen35Opts { layers: 2, loop_second_layer: true, ..Default::default() });
        let g_loop = Gguf::open(&p_loop).unwrap();
        let m_loop = Model::load(&g_loop).unwrap();
        let err = GpuModel::load_with_resident_layers(&m_loop, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 1, None)
            .err().unwrap().to_string();
        assert!(err.contains("looped physical layers"), "{err}");

        // 3. Unexpected extra tensor in streamed layer rejection
        let p_extra = dir.path().join("extra.gguf");
        write_qwen35_gguf(&p_extra, &Qwen35Opts { layers: 2, extra_stream_tensor: Some("mystery.weight".into()), ..Default::default() });
        let g_extra = Gguf::open(&p_extra).unwrap();
        let m_extra = Model::load(&g_extra).unwrap();
        let err = GpuModel::load_with_resident_layers(&m_extra, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 1, None)
            .err().unwrap().to_string();
        assert!(err.contains("unexpected tensor"), "{err}");

        // 4. Multi-slot, partial range, and speculative draft rejection on valid dense model
        let p_dense = dir.path().join("dense.gguf");
        write_qwen35_gguf(&p_dense, &Qwen35Opts::default());
        let g_dense = Gguf::open(&p_dense).unwrap();
        let m_dense = Model::load(&g_dense).unwrap();
        assert!(validate_streaming_config(&m_dense, 0..3, 1, 0, false, 1).is_err());
        assert!(validate_streaming_config(&m_dense, 0..4, 2, 0, false, 1).is_err());
        assert!(validate_streaming_config(&m_dense, 0..4, 1, 1, false, 1).is_err());
        assert!(validate_streaming_config(&m_dense, 0..4, 1, 0, true, 1).is_err());

        // 5. Reject --weight-stream async on a backend reporting AsyncCopyCapability::Unsupported (no silent fallback!).
        let unsupported_gpu = MockGpu::with_capability("cuda", 512 << 20, 1024 << 20, AsyncCopyCapability::Unsupported);
        let cap_err = GpuModel::load_with_stream_config(
            &m_dense,
            Box::new(MockHandle(unsupported_gpu.clone())),
            64,
            16,
            0,
            0,
            1,
            WeightStreamConfig::async_double(),
            None,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(cap_err.contains("does not support --weight-stream async"), "{cap_err}");
        // Even with resident == n_layer, async on an unsupported backend is rejected fail-closed.
        let cap_err_full = GpuModel::load_with_stream_config(
            &m_dense,
            Box::new(MockHandle(unsupported_gpu)),
            64,
            16,
            0,
            0,
            4,
            WeightStreamConfig::async_single(),
            None,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(cap_err_full.contains("does not support --weight-stream async"), "{cap_err_full}");

        // 6. Runtime unsupported methods, capturing guard, beside_active guard, and premature slot reuse prevention!
        let mut gm = GpuModel::load_with_stream_config(
            &m_dense,
            Box::new(MockHandle(mock.clone())),
            64,
            16,
            0,
            0,
            0,
            WeightStreamConfig::async_double(),
            None,
        )
        .unwrap();
        assert!(gm.rollback(0, 1).is_err());
        assert!(gm.rollback_tokens(0, 1, &[1, 2]).is_err());
        assert!(gm.load_prompt_cache(dir.path().join("p.pc").as_path()).is_err());
        assert!(gm.save_slot(0, dir.path().join("s.pc").as_path()).is_err());
        assert!(gm.restore_slot(0, dir.path().join("s.pc").as_path(), 0).is_err());
        assert!(gm.step_rows(&[(0, 1, true)]).is_err());
        assert!(gm.with_vram_room(1024, || Ok(())).is_err());

        mock.capturing.store(true, Ordering::Relaxed);
        assert!(gm.stage_stream_layer(0).unwrap_err().to_string().contains("graph capture"));
        mock.capturing.store(false, Ordering::Relaxed);

        mock.beside_forced.store(true, Ordering::Relaxed);
        assert!(gm.stage_stream_layer(0).unwrap_err().to_string().contains("side queue is active"));
        mock.beside_forced.store(false, Ordering::Relaxed);

        // Premature reuse prevention: stage layer 0 (slot 0) without finishing it; staging layer 2 (same slot 0)
        // must fail closed instead of overwriting slot 0 while compute is still using it!
        gm.stage_stream_layer(0).unwrap();
        let reuse_err = gm.stage_stream_layer(2).unwrap_err().to_string();
        assert!(reuse_err.contains("premature reuse prevented"), "{reuse_err}");
        // Layer 1 uses independent slot 1 -> succeeds while slot 0 is in use!
        gm.stage_stream_layer(1).unwrap();
        let reuse_err1 = gm.stage_stream_layer(3).unwrap_err().to_string();
        assert!(reuse_err1.contains("premature reuse prevented"), "{reuse_err1}");
        // Completing layers 0 and 1 releases both slots safely.
        gm.finish_stream_layer(0).unwrap();
        gm.finish_stream_layer(1).unwrap();
        gm.stage_stream_layer(2).unwrap();
        gm.finish_stream_layer(2).unwrap();
    }

    #[test]
    fn destructor_drain_failures() {
        let dir = TempDir::new("drop_drain_failure");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let gm = GpuModel::load_with_stream_config(
            &m, Box::new(MockHandle(mock.clone())), 64, 4, 0, 0, 0,
            WeightStreamConfig::async_double(), None,
        ).unwrap();
        gm.stage_stream_layer(0).unwrap();
        let (slab_addr, slab_len) = {
            let stream = gm.stream.as_ref().unwrap();
            (stream.host_slab.as_ptr() as usize, stream.host_slab.len())
        };
        assert!(mock.is_range_pinned(slab_addr, slab_len));

        // A failed join is recoverable at destruction only when the full queue drain succeeds.
        *mock.fail_copy_join.lock().unwrap() = Some("injected copy_join failure".into());
        mock.take_events();
        drop(gm);
        let events = mock.take_events();
        let join = events.iter().position(|e| *e == MockEvent::CopyJoin).unwrap();
        let drain = events.iter().position(|e| *e == MockEvent::SyncFreed).unwrap();
        let unpin = events.iter().position(|e| matches!(e, MockEvent::UnpinHost { .. })).unwrap();
        assert!(join < drain && drain < unpin);
        assert!(!mock.is_range_pinned(slab_addr, slab_len));

        // A failed full drain must abort before GpuModel fields or backend Drop can unpin/free
        // storage still reachable by DMA. Exercise the real destructor in a child process.
        let sentinel = dir.path().join("unpin-after-failed-drain");
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("gpu_model::dense_stream::tests::destructor_sync_freed_failure_child")
            .arg("--nocapture")
            .env("STRATA_TEST_FAILED_FINAL_DRAIN", "1")
            .env("STRATA_TEST_UNPIN_SENTINEL", &sentinel)
            .output().unwrap();
        assert!(!output.status.success(), "failed final drain must not return normally");
        assert!(String::from_utf8_lossy(&output.stderr).contains("final GPU drain failed"));
        assert!(!sentinel.exists(), "failed final drain must not unpin the DMA source");
        #[cfg(unix)] {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(output.status.signal(), Some(6), "failed final drain must abort");
        }
    }

    #[test]
    fn destructor_sync_freed_failure_child() {
        if std::env::var_os("STRATA_TEST_FAILED_FINAL_DRAIN").is_none() { return; }
        let dir = TempDir::new("drop_full_drain_failure");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let gm = GpuModel::load_with_stream_config(
            &m, Box::new(MockHandle(mock.clone())), 64, 4, 0, 0, 0,
            WeightStreamConfig::async_double(), None,
        ).unwrap();
        gm.stage_stream_layer(0).unwrap();
        *mock.fail_sync_freed.lock().unwrap() = Some("injected sync_freed failure".into());
        drop(gm);
        panic!("failed full drain must abort before this line");
    }

    // Process-wide RSS and peak RSS can change while unrelated tests run.
    fn stable_stats(gm: &GpuModel<'_>) -> DenseStreamStats {
        DenseStreamStats { measured_rss_bytes: None, measured_hwm_bytes: None, ..gm.stream_stats().unwrap() }
    }

    #[test]
    fn async_event_ordering_staging_ownership_and_host_lifetime() {
        let dir = TempDir::new("async_order");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let layer_sum: usize = (0..4).map(|il| stream_layer_layout(&m, il, "cuda").unwrap().1).sum();

        // 1. Synchronous reference (1 buffer, prefetch 0): one sync per upload plus one before each reuse, 0 GPU waits, unpinned slab.
        {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(
                &m,
                Box::new(MockHandle(mock.clone())),
                64,
                4,
                0,
                0,
                0,
                WeightStreamConfig::sync(),
                None,
            )
            .unwrap();
            let st0 = gm.stream_stats().unwrap();
            assert_eq!((st0.mode, st0.buffers, st0.prefetch, st0.host_pinned), (WeightStreamMode::Sync, 1, 0, false));
            mock.take_events();
            gm.step(1).unwrap();
            let st = gm.stream_stats().unwrap();
            assert_eq!(st.htod_transfers, 4);
            assert_eq!(st.htod_bytes, layer_sum as u64);
            assert_eq!(st.per_layer_host_syncs, 7);
            assert_eq!(st.ready_waits, 0);
            assert_eq!(st.consumed_waits, 0);
            assert_eq!(st.overlap_opportunities, 0);
            assert_eq!(st.slot_transfers, [4, 0]);
        }

        // 2. Async single-buffer (1 buffer, prefetch 0) on DedicatedCopyQueue:
        //    0 per-layer host syncs, pinned host slab, L0 uses CopyIndependent, L1..3 use CopyBeside,
        //    every transfer is followed by CopyJoin before compute reads slot 0.
        {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(
                &m,
                Box::new(MockHandle(mock.clone())),
                64,
                4,
                0,
                0,
                0,
                WeightStreamConfig::async_single(),
                None,
            )
            .unwrap();
            let (slab_addr, slab_len) = {
                let ds = gm.stream.as_ref().unwrap();
                let sl = ds.host_slab.as_ref();
                (sl.as_ptr() as usize, sl.len())
            };
            let slot0_lo = gm.stream.as_ref().unwrap().slots[0].buf.addr();
            let slot0_hi = slot0_lo + gm.stream.as_ref().unwrap().slots[0].buf.len() as u64;
            let load_events = mock.take_events();
            assert!(load_events.contains(&MockEvent::Sync));
            assert!(
                load_events.contains(&MockEvent::PinHostRw { addr: slab_addr, len: slab_len }),
                "async mode on CUDA must pin page-aligned host slab"
            );
            assert_eq!(slab_addr % HOST_PAGE_ALIGN, 0);
            assert_eq!(slab_len % HOST_PAGE_ALIGN, 0);

            gm.step(1).unwrap();
            let evs = mock.take_events();
            let st = gm.stream_stats().unwrap();
            assert_eq!((st.mode, st.buffers, st.prefetch), (WeightStreamMode::Async, 1, 0));
            assert!(st.host_pinned && st.pinned_host_bytes == slab_len);
            assert_eq!(st.htod_transfers, 4);
            assert_eq!(st.htod_bytes, layer_sum as u64);
            assert_eq!(st.per_layer_host_syncs, 0, "async single-buffer must issue ZERO per-layer host syncs");
            assert_eq!(st.ready_waits, 4);
            assert_eq!(st.consumed_waits, 3);
            assert_eq!(st.overlap_opportunities, 0);
            assert_eq!(st.slot_transfers, [4, 0]);
            assert_eq!(mock.graph_calls.load(Ordering::Relaxed), 0);

            // Inspect exact copy/wait ordering: 1 CopyIndependent + 3 CopyBeside, each inside copy queue,
            // reading from pinned host slab, writing to slot0, followed by CopyJoin before ComputeWeightRead(slot0).
            let mut n_ind = 0usize;
            let mut n_beside = 0usize;
            let mut n_sync_before_end = 0usize;
            let mut last_htod_idx = None;
            let mut last_wait_idx = None;
            let mut htod_count = 0usize;
            for (idx, ev) in evs.iter().enumerate() {
                match *ev {
                    MockEvent::CopyIndependentStart => n_ind += 1,
                    MockEvent::CopyBesideStart => n_beside += 1,
                    MockEvent::Htod { in_copy, src_addr, src_len, dst_addr, src_pinned, .. } => {
                        if dst_addr >= slot0_lo && dst_addr < slot0_hi {
                            assert!(in_copy, "streamed layer H2D must execute on copy queue");
                            assert!(src_pinned, "streamed layer H2D must read from pinned host slab");
                            assert!(src_addr >= slab_addr && src_addr + src_len <= slab_addr + slab_len);
                            last_htod_idx = Some(idx);
                            htod_count += 1;
                        }
                    }
                    MockEvent::CopyJoin => {
                        if last_htod_idx.is_some_and(|h| h < idx) {
                            last_wait_idx = Some(idx);
                        }
                    }
                    MockEvent::ComputeWeightRead { weight_addr } => {
                        if weight_addr >= slot0_lo && weight_addr < slot0_hi {
                            assert!(
                                last_wait_idx.is_some_and(|w| w > last_htod_idx.unwrap() && w < idx),
                                "compute read from slot 0 must occur AFTER CopyJoin for the latest H2D"
                            );
                        }
                    }
                    MockEvent::Sync if htod_count < 4 => n_sync_before_end += 1,
                    _ => {}
                }
            }
            assert_eq!((n_ind, n_beside, htod_count, n_sync_before_end), (1, 3, 4, 0));

            // Host-buffer lifetime on Drop: CopyJoin -> SyncFreed -> UnpinHost in strict order!
            drop(gm);
            let drop_evs = mock.take_events();
            let pos_join = drop_evs.iter().position(|e| *e == MockEvent::CopyJoin).expect("Drop must call copy_join");
            let pos_sync = drop_evs.iter().position(|e| *e == MockEvent::SyncFreed).expect("Drop must call sync_freed");
            let pos_unpin = drop_evs
                .iter()
                .position(|e| *e == MockEvent::UnpinHost { addr: slab_addr, len: slab_len })
                .expect("Drop must unpin host slab");
            assert!(pos_join < pos_sync && pos_sync < pos_unpin, "Drop drain order violated: {drop_evs:?}");
        }

        // 3. Async double-buffer (2 buffers, prefetch 0) on DedicatedCopyQueue:
        //    Independent disjoint slots, per-slot consumed_mark (L2 waits on L0's mark, L3 waits on L1's mark),
        //    concurrent-queue CopyIndependent transfers, multi-chunk prefill continuity, and mid-transfer fault drain!
        {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(
                &m,
                Box::new(MockHandle(mock.clone())),
                64,
                4,
                0,
                0,
                0,
                WeightStreamConfig::async_double(),
                None,
            )
            .unwrap();
            let slot0_lo = gm.stream.as_ref().unwrap().slots[0].buf.addr();
            let slot0_hi = slot0_lo + gm.stream.as_ref().unwrap().slots[0].buf.len() as u64;
            let slot1_lo = gm.stream.as_ref().unwrap().slots[1].buf.addr();
            let slot1_hi = slot1_lo + gm.stream.as_ref().unwrap().slots[1].buf.len() as u64;
            assert!(slot0_hi <= slot1_lo || slot1_hi <= slot0_lo);
            assert!(mock.take_events().contains(&MockEvent::Sync), "finish slot initialization before independent DMA");

            // Single forward pass over 4 streamed layers: L0(s0), L1(s1), L2(s0), L3(s1).
            gm.step(1).unwrap();
            let evs = mock.take_events();
            let st = gm.stream_stats().unwrap();
            assert_eq!((st.mode, st.buffers, st.prefetch), (WeightStreamMode::Async, 2, 0));
            assert!(st.copy_queue_overlap);
            assert_eq!(st.htod_transfers, 4);
            assert_eq!(st.per_layer_host_syncs, 0);
            assert_eq!(st.ready_waits, 4);
            assert_eq!(st.consumed_waits, 2, "only L2 (slot0) and L3 (slot1) reuse a slot in a 4-layer pass");
            assert_eq!(st.slot_transfers, [2, 2]);
            assert_eq!(st.ping_pong_switches, 3);
            assert_eq!(st.overlap_opportunities, 3, "L1, L2, L3 schedule onto alternate slot on dedicated queue");

            // Extract exact event sequence for slot transfers, main_marks, and copy_waits!
            let mut marks_in_order = Vec::new();
            let mut waits_in_order = Vec::new();
            let mut layer_slots = Vec::new();
            let mut active_slot: Option<usize> = None;
            let mut waited_for_active = false;
            for ev in &evs {
                match *ev {
                    MockEvent::CopyBesideStart => panic!("double-buffer async must use copy_waits + copy_independent, not copy_beside"),
                    MockEvent::CopyWaits(mark) => waits_in_order.push(mark),
                    MockEvent::Htod { in_copy, dst_addr, .. } if dst_addr == slot0_lo || dst_addr == slot1_lo => {
                        assert!(in_copy);
                        let s = if dst_addr == slot0_lo { 0 } else { 1 };
                        layer_slots.push(s);
                        active_slot = Some(s);
                        waited_for_active = false;
                    }
                    MockEvent::CopyJoin => {
                        if active_slot.is_some() {
                            waited_for_active = true;
                        }
                    }
                    MockEvent::ComputeWeightRead { weight_addr } => {
                        let in_s0 = weight_addr >= slot0_lo && weight_addr < slot0_hi;
                        let in_s1 = weight_addr >= slot1_lo && weight_addr < slot1_hi;
                        if in_s0 || in_s1 {
                            assert!(waited_for_active, "compute read weight before CopyJoin");
                            let read_slot = if in_s0 { 0 } else { 1 };
                            assert_eq!(Some(read_slot), active_slot, "layer read wrong staging slot");
                        }
                    }
                    MockEvent::MainMark(id) => marks_in_order.push(id),
                    _ => {}
                }
            }
            assert_eq!(layer_slots, vec![0, 1, 0, 1], "ping-pong slot order must alternate 0, 1, 0, 1");
            assert_eq!(marks_in_order.len(), 4, "4 layers -> 4 consumed MainMarks");
            // L2 (slot 0) MUST wait on marks[0] (L0), and L3 (slot 1) MUST wait on marks[1] (L1)!
            assert_eq!(waits_in_order, vec![marks_in_order[0], marks_in_order[1]]);

            // Multi-chunk prefill (6 tokens with chunk=4 -> 2 chunks = 8 transfers inside ONE stream_operation):
            // Chunk 1's L0 (slot 0) must wait on chunk 0's L2 mark (slot 0), and chunk 1's L1 on chunk 0's L3 mark!
            mock.take_events();
            gm.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();
            let pf_evs = mock.take_events();
            let pf_marks: Vec<usize> = pf_evs.iter().filter_map(|e| if let MockEvent::MainMark(id) = *e { Some(id) } else { None }).collect();
            let pf_waits: Vec<usize> = pf_evs.iter().filter_map(|e| if let MockEvent::CopyWaits(id) = *e { Some(id) } else { None }).collect();
            assert_eq!(pf_marks.len(), 8);
            assert_eq!(pf_waits, pf_marks[..6].to_vec(), "every slot reuse across chunks must wait on its own slot's 2-layers-ago mark");

            // Mid-transfer fault injection (BeforeCopyJoin): must drain via CopyJoin + SyncFreed and lock out until reset!
            mock.take_events();
            gm.stream.as_mut().unwrap().fault.set(Some(StreamFault::BeforeCopyJoin(2)));
            let err = gm.step(1).unwrap_err();
            assert!(format!("{err:#}").contains("reset before continuing"), "{err:#}");
            let fault_evs = mock.take_events();
            let fj = fault_evs.iter().rposition(|e| *e == MockEvent::CopyJoin).expect("fault must drain with copy_join");
            let fs = fault_evs.iter().rposition(|e| *e == MockEvent::SyncFreed).expect("fault must drain with sync_freed");
            assert!(fj < fs, "fault drain must run copy_join before sync_freed");
            // Slots must be idle after fault drain and retries locked out with 0 H2D!
            let before = stable_stats(&gm);
            assert!(gm.step(2).is_err());
            assert_eq!(stable_stats(&gm), before);
            gm.reset().unwrap();
            gm.step(2).unwrap();

            // If SyncFreed fails during error drain, health must escalate immediately to ReloadRequired!
            *mock.fail_sync_freed.lock().unwrap() = Some("simulated device lost during drain".into());
            gm.stream.as_mut().unwrap().fault.set(Some(StreamFault::BeforeCopyJoin(1)));
            let fatal = gm.step(3).unwrap_err();
            assert!(format!("{fatal:#}").contains("reload the model"), "{fatal:#}");
            assert!(gm.reset().unwrap_err().to_string().contains("reload the model"));
        }
    }

    #[test]
    fn mock_h2d_counts_graph_disablement_and_fault_recovery() {
        let dir = TempDir::new("mock_flow");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        // Default execution & full-resident (`resident_layers == n_layer`) regression: graphs allowed, no streaming state.
        let mock_def = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let mut gm_def = GpuModel::load(&m, Box::new(MockHandle(mock_def.clone())), 64, 16, 0, 0).unwrap();
        assert!(gm_def.stream_stats().is_none());
        gm_def.step(1).unwrap();
        assert!(mock_def.graph_calls.load(Ordering::Relaxed) >= 1);

        let mock_n = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let mut gm_n = GpuModel::load_with_resident_layers(&m, Box::new(MockHandle(mock_n.clone())), 64, 16, 0, 0, 4, None).unwrap();
        assert!(gm_n.stream_stats().is_none());
        gm_n.step(1).unwrap();
        assert!(mock_n.graph_calls.load(Ordering::Relaxed) >= 1);

        // Streamed (`resident_layers = 1` of 4 layers -> 3 streamed layers) across sync, async-1, and async-2!
        let layer_sum: usize = (1..4).map(|il| stream_layer_layout(&m, il, "cuda").unwrap().1).sum();
        let max_layer: usize = (1..4).map(|il| stream_layer_layout(&m, il, "cuda").unwrap().1).max().unwrap();
        for cfg in [
            WeightStreamConfig::sync(),
            WeightStreamConfig::async_single(),
            WeightStreamConfig::async_double(),
        ] {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(&m, Box::new(MockHandle(mock.clone())), 64, 4, 0, 0, 1, cfg, None).unwrap();
            assert_eq!(gm.graph_allowed(), false);
            let st0 = gm.stream_stats().unwrap();
            assert_eq!((st0.resident_layers, st0.total_layers, st0.htod_bytes, st0.htod_transfers), (1, 4, 0, 0));
            assert_eq!(st0.staging_total_bytes, max_layer * cfg.buffers);

            // Prefill 4 tokens (1 chunk of 4) + 2 decode steps = 3 passes = 9 streamed layer H2D transfers.
            gm.prefill(&[1, 2, 3, 4]).unwrap();
            let st_pf = gm.stream_stats().unwrap();
            assert_eq!(st_pf.htod_bytes, layer_sum as u64);
            assert_eq!(st_pf.htod_transfers, 3);
            gm.save_state().unwrap();
            gm.step(5).unwrap();
            gm.step_greedy(6).unwrap();
            assert_eq!(mock.graph_calls.load(Ordering::Relaxed), 0, "graphs must stay off during streaming");
            let st_dec = gm.stream_stats().unwrap();
            assert_eq!(st_dec.htod_transfers, 9);
            assert_eq!(st_dec.htod_bytes, 3 * layer_sum as u64);
            gm.restore_state().unwrap();

            // Fault injection mid-forward -> sequence locked to ResetRequired without any extra H2D on retry.
            let mut faults = vec![
                StreamFault::AfterUpload(2),
                StreamFault::AfterRecurrent(2),
                StreamFault::BetweenLayers(2),
                StreamFault::ReadLogits,
                StreamFault::FinalSync,
            ];
            if cfg.mode == WeightStreamMode::Async {
                faults.insert(0, StreamFault::BeforeCopyJoin(2));
            }
            for fault in faults {
                gm.stream.as_mut().unwrap().fault.set(Some(fault));
                let err = gm.step(1).unwrap_err();
                assert!(format!("{err:#}").contains("reset before continuing"), "{err:#}");
                let before = stable_stats(&gm);
                let err2 = gm.step(2).unwrap_err();
                assert!(format!("{err2:#}").contains("reset the sequence"), "{err2:#}");
                assert!(gm.restore_state().is_err());
                assert_eq!(stable_stats(&gm), before, "rejected operations must issue zero H2D transfers");
                gm.reset().unwrap();
                assert!(gm.restore_state().unwrap_err().to_string().contains("no valid dense stream checkpoint"));
            }

            // Unrecoverable failure on reset transitions to ReloadRequired and blocks subsequent reset.
            gm.stream.as_mut().unwrap().fault.set(Some(StreamFault::ResetSync));
            let err = gm.reset().unwrap_err();
            assert!(format!("{err:#}").contains("reload the model"), "{err:#}");
            assert!(gm.reset().unwrap_err().to_string().contains("reload the model"));
            assert!(gm.step(1).unwrap_err().to_string().contains("reload the model"));
        }
    }

    fn is_hip_device_unavailable(err: &anyhow::Error) -> bool {
        if err.chain().any(|c| c.to_string() == "HIP init") {
            return true;
        }
        let msg = format!("{err:#}").to_ascii_lowercase();
        let no_device = msg.contains("no rocm-capable device")
            || msg.contains("no hip-capable device")
            || msg.contains("no hip device")
            || msg.contains("hiperrornodevice")
            || msg.contains("0 device(s) present");
        no_device
            && (msg.contains("hipinit:")
                || msg.contains("hipgetdevicecount:")
                || msg.contains("hip device 0:"))
    }

    fn open_live_gpu(kind: &str) -> Option<Box<dyn Backend>> {
        static VK_LOCK: Mutex<()> = Mutex::new(());
        match kind {
            "vulkan" => {
                let _g = VK_LOCK.lock().unwrap_or_else(|e| e.into_inner());
                match crate::backend::open(Some("vulkan"), 0) {
                    Ok(bk) => Some(bk),
                    Err(e) if e.chain().any(|c| c.to_string() == "Vulkan init") => {
                        eprintln!("SKIP: vulkan: {e:#}");
                        None
                    }
                    Err(e) => panic!("vulkan init failed unexpectedly: {e:#}"),
                }
            }
            "cuda" => match crate::backend::open(Some("cuda"), 0) {
                Ok(bk) => Some(bk),
                Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
                    eprintln!("SKIP: cuda: {e:#}");
                    None
                }
                Err(e) => panic!("cuda init failed unexpectedly: {e:#}"),
            },
            "hip" => match crate::backend::open(Some("hip"), 0) {
                Ok(bk) => Some(bk),
                Err(e) if is_hip_device_unavailable(&e) => {
                    eprintln!("SKIP: hip: {e:#}");
                    None
                }
                Err(e) => panic!("hip init failed unexpectedly: {e:#}"),
            },
            _ => None,
        }
    }

    #[test]
    fn hip_unavailable_detection_skips_only_missing_devices() {
        for skip_err in [
            anyhow::anyhow!("no HIP runtime").context("HIP init"),
            anyhow::anyhow!("no hiprtc").context("HIP init").context("hiprtc is required to compile the kernels"),
            anyhow::anyhow!("hipInit: no ROCm-capable device is detected (check that `rocminfo` lists the card and that this user can open /dev/kfd)"),
            anyhow::anyhow!("hipGetDeviceCount: hipErrorNoDevice"),
            anyhow::anyhow!("HIP device 0: 0 device(s) present"),
        ] {
            assert!(is_hip_device_unavailable(&skip_err), "expected skip for {skip_err:#}");
        }

        for real_err in [
            anyhow::anyhow!("hipInit: invalid argument"),
            anyhow::anyhow!("hipInit: insufficient driver version"),
            anyhow::anyhow!("hipSetDevice: invalid device ordinal"),
            anyhow::anyhow!("H100 HIP backend needs wave32; gfx900 reports warp size 64"),
            anyhow::anyhow!("hiprtcCompileProgram: kernel syntax error"),
            anyhow::anyhow!("hipModuleLoadData: invalid image"),
        ] {
            assert!(!is_hip_device_unavailable(&real_err), "unexpected skip for {real_err:#}");
        }
    }

    fn live_gpu_backends() -> Vec<&'static str> {
        let wanted: Option<Vec<String>> = std::env::var("STRATA_TEST_BACKENDS").ok().and_then(|v| {
            let names: Vec<String> = v
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_ascii_lowercase)
                .collect();
            (!names.is_empty()).then_some(names)
        });
        ["vulkan", "cuda", "hip"]
            .into_iter()
            .filter(|&name| wanted.as_ref().is_none_or(|list| list.iter().any(|w| w == name)))
            .filter(|&name| open_live_gpu(name).is_some())
            .collect()
    }

    #[test]
    fn moe_partial_cache_streaming_gated_by_backend() {
        let dir = TempDir::new("moe_partial_stream_gate");
        let path = dir.path().join("moe.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts { moe: true, ..Default::default() });
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        assert!(m.cfg.is_moe());

        // Build a full cache and a partial cache on the same tiny MoE model.
        let full_probe = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let full_gm = GpuModel::load_with_stream_config(
            &m,
            Box::new(MockHandle(full_probe.clone())),
            64,
            4,
            0,
            0,
            2,
            WeightStreamConfig::async_double(),
            None,
        )
        .unwrap();
        let full_cache = full_gm.cache.as_ref().unwrap();
        assert!(full_cache.fully_resident());
        assert!(full_gm.dense_pf.is_none(), "dense_pf must be disabled during layer streaming");
        let partial_budget = full_cache.slot_bytes_total() / 2;

        // Vulkan allows a fully resident expert cache, but must reject a partial cache under MoE streaming.
        let vk_mock = MockGpu::new("vulkan", 512 << 20, 1024 << 20);
        let vk_handle = MockHandle(vk_mock.clone());
        assert!(!vk_handle.moe_stream_partial_cache_supported());
        let budget = compute_budget(&m, &vk_handle, 64, 4, 2, 512, WeightStreamConfig::async_double()).unwrap();
        assert_eq!(budget.required_experts, full_cache.slot_bytes_total());
        let base = DenseStreamBudget { required_experts: 0, ..budget };
        assert_eq!(budget.required_vram().unwrap(), base.required_vram().unwrap() + full_cache.slot_bytes_total());
        let state = DenseStreamBudget { recurrent: 23, runtime_reserve: 10, ..budget };
        assert_eq!(state.post_load_reserve(false).unwrap(), 512 + 23 + 10);
        assert_eq!(state.post_load_reserve(true).unwrap(), 512 + 10);
        assert_eq!(state.pending_bytes(false, false).unwrap(), 33);
        assert_eq!(state.pending_bytes(false, true).unwrap(), 23);
        assert_eq!(state.pending_bytes(true, true).unwrap(), 0);
        let resident = compute_budget(&m, &vk_handle, 64, 4, m.cfg.n_layer, 512, WeightStreamConfig::sync()).unwrap();
        assert_eq!(resident.required_experts, 0);
        GpuModel::check_moe_stream_cache(&vk_handle, Some(full_cache)).unwrap();
        let vk_partial = crate::expert_cache::ExpertCache::new(&m, &vk_handle, partial_budget, 0, 0..m.cfg.n_layer).unwrap();
        assert!(!vk_partial.fully_resident() && !vk_partial.mapped());
        let vk_err = GpuModel::check_moe_stream_cache(&vk_handle, Some(&vk_partial)).unwrap_err();
        assert!(
            vk_err.to_string().contains("MoE layer streaming on vulkan currently requires every expert"),
            "unexpected Vulkan error: {vk_err:#}"
        );

        // CUDA and HIP allow partial expert caches under MoE layer streaming.
        for backend in ["cuda", "hip"] {
            let mock = MockGpu::new(backend, 512 << 20, 1024 << 20);
            let handle = MockHandle(mock.clone());
            assert!(handle.moe_stream_partial_cache_supported());
            let budget = compute_budget(&m, &handle, 64, 4, 2, 512, WeightStreamConfig::async_double()).unwrap();
            assert_eq!(budget.required_experts, 0);
            let partial = crate::expert_cache::ExpertCache::new(&m, &handle, partial_budget, 0, 0..m.cfg.n_layer).unwrap();
            assert!(!partial.fully_resident(), "{backend}: expected partial expert cache");
            assert!(!partial.mapped(), "{backend}: expected non-mapped expert cache");
            GpuModel::check_moe_stream_cache(&handle, Some(&partial)).unwrap();
        }
    }

    #[test]
    fn gpu_parity_qwen35moe_shared_expert() {
        let Some(bk) = open_live_gpu("vulkan") else { return };
        let dir = TempDir::new("gpu_qwen35moe");
        let path = dir.path().join("moe.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts { moe: true, ..Default::default() });
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        assert!(m.cfg.is_moe() && m.cfg.n_ff_shexp > 0);
        let mut resident = GpuModel::load(&m, bk, 64, 4, 0, 0).unwrap();
        assert!(resident.cache.as_ref().unwrap().fully_resident());
        resident.short = 2;
        let prompt = [1u32, 3, 5, 2, 4, 6];
        let pf = resident.prefill(&prompt).unwrap();
        let step = resident.step(7).unwrap();
        for cfg in [WeightStreamConfig::sync(), WeightStreamConfig::async_double(), WeightStreamConfig::async_double_prefetch()] {
            let bk = open_live_gpu("vulkan").unwrap();
            let mut streamed = GpuModel::load_with_stream_config(&m, bk, 64, 4, 0, 0, 2, cfg, None).unwrap();
            streamed.short = 2;
            let actual_pf = streamed.prefill(&prompt).unwrap();
            let actual_step = streamed.step(7).unwrap();
            compare_logits("qwen35moe shared expert prefill", &actual_pf, &pf, 1e-5, 1e-4);
            compare_logits("qwen35moe shared expert decode", &actual_step, &step, 1e-5, 1e-4);
            assert!(streamed.stream_stats().unwrap().htod_transfers > 0);
        }
    }

    #[test]
    fn gpu_parity_qwen3_with_f16_and_cpu_reference() {
        let backends = live_gpu_backends();
        if backends.is_empty() {
            eprintln!("SKIP (no usable GPU backend): gpu_parity_qwen3_with_f16_and_cpu_reference");
            return;
        }
        let dir = TempDir::new("gpu_qwen3");
        let path = dir.path().join("q3.gguf");
        write_multilayer_qwen3(&path, 4, true);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        let prompt = [1u32, 3, 5, 2, 4, 6];
        let mut cpu_st = State::new(&m.cfg);
        let cpu_pf = m.prefill(&mut cpu_st, &prompt, &mut |_| {});
        let cpu_d1 = m.step(&mut cpu_st, 2);
        let cpu_d2 = m.step(&mut cpu_st, 7);

        let stream_modes = [
            ("sync-1", WeightStreamConfig::sync()),
            ("async-1", WeightStreamConfig::async_single()),
            ("async-2-p0", WeightStreamConfig::async_double()),
            ("async-2-p1", WeightStreamConfig::async_double_prefetch()),
        ];
        for bk_name in backends {
            let bk_res = open_live_gpu(bk_name).unwrap();
            let dev_name = bk_res.device();
            let cap = bk_res.async_copy_capability();
            eprintln!("EXECUTED on {bk_name} device {dev_name:?} (async capability: {})", cap.as_str());

            let mut gm_res = GpuModel::load(&m, bk_res, 64, 4, 0, 0).unwrap();
            gm_res.short = 2;
            let gpu_res_pf = gm_res.prefill(&prompt).unwrap();
            let gpu_res_d1 = gm_res.step(2).unwrap();
            let gpu_res_d2 = gm_res.step(7).unwrap();
            compare_logits(&format!("qwen3 CPU vs {bk_name} resident prefill"), &gpu_res_pf, &cpu_pf, 5e-3, 2e-2);
            compare_logits(&format!("qwen3 CPU vs {bk_name} resident d1"), &gpu_res_d1, &cpu_d1, 5e-3, 2e-2);
            compare_logits(&format!("qwen3 CPU vs {bk_name} resident d2"), &gpu_res_d2, &cpu_d2, 5e-3, 2e-2);

            for (label, cfg) in stream_modes {
                for res in [0usize, 2, 4] {
                    let bk = open_live_gpu(bk_name).unwrap();
                    let mut gm = GpuModel::load_with_stream_config(&m, bk, 64, 4, 0, 0, res, cfg, None).unwrap();
                    gm.short = 2;
                    let pf = gm.prefill(&prompt).unwrap();
                    gm.save_state().unwrap();
                    let d1 = gm.step(2).unwrap();
                    let d2 = gm.step(7).unwrap();
                    let (r_pf, a_pf) = compare_logits(&format!("qwen3 {bk_name} resident vs {label}({res}) pf"), &pf, &gpu_res_pf, 1e-5, 1e-4);
                    let (r_d1, a_d1) = compare_logits(&format!("qwen3 {bk_name} resident vs {label}({res}) d1"), &d1, &gpu_res_d1, 1e-5, 1e-4);
                    let (r_d2, a_d2) = compare_logits(&format!("qwen3 {bk_name} resident vs {label}({res}) d2"), &d2, &gpu_res_d2, 1e-5, 1e-4);
                    compare_logits(&format!("qwen3 {bk_name} CPU vs {label}({res}) d2"), &d2, &cpu_d2, 5e-3, 2e-2);
                    gm.restore_state().unwrap();
                    let d1_again = gm.step(2).unwrap();
                    compare_logits(&format!("qwen3 {bk_name} {label}({res}) restore_state"), &d1_again, &d1, 1e-6, 1e-6);

                    if res == 4 {
                        assert!(gm.stream_stats().is_none());
                    } else {
                        let st = gm.stream_stats().unwrap();
                        let expected_prefetch = if cfg.mode == WeightStreamMode::Async && cfg.prefetch > 0 && st.copy_queue_overlap && (st.buffers >= 2 || res > 0) {
                            cfg.prefetch
                        } else {
                            0
                        };
                        assert_eq!((st.resident_layers, st.total_layers, st.mode, st.buffers, st.prefetch), (res, 4, cfg.mode, cfg.buffers, expected_prefetch));
                        assert!(st.staging_total_bytes > 0 && st.htod_bytes > 0);
                        // 2 chunks (4 + 2) + 2 steps + 1 restore step = 5 passes
                        let expected_xfers = 5 * (4 - res) as u64;
                        assert_eq!(st.htod_transfers, expected_xfers);
                        if cfg.mode == WeightStreamMode::Sync {
                            assert_eq!(st.per_layer_host_syncs, 2 * expected_xfers - 4);
                            assert_eq!(st.slot_transfers, [expected_xfers, 0]);
                        } else {
                            assert_eq!(st.per_layer_host_syncs, 0);
                            assert_eq!(st.ready_waits, if st.copy_queue_overlap { expected_xfers } else { 0 });
                            if cfg.buffers == 2 {
                                assert_eq!(st.slot_transfers[0] + st.slot_transfers[1], expected_xfers);
                                assert_eq!(st.slot_transfers[0], st.slot_transfers[1], "even/odd slots balanced for 2 or 4 streamed layers");
                            } else {
                                assert_eq!(st.slot_transfers, [expected_xfers, 0]);
                            }
                        }
                        eprintln!(
                            "qwen3 {bk_name} [{label}] res={res}/4: pf=({r_pf:.2e},{a_pf:.2e}) d1=({r_d1:.2e},{a_d1:.2e}) d2=({r_d2:.2e},{a_d2:.2e}) xfers={} slots={:?} host_syncs={} ready_waits={} consumed_waits={} op_wall={:.2}ms",
                            st.htod_transfers, st.slot_transfers, st.per_layer_host_syncs, st.ready_waits, st.consumed_waits, st.op_wall_ns as f64 / 1e6
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn gpu_parity_qwen35_hybrid_q2_and_reset_recovery() {
        let backends = live_gpu_backends();
        if backends.is_empty() {
            eprintln!("SKIP (no usable GPU backend): gpu_parity_qwen35_hybrid_q2_and_reset_recovery");
            return;
        }
        let dir = TempDir::new("gpu_qwen35");
        let path = dir.path().join("q35_q2.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        let prompt = [2u32, 5, 1, 9, 4, 7];
        let mut cpu_st = State::new(&m.cfg);
        let cpu_pf = m.prefill(&mut cpu_st, &prompt, &mut |_| {});
        let cpu_d1 = m.step(&mut cpu_st, 3);
        let cpu_d2 = m.step(&mut cpu_st, 8);
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();

        for bk_name in backends {
            let bk_res = open_live_gpu(bk_name).unwrap();
            let dev_name = bk_res.device();
            let cap = bk_res.async_copy_capability();
            eprintln!("EXECUTED on {bk_name} device {dev_name:?} (async capability: {})", cap.as_str());

            let mut gm_res = GpuModel::load(&m, bk_res, 64, 4, 0, 0).unwrap();
            gm_res.short = 2;
            let gpu_res_pf = gm_res.prefill(&prompt).unwrap();
            let gpu_res_d1 = gm_res.step(3).unwrap();
            let gpu_res_d2 = gm_res.step(8).unwrap();
            let m_pf = compare_logits(&format!("qwen35 CPU vs {bk_name} resident pf"), &gpu_res_pf, &cpu_pf, 5e-2, 1.0);
            let m_d1 = compare_logits(&format!("qwen35 CPU vs {bk_name} resident d1"), &gpu_res_d1, &cpu_d1, 5e-2, 1.0);
            let m_d2 = compare_logits(&format!("qwen35 CPU vs {bk_name} resident d2"), &gpu_res_d2, &cpu_d2, 5e-2, 1.0);
            eprintln!(
                "qwen35 CPU vs {bk_name} resident parity: pf=({:.3e}, {:.3e}, top {}/{}), d1=({:.3e}, {:.3e}, top {}/{}), d2=({:.3e}, {:.3e}, top {}/{})",
                m_pf.0, m_pf.1, argmax(&gpu_res_pf), argmax(&cpu_pf),
                m_d1.0, m_d1.1, argmax(&gpu_res_d1), argmax(&cpu_d1),
                m_d2.0, m_d2.1, argmax(&gpu_res_d2), argmax(&cpu_d2),
            );

            for (label, cfg) in [
                ("sync-1", WeightStreamConfig::sync()),
                ("async-1", WeightStreamConfig::async_single()),
                ("async-2", WeightStreamConfig::async_double()),
            ] {
                for res in [0usize, 2] {
                    let bk = open_live_gpu(bk_name).unwrap();
                    let mut gm = GpuModel::load_with_stream_config(&m, bk, 64, 4, 0, 0, res, cfg, None).unwrap();
                    gm.short = 2;
                    let pf = gm.prefill(&prompt).unwrap();
                    gm.save_state().unwrap();
                    let d1 = gm.step(3).unwrap();
                    let d2 = gm.step(8).unwrap();
                    let (r_pf, a_pf) = compare_logits(&format!("qwen35 {bk_name} resident vs {label}({res}) pf"), &pf, &gpu_res_pf, 1e-4, 1e-4);
                    let (r_d1, a_d1) = compare_logits(&format!("qwen35 {bk_name} resident vs {label}({res}) d1"), &d1, &gpu_res_d1, 1e-4, 1e-4);
                    let (r_d2, a_d2) = compare_logits(&format!("qwen35 {bk_name} resident vs {label}({res}) d2"), &d2, &gpu_res_d2, 1e-4, 1e-4);
                    assert_eq!(argmax(&pf), argmax(&gpu_res_pf));
                    assert_eq!(argmax(&d1), argmax(&gpu_res_d1));
                    assert_eq!(argmax(&d2), argmax(&gpu_res_d2));

                    let st = gm.stream_stats().unwrap();
                    if cfg.mode == WeightStreamMode::Async {
                        assert_eq!(st.per_layer_host_syncs, 0);
                    }
                    eprintln!(
                        "qwen35 {bk_name} [{label}] res={res}/4: pf=({r_pf:.2e},{a_pf:.2e}) d1=({r_d1:.2e},{a_d1:.2e}) d2=({r_d2:.2e},{a_d2:.2e}) xfers={} slots={:?} host_syncs={} op_wall={:.2}ms",
                        st.htod_transfers, st.slot_transfers, st.per_layer_host_syncs, st.op_wall_ns as f64 / 1e6
                    );

                    // Inject mid-forward failure (including BeforeCopyJoin for async), confirm lockout, reset, and parity.
                    let fault = if cfg.mode == WeightStreamMode::Async {
                        StreamFault::BeforeCopyJoin(2)
                    } else {
                        StreamFault::BetweenLayers(2)
                    };
                    gm.stream.as_mut().unwrap().fault.set(Some(fault));
                    assert!(gm.step(1).is_err());
                    assert!(gm.step(1).is_err());
                    gm.reset().unwrap();
                    let pf_rec = gm.prefill(&prompt).unwrap();
                    let d1_rec = gm.step(3).unwrap();
                    compare_logits(&format!("qwen35 {bk_name} {label}({res}) post-reset pf"), &pf_rec, &pf, 1e-5, 1e-5);
                    compare_logits(&format!("qwen35 {bk_name} {label}({res}) post-reset d1"), &d1_rec, &d1, 1e-5, 1e-5);
                }
            }
        }
    }

    #[test]
    fn gpu_large_layer_staging_ring_parity() {
        let backends = live_gpu_backends();
        if backends.is_empty() {
            eprintln!("SKIP (no usable GPU backend): gpu_large_layer_staging_ring_parity");
            return;
        }
        let dir = TempDir::new("gpu_qwen3_large");
        let path = dir.path().join("q3_large.gguf");
        // embed=128, ff=256 F32 -> each layer > 64 KiB (~656 KiB), exercising Vulkan's staging ring + vkCmdCopyBuffer and large H2D on CUDA/HIP.
        write_multilayer_qwen3_sized(&path, 4, 128, 256, true);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let prompt = [1u32, 2, 3, 4, 5, 6];

        for bk_name in backends {
            let (_, layer_bytes) = stream_layer_layout(&m, 0, bk_name).unwrap();
            assert!(layer_bytes > 65536, "fixture layer ({layer_bytes} B) must exceed 64 KiB inline update limit");

            let bk_res = open_live_gpu(bk_name).unwrap();
            let mut gm_res = GpuModel::load(&m, bk_res, 64, 4, 0, 0).unwrap();
            gm_res.short = 2;
            let res_pf = gm_res.prefill(&prompt).unwrap();
            let res_d1 = gm_res.step(2).unwrap();

            for (label, cfg) in [
                ("sync-1", WeightStreamConfig::sync()),
                ("async-1", WeightStreamConfig::async_single()),
                ("async-2", WeightStreamConfig::async_double()),
            ] {
                let bk = open_live_gpu(bk_name).unwrap();
                let mut gm = GpuModel::load_with_stream_config(&m, bk, 64, 4, 0, 0, 0, cfg, None).unwrap();
                gm.short = 2;
                let pf = gm.prefill(&prompt).unwrap();
                let d1 = gm.step(2).unwrap();
                compare_logits(&format!("qwen3-large {bk_name} resident vs {label} pf"), &pf, &res_pf, 1e-5, 1e-4);
                compare_logits(&format!("qwen3-large {bk_name} resident vs {label} d1"), &d1, &res_d1, 1e-5, 1e-4);
                let st = gm.stream_stats().unwrap();
                assert_eq!(st.htod_transfers, 12); // 2 prefill chunks + 1 decode step = 3 * 4 layers
                assert_eq!(st.htod_bytes, 12 * layer_bytes as u64);
                if cfg.mode == WeightStreamMode::Async {
                    assert_eq!(st.per_layer_host_syncs, 0);
                }
                eprintln!(
                    "qwen3-large ({layer_bytes} B/layer) {bk_name} [{label}]: xfers={} slots={:?} host_syncs={} submit={:.2}ms sync_wait={:.2}ms op_wall={:.2}ms",
                    st.htod_transfers, st.slot_transfers, st.per_layer_host_syncs,
                    st.transfer_submit_ns as f64 / 1e6, st.sync_wait_ns as f64 / 1e6, st.op_wall_ns as f64 / 1e6
                );
            }
        }
    }

    #[test]
    fn qwen3next_fused_weights_stream_layout_and_budget() {
        let dir = TempDir::new("qwen3next_fused");
        let path = dir.path().join("q3next_fused.gguf");
        let embed = 64usize;
        let ff_exp = 64usize;
        let vocab = 16usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 64usize;
        let ssm_nv = 2usize;
        let ssm_nk = 1usize;
        let ssm_dk = 64usize;
        let inner = ssm_nv * 64;
        let channels = inner + 2 * ssm_nk * ssm_dk;
        let q = nh * hd;
        let kv = nkv * hd;
        let n_expert = 4usize;

        fn push_s(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
            push_s(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_s(b, v);
        }
        fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
            push_s(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
            push_s(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut offset = 0usize;
        let mut n_tensors = 0u64;
        let mut push_t = |name: String, dims: &[u64]| {
            push_s(&mut hdr, &name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
            hdr.extend_from_slice(&(offset as u64).to_le_bytes());
            let elems: usize = dims.iter().product::<u64>() as usize;
            let nbytes = elems * 4;
            body.resize(body.len() + nbytes, 0);
            offset += nbytes;
            let pad = offset.next_multiple_of(32) - offset;
            body.resize(body.len() + pad, 0);
            offset += pad;
            n_tensors += 1;
        };

        push_t("token_embd.weight".into(), &[embed as u64, vocab as u64]);
        push_t("output_norm.weight".into(), &[embed as u64]);
        push_t("output.weight".into(), &[embed as u64, vocab as u64]);

        // Layer 0 (Delta with fused attn_qkv_gate + ssm_beta_alpha), Layer 1 (Attn)
        for il in 0..2 {
            push_t(format!("blk.{il}.attn_norm.weight"), &[embed as u64]);
            push_t(format!("blk.{il}.post_attention_norm.weight"), &[embed as u64]);
            if il == 0 {
                push_t(format!("blk.{il}.attn_qkv_gate.weight"), &[embed as u64, (channels + inner) as u64]);
                push_t(format!("blk.{il}.ssm_beta_alpha.weight"), &[embed as u64, (2 * ssm_nv) as u64]);
                push_t(format!("blk.{il}.ssm_dt.bias"), &[ssm_nv as u64]);
                push_t(format!("blk.{il}.ssm_a"), &[ssm_nv as u64]);
                push_t(format!("blk.{il}.ssm_conv1d.weight"), &[4, channels as u64]);
                push_t(format!("blk.{il}.ssm_norm.weight"), &[64]);
                push_t(format!("blk.{il}.ssm_out.weight"), &[inner as u64, embed as u64]);
            } else {
                push_t(format!("blk.{il}.attn_q.weight"), &[embed as u64, (2 * q) as u64]);
                push_t(format!("blk.{il}.attn_k.weight"), &[embed as u64, kv as u64]);
                push_t(format!("blk.{il}.attn_v.weight"), &[embed as u64, kv as u64]);
                push_t(format!("blk.{il}.attn_q_norm.weight"), &[hd as u64]);
                push_t(format!("blk.{il}.attn_k_norm.weight"), &[hd as u64]);
                push_t(format!("blk.{il}.attn_output.weight"), &[q as u64, embed as u64]);
            }
            push_t(format!("blk.{il}.ffn_gate_inp.weight"), &[embed as u64, n_expert as u64]);
            push_t(format!("blk.{il}.ffn_gate_exps.weight"), &[embed as u64, ff_exp as u64, n_expert as u64]);
            push_t(format!("blk.{il}.ffn_up_exps.weight"), &[embed as u64, ff_exp as u64, n_expert as u64]);
            push_t(format!("blk.{il}.ffn_down_exps.weight"), &[ff_exp as u64, embed as u64, n_expert as u64]);
        }

        let mut kv_buf = Vec::new();
        let mut n_kv = 0u64;
        macro_rules! mkv { ($f:ident, $k:expr, $v:expr) => { $f(&mut kv_buf, $k, $v); n_kv += 1; }; }
        mkv!(kv_str, "general.architecture", "qwen3next");
        mkv!(kv_u32, "qwen3next.block_count", 2);
        mkv!(kv_u32, "qwen3next.embedding_length", embed as u32);
        mkv!(kv_u32, "qwen3next.feed_forward_length", ff_exp as u32);
        mkv!(kv_u32, "qwen3next.expert_feed_forward_length", ff_exp as u32);
        mkv!(kv_u32, "qwen3next.expert_count", n_expert as u32);
        mkv!(kv_u32, "qwen3next.expert_used_count", 2);
        mkv!(kv_u32, "qwen3next.attention.head_count", nh as u32);
        mkv!(kv_u32, "qwen3next.attention.head_count_kv", nkv as u32);
        mkv!(kv_u32, "qwen3next.attention.key_length", hd as u32);
        mkv!(kv_f32, "qwen3next.attention.layer_norm_rms_epsilon", 1e-6);
        mkv!(kv_u32, "qwen3next.full_attention_interval", 2);
        mkv!(kv_u32, "qwen3next.ssm.conv_kernel", 4);
        mkv!(kv_u32, "qwen3next.ssm.state_size", ssm_dk as u32);
        mkv!(kv_u32, "qwen3next.ssm.group_count", ssm_nk as u32);
        mkv!(kv_u32, "qwen3next.ssm.time_step_rank", ssm_nv as u32);
        mkv!(kv_u32, "qwen3next.ssm.inner_size", inner as u32);

        let mut gg = Vec::new();
        gg.extend_from_slice(b"GGUF");
        gg.extend_from_slice(&3u32.to_le_bytes());
        gg.extend_from_slice(&n_tensors.to_le_bytes());
        gg.extend_from_slice(&n_kv.to_le_bytes());
        gg.extend_from_slice(&kv_buf);
        gg.extend_from_slice(&hdr);
        let pad = gg.len().next_multiple_of(32) - gg.len();
        gg.resize(gg.len() + pad, 0);
        gg.extend_from_slice(&body);
        std::fs::write(&path, &gg).unwrap();

        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        validate_streaming_config(&m, 0..2, 1, 0, false, 0).unwrap();
        let layout = plan_dense_stream_layers(&m, 0, "cuda").unwrap();
        assert_eq!(layout.layer_ranges.len(), 2);
        assert!(layout.specs.iter().any(|s| s.il == 0 && s.name == "attn_qkv.weight"));
        assert!(layout.specs.iter().any(|s| s.il == 0 && s.name == "attn_gate.weight"));
        assert!(layout.specs.iter().any(|s| s.il == 0 && s.name == "ssm_beta.weight"));
        assert!(layout.specs.iter().any(|s| s.il == 0 && s.name == "ssm_alpha.weight"));

        let mock = MockHandle(MockGpu::new("cuda", 512 << 20, 512 << 20));
        let budget = compute_budget_for_layout(&m, &mock, 64, 16, 0, WeightStreamConfig::async_double(), &layout).unwrap();
        assert!(budget.required_vram().unwrap() > 0);
        let _gm = GpuModel::load_with_stream_config(
            &m,
            Box::new(mock),
            64,
            16,
            0,
            0,
            0,
            WeightStreamConfig::async_double(),
            None,
        )
        .unwrap();
    }

    #[test]
    fn qwen4exp_hc_ple_qsa_stream_layout_budget_and_load() {
        let dir = TempDir::new("qwen4exp_stream");
        let path = dir.path().join("q4exp.gguf");
        let embed = 64usize;
        let hc_n = 2usize;
        let hc_rank = 16usize;
        let d = hc_n * embed;
        let ff_exp = 64usize;
        let ff_shexp = 64usize;
        let vocab = 16usize;
        let nh = 2usize;
        let nkv = 1usize;
        let hd = 64usize;
        let ssm_nv = 2usize;
        let ssm_nk = 1usize;
        let ssm_dk = 64usize;
        let inner = ssm_nv * 64;
        let channels = inner + 2 * ssm_nk * ssm_dk;
        let q = nh * hd;
        let kv = nkv * hd;
        let n_expert = 4usize;

        fn push_s(b: &mut Vec<u8>, s: &str) {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        }
        fn kv_str(b: &mut Vec<u8>, k: &str, v: &str) {
            push_s(b, k);
            b.extend_from_slice(&8u32.to_le_bytes());
            push_s(b, v);
        }
        fn kv_u32(b: &mut Vec<u8>, k: &str, v: u32) {
            push_s(b, k);
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }
        fn kv_f32(b: &mut Vec<u8>, k: &str, v: f32) {
            push_s(b, k);
            b.extend_from_slice(&6u32.to_le_bytes());
            b.extend_from_slice(&v.to_le_bytes());
        }

        let mut hdr = Vec::new();
        let mut body = Vec::new();
        let mut offset = 0usize;
        let mut n_tensors = 0u64;
        let mut push_t = |name: String, dims: &[u64]| {
            push_s(&mut hdr, &name);
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&0u32.to_le_bytes()); // F32
            hdr.extend_from_slice(&(offset as u64).to_le_bytes());
            let elems: usize = dims.iter().product::<u64>() as usize;
            let nbytes = elems * 4;
            body.resize(body.len() + nbytes, 0);
            if name.ends_with("ple_conv1d.weight") {
                body[offset..offset + 4].copy_from_slice(&3.0f32.to_le_bytes());
            } else if name.ends_with("ple_conv1d.scale") {
                body[offset..offset + 4].copy_from_slice(&0.5f32.to_le_bytes());
            }
            offset += nbytes;
            let pad = offset.next_multiple_of(32) - offset;
            body.resize(body.len() + pad, 0);
            offset += pad;
            n_tensors += 1;
        };

        push_t("token_embd.weight".into(), &[embed as u64, vocab as u64]);
        push_t("per_layer_token_embd.weight".into(), &[(embed / 2) as u64, 16]);
        // Qwen4 uses output_hc_* instead of output_norm.weight.
        push_t("output_hc_norm.weight".into(), &[embed as u64]);
        push_t("output_hc_down.weight".into(), &[d as u64, hc_rank as u64]);
        push_t("output_hc_up.weight".into(), &[hc_rank as u64, d as u64]);
        push_t("output.weight".into(), &[embed as u64, vocab as u64]);

        for il in 0..2 {
            push_t(format!("blk.{il}.hc_attn_norm.weight"), &[embed as u64]);
            push_t(format!("blk.{il}.hc_attn_down_inject.weight"), &[d as u64, (hc_rank + hc_n) as u64]);
            push_t(format!("blk.{il}.hc_attn_up.weight"), &[hc_rank as u64, d as u64]);
            push_t(format!("blk.{il}.hc_ffn_norm.weight"), &[embed as u64]);
            push_t(format!("blk.{il}.hc_ffn_down_inject.weight"), &[d as u64, (hc_rank + hc_n) as u64]);
            push_t(format!("blk.{il}.hc_ffn_up.weight"), &[hc_rank as u64, d as u64]);
            // PLE weights
            push_t(format!("blk.{il}.ple_key.weight"), &[embed as u64, d as u64]);
            push_t(format!("blk.{il}.ple_value.weight"), &[embed as u64, embed as u64]);
            push_t(format!("blk.{il}.ple_norm_key.weight"), &[embed as u64]);
            push_t(format!("blk.{il}.ple_norm_query.weight"), &[embed as u64]);
            push_t(format!("blk.{il}.ple_norm_conv.weight"), &[embed as u64]);
            push_t(format!("blk.{il}.ple_conv1d.scale"), &[1]);
            push_t(format!("blk.{il}.ple_conv1d.weight"), &[4, d as u64]);
            if il == 0 {
                push_t(format!("blk.{il}.attn_qkv_gate.weight"), &[embed as u64, (channels + inner) as u64]);
                push_t(format!("blk.{il}.ssm_beta_alpha.weight"), &[embed as u64, (2 * ssm_nv) as u64]);
                push_t(format!("blk.{il}.ssm_dt.bias"), &[ssm_nv as u64]);
                push_t(format!("blk.{il}.ssm_a"), &[ssm_nv as u64]);
                push_t(format!("blk.{il}.ssm_conv1d.weight"), &[4, channels as u64]);
                push_t(format!("blk.{il}.ssm_norm.weight"), &[64]);
                push_t(format!("blk.{il}.ssm_out.weight"), &[inner as u64, embed as u64]);
            } else {
                push_t(format!("blk.{il}.attn_q.weight"), &[embed as u64, (2 * q) as u64]);
                push_t(format!("blk.{il}.attn_k.weight"), &[embed as u64, kv as u64]);
                push_t(format!("blk.{il}.attn_v.weight"), &[embed as u64, kv as u64]);
                push_t(format!("blk.{il}.attn_q_norm.weight"), &[hd as u64]);
                push_t(format!("blk.{il}.attn_k_norm.weight"), &[hd as u64]);
                push_t(format!("blk.{il}.attn_output.weight"), &[q as u64, embed as u64]);
                // QSA indexer weights on attention layer
                push_t(format!("blk.{il}.indexer.k_proj.weight"), &[embed as u64, crate::gpu_model::QSA_D as u64]);
                push_t(format!("blk.{il}.indexer.q_proj.weight"), &[embed as u64, (crate::gpu_model::QSA_H * crate::gpu_model::QSA_D) as u64]);
                push_t(format!("blk.{il}.indexer.k_norm.weight"), &[crate::gpu_model::QSA_D as u64]);
                push_t(format!("blk.{il}.indexer.q_norm.weight"), &[crate::gpu_model::QSA_D as u64]);
            }
            push_t(format!("blk.{il}.ffn_gate_inp.weight"), &[embed as u64, n_expert as u64]);
            push_t(format!("blk.{il}.ffn_gate_exps.weight"), &[embed as u64, ff_exp as u64, n_expert as u64]);
            push_t(format!("blk.{il}.ffn_up_exps.weight"), &[embed as u64, ff_exp as u64, n_expert as u64]);
            push_t(format!("blk.{il}.ffn_down_exps.weight"), &[ff_exp as u64, embed as u64, n_expert as u64]);
            push_t(format!("blk.{il}.ffn_gate_shexp.weight"), &[embed as u64, ff_shexp as u64]);
            push_t(format!("blk.{il}.ffn_up_shexp.weight"), &[embed as u64, ff_shexp as u64]);
            push_t(format!("blk.{il}.ffn_down_shexp.weight"), &[ff_shexp as u64, embed as u64]);
            push_t(format!("blk.{il}.ffn_gate_inp_shexp.weight"), &[embed as u64, 1]);
        }

        let mut kv_buf = Vec::new();
        let mut n_kv = 0u64;
        macro_rules! mkv { ($f:ident, $k:expr, $v:expr) => { $f(&mut kv_buf, $k, $v); n_kv += 1; }; }
        fn kv_arr_u32(b: &mut Vec<u8>, k: &str, vals: &[u32]) {
            push_s(b, k);
            b.extend_from_slice(&9u32.to_le_bytes());
            b.extend_from_slice(&4u32.to_le_bytes());
            b.extend_from_slice(&(vals.len() as u64).to_le_bytes());
            for &v in vals {
                b.extend_from_slice(&v.to_le_bytes());
            }
        }
        mkv!(kv_str, "general.architecture", "qwen4exp");
        mkv!(kv_u32, "qwen4exp.block_count", 2);
        mkv!(kv_u32, "qwen4exp.embedding_length", embed as u32);
        mkv!(kv_u32, "qwen4exp.feed_forward_length", ff_exp as u32);
        mkv!(kv_u32, "qwen4exp.expert_feed_forward_length", ff_exp as u32);
        mkv!(kv_u32, "qwen4exp.expert_shared_feed_forward_length", ff_shexp as u32);
        mkv!(kv_u32, "qwen4exp.expert_count", n_expert as u32);
        mkv!(kv_u32, "qwen4exp.expert_used_count", 2);
        mkv!(kv_u32, "qwen4exp.attention.head_count", nh as u32);
        mkv!(kv_u32, "qwen4exp.attention.head_count_kv", nkv as u32);
        mkv!(kv_u32, "qwen4exp.attention.key_length", hd as u32);
        mkv!(kv_f32, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
        mkv!(kv_u32, "qwen4exp.full_attention_interval", 2);
        mkv!(kv_u32, "qwen4exp.ssm.conv_kernel", 4);
        mkv!(kv_u32, "qwen4exp.ssm.state_size", ssm_dk as u32);
        mkv!(kv_u32, "qwen4exp.ssm.group_count", ssm_nk as u32);
        mkv!(kv_u32, "qwen4exp.ssm.time_step_rank", ssm_nv as u32);
        mkv!(kv_u32, "qwen4exp.ssm.inner_size", inner as u32);
        mkv!(kv_u32, "qwen4exp.hyper_connection.count", hc_n as u32);
        mkv!(kv_u32, "qwen4exp.hyper_connection.low_rank", hc_rank as u32);
        mkv!(kv_u32, "qwen4exp.embedding_length_per_layer_input", (embed / 2) as u32);
        mkv!(kv_u32, "qwen4exp.ple.heads_per_ngram", 1);
        mkv!(kv_u32, "qwen4exp.ple.ngram_size", 3);
        mkv!(kv_u32, "qwen4exp.ple.conv_kernel", 4);
        mkv!(kv_arr_u32, "qwen4exp.ple.layer_multipliers", &[1, 3, 5]);
        mkv!(kv_arr_u32, "qwen4exp.ple.head_offsets", &[0, 8]);
        mkv!(kv_arr_u32, "qwen4exp.ple.head_vocab_sizes", &[8, 8]);
        mkv!(kv_u32, "qwen4exp.ple.eos_token_id", 0);
        mkv!(kv_u32, "qwen4exp.attention.indexer.head_count", crate::gpu_model::QSA_H as u32);
        mkv!(kv_u32, "qwen4exp.attention.indexer.key_length", crate::gpu_model::QSA_D as u32);
        mkv!(kv_u32, "qwen4exp.attention.indexer.top_k", 8);

        let mut gg = Vec::new();
        gg.extend_from_slice(b"GGUF");
        gg.extend_from_slice(&3u32.to_le_bytes());
        gg.extend_from_slice(&n_tensors.to_le_bytes());
        gg.extend_from_slice(&n_kv.to_le_bytes());
        gg.extend_from_slice(&kv_buf);
        gg.extend_from_slice(&hdr);
        let pad = gg.len().next_multiple_of(32) - gg.len();
        gg.resize(gg.len() + pad, 0);
        gg.extend_from_slice(&body);
        std::fs::write(&path, &gg).unwrap();

        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        validate_streaming_config(&m, 0..2, 1, 0, false, 1).unwrap();
        let layout = plan_dense_stream_layers(&m, 1, "cuda").unwrap();
        assert_eq!(layout.layer_ranges.len(), 1);
        for required in [
            "hc_attn_norm.weight",
            "hc_attn_down.weight",
            "hc_attn_inject.weight",
            "hc_attn_up.weight",
            "hc_ffn_norm.weight",
            "hc_ffn_down.weight",
            "hc_ffn_inject.weight",
            "hc_ffn_up.weight",
            "ple_key.weight",
            "ple_conv1d.weight",
            "indexer.k_proj.weight",
            "indexer.q_proj.weight",
            "indexer.k_norm.weight",
            "indexer.q_norm.weight",
        ] {
            assert!(
                layout.specs.iter().any(|s| s.il == 1 && s.name == required),
                "missing streamed tensor {required}"
            );
        }

        let packed = pack_dense_stream_layout(&m, layout).unwrap();
        let conv = packed.specs.iter().find(|s| s.name == "ple_conv1d.weight").unwrap();
        assert_eq!(conv.scale, 1.0);
        let offset = conv.compute.offset;
        assert_eq!(&packed.host_slab[offset..offset + 4], &1.5f32.to_le_bytes());

        let failing = MockGpu::new("cuda", 512 << 20, 512 << 20);
        let inject = m.w.layer(0, "hc_attn_inject.weight").unwrap();
        failing.fail_upload_addr.store(inject.data.as_ptr() as usize, Ordering::Relaxed);
        let err = GpuModel::load_with_stream_config(
            &m, Box::new(MockHandle(failing)), 64, 16, 0, 0, 1, WeightStreamConfig::async_double(), None,
        ).err().expect("resident HC upload failure must propagate");
        assert!(format!("{err:#}").contains("injected upload failure"));

        // Exercise the first streamed layer at both boundaries and the all-resident
        // budget path. This fixture deliberately has no output_norm.weight.
        let expected_output_hc = (embed + d * hc_rank + hc_rank * d) * 4;
        let cfg = WeightStreamConfig::async_double();
        for res in 0..=m.cfg.n_layer {
            let mock = MockHandle(MockGpu::new("cuda", 512 << 20, 512 << 20));
            let budget = compute_budget(&m, &mock, 64, 16, res, 0, cfg).unwrap();
            if res == 0 {
                assert_eq!(budget.resident_weights, expected_output_hc);
            }
            assert_eq!(budget.lm_head, embed * vocab * 4);
            assert_eq!(budget.staging == 0, res == m.cfg.n_layer);
            let probe = mock.0.clone();
            let mut gm = GpuModel::load_with_stream_config(
                &m, Box::new(mock), 64, 16, 0, 0, res, cfg, None,
            ).unwrap();
            assert_eq!(gm.stream_stats().is_some(), res < m.cfg.n_layer);
            if res < m.cfg.n_layer {
                let mo = gm.bufs["mo"].addr();
                gm.stream.as_ref().unwrap().fault.set(Some(StreamFault::BetweenLayers(0)));
                assert!(gm.stream_operation(|model| {
                    // Model the point after combine, before the next HC read.
                    model.hc_defer.set(true);
                    model.hc_pend.set(mo);
                    model.inject_stream_fault(StreamFault::BetweenLayers(0))
                }).is_err());
                probe.take_events();
                gm.reset().unwrap();
                assert_eq!(gm.hc_pend.get(), 0);
                assert!(!gm.hc_defer.get());
                let events = probe.take_events();
                assert!(events.contains(&MockEvent::Zero(mo, gm.bufs["mo"].len())));
                assert!(events.iter().any(|e| matches!(e, MockEvent::Zero(addr, n) if *addr != mo && *n == 4 * 16 * embed)));
            }
        }
    }

    #[test]
    fn per_slot_staging_asymmetric_equal_odd_even_single_and_resident() {
        let dir = TempDir::new("per_slot_staging");

        // 1. Asymmetric layer sizes (DeltaNet vs Attn in Qwen3.5):
        //    4 layers -> even asymmetric (2 streamed @ res=2: [DeltaNet, Attn]),
        //    odd (3 streamed @ res=1), single (1 streamed @ res=3), and resident (res=4).
        let p_asym = dir.path().join("asym_q35.gguf");
        write_qwen35_gguf(
            &p_asym,
            &Qwen35Opts {
                layers: 4,
                ..Qwen35Opts::default()
            },
        );
        let g_asym = Gguf::open(&p_asym).unwrap();
        let m_asym = Model::load(&g_asym).unwrap();
        let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let cfg_double = WeightStreamConfig::async_double();
        let cfg_single = WeightStreamConfig::async_single();
        let cfg_sync = WeightStreamConfig::sync();

        for (res, expected_streamed, expect_diff) in [(2usize, 2usize, true), (1, 3, false)] {
            let layout = plan_dense_stream_layers(&m_asym, res, "cuda").unwrap();
            assert_eq!(layout.layer_ranges.len(), expected_streamed);
            let caps = layout.slot_capacities(2);
            assert_eq!(caps.len(), 2);
            if expect_diff {
                assert_ne!(caps[0], caps[1], "res={res} should assign different max sizes to slots 0 and 1");
            }
            assert!(caps[0].is_multiple_of(STREAM_ALIGN) && caps[1].is_multiple_of(STREAM_ALIGN));

            let budget = compute_budget_for_layout(&m_asym, &MockHandle(mock.clone()), 64, 16, 0, cfg_double, &layout).unwrap();
            let (ds, map) = build_dense_stream(&m_asym, &MockHandle(mock.clone()), layout, cfg_double).unwrap();
            assert_eq!(ds.slots.len(), 2);
            assert_eq!(ds.slots[0].buf.len(), caps[0]);
            assert_eq!(ds.slots[1].buf.len(), caps[1]);
            assert_eq!(budget.staging_slot_capacities, [caps[0], caps[1]]);
            assert_eq!(budget.staging, caps[0] + caps[1]);
            if expect_diff {
                assert!(budget.staging < 2 * budget.staging_slot);
            } else {
                assert_eq!(budget.staging, 2 * budget.staging_slot);
            }
            assert_eq!(budget.staging, ds.staging_total_bytes());
            assert_eq!(budget.staging_slot, ds.slot_bytes);
            assert_eq!(ds.stats(m_asym.cfg.n_layer).staging_slot_capacities, [caps[0], caps[1]]);

            for (&(il, _), gt) in &map {
                let slot_idx = (il - res) % 2;
                let lo = ds.slots[slot_idx].buf.addr();
                let hi = lo + ds.slots[slot_idx].buf.len() as u64;
                let end = gt.ptr + gt.bytes() as u64;
                assert!(gt.ptr >= lo && end <= hi, "layer {il} out of slot {slot_idx} bounds");
                assert_eq!(gt.ptr % STREAM_ALIGN as u64, 0);
            }
        }

        // 2. Single streamed layer: async_double allocates only 1 slot, matching sync and async_single.
        let layout_one = plan_dense_stream_layers(&m_asym, 3, "cuda").unwrap();
        assert_eq!(layout_one.layer_ranges.len(), 1);
        let one_layer_bytes = layout_one.layer_ranges[0].1 - layout_one.layer_ranges[0].0;
        for cfg in [cfg_sync, cfg_single, cfg_double] {
            let b = compute_budget(&m_asym, &MockHandle(mock.clone()), 64, 16, 3, 0, cfg).unwrap();
            assert_eq!(b.staging_buffers, 1);
            assert_eq!(b.staging_slot, one_layer_bytes);
            assert_eq!(b.staging, one_layer_bytes);
            assert_eq!(b.staging_slot_capacities, [one_layer_bytes, 0]);
            let gm = GpuModel::load_with_stream_config(
                &m_asym, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 3, cfg, None,
            ).unwrap();
            let st = gm.stream_stats().unwrap();
            assert_eq!(st.buffers, 1);
            assert_eq!(st.staging_slot_bytes, one_layer_bytes);
            assert_eq!(st.staging_total_bytes, one_layer_bytes);
            assert_eq!(st.staging_slot_capacities, [one_layer_bytes, 0]);
        }

        // 3. Fully resident model: zero staging buffers and zero staging bytes.
        let b_res = compute_budget(&m_asym, &MockHandle(mock.clone()), 64, 16, 4, 0, cfg_double).unwrap();
        assert_eq!(b_res.staging_buffers, 0);
        assert_eq!(b_res.staging_slot, 0);
        assert_eq!(b_res.staging, 0);
        assert_eq!(b_res.staging_slot_capacities, [0, 0]);
        let gm_res = GpuModel::load_with_stream_config(
            &m_asym, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 4, cfg_double, None,
        ).unwrap();
        assert!(gm_res.stream_stats().is_none());

        // 4. Equal and odd asymmetric slot capacities.
        assert_eq!(slot_capacities_for_ranges(&[(0, 4096), (4096, 8192), (8192, 12288)], 2), vec![4096, 4096]);
        assert_eq!(slot_capacities_for_ranges(&[(0, 4096), (4096, 8192), (8192, 16384)], 2), vec![8192, 4096]);
    }

    #[test]
    fn per_slot_staging_runtime_h2d_ordering_and_fault_recovery() {
        let dir = TempDir::new("per_slot_runtime");
        let p = dir.path().join("asym_runtime.gguf");
        write_qwen35_gguf(
            &p,
            &Qwen35Opts {
                layers: 4,
                ..Qwen35Opts::default()
            },
        );
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();

        let mut h2d_summary = Vec::new();
        for cfg in [WeightStreamConfig::sync(), WeightStreamConfig::async_single(), WeightStreamConfig::async_double()] {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let budget = compute_budget(&m, &MockHandle(mock.clone()), 64, 16, 2, 0, cfg).unwrap();
            let mut gm = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 2, cfg, None,
            ).unwrap();
            let st0 = gm.stream_stats().unwrap();
            assert_eq!(st0.staging_total_bytes, budget.staging);
            assert_eq!(st0.staging_slot_bytes, budget.staging_slot);
            assert_eq!(st0.staging_slot_capacities, budget.staging_slot_capacities);
            if cfg.buffers == 2 {
                assert_ne!(st0.staging_slot_capacities[0], st0.staging_slot_capacities[1]);
                assert!(st0.staging_total_bytes < 2 * st0.staging_slot_bytes);
            }

            let logits = gm.stream_operation(|model| {
                for _pass in 0..2 {
                    for il in 2..model.m.cfg.n_layer {
                        model.stage_stream_layer(il)?;
                        model.finish_stream_layer(il)?;
                    }
                }
                Ok(vec![0.0f32; 4])
            }).unwrap();
            assert_eq!(logits.len(), 4);
            let st1 = gm.stream_stats().unwrap();
            h2d_summary.push((st1.htod_transfers, st1.htod_bytes));
            if cfg == WeightStreamConfig::async_double() {
                assert_eq!(st1.slot_transfers, [2, 2]);
                assert_eq!(st1.ready_waits, 4);
                assert_eq!(st1.consumed_waits, 2);

                // Fault injection & reset recovery must leave slots idle and model usable.
                gm.stream.as_ref().unwrap().fault.set(Some(StreamFault::AfterUpload(3)));
                assert!(gm.stream_operation(|model| {
                    model.stage_stream_layer(2)?;
                    model.finish_stream_layer(2)?;
                    model.stage_stream_layer(3)
                }).is_err());
                gm.reset().unwrap();
                for slot in &gm.stream.as_ref().unwrap().slots {
                    assert_eq!(slot.state.get(), SlotState::Idle);
                }
            }
        }
        assert_eq!(h2d_summary[0], h2d_summary[1]);
        assert_eq!(h2d_summary[1], h2d_summary[2]);
        assert_eq!(h2d_summary[0].0, 4);
    }

    #[test]
    fn stage_c1_avoidable_staging_assessment_and_promotion() {
        let dir = TempDir::new("stage_c1");
        let p = dir.path().join("q35_c1.gguf");
        write_qwen35_gguf(&p, &Qwen35Opts { layers: 4, ..Qwen35Opts::default() });
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();

        let mock = MockGpu::new("vulkan", 512 << 20, 1024 << 20);
        let h = MockHandle(mock.clone());
        // 2/4 resident with 2 staging slots: 2 remaining layers fit inside their own 2 staging slots!
        let a2 = assess_avoidable_staging(&m, &h, 64, 16, 2, 0, WeightStreamConfig::async_double(), 0).unwrap();
        assert!(a2.full_residency_feasible, "2/4 async-2 should be promotable: {a2:?}");
        assert!(a2.full_resident_complete_vram <= a2.baseline_complete_vram);
        assert!(a2.baseline_staging_alloc_bytes > 0);

        // 3/4 resident with 1 staging slot (sync): 1 remaining layer fits inside its own 1 staging slot!
        let a3 = assess_avoidable_staging(&m, &h, 64, 16, 3, 0, WeightStreamConfig::sync(), 0).unwrap();
        assert!(a3.full_residency_feasible, "3/4 sync should be promotable: {a3:?}");

        // 1/4 resident with 2 staging slots: 3 remaining layers exceed 2 staging slots -> not promotable.
        let a1 = assess_avoidable_staging(&m, &h, 64, 16, 1, 0, WeightStreamConfig::async_double(), 0).unwrap();
        assert!(!a1.full_residency_feasible, "1/4 async-2 must not be promoted: {a1:?}");

        // Explicit load_with_stream_config preserves exact resident_layers=2 (no silent reinterpretation).
        let gm_explicit = GpuModel::load_with_stream_config(
            &m, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 2, WeightStreamConfig::async_double(), None,
        ).unwrap();
        assert_eq!(gm_explicit.stream_stats().unwrap().resident_layers, 2);

        // Opt-in load_with_promoted_stream_config eliminates staging and reuses upstream resident path.
        let gm_promoted = GpuModel::load_with_promoted_stream_config(
            &m, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 2, WeightStreamConfig::async_double(), None, 0,
        ).unwrap();
        assert!(gm_promoted.stream_stats().is_none(), "promoted model must have zero dense staging");

        // MoE partial-cache preservation on CUDA: expert_cache_bytes is preserved on both sides.
        let p_moe = dir.path().join("moe_c1.gguf");
        write_qwen35_gguf(&p_moe, &Qwen35Opts { layers: 4, moe: true, ..Qwen35Opts::default() });
        let gm_f = Gguf::open(&p_moe).unwrap();
        let m_moe = Model::load(&gm_f).unwrap();
        let cuda_mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let partial_cache = 8 << 20;
        let a_moe = assess_avoidable_staging(
            &m_moe, &MockHandle(cuda_mock), 64, 16, 2, 0, WeightStreamConfig::async_double(), partial_cache,
        ).unwrap();
        assert_eq!(a_moe.preserved_expert_cache_bytes, partial_cache);
        assert!(a_moe.full_residency_feasible);
    }

    #[test]
    fn stage_c2_mixed_tensor_residency_non_contiguous_schedule_and_gpu_parity() {
        let dir = TempDir::new("stage_c2");
        let p = dir.path().join("q3_c2.gguf");
        write_multilayer_qwen3(&p, 5, true);
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();

        // 1. Non-contiguous schedule + partial layer:
        //    L0 fully resident (prefix), L1 partial (ffn_gate promoted), L2 fully resident (middle!),
        //    L3 fully streamed, L4 fully streamed -> streamed_layers = [1, 3, 4].
        let mut promoted = vec![(1, "ffn_gate.weight")];
        for name in layer_dense_tensor_names(&m, 2) {
            promoted.push((2, name));
        }
        let plan = DensePlacementPlan::with_promoted(&m, 1, &promoted).unwrap();
        assert_eq!(plan.fully_resident_layer_count(&m), 2);
        let layout = plan_dense_stream_for_placement(&m, plan.clone(), "vulkan").unwrap();
        assert_eq!(layout.streamed_layers, vec![1, 3, 4]);
        assert_eq!(layout.layer_to_stream_idx, vec![None, Some(0), None, Some(1), Some(2)]);
        // L1's promoted ffn_gate.weight must NOT appear in packed streamed specs (zero duplication).
        assert!(!layout.specs.iter().any(|s| s.il == 1 && s.name == "ffn_gate.weight"));
        assert!(!layout.specs.iter().any(|s| s.il == 2));

        // Slot capacities recomputed over compacted [L1(s0), L3(s1), L4(s0)].
        let prefix_layout = plan_dense_stream_layers(&m, 1, "vulkan").unwrap();
        assert!(layout.total_bytes < prefix_layout.total_bytes);

        let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let mut gm = GpuModel::load_with_placement(
            &m, Box::new(MockHandle(mock.clone())), 64, 4, 0, 0, plan.clone(), WeightStreamConfig::async_double(), None,
        ).unwrap();
        let ds = gm.stream.as_ref().unwrap();
        assert_eq!(ds.streamed_layers, vec![1, 3, 4]);
        assert_eq!(ds.next_streamed_layer(0), Some(1));
        assert_eq!(ds.next_streamed_layer(1), Some(3));
        assert_eq!(ds.next_streamed_layer(3), Some(4));
        assert_eq!(ds.next_streamed_layer(4), None);

        gm.step(1).unwrap();
        let st = gm.stream_stats().unwrap();
        assert_eq!(st.htod_transfers, 3, "only 3 non-empty streamed layers transfer per step");
        assert_eq!(st.slot_transfers, [2, 1], "L1->s0, L3->s1, L4->s0");

        // 2. Empty streamed schedule via DensePlacementPlan::full_resident -> zero staging.
        let full_plan = DensePlacementPlan::full_resident(&m).unwrap();
        let gm_full = GpuModel::load_with_placement(
            &m, Box::new(MockHandle(mock.clone())), 64, 4, 0, 0, full_plan, WeightStreamConfig::async_double(), None,
        ).unwrap();
        assert!(gm_full.stream_stats().is_none());

        // 3. Non-fused tensor promotes individually without dragging unrelated tensors.
        let p_q35 = dir.path().join("q35_c2.gguf");
        write_qwen35_gguf(&p_q35, &Qwen35Opts { layers: 4, ..Qwen35Opts::default() });
        let gf = Gguf::open(&p_q35).unwrap();
        let mf = Model::load(&gf).unwrap();
        let single_plan = DensePlacementPlan::with_promoted(&mf, 0, &[(0, "attn_qkv.weight")]).unwrap();
        assert!(single_plan.is_resident(0, "attn_qkv.weight"));
        assert!(!single_plan.is_resident(0, "attn_gate.weight"));

        // 4. Live Vulkan GPU parity for partial + non-contiguous mixed residency (if GPU available).
        if let Some(bk_ref) = open_live_gpu("vulkan") {
            let prompt = [1u32, 3, 5, 2, 4, 6];
            let mut gm_ref = GpuModel::load(&m, bk_ref, 64, 4, 0, 0).unwrap();
            gm_ref.short = 2;
            let ref_pf = gm_ref.prefill(&prompt).unwrap();
            let ref_d1 = gm_ref.step(2).unwrap();

            let bk_mix = open_live_gpu("vulkan").unwrap();
            let mut gm_mix = GpuModel::load_with_placement(
                &m, bk_mix, 64, 4, 0, 0, plan, WeightStreamConfig::async_double(), None,
            ).unwrap();
            gm_mix.short = 2;
            let mix_pf = gm_mix.prefill(&prompt).unwrap();
            let mix_d1 = gm_mix.step(2).unwrap();
            compare_logits("stage_c2 mixed residency prefill", &mix_pf, &ref_pf, 1e-5, 1e-4);
            compare_logits("stage_c2 mixed residency decode", &mix_d1, &ref_d1, 1e-5, 1e-4);
            let st_mix = gm_mix.stream_stats().unwrap();
            // 2 prefill chunks (4 + 2) + 1 decode step = 3 passes * 3 streamed layers = 9 H2D transfers
            assert_eq!(st_mix.htod_transfers, 9);
        }
    }

    #[test]
    fn stage_c3_budget_aware_optimizer_determinism_bottlenecks_and_moe_independence() {
        let dir = TempDir::new("stage_c3");
        // 6-layer Qwen3.5 hybrid (Delta + Attn mix): asymmetric layer sizes create unique slot bottlenecks.
        let p = dir.path().join("q35_c3.gguf");
        write_qwen35_gguf(&p, &Qwen35Opts { layers: 6, ..Qwen35Opts::default() });
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();

        let mock = MockGpu::new("vulkan", 512 << 20, 1024 << 20);
        let h = MockHandle(mock.clone());

        // 1. Priority 1: 4/6 async-2 -> full dense residency (2 streamed layers fit in 2 staging slots).
        let opt_full = optimize_dense_placement(&m, &h, 64, 16, 4, 0, WeightStreamConfig::async_double(), 0, None).unwrap();
        assert!(opt_full.promoted_full_residency);
        assert!(opt_full.selected.streamed_layers.is_empty());
        assert_eq!(opt_full.selected.staging_alloc_bytes, 0);
        assert_eq!(opt_full.selected.packed_h2d_bytes_per_pass, 0);
        assert!(opt_full.selected.total_vram_bytes <= opt_full.baseline.total_vram_bytes);

        // 2a. Unique staging bottleneck (4-layer Qwen3.5, res=1 -> streamed [1(D), 2(D), 3(A)]):
        //     Slot 0 holds [1(D), 3(A)] so L1 is a unique max (Delta > Attn). Promoting tensors from L1
        //     shrinks slot 0 staging by the same bytes added to resident_dense -> net <= 0 VRAM,
        //     strictly reducing both staging and repeated H2D bytes!
        let p4 = dir.path().join("q35_c3_4l.gguf");
        write_qwen35_gguf(&p4, &Qwen35Opts { layers: 4, ..Qwen35Opts::default() });
        let g4 = Gguf::open(&p4).unwrap();
        let m4 = Model::load(&g4).unwrap();
        let opt_a = optimize_dense_placement(&m4, &h, 64, 16, 1, 0, WeightStreamConfig::async_double(), 0, None).unwrap();
        let opt_b = optimize_dense_placement(&m4, &h, 64, 16, 1, 0, WeightStreamConfig::async_double(), 0, None).unwrap();
        assert_eq!(opt_a, opt_b, "optimizer must be deterministic");
        assert!(opt_a.selected.total_vram_bytes <= opt_a.baseline.total_vram_bytes);
        assert!(opt_a.selected.packed_h2d_bytes_per_pass < opt_a.baseline.packed_h2d_bytes_per_pass);
        assert!(opt_a.selected.staging_alloc_bytes < opt_a.baseline.staging_alloc_bytes);

        // 2b. Tied staging maxima (6-layer Qwen3.5, res=1 -> slot0=[1(D),3(A),5(D)], slot1=[2(D),4(D)]):
        //     Both slots have tied Delta maxima, so with zero extra VRAM headroom the optimizer
        //     must stay <= baseline VRAM and never overcommit.
        let opt_tied = optimize_dense_placement(&m, &h, 64, 16, 1, 0, WeightStreamConfig::async_double(), 0, None).unwrap();
        assert!(opt_tied.selected.total_vram_bytes <= opt_tied.baseline.total_vram_bytes);

        // 3. Budget headroom allows eliminating whole streamed layers (Priority 2) before tensor promotion.
        let one_layer_extra = opt_tied.baseline.staging_slot_capacities[0];
        let opt_headroom = optimize_dense_placement(
            &m,
            &h,
            64,
            16,
            1,
            0,
            WeightStreamConfig::async_double(),
            0,
            Some(opt_tied.baseline.total_vram_bytes + one_layer_extra),
        )
        .unwrap();
        assert!(opt_headroom.selected.total_vram_bytes <= opt_tied.baseline.total_vram_bytes + one_layer_extra);
        assert!(opt_headroom.selected.streamed_layers.len() < opt_tied.baseline.streamed_layers.len());

        // 4. Hard VRAM cap: when neither baseline nor any candidate fits within an explicit vram_cap,
        //    optimize_dense_placement must return Err instead of silently returning an over-budget baseline.
        let err_tight = optimize_dense_placement(&m, &h, 64, 16, 1, 0, WeightStreamConfig::sync(), 0, Some(1))
            .expect_err("explicit infeasible vram_cap must fail closed");
        assert!(err_tight.to_string().contains("placement search did not find a feasible dense placement within VRAM cap"), "{err_tight}");

        // 5. MoE partial expert-cache independence on CUDA: expert_cache_bytes is preserved verbatim.
        let p_moe = dir.path().join("moe_c3.gguf");
        write_qwen35_gguf(&p_moe, &Qwen35Opts { layers: 6, moe: true, ..Qwen35Opts::default() });
        let gm_f = Gguf::open(&p_moe).unwrap();
        let m_moe = Model::load(&gm_f).unwrap();
        let cuda_mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let partial_cache = 16 << 20;
        let opt_moe = optimize_dense_placement(
            &m_moe,
            &MockHandle(cuda_mock),
            64,
            16,
            4,
            0,
            WeightStreamConfig::async_double(),
            partial_cache,
            None,
        )
        .unwrap();
        assert_eq!(opt_moe.baseline.preserved_expert_cache_bytes, partial_cache);
        assert_eq!(opt_moe.selected.preserved_expert_cache_bytes, partial_cache);
        assert!(opt_moe.promoted_full_residency);

        // 6. Live Vulkan GPU numerical parity for optimizer-selected mixed placement.
        if let Some(bk_ref) = open_live_gpu("vulkan") {
            let prompt = [1u32, 3, 5, 2, 4, 6];
            let mut gm_ref = GpuModel::load(&m4, bk_ref, 64, 16, 0, 0).unwrap();
            gm_ref.short = 2;
            let ref_pf = gm_ref.prefill(&prompt).unwrap();
            let ref_d1 = gm_ref.step(2).unwrap();

            let bk_opt = open_live_gpu("vulkan").unwrap();
            let mut gm_opt = GpuModel::load_with_placement(
                &m4, bk_opt, 64, 16, 0, 0, opt_a.selected.plan.clone(), WeightStreamConfig::async_double(), None,
            ).unwrap();
            gm_opt.short = 2;
            let opt_pf = gm_opt.prefill(&prompt).unwrap();
            let opt_d1 = gm_opt.step(2).unwrap();
            compare_logits("stage_c3 optimized placement prefill", &opt_pf, &ref_pf, 1e-5, 1e-4);
            compare_logits("stage_c3 optimized placement decode", &opt_d1, &ref_d1, 1e-5, 1e-4);
        }
    }

    #[test]
    fn async_lookahead_event_ordering_asymmetric_slots_and_fault_recovery() {
        let dir = TempDir::new("async_lookahead");
        let p = dir.path().join("q35_lookahead.gguf");
        // 5-layer Qwen3.5 hybrid gives odd/even streamed counts and asymmetric per-slot capacities.
        write_qwen35_gguf(&p, &Qwen35Opts { layers: 5, ..Qwen35Opts::default() });
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();

        // 1. DedicatedCopyQueue with resident_layers=1 (4 streamed layers: L1..L4, even count):
        //    First streamed layer L1 must be prefetched BEFORE resident layer L0 compute, and L2..L4
        //    must be prefetched BEFORE the preceding streamed layer's compute finishes.
        let cfg_p0 = WeightStreamConfig::async_double();
        let cfg_p1 = WeightStreamConfig::async_double_prefetch();
        for res in [0usize, 1, 2] {
            let mock0 = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm0 = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock0.clone())), 64, 16, 0, 0, res, cfg_p0, None,
            ).unwrap();
            let mock1 = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm1 = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock1.clone())), 64, 16, 0, 0, res, cfg_p1, None,
            ).unwrap();
            let st0_init = gm0.stream_stats().unwrap();
            let st1_init = gm1.stream_stats().unwrap();
            assert_eq!(st1_init.staging_slot_capacities, st0_init.staging_slot_capacities, "lookahead must not increase staging capacity");
            assert_eq!(st1_init.staging_total_bytes, st0_init.staging_total_bytes);
            assert_eq!(st0_init.prefetch, 0);
            assert_eq!(st1_init.prefetch, 1);

            let _ = mock1.take_events();
            gm0.step(1).unwrap();
            gm1.step(1).unwrap();
            let evs = mock1.take_events();
            let st0 = gm0.stream_stats().unwrap();
            let st1 = gm1.stream_stats().unwrap();
            let n_streamed = (5 - res) as u64;
            assert_eq!(st1.htod_transfers, n_streamed);
            assert_eq!(st1.htod_bytes, st0.htod_bytes, "lookahead must not change H2D bytes");
            assert_eq!(st1.ready_waits, n_streamed);
            assert_eq!(st1.per_layer_host_syncs, 0);

            let slot0_lo = gm1.stream.as_ref().unwrap().slots[0].buf.addr();
            let slot1_lo = gm1.stream.as_ref().unwrap().slots[1].buf.addr();
            let first_htod = evs.iter().position(|e| matches!(e, MockEvent::Htod { in_copy: true, dst_addr, .. } if *dst_addr == slot0_lo)).unwrap();
            let first_compute = evs.iter().position(|e| matches!(e, MockEvent::ComputeWeightRead { .. })).unwrap();
            assert!(first_htod < first_compute, "res={res}: first streamed layer must submit H2D before compute starts");
            // Second streamed layer (slot 1) must submit before first streamed layer's MainMark.
            if 5 - res >= 2 {
                let first_mark = evs.iter().position(|e| matches!(e, MockEvent::MainMark(_))).unwrap();
                let second_htod = evs.iter().position(|e| matches!(e, MockEvent::Htod { in_copy: true, dst_addr, .. } if *dst_addr == slot1_lo)).unwrap();
                assert!(second_htod < first_mark, "res={res}: next streamed layer must prefetch before current layer completes");
            }
            // No pending Prefetching slots left after stream_operation exits.
            for slot in &gm1.stream.as_ref().unwrap().slots {
                assert_eq!(slot.state.get(), SlotState::Idle);
            }
        }

        // 2. SingleQueueGpuAsync (Vulkan without dedicated transfer queue): lookahead must stay disabled.
        {
            let mock_sq = MockGpu::with_capability("vulkan", 512 << 20, 1024 << 20, AsyncCopyCapability::SingleQueueGpuAsync);
            let mut gm_sq = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock_sq.clone())), 64, 16, 0, 0, 1, cfg_p1, None,
            ).unwrap();
            let _ = mock_sq.take_events();
            gm_sq.step(1).unwrap();
            let st_sq = gm_sq.stream_stats().unwrap();
            assert_eq!(st_sq.prefetch, 0, "SingleQueueGpuAsync must not activate hardware lookahead");
            assert_eq!(st_sq.htod_transfers, 4);
            assert_eq!(st_sq.ready_waits, 0);
        }

        // 3. Pending-transfer fault recovery during in-flight prefetch: must drain via copy_join + sync_freed
        //    and reset all slots to Idle so subsequent steps succeed after reset().
        {
            let mock_f = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm_f = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock_f.clone())), 64, 16, 0, 0, 1, cfg_p1, None,
            ).unwrap();
            let _ = mock_f.take_events();
            // Fault right after L1 while L2 is Prefetching in slot 1.
            gm_f.stream.as_ref().unwrap().fault.set(Some(StreamFault::BetweenLayers(1)));
            assert!(gm_f.step(1).is_err());
            let evs = mock_f.take_events();
            assert!(evs.contains(&MockEvent::CopyJoin));
            assert!(evs.contains(&MockEvent::SyncFreed));
            for slot in &gm_f.stream.as_ref().unwrap().slots {
                assert_eq!(slot.state.get(), SlotState::Idle);
            }
            gm_f.reset().unwrap();
            gm_f.step(1).unwrap();
            for slot in &gm_f.stream.as_ref().unwrap().slots {
                assert_eq!(slot.state.get(), SlotState::Idle);
            }
        }

        // 4. Non-contiguous schedule with lookahead: L0 resident, L1 partial, L2 resident (gap!),
        //    L3 streamed, L4 streamed -> lookahead must jump across L2 (prefetch L3 during L1).
        {
            let mut promoted = vec![(1, "attn_qkv.weight")];
            for name in layer_dense_tensor_names(&m, 2) {
                promoted.push((2, name));
            }
            let plan = DensePlacementPlan::with_promoted(&m, 1, &promoted).unwrap();
            let mock_nc = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm_nc = GpuModel::load_with_placement(
                &m, Box::new(MockHandle(mock_nc.clone())), 64, 16, 0, 0, plan, cfg_p1, None,
            ).unwrap();
            assert_eq!(gm_nc.stream.as_ref().unwrap().streamed_layers, vec![1, 3, 4]);
            let _ = mock_nc.take_events();
            gm_nc.step(1).unwrap();
            let st_nc = gm_nc.stream_stats().unwrap();
            assert_eq!(st_nc.prefetch, 1);
            assert_eq!(st_nc.htod_transfers, 3);
            assert_eq!(st_nc.slot_transfers, [2, 1]);
            assert_eq!(st_nc.ready_waits, 3);
            for slot in &gm_nc.stream.as_ref().unwrap().slots {
                assert_eq!(slot.state.get(), SlotState::Idle);
            }
        }
    }

    #[test]
    fn stage_d0_budget_contract_arena_hard_cap_and_expert_reservation() {
        // D0.1: HIP arena enabled (64 MiB chunk packing) vs disabled (2 MiB standalone rounding).
        let small = vec![(100usize << 10, true); 40]; // 40 x 100 KiB (~3.9 MiB logical)
        let hip_arena_on = persistent_alloc_bytes_with_arena(&small, "hip", true).unwrap();
        let hip_arena_off = persistent_alloc_bytes_with_arena(&small, "hip", false).unwrap();
        assert_eq!(hip_arena_on, arena::CHUNK, "40 small tensors pack into one 64 MiB HIP chunk");
        assert_eq!(hip_arena_off, 40 * HIP_ALLOC_GRANULARITY, "STRATA_WEIGHT_ARENA=0 rounds each tensor to 2 MiB");
        assert!(hip_arena_on < hip_arena_off);

        let cuda_alloc = persistent_alloc_bytes_with_arena(&small, "cuda", false).unwrap();
        assert_eq!(cuda_alloc, 40 * (100usize << 10).next_multiple_of(STREAM_ALIGN));

        // D0.1: evaluate_placement and assess_avoidable_staging agree on logical vs alloc bytes.
        let dir = TempDir::new("stage_d0");
        let p_moe = dir.path().join("moe_d0.gguf");
        write_qwen35_gguf(&p_moe, &Qwen35Opts { layers: 4, moe: true, ..Qwen35Opts::default() });
        let gf = Gguf::open(&p_moe).unwrap();
        let m_moe = Model::load(&gf).unwrap();

        let cuda_mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let h_cuda = MockHandle(cuda_mock);
        let target_cache = 24 << 20;
        let eval = evaluate_placement(
            &m_moe, &h_cuda, 64, 16, 0, WeightStreamConfig::async_double(),
            DensePlacementPlan::prefix(&m_moe, 2).unwrap(), target_cache,
        ).unwrap();
        let assess = assess_avoidable_staging(
            &m_moe, &h_cuda, 64, 16, 2, 0, WeightStreamConfig::async_double(), target_cache,
        ).unwrap();
        assert_eq!(eval.resident_dense_alloc_bytes, assess.baseline_dense_alloc_bytes);
        assert_eq!(eval.staging_alloc_bytes, assess.baseline_staging_alloc_bytes);
        assert_eq!(eval.total_vram_bytes, assess.baseline_complete_vram);
        assert!(eval.resident_dense_logical_bytes <= eval.resident_dense_alloc_bytes);
        assert!(eval.staging_logical_bytes <= eval.staging_alloc_bytes);

        // D0.3: required_experts == 0 (CUDA partial cache) must NOT erase protected expert_cache_bytes.
        assert_eq!(eval.mandatory_expert_cache_bytes, 0);
        assert_eq!(eval.preserved_expert_cache_bytes, target_cache);
        assert_eq!(assess.preserved_expert_cache_bytes, target_cache);

        // D0.2: valid baseline fallback succeeds when explicit vram_cap == baseline.total_vram_bytes;
        //       infeasible vram_cap == baseline - 1 fails closed.
        let ok_exact = optimize_dense_placement(
            &m_moe, &h_cuda, 64, 16, 1, 0, WeightStreamConfig::sync(), target_cache, Some(
                evaluate_placement(
                    &m_moe, &h_cuda, 64, 16, 0, WeightStreamConfig::sync(),
                    DensePlacementPlan::prefix(&m_moe, 1).unwrap(), target_cache,
                ).unwrap().total_vram_bytes
            ),
        ).unwrap();
        assert_eq!(ok_exact.selected, ok_exact.baseline);

        let err_under = optimize_dense_placement(
            &m_moe, &h_cuda, 64, 16, 1, 0, WeightStreamConfig::sync(), target_cache,
            Some(ok_exact.baseline.total_vram_bytes - 1),
        );
        assert!(err_under.is_err(), "vram_cap below baseline with no feasible candidate must fail closed");

        // RS26-Final: fully resident baseline early-return must ALSO enforce explicit vram_cap.
        let full_eval = evaluate_placement(
            &m_moe, &h_cuda, 64, 16, 0, WeightStreamConfig::async_double(),
            DensePlacementPlan::full_resident(&m_moe).unwrap(), target_cache,
        ).unwrap();
        let full_ok_unrestricted = optimize_dense_placement(
            &m_moe, &h_cuda, 64, 16, m_moe.cfg.n_layer, 0, WeightStreamConfig::async_double(), target_cache, None,
        ).unwrap();
        assert_eq!(full_ok_unrestricted.selected, full_eval);
        let full_ok_exact = optimize_dense_placement(
            &m_moe, &h_cuda, 64, 16, m_moe.cfg.n_layer, 0, WeightStreamConfig::async_double(), target_cache,
            Some(full_eval.total_vram_bytes),
        ).unwrap();
        assert_eq!(full_ok_exact.selected, full_eval);
        let full_err_under = optimize_dense_placement(
            &m_moe, &h_cuda, 64, 16, m_moe.cfg.n_layer, 0, WeightStreamConfig::async_double(), target_cache,
            Some(full_eval.total_vram_bytes - 1),
        ).expect_err("fully resident baseline must not bypass explicit vram_cap");
        assert!(full_err_under.to_string().contains("placement search did not find a feasible dense placement within VRAM cap"));

        // RS26-Final: compute_budget().required_vram() matches evaluate_placement().total_vram_bytes
        // (with 0 extra protected expert cache beyond mandatory) across CUDA, HIP, and Vulkan.
        for bk_name in ["cuda", "hip", "vulkan"] {
            let mk = MockGpu::new(bk_name, 512 << 20, 1024 << 20);
            let hk = MockHandle(mk);
            let b = compute_budget(&m_moe, &hk, 64, 16, 2, 0, WeightStreamConfig::async_double()).unwrap();
            let e = evaluate_placement(
                &m_moe, &hk, 64, 16, 0, WeightStreamConfig::async_double(),
                DensePlacementPlan::prefix(&m_moe, 2).unwrap(), 0,
            ).unwrap();
            assert_eq!(b.required_vram().unwrap(), e.total_vram_bytes, "{bk_name}: budget and evaluator must match exactly");
            assert_eq!(b.resident_dense_alloc_bytes, e.resident_dense_alloc_bytes);
            assert_eq!(b.staging_alloc_bytes, e.staging_alloc_bytes);
            assert_eq!(b.resident_weights, e.resident_dense_logical_bytes);
            assert_eq!(b.staging, e.staging_logical_bytes);
        }
    }
}
