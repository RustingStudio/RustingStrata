//! Architecture-independent complete-layer resource descriptors for memory-aware GPU/CPU placement.
//!
//! Keeps layer weight, KV, scratch, staging, alignment, ownership, and backend capability metadata
//! independent of model-specific execution engines (`GpuModel`, `MuseDev`, `Model`).

use std::collections::HashSet;

use super::weights::{standalone_alloc_bytes, WeightArena};

/// Execution device assigned to a complete transformer layer or output head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecDevice {
    /// Host CPU execution (reads host/mmap weights and CPU KV state).
    Cpu,
    /// Physical/logical GPU part `part_index` (`0` on single-GPU setups).
    Gpu(usize),
}

impl ExecDevice {
    pub fn is_gpu(self) -> bool {
        matches!(self, Self::Gpu(_))
    }

    pub fn gpu_part(self) -> Option<usize> {
        match self {
            Self::Gpu(p) => Some(p),
            Self::Cpu => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Gpu(_) => "gpu",
        }
    }
}

/// Which execution domains a layer or output head supports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceSupport {
    CpuOnly,
    GpuOnly,
    CpuAndGpu,
}

impl DeviceSupport {
    pub fn allows_cpu(self) -> bool {
        matches!(self, Self::CpuOnly | Self::CpuAndGpu)
    }

    pub fn allows_gpu(self) -> bool {
        matches!(self, Self::GpuOnly | Self::CpuAndGpu)
    }
}

/// Ownership and sharing relationship of a layer's physical weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerOwnership {
    /// Exclusive to this logical layer.
    ExclusiveModel,
    /// Looped / recursive architecture sharing physical block `phys_block`.
    SharedPhysicalBlock(usize),
    /// Output head sharing storage with `token_embd.weight`.
    TiedWithEmbedding,
}

/// Allocation footprint of one weight tensor or indivisible tensor view.
///
/// `alloc_key` uniquely identifies the underlying physical tensor or shared buffer (for example,
/// the GGUF slice address or `(phys_block, tensor_id)` hash). Views or aliases sharing a non-None
/// `alloc_key` are charged at most once when computing device allocation requirements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerTensorSpec {
    pub alloc_key: Option<usize>,
    /// Raw logical bytes in GGUF storage (before F16->F32 upload expansion or alignment).
    pub logical_bytes: usize,
    /// Uploaded device storage bytes before allocator rounding (accounts for F16->F32 expansion).
    pub compute_bytes: usize,
    /// Eligible for 64 MiB HIP `WeightArena` / `Part.dense` chunk sub-allocation.
    pub arena_eligible: bool,
}

impl LayerTensorSpec {
    pub fn new(
        alloc_key: Option<usize>,
        logical_bytes: usize,
        compute_bytes: usize,
        arena_eligible: bool,
    ) -> Self {
        Self {
            alloc_key,
            logical_bytes,
            compute_bytes,
            arena_eligible,
        }
    }
}

/// Architecture-independent resource requirements of one complete logical layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerResourceDesc {
    /// Logical execution layer index (`0..n_layer`).
    pub layer_index: usize,
    /// Underlying physical weight block index (`layer_index` unless looped).
    pub phys_layer: usize,
    /// Weight tensors required on the GPU when this layer executes on `ExecDevice::Gpu`.
    pub tensors: Vec<LayerTensorSpec>,
    /// Per-layer small auxiliary GPU buffers (norms, biases, per-layer metadata) after alignment.
    pub aux_device_bytes: usize,
    /// Device VRAM required by this layer's KV cache at the configured context / window.
    pub kv_device_bytes: usize,
    /// Pinned/mapped host RAM required when this layer runs on GPU with host-backed KV.
    pub kv_host_bytes: usize,
    /// Host RAM required by this layer's CPU KV cache when placed on `ExecDevice::Cpu` (relevant on UMA).
    pub cpu_kv_bytes: usize,
    /// Per-layer recurrent / saved state bytes on GPU (0 for pure attention layers).
    pub saved_state_bytes: usize,
    /// Peak per-layer scratch bytes on GPU (combined via `max` with model `fixed_scratch_bytes`).
    pub scratch_peak_bytes: usize,
    /// Peak per-layer staging bytes on GPU (0 for resident mixed placement; extension hook for RS-ARENA-09).
    pub staging_peak_bytes: usize,
    /// Supported execution devices for this layer.
    pub support: DeviceSupport,
    /// Weight ownership and sharing constraint.
    pub ownership: LayerOwnership,
}

impl LayerResourceDesc {
    /// Raw logical weight bytes of this layer (sum of tensor `logical_bytes`).
    pub fn logical_weight_bytes(&self) -> usize {
        self.tensors.iter().map(|t| t.logical_bytes).sum()
    }
}

/// Resource requirements of the final normalization + output projection (`lm_head`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadResourceDesc {
    pub tensors: Vec<LayerTensorSpec>,
    /// Human-readable quantization type of `output.weight` (e.g. `"Q5_K"`, `"Q6_K"`, `"IQ3_S"`).
    pub weight_quant: String,
    /// Output RMS normalization weight buffer bytes on GPU (after backend alignment).
    pub norm_device_bytes: usize,
    /// Hidden-state input buffer bytes on GPU (`n_embd * 4`, after backend alignment).
    pub hidden_input_bytes: usize,
    /// Optional GPU argmax output buffer bytes (4 B aligned; 0 if unavailable).
    pub argmax_bytes: usize,
    /// Additional per-head auxiliary device buffers (quantized activation staging `hq`, etc.).
    pub aux_device_bytes: usize,
    /// Output logits buffer / projection workspace bytes on GPU.
    pub logits_scratch_bytes: usize,
    pub support: DeviceSupport,
    pub ownership: LayerOwnership,
}

impl HeadResourceDesc {
    pub fn logical_weight_bytes(&self) -> usize {
        self.tensors.iter().map(|t| t.logical_bytes).sum()
    }
}

/// Complete model resource profile consumed by the architecture-independent layer planner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelPlacementDesc {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub ctx: usize,
    pub chunk: usize,
    /// Shared device prefill/decode activation scratch allocated once when `gpu_layers > 0`.
    pub fixed_scratch_bytes: usize,
    /// Shared device auxiliary runtime buffers allocated once when `gpu_layers > 0`
    /// (step counters, attention split partials, lazy backend GEMM/GEMV scratch floor).
    pub fixed_aux_bytes: usize,
    /// Owned host-only allocations (e.g. non-evictable repacked buffers; 0 for pure mmap `token_embd`).
    pub owned_host_only_bytes: usize,
    pub layers: Vec<LayerResourceDesc>,
    pub head: HeadResourceDesc,
}

/// Snapshot of a candidate GPU device's memory state and capabilities.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceCapabilityDesc {
    pub device_index: usize,
    pub backend_name: String,
    pub device_name: String,
    pub total_bytes: usize,
    pub free_bytes: usize,
    /// Bytes already reserved or committed on this device outside the model being planned.
    pub existing_reserved_bytes: usize,
    /// Explicit `--vram-margin` floor requested by the caller.
    pub vram_margin_bytes: usize,
    /// Unified Memory Architecture (`true` on integrated GPUs such as Intel Iris Xe / Apple Silicon).
    pub uma: bool,
    /// Whether HIP 64 MiB chunk packing is active for eligible dense tensors on this device.
    pub arena_packing: bool,
    /// Whether the backend supports all kernels needed to execute full transformer layers on GPU.
    pub supports_layer_kernels: bool,
    /// Whether the backend supports executing the final output projection (`lm_head`) on GPU.
    pub supports_head_kernels: bool,
    /// Whether the backend supports reduced-readback GPU greedy argmax (`argmax_rows`).
    pub supports_gpu_argmax: bool,
}

impl DeviceCapabilityDesc {
    /// Detect software Vulkan rasterizers (`llvmpipe`, `lavapipe`, `swiftshader`) that must never
    /// be counted as physical GPU acceleration.
    pub fn is_software_adapter(&self) -> bool {
        is_software_device_name(&self.device_name)
    }
}

/// Returns `true` when `device_name` identifies a CPU software Vulkan implementation.
pub fn is_software_device_name(device_name: &str) -> bool {
    let lower = device_name.to_ascii_lowercase();
    lower.contains("llvmpipe") || lower.contains("lavapipe") || lower.contains("swiftshader")
}

/// Deduplicate `specs` by non-None `alloc_key` against `seen_keys` and compute exact backend-charged
/// device weight bytes using [`WeightArena::packed_alloc_bytes`] / [`standalone_alloc_bytes`].
pub fn deduplicated_weight_alloc_bytes<'a>(
    specs: impl IntoIterator<Item = &'a LayerTensorSpec>,
    backend_name: &str,
    arena_packing: bool,
) -> anyhow::Result<(usize, usize)> {
    let mut seen = HashSet::<usize>::new();
    let mut entries = Vec::<(usize, bool)>::new();
    let mut logical_total = 0usize;
    for spec in specs {
        if let Some(k) = spec.alloc_key
            && !seen.insert(k)
        {
            continue;
        }
        logical_total = logical_total
            .checked_add(spec.logical_bytes)
            .ok_or_else(|| anyhow::anyhow!("logical weight byte sum overflow"))?;
        entries.push((spec.compute_bytes, spec.arena_eligible));
    }
    let alloc_bytes = if arena_packing && backend_name == "hip" {
        WeightArena::packed_alloc_bytes(&entries, backend_name, true)?
    } else {
        let mut sum = 0usize;
        for &(bytes, _) in &entries {
            sum = sum
                .checked_add(standalone_alloc_bytes(bytes, backend_name))
                .ok_or_else(|| anyhow::anyhow!("device weight allocation byte sum overflow"))?;
        }
        sum
    };
    Ok((alloc_bytes, logical_total))
}
