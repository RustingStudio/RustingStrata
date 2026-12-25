//! Unified Mellum 2 / 2.1 GPU admission, validation, and prepared RoPE/YaRN table upload
//! across CUDA, Vulkan, and HIP backends.

use crate::backend::{Backend, Buf};
use crate::config::ModelConfig;
use crate::mellum::config::ARCH;
use crate::mellum::cpu::MellumRope;
use anyhow::ensure;
use std::ops::Range;

/// GPU backends implementing `Backend::rope_table` and admitted for Mellum GPU inference.
pub const GPU_BACKENDS: &[&str] = &["cuda", "vulkan", "hip"];

/// Whether `backend` is admitted for Mellum GPU inference.
pub fn supports_backend(backend: &str) -> bool {
    GPU_BACKENDS.contains(&backend)
}

/// Validate CLI / server engine options for a Mellum GPU run before opening the backend.
pub fn validate_engine_gpu(
    devices: usize,
    parallel: usize,
    has_rpc: bool,
    llama_numerics: bool,
    kv_k: &str,
    kv_v: &str,
    has_speculative: bool,
) -> anyhow::Result<()> {
    ensure!(
        devices == 1 && parallel <= 1 && !has_rpc,
        "Mellum GPU requires one device and one slot without RPC"
    );
    ensure!(
        !llama_numerics && !crate::cuda::llama_numerics() && kv_k == "f16" && kv_v == "f16",
        "Mellum GPU requires ordinary numerics and explicit F16 KV cache"
    );
    ensure!(
        !has_speculative,
        "Mellum GPU does not support speculative decoding"
    );
    Ok(())
}

/// Validate a multi-device `GpuModel` load request for Mellum before dispatching to `load_part_snap`.
pub(crate) fn validate_multi_device(cfg: &ModelConfig, gpus: usize, start: usize, ns: usize, k: usize) -> anyhow::Result<()> {
    if cfg.arch == ARCH {
        ensure!(
            gpus == 1 && start == 0 && ns == 1 && k == 0,
            "Mellum GPU requires one device, one slot and no speculative decoding or RPC"
        );
    }
    Ok(())
}

/// Validate a `GpuModel` load on `gpu` for Mellum, enforcing backend support, single-slot /
/// single-device geometry, head dimension, Vulkan position bound, ordinary numerics, and FP16 KV.
pub(crate) fn validate_gpu_load(
    cfg: &ModelConfig,
    gpu: &dyn Backend,
    ctx: usize,
    range: &Range<usize>,
    ns: usize,
    k: usize,
    snap: bool,
) -> anyhow::Result<()> {
    ensure!(
        supports_backend(gpu.name()),
        "Mellum GPU execution is unsupported on {}; supported GPU backends are cuda, vulkan, and hip",
        gpu.name()
    );
    ensure!(
        range == &(0..cfg.n_layer) && ns == 1 && k == 0 && !snap,
        "Mellum GPU requires one device, one slot and no speculative decoding or RPC"
    );
    let hd = cfg.head_dim;
    ensure!(
        gpu.name() != "vulkan" || ctx <= (1 << 24),
        "Mellum Vulkan prepared RoPE requires positions below 2^24"
    );
    ensure!(
        matches!(hd, 64 | 128 | 256),
        "unsupported Mellum GPU head dimension {hd}"
    );
    ensure!(
        !crate::cuda::llama_numerics() && gpu.kv_words(hd, hd) == hd && gpu.kv_words_v(hd, hd) == hd,
        "Mellum GPU requires ordinary numerics and F16 KV"
    );
    Ok(())
}

/// Device-resident Mellum RoPE frequency tables uploaded once at `GpuModel` load.
///
/// Index `0` holds the global YaRN table (`is_swa == false`) and index `1` holds the local
/// sliding-window NeoX table (`is_swa == true`). CUDA and HIP store `f64` frequencies directly;
/// Vulkan stores interleaved `(hi, lo)` `f32` double-float pairs so devices without `shaderFloat64`
/// match the F64 angle precision.
pub(crate) struct MellumGpuRope {
    tables: [(Buf, f32); 2],
}

impl MellumGpuRope {
    pub(crate) fn upload(gpu: &dyn Backend, profiles: &MellumRope) -> anyhow::Result<Self> {
        let upload_one = |is_swa: bool| -> anyhow::Result<(Buf, f32)> {
            let table = profiles.select(is_swa);
            let buf = if matches!(gpu.name(), "cuda" | "hip") {
                let buf = gpu.zeros::<f64>(table.inv_freq.len())?;
                gpu.put(&table.inv_freq, &buf, 0)?;
                buf
            } else {
                let split: Vec<f32> = table
                    .inv_freq
                    .iter()
                    .flat_map(|&f| {
                        let hi = f as f32;
                        [hi, (f - hi as f64) as f32]
                    })
                    .collect();
                let buf = gpu.zeros::<f32>(split.len())?;
                gpu.put(&split, &buf, 0)?;
                buf
            };
            Ok((buf, table.gain))
        };
        Ok(Self { tables: [upload_one(false)?, upload_one(true)?] })
    }

    /// Rotate `nt * per` heads for one Mellum layer using the uploaded frequency table and gain.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn apply(
        &self,
        gpu: &dyn Backend,
        is_swa: bool,
        x: u64,
        stride: usize,
        nt: usize,
        per: usize,
        n_rot: usize,
        pos: u64,
    ) -> anyhow::Result<()> {
        let (buf, gain) = &self.tables[usize::from(is_swa)];
        gpu.rope_table(x, stride, nt * per, per, n_rot, pos, buf.addr(), *gain)
    }
}
