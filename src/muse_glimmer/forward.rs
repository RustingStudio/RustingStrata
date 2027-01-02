//! Muse Glimmer 1.5 text forward, mirroring llama.cpp `src/models/muse-glimmer.cpp`.
//! Dense transformer: pre/post RMS norms around attention and FFN, gated attention, QK-norm, NORM RoPE on the
//! sliding-window layers only, `[L,L,L,G]` attention pattern, final logit scaling and tanh softcap.
//!
//! Supports full-GPU residency, pure CPU execution, opt-in complete-layer mixed GPU-prefix + CPU-tail
//! execution with explicit activation handoff, and transactional runtime layer promotion/demotion.
use super::dev::{LayerRef, MuseDev, ROWS0, window_rows};
use crate::backend::{ATT_SPLITS, upload_type};
use crate::deepseek::mat::{Mat, matvec_rows};
use crate::deepseek::ops::{rms_norm, rms_norm_w};
use crate::gguf::Gguf;
use crate::gpu_arena::{
    DeviceCapabilityDesc, DeviceLedger, DeviceSupport, ExecutionMode,
    HeadResourceDesc, LayerOwnership, LayerPlacementPlan, LayerResourceDesc, LayerTensorSpec,
    MigrationDirection, MigrationError, MigrationHysteresis, MigrationRecord, MigrationStep,
    MigrationTransaction, MigrationTrigger, ModelPlacementDesc, OutputHeadPolicy, PlacementControls,
    PlacementDiagnostics, PlacementRequest, PlacementStrategy, StorageStrategy,
    effective_placement_controls, select_adaptive_placement, sync_ledger_to_plan,
};
use crate::gpu_arena::weights::standalone_alloc_bytes;
use crate::ops::{sigmoid, silu};
use crate::quant::GgmlType;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

pub const ARCH: &str = "muse-glimmer";

#[derive(Debug, Clone)]
pub struct MuseConfig {
    pub n_layer: usize,
    pub n_ctx: usize,
    pub n_ctx_train: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_vocab: usize,
    pub eps: f32,
    pub post_eps: f32,
    pub rope_base: f32,
    pub window: usize,
    /// Per layer: sliding-window attention (the others see the whole context).
    pub swa: Vec<bool>,
    /// Per layer: apply RoPE (the local layers; global layers have none).
    pub rope: Vec<bool>,
    pub softcap: f32,
    pub logit_scale: f32,
    pub n_expert: usize,
}

// Every local layer and head uses the same angles for a given token.
fn rope_table(p0: usize, nt: usize, hd: usize, base: f32) -> Vec<(f32, f32)> {
    let freq: Vec<_> = (0..hd / 2).map(|i| (base as f64).powf(-2.0 * i as f64 / hd as f64)).collect();
    let mut table = Vec::with_capacity(nt * freq.len());
    for pos in p0..p0 + nt {
        for &f in &freq {
            let theta = pos as f64 * f;
            table.push((theta.sin() as f32, theta.cos() as f32));
        }
    }
    table
}

fn rotate(head: &mut [f32], angles: &[(f32, f32)]) {
    for (pair, &(s, c)) in head.chunks_exact_mut(2).zip(angles) {
        let (a, b) = (pair[0], pair[1]);
        pair[0] = a * c - b * s;
        pair[1] = a * s + b * c;
    }
}

impl MuseConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.get("general.architecture")?.as_str().unwrap_or("");
        ensure!(arch == ARCH, "architecture '{arch}' is not {ARCH}");
        let k = |s: &str| format!("{ARCH}.{s}");
        let u = |s: &str| -> Result<usize> { Ok(g.get(&k(s))?.as_u64().with_context(|| k(s))? as usize) };
        let f = |s: &str| -> Result<f32> { g.get(&k(s))?.as_f32().with_context(|| k(s)) };
        let n_layer = u("block_count")?;
        let mut swa: Vec<bool> = g.get(&k("attention.sliding_window_pattern")).ok()
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|x| x.as_u64()).map(|x| x != 0).collect())
            .unwrap_or_default();
        if swa.is_empty() { swa = (0..n_layer).map(|i| i % 4 != 3).collect(); }
        ensure!(swa.len() == n_layer, "attention.sliding_window_pattern has {} entries for {n_layer} layers", swa.len());
        let rope = swa.clone();
        let n_head = u("attention.head_count")?;
        let n_head_kv = u("attention.head_count_kv")?;
        let head_dim = u("attention.key_length")?;
        ensure!(n_head > 0 && n_head_kv > 0 && n_head % n_head_kv == 0, "bad head counts {n_head}/{n_head_kv}");
        ensure!(u("attention.value_length")? == head_dim, "key and value head widths differ");
        ensure!(head_dim > 0 && head_dim % 2 == 0, "invalid Muse head width {head_dim}");
        let n_vocab = *g.tensors.get("token_embd.weight").and_then(|t| t.dims.get(1))
            .context("expected a token_embd.weight matrix")? as usize;
        let n_ctx_train = g.get(&k("context_length")).ok().and_then(|v| v.as_u64()).map(|v| v as usize).unwrap_or(1_048_576);
        let out = Self {
            n_layer,
            n_ctx: crate::ctx_limit(n_ctx_train),
            n_ctx_train,
            n_embd: u("embedding_length")?,
            n_ff: u("feed_forward_length")?,
            n_head,
            n_head_kv,
            head_dim,
            n_vocab,
            eps: f("attention.layer_norm_rms_epsilon")?,
            post_eps: 1e-8,
            rope_base: f("rope.freq_base")?,
            window: u("attention.sliding_window")?,
            swa,
            rope,
            softcap: g.get(&k("final_logit_softcapping")).ok().and_then(|v| v.as_f32()).unwrap_or(0.0),
            logit_scale: g.get(&k("logit_scale")).ok().and_then(|v| v.as_f32()).unwrap_or(1.0),
            n_expert: 0,
        };
        ensure!(out.window >= 1 && out.n_embd > 0 && out.n_ff > 0 && n_vocab > 0 && n_layer > 0, "bad Muse Glimmer hyperparameters");
        out.validate_shapes(g)?;
        Ok(out)
    }

    // Reject incompatible conversions before loading device weights or slicing the KV rows.
    fn validate_shapes(&self, g: &Gguf) -> Result<()> {
        let check = |name: &str, dims: &[u64]| -> Result<()> {
            let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
            ensure!(shape_matches(&t.dims, dims), "{name}: expected {dims:?}, got {:?}", t.dims);
            Ok(())
        };
        let (n, v, f, d) = (self.n_embd as u64, self.n_vocab as u64, self.n_ff as u64, self.head_dim as u64);
        let q = d.checked_mul(self.n_head as u64).context("invalid attention width")?;
        let kv = d * self.n_head_kv as u64;
        check("token_embd.weight", &[n, v])?;
        check("output.weight", &[n, v])?;
        check("output_norm.weight", &[n])?;
        for i in 0..self.n_layer {
            for name in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
                check(&format!("blk.{i}.{name}.weight"), &[n])?;
            }
            for name in ["attn_q_norm", "attn_k_norm"] {
                check(&format!("blk.{i}.{name}.weight"), &[d])?;
            }
            for (name, cols, rows) in [
                ("attn_q", n, q), ("attn_k", n, kv), ("attn_v", n, kv), ("attn_gate", n, q),
                ("attn_output", q, n), ("ffn_gate", n, f), ("ffn_up", n, f), ("ffn_down", f, n),
            ] {
                check(&format!("blk.{i}.{name}.weight"), &[cols, rows])?;
            }
        }
        Ok(())
    }
}

// Keep required singleton axes, ignoring only padding beyond the expected rank.
fn shape_matches(stored: &[u64], expected: &[u64]) -> bool {
    stored.strip_prefix(expected).is_some_and(|tail| tail.iter().all(|&d| d == 1))
}

struct Layer<'a> {
    attn_norm: Vec<f32>,
    wq: Mat<'a>,
    wk: Mat<'a>,
    wv: Mat<'a>,
    wgate: Mat<'a>,
    wo: Mat<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Mat<'a>,
    ffn_up: Mat<'a>,
    ffn_down: Mat<'a>,
    post_ffw_norm: Vec<f32>,
}

impl<'a> Layer<'a> {
    fn mats_mut(&mut self) -> [&mut Mat<'a>; 8] {
        [
            &mut self.wq,
            &mut self.wk,
            &mut self.wv,
            &mut self.wgate,
            &mut self.wo,
            &mut self.ffn_gate,
            &mut self.ffn_up,
            &mut self.ffn_down,
        ]
    }

    fn mats(&self) -> [&Mat<'a>; 8] {
        [
            &self.wq,
            &self.wk,
            &self.wv,
            &self.wgate,
            &self.wo,
            &self.ffn_gate,
            &self.ffn_up,
            &self.ffn_down,
        ]
    }
}

fn vec_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.get(name).with_context(|| format!("missing tensor {name}"))?;
    Ok(crate::weights::Tensor { ty: crate::quant::GgmlType::from_u32(t.ty)?, cols: t.dims[0] as usize,
        rows: t.dims.iter().skip(1).product::<u64>() as usize, data: g.bytes(t), scale: 1.0 }.to_f32())
}

/// Fault injection hook for deterministic transactional migration rollback tests.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MuseMigrationFault {
    WeightUpload(usize),
    KvAlloc(usize),
    SyncFail,
}

pub(super) struct MusePlacementRuntime {
    pub desc: ModelPlacementDesc,
    pub dev_cap: Option<DeviceCapabilityDesc>,
    pub controls: PlacementControls,
    pub req: PlacementRequest,
    pub plan: LayerPlacementPlan,
    pub ledger: DeviceLedger,
    pub hysteresis: MigrationHysteresis,
    pub diag: PlacementDiagnostics,
    pub history: Vec<MigrationRecord>,
    pub poisoned: bool,
    pub chunk: usize,
}

pub struct MuseModel<'a> {
    pub cfg: MuseConfig,
    tok_embd: Mat<'a>,
    out_norm: Vec<f32>,
    out_w: Mat<'a>,
    layers: Vec<Layer<'a>>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    /// Absolute position of row 0 of each CPU-executed layer's K/V cache (sliding-window layers drop old rows).
    cache_base: Vec<usize>,
    pub toks: Vec<u32>,
    capture_layers: Vec<usize>,
    pending_feats: Vec<Vec<f32>>,
    /// Set when `gpu_layers > 0` runs on `MuseDev` (full GPU or contiguous `0..gpu_layers` prefix).
    dev: Option<MuseDev>,
    /// Number of leading complete layers (`0..=cfg.n_layer`) executed on `MuseDev`.
    gpu_layers: usize,
    /// Shared placement/migration runtime state when opt-in placement or migration is active.
    placement_rt: Option<MusePlacementRuntime>,
    #[cfg(test)]
    migration_fault: Option<MuseMigrationFault>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Want { None, Last, All }

const MUSE_DENSE_ARENA_MAX: usize = 16 << 20;

fn tensor_spec_from_bytes(data: &[u8], ty: GgmlType) -> LayerTensorSpec {
    let logical = data.len();
    let compute = if ty == GgmlType::F16 { logical.saturating_mul(2) } else { logical };
    let arena_eligible = upload_type(ty) == ty && logical <= MUSE_DENSE_ARENA_MAX;
    LayerTensorSpec::new(Some(data.as_ptr() as usize), logical, compute, arena_eligible)
}

fn effective_muse_ctx(cfg: &MuseConfig) -> usize {
    match crate::CTX.load(std::sync::atomic::Ordering::Relaxed) {
        0 => cfg.n_ctx.min(8192),
        n => n,
    }
}

fn build_muse_placement_desc_from_gguf(
    cfg: &MuseConfig,
    g: &Gguf,
    chunk: usize,
    dev_cap: Option<&DeviceCapabilityDesc>,
) -> Result<ModelPlacementDesc> {
    let gpu_name = dev_cap.map_or("vulkan", |d| d.backend_name.as_str());
    let eff_ctx = effective_muse_ctx(cfg);
    let kvw = cfg.n_head_kv * cfg.head_dim;
    let f16_kv_row_bytes = 2 * 2 * kvw; // K + V in F16
    let f32_kv_row_bytes = 2 * 4 * kvw; // K + V in CPU F32
    let swa_gpu_rows = window_rows(cfg.window, chunk);
    let global_gpu_rows = ROWS0.max(eff_ctx);
    let swa_cpu_rows = (cfg.window + 256).min(eff_ctx.max(cfg.window));

    let mat_names = [
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
        "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    ];
    let norm_bytes_per_layer = 4 * standalone_alloc_bytes(4 * cfg.n_embd, gpu_name)
        + 2 * standalone_alloc_bytes(4 * cfg.head_dim, gpu_name);

    let mut layers = Vec::with_capacity(cfg.n_layer);
    for il in 0..cfg.n_layer {
        let mut tensors = Vec::with_capacity(8);
        for n in mat_names {
            let name = format!("blk.{il}.{n}");
            let t = g.tensors.get(&name).with_context(|| format!("missing tensor {name}"))?;
            let ty = GgmlType::from_u32(t.ty)?;
            tensors.push(tensor_spec_from_bytes(g.bytes(t), ty));
        }
        let kv_dev = if cfg.swa[il] {
            standalone_alloc_bytes(swa_gpu_rows * (f16_kv_row_bytes / 2), gpu_name) * 2
        } else {
            standalone_alloc_bytes(global_gpu_rows * (f16_kv_row_bytes / 2), gpu_name) * 2
        };
        let cpu_kv = if cfg.swa[il] {
            swa_cpu_rows * f32_kv_row_bytes
        } else {
            eff_ctx * f32_kv_row_bytes
        };
        layers.push(LayerResourceDesc {
            layer_index: il,
            phys_layer: il,
            tensors,
            aux_device_bytes: norm_bytes_per_layer,
            kv_device_bytes: kv_dev,
            kv_host_bytes: 0,
            cpu_kv_bytes: cpu_kv,
            saved_state_bytes: 0,
            scratch_peak_bytes: 0,
            staging_peak_bytes: 0,
            support: if cfg.head_dim == 128 {
                DeviceSupport::CpuAndGpu
            } else {
                DeviceSupport::CpuOnly
            },
            ownership: LayerOwnership::ExclusiveModel,
        });
    }

    let out_t = g.tensors.get("output.weight").context("missing tensor output.weight")?;
    let out_ty = GgmlType::from_u32(out_t.ty)?;
    let head = HeadResourceDesc {
        tensors: vec![tensor_spec_from_bytes(g.bytes(out_t), out_ty)],
        weight_quant: format!("{out_ty:?}"),
        norm_device_bytes: standalone_alloc_bytes(4 * cfg.n_embd, gpu_name),
        hidden_input_bytes: standalone_alloc_bytes(2 * 4 * cfg.n_embd, gpu_name),
        argmax_bytes: standalone_alloc_bytes(4, gpu_name),
        aux_device_bytes: 0,
        logits_scratch_bytes: standalone_alloc_bytes(4 * 4 * cfg.n_vocab, gpu_name),
        support: DeviceSupport::CpuAndGpu,
        ownership: LayerOwnership::ExclusiveModel,
    };

    let steps_bytes = standalone_alloc_bytes(4 * 4 * super::dev::STEPS, gpu_name);
    let part_bytes = standalone_alloc_bytes(
        4 * 4 * cfg.n_head * ATT_SPLITS * (cfg.head_dim + 2),
        gpu_name,
    );
    let scr_bytes = standalone_alloc_bytes(super::dev::scratch_bytes(cfg, chunk), gpu_name);

    Ok(ModelPlacementDesc {
        arch: ARCH.to_string(),
        n_layer: cfg.n_layer,
        n_embd: cfg.n_embd,
        ctx: eff_ctx,
        chunk,
        fixed_scratch_bytes: scr_bytes,
        fixed_aux_bytes: steps_bytes + part_bytes,
        owned_host_only_bytes: 0,
        layers,
        head,
    })
}

fn build_muse_placement_desc_from_loaded(
    cfg: &MuseConfig,
    loaded_layers: &[Layer<'_>],
    out_w: &Mat<'_>,
    chunk: usize,
    dev_cap: Option<&DeviceCapabilityDesc>,
) -> ModelPlacementDesc {
    let gpu_name = dev_cap.map_or("vulkan", |d| d.backend_name.as_str());
    let eff_ctx = effective_muse_ctx(cfg);
    let kvw = cfg.n_head_kv * cfg.head_dim;
    let f16_kv_row_bytes = 2 * 2 * kvw;
    let f32_kv_row_bytes = 2 * 4 * kvw;
    let swa_gpu_rows = window_rows(cfg.window, chunk);
    let global_gpu_rows = ROWS0.max(eff_ctx);
    let swa_cpu_rows = (cfg.window + 256).min(eff_ctx.max(cfg.window));
    let norm_bytes_per_layer = 4 * standalone_alloc_bytes(4 * cfg.n_embd, gpu_name)
        + 2 * standalone_alloc_bytes(4 * cfg.head_dim, gpu_name);

    let layers = loaded_layers
        .iter()
        .enumerate()
        .map(|(il, l)| {
            let tensors = l
                .mats()
                .into_iter()
                .map(|m| tensor_spec_from_bytes(m.data, m.ty))
                .collect();
            let kv_dev = if cfg.swa[il] {
                standalone_alloc_bytes(swa_gpu_rows * (f16_kv_row_bytes / 2), gpu_name) * 2
            } else {
                standalone_alloc_bytes(global_gpu_rows * (f16_kv_row_bytes / 2), gpu_name) * 2
            };
            let cpu_kv = if cfg.swa[il] {
                swa_cpu_rows * f32_kv_row_bytes
            } else {
                eff_ctx * f32_kv_row_bytes
            };
            LayerResourceDesc {
                layer_index: il,
                phys_layer: il,
                tensors,
                aux_device_bytes: norm_bytes_per_layer,
                kv_device_bytes: kv_dev,
                kv_host_bytes: 0,
                cpu_kv_bytes: cpu_kv,
                saved_state_bytes: 0,
                scratch_peak_bytes: 0,
                staging_peak_bytes: 0,
                support: if cfg.head_dim == 128 {
                    DeviceSupport::CpuAndGpu
                } else {
                    DeviceSupport::CpuOnly
                },
                ownership: LayerOwnership::ExclusiveModel,
            }
        })
        .collect();

    let head = HeadResourceDesc {
        tensors: vec![tensor_spec_from_bytes(out_w.data, out_w.ty)],
        weight_quant: format!("{:?}", out_w.ty),
        norm_device_bytes: standalone_alloc_bytes(4 * cfg.n_embd, gpu_name),
        hidden_input_bytes: standalone_alloc_bytes(2 * 4 * cfg.n_embd, gpu_name),
        argmax_bytes: standalone_alloc_bytes(4, gpu_name),
        aux_device_bytes: 0,
        logits_scratch_bytes: standalone_alloc_bytes(4 * 4 * cfg.n_vocab, gpu_name),
        support: DeviceSupport::CpuAndGpu,
        ownership: LayerOwnership::ExclusiveModel,
    };

    let steps_bytes = standalone_alloc_bytes(4 * 4 * super::dev::STEPS, gpu_name);
    let part_bytes = standalone_alloc_bytes(
        4 * 4 * cfg.n_head * ATT_SPLITS * (cfg.head_dim + 2),
        gpu_name,
    );
    let scr_bytes = standalone_alloc_bytes(super::dev::scratch_bytes(cfg, chunk), gpu_name);

    ModelPlacementDesc {
        arch: ARCH.to_string(),
        n_layer: cfg.n_layer,
        n_embd: cfg.n_embd,
        ctx: eff_ctx,
        chunk,
        fixed_scratch_bytes: scr_bytes,
        fixed_aux_bytes: steps_bytes + part_bytes,
        owned_host_only_bytes: 0,
        layers,
        head,
    }
}

/// Share one upload and readback across projections with the same input.
fn project<const N: usize>(ms: [Mat; N], x: &[f32], nt: usize, verify: bool) -> [Vec<f32>; N] {
    use crate::deepseek::mat::dev;
    let decode = verify || nt <= 4;
    if ms.iter().all(|m| !m.host_only())
        && let Some(device) = dev::get()
        && let Some(mut buf) = device.lock().unwrap().rows_sets(&ms.map(|m| (m, 0)), x, nt, decode)
    {
        let mut out = std::array::from_fn(|_| Vec::new());
        for i in (1..N).rev() {
            out[i] = buf.split_off(buf.len() - nt * ms[i].rows);
        }
        out[0] = buf;
        return out;
    }
    let inputs: Vec<_> = x.chunks_exact(ms[0].cols).collect();
    ms.map(|m| {
        if verify && nt > 4 && !m.host_only() {
            inputs.chunks(4).flat_map(|rows| matvec_rows(&m, rows)).collect()
        } else {
            matvec_rows(&m, &inputs)
        }
    })
}

/// down (silu(gate x) * up x): on the device in one round trip when it holds all three matrices.
fn ffn(gate: Mat, up: Mat, down: Mat, x: &[f32], nt: usize, verify: bool) -> Vec<f32> {
    if [gate, up, down].iter().all(|m| !m.host_only())
        && let Some(device) = crate::deepseek::mat::dev::get()
        && let Some(y) = device.lock().unwrap().swiglu_dense(&gate, &up, &down, x, nt, verify)
    {
        return y;
    }
    let [mut g, u] = project([gate, up], x, nt, verify);
    g.par_iter_mut().zip(&u).for_each(|(g, u)| *g = silu(*g) * u);
    let [y] = project([down], &g, nt, verify);
    y
}

/// Query heads one attention task takes: a whole K/V group, which reads each key once for all its heads, or a part of
/// it when the step has fewer groups than the pool has threads (one token of a two-K/V-head model has two).
fn heads_per_task(rep: usize, groups: usize, threads: usize) -> usize {
    let want = (rep * groups / threads).clamp(1, rep);
    (1..=want).rev().find(|w| rep % w == 0).unwrap_or(1)
}

fn layer_refs<'m, 'a>(layers: &'m [Layer<'a>]) -> Vec<LayerRef<'m, 'a>> {
    layers.iter().map(|l| LayerRef {
        ms: [&l.wq, &l.wk, &l.wv, &l.wgate, &l.wo, &l.ffn_gate, &l.ffn_up, &l.ffn_down],
        norms: [&l.attn_norm, &l.q_norm, &l.k_norm, &l.post_attn_norm, &l.ffn_norm, &l.post_ffw_norm],
    }).collect()
}

/// Prompt tokens a forward pass takes.
fn prompt_chunk() -> usize {
    std::env::var("STRATA_MUSE_CHUNK").ok().or_else(|| std::env::var("STRATA_DS_CHUNK").ok())
        .and_then(|v| v.parse::<usize>().ok()).unwrap_or(256).max(1)
}

impl<'a> MuseModel<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let controls = effective_placement_controls()?;
        if controls.is_active() {
            return Self::new_with_controls(g, &controls);
        }
        Self::new_default(g)
    }

    /// Original upstream load path (preserved verbatim when opt-in placement controls are inactive).
    fn new_default(g: &'a Gguf) -> Result<Self> {
        let cfg = MuseConfig::from_gguf(g)?;
        let chunk = prompt_chunk();
        let scr_bytes = super::dev::scratch_bytes(&cfg, chunk);
        let mat_names = [
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
            "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
        ];
        let layer_sizes: Vec<usize> = (0..cfg.n_layer).map(|il| {
            mat_names.iter().filter_map(|n| g.tensors.get(&format!("blk.{il}.{n}")).map(|t| g.bytes(t).len())).sum()
        }).collect();
        let out_bytes = g.tensors.get("output.weight").map_or(0, |t| g.bytes(t).len());
        if let Some(d) = crate::deepseek::mat::dev::get() {
            let mut d = d.lock().unwrap();
            for p in 0..d.part_count() { d.reserve_scratch_on(p, scr_bytes); }
            let mut all_sizes = layer_sizes.clone();
            all_sizes.push(out_bytes);
            d.split_layers(&all_sizes);
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for (il, &layer_bytes) in layer_sizes.iter().enumerate() {
            let part = crate::deepseek::mat::dev::get().map(|d| d.lock().unwrap().pick_group(layer_bytes));
            let m = |n: &str| {
                let name = format!("blk.{il}.{n}");
                let res = match part {
                    Some(p) => Mat::load_on(g, &name, p),
                    None => Mat::load(g, &name),
                };
                res.with_context(|| name)
            };
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            layers.push(Layer {
                attn_norm: v("attn_norm.weight")?,
                wq: m("attn_q.weight")?,
                wk: m("attn_k.weight")?,
                wv: m("attn_v.weight")?,
                wgate: m("attn_gate.weight")?,
                wo: m("attn_output.weight")?,
                q_norm: v("attn_q_norm.weight")?,
                k_norm: v("attn_k_norm.weight")?,
                post_attn_norm: v("post_attention_norm.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                ffn_gate: m("ffn_gate.weight")?,
                ffn_up: m("ffn_up.weight")?,
                ffn_down: m("ffn_down.weight")?,
                post_ffw_norm: v("post_ffw_norm.weight")?,
            });
        }
        let n = cfg.n_layer;
        let out_w = if let Some(d) = crate::deepseek::mat::dev::get() {
            let p = d.lock().unwrap().pick_group(out_bytes);
            Mat::load_on(g, "output.weight", p)?
        } else {
            Mat::load(g, "output.weight")?
        };
        let mut m = Self {
            tok_embd: Mat::load_host(g, "token_embd.weight")?,
            out_norm: vec_f32(g, "output_norm.weight")?,
            out_w,
            layers,
            k_cache: (0..n).map(|_| Vec::new()).collect(),
            v_cache: (0..n).map(|_| Vec::new()).collect(),
            cache_base: vec![0; n],
            toks: Vec::new(),
            capture_layers: Vec::new(),
            pending_feats: Vec::new(),
            dev: None,
            gpu_layers: 0,
            placement_rt: None,
            #[cfg(test)]
            migration_fault: None,
            cfg,
        };
        if let Some(d) = crate::deepseek::mat::dev::get() {
            let d = d.lock().unwrap();
            m.dev = MuseDev::new(&d, &m.cfg, &layer_refs(&m.layers), &m.out_w, &m.out_norm, chunk);
            if let Some(md) = &m.dev {
                m.gpu_layers = md.gpu_layers();
                crate::say!("Muse Glimmer GPU attention enabled: {}", md.summary());
            } else {
                crate::say!("attention runs on the CPU: not every layer is in VRAM, or the backend has no kernels for it");
            }
        }
        Ok(m)
    }

    /// Construct `MuseModel` using the shared `gpu_arena` complete-layer placement planner.
    pub fn new_with_controls(g: &'a Gguf, controls: &PlacementControls) -> Result<Self> {
        let cfg = MuseConfig::from_gguf(g)?;
        let chunk = prompt_chunk();
        let scr_bytes = super::dev::scratch_bytes(&cfg, chunk);
        let resolved_strat = controls.resolved_strategy();

        // Probe GPU device 0 whenever GPU layers or GPU output head may be used.
        let need_gpu_probe = resolved_strat != PlacementStrategy::Cpu
            || controls.resolved_output_head() == OutputHeadPolicy::Gpu;
        let dev_cap = if !need_gpu_probe {
            None
        } else if let Some(dev_mtx) = crate::deepseek::mat::dev::get() {
            let d = dev_mtx.lock().unwrap();
            let supports = cfg.head_dim == 128
                && d.parts.first().is_some_and(|p| p.be.has_rope_pairs())
                && !std::env::var("STRATA_MUSE_DEV").is_ok_and(|v| v == "0");
            if supports && controls.gpu_layers != Some(0) {
                d.reserve_scratch_on(0, scr_bytes);
            }
            d.part_capability(0, supports)
        } else {
            None
        };

        let desc = build_muse_placement_desc_from_gguf(&cfg, g, chunk, dev_cap.as_ref())?;
        let (req, mut plan) = select_adaptive_placement(&desc, dev_cap.as_ref(), controls)?;

        // Load layers 0..plan.gpu_layers on GPU part 0, and layers plan.gpu_layers..n_layer strictly on host.
        let mut layers = Vec::with_capacity(cfg.n_layer);
        let mut actual_gpu_layers = plan.gpu_layers;
        for il in 0..cfg.n_layer {
            let on_gpu = il < actual_gpu_layers;
            let v = |n: &str| vec_f32(g, &format!("blk.{il}.{n}"));
            let load_layer_mats = |use_gpu: bool| -> Result<[Mat<'a>; 8]> {
                let names = [
                    "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight",
                    "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                ];
                let mut out = Vec::with_capacity(8);
                for n in names {
                    let full = format!("blk.{il}.{n}");
                    let m = if use_gpu {
                        Mat::load_on(g, &full, 0).with_context(|| full)?
                    } else {
                        Mat::load_host(g, &full).with_context(|| full)?
                    };
                    out.push(m);
                }
                Ok(out.try_into().ok().unwrap())
            };

            let mats = if on_gpu {
                let candidate = load_layer_mats(true)?;
                let all_resident = candidate.iter().all(|m| !m.host_only());
                if all_resident {
                    candidate
                } else {
                    // Roll back any partially uploaded matrices of layer `il` to preserve complete-layer boundary.
                    if let Some(dev_mtx) = crate::deepseek::mat::dev::get() {
                        let mut d = dev_mtx.lock().unwrap();
                        for m in candidate.iter().rev() {
                            if let Some(id) = m.gpu {
                                let _ = d.unload_dense_mat(m.data, id);
                            }
                        }
                    }
                    ensure!(
                        !req.require_full_gpu && !req.strict_manual,
                        "Muse Glimmer GPU upload failed at layer {il} for required GPU placement"
                    );
                    actual_gpu_layers = il;
                    load_layer_mats(false)?
                }
            } else {
                load_layer_mats(false)?
            };

            let [wq, wk, wv, wgate, wo, ffn_gate, ffn_up, ffn_down] = mats;
            layers.push(Layer {
                attn_norm: v("attn_norm.weight")?,
                wq,
                wk,
                wv,
                wgate,
                wo,
                q_norm: v("attn_q_norm.weight")?,
                k_norm: v("attn_k_norm.weight")?,
                post_attn_norm: v("post_attention_norm.weight")?,
                ffn_norm: v("ffn_norm.weight")?,
                ffn_gate,
                ffn_up,
                ffn_down,
                post_ffw_norm: v("post_ffw_norm.weight")?,
            });
        }

        let want_gpu_head = plan.head_device.is_gpu();
        let mut out_w = if want_gpu_head {
            let loaded = Mat::load_on(g, "output.weight", 0)?;
            if loaded.host_only() {
                ensure!(
                    !req.require_full_gpu && req.output_head_policy != OutputHeadPolicy::Gpu,
                    "Muse Glimmer output.weight failed to upload for required GPU head placement"
                );
                Mat::load_host(g, "output.weight")?
            } else {
                loaded
            }
        } else {
            Mat::load_host(g, "output.weight")?
        };
        let out_norm = vec_f32(g, "output_norm.weight")?;

        // Build `MuseDev` whenever GPU transformer layers OR GPU output head are active.
        let mut dev_engine = None;
        if (actual_gpu_layers > 0 || !out_w.host_only())
            && let Some(dev_mtx) = crate::deepseek::mat::dev::get()
        {
            let d = dev_mtx.lock().unwrap();
            let head_spec = (!out_w.host_only()).then_some((&out_w, out_norm.as_slice()));
            dev_engine = MuseDev::new_prefix(
                &d,
                &cfg,
                &layer_refs(&layers),
                actual_gpu_layers,
                head_spec,
                chunk,
            );
        }

        if (actual_gpu_layers > 0 || !out_w.host_only()) && dev_engine.is_none() {
            // Cleanly unload any uploaded matrices and fall back to CPU-only (unless strict/FullGpu/mandatory GPU head).
            if let Some(dev_mtx) = crate::deepseek::mat::dev::get() {
                let mut d = dev_mtx.lock().unwrap();
                if let Some(id) = out_w.gpu.take() {
                    let _ = d.unload_dense_mat(out_w.data, id);
                }
                for il in (0..actual_gpu_layers).rev() {
                    for m in layers[il].mats_mut().into_iter().rev() {
                        if let Some(id) = m.gpu.take() {
                            let _ = d.unload_dense_mat(m.data, id);
                        }
                    }
                }
            }
            ensure!(
                !req.require_full_gpu
                    && !req.strict_manual
                    && req.output_head_policy != OutputHeadPolicy::Gpu,
                "MuseDev initialization failed for required GPU placement ({actual_gpu_layers} GPU layers, head_gpu={want_gpu_head})"
            );
            actual_gpu_layers = 0;
        }

        // Reconcile plan if runtime clamped `actual_gpu_layers` or head residency.
        let actual_gpu_head = dev_engine.as_ref().is_some_and(MuseDev::has_gpu_head);
        if actual_gpu_layers != plan.gpu_layers || actual_gpu_head != plan.head_device.is_gpu() {
            if let Some(dc) = &dev_cap {
                if let Ok(mut adjusted) = crate::gpu_arena::evaluate_prefix_placement(
                    &desc,
                    dc,
                    &req,
                    actual_gpu_layers,
                    actual_gpu_head,
                ) {
                    adjusted.fallback_reason = Some(format!(
                        "runtime clamped placement from {} to {} GPU layers",
                        plan.gpu_layers, actual_gpu_layers
                    ));
                    plan = adjusted;
                }
            }
        }

        let (total_vram, free_vram, uma) = dev_cap.as_ref().map_or(
            (0, 0, true),
            |dc| (dc.total_bytes, dc.free_bytes, dc.uma),
        );
        let mut ledger = DeviceLedger::new(
            total_vram,
            free_vram,
            plan.effective_reserve_bytes,
            uma,
            StorageStrategy::Contiguous,
        );
        sync_ledger_to_plan(&mut ledger, &plan);
        let tracked_bytes = crate::deepseek::mat::dev::opened()
            .map(|dm| dm.lock().unwrap().bytes())
            .filter(|_| actual_gpu_layers > 0 || actual_gpu_head);
        let diag = PlacementDiagnostics::from_plan(
            ARCH,
            resolved_strat,
            dev_cap.as_ref(),
            &plan,
            tracked_bytes,
        );

        if let Some(md) = &dev_engine {
            if actual_gpu_layers == cfg.n_layer && md.has_gpu_head() {
                crate::say!("Muse Glimmer GPU attention enabled: {}", md.summary());
            } else {
                crate::say!(
                    "Muse Glimmer mixed GPU/CPU execution enabled: {}/{} layers on GPU ({}), {} layers on CPU, output_head={}",
                    actual_gpu_layers,
                    cfg.n_layer,
                    md.summary(),
                    cfg.n_layer - actual_gpu_layers,
                    if md.has_gpu_head() { "gpu" } else { "cpu" }
                );
            }
        } else {
            crate::say!(
                "Muse Glimmer CPU-only execution enabled: 0/{} layers on GPU, output_head=cpu",
                cfg.n_layer
            );
        }
        if controls.diagnostics {
            crate::say!("{}", diag.summary_line());
        } else {
            crate::detail!("{}", diag.summary_line());
        }

        let n = cfg.n_layer;
        Ok(Self {
            tok_embd: Mat::load_host(g, "token_embd.weight")?,
            out_norm,
            out_w,
            layers,
            k_cache: (0..n).map(|_| Vec::new()).collect(),
            v_cache: (0..n).map(|_| Vec::new()).collect(),
            cache_base: vec![0; n],
            toks: Vec::new(),
            capture_layers: Vec::new(),
            pending_feats: Vec::new(),
            dev: dev_engine,
            gpu_layers: actual_gpu_layers,
            placement_rt: Some(MusePlacementRuntime {
                desc,
                dev_cap,
                controls: controls.clone(),
                req,
                plan,
                ledger,
                hysteresis: MigrationHysteresis::default(),
                diag,
                history: Vec::new(),
                poisoned: false,
                chunk,
            }),
            #[cfg(test)]
            migration_fault: None,
            cfg,
        })
    }

    pub fn gpu_layers(&self) -> usize {
        self.gpu_layers
    }

    pub fn cpu_layers(&self) -> usize {
        self.cfg.n_layer.saturating_sub(self.gpu_layers)
    }

    pub fn head_on_gpu(&self) -> bool {
        self.dev.as_ref().is_some_and(MuseDev::has_gpu_head)
    }

    pub fn execution_mode(&self) -> ExecutionMode {
        let head_gpu = self.head_on_gpu();
        if self.gpu_layers == 0 && !head_gpu {
            ExecutionMode::CpuOnly
        } else if self.gpu_layers == self.cfg.n_layer && head_gpu {
            ExecutionMode::FullGpu
        } else {
            ExecutionMode::MixedCpuGpu
        }
    }

    pub fn placement_diagnostics(&self) -> Option<&PlacementDiagnostics> {
        self.placement_rt.as_ref().map(|rt| &rt.diag)
    }

    pub fn placement_ledger(&self) -> Option<&DeviceLedger> {
        self.placement_rt.as_ref().map(|rt| &rt.ledger)
    }

    pub fn migration_history(&self) -> &[MigrationRecord] {
        self.placement_rt
            .as_ref()
            .map_or(&[], |rt| rt.history.as_slice())
    }

    pub fn is_poisoned(&self) -> bool {
        self.placement_rt.as_ref().is_some_and(|rt| rt.poisoned)
    }

    /// Ensure `placement_rt` is initialized so explicit migration calls work even on models
    /// originally constructed via `MuseModel::new` without CLI placement flags.
    fn ensure_placement_rt(&mut self) -> Result<(), MigrationError> {
        if self.placement_rt.is_some() {
            return Ok(());
        }
        let chunk = prompt_chunk();
        let scr_bytes = super::dev::scratch_bytes(&self.cfg, chunk);
        let dev_cap = if let Some(dev_mtx) = crate::deepseek::mat::dev::get() {
            let d = dev_mtx.lock().unwrap();
            let supports = self.cfg.head_dim == 128
                && d.parts.first().is_some_and(|p| p.be.has_rope_pairs())
                && !std::env::var("STRATA_MUSE_DEV").is_ok_and(|v| v == "0");
            if supports {
                d.reserve_scratch_on(0, scr_bytes);
            }
            d.part_capability(0, supports)
        } else {
            None
        };
        let desc = build_muse_placement_desc_from_loaded(
            &self.cfg,
            &self.layers,
            &self.out_w,
            chunk,
            dev_cap.as_ref(),
        );
        let controls = PlacementControls {
            strategy: Some(PlacementStrategy::Mixed),
            gpu_layers: Some(self.gpu_layers),
            gpu_budget_bytes: None,
            output_head: None,
            diagnostics: false,
        };
        let req = PlacementRequest::adaptive_default();
        let dummy_cpu = DeviceCapabilityDesc {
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
        let d_ref = dev_cap.as_ref().unwrap_or(&dummy_cpu);
        let head_gpu = self.dev.as_ref().is_some_and(MuseDev::has_gpu_head);
        let plan = crate::gpu_arena::evaluate_prefix_placement(
            &desc,
            d_ref,
            &req,
            self.gpu_layers,
            head_gpu,
        )
        .map_err(|e| MigrationError::RejectedBeforeMutation {
            step: MigrationStep::CalculatePlacement,
            reason: e.to_string(),
        })?;
        let mut ledger = DeviceLedger::new(
            d_ref.total_bytes,
            d_ref.free_bytes,
            plan.effective_reserve_bytes,
            d_ref.uma,
            StorageStrategy::Contiguous,
        );
        sync_ledger_to_plan(&mut ledger, &plan);
        let tracked = crate::deepseek::mat::dev::opened()
            .map(|dm| dm.lock().unwrap().bytes())
            .filter(|_| self.gpu_layers > 0);
        let diag = PlacementDiagnostics::from_plan(
            ARCH,
            PlacementStrategy::Mixed,
            dev_cap.as_ref(),
            &plan,
            tracked,
        );
        self.placement_rt = Some(MusePlacementRuntime {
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
            chunk,
        });
        Ok(())
    }

    /// Explicitly migrate the GPU/CPU complete-layer boundary to `target_gpu_layers` (`0..=cfg.n_layer`),
    /// preserving active KV history across all sliding-window and global layers via the 8-step
    /// transactional protocol.
    pub fn migrate_to_gpu_layers(
        &mut self,
        target_gpu_layers: usize,
    ) -> std::result::Result<MigrationRecord, MigrationError> {
        self.migrate_placement(Some(target_gpu_layers), None)
    }

    /// Explicitly migrate the output projection (`lm_head`) between CPU and GPU without changing
    /// the number of GPU-resident transformer layers.
    pub fn migrate_output_head(
        &mut self,
        head_on_gpu: bool,
    ) -> std::result::Result<MigrationRecord, MigrationError> {
        self.migrate_placement(Some(self.gpu_layers), Some(head_on_gpu))
    }

    /// Explicitly migrate both transformer layer boundary and output head residency transactionally.
    pub fn migrate_placement(
        &mut self,
        target_gpu_layers: Option<usize>,
        target_head_on_gpu: Option<bool>,
    ) -> std::result::Result<MigrationRecord, MigrationError> {
        self.ensure_placement_rt()?;
        let cur_head = self.head_on_gpu();
        self.execute_migration(
            target_gpu_layers,
            target_head_on_gpu,
            MigrationTrigger::ExplicitRequest,
        )
        .map(|opt| {
            opt.unwrap_or(MigrationRecord {
                trigger: MigrationTrigger::ExplicitRequest,
                direction: MigrationDirection::NoChange {
                    gpu_layers: self.gpu_layers,
                },
                from_gpu_layers: self.gpu_layers,
                to_gpu_layers: self.gpu_layers,
                from_head_on_gpu: cur_head,
                head_on_gpu: cur_head,
                head_changed: false,
                peak_reserved_bytes: 0,
                kv_transferred_bytes: 0,
                token_pos: self.toks.len(),
            })
        })
    }

    /// Update the artificial/effective GPU memory budget and rebalance layer residency when allowed
    /// by hysteresis (demotions execute immediately; promotions respect hysteresis cooldown).
    pub fn update_gpu_budget_bytes(
        &mut self,
        new_budget_bytes: Option<usize>,
        trigger: MigrationTrigger,
    ) -> std::result::Result<Option<MigrationRecord>, MigrationError> {
        self.ensure_placement_rt()?;
        {
            let rt = self.placement_rt.as_mut().unwrap();
            rt.controls.gpu_budget_bytes = new_budget_bytes;
            rt.req.artificial_budget_bytes = new_budget_bytes;
            rt.req.manual_gpu_layers = None;
            rt.req.strict_manual = false;
        }
        self.execute_migration(None, None, trigger)
    }

    fn execute_migration(
        &mut self,
        target_gpu_layers: Option<usize>,
        target_head_on_gpu: Option<bool>,
        trigger: MigrationTrigger,
    ) -> std::result::Result<Option<MigrationRecord>, MigrationError> {
        let chunk = self.placement_rt.as_ref().unwrap().chunk;
        let scr_bytes = super::dev::scratch_bytes(&self.cfg, chunk);

        if self.placement_rt.as_ref().unwrap().poisoned {
            return Err(MigrationError::RetainedPoisoned {
                step: MigrationStep::CalculatePlacement,
                retained_bytes: self
                    .placement_rt
                    .as_ref()
                    .unwrap()
                    .ledger
                    .retained_bytes(),
                reason: "model is halted after a prior unrecoverable synchronization failure"
                    .to_string(),
            });
        }

        // Refresh device capability if we are promoting from 0 GPU layers/CPU head where `Dev` was not yet probed.
        if self.placement_rt.as_ref().unwrap().dev_cap.is_none()
            && (target_gpu_layers != Some(0) || target_head_on_gpu == Some(true))
            && let Some(dev_mtx) = crate::deepseek::mat::dev::get()
        {
            let d = dev_mtx.lock().unwrap();
            let supports = self.cfg.head_dim == 128
                && d.parts.first().is_some_and(|p| p.be.has_rope_pairs())
                && !std::env::var("STRATA_MUSE_DEV").is_ok_and(|v| v == "0");
            if supports && target_gpu_layers != Some(0) {
                d.reserve_scratch_on(0, scr_bytes);
            }
            let cap = d.part_capability(0, supports);
            let desc = build_muse_placement_desc_from_loaded(
                &self.cfg,
                &self.layers,
                &self.out_w,
                chunk,
                cap.as_ref(),
            );
            let rt = self.placement_rt.as_mut().unwrap();
            if let Some(ref c) = cap {
                rt.ledger.total_vram_bytes = c.total_bytes;
                rt.ledger.free_at_open = c.free_bytes;
                rt.ledger.uma = c.uma;
            }
            rt.dev_cap = cap;
            rt.desc = desc;
        }

        let dummy_cpu = DeviceCapabilityDesc {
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

        // Check hysteresis before reserving if automatic/budget trigger.
        if target_gpu_layers.is_none() && target_head_on_gpu.is_none() {
            let rt = self.placement_rt.as_mut().unwrap();
            let d_ref = rt.dev_cap.as_ref().unwrap_or(&dummy_cpu);
            let candidate = crate::gpu_arena::plan_layer_placement(&rt.desc, Some(d_ref), &rt.req)
                .map_err(|e| MigrationError::RejectedBeforeMutation {
                    step: MigrationStep::CalculatePlacement,
                    reason: e.to_string(),
                })?;
            let allow = rt.hysteresis.should_migrate(&rt.plan, &candidate, trigger);
            rt.diag.hysteresis_suppressed = rt.hysteresis.suppressed_promotions;
            if !allow {
                return Ok(None);
            }
        }

        // Steps 1–3: Calculate replacement placement, validate peak memory, and reserve destination.
        let tx = {
            let rt = self.placement_rt.as_mut().unwrap();
            let d_ref = rt.dev_cap.as_ref().unwrap_or(&dummy_cpu);
            MigrationTransaction::begin_with_head(
                &rt.desc,
                d_ref,
                &rt.req,
                &rt.plan,
                &mut rt.ledger,
                target_gpu_layers,
                target_head_on_gpu,
                trigger,
            )?
        };

        let old_k = self.gpu_layers;
        let new_k = tx.replacement_plan.gpu_layers;
        let new_head_gpu = tx.replacement_plan.head_device.is_gpu();
        let old_head_gpu = self.dev.as_ref().is_some_and(MuseDev::has_gpu_head);

        if new_k == old_k && new_head_gpu == old_head_gpu {
            let rt = self.placement_rt.as_mut().unwrap();
            let (new_plan, _) = tx.commit(&mut rt.ledger, old_k, 0, self.toks.len());
            let tracked = crate::deepseek::mat::dev::opened()
                .map(|dm| dm.lock().unwrap().bytes())
                .filter(|_| new_k > 0 || new_head_gpu);
            rt.diag.update_from_plan(&new_plan, tracked);
            rt.plan = new_plan;
            return Ok(None);
        }

        let total_toks = self.toks.len();

        if new_k > old_k || (new_k == old_k && new_head_gpu && !old_head_gpu) {
            // === CPU -> GPU Promotion ===
            let Some(dev_mtx) = crate::deepseek::mat::dev::get() else {
                let rt = self.placement_rt.as_mut().unwrap();
                rt.diag.record_rollback();
                return Err(tx.rollback(
                    &mut rt.ledger,
                    MigrationStep::PrepareAllocations,
                    "no GPU backend open in Dev",
                    true,
                ));
            };
            let mut d = dev_mtx.lock().unwrap();
            d.reserve_scratch_on(0, scr_bytes);

            // Step 4a: Upload weights for `old_k..new_k` (and `out_w` if promoted to GPU head).
            // Track `(il, mat_idx, id)` for exact rollback on failure.
            let mut uploaded_log: Vec<(Option<usize>, usize, u32)> = Vec::new();
            let mut upload_err: Option<String> = None;

            'upload: for il in old_k..new_k {
                #[cfg(test)]
                if self.migration_fault == Some(MuseMigrationFault::WeightUpload(il)) {
                    upload_err = Some(format!(
                        "injected weight upload failure during promotion of layer {il}"
                    ));
                    break 'upload;
                }
                for (mi, m) in self.layers[il].mats_mut().into_iter().enumerate() {
                    if m.gpu.is_some() {
                        continue;
                    }
                    match d.upload_on_cached(0, m.data, m.ty, m.rows, m.cols, m.scale) {
                        Some(id) => {
                            let alloc_b = standalone_alloc_bytes(
                                if m.ty == GgmlType::F16 {
                                    m.data.len() * 2
                                } else {
                                    m.data.len()
                                },
                                d.parts[0].be.name(),
                            );
                            if let Err(e) = tx.record_alloc(
                                &mut self.placement_rt.as_mut().unwrap().ledger,
                                alloc_b,
                            ) {
                                m.gpu = Some(id);
                                uploaded_log.push((Some(il), mi, id));
                                upload_err = Some(e.to_string());
                                break 'upload;
                            }
                            m.gpu = Some(id);
                            uploaded_log.push((Some(il), mi, id));
                        }
                        None => {
                            upload_err = Some(format!(
                                "Dev::upload_on_cached failed for layer {il} matrix {mi}"
                            ));
                            break 'upload;
                        }
                    }
                }
            }

            if upload_err.is_none() && new_head_gpu && self.out_w.gpu.is_none() {
                match d.upload_on_cached(
                    0,
                    self.out_w.data,
                    self.out_w.ty,
                    self.out_w.rows,
                    self.out_w.cols,
                    self.out_w.scale,
                ) {
                    Some(id) => {
                        let alloc_b = standalone_alloc_bytes(
                            if self.out_w.ty == GgmlType::F16 {
                                self.out_w.data.len() * 2
                            } else {
                                self.out_w.data.len()
                            },
                            d.parts[0].be.name(),
                        );
                        if let Err(e) = tx.record_alloc(
                            &mut self.placement_rt.as_mut().unwrap().ledger,
                            alloc_b,
                        ) {
                            self.out_w.gpu = Some(id);
                            uploaded_log.push((None, 0, id));
                            upload_err = Some(e.to_string());
                        } else {
                            self.out_w.gpu = Some(id);
                            uploaded_log.push((None, 0, id));
                        }
                    }
                    None => {
                        upload_err = Some("Dev::upload_on_cached failed for output.weight".into());
                    }
                }
            }

            let rollback_uploaded =
                |layers: &mut [Layer<'a>], out_w: &mut Mat<'a>, d: &mut crate::deepseek::mat::dev::Dev, log: &[(Option<usize>, usize, u32)]| -> bool {
                    let mut sync_ok = d.parts.iter().all(|p| p.be.sync().is_ok());
                    if sync_ok {
                        for &(layer_opt, mi, id) in log.iter().rev() {
                            match layer_opt {
                                Some(il) => {
                                    let m = layers[il].mats_mut().into_iter().nth(mi).unwrap();
                                    if d.unload_dense_mat(m.data, id).is_ok() {
                                        m.gpu = None;
                                    } else {
                                        sync_ok = false;
                                        break;
                                    }
                                }
                                None => {
                                    if d.unload_dense_mat(out_w.data, id).is_ok() {
                                        out_w.gpu = None;
                                    } else {
                                        sync_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    sync_ok
                };

            if let Some(reason) = upload_err {
                let sync_ok =
                    rollback_uploaded(&mut self.layers, &mut self.out_w, &mut d, &uploaded_log);
                let rt = self.placement_rt.as_mut().unwrap();
                rt.diag.record_rollback();
                if !sync_ok {
                    rt.poisoned = true;
                }
                return Err(tx.rollback(
                    &mut rt.ledger,
                    MigrationStep::PrepareAllocations,
                    reason,
                    sync_ok,
                ));
            }

            // Steps 4b–6: Allocate norms/KV/head, transfer active KV rows, and synchronize.
            #[cfg(test)]
            let inject_kv = match self.migration_fault {
                Some(MuseMigrationFault::KvAlloc(il)) => Some(il),
                _ => None,
            };
            #[cfg(not(test))]
            let inject_kv = None;

            let prep_res = {
                let refs = layer_refs(&self.layers);
                let head_spec = new_head_gpu.then_some((&self.out_w, self.out_norm.as_slice()));
                MuseDev::prepare_promotion(
                    self.dev.as_ref(),
                    &d,
                    &self.cfg,
                    &refs,
                    old_k,
                    new_k,
                    head_spec,
                    chunk,
                    total_toks,
                    &self.cache_base,
                    &self.k_cache,
                    &self.v_cache,
                    inject_kv,
                )
            };

            let prep = match prep_res {
                Ok(p) => p,
                Err(e) => {
                    let sync_ok = rollback_uploaded(
                        &mut self.layers,
                        &mut self.out_w,
                        &mut d,
                        &uploaded_log,
                    );
                    let rt = self.placement_rt.as_mut().unwrap();
                    rt.diag.record_rollback();
                    if !sync_ok {
                        rt.poisoned = true;
                    }
                    return Err(tx.rollback(
                        &mut rt.ledger,
                        MigrationStep::TransferWeightsAndKv,
                        e.to_string(),
                        sync_ok,
                    ));
                }
            };

            if let Err(e) = tx.record_alloc(
                &mut self.placement_rt.as_mut().unwrap().ledger,
                prep.allocated_gpu_bytes,
            ) {
                drop(prep);
                let sync_ok =
                    rollback_uploaded(&mut self.layers, &mut self.out_w, &mut d, &uploaded_log);
                let rt = self.placement_rt.as_mut().unwrap();
                rt.diag.record_rollback();
                if !sync_ok {
                    rt.poisoned = true;
                }
                return Err(tx.rollback(
                    &mut rt.ledger,
                    MigrationStep::PrepareAllocations,
                    e.to_string(),
                    sync_ok,
                ));
            }

            #[cfg(test)]
            if self.migration_fault == Some(MuseMigrationFault::SyncFail) {
                self.migration_fault = None;
                let rt = self.placement_rt.as_mut().unwrap();
                rt.diag.record_rollback();
                rt.poisoned = true;
                return Err(tx.rollback(
                    &mut rt.ledger,
                    MigrationStep::Synchronize,
                    "injected synchronization failure during Muse promotion",
                    false,
                ));
            }

            let kv_bytes = prep.kv_transferred_bytes;

            // Step 7: Commit replacement execution state.
            match MuseDev::apply_promotion(self.dev.as_mut(), &d, &self.cfg, total_toks, prep) {
                Ok(Some(fresh_dev)) => self.dev = Some(fresh_dev),
                Ok(None) => {}
                Err(e) => {
                    // SWA shift dtod/sync failed during commit: mark poisoned so inconsistent state never runs.
                    let rt = self.placement_rt.as_mut().unwrap();
                    rt.diag.record_rollback();
                    rt.poisoned = true;
                    return Err(tx.rollback(
                        &mut rt.ledger,
                        MigrationStep::CommitState,
                        e.to_string(),
                        false,
                    ));
                }
            }

            // Step 8: Release previous CPU KV resources for promoted layers `old_k..new_k`.
            for il in old_k..new_k {
                self.k_cache[il] = Vec::new();
                self.v_cache[il] = Vec::new();
                self.cache_base[il] = 0;
            }
            self.gpu_layers = new_k;
            drop(d);

            let rt = self.placement_rt.as_mut().unwrap();
            let (new_plan, rec) = tx.commit(&mut rt.ledger, old_k, kv_bytes, total_toks);
            let tracked = crate::deepseek::mat::dev::opened()
                .map(|dm| dm.lock().unwrap().bytes())
                .filter(|_| new_k > 0);
            rt.hysteresis.note_migrated();
            rt.diag.record_migration(&rec);
            rt.diag.update_from_plan(&new_plan, tracked);
            if rt.controls.diagnostics {
                crate::say!("{}", rt.diag.summary_line());
            } else {
                crate::detail!("{}", rt.diag.summary_line());
            }
            rt.plan = new_plan;
            rt.history.push(rec.clone());
            Ok(Some(rec))
        } else {
            // === GPU -> CPU Demotion (`new_k <= old_k`) ===
            let Some(dev_mtx) = crate::deepseek::mat::dev::get() else {
                let rt = self.placement_rt.as_mut().unwrap();
                rt.diag.record_rollback();
                return Err(tx.rollback(
                    &mut rt.ledger,
                    MigrationStep::TransferWeightsAndKv,
                    "Dev closed while GPU layers were active",
                    true,
                ));
            };
            let mut d = dev_mtx.lock().unwrap();

            // Steps 4–6: Export active GPU F16 KV rows to staged F32 host vectors and sync BEFORE mutating state.
            let mut staged_cpu_kv: Vec<(usize, Vec<f32>, Vec<f32>)> =
                Vec::with_capacity(old_k - new_k);
            let mut kv_bytes = 0usize;
            if let Some(md) = &self.dev {
                for il in new_k..old_k {
                    match md.export_layer_kv_f32(&d, &self.cfg, il, total_toks) {
                        Ok((base, k_vec, v_vec)) => {
                            kv_bytes = kv_bytes
                                .saturating_add(k_vec.len() * 4)
                                .saturating_add(v_vec.len() * 4);
                            staged_cpu_kv.push((base, k_vec, v_vec));
                        }
                        Err(e) => {
                            let sync_ok = d.parts.iter().all(|p| p.be.sync().is_ok());
                            let rt = self.placement_rt.as_mut().unwrap();
                            rt.diag.record_rollback();
                            if !sync_ok {
                                rt.poisoned = true;
                            }
                            return Err(tx.rollback(
                                &mut rt.ledger,
                                MigrationStep::TransferWeightsAndKv,
                                e.to_string(),
                                sync_ok,
                            ));
                        }
                    }
                }
            }
            #[cfg(test)]
            if self.migration_fault == Some(MuseMigrationFault::SyncFail) {
                self.migration_fault = None;
                let rt = self.placement_rt.as_mut().unwrap();
                rt.diag.record_rollback();
                rt.poisoned = true;
                return Err(tx.rollback(
                    &mut rt.ledger,
                    MigrationStep::Synchronize,
                    "injected synchronization failure during Muse demotion",
                    false,
                ));
            }
            if let Err(e) = d.parts.iter().try_for_each(|p| p.be.sync()) {
                let rt = self.placement_rt.as_mut().unwrap();
                rt.diag.record_rollback();
                rt.poisoned = true;
                return Err(tx.rollback(
                    &mut rt.ledger,
                    MigrationStep::Synchronize,
                    e.to_string(),
                    false,
                ));
            }

            // Step 7: Commit demoted CPU KV caches and shrink/drop `MuseDev`.
            for (offset, (base, k_vec, v_vec)) in staged_cpu_kv.into_iter().enumerate() {
                let il = new_k + offset;
                self.cache_base[il] = base;
                self.k_cache[il] = k_vec;
                self.v_cache[il] = v_vec;
            }
            if new_k == 0 && !new_head_gpu {
                self.dev = None;
            } else if let Some(md) = &mut self.dev {
                md.demote_to(new_k, new_head_gpu);
            }
            self.gpu_layers = new_k;

            // Step 8: Release demoted GPU weight allocations safely (reverse order pops `Part.ts` tail cleanly).
            let mut release_err: Option<String> = None;
            if !new_head_gpu
                && let Some(id) = self.out_w.gpu
            {
                match d.unload_dense_mat(self.out_w.data, id) {
                    Ok(_) => self.out_w.gpu = None,
                    Err(e) => release_err = Some(format!("failed to release output.weight: {e:#}")),
                }
            }
            if release_err.is_none() {
                'release: for il in (new_k..old_k).rev() {
                    for m in self.layers[il].mats_mut().into_iter().rev() {
                        if let Some(id) = m.gpu {
                            match d.unload_dense_mat(m.data, id) {
                                Ok(_) => m.gpu = None,
                                Err(e) => {
                                    release_err = Some(format!("failed to release layer {il} matrix: {e:#}"));
                                    break 'release;
                                }
                            }
                        }
                    }
                }
            }
            drop(d);
            if let Some(reason) = release_err {
                let rt = self.placement_rt.as_mut().unwrap();
                rt.diag.record_rollback();
                rt.poisoned = true;
                return Err(tx.rollback(
                    &mut rt.ledger,
                    MigrationStep::ReleasePrevious,
                    reason,
                    false,
                ));
            }

            let rt = self.placement_rt.as_mut().unwrap();
            let (new_plan, rec) = tx.commit(&mut rt.ledger, old_k, kv_bytes, total_toks);
            let tracked = crate::deepseek::mat::dev::opened()
                .map(|dm| dm.lock().unwrap().bytes());
            rt.hysteresis.note_migrated();
            rt.diag.record_migration(&rec);
            rt.diag.update_from_plan(&new_plan, tracked);
            if rt.controls.diagnostics {
                crate::say!("{}", rt.diag.summary_line());
            } else {
                crate::detail!("{}", rt.diag.summary_line());
            }
            rt.plan = new_plan;
            rt.history.push(rec.clone());
            Ok(Some(rec))
        }
    }

    pub fn set_capture_layers(&mut self, layers: Vec<usize>) {
        self.capture_layers = layers;
        self.pending_feats.clear();
    }

    pub fn take_pending_feats(&mut self) -> Vec<Vec<f32>> { std::mem::take(&mut self.pending_feats) }

    /// Raw token embedding (DFlash's anchor token; the target's embedding norm is not applied here).
    pub fn embed_tok(&self, tok: u32, out: &mut [f32]) {
        self.tok_embd.row_into(tok as usize, out);
    }

    /// Target lm_head rows without the logit scale / softcap (DFlash selector input).
    pub fn lm_head_rows(&self, xs: &[&[f32]]) -> Vec<f32> { matvec_rows(&self.out_w, xs) }

    pub fn reset(&mut self) {
        for k in &mut self.k_cache { k.clear(); }
        for v in &mut self.v_cache { v.clear(); }
        self.cache_base.fill(0);
        self.toks.clear();
        self.pending_feats.clear();
        if let (Some(m), Some(d)) = (&mut self.dev, crate::deepseek::mat::dev::get()) {
            m.reset(&d.lock().unwrap(), &self.cfg);
        }
    }

    /// Whether the live KV cache holds every row needed to rewind cleanly to `keep` tokens
    /// across BOTH GPU-prefix SWA layers (`0..gpu_layers`) and CPU-tail SWA layers (`gpu_layers..n_layer`).
    pub fn can_rewind(&self, keep: usize) -> bool {
        if keep == 0 || keep > self.toks.len() { return false; }
        let gpu_ok = if let Some(dev) = &self.dev {
            let any_gpu_swa = self.cfg.swa[..self.gpu_layers].iter().any(|&w| w);
            let base = dev.swa_base();
            !any_gpu_swa || base == 0 || keep >= base.saturating_add(self.cfg.window)
        } else {
            true
        };
        let cpu_ok = self.cfg.swa[self.gpu_layers..]
            .iter()
            .zip(&self.cache_base[self.gpu_layers..])
            .all(|(&swa, &b)| !swa || b == 0 || keep >= b.saturating_add(self.cfg.window));
        gpu_ok && cpu_ok
    }

    /// Rewind the KV cache to `keep` tokens when SWA invariants hold; otherwise reset completely and return false.
    pub fn rewind(&mut self, keep: usize) -> bool {
        if !self.can_rewind(keep) {
            self.reset();
            return false;
        }
        self.toks.truncate(keep);
        self.pending_feats.clear();
        let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
        for il in self.gpu_layers..self.cfg.n_layer {
            let rows = keep - self.cache_base[il];
            self.k_cache[il].truncate(rows * kvw);
            self.v_cache[il].truncate(rows * kvw);
        }
        true
    }

    /// Reuse as much of the cached token prefix as safely possible for `ids`, returning the number of cached tokens kept.
    /// Always leaves at least 1 token in `ids[keep..]` so the caller can compute next-token logits.
    pub fn reuse_prefix(&mut self, ids: &[u32], allow_rewind: bool) -> usize {
        if !self.toks.is_empty() && self.toks.len() < ids.len() && ids.starts_with(&self.toks) {
            return self.toks.len();
        }
        if allow_rewind {
            let limit = ids.len().saturating_sub(1);
            let lcp = self.toks.iter().zip(ids.iter().take(limit)).take_while(|(a, b)| a == b).count();
            if lcp > 0 && self.rewind(lcp) {
                return lcp;
            }
        }
        self.reset();
        0
    }

    fn attention(&self, il: usize, q: &[f32], p0: usize, nt: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let (nh, nkv, hd) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let qw = nh * hd;
        let kvw = nkv * hd;
        let rep = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let ck = &self.k_cache[il];
        let cv = &self.v_cache[il];
        let base = self.cache_base[il];
        let swa = cfg.swa[il];
        let window = cfg.window;
        let mut o = vec![0f32; nt * qw];
        let nq = heads_per_task(rep, nt * nkv, rayon::current_num_threads());
        o.par_chunks_mut(nq * hd).enumerate().for_each(|(g, og)| {
            let (t, h0) = (g / (nh / nq), g % (nh / nq) * nq);
            let kvh = h0 / rep;
            let pos = p0 + t;
            let lo = if swa { (pos + 1).saturating_sub(window).max(base) } else { base };
            let np = pos + 1 - lo;
            let mut sc = vec![0f32; nq * np];
            for i in 0..np {
                let off = (lo - base + i) * kvw + kvh * hd;
                let kp = &ck[off..off + hd];
                for r in 0..nq {
                    let qh = &q[(t * nh + h0 + r) * hd..(t * nh + h0 + r + 1) * hd];
                    sc[r * np + i] = crate::weights::dot(qh, kp) * scale;
                }
            }
            for s in sc.chunks_exact_mut(np) {
                let mx = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0f32;
                for v in s.iter_mut() { *v = (*v - mx).exp(); sum += *v; }
                for v in s.iter_mut() { *v /= sum; }
            }
            for i in 0..np {
                let off = (lo - base + i) * kvw + kvh * hd;
                let vp = &cv[off..off + hd];
                for (r, oh) in og.chunks_exact_mut(hd).enumerate() {
                    let w = sc[r * np + i];
                    for (a, b) in oh.iter_mut().zip(vp) { *a += w * b; }
                }
            }
        });
        o
    }

    fn logits_for(&mut self, x: &[f32], rows: &[usize]) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        if let (Some(md), Some(dev_mtx)) = (&self.dev, crate::deepseek::mat::dev::get())
            && md.has_gpu_head()
        {
            let d = dev_mtx.lock().unwrap();
            let raw = md
                .project_host_hidden(&d, cfg, &self.out_w, x, rows)
                .unwrap_or_else(|e| panic!("Muse Glimmer GPU output head projection failed: {e:#}"));
            if let Some(rt) = &mut self.placement_rt {
                rt.diag.record_head_hidden_transfer(rows.len() * n * std::mem::size_of::<f32>());
                rt.diag.record_logits_readback(raw.len() * std::mem::size_of::<f32>());
            }
            return self.cap_logits(&raw);
        }
        let mut h = vec![0f32; rows.len() * n];
        let mut tmp = vec![0f32; n];
        for (i, &t) in rows.iter().enumerate() {
            rms_norm_w(&x[t * n..(t + 1) * n], &self.out_norm, cfg.eps, &mut tmp);
            h[i * n..(i + 1) * n].copy_from_slice(&tmp);
        }
        let [raw] = project([self.out_w], &h, rows.len(), rows.len() > 1);
        self.cap_logits(&raw)
    }

    /// The head's rows scaled and soft-capped.
    fn cap_logits(&self, raw: &[f32]) -> Vec<Vec<f32>> {
        let (nv, cap, scale) = (self.out_w.rows, self.cfg.softcap, self.cfg.logit_scale);
        raw.par_chunks_exact(nv).map(|row| {
            let mut v: Vec<f32> = row.iter().map(|&x| x * scale).collect();
            if cap > 0.0 { for x in &mut v { *x = cap * (*x / cap).tanh(); } }
            v
        }).collect()
    }

    /// Controlled error check for callers wanting a non-panicking `Result` step interface.
    /// Propagates unrecoverable `RetainedPoisoned` errors from adaptive rebalancing while allowing
    /// recoverable migration rejections/rollbacks to continue inference on the valid prior state.
    pub fn try_step(&mut self, tok: u32) -> Result<Vec<f32>> {
        ensure!(
            !self.is_poisoned(),
            "MuseModel execution halted after unrecoverable device synchronization failure during layer migration"
        );
        let out = self.forward_seq(&[(tok, None)], Want::Last);
        self.finish_adaptive_boundary()?;
        Ok(out.into_iter().next().unwrap_or_default())
    }

    /// Eligible unconstrained greedy decode step using reduced-readback GPU argmax (4 B D2H)
    /// when a GPU output head is active, `capture_layers` is empty, and `logit_scale > 0`.
    /// Falls back automatically to `try_step` + CPU argmax otherwise.
    pub fn try_step_greedy(&mut self, tok: u32) -> Result<u32> {
        ensure!(
            !self.is_poisoned(),
            "MuseModel execution halted after unrecoverable device synchronization failure during layer migration"
        );
        let can_gpu_argmax = self.head_on_gpu()
            && self.capture_layers.is_empty()
            && self.cfg.logit_scale > 0.0;
        if !can_gpu_argmax {
            let logits = self.try_step(tok)?;
            return Ok(crate::ops::argmax(&logits) as u32);
        }
        let n = self.cfg.n_embd;
        let eps = self.cfg.eps;
        let post_eps = self.cfg.post_eps;
        let n_layer = self.cfg.n_layer;
        let p0 = self.toks.len();
        self.toks.push(tok);
        let mut raw = vec![0f32; n];
        let mut x = vec![0f32; n];
        self.tok_embd.row_into(tok as usize, &mut raw);
        rms_norm(&raw, eps, &mut x);

        let token_id = if self.gpu_layers == n_layer {
            let dev_mtx = crate::deepseek::mat::dev::get()
                .context("Dev unavailable for full-GPU greedy step")?;
            let d = dev_mtx.lock().unwrap();
            let refs = layer_refs(&self.layers);
            let md = self.dev.as_mut().context("MuseDev missing in FullGpu greedy step")?;
            let id = md.forward_greedy(&d, &self.cfg, &refs, &self.out_w, &x, p0)?;
            if let Some(rt) = &mut self.placement_rt {
                rt.diag.record_argmax_readback(std::mem::size_of::<u32>());
            }
            id
        } else {
            let cpu_start = self.gpu_layers;
            if cpu_start > 0 {
                let dev_mtx = crate::deepseek::mat::dev::get()
                    .context("Dev unavailable for mixed GPU prefix greedy step")?;
                let d = dev_mtx.lock().unwrap();
                let refs = layer_refs(&self.layers);
                let md = self.dev.as_mut().context("MuseDev missing in mixed greedy step")?;
                x = md.forward_prefix(&d, &self.cfg, &refs, &x, p0, 1, false, &[], |_, _| {})?;
                if let Some(rt) = &mut self.placement_rt {
                    rt.diag.record_handoff(n * std::mem::size_of::<f32>());
                }
            }
            let (nh, nkv, hd) = (self.cfg.n_head, self.cfg.n_head_kv, self.cfg.head_dim);
            let (qw, kvw) = (nh * hd, nkv * hd);
            let angles = rope_table(p0, 1, hd, self.cfg.rope_base);
            let mut tmp_n = vec![0f32; n];
            let mut tmp = vec![0f32; hd];
            for il in cpu_start..n_layer {
                let l = &self.layers[il];
                let mut nrm = vec![0f32; n];
                rms_norm_w(&x, &l.attn_norm, eps, &mut nrm);
                let [mut q, mut k, v, mut gate] = project([l.wq, l.wk, l.wv, l.wgate], &nrm, 1, false);
                let roped = self.cfg.rope[il];
                for h in q[..qw].chunks_exact_mut(hd) {
                    rms_norm_w(h, &l.q_norm, eps, &mut tmp);
                    h.copy_from_slice(&tmp);
                    if roped { rotate(h, &angles); }
                }
                for h in k[..kvw].chunks_exact_mut(hd) {
                    rms_norm_w(h, &l.k_norm, eps, &mut tmp);
                    h.copy_from_slice(&tmp);
                    if roped { rotate(h, &angles); }
                }
                self.k_cache[il].extend_from_slice(&k);
                self.v_cache[il].extend_from_slice(&v);
                let mut att = self.attention(il, &q, p0, 1);
                for (a, g) in att.iter_mut().zip(&mut gate) { *a *= sigmoid(*g); }
                let [ao] = project([l.wo], &att, 1, false);
                let mut an = vec![0f32; n];
                rms_norm_w(&ao, &l.post_attn_norm, post_eps, &mut tmp_n);
                for j in 0..n { an[j] = tmp_n[j] + x[j]; }
                let mut fnrm = vec![0f32; n];
                rms_norm_w(&an, &l.ffn_norm, eps, &mut fnrm);
                let fd = ffn(l.ffn_gate, l.ffn_up, l.ffn_down, &fnrm, 1, false);
                let mut xn = vec![0f32; n];
                rms_norm_w(&fd, &l.post_ffw_norm, post_eps, &mut tmp_n);
                for j in 0..n { xn[j] = tmp_n[j] + an[j]; }
                x = xn;
            }
            self.trim_cache();
            let dev_mtx = crate::deepseek::mat::dev::get()
                .context("Dev unavailable for independent GPU head greedy step")?;
            let d = dev_mtx.lock().unwrap();
            let md = self.dev.as_ref().context("MuseDev missing for GPU head greedy step")?;
            let id = md.project_host_hidden_greedy(&d, &self.cfg, &self.out_w, &x)?;
            if let Some(rt) = &mut self.placement_rt {
                rt.diag.record_head_hidden_transfer(n * std::mem::size_of::<f32>());
                rt.diag.record_argmax_readback(std::mem::size_of::<u32>());
            }
            id
        };
        if let Some(rt) = &mut self.placement_rt {
            rt.hysteresis.tick_step();
        }
        self.finish_adaptive_boundary()?;
        Ok(token_id)
    }

    fn finish_adaptive_boundary(&mut self) -> Result<()> {
        match self.maybe_rebalance_adaptive() {
            Ok(_) => Ok(()),
            Err(err @ MigrationError::RetainedPoisoned { .. }) => Err(anyhow::Error::new(err)),
            Err(err) => {
                crate::detail!("Muse Glimmer adaptive rebalance skipped/rolled back: {err}");
                Ok(())
            }
        }
    }

    /// Forward `seq` tokens, appending their K/V rows (and captured layer features).
    fn forward_seq(&mut self, seq: &[(u32, Option<&[f32]>)], want: Want) -> Vec<Vec<f32>> {
        assert!(
            !self.is_poisoned(),
            "MuseModel execution halted after unrecoverable device synchronization failure during layer migration"
        );
        let nt = seq.len();
        if nt == 0 { return Vec::new(); }
        let cfg = &self.cfg;
        let n = cfg.n_embd;
        let verify = want == Want::All;
        let eps = cfg.eps;
        let post_eps = cfg.post_eps;
        let p0 = self.toks.len();
        for (id, _) in seq { self.toks.push(*id); }
        let capture = !self.capture_layers.is_empty();
        if capture { self.pending_feats.reserve(nt); }
        let mut chunk_feats: Vec<Vec<f32>> = if capture {
            (0..nt).map(|_| Vec::with_capacity(self.capture_layers.len() * n)).collect()
        } else { Vec::new() };

        // Input embeddings, then the norm over them (weightless RMS norm in the graph's `embd_norm`).
        let mut x = vec![0f32; nt * n];
        {
            let mut raw = vec![0f32; n];
            let mut normed = vec![0f32; n];
            for (t, (id, emb)) in seq.iter().enumerate() {
                if let Some(e) = emb {
                    assert_eq!(e.len(), n, "embedding width mismatch");
                    rms_norm(e, eps, &mut normed);
                } else {
                    self.tok_embd.row_into(*id as usize, &mut raw);
                    rms_norm(&raw, eps, &mut normed);
                }
                x[t * n..(t + 1) * n].copy_from_slice(&normed);
            }
        }

        // Case 1: Full GPU residency (`0..n_layer` + GPU output head).
        let full_gpu = self.gpu_layers == cfg.n_layer
            && self.dev.as_ref().is_some_and(MuseDev::has_gpu_head);
        if full_gpu {
            let m = self.dev.as_mut().unwrap();
            let d = crate::deepseek::mat::dev::get().expect("the device forward was built on it").lock().unwrap();
            let rows = match want { Want::None => 0..0, Want::Last => nt - 1..nt, Want::All => 0..nt };
            let raw = m.forward(&d, cfg, &layer_refs(&self.layers), &self.out_w, &x, p0, nt, verify, rows, &self.capture_layers, |f| {
                for (t, row) in f.chunks_exact(n).enumerate() { chunk_feats[t].extend_from_slice(row); }
            }).unwrap_or_else(|e| panic!("Muse Glimmer on the GPU, {nt} tokens at {p0}: {e:#}"));
            if capture { self.pending_feats.extend(chunk_feats); }
            if let Some(rt) = &mut self.placement_rt {
                rt.hysteresis.tick_step();
            }
            return self.cap_logits(&raw);
        }

        // Case 2: Mixed GPU prefix (`0..self.gpu_layers`) + explicit activation handoff to CPU tail.
        let cpu_start = self.gpu_layers;
        if cpu_start > 0 {
            let m = self.dev.as_mut().expect("gpu_layers > 0 requires MuseDev");
            let d = crate::deepseek::mat::dev::get().expect("the device forward was built on it").lock().unwrap();
            x = m.forward_prefix(&d, cfg, &layer_refs(&self.layers), &x, p0, nt, verify, &self.capture_layers, |_, f| {
                for (t, row) in f.chunks_exact(n).enumerate() { chunk_feats[t].extend_from_slice(row); }
            }).unwrap_or_else(|e| panic!("Muse Glimmer GPU prefix (0..{cpu_start}), {nt} tokens at {p0}: {e:#}"));
            if let Some(rt) = &mut self.placement_rt {
                rt.diag.record_handoff(nt * n * std::mem::size_of::<f32>());
            }
        }

        // Case 2b / Case 3: CPU tail (`cpu_start..cfg.n_layer`, or all `0..cfg.n_layer` when `cpu_start == 0`).
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let qw = nh * hd;
        let kvw = nkv * hd;
        let angles = if cpu_start < cfg.n_layer {
            rope_table(p0, nt, hd, cfg.rope_base)
        } else {
            Vec::new()
        };
        let mut tmp_n = vec![0f32; n];
        for il in cpu_start..cfg.n_layer {
            let l = &self.layers[il];
            // pre-attention norm
            let mut nrm = vec![0f32; nt * n];
            nrm.par_chunks_mut(n).zip(x.par_chunks(n)).for_each(|(o, xi)| rms_norm_w(xi, &l.attn_norm, eps, o));
            let [mut q, mut k, v, mut gate] = project([l.wq, l.wk, l.wv, l.wgate], &nrm, nt, verify);
            // Q/K norm per head, then NORM rope on local layers.
            let roped = cfg.rope[il];
            let mut tmp = vec![0f32; hd];
            for t in 0..nt {
                let row = &angles[t * (hd / 2)..(t + 1) * (hd / 2)];
                let qrow = &mut q[t * qw..(t + 1) * qw];
                for h in qrow.chunks_exact_mut(hd) {
                    rms_norm_w(h, &l.q_norm, eps, &mut tmp);
                    h.copy_from_slice(&tmp);
                    if roped { rotate(h, row); }
                }
                let krow = &mut k[t * kvw..(t + 1) * kvw];
                for h in krow.chunks_exact_mut(hd) {
                    rms_norm_w(h, &l.k_norm, eps, &mut tmp);
                    h.copy_from_slice(&tmp);
                    if roped { rotate(h, row); }
                }
            }
            self.k_cache[il].extend_from_slice(&k);
            self.v_cache[il].extend_from_slice(&v);
            let mut att = self.attention(il, &q, p0, nt);
            for (a, g) in att.iter_mut().zip(&mut gate) { *a *= sigmoid(*g); }
            let [ao] = project([l.wo], &att, nt, verify);
            // post-attention norm, then residual
            let mut an = vec![0f32; nt * n];
            for t in 0..nt {
                rms_norm_w(&ao[t * n..(t + 1) * n], &l.post_attn_norm, post_eps, &mut tmp_n);
                let dst = &mut an[t * n..(t + 1) * n];
                for j in 0..n { dst[j] = tmp_n[j] + x[t * n + j]; }
            }
            // pre-FFN norm
            let mut fnrm = vec![0f32; nt * n];
            fnrm.par_chunks_mut(n).zip(an.par_chunks(n)).for_each(|(o, xi)| rms_norm_w(xi, &l.ffn_norm, eps, o));
            let fd = ffn(l.ffn_gate, l.ffn_up, l.ffn_down, &fnrm, nt, verify);
            // post-FFN norm, then residual
            let mut xn = vec![0f32; nt * n];
            for t in 0..nt {
                rms_norm_w(&fd[t * n..(t + 1) * n], &l.post_ffw_norm, post_eps, &mut tmp_n);
                let dst = &mut xn[t * n..(t + 1) * n];
                for j in 0..n { dst[j] = tmp_n[j] + an[t * n + j]; }
            }
            x = xn;
            if capture && self.capture_layers.contains(&il) {
                for t in 0..nt { chunk_feats[t].extend_from_slice(&x[t * n..(t + 1) * n]); }
            }
        }
        if capture { self.pending_feats.extend(chunk_feats); }
        // A verification batch can roll back to the anchor. Trim only committed rows.
        if want != Want::All { self.trim_cache(); }
        if let Some(rt) = &mut self.placement_rt {
            rt.hysteresis.tick_step();
        }
        match want {
            Want::None => Vec::new(),
            Want::Last => self.logits_for(&x, &[nt - 1]),
            Want::All => self.logits_for(&x, &(0..nt).collect::<Vec<_>>()),
        }
    }

    fn trim_cache(&mut self) {
        if self.gpu_layers >= self.cfg.n_layer { return; }
        // Sliding-window CPU-tail layers only ever read the last `window` rows: trim in slack chunks so a
        // long context does not keep their whole K/V history (the global layers still need it).
        let cfg = &self.cfg;
        let kvw = cfg.n_head_kv * cfg.head_dim;
        let total = self.toks.len();
        for il in self.gpu_layers..cfg.n_layer {
            if !cfg.swa[il] || cfg.window == 0 { continue; }
            let rows = total - self.cache_base[il];
            if rows > cfg.window + 256 {
                let drop = rows - cfg.window;
                let cut = drop * kvw;
                for cache in [&mut self.k_cache[il], &mut self.v_cache[il]] {
                    let len = cache.len();
                    cache.copy_within(cut..len, 0);
                    cache.truncate(len - cut);
                }
                self.cache_base[il] += drop;
            }
        }
    }

    /// Safe-boundary adaptive rebalance hook for `PlacementStrategy::Adaptive`.
    /// Never runs per-token (gated by `MigrationHysteresis::cooldown_steps`) and never spawns
    /// background monitoring threads.
    pub fn maybe_rebalance_adaptive(
        &mut self,
    ) -> std::result::Result<Option<MigrationRecord>, MigrationError> {
        let should_check = self.placement_rt.as_ref().is_some_and(|rt| {
            !rt.poisoned
                && rt.controls.resolved_strategy() == PlacementStrategy::Adaptive
                && rt.controls.gpu_budget_bytes.is_none()
                && rt.hysteresis.cooldown_elapsed()
        });
        if !should_check {
            return Ok(None);
        }
        self.execute_migration(None, None, MigrationTrigger::BudgetUpdate)
    }

    pub fn step_opt(&mut self, tok: u32, want: bool) -> Vec<f32> {
        let out = self.forward_seq(&[(tok, None)], if want { Want::Last } else { Want::None });
        if let Some(rt) = self.placement_rt.as_mut() {
            rt.hysteresis.tick_step();
        }
        if let Err(err @ MigrationError::RetainedPoisoned { .. }) = self.maybe_rebalance_adaptive() {
            panic!("MuseModel halted after unrecoverable adaptive migration failure: {err}");
        }
        out.into_iter().next().unwrap_or_default()
    }

    pub fn step(&mut self, tok: u32) -> Vec<f32> { self.step_opt(tok, true) }

    pub fn step_embed(&mut self, tok: u32, emb: &[f32]) -> Vec<f32> {
        self.forward_seq(&[(tok, Some(emb))], Want::Last).into_iter().next().unwrap_or_default()
    }

    /// Feed a prompt (with optional projector embedding per token) and return the last token's logits.
    pub fn prefill_seq_with(&mut self, seq: &[(u32, Option<&[f32]>)], mut flush: impl FnMut(&mut Self)) -> Vec<f32> {
        let Some((last, head)) = seq.split_last() else { return Vec::new() };
        let chunk = prompt_chunk();
        for c in head.chunks(chunk) {
            if crate::serve::prefill_cancelled() { return vec![]; }
            self.forward_seq(c, Want::None);
            crate::term::prefilled(c.len());
            if !self.capture_layers.is_empty() { flush(self); }
        }
        let logits = self.forward_seq(std::slice::from_ref(last), Want::Last).into_iter().next().unwrap_or_default();
        if !self.capture_layers.is_empty() { flush(self); }
        if let Some(rt) = self.placement_rt.as_mut() {
            rt.hysteresis.tick_step();
        }
        if let Err(err @ MigrationError::RetainedPoisoned { .. }) = self.maybe_rebalance_adaptive() {
            panic!("MuseModel halted after unrecoverable adaptive migration failure: {err}");
        }
        logits
    }

    pub fn prefill_seq(&mut self, seq: &[(u32, Option<&[f32]>)]) -> Vec<f32> {
        self.prefill_seq_with(seq, |_| {})
    }

    pub fn prefill(&mut self, toks: &[u32]) -> Vec<f32> {
        let seq: Vec<(u32, Option<&[f32]>)> = toks.iter().map(|&t| (t, None)).collect();
        self.prefill_seq(&seq)
    }

    /// Verify `draft` tokens after `anchor` in one batched pass; returns accepted prefix and next logits.
    pub fn verify_greedy(&mut self, anchor: u32, draft: &[u32], eos: &[u32]) -> (Vec<u32>, Vec<f32>) {
        if draft.is_empty() { return (Vec::new(), self.step(anchor)); }
        let p0 = self.toks.len();
        let pf0 = self.pending_feats.len();
        let mut seq: Vec<(u32, Option<&[f32]>)> = Vec::with_capacity(1 + draft.len());
        seq.push((anchor, None));
        for &d in draft { seq.push((d, None)); }
        let mut logits = self.forward_seq(&seq, Want::All);
        let (accepted, next_idx) = greedy_accepted_prefix(draft, &mut logits, eos);
        if next_idx < draft.len() {
            let keep_len = p0 + next_idx + 1;
            self.toks.truncate(keep_len);
            if !self.capture_layers.is_empty() { self.pending_feats.truncate(pf0 + next_idx + 1); }
            let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
            // GPU prefix layers overwrite rows past `toks` on the next forward; truncate CPU tail layers `gpu_layers..n_layer`.
            for il in self.gpu_layers..self.cfg.n_layer {
                let base = self.cache_base[il];
                if keep_len <= base {
                    self.k_cache[il].clear();
                    self.v_cache[il].clear();
                    self.cache_base[il] = keep_len;
                } else {
                    let rows = keep_len - base;
                    self.k_cache[il].truncate(rows * kvw);
                    self.v_cache[il].truncate(rows * kvw);
                }
            }
        }
        self.trim_cache();
        (accepted, logits.swap_remove(next_idx))
    }

    #[cfg(test)]
    pub(super) fn set_migration_fault(&mut self, fault: Option<MuseMigrationFault>) {
        self.migration_fault = fault;
    }

    #[cfg(test)]
    pub(super) fn has_dev(&self) -> bool { self.dev.is_some() }

    #[cfg(test)]
    pub(super) fn debug_cpu_kv_state(&self) -> (&[usize], Vec<usize>, Vec<usize>) {
        (&self.cache_base, self.k_cache.iter().map(Vec::len).collect(), self.v_cache.iter().map(Vec::len).collect())
    }

    #[cfg(test)]
    pub(super) fn debug_perturb_v(&mut self, il: usize, row: usize, delta: f32) {
        let kvw = self.cfg.n_head_kv * self.cfg.head_dim;
        self.v_cache[il][row * kvw] += delta;
    }

    #[cfg(test)]
    pub(super) fn debug_dev_cache_state(&self) -> Option<(usize, Vec<usize>)> {
        self.dev.as_ref().map(MuseDev::debug_cache_state)
    }

    #[cfg(test)]
    pub(super) fn debug_layer_residency(&self) -> (Vec<bool>, bool) {
        let layer_gpu = self
            .layers
            .iter()
            .map(|l| l.mats().iter().all(|m| !m.host_only()))
            .collect();
        (layer_gpu, !self.out_w.host_only())
    }
}

/// Matches `draft` against greedy argmax predictions in `logits[0..draft.len()]`, stopping at the first mismatch or EOS.
fn greedy_accepted_prefix(draft: &[u32], logits: &mut [Vec<f32>], eos: &[u32]) -> (Vec<u32>, usize) {
    let mut accepted = Vec::with_capacity(draft.len());
    for (j, &d) in draft.iter().enumerate() {
        // Use the same tie break as ordinary Muse decoding (last maximum).
        let pred = crate::grammar::greedy(&mut None, &mut logits[j]);
        if pred == d && !eos.contains(&pred) {
            accepted.push(d);
        } else {
            return (accepted, j);
        }
    }
    (accepted, draft.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trailing_unit_dims_match_but_real_mismatches_fail() {
        use crate::gguf::logical_dims;
        assert!(super::shape_matches(&[64, 1], &[64, 1]));
        assert!(super::shape_matches(&[64, 1, 1, 1], &[64, 1]));
        assert!(!super::shape_matches(&[64], &[64, 1]));
        assert!(!super::shape_matches(&[64, 1, 2], &[64, 1]));
        // PyTorch-style 4-D storage of a matrix and a vector.
        assert_eq!(logical_dims(&[6656, 202048, 1, 1]), &[6656, 202048]);
        assert_eq!(logical_dims(&[6656, 1, 1, 1]), &[6656]);
        assert_eq!(logical_dims(&[6656, 202048]), &[6656, 202048]);
        assert_eq!(logical_dims(&[1, 1, 1, 1]), &[1]);
        // A real extra dimension is kept, so a mismatch is still detected.
        assert_eq!(logical_dims(&[6656, 202048, 2, 1]), &[6656, 202048, 2]);
        assert_ne!(logical_dims(&[6656, 202047, 1, 1]), &[6656, 202048][..]);
        assert_ne!(logical_dims(&[6656, 2, 1, 1]), &[6656][..]);
        // GPU upload treats padded matrices as matrices, but not 3-D expert tensors.
        assert!(crate::gguf::is_matrix(&[6656, 4096, 1, 1]));
        assert!(crate::gguf::is_matrix(&[6656, 1]));
        assert!(!crate::gguf::is_matrix(&[6656, 1, 1, 1]));
        assert!(!crate::gguf::is_matrix(&[256, 512, 8]));
    }

    /// One sliding-window layer of zero matrices with empty caches.
    fn test_model(n_head: usize, head_dim: usize, n_head_kv: usize, window: usize) -> MuseModel<'static> {
        let cfg = MuseConfig {
            n_layer: 1, n_ctx: 512, n_ctx_train: 512, n_embd: 8, n_ff: 8, n_head, n_head_kv,
            head_dim, n_vocab: 8, eps: 1e-5, post_eps: 1e-8, rope_base: 10000.0, window,
            swa: vec![true], rope: vec![true], softcap: 0.0, logit_scale: 1.0, n_expert: 0,
        };
        let mat = || Mat { data: &[0; 256], ty: crate::quant::GgmlType::F32, rows: 8, cols: 8,
                            cpu: true, gpu: None, scale: 1.0 };
        let norm = || vec![1.0; 8];
        let layer = Layer {
            attn_norm: norm(), wq: mat(), wk: mat(), wv: mat(), wgate: mat(), wo: mat(), q_norm: norm(),
            k_norm: norm(), post_attn_norm: norm(), ffn_norm: norm(), ffn_gate: mat(), ffn_up: mat(),
            ffn_down: mat(), post_ffw_norm: norm(),
        };
        MuseModel {
            cfg, tok_embd: mat(), out_norm: norm(), out_w: mat(), layers: vec![layer],
            k_cache: vec![vec![]], v_cache: vec![vec![]],
            cache_base: vec![0], toks: vec![], capture_layers: vec![0], pending_feats: vec![],
            dev: None, gpu_layers: 0, placement_rt: None, migration_fault: None,
        }
    }

    #[test]
    fn rejected_draft_keeps_the_window_at_the_trim_boundary() {
        let mut m = test_model(1, 8, 1, 8);
        // The anchor fits in the slack. Appending a draft would trigger a trim.
        let rows = m.cfg.window + 255;
        m.k_cache = vec![vec![1.0; rows * 8]];
        m.v_cache = vec![vec![2.0; rows * 8]];
        m.toks = vec![0; rows];
        let (accepted, _) = m.verify_greedy(0, &[1; 15], &[]);
        assert!(accepted.is_empty());
        assert_eq!(m.pending_feats.len(), 1);
        assert_eq!(m.toks.len(), rows + 1);
        assert_eq!(m.cache_base[0], 0);
        assert_eq!(m.k_cache[0].len(), (rows + 1) * 8);
        assert_eq!(m.v_cache[0].len(), (rows + 1) * 8);
        let (accepted, _) = m.verify_greedy(0, &[7; 15], &[]);
        assert_eq!(accepted, [7; 15]); // all logits tie
        assert_eq!(m.pending_feats.len(), 17);
        assert_eq!(m.cache_base[0], m.toks.len() - m.cfg.window);
        assert_eq!(m.k_cache[0].len(), m.cfg.window * 8);
    }

    #[test]
    fn heads_per_task_fills_the_pool_and_divides_the_group() {
        assert_eq!(heads_per_task(16, 2, 8), 4);
        assert_eq!(heads_per_task(16, 2, 16), 2);
        assert_eq!(heads_per_task(16, 2, 64), 1);
        assert_eq!(heads_per_task(16, 512, 16), 16);
        assert_eq!(heads_per_task(12, 2, 5), 4);
        assert_eq!(heads_per_task(1, 1, 8), 1);
    }

    #[test]
    fn attention_does_not_depend_on_the_thread_count() {
        let mut m = test_model(8, 8, 2, 12);
        let mut s = 1u32;
        let mut rnd = |n: usize| -> Vec<f32> {
            (0..n).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 16) as f32 / 32768.0 - 1.0 }).collect()
        };
        m.k_cache = vec![rnd(20 * 16)];
        m.v_cache = vec![rnd(20 * 16)];
        for (p0, nt) in [(19, 1), (17, 3)] {
            let q = rnd(nt * 64);
            let run = |threads| rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
                .install(|| m.attention(0, &q, p0, nt));
            let one = run(1);
            assert!(one.iter().any(|v| *v != 0.0));
            for threads in [3, 8, 32] { assert_eq!(one, run(threads), "{threads} threads"); }
        }
    }

    #[test]
    fn shared_angles_match_per_head_rope() {
        for p0 in [0, 2047, 1_048_570] {
            let table = rope_table(p0, 5, 128, 500000.0);
            for (t, angles) in table.chunks_exact(64).enumerate() {
                let mut h: Vec<f32> = (0..128).map(|i| (i as f32 - 40.0) / 17.0).collect();
                let mut expected = h.clone();
                crate::ops::rope_norm(&mut expected, 128, p0 + t, 500000.0);
                rotate(&mut h, angles);
                assert!(h.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn greedy_prefix_stops_at_first_mismatch() {
        let one_hot = |t: u32| { let mut v = vec![0f32; 8]; v[t as usize] = 1.0; v };
        let draft = [1, 2, 3];
        let (acc, idx) = greedy_accepted_prefix(&draft, &mut [one_hot(1), one_hot(4), one_hot(3), one_hot(5)], &[7]);
        assert_eq!((acc, idx), (vec![1], 1));
        let (acc, idx) = greedy_accepted_prefix(&draft, &mut [one_hot(1), one_hot(2), one_hot(3), one_hot(5)], &[7]);
        assert_eq!((acc, idx), (vec![1, 2, 3], 3));
    }

    #[test]
    fn reuse_prefix_rewinds_when_swa_base_allows_and_resets_otherwise() {
        // Case 1: base == 0 -> partial LCP rewind succeeds and truncates caches + toks.
        let mut m = test_model(1, 8, 1, 8);
        m.toks = vec![1, 2, 3, 4, 5, 6];
        m.k_cache = vec![vec![1.0; 6 * 8]];
        m.v_cache = vec![vec![2.0; 6 * 8]];
        assert_eq!(m.reuse_prefix(&[1, 2, 3, 9, 10], true), 3);
        assert_eq!(m.toks, vec![1, 2, 3]);
        assert_eq!(m.k_cache[0].len(), 3 * 8);
        assert_eq!(m.v_cache[0].len(), 3 * 8);

        // Case 2: exact retry (same length) leaves at least 1 token to forward (limit = ids.len() - 1).
        assert_eq!(m.reuse_prefix(&[1, 2, 3], true), 2);
        assert_eq!(m.toks, vec![1, 2]);
        assert_eq!(m.k_cache[0].len(), 2 * 8);

        // Case 3: lcp == 0 or empty ids -> full reset (base cleared).
        m.cache_base[0] = 4;
        assert_eq!(m.reuse_prefix(&[9, 10], true), 0);
        assert!(m.toks.is_empty());
        assert_eq!(m.cache_base[0], 0);
        assert_eq!(m.reuse_prefix(&[], true), 0);

        // Case 4: shifted SWA (base > 0): accept when lcp >= base + window, reject & reset when lcp < base + window.
        let mut m = test_model(1, 8, 1, 4);
        m.toks = (0..12).collect();
        m.cache_base[0] = 4; // rows 4..12 live in cache (8 rows); base + window == 8
        m.k_cache = vec![vec![1.0; 8 * 8]];
        m.v_cache = vec![vec![2.0; 8 * 8]];
        // lcp == 9 >= 8 -> accepted, 9 - 4 = 5 rows kept.
        let mut next: Vec<u32> = (0..9).collect();
        next.extend([99, 100]);
        assert_eq!(m.reuse_prefix(&next, true), 9);
        assert_eq!(m.toks.len(), 9);
        assert_eq!(m.cache_base[0], 4);
        assert_eq!(m.k_cache[0].len(), 5 * 8);

        // lcp == 7 < 8 (base + window) -> rejected, full reset.
        let mut bad: Vec<u32> = (0..7).collect();
        bad.extend([88, 89]);
        assert_eq!(m.reuse_prefix(&bad, true), 0);
        assert!(m.toks.is_empty());
        assert_eq!(m.cache_base[0], 0);
        assert!(m.k_cache[0].is_empty());

        // Case 5: allow_rewind == false (e.g. drafter attached) rejects partial LCP and resets.
        let mut m = test_model(1, 8, 1, 8);
        m.toks = vec![1, 2, 3, 4];
        m.k_cache = vec![vec![1.0; 4 * 8]];
        m.v_cache = vec![vec![2.0; 4 * 8]];
        assert_eq!(m.reuse_prefix(&[1, 2, 9, 10], false), 0);
        assert!(m.toks.is_empty());
    }
}
