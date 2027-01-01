//! GPU decode forward for the architectures in `config::arch`. Routed experts resident in the expert cache run on the GPU; the
//! rest run on the CPU (`cpu_moe`) while the GPU computes hits and the shared expert. Mirrors `model.rs`.

pub mod kvbits;
use crate::config::LayerKind;
use crate::cpu_worker::{CpuWorker, TMAX};

/// Slots that `step_rows` decodes in one forward (its graphs are keyed by up to this many slots); `TMAX` is the
/// wider limit of a multi-token verify.
pub const STEP_ROWS: usize = 4;
pub fn step_rows_max() -> usize {
    static N: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| std::env::var("STRATA_STEP_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(STEP_ROWS).clamp(1, TMAX - 1));
    *N
}
/// Lazily grown scratch that does not depend on the model's shapes: the CUDA gemmd slot (16 MiB) and split-K slot (16 MiB).
const LAZY_FIXED: usize = 32 << 20;

/// VRAM the expert slots leave beyond `--vram-margin` for scratch the backend allocates lazily after them: the fixed
/// slots plus the int8 activation buffer of `q8_x`, which holds `rows x cols x 11/8` bytes for the widest GEMM input
/// (the hyper-connection read of Qwen4-35B-A3B takes its `hc_n * n_embd` = 8192 columns: 44 MiB at a 4096-token chunk),
/// and the MoE gate's copy of the routed experts' input, `n_embd` columns.
fn prefill_gemm_cols(c: &crate::config::ModelConfig) -> [usize; 12] {
    let (df_fc, df_ne, df_q, df_ff) = c.dflash.as_ref().map_or((0, 0, 0, 0), |dc| {
        (dc.target_layer_ids.len() * c.n_embd, dc.n_embd, dc.n_head * dc.head_dim, dc.n_ff)
    });
    let eg_fc = if c.eagle3.is_some() { 3 * c.n_embd } else { 0 };
    [c.n_embd, c.hc_n * c.n_embd, c.n_head * c.head_dim, c.n_ff, c.n_ff_exp, c.n_ff_shexp, c.ssm_d_inner, df_fc, df_ne, df_q, df_ff, eg_fc]
}

fn lazy_scratch(c: &crate::config::ModelConfig, chunk_rows: usize) -> usize {
    let cols = prefill_gemm_cols(c).into_iter().max().unwrap_or(0);
    LAZY_FIXED + (chunk_rows * cols * 11).div_ceil(8) + (chunk_rows * c.n_embd * 11).div_ceil(8)
}

/// Bytes of the growable int8 activation scratch (`q8_x`) for a prefill chunk of `chunk_rows` tokens: the larger
/// of the widest dense GEMM input (including DFlash/EAGLE3 projections) and the MoE down projection.
fn q8_prefill_bytes(c: &crate::config::ModelConfig, chunk_rows: usize) -> usize {
    let q8 = |cols: usize| if cols.is_multiple_of(128) { cols + cols / 8 + cols / 4 } else { 0 };
    let dense = prefill_gemm_cols(c).into_iter().map(q8).max().unwrap_or(0);
    let moe_down = if c.is_moe() { c.n_expert_used * q8(c.n_ff_exp) } else { 0 };
    chunk_rows * dense.max(moe_down)
}

/// Shared backend-aware lazy activation/Q8 scratch reservation used by `GpuModel` load placement.
fn lazy_scratch_for_backend(gpu_name: &str, c: &crate::config::ModelConfig, chunk_rows: usize) -> usize {
    match gpu_name {
        "cuda" | "hip" => lazy_scratch(c, chunk_rows),
        "vulkan" => lazy_scratch(c, chunk_rows).saturating_sub(LAZY_FIXED / 2),
        _ => 0,
    }
}

/// Total VRAM bytes of one copy of recurrent/DeltaNet state (`conv` + `s`) for layers in `range`.
fn recurrent_state_bytes(c: &crate::config::ModelConfig, range: std::ops::Range<usize>) -> anyhow::Result<usize> {
    let delta_layers = c.layers[range].iter().filter(|&&k| k == LayerKind::Delta).count();
    let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
    let conv_elems = c.ssm_conv.saturating_sub(1) * channels;
    let state_elems = c.ssm_dt_rank * c.ssm_dv() * c.ssm_d_state;
    let per_delta = (conv_elems + state_elems) * std::mem::size_of::<f32>();
    delta_layers
        .checked_mul(per_delta)
        .context("recurrent state VRAM budget overflow")
}

/// Positions a slot's attention KV starts with when it grows on demand (`GpuModel::kv_need`).
const KV_START: usize = 512;
/// The start when the slots do not all fit at `KV_START`.
const KV_MIN: usize = 256;
/// Growth attempts at smaller sizes after a slot's K/V found no VRAM for the size it wanted (`GpuModel::kv_reserve`):
/// each halves the step from the cap it has. A prompt reserves its whole length at once, so without these a failure
/// at the reserve leaves the slot at `KV_START`, too small for a window.
const KV_LADDER: usize = 4;
/// A sliding K/V window drops rows in multiples of this, so a row has the alignment of its position to every period
/// the kernels index by: the QSA ring (32) and PLE ring (16), and the QSA mask words of 128 positions, which the
/// prefill attention reads per 32-key group (with 16-key tiles, HIP at head_dim 256, a tile at an odd 16 reads the
/// bits of the next 4 blocks; a drop of 32 moved where that lands and changed the output).
const KV_DROP_STEP: usize = 128;

/// The old buffers stay live until every replacement has been allocated.
fn kv_replacement_bytes(bytes: usize, cap: usize, new: usize) -> usize {
    bytes / cap * new
}

/// Aim to leave the full placement margin and 64 MiB slack after allocating the replacements.
fn kv_growth_shrink(need: usize, free: usize, vram_margin: usize) -> usize {
    crate::gpu_arena::DeviceBudget::reclaim_for_growth(need, free, vram_margin, 64 << 20)
}
use crate::backend::{att_gqa_min, ATT_SPLITS, Backend, Buf, GpuTensor};
use crate::expert_cache::ExpertCache;
use crate::model::Model;
use crate::ops::Sampler;
use crate::quant::GgmlType;
use anyhow::{bail, ensure, Context};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::Duration;

/// Hits and misses of one layer's routing read from the mailbox (a slot < 0 is an expert on the CPU). R1 prints
/// their sum per run; `record` and the hit rate use the same numbers.
fn tally(routing: &[(i32, f32, i32)]) -> (usize, usize) {
    let misses = routing.iter().filter(|x| x.2 < 0).count();
    (routing.len() - misses, misses)
}

/// The decode attention `gq_min` for `nt` tokens from position `pos`. The kernels pick the regime per token; when all
/// tokens fall on one side of ATT_GQA_MIN, i32::MAX (one head per block) or 0 (GQA) gives the same result and lets the
/// backend launch only the kernel that works.
fn gq_min(pos: usize, nt: usize) -> i32 {
    let m = att_gqa_min();
    if pos + nt < m as usize { i32::MAX } else if pos + 1 >= m as usize { 0 } else { m }
}

/// A growth of a slot's K/V that found no VRAM and left the slot as it was (`GpuModel::kv_resize`): the caller may
/// keep a sliding window of the rows the slot has instead (`GpuModel::kv_reserve`).
#[derive(Debug)]
struct KvNoRoom(String);
impl std::fmt::Display for KvNoRoom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { f.write_str(&self.0) }
}
impl std::error::Error for KvNoRoom {}

/// Tests: a growth of a slot's K/V past this many positions finds no VRAM (`GpuModel::kv_resize`).
#[cfg(test)]
static KV_FAIL_ABOVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// The narrower of two attention windows (0: none).
fn win_min(a: usize, b: usize) -> usize { if a == 0 || b == 0 { a.max(b) } else { a.min(b) } }

fn decode_needs_attq(input: crate::backend::GemvInput, ty: GgmlType, backend: &str, out_gemm: bool, rotated: bool) -> bool {
    // A zero result routes through mv instead of gemvq. CUDA's single-token BF16
    // gemv can then select STRATA_SK and change the reduction order.
    !out_gemm && !rotated && (input == crate::backend::GemvInput::Q8_32 || (ty == GgmlType::BF16 && backend == "cuda"))
}

use crate::gpu_arena::weights as arena;
mod adapters;
mod dense_stream;
mod dense_stream_runtime;
mod host_share;
pub mod pipe;
mod prefill;
pub mod pf_prof;
pub mod rpc;

pub use dense_stream::{
    CoordinatedPlacement, DensePlacementPlan, DenseStreamBudget, DenseStreamStats,
    OptimizedPlacement, PlacementEvaluation, WeightStreamConfig, WeightStreamMode,
};
use dense_stream::DenseStream;
#[cfg(test)]
use dense_stream::StreamFault;

use host_share::{HOST_BLOCKS, HostShare};

/// A tensor `GpuModel::load_part` never uploads: the PLE table stays on the CPU.
fn cpu_only(name: &str) -> bool { name == "per_layer_token_embd.weight" }

/// What is allocated in device memory after the expert slots and has no budget of its own: the prefetch's i32 per
/// token per expert used, `HostShare`'s hidden buffer, and the hyper-connection counts. Each takes an allocation of its
/// own, which HIP rounds to 2 MiB and Vulkan gives its own block, so the reserve adds a granule per buffer. The prefill
/// scratch is not in it (`small` covers it); the worker's mailbox is host memory on HIP and a BAR buffer on Vulkan.
fn after_pools(gpu: &dyn Backend, m: &Model, streaming: bool) -> usize {
    let c = &m.cfg;
    let mut buffers = 0usize;
    let mut bytes = 0usize;
    if c.is_moe() && gpu.moe_prefetch_supported()
        && std::env::var("STRATA_MOE_PREFETCH").is_ok_and(|v| v != "0") {
        buffers += 1;
        bytes += 4 * (c.n_layer + 1) * c.n_expert_used;
    }
    if HostShare::will_build(m, gpu) {
        buffers += 1;
        bytes += HostShare::device_bytes(m);
    }
    if c.hc_n > 0 { buffers += 1 }
    if !streaming && dense_prefetch_mib(gpu, c) > 0 {
        buffers += 1;
        bytes += 16 * DENSE_PF_MAX * c.n_layer;
    }
    (buffers << 21) + bytes
}

/// A tensor `GpuModel::load_part` converts on upload (`Backend::upload`): F16 to F32. Expert tensors (`*_exps.`) are
/// copied raw and keep their type.
fn f32_up(name: &str, ty: GgmlType) -> bool { ty == GgmlType::F16 && !name.contains("_exps.") && !name.starts_with("dflash.") }

/// The weight types a GPU load of `g` leaves for the kernels, in the order first seen: `cpu_only` tensors skipped,
/// `f32_up` tensors rewritten as `backend::upload_type` stores them, and tensors `load_part`'s gate rejects left out
/// (the load itself then fails). Used by the Vulkan shared-memory preflight; no model is loaded.
pub fn gpu_weight_types(g: &crate::gguf::Gguf) -> Vec<GgmlType> {
    let mut v: Vec<GgmlType> = vec![];
    for t in g.tensors.values() {
        if cpu_only(&t.name) { continue; }
        let Ok(ty) = GgmlType::from_u32(t.ty) else { continue };  // load_part rejects the tensor
        let ty = if f32_up(&t.name, ty) { crate::backend::upload_type(ty) } else { ty };
        if ty.gpu("vulkan") && !v.contains(&ty) { v.push(ty); }  // F16 has no kernels: load_part rejects it
    }
    v
}

/// Scratch rows for `hc_read` and `ple`: the decode buffers (`GpuModel::hc_at`) or the prefill slab, where `gemm`
/// runs their matrices as dense GEMMs over the chunk. `hq` 0: no int8 copy of h.
#[derive(Clone, Copy)]
struct HcAt { xn: u64, xnq: u64, lo: u64, hg: u64, inj: u64, h: u64, hq: u64, emb: u64, pk: u64, pq: u64, pg: u64, pn: u64, pv: u64, gemm: bool }

/// The PLE gates and normalized conv input for `nt` rows at `x` with PLE input `emb`, into `a.pk`..`pn`.
fn ple_prep(g: &dyn Backend, c: &crate::config::ModelConfig, pl: &Ple, x: u64, emb: u64, nt: usize, a: &HcAt) -> anyhow::Result<()> {
    let (ne, hc, d) = (c.n_embd, c.hc_n, c.hc_n * c.n_embd);
    let hmv = |w: &GpuTensor, xs: u64, xstr: usize, y: u64, ys: usize| -> anyhow::Result<()> {
        if a.gemm { g.gemm_dense(w, nt, xs, xstr, y, ys, 0) } else if nt == 1 { g.gemv(w, xs, y) } else { g.gemvn(w, xs, xstr, y, ys, nt) }
    };
    hmv(&pl.key, emb, ne, a.xn, d)?;
    g.rms_norm_streams(a.xn, pl.norm_key.ptr, a.pk, ne, hc, nt, c.eps, 0)?;
    g.rms_norm_streams(x, pl.norm_query.ptr, a.pq, ne, hc, nt, c.eps, 0)?;
    hmv(&pl.value, emb, ne, a.pv, ne)?;
    g.ple_gate(a.pk, a.pq, a.pv, a.pg, ne, hc, nt)?;
    g.rms_norm_streams(a.pg, pl.norm_conv.ptr, a.pn, ne, hc, nt, c.eps, 0)?;
    Ok(())
}

/// The PLE block for `nt` rows at `x`, PLE input `emb`, conv ring `ring`. `step` holds the position of row 0. `tile` > 0
/// runs `tile` rows a slice from position `pos0`, so `a.pk`..`pv` need only `tile` rows.
#[allow(clippy::too_many_arguments)]
fn ple_block(g: &dyn Backend, c: &crate::config::ModelConfig, pl: &Ple, x: u64, emb: u64, ring: u64, step: u64,
             ple_step: &Buf, pos0: i32, nt: usize, tile: usize, a: &HcAt) -> anyhow::Result<()> {
    let (ne, d) = (c.n_embd, c.hc_n * c.n_embd);
    if tile > 0 && tile < nt {
        // Tiled: the PLE temporaries (`pk`..`pv`) hold `tile` rows, so the block runs `tile` rows at a time in place.
        // The conv ring carries across slices as it does across chunks; the per-row math is unchanged.
        for r0 in (0..nt).step_by(tile) {
            let cnt = tile.min(nt - r0);
            let (xs, es) = (x + 4 * (r0 * d) as u64, emb + 4 * (r0 * ne) as u64);
            g.put(&[pos0 + r0 as i32, 0], ple_step, 0)?;
            ple_prep(g, c, pl, xs, es, cnt, a)?;
            g.ple_conv(xs, a.pg, a.pn, pl.conv.ptr, ring, ple_step.addr(), d, cnt)?;
        }
        return Ok(());
    }
    ple_prep(g, c, pl, x, emb, nt, a)?;
    g.ple_conv(x, a.pg, a.pn, pl.conv.ptr, ring, step, d, nt)
}


enum Mixer {
    Delta {
        qkv: GpuTensor, gate: GpuTensor, beta: GpuTensor, alpha: GpuTensor, dt_bias: GpuTensor, a: GpuTensor,
        /// Conv and DeltaNet states per slot (`use_slot`).
        conv_w: GpuTensor, norm: GpuTensor, out: GpuTensor, conv: Vec<Buf>, s: Vec<Buf>,
        /// Conv and DeltaNet checkpointed snapshots (`sc`, `ss`) + saved verify inputs (`y_s`, `b_s`, `g_s`) for strided rollback.
        snap: Option<(Buf, Buf, Buf, Buf, Buf)>,
    },
    /// `kc`, `vc`: the KV cache per slot.
    Attn { q: GpuTensor, k: GpuTensor, v: GpuTensor, qn: Option<GpuTensor>, kn: Option<GpuTensor>, gate: Option<GpuTensor>, o: GpuTensor, kc: Vec<Buf>, vc: Vec<Buf>, qsa: Option<Qsa>, sink: Option<GpuTensor> },
}

/// QSA indexer of an attention layer (qwen4exp, see `Model::qsa`): projections and norms, the pooled keys (128 floats
/// per block of 4 positions, one buffer per slot) and the byte offset of this layer's 32 rows in `QsaBufs::ring`.
struct Qsa { kp: GpuTensor, qp: GpuTensor, kn: GpuTensor, qn: GpuTensor, pool: Vec<Buf>, ring: u64 }

/// QSA scratch shared by the layers: raw indexer keys of each layer's last 32 positions (`QSA_RING` floats a layer)
/// and their copy at `save_state`, block scores (rows of `nbs`), cell lists (rows of `sst`: decode rows 0 .. `TMAX`,
/// prefill rows 0 .. the chunk under `STRATA_QSA_GATHER`), prefill masks (rows of `mw` words).
struct QsaBufs { stats: Option<prefill::GatherStats>, ring: Vec<Buf>, saved: Vec<Buf>, score: Buf, sel: Buf, mask: Buf, top: usize, nbs: usize, sst: usize, mw: usize }

/// Positions a QSA pool block covers, the indexer head size and heads (the kernels' QSA_D and QSA_H).
const QSA_POOL: usize = 4;
const QSA_D: usize = 128;
const QSA_H: usize = 4;
const QSA_RING: usize = 32 * QSA_D;
/// Query rows per `qsa_select` launch in prefill (score rows).
const QSA_ROWS: usize = 64;
/// CUDA, HIP and Vulkan can select the QSA gather kernel from an eligible prompt position; a windowed slot or a
/// backend without a compatible gather implementation stays on the masked/tile path. HIP retains its existing
/// `STRATA_QSA_GATHER` policy and default. CUDA is experimental and opt-in through `STRATA_CUDA_QSA_GATHER`; unset
/// or zero leaves masked attention as the default. Vulkan is experimental and opt-in through `STRATA_VK_QSA_GATHER`;
/// unset or zero leaves the tile sweep as the default.

struct Shared { gate_inp: Option<GpuTensor>, gate: GpuTensor, up: GpuTensor, down: GpuTensor }

/// One adapter's `ffn_down_exps` factors of a layer for `lora_rows`: A (nexp x rank x n_ff_exp) and B (nexp x n_embd x
/// rank) as f32, and m = scale * alpha / rank.
struct LoraDown { mult: f32, rank: usize, nexp: usize, a: Buf, b: Buf }

enum Ffn {
    Dense { gate: GpuTensor, up: GpuTensor, down: GpuTensor },
    Moe { router: GpuTensor, shared: Option<Shared>, bias: Option<GpuTensor> },
}

/// Most tokens a fused `hc_write_norm` takes (its ticket buffer); more run the two kernels.
const HC_CNT: usize = 64;

/// qwen4exp hyper-connection read weights (`{p}norm/down/up/inject.weight`, see `Model::hc_read`).
struct HcRead { norm: GpuTensor, down: GpuTensor, up: GpuTensor, inject: Option<GpuTensor> }

/// qwen4exp PLE block weights (see `Model::ple`); `conv` as f32 [channel][tap].
struct Ple { key: GpuTensor, value: GpuTensor, norm_key: GpuTensor, norm_query: GpuTensor, norm_conv: GpuTensor, conv: GpuTensor }

/// `attn_norm` / `post_norm` for a plain residual; `hc` (attention and FFN reads) for hyper-connections.
/// Buffers of `step_batch`: positions (2 ints a row), the KV cache addresses of each row's slot (2 a row, per
/// layer) for `rows` rows; logits and argmax for `cap` rows; attention partials for `cap` rows at `ATT_SPLITS`
/// splits (more rows fit at fewer splits).
/// `dense`: every layer attention and a dense FFN (the forward of `batch_rows`); else `prefill_chunk` in rows mode.
struct Batch { dense: bool, cap: usize, rows: usize, step: Buf, kvt: Buf, logits: Buf, amax: Buf, attp: Buf }

/// SenseNova-Loop manifold-constrained hyper-connection (mHC) router (`mhc_attn` or `mhc_ffn`).
#[derive(Clone)]
struct MhcRouter { weight: GpuTensor, buf: Buf, out_dim: usize }

/// `Backend::dense_prefetch`'s ranges: `DENSE_PF_MAX` pairs (address, bytes) of `u64` per layer in `table`, `n` of them
/// in use for layer `il - first`.
struct DensePf { table: Buf, n: Vec<usize> }

const DENSE_PF_MAX: usize = 8;

/// `STRATA_DENSE_PREFETCH` in MiB (default 48, 0: off), where the backend has the kernel and the model has experts.
/// Qwen4-35B-A3B on gfx1201: 48, 64 and 96 MiB all decode 2 % faster; 48 reads the least.
const DENSE_PF_MIB: usize = 48;
fn dense_prefetch_mib(gpu: &dyn Backend, c: &crate::config::ModelConfig) -> usize {
    if !c.is_moe() || !gpu.dense_prefetch_supported() { return 0 }
    std::env::var("STRATA_DENSE_PREFETCH").ok().and_then(|v| v.parse().ok()).unwrap_or(DENSE_PF_MIB)
}

/// What the layer's attention or DeltaNet reads first, in reading order: the hyper-connection read, then the mixer's
/// projections. Each range is cut to what is left of `cap` bytes.
fn dense_ranges(l: &Layer, mut cap: usize) -> Vec<(u64, usize)> {
    let mut ts: Vec<&GpuTensor> = Vec::new();
    if let Some([r, _]) = &l.hc { ts.extend([&r.down, &r.up]); }
    match &l.mixer {
        Mixer::Delta { qkv, gate, beta, alpha, out, .. } => ts.extend([qkv, gate, beta, alpha, out]),
        Mixer::Attn { q, k, v, gate, o, .. } => { ts.extend([q, k, v]); ts.extend(gate.as_ref()); ts.push(o); }
    }
    let mut v = Vec::new();
    for t in ts.into_iter().take(DENSE_PF_MAX) {
        let n = t.bytes().min(cap) & !127;
        if n == 0 { continue }
        v.push((t.ptr, n));
        cap -= n;
    }
    v
}

struct Layer { attn_norm: Option<GpuTensor>, post_norm: Option<GpuTensor>, hc: Option<[HcRead; 2]>, mhc: Option<(u8, MhcRouter, MhcRouter)>, ple: Option<Ple>, mixer: Mixer, ffn: Ffn }

/// MTP draft head: the `nextn` block (layer n_layer) with its own KV cache and CPU worker.
/// Buffers for a copy of the DeltaNet (conv, s) states of `layers` (all or none).
/// `host`: in host memory where the backend has it (`Backend::host_buf`), as for the saved state of each of several
/// slots, which is copied only at a prompt's start and end; the VRAM goes to the slots' live state and the experts.
fn alloc_saved(g: &dyn Backend, layers: &[Layer], host: bool) -> anyhow::Result<Vec<(Buf, Buf)>> {
    let a = |n: usize| -> anyhow::Result<Buf> { match if host { g.host_buf(n)? } else { None } { Some(b) => Ok(b), None => g.alloc(n) } };
    saved_lens(layers).map(|(c, s)| Ok((a(c)?, a(s)?))).collect()
}

/// The lengths of the buffers `alloc_saved` makes: a pair for each recurrent layer.
fn saved_lens(layers: &[Layer]) -> impl Iterator<Item = (usize, usize)> + '_ {
    layers.iter().filter_map(|l| match &l.mixer { Mixer::Delta { conv, s, .. } => Some((conv[0].len(), s[0].len())), _ => None })
}

/// A saved conversation state in host memory: its tokens, the PLE tokens before it, the `slot` buffers and the KV
/// rows of its positions in each attention layer.
/// `sys`: the state right after a system prompt (`stash`). It is kept when a conversation that starts with it is parked,
/// and copied, not taken, when a prompt starts from it, so several system prompts stay reusable across conversations.
#[derive(Clone)]
struct Parked { ids: Vec<u32>, owner: u64, parts: Vec<PartCopy>, sys: bool, cvec: bool }

/// One part's share of a parked state: its history ring position, saved slot buffers and KV rows.
#[derive(Clone)]
struct PartCopy { ple_prev: [i64; 2], slot: Vec<Vec<u8>>, kv: Vec<Vec<u8>> }

impl Parked {
    fn bytes(&self) -> usize { self.parts.iter().flat_map(|p| p.slot.iter().chain(&p.kv)).map(Vec::len).sum() }

    /// Whether two states hold the same buffers. A draft head present or set aside changes which the model has, so a
    /// state parked with one must not replace or shadow a state parked without it. Slot buffers are whole copies and
    /// their lengths compare directly; a KV copy holds one row per token of its own state, so what must match is the
    /// per-row width (the two states may hold different numbers of tokens).
    fn same_shape(&self, other: &Parked) -> bool {
        // A state with no tokens holds no rows, so a copy length says nothing about its width.
        if self.ids.is_empty() || other.ids.is_empty() { return false }
        self.parts.len() == other.parts.len()
            && self.parts.iter().zip(&other.parts).all(|(x, y)| {
                x.slot.len() == y.slot.len() && x.slot.iter().zip(&y.slot).all(|(m, n)| m.len() == n.len())
                    && x.kv.len() == y.kv.len()
                    && x.kv.iter().zip(&y.kv).all(|(m, n)| m.len() % self.ids.len() == 0
                        && n.len() % other.ids.len() == 0
                        && m.len() / self.ids.len() == n.len() / other.ids.len())
            })
    }
}

/// Standalone EAGLE3 1-layer GPU weights and scratch buffers.
struct Eagle3Gpu {
    cfg: crate::config::Eagle3Config,
    fc: GpuTensor,
    output: GpuTensor,
    /// `[TMAX, 3 * n_embd]` concatenated hidden states extracted before `extract_layers`.
    feat: Buf,
    /// `[TMAX, n_embd]` output of `fc` for the last target forward.
    cur_g: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    att: Buf,
    attp: Buf,
    ge: Buf,
    ue: Buf,
}

struct DFlashConv {
    base: GpuTensor,
    proj: GpuTensor,
}

struct DFlash2Selector {
    hidden_proj: GpuTensor,
    h_proj: Buf,
    pred_raw: Vec<u8>,
    pred_ty: GgmlType,
    succ_raw: Vec<u8>,
    succ_ty: GgmlType,
    rank: usize,
    top_k: usize,
}

struct DSparkMarkov {
    w1_ty: GgmlType,
    w1_raw: Vec<u8>,
    w2: GpuTensor,
    rank: usize,
    w1buf: Buf,
    bias: Buf,
    amax: Buf,
    /// Dequantized DSpark confidence head: `conf_proj.weight` as `[n_embd + rank]` f32 + its bias.
    /// `None` when the draft ships no confidence head. Feature per position:
    /// `[normalized draft hidden(i); markov_w1[prev(i)]]`, conf = sigmoid(w · feat + b).
    conf: Option<(Vec<f32>, f32)>,
}

impl DFlash2Selector {
    fn dequant_codebook_row(raw: &[u8], ty: GgmlType, tok: u32, rank: usize, dst: &mut [f32]) {
        let rb = ty.row_bytes(rank as u64);
        let off = tok as usize * rb;
        if off + rb <= raw.len() {
            crate::quant::dequant_row(ty, &raw[off..off + rb], dst);
        } else {
            dst.fill(0.0);
        }
    }

    fn select_path_topk(
        &self,
        anchor_tok: u32,
        k_eff: usize,
        topk: &[(u32, f32)],
        k_top: usize,
        short_ids: Option<&[u32]>,
        h_proj: &[f32],
        out_mult: f32,
        smp: &mut Sampler,
    ) -> anyhow::Result<(Vec<u32>, Vec<Vec<(usize, f32)>>)> {
        let rank = self.rank;
        let mut pred = anchor_tok;
        let mut toks = Vec::with_capacity(k_eff);
        let mut q_dists = Vec::new();
        let mut pred_buf = [0f32; 256];
        let mut succ_buf = [0f32; 256];
        let mut q_buf = [0f32; 256];
        let mut scores_buf = [0f32; 32];
        let mut pred_heap = Vec::new();
        let mut succ_heap = Vec::new();
        let mut q_heap = Vec::new();
        let mut scores_heap = Vec::new();
        let pred_vec: &mut [f32] = if rank <= pred_buf.len() { &mut pred_buf[..rank] } else { pred_heap.resize(rank, 0.0); &mut pred_heap };
        let succ_vec: &mut [f32] = if rank <= succ_buf.len() { &mut succ_buf[..rank] } else { succ_heap.resize(rank, 0.0); &mut succ_heap };
        let q_vec: &mut [f32] = if rank <= q_buf.len() { &mut q_buf[..rank] } else { q_heap.resize(rank, 0.0); &mut q_heap };
        let scores: &mut [f32] = if k_top <= scores_buf.len() { &mut scores_buf[..k_top] } else { scores_heap.resize(k_top, 0.0); &mut scores_heap };

        for pos in 0..k_eff {
            let row_cands = &topk[pos * k_top..(pos + 1) * k_top];
            Self::dequant_codebook_row(&self.pred_raw, self.pred_ty, pred, rank, pred_vec);
            let hp = &h_proj[pos * rank..(pos + 1) * rank];
            for r in 0..rank {
                q_vec[r] = pred_vec[r] * hp[r];
            }
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (j, &(idx_u32, u)) in row_cands.iter().enumerate() {
                let idx = idx_u32 as usize;
                let tok_id = short_ids.map_or(idx_u32, |ids| ids[idx]);
                Self::dequant_codebook_row(&self.succ_raw, self.succ_ty, tok_id, rank, succ_vec);
                let dot: f32 = q_vec.iter().zip(succ_vec.iter()).map(|(&a, &b)| a * b).sum();
                let s = u * out_mult + dot;
                scores[j] = s;
                if s > best_s {
                    best_s = s;
                    best_i = j;
                }
            }
            if smp.temp <= 0.0 {
                let chosen_idx = row_cands[best_i].0 as usize;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
            } else {
                let (loc_i, q_local) = smp.draft_dist(&scores[..row_cands.len()])?;
                let chosen_idx = row_cands[loc_i as usize].0 as usize;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
                let q_mapped = q_local
                    .into_iter()
                    .map(|(j, p)| {
                        let idx = row_cands[j].0 as usize;
                        (short_ids.map_or(idx, |ids| ids[idx] as usize), p)
                    })
                    .collect();
                q_dists.push(q_mapped);
            }
        }
        Ok((toks, q_dists))
    }

    fn select_path(
        &self,
        anchor_tok: u32,
        k_eff: usize,
        logits: &[f32],
        row_len: usize,
        short_ids: Option<&[u32]>,
        h_proj: &[f32],
        out_mult: f32,
        smp: &mut Sampler,
    ) -> anyhow::Result<(Vec<u32>, Vec<Vec<(usize, f32)>>)> {
        let k_top = self.top_k.min(row_len).max(1);
        let rank = self.rank;
        let mut pred = anchor_tok;
        let mut toks = Vec::with_capacity(k_eff);
        let mut q_dists = Vec::new();
        let mut pred_vec = vec![0f32; rank];
        let mut succ_vec = vec![0f32; rank];
        let mut q_vec = vec![0f32; rank];
        let mut row_cands: Vec<(usize, f32)> = Vec::with_capacity(row_len);
        let mut scores = vec![0f32; k_top];

        for pos in 0..k_eff {
            let row = &logits[pos * row_len..(pos + 1) * row_len];
            row_cands.clear();
            for (idx, &v) in row.iter().enumerate() {
                row_cands.push((idx, v));
            }
            if row_cands.len() > k_top {
                row_cands.select_nth_unstable_by(k_top - 1, |a, b| b.1.total_cmp(&a.1));
                row_cands.truncate(k_top);
            }
            Self::dequant_codebook_row(&self.pred_raw, self.pred_ty, pred, rank, &mut pred_vec);
            let hp = &h_proj[pos * rank..(pos + 1) * rank];
            for r in 0..rank {
                q_vec[r] = pred_vec[r] * hp[r];
            }
            let mut best_i = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for (j, &(idx, u)) in row_cands.iter().enumerate() {
                let tok_id = short_ids.map_or(idx as u32, |ids| ids[idx]);
                Self::dequant_codebook_row(&self.succ_raw, self.succ_ty, tok_id, rank, &mut succ_vec);
                let dot: f32 = q_vec.iter().zip(&succ_vec).map(|(&a, &b)| a * b).sum();
                let s = u * out_mult + dot;
                scores[j] = s;
                if s > best_s {
                    best_s = s;
                    best_i = j;
                }
            }
            if smp.temp <= 0.0 {
                let chosen_idx = row_cands[best_i].0;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
            } else {
                let (loc_i, q_local) = smp.draft_dist(&scores[..row_cands.len()])?;
                let chosen_idx = row_cands[loc_i as usize].0;
                pred = short_ids.map_or(chosen_idx as u32, |ids| ids[chosen_idx]);
                toks.push(pred);
                let q_mapped = q_local
                    .into_iter()
                    .map(|(j, p)| {
                        let idx = row_cands[j].0;
                        (short_ids.map_or(idx, |ids| ids[idx] as usize), p)
                    })
                    .collect();
                q_dists.push(q_mapped);
            }
        }
        Ok((toks, q_dists))
    }
}

/// One Transformer block of a standalone DFlash block-diffusion draft model.
struct DFlashLayer {
    attn_norm: GpuTensor,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    qn: GpuTensor,
    kn: GpuTensor,
    o: GpuTensor,
    post_norm: GpuTensor,
    gate: GpuTensor,
    up: GpuTensor,
    down: GpuTensor,
    attn_conv: Option<DFlashConv>,
    mlp_conv: Option<DFlashConv>,
    kc: Vec<Buf>,
    vc: Vec<Buf>,
    is_swa: bool,
}

/// Standalone DFlash parallel block-diffusion draft model GPU weights, KV cache, and scratch.
struct DFlashGpu {
    cfg: crate::config::DFlashConfig,
    fc: GpuTensor,
    hidden_norm: GpuTensor,
    norm: GpuTensor,
    layers: Vec<DFlashLayer>,
    /// `[TMAX, n_target_layers * n_embd]` concatenated post-layer target hidden states.
    feat: Buf,
    /// hc stream gate for the mean collapse (all large => plain mean), `[hc_n * n_embd]`.
    dfg: Buf,
    /// hc-mean collapse output, `[TMAX, n_embd]`.
    dfm: Buf,
    /// `[TMAX, n_embd]` projected & normalized `target_hidden = hidden_norm(fc(feat))` from the last forward.
    th: Buf,
    x: Buf,
    h: Buf,
    h2: Buf,
    conv_dyn: Buf,
    q: Buf,
    k: Buf,
    v_ctx: Buf,
    k_ctx: Buf,
    att: Buf,
    attp: Buf,
    ge: Buf,
    ue: Buf,
    ctx_step: Buf,
    step_swa: Buf,
    step_full: Buf,
    selector: Option<DFlash2Selector>,
    markov: Option<DSparkMarkov>,
    /// Number of verified target tokens already committed into `layers[*].kc/vc`.
    pos: usize,
    /// Number of verified target rows (`0..=TMAX`) in `th` waiting to be committed to `layers[*].kc/vc`.
    pend_ctx: usize,
    short: Option<Shortlist>,
    short_oob: std::cell::Cell<u64>,
    use_short: std::cell::Cell<bool>,
    cur_block: std::cell::Cell<usize>,
    low_streak: std::cell::Cell<u8>,
    /// Draft length that follows acceptance under `STRATA_DFLASH_GATE` (the #154 controller); unused otherwise.
    gate: std::cell::Cell<DraftGate>,
}

/// For an offloaded eight-token DFlash2 block, two consecutive complete misses
/// switch to one draft. Two successful probes restore the configured depth.
fn dflash_probe(block: usize, streak: u8, accepted: usize) -> (usize, u8) {
    let probing = block == 2;
    if probing != (accepted > 0) { return (block, 0); }
    if streak == 0 { return (block, 1); }
    (if probing { 8 } else { 2 }, 0)
}

struct Shortlist {
    buf: Buf,
    ids: Vec<u32>,
    in_set: Vec<bool>,
}

/// Upload a raw-pointer kernel operand (norm gamma, conv base) strictly as F32 device storage.
/// Converts F16/BF16 (or any scaled/non-F32 tensor) via `to_f32()` so kernels reading raw `f32*`
/// pointers never misinterpret BF16 or quantized bytes as F32.
fn upload_f32_operand(gpu: &dyn Backend, arena: &arena::WeightArena, t: &crate::weights::Tensor<'_>) -> anyhow::Result<GpuTensor> {
    if t.ty == GgmlType::F32 && t.scale == 1.0 {
        return arena.upload_with_use(gpu, t, crate::backend::WeightUse::Other);
    }
    let f = t.to_f32();
    let b = gpu.alloc(f.len() * std::mem::size_of::<f32>())?;
    gpu.put(&f, &b, 0)?;
    Ok(GpuTensor::new(GgmlType::F32, t.rows, t.cols, b))
}

/// The draft file's metadata sizes the DFlash buffers and the kernels write its tensors' outputs through raw
/// addresses, so the two must agree (and fit the target's shared buffers) before anything is allocated.
pub(crate) fn dflash_check(m: &Model, dc: &crate::config::DFlashConfig, backend: &str) -> anyhow::Result<()> {
    let c = &m.cfg;
    let (ne, q, kv, hd, ff) = (dc.n_embd, dc.n_head * dc.head_dim, dc.n_head_kv * dc.head_dim, dc.head_dim, dc.n_ff);
    ensure!(dc.n_layer > 0 && ne == c.n_embd && hd > 0 && dc.n_head_kv > 0 && dc.n_head.is_multiple_of(dc.n_head_kv) && dc.n_head > 0
        && dc.n_rot <= hd && ff > 0 && (dc.mask_token_id as usize) < c.n_vocab,
        "draft model: bad DFlash metadata (layers {}, embd {ne} for a {} target, heads {}/{}x{hd}, rope {}, ff {ff}, mask token {})",
        dc.n_layer, c.n_embd, dc.n_head, dc.n_head_kv, dc.n_rot, dc.mask_token_id);
    let dim_mat = |name: String, rows: usize, cols: usize| -> anyhow::Result<()> {
        let t = m.w.get(&name)?;
        // Auxiliary drafts bypass the target GGUF type check. F16 is expanded on upload when needed.
        ensure!(t.ty == GgmlType::F16 || t.ty.gpu(backend),
            "draft model: {name} has type {}, which the {backend} backend does not support yet", t.ty.name());
        ensure!(t.rows == rows && t.cols == cols, "draft model: {name} is {}x{}, its metadata needs {rows}x{cols}", t.rows, t.cols);
        Ok(())
    };
    let check_raw_f32_ty = |name: &str, t: &crate::weights::Tensor<'_>| -> anyhow::Result<()> {
        // Raw-pointer operands (norms, conv bases) are always converted to F32 on upload; reject
        // arbitrary quantized/matrix storage types here rather than misinterpreting raw bytes.
        ensure!(matches!(t.ty, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16),
            "draft model: {name} has type {}, expected F32, F16, or BF16 for raw F32 kernel operand", t.ty.name());
        ensure!(t.data.len() >= t.rows.saturating_mul(t.row_bytes()),
            "draft model: {name} is truncated ({} bytes for {}x{} {})", t.data.len(), t.rows, t.cols, t.ty.name());
        Ok(())
    };
    let dim_f32 = |name: String, rows: usize, cols: usize| -> anyhow::Result<()> {
        let t = m.w.get(&name)?;
        check_raw_f32_ty(&name, &t)?;
        ensure!(t.rows == rows && t.cols == cols, "draft model: {name} is {}x{}, its metadata needs {rows}x{cols}", t.rows, t.cols);
        Ok(())
    };
    dim_mat("dflash.fc.weight".into(), ne, dc.target_layer_ids.len() * c.n_embd)?;
    for n in ["hidden_norm", "norm"] { dim_f32(format!("dflash.{n}.weight"), 1, ne)?; }
    let (k, g) = (dc.conv_kernel_size, dc.conv_group_size);
    ensure!(k == 0 || (g > 0 && ne.is_multiple_of(g)), "draft model: conv group size {g} does not divide {ne}");
    for il in 0..dc.n_layer {
        let l_f32 = |s: &str, rows, cols| dim_f32(format!("dflash.blk.{il}.{s}.weight"), rows, cols);
        let l_mat = |s: &str, rows, cols| dim_mat(format!("dflash.blk.{il}.{s}.weight"), rows, cols);
        for (s, rows, cols) in [("attn_norm", 1, ne), ("ffn_norm", 1, ne), ("attn_q_norm", 1, hd), ("attn_k_norm", 1, hd)] {
            l_f32(s, rows, cols)?;
        }
        for (s, rows, cols) in [("attn_q", q, ne), ("attn_k", kv, ne), ("attn_v", kv, ne), ("attn_output", ne, q),
            ("ffn_gate", ff, ne), ("ffn_up", ff, ne), ("ffn_down", ne, ff)] {
            l_mat(s, rows, cols)?;
        }
        if k > 0 {
            for s in ["attn_conv", "mlp_conv"] {
                l_mat(&format!("{s}_proj"), 2 * k * (ne / g), ne)?;
                let bname = format!("dflash.blk.{il}.{s}_base.weight");
                let b = m.w.get(&bname)?;  // [2, K, H], indexed flat
                check_raw_f32_ty(&bname, &b)?;
                ensure!(b.rows * b.cols == 2 * k * ne, "draft model: layer {il} {s}_base has {} values, its metadata needs {}", b.rows * b.cols, 2 * k * ne);
            }
        }
    }
    if dc.selector_rank > 0 { dim_mat("dflash.selector.hidden_proj.weight".into(), dc.selector_rank, ne)?; }
    Ok(())
}

fn build_shortlist(m: &Model, gpu: &dyn Backend, output: Option<&GpuTensor>) -> anyhow::Result<Option<Shortlist>> {
    if std::env::var_os("STRATA_MTP_FULL_VOCAB").is_some() { return Ok(None); }
    let c = &m.cfg;
    if c.n_vocab <= 65536 || !gpu.supports_gemv_rows() { return Ok(None); }
    let Some(out) = output else { return Ok(None); };
    if out.ty.float_x() || out.adapter.is_some() { return Ok(None); }
    let Ok(crate::gguf::Value::Arr(arr)) = m.w.g.get("tokenizer.ggml.tokens") else { return Ok(None); };
    if arr.len() != c.n_vocab { return Ok(None); }

    let mut u2b = [0xFFFFu16; 512];
    for ch in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        u2b[ch as usize] = ch as u16;
    }
    let mut next_cp = 256usize;
    for b in 0..=255u8 {
        if u2b[b as usize] == 0xFFFF { u2b[next_cp] = b as u16; next_cp += 1; }
    }
    let decode_bpe = |s: &str| -> Vec<u8> {
        let mut raw = Vec::with_capacity(s.len());
        for ch in s.chars() {
            let cu = ch as usize;
            if cu < 512 && u2b[cu] != 0xFFFF { raw.push(u2b[cu] as u8); }
            else { return s.as_bytes().to_vec(); }
        }
        raw
    };

    let mut ids = Vec::with_capacity(c.n_vocab);
    let mut in_set = vec![false; c.n_vocab];
    for (i, v) in arr.iter().enumerate() {
        let Some(s) = v.as_str() else { return Ok(None); };
        let keep = i < 4096
            || s.starts_with("<|")
            || matches!(s, "<think>" | "</think>")
            || {
                let raw = decode_bpe(s);
                match std::str::from_utf8(&raw) {
                    Ok(txt) => txt.chars().all(|ch| (ch as u32) <= 0x03FF || (0x2000..=0x2BFF).contains(&(ch as u32))),
                    Err(_) => raw.len() <= 2,
                }
            };
        if keep {
            ids.push(i as u32);
            in_set[i] = true;
        }
    }
    if ids.is_empty() || ids.len() >= c.n_vocab * 4 / 5 { return Ok(None); }
    let gpu_ids: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
    let buf = gpu.zeros::<i32>(gpu_ids.len())?;
    gpu.put(&gpu_ids, &buf, 0)?;
    Ok(Some(Shortlist { buf, ids, in_set }))
}

/// The draft head's M-RoPE positions of an image row at `pos`. The head's entry for the token at position p is its row
/// p - 1 (`mtp_synced`) and turns by that, so an image row goes one back too.
fn head_mrope(pos: [i32; 4]) -> [i32; 4] { pos.map(|p| p - 1) }

struct MtpHead {
    /// Declared first so the worker thread is joined before any MTP GPU buffer is dropped.
    worker: Option<CpuWorker>,
    layer: Layer, eh_proj: Option<GpuTensor>, enorm: GpuTensor, hnorm: GpuTensor,
    /// The head's norm, or with hyper-connections its read (`nextn.hc_head_*`). Rows of `eh` and `x` are then per
    /// stream: hc_n times as wide.
    head_norm: Option<GpuTensor>, hc_head: Option<HcRead>,
    step_buf: Buf, emb: Buf, eh: Buf, x: Buf, pos: usize,
    /// The RoPE position of each row of `step_buf` (`[position, worker sequence]` pairs too). The two differ after an
    /// image, where the text positions no longer follow the K/V rows (`GpuModel::rope_offset`).
    rope_buf: Buf,
    eagle: Option<Eagle3Gpu>,
    /// Row 0 of the main model's `x` (or `eagle.cur_g`) at `save_state`.
    saved_x: Buf,
    /// Accepted drafts of the last `spec_step` whose draft head entries (from the main model's hidden rows 0..) are
    /// still to be written; the next `spec_step` writes them in its first draft pass.
    pend: Vec<u32>,
    /// 12-step rolling window of draft acceptance bits (LSB = latest step), used for adaptive speculative depth.
    adapt_window: u16,
    /// Remaining plain/one-token bypass steps before probing MTP/EAGLE3 again after low acceptance.
    adapt_skip: u8,
    /// Sorted ASCII/Latin/Greek/Math/Code/Special vocab subset for fast MTP draft `lm_head` (`0.55 MB` index buffer).
    short: Option<Shortlist>,
    /// Count of out-of-shortlist tokens seen in the current sequence; >4 auto-disables shortlist cleanly.
    short_oob: std::cell::Cell<u64>,
    use_short: std::cell::Cell<bool>,
}

fn parse_mtp_adapt_thresh(s: &str) -> Option<(u32, u32)> {
    let mut it = s.split(',').filter_map(|p| p.trim().parse::<u32>().ok());
    Some((it.next()?, it.next()?))
}

fn graded_draft_len(k: usize, hits12: u32, hi: u32, mid: u32) -> usize {
    if hits12 >= hi { k } else if hits12 >= mid { k.min(2) } else { 1 }
}

/// Draft depth after the recent acceptance window. Partial-MoE runs are more sensitive because a verify pass can
/// spill experts to the CPU; fully resident runs only give up depth when acceptance has really collapsed.
/// Optional `STRATA_MTP_ADAPT_THRESH=hi,mid` (e.g. `7,5`) enables a graded curve on partially-resident MTP runs:
/// `hits12 >= hi` -> `k`, `hits12 >= mid` -> `k.min(2)`, else `1` (default `(11, 11)` matches prior behavior).
fn adaptive_draft_len(k: usize, hits12: u32, hits6: u32, partially_resident: bool, is_eagle: bool) -> usize {
    if k <= 1 { return k; }
    if partially_resident && !is_eagle {
        static THRESH: std::sync::OnceLock<(u32, u32)> = std::sync::OnceLock::new();
        let (hi, mid) = *THRESH.get_or_init(|| {
            std::env::var("STRATA_MTP_ADAPT_THRESH").ok().and_then(|s| parse_mtp_adapt_thresh(&s)).unwrap_or((11, 11))
        });
        return graded_draft_len(k, hits12, hi, mid);
    }
    let low = if partially_resident {
        hits12 < if is_eagle { 7 } else { 11 }
    } else {
        hits12 <= 2 && hits6 == 0
    };
    if low { 1 } else { k }
}

/// The acceptance gate's ceiling (`STRATA_DFLASH_GATE`): `--mtp` drafts, never more than the block can carry
/// (`block_size - 1`).
fn dflash_gate_max(k: usize, block_size: usize) -> usize {
    k.min(block_size.saturating_sub(1))
}

/// A DSpark draft length that follows acceptance (#154): one longer after a draft taken whole, one shorter after a
/// draft with nothing taken; a single rejected draft pauses drafting for `PAUSE` steps, then it tries one again.
/// Shared by the Inkling 2 DSpark path and the DFlash block path (`STRATA_DFLASH_GATE`).
/// ponytail: steps on the last verify only; weigh a moving acceptance against measured verify cost if this flaps.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct DraftGate { len: usize, pause: usize }

impl DraftGate {
    pub(crate) const PAUSE: usize = 16;

    /// Tokens to draft this step, at most `max` (0: step without a draft).
    pub(crate) fn take(&mut self, max: usize) -> usize {
        if self.pause > 0 { self.pause -= 1; return 0; }
        if self.len == 0 { self.len = max; }
        self.len.min(max)
    }

    /// `accepted` of `drafted` draft tokens were taken.
    pub(crate) fn feedback(&mut self, drafted: usize, accepted: usize, max: usize) {
        if drafted == 0 { return; }
        if accepted == drafted { self.len = (drafted + 1).min(max); }
        else if accepted == 0 && drafted == 1 { (self.len, self.pause) = (1, Self::PAUSE); }
        else if accepted == 0 { self.len = drafted - 1; }
    }
}

/// Whether a rejected speculative step should be followed by plain/one-token bypass steps. An MTP head pauses only once
/// its acceptance has collapsed, with experts partly on the CPU too: a head that drafts 3 tokens in 4 right often has 8
/// or fewer hits in a 12-step window, and pausing on that undrafted steps whose drafts paid. EAGLE3 keeps its threshold.
fn adaptive_pause_after_miss(hits12: u32, hits6: u32, partially_resident: bool, is_eagle: bool) -> bool {
    if partially_resident && is_eagle {
        hits12 <= 3 && hits6 <= 1
    } else {
        adaptive_draft_len(2, hits12, hits6, false, is_eagle) == 1
    }
}

/// What a slot keeps while another slot is current (`use_slot`): the `GpuModel` fields of the same names.
#[derive(Default)]
struct Seq { pos: usize, rope: i32, saved: Vec<(Buf, Buf)>, saved_pos: usize, saved_ids: Vec<u32>, saved_owner: u64, checkpoints: Vec<Checkpoint>, reply_kept: bool,
             saved_cvec: bool,
             #[cfg(feature = "cvec")]
             cvec_on: bool,
             ple_prev: [i64; 2], saved_ple_prev: [i64; 2], ple_undo: ([i64; 2], Vec<u32>) }

/// A saved state of a slot in host memory (see `GpuModel::checkpoints`): the tokens behind it and whose request they
/// belong to, and per pipeline part the buffers `save_state` fills (`slot`), with the position and the PLE tokens the
/// state had, and whether the control vector was on when it was computed (a state is only taken back under the
/// setting it was taken in, as for the saved and the parked states). The K/V rows of its positions stay in the
/// slot's cache and are not copied.
/// `sys`: the state at the end of the system prompt (`stash`) or the history before a kept reply (`save_reply_state`);
/// a slot keeps at most one of those. The others are context checkpoints taken while a prompt is prefilled
/// (`checkpoint`).
#[derive(Clone)]
struct Checkpoint { ids: Vec<u32>, owner: u64, sys: bool, cvec: bool, parts: Vec<CheckpointPart> }

/// One pipeline part's share of a `Checkpoint`.
#[derive(Clone)]
struct CheckpointPart { data: Vec<Vec<u8>>, pos: usize, ple_prev: [i64; 2] }

impl Checkpoint {
    /// The position of the state: the number of tokens behind it.
    fn n(&self) -> usize { self.ids.len() }

    /// The host memory it holds, in bytes.
    fn bytes(&self) -> usize { self.parts.iter().flat_map(|p| &p.data).map(Vec::len).sum::<usize>() + 4 * self.ids.len() }
}

// Design note, keeping checkpoints over a restart (not implemented): they would be a section after the `Parked`
// records of the files `write_states` writes (`.stratapc`, slot files): per entry its tokens, per part the position,
// the PLE tokens and the buffers, read back by `read_states` when they fit `slot_lens` as `parts_fit` checks a
// parked state. Without their K/V rows they would only serve a prompt that re-prefills their prefix, as the saved
// state does after `restore_slot`.

/// Maximum number of intermediate DeltaNet + conv state snapshots written during a multi-token verify pass.
/// Any rollback with `keep <= SNAP_MAX` restores directly via `dtod`; `keep > SNAP_MAX` restores `snap[SNAP_MAX - 1]`
/// and replays the remaining `keep - SNAP_MAX` accepted tokens in one batch pass.
pub const SNAP_MAX: usize = 16;
/// The longest n-gram drafts beside an MTP head on a DeltaNet model, where each one needs a snapshot.
const HYBRID_DRAFTS: usize = 3;
/// `--ctx-checkpoints` and `--checkpoint-min-step` defaults: on, 8 per slot, 4096 tokens apart.
pub const CK_DEFAULT: usize = 8;
pub const CK_STEP: usize = 4096;
pub const SNAP_STRIDE: usize = 4;

#[derive(Clone, Copy)]
struct PfAuto { min: usize, max: usize }

/// The thread registering the expert pages after load: told to stop and joined on drop, so it never registers into
/// a backend that is gone.
struct ExpertRegistration {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ExpertRegistration {
    /// The registration on `thread`. One that could not be started (a limit on threads) costs only its speed: nothing is
    /// registered, and the copies go on through the ring.
    fn started(stop: std::sync::Arc<std::sync::atomic::AtomicBool>, thread: std::io::Result<std::thread::JoinHandle<()>>) -> Option<Self> {
        match thread {
            Ok(t) => Some(ExpertRegistration { stop, thread: Some(t) }),
            Err(e) => { crate::say!("warning: expert pages: not registered, the thread for it did not start ({e}); staging copies go through the ring"); None }
        }
    }
}

impl Drop for ExpertRegistration {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.thread.take() { let _ = t.join(); }
    }
}

/// Register the expert pages, each a layer, an address and a length, until one is refused or `stop` is set, then say how much.
fn register_expert_pages(pages: impl Iterator<Item = (usize, usize, usize)>, pin: &dyn Fn(usize, usize) -> anyhow::Result<bool>,
                         stop: &std::sync::atomic::AtomicBool, how: &str) {
    let t0 = std::time::Instant::now();
    let mut bytes = 0usize;
    for (il, addr, len) in pages {
        if stop.load(std::sync::atomic::Ordering::Relaxed) { break; }
        match pin(addr, len) {
            Ok(true) => bytes += len,
            Ok(false) => break,
            Err(e) => { crate::say!("warning: registering the expert pages failed at layer {il} ({e:#}); the rest stage through the ring"); break; }
        }
    }
    if bytes > 0 { crate::say!("expert pages: registered {} MB with the device in {:.1} s{how} (staging copies DMA from them)", bytes >> 20, t0.elapsed().as_secs_f64()); }
}

/// `register_expert_pages` on this thread, for tensors that stay mapped longer than `gpu` lives. Neighbours share a page, which HIP registers only
/// once, so its ranges are of whole pages (`host_pins::ranges`).
fn register_at_load(gpu: &dyn Backend, pages: &[(usize, &[u8])], how: &str) {
    let tensors: Vec<&[u8]> = pages.iter().map(|p| p.1).collect();
    let layer = |s: usize, n: usize| pages.iter().find(|p| (s..s + n).contains(&(p.1.as_ptr() as usize))).map_or(0, |p| p.0);
    let ranges = crate::deepseek::host_pins::ranges(&tensors, gpu.pin_cold_only()).into_iter().map(|(s, n)| (layer(s, n), s, n));
    // SAFETY: every page holds bytes of a tensor.
    register_expert_pages(ranges, &|s, n| unsafe { gpu.pin_host_at(s, n) }, &std::sync::atomic::AtomicBool::new(false), how);
}

pub struct GpuModel<'a> {
    m: &'a Model<'a>,
    /// The expert pages' registration after load (`pin_host_bg`), held for its drop: declared before `gpu`, so it
    /// stops first.
    _expert_reg: Option<ExpertRegistration>,
    /// Declared before `gpu` (and also dropped first in `Drop::drop`) so the background CPU worker
    /// thread is joined before backend/buffer teardown and before `self.m`'s lifetime `'a` ends.
    worker: Option<CpuWorker>,
    /// The expert pages `--arena` holds in the mapped file (`Backend::copies_from_file`).
    _held: Option<crate::weights::HeldPages>,
    /// `STRATA_KV_HOST` prefill: VRAM copies of one host layer's K and V cache (see `load_part`).
    kv_stage: Option<(Buf, Buf)>,
    pub gpu: Box<dyn Backend>,
    kvbits: Option<Box<kvbits::Cache>>,
    layers: Vec<Layer>,
    output_norm: Option<GpuTensor>,
    /// Hyper-connection read before the head (qwen4exp, in place of output_norm).
    output_hc: Option<HcRead>,
    /// None on all but the last part of a split model.
    output: Option<GpuTensor>,
    /// qwen4exp PLE: the normalized rows of the last 16 positions (see `ple_conv`), its copy at `save_state`, the two
    /// previous tokens for the n-gram hash and their copy. The rings are per slot (`cur` indexes them).
    ple_ring: Option<Vec<(Buf, Buf)>>,
    qsa: Option<QsaBufs>,
    ple_prev: [i64; 2],
    saved_ple_prev: [i64; 2],
    /// `ple_prev` before the last forward and that forward's tokens, for `rollback`.
    ple_undo: ([i64; 2], Vec<u32>),
    /// Scratch activations by name.
    bufs: HashMap<&'static str, Buf>,
    x: Buf,
    logits: Buf,
    /// Argmax of each logits row (greedy MTP: no full logits copy).
    amax: Buf,
    ids: Buf,
    slots: Buf,
    /// [position, CPU worker seq] for the current token, read by kernels so the graph can replay.
    step_buf: Buf,
    /// One [position, 0] pair for a PLE slice of a prefill chunk (`STRATA_PLE_TILE`).
    ple_step: Buf,
    /// [RoPE position, seq] for the current token when the RoPE position differs from the KV row (image prompts).
    rope_buf: Buf,
    /// RoPE position minus KV row for the next token (0 for text-only).
    pub rope_offset: i32,
    /// Set during an image token's `step_embed`: its M-RoPE positions [t, y, x, z] are in `mrope_buf`.
    mrope: bool,
    mrope_buf: Buf,
    /// Set while `prefill_chunk` runs image rows: segments (first row, rows, whether section s moves by one a row,
    /// else stays) and each segment's first M-RoPE positions as four [position, 0] pairs, put in `pf_mrope_buf`.
    pf_mrope: Option<(Vec<(usize, usize, [bool; 4])>, Vec<i32>)>,
    pf_mrope_buf: Option<Buf>,
    /// With `image_mtp`, set with `pf_mrope`: the image rows' input embeddings, which the draft head reads (the last
    /// part of a split only gets the rows' hidden states).
    pf_image_emb: Option<Vec<f32>>,
    /// DeltaNet (conv, s) copies per recurrent layer and the position, for `restore_state`.
    saved: Vec<(Buf, Buf)>,
    saved_pos: usize,
    /// The tokens behind the saved state when `prefill_cached` saved it (else empty).
    saved_ids: Vec<u32>,
    /// The prompt of the last `prefill_cached`, which `keep_reply` extends with the reply (empty after another prefill).
    reply_base: Vec<u32>,
    /// Position of the state `mark_reply` saved inside the reply (0: none), which `keep_reply` takes when the reply's
    /// trailing whitespace starts there.
    reply_mark: usize,
    /// The saved state is a reply `keep_reply` kept on top of the stash (the history before it). Swapped per slot.
    reply_kept: bool,
    /// Saved states of the current slot in host memory, by position (see `Checkpoint`; swapped per slot). One at most
    /// has `sys`: the host copy of the state at the end of the system prompt (`stash`), which a request whose history
    /// no longer extends the saved one (a rewritten or compacted conversation) restarts from. The others are the
    /// context checkpoints of the prompts prefilled since (`checkpoint`, `--ctx-checkpoints`), which a request that
    /// keeps only an earlier part of one resumes from. Their K/V rows stay in the slot's cache: they go when it is
    /// rewritten (`reset`, `unpark`, a sliding window), and those past the state a prompt starts from go with it.
    checkpoints: Vec<Checkpoint>,
    /// Saved states that a request with another history replaced, most recent first (`park`).
    parked: Vec<Parked>,
    /// Whose request `prefill_cached` serves (an API key's number): it reuses only states of the same owner, so one
    /// key cannot learn from the cached-token count or the response time what another key sent.
    pub owner: u64,
    /// The owner of the saved state.
    saved_owner: u64,
    saved_cvec: bool,
    #[cfg(feature = "cvec")]
    slot_cvec: bool,
    #[cfg(feature = "cvec")]
    cvec: Option<crate::cvec::GpuCvec>,
    /// Host memory for `parked`, in bytes (0 = keep none).
    pub cache_ram: usize,
    /// Context checkpoints per slot while a prompt is prefilled (`--ctx-checkpoints`; 0 = none), at least `ck_step`
    /// tokens apart (`--checkpoint-min-step`). See `checkpoints` and `checkpoint`.
    ck_max: usize,
    ck_step: usize,
    /// The position of the next context checkpoint of the prompt being prefilled: the first multiple of `ck_step`
    /// past the one the prompt resumed from (`prefill_cached_body`), then past each taken one.
    ck_next: usize,
    /// When each slot was last made current (`use_slot`; 0: never), and the counter: `cache_ram` being full drops
    /// the oldest checkpoint of the least recently used slot, the current one first.
    slot_used: Vec<u64>,
    use_tick: u64,
    /// Optional disk path for persisting `parked` / `saved` conversation states across restarts (Warm Start).
    pub prompt_cache_path: Option<std::path::PathBuf>,
    /// Resolved K/V cache mode identifiers (`STRATA_KV_K`/`STRATA_KV_V`, e.g. `("q4", "turbo4")`): part of the cache
    /// compatibility identity so a q4 and a turbo4 state never share a fingerprint merely because their row widths match.
    pub kv_kind: (String, String),
    /// Whether any `parked` state was saved to disk since the last successful write; `save_prompt_cache` skips a
    /// no-op rewrite when this is false.
    pub prompt_cache_dirty: bool,
    adapter_identity: std::sync::OnceLock<Vec<u8>>,
    ctx: usize,
    pub pos: usize,
    /// Scratch name and final row of the latest plain forward. No extra copy during inference.
    last_head: Option<(&'static str, usize)>,
    pub cache: Option<ExpertCache>,
    /// Swap experts every this many tokens (0 = fixed placement).
    pub adapt_every: usize,
    /// Qwen4 image prompts keep the model's own MTP head instead of setting it aside (`STRATA_IMAGE_MTP=1`, off by
    /// default; see `image_mtp`).
    mtp_images: bool,
    /// Experts one `adapt` may swap per pool (default 64; `STRATA_ADAPT_SWAPS`).
    pub adapt_swaps: usize,
    /// Serve policy: a prefill may move only a few experts and leaves decode's routing counts as they were, so each
    /// turn starts with the last reply's hot set (`ExpertCache::settle`; `STRATA_RESET_COUNTS`; `serve` turns it on).
    pub keep_decode_set: bool,
    pub hits: usize,
    pub misses: usize,
    /// Forwards this part ran (decode tokens): the base of the per-token stats `Runner::finish` prints.
    pub tokens: usize,
    /// `moe_route` calls that wrote the mailbox (a GPU mailbox write) and `routing()` calls that read it back.
    pub mailbox_writes: std::cell::Cell<usize>,
    pub mailbox_reads: std::cell::Cell<usize>,
    /// Last token's routing ids of each layer, the next token's prefetch prediction (`STRATA_MOE_PREFETCH=1`).
    pids: Option<Buf>,
    /// `STRATA_DENSE_PREFETCH`: the dense weights of each layer to read while the combine waits for the CPU worker.
    dense_pf: Option<DensePf>,
    /// The GPU's share of the missed experts, read from pinned host memory (see `HostShare`).
    host_exp: Option<HostShare>,
    /// `forward` lets a layer leave its last hyper-connection stream write (of "mo") to the next layer's first
    /// hc_read, which runs it fused with its norm (`hc_write_norm`): `hc_pend` holds that buffer's address, 0 none.
    hc_defer: std::cell::Cell<bool>,
    hc_pend: std::cell::Cell<u64>,
    /// `hc_write_norm`'s per-token tickets (HC_CNT zeroed u32).
    hc_cnt: Option<Buf>,
    /// Time the CPU worker spent computing missed experts (overlaps GPU work).
    pub cpu_time: Duration,
    /// Reusable host buffers for explicit MoE CPU-handoff (avoid per-layer heap allocations).
    handoff_route_scratch: std::cell::RefCell<Vec<u32>>,
    handoff_cpu_y: std::cell::RefCell<Vec<f32>>,
    /// Forwards run again from a MoE combine that gave up waiting for the CPU worker (`finish`).
    pub resumed: std::cell::Cell<usize>,
    /// LoRA overlays already added to the current forward's residual state (one entry per layer).
    lora_applied: std::cell::RefCell<std::collections::HashSet<usize>>,
    /// Routed-expert LoRA factors on the device per layer (`lora_rows`) and their scratch; empty with `lora_host`.
    lora_down: HashMap<usize, Vec<LoraDown>>,
    lora_tmp: Option<Buf>,
    /// Runtime LoRA factors targeting `output.weight` (applied via `lora_rows` to keep `output.weight` quantized).
    output_lora: Vec<LoraDown>,
    output_lora_zero: Option<Buf>,
    output_lora_tmp: Option<Buf>,
    /// An adapter on the old path: routed-expert deltas added on the host (`apply_lora_gpu_down`), no graphs, no
    /// chunked prefill.
    lora_host: bool,
    /// `lora_host`, or the test knob `STRATA_LORA_HOST` (deltas on the host, all else as on the device path; run it
    /// with `STRATA_NO_GRAPH`).
    lora_host_deltas: bool,
    /// MTP drafts (made, accepted).
    pub drafts: (usize, usize),
    /// Split model, all parts but the last: seconds from the start of this part's forward until its GPU is done, and
    /// for the copy of its hidden rows to the next part.
    pub split_time: (Duration, Duration),
    /// MTP drafts per speculative step (0 = no draft head). May be lowered after `load`, never raised.
    pub k: usize,
    /// DeltaNet snapshot slots allocated for speculative rollback (from MTP or `--spec-type`).
    nsnap: usize,
    /// Prompts shorter than this go through `step` instead of the batched prefill.
    pub short: usize,
    /// Prefill scratch (None: prompts go through `step`).
    pf: Option<prefill::Scratch>,
    pf_auto: Option<PfAuto>,
    pf_arena: Option<Buf>,
    /// Scratch of `step_batch` (`--parallel` above `STEP_ROWS` on a plain dense model).
    bt: Option<Batch>,
    mtp: Option<MtpHead>,
    /// Standalone DFlash parallel block-diffusion draft model (loaded via `--draft-model`).
    dflash: Option<DFlashGpu>,
    /// Standalone external causal LM draft model (e.g. `nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`, loaded via `--draft-model`).
    ext_draft: Option<Box<GpuModel<'a>>>,
    ext_draft_pend: Vec<u32>,
    /// The drafters an image prompt set aside (`prefill_image_with`); the next text prompt takes them back.
    drafts_off: Option<(Option<MtpHead>, Option<DFlashGpu>, Option<Box<GpuModel<'a>>>)>,
    mhc_ones: Option<Buf>,
    /// Gyro files (`config::Hadamard`): the signs of a hidden row and of an expert's inner row, as floats.
    hada: Option<[Buf; 3]>,
    graph_tag: u64,
    /// Speculative N-gram / lookup cache drafter (standalone or combined with `mtp`/`dflash` via `hybrid_spec_step`).
    pub ngram: Option<crate::ngram::NgramDrafter>,
    /// The layers of this part are `first..first + layers.len()`.
    first: usize,
    /// The part on the next device of a model split by layers (`load_split`): this part's hidden state goes to it
    /// through host memory, and the last part computes the logits. Public calls go to the first part.
    next: Option<Box<GpuModel<'a>>>,
    /// Workers on other machines that run the layers before `first` (`--rpc`), in layer order. Only the first part
    /// holds them: it sends the embeddings through them and goes on with their rows.
    pub rpc: Vec<rpc::Remote>,
    /// The VRAM this part's load left free (`--vram-margin`): what `vram_reserve(None)` keeps free again.
    vram_margin: usize,
    /// The current slot (`load_slots`), whose state the other methods use, and the others' (entry `cur` is stale).
    cur: usize,
    seqs: Vec<Seq>,
    /// Positions each slot's attention KV holds, when the slots' KV grows on demand (`kv_need`); empty when every
    /// KV cache holds `ctx`.
    kv_cap: Vec<usize>,
    /// Positions a growing slot starts with and shrinks back to (`KV_START` or `KV_MIN`).
    kv0: usize,
    /// Per slot (empty when the K/V does not grow): the sliding window its attention sees, 0 for none (`kv_reserve`
    /// opens one when the slot's K/V cannot grow), and the positions the window dropped from the front of its rows.
    /// Position p of a windowed slot is K/V row p - drop; positions stay absolute everywhere else.
    kv_win: Vec<usize>,
    kv_drop: Vec<usize>,
    /// Whether a slot that cannot grow may open such a window (`STRATA_KV_WINDOW=1`); off, it keeps the error.
    kv_window_on: bool,
    /// The paged KV streaming runtime (`--kv-stream`, qualifying single-sequence models): the pool + the page
    /// bookkeeping the full-attention layers' KV lives in, instead of their contiguous `kc`/`vc` (which stay empty when
    /// this is `Some`). Per ubatch, `kv_stream_ubatch` places the written pages; each paged layer then streams its own
    /// attended pages and uploads its own table (`paged_table_for`). Cleared on `reset`.
    kvrt: Option<crate::kv_runtime::KvRuntime>,
    /// [n_pool_layers] each paged layer's device page table (I32 per context page): the layer streams its attended
    /// pages into the shared ring slot and uploads this table just before its attention, so the tables of one ubatch's
    /// layers never race (each dispatch reads its own layer's buffer).
    ptables: Vec<Buf>,
    /// [n_layer] this part's paged pool slot of each full-attention layer (None: a Delta layer, another part's layer,
    /// or the paged pool off). The pool's layers are the Attn layers of `range`, in order.
    kv_pl: Vec<Option<usize>>,
    /// The (slot, position) of each token of the `step_rows` forward being run (empty otherwise).
    rows: Vec<(usize, usize)>,
    /// Graph keys of the `step_rows` forwards, one per (slot, attention regime) list.
    row_keys: HashMap<Vec<(usize, bool)>, u64>,
    /// Tokens `step_rows` ran, for the placement cadence.
    row_tokens: usize,
    /// Share of a batch step's or prompt chunk's missed experts that the CPU runs (`prefill_chunk`).
    cpu_frac: f64,
    /// Eligible MoE layers since the last CPU timing sample.
    cpu_unsampled: usize,
    /// Expert tensor slices registered via `gpu.pin_host` during `load_part`, unpinned in `Drop::drop`.
    pinned_host: Vec<&'a [u8]>,
    /// Pinned host buffers the part before this one hands its prefill rows over in (`prefill_pipelined`), reused.
    /// Declared after `gpu`, so they are freed after it.
    hand: Vec<Box<dyn crate::backend::SharedHost>>,
    /// Dense layer streaming state when `--resident-layers N < n_layer`.
    stream: Option<DenseStream>,
    /// Authoritative live per-device VRAM and host-memory budget ledger.
    ledger: crate::gpu_arena::DeviceLedger,
    host_kv_bytes: usize,
    /// Paged host-store bytes counted in `host_pinned_bytes` by the ledger (not `host_mapped_bytes`).
    paged_kv_pinned_bytes: usize,
    /// A failed `pipe_session` could not bring the cards back to a known state (`check_reload`).
    /// One flag for every part, which request threads read too (`reload_flag`).
    needs_reload: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Set from a card's failure in a `pipe_session` until it is cleared; stays set with `needs_reload` (`failing_flag`).
    failing: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// `Backend::card_id` of this part's card, read once at load.
    card: Option<[u8; 16]>,
    /// The next forward that passes this layer fails right after it (tests of `pipe`).
    #[cfg(test)]
    fail_after_layer: std::cell::Cell<Option<usize>>,
    /// Replacements may still be in use after a failed copy or queue synchronization.
    kv_replacements: Vec<Buf>,
    #[cfg(test)]
    kv_resize_fault: Option<KvResizeFault>,
}

#[cfg(test)]
#[derive(Clone, Copy)]
enum KvResizeFault {
    LaterCopy,
    Sync,
    SyncFreed,
}

impl Drop for GpuModel<'_> {
    fn drop(&mut self) {
        // Stop and join all CPU expert workers before backend/buffer teardown and before `self.m` ends.
        self.worker.take();
        if let Some(h) = self.mtp.as_mut() {
            h.worker.take();
        }
        if let Some((Some(h), _, _)) = self.drafts_off.as_mut() {
            h.worker.take();
        }
        if !self.kv_replacements.is_empty() && self.gpu.sync().is_err() {
            crate::say!("gpu model drop: could not drain pending KV copies");
            std::process::abort();
        }
        let has_stream = self.stream.is_some();
        let has_pinned_evicted = self.cache.as_ref().is_some_and(|c| c.has_pinned_evicted());
        if has_stream || has_pinned_evicted || self.kvrt.as_ref().is_some_and(|rt| rt.pool.is_pinned()) {
            // Drain all outstanding async copy and compute queues before unpinning or dropping
            // packed host buffers, evicted-expert host caches, and device staging allocations.
            let (join_err, sync_err) = self.drain_stream_queues();
            if sync_err.is_some() {
                let _ = std::io::Write::write_all(
                    &mut std::io::stderr().lock(),
                    b"gpu model drop: final GPU drain failed; terminating before pinned host DMA buffers can be released\n",
                );
                std::process::abort();
            }
            if let Some(e) = join_err {
                eprintln!("dense streaming: copy_join failed ({e:#}); all GPU queues were drained by sync_freed");
            }
            if let Some(stream) = self.stream.as_mut() && stream.host_pinned {
                self.gpu.unpin_host(&stream.host_slab);
                stream.host_pinned = false;
            }
            if let Some(rt) = self.kvrt.as_mut() {
                let _ = self.gpu.sync();
                rt.pool.unpin(self.gpu.as_ref());
            }
            if let Some(cache) = self.cache.as_mut() {
                cache.unpin_evicted_after_drain(&*self.gpu);
            }
        }
        // Release host registrations while `self.gpu` and the mapped model file (`self.m`) are still alive.
        for s in self.pinned_host.drain(..) {
            self.gpu.unpin_host(s);
        }
        if let Some(cache) = self.cache.as_mut() {
            cache.unpin_mapped(&*self.gpu);
        }
    }
}

pub(super) fn dense_hadamard_extra_width(c: &crate::config::ModelConfig) -> anyhow::Result<usize> {
    let wide: Vec<usize> = [c.n_head * c.head_dim, c.ssm_d_inner]
        .into_iter()
        .filter(|&w| w != 0 && w != c.n_embd)
        .collect();
    anyhow::ensure!(
        wide.iter().all(|&w| w == wide[0]),
        "a rotated (prism.hadamard) dense file runs on the GPU with at most one attention and ssm_out width besides n_embd"
    );
    Ok(wide.first().copied().unwrap_or(c.n_embd))
}

pub(super) fn decode_sizes(c: &crate::config::ModelConfig, ke: usize, qsa_on: bool) -> Vec<(&'static str, usize)> {
    let nv = c.ssm_dt_rank;
    let channels = c.ssm_d_inner + 2 * c.ssm_n_group * c.ssm_d_state;
    let kv = c.n_head_kv * c.head_dim;
    let df_ff = c.dflash.as_ref().map_or(0, |d| d.n_ff);
    let df_q = c.dflash.as_ref().map_or(0, |d| d.n_head * d.head_dim);
    let ff = (ke * c.n_ff_exp).max(c.n_ff).max(df_ff);
    let att_dim = (c.n_head * c.head_dim).max(df_q);
    let mut sizes = vec![
        ("h", c.n_embd), ("hq", c.n_embd * 9 / 32), ("mix", c.n_embd), ("qkv", channels), ("z", c.ssm_d_inner), ("beta", nv), ("g", nv),
        ("y", channels), ("o", c.ssm_d_inner), ("qg", c.n_head * 2 * c.head_dim), ("q", c.n_head * c.head_dim),
        ("kraw", kv), ("k", kv), ("v", kv), ("att", c.n_head * c.head_dim), ("rl", c.n_expert), ("wts", ke),
        ("ge", ff), ("ue", ff), ("ye", ke * c.n_embd), ("shg", c.n_ff_shexp), ("shu", c.n_ff_shexp),
        ("shy", c.n_embd), ("sg", 1), ("wh", ke), ("attp", c.n_head * ATT_SPLITS * (c.head_dim + 2)),
        ("ffq", ff * 9 / 32), ("shq", c.n_ff_shexp * 9 / 32), ("attq", att_dim * 9 / 32),
        ("oq", c.ssm_d_inner * 9 / 32),
    ];
    if qsa_on {
        sizes.extend([("ik", QSA_D), ("iq", QSA_H * QSA_D), ("iqn", QSA_H * QSA_D)]);
    }
    if c.hc_n > 0 {
        let d = c.hc_n * c.n_embd;
        sizes.extend([
            ("xn", d), ("xnq", d * 9 / 32), ("lo", c.hc_rank), ("hg", d), ("inj", c.hc_n), ("mo", c.n_embd),
            ("pk", d), ("pq", d), ("pg", d), ("pn", d), ("pv", c.n_embd), ("emb", c.n_embd),
        ]);
    } else if c.mhc_streams > 0 {
        let d = c.mhc_streams * c.n_embd;
        sizes.extend([("mr", d), ("xn", d), ("mo", c.n_embd)]);
    }
    sizes
}

fn optional_hc_inject<'a>(m: &Model<'a>, name: &str) -> anyhow::Result<Option<crate::weights::Tensor<'a>>> {
    match m.w.get(name) {
        Ok(t) => Ok(Some(t)),
        Err(e) if e.to_string() == format!("missing tensor {name}") => Ok(None),
        Err(e) => Err(e),
    }
}

/// RAII cleanup for host registrations (`pin_host` and `ExpertCache`'s mapped ranges) if `load_part_snap`
/// returns early with an error before transferring ownership into `GpuModel`.
struct LoadPinGuard<'a, 'g> {
    gpu: &'g dyn Backend,
    cache: Option<ExpertCache>,
    pinned_host: Vec<&'a [u8]>,
}

impl Drop for LoadPinGuard<'_, '_> {
    fn drop(&mut self) {
        for s in self.pinned_host.drain(..) {
            self.gpu.unpin_host(s);
        }
        if let Some(cache) = self.cache.as_mut() {
            cache.unpin_mapped(self.gpu);
        }
    }
}

/// Clear captured GPU graphs whenever an `ExpertCache` placement update changed full-residency status
/// OR failed partway (so stale captured graphs can never survive a failed swap/settle/resize).
/// Returns whether the cache update changed placement/residency.
pub(super) fn finish_cache_update(gpu: &dyn Backend, res: anyhow::Result<bool>) -> anyhow::Result<bool> {
    match res {
        Ok(true) => {
            gpu.graph_clear()?;
            Ok(true)
        }
        Ok(false) => Ok(false),
        Err(e) => {
            let _ = gpu.graph_clear();
            Err(e)
        }
    }
}

/// Layer shares of `--split`: one positive number per device, such as `60,40`.
pub fn split_shares(spec: &str, n: usize) -> anyhow::Result<Vec<f64>> {
    let v = spec.split(',').map(|s| s.trim().parse::<f64>().ok().filter(|x| x.is_finite() && *x > 0.0)
        .with_context(|| format!("--split {spec}: `{}` is not a positive number", s.trim()))).collect::<anyhow::Result<Vec<_>>>()?;
    ensure!(v.len() == n, "--split {spec}: {} share(s) for {n} device(s) (give one per device in --device order)", v.len());
    Ok(v)
}

/// The ends of the layer ranges (after a leading 0) of `n` layers split in proportion to `share`.
pub fn split_ends(share: &[f64], n: usize) -> Vec<usize> {
    let total: f64 = share.iter().sum();
    let (mut ends, mut acc) = (vec![0], 0.0);
    for f in share { acc += f; ends.push((acc / total * n as f64).round() as usize); }
    ends
}

fn add_weight(total: &mut usize, t: anyhow::Result<crate::weights::Tensor<'_>>) {
    if let Ok(t) = t { *total += t.data.len(); }
}

/// The weights `load_part` uploads for `range`, and the output head in the last part: every non-expert tensor of
/// those layers' blocks, read off the file so that the list cannot drift from the load. A split part used to count
/// the whole model's weights, so a card with room for two slots saw no room for a second one: two requests then ran
/// one after the other instead of together. Routed experts (`_exps.`) live in the expert cache, not the weights; a
/// looped model's virtual layers share their block's weights, which `lt` uploads once per part; and the draft head
/// (`blk.{n_layer}`) is left out: `--parallel` turns MTP off (`resolve_flags`).
fn output_lora_baked_bytes(m: &Model<'_>, has_lora_rows: bool) -> Option<usize> {
    if has_lora_rows && m.cfg.hadamard.is_none() { return None; }
    let base = m.w.get("output.weight").ok()?;
    let has_out_lora = m.loras.iter().any(|l| {
        l.entries.get("output.weight")
            .is_some_and(|e| e.n_expert == 1 && base.cols == e.in_dim && base.rows == e.out_dim)
    });
    has_out_lora.then(|| base.rows.saturating_mul(base.cols).saturating_mul(4))
}

/// Device bytes allocated for runtime `output.weight` LoRA (when not baked into F32): every matching
/// adapter's F32 `A` and `B` factors, plus the shared `output_lora_zero` (`i32[max_rows]`) and
/// `output_lora_tmp` (`f32[max_rows * max_rank]`) buffers.
fn output_lora_runtime_bytes(m: &Model<'_>, has_lora_rows: bool, max_rows: usize) -> usize {
    if !has_lora_rows || m.cfg.hadamard.is_some() { return 0; }
    let Ok(base) = m.w.get("output.weight") else { return 0; };
    let mut factors = 0usize;
    let mut max_rank = 0usize;
    for l in &m.loras {
        if let Some(e) = l.entries.get("output.weight")
            && e.n_expert == 1 && base.cols == e.in_dim && base.rows == e.out_dim
        {
            let a_elems: usize = e.a.iter().map(Vec::len).sum();
            let b_elems: usize = e.b.iter().map(Vec::len).sum();
            factors = factors
                .saturating_add(a_elems.saturating_mul(std::mem::size_of::<f32>()))
                .saturating_add(b_elems.saturating_mul(std::mem::size_of::<f32>()));
            max_rank = max_rank.max(e.rank);
        }
    }
    if max_rank == 0 { return 0; }
    let zero_bytes = max_rows.saturating_mul(std::mem::size_of::<i32>());
    let tmp_bytes = max_rows.saturating_mul(max_rank).saturating_mul(std::mem::size_of::<f32>());
    factors.saturating_add(zero_bytes).saturating_add(tmp_bytes)
}

fn part_weight_bytes(m: &Model<'_>, range: std::ops::Range<usize>, last: bool, has_lora_rows: bool, max_lora_rows: usize) -> usize {
    let c = &m.cfg;
    let mut layers: Vec<usize> = range.map(|il| c.phys_layer.get(il).copied().unwrap_or(il)).collect();
    layers.sort_unstable();
    layers.dedup();
    let in_part = |name: &str| {
        !name.contains("_exps.")
            && name.strip_prefix("blk.").and_then(|r| r.split_once('.'))
                .and_then(|(il, _)| il.parse::<usize>().ok())
                .is_some_and(|il| layers.binary_search(&il).is_ok())
    };
    // `get` rather than the file's bytes: a repacked or LoRA-baked tensor is uploaded in its new size.
    let mut total: usize = m.w.g.tensors.values().filter(|t| in_part(&t.name))
        .filter_map(|t| m.w.get(&t.name).ok()).map(|t| t.data.len()).sum();
    // What baking added to the parts of a matrix the file stores as one: the file has no tensor of their name.
    for (n, before) in m.w.lora_baked.iter().filter(|(n, _)| in_part(n) && !m.w.g.tensors.contains_key(*n)) {
        total += m.w.built[n].data.len().saturating_sub(before.map_or(0, |t| t.data.len()));
    }
    if last {
        if c.hc_n > 0 {
            for s in ["norm", "down", "up", "inject"] { add_weight(&mut total, m.w.get(&format!("output_hc_{s}.weight"))); }
        } else {
            add_weight(&mut total, m.w.get("output_norm.weight"));
        }
        if m.adapters_beside() {
            add_weight(&mut total, m.w.get("output.weight").or_else(|_| m.w.get("token_embd.weight")));
        } else if let Some(baked) = output_lora_baked_bytes(m, has_lora_rows) {
            total = total.saturating_add(baked);
        } else {
            add_weight(&mut total, m.w.get("output.weight").or_else(|_| m.w.get("token_embd.weight")));
            total = total.saturating_add(output_lora_runtime_bytes(m, has_lora_rows, max_lora_rows));
        }
    }
    if m.adapters_beside() { total += m.run_time_bytes(|name| in_part(name) || last && name == "output.weight"); }
    total
}

/// Host-to-VRAM copy rate of `gpu` in MB/s over the path an expert upload takes (pageable host memory, so a fast
/// link reads as the host's copy rate). The second of two 64 MB copies is timed: the first pays the set-up.
fn copy_rate(gpu: &dyn Backend) -> anyhow::Result<f64> {
    let src = vec![1u8; 64 << 20];
    let buf = gpu.alloc(src.len())?;
    let mut secs = 0.0;
    for _ in 0..2 {
        let t = std::time::Instant::now();
        gpu.htod(&src, &buf, 0)?;
        gpu.sync()?;
        secs = t.elapsed().as_secs_f64();
    }
    Ok(64.0 / secs)
}

fn after_cache_shrink<T>(ready: anyhow::Result<()>, run: impl FnOnce() -> anyhow::Result<T>,
    restore: impl FnOnce() -> anyhow::Result<()>) -> anyhow::Result<T> {
    let result = ready.and_then(|()| run());
    let restored = restore();
    result.and_then(|value| restored.map(|()| value))
}

fn image_reuse_keys(tokens: &[u32], keep: usize, draft_head: bool) -> &[u32] {
    if draft_head { return &[]; }
    &tokens[..keep.min(tokens.len().saturating_sub(1))]
}

/// Updates the shortlist out-of-vocabulary sliding window and returns `(new_window, keep_shortlist)`.
/// - Long prompts (`tokens.len() > 64`): only disable when `> 4` AND `> 5%` of tokens fall outside the shortlist
///   (disables immediately for CJK/non-Latin prompts without false-triggering on Unicode symbols in 25K-128K code prompts).
/// - Decode / short sequences (`tokens.len() <= 64`): 64-token rolling bitmask — disables within 5 OOB tokens in a
///   64-token window without false-triggering on scattered Unicode comments over a long reply.
fn update_short_oob(in_set: &[bool], mut win: u64, tokens: &[u32]) -> (u64, bool) {
    if tokens.len() > 64 {
        let oob = tokens.iter().filter(|&&tok| !in_set.get(tok as usize).copied().unwrap_or(false)).count();
        return (win, !(oob > 4 && oob * 20 > tokens.len()));
    }
    for &tok in tokens {
        let miss = !in_set.get(tok as usize).copied().unwrap_or(false);
        win = (win << 1) | u64::from(miss);
        if win.count_ones() > 4 {
            return (win, false);
        }
    }
    (win, true)
}

// v1/v2 snapshots predate the system-state marker and stable model/adapter identity.
const PROMPT_CACHE_VERSION: u32 = 3;

fn kv_kind() -> (String, String) {
    (crate::cuda::kv_k_mode().to_string(), crate::cuda::kv_v_mode().to_string())
}

impl<'a> GpuModel<'a> {
    /// `chunk`: prefill batch in tokens (0 = no batched prefill). `mtp`: load the MTP draft head (needs `nextn`).
    pub fn load(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part(m, gpu, ctx, chunk, vram_margin, k, 0..m.cfg.n_layer, 1, None)
    }

    /// `load` with `n` slots: sequences with their own KV cache and recurrent state each (`ctx` tokens a slot), which
    /// `step_rows` decodes together. No MTP draft head; not for hyper-connection, PLE or QSA models.
    pub fn load_slots(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, n: usize) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part(m, gpu, ctx, chunk, vram_margin, 0, 0..m.cfg.n_layer, n, None)
    }

    /// `load_split` with the same VRAM margin on every device.
    pub fn load_split(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, ns: usize) -> anyhow::Result<GpuModel<'a>> {
        let margins = vec![vram_margin; gpus.len()];
        Self::load_split_auto(m, gpus, ctx, chunk, &margins, None, k, ns, None)
    }

    /// `load` with the layers split over `gpus` in proportion to their free VRAM, or to the shares `split` (`--split`,
    /// or the layer counts `calibrate` chose) when given (each device then fills the rest
    /// of its VRAM with expert slots, keeping its entry of `vram_margin` free), and `ns` slots as in `load_slots`.
    pub fn load_split_margins(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize) -> anyhow::Result<GpuModel<'a>> {
        Self::load_split_auto(m, gpus, ctx, chunk, vram_margin, split, k, ns, None)
    }

    /// `load_split_margins` with `--chunk dynamic`: `auto` is `(min, max)` tokens of the per-prompt prefill slab,
    /// which then shares its arena with the expert pools (see `pf_set`).
    pub fn load_split_auto(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize, auto: Option<(usize, usize)>) -> anyhow::Result<GpuModel<'a>> {
        Self::load_split_from(m, gpus, ctx, chunk, vram_margin, split, k, ns, auto, 0)
    }

    /// `load_split_auto` of the layers `start..` only (the ones before run on `--rpc` workers).
    pub fn load_split_from(m: &'a Model<'a>, gpus: Vec<Box<dyn Backend>>, ctx: usize, chunk: usize, vram_margin: &[usize], split: Option<&[f64]>, k: usize, ns: usize, auto: Option<(usize, usize)>, start: usize) -> anyhow::Result<GpuModel<'a>> {
        ensure!(vram_margin.len() == gpus.len(), "{} VRAM margin(s) for {} device(s)", vram_margin.len(), gpus.len());
        ensure!(split.is_none_or(|s| s.len() == gpus.len()), "{} layer share(s) for {} device(s)", split.map_or(0, |s| s.len()), gpus.len());
        let n = m.cfg.n_layer;
        if gpus.len() == 1 {
            let g = gpus.into_iter().next().unwrap();
            let margin = vram_margin[0];
            let (kk, nn) = if ns > 1 { (0, ns) } else { (k, 1) };
            return Self::load_part(m, g, ctx, chunk, margin, kk, start..n, nn, auto);
        }
        let rates = gpus.iter().map(|g| copy_rate(g.as_ref())).collect::<anyhow::Result<Vec<_>>>()?;
        let free = gpus.iter().map(|g| Ok(g.mem_info()?.0 as f64)).collect::<anyhow::Result<Vec<_>>>()?;
        let share = split.map_or_else(|| free.clone(), <[f64]>::to_vec);
        let total: f64 = share.iter().sum();
        // ponytail: EAGLE3/DFlash read features across multiple layers into one device's buffers; no drafts when split.
        let k = if gpus.len() > 1 && m.cfg.eagle3.is_some() { crate::say!("EAGLE3 draft head: not available with a multi-GPU layer split, decoding without drafts"); 0 }
            else if gpus.len() > 1 && m.cfg.dflash.is_some() { crate::say!("DFlash draft model: not available with a multi-GPU layer split, decoding without drafts"); 0 }
            else { k };
        let ends: Vec<usize> = split_ends(&share, n - start).into_iter().map(|e| e + start).collect();
        // The PLE layers share one history ring, which lives on one device.
        let ple: Vec<usize> = (0..n).filter(|&il| m.w.layer(il, "ple_key.weight").is_ok()).collect();
        let mut parts = vec![];
        for (i, gpu) in gpus.into_iter().enumerate() {
            let r = ends[i]..ends[i + 1];
            ensure!(!r.is_empty(), "device {i} gets no layers ({:.0}% of {n}, free VRAM {:.0} MB; see --split)", 100.0 * share[i] / total, free[i] / 1048576.0);
            ensure!(ple.iter().all(|il| r.contains(il)) || !ple.iter().any(|il| r.contains(il)), "the PLE layers would be split across devices");
            crate::say!("{} ({}): layers {}..{}, host-to-VRAM copy {:.0} MB/s", gpu.device(), gpu.name(), r.start, r.end, rates[i]);
            parts.push(Self::load_part(m, gpu, ctx, chunk, vram_margin[i], k, r, ns, auto)?);
        }
        if auto.is_some() {
            // A part without its arena sized its prefill buffers for its fixed chunk, so it cannot grow with the
            // others: then every part keeps its resting chunk.
            if parts.iter().any(|p| p.pf_auto.is_none()) {
                if parts.iter().any(|p| p.pf_auto.is_some()) {
                    crate::say!("--chunk dynamic: not every device got its expert arena, so this load runs a fixed chunk");
                }
                for p in &mut parts { p.pf_auto = None; }
            }
            let max = parts.iter().filter_map(|p| p.pf_auto).map(|a| a.max).min().unwrap_or(chunk);
            for p in &mut parts { if let Some(a) = p.pf_auto.as_mut() { a.max = max; } }
        }
        // Every part holds the state of every slot (a part short of VRAM takes fewer).
        let fit: Vec<usize> = parts.iter().map(|p| p.slots()).collect();
        ensure!(fit.iter().all(|&s| s == fit[0]), "--parallel {ns}: the devices fit {fit:?} slots; lower --parallel or --ctx");
        // One draft length for every part: each caps it by its own backend's verify rows.
        let k = parts.iter().map(|p| p.k).min().unwrap();
        let nsnap = parts.iter().map(|p| p.nsnap).min().unwrap();
        for p in &mut parts { p.k = k; p.nsnap = nsnap; }
        let reload = parts[0].needs_reload.clone();
        for p in &mut parts { p.needs_reload = reload.clone(); }
        let mut it = parts.into_iter().rev();
        let mut acc = it.next().unwrap();
        for mut p in it { p.next = Some(Box::new(acc)); acc = p; }
        Ok(acc)
    }

    fn load_part(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, range: std::ops::Range<usize>, ns: usize, auto: Option<(usize, usize)>) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part_snap(m, gpu, ctx, chunk, vram_margin, k, range, ns, auto, std::env::var_os("STRATA_SPEC_SNAP").is_some())
    }

    /// `load_part` with the verify snapshots of n-gram drafts on or off (`snap`) instead of `STRATA_SPEC_SNAP`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_part_snap(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, range: std::ops::Range<usize>, ns: usize, auto: Option<(usize, usize)>, snap: bool) -> anyhow::Result<GpuModel<'a>> {
        Self::load_part_with_placement(m, gpu, ctx, chunk, vram_margin, k, range, ns, auto, snap, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_part_with_placement(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, range: std::ops::Range<usize>, ns: usize, auto: Option<(usize, usize)>, snap: bool, stream_spec: Option<(DensePlacementPlan, WeightStreamConfig)>, host_cap: Option<u64>, prefill_kv: Option<kvbits::PrefillKv>) -> anyhow::Result<GpuModel<'a>> {
        let stream_resident = stream_spec.as_ref().map(|(plan, _)| plan.fully_resident_layer_count(m));
        let placement_guard = stream_spec.as_ref().map(|(plan, _)| plan.clone());
        ensure!((1..=255).contains(&ns), "--parallel {ns}: 1 to 255 slots");
        if m.cfg.arch == "minicpm5_moe" {
            ensure!(gpu.name() == "cuda", "MiniCPM5 GPU execution currently requires CUDA");
            ensure!(k == 0 || m.cfg.dflash.is_some(), "MiniCPM5 speculation currently supports only the DFlash draft model; MTP (--mtp without --draft-model) is not implemented");
        }
        let last = range.end == m.cfg.n_layer;
        // Every allocation on this device keeps the margin free, the K/V growth and scratch after the load included.
        // A margin larger than the card asks for no resident experts (the tests pass `usize::MAX / 2` for it); as a floor
        // it would refuse the weights and scratch too, so it only sets the budget there, and the after-load check below skips.
        let floor_on = crate::backend::margin_floor() && gpu.mem_info().is_ok_and(|(_, total)| vram_margin < total);
        if floor_on { gpu.set_vram_margin(vram_margin); }
        if let Some(t) = m.w.g.tensors.values().find(|t| !cpu_only(&t.name)
            && GgmlType::from_u32(t.ty).is_ok_and(|ty| !ty.gpu(gpu.name()) && !f32_up(&t.name, ty))) {
            anyhow::bail!("tensor {} has type {}, which the {} backend does not support yet", t.name, GgmlType::from_u32(t.ty)?.name(), gpu.name());
        }
        let c = &m.cfg;
        if let Some((plan, cfg)) = &stream_spec {
            dense_stream::validate_load(m, &*gpu, range.clone(), ns, k, snap, plan, *cfg)?;
        }
        // The dense weights come from 64 MiB chunks on HIP (2 MiB rounding; see `arena`). The chunks may drop after
        // the load: every view holds its chunk in the `Buf`'s keepalive.
        let arena = arena::WeightArena::new(&*gpu);
        // Prompts run in chunks of 4096 where the chunk follows the room.
        let loras = adapters::Adapters::upload(m, &*gpu, range.clone(), last, if auto.is_some() { chunk.max(4096) } else { chunk }.min(ctx))?;
        let up_use = |name: &str, usage: crate::backend::WeightUse| -> anyhow::Result<GpuTensor> {
            let t = m.w.get(name)?;
            loras.beside(&t, arena.upload_with_use(&*gpu, &t, usage)?)
        };
        let up = |name: &str| -> anyhow::Result<GpuTensor> { up_use(name, crate::backend::WeightUse::Other) };
        let up_mat = |name: &str| -> anyhow::Result<GpuTensor> { up_use(name, crate::backend::WeightUse::Matrix) };
        let auto_min = auto.map_or(0, |(min, _)| min);
        let auto = auto.filter(|&(min, _)| chunk >= min && chunk > 0);
        let blocked = auto.and_then(|_| Self::fixed_chunk_reason(m, ns));
        let auto = auto.filter(|_| blocked.is_none());
        let chunk = match blocked {
            Some(reason) => {
                let chunk = chunk.max(4096.min(ctx));
                crate::say!("--chunk dynamic: {reason} prevents sharing GPU memory with the expert pool, using a fixed chunk of {chunk}");
                chunk
            }
            None if auto_min > chunk => {
                crate::say!("--chunk dynamic: the chunk {chunk} is below the dynamic minimum {auto_min}, so this load uses a fixed chunk");
                chunk
            }
            _ => chunk,
        };
        let (free0_stream, total0_stream) = gpu.mem_info()?;
        let (stream_budget, stream_layout) = match stream_spec {
            Some((plan, cfg)) => {
                let (budget, layout) = dense_stream::prepare_load(m, &*gpu, ctx, chunk, vram_margin, plan, cfg, host_cap, (free0_stream, total0_stream))?;
                (Some(budget), Some((layout, cfg)))
            }
            None => (None, None),
        };
        let (mut dense_stream, stream_tensors) = dense_stream_runtime::initialize(m, &*gpu, stream_layout)?;
        let lt_cache = std::cell::RefCell::new(HashMap::<(usize, String), GpuTensor>::new());
        let lt_use = |il: usize, s: &str, usage: crate::backend::WeightUse| -> anyhow::Result<GpuTensor> {
            if let Some(gt) = stream_tensors.get(&(il, s)) {
                return Ok(gt.clone());
            }
            if let Some(plan) = &placement_guard {
                if !plan.is_resident(il, s) {
                    anyhow::bail!("dense layer streaming: unexpected tensor blk.{il}.{s} not in stream layout");
                }
            }
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il && !m.w.g.tensors.contains_key(&format!("blk.{il}.{s}")) {
                if let Some(cached) = lt_cache.borrow().get(&(p, s.to_string())) {
                    return Ok(cached.clone());
                }
            }
            let t = m.w.layer(il, s)?;
            let gt = loras.beside(&t, arena.upload_with_use(&*gpu, &t, usage)?)?;
            lt_cache.borrow_mut().insert((p, s.to_string()), gt.clone());
            Ok(gt)
        };
        let lt = |il: usize, s: &str| -> anyhow::Result<GpuTensor> { lt_use(il, s, crate::backend::WeightUse::Other) };
        let lt_mat = |il: usize, s: &str| -> anyhow::Result<GpuTensor> { lt_use(il, s, crate::backend::WeightUse::Matrix) };
        let mhc_rows = chunk.min(ctx).max(TMAX);
        let mhc_cache = std::cell::RefCell::new(HashMap::<(usize, String), MhcRouter>::new());
        let mhc_load = |il: usize, prefix: &str| -> anyhow::Result<MhcRouter> {
            let p = c.phys_layer.get(il).copied().unwrap_or(il);
            if p != il && !m.w.g.tensors.contains_key(&format!("blk.{il}.{prefix}.weight")) {
                if let Some(cached) = mhc_cache.borrow().get(&(p, prefix.to_string())) {
                    return Ok(cached.clone());
                }
            }
            let weight = lt_mat(il, &format!("{prefix}.weight"))?;
            let bias = m.w.layer(il, &format!("{prefix}.bias"))?.to_f32();
            let out_dim = bias.len();
            let buf = gpu.zeros::<f32>(32 + mhc_rows * out_dim.max(24))?;
            gpu.put(&bias, &buf, 0)?;
            let router = MhcRouter { weight, buf, out_dim };
            mhc_cache.borrow_mut().insert((p, prefix.to_string()), router.clone());
            Ok(router)
        };
        let hc_read = |p: &str| -> anyhow::Result<HcRead> {
            let norm = up(&format!("{p}norm.weight"))?;
            let mat = |s: &str| up_mat(&format!("{p}{s}.weight"));
            let inject = optional_hc_inject(m, &format!("{p}inject.weight"))?
                .map(|w| arena.upload_with_use(&*gpu, &w, crate::backend::WeightUse::Matrix)).transpose()?;
            Ok(HcRead { norm, down: mat("down")?, up: mat("up")?, inject })
        };
        let hcn = c.hc_n.max(1);
        let (free0, _) = gpu.mem_info()?;
        let uma = gpu.is_uma();
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let channels = c.ssm_d_inner + 2 * nk * dk;
        let kv = c.n_head_kv * c.head_dim;
        // Several slots of a model without experts: each slot's attention KV starts at KV_START positions and doubles
        // when a request needs more (`kv_need`), up to `ctx`, so that short requests do not each hold `ctx` of VRAM.
        // A host-RAM KV layer (STRATA_KV_HOST) keeps its `ctx`: growing allocates in VRAM.
        // `STRATA_KV_GROW_MOE=1` grows the one slot of a model with experts too (the expert slots give up what the KV
        // takes); with `--parallel` each slot of such a model keeps `ctx`.
        let grow_one = ns == 1 && std::env::var_os("STRATA_KV_GROW_MOE").is_some_and(|v| v != "0");
        let grow = (ns > 1 && !c.is_moe() || grow_one) && ctx > KV_START
            && !(0..c.n_layer).any(crate::host_attn::on_host);
        let mut kv0 = if grow { KV_START } else { ctx };
        let k = k.min(gpu.verify_rows() - 1);
        // The draft head goes with the last layers (a split model's last part): it reads their hidden rows.
        let mtp = k > 0 && c.n_nextn > 0 && range.end == c.n_layer;
        // Each slot owns its live state. Leave 512 MiB of scratch, and half the remaining room on MoE
        // models for experts. Snapshot storage is outside this estimate.
        let ns = if ns > 1 {
            // Attention-only models have no convolution state (ssm_conv is zero).
            let delta_bytes = 4 * (c.ssm_conv.saturating_sub(1) * channels + nv * c.ssm_dv() * dk);
            let attn_bytes = |rows, heads, dim| 2 * (gpu.kv_words(rows * heads * dim, dim) + gpu.kv_words_v(rows * heads * dim, dim));
            let on_host = crate::host_attn::on_host;
            let stage_bytes = if std::env::var_os("STRATA_HA_NO_STAGE").is_none()
                && range.clone().any(|il| c.layers[il] == LayerKind::Attn && on_host(il))
            {
                // Host KV disables growth, so the single shared staging pair covers ctx rows.
                attn_bytes(ctx, c.n_head_kv, c.head_dim)
            } else { 0 };
            let per = |rows| {
                let attn = attn_bytes(rows, c.n_head_kv, c.head_dim);
                let draft = if mtp {
                    c.eagle3.as_ref().map_or(attn, |ec| attn_bytes(ctx, ec.n_head_kv, ec.head_dim))
                } else { 0 };
                slot_state_bytes(range.clone(), &c.layers, delta_bytes, attn, uma, on_host) + draft
            };
            let max_lora_rows = TMAX.max(if chunk > 0 && ns > STEP_ROWS { ns.min(128) } else { 0 });
            let w = part_weight_bytes(m, range.clone(), last, gpu.has_lora_rows(), max_lora_rows);
            let room = free0.saturating_sub(w.saturating_add(vram_margin).saturating_add(1 << 29))
                / if c.is_moe() { 2 } else { 1 };
            let room = room.saturating_sub(stage_bytes);
            let fit = |rows| room.checked_div(per(rows)).unwrap_or(ns);
            if grow && fit(kv0) < ns { kv0 = KV_MIN; }
            let fit = fit(kv0).clamp(1, ns);
            if fit < ns { crate::say!("--parallel {ns}: the state of {fit} slots fits in GPU memory; the other requests wait for a free slot"); }
            fit
        } else { ns };
        let qsa_on = c.idx_top_k > 0 && (0..c.n_layer).any(|il| m.w.layer(il, "indexer.k_proj.weight").is_ok());
        if qsa_on { ensure!(c.idx_head_dim == QSA_D && c.idx_n_head == QSA_H, "QSA indexer: {} heads of {} (the GPU kernels take {QSA_H} of {QSA_D})", c.idx_n_head, c.idx_head_dim); }

        let k = k.min(gpu.verify_rows() - 1);
        // Paged KV streaming (--kv-stream): this part's full-attention layers take their KV from a paged pool
        // (KvRuntime) instead of contiguous kc/vc. Qualifying: one slot (the runtime is single-sequence), drafts
        // limited to the MTP head (the `nextn` block at layer n_layer can join the pool as one more logical layer
        // under --kv-stream-mtp ‒ head_paged below ‒ while DFlash and an external draft model do not compose), no
        // host-KV layers, and a non-turbo KV mode (the paged store does not rotate yet). QSA models qualify: each
        // layer streams its selected pages into the shared ring slot just before its attention (Stage C). The pool is
        // allocated before the layers so their kc/vc stay empty; one that does not fit falls back to contiguous.
        let kv_stream = crate::kv_stream::enabled();
        // The paged store/attention kernels implement modes 0..3 (f16/q8/q4/q2); turbo modes and q5 (mode 7) are not paged.
        let unsupported_kv = crate::cuda::kv_k_mode() >= 4 || crate::cuda::kv_v_mode() >= 4;
        let host_kv = (0..c.n_layer).any(crate::host_attn::on_host);
        // The MTP head composes with the paged pool (its layer's contiguous cache is the kv_pl.get fallback);
        // DFlash (its own draft machinery over the main model's states) and a draft without an MTP head do not.
        let mtp_ok = k == 0 || (c.n_nextn > 0 && c.dflash.is_none());
        let grow_moe = std::env::var_os("STRATA_KV_GROW_MOE").is_some_and(|v| v != "0");
        let mut paged_kv = kv_stream && gpu.name() != "metal" && ns == 1 && !grow && mtp_ok && !host_kv && !unsupported_kv && !crate::cuda::llama_numerics()
            && c.arch != "minicpm5_moe" && !grow_moe;
        // The in-file MTP head (il == n_layer) can ride the pool as logical layer n_pl too — opt-in
        // (--kv-stream-mtp, STRATA_KV_STREAM_MTP): its KV then shares the pool's slots, the ping-pong ring banks
        // and the LRU, saving the head's own full-context contiguous cache (at ctx 524288 q8 hd 256 that is
        // ~512 MB) for the expert cache. Off by default: at 450K+ context the graphed contiguous head decodes
        // faster — the pool's eviction churn costs the head's dense history more than the saved VRAM pays. An
        // EAGLE3 companion head (its own geometry + buffers) and a host-KV head layer (its CPU attention reads the
        // contiguous cache) stay contiguous either way.
        let head_paged = paged_kv && std::env::var("STRATA_KV_STREAM_MTP").map_or(false, |v| crate::kv_stream::stream_flag_on(&v))
            && k > 0 && c.n_nextn > 0 && range.end == c.n_layer
            && c.eagle3.is_none() && !crate::host_attn::on_host(c.n_layer);
        if kv_stream && !paged_kv {
            let why = if gpu.name() == "metal" { "Metal".to_string() } else if ns > 1 { format!("--parallel {ns} slots") }
                else if k > 0 { "a draft model".to_string() } else if host_kv { "host-KV layers".to_string() }
                else if crate::cuda::llama_numerics() { "--llama-numerics".to_string() }
                else if c.arch == "minicpm5_moe" { "MiniCPM5".to_string() }
                else if grow { "dynamic KV growth".to_string() } else if grow_moe { "STRATA_KV_GROW_MOE".to_string() }
                else { "unsupported KV modes (turbo/q5)".to_string() };
            crate::say!("gpu_model: --kv-stream is not used here ({why}); the contiguous caches are");
        }
        let mut kvrt = if paged_kv {
            let n_pl = range.clone().filter(|&il| c.layers[il] == LayerKind::Attn).count();
            // The head rides the pool as one more logical layer (its KV rows are the model's: same hd, same mode).
            let n_lay = n_pl + head_paged as usize;
            let (k_row, v_row) = (gpu.kv_words(kv, c.head_dim) * 2, gpu.kv_words_v(kv, c.head_dim) * 2);
            let page_size = crate::kv_stream::PAGE_SIZE;
            let n_pages = ctx.div_ceil(page_size);
            // The resident budget: STRATA_KV_RESIDENT_MIB (--kv-resident-mib), or a quarter of the VRAM the weights
            // and the margin leave (as inkling2's paged pool). The decode budget (STRATA_KV_RESIDENT_MIB_DECODE,
            // --kv-resident-mib-decode) sizes the pool to the larger of the two; prefill keeps the smaller active cap
            // so its streaming stays predictable, and a decode ubatch promotes its attended cold pages into the
            // extra slots instead of re-streaming them every token.
            let mib = std::env::var("STRATA_KV_RESIDENT_MIB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let mib_decode = std::env::var("STRATA_KV_RESIDENT_MIB_DECODE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
            let free_w = free0.saturating_sub(part_weight_bytes(m, range.clone(), last, gpu.has_lora_rows(), TMAX) + vram_margin);
            let resident = if mib > 0 { mib * (1 << 20) } else { free_w / 4 };
            let per_cell = n_lay * (k_row + v_row);
            let n_slots = crate::kv_stream::KvStream::slots_for(resident, per_cell).min(n_pages.max(1));
            let n_slots_decode = if mib_decode > 0 { crate::kv_stream::KvStream::slots_for(resident.max(mib_decode * (1 << 20)), per_cell).min(n_pages.max(1)) } else { n_slots };
            if n_slots == 0 {
                crate::say!("gpu_model: --kv-stream's resident budget ({:.0} MB) fits no pool slot; the contiguous caches are used", resident as f64 / 1048576.0);
                paged_kv = false;
                None
            } else {
                // The ring slot's pages per layer: room for one ubatch's streamed attended pages. QSA's selection can
                // scatter across a long context (a 4K chunk's union spans up to every page it has reached — 272 at
                // 90K tokens — so the slot defaults to the whole context), tunable (STRATA_KV_RING_PAGES); each extra
                // page costs page_size * (k_row + v_row) bytes per layer. The 4096 cap is a full 1M-token context.
                let n_ring = std::env::var("STRATA_KV_RING_PAGES").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v > 0)
                    .unwrap_or_else(|| n_pages.saturating_sub(n_slots).max(1));
                let n_ring = n_ring.min(n_pages.max(1));
                match crate::kv_runtime::KvRuntime::new(gpu.as_ref(), n_lay, n_slots, n_slots_decode, n_ring, 2, page_size, k_row, v_row, n_pages, k_row + v_row) {
                    Ok(rt) => Some(rt),
                    Err(e) => { crate::say!("gpu_model: paged KV pool not allocated ({e:#}); the contiguous caches are used"); paged_kv = false; None }
                }
            }
        } else { None };
        // The pool slot of each full-attention layer of this part (the Attn layers of `range`, in order); None
        // elsewhere. The paged head (layer n_layer) takes the slot after them.
        let mut n_pl = 0usize;
        let mut kv_pl: Vec<Option<usize>> = (0..c.n_layer).map(|il| {
            if paged_kv && range.contains(&il) && c.layers[il] == LayerKind::Attn { let p = n_pl; n_pl += 1; Some(p) } else { None }
        }).collect();
        if paged_kv && head_paged { kv_pl.push(Some(n_pl)); }
        // The draft head goes with the last layers (a split model's last part): it reads their hidden rows.
        let mtp = k > 0 && c.n_nextn > 0 && range.end == c.n_layer;
        let nsnap = if k > 0 && snap && c.n_nextn > 0 {
            // N-grams beside the head (`hybrid_spec_step`) may draft past `--mtp`.
            k.max(HYBRID_DRAFTS.min(gpu.verify_rows() - 1)).min(SNAP_MAX)
        } else if k > 0 {
            k.min(SNAP_MAX)
        } else if snap {
            SNAP_MAX.min(gpu.verify_rows() - 1)
        } else {
            0
        };
        let load_layer = |il: usize, kind: LayerKind| -> anyhow::Result<Layer> {
            let mixer = if kind == LayerKind::Delta {
                Mixer::Delta {
                    qkv: lt_mat(il, "attn_qkv.weight")?, gate: lt_mat(il, "attn_gate.weight")?, beta: lt_mat(il, "ssm_beta.weight")?,
                    alpha: lt_mat(il, "ssm_alpha.weight")?, dt_bias: lt(il, "ssm_dt.bias")?, a: lt(il, "ssm_a")?,
                    conv_w: lt(il, "ssm_conv1d.weight")?, norm: lt(il, "ssm_norm.weight")?, out: lt_mat(il, "ssm_out.weight")?,
                    conv: (0..ns).map(|_| gpu.zeros::<f32>((c.ssm_conv - 1) * channels)).collect::<anyhow::Result<_>>()?,
                    s: (0..ns).map(|_| gpu.zeros::<f32>(nv * c.ssm_dv() * dk)).collect::<anyhow::Result<_>>()?,
                    snap: if nsnap > 0 {
                        let stride = gpu.delta_snap_stride().max(1);
                        Some((
                            gpu.zeros::<f32>(nsnap * (c.ssm_conv - 1) * channels)?,
                            gpu.zeros::<f32>(nsnap.div_ceil(stride) * c.ssm_d_inner * dk)?,
                            gpu.zeros::<f32>(TMAX * channels)?,
                            gpu.zeros::<f32>(TMAX * nv)?,
                            gpu.zeros::<f32>(TMAX * nv)?,
                        ))
                    } else { None },
                }
            } else {
                let qsa_layer = qsa_on && il < c.n_layer && m.w.layer(il, "indexer.k_proj.weight").is_ok();
                // The MTP head's layer keeps its cache in VRAM (see `mtp_forward`): its verify rows decode on the GPU.
                let head = il >= c.n_layer;
                // The CPU attention runs only for a dense layer on the host: not a sparse one, no sinks and no window
                // (the decode path tests the same conditions), and not with the KV window dropping positions.
                let cpu_reads = !head && !qsa_layer && !c.attn_sinks && !c.swa.get(il).copied().unwrap_or(false)
                    && !std::env::var_os("STRATA_KV_WINDOW").is_some_and(|v| v != "0");
                Mixer::Attn {
                    q: lt_mat(il, "attn_q.weight")?, k: lt_mat(il, "attn_k.weight")?, v: lt_mat(il, "attn_v.weight")?,
                    qn: if c.arch == "minicpm5_moe" { None } else { Some(lt(il, "attn_q_norm.weight")?) },
                    kn: if c.arch == "minicpm5_moe" { None } else { Some(lt(il, "attn_k_norm.weight")?) },
                    gate: if c.arch == "minicpm5_moe" { Some(lt_mat(il, "attn_gate.weight")?) } else { None },
                    o: lt_mat(il, "attn_output.weight")?,
                    sink: if c.attn_sinks { Some(lt(il, "attn_sinks.weight")?) } else { None },
                    // The paged pool holds these layers' KV instead (kvrt Some): the contiguous caches stay empty.
                    // The paged MTP head (head_paged: layer n_layer rides the pool as the last logical layer) empties
                    // too; an unpaged head (no --kv-stream, EAGLE3, host-KV, turbo) keeps its contiguous cache.
                    kc: if let Some(buf) = &prefill_kv {
                        vec![buf.view(il, 0, ctx * kv * 2)?]
                    } else if paged_kv && (il < c.n_layer || head_paged) { vec![] } else { (0..ns).map(|_| if head { gpu.alloc(gpu.kv_words(kv0 * kv, c.head_dim) * 2) } else { kv_alloc(gpu.as_ref(), il, gpu.kv_words(kv0 * kv, c.head_dim) * 2, cpu_reads) }).collect::<anyhow::Result<_>>()? },
                    vc: if let Some(buf) = &prefill_kv {
                        vec![buf.view(il, 1, ctx * kv * 2)?]
                    } else if paged_kv && (il < c.n_layer || head_paged) { vec![] } else { (0..ns).map(|_| if head { gpu.alloc(gpu.kv_words_v(kv0 * kv, c.head_dim) * 2) } else { kv_alloc(gpu.as_ref(), il, gpu.kv_words_v(kv0 * kv, c.head_dim) * 2, cpu_reads) }).collect::<anyhow::Result<_>>()? },
                    qsa: if qsa_layer {
                        Some(Qsa {
                            kp: lt_mat(il, "indexer.k_proj.weight")?, qp: lt_mat(il, "indexer.q_proj.weight")?,
                            kn: lt(il, "indexer.k_norm.weight")?, qn: lt(il, "indexer.q_norm.weight")?,
                            // Rows of 128 floats per position, as the KV rows (`kv_bufs`): ctx / 4 blocks of 512.
                            pool: (0..ns).map(|_| gpu.zeros::<f32>(ctx * QSA_D / QSA_POOL)).collect::<anyhow::Result<_>>()?, ring: (4 * il * QSA_RING) as u64,
                        })
                    } else { None },
                }
            };
            let ffn = if c.is_moe_layer(il) {
                let shared = if m.w.layer(il, "ffn_up_shexp.weight").is_ok() {
                    Some(Shared {
                        gate_inp: lt_mat(il, "ffn_gate_inp_shexp.weight").ok(), gate: lt_mat(il, "ffn_gate_shexp.weight")?,
                        up: lt_mat(il, "ffn_up_shexp.weight")?, down: lt_mat(il, "ffn_down_shexp.weight")?,
                    })
                } else { None };
                Ffn::Moe { router: lt_mat(il, "ffn_gate_inp.weight")?, shared, bias: if c.arch == "minicpm5_moe" { Some(lt(il, "exp_probs_b.bias")?) } else { None } }
            } else {
                Ffn::Dense { gate: lt_mat(il, "ffn_gate.weight")?, up: lt_mat(il, "ffn_up.weight")?, down: lt_mat(il, "ffn_down.weight")? }
            };
            let hc = if c.hc_n > 0 { Some([hc_read(&format!("blk.{il}.hc_attn_"))?, hc_read(&format!("blk.{il}.hc_ffn_"))?]) } else { None };
            let mk = c.mhc_layer_kinds.get(il).copied().unwrap_or(0);
            let mhc = if c.mhc_streams > 0 && mk != 0 {
                Some((mk, mhc_load(il, "mhc_attn")?, mhc_load(il, "mhc_ffn")?))
            } else {
                None
            };
            let ple = if m.w.layer(il, "ple_key.weight").is_ok() {
                let conv = if stream_tensors.contains_key(&(il, "ple_conv1d.weight")) {
                    lt(il, "ple_conv1d.weight")?
                } else {
                    let kw = m.w.layer(il, "ple_conv1d.weight")?;
                    let conv = gpu.zeros::<f32>(kw.rows * kw.cols)?;
                    gpu.put(&kw.to_f32(), &conv, 0)?;
                    GpuTensor::new(GgmlType::F32, kw.rows, kw.cols, conv)
                };
                Some(Ple {
                    key: lt_mat(il, "ple_key.weight")?, value: lt_mat(il, "ple_value.weight")?, norm_key: lt(il, "ple_norm_key.weight")?,
                    norm_query: lt(il, "ple_norm_query.weight")?, norm_conv: lt(il, "ple_norm_conv.weight")?,
                    conv,
                })
            } else { None };
            let (attn_norm, post_norm) = if hc.is_some() { (None, None) } else { (Some(lt(il, "attn_norm.weight")?), Some(lt(il, "post_attention_norm.weight")?)) };
            Ok(Layer { attn_norm, post_norm, hc, mhc, ple, mixer, ffn })
        };
        let layers = range.clone().map(|il| load_layer(il, c.layers[il])).collect::<anyhow::Result<Vec<_>>>()?;
        let (output_norm, output_hc) = if !last { (None, None) } else if c.hc_n > 0 { (None, Some(hc_read("output_hc_")?)) } else { (Some(up("output_norm.weight")?), None) };
        let ple_ring = if c.n_embd_ple > 0 {
            Some((0..ns).map(|_| Ok((gpu.zeros::<f32>(16 * hcn * c.n_embd)?, gpu.zeros::<f32>(16 * hcn * c.n_embd)?))).collect::<anyhow::Result<Vec<_>>>()?)
        } else { None };
        let mut output_lora: Vec<LoraDown> = Vec::new();
        let output = if last {
            // One way only: beside the matrix like every other adapter (`Adapters`), or, where the backend has no such step (Metal), below.
            let mut out_adapters = Vec::new();
            if !m.adapters_beside() && let Ok(base) = m.w.get("output.weight") {
                for l in &m.loras {
                    if let Some(e) = l.entries.get("output.weight")
                        && e.n_expert == 1 && base.cols == e.in_dim && base.rows == e.out_dim
                    {
                        let mult = if l.alpha > 0.0 { l.scale * l.alpha / e.rank as f32 } else { l.scale };
                        out_adapters.push((mult, e));
                    }
                }
            }
            if !out_adapters.is_empty() && gpu.has_lora_rows() && c.hadamard.is_none() {
                let up_f32 = |v: &[Vec<f32>]| -> anyhow::Result<Buf> {
                    let f = v.concat();
                    let b = gpu.zeros::<f32>(f.len())?;
                    gpu.put(&f, &b, 0)?;
                    Ok(b)
                };
                for (mult, e) in out_adapters {
                    output_lora.push(LoraDown { mult, rank: e.rank, nexp: 1, a: up_f32(&e.a)?, b: up_f32(&e.b)? });
                }
                crate::say!("lora: output.weight ({} adapter(s)) applied at runtime on GPU", output_lora.len());
                Some(up_mat("output.weight")?)
            } else if !out_adapters.is_empty() {
                use rayon::prelude::*;
                let base = m.w.get("output.weight")?;
                let need = (base.rows as u64).checked_mul(base.cols as u64).and_then(|n| n.checked_mul(4))
                    .ok_or_else(|| anyhow::anyhow!("lora: output.weight F32 size overflow"))?;
                if let Some(avail) = crate::memory::available_ram() {
                    anyhow::ensure!(
                        need < avail,
                        "lora: output.weight takes {} MB of host RAM as F32 once applied, and only {} MB is available",
                        need >> 20, avail >> 20
                    );
                }
                let mut w = base.to_f32();
                for (mult, e) in out_adapters {
                    let (a, b, rank, in_dim) = (&e.a[0], &e.b[0], e.rank, e.in_dim);
                    w.par_chunks_mut(in_dim).enumerate().for_each(|(o, row)| {
                        for r in 0..rank {
                            let c = mult * b[o * rank + r];
                            for (wv, av) in row.iter_mut().zip(&a[r * in_dim..(r + 1) * in_dim]) { *wv += c * av; }
                        }
                    });
                }
                let b = gpu.alloc(w.len() * std::mem::size_of::<f32>())?;
                gpu.put(&w, &b, 0)?;
                Some(GpuTensor::new(GgmlType::F32, base.rows, base.cols, b))
            } else {
                Some(up_mat("output.weight").or_else(|_| up_use("token_embd.weight", crate::backend::WeightUse::Embedding))?)
            }
        } else { None };
        let dflash = if k > 0 && last && ns == 1 {
            if let Some(dc) = c.dflash.clone() {
                dflash_check(m, &dc, gpu.name())?;
                let df_kv = dc.n_head_kv * dc.head_dim;
                let df_q = dc.n_head * dc.head_dim;
                let df_attp = dc.n_head * ATT_SPLITS * (dc.head_dim + 2);
                let mut dl_layers = Vec::with_capacity(dc.n_layer);
                for il in 0..dc.n_layer {
                    let df_other = |s: &str| {
                        let t = m.w.get(&format!("dflash.blk.{il}.{s}.weight"))?;
                        let gt = upload_f32_operand(&*gpu, &arena, &t)?;
                        arena.record_owned(gt.buf(), gpu.name());
                        Ok::<_, anyhow::Error>(gt)
                    };
                    let df_mat = |s: &str| {
                        let t = m.w.get(&format!("dflash.blk.{il}.{s}.weight"))?;
                        let gt = gpu.upload_with_use(&t, crate::backend::WeightUse::Matrix)?;
                        arena.record_owned(gt.buf(), gpu.name());
                        Ok::<_, anyhow::Error>(gt)
                    };
                    dl_layers.push(DFlashLayer {
                        attn_norm: df_other("attn_norm")?,
                        q: df_mat("attn_q")?,
                        k: df_mat("attn_k")?,
                        v: df_mat("attn_v")?,
                        qn: df_other("attn_q_norm")?,
                        kn: df_other("attn_k_norm")?,
                        o: df_mat("attn_output")?,
                        post_norm: df_other("ffn_norm")?,
                        gate: df_mat("ffn_gate")?,
                        up: df_mat("ffn_up")?,
                        down: df_mat("ffn_down")?,
                        attn_conv: if dc.conv_kernel_size > 0 {
                            Some(DFlashConv { base: df_other("attn_conv_base")?, proj: df_mat("attn_conv_proj")? })
                        } else { None },
                        mlp_conv: if dc.conv_kernel_size > 0 {
                            Some(DFlashConv { base: df_other("mlp_conv_base")?, proj: df_mat("mlp_conv_proj")? })
                        } else { None },
                        kc: (0..ns).map(|_| gpu.zeros::<u16>(gpu.kv_words(ctx * df_kv, dc.head_dim))).collect::<anyhow::Result<_>>()?,
                        vc: (0..ns).map(|_| gpu.zeros::<u16>(gpu.kv_words_v(ctx * df_kv, dc.head_dim))).collect::<anyhow::Result<_>>()?,
                        is_swa: dc.layer_swa.get(il).copied().unwrap_or(false),
                    });
                }
                let swa_cnt = dl_layers.iter().filter(|l| l.is_swa).count();
                let markov = if dc.sample_from_anchor && m.w.get("dflash.markov_w1.weight").is_ok() && m.w.get("dflash.markov_w2.weight").is_ok() {
                    let w1t = m.w.get("dflash.markov_w1.weight")?;
                    let w2t = m.w.get("dflash.markov_w2.weight")?;
                    anyhow::ensure!(w1t.ty == w2t.ty && w1t.cols == w2t.cols && w1t.rows == w2t.rows && w2t.rows == c.n_vocab,
                        "DSpark markov weights: w1 {}x{} {}, w2 {}x{} {}, target vocab {}", w1t.cols, w1t.rows, w1t.ty.name(), w2t.cols, w2t.rows, w2t.ty.name(), c.n_vocab);
                    let rank = w1t.cols;
                    let conf = match m.w.get("dflash.conf_proj.weight") {
                        Ok(ct) => {
                            let mut cw = vec![0f32; ct.cols];
                            let rb = ct.row_bytes();
                            anyhow::ensure!(ct.rows == 1 && rb <= ct.data.len() && cw.len() == dc.n_embd + rank,
                                "DSpark conf_proj.weight: {}x{} {}, expected {} features (n_embd {} + rank {})",
                                ct.cols, ct.rows, ct.ty.name(), dc.n_embd + rank, dc.n_embd, rank);
                            crate::quant::dequant_row(ct.ty, &ct.data[..rb], &mut cw);
                            let cb = match m.w.get("dflash.conf_proj.bias") {
                                Ok(bt) => {
                                    anyhow::ensure!(bt.ty == GgmlType::F32 && bt.data.len() >= 4,
                                        "DSpark conf_proj.bias: {} {} bytes", bt.ty.name(), bt.data.len());
                                    f32::from_le_bytes(bt.data[..4].try_into().unwrap())
                                }
                                Err(_) => 0.0,
                            };
                            Some((cw, cb))
                        }
                        Err(_) => None,
                    };
                    Some(DSparkMarkov {
                        w1_ty: w1t.ty,
                        w1_raw: w1t.data.to_vec(),
                        w2: up_mat("dflash.markov_w2.weight")?,
                        rank,
                        w1buf: gpu.zeros::<f32>(rank)?,
                        bias: gpu.zeros::<f32>(c.n_vocab)?,
                        amax: gpu.zeros::<i32>(1)?,
                        conf,
                    })
                } else { None };
                // The DSpark markov bias spans the whole target vocab, so it cannot be added to shortlist-narrowed
                // logits: with a markov head the shortlist stays off.
                let short = if markov.is_some() || (!output_lora.is_empty() && !gpu.supports_lora_rows_subset()) { None } else { build_shortlist(m, &*gpu, output.as_ref())? };
                let has_short = short.is_some();
                let selector = if dc.selector_rank > 0 {
                    let pt = m.w.get("dflash.selector.pred_codebook.weight")?;
                    let st = m.w.get("dflash.selector.succ_codebook.weight")?;
                    Some(DFlash2Selector {
                        hidden_proj: up_mat("dflash.selector.hidden_proj.weight")?,
                        h_proj: gpu.zeros::<f32>(TMAX * dc.selector_rank)?,
                        pred_raw: pt.data.to_vec(),
                        pred_ty: pt.ty,
                        succ_raw: st.data.to_vec(),
                        succ_ty: st.ty,
                        rank: dc.selector_rank,
                        top_k: dc.selector_top_k.max(1),
                    })
                } else { None };
                let conv_dyn_len = if dc.conv_kernel_size > 0 && dc.conv_group_size > 0 {
                    TMAX * 2 * dc.conv_kernel_size * (dc.n_embd / dc.conv_group_size)
                } else { 1 };
                crate::detail!(
                    "DFlash{} block-diffusion drafter loaded: {} layers (SWA={swa_cnt}, full={}), block_size={}, k={k}, w={}, target_layers={:?}, markov_rank={}, conf_head={}",
                    if selector.is_some() { "2" } else { "" },
                    dc.n_layer,
                    dc.n_layer - swa_cnt,
                    dc.block_size,
                    dl_layers.first().map_or("?", |l| l.q.ty.name()),
                    dc.target_layer_ids,
                    markov.as_ref().map_or(0, |mk| mk.rank),
                    markov.as_ref().is_some_and(|mk| mk.conf.is_some()),
                );
                Some(DFlashGpu {
                    fc: up_mat("dflash.fc.weight")?,
                    hidden_norm: upload_f32_operand(&*gpu, &arena, &m.w.get("dflash.hidden_norm.weight")?)?,
                    norm: upload_f32_operand(&*gpu, &arena, &m.w.get("dflash.norm.weight")?)?,
                    layers: dl_layers,
                    feat: gpu.zeros::<f32>(TMAX * dc.target_layer_ids.len() * c.n_embd)?,
                    // hc_mix indexes its gate buffer per position (g[t*hc*n + c*n + i]), so it needs
                    // TMAX rows; 12.0 => sigmoid ~ 1 => plain stream mean.
                    dfg: { let n = (TMAX * c.hc_n * c.n_embd).max(1); let b = gpu.zeros::<f32>(n)?; gpu.put(&vec![12.0f32; n], &b, 0)?; b },
                    dfm: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    th: gpu.zeros::<f32>(TMAX * dc.n_embd)?,
                    x: gpu.zeros::<f32>(TMAX * dc.n_embd)?,
                    h: gpu.zeros::<f32>(TMAX * dc.n_embd)?,
                    h2: gpu.zeros::<f32>(if dc.conv_kernel_size > 0 { TMAX * dc.n_embd } else { 1 })?,
                    conv_dyn: gpu.zeros::<f32>(conv_dyn_len)?,
                    q: gpu.zeros::<f32>(TMAX * df_q)?,
                    k: gpu.zeros::<f32>(dc.n_layer.max(1) * TMAX * df_kv)?,
                    k_ctx: gpu.zeros::<f32>(dc.n_layer.max(1) * TMAX * df_kv)?,
                    v_ctx: gpu.zeros::<f32>(dc.n_layer.max(1) * TMAX * df_kv)?,
                    att: gpu.zeros::<f32>(TMAX * df_q)?,
                    attp: gpu.zeros::<f32>(TMAX * df_attp)?,
                    ge: gpu.zeros::<f32>(TMAX * dc.n_ff)?,
                    ue: gpu.zeros::<f32>(TMAX * dc.n_ff)?,
                    ctx_step: gpu.zeros::<i32>(2 * TMAX)?,
                    step_swa: gpu.zeros::<i32>(2 * TMAX)?,
                    step_full: gpu.zeros::<i32>(2 * TMAX)?,
                    selector,
                    markov,
                    pos: 0,
                    pend_ctx: 0,
                    short,
                    short_oob: std::cell::Cell::new(0),
                    use_short: std::cell::Cell::new(has_short),
                    cur_block: std::cell::Cell::new(dc.block_size),
                    low_streak: std::cell::Cell::new(0),
                    gate: std::cell::Cell::new(DraftGate::default()),
                    cfg: dc,
                })
            } else { None }
        } else { None };
        let mut pin_guard = LoadPinGuard { gpu: &*gpu, cache: None, pinned_host: Vec::new() };
        let mtp_head = if mtp {
            let il = c.n_layer;
            if let Some(ec) = c.eagle3.clone() {
                let eg_kv = ec.n_head_kv * ec.head_dim;
                let layer = Layer {
                    attn_norm: None,
                    post_norm: Some(lt(il, "post_attention_norm.weight")?),
                    hc: None,
                    mhc: None,
                    ple: None,
                    mixer: Mixer::Attn {
                        q: lt_mat(il, "attn_q.weight")?,
                        k: lt_mat(il, "attn_k.weight")?,
                        v: lt_mat(il, "attn_v.weight")?,
                        qn: Some(lt(il, "nextn.enorm.weight")?),
                        kn: Some(lt(il, "nextn.hnorm.weight")?),
                        gate: None,
                        o: lt_mat(il, "attn_output.weight")?,
                        // The head's cache stays in VRAM: its verify rows decode on the GPU, and a host-backed head
                        // would run its whole cache on the CPU every step (see `mtp_forward`).
                        kc: (0..ns).map(|_| gpu.alloc(gpu.kv_words(ctx * eg_kv, ec.head_dim) * 2)).collect::<anyhow::Result<_>>()?,
                        vc: (0..ns).map(|_| gpu.alloc(gpu.kv_words_v(ctx * eg_kv, ec.head_dim) * 2)).collect::<anyhow::Result<_>>()?,
                        qsa: None,
                        sink: None,
                    },
                    ffn: Ffn::Dense {
                        gate: lt_mat(il, "ffn_gate.weight")?,
                        up: lt_mat(il, "ffn_up.weight")?,
                        down: lt_mat(il, "ffn_down.weight")?,
                    },
                };
                let attp_len = ec.n_head * ATT_SPLITS * (ec.head_dim + 2);
                let eg = Eagle3Gpu {
                    fc: lt_mat(il, "eagle3.fc.weight")?,
                    output: lt_mat(il, "eagle3.output.weight")?,
                    feat: gpu.zeros::<f32>(TMAX * 3 * c.n_embd)?,
                    cur_g: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    q: gpu.zeros::<f32>(TMAX * ec.n_head * ec.head_dim)?,
                    k: gpu.zeros::<f32>(TMAX * eg_kv)?,
                    v: gpu.zeros::<f32>(TMAX * eg_kv)?,
                    att: gpu.zeros::<f32>(TMAX * ec.n_head * ec.head_dim)?,
                    attp: gpu.zeros::<f32>(TMAX * attp_len)?,
                    ge: gpu.zeros::<f32>(TMAX * ec.n_ff)?,
                    ue: gpu.zeros::<f32>(TMAX * ec.n_ff)?,
                    cfg: ec,
                };
                Some(MtpHead {
                    layer,
                    eh_proj: None,
                    enorm: lt(il, "nextn.enorm.weight")?,
                    hnorm: lt(il, "nextn.hnorm.weight")?,
                    head_norm: Some(lt(il, "nextn.shared_head_norm.weight")?),
                    hc_head: None,
                    worker: None,
                    step_buf: gpu.zeros::<i32>(2 * TMAX)?,
                    rope_buf: gpu.zeros::<i32>(2 * TMAX)?,
                    emb: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    eh: gpu.zeros::<f32>(TMAX * 2 * c.n_embd)?,
                    x: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    pos: 0,
                    eagle: Some(eg),
                    saved_x: gpu.zeros::<f32>(c.n_embd)?,
                    pend: vec![],
                    adapt_window: 0x0FFF,
                    adapt_skip: 0,
                    short: None,
                    short_oob: std::cell::Cell::new(0),
                    use_short: std::cell::Cell::new(false),
                })
            } else {
                let short = if !output_lora.is_empty() && !gpu.supports_lora_rows_subset() { None } else { build_shortlist(m, &*gpu, output.as_ref())? };
                let has_short = short.is_some();
                Some(MtpHead {
                    layer: load_layer(il, LayerKind::Attn)?,
                    eh_proj: Some(lt_mat(il, "nextn.eh_proj.weight")?),
                    enorm: lt(il, "nextn.enorm.weight")?,
                    hnorm: lt(il, "nextn.hnorm.weight")?,
                    head_norm: if c.hc_n > 0 { None } else { Some(lt(il, "nextn.shared_head_norm.weight")?) },
                    hc_head: if c.hc_n > 0 { Some(hc_read(&format!("blk.{il}.nextn.hc_head_"))?) } else { None },
                    // A dense head never raises the worker's mailbox: a worker there would wait on it forever (#141).
                    // SAFETY: `m: &'a Model<'a>` is borrowed for `'a`, keeping `*m` alive and at a stable
                    // address while `GpuModel<'a>` (and `MtpHead`) lives; `GpuModel::drop` (and `MtpHead`'s
                    // field drop order) stops and joins the worker before backend teardown and before `'a`
                    // ends, and any early error in `load_part` drops `mtp_head` before returning.
                    worker: if c.is_moe_layer(c.n_layer) { Some(unsafe { CpuWorker::new(m, &*gpu, vec![c.n_layer])? }) } else { None },
                    step_buf: gpu.zeros::<i32>(2 * TMAX)?,
                    rope_buf: gpu.zeros::<i32>(2 * TMAX)?,
                    emb: gpu.zeros::<f32>(TMAX * c.n_embd)?,
                    eh: gpu.zeros::<f32>(TMAX * 2 * hcn * c.n_embd)?,
                    x: gpu.zeros::<f32>(TMAX * hcn * c.n_embd)?,
                    pos: 0,
                    eagle: None,
                    saved_x: gpu.zeros::<f32>(hcn * c.n_embd)?,
                    pend: vec![],
                    adapt_window: 0x0FFF,
                    adapt_skip: 0,
                    short,
                    short_oob: std::cell::Cell::new(0),
                    use_short: std::cell::Cell::new(has_short),
                })
            }
        } else { None };

        let ke = c.n_expert_used.max(1);
        let mut sizes = decode_sizes(c, ke, qsa_on);
        let mhc_ones = if c.mhc_streams > 0 {
            let d = c.mhc_streams * c.n_embd;
            let b = gpu.zeros::<f32>(d)?;
            gpu.put(&vec![1.0f32; d], &b, 0)?;
            Some(b)
        } else {
            None
        };
        let hada = match &c.hadamard {
            Some(r) => {
                // ponytail: the rotated inputs stay floats. A rotated file with int8-input expert types needs a
                // `quant_xq` of "hr" and of the rotated SwiGLU output.
                for (name, info) in &m.w.g.tensors {
                    if name.contains("_exps.") && !GgmlType::from_u32(info.ty)?.float_x() {
                        anyhow::bail!("{name}: a rotated (prism.hadamard) expert matrix of type {} runs only on the CPU", GgmlType::from_u32(info.ty)?.name());
                    }
                }
                let up = |n: usize| -> anyhow::Result<Buf> { let b = gpu.zeros::<f32>(n)?; gpu.put(r.signs(n), &b, 0)?; Ok(b) };
                if r.dense {
                    // A dense file rotates the inputs of its mixer and FFN matrices; the attention and ssm_out inputs go
                    // through "hr" at their own width: n_embd (signs 0) or one other width for both (signs 2; Ternary
                    // Bonsai 2.5 27B: 6144 against an n_embd of 5120).
                    let w = dense_hadamard_extra_width(c)?;
                    sizes.push(("hr", w.max(c.n_embd)));
                    Some([up(c.n_embd)?, up(c.n_ff)?, up(w)?])
                } else {
                    sizes.push(("hr", c.n_embd));
                    Some([up(c.n_embd)?, up(c.n_ff_exp)?, up(c.n_embd)?]) // signs 2 unused: no attention rotation
                }
            }
            None => None,
        };
        let mut bufs = sizes.into_iter().map(|(name, n)| Ok((name, gpu.zeros::<f32>(TMAX * n)?))).collect::<anyhow::Result<HashMap<_, _>>>()?;
        // The value-head order the ssm_out of a dense rotated file reads (`config::Hadamard::ssm_out_perm`).
        if let Some(perm) = c.hadamard.as_ref().filter(|r| r.dense).and_then(|r| r.ssm_out_perm(c.ssm_d_inner, c.ssm_n_group, c.ssm_dt_rank)) {
            let b = gpu.zeros::<u32>(perm.len())?;
            gpu.put(&perm, &b, 0)?;
            bufs.insert("hperm", b);
        }
        let (x, logits, ids) = (gpu.zeros::<f32>(TMAX * hcn * c.n_embd)?, gpu.zeros::<f32>(TMAX * c.n_vocab)?, gpu.zeros::<i32>(TMAX * ke)?);
        let amax = gpu.zeros::<i32>(TMAX)?;
        let (slots, step_buf) = (gpu.zeros::<i32>(TMAX * ke)?, gpu.zeros::<i32>(2 * TMAX)?);
        let ple_step = gpu.zeros::<i32>(2)?;
        let rope_buf = gpu.zeros::<i32>(2 * TMAX)?;
        let gpu_mrope = gpu.zeros::<i32>(8)?;
        let pf_min = chunk.min(ctx);
        let pf_slab_rest = prefill::Scratch::slab_bytes(m, pf_min);
        let auto_cap = auto.map_or(ctx, |(_, cap)| if cap == 0 { ctx } else { cap.min(ctx) });
        let qsa_rows = auto_cap.max(pf_min).next_multiple_of(64);
        let qsa_reserve = if qsa_on {
            4 * qsa_rows * (c.idx_top_k + QSA_POOL + 1) + 4 * qsa_rows * (ctx / QSA_POOL + 1).div_ceil(32)
        } else { 0 };
        let att_reserve = 2 * ctx * c.n_head_kv * c.head_dim * 2 + (768 << 20) + qsa_reserve + (384 << 20) + (384 << 20);
        let pf_extras = prefill::Scratch::extra_bytes(m, auto_cap.min(ctx));
        // Under an enforced margin the arena leaves room on top of it for the buffers made after it (a margin above
        // `att_reserve` used to hide them there, and the check after the load then halved the chunk): the QSA scratch
        // (`QsaBufs`: `sel` and `mask` are `qsa_reserve`, plus `score` and each slot's `ring` and `saved`), the int8
        // activation scratch the first prompt grows at the largest chunk (`lazy_scratch`, two buffers) and the prefill
        // buffers outside the slab (`pf_extras`, up to six). Each rounds up to a 2 MiB granule on HIP; on the other
        // backends that over-reserves a few MB.
        let post_arena = if floor_on {
            let (qsa, qsa_bufs) = if qsa_on {
                (qsa_reserve + 4 * QSA_ROWS.max(TMAX) * (ctx / QSA_POOL) + 2 * ns * 4 * c.n_layer * QSA_RING, 3 + 2 * ns)
            } else { (0, 0) };
            let saved_bytes: usize = if ns == 1 { saved_lens(&layers).map(|(c, s)| c + s).sum() } else { 0 };
            qsa + saved_bytes + lazy_scratch(c, auto_cap) + ((qsa_bufs + 2 + 6) << 21)
        } else { 0 };
        let held = (vram_margin + post_arena).max(1536 << 20).max(att_reserve);
        let draft_reserve = m.draft_model.as_deref().map_or(0, |dm| {
            let d = &dm.cfg;
            let nattn = d.layers.iter().filter(|&&k| k == LayerKind::Attn).count();
            let dense: usize = dm.w.g.tensors.values().filter(|t| !t.name.contains("exps"))
                .map(|t| dm.w.g.bytes(t).len()).sum();
            dense + 2 * nattn * ctx * d.n_head_kv * d.head_dim * 2 + prefill::Scratch::bytes_for(dm, 4096.min(ctx))
        });
        let arena_bytes = if auto.is_some() && c.is_moe() && m.loras.is_empty() {
            (&*gpu).mem_info()?.0.saturating_sub(held).saturating_sub(pf_extras).saturating_sub(draft_reserve)
        } else {
            0
        };
        let pf_max = match auto {
            Some(_) if arena_bytes > pf_slab_rest + (64 << 20) => {
                prefill::Scratch::fit_chunk(m, arena_bytes - pf_slab_rest, pf_min, auto_cap.max(pf_min))
            }
            _ => pf_min,
        };
        // Hyper-connection prefill scratch is ~4x larger a token, so a large chunk leaves fewer expert slots: qwen4exp at
        // 943 tokens (warm) prefills 447 tok/s with 1024, 347 with 4096. Long prompts gain (each chunk restages the experts
        // not resident: Flash-Next at 4764 tokens 132 -> 158 tok/s on a 3060), so `calibrate` picks per machine.
        // Routed-expert LoRA factors go to the device before the expert budget is taken. The old path (host deltas in
        // `apply_lora_gpu_down`, no graphs, no chunked prefill) stays where the backend has no `lora_rows` (Vulkan) or
        // the experts read rotated inputs.
        let has_exp_lora = m.loras.iter().flat_map(|l| l.entries.keys()).any(|n| n.ends_with(".ffn_down_exps.weight"));
        let lora_host = has_exp_lora && !gpu.has_lora_rows() || !m.loras.is_empty() && c.hadamard.is_some();
        let mut lora_down: HashMap<usize, Vec<LoraDown>> = HashMap::new();
        let mut lora_tmp = None;
        if has_exp_lora && !lora_host {
            let up = |v: &[Vec<f32>]| -> anyhow::Result<Buf> { let f = v.concat(); let b = gpu.zeros::<f32>(f.len())?; gpu.put(&f, &b, 0)?; Ok(b) };
            let mut rank = 0;
            for l in &m.loras {
                for (name, e) in &l.entries {
                    let Some(il) = name.strip_prefix("blk.").and_then(|r| r.strip_suffix(".ffn_down_exps.weight")).and_then(|i| i.parse::<usize>().ok()) else { continue };
                    // The part's layers and the MTP block after them.
                    if il < range.start || il > range.end { continue; }
                    let mult = if l.alpha > 0.0 { l.scale * l.alpha / e.rank as f32 } else { l.scale };
                    lora_down.entry(il).or_default().push(LoraDown { mult, rank: e.rank, nexp: e.n_expert, a: up(&e.a)?, b: up(&e.b)? });
                    rank = rank.max(e.rank);
                }
            }
            if rank > 0 { lora_tmp = Some(gpu.zeros::<f32>(TMAX.max(chunk.min(ctx)) * ke * rank)?); }
        }
        let mut pf_arena: Option<Buf> = None;
        if auto.is_some() && arena_bytes <= pf_slab_rest + (64 << 20) {
            crate::say!("--chunk dynamic: the {} MB left after the margin and the attention buffers hold no arena with a prefill buffer; this load runs a fixed chunk", arena_bytes >> 20);
        }
        let want = prefill::Scratch::slab_bytes(m, pf_max).saturating_sub(pf_slab_rest);
        let cache_range = range.start..range.end + (mtp && c.eagle3.is_none()) as usize;
        let arena_fits = arena_bytes > pf_slab_rest + (64 << 20);
        // `--arena`: with all experts in host memory the GPU copies from, those a prompt's buffer pushes out come back
        // from there, and no RAM is set aside for them (the host K/V caches have their memory already). Not where the
        // arena holds every expert at rest, and not under `--fixed-experts`: then the very same experts must come back.
        let in_place = want > 0 && arena_fits && std::env::var_os("STRATA_FIXED_EXPERTS").is_none()
            && crate::expert_cache::full_cache_bytes(m)? > arena_bytes - pf_slab_rest && {
            home_experts(m, &*gpu, cache_range.clone());
            crate::expert_cache::experts_in_place(m, &*gpu, cache_range.clone())
        };
        let ram = crate::memory::available_ram().unwrap_or(0) as usize;
        let share = (crate::memory::total_ram().unwrap_or(0) / 4) as usize;
        let evict = want.min(ram.saturating_sub(2 << 30)).min(share);
        let no_ram = want > 0 && evict == 0 && !in_place;
        if no_ram && arena_fits {
            crate::say!("--chunk dynamic: no RAM to park the experts a prompt's buffer pushes out, so this load runs a fixed chunk");
        }
        if arena_fits && !no_ram {
            match { let _strict = crate::backend::strict_margin(); gpu.zeros::<u8>(arena_bytes) } {
                Ok(a) => match ExpertCache::new_in(m, &*gpu, 0, vram_margin, cache_range.clone(), Some((&a, ((a.addr() + a.len() as u64 - pf_slab_rest as u64) & !15).saturating_sub(a.addr()) as usize))) {
                    Ok(mut c) => {
                        c.uncap();
                        if !in_place && evict > 0 && evict < want {
                            crate::say!("--chunk dynamic: {} MB of RAM for the experts the prefill buffer pushes out ({} needed; past it a long prompt reads them from the model)", evict >> 20, want >> 20);
                        }
                        if in_place { c.set_in_place(); }
                        let kept = in_place || want > 0 && evict > 0 && c.reserve_evicted(evict);
                        if want > 0 && !kept {
                            c.unpin_mapped(&*gpu);
                            crate::say!("--chunk dynamic: no RAM to park the experts a prompt's buffer pushes out, so this load runs a fixed chunk");
                        } else {
                            if std::env::var_os("STRATA_EXPERT_MB").is_some() {
                                crate::say!("--chunk dynamic: STRATA_EXPERT_MB is not used, the arena sizes the expert pools");
                            }
                            let arena_mb = a.len() >> 20;
                            let slot_mb = c.slot_bytes_total() >> 20;
                            pin_guard.cache = Some(c);
                            pf_arena = Some(a);
                            crate::say!("--chunk dynamic: arena {arena_mb} MB of VRAM (expert pool {slot_mb} MB; {} MB kept outside it for the attention buffers of a deep pass), {}; VRAM {} MB free",
                                held >> 20,
                                if in_place { "no host cache needed".to_string() } else if kept { format!("host cache {} MB of RAM reserved", evict >> 20) }
                                else { "no room to grow the buffer, so no host cache".to_string() },
                                (&*gpu).mem_info()?.0 >> 20);
                        }
                    }
                    Err(e) => crate::say!("--chunk dynamic: {e:#}; the prefill buffer gets its own VRAM"),
                },
                Err(e) => crate::say!("--chunk dynamic: no single {} MB block for the expert arena ({e:#}); the prefill buffer gets its own VRAM", arena_bytes >> 20),
            }
        }
        let pf = if chunk > 0 && !lora_host {
            match &pf_arena {
                Some(a) => {
                    let base = (a.addr() + a.len() as u64 - pf_slab_rest as u64) & !15;
                    let view = Buf::new(base, (a.addr() + a.len() as u64 - base) as usize, a.clone());
                    Some(prefill::Scratch::with_slab(m, &*gpu, pf_min, view)?)
                }
                None => {
                    let big = if auto.is_some() { pf_min.max(4096.min(ctx)) } else { pf_min };
                    match prefill::Scratch::new(m, &*gpu, big) {
                        Ok(s) => Some(s),
                        Err(e) if big != pf_min => {
                            crate::say!("prefill buffer: {e:#}; the chunk stays {pf_min}");
                            Some(prefill::Scratch::new(m, &*gpu, pf_min)?)
                        }
                        Err(e) => return Err(e).context("prefill buffer"),
                    }
                }
            }
        } else { None };
        let pf_rows = if auto.is_some() && pf_arena.is_some() { pf_max } else { pf.as_ref().map_or(0, |p| p.chunk) };
        // Pre-allocate the prefill int8 activation scratch before sizing the expert pools so the first full-chunk
        // prompt does not allocate lazily after other processes lower free VRAM below `--vram-margin`.
        let q8_reserved = if floor_on {
            match pf.as_ref() {
                Some(p) if pf_arena.is_none() => gpu.reserve_q8(q8_prefill_bytes(c, p.chunk)).unwrap_or(false),
                Some(_) => gpu.reserve_q8(q8_prefill_bytes(c, pf_rows)).unwrap_or(false),
                None => false,
            }
        } else { false };
        let qsa = if qsa_on {
            let (top, nbs) = (c.idx_top_k / QSA_POOL, ctx / QSA_POOL);
            let (sst, mw) = (1 + c.idx_top_k + QSA_POOL, (nbs + 1).div_ceil(32));
            let rows = pf_rows.next_multiple_of(64);
            // Decode reads cell-list rows 0 .. TMAX; a prefill chunk (STRATA_QSA_GATHER) writes one row a token, so the
            let sel_rows = TMAX.max(pf_rows);
            let per = |_| gpu.zeros::<f32>(c.n_layer * QSA_RING);
            Some(QsaBufs { stats: std::env::var("STRATA_QSA_STATS").is_ok_and(|v| v == "1").then(prefill::GatherStats::default),
                ring: (0..ns).map(per).collect::<anyhow::Result<_>>()?, saved: (0..ns).map(per).collect::<anyhow::Result<_>>()?, score: gpu.zeros::<f32>(QSA_ROWS.max(TMAX) * nbs)?,
                           sel: gpu.zeros::<i32>(sel_rows * sst)?, mask: gpu.zeros::<u32>((rows * mw).max(1))?, top, nbs, sst, mw })
        } else { None };
        // Each slot's `save_state` copy, before the expert plan so that it leaves room for them (one slot allocates it
        // at its first `save_state`).
        let mut seqs: Vec<Seq> = (0..ns).map(|_| Seq { ple_prev: [-1, -1], saved_ple_prev: [-1, -1], ple_undo: ([-1, -1], vec![]), ..Default::default() }).collect();
        if ns > 1 {
            for q in &mut seqs { q.saved = alloc_saved(&*gpu, &layers, true)?; }
        } else if floor_on {
            seqs[0].saved = alloc_saved(&*gpu, &layers, false).unwrap_or_default();
        }
        let saved = std::mem::take(&mut seqs[0].saved);
        // `step_batch` covers plain dense attention models in one part; the rest decode `STEP_ROWS` rows a forward.
        // A model with DeltaNet layers or experts takes the layers of the prefill (`prefill_chunk` in rows mode), also
        // over the parts of a --device split.
        let dense = layers.iter().all(|l| matches!(l.mixer, Mixer::Attn { .. }) && matches!(l.ffn, Ffn::Dense { .. }));
        let one = range.start == 0 && last;
        let plain = (one || !dense) && (!last || output_norm.is_some() && output.is_some()) && !mtp && c.hc_n == 0 && c.n_embd_ple == 0 && !qsa_on
            && c.hadamard.is_none() && layers.iter().enumerate().all(|(il, l)| l.attn_norm.is_some() && l.post_norm.is_some() && l.mhc.is_none() && l.ple.is_none()
                && c.rope_layer.get(range.start + il).copied().unwrap_or(true));
        let bt = match &pf {
            // MiniCPM5 interleaves independent slots without a shared row forward for prefill or decode.
            Some(p) if ns > STEP_ROWS && plain && gpu.kv_rows() && c.arch != "minicpm5_moe" => {
                // ponytail: 128 rows a forward, the size of the CUDA argmax scratch; split the argmax to go past it.
                let cap = ns.min(pf_rows).min(128);
                let rows = pf_rows;
                Some(Batch { dense, cap, rows, step: gpu.zeros::<i32>(2 * rows)?, kvt: gpu.zeros::<u64>(layers.len() * 2 * rows)?, logits: gpu.zeros::<f32>(if last { cap * c.n_vocab } else { 1 })?,
                             amax: gpu.zeros::<i32>(cap)?, attp: gpu.zeros::<f32>(cap * c.n_head * ATT_SPLITS * (c.head_dim + 2))? })
            }
            _ => None,
        };
        let (output_lora_zero, output_lora_tmp) = if !output_lora.is_empty() {
            let max_rows = TMAX
                .max(bt.as_ref().map_or(0, |b| b.cap))
                .max(dflash.as_ref().map_or(0, |d| d.cfg.block_size));
            let max_rank = output_lora.iter().map(|d| d.rank).max().unwrap_or(0);
            (Some(gpu.zeros::<i32>(max_rows)?), Some(gpu.zeros::<f32>(max_rows * max_rank)?))
        } else {
            (None, None)
        };
        let mut ext_draft = if k > 0 && last && ns == 1 && m.draft_model.is_some() {
            let dm = m.draft_model.as_deref().unwrap();
            let d_gpu = gpu.share()?;
            let dchunk = if auto.is_some() { 4096.min(ctx) } else { chunk };
            let mut dg = match Self::load_part(dm, d_gpu, ctx, dchunk, vram_margin, 0, 0..dm.cfg.n_layer, 1, None) {
                Ok(g) => g,
                Err(e) if auto.is_some() && dchunk != chunk => {
                    crate::say!("draft model: {e:#}; loading it again with a {chunk} token chunk");
                    Self::load_part(dm, gpu.share()?, ctx, chunk, vram_margin, 0, 0..dm.cfg.n_layer, 1, None)?
                }
                Err(e) => return Err(e),
            };
            dg.graph_tag = 1u64 << 62;
            if dg.saved.is_empty() {
                dg.saved = alloc_saved(&*dg.gpu, &dg.layers, false)?;
            }
            Some(Box::new(dg))
        } else {
            None
        };
        // STRATA_KV_HOST: one layer's cache-sized VRAM buffer pair. Prefill copies a host layer's cache prefix into it
        // (a DMA copy, ~10x what the attention kernel reads from mapped memory) and runs the usual kernel on it.
        let kv_stage = match range.clone().zip(&layers).filter(|(il, _)| *il < c.n_layer && crate::host_attn::on_host(*il))
            .filter_map(|(_, l)| match &l.mixer { Mixer::Attn { kc, vc, .. } => Some((kc.first()?.len(), vc.first()?.len())), _ => None })
            .reduce(|a, b| (a.0.max(b.0), a.1.max(b.1))) {
            Some((bk, bv)) if std::env::var_os("STRATA_HA_NO_STAGE").is_none() => match (gpu.alloc(bk), gpu.alloc(bv)) {
                (Ok(k), Ok(v)) => Some((k, v)),
                _ => { crate::say!("host KV: no VRAM for the {} MB prefill staging, prefill reads the cache over PCIe", (bk + bv) >> 20); None }
            },
            _ => None,
        };
        let (free1, _) = gpu.mem_info()?;
        // Past the budget the driver spills buffers to system memory: RADV then runs a long prefill slowly enough to
        // hit amdgpu's job timeout and lose the device. The check now holds the whole margin, as the backend's `alloc`
        // floor does: a cap at 512 MB here let a run start below the margin it was asked to keep free.
        // Without a `--vram-margin` on the command line only the first 512 MB are checked, as before the floor.
        let floor = if floor_on { vram_margin } else if crate::backend::margin_floor() { 0 } else { vram_margin.min(512 << 20) };
        ensure!(free1 >= floor, "the model, KV cache and prefill scratch leave {} MB of VRAM free, under the {} MB \
            margin: lower --ctx or --parallel, use --kv q8 or a smaller --chunk (--vram-margin 0 skips this check)", free1 >> 20, floor >> 20);

        // Initialize the authoritative live per-device budget ledger for this GPU part.
        let (free1, total1) = gpu.mem_info()?;
        if let Some(b) = &stream_budget {
            let res = stream_resident.unwrap_or(c.n_layer);
            dense_stream::check_vram_budget(free1, total1, b.post_load_reserve(!saved.is_empty())?, ctx, chunk.min(ctx), res, c.n_layer, "loaded")?;
        }
        let slack = crate::gpu_arena::wddm_slack_bytes();
        let wddm_reserve = cfg!(target_os = "windows") || std::env::var_os("STRATA_WDDM_SLACK_MB").is_some();
        let init_strategy = if pin_guard.cache.is_some() {
            crate::gpu_arena::StorageStrategy::Contiguous
        } else if c.is_moe() && crate::expert_cache::map_wanted(m) {
            crate::gpu_arena::StorageStrategy::Mapped
        } else {
            crate::gpu_arena::StorageStrategy::select(&*gpu, false, false)
        };
        let mut ledger = crate::gpu_arena::DeviceLedger::new(
            total1,
            free0,
            vram_margin.saturating_add(slack),
            uma,
            init_strategy,
        );
        let mut kv_usage = measure_kv_usage(
            range.start,
            c.n_layer,
            layers.iter().map(attn_kv_bufs),
            mtp_head.as_ref().and_then(|h| attn_kv_bufs(&h.layer)),
            kv_stage.as_ref(),
            crate::host_attn::on_host,
        );
        // measure_kv_usage skips views. Count the dedicated prefill owner once.
        if let Some(slab) = &prefill_kv { kv_usage.device_bytes += slab.slab.len(); }
        if let Some(rt) = &kvrt {
            kv_usage.paged_device_bytes = paged_pool_bytes(&rt.pool.layout);
            kv_usage.paged_host_bytes = rt.pool.layout.host_bytes();
        }
        let mut saved_tracker = arena::OwnedAllocTracker::default();
        for (a, b) in saved.iter().chain(seqs.iter().flat_map(|q| q.saved.iter())) {
            saved_tracker.record(a, a.len());
            saved_tracker.record(b, b.len());
        }
        let saved_live_bytes = saved_tracker.bytes();
        let pending_saved = if saved.is_empty() {
            recurrent_state_bytes(c, range.clone())?
        } else {
            0
        };
        let pf_live_bytes = pf.as_ref().map_or(0, |p| p.bytes());
        let lazy = if floor_on || wddm_reserve {
            if q8_reserved {
                LAZY_FIXED
            } else {
                lazy_scratch_for_backend(gpu.name(), c, pf_rows)
            }
        } else {
            0
        };
        let mut staging_tracker = arena::OwnedAllocTracker::default();
        if let Some(ds) = &dense_stream {
            for sl in &ds.slots {
                staging_tracker.record(&sl.buf, sl.buf.len());
            }
        }
        let staging_live_bytes = staging_tracker.bytes();
        let after = after_pools(&*gpu, m, dense_stream.is_some());
        let dense_live_bytes = arena.allocated_bytes();
        ledger.set_category(crate::gpu_arena::BudgetCategory::ResidentDense, dense_live_bytes);
        ledger.set_category(crate::gpu_arena::BudgetCategory::Staging, staging_live_bytes);
        ledger.set_category(crate::gpu_arena::BudgetCategory::KvCache, kv_usage.ledger_kv_bytes(uma));
        ledger.set_category(crate::gpu_arena::BudgetCategory::SavedState, saved_live_bytes.saturating_add(pending_saved));
        ledger.set_category(crate::gpu_arena::BudgetCategory::PrefillScratch, pf_live_bytes.saturating_add(lazy));
        ledger.set_category(crate::gpu_arena::BudgetCategory::AfterPools, after);
        let mut host_pinned = 0usize;
        let mut host_mapped = kv_usage.host_bytes + kv_usage.paged_host_bytes;
        if let Some(ds) = &dense_stream {
            host_pinned += if ds.host_pinned { ds.host_slab.len() } else { 0 };
            host_mapped += ds.host_slab.len();
        }
        ledger.update_host_memory(0, host_pinned, 0, host_mapped);
        ledger.reconcile(free1);

        if pin_guard.cache.is_none() && c.is_moe() {
            let free_now = free1.min(gpu.mem_info()?.0);
            let addressing = crate::expert_cache::ExpertAddressing::from_env();
            let expert_plan = Self::planned_expert_reservation(m, &*gpu, 0)?;
            let override_bytes = std::env::var("STRATA_EXPERT_MB")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .map(|mb| mb << 20);
            let (budget, clamped) = ledger.plan_expert_budget(
                free_now,
                pending_saved.saturating_add(lazy).saturating_add(after),
                expert_plan.metadata_bytes,
                expert_plan.segment_slack_bytes,
                expert_plan.strategy,
                override_bytes,
            );
            if let Some(req) = override_bytes {
                if clamped {
                    crate::say!(
                        "note: STRATA_EXPERT_MB={} clamped to {} MB by device budget (free {} MB, margin+slack {} MB, saved {} MB, scratch {} MB, runtime {} MB, meta {} MB)",
                        req >> 20,
                        budget >> 20,
                        free_now >> 20,
                        ledger.budget.reserve_bytes >> 20,
                        ledger.budget.saved_state_bytes >> 20,
                        ledger.budget.prefill_scratch_bytes >> 20,
                        ledger.budget.after_pools_bytes >> 20,
                        ledger.budget.expert_metadata_bytes >> 20,
                    );
                } else {
                    crate::say!("note: STRATA_EXPERT_MB={} override active (reported free device heap: {} MB)", req >> 20, free_now >> 20);
                }
            }
            let _strict = crate::backend::strict_margin();
            pin_guard.cache = Some(ExpertCache::new_with_addressing(m, &*gpu, budget, vram_margin, range.start..range.end + (mtp && c.eagle3.is_none()) as usize, None, addressing)?);
        }
        if let Some(ca) = &pin_guard.cache {
            let res = ca.budget_reservation(0)?;
            ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
        }
        crate::detail!("{}", ledger.detail_summary());
        if dense_stream.is_some() && c.is_moe() {
            Self::check_moe_stream_cache(&*gpu, pin_guard.cache.as_ref())?;
        }
        // STRATA_MLOCK_EXPERTS has locked the experts' pages already; registering them with the device (`pin_host`)
        // lets a prompt's staging copies DMA from the mapped file instead of a host copy through the pinned ring, which
        // held the copies under the link's rate. Qwen3.8-Flash-Next UD-IQ4_XS: 57.6 GB in 7 s at load (HIP).
        // Not when the model exceeds RAM: `weights::cold` drops each staged run's pages there, under the device.
        // A backend whose registration copies the pages (`pin_cold_only`: CUDA on cards without read-only
        // registration) takes only the layers with experts outside the slots, the only ones that ever stage.
        // `--arena` on HIP, unless every expert is in VRAM: those that fit in RAM are held there first, whether or not the model fits.
        let (mut expert_reg, mut held) = (None, None);
        let in_file = m.w.g.moe.arena && gpu.copies_from_file() && pin_guard.cache.as_ref().is_some_and(|c| !c.fully_resident());
        let asked = pin_guard.cache.is_some() && (in_file || crate::weights::mlock_experts_on());
        let skip = if !asked || in_file { "" } else if !crate::weights::fits_ram() { "the model does not fit in RAM" }
            else if gpu.host_share() && !m.w.g.anon_spans().is_empty() { "the experts are in the pinned arena" } else { "" };
        if !skip.is_empty() { crate::say!("expert pages: not registered with the device ({skip}); staging copies go through the ring"); }
        if let Some(cache) = pin_guard.cache.as_ref().filter(|_| asked && skip.is_empty()) {
            let cold = |il: usize| cache.layer(il).is_some() && !(0..c.n_expert).all(|e| cache.resident(il, e));
            let mut pages: Vec<(usize, &[u8])> = range.clone().filter(|&il| c.is_moe_layer(il) && (!gpu.pin_cold_only() || cold(il)))
                .flat_map(|il| crate::expert_cache::MATS.iter().filter_map(move |name| m.w.layer(il, name).ok().map(|w| (il, w.data))))
                .collect();
            let mut how = String::new();
            if in_file {
                let tensors: Vec<&[u8]> = pages.iter().map(|p| p.1).collect();
                let (n, h) = crate::weights::HeldPages::new(&tensors);
                how = h.note(&tensors[n..]);
                pages.truncate(n);
                held = Some(h);
            }
            match std::env::var("STRATA_REGISTER_EXPERTS").ok().as_deref() {
                Some("0") => crate::say!("expert pages: not registered (STRATA_REGISTER_EXPERTS=0); staging copies go through the ring"),
                _ if pages.is_empty() => {}
                v => match gpu.pin_host_bg().filter(|_| v != Some("load")) {
                    Some(pin) => {
                        let mb = pages.iter().map(|p| p.1.len()).sum::<usize>() >> 20;
                        crate::say!("expert pages: registering {mb} MB with the device in the background; staging copies go through the ring until then (STRATA_REGISTER_EXPERTS=load: at load)");
                        // The thread holds the model's mapping (`Gguf::mapping`), so the pages stay mapped for as long
                        // as it reads them, even if the model and this part are dropped or forgotten meanwhile.
                        // `ExpertRegistration` stops and joins it before the backend goes.
                        let mapping = m.w.g.mapping();
                        let pages: Vec<(usize, usize, usize)> = pages.iter().map(|&(il, d)| (il, d.as_ptr() as usize, d.len())).collect();
                        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
                        let halt = stop.clone();
                        let thread = std::thread::Builder::new().name("strata-register".into()).spawn(move || {
                            let _mapping = mapping;
                            crate::weights::unpin_this_thread();
                            // SAFETY: each range lies in the model's mapped shards, which `_mapping` keeps mapped
                            // until this closure returns.
                            let pin = |p: usize, n: usize| pin(unsafe { std::slice::from_raw_parts(p as *const u8, n) });
                            register_expert_pages(pages.into_iter(), &pin, &halt, " in the background");
                        });
                        expert_reg = ExpertRegistration::started(stop, thread);
                    }
                    None => register_at_load(&*gpu, &pages, &how),
                },
            }
        }
        let moe_layers: Vec<usize> = range.clone().filter(|&il| c.is_moe_layer(il)).collect();
        let hc_cnt = if c.hc_n > 0 { Some(gpu.zeros::<u32>(HC_CNT)?) } else { None };
        let host_exp = if pin_guard.cache.is_some() && !moe_layers.is_empty() { HostShare::new(m, &*gpu, &moe_layers)? } else { None };
        // SAFETY: `m: &'a Model<'a>` is borrowed for `'a`, keeping `*m` alive and at a stable address
        // while `GpuModel<'a>` lives; `GpuModel::drop` stops and joins `self.worker` before backend
        // teardown and before `'a` ends, and any early error in `load_part` drops `worker` before returning.
        let worker = if !moe_layers.is_empty() { Some(unsafe { CpuWorker::new(m, &*gpu, moe_layers)? }) } else { None };
        // R3a: prefetch the next layer's experts predicted by the previous token's routing there. Disabled on gfx11xx/iGPU
        // where the small L2 cache causes prefetching to evict active lines and hurt decode throughput.
        let want_prefetch = std::env::var("STRATA_MOE_PREFETCH").is_ok_and(|v| v != "0");
        if c.is_moe() && want_prefetch && !gpu.moe_prefetch_supported() {
            crate::say!("note: STRATA_MOE_PREFETCH ignored on {} (gfx11xx/iGPU L2 cache too small for MoE expert prefetch)", gpu.device());
        }
        let prefetch = c.is_moe() && gpu.moe_prefetch_supported() && want_prefetch;
        let pids = if prefetch { Some(gpu.zeros::<i32>((c.n_layer + 1) * c.n_expert_used)?) } else { None };
        // Next-layer dense weight prefetch reads layer `il + 1`'s weight pointers directly, which alias
        // reusable staging slots while dense layer streaming is active.
        let dense_pf = match if dense_stream.is_none() { dense_prefetch_mib(&*gpu, c) } else { 0 } {
            0 => None,
            mib => {
                let table = gpu.zeros::<u64>(2 * DENSE_PF_MAX * layers.len().max(1))?;
                let mut n = Vec::new();
                for (i, l) in layers.iter().enumerate() {
                    let r = dense_ranges(l, mib << 20);
                    let flat: Vec<u64> = r.iter().flat_map(|&(p, b)| [p, b as u64]).collect();
                    if !flat.is_empty() { gpu.put(&flat, &table, 2 * DENSE_PF_MAX * i)?; }
                    n.push(r.len());
                }
                crate::say!("dense weights: next layer's first {mib} MiB are read while the combine waits for the CPU (STRATA_DENSE_PREFETCH)");
                Some(DensePf { table, n })
            }
        };
        let mb = |b: usize| b as f64 / 1048576.0;
        if let Some((chunks, bytes)) = arena.summary() {
            crate::say!("dense weights: {chunks} arena chunks, {} MB of them used", bytes >> 20);
        }
        let kv_summary = format_kv_summary(kv_usage, kv0, ns, grow, ctx);
        crate::say!(
            "GPU memory: {:.0} MB for weights and state ({kv_summary}, prefill {:.0} MB){}",
            mb(free0.saturating_sub(free1)),
            mb(pf.as_ref().map_or(0, |p| p.bytes())),
            pin_guard.cache.as_ref().map_or(String::new(), |x| if x.mapped() {
                format!("; plus {} of {} experts read in place from the model file ({:.0} MB)", x.resident_count(), x.total_experts(), mb(x.mapped_bytes()))
            } else {
                format!("; plus {} of {} experts on the GPU in {:.0} MB", x.resident_count(), x.total_experts(), mb(x.slot_bytes_total()))
            }),
        );
        if let Some(rt) = kvrt.as_ref() {
            let lay = &rt.pool.layout;
            let page_b = lay.page_size * (lay.k_row + lay.v_row);
            crate::detail!("paged KV pool (--kv-stream): {} resident slots x {} layers + shared 2 x {}-page ping-pong ring ({:.0} MB VRAM; resident caps prefill {:.0} MB / decode {:.0} MB across layers), {:.0} MB pinned host store for {ctx} tokens (page {})",
                lay.n_slots, lay.n_layers, lay.n_ring,
                mb(lay.n_layers * (lay.n_slots * page_b) + 2 * lay.n_ring * page_b),
                mb(lay.n_layers * rt.stream.cap_prefill * page_b), mb(lay.n_layers * rt.stream.cap_decode * page_b),
                mb(lay.host_bytes()), lay.page_size);
        }
        // R3: expert bytes per token and the per-layer working set, against the 6 MB L2 of the V100, so the prefetch
        // decision has numbers in the log (the attained GB/s is printed after a bench run).
        if let Some(ca) = &pin_guard.cache {
            let k = c.n_expert_used;
            let per = (0..ca.layers_len()).map(|il| ca.active_set_bytes(il, k)).max().unwrap_or(0);
            crate::detail!("expert traffic: {:.1} MB per layer active set (top-{k}), {:.1} MB per token over {} MoE layers{}",
                mb(per), mb(ca.token_bytes(k)), ca.total_experts() / c.n_expert.max(1),
                if prefetch { ", next-layer L2 prefetch on (STRATA_MOE_PREFETCH)" } else { "" });
        }
        loras.all_used(c.n_layer)?;
        let mtp = mtp_head;
        let adapt_every = std::env::var("STRATA_ADAPT_EVERY").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let mtp_images = std::env::var_os("STRATA_IMAGE_MTP").is_some_and(|v| v == "1");
        let adapt_swaps = std::env::var("STRATA_ADAPT_SWAPS").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
        let keep_decode_set = std::env::var_os("STRATA_RESET_COUNTS").is_some();
        let pf_auto = pf.is_some().then_some(PfAuto { min: pf_min, max: pf_max }).filter(|_| auto.is_some() && pf_arena.is_some());
        let _ = &mut ext_draft;
        // Each paged layer's page-table buffer (its attention reads its own; uploads never race across layers).
        let ptables = match &kvrt {
            Some(rt) => (0..rt.pool.layout.n_layers).map(|_| gpu.alloc(rt.pool.layout.n_pages * 4)).collect::<anyhow::Result<Vec<_>>>()?,
            None => Vec::new(),
        };
        let cache = pin_guard.cache.take();
        let pinned_host = std::mem::take(&mut pin_guard.pinned_host);
        drop(pin_guard);
        let mut cache = cache;
        // Last, so that every buffer of the load has its room first: the K/V caches of STRATA_KV_HOST take the same host
        // memory, at their full size.
        if let Some(ca) = cache.as_ref().filter(|ca| !ca.mapped() && !ca.fully_resident()) {
            let (bytes, all) = home_experts(m, &*gpu, (0..ca.layers_len()).filter(|&il| ca.layer(il).is_some()));
            if bytes < all { crate::say!("arena: only {} of {} MB of experts fit in host memory the GPU copies from", bytes >> 20, all >> 20); }
        }
        // Trimming the entire Windows process also discards resident arena
        // pages, including the host experts we are about to read.
        #[cfg(windows)]
        if m.w.g.anon_spans().is_empty() {
            crate::weights::trim_working_set();
        }
        if let Some(c) = &mut cache { let _ = c.pin_evicted(&*gpu); }
        if let Some(stream) = &mut dense_stream {
            let was_pinned = stream.host_pinned;
            stream.pin_slab(&*gpu);
            if stream.host_pinned && !was_pinned {
                ledger.update_host_memory(0, stream.host_slab.len(), 0, 0);
            }
        }
        // A failed load must never drop an mmap still registered for DMA. Only pin after
        // the last fallible allocation, when GpuModel will drain and unregister it.
        let mut kv_mapped_host = kv_usage.host_bytes + kv_usage.paged_host_bytes;
        let mut paged_kv_pinned_bytes = 0;
        if let Some(rt) = &mut kvrt {
            rt.pool.pin(&*gpu);
            if rt.pool.is_pinned() {
                paged_kv_pinned_bytes = kv_usage.paged_host_bytes;
                kv_mapped_host -= paged_kv_pinned_bytes;
                ledger.update_host_memory(0, paged_kv_pinned_bytes, paged_kv_pinned_bytes, 0);
            }
        }
        let short = if dense_stream.is_some() && chunk > 0 { 2 } else { 32 };
        let card = gpu.card_id();
        Ok(GpuModel { m, kvbits: None, _expert_reg: expert_reg, _held: held, gpu, layers, output_norm, output_hc, output, ple_ring, qsa, ple_prev: [-1, -1], saved_ple_prev: [-1, -1], ple_undo: ([-1, -1], vec![]), bufs, x, worker, logits, amax, ids, slots, step_buf, ple_step, rope_buf, rope_offset: 0, hada, mrope: false, mrope_buf: gpu_mrope, pf_mrope: None, pf_mrope_buf: None, pf_image_emb: None, ctx, pos: 0, last_head: None, saved, saved_pos: 0, saved_ids: vec![], reply_base: vec![], reply_mark: 0, reply_kept: false, checkpoints: vec![], parked: vec![], owner: 0, saved_owner: 0, saved_cvec: false, #[cfg(feature = "cvec")] slot_cvec: false, #[cfg(feature = "cvec")] cvec: None, cache_ram: 0, ck_max: CK_DEFAULT, ck_step: CK_STEP, ck_next: 0, slot_used: vec![0; ns], use_tick: 1, cache, adapt_every, mtp_images, adapt_swaps, keep_decode_set, hits: 0, misses: 0, tokens: 0, mailbox_writes: Default::default(), mailbox_reads: Default::default(), pids, dense_pf, host_exp, hc_defer: Default::default(), hc_pend: Default::default(), hc_cnt, cpu_time: Duration::ZERO, handoff_route_scratch: Default::default(), handoff_cpu_y: Default::default(), resumed: Default::default(), lora_applied: Default::default(), lora_down, lora_tmp, output_lora, output_lora_zero, output_lora_tmp, lora_host, lora_host_deltas: lora_host || std::env::var_os("STRATA_LORA_HOST").is_some(), drafts: (0, 0), split_time: Default::default(), k, nsnap, short, pf, pf_auto, pf_arena, prompt_cache_path: None, bt, mtp, dflash, ext_draft, ext_draft_pend: Vec::new(), drafts_off: None, mhc_ones, needs_reload: Default::default(), failing: Default::default(), card, #[cfg(test)] fail_after_layer: Default::default(), graph_tag: 0, ngram: None, first: range.start, next: None, rpc: Vec::new(), vram_margin,
                      cur: 0, seqs, kv_cap: if grow { vec![kv0; ns] } else { vec![] }, kv0,
                      kv_win: if grow { vec![0; ns] } else { vec![] }, kv_drop: if grow { vec![0; ns] } else { vec![] },
                      kv_window_on: std::env::var_os("STRATA_KV_WINDOW").is_some_and(|v| v != "0"), rows: vec![], row_keys: HashMap::new(), row_tokens: 0, cpu_frac: 0.5, cpu_unsampled: 0, kv_stage, pinned_host, hand: Vec::new(), stream: dense_stream, ledger, host_kv_bytes: kv_mapped_host, paged_kv_pinned_bytes, kvrt, ptables, kv_pl,
                      kv_replacements: Vec::new(), #[cfg(test)] kv_resize_fault: None,
                      kv_kind: kv_kind(), prompt_cache_dirty: false, adapter_identity: Default::default() })
    }

    /// Dense streaming configuration, synchronization, memory, and timing telemetry when active.
    pub fn stream_stats(&self) -> Option<DenseStreamStats> {
        self.stream.as_ref().map(|s| s.stats(self.m.cfg.n_layer))
    }

    pub(super) fn graph_allowed(&self) -> bool { !self.lora_host && self.stream.is_none() }

    pub(super) fn can_reclaim_experts(&self) -> bool {
        self.stream.is_none() || !self.m.cfg.is_moe() || self.gpu.moe_stream_partial_cache_supported()
    }

    /// Clear KV and recurrent state (and forget the `prefill_cached` prefix, whose KV this zeroes).
    pub(super) fn reset_inner(&mut self) -> anyhow::Result<()> {
        self.last_head = None;
        crate::detail!("reset: slot {} drops {} saved ids and {} checkpoints", self.cur, self.saved_ids.len(), self.checkpoints.len());
        self.saved_ids.clear();
        self.reply_base.clear();
        self.reply_mark = 0;
        self.reply_kept = false;
        self.checkpoints.clear();
        if let Some(h) = self.mtp.as_mut() {
            h.pos = 0; h.pend.clear(); h.adapt_window = 0x0FFF; h.adapt_skip = 0;
            h.short_oob.set(0); h.use_short.set(h.short.is_some());
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pos = 0;
            df.pend_ctx = 0;
            df.short_oob.set(0);
            df.use_short.set(df.short.is_some());
            df.cur_block.set(df.cfg.block_size);
            df.low_streak.set(0);
            df.gate.set(DraftGate::default());
            for dl in &df.layers {
                self.gpu.memset(&dl.kc[self.cur])?;
                self.gpu.memset(&dl.vc[self.cur])?;
            }
        }
        if let Some(ed) = self.ext_draft.as_mut() {
            ed.reset()?;
        }
        self.ext_draft_pend.clear();
        if let Some(ng) = self.ngram.as_mut() { ng.reset(); }
        // A window ends with its sequence: rows are positions again. The forwards recorded under it go.
        if self.windowed(self.cur) {
            (self.kv_win[self.cur], self.kv_drop[self.cur]) = (0, 0);
            self.gpu.graph_clear()?;
        }
        // A slot whose KV grew gives the VRAM back (its new caches are zeroed).
        let shrink = self.kv_cap.get(self.cur).is_some_and(|&n| n > self.kv0);
        if shrink { self.kv_resize(self.cur, self.kv0, false)?; }
        for l in self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer)) {
            match &l.mixer {
                Mixer::Delta { conv, s, .. } => { self.gpu.memset(&conv[self.cur])?; self.gpu.memset(&s[self.cur])?; }
                // The paged layers' KV is not in contiguous caches (they stay empty); the pool is cleared below.
                Mixer::Attn { kc, vc, .. } if !shrink && !kc.is_empty() && !vc.is_empty() => { self.gpu.memset(&kc[self.cur])?; self.gpu.memset(&vc[self.cur])?; }
                Mixer::Attn { .. } => {}
            }
        }
        // The paged pool forgets every page (a replayed prompt rewrites the cells); its table buffers' contents go
        // stale with them (the next ubatch re-uploads each layer's before its attention reads it).
        if let Some(rt) = self.kvrt.as_mut() { rt.clear(); }
        self.pos = 0;
        self.rope_offset = 0;
        self.ple_prev = [-1, -1];
        for r in &mut self.rpc { r.send(rpc::RESET, &[])?; }
        if let Some(n) = self.next.as_mut() { n.reset()?; }
        Ok(())
    }

    pub fn has_dflash(&self) -> bool { self.tail().dflash.is_some() }
    pub fn has_ext_draft(&self) -> bool { self.tail().ext_draft.is_some() }
    /// Whether any pipeline part has an expert cache that is not fully resident in VRAM.
    pub fn has_offloaded_experts(&self) -> bool {
        self.parts().any(|p| p.cache.as_ref().is_some_and(|c| !c.fully_resident()))
    }
    /// Lower the speculative draft count uniformly across every part (never raises past the loaded cap).
    pub fn cap_k(&mut self, max_k: usize) -> usize {
        let eff = self.parts().fold(max_k, |k, p| k.min(p.k));
        let mut p = Some(self);
        while let Some(q) = p {
            q.k = eff;
            p = q.next.as_deref_mut();
        }
        eff
    }

    fn verify_gemm(&self, nt: usize) -> bool {
        // MiniCPM5 decodes one token per slot with GEMV. Its GEMM path is prefill only.
        if self.serial_decode_only() { return false; }
        let min = std::env::var("STRATA_VERIFY_GEMM").ok().and_then(|s| s.parse::<usize>().ok()).unwrap_or(0);
        min > 0 && nt >= min && self.rows.is_empty()
    }

    pub(super) fn reset_shortlist(&self) {
        let t = self.tail();
        if let Some(h) = &t.mtp {
            h.short_oob.set(0);
            h.use_short.set(h.short.is_some());
        }
        if let Some(df) = &t.dflash {
            df.short_oob.set(0);
            df.use_short.set(df.short.is_some());
            df.cur_block.set(df.cfg.block_size);
            df.low_streak.set(0);
            df.gate.set(DraftGate::default());
        }
    }

    pub(super) fn note_short_tokens(&self, tokens: &[u32]) {
        let track = |short: &Option<Shortlist>, oob_c: &std::cell::Cell<u64>, use_c: &std::cell::Cell<bool>| {
            if !use_c.get() { return; }
            let Some(sl) = short else { return };
            let (win, keep) = update_short_oob(&sl.in_set, oob_c.get(), tokens);
            oob_c.set(win);
            if !keep { use_c.set(false); }
        };
        let t = self.tail();
        if let Some(h) = &t.mtp { track(&h.short, &h.short_oob, &h.use_short); }
        if let Some(d) = &t.dflash { track(&d.short, &d.short_oob, &d.use_short); }
    }

    /// Run an image prompt as a fresh sequence and return its last logits: text tokens through `step`, image tokens
    /// through `step_embed` with their M-RoPE positions. `step` then uses the RoPE offset for text past the image.
    pub fn prefill_image(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>]) -> anyhow::Result<Vec<f32>> {
        Ok(self.prefill_image_with(p, embs, &[], 0, &mut |_| Ok(()))?.0)
    }

    /// `prefill_image` with `prefill_cached`'s prefix cache and `between` every 64 tokens (the other slots' decode
    /// steps, under `--parallel`; this slot is made current again after it). `hashes` name each image's source
    /// (`Prompt::cache_keys`), so a cached prefix is reused across an image only when it is the same image; the
    /// state after `keep` rows is saved for the next turn. Returns the logits and the rows reused.
    pub fn prefill_image_with(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], keep: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<(Vec<f32>, usize)> {
        self.prefill_image_cached_with(p, embs, hashes, 0, keep, between)
    }

    /// Like `prefill_image_with`, also saving the first `sys` rows for requests with different images.
    /// The system prefix must be within `keep` and end before the first image, otherwise it is ignored.
    pub fn prefill_image_cached_with(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<(Vec<f32>, usize)> {
        self.check_reload()?;
        ensure!(self.rpc.is_empty(), "images do not work with --rpc");
        let r = self.prefill_image_body(p, embs, hashes, sys, keep, between);
        if r.is_err() { let _ = self.pf_end(); }
        r
    }

    fn prefill_image_body(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<(Vec<f32>, usize)> {
        self.rows.clear();
        // The draft head has not seen the image rows; image prompts decode without MTP/DFlash. The drafters are set
        // aside until the next text prompt (`drafts_back`).
        // With `image_mtp` the MTP head stays: the image rows fill it (`prefill_chunk_to`, `step_embed`) and it drafts
        // the reply. DFlash, EAGLE and an external draft model are set aside as before.
        let keep_head = self.image_mtp();
        let t = self.tail();
        let head = (t.mtp.is_some() && !keep_head) || t.dflash.is_some();
        if head || t.ext_draft.is_some() {
            // At the start size, the head's KV cache stays the size of the slot's while it is aside (`kv_resize`
            // changes both). The prompt starts over anyway: the saved states go below.
            if head { self.reset()?; }
            let t = self.tail_mut();
            t.drafts_off = Some((t.mtp.take(), t.dflash.take(), t.ext_draft.take()));
        }
        if keep_head {
            // As a text prompt, by its text alone: the placeholder ids say nothing about the reply.
            self.reset_shortlist();
            let (mut text, mut at) = (vec![], 0);
            for s in &p.images { text.extend_from_slice(&p.ids[at..s.start]); at = s.start + s.n_tokens(); }
            text.extend_from_slice(&p.ids[at..]);
            self.note_short_tokens(&text);
        }
        self.tail_mut().ext_draft_pend.clear();
        // The host copies of saved states (parked, stashed) hold the head's buffers too, so they no longer fit.
        if head {
            crate::detail!("forget_saved: an image prompt takes the drafters aside ({} parked, {} saved ids)", self.parked.len(), self.saved_ids.len());
            self.forget_saved();
        }
        // Without a hash per image the prompt is not keyed: no reuse, nothing saved.
        let keep = if hashes.len() == p.images.len() { keep.min(p.ids.len() - 1) } else { 0 };
        crate::detail!("prefill_image: {} ids, {} images, {} hashes, keep {keep}", p.ids.len(), p.images.len(), hashes.len());
        if let Err(e) = self.pf_grow(p.ids.len()) { crate::say!("prefill buffer: {e:#}; the image prompt runs in the buffer it has"); }
        let keys = p.cache_keys(hashes);
        // Stash the state at the end of the system prompt, as `prefill_cached` does for text, so the next image
        // request with the same system prompt (and a different image) resumes there instead of reading it again.
        // `sys` counts the rows before the first image, which are plain text ids, so their cache keys are the ids.
        let sys = if keep > 0 && sys <= keep && p.images.first().map_or(true, |s| s.start >= sys) { sys } else { 0 };
        let reused = self.cache_begin(&keys, keep)?;
        crate::term::reused(reused);
        if sys > reused {
            self.prefill_image_range(p, embs, reused, sys, between)?;
            self.stash(&keys[..sys])?;
        }
        let from = reused.max(sys);
        if keep > from {
            self.prefill_image_range(p, embs, from, keep, between)?;
            self.save_state()?;
            (self.saved_ids, self.saved_owner, self.saved_cvec) = (keys[..keep].to_vec(), self.owner, self.cvec_enabled());
        }
        let logits = self.prefill_image_range(p, embs, from.max(keep), p.ids.len(), between)?;
        self.rope_offset = p.next_position - self.pos as i32;
        let resting = self.pf_end().unwrap_or_else(|e| { crate::say!("prefill buffer: {e:#}; the reply runs with the buffer it has"); false });
        if resting { if let Err(e) = self.adapt_experts() { crate::say!("prefill buffer: {e:#}; the experts stay where they are"); } }
        Ok((logits, reused))
    }

    /// Take back the drafters an image prompt set aside. The states saved without the head do not fit its buffers,
    /// so they go: the prompt starts over (`cache_begin` resets the drafters with the rest). An external draft model
    /// syncs itself (`ext_draft_sync_prompt`).
    pub(super) fn drafts_back(&mut self) -> anyhow::Result<()> {
        let Some((mtp, dflash, ext)) = self.tail_mut().drafts_off.take() else { return Ok(()) };
        let head = mtp.is_some() || dflash.is_some();
        // Back to the start size first, which the head's KV cache kept.
        if head {
            crate::detail!("forget_saved: taking the drafters back after an image prompt ({} parked, {} saved ids)", self.parked.len(), self.saved_ids.len());
            self.reset()?;
            self.forget_saved();
        }
        let t = self.tail_mut();
        (t.mtp, t.dflash, t.ext_draft) = (mtp, dflash, ext);
        Ok(())
    }

    /// Drop the saved state and the checkpoints whose buffers an image prompt is about to change, so nothing is taken
    /// back that no longer fits (`unstash` copies by position). The parked states stay: an image prompt takes the
    /// draft head aside, which changes its own buffers, but a parked state belongs to whichever conversation parked
    /// it, and `parked_fits` skips one whose buffers do not match rather than letting `unpark` fail the request.
    fn forget_saved(&mut self) {
        self.saved_ids.clear();
        self.checkpoints.clear();
    }

    /// Whether `parts` fits this model's buffers for a state of `n` tokens. `unpark` enforces this before it copies
    /// anything; the selection asks it first, so a state that does not fit is skipped and left parked for a prompt
    /// whose shape does fit, instead of being chosen and failing the whole request.
    fn parts_fit(&self, parts: &[PartCopy], n: usize) -> bool {
        if parts.len() != self.parts().count() { return false }
        let mut q = self.parts();
        parts.iter().all(|c| {
            let Some(m) = q.next() else { return false };
            let (slot, kv) = (m.slot_lens(), m.kv_bufs());
            slot.len() == c.slot.len() && slot.iter().zip(&c.slot).all(|(&b, d)| b == d.len())
                && kv.len() == c.kv.len() && kv.iter().zip(&c.kv).all(|((b, r), d)| d.len() == b.len() / r * n)
        })
    }

    /// `parts_fit` for a parked state.
    fn parked_fits(&self, p: &Parked) -> bool { self.parts_fit(&p.parts, p.ids.len()) }

    /// Rows `from..to` of an image prompt, from position `from`; returns the last row's logits.
    fn prefill_image_range(&mut self, p: &crate::vision::Prompt, embs: &[Vec<Vec<f32>>], from: usize, to: usize,
        between: &mut dyn FnMut(&mut Self) -> anyhow::Result<()>) -> anyhow::Result<Vec<f32>> {
        let cur = self.cur;
        let mut logits = Vec::new();
        // Text runs go through the batched prefill: their positions follow one another, shifted by `rope_offset`.
        // Image rows go in batched forwards of up to a chunk (`prefill_image_rows`).
        type Between<'a, M> = &'a mut dyn FnMut(&mut M) -> anyhow::Result<()>;
        let text = |s: &mut Self, a: usize, b: usize, logits: &mut Vec<f32>, between: Between<Self>| -> anyhow::Result<()> {
            if a >= b { return Ok(()) }
            s.rope_offset = p.positions[a][0] - s.pos as i32;
            *logits = s.prefill_with(&p.ids[a..b], &mut |s| { between(s)?; s.use_slot(cur); Ok(()) })?;
            Ok(())
        };
        let mut i = from;
        for (span, e) in p.images.iter().zip(embs) {
            let end = span.start + span.n_tokens();
            if end <= i { continue; }
            if span.start >= to { break; }
            ensure!(e.len() == span.n_tokens(), "image at {} has {} embeddings, expected {}", span.start, e.len(), span.n_tokens());
            text(self, i, span.start.min(to), &mut logits, between)?;
            // `between` after each batched run, or after 64 rows one per forward.
            let (mut k, mut since) = (i.max(span.start) - span.start, 0);
            let stop = end.min(to) - span.start;
            while k < stop {
                crate::serve::check_prefill()?;
                if since >= 64 { between(self)?; self.use_slot(cur); since = 0; }
                let j = span.start + k;
                let n = self.prefill_image_rows(&e[k..stop], &p.positions[j..span.start + stop], &p.ids[j..span.start + stop])?;
                if n > 0 { (k, since) = (k + n, 64); continue; }
                logits = self.step_embed(&e[k], p.positions[j], p.ids[j])?;
                (k, since) = (k + 1, since + 1);
            }
            i = end.min(to);
        }
        text(self, i, to, &mut logits, between)?;
        Ok(logits)
    }

    /// Append a projected audio row at the current text position.
    pub fn step_audio(&mut self, row: &[f32], pad: u32) -> anyhow::Result<Vec<f32>> {
        self.ensure_expert_caches_available()?;
        self.check_stream_ready()?;
        ensure!(row.len() == self.m.cfg.n_embd && (pad as usize) < self.m.cfg.n_vocab, "invalid audio embedding");
        let p = self.pos as i32 + self.rope_offset;
        self.stream_operation(|model| model.step_embed(row, [p; 4], pad))
    }

    /// `step` for an image token: `x` is its embedding (a projector row), `pos` its M-RoPE positions [t, y, x, z],
    /// `id` the placeholder token, whose PLE input the model takes as `Model::step_embed` does.
    fn step_embed(&mut self, x: &[f32], pos: [i32; 4], id: u32) -> anyhow::Result<Vec<f32>> {
        self.check_reload()?;
        if self.pos >= self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.kv_need(self.cur, self.pos + 1)?;
        ensure!(!self.windowed(self.cur), "an image token into a sliding K/V window");
        // With `image_mtp` the head takes this row too, as `step_all` does for text: the previous row's state in x[0].
        if self.image_mtp() && self.pos > 0 && self.mtp_synced() { self.mtp_run_image(id, x, pos)?; }
        let seq = self.begin_seq();
        self.gpu.put(&x.repeat(self.m.cfg.hc_n.max(1)), &self.x, 0)?;
        if self.ple_ring.is_some() {
            self.ple_undo = (self.ple_prev, vec![id]);
            let pe = self.m.ple_embed(&mut self.ple_prev, id);
            self.gpu.put(&pe, &self.bufs["emb"], 0)?;
        }
        self.gpu.put(&[self.pos as i32, seq as i32], &self.step_buf, 0)?;
        self.gpu.put(&pos.map(|p| [p, seq as i32]).concat(), &self.mrope_buf, 0)?;
        self.mrope = true;
        let r = self.pass(1);
        self.mrope = false;
        r?;
        let t = self.tail();
        #[cfg(test)]
        self.inject_stream_fault(StreamFault::ReadLogits)?;
        let mut logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?;
        if t.finish(1, gq_min(self.pos, 1), None)? { logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?; }
        self.after_forward(1)?;
        Ok(logits)
    }

    /// Slots (`load_slots`).
    pub fn slots(&self) -> usize { self.seqs.len() }

    /// Make slot `s` current: `prefill`, `prefill_cached`, `step`, `reset` and the rest then use its state.
    pub fn use_slot(&mut self, s: usize) {
        if let Some(n) = self.next.as_mut() { n.use_slot(s); }
        if s == self.cur { return; }
        let mut q = std::mem::take(&mut self.seqs[s]);
        std::mem::swap(&mut self.pos, &mut q.pos);
        std::mem::swap(&mut self.rope_offset, &mut q.rope);
        std::mem::swap(&mut self.saved, &mut q.saved);
        std::mem::swap(&mut self.saved_pos, &mut q.saved_pos);
        std::mem::swap(&mut self.saved_ids, &mut q.saved_ids);
        std::mem::swap(&mut self.saved_owner, &mut q.saved_owner);
        std::mem::swap(&mut self.checkpoints, &mut q.checkpoints);
        std::mem::swap(&mut self.saved_cvec, &mut q.saved_cvec);
        #[cfg(feature = "cvec")]
        std::mem::swap(&mut self.slot_cvec, &mut q.cvec_on);
        std::mem::swap(&mut self.reply_kept, &mut q.reply_kept);
        std::mem::swap(&mut self.ple_prev, &mut q.ple_prev);
        std::mem::swap(&mut self.saved_ple_prev, &mut q.saved_ple_prev);
        std::mem::swap(&mut self.ple_undo, &mut q.ple_undo);
        self.seqs[self.cur] = q;
        self.cur = s;
        self.use_tick += 1;
        self.slot_used[s] = self.use_tick;
        #[cfg(feature = "cvec")]
        if let Some(cv) = self.cvec.as_mut()
            && let Err(e) = cv.set_enabled(&*self.gpu, self.slot_cvec)
        {
            crate::say!("warning: failed to update control vector state for slot {s}: {e:#}");
        }
    }

    /// Whether slot `s` holds an image prompt (its RoPE positions are offset from its KV rows) or a sliding K/V window
    /// (its rows are offset from its positions): `step_rows` and `step_batch` do not take it.
    pub fn slot_shifted(&self, s: usize) -> bool {
        (if s == self.cur { self.rope_offset != 0 } else { self.seqs[s].rope != 0 }) || self.windowed(s)
    }

    /// Current position, including any prefix reused for this prompt.
    pub fn slot_position(&self, s: usize) -> usize {
        if s == self.cur { self.pos } else { self.seqs[s].pos }
    }

    /// The tokens behind slot `s`'s saved state and their owner (see `prefill_cached`).
    pub fn slot_saved(&self, s: usize) -> (&[u32], u64) {
        if s == self.cur { (&self.saved_ids, self.saved_owner) } else { (&self.seqs[s].saved_ids, self.seqs[s].saved_owner) }
    }

    /// How far slot `s` lets a request of `owner` with the control vector `cvec` start into `tokens[..keep]`: its
    /// saved state when `tokens` extend it (as `slot_saved` lets a caller tell) and it was taken under the same
    /// control vector setting, and with context checkpoints on (`ck_max`) the longest of its checkpoints that
    /// `tokens` continue, taken under that setting too, — a checkpoint needs this very slot, its K/V rows are in it, so a
    /// request that keeps an earlier part of a conversation goes to that conversation's slot. With checkpoints off
    /// only the saved state counts, and a slot is chosen exactly as before.
    pub fn slot_match(&self, s: usize, tokens: &[u32], keep: usize, owner: u64, cvec: bool) -> usize {
        let (sv, o) = self.slot_saved(s);
        let saved = if o == owner && self.slot_saved_cvec(s) == cvec && tokens[..keep].starts_with(sv) { sv.len() } else { 0 };
        if self.ck_max == 0 { return saved; }
        let checkpoints = if s == self.cur { &self.checkpoints } else { &self.seqs[s].checkpoints };
        checkpoints.iter()
            .filter(|c| !c.sys && c.owner == owner && c.cvec == cvec && tokens[..keep].starts_with(&c.ids))
            .map(Checkpoint::n).max().unwrap_or(0).max(saved)
    }

    /// The most rows `step_batch` takes (0: this model has no batched decode).
    /// Most tokens of one `verify` forward on this backend (4 on HIP, `TMAX` on CUDA and Vulkan).
    pub fn tmax(&self) -> usize { self.gpu.verify_rows() }

    pub fn batch_cap(&self) -> usize { if self.parts().all(|p| p.bt.is_some()) { self.bt.as_ref().map_or(0, |b| b.cap) } else { 0 } }

    pub fn is_moe(&self) -> bool { self.m.cfg.is_moe() }

/// MiniCPM5's attention path currently steps each slot separately instead of batching rows.
    pub fn serial_decode_only(&self) -> bool { self.m.cfg.arch == "minicpm5_moe" }

    /// Whether image prompts keep the MTP head (`STRATA_IMAGE_MTP=1`): Qwen4 with its own head only. Other
    /// families, EAGLE, DFlash and an external draft model set the drafters aside for images as before.
    pub(crate) fn image_mtp(&self) -> bool {
        let t = self.tail();
        self.mtp_images && self.m.cfg.arch == "qwen4exp" && t.mtp.as_ref().is_some_and(|h| h.eagle.is_none())
            && t.dflash.is_none() && t.ext_draft.is_none()
    }

    pub fn has_cvec(&self) -> bool {
        #[cfg(feature = "cvec")]
        { self.cvec.is_some() }
        #[cfg(not(feature = "cvec"))]
        { false }
    }

    pub fn slot_saved_cvec(&self, s: usize) -> bool {
        if s == self.cur { self.saved_cvec } else { self.seqs[s].saved_cvec }
    }

    pub fn cvec_enabled(&self) -> bool {
        #[cfg(feature = "cvec")]
        { self.cvec.is_some() && self.slot_cvec }
        #[cfg(not(feature = "cvec"))]
        { false }
    }

    pub fn slot_cvec_state(&self, s: usize) -> bool {
        #[cfg(feature = "cvec")]
        { if s == self.cur { self.slot_cvec } else { self.seqs[s].cvec_on } }
        #[cfg(not(feature = "cvec"))]
        { let _ = s; false }
    }

    #[cfg(feature = "cvec")]
    pub fn set_slot_cvec(&mut self, s: usize, on: bool) -> anyhow::Result<()> {
        self.check_reload()?;
        let mut p = Some(self);
        while let Some(q) = p {
            if s == q.cur {
                q.slot_cvec = on;
                if let Some(cv) = q.cvec.as_mut() {
                    cv.set_enabled(&*q.gpu, on)?;
                }
            } else {
                q.seqs[s].cvec_on = on;
            }
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec(&mut self, host: &crate::cvec::CvecHost) -> anyhow::Result<()> {
        self.check_reload()?;
        for r in &mut self.rpc {
            r.set_cvec(host)?;
        }
        let mut p = Some(self);
        while let Some(q) = p {
            let rows_cap = q.bt.as_ref().map_or(step_rows_max(), |b| b.rows.max(step_rows_max()));
            q.cvec = Some(crate::cvec::GpuCvec::upload_with_rows(&*q.gpu, host, rows_cap)?);
            q.slot_cvec = host.default_on;
            for seq in &mut q.seqs { seq.cvec_on = host.default_on; }
            q.gpu.graph_clear()?;
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    #[cfg(feature = "cvec")]
    pub fn set_cvec_enabled(&mut self, on: bool) -> anyhow::Result<()> {
        self.check_reload()?;
        if self.slot_cvec != on {
            for r in &mut self.rpc {
                r.set_cvec_enabled(on)?;
            }
        }
        let mut p = Some(self);
        while let Some(q) = p {
            q.slot_cvec = on;
            if let Some(cv) = q.cvec.as_mut() {
                cv.set_enabled(&*q.gpu, on)?;
            }
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    #[cfg(feature = "cvec")]
    pub fn cvec_info(&self) -> Option<serde_json::Value> {
        let cv = self.cvec.as_ref()?;
        Some(serde_json::json!({
            "loaded": true,
            "enabled": cv.enabled,
            "mode": if cv.mode == 0 { "project" } else { "add" },
            "layers": [cv.first, cv.last],
            "steered": cv.steered.iter().filter(|&&b| b).count(),
            "summary": cv.summary,
        }))
    }

    /// Whether this part's full-attention KV lives in the paged pool (`--kv-stream` on a qualifying model); the
    /// contiguous `kc`/`vc` stay empty when so.
    pub fn paged_kv(&self) -> bool { self.parts().any(|p| p.kvrt.is_some()) }

    /// Whether this part's MTP draft head (the `nextn` block at layer n_layer) rides the paged pool too: its KV
    /// shares the pool's slots, the ring banks and the LRU instead of its own contiguous full-context cache.
    pub fn mtp_paged(&self) -> bool { self.parts().any(|p| p.kvrt.is_some() && p.kv_pl.get(self.m.cfg.n_layer).is_some()) }

    /// Debug: the QSA mask buffer's first `n` words (comparing selection between two runs).
    #[doc(hidden)]
    pub fn qsa_mask_dbg(&self, n: usize) -> Vec<u32> {
        let b = self.qsa.as_ref().expect("no QSA");
        self.gpu.get::<u32>(&b.mask, 0, n).unwrap()
    }



    /// Context size in tokens (per slot).
    pub fn ctx(&self) -> usize { self.ctx }

    fn slot_pos(&mut self, s: usize) -> &mut usize { if s == self.cur { &mut self.pos } else { &mut self.seqs[s].pos } }

    /// `kv_need` for slot `s`'s next token.
    pub fn kv_step(&mut self, s: usize) -> anyhow::Result<()> { self.check_reload()?; let p = *self.slot_pos(s); self.kv_need(s, p + 1) }

    /// Make slot `s`'s attention KV hold `upto` positions, when the slots' KV grows on demand: it doubles, to at least
    /// `upto` and at most `ctx`, keeping its rows. Past `ctx` it leaves the "context full" error to the caller.
    /// Under a window (`kv_reserve`) the rows are positions past its drop.
    fn kv_need(&mut self, s: usize, upto: usize) -> anyhow::Result<()> {
        if let Some(n) = self.next.as_mut() { n.kv_need(s, upto)?; }
        let Some(&cap) = self.kv_cap.get(s) else { return Ok(()) };
        if upto > self.ctx { return Ok(()) }
        // A windowed slot asked for a shorter prompt (`prefill_slots` before `cache_begin` resets it) needs no rows.
        let rows = upto.saturating_sub(self.kv_drop[s]);
        if rows <= cap { return Ok(()) }
        self.kv_resize(s, rows.max(2 * cap).next_multiple_of(self.kv0).min(self.ctx), true)
    }

    /// Whether slot `s` keeps a sliding K/V window (`kv_reserve`).
    fn windowed(&self, s: usize) -> bool { self.kv_win.get(s).is_some_and(|&w| w > 0) }

    /// The current slot's sliding window (0: none) and the positions it dropped.
    fn kv_window(&self) -> (usize, usize) {
        (self.kv_win.get(self.cur).copied().unwrap_or(0), self.kv_drop.get(self.cur).copied().unwrap_or(0))
    }

    /// The current slot's K/V row of position `pos`.
    fn kv_row(&self, pos: usize) -> usize { pos - self.kv_drop.get(self.cur).copied().unwrap_or(0) }

    /// How many positions a window trails its cache's cap: the most one forward writes (a prefill chunk or a verify)
    /// plus the `KV_DROP_STEP` its rows are dropped in steps of, so the window of a forward's first query and all its
    /// tokens fit.
    fn kv_slack(&self) -> usize {
        (self.pf_rows_max().max(self.tmax()) + KV_DROP_STEP).next_multiple_of(KV_DROP_STEP)
    }

    /// `kv_need` for the current slot's positions up to `upto` (a forward's, or a whole prompt's), falling back to a
    /// sliding window when the card has no VRAM for the growth: the slot grows as far as it can (`KV_LADDER` smaller
    /// sizes), keeps its rows, and its attention from then on sees the last `cap - kv_slack()` positions; `kv_room`
    /// drops the rows before that as the sequence passes them. The window stays until `reset`. Only a one-part model
    /// windows, only with `STRATA_KV_WINDOW=1`, and only when the failed growth left every layer as it was; any other
    /// failure stays an error.
    fn kv_reserve(&mut self, upto: usize) -> anyhow::Result<()> {
        let s = self.cur;
        if self.windowed(s) { return Ok(()) }
        let e = match self.kv_need(s, upto) { Ok(()) => return Ok(()), Err(e) => e };
        if !e.is::<KvNoRoom>() || self.next.is_some() || !self.rpc.is_empty() { return Err(e) }
        // The window drops the first positions, BOS and the system prompt with them: only when asked for.
        if !self.kv_window_on { return Err(e) }
        // Vulkan's QSA kernels have no window offset: a sparse-attention model there keeps the out-of-VRAM error.
        if self.qsa.is_some() && self.gpu.name() == "vulkan" { return Err(e) }
        // The MTP head's layer has a cache of the same rows that `kv_shift` does not move: it keeps the error too.
        if self.mtp.is_some() { return Err(e) }
        let mut size = (upto - self.kv_drop[s]).max(2 * self.kv_cap[s]).next_multiple_of(self.kv0).min(self.ctx);
        for _ in 0..KV_LADDER {
            let cap = self.kv_cap[s];
            size = (cap + (size - cap) / 2).next_multiple_of(self.kv0);
            if size <= cap { break }
            match self.kv_resize(s, size, true) {
                Ok(()) => break,
                Err(e) if e.is::<KvNoRoom>() => {}
                Err(e) => return Err(e),
            }
        }
        let (cap, slack) = (self.kv_cap[s], self.kv_slack());
        ensure!(cap >= 2 * slack, "{e:#}; {cap} positions are too few for a sliding window of the rest");
        self.kv_win[s] = cap - slack;
        // From here the rows slide: a checkpoint's rows are not the positions of its tokens any more.
        self.checkpoints.clear();
        crate::say!("KV window: slot {s} keeps the last {} positions in {cap} rows from position {} on; older ones are dropped ({e:#})",
                    cap - slack, self.pos);
        self.gpu.graph_clear()
    }

    /// Make room in the current slot's K/V for a forward that writes its next `nt` positions: grow it (`kv_reserve`),
    /// or under a window drop the rows before the window of the forward's first query, in steps of `KV_DROP_STEP`.
    /// Errors rather than let a forward write past the cache.
    fn kv_room(&mut self, nt: usize) -> anyhow::Result<()> {
        let (s, upto) = (self.cur, self.pos + nt);
        ensure!(self.kv_cap.is_empty() || upto <= self.ctx, "context full ({} tokens; raise --ctx)", self.ctx);
        self.kv_reserve(upto)?;
        let Some(&cap) = self.kv_cap.get(s) else { return Ok(()) };
        let (w, drop) = (self.kv_win[s], self.kv_drop[s]);
        if upto - drop <= cap { return Ok(()) }
        let to = (self.pos + 1).saturating_sub(w) / KV_DROP_STEP * KV_DROP_STEP;
        ensure!(w > 0 && to > drop && upto - to <= cap, "no K/V rows for positions {} .. {upto} (cap {cap}, window {w}, drop {drop})", self.pos);
        self.kv_shift(s, to - drop, self.pos - drop)?;
        self.kv_drop[s] = to;
        self.gpu.graph_clear()
    }

    /// Move the first `used` rows of slot `s`'s attention K/V (and the QSA pooled keys) `d` rows down, dropping the
    /// first `d`. The copies go in pieces of `d` rows from the front, so none overlaps the rows it reads.
    fn kv_shift(&self, s: usize, d: usize, used: usize) -> anyhow::Result<()> {
        let (g, cap) = (&*self.gpu, self.kv_cap[s]);
        // `b`'s first `n` units of `w` bytes, `d` units down.
        let mv = |b: &Buf, w: usize, d: usize, n: usize| -> anyhow::Result<()> {
            for i in (d..n).step_by(d) { g.dtod(b, i * w, b, (i - d) * w, d.min(n - i) * w)?; }
            Ok(())
        };
        for l in &self.layers {
            let Mixer::Attn { kc, vc, qsa, .. } = &l.mixer else { continue };
            for b in [&kc[s], &vc[s]] { mv(b, b.len() / cap, d, used)?; }
            // A pooled key per block of `QSA_POOL` rows; `d` is a multiple of it.
            // Main keeps one pooled-key buffer a slot: shift it with the slot's rows.
            if let Some(a) = qsa { mv(&a.pool[s], 4 * QSA_D, d / QSA_POOL, used.div_ceil(QSA_POOL))?; }
        }
        Ok(())
    }

    /// Give slot `s` attention KV caches of `new` positions (zeroed; `keep`: with the old caches' rows), the MTP
    /// head's too: it is allocated at the same start size (#150). Either all of them change or, out of VRAM, none.
    /// The recorded graphs, which hold the old caches' addresses, go.
    fn kv_resize_sync_freed(&self) -> anyhow::Result<()> {
        #[cfg(test)]
        if matches!(self.kv_resize_fault, Some(KvResizeFault::SyncFreed)) {
            bail!("injected KV sync_freed failure");
        }
        self.gpu.sync_freed()
    }

    fn kv_resize(&mut self, s: usize, new: usize, keep: bool) -> anyhow::Result<()> {
        let result = self.try_kv_resize(s, new, keep);
        if result.is_err() {
            if !self.kv_replacements.is_empty() {
                if self.gpu.sync().is_ok() {
                    self.kv_replacements.clear();
                    if self.kv_resize_sync_freed().is_ok() {
                        self.ledger.abort_reservation();
                    } else {
                        self.ledger.retain_reservation();
                    }
                } else {
                    self.ledger.retain_reservation();
                }
            } else if self.ledger.retained_bytes() == 0 {
                self.ledger.abort_reservation();
            }
        }
        result
    }

    fn try_kv_resize(&mut self, s: usize, new: usize, keep: bool) -> anyhow::Result<()> {
        use crate::gpu_arena::{BudgetCategory, ReclamationTarget, ReservationError};

        if !self.kv_replacements.is_empty() || self.ledger.retained_bytes() > 0 {
            // A previous attempt may have submitted work or left freed memory unconfirmed.
            if !self.kv_replacements.is_empty() {
                self.gpu.sync()?;
                self.kv_replacements.clear();
            }
            self.kv_resize_sync_freed()?;
            self.ledger.release_retained();
        }
        let g = &*self.gpu;
        let no_room = |why: &dyn std::fmt::Display| KvNoRoom(format!(
            "no VRAM to grow a slot's KV cache to {new} positions (lower --parallel or --ctx): {why}"));
        #[cfg(test)]
        if keep && new > KV_FAIL_ABOVE.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(no_room(&"injected capacity limit").into());
        }

        let cap = self.kv_cap[s];
        let sizes = self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer))
            .filter_map(|l| match &l.mixer {
                Mixer::Attn { kc, vc, .. } => Some([kc[s].len(), vc[s].len()]),
                _ => None,
            }).flatten().map(|bytes| kv_replacement_bytes(bytes, cap, new)).collect::<Vec<_>>();
        let need = sizes.iter().sum();
        // Graphs can capture expert pool addresses as well as KV addresses.
        g.graph_clear()?;
        let mut may_reclaim = self.cache.as_ref().is_some_and(|c| c.can_resize_pools()) && self.can_reclaim_experts();
        loop {
            let (free, total) = g.mem_info()?;
            self.ledger.reconcile(free);
            let shortfall = match self.ledger.begin_reservation(BudgetCategory::KvCache, need, true) {
                Ok(()) => {
                    let mut alloc_err = None;
                    for &bytes in &sizes {
                        match g.alloc(bytes) {
                            Ok(buf) => {
                                self.ledger.record_reservation_alloc(buf.len()).map_err(|e| anyhow::anyhow!("record KV replacement: {e:?}"))?;
                                self.kv_replacements.push(buf);
                            }
                            Err(e) => {
                                alloc_err = Some(e);
                                break;
                            }
                        }
                    }
                    match alloc_err {
                        None => break,
                        Some(e) => {
                            if g.sync().is_ok() {
                                self.kv_replacements.clear();
                                if self.kv_resize_sync_freed().is_ok() {
                                    self.ledger.abort_reservation();
                                } else {
                                    self.ledger.retain_reservation();
                                    return Err(no_room(&format_args!("{e:#} (freed memory unconfirmed after sync_freed failure)")).into());
                                }
                            } else {
                                self.ledger.retain_reservation();
                                return Err(no_room(&format_args!("{e:#} (replacement buffers retained after sync failure)")).into());
                            }
                            if !may_reclaim { return Err(no_room(&format_args!("{e:#}")).into()); }
                            0
                        }
                    }
                }
                Err(ReservationError::InsufficientHeadroom { shortfall }) if may_reclaim => shortfall,
                Err(ReservationError::InsufficientHeadroom { shortfall }) => return Err(no_room(&format_args!("replacement peak is {shortfall} bytes short")).into()),
                Err(ReservationError::ActiveReservation(active)) => return Err(no_room(&format_args!(
                    "another reservation is already active ({} bytes {:?})",
                    active.allocated_bytes.max(active.reserved_bytes),
                    active.state
                )).into()),
                Err(ReservationError::NoActiveReservation) => return Err(no_room(&"no active reservation").into()),
            };
            may_reclaim = false;
            let free = g.mem_info()?.0;
            let margin = if crate::backend::margin_floor() && self.vram_margin < total { self.vram_margin } else { 0 };
            let reclaim = shortfall.max(kv_growth_shrink(need, free, margin));
            let cache = self.cache.as_mut().unwrap();
            let result = cache.reclaim(self.m, g, ReclamationTarget::Bytes(reclaim), &mut self.ledger);
            // Reclamation can release old pools before returning an error.
            let res = cache.budget_reservation(0)?;
            self.ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
            result?;
            g.sync_freed()?;
        }

        if keep {
            let old = self.layers.iter().chain(self.mtp.as_ref().map(|h| &h.layer))
                .filter_map(|l| match &l.mixer {
                    Mixer::Attn { kc, vc, .. } => Some([&kc[s], &vc[s]]),
                    _ => None,
                }).flatten();
            #[cfg(test)]
            let mut copied_one = false;
            for (b, nb) in old.zip(&self.kv_replacements) {
                #[cfg(test)]
                if std::mem::replace(&mut copied_one, true) && matches!(self.kv_resize_fault, Some(KvResizeFault::LaterCopy)) {
                    bail!("injected later KV copy failure");
                }
                g.dtod(b, 0, nb, 0, b.len().min(nb.len()))?;
            }
        }
        #[cfg(test)]
        if matches!(self.kv_resize_fault, Some(KvResizeFault::Sync | KvResizeFault::SyncFreed)) {
            bail!("injected KV sync failure");
        }
        g.sync()?;

        let mut fresh = self.kv_replacements.drain(..);
        for l in self.layers.iter_mut().chain(self.mtp.as_mut().map(|h| &mut h.layer)) {
            if let Mixer::Attn { kc, vc, .. } = &mut l.mixer {
                for b in [&mut kc[s], &mut vc[s]] {
                    *b = fresh.next().unwrap();
                }
            }
        }
        self.kv_cap[s] = new;
        let mut kv_usage = measure_kv_usage(
            self.first,
            self.m.cfg.n_layer,
            self.layers.iter().map(attn_kv_bufs),
            self.mtp.as_ref().and_then(|h| attn_kv_bufs(&h.layer)),
            self.kv_stage.as_ref(),
            crate::host_attn::on_host,
        );
        if let Some(rt) = &self.kvrt {
            kv_usage.paged_device_bytes = paged_pool_bytes(&rt.pool.layout);
            kv_usage.paged_host_bytes = rt.pool.layout.host_bytes();
        }
        self.ledger.commit_reservation(kv_usage.ledger_kv_bytes(self.ledger.uma));
        let new_pinned = if self.kvrt.as_ref().is_some_and(|rt| rt.pool.is_pinned()) { kv_usage.paged_host_bytes } else { 0 };
        let new_mapped = kv_usage.host_bytes
            + if new_pinned == 0 { kv_usage.paged_host_bytes } else { 0 };
        self.ledger.update_host_memory(self.paged_kv_pinned_bytes, new_pinned, self.host_kv_bytes, new_mapped);
        self.paged_kv_pinned_bytes = new_pinned;
        self.host_kv_bytes = new_mapped;
        crate::detail!("{}", self.ledger.detail_summary());
        Ok(())
    }

    /// Positions the current slot's attention KV holds.
    fn kv_rows(&self) -> usize { self.kv_cap.get(self.cur).copied().unwrap_or(self.ctx) }

    /// One decode step for each of up to `STEP_ROWS` distinct slots in one forward (each weight read once): `rows` holds
    /// (slot, token, whether to return its logits). Returns per row the greedy next token (argmax, first on ties) and
    /// the logits if asked (else empty: greedy rows copy back only the token). Each forward is graphed by its slots
    /// and attention regimes, so keep the rows in slot order.
    pub fn step_rows(&mut self, rows: &[(usize, u32, bool)]) -> anyhow::Result<Vec<(u32, Vec<f32>)>> {
        self.ensure_expert_caches_available()?;
        ensure!(self.stream.is_none(), "step_rows is not supported with dense layer streaming");
        let (nt, nvoc) = (rows.len(), self.m.cfg.n_vocab);
        ensure!((1..=step_rows_max()).contains(&nt) && self.mtp.is_none(), "step_rows: {nt} rows");
        ensure!(rows.iter().all(|r| !self.windowed(r.0)), "step_rows: a slot with a sliding K/V window");
        ensure!(self.kvrt.is_none(), "paged KV: step_rows (multi-slot decode) is not supported yet");
        let pos: Vec<usize> = rows.iter().map(|&(s, ..)| *self.slot_pos(s)).collect();
        if pos.iter().any(|&p| p >= self.ctx) { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        for (&(s, ..), &p) in rows.iter().zip(&pos) { self.kv_need(s, p + 1)?; }
        let hc = self.m.cfg.hc_n.max(1);
        self.gpu.put(&rows.iter().flat_map(|r| self.m.embed(r.1).repeat(hc)).collect::<Vec<f32>>(), &self.x, 0)?;
        if self.ple_ring.is_some() {
            // Each row's PLE n-gram context is its own slot's (`put_embed` used the current slot's).
            let pe: Vec<f32> = rows.iter().flat_map(|&(s, t, _)| {
                let prev = if s == self.cur { &mut self.ple_prev } else { &mut self.seqs[s].ple_prev };
                self.m.ple_embed(prev, t)
            }).collect();
            self.gpu.put(&pe, &self.bufs["emb"], 0)?;
        }
        let res = self.rows_pass(rows, &pos).and_then(|_| {
            let t = self.tail();
            let g = &t.gpu;
            g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
            let mut am = g.get::<i32>(&t.amax, 0, nt)?;
            if t.finish(nt, 0, None)? {
                g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
                am = g.get::<i32>(&t.amax, 0, nt)?;
            }
            rows.iter().zip(am).enumerate()
                .map(|(r, (&(.., want), t_))| Ok((t_ as u32, if want { g.get::<f32>(&t.logits, r * nvoc, nvoc)? } else { vec![] }))).collect()
        });
        let every = self.adapt_every;
        let swaps = self.adapt_swaps;
        let reset = self.keep_decode_set;
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.rows.clear();
            if res.is_ok() {
                for &(s, ..) in rows { *q.slot_pos(s) += 1; }
                q.row_tokens += nt;
                q.adapt_every = every;
                q.adapt_swaps = swaps;
                q.keep_decode_set = reset;
                q.after_experts(nt, q.row_tokens)?;
            }
            p = q.next.as_deref_mut();
        }
        res
    }

    /// The forward of `step_rows` (input in `x`) through this part and the parts after it, as `pass`. Each forward
    /// is graphed by its slots and attention regimes; the last part's is left running.
    fn rows_pass(&mut self, rows: &[(usize, u32, bool)], pos: &[usize]) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        let nt = rows.len();
        #[cfg(feature = "cvec")]
        if self.cvec.is_some() {
            let flags: Vec<i32> = rows.iter().map(|&(s, ..)| i32::from(self.slot_cvec_state(s))).collect();
            if self.cvec.as_mut().unwrap().set_row_flags(&*self.gpu, &flags)? {
                self.gpu.graph_clear()?;
            }
        }
        let seq = self.begin_seq();
        self.gpu.put(&pos.iter().flat_map(|&p| [p as i32, seq as i32]).collect::<Vec<_>>(), &self.step_buf, 0)?;
        self.gpu.put(&pos.iter().flat_map(|&p| [p as i32 + self.rope_offset, seq as i32]).collect::<Vec<_>>(), &self.rope_buf, 0)?;
        self.rows = rows.iter().zip(pos).map(|(r, &p)| (r.0, p)).collect();
        let id: Vec<_> = self.rows.iter().map(|&(sl, p)| (sl, gq_min(p, 1) == 0)).collect();
        let n = self.row_keys.len() as u64;
        let key = 1 << 63 | *self.row_keys.entry(id).or_insert(n);
        if self.forward_graph_allowed() { self.gpu.graph(key, &mut || self.forward(nt, 0, None))?; } else { self.forward(nt, 0, None)?; }
        if self.next.is_none() { return Ok(()); }
        self.gpu.sync()?;
        self.finish(nt, 0, None)?;
        // As in `pass`: every hyper-connection stream of the residual, and the PLE input.
        let c = &self.m.cfg;
        let xs = self.gpu.get::<f32>(&self.x, 0, nt * c.hc_n.max(1) * c.n_embd)?;
        let pe = match self.bufs.get("emb") { Some(e) => self.gpu.get::<f32>(e, 0, nt * c.n_embd)?, None => vec![] };
        let nx = self.next.as_deref_mut().unwrap();
        nx.gpu.put(&xs, &nx.x, 0)?;
        if !pe.is_empty() { nx.gpu.put(&pe, &nx.bufs["emb"], 0)?; }
        nx.rows_pass(rows, pos)
    }

    /// This part and the parts after it.
    /// Layers per part: the split of the layers over the devices.
    pub fn part_layers(&self) -> Vec<usize> { self.parts().map(|p| p.layers.len()).collect() }
    /// Read-only `DeviceLedger` snapshots for each GPU part (used by `--verbose` / `detail!` diagnostics).
    pub fn ledger_snapshots(&self) -> Vec<crate::gpu_arena::DeviceLedger> {
        self.parts().map(|p| p.ledger.clone()).collect()
    }

    fn ensure_expert_caches_available(&self) -> anyhow::Result<()> {
        self.check_reload()?;
        for part in self.parts() {
            if let Some(cache) = &part.cache { cache.ensure_available()?; }
        }
        Ok(())
    }

    pub fn parts(&self) -> impl Iterator<Item = &GpuModel<'a>> { std::iter::successors(Some(self), |p| p.next.as_deref()) }

    /// Only during load. A failed resize invalidates the cache, so the caller must drop the model.
    pub fn shrink_for_warmup(&mut self) -> anyhow::Result<bool> {
        self.check_reload()?;
        let mut changed = false;
        let mut part = Some(self);
        while let Some(g) = part {
            if !g.can_reclaim_experts() {
                part = g.next.as_deref_mut();
                continue;
            }
            if g.pf_arena.is_none() && let Some(cache) = g.cache.as_mut() {
                let before = cache.slot_bytes_total();
                let reclaim_bytes = (before / 8).max(128 << 20);
                if before > 0 && cache.reclaim(g.m, &*g.gpu, crate::gpu_arena::ReclamationTarget::Bytes(reclaim_bytes), &mut g.ledger)?.1 {
                    g.gpu.graph_clear()?;
                    g.gpu.sync_freed()?;
                    let res = cache.budget_reservation(0)?;
                    g.ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
                    if let Ok((free_now, _)) = g.gpu.mem_info() { g.ledger.reconcile(free_now); }
                    crate::detail!("{}", g.ledger.detail_summary());
                    changed |= cache.slot_bytes_total() < before;
                }
            }
            part = g.next.as_deref_mut();
        }
        Ok(changed)
    }

    /// `POST /v1/vram`: resize each part's expert cache so that `reserve` bytes of its device stay free, counting
    /// every program's use (`None`: the `--vram-margin` the part loaded with), between one slot a pool and the size
    /// it loaded with. An expert that loses its slot runs on the CPU, so answers go on, slower; growing back takes the
    /// hottest experts by the routing counts. A mapped part (`STRATA_MAP_EXPERTS`) has no slots to resize: it reports
    /// its experts and leaves the device alone. After an error here the model should be loaded again.
    pub fn vram_reserve(&mut self, reserve: Option<usize>) -> anyhow::Result<serde_json::Value> {
        self.check_reload()?;
        let (mut slots, mut full_slots, mut bytes, mut full_bytes, mut free_min) = (0, 0, 0, 0, usize::MAX);
        let mut mapped = false;
        let mut devices = Vec::new();
        let mut grew = false;
        let mut part = Some(&mut *self);
        while let Some(g) = part {
            let can_reclaim = g.can_reclaim_experts();
            if let Some(cache) = g.cache.as_mut() {
                let keep = reserve.unwrap_or(g.vram_margin);
                if g.pf_arena.is_none() {
                    g.gpu.sync_freed()?;
                    let old_slots = cache.slots();
                    let before = cache.slot_bytes_total();
                    let free_now = g.gpu.mem_info()?.0;
                    g.ledger.reconcile(free_now);
                    let res = cache.budget_reservation(0)?;
                    let want = crate::gpu_arena::DeviceBudget::target_expert_bytes(
                        before,
                        res.metadata_bytes,
                        res.segment_slack_bytes,
                        free_now,
                        keep,
                    );
                    let changed_res = if want < before {
                        if !can_reclaim {
                            anyhow::bail!("cannot shrink expert cache while Vulkan MoE dense layer streaming requires full expert residency");
                        }
                        cache.reclaim(g.m, &*g.gpu, crate::gpu_arena::ReclamationTarget::Bytes(before - want), &mut g.ledger).map(|r| r.1)
                    } else {
                        cache.resize_accounted(g.m, &*g.gpu, want, &mut g.ledger)
                    };
                    if finish_cache_update(&*g.gpu, changed_res)? {
                        g.gpu.sync_freed()?;
                        let res = cache.budget_reservation(0)?;
                        g.ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
                        if let Ok((free_after, _)) = g.gpu.mem_info() { g.ledger.reconcile(free_after); }
                        crate::detail!("{}", g.ledger.detail_summary());
                        crate::say!("vram: expert cache {} -> {} MB ({} of {} slots), {} MB of VRAM free",
                            before >> 20, cache.slot_bytes_total() >> 20, cache.slots(), cache.full().1, g.gpu.mem_info()?.0 >> 20);
                    }
                    grew |= cache.slots() > old_slots;
                }
                mapped |= cache.mapped();
                let free = g.gpu.mem_info()?.0;
                devices.push(serde_json::json!({"reserve_mib": keep >> 20, "expert_slots": cache.slots(),
                    "expert_cache_mib": cache.slot_bytes_total() >> 20, "expert_mapped_mib": cache.mapped_bytes() >> 20,
                    "vram_free_mib": free >> 20}));
                (slots, full_slots) = (slots + cache.slots(), full_slots + cache.full().1);
                (bytes, full_bytes) = (bytes + cache.slot_bytes_total(), full_bytes + cache.full().0);
                free_min = free_min.min(free);
            }
            part = g.next.as_deref_mut();
        }
        anyhow::ensure!(!devices.is_empty(), "this model has no expert cache to resize");
        if grew {
            // A CPU expert can round differently. Let active replies finish
            // with their live KV, but never extend those prefixes on reuse.
            let mut part = Some(&mut *self);
            while let Some(g) = part {
                g.forget_saved();
                g.parked.clear();
                g.reply_base.clear();
                g.reply_mark = 0;
                g.reply_kept = false;
                for slot in &mut g.seqs {
                    slot.saved_ids.clear();
                    slot.checkpoints.clear();
                    slot.reply_kept = false;
                }
                part = g.next.as_deref_mut();
            }
            crate::detail!("vram: cleared reusable prefixes after expert cache growth");
        }
        if mapped {
            crate::say!("vram: the experts are read in place (STRATA_MAP_EXPERTS), so there are no slots to resize; only the still-free device memory is reported");
        }
        Ok(serde_json::json!({"status": "ok", "reserve_mib": reserve.map(|r| r >> 20), "mapped": mapped, "expert_slots": slots,
            "expert_slots_full": full_slots, "expert_cache_mib": bytes >> 20, "expert_cache_full_mib": full_bytes >> 20,
            "vram_free_mib": free_min >> 20, "devices": devices}))
    }

    pub fn pf_chunk_bounds(&self) -> Option<(usize, usize)> { self.pf_auto.map(|a| (a.min, a.max)) }
    pub fn pf_chunk(&self) -> usize { self.pf.as_ref().map_or(0, |p| p.chunk) }
    pub(super) fn pf_chunk_min(&self) -> usize {
        let (mut min, mut all) = (usize::MAX, true);
        let mut part = Some(self);
        while let Some(q) = part {
            match q.pf.as_ref() { Some(p) => min = min.min(p.chunk), None => all = false }
            part = q.next.as_deref();
        }
        if !all || min == usize::MAX { 0 } else { min }
    }

    pub(super) fn pf_missing(&self) -> bool {
        let mut part = Some(self);
        while let Some(q) = part {
            if q.pf.is_none() { return true }
            part = q.next.as_deref();
        }
        false
    }
    pub(super) fn pf_rows_max(&self) -> usize {
        self.pf_auto.map_or_else(|| self.pf.as_ref().map_or(0, |p| p.chunk), |a| a.max)
    }

    /// Whether a load of `m` can hold the dynamic arena. `--parallel` above 1, a LoRA, a multi-stream model, the
    /// mapped experts and the growing KV cache keep a fixed chunk instead, and only those loads run at a chunk other
    /// than the resting one.
    pub fn arena_possible(m: &Model, ns: usize) -> bool {
        Self::fixed_chunk_reason(m, ns).is_none()
    }

    fn fixed_chunk_reason(m: &Model, ns: usize) -> Option<&'static str> {
        if !m.cfg.is_moe() { return Some("a dense model"); }
        if m.cfg.mhc_streams != 0 { return Some("a multi-stream model"); }
        if ns != 1 { return Some("--parallel above 1"); }
        if !m.loras.is_empty() { return Some("an active LoRA"); }
        if crate::expert_cache::map_wanted(m) { return Some("mapped experts"); }
        std::env::var_os("STRATA_KV_GROW_MOE").is_some_and(|v| v != "0").then_some("a growing KV cache")
    }

    fn pf_set(&mut self, chunk: usize) -> anyhow::Result<bool> {
        let mut applied = true;
        let mut part = Some(self);
        while let Some(q) = part {
            if q.pf.as_ref().map(|p| p.chunk) == Some(chunk) { part = q.next.as_deref_mut(); continue; }
            let t0 = std::time::Instant::now();
            q.gpu.sync()?;
            if let (Some(arena), Some(cache)) = (q.pf_arena.as_ref(), q.cache.as_mut()) {
                let end = arena.addr() + arena.len() as u64;
                let limit = end.saturating_sub(prefill::Scratch::slab_bytes(q.m, chunk) as u64) & !15;
                let (pools_end, moved) = match cache.reclaim(q.m, &*q.gpu, crate::gpu_arena::ReclamationTarget::BelowAddress(limit), &mut q.ledger) {
                    Ok(v) => v,
                    Err(e) => { let _ = q.gpu.graph_clear(); return Err(e) }
                };
                if moved { q.gpu.graph_clear()?; }
                debug_assert_eq!(pools_end % 16, 0, "pool slots are 16-byte strides from a 256-byte-aligned arena");
                let want = prefill::Scratch::slab_bytes(q.m, chunk);
                let avail = (end - pools_end) as usize;
                let floor = prefill::Scratch::slab_bytes(q.m, q.pf_auto.map_or(chunk, |a| a.min));
                if avail < floor {
                    return Err(anyhow::anyhow!("prefill buffer: the arena's free end holds {} MB, the resting buffer needs {} MB",
                        avail >> 20, floor >> 20));
                }
                let chunk = if avail < want {
                    let min = q.pf_auto.map_or(chunk, |a| a.min);
                    let fit = prefill::Scratch::fit_chunk(q.m, avail, min, chunk);
                    crate::say!("prefill buffer: {chunk} tokens needs {} MB, the host cache's free slots cover {} MB; using {fit} tokens", want >> 20, avail >> 20);
                    fit
                } else { chunk };
                let need = prefill::Scratch::slab_bytes(q.m, chunk);
                let base = end.saturating_sub(need as u64) & !15;
                let prev = q.pf.take().map(|old| old.chunk);
                q.gpu.sync_freed()?;
                let scratch = match pools_end <= base {
                    true => prefill::Scratch::with_slab(q.m, &*q.gpu, chunk, Buf::new(base, (end - base) as usize, arena.clone())),
                    false => Err(anyhow::anyhow!("prefill buffer: {chunk} tokens needs {} MB, the arena's free end holds {} MB", need >> 20, avail >> 20)),
                };
                let (scratch, built) = match scratch {
                    Ok(s) => (s, true),
                    Err(e) => match prev {
                        None => return Err(e).with_context(|| format!("prefill buffer of {chunk} tokens")),
                        Some(old) => {
                            let want = prefill::Scratch::slab_bytes(q.m, old);
                            let (pools_end, moved) = match cache.reclaim(q.m, &*q.gpu, crate::gpu_arena::ReclamationTarget::BelowAddress(end.saturating_sub(want as u64) & !15), &mut q.ledger) {
                                Ok(v) => v,
                                Err(e2) => { let _ = q.gpu.graph_clear(); return Err(e2) }
                            };
                            if moved { q.gpu.graph_clear()?; }
                            let avail = (end - pools_end) as usize;
                            let min = q.pf_auto.map_or(old, |a| a.min);
                            let old = if avail >= want { old } else { prefill::Scratch::fit_chunk(q.m, avail, min, old) };
                            let want = prefill::Scratch::slab_bytes(q.m, old);
                            let base = end.saturating_sub(want as u64) & !15;
                            if pools_end > base {
                                return Err(e).with_context(|| format!("prefill buffer of {old} tokens: the pools cover the slab"));
                            }
                            match prefill::Scratch::with_slab(q.m, &*q.gpu, old, Buf::new(base, (end - base) as usize, arena.clone())) {
                                Ok(s) => { crate::say!("prefill buffer: {e:#}; back to the {old} token buffer"); (s, false) }
                                Err(e2) => return Err(e2).with_context(|| format!("prefill buffer of {old} tokens")),
                            }
                        }
                    }
                };
                applied &= built;
                q.ledger.set_category(crate::gpu_arena::BudgetCategory::PrefillScratch, scratch.bytes());
                let res = cache.budget_reservation(0)?;
                q.ledger.commit_expert_cache(res.target_bytes, res.metadata_bytes, res.segment_slack_bytes, res.strategy);
                crate::detail!("{}", q.ledger.detail_summary());
                q.pf = Some(scratch);
                q.gpu.graph_clear()?;
                if built {
                    crate::say!("prefill buffer: {chunk} tokens, {} MB at {:#x}; expert slots {}; VRAM {} MB free ({:.0} ms)",
                        need >> 20, base, cache.slots(), q.gpu.mem_info()?.0 >> 20,
                        t0.elapsed().as_secs_f64() * 1e3);
                }
                part = q.next.as_deref_mut();
                continue;
            }
            q.gpu.sync_freed()?;
            let prev = q.pf.take().map(|p| p.chunk);
            q.gpu.sync_freed()?;
            let slots0 = q.cache.as_ref().map_or(0, |c| c.slots());
            let before = q.cache.as_ref().map_or(0, |c| c.slot_bytes_total());
            let mut budget = (before + q.gpu.mem_info()?.0).saturating_sub(q.vram_margin).saturating_sub(prefill::Scratch::bytes_for(q.m, chunk));
            let mut scratch = None;
            let mut err = None;
            for attempt in 0..2 {
                if let Some(cache) = q.cache.as_mut() {
                    finish_cache_update(&*q.gpu, cache.resize_accounted(q.m, &*q.gpu, budget, &mut q.ledger))?;
                }
                q.gpu.sync_freed()?;
                match prefill::Scratch::new(q.m, &*q.gpu, chunk) {
                    Ok(s) => { scratch = Some(s); break }
                    Err(e) if attempt == 0 && q.cache.is_some() => {
                        crate::say!("prefill buffer of {chunk} tokens: {e:#}; giving the expert cache {} MB back to try again", budget / 4 >> 20);
                        budget -= budget / 4;
                    }
                    Err(e) => { err = Some(e); break }
                }
            }
            let Some(s) = scratch else {
                let e = err.unwrap_or_else(|| anyhow::anyhow!("prefill buffer of {chunk} tokens: no VRAM left after four tries"));
                if let Some(old) = prev {
                    if let Ok(s) = prefill::Scratch::new(q.m, &*q.gpu, old) {
                        crate::say!("prefill buffer: {e:#}; back to the {old} token buffer");
                        q.pf = Some(s);
                        applied = false;
                        part = q.next.as_deref_mut();
                        continue;
                    }
                }
                return Err(e).with_context(|| format!("prefill buffer of {chunk} tokens"));
            };
            q.pf = Some(s);
            q.gpu.graph_clear()?;
            crate::say!("prefill buffer: {chunk} tokens, {} MB; expert slots {slots0} -> {}; {} MB of VRAM free ({:.0} ms)",
                prefill::Scratch::bytes_for(q.m, chunk) >> 20, q.cache.as_ref().map_or(0, |c| c.slots()),
                q.gpu.mem_info()?.0 >> 20, t0.elapsed().as_secs_f64() * 1e3);
            part = q.next.as_deref_mut();
        }
        Ok(applied)
    }

    pub(super) fn pf_grow(&mut self, tokens: usize) -> anyhow::Result<()> {
        let Some((min, max)) = self.pf_chunk_bounds() else { return Ok(()) };
        if self.pf_missing() || tokens <= self.pf_chunk_min() { return Ok(()) }
        let max = max.max(1);
        let passes = tokens.div_ceil(max).max(1);
        let want = tokens.div_ceil(passes).next_multiple_of(256).min(max);
        let mut cand = want.max(min);
        loop {
            match self.pf_set(cand) {
                Ok(true) => return Ok(()),
                Ok(false) if cand > min => {
                    let next = ((cand / 2) / 256 * 256).max(min);
                    if next >= cand { return Ok(()) }
                    crate::say!("prefill buffer: {cand} tokens did not fit, trying {next}");
                    cand = next;
                }
                Ok(false) => return Ok(()),
                Err(e) if cand > min => {
                    let next = ((cand / 2) / 256 * 256).max(min);
                    if next >= cand { return Err(e) }
                    crate::say!("prefill buffer: {e:#}; trying {next} tokens");
                    cand = next;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Give the VRAM the prompt's buffer took back to the pools. True when that happened, i.e. when there are slots
    /// for `adapt_experts` to place into; the pools already had them when the chunk never left the resting size.
    pub fn pf_end(&mut self) -> anyhow::Result<bool> {
        self.check_reload()?;
        let Some((min, _)) = self.pf_chunk_bounds() else { return Ok(false) };
        let mut big = false;
        let mut part = Some(&*self);
        while let Some(q) = part {
            if q.pf.as_ref().map_or(true, |p| p.chunk > min) { big = true; }
            part = q.next.as_deref();
        }
        if !big { return Ok(false) }
        let applied = self.pf_set(min)?;
        if !applied {
            crate::say!("prefill buffer: the {} token buffer does not fit back; the pools stay as they are", min);
        }
        Ok(applied)
    }

    /// Temporarily shrink GPU 0's expert cache so at least `need` bytes of VRAM are free while `f` runs (e.g.
    /// vision encoding when `--vram-margin 0` left GPU 0 full), then grow the cache back to its previous budget.
    pub fn with_vram_room<T>(&mut self, need: usize, f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
        self.check_reload()?;
        ensure!(self.stream.is_none(), "with_vram_room is not supported with dense layer streaming");
        let Some(cache) = self.cache.as_mut().filter(|_| need > 0) else { return f(); };
        self.gpu.sync_freed()?;
        let free = self.gpu.mem_info()?.0;
        let prev_budget = cache.slot_bytes_total();
        crate::detail!("vision VRAM before encode (bytes): need {need}, free {free}, expert pool {prev_budget}, margin {}", self.vram_margin);
        if free >= need { return f(); }
        let want = (prev_budget + free).saturating_sub(need);
        let shrunk = match cache.resize_accounted(self.m, &*self.gpu, want, &mut self.ledger) {
            Ok(changed) => changed,
            Err(e) => {
                let _ = self.gpu.graph_clear();
                return Err(e);
            }
        };
        if !shrunk {
            crate::detail!("vision expert pool unchanged (bytes): target {want}, actual {}", cache.slot_bytes_total());
            return f();
        }
        crate::detail!("vision expert pool after shrink (bytes): target {want}, actual {}", cache.slot_bytes_total());
        let ready = self.gpu.graph_clear().and_then(|_| self.gpu.sync_freed());
        after_cache_shrink(ready, f, || {
            let cur_budget = cache.slot_bytes_total();
            self.gpu.sync_freed()?;
            let free = self.gpu.mem_info()?.0;
            let target = (cur_budget + free)
                .saturating_sub(self.vram_margin)
                .min(prev_budget);
            let restore_res = match cache.resize_accounted(self.m, &*self.gpu, target, &mut self.ledger) {
                Ok(changed) => Ok(changed),
                Err(e) => {
                    crate::detail!("vision expert pool restore failed at {target} bytes: {e:#}");
                    // Target growth failed (e.g. VRAM taken elsewhere); recover the smaller valid pool size
                    // (or 1-slot floor) so the cache is never left with empty pools.
                    cache.resize_accounted(self.m, &*self.gpu, cur_budget, &mut self.ledger)
                        .or_else(|_| cache.resize_accounted(self.m, &*self.gpu, 0, &mut self.ledger))
                        .map(|_| true)
                        .map_err(|r| anyhow::anyhow!("restoring expert cache failed ({r:#}) after {e:#}"))
                }
            };
            crate::detail!("vision expert pool restore (bytes): free before {free}, target {target}, actual {}", cache.slot_bytes_total());
            if finish_cache_update(&*self.gpu, restore_res)? {
                self.gpu.sync_freed()?;
            }
            Ok(())
        })
    }

    /// Number of prefix rows `prefill_image_with` would reuse from the saved, stashed or parked states for `tokens`
    /// and `keep`, without mutating any state. Lets callers skip encoding images whose rows are already cached.
    ///
    /// A lower bound, never an over-estimate: `image_reuse_keys` asks nothing of a prompt that takes the draft head
    /// aside (`image_mtp` keeps it), and a windowed slot's rows are not positions, so both report nothing here while
    /// `cache_begin` (which runs with the head aside, and resets a window) may still find a state. Encoding an image
    /// this misses is wasteful, skipping one it claims is not: the fit predicate below is the same one `cache_begin`
    /// selects with.
    pub fn cached_image_prefix(&self, tokens: &[u32], keep: usize) -> usize {
        let t = self.tail();
        let keys = image_reuse_keys(tokens, keep, (t.mtp.is_some() && !self.image_mtp()) || t.dflash.is_some());
        // As `cache_begin`: a slot whose K/V slid starts over.
        if keys.is_empty() || self.windowed(self.cur) { return 0; }
        let (hit, own, cv) = (self.saved_ids.len(), self.owner, self.cvec_enabled());
        let stashed = self.sys().filter(|c| c.owner == own && c.cvec == cv)
            .map_or(0, |c| if keys.starts_with(&c.ids) { c.n() } else { 0 });
        let extends = hit > 0 && hit >= stashed && self.saved_owner == own && self.saved_cvec == cv && keys.starts_with(&self.saved_ids);
        let best = self.parked.iter().filter(|p| p.owner == own && p.cvec == cv && keys.starts_with(&p.ids) && self.parked_fits(p))
            .map(|p| p.ids.len()).max()
            .filter(|&n| n > stashed && !(extends && n <= hit));
        if let Some(n) = best { n } else if extends { hit } else { stashed }
    }

    /// The part that computes the logits.
    fn tail(&self) -> &GpuModel<'a> { self.parts().last().unwrap() }
    /// `tail`, which also holds the MTP draft head.
    fn tail_mut(&mut self) -> &mut GpuModel<'a> {
        let mut p = self;
        while p.next.is_some() { p = p.next.as_deref_mut().unwrap(); }
        p
    }

    /// Run the forward of `nt` tokens (input in `x`, per-token values in `step_buf`) through this part and the
    /// parts after it. The last part's forward is left running, as `run` leaves it.
    fn pass(&mut self, nt: usize) -> anyhow::Result<()> {
        let t0 = std::time::Instant::now();
        // Paged KV: this ubatch's placement (the written cells' pages resident for every layer, victims written back,
        // saved pages reloaded); each paged layer streams its own attended pages + uploads its own table in `run`.
        if self.kvrt.is_some() { self.kv_stream_ubatch(self.pos, nt)?; }
        self.run(nt)?;
        if self.next.is_none() { return Ok(()); }
        self.gpu.sync()?;
        let t1 = std::time::Instant::now();
        self.finish(nt, gq_min(self.pos, nt), None)?;
        let c = &self.m.cfg;
        let xs = self.gpu.get::<f32>(&self.x, 0, nt * c.hc_n.max(1) * c.n_embd)?;
        let pe = match self.bufs.get("emb") { Some(e) => self.gpu.get::<f32>(e, 0, nt * c.n_embd)?, None => vec![] };
        let nx = self.next.as_deref_mut().unwrap();
        nx.gpu.put(&xs, &nx.x, 0)?;
        if !pe.is_empty() { nx.gpu.put(&pe, &nx.bufs["emb"], 0)?; }
        let seq = nx.begin_seq();
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(nx.pos + t) as i32, seq as i32]).collect();
        nx.gpu.put(&steps, &nx.step_buf, 0)?;
        nx.rope_offset = self.rope_offset;
        nx.mrope = self.mrope;
        if self.mrope { nx.gpu.put(&self.gpu.get::<i32>(&self.mrope_buf, 0, 8)?, &nx.mrope_buf, 0)?; }
        nx.gpu.put(&(0..nt).flat_map(|t| [(nx.pos + t) as i32 + nx.rope_offset, seq as i32]).collect::<Vec<_>>(), &nx.rope_buf, 0)?;
        self.split_time.0 += t1 - t0;
        self.split_time.1 += t1.elapsed();
        nx.pass(nt)
    }

    /// Put the embeddings of `tokens` into `x` (repeated per hyper-connection stream) and their PLE input into "emb".
    fn put_embed(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        let hc = self.m.cfg.hc_n.max(1);
        let mut emb: Vec<f32> = tokens.iter().flat_map(|&t| self.m.embed(t).repeat(hc)).collect();
        for r in &mut self.rpc { r.step(self.pos, tokens.len(), &mut emb)?; }
        self.gpu.put(&emb, &self.x, 0)?;
        if self.ple_ring.is_some() {
            self.ple_undo = (self.ple_prev, tokens.to_vec());
            let pe = self.m.ple_batch(&mut self.ple_prev, tokens);
            self.gpu.put(&pe, &self.bufs["emb"], 0)?;
        }
        self.note_short_tokens(tokens);
        Ok(())
    }

    fn decode_head_buffer(&self) -> &'static str {
        if self.tail().hada.is_some() && self.m.cfg.hadamard.as_ref().is_some_and(|r| r.dense) { "hr" } else { "h" }
    }

    /// The last n_embd floats fed to the output projection, before activation quantization.
    /// Call immediately after a successful nonempty step, verify or prefill on a single sequence
    /// without drafts or prompt caching. Other operations can reuse the scratch buffer.
    pub fn last_head_input(&self) -> anyhow::Result<Vec<f32>> {
        self.check_reload()?;
        let (name, row) = self.last_head.context("no head input available")?;
        let t = self.tail();
        let ne = self.m.cfg.n_embd;
        t.gpu.get::<f32>(&t.bufs[name], row * ne, ne)
    }

    /// Like `verify`, also returning one projection input per token in the same order.
    /// The batch size is limited by `tmax()`.
    #[allow(clippy::type_complexity)]
    pub fn verify_with_head_inputs(&mut self, tokens: &[u32]) -> anyhow::Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let logits = self.verify(tokens)?;
        let t = self.tail();
        let ne = self.m.cfg.n_embd;
        let inputs = t.gpu.get::<f32>(&t.bufs[self.decode_head_buffer()], 0, tokens.len() * ne)?;
        Ok((logits, inputs.chunks_exact(ne).map(|row| row.to_vec()).collect()))
    }

    /// One ubatch's paged KV placement: the sync lands the previous ubatch's attention (a layer's ring slot must not
    /// be refilled while it still reads), `place` makes the written cells' pages resident — the one residency every
    /// layer shares — and the evicted victims' KV writes back pool->host + the re-promoted saved pages load host->pool
    /// before any layer's stream-in reads the host store. The layers' attended pages stream per layer, just before each
    /// layer's attention (`paged_table_for`), since a QSA layer's selection is not known until its turn in the loop.
    fn kv_stream_ubatch(&mut self, pos0: usize, nt: usize) -> anyhow::Result<()> {
        self.gpu.sync()?;
        let written: Vec<usize> = (pos0..pos0 + nt).collect();
        let debug = std::env::var_os("STRATA_KV_DEBUG").is_some();
        let rt = self.kvrt.as_mut().unwrap();
        // A ubatch of decode size (a token, or a short batch) lifts the resident cap to the decode budget: its
        // layers promote attended cold pages into the extra slots; a prefill chunk keeps the prefill cap and demotes
        // the warm-up pages back.
        let (victims, reloades) = rt.place(&written, nt <= crate::kv_stream::DECODE_MAX_TOKENS)?;
        rt.write_back(self.gpu.as_ref(), &victims)?;
        rt.load_page(self.gpu.as_ref(), &reloades)?;
        if debug { crate::say!("kvdbg ubatch {pos0}+{nt}: victims {victims:?} reloads {reloades:?}"); }
        Ok(())
    }

    /// One paged layer's streaming coordination, just before its attention: stream the layer's attended non-resident
    /// pages host->device into the shared ring slot, upload its page table to its own buffer, and return that buffer's
    /// address (the layer's `kv_store_paged` + attention read it). `attended` = the layer's selected cells (QSA), all
    /// cells so far (dense attention), plus whatever the caller adds (the written cells, the window tail). `n_kv` sizes
    /// the table.
    fn paged_table_for(&self, pl: usize, attended: &[usize], n_kv: usize) -> anyhow::Result<u64> {
        let table = self.kvrt.as_ref().unwrap().layer_table(self.gpu.as_ref(), pl, attended, n_kv)?;
        self.gpu.put(&table, &self.ptables[pl], 0)?;
        Ok(self.ptables[pl].addr())
    }

    /// Run one token; returns logits over the vocabulary.
    pub fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        self.ensure_expert_caches_available()?;
        self.check_stream_ready()?;
        self.stream_operation(|model| model.step_inner(token))
    }

    fn step_inner(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        if self.pos >= self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.kv_room(1)?;
        self.dflash_commit_ctx()?;
        let prof = std::env::var_os("STRATA_VK_PROF").is_some();
        let t0 = prof.then(std::time::Instant::now);
        let seq = self.begin_seq();
        self.put_embed(&[token])?;
        self.gpu.put(&[self.kv_row(self.pos) as i32, seq as i32], &self.step_buf, 0)?;
        self.gpu.put(&[self.pos as i32 + self.rope_offset, seq as i32], &self.rope_buf, 0)?;
        let t1 = prof.then(std::time::Instant::now);
        self.pass(1)?;
        let t2 = prof.then(std::time::Instant::now);
        let t = self.tail();
        #[cfg(test)]
        self.inject_stream_fault(StreamFault::ReadLogits)?;
        let mut logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?;
        if t.finish(1, gq_min(self.pos, 1), None)? { logits = t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?; }
        let t3 = prof.then(std::time::Instant::now);
        self.after_forward(1)?;
        self.last_head = Some((self.decode_head_buffer(), 0));
        if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t0, t1, t2, t3) {
            let t4 = std::time::Instant::now();
            crate::say!("step_prof pos={}: embed_htod={:.1}us pass_submit={:.1}us gpu_wait_dtoh={:.1}us after_experts={:.1}us total={:.1}us",
                self.pos, (t1 - t0).as_secs_f64() * 1e6, (t2 - t1).as_secs_f64() * 1e6, (t3 - t2).as_secs_f64() * 1e6, (t4 - t3).as_secs_f64() * 1e6, (t4 - t0).as_secs_f64() * 1e6);
        }
        Ok(logits)
    }

    /// `step` that returns the greedy next token (argmax of the logits, first on ties) instead of the logits.
    pub fn step_greedy(&mut self, token: u32) -> anyhow::Result<u32> {
        Ok(self.verify_greedy(&[token], |_| 0)?.1)
    }

    /// Run up to `TMAX` tokens at positions pos.. in one forward (each weight read once); returns logits per token.
    /// Hidden state t stays in row t of `x` (see `mtp_draft`).
    pub fn verify(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        self.check_stream_ready()?;
        self.stream_operation(|model| model.verify_inner(tokens))
    }

    fn verify_inner(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<Vec<f32>>> {
        let nvoc = self.m.cfg.n_vocab;
        let logits = self.verify_flat(tokens)?;
        self.last_head = Some((self.decode_head_buffer(), tokens.len() - 1));
        Ok(logits.chunks(nvoc).map(|c| c.to_vec()).collect())
    }

    /// Flat version of `verify`: single contiguous `tokens.len() * n_vocab` buffer with zero per-row copy.
    fn verify_flat(&mut self, tokens: &[u32]) -> anyhow::Result<Vec<f32>> {
        let nvoc = self.m.cfg.n_vocab;
        self.verify_run(tokens)?;
        let t = self.tail();
        #[cfg(test)]
        self.inject_stream_fault(StreamFault::ReadLogits)?;
        let mut logits = t.gpu.get::<f32>(&t.logits, 0, tokens.len() * nvoc)?;
        if t.finish(tokens.len(), gq_min(self.pos, tokens.len()), None)? { logits = t.gpu.get::<f32>(&t.logits, 0, tokens.len() * nvoc)?; }
        self.after_forward(tokens.len())?;
        Ok(logits)
    }

    /// Verify sampled (`smp.temp > 0`) speculative `toks = [t, d_1..d_m]` using:
    /// 1) GPU `topk_rows` (1 KB D2H instead of 4-6 MB D2H) when `smp.can_use_topk(32)`;
    /// 2) Zero-clone `verify_flat` + in-place `pick_mut`/`accept_mut` fallback otherwise.
    fn verify_spec_sampled(&mut self, toks: &[u32], smp: &mut Sampler) -> anyhow::Result<(usize, u32)> {
        let (m, nvoc) = (toks.len() - 1, self.m.cfg.n_vocab);
        const K_GPU: usize = 32;
        if smp.can_use_topk(K_GPU) && std::env::var_os("STRATA_NO_GPU_TOPK").is_none() {
            self.verify_run(toks)?;
            let t = self.tail();
            let mut tk = t.gpu.topk_rows(t.logits.addr(), nvoc, toks.len(), K_GPU)?;
            // Without a top-k nothing has waited for the step yet, and `finish` and `after_forward` read what it wrote.
            if tk.is_none() { t.gpu.sync()?; }
            if t.finish(toks.len(), gq_min(self.pos, toks.len()), None)? {
                tk = t.gpu.topk_rows(t.logits.addr(), nvoc, toks.len(), K_GPU)?;
            }
            self.after_forward(toks.len())?;
            if let Some(tk) = tk {
                let mut n = 0;
                loop {
                    let row_tk = &tk[n * K_GPU..(n + 1) * K_GPU];
                    if n == m {
                        if let Some(x) = smp.pick_topk(row_tk)? { return Ok((n, x as u32)); }
                        let mut row = self.tail().gpu.get::<f32>(&self.tail().logits, n * nvoc, nvoc)?;
                        return Ok((n, smp.pick_mut(&mut row)? as u32));
                    }
                    match smp.accept_topk(row_tk, toks[n + 1] as usize)? {
                        Some(None) => n += 1,
                        Some(Some(x)) => return Ok((n, x as u32)),
                        None => {
                            let mut row = self.tail().gpu.get::<f32>(&self.tail().logits, n * nvoc, nvoc)?;
                            match smp.accept_mut(&mut row, toks[n + 1] as usize)? {
                                None => n += 1,
                                Some(x) => return Ok((n, x as u32)),
                            }
                        }
                    }
                }
            }
            let mut l = self.tail().gpu.get::<f32>(&self.tail().logits, 0, toks.len() * nvoc)?;
            let mut n = 0;
            loop {
                let row = &mut l[n * nvoc..(n + 1) * nvoc];
                if n == m { return Ok((n, smp.pick_mut(row)? as u32)); }
                match smp.accept_mut(row, toks[n + 1] as usize)? { None => n += 1, Some(x) => return Ok((n, x as u32)) }
            }
        }
        let mut l = self.verify_flat(toks)?;
        let mut n = 0;
        loop {
            let row = &mut l[n * nvoc..(n + 1) * nvoc];
            if n == m { return Ok((n, smp.pick_mut(row)? as u32)); }
            match smp.accept_mut(row, toks[n + 1] as usize)? { None => n += 1, Some(x) => return Ok((n, x as u32)) }
        }
    }

    /// Single-token sampled step (`smp.temp > 0`) using GPU `topk_rows` when eligible.
    fn step_sampled(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<u32> {
        Ok(self.verify_spec_sampled(&[t], smp)?.1)
    }

    /// `verify` for greedy speculation: `keep` gets the argmax of every row; returns its row n and that row's argmax.
    fn verify_greedy(&mut self, tokens: &[u32], keep: impl FnOnce(&[u32]) -> usize) -> anyhow::Result<(usize, u32)> {
        self.check_reload()?;
        // A growing K/V grows here too (a long greedy decode passes the cap the prompt reserved).
        let (nt, nvoc) = (tokens.len(), self.m.cfg.n_vocab);
        if self.pos + nt > self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.kv_room(nt)?;
        self.dflash_commit_ctx()?;
        let prof = std::env::var_os("STRATA_VK_PROF").is_some();
        let t0 = prof.then(std::time::Instant::now);
        let seq = self.begin_seq();
        self.put_embed(tokens)?;
        let steps: Vec<i32> = (0..nt).flat_map(|t| [self.kv_row(self.pos + t) as i32, seq as i32]).collect();
        let rope: Vec<i32> = (0..nt).flat_map(|t| [(self.pos + t) as i32 + self.rope_offset, seq as i32]).collect();
        self.gpu.put(&steps, &self.step_buf, 0)?;
        self.gpu.put(&rope, &self.rope_buf, 0)?;
        let t1 = prof.then(std::time::Instant::now);
        self.pass(nt)?;
        let t2 = prof.then(std::time::Instant::now);
        let t = self.tail();
        let g = &t.gpu;
        g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
        let mut am: Vec<u32> = g.get::<i32>(&t.amax, 0, nt)?.into_iter().map(|x| x as u32).collect();
        if t.finish(nt, gq_min(self.pos, nt), None)? {
            g.argmax_rows(t.logits.addr(), nvoc, nt, t.amax.addr())?;
            am = g.get::<i32>(&t.amax, 0, nt)?.into_iter().map(|x| x as u32).collect();
        }
        let n = keep(&am);
        let t3 = prof.then(std::time::Instant::now);
        self.after_forward(nt)?;
        if let (Some(t0), Some(t1), Some(t2), Some(t3)) = (t0, t1, t2, t3) {
            let t4 = std::time::Instant::now();
            crate::say!("greedy_prof pos={}: embed_htod={:.1}us pass_submit={:.1}us gpu_wait_dtoh={:.1}us after_experts={:.1}us total={:.1}us",
                self.pos, (t1 - t0).as_secs_f64() * 1e6, (t2 - t1).as_secs_f64() * 1e6, (t3 - t2).as_secs_f64() * 1e6, (t4 - t3).as_secs_f64() * 1e6, (t4 - t0).as_secs_f64() * 1e6);
        }
        Ok((n, am[n]))
    }

    /// Enqueue the forward of `verify` (no logits copy).
    fn verify_run(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        let nt = tokens.len();
        if !(1..=self.tmax()).contains(&nt) { bail!("verify: {nt} tokens (1 to {})", self.tmax()); }
        if self.pos + nt > self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        self.kv_room(nt)?;
        self.dflash_commit_ctx()?;
        let seq = self.begin_seq();
        self.put_embed(tokens)?;
        let steps: Vec<i32> = (0..nt).flat_map(|t| [self.kv_row(self.pos + t) as i32, seq as i32]).collect();
        let rope: Vec<i32> = (0..nt).flat_map(|t| [(self.pos + t) as i32 + self.rope_offset, seq as i32]).collect();
        self.gpu.put(&steps, &self.step_buf, 0)?;
        self.gpu.put(&rope, &self.rope_buf, 0)?;
        self.pass(nt)
    }

    /// Save the DeltaNet and conv states (KV needs no copy: rewinding `pos` is enough).
    pub fn save_state(&mut self) -> anyhow::Result<()> {
        self.check_stream_ready()?;
        self.stream_operation(|model| {
            model.save_state_inner()?;
            if let Some(stream) = &mut model.stream { stream.saved_valid = true; }
            Ok(())
        })
    }

    pub(super) fn save_state_inner(&mut self) -> anyhow::Result<()> {
        self.dflash_commit_ctx()?;
        let g = &self.gpu;
        if self.saved.is_empty() { self.saved = alloc_saved(&**g, &self.layers, self.seqs.len() > 1)?; }
        let mut it = self.saved.iter();
        for l in &self.layers {
            if let Mixer::Delta { conv, s, .. } = &l.mixer {
                let (conv, s) = (&conv[self.cur], &s[self.cur]);
                let (bc, bs) = it.next().unwrap();
                g.dtod(conv, 0, bc, 0, conv.len())?;
                g.dtod(s, 0, bs, 0, s.len())?;
            }
        }
        if let Some(h) = &self.mtp {
            let src = h.eagle.as_ref().map_or(&self.x, |e| &e.cur_g);
            g.dtod(src, 0, &h.saved_x, 0, h.saved_x.len())?;
        }
        if let Some(pr) = &self.ple_ring { let (r, sr) = &pr[self.cur]; g.dtod(r, 0, sr, 0, r.len())?; }
        if let Some(q) = &self.qsa { let (r, sr) = (&q.ring[self.cur], &q.saved[self.cur]); g.dtod(r, 0, sr, 0, r.len())?; }
        self.saved_ple_prev = self.ple_prev;
        self.saved_pos = self.pos;
        self.saved_ids.clear();
        for r in &mut self.rpc { r.send(rpc::SAVE_STATE, &[])?; }
        if let Some(n) = self.next.as_mut() { n.save_state()?; }
        Ok(())
    }

    /// After a reply to a `prefill_cached` prompt: make the state after prompt + `fed` (the tokens decode fed) the
    /// saved one, so the next turn, whose history holds the reply, does not prefill it again. The state saved at the
    /// end of the history moves to the host stash (its KV rows stay in place): a next prompt that renders the reply
    /// differently (reasoning dropped) restarts from there, as before. `row` is the hidden row of the last token fed
    /// (decode's `row`, which the next `spec_step` would read). `drop`: trailing tokens of `fed` the next history
    /// leaves out (templates trim the reply's trailing whitespace); when the last `spec_step` verified them, the state
    /// goes back to before them (`rollback`, as a rejected draft does), or to the state `mark_reply` saved there;
    /// else the whole reply is kept.
    pub fn keep_reply(&mut self, fed: &[u32], row: usize, drop: usize) -> anyhow::Result<()> {
        self.check_reload()?;
        let n = self.reply_base.len() + fed.len();
        if self.reply_base.is_empty() || fed.is_empty() || self.pos != n || self.windowed(self.cur) {
            crate::detail!("reply cache: not kept (prompt {}, fed {}, pos {})", self.reply_base.len(), fed.len(), self.pos);
            return Ok(());
        }
        // `row` > 0: the last `spec_step` / `hybrid_spec_step` verified `row` + 1 tokens and kept them, so its
        // snapshots hold the states inside it. A plain step (row 0) or non-MTP drafter leaves the reply whole.
        let (fed, row) = if drop > 0 && drop <= row && drop < fed.len() && !self.has_dflash()
            && !self.has_ext_draft() && self.tail().mtp.is_some() {
            let keep = row + 1 - drop;
            self.rollback(self.pos - row - 1, keep)?;
            self.tail_mut().mtp.as_mut().unwrap().pend.truncate(keep - 1);
            crate::detail!("reply cache: {drop} trailing tokens dropped");
            (&fed[..fed.len() - drop], keep - 1)
        } else if drop > 0 && drop < fed.len() && std::mem::take(&mut self.reply_mark) == n - drop
            && self.tail().mtp.as_ref().is_none_or(|h| h.pos + 1 >= n - drop) {
            // The whitespace began before the last `spec_step`: the state `mark_reply` saved before it. The draft
            // head's entries before it come from main rows (the step after the mark ran them).
            let mut ids = std::mem::take(&mut self.reply_base);
            ids.extend_from_slice(&fed[..fed.len() - drop]);
            crate::detail!("reply cache: kept {} tokens ({} of reply, {drop} trailing dropped)", ids.len(), fed.len() - drop);
            (self.saved_ids, self.saved_owner, self.saved_cvec) = (ids, self.owner, self.cvec_enabled());
            self.reply_kept = true;
            return Ok(());
        } else { (fed, row) };
        // The draft head: the entries of the drafts accepted last (made from draft hidden states) are redone from
        // the main rows, and the saved row is the last token's, as `spec_step` would do next. A head that fell
        // behind (plain steps near the context end) keeps no reply: `restore_state` takes it as filled.
        let pos = self.pos;
        let t = self.tail_mut();
        if let Some(h) = t.mtp.as_mut() {
            let pend = std::mem::take(&mut h.pend);
            if !pend.is_empty() && pend.len() == row { let hid = t.row_ptr(0); t.mtp_run(&pend, hid, false)?; }
            if t.mtp.as_ref().unwrap().pos + 1 != pos {
                crate::detail!("reply cache: not kept (draft head behind)");
                return Ok(());
            }
        }
        self.save_reply_state(row)?;
        let mut ids = std::mem::take(&mut self.reply_base);
        ids.extend_from_slice(fed);
        crate::detail!("reply cache: kept {} tokens ({} of reply)", ids.len(), fed.len());
        (self.saved_ids, self.saved_owner, self.saved_cvec) = (ids, self.owner, self.cvec_enabled());
        self.reply_kept = true;
        Ok(())
    }

    /// Inside a reply, before decode feeds a token that starts trailing whitespace (`fed` tokens of the reply fed,
    /// `row` the hidden row of the last): save the state here, as `keep_reply` would. A reply that ends in this
    /// whitespace keeps the state before it even when the last `spec_step` did not verify all of it.
    pub fn mark_reply(&mut self, fed: usize, row: usize) -> anyhow::Result<()> {
        self.check_reload()?;
        if self.reply_base.is_empty() || fed == 0 || self.pos != self.reply_base.len() + fed || self.windowed(self.cur)
            || (self.ngram.is_some() && self.tail().mtp.is_none()) || self.has_dflash() || self.has_ext_draft() { return Ok(()); }
        self.save_reply_state(row)?;
        self.reply_mark = self.pos;
        Ok(())
    }

    /// `save_state` inside a reply (`row`: the hidden row of the last token fed). The state saved at the end of the
    /// history moves to the host stash first.
    fn save_reply_state(&mut self, row: usize) -> anyhow::Result<()> {
        if self.rpc.is_empty() && !self.saved_ids.is_empty() && self.saved_pos == self.saved_ids.len() && self.saved_owner == self.owner && self.saved_cvec == self.cvec_enabled() {
            let (ids, owner, cv) = (self.saved_ids.clone(), self.saved_owner, self.saved_cvec);
            let parts = self.read_parts()?;
            self.set_sys(Checkpoint { ids, owner, sys: true, cvec: cv, parts });
        }
        self.save_state()?;
        let t = self.tail();
        if let Some(h) = t.mtp.as_ref().filter(|_| row > 0) {
            let src = h.eagle.as_ref().map_or(&t.x, |e| &e.cur_g);
            t.gpu.dtod(src, 4 * row * t.row_width(), &h.saved_x, 0, h.saved_x.len())?;
        }
        Ok(())
    }

    /// The buffers `save_state` fills.
    fn slot(&self) -> Vec<&Buf> {
        let mut v: Vec<&Buf> = self.saved.iter().flat_map(|(c, s)| [c, s]).collect();
        v.extend(self.mtp.as_ref().map(|h| &h.saved_x));
        v.extend(self.ple_ring.as_ref().map(|pr| &pr[self.cur].1));
        v.extend(self.qsa.as_ref().map(|q| &q.saved[self.cur]));
        v
    }

    /// The lengths of `slot`'s buffers. A model that has not saved a state yet has no `saved` buffers (`save_state`
    /// allocates them), so they count as `alloc_saved` will size them: a model just loaded then knows that a state
    /// read from a prompt cache file fits it, as it will once `unpark` has made the buffers.
    fn slot_lens(&self) -> Vec<usize> {
        saved_lens(&self.layers).flat_map(|(c, s)| [c, s])
            .chain(self.slot()[2 * self.saved.len()..].iter().map(|b| b.len())).collect()
    }

    /// The slot's `sys` checkpoint (see `Checkpoint`), if it has one.
    fn sys(&self) -> Option<&Checkpoint> { self.checkpoints.iter().find(|c| c.sys) }

    /// Make `c` the slot's `sys` checkpoint in place of the one it has.
    fn set_sys(&mut self, c: Checkpoint) {
        self.checkpoints.retain(|x| !x.sys);
        self.insert_checkpoint(c);
    }

    /// Put `c` among the slot's checkpoints, in position order.
    fn insert_checkpoint(&mut self, c: Checkpoint) {
        let n = c.n();
        let i = self.checkpoints.partition_point(|x| x.n() <= n);
        self.checkpoints.insert(i, c);
    }

    /// A host copy of every part's saved state (`slot`): its buffers with the position and the PLE tokens `save_state`
    /// recorded, one `CheckpointPart` per pipeline part.
    fn read_parts(&self) -> anyhow::Result<Vec<CheckpointPart>> {
        self.parts().map(|q| Ok(CheckpointPart {
            data: q.slot().iter().map(|b| q.gpu.get::<u8>(b, 0, b.len())).collect::<anyhow::Result<_>>()?,
            pos: q.saved_pos, ple_prev: q.saved_ple_prev,
        })).collect()
    }

    /// Enable context checkpoints while a prompt is prefilled: at most `n` per slot, at least `step` tokens apart
    /// (`--ctx-checkpoints`, `--checkpoint-min-step`). None under `--rpc` (a worker's state has no host copy) and
    /// none for a model without recurrent layers (its saved state is a position, which the K/V rows in place give).
    pub fn set_ctx_checkpoints(&mut self, n: usize, step: usize) {
        self.ck_step = step.max(1);
        self.ck_max = if n > 0 && !self.rpc.is_empty() {
            crate::say!("ctx-checkpoints: off, a worker's state has no host copy under --rpc");
            0
        } else if n > 0 && !self.has_delta() {
            crate::say!("ctx-checkpoints: off, the model has no recurrent layers to save");
            0
        } else { n };
        if self.ck_max == 0 { return; }
        if self.cache_ram == 0 {
            crate::say!("ctx-checkpoints {n}: --cache-ram is 0, none are taken");
        } else {
            crate::say!("ctx-checkpoints {n}: at most {n} per slot, {step_min} tokens apart, within --cache-ram (parked conversations take precedence)",
                step_min = self.ck_step);
        }
    }

    /// The bytes of one checkpoint at position `n`: every part's saved state and the tokens behind it.
    fn ck_bytes_at(&self, n: usize) -> usize {
        self.parts().map(|q| q.slot_lens().iter().sum::<usize>()).sum::<usize>() + 4 * n
    }

    /// Host memory of the parked conversations and of the context checkpoints of every slot, the `sys` entries not
    /// counted (a slot keeps them whatever `cache_ram` is, as it did before `--ctx-checkpoints`).
    fn host_states_bytes(&self) -> usize {
        self.parked.iter().map(Parked::bytes).sum::<usize>() + self.all_checkpoint_bytes()
    }

    /// The context checkpoints of every slot, the `sys` entries not counted.
    fn all_checkpoint_bytes(&self) -> usize {
        self.seqs.iter().flat_map(|q| &q.checkpoints).chain(self.checkpoints.iter())
            .filter(|c| !c.sys).map(Checkpoint::bytes).sum()
    }

    /// Drop the oldest context checkpoint (the `sys` entry stays) and return the bytes it held.
    fn take_oldest_checkpoint(&mut self) -> Option<usize> {
        let i = self.checkpoints.iter().position(|c| !c.sys)?;
        Some(self.checkpoints.remove(i).bytes())
    }

    /// `take_oldest_checkpoint` of slot `s`, whichever is current.
    fn take_oldest_checkpoint_of(&mut self, s: usize) -> Option<usize> {
        if s == self.cur { return self.take_oldest_checkpoint(); }
        let i = self.seqs[s].checkpoints.iter().position(|c| !c.sys)?;
        Some(self.seqs[s].checkpoints.remove(i).bytes())
    }

    /// The oldest checkpoint to drop for a full share: the current slot's first, else the one of the slot that was
    /// made current least recently (an idle slot before one answering a request).
    fn take_oldest_checkpoint_anywhere(&mut self) -> Option<usize> {
        if let Some(b) = self.take_oldest_checkpoint() { return Some(b); }
        let s = (0..self.seqs.len()).filter(|&s| self.seqs[s].checkpoints.iter().any(|c| !c.sys))
            .min_by_key(|&s| self.slot_used.get(s).copied().unwrap_or(0))?;
        self.take_oldest_checkpoint_of(s)
    }

    /// A context checkpoint at this chunk boundary of the whole prompt when one is due: the slot's position reached
    /// `ck_next`. Taken before the chunk runs, so it is the state after the tokens before it.
    fn checkpoint_due(&mut self, prompt: &[u32]) -> anyhow::Result<()> {
        if self.ck_max == 0 || self.pos < self.ck_next || self.pos > prompt.len() { return Ok(()) }
        self.ck_next = (self.pos / self.ck_step + 1) * self.ck_step;
        self.checkpoint(&prompt[..self.pos])
    }

    /// Take a context checkpoint: the state after `ids` (the prompt up to the current position), as `stash` keeps the
    /// system prompt's, without the parked copy: `save_state`, then a host copy of every part's saved state. As after
    /// `stash`, the GPU saved state and `saved_ids` are this state's; the end of the prompt saves over them. A slot
    /// keeps at most `ck_max`, one per position (a new one supersedes the old), and all slots together stay within
    /// `cache_ram` together with the parked conversations: for a new one the oldest checkpoint goes, the current
    /// slot's first; without room for it, none is taken, as a parked conversation is never dropped for one.
    fn checkpoint(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        let n = ids.len();
        let bytes = self.ck_bytes_at(n);
        let cap = self.cache_ram;
        let (mut dropped, mut total) = (0, self.host_states_bytes());
        while total + bytes > cap {
            match self.take_oldest_checkpoint_anywhere() { Some(b) => { total -= b; dropped += 1; } None => break }
        }
        if total + bytes > cap {
            crate::detail!("checkpoint: slot {} at {n} not taken: {bytes} B, {total} of {cap} B in use", self.cur);
            return Ok(())
        }
        while self.checkpoints.iter().filter(|c| !c.sys).count() >= self.ck_max {
            if self.take_oldest_checkpoint().is_some() { dropped += 1; }
        }
        let t0 = std::time::Instant::now();
        self.save_state()?;
        let parts = self.read_parts()?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let cv = self.cvec_enabled();
        let mut p = Some(&mut *self);
        while let Some(q) = p { q.saved_ids = ids.to_vec(); q.saved_owner = q.owner; q.saved_cvec = cv; p = q.next.as_deref_mut(); }
        self.checkpoints.retain(|c| c.sys || c.n() != n);
        self.insert_checkpoint(Checkpoint { ids: ids.to_vec(), owner: self.owner, sys: false, cvec: cv, parts });
        let k = self.checkpoints.iter().filter(|c| !c.sys).count();
        crate::detail!("checkpoint: slot {} at {n} ({} MiB in {ms:.1} ms, {k} of {}, {dropped} dropped)",
            self.cur, bytes as f64 / 1048576.0, self.ck_max);
        Ok(())
    }

    /// `save_state`, and keep a host copy of it as the state after `ids` (the system prompt). A slot with a sliding
    /// window stashes nothing, as `snapshot_saved` parks nothing: its K/V rows are not the positions of `ids`.
    pub fn stash(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        self.check_stream_ready()?;
        self.stream_operation(|model| model.stash_inner(ids))
    }

    pub(super) fn stash_inner(&mut self, ids: &[u32]) -> anyhow::Result<()> {
        self.save_state_inner()?;
        if let Some(stream) = &mut self.stream { stream.saved_valid = true; }
        // ponytail: a worker's state has no host copy, so `--rpc` keeps no stash; the saved state is the prompt's.
        if !self.rpc.is_empty() {
            (self.saved_ids, self.saved_owner) = (ids.to_vec(), self.owner);
            self.checkpoints.retain(|c| !c.sys);
            return Ok(());
        }
        if self.windowed(self.cur) {
            crate::detail!("stash: a windowed slot {} keeps no stash", self.cur);
            self.checkpoints.retain(|c| !c.sys);
            return Ok(());
        }
        let cv = self.cvec_enabled();
        let parts = self.read_parts()?;
        let mut p = Some(&mut *self);
        while let Some(q) = p {
            q.saved_ids = ids.to_vec();
            q.saved_owner = q.owner;
            q.saved_cvec = cv;
            p = q.next.as_deref_mut();
        }
        self.set_sys(Checkpoint { ids: ids.to_vec(), owner: self.owner, sys: true, cvec: cv, parts });
        // Also keep it among the parked states: the per-slot stash holds one system prompt, a caller that alternates
        // two would otherwise read each from scratch.
        if let Some(mut pk) = self.snapshot_saved(self.cache_ram)? {
            pk.sys = true;
            self.insert_parked(pk);
        }
        Ok(())
    }

    /// The KV caches of the attention layers (and of the draft head/DFlash) and their QSA pooled keys, whose rows are
    /// positions, each with the positions it holds.
    fn kv_bufs(&self) -> Vec<(&Buf, usize)> {
        let (rows, ctx) = (self.kv_rows(), self.ctx);
        self.layers.iter().map(|l| (l, rows)).chain(self.mtp.as_ref().map(|h| (&h.layer, rows)))
            .flat_map(|(l, n)| match &l.mixer {
                Mixer::Attn { kc, vc, qsa, .. } => {
                    // A paged layer's KV lives in the pool: its contiguous caches are empty (kvrt gates the park).
                    let mut out: Vec<(&Buf, usize)> = vec![];
                    if kc.len() > self.cur && vc.len() > self.cur { out.push((&kc[self.cur], n)); out.push((&vc[self.cur], n)); }
                    if let Some(a) = qsa { out.push((&a.pool[self.cur], ctx)); }
                    out
                }
                _ => vec![],
            })
            .chain(self.dflash.iter().flat_map(|df| df.layers.iter().flat_map(|dl| [(&dl.kc[self.cur], ctx), (&dl.vc[self.cur], ctx)])))
            .collect()
    }

    fn snapshot_bytes(&self, n: usize) -> usize {
        let mut size = 0;
        let mut p = Some(self);
        while let Some(q) = p {
            size += q.kv_bufs().iter().map(|(b, r)| b.len() / r * n).sum::<usize>() + q.slot().iter().map(|b| b.len()).sum::<usize>();
            p = q.next.as_deref();
        }
        size
    }

    /// Snapshot the current saved GPU state into a host-memory `Parked` record if it fits in `cache_ram`.

    /// Snapshot the current saved GPU state into a host-memory `Parked` record if it fits in `cache_ram`.
    fn snapshot_saved(&self, cap: usize) -> anyhow::Result<Option<Parked>> {
        let n = self.saved_ids.len();
        // A window's rows are not the positions of its ids; a worker's state has no host copy.
        if n == 0 || self.saved_pos != n || self.windowed(self.cur) || !self.rpc.is_empty() {
            crate::detail!("park: nothing to park ({} saved ids at position {}, windowed {})", n, self.saved_pos, self.windowed(self.cur));
            return Ok(None)
        }
        // The paged KV lives in the pool and the host store, not in the per-layer contiguous caches a parked state
        // snapshots and restores: under --kv-stream there is nothing coherent to park (multi-turn then re-prefills).
        if self.parts().any(|p| p.kvrt.is_some()) { return Ok(None) }
        let size = self.snapshot_bytes(n);
        if size > cap {
            crate::detail!("park: a {n}-token state needs {size} B, cache_ram is {cap} B: not parked");
            return Ok(None)
        }
        let mut parts = vec![];
        let mut p = Some(self);
        while let Some(q) = p {
            let g = &q.gpu;
            let slot = q.slot().iter().map(|b| g.get::<u8>(b, 0, b.len())).collect::<anyhow::Result<_>>()?;
            let kv = q.kv_bufs().iter().map(|(b, r)| g.get::<u8>(b, 0, b.len() / r * n)).collect::<anyhow::Result<_>>()?;
            parts.push(PartCopy { ple_prev: q.saved_ple_prev, slot, kv });
            p = q.next.as_deref();
        }
        Ok(Some(Parked { ids: self.saved_ids.clone(), owner: self.saved_owner, parts, sys: false, cvec: self.saved_cvec }))
    }

    fn insert_parked(&mut self, mut pk: Parked) {
        // A system-prompt state stays when a longer conversation that starts with it is parked. Only a state of the
        // same shape is replaced or shadowed: a state parked with the draft head aside must not drop the one parked
        // with it, which a later text prompt can still use.
        pk.sys |= self.parked.iter().any(|old| old.sys && old.same_shape(&pk) && old.owner == pk.owner && old.cvec == pk.cvec && old.ids == pk.ids);
        self.parked.retain(|old| !(old.same_shape(&pk) && old.owner == pk.owner && old.cvec == pk.cvec
            && (old.ids == pk.ids || (!old.sys && pk.ids.starts_with(&old.ids)))));
        self.parked.insert(0, pk);
        self.prompt_cache_dirty = true;
        // The parked conversations and the context checkpoints share `cache_ram`, and a parked state is a whole
        // conversation where a checkpoint is one position of one: when a parked state needs room, the oldest
        // checkpoint goes first (the current slot's, then the least recently used slot's), a parked state last.
        let (mut dropped, mut total) = (0, self.host_states_bytes());
        while total > self.cache_ram {
            match self.take_oldest_checkpoint_anywhere() { Some(b) => { total -= b; dropped += 1; } None => break }
        }
        while total > self.cache_ram {
            match self.parked.pop() { Some(p) => { total -= p.bytes(); dropped += 1; } None => break }
        }
        crate::detail!("park: {} states, {total} of {} B, {dropped} evicted", self.parked.len(), self.cache_ram);
    }

    /// The saved state is a kept reply and the stash holds the history before it (as `save_slot` tests).
    pub(super) fn reply_on_stash(&self) -> bool {
        self.reply_kept && self.sys().is_some_and(|c| c.owner == self.saved_owner && c.cvec == self.saved_cvec
            && c.n() < self.saved_ids.len() && self.saved_ids.starts_with(&c.ids))
    }

    /// On a conversation switch keep both ways of rendering the last turn
    /// when they fit. A template can omit reasoning, so the shorter history
    /// keeps priority if there is only room for one snapshot.
    fn park_conversation(&mut self) -> anyhow::Result<()> {
        if self.reply_on_stash() {
            let n = self.sys().unwrap().n();
            if self.cache_ram > 0 && let Some(cap) = self.cache_ram.checked_sub(self.snapshot_bytes(n))
                && let Some(pk) = self.snapshot_saved(cap)?
                && let Some(st) = self.stash_parked(&pk)?
            {
                self.insert_parked(pk);
                self.insert_parked(st);
                self.persist_parked();
                return Ok(());
            }
            self.unstash()?;
        }
        self.park()
    }

    /// Copy the saved state to host memory, so a later request that continues it can take it back (`unpark`); the
    /// least recently parked states go when they exceed the parked share of `cache_ram`.
    fn park(&mut self) -> anyhow::Result<()> {
        if let Some(pk) = self.snapshot_saved(self.cache_ram)? {
            self.insert_parked(pk);
            self.persist_parked();
        }
        Ok(())
    }

    fn persist_parked(&mut self) {
        if self.prompt_cache_path.is_some() {
            if let Err(e) = self.save_prompt_cache() {
                crate::say!("warning: could not save prompt cache: {e:#}");
            }
        }
    }

    /// Snapshot the current saved state into `parked` and persist to `prompt_cache_path` (Warm Start).
    pub fn sync_saved_to_prompt_cache(&mut self) -> anyhow::Result<()> {
        self.check_reload()?;
        let Some(path) = &self.prompt_cache_path else { return Ok(()) };
        if self.tail().drafts_off.is_some() { return Ok(()) }
        if !self.prompt_cache_dirty && !self.saved_ids.is_empty()
            && path.exists()
            && self.parked.iter().take(2).any(|pk| pk.owner == self.saved_owner && pk.cvec == self.saved_cvec && pk.ids == self.saved_ids)
        {
            return Ok(());
        }
        if let Some(pk) = self.snapshot_saved(self.cache_ram)? {
            // A kept reply supersedes the state at the end of its history (`insert_parked` drops a state the new one
            // continues), but a next turn that renders the reply differently (reasoning dropped) continues only that
            // history: in memory the stash serves it, so the file keeps it too, as `save_slot` does. Parked after
            // the reply, so the reply does not drop it. Only when `cache_ram` holds both: the stash is parked last,
            // so it would push the reply out, and the reply is the state a turn that keeps it continues.
            let stash = self.stash_parked(&pk)?.filter(|st| st.bytes() + pk.bytes() <= self.cache_ram);
            self.insert_parked(pk);
            if let Some(st) = stash { self.insert_parked(st); }
            self.save_prompt_cache()?;
        }
        Ok(())
    }

    /// Stable, versioned cache identity: format version, model architecture and config, resolved K/V modes,
    /// context/chunk, MTP draft length, part layout and row widths. Hashed with FNV-1a (stable across Rust releases,
    /// unlike `DefaultHasher`). A width match alone (q4 vs turbo4) is not compatibility.
    fn prompt_cache_identity(&self) -> Vec<u8> {
        let c = &self.m.cfg;
        let mut b = Vec::new();
        b.extend_from_slice(&PROMPT_CACHE_VERSION.to_le_bytes());
        b.extend_from_slice(&(c.arch.len() as u32).to_le_bytes());
        b.extend_from_slice(c.arch.as_bytes()); // arch string
        // GGUF header identity includes every shard's header and file size. It is a cheap guard, not a proof
        // that tensor payloads match; full weight hashing remains too expensive on the load path.
        let (model_size, model_header_hash) = self.m.w.g.header_hash();
        b.extend_from_slice(&model_size.to_le_bytes());
        b.extend_from_slice(&model_header_hash.to_le_bytes());
        b.extend_from_slice(&(c.n_layer as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_embd as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_head as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_head_kv as u32).to_le_bytes());
        b.extend_from_slice(&(c.head_dim as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_vocab as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_rot as u32).to_le_bytes());
        b.extend_from_slice(&(c.ssm_d_inner as u32).to_le_bytes());
        b.extend_from_slice(&(c.ssm_d_state as u32).to_le_bytes());
        b.extend_from_slice(&(c.n_nextn as u32).to_le_bytes());
        b.extend_from_slice(&(self.kv_kind.0.len() as u32).to_le_bytes());
        b.extend_from_slice(self.kv_kind.0.as_bytes());
        b.extend_from_slice(&(self.kv_kind.1.len() as u32).to_le_bytes());
        b.extend_from_slice(self.kv_kind.1.as_bytes());
        b.extend_from_slice(&(self.ctx as u32).to_le_bytes());
        #[cfg(feature = "cvec")]
        if let Some(cv) = &self.cvec { b.extend_from_slice(&cv.digest.to_le_bytes()); }
        // A replacement adapter can have exactly the same shapes. Read its weights only on first cache use.
        b.extend_from_slice(self.adapter_identity.get_or_init(|| {
            let mut b = Vec::new();
            b.extend_from_slice(&(self.m.loras.len() as u32).to_le_bytes());
            for lora in &self.m.loras {
                b.extend_from_slice(&lora.scale.to_le_bytes());
                b.extend_from_slice(&lora.alpha.to_le_bytes());
                b.extend_from_slice(&(lora.entries.len() as u32).to_le_bytes());
                let mut names: Vec<&String> = lora.entries.keys().collect();
                names.sort();
                for name in names {
                    b.extend_from_slice(&(name.len() as u32).to_le_bytes());
                    b.extend_from_slice(name.as_bytes());
                    let e = &lora.entries[name];
                    b.extend_from_slice(&(e.rank as u32).to_le_bytes());
                    b.extend_from_slice(&(e.in_dim as u32).to_le_bytes());
                    b.extend_from_slice(&(e.out_dim as u32).to_le_bytes());
                    b.extend_from_slice(&(e.n_expert as u32).to_le_bytes());
                    let bytes = e.a.iter().chain(&e.b).flatten().flat_map(|x| x.to_le_bytes());
                    b.extend_from_slice(&crate::gguf::fnv1a64_iter(bytes).to_le_bytes());
                }
            }
            b
        }));

        let mut p = Some(self);
        while let Some(q) = p {
            b.extend_from_slice(&(q.layers.len() as u32).to_le_bytes());
            b.extend_from_slice(&(q.kv_bufs().len() as u32).to_le_bytes());
            for (buf, rows) in q.kv_bufs() {
                b.extend_from_slice(&((buf.len() / rows) as u32).to_le_bytes());
            }
            p = q.next.as_deref();
        }
        b
    }

    fn prompt_cache_fingerprint(&self) -> u64 {
        crate::gguf::fnv1a64(&self.prompt_cache_identity())
    }

    /// Save up to 4 most recent `Parked` states to `self.prompt_cache_path`, skipping a no-op rewrite when nothing
    /// changed since the last save.
    pub fn save_prompt_cache(&mut self) -> anyhow::Result<()> {
        let Some(path) = &self.prompt_cache_path else { return Ok(()) };
        if self.parked.is_empty() { return Ok(()) }
        if !self.prompt_cache_dirty {
            crate::detail!("prompt cache: nothing changed since the last save, skipping rewrite");
            return Ok(());
        }
        let result = self.write_states(path, &self.parked.iter().take(4).collect::<Vec<_>>());
        if result.is_ok() { self.prompt_cache_dirty = false; }
        result

    }

    /// Write `entries` to `path` (a temporary file, fsynced, renamed over the old file, then the parent directory
    /// fsynced), in the format `read_states` reads. Version 3 records the `sys` flag per entry.
    fn write_states(&self, path: &std::path::Path, entries: &[&Parked]) -> anyhow::Result<()> {
        use std::io::Write;
        if let Some(parent) = path.parent() && !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp);
        let f = std::fs::File::create(&tmp)?;
        let mut w = std::io::BufWriter::with_capacity(8 << 20, f);
        w.write_all(b"STRATAPC")?;
        w.write_all(&PROMPT_CACHE_VERSION.to_le_bytes())?;

        w.write_all(&self.prompt_cache_fingerprint().to_le_bytes())?;
        w.write_all(&(entries.len() as u32).to_le_bytes())?;
        for pk in entries {
            w.write_all(&[u8::from(pk.cvec)])?;
            w.write_all(&pk.owner.to_le_bytes())?;
            w.write_all(&(pk.ids.len() as u32).to_le_bytes())?;
            for &id in &pk.ids {
                w.write_all(&id.to_le_bytes())?;
            }
            w.write_all(&(pk.sys as u32).to_le_bytes())?; // system-prompt marker
            w.write_all(&(pk.parts.len() as u32).to_le_bytes())?;
            for part in &pk.parts {
                w.write_all(&part.ple_prev[0].to_le_bytes())?;
                w.write_all(&part.ple_prev[1].to_le_bytes())?;
                w.write_all(&(part.slot.len() as u32).to_le_bytes())?;
                for s in &part.slot {
                    w.write_all(&(s.len() as u64).to_le_bytes())?;
                    w.write_all(s)?;
                }
                w.write_all(&(part.kv.len() as u32).to_le_bytes())?;
                for k in &part.kv {
                    w.write_all(&(k.len() as u64).to_le_bytes())?;
                    w.write_all(k)?;
                }
            }
        }
        w.flush()?;
        w.into_inner()?.sync_all()?;
        std::fs::rename(&tmp, path)?;
        // Windows cannot open a directory with File::open. The file itself was synced above.
        #[cfg(unix)]
        {
            let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(std::path::Path::new("."));
            std::fs::File::open(parent)?.sync_all()?;
        }
        Ok(())
    }

    /// Enable Warm Start persistence at `path` and load any existing compatible states into `self.parked`.
    pub fn load_prompt_cache(&mut self, path: &std::path::Path) -> anyhow::Result<()> {
        ensure!(self.stream.is_none(), "--prompt-cache is not supported with dense layer streaming");
        ensure!(self.rpc.is_empty(), "--prompt-cache does not work with --rpc");
        ensure!(!path.as_os_str().is_empty(), "prompt cache path is empty");
        ensure!(!path.is_dir(), "{}: is a directory", path.display());
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
            && parent.exists()
            && !parent.is_dir()
        {
            bail!("{}: parent path {} is not a directory", path.display(), parent.display());
        }
        if !path.exists() {
            self.prompt_cache_path = Some(path.to_path_buf());
            return Ok(());
        }
        let loaded = self.read_states(path)?;
        self.prompt_cache_path = Some(path.to_path_buf());
        let mut total_toks = 0usize;
        let mut total_bytes = 0usize;
        for pk in loaded.into_iter().rev() {
            total_toks += pk.ids.len();
            total_bytes += pk.bytes();
            self.insert_parked(pk);
        }
        self.prompt_cache_dirty = false;
        if !self.parked.is_empty() {
            crate::say!(
                "warm start: loaded {} cached prefix state(s) ({total_toks} tokens, {:.1} MB) from {}",
                self.parked.len(),
                total_bytes as f64 / 1048576.0,
                path.display()
            );
        }
        Ok(())
    }

    /// The states in a file of `write_states`; refused when `prompt_cache_identity` differs.
    fn read_states(&self, path: &std::path::Path) -> anyhow::Result<Vec<Parked>> {
        self.read_states_from(path).map_err(|e| anyhow::anyhow!("{}: {e}", path.display()))
    }

    fn read_states_from(&self, path: &std::path::Path) -> anyhow::Result<Vec<Parked>> {
        use std::io::Read;
        let f = std::fs::File::open(path)?;
        let file_len = f.metadata()?.len() as usize;
        let mut r = std::io::BufReader::with_capacity(8 << 20, f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        ensure!(&magic == b"STRATAPC", "not a prompt cache file");
        let mut u4 = [0u8; 4];
        let mut u8b = [0u8; 8];
        r.read_exact(&mut u4)?;
        let ver = u32::from_le_bytes(u4);
        ensure!(ver == PROMPT_CACHE_VERSION,
            "prompt cache version {ver} is not compatible (expected {PROMPT_CACHE_VERSION}), use a new cache path");
        r.read_exact(&mut u8b)?;
        let fp = u64::from_le_bytes(u8b);
        let expected_fp = self.prompt_cache_fingerprint();
        ensure!(fp == expected_fp, "prompt cache fingerprint mismatch (model, --lora, --ctx, --kv, --control-vector, device split or drafts on/off changed)");
        r.read_exact(&mut u4)?;
        let n_entries = u32::from_le_bytes(u4) as usize;
        let n_parts_expected = self.parts().count();
        let mut loaded = Vec::new();
        for _ in 0..n_entries {
            let cvec = {
                let mut b = [0u8; 1];
                r.read_exact(&mut b)?;
                ensure!(b[0] <= 1, "corrupt prompt cache cvec flag");
                b[0] != 0
            };
            r.read_exact(&mut u8b)?;
            let owner = u64::from_le_bytes(u8b);
            r.read_exact(&mut u4)?;
            let n_ids = u32::from_le_bytes(u4) as usize;
            if n_ids == 0 || n_ids > self.ctx {
                bail!("cached sequence length {n_ids} is not in 1..={} (--ctx)", self.ctx);
            }
            let mut ids = Vec::with_capacity(n_ids);
            for _ in 0..n_ids {
                r.read_exact(&mut u4)?;
                ids.push(u32::from_le_bytes(u4));
            }
            r.read_exact(&mut u4)?; // system-prompt marker
            let sys = u32::from_le_bytes(u4) != 0;
            r.read_exact(&mut u4)?;
            let n_parts = u32::from_le_bytes(u4) as usize;
            ensure!(n_parts == n_parts_expected, "prompt cache part count {n_parts} != {n_parts_expected}");
            let mut parts = Vec::with_capacity(n_parts);
            for _ in 0..n_parts {
                r.read_exact(&mut u8b)?;
                let p0 = i64::from_le_bytes(u8b);
                r.read_exact(&mut u8b)?;
                let p1 = i64::from_le_bytes(u8b);
                r.read_exact(&mut u4)?;
                let n_slot = u32::from_le_bytes(u4) as usize;
                let mut slot = Vec::with_capacity(n_slot);
                for _ in 0..n_slot {
                    r.read_exact(&mut u8b)?;
                    let len = u64::from_le_bytes(u8b) as usize;
                    ensure!(len <= file_len, "truncated or corrupt");
                    let mut buf = vec![0u8; len];
                    r.read_exact(&mut buf)?;
                    slot.push(buf);
                }
                r.read_exact(&mut u4)?;
                let n_kv = u32::from_le_bytes(u4) as usize;
                let mut kv = Vec::with_capacity(n_kv);
                for _ in 0..n_kv {
                    r.read_exact(&mut u8b)?;
                    let len = u64::from_le_bytes(u8b) as usize;
                    ensure!(len <= file_len, "truncated or corrupt");
                    let mut buf = vec![0u8; len];
                    r.read_exact(&mut buf)?;
                    kv.push(buf);
                }
                parts.push(PartCopy { ple_prev: [p0, p1], slot, kv });
            }
            loaded.push(Parked { ids, owner, parts, sys, cvec });

        }
        Ok(loaded)
    }

    /// The stash that `pk` (a snapshot of the saved state) continues, the history before a kept reply, as a parked
    /// state of its own: its KV rows are `pk`'s first ones. None when the saved state does not continue the stash.
    /// ponytail: a second state with its KV rows again; a stash-only record would be smaller.
    fn stash_parked(&self, pk: &Parked) -> anyhow::Result<Option<Parked>> {
        let Some(s) = self.sys().filter(|c| c.owner == self.saved_owner && c.cvec == self.saved_cvec && c.n() < pk.ids.len() && pk.ids.starts_with(&c.ids))
            else { return Ok(None) };
        let n = s.n();
        ensure!(s.parts.len() == self.parts().count() && pk.parts.len() == s.parts.len(), "stash missing in a part");
        let parts = s.parts.iter().zip(self.parts()).zip(&pk.parts).map(|((c, q), k)| {
            let kv = k.kv.iter().zip(q.kv_bufs()).map(|(d, (b, r))| d[..b.len() / r * n].to_vec()).collect();
            PartCopy { ple_prev: c.ple_prev, slot: c.data.clone(), kv }
        }).collect();
        Ok(Some(Parked { ids: s.ids.clone(), owner: pk.owner, parts, sys: false, cvec: s.cvec }))
    }

    /// Write slot `s`'s saved state (its cached prompt) to `path` (`serve --slot-save-path`); returns its tokens and
    /// the file size.
    pub fn save_slot(&mut self, s: usize, path: &std::path::Path) -> anyhow::Result<(usize, u64)> {
        self.check_reload()?;
        ensure!(self.stream.is_none(), "save_slot is not supported with dense layer streaming");
        ensure!(self.rpc.is_empty(), "saving a slot does not work with --rpc");
        ensure!(s < self.slots().max(1), "no slot {s}");
        self.use_slot(s);
        let pk = self.snapshot_saved(usize::MAX)?.context("the slot holds no cached prompt")?;
        // The stash the saved state continues (the history before a kept reply) goes too, so a restored slot can
        // also answer that history again (a regenerate).
        let stash = self.stash_parked(&pk)?;
        self.write_states(path, &[Some(&pk), stash.as_ref()].into_iter().flatten().collect::<Vec<_>>())?;
        Ok((pk.ids.len(), std::fs::metadata(path)?.len()))
    }

    /// Make the state in `path` (`save_slot`) slot `s`'s saved state, owned by `owner`: the next prompt that
    /// continues it starts from there. Returns its tokens.
    pub fn restore_slot(&mut self, s: usize, path: &std::path::Path, owner: u64) -> anyhow::Result<usize> {
        self.check_reload()?;
        ensure!(self.stream.is_none(), "restore_slot is not supported with dense layer streaming");
        ensure!(self.rpc.is_empty(), "restoring a slot does not work with --rpc");
        ensure!(s < self.slots().max(1), "no slot {s}");
        let mut states = self.read_states(path)?.into_iter();
        let mut pk = states.next().context("no saved state in the file")?;
        self.use_slot(s);
        pk.owner = owner;
        let n = pk.ids.len();
        self.parked.insert(0, pk);
        if let Err(e) = self.unpark(0) { self.reset()?; return Err(e); }
        // The history the saved state continues (`save_slot`) becomes the stash: its KV rows are in place. An
        // older stash is gone with the KV rows it named.
        self.checkpoints.retain(|c| !c.sys);
        if let Some(st) = states.next().filter(|st| st.ids.len() < n && self.saved_ids.starts_with(&st.ids) && st.parts.len() == self.parts().count()) {
            self.set_sys(Checkpoint { ids: st.ids.clone(), owner, sys: true, cvec: st.cvec, parts: st.parts.iter()
                .map(|c| CheckpointPart { data: c.slot.clone(), pos: st.ids.len(), ple_prev: c.ple_prev }).collect() });
        }
        Ok(n)
    }

    /// Forget slot `s`'s cached prompt; returns its tokens.
    pub fn erase_slot(&mut self, s: usize) -> anyhow::Result<usize> {
        self.check_reload()?;
        ensure!(s < self.slots().max(1), "no slot {s}");
        self.use_slot(s);
        let n = self.saved_ids.len();
        self.reset()?;
        Ok(n)
    }

    /// Make parked state `i` the saved state and return to it; the saved state is parked in its place.
    fn unpark(&mut self, i: usize) -> anyhow::Result<()> {
        let p = self.parked.remove(i);
        // The parked state's K/V rows replace the slot's: the checkpoints' rows are gone with the states they name.
        self.checkpoints.clear();
        self.park_conversation()?;
        self.kv_need(self.cur, p.ids.len())?;
        // A slot that never saved has no buffers to take the state yet.
        if self.saved.is_empty() { self.save_state()?; }
        // A state read from a file must fit the buffers it goes to.
        ensure!(self.parts_fit(&p.parts, p.ids.len()), "saved state does not fit this model's buffers");
        let mut q = Some(&mut *self);
        for c in p.parts {
            let Some(m) = q else { break };
            for (b, d) in m.slot().iter().zip(&c.slot) { m.gpu.put(d, b, 0)?; }
            for ((b, _), d) in m.kv_bufs().iter().zip(&c.kv) { m.gpu.put(d, b, 0)?; }
            (m.saved_pos, m.saved_ple_prev, m.saved_ids, m.saved_owner, m.saved_cvec) = (p.ids.len(), c.ple_prev, p.ids.clone(), p.owner, p.cvec);
            q = m.next.as_deref_mut();
        }
        self.reply_kept = false;
        self.restore_state()
    }

    /// Return to the state of the last `stash`, which also becomes the saved state.
    pub fn unstash(&mut self) -> anyhow::Result<()> {
        self.check_stream_ready()?;
        if self.stream.is_some() { ensure!(self.checkpoints.iter().any(|c| c.sys), "unstash without stash"); }
        self.stream_operation(|model| {
            model.unstash_inner()?;
            if let Some(stream) = &mut model.stream { stream.saved_valid = true; }
            Ok(())
        })
    }

    pub(super) fn unstash_inner(&mut self) -> anyhow::Result<()> {
        let i = self.checkpoints.iter().position(|c| c.sys).ok_or_else(|| anyhow::anyhow!("unstash without stash"))?;
        self.restore_checkpoint(i)
    }

    /// Return to the state of `checkpoints[i]`, which also becomes the saved state (`unstash`): the entry is copied,
    /// not taken. Its K/V rows are in place; the caller has made sure of that.
    fn restore_checkpoint(&mut self, i: usize) -> anyhow::Result<()> {
        // The list is lent out for the copy, so the entry stays, as does the list when the copy fails.
        let checkpoints = std::mem::take(&mut self.checkpoints);
        let r = self.put_checkpoint(&checkpoints[i]);
        self.checkpoints = checkpoints;
        r?;
        self.reply_kept = false;
        self.restore_state_inner()
    }

    /// Copy checkpoint `c` into every part's saved state (`slot`), with its position and PLE tokens; `restore_state`
    /// takes it from there.
    fn put_checkpoint(&mut self, c: &Checkpoint) -> anyhow::Result<()> {
        let mut p = Some(&mut *self);
        for part in &c.parts {
            let Some(q) = p else { break };
            for (b, d) in q.slot().iter().zip(&part.data) { q.gpu.put(d, b, 0)?; }
            (q.saved_pos, q.saved_ple_prev, q.saved_ids, q.saved_owner, q.saved_cvec) = (part.pos, part.ple_prev, c.ids.clone(), c.owner, c.cvec);
            p = q.next.as_deref_mut();
        }
        Ok(())
    }

    /// Whether the model has recurrent layers, on this part or not: every part, and an `rpc-worker`, then takes
    /// the same rollback path.
    fn has_delta(&self) -> bool {
        self.m.cfg.layers.contains(&LayerKind::Delta)
    }

    /// Keep only the first `keep` tokens of the last `verify`, which started at position `start` (1 <= keep <= `k`):
    /// recurrent states come from the snapshots it wrote, KV entries past them are dropped by rewinding `pos`.
    pub fn rollback(&mut self, start: usize, keep: usize) -> anyhow::Result<()> {
        self.check_reload()?;
        ensure!(self.stream.is_none(), "speculative rollback is not supported with dense layer streaming");
        // The PLE n-gram context goes back to the kept tokens. Its ring and the QSA ring are indexed by position
        // with more rows than a verify writes, so the rows a later token reads are still the kept ones.
        if self.ple_ring.is_some() {
            self.ple_prev = self.ple_undo.0;
            // Only the two token IDs are state. Re-reading the table here can fault 16 pages per kept token.
            for &t in self.ple_undo.1.iter().take(keep) {
                self.ple_prev = [i64::from(t), self.ple_prev[0]];
            }
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pend_ctx = keep;
        }
        if !self.has_delta() {
            ensure!((1..=self.tmax()).contains(&keep) && start + keep <= self.pos, "rollback: keep {keep} of verify at {start}");
            self.pos = start + keep;
            self.rpc_rollback(start, keep)?;
            if let Some(n) = self.next.as_mut() { n.rollback(start, keep)?; }
            return Ok(());
        }
        let nsnap = self.nsnap;
        if !(1..=nsnap).contains(&keep) || start + keep > self.pos { bail!("rollback: keep {keep} of verify at {start}"); }
        if self.layers.iter().any(|l| matches!(l.mixer, Mixer::Delta { .. })) {
            let g = &self.gpu;
            let stride = g.delta_snap_stride().max(1);
            let c = &self.m.cfg;
            let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
            let (dv, channels) = (c.ssm_dv(), c.ssm_d_inner + 2 * nk * dk);
            let scale = 1.0 / (dk as f32).sqrt();
            let cp_tok = ((keep - 1) / stride) * stride;
            let cp_slot = cp_tok / stride;
            let rem = (keep - 1) - cp_tok;
            let mut do_rollback = || -> anyhow::Result<()> {
                g.batch(&mut || {
                    for l in &self.layers {
                        if let Mixer::Delta { conv, s, snap: Some((sc, ss, ..)), .. } = &l.mixer {
                            let (conv, s) = (&conv[self.cur], &s[self.cur]);
                            // Conv snapshots are kept for every verify position; DeltaNet state snapshots are strided every `stride`.
                            let (nc, ns) = (conv.len(), s.len());
                            g.dtod(sc, (keep - 1) * nc, conv, 0, nc)?;
                            g.dtod(ss, cp_slot * ns, s, 0, ns)?;
                        }
                    }
                    Ok(())
                })?;
                if rem > 0 {
                    let t0 = cp_tok + 1;
                    g.batch(&mut || {
                        for l in &self.layers {
                            if let Mixer::Delta { s, dt_bias, a, snap: Some((_, _, y_s, b_s, g_s)), .. } = &l.mixer {
                                g.deltanet(
                                    y_s.addr() + 4 * (t0 * channels) as u64, s[self.cur].addr(),
                                    b_s.addr() + 4 * (t0 * nv) as u64, g_s.addr() + 4 * (t0 * nv) as u64,
                                    dt_bias.ptr, a.ptr, 0,
                                    nk, nv, c.k_interleave, dk, dv, scale, rem, channels, 0, 0,
                                )?;
                            }
                        }
                        Ok(())
                    })?;
                }
                Ok(())
            };
            if self.graph_allowed() {
                let key = 0x2FC0_0000_0000_0000u64 | self.graph_tag | (keep as u64) | ((self.cur as u64) << 16) | ((self.first as u64) << 24);
                g.graph(key, &mut do_rollback)?;
            } else {
                do_rollback()?;
            }
        }
        self.pos = start + keep;
        self.rpc_rollback(start, keep)?;
        if let Some(n) = self.next.as_mut() { n.rollback(start, keep)?; }
        Ok(())
    }

    fn rpc_rollback(&mut self, start: usize, keep: usize) -> anyhow::Result<()> {
        for r in &mut self.rpc { r.send(rpc::ROLLBACK, &rpc::Body::new().u64(start as u64).u64(keep as u64).0)?; }
        Ok(())
    }

    /// Keep the first `keep` tokens (`1 <= keep < toks.len()`) of a `verify` that started at `start`.
    /// Pure-attention models only rewind `pos`; DeltaNet models restore up to `SNAP_MAX` snapshots and replay any remainder.
    pub fn rollback_tokens(&mut self, start: usize, keep: usize, toks: &[u32]) -> anyhow::Result<()> {
        self.check_reload()?;
        ensure!(self.stream.is_none(), "speculative rollback is not supported with dense layer streaming");
        if let Some(df) = self.dflash.as_mut() {
            df.pend_ctx = keep;
        }
        if !self.has_delta() {
            return self.rollback(start, keep);
        }
        let nsnap = self.nsnap;
        if keep <= nsnap {
            return self.rollback(start, keep);
        }
        self.rollback(start, nsnap)?;
        let rem = &toks[nsnap..keep];
        self.verify_run(rem)?;
        let t = self.tail();
        let _ = t.finish(rem.len(), gq_min(self.pos, rem.len()), None)?;
        t.gpu.sync()?;
        self.after_forward(rem.len())
    }

    /// Return to the state of the last `save_state`.
    pub fn restore_state(&mut self) -> anyhow::Result<()> {
        self.check_stream_ready()?;
        ensure!(
            !self.stream.as_ref().is_some_and(|stream| !stream.saved_valid),
            "no valid dense stream checkpoint; save state after a successful forward"
        );
        self.stream_operation(Self::restore_state_inner)
    }

    pub(super) fn restore_state_inner(&mut self) -> anyhow::Result<()> {
        let g = &self.gpu;
        let mut it = self.saved.iter();
        for l in &self.layers {
            if let Mixer::Delta { conv, s, .. } = &l.mixer {
                let (conv, s) = (&conv[self.cur], &s[self.cur]);
                let (bc, bs) = it.next().ok_or_else(|| anyhow::anyhow!("restore_state without save_state"))?;
                g.dtod(bc, 0, conv, 0, conv.len())?;
                g.dtod(bs, 0, s, 0, s.len())?;
            }
        }
        self.pos = self.saved_pos;
        if let Some(pr) = &self.ple_ring { let (r, sr) = &pr[self.cur]; g.dtod(sr, 0, r, 0, r.len())?; }
        if let Some(q) = &self.qsa { let (r, sr) = (&q.ring[self.cur], &q.saved[self.cur]); g.dtod(sr, 0, r, 0, r.len())?; }
        self.ple_prev = self.saved_ple_prev;
        // The draft head's entries before the saved position are still the ones its prompt fill wrote (see `mtp_synced`).
        if let Some(h) = self.mtp.as_mut() {
            let dst = h.eagle.as_ref().map_or(&self.x, |e| &e.cur_g);
            g.dtod(&h.saved_x, 0, dst, 0, h.saved_x.len())?;
            h.pos = self.pos.saturating_sub(1);
            h.pend.clear();
            h.adapt_window = 0x0FFF;
            h.adapt_skip = 0;
        }
        if let Some(df) = self.dflash.as_mut() {
            df.pos = self.pos;
            df.pend_ctx = 0;
        }
        for r in &mut self.rpc { r.send(rpc::RESTORE_STATE, &[])?; }
        if let Some(n) = self.next.as_mut() { n.restore_state()?; }
        Ok(())
    }

    /// Whether the draft head holds an entry for each token after the first (it is one entry behind the main model):
    /// prefill then extends it with the prompt, so its drafts see the whole context.
    fn mtp_synced(&self) -> bool { let t = self.tail(); t.mtp.as_ref().is_some_and(|h| h.pend.is_empty() && h.pos + 1 == t.pos.max(1)) }

    /// Whether the QSA rows of a forward of `nt` tokens select with the backend's multi-block kernels: from
    /// `Backend::qsa_par_min` positions on, counted as the positions the rows reach or the K/V window they select in,
    /// and only once the last row has more than `top` blocks (a dense row would pay the extra launches for nothing).
    /// It changes the launches of the forward, so `run` keys its graph by it. The draft head's layer and `step_rows`
    /// do not ask.
    fn qsa_par(&self, nt: usize) -> bool {
        let kw = self.kv_window().0;
        let n = if kw > 0 { kw } else { self.pos + nt };
        self.qsa.as_ref().is_some_and(|b| n >= self.gpu.qsa_par_min().max(4 * (b.top + 1)))
    }

    // Explicit handoff submits a route and waits on the host during the forward.
    fn forward_graph_allowed(&self) -> bool {
        self.graph_allowed() && !(self.worker.is_some() && !self.expert_fast_path() && self.gpu.moe_explicit_handoff())
    }

    /// Run the forward of `nt` tokens as a recorded graph (graph key `nt` and the attention regime), recorded on first use.
    #[cfg(test)]
    pub(crate) fn run_test_graph(&self) -> anyhow::Result<()> { self.run(1) }

    fn run(&self, nt: usize) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        let gq = gq_min(self.pos, nt);
        // The paged pool's per-layer coordination (the selection read-back + the stream-ins) runs inside the forward
        // and needs host copies, which a recorded graph cannot carry: a paged model's forward records directly.
        if self.forward_graph_allowed() && self.kvrt.is_none() {
            // The RoPE path (fused, offset positions, M-RoPE) is part of the recorded ops.
            let rope = if self.mrope { 2 } else { (self.rope_offset != 0) as u64 } | (self.windowed(self.cur) as u64) << 2;
            self.gpu.graph(self.graph_tag | nt as u64 | (gq as u32 as u64) << 8 | (self.cur as u64) << 40 | rope << 48 | (self.qsa_par(nt) as u64) << 52, &mut || self.forward(nt, gq, None))
        } else { self.forward(nt, gq, None) }
    }

    /// Enqueue (or record into a graph) the forward of `nt` tokens; per-token values come from `step_buf`. `from`:
    /// resume at that layer's MoE combine (see `finish`).
    fn forward(&self, nt: usize, gq: i32, from: Option<usize>) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        // A resume keeps the marks of layers that already ran; a fresh forward starts clean.
        if from.is_none() { self.lora_applied.borrow_mut().clear(); }
        let c = &self.m.cfg;
        let (g, eps, ne, step) = (&self.gpu, c.eps, c.n_embd, self.step_buf.addr());
        let p = |n: &str| self.bufs[n].addr();
        let x = self.x.addr();
        let vg = self.verify_gemm(nt);
        let mut res = 0;
        // Nothing reads the stacks between layers but the next layer (no EAGLE features, no DFlash taps, no resume).
        let no_cvec = {
            #[cfg(feature = "cvec")] { self.cvec.is_none() }
            #[cfg(not(feature = "cvec"))] { true }
        };
        self.hc_defer.set(no_cvec && c.hc_n > 0 && from.is_none() && self.dflash.is_none() && self.mtp.as_ref().is_none_or(|h| h.eagle.is_none()));
        let flush = || -> anyhow::Result<()> {
            self.hc_defer.set(false);
            let pend = self.hc_pend.take();
            if pend != 0 { g.hc_write(x, pend, p("inj"), ne, c.hc_n, nt, true)?; }
            Ok(())
        };
        let start_layer = from.unwrap_or(self.first);
        self.prefetch_first_stream_layer(start_layer)?;
        for (i, l) in self.layers.iter().enumerate().skip(from.map_or(0, |il| il - self.first)) {
            let il = self.first + i;
            if from != Some(il) {
                if let Some(eg) = self.mtp.as_ref().and_then(|h| h.eagle.as_ref()) {
                    if let Some(idx) = eg.cfg.extract_layers.iter().position(|&el| el == il) {
                        if res != 0 { g.add(x, res, nt * ne)?; res = 0; }
                        g.batch(&mut || {
                            for r in 0..nt {
                                g.dtod(&self.x, 4 * r * ne, &eg.feat, 4 * (r * 3 + idx) * ne, 4 * ne)?;
                            }
                            Ok(())
                        })?;
                    }
                }
            }
            self.begin_stream_layer(il)?;
            res = self.layer(il, l, &self.x, 0, step, self.worker.as_ref(), nt, res, gq, from == Some(il), false, None)?;
            #[cfg(feature = "cvec")]
            if let Some(cv) = &self.cvec && cv.covers(il) {
                if res != 0 { g.add(x, res, nt * ne)?; res = 0; }
                let (on_addr, on_stride) = cv.active_on(!self.rows.is_empty());
                let (target, hc_streams) = match &l.mhc {
                    Some((mk, _, _)) if mk & 2 == 0 => (p("mr"), c.mhc_streams),
                    Some(_) => (x, 1),
                    None => (x, c.hc_n.max(1)),
                };
                g.cvec_apply(target, cv.dir.addr(), cv.s.addr(), on_addr, cv.mode, il as i32, ne, hc_streams, nt, on_stride)?;
            }
            self.finish_stream_layer(il)?;
            #[cfg(test)]
            self.inject_stream_fault(StreamFault::BetweenLayers(il))?;
            #[cfg(test)]
            if self.fail_after_layer.get() == Some(il) { self.fail_after_layer.set(None); bail!("injected failure after layer {il}"); }
            if let Some(df) = &self.dflash {
                if let Some(idx) = df.cfg.target_layer_ids.iter().position(|&tl| tl == il) {
                    if res != 0 { g.add(x, res, nt * ne)?; res = 0; }
                    g.dflash_capture(&self.x, &df.feat, &df.dfg, &df.dfm, ne, c.hc_n, nt, idx, df.cfg.target_layer_ids.len())?;
                }
            }
        }
        flush()?;
        // A part without the head (one before another part, or an `rpc-worker`'s) leaves its rows in `x`.
        if self.output.is_none() { return if res != 0 { g.add(x, res, nt * ne) } else { Ok(()) }; }
        let out_w = self.output.as_ref().unwrap();
        // A dense rotated file's head reads the rotated h ("hr", quantized into "hq").
        let dense = self.hada.as_ref().zip(c.hadamard.as_ref()).filter(|(_, r)| r.dense);
        let out_use_xq = g.gemv_input(out_w.ty) == crate::backend::GemvInput::Q8_32;
        let out_gemm = vg && self.output_hc.is_none() && out_w.cols % 64 == 0 && dense.is_none();
        match (&self.output_norm, &self.output_hc) {
            (Some(on), _) => {
                let hq = if out_gemm || dense.is_some() || !out_use_xq { 0 } else { p("hq") };
                g.rms_norm_q(x, ne, on.ptr, p("h"), ne, ne, nt, eps, hq, res)?;
                if let Some((s, r)) = dense {
                    g.hadamard(p("h"), 0, s[0].addr(), 0, p("hr"), ne, r.block, nt)?;
                    g.quant_xq(p("hr"), ne, ne, nt, p("hq"))?;
                }
            }
            (None, Some(hr)) => self.hc_read(hr, x, nt, &self.hc_at(), None)?,
            _ => unreachable!(),
        }
        if let Some(eg) = self.mtp.as_ref().and_then(|h| h.eagle.as_ref()) {
            self.mv(&eg.fc, eg.feat.addr(), 3 * ne, eg.cur_g.addr(), ne, nt)?;
        }
        if let Some(df) = &self.dflash {
            let n_ids = df.cfg.target_layer_ids.len();
            if vg && df.fc.cols % 64 == 0 {
                g.gemm_dense(&df.fc, nt, df.feat.addr(), n_ids * ne, df.x.addr(), ne, 0)?;
            } else {
                self.mv(&df.fc, df.feat.addr(), n_ids * ne, df.x.addr(), ne, nt)?;
            }
            g.rms_norm(df.x.addr(), ne, df.hidden_norm.ptr, df.th.addr(), ne, ne, nt, df.cfg.eps)?;
        }
        let h_in = p(if dense.is_some() { "hr" } else { "h" });
        if out_gemm {
            g.gemm_dense(out_w, nt, p("h"), ne, self.logits.addr(), c.n_vocab, 0)?;
        } else {
            g.gemvq(out_w, h_in, ne, if out_use_xq { p("hq") } else { 0 }, self.logits.addr(), c.n_vocab, nt)?;
        }
        self.add_output_lora(h_in, nt, self.logits.addr())
    }

    /// Add runtime `output.weight` LoRA deltas (`mult * B (A h)`) onto `logits` (`nt` rows of `n_vocab`).
    fn add_output_lora(&self, h: u64, nt: usize, logits: u64) -> anyhow::Result<()> {
        if self.output_lora.is_empty() || nt == 0 {
            return Ok(());
        }
        let c = &self.m.cfg;
        let z = self.output_lora_zero.as_ref().unwrap().addr();
        let tmp = self.output_lora_tmp.as_ref().unwrap().addr();
        for d in &self.output_lora {
            self.gpu.lora_rows(d.a.addr(), d.b.addr(), d.rank, c.n_embd, c.n_vocab, 1, h, 0, nt, z, z, 0, d.mult, tmp, 1, logits)?;
        }
        Ok(())
    }

    /// Add runtime `output.weight` LoRA deltas onto shortlisted `logits` (`nt` rows of `n_out` indexed by `row_ids`).
    fn add_output_lora_subset(&self, h: u64, nt: usize, row_ids: u64, n_out: usize, logits: u64) -> anyhow::Result<()> {
        if self.output_lora.is_empty() || nt == 0 || n_out == 0 {
            return Ok(());
        }
        let c = &self.m.cfg;
        let z = self.output_lora_zero.as_ref().unwrap().addr();
        let tmp = self.output_lora_tmp.as_ref().unwrap().addr();
        for d in &self.output_lora {
            self.gpu.lora_rows_subset(d.a.addr(), d.b.addr(), d.rank, c.n_embd, c.n_vocab, 1, h, 0, nt, z, z, 0, d.mult, tmp, 1, row_ids, n_out, logits)?;
        }
        Ok(())
    }
    fn hc_at(&self) -> HcAt {
        let p = |n: &str| self.bufs.get(n).map_or(0, |b| b.addr());
        let hq = if self.gpu.gemv_input(GgmlType::Q4K) == crate::backend::GemvInput::Q8_32
            || self.gpu.gemv_input(GgmlType::Q8_0) == crate::backend::GemvInput::Q8_32
        {
            p("hq")
        } else {
            0
        };
        HcAt { xn: p("xn"), xnq: p("xnq"), lo: p("lo"), hg: p("hg"), inj: p("inj"), h: p("h"), hq, emb: p("emb"), pk: p("pk"), pq: p("pq"), pg: p("pg"), pn: p("pn"), pv: p("pv"), gemm: false }
    }

    /// y[t] = W x[t] for t < nt: GEMV, or a dense GEMM for `a.gemm`.
    fn hmv(&self, a: &HcAt, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> anyhow::Result<()> {
        if a.gemm { self.gpu.gemm_dense(w, nt, x, xs, y, ys, 0) } else { self.mv(w, x, xs, y, ys, nt) }
    }

    /// Hyper-connection read of the stacks at `r` (see `Model::hc_read`): the mixed vector into `a.h` (and `a.hq`),
    /// the injection weights into `a.inj`.
    /// `pre`: an `hc_write` of (`out`, `clear`) into the stacks to run first, fused with the norm.
    fn hc_read(&self, hr: &HcRead, r: u64, nt: usize, a: &HcAt, pre: Option<(u64, bool)>) -> anyhow::Result<()> {
        let (c, g) = (&self.m.cfg, &self.gpu);
        let (ne, hc, d) = (c.n_embd, c.hc_n, c.hc_n * c.n_embd);
        // The norm also quantizes its output for the down + inject GEMV, where the backend does both in one launch.
        let xq = if !a.gemm && hr.inject.is_some() && g.hc_norm_xq(ne) { a.xnq } else { 0 };
        // Prefill GEMMs on HIP: the norm also leaves xn quantized for the int8 GEMMs (`down`, then `inj` with SAME_X).
        let hip_gemm = a.gemm && g.name() == "hip";
        let mut xq_done = false;
        match pre {
            Some((out, clear)) => {
                let cnt = self.hc_cnt.as_ref().filter(|_| nt <= HC_CNT).map_or(0, |b| b.addr());
                if hip_gemm && cnt == 0 {
                    g.hc_write(r, out, a.inj, ne, hc, nt, clear)?;
                    xq_done = g.rms_norm_streams_q8(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps)?;
                    if !xq_done { g.rms_norm_streams(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps, 0)?; }
                } else {
                    g.hc_write_norm(r, out, a.inj, hr.norm.ptr, a.xn, ne, hc, nt, clear, c.eps, cnt, xq)?
                }
            }
            None => {
                if hip_gemm { xq_done = g.rms_norm_streams_q8(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps)?; }
                if !xq_done { g.rms_norm_streams(r, hr.norm.ptr, a.xn, ne, hc, nt, c.eps, xq)?; }
            }
        }
        let mut silu_done = false;
        match &hr.inject {
            Some(inj) if a.gemm => {
                g.gemm_dense(&hr.down, nt, a.xn, d, a.lo, c.hc_rank, if xq_done { crate::backend::SAME_X } else { 0 })?;
                // The injection reads the same normalized rows as down. Reuse the packed input.
                g.gemm_dense(inj, nt, a.xn, d, a.inj, hc, if matches!(g.name(), "hip" | "vulkan" | "cuda") { crate::backend::SAME_X } else { 0 })?;
            }
            Some(inj) if g.gemvq2_silu(&hr.down, inj, a.xn, xq, a.lo, a.inj, 1.0 / hc as f32, nt)? => silu_done = true,
            Some(inj) => {
                // Pre-quantize wide multi-token `xn` once into unused `a.hg` (4*nt*d bytes >= 9/8*nt*d bytes)
                // so gemvn runs with 0 dynamic smem instead of re-quantizing across every block.
                let xq = if xq == 0 && nt >= 2 && d >= 4096 && d % 32 == 0
                    && g.gemv_input(hr.down.ty) == crate::backend::GemvInput::Q8_32
                {
                    g.quant_xq(a.xn, d, d, nt, a.hg)?;
                    a.hg
                } else { xq };
                g.gemvq2(&hr.down, inj, a.xn, d, xq, a.lo, a.inj, nt)?;
            }
            None => self.hmv(a, &hr.down, a.xn, d, a.lo, c.hc_rank, nt)?,
        }
        if !silu_done { g.hc_silu(a.lo, 1.0 / hc as f32, nt * c.hc_rank)?; }
        if a.gemm || !g.hc_up_mix_q(&hr.up, a.lo, a.xn, a.h, ne, hc, nt, a.hq)? {
            // Pre-quantize multi-token `a.lo` once into unused `a.hq` (written on the next line by hc_mix_q)
            // so gemvn skips redundant per-block quantizations and barriers on `hr.up`.
            if !a.gemm && nt >= 2 && a.hq != 0 && c.hc_rank <= ne && c.hc_rank % 32 == 0
                && g.gemv_input(hr.up.ty) == crate::backend::GemvInput::Q8_32
            {
                g.quant_xq(a.lo, c.hc_rank, c.hc_rank, nt, a.hq)?;
                g.gemvq(&hr.up, a.lo, c.hc_rank, a.hq, a.hg, d, nt)?;
            } else {
                self.hmv(a, &hr.up, a.lo, c.hc_rank, a.hg, d, nt)?;
            }
            g.hc_mix_q(a.xn, a.hg, a.h, ne, hc, nt, a.hq)?;
        }
        Ok(())
    }

    /// The PLE block (see `Model::ple`) on the stacks at `x`, PLE input in `a.emb`.
    /// `tile`: rows a PLE slice (`STRATA_PLE_TILE`, 0: the whole chunk, the untiled layout).
    fn ple(&self, pl: &Ple, x: u64, step: u64, nt: usize, a: &HcAt, tile: usize) -> anyhow::Result<()> {
        let c = &self.m.cfg;
        let g = self.gpu.as_ref();
        let ring = self.ple_ring.as_ref().unwrap();
        if self.rows.is_empty() {
            return ple_block(g, c, pl, x, a.emb, ring[self.cur].0.addr(), step, &self.ple_step, if tile > 0 { self.kv_row(self.pos) as i32 } else { 0 }, nt, tile, a);
        }
        ple_prep(g, c, pl, x, a.emb, nt, a)?;
        let d = c.hc_n * c.n_embd;
        // `step_rows`: each row convolves over its own slot's ring.
        for (r, &(sl, _)) in self.rows.iter().enumerate() {
            let o = (4 * r * d) as u64;
            g.ple_conv(x + o, a.pg + o, a.pn + o, pl.conv.ptr, ring[sl].0.addr(), step + 8 * r as u64, d, 1)?;
        }
        Ok(())
    }

    /// y[t] = W x[t] for t < nt (strides in floats).
    fn mv(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, nt: usize) -> anyhow::Result<()> {
        if nt == 1 { self.gpu.gemv(w, x, y) } else { self.gpu.gemvn(w, x, xs, y, ys, nt) }
    }

    /// Last hidden state (before output_norm; the stack with hyper-connections) of the last `step`.
    pub fn hidden(&self) -> anyhow::Result<Vec<f32>> { self.check_reload()?; let t = self.tail(); t.gpu.get::<f32>(&t.x, 0, self.row_width()) }

    /// MTP draft: logits for the token after `token`, from hidden state `row` of the last `step` or `verify` (the
    /// position that predicted `token`). Mirrors `Model::mtp_step`; the draft head keeps its own position and KV cache.
    pub fn mtp_draft(&mut self, token: u32, row: usize) -> anyhow::Result<Vec<f32>> {
        self.check_reload()?;
        self.mtp_run_inner(&[token], self.row_ptr(row), true, false)?;
        let t = self.tail();
        Ok(t.gpu.get::<f32>(&t.logits, 0, self.m.cfg.n_vocab)?)
    }

    pub(super) fn dflash_commit_ctx(&mut self) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        if self.next.is_some() {
            return self.tail_mut().dflash_commit_ctx();
        }
        let Some(df) = self.dflash.as_ref() else { return Ok(()) };
        if df.pend_ctx == 0 { return Ok(()); }
        let nt = df.pend_ctx;
        let start_pos = df.pos;
        anyhow::ensure!(start_pos + nt <= self.ctx, "dflash KV full ({} + {nt} > {})", start_pos, self.ctx);
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(start_pos + t) as i32, 0]).collect();
        self.gpu.put(&steps, &df.ctx_step, 0)?;
        let key = 0xDFC0_0000_0000_0000u64 | nt as u64 | ((self.cur as u64) << 16);
        if self.graph_allowed() {
            self.gpu.graph(key, &mut || self.dflash_commit_forward(nt))?;
        } else {
            self.dflash_commit_forward(nt)?;
        }
        let df = self.dflash.as_mut().unwrap();
        df.pos += nt;
        df.pend_ctx = 0;
        Ok(())
    }

    fn dflash_commit_forward(&self, nt: usize) -> anyhow::Result<()> {
        let df = self.dflash.as_ref().unwrap();
        let dc = &df.cfg;
        let g = &self.gpu;
        let (ne, nkv, hd, eps) = (dc.n_embd, dc.n_head_kv, dc.head_dim, dc.eps);
        let kv = nkv * hd;
        let use_gemm = std::env::var_os("STRATA_DFLASH_GEMM").is_some_and(|v| v != "0") && nt >= 8 && df.layers[0].k.cols % 64 == 0;
        let hq = self.bufs["hq"].addr();
        if !use_gemm {
            g.quant_xq(df.th.addr(), ne, ne, nt, hq)?;
        }
        let off = |li: usize| (4 * li * nt * kv) as u64;
        if use_gemm {
            for (li, dl) in df.layers.iter().enumerate() {
                let first_act = if li == 0 { 0 } else { crate::backend::SAME_X };
                let o = off(li);
                g.gemm_dense(&dl.k, nt, df.th.addr(), ne, df.k_ctx.addr() + o, kv, first_act)?;
                g.gemm_dense(&dl.v, nt, df.th.addr(), ne, df.v_ctx.addr() + o, kv, crate::backend::SAME_X)?;
                g.rms_norm_rope_kv(
                    df.k_ctx.addr() + o, hd, dl.kn.ptr, df.k.addr() + o,
                    hd, nt * nkv, eps, nkv, dc.n_rot, df.ctx_step.addr(), dc.rope_base,
                    df.v_ctx.addr() + o, dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
                )?;
            }
        } else {
            g.batch(&mut || {
                for (li, dl) in df.layers.iter().enumerate() {
                    let o = off(li);
                    g.gemvq2(&dl.k, &dl.v, df.th.addr(), ne, hq, df.k_ctx.addr() + o, df.v_ctx.addr() + o, nt)?;
                }
                Ok(())
            })?;
            g.batch(&mut || {
                for (li, dl) in df.layers.iter().enumerate() {
                    let o = off(li);
                    g.rms_norm_rope_kv(
                        df.k_ctx.addr() + o, hd, dl.kn.ptr, df.k.addr() + o,
                        hd, nt * nkv, eps, nkv, dc.n_rot, df.ctx_step.addr(), dc.rope_base,
                        df.v_ctx.addr() + o, dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
                    )?;
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    fn dflash_block_forward(&self, b_len: usize, gq_swa: i32, gq_full: i32, greedy: bool) -> anyhow::Result<()> {
        let df = self.dflash.as_ref().unwrap();
        let dc = &df.cfg;
        let c = &self.m.cfg;
        let g = &self.gpu;
        let (ne, nh, nkv, hd, eps) = (dc.n_embd, dc.n_head, dc.n_head_kv, dc.head_dim, dc.eps);
        let kv = nkv * hd;
        let scale = 1.0 / (hd as f32).sqrt();
        let use_gemm = std::env::var_os("STRATA_DFLASH_GEMM").is_some_and(|v| v != "0") && b_len >= 8 && df.layers[0].q.cols % 64 == 0;
        let hq = self.bufs["hq"].addr();
        let swa_step = df.step_swa.addr();
        let full_step = df.step_full.addr();
        let mut res = 0u64;

        let conv_prepare = |conv: Option<&DFlashConv>, in_buf: u64, is_gemm: bool, quantize: bool| -> anyhow::Result<u64> {
            let Some(cv) = conv else { return Ok(in_buf); };
            if is_gemm && cv.proj.cols % 64 == 0 {
                g.gemm_dense(&cv.proj, b_len, in_buf, ne, df.conv_dyn.addr(), cv.proj.rows, 0)?;
            } else {
                if is_gemm { g.quant_xq(in_buf, ne, ne, b_len, hq)?; }
                g.gemvq(&cv.proj, in_buf, ne, hq, df.conv_dyn.addr(), cv.proj.rows, b_len)?;
            }
            g.dflash2_conv(in_buf, df.conv_dyn.addr(), cv.base.ptr, df.h2.addr(), ne, dc.conv_group_size, dc.conv_kernel_size, b_len, 0)?;
            if quantize { g.quant_xq(df.h2.addr(), ne, ne, b_len, hq)?; }
            Ok(df.h2.addr())
        };
        let conv_finish = |conv: Option<&DFlashConv>, in_buf: u64| -> anyhow::Result<u64> {
            let Some(cv) = conv else { return Ok(in_buf); };
            g.dflash2_conv(in_buf, df.conv_dyn.addr(), cv.base.ptr, df.h2.addr(), ne, dc.conv_group_size, dc.conv_kernel_size, b_len, 1)?;
            Ok(df.h2.addr())
        };

        for dl in &df.layers {
            if use_gemm {
                g.rms_norm_q(df.x.addr(), ne, dl.attn_norm.ptr, df.h.addr(), ne, ne, b_len, eps, 0, res)?;
                res = 0;
                let q_in = conv_prepare(dl.attn_conv.as_ref(), df.h.addr(), true, false)?;
                g.gemm_dense(&dl.q, b_len, q_in, ne, df.q.addr(), nh * hd, 0)?;
                g.batch(&mut || {
                    g.gemm_dense(&dl.k, b_len, q_in, ne, df.k_ctx.addr(), kv, crate::backend::SAME_X)?;
                    g.gemm_dense(&dl.v, b_len, q_in, ne, df.v_ctx.addr(), kv, crate::backend::SAME_X)
                })?;
            } else {
                g.rms_norm_q(df.x.addr(), ne, dl.attn_norm.ptr, df.h.addr(), ne, ne, b_len, eps, hq, res)?;
                res = 0;
                let q_in = conv_prepare(dl.attn_conv.as_ref(), df.h.addr(), false, true)?;
                g.batch(&mut || {
                    g.gemvq(&dl.q, q_in, ne, hq, df.q.addr(), nh * hd, b_len)?;
                    g.gemvq2(&dl.k, &dl.v, q_in, ne, hq, df.k_ctx.addr(), df.v_ctx.addr(), b_len)
                })?;
            }

            g.rms_norm_rope_qk(
                df.q.addr(), hd, dl.qn.ptr, df.q.addr(), b_len * nh, nh,
                df.k_ctx.addr(), dl.kn.ptr, df.k.addr(), b_len * nkv, nkv,
                hd, eps, dc.n_rot, swa_step, dc.rope_base,
                df.v_ctx.addr(), dl.kc[self.cur].addr(), dl.vc[self.cur].addr(),
            )?;

            let (attn_step, attn_gq, win) = if dl.is_swa && dc.conv_kernel_size == 0 {
                (swa_step, gq_swa, dc.sliding_window)
            } else if dl.is_swa {
                (full_step, gq_full, dc.sliding_window)
            } else {
                (full_step, gq_full, 0)
            };
            g.attn_decode_q(
                df.q.addr(), dl.kc[self.cur].addr(), dl.vc[self.cur].addr(), 0,
                df.att.addr(), df.attp.addr(), attn_step, nh, nkv, hd,
                scale, attn_gq, b_len, 0, 0, 0, 0, win,
            )?;

            if use_gemm && dl.o.cols % 64 == 0 {
                let post_res = if dl.attn_conv.is_some() {
                    g.gemm_dense(&dl.o, b_len, df.att.addr(), nh * hd, self.bufs["mix"].addr(), ne, 0)?;
                    conv_finish(dl.attn_conv.as_ref(), self.bufs["mix"].addr())?
                } else {
                    g.gemm_dense(&dl.o, b_len, df.att.addr(), nh * hd, df.x.addr(), ne, 2)?;
                    0
                };
                g.rms_norm_q(df.x.addr(), ne, dl.post_norm.ptr, df.h.addr(), ne, ne, b_len, eps, 0, post_res)?;
                let m_in = conv_prepare(dl.mlp_conv.as_ref(), df.h.addr(), true, false)?;
                g.gemm_dense(&dl.gate, b_len, m_in, ne, df.ge.addr(), dc.n_ff, 0)?;
                g.gemm_dense(&dl.up, b_len, m_in, ne, df.ge.addr(), dc.n_ff, 1 | crate::backend::SAME_X)?;
                if dl.down.cols % 64 == 0 && dl.mlp_conv.is_none() {
                    g.gemm_dense(&dl.down, b_len, df.ge.addr(), dc.n_ff, df.x.addr(), ne, 2)?;
                } else if dl.down.cols % 64 == 0 {
                    g.gemm_dense(&dl.down, b_len, df.ge.addr(), dc.n_ff, self.bufs["ye"].addr(), ne, 0)?;
                    res = conv_finish(dl.mlp_conv.as_ref(), self.bufs["ye"].addr())?;
                } else {
                    g.quant_xq(df.ge.addr(), dc.n_ff, dc.n_ff, b_len, self.bufs["ffq"].addr())?;
                    g.gemvq(&dl.down, df.ge.addr(), dc.n_ff, self.bufs["ffq"].addr(), self.bufs["ye"].addr(), ne, b_len)?;
                    res = conv_finish(dl.mlp_conv.as_ref(), self.bufs["ye"].addr())?;
                }
            } else {
                let attq = self.bufs["attq"].addr();
                g.quant_xq(df.att.addr(), nh * hd, nh * hd, b_len, attq)?;
                g.gemvq(&dl.o, df.att.addr(), nh * hd, attq, self.bufs["mix"].addr(), ne, b_len)?;
                let post_res = conv_finish(dl.attn_conv.as_ref(), self.bufs["mix"].addr())?;
                g.rms_norm_q(df.x.addr(), ne, dl.post_norm.ptr, df.h.addr(), ne, ne, b_len, eps, hq, post_res)?;
                let m_in = conv_prepare(dl.mlp_conv.as_ref(), df.h.addr(), false, true)?;
                g.batch(&mut || g.gemvq2(&dl.gate, &dl.up, m_in, ne, hq, df.ge.addr(), df.ue.addr(), b_len))?;
                let dq = if dl.down.ty.float_x() || (g.name() == "vulkan" && g.gemv_input(dl.down.ty) == crate::backend::GemvInput::F32) {
                    g.swiglu(df.ge.addr(), df.ue.addr(), b_len * dc.n_ff)?;
                    0
                } else {
                    g.swiglu_q(df.ge.addr(), df.ue.addr(), dc.n_ff, b_len, self.bufs["ffq"].addr())?
                };
                g.gemvq(&dl.down, df.ge.addr(), dc.n_ff, dq, self.bufs["ye"].addr(), ne, b_len)?;
                res = conv_finish(dl.mlp_conv.as_ref(), self.bufs["ye"].addr())?;
            }
        }

        let n_draft = b_len - 1;
        // A DSpark draft (markov head present => sample_from_anchor training) puts the first draft token at slot 0
        // (the anchor position) and draft i+1 at mask slot i, so its logits start at row 0; classic DFlash skips the
        // anchor slot and reads the mask slots from row 1. Gate on the markov head, not the raw metadata flag: the
        // flag defaults to true when absent, which classic DFlash files also lack.
        let row_off = if df.markov.is_some() { 0 } else { 4 * ne as u64 };
        let x_draft = df.x.addr() + row_off;
        let res_draft = if res != 0 { res + row_off } else { 0 };
        let out_w = self.output.as_ref().unwrap();
        let use_short = greedy && df.use_short.get() && df.short.is_some();
        let out_gemm = !use_short
            && std::env::var_os("STRATA_DFLASH_GEMM").is_some_and(|v| v != "0")
            && n_draft >= 8
            && out_w.cols % 64 == 0;
        g.rms_norm_q(x_draft, ne, df.norm.ptr, df.h.addr(), ne, ne, n_draft, eps, if out_gemm { 0 } else { hq }, res_draft)?;
        if let Some(sel) = &df.selector {
            if out_gemm {
                g.quant_xq(df.h.addr(), ne, ne, n_draft, hq)?;
            }
            g.gemvq(&sel.hidden_proj, df.h.addr(), ne, hq, sel.h_proj.addr(), sel.rank, n_draft)?;
        }
        if use_short {
            let sl = df.short.as_ref().unwrap();
            g.gemv_rows_n(out_w, df.h.addr(), ne, hq, sl.buf.addr(), sl.ids.len(), self.logits.addr(), n_draft)?;
            self.add_output_lora_subset(df.h.addr(), n_draft, sl.buf.addr(), sl.ids.len(), self.logits.addr())?;
            if df.selector.is_none() && df.markov.is_none() {
                g.argmax_rows(self.logits.addr(), sl.ids.len(), n_draft, self.amax.addr())?;
            }
        } else if out_gemm {
            g.gemm_dense(out_w, n_draft, df.h.addr(), ne, self.logits.addr(), c.n_vocab, 0)?;
            self.add_output_lora(df.h.addr(), n_draft, self.logits.addr())?;
            if greedy && df.selector.is_none() && df.markov.is_none() {
                g.argmax_rows(self.logits.addr(), c.n_vocab, n_draft, self.amax.addr())?;
            }
        } else {
            g.gemvq(out_w, df.h.addr(), ne, hq, self.logits.addr(), c.n_vocab, n_draft)?;
            self.add_output_lora(df.h.addr(), n_draft, self.logits.addr())?;
            if greedy && df.selector.is_none() && df.markov.is_none() {
                g.argmax_rows(self.logits.addr(), c.n_vocab, n_draft, self.amax.addr())?;
            }
        }
        Ok(())
    }

    /// Parallel block-diffusion speculative step using DFlash: generates `b_len - 1` draft tokens in one forward pass
    /// over `6` DFlash layers, verifies all `b_len` tokens `[t, d_1..]` on the target model in parallel, and
    /// preserves lossless output (`--temp 0` greedy / `--temp > 0` Leviathan residual rejection sampling).
    pub fn dflash_spec_step(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        self.check_reload()?;
        self.ensure_expert_caches_available()?;
        let cap_delta = if self.has_delta() { self.nsnap } else { self.tmax() - 1 };
        let ov = std::env::var("STRATA_DFLASH_BLOCK").ok().and_then(|s| s.parse::<usize>().ok());
        // Acceptance-following draft length (the #154 controller): `STRATA_DFLASH_GATE` replaces the fixed
        // `--mtp` depth (and the block ladder) with a length that ramps on acceptance within the
        // `--mtp` / block-size cap, and pauses drafting after a wholly rejected draft.
        let gate_on = ov.is_none()
            && std::env::var_os("STRATA_DFLASH_GATE").is_some_and(|v| v != "0");
        // Warn once if gate is enabled but --mtp is 0 (gate would never draft)
        if gate_on && self.k == 0 {
            static WARNED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !WARNED.swap(true, std::sync::atomic::Ordering::Relaxed) {
                crate::say!("warning: STRATA_DFLASH_GATE=1 requires --mtp > 0; gate will not draft without it");
            }
        }
        let max_k = self.tail().dflash.as_ref().map_or(0, |df| {
            if gate_on {
                let mut g = df.gate.get();
                let d = g.take(dflash_gate_max(self.k, df.cfg.block_size));
                df.gate.set(g);
                d
            } else {
                let blk = match ov {
                    Some(v) => v,
                    None => df.cur_block.get().min(self.k + 1),
                };
                blk.clamp(2, df.cfg.block_size) - 1
            }
        }).min(cap_delta).min(self.tmax() - 1);
        let k_eff = self.ctx.saturating_sub(self.pos + 1).min(max_k);
        if k_eff == 0 || self.rope_offset != 0 || self.tail().dflash.is_none() {
            let next = if smp.is_raw_greedy() { self.step_greedy(t)? } else { smp.pick(&self.step(t)?)? as u32 };
            return Ok((vec![t], next, 0));
        }

        self.dflash_commit_ctx()?;
        let start = self.pos;
        let b_len = k_eff + 1;

        let (mask_id, emb_scale, out_mult) = {
            let df = self.tail().dflash.as_ref().unwrap();
            (df.cfg.mask_token_id, df.cfg.input_embedding_scale, df.cfg.output_multiplier)
        };
        let t_emb = self.m.embed(t);
        let mask_emb = self.m.embed(mask_id);
        let mut x_host = Vec::with_capacity(b_len * t_emb.len());
        if (emb_scale - 1.0).abs() < 1e-6 {
            x_host.extend_from_slice(&t_emb);
            for _ in 0..k_eff { x_host.extend_from_slice(&mask_emb); }
        } else {
            for &v in &t_emb { x_host.push(v * emb_scale); }
            for _ in 0..k_eff {
                for &v in &mask_emb { x_host.push(v * emb_scale); }
            }
        }
        let swa_steps: Vec<i32> = (0..b_len).flat_map(|i| [(start + i) as i32, 0]).collect();
        let full_pos = (start + b_len - 1) as i32;
        let full_steps: Vec<i32> = (0..b_len).flat_map(|_| [full_pos, 0]).collect();
        let gq_swa = gq_min(start, b_len);
        let gq_full = gq_min(start + b_len - 1, 1);
        let greedy = smp.temp <= 0.0;
        let use_short = greedy && self.tail().dflash.as_ref().is_some_and(|df| df.use_short.get() && df.short.is_some());

        {
            let tail = self.tail();
            let df = tail.dflash.as_ref().unwrap();
            tail.gpu.put(&x_host, &df.x, 0)?;
            tail.gpu.put(&swa_steps, &df.step_swa, 0)?;
            tail.gpu.put(&full_steps, &df.step_full, 0)?;
            let key = 0xDFB0_0000_0000_0000u64
                | (b_len as u64)
                | ((gq_swa == 0) as u64) << 8
                | ((gq_full == 0) as u64) << 9
                | (u64::from(greedy)) << 10
                | (u64::from(use_short)) << 11
                | ((tail.cur as u64) << 16);
            if !tail.lora_host {
                tail.gpu.graph(key, &mut || tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy))?;
            } else {
                tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy)?;
            }
            // Optional looped multi-step DFlash refinement (`STRATA_DFLASH_STEPS=2..4`): re-anchors the prefix of
            // the diffusion block with Pass-1 predicted embeddings and re-runs the shared 6-layer block drafter.
            // Skipped for DSpark (markov head present) due to different row layout.
            let refine_steps = std::env::var("STRATA_DFLASH_STEPS")
                .ok()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(1)
                .clamp(1, 4);
            if greedy && refine_steps > 1 && k_eff >= 4 && df.markov.is_none() {
                let ne_df = t_emb.len();
                let short_ids = if use_short { df.short.as_ref().map(|s| s.ids.as_slice()) } else { None };
                for pass in 1..refine_steps {
                    let am_pass = tail.gpu.get::<i32>(&tail.amax, 0, k_eff)?;
                    let anchor = ((k_eff * pass) / refine_steps).clamp(1, k_eff - 1);
                    for i in 0..anchor {
                        let tok_i = short_ids.map_or(am_pass[i] as u32, |ids| ids[am_pass[i] as usize]);
                        let emb_i = self.m.embed(tok_i);
                        let dst = &mut x_host[(i + 1) * ne_df..(i + 2) * ne_df];
                        if (emb_scale - 1.0).abs() < 1e-6 {
                            dst.copy_from_slice(&emb_i);
                        } else {
                            for (d, &v) in dst.iter_mut().zip(&emb_i) {
                                *d = v * emb_scale;
                            }
                        }
                    }
                    tail.gpu.put(&x_host, &df.x, 0)?;
                    if !tail.lora_host {
                        tail.gpu.graph(key, &mut || tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy))?;
                    } else {
                        tail.dflash_block_forward(b_len, gq_swa, gq_full, greedy)?;
                    }
                }
            }
        }

        let n_voc = self.m.cfg.n_vocab;
        let mut toks = Vec::with_capacity(b_len);
        toks.push(t);
        let mut q_dists = Vec::new();
        if let Some(sel) = &self.tail().dflash.as_ref().unwrap().selector {
            let tail = self.tail();
            let short_ids = if use_short { tail.dflash.as_ref().and_then(|d| d.short.as_ref()).map(|s| s.ids.as_slice()) } else { None };
            let row_len = short_ids.map_or(n_voc, |ids| ids.len());
            let k_top = sel.top_k.min(row_len).max(1);
            static CPU_TOPK_FORCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static TOPK_CHECK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let cpu_topk_force = *CPU_TOPK_FORCE.get_or_init(|| {
                std::env::var_os("STRATA_DFLASH_CPU_TOPK").is_some_and(|v| !v.is_empty() && v != "0")
            });
            let topk_check = *TOPK_CHECK.get_or_init(|| {
                std::env::var_os("STRATA_DFLASH_TOPK_CHECK").is_some_and(|v| !v.is_empty() && v != "0")
            });
            let gpu_topk = if !cpu_topk_force {
                tail.gpu.topk_rows(tail.logits.addr(), row_len, k_eff, k_top)?
            } else {
                None
            };
            let h_proj = tail.gpu.get::<f32>(&sel.h_proj, 0, k_eff * sel.rank)?;
            let (sel_toks, sel_qdists) = if let Some(topk) = gpu_topk
                .filter(|t| t.len() == k_eff * k_top && t.iter().all(|&(idx, _)| (idx as usize) < row_len))
            {
                let res = sel.select_path_topk(t, k_eff, &topk, k_top, short_ids, &h_proj, out_mult, smp)?;
                if topk_check && smp.temp <= 0.0 {
                    let raw_logits = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * row_len)?;
                    let cpu_res = sel.select_path(t, k_eff, &raw_logits, row_len, short_ids, &h_proj, out_mult, smp)?;
                    if res.0 != cpu_res.0 {
                        crate::say!("TOPK_CHECK MISMATCH: gpu={:?} cpu={:?}", res.0, cpu_res.0);
                    }
                }
                res
            } else {
                let raw_logits = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * row_len)?;
                sel.select_path(t, k_eff, &raw_logits, row_len, short_ids, &h_proj, out_mult, smp)?
            };
            toks.extend_from_slice(&sel_toks);
            q_dists = sel_qdists;
        } else if greedy {
            let tail = self.tail();
            let mk = tail.dflash.as_ref().and_then(|d| d.markov.as_ref());
            let short_ids = if use_short { tail.dflash.as_ref().and_then(|d| d.short.as_ref()).map(|s| s.ids.as_slice()) } else { None };
            if let Some(mk) = mk {
                // Confidence-head gating (llama.cpp's --spec-draft-p-min, greedy only): gate each proposed
                // position on sigmoid(conf_proj·[h(i); markov_w1[prev(i)]] + b) and truncate the block below
                // the threshold. h = the draft's normalized hidden rows the logits came from (read back once
                // per step); STRATA_DFLASH_PMIN=0 (default) keeps the gate off.
                let p_min = std::env::var("STRATA_DFLASH_PMIN").ok().and_then(|s| s.parse::<f32>().ok()).unwrap_or(0.0);
                let conf_h = if p_min > 0.0 && mk.conf.is_some() {
                    let df = tail.dflash.as_ref().unwrap();
                    Some(tail.gpu.get::<f32>(&df.h, 0, k_eff * t_emb.len())?)
                } else {
                    None
                };
                let mut prev = t;
                let mut row = vec![0f32; mk.rank];
                for i in 0..k_eff {
                    let rb = mk.w1_ty.row_bytes(mk.rank as u64);
                    let off = prev as usize * rb;
                    crate::quant::dequant_row(mk.w1_ty, &mk.w1_raw[off..off + rb], &mut row);
                    if let (Some(h), Some((cw, cb))) = (conf_h.as_ref(), mk.conf.as_ref()) {
                        let ne_df = t_emb.len();
                        let dot = cw.iter()
                            .zip(h[i * ne_df..(i + 1) * ne_df].iter().chain(row.iter()))
                            .map(|(a, b)| a * b)
                            .sum::<f32>();
                        if 1.0 / (1.0 + (-(dot + cb)).exp()) < p_min {
                            break;
                        }
                    }
                    tail.gpu.put(&row, &mk.w1buf, 0)?;
                    tail.gpu.gemvq(&mk.w2, mk.w1buf.addr(), mk.rank, 0, mk.bias.addr(), n_voc, 1)?;
                    let row_ptr = tail.logits.addr() + (i * n_voc * 4) as u64;
                    tail.gpu.add(row_ptr, mk.bias.addr(), n_voc)?;
                    tail.gpu.argmax_rows(row_ptr, n_voc, 1, mk.amax.addr())?;
                    let idx = tail.gpu.get::<i32>(&mk.amax, 0, 1)?[0] as u32;
                    toks.push(idx);
                    prev = idx;
                }
            } else {
                let am = tail.gpu.get::<i32>(&tail.amax, 0, k_eff)?;
                for x in am {
                    toks.push(short_ids.map_or(x as u32, |ids| ids[x as usize]));
                }
            }
        } else {
                // Sampling path: markov correction is not applied (greedy-only limitation).
                // Rejection sampling still preserves losslessness, but acceptance will be below
                // the author's greedy measurements when --temp > 0 on a DSpark file.
                let tail = self.tail();
                let mut raw = tail.gpu.get::<f32>(&tail.logits, 0, k_eff * n_voc)?;
                if (out_mult - 1.0).abs() > 1e-6 {
                    for v in &mut raw { *v *= out_mult; }
                }
                q_dists.reserve(k_eff);
                for row in raw.chunks_exact(n_voc) {
                    let (d_i, q_i) = smp.draft_dist(row)?;
                    toks.push(d_i);
                    q_dists.push(q_i);
                }
        }

        let k_prop = toks.len() - 1;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..k_prop).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else if greedy {
            self.verify_spec_sampled(&toks, smp)?
        } else {
            let l = self.verify(&toks)?;
            let mut n = 0;
            loop {
                if n == k_prop { break (n, smp.pick(&l[n])? as u32); }
                match smp.accept_dist(&l[n], toks[n + 1] as usize, &q_dists[n])? {
                    None => n += 1,
                    Some(x) => break (n, x as u32),
                }
            }
        };

        self.drafts.0 += k_prop;
        self.drafts.1 += n;
        if n < k_prop { self.rollback(start, n + 1)?; }
        if gate_on
            && let Some(df) = &self.tail().dflash
        {
            let cap = dflash_gate_max(self.k, df.cfg.block_size);
            let mut g = df.gate.get();
            g.feedback(k_prop, n, cap);
            df.gate.set(g);
        }
        if !gate_on && ov.is_none()
            && let Some(df) = &self.tail().dflash
        {
            let cur = df.cur_block.get().min(df.cfg.block_size);  // not clamp(8, ..): a block size under 8 would panic
            if df.cfg.block_size == 8 && df.selector.is_some() && self.k > 1 && self.has_offloaded_experts() {
                let (block, streak) = dflash_probe(cur, df.low_streak.get(), n);
                df.cur_block.set(block);
                df.low_streak.set(streak);
            } else if cur <= 8 {
                if n >= 6 || n == k_prop {
                    df.cur_block.set(12.min(df.cfg.block_size));
                }
                df.low_streak.set(0);
            } else if cur <= 12 {
                if n >= 9 || n == k_prop {
                    df.cur_block.set(16.min(df.cfg.block_size));
                    df.low_streak.set(0);
                } else if n <= 4 {
                    let s = df.low_streak.get() + 1;
                    if s >= 2 {
                        df.cur_block.set(8.min(df.cfg.block_size));
                        df.low_streak.set(0);
                    } else {
                        df.low_streak.set(s);
                    }
                } else {
                    df.low_streak.set(0);
                }
            } else if n <= 5 {
                let s = df.low_streak.get() + 1;
                if s >= 2 {
                    df.cur_block.set(12.min(df.cfg.block_size));
                    df.low_streak.set(0);
                } else {
                    df.low_streak.set(s);
                }
            } else {
                df.low_streak.set(0);
            }
        }
        toks.truncate(n + 1);
        Ok((toks, next, n))
    }

    /// Synchronize the standalone external draft model (`ext_draft`) with a fresh or cached prompt `tokens`.
    pub(super) fn ext_draft_sync_prompt(&mut self, tokens: &[u32]) -> anyhow::Result<()> {
        if self.next.is_some() {
            return self.tail_mut().ext_draft_sync_prompt(tokens);
        }
        let Some(ed) = self.ext_draft.as_mut() else { return Ok(()) };
        if tokens.is_empty() {
            ed.reset()?;
            self.ext_draft_pend.clear();
            return Ok(());
        }
        let prefix = &tokens[..tokens.len() - 1];
        let saved_len = ed.saved_ids.len();
        if saved_len > 0 && prefix.starts_with(&ed.saved_ids) && ed.saved_pos == saved_len {
            ed.restore_state()?;
            if prefix.len() > saved_len {
                ed.prefill_with(&prefix[saved_len..], &mut |_| Ok(()))?;
                ed.saved_ids.extend_from_slice(&prefix[saved_len..]);
                ed.save_state()?;
            }
        } else {
            ed.reset()?;
            if !prefix.is_empty() {
                ed.prefill_with(prefix, &mut |_| Ok(()))?;
                ed.saved_ids = prefix.to_vec();
                ed.save_state()?;
            }
        }
        self.ext_draft_pend = vec![tokens[tokens.len() - 1]];
        Ok(())
    }

    /// Speculative decode using a standalone external causal LM draft model (`--draft-model <model.gguf>`,
    /// e.g. `nvidia/Qwen3.5-4B-Qwen3.8-27B-Draft`). Preserves exact lossless output for both `--temp 0` (greedy)
    /// and `--temp > 0` (Leviathan residual rejection sampling).
    pub fn ext_draft_spec_step(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        self.check_reload()?;
        let cap_delta = if self.has_delta() { self.nsnap } else { self.tmax() - 1 };
        let k_eff = self.ctx.saturating_sub(self.pos + 1).min(self.k).min(cap_delta).min(self.tmax() - 1);
        if k_eff == 0 || self.rope_offset != 0 || self.tail().ext_draft.is_none() {
            let next = if smp.is_raw_greedy() { self.step_greedy(t)? } else { smp.pick(&self.step(t)?)? as u32 };
            return Ok((vec![t], next, 0));
        }
        let greedy = smp.temp <= 0.0;
        let mut toks = Vec::with_capacity(k_eff + 1);
        toks.push(t);
        let mut q_dists = Vec::new();
        {
            let tail = self.tail_mut();
            let mut pend = std::mem::take(&mut tail.ext_draft_pend);
            pend.push(t);
            let ed = tail.ext_draft.as_mut().unwrap();
            if greedy {
                let first_d = if pend.len() == 1 {
                    ed.step_greedy(pend[0])?
                } else if pend.len() <= ed.tmax() {
                    ed.verify_greedy(&pend, |_| pend.len() - 1)?.1
                } else {
                    for &pt in &pend[..pend.len() - 1] {
                        let _ = ed.step_greedy(pt)?;
                    }
                    ed.step_greedy(*pend.last().unwrap())?
                };
                toks.push(first_d);
            } else {
                let logits = if pend.len() == 1 {
                    ed.step(pend[0])?
                } else if pend.len() <= ed.tmax() {
                    ed.verify(&pend)?.pop().unwrap()
                } else {
                    let mut last_l = Vec::new();
                    for &pt in &pend {
                        last_l = ed.step(pt)?;
                    }
                    last_l
                };
                let (d0, q0) = smp.draft_dist(&logits)?;
                toks.push(d0);
                q_dists.push(q0);
            }
            ed.saved_ids.extend_from_slice(&pend);
            ed.save_state()?;
            for i in 1..k_eff {
                let prev_d = toks[i];
                if greedy {
                    toks.push(ed.step_greedy(prev_d)?);
                } else {
                    let l = ed.step(prev_d)?;
                    let (di, qi) = smp.draft_dist(&l)?;
                    toks.push(di);
                    q_dists.push(qi);
                }
            }
        }
        let start = self.pos;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..k_eff).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else if greedy {
            self.verify_spec_sampled(&toks, smp)?
        } else {
            let l = self.verify(&toks)?;
            let mut n = 0;
            loop {
                if n == k_eff { break (n, smp.pick(&l[n])? as u32); }
                match smp.accept_dist(&l[n], toks[n + 1] as usize, &q_dists[n])? {
                    None => n += 1,
                    Some(x) => break (n, x as u32),
                }
            }
        };
        self.drafts.0 += k_eff;
        self.drafts.1 += n;
        if n < k_eff {
            self.rollback(start, n + 1)?;
        }
        {
            let tail = self.tail_mut();
            let ed = tail.ext_draft.as_mut().unwrap();
            if k_eff > 1 {
                if n == k_eff {
                    ed.saved_ids.extend_from_slice(&toks[1..k_eff]);
                    ed.save_state()?;
                    tail.ext_draft_pend = vec![toks[k_eff]];
                } else {
                    ed.restore_state()?;
                    tail.ext_draft_pend = toks[1..=n].to_vec();
                }
            } else {
                tail.ext_draft_pend = toks[1..=n].to_vec();
            }
        }
        toks.truncate(n + 1);
        Ok((toks, next, n))
    }

    /// Speculative decode with MTP or DFlash. `t` is the next token (picked from the last logits), predicted by hidden row `row`.
    /// Drafts `k` tokens after `t`, verifies [t, drafts..] in one forward and keeps the drafts up to the first one the
    /// main model rejects (`rollback`). Greedy picks the target's argmax of the verify forward, which can differ from plain
    /// `step` decoding at a near tie (other kernels, adaptive draft length); sampling keeps the exact target distribution.
    pub fn spec_step(&mut self, t: u32, row: usize, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        self.check_reload()?;
        if self.tail().dflash.is_some() {
            return self.dflash_spec_step(t, smp);
        }
        if self.tail().ext_draft.is_some() {
            return self.ext_draft_spec_step(t, smp);
        }
        let k = self.k;
        // No draft head (an image prompt dropped it, see `prefill_image`): plain steps.
        if self.pos + k + 1 > self.ctx || self.tail().mtp.is_none() {
            let next = if smp.is_raw_greedy() { self.step_greedy(t)? } else { self.step_sampled(t, smp)? };
            return Ok((vec![t], next, 0));
        }
        let partially_resident = self.parts().any(|p| p.cache.as_ref().is_some_and(|c| !c.fully_resident()));
        let adaptive = std::env::var_os("STRATA_MTP_ADAPT").is_none_or(|v| v != "0");
        let h = self.tail_mut().mtp.as_mut().unwrap();
        let mut first = std::mem::take(&mut h.pend);
        if first.len() != row { first.clear(); }
        first.push(t);
        let nf = first.len();
        let hp = h.pos + nf - 1;
        let hits12 = (h.adapt_window & 0x0FFF).count_ones();
        let hits6 = (h.adapt_window & 0x3F).count_ones();
        // `k` 0 (`decode` near its token limit): the head takes the tokens, nothing is drafted.
        if k == 0 || adaptive && h.adapt_skip > 0 {
            if k > 0 { h.adapt_skip -= 1; }
            let hid = self.row_ptr(row + 1 - nf);
            self.mtp_run(&first, hid, false)?;
            self.tail_mut().mtp.as_mut().unwrap().pos = hp + 1;
            let next = if smp.is_raw_greedy() {
                self.step_greedy(t)?
            } else {
                self.step_sampled(t, smp)?
            };
            return Ok((vec![t], next, 0));
        }
        let is_eagle = h.eagle.is_some();
        let k_eff = if adaptive {
            adaptive_draft_len(k, hits12, hits6, partially_resident, is_eagle)
        } else {
            k
        };
        let mut toks = vec![t];
        let mut hid = self.row_ptr(row + 1 - nf);
        for i in 0..k_eff {
            let d = if i == 0 { self.mtp_run(&first, hid, true)? } else { self.mtp_run(&toks[i..=i], hid, true)? };
            hid = self.tail().mtp.as_ref().unwrap().x.addr() + 4 * ((if i == 0 { nf } else { 1 } - 1) * self.row_width()) as u64;
            toks.push(d);
        }
        let start = self.pos;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..k_eff).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            self.verify_spec_sampled(&toks, smp)?
        };
        self.drafts.0 += k_eff;
        self.drafts.1 += n;
        if n < k_eff { self.rollback(start, n + 1)?; }
        // Draft head entries past t were made from draft hidden states: the next call redoes them from main rows.
        let h = self.tail_mut().mtp.as_mut().unwrap();
        h.pos = hp + 1;
        h.pend = toks[1..=n].to_vec();
        h.adapt_window = ((h.adapt_window << 1) | u16::from(n > 0)) & 0x0FFF;
        if adaptive && n == 0
            && adaptive_pause_after_miss(hits12, hits6, partially_resident, is_eagle)
        {
            h.adapt_skip = if is_eagle { 2 } else { 3 };
        }
        toks.truncate(n + 1);
        Ok((toks, next, n))
    }

    /// The most tokens `hybrid_spec_step` drafts on a DeltaNet model; `--mtp` elsewhere.
    pub fn hybrid_drafts(&self) -> usize { if self.has_delta() { self.k.max(self.nsnap) } else { self.k } }

    /// Hybrid speculative decode combining context suffix/N-gram bursts (`NgramDrafter`) with DFlash / MTP / EAGLE3 drafting:
    /// uses zero-cost high-confidence suffix bursts when matched, falls back to `dflash_spec_step` / `spec_step` on misses,
    /// keeps DFlash KV / `MtpHead` synchronized across N-gram steps, and feeds verified tokens back into `NgramDrafter`.
    pub fn hybrid_spec_step(&mut self, t: u32, row: usize, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32, usize)> {
        self.check_reload()?;
        let max_draft = if self.has_delta() {
            self.nsnap
        } else {
            self.ngram.as_ref().map_or(self.k, |ng| ng.cfg.draft_max).min(self.tmax() - 1)
        };
        let room = self.ctx.saturating_sub(self.pos + 1).min(max_draft);
        if self.tail().dflash.is_some() {
            let (draft, order) = match self.ngram.as_mut() {
                Some(ng) if room > 0 => ng.draft_with_order(t, room),
                _ => (Vec::new(), 0),
            };
            // Only bypass DFlash when suffix/ngram has a full-block match (`len >= 14 && order >= 8`).
            let strong = draft.len() >= 14 && order >= 8;
            if strong {
                self.dflash_commit_ctx()?;
                let m = draft.len();
                let mut toks = Vec::with_capacity(1 + m);
                toks.push(t);
                toks.extend_from_slice(&draft);
                let start = self.pos;
                let (n, next) = if smp.is_raw_greedy() {
                    self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
                } else {
                    self.verify_spec_sampled(&toks, smp)?
                };
                self.drafts.0 += m;
                self.drafts.1 += n;
                if n < m { self.rollback_tokens(start, n + 1, &toks)?; }
                toks.truncate(n + 1);
                if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
                return Ok((toks, next, n));
            }
            let (toks, next, rw) = self.dflash_spec_step(t, smp)?;
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
            return Ok((toks, next, rw));
        }
        // On DeltaNet models n-grams draft only after a run of right guesses by the head (`Takeover`).
        let gated = self.has_delta() && self.tail().mtp.is_some();
        let mut draft = Vec::new();
        if let Some(ng) = self.ngram.as_mut() {
            let room = if gated { room.min(ng.takeover.room()) } else { room };
            draft = ng.draft(t, room);
            if room > 0 && draft.is_empty() { ng.takeover.ngram(0, 0); }
        }
        if draft.is_empty() {
            let before = self.drafts;
            let (toks, next, rw) = self.spec_step(t, row, smp)?;
            let (drafted, accepted) = (self.drafts.0 - before.0, self.drafts.1 - before.1);
            if let Some(ng) = self.ngram.as_mut() {
                ng.takeover.head(drafted, accepted);
                ng.accept(&toks);
            }
            return Ok((toks, next, rw));
        }
        if self.tail().ext_draft.is_some() {
            let m = draft.len();
            let mut toks = Vec::with_capacity(1 + m);
            toks.push(t);
            toks.extend_from_slice(&draft);
            let start = self.pos;
            let (n, next) = if smp.is_raw_greedy() {
                self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
            } else {
                self.verify_spec_sampled(&toks, smp)?
            };
            self.drafts.0 += m;
            self.drafts.1 += n;
            if n < m { self.rollback_tokens(start, n + 1, &toks)?; }
            toks.truncate(n + 1);
            self.tail_mut().ext_draft_pend.extend_from_slice(&toks);
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&toks); }
            return Ok((toks, next, n));
        }
        if self.tail().mtp.is_none() { let (toks, next) = self.ngram_spec_step(t, smp)?; return Ok((toks, next, 0)); }
        // Advance the draft head over [pend.., t] using previous main hidden states before `verify` overwrites them.
        let h = self.tail_mut().mtp.as_mut().unwrap();
        let mut first = std::mem::take(&mut h.pend);
        if first.len() != row { first.clear(); }
        first.push(t);
        let nf = first.len();
        let hp = h.pos + nf - 1;
        let hid = self.row_ptr(row + 1 - nf);
        self.mtp_run(&first, hid, false)?;

        let m = draft.len();
        let mut toks = Vec::with_capacity(1 + m);
        toks.push(t);
        toks.extend_from_slice(&draft);
        let start = self.pos;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            self.verify_spec_sampled(&toks, smp)?
        };
        self.drafts.0 += m;
        self.drafts.1 += n;
        if n < m { self.rollback(start, n + 1)?; }
        let h = self.tail_mut().mtp.as_mut().unwrap();
        h.pos = hp + 1;
        h.pend = toks[1..=n].to_vec();
        if n > 0 {
            h.adapt_window = ((h.adapt_window << 1) | 1) & 0x0FFF;
            h.adapt_skip = 0;
        }
        toks.truncate(n + 1);
        if let Some(ng) = self.ngram.as_mut() {
            ng.takeover.ngram(m, n);
            ng.accept(&toks);
        }
        Ok((toks, next, n))
    }

    /// Speculative decode with context N-gram / lookup cache drafting (`NgramDrafter`).
    /// When no N-gram match is found (`draft.is_empty()`), executes a normal 1-token decode step (`step_greedy` or `step`)
    /// with zero GPU overhead. When `m > 0` draft tokens are proposed, verifies `[t, draft..]` in a single pass and
    /// rolls back any rejected suffix via `rollback_tokens`.
    pub fn ngram_spec_step(&mut self, t: u32, smp: &mut Sampler) -> anyhow::Result<(Vec<u32>, u32)> {
        self.check_reload()?;
        let max_draft = if self.has_delta() && self.nsnap == 0 {
            0
        } else {
            self.ngram.as_ref().map_or(self.k, |ng| ng.cfg.draft_max.max(self.k)).min(self.tmax() - 1)
        };
        let room = self.ctx.saturating_sub(self.pos + 1).min(max_draft);
        let draft = match self.ngram.as_mut() {
            Some(ng) if room > 0 => ng.draft(t, room),
            _ => Vec::new(),
        };
        if draft.is_empty() {
            if let Some(ng) = self.ngram.as_mut() { ng.accept(&[t]); }
            let next = if smp.is_raw_greedy() {
                self.step_greedy(t)?
            } else {
                self.step_sampled(t, smp)?
            };
            return Ok((vec![t], next));
        }
        let m = draft.len();
        let mut toks = Vec::with_capacity(1 + m);
        toks.push(t);
        toks.extend_from_slice(&draft);
        let start = self.pos;
        let (n, next) = if smp.is_raw_greedy() {
            self.verify_greedy(&toks, |am| (0..m).take_while(|&i| am[i] == toks[i + 1]).count())?
        } else {
            self.verify_spec_sampled(&toks, smp)?
        };
        self.drafts.0 += m;
        self.drafts.1 += n;
        if n < m {
            self.rollback_tokens(start, n + 1, &toks)?;
        }
        toks.truncate(n + 1);
        if let Some(ng) = self.ngram.as_mut() {
            ng.accept(&toks);
        }
        Ok((toks, next))
    }

    /// Force-feed `tokens` sequentially while keeping `MtpHead` (`row` / `pend` / `pos`) and `NgramDrafter`
    /// synchronized with the KV cache. Used to inject `</think>\n\n` when `--thinking-budget` expires.
    pub fn force_tokens(&mut self, tokens: &[u32], row: &mut usize) -> anyhow::Result<Vec<f32>> {
        self.check_reload()?;
        let mut logits = Vec::new();
        for &t in tokens {
            if self.mtp.is_some() {
                let mut first = std::mem::take(&mut self.mtp.as_mut().unwrap().pend);
                if first.len() != *row { first.clear(); }
                first.push(t);
                let nf = first.len();
                let hp = self.mtp.as_ref().unwrap().pos + nf - 1;
                let hid = self.row_ptr(*row + 1 - nf);
                self.mtp_run(&first, hid, false)?;
                self.mtp.as_mut().unwrap().pos = hp + 1;
                *row = 0;
            }
            if self.tail().ext_draft.is_some() {
                self.tail_mut().ext_draft_pend.push(t);
            }
            logits = self.step(t)?;
        }
        if let Some(ng) = self.ngram.as_mut() { ng.accept(tokens); }
        Ok(logits)
    }

    /// Address of hidden row `row` of the last `step` or `verify`.
    fn row_ptr(&self, row: usize) -> u64 {
        let t = self.tail();
        let base = t.mtp.as_ref().and_then(|h| h.eagle.as_ref()).map_or_else(|| t.x.addr(), |e| e.cur_g.addr());
        base + 4 * (row * self.row_width()) as u64
    }

    /// Floats per hidden row: n_embd, or the whole stack with hyper-connections.
    fn row_width(&self) -> usize { self.m.cfg.hc_n.max(1) * self.m.cfg.n_embd }

    /// Draft head on `tokens` with hidden states at `hid` (rows of n_embd), as one batch at the next draft positions;
    /// returns the argmax of the last token's logits (left in `logits` row 0), or 0 when `head` = false skips the head.
    fn mtp_run(&mut self, tokens: &[u32], hid: u64, head: bool) -> anyhow::Result<u32> {
        self.mtp_run_inner(tokens, hid, head, true)
    }

    fn mtp_run_inner(&mut self, tokens: &[u32], hid: u64, head: bool, allow_short: bool) -> anyhow::Result<u32> {
        self.mtp_run_row(tokens, None, hid, head, allow_short)
    }

    /// The draft head's entry for one image row `id`, as the chunked prefill writes it: the head reads the row's input
    /// embedding `x` (the projector's row, not the placeholder token's) and turns by its M-RoPE positions `pos`.
    fn mtp_run_image(&mut self, id: u32, x: &[f32], pos: [i32; 4]) -> anyhow::Result<()> {
        let hid = self.row_ptr(0);
        self.tail_mut().mrope = true;
        let r = self.mtp_run_row(&[id], Some((x, pos)), hid, false, true);
        self.tail_mut().mrope = false;
        r.map(|_| ())
    }

    /// `mtp_run_inner`; `image`: the input embedding and M-RoPE positions of an image row (`mtp_run_image`).
    fn mtp_run_row(&mut self, tokens: &[u32], image: Option<(&[f32], [i32; 4])>, hid: u64, head: bool, allow_short: bool) -> anyhow::Result<u32> {
        self.ensure_expert_caches_available()?;
        if self.next.is_some() {
            // The last part's own are those of its last forward.
            let offset = self.rope_offset;
            let t = self.tail_mut();
            (t.rope_offset, t.mrope) = (offset, image.is_some());
            return t.mtp_run_row(tokens, image, hid, head, allow_short);
        }
        let nt = tokens.len();
        // The head's KV grows with the slot's (#150); under a paged pool with the head in it (kv_pl covers layer
        // n_layer), its written cells' pages go resident at the head's own position base instead — the eviction
        // write-backs and reloads land before the run, as every other ubatch's.
        let upto = self.mtp.as_ref().map_or(0, |h| h.pos) + nt;
        let head_paged = self.kvrt.is_some() && self.kv_pl.get(self.m.cfg.n_layer).is_some();
        if head_paged {
            let hpos = self.mtp.as_ref().unwrap().pos;
            self.kv_stream_ubatch(hpos, nt)?;
        } else {
            self.kv_need(self.cur, upto)?;
        }
        let c = &self.m.cfg;
        let Some(h) = self.mtp.as_mut() else { bail!("MTP head not loaded") };
        if h.pos + nt > self.ctx { bail!("context full ({} tokens; raise --ctx)", self.ctx); }
        let fast = h.eagle.is_some() || (self.cache.as_ref().is_some_and(|cache| cache.layer_fully_resident(c.n_layer)) && self.gpu.moe_mailbox_optional());
        let short_on = head && allow_short && h.eagle.is_none() && h.short.is_some() && h.use_short.get();
        let seq = match h.worker.as_mut() { Some(w) if !fast => w.begin(), _ => 0 };
        let g = &self.gpu;
        let emb: Vec<f32> = image.map_or_else(|| tokens.iter().flat_map(|&t| self.m.embed(t)).collect(), |(x, _)| x.to_vec());
        g.put(&emb, &h.emb, 0)?;
        let steps: Vec<i32> = (0..nt).flat_map(|t| [(h.pos + t) as i32, seq as i32]).collect();
        g.put(&steps, &h.step_buf, 0)?;
        // The paged head's attention takes the non-fused rope path (the paged store splits it from the fused
        // norm+rope+store kernel), which reads its positions from the head's `rope_buf`: the head's own history
        // positions, offset like the main model's rope buffer. So does an unpaged head's after an image, where the
        // offset is not 0.
        if head_paged || self.rope_offset != 0 {
            let rp: Vec<i32> = (0..nt).flat_map(|t| [(h.pos + t) as i32 + self.rope_offset, seq as i32]).collect();
            g.put(&rp, &h.rope_buf, 0)?;
        }
        if let Some((_, pos)) = image { g.put(&head_mrope(pos).map(|p| [p, seq as i32]).concat(), &self.mrope_buf, 0)?; }
        // `run` keys are token counts (below 8); the top bit keeps these keys apart from them.
        let gq = gq_min(h.pos, nt);
        // The RoPE path (fused, offset positions, M-RoPE) is part of the recorded ops, as in `run`.
        let rope = if self.mrope { 2u8 } else { (self.rope_offset != 0) as u8 };
        let key = { let mut s = std::hash::DefaultHasher::new(); (hid, nt, head, gq, self.cur, short_on, rope).hash(&mut s); s.finish() | 1 << 63 };
        let handoff = h.worker.is_some() && !fast && g.moe_explicit_handoff();
        // A paged head's run carries host copies (the ubatch's placement, the page-table upload) that a recorded
        // graph cannot carry: it records directly, as the paged model's forward does.
        if self.graph_allowed() && !handoff && !head_paged { g.graph(key, &mut || self.mtp_forward(hid, nt, head, gq, false, short_on))?; } else { self.mtp_forward(hid, nt, head, gq, false, short_on)?; }
        let is_eagle = self.mtp.as_ref().is_some_and(|h| h.eagle.is_some());
        let mut d = if head { g.get::<i32>(&self.amax, 0, 1)?[0] as u32 } else { if !is_eagle { g.sync()?; } 0 };
        if self.finish(nt, gq, Some((hid, head, short_on)))? && head { d = self.gpu.get::<i32>(&self.amax, 0, 1)?[0] as u32; }
        let h = self.mtp.as_mut().unwrap();
        h.pos += nt;
        if let Some(eg) = &h.eagle {
            if head { d = eg.cfg.d2t.get(d as usize).copied().unwrap_or(d as i32) as u32; }
            return Ok(d);
        }
        if short_on { d = h.short.as_ref().unwrap().ids.get(d as usize).copied().unwrap_or(d); }
        // Fast path: every expert of the draft layer is resident, so nothing can miss and there is nothing to record
        // (R2). The routing counters keep the head's share of the hit rate.
        if fast {
            self.hits += c.n_expert_used;  // the last row's: the rows before it stop at their K and V (`mtp_forward`)
        } else if let (Some(cache), Some(w)) = (self.cache.as_mut(), h.worker.as_ref()) {
            // One mailbox read per layer, as in `after_experts` (each is a bulk copy of the routing words).
            let r = w.routing(c.n_layer);
            self.mailbox_reads.set(self.mailbox_reads.get() + 1);
            let (hits, misses) = tally(&r);
            self.hits += hits;
            self.misses += misses;
            debug_assert!(misses == 0 || !cache.fully_resident(), "a missed expert in a fully resident cache");
            cache.record(c.n_layer, &r.iter().map(|x| x.0).collect::<Vec<_>>());
        }
        Ok(d)
    }

    /// After a forward and its wait: while a MoE combine gave up waiting for the CPU worker (which may be reading
    /// experts from a cold drive; one GPU submission must not outlast the driver's job timeout), wait for the worker
    /// and run the rest of the forward from that combine. `mtp`: the draft head's forward (`mtp_run`'s hid, head)
    /// instead of the model's. Returns whether anything ran again.
    fn finish(&self, nt: usize, gq: i32, mtp: Option<(u64, bool, bool)>) -> anyhow::Result<bool> {
        let mut again = false;
        let mut last = None;
        while self.gpu.stalled() {
            let w = match mtp { Some(_) => self.mtp.as_ref().unwrap().worker.as_ref().unwrap(), None => self.worker.as_ref().unwrap() };
            let il = w.stalled_layer().context("a MoE combine gave up waiting, but no layer says so")?;
            // The worker had answered the last time: the GPU does not see the mailbox.
            ensure!(last != Some(il), "moe_combine: the GPU does not see the CPU expert worker's answers. On an AMD RX 9000 \
                (RDNA4) GPU set radv_device_coherent_memory=true in the environment");
            last = Some(il);
            w.wait_done(il)?;
            match mtp {
                Some((hid, head, short_on)) => self.mtp_forward(hid, nt, head, gq, true, short_on)?,
                None => self.forward(nt, gq, Some(il))?,
            }
            self.gpu.sync()?;
            self.resumed.set(self.resumed.get() + 1);
            again = true;
        }
        Ok(again)
    }

    /// Enqueue the draft head (see `mtp_run`).
    fn mtp_forward(&self, hid: u64, nt: usize, head: bool, gq: i32, resume: bool, short_on: bool) -> anyhow::Result<()> {
        self.ensure_expert_caches_available()?;
        // A fresh MTP forward starts clean; a resume preserves layers already applied.
        if !resume { self.lora_applied.borrow_mut().clear(); }
        let (c, g, h) = (&self.m.cfg, &self.gpu, self.mtp.as_ref().unwrap());
        if let Some(eg) = &h.eagle {
            let ec = &eg.cfg;
            let (eps, ne, hp) = (ec.eps, c.n_embd, self.bufs["h"].addr());
            let (eh, x) = (h.eh.addr(), h.x.addr());
            let (nh, nkv, hd) = (ec.n_head, ec.n_head_kv, ec.head_dim);
            let kv = nkv * hd;
            g.rms_norm(h.emb.addr(), ne, h.enorm.ptr, eh, 2 * ne, ne, nt, eps)?;
            g.rms_norm(hid, ne, h.hnorm.ptr, eh + 4 * ne as u64, 2 * ne, ne, nt, eps)?;
            if ec.norm_before_residual {
                g.rms_norm(hid, ne, h.hnorm.ptr, x, ne, ne, nt, eps)?;
            } else if hid != x {
                g.memset(&h.x)?;
                g.add(x, hid, nt * ne)?;
            }
            let Mixer::Attn { q, k, v, o, kc, vc, .. } = &h.layer.mixer else { unreachable!() };
            let Ffn::Dense { gate, up, down } = &h.layer.ffn else { unreachable!() };
            g.batch(&mut || {
                self.mv(q, eh, 2 * ne, eg.q.addr(), nh * hd, nt)?;
                self.mv(k, eh, 2 * ne, eg.k.addr(), kv, nt)?;
                self.mv(v, eh, 2 * ne, eg.v.addr(), kv, nt)
            })?;
            g.batch(&mut || {
                g.rope_neox(eg.q.addr(), hd, nt * nh, nh, ec.n_rot, h.step_buf.addr(), ec.rope_base)?;
                g.rope_neox(eg.k.addr(), hd, nt * nkv, nkv, ec.n_rot, h.step_buf.addr(), ec.rope_base)
            })?;
            g.kv_store(eg.k.addr(), eg.v.addr(), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, h.step_buf.addr(), hd)?;
            // The head's cache is VRAM even under `STRATA_KV_HOST` (see its allocation): decode on the GPU.
            g.attn_decode_q(eg.q.addr(), kc[self.cur].addr(), vc[self.cur].addr(), 0, eg.att.addr(),
                eg.attp.addr(), h.step_buf.addr(), nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq, nt, 0, 0, 0, 0, 0)?;
            self.mv(o, eg.att.addr(), nh * hd, self.bufs["mix"].addr(), ne, nt)?;
            g.rms_norm_q(x, ne, h.layer.post_norm.as_ref().unwrap().ptr, hp, ne, ne, nt, eps, 0, self.bufs["mix"].addr())?;
            g.batch(&mut || {
                self.mv(gate, hp, ne, eg.ge.addr(), ec.n_ff, nt)?;
                self.mv(up, hp, ne, eg.ue.addr(), ec.n_ff, nt)
            })?;
            g.swiglu(eg.ge.addr(), eg.ue.addr(), nt * ec.n_ff)?;
            self.mv(down, eg.ge.addr(), ec.n_ff, self.bufs["ye"].addr(), ne, nt)?;
            g.add(x, self.bufs["ye"].addr(), nt * ne)?;
            if head {
                g.rms_norm(x + 4 * ((nt - 1) * ne) as u64, 0, h.head_norm.as_ref().unwrap().ptr, hp, 0, ne, 1, eps)?;
                g.gemv(&eg.output, hp, self.logits.addr())?;
                g.argmax_rows(self.logits.addr(), ec.draft_vocab, 1, self.amax.addr())?;
            }
            return Ok(());
        }
        let (eps, ne, hp) = (c.eps, c.n_embd, self.bufs["h"].addr());
        let (eh, x) = (h.eh.addr(), h.x.addr());
        // Hyper-connections (llama.cpp qwen4exp `graph_mtp`): every stream of the stack at `hid` is projected on its
        // own from [enorm(embed), hnorm(stream)]; `hnorm` is hc_n gammas. Rows of eh and x are hc times as wide.
        let hc = c.hc_n.max(1);
        let (d, e2) = (hc * ne, hc * 2 * ne);
        if !resume {
            for s in 0..hc {
                let (so, eo) = (4 * (s * ne) as u64, eh + 4 * (s * 2 * ne) as u64);
                g.rms_norm(h.emb.addr(), ne, h.enorm.ptr, eo, e2, ne, nt, eps)?;
                g.rms_norm(hid + so, d, h.hnorm.ptr + so, eo + 4 * ne as u64, e2, ne, nt, eps)?;
                self.mv(h.eh_proj.as_ref().unwrap(), eo, e2, x + so, d, nt)?;
            }
        }
        // Only the last row is read: by the head below, and by `spec_step` as the next draft's hidden state. The rows
        // before it are accepted tokens the head had not seen, and all its cache needs of them is their K and V
        // (one layer, so no later row reads their attention or FFN output). At 229K the dense attention they skip is
        // about half of a three-row call's time.
        let (xl, sl) = (x + 4 * ((nt - 1) * d) as u64, h.step_buf.addr() + 8 * (nt - 1) as u64);
        if nt > 1 && !resume { self.layer(c.n_layer, &h.layer, &h.x, 0, h.step_buf.addr(), None, nt - 1, 0, gq, false, true, Some(h.pos))?; }
        let res = self.layer(c.n_layer, &h.layer, &h.x, (nt - 1) * d, sl, h.worker.as_ref(), 1, 0, gq, resume, false, Some(h.pos + nt - 1))?;
        if res != 0 { g.add(xl, res, ne)?; }
        if head {
            let last = x + 4 * ((nt - 1) * d) as u64;
            if short_on {
                let sl = h.short.as_ref().unwrap();
                match &h.hc_head {
                    // hc_read leaves the head input in hp and (when Q8_32 input is active) its quantization in hq.
                    Some(hr) => {
                        let out_w = self.output.as_ref().unwrap();
                        let hq = if g.gemv_input(out_w.ty) == crate::backend::GemvInput::Q8_32 { self.bufs["hq"].addr() } else { 0 };
                        self.hc_read(hr, last, 1, &self.hc_at(), None)?;
                        g.gemv_rows_n(out_w, hp, ne, hq, sl.buf.addr(), sl.ids.len(), self.logits.addr(), 1)?;
                    }
                    None => {
                        g.rms_norm(last, 0, h.head_norm.as_ref().unwrap().ptr, hp, 0, ne, 1, eps)?;
                        self.dense_head(hp, 1)?; // the shared head of a dense rotated file reads H(s·h)
                        g.gemv_rows(self.output.as_ref().unwrap(), hp, sl.buf.addr(), sl.ids.len(), self.logits.addr())?;
                    }
                }
                self.add_output_lora_subset(hp, 1, sl.buf.addr(), sl.ids.len(), self.logits.addr())?;
                g.argmax_rows(self.logits.addr(), sl.ids.len(), 1, self.amax.addr())?;
            } else {
                match &h.hc_head {
                    Some(hr) => {
                        let out_w = self.output.as_ref().unwrap();
                        let hq = if g.gemv_input(out_w.ty) == crate::backend::GemvInput::Q8_32 { self.bufs["hq"].addr() } else { 0 };
                        self.hc_read(hr, last, 1, &self.hc_at(), None)?;
                        g.gemvq(out_w, hp, ne, hq, self.logits.addr(), c.n_vocab, 1)?;
                    }
                    None => {
                        g.rms_norm(last, 0, h.head_norm.as_ref().unwrap().ptr, hp, 0, ne, 1, eps)?;
                        self.dense_head(hp, 1)?; // the shared head of a dense rotated file reads H(s·h)
                        g.gemv(self.output.as_ref().unwrap(), hp, self.logits.addr())?;
                    }
                }
                self.add_output_lora(hp, 1, self.logits.addr())?;
                g.argmax_rows(self.logits.addr(), c.n_vocab, 1, self.amax.addr())?;
            }
        }
        Ok(())
    }

    /// One decoder block on `nt` tokens at `x` (rows of n_embd); `step` points at [position, worker seq] per token.
    /// One layer on x, after adding `res` (the previous layer's pending FFN output, or 0) to it. Returns this
    /// layer's pending FFN output (a dense FFN's, added by the next norm) or 0. `resume`: only the MoE down GEMV and
    /// combine onward, after a combine that gave up waiting for the CPU worker (see `finish`). `kv_only` (an attention
    /// layer, one sequence): stop once the rows' K and V are in the cache.
    fn layer(&self, il: usize, l: &Layer, x_buf: &Buf, x_off: usize, step: u64, worker: Option<&CpuWorker>, nt: usize, res: u64, gq: i32, resume: bool, kv_only: bool, kv_pos: Option<usize>) -> anyhow::Result<u64> {
        let x = x_buf.addr() + 4 * x_off as u64;
        let c = &self.m.cfg;
        let (g, eps, ne) = (&self.gpu, c.eps, c.n_embd);
        let p = |n: &str| self.bufs[n].addr();
        // The draft head (`kv_pos`) has its own RoPE positions, a row for each of its `step_buf`, where `step` points.
        let rope = match (kv_pos, &self.mtp) {
            (Some(_), Some(h)) => h.rope_buf.addr() + (step - h.step_buf.addr()),
            _ => self.rope_buf.addr(),
        };
        // A dense rotated file (`config::Hadamard::dense`): the matrices that read "h" read its rotation "hr" (and "hq"
        // quantizes "hr"); ssm_beta and ssm_alpha read the plain "h". `rot` rotates n wide rows of `src` into "hr".
        // The MTP draft block (il = n_layer) is stored plain (`config::Hadamard::from_gguf`).
        let dense = self.hada.as_ref().zip(c.hadamard.as_ref()).filter(|(_, r)| r.dense && il < c.n_layer);
        let hx = if dense.is_some() { "hr" } else { "h" };
        let rot_h = || -> anyhow::Result<()> {
            let Some((s, r)) = dense else { return Ok(()) };
            g.hadamard(p("h"), 0, s[0].addr(), 0, p("hr"), ne, r.block, nt)?;
            g.quant_xq(p("hr"), ne, ne, nt, p("hq"))
        };
        let rot = |src: &'static str, n: usize, perm: u64| -> anyhow::Result<&'static str> {
            let Some((s, r)) = dense else { return Ok(src) };
            g.hadamard(p(src), 0, s[if n == ne { 0 } else { 2 }].addr(), perm, p("hr"), n, r.block, nt)?;
            Ok("hr")
        };
        // Inputs from "h" are quantized once ("hq", after each norm) when the matrix expects Q8_32.
        let mv = |w: &GpuTensor, x: &str, xs: usize, y: &str, ys: usize|
            if x == "h" {
                let xq = if g.gemv_input(w.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
                g.gemvq(w, p(hx), xs, xq, p(y), ys, nt)
            } else {
                self.mv(w, p(x), xs, p(y), ys, nt)
            };
        let mv2 = |a: &GpuTensor, b: &GpuTensor, ya: &str, yb: &str| {
            let xq = if g.gemv_input(a.ty) == crate::backend::GemvInput::Q8_32
                || g.gemv_input(b.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
            g.gemvq2(a, b, p(hx), ne, xq, p(ya), p(yb), nt)
        };
        // The SwiGLU for a down GEMV of type `ty` (float weights / F32-input GEMV read g itself). Returns the xq for the GEMV.
        let sw = |ty: GgmlType, ga: &str, ua: &str, n: usize, rows: usize, q: &str| -> anyhow::Result<u64> {
            if g.gemv_input(ty) == crate::backend::GemvInput::F32 { g.swiglu(p(ga), p(ua), rows * n)?; return Ok(0); }
            g.swiglu_q(p(ga), p(ua), n, rows, p(q))
        };
        let (dk, nk, nv) = (c.ssm_d_state, c.ssm_n_group, c.ssm_dt_rank);
        let (dv, channels) = (c.ssm_dv(), c.ssm_d_inner + 2 * nk * dk);
        let (hd, nh, nkv) = (c.head_dim, c.n_head, c.n_head_kv);
        let kv = nkv * hd;
        let sink_addr = match &l.mixer { Mixer::Attn { sink: Some(s), .. } => s.ptr, _ => 0 };
        // A slot with a sliding K/V window (`kv_reserve`) attends its last `kw` positions, rows past its drop `kd`.
        // The draft head's layer (`il` = n_layer) never runs under a window: `kv_reserve` opens none with an MTP head.
        let (kw, kd) = if il < c.n_layer && self.rows.is_empty() { self.kv_window() } else { (0, 0) };
        let win = win_min(c.swa.get(il).copied().unwrap_or(false).then_some(c.n_swa).unwrap_or(0), kw);
        let use_rope = c.rope_layer.get(il).copied().unwrap_or(true);
        let vg = self.verify_gemm(nt) && l.hc.is_none() && l.mhc.is_none() && dense.is_none();
        let mixer_gemm = vg && ne % 64 == 0 && !matches!(&l.mixer, Mixer::Attn { qsa: Some(_), .. });
        if !resume {
            let ha = self.hc_at();
            let attn_need_hq = match &l.mixer {
                Mixer::Attn { q, k, v, gate, qsa, .. } => {
                    g.gemv_input(q.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(k.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(v.ty) == crate::backend::GemvInput::Q8_32
                        || gate.as_ref().is_some_and(|w| g.gemv_input(w.ty) == crate::backend::GemvInput::Q8_32)
                        || qsa.as_ref().is_some_and(|a| {
                            g.gemv_input(a.qp.ty) == crate::backend::GemvInput::Q8_32
                                || g.gemv_input(a.kp.ty) == crate::backend::GemvInput::Q8_32
                        })
                }
                Mixer::Delta { qkv, gate, beta, alpha, .. } => {
                    g.gemv_input(qkv.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(gate.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(beta.ty) == crate::backend::GemvInput::Q8_32
                        || g.gemv_input(alpha.ty) == crate::backend::GemvInput::Q8_32
                }
            };
            // The previous layer's deferred stream write: fused into this layer's first hc_read, or run here when
            // something else reads the stacks first.
            let pend = self.hc_pend.take();
            let pre = (pend != 0).then_some((pend, true));
            if pre.is_some() && (l.ple.is_some() || l.hc.is_none() || l.mhc.is_some()) {
                g.hc_write(x, pend, p("inj"), ne, c.hc_n, nt, true)?;
            }
            let pre = pre.filter(|_| l.ple.is_none() && l.hc.is_some() && l.mhc.is_none());
            if let Some(pl) = &l.ple { self.ple(pl, x, step, nt, &ha, 0)?; }
            if let Some((mk, mhc_a, _)) = &l.mhc {
                let s = c.mhc_streams;
                let d = s * ne;
                if mk & 1 != 0 {
                    if res != 0 { g.add(x, res, nt * ne)?; }
                    g.hc_write(p("mr"), x, 0, ne, 0x100 | 0x400 | s, nt, false)?;
                }
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                g.rms_norm(p("mr"), d, ones, p("xn"), d, d, nt, 1e-6)?;
                self.mv(&mhc_a.weight, p("xn"), d, mhc_a.buf.addr() + 128, mhc_a.out_dim, nt)?;
                let code_a = 0x100 | s | (mhc_a.out_dim << 16);
                g.hc_mix(p("mr"), mhc_a.buf.addr(), p("h"), ne, code_a, nt)?;
                g.rms_norm_q(p("h"), ne, l.attn_norm.as_ref().unwrap().ptr, p("h"), ne, ne, nt, eps, if mixer_gemm || !attn_need_hq { 0 } else { p("hq") }, 0)?;
            } else {
                match (&l.attn_norm, &l.hc) {
                    (Some(an), _) => g.rms_norm_q(x, ne, an.ptr, p("h"), ne, ne, nt, eps, if mixer_gemm || dense.is_some() || !attn_need_hq { 0 } else { p("hq") }, res)?,
                    (None, Some(hc)) => self.hc_read(&hc[0], x, nt, &ha, pre)?,
                    _ => unreachable!(),
                }
            }
            rot_h()?;
            match &l.mixer {
                Mixer::Delta { qkv, gate, beta, alpha, dt_bias, a, conv_w, norm, out, conv, s, snap } => {
                    // Every allocated snapshot, not `self.k` of them: the count is baked into the captured graph.
                    let (sc, ss, ns, y_sv, b_sv, g_sv) = snap.as_ref().map_or((0, 0, 0, 0, 0, 0), |(c_b, s_b, y_b, b_b, g_b)| {
                        (c_b.addr(), s_b.addr(), s_b.len() / s[self.cur].len(), y_b.addr(), b_b.addr(), g_b.addr())
                    });
                    let rows = !self.rows.is_empty();
                    let save_snap = nt > 1 && !rows && ns > 0;
                    let (y_dst, b_dst, g_dst) = if save_snap { (y_sv, b_sv, g_sv) } else { (p("y"), p("beta"), p("g")) };
                    let nn = if (nt == 1 || rows) && dk == 128 { 2 * nk } else { 0 };
                    let at = |n: &str, r: usize, w: usize| p(n) + (4 * r * w) as u64;
                    if mixer_gemm && !rows {
                        g.gemm_dense(qkv, nt, p("h"), ne, p("qkv"), channels, 0)?;
                        g.prequant_gemm_x(gate, nt, p("h"), ne)?;
                        // conv_seq is two dependent passes on Vulkan (the second overwrites the state the first reads), and
                        // a batch has no barrier between its dispatches: it runs before the batch, conv_silu inside it.
                        if nt > 1 { g.conv_seq(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nt, sc, self.nsnap)?; }
                        g.batch(&mut || {
                            if nt == 1 { g.conv_silu(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nn, eps)?; }
                            g.gemm_dense(gate, nt, p("h"), ne, p("z"), c.ssm_d_inner, crate::backend::SAME_X)?;
                            g.gemm_dense(beta, nt, p("h"), ne, b_dst, nv, crate::backend::SAME_X)?;
                            g.gemm_dense(alpha, nt, p("h"), ne, g_dst, nv, crate::backend::SAME_X)
                        })?;
                    } else {
                        // A backend whose batch runs in order (HIP) reads gate in the qkv launch rather than beside conv_silu.
                        let gate_paired = dense.is_none() && !g.batch_overlaps() && qkv.ty == gate.ty && qkv.cols == gate.cols;
                        if gate_paired { mv2(qkv, gate, "qkv", "z")?; } else { mv(qkv, "h", ne, "qkv", channels)?; }
                        // One token with 128-wide heads: conv_silu also does the q and k l2 norms.
                        // Overlap conv_silu (reads "qkv", writes "y") with gate/beta/alpha GEMVs (read "hq", write "z"/"beta"/"g").
                        // conv_seq stays out of the batch (see above).
                        if nt > 1 && !rows { g.conv_seq(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nt, sc, self.nsnap)?; }
                        g.batch(&mut || {
                            if rows {
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    g.conv_silu(at("qkv", r, channels), conv[sl].addr(), conv_w.ptr, at("y", r, channels), channels, c.ssm_conv, nn, eps)?;
                                }
                            } else if nt == 1 {
                                g.conv_silu(p("qkv"), conv[self.cur].addr(), conv_w.ptr, y_dst, channels, c.ssm_conv, nn, eps)?;
                            } else if nn == 0 {
                                g.l2_norm(y_dst, dk, 2 * nk, channels, nt * 2 * nk, eps)?;
                            }
                            if !gate_paired { mv(gate, "h", ne, "z", c.ssm_d_inner)?; }
                            if dense.is_some() {
                                self.mv(beta, p("h"), ne, b_dst, nv, nt)?;
                                return self.mv(alpha, p("h"), ne, g_dst, nv, nt);
                            }
                            let ba_hq = if g.gemv_input(beta.ty) == crate::backend::GemvInput::Q8_32
                                || g.gemv_input(alpha.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
                            g.gemvq2(beta, alpha, p("h"), ne, ba_hq, b_dst, g_dst, nt)
                        })?;
                    }
                    if nn == 0 && (mixer_gemm || rows || nt == 1) { g.l2_norm(y_dst, dk, 2 * nk, channels, nt * 2 * nk, eps)?; }
                    let scale = 1.0 / (dk as f32).sqrt();
                    if rows {
                        g.batch(&mut || {
                            for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                g.deltanet(at("y", r, channels), s[sl].addr(), at("beta", r, nv), at("g", r, nv), dt_bias.ptr, a.ptr, at("o", r, c.ssm_d_inner),
                                           nk, nv, c.k_interleave, dk, dv, scale, 1, channels, 0, 0)?;
                            }
                            Ok(())
                        })?;
                    } else {
                        g.deltanet_strided(y_dst, s[self.cur].addr(), b_dst, g_dst, dt_bias.ptr, a.ptr, p("o"), nk, nv, c.k_interleave, dk, dv, scale, nt, channels, ss, ns, g.delta_snap_stride())?;
                    }
                    #[cfg(test)]
                    self.inject_stream_fault(StreamFault::AfterRecurrent(il))?;
                    if vg && c.ssm_d_inner % 64 == 0 {
                        g.norm_gate(p("o"), norm.ptr, p("z"), dv, nt * nv, eps)?;
                        g.gemm_dense(out, nt, p("o"), c.ssm_d_inner, p("mix"), ne, 0)?;
                    } else if dense.is_some() {
                        g.norm_gate(p("o"), norm.ptr, p("z"), dv, nt * nv, eps)?;
                        let perm = self.bufs.get("hperm").map_or(0, |b| b.addr());
                        let ox = rot("o", c.ssm_d_inner, perm)?;
                        mv(out, ox, c.ssm_d_inner, "mix", ne)?;
                    } else {
                        let oq = if l.hc.is_some() { g.norm_gate_sig(p("o"), norm.ptr, p("z"), dv, nt * nv, eps, p("oq"))? }
                                 else { g.norm_gate_q(p("o"), norm.ptr, p("z"), dv, nt * nv, eps, p("oq"))? };
                        if oq != 0 { g.gemvq(out, p("o"), c.ssm_d_inner, oq, p("mix"), ne, nt)?; } else { mv(out, "o", c.ssm_d_inner, "mix", ne)?; }
                    }
                }
                Mixer::Attn { q, k, v, gate: Some(gate), o, kc, vc, .. } if c.arch == "minicpm5_moe" => {
                    ensure!(self.rows.is_empty() && self.rope_offset == 0 && !self.mrope && kw == 0,
                        "MiniCPM5 decode supports single-slot rows only (no --parallel slots, M-RoPE or windowed KV)");
                    if nt != 1 || !g.minicpm5_qkvg([q, k, v, gate], p("hq"), [p("q"), p("kraw"), p("v"), p("att")])? {
                        g.batch(&mut || {
                            mv2(k, v, "kraw", "v")?;
                            mv2(q, gate, "q", "att")
                        })?;
                    }
                    // Once the gate has been packed into qg, its source can hold the attention result.
                    let packed = use_rope && g.minicpm5_rope(p("q"), p("kraw"), p("att"), p("qg"), hd, nh, nkv, nt, c.n_rot, rope, c.rope_base)?;
                    let out = if packed { "att" } else { "qg" };
                    let xq = if packed && g.gemv_input(o.ty) == crate::backend::GemvInput::Q8_32 { p("attq") } else { 0 };
                    g.kv_store(p("kraw"), p("v"), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, step, hd)?;
                    let aq = g.attn_decode_q(p("q"), kc[self.cur].addr(), vc[self.cur].addr(), if packed { p("qg") } else { 0 }, p(out), p("attp"), step,
                        nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq, nt, xq, 0, 0, 0, 0)?;
                    if !packed { g.sigmoid_mul(p(out), p("att"), nt * nh * hd)?; }
                    if aq != 0 { g.gemvq(o, p(out), nh * hd, aq, p("mix"), ne, nt)?; }
                    else { mv(o, out, nh * hd, "mix", ne)?; }
                }
                Mixer::Attn { q, k, v, qn, kn, o, kc, vc, qsa, .. } => {
                    let (qn, kn) = (qn.as_ref().context("missing Q normalization")?, kn.as_ref().context("missing K normalization")?);
                    let qs = if c.q_gate { 2 * hd } else { hd };
                    // The paged pool's bases + the page table when this layer's KV lives in it (table 0: contiguous).
                    // The paged MTP head (kv_pl covers layer n_layer when head_paged) reads its own pool slot; an
                    // unpaged head's kv_pl.get is None and its KV stays contiguous.
                    let kv_pl = self.kv_pl.get(il).copied().flatten();
                    let (pool_k, pool_v, ring_k, ring_v, table, page_size) = match (self.kvrt.as_ref(), kv_pl) {
                        (Some(rt), Some(pl)) => {
                            let lay = &rt.pool.layout;
                            (lay.pool_k_base[pl], lay.pool_v_base[pl], lay.ring_k_base[pl], lay.ring_v_base[pl],
                             self.ptables[pl].addr(), lay.page_size)
                        }
                        _ => (0u64, 0u64, 0u64, 0u64, 0u64, 0usize),
                    };
                    let pl = kv_pl.unwrap_or(0);
                    let paged = table != 0;
                    if mixer_gemm {
                        g.gemm_dense(q, nt, p("h"), ne, p("qg"), nh * qs, 0)?;
                        g.batch(&mut || {
                            g.gemm_dense(k, nt, p("h"), ne, p("kraw"), kv, crate::backend::SAME_X)?;
                            g.gemm_dense(v, nt, p("h"), ne, p("v"), kv, crate::backend::SAME_X)
                        })?;
                    } else {
                        g.batch(&mut || { mv2(q, k, "qg", "kraw")?; mv(v, "h", ne, "v", kv) })?;
                    }
                    if let Some(cache) = &self.kvbits && cache.base > 0 {
                        // Only the single-sequence KVBits wrapper can install this cache.
                        ensure!(nt == 1 && !kv_only && self.rows.is_empty(), "KVBits expects single-token decode");
                        g.rms_norm(p("qg"), hd, qn.ptr, p("q"), hd, hd, nh, eps)?;
                        g.rms_norm(p("kraw"), hd, kn.ptr, p("k"), hd, hd, nkv, eps)?;
                        g.rope_neox(p("q"), hd, nh, nh, c.n_rot, step, c.rope_base)?;
                        g.rope_neox(p("k"), hd, nkv, nkv, c.n_rot, step, c.rope_base)?;
                        cache.attend(il, p("q"), p("k"), p("v"), kc[0].addr(), vc[0].addr(), p("att"), step)?;
                        mv(o, rot("att", nh * hd, 0)?, nh * hd, "mix", ne)?;
                    } else if !self.rows.is_empty() {
                        // One token per slot (`step_rows`): each row reads and extends its own slot's KV.
                        let at = |n: &str, r: usize, w: usize| p(n) + (4 * r * w) as u64;
                        g.batch(&mut || {
                            for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                if use_rope && self.rope_offset == 0 {
                                    g.rms_norm_rope_qk(at("qg", r, nh * qs), qs, qn.ptr, at("q", r, nh * hd), nh, nh, at("kraw", r, kv), kn.ptr, at("k", r, kv), nkv, nkv,
                                                       hd, eps, c.n_rot, step + 8 * r as u64, c.rope_base, at("v", r, kv), kc[sl].addr(), vc[sl].addr())?;
                                } else {
                                    g.rms_norm(at("qg", r, nh * qs), qs, qn.ptr, at("q", r, nh * hd), hd, hd, nh, eps)?;
                                    g.rms_norm(at("kraw", r, kv), hd, kn.ptr, at("k", r, kv), hd, hd, nkv, eps)?;
                                }
                            }
                            Ok(())
                        })?;
                        if use_rope && self.rope_offset != 0 {
                            g.batch(&mut || {
                                for r in 0..self.rows.len() {
                                    g.rope_neox(at("q", r, nh * hd), hd, nh, nh, c.n_rot, rope + 8 * r as u64, c.rope_base)?;
                                    g.rope_neox(at("k", r, kv), hd, nkv, nkv, c.n_rot, rope + 8 * r as u64, c.rope_base)?;
                                }
                                Ok(())
                            })?;
                        }
                        if !(use_rope && self.rope_offset == 0) {
                            g.batch(&mut || {
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    g.kv_store(at("k", r, kv), at("v", r, kv), kc[sl].addr(), vc[sl].addr(), kv, 1, step + 8 * r as u64, hd)?;
                                }
                                Ok(())
                            })?;
                        }
                        // QSA: each row pools its key into and selects blocks from its own slot's pooled keys.
                        let (sel, sst) = match (qsa, &self.qsa) {
                            (Some(a), Some(b)) => {
                                mv2(&a.qp, &a.kp, "iq", "ik")?;
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    g.qsa_pool(at("ik", r, QSA_D), b.ring[sl].addr() + a.ring, a.pool[sl].addr(), a.kn.ptr, step + 8 * r as u64, 1, c.n_rot, c.rope_base, eps, 0)?;
                                }
                                g.rms_norm(p("iq"), QSA_D, a.qn.ptr, p("iqn"), QSA_D, QSA_D, nt * QSA_H, eps)?;
                                for (r, &(sl, _)) in self.rows.iter().enumerate() {
                                    // rope_neox turns row t by position step[0] + t: one call a row, each at its own slot's.
                                    g.rope_neox(at("iqn", r, QSA_H * QSA_D), QSA_D, QSA_H, QSA_H, c.n_rot, rope + 8 * r as u64, c.rope_base)?;
                                    g.qsa_select(at("iqn", r, QSA_H * QSA_D), a.pool[sl].addr(), b.score.addr() + (4 * r * b.nbs) as u64, b.sel.addr() + (4 * r * b.sst) as u64,
                                                 0, step + 8 * r as u64, 0, 1, b.nbs, b.top, b.sst, 0, 0, false)?;
                                }
                                (b.sel.addr(), b.sst)
                            }
                            _ => (0, 0),
                        };
                        for (r, &(sl, pos)) in self.rows.iter().enumerate() {
                            g.attn_decode_q(at("q", r, nh * hd), kc[sl].addr(), vc[sl].addr(), if c.q_gate { at("qg", r, nh * qs) } else { 0 }, at("att", r, nh * hd),
                                            p("attp"), step + 8 * r as u64, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), gq_min(pos, 1), 1, 0,
                                            if sel == 0 { 0 } else { sel + (4 * r * sst) as u64 }, sst, sink_addr, win)?;
                        }
                        mv(o, rot("att", nh * hd, 0)?, nh * hd, "mix", ne)?;
                    } else {
                    // The fused kernel turns by `step`, a row under a window: there RoPE takes the positions in `rope`.
                    // The fused norm+rope+store kernel writes the contiguous cache; paged layers take the separate
                    // norm/rope/store path below (its store is the paged one).
                    if use_rope && self.rope_offset == 0 && !self.mrope && kw == 0 && !paged {
                        g.batch(&mut || g.rms_norm_rope_qk(p("qg"), qs, qn.ptr, p("q"), nt * nh, nh, p("kraw"), kn.ptr, p("k"), nt * nkv, nkv,
                                                           hd, eps, c.n_rot, step, c.rope_base, p("v"), kc[self.cur].addr(), vc[self.cur].addr()))?;
                    } else {
                        g.batch(&mut || {
                            g.rms_norm(p("qg"), qs, qn.ptr, p("q"), hd, hd, nt * nh, eps)?;
                            g.rms_norm(p("kraw"), hd, kn.ptr, p("k"), hd, hd, nt * nkv, eps)?;
                            Ok(())
                        })?;
                        if use_rope {
                            g.batch(&mut || {
                                // An image token turns each section of pairs by its own position.
                                if let (true, Some(sec)) = (self.mrope, c.mrope_sections) {
                                    g.rope_mrope(p("q"), hd, nt * nh, nh, c.n_rot, self.mrope_buf.addr(), c.rope_base, sec)?;
                                    return g.rope_mrope(p("k"), hd, nt * nkv, nkv, c.n_rot, self.mrope_buf.addr(), c.rope_base, sec);
                                }
                                let rope = if self.mrope { self.mrope_buf.addr() } else { rope };
                                g.rope_neox(p("q"), hd, nt * nh, nh, c.n_rot, rope, c.rope_base)?;
                                g.rope_neox(p("k"), hd, nt * nkv, nkv, c.n_rot, rope, c.rope_base)?;
                                Ok(())
                            })?;
                        }
                        if !paged {
                            g.kv_store(p("k"), p("v"), kc[self.cur].addr(), vc[self.cur].addr(), kv, nt, step, hd)?;
                        }
                        // The paged store runs after this layer's streaming coordination below (its table is fresh
                        // there); the fused path above never serves a paged layer.
                    }
                    if kv_only {
                        if paged {
                            // The kv-only run extends the head's cache for the earlier rows of the ubatch; its
                            // attention is not read, so every cell so far (including these written cells) is attended.
                            let pos0 = if il >= c.n_layer { kv_pos.unwrap_or_else(|| self.mtp.as_ref().map_or(self.pos, |h| h.pos)) } else { self.pos };
                            let n_kv = pos0 + nt;
                            let attended: Vec<usize> = (0..n_kv).collect();
                            self.paged_table_for(pl, &attended, n_kv)?;
                            g.kv_store_paged(p("k"), p("v"), pool_k, pool_v, table, kv, nt, step, hd, page_size)?;
                        }
                        return Ok(0);
                    }
                    let (sel, sst) = match (qsa, &self.qsa) {
                        (Some(a), Some(b)) => {
                            mv2(&a.qp, &a.kp, "iq", "ik")?;
                            g.qsa_pool(p("ik"), b.ring[self.cur].addr() + a.ring, a.pool[self.cur].addr(), a.kn.ptr, step, nt, c.n_rot, c.rope_base, eps, kd)?;
                            g.rms_norm(p("iq"), QSA_D, a.qn.ptr, p("iqn"), QSA_D, QSA_D, nt * QSA_H, eps)?;
                            // An image row's query turns by its M-RoPE positions, as in attention.
                            match (self.mrope, c.mrope_sections) {
                                (true, Some(sec)) => g.rope_mrope(p("iqn"), QSA_D, nt * QSA_H, QSA_H, c.n_rot, self.mrope_buf.addr(), c.rope_base, sec)?,
                                _ => g.rope_neox(p("iqn"), QSA_D, nt * QSA_H, QSA_H, c.n_rot, if self.mrope { self.mrope_buf.addr() } else { rope }, c.rope_base)?,
                            }
                            g.qsa_select(p("iqn"), a.pool[self.cur].addr(), b.score.addr(), b.sel.addr(), 0, step, 0, nt, b.nbs, b.top, b.sst, 0, kw, il < c.n_layer && self.qsa_par(nt))?;
                            (b.sel.addr(), b.sst)
                        }
                        _ => (0, 0),
                    };
                    // Paged: this layer's attended non-resident pages stream into the shared ring slot here, and its page
                    // table uploads to its own buffer; the paged store then writes the ubatch's cells through it. A QSA
                    // layer attends its selected cells (read back from the device: rows of [count, cells ...], a
                    // negative count a dense row); a dense layer attends every cell so far. The window tail attends
                    // with them, and the written cells always do (their page is resident from the ubatch's placement).
                    if paged {
                        // The MTP head's KV history is the commit order of the generated tokens — its own position
                        // base (`h.pos`), not the main model's `pos`; its placement, table and store size to that.
                        // Model layers use `self.pos`.
                        let pos0 = if il >= c.n_layer { kv_pos.unwrap_or_else(|| self.mtp.as_ref().map_or(self.pos, |h| h.pos)) } else { self.pos };
                        let n_kv = pos0 + nt;
                        let mut attended: Vec<usize> = Vec::new();
                        if sel != 0 {
                            let mut raw = vec![0u8; 4 * nt * sst];
                            self.gpu.dtoh(&self.qsa.as_ref().unwrap().sel, 0, &mut raw)?;
                            let dense = (0..nt).any(|r| {
                                let c = i32::from_le_bytes(raw[4 * r * sst..4 * r * sst + 4].try_into().unwrap());
                                c < 0
                            });
                            if dense {
                                attended.extend(0..n_kv);
                            } else {
                                for r in 0..nt {
                                    let base = 4 * r * sst;
                                    let c = i32::from_le_bytes(raw[base..base + 4].try_into().unwrap()).max(0) as usize;
                                    for i in 0..c.min(sst - 1) {
                                        let cell = i32::from_le_bytes(raw[base + 4 + 4 * i..base + 8 + 4 * i].try_into().unwrap());
                                        if cell >= 0 && (cell as usize) < n_kv { attended.push(cell as usize); }
                                    }
                                }
                            }
                        } else if il >= c.n_layer {
                            // The head's dense causal attention (it carries no QSA selection): one representative cell
                            // per page — pages are what stream, and scanning the whole context cell by cell would be
                            // O(ctx) host work per token that the head's small runs do not need.
                            attended.extend((0..n_kv.div_ceil(page_size)).map(|p| p * page_size));
                        } else {
                            attended.extend(0..n_kv);
                        }
                        attended.extend(pos0..pos0 + nt);
                        if win > 0 { attended.extend(n_kv.saturating_sub(win)..n_kv); }
                        self.paged_table_for(pl, &attended, n_kv)?;
                        g.kv_store_paged(p("k"), p("v"), pool_k, pool_v, table, kv, nt, step, hd, page_size)?;
                    }
                    let out_gemm = vg && (nh * hd) % 64 == 0;
                    let host = sel == 0 && sink_addr == 0 && win == 0 && il < c.n_layer && crate::host_attn::on_host(il)
                        && g.attn_host(p("q"), &kc[self.cur], &vc[self.cur], if c.q_gate { p("qg") } else { 0 }, p("att"), step, nh, nkv, hd, 1.0 / (hd as f32).sqrt(), nt)?;
                    let attq = if !host && decode_needs_attq(g.gemv_input(o.ty), o.ty, g.name(), out_gemm, dense.is_some()) { p("attq") } else { 0 };
                    let aq = if host { 0 } else if paged {
                        g.attn_decode_q_paged(p("q"), pool_k, pool_v, ring_k, ring_v, table, if c.q_gate { p("qg") } else { 0 }, p("att"), p("attp"), step, nh, nkv, hd,
                            1.0 / (hd as f32).sqrt(), gq, nt, page_size, attq, sel, sst, sink_addr, win)?
                    } else { g.attn_decode_q(p("q"), kc[self.cur].addr(), vc[self.cur].addr(), if c.q_gate { p("qg") } else { 0 }, p("att"), p("attp"), step, nh, nkv, hd,
                                             1.0 / (hd as f32).sqrt(), gq, nt, attq, sel, sst, sink_addr, win)? };
                    if out_gemm {
                        g.gemm_dense(o, nt, p("att"), nh * hd, p("mix"), ne, 0)?;
                    } else if aq != 0 {
                        g.gemvq(o, p("att"), nh * hd, aq, p("mix"), ne, nt)?;
                    } else {
                        mv(o, rot("att", nh * hd, 0)?, nh * hd, "mix", ne)?;
                    }
                    }
                }
            }
            let post_hq = match &l.ffn {
                _ if dense.is_some() => 0,
                Ffn::Dense { down, .. } if vg && ne % 64 == 0 && down.cols % 64 == 0 => 0,
                Ffn::Dense { gate, up, .. } if g.gemv_input(gate.ty) != crate::backend::GemvInput::Q8_32
                    && g.gemv_input(up.ty) != crate::backend::GemvInput::Q8_32 => 0,
                Ffn::Moe { router, shared, .. } => {
                    let need_r = g.gemv_input(router.ty) == crate::backend::GemvInput::Q8_32;
                    let need_s = shared.as_ref().is_some_and(|s| {
                        g.gemv_input(s.gate.ty) == crate::backend::GemvInput::Q8_32
                            || g.gemv_input(s.up.ty) == crate::backend::GemvInput::Q8_32
                            || s.gate_inp.as_ref().is_some_and(|gi| g.gemv_input(gi.ty) == crate::backend::GemvInput::Q8_32)
                    });
                    let need_e = self.cache.as_ref().and_then(|c| c.layer(il)).is_some_and(|lx| {
                        g.gemv_input(lx.mats[0].ty) == crate::backend::GemvInput::Q8_32
                            || g.gemv_input(lx.mats[1].ty) == crate::backend::GemvInput::Q8_32
                    });
                    if need_r || need_s || need_e { p("hq") } else { 0 }
                }
                _ => p("hq"),
            };
            if let Some((_, mhc_a, mhc_f)) = &l.mhc {
                let s = c.mhc_streams;
                let d = s * ne;
                let code_a = 0x100 | s | (mhc_a.out_dim << 16);
                g.hc_write(p("mr"), p("mix"), mhc_a.buf.addr(), ne, code_a, nt, false)?;
                let ones = self.mhc_ones.as_ref().unwrap().addr();
                g.rms_norm(p("mr"), d, ones, p("xn"), d, d, nt, 1e-6)?;
                self.mv(&mhc_f.weight, p("xn"), d, mhc_f.buf.addr() + 128, mhc_f.out_dim, nt)?;
                let code_f = 0x100 | s | (mhc_f.out_dim << 16);
                g.hc_mix(p("mr"), mhc_f.buf.addr(), p("h"), ne, code_f, nt)?;
                g.rms_norm_q(p("h"), ne, l.post_norm.as_ref().unwrap().ptr, p("h"), ne, ne, nt, eps, post_hq, 0)?;
            } else {
                match (&l.post_norm, &l.hc) {
                    (Some(pn), _) => g.rms_norm_q(x, ne, pn.ptr, p("h"), ne, ne, nt, eps, post_hq, p("mix"))?,
                    (None, Some(hc)) => self.hc_read(&hc[1], x, nt, &ha, Some((p("mix"), false)))?,
                    _ => unreachable!(),
                }
            }
            rot_h()?;
        }
        {
            match &l.ffn {
                Ffn::Dense { gate, up, down } => {
                    debug_assert!(!resume);
                    if vg && ne % 64 == 0 && down.cols % 64 == 0 {
                        g.gemm_dense(gate, nt, p("h"), ne, p("ge"), down.cols, 0)?;
                        g.gemm_dense(up, nt, p("h"), ne, p("ge"), down.cols, 1 | crate::backend::SAME_X)?;
                        g.gemm_dense(down, nt, p("ge"), down.cols, p("ye"), ne, 0)?;
                    } else {
                        g.batch(&mut || mv2(gate, up, "ge", "ue"))?;
                        if let Some((s, r)) = dense {
                            g.hadamard(p("ge"), p("ue"), s[1].addr(), 0, p("ge"), down.cols, r.block, nt)?;
                            self.mv(down, p("ge"), down.cols, p("ye"), ne, nt)?;
                        } else {
                            let q = sw(down.ty, "ge", "ue", down.cols, nt, "ffq")?;
                            if q != 0 && down.adapter.is_some() { g.swiglu(p("ge"), p("ue"), nt * down.cols)?; }  // its step reads x itself
                            g.gemvq(down, p("ge"), down.cols, q, p("ye"), ne, nt)?;
                        }
                    }
                    if let Some((mk, _, mhc_f)) = &l.mhc {
                        let leave_bit = if mk & 2 != 0 { 0x200 } else { 0 };
                        let code_f = 0x100 | leave_bit | c.mhc_streams | (mhc_f.out_dim << 16);
                        g.hc_write(p("mr"), p("ye"), mhc_f.buf.addr(), ne, code_f, nt, false)?;
                        if mk & 2 != 0 {
                            g.dtod(&self.bufs["ye"], 0, &self.x, 0, 4 * nt * ne)?;
                        }
                        return Ok(0);
                    }
                    if l.hc.is_some() {
                        g.hc_write(x, p("ye"), p("inj"), ne, c.hc_n, nt, false)?;
                        return Ok(0);
                    }
                    return Ok(p("ye"));
                }
                Ffn::Moe { router, shared, bias } => {
                    let k = c.n_expert_used;
                    let kt = nt * k;
                    let ids = self.ids.addr();
                    let cache = self.cache.as_ref().unwrap();
                    anyhow::ensure!(!cache.poisoned(), "expert cache is poisoned; cannot run MoE forward");
                    let lx = cache.layer(il).unwrap();
                    let [mg, mu, md] = lx.mats;
                    let [(wg, sg), (wu, su), (wd, sd)] = cache.mat_addrs(lx);
                    let slots = self.slots.addr();
                    let (mut sq, mut dq) = (0, 0);
                    let w = worker.unwrap();
                    // Fully resident layer (and the backend takes a null mailbox): no CPU part, so `mb = 0` makes the
                    // kernels skip every mailbox store and the combine never waits (R2). Vulkan reads the mailbox
                    // unconditionally, so `moe_mailbox_optional` keeps its behaviour unchanged.
                    let fast = cache.layer_fully_resident(il) && g.moe_mailbox_optional();
                    let explicit_handoff = !fast && g.moe_explicit_handoff();
                    debug_assert!(!fast || (0..c.n_expert).all(|e| cache.slot(il, e) >= 0),
                        "the fast path needs every expert of layer {il} in VRAM");
                    let mb = if fast { 0 } else { w.mb(il) };
                    if !fast { self.mailbox_writes.set(self.mailbox_writes.get() + 1); }
                    // The previous token's routing of this layer, for the next token's prefetch (R3a).
                    let pid = self.pids.as_ref().map_or(0, |b| b.addr() + (4 * k * il) as u64);
                    // Resuming: what the skipped part left (the swiglu_q of Vulkan, the only backend that resumes).
                    if resume { dq = if g.gemv_input(md.ty) != crate::backend::GemvInput::Q8_32 { 0 } else { p("ffq") }; }
                    // Gyro files: the routed experts read the rotated h ("hr") and the rotated SwiGLU output, both as
                    // floats (`config::Hadamard`). The CPU worker rotates the plain h of the mailbox itself.
                    let rot = self.hada.as_ref().zip(c.hadamard.as_ref());
                    let hx = if rot.is_some() { p("hr") } else { p("h") };
                    let swd = || match rot {
                        Some((s, r)) => g.hadamard(p("ge"), p("ue"), s[1].addr(), 0, p("ge"), c.n_ff_exp, r.block, kt).map(|_| 0),
                        None => sw(md.ty, "ge", "ue", c.n_ff_exp, kt, "ffq"),
                    };
                    // The host share needs the CPU part (a mailbox) and a backend that is not resuming.
                    let hs = self.host_exp.as_ref().filter(|_| !fast && !resume && rot.is_none())
                        .and_then(|h| h.layers.get(il).copied().flatten().map(|l| (h.hid.addr(), h.hmin, l)));
                    let (hid, hmin) = hs.map_or((0, 0), |(a, n, _)| (a, n));
                    // Prefetch the next layer's predicted experts while this layer runs (knob off by default).
                    if !resume { self.prefetch_next(il, &**g, cache, k)?; }
                    // The shared expert's GEMVs and swiglu share batches with the routed ones.
                    let sh_gemm = vg && ne % 64 == 0 && shared.as_ref().is_some_and(|s| s.gate.cols % 64 == 0 && s.down.cols % 64 == 0);
                    if !resume {
                    if sh_gemm {
                        let s = shared.as_ref().unwrap();
                        g.gemm_dense(&s.gate, nt, p("h"), ne, p("shg"), c.n_ff_shexp, 0)?;
                        g.batch(&mut || {
                            if let Some(gi) = &s.gate_inp { mv2(router, gi, "rl", "sg")?; } else { mv(router, "h", ne, "rl", c.n_expert)?; }
                            g.gemm_dense(&s.up, nt, p("h"), ne, p("shg"), c.n_ff_shexp, 1 | crate::backend::SAME_X)
                        })?;
                    } else {
                        g.batch(&mut || {
                            if let Some(s) = shared {
                                if let Some(gi) = &s.gate_inp { mv2(router, gi, "rl", "sg")?; } else { mv(router, "h", ne, "rl", c.n_expert)?; }
                                // With a CPU part the shared expert waits for the route below.
                                if fast { mv2(&s.gate, &s.up, "shg", "shu")?; }
                            } else { mv(router, "h", ne, "rl", c.n_expert)?; }
                            Ok(())
                        })?;
                    }
                    let route = || match bias {
                        Some(bias) => g.minicpm5_moe_route(p("rl"), bias.ptr, c.n_expert, k, c.expert_weights_scale, lx.table_dev.addr(), ids, p("wts"), slots, p("wh"), p("h"), mb, ne, w.layout().h(), step, nt, pid, hid, hmin),
                        None => g.moe_route(p("rl"), c.n_expert, k, c.expert_weights_scale, lx.table_dev.addr(), ids, p("wts"), slots, p("wh"), p("h"), mb, ne, w.layout().h(), step, nt, pid, c.router_sigmoid, hid, hmin),
                    };
                    // With a CPU part the route (which raises the worker's request) goes right after the router, so the
                    // shared expert's gate/up and the rotation run while the CPU computes its experts: Qwen3.8-Flash-Next
                    // Gyro decode 33.6 -> 33.9 tok/s (6 alternated runs, all 6 won).
                    if !fast {
                        if explicit_handoff { w.check_route_idle()?; }
                        route()?;
                        if explicit_handoff {
                            // Submit `moe_route` asynchronously (with its HOST_READ barrier) and publish its
                            // timeline token so `CpuWorker` waits on `vkWaitSemaphores` before reading `BAR`.
                            let sig = g.kick_signal()?.ok_or_else(|| anyhow::anyhow!("missing route completion signal"))?;
                            w.publish_route(il, sig)?;
                        }
                        if !sh_gemm && let Some(s) = shared { mv2(&s.gate, &s.up, "shg", "shu")?; }
                    }
                    // ponytail: a launch of its own; it fits the router's batch if it shows in the decode profile.
                    if let Some((s, r)) = rot { g.hadamard(p("h"), 0, s[0].addr(), 0, hx, ne, r.block, nt)?; }
                    if fast { route()?; }
                    // A backend whose batch runs in order (HIP) does the routed and the shared SwiGLU in one launch.
                    let sw2 = !sh_gemm && rot.is_none() && !g.batch_overlaps()
                        && g.gemv_input(md.ty) == crate::backend::GemvInput::Q8_32
                        && c.n_ff_exp % 32 == 0 && c.n_ff_shexp % 32 == 0
                        && shared.as_ref().is_some_and(|s| g.gemv_input(s.down.ty) == crate::backend::GemvInput::Q8_32);
                    let mut gu_fused = false;
                    g.batch(&mut || {
                        let mg_hq = if g.gemv_input(mg.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
                        let mu_hq = if g.gemv_input(mu.ty) == crate::backend::GemvInput::Q8_32 { p("hq") } else { 0 };
                        if mg.ty == mu.ty && (mg.rows, mg.cols) == (mu.rows, mu.cols) {
                            if !cache.indirect() && hs.is_none() && rot.is_none() && mg_hq == 0 && g.gemv_input(md.ty) == crate::backend::GemvInput::F32
                                && g.moe_gate_up_swiglu(mg.ty, mg.rows, mg.cols, wg, wu, sg, slots, kt, hx, ne, k, p("ge"))?
                            {
                                gu_fused = true;
                            } else {
                                let w2 = if cache.indirect() { (mu.off as i64) - (mg.off as i64) } else { wu.wrapping_sub(wg) as i64 };
                                let pair = (w2, p("ue") as i64 - p("ge") as i64);
                                g.moe_gemv(mg.ty, mg.rows, mg.cols, wg, sg, slots, kt, hx, ne, k, p("ge"), Some(pair), mg_hq)?;
                            }
                        } else {
                            g.moe_gemv(mg.ty, mg.rows, mg.cols, wg, sg, slots, kt, hx, ne, k, p("ge"), None, mg_hq)?;
                            g.moe_gemv(mu.ty, mu.rows, mu.cols, wu, su, slots, kt, hx, ne, k, p("ue"), None, mu_hq)?;
                        }
                        // The host share's gate and up beside the cached experts' (the other stream), in few blocks: its
                        // blocks wait on PCIe, and in the usual launch shape they held the SMs the cached GEMVs needed.
                        if let Some((hid, _, hl)) = hs {
                            g.moe_gemv_blocks(mg.ty, mg.rows, mg.cols, hl.gate, hl.stride_gu, hid, kt, hx, ne, k, p("ge"), Some((hl.up_off, p("ue") as i64 - p("ge") as i64)), p("hq"), HOST_BLOCKS)?;
                        }
                        if !sh_gemm && (!sw2 || gu_fused) {
                            if let Some(s) = shared { sq = sw(s.down.ty, "shg", "shu", c.n_ff_shexp, nt, "shq")?; }
                        }
                        Ok(())
                    })?;
                    if sw2 && !gu_fused {
                        if g.swiglu_q2((p("ge"), p("ue"), c.n_ff_exp, kt, p("ffq")), (p("shg"), p("shu"), c.n_ff_shexp, nt, p("shq")))? {
                            (dq, sq) = (p("ffq"), p("shq"));
                        } else {
                            if let Some(s) = shared { sq = sw(s.down.ty, "shg", "shu", c.n_ff_shexp, nt, "shq")?; }
                            dq = swd()?;
                        }
                    }
                    // The step of the down's adapter reads x itself, which a quantized SwiGLU leaves out.
                    if sq != 0 && shared.as_ref().is_some_and(|s| s.down.adapter.is_some()) { g.swiglu(p("shg"), p("shu"), nt * c.n_ff_shexp)?; }
                    if sh_gemm {
                        let s = shared.as_ref().unwrap();
                        g.gemm_dense(&s.down, nt, p("shg"), c.n_ff_shexp, p("shy"), ne, 0)?;
                        if !gu_fused { dq = swd()?; }
                    } else {
                        g.batch(&mut || {
                            if !sw2 && !gu_fused { dq = swd()?; }
                            if let Some(s) = shared { g.gemvq(&s.down, p("shg"), c.n_ff_shexp, sq, p("shy"), ne, nt)?; }
                            Ok(())
                        })?;
                    }
                    }
                    let (sh, sg) = match shared { Some(s) => (p("shy"), if s.gate_inp.is_some() { p("sg") } else { 0 }), None => (0, 0) };
                    // Hyper-connections: the FFN output collects in "mo" (zero) and goes to the streams from there.
                    let fx = if l.hc.is_some() { p("mo") } else { x };
                    if let Some((hid, _, hl)) = hs {
                        g.moe_gemv_blocks(md.ty, md.rows, md.cols, hl.down, hl.stride_d, hid, kt, p("ge"), md.cols, 1, p("ye"), None, dq, HOST_BLOCKS)?;
                    }
                    let combine_mb = if explicit_handoff { 0 } else { mb };
                    if self.dense_pf.is_some() && combine_mb != 0 && nt <= 4 {
                        // `moe_down_combine`'s two halves (the trait default, which HIP uses), with the prefetch between
                        // them: the resident experts' down GEMV stays ahead of it and overlaps the CPU worker.
                        g.moe_gemv(md.ty, md.rows, md.cols, wd, sd, slots, kt, p("ge"), md.cols, 1, p("ye"), None, dq)?;
                        self.dense_prefetch_next(il, &**g, combine_mb, slots, kt, step)?;
                        g.moe_combine(fx, p("ye"), p("wh"), k, sh, sg, combine_mb, w.layout().y(), step, slots, md.rows, nt)?;
                    } else {
                        g.moe_down_combine(md.ty, md.rows, md.cols, wd, sd, slots, k, p("ge"), p("ye"), dq,
                                            fx, p("wh"), sh, sg, combine_mb, w.layout().y(), step, nt)?;
                    }
                    if explicit_handoff {
                        // Submit GPU-resident gate/up/down/combine work to overlap with `CpuWorker`, then wait
                        // only for missed CPU expert results before accumulating into `fx`.
                        // Phase separation is architecturally inspired by `Engine::moe()` / `Engine::moe_add()`
                        // by `@VecSzn` in `https://github.com/simplexai-labs/PolyStrata` (commit `1be15a41`,
                        // PR #357); no PolyStrata source code is reused.
                        g.kick()?;
                        let mut route_scratch = self.handoff_route_scratch.borrow_mut();
                        let mut cpu_y = self.handoff_cpu_y.borrow_mut();
                        if w.read_missed_y(il, nt, &mut route_scratch, &mut cpu_y)? {
                            g.put(&cpu_y, &self.bufs["ye"], 0)?;
                            g.add(fx, p("ye"), nt * ne)?;
                        }
                    }
                    // The CPU worker adds the deltas of its experts (slot -1); these are the resident ones.
                    for d in self.lora_down.get(&il).into_iter().flatten().filter(|_| !self.lora_host_deltas) {
                        let tmp = self.lora_tmp.as_ref().unwrap().addr();
                        g.lora_rows(d.a.addr(), d.b.addr(), d.rank, c.n_ff_exp, ne, d.nexp, p("ge"), dq, kt, ids, slots, p("wts"), d.mult, tmp, k, fx)?;
                    }
                    if self.lora_host_deltas {
                        let use_ge = dq == 0;
                        let (res_buf, res_off) = if l.hc.is_some() { (&self.bufs["mo"], 0) } else { (x_buf, x_off) };
                        self.apply_lora_gpu_down(il, nt, k, c.n_ff_exp, c.n_embd, res_buf, res_off, use_ge)?;
                    }
                    // Deferred into the next layer's hc_read, where it runs fused with the norm (`hc_defer`).
                    if l.hc.is_some() {
                        if self.hc_defer.get() { self.hc_pend.set(p("mo")); } else { g.hc_write(x, p("mo"), p("inj"), ne, c.hc_n, nt, true)?; }
                    }
                }
            }
        }
        Ok(0)
    }

    /// Whether this part's experts are all in VRAM and the backend takes `mb = 0`: no worker request, no mailbox
    /// write or read, no `record`, no `adapt` (issue #34 R2). Recomputed on every call (after the load and after every
    /// `adapt`), so the flag can never disagree with the placement tables.
    pub fn expert_fast_path(&self) -> bool {
        self.cache.as_ref().is_some_and(|c| c.fully_resident()) && self.gpu.moe_mailbox_optional()
    }

    /// Serve policy: keep the reply's hot experts and routing counts across prompts (see `keep_decode_set`). `serve` turns it on;
    /// a split model's other parts follow through `next`.
    pub fn set_decode_only(&mut self, on: bool) {
        self.keep_decode_set = on;
        // Fewer swaps than a benchmark run while an upload is a host copy that may fault pages in: there 64 swaps every
        // 8 tokens spend more on uploads and page-cache churn than the extra hits return. Locked pages do not fault, and
        // the default cadence decodes faster.
        if !self.m.w.g.experts_locked() {
            if std::env::var_os("STRATA_ADAPT_EVERY").is_none() { self.adapt_every = 16; }
            if std::env::var_os("STRATA_ADAPT_SWAPS").is_none() { self.adapt_swaps = 16; }
        }
        if let Some(n) = self.next.as_mut() { n.set_decode_only(on); }
    }

    /// The worker sequence number to publish in `step_buf`: 0 on the fast path, where the GPU asks the worker nothing.
    fn begin_seq(&mut self) -> u32 {
        let fast = self.expert_fast_path();
        if fast {
            return 0;
        }
        let Some(w) = self.worker.as_mut() else { return 0; };
        if let Some(cache) = self.cache.as_ref().filter(|_| self.gpu.moe_mailbox_optional()) {
            let active: Vec<usize> = (self.first..self.first + self.layers.len())
                .filter(|&il| cache.layer(il).is_some() && !cache.layer_fully_resident(il))
                .collect();
            if active.is_empty() {
                return 0;
            }
            return w.begin_layers(active);
        }
        w.begin()
    }

    /// Bytes of routed-expert weights one decode token reads from this part (0: no expert cache).
    pub fn expert_bytes_per_token(&self) -> usize {
        self.cache.as_ref().map_or(0, |c| c.token_bytes(self.m.cfg.n_expert_used))
    }

    /// Hint the next MoE layer's predicted experts into L2 (their routing of the previous token: `pids`) while this
    /// layer runs. R3a, `STRATA_MOE_PREFETCH=1` only (`pids` is None otherwise), a hint with no correctness role.
    fn prefetch_next(&self, il: usize, g: &dyn Backend, cache: &ExpertCache, k: usize) -> anyhow::Result<()> {
        let Some(pids) = &self.pids else { return Ok(()) };
        let last = self.first + self.layers.len();
        let Some(nil) = (il + 1..last).find(|&j| cache.layer(j).is_some()) else { return Ok(()) };
        let Some((table, base, stride, bytes)) = cache.prefetch_geom(nil) else { return Ok(()) };
        g.moe_prefetch(pids.addr() + (4 * k * nil) as u64, k, table, base, stride, bytes)
    }

    /// Read the next layer's dense weights into cache while the combine of layer `il` may wait for the CPU worker
    /// (`STRATA_DENSE_PREFETCH`; `dense_pf` is None otherwise). A hint with no correctness role.
    fn dense_prefetch_next(&self, il: usize, g: &dyn Backend, mb: u64, slots: u64, kt: usize, step: u64) -> anyhow::Result<()> {
        let Some(d) = &self.dense_pf else { return Ok(()) };
        let nx = il + 1 - self.first;
        let Some(&n) = d.n.get(nx).filter(|&&n| n > 0) else { return Ok(()) };
        g.dense_prefetch(mb, slots, kt, step, d.table.addr() + (16 * DENSE_PF_MAX * nx) as u64, n)
    }

    /// Advance the position and update expert statistics and placement after a token.
    fn apply_lora_gpu_down(&self, il: usize, nt: usize, k: usize, ff: usize, ne: usize, res_buf: &Buf, res_off: usize, use_ge: bool) -> anyhow::Result<()> {
        if !self.lora_applied.borrow_mut().insert(il) { return Ok(()); }
        let name = format!("blk.{il}.ffn_down_exps.weight");
        let mut adapters: Vec<(f32, f32, &crate::model::LoraEntry)> = Vec::new();
        for lora in &self.m.loras {
            if let Some(e) = lora.entries.get(&name) {
                adapters.push((lora.scale, lora.alpha, e));
            }
        }
        if adapters.is_empty() { return Ok(()); }
        let kt = nt * k;
        let slots = self.gpu.get::<i32>(&self.slots, 0, kt)?;
        let ids = self.gpu.get::<i32>(&self.ids, 0, kt)?;
        let wts = self.gpu.get::<f32>(&self.bufs["wts"], 0, kt)?;
        // activation: float (ge, post-swiglu) for float weights; dequantized ffq (Q8) for quantized
        let mut acts = vec![0f32; kt * ff];
        if use_ge {
            let ge = self.gpu.get::<f32>(&self.bufs["ge"], 0, kt * ff)?;
            acts.copy_from_slice(&ge);
            // The delta reads the plain SwiGLU output, "ge" holds the rotated one.
            if let Some(r) = &self.m.cfg.hadamard { for a in acts.chunks_exact_mut(ff) { r.unrotate(a); } }
        } else {
            let quant_bytes = kt * ff;
            let quant_words = quant_bytes / 4;
            let scale_words = kt * (ff / 32);
            let packed = self.gpu.get::<f32>(&self.bufs["ffq"], 0, quant_words + scale_words)?;
            // quantized region: first quant_words f32s hold int8 bytes; scales follow
            let mut bytes = vec![0u8; quant_bytes];
            for w in 0..quant_words {
                let v = packed[w].to_bits();
                bytes[w*4] = (v & 0xff) as u8;
                bytes[w*4+1] = ((v >> 8) & 0xff) as u8;
                bytes[w*4+2] = ((v >> 16) & 0xff) as u8;
                bytes[w*4+3] = ((v >> 24) & 0xff) as u8;
            }
            let scales = &packed[quant_words..quant_words + scale_words];
            for slot in 0..kt {
                for blk in 0..(ff / 32) {
                    let scale = scales[slot * (ff / 32) + blk];
                    for i in 0..32 {
                        let byte = bytes[slot * ff + blk * 32 + i] as i8;
                        acts[slot * ff + blk * 32 + i] = byte as f32 * scale;
                    }
                }
            }
        }
        let mut residual = self.gpu.get::<f32>(res_buf, res_off, nt * ne)?;
        for t in 0..nt {
            for j in 0..k {
                let slot = t * k + j;
                if slots[slot] < 0 { continue; }
                let expert_id = ids[slot] as usize;
                let w = wts[slot];
                let act = &acts[slot * ff..(slot + 1) * ff];
                for (scale, alpha, entry) in &adapters {
                    let ei = if entry.n_expert == 1 { 0 } else { expert_id };
                    if ei >= entry.n_expert && entry.n_expert > 1 { continue; }
                    let a = &entry.a[ei];
                    let b = &entry.b[ei];
                    let rank = entry.rank;
                    let in_dim = entry.in_dim;
                    let out_dim = entry.out_dim;
                    let mult = if *alpha > 0.0 { *scale * *alpha / rank as f32 } else { *scale };
                    for o in 0..out_dim {
                        let mut s = 0f32;
                        for r in 0..rank {
                            let mut dot = 0f32;
                            for i in 0..in_dim {
                                dot += a[r * in_dim + i] * act[i];
                            }
                            s += b[o * rank + r] * dot;
                        }
                        residual[t * ne + o] += w * mult * s;
                    }
                }
            }
        }
        self.gpu.put(&residual, res_buf, res_off)?;
        Ok(())
    }

    fn after_forward(&mut self, nt: usize) -> anyhow::Result<()> {
        self.pos += nt;
        if let Some(df) = self.dflash.as_mut() {
            df.pend_ctx = nt;
        }
        self.after_experts(nt, self.pos)?;
        if let Some(n) = self.next.as_mut() {
            n.adapt_every = self.adapt_every;
            n.adapt_swaps = self.adapt_swaps;
            n.keep_decode_set = self.keep_decode_set;
            n.after_forward(nt)?;
        }
        Ok(())
    }

    /// Expert statistics after a forward of `nt` tokens, and the placement update every `adapt_every` tokens of
    /// `count`.
    fn after_experts(&mut self, nt: usize, count: usize) -> anyhow::Result<()> {
        self.tokens += nt;
        let fast = self.expert_fast_path();
        let k = self.m.cfg.n_expert_used;
        if let (Some(cache), Some(w)) = (self.cache.as_mut(), self.worker.as_ref()) {
            for il in self.first..self.first + self.layers.len() {
                if cache.layer(il).is_none() { continue; }
                // Fast path: every routed expert of the layer is resident by construction, so each token reads k
                // hits and the mailbox is not touched. Reading it back to learn that would cost what R2 removes.
                if fast || (cache.layer_fully_resident(il) && self.gpu.moe_mailbox_optional()) {
                    self.hits += k * nt;
                    continue;
                }
                let r = w.routing(il);
                self.mailbox_reads.set(self.mailbox_reads.get() + 1);
                let (hits, misses) = tally(&r);
                self.hits += hits;
                self.misses += misses;
                debug_assert!(misses == 0 || !cache.fully_resident(), "a missed expert in a fully resident cache");
                cache.record(il, &r.iter().map(|x| x.0).collect::<Vec<_>>());
            }
            self.cpu_time = w.busy();
            // No swap can be beneficial with no miss: `adapt` would only scan all 10240 entries (R2).
            if !fast && self.adapt_every > 0 && (count - nt) / self.adapt_every < count / self.adapt_every {
                finish_cache_update(&*self.gpu, cache.adapt(self.m, &*self.gpu, self.adapt_swaps))?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        adaptive_draft_len, adaptive_pause_after_miss, dflash_gate_max, graded_draft_len, parse_mtp_adapt_thresh, DraftGate, GpuModel,
        split_ends, split_shares, tally, KV_START,
    };
    use crate::backend::GpuTensor;
    use crate::gguf::Gguf;
    use crate::model::Model;
    use crate::quant::GgmlType;

    #[test]
    fn decode_attq_follows_projection_input() {
        use crate::backend::GemvInput::{F32, Q8_32};
        for backend in ["cuda", "hip", "vulkan", "metal"] {
            for ty in [GgmlType::F32, GgmlType::F16, GgmlType::MXFP8] {
                assert!(!super::decode_needs_attq(F32, ty, backend, false, false));
            }
            for ty in [GgmlType::Q4K, GgmlType::Q8_0] {
                assert!(super::decode_needs_attq(Q8_32, ty, backend, false, false));
                // A backend can consume float activations even for integer weights.
                assert!(!super::decode_needs_attq(F32, ty, backend, false, false));
            }
            assert_eq!(super::decode_needs_attq(F32, GgmlType::BF16, backend, false, false), backend == "cuda");
        }
    }

    #[test]
    fn decode_attq_stays_off_for_gemm_and_rotation() {
        use crate::backend::GemvInput::{F32, Q8_32};
        for (input, ty) in [(Q8_32, GgmlType::Q4K), (F32, GgmlType::BF16)] {
            assert!(!super::decode_needs_attq(input, ty, "cuda", true, false));
            assert!(!super::decode_needs_attq(input, ty, "cuda", false, true));
        }
    }

    /// A registration thread that the system refuses (on Linux here for its stack) leaves none behind and no error; one that starts is
    /// told to stop and joined on drop.
    #[test]
    fn a_registration_thread_that_does_not_start_is_no_error() {
        use std::sync::{Arc, atomic::{AtomicBool, Ordering::Relaxed}};
        // Elsewhere such a stack may end the process instead.
        #[cfg(target_os = "linux")]
        {
            let refused = std::thread::Builder::new().stack_size(1 << 60).spawn(|| ());
            assert!(refused.is_err());
            assert!(super::ExpertRegistration::started(Arc::new(AtomicBool::new(false)), refused).is_none());
        }
        assert!(super::ExpertRegistration::started(Arc::new(AtomicBool::new(false)), Err(std::io::ErrorKind::OutOfMemory.into())).is_none());
        let (stop, ended) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicBool::new(false)));
        let (halt, end) = (stop.clone(), ended.clone());
        let thread = std::thread::Builder::new().spawn(move || { while !halt.load(Relaxed) { std::thread::yield_now(); } end.store(true, Relaxed); });
        drop(super::ExpertRegistration::started(stop, thread).expect("started"));
        assert!(ended.load(Relaxed));
    }

    /// Expert tensors that share pages, on a card that takes each page once and whole (HIP): every byte is registered. A card that takes
    /// tensors (CUDA) gets them as they are.
    #[test]
    fn neighbouring_expert_tensors_are_all_registered() {
        const PAGE: usize = 4096;
        let v = vec![0u8; 12 * PAGE];
        let at = v.as_ptr().align_offset(PAGE);
        let t = |off: usize, n: usize| &v[at + off..at + off + n];
        // Layer 0's three tensors side by side, layer 1's in the last page of them, layer 2's apart.
        let pages = [(0, t(100, 5000)), (0, t(5100, 5000)), (0, t(10100, 5000)), (1, t(15100, 1000)), (2, t(6 * PAGE + 32, PAGE))];
        let be = crate::expert_cache::tests::StubPin::new(|_| Ok(true), vec![]);
        super::register_at_load(&be, &pages, "");
        let got = be.pinned.lock().unwrap().clone();
        let mut taken = std::collections::HashSet::new();
        for &(s, n) in &got { for p in s / PAGE..(s + n).div_ceil(PAGE) { assert!(taken.insert(p), "page {p:#x} registered twice"); } }
        for (il, d) in pages { let a = d.as_ptr() as usize; assert!(got.iter().any(|&(s, n)| s <= a && a + d.len() <= s + n), "a tensor of layer {il} is not registered"); }
    }

    /// PLE tiled in slices (`STRATA_PLE_TILE`) gives the bits of the untiled block on the same input, and the conv
    /// ring state carries across the slice boundary.
    #[test]
    fn ple_tiled_matches_untiled_bits() {
        let dir = std::env::temp_dir().join(format!("strata_ple_tile_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let gg = Gguf::open(&path).unwrap();
        let mut m = Model::load(&gg).unwrap();
        m.cfg.hc_n = 4;
        m.cfg.hc_rank = 16;
        let c = &m.cfg;
        let (ne, hc) = (c.n_embd, c.hc_n);
        let d = hc * ne;
        let devs: Vec<Box<dyn crate::backend::Backend>> =
            [crate::hip::Gpu::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>),
             crate::cuda::Gpu::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>),
             crate::vulkan::Vk::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>)].into_iter().flatten().collect();
        if devs.is_empty() { eprintln!("SKIP: no GPU backend"); return; }
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
        let vals = |n: usize, seed: f32| -> Vec<f32> { (0..n).map(|i| (((i as f32 * 0.7548777 + seed).fract()) - 0.5) * 2.0).collect() };
        for gpu in devs {
            let g = gpu.as_ref();
            let mk = |ty: GgmlType, rows: usize, cols: usize, v: Vec<f32>| -> GpuTensor {
                let b = g.zeros::<f32>(v.len()).unwrap();
                g.put(&v, &b, 0).unwrap();
                GpuTensor::new(ty, rows, cols, b)
            };
            let pl = super::Ple {
                key: mk(GgmlType::F32, d, ne, vals(d * ne, 0.1)),
                value: mk(GgmlType::F32, ne, ne, vals(ne * ne, 0.2)),
                norm_key: mk(GgmlType::F32, d, 1, vals(d, 0.3).into_iter().map(|v| v + 1.0).collect()),
                norm_query: mk(GgmlType::F32, d, 1, vals(d, 0.4).into_iter().map(|v| v + 1.0).collect()),
                norm_conv: mk(GgmlType::F32, d, 1, vals(d, 0.5).into_iter().map(|v| v + 1.0).collect()),
                conv: mk(GgmlType::F32, d, 4, vals(d * 4, 0.6)),
            };
            let nt = 2048;
            let x0 = vals(nt * d, 0.7);
            let e0 = vals(nt * ne, 0.8);
            let run = |tile: usize| -> (Vec<f32>, Vec<f32>) {
                let xb = g.zeros::<f32>(nt * d).unwrap();
                let eb = g.zeros::<f32>(nt * ne).unwrap();
                g.put(&x0, &xb, 0).unwrap();
                g.put(&e0, &eb, 0).unwrap();
                let ring = g.zeros::<f32>(16 * d).unwrap();
                let ple_step = g.zeros::<i32>(2).unwrap();
                let pt = if tile == 0 { nt } else { tile.min(nt).max(1) };
                let mut off = 0usize;
                let mut take = |n: usize| { let o = off; off += n; o };
                let (xn, lo, hg, h, pk, pq, pg, pn, pv) = (take(d * nt), take(m.cfg.hc_rank * nt), take(d * nt), take(d * nt),
                    take(d * pt), take(d * pt), take(d * pt), take(d * pt), take(ne * pt));
                // Compare the shared prefill buffers with a reference using distinct storage.
                let (pg, pn) = if tile == 0 { (pg, pn) } else { (xn, pk) };
                let slab = g.zeros::<f32>(off).unwrap();
                let sb = slab.addr();
                let a = super::HcAt { xn: sb + 4 * xn as u64, xnq: 0, lo: sb + 4 * lo as u64, hg: sb + 4 * hg as u64, inj: 0,
                    h: sb + 4 * h as u64, hq: 0, emb: eb.addr(), pk: sb + 4 * pk as u64, pq: sb + 4 * pq as u64,
                    pg: sb + 4 * pg as u64, pn: sb + 4 * pn as u64, pv: sb + 4 * pv as u64, gemm: true };
                g.put(&[0i32, 0], &ple_step, 0).unwrap();
                super::ple_block(g, c, &pl, xb.addr(), eb.addr(), ring.addr(), ple_step.addr(), &ple_step, 0, nt, tile, &a).unwrap();
                (g.get::<f32>(&xb, 0, nt * d).unwrap(), g.get::<f32>(&ring, 0, 16 * d).unwrap())
            };
            let (xw, rw) = run(0);
            for tile in [nt, 1024usize, 333, 1] {
                let (xt, rt) = run(tile);
                assert!(bits(&xw) == bits(&xt), "PLE tiled in {tile} rows differs from the untiled block");
                assert!(bits(&rw) == bits(&rt), "PLE ring after tiling in {tile} rows differs");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn dflash_shortens_after_misses_and_recovers_within_cap() {
        let (mut block, mut streak) = (8, 0);
        for (accepted, expected) in [(0, 3), (2, 3), (0, 3), (0, 1), (1, 1), (0, 1), (1, 1), (1, 3)] {
            (block, streak) = super::dflash_probe(block, streak, accepted);
            assert_eq!((block - 1).min(3), expected);
        }
    }

    #[test]
    fn draft_head_excludes_saved_image_keys() {
        let ids = [4, 5, 6];
        assert!(!super::image_reuse_keys(&ids, 2, true).starts_with(&ids[..2]));
        assert!(super::image_reuse_keys(&ids, 2, false).starts_with(&ids[..2]));
    }

    /// A parked state's shape is its buffers, not how many tokens it holds: a KV copy holds one row per token of its
    /// own state, so the same layout parked at two lengths is one shape. A draft head set aside drops KV buffers, and
    /// a different row width or slot buffer length is another shape.
    #[test]
    fn parked_shape_is_the_buffers_not_the_token_count() {
        // `kv` is each copy's length in bytes, as `snapshot_saved` writes it (`one row per token`).
        let parked = |ids: usize, slot: &[usize], kv: &[usize]| super::Parked { ids: vec![0; ids], owner: 0, sys: false, cvec: false,
            parts: vec![super::PartCopy { ple_prev: [0, 0], slot: slot.iter().map(|&n| vec![0u8; n]).collect(),
                kv: kv.iter().map(|&n| vec![0u8; n]).collect() }] };
        let base = parked(10, &[4], &[80]);
        assert!(base.same_shape(&parked(20, &[4], &[160])), "the same row width at twice the tokens is one shape");
        assert!(!base.same_shape(&parked(10, &[4], &[80, 80])), "a KV buffer the head set aside changes the shape");
        assert!(!base.same_shape(&parked(10, &[4], &[160])), "a wider KV row is another shape");
        assert!(!base.same_shape(&parked(10, &[8], &[80])), "a longer slot buffer is another shape");
        assert!(!base.same_shape(&parked(20, &[4], &[85])), "a copy that is not a whole row has no width");
        assert!(!base.same_shape(&parked(0, &[4], &[])), "a state with no tokens is not a shape");
        assert!(!base.same_shape(&parked(0, &[], &[])), "neither is one compared with an empty other");
        // The widths are compared by dividing, so no product of two lengths can wrap into a false equality. Both
        // lengths are real allocations, so a wrap would need an allocation no machine has; the division is what keeps
        // that from being the reason the check holds.
    }

    #[test]
    fn cache_shrink_restores_on_setup_and_encoder_errors() {
        for setup_fails in [true, false] {
            let mut restored = false;
            let ready = if setup_fails { Err(anyhow::anyhow!("setup")) } else { Ok(()) };
            let result = super::after_cache_shrink::<()>(ready, || {
                assert!(!setup_fails);
                anyhow::bail!("encoder")
            }, || {
                restored = true;
                anyhow::bail!("restore")
            });
            assert!(restored);
            assert_eq!(result.unwrap_err().to_string(), if setup_fails { "setup" } else { "encoder" });
        }
    }

    /// Regression (Qwen3.8-27B, `--parallel 2`, `--kv q8`): a greedy decode past a slot's growing KV wrote the row at
    /// `pos` before reserving it. `verify_greedy` — the forward `step_greedy` runs — was the one forward of the model
    /// that did not call `kv_need`, so at `pos == cap` the KV store landed past the end of the buffer (the Vulkan
    /// "device is gone" of a lost device, one row past a full cache).
    #[test]
    fn greedy_step_grows_the_kv_cache() {
        let dir = std::env::temp_dir().join(format!("strata_kv_grow_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        if let Ok(bk) = crate::backend::open(None, 0) {
            // Two slots and a context past KV_START: each slot's KV starts small and grows on demand, as under
            // `--parallel` (`load_slots` is what serve uses then).
            let ctx = KV_START + 8;
            let mut gm = GpuModel::load_slots(&m, bk, ctx, 0, 0, 2).unwrap();
            let cap0 = *gm.kv_cap.first().expect("a slot's KV that grows on demand");
            assert!(cap0 <= ctx, "{} rows for a {ctx}-token slot", cap0);
            // Decode up to the last row the slot holds: the cache is exactly full, nothing grew yet.
            let mut t = 1u32;
            while gm.pos < cap0 { t = gm.step_greedy(t).unwrap(); }
            assert_eq!(gm.kv_cap[0], cap0, "growth before pos {cap0}");
            // The step that writes row `cap0`: without the reservation it stored past the buffer instead.
            t = gm.step_greedy(t).unwrap();
            assert_eq!(gm.pos, cap0 + 1);
            assert!(gm.kv_cap[0] > cap0, "step_greedy at pos {cap0} left the KV at {} rows", gm.kv_cap[0]);
            // Rows past the old end are filled in a grown cache, and the decode goes on over them.
            gm.step_greedy(t).unwrap();
            assert_eq!(gm.pos, cap0 + 2);
        } else {
            eprintln!("SKIP: no GPU backend");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The routed experts in host memory the GPU copies from (`--arena` on Vulkan) give every logit the bits of the
    /// mapped file: a model with a third of its experts in VRAM, with none, two and all of its nine expert tensors moved
    /// (host memory that runs out part way), and `--arena` as the engine loads it.
    #[test]
    fn arena_keeps_every_bit() {
        let open = || crate::vulkan::Vk::new(0).map(|g| Box::new(g) as Box<dyn crate::backend::Backend>);
        if !open().is_ok_and(|b| matches!(b.alloc_host_mapped(1 << 20), Ok(Some(_)))) { eprintln!("SKIP: no host memory a Vulkan device copies from in place"); return; }
        let dir = std::env::temp_dir().join(format!("strata_moe_arena_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3moe_sized(&path, 3, 32);
        let prompt: Vec<u32> = (0..600u32).map(|i| (i * i + 3 * i) % 8).collect();
        // `slots`: a third of the experts in VRAM, else none.
        let run = |gm: &mut GpuModel, slots: bool| -> Vec<u32> {
            if slots {
                let ca = gm.cache.as_mut().unwrap();
                let third = ca.slot_bytes_total() / 3;
                assert!(ca.resize(gm.m, &*gm.gpu, third).unwrap() && ca.resident_count() > 0 && !ca.fully_resident());
            }
            let swaps = gm.cache.as_ref().unwrap().swaps;
            let mut out = gm.prefill(&prompt).unwrap();
            for t in 0..64 { out.extend(gm.step(t * t % 8).unwrap()); }
            eprintln!("arena_keeps_every_bit: {} decode swaps", gm.cache.as_ref().unwrap().swaps - swaps);
            assert!(out.iter().all(|v| v.is_finite()));
            out.iter().map(|v| v.to_bits()).collect()
        };
        let g = Gguf::open(&path).unwrap();
        let one = g.bytes(&g.tensors["blk.0.ffn_up_exps.weight"]).len();
        let mut want = vec![];
        for (cap, moved) in [(None, 0), (Some(one - 1), 0), (Some(one * 5 / 2), 2), (Some(usize::MAX), 9)] {
            let m = Model::load(&g).unwrap();
            let bk = open().unwrap();
            if let Some(cap) = cap { assert_eq!(m.w.home_experts(&*bk, 0..3, cap), (moved * one, 9 * one)); }
            let mut gm = GpuModel::load(&m, bk, 1024, 256, 0, 0).unwrap();
            let got = run(&mut gm, true);
            if cap.is_none() { want = got; } else { assert!(got == want, "{moved} tensors moved: the logits differ"); }
        }
        let ga = Gguf::open_with_moe_options(&path, crate::gguf::MoeOptions { arena: true, ..Default::default() }).unwrap();
        let mut logits = vec![];
        for g in [&g, &ga] {
            let m = Model::load(g).unwrap();
            let mut gm = GpuModel::load(&m, open().unwrap(), 1024, 256, usize::MAX / 2, 0).unwrap();
            let up = m.w.layer(1, "ffn_up_exps.weight").unwrap().data;
            let file = g.bytes(&g.tensors["blk.1.ffn_up_exps.weight"]);
            if cfg!(target_os = "linux") { assert_eq!(up.as_ptr() != file.as_ptr(), g.moe.arena, "--arena moves the experts, nothing else does"); }
            assert!(up == file);
            logits.push(run(&mut gm, false));
        }
        assert!(logits[0] == logits[1], "--arena: the logits differ from the mapped file's");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// `step_greedy` past `ctx` reports the "context full" error `step` does, rather than forwarding past the end of
    /// a KV that has no room left to grow into.
    #[test]
    fn greedy_step_bails_at_the_context_limit() {
        let dir = std::env::temp_dir().join(format!("strata_kv_ctx_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        if let Ok(bk) = crate::backend::open(None, 0) {
            // One slot: no growth, so the KV holds exactly `ctx` rows.
            let ctx = 32;
            let mut gm = GpuModel::load(&m, bk, ctx, 0, 0, 0).unwrap();
            for _ in 0..ctx { gm.step(1).unwrap(); }
            assert_eq!(gm.pos, ctx);
            let err = gm.step_greedy(1).unwrap_err().to_string();
            assert!(err.starts_with("context full"), "{err}");
        } else {
            eprintln!("SKIP: no GPU backend");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Layer counts given as shares come back as the same counts: a calibrated split loads as it was measured.
    #[test]
    fn split_ends_keep_layer_counts() {
        assert_eq!(split_ends(&[12.0, 28.0], 40), [0, 12, 40]);
        assert_eq!(split_ends(&[7.0, 13.0, 21.0], 41), [0, 7, 20, 41]);
        assert_eq!(split_ends(&[30.0, 70.0], 48), [0, 14, 48]);
    }

    /// A split part pays for its own layers; only the last part pays for the output head. Counting the whole model
    /// on every part made a two-slot split believe it had room for one slot.
    #[test]
    fn a_split_part_counts_its_layers_and_the_last_the_head() {
        let dir = std::env::temp_dir().join(format!("strata_part_weights_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let layers = super::part_weight_bytes(&m, 0..m.cfg.n_layer, false, true, super::TMAX);
        let head = super::part_weight_bytes(&m, 0..0, true, true, super::TMAX);
        let full = super::part_weight_bytes(&m, 0..m.cfg.n_layer, true, true, super::TMAX);
        assert!(layers > 0 && head > 0);
        let mut free = [100., 200., (300 + head) as f64];
        super::rpc::dense_shares(&m, &mut free).unwrap();
        assert_eq!(free, [100., 200., 300.]);
        assert!(super::rpc::dense_shares(&m, &mut [head as f64]).is_err());
        assert_eq!(full, layers + head);
        assert_eq!(super::part_weight_bytes(&m, 0..0, false, true, super::TMAX), 0);
        // A range split in two adds up to the whole: no layer counted twice, none missed.
        let half = m.cfg.n_layer / 2;
        assert_eq!(
            super::part_weight_bytes(&m, 0..half, false, true, super::TMAX)
                + super::part_weight_bytes(&m, half..m.cfg.n_layer, true, true, super::TMAX),
            full
        );
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn part_weight_bytes_includes_runtime_output_lora_factors_and_scratch() {
        let dir = std::env::temp_dir().join(format!("strata_out_lora_budget_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let mut m = Model::load(&g).unwrap();
        let out_t = m.w.get("output.weight").unwrap();
        let (rows, cols) = (out_t.rows, out_t.cols);
        let max_rows = 32usize;
        let base_head = super::part_weight_bytes(&m, 0..0, true, true, max_rows);

        // Attach two runtime output LoRA adapters with distinct ranks (4 and 12).
        for rank in [4usize, 12] {
            let mut entries = std::collections::HashMap::new();
            entries.insert(
                "output.weight".to_string(),
                crate::model::LoraEntry {
                    rank,
                    in_dim: cols,
                    out_dim: rows,
                    n_expert: 1,
                    a: vec![vec![0.0f32; rank * cols]],
                    b: vec![vec![0.0f32; rows * rank]],
                },
            );
            m.loras.push(crate::model::Lora { scale: 1.0, alpha: rank as f32, entries });
        }
        let expected_factors = ((4 * cols + rows * 4) + (12 * cols + rows * 12)) * 4;
        let expected_scratch = max_rows * 4 + max_rows * 12 * 4;
        let with_runtime_lora = super::part_weight_bytes(&m, 0..0, true, true, max_rows);
        assert_eq!(with_runtime_lora, base_head + expected_factors + expected_scratch);
        // Non-last part does not pay for output LoRA.
        assert_eq!(super::part_weight_bytes(&m, 0..0, false, true, max_rows), 0);
        // Without `has_lora_rows`, output.weight is baked to full F32 instead of runtime factors.
        let with_baked_lora = super::part_weight_bytes(&m, 0..0, true, false, max_rows);
        let norm_bytes = m.w.get("output_norm.weight").unwrap().data.len();
        assert_eq!(with_baked_lora, norm_bytes + rows * cols * 4);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn finish_cache_update_clears_graphs_on_change_and_on_error() {
        use crate::backend::{Backend, Buf, GpuTensor};
        use crate::quant::GgmlType;
        struct CountClear(std::sync::atomic::AtomicUsize);
        impl Backend for CountClear {
            fn name(&self) -> &'static str { "count-clear" }
            fn device(&self) -> String { "count-clear".into() }
            fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> { Ok(Buf::new(0x1000, bytes.max(1), ())) }
            fn htod(&self, _: &[u8], _: &Buf, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dtoh(&self, _: &Buf, _: usize, _: &mut [u8]) -> anyhow::Result<()> { Ok(()) }
            fn dtod(&self, _: &Buf, _: usize, _: &Buf, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn memset(&self, _: &Buf) -> anyhow::Result<()> { Ok(()) }
            fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
            fn sync(&self) -> anyhow::Result<()> { Ok(()) }
            fn graph_clear(&self) -> anyhow::Result<()> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Ok(())
            }
            fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
                let v = vec![0u32; words.max(1)].into_boxed_slice();
                Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
            }
            fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
            fn kv_rows(&self) -> bool { true }
            fn int8_gemm(&self, _: GgmlType) -> bool { false }
            fn graph(&self, _: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
            fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemv(&self, _: &GpuTensor, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn gemvn(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn gemvq(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_gemv(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: Option<(i64, i64)>, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn quant_xq(&self, _: u64, _: usize, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_q(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn argmax_rows(&self, _: u64, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn l2_norm(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rope_pairs(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: f32, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_rope_kv(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: f32, _: u64, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn add(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn swiglu(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_silu(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn deltanet(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: bool, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn norm_gate(&self, _: u64, _: u64, _: u64, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn kv_store(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_decode_gq(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: i32, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> anyhow::Result<()> { Ok(()) }
            fn moe_route(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize, _: u64, _: bool, _: u64, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine(&self, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
        }
        let gpu = CountClear(std::sync::atomic::AtomicUsize::new(0));
        assert!(!super::finish_cache_update(&gpu, Ok(false)).unwrap());
        assert_eq!(gpu.0.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert!(super::finish_cache_update(&gpu, Ok(true)).unwrap());
        assert_eq!(gpu.0.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(super::finish_cache_update(&gpu, Err(anyhow::anyhow!("swap failed"))).is_err());
        assert_eq!(gpu.0.load(std::sync::atomic::Ordering::Relaxed), 2, "failed cache update must clear captured graphs");
    }

    #[test]
    fn resize_error_clears_graphs_poisoned_refuses_moe_forward_and_drop_unpins() {
        use crate::backend::{Backend, Buf, GpuTensor};
        use crate::quant::GgmlType;
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::Relaxed};
        use std::sync::{Arc, Mutex};

        struct StubState {
            next: AtomicU64,
            mem: Mutex<std::collections::HashMap<u64, Vec<u8>>>,
            fail_alloc: AtomicBool,
            free_bytes: AtomicUsize,
            graph_clears: AtomicUsize,
            pinned: Mutex<Vec<(usize, usize)>>,
            unpinned: Mutex<Vec<(usize, usize)>>,
        }
        struct ResizeStub(Arc<StubState>);
        impl Backend for ResizeStub {
            fn name(&self) -> &'static str { "resize-stub" }
            fn device(&self) -> String { "resize-stub".into() }
            fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
                if self.0.fail_alloc.load(Relaxed) {
                    anyhow::bail!("injected alloc OOM");
                }
                let len = bytes.max(1);
                let addr = self.0.next.fetch_add(((len as u64).next_multiple_of(4096)).max(4096), Relaxed);
                self.0.mem.lock().unwrap().insert(addr, vec![0u8; len]);
                Ok(Buf::new(addr, len, ()))
            }
            fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
                let mut guard = self.0.mem.lock().unwrap();
                guard.get_mut(&dst.addr()).unwrap()[off..off + src.len()].copy_from_slice(src);
                Ok(())
            }
            fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
                let guard = self.0.mem.lock().unwrap();
                dst.copy_from_slice(&guard.get(&src.addr()).unwrap()[off..off + dst.len()]);
                Ok(())
            }
            fn dtod(&self, a: &Buf, ao: usize, c: &Buf, co: usize, n: usize) -> anyhow::Result<()> {
                let mut guard = self.0.mem.lock().unwrap();
                let tmp = guard.get(&a.addr()).unwrap()[ao..ao + n].to_vec();
                guard.get_mut(&c.addr()).unwrap()[co..co + n].copy_from_slice(&tmp);
                Ok(())
            }
            fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
                if let Some(buf) = self.0.mem.lock().unwrap().get_mut(&dst.addr()) { buf.fill(0); }
                Ok(())
            }
            fn mem_info(&self) -> anyhow::Result<(usize, usize)> {
                Ok((self.0.free_bytes.load(Relaxed), 2 << 30))
            }
            fn sync(&self) -> anyhow::Result<()> { Ok(()) }
            fn graph_clear(&self) -> anyhow::Result<()> {
                self.0.graph_clears.fetch_add(1, Relaxed);
                Ok(())
            }
            fn pin_host(&self, data: &[u8]) -> anyhow::Result<bool> {
                self.0.pinned.lock().unwrap().push((data.as_ptr() as usize, data.len()));
                Ok(true)
            }
            fn unpin_host(&self, data: &[u8]) {
                self.0.unpinned.lock().unwrap().push((data.as_ptr() as usize, data.len()));
            }
            fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
                let len = words.max(1);
                let mut v = vec![0u32; len].into_boxed_slice();
                let ptr = v.as_mut_ptr();
                Ok((Buf::new(0x2000, len * 4, v), ptr))
            }
            fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
            fn kv_rows(&self) -> bool { true }
            fn int8_gemm(&self, _: GgmlType) -> bool { false }
            fn graph(&self, _: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
            fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemv(&self, _: &GpuTensor, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn gemvn(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn gemvq(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_gemv(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: Option<(i64, i64)>, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn quant_xq(&self, _: u64, _: usize, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_q(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn argmax_rows(&self, _: u64, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn l2_norm(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rope_pairs(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: f32, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_rope_kv(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: f32, _: u64, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn add(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn swiglu(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_silu(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn deltanet(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: bool, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn norm_gate(&self, _: u64, _: u64, _: u64, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn kv_store(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_decode_gq(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: i32, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> anyhow::Result<()> { Ok(()) }
            fn moe_route(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize, _: u64, _: bool, _: u64, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine(&self, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
        }

        let dir = std::env::temp_dir().join(format!("strata_resize_poison_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_moe.gguf");
        crate::testutil::make_qwen3moe(&path);
        let g = Gguf::open(&path).unwrap();
        let mut m = Model::load(&g).unwrap();
        let norm = m.w.get("blk.0.attn_norm.weight").unwrap();
        m.w.built.insert("blk.0.attn_q_norm.weight".into(), norm);
        m.w.built.insert("blk.0.attn_k_norm.weight".into(), norm);

        let state = Arc::new(StubState {
            next: AtomicU64::new(0x1_0000),
            mem: Default::default(),
            fail_alloc: AtomicBool::new(false),
            free_bytes: AtomicUsize::new(1 << 30),
            graph_clears: AtomicUsize::new(0),
            pinned: Default::default(),
            unpinned: Default::default(),
        });
        let mut gm = GpuModel::load(&m, Box::new(ResizeStub(state.clone())), 32, 8, 0, 0).unwrap();
        assert!(!gm.cache.as_ref().unwrap().poisoned());

        // 1. `vram_reserve` resize error clears captured graphs and leaves cache poisoned.
        let c0 = state.graph_clears.load(Relaxed);
        state.fail_alloc.store(true, Relaxed);
        assert!(gm.vram_reserve(Some(2 << 30)).is_err());
        assert!(state.graph_clears.load(Relaxed) > c0, "failed vram_reserve resize must clear graphs");
        assert!(gm.cache.as_ref().unwrap().poisoned());

        // 2. Poisoned cache refuses both decode (`layer`) and prefill (`prefill_chunk_to`) MoE forward cleanly.
        state.fail_alloc.store(false, Relaxed);
        let layer_err = gm
            .layer(0, &gm.layers[0], &gm.x, 0, gm.step_buf.addr(), gm.worker.as_ref(), 1, 0, 0, false, false, None)
            .unwrap_err();
        assert!(
            layer_err.to_string().contains("expert cache is poisoned")
                || layer_err.to_string().contains("expert cache is quarantined"),
            "{layer_err:#}"
        );
        let prefill_err = gm.prefill_chunk_to(&[1, 2], None, None, None).unwrap_err();
        assert!(
            prefill_err.to_string().contains("expert cache is poisoned")
                || prefill_err.to_string().contains("expert cache is quarantined"),
            "{prefill_err:#}"
        );

        // 3. Reload a fresh cache (quarantined caches stay refused), then verify `pf_set` resize error clears graphs.
        assert!(gm.vram_reserve(Some(0)).is_err(), "quarantined cache must stay refused");
        let mut gm = GpuModel::load(&m, Box::new(ResizeStub(state.clone())), 32, 8, 0, 0).unwrap();
        assert!(!gm.cache.as_ref().unwrap().poisoned());
        let c1 = state.graph_clears.load(Relaxed);
        gm.vram_margin = 1 << 30;
        state.free_bytes.store(0, Relaxed);
        state.fail_alloc.store(true, Relaxed);
        assert!(gm.pf_set(4).is_err());
        assert!(state.graph_clears.load(Relaxed) > c1, "failed pf_set resize must clear graphs");
        assert!(gm.cache.as_ref().unwrap().poisoned());
        gm.vram_margin = 0;

        // 4. Reload a fresh cache, then verify `with_vram_room` shrink error clears graphs.
        state.fail_alloc.store(false, Relaxed);
        state.free_bytes.store(1 << 30, Relaxed);
        let mut gm = GpuModel::load(&m, Box::new(ResizeStub(state.clone())), 32, 8, 0, 0).unwrap();
        let c2 = state.graph_clears.load(Relaxed);
        state.free_bytes.store(16 << 20, Relaxed);
        state.fail_alloc.store(true, Relaxed);
        assert!(gm.with_vram_room(64 << 20, || Ok(())).is_err());
        assert!(state.graph_clears.load(Relaxed) > c2, "failed with_vram_room shrink must clear graphs");
        assert!(gm.cache.as_ref().unwrap().poisoned());

        // 5. Reload a fresh cache, then verify `with_vram_room` restore error clears graphs.
        state.fail_alloc.store(false, Relaxed);
        state.free_bytes.store(1 << 30, Relaxed);
        let mut gm = GpuModel::load(&m, Box::new(ResizeStub(state.clone())), 32, 8, 0, 0).unwrap();
        let c3 = state.graph_clears.load(Relaxed);
        state.free_bytes.store(16 << 20, Relaxed);
        let st_for_cb = state.clone();
        let restore_err = gm
            .with_vram_room(64 << 20, move || {
                st_for_cb.fail_alloc.store(true, Relaxed);
                st_for_cb.free_bytes.store(1 << 30, Relaxed);
                Ok(())
            })
            .unwrap_err();
        assert!(restore_err.to_string().contains("restoring expert cache failed"), "{restore_err:#}");
        assert!(
            state.graph_clears.load(Relaxed) >= c3 + 2,
            "with_vram_room must clear graphs on shrink and on failed restore"
        );
        assert!(gm.cache.as_ref().unwrap().poisoned());

        // 6. `GpuModel::drop` unpins every registered slice in `pinned_host`.
        let w = m.w.layer(0, "ffn_gate_exps.weight").unwrap();
        assert!(gm.gpu.pin_host(w.data).unwrap());
        gm.pinned_host.push(w.data);
        drop(gm);
        let mut pinned = state.pinned.lock().unwrap().clone();
        let mut unpinned = state.unpinned.lock().unwrap().clone();
        pinned.sort_unstable();
        unpinned.sort_unstable();
        assert!(!pinned.is_empty());
        assert_eq!(pinned, unpinned, "GpuModel::drop must unpin every pinned host slice");

        // 7. `LoadPinGuard::drop` unpins slices on early load error.
        let guard_stub = ResizeStub(state.clone());
        let before_unpin = state.unpinned.lock().unwrap().len();
        {
            assert!(guard_stub.pin_host(w.data).unwrap());
            let _guard = super::LoadPinGuard {
                gpu: &guard_stub,
                cache: None,
                pinned_host: vec![w.data],
            };
        }
        assert_eq!(
            state.unpinned.lock().unwrap().len(),
            before_unpin + 1,
            "LoadPinGuard::drop must unpin on early return"
        );

        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn dflash_raw_f32_operands_reject_quantized_and_upload_bf16_as_f32() {
        use crate::backend::{Backend, Buf, GpuTensor};
        use crate::quant::GgmlType;
        struct RecordUpload {
            next: std::sync::atomic::AtomicU64,
            mem: std::sync::Mutex<std::collections::HashMap<u64, Vec<u8>>>,
        }
        impl Backend for RecordUpload {
            fn name(&self) -> &'static str { "metal" }
            fn device(&self) -> String { "record".into() }
            fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
                let len = bytes.max(1);
                let addr = self.next.fetch_add((len as u64).next_multiple_of(256).max(256), std::sync::atomic::Ordering::Relaxed);
                self.mem.lock().unwrap().insert(addr, vec![0u8; len]);
                Ok(Buf::new(addr, len, ()))
            }
            fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
                let mut guard = self.mem.lock().unwrap();
                guard.get_mut(&dst.addr()).unwrap()[off..off + src.len()].copy_from_slice(src);
                Ok(())
            }
            fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
                let guard = self.mem.lock().unwrap();
                dst.copy_from_slice(&guard.get(&src.addr()).unwrap()[off..off + dst.len()]);
                Ok(())
            }
            fn dtod(&self, _: &Buf, _: usize, _: &Buf, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn memset(&self, _: &Buf) -> anyhow::Result<()> { Ok(()) }
            fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
            fn sync(&self) -> anyhow::Result<()> { Ok(()) }
            fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
                let v = vec![0u32; words.max(1)].into_boxed_slice();
                Ok((Buf::new(0x2000, words.max(1) * 4, ()), Box::into_raw(v).cast::<u32>()))
            }
            fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
            fn kv_rows(&self) -> bool { true }
            fn int8_gemm(&self, _: GgmlType) -> bool { false }
            fn graph(&self, _: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
            fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemv(&self, _: &GpuTensor, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn gemvn(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn gemvq(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_gemv(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: Option<(i64, i64)>, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn quant_xq(&self, _: u64, _: usize, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_q(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn argmax_rows(&self, _: u64, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn l2_norm(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rope_pairs(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: f32, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_rope_kv(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: f32, _: u64, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn add(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn swiglu(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_silu(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn deltanet(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: bool, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn norm_gate(&self, _: u64, _: u64, _: u64, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn kv_store(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_decode_gq(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: i32, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> anyhow::Result<()> { Ok(()) }
            fn moe_route(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize, _: u64, _: bool, _: u64, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine(&self, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
        }
        let gpu = RecordUpload { next: std::sync::atomic::AtomicU64::new(0x1000), mem: Default::default() };
        let arena = super::arena::WeightArena::new(&gpu);
        let vals = [1.5f32, -2.25, 0.5, 4.0];
        let bf16_bytes: Vec<u8> = vals.iter().flat_map(|&v| half::bf16::from_f32(v).to_le_bytes()).collect();
        let bf16_t = crate::weights::Tensor { ty: GgmlType::BF16, rows: 1, cols: 4, data: &bf16_bytes, scale: 1.0 };
        let gt = super::upload_f32_operand(&gpu, &arena, &bf16_t).unwrap();
        assert_eq!(gt.ty, GgmlType::F32, "BF16 raw operand must be uploaded as F32");
        let got: Vec<f32> = gpu.mem.lock().unwrap().get(&gt.ptr).unwrap()
            .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(got, vals);

        let f16_bytes: Vec<u8> = vals.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect();
        let f16_t = crate::weights::Tensor { ty: GgmlType::F16, rows: 1, cols: 4, data: &f16_bytes, scale: 1.0 };
        let gt16 = super::upload_f32_operand(&gpu, &arena, &f16_t).unwrap();
        assert_eq!(gt16.ty, GgmlType::F32, "F16 raw operand must be uploaded as F32");
        let got16: Vec<f32> = gpu.mem.lock().unwrap().get(&gt16.ptr).unwrap()
            .chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(got16, vals);

        // Verify dflash_check accepts BF16 norms/conv_base and rejects quantized (Q8_0) norms/conv_base.
        let dir = std::env::temp_dir().join(format!("strata_dflash_ty_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let cfg = crate::config::ModelConfig::from_gguf(&g).unwrap();
        let (ne, hd, ff, k, grp) = (cfg.n_embd, cfg.head_dim, cfg.n_ff, 2usize, 4usize);
        let (q, kv) = (cfg.n_head * hd, cfg.n_head_kv * hd);
        let z_f32 = vec![0u8; 4 * ne.max(ff).max(q).max(2 * k * ne) * ne.max(ff).max(q)];
        let z_bf16 = vec![0u8; 2 * 2 * k * ne];
        let mut m = Model::load(&g).unwrap();
        let dc = crate::config::DFlashConfig {
            n_layer: 1,
            block_size: 4,
            mask_token_id: 0,
            n_embd: ne,
            n_ff: ff,
            n_head: m.cfg.n_head,
            n_head_kv: m.cfg.n_head_kv,
            head_dim: hd,
            n_rot: hd,
            rope_base: 10000.0,
            eps: 1e-6,
            target_layer_ids: vec![0],
            sliding_window: 0,
            layer_swa: vec![false],
            conv_kernel_size: k,
            conv_group_size: grp,
            selector_rank: 0,
            selector_top_k: 0,
            sample_from_anchor: false,
            input_embedding_scale: 1.0,
            output_multiplier: 1.0,
        };
        fn insert_tensor<'a>(w: &mut crate::weights::Weights<'a>, name: &str, ty: GgmlType, rows: usize, cols: usize, data: &'a [u8]) {
            let need = rows * ty.row_bytes(cols as u64);
            w.built.insert(name.into(), crate::weights::Tensor { ty, rows, cols, data: &data[..need], scale: 1.0 });
        }
        insert_tensor(&mut m.w, "dflash.fc.weight", GgmlType::F32, ne, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.hidden_norm.weight", GgmlType::BF16, 1, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.norm.weight", GgmlType::BF16, 1, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_norm.weight", GgmlType::BF16, 1, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.ffn_norm.weight", GgmlType::BF16, 1, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_q_norm.weight", GgmlType::BF16, 1, hd, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_k_norm.weight", GgmlType::BF16, 1, hd, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_q.weight", GgmlType::F32, q, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_k.weight", GgmlType::F32, kv, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_v.weight", GgmlType::F32, kv, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_output.weight", GgmlType::F32, ne, q, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.ffn_gate.weight", GgmlType::F32, ff, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.ffn_up.weight", GgmlType::F32, ff, ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.ffn_down.weight", GgmlType::F32, ne, ff, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_conv_proj.weight", GgmlType::F32, 2 * k * (ne / grp), ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.mlp_conv_proj.weight", GgmlType::F32, 2 * k * (ne / grp), ne, &z_f32);
        insert_tensor(&mut m.w, "dflash.blk.0.attn_conv_base.weight", GgmlType::BF16, 2 * k, ne, &z_bf16);
        insert_tensor(&mut m.w, "dflash.blk.0.mlp_conv_base.weight", GgmlType::BF16, 2 * k, ne, &z_bf16);
        super::dflash_check(&m, &dc, "metal").unwrap();

        // Quantized norm or conv_base must be rejected even though Q8_0 is a supported GPU matrix type.
        for bad_name in ["dflash.hidden_norm.weight", "dflash.blk.0.attn_norm.weight", "dflash.blk.0.attn_conv_base.weight"] {
            let orig = m.w.built[bad_name];
            m.w.built.insert(bad_name.into(), crate::weights::Tensor { ty: GgmlType::Q8_0, ..orig });
            let err = super::dflash_check(&m, &dc, "metal").unwrap_err().to_string();
            assert!(err.contains(bad_name) && err.contains("Q8_0"), "{err}");
            m.w.built.insert(bad_name.into(), orig);
        }
        drop(m);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn apply_lora_gpu_down_updates_target_residual_buffer_and_offset() {
        use crate::backend::{Backend, Buf, GpuTensor};
        use crate::quant::GgmlType;
        struct MemBackend {
            next: std::sync::atomic::AtomicU64,
            mem: std::sync::Mutex<std::collections::HashMap<u64, Vec<u8>>>,
        }
        impl Backend for MemBackend {
            fn name(&self) -> &'static str { "metal" }
            fn device(&self) -> String { "mem-stub".into() }
            fn alloc(&self, bytes: usize) -> anyhow::Result<Buf> {
                let len = bytes.max(1);
                let addr = self.next.fetch_add((len as u64).next_multiple_of(4096).max(4096), std::sync::atomic::Ordering::Relaxed);
                self.mem.lock().unwrap().insert(addr, vec![0u8; len]);
                Ok(Buf::new(addr, len, ()))
            }
            fn htod(&self, src: &[u8], dst: &Buf, off: usize) -> anyhow::Result<()> {
                let mut guard = self.mem.lock().unwrap();
                guard.get_mut(&dst.addr()).unwrap()[off..off + src.len()].copy_from_slice(src);
                Ok(())
            }
            fn dtoh(&self, src: &Buf, off: usize, dst: &mut [u8]) -> anyhow::Result<()> {
                let guard = self.mem.lock().unwrap();
                dst.copy_from_slice(&guard.get(&src.addr()).unwrap()[off..off + dst.len()]);
                Ok(())
            }
            fn dtod(&self, a: &Buf, ao: usize, c: &Buf, co: usize, n: usize) -> anyhow::Result<()> {
                let mut guard = self.mem.lock().unwrap();
                let tmp = guard.get(&a.addr()).unwrap()[ao..ao + n].to_vec();
                guard.get_mut(&c.addr()).unwrap()[co..co + n].copy_from_slice(&tmp);
                Ok(())
            }
            fn memset(&self, dst: &Buf) -> anyhow::Result<()> {
                if let Some(buf) = self.mem.lock().unwrap().get_mut(&dst.addr()) { buf.fill(0); }
                Ok(())
            }
            fn mem_info(&self) -> anyhow::Result<(usize, usize)> { Ok((1 << 30, 2 << 30)) }
            fn sync(&self) -> anyhow::Result<()> { Ok(()) }
            fn host_mailbox(&self, words: usize) -> anyhow::Result<(Buf, *mut u32)> {
                let len = words.max(1);
                let mut v = vec![0u32; len].into_boxed_slice();
                let ptr = v.as_mut_ptr();
                Ok((Buf::new(0x2000, len * 4, v), ptr))
            }
            fn kv_words(&self, n: usize, hd: usize) -> usize { n * hd }
            fn kv_rows(&self) -> bool { true }
            fn int8_gemm(&self, _: GgmlType) -> bool { false }
            fn graph(&self, _: u64, f: &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()> { f() }
            fn gemm(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemm_dense(&self, _: &GpuTensor, _: usize, _: u64, _: usize, _: u64, _: usize, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn gemv(&self, _: &GpuTensor, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn gemvn(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn gemvq(&self, _: &GpuTensor, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_gemv(&self, _: GgmlType, _: usize, _: usize, _: u64, _: usize, _: u64, _: usize, _: u64, _: usize, _: usize, _: u64, _: Option<(i64, i64)>, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn dequant(&self, _: &GpuTensor, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn quant_xq(&self, _: u64, _: usize, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_q(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn argmax_rows(&self, _: u64, _: usize, _: usize, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn l2_norm(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn rope_pairs(&self, _: u64, _: usize, _: usize, _: usize, _: usize, _: u64, _: f32, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn rms_norm_rope_kv(&self, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: f32, _: u64, _: u64, _: u64) -> anyhow::Result<()> { Ok(()) }
            fn add(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn swiglu(&self, _: u64, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn ssm_gates(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_silu(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn deltanet(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: bool, _: usize, _: usize, _: f32, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn conv_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn dflash2_conv(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_prefill_m(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: usize, _: f32, _: u64, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine_seq(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn norm_gate(&self, _: u64, _: u64, _: u64, _: usize, _: usize, _: f32) -> anyhow::Result<()> { Ok(()) }
            fn kv_store(&self, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn attn_decode_gq(&self, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: usize, _: f32, _: i32, _: usize, _: u64, _: usize) -> anyhow::Result<()> { Ok(()) }
            fn router_topk(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: usize, _: bool) -> anyhow::Result<()> { Ok(()) }
            fn moe_route(&self, _: u64, _: usize, _: usize, _: f32, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: usize, _: usize, _: u64, _: usize, _: u64, _: bool, _: u64, _: i32) -> anyhow::Result<()> { Ok(()) }
            fn moe_combine(&self, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: u64, _: usize, _: u64, _: u64, _: usize, _: usize) -> anyhow::Result<()> { Ok(()) }
        }
        let dir = std::env::temp_dir().join(format!("strata_mtp_lora_res_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_moe.gguf");
        crate::testutil::make_qwen3moe(&path);
        let g = Gguf::open(&path).unwrap();
        let mut m = Model::load(&g).unwrap();
        let norm = m.w.get("blk.0.attn_norm.weight").unwrap();
        m.w.built.insert("blk.0.attn_q_norm.weight".into(), norm);
        m.w.built.insert("blk.0.attn_k_norm.weight".into(), norm);
        let (k, ff, ne) = (m.cfg.n_expert_used, m.cfg.n_ff_exp, m.cfg.n_embd);
        let mut entries = std::collections::HashMap::new();
        entries.insert(
            "blk.0.ffn_down_exps.weight".to_string(),
            crate::model::LoraEntry {
                rank: 1,
                in_dim: ff,
                out_dim: ne,
                n_expert: 1,
                a: vec![vec![1.0f32; ff]],
                b: vec![vec![2.0f32; ne]],
            },
        );
        m.loras.push(crate::model::Lora { scale: 1.0, alpha: 1.0, entries });
        let bk = Box::new(MemBackend { next: std::sync::atomic::AtomicU64::new(0x1_0000), mem: Default::default() });
        let gm = GpuModel::load(&m, bk, 16, 0, 0, 0).unwrap();
        assert!(gm.lora_host_deltas);

        gm.gpu.put(&vec![0i32; k], &gm.slots, 0).unwrap();
        gm.gpu.put(&vec![0i32; k], &gm.ids, 0).unwrap();
        gm.gpu.put(&vec![1.0f32; k], &gm.bufs["wts"], 0).unwrap();
        gm.gpu.put(&vec![1.0f32; k * ff], &gm.bufs["ge"], 0).unwrap();
        gm.gpu.put(&vec![99.0f32; super::TMAX * ne], &gm.x, 0).unwrap();

        // Simulate MTP's `h.x` buffer with 3 rows, updating only row 2 (`res_off = 2 * ne`).
        let mtp_x = gm.gpu.zeros::<f32>(3 * ne).unwrap();
        let mut init = vec![10.0f32; ne];
        init.extend(vec![20.0f32; ne]);
        init.extend(vec![30.0f32; ne]);
        gm.gpu.put(&init, &mtp_x, 0).unwrap();

        let expected_delta = (k * ff) as f32 * 2.0;
        gm.apply_lora_gpu_down(0, 1, k, ff, ne, &mtp_x, 2 * ne, true).unwrap();

        let main_x = gm.gpu.get::<f32>(&gm.x, 0, ne).unwrap();
        assert!(main_x.iter().all(|&v| v == 99.0), "target self.x must not be modified");
        let after = gm.gpu.get::<f32>(&mtp_x, 0, 3 * ne).unwrap();
        assert!(after[..ne].iter().all(|&v| v == 10.0), "row 0 unchanged");
        assert!(after[ne..2 * ne].iter().all(|&v| v == 20.0), "row 1 unchanged");
        assert!(after[2 * ne..].iter().all(|&v| (v - (30.0 + expected_delta)).abs() < 1e-4), "row 2 updated: {:?}", &after[2 * ne..]);

        // Re-invoking without clearing `lora_applied` (resume) must not double-apply.
        gm.apply_lora_gpu_down(0, 1, k, ff, ne, &mtp_x, 2 * ne, true).unwrap();
        let after_resume = gm.gpu.get::<f32>(&mtp_x, 2 * ne, ne).unwrap();
        assert!(after_resume.iter().all(|&v| (v - (30.0 + expected_delta)).abs() < 1e-4));

        // Clearing `lora_applied` (fresh forward) applies the delta again.
        gm.lora_applied.borrow_mut().clear();
        gm.apply_lora_gpu_down(0, 1, k, ff, ne, &mtp_x, 2 * ne, true).unwrap();
        let after_fresh = gm.gpu.get::<f32>(&mtp_x, 2 * ne, ne).unwrap();
        assert!(after_fresh.iter().all(|&v| (v - (30.0 + 2.0 * expected_delta)).abs() < 1e-4));

        drop(gm);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn split_shares_take_one_positive_number_per_device() {
        assert_eq!(split_shares("30, 70", 2).unwrap(), [30.0, 70.0]);
        assert_eq!(split_shares("1,2.5,1", 3).unwrap(), [1.0, 2.5, 1.0]);
        for bad in ["30", "30,70,10", "30,0", "30,-1", "30,x", "30,inf", ""] {
            assert!(split_shares(bad, 2).unwrap_err().to_string().starts_with("--split"), "{bad:?}");
        }
    }

    /// A prefill chunk belongs to its own slot after `between` ran another slot's decode. Writing it under the
    /// decoding slot's state wrote past that slot's KV capacity (Qwen3.8-27B, `--parallel 2`, two 3k prompts).
    #[test]
    fn a_prefill_chunk_stays_on_its_slot_after_between() {
        let dir = std::env::temp_dir().join(format!("strata_prefill_slot_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        if let Ok(bk) = crate::backend::open(None, 0) {
            let mut gm = GpuModel::load_slots(&m, bk, 256, 16, 0, 2).unwrap();
            gm.short = 0;  // take the chunked prefill, not `step_all`
            // Without the scratch, or with a prompt of one chunk, `prefill_with` never calls `between` and the test
            // would pass without testing anything.
            let chunk = gm.pf.as_ref().expect("no batched prefill scratch: the prompt would go through `step_all`").chunk;
            // Slot 0 is decoding at position 1, as the other request is while a second prompt prefills.
            gm.step(1).unwrap();
            gm.use_slot(1);
            let tokens: Vec<u32> = (1..=20).map(|i| i % 7 + 1).collect();
            assert!(tokens.len() > chunk, "a {} token prompt is one chunk of {chunk}: `between` never runs", tokens.len());
            gm.prefill_with(&tokens, &mut |s| { s.use_slot(0); Ok(()) }).unwrap();
            assert_eq!((gm.cur, gm.pos), (1, tokens.len()), "the next chunk ran on slot {}", gm.cur);
            gm.use_slot(0);
            assert_eq!(gm.pos, 1, "the decoding slot's position moved");
        } else {
            eprintln!("SKIP: no GPU backend");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    /// R1: a layer's routing gives the hit rate its numbers; a slot < 0 is an expert left on the CPU.
    #[test]
    fn routing_tally_of_a_partial_cache_counts_every_miss() {
        let r = [(4, 0.5, 3), (11, 0.25, -1), (7, 0.25, 0), (9, 0.0, -1)];
        assert_eq!(tally(&r), (2, 2));
        assert_eq!(tally(&[(1, 1.0, -1); 8]), (0, 8));
    }

    /// R1: a fully resident layer cannot miss, which is what the fast path asserts instead of reading the mailbox.
    #[test]
    fn routing_tally_of_a_resident_layer_has_no_miss() {
        let r: Vec<(i32, f32, i32)> = (0..8).map(|e| (e, 0.125, e)).collect();
        assert_eq!(tally(&r), (8, 0));
    }

    #[test]
    fn adaptive_spec_keeps_depth_until_acceptance_collapses() {
        // Cold start has a full 12-step window (adapt_window initializes to 0x0FFF).
        assert_eq!(adaptive_draft_len(4, 12, 6, false, false), 4);
        // Fully resident: one bad step does not throw away MTP depth.
        assert_eq!(adaptive_draft_len(4, 11, 5, false, false), 4);
        assert_eq!(adaptive_draft_len(4, 6, 2, false, false), 4);
        // Fully resident, sustained collapse: one draft, then pause.
        assert_eq!(adaptive_draft_len(4, 2, 0, false, false), 1);
        assert!(adaptive_pause_after_miss(2, 0, false, false));
        // Partial MoE keeps the stricter threshold; no draft slot stays no draft.
        assert_eq!(adaptive_draft_len(4, 10, 6, true, false), 1);
        assert_eq!(adaptive_draft_len(4, 11, 5, true, false), 4);
        assert_eq!(adaptive_draft_len(4, 7, 4, true, true), 4);
        assert_eq!(adaptive_draft_len(4, 6, 3, true, true), 1);
        assert_eq!(adaptive_draft_len(1, 0, 0, false, false), 1);
        // Partial MoE, MTP: a miss pauses drafting only once acceptance has collapsed, as on a fully resident run.
        assert!(!adaptive_pause_after_miss(8, 3, true, false));
        assert!(adaptive_pause_after_miss(2, 0, true, false));
        // Partial MoE, EAGLE3 keeps its own threshold.
        assert!(adaptive_pause_after_miss(3, 1, true, true));
        assert!(!adaptive_pause_after_miss(4, 1, true, true));
        // Graded partial-MoE MTP thresholds: default (11, 11) matches prior cliff; (7, 5) steps k -> 2 -> 1.
        assert_eq!(parse_mtp_adapt_thresh("7,5"), Some((7, 5)));
        assert_eq!(parse_mtp_adapt_thresh("10, 8"), Some((10, 8)));
        assert_eq!(parse_mtp_adapt_thresh("bad"), None);
        assert_eq!(graded_draft_len(3, 11, 11, 11), 3);
        assert_eq!(graded_draft_len(3, 10, 11, 11), 1);
        assert_eq!(graded_draft_len(3, 7, 7, 5), 3);
        assert_eq!(graded_draft_len(3, 6, 7, 5), 2);
        assert_eq!(graded_draft_len(3, 5, 7, 5), 2);
        assert_eq!(graded_draft_len(3, 4, 7, 5), 1);
    }

    #[test]
    fn dflash_gate_ramps_down_to_a_pause_and_back() {
        // The cap: --mtp drafts, never more than the 7-token DSpark block can carry (block_size - 1).
        assert_eq!(dflash_gate_max(6, 7), 6);
        assert_eq!(dflash_gate_max(4, 7), 4);
        assert_eq!(dflash_gate_max(15, 7), 6);
        let mut g = DraftGate::default();
        assert_eq!(g.take(dflash_gate_max(6, 7)), 6); // cold start drafts the full cap
        g.feedback(6, 6, 6); // taken whole: holds the cap
        assert_eq!(g.take(6), 6);
        g.feedback(6, 0, 6); // nothing taken: one shorter
        assert_eq!(g.take(6), 5);
        g.feedback(5, 3, 6); // partial accept: unchanged
        assert_eq!(g.take(6), 5);
        g.feedback(5, 0, 6);
        assert_eq!(g.take(6), 4);
        g.feedback(4, 0, 6);
        assert_eq!(g.take(6), 3);
        g.feedback(3, 0, 6);
        assert_eq!(g.take(6), 2);
        g.feedback(2, 0, 6);
        assert_eq!(g.take(6), 1);
        g.feedback(1, 0, 6); // a single rejected draft pauses drafting
        for _ in 0..DraftGate::PAUSE {
            assert_eq!(g.take(6), 0);
        }
        assert_eq!(g.take(6), 1); // then it tries one again
        g.feedback(1, 1, 6); // accepted: ramps back
        assert_eq!(g.take(6), 2);
    }

    #[test]
    fn kv_retry_needs_the_entire_replacement() {
        let mib = 1 << 20;
        let need = super::kv_replacement_bytes(768 * mib, 3072, 4096);
        assert_eq!(need, 1024 * mib);
        let short = super::kv_growth_shrink(need, 512 * mib, 512 * mib);
        assert_eq!(short, 1088 * mib);
    }

    #[test]
    fn kv_growth_shrink_covers_vram_margin() {
        let (need, free, margin) = (70usize << 20, 515usize << 20, 1024usize << 20);
        let short = super::kv_growth_shrink(need, free, margin);
        assert_eq!(short, (70 + 1024 - 515 + 64) << 20);
        assert!(free + short >= need + margin, "after the shrink and growth the margin is still free");
        // When free is below the margin, the old `need - free + 64 MiB` left only 64 MiB after the growth.
        let old = need.saturating_sub(free).saturating_add(64 << 20);
        assert!(free + old - need < margin);
        // A shrink never underflows when free already covers margin + need.
        assert_eq!(super::kv_growth_shrink(10 << 20, 2000 << 20, margin), 64 << 20);
    }

    fn check_kv_resize_fault(fault: super::KvResizeFault, message: &str) {
        let Some(path) = std::env::var_os("STRATA_KV_RESIZE_TEST_MODEL") else {
            eprintln!("STRATA_KV_RESIZE_TEST_MODEL unset, skipping Vulkan KV fault injection");
            return;
        };
        let gguf = crate::gguf::Gguf::open(path.as_ref()).unwrap();
        let model = crate::model::Model::load(&gguf).unwrap();
        let gpu = Box::new(crate::vulkan::Vk::new(0).unwrap());
        let mut gm = GpuModel::load_slots(&model, gpu, 2048, 256, 0, 2).unwrap();
        let cap = gm.kv_cap[0];
        let addresses = |gm: &GpuModel| {
            gm.layers.iter().filter_map(|l| match &l.mixer {
                super::Mixer::Attn { kc, vc, .. } => Some([kc[0].addr(), vc[0].addr()]),
                _ => None,
            }).flatten().collect::<Vec<_>>()
        };
        let old_addrs = addresses(&gm);
        assert!(old_addrs.len() > 2);
        gm.prefill(&prompt(16, 0)).unwrap();
        gm.step_greedy(100).unwrap();
        let old_bytes = attn_kv(&gm);
        let committed = gm.ledger.allocated_bytes();
        let old_kv = gm.ledger.budget.kv_cache_bytes;
        let evicted = gm.ledger.expert_evicted_bytes;
        let new = 2 * cap;
        assert!(new <= gm.ctx);

        gm.kv_resize_fault = Some(fault);
        let err = gm.kv_resize(0, new, true).unwrap_err();
        assert_eq!(err.to_string(), message);
        assert_eq!(gm.kv_cap[0], cap);
        assert_eq!(addresses(&gm), old_addrs);
        assert_eq!(gm.ledger.pending_peak_bytes, 0);
        assert_eq!(gm.ledger.allocated_bytes(), committed);
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv);
        assert_eq!(gm.ledger.expert_evicted_bytes, evicted);
        assert!(gm.kv_replacements.is_empty());
        assert_eq!(attn_kv(&gm), old_bytes);

        gm.kv_resize_fault = None;
        gm.kv_resize(0, new, true).unwrap();
        assert_eq!(gm.kv_cap[0], new);
        assert!(addresses(&gm).iter().zip(old_addrs).all(|(&a, b)| a != b));
        assert_eq!(gm.ledger.pending_peak_bytes, 0);
        assert!(gm.kv_replacements.is_empty());
        let new_bytes = attn_kv(&gm);
        let old_slot = old_bytes.iter().map(Vec::len).sum::<usize>();
        let new_slot = new_bytes.iter().map(Vec::len).sum::<usize>();
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv - old_slot + new_slot);
        assert!(new_bytes.iter().zip(&old_bytes).all(|(a, b)| &a[..b.len()] == b));
        gm.step_greedy(100).unwrap();
    }

    #[test]
    fn kv_resize_later_copy_failure_is_retryable() {
        check_kv_resize_fault(super::KvResizeFault::LaterCopy, "injected later KV copy failure");
    }

    #[test]
    fn kv_resize_sync_failure_is_retryable() {
        check_kv_resize_fault(super::KvResizeFault::Sync, "injected KV sync failure");
    }

    #[test]
    fn kv_resize_sync_freed_failure_fails_closed_until_recovery() {
        let Some(path) = std::env::var_os("STRATA_KV_RESIZE_TEST_MODEL") else {
            eprintln!("STRATA_KV_RESIZE_TEST_MODEL unset, skipping Vulkan KV sync_freed fault injection");
            return;
        };
        let gguf = crate::gguf::Gguf::open(path.as_ref()).unwrap();
        let model = crate::model::Model::load(&gguf).unwrap();
        let gpu = Box::new(crate::vulkan::Vk::new(0).unwrap());
        let mut gm = GpuModel::load_slots(&model, gpu, 2048, 256, 0, 2).unwrap();
        let cap = gm.kv_cap[0];
        let addresses = |gm: &GpuModel| {
            gm.layers.iter().filter_map(|l| match &l.mixer {
                super::Mixer::Attn { kc, vc, .. } => Some([kc[0].addr(), vc[0].addr()]),
                _ => None,
            }).flatten().collect::<Vec<_>>()
        };
        let old_addrs = addresses(&gm);
        gm.prefill(&prompt(16, 0)).unwrap();
        gm.step_greedy(100).unwrap();
        let old_bytes = attn_kv(&gm);
        let old_kv = gm.ledger.budget.kv_cache_bytes;
        let old_slot = old_bytes.iter().map(Vec::len).sum::<usize>();
        let new = 2 * cap;
        let expected_need = old_bytes.iter().map(|v| super::kv_replacement_bytes(v.len(), cap, new)).sum::<usize>();

        // Attempt 1: sync() succeeds and buffers are dropped, but sync_freed() fails.
        // Reservation must stay Retained (fail-closed) until device-memory availability is confirmed.
        gm.kv_resize_fault = Some(super::KvResizeFault::SyncFreed);
        let err = gm.kv_resize(0, new, true).unwrap_err();
        assert_eq!(err.to_string(), "injected KV sync failure");
        assert!(gm.kv_replacements.is_empty());
        assert_eq!(gm.kv_cap[0], cap);
        assert_eq!(addresses(&gm), old_addrs);
        assert_eq!(gm.ledger.retained_bytes(), expected_need);
        assert_eq!(gm.ledger.pending_peak_bytes, expected_need);
        assert_eq!(
            gm.ledger.active_reservation.map(|r| r.state),
            Some(crate::gpu_arena::ReservationState::Retained)
        );
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv);
        assert_eq!(attn_kv(&gm), old_bytes);

        // Attempt 2: retry while sync_freed() still fails must fail closed before begin_reservation.
        let err2 = gm.kv_resize(0, new, true).unwrap_err();
        assert_eq!(err2.to_string(), "injected KV sync_freed failure");
        assert!(gm.kv_replacements.is_empty());
        assert_eq!(gm.kv_cap[0], cap);
        assert_eq!(addresses(&gm), old_addrs);
        assert_eq!(gm.ledger.retained_bytes(), expected_need);
        assert_eq!(gm.ledger.pending_peak_bytes, expected_need);
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv);
        assert_eq!(attn_kv(&gm), old_bytes);

        // Attempt 3: sync_freed() recovers -> releases retained accounting and completes replacement.
        gm.kv_resize_fault = None;
        gm.kv_resize(0, new, true).unwrap();
        assert_eq!(gm.kv_cap[0], new);
        assert!(addresses(&gm).iter().zip(old_addrs).all(|(&a, b)| a != b));
        assert_eq!(gm.ledger.retained_bytes(), 0);
        assert_eq!(gm.ledger.pending_peak_bytes, 0);
        assert_eq!(gm.ledger.active_reservation, None);
        assert!(gm.kv_replacements.is_empty());
        let new_bytes = attn_kv(&gm);
        let new_slot = new_bytes.iter().map(Vec::len).sum::<usize>();
        assert_eq!(gm.ledger.budget.kv_cache_bytes, old_kv - old_slot + new_slot);
        assert!(new_bytes.iter().zip(&old_bytes).all(|(a, b)| &a[..b.len()] == b));
        gm.step_greedy(100).unwrap();
    }

    /// The fast-path method is off without a cache (CPU experts or a dense model): the compile-time check that the
    /// signature stays usable by `Runner::finish`.
    #[test]
    fn no_cache_has_no_fast_path_bytes() {
        fn _uses(g: &GpuModel) -> (bool, usize) { (g.expert_fast_path(), g.expert_bytes_per_token()) }
    }
    /// Device 0 of HIP, else of CUDA; `None` (skip, with both reasons) when neither opens. A HIP error of any kind
    /// skips: in one process HIP does not open again after a Vulkan test (`backend::open(None, ..)` on an AMD card)
    /// ran between two HIP ones (`hipInit`: no ROCm-capable device).
    fn test_device(name: &str) -> Option<Box<dyn crate::backend::Backend>> {
        let hip = match crate::hip::Gpu::new(0) {
            Ok(g) => return Some(Box::new(g)),
            Err(e) => e,
        };
        match crate::cuda::Gpu::new(0) {
            Ok(g) => Some(Box::new(g)),
            Err(e) if e.chain().any(|c| c.to_string() == "CUDA init") => {
                eprintln!("{name}: no HIP or CUDA device, skipping (hip: {hip:#}; cuda: {e:#})");
                None
            }
            Err(e) => panic!("{name}: CUDA device 0: {e:#}"),
        }
    }

    /// Run `f` on the model at `STRATA_MODEL` (skipped without it or a HIP or CUDA device), one slot of 2048 positions whose
    /// attention K/V starts at `KV_START` and grows (`STRATA_KV_GROW_MOE`, so an MoE grows too). Expert placement and
    /// the prefill's CPU share are fixed, so two runs of one prompt compute the same bits.
    fn with_growing_slot(name: &str, f: impl FnOnce(&mut GpuModel<'_>)) { with_growing_slot_ctx(name, 2048, f) }

    /// `with_growing_slot` with a context of `ctx` positions.
    fn with_growing_slot_ctx(name: &str, ctx: usize, f: impl FnOnce(&mut GpuModel<'_>)) {
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _l = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(p) = std::env::var_os("STRATA_MODEL") else { return eprintln!("{name}: STRATA_MODEL unset, skipping") };
        let Ok(g) = crate::gguf::Gguf::open(p.as_ref()) else { return eprintln!("{name}: {} is not a readable GGUF, skipping", std::path::Path::new(&p).display()) };
        let Some(gpu) = test_device(name) else { return };
        let m = crate::model::Model::load(&g).unwrap();
        // SAFETY: LOCK serializes the tests that set these; no other library test reads them.
        unsafe {
            std::env::set_var("STRATA_KV_GROW_MOE", "1");
            std::env::set_var("STRATA_FIXED_EXPERTS", "1");
            std::env::set_var("STRATA_CPU_FRAC", "0.5");
        }
        let gm = GpuModel::load(&m, gpu, ctx, 256, 3000 << 20, 0);
        unsafe { std::env::remove_var("STRATA_KV_GROW_MOE"); std::env::remove_var("STRATA_FIXED_EXPERTS") }
        let mut gm = gm.unwrap();
        gm.adapt_every = 0;
        assert_eq!((gm.kv_cap.as_slice(), gm.kv0), (&[super::KV_START][..], super::KV_START), "{name}: the slot's K/V does not grow");
        f(&mut gm);
        unsafe { std::env::remove_var("STRATA_CPU_FRAC") }
    }

    /// The current slot's attention K and V caches, read back.
    fn attn_kv(gm: &GpuModel) -> Vec<Vec<u8>> {
        gm.layers.iter().filter_map(|l| match &l.mixer { super::Mixer::Attn { kc, vc, .. } => Some([&kc[gm.cur], &vc[gm.cur]]), _ => None })
            .flatten().map(|b| gm.gpu.get::<u8>(b, 0, b.len()).unwrap()).collect()
    }

    /// `n` token ids from `seed`, past the control tokens.
    fn prompt(n: usize, seed: u32) -> Vec<u32> { (0..n as u32).map(|i| 100 + (i * 7919 + seed) % 20000).collect() }

    /// The token after `first` and the `n - 1` greedy steps after it.
    fn greedy(gm: &mut GpuModel, first: &[f32], n: usize) -> Vec<u32> {
        let mut t = crate::ops::argmax(first) as u32;
        let mut out = vec![];
        for _ in 0..n { out.push(t); t = crate::ops::argmax(&gm.step(t).unwrap()) as u32; }
        out
    }

    /// `greedy` through `step_greedy` (the argmax on the GPU), the decode of `generate` and `bench`.
    fn greedy_gpu(gm: &mut GpuModel, first: &[f32], n: usize) -> Vec<u32> {
        let mut t = crate::ops::argmax(first) as u32;
        let mut out = vec![];
        for _ in 0..n { out.push(t); t = gm.step_greedy(t).unwrap(); }
        out
    }

    /// A greedy decode on the GPU's argmax past the K/V the prompt reserved grows the slot (`verify_greedy` had no
    /// `kv_need` and wrote past the cap) and decodes what `step` does.
    #[test]
    fn greedy_decode_grows_past_the_prompt_reserve() {
        with_growing_slot("greedy_decode_grows_past_the_prompt_reserve", |gm| {
            let (p, n) = (prompt(700, 1), 400);
            let first = gm.prefill(&p).unwrap();
            let reserved = gm.kv_cap[0];
            assert!(p.len() + n > reserved, "the decode stays inside the {reserved} rows the prompt reserved");
            let got = greedy_gpu(gm, &first, n);
            assert!(gm.kv_cap[0] >= p.len() + n - 1, "cap {} after {} positions", gm.kv_cap[0], gm.pos);
            gm.reset().unwrap();
            let again = gm.prefill(&p).unwrap();
            assert_eq!(first, again);
            let want = greedy(gm, &again, n);
            let at = got.iter().zip(&want).position(|(a, b)| a != b);
            eprintln!("greedy_decode_grows_past_the_prompt_reserve: cap {reserved} -> grown; step_greedy and step part at {at:?}");
            assert_eq!(got, want, "step_greedy past the reserve decodes other tokens than step");
            gm.reset().unwrap();
        });
    }

    #[test]
    fn shortlist_oob_sliding_window_and_prompt_ratio() {
        use super::update_short_oob;
        let mut in_set = vec![true; 100];
        in_set[99] = false; // OOB token (e.g. CJK or rare symbol)
        // 1. Long 25K code prompt with 30 scattered Unicode/OOB tokens (< 5%): stays enabled.
        let mut long_code = vec![10u32; 25_000];
        for i in 0..30 { long_code[i * 800] = 99; }
        assert!(update_short_oob(&in_set, 0, &long_code).1);
        // 2. Long CJK prompt (20% OOB > 5%): disables immediately.
        let mut long_cjk = vec![10u32; 1000];
        for i in (0..1000).step_by(5) { long_cjk[i] = 99; }
        assert!(!update_short_oob(&in_set, 0, &long_cjk).1);
        // 3. 20K code decode with 1 OOB symbol every 200 tokens: never triggers > 4 in 64-tok window.
        let mut win = 0u64;
        for step in 0..5000 {
            let toks = if step % 50 == 0 { [99, 10, 11, 12] } else { [10, 11, 12, 13] };
            let (nw, keep) = update_short_oob(&in_set, win, &toks);
            assert!(keep, "scattered symbol at step {step} falsely disabled shortlist");
            win = nw;
        }
        // 4. Model switches to CJK during decode: disables within 5 OOB tokens.
        let (_, keep) = update_short_oob(&in_set, win, &[99, 99, 99, 99, 99]);
        assert!(!keep);
    }


    /// `reset` gives a grown slot's K/V back: the caches return to `kv0` positions and read zero, and the same prompt
    /// after it computes the bits it did before the shrink (also the control that the next test's bitwise
    /// comparison relies on).
    #[test]
    fn reset_shrinks_a_grown_slot() {
        with_growing_slot("reset_shrinks_a_grown_slot", |gm| {
            let (p, kv0) = (prompt(700, 0), gm.kv0);
            let first = gm.prefill(&p).unwrap();
            let grown = gm.kv_cap[0];
            assert!(grown > kv0 && grown >= p.len(), "cap {grown} after {} tokens", p.len());
            let lens: Vec<usize> = attn_kv(gm).iter().map(Vec::len).collect();
            gm.reset().unwrap();
            assert_eq!(gm.kv_cap[0], kv0);
            assert!(gm.pos == 0 && gm.saved_ids.is_empty() && gm.checkpoints.is_empty());
            for (i, (b, n)) in attn_kv(gm).iter().zip(&lens).enumerate() {
                assert_eq!(b.len(), n / grown * kv0, "buffer {i}");
                assert!(b.iter().all(|&x| x == 0), "buffer {i} is not zeroed");
            }
            let again = gm.prefill(&p).unwrap();
            assert_eq!(gm.kv_cap[0], grown);
            let diff = first.iter().zip(&again).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("reset_shrinks_a_grown_slot: max |dlogit| before and after the shrink {diff}");
            assert!(first == again, "the prompt after the shrink computes other logits (max diff {diff})");
        });
    }

    /// The serve flow of a reused prefix: a slot's state is saved at a grown K/V cap, another prompt parks it and
    /// resets the slot (which shrinks its K/V to `kv0`), and the first prompt again takes it back (`unpark` regrows
    /// the K/V and copies the parked rows in). The restored rows, the logits and 16 greedy tokens are those of the
    /// slot before it shrank.
    #[test]
    fn unpark_regrows_a_shrunk_slot() {
        with_growing_slot("unpark_regrows_a_shrunk_slot", |gm| {
            gm.cache_ram = 4 << 30;
            let resident = gm.cache.as_ref().map(|c| c.resident_count());
            let (p, q, kv0) = (prompt(700, 0), prompt(40, 5), gm.kv0);
            let k = p.len() - 1;
            let rows = |gm: &GpuModel| -> Vec<Vec<u8>> { let cap = gm.kv_cap[0]; attn_kv(gm).into_iter().map(|b| b[..b.len() / cap * k].to_vec()).collect() };
            let (l0, reused) = gm.prefill_cached(&p, 0, k).unwrap();
            let grown = gm.kv_cap[0];
            assert!(reused == 0 && grown > kv0, "reused {reused}, cap {grown}");
            let kv_want = rows(gm);
            let want = greedy(gm, &l0, 16);
            // Another prompt parks P's state and resets the slot.
            let (_, reused) = gm.prefill_cached(&q, 0, q.len() - 1).unwrap();
            assert_eq!(reused, 0);
            assert_eq!(gm.kv_cap[0], kv0, "the reset did not shrink the slot");
            assert!(gm.parked.len() == 1 && gm.parked[0].ids == p[..k], "P's state is not parked");
            // P again: its parked state comes back into the regrown K/V.
            let (l1, reused) = gm.prefill_cached(&p, 0, k).unwrap();
            assert_eq!(reused, k, "P's state was not taken back");
            assert_eq!(gm.kv_cap[0], grown);
            for (i, (a, b)) in rows(gm).iter().zip(&kv_want).enumerate() { assert!(a == b, "K/V buffer {i}: the restored rows differ"); }
            let diff = l0.iter().zip(&l1).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("unpark_regrows_a_shrunk_slot: max |dlogit| of the never-shrunk and the unparked slot {diff}");
            assert!(l0 == l1, "the unparked slot computes other logits (max diff {diff})");
            assert_eq!(greedy(gm, &l1, 16), want);
            assert_eq!(gm.cache.as_ref().map(|c| c.resident_count()), resident, "experts were released: placement changed");
        });
    }

    /// The positions of the slot's context checkpoints (the `sys` entry is not one).
    fn checkpoints_at(gm: &GpuModel) -> Vec<usize> { gm.checkpoints.iter().filter(|c| !c.sys).map(super::Checkpoint::n).collect() }

    /// A prompt that keeps only the first part of an earlier one starts from the context checkpoint inside that part
    /// (before, it started over), and what it computes is what the same prompt computes on a slot that never saw the
    /// earlier one: the logits are equal, and so are 16 greedy tokens.
    #[test]
    fn checkpoint_resume_is_a_fresh_prefill() {
        with_growing_slot("checkpoint_resume_is_a_fresh_prefill", |gm| {
            gm.cache_ram = 4 << 30;
            gm.set_ctx_checkpoints(8, 200);
            let (a, mut b) = (prompt(1500, 0), prompt(1500, 7));
            b[..800].copy_from_slice(&a[..800]);
            let (ka, kb) = (a.len() - 1, b.len() - 1);
            let (_, reused) = gm.prefill_cached(&a, 0, ka).unwrap();
            assert_eq!(reused, 0);
            let at = checkpoints_at(gm);
            let want = at.iter().copied().filter(|&n| n <= 800).max().unwrap_or_else(|| panic!("no checkpoint inside the first 800 tokens: {at:?}"));
            let (l1, reused) = gm.prefill_cached(&b, 0, kb).unwrap();
            assert_eq!(reused, want, "B did not start from its checkpoint");
            assert!(gm.checkpoints.iter().all(|c| b.starts_with(&c.ids)), "a checkpoint B does not continue stayed: {:?}", checkpoints_at(gm));
            let got = greedy(gm, &l1, 16);
            // The same prompt on a slot that never saw A.
            gm.reset().unwrap();
            let (l0, reused) = gm.prefill_cached(&b, 0, kb).unwrap();
            assert_eq!(reused, 0);
            let diff = l0.iter().zip(&l1).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            eprintln!("checkpoint_resume_is_a_fresh_prefill: resumed at {want}, max |dlogit| of the fresh and the resumed prompt {diff}");
            assert!(l0 == l1, "the prompt resumed from a checkpoint computes other logits (max diff {diff})");
            assert_eq!(greedy(gm, &l0, 16), got);
        });
    }

    /// The checkpoints go with the K/V rows they name: another conversation's prompt resets the slot (and parks the
    /// first conversation's state), and taking that parked state back replaces the rows, so the checkpoints of the
    /// conversation in between go too.
    #[test]
    fn checkpoints_go_with_the_kv_rows() {
        with_growing_slot("checkpoints_go_with_the_kv_rows", |gm| {
            gm.cache_ram = 4 << 30;
            gm.set_ctx_checkpoints(8, 200);
            let (a, c) = (prompt(1500, 0), prompt(1500, 9));
            let k = a.len() - 1;
            gm.prefill_cached(&a, 0, k).unwrap();
            assert!(!checkpoints_at(gm).is_empty(), "A took no checkpoints");
            let (_, reused) = gm.prefill_cached(&c, 0, k).unwrap();
            assert_eq!(reused, 0);
            assert!(gm.parked.iter().any(|p| p.ids == a[..k]), "A's state is not parked");
            assert!(!checkpoints_at(gm).is_empty(), "C took no checkpoints");
            let (_, reused) = gm.prefill_cached(&a, 0, k).unwrap();
            assert_eq!(reused, k, "A's parked state was not taken back");
            assert!(gm.checkpoints.is_empty(), "C's checkpoints survived the parked state's K/V rows: {:?}", checkpoints_at(gm));
        });
    }

    /// At most `--ctx-checkpoints` per slot (the oldest goes); none without room in `cache_ram`, none with 0.
    #[test]
    fn checkpoints_cap_and_cache_ram() {
        with_growing_slot("checkpoints_cap_and_cache_ram", |gm| {
            let (a, k) = (prompt(1500, 0), 1500 - 1);
            gm.cache_ram = 4 << 30;
            gm.set_ctx_checkpoints(2, 200);
            gm.prefill_cached(&a, 0, k).unwrap();
            let at = checkpoints_at(gm);
            assert!(at.len() == 2, "two checkpoints expected, {at:?}");
            let one = gm.checkpoints.iter().filter(|c| !c.sys).map(super::Checkpoint::bytes).max().unwrap();
            // A byte less than one checkpoint holds: none.
            gm.set_ctx_checkpoints(8, 200);
            gm.cache_ram = one - 1;
            gm.reset().unwrap();
            gm.prefill_cached(&a, 0, k).unwrap();
            assert!(checkpoints_at(gm).is_empty(), "a checkpoint without room in the share: {:?}", checkpoints_at(gm));
            // Exactly one fits: the oldest goes for each new one.
            gm.cache_ram = one;
            gm.reset().unwrap();
            gm.prefill_cached(&a, 0, k).unwrap();
            assert!(checkpoints_at(gm).len() == 1, "one checkpoint expected, {:?}", checkpoints_at(gm));
            // Off: none, and the slot holds nothing.
            gm.set_ctx_checkpoints(0, 8192);
            gm.cache_ram = 4 << 30;
            gm.reset().unwrap();
            gm.prefill_cached(&a, 0, k).unwrap();
            assert!(gm.checkpoints.is_empty(), "checkpoints with --ctx-checkpoints 0: {:?}", checkpoints_at(gm));
        });
    }

    /// A slot whose K/V cannot grow past `fail` positions keeps a sliding window and decodes on. Its reference is the
    /// same prompt on a slot that holds every position and attends through the same window (`kv_win` set by hand,
    /// nothing dropped): the windowed slot must give the same greedy tokens. The prompt is long enough that the QSA
    /// indexer selects blocks inside the window, and the decode slides the window again. Also prints where a fresh
    /// slot given only the window's last positions parts from it: that is not a sliding window of a model with
    /// stacked attention and DeltaNet layers (the window's first K/V rows saw the positions before it), so it is
    /// reported, not asserted.
    #[test]
    fn a_slot_that_cannot_grow_slides_its_window() {
        with_growing_slot_ctx("a_slot_that_cannot_grow_slides_its_window", 8192, |gm| {
            use std::sync::atomic::Ordering::Relaxed;
            // 7020 positions end the prefill 21 rows short of the cap the window gets (4096), so the decode slides too.
            let (p, n, fail) = (prompt(7020, 3), 40, 5632);
            let deltas = gm.layers.iter().filter(|l| matches!(l.mixer, super::Mixer::Delta { .. })).count();
            super::KV_FAIL_ABOVE.store(fail, Relaxed);
            // Without STRATA_KV_WINDOW the out-of-VRAM error stays.
            gm.kv_window_on = false;
            let off = gm.prefill(&p);
            gm.reset().unwrap();
            gm.kv_window_on = true;
            let first = gm.prefill(&p);
            super::KV_FAIL_ABOVE.store(usize::MAX, Relaxed);
            let off = off.err().expect("the slot opened a window without STRATA_KV_WINDOW");
            assert!(off.chain().any(|c| c.to_string().contains("no VRAM to grow")), "{off:#}");
            let first = first.unwrap();
            let (cap, w, drop) = (gm.kv_cap[0], gm.kv_win[0], gm.kv_drop[0]);
            eprintln!("windowed: cap {cap}, window {w}, dropped {drop} of {} positions; {deltas} DeltaNet layers", p.len());
            assert!(cap <= fail && w > 0 && w == cap - gm.kv_slack() && drop > 0, "no window: cap {cap}, window {w}, drop {drop}");
            let got = greedy_gpu(gm, &first, n);
            assert!(gm.kv_drop[0] > drop, "the decode did not slide the window (drop {drop})");
            // The last decode step's cell list (row 0, the last QSA layer): selective, and every cell inside the window.
            // A model without QSA (e.g. a dense test model) has no cell list to check.
            if let Some(q) = gm.qsa.as_ref() {
                let row = gm.pos - 1 - gm.kv_drop[0];
                let sel = gm.gpu.get::<i32>(&q.sel, 0, q.sst).unwrap();
                assert!(sel[0] >= 0, "the decode attended its window densely: QSA never selected");
                let cells = &sel[1..1 + sel[0] as usize];
                assert!(cells.iter().all(|&c| c as usize + w > row && c as usize <= row), "a QSA cell outside rows {} ..= {row}: {cells:?}", row + 1 - w);
            }
            // The reference: every position in the cache, the same window.
            gm.reset().unwrap();
            gm.kv_need(0, p.len() + n).unwrap();
            gm.kv_win[0] = w;
            gm.gpu.graph_clear().unwrap();
            let l_ref = gm.prefill(&p).unwrap();
            assert_eq!(gm.kv_drop[0], 0);
            let diff = first.iter().zip(&l_ref).fold(0f32, |a, (x, y)| a.max((x - y).abs()));
            let want = greedy_gpu(gm, &l_ref, n);
            eprintln!("a_slot_that_cannot_grow_slides_its_window: max |dlogit| after the prompt, windowed vs reference {diff}");
            eprintln!("  windowed  {got:?}\n  reference {want:?}");
            assert_eq!(got, want, "the windowed slot decodes other tokens than the reference window");
            // A fresh slot on the last `w` positions only.
            gm.reset().unwrap();
            let l_fresh = gm.prefill(&p[p.len() - w..]).unwrap();
            let fresh = greedy_gpu(gm, &l_fresh, n);
            match got.iter().zip(&fresh).position(|(a, b)| a != b) {
                Some(i) => eprintln!("  fresh on the last {w} positions parts at step {i}: {fresh:?}"),
                None => eprintln!("  fresh on the last {w} positions gives the same {n} tokens"),
            }
            gm.reset().unwrap();
        });
    }

    fn fake_buf(addr: u64, len: usize) -> super::Buf {
        super::Buf::new(addr, len, ())
    }

    #[test]
    fn kv_usage_gpu_only_host_all_and_partial() {
        let l0 = (vec![fake_buf(1, 10)], vec![fake_buf(2, 20)]);
        let l1 = (vec![fake_buf(3, 30)], vec![fake_buf(4, 40)]);
        let l2 = (vec![fake_buf(5, 50)], vec![fake_buf(6, 60)]);
        let stage = (fake_buf(7, 50), fake_buf(8, 60));
        let layers = [
            Some((l0.0.as_slice(), l0.1.as_slice())),
            Some((l1.0.as_slice(), l1.1.as_slice())),
            Some((l2.0.as_slice(), l2.1.as_slice())),
        ];

        // GPU-only: all layers in device_bytes, zero host_bytes.
        let gpu_only = super::measure_kv_usage(0, 3, layers, None, None, |_| false);
        assert_eq!(gpu_only.device_bytes, 210);
        assert_eq!(gpu_only.host_bytes, 0);
        assert_eq!(gpu_only.ledger_kv_bytes(false), 210);
        assert_eq!(gpu_only.ledger_kv_bytes(true), 210);

        // Host-all: model layers in host_bytes, kv_stage retained in device_bytes.
        let host_all = super::measure_kv_usage(0, 3, layers, None, Some(&stage), |_| true);
        assert_eq!(host_all.device_bytes, 110);
        assert_eq!(host_all.host_bytes, 210);
        assert_eq!(host_all.ledger_kv_bytes(false), 110);
        assert_eq!(host_all.ledger_kv_bytes(true), 320);

        // Partial host placement (layers 1..3 on host) + duplicate clone and view excluded.
        let dup_clone = l0.0[0].clone();
        let view = l0.1[0].view(0, 10).unwrap();
        let l0_dup = (vec![l0.0[0].clone(), dup_clone], vec![l0.1[0].clone(), view]);
        let partial_layers = [
            Some((l0_dup.0.as_slice(), l0_dup.1.as_slice())),
            Some((l1.0.as_slice(), l1.1.as_slice())),
            Some((l2.0.as_slice(), l2.1.as_slice())),
        ];
        let partial = super::measure_kv_usage(0, 3, partial_layers, None, Some(&stage), |il| il >= 1);
        assert_eq!(partial.device_bytes, 30 + 110);
        assert_eq!(partial.host_bytes, 180);
    }

    #[test]
    fn kv_usage_uses_global_indices_on_split_models() {
        // Model has 6 layers; this split part owns global layers 3..6 (local indices 0..3).
        let l3 = (vec![fake_buf(1, 100)], vec![fake_buf(2, 120)]);
        let l4 = (vec![fake_buf(3, 200)], vec![fake_buf(4, 240)]);
        let l5 = (vec![fake_buf(5, 300)], vec![fake_buf(6, 360)]);
        let layers = [
            Some((l3.0.as_slice(), l3.1.as_slice())),
            Some((l4.0.as_slice(), l4.1.as_slice())),
            Some((l5.0.as_slice(), l5.1.as_slice())),
        ];
        let on_host = |il: usize| il >= 4;
        let stage = (fake_buf(7, 300), fake_buf(8, 360));
        let usage = super::measure_kv_usage(3, 6, layers, None, Some(&stage), on_host);
        assert_eq!(usage.device_bytes, 220 + 660);
        assert_eq!(usage.host_bytes, 440 + 660);
    }

    #[test]
    fn kv_usage_keeps_mtp_on_device_even_when_all_layers_on_host() {
        let l0 = (vec![fake_buf(1, 40)], vec![fake_buf(2, 60)]);
        let mtp = (vec![fake_buf(3, 15)], vec![fake_buf(4, 25)]);
        let stage = (fake_buf(5, 40), fake_buf(6, 60));
        let layers = [Some((l0.0.as_slice(), l0.1.as_slice()))];
        // Even if on_host(_) returns true for il >= n_layer, MTP head KV stays in device_bytes.
        let usage = super::measure_kv_usage(
            0,
            1,
            layers,
            Some((mtp.0.as_slice(), mtp.1.as_slice())),
            Some(&stage),
            |_| true,
        );
        assert_eq!(usage.host_bytes, 100);
        assert_eq!(usage.device_bytes, 40 + 100);
        assert_eq!(usage.mtp_bytes, 40);
        assert_eq!(usage.stage_bytes, 100);
        assert_eq!(usage.ledger_kv_bytes(false), 140);
        assert_eq!(usage.ledger_kv_bytes(true), 240);
    }

    #[test]
    fn kv_usage_uma_ledger_reconciles_without_false_pressure() {
        let total = 2usize << 30;
        let free_at_open = 1800usize << 20;
        let mut ledger = crate::gpu_arena::DeviceLedger::new(
            total,
            free_at_open,
            256 << 20,
            true,
            crate::gpu_arena::StorageStrategy::Contiguous,
        );
        // Simulate dense streaming (#472) already recording 32 MiB pinned host memory.
        ledger.update_host_memory(0, 32 << 20, 0, 0);

        let usage = super::KvUsage { device_bytes: 100 << 20, host_bytes: 300 << 20, ..Default::default() };
        ledger.set_category(crate::gpu_arena::BudgetCategory::KvCache, usage.ledger_kv_bytes(ledger.uma));
        ledger.update_host_memory(0, 0, 0, usage.host_bytes);

        // Shared UMA pool drops by device + host KV (400 MiB): zero false external pressure.
        ledger.reconcile(free_at_open - (400 << 20));
        assert_eq!(ledger.external_pressure_bytes, 0);
        assert_eq!(ledger.budget.kv_cache_bytes, 400 << 20);
        assert_eq!(ledger.host_pinned_bytes, 32 << 20);
        assert_eq!(ledger.host_mapped_bytes, 300 << 20);
        assert!(ledger.budget.check_invariants());
    }

    #[test]
    fn kv_usage_counts_paged_pool_and_host_store() {
        let usage = super::KvUsage {
            device_bytes: 100 << 20,
            host_bytes: 32 << 20,
            stage_bytes: 16 << 20,
            mtp_bytes: 8 << 20,
            paged_device_bytes: 256 << 20,
            paged_host_bytes: 512 << 20,
        };
        // Discrete: only device-side KV (contiguous + paged pool) is charged to VRAM; the host store is host RAM.
        assert_eq!(usage.ledger_kv_bytes(false), (100 + 256) << 20);
        // UMA: the host-mapped contiguous and paged host stores share the same physical pool.
        assert_eq!(usage.ledger_kv_bytes(true), (100 + 256 + 32 + 512) << 20);
        let summary = super::format_kv_summary(usage, 4096, 1, false, 4096);
        assert!(summary.contains("356 MiB total"), "{summary}");
        assert!(summary.contains("256 MiB paged pool"), "{summary}");
        assert!(summary.contains("16 MiB staging"), "{summary}");
        assert!(summary.contains("host KV 544 MiB total"), "{summary}");
    }

    #[test]
    fn paged_pool_staging_and_replacement_peak_in_ledger_under_pressure() {
        use crate::gpu_arena::{BudgetCategory, DeviceLedger, StorageStrategy};
        let mut ledger = DeviceLedger::new(
            2usize << 30,
            1800usize << 20,
            256 << 20,
            false,
            StorageStrategy::Contiguous,
        );
        // Pool (resident slots + ring banks) is charged as KV; staging is its own device category.
        let usage = super::KvUsage {
            device_bytes: 64 << 20,
            stage_bytes: 32 << 20,
            paged_device_bytes: 256 << 20,
            paged_host_bytes: 128 << 20,
            ..Default::default()
        };
        ledger.set_category(BudgetCategory::ResidentDense, 864 << 20);
        ledger.set_category(BudgetCategory::KvCache, usage.ledger_kv_bytes(false));
        ledger.set_category(BudgetCategory::Staging, usage.stage_bytes);
        ledger.update_host_memory(0, 0, 0, usage.paged_host_bytes);
        ledger.reconcile((1800usize << 20) - (864 + 320 + 32) * (1 << 20));
        assert_eq!(ledger.external_pressure_bytes, 0);
        assert_eq!(ledger.budget.kv_cache_bytes, 320 << 20);
        assert_eq!(ledger.budget.staging_bytes, 32 << 20);
        assert_eq!(ledger.host_mapped_bytes, 128 << 20);
        assert!(ledger.budget.check_invariants());

        // A paged-pool replacement (old + new live at peak = +256 MiB) under external pressure:
        // first fails strict accounting, then fits after pressure eases or with the half-margin cushion.
        ledger.reconcile((1800usize << 20) - (864 + 320 + 32) * (1 << 20) - (200 << 20));
        assert_eq!(ledger.external_pressure_bytes, 200 << 20);
        assert_eq!(ledger.check_replacement_peak(256 << 20, false), Err(128 << 20));
        assert_eq!(ledger.pending_peak_bytes, 0);
        ledger.check_replacement_peak(256 << 20, true).unwrap();
        ledger.record_reservation_alloc(128 << 20).unwrap();
        ledger.commit_reservation(256 << 20).unwrap();
        ledger.clear_pending_peak();
        assert_eq!(ledger.budget.kv_cache_bytes, 256 << 20);
        assert!(ledger.budget.check_invariants());
    }

    #[test]
    fn kv_summary_reports_aggregate_device_host_staging_and_mtp_bytes() {
        let single = super::format_kv_summary(
            super::KvUsage { device_bytes: 256 << 20, ..Default::default() },
            4096,
            1,
            false,
            4096,
        );
        assert_eq!(single, "device KV 256 MiB total for 4096 tokens");

        let multi = super::format_kv_summary(
            super::KvUsage {
                device_bytes: 144 << 20,
                host_bytes: 1024 << 20,
                stage_bytes: 64 << 20,
                mtp_bytes: 16 << 20,
                paged_device_bytes: 0,
                paged_host_bytes: 0,
            },
            4096,
            4,
            false,
            4096,
        );
        assert_eq!(
            multi,
            "device KV 144 MiB total incl. 64 MiB staging, 16 MiB MTP, host KV 1024 MiB total across 4 slots, 4096 tokens/slot"
        );
        assert!(!multi.contains("in each of"));
    }
    #[test]
    fn parallel_slot_state_bytes_respects_host_kv_split_ranges_and_uma() {
        use crate::config::LayerKind;
        let kinds = [
            LayerKind::Delta,
            LayerKind::Attn,
            LayerKind::Attn,
            LayerKind::Delta,
            LayerKind::Attn,
        ];
        let delta = 10;
        let attn = 100;
        let on_host = |il: usize| il == 2 || il == 4;

        // Full model, discrete: excludes host-KV attn layers 2 and 4; keeps Delta 0,3 and attn 1.
        assert_eq!(super::slot_state_bytes(0..5, &kinds, delta, attn, false, on_host), 120);
        // Split range 2..5, discrete: uses global indices so attn 2 and 4 are excluded, Delta 3 kept.
        assert_eq!(super::slot_state_bytes(2..5, &kinds, delta, attn, false, on_host), 10);
        // UMA: host-KV attn layers share physical memory with the GPU so they remain counted.
        assert_eq!(super::slot_state_bytes(0..5, &kinds, delta, attn, true, on_host), 320);
        assert_eq!(super::slot_state_bytes(2..5, &kinds, delta, attn, true, on_host), 210);

        // Parallel slots (ns = 2): measure_kv_usage sums both slots per layer separately by pool.
        let l0 = (vec![fake_buf(1, 50), fake_buf(2, 50)], vec![fake_buf(3, 60), fake_buf(4, 60)]);
        let l1 = (vec![fake_buf(5, 50), fake_buf(6, 50)], vec![fake_buf(7, 60), fake_buf(8, 60)]);
        let layers = [
            Some((l0.0.as_slice(), l0.1.as_slice())),
            Some((l1.0.as_slice(), l1.1.as_slice())),
        ];
        let usage = super::measure_kv_usage(0, 2, layers, None, None, |il| il == 1);
        assert_eq!(usage.device_bytes, 220);
        assert_eq!(usage.host_bytes, 220);
    }

    /// End-to-end verification: Dense Qwen3 GGUF forward (`step` + `prefill`) on GPU matches CPU `Model` logits
    /// (including both `STRATA_METAL_XQ=1` and `STRATA_METAL_XQ=0` paths on macOS).
    #[test]
    fn dense_qwen3_gpu_matches_cpu() {
        let dir = std::env::temp_dir().join(format!("strata_dense_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tiny_dense.gguf");
        crate::testutil::make_qwen3(&path, 0);
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        let rel_err = |a: &[f32], b: &[f32]| -> f32 {
            let num: f32 = a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum();
            let den: f32 = b.iter().map(|y| y * y).sum();
            (num / den.max(1e-30)).sqrt()
        };

        let mut cpu_st = crate::model::State::new(&m.cfg);
        let decode_tokens = [1u32, 3, 5, 2, 7];
        let mut cpu_decode_logits = Vec::new();
        for &tok in &decode_tokens {
            cpu_decode_logits.push(m.step(&mut cpu_st, tok));
        }

        let prompt: Vec<u32> = (0..36u32).map(|i| (i * 3 + 1) % 8).collect();
        let mut cpu_pf_st = crate::model::State::new(&m.cfg);
        let mut cpu_pf_last = vec![];
        for &tok in &prompt {
            cpu_pf_last = m.step(&mut cpu_pf_st, tok);
        }

        #[cfg(target_os = "macos")]
        let modes: &[Option<bool>] = &[Some(true), Some(false)];
        #[cfg(not(target_os = "macos"))]
        let modes: &[Option<bool>] = &[None];

        for &mode in modes {
            let bk_res: anyhow::Result<Box<dyn crate::backend::Backend>> = match mode {
                #[cfg(target_os = "macos")]
                Some(force_xq) => crate::metal::Metal::new_with_xq(0, force_xq).map(|m| Box::new(m) as _),
                _ => crate::backend::open(None, 0),
            };
            if let Ok(bk) = bk_res {
                let mut gm = GpuModel::load(&m, bk, 64, 16, 0, 0).unwrap();
                gm.short = 0; // force prefill path as well
                let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).unwrap();
                // GPU stores F16 KV while CPU `Model` stores F32 KV (~2.8e-4 F16 rounding floor).
                for (i, &tok) in decode_tokens.iter().enumerate() {
                    let got = gm.step(tok).unwrap();
                    let err = rel_err(&got, &cpu_decode_logits[i]);
                    eprintln!("dense_qwen3_gpu_matches_cpu decode step {i} (mode={mode:?}): rel_l2={err:.3e}");
                    assert!(err <= 1e-3, "decode step {i} (mode={mode:?}): rel_l2 {err}");
                    assert_eq!(argmax(&got), argmax(&cpu_decode_logits[i]), "decode step {i} (mode={mode:?}) argmax mismatch");
                }
                gm.reset().unwrap();
                let got_pf = gm.prefill(&prompt).unwrap();
                let err_pf = rel_err(&got_pf, &cpu_pf_last);
                eprintln!("dense_qwen3_gpu_matches_cpu prefill 36 tokens (mode={mode:?}): rel_l2={err_pf:.3e}");
                assert!(err_pf <= 5e-3, "prefill 36 tokens (mode={mode:?}): rel_l2 {err_pf}");
                assert_eq!(argmax(&got_pf), argmax(&cpu_pf_last), "prefill 36 tokens (mode={mode:?}) argmax mismatch");
            } else {
                eprintln!("SKIP: no GPU backend");
            }
        }
        std::fs::remove_dir_all(&dir).ok();
    }
}

/// `--arena` on a discrete Vulkan card: the routed experts of `layers` move to host memory the GPU copies from
/// (`Weights::home_experts`, whose bytes it returns). Does nothing on other backends, and for layers that are there already.
fn home_experts(m: &Model, gpu: &dyn Backend, layers: impl Iterator<Item = usize>) -> (usize, usize) {
    let layers: Vec<usize> = layers.collect();
    if !m.w.g.moe.arena || gpu.copies_from_file() || !matches!(gpu.alloc_host_mapped(1 << 20), Ok(Some(_))) { return (0, 0); }
    if crate::expert_cache::experts_in_place(m, gpu, layers.iter().copied()) { return (0, 0); }
    m.w.home_experts(gpu, layers.into_iter(), usize::MAX)
}

/// `STRATA_KV_HOST=N`: the KV cache of the attention layers from block N on lives in host RAM (mapped pinned
/// memory the GPU reads over PCIe), freeing VRAM for a longer context. `all` = every layer. `cpu_reads`: the CPU
/// decodes this layer's attention, so the cache must stay coherent with it; otherwise only the GPU reads it.
fn kv_alloc(gpu: &dyn Backend, il: usize, bytes: usize, cpu_reads: bool) -> anyhow::Result<Buf> {
    if !crate::host_attn::on_host(il) { gpu.alloc(bytes) }
    else if cpu_reads { gpu.alloc_host(bytes) }
    else { gpu.alloc_host_gpu_reads(bytes) }
}

fn attn_kv_bufs(l: &Layer) -> Option<(&[Buf], &[Buf])> {
    match &l.mixer {
        Mixer::Attn { kc, vc, .. } => Some((kc.as_slice(), vc.as_slice())),
        _ => None,
    }
}

/// Measured KV cache allocations split by backing memory pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct KvUsage {
    /// Device-resident KV cache allocations (including MTP head KV and any `kv_stage` buffer pair).
    device_bytes: usize,
    /// Host-RAM KV cache allocations (`STRATA_KV_HOST`).
    host_bytes: usize,
    stage_bytes: usize,
    mtp_bytes: usize,
    /// Paged KV streaming device pool + ring banks (`--kv-stream`).
    paged_device_bytes: usize,
    /// Paged KV streaming pinned host store.
    paged_host_bytes: usize,
}

impl KvUsage {
    /// Bytes to charge to `BudgetCategory::KvCache`: on UMA, host-mapped KV shares physical memory
    /// with the GPU so both pools count against the shared budget; on discrete GPUs only device KV
    /// (plus MTP head KV and `kv_stage`) counts against VRAM.
    fn ledger_kv_bytes(self, uma: bool) -> usize {
        let device = self.device_bytes.saturating_add(self.paged_device_bytes);
        if uma {
            device.saturating_add(self.host_bytes).saturating_add(self.paged_host_bytes)
        } else {
            device
        }
    }
}

/// VRAM the paged KV pool holds: the layers' resident slots plus the two ping-pong ring banks.
fn paged_pool_bytes(lay: &crate::kv_pool::KvLayout) -> usize {
    let cell = lay.page_size * (lay.k_row + lay.v_row);
    lay.n_layers * lay.n_slots * cell + 2 * lay.n_ring * cell
}

/// Collect unique owned device and host KV allocations across `layers` (starting at global index
/// `first_layer`), an optional MTP head layer (always device-resident at `il >= n_layer`), and an
/// optional `kv_stage` VRAM buffer pair. Paged-stream pool bytes are added by the caller from the
/// pool layout (`paged_pool_bytes`).
fn measure_kv_usage<'a>(
    first_layer: usize,
    n_layer: usize,
    layers: impl IntoIterator<Item = Option<(&'a [Buf], &'a [Buf])>>,
    mtp: Option<(&'a [Buf], &'a [Buf])>,
    kv_stage: Option<&'a (Buf, Buf)>,
    on_host: impl Fn(usize) -> bool,
) -> KvUsage {
    let mut dev = arena::OwnedAllocTracker::default();
    let mut host = arena::OwnedAllocTracker::default();
    for (il, kv) in (first_layer..).zip(layers) {
        let Some((kc, vc)) = kv else { continue };
        let tracker = if il < n_layer && on_host(il) { &mut host } else { &mut dev };
        for b in kc.iter().chain(vc.iter()) {
            tracker.record(b, b.len());
        }
    }
    let model_device_bytes = dev.bytes();
    if let Some((kc, vc)) = mtp {
        for b in kc.iter().chain(vc.iter()) {
            dev.record(b, b.len());
        }
    }
    let with_mtp = dev.bytes();
    if let Some((k, v)) = kv_stage {
        dev.record(k, k.len());
        dev.record(v, v.len());
    }
    KvUsage {
        device_bytes: dev.bytes(),
        host_bytes: host.bytes(),
        stage_bytes: dev.bytes() - with_mtp,
        mtp_bytes: with_mtp - model_device_bytes,
        paged_device_bytes: 0,
        paged_host_bytes: 0,
    }
}

/// Format an unambiguous aggregate KV memory summary describing total device KV (including any
/// `kv_stage` VRAM pair and MTP head KV) and total host-RAM KV across all slots.
fn format_kv_summary(
    kv_usage: KvUsage,
    kv0: usize,
    ns: usize,
    grow: bool,
    ctx: usize,
) -> String {
    let mb = |b: usize| b as f64 / 1048576.0;
    let mut incl = Vec::new();
    if kv_usage.stage_bytes > 0 {
        incl.push(format!("{:.0} MiB staging", mb(kv_usage.stage_bytes)));
    }
    if kv_usage.mtp_bytes > 0 {
        incl.push(format!("{:.0} MiB MTP", mb(kv_usage.mtp_bytes)));
    }
    if kv_usage.paged_device_bytes > 0 {
        incl.push(format!("{:.0} MiB paged pool", mb(kv_usage.paged_device_bytes)));
    }
    let incl_s = if incl.is_empty() {
        String::new()
    } else {
        format!(" incl. {}", incl.join(", "))
    };
    let host_total = kv_usage.host_bytes.saturating_add(kv_usage.paged_host_bytes);
    let host_s = if host_total > 0 {
        format!(", host KV {:.0} MiB total", mb(host_total))
    } else {
        String::new()
    };
    let span_s = if ns > 1 {
        format!("across {ns} slots, {kv0} tokens/slot")
    } else {
        format!("for {kv0} tokens")
    };
    let grow_s = if grow {
        format!(", growing to {ctx} on demand")
    } else {
        String::new()
    };
    format!("device KV {:.0} MiB total{incl_s}{host_s} {span_s}{grow_s}",
        mb(kv_usage.device_bytes.saturating_add(kv_usage.paged_device_bytes)))
}

/// Per-slot device state bytes for `--parallel` budget estimation across `range`.
/// Host-KV attention layers are excluded on discrete GPUs (`!uma`), while on UMA they still
/// share physical memory with the GPU and remain counted.
fn slot_state_bytes(
    range: std::ops::Range<usize>,
    layers: &[LayerKind],
    delta_bytes: usize,
    attn_kv_bytes: usize,
    uma: bool,
    on_host: impl Fn(usize) -> bool,
) -> usize {
    range
        .map(|il| match layers[il] {
            LayerKind::Delta => delta_bytes,
            LayerKind::Attn if !uma && on_host(il) => 0,
            LayerKind::Attn => attn_kv_bytes,
        })
        .sum()
}
