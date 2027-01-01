//! CUDA KVBits, fixed Qwen3-4B layout. The wrapper owns the model after
//! compaction. Normal prefill, rollback and slot operations require full KV.
use super::{GpuModel, Layer, Mixer};
use crate::{
    backend::{Backend, Buf},
    cuda::Gpu,
    model::Model,
};
use anyhow::{Result, ensure};
use cudarc::{
    cublas::{CudaBlas, sys as cb},
    driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg},
};
use std::{collections::HashMap, path::Path, sync::Arc};

const ROW: usize = 2048;
const KEEP: usize = 132;
const TILE: usize = 512;
const HEADER: u64 = 8 + 4096 * 4;
const ENCODER: u64 = 8 + 16 * 4 + 3 * 4096;
const WK: u64 = ENCODER + 2048 * 1536 * 2;
const WV: u64 = WK + 1024 * 1536 * 2;
const LAYER: u64 = WV + 1024 * 1536 * 2;

// Keep the full prefill cache in one dedicated allocation. Small long-lived
// allocations interleaved with these rows can pin CUDA pool pages after free.
struct PrefillSlab(Arc<cudarc::driver::CudaContext>, u64);

impl Drop for PrefillSlab {
    fn drop(&mut self) {
        if self.0.bind_to_thread().is_ok() {
            // SAFETY: the last Buf view owns this synchronous allocation.
            let _ = unsafe { cudarc::driver::result::free_sync(self.1) };
        }
    }
}

pub(super) struct PrefillKv {
    pub(super) slab: Buf,
    shared: bool,
}

impl PrefillKv {
    pub(super) fn view(&self, layer: usize, side: usize, bytes: usize) -> Result<Buf> {
        let layer = if self.shared { 0 } else { layer };
        self.slab.view((2 * layer + side) * bytes, bytes)
    }
}

pub(super) struct Cache {
    stream: Arc<CudaStream>,
    kernels: HashMap<&'static str, CudaFunction>,
    blas: CudaBlas,
    weights: Buf,
    codes: Buf,
    work: Buf,
    rotations: Buf,
    partial: Buf,

    pub(super) base: i32,
    pub(super) only_layer: Option<usize>,
    observations: Option<Buf>,
    dropped: usize,
    splits: i32,
}

// All pointer arguments refer to buffers owned by Cache or the enclosing
// GpuModel on the same stream. The captured forward reads position on device.
macro_rules! run {
    ($c:expr,$name:literal,$x:expr,$y:expr,$z:expr,$threads:expr,$($arg:expr),+) => {{
        let cfg=LaunchConfig{grid_dim:($x as u32,$y as u32,$z as u32),block_dim:($threads,1,1),shared_mem_bytes:0};
        unsafe { $c.stream.launch_builder(&$c.kernels[$name])$(.arg(&$arg))+.launch(cfg)?; }
    }};
}

impl Cache {
    fn new(g: &Gpu, path: &Path, ctx: usize) -> Result<Self> {
        ensure!(g.kv_mode == 0, "KVBits needs F16 prefill");
        let cc = g.ctx.compute_capability()?;
        let arch = format!("sm_{}{}", cc.0, cc.1);
        ensure!(cc.0 >= 8, "KVBits Tensor Core decode needs sm_80 or newer");
        let module = g.ctx.load_module(crate::cuda::ptx(
            include_str!("../cuda/kvbits.cu"),
            &arch,
            cc,
        )?)?;
        let mut kernels = HashMap::new();
        for name in [
            "prepare",
            "init_bias",
            "scatter",
            "pack",
            "store",
            "query",
            "angles",
            "score_rows",
            "normalize_rows",
            "accumulate_rows",
            "exact",
            "online",
            "merge",
            "value",
            "output",
        ] {
            kernels.insert(name, module.load_function(name)?);
        }
        let bytes = std::fs::read(path)?;
        ensure!(
            bytes.len() as u64 == HEADER + 36 * LAYER && &bytes[..8] == b"KVB1Q3-4",
            "invalid Qwen3-4B codec"
        );
        for block in bytes[HEADER as usize..].chunks_exact(LAYER as usize) {
            let start = u32::from_le_bytes(block[..4].try_into()?);
            ensure!(
                (256..4096).contains(&start) && start % 32 == 0,
                "invalid band"
            );
        }
        let weights = g.alloc(bytes.len())?;
        g.htod(&bytes, &weights, 0)?;
        // Two blocks per split, with space for 16 sets of softmax statistics.
        let sms = g.ctx.attribute(
            cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
        )?;
        let splits = (sms as usize / 2).clamp(2, 16);
        ensure!(unsafe { cb::is_culib_present() }, "KVBits needs cuBLAS");
        let cache = Self {
            stream: g.stream.clone(),
            kernels,
            blas: CudaBlas::new(g.stream.clone())?,
            weights,
            codes: g.alloc((ctx + 16) * ROW)?,
            work: g.alloc(TILE * (4096 * 4 + 2048 * 2 + 1536 * 4))?,
            rotations: g.alloc((ctx + 16) * 128 * 2)?,
            partial: g.alloc((32 * 1536 * 4 * splits).max(ctx * 4))?,
            base: 0,
            only_layer: None,
            observations: None,
            dropped: 0,
            splits: splits as i32,
        };
        run!(
            cache,
            "angles",
            ctx + 16,
            1,
            1,
            64,
            cache.rotations.addr(),
            0u64,
            0i32,
            0i32
        );
        Ok(cache)
    }

    // Two batches of 32 heads plus one running sum per historical row.
    pub(super) fn observe(&self, q: u64, kc: u64, pos: usize, t: usize) -> Result<()> {
        let Some(buf) = &self.observations else {
            return Ok(());
        };
        let n = buf.len() / (65 * 4);
        let scores = buf.addr();
        let votes = scores + (64 * n * 4) as u64;
        for start in ((n + KEEP - 8).max(pos)..pos + t).step_by(2) {
            let count = (pos + t - start).min(2);
            let query = q + ((start - pos) * 4096 * 4) as u64;
            run!(
                self,
                "score_rows",
                n.div_ceil(8),
                8,
                count,
                256,
                query,
                kc,
                scores,
                n as i32
            );
            run!(
                self,
                "normalize_rows",
                32 * count,
                1,
                1,
                256,
                scores,
                n as i32
            );
            run!(
                self,
                "accumulate_rows",
                n.div_ceil(256),
                1,
                1,
                256,
                scores,
                votes,
                n as i32,
                (32 * count) as i32
            );
        }
        Ok(())
    }

    fn encode(
        &self,
        layers: &[Layer],
        row: usize,
        first: usize,
        n: usize,
        positions: u64,
    ) -> Result<()> {
        let h = self.work.addr();
        ensure!(
            n > 0 && n <= TILE && first + n <= self.codes.len() / ROW,
            "invalid codec tile"
        );
        run!(
            self,
            "init_bias",
            n * 16,
            1,
            1,
            256,
            h,
            self.weights.addr() + 8
        );
        for (il, l) in layers.iter().enumerate() {
            self.project_layer(il, l, row, first, n, positions, h)?;
        }
        run!(
            self,
            "pack",
            n * 8,
            1,
            1,
            256,
            h,
            self.codes.addr() + (first * ROW) as u64,
            0u64
        );
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn project_layer(
        &self,
        il: usize,
        l: &Layer,
        row: usize,
        first: usize,
        n: usize,
        positions: u64,
        h: u64,
    ) -> Result<()> {
        use cb::{cublasOperation_t::CUBLAS_OP_N, cudaDataType::*};
        let x = self.work.addr() + (TILE * 4096 * 4) as u64;
        let p = x + (TILE * 2048 * 2) as u64;
        let Mixer::Attn { kc, vc, .. } = &l.mixer else {
            anyhow::bail!("expected full attention")
        };
        let w = self.weights.addr() + HEADER + il as u64 * LAYER;
        let off = (row * ROW) as u64;
        ensure!(
            (row + n) * ROW <= kc[0].len().min(vc[0].len()),
            "KV row out of bounds"
        );
        run!(
            self,
            "prepare",
            n,
            4,
            1,
            256,
            kc[0].addr() + off,
            vc[0].addr() + off,
            w + 72,
            x,
            (first + 4 + self.dropped) as i32,
            positions
        );
        let alpha = 1f32;
        let beta = 0f32;
        // [n,2048] @ [2048,1536], transposed for column-major cuBLAS.
        let status = unsafe {
            cb::cublasGemmEx(
                *self.blas.handle(),
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                1536,
                n as i32,
                2048,
                (&alpha as *const f32).cast(),
                (w + ENCODER) as *const _,
                CUDA_R_16F,
                1536,
                x as *const _,
                CUDA_R_16F,
                2048,
                (&beta as *const f32).cast(),
                p as *mut _,
                CUDA_R_32F,
                1536,
                cb::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cb::cublasGemmAlgo_t::CUBLAS_GEMM_DFALT,
            )
        };
        ensure!(
            status == cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "KVBits projection failed {status:?}"
        );
        run!(self, "scatter", n, 6, 1, 256, h, p, w);
        Ok(())
    }

    pub(super) fn attend(
        &self,
        il: usize,
        q: u64,
        k: u64,
        v: u64,
        kc: u64,
        vc: u64,
        out: u64,
        step: u64,
    ) -> Result<()> {
        let w = self.weights.addr() + HEADER + il as u64 * LAYER;
        let z = self.codes.addr();
        let u = self.work.addr();
        let stats = u + 32 * 1664 * 4;
        let exact = stats + 32 * 16 * 8;
        let tmp = self.partial.addr();
        let parts = self.splits;
        run!(self, "store", 4, 1, 1, 256, k, v, kc, vc, step, self.base);
        run!(
            self,
            "query",
            13,
            8,
            1,
            128,
            q,
            w + WK,
            w + 8,
            u,
            w + 72,
            w + 72 + 4096,
            exact
        );
        run!(self, "exact", 32, 1, 1, 256, q, kc, vc, exact, step);
        run!(
            self,
            "online",
            parts,
            2,
            1,
            384,
            u,
            z,
            w,
            self.rotations.addr(),
            tmp,
            stats,
            exact,
            step,
            self.dropped as i32
        );
        run!(self, "merge", 12, 32, 1, 128, tmp, u, stats, exact, parts);
        run!(self, "value", 24, 8, 1, 128, u, w + WV, tmp);
        run!(
            self,
            "output",
            32,
            1,
            1,
            128,
            tmp,
            w + 40,
            w + 72 + 8192,
            exact,
            out
        );
        Ok(())
    }
}

fn select_positions(scores: &[f32], keep: usize) -> Vec<u32> {
    let mut rows: Vec<_> = (0..scores.len()).collect();
    if keep < rows.len() {
        rows.select_nth_unstable_by(keep, |&a, &b| {
            scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
        });
        rows.truncate(keep);
        rows.sort_unstable();
    }
    rows.into_iter().map(|t| t as u32 + 4).collect()
}

impl Cache {
    fn select(&mut self, g: &dyn Backend, count: usize, kept: usize) -> Result<u64> {
        if kept == count {
            return Ok(0);
        }
        let observations = self.observations.take().unwrap();
        let votes = g.get::<f32>(&observations, 64 * count, count)?;
        ensure!(
            votes.iter().all(|v| v.is_finite()) && votes.iter().any(|&v| v > 0.),
            "missing prompt attention scores"
        );
        // Preserve absolute RoPE positions. The decode scratch remains free until step().
        g.put(&select_positions(&votes, kept), &self.partial, 0)?;
        run!(
            self,
            "angles",
            self.rotations.len() / 256,
            1,
            1,
            64,
            self.rotations.addr(),
            self.partial.addr(),
            kept as i32,
            (count - kept) as i32
        );
        Ok(self.partial.addr())
    }
}

fn compact(g: &dyn Backend, l: &mut Layer, pos: usize) -> Result<()> {
    let Mixer::Attn { kc, vc, .. } = &mut l.mixer else {
        anyhow::bail!("expected attention")
    };
    for buf in [&mut kc[0], &mut vc[0]] {
        let small = g.alloc(KEEP * ROW)?;
        g.dtod(buf, 0, &small, 0, pos.min(4) * ROW)?;
        let tail = pos.saturating_sub(4).min(128);
        if tail > 0 {
            g.dtod(buf, (pos - tail) * ROW, &small, 4 * ROW, tail * ROW)?;
        }
        *buf = small;
    }
    Ok(())
}

// Invert the usual chunk/layer loop. A layer sees every earlier key and
// value. Accumulate its contribution to each token's code before the next
// layer overwrites the shared KV slab. Hidden rows between layers live on CPU.
fn layerwise_prefill(m: &mut GpuModel<'_>, ids: &[u32], kept: usize) -> Result<Vec<f32>> {
    let count = ids.len().saturating_sub(KEEP);
    let h = m.gpu.alloc(count.max(1) * 4096 * 4)?;
    if count > 0 {
        let c = m.kvbits.as_ref().unwrap();
        run!(
            c,
            "init_bias",
            count * 16,
            1,
            1,
            256,
            h.addr(),
            c.weights.addr() + 8
        );
    }
    m.pf_set(TILE)?;
    m.gpu.graph_clear()?;
    let mut hidden: Vec<Vec<f32>> = vec![Vec::new(); ids.len().div_ceil(TILE)];
    for il in 0..m.layers.len() {
        m.pos = 0;
        m.kvbits.as_mut().unwrap().only_layer = Some(il);
        for (tokens, x) in ids.chunks(TILE).zip(&mut hidden) {
            let mut out = super::prefill::HandOut::default();
            let input = if il == 0 {
                None
            } else {
                Some((x.as_slice(), &[][..]))
            };
            m.prefill_chunk_to(tokens, input, None, Some(&mut out))?;
            *x = out.xs;
        }
        ensure!(m.pos == ids.len(), "incomplete layer prefill");
        let cache = m.kvbits.as_ref().unwrap();
        for first in (0..count).step_by(TILE) {
            cache.project_layer(
                il,
                &m.layers[il],
                4 + first,
                first,
                TILE.min(count - first),
                0,
                h.addr() + (first * 4096 * 4) as u64,
            )?;
        }
        compact(&*m.gpu, &mut m.layers[il], m.pos)?;
        eprintln!("KVBits prefill layer {}/{}", il + 1, m.layers.len());
    }
    let cache = m.kvbits.as_mut().unwrap();
    cache.only_layer = None;
    let positions = cache.select(&*m.gpu, count, kept)?;
    if kept > 0 {
        run!(
            cache,
            "pack",
            kept * 8,
            1,
            1,
            256,
            h.addr(),
            cache.codes.addr(),
            positions
        );
    }
    m.prefill_logits()
}

/// Single-slot CUDA comparison runner. None selects the engine's regular KV mode.
pub struct Trial<'a> {
    model: GpuModel<'a>,
    pending: Option<Box<Cache>>,
    ready: bool,
    started: bool,
    layerwise: bool,
}

impl Drop for Trial<'_> {
    fn drop(&mut self) {
        // Drain both graph branches and destroy recorded pointer arguments
        // before any async frees of the weights or compact cache.
        let _ = self.model.gpu.sync_freed();
        let _ = self.model.gpu.graph_clear();
        if let Some(cache) = &self.model.kvbits {
            let _ = cache.stream.context().synchronize();
        }
    }
}

impl<'a> Trial<'a> {
    pub fn new(m: &'a Model<'a>, ctx: usize, codec: Option<&Path>) -> Result<Self> {
        Self::load(m, ctx, codec, false)
    }

    /// Offline throughput experiment. Positions past 32K extrapolate unscaled RoPE.
    pub fn new_layerwise(m: &'a Model<'a>, ctx: usize, codec: &Path) -> Result<Self> {
        Self::load(m, ctx, Some(codec), true)
    }

    fn load(m: &'a Model<'a>, ctx: usize, codec: Option<&Path>, layerwise: bool) -> Result<Self> {
        let c = &m.cfg;
        let limit = if layerwise { 262144 } else { 32768 };
        ensure!(
            (1..=limit).contains(&ctx)
                && c.arch == "qwen3"
                && c.n_layer == 36
                && c.n_embd == 2560
                && c.n_head == 32
                && c.n_head_kv == 8
                && c.head_dim == 128
                && c.n_rot == 128
                && c.rope_base == 1e6
                && !c.is_moe()
                && !c.swa.iter().any(|&v| v)
                && !c.q_gate
                && m.loras.is_empty()
                && m.w.lora_baked.is_empty(),
            "expected Qwen3-4B at <={limit} tokens"
        );
        ensure!(!(0..36).any(crate::host_attn::on_host), "disable host KV");
        // The prefill scratch plan uses vectorized loads on row boundaries.
        let ctx = ctx.next_multiple_of(16);
        let gpu = Gpu::new(0)?;
        let pending = codec
            .map(|p| Cache::new(&gpu, p, ctx).map(Box::new))
            .transpose()?;
        let slab = if pending.is_some() {
            ensure!(
                std::env::var_os("STRATA_KV_GROW_MOE").is_none(),
                "disable KV growth"
            );
            let bytes = ctx * ROW * if layerwise { 2 } else { 72 };
            gpu.ctx.bind_to_thread()?;
            // SAFETY: the owner frees the allocation after all views are gone.
            let ptr = unsafe { cudarc::driver::result::malloc_sync(bytes)? };
            Some(PrefillKv {
                slab: Buf::new(ptr, bytes, PrefillSlab(gpu.ctx.clone(), ptr)),
                shared: layerwise,
            })
        } else {
            None
        };
        let mut model = GpuModel::load_part_with_placement(
            m,
            Box::new(gpu),
            ctx,
            512,
            512 << 20,
            0,
            0..36,
            1,
            None,
            false,
            None,
            None,
            slab,
        )?;
        ensure!(
            !model.paged_kv() && model.layers.len() == 36,
            "expected contiguous single-device KV"
        );
        model.kv_need(0, ctx)?;
        model.gpu.sync_freed()?;
        Ok(Self {
            model,
            pending,
            ready: false,
            started: false,
            layerwise,
        })
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill_with_keep(ids, 100)
    }

    /// Percent applies only to historical prompt rows. Decode never evicts compressed rows.
    pub fn prefill_with_keep(&mut self, ids: &[u32], percent: usize) -> Result<Vec<f32>> {
        ensure!(
            (1..=100).contains(&percent) && (percent == 100 || self.pending.is_some()),
            "expected 1..=100 and a codec for pruning"
        );
        let m = &mut self.model;
        ensure!(
            !self.started && m.pos == 0 && !ids.is_empty() && ids.len() <= m.ctx,
            "expected a fresh trial and valid prompt"
        );
        // A failed pass may already have replaced part of the prefill cache.
        self.started = true;
        let count = ids.len().saturating_sub(KEEP);
        let kept = (count * percent).div_ceil(100);
        if kept < count {
            self.pending.as_mut().unwrap().observations = Some(m.gpu.alloc(65 * count * 4)?);
        }
        let logits = if self.layerwise {
            m.kvbits = self.pending.take();
            layerwise_prefill(m, ids, kept)?
        } else {
            if kept < count {
                m.kvbits = self.pending.take();
            }
            let logits = m.prefill(ids)?;
            ensure!(m.pos == ids.len(), "incomplete prefill");
            if let Some(mut cache) = self.pending.take().or_else(|| m.kvbits.take()) {
                m.gpu.graph_clear()?;
                let positions = cache.select(&*m.gpu, count, kept)?;
                for first in (0..kept).step_by(TILE) {
                    let (row, map) = if positions != 0 {
                        (0, positions + 4 * first as u64)
                    } else {
                        (4 + first, 0)
                    };
                    cache.encode(&m.layers, row, first, TILE.min(kept - first), map)?;
                }
                for l in &mut m.layers {
                    compact(&*m.gpu, l, m.pos)?;
                }
                m.kvbits = Some(cache);
            }
            logits
        };
        if let Some(c) = &mut m.kvbits {
            c.base = m.pos.max(KEEP) as i32;
            c.dropped = count - kept;
        }
        m.gpu.sync_freed()?;
        self.ready = true;
        Ok(logits)
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let m = &mut self.model;
        ensure!(
            self.ready && m.pos < m.ctx,
            "prefill required or context full"
        );
        if let Some(c) = &m.kvbits
            && m.pos >= c.base as usize
        {
            let offset = m.pos - c.base as usize;
            if offset % 16 == 0 {
                c.encode(&m.layers, 4 + offset % 128, m.pos - KEEP - c.dropped, 16, 0)?;
            }
        }
        m.step(token)
    }

    /// Byte lengths of the actual device allocations specific to each cache.
    pub fn cache_bytes(&self) -> usize {
        let mut size = 0;
        for l in &self.model.layers {
            if let Mixer::Attn { kc, vc, .. } = &l.mixer {
                size += kc[0].len() + vc[0].len();
                // Before layer-wise prefill every layer views the same K/V pair.
                if self.layerwise && !self.started {
                    break;
                }
            }
        }
        if let Some(c) = self.model.kvbits.as_ref().or(self.pending.as_ref()) {
            for b in [&c.weights, &c.codes, &c.work, &c.rotations, &c.partial] {
                size += b.len();
            }
        }
        size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    #[test]
    fn keeps_original_positions_and_breaks_ties_by_age() {
        let scores = [0.1, 0.5, 0.2, 0.8, 0.5];
        assert_eq!(select_positions(&scores, 2), [5, 7]);
        assert_eq!(select_positions(&scores, 5), [4, 5, 6, 7, 8]);
    }

    #[test]
    #[ignore = "requires CUDA, STRATA_KVB_CODEC and STRATA_KVB_REFERENCE"]
    fn cuda_attention_matches_upstream() -> Result<()> {
        let gpu = Gpu::new(0)?;
        let mut cache = Cache::new(&gpu, Path::new(&std::env::var("STRATA_KVB_CODEC")?), 144)?;
        let g: &dyn Backend = &gpu;
        let bytes = std::fs::read(std::env::var("STRATA_KVB_REFERENCE")?)?;
        // Skip the encoder inputs. Three codes and 132 exact rows correspond
        // to the attention query at position 134, with slot four overwritten.
        let mut data = &bytes[36 * 2 * 3 * ROW..];
        g.htod(data.split_off(..3 * ROW).unwrap(), &cache.codes, 0)?;
        cache.base = 134;
        let step = g.alloc(8)?;
        g.put(&[134i32, 0], &step, 0)?;
        let q = g.alloc(4096 * 4)?;
        let out = g.alloc(4096 * 4)?;
        for il in [0, 35] {
            g.htod(data.split_off(..4096 * 4).unwrap(), &q, 0)?;
            let mut rows = || -> Result<(Buf, Buf)> {
                let exact = data.split_off(..KEEP * ROW).unwrap();
                let buf = g.alloc(KEEP * ROW)?;
                g.htod(exact, &buf, 0)?;
                let input = g.alloc(1024 * 4)?;
                let current: Vec<_> = exact[4 * ROW..5 * ROW]
                    .chunks_exact(2)
                    .map(|pair| f16::from_le_bytes([pair[0], pair[1]]).to_f32())
                    .collect();
                g.put(&current, &input, 0)?;
                Ok((buf, input))
            };
            let (kc, k) = rows()?;
            let (vc, v) = rows()?;
            cache.attend(
                il,
                q.addr(),
                k.addr(),
                v.addr(),
                kc.addr(),
                vc.addr(),
                out.addr(),
                step.addr(),
            )?;
            let got = g.get::<f32>(&out, 0, 4096)?;
            let reference = data
                .split_off(..4096 * 4)
                .unwrap()
                .chunks_exact(4)
                .map(|x| f32::from_le_bytes(x.try_into().unwrap()));
            // Tensor Cores round the projected query, rotary table and
            // probabilities to F16. Bound both individual and aggregate error.
            let (mut max, mut error, mut norm) = (0f32, 0f32, 0f32);
            for (a, b) in got.iter().zip(reference) {
                max = max.max((a - b).abs());
                error += (a - b).powi(2);
                norm += b * b;
            }
            let relative = (error / norm).sqrt();
            eprintln!("CUDA layer {il} max absolute error {max}, relative L2 {relative}");
            assert!(max < 2e-3 && relative < 1e-3);
        }
        assert!(data.is_empty());
        // Split the eight queries across two chunks. Only row 6 has a
        // nonzero key. Its logit is ln(2), so it gets twice the votes.
        cache.observations = Some(g.alloc(65 * 3 * 4)?);
        let queries = g.alloc(5 * 4096 * 4)?;
        g.put(&vec![2f32.ln() / 128f32.sqrt(); 5 * 4096], &queries, 0)?;
        let keys = g.alloc(7 * ROW)?;
        g.put(&[f16::ONE.to_bits(); 1024], &keys, 6 * 1024)?;
        cache.observe(queries.addr(), keys.addr(), 127, 3)?;
        cache.observe(queries.addr(), keys.addr(), 130, 5)?;
        let votes = g.get::<f32>(cache.observations.as_ref().unwrap(), 64 * 3, 3)?;
        for (got, expected) in votes.iter().zip([64., 64., 128.]) {
            assert!((got - expected).abs() < 1e-3);
        }

        Ok(())
    }
}
