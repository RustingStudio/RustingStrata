//! Q4SHR001 packed history for single-request Qwen4 CUDA or Vulkan decode.
use super::{GpuModel, Mixer};
use crate::backend::{Backend, Buf};
use anyhow::{Context, Result, ensure};
use cudarc::{
    cublas::{CudaBlas, sys as cb},
    driver::{CudaFunction, CudaStream, LaunchConfig, PushKernelArg},
};
use ring::digest::{SHA256, digest};
use serde_json::{Value, json};
use std::{path::Path, sync::Arc};

const WIDTH: usize = 512;
const ROW: usize = WIDTH * 2;
const PLANES: usize = 20;
const LAYERS: [usize; 10] = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39];
const SINKS: usize = 4;
const TAIL: usize = 128;
// The encoder reads the native attention cache in place. Each quantized
// head stores 256 codes followed by eight half-precision scale factors.
#[derive(Clone, Copy)]
struct Input {
    mode: u32,
    bytes: usize,
}

impl Input {
    fn new(model: &GpuModel<'_>) -> Result<Self> {
        let mode = model.kv_kind.0.parse::<u32>()?;
        let bytes = match mode {
            0 => ROW,
            1 => WIDTH + WIDTH / 16,
            2 => WIDTH / 2 + WIDTH / 16,
            _ => anyhow::bail!("unsupported codec input format"),
        };
        ensure!(
            model.kv_kind.0 == model.kv_kind.1
                && model.gpu.kv_words(WIDTH, 256) * 2 == bytes
                && model.gpu.kv_words_v(WIDTH, 256) * 2 == bytes,
            "codec input must use matching F16, Q8 or Q4 keys and values"
        );
        Ok(Self { mode, bytes })
    }
}

pub struct Codec {
    data: Vec<u8>,
    fingerprint: (u64, u64),
}
impl Codec {
    pub fn load(path: &Path) -> Result<Self> {
        ensure!(
            path.metadata()?.len() <= (shared::SIZE + (1 << 20) + 32) as u64,
            "oversized Qwen4 codec"
        );
        let bytes = std::fs::read(path)?;
        let start = bytes
            .iter()
            .position(|&b| b == b'\n')
            .context("missing codec header")?
            + 1;
        ensure!(
            bytes.len() == start + shared::SIZE + 32,
            "--kv-codec needs a Q4SHR001 codec"
        );
        let (body, hash) = bytes.split_at(bytes.len() - 32);
        ensure!(
            digest(&SHA256, body).as_ref() == hash,
            "codec checksum mismatch"
        );
        let header: Value = serde_json::from_slice(&body[..start])?;
        let job = &header["job"];
        ensure!(
            header["format"] == "Q4SHR001"
                && header["code_bytes"] == 2048
                && header["global"] == 256
                && header["pair"] == 768
                && job["n_rot"] == 64
                && job["rope_base"] == 10000000.0
                && job["format"] == "KVROWS01"
                && job["arch"] == "qwen4exp"
                && job["layers"] == json!(LAYERS)
                && job["head_dim"] == 256
                && job["kv_heads"] == 2,
            "wrong model or codec format"
        );
        let data = body[start..].to_vec();
        ensure!(
            data.chunks_exact(4)
                .all(|p| f32::from_le_bytes(p.try_into().unwrap()).is_finite()),
            "nonfinite codec"
        );
        Ok(Self {
            data,
            fingerprint: serde_json::from_value(job["gguf_header"].clone())?,
        })
    }
    pub fn validate_model(&self, g: &crate::gguf::Gguf) -> Result<()> {
        ensure!(
            self.fingerprint == g.header_hash(),
            "codec GGUF mismatch, use the exact training quantization"
        );
        Ok(())
    }
}

enum Program {
    Cuda(Arc<CudaStream>, Arc<cudarc::driver::CudaModule>),
    Vulkan,
}
enum Kernel {
    Cuda(Arc<CudaStream>, CudaFunction),
    Vulkan(&'static str),
}
impl Program {
    fn new(g: &dyn Backend) -> Result<Self> {
        if g.vulkan_device().is_some() {
            return Ok(Self::Vulkan);
        }
        let gpu = g
            .cuda_device()
            .context("Q4SHR001 requires CUDA or Vulkan")?;
        let cc = gpu.ctx.compute_capability()?;
        let module = gpu.ctx.load_module(crate::cuda::ptx(
            include_str!("../cuda/qwen4_shared.cu"),
            &format!("sm_{}{}", cc.0, cc.1),
            cc,
        )?)?;
        Ok(Self::Cuda(gpu.stream.clone(), module))
    }
    fn load_function(&self, name: &'static str) -> Result<Kernel> {
        Ok(match self {
            Self::Cuda(s, m) => Kernel::Cuda(s.clone(), m.load_function(name)?),
            Self::Vulkan => Kernel::Vulkan(name),
        })
    }
}

enum Projector<'a> {
    Cuda(CudaBlas),
    Vulkan(&'a crate::vulkan::Vk),
}
macro_rules! launch {
    ($self:expr,$g:expr,$name:ident,$x:expr,$y:expr,$threads:expr,$($arg:expr),+) => {{
        match &$self.$name {
            Kernel::Cuda(stream,kernel)=>{
                let cfg=LaunchConfig{grid_dim:($x as u32,$y as u32,1),block_dim:($threads as u32,1,1),shared_mem_bytes:0};
                // All pointers refer to buffers owned by this request on the backend's main stream.
                unsafe{stream.launch_builder(kernel)$(.arg(&$arg))+.launch(cfg)?;}
            }
            Kernel::Vulkan(name)=>{
                $g.vulkan_device().context("missing Vulkan device")?.run(name,&[],[$x,$y,1],&[$(&$arg),+])?;
            }
        }
    }}
}

pub(super) mod shared;
impl Projector<'_> {
    fn project(&self, w: u64, src: u64, dst: u64, n: usize, k: usize, m: usize) -> Result<()> {
        self.matmul(w, src, dst, n, k, m, false)
    }
    fn matmul(
        &self,
        w: u64,
        src: u64,
        dst: u64,
        n: usize,
        k: usize,
        m: usize,
        accumulate: bool,
    ) -> Result<()> {
        let blas = match self {
            Self::Vulkan(vk) => {
                return vk.run(
                    "shared_project",
                    &[],
                    [m.div_ceil(32), n.div_ceil(32), 1],
                    &[
                        &w,
                        &src,
                        &dst,
                        &(n as u32),
                        &(k as u32),
                        &(m as u32),
                        &(accumulate as u32),
                    ],
                );
            }
            Self::Cuda(blas) => blas,
        };
        let beta = if accumulate { 1f32 } else { 0f32 };
        use cb::cublasOperation_t::CUBLAS_OP_N;
        // Row-major [n,k] x [k,m], viewed as the transposed column-major product.
        // Callers reserve n*k and n*m elements in their temporary buffers.
        let status = unsafe {
            cb::cublasSgemm_v2(
                *blas.handle(),
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                m as i32,
                n as i32,
                k as i32,
                &1f32,
                w as *const _,
                m as i32,
                src as *const _,
                k as i32,
                &beta,
                dst as *mut _,
                m as i32,
            )
        };
        ensure!(
            status == cb::cublasStatus_t::CUBLAS_STATUS_SUCCESS,
            "Qwen4 projection failed {status:?}"
        );
        Ok(())
    }
}

impl GpuModel<'_> {
    pub fn validate_codec(&self, codec: &Codec) -> Result<()> {
        self.check_reload()?;
        codec.validate_model(self.m.w.g)?;
        let input = Input::new(self)?;
        let mut end = 0;
        for stage in self.parts() {
            ensure!(
                stage.first == end
                    && stage.ctx == self.ctx
                    && stage.pos == self.pos
                    && stage.gpu.name() == self.gpu.name()
                    && Input::new(stage)?.mode == input.mode,
                "inconsistent Qwen4 codec stages"
            );
            stage.validate_codec_stage()?;
            end += stage.layers.len();
        }
        ensure!(end == self.m.cfg.n_layer, "incomplete Qwen4 layer split");
        Ok(())
    }

    fn validate_codec_stage(&self) -> Result<()> {
        let c = &self.m.cfg;
        ensure!(
            c.arch == "qwen4exp"
                && c.n_head_kv == 2
                && c.head_dim == 256
                && c.n_rot == 64
                && c.n_layer == 40
                && self.m.loras.is_empty()
                && self.mtp.is_none()
                && self.ngram.is_none()
                && !self.has_dflash()
                && !self.has_ext_draft()
                && self.rpc.is_empty()
                && matches!(self.gpu.name(), "cuda" | "vulkan")
                && self.kvrt.is_none()
                && self.kv_cap.is_empty()
                && self.kv_window() == (0, 0)
                && self.stream.is_none()
                && self.cur == 0
                && self.ctx <= 524288 + 1024
                && std::env::var_os("STRATA_NO_GRAPH").is_some(),
            "--kv-codec needs local CUDA or Vulkan devices, one slot and the unmodified Qwen4 model with contiguous F16, Q8 or Q4 KV"
        );
        let input = Input::new(self)?;
        if LAYERS
            .iter()
            .any(|il| (self.first..self.first + self.layers.len()).contains(il))
        {
            let index = self.qsa.as_ref().context("missing QSA indexer")?;
            ensure!(
                index.sst == 2053 && index.top == 512,
                "unexpected QSA configuration"
            );
        }
        for (local, layer) in self.layers.iter().enumerate() {
            let il = local + self.first;
            if let Mixer::Attn { kc, vc, qsa, .. } = &layer.mixer {
                ensure!(
                    LAYERS.contains(&il)
                        && qsa.is_some()
                        && (self.gpu.name() == "cuda" || !crate::host_attn::on_host(il))
                        && [kc, vc]
                            .iter()
                            .all(|v| v.len() == 1 && v[0].len() == self.ctx * input.bytes),
                    "--kv-codec needs single-slot contiguous KV at layer {il}"
                );
            } else {
                ensure!(!LAYERS.contains(&il), "unexpected attention layout");
            }
        }
        Ok(())
    }

    /// The caller can only advance one token while the normal K/V buffers are detached.
    /// Drop the packed state even if the request was cancelled or sampling failed.
    pub fn with_codec<T>(
        &mut self,
        codec: &Codec,
        decode: impl FnOnce(&mut dyn FnMut(u32) -> Result<Vec<f32>>, usize) -> Result<T>,
    ) -> Result<T> {
        self.validate_codec(codec)?;
        ensure!(
            self.pos > SINKS + TAIL && self.pos < self.ctx,
            "invalid codec prompt length"
        );
        let input = Input::new(self)?;
        for stage in self.parts() {
            stage.gpu.sync()?;
            stage.gpu.graph_clear()?;
        }
        let mut guard = Restore {
            model: self,
            ready: false,
        };
        let m = &mut *guard.model;
        let mut restore_budget = None;
        let result = (|| {
            // The first pair must be encoded before any input buffers can
            // be released. Borrow expert slots for that peak when necessary.
            // The default load margin already covers small prompts. Do not
            // rebuild multi-GiB pools to reserve that space a second time.
            let keep = shared::packing_reserve(m.pos)
                + if crate::backend::margin_floor() || m.pos >= 131_072 {
                    m.vram_margin
                } else {
                    0
                };
            if m.next.is_none()
                && m.gpu.mem_info()?.0 < keep
                && m.pf_arena.is_none()
                && let Some(cache) = m.cache.as_ref()
                && cache.can_resize_pools()
                && !cache.indirect()
                && !cache.fully_resident()
            {
                restore_budget = Some(cache.slot_bytes_total());
                m.vram_reserve(Some(keep))?;
            }
            let free_before = m.gpu.mem_info()?.0;
            let bytes = shared::compact(m, &codec.data, input)?;
            // The contiguous expert cache must be rebuilt to change size.
            // Only pay that cost on long prompts when the user opts in.
            if m.next.is_none()
                && std::env::var_os("STRATA_CODEC_EXPERTS").is_some()
                && m.pf_arena.is_none()
                && let Some(cache) = m.cache.as_mut()
                && cache.can_resize_pools()
                && !cache.indirect()
                && !cache.fully_resident()
            {
                let free = m.gpu.mem_info()?.0;
                let gain = free.saturating_sub(free_before.max(m.vram_margin));
                // Leave room for the growing reply and for transient allocations.
                let extra = (gain * 3 / 4).min(m.pos * input.bytes * PLANES * 3 / 4);
                if extra >= 512 << 20 {
                    let before = cache.slot_bytes_total();
                    let slots = cache.slots();
                    restore_budget.get_or_insert(before);
                    super::finish_cache_update(
                        &*m.gpu,
                        cache.resize_for_codec(m.m, &*m.gpu, before + extra, &mut m.ledger),
                    )?;
                    crate::say!("KV codec: {} -> {} GPU expert slots", slots, cache.slots());
                }
            }
            decode(
                &mut |token| {
                    ensure!(m.pos < m.ctx, "codec context exhausted");
                    let mut part = Some(&mut *m);
                    while let Some(stage) = part {
                        if let Some(cache) = &mut stage.qwen4_direct {
                            cache.reserve(&*stage.gpu, stage.pos, stage.ctx)?;
                        }
                        part = stage.next.as_deref_mut();
                    }
                    m.step(token)
                },
                bytes,
            )
        })();
        let mut part = Some(&mut *m);
        while let Some(stage) = part {
            stage.gpu.sync()?;
            stage.qwen4_direct = None;
            stage.gpu.sync_freed()?;
            part = stage.next.as_deref_mut();
        }
        if let Some(budget) = restore_budget {
            let cache = m.cache.as_mut().context("missing expert cache")?;
            super::finish_cache_update(
                &*m.gpu,
                cache.resize_accounted(m.m, &*m.gpu, budget, &mut m.ledger),
            )?;
            m.gpu.sync_freed()?;
        }
        let mut part = Some(&mut *m);
        while let Some(m) = part {
            for (local, layer) in m.layers.iter_mut().enumerate() {
                let il = m.first + local;
                if let Mixer::Attn { kc, vc, .. } = &mut layer.mixer {
                    for buf in [&mut kc[0], &mut vc[0]] {
                        if buf.len() != m.ctx * input.bytes {
                            *buf = super::kv_alloc(&*m.gpu, il, m.ctx * input.bytes, false)?;
                        }
                    }
                }
            }
            part = m.next.as_deref_mut();
        }
        m.reset()?;
        guard.ready = true;
        result
    }
}

// A failed allocation during restoration must never expose an undersized buffer
// to the next prefill. The server will require a fresh model load instead.
struct Restore<'a, 'm> {
    model: &'a mut GpuModel<'m>,
    ready: bool,
}
impl Drop for Restore<'_, '_> {
    fn drop(&mut self) {
        if !self.ready {
            self.model.refuse_until_reload();
        }
    }
}
