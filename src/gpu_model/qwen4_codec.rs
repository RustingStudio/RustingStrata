//! Q4SHR001 packed history for single-request Qwen4 CUDA decode.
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

struct Projector {
    blas: CudaBlas,
}
macro_rules! launch {
    ($self:expr,$name:ident,$x:expr,$y:expr,$threads:expr,$($arg:expr),+) => {{
        let cfg=LaunchConfig{grid_dim:($x as u32,$y as u32,1),block_dim:($threads as u32,1,1),shared_mem_bytes:0};
        // All pointers refer to buffers owned by this request on the backend's main stream.
        unsafe{$self.stream.launch_builder(&$self.$name)$(.arg(&$arg))+.launch(cfg)?;}
    }}
}

pub(super) mod shared;
impl Projector {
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
        let beta = if accumulate { 1f32 } else { 0f32 };
        use cb::cublasOperation_t::CUBLAS_OP_N;
        // Row-major [n,k] x [k,m], viewed as the transposed column-major product.
        // Callers reserve n*k and n*m elements in their temporary buffers.
        let status = unsafe {
            cb::cublasSgemm_v2(
                *self.blas.handle(),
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
                && self.gpu.name() == "cuda"
                && self.next.is_none()
                && self.kvrt.is_none()
                && self.kv_cap.is_empty()
                && self.kv_window() == (0, 0)
                && self.kv_stage.is_none()
                && self.stream.is_none()
                && self.cur == 0
                && self.layers.len() == c.n_layer
                && self.ctx <= 262144 + 1024
                && std::env::var_os("STRATA_NO_GRAPH").is_some(),
            "--kv-codec needs one CUDA device, one slot and the unmodified Qwen4 model with contiguous F16 KV"
        );
        let index = self.qsa.as_ref().context("missing QSA indexer")?;
        ensure!(
            index.sst == 2053 && index.top == 512,
            "unexpected QSA configuration"
        );
        for (il, layer) in self.layers.iter().enumerate() {
            if let Mixer::Attn { kc, vc, qsa, .. } = &layer.mixer {
                ensure!(
                    LAYERS.contains(&il)
                        && qsa.is_some()
                        && !crate::host_attn::on_host(il)
                        && [kc, vc]
                            .iter()
                            .all(|v| v.len() == 1 && v[0].len() == self.ctx * ROW),
                    "--kv-codec needs single-slot F16 device KV at layer {il}"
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
        self.gpu.sync()?;
        self.gpu.graph_clear()?;
        let mut guard = Restore {
            model: self,
            ready: false,
        };
        let m = &mut *guard.model;
        let result = (|| {
            let d = shared::Direct::compact(m, &codec.data)?;
            let bytes = d.bytes();
            m.qwen4_direct = Some(Box::new(d));
            decode(
                &mut |token| {
                    ensure!(m.pos < m.ctx, "codec context exhausted");
                    m.qwen4_direct
                        .as_mut()
                        .unwrap()
                        .reserve(&*m.gpu, m.pos, m.ctx)?;
                    m.step(token)
                },
                bytes,
            )
        })();
        m.gpu.sync()?;
        m.qwen4_direct = None;
        m.gpu.sync_freed()?;
        for il in LAYERS {
            if let Mixer::Attn { kc, vc, .. } = &mut m.layers[il].mixer {
                for buf in [&mut kc[0], &mut vc[0]] {
                    if buf.len() != m.ctx * ROW {
                        *buf = m.gpu.alloc(m.ctx * ROW)?;
                    }
                }
            }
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
