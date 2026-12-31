//! Single-token MiniCPMTTS inference using the engine's GPU ops.
use super::{D, EOS, matrix};
use crate::{
    backend::{self, Backend, Buf, GpuTensor},
    gguf::Gguf,
    quant::GgmlType,
};
use anyhow::{Result, ensure};

struct Block {
    norm: GpuTensor,
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    out: GpuTensor,
    ff: GpuTensor,
    up: GpuTensor,
    gate: GpuTensor,
    down: GpuTensor,
    keys: Buf,
    values: Buf,
}
pub(super) struct Gpu {
    blocks: Vec<Block>,
    norm: GpuTensor,
    head: GpuTensor,
    x: Buf,
    a: Buf,
    q: Buf,
    k: Buf,
    v: Buf,
    up: Buf,
    gate: Buf,
    logits: Buf,
    step: Buf,
    device: Box<dyn Backend>,
}

impl Gpu {
    pub(super) fn open(g: &Gguf, kind: &str) -> Result<Self> {
        let device = backend::open(Some(kind), 0)?;
        let b = &*device;
        let mut blocks = Vec::new();
        for i in 0..20 {
            let layer = |key: &str, c, r| matrix(g, &format!("blk.{i}.{key}.weight"), c, r);
            let upload = |key: &str, c, r| b.upload(&layer(key, c, r)?);
            // The GGUF uses adjacent RoPE pairs. Reorder Q and K once so
            // the existing split-half kernel applies the same rotation.
            let rotary = |key: &str| -> Result<GpuTensor> {
                let t = layer(key, D, D)?;
                let mut weights = vec![0.; D * D];
                for (j, row) in weights.chunks_mut(D).enumerate() {
                    t.row(j / 64 * 64 + 2 * (j % 32) + j % 64 / 32, row);
                }
                let buf = b.alloc(weights.len() * 4)?;
                b.put(&weights, &buf, 0)?;
                Ok(GpuTensor::new(GgmlType::F32, D, D, buf))
            };
            blocks.push(Block {
                norm: upload("attn_norm", D, 1)?,
                q: rotary("attn_q")?,
                k: rotary("attn_k")?,
                v: upload("attn_v", D, D)?,
                out: upload("attn_output", D, D)?,
                ff: upload("ffn_norm", D, 1)?,
                gate: upload("ffn_gate", D, 3072)?,
                up: upload("ffn_up", D, 3072)?,
                down: upload("ffn_down", 3072, D)?,
                keys: b.alloc(2 * b.kv_words(4096 * D, 64))?,
                values: b.alloc(2 * b.kv_words_v(4096 * D, 64))?,
            });
        }
        Ok(Self {
            blocks,
            norm: b.upload(&matrix(g, "output_norm.weight", D, 1)?)?,
            head: b.upload(&matrix(g, "head_code.0.weight", D, EOS + 1)?)?,
            x: b.alloc(4 * D)?,
            a: b.alloc(4 * D)?,
            q: b.alloc(4 * D)?,
            k: b.alloc(4 * D)?,
            v: b.alloc(4 * D)?,
            up: b.alloc(4 * 3072)?,
            gate: b.alloc(4 * 3072)?,
            logits: b.alloc(4 * (EOS + 1))?,
            step: b.alloc(8)?,
            device,
        })
    }

    pub(super) fn forward(&self, input: &[f32], pos: usize, logits: bool) -> Result<Vec<f32>> {
        ensure!(
            pos < 4096 && input.len() == D,
            "speech context full or wrong input size"
        );
        let b = &*self.device;
        let (x, a, q, k, v, up, gate, step) = (
            self.x.addr(),
            self.a.addr(),
            self.q.addr(),
            self.k.addr(),
            self.v.addr(),
            self.up.addr(),
            self.gate.addr(),
            self.step.addr(),
        );
        b.put(input, &self.x, 0)?;
        b.put(&[pos as i32, 0], &self.step, 0)?;
        let norm = |w: &GpuTensor| b.rms_norm(x, D, w.ptr, a, D, D, 1, 1e-6);
        for layer in &self.blocks {
            norm(&layer.norm)?;
            b.gemv(&layer.q, a, q)?;
            b.gemv(&layer.k, a, k)?;
            b.gemv(&layer.v, a, v)?;
            b.rope_neox(q, 64, 12, 12, 64, step, 10000.)?;
            b.rope_neox(k, 64, 12, 12, 64, step, 10000.)?;
            let (kc, vc) = (layer.keys.addr(), layer.values.addr());
            b.kv_store(k, v, kc, vc, D, 1, step, 64)?;
            b.attn_prefill_m_at(q, kc, vc, 0, a, step, 1, 12, 12, 64, 0.125, 0, 0, 0, 0, pos)?;
            b.gemv(&layer.out, a, q)?;
            b.add(x, q, D)?;
            norm(&layer.ff)?;
            b.gemv(&layer.gate, a, gate)?;
            b.gemv(&layer.up, a, up)?;
            b.swiglu(gate, up, 3072)?;
            b.gemv(&layer.down, gate, a)?;
            b.add(x, a, D)?;
        }
        if !logits {
            return Ok(Vec::new());
        }
        norm(&self.norm)?;
        b.gemv(&self.head, a, self.logits.addr())?;
        b.get(&self.logits, 0, EOS + 1)
    }
}
