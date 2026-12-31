//! MiniCPM-o 5.5 speech decoder. Each text token is conditioned on its own
//! final, normalized language-model hidden state. Only the acoustic codes
//! leave this decoder for the optional native Token2Wav backend.
use crate::{gguf::Gguf, ops, quant::GgmlType, vision::mmproj::tensor_from, weights::Tensor};
use anyhow::{Result, ensure};
use rayon::prelude::*;
use std::path::Path;
mod gpu;
const D: usize = 768;
const EOS: usize = 6561;
const TEXT_END: usize = 248101;
const AUDIO_START: usize = 248100;

pub struct TextRow {
    pub token: u32,
    pub hidden: Vec<f32>,
}

fn matrix<'a>(g: &'a Gguf, name: &str, cols: usize, rows: usize) -> Result<Tensor<'a>> {
    let t = tensor_from(g, name, None)?;
    ensure!(
        (t.cols, t.rows) == (cols, rows) && matches!(t.ty, GgmlType::F16 | GgmlType::F32),
        "bad MiniCPM speech tensor {name}"
    );
    Ok(t)
}

fn mv(w: Tensor, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.; w.rows];
    if w.ty == GgmlType::F16 && cfg!(target_endian = "little") {
        // SAFETY: all bit patterns are valid half floats. Use only a fully
        // aligned slice, with exactly the checked GGUF dimensions.
        let (pre, values, end) = unsafe { w.data.align_to::<half::f16>() };
        if pre.is_empty() && end.is_empty() && values.len() == x.len() * w.rows {
            y.par_chunks_mut(32).enumerate().for_each(|(i, part)| {
                crate::inkling2::forward::dots_h(
                    part,
                    1.,
                    &values[i * 32 * x.len()..][..part.len() * x.len()],
                    x,
                    part.len(),
                );
            });
            return y;
        }
    }
    w.matvec(x, &mut y);
    y
}
fn add(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y
    }
}
fn norm(x: &[f32], w: &[f32]) -> Vec<f32> {
    let mut a = vec![0.; D];
    ops::rms_norm(x, w, 1e-6, &mut a);
    a
}
#[derive(Default)]
struct Cache {
    keys: Vec<f32>,
    values: Vec<f32>,
}
impl Cache {
    fn attend(&mut self, mut q: Vec<f32>, mut k: Vec<f32>, v: &[f32]) -> Vec<f32> {
        let pos = self.keys.len() / D;
        for h in q.chunks_mut(64).chain(k.chunks_mut(64)) {
            ops::rope_norm(h, 64, pos, 10000.);
        }
        self.keys.extend(k);
        self.values.extend_from_slice(v);
        let mut out = vec![0.; D];
        let mut scores = vec![0.; pos + 1];
        for head in 0..12 {
            let r = head * 64..head * 64 + 64;
            for (s, key) in scores.iter_mut().zip(self.keys.chunks_exact(D)) {
                *s = crate::weights::dot(&q[r.clone()], &key[r.clone()]) * 0.125;
            }
            ops::softmax(&mut scores);
            for (&s, value) in scores.iter().zip(self.values.chunks_exact(D)) {
                for (o, v) in out[r.clone()].iter_mut().zip(&value[r.clone()]) {
                    *o += s * v;
                }
            }
        }
        out
    }
}

pub struct Decoder {
    gpu: Option<gpu::Gpu>,
    g: Gguf,
}
impl Decoder {
    pub fn open(dir: &Path) -> Result<Self> {
        let g = Gguf::open(&dir.join("tts/MiniCPM-o-5_5-tts-F16.gguf"))?;
        matrix(&g, "emb_text.weight", D, 248144)?;
        matrix(&g, "emb_code.0.weight", D, EOS + 1)?;
        matrix(&g, "head_code.0.weight", D, EOS + 1)?;
        Ok(Self { g, gpu: None })
    }

    pub fn use_cuda(&mut self) -> Result<()> {
        self.use_gpu("cuda")
    }

    pub fn use_gpu(&mut self, kind: &str) -> Result<()> {
        ensure!(
            matches!(kind, "cuda" | "vulkan"),
            "unsupported speech backend"
        );
        self.gpu = Some(gpu::Gpu::open(&self.g, kind)?);
        Ok(())
    }

    fn condition(&self, row: &TextRow) -> Result<Vec<f32>> {
        ensure!(
            row.hidden.len() == 2048 && row.token < 248144,
            "invalid speech condition"
        );
        let linear = |i, x: &[f32]| -> Result<Vec<f32>> {
            let layer = format!("projector_semantic.linear{i}");
            let mut y = mv(matrix(&self.g, &format!("{layer}.weight"), x.len(), D)?, x);
            add(
                &mut y,
                &matrix(&self.g, &format!("{layer}.bias"), D, 1)?.to_f32(),
            );
            Ok(y)
        };
        let mut h = linear(1, &row.hidden)?;
        for v in &mut h {
            *v = v.max(0.);
        }
        let mut y = linear(2, &h)?;
        ops::l2_norm(&mut y, 1e-12);
        let mut text = vec![0.; D];
        matrix(&self.g, "emb_text.weight", D, 248144)?.row(row.token as usize, &mut text);
        add(&mut y, &text);
        Ok(y)
    }

    fn step(&self, cache: &mut [Cache], mut x: Vec<f32>) -> Result<Vec<f32>> {
        for (i, c) in cache.iter_mut().enumerate() {
            let w = |key: &str, cols, rows| {
                matrix(&self.g, &format!("blk.{i}.{key}.weight"), cols, rows)
            };
            let a = norm(&x, &w("attn_norm", D, 1)?.to_f32());
            let y = c.attend(
                mv(w("attn_q", D, D)?, &a),
                mv(w("attn_k", D, D)?, &a),
                &mv(w("attn_v", D, D)?, &a),
            );
            add(&mut x, &mv(w("attn_output", D, D)?, &y));
            let b = norm(&x, &w("ffn_norm", D, 1)?.to_f32());
            let mut gate = mv(w("ffn_gate", D, 3072)?, &b);
            for (v, u) in gate.iter_mut().zip(mv(w("ffn_up", D, 3072)?, &b)) {
                *v = ops::silu(*v) * u;
            }
            add(&mut x, &mv(w("ffn_down", 3072, D)?, &gate));
        }
        Ok(x)
    }

    /// Produce bounded batches. Returning false from the callback cancels the utterance.
    pub fn speak(
        &self,
        rows: &[TextRow],
        mut emit: impl FnMut(&[i32], bool) -> Result<bool>,
        cancel: impl Fn() -> bool,
    ) -> Result<()> {
        ensure!(
            !rows.is_empty() && rows.len() <= 512,
            "speech needs 1 to 512 text tokens"
        );
        let mut cache: Vec<_> = (0..20).map(|_| Cache::default()).collect();
        let output = matrix(&self.g, "output_norm.weight", D, 1)?.to_f32();
        let head = matrix(&self.g, "head_code.0.weight", D, EOS + 1)?;
        let mut pos = 0;
        let mut forward = |input: Vec<f32>, logits: bool| -> Result<Vec<f32>> {
            if let Some(gpu) = &self.gpu {
                let out = gpu.forward(&input, pos, logits)?;
                pos += 1;
                return Ok(out);
            }
            let x = self.step(&mut cache, input)?;
            Ok(if logits {
                mv(head, &norm(&x, &output))
            } else {
                Vec::new()
            })
        };
        for row in rows {
            if cancel() {
                return Ok(());
            }
            forward(self.condition(row)?, false)?;
        }
        let text = matrix(&self.g, "emb_text.weight", D, 248144)?;
        let audio = matrix(&self.g, "emb_code.0.weight", D, EOS + 1)?;
        let mut input = vec![0.; D];
        text.row(TEXT_END, &mut input);
        forward(input.clone(), false)?;
        text.row(AUDIO_START, &mut input);
        let mut sampler = ops::Sampler::greedy();
        sampler.temp = 0.8;
        sampler.top_k = 25;
        sampler.top_p = 0.9;
        sampler.repeat = 1.05;
        let mut codes = vec![];
        let limit = (rows.len() * 18 + 50).min(3000);
        for i in 0..limit {
            if cancel() {
                return Ok(());
            }
            let mut logits = forward(input.clone(), true)?;
            if i < 3 {
                logits[EOS] = f32::NEG_INFINITY;
            }
            let id = sampler.pick(&logits)?;
            if id == EOS {
                break;
            }
            audio.row(id, &mut input);
            codes.push(id as i32);
            if codes.len() == 28 {
                if !emit(&codes, false)? {
                    return Ok(());
                }
                codes.clear();
            }
        }
        emit(&codes, true)?;
        Ok(())
    }
}

#[test]
fn speech_causal_attention() {
    let mut c = Cache::default();
    for (v, mean) in [(1., 1.), (3., 2.), (8., 4.)] {
        let out = c.attend(vec![0.; D], vec![0.; D], &vec![v; D]);
        assert!(out.iter().all(|x| (*x - mean).abs() < 1e-5));
    }
}

#[test]
fn speech_cuda_matches_cpu() -> Result<()> {
    speech_gpu_matches_cpu("cuda", "STRATA_MINICPM_O_VOICE_CUDA")
}

#[test]
fn speech_vulkan_matches_cpu() -> Result<()> {
    speech_gpu_matches_cpu("vulkan", "STRATA_MINICPM_O_VOICE_VULKAN")
}

#[cfg(test)]
fn speech_gpu_matches_cpu(kind: &str, variable: &str) -> Result<()> {
    let Some(dir) = std::env::var_os(variable) else {
        return Ok(());
    };
    let d = Decoder::open(Path::new(&dir))?;
    let gpu = gpu::Gpu::open(&d.g, kind)?;
    let table = matrix(&d.g, "emb_text.weight", D, 248144)?;
    let head = matrix(&d.g, "head_code.0.weight", D, EOS + 1)?;
    let output = matrix(&d.g, "output_norm.weight", D, 1)?.to_f32();
    let mut cache: Vec<_> = (0..20).map(|_| Cache::default()).collect();
    for (pos, id) in [123, 456, TEXT_END, AUDIO_START].into_iter().enumerate() {
        let mut input = vec![0.; D];
        table.row(id, &mut input);
        let y = gpu.forward(&input, pos, true)?;
        let x = mv(head, &norm(&d.step(&mut cache, input)?, &output));
        let dot = crate::weights::dot;
        let cosine = dot(&x, &y) / (dot(&x, &x) * dot(&y, &y)).sqrt();
        assert!(cosine > 0.9999, "speech step {pos}: cosine={cosine}");
    }
    Ok(())
}
