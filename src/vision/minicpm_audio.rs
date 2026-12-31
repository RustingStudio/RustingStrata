//! MiniCPM-o 5.5 audio input. Whisper encoder with one-second attention
//! chunks, followed by the two-layer language adapter and 5:1 pooling.
use super::{FfnKind, activate, attention_cpu, layer_norm_all, matmul};
use crate::backend::{Backend, GpuTensor};
use crate::gguf::{Gguf, Value};
use crate::vision::mmproj::tensor_from;
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;
use std::path::{Path, PathBuf};

pub fn is_audio(src: &str) -> bool {
    src.starts_with("data:audio/wav;base64,")
}

pub fn sibling(vision: &Path) -> Result<PathBuf> {
    let file = "MiniCPM-o-5_5-audio-F16.gguf";
    let dir = vision.parent().context("missing model directory")?;
    let root = if dir.ends_with("vision") || dir.ends_with("audio") {
        dir.parent().unwrap_or(dir)
    } else {
        dir
    };
    [
        root.join("audio").join(file),
        root.join(file),
        dir.join(file),
    ]
    .into_iter()
    .find(|p| p.is_file())
    .with_context(|| format!("MiniCPM-o audio input needs audio/{file} next to the model"))
}

fn pcm(wav: &[u8]) -> Result<&[u8]> {
    ensure!(
        wav.len() >= 12 && &wav[..4] == b"RIFF" && &wav[8..12] == b"WAVE",
        "expected a WAV file"
    );
    let mut rest = &wav[12..];
    let mut format = false;
    while rest.len() >= 8 {
        let n = u32::from_le_bytes(rest[4..8].try_into().unwrap()) as usize;
        let chunk = rest[8..].get(..n).context("truncated WAV chunk")?;
        match &rest[..4] {
            b"fmt " => {
                ensure!(
                    chunk.len() >= 16
                        && chunk[..8] == [1, 0, 1, 0, 128, 62, 0, 0]
                        && chunk[12..16] == [2, 0, 16, 0],
                    "MiniCPM-o requires mono 16 kHz PCM16 WAV"
                );
                format = true;
            }
            b"data" if format => {
                ensure!(
                    n % 2 == 0 && (3200..=960000).contains(&n),
                    "expected 0.1 to 30 seconds of WAV audio"
                );
                return Ok(chunk);
            }
            _ => (),
        }
        rest = rest[8..]
            .get(n..)
            .unwrap_or_default()
            .get(n % 2..)
            .unwrap_or_default();
    }
    anyhow::bail!("missing WAV format or data")
}

pub fn tokens(wav: &[u8]) -> Result<usize> {
    Ok(pcm(wav)?.len().div_ceil(640) / 5)
}

// Compute the 201 positive-frequency bins with the engine's batched matrix
// multiply. The Hann window is folded into the Fourier basis.
fn mel(data: &[u8], filters: &[f32]) -> Vec<f32> {
    let samples: Vec<_> = data
        .chunks_exact(2)
        .map(|p| i16::from_le_bytes([p[0], p[1]]) as f32 / 32768.)
        .collect();
    let n = samples.len().div_ceil(160);
    let mut frames = vec![0.; n * 400];
    for (i, row) in frames.chunks_mut(400).enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            let t = (160 * i + j).abs_diff(200);
            *v = samples[if t < samples.len() {
                t
            } else {
                2 * samples.len() - 2 - t
            }];
        }
    }
    let mut basis = vec![0.; 402 * 400];
    for (k, row) in basis.chunks_mut(400).enumerate() {
        for (t, v) in row.iter_mut().enumerate() {
            let phi = std::f64::consts::TAU * t as f64 / 400.;
            let a = phi * (k / 2) as f64;
            *v = ((0.5 - 0.5 * phi.cos()) * if k % 2 == 0 { a.cos() } else { a.sin() }) as f32;
        }
    }
    let mut bins = vec![0.; n * 402];
    crate::weights::sgemm_nt(&frames, &basis, &mut bins, n, 402, 400, 402, 1.);
    let power: Vec<_> = bins
        .chunks_exact(2)
        .map(|b| b[0] * b[0] + b[1] * b[1])
        .collect();
    let mut m = vec![0.; 80 * n];
    crate::weights::sgemm_nt(&power, filters, &mut m, n, 80, 201, 80, 1.);
    for x in &mut m {
        *x = x.max(1e-10).log10();
    }
    let floor = m.iter().copied().fold(f32::NEG_INFINITY, f32::max) - 8.;
    for x in &mut m {
        *x = (x.max(floor) + 4.) / 4.;
    }
    m
}

/// Keep the audio model and its GPU matrices across live input units.
/// The regular request path still streams weights one at a time.
pub struct Encoder {
    model: Gguf,
    resident: std::collections::HashMap<String, GpuTensor>,
    device: Option<Box<dyn Backend>>,
}

impl Encoder {
    pub fn open(file: &Path, device: Option<Box<dyn Backend>>) -> Result<Self> {
        let model = Gguf::open(file)?;
        ensure!(
            model
                .meta
                .get("general.architecture")
                .and_then(Value::as_str)
                == Some("whisper"),
            "expected MiniCPM-o Whisper GGUF"
        );
        let mut resident = std::collections::HashMap::new();
        if let Some(b) = device.as_deref() {
            for name in model.tensors.keys() {
                let Some(layer) = name.strip_suffix(".weight") else {
                    continue;
                };
                let t = tensor_from(&model, name, None)?;
                // Convolution has a different flattened layout. Norms are vectors.
                if t.rows > 1 && t.cols % 64 == 0 && !layer.starts_with("encoder.conv") {
                    resident.insert(layer.to_owned(), super::upload_weight(b, &t)?.0);
                }
            }
        }
        Ok(Self {
            model,
            resident,
            device,
        })
    }
}
fn linear(enc: &Encoder, name: &str, x: &[f32], input: usize, output: usize) -> Result<Vec<f32>> {
    let g = &enc.model;
    let w = tensor_from(g, &format!("{name}.weight"), Some(input))?;
    ensure!(w.rows == output, "bad audio matrix {name}");
    let n = x.len() / input;
    let mut y = vec![0.; n * output];
    ensure!(x.len() == n * input, "invalid audio activation shape");
    if let (Some(b), Some(weight)) = (enc.device.as_deref(), enc.resident.get(name)) {
        ensure!(
            weight.cols == input && weight.rows == output,
            "invalid resident audio matrix"
        );
        let xb = super::put(b, x)?;
        let yb = b.alloc(4 * y.len())?;
        b.gemm_dense(weight, n, xb.addr(), input, yb.addr(), output, 0)?;
        super::get(b, &yb, &mut y)?;
    } else {
        matmul(&w, x, n, &mut y);
    }
    if !name.ends_with(".key") {
        let b = tensor_from(g, &format!("{name}.bias"), None)?.to_f32();
        ensure!(b.len() == output, "bad audio bias {name}");
        for row in y.chunks_mut(output) {
            add(row, &b);
        }
    }
    Ok(y)
}
fn add(x: &mut [f32], y: &[f32]) {
    for (v, b) in x.iter_mut().zip(y) {
        *v += b;
    }
}
fn norm(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let w = tensor_from(g, &format!("{name}.weight"), None)?.to_f32();
    let b = tensor_from(g, &format!("{name}.bias"), None)?.to_f32();
    ensure!(w.len() == 1024 && b.len() == 1024, "bad audio norm {name}");
    Ok(layer_norm_all(x, 1024, &w, &b, 1e-5))
}
fn gelu(y: &mut [f32]) {
    y.par_iter_mut()
        .for_each(|x| *x = activate(FfnKind::GeluErf, *x));
}

fn conv(g: &Encoder, name: &str, x: &[f32], d: usize, stride: usize) -> Result<Vec<f32>> {
    let n = x.len() / d;
    let mut a = vec![0.; n.div_ceil(stride) * 3 * d];
    for (t, row) in a.chunks_mut(3 * d).enumerate() {
        for j in 0..3 {
            let i = t * stride + j;
            if i > 0 && i <= n {
                for c in 0..d {
                    row[3 * c + j] = x[(i - 1) * d + c];
                }
            }
        }
    }
    let mut y = linear(g, name, &a, 3 * d, 1024)?;
    gelu(&mut y);
    Ok(y)
}

pub fn encode(file: &Path, wav: &[u8]) -> Result<Vec<Vec<f32>>> {
    Encoder::open(file, None)?.encode(wav)
}
impl Encoder {
    pub fn encode(&self, wav: &[u8]) -> Result<Vec<Vec<f32>>> {
        let data = pcm(wav)?;
        let g = &self.model;
        let filters: Vec<_> = g
            .meta
            .get("filters")
            .and_then(Value::as_arr)
            .context("missing mel filters")?
            .iter()
            .filter_map(Value::as_f32)
            .collect();
        ensure!(filters.len() == 80 * 201, "wrong audio filter dimensions");
        let a = conv(self, "encoder.conv1", &mel(data, &filters), 80, 1)?;
        let mut x = conv(self, "encoder.conv2", &a, 1024, 2)?;
        let n = x.len() / 1024;
        let pos = tensor_from(g, "encoder.positional_embedding", None)?;
        ensure!(pos.rows >= n && pos.cols == 1024, "bad audio positions");
        add(&mut x, &pos.to_f32());
        for i in 0..24 {
            crate::serve::check_prefill()?;
            let p = format!("encoder.blocks.{i}");
            let a = norm(g, &format!("{p}.attn_ln"), &x)?;
            let proj = |key| linear(self, &format!("{p}.attn.{key}"), &a, 1024, 1024);
            let mut y = vec![0.; x.len()];
            attention_cpu(
                &proj("query")?,
                &proj("key")?,
                &proj("value")?,
                n,
                16,
                64,
                50,
                0.125,
                &mut y,
            );
            add(
                &mut x,
                &linear(self, &format!("{p}.attn.out"), &y, 1024, 1024)?,
            );
            let a = norm(g, &format!("{p}.mlp_ln"), &x)?;
            let mut h = linear(self, &format!("{p}.mlp.0"), &a, 1024, 4096)?;
            gelu(&mut h);
            add(
                &mut x,
                &linear(self, &format!("{p}.mlp.2"), &h, 4096, 1024)?,
            );
        }
        let a = norm(g, "encoder.ln_post", &x)?;
        let mut h = linear(self, "audio_projector.linear1", &a, 1024, 2048)?;
        for v in &mut h {
            *v = v.max(0.);
        }
        let y = linear(self, "audio_projector.linear2", &h, 2048, 2048)?;
        Ok(y.chunks_exact(5 * 2048)
            .map(|chunk| {
                let mut out = vec![0.; 2048];
                for row in chunk.chunks_exact(2048) {
                    add(&mut out, row);
                }
                for v in &mut out {
                    *v /= 5.;
                }
                out
            })
            .collect())
    }
}
#[test]
fn minicpm_wav() {
    let mut w=b"RIFF\xA4\x0C\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\x80\x0c\0\0".to_vec();
    assert!(tokens(&w).is_err());
    w.resize(3244, 0);
    assert_eq!(tokens(&w).unwrap(), 1);
    assert_eq!(mel(pcm(&w).unwrap(), &vec![0.; 80 * 201]), vec![-1.5; 800]);
    w[22] = 2;
    assert!(tokens(&w).is_err());
}

#[test]
fn minicpm_chunk_attention_sees_only_current_and_previous_chunks() {
    let mut out = [0.; 3];
    attention_cpu(&[0.; 3], &[0.; 3], &[1., 3., 8.], 3, 1, 1, 2, 1., &mut out);
    assert_eq!(out, [2., 2., 4.]);
}
