//! Experimental CPU reference for Qwen3-4B KVBits (arXiv:2612.40502).
//! Keep compressed history outside State so ordinary rollback and prefill
//! never mistake compacted row indices for absolute token positions.
use super::{CpuKvPrecision, KvBuf, LayerState, Model, State};
use anyhow::{Result, ensure};
use half::{f16, slice::HalfFloatSliceExt};
use rayon::prelude::*;
use std::{io::Read, path::Path};

const D: usize = 128;
const KV: usize = 8 * D;
const R: usize = 4096;
const BAND: usize = 1536;
const GLOBAL: usize = 256;
const SINKS: usize = 4;
const WINDOW: usize = 128;
const BLOCK: usize = 16;
const LIMIT: usize = 32768;
type Code = [u8; R / 2];

struct Layer {
    start: usize,
    se: f32,
    sk: Vec<f32>,
    sv: Vec<f32>,
    mu: Vec<f32>,
    ck: Vec<f32>,
    cv: Vec<f32>,
    encoder: Vec<f16>,
    wk: Vec<f16>,
    wv: Vec<f16>,
}

pub struct Codec {
    bias: Vec<f32>,
    layers: Vec<Layer>,
}

impl Codec {
    /// Read the fixed-size little-endian layout from tools/convert_kvbits.py.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        fn floats(file: &mut impl Read, n: usize) -> Result<Vec<f32>> {
            let mut raw = vec![0; n * 4];
            file.read_exact(&mut raw)?;
            let v: Vec<_> = raw
                .chunks_exact(4)
                .map(|a| f32::from_le_bytes(a.try_into().unwrap()))
                .collect();
            ensure!(v.iter().all(|x| x.is_finite()), "nonfinite codec parameter");
            Ok(v)
        }
        fn halves(file: &mut impl Read, n: usize) -> Result<Vec<f16>> {
            let mut raw = vec![0; n * 2];
            file.read_exact(&mut raw)?;
            let v: Vec<_> = raw
                .chunks_exact(2)
                .map(|a| f16::from_le_bytes([a[0], a[1]]))
                .collect();
            ensure!(v.iter().all(|x| x.is_finite()), "nonfinite codec matrix");
            Ok(v)
        }
        let mut file = std::fs::File::open(path)?;
        let mut magic = [0; 8];
        file.read_exact(&mut magic)?;
        ensure!(&magic == b"KVB1Q3-4", "expected KVB1 Qwen3-4B codec");
        let bias = floats(&mut file, R)?;
        let mut layers = Vec::new();
        for _ in 0..36 {
            let mut start = [0; 4];
            file.read_exact(&mut start)?;
            let start = u32::from_le_bytes(start) as usize;
            ensure!(
                (GLOBAL..R).contains(&start) && start % 2 == 0,
                "invalid KVBits band"
            );
            layers.push(Layer {
                start,
                se: floats(&mut file, 1)?[0],
                sk: floats(&mut file, 8)?,
                sv: floats(&mut file, 8)?,
                mu: floats(&mut file, KV)?,
                ck: floats(&mut file, KV)?,
                cv: floats(&mut file, KV)?,
                encoder: halves(&mut file, 2 * KV * BAND)?,
                wk: halves(&mut file, KV * BAND)?,
                wv: halves(&mut file, KV * BAND)?,
            });
        }
        ensure!(file.read(&mut [0])? == 0, "trailing codec data");
        Ok(Self { bias, layers })
    }
}

// Input coordinates use consecutive pairs. The folded decoder expects
// all low nibbles first, then all high nibbles.
fn coordinate(start: usize, i: usize) -> usize {
    if i < GLOBAL {
        i
    } else {
        GLOBAL + (start - GLOBAL + i - GLOBAL) % (R - GLOBAL)
    }
}

fn pack(h: &[f32]) -> Code {
    let level = |x: f32| ((x + 15.) * 0.5).round_ties_even().clamp(0., 15.) as u8;
    std::array::from_fn(|i| level(h[2 * i]) | (level(h[2 * i + 1]) << 4))
}

fn unpack(code: &Code, start: usize, z: &mut [f32; BAND]) {
    for i in 0..BAND / 2 {
        let byte = code[coordinate(start, 2 * i) / 2];
        z[i] = (byte & 15) as f32 * 2. - 15.;
        z[i + BAND / 2] = (byte >> 4) as f32 * 2. - 15.;
    }
}

fn angles(pos: usize) -> [(f32, f32); D / 2] {
    std::array::from_fn(|i| (pos as f32 * 1e6f32.powf(-(i as f32) / 64.)).sin_cos())
}

fn project(input: &[f32], weights: &[f16], out: &mut [f32]) {
    debug_assert_eq!(weights.len(), input.len() * out.len());
    let mut scratch = [0.; BAND];
    let row = &mut scratch[..out.len()];
    out.fill(0.);
    for (&x, w) in input.iter().zip(weights.chunks_exact(out.len())) {
        w.convert_to_f32_slice(row);
        for (y, &a) in out.iter_mut().zip(row.iter()) {
            *y += a * x;
        }
    }
}

pub(super) struct History {
    codec: Codec,
    codes: Vec<Code>,
    pending: std::collections::VecDeque<Code>,
}

impl History {
    fn encode(&self, layers: &[LayerState], row: usize) -> Code {
        let cs = angles(self.codes.len() + row);
        let mut h = self.codec.bias.clone();
        let mut projected = [0.; BAND];
        for (layer, state) in self.codec.layers.iter().zip(layers) {
            let LayerState::Attn { k, v, .. } = state else {
                unreachable!()
            };
            let mut x = k.row_to_f32(row * KV, KV);
            for (key, mu) in x.chunks_exact_mut(D).zip(layer.mu.chunks_exact(D)) {
                let mut mean = [0.; D];
                mean.copy_from_slice(mu);
                crate::ops::apply_rope_neox_cs(&mut mean, &cs);
                for (a, b) in key.iter_mut().zip(mean) {
                    *a -= b;
                }
            }
            x.extend(v.row_to_f32(row * KV, KV));
            project(&x, &layer.encoder, &mut projected);
            for (i, &p) in projected.iter().enumerate() {
                h[coordinate(layer.start, i)] += layer.se * p;
            }
        }
        pack(&h)
    }

    fn flush(&mut self, state: &mut State, prefill: bool) {
        // Encode a block ahead, but retire exactly one row per decode step.
        // The current token is appended by attn_mix after we free its slot.
        let n =
            (state.pos + usize::from(!prefill)).saturating_sub(self.codes.len() + SINKS + WINDOW);
        if n == 0 {
            return;
        }
        if self.pending.is_empty() {
            let count = if prefill { n } else { BLOCK };
            let new: Vec<_> = (SINKS..SINKS + count)
                .into_par_iter()
                .map(|row| self.encode(&state.layers, row))
                .collect();
            self.pending = new.into();
        }
        self.codes.extend(self.pending.drain(..n));
        if prefill {
            self.pending.shrink_to_fit();
        }
        for layer in &mut state.layers {
            let LayerState::Attn { k, v, .. } = layer else {
                unreachable!()
            };
            for buf in [k, v] {
                let KvBuf::F16(data) = buf else {
                    unreachable!()
                };
                data.drain(SINKS * KV..(SINKS + n) * KV);
                if prefill {
                    data.shrink_to_fit();
                }
            }
        }
    }

    pub(super) fn attend(&self, il: usize, q: &[f32], k: &KvBuf, v: &KvBuf) -> Vec<f32> {
        let l = &self.codec.layers[il];
        let mut out = vec![0.; q.len()];
        let scale = std::f32::consts::LOG2_E / (D as f32).sqrt();
        let n = self.codes.len();
        // Reuse position rotations across all query heads for this layer.
        let rotations: Vec<_> = (SINKS..SINKS + n).map(angles).collect();
        out.par_chunks_mut(D).enumerate().for_each(|(head, y)| {
            let q = &q[head * D..][..D];
            let kv = head / 4;
            let off = kv * D;
            let matrix = off * BAND..(off + D) * BAND;
            let mut query = [0.; BAND];
            project(q, &l.wk[matrix.clone()], &mut query);
            let bias = dot(q, &l.ck[off..off + D]);
            let mut z = [0.; BAND];
            let mut scores = Vec::with_capacity(n + k.len() / KV);
            for (i, code) in self.codes.iter().enumerate() {
                unpack(code, l.start, &mut z);
                let mut mean = [0.; D];
                mean.copy_from_slice(&l.mu[off..off + D]);
                crate::ops::apply_rope_neox_cs(&mut mean, &rotations[i]);
                scores.push(dot(&query, &z) * l.sk[kv] + bias + dot(q, &mean) * scale);
            }
            for row in 0..k.len() / KV {
                scores.push(k.dot_slice(row * KV + off, q) * scale);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for x in &mut scores {
                *x = (*x - max).exp2();
            }
            let total: f32 = scores.iter().sum();
            let mut u = [0.; BAND];
            for (code, &p) in self.codes.iter().zip(&scores) {
                unpack(code, l.start, &mut z);
                for (a, b) in u.iter_mut().zip(z.iter()) {
                    *a += p * b;
                }
            }
            project(&u, &l.wv[matrix], y);
            let mass: f32 = scores[..n].iter().sum();
            for (a, b) in y.iter_mut().zip(&l.cv[off..off + D]) {
                *a = *a * l.sv[kv] + mass * b;
            }
            for (i, &p) in scores[n..].iter().enumerate() {
                v.axpy_slice(i * KV + off, p, y);
            }
            for a in y {
                *a /= total;
            }
        });
        out
    }
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

/// Single text sequence. Prefill uses the regular F16 CPU cache, then
/// compacts it once. Each decode step appends to the exact tail.
pub struct Session<'m, 'a> {
    model: &'m Model<'a>,
    state: State,
    history: History,
}

impl<'m, 'a> Session<'m, 'a> {
    pub fn prefill(model: &'m Model<'a>, codec: Codec, tokens: &[u32]) -> Result<(Self, Vec<f32>)> {
        let c = &model.cfg;
        ensure!(
            c.arch == "qwen3"
                && c.n_layer == 36
                && c.n_head == 32
                && c.n_head_kv == 8
                && c.head_dim == D
                && c.n_embd == 2560
                && c.rope_base == 1e6
                && !c.is_moe()
                && !c.swa.iter().any(|&s| s)
                && model.loras.is_empty()
                && model.w.lora_baked.is_empty(),
            "KVBits requires unmodified Qwen3-4B (RoPE base 1000000)"
        );
        ensure!(
            (1..=LIMIT).contains(&tokens.len()),
            "expected 1..=32768 prompt tokens"
        );
        let mut state = State::new_with_kv(c, CpuKvPrecision::F16);
        let logits = model.prefill(&mut state, tokens, &mut |_| {});
        ensure!(state.pos == tokens.len(), "prefill cancelled");
        let mut history = History {
            codec,
            codes: Vec::new(),
            pending: Default::default(),
        };
        history.flush(&mut state, true);
        Ok((
            Self {
                model,
                state,
                history,
            },
            logits,
        ))
    }

    pub fn coded_tokens(&self) -> usize {
        self.history.codes.len()
    }

    pub fn cache_bytes(&self) -> usize {
        self.state.kv_logical_bytes() + self.coded_tokens() * R / 2
    }

    pub fn step(&mut self, token: u32) -> Result<Vec<f32>> {
        let pos = self.state.pos;
        ensure!(pos < LIMIT, "KVBits context limit reached");
        self.history.flush(&mut self.state, false);
        let m = self.model;
        let mut x = m.embed(token);
        let history = (!self.history.codes.is_empty()).then_some(&self.history);
        for (il, layer) in self.state.layers.iter_mut().enumerate() {
            m.block(il, &mut x, layer, pos, [pos as i32; 4], history);
            m.apply_cvec(&mut x, il, 1);
        }
        self.state.pos += 1;
        self.state.rope_pos = [self.state.pos as i32; 4];
        Ok(m.head(&x, &m.w.get("output_norm.weight")?.to_f32()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_wrapped_band() {
        let mut h = [0.; R];
        h[..4].copy_from_slice(&[-20., 20., -14., -12.]);
        h[R - 2..].copy_from_slice(&[5., -7.]);
        h[GLOBAL..GLOBAL + 2].copy_from_slice(&[9., -3.]);
        let packed = pack(&h);
        assert_eq!(packed.len(), 2048);
        assert_eq!(&packed[..2], &[0xf0, 0x20]);
        let mut z = [0.; BAND];
        unpack(&packed, R - 2, &mut z);
        assert_eq!(&z[128..130], &[5., 9.]);
        assert_eq!(&z[BAND / 2 + 128..BAND / 2 + 130], &[-7., -3.]);
        assert_eq!(z[0], -15.);
        assert_eq!(z[BAND / 2], 15.);
    }

    fn exact(k: KvBuf, v: KvBuf) -> LayerState {
        LayerState::Attn {
            k,
            v,
            window: 0,
            ik: vec![],
        }
    }

    #[test]
    fn retire_one_row_per_step_preserving_sinks() {
        let mut history = History {
            codec: Codec {
                bias: vec![0.; R],
                layers: vec![],
            },
            codes: vec![],
            pending: Default::default(),
        };
        let mut state = State {
            layers: vec![exact(KvBuf::F16(vec![]), KvBuf::F16(vec![]))],
            pos: 0,
            rope_pos: [0; 4],
            kv_precision: CpuKvPrecision::F16,
            ple_hist: vec![],
            ple_prev: [-1; 2],
            saved: None,
            undo: None,
        };
        for pos in 0..166 {
            history.flush(&mut state, false);
            let LayerState::Attn { k, v, .. } = &mut state.layers[0] else {
                unreachable!()
            };
            for buf in [k, v] {
                buf.push_f32(&[pos as f32; KV]);
                assert_eq!(buf.len() / KV, (pos + 1).min(132));
                if pos >= 132 {
                    assert_eq!(buf.row_to_f32(3 * KV, 1), [3.]);
                    assert_eq!(buf.row_to_f32(4 * KV, 1), [(pos - 127) as f32]);
                }
            }
            state.pos += 1;
            assert_eq!(history.codes.len(), state.pos.saturating_sub(132));
        }
    }

    #[test]
    #[ignore = "requires STRATA_KVB_CODEC and STRATA_KVB_REFERENCE from tools/kvbits_reference.py"]
    fn upstream_cpu_parity() -> Result<()> {
        let codec = Codec::load(std::env::var("STRATA_KVB_CODEC")?)?;
        let bytes = std::fs::read(std::env::var("STRATA_KVB_REFERENCE")?)?;
        let mut data = bytes.as_slice();
        fn halves(data: &mut &[u8], rows: usize, prefix: usize) -> KvBuf {
            let mut vec = vec![f16::ZERO; prefix * KV];
            vec.extend(
                data.split_off(..rows * KV * 2)
                    .unwrap()
                    .chunks_exact(2)
                    .map(|a| f16::from_le_bytes([a[0], a[1]])),
            );
            KvBuf::F16(vec)
        }
        fn floats(data: &mut &[u8]) -> Vec<f32> {
            data.split_off(..32 * D * 4)
                .unwrap()
                .chunks_exact(4)
                .map(|a| f32::from_le_bytes(a.try_into().unwrap()))
                .collect()
        }
        let layers: Vec<_> = (0..36)
            .map(|_| exact(halves(&mut data, 3, SINKS), halves(&mut data, 3, SINKS)))
            .collect();
        let mut history = History {
            codec,
            codes: vec![],
            pending: Default::default(),
        };
        let mut reference_codes = Vec::new();
        for row in SINKS..SINKS + 3 {
            let got = history.encode(&layers, row);
            let want = data.split_off(..R / 2).unwrap();
            let errors = got.iter().zip(want).filter(|(a, b)| a != b).count();
            eprintln!("row {row}: {errors} differing bytes");
            assert!(errors <= 1);
            reference_codes.push(want.try_into().unwrap());
        }
        history.codes = reference_codes;
        for il in [0, 35] {
            let q = floats(&mut data);
            let k = halves(&mut data, 132, 0);
            let v = halves(&mut data, 132, 0);
            let want = floats(&mut data);
            let got = history.attend(il, &q, &k, &v);
            let error = got
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .reduce(f32::max)
                .unwrap();
            eprintln!("layer {il}: max absolute error {error}");
            assert!(got.iter().all(|x| x.is_finite()) && error < 1e-4);
        }
        assert!(data.is_empty());
        Ok(())
    }
}
