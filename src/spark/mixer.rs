use super::*;

pub(super) enum Mixer {
    Delta(Delta),
    Mla(Mla),
    Attention(Attention),
}

// The loop shares parameters, never state. Each logical layer owns one cache.
pub(super) enum Cache {
    Delta { history: Vec<f32>, state: Vec<f32> },
    Attention { keys: Vec<f32>, values: Vec<f32> },
}

impl Mixer {
    pub fn load(l: &Loader, i: usize) -> Result<Self> {
        let m = |name: &str, c, r| l.matrix(&format!("blk.{i}.{name}.weight"), c, r);
        let v = |name: &str, n| l.vector(&format!("blk.{i}.{name}.weight"), n);
        Ok(match i {
            0 | 2 | 4 => Self::Delta(Delta {
                q: m("delta_q", 256, 128)?,
                k: m("delta_k", 256, 128)?,
                v: m("delta_v", 256, 384)?,
                conv: m("delta_conv", 4, 640)?,
                decay: m("delta_decay", 256, 4)?,
                write: m("delta_write", 256, 4)?,
                bias: v("delta_decay_bias", 4)?,
                scale: v("delta_decay_scale", 4)?,
                down: m("delta_gate_down", 256, 16)?,
                up: m("delta_gate_up", 16, 384)?,
                norm: v("delta_norm", 96)?,
                output: m("delta_output", 384, 256)?,
            }),
            1 | 5 => Self::Mla(Mla {
                q: m("attn_q", 256, 256)?,
                kv: m("attn_kv_a", 256, 64)?,
                norm: v("attn_kv_a_norm", 64)?,
                rope: m("attn_k_rope", 256, 32)?,
                kb: m("attn_k_b", 64, 128)?,
                vb: m("attn_v_b", 64, 256)?,
                output: m("attn_output", 256, 256)?,
            }),
            3 => Self::Attention(Attention {
                q: m("attn_q", 256, 256)?,
                k: m("attn_k", 256, 256)?,
                v: m("attn_v", 256, 256)?,
                output: m("attn_output", 256, 256)?,
            }),
            _ => unreachable!(),
        })
    }
    pub fn cache(&self) -> Cache {
        match self {
            Self::Delta(_) => Cache::Delta {
                history: vec![0.; 640 * 3],
                state: vec![0.; 384 * 32],
            },
            _ => Cache::Attention {
                keys: Vec::new(),
                values: Vec::new(),
            },
        }
    }
    pub fn run(&self, cache: &mut Cache, x: &[f32], pos: usize, active: bool) -> Vec<f32> {
        match (self, cache) {
            (Self::Delta(d), Cache::Delta { history, state }) => d.run(x, history, state, active),
            (Self::Mla(m), Cache::Attention { keys, values }) => m.run(x, keys, values, pos),
            (Self::Attention(a), Cache::Attention { keys, values }) => {
                a.run(x, keys, values, pos, active)
            }
            _ => unreachable!(),
        }
    }
}

pub(super) struct Delta {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    conv: Matrix,
    decay: Matrix,
    write: Matrix,
    bias: Vec<f32>,
    scale: Vec<f32>,
    down: Matrix,
    up: Matrix,
    norm: Vec<f32>,
    output: Matrix,
}
impl Delta {
    fn run(&self, x: &[f32], history: &mut [f32], state: &mut [f32], active: bool) -> Vec<f32> {
        let mut raw = self.q.mv(x);
        raw.extend(self.k.mv(x));
        raw.extend(self.v.mv(x));
        let mut y = [0.; 640];
        for i in 0..640 {
            let w = self.conv.row(i);
            let mut s = raw[i] * w[0];
            for lag in 0..3 {
                s += history[lag * 640 + i] * w[lag + 1];
            }
            y[i] = s * sigmoid(s);
        }
        history.copy_within(..1280, 640);
        history[..640].copy_from_slice(&raw);
        for head in y[..256].chunks_exact_mut(32) {
            let len = squares(head).sqrt().max(1e-6);
            for t in head {
                *t /= len;
            }
        }
        let decay = self.decay.mv(x);
        let write = self.write.mv(x);
        let mut out = vec![0.; 384];
        for h in 0..4 {
            let z = decay[h] + self.bias[h];
            let softplus = if z > 20. { z } else { z.exp().ln_1p() };
            let alpha = (-self.scale[h].exp() * softplus).exp();
            let beta = sigmoid(write[h]);
            let q = &y[h * 32..h * 32 + 32];
            let k = &y[128 + h * 32..160 + h * 32];
            for j in h * 96..(h + 1) * 96 {
                let row = &mut state[j * 32..j * 32 + 32];
                for v in row.iter_mut() {
                    *v *= alpha;
                }
                let delta = beta * (y[256 + j] - dot(row, k));
                add(row, k, delta);
                if active {
                    out[j] = dot(row, q);
                }
            }
        }
        if !active {
            return Vec::new();
        }
        for head in out.chunks_exact_mut(96) {
            normalize(head, &self.norm);
        }
        for (v, g) in out.iter_mut().zip(self.up.mv(&self.down.mv(x))) {
            *v *= sigmoid(g);
        }
        self.output.mv(&out)
    }
}

fn rope(x: &mut [f32], pos: usize) {
    let half = x.len() / 2;
    for i in 0..half {
        let angle = pos as f32 * 500000f32.powf(-(i as f32) / half as f32);
        let (s, c) = angle.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

pub(super) struct Attention {
    q: Matrix,
    k: Matrix,
    v: Matrix,
    output: Matrix,
}
impl Attention {
    fn run(
        &self,
        x: &[f32],
        keys: &mut Vec<f32>,
        values: &mut Vec<f32>,
        pos: usize,
        active: bool,
    ) -> Vec<f32> {
        let mut key = self.k.mv(x);
        for k in key.chunks_exact_mut(64) {
            rope(k, pos);
        }
        keys.extend(key);
        values.extend(self.v.mv(x));
        if !active {
            return Vec::new();
        }
        let mut q = self.q.mv(x);
        let mut out = [0.; 256];
        let start = (pos + 1).saturating_sub(WINDOW) * 256;
        for (h, query) in q.chunks_exact_mut(64).enumerate() {
            rope(query, pos);
            let r = h * 64..h * 64 + 64;
            let mut scores: Vec<_> = keys[start..]
                .chunks_exact(256)
                .map(|k| dot(query, &k[r.clone()]) / 8.)
                .collect();
            softmax(&mut scores);
            for (p, v) in scores.into_iter().zip(values[start..].chunks_exact(256)) {
                add(&mut out[r.clone()], &v[r.clone()], p);
            }
        }
        self.output.mv(&out)
    }
}

pub(super) struct Mla {
    q: Matrix,
    kv: Matrix,
    norm: Vec<f32>,
    rope: Matrix,
    kb: Matrix,
    vb: Matrix,
    output: Matrix,
}
impl Mla {
    fn run(&self, x: &[f32], keys: &mut Vec<f32>, latents: &mut Vec<f32>, pos: usize) -> Vec<f32> {
        let mut k = self.rope.mv(x);
        rope(&mut k, pos);
        keys.extend(k);
        let mut latent = self.kv.mv(x);
        normalize(&mut latent, &self.norm);
        latents.extend(latent);
        let mut q = self.q.mv(x);
        let mut out = [0.; 256];
        for (h, query) in q.chunks_exact_mut(64).enumerate() {
            let (content, rotary) = query.split_at_mut(32);
            rope(rotary, pos);
            // Absorb the key up-projection in the query and attend in latent space.
            let mut absorbed = [0.; 64];
            for (i, &c) in content.iter().enumerate() {
                add(&mut absorbed, self.kb.row(h * 32 + i), c);
            }
            let mut scores: Vec<_> = keys
                .chunks_exact(32)
                .zip(latents.chunks_exact(64))
                .map(|(k, l)| (dot(&absorbed, l) + dot(rotary, k)) / 8.)
                .collect();
            softmax(&mut scores);
            let mut mixed = [0.; 64];
            for (p, l) in scores.into_iter().zip(latents.chunks_exact(64)) {
                add(&mut mixed, l, p);
            }
            for i in h * 64..h * 64 + 64 {
                out[i] = dot(self.vb.row(i), &mixed);
            }
        }
        self.output.mv(&out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn identity() -> Matrix {
        let mut data = vec![0.; 256 * 256];
        for i in 0..256 {
            data[i * 257] = 1.;
        }
        Matrix { cols: 256, data }
    }
    #[test]
    fn exited_token_is_visible_until_it_leaves_the_window() {
        let a = Attention {
            q: identity(),
            k: identity(),
            v: identity(),
            output: identity(),
        };
        let (mut k, mut v) = (Vec::new(), Vec::new());
        assert!(a.run(&[1.; 256], &mut k, &mut v, 0, false).is_empty());
        for pos in 1..WINDOW - 1 {
            a.run(&[0.; 256], &mut k, &mut v, pos, false);
        }
        let last = a.run(&[0.; 256], &mut k, &mut v, WINDOW - 1, true);
        assert_eq!(last, vec![1. / WINDOW as f32; 256]);
        assert_eq!(
            a.run(&[0.; 256], &mut k, &mut v, WINDOW, true),
            vec![0.; 256]
        );
    }
}
