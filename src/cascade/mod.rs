//! Nemotron Labs Cascade 3 30B-A3B. Each block has exactly one mixer and one residual.
//! Keep the Mamba state and KV on the host. Dense projections and selected expert matrices
//! use the shared GPU budget, with the remaining experts evaluated from the mapped GGUF.
pub mod chat;
use crate::{
    deepseek::mat::{self, Mat, vec_f32},
    gguf::Gguf,
    ops,
};
use anyhow::{Context, Result, ensure};
use rayon::prelude::*;

pub const ARCH: &str = "nemotron_h_moe";
const WIDTH: usize = 2688;
const INNER: usize = 4096;
const HEADS: usize = 64;
const GROUPS: usize = 8;
const STATE: usize = 128;
const CHANNELS: usize = INNER + 2 * GROUPS * STATE;
const EXPERTS: usize = 128;
const USED: usize = 6;
const HD: usize = 128;
const KV: usize = 2 * HD;

#[derive(Debug)]
pub struct Config {
    pub n_ctx: usize,
    pub n_layer: usize,
    pub n_expert: usize,
    pub vocab: usize,
    eps: f32,
    scale: f32,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        ensure!(g.get("general.architecture")?.as_str() == Some(ARCH), "expected {ARCH}");
        let get = |k: &str| g.get(&format!("{ARCH}.{k}"));
        let u = |k: &str| -> Result<usize> { Ok(get(k)?.as_u64().context("expected integer")? as usize) };
        for (k, n) in [
            ("block_count", 52),
            ("embedding_length", WIDTH),
            ("attention.head_count", 32),
            ("attention.key_length", HD),
            ("attention.value_length", HD),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", STATE),
            ("ssm.group_count", GROUPS),
            ("ssm.inner_size", INNER),
            ("ssm.time_step_rank", HEADS),
            ("expert_count", EXPERTS),
            ("expert_used_count", USED),
            ("expert_shared_count", 1),
            ("expert_group_count", 1),
            ("expert_feed_forward_length", 1856),
            ("expert_shared_feed_forward_length", 3712),
        ] {
            ensure!(u(k)? == n, "unsupported {ARCH}.{k}, expected {n} for Cascade 3 30B");
        }
        ensure!(
            get("expert_weights_norm")?.as_u64() == Some(1),
            "expected normalized routing"
        );
        let eps = get("attention.layer_norm_rms_epsilon")?
            .as_f32()
            .context("missing RMS epsilon")?;
        let scale = get("expert_weights_scale")?.as_f32().context("missing expert scale")?;
        let vocab = u("vocab_size")?;
        ensure!(
            vocab == 131072 && eps > 0. && scale.is_finite(),
            "invalid Cascade configuration"
        );
        Ok(Self {
            n_ctx: crate::ctx_limit(u("context_length")?),
            n_layer: u("block_count")?,
            n_expert: EXPERTS,
            vocab,
            eps,
            scale,
        })
    }
}

struct Mamba<'a> {
    input: Mat<'a>,
    output: Mat<'a>,
    conv: Vec<f32>,
    bias: Vec<f32>,
    a: Vec<f32>,
    d: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
    history: Vec<f32>,
    state: Vec<f32>,
}
struct Attention<'a> {
    q: Mat<'a>,
    k: Mat<'a>,
    v: Mat<'a>,
    out: Mat<'a>,
    keys: Vec<f32>,
    values: Vec<f32>,
    cache: Option<(crate::backend::Buf, crate::backend::Buf, usize)>,
}
struct Moe<'a> {
    router: Mat<'a>,
    bias: Vec<f32>,
    up: Mat<'a>,
    down: Mat<'a>,
    shared_up: Mat<'a>,
    shared_down: Mat<'a>,
}
enum Mixer<'a> {
    Recurrent(Mamba<'a>),
    Attention(Attention<'a>),
    Experts(Moe<'a>),
}

pub struct Cascade<'a> {
    pub cfg: Config,
    embed: Mat<'a>,
    layers: Vec<(Vec<f32>, Mixer<'a>)>,
    norm: Vec<f32>,
    output: Mat<'a>,
    pub toks: Vec<u32>,
    // Fill a partial expert cache in token order before switching to layer-major batches.
    min_expert_bytes: usize,
    chunk: usize,
    fast: bool,
}

fn mv(m: &Mat, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0.; m.rows];
    m.matvec(x, &mut y);
    y
}

// Keep the GEMV arithmetic used for decode. A larger GPU job would switch to
// GEMM, which can change routing decisions even on identical prompt prefixes.
fn project(m: &Mat, x: &[f32]) -> Vec<f32> {
    let n = x.len() / m.cols;
    if n == 1 {
        return mv(m, x);
    }
    if m.gpu.is_none() {
        return mat::matvec_rows(m, &x.chunks_exact(m.cols).collect::<Vec<_>>());
    }
    let jobs: Vec<_> = (0..n).step_by(4).map(|i| (*m, (n - i).min(4))).collect();
    mat::matvec_rows_many(&jobs, x)
}

fn scan(state: &mut [f32], b: &[f32], c: &[f32], decay: f32, input: f32) -> f32 {
    let mut sum = [0.; 8];
    for i in 0..STATE {
        state[i] = state[i] * decay + b[i] * input;
        sum[i % 8] += state[i] * c[i];
    }
    sum.iter().sum()
}

fn dense(m: &Mat, x: &[f32]) -> Vec<f32> {
    mat::matvec_rows(m, &x.chunks_exact(m.cols).collect::<Vec<_>>())
}

impl Mamba<'_> {
    // All mutable state stays in scratch until the complete chunk succeeds.
    fn cuda_chunk(&mut self, x: &[f32], eps: f32) -> Option<Vec<f32>> {
        let nt = x.len() / WIDTH;
        let dev = mat::dev::get()?.lock().unwrap();
        let card = dev.part_of(&self.input)?;
        if dev.part_of(&self.output)? != card {
            return None;
        }
        let p = &dev.parts[card];
        let be = &*p.be;
        let params = [&self.conv[..], &self.bias, &self.dt, &self.a, &self.d, &self.norm].concat();
        let sizes = [
            x.len(),
            params.len(),
            self.history.len(),
            self.history.len(),
            self.state.len(),
            nt * self.input.rows,
            nt * (CHANNELS + 2 * HEADS),
            nt * INNER,
            nt * INNER,
        ];
        let (buf, off) = mat::dev::sections(p, &sizes.map(|n| n * 4))?;
        let a = |i: usize| buf.addr() + off[i] as u64;
        for (i, data) in [(0, x), (1, &params[..]), (2, &self.history), (4, &self.state)] {
            be.put(data, &buf, off[i] / 4).ok()?;
        }
        be.gemm_dense(dev.tensor(self.input.gpu?), nt, a(0), WIDTH, a(5), self.input.rows, 0)
            .ok()?;
        be.cascade_scan(a(5), a(1), a(2), a(3), a(6), a(4), a(7), nt).ok()?;
        let norm = a(1) + 4 * (params.len() - INNER) as u64;
        be.rms_norm_streams(a(7), norm, a(8), INNER / GROUPS, GROUPS, nt, eps, 0)
            .ok()?;
        be.gemm_dense(dev.tensor(self.output.gpu?), nt, a(8), INNER, a(0), WIDTH, 0)
            .ok()?;
        let result = be.get(&buf, off[0] / 4, x.len()).ok()?;
        let history = be.get(&buf, off[3] / 4, self.history.len()).ok()?;
        let state = be.get(&buf, off[4] / 4, self.state.len()).ok()?;
        self.history = history;
        self.state = state;
        Some(result)
    }

    fn forward(&mut self, x: &[f32], eps: f32) -> Vec<f32> {
        let mut proj = project(&self.input, x);
        let mut y = vec![0.; x.len() / WIDTH * INNER];
        for (row, out) in proj.chunks_exact_mut(self.input.rows).zip(y.chunks_exact_mut(INNER)) {
            self.advance(row, eps, out);
        }
        project(&self.output, &y)
    }

    fn advance(&mut self, proj: &mut [f32], eps: f32, y: &mut [f32]) {
        let (z, rest) = proj.split_at_mut(INNER);
        let (xbc, dt) = rest.split_at_mut(CHANNELS);
        for (i, v) in xbc.iter_mut().enumerate() {
            let w = &self.conv[4 * i..][..4];
            let h = &mut self.history[3 * i..][..3];
            let y = h[0] * w[0] + h[1] * w[1] + h[2] * w[2] + *v * w[3];
            h.copy_within(1.., 0);
            h[2] = *v;
            *v = ops::silu(y + self.bias[i]);
        }
        let (x, bc) = xbc.split_at(INNER);
        let (b, c) = bc.split_at(GROUPS * STATE);
        // Each contiguous group of heads shares one B and C vector. Decay is scalar per head.
        let width = INNER / HEADS;
        self.state
            .par_chunks_mut(width * STATE)
            .zip(z.par_chunks_mut(width))
            .enumerate()
            .for_each(|(h, (state, gate))| {
                let off = h / (HEADS / GROUPS) * STATE;
                let t = dt[h] + self.dt[h];
                let delta = if t > 20. { t } else { t.exp().ln_1p() };
                let decay = (self.a[h] * delta).exp();
                for (i, s) in state.chunks_exact_mut(STATE).enumerate() {
                    let v = x[h * width + i];
                    let y = scan(s, &b[off..], &c[off..], decay, delta * v);
                    gate[i] = ops::silu(gate[i]) * (y + self.d[h] * v);
                }
            });
        let group = INNER / GROUPS;
        for ((src, w), dst) in z
            .chunks_exact(group)
            .zip(self.norm.chunks_exact(group))
            .zip(y.chunks_exact_mut(group))
        {
            ops::rms_norm(src, w, eps, dst);
        }
    }
}

impl Attention<'_> {
    // Keep the host copy for fallback. Rebuild the device copy after a reset,
    // a missed upload or a capacity change.
    fn cuda_attention(&mut self, q: &[f32], base: usize, n: usize) -> Option<Vec<f32>> {
        let dev = mat::dev::get()?.lock().unwrap();
        let p = dev.parts.first()?;
        let be = &*p.be;
        if be.kv_words(KV, HD) != KV || be.kv_words_v(KV, HD) != KV {
            return None;
        }
        if self
            .cache
            .as_ref()
            .is_none_or(|(k, _, _)| k.len() < 2 * KV * (base + n))
        {
            self.cache = None;
            let size = 2 * KV * (base + n).next_power_of_two().max(512);
            self.cache = Some((be.alloc(size).ok()?, be.alloc(size).ok()?, 0));
        }
        let (k, v, valid) = self.cache.as_mut()?;
        let start = if *valid == base { base * KV } else { 0 };
        *valid = 0;
        let bits = |x: &[f32]| {
            x[start..]
                .iter()
                .map(|&f| half::f16::from_f32(f).to_bits())
                .collect::<Vec<_>>()
        };
        be.put(&bits(&self.keys), k, start).ok()?;
        be.put(&bits(&self.values), v, start).ok()?;
        *valid = base + n;
        let (b, o) = mat::dev::sections(
            p,
            &[
                4 * q.len(),
                8,
                4 * q.len(),
                4 * 32 * crate::backend::ATT_SPLITS * (HD + 2),
            ],
        )?;
        let a = |i: usize| b.addr() + o[i] as u64;
        be.put(q, &b, 0).ok()?;
        be.put(&[base as i32, 0], &b, o[1] / 4).ok()?;
        let scale = 1. / (HD as f32).sqrt();
        if n == 1 {
            be.attn_decode(a(0), k.addr(), v.addr(), 0, a(2), a(3), a(1), 32, 2, HD, scale, 1)
                .ok()?;
        } else {
            be.attn_prefill_m(a(0), k.addr(), v.addr(), 0, a(2), a(1), n, 32, 2, HD, scale, 0, 0, 0, 0)
                .ok()?;
        }
        be.get(&b, o[2] / 4, q.len()).ok()
    }

    fn forward(&mut self, x: &[f32], fast: bool) -> Vec<f32> {
        let base = self.keys.len() / KV;
        let n = x.len() / WIDTH;
        // No positional rotation. Each KV head serves 16 adjacent queries.
        let q = if n == 1 {
            let mut qkv = mat::matvec_many(&[self.q, self.k, self.v], x, 0);
            self.keys.extend_from_slice(&qkv[32 * HD..32 * HD + KV]);
            self.values.extend_from_slice(&qkv[32 * HD + KV..]);
            qkv.truncate(32 * HD);
            qkv
        } else if fast {
            let mut rows = mat::matvec_rows_sets(&[(self.q, 0), (self.k, 0), (self.v, 0)], x, n);
            let qlen = n * 32 * HD;
            self.keys.extend_from_slice(&rows[qlen..qlen + n * KV]);
            self.values.extend_from_slice(&rows[qlen + n * KV..]);
            rows.truncate(qlen);
            rows
        } else {
            self.keys.extend(project(&self.k, x));
            self.values.extend(project(&self.v, x));
            project(&self.q, x)
        };
        if fast && let Some(y) = self.cuda_attention(&q, base, n) {
            return dense(&self.out, &y);
        }
        let mut y = vec![0.; q.len()];
        y.par_chunks_mut(16 * HD)
            .zip(q.par_chunks(16 * HD))
            .enumerate()
            .for_each(|(i, (out, query))| {
                let (token, h) = (i / 2, i % 2);
                ops::grouped_attention::<16>(
                    query,
                    out,
                    &self.keys,
                    &self.values,
                    base + token + 1,
                    1. / (HD as f32).sqrt(),
                    |j| j * KV + h * HD,
                    ops::softmax,
                );
            });
        project(&self.out, &y)
    }
}

fn route(logits: &[f32], bias: &[f32], scale: f32) -> Vec<(usize, f32)> {
    let scores: Vec<_> = logits.iter().copied().map(ops::sigmoid).collect();
    // Correction bias changes selection only, not the mixture weights.
    let corrected: Vec<_> = scores.iter().zip(bias).map(|(s, b)| s + b).collect();
    let ids = ops::top_k(&corrected, USED);
    let sum = ids.iter().map(|&i| scores[i]).sum::<f32>().max(1e-4);
    ids.into_iter().map(|i| (i, scores[i] / sum * scale)).collect()
}

fn relu2(y: &mut [f32]) {
    for v in y {
        *v = v.max(0.).powi(2);
    }
}

/// Experts assigned to one device. Each job lists token rows in prompt order.
#[derive(Default)]
struct ExpertBatch<'a> {
    jobs: Vec<(Mat<'a>, Mat<'a>, Vec<usize>)>,
    rows: usize,
}

impl ExpertBatch<'_> {
    fn run(&self, x: &[f32]) -> Vec<f32> {
        if self.jobs.is_empty() {
            return vec![];
        }
        if x.len() == WIDTH {
            let ups: Vec<_> = self.jobs.iter().map(|j| j.0).collect();
            let downs: Vec<_> = self.jobs.iter().map(|j| j.1).collect();
            let mut hidden = mat::matvec_many_cpu_shared(&ups, x).unwrap_or_else(|| mat::matvec_many(&ups, x, 0));
            relu2(&mut hidden);
            let width = ups[0].rows;
            if downs[0].gpu.is_none() {
                let rows = hidden.chunks_exact(width).collect::<Vec<_>>();
                if let Some(y) = mat::matvec_many_cpu(&downs, &rows) {
                    return y;
                }
            }
            return mat::matvec_many(&downs, &hidden, width);
        }
        let mut packed = Vec::with_capacity(self.rows * WIDTH);
        for (_, _, tokens) in &self.jobs {
            for &t in tokens {
                packed.extend_from_slice(&x[t * WIDTH..][..WIDTH]);
            }
        }
        if self.jobs[0].0.gpu.is_none() {
            // Read a CPU weight row once for all tokens routed to this expert.
            let mut y = Vec::with_capacity(packed.len());
            for (up, down, tokens) in &self.jobs {
                let input = &packed[y.len()..][..tokens.len() * WIDTH];
                let mut hidden = project(up, input);
                relu2(&mut hidden);
                y.extend(project(down, &hidden));
            }
            return y;
        }
        // Queue the resident projections together for one readback per stage.
        let (mut ups, mut downs) = (Vec::new(), Vec::new());
        for (up, down, tokens) in &self.jobs {
            for i in (0..tokens.len()).step_by(4) {
                let n = 4.min(tokens.len() - i);
                ups.push((*up, n));
                downs.push((*down, n));
            }
        }
        let mut hidden = mat::matvec_rows_many(&ups, &packed);
        relu2(&mut hidden);
        mat::matvec_rows_many(&downs, &hidden)
    }
}

impl<'a> Moe<'a> {
    fn cuda_shared(&self, x: &[f32]) -> Option<Vec<f32>> {
        let dev = mat::dev::get()?.lock().unwrap();
        let p = dev.parts.first()?;
        let (b, o) = mat::dev::sections(p, &[4 * x.len(), 4 * x.len()])?;
        p.be.put(x, &b, 0).ok()?;
        dev.nemo_dense_chunk_dev(
            &self.shared_up,
            &self.shared_down,
            b.addr(),
            b.addr() + o[1] as u64,
            x.len() / WIDTH,
            0.,
            false,
        )?;
        p.be.get(&b, o[1] / 4, x.len()).ok()
    }

    fn forward(&self, x: &[f32], scale: f32, fast: bool, remaining: usize) -> Vec<f32> {
        let logits = if fast {
            dense(&self.router, x)
        } else {
            project(&self.router, x)
        };
        let mut groups: [Vec<usize>; EXPERTS] = std::array::from_fn(|_| Vec::new());
        let mut order = Vec::new();
        let mut routes = Vec::with_capacity(logits.len() / EXPERTS * USED);
        for (t, row) in logits.chunks_exact(EXPERTS).enumerate() {
            for (id, w) in route(row, &self.bias, scale) {
                if groups[id].is_empty() {
                    order.push(id);
                    for m in [&self.up, &self.down] {
                        if fast {
                            m.prefetch_expert_whole(id, EXPERTS);
                        } else {
                            m.prefetch_expert(id, EXPERTS);
                        }
                    }
                }
                routes.push((id, groups[id].len(), w));
                groups[id].push(t);
            }
        }
        if fast {
            let mut pairs = vec![vec![]; EXPERTS];
            for (i, &(id, _, w)) in routes.iter().enumerate() {
                pairs[id].push((i / USED, i % USED, w));
            }
            let mut ups = Vec::new();
            let mut downs = Vec::new();
            let mut selected = Vec::new();
            // Reserve room for later layers. Without this a single long
            // prompt puts every expert of the first few layers in VRAM.
            order.sort_by_key(|&id| std::cmp::Reverse(groups[id].len()));
            let left = mat::budget_left();
            let reserve = left - left / remaining;
            for &id in &order {
                let load = |m: &Mat<'a>| {
                    let host = m.expert_host(id, EXPERTS);
                    if mat::budget_left() < reserve + host.data.len()
                        && !mat::dev::get().is_some_and(|d| d.lock().unwrap().resident(host.data))
                    {
                        return host;
                    }
                    m.expert_opt_in(id, EXPERTS, false, &self.up, self.down.data.len())
                };
                let up = load(&self.up);
                let down = load(&self.down);
                ups.push(if up.gpu.is_none() { up.staged() } else { up });
                downs.push(if down.gpu.is_none() { down.staged() } else { down });
                selected.push(std::mem::take(&mut pairs[id]));
            }
            if let Some(mut out) = mat::relu2_stream(&ups, &downs, &selected, &vec![0; ups.len()], x, USED, 0.) {
                let shared = self.cuda_shared(x).unwrap_or_else(|| {
                    let mut hidden = dense(&self.shared_up, x);
                    relu2(&mut hidden);
                    dense(&self.shared_down, &hidden)
                });
                for (o, v) in out.iter_mut().zip(shared) {
                    *o += v;
                }
                return out;
            }
        }
        let mut offsets = [(false, 0); EXPERTS];
        let (mut host, mut device) = (ExpertBatch::default(), ExpertBatch::default());
        for id in order {
            let up = self
                .up
                .expert_opt_in(id, EXPERTS, false, &self.up, self.down.data.len());
            let down = self
                .down
                .expert_opt_in(id, EXPERTS, false, &self.up, self.down.data.len());
            let resident = up.gpu.is_some();
            let batch = if resident { &mut device } else { &mut host };
            offsets[id] = (resident, batch.rows);
            batch.rows += groups[id].len();
            batch.jobs.push((up, down, std::mem::take(&mut groups[id])));
        }
        let gpu = || {
            let outputs = device.run(x);
            let mut shared = project(&self.shared_up, x);
            relu2(&mut shared);
            (outputs, project(&self.shared_down, &shared))
        };
        let ((device, shared), host) = if host.rows > 0 && (device.rows > 0 || self.shared_up.gpu.is_some()) {
            rayon::join(gpu, || host.run(x))
        } else {
            (gpu(), host.run(x))
        };
        // Preserve the router's accumulation order even when devices finish out of order.
        let mut y = vec![0.; x.len()];
        for (out, selected) in y.chunks_exact_mut(WIDTH).zip(routes.chunks_exact(USED)) {
            for &(id, row, w) in selected {
                let (resident, base) = offsets[id];
                let outputs = if resident { &device } else { &host };
                let at = (base + row) * WIDTH;
                for (o, v) in out.iter_mut().zip(&outputs[at..at + WIDTH]) {
                    *o += w * v;
                }
            }
        }
        for (o, v) in y.iter_mut().zip(shared) {
            *o += v;
        }
        y
    }
}

impl<'a> Cascade<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        let matrix = |key: &str, cols: usize, rows: usize, count: usize| -> Result<Mat<'a>> {
            let t = g.tensors.get(key).with_context(|| format!("missing {key}"))?;
            ensure!(
                crate::gguf::logical_dims(&t.dims)
                    == crate::gguf::logical_dims(&[cols as u64, rows as u64, count as u64]),
                "unexpected shape for {key}: {:?}",
                t.dims
            );
            if key == "token_embd.weight" {
                Mat::load_host(g, key)
            } else {
                Mat::load(g, key)
            }
        };
        let vector = |key: &str, n: usize| -> Result<Vec<f32>> {
            let t = g.tensors.get(key).with_context(|| format!("missing {key}"))?;
            ensure!(
                t.dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)) == Some(n as u64),
                "bad size for {key}"
            );
            vec_f32(g, key)
        };
        let embed = matrix("token_embd.weight", WIDTH, cfg.vocab, 1)?;
        let output = matrix("output.weight", WIDTH, cfg.vocab, 1)?;
        let norm = vector("output_norm.weight", WIDTH)?;
        let mut layers = Vec::new();
        let arr = |s: &str| -> Result<_> {
            let a = g.get(&format!("{ARCH}.{s}"))?.as_arr().context("missing layer array")?;
            ensure!(a.len() == cfg.n_layer, "bad {s} length");
            Ok(a)
        };
        let kv = arr("attention.head_count_kv")?;
        let ff = arr("feed_forward_length")?;
        for i in 0..cfg.n_layer {
            let key = |n: &str| format!("blk.{i}.{n}");
            let mat = |n: &str, c, r| matrix(&key(n), c, r, 1);
            let v = |n: &str, len| vector(&key(n), len);
            let mixer = match (kv[i].as_u64(), ff[i].as_u64()) {
                (Some(0), Some(0)) => Mixer::Recurrent(Mamba {
                    input: mat("ssm_in.weight", WIDTH, INNER + CHANNELS + HEADS)?,
                    output: mat("ssm_out.weight", INNER, WIDTH)?,
                    conv: v("ssm_conv1d.weight", 4 * CHANNELS)?,
                    bias: v("ssm_conv1d.bias", CHANNELS)?,
                    a: v("ssm_a", HEADS)?,
                    d: v("ssm_d", HEADS)?,
                    dt: v("ssm_dt.bias", HEADS)?,
                    norm: v("ssm_norm.weight", INNER)?,
                    history: vec![0.; 3 * CHANNELS],
                    state: vec![0.; INNER * STATE],
                }),
                (Some(2), Some(0)) => Mixer::Attention(Attention {
                    q: mat("attn_q.weight", WIDTH, 32 * HD)?,
                    k: mat("attn_k.weight", WIDTH, KV)?,
                    v: mat("attn_v.weight", WIDTH, KV)?,
                    out: mat("attn_output.weight", 32 * HD, WIDTH)?,
                    keys: vec![],
                    values: vec![],
                    cache: None,
                }),
                (Some(0), Some(1856)) => Mixer::Experts(Moe {
                    router: mat("ffn_gate_inp.weight", WIDTH, EXPERTS)?,
                    bias: v("exp_probs_b.bias", EXPERTS)?,
                    up: matrix(&key("ffn_up_exps.weight"), WIDTH, 1856, EXPERTS)?,
                    down: matrix(&key("ffn_down_exps.weight"), 1856, WIDTH, EXPERTS)?,
                    shared_up: mat("ffn_up_shexp.weight", WIDTH, 3712)?,
                    shared_down: mat("ffn_down_shexp.weight", 3712, WIDTH)?,
                }),
                _ => anyhow::bail!("unsupported Cascade block {i}"),
            };
            layers.push((v("attn_norm.weight", WIDTH)?, mixer));
        }
        let sizes = layers
            .iter()
            .filter_map(|(_, l)| match l {
                Mixer::Experts(m) => Some([m.up.data.len(), m.down.data.len()]),
                _ => None,
            })
            .flatten();
        let min_expert_bytes = if mat::budget_left() >= sizes.clone().sum::<usize>() {
            usize::MAX
        } else {
            sizes.min().unwrap_or(usize::MAX) / EXPERTS
        };
        let fast = std::env::var("STRATA_CASCADE_FAST").as_deref() == Ok("1")
            && mat::dev_info().is_some_and(|(backend, _, _)| backend == "cuda");
        let chunk = std::env::var("STRATA_CASCADE_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(if fast { 2048 } else { 128 })
            .clamp(1, if fast { 4096 } else { 512 });
        Ok(Self {
            chunk,
            fast,
            min_expert_bytes,
            cfg,
            embed,
            output,
            norm,
            layers,
            toks: vec![],
        })
    }

    pub fn reset(&mut self) {
        self.toks.clear();
        for (_, layer) in &mut self.layers {
            match layer {
                Mixer::Recurrent(m) => {
                    m.history.fill(0.);
                    m.state.fill(0.);
                }
                Mixer::Attention(a) => {
                    a.keys.clear();
                    a.values.clear();
                }
                Mixer::Experts(_) => {}
            }
        }
    }

    pub fn step(&mut self, id: u32) -> Vec<f32> {
        self.prefill(&[id])
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Vec<f32> {
        let mut rest = ids;
        let mut x = Vec::new();
        let mut y = Vec::new();
        while !rest.is_empty() {
            if crate::serve::prefill_cancelled() { return vec![]; }
            let n = if !self.fast && rest.len() > 1 && mat::budget_left() >= self.min_expert_bytes {
                1
            } else {
                self.chunk.min(rest.len())
            };
            x.resize(n * WIDTH, 0.);
            y.resize(n * WIDTH, 0.);
            for (&id, row) in rest[..n].iter().zip(x.chunks_exact_mut(WIDTH)) {
                self.embed.row_into(id as usize, row);
            }
            let fast = self.fast && n >= 32;
            let mut remaining = self
                .layers
                .iter()
                .filter(|(_, l)| matches!(l, Mixer::Experts(_)))
                .count();
            for (norm, layer) in &mut self.layers {
                for (src, dst) in x.chunks_exact(WIDTH).zip(y.chunks_exact_mut(WIDTH)) {
                    ops::rms_norm(src, norm, self.cfg.eps, dst);
                }
                let delta = match layer {
                    Mixer::Recurrent(m) => if fast { m.cuda_chunk(&y, self.cfg.eps) } else { None }
                        .unwrap_or_else(|| m.forward(&y, self.cfg.eps)),
                    Mixer::Attention(a) => a.forward(&y, self.fast),
                    Mixer::Experts(m) => {
                        let out = m.forward(&y, self.cfg.scale, fast, remaining);
                        remaining -= 1;
                        out
                    }
                };
                for (o, v) in x.iter_mut().zip(delta) {
                    *o += v;
                }
            }
            self.toks.extend_from_slice(&rest[..n]);
            rest = &rest[n..];
            crate::term::prefilled(n - usize::from(rest.is_empty()));
        }
        let mut y = [0.; WIDTH];
        if !x.is_empty() {
            ops::rms_norm(&x[x.len() - WIDTH..], &self.norm, self.cfg.eps, &mut y);
        }
        mv(&self.output, &y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cascade_projections_match_single_rows() {
        use crate::quant::GgmlType::{Q5_0, Q8_0};
        // These widths both end in a partial CPU Q8_K activation block.
        for (ty, cols, bytes) in [(Q5_0, WIDTH, 22), (Q8_0, 1856, 34)] {
            let rows = 32;
            let mut data = vec![0u8; rows * cols / 32 * bytes];
            for (i, b) in data.chunks_exact_mut(bytes).enumerate() {
                b[..2].copy_from_slice(&(0x2400 + (i % 1024) as u16).to_le_bytes());
                for (j, v) in b[2..].iter_mut().enumerate() {
                    *v = (i * 43 + j * 71) as u8;
                }
            }
            let m = Mat {
                data: &data,
                ty,
                rows,
                cols,
                cpu: true,
                gpu: None,
                scale: 1.,
            };
            let x: Vec<_> = (0..13 * cols).map(|i| (i as f32 * 0.13).sin()).collect();
            let expected: Vec<_> = x.chunks_exact(cols).flat_map(|row| mv(&m, row)).collect();
            assert!(project(&m, &x) == expected, "{ty:?} batch changed projection");
        }
    }

    #[test]
    fn router_bias_selects_without_changing_weights() {
        let mut logits = [0.; EXPERTS];
        logits[7] = 3f32.ln();
        let mut bias = [0.; EXPERTS];
        bias[8] = 1.;
        let selected = route(&logits, &bias, 2.5);
        assert_eq!(selected.iter().map(|p| p.0).collect::<Vec<_>>(), [8, 7, 0, 1, 2, 3]);
        assert!((selected[1].1 / selected[0].1 - 1.5).abs() < 1e-6);
        assert!((selected.iter().map(|p| p.1).sum::<f32>() - 2.5).abs() < 1e-6);
    }

    #[test]
    fn recurrent_scan_keeps_the_decayed_state() {
        let mut state = [0.; STATE];
        let mut b = [0.; STATE];
        let mut c = [0.; STATE];
        b[0] = 1.;
        b[STATE - 1] = -2.;
        c[0] = 4.;
        c[STATE - 1] = 1.;
        assert_eq!(scan(&mut state, &b, &c, 0.5, 3.), 6.);
        assert_eq!(scan(&mut state, &b, &c, 0.5, 1.), 5.);
        assert_eq!(state[STATE - 1], -5.);
    }
}
