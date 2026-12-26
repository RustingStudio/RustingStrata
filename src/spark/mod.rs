//! Native Spark V1 text inference. Transformer weights are decoded once. Memory
//! tables stay in their original GGUF storage and only touched rows are decoded.
mod mixer;
mod weights;
use crate::gguf::Gguf;
use anyhow::{Context, Result, ensure};
use mixer::{Cache, Mixer};
use weights::{Loader, Tensor};

// Spark V1 GGUFs retain the original architecture ID and metadata namespace.
pub const ARCH: &str = "kazet";
pub const VOCAB: usize = 8192;
pub const WINDOW: usize = 512;
pub const MAX_CTX: usize = 32_768;
const SCHEDULE: [usize; 10] = [0, 1, 2, 3, 2, 3, 2, 3, 4, 5];

pub fn is(g: &Gguf) -> bool {
    g.meta.get("general.architecture").and_then(|v| v.as_str()) == Some(ARCH)
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len() % 8, 0);
    let mut lanes = [0.; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum()
}
fn add(x: &mut [f32], y: &[f32], scale: f32) {
    debug_assert_eq!(x.len(), y.len());
    for (a, b) in x.iter_mut().zip(y) {
        *a += scale * b;
    }
}
fn squares(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum()
}
fn normalize(x: &mut [f32], w: &[f32]) {
    let inv = (squares(x) / x.len() as f32 + 1e-6).sqrt().recip();
    for (v, s) in x.iter_mut().zip(w) {
        *v = *v * inv * s;
    }
}
fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}
fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for v in x.iter_mut() {
        *v = (*v - max).exp();
    }
    let inv = x.iter().sum::<f32>().recip();
    for v in x {
        *v *= inv;
    }
}

struct Matrix {
    cols: usize,
    data: Vec<f32>,
}
impl Matrix {
    fn row(&self, i: usize) -> &[f32] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }
    fn mv(&self, x: &[f32]) -> Vec<f32> {
        self.data
            .chunks_exact(self.cols)
            .map(|w| dot(w, x))
            .collect()
    }
}

struct Fusion {
    key: Matrix,
    value: Matrix,
    kbias: Vec<f32>,
    vbias: Vec<f32>,
    qn: Vec<f32>,
    kn: Vec<f32>,
}
impl Fusion {
    fn load(l: &Loader, i: usize) -> Result<Self> {
        let name = |s: &str| format!("ngram.fusion.{i}.{s}");
        Ok(Self {
            key: l.matrix(&name("key.weight"), 128, 256)?,
            value: l.matrix(&name("value.weight"), 128, 256)?,
            kbias: l.vector(&name("key.bias"), 256)?,
            vbias: l.vector(&name("value.bias"), 256)?,
            qn: l.vector(&name("query_norm.weight"), 256)?,
            kn: l.vector(&name("key_norm.weight"), 256)?,
        })
    }
    fn apply(&self, x: &mut [f32], memory: &[f32]) {
        let mut q = x.to_vec();
        normalize(&mut q, &self.qn);
        let mut k = self.key.mv(memory);
        add(&mut k, &self.kbias, 1.);
        normalize(&mut k, &self.kn);
        let score = dot(&q, &k) / 16.;
        let gate = sigmoid(if score == 0. {
            0.
        } else {
            score.signum() * score.abs().max(1e-6).sqrt()
        });
        let mut v = self.value.mv(memory);
        add(&mut v, &self.vbias, 1.);
        add(x, &v, gate);
    }
}

struct Ffn {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}
impl Ffn {
    fn load(l: &Loader, prefix: &str, width: usize) -> Result<Self> {
        Ok(Self {
            gate: l.matrix(&format!("{prefix}ffn_gate.weight"), 256, width)?,
            up: l.matrix(&format!("{prefix}ffn_up.weight"), 256, width)?,
            down: l.matrix(&format!("{prefix}ffn_down.weight"), width, 256)?,
        })
    }
    fn run(&self, x: &[f32]) -> Vec<f32> {
        let mut y = self.gate.mv(x);
        for (v, u) in y.iter_mut().zip(self.up.mv(x)) {
            *v = *v * sigmoid(*v) * u;
        }
        self.down.mv(&y)
    }
}
struct Moe {
    routers: Vec<Matrix>,
    experts: Vec<Ffn>,
}
struct Block {
    mixer: Mixer,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    shared: Ffn,
    moe: Option<Moe>,
}
impl Block {
    fn load(l: &Loader, i: usize) -> Result<Self> {
        let p = format!("blk.{i}.");
        let (shared, moe) = if matches!(i, 2 | 3) {
            let routers = (0..3)
                .map(|pass| l.matrix(&format!("{p}ffn_router.{pass}.weight"), 256, 8))
                .collect::<Result<_>>()?;
            let experts = (0..8)
                .map(|e| Ffn::load(l, &format!("{p}expert.{e}."), 256))
                .collect::<Result<_>>()?;
            (
                Ffn::load(l, &format!("{p}shared."), 256)?,
                Some(Moe { routers, experts }),
            )
        } else {
            (Ffn::load(l, &p, 640)?, None)
        };
        Ok(Self {
            mixer: Mixer::load(l, i)?,
            attn_norm: l.vector(&format!("{p}attn_norm.weight"), 256)?,
            ffn_norm: l.vector(&format!("{p}ffn_norm.weight"), 256)?,
            shared,
            moe,
        })
    }
    fn run(&self, x: &mut [f32], cache: &mut Cache, pos: usize, pass: usize, active: bool) {
        let mut input = x.to_vec();
        normalize(&mut input, &self.attn_norm);
        let y = self.mixer.run(cache, &input, pos, active);
        if !active {
            return;
        }
        add(x, &y, 1.);
        input.copy_from_slice(x);
        normalize(&mut input, &self.ffn_norm);
        let mut out = self.shared.run(&input);
        if let Some(moe) = &self.moe {
            let mut p = moe.routers[pass].mv(&input);
            softmax(&mut p);
            let mut ids = [0, 1, 2, 3, 4, 5, 6, 7];
            ids.sort_by(|&a, &b| p[b].total_cmp(&p[a]));
            let sum = p[ids[0]] + p[ids[1]];
            let mut routed = [0.; 256];
            for &i in &ids[..2] {
                add(&mut routed, &moe.experts[i].run(&input), p[i] / sum);
            }
            add(&mut out, &routed, 1.);
        }
        add(x, &out, 1.);
    }
}

fn memory_rows(history: &[u32], mult: &[u64; 3], primes: &[usize; 8]) -> [usize; 8] {
    let mut tokens = history.iter().rev().copied();
    let mut product = |i: usize| mult[i].wrapping_mul(tokens.next().unwrap_or(8191) as u64);
    let bi = product(0) ^ product(1);
    let tri = bi ^ product(2);
    std::array::from_fn(|i| ((if i < 4 { bi } else { tri }) % primes[i] as u64) as usize)
}

pub struct Spark<'a> {
    embedding: Matrix,
    norm: Vec<f32>,
    blocks: Vec<Block>,
    routers: Vec<Vec<f32>>,
    thresholds: [f32; 2],
    tables: Vec<Tensor<'a>>,
    primes: [usize; 8],
    multipliers: [u64; 3],
    fusion: [Fusion; 2],
    cache: Vec<Cache>,
    history: Vec<u32>,
    ctx: usize,
}
impl<'a> Spark<'a> {
    pub fn new(g: &'a Gguf, ctx: usize) -> Result<Self> {
        let l = Loader::new(g, ctx)?;
        let blocks = (0..6)
            .map(|i| Block::load(&l, i))
            .collect::<Result<Vec<_>>>()?;
        let cache = SCHEDULE.map(|i| blocks[i].mixer.cache()).into();
        Ok(Self {
            embedding: l.matrix("token_embd.weight", 256, VOCAB)?,
            norm: l.vector("output_norm.weight", 256)?,
            blocks,
            routers: (0..3)
                .map(|i| l.vector(&format!("depth_router.{i}.weight"), 256))
                .collect::<Result<_>>()?,
            thresholds: l.thresholds,
            tables: (0..8).map(|i| l.table(i)).collect::<Result<_>>()?,
            primes: l.primes,
            multipliers: l.multipliers,
            fusion: [Fusion::load(&l, 1)?, Fusion::load(&l, 2)?],
            cache,
            history: Vec::new(),
            ctx,
        })
    }
    pub fn reset(&mut self) {
        self.history.clear();
        self.cache = SCHEDULE.map(|i| self.blocks[i].mixer.cache()).into();
    }
    /// Only an exact extension can reuse a recurrent state. Diverging
    /// conversations must restart because a delta state cannot be truncated.
    pub fn reuse_prefix(&mut self, ids: &[u32]) -> usize {
        if !ids.starts_with(&self.history) || ids.len() == self.history.len() {
            self.reset();
        }
        self.history.len()
    }
    pub fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.prefill_with(ids, |_| {})
    }

    pub fn prefill_with(
        &mut self,
        ids: &[u32],
        mut progress: impl FnMut(usize),
    ) -> Result<Vec<f32>> {
        ensure!(!ids.is_empty(), "empty Spark prompt");
        ensure!(
            ids.len() <= self.ctx - self.history.len(),
            "Spark context limit of {} exceeded",
            self.ctx
        );
        ensure!(
            ids.iter().all(|&id| (id as usize) < VOCAB),
            "Spark token out of range"
        );
        let mut x = Vec::new();
        for &id in ids {
            let pos = self.history.len();
            self.history.push(id);
            let mut mem = [0.; 128];
            let rows = memory_rows(&self.history, &self.multipliers, &self.primes);
            for (i, t) in self.tables.iter().enumerate() {
                t.lookup(rows[i], &mut mem[i * 16..i * 16 + 16]);
            }
            if !mem.iter().all(|v| v.is_finite()) {
                self.reset();
                anyhow::bail!("nonfinite Spark memory row");
            }
            x = self.embedding.row(id as usize).to_vec();
            self.blocks[0].run(&mut x, &mut self.cache[0], pos, 0, true);
            self.fusion[0].apply(&mut x, &mem);
            self.blocks[1].run(&mut x, &mut self.cache[1], pos, 0, true);
            let mut active = true;
            for pass in 0..3 {
                let gate = sigmoid(dot(&self.routers[pass], &x));
                active &= pass == 0 || gate > self.thresholds[pass - 1];
                // An exited token remains visible. Both mixers see the same
                // frozen input and advance their state without changing x.
                let mut branch = x.clone();
                if active {
                    self.fusion[1].apply(&mut branch, &mem);
                }
                for i in 2..4 {
                    self.blocks[i].run(
                        &mut branch,
                        &mut self.cache[i + 2 * pass],
                        pos,
                        pass,
                        active,
                    );
                }
                if active {
                    add(&mut x, &branch, gate);
                }
            }
            self.blocks[4].run(&mut x, &mut self.cache[8], pos, 0, true);
            self.blocks[5].run(&mut x, &mut self.cache[9], pos, 0, true);
            progress(1);
        }
        normalize(&mut x, &self.norm);
        let logits = self.embedding.mv(&x);
        if !logits.iter().all(|v| v.is_finite()) {
            self.reset();
            anyhow::bail!("nonfinite Spark logits");
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

    #[test]
    fn memory_uses_left_padding_and_wrapping_products() {
        let mult = [1646321053624675, 1741677499019577, 58196942551433];
        let primes = [
            131101, 131111, 131113, 131129, 131143, 131149, 131171, 131203,
        ];
        assert_eq!(
            memory_rows(&[8183], &mult, &primes),
            [88635, 38307, 30918, 151, 10351, 104063, 104827, 73509]
        );
        assert_eq!(
            memory_rows(&[7, 8183, 332, 854], &mult, &primes),
            [20269, 40811, 71371, 68384, 72138, 129154, 31416, 9394]
        );
        let large = [u64::MAX, 0, 0];
        assert_eq!(
            memory_rows(&[2], &large, &primes)[0],
            ((u64::MAX - 1) % 131101) as usize
        );
    }

    /// The reference scorer uses each file's own decoded weights. Quantizing
    /// the same checkpoint can change both the routed depth and the reply.
    #[test]
    #[ignore = "set STRATA_SPARK_DIR to the four Spark V1 Chat GGUFs"]
    fn chat_reference() -> Result<()> {
        let dir = std::path::PathBuf::from(std::env::var("STRATA_SPARK_DIR")?);
        // Greedy tokens and log likelihood from the standalone CPU scorer
        // after decoding each published Spark V1 GGUF to FP32.
        let reply = &[
            481, 390, 489, 998, 362, 271, 7365, 288, 7553, 472, 6039, 13, 8186,
        ][..];
        for (fmt, reply, expected_ll) in [
            ("F32", reply, -313.395224),
            (
                "F8",
                &[361, 6916, 310, 594, 593, 3684, 6172, 13, 8186],
                -316.375492,
            ),
            (
                "Q6_K",
                &[361, 5561, 594, 2628, 1076, 253, 3312, 13, 8186],
                -314.447268,
            ),
            ("Q4_K", reply, -344.276957),
        ] {
            let mut g = Gguf::open(&dir.join(format!("SparkV1-10M-A7M-chat-{fmt}.gguf")))?;
            let tok = Tokenizer::from_gguf(&g)?;
            let ids = tok.encode_special("<|user|>Tell me something cool<|assistant|>", true)?;
            assert_eq!(ids, [8183, 332, 854, 1030, 3812, 375, 341, 8184]);
            let mut model = Spark::new(&g, WINDOW)?;
            let baseline = model.prefill(&ids)?;
            model.reset();
            model.prefill(&ids[..4])?;
            assert!(model.prefill(&[8192]).is_err());
            let reused = model.reuse_prefix(&ids);
            let mut logits = model.prefill(&ids[reused..])?;
            assert_eq!(reused, 4);
            assert_eq!(logits, baseline);
            for &id in reply {
                assert_eq!(crate::ops::argmax(&logits) as u32, id, "{fmt}");
                logits = model.prefill(&[id])?;
            }
            // Compare conditional log likelihood across the end of the training window.
            let seq: Vec<u32> = (0..512)
                .map(|i| (113 * i * i + 397 * i + 211) % 8183)
                .collect();
            let reused = model.reuse_prefix(&seq[..480]);
            let mut logits = model.prefill(&seq[reused..480])?;
            assert_eq!(reused, 0);
            let mut ll = 0f64;
            for &id in &seq[480..] {
                let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                ll += (logits[id as usize]
                    - max
                    - logits.iter().map(|x| (x - max).exp()).sum::<f32>().ln())
                    as f64;
                logits = model.prefill(&[id])?;
            }
            assert!((ll - expected_ll).abs() < 0.002, "{fmt} {ll}");
            assert!(model.prefill(&[0]).is_err());
            drop(model);
            if fmt == "F8" {
                g.meta.remove("kazet.fp8_scale.token_embd.weight");
            } else {
                g.tensors.get_mut("ngram.table.7.weight").unwrap().dims[1] += 1;
            }
            assert!(Spark::new(&g, WINDOW).is_err());
        }
        Ok(())
    }
}
