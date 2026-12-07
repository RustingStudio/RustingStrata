//! Open-Channel v4 on four contiguous Qwen4 HC streams. Both sidecar layouts
//! carry pass-conditioned gates. Compact exports fold tanh into the legacy key.
use crate::backend::{Backend, Buf, GpuTensor};
use crate::loop_adapter::{Adapter, Tensor};
use crate::quant::GgmlType;
use anyhow::{Context, Result, ensure};

const HC: usize = 4;
const HIDDEN: usize = 2048;
const WIDTH: usize = HC * HIDDEN;
const RANK: usize = 128;
const TILE: usize = 32;
const EPS: f32 = 1e-6;
const MIXERS: [usize; 4] = [15, 19, 23, 27];

fn tensor<'a>(adapter: &'a Adapter, name: &str, shape: &[usize]) -> Result<&'a Tensor> {
    let t = adapter
        .tensors
        .get(name)
        .with_context(|| format!("missing loop tensor {name}"))?;
    ensure!(
        t.shape == shape && t.values.len() == shape.iter().product::<usize>(),
        "{name}: expected {shape:?}, found {:?}",
        t.shape
    );
    Ok(t)
}

fn vector(g: &dyn Backend, adapter: &Adapter, name: &str, norm: bool) -> Result<Buf> {
    let t = tensor(adapter, name, &[HC, HIDDEN])?;
    let buf = g.zeros::<f32>(WIDTH)?;
    if norm {
        // GroupedRMSNorm stores a zero-centered offset.
        let weights: Vec<_> = t.values.iter().map(|x| 1.0 + x).collect();
        g.put(&weights, &buf, 0)?;
    } else {
        g.put(&t.values, &buf, 0)?;
    }
    Ok(buf)
}

fn matrix(
    g: &dyn Backend,
    adapter: &Adapter,
    name: &str,
    inputs: usize,
    outputs: usize,
) -> Result<GpuTensor> {
    let t = tensor(adapter, name, &[inputs, outputs])?;
    // The export stores W.T. RustingStrata GEMV takes [output, input] rows.
    let mut words = vec![0u16; t.values.len()];
    for (input, row) in t.values.chunks_exact(outputs).enumerate() {
        for (output, &value) in row.iter().enumerate() {
            words[output * inputs + input] = half::bf16::from_f32(value).to_bits();
        }
    }
    let buf = g.zeros::<u16>(words.len())?;
    g.put(&words, &buf, 0)?;
    Ok(GpuTensor::new(GgmlType::BF16, outputs, inputs, buf))
}

struct Projection {
    down: GpuTensor,
    up: GpuTensor,
}

impl Projection {
    fn run(&self, g: &dyn Backend, input: u64, rank: u64, delta: u64, nt: usize) -> Result<()> {
        // BF16 weights are converted exactly by GEMV. Products accumulate in FP32.
        g.gemvn(&self.down, input, self.down.cols, rank, RANK, nt)?;
        g.gemvn(&self.up, rank, RANK, delta, WIDTH, nt)
    }
}

struct Gates {
    base: Buf,
    delta: Buf,
}

struct Mixer {
    norm: Buf,
    proj: Projection,
    gates: Vec<Gates>,
}

pub(crate) struct LoopOps {
    norm_a: Buf,
    norm_s: Buf,
    entry_proj: Projection,
    entry_gates: Vec<Gates>,
    mixers: Vec<Mixer>,
    input: Buf,
    rank: Buf,
    delta: Buf,
}

impl LoopOps {
    pub(crate) fn new(g: &dyn Backend, adapter: &Adapter) -> Result<Self> {
        ensure!(g.name() == "cuda", "Qwen4 loop adapters require CUDA");
        ensure!(
            matches!(adapter.depth, 2 | 3),
            "unsupported loop depth {}",
            adapter.depth
        );
        let suffix = if adapter.compact { "" } else { "_tanh" };
        let mut entry_gates = Vec::new();
        for pass in 1..adapter.depth {
            let p = format!("pass.{pass}.workspace_entry");
            entry_gates.push(Gates {
                base: vector(g, adapter, &format!("{p}.gs_tanh"), false)?,
                delta: vector(g, adapter, &format!("{p}.gm{suffix}"), false)?,
            });
        }
        let mut mixers = Vec::new();
        for layer in MIXERS {
            let key = format!("mixer.{layer}");
            let mut gates = Vec::new();
            for pass in 1..adapter.depth {
                let p = format!("pass.{pass}.{key}");
                gates.push(Gates {
                    base: vector(g, adapter, &format!("{p}.one_plus_dkappa{suffix}"), false)?,
                    delta: vector(g, adapter, &format!("{p}.gamma{suffix}"), false)?,
                });
            }
            mixers.push(Mixer {
                norm: vector(g, adapter, &format!("{key}.norm.weight"), true)?,
                proj: Projection {
                    down: matrix(g, adapter, &format!("{key}.mix_a_t"), WIDTH, RANK)?,
                    up: matrix(g, adapter, &format!("{key}.mix_b_t"), RANK, WIDTH)?,
                },
                gates,
            });
        }
        Ok(Self {
            entry_proj: Projection {
                down: matrix(g, adapter, "workspace_entry.entry_a_t", 2 * WIDTH, RANK)?,
                up: matrix(g, adapter, "workspace_entry.entry_b_t", RANK, WIDTH)?,
            },
            norm_a: vector(g, adapter, "workspace_entry.norm_a.weight", true)?,
            norm_s: vector(g, adapter, "workspace_entry.norm_s.weight", true)?,
            entry_gates,
            mixers,
            input: g.zeros::<f32>(2 * TILE * WIDTH)?,
            rank: g.zeros::<f32>(TILE * RANK)?,
            delta: g.zeros::<f32>(TILE * WIDTH)?,
        })
    }

    pub(crate) fn weight_bytes(&self) -> usize {
        let pass_count = self.entry_gates.len();
        // Entry and four mixers, two FP32 gates each per extra pass, six FP32
        // normalizations, eleven WIDTH x RANK BF16 matrix equivalents.
        (10 * pass_count + 6) * WIDTH * 4 + 11 * WIDTH * RANK * 2
    }

    pub(crate) fn scratch_bytes(&self) -> usize {
        self.input.len() + self.rank.len() + self.delta.len()
    }

    /// Caller supplies nt complete stacks per pointer. Output can alias the
    /// active hidden stack; the anchor and previous pass snapshots survive this call.
    pub(crate) fn entry(
        &self,
        g: &dyn Backend,
        pass: usize,
        anchor: u64,
        previous: u64,
        out: u64,
        nt: usize,
    ) -> Result<()> {
        let idx = pass
            .checked_sub(1)
            .context("adapter entry requested for base pass")?;
        let gates = self
            .entry_gates
            .get(idx)
            .context("entry pass exceeds adapter depth")?;
        for start in (0..nt).step_by(TILE) {
            let n = TILE.min(nt - start);
            let offset = (start * WIDTH * 4) as u64;
            for stream in 0..HC {
                let s = (stream * HIDDEN * 4) as u64;
                let dest = self.input.addr() + s;
                g.rms_norm(
                    previous + offset + s,
                    WIDTH,
                    self.norm_s.addr() + s,
                    dest,
                    2 * WIDTH,
                    HIDDEN,
                    n,
                    EPS,
                )?;
                g.rms_norm(
                    anchor + offset + s,
                    WIDTH,
                    self.norm_a.addr() + s,
                    dest + (WIDTH * 4) as u64,
                    2 * WIDTH,
                    HIDDEN,
                    n,
                    EPS,
                )?;
            }
            self.entry_proj
                .run(g, self.input.addr(), self.rank.addr(), self.delta.addr(), n)?;
            g.loop_v4_update(
                anchor + offset,
                self.input.addr(),
                self.delta.addr(),
                gates.base.addr(),
                gates.delta.addr(),
                out + offset,
                HIDDEN,
                HC,
                n,
            )?;
        }
        Ok(())
    }

    /// The mixer reads the previous core exit and updates current before the layer.
    pub(crate) fn mix(
        &self,
        g: &dyn Backend,
        pass: usize,
        layer: usize,
        previous: u64,
        current: u64,
        nt: usize,
    ) -> Result<()> {
        let slot = MIXERS
            .iter()
            .position(|&l| l == layer)
            .context("invalid cross-pass mixer layer")?;
        let m = &self.mixers[slot];
        let idx = pass
            .checked_sub(1)
            .context("adapter mixer requested for base pass")?;
        let gates = m
            .gates
            .get(idx)
            .context("mixer pass exceeds adapter depth")?;
        for start in (0..nt).step_by(TILE) {
            let n = TILE.min(nt - start);
            let offset = (start * WIDTH * 4) as u64;
            g.rms_norm_streams(
                previous + offset,
                m.norm.addr(),
                self.input.addr(),
                HIDDEN,
                HC,
                n,
                EPS,
            )?;
            m.proj
                .run(g, self.input.addr(), self.rank.addr(), self.delta.addr(), n)?;
            g.loop_v4_update(
                current + offset,
                0,
                self.delta.addr(),
                gates.base.addr(),
                gates.delta.addr(),
                current + offset,
                HIDDEN,
                HC,
                n,
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, path::Path};

    fn fixture(dir: &Path, name: &str) -> Result<Vec<f32>> {
        let bytes = fs::read(dir.join(format!("{name}.f32")))?;
        ensure!(
            bytes.len() == 4 * 33 * WIDTH,
            "unexpected fixture size for {name}"
        );
        Ok(bytes
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect())
    }

    fn compare(actual: &[f32], reference: &[f32], tag: &str) -> Result<()> {
        let mut max = 0.0f32;
        for (i, (&a, &r)) in actual.iter().zip(reference).enumerate() {
            let err = (a - r).abs();
            ensure!(
                err <= 1e-5 + 1e-4 * r.abs(),
                "{tag} element {i}: {a} vs {r}"
            );
            max = max.max(err);
        }
        eprintln!("{tag} max_abs={max:e}");
        Ok(())
    }

    #[test]
    #[ignore = "CUDA and local adapter_fixtures.py outputs required"]
    fn adapter_ops_match_reference() -> Result<()> {
        let path = std::env::var("STRATA_TEST_LOOP_ADAPTER")?;
        let fixtures = std::env::var("STRATA_TEST_LOOP_FIXTURES")?;
        let dir = Path::new(&fixtures);
        let adapter = Adapter::load(Path::new(&path), None)?;
        let gpu = crate::backend::open(Some("cuda"), 0)?;
        let g = gpu.as_ref();
        let ops = LoopOps::new(g, &adapter)?;
        let nt = 33;
        let n = nt * WIDTH;
        let anchor = g.zeros::<f32>(n)?;
        let previous = g.zeros::<f32>(n)?;
        let out = g.zeros::<f32>(n)?;
        g.put(&fixture(dir, "anchor")?, &anchor, 0)?;
        g.put(&fixture(dir, "previous")?, &previous, 0)?;
        let current = fixture(dir, "current")?;
        for pass in 1..adapter.depth {
            ops.entry(g, pass, anchor.addr(), previous.addr(), out.addr(), nt)?;
            let name = format!("p{pass}_entry");
            compare(&g.get(&out, 0, n)?, &fixture(dir, &name)?, &name)?;
            for layer in MIXERS {
                g.put(&current, &out, 0)?;
                ops.mix(g, pass, layer, previous.addr(), out.addr(), nt)?;
                let name = format!("p{pass}_m{layer}");
                compare(&g.get(&out, 0, n)?, &fixture(dir, &name)?, &name)?;
            }
        }
        Ok(())
    }
}
